#include "text_ops.hpp"

#include <climits>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <type_traits>

#include "wmma.hip.hpp"

namespace gufo::models::embedding_gemma2::hip {
namespace {

constexpr unsigned kBlockThreads = 256;

__global__ void EmbeddingLookup(const std::uint16_t* table,
                                const std::uint32_t* token_ids, float* state,
                                std::uint16_t* embeddings, std::uint32_t rows,
                                std::uint32_t hidden, float scale) {
  const std::uint32_t row = blockIdx.x;
  const std::uint16_t* source = table + std::size_t{token_ids[row]} * hidden;
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    // Mirrors the checkpoint's BF16 execution, which rounds the scaled
    // embedding. The CPU reference keeps the product in float32.
    const auto scaled = static_cast<std::uint16_t>(
        RoundToBf16(ToFloat(source[i]) * scale) >> 16U);
    embeddings[PackedIndex(PaddedRows(rows), row, i)] = scaled;
    state[std::size_t{row} * hidden + i] = ToFloat(scaled);
  }
}

// Channel `packed` of a query or key head holds this channel. A rotary pair is
// half a head apart, and a tile of 64 channels gets both: the first halves of
// 32 pairs, then the second ones.
__host__ __device__ constexpr std::uint32_t PairedChannel(
    std::uint32_t packed, std::uint32_t head_dim) {
  return packed / 64 * 32 + packed % 32 + packed % 64 / 32 * (head_dim / 2);
}

// An index that is only known at run time would put the sums in scratch memory.
__device__ __forceinline__ Sums Pick(int part, Sums first, Sums second) {
  return part == 0 ? first : second;
}

// Two waves split the inner dimension of a tile of 64 channels by 64 rows, and
// each then has 32 of the rows. The tiles of a head share the work group, which
// adds up their part of the head's norm.
template<int HD>
__global__ __launch_bounds__(HD) void Qkv(
    const std::uint16_t* weight, const std::uint16_t* input,
    const std::uint16_t* query_norm, const std::uint16_t* key_norm,
    const float* rotary, const RowBounds* bounds, std::uint16_t* query,
    std::uint16_t* key, std::uint16_t* value, int rows, int batch_rows,
    int heads, int key_value_heads, int inner, float epsilon) {
  constexpr int kTiles = HD / 64, kParts = 2, kN = kTileFragments;
  static_assert(kTiles * kParts * 32 == HD);
  // Two buffers save a barrier, where they leave room for other work groups.
  constexpr int kBuffers = HD == 256 ? 2 : 1;
  __shared__ Values shared[kBuffers][kTiles][kParts][2][2][32];
  __shared__ __align__(16) float squares[kTiles][64];
  const int lane = threadIdx.x % 32, slot = lane % 16, half = lane / 16;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 32);
  const int index = wave / kParts, part = wave % kParts;
  const int row0 = (blockIdx.z * gridDim.x + blockIdx.x) * 64;
  if (row0 >= rows)
    return;
  const int slots = heads + 2 * key_value_heads, head = blockIdx.y;
  const bool transposed = head >= heads + key_value_heads;
  const int steps = inner / 16;
  const int weight_stride = slots * HD * 32;
  const int input_stride = PaddedRows(rows) * 32;
  const int begin = steps * part / kParts, end = steps * (part + 1) / kParts;
  Sums own[kN][2];
  const auto multiply = [&]<bool Transposed>() {
    Bytes w = (Bytes)weight + std::size_t(begin) * weight_stride +
              (head * HD + index * 64) * 32;
    Bytes x = (Bytes)input + std::size_t(begin) * input_stride + row0 * 32;
    TileSums sum{};
    MultiplySteps<Transposed>(w, x, weight_stride, input_stride, end - begin,
                              sum);
#pragma unroll
    for (int i = 0; i < kN; ++i)
#pragma unroll
      for (int j = 0; j < 2; ++j)
        own[i][j] = Pick(part, sum[i][j], sum[i][2 + j]);
    // Hands the rows of the other wave over, 16 channels at a time.
#pragma unroll
    for (int i = 0; i < kN; ++i) {
      auto& now = shared[i % kBuffers][index];
      if (i != 0 && kBuffers == 1)
        SynchronizeShared();
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const Sums theirs = Pick(part, sum[i][2 + j], sum[i][j]);
        now[part][j][0][lane] = theirs.s0123;
        now[part][j][1][lane] = theirs.s4567;
      }
      SynchronizeShared();
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        own[i][j].s0123 += now[1 - part][j][0][lane];
        own[i][j].s4567 += now[1 - part][j][1][lane];
      }
    }
  };
  const auto fragments = [&](std::uint16_t* matrix, int slot_head) {
    return matrix + std::size_t(slot_head) * batch_rows * HD;
  };
  const int first = part * 32;
  if (transposed) {
    multiply.template operator()<true>();
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      Sums sum = 0.0F;
#pragma unroll
      for (int i = 0; i < kN; ++i)
        sum += own[i][j] * own[i][j];
#pragma unroll
      for (int offset = 8; offset > 0; offset >>= 1)
#pragma unroll
        for (int z = 0; z < 8; ++z)
          sum[z] += __shfl_xor(sum[z], offset, 32);
      if (slot == 0)
        Store(&squares[index][first + j * 16 + half * 8], sum);
    }
    SynchronizeShared();
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int row = row0 + first + j * 16 + half * 8;
      if (row >= rows)
        continue;
      Sums scale;
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        float sum = 0.0F;
#pragma unroll
        for (int t = 0; t < kTiles; ++t)
          sum += squares[t][first + j * 16 + half * 8 + z];
        scale[z] = rsqrtf(sum / static_cast<float>(HD) + epsilon);
      }
#pragma unroll
      for (int i = 0; i < kN; ++i) {
        const int c = index * 64 + i * 16 + slot;
        *reinterpret_cast<HalfFragment*>(
            fragments(value, head - heads - key_value_heads) +
            PackedValueIndex(HD, row, c)) = Pack(own[i][j] * scale);
      }
    }
    return;
  }
  multiply.template operator()<false>();
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    Sums sum = 0.0F;
#pragma unroll
    for (int i = 0; i < kN; ++i)
      sum += own[i][j] * own[i][j];
    const float mine = AddUp(sum);
    const float both = mine + Exchange(mine);
    if (half == 0)
      squares[index][first + j * 16 + slot] = both;
  }
  SynchronizeShared();
  const bool is_query = head < heads;
  const std::uint16_t* norm = is_query ? query_norm : key_norm;
  std::uint16_t* const target =
      is_query ? fragments(query, head) : fragments(key, head - heads);
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int row = row0 + first + j * 16 + slot;
    if (row >= rows)
      continue;
    float sum = 0.0F;
#pragma unroll
    for (int t = 0; t < kTiles; ++t)
      sum += squares[t][first + j * 16 + slot];
    const float scale = rsqrtf(sum / static_cast<float>(HD) + epsilon);
    const float* turn = rotary + std::size_t{bounds[row].position} * HD;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int pair = index * 32 + i * 16 + half * 8;
      const Sums cosine = LoadSums(turn + pair);
      const Sums sine = LoadSums(turn + HD / 2 + pair);
      const Sums a = own[i][j] * scale * LoadWeights(norm + pair);
      const Sums b = own[i + 2][j] * scale * LoadWeights(norm + HD / 2 + pair);
      const int c = index * 64 + i * 16 + half * 8;
      *reinterpret_cast<HalfFragment*>(target + PackedHeadIndex(HD, row, c)) =
          Pack(a * cosine - b * sine);
      *reinterpret_cast<HalfFragment*>(target +
                                       PackedHeadIndex(HD, row, c + 32)) =
          Pack(b * cosine + a * sine);
    }
  }
}

// Attention of 32 queries of a head over their keys. Every wave has 64 of the
// head's channels, in registers for the queries and the results. The waves add
// their part of the scores up in shared memory, and each computes the weights
// of eight queries (HD 256) or four (HD 512) for all of them.
//
// The softmax runs in one pass over the keys. A key weighs 2^(score - base),
// rounded to BF16, and the denominator sums the rounded weights. A query's base
// is its largest score so far, so that the key with the most weight has exactly
// 1 and no rounding error.
template<int HD>
__global__ __launch_bounds__(HD / 2) void Attention(
    const std::uint16_t* query, const std::uint16_t* key,
    const std::uint16_t* value, std::uint16_t* output, const RowBounds* bounds,
    int rows, int chunk_rows, int heads, int key_value_heads, int window) {
  constexpr int kColumns = 4, kGroups = 2, kWaves = HD / 64;
  constexpr float kLog2e = 1.4426950408889634F;
  // Queries of a wave, and the keys of a lane.
  constexpr int kQueries = 32 / kWaves, kKeys = kQueries * 16 / 32;
  static_assert(kKeys == 4 || kKeys == 2);
  __shared__ Values partial[kWaves][kGroups][4][16];
  __shared__ unsigned weights[kGroups * 16][8];
  __shared__ float moved[kGroups * 16];
  const int lane = threadIdx.x % 32, slot = lane % 16, half = lane / 16;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 32);
  const int first = blockIdx.x * 32, head = blockIdx.y;
  const int kv_head = head / (heads / key_value_heads);
  const unsigned swizzled = Swizzle(slot);

  // The query and the keys of a tile whose weights this lane computes.
  const int mine = wave * kQueries + lane % kQueries;
  const int quarter = lane / kQueries;
  const auto range = [&](int row, int* low, int* high) {
    if (row >= rows) {
      *low = 1;
      *high = 0;
      return;
    }
    const RowBounds b = bounds[row];
    *low = b.begin;
    *high = static_cast<int>(b.end) - 1;
    if (window != 0) {
      *low = max(*low, row - window);
      *high = min(*high, row + window);
    }
  };
  int low, high;
  range(first + mine, &low, &high);
  // Rows between sequences have an empty range, so the block's own is found
  // from all of its queries.
  int begin = low <= high ? low : INT_MAX, stop = low <= high ? high + 1 : 0;
#pragma unroll
  for (int distance = 16; distance > 0; distance >>= 1) {
    begin = min(begin, __shfl_xor(begin, distance, 32));
    stop = max(stop, __shfl_xor(stop, distance, 32));
  }
  __shared__ int ends[kWaves][2];
  if (lane == 0) {
    ends[wave][0] = begin;
    ends[wave][1] = stop;
  }
  SynchronizeShared();
#pragma unroll
  for (int w = 0; w < kWaves; ++w) {
    begin = min(begin, ends[w][0]);
    stop = max(stop, ends[w][1]);
  }
  begin = __builtin_amdgcn_readfirstlane(begin) & ~15;
  stop = __builtin_amdgcn_readfirstlane(stop);

  Fragment q[kGroups][kColumns];
  Sums result[kGroups][kColumns];
#pragma unroll
  for (int g = 0; g < kGroups; ++g) {
    const int row = min(first + g * 16, rows - 16);
#pragma unroll
    for (int c = 0; c < kColumns; ++c) {
      q[g][c] = LoadFragment(query + std::size_t(head) * rows * HD + row * HD +
                                 (wave * kColumns + c) * 256,
                             slot);
      result[g][c] = Sums{};
    }
  }
  const std::size_t start =
      (std::size_t(kv_head) * rows + begin) * HD + wave * kColumns * 256;
  const std::uint16_t* k = key + start;
  const std::uint16_t* v = value + start;
  float base = -INFINITY, total = 0.0F;
  // With four waves in a group, the keys and values of the next tile replace
  // those of this one right after their last use, so that they arrive while the
  // waves wait for each other. With eight waves that is slower.
  constexpr bool kAhead = kWaves == 4;
  // Registers of the queries, results, weights and scores.
  constexpr int kFirst = kAhead ? 72 : 40;
  Fragment keys[kColumns], values[kColumns];
  const auto load = [&](Fragment& fragment, const std::uint16_t* from, int c) {
    Barrier();
    fragment = LoadFragment(from + c * 256, swizzled);
    Barrier();
  };
  const auto load_all = [&](Fragment (&fragments)[kColumns],
                            const std::uint16_t* from) {
#pragma unroll
    for (int c = 0; c < kColumns; ++c)
      fragments[c] = LoadFragment(from + c * 256, swizzled);
  };
  if (kAhead) {
    load_all(keys, k);
    load_all(values, v);
  }
  for (int tile = begin; tile < stop; tile += 16) {
    if (!kAhead)
      load_all(keys, k);
    // The last tile reloads itself.
    if (kAhead && tile + 16 < stop) {
      k += 16 * HD;
      v += 16 * HD;
    }
    Sums score[kGroups] = {Sums{}, Sums{}};
    // One register bank each for the three operands.
    Repeat<kColumns>([&](auto c) {
      Repeat<kGroups>([&](auto g) {
        ProductIn<8 + c * 8, kFirst + 1 + (g * kColumns + c) * 8,
                  kFirst + 134 + g * 8>(
            keys[c], q[g][c], score[g]);
      });
      if (kAhead)
        load(keys[c], k, c);
    });
#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
      partial[wave][g][half * 2][slot] = score[g].s0123;
      partial[wave][g][half * 2 + 1][slot] = score[g].s4567;
    }
    SynchronizeShared();

    // In a fixed order, so that all the lanes of a query agree.
    float s[kKeys];
    {
      const int at = quarter * kKeys / 4;
      Values sum = partial[0][mine / 16][at][mine % 16];
#pragma unroll
      for (int w = 1; w < kWaves; ++w)
        sum += partial[w][mine / 16][at][mine % 16];
#pragma unroll
      for (int i = 0; i < kKeys; ++i)
        s[i] = kKeys == 4 ? sum[i] : quarter % 2 == 0 ? sum[i] : sum[i + 2];
    }
    float top = -INFINITY;
#pragma unroll
    for (int i = 0; i < kKeys; ++i) {
      const int position = tile + quarter * kKeys + i;
      s[i] = position < low || position > high ? -INFINITY : s[i] * kLog2e;
      top = fmaxf(top, s[i]);
    }
#pragma unroll
    for (int distance = 16; distance >= kQueries; distance >>= 1)
      top = fmaxf(top, __shfl_xor(top, distance, 32));
    float scale = 1.0F;
    if (base == -INFINITY) {
      base = top;
    } else if (top > base) {
      scale = __builtin_amdgcn_exp2f(base - top);
      base = top;
      total *= scale;
    }
    // Before its first key a query has no base, and no weights either.
    const float shift = base == -INFINITY ? 0.0F : base;
#pragma unroll
    for (int i = 0; i < kKeys; i += 2) {
      const unsigned a =
          RoundToBf16(__builtin_amdgcn_exp2f(s[i] - shift)) & 0xffff0000U;
      const unsigned b =
          RoundToBf16(__builtin_amdgcn_exp2f(s[i + 1] - shift)) & 0xffff0000U;
      total += __uint_as_float(a) + __uint_as_float(b);
      weights[mine][(quarter * kKeys + i) / 2] = a >> 16U | b;
    }
    if (quarter == 0)
      moved[mine] = scale;
    SynchronizeShared();

    const float scales[kGroups] = {moved[slot], moved[16 + slot]};
    if (__builtin_amdgcn_ballot_w32(scales[0] != 1.0F || scales[1] != 1.0F) !=
        0) {
#pragma unroll
      for (int g = 0; g < kGroups; ++g)
#pragma unroll
        for (int c = 0; c < kColumns; ++c)
          result[g][c] *= scales[g];
    }
    Fragment p[kGroups];
#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
      const auto* words =
          reinterpret_cast<const HalfFragment*>(weights[g * 16 + slot]);
      p[g] = __builtin_shufflevector(words[0], words[1], 0, 1, 2, 3, 4, 5, 6, 7);
    }
    if (!kAhead)
      load_all(values, v);
    Repeat<kColumns>([&](auto c) {
      Repeat<kGroups>([&](auto g) {
        ProductIn<kFirst - 32 + c * 8, kFirst + 133 + g * 8,
                  kFirst + 66 + (g * kColumns + c) * 8>(
            values[c], p[g], result[g][c]);
      });
      if (kAhead)
        load(values[c], v, c);
    });
    if (!kAhead) {
      k += 16 * HD;
      v += 16 * HD;
    }
  }
  SynchronizeShared();
#pragma unroll
  for (int distance = 16; distance >= kQueries; distance >>= 1)
    total += __shfl_xor(total, distance, 32);
  if (quarter == 0)
    moved[mine] = 1.0F / total;
  SynchronizeShared();
#pragma unroll
  for (int g = 0; g < kGroups; ++g) {
    const int row = first + g * 16 + slot;
    if (row >= rows)
      continue;
    const int chunk = row / chunk_rows * chunk_rows;
    std::uint16_t* const packed = output + std::size_t(chunk) * heads * HD;
    const unsigned padded = PaddedRows(min(rows - chunk, chunk_rows));
    // A row between sequences attends to nothing. Its zeros are never read.
    const float scale = moved[g * 16 + slot];
#pragma unroll
    for (int c = 0; c < kColumns; ++c)
      StorePacked(packed, padded, row - chunk,
                  head * HD + (wave * kColumns + c) * 16 + half * 8,
                  scale < INFINITY ? result[g][c] * scale : Sums{});
  }
}

__global__ __launch_bounds__(kBlockThreads) void ScaledNorm(
    float* values, const std::uint16_t* weight, unsigned rows, float scale,
    float epsilon) {
  constexpr int kRuns = 4;
  constexpr unsigned kWidth = kRuns * 128;
  const unsigned row = blockIdx.x * (kBlockThreads / 16) + threadIdx.x / 16;
  const unsigned part = threadIdx.x % 16;
  if (row >= rows)
    return;
  float* const target = values + std::size_t{row} * kWidth + part * 8;
  Sums x[kRuns], squares = 0.0F;
#pragma unroll
  for (int i = 0; i < kRuns; ++i) {
    x[i] = LoadSums(target + i * 128) * scale;
    squares += x[i] * x[i];
  }
  const float norm =
      rsqrtf(SumHalf(squares) / static_cast<float>(kWidth) + epsilon);
#pragma unroll
  for (int i = 0; i < kRuns; ++i)
    Store(target + i * 128,
          x[i] * norm * LoadWeights(weight + (i * 16 + part) * 8));
}

__global__ __launch_bounds__(kTileThreads) void Gate(
    const std::uint16_t* weight, const std::uint16_t* input,
    const float* factor, int rows, std::uint16_t* output, int width,
    int inner) {
  const Tile tile = WaveTile();
  if (tile.row >= rows)
    return;
  Sums own[kTileFragments];
  Multiply<false>(weight, input, PaddedRows(rows), tile, width, inner, own);
  const int row = tile.row + tile.part * 16 + threadIdx.x % 16;
  if (row >= rows)
    return;
#pragma unroll
  for (int i = 0; i < kTileFragments; ++i) {
    const int c = tile.channel + i * 16 + threadIdx.x % 32 / 16 * 8;
    Sums x = own[i];
#pragma unroll
    for (int z = 0; z < 8; ++z)
      x[z] = GeluTanh(x[z]);
    StorePacked(output, PaddedRows(rows), row, c,
                x * LoadSums(factor + std::size_t(row) * width + c));
  }
}

// Sums 32 columns of a sequence. Each wave adds up every eighth row, counted
// from the first one, and the waves' sums are added in order.
__global__ __launch_bounds__(kBlockThreads) void SumRows(
    const float* projected, const std::uint32_t* bounds, float* sums,
    unsigned width) {
  constexpr unsigned kWaves = kBlockThreads / 32;
  __shared__ float shared[kWaves][32];
  const unsigned lane = threadIdx.x % 32, wave = threadIdx.x / 32;
  const unsigned column = blockIdx.y * 32 + lane;
  const unsigned end = bounds[blockIdx.x * 2 + 1];
  unsigned row = bounds[blockIdx.x * 2] + wave;
  float sum = 0.0F;
  for (; row + 3 * kWaves < end; row += 4 * kWaves) {
    float x[4];
#pragma unroll
    for (unsigned i = 0; i < 4; ++i)
      x[i] = projected[std::size_t{row + i * kWaves} * width + column];
#pragma unroll
    for (unsigned i = 0; i < 4; ++i)
      sum += x[i];
  }
  for (; row < end; row += kWaves)
    sum += projected[std::size_t{row} * width + column];
  shared[wave][lane] = sum;
  __syncthreads();
  if (wave != 0)
    return;
#pragma unroll
  for (unsigned w = 1; w < kWaves; ++w)
    sum += shared[w][lane];
  sums[std::size_t{blockIdx.x} * width + column] = sum;
}

bool Supported(const Chunk& chunk) {
  return chunk.count != 0 && chunk.rows % 16 == 0 && chunk.count % 16 == 0 &&
         chunk.first % 16 == 0 && chunk.first + chunk.count <= chunk.rows;
}
bool Supported(const QkvLayout& layout) {
  return (layout.head_dim == 256 || layout.head_dim == 512) &&
         layout.num_key_value_heads != 0 &&
         layout.num_heads % layout.num_key_value_heads == 0;
}

}  // namespace

void LaunchEmbeddingLookup(const void* table, const std::uint32_t* token_ids,
                           float* state, void* embeddings, std::size_t rows,
                           std::size_t hidden, float scale,
                           hipStream_t stream) {
  EmbeddingLookup<<<static_cast<unsigned>(rows), kBlockThreads, 0, stream>>>(
      static_cast<const std::uint16_t*>(table), token_ids, state,
      static_cast<std::uint16_t*>(embeddings), static_cast<std::uint32_t>(rows),
      static_cast<std::uint32_t>(hidden), scale);
}

void PackQkvWeights(const std::uint16_t* weight, const QkvLayout& layout,
                    std::uint32_t inner, std::uint16_t* packed) {
  const std::uint32_t paired =
      (layout.num_heads + layout.num_key_value_heads) * layout.head_dim;
  const std::uint32_t channels =
      paired + layout.num_key_value_heads * layout.head_dim;
  for (std::uint32_t channel = 0; channel < channels; ++channel) {
    const std::uint32_t in_head = channel % layout.head_dim;
    const std::uint32_t row =
        channel < paired
            ? channel - in_head + PairedChannel(in_head, layout.head_dim)
            : channel;
    for (std::uint32_t k = 0; k < inner; k += 8)
      std::memcpy(packed + PackedIndex(channels, channel, k),
                  weight + std::size_t{row} * inner + k, 16);
  }
}

bool LaunchQkv(const void* weight, const void* input, const void* query_norm,
               const void* key_norm, const float* rotary,
               const RowBounds* bounds, void* query, void* key, void* value,
               Chunk chunk, const QkvLayout& layout, std::uint32_t inner,
               float epsilon, hipStream_t stream) {
  if (!Supported(layout) || !Supported(chunk))
    return false;
  dim3 grid = ProjectionGrid(chunk.count, 64, inner);
  const std::size_t offset = std::size_t{chunk.first} * layout.head_dim;
  grid.y = layout.num_heads + 2 * layout.num_key_value_heads;
  const auto launch = [&](auto width) {
    Qkv<width><<<grid, unsigned{width()}, 0, stream>>>(
        static_cast<const std::uint16_t*>(weight),
        static_cast<const std::uint16_t*>(input),
        static_cast<const std::uint16_t*>(query_norm),
        static_cast<const std::uint16_t*>(key_norm), rotary,
        bounds + chunk.first,
        static_cast<std::uint16_t*>(query) + offset,
        static_cast<std::uint16_t*>(key) + offset,
        static_cast<std::uint16_t*>(value) + offset,
        static_cast<int>(chunk.count), static_cast<int>(chunk.rows),
        static_cast<int>(layout.num_heads),
        static_cast<int>(layout.num_key_value_heads), static_cast<int>(inner),
        epsilon);
  };
  if (layout.head_dim == 256)
    launch(std::integral_constant<unsigned, 256>{});
  else
    launch(std::integral_constant<unsigned, 512>{});
  return true;
}

bool LaunchAttention(const void* query, const void* key, const void* value,
                     void* output, const RowBounds* bounds, std::uint32_t rows,
                     std::uint32_t chunk_rows, const QkvLayout& layout, std::uint32_t window,
                     hipStream_t stream) {
  if (!Supported(layout) || !Supported(Chunk{rows, 0, rows}) ||
      chunk_rows == 0 || chunk_rows % 32 != 0)
    return false;
  const dim3 grid(static_cast<unsigned>((rows + 31) / 32), layout.num_heads);
  const auto launch = [&](auto width) {
    Attention<width><<<grid, unsigned{width() / 2}, 0, stream>>>(
        static_cast<const std::uint16_t*>(query),
        static_cast<const std::uint16_t*>(key),
        static_cast<const std::uint16_t*>(value),
        static_cast<std::uint16_t*>(output), bounds,
        static_cast<int>(rows), static_cast<int>(chunk_rows),
        static_cast<int>(layout.num_heads),
        static_cast<int>(layout.num_key_value_heads), static_cast<int>(window));
  };
  if (layout.head_dim == 256)
    launch(std::integral_constant<unsigned, 256>{});
  else
    launch(std::integral_constant<unsigned, 512>{});
  return true;
}

void LaunchScaledNorm(float* values, const void* weight, std::size_t rows,
                      std::uint32_t width, float scale, float epsilon,
                      hipStream_t stream) {
  if (width != 512)
    throw std::invalid_argument("EmbeddingGemma 2 norm width");
  ScaledNorm<<<static_cast<unsigned>(rows + 15) / 16, kBlockThreads, 0,
               stream>>>(values, static_cast<const std::uint16_t*>(weight),
                         static_cast<unsigned>(rows), scale, epsilon);
}

void LaunchGate(const void* weight, const void* input, const float* factor,
                std::size_t rows, void* output, std::uint32_t width,
                std::uint32_t inner, hipStream_t stream) {
  Gate<<<ProjectionGrid(rows, width, inner), kTileThreads, 0, stream>>>(
      static_cast<const std::uint16_t*>(weight),
      static_cast<const std::uint16_t*>(input), factor, static_cast<int>(rows),
      static_cast<std::uint16_t*>(output), static_cast<int>(width),
      static_cast<int>(inner));
}

void LaunchSumRows(const float* projected, const std::uint32_t* bounds,
                   float* sums, std::size_t sequences, std::uint32_t width,
                   hipStream_t stream) {
  if (width % 32 != 0)
    throw std::invalid_argument("EmbeddingGemma 2 embedding width");
  const dim3 grid(static_cast<unsigned>(sequences), width / 32);
  SumRows<<<grid, kBlockThreads, 0, stream>>>(projected, bounds, sums, width);
}

}  // namespace gufo::models::embedding_gemma2::hip
