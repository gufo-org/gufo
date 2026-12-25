#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp"

// qwen4exp QSA indexer block selection: indexer scores, top-k marks with
// exact repair, and the deep prompt-row path (SelectBlocksDeep).

namespace gufo::models::qwen4exp::rocm {

namespace {

// Keep indexer queries in F32: narrowing them before ranking can swap blocks
// at the selection boundary. A thread scores one key, reusing it across all
// four heads. Preserve the original wave32 F32 accumulation and reduction
// tree: even tiny changes can exchange blocks at the top-k boundary.
constexpr std::uint32_t kSelectHeads = 4;

constexpr std::uint32_t kSelectDim = 128;

/// SelectScoreKernel's score of key block `b` for one query row (kSelectHeads
/// x kSelectDim F32 values). SelectMarkKernel<.., true> rescores boundary
/// blocks with the same function, so both produce bitwise the same sums.
__device__ __forceinline__ float SelectScoreBlock(const float* row_query,
                                                  const __half* blocks,
                                                  std::uint32_t b) {
#pragma clang fp reassociate(off)
  // Load both stored halves together. Unpacking preserves their exact F32
  // values while avoiding a separate narrow memory load for each component.
  std::uint32_t key[kSelectDim / 2];
#pragma unroll
  for (unsigned i = 0; i < kSelectDim / 2; ++i)
    key[i] = reinterpret_cast<const std::uint32_t*>(
        blocks)[std::size_t{b} * kSelectDim / 2 + i];
  float total = 0.0F;
#if __clang_major__ >= 23
  // Newer LLVM versions hoist queries from all four unrolled heads,
  // overflowing the scalar register file. LLVM 23 also spills into private
  // memory. Keep one head live without changing the FMA or reduction order.
#pragma unroll 1
#else
#pragma unroll
#endif
  for (unsigned h = 0; h < kSelectHeads; ++h) {
    __builtin_amdgcn_sched_barrier(0);
    const auto* query = row_query + std::size_t{h} * kSelectDim;
    float partial[32];
#pragma unroll
    for (unsigned lane = 0; lane < 32; ++lane) {
      float dot = 0.0F;
#pragma unroll
      for (unsigned i = 0; i < 4; ++i) {
        const auto bits = static_cast<unsigned short>(
            key[(lane + i * 32) / 2] >> ((lane & 1) * 16));
        dot = fmaf(query[lane + i * 32], __half2float(__ushort_as_half(bits)),
                   dot);
      }
      partial[lane] = dot;
      // Bound query-load hoisting: keeping all 128 scalar values live spills
      // registers on gfx1151. Scheduling groups retain every FMA and sum.
      if ((lane + 1) % 16 == 0)
        __builtin_amdgcn_sched_barrier(0);
    }
#pragma unroll
    for (unsigned delta = 16; delta; delta >>= 1) {
#pragma unroll
      for (unsigned lane = 0; lane < delta; ++lane)
        partial[lane] += partial[lane + delta];
    }
    total += fmaxf(partial[0], 0.0F);
  }
  return total;
}

/// Block scores for decode and verification rows (kRows: the rows of a
/// multi-session batch), with a fixed number of workgroups per row (grid.y)
/// striding over the blocks: a graph sized for the whole context would
/// otherwise launch a wave per 32 of its max_blocks in every row, nearly all
/// of them empty at ordinary depths. Each score is SelectScoreBlock's. The
/// pointers are restrict: the score stores cannot clobber the queries, which
/// stay scalar loads inside the loop (otherwise every lane loads them).
template<bool kRows = false>
__global__ void SelectScoreKernel(
    const float* __restrict__ q, const __half* __restrict__ blocks,
    float* __restrict__ scores, const std::uint32_t* __restrict__ start_pos,
    std::uint32_t first_token, std::uint32_t ratio, std::uint32_t budget,
    std::uint32_t max_blocks, [[maybe_unused]] AttentionBatchTable table = {}) {
  const auto t0 = blockIdx.x;
  if constexpr (kRows)
    blocks = table.sessions[table.rows[t0].session].blocks;
  const std::uint32_t complete = min(
      (BatchPosition<kRows>(table, start_pos, t0) + first_token + 1) / ratio,
      max_blocks);
  if (complete <= budget)
    return;
  const float* row_query = q + std::size_t{t0} * kSelectHeads * kSelectDim;
  float* row_scores = scores + std::size_t{t0} * max_blocks;
  for (std::uint32_t base = blockIdx.y * blockDim.x; base < complete;
       base += gridDim.y * blockDim.x) {
    const std::uint32_t b = base + threadIdx.x;
    if (b < complete)
      row_scores[b] = SelectScoreBlock(row_query, blocks, b);
  }
}

// Indexer scores on the matrix cores, for prompt passes (SelectBlocks picks it
// above 8 rows; decode and draft verification keep SelectScoreKernel). A
// workgroup takes 32 rows (8 waves x 16 query rows: 4 rows x 4 heads) and
// sweeps up to kSelChunks x 128 key blocks staged through LDS. Queries enter as
// one f16 product, accumulated in f32: within about 5e-3 (relative) of
// SelectScoreKernel's F32 sums, not bit-identical (blocks at the top-k boundary
// can swap). Each row's arithmetic is the same however rows are grouped into
// launches. SelectMarkKernel<.., true> restores the exact selection: the last
// row tile also records each key dimension's largest magnitude (F16 bits) in
// key_max, which bounds every score's error (see kSelErrAcc).
constexpr std::uint32_t kSelTok = 32;
constexpr std::uint32_t kSelKeys = 128;
constexpr std::uint32_t kSelKStride = kSelectDim + 8;
constexpr std::uint32_t kSelChunks = 8;

// kEmit (SelectBlocksDeep): instead of storing scores, append each block
// whose score reaches its row's floor to the row's candidates. Otherwise,
// with `rows`, only tiles holding a row SelectBlocksDeep handed back run,
// and key_max is not tracked (the deep pass supplies it).
// kSample (SelectBlocksDeep): `blocks` holds gathered sample keys, column b
// is key block candidates[b] (increasing), and each row's scores land in
// `scores` with row stride max_blocks.
template<bool kEmit = false, bool kSample = false>
__global__ __launch_bounds__(256) void SelectScoreWmmaKernel(
    const float* q, const __half* blocks, float* scores, std::uint32_t n_tokens,
    const std::uint32_t* start_pos, std::uint32_t first_token,
    std::uint32_t ratio, std::uint32_t budget, std::uint32_t max_blocks,
    std::uint32_t grid_blocks, std::uint32_t* key_max,
    SelectDeepRow* rows = nullptr, std::uint32_t* candidates = nullptr) {
  __shared__ __attribute__((aligned(16))) __half k_lds[kSelKeys * kSelKStride];
  __shared__ std::uint32_t dim_max[kSelectDim];
  __shared__ std::uint32_t tile_live;
  if (rows != nullptr) {
    // Uniform over the workgroup: does any of its rows take this sweep?
    if (threadIdx.x == 0)
      tile_live = 0;
    __syncthreads();
    const std::uint32_t tok = blockIdx.x * kSelTok + threadIdx.x;
    if (threadIdx.x < kSelTok && tok < n_tokens &&
        (rows[tok].handed != 0) != kEmit)
      tile_live = 1;
    __syncthreads();
    if (tile_live == 0)
      return;
  }
  // The last row tile stages every key any row of this launch scores.
  const bool track_max =
      !kSample && rows == nullptr && blockIdx.x + 1 == gridDim.x;
  if (track_max && threadIdx.x < kSelectDim)
    dim_max[threadIdx.x] = 0;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wave = tid >> 5U;
  const std::uint32_t sub = lane & 15U;
  const std::uint32_t half_id = lane >> 4U;
  const std::uint32_t tok0 = blockIdx.x * kSelTok;
  const std::uint32_t start = *start_pos + first_token;
  // A fragment: lane sub holds query row sub = (token sub / 4, head sub % 4).
  const std::uint32_t row_tok = tok0 + wave * 4U + sub / 4U;
  const bool row_live = row_tok < n_tokens;
  const float* q_row =
      q + ((static_cast<std::size_t>(row_live ? row_tok : 0) * kSelectHeads) +
           (sub % 4U)) *
              kSelectDim;
  WmmaHalfFrag qh[kSelectDim / 16];
#pragma unroll
  for (std::uint32_t ks = 0; ks < kSelectDim / 16; ++ks) {
#if defined(__GFX12__)
#pragma unroll
    for (std::uint32_t j = 0; j < 8; j += 4) {
      const float4 v = row_live ? *reinterpret_cast<const float4*>(
                                      q_row + (ks * 16) + (half_id * 8) + j)
                                : float4{0, 0, 0, 0};
      const float f[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (std::uint32_t u = 0; u < 4; ++u) {
        qh[ks][j + u] = static_cast<_Float16>(f[u]);
      }
    }
#else
#pragma unroll
    for (std::uint32_t j = 0; j < 16; j += 4) {
      const float4 v =
          row_live ? *reinterpret_cast<const float4*>(q_row + (ks * 16) + j)
                   : float4{0, 0, 0, 0};
      const float f[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (std::uint32_t u = 0; u < 4; ++u) {
        qh[ks][j + u] = static_cast<_Float16>(f[u]);
      }
    }
#endif
  }
  const std::uint32_t last_tok = min(tok0 + kSelTok, n_tokens) - 1U;
  const std::uint32_t limit =
      kSample
          ? grid_blocks
          : min(min((start + last_tok + 1U) / ratio, max_blocks), grid_blocks);
  const std::uint32_t key_base = blockIdx.y * kSelKeys * kSelChunks;
  for (std::uint32_t c = 0; c < kSelChunks; ++c) {
    const std::uint32_t k0 = key_base + (c * kSelKeys);
    if (k0 >= limit)
      break;  // uniform over the workgroup
    __syncthreads();
    for (std::uint32_t i = tid; i < kSelKeys * (kSelectDim / 8); i += 256) {
      const std::uint32_t kb = i / (kSelectDim / 8);
      const std::uint32_t part = i % (kSelectDim / 8);
      uint4 v = {0, 0, 0, 0};
      if (k0 + kb < limit)
        v = reinterpret_cast<const uint4*>(
            blocks + (static_cast<std::size_t>(k0 + kb) * kSelectDim))[part];
      *reinterpret_cast<uint4*>(&k_lds[(kb * kSelKStride) + (part * 8)]) = v;
      if (track_max) {
        // F16 magnitude bits order like their values (NaN above infinity).
        const std::uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (std::uint32_t j = 0; j < 4; ++j) {
          atomicMax(&dim_max[(part * 8) + (2 * j)], w[j] & 0x7FFFU);
          atomicMax(&dim_max[(part * 8) + (2 * j) + 1], (w[j] >> 16) & 0x7FFFU);
        }
      }
    }
    __syncthreads();
#pragma unroll 1
    for (std::uint32_t ct = 0; ct < kSelKeys / 16; ++ct) {
      v8f acc = {};
      const __half* kr = k_lds + (((ct * 16) + sub) * kSelKStride);
#pragma unroll
      for (std::uint32_t ks = 0; ks < kSelectDim / 16; ++ks) {
        const WmmaHalfFrag kf = LoadFrag(kr + (ks * 16));
        acc = Wmma(qh[ks], kf, acc);
      }

      const std::uint32_t b = k0 + (ct * 16) + sub;
#if defined(__GFX12__)
      // D fragment on gfx12: half_id owns rows half_id*8 + 0..7, which are
      // two complete tokens (4 heads each) with no cross-half shuffle.
#pragma unroll
      for (std::uint32_t lt = 0; lt < 2; ++lt) {
        const float part_sum =
            (fmaxf(acc[4 * lt + 0], 0.0F) + fmaxf(acc[4 * lt + 1], 0.0F)) +
            (fmaxf(acc[4 * lt + 2], 0.0F) + fmaxf(acc[4 * lt + 3], 0.0F));
        const std::uint32_t tok = tok0 + (wave * 4U) + (half_id * 2U) + lt;
        if (tok < n_tokens) {
          const std::uint32_t complete = (start + tok + 1U) / ratio;
          if constexpr (kSample) {
            if (b < limit && complete > budget && candidates[b] < complete)
              scores[(static_cast<std::size_t>(tok) * max_blocks) + b] =
                  part_sum;
          } else if (complete > budget && b < complete && b < max_blocks) {
            if constexpr (kEmit) {
              SelectDeepRow& row = rows[tok];
              if (row.handed == 0 && part_sum >= row.floor) {
                const std::uint32_t slot = atomicAdd(&row.count, 1U);
                if (slot < kSelectDeepCandidates)
                  candidates[(static_cast<std::size_t>(tok) *
                              kSelectDeepCandidates) +
                             slot] = b;
              }
            } else {
              scores[(static_cast<std::size_t>(tok) * max_blocks) + b] =
                  part_sum;
            }
          }
        }
      }
#else
      // D fragment: acc[i] is row 2i + half_id, column sub. Token t holds
      // rows 4t..4t+3 (its four heads): two in each half of the wave.
#pragma unroll
      for (std::uint32_t t = 0; t < 4; ++t) {
        float part_sum =
            fmaxf(acc[2 * t], 0.0F) + fmaxf(acc[(2 * t) + 1], 0.0F);
        part_sum += __shfl_xor(part_sum, 16, 32);
        const std::uint32_t tok = tok0 + (wave * 4U) + t;
        if (half_id == 0 && tok < n_tokens) {
          const std::uint32_t complete = (start + tok + 1U) / ratio;
          if constexpr (kSample) {
            if (b < limit && complete > budget && candidates[b] < complete)
              scores[(static_cast<std::size_t>(tok) * max_blocks) + b] =
                  part_sum;
          } else if (complete > budget && b < complete && b < max_blocks) {
            if constexpr (kEmit) {
              SelectDeepRow& row = rows[tok];
              if (row.handed == 0 && part_sum >= row.floor) {
                const std::uint32_t slot = atomicAdd(&row.count, 1U);
                if (slot < kSelectDeepCandidates)
                  candidates[(static_cast<std::size_t>(tok) *
                              kSelectDeepCandidates) +
                             slot] = b;
              }
            } else {
              scores[(static_cast<std::size_t>(tok) * max_blocks) + b] =
                  part_sum;
            }
          }
        }
      }
#endif
    }
  }
  if (track_max) {
    __syncthreads();
    if (threadIdx.x < kSelectDim)
      atomicMax(&key_max[threadIdx.x], dim_max[threadIdx.x]);
  }
}

// Error bound of SelectScoreWmmaKernel against SelectScoreKernel, per head:
// |wmma - exact| <= sum_i (|q_i - f16(q_i)| + kSelErrAcc |q_i| + kSelErrAbs)
// kmax_i, where kmax_i bounds key dimension i. The first term is the F16
// query's own rounding; F16 x F16 products are exact in F32; each side's F32
// accumulation of 128 products, its head ReLU and the four-head sum add below
// 160 * 2^-24 relative even if the matrix cores truncate, under 270 * 2^-24.
// kSelErrAcc = 2^-15 keeps a margin over both.
constexpr float kSelErrAcc = 1.0F / 32768.0F;
constexpr float kSelErrAbs = 1.0F / 16777216.0F;
// Rows whose boundary band exceeds this many blocks rescore it in place and
// rank the whole row again.
constexpr std::uint32_t kSelBand = 1024;
// F16 queries overflow at 65520; rows reaching this magnitude rescore exactly.
constexpr float kSelQueryLimit = 65504.0F;

// Query rows staged for SelectScoreHead: one padding float per head keeps the
// four heads read together on distinct LDS banks.
constexpr std::uint32_t kSelQueryStride = kSelectDim + 1;

/// One head's ReLU term of SelectScoreBlock, with bitwise the same F32
/// operations: summing the four heads' terms onto 0 in head order reproduces
/// SelectScoreBlock's total. The pairwise tree (partial[l] += partial[l + d]
/// for d = 16 .. 1) is evaluated depth first, so few partial sums are live:
/// SelectMarkKernel keeps its occupancy.
__device__ __forceinline__ float SelectScoreHead(const float* query,
                                                 const __half* key) {
#pragma clang fp reassociate(off)
  const auto leaf = [&](unsigned lane) {
    float dot = 0.0F;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i)
      dot = fmaf(query[lane + i * 32], __half2float(key[lane + i * 32]), dot);
    return dot;
  };
  const auto s16 = [&](unsigned l) { return leaf(l) + leaf(l + 16); };
  const auto s8 = [&](unsigned l) {
    const float a = s16(l);
    __builtin_amdgcn_sched_barrier(0);
    const float b = s16(l + 8);
    __builtin_amdgcn_sched_barrier(0);
    return a + b;
  };
  const auto s4 = [&](unsigned l) {
    const float a = s8(l);
    __builtin_amdgcn_sched_barrier(0);
    const float b = s8(l + 4);
    __builtin_amdgcn_sched_barrier(0);
    return a + b;
  };
  const float s2_0 = s4(0) + s4(2);
  const float s2_1 = s4(1) + s4(3);
  return fmaxf(s2_0 + s2_1, 0.0F);
}

/// Per-thread share of a row's score error bound (see kSelErrAcc), reduced
/// per wave into wave_sums; infinite for rows the matrix cores cannot score.
/// Also stages the row's queries for SelectScoreHead. Issued before the
/// threshold search so its loads overlap it.
template<std::uint32_t kBlock>
__device__ void StageRowBound(const float* row_q, const std::uint32_t* key_max,
                              float* query, float* wave_sums) {
  float bound = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < kSelectHeads * kSelectDim;
       i += kBlock) {
    const float value = row_q[i];
    query[(i / kSelectDim * kSelQueryStride) + (i % kSelectDim)] = value;
    const float a = fabsf(value);
    // The F16 query's own rounding error, then the accumulation terms.
    const float rounding =
        fabsf(value - static_cast<float>(static_cast<_Float16>(value)));
    const std::uint32_t bits = key_max[i % kSelectDim];
    const float k_mag =
        bits >= 0x7C00U
            ? INFINITY
            : __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
    bound += a < kSelQueryLimit
                 ? (rounding + (kSelErrAcc * a) + kSelErrAbs) * k_mag
                 : INFINITY;
  }
#pragma unroll
  for (int offset = 16; offset != 0; offset >>= 1)
    bound += XorLane(bound, offset);
  if ((threadIdx.x & 31U) == 0)
    wave_sums[threadIdx.x >> 5U] = bound;
}

/// SelectMarkKernel<.., true>'s band repair for one row (see there). Writes
/// the mask words and returns true, or, when the band exceeds kSelBand blocks,
/// stores the band's exact scores, clears the words and returns false.
template<std::uint32_t kBlock>
__device__ bool RepairSelection(std::uint32_t* words, float* row_scores,
                                const float* query, const __half* blocks,
                                std::uint32_t complete, std::uint32_t budget,
                                std::uint32_t threshold, std::uint32_t* band,
                                float* band_score, float* wave_sums,
                                std::uint32_t* band_count,
                                std::uint32_t* high_count, bool aligned) {
  // StageRowBound's wave sums; the threshold search synchronized since.
  float bound = 0.0F;
  for (std::uint32_t w = 0; w < kBlock / 32; ++w)
    bound += wave_sums[w];
  // Twice the per-score bound, widened for the bound's own F32 rounding.
  const float width = 2.0F * 1.001F * bound;
  const float center = __uint_as_float(threshold);
  float lo = center - width;
  float hi = center + width;
  if (!(width <= 3.0e38F)) {
    lo = -INFINITY;
    hi = INFINITY;
  }
  std::uint32_t highs = 0;
  const auto classify = [&](float v, std::uint32_t b, std::uint32_t& bits) {
    if (v > hi) {
      bits |= 1U << (b % 32);
    } else if (v >= lo) {
      const std::uint32_t slot = atomicAdd(band_count, 1U);
      if (slot < kSelBand)
        band[slot] = b;
    }
  };
  for (std::uint32_t w = threadIdx.x; w * 32 < complete; w += kBlock) {
    const std::uint32_t b0 = w * 32;
    std::uint32_t bits = 0;
    if (b0 + 31 < complete && aligned) {
      float4 v[8];
#pragma unroll
      for (std::uint32_t j = 0; j < 8; ++j)
        v[j] = reinterpret_cast<const float4*>(row_scores + b0)[j];
#pragma unroll
      for (std::uint32_t j = 0; j < 8; ++j) {
        classify(v[j].x, b0 + (4 * j), bits);
        classify(v[j].y, b0 + (4 * j) + 1, bits);
        classify(v[j].z, b0 + (4 * j) + 2, bits);
        classify(v[j].w, b0 + (4 * j) + 3, bits);
      }
    } else {
      for (std::uint32_t j = 0; j < 32 && b0 + j < complete; ++j)
        classify(row_scores[b0 + j], b0 + j, bits);
    }
    words[w] = bits;
    highs += __popc(bits);
  }
  if (highs != 0)
    atomicAdd(high_count, highs);
  __syncthreads();
  const std::uint32_t m = *band_count;
  if (m <= kSelBand) {
    // Four lanes per block, one head each, summed in head order.
    const std::uint32_t head = threadIdx.x % kSelectHeads;
    const std::uint32_t group = threadIdx.x & ~(kSelectHeads - 1);
    for (std::uint32_t i0 = 0; i0 < m; i0 += kBlock / kSelectHeads) {
      const std::uint32_t i = i0 + (threadIdx.x / kSelectHeads);
      const std::uint32_t b = band[min(i, m - 1)];
      const float term =
          SelectScoreHead(query + (head * kSelQueryStride),
                          blocks + (std::size_t{b} * kSelectDim));
      float total = 0.0F;
#pragma unroll
      for (std::uint32_t h = 0; h < kSelectHeads; ++h)
        total += __shfl(term, static_cast<int>((group + h) & 31U), 32);
      if (head == 0 && i < m) {
        band_score[i] = total;
        row_scores[b] = total;
      }
    }
    __syncthreads();
    // Fewer than `budget` scores exceed the threshold, so rank >= 1 remains.
    const std::uint32_t rank_limit = budget - *high_count;
    for (std::uint32_t i = threadIdx.x; i < m; i += kBlock) {
      const float s = band_score[i];
      const std::uint32_t b = band[i];
      std::uint32_t rank = 0;
      for (std::uint32_t j = 0; j < m; ++j) {
        const float other = band_score[j];
        rank += (other > s || (other == s && band[j] < b)) ? 1U : 0U;
      }
      if (rank < rank_limit)
        atomicOr(&words[b / 32], 1U << (b % 32));
    }
    return true;
  }
  for (std::uint32_t b = threadIdx.x; b < complete; b += kBlock) {
    const float v = row_scores[b];
    if (v >= lo && v <= hi) {
      float total = 0.0F;
      for (std::uint32_t h = 0; h < kSelectHeads; ++h)
        total += SelectScoreHead(query + (h * kSelQueryStride),
                                 blocks + (std::size_t{b} * kSelectDim));
      row_scores[b] = total;
    }
  }
  __threadfence_block();
  __syncthreads();
  for (std::uint32_t w = threadIdx.x; w * 32 < complete; w += kBlock)
    words[w] = 0;
  __syncthreads();
  return false;
}

/// Locate a descending histogram rank cooperatively over kBins bins with a
/// kBlock-thread block. Each thread owns consecutive bins (threads past the
/// bins own none); state receives the bin, its remaining rank and count.
template<std::uint32_t kBins, std::uint32_t kBlock>
__device__ void FindHistogramThreshold(const std::uint32_t* histogram,
                                       std::uint32_t wanted,
                                       std::uint32_t* wave_sums,
                                       std::uint32_t* state) {
  constexpr std::uint32_t kBinsPerThread = kBins >= kBlock ? kBins / kBlock : 1;
  static_assert(kBins % kBinsPerThread == 0, "bins split evenly");
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t wave = threadIdx.x >> 5;
  const bool owner = threadIdx.x < kBins / kBinsPerThread;
  const std::uint32_t first =
      owner ? kBins - 1 - threadIdx.x * kBinsPerThread : 0;
  std::uint32_t count = 0;
  if (owner) {
#pragma unroll
    for (std::uint32_t j = 0; j < kBinsPerThread; ++j)
      count += histogram[first - j];
  }
  std::uint32_t inclusive = count;
#pragma unroll
  for (std::uint32_t distance = 1; distance < 32; distance *= 2) {
    const std::uint32_t other = __shfl_up(inclusive, distance);
    if (lane >= distance)
      inclusive += other;
  }
  if (lane == 31)
    wave_sums[wave] = inclusive;
  __syncthreads();
  std::uint32_t before = inclusive - count;
  for (std::uint32_t w = 0; w < wave; ++w)
    before += wave_sums[w];
  if (owner && before < wanted && before + count >= wanted) {
    for (std::uint32_t j = 0; j < kBinsPerThread; ++j) {
      const std::uint32_t bin = first - j;
      const std::uint32_t bin_count = histogram[bin];
      if (before + bin_count >= wanted) {
        state[0] = bin;
        state[1] = wanted - before;
        state[2] = bin_count;
        break;
      }
      before += bin_count;
    }
  }
  __syncthreads();
}

/// Exact top-k over non-negative score bits. A sample chooses a histogram
/// window; a clipped threshold falls back to the full key range. At most
/// 4096 candidates are refined in LDS; larger bins use the original scores.
/// Every score participates, and the final mask keeps lowest-index ties.
/// Narrow batches use 1,024 threads per row: a single row's passes over its
/// scores are bound by how much one block keeps in flight.
/// kRepair ranks SelectScoreWmmaKernel's scores, then rescores with
/// SelectScoreBlock every block within twice the error bound of the
/// threshold. Blocks above that band are in the exact top-k and blocks below
/// it are out, so ranking the band by exact score (lowest index first among
/// ties) reproduces SelectScoreKernel's selection bit for bit. Band scores are
/// written back, so the stored scores rank to the returned mask.
template<std::uint32_t kBlock, bool kRepair = false, bool kRows = false>
__device__ __forceinline__ void MarkBlocks(
    std::uint32_t* mask, float* scores, const std::uint32_t* start_pos,
    std::uint32_t first_token, std::uint32_t ratio, std::uint32_t budget,
    std::uint32_t mask_words, std::uint32_t max_blocks, const float* q,
    const __half* blocks, const std::uint32_t* key_max,
    AttentionBatchTable table) {
  __shared__ std::uint32_t candidates[4096];
  __shared__ std::uint32_t hist[256];
  __shared__ std::uint32_t candidate_count;
  __shared__ std::uint32_t wave_ties[kBlock / 32];
  __shared__ std::uint32_t state[3];  // threshold, remaining, bin count
  __shared__ std::uint32_t band_count;
  __shared__ std::uint32_t high_count;
  __shared__ float band_score[kRepair ? kSelBand : 1];
  __shared__ float wave_sums[kBlock / 32];
  __shared__ float row_query[kRepair ? kSelectHeads * kSelQueryStride : 1];
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t pos =
      BatchPosition<kRows>(table, start_pos, t) + first_token;
  // Only max_blocks scores exist per row (see SelectScoreKernel).
  const std::uint32_t complete = min((pos + 1) / ratio, max_blocks);
  std::uint32_t* words = mask + static_cast<std::size_t>(t) * mask_words;
  for (std::uint32_t w = threadIdx.x; w < mask_words; w += blockDim.x) {
    words[w] = complete <= budget ? 0xFFFFFFFFu : 0u;
  }
  if (complete <= budget) {
    return;
  }
  const auto* sc = reinterpret_cast<const std::uint32_t*>(
      scores + static_cast<std::size_t>(t) * max_blocks);
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t wave = threadIdx.x >> 5;
  // Short rows already fit the original histogram cheaply.
  const bool windowed = complete >= 4096;
  std::uint32_t threshold = 0;
  std::uint32_t remaining = 0;
  const auto find_threshold = [&] {
    __syncthreads();  // a second search reuses the shared state
    std::uint32_t maximum = 0;
    if (windowed) {
      maximum = threadIdx.x < min(complete, kThreads) ? sc[threadIdx.x] : 0u;
#pragma unroll
      for (unsigned offset = 16; offset > 0; offset /= 2)
        maximum = max(maximum, XorLane(maximum, offset));
      if (lane == 0)
        wave_ties[wave] = maximum;
      __syncthreads();
      for (unsigned w = 0; w < kBlock / 32; ++w)
        maximum = max(maximum, wave_ties[w]);
    }
    // Finer bins reduce contention among scores with similar exponents.
    // The sample only places the window: clipped tails are still counted.
    unsigned prefix_bits = windowed ? 14 : 20;
    unsigned base =
        (maximum >> prefix_bits) > 2047 ? (maximum >> prefix_bits) - 2047 : 0;
    if (threadIdx.x == 0)
      candidate_count = 0;
    // Visit every score of the row. Aligned rows give each thread four
    // 16-byte loads per step, issued before any of them is used.
    const auto for_each_score = [&](auto&& visit) {
      constexpr std::uint32_t kLoads = 4;
      constexpr std::uint32_t kStep = kLoads * 4;
      for (std::uint32_t b = threadIdx.x * kStep; b < complete;
           b += blockDim.x * kStep) {
        if (b + kStep - 1 < complete && max_blocks % 4 == 0) {
          uint4 v[kLoads];
#pragma unroll
          for (std::uint32_t j = 0; j < kLoads; ++j)
            v[j] = *reinterpret_cast<const uint4*>(sc + b + (j * 4));
#pragma unroll
          for (std::uint32_t j = 0; j < kLoads; ++j) {
            visit(v[j].x);
            visit(v[j].y);
            visit(v[j].z);
            visit(v[j].w);
          }
        } else {
          for (std::uint32_t j = 0; j < kStep && b + j < complete; ++j)
            visit(sc[b + j]);
        }
      }
    };
    for (unsigned attempt = 0; attempt < 2; ++attempt) {
      for (unsigned i = threadIdx.x; i < 4096; i += blockDim.x)
        candidates[i] = 0;
      __syncthreads();
      const auto bin = [&](std::uint32_t value) {
        const auto key = value >> prefix_bits;
        return key > base ? min(key - base, 4095u) : 0u;
      };
      for_each_score(
          [&](std::uint32_t v) { atomicAdd(&candidates[bin(v)], 1u); });
      __syncthreads();
      FindHistogramThreshold<4096, kBlock>(candidates, budget, wave_ties,
                                           state);
      if (!windowed || attempt != 0 ||
          (state[0] != 4095 && (state[0] != 0 || base == 0)))
        break;
      // A clipped threshold needs a histogram over the full 32-bit keys.
      prefix_bits = 20;
      base = 0;
    }
    std::uint32_t prefix = (base + state[0]) << prefix_bits;
    remaining = state[1];
    // Reuse the first histogram as a bounded candidate list. If its bin is
    // larger, later radix passes read the original scores instead.
    const bool compact = state[2] <= 4096 && remaining != state[2];
    const std::uint32_t input_count = compact ? state[2] : complete;
    if (compact) {
      // Candidate order is irrelevant: only their values are refined.
      const auto keep = [&](std::uint32_t v) {
        if ((v & (~0u << prefix_bits)) == prefix)
          candidates[atomicAdd(&candidate_count, 1u)] = v;
      };
      for_each_score(keep);
      __syncthreads();
    }
    // A whole bin can be accepted as soon as its count fills the remaining
    // budget. Otherwise refine the remaining bits, at most eight per pass.
    for (unsigned bits = prefix_bits; bits > 0 && remaining != state[2];) {
      const unsigned digit_bits = min(bits, 8u);
      const std::uint32_t prefix_mask = ~0u << bits;
      bits -= digit_bits;
      const std::uint32_t radix_mask = (1u << digit_bits) - 1;
      if (threadIdx.x < 256)
        hist[threadIdx.x] = 0;
      __syncthreads();
      const auto count_digit = [&](std::uint32_t v) {
        if ((v & prefix_mask) == prefix)
          atomicAdd(&hist[(v >> bits) & radix_mask], 1u);
      };
      if (compact) {
        for (std::uint32_t b = threadIdx.x; b < input_count; b += blockDim.x)
          count_digit(candidates[b]);
      } else {
        for_each_score(count_digit);
      }
      __syncthreads();
      FindHistogramThreshold<256, kBlock>(hist, remaining, wave_ties, state);
      prefix |= state[0] << bits;
      remaining = state[1];
      __syncthreads();
    }
    threshold = prefix;
  };
  if constexpr (kRepair) {
    StageRowBound<kBlock>(q + std::size_t{t} * kSelectHeads * kSelectDim,
                          key_max, row_query, wave_sums);
    if (threadIdx.x == 0) {
      band_count = 0;
      high_count = 0;
    }
  }
  find_threshold();
  if constexpr (kRepair) {
    if (RepairSelection<kBlock>(words, scores + std::size_t{t} * max_blocks,

                                row_query, blocks, complete, budget, threshold,
                                candidates, band_score, wave_sums, &band_count,
                                &high_count, max_blocks % 4 == 0)) {
      return;
    }
    // The band overflowed: its exact scores are stored, rank them again.
    find_threshold();
  }
  // Blocks strictly above the threshold are in; the first `remaining` ties
  // in index order fill the budget. Ties are ranked with a wave ballot and
  // a per-chunk scan over the eight waves.
  if (remaining == state[2]) {
    // Every threshold tie fits (in particular, a unique threshold). No
    // prefix scan is needed: each thread writes complete mask words.
    for (std::uint32_t w = threadIdx.x; w * 32 < complete; w += blockDim.x) {
      const std::uint32_t b0 = w * 32;
      std::uint32_t bits = 0;
      if (b0 + 31 < complete && max_blocks % 4 == 0) {
#pragma unroll
        for (std::uint32_t j = 0; j < 32; j += 4) {
          const uint4 v = *reinterpret_cast<const uint4*>(sc + b0 + j);
          bits |= (v.x >= threshold ? 1u : 0u) << j;
          bits |= (v.y >= threshold ? 1u : 0u) << (j + 1);
          bits |= (v.z >= threshold ? 1u : 0u) << (j + 2);
          bits |= (v.w >= threshold ? 1u : 0u) << (j + 3);
        }
      } else {
        for (std::uint32_t j = 0; j < 32 && b0 + j < complete; ++j)
          bits |= (sc[b0 + j] >= threshold ? 1u : 0u) << j;
      }
      words[w] = bits;
    }
    return;
  }
  std::uint32_t ties_before = 0;
  for (std::uint32_t chunk = 0; chunk < complete; chunk += blockDim.x) {
    const std::uint32_t b = chunk + threadIdx.x;
    const std::uint32_t v = b < complete ? sc[b] : 0u;
    const bool tie = b < complete && v == threshold;
    if (b < complete && v > threshold) {
      atomicOr(&words[b / 32], 1u << (b % 32));
    }
    const std::uint64_t ballot = __ballot(tie);
    if (lane == 0) {
      wave_ties[wave] = static_cast<std::uint32_t>(__popcll(ballot));
    }
    __syncthreads();
    std::uint32_t before = ties_before;
    for (std::uint32_t w = 0; w < wave; ++w) {
      before += wave_ties[w];
    }
    before += static_cast<std::uint32_t>(
        __popcll(ballot & ((std::uint64_t{1} << lane) - 1)));
    if (tie && before < remaining) {
      atomicOr(&words[b / 32], 1u << (b % 32));
    }
    std::uint32_t chunk_ties = 0;
    for (std::uint32_t w = 0; w < kBlock / 32; ++w) {
      chunk_ties += wave_ties[w];
    }
    ties_before += chunk_ties;
    __syncthreads();
  }
}

template<std::uint32_t kBlock, bool kRepair = false, bool kRows = false>
__launch_bounds__(kBlock) __global__
    void SelectMarkKernel(std::uint32_t* mask, float* scores,
                          const std::uint32_t* start_pos,
                          std::uint32_t first_token, std::uint32_t ratio,
                          std::uint32_t budget, std::uint32_t mask_words,
                          std::uint32_t max_blocks, const float* q = nullptr,
                          const __half* blocks = nullptr,
                          const std::uint32_t* key_max = nullptr,
                          [[maybe_unused]] AttentionBatchTable table = {},
                          const SelectDeepRow* deep_rows = nullptr) {
  // Rows SelectBlocksDeep finished keep its mask.
  if (deep_rows != nullptr && deep_rows[blockIdx.x].handed == 0)
    return;
  MarkBlocks<kBlock, kRepair, kRows>(mask, scores, start_pos, first_token,
                                     ratio, budget, mask_words, max_blocks, q,
                                     blocks, key_max, table);
}

template<std::uint32_t kBlock>
__launch_bounds__(kBlock) __global__
    void SelectListKernel(std::uint32_t* mask, float* scores,
                          const std::uint32_t* start_pos,
                          std::uint32_t first_token, std::uint32_t ratio,
                          std::uint32_t budget, std::uint32_t mask_words,
                          std::uint32_t max_blocks, std::uint32_t* lists,
                          std::uint32_t* counts) {
  MarkBlocks<kBlock>(mask, scores, start_pos, first_token, ratio, budget,
                     mask_words, max_blocks, nullptr, nullptr, nullptr, {});
  // Each workgroup produced its entire row, including any atomic tie bits.
  __threadfence_block();
  __syncthreads();
  const auto n_kv = *start_pos + first_token + blockIdx.x + 1;
  CompactSelection<kBlock, 1>(mask, mask_words, min(n_kv / ratio, max_blocks),
                              lists, counts, budget);
}

// ---- Prompt selection at depth (SelectBlocksDeep) ----
//
// Exactness. Let tau be a row's sample threshold and B its sweep error bound
// (StageRowBound: |sweep - exact| <= B for every block). The sweep keeps every
// block whose sweep score reaches floor = tau - 1.01 B (rounded down), so it
// keeps every block whose exact score reaches tau. If at least `budget` kept
// blocks score >= tau exactly, the budget-th highest exact score of the row is
// >= tau: every block in the exact top-k, threshold ties included, was kept.
// Ranking the kept blocks' exact scores (ties by lowest index) then gives
// SelectMarkKernel's mask. Otherwise the row is handed back.

// Samples: about this many per row, at a stride of at least 16 blocks.
constexpr std::uint32_t kDeepSamples = kSelectDeepSamples;
constexpr std::uint32_t kDeepMinStride = 16;
// The sample rank aims at this many expected kept blocks per budget block:
// enough margin above `budget`, well below kSelectDeepCandidates.
constexpr std::uint32_t kDeepAim = 2;
// Threshold ties past this many are ranked by SelectMarkKernel instead.
constexpr std::uint32_t kDeepMaxTies = 512;

/// Descending radix rank over n F32 bit patterns of non-negative values in
/// LDS: the `wanted`-th largest (wanted in [1, n]). Returns its bits; state[1]
/// receives how many values equal to it fill the rank, state[2] how many
/// equal it.
template<std::uint32_t kBlock>
__device__ std::uint32_t RankBits(const std::uint32_t* values, std::uint32_t n,
                                  std::uint32_t wanted, std::uint32_t* hist,
                                  std::uint32_t* wave_ties,
                                  std::uint32_t* state) {
  std::uint32_t prefix = 0;
  std::uint32_t remaining = wanted;
  for (int bits = 24; bits >= 0; bits -= 8) {
    const std::uint32_t prefix_mask =
        bits == 24 ? 0U : ~0U << static_cast<unsigned>(bits + 8);
    if (threadIdx.x < 256)
      hist[threadIdx.x] = 0;
    __syncthreads();
    for (std::uint32_t i = threadIdx.x; i < n; i += kBlock) {
      const std::uint32_t v = values[i];
      if ((v & prefix_mask) == prefix)
        atomicAdd(&hist[(v >> static_cast<unsigned>(bits)) & 255U], 1U);
    }
    __syncthreads();
    FindHistogramThreshold<256, kBlock>(hist, remaining, wave_ties, state);
    prefix |= state[0] << static_cast<unsigned>(bits);
    remaining = state[1];
    __syncthreads();
  }
  return prefix;
}

/// grid ceil(live * 16 / 256): the largest F16 magnitude of each key
/// dimension over blocks [0, live), as SelectScoreWmmaKernel's key_max.
__global__ __launch_bounds__(256) void SelectKeyMaxKernel(
    const __half* blocks, std::uint32_t live, std::uint32_t* key_max) {
  __shared__ std::uint32_t dim_max[kSelectDim];
  if (threadIdx.x < kSelectDim)
    dim_max[threadIdx.x] = 0;
  __syncthreads();
  constexpr std::uint32_t kParts = kSelectDim / 8;
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i < std::size_t{live} * kParts) {
    const uint4 v = reinterpret_cast<const uint4*>(blocks)[i];
    const std::uint32_t part = static_cast<std::uint32_t>(i % kParts);
    const std::uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (std::uint32_t j = 0; j < 4; ++j) {
      atomicMax(&dim_max[(part * 8) + (2 * j)], w[j] & 0x7FFFU);
      atomicMax(&dim_max[(part * 8) + (2 * j) + 1], (w[j] >> 16) & 0x7FFFU);
    }
  }
  __syncthreads();
  if (threadIdx.x < kSelectDim && dim_max[threadIdx.x] != 0)
    atomicMax(&key_max[threadIdx.x], dim_max[threadIdx.x]);
}

/// Exact score of block b for a staged row, four lanes per block (one head
/// each), summed in head order: bitwise SelectScoreBlock's (see
/// RepairSelection). Every lane of the four-lane group receives it.
__device__ __forceinline__ float DeepExactScore(const float* query,
                                                const __half* blocks,
                                                std::uint32_t b) {
  const std::uint32_t head = threadIdx.x % kSelectHeads;
  const std::uint32_t group = threadIdx.x & 31U & ~(kSelectHeads - 1);
  const float term = SelectScoreHead(query + (head * kSelQueryStride),
                                     blocks + (std::size_t{b} * kSelectDim));
  float total = 0.0F;
#pragma unroll
  for (std::uint32_t h = 0; h < kSelectHeads; ++h)
    total += __shfl(term, static_cast<int>(group + h), 32);
  return total;
}

/// Stride between SelectBlocksDeep's samples over `live` blocks.
__host__ __device__ constexpr std::uint32_t DeepSampleStride(
    std::uint32_t live) {
  const std::uint32_t stride = (live + kDeepSamples - 1) / kDeepSamples;
  return stride > kDeepMinStride ? stride : kDeepMinStride;
}

/// grid ceil(kDeepSamples / 8), block 256. Picks one block per stride over
/// [0, live), at a hashed offset (a periodic prompt would otherwise put every
/// sample at the same phase of its period), and gathers its key, so the
/// matrix cores score every row's samples in one sweep.
__global__ __launch_bounds__(256) void SelectDeepGatherKernel(
    const __half* blocks, std::uint32_t live, std::uint32_t* sample_pos,
    __half* sample_keys) {
  const std::uint32_t stride = DeepSampleStride(live);
  const std::uint32_t n = live / stride;
  const std::uint32_t j = (blockIdx.x * 8) + (threadIdx.x / 32);
  if (j >= kDeepSamples)
    return;
  std::uint32_t h = j * 0x9E3779B1U;
  h ^= h >> 15;
  h *= 0x2C1B3C6DU;
  h ^= h >> 13;
  // Unused slots point past every row's blocks: never scored.
  const std::uint32_t b = j < n ? (j * stride) + (h % stride) : 0xFFFFFFFFU;
  if (threadIdx.x % 32 == 0)
    sample_pos[j] = b;
  const auto* src = reinterpret_cast<const std::uint32_t*>(
      blocks + (std::size_t{j < n ? b : 0} * kSelectDim));
  auto* dst = reinterpret_cast<std::uint32_t*>(sample_keys +
                                               (std::size_t{j} * kSelectDim));
  for (std::uint32_t i = threadIdx.x % 32; i < kSelectDim / 2; i += 32)
    dst[i] = j < n ? src[i] : 0U;
}

/// grid n_tokens, block kBlock. Places each row's threshold and floor from
/// its sampled scores (SelectScoreWmmaKernel<false, true>; any threshold
/// keeps the selection exact, SelectDeepRankKernel checks it); shallow rows
/// are handed back.
template<std::uint32_t kBlock>
__launch_bounds__(kBlock) __global__
    void SelectDeepSampleKernel(const float* q, const std::uint32_t* start_pos,
                                std::uint32_t first_token, std::uint32_t ratio,
                                std::uint32_t budget, std::uint32_t max_blocks,
                                std::uint32_t live,
                                const std::uint32_t* key_max,
                                const std::uint32_t* sample_pos,
                                const float* sample_scores,
                                SelectDeepRow* rows) {
  __shared__ std::uint32_t samples[kDeepSamples];
  __shared__ std::uint32_t hist[256];
  __shared__ std::uint32_t wave_ties[kBlock / 32];
  __shared__ std::uint32_t state[3];
  __shared__ std::uint32_t valid;
  __shared__ float wave_sums[kBlock / 32];
  __shared__ float query[kSelectHeads * kSelQueryStride];
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t pos = *start_pos + first_token + t;
  const std::uint32_t complete = min((pos + 1) / ratio, max_blocks);
  SelectDeepRow& row = rows[t];
  if (complete < kSelectDeepMinBlocks || complete <= budget) {
    if (threadIdx.x == 0)
      row = SelectDeepRow{0.0F, 0.0F, 0U, 1U};
    return;
  }
  StageRowBound<kBlock>(q + std::size_t{t} * kSelectHeads * kSelectDim, key_max,
                        query, wave_sums);
  if (threadIdx.x == 0)
    valid = 0;
  __syncthreads();
  // Sample positions increase: this row scores a prefix of them.
  std::uint32_t mine = 0;
  for (std::uint32_t i = threadIdx.x; i < kDeepSamples; i += kBlock) {
    const bool in = sample_pos[i] < complete;
    mine += in ? 1U : 0U;
    if (in)
      samples[i] =
          __float_as_uint(sample_scores[(std::size_t{t} * kDeepSamples) + i]);
  }
  atomicAdd(&valid, mine);
  __syncthreads();
  const std::uint32_t n = valid;
  const std::uint32_t stride = DeepSampleStride(live);
  const std::uint32_t rank = min(n, max(1U, kDeepAim * budget / stride));
  if (n == 0) {
    if (threadIdx.x == 0)
      row = SelectDeepRow{0.0F, 0.0F, 0U, 1U};
    return;
  }
  const std::uint32_t tau =
      RankBits<kBlock>(samples, n, rank, hist, wave_ties, state);
  if (threadIdx.x == 0) {
    float bound = 0.0F;
    for (std::uint32_t w = 0; w < kBlock / 32; ++w)
      bound += wave_sums[w];
    const float threshold = __uint_as_float(tau);
    // A margin over the bound's own F32 rounding, then one step down for
    // the subtraction's.
    float floor = threshold - 1.01F * bound;
    if (floor > 0.0F)
      floor = __uint_as_float(__float_as_uint(floor) - 1U);
    // An infinite bound keeps everything and overflows: handed back.
    row = SelectDeepRow{floor, threshold, 0U, isfinite(bound) ? 0U : 1U};
  }
}

/// grid n_tokens, block kBlock. Ranks each kept row's candidates exactly and
/// writes its mask, or hands the row back.
template<std::uint32_t kBlock>
__launch_bounds__(kBlock) __global__
    void SelectDeepRankKernel(std::uint32_t* mask, const float* q,
                              const __half* blocks, SelectDeepRow* rows,
                              const std::uint32_t* candidates,
                              std::uint32_t budget, std::uint32_t mask_words) {
  __shared__ std::uint32_t index[kSelectDeepCandidates];
  __shared__ std::uint32_t exact[kSelectDeepCandidates];
  __shared__ std::uint32_t hist[256];
  __shared__ std::uint32_t wave_ties[kBlock / 32];
  __shared__ std::uint32_t state[3];
  __shared__ std::uint32_t reached;
  __shared__ float query[kSelectHeads * kSelQueryStride];
  const std::uint32_t t = blockIdx.x;
  SelectDeepRow& row = rows[t];
  if (row.handed != 0)
    return;
  const std::uint32_t n = row.count;
  if (n > kSelectDeepCandidates || n < budget) {
    if (threadIdx.x == 0)
      row.handed = 1;
    return;
  }
  const float* row_q = q + std::size_t{t} * kSelectHeads * kSelectDim;
  for (std::uint32_t i = threadIdx.x; i < kSelectHeads * kSelectDim;
       i += kBlock)
    query[(i / kSelectDim * kSelQueryStride) + (i % kSelectDim)] = row_q[i];
  if (threadIdx.x == 0)
    reached = 0;
  const std::uint32_t* kept =
      candidates + std::size_t{t} * kSelectDeepCandidates;
  for (std::uint32_t i = threadIdx.x; i < n; i += kBlock)
    index[i] = kept[i];
  __syncthreads();
  const std::uint32_t tau = __float_as_uint(row.threshold);
  for (std::uint32_t i0 = 0; i0 < n; i0 += kBlock / kSelectHeads) {
    const std::uint32_t i = i0 + (threadIdx.x / kSelectHeads);
    const float total = DeepExactScore(query, blocks, index[min(i, n - 1)]);
    if (threadIdx.x % kSelectHeads == 0 && i < n) {
      exact[i] = __float_as_uint(total);
      if (__float_as_uint(total) >= tau)
        atomicAdd(&reached, 1U);
    }
  }
  __syncthreads();
  if (reached < budget) {
    if (threadIdx.x == 0)
      row.handed = 1;
    return;
  }
  const std::uint32_t threshold =
      RankBits<kBlock>(exact, n, budget, hist, wave_ties, state);
  const std::uint32_t take = state[1];
  const std::uint32_t ties = state[2];
  if (take != ties && ties > kDeepMaxTies) {
    if (threadIdx.x == 0)
      row.handed = 1;
    return;
  }
  std::uint32_t* words = mask + std::size_t{t} * mask_words;
  for (std::uint32_t w = threadIdx.x; w < mask_words; w += kBlock)
    words[w] = 0;
  __syncthreads();
  for (std::uint32_t i = threadIdx.x; i < n; i += kBlock) {
    const std::uint32_t v = exact[i];
    const std::uint32_t b = index[i];
    bool in = v > threshold;
    if (v == threshold) {
      if (take == ties) {
        in = true;
      } else {
        // Ties fill the rank in index order.
        std::uint32_t before = 0;
        for (std::uint32_t j = 0; j < n; ++j)
          before += (exact[j] == threshold && index[j] < b) ? 1U : 0U;
        in = before < take;
      }
    }
    if (in)
      atomicOr(&words[b / 32], 1U << (b % 32));
  }
}

}  // namespace

// Workgroups per row of a decode pass's block scores (SelectScoreKernel).
constexpr std::uint32_t kSelectScoreGroups = 128;

void SelectBlocks(const float* q, const __half* blocks, std::uint32_t* mask,
                  float* scores, std::uint32_t n_tokens,
                  const std::uint32_t* start_pos, std::uint32_t first_token,
                  std::uint32_t heads, std::uint32_t dim, std::uint32_t ratio,
                  std::uint32_t budget, std::uint32_t mask_words,
                  std::uint32_t max_blocks, hipStream_t stream,
                  std::uint32_t live_blocks, const SelectDeepRow* deep_rows,
                  const std::uint32_t* deep_key_max, std::uint32_t* lists,
                  std::uint32_t* counts) {
  if (heads != kSelectHeads || dim != kSelectDim) {
    return;
  }
  // Graph grids are sized by max_blocks so a captured decode graph replays
  // at any position; blocks past the live range return at once. An eager
  // launch passes its live range, sparing the empty workgroups.
  const std::uint32_t grid_blocks =
      live_blocks != 0 ? std::min(live_blocks, max_blocks) : max_blocks;
  // Prompt passes (more than 8 rows) score on the matrix cores; decode and
  // draft verification keep SelectScoreKernel.
  if (n_tokens > 8) {
    // Rows handed back by SelectBlocksDeep rank against its key magnitudes.
    auto* key_max = const_cast<std::uint32_t*>(deep_key_max);
    if (deep_rows == nullptr) {
      key_max = reinterpret_cast<std::uint32_t*>(
          scores + (static_cast<std::size_t>(n_tokens) * max_blocks));
      (void)hipMemsetAsync(key_max, 0, kSelectDim * sizeof(std::uint32_t),
                           stream);
    }
    auto* gate = const_cast<SelectDeepRow*>(deep_rows);
    const dim3 wgrid(
        (n_tokens + kSelTok - 1) / kSelTok,
        (grid_blocks + (kSelKeys * kSelChunks) - 1) / (kSelKeys * kSelChunks));
    hipLaunchKernelGGL(SelectScoreWmmaKernel<>, wgrid, dim3(256), 0, stream, q,
                       blocks, scores, n_tokens, start_pos, first_token, ratio,
                       budget, max_blocks, grid_blocks, key_max, gate, nullptr);
    hipLaunchKernelGGL((SelectMarkKernel<kThreads, true>), dim3(n_tokens),
                       dim3(kThreads), 0, stream, mask, scores, start_pos,
                       first_token, ratio, budget, mask_words, max_blocks, q,
                       blocks, key_max, AttentionBatchTable{}, deep_rows);
    return;
  } else {
    const std::uint32_t groups =
        std::min(kSelectScoreGroups, (grid_blocks + kThreads - 1) / kThreads);
    hipLaunchKernelGGL(SelectScoreKernel<>, dim3(n_tokens, groups),
                       dim3(kThreads), 0, stream, q, blocks, scores, start_pos,
                       first_token, ratio, budget, max_blocks,
                       AttentionBatchTable{});
  }
  constexpr std::uint32_t kNarrowMarkThreads = 1024;
  if (lists && counts) {
    const auto select = n_tokens <= 4 ? SelectListKernel<kNarrowMarkThreads>
                                      : SelectListKernel<kThreads>;
    hipLaunchKernelGGL(select, dim3(n_tokens),
                       dim3(n_tokens <= 4 ? kNarrowMarkThreads : kThreads), 0,
                       stream, mask, scores, start_pos, first_token, ratio,
                       budget, mask_words, max_blocks, lists, counts);
    return;
  }
  const auto mark = n_tokens <= 4 ? SelectMarkKernel<kNarrowMarkThreads>
                                  : SelectMarkKernel<kThreads>;
  hipLaunchKernelGGL(
      mark, dim3(n_tokens), dim3(n_tokens <= 4 ? kNarrowMarkThreads : kThreads),
      0, stream, mask, scores, start_pos, first_token, ratio, budget,
      mask_words, max_blocks, nullptr, nullptr, nullptr, AttentionBatchTable{},
      static_cast<const SelectDeepRow*>(nullptr));
}

std::size_t SelectDeepScratchBytes(std::uint32_t n_tokens) {
  return (std::size_t{n_tokens} * sizeof(SelectDeepRow)) +
         (std::size_t{n_tokens} * kSelectDeepCandidates *
          sizeof(std::uint32_t)) +
         (kSelectDim * sizeof(std::uint32_t)) +
         (kSelectDeepSamples * sizeof(std::uint32_t)) +
         (std::size_t{kSelectDeepSamples} * kSelectDim * sizeof(__half)) +
         (std::size_t{n_tokens} * kSelectDeepSamples * sizeof(float));
}

SelectDeepScratch SelectDeepLayout(void* scratch, std::uint32_t n_tokens) {
  auto* bytes = static_cast<std::uint8_t*>(scratch);
  SelectDeepScratch out{};
  out.rows = reinterpret_cast<SelectDeepRow*>(bytes);
  bytes += std::size_t{n_tokens} * sizeof(SelectDeepRow);
  out.candidates = reinterpret_cast<std::uint32_t*>(bytes);
  bytes +=
      std::size_t{n_tokens} * kSelectDeepCandidates * sizeof(std::uint32_t);
  out.key_max = reinterpret_cast<std::uint32_t*>(bytes);
  bytes += kSelectDim * sizeof(std::uint32_t);
  out.sample_pos = reinterpret_cast<std::uint32_t*>(bytes);
  bytes += kSelectDeepSamples * sizeof(std::uint32_t);
  out.sample_keys = reinterpret_cast<__half*>(bytes);
  bytes += std::size_t{kSelectDeepSamples} * kSelectDim * sizeof(__half);
  out.sample_scores = reinterpret_cast<float*>(bytes);
  return out;
}

void SelectBlocksDeep(const float* q, const __half* blocks, std::uint32_t* mask,
                      SelectDeepScratch scratch, std::uint32_t n_tokens,
                      const std::uint32_t* start_pos, std::uint32_t first_token,
                      std::uint32_t ratio, std::uint32_t budget,
                      std::uint32_t mask_words, std::uint32_t max_blocks,
                      std::uint32_t live_blocks, hipStream_t stream) {
  const std::uint32_t live = std::min(live_blocks, max_blocks);
  (void)hipMemsetAsync(scratch.key_max, 0, kSelectDim * sizeof(std::uint32_t),
                       stream);
  const std::size_t parts = std::size_t{live} * (kSelectDim / 8);
  if (parts != 0)
    hipLaunchKernelGGL(SelectKeyMaxKernel,
                       dim3(static_cast<unsigned>((parts + 255) / 256)),
                       dim3(256), 0, stream, blocks, live, scratch.key_max);
  hipLaunchKernelGGL(SelectDeepGatherKernel, dim3(kSelectDeepSamples / 8),
                     dim3(256), 0, stream, blocks, live, scratch.sample_pos,
                     scratch.sample_keys);
  hipLaunchKernelGGL((SelectScoreWmmaKernel<false, true>),
                     dim3((n_tokens + kSelTok - 1) / kSelTok,
                          kSelectDeepSamples / (kSelKeys * kSelChunks)),
                     dim3(256), 0, stream, q, scratch.sample_keys,
                     scratch.sample_scores, n_tokens, start_pos, first_token,
                     ratio, budget, kSelectDeepSamples, kSelectDeepSamples,
                     nullptr, nullptr, scratch.sample_pos);
  hipLaunchKernelGGL((SelectDeepSampleKernel<kThreads>), dim3(n_tokens),
                     dim3(kThreads), 0, stream, q, start_pos, first_token,
                     ratio, budget, max_blocks, live, scratch.key_max,
                     scratch.sample_pos, scratch.sample_scores, scratch.rows);
  const dim3 wgrid(
      (n_tokens + kSelTok - 1) / kSelTok,
      (live + (kSelKeys * kSelChunks) - 1) / (kSelKeys * kSelChunks));
  if (wgrid.y != 0)
    hipLaunchKernelGGL(SelectScoreWmmaKernel<true>, wgrid, dim3(256), 0, stream,
                       q, blocks, nullptr, n_tokens, start_pos, first_token,
                       ratio, budget, max_blocks, live, nullptr, scratch.rows,
                       scratch.candidates);
  hipLaunchKernelGGL((SelectDeepRankKernel<kThreads>), dim3(n_tokens),
                     dim3(kThreads), 0, stream, mask, q, blocks, scratch.rows,
                     scratch.candidates, budget, mask_words);
}

void SelectBlocksBatch(const float* q, std::uint32_t* mask, float* scores,
                       std::uint32_t n_rows, std::uint32_t heads,
                       std::uint32_t dim, std::uint32_t ratio,
                       std::uint32_t budget, std::uint32_t mask_words,
                       std::uint32_t max_blocks, AttentionBatchTable table,
                       hipStream_t stream) {
  if (heads != kSelectHeads || dim != kSelectDim || n_rows == 0) {
    return;
  }
  // As the single-session launch: score columns past a row's complete
  // blocks return at once. The selection is the exact top `budget` with
  // lowest-index ties at any block size.
  const dim3 grid(n_rows, std::min(kSelectScoreGroups,
                                   (max_blocks + kThreads - 1) / kThreads));
  hipLaunchKernelGGL(SelectScoreKernel<true>, grid, dim3(kThreads), 0, stream,
                     q, nullptr, scores, nullptr, 0U, ratio, budget, max_blocks,
                     table);
  hipLaunchKernelGGL((SelectMarkKernel<kThreads, false, true>), dim3(n_rows),
                     dim3(kThreads), 0, stream, mask, scores, nullptr, 0U,
                     ratio, budget, mask_words, max_blocks, nullptr, nullptr,
                     nullptr, table,
                     static_cast<const SelectDeepRow*>(nullptr));
}

}  // namespace gufo::models::qwen4exp::rocm
