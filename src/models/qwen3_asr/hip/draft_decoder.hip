#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <gufo/ext/experimental/buffer_sink.hpp>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "src/families/qwen/eager/packed_row_sums.hpp"
#include "src/families/qwen/eager/streamed.hpp"
#include "src/models/qwen3_asr/hip/draft_decoder.hpp"

#define GUFO_INLINE __device__ __forceinline__
#define GUFO_INLINE_LAMBDA __attribute__((always_inline))

namespace gufo::models::qwen3_asr::hip {
namespace {

namespace eager = gufo::qwen::eager;
using eager::Streamed;

// The one shape covered: Qwen3-ASR-1.7B's text decoder.
constexpr std::uint32_t kHidden = 2048;
constexpr std::uint32_t kWide = 6144;
constexpr std::uint32_t kHeads = 16;
constexpr std::uint32_t kKeyHeads = 8;
constexpr std::uint32_t kHeadDim = 128;
constexpr std::uint32_t kQkvRows = (kHeads + 2 * kKeyHeads) * kHeadDim;
constexpr std::uint32_t kMaxLayers = 32;

// Weights and activations are quantized in groups of 32 along a row: lane `i`
// of a wave takes group `i`, so a wave holds 1,024 columns.
constexpr std::uint32_t kGroup = 32;
constexpr std::uint32_t kUnitWords = 3;
constexpr std::uint32_t kWaves = 8;
constexpr std::uint32_t kThreads = kWaves * 32;
constexpr std::uint32_t kRowsPerWave = 8;
/// Rows of one item of GEMV work.
constexpr std::uint32_t kItemRows = kWaves * kRowsPerWave;

/// A sequence ends once all of its tokens are right with a probability below
/// `exp(-kMaxDoubt)`, the runner-up being the only other choice.
constexpr float kMaxDoubt = 0.15F;

// A weight is `scale * (code - 3.5)`. The scales keep four mantissa bits over
// 16 binades from 2^-14 on, one byte each.
constexpr std::uint32_t kScaleBase = (127U - 14U) << 23U;
constexpr std::uint32_t kScaleShift = 19;

GUFO_INLINE float ScaleValue(std::uint32_t code) {
  return __uint_as_float((code << kScaleShift) + kScaleBase);
}

/// 32 weights of three bits. Bytes 0 to 23 of the group take the low three
/// bits of the 24 nibbles, bytes 24 to 31 one spare bit of each word.
struct Unit {
  std::uint32_t words[kUnitWords];
};

/// Rows in groups of 32; the scales of four consecutive rows share a word.
struct Matrix {
  Unit* units;
  std::uint32_t* scales;
};

/// 32 activations of eight bits: `scale * value`, and what the weights' offset
/// of 3.5 contributes, `-3.5 * scale * sum(value)`.
struct Activation {
  uint4 values[2];
  float scale;
  float offset;
  /// Sum of squares of the values before the norm's weights.
  float squares;
  float reserved;
};

struct Layer {
  Matrix qkv;
  Matrix output;
  /// 32 rows of the gate, then the same 32 of the up projection, and so on.
  Matrix gate_up;
  Matrix down;
  const float* input_norm;
  const float* post_norm;
  const float* query_norm;
  const float* key_norm;
};

struct Program {
  Layer layers[kMaxLayers];
  Matrix head;
  const float* final_norm;
  eager::PackedMatrix embedding;
  float inverse_frequency[kHeadDim / 2];
  float epsilon;
  std::uint32_t layer_count;
  std::uint32_t head_items;
  std::uint32_t stop_tokens[2];
};

struct Sequences {
  float* key_caches[DraftDecoder::kMaxSequences];
  float* value_caches[DraftDecoder::kMaxSequences];
  std::uint32_t capacities[DraftDecoder::kMaxSequences];
  std::uint32_t positions[DraftDecoder::kMaxSequences];
  std::uint32_t tokens[DraftDecoder::kMaxSequences];
};

struct State {
  // Work is claimed and completed in the order of the network's stages.
  std::uint32_t claimed;
  /// The items that earlier launches have completed.
  std::uint32_t resumed_at;
  std::uint32_t reserved0[30];
  /// The items completed; once the launch is to stop, also one more than were
  /// completed at that moment, in the upper half.
  std::uint64_t progress;
  /// The sequences that have ended, and how many tokens these have.
  std::uint32_t ended;
  std::uint32_t lengths[DraftDecoder::kMaxSequences];
  /// `-log` of the probability that all tokens of a sequence are right.
  float doubts[DraftDecoder::kMaxSequences];
  std::uint32_t reserved1[29 - (2 * DraftDecoder::kMaxSequences)];
  /// The largest two `logit << 32 | ~token` of every step and sequence.
  std::uint64_t best[DraftDecoder::kMaxTokens][DraftDecoder::kMaxSequences];
  std::uint64_t second[DraftDecoder::kMaxTokens][DraftDecoder::kMaxSequences];
};

struct Buffers {
  Activation normed[DraftDecoder::kMaxSequences][kHidden / kGroup];
  Activation context[DraftDecoder::kMaxSequences][kHidden / kGroup];
  Activation post_normed[DraftDecoder::kMaxSequences][kHidden / kGroup];
  Activation activated[DraftDecoder::kMaxSequences][kWide / kGroup];
  float hidden[DraftDecoder::kMaxSequences][kHidden];
  float qkv[DraftDecoder::kMaxSequences][kQkvRows];
};

// ---------------------------------------------------------------- quantizing

GUFO_INLINE float WaveSum(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    value += __shfl_xor(value, offset, 32);
  return value;
}

GUFO_INLINE float WaveMax(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    value = fmaxf(value, __shfl_xor(value, offset, 32));
  return value;
}

GUFO_INLINE std::uint32_t WaveOr(std::uint32_t value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    value |= __shfl_xor(value, offset, 32);
  return value;
}

/// The weights of a matrix with `columns` of them per row.
struct Bfloat16Rows {
  const std::uint16_t* weights;

  GUFO_INLINE float At(std::uint32_t row, std::uint32_t column,
                       std::uint32_t columns) const {
    return __uint_as_float(
        static_cast<std::uint32_t>(
            weights[static_cast<std::size_t>(row) * columns + column])
        << 16U);
  }
};

struct PackedRows {
  eager::PackedMatrix matrix;

  GUFO_INLINE float At(std::uint32_t row, std::uint32_t column,
                       std::uint32_t columns) const {
    return eager::UnpackWeight(
        reinterpret_cast<const eager::PackedUnit*>(matrix.units) +
            static_cast<std::size_t>(row) *
                (columns / eager::kPackedUnitWeights),
        matrix.rows[row], matrix.escapes, column);
  }
};

/// One workgroup per row, wave `w` taking groups `w`, `w + 8`, ... Every group
/// gets the scale, of those a byte can hold, with the least squared error.
/// Row `r` goes to row `first + r / 32 * spread + r % 32`.
template<typename Weights>
__launch_bounds__(kThreads) __global__
    void DraftQuantizeKernel(Weights weights, std::uint32_t groups,
                             Matrix matrix, std::uint32_t first,
                             std::uint32_t spread) {
  const std::uint32_t lane = threadIdx.x % 32;
  const std::uint32_t target =
      first + blockIdx.x / 32 * spread + blockIdx.x % 32;
  Unit* units = matrix.units + static_cast<std::size_t>(target) * groups;
  auto* scales =
      reinterpret_cast<std::uint8_t*>(
          matrix.scales + static_cast<std::size_t>(target / 4) * groups) +
      target % 4;
  const auto code_of = [] GUFO_INLINE_LAMBDA(float weight, float scale) {
    return fminf(fmaxf(floorf(weight / scale), -4.0F), 3.0F);
  };
  for (std::uint32_t group = threadIdx.x / 32; group < groups;
       group += kWaves) {
    const float weight =
        weights.At(blockIdx.x, group * kGroup + lane, groups * kGroup);
    const float largest = WaveMax(fabsf(weight));
    const std::uint32_t bits = __float_as_uint(largest * 0.27F);
    int code = bits > kScaleBase
                   ? static_cast<int>((bits - kScaleBase) >> kScaleShift) + 1
                   : 0;
    code = min(code, 255);
    int best = code;
    float least = std::numeric_limits<float>::max();
    for (int candidate = code; candidate >= 0 && candidate > code - 24;
         --candidate) {
      const float scale = ScaleValue(static_cast<std::uint32_t>(candidate));
      const float error = weight - scale * (code_of(weight, scale) + 0.5F);
      const float total = WaveSum(error * error);
      if (total < least) {
        least = total;
        best = candidate;
      }
    }
    const auto value = static_cast<std::uint32_t>(
        code_of(weight, ScaleValue(static_cast<std::uint32_t>(best))) + 4.0F);
    // Weight `4 j + b` is byte `b` of the `j`-th word of four.
    const std::uint32_t word = lane / 4, byte = lane % 4;
    Unit unit;
#pragma unroll
    for (std::uint32_t w = 0; w < kUnitWords; ++w) {
      std::uint32_t mine = 0;
      if (word / 2 == w)
        mine = value << (8 * byte + 4 * (word % 2));
      else if (word >= 6)
        mine = (value >> w & 1U) << (8 * byte + 4 * (word % 2) + 3);
      unit.words[w] = WaveOr(mine);
    }
    if (lane == 0) {
      units[group] = unit;
      scales[group * 4] = static_cast<std::uint8_t>(best);
    }
  }
}

// ------------------------------------------------------------------ drafting

struct DraftArgs {
  const Program* program;
  State* state;
  Buffers* buffers;
  std::uint32_t steps;
  /// How often a workgroup looks for the stage before before it stops the
  /// launch.
  std::uint32_t polls;
  /// `DraftDispatch::delay`.
  std::uint32_t delay;
  Sequences sequences;
};

/// Holds back the first workgroup at some of its items, for tests.
GUFO_INLINE void Delay(const DraftArgs& args, std::uint32_t item) {
  if (args.delay == 0 || blockIdx.x != 0 || item % 4 != 0)
    return;
  for (std::uint32_t i = 0; i < args.delay; ++i)
    __builtin_amdgcn_s_sleep(127);
}

/// Waits until every item before `item` has completed. Returns false if the
/// launch stops before that; the workgroup must then end.
///
/// The items waited for can be held by workgroups that the device has saved to
/// memory and that only return once others make room, so no wait may last. All
/// workgroups judge by the count at the moment of the stop: either every item
/// of a stage runs or none.
GUFO_INLINE bool WaitFor(const DraftArgs& args, std::uint32_t item) {
  __shared__ bool ready;
  if (threadIdx.x == 0) {
    Delay(args, item);
    std::uint64_t* progress = &args.state->progress;
    std::uint64_t seen = __hip_atomic_load(progress, __ATOMIC_ACQUIRE,
                                           __HIP_MEMORY_SCOPE_AGENT);
    for (std::uint32_t poll = 0;;) {
      const auto completed = static_cast<std::uint32_t>(seen);
      const auto stopped = static_cast<std::uint32_t>(seen >> 32U);
      if (stopped != 0 || completed >= item) {
        ready = stopped == 0 || stopped > item;
        break;
      }
      if (poll++ < args.polls) {
        __builtin_amdgcn_s_sleep(1);
        seen = __hip_atomic_load(progress, __ATOMIC_ACQUIRE,
                                 __HIP_MEMORY_SCOPE_AGENT);
        continue;
      }
      const std::uint64_t stop =
          seen | (static_cast<std::uint64_t>(completed) + 1U) << 32U;
      if (__hip_atomic_compare_exchange_strong(
              progress, &seen, stop, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE,
              __HIP_MEMORY_SCOPE_AGENT))
        seen = stop;
    }
    Delay(args, item);
  }
  // The next write of `ready` follows the barriers that complete this item.
  __syncthreads();
  return ready;
}

/// The dot product of a group's codes with its activations.
GUFO_INLINE float GroupDot(const Unit& unit, const uint4 (&x)[2]) {
  constexpr std::uint32_t kCodes = 0x07070707U;
  const std::uint32_t a = unit.words[0], b = unit.words[1], c = unit.words[2];
  const std::uint32_t last = ((a >> 3U) & 0x11111111U) |
                             ((b >> 2U) & 0x22222222U) |
                             ((c >> 1U) & 0x44444444U);
  const auto dot = [] GUFO_INLINE_LAMBDA(std::uint32_t codes,
                                         std::uint32_t values, int sum) {
    return __builtin_amdgcn_sudot4(false, static_cast<int>(codes), true,
                                   static_cast<int>(values), sum, false);
  };
  int sum = dot(a & kCodes, x[0].x, 0);
  sum = dot((a >> 4U) & kCodes, x[0].y, sum);
  sum = dot(b & kCodes, x[0].z, sum);
  sum = dot((b >> 4U) & kCodes, x[0].w, sum);
  sum = dot(c & kCodes, x[1].x, sum);
  sum = dot((c >> 4U) & kCodes, x[1].y, sum);
  sum = dot(last & kCodes, x[1].z, sum);
  sum = dot((last >> 4U) & kCodes, x[1].w, sum);
  return static_cast<float>(sum);
}

/// 1,024 columns of a wave's rows, one group per lane.
struct Loaded {
  Unit units[kRowsPerWave];
  std::uint32_t scales[kRowsPerWave / 4];
};

/// The products of `kItemRows` rows of `kSets * 1024` columns with every
/// sequence's activations. The weights' loads are issued before the wait for
/// the stage that makes the activations, so memory keeps streaming across the
/// stages. Returns false if the workgroup must end.
template<std::uint32_t kSets, bool kNorm, std::uint32_t kSequences>
GUFO_INLINE bool Rows(const DraftArgs& args, const Matrix matrix,
                      const Activation* activations, std::uint32_t stride,
                      float epsilon, std::uint32_t item, std::uint32_t before,
                      float (&totals)[kSequences][kItemRows]) {
  constexpr std::uint32_t kGroups = kSets * 32;
  constexpr std::uint32_t kAhead = 2;
  const std::uint32_t wave = threadIdx.x / 32, lane = threadIdx.x % 32;
  const std::size_t row =
      static_cast<std::size_t>(item) * kItemRows + wave * kRowsPerWave;
  const Streamed<Unit> units(matrix.units + row * kGroups);
  const std::uint32_t* scales = matrix.scales + row / 4 * kGroups;
  Loaded loaded[kAhead];
  const auto load = [&] GUFO_INLINE_LAMBDA(std::uint32_t set) {
#pragma unroll
    for (std::uint32_t s = 0; s < kAhead; ++s) {
#pragma unroll
      for (std::uint32_t r = 0; r < kRowsPerWave; ++r)
        loaded[s].units[r] = units[r * kGroups + (set + s) * 32 + lane];
#pragma unroll
      for (std::uint32_t r = 0; r < kRowsPerWave / 4; ++r)
        loaded[s].scales[r] = scales[r * kGroups + (set + s) * 32 + lane];
    }
  };
  load(0);
  if (!WaitFor(args, before))
    return false;
  float sums[kSequences][kRowsPerWave] = {};
  float squares[kSequences] = {};
  for (std::uint32_t set = 0;;) {
#pragma unroll
    for (std::uint32_t s = 0; s < kAhead; ++s) {
      Activation x[kSequences];
#pragma unroll
      for (std::uint32_t v = 0; v < kSequences; ++v)
        x[v] = activations[v * stride + (set + s) * 32 + lane];
      if constexpr (kNorm)
#pragma unroll
        for (std::uint32_t v = 0; v < kSequences; ++v)
          squares[v] += x[v].squares;
#pragma unroll
      for (std::uint32_t r = 0; r < kRowsPerWave; ++r) {
        const float scale =
            ScaleValue((loaded[s].scales[r / 4] >> (8 * (r % 4))) & 0xFFU);
#pragma unroll
        for (std::uint32_t v = 0; v < kSequences; ++v)
          sums[v][r] +=
              (GroupDot(loaded[s].units[r], x[v].values) * x[v].scale +
               x[v].offset) *
              scale;
        // Keeps the compiler from interleaving the rows, which costs registers.
#pragma unroll
        for (std::uint32_t v = 0; v < kSequences; ++v)
          asm volatile("" : "+v"(sums[v][r]));
        __builtin_amdgcn_sched_barrier(0);
      }
    }
    set += kAhead;
    if (set >= kSets)
      break;
    load(set);
  }
#pragma unroll
  for (std::uint32_t v = 0; v < kSequences; ++v) {
    float factor = 1.0F;
    if constexpr (kNorm)
      factor = rsqrtf(WaveSum(squares[v]) / static_cast<float>(kSets * 1024) +
                      epsilon);
#pragma unroll
    for (std::uint32_t r = 0; r < kRowsPerWave; ++r)
      sums[v][r] = WaveSum(sums[v][r]) * factor;
    if (lane == 0)
#pragma unroll
      for (std::uint32_t r = 0; r < kRowsPerWave; ++r)
        totals[v][wave * kRowsPerWave + r] = sums[v][r];
  }
  __syncthreads();
  return true;
}

/// Writes a wave's 32 values as one group.
GUFO_INLINE void Quantize(float value, float squares, Activation* target) {
  const std::uint32_t lane = threadIdx.x % 32;
  const float largest = fmaxf(WaveMax(fabsf(value)), 1.0e-20F);
  const int code = static_cast<int>(rintf(value * (127.0F / largest)));
  const float scale = largest * (1.0F / 127.0F);
  const float sum = WaveSum(static_cast<float>(code));
  std::uint32_t word = (static_cast<std::uint32_t>(code) & 0xFFU)
                       << (8 * (lane % 4));
  word |= __shfl_xor(word, 1, 32);
  word |= __shfl_xor(word, 2, 32);
  if (lane % 4 == 0)
    reinterpret_cast<std::uint32_t*>(target->values)[lane / 4] = word;
  if (lane == 0) {
    target->scale = scale;
    target->offset = -3.5F * scale * sum;
    target->squares = squares;
  }
}

/// Adds a stage's rows to the hidden state and quantizes it, times the next
/// norm's weights, for the next stage; its rows divide by the RMS.
template<std::uint32_t kSequences>
GUFO_INLINE void AddResidual(Buffers* buffers, const float* norm,
                             std::uint32_t item,
                             const float (&totals)[kSequences][kItemRows],
                             Activation (*target)[kHidden / kGroup]) {
  const std::uint32_t v = threadIdx.x / kItemRows, r = threadIdx.x % kItemRows;
  if (v >= kSequences)
    return;
  const std::uint32_t row = item * kItemRows + r;
  const float hidden = buffers->hidden[v][row] + totals[v][r];
  buffers->hidden[v][row] = hidden;
  Quantize(hidden * norm[row], WaveSum(hidden * hidden),
           &target[v][row / kGroup]);
}

/// One key head of one sequence: normalizes and rotates its two query heads
/// and its key, stores key and value, and attends.
GUFO_INLINE void Attend(const DraftArgs& args, const Layer& layer,
                        std::uint32_t layer_index, std::uint32_t step,
                        std::uint32_t head, std::uint32_t v) {
  __shared__ float queries[2][kHeadDim];
  __shared__ float key[kHeadDim];
  __shared__ float value[kHeadDim];
  __shared__ float norms[kWaves][2];
  __shared__ float merged[kWaves][2][kHeadDim];
  __shared__ float2 peaks[kWaves][2];
  const std::uint32_t wave = threadIdx.x / 32, lane = threadIdx.x % 32;
  const std::uint32_t half = threadIdx.x / kHeadDim;
  const std::uint32_t dim = threadIdx.x % kHeadDim;
  const std::uint32_t position = args.sequences.positions[v] + step;
  const std::uint32_t capacity = args.sequences.capacities[v];
  const float* qkv = args.buffers->qkv[v];
  const float q = qkv[(head * 2 + half) * kHeadDim + dim];
  const float k = qkv[(kHeads + head) * kHeadDim + dim];
  const float own = qkv[(kHeads + kKeyHeads + head) * kHeadDim + dim];
  const float q_squares = WaveSum(q * q), k_squares = WaveSum(k * k);
  if (lane == 0) {
    norms[wave][0] = q_squares;
    norms[wave][1] = k_squares;
  }
  __syncthreads();
  float q_sum = 0.0F, k_sum = 0.0F;
#pragma unroll
  for (std::uint32_t w = 0; w < kHeadDim / 32; ++w) {
    q_sum += norms[half * 4 + w][0];
    k_sum += norms[w][1];
  }
  const float epsilon = args.program->epsilon;
  queries[half][dim] =
      q * layer.query_norm[dim] * rsqrtf(q_sum / kHeadDim + epsilon);
  if (half == 0) {
    key[dim] = k * layer.key_norm[dim] * rsqrtf(k_sum / kHeadDim + epsilon);
    value[dim] = own;
  }
  __syncthreads();
  constexpr std::uint32_t kPairs = kHeadDim / 2;
  const float angle = static_cast<float>(position) *
                      args.program->inverse_frequency[dim % kPairs];
  const float cosine = cosf(angle);
  const float sine = dim < kPairs ? -sinf(angle) : sinf(angle);
  const std::uint32_t other = dim < kPairs ? dim + kPairs : dim - kPairs;
  const float q_rotated =
      queries[half][dim] * cosine + queries[half][other] * sine;
  const float k_rotated = key[dim] * cosine + key[other] * sine;
  __syncthreads();
  queries[half][dim] = q_rotated;
  const std::size_t first =
      static_cast<std::size_t>(layer_index * kKeyHeads + head) * capacity *
      kHeadDim;
  float* keys = args.sequences.key_caches[v] + first;
  float* values = args.sequences.value_caches[v] + first;
  if (half == 0) {
    key[dim] = k_rotated;
    if (position < capacity) {
      keys[static_cast<std::size_t>(position) * kHeadDim + dim] = k_rotated;
      values[static_cast<std::size_t>(position) * kHeadDim + dim] = own;
    }
  }
  __syncthreads();

  // Wave `w` takes positions `w`, `w + 8`, ... with four dimensions per lane
  // and keeps its part of the softmax relative to its largest score so far.
  constexpr std::uint32_t kAhead = 4;
  constexpr float kNone = -3.0e38F;
  const float4* key_rows = reinterpret_cast<const float4*>(keys) + lane;
  const float4* value_rows = reinterpret_cast<const float4*>(values) + lane;
  float4 query[2];
#pragma unroll
  for (std::uint32_t h = 0; h < 2; ++h)
    query[h] = reinterpret_cast<const float4*>(queries[h])[lane];
  float peak[2] = {kNone, kNone}, weight[2] = {};
  float4 context[2] = {};
  const float inverse = rsqrtf(static_cast<float>(kHeadDim));
  const auto attend = [&] GUFO_INLINE_LAMBDA(
                          const float4* row_keys, const float4* row_values,
                          const bool* valid, std::uint32_t count) {
    float scores[2][kAhead];
#pragma unroll
    for (std::uint32_t h = 0; h < 2; ++h) {
      float largest = peak[h];
#pragma unroll
      for (std::uint32_t i = 0; i < kAhead; ++i) {
        if (i >= count)
          break;
        const float4 a = query[h], b = row_keys[i];
        const float score =
            WaveSum(a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w) * inverse;
        scores[h][i] = valid[i] ? score : kNone;
        largest = fmaxf(largest, scores[h][i]);
      }
      const float keep = expf(peak[h] - largest);
      peak[h] = largest;
      weight[h] *= keep;
      context[h].x *= keep;
      context[h].y *= keep;
      context[h].z *= keep;
      context[h].w *= keep;
#pragma unroll
      for (std::uint32_t i = 0; i < kAhead; ++i) {
        if (i >= count)
          break;
        const float share = valid[i] ? expf(scores[h][i] - largest) : 0.0F;
        weight[h] += share;
        context[h].x += share * row_values[i].x;
        context[h].y += share * row_values[i].y;
        context[h].z += share * row_values[i].z;
        context[h].w += share * row_values[i].w;
      }
    }
  };
  for (std::uint32_t at = wave; at < position; at += kAhead * kWaves) {
    float4 row_keys[kAhead], row_values[kAhead];
    bool valid[kAhead];
#pragma unroll
    for (std::uint32_t i = 0; i < kAhead; ++i) {
      const std::uint32_t p = at + i * kWaves;
      valid[i] = p < position;
      const std::uint32_t row = (valid[i] ? p : at) * (kHeadDim / 4);
      row_keys[i] = key_rows[row];
      row_values[i] = value_rows[row];
    }
    attend(row_keys, row_values, valid, kAhead);
  }
  if (wave == 0) {
    const bool valid[1] = {true};
    attend(reinterpret_cast<const float4*>(key) + lane,
           reinterpret_cast<const float4*>(value) + lane, valid, 1);
  }
#pragma unroll
  for (std::uint32_t h = 0; h < 2; ++h) {
    if (lane == 0)
      peaks[wave][h] = make_float2(peak[h], weight[h]);
    reinterpret_cast<float4*>(merged[wave][h])[lane] = context[h];
  }
  __syncthreads();
  float largest = kNone;
#pragma unroll
  for (std::uint32_t w = 0; w < kWaves; ++w)
    largest = fmaxf(largest, peaks[w][half].x);
  float total = 0.0F, sum = 0.0F;
#pragma unroll
  for (std::uint32_t w = 0; w < kWaves; ++w) {
    const float keep = expf(peaks[w][half].x - largest);
    total += peaks[w][half].y * keep;
    sum += merged[w][half][dim] * keep;
  }
  Quantize(sum / total, 0.0F,
           &args.buffers->context[v][(head * 2 + half) * (kHeadDim / kGroup) +
                                     dim / kGroup]);
}

/// The logit of an entry of `State::best`.
GUFO_INLINE float LogitOf(std::uint64_t entry) {
  const auto ordered = static_cast<std::uint32_t>(entry >> 32U);
  return __uint_as_float((ordered & 0x80000000U) != 0 ? ordered ^ 0x80000000U
                                                      : ~ordered);
}

constexpr std::uint32_t kQkvItems = kQkvRows / kItemRows;
constexpr std::uint32_t kOutputItems = kHidden / kItemRows;
constexpr std::uint32_t kGateUpItems = 2 * kWide / kItemRows;
constexpr std::uint32_t kDownItems = kHidden / kItemRows;

__host__ __device__ constexpr std::uint32_t LayerItems(
    std::uint32_t sequences) {
  return kQkvItems + kKeyHeads * sequences + kOutputItems + kGateUpItems +
         kDownItems;
}

/// Runs `args.steps` decode steps in one dispatch. Workgroups claim items of
/// work in the network's order; an item of a stage waits for the last item of
/// the stage before, so those that are ahead already hold their weights when
/// it completes. Nothing is written before that wait, so a workgroup whose wait
/// fails can end and leave its item to the next launch: any part of the
/// workgroups makes progress while the device holds back the others.
template<std::uint32_t kSequences>
__launch_bounds__(kThreads) __global__ void DraftKernel(DraftArgs args) {
  __shared__ std::uint32_t claimed;
  __shared__ float totals[kSequences][kItemRows];
  constexpr std::uint32_t kAttentionItems = kKeyHeads * kSequences;
  constexpr std::uint32_t kLayerItems = LayerItems(kSequences);
  const Program& program = *args.program;
  State* state = args.state;
  Buffers* buffers = args.buffers;
  const std::uint32_t layer_items = program.layer_count * kLayerItems;
  const std::uint32_t step_items = 1 + layer_items + program.head_items;
  const float epsilon = program.epsilon;
  while (true) {
    if (threadIdx.x == 0)
      claimed = __hip_atomic_fetch_add(&state->claimed, 1U, __ATOMIC_RELAXED,
                                       __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    const std::uint32_t ticket = __builtin_amdgcn_readfirstlane(claimed);
    const std::uint32_t step = ticket / step_items;
    if (step >= args.steps)
      return;
    std::uint32_t item = ticket % step_items;
    if (item == 0) {
      if (!WaitFor(args, ticket))
        return;
      const std::uint32_t had_ended = state->ended;
      std::uint32_t ended = had_ended;
      float doubts[kSequences];
#pragma unroll
      for (std::uint32_t v = 0; v < kSequences; ++v) {
        const std::uint32_t token =
            step == 0 ? args.sequences.tokens[v]
                      : ~static_cast<std::uint32_t>(state->best[step - 1][v]);
        if (token == program.stop_tokens[0] || token == program.stop_tokens[1])
          ended |= 1U << v;
        doubts[v] = 0.0F;
        if (step != 0) {
          const float lead = LogitOf(state->best[step - 1][v]) -
                             LogitOf(state->second[step - 1][v]);
          doubts[v] = state->doubts[v] + logf(1.0F + expf(-lead));
          if (doubts[v] > kMaxDoubt)
            ended |= 1U << v;
        }
        const PackedRows embedding{program.embedding};
        for (std::uint32_t dim = threadIdx.x; dim < kHidden; dim += kThreads) {
          const float hidden = embedding.At(token, dim, kHidden);
          buffers->hidden[v][dim] = hidden;
          Quantize(hidden * program.layers[0].input_norm[dim],
                   WaveSum(hidden * hidden), &buffers->normed[v][dim / kGroup]);
        }
      }
      __syncthreads();
      if (threadIdx.x == 0) {
        state->ended = ended;
#pragma unroll
        for (std::uint32_t v = 0; v < kSequences; ++v) {
          state->doubts[v] = doubts[v];
          if ((((ended & ~had_ended) >> v) & 1U) != 0)
            state->lengths[v] = step;
        }
        // Nothing is left to claim once every sequence has ended.
        if (ended == (1U << kSequences) - 1U)
          __hip_atomic_fetch_add(&state->claimed, args.steps * step_items,
                                 __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      }
    } else if (item > layer_items) {
      item -= 1 + layer_items;
      if (!Rows<2, true, kSequences>(args, program.head, buffers->normed[0],
                                kHidden / kGroup, epsilon, item, ticket - item,
                                totals))
        return;
      const std::uint32_t v = threadIdx.x / kItemRows;
      const std::uint32_t r = threadIdx.x % kItemRows;
      if (v < kSequences) {
        const std::uint32_t bits = __float_as_uint(totals[v][r]);
        const std::uint32_t ordered =
            (bits & 0x80000000U) != 0 ? ~bits : bits | 0x80000000U;
        std::uint64_t best = static_cast<std::uint64_t>(ordered) << 32U |
                             ~(item * kItemRows + r);
        std::uint64_t second = 0;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
          const std::uint64_t other = __shfl_xor(best, offset, 32);
          second = max(max(second, __shfl_xor(second, offset, 32)),
                       min(best, other));
          best = max(best, other);
        }
        if (threadIdx.x % 32 == 0) {
          const std::uint64_t held = atomicMax(&state->best[step][v], best);
          atomicMax(&state->second[step][v], max(second, min(best, held)));
        }
      }
    } else {
      const std::uint32_t layer_index = (item - 1) / kLayerItems;
      const Layer& layer = program.layers[layer_index];
      item = (item - 1) % kLayerItems;
      if (item < kQkvItems) {
        if (!Rows<2, true, kSequences>(args, layer.qkv, buffers->normed[0],
                                  kHidden / kGroup, epsilon, item,
                                  ticket - item, totals))
          return;
        const std::uint32_t v = threadIdx.x / kItemRows;
        const std::uint32_t r = threadIdx.x % kItemRows;
        if (v < kSequences)
          buffers->qkv[v][item * kItemRows + r] = totals[v][r];
      } else if ((item -= kQkvItems) < kAttentionItems) {
        if (!WaitFor(args, ticket - item))
          return;
        Attend(args, layer, layer_index, step, item % kKeyHeads,
               item / kKeyHeads);
      } else if ((item -= kAttentionItems) < kOutputItems) {
        if (!Rows<2, false, kSequences>(args, layer.output, buffers->context[0],
                                   kHidden / kGroup, epsilon, item,
                                   ticket - item, totals))
          return;
        AddResidual<kSequences>(buffers, layer.post_norm, item, totals,
                                buffers->post_normed);
      } else if ((item -= kOutputItems) < kGateUpItems) {
        if (!Rows<2, true, kSequences>(args, layer.gate_up, buffers->post_normed[0],
                                  kHidden / kGroup, epsilon, item,
                                  ticket - item, totals))
          return;
        const std::uint32_t v = threadIdx.x / 32, r = threadIdx.x % 32;
        if (v < kSequences) {
          const float gate = totals[v][r], up = totals[v][32 + r];
          Quantize(gate / (1.0F + expf(-gate)) * up, 0.0F,
                   &buffers->activated[v][item]);
        }
      } else {
        item -= kGateUpItems;
        if (!Rows<6, false, kSequences>(args, layer.down, buffers->activated[0],
                                   kWide / kGroup, epsilon, item, ticket - item,
                                   totals))
          return;
        AddResidual<kSequences>(buffers,
                                layer_index + 1 < program.layer_count
                                    ? program.layers[layer_index + 1].input_norm
                                    : program.final_norm,
                                item, totals, buffers->normed);
      }
    }
    __syncthreads();
    if (threadIdx.x == 0)
      __hip_atomic_fetch_add(&state->progress, std::uint64_t{1}, __ATOMIC_ACQ_REL,
                             __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
  }
}


void RequireHip(hipError_t status, const char* operation) {
  if (status != hipSuccess)
    throw std::runtime_error(std::string("Qwen3-ASR draft decoder: ") +
                             operation + ": " + hipGetErrorString(status));
}

constexpr std::size_t Aligned(std::size_t bytes) {
  return (bytes + 255) & ~std::size_t{255};
}

}  // namespace

DraftDecoder::~DraftDecoder() {
  Free();
}

void DraftDecoder::Free() {
  if (allocation_ != nullptr)
    (void)hipFree(allocation_);
  allocation_ = nullptr;
  state_ = nullptr;
  program_ = nullptr;
  layers_ = 0;
  head_items_ = 0;
}

bool DraftDecoder::Create(const DraftSource& source, hipStream_t stream,
                          gufo::hip::BufferSink* counting) {
  Free();
  if (source.hidden_size != kHidden || source.intermediate_size != kWide ||
      source.num_attention_heads != kHeads ||
      source.num_key_value_heads != kKeyHeads || source.head_dim != kHeadDim ||
      source.vocab_size == 0 || source.vocab_size % kItemRows != 0 ||
      source.layers.empty() || source.layers.size() > kMaxLayers ||
      source.embedding.units == nullptr || source.lm_head.units == nullptr)
    return false;
  const auto unit_bytes = [](std::size_t rows, std::size_t columns) {
    return Aligned(rows * (columns / kGroup) * sizeof(Unit));
  };
  const auto scale_bytes = [](std::size_t rows, std::size_t columns) {
    return Aligned(rows / 4 * (columns / kGroup) * sizeof(std::uint32_t));
  };
  const auto matrix_bytes = [&](std::size_t rows, std::size_t columns) {
    return unit_bytes(rows, columns) + scale_bytes(rows, columns);
  };
  const std::size_t layer_bytes =
      matrix_bytes(kQkvRows, kHidden) + matrix_bytes(kHidden, kHidden) +
      matrix_bytes(2 * std::size_t{kWide}, kHidden) +
      matrix_bytes(kHidden, kWide);
  const std::size_t total = source.layers.size() * layer_bytes +
                            matrix_bytes(source.vocab_size, kHidden) +
                            Aligned(sizeof(Program)) + Aligned(sizeof(State)) +
                            Aligned(sizeof(Buffers));
  if (counting != nullptr)
    return counting->Loose(&allocation_, total, "draft decoder");
  if (hipMalloc(&allocation_, total) != hipSuccess) {
    allocation_ = nullptr;
    return false;
  }
  auto* next = static_cast<std::uint8_t*>(allocation_);
  const auto take = [&next](std::size_t bytes) {
    return std::exchange(next, next + Aligned(bytes));
  };
  state_ = take(sizeof(State));
  (void)take(sizeof(Buffers));
  program_ = take(sizeof(Program));
  const auto matrix = [&](std::size_t rows, std::size_t columns) {
    Matrix result{};
    result.units = reinterpret_cast<Unit*>(take(unit_bytes(rows, columns)));
    result.scales =
        reinterpret_cast<std::uint32_t*>(take(scale_bytes(rows, columns)));
    return result;
  };
  const auto quantize_rows = [&](const auto& weights, std::size_t rows,
                                 std::size_t columns, const Matrix& target,
                                 std::size_t first, std::size_t spread) {
    DraftQuantizeKernel<<<static_cast<unsigned>(rows), kThreads, 0, stream>>>(
        weights, static_cast<std::uint32_t>(columns / kGroup), target,
        static_cast<std::uint32_t>(first), static_cast<std::uint32_t>(spread));
  };
  const auto quantize = [&](const void* weights, std::size_t rows,
                            std::size_t columns, const Matrix& target,
                            std::size_t first, std::size_t spread) {
    quantize_rows(Bfloat16Rows{static_cast<const std::uint16_t*>(weights)},
                  rows, columns, target, first, spread);
  };
  Program program{};
  for (std::size_t index = 0; index < source.layers.size(); ++index) {
    const DraftSourceLayer& from = source.layers[index];
    Layer& to = program.layers[index];
    constexpr std::size_t kQuery = std::size_t{kHeads} * kHeadDim;
    constexpr std::size_t kKey = std::size_t{kKeyHeads} * kHeadDim;
    to.qkv = matrix(kQkvRows, kHidden);
    quantize(from.query, kQuery, kHidden, to.qkv, 0, 32);
    quantize(from.key, kKey, kHidden, to.qkv, kQuery, 32);
    quantize(from.value, kKey, kHidden, to.qkv, kQuery + kKey, 32);
    to.output = matrix(kHidden, kHidden);
    quantize(from.output, kHidden, kHidden, to.output, 0, 32);
    to.gate_up = matrix(2 * std::size_t{kWide}, kHidden);
    quantize(from.gate, kWide, kHidden, to.gate_up, 0, 64);
    quantize(from.up, kWide, kHidden, to.gate_up, 32, 64);
    to.down = matrix(kHidden, kWide);
    quantize(from.down, kHidden, kWide, to.down, 0, 32);
    to.input_norm = from.input_norm;
    to.post_norm = from.post_norm;
    to.query_norm = from.query_norm;
    to.key_norm = from.key_norm;
  }
  program.head = matrix(source.vocab_size, kHidden);
  quantize_rows(PackedRows{source.lm_head}, source.vocab_size, kHidden,
                program.head, 0, 32);
  program.final_norm = source.final_norm;
  program.embedding = source.embedding;
  for (std::uint32_t pair = 0; pair < kHeadDim / 2; ++pair)
    program.inverse_frequency[pair] =
        1.0F / std::pow(source.rope_theta, static_cast<float>(2 * pair) /
                                               static_cast<float>(kHeadDim));
  program.epsilon = source.epsilon;
  program.layer_count = static_cast<std::uint32_t>(source.layers.size());
  program.head_items =
      static_cast<std::uint32_t>(source.vocab_size / kItemRows);
  std::ranges::copy(source.stop_tokens, program.stop_tokens);
  layers_ = program.layer_count;
  head_items_ = program.head_items;
  RequireHip(hipMemcpyAsync(program_, &program, sizeof(program),
                            hipMemcpyHostToDevice, stream),
             "copy program");
  RequireHip(hipStreamSynchronize(stream), "quantize");
  RequireHip(hipGetLastError(), "launch quantizer");
  return true;
}

void DraftDecoder::Draft(std::span<const DraftSequence> sequences,
                         std::size_t count, std::span<std::uint32_t> tokens,
                         std::span<std::size_t> lengths, hipStream_t stream,
                         const DraftDispatch& dispatch) {
  launches_ = 0;
  if (allocation_ == nullptr || sequences.empty() ||
      sequences.size() > kMaxSequences || count == 0 || count > kMaxTokens ||
      tokens.size() != sequences.size() * count ||
      lengths.size() != sequences.size() || dispatch.workgroups == 0)
    throw std::invalid_argument("Qwen3-ASR draft shape is invalid");
  DraftArgs args{};
  args.program = static_cast<const Program*>(program_);
  args.state = static_cast<State*>(state_);
  args.buffers = reinterpret_cast<Buffers*>(static_cast<std::uint8_t*>(state_) +
                                            Aligned(sizeof(State)));
  args.steps = static_cast<std::uint32_t>(count);
  args.polls = dispatch.polls;
  args.delay = dispatch.delay;
  for (std::size_t s = 0; s < sequences.size(); ++s) {
    args.sequences.key_caches[s] = sequences[s].key_cache;
    args.sequences.value_caches[s] = sequences[s].value_cache;
    args.sequences.capacities[s] = sequences[s].capacity;
    args.sequences.positions[s] = sequences[s].position;
    args.sequences.tokens[s] = sequences[s].token;
  }
  RequireHip(hipMemsetAsync(state_, 0, sizeof(State), stream), "clear state");
  const auto width = static_cast<std::uint32_t>(sequences.size());
  const std::uint32_t items =
      args.steps * (1 + layers_ * LayerItems(width) + head_items_);
  State state{};
  while (true) {
    [&]<std::size_t... kIndex>(std::index_sequence<kIndex...>) {
      (void)((sequences.size() == kIndex + 1 &&
              (DraftKernel<static_cast<std::uint32_t>(kIndex + 1)>
               <<<dispatch.workgroups, kThreads, 0, stream>>>(args),
               true)) ||
             ...);
    }(std::make_index_sequence<kMaxSequences>{});
    ++launches_;
    RequireHip(hipMemcpyAsync(&state, state_, offsetof(State, second),
                              hipMemcpyDeviceToHost, stream),
               "read tokens");
    RequireHip(hipStreamSynchronize(stream), "draft");
    RequireHip(hipGetLastError(), "launch");
    const auto completed = static_cast<std::uint32_t>(state.progress);
    if (completed == items || state.ended == (1U << width) - 1U)
      break;
    // The launch has stopped after whole stages. Every launch completes the
    // first one it finds, which waits for nothing.
    if (completed <= state.resumed_at)
      throw std::runtime_error("Qwen3-ASR draft decoder made no progress");
    if (launches_ >= dispatch.max_launches)
      throw std::runtime_error("Qwen3-ASR draft decoder stopped too often: "
                               "the GPU held back workgroups");
    state.claimed = completed;
    state.resumed_at = completed;
    state.progress = completed;
    RequireHip(hipMemcpyAsync(state_, &state, offsetof(State, ended),
                              hipMemcpyHostToDevice, stream),
               "resume");
  }
  for (std::size_t s = 0; s < sequences.size(); ++s) {
    lengths[s] = state.lengths[s] != 0 ? state.lengths[s] : count;
    for (std::size_t step = 0; step < lengths[s]; ++step)
      tokens[s * count + step] =
          ~static_cast<std::uint32_t>(state.best[step][s]);
  }
}

}  // namespace gufo::models::qwen3_asr::hip
