#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "src/families/qwen/eager/causal_attention_rows.hpp"
#include "src/families/qwen/eager/decode_stages.hpp"
#include "src/families/qwen/eager/eager_ops.hpp"
#include "src/families/qwen/eager/prompt_program.hpp"
#include "src/runtime/hip/buffer_sink.hpp"

namespace gufo::qwen::eager {
namespace {

using stages::Constant;
using stages::kLanes;
using stages::Rounded;
using stages::Thread;
using stages::WaveUniform;

// The decoder of the 1.7B speech models.
constexpr std::uint32_t kHidden = 2048;
constexpr std::uint32_t kWide = 6144;
constexpr std::uint32_t kHeads = 16;
constexpr std::uint32_t kKeyHeads = 8;
constexpr std::uint32_t kHeadDim = 128;
constexpr std::uint32_t kKeyRows = kKeyHeads * kHeadDim;
constexpr std::uint32_t kQkvRows = kHidden + 2 * kKeyRows;
constexpr std::uint32_t kMaxLayers = 32;
constexpr std::uint32_t kMaxRows = kPromptProgramMaxRows;
constexpr std::uint32_t kPositions = kPromptProgramPositions + 1;

/// The reference adds every third turn of columns to the same partial sum. Each
/// has a wave of its own: that keeps three times the weights on their way.
constexpr std::uint32_t kParts = 3;
constexpr std::uint32_t kRowWaves = 2;
constexpr std::uint32_t kWaves = kParts * kRowWaves;
constexpr std::uint32_t kThreads = kWaves * kLanes;

/// Enough to have the weights on their way; more only wait for each other.
constexpr std::uint32_t kWorkgroups = 80;

// The reference's tiles: 16 columns by 128 rows, of which every row of tiles
// starts further along by this many.
constexpr std::uint32_t kTurnColumns = 16;
constexpr std::uint32_t kTileRows = 128;
constexpr std::uint32_t kTileStep = 24;

/// The words of a packed unit of eight columns.
constexpr std::uint32_t kUnitWords = 3;
/// The words of flags for 32 rows.
constexpr std::uint32_t kFlagWords = 16;

/// The stages of a layer, in order.
enum Kind : std::uint32_t {
  kProject,
  kRotate,
  kAttend,
  kOutput,
  kAddOutput,
  kActivate,
  kDown,
  kAddDown,
  kLayerKinds,
};

/// A matrix and, for each 32 rows, a bit per turn of columns in which one of
/// them has an escape.
struct Matrix {
  PackedMatrix packed;
  const std::uint32_t* flags;
};

struct Layer {
  /// Query, key, value.
  Matrix projections[3];
  Matrix output;
  /// Gate, up.
  Matrix wide[2];
  Matrix down;
  const float* post_norm;
  /// The norm after this layer: the next layer's input norm or the final one.
  const float* next_norm;
  const float* query_norm;
  const float* key_norm;
  // The inputs of the products, `[rows / vectors][column / 2][vector]` with two
  // BF16 values each. They are read through the scalar caches, which an acquire
  // does not invalidate, so every layer has its own.
  std::uint32_t* normalized;
  std::uint32_t* attended;
  std::uint32_t* post_normalized;
  std::uint32_t* activated;
};

/// Counters the workgroups share, cleared before every launch.
struct State {
  std::uint32_t claimed;
  std::uint32_t claimed_line[31];
  /// The items of each stage that are complete.
  std::uint32_t done[1 + kMaxLayers * kLayerKinds];
};

struct Program {
  Layer layers[kMaxLayers];
  const float* input_norm;
  const float2* rotary;
  State* state;
  /// `[part][row][hidden]`.
  float* update;
  hip_bfloat16* normalized;
  /// `[part][row][query, key, value rows]`.
  float* projected;
  /// `[row][head][dim]`.
  float* queries;
  std::uint32_t layer_count;
  float epsilon;
};

struct Span {
  float* keys;
  float* values;
  std::uint32_t capacity;
  std::uint32_t position;
  std::uint32_t first_row;
  std::uint32_t tokens;
};

struct Pass {
  Span spans[kPromptProgramMaxSpans];
  float* hidden;
  std::uint32_t rows;
  /// The span of each row.
  std::uint8_t row_span[kMaxRows];
};

/// How the rows of a pass are laid out: a wave multiplies `vectors` of them,
/// and `groups` waves share a row of weights.
struct Plan {
  std::uint32_t vectors;
  std::uint32_t groups;

  /// The items for `rows` matrix rows.
  [[nodiscard]] __host__ __device__ constexpr std::uint32_t Items(
      std::uint32_t rows) const {
    return rows / kLanes / kRowWaves * groups;
  }
};

/// The rows of tokens a rotation takes at once.
constexpr std::uint32_t kRotated = 4;

template<Plan kPlan>
__device__ __forceinline__ std::uint32_t KindItems(std::uint32_t kind,
                                                   std::uint32_t rows) {
  switch (kind) {
    case kProject:
      return kPlan.Items(kQkvRows);
    case kRotate:
      return kKeyHeads * ((rows + kRotated - 1) / kRotated);
    case kAttend:
      return kKeyHeads * rows;
    case kActivate:
      return kPlan.Items(2 * kWide);
    case kOutput:
    case kDown:
      return kPlan.Items(kHidden);
    default:
      return rows;
  }
}

/// The row `row` of the inputs of a product with `kColumns` columns.
template<Plan kPlan, std::uint32_t kColumns>
struct InputRow {
  hip_bfloat16* values;

  __device__ __forceinline__ InputRow(std::uint32_t* inputs, std::uint32_t row)
      : values(reinterpret_cast<hip_bfloat16*>(
            inputs +
            static_cast<std::size_t>(row / kPlan.vectors) * (kColumns / 2) *
                kPlan.vectors +
            row % kPlan.vectors)) {}

  __device__ __forceinline__ hip_bfloat16& operator[](
      std::uint32_t column) const {
    return values[column / 2 * (2 * kPlan.vectors) + column % 2];
  }
};

/// The products of a packed row per lane with `kVectors` inputs for one of the
/// partial sums of the reference, bit for bit: LaunchTiledGemm with
/// `kSinglesOfThree` takes the turns of 16 columns from `start` on, wrapping
/// around, and adds them to three sums in rotation.
template<std::uint32_t kVectors, typename Ready>
__device__ __forceinline__ void SumTurns(
    const PackedMatrix& matrix, std::uint32_t row, std::uint32_t columns,
    std::uint32_t start, std::uint32_t part, const std::uint32_t* flag_words,
    const std::uint32_t* input_pairs, Ready&& ready, float (&sums)[kVectors]) {
  // A lane reads this many turns ahead: 72 bytes.
  constexpr std::uint32_t kTurns = 3;
  constexpr std::uint32_t kUnits = kTurnColumns / 8;
  using Constants = const __attribute__((address_space(4))) std::uint32_t*;
  // The reference leaves the last turn of 2048 columns empty.
  const std::uint32_t whole = columns / kTurnColumns;
  const std::uint32_t count = (whole + kParts - 1) / kParts;
  const std::uint32_t turns = count * kParts;
  const std::uint32_t* const units =
      reinterpret_cast<const std::uint32_t*>(matrix.units) +
      static_cast<std::size_t>(row) * (columns / 8 * kUnitWords);
  const PackedRow info = matrix.rows[row];
  const auto flags = (Constants)flag_words;
  struct Words {
    std::uint32_t values[kTurns][kUnits * kUnitWords];
  };
  const auto place = [&](std::uint32_t turn) GUFO_INLINE {
    const std::uint32_t at = start + part + turn * kParts;
    return at >= turns ? at - turns : at;
  };
  const auto load = [&](std::uint32_t turn, Words& words) GUFO_INLINE {
#pragma unroll
    for (std::uint32_t t = 0; t < kTurns; ++t) {
      const std::uint32_t at = place(turn + t);
      const std::uint32_t* const from =
          units +
          (turn + t < count && at < whole ? at * (kUnits * kUnitWords) : 0);
      const auto first = *reinterpret_cast<const uint4*>(from);
      const auto last = *reinterpret_cast<const uint2*>(from + 4);
      words.values[t][0] = first.x;
      words.values[t][1] = first.y;
      words.values[t][2] = first.z;
      words.values[t][3] = first.w;
      words.values[t][4] = last.x;
      words.values[t][5] = last.y;
    }
  };
#pragma unroll
  for (std::uint32_t v = 0; v < kVectors; ++v)
    sums[v] = 0.0F;
  Words next;
  load(0, next);
  ready();
  // Constant loads count as invariant, so without this they could move up.
  asm volatile("" : "+s"(input_pairs) : : "memory");
  const auto inputs = (Constants)input_pairs;
  for (std::uint32_t turn = 0; turn < count; turn += kTurns) {
    const Words current = next;
    if (turn + kTurns < count)
      load(turn + kTurns, next);
#pragma unroll
    for (std::uint32_t t = 0; t < kTurns; ++t) {
      const std::uint32_t at = place(turn + t);
      if (turn + t >= count || at == whole)
        continue;
      const bool flagged = ((flags[at / 32] >> (at % 32)) & 1U) != 0;
#pragma unroll
      for (std::uint32_t u = 0; u < kUnits; ++u) {
        const std::uint32_t* const words = &current.values[t][u * kUnitWords];
        const std::uint32_t fields[8] = {
            words[0] << 20U,
            words[0] << 8U,
            (words[0] >> 4U) | (words[1] << 28U),
            words[1] << 16U,
            words[1] << 4U,
            (words[1] >> 8U) | (words[2] << 24U),
            words[2] << 12U,
            words[2],
        };
        float weights[8];
#pragma unroll
        for (std::uint32_t k = 0; k < 8; ++k)
          weights[k] =
              __uint_as_float((static_cast<std::uint32_t>(
                                   static_cast<std::int32_t>(fields[k]) >> 4) &
                               0x87FF0000U) +
                              info.exponent_base);
        if (flagged) {
#pragma unroll
          for (std::uint32_t k = 0; k < 8; ++k)
            if ((fields[k] & 0x78000000U) == 0)
              weights[k] = 0.0F;
          for (std::uint32_t e = 0; e < info.escape_count; ++e) {
            const PackedEscape escape = matrix.escapes[info.escape_begin + e];
#pragma unroll
            for (std::uint32_t k = 0; k < 8; ++k)
              if (escape.column == at * kTurnColumns + u * 8 + k)
                weights[k] = __uint_as_float(escape.bits);
          }
        }
        const auto x =
            inputs + static_cast<std::size_t>(at * (kTurnColumns / 2) + u * 4) *
                         kVectors;
        constexpr std::uint32_t kPairs = kVectors > 24   ? 1
                                         : kVectors > 16 ? 2
                                                         : 4;
#pragma unroll
        for (std::uint32_t from = 0; from < 4; from += kPairs) {
          std::uint32_t pairs[kPairs][kVectors];
          __builtin_amdgcn_sched_barrier(0);
#pragma unroll
          for (std::uint32_t k = 0; k < kPairs; ++k)
#pragma unroll
            for (std::uint32_t v = 0; v < kVectors; ++v)
              pairs[k][v] = x[(from + k) * kVectors + v];
          __builtin_amdgcn_sched_barrier(0);
          // Two vectors a column apart form an instruction pair: they read
          // different weights.
#pragma unroll
          for (std::uint32_t step = 0; step <= 2 * kPairs; ++step) {
            float input[kVectors];
#pragma unroll
            for (std::uint32_t v = 0; v < kVectors; ++v) {
              const std::uint32_t k = step - v % 2;
              if (k < 2 * kPairs) {
                const std::uint32_t pair = pairs[k / 2][v];
                input[v] = __uint_as_float(k % 2 != 0 ? pair & 0xFFFF0000U
                                                      : pair << 16U);
                asm volatile("" : "+s"(input[v]));
              }
            }
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (std::uint32_t v = 0; v < kVectors; ++v) {
              const std::uint32_t k = step - v % 2;
              if (k < 2 * kPairs)
                sums[v] =
                    __builtin_fmaf(input[v], weights[2 * from + k], sums[v]);
            }
          }
        }
      }
    }
  }
}

/// The vectors whose SwiGLU a wave computes at once.
constexpr std::uint32_t kActivated = 2;

template<Plan kPlan>
struct Local {
  union {
    /// The partial sums of the gate and the up rows.
    float parts[2][kParts][kWaves * kActivated][kLanes];
    stages::NormLocal norm;
    __align__(16) std::uint16_t scores[causal::kSharing * kPositions];
  };
  std::uint32_t ticket;
};

/// Item `item` of a product; that of the gate and up rows includes their
/// SwiGLU.
template<Plan kPlan, typename Ready>
__device__ __forceinline__ void Multiply(const Program& program,
                                         const Layer& layer, std::uint32_t kind,
                                         std::uint32_t item, Ready&& ready,
                                         Local<kPlan>& local) {
  constexpr std::uint32_t kVectors = kPlan.vectors;
  const std::uint32_t lane = threadIdx.x % kLanes;
  const std::uint32_t wave = WaveUniform(threadIdx.x / kLanes);
  const std::uint32_t part = wave % kParts;
  const std::uint32_t group = item % kPlan.groups;
  std::uint32_t row_wave = item / kPlan.groups * kRowWaves + wave / kParts;
  std::uint32_t output_row = row_wave * kLanes + lane;

  const Matrix* matrix = nullptr;
  std::uint32_t columns = kHidden;
  const std::uint32_t* inputs = nullptr;
  float* output = Constant(program.update);
  std::uint32_t width = kHidden;
  switch (kind) {
    case kProject: {
      constexpr std::uint32_t kEach = kKeyRows / kLanes;
      const std::uint32_t quarter = row_wave / kEach;
      matrix = &layer.projections[quarter < 2 ? 0 : quarter - 1];
      row_wave -= quarter < 2 ? 0 : quarter * kEach;
      inputs = Constant(layer.normalized);
      output = Constant(program.projected);
      width = kQkvRows;
      break;
    }
    case kOutput:
      matrix = &layer.output;
      inputs = Constant(layer.attended);
      break;
    case kActivate:
      matrix = &layer.wide[row_wave % 2];
      row_wave /= 2;
      output_row = row_wave * kLanes + lane;
      inputs = Constant(layer.post_normalized);
      break;
    default:
      matrix = &layer.down;
      inputs = Constant(layer.activated);
      columns = kWide;
      break;
  }
  // The starts come around after a power of two of rows of tiles.
  const std::uint32_t starts = columns == kHidden ? 4 : 16;
  float sums[kVectors];
  SumTurns<kVectors>(
      Constant(matrix->packed), row_wave * kLanes + lane, columns,
      kTileStep * (row_wave / (kTileRows / kLanes) % starts), part,
      Constant(matrix->flags) + row_wave * kFlagWords,
      inputs + static_cast<std::size_t>(group) * (columns / 2) * kVectors,
      ready, sums);
  if (kind != kActivate) {
    output +=
        (static_cast<std::size_t>(part * kMaxRows) + group * kVectors) * width;
#pragma unroll
    for (std::uint32_t v = 0; v < kVectors; ++v)
      output[static_cast<std::size_t>(v) * width + output_row] = sums[v];
    return;
  }
  constexpr std::uint32_t kBatch = kWaves * kActivated;
  std::uint32_t* const activated = Constant(layer.activated);
#pragma unroll
  for (std::uint32_t from = 0; from < kVectors; from += kBatch) {
    __syncthreads();
#pragma unroll
    for (std::uint32_t v = from; v < min(from + kBatch, kVectors); ++v)
      local.parts[wave / kParts][part][v - from][lane] = sums[v];
    __syncthreads();
#pragma unroll
    for (std::uint32_t i = 0; i < kActivated; ++i) {
      const std::uint32_t v = wave * kActivated + i;
      if (from + v >= kVectors)
        break;
      const auto total = [&](std::uint32_t which) GUFO_INLINE {
        const auto& parts = local.parts[which];
        return Rounded((parts[0][v][lane] + parts[1][v][lane]) +
                       parts[2][v][lane]);
      };
      const float gate = total(0);
      const float scaled = Rounded(gate / (1.0F + expf(-gate)));
      InputRow<kPlan, kWide>(activated,
                             group * kVectors + from + v)[output_row] =
          hip_bfloat16(scaled * total(1));
    }
  }
}

/// A row of the results of a product.
struct TotalRow {
  /// `[part][row][width]`.
  const float* parts;
  std::size_t stride;

  __device__ __forceinline__ float operator[](std::size_t at) const {
    return (parts[at] + parts[at + stride]) + parts[at + 2 * stride];
  }
};

/// QK norm and rotary embedding of a key head and its two query heads for
/// `kRotated` rows. The first waves take the two queries, the key and the
/// value.
template<typename Ready>
__device__ __forceinline__ void Rotate(const Program& program, const Pass& pass,
                                       std::uint32_t layer, std::uint32_t first,
                                       std::uint32_t head, Ready&& ready) {
  constexpr std::uint32_t kPer = kHeadDim / kLanes;
  const std::uint32_t thread = Thread();
  const std::uint32_t lane = thread % kLanes;
  const std::uint32_t wave = WaveUniform(thread / kLanes);
  const float* norm = Constant(wave < 2 ? program.layers[layer].query_norm
                                        : program.layers[layer].key_norm);
  const float2* const rotary = Constant(program.rotary);
  const TotalRow projected{Constant(program.projected), kMaxRows * kQkvRows};
  const std::uint32_t from =
      (wave < 2 ? 2 * head + wave : kHeads + (wave - 2) * kKeyHeads + head) *
      kHeadDim;
  float scales[kPer];
#pragma unroll
  for (std::uint32_t i = 0; i < kPer; ++i)
    scales[i] = norm[lane + i * kLanes];
  ready();
  float x[kRotated][kPer];
  float2 angles[kRotated][2];
  std::uint32_t positions[kRotated];
#pragma unroll
  for (std::uint32_t r = 0; r < kRotated; ++r) {
    const std::uint32_t row = min(first + r, pass.rows - 1);
    const Span& span = pass.spans[pass.row_span[row]];
    positions[r] = span.position + row - span.first_row;
#pragma unroll
    for (std::uint32_t i = 0; i < kPer; ++i)
      x[r][i] = Rounded(projected[static_cast<std::size_t>(row) * kQkvRows +
                                  from + lane + i * kLanes]);
#pragma unroll
    for (std::uint32_t i = 0; i < 2; ++i)
      angles[r][i] = rotary[positions[r] * (kHeadDim / 2) + lane + i * kLanes];
  }
#pragma unroll
  for (std::uint32_t r = 0; r < kRotated; ++r) {
    const std::uint32_t row = first + r;
    if (row >= pass.rows)
      break;
    if (wave < 3)
      stages::NormalizeAndRotate(x[r], scales, angles[r],
                                 Constant(program.epsilon));
    const Span& span = pass.spans[pass.row_span[row]];
    float* const output =
        wave < 2
            ? Constant(program.queries) +
                  (static_cast<std::size_t>(row) * kHeads + 2 * head + wave) *
                      kHeadDim
            : (wave == 2 ? span.keys : span.values) +
                  (static_cast<std::size_t>(layer * kKeyHeads + head) *
                       span.capacity +
                   positions[r]) *
                      kHeadDim;
#pragma unroll
    for (std::uint32_t i = 0; i < kPer; ++i)
      output[lane + i * kLanes] = x[r][i];
  }
}

/// Attention of both query heads of a key head for a row.
template<Plan kPlan, typename Ready>
__device__ __forceinline__ void Attend(const Program& program, const Pass& pass,
                                       std::uint32_t layer, std::uint32_t row,
                                       std::uint32_t head, Ready&& ready,
                                       Local<kPlan>& local) {
  // The waves after the first ones have no scores to take the softmax of.
  std::uint32_t thread = threadIdx.x;
  asm volatile("" : "+v"(thread));
  const Span& span = pass.spans[pass.row_span[row]];
  const std::size_t cache = static_cast<std::size_t>(layer * kKeyHeads + head) *
                            span.capacity * kHeadDim;
  const float* const queries = Constant(program.queries);
  const int visible =
      static_cast<int>(span.position + row - span.first_row + 1);
  __builtin_assume(visible < causal::kLaneSums);
  const std::size_t from =
      (static_cast<std::size_t>(row) * kHeads + 2 * head) * kHeadDim;
  float context[causal::kSharing];
  causal::Attend<1>(
      span.keys + cache, span.values + cache, visible, visible, 0,
      static_cast<int>(thread),
      [&](int query, int vector) GUFO_INLINE {
        // Scalar loads would come from a cache that the wait does not
        // invalidate.
        asm volatile("" : "+v"(vector));
        return reinterpret_cast<const float4*>(
            queries + from +
            static_cast<std::uint32_t>(query) * kHeadDim)[vector];
      },
      ready, local.scores, context);
  if (thread >= kHeadDim)
    return;
  const InputRow<kPlan, kHidden> attended(
      Constant(program.layers[layer].attended), row);
#pragma unroll
  for (std::uint32_t query = 0; query < causal::kSharing; ++query)
    attended[(2 * head + query) * kHeadDim + thread] =
        hip_bfloat16(context[query]);
}

template<Plan kPlan, typename Ready>
__device__ __forceinline__ void RunItem(const Program& program,
                                        const Pass& pass, std::uint32_t at,
                                        std::uint32_t kind, std::uint32_t item,
                                        Ready&& ready, Local<kPlan>& local) {
  const Layer& layer = program.layers[at];
  switch (kind) {
    case kProject:
    case kOutput:
    case kActivate:
    case kDown:
      Multiply<kPlan>(program, layer, kind, item, ready, local);
      break;
    case kRotate:
      Rotate(program, pass, at, item / kKeyHeads * kRotated, item % kKeyHeads,
             ready);
      break;
    case kAttend:
      Attend<kPlan>(program, pass, at, item / kKeyHeads, item % kKeyHeads,
                    ready, local);
      break;
    default: {
      const std::size_t row = static_cast<std::size_t>(item) * kHidden;
      const float epsilon = Constant(program.epsilon);
      const TotalRow update{Constant(program.update) + row, kMaxRows * kHidden};
      // So few items separate the additions that even the residual may not be
      // there yet.
      ready();
      if (kind == kAddDown && at + 1 == Constant(program.layer_count))
        stages::AddAndNormalize<kHidden>(
            update, Constant(layer.next_norm), epsilon, pass.hidden + row,
            Constant(program.normalized) + row, [] {}, local.norm);
      else
        stages::AddAndNormalize<kHidden>(
            update,
            Constant(kind == kAddOutput ? layer.post_norm : layer.next_norm),
            epsilon, pass.hidden + row,
            InputRow<kPlan, kHidden>(
                Constant(kind == kAddOutput
                             ? layer.post_normalized
                             : program.layers[at + 1].normalized),
                item),
            [] {}, local.norm);
      break;
    }
  }
}

template<Plan kPlan>
__launch_bounds__(kThreads) __global__
    void PromptProgramKernel(const Program* __restrict__ device_program,
                             const Pass pass) {
  __shared__ Local<kPlan> local;
  const Program& program = *device_program;
  State* state = Constant(program.state);
  const std::uint32_t rows = pass.rows;
  std::uint32_t layer_items = 0;
#pragma unroll
  for (std::uint32_t kind = 0; kind < kLayerKinds; ++kind)
    layer_items += KindItems<kPlan>(kind, rows);
  const std::uint32_t tickets =
      rows + Constant(program.layer_count) * layer_items;
  // The last stage this workgroup has seen complete.
  std::uint32_t known = 0;
  while (true) {
    if (threadIdx.x == 0)
      local.ticket = __hip_atomic_fetch_add(
          &state->claimed, 1U, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    const std::uint32_t ticket = WaveUniform(local.ticket);
    __syncthreads();
    if (ticket >= tickets)
      return;
    std::uint32_t stage = 0;
    if (ticket < rows) {
      stages::NormalizeRow<kHidden>(
          Constant(program.input_norm), Constant(program.epsilon),
          pass.hidden + static_cast<std::size_t>(ticket) * kHidden,
          InputRow<kPlan, kHidden>(Constant(program.layers[0].normalized),
                                   ticket),
          local.norm);
    } else {
      const std::uint32_t layer = (ticket - rows) / layer_items;
      std::uint32_t item = ticket - rows - layer * layer_items;
      std::uint32_t kind = 0;
      std::uint32_t before = rows;
      while (kind + 1 < kLayerKinds) {
        const std::uint32_t items = KindItems<kPlan>(kind, rows);
        if (item < items)
          break;
        item -= items;
        before = items;
        ++kind;
      }
      stage = 1 + layer * kLayerKinds + kind;
      const auto ready = [&]() GUFO_INLINE {
        if (known < stage)
          stages::WaitFor(&state->done[stage - 1], before);
      };
      RunItem<kPlan>(program, pass, layer, kind, item, ready, local);
      known = stage;
    }
    __syncthreads();
    if (threadIdx.x == 0)
      (void)__hip_atomic_fetch_add(&state->done[stage], 1U, __ATOMIC_RELEASE,
                                   __HIP_MEMORY_SCOPE_AGENT);
  }
}

/// The flags of a matrix; a workgroup takes 32 rows. A weight of zero has an
/// escape's code too.
__launch_bounds__(kLanes) __global__
    void FlagEscapesKernel(PackedMatrix matrix, std::uint32_t* flags,
                           std::uint32_t columns) {
  __shared__ std::uint32_t bits[kFlagWords];
  const std::uint32_t row = blockIdx.x * kLanes + threadIdx.x;
  if (threadIdx.x < kFlagWords)
    bits[threadIdx.x] = 0;
  __syncthreads();
  const std::uint32_t* const units =
      reinterpret_cast<const std::uint32_t*>(matrix.units) +
      static_cast<std::size_t>(row) * (columns / 8 * kUnitWords);
  for (std::uint32_t u = 0; u < columns / 8; ++u) {
    const std::uint32_t* const words = units + u * kUnitWords;
    const std::uint32_t fields[8] = {
        words[0] << 20U, words[0] << 8U, (words[0] >> 4U) | (words[1] << 28U),
        words[1] << 16U, words[1] << 4U, (words[1] >> 8U) | (words[2] << 24U),
        words[2] << 12U, words[2],
    };
    bool found = false;
#pragma unroll
    for (std::uint32_t k = 0; k < 8; ++k)
      found |= (fields[k] & 0x78000000U) == 0;
    const std::uint32_t turn = u * 8 / kTurnColumns;
    if (found)
      __hip_atomic_fetch_or(&bits[turn / 32], 1U << (turn % 32),
                            __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
  }
  __syncthreads();
  if (threadIdx.x < kFlagWords)
    flags[blockIdx.x * kFlagWords + threadIdx.x] = bits[threadIdx.x];
}

void RequireHip(hipError_t status, const char* operation) {
  if (status != hipSuccess)
    throw std::runtime_error(std::string("Qwen prompt program: ") + operation +
                             ": " + hipGetErrorString(status));
}

}  // namespace

PromptProgram::~PromptProgram() {
  Free();
}

void PromptProgram::Free() {
  if (allocation_ != nullptr)
    (void)hipFree(allocation_);
  allocation_ = nullptr;
  program_ = nullptr;
}

bool PromptProgram::Create(const DecodeProgramSource& source,
                           hipStream_t stream,
                           gufo::hip::BufferSink* counting) {
  Free();
  const std::size_t layers = source.layers.size();
  if (layers == 0 || layers > kMaxLayers || source.hidden_size != kHidden ||
      source.intermediate_size != kWide ||
      source.num_attention_heads != kHeads ||
      source.num_key_value_heads != kKeyHeads || source.head_dim != kHeadDim)
    return false;

  std::size_t total = 0;
  const auto reserve = [&](std::size_t bytes) {
    const std::size_t offset = total;
    total += (bytes + 255) / 256 * 256;
    return offset;
  };
  constexpr std::size_t kLayerRows = kQkvRows + 2 * kHidden + 2 * kWide;
  constexpr std::size_t kLayerColumns = 3 * kHidden + kWide;
  constexpr std::size_t kInputWords = kMaxRows / 2;
  const std::size_t program_at = reserve(sizeof(Program));
  const std::size_t state_at = reserve(sizeof(State));
  const std::size_t rotary_at =
      reserve(kPositions * (kHeadDim / 2) * sizeof(float2));
  const std::size_t update_at =
      reserve(kParts * kMaxRows * kHidden * sizeof(float));
  const std::size_t normalized_at =
      reserve(kMaxRows * kHidden * sizeof(hip_bfloat16));
  const std::size_t projected_at =
      reserve(kParts * kMaxRows * kQkvRows * sizeof(float));
  const std::size_t queries_at = reserve(kMaxRows * kHidden * sizeof(float));
  const std::size_t flags_at = reserve(layers * kLayerRows / kLanes *
                                       kFlagWords * sizeof(std::uint32_t));
  const std::size_t inputs_at =
      reserve(layers * kLayerColumns * kInputWords * sizeof(std::uint32_t));
  if (counting != nullptr)
    return counting->Loose(&allocation_, total, "program");
  if (hipMalloc(&allocation_, total) != hipSuccess) {
    allocation_ = nullptr;
    return false;
  }
  const auto at = [&]<typename Value>(Value** pointer, std::size_t offset) {
    *pointer =
        reinterpret_cast<Value*>(static_cast<std::byte*>(allocation_) + offset);
  };
  RequireHip(hipMemsetAsync(allocation_, 0, total, stream), "clear");

  std::uint32_t* flags = nullptr;
  at(&flags, flags_at);
  const auto flagged = [&](const PackedMatrix& matrix, std::uint32_t rows,
                           std::uint32_t columns) {
    const Matrix result{.packed = matrix, .flags = flags};
    FlagEscapesKernel<<<rows / kLanes, kLanes, 0, stream>>>(matrix, flags,
                                                            columns);
    flags += rows / kLanes * kFlagWords;
    return result;
  };
  std::uint32_t* inputs = nullptr;
  at(&inputs, inputs_at);
  const auto input = [&](std::uint32_t columns) {
    std::uint32_t* const result = inputs;
    inputs += columns * kInputWords;
    return result;
  };
  Program program{};
  for (std::size_t l = 0; l < layers; ++l) {
    const DecodeProgramLayer& from = source.layers[l];
    program.layers[l] = {
        .projections = {flagged(from.query, kHidden, kHidden),
                        flagged(from.key, kKeyRows, kHidden),
                        flagged(from.value, kKeyRows, kHidden)},
        .output = flagged(from.output, kHidden, kHidden),
        .wide = {flagged(from.gate, kWide, kHidden),
                 flagged(from.up, kWide, kHidden)},
        .down = flagged(from.down, kHidden, kWide),
        .post_norm = from.post_norm,
        .next_norm = l + 1 < layers ? source.layers[l + 1].input_norm
                                    : source.final_norm,
        .query_norm = from.query_norm,
        .key_norm = from.key_norm,
        .normalized = input(kHidden),
        .attended = input(kHidden),
        .post_normalized = input(kHidden),
        .activated = input(kWide),
    };
  }
  program.input_norm = source.layers.front().input_norm;
  float* rotary = nullptr;
  at(&rotary, rotary_at);
  program.rotary = reinterpret_cast<const float2*>(rotary);
  at(&program.state, state_at);
  at(&program.update, update_at);
  at(&program.normalized, normalized_at);
  at(&program.projected, projected_at);
  at(&program.queries, queries_at);
  program.layer_count = static_cast<std::uint32_t>(layers);
  program.epsilon = source.epsilon;

  std::byte* device_program = nullptr;
  at(&device_program, program_at);
  LaunchBfloat16RotaryTable(rotary, kPositions, kHeadDim, source.rope_theta,
                            stream);
  RequireHip(hipMemcpyAsync(device_program, &program, sizeof(program),
                            hipMemcpyHostToDevice, stream),
             "upload");
  RequireHip(hipStreamSynchronize(stream), "prepare");
  RequireHip(hipGetLastError(), "prepare");
  program_ = device_program;
  state_ = program.state;
  normalized_ = program.normalized;
  return true;
}

bool PromptProgram::Launch(float* hidden, std::span<const PromptSpan> spans,
                           hipStream_t stream) const {
  if (program_ == nullptr || spans.empty() ||
      spans.size() > kPromptProgramMaxSpans)
    return false;
  Pass pass{};
  for (std::size_t s = 0; s < spans.size(); ++s) {
    const PromptSpan& span = spans[s];
    const std::uint32_t end = span.position + span.tokens;
    if (span.tokens == 0 || end > span.capacity ||
        end > kPromptProgramPositions || span.tokens > kMaxRows - pass.rows)
      return false;
    pass.spans[s] = {.keys = span.keys,
                     .values = span.values,
                     .capacity = span.capacity,
                     .position = span.position,
                     .first_row = pass.rows,
                     .tokens = span.tokens};
    std::fill_n(pass.row_span + pass.rows, span.tokens,
                static_cast<std::uint8_t>(s));
    pass.rows += span.tokens;
  }
  pass.hidden = hidden;
  RequireHip(hipMemsetAsync(state_, 0, sizeof(State), stream), "clear state");
  const auto launch = [&]<Plan kPlan>() {
    PromptProgramKernel<kPlan><<<kWorkgroups, kThreads, 0, stream>>>(
        static_cast<const Program*>(program_), pass);
  };
  if (pass.rows <= 8)
    launch.template operator()<Plan{.vectors = 8, .groups = 1}>();
  else if (pass.rows <= 12)
    launch.template operator()<Plan{.vectors = 6, .groups = 2}>();
  else if (pass.rows <= 16)
    launch.template operator()<Plan{.vectors = 8, .groups = 2}>();
  else if (pass.rows <= 20)
    launch.template operator()<Plan{.vectors = 10, .groups = 2}>();
  else
    launch.template operator()<Plan{.vectors = 12, .groups = 2}>();
  return true;
}

}  // namespace gufo::qwen::eager
