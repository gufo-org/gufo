#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <gufo/ext/experimental/buffer_sink.hpp>
#include <limits>
#include <stdexcept>
#include <string>

#include "src/families/qwen/eager/decode_stages.hpp"
#include "src/models/qwen3_tts/hip/predictor_program.hpp"

namespace gufo::models::qwen3_tts::hip {
namespace {

namespace stages = ::gufo::qwen::eager::stages;
using ::gufo::qwen::eager::DecodeProgramLayer;
using ::gufo::qwen::eager::PackedMatrix;
using ::gufo::qwen::eager::PredictorSampleParams;
using stages::Constant;
using stages::kLanes;
using stages::kThreads;
using stages::kWaves;
using stages::Rounded;
using stages::RowPlan;
using stages::Thread;
using stages::WaveUniform;

// The predictor's shape.
constexpr std::uint32_t kHidden = 1024;
constexpr std::uint32_t kWide = 3072;
constexpr std::uint32_t kHeads = 16;
constexpr std::uint32_t kKeyHeads = 8;
constexpr std::uint32_t kHeadDim = 128;
constexpr std::uint32_t kQueryRows = kHeads * kHeadDim;
constexpr std::uint32_t kKeyRows = kKeyHeads * kHeadDim;
constexpr std::uint32_t kQkvRows = kQueryRows + 2 * kKeyRows;
constexpr std::uint32_t kMaxLayers = 8;
constexpr std::uint32_t kMaxPasses = 15;
/// The first pass has two tokens, each of the others one.
constexpr std::uint32_t kFirstTokens = 2;
constexpr std::uint32_t kPositions = 16;
constexpr std::uint32_t kMaxVocab = 2048;
constexpr std::uint32_t kMaxFrames = kPredictorProgramMaxFrames;

constexpr std::uint32_t kWorkgroups = 120;
/// The order of the partial sums of LaunchPackedGemv for these models.
constexpr std::uint32_t kOrderWaves = 8;

/// For `kFrames` frames, `kVectors` vectors at a time.
template<std::uint32_t kFrames, std::uint32_t kVectors>
constexpr RowPlan Plan(std::uint32_t columns) {
  const std::uint32_t waves = columns / 1024 == 3 ? 4 : columns / 1024;
  const std::uint32_t sets = columns / 256 / waves;
  return {.columns = columns,
          .shape = {.waves = waves,
                    .sets = sets,
                    .input_sets = kVectors > 4 ? (sets == 3 ? 1U : 2U) : sets},
          .rows = 1};
}

/// The rows a workgroup computes at once.
template<std::uint32_t kFrames>
constexpr std::uint32_t RowsPerItem(std::uint32_t columns) {
  return Plan<kFrames, 1>(columns).item_rows();
}

/// The stages of a layer, in order, and the two that end a pass.
enum Kind : std::uint32_t {
  kProject,
  kAttend,
  kOutput,
  kAddOutput,
  kActivate,
  kDown,
  kAddDown,
  kLayerKinds,
  kHead = kLayerKinds,
  kSelect,
};

/// The items of each stage of a layer for `frames` frames.
template<std::uint32_t kFrames>
__device__ __forceinline__ std::uint32_t KindItems(std::uint32_t kind,
                                                   std::uint32_t frames) {
  switch (kind) {
    case kProject:
      return kQkvRows / RowsPerItem<kFrames>(kHidden);
    case kAttend:
      return kKeyHeads * frames;
    case kOutput:
      return kHidden / RowsPerItem<kFrames>(kQueryRows);
    case kActivate:
      return 2 * kWide / RowsPerItem<kFrames>(kHidden);
    case kDown:
      return kHidden / RowsPerItem<kFrames>(kWide);
    default:
      return frames;
  }
}

constexpr std::uint32_t kMaxStages =
    1 + kMaxPasses * (kMaxLayers * kLayerKinds + 2);

struct Layer {
  /// Query, key, value.
  PackedMatrix projections[3];
  PackedMatrix output;
  /// Gate, up.
  PackedMatrix wide[2];
  PackedMatrix down;
  const float* post_norm;
  /// The norm after this layer: the next layer's input norm or the final one.
  const float* next_norm;
  const float* query_norm;
  const float* key_norm;
};

/// Counters the workgroups share, cleared before every launch.
struct State {
  std::uint32_t claimed;
  std::uint32_t claimed_line[31];
  /// The items of each stage that are complete.
  std::uint32_t done[kMaxStages];
};

struct Program {
  Layer layers[kMaxLayers];
  PackedMatrix heads[kMaxPasses];
  const hip_bfloat16* embeddings[kMaxPasses];
  const float* input_norm;
  const float2* rotary;
  /// One of each per frame.
  const PredictorSampleParams* params;
  const double* uniforms;
  std::uint32_t* codes;
  std::uint32_t* nonfinite;

  State* state;
  // The vectors of a pass are `[token][frame]`.
  /// `[vector][hidden]`.
  float* hidden;
  float* update;
  hip_bfloat16* normalized;
  /// `[vector][query, key, value rows]`.
  float* projected;
  /// `[vector][head][dim]`.
  hip_bfloat16* attended;
  /// `[vector][wide]`.
  hip_bfloat16* activated;
  /// `[frame][vocab]`.
  float* logits;
  /// `[frame][kSpareWeights]`.
  double* weights;
  /// `[frame][layer][key head][position][dim]`, BF16 bits.
  std::uint16_t* keys;
  std::uint16_t* values;

  std::uint32_t layer_count;
  std::uint32_t pass_count;
  std::uint32_t vocab;
  float epsilon;
};

struct AttentionLocal {
  float query[2][kHeadDim];
  float keys[kPositions][kHeadDim];
  std::uint16_t values[kPositions][kHeadDim];
  float probabilities[2][kPositions];
};

constexpr std::uint32_t kLocalWeights = 504;
constexpr std::uint32_t kSpareWeights = kMaxVocab + 8;

struct SamplerLocal {
  std::uint32_t candidates[kMaxVocab];
  union {
    std::uint32_t histogram[256];
    std::uint32_t sorted[kThreads];
    double weights[kLocalWeights + 8];
  };
  double sum;
  std::uint32_t wave_totals[kWaves];
  std::uint32_t nonfinite;
  std::uint32_t count;
  std::uint32_t bucket;
  std::uint32_t remaining;
  std::uint32_t code;
};

struct Local {
  union {
    stages::RowsLocal rows;
    stages::NormLocal norm;
    AttentionLocal attention;
    SamplerLocal sampler;
  };
  std::uint32_t ticket;
};

/// Both query heads of a key head of a frame for the tokens from `position` on:
/// QK norm, rotary embedding and attention over the positions so far. The four
/// waves take the two queries, the key and the value. The tokens' vectors are
/// `frame`, `frame + kFrames`, ....
template<std::uint32_t kFrames, std::uint32_t kTokens, typename Ready>
__device__ __forceinline__ void Attend(const Program& program,
                                       std::uint32_t layer_index,
                                       std::uint32_t frame, std::uint32_t head,
                                       std::uint32_t position, Ready&& ready,
                                       AttentionLocal& local) {
  const std::uint32_t thread = Thread();
  const std::uint32_t lane = thread % kLanes;
  const std::uint32_t wave = WaveUniform(thread / kLanes);
  constexpr std::uint32_t kPer = kHeadDim / kLanes;
  const Layer& layer = program.layers[layer_index];
  const std::size_t cache =
      (static_cast<std::size_t>(frame * kMaxLayers + layer_index) * kKeyHeads +
       head) *
      kPositions * kHeadDim;
  std::uint16_t* keys = Constant(program.keys) + cache;
  std::uint16_t* values = Constant(program.values) + cache;
  const float* projected =
      Constant(program.projected) + static_cast<std::size_t>(frame) * kQkvRows;
  hip_bfloat16* output =
      Constant(program.attended) + static_cast<std::size_t>(frame) * kQueryRows;
  const float2* rotary = Constant(program.rotary);
  const float epsilon = Constant(program.epsilon);

  // The rows from `position` on are an earlier frame's and get replaced.
  std::uint16_t old_keys[kPositions];
  std::uint16_t old_values[kPositions];
#pragma unroll
  for (std::uint32_t p = 0; p < kPositions; ++p) {
    old_keys[p] = keys[p * kHeadDim + thread];
    old_values[p] = values[p * kHeadDim + thread];
  }
  const float* norm = Constant(wave < 2 ? layer.query_norm : layer.key_norm);
  float scales[kPer];
#pragma unroll
  for (std::uint32_t i = 0; i < kPer; ++i)
    scales[i] = norm[lane + i * kLanes];
  float2 angles[kTokens][2];
#pragma unroll
  for (std::uint32_t v = 0; v < kTokens; ++v)
#pragma unroll
    for (std::uint32_t i = 0; i < 2; ++i)
      angles[v][i] =
          rotary[(position + v) * (kHeadDim / 2) + lane + i * kLanes];
  ready();
#pragma unroll
  for (std::uint32_t p = 0; p < kPositions; ++p) {
    local.keys[p][thread] =
        __uint_as_float(static_cast<std::uint32_t>(old_keys[p]) << 16U);
    local.values[p][thread] = old_values[p];
  }
  __syncthreads();

  const std::uint32_t row =
      (wave < 2 ? 2 * head + wave : kHeads + (wave - 2) * kKeyHeads + head) *
      kHeadDim;
#pragma unroll
  for (std::uint32_t v = 0; v < kTokens; ++v) {
    const std::uint32_t at = position + v;
    float x[kPer];
#pragma unroll
    for (std::uint32_t i = 0; i < kPer; ++i)
      x[i] =
          Rounded(projected[v * kFrames * kQkvRows + row + lane + i * kLanes]);
    if (wave < 3)
      stages::NormalizeAndRotate(x, scales, angles[v], epsilon);
#pragma unroll
    for (std::uint32_t i = 0; i < kPer; ++i) {
      const std::uint32_t dim = lane + i * kLanes;
      const auto bits =
          static_cast<std::uint16_t>(__float_as_uint(x[i]) >> 16U);
      if (wave < 2) {
        local.query[wave][dim] = x[i];
      } else if (wave == 2) {
        local.keys[at][dim] = x[i];
        keys[at * kHeadDim + dim] = bits;
      } else {
        local.values[at][dim] = bits;
        values[at * kHeadDim + dim] = bits;
      }
    }
    __syncthreads();

    if (wave < 2) {
      // One lane per position.
      const bool visible = lane <= at;
      const auto* q = reinterpret_cast<const float4*>(local.query[wave]);
      const auto* k =
          reinterpret_cast<const float4*>(local.keys[lane % kPositions]);
      float dot = 0.0F;
#pragma unroll
      for (std::uint32_t d = 0; d < kHeadDim / 4; ++d) {
        const float4 a = q[d];
        const float4 b = k[d];
        dot += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        // Keeps the loads next to their products, which need few registers.
        if (d % 8 == 7)
          asm volatile("" : "+v"(dot));
        __builtin_amdgcn_sched_barrier(0);
      }
      const float scale = 1.0F / sqrtf(static_cast<float>(kHeadDim));
      const float score = visible ? Rounded(Rounded(dot) * scale)
                                  : -std::numeric_limits<float>::infinity();
      float maximum = score;
#pragma unroll
      for (int offset = 16; offset > 0; offset /= 2)
        maximum = fmaxf(maximum, __shfl_xor(maximum, offset, 32));
      const float weight = visible ? expf(score - maximum) : 0.0F;
      float sum = weight;
#pragma unroll
      for (int offset = 16; offset > 0; offset /= 2)
        sum += __shfl_down(sum, offset, 32);
      const float inverse = 1.0F / WaveUniform(sum);
      if (lane < kPositions)
        local.probabilities[wave][lane] = Rounded(weight * inverse);
    }
    __syncthreads();

    float results[2] = {};
#pragma unroll
    for (std::uint32_t p = 0; p < kPositions; ++p) {
      const float value = __uint_as_float(
          static_cast<std::uint32_t>(local.values[p][thread]) << 16U);
#pragma unroll
      for (std::uint32_t q = 0; q < 2; ++q) {
        const float next = results[q] + local.probabilities[q][p] * value;
        results[q] = p <= at ? next : results[q];
      }
    }
#pragma unroll
    for (std::uint32_t q = 0; q < 2; ++q)
      output[(v * kFrames * kHeads + 2 * head + q) * kHeadDim + thread] =
          hip_bfloat16(results[q]);
    if (v + 1 < kTokens)
      __syncthreads();
  }
}

/// The order of BF16 scores as 16-bit integers.
__device__ __forceinline__ std::uint32_t ScoreKey(float score) {
  const std::uint32_t bits = score == 0.0F ? 0U : __float_as_uint(score);
  return ((bits & 0x80000000U) != 0U ? ~bits : bits ^ 0x80000000U) >> 16U;
}

__device__ __forceinline__ double KeyScore(std::uint32_t key) {
  const std::uint32_t bits =
      (key & 0x8000U) != 0U ? (key ^ 0x8000U) : (~key & 0xFFFFU);
  return static_cast<double>(__uint_as_float(bits << 16U));
}

__device__ __forceinline__ std::uint32_t Larger(std::uint32_t a,
                                                std::uint32_t b) {
  return a > b ? a : b;
}

/// Calls `use(value)` for the first `count` values in order, several of which
/// are on their way at once, until it returns false.
template<typename Use>
__device__ __forceinline__ void ForEach(const double* values,
                                        std::uint32_t count, Use&& use) {
  constexpr std::uint32_t kAhead = 8;
  bool more = true;
  for (std::uint32_t i = 0; more && i < count; i += kAhead) {
    double ahead[kAhead];
#pragma unroll
    for (std::uint32_t j = 0; j < kAhead; ++j)
      ahead[j] = values[i + j];
#pragma unroll
    for (std::uint32_t j = 0; j < kAhead; ++j)
      if (more && i + j < count)
        more = use(ahead[j]);
  }
}

/// Draws from the `count` sorted candidates. `weights` has room for them and
/// seven more.
__device__ __forceinline__ void Choose(const PredictorSampleParams& params,
                                       double uniform, std::uint32_t count,
                                       double* weights, SamplerLocal& local) {
  const std::uint32_t thread = Thread();
  const double maximum = KeyScore(local.candidates[0] >> 16U);
  const double temperature = static_cast<double>(params.temperature);
  for (std::uint32_t i = thread; i < count; i += kThreads)
    weights[i] =
        exp((KeyScore(local.candidates[i] >> 16U) - maximum) / temperature);
  __syncthreads();
  if (thread == 0) {
    double sum = 0.0;
    ForEach(weights, count, [&](double weight) GUFO_INLINE {
      sum += weight;
      return true;
    });
    std::uint32_t kept = count;
    if (params.top_p < 1.0F) {
      const double threshold = sum * static_cast<double>(params.top_p);
      sum = 0.0;
      kept = 0;
      ForEach(weights, count, [&](double weight) GUFO_INLINE {
        sum += weight;
        ++kept;
        return sum < threshold;
      });
    }
    local.sum = sum;
    local.count = kept;
  }
  __syncthreads();
  const std::uint32_t kept = local.count;
  const double sum = local.sum;
  for (std::uint32_t i = thread; i < kept; i += kThreads)
    weights[i] = weights[i] / sum;
  __syncthreads();
  if (thread == 0) {
    std::uint32_t chosen = 0;
    double cumulative = 0.0;
    ForEach(weights, kept - 1, [&](double weight) GUFO_INLINE {
      cumulative += weight;
      const bool more = cumulative < uniform;
      chosen += more ? 1 : 0;
      return more;
    });
    local.code = 0xFFFFU - (local.candidates[chosen] & 0xFFFFU);
  }
}

/// The code LaunchSamplePredictorToken selects from BF16 logits, for every
/// thread.
///
/// A candidate is its score's key over its inverted token, so the larger one
/// is better and the lower token wins a tie.
__device__ __forceinline__ std::uint32_t Sample(
    const float* logits, std::uint32_t vocab,
    const PredictorSampleParams& params, double uniform, double* spare,
    std::uint32_t* nonfinite, SamplerLocal& local) {
  constexpr std::uint32_t kPer = kMaxVocab / kThreads;
  const std::uint32_t thread = Thread();
  const std::uint32_t lane = thread % kLanes;
  const std::uint32_t wave = thread / kLanes;
  if (thread == 0) {
    local.nonfinite = 0;
    local.count = 0;
  }
  __syncthreads();
  std::uint32_t own[kPer];
  std::uint32_t best = 0;
  bool finite = true;
#pragma unroll
  for (std::uint32_t j = 0; j < kPer; ++j) {
    const std::uint32_t token = thread + j * kThreads;
    own[j] = 0;
    if (token < vocab) {
      const float score = Rounded(logits[token]);
      finite = finite && isfinite(score);
      own[j] = (ScoreKey(score) << 16U) | (0xFFFFU - token);
      best = Larger(best, own[j]);
    }
  }
  if (!finite)
    local.nonfinite = 1;
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2)
    best = Larger(best, __shfl_xor(best, offset, 32));
  if (lane == 0)
    local.wave_totals[wave] = best;
  __syncthreads();
  if (local.nonfinite != 0) {
    if (thread == 0)
      *nonfinite = 1;
    return 0;
  }
  best = 0;
#pragma unroll
  for (std::uint32_t w = 0; w < kWaves; ++w)
    best = Larger(best, local.wave_totals[w]);
  if (params.sample == 0)
    return 0xFFFFU - (best & 0xFFFFU);
  __syncthreads();

  // The key of the `top_k`th best score, a byte at a time. Ties stay in.
  std::uint32_t cutoff = 0;
  if (params.top_k != 0 && params.top_k < vocab) {
    std::uint32_t remaining = params.top_k;
#pragma unroll
    for (int shift = 24; shift >= 16; shift -= 8) {
      local.histogram[thread] = 0;
      local.histogram[thread + kThreads] = 0;
      __syncthreads();
#pragma unroll
      for (std::uint32_t j = 0; j < kPer; ++j)
        if (own[j] != 0 && (shift == 24 || (own[j] >> 24U) == cutoff))
          atomicAdd(&local.histogram[(own[j] >> shift) & 0xFFU], 1U);
      __syncthreads();
      const std::uint32_t first = local.histogram[255 - 2 * thread];
      const std::uint32_t both = first + local.histogram[254 - 2 * thread];
      std::uint32_t scan = both;
#pragma unroll
      for (int offset = 1; offset < 32; offset *= 2) {
        const std::uint32_t lower = __shfl_up(scan, offset, 32);
        if (lane >= static_cast<std::uint32_t>(offset))
          scan += lower;
      }
      if (lane == kLanes - 1)
        local.wave_totals[wave] = scan;
      __syncthreads();
      std::uint32_t before = scan - both;
#pragma unroll
      for (std::uint32_t w = 0; w + 1 < kWaves; ++w)
        before += w < wave ? local.wave_totals[w] : 0;
      if (before < remaining && before + both >= remaining) {
        const bool second = before + first < remaining;
        local.bucket = 255 - 2 * thread - (second ? 1 : 0);
        local.remaining = remaining - before - (second ? first : 0);
      }
      __syncthreads();
      cutoff = (cutoff << 8U) | local.bucket;
      remaining = local.remaining;
      __syncthreads();
    }
  }
#pragma unroll
  for (std::uint32_t j = 0; j < kPer; ++j)
    if (own[j] != 0 && (own[j] >> 16U) >= cutoff)
      local.candidates[atomicAdd(&local.count, 1U)] = own[j];
  __syncthreads();
  const std::uint32_t count = local.count;

  if (count <= kThreads) {
    // Candidates are distinct, so the number of better ones is a place.
    const std::uint32_t mine = thread < count ? local.candidates[thread] : 0;
    std::uint32_t rank = 0;
    for (std::uint32_t i = 0; i < count; i += 8)
#pragma unroll
      for (std::uint32_t j = i; j < i + 8; ++j)
        rank += j < count && local.candidates[j] > mine ? 1 : 0;
    if (thread < count)
      local.sorted[rank] = mine;
    __syncthreads();
    if (thread < count)
      local.candidates[thread] = local.sorted[thread];
    __syncthreads();
  } else {
    std::uint32_t size = 1;
    while (size < count)
      size *= 2;
    for (std::uint32_t i = count + thread; i < size; i += kThreads)
      local.candidates[i] = 0;
    __syncthreads();
    for (std::uint32_t length = 2; length <= size; length *= 2)
      for (std::uint32_t stride = length / 2; stride > 0; stride /= 2) {
        for (std::uint32_t pair = thread; pair < size / 2; pair += kThreads) {
          const std::uint32_t i = pair / stride * stride * 2 + pair % stride;
          const std::uint32_t a = local.candidates[i];
          const std::uint32_t b = local.candidates[i + stride];
          if ((i & length) == 0U ? a < b : a > b) {
            local.candidates[i] = b;
            local.candidates[i + stride] = a;
          }
        }
        __syncthreads();
      }
  }

  if (count <= kLocalWeights)
    Choose(params, uniform, count, local.weights, local);
  else
    Choose(params, uniform, count, spare, local);
  __syncthreads();
  return local.code;
}

/// Where a claimed ticket is in the program.
struct Place {
  std::uint32_t pass;
  std::uint32_t layer;
  std::uint32_t kind;
  std::uint32_t item;
  std::uint32_t stage;
  /// The items of the stage before.
  std::uint32_t before;
};

template<std::uint32_t kFrames>
__device__ __forceinline__ Place Locate(std::uint32_t ticket,
                                        std::uint32_t layers,
                                        std::uint32_t head_items,
                                        std::uint32_t frames) {
  std::uint32_t layer_items = 0;
#pragma unroll
  for (std::uint32_t kind = 0; kind < kLayerKinds; ++kind)
    layer_items += KindItems<kFrames>(kind, frames);
  const std::uint32_t pass_items = layers * layer_items + head_items + frames;
  Place place;
  place.pass = ticket / pass_items;
  std::uint32_t rest = ticket - place.pass * pass_items;
  place.layer = rest / layer_items;
  if (place.layer >= layers) {
    place.layer = layers;
    rest -= layers * layer_items;
    const bool head = rest < head_items;
    place.kind = head ? kHead : kSelect;
    place.item = head ? rest : rest - head_items;
    place.before = head ? frames : head_items;
  } else {
    rest -= place.layer * layer_items;
    place.kind = 0;
    // The frames' rows, or the ticket that starts the program.
    place.before = place.pass + place.layer == 0 ? 1 : frames;
    while (place.kind < kAddDown) {
      const std::uint32_t items = KindItems<kFrames>(place.kind, frames);
      if (rest < items)
        break;
      rest -= items;
      place.before = items;
      ++place.kind;
    }
    place.item = rest;
  }
  place.stage = 1 + place.pass * (layers * kLayerKinds + 2) +
                place.layer * kLayerKinds +
                (place.layer < layers ? place.kind : place.kind - kHead);
  return place;
}

/// Selects the code of pass `pass` of a frame and prepares the next pass's
/// input.
template<typename Ready>
__device__ __forceinline__ void Select(const Program& program,
                                       std::uint32_t pass, std::uint32_t frame,
                                       Ready&& ready, Local& local) {
  constexpr std::uint32_t kPer = kHidden / kThreads;
  const std::uint32_t thread = Thread();
  const std::uint32_t passes = Constant(program.pass_count);
  const std::uint32_t vocab = Constant(program.vocab);
  const PredictorSampleParams params =
      Constant(Constant(program.params)[frame]);
  const double uniform =
      Constant(Constant(program.uniforms)[frame * passes + pass]);
  const float* weight = Constant(program.input_norm);
  float scales[kPer];
#pragma unroll
  for (std::uint32_t i = 0; i < kPer; ++i)
    scales[i] = weight[thread + i * kThreads];
  ready();
  const std::uint32_t code = WaveUniform(
      Sample(Constant(program.logits) + frame * vocab, vocab, params, uniform,
             Constant(program.weights) + frame * kSpareWeights,
             Constant(program.nonfinite), local.sampler));
  if (threadIdx.x == 0)
    Constant(program.codes)[frame * (passes + 1) + pass + 1] = code;
  if (pass + 1 == passes)
    return;
  const hip_bfloat16* embedding = Constant(program.embeddings[pass]) +
                                  static_cast<std::size_t>(code) * kHidden;
  float values[kPer];
#pragma unroll
  for (std::uint32_t i = 0; i < kPer; ++i)
    values[i] = static_cast<float>(embedding[thread + i * kThreads]);
  __syncthreads();
  stages::Normalize<kHidden>(
      values, scales, Constant(program.epsilon),
      Constant(program.hidden) + static_cast<std::size_t>(frame) * kHidden,
      Constant(program.normalized) + static_cast<std::size_t>(frame) * kHidden,
      local.norm);
}

/// An item of a pass of `kTokens` tokens per frame, whose vectors follow each
/// other. `kFrames` is the number of frames or more; the vectors past the
/// frames have room in every buffer.
template<std::uint32_t kFrames, std::uint32_t kTokens, typename Ready>
__device__ __forceinline__ void RunItem(const Program& program,
                                        const Place& place, Ready&& ready,
                                        Local& local) {
  // More than eight vectors do not fit in the registers. The second half finds
  // the weights in the cache.
  constexpr std::uint32_t kSweeps = kFrames * kTokens > 8 ? kTokens : 1;
  constexpr std::uint32_t kVectors = kFrames * kTokens / kSweeps;
  const Layer& layer = program.layers[place.layer];
  const std::uint32_t kind = place.kind;
  switch (kind) {
    case kProject:
    case kActivate:
    case kHead: {
      constexpr std::uint32_t kRows = RowsPerItem<kFrames>(kHidden);
      constexpr std::uint32_t kPart = kKeyRows / kRows;
      // Two parts of query rows, one of key and one of value rows.
      const std::uint32_t part = place.item / kPart;
      const std::uint32_t before =
          kind != kProject || part < 2 ? 0 : part * kPart;
      const PackedMatrix* const matrices =
          kind == kProject    ? &layer.projections[part < 2 ? 0 : part - 1]
          : kind == kActivate ? layer.wide
                              : &program.heads[place.pass];
      const std::uint32_t rows = kind == kProject    ? kQkvRows
                                 : kind == kActivate ? kWide
                                                     : Constant(program.vocab);
      // The head takes the last token of the frames.
      const hip_bfloat16* input =
          Constant(program.normalized) +
          (kind == kHead && place.pass == 0 ? kFrames * kHidden : 0);
      float* output = kind == kProject
                          ? Constant(program.projected) + before * kRows
                          : Constant(program.logits);
#pragma unroll 1
      for (std::uint32_t sweep = 0; sweep < kSweeps; ++sweep) {
        if (sweep != 0)
          __syncthreads();
        stages::Rows<kOrderWaves, Plan<kFrames, kVectors>(kHidden), kVectors>(
            matrices, kind == kActivate, place.item - before,
            input + sweep * kVectors * kHidden,
            output + sweep * kVectors * kQkvRows,
            Constant(program.activated) + sweep * kVectors * kWide, rows,
            [&]() GUFO_INLINE {
              if (sweep == 0)
                ready();
            },
            local.rows);
      }
      break;
    }
    case kAttend:
      Attend<kFrames, kTokens>(
          program, place.layer, place.item / kKeyHeads, place.item % kKeyHeads,
          place.pass == 0 ? 0 : place.pass + 1, ready, local.attention);
      break;
    case kOutput:
#pragma unroll 1
      for (std::uint32_t sweep = 0; sweep < kSweeps; ++sweep) {
        if (sweep != 0)
          __syncthreads();
        stages::Rows<kOrderWaves, Plan<kFrames, kVectors>(kQueryRows),
                     kVectors>(
            Constant(layer.output), place.item,
            Constant(program.attended) + sweep * kVectors * kQueryRows,
            Constant(program.update) + sweep * kVectors * kHidden, kHidden,
            [&]() GUFO_INLINE {
              if (sweep == 0)
                ready();
            },
            local.rows);
      }
      break;
    case kDown:
#pragma unroll 1
      for (std::uint32_t sweep = 0; sweep < kSweeps; ++sweep) {
        if (sweep != 0)
          __syncthreads();
        stages::Rows<kOrderWaves, Plan<kFrames, kVectors>(kWide), kVectors>(
            Constant(layer.down), place.item,
            Constant(program.activated) + sweep * kVectors * kWide,
            Constant(program.update) + sweep * kVectors * kHidden, kHidden,
            [&]() GUFO_INLINE {
              if (sweep == 0)
                ready();
            },
            local.rows);
      }
      break;
    case kSelect:
      if constexpr (kTokens == 1)
        Select(program, place.pass, place.item, ready, local);
      break;
    default:
#pragma unroll 1
      for (std::uint32_t token = 0; token < kTokens; ++token) {
        if (token != 0)
          __syncthreads();
        const std::size_t row =
            static_cast<std::size_t>(token * kFrames + place.item) * kHidden;
        stages::AddAndNormalize<kHidden>(
            Constant(program.update) + row,
            Constant(kind == kAddOutput ? layer.post_norm : layer.next_norm),
            Constant(program.epsilon), Constant(program.hidden) + row,
            Constant(program.normalized) + row,
            [&]() GUFO_INLINE {
              if (token == 0)
                ready();
            },
            local.norm);
      }
      break;
  }
}

template<std::uint32_t kFrames>
__launch_bounds__(kThreads) __global__
    void PredictorProgramKernel(const Program* __restrict__ device_program,
                                std::uint32_t frames) {
  __shared__ Local local;
  const Program& program = *device_program;
  State* state = Constant(program.state);
  const std::uint32_t layers = Constant(program.layer_count);
  const std::uint32_t head_items =
      Constant(program.vocab) / RowsPerItem<kFrames>(kHidden);
  std::uint32_t pass_items = head_items + frames;
#pragma unroll
  for (std::uint32_t kind = 0; kind < kLayerKinds; ++kind)
    pass_items += layers * KindItems<kFrames>(kind, frames);
  const std::uint32_t tickets = 1 + Constant(program.pass_count) * pass_items;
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
    if (ticket == 0) {
      for (std::size_t v = 0; v < kFirstTokens * kFrames; ++v) {
        __syncthreads();
        stages::NormalizeRow<kHidden>(
            Constant(program.input_norm), Constant(program.epsilon),
            Constant(program.hidden) + v * kHidden,
            Constant(program.normalized) + v * kHidden, local.norm);
      }
    } else {
      const Place place =
          Locate<kFrames>(ticket - 1, layers, head_items, frames);
      stage = place.stage;
      const auto ready = [&]() GUFO_INLINE {
        if (known < stage)
          stages::WaitFor(&state->done[stage - 1], place.before);
      };
      if (place.pass == 0 && place.kind < kHead)
        RunItem<kFrames, kFirstTokens>(program, place, ready, local);
      else
        RunItem<kFrames, 1>(program, place, ready, local);
      known = stage;
    }
    __syncthreads();
    if (threadIdx.x == 0)
      (void)__hip_atomic_fetch_add(&state->done[stage], 1U, __ATOMIC_RELEASE,
                                   __HIP_MEMORY_SCOPE_AGENT);
  }
}

void RequireHip(hipError_t status, const char* operation) {
  if (status != hipSuccess)
    throw std::runtime_error(std::string("Qwen3-TTS predictor program: ") +
                             operation + ": " + hipGetErrorString(status));
}

}  // namespace

PredictorProgram::~PredictorProgram() {
  Free();
}

void PredictorProgram::Free() {
  if (allocation_ != nullptr)
    (void)hipFree(allocation_);
  allocation_ = nullptr;
}

bool PredictorProgram::Create(const PredictorProgramSource& source,
                              hipStream_t stream,
                              gufo::hip::BufferSink* counting) {
  Free();
  const std::size_t layers = source.layers.size();
  const std::size_t passes = source.heads.size();
  if (layers == 0 || layers > kMaxLayers || passes == 0 ||
      passes > kMaxPasses || source.embeddings.size() + 1 < passes ||
      source.vocab_size == 0 || source.vocab_size > kMaxVocab ||
      source.vocab_size % RowsPerItem<1>(kHidden) != 0 ||
      source.hidden_size != kHidden || source.intermediate_size != kWide ||
      source.num_attention_heads != kHeads ||
      source.num_key_value_heads != kKeyHeads || source.head_dim != kHeadDim)
    return false;

  std::size_t total = 0;
  const auto reserve = [&](std::size_t bytes) {
    const std::size_t offset = total;
    total += (bytes + 255) / 256 * 256;
    return offset;
  };
  constexpr std::size_t kVectors = kFirstTokens * kMaxFrames;
  constexpr std::size_t kCaches = kMaxFrames * kMaxLayers * kKeyHeads *
                                  kPositions * kHeadDim * sizeof(std::uint16_t);
  const std::size_t program_at = reserve(sizeof(Program));
  const std::size_t state_at = reserve(sizeof(State));
  const std::size_t rotary_at =
      reserve(kPositions * (kHeadDim / 2) * sizeof(float2));
  const std::size_t hidden_at = reserve(kVectors * kHidden * sizeof(float));
  const std::size_t update_at = reserve(kVectors * kHidden * sizeof(float));
  const std::size_t normalized_at =
      reserve(kVectors * kHidden * sizeof(hip_bfloat16));
  const std::size_t projected_at = reserve(kVectors * kQkvRows * sizeof(float));
  const std::size_t attended_at =
      reserve(kVectors * kQueryRows * sizeof(hip_bfloat16));
  const std::size_t activated_at =
      reserve(kVectors * kWide * sizeof(hip_bfloat16));
  const std::size_t logits_at = reserve(kMaxFrames * kMaxVocab * sizeof(float));
  const std::size_t weights_at =
      reserve(kMaxFrames * kSpareWeights * sizeof(double));
  const std::size_t keys_at = reserve(kCaches);
  const std::size_t values_at = reserve(kCaches);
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

  Program program{};
  for (std::size_t l = 0; l < layers; ++l) {
    const DecodeProgramLayer& from = source.layers[l];
    program.layers[l] = {
        .projections = {from.query, from.key, from.value},
        .output = from.output,
        .wide = {from.gate, from.up},
        .down = from.down,
        .post_norm = from.post_norm,
        .next_norm = l + 1 < layers ? source.layers[l + 1].input_norm
                                    : source.final_norm,
        .query_norm = from.query_norm,
        .key_norm = from.key_norm,
    };
  }
  std::copy(source.heads.begin(), source.heads.end(), program.heads);
  for (std::size_t p = 0; p + 1 < passes; ++p)
    program.embeddings[p] =
        static_cast<const hip_bfloat16*>(source.embeddings[p]);
  program.input_norm = source.layers.front().input_norm;
  program.params = source.params;
  program.uniforms = source.uniforms;
  program.codes = source.codes;
  program.nonfinite = source.nonfinite;
  float* rotary = nullptr;
  at(&rotary, rotary_at);
  program.rotary = reinterpret_cast<const float2*>(rotary);
  at(&program.state, state_at);
  at(&program.hidden, hidden_at);
  at(&program.update, update_at);
  at(&program.normalized, normalized_at);
  at(&program.projected, projected_at);
  at(&program.attended, attended_at);
  at(&program.activated, activated_at);
  at(&program.logits, logits_at);
  at(&program.weights, weights_at);
  at(&program.keys, keys_at);
  at(&program.values, values_at);
  program.layer_count = static_cast<std::uint32_t>(layers);
  program.pass_count = static_cast<std::uint32_t>(passes);
  program.vocab = source.vocab_size;
  program.epsilon = source.epsilon;

  void* device_program = nullptr;
  at(reinterpret_cast<std::byte**>(&device_program), program_at);
  RequireHip(hipMemsetAsync(allocation_, 0, total, stream), "clear");
  ::gufo::qwen::eager::LaunchBfloat16RotaryTable(rotary, kPositions, kHeadDim,
                                                 source.rope_theta, stream);
  RequireHip(hipMemcpyAsync(device_program, &program, sizeof(program),
                            hipMemcpyHostToDevice, stream),
             "upload");
  RequireHip(hipStreamSynchronize(stream), "prepare");
  RequireHip(hipGetLastError(), "prepare");
  program_ = device_program;
  state_ = program.state;
  input_ = program.hidden;
  return true;
}

std::size_t PredictorProgram::Rows(std::size_t frames) {
  return frames == 5 || frames == 7 ? frames + 1 : frames;
}

void PredictorProgram::Launch(std::size_t frames, hipStream_t stream) const {
  RequireHip(hipMemsetAsync(state_, 0, sizeof(State), stream), "clear state");
  const auto launch = [&]<std::uint32_t kFrames>() {
    PredictorProgramKernel<kFrames><<<kWorkgroups, kThreads, 0, stream>>>(
        static_cast<const Program*>(program_),
        static_cast<std::uint32_t>(frames));
  };
  switch (Rows(frames)) {
    case 1:
      launch.template operator()<1>();
      break;
    case 2:
      launch.template operator()<2>();
      break;
    case 3:
      launch.template operator()<3>();
      break;
    case 4:
      launch.template operator()<4>();
      break;
    case 6:
      launch.template operator()<6>();
      break;
    case 8:
      launch.template operator()<8>();
      break;
    default:
      throw std::invalid_argument(
          "Qwen3-TTS predictor program: invalid number of frames");
  }
}

}  // namespace gufo::models::qwen3_tts::hip
