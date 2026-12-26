#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#include "src/families/qwen/eager/causal_attention_rows.hpp"
#include "src/families/qwen/eager/decode_program.hpp"
#include "src/families/qwen/eager/decode_stages.hpp"
#include "src/families/qwen/eager/eager_ops.hpp"
#include "src/runtime/hip/buffer_sink.hpp"

namespace gufo::qwen::eager {
namespace {

using stages::Constant;
using stages::kLanes;
using stages::kThreads;
using stages::Rounded;
using stages::RowPlan;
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
constexpr std::uint32_t kMaxRows = kDecodeProgramMaxRows;

constexpr std::uint32_t kWorkgroups = 120;
constexpr std::size_t kMaxSharedBytes = 56U * 1024U;

template<std::uint32_t kOrderWaves, std::uint32_t kVectors>
constexpr RowPlan Plan(std::uint32_t columns) {
  constexpr bool kMany = kVectors > 4;
  if (kOrderWaves == 1)
    return {.columns = columns,
            .shape = {.waves = 1, .sets = 8, .input_sets = kMany ? 2U : 4U},
            .rows = 1};
  if (columns == kHidden)
    return {.columns = columns,
            .shape = {.waves = 2, .sets = 4, .input_sets = kMany ? 2U : 4U},
            .rows = 2};
  return {.columns = columns,
          .shape = {.waves = 4, .sets = 6, .input_sets = kMany ? 3U : 6U},
          .rows = 1};
}

/// The rows a workgroup computes at once.
template<std::uint32_t kOrderWaves>
constexpr std::uint32_t RowsPerItem(std::uint32_t columns) {
  return Plan<kOrderWaves, 1>(columns).item_rows();
}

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

/// The items of each stage for `rows` tokens.
template<std::uint32_t kOrderWaves>
__device__ __forceinline__ std::uint32_t KindItems(std::uint32_t kind,
                                                   std::uint32_t rows) {
  constexpr std::uint32_t kShort = RowsPerItem<kOrderWaves>(kHidden);
  constexpr std::uint32_t kLong = RowsPerItem<kOrderWaves>(kWide);
  switch (kind) {
    case kProject:
      return kQkvRows / kShort;
    case kRotate:
    case kAttend:
      return kKeyHeads * rows;
    case kOutput:
      return kHidden / kShort;
    case kActivate:
      return 2 * kWide / kShort;
    case kDown:
      return kHidden / kLong;
    default:
      return rows;
  }
}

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
  std::uint32_t done[1 + kMaxLayers * kLayerKinds];
};

struct Program {
  Layer layers[kMaxLayers];
  const float* input_norm;
  const float2* rotary;
  State* state;
  /// `[row][hidden]`.
  float* update;
  hip_bfloat16* normalized;
  /// `[row][query, key, value rows]`.
  float* projected;
  /// `[row][head][dim]`.
  float* queries;
  hip_bfloat16* attended;
  /// `[row][wide]`.
  hip_bfloat16* activated;
  std::uint32_t layer_count;
  float epsilon;
};

struct Row {
  float* keys;
  float* values;
  std::uint32_t capacity;
  std::uint32_t position;
  /// The keys and values in the caches before the launch.
  std::uint32_t settled;
  std::uint32_t reserved;
};

__device__ __forceinline__ Row Constant(const Row& row) {
  return {.keys = stages::Constant(row.keys),
          .values = stages::Constant(row.values),
          .capacity = stages::Constant(row.capacity),
          .position = stages::Constant(row.position),
          .settled = stages::Constant(row.settled),
          .reserved = 0};
}

struct Pass {
  Row rows[kMaxRows];
  float* hidden;
  std::uint32_t count;
  std::uint32_t reserved;
};

struct Local {
  union {
    stages::RowsLocal rows;
    stages::NormLocal norm;
  };
  std::uint32_t ticket;
};

/// QK norm and rotary embedding of a key head of a row and its two query
/// heads. The four waves take the two queries, the key and the value.
template<typename Ready>
__device__ __forceinline__ void Rotate(const Program& program, const Row& token,
                                       std::uint32_t layer, std::uint32_t row,
                                       std::uint32_t head, Ready&& ready) {
  constexpr std::uint32_t kPer = kHeadDim / kLanes;
  const std::uint32_t thread = Thread();
  const std::uint32_t lane = thread % kLanes;
  const std::uint32_t wave = WaveUniform(thread / kLanes);
  const float* norm = Constant(wave < 2 ? program.layers[layer].query_norm
                                        : program.layers[layer].key_norm);
  const float2* rotary =
      Constant(program.rotary) +
      static_cast<std::size_t>(token.position) * (kHeadDim / 2);
  float scales[kPer];
#pragma unroll
  for (std::uint32_t i = 0; i < kPer; ++i)
    scales[i] = norm[lane + i * kLanes];
  float2 angles[2];
#pragma unroll
  for (std::uint32_t i = 0; i < 2; ++i)
    angles[i] = rotary[lane + i * kLanes];
  ready();
  const std::uint32_t from =
      (wave < 2 ? 2 * head + wave : kHeads + (wave - 2) * kKeyHeads + head) *
      kHeadDim;
  const float* projected =
      Constant(program.projected) + static_cast<std::size_t>(row) * kQkvRows;
  float x[kPer];
#pragma unroll
  for (std::uint32_t i = 0; i < kPer; ++i)
    x[i] = Rounded(projected[from + lane + i * kLanes]);
  if (wave < 3)
    stages::NormalizeAndRotate(x, scales, angles, Constant(program.epsilon));
  float* const output =
      wave < 2
          ? Constant(program.queries) +
                (static_cast<std::size_t>(row) * kHeads + 2 * head + wave) *
                    kHeadDim
          : (wave == 2 ? token.keys : token.values) +
                (static_cast<std::size_t>(layer * kKeyHeads + head) *
                     token.capacity +
                 token.position) *
                    kHeadDim;
#pragma unroll
  for (std::uint32_t i = 0; i < kPer; ++i)
    output[lane + i * kLanes] = x[i];
}

/// Attention of both query heads of a key head for a row.
template<typename Ready>
__device__ __forceinline__ void Attend(const Program& program, const Row& token,
                                       std::uint32_t layer, std::uint32_t row,
                                       std::uint32_t head, Ready&& ready) {
  extern __shared__ __align__(16) std::uint16_t scores[];
  const std::uint32_t thread = Thread();
  const std::size_t cache = static_cast<std::size_t>(layer * kKeyHeads + head) *
                            token.capacity * kHeadDim;
  const std::size_t from =
      (static_cast<std::size_t>(row) * kHeads + 2 * head) * kHeadDim;
  const float* const queries = Constant(program.queries) + from;
  float context[causal::kSharing];
  causal::Attend<1>(
      token.keys + cache, token.values + cache,
      static_cast<int>(token.position + 1),
      static_cast<int>(token.position + 1), static_cast<int>(token.settled),
      static_cast<int>(thread),
      [&](int query, int vector) GUFO_INLINE {
        // Scalar loads would come from a cache that the wait does not
        // invalidate.
        asm volatile("" : "+v"(vector));
        return reinterpret_cast<const float4*>(queries +
                                               query * kHeadDim)[vector];
      },
      ready, scores, context);
  hip_bfloat16* const output = Constant(program.attended) + from;
#pragma unroll
  for (std::uint32_t q = 0; q < causal::kSharing; ++q)
    output[q * kHeadDim + thread] = hip_bfloat16(context[q]);
}

/// `kVectors` is the number of rows or more; the vectors past the rows have
/// room in every buffer.
template<std::uint32_t kOrderWaves, std::uint32_t kVectors, typename Ready>
__device__ __forceinline__ void RunItem(const Program& program,
                                        const Pass& pass, std::uint32_t at,
                                        std::uint32_t kind, std::uint32_t item,
                                        Ready&& ready, Local& local) {
  const Layer& layer = program.layers[at];
  const hip_bfloat16* normalized = Constant(program.normalized);
  switch (kind) {
    case kProject:
    case kOutput:
    case kActivate: {
      constexpr std::uint32_t kRows = RowsPerItem<kOrderWaves>(kHidden);
      constexpr std::uint32_t kPart = kKeyRows / kRows;
      // Two parts of query rows, one of key and one of value rows.
      const std::uint32_t part = item / kPart;
      const std::uint32_t before =
          kind != kProject || part < 2 ? 0 : part * kPart;
      const PackedMatrix* const matrices =
          kind == kProject  ? &layer.projections[part < 2 ? 0 : part - 1]
          : kind == kOutput ? &layer.output
                            : layer.wide;
      stages::Rows<kOrderWaves, Plan<kOrderWaves, kVectors>(kHidden), kVectors>(
          matrices, kind == kActivate, item - before,
          kind == kOutput ? Constant(program.attended) : normalized,
          kind == kOutput ? Constant(program.update)
                          : Constant(program.projected) + before * kRows,
          Constant(program.activated),
          kind == kProject  ? kQkvRows
          : kind == kOutput ? kHidden
                            : kWide,
          ready, local.rows);
      break;
    }
    case kRotate: {
      const std::uint32_t row = item / kKeyHeads;
      Rotate(program, Constant(pass.rows[row]), at, row, item % kKeyHeads,
             ready);
      break;
    }
    case kAttend: {
      const std::uint32_t row = item / kKeyHeads;
      Attend(program, Constant(pass.rows[row]), at, row, item % kKeyHeads,
             ready);
      break;
    }
    case kDown:
      stages::Rows<kOrderWaves, Plan<kOrderWaves, kVectors>(kWide), kVectors>(
          Constant(layer.down), item, Constant(program.activated),
          Constant(program.update), kHidden, ready, local.rows);
      break;
    default: {
      const std::size_t row = static_cast<std::size_t>(item) * kHidden;
      stages::AddAndNormalize<kHidden>(
          Constant(program.update) + row,
          Constant(kind == kAddOutput ? layer.post_norm : layer.next_norm),
          Constant(program.epsilon), Constant(pass.hidden) + row,
          Constant(program.normalized) + row, ready, local.norm);
      break;
    }
  }
}

template<std::uint32_t kOrderWaves, std::uint32_t kVectors>
__launch_bounds__(kThreads) __global__
    void DecodeProgramKernel(const Program* __restrict__ device_program,
                             const Pass pass) {
  __shared__ Local local;
  const Program& program = *device_program;
  State* state = Constant(program.state);
  const std::uint32_t rows = pass.count;
  std::uint32_t layer_items = 0;
#pragma unroll
  for (std::uint32_t kind = 0; kind < kLayerKinds; ++kind)
    layer_items += KindItems<kOrderWaves>(kind, rows);
  const std::uint32_t tickets = 1 + Constant(program.layer_count) * layer_items;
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
      for (std::size_t row = 0; row < rows; ++row) {
        __syncthreads();
        stages::NormalizeRow<kHidden>(
            Constant(program.input_norm), Constant(program.epsilon),
            pass.hidden + row * kHidden,
            Constant(program.normalized) + row * kHidden, local.norm);
      }
    } else {
      const std::uint32_t layer = (ticket - 1) / layer_items;
      std::uint32_t item = ticket - 1 - layer * layer_items;
      std::uint32_t kind = 0;
      std::uint32_t before = layer == 0 ? 1 : rows;
      while (kind + 1 < kLayerKinds) {
        const std::uint32_t items = KindItems<kOrderWaves>(kind, rows);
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
      RunItem<kOrderWaves, kVectors>(program, pass, layer, kind, item, ready,
                                     local);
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
    throw std::runtime_error(std::string("Qwen decode program: ") + operation +
                             ": " + hipGetErrorString(status));
}

}  // namespace

DecodeProgram::~DecodeProgram() {
  Free();
}

void DecodeProgram::Free() {
  if (allocation_ != nullptr)
    (void)hipFree(allocation_);
  allocation_ = nullptr;
  program_ = nullptr;
}

bool DecodeProgram::Create(const DecodeProgramSource& source,
                           hipStream_t stream,
                           gufo::hip::BufferSink* counting) {
  Free();
  const std::size_t layers = source.layers.size();
  if (layers == 0 || layers > kMaxLayers || source.positions == 0 ||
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
  const std::size_t program_at = reserve(sizeof(Program));
  const std::size_t state_at = reserve(sizeof(State));
  const std::size_t rotary_at =
      reserve(std::size_t{source.positions} * (kHeadDim / 2) * sizeof(float2));
  const std::size_t update_at = reserve(kMaxRows * kHidden * sizeof(float));
  const std::size_t normalized_at =
      reserve(kMaxRows * kHidden * sizeof(hip_bfloat16));
  const std::size_t projected_at = reserve(kMaxRows * kQkvRows * sizeof(float));
  const std::size_t queries_at = reserve(kMaxRows * kHidden * sizeof(float));
  const std::size_t attended_at =
      reserve(kMaxRows * kHidden * sizeof(hip_bfloat16));
  const std::size_t activated_at =
      reserve(kMaxRows * kWide * sizeof(hip_bfloat16));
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
  program.input_norm = source.layers.front().input_norm;
  float* rotary = nullptr;
  at(&rotary, rotary_at);
  program.rotary = reinterpret_cast<const float2*>(rotary);
  at(&program.state, state_at);
  at(&program.update, update_at);
  at(&program.normalized, normalized_at);
  at(&program.projected, projected_at);
  at(&program.queries, queries_at);
  at(&program.attended, attended_at);
  at(&program.activated, activated_at);
  program.layer_count = static_cast<std::uint32_t>(layers);
  program.epsilon = source.epsilon;

  std::byte* device_program = nullptr;
  at(&device_program, program_at);
  RequireHip(hipMemsetAsync(allocation_, 0, total, stream), "clear");
  LaunchBfloat16RotaryTable(rotary, source.positions, kHeadDim,
                            source.rope_theta, stream);
  RequireHip(hipMemcpyAsync(device_program, &program, sizeof(program),
                            hipMemcpyHostToDevice, stream),
             "upload");
  RequireHip(hipStreamSynchronize(stream), "prepare");
  RequireHip(hipGetLastError(), "prepare");
  program_ = device_program;
  state_ = program.state;
  normalized_ = program.normalized;
  positions_ = source.positions;
  order_ = source.order;
  return true;
}

bool DecodeProgram::Launch(float* hidden, std::span<const DecodeRow> rows,
                           hipStream_t stream) const {
  if (program_ == nullptr || rows.empty() || rows.size() > kMaxRows)
    return false;
  Pass pass{};
  std::uint32_t length = 0;
  for (std::size_t r = 0; r < rows.size(); ++r) {
    const DecodeRow& row = rows[r];
    if (row.position >= row.capacity || row.position >= positions_)
      return false;
    const bool follows = r != 0 && rows[r - 1].keys == row.keys;
    if (follows && row.position != rows[r - 1].position + 1)
      return false;
    pass.rows[r] = {
        .keys = row.keys,
        .values = row.values,
        .capacity = row.capacity,
        .position = row.position,
        .settled = follows ? pass.rows[r - 1].settled : row.position,
        .reserved = 0,
    };
    length = std::max(length, row.position + 1);
  }
  const std::size_t shared =
      static_cast<std::size_t>(causal::Pitch<1>(static_cast<int>(length))) *
      causal::kSharing * sizeof(std::uint16_t);
  if (shared > kMaxSharedBytes)
    return false;
  pass.hidden = hidden;
  pass.count = static_cast<std::uint32_t>(rows.size());
  RequireHip(hipMemsetAsync(state_, 0, sizeof(State), stream), "clear state");
  const auto launch = [&]<std::uint32_t kVectors>() {
    const auto* program = static_cast<const Program*>(program_);
    if (order_ == PackedOrder::kEightWaves)
      DecodeProgramKernel<8, kVectors>
          <<<kWorkgroups, kThreads, shared, stream>>>(program, pass);
    else
      DecodeProgramKernel<1, kVectors>
          <<<kWorkgroups, kThreads, shared, stream>>>(program, pass);
  };
  switch (rows.size()) {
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
    case 5:
    case 6:
      launch.template operator()<6>();
      break;
    default:
      launch.template operator()<8>();
      break;
  }
  return true;
}

}  // namespace gufo::qwen::eager
