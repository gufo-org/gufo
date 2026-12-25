#if defined(ENGINE_ENABLE_HIP)
#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>
#include <exception>
#include <gufo/ext/experimental/hip_utils.hpp>
#include <gufo/ext/experimental/snapshot_transfer.hpp>
#include <gufo/ext/experimental/state_memory.hpp>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "src/families/qwen/hip_common/attention_policy.hpp"
#include "src/families/qwen/kernels/ops/gemm.hpp"
#include "src/models/qwen/hip/executor.hpp"

namespace gufo::hip {
namespace {

constexpr std::array<std::uint8_t, 8> kCompactSnapshotMagic = {
    'G', 'Q', 'K', 'V', 'S', 'N', 'P', '1'};
constexpr std::uint32_t kCompactSnapshotVersion = 1;
constexpr std::size_t kCompactSnapshotHeaderBytes = 80;

std::size_t CheckedMultiply(std::size_t left, std::size_t right) {
  if (left != 0 && right > std::numeric_limits<std::size_t>::max() / left) {
    throw std::overflow_error("Qwen GPU allocation size overflows");
  }
  return left * right;
}

std::size_t CheckedSum(std::size_t left, std::size_t right) {
  if (right > std::numeric_limits<std::size_t>::max() - left) {
    throw std::overflow_error("Qwen GPU allocation total overflows");
  }
  return left + right;
}

void CheckedAdd(std::size_t value, std::size_t* total) {
  *total = CheckedSum(*total, value);
}

void AddAllocation(std::size_t elements, std::size_t element_bytes,
                   std::size_t* total) {
  CheckedAdd(CheckedMultiply(elements, element_bytes), total);
}

void ThrowOnHipError(hipError_t error, std::string_view operation) {
  if (error != hipSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
  }
}

// Keep borrowed snapshot storage alive until any submitted pieces finish.
struct DrainOnRestoreError {
  hipStream_t stream;
  int exceptions{std::uncaught_exceptions()};
  ~DrainOnRestoreError() {
    if (std::uncaught_exceptions() > exceptions)
      (void)hipStreamSynchronize(stream);
  }
};

template<typename T>
  requires(std::is_unsigned_v<T>)
void PutLittleEndian(std::span<std::uint8_t> destination, std::size_t offset,
                     T value) {
  if (offset > destination.size() || sizeof(T) > destination.size() - offset) {
    throw std::length_error("Qwen compact snapshot header is truncated");
  }
  for (std::size_t byte = 0; byte < sizeof(T); ++byte) {
    destination[offset + byte] =
        static_cast<std::uint8_t>(value >> (byte * 8U));
  }
}

template<typename T>
  requires(std::is_unsigned_v<T>)
T GetLittleEndian(std::span<const std::uint8_t> source, std::size_t offset) {
  if (offset > source.size() || sizeof(T) > source.size() - offset) {
    throw std::invalid_argument("Qwen compact snapshot header is truncated");
  }
  T value = 0;
  for (std::size_t byte = 0; byte < sizeof(T); ++byte) {
    value |= static_cast<T>(source[offset + byte]) << (byte * 8U);
  }
  return value;
}

std::size_t SizeFromU64(std::uint64_t value) {
  if (value > std::numeric_limits<std::size_t>::max()) {
    throw std::overflow_error("Qwen compact snapshot size overflows");
  }
  return static_cast<std::size_t>(value);
}

struct CompactSnapshotLayout {
  std::uint32_t attention_layers{0};
  std::uint32_t kv_width{0};
  std::uint32_t max_context{0};
  std::uint32_t valid_context{0};
  QwenKvCacheStorage kv_storage{QwenKvCacheStorage::kFp32};
  QwenRecurrentStateStorage recurrent_state_storage{
      QwenRecurrentStateStorage::kFp32};
  std::size_t live_kv_elements_per_plane{0};
  std::size_t live_kv_bytes_per_plane{0};
  std::size_t conv_elements{0};
  std::size_t conv_bytes{0};
  std::size_t deltanet_elements{0};
  std::size_t deltanet_bytes{0};
  std::size_t k_offset{kCompactSnapshotHeaderBytes};
  std::size_t v_offset{0};
  std::size_t conv_offset{0};
  std::size_t deltanet_offset{0};
  std::size_t total_bytes{0};
  std::size_t rope_offset{0};
  models::qwen::vision::RopeLayout rope;
};

CompactSnapshotLayout MakeCompactSnapshotLayout(
    std::uint32_t attention_layers, std::uint32_t kv_width,
    std::uint32_t max_context, std::uint32_t valid_context,
    QwenKvCacheStorage kv_storage,
    QwenRecurrentStateStorage recurrent_state_storage,
    std::size_t conv_elements, std::size_t deltanet_elements,
    std::size_t image_count = 0) {
  CompactSnapshotLayout layout{
      .attention_layers = attention_layers,
      .kv_width = kv_width,
      .max_context = max_context,
      .valid_context = valid_context,
      .kv_storage = kv_storage,
      .recurrent_state_storage = recurrent_state_storage,
      .conv_elements = conv_elements,
      .deltanet_elements = deltanet_elements,
  };
  const std::size_t kv_element_bytes = kv_storage == QwenKvCacheStorage::kFp16
                                           ? sizeof(std::uint16_t)
                                           : sizeof(float);
  layout.live_kv_elements_per_plane = CheckedMultiply(
      CheckedMultiply(attention_layers, valid_context), kv_width);
  layout.live_kv_bytes_per_plane =
      CheckedMultiply(layout.live_kv_elements_per_plane, kv_element_bytes);
  layout.conv_bytes = CheckedMultiply(conv_elements, sizeof(float));
  layout.deltanet_bytes =
      CheckedMultiply(deltanet_elements,
                      QwenRecurrentStateElementBytes(recurrent_state_storage));
  layout.v_offset = CheckedSum(layout.k_offset, layout.live_kv_bytes_per_plane);
  layout.conv_offset =
      CheckedSum(layout.v_offset, layout.live_kv_bytes_per_plane);
  layout.deltanet_offset = CheckedSum(layout.conv_offset, layout.conv_bytes);
  layout.total_bytes =
      CheckedSum(layout.deltanet_offset, layout.deltanet_bytes);
  layout.rope_offset = layout.total_bytes;
  layout.total_bytes =
      CheckedSum(layout.total_bytes, CheckedMultiply(image_count, 12));
  return layout;
}

CompactSnapshotLayout ParseCompactSnapshotLayout(
    std::span<const std::uint8_t> payload) {
  if (payload.size() < kCompactSnapshotHeaderBytes ||
      !std::equal(kCompactSnapshotMagic.begin(), kCompactSnapshotMagic.end(),
                  payload.begin())) {
    throw std::invalid_argument("Qwen compact snapshot header is invalid");
  }
  const auto version = GetLittleEndian<std::uint32_t>(payload, 8);
  const auto image_count = GetLittleEndian<std::uint32_t>(payload, 72);
  if ((version != kCompactSnapshotVersion && version != 2) ||
      image_count > GetLittleEndian<std::uint32_t>(payload, 28) ||
      (version == 1 && image_count != 0) ||
      GetLittleEndian<std::uint32_t>(payload, 12) !=
          kCompactSnapshotHeaderBytes ||
      GetLittleEndian<std::uint32_t>(payload, 76) != 0) {
    throw std::invalid_argument("Qwen compact snapshot version is invalid");
  }

  const std::uint32_t kv_storage_value =
      GetLittleEndian<std::uint32_t>(payload, 32);
  const std::uint32_t recurrent_storage_value =
      GetLittleEndian<std::uint32_t>(payload, 36);
  if (kv_storage_value >
          static_cast<std::uint32_t>(QwenKvCacheStorage::kFp16) ||
      recurrent_storage_value >
          static_cast<std::uint32_t>(QwenRecurrentStateStorage::kBf16)) {
    throw std::invalid_argument("Qwen compact snapshot precision is invalid");
  }

  auto layout = MakeCompactSnapshotLayout(
      GetLittleEndian<std::uint32_t>(payload, 16),
      GetLittleEndian<std::uint32_t>(payload, 20),
      GetLittleEndian<std::uint32_t>(payload, 24),
      GetLittleEndian<std::uint32_t>(payload, 28),
      static_cast<QwenKvCacheStorage>(kv_storage_value),
      static_cast<QwenRecurrentStateStorage>(recurrent_storage_value),
      SizeFromU64(GetLittleEndian<std::uint64_t>(payload, 48)),
      SizeFromU64(GetLittleEndian<std::uint64_t>(payload, 56)), image_count);
  if (layout.live_kv_elements_per_plane !=
          SizeFromU64(GetLittleEndian<std::uint64_t>(payload, 40)) ||
      layout.total_bytes !=
          SizeFromU64(GetLittleEndian<std::uint64_t>(payload, 64)) ||
      layout.total_bytes != payload.size()) {
    throw std::invalid_argument("Qwen compact snapshot size is invalid");
  }
  for (std::size_t i = 0; i < image_count; ++i) {
    const auto offset = layout.rope_offset + i * 12;
    layout.rope.images.push_back(
        {GetLittleEndian<std::uint32_t>(payload, offset),
         GetLittleEndian<std::uint32_t>(payload, offset + 4),
         GetLittleEndian<std::uint32_t>(payload, offset + 8)});
  }
  layout.rope.Validate(layout.max_context);
  return layout;
}

}  // namespace

models::qwen::vision::RopeLayout QwenGpuSnapshot::ReadRopeLayout(
    std::span<const std::uint8_t> payload) {
  return ParseCompactSnapshotLayout(payload).rope;
}

QwenGpuSnapshot::~QwenGpuSnapshot() {
  if (d_kv_f32_ != nullptr) {
    (void)hipFree(d_kv_f32_);
  }
  if (d_kv_f16_ != nullptr) {
    (void)hipFree(d_kv_f16_);
  }
  if (d_ssm_conv_ != nullptr) {
    (void)hipFree(d_ssm_conv_);
  }
  if (d_ssm_deltanet_ != nullptr) {
    (void)hipFree(d_ssm_deltanet_);
  }
}

std::size_t QwenGpuSnapshot::CompactPayloadBytes() const {
  const std::size_t recurrent_layers = num_layers_ - attention_layers_;
  return MakeCompactSnapshotLayout(
             attention_layers_, kv_width_, max_context_, valid_context_,
             kv_storage_, recurrent_state_storage_,
             CheckedMultiply(recurrent_layers, conv_elements_per_layer_),
             CheckedMultiply(recurrent_layers, deltanet_elements_per_layer_),
             vision_layout_.images.size())
      .total_bytes;
}

std::size_t QwenGpuSnapshot::SerializeCompact(
    std::span<std::uint8_t> destination) const {
  if (full_attention_interval_ == 0 || attention_layers_ > num_layers_ ||
      conv_elements_ != CheckedMultiply(num_layers_ - attention_layers_,
                                        conv_elements_per_layer_) ||
      deltanet_elements_ != CheckedMultiply(num_layers_ - attention_layers_,
                                            deltanet_elements_per_layer_)) {
    throw std::logic_error("Qwen compact snapshot metadata is invalid");
  }
  const std::size_t recurrent_layers = num_layers_ - attention_layers_;
  const auto layout = MakeCompactSnapshotLayout(
      attention_layers_, kv_width_, max_context_, valid_context_, kv_storage_,
      recurrent_state_storage_,
      CheckedMultiply(recurrent_layers, conv_elements_per_layer_),
      CheckedMultiply(recurrent_layers, deltanet_elements_per_layer_),
      vision_layout_.images.size());
  if (destination.size() != layout.total_bytes) {
    throw std::invalid_argument(
        "Qwen compact snapshot destination size is invalid");
  }
  // Only the header has reserved bytes. Every payload byte is overwritten
  // below; clearing it first needlessly competes with inference for bandwidth.
  std::fill_n(destination.begin(), kCompactSnapshotHeaderBytes,
              std::uint8_t{0});
  std::copy(kCompactSnapshotMagic.begin(), kCompactSnapshotMagic.end(),
            destination.begin());
  PutLittleEndian<std::uint32_t>(destination, 8,
                                 vision_layout_.images.empty() ? 1U : 2U);
  PutLittleEndian<std::uint32_t>(destination, 72, vision_layout_.images.size());
  PutLittleEndian<std::uint32_t>(
      destination, 12, static_cast<std::uint32_t>(kCompactSnapshotHeaderBytes));
  PutLittleEndian<std::uint32_t>(destination, 16, attention_layers_);
  PutLittleEndian<std::uint32_t>(destination, 20, kv_width_);
  PutLittleEndian<std::uint32_t>(destination, 24, max_context_);
  PutLittleEndian<std::uint32_t>(destination, 28, valid_context_);
  PutLittleEndian<std::uint32_t>(destination, 32,
                                 static_cast<std::uint32_t>(kv_storage_));
  PutLittleEndian<std::uint32_t>(
      destination, 36, static_cast<std::uint32_t>(recurrent_state_storage_));
  PutLittleEndian<std::uint64_t>(
      destination, 40,
      static_cast<std::uint64_t>(layout.live_kv_elements_per_plane));
  PutLittleEndian<std::uint64_t>(
      destination, 48, static_cast<std::uint64_t>(layout.conv_elements));
  PutLittleEndian<std::uint64_t>(
      destination, 56, static_cast<std::uint64_t>(layout.deltanet_elements));
  PutLittleEndian<std::uint64_t>(
      destination, 64, static_cast<std::uint64_t>(layout.total_bytes));

  SnapshotTransfer transfer;
  if (layout.live_kv_bytes_per_plane != 0) {
    const std::size_t kv_element_bytes =
        kv_storage_ == QwenKvCacheStorage::kFp16 ? sizeof(std::uint16_t)
                                                 : sizeof(float);
    const std::size_t source_pitch = CheckedMultiply(
        CheckedMultiply(valid_context_, kv_width_), kv_element_bytes);
    const void* source =
        kv_storage_ == QwenKvCacheStorage::kFp16 ? d_kv_f16_ : d_kv_f32_;
    if (source == nullptr) {
      throw std::logic_error("Qwen compact snapshot has no KV storage");
    }
    transfer.Copy2D(destination.data() + layout.k_offset,
                    layout.live_kv_bytes_per_plane / attention_layers_, source,
                    source_pitch,
                    layout.live_kv_bytes_per_plane / attention_layers_,
                    attention_layers_);
    const auto* source_bytes = static_cast<const std::uint8_t*>(source);
    const std::size_t full_plane_bytes =
        CheckedMultiply(kv_elements_per_plane_, kv_element_bytes);
    transfer.Copy2D(destination.data() + layout.v_offset,
                    layout.live_kv_bytes_per_plane / attention_layers_,
                    source_bytes + full_plane_bytes, source_pitch,
                    layout.live_kv_bytes_per_plane / attention_layers_,
                    attention_layers_);
  }
  if (layout.conv_bytes != 0) {
    transfer.Copy(destination.data() + layout.conv_offset, d_ssm_conv_,
                  layout.conv_bytes);
  }
  if (layout.deltanet_bytes != 0) {
    transfer.Copy(destination.data() + layout.deltanet_offset, d_ssm_deltanet_,
                  layout.deltanet_bytes);
  }
  vision_layout_.Validate(max_context_);
  for (std::size_t i = 0; i < vision_layout_.images.size(); ++i) {
    const auto& grid = vision_layout_.images[i];
    const auto offset = layout.rope_offset + i * 12;
    PutLittleEndian<std::uint32_t>(destination, offset, grid.offset);
    PutLittleEndian<std::uint32_t>(destination, offset + 4, grid.height);
    PutLittleEndian<std::uint32_t>(destination, offset + 8, grid.width);
  }
  return destination.size();
}

QwenGpuMemoryUsage QwenGpuArena::EstimateMemoryUsage(
    const core::ModelConfig& config, std::uint32_t max_context,
    QwenExecutionPolicy policy) {
  const std::size_t context = std::max(max_context, 1U);
  const std::size_t batch = std::min<std::size_t>(context, kMaxPromptBatch);
  const std::size_t hidden = config.hidden_size;
  const std::size_t intermediate = config.intermediate_size;
  const std::size_t attention = config.AttentionSize();
  const std::size_t kv =
      CheckedMultiply(config.num_key_value_heads, config.head_dim);
  const std::size_t q_projection = CheckedMultiply(2, attention);
  const std::size_t ssm_qkv = config.SsmQkvSize();
  const std::size_t recurrent =
      std::max<std::size_t>(attention, config.ssm_inner_size);
  const std::size_t projection = std::max(q_projection, ssm_qkv);
  const std::size_t time_step = config.ssm_time_step_rank;

  QwenGpuMemoryUsage usage;
  auto& scratch = usage.temporary_scratch_bytes;
  AddAllocation(CheckedMultiply(batch, hidden), sizeof(float), &scratch);
  AddAllocation(CheckedMultiply(batch, hidden), sizeof(float), &scratch);
  AddAllocation(CheckedMultiply(batch, attention), sizeof(float), &scratch);
  AddAllocation(CheckedMultiply(batch, kv), sizeof(float), &scratch);
  AddAllocation(CheckedMultiply(batch, kv), sizeof(float), &scratch);
  AddAllocation(CheckedMultiply(batch, hidden), sizeof(float), &scratch);
  AddAllocation(CheckedMultiply(batch, intermediate), sizeof(float), &scratch);
  AddAllocation(CheckedMultiply(batch, intermediate), sizeof(float), &scratch);
  AddAllocation(CheckedMultiply(batch, intermediate), sizeof(float), &scratch);
  AddAllocation(CheckedMultiply(batch, hidden), sizeof(float), &scratch);
  AddAllocation(CheckedMultiply(batch, projection), sizeof(float), &scratch);
  AddAllocation(CheckedMultiply(batch, ssm_qkv), sizeof(float), &scratch);
  AddAllocation(CheckedMultiply(batch, recurrent), sizeof(float), &scratch);
  AddAllocation(CheckedMultiply(batch, recurrent), sizeof(float), &scratch);
  AddAllocation(CheckedMultiply(batch, time_step), sizeof(float), &scratch);
  AddAllocation(CheckedMultiply(batch, time_step), sizeof(float), &scratch);
  AddAllocation(
      CheckedMultiply(CheckedMultiply(batch, config.ssm_group_count), 3),
      sizeof(float), &scratch);
  AddAllocation(CheckedMultiply(CheckedMultiply(batch, time_step), 2),
                sizeof(float), &scratch);
  AddAllocation(config.vocab_size, sizeof(float), &scratch);
  AddAllocation(std::max<std::size_t>(batch, 2), sizeof(std::uint32_t),
                &scratch);
  AddAllocation(CheckedMultiply(kMaxTargetLayerTaps, hidden), sizeof(float),
                &scratch);

  const std::size_t maximum_scratch_width = std::max<std::size_t>(
      {intermediate, hidden, projection,
       CheckedSum(ssm_qkv, CheckedSum(config.ssm_inner_size,
                                      CheckedMultiply(2, time_step)))});
  const std::size_t scratch_elements =
      CheckedMultiply(batch, maximum_scratch_width);
  AddAllocation(scratch_elements, sizeof(hip_bfloat16), &scratch);

  const std::size_t q8_rows = CheckedMultiply((batch + 15) / 16, 16);
  const std::size_t q8_row_elements = scratch_elements / batch;
  const std::size_t q8_elements = CheckedMultiply(q8_rows, q8_row_elements);
  const std::size_t q8_blocks = (q8_elements + 31) / 32;
  CheckedAdd(CheckedMultiply(CheckedMultiply(q8_blocks, sizeof(float)), 10),
             &scratch);
  CheckedAdd(4096, &scratch);

  AddAllocation(detail::DecodeAttentionScratchElements(
                    config.num_attention_heads, config.head_dim),
                sizeof(float), &scratch);

  const std::size_t maximum_weight_width =
      std::max<std::size_t>({q_projection, kv, attention, intermediate, ssm_qkv,
                             config.ssm_inner_size, time_step});
  const std::size_t maximum_weight =
      CheckedMultiply(hidden, maximum_weight_width);
  AddAllocation(maximum_weight, sizeof(hip_bfloat16), &scratch);

  auto& state = usage.request_state_bytes;
  const auto declaration = DeclareState(config, max_context, policy);
  const auto count = gufo::mem::DemandMapped() ? gufo::mem::StateBytes::kPages
                                               : gufo::mem::StateBytes::kSize;
  CheckedAdd(declaration.ContextBytes(count), &state);
  CheckedAdd(declaration.Bytes(LoraScratchId(config), count), &scratch);

  CheckedAdd(RecurrentStateBytes(config, policy), &state);
  return usage;
}

gufo::mem::StateDeclaration QwenGpuArena::DeclareState(
    const core::ModelConfig& config, std::uint32_t max_context,
    QwenExecutionPolicy policy) {
  const bool fp16 = policy.UsesFp16AttentionKv();
  // Charges the region's pages to the shared state budget (#715);
  // EnsureKvRows backs a tile past the frontier, which its margin covers.
  gufo::mem::StateDeclaration state(kKvTileRows);
  const std::size_t planes =
      CheckedMultiply(2, config.FullAttentionLayerCount());
  if (planes == 0) {
    (void)state.Fixed(kLoraScratchBytes);
    return state;
  }
  (void)state.Context(
      {.row_bytes =
           fp16 ? CheckedMultiply(CheckedMultiply(config.num_key_value_heads,
                                                  config.head_dim),
                                  sizeof(std::uint16_t))
                : CheckedMultiply(config.head_dim, sizeof(float)),
       .rows = std::max(max_context, 1U),
       .segments = fp16 ? planes
                        : CheckedMultiply(planes, config.num_key_value_heads)});
  // The whole span must be addressable: overflow throws here, not later.
  const auto& shape = state.buffer(0).shape;
  (void)CheckedMultiply(CheckedMultiply(shape.segments, shape.rows),
                        shape.row_bytes);
  (void)state.Fixed(kLoraScratchBytes);
  return state;
}

std::size_t QwenGpuArena::KvBytes(const core::ModelConfig& config,
                                  std::uint32_t max_context,
                                  QwenExecutionPolicy policy) {
  const auto count = gufo::mem::DemandMapped() ? gufo::mem::StateBytes::kPages
                                               : gufo::mem::StateBytes::kSize;
  return DeclareState(config, max_context, policy).ContextBytes(count);
}

std::size_t QwenGpuArena::RecurrentStateBytes(const core::ModelConfig& config,
                                              QwenExecutionPolicy policy) {
  std::size_t state = 0;
  const std::size_t total_conv = CheckedMultiply(
      CheckedMultiply(config.SsmLayerCount(), config.SsmQkvSize()),
      config.ssm_conv_kernel);
  AddAllocation(total_conv, sizeof(float), &state);
  const std::size_t total_deltanet = CheckedMultiply(
      CheckedMultiply(
          CheckedMultiply(config.SsmLayerCount(), config.ssm_time_step_rank),
          config.ssm_state_size),
      config.SsmValueSize());
  AddAllocation(total_deltanet,
                QwenRecurrentStateElementBytes(policy.recurrent_state_storage),
                &state);
  return state;
}

QwenGpuArena::SpareState QwenGpuArena::SpareRecurrentState() const {
  if (d_ffn_act == nullptr ||
      RecurrentStateBytes(config_, policy_) >
          CheckedMultiply(
              CheckedMultiply(max_batch_, config_.intermediate_size),
              sizeof(float)))
    return {};
  return {.conv = d_ffn_act,
          .recurrent = d_ffn_act + config_.SsmLayerCount() *
                                       config_.SsmQkvSize() *
                                       config_.ssm_conv_kernel};
}

void QwenGpuArena::TakeSpareRecurrentState(const QwenRecurrentStateIo& io) {
  const auto spare = SpareRecurrentState();
  const std::size_t conv_bytes = config_.SsmLayerCount() *
                                 config_.SsmQkvSize() *
                                 config_.ssm_conv_kernel * sizeof(float);
  HIP_CHECK(hipMemcpyAsync(io.conv_out, spare.conv, conv_bytes,
                           hipMemcpyDeviceToDevice, stream));
  HIP_CHECK(hipMemcpyAsync(io.recurrent_out, spare.recurrent,
                           RecurrentStateBytes(config_, policy_) - conv_bytes,
                           hipMemcpyDeviceToDevice, stream));
}

QwenGpuMemoryUsage QwenGpuArena::GetMemoryUsage() const {
  auto usage = EstimateMemoryUsage(config_, max_context_, policy_);
  if (d_ssm_conv_buffers_[1] && d_ssm_deltanet_buffers_[1])
    CheckedAdd(RecurrentStateBytes(config_, policy_),
               &usage.request_state_bytes);
  // Rollback scratch, not snapshot state: only the slots a wide verification
  // added to the ring (the runner claims them).
  if (d_ssm_replay_qkv_ != nullptr && replay_capacity_ > kSsmReplayCapacity)
    CheckedAdd(SsmReplayLogBytes(config_, replay_capacity_) -
                   SsmReplayLogBytes(config_, kSsmReplayCapacity),
               &usage.temporary_scratch_bytes);
  return usage;
}

std::size_t QwenGpuArena::SnapshotPayloadBytes(
    std::uint32_t valid_context) const {
  if (valid_context > max_context_)
    throw std::length_error("Qwen snapshot exceeds the context length");
  const auto unused = CheckedMultiply(
      CheckedMultiply(
          CheckedMultiply(config_.FullAttentionLayerCount(),
                          max_context_ - valid_context),
          CheckedMultiply(config_.num_key_value_heads, config_.head_dim)),
      policy_.UsesFp16AttentionKv() ? 2 * sizeof(std::uint16_t)
                                    : 2 * sizeof(float));
  // Snapshots copy exact rows; the state claim rounds KV up to whole pages
  // where state is demand-mapped (KvBytes), which a snapshot never holds.
  const auto exact_kv = DeclareState(config_, max_context_, policy_)
                            .ContextBytes(gufo::mem::StateBytes::kSize);
  const auto kv_padding = KvBytes(config_, max_context_, policy_) - exact_kv;
  return GetMemoryUsage().request_state_bytes - kv_padding - unused;
}

void CopyKvRows(void* destination, std::size_t dst_pitch, const void* source,
                std::size_t src_pitch, std::size_t width, std::size_t rows,
                hipMemcpyKind kind, hipStream_t stream) {
  auto* dst = static_cast<std::byte*>(destination);
  auto* src = static_cast<const std::byte*>(source);
  auto page_left = [](const void* p) {
    return mem::kPageBytes -
           reinterpret_cast<std::uintptr_t>(p) % mem::kPageBytes;
  };
  for (std::size_t row = 0; row < rows;) {
    auto* out = dst + row * dst_pitch;
    auto* in = src + row * src_pitch;
    const auto src_left = page_left(in);
    const auto dst_left = page_left(out);
    if (width > std::min(src_left, dst_left)) {
      for (std::size_t offset = 0; offset < width;) {
        const auto part = std::min(
            {width - offset, page_left(in + offset), page_left(out + offset)});
        HIP_CHECK(
            hipMemcpyAsync(out + offset, in + offset, part, kind, stream));
        offset += part;
      }
      ++row;
    } else {
      // The last row must fit at its pitched offset on both sides.
      const auto count =
          std::min({rows - row, 1 + (src_left - width) / src_pitch,
                    1 + (dst_left - width) / dst_pitch});
      HIP_CHECK(hipMemcpy2DAsync(out, dst_pitch, in, src_pitch, width, count,
                                 kind, stream));
      row += count;
    }
  }
}

std::unique_ptr<QwenGpuSnapshot> QwenGpuArena::SaveSnapshot(
    std::uint32_t valid_context) {
  if (valid_context > max_context_) {
    throw std::length_error("Qwen snapshot exceeds the context length");
  }

  auto snapshot = std::unique_ptr<QwenGpuSnapshot>(new QwenGpuSnapshot());
  snapshot->num_layers_ = config_.num_layers;
  snapshot->attention_layers_ = config_.FullAttentionLayerCount();
  snapshot->full_attention_interval_ = config_.full_attention_interval;
  snapshot->kv_width_ = config_.num_key_value_heads * config_.head_dim;
  snapshot->max_context_ = max_context_;
  snapshot->valid_context_ = valid_context;
  snapshot->kv_storage_ = policy_.kv_cache_storage;
  snapshot->recurrent_state_storage_ = policy_.recurrent_state_storage;
  snapshot->kv_elements_per_plane_ = CheckedMultiply(
      CheckedMultiply(snapshot->attention_layers_, valid_context),
      snapshot->kv_width_);
  snapshot->conv_elements_per_layer_ =
      CheckedMultiply(config_.SsmQkvSize(), config_.ssm_conv_kernel);
  snapshot->conv_elements_ =
      CheckedMultiply(config_.num_layers - snapshot->attention_layers_,
                      snapshot->conv_elements_per_layer_);
  snapshot->deltanet_elements_per_layer_ = CheckedMultiply(
      CheckedMultiply(config_.ssm_time_step_rank, config_.ssm_state_size),
      config_.SsmValueSize());
  snapshot->deltanet_elements_ =
      CheckedMultiply(config_.num_layers - snapshot->attention_layers_,
                      snapshot->deltanet_elements_per_layer_);

  const std::size_t kv_f32_bytes = CheckedMultiply(
      CheckedMultiply(snapshot->kv_elements_per_plane_, 2), sizeof(float));
  const std::size_t kv_f16_bytes =
      CheckedMultiply(CheckedMultiply(snapshot->kv_elements_per_plane_, 2),
                      sizeof(std::uint16_t));
  const std::size_t conv_bytes =
      CheckedMultiply(snapshot->conv_elements_, sizeof(float));
  const std::size_t deltanet_bytes = CheckedMultiply(
      snapshot->deltanet_elements_,
      QwenRecurrentStateElementBytes(snapshot->recurrent_state_storage_));
  CheckedAdd(policy_.UsesFp16AttentionKv() ? kv_f16_bytes : kv_f32_bytes,
             &snapshot->payload_bytes_);
  CheckedAdd(conv_bytes, &snapshot->payload_bytes_);
  CheckedAdd(deltanet_bytes, &snapshot->payload_bytes_);

  if (kv_f32_bytes != 0) {
    if (policy_.UsesFp16AttentionKv()) {
      ThrowOnHipError(hipMalloc(&snapshot->d_kv_f16_, kv_f16_bytes),
                      "failed to allocate Qwen FP16 snapshot KV");
    } else {
      ThrowOnHipError(hipMalloc(&snapshot->d_kv_f32_, kv_f32_bytes),
                      "failed to allocate Qwen FP32 snapshot KV");
    }
  }
  ThrowOnHipError(hipMalloc(&snapshot->d_ssm_conv_, conv_bytes),
                  "failed to allocate Qwen convolution snapshot");
  ThrowOnHipError(hipMalloc(&snapshot->d_ssm_deltanet_, deltanet_bytes),
                  "failed to allocate Qwen DeltaNet snapshot");

  // The transfer runs on its own stream. Drain state updates queued on the
  // arena stream (rollback, replay) before reading them from the live buffer.
  assert(d_ssm_conv_state == d_ssm_conv_buffers_[live_recurrent_] &&
         d_ssm_deltanet_state == d_ssm_deltanet_buffers_[live_recurrent_]);
  ThrowOnHipError(hipStreamSynchronize(stream),
                  "failed to synchronize Qwen snapshot capture");
  // CopyKvRows needs the stream. Create it here because exposing
  // SnapshotTransfer's internal stream would change the extension API.
  hipStream_t capture_stream;
  HIP_CHECK(hipStreamCreateWithFlags(&capture_stream, hipStreamNonBlocking));
  SnapshotTransfer transfer(
      capture_stream, +[](hipStream_t finished) {
        LogCleanupError(hipStreamDestroy(finished));
      });
  if (kv_f32_bytes != 0) {
    const auto element_bytes =
        policy_.UsesFp16AttentionKv() ? sizeof(std::uint16_t) : sizeof(float);
    // Canonical FP16 KV is token-major; the FP32 reference plane is head-major.
    const auto width =
        policy_.UsesFp16AttentionKv() ? snapshot->kv_width_ : config_.head_dim;
    const auto rows =
        snapshot->attention_layers_ *
        (policy_.UsesFp16AttentionKv() ? 1U : config_.num_key_value_heads);
    const auto source_pitch =
        CheckedMultiply(CheckedMultiply(max_context_, width), element_bytes);
    const auto target_pitch =
        CheckedMultiply(CheckedMultiply(valid_context, width), element_bytes);
    const auto source_plane = CheckedMultiply(source_pitch, rows);
    const auto target_plane = CheckedMultiply(target_pitch, rows);
    const auto* source = static_cast<const std::uint8_t*>(
        policy_.UsesFp16AttentionKv() ? d_attention_kv_f16
                                      : static_cast<void*>(d_kv_cache));
    auto* destination = static_cast<std::uint8_t*>(policy_.UsesFp16AttentionKv()
                                                       ? snapshot->d_kv_f16_
                                                       : snapshot->d_kv_f32_);
    for (std::size_t plane = 0; plane < 2; ++plane) {
      CopyKvRows(destination + plane * target_plane, target_pitch,
                 source + plane * source_plane, source_pitch, target_pitch,
                 rows, hipMemcpyDeviceToDevice, capture_stream);
      transfer.Finish();
    }
  }
  transfer.Copy(snapshot->d_ssm_conv_, d_ssm_conv_state, conv_bytes,
                hipMemcpyDeviceToDevice);
  transfer.Copy(snapshot->d_ssm_deltanet_, d_ssm_deltanet_state, deltanet_bytes,
                hipMemcpyDeviceToDevice);
  return snapshot;
}

void QwenGpuArena::RestoreSnapshot(const QwenGpuSnapshot& snapshot) {
  const std::uint32_t attention_layers = config_.FullAttentionLayerCount();
  const std::uint32_t kv_width = config_.num_key_value_heads * config_.head_dim;
  const std::size_t conv_elements =
      CheckedMultiply(CheckedMultiply(config_.num_layers - attention_layers,
                                      config_.SsmQkvSize()),
                      config_.ssm_conv_kernel);
  const std::size_t deltanet_elements = CheckedMultiply(
      CheckedMultiply(CheckedMultiply(config_.num_layers - attention_layers,
                                      config_.ssm_time_step_rank),
                      config_.ssm_state_size),
      config_.SsmValueSize());
  if (snapshot.valid_context_ > max_context_ ||
      snapshot.attention_layers_ != attention_layers ||
      snapshot.kv_width_ != kv_width || snapshot.max_context_ != max_context_ ||
      snapshot.kv_storage_ != policy_.kv_cache_storage ||
      snapshot.recurrent_state_storage_ != policy_.recurrent_state_storage ||
      snapshot.conv_elements_ != conv_elements ||
      snapshot.deltanet_elements_ != deltanet_elements) {
    throw std::invalid_argument("Qwen snapshot is incompatible with the arena");
  }

  const DrainOnRestoreError drain{stream};
  Reset();
  EnsureKvRows(snapshot.valid_context_);
  const std::size_t kv_f32_bytes = CheckedMultiply(
      CheckedMultiply(snapshot.kv_elements_per_plane_, 2), sizeof(float));
  if (kv_f32_bytes != 0) {
    const auto element_bytes =
        policy_.UsesFp16AttentionKv() ? sizeof(std::uint16_t) : sizeof(float);
    const auto width =
        policy_.UsesFp16AttentionKv() ? kv_width : config_.head_dim;
    const auto rows =
        attention_layers *
        (policy_.UsesFp16AttentionKv() ? 1U : config_.num_key_value_heads);
    const auto source_pitch = CheckedMultiply(
        CheckedMultiply(snapshot.valid_context_, width), element_bytes);
    const auto target_pitch =
        CheckedMultiply(CheckedMultiply(max_context_, width), element_bytes);
    const auto source_plane = CheckedMultiply(source_pitch, rows);
    const auto target_plane = CheckedMultiply(target_pitch, rows);
    const auto* source = static_cast<const std::uint8_t*>(
        policy_.UsesFp16AttentionKv() ? snapshot.d_kv_f16_
                                      : snapshot.d_kv_f32_);
    auto* destination = static_cast<std::uint8_t*>(
        policy_.UsesFp16AttentionKv() ? d_attention_kv_f16
                                      : static_cast<void*>(d_kv_cache));
    for (std::size_t plane = 0; plane < 2; ++plane)
      CopyKvRows(destination + plane * target_plane, target_pitch,
                 source + plane * source_plane, source_pitch, source_pitch,
                 rows, hipMemcpyDeviceToDevice, stream);
  }
  ThrowOnHipError(hipMemcpyAsync(d_ssm_conv_state, snapshot.d_ssm_conv_,
                                 snapshot.conv_elements_ * sizeof(float),
                                 hipMemcpyDeviceToDevice, stream),
                  "failed to restore Qwen convolution snapshot");
  ThrowOnHipError(hipMemcpyAsync(d_ssm_deltanet_state, snapshot.d_ssm_deltanet_,
                                 snapshot.deltanet_elements_ *
                                     QwenRecurrentStateElementBytes(
                                         policy_.recurrent_state_storage),
                                 hipMemcpyDeviceToDevice, stream),
                  "failed to restore Qwen DeltaNet snapshot");
  ThrowOnHipError(hipStreamSynchronize(stream),
                  "failed to synchronize Qwen snapshot restore");
}

void QwenGpuArena::RestoreCompactSnapshot(
    std::span<const std::uint8_t> payload,
    std::uint32_t expected_valid_context) {
  const auto layout = ParseCompactSnapshotLayout(payload);
  const std::uint32_t attention_layers = config_.FullAttentionLayerCount();
  const std::uint32_t kv_width = config_.num_key_value_heads * config_.head_dim;
  const std::size_t conv_elements_per_layer =
      CheckedMultiply(config_.SsmQkvSize(), config_.ssm_conv_kernel);
  const std::size_t deltanet_elements_per_layer = CheckedMultiply(
      CheckedMultiply(config_.ssm_time_step_rank, config_.ssm_state_size),
      config_.SsmValueSize());
  const std::size_t recurrent_layers = config_.num_layers - attention_layers;
  const std::size_t conv_elements =
      CheckedMultiply(recurrent_layers, conv_elements_per_layer);
  const std::size_t deltanet_elements =
      CheckedMultiply(recurrent_layers, deltanet_elements_per_layer);
  if (layout.valid_context != expected_valid_context ||
      layout.valid_context > max_context_ ||
      layout.attention_layers != attention_layers ||
      layout.kv_width != kv_width || layout.max_context != max_context_ ||
      layout.kv_storage != policy_.kv_cache_storage ||
      layout.recurrent_state_storage != policy_.recurrent_state_storage ||
      layout.conv_elements != conv_elements ||
      layout.deltanet_elements != deltanet_elements) {
    throw std::invalid_argument(
        "Qwen compact snapshot is incompatible with the arena");
  }

  const DrainOnRestoreError drain{stream};
  Reset();
  EnsureKvRows(layout.valid_context);
  if (layout.live_kv_bytes_per_plane != 0) {
    const std::size_t kv_element_bytes =
        policy_.UsesFp16AttentionKv() ? sizeof(std::uint16_t) : sizeof(float);
    const auto width =
        policy_.UsesFp16AttentionKv() ? kv_width : config_.head_dim;
    const auto rows =
        attention_layers *
        (policy_.UsesFp16AttentionKv() ? 1U : config_.num_key_value_heads);
    const std::size_t destination_pitch =
        CheckedMultiply(CheckedMultiply(max_context_, width), kv_element_bytes);
    const std::size_t source_pitch = layout.live_kv_bytes_per_plane / rows;
    auto* destination = static_cast<std::uint8_t*>(
        policy_.UsesFp16AttentionKv() ? d_attention_kv_f16
                                      : static_cast<void*>(d_kv_cache));
    const std::size_t full_plane_bytes = CheckedMultiply(
        CheckedMultiply(CheckedMultiply(attention_layers, max_context_),
                        kv_width),
        kv_element_bytes);
    CopyKvRows(destination, destination_pitch, payload.data() + layout.k_offset,
               source_pitch, source_pitch, rows, hipMemcpyHostToDevice, stream);
    CopyKvRows(destination + full_plane_bytes, destination_pitch,
               payload.data() + layout.v_offset, source_pitch, source_pitch,
               rows, hipMemcpyHostToDevice, stream);
  }
  if (layout.conv_bytes != 0)
    ThrowOnHipError(
        hipMemcpyAsync(d_ssm_conv_state, payload.data() + layout.conv_offset,
                       layout.conv_bytes, hipMemcpyHostToDevice, stream),
        "failed to restore compact Qwen convolution state");
  if (layout.deltanet_bytes != 0)
    ThrowOnHipError(
        hipMemcpyAsync(d_ssm_deltanet_state,
                       payload.data() + layout.deltanet_offset,
                       layout.deltanet_bytes, hipMemcpyHostToDevice, stream),
        "failed to restore compact Qwen DeltaNet state");
  ThrowOnHipError(hipStreamSynchronize(stream),
                  "failed to synchronize compact Qwen snapshot restore");
}

QwenGpuArena::QwenGpuArena(const core::ModelConfig& config,
                           std::uint32_t max_context,
                           QwenExecutionPolicy policy)
    : config_(config),
      max_context_(std::max(max_context, 1U)),
      max_batch_(std::min(max_context_, kMaxPromptBatch)),
      policy_(policy) {
  try {
    HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    HIPBLAS_CHECK(hipblasCreate(&hipblas_handle));
    HIPBLAS_CHECK(hipblasSetStream(hipblas_handle, stream));
    hipblaslt_gemm = std::make_unique<HipblasLtGemm>(
        HipblasLtGemmOptions{.instance = "arena"});

    const std::size_t hidden_size = config_.hidden_size;
    const std::size_t intermediate_size = config_.intermediate_size;
    const std::size_t vocab_size = config_.vocab_size;
    const std::size_t num_layers = config_.SsmLayerCount();
    const std::size_t num_kv_heads = config_.num_key_value_heads;
    const std::size_t head_dim = config_.head_dim;
    const std::size_t batch = max_batch_;
    const std::size_t attention_size = config_.AttentionSize();
    const std::size_t kv_size = num_kv_heads * head_dim;
    const std::size_t q_projection_size = 2 * attention_size;
    const std::size_t ssm_qkv_size = config_.SsmQkvSize();
    const std::size_t ssm_inner_size = config_.ssm_inner_size;
    const std::size_t recurrent_width =
        std::max(attention_size, ssm_inner_size);
    const std::size_t projection_width =
        std::max(q_projection_size, ssm_qkv_size);
    const std::size_t time_step_rank = config_.ssm_time_step_rank;

    HIP_CHECK(hipMalloc(&d_hidden, batch * hidden_size * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_normed, batch * hidden_size * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_q, batch * attention_size * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_k, batch * kv_size * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_v, batch * kv_size * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_attn_out, batch * hidden_size * sizeof(float)));
    HIP_CHECK(
        hipMalloc(&d_ffn_gate, batch * intermediate_size * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_ffn_up, batch * intermediate_size * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_ffn_act, batch * intermediate_size * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_ffn_out, batch * hidden_size * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_ssm_qkv, batch * projection_width * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_conv_out, batch * ssm_qkv_size * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_ssm_gate, batch * recurrent_width * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_ssm_out, batch * recurrent_width * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_alpha_buf, batch * time_step_rank * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_beta_buf, batch * time_step_rank * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_ssm_kq_scales,
                        batch * config_.ssm_group_count * 3 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_ssm_alpha_beta,
                        batch * time_step_rank * 2 * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_logits, vocab_size * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_prompt_tokens, std::max<std::size_t>(batch, 2) *
                                              sizeof(std::uint32_t)));
    HIP_CHECK(
        hipMalloc(&d_target_layer_features, 5 * hidden_size * sizeof(float)));

    const std::size_t scratch_elements =
        batch * std::max<std::size_t>(
                    {intermediate_size, hidden_size, projection_width,
                     ssm_qkv_size + ssm_inner_size + (2 * time_step_rank)});
    HIP_CHECK(
        hipMalloc(&d_scratch_bf16, scratch_elements * sizeof(hip_bfloat16)));
    // The tiled Q8_1 activation layout groups 16 tokens per tile, so size for a
    // batch rounded up to a whole tile. The base layout remains 36 bytes per 32
    // elements; reserve another float per block for the K-quant
    // activation-sum sidecar without changing the Q8 payload or its stride.
    const std::size_t q8_rows = ((batch + 15) / 16) * 16;
    const std::size_t q8_row_elements =
        scratch_elements / std::max<std::size_t>(batch, 1);
    const std::size_t scratch_q8_bytes =
        ((((q8_rows * q8_row_elements) + 31) / 32) * sizeof(float) * 10) +
        4096;  // 36-byte payload + 4-byte sidecar per 32 elems
    HIP_CHECK(hipMalloc(&d_scratch_q8_act, scratch_q8_bytes));
    const std::size_t split_k_elements = detail::DecodeAttentionScratchElements(
        config_.num_attention_heads, config_.head_dim);
    HIP_CHECK(
        hipMalloc(&d_split_k_attention, split_k_elements * sizeof(float)));

    // Weight BF16 scratch: largest per-layer matmul weight in bf16 elements,
    // used by the prefill dequant-to-BF16 then BF16 GEMM path.
    const std::size_t max_weight_elems =
        hidden_size *
        std::max<std::size_t>({q_projection_size, kv_size, attention_size,
                               intermediate_size, ssm_qkv_size, ssm_inner_size,
                               time_step_rank});
    HIP_CHECK(
        hipMalloc(&d_weights_bf16, max_weight_elems * sizeof(hip_bfloat16)));

    // Rows grow from the start of every segment: FP16 planes are
    // [layer][position][width], FP32 planes [layer][head][position][dim].
    const bool fp16_kv = policy_.UsesFp16AttentionKv();
    std::string kv_error;
    state_ = gufo::mem::SessionState::Create(
        DeclareState(config_, max_context_, policy_), &kv_error);
    if (!state_)
      throw std::runtime_error("Qwen K/V allocation failed: " + kv_error);
    account_ = state_->account();
    // The first buffer is fixed scratch on recurrent-only stacks. A fixed
    // buffer has no region and both K/V pointers stay null.
    kv_region_ = state_->region(0);
    if (kv_region_) {
      if (fp16_kv)
        d_attention_kv_f16 = kv_region_->data();
      else
        d_kv_cache = static_cast<float*>(kv_region_->data());
    }

    const std::size_t total_conv =
        num_layers * ssm_qkv_size * config_.ssm_conv_kernel;
    HIP_CHECK(hipMalloc(&d_ssm_conv_buffers_[0], total_conv * sizeof(float)));

    const std::size_t total_deltanet = num_layers * time_step_rank *
                                       config_.ssm_state_size *
                                       config_.SsmValueSize();
    HIP_CHECK(hipMalloc(&d_ssm_deltanet_buffers_[0],
                        total_deltanet * QwenRecurrentStateElementBytes(
                                             policy_.recurrent_state_storage)));

    Reset();
  } catch (...) {
    FreeAll();
    throw;
  }
}

QwenGpuArena::~QwenGpuArena() {
  FreeAll();
}

QwenGpuScratchView QwenGpuArena::GetScratchView(
    std::size_t batch_size) noexcept {
  const std::size_t batch = std::min<std::size_t>(batch_size, max_batch_);
  const std::size_t hidden = config_.hidden_size;
  const std::size_t attention = config_.AttentionSize();
  const std::size_t kv =
      static_cast<std::size_t>(config_.num_key_value_heads) * config_.head_dim;
  const std::size_t q_projection = 2 * attention;
  const std::size_t ssm_qkv = config_.SsmQkvSize();
  const std::size_t recurrent =
      std::max<std::size_t>(attention, config_.ssm_inner_size);
  const std::size_t projection = std::max<std::size_t>(q_projection, ssm_qkv);
  const std::size_t bf16_scratch =
      batch *
      std::max<std::size_t>({config_.intermediate_size, hidden, projection,
                             ssm_qkv + config_.ssm_inner_size +
                                 (2 * config_.ssm_time_step_rank)});
  const std::size_t split_k = detail::DecodeAttentionScratchElements(
      config_.num_attention_heads, config_.head_dim);
  const std::size_t weight_bf16 =
      hidden * std::max<std::size_t>({q_projection, kv, attention,
                                      config_.intermediate_size, ssm_qkv,
                                      config_.ssm_inner_size,
                                      config_.ssm_time_step_rank});
  return {
      .decode =
          {
              .hidden = {d_hidden, batch * hidden},
              .normed = {d_normed, batch * hidden},
              .logits = {d_logits, config_.vocab_size},
              .bf16 = {static_cast<hip_bfloat16*>(d_scratch_bf16),
                       bf16_scratch},
              .weight_bf16 = {d_weights_bf16, weight_bf16},
              .prompt_tokens = {d_prompt_tokens,
                                std::max<std::size_t>(batch, 2)},
              // d_alpha_buf is reused only after all SSM layers finish.
              // Preserve that exact address while exposing the sampling epoch's
              // uint32 view.
              .sampled_token = {reinterpret_cast<std::uint32_t*>(d_alpha_buf),
                                1},
          },
      .attention =
          {
              .q = {d_q, batch * attention},
              .k = {d_k, batch * kv},
              .v = {d_v, batch * kv},
              .output = {d_attn_out, batch * hidden},
              .split_k = {d_split_k_attention, split_k},
          },
      .ssm =
          {
              .qkv = {d_ssm_qkv, batch * projection},
              .conv_out = {d_conv_out, batch * ssm_qkv},
              .gate = {d_ssm_gate, batch * recurrent},
              .out = {d_ssm_out, batch * recurrent},
              .alpha = {d_alpha_buf, batch * config_.ssm_time_step_rank},
              .beta = {d_beta_buf, batch * config_.ssm_time_step_rank},
          },
      .ffn =
          {
              .gate = {d_ffn_gate, batch * config_.intermediate_size},
              .up = {d_ffn_up, batch * config_.intermediate_size},
              .activation = {d_ffn_act, batch * config_.intermediate_size},
              .out = {d_ffn_out, batch * hidden},
          },
  };
}

void QwenGpuArena::SetTargetLayerCapture(
    std::span<const std::uint32_t> target_layer_ids) {
  if (target_layer_ids.size() > kMaxTargetLayerTaps) {
    throw std::invalid_argument("too many target hidden-layer taps");
  }
  for (const std::uint32_t layer : target_layer_ids) {
    if (layer >= config_.num_layers) {
      throw std::invalid_argument("target hidden-layer tap is out of range");
    }
  }
  target_layer_ids_.assign(target_layer_ids.begin(), target_layer_ids.end());
}

std::optional<std::size_t> QwenGpuArena::GetTargetLayerCaptureIndex(
    std::uint32_t layer) const noexcept {
  const auto iterator = std::ranges::find(target_layer_ids_, layer);
  if (iterator == target_layer_ids_.end()) {
    return std::nullopt;
  }
  return static_cast<std::size_t>(
      std::distance(target_layer_ids_.begin(), iterator));
}

QwenGpuArena::QwenGpuArena(QwenGpuArena&& other) noexcept
    : config_(other.config_),
      max_context_(other.max_context_),
      max_batch_(other.max_batch_),
      policy_(other.policy_),
      target_layer_ids_(std::move(other.target_layer_ids_)) {
  d_hidden = other.d_hidden;
  d_normed = other.d_normed;
  d_q = other.d_q;
  d_k = other.d_k;
  d_v = other.d_v;
  d_attn_out = other.d_attn_out;
  d_ffn_gate = other.d_ffn_gate;
  d_ffn_up = other.d_ffn_up;
  d_ffn_act = other.d_ffn_act;
  d_ffn_out = other.d_ffn_out;
  d_ssm_qkv = other.d_ssm_qkv;
  d_conv_out = other.d_conv_out;
  d_ssm_gate = other.d_ssm_gate;
  d_ssm_out = other.d_ssm_out;
  d_alpha_buf = other.d_alpha_buf;
  d_beta_buf = other.d_beta_buf;
  d_ssm_kq_scales = other.d_ssm_kq_scales;
  d_ssm_alpha_beta = other.d_ssm_alpha_beta;
  d_logits = other.d_logits;
  d_attention_kv_f16 = other.d_attention_kv_f16;
  d_kv_cache = other.d_kv_cache;
  state_ = std::move(other.state_);
  account_ = std::move(other.account_);
  kv_region_ = std::move(other.kv_region_);
  d_ssm_conv_state = other.d_ssm_conv_state;
  d_ssm_deltanet_state = other.d_ssm_deltanet_state;
  d_prompt_tokens = other.d_prompt_tokens;
  d_target_layer_features = other.d_target_layer_features;
  stream = other.stream;
  hipblas_handle = other.hipblas_handle;
  hipblaslt_gemm = std::move(other.hipblaslt_gemm);
  d_scratch_bf16 = other.d_scratch_bf16;
  d_scratch_q8_act = other.d_scratch_q8_act;
  d_split_k_attention = other.d_split_k_attention;
  d_weights_bf16 = other.d_weights_bf16;
  d_ssm_conv_buffers_ = other.d_ssm_conv_buffers_;
  d_ssm_deltanet_buffers_ = other.d_ssm_deltanet_buffers_;
  live_recurrent_ = other.live_recurrent_;
  saved_recurrent_ = other.saved_recurrent_;
  source_recurrent_ = other.source_recurrent_;
  d_ssm_replay_qkv_ = other.d_ssm_replay_qkv_;
  d_ssm_replay_alpha_ = other.d_ssm_replay_alpha_;
  d_ssm_replay_beta_ = other.d_ssm_replay_beta_;
  d_ssm_replay_enabled_ = other.d_ssm_replay_enabled_;
  replay_capacity_ = other.replay_capacity_;
  saved_context_ = other.saved_context_;
  replay_last_position_ = other.replay_last_position_;
  replay_captured_positions_ = other.replay_captured_positions_;
  has_saved_state_ = other.has_saved_state_;
  replay_capture_active_ = other.replay_capture_active_;

  other.d_hidden = nullptr;
  other.d_normed = nullptr;
  other.d_q = nullptr;
  other.d_k = nullptr;
  other.d_v = nullptr;
  other.d_attn_out = nullptr;
  other.d_ffn_gate = nullptr;
  other.d_ffn_up = nullptr;
  other.d_ffn_act = nullptr;
  other.d_ffn_out = nullptr;
  other.d_ssm_qkv = nullptr;
  other.d_conv_out = nullptr;
  other.d_ssm_gate = nullptr;
  other.d_ssm_out = nullptr;
  other.d_alpha_buf = nullptr;
  other.d_beta_buf = nullptr;
  other.d_ssm_kq_scales = nullptr;
  other.d_ssm_alpha_beta = nullptr;
  other.d_logits = nullptr;
  other.d_attention_kv_f16 = nullptr;
  other.d_kv_cache = nullptr;
  other.d_ssm_conv_state = nullptr;
  other.d_ssm_deltanet_state = nullptr;
  other.d_prompt_tokens = nullptr;
  other.d_target_layer_features = nullptr;
  other.stream = nullptr;
  other.hipblas_handle = nullptr;
  other.d_scratch_bf16 = nullptr;
  other.d_scratch_q8_act = nullptr;
  other.d_split_k_attention = nullptr;
  other.d_weights_bf16 = nullptr;
  other.d_ssm_conv_buffers_ = {};
  other.d_ssm_deltanet_buffers_ = {};
  other.live_recurrent_ = 0;
  other.saved_recurrent_ = 0;
  other.source_recurrent_ = 0;
  other.d_ssm_replay_qkv_ = nullptr;
  other.d_ssm_replay_alpha_ = nullptr;
  other.d_ssm_replay_beta_ = nullptr;
  other.d_ssm_replay_enabled_ = nullptr;
  other.replay_capacity_ = kSsmReplayCapacity;
  other.saved_context_ = 0;
  other.replay_last_position_ = 0;
  other.replay_captured_positions_ = 0;
  other.has_saved_state_ = false;
  other.replay_capture_active_ = false;
}

QwenGpuArena& QwenGpuArena::operator=(QwenGpuArena&& other) noexcept {
  if (this != &other) {
    FreeAll();
    config_ = other.config_;
    max_context_ = other.max_context_;
    max_batch_ = other.max_batch_;
    policy_ = other.policy_;
    target_layer_ids_ = std::move(other.target_layer_ids_);
    d_hidden = other.d_hidden;
    d_normed = other.d_normed;
    d_q = other.d_q;
    d_k = other.d_k;
    d_v = other.d_v;
    d_attn_out = other.d_attn_out;
    d_ffn_gate = other.d_ffn_gate;
    d_ffn_up = other.d_ffn_up;
    d_ffn_act = other.d_ffn_act;
    d_ffn_out = other.d_ffn_out;
    d_ssm_qkv = other.d_ssm_qkv;
    d_conv_out = other.d_conv_out;
    d_ssm_gate = other.d_ssm_gate;
    d_ssm_out = other.d_ssm_out;
    d_alpha_buf = other.d_alpha_buf;
    d_beta_buf = other.d_beta_buf;
    d_ssm_kq_scales = other.d_ssm_kq_scales;
    d_ssm_alpha_beta = other.d_ssm_alpha_beta;
    d_logits = other.d_logits;
    d_attention_kv_f16 = other.d_attention_kv_f16;
    d_kv_cache = other.d_kv_cache;
    state_ = std::move(other.state_);
    account_ = std::move(other.account_);
    kv_region_ = std::move(other.kv_region_);
    d_ssm_conv_state = other.d_ssm_conv_state;
    d_ssm_deltanet_state = other.d_ssm_deltanet_state;
    d_prompt_tokens = other.d_prompt_tokens;
    d_target_layer_features = other.d_target_layer_features;
    stream = other.stream;
    hipblas_handle = other.hipblas_handle;
    hipblaslt_gemm = std::move(other.hipblaslt_gemm);
    d_scratch_bf16 = other.d_scratch_bf16;
    d_scratch_q8_act = other.d_scratch_q8_act;
    d_split_k_attention = other.d_split_k_attention;
    d_weights_bf16 = other.d_weights_bf16;
    d_ssm_conv_buffers_ = other.d_ssm_conv_buffers_;
    d_ssm_deltanet_buffers_ = other.d_ssm_deltanet_buffers_;
    live_recurrent_ = other.live_recurrent_;
    saved_recurrent_ = other.saved_recurrent_;
    source_recurrent_ = other.source_recurrent_;
    d_ssm_replay_qkv_ = other.d_ssm_replay_qkv_;
    d_ssm_replay_alpha_ = other.d_ssm_replay_alpha_;
    d_ssm_replay_beta_ = other.d_ssm_replay_beta_;
    d_ssm_replay_enabled_ = other.d_ssm_replay_enabled_;
    replay_capacity_ = other.replay_capacity_;
    saved_context_ = other.saved_context_;
    replay_last_position_ = other.replay_last_position_;
    replay_captured_positions_ = other.replay_captured_positions_;
    has_saved_state_ = other.has_saved_state_;
    replay_capture_active_ = other.replay_capture_active_;

    other.d_hidden = nullptr;
    other.d_normed = nullptr;
    other.d_q = nullptr;
    other.d_k = nullptr;
    other.d_v = nullptr;
    other.d_attn_out = nullptr;
    other.d_ffn_gate = nullptr;
    other.d_ffn_up = nullptr;
    other.d_ffn_act = nullptr;
    other.d_ffn_out = nullptr;
    other.d_ssm_qkv = nullptr;
    other.d_conv_out = nullptr;
    other.d_ssm_gate = nullptr;
    other.d_ssm_out = nullptr;
    other.d_alpha_buf = nullptr;
    other.d_beta_buf = nullptr;
    other.d_ssm_kq_scales = nullptr;
    other.d_ssm_alpha_beta = nullptr;
    other.d_logits = nullptr;
    other.d_attention_kv_f16 = nullptr;
    other.d_kv_cache = nullptr;
    other.d_ssm_conv_state = nullptr;
    other.d_ssm_deltanet_state = nullptr;
    other.d_prompt_tokens = nullptr;
    other.d_target_layer_features = nullptr;
    other.stream = nullptr;
    other.hipblas_handle = nullptr;
    other.d_scratch_bf16 = nullptr;
    other.d_scratch_q8_act = nullptr;
    other.d_split_k_attention = nullptr;
    other.d_weights_bf16 = nullptr;
    other.d_ssm_conv_buffers_ = {};
    other.d_ssm_deltanet_buffers_ = {};
    other.live_recurrent_ = 0;
    other.saved_recurrent_ = 0;
    other.source_recurrent_ = 0;
    other.d_ssm_replay_qkv_ = nullptr;
    other.d_ssm_replay_alpha_ = nullptr;
    other.d_ssm_replay_beta_ = nullptr;
    other.d_ssm_replay_enabled_ = nullptr;
    other.replay_capacity_ = kSsmReplayCapacity;
    other.saved_context_ = 0;
    other.replay_last_position_ = 0;
    other.replay_captured_positions_ = 0;
    other.has_saved_state_ = false;
    other.replay_capture_active_ = false;
  }
  return *this;
}

void QwenGpuArena::Reset() {
  const std::size_t num_layers = config_.SsmLayerCount();
  const std::size_t total_conv =
      num_layers * config_.SsmQkvSize() * config_.ssm_conv_kernel;
  const std::size_t total_deltanet = num_layers * config_.ssm_time_step_rank *
                                     config_.ssm_state_size *
                                     config_.SsmValueSize();

  // Buffer 0 becomes the live state again; whatever buffer 1 holds is fully
  // overwritten before it is read.
  live_recurrent_ = 0;
  saved_recurrent_ = 0;
  source_recurrent_ = 0;
  SyncLivePointers();

  // Attention only reads positions through the current token. Prefill/decode
  // writes those rows before use; clearing reserved future KV adds O(capacity)
  // work to every short conversation and snapshot restore.
  if (d_ssm_conv_state != nullptr) {
    HIP_CHECK(hipMemsetAsync(d_ssm_conv_state, 0, total_conv * sizeof(float),
                             stream));
  }
  if (d_ssm_deltanet_state != nullptr) {
    HIP_CHECK(hipMemsetAsync(
        d_ssm_deltanet_state, 0,
        total_deltanet *
            QwenRecurrentStateElementBytes(policy_.recurrent_state_storage),
        stream));
  }
  DisableSsmReplayCapture();
  saved_context_ = 0;
  replay_last_position_ = 0;
  replay_captured_positions_ = 0;
  has_saved_state_ = false;
}

void QwenGpuArena::EnsureKvRows(std::uint32_t end) {
  if (!kv_region_)
    return;
  // The pool thread maps a prompt pass further ahead.
  constexpr std::size_t kAheadRows = 8192;
  if (!kv_region_->Ensure(std::size_t{end} + kKvTileRows))
    throw std::bad_alloc();
  kv_region_->MapAhead(std::size_t{end} + kAheadRows);
}

void QwenGpuArena::FreeAll() noexcept {
  if (d_hidden != nullptr)
    LogCleanupError(hipFree(d_hidden));
  if (d_normed != nullptr)
    LogCleanupError(hipFree(d_normed));
  if (d_q != nullptr)
    LogCleanupError(hipFree(d_q));
  if (d_k != nullptr)
    LogCleanupError(hipFree(d_k));
  if (d_v != nullptr)
    LogCleanupError(hipFree(d_v));
  if (d_attn_out != nullptr)
    LogCleanupError(hipFree(d_attn_out));
  if (d_ffn_gate != nullptr)
    LogCleanupError(hipFree(d_ffn_gate));
  if (d_ffn_up != nullptr)
    LogCleanupError(hipFree(d_ffn_up));
  if (d_ffn_act != nullptr)
    LogCleanupError(hipFree(d_ffn_act));
  if (d_ffn_out != nullptr)
    LogCleanupError(hipFree(d_ffn_out));
  if (d_ssm_qkv != nullptr)
    LogCleanupError(hipFree(d_ssm_qkv));
  if (d_conv_out != nullptr)
    LogCleanupError(hipFree(d_conv_out));
  if (d_ssm_gate != nullptr)
    LogCleanupError(hipFree(d_ssm_gate));
  if (d_ssm_out != nullptr)
    LogCleanupError(hipFree(d_ssm_out));
  if (d_alpha_buf != nullptr)
    LogCleanupError(hipFree(d_alpha_buf));
  if (d_beta_buf != nullptr)
    LogCleanupError(hipFree(d_beta_buf));
  if (d_ssm_kq_scales != nullptr)
    LogCleanupError(hipFree(d_ssm_kq_scales));
  if (d_ssm_alpha_beta != nullptr)
    LogCleanupError(hipFree(d_ssm_alpha_beta));
  if (d_logits != nullptr)
    LogCleanupError(hipFree(d_logits));
  d_attention_kv_f16 = nullptr;
  d_kv_cache = nullptr;
  kv_region_.reset();
  account_.reset();
  state_.reset();
  if (d_target_layer_features != nullptr) {
    LogCleanupError(hipFree(d_target_layer_features));
    d_target_layer_features = nullptr;
  }
  for (float* buffer : d_ssm_conv_buffers_)
    if (buffer != nullptr)
      LogCleanupError(hipFree(buffer));
  for (void* buffer : d_ssm_deltanet_buffers_)
    if (buffer != nullptr)
      LogCleanupError(hipFree(buffer));
  if (d_prompt_tokens != nullptr)
    LogCleanupError(hipFree(d_prompt_tokens));
  if (d_scratch_bf16 != nullptr)
    LogCleanupError(hipFree(d_scratch_bf16));
  if (d_scratch_q8_act != nullptr)
    LogCleanupError(hipFree(d_scratch_q8_act));
  if (d_split_k_attention != nullptr)
    LogCleanupError(hipFree(d_split_k_attention));
  if (d_weights_bf16 != nullptr)
    LogCleanupError(hipFree(d_weights_bf16));
  if (d_ssm_replay_qkv_ != nullptr)
    LogCleanupError(hipFree(d_ssm_replay_qkv_));
  if (d_ssm_replay_alpha_ != nullptr)
    LogCleanupError(hipFree(d_ssm_replay_alpha_));
  if (d_ssm_replay_beta_ != nullptr)
    LogCleanupError(hipFree(d_ssm_replay_beta_));
  if (d_ssm_replay_enabled_ != nullptr)
    LogCleanupError(hipFree(d_ssm_replay_enabled_));
  if (hipblas_handle != nullptr)
    LogCleanupError(hipblasDestroy(hipblas_handle));
  hipblaslt_gemm.reset();
  if (stream != nullptr)
    LogCleanupError(hipStreamDestroy(stream));

  d_hidden = nullptr;
  d_normed = nullptr;
  d_q = nullptr;
  d_k = nullptr;
  d_v = nullptr;
  d_attn_out = nullptr;
  d_ffn_gate = nullptr;
  d_ffn_up = nullptr;
  d_ffn_act = nullptr;
  d_ffn_out = nullptr;
  d_ssm_qkv = nullptr;
  d_conv_out = nullptr;
  d_ssm_gate = nullptr;
  d_ssm_out = nullptr;
  d_alpha_buf = nullptr;
  d_beta_buf = nullptr;
  d_ssm_kq_scales = nullptr;
  d_ssm_alpha_beta = nullptr;
  d_logits = nullptr;
  d_attention_kv_f16 = nullptr;
  d_kv_cache = nullptr;
  d_ssm_conv_state = nullptr;
  d_ssm_deltanet_state = nullptr;
  d_prompt_tokens = nullptr;
  d_scratch_bf16 = nullptr;
  d_scratch_q8_act = nullptr;
  d_split_k_attention = nullptr;
  d_weights_bf16 = nullptr;
  d_ssm_conv_buffers_ = {};
  d_ssm_deltanet_buffers_ = {};
  live_recurrent_ = 0;
  saved_recurrent_ = 0;
  source_recurrent_ = 0;
  d_ssm_replay_qkv_ = nullptr;
  d_ssm_replay_alpha_ = nullptr;
  d_ssm_replay_beta_ = nullptr;
  d_ssm_replay_enabled_ = nullptr;
  saved_context_ = 0;
  replay_last_position_ = 0;
  replay_captured_positions_ = 0;
  has_saved_state_ = false;
  replay_capture_active_ = false;
  hipblas_handle = nullptr;
  stream = nullptr;
}

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
