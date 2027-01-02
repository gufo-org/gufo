#if defined(ENGINE_ENABLE_HIP)
#include <algorithm>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <gufo/ext/experimental/ggml_dequant.hpp>
#include <gufo/ext/experimental/hip_utils.hpp>
#include <gufo/ext/experimental/host_allocations.hpp>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <gufo/ext/mapped_prefetch.hpp>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/families/qwen/kernels/dflash_kernels.hpp"
#include "src/models/qwen/hip/dflash.hpp"
#include "src/models/qwen/hip/mtp/detail/allocation.hpp"

namespace gufo::hip {
namespace {

constexpr std::size_t kPackChunkBytes = 8ULL << 20;

[[nodiscard]] std::uint16_t FloatToBfloat16Bits(float value) noexcept {
  std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
  const std::uint32_t rounding_bias = 0x7FFFU + ((bits >> 16U) & 1U);
  bits += rounding_bias;
  return static_cast<std::uint16_t>(bits >> 16U);
}

[[nodiscard]] const void* QuantizedRow(const models::QwenTensorRef& tensor,
                                       std::size_t row,
                                       std::size_t columns) noexcept {
  const std::size_t row_bytes = core::QuantizedRowBytes(tensor.type, columns);
  if (row_bytes == 0) {
    return nullptr;
  }
  return static_cast<const std::uint8_t*>(tensor.data) + (row * row_bytes);
}

void ReadMatrixRow(const models::QwenTensorRef& tensor, std::size_t row,
                   std::size_t columns, float* output) {
  if (tensor.type == core::GgmlType::kF32) {
    const auto* source =
        static_cast<const float*>(tensor.data) + (row * columns);
    std::copy_n(source, columns, output);
    return;
  }
  if (tensor.type == core::GgmlType::kBF16) {
    const std::size_t offset = row * columns;
    for (std::size_t column = 0; column < columns; ++column) {
      const auto bits =
          static_cast<const std::uint16_t*>(tensor.data)[offset + column];
      output[column] =
          std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U);
    }
    return;
  }

  const void* source = QuantizedRow(tensor, row, columns);
  if (source == nullptr) {
    throw std::runtime_error("unsupported DFlash matrix quantization");
  }
  switch (tensor.type) {
    case core::GgmlType::kQ8_0:
      quant::DequantizeQ8_0(source, output, columns);
      return;
    case core::GgmlType::kQ4_K:
      quant::DequantizeQ4_K(source, output, columns);
      return;
    case core::GgmlType::kQ6_K:
      quant::DequantizeQ6_K(source, output, columns);
      return;
    default:
      throw std::runtime_error("unsupported DFlash tensor format for packing");
  }
}

/// The drafter's own device memory. With `counter`, tensors keep their shapes
/// and nothing is allocated or read.
struct DeviceWeights {
  std::vector<void*> allocations{};
  std::size_t packed_bytes{0};
  CountingSink* counter{nullptr};
  std::unique_ptr<WeightUpload> upload{};
  HostAllocations host{};
  std::byte* staging{nullptr};

  void* Take(std::size_t bytes) {
    packed_bytes += bytes;
    if (counter != nullptr)
      return counter->Take<std::byte>(bytes);
    allocations.push_back(detail::AllocateDevice(bytes));
    return allocations.back();
  }

  // A large pageable hipMemcpy can leave the source registered with the GPU.
  // Stage converted data and in-memory GGUFs in one reusable host buffer.
  void CopyStaged(void* destination, const void* source, std::size_t bytes) {
    if (!bytes)
      return;
    if (!staging)
      HIP_CHECK(
          host.Allocate(&staging, kPackChunkBytes, hipHostMallocNonCoherent));
    auto* dst = static_cast<std::byte*>(destination);
    const auto* src = static_cast<const std::byte*>(source);
    while (bytes) {
      const auto count = std::min(bytes, kPackChunkBytes);
      std::memcpy(staging, src, count);
      HIP_CHECK(hipMemcpy(dst, staging, count, hipMemcpyHostToDevice));
      src += count;
      dst += count;
      bytes -= count;
    }
  }

  void CopyMapped(void* destination, const void* source, std::size_t bytes) {
    if (!upload)
      return CopyStaged(destination, source, bytes);
    std::string error;
    if (!upload->CopyMapped(source, bytes, destination, &error))
      throw std::runtime_error("DFlash weight read failed: " + error);
  }
};

models::QwenTensorRef CopyVectorF32(const models::QwenTensorRef& source,
                                    std::size_t elements,
                                    DeviceWeights& weights) {
  if (source.empty() || elements == 0) {
    return {};
  }
  const std::size_t bytes = elements * sizeof(float);
  void* device = weights.Take(bytes);
  if (weights.counter == nullptr) {
    std::vector<float> host(elements);
    for (std::size_t index = 0; index < elements; ++index) {
      host[index] = source.Get(index);
    }
    weights.CopyStaged(device, host.data(), bytes);
  }
  return {
      .data = device,
      .type = core::GgmlType::kF32,
      .num_elements = elements,
  };
}

models::QwenTensorRef PackMatrixBf16(const models::QwenTensorRef& source,
                                     std::size_t rows, std::size_t columns,
                                     DeviceWeights& weights) {
  if (source.empty() || rows == 0 || columns == 0) {
    return {};
  }
  const std::size_t total_elements = rows * columns;
  const std::size_t total_bytes = total_elements * sizeof(std::uint16_t);
  void* device = weights.Take(total_bytes);

  if (source.type == core::GgmlType::kBF16 || weights.counter != nullptr) {
    if (weights.counter == nullptr)
      weights.CopyMapped(device, source.data, total_bytes);
    return {.data = device,
            .type = core::GgmlType::kBF16,
            .num_elements = total_elements};
  }

  const std::size_t chunk_rows = std::min(
      rows, std::max<std::size_t>(
                1, kPackChunkBytes / (columns * sizeof(std::uint16_t))));
  std::vector<float> float_rows(chunk_rows * columns);
  std::vector<std::uint16_t> bf16_rows(chunk_rows * columns);
  for (std::size_t start = 0; start < rows; start += chunk_rows) {
    const std::size_t count = std::min(chunk_rows, rows - start);
    for (std::size_t local_row = 0; local_row < count; ++local_row) {
      ReadMatrixRow(source, start + local_row, columns,
                    float_rows.data() + (local_row * columns));
    }
    const std::size_t chunk_elements = count * columns;
    for (std::size_t index = 0; index < chunk_elements; ++index) {
      bf16_rows[index] = FloatToBfloat16Bits(float_rows[index]);
    }
    weights.CopyStaged(static_cast<std::uint8_t*>(device) +
                           (start * columns * sizeof(std::uint16_t)),
                       bf16_rows.data(),
                       chunk_elements * sizeof(std::uint16_t));
  }

  return {
      .data = device,
      .type = core::GgmlType::kBF16,
      .num_elements = total_elements,
  };
}

models::QwenTensorRef PackBlockMatrix(const models::QwenTensorRef& source,
                                      std::size_t rows, std::size_t columns,
                                      DeviceWeights& weights) {
  // Keep the quantized formats accepted by the DFlash loader packed: draft
  // matrices are read on every speculation step.
  const bool native_block = source.type == core::GgmlType::kQ8_0 ||
                            source.type == core::GgmlType::kQ4_K ||
                            source.type == core::GgmlType::kQ6_K;
  if (!native_block) {
    return PackMatrixBf16(source, rows, columns, weights);
  }

  const std::size_t row_bytes = core::QuantizedRowBytes(source.type, columns);
  if (source.empty() || rows == 0 || columns == 0 || row_bytes == 0) {
    return {};
  }
  const std::size_t total_bytes = rows * row_bytes;
  void* device = weights.Take(total_bytes);
  if (weights.counter == nullptr)
    weights.CopyMapped(device, source.data, total_bytes);
  return {
      .data = device,
      .type = source.type,
      .num_elements = rows * columns,
  };
}

/// Builds the draft-private Q8_0 LM head. Halves the largest read in the draft
/// graph; cannot affect an emitted token because the verifier keeps the BF16
/// head.
[[nodiscard]] models::QwenTensorRef QuantizeDraftHead(
    const models::QwenTensorRef& source, DeviceWeights& weights) {
  const std::size_t block_elements =
      core::QuantizedBlockElements(core::GgmlType::kQ8_0);
  const std::size_t blocks = source.num_elements / block_elements;
  const std::size_t total_bytes =
      blocks * core::QuantizedRowBytes(core::GgmlType::kQ8_0, block_elements);
  void* device = weights.Take(total_bytes);
  if (weights.counter == nullptr) {
    kernels::LaunchDFlashQuantizeBf16ToQ8_0(source.data, device,
                                            source.num_elements, nullptr);
    HIP_CHECK(hipDeviceSynchronize());
  }
  return {
      .data = device,
      .type = core::GgmlType::kQ8_0,
      .num_elements = source.num_elements,
  };
}

void PackDFlashWeights(speculative::QwenDFlashWeights& weights,
                       DeviceWeights& device) {
  const auto& cfg = weights.config;
  const auto& df_cfg = weights.dflash_config;
  const std::size_t hidden = cfg.hidden_size;
  const std::size_t intermediate = cfg.intermediate_size;
  const std::size_t attention = cfg.AttentionSize();
  const std::size_t kv =
      static_cast<std::size_t>(cfg.num_key_value_heads) * cfg.head_dim;
  const std::size_t enc_in_dim = df_cfg.target_layer_ids.size() * hidden;

  // Feature Fusion Encoder
  weights.fc_norm = CopyVectorF32(weights.fc_norm, hidden, device);
  weights.fc_projection =
      PackMatrixBf16(weights.fc_projection, hidden, enc_in_dim, device);

  weights.output_norm = CopyVectorF32(weights.output_norm, hidden, device);

  // Candidate selector.
  weights.selector_predecessor =
      PackMatrixBf16(weights.selector_predecessor, cfg.vocab_size,
                     df_cfg.selector_rank, device);
  weights.selector_successor = PackMatrixBf16(
      weights.selector_successor, cfg.vocab_size, df_cfg.selector_rank, device);
  weights.selector_hidden = PackBlockMatrix(
      weights.selector_hidden, df_cfg.selector_rank, hidden, device);

  // Draft Transformer Layers
  for (std::size_t i = 0; i < weights.layers.size(); ++i) {
    auto& layer = weights.layers[i];
    auto& transformer = layer.transformer;
    transformer.attn_norm =
        CopyVectorF32(transformer.attn_norm, hidden, device);
    transformer.attn_q =
        PackBlockMatrix(transformer.attn_q, attention, hidden, device);
    // Prompt target-feature injection projects a full context through K/V
    // with the dense batched GEMM path, so these two matrices retain BF16
    // storage even when the draft artifact is Q8_0.
    transformer.attn_k = PackMatrixBf16(transformer.attn_k, kv, hidden, device);
    transformer.attn_v = PackMatrixBf16(transformer.attn_v, kv, hidden, device);
    transformer.attn_output =
        PackBlockMatrix(transformer.attn_output, hidden, attention, device);
    transformer.attn_q_norm =
        CopyVectorF32(transformer.attn_q_norm, cfg.head_dim, device);
    transformer.attn_k_norm =
        CopyVectorF32(transformer.attn_k_norm, cfg.head_dim, device);
    transformer.ffn_norm = CopyVectorF32(transformer.ffn_norm, hidden, device);
    transformer.ffn_gate =
        PackBlockMatrix(transformer.ffn_gate, intermediate, hidden, device);
    transformer.ffn_up =
        PackBlockMatrix(transformer.ffn_up, intermediate, hidden, device);
    transformer.ffn_down =
        PackBlockMatrix(transformer.ffn_down, hidden, intermediate, device);

    const std::size_t groups = hidden / df_cfg.conv_group_size;
    const std::size_t dynamic_size = 2U * df_cfg.conv_kernel_size * groups;
    layer.attention_conv_base =
        CopyVectorF32(layer.attention_conv_base,
                      hidden * df_cfg.conv_kernel_size * 2U, device);
    layer.ffn_conv_base = CopyVectorF32(
        layer.ffn_conv_base, hidden * df_cfg.conv_kernel_size * 2U, device);
    layer.attention_conv_projection = PackBlockMatrix(
        layer.attention_conv_projection, dynamic_size, hidden, device);
    layer.ffn_conv_projection = PackBlockMatrix(layer.ffn_conv_projection,
                                                dynamic_size, hidden, device);
  }
}

}  // namespace

QwenDFlashGpuModel::QwenDFlashGpuModel(
    std::shared_ptr<const core::GgufReader> dflash_reader,
    std::shared_ptr<const QwenGpuModel> target_model,
    speculative::QwenDFlashWeights weights, std::vector<void*> allocations,
    std::size_t packed_weight_bytes)
    : dflash_reader_(std::move(dflash_reader)),
      target_model_(std::move(target_model)),
      weights_(std::move(weights)),
      allocations_(std::move(allocations)),
      packed_weight_bytes_(packed_weight_bytes) {
  // The draft table copies head rows, so the head must be row-addressable.
  // A vocabulary with more special tokens than table rows drafts over the
  // full head.
  const auto& config = weights_.config;
  const auto& head = weights_.output;
  const std::size_t row_bytes =
      core::EncodedSizeBytes(head.type, config.hidden_size);
  if (head.data == nullptr ||
      config.vocab_size <= speculative::kDraftVocabPrefix || row_bytes == 0 ||
      row_bytes % sizeof(std::uint32_t) != 0 ||
      core::EncodedSizeBytes(head.type, head.num_elements) !=
          row_bytes * config.vocab_size)
    return;
  std::vector<std::int32_t> specials;
  for (std::uint32_t id = speculative::kDraftVocabPrefix;
       id < config.vocab_size; ++id)
    if (GetTokenizer().IsSpecialToken(id))
      specials.push_back(static_cast<std::int32_t>(id));
  if (specials.size() >= speculative::kDraftVocabExtraRows)
    return;
  draft_prefix_rows_ = speculative::kDraftVocabPrefix;
  draft_specials_ = std::move(specials);
  draft_row_bytes_ = row_bytes;
}

bool QwenDFlashGpuModel::InDraftSubset(tokenization::TokenId token) const {
  return token < draft_prefix_rows_ || GetTokenizer().IsSpecialToken(token);
}

QwenDFlashGpuModel::~QwenDFlashGpuModel() {
  for (void* pointer : allocations_) {
    if (pointer != nullptr) {
      (void)hipFree(pointer);
    }
  }
}

std::shared_ptr<const QwenDFlashGpuModel> QwenDFlashGpuModel::Create(
    std::shared_ptr<const core::GgufReader> dflash_reader,
    std::shared_ptr<const QwenGpuModel> target_model, std::string* error_msg,
    CountingSink* counter) {
  if (dflash_reader == nullptr || target_model == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "DFlash reader and target GPU model are required";
    }
    return nullptr;
  }

  auto raw_weights =
      speculative::QwenDFlashWeights::LoadFromGguf(*dflash_reader, error_msg);
  if (!raw_weights.has_value()) {
    return nullptr;
  }

  const auto& target_config = target_model->GetConfig();
  const auto& draft_config = raw_weights->config;
  if (target_config.hidden_size != draft_config.hidden_size ||
      target_config.vocab_size != draft_config.vocab_size) {
    if (error_msg != nullptr) {
      *error_msg =
          "DFlash-2 target hidden/vocabulary dimensions do not match the "
          "draft";
    }
    return nullptr;
  }
  if (raw_weights->dflash_config.target_layer_ids.empty() ||
      raw_weights->dflash_config.target_layer_ids.back() >=
          target_config.num_layers) {
    if (error_msg != nullptr) {
      *error_msg =
          "DFlash-2 target layer taps exceed the target model layer count";
    }
    return nullptr;
  }

  DeviceWeights device{.counter = counter};
  try {
    speculative::QwenDFlashWeights weights = *raw_weights;
    // Read native matrices from their shards without prefaulting the draft.
    // As in the target loader, fall back to staging if no uploader is
    // available.
    std::string upload_error;
    if (counter == nullptr)
      device.upload =
          WeightUpload::Create(dflash_reader->GetMappedRegions(), &upload_error,
                               WeightUpload::Staging::kSmall);
    PackDFlashWeights(weights, device);
    if (device.upload && !device.upload->Finish(&upload_error))
      throw std::runtime_error("DFlash weight upload failed: " + upload_error);

    // Conversion still reads the source pages on the CPU. With all copies
    // complete, drop only our private, file-backed view from the working set.
    // OpenMemory buffers belong to the caller and may contain dirty pages.
    if (!counter && dflash_reader.use_count() == 1) {
      for (const auto& region : dflash_reader->GetMappedRegions()) {
        if (region.file_descriptor != platform::kInvalidFile)
          platform::ReleaseMappedPages(region.data, region.size);
      }
    }

    // Unconditionally bind GPU device pointers from the target model for tied
    // weights
    weights.token_embedding = target_model->GetWeights().token_embd;
    weights.output = target_model->GetWeights().output;
    if (weights.output.type == core::GgmlType::kBF16 &&
        weights.output.num_elements %
                core::QuantizedBlockElements(core::GgmlType::kQ8_0) ==
            0) {
      weights.output = QuantizeDraftHead(weights.output, device);
    }

    return std::shared_ptr<const QwenDFlashGpuModel>(new QwenDFlashGpuModel(
        std::move(dflash_reader), std::move(target_model), std::move(weights),
        std::move(device.allocations), device.packed_bytes));
  } catch (const std::exception& ex) {
    // Join any reads and copies still in flight before freeing destinations.
    device.upload.reset();
    for (void* ptr : device.allocations) {
      if (ptr != nullptr)
        (void)hipFree(ptr);
    }
    if (error_msg != nullptr) {
      *error_msg = ex.what();
    }
    return nullptr;
  }
}

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
