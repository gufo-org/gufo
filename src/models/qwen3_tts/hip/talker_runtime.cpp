#include "src/models/qwen3_tts/hip/talker_runtime.hpp"

#include <utility>

#if defined(ENGINE_ENABLE_HIP)

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <gufo/ext/experimental/buffer_sink.hpp>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <gufo/ext/mapped_prefetch.hpp>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/families/qwen/eager/causal_attention.hpp"
#include "src/families/qwen/eager/decode_program.hpp"
#include "src/families/qwen/eager/eager_ops.hpp"
#include "src/families/qwen/eager/packed_rows.hpp"
#include "src/families/qwen/eager/prompt_program.hpp"
#include "src/families/qwen/eager/tiled_gemm.hpp"
#include "src/families/qwen/kernels/ops.hpp"
#include "src/models/qwen3_tts/hip/predictor_program.hpp"
#include "src/models/qwen3_tts/loader.hpp"
#include "src/models/qwen3_tts/prefix_cache.hpp"

namespace gufo::models::qwen3_tts::hip {
namespace {

// The talker is a Qwen3 decoder: its BF16 operators are the shared ones.
using namespace ::gufo::qwen::eager;

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

void RequireHip(hipError_t status, std::string_view operation) {
  if (status != hipSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(status));
  }
}

void RequireHipblas(hipblasStatus_t status, std::string_view operation) {
  if (status != HIPBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(operation) + ": status " +
                             std::to_string(status));
  }
}

float Bfloat16ToFloat(std::uint16_t value) {
  return std::bit_cast<float>(static_cast<std::uint32_t>(value) << 16U);
}

template<typename Element>
class DeviceBuffer {
public:
  DeviceBuffer() = default;

  explicit DeviceBuffer(std::size_t count,
                        gufo::hip::BufferSink* counting = nullptr) {
    Reset(count, counting);
  }

  ~DeviceBuffer() {
    if (data_ != nullptr) {
      (void)hipFree(data_);
    }
  }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  DeviceBuffer(DeviceBuffer&& other) noexcept
      : data_(std::exchange(other.data_, nullptr)),
        count_(std::exchange(other.count_, 0)) {}

  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      if (data_ != nullptr) {
        (void)hipFree(data_);
      }
      data_ = std::exchange(other.data_, nullptr);
      count_ = std::exchange(other.count_, 0);
    }
    return *this;
  }

  /// With `counting` the request is only added up and there is no memory.
  void Reset(std::size_t count, gufo::hip::BufferSink* counting = nullptr) {
    if (data_ != nullptr) {
      RequireHip(hipFree(data_), "hipFree");
      data_ = nullptr;
      count_ = 0;
    }
    if (count == 0) {
      return;
    }
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(Element)) {
      throw std::overflow_error("Qwen3-TTS HIP buffer size overflow");
    }
    if (counting != nullptr) {
      (void)counting->Loose(&data_, count * sizeof(Element), "buffer");
      count_ = count;
      return;
    }
    RequireHip(
        hipMalloc(reinterpret_cast<void**>(&data_), count * sizeof(Element)),
        "hipMalloc");
    count_ = count;
  }

  [[nodiscard]] Element* get() const noexcept { return data_; }
  [[nodiscard]] std::size_t size() const noexcept { return count_; }

private:
  Element* data_{nullptr};
  std::size_t count_{0};
};

class DeviceRegion {
public:
  DeviceRegion() = default;
  ~DeviceRegion() {
    if (owns_device_ && allocation_ != nullptr) {
      (void)hipFree(allocation_);
    }
    if (registered_ && host_ != nullptr) {
      (void)hipHostUnregister(const_cast<std::byte*>(host_));
    }
  }

  DeviceRegion(const DeviceRegion&) = delete;
  DeviceRegion& operator=(const DeviceRegion&) = delete;

  /// True when the GPU reads the file mapping itself (hipHostRegister
  /// fallback): its host pages must then stay resident.
  [[nodiscard]] bool host_mapped() const noexcept { return registered_; }

  /// With `counting` there is no device memory, and Resolve() gives the
  /// addresses in the file for those on the device, to tell the tensors apart.
  bool Initialize(MappedRegion region, const LoadResult& model,
                  std::string* error, gufo::hip::BufferSink* counting) {
    host_ = region.data;
    size_ = region.size;
    payload_offset_ = region.payload_offset;
    // gfx1151 shares one physical memory pool with the host, but
    // device-resident weights still use coarse-grained pages the GPU caches and
    // streams far faster than host-registered pages, so decode prefers the
    // copy.
    if (TryCopy(model, counting) || TryMap())
      return true;
    SetError(error, "cannot make Qwen3-TTS safetensors GPU-visible");
    return false;
  }

  [[nodiscard]] const void* Resolve(const std::byte* pointer) const {
    const auto address = reinterpret_cast<std::uintptr_t>(pointer);
    const auto base = reinterpret_cast<std::uintptr_t>(host_);
    if (address < base || address - base >= size_) {
      return nullptr;
    }
    return static_cast<const std::byte*>(device_) + (address - base);
  }

private:
  bool TryMap() {
    core::PrefaultMappedRange(host_, size_);
    const hipError_t registered =
        hipHostRegister(const_cast<std::byte*>(host_), size_,
                        hipHostRegisterMapped | hipHostRegisterReadOnly);
    if (registered != hipSuccess) {
      return false;
    }
    registered_ = true;
    if (hipHostGetDevicePointer(&device_, const_cast<std::byte*>(host_), 0) ==
        hipSuccess) {
      return true;
    }
    (void)hipHostUnregister(const_cast<std::byte*>(host_));
    registered_ = false;
    device_ = nullptr;
    return false;
  }

  bool TryCopy(const LoadResult& model, gufo::hip::BufferSink* counting) {
    // Safetensors headers are an arbitrary length, so the payload rarely starts
    // on a 16-byte boundary. Padding the copy by that much lets every tensor
    // land where the widest packed loads are legal.
    constexpr std::size_t kLoadAlignment = 16;
    const std::size_t shift =
        (kLoadAlignment - (payload_offset_ % kLoadAlignment)) % kLoadAlignment;
    void* allocation = nullptr;
    if (counting != nullptr) {
      (void)counting->Loose(&allocation, size_ + shift, "weights");
      device_ = const_cast<std::byte*>(host_);
      return true;
    }
    if (hipMalloc(&allocation, size_ + shift) != hipSuccess) {
      return false;
    }
    allocation_ = allocation;
    owns_device_ = true;
    device_ = static_cast<std::byte*>(allocation) + shift;
    // Never expose the file mapping to HIP's pageable-copy registration cache:
    // its HMM restore work can repopulate pages after MADV_DONTNEED.
    const bool copied = [&] {
      std::string error;
      auto upload = gufo::hip::WeightUpload::Create(
          model.WeightUploadRegions(), &error,
          gufo::hip::WeightUpload::Staging::kSmall);
      return upload && upload->CopyMapped(host_, size_, device_, &error) &&
             upload->Finish(&error);
    }();
    if (copied) {
      return true;
    }
    (void)hipFree(allocation_);
    owns_device_ = false;
    allocation_ = nullptr;
    device_ = nullptr;
    return false;
  }

  const std::byte* host_{nullptr};
  void* device_{nullptr};
  void* allocation_{nullptr};
  std::size_t size_{0};
  std::size_t payload_offset_{0};
  bool owns_device_{false};
  bool registered_{false};
};

const Tensor& RequireTensor(const TensorStore& store, std::string_view name,
                            std::span<const std::uint64_t> shape) {
  const Tensor* tensor = store.Find(name);
  if (tensor == nullptr) {
    throw std::runtime_error("missing Qwen3-TTS tensor: " + std::string(name));
  }
  if (tensor->dtype != DType::kBF16 ||
      !std::ranges::equal(tensor->shape, shape)) {
    throw std::runtime_error("unexpected Qwen3-TTS tensor layout: " +
                             std::string(name));
  }
  return *tensor;
}

std::vector<float> DecodeBfloat16(const Tensor& tensor) {
  const auto elements = tensor.NumElements();
  if (!elements.has_value()) {
    throw std::runtime_error("invalid Qwen3-TTS BF16 tensor");
  }
  std::vector<float> result(*elements);
  const auto* source = reinterpret_cast<const std::uint16_t*>(tensor.data);
  std::transform(source, source + *elements, result.begin(), Bfloat16ToFloat);
  return result;
}

struct DeviceNorm {
  DeviceBuffer<float> values;
};

DeviceNorm UploadNorm(const TensorStore& store, std::string_view name,
                      std::size_t size, gufo::hip::BufferSink* counting) {
  const std::array<std::uint64_t, 1> shape{static_cast<std::uint64_t>(size)};
  const Tensor& tensor = RequireTensor(store, name, shape);
  DeviceNorm result{DeviceBuffer<float>(size, counting)};
  if (counting != nullptr) {
    return result;
  }
  const std::vector<float> host = DecodeBfloat16(tensor);
  RequireHip(hipMemcpy(result.values.get(), host.data(),
                       host.size() * sizeof(float), hipMemcpyHostToDevice),
             "hipMemcpy norm");
  return result;
}

struct LayerWeights {
  const void* q{nullptr};
  const void* k{nullptr};
  const void* v{nullptr};
  const void* o{nullptr};
  const void* gate{nullptr};
  const void* up{nullptr};
  const void* down{nullptr};
  DeviceNorm input_norm;
  DeviceNorm q_norm;
  DeviceNorm k_norm;
  DeviceNorm post_norm;
};

struct PredictorLayerWeights {
  const void* q{nullptr};
  const void* k{nullptr};
  const void* v{nullptr};
  const void* o{nullptr};
  const void* gate{nullptr};
  const void* up{nullptr};
  const void* down{nullptr};
  DeviceNorm input_norm;
  DeviceNorm q_norm;
  DeviceNorm k_norm;
  DeviceNorm post_norm;
};

std::string LayerName(std::size_t layer, std::string_view suffix) {
  return "talker.model.layers." + std::to_string(layer) + "." +
         std::string(suffix);
}

std::string PredictorLayerName(std::size_t layer, std::string_view suffix) {
  return "talker.code_predictor.model.layers." + std::to_string(layer) + "." +
         std::string(suffix);
}

const void* ResolveMatrix(const TensorStore& store, const DeviceRegion& region,
                          std::string_view name, std::uint64_t rows,
                          std::uint64_t columns) {
  const std::array<std::uint64_t, 2> shape{rows, columns};
  const Tensor& tensor = RequireTensor(store, name, shape);
  const void* result = region.Resolve(tensor.data);
  if (result == nullptr) {
    throw std::runtime_error(
        "Qwen3-TTS tensor is outside the mapped weights: " + std::string(name));
  }
  return result;
}

const void* ResolveVector(const TensorStore& store, const DeviceRegion& region,
                          std::string_view name, std::uint64_t elements) {
  const std::array<std::uint64_t, 1> shape{elements};
  const Tensor& tensor = RequireTensor(store, name, shape);
  const void* result = region.Resolve(tensor.data);
  if (result == nullptr) {
    throw std::runtime_error(
        "Qwen3-TTS tensor is outside the mapped weights: " + std::string(name));
  }
  return result;
}

std::string AsciiLower(std::string_view value) {
  std::string result(value);
  std::ranges::transform(result, result.begin(), [](unsigned char character) {
    return static_cast<char>(std::tolower(character));
  });
  return result;
}

std::uint32_t SelectMainCode(
    std::span<const float> logits,
    std::span<const std::uint8_t> generated_first_codes,
    std::size_t generation_step, std::uint32_t eos_token,
    const SamplingOptions& sampling, std::mt19937* random,
    std::vector<TokenScore>* scratch) {
  std::vector<TokenScore>& candidates = *scratch;
  candidates.clear();
  candidates.reserve(2049);
  for (std::uint32_t token = 0; token < logits.size(); ++token) {
    if ((token >= 2048 && token != eos_token) ||
        (generation_step < 2 && token == eos_token)) {
      continue;
    }
    float score = logits[token];
    // A flag per vocabulary entry keeps the penalty test constant time;
    // scanning the generated codes made every frame cost more than the one
    // before it.
    if (token < generated_first_codes.size() &&
        generated_first_codes[token] != 0) {
      score = score < 0.0F ? score * sampling.repetition_penalty
                           : score / sampling.repetition_penalty;
    }
    candidates.push_back({token, score});
  }
  return SampleCodec(candidates, sampling.top_k, sampling.top_p,
                     sampling.temperature, random);
}

}  // namespace

struct TalkerHipRuntime::Impl {
  /// With `load_count` it goes through the load without a device and adds up
  /// what the load would take. Such an object serves nothing else.
  Impl(LoadResult loaded, std::size_t token_capacity,
       gufo::hip::LoadCount* load_count = nullptr)
      : count(load_count),
        model(std::move(loaded)),
        maximum_tokens(token_capacity),
        logits(TalkerHipRuntime::kMaxBatchSlots *
                   std::max(model.config.talker.vocab_size,
                            model.config.code_predictor.vocab_size),
               BufferCount()),
        predictor_head_inputs(TalkerHipRuntime::kMaxBatchSlots *
                                  model.config.code_predictor.hidden_size,
                              BufferCount()),
        batch_token_ids(TalkerHipRuntime::kMaxBatchSlots, BufferCount()),
        prompt_ids(token_capacity, BufferCount()),
        reference_code_ids(token_capacity * model.config.talker.num_code_groups,
                           BufferCount()),
        codec_embedding_tables(model.config.talker.num_code_groups,
                               BufferCount()),
        predictor_token(1, BufferCount()),
        predictor_frame_codes(TalkerHipRuntime::kMaxBatchSlots *
                                  model.config.talker.num_code_groups,
                              BufferCount()),
        predictor_uniforms(TalkerHipRuntime::kMaxBatchSlots *
                               (model.config.talker.num_code_groups > 1
                                    ? model.config.talker.num_code_groups - 1
                                    : 1),
                           BufferCount()),
        predictor_sample_params(TalkerHipRuntime::kMaxBatchSlots,
                                BufferCount()),
        predictor_nonfinite(1, BufferCount()) {
    const auto talker_regions = model.RegionsFor("talker.");
    if (talker_regions.size() != 1 ||
        !main_weights.Initialize(talker_regions.front(), model, nullptr,
                                 WeightCount())) {
      throw std::runtime_error(
          "cannot initialize Qwen3-TTS GPU weight mapping");
    }
    if (count != nullptr) {
      ReserveRows(1);
      (void)EnsureSlot(0, 0);
      LoadWeights();
      return;
    }
    RequireHip(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking),
               "hipStreamCreateWithFlags");
    RequireHipblas(hipblasCreate(&blas), "hipblasCreate");
    RequireHipblas(hipblasSetStream(blas, stream), "hipblasSetStream");
    // The batched GEMM's split-K reduction is only reproducible without
    // atomics, which whole-prompt KV reuse relies on to match a cold
    // prefill. Top-k
    // sampling sorts near-equal candidates, so a last-bit prefill difference
    // permutes the distribution and changes the drawn codec token.
    RequireHipblas(hipblasSetAtomicsMode(blas, HIPBLAS_ATOMICS_NOT_ALLOWED),
                   "hipblasSetAtomicsMode");
    ReserveRows(1);
    (void)EnsureSlot(0, 0);
    LoadWeights();
    // The bounded uploads above have finished.
    if (!main_weights.host_mapped())
      model.ReleaseHostPages();
  }

  ~Impl() {
    if (blas != nullptr) {
      (void)hipblasDestroy(blas);
    }
    if (stream != nullptr) {
      (void)hipStreamDestroy(stream);
    }
  }

  [[nodiscard]] gufo::hip::BufferSink* WeightCount() const noexcept {
    return count != nullptr ? &count->weights : nullptr;
  }
  [[nodiscard]] gufo::hip::BufferSink* BufferCount() const noexcept {
    return count != nullptr ? &count->buffers : nullptr;
  }
  [[nodiscard]] gufo::hip::BufferSink* StateCount() const noexcept {
    return count != nullptr ? &count->state : nullptr;
  }

  void LoadWeights() {
    const TensorStore& store = *model.store;
    const auto& config = model.config.talker;
    layers.reserve(config.num_hidden_layers);
    for (std::size_t layer = 0; layer < config.num_hidden_layers; ++layer) {
      LayerWeights weights;
      weights.q = ResolveMatrix(
          store, main_weights, LayerName(layer, "self_attn.q_proj.weight"),
          config.num_attention_heads * config.head_dim, config.hidden_size);
      weights.k = ResolveMatrix(
          store, main_weights, LayerName(layer, "self_attn.k_proj.weight"),
          config.num_key_value_heads * config.head_dim, config.hidden_size);
      weights.v = ResolveMatrix(
          store, main_weights, LayerName(layer, "self_attn.v_proj.weight"),
          config.num_key_value_heads * config.head_dim, config.hidden_size);
      weights.o = ResolveMatrix(
          store, main_weights, LayerName(layer, "self_attn.o_proj.weight"),
          config.hidden_size, config.num_attention_heads * config.head_dim);
      weights.gate = ResolveMatrix(
          store, main_weights, LayerName(layer, "mlp.gate_proj.weight"),
          config.intermediate_size, config.hidden_size);
      weights.up = ResolveMatrix(store, main_weights,
                                 LayerName(layer, "mlp.up_proj.weight"),
                                 config.intermediate_size, config.hidden_size);
      weights.down = ResolveMatrix(
          store, main_weights, LayerName(layer, "mlp.down_proj.weight"),
          config.hidden_size, config.intermediate_size);
      weights.input_norm =
          UploadNorm(store, LayerName(layer, "input_layernorm.weight"),
                     config.hidden_size, WeightCount());
      weights.q_norm =
          UploadNorm(store, LayerName(layer, "self_attn.q_norm.weight"),
                     config.head_dim, WeightCount());
      weights.k_norm =
          UploadNorm(store, LayerName(layer, "self_attn.k_norm.weight"),
                     config.head_dim, WeightCount());
      weights.post_norm =
          UploadNorm(store, LayerName(layer, "post_attention_layernorm.weight"),
                     config.hidden_size, WeightCount());
      layers.push_back(std::move(weights));
    }
    final_norm = UploadNorm(store, "talker.model.norm.weight",
                            config.hidden_size, WeightCount());
    codec_head = ResolveMatrix(store, main_weights, "talker.codec_head.weight",
                               config.vocab_size, config.hidden_size);
    codec_embedding = ResolveMatrix(store, main_weights,
                                    "talker.model.codec_embedding.weight",
                                    config.vocab_size, config.hidden_size);
    text_embedding =
        ResolveMatrix(store, main_weights, "talker.model.text_embedding.weight",
                      config.text_vocab_size, config.text_hidden_size);
    text_projection_fc1 = ResolveMatrix(
        store, main_weights, "talker.text_projection.linear_fc1.weight",
        config.text_hidden_size, config.text_hidden_size);
    text_projection_fc1_bias = ResolveVector(
        store, main_weights, "talker.text_projection.linear_fc1.bias",
        config.text_hidden_size);
    text_projection_fc2 = ResolveMatrix(
        store, main_weights, "talker.text_projection.linear_fc2.weight",
        config.hidden_size, config.text_hidden_size);
    text_projection_fc2_bias = ResolveVector(
        store, main_weights, "talker.text_projection.linear_fc2.bias",
        config.hidden_size);

    const auto& predictor = model.config.code_predictor;
    predictor_layers.reserve(predictor.num_hidden_layers);
    for (std::size_t layer = 0; layer < predictor.num_hidden_layers; ++layer) {
      PredictorLayerWeights weights;
      weights.q =
          ResolveMatrix(store, main_weights,
                        PredictorLayerName(layer, "self_attn.q_proj.weight"),
                        predictor.num_attention_heads * predictor.head_dim,
                        predictor.hidden_size);
      weights.k =
          ResolveMatrix(store, main_weights,
                        PredictorLayerName(layer, "self_attn.k_proj.weight"),
                        predictor.num_key_value_heads * predictor.head_dim,
                        predictor.hidden_size);
      weights.v =
          ResolveMatrix(store, main_weights,
                        PredictorLayerName(layer, "self_attn.v_proj.weight"),
                        predictor.num_key_value_heads * predictor.head_dim,
                        predictor.hidden_size);
      weights.o =
          ResolveMatrix(store, main_weights,
                        PredictorLayerName(layer, "self_attn.o_proj.weight"),
                        predictor.hidden_size,
                        predictor.num_attention_heads * predictor.head_dim);
      weights.gate =
          ResolveMatrix(store, main_weights,
                        PredictorLayerName(layer, "mlp.gate_proj.weight"),
                        predictor.intermediate_size, predictor.hidden_size);
      weights.up = ResolveMatrix(
          store, main_weights, PredictorLayerName(layer, "mlp.up_proj.weight"),
          predictor.intermediate_size, predictor.hidden_size);
      weights.down =
          ResolveMatrix(store, main_weights,
                        PredictorLayerName(layer, "mlp.down_proj.weight"),
                        predictor.hidden_size, predictor.intermediate_size);
      weights.input_norm =
          UploadNorm(store, PredictorLayerName(layer, "input_layernorm.weight"),
                     predictor.hidden_size, WeightCount());
      weights.q_norm = UploadNorm(
          store, PredictorLayerName(layer, "self_attn.q_norm.weight"),
          predictor.head_dim, WeightCount());
      weights.k_norm = UploadNorm(
          store, PredictorLayerName(layer, "self_attn.k_norm.weight"),
          predictor.head_dim, WeightCount());
      weights.post_norm = UploadNorm(
          store, PredictorLayerName(layer, "post_attention_layernorm.weight"),
          predictor.hidden_size, WeightCount());
      predictor_layers.push_back(std::move(weights));
    }
    predictor_norm =
        UploadNorm(store, "talker.code_predictor.model.norm.weight",
                   predictor.hidden_size, WeightCount());
    predictor_projection =
        ResolveMatrix(store, main_weights,
                      "talker.code_predictor.small_to_mtp_projection.weight",
                      predictor.hidden_size, config.hidden_size);
    predictor_projection_bias =
        ResolveVector(store, main_weights,
                      "talker.code_predictor.small_to_mtp_projection.bias",
                      predictor.hidden_size);
    predictor_embeddings.reserve(talker_code_groups());
    predictor_heads.reserve(talker_code_groups());
    for (std::size_t group = 0; group + 1 < model.config.talker.num_code_groups;
         ++group) {
      predictor_embeddings.push_back(
          ResolveMatrix(store, main_weights,
                        "talker.code_predictor.model.codec_embedding." +
                            std::to_string(group) + ".weight",
                        predictor.vocab_size, config.hidden_size));
      predictor_heads.push_back(ResolveMatrix(
          store, main_weights,
          "talker.code_predictor.lm_head." + std::to_string(group) + ".weight",
          predictor.vocab_size, predictor.hidden_size));
    }
    std::vector<const void*> embedding_tables;
    embedding_tables.reserve(model.config.talker.num_code_groups);
    embedding_tables.push_back(codec_embedding);
    embedding_tables.insert(embedding_tables.end(),
                            predictor_embeddings.begin(),
                            predictor_embeddings.end());
    if (count == nullptr) {
      RequireHip(
          hipMemcpy(codec_embedding_tables.get(), embedding_tables.data(),
                    embedding_tables.size() * sizeof(const void*),
                    hipMemcpyHostToDevice),
          "hipMemcpy codec embedding table pointers");
    }
    PrecomputeProjectedEmbeddings();
    PrepareWeightLayouts();
    CreateTalkerPrograms();
    CreatePredictorProgram();
  }

  /// Builds the 12-bit decode copies (`packed_rows.hpp`) of the projections
  /// and heads, so a frame reads three quarters of the weight bytes, and
  /// rearranges the BF16 matrices that only prompts still read into the tiles
  /// of `tiled_gemm.hpp`. Everything keeps using the row-major tensors when the
  /// device has no 2.2 GiB left for the copies.
  void PrepareWeightLayouts() {
    std::vector<PackedSource> sources;
    const auto add_layer = [&](const auto& weights, const auto& config) {
      const std::size_t hidden = config.hidden_size;
      const std::size_t query = config.num_attention_heads * config.head_dim;
      const std::size_t key = config.num_key_value_heads * config.head_dim;
      const std::size_t wide = config.intermediate_size;
      sources.insert(sources.end(), {{weights.q, query, hidden},
                                     {weights.k, key, hidden},
                                     {weights.v, key, hidden},
                                     {weights.o, hidden, query},
                                     {weights.gate, wide, hidden},
                                     {weights.up, wide, hidden},
                                     {weights.down, hidden, wide}});
    };
    const auto& talker = model.config.talker;
    for (const LayerWeights& weights : layers) {
      add_layer(weights, talker);
    }
    sources.push_back({text_projection_fc1, talker.text_hidden_size,
                       talker.text_hidden_size});
    sources.push_back(
        {text_projection_fc2, talker.hidden_size, talker.text_hidden_size});
    const std::size_t prompt_matrices = sources.size();
    sources.push_back({codec_head, talker.vocab_size, talker.hidden_size});
    const auto& predictor = model.config.code_predictor;
    for (const PredictorLayerWeights& weights : predictor_layers) {
      add_layer(weights, predictor);
    }
    for (const void* head : predictor_heads) {
      sources.push_back({head, predictor.vocab_size, predictor.hidden_size});
    }
    // Tiling happens in place.
    if (packed_weights.Pack(sources, stream, WeightCount()) &&
        count == nullptr && !main_weights.host_mapped()) {
      (void)tiled_weights.Tile(std::span(sources).first(prompt_matrices),
                               stream);
    }
  }

  /// The kernels of last resort read rows. Every shape of the tiled matrices
  /// has a kernel of its own, so they never get here.
  void RequireRowMajor(const void* weights) const {
    if (tiled_weights.Contains(weights)) {
      throw std::logic_error("Qwen3-TTS matrix holds tiles, not rows");
    }
  }

  /// `LaunchBfloat16GemvGrouped`, over the packed copies when all of `groups`
  /// have one: the results are the same.
  bool LaunchGemv(std::span<const Bfloat16GemvGroup> groups,
                  const void* inputs_bfloat16, std::size_t batch,
                  std::size_t columns) {
    std::array<PackedGemvGroup, kPackedGemvMaxGroups> packed{};
    std::size_t count = 0;
    for (const Bfloat16GemvGroup& group : groups) {
      const PackedMatrix* matrix = packed_weights.Find(group.weights_bfloat16);
      if (matrix == nullptr || count == packed.size()) {
        break;
      }
      packed[count++] = {*matrix, group.output, group.rows};
    }
    if (count == groups.size() &&
        LaunchPackedGemv(std::span(packed).first(count), inputs_bfloat16, batch,
                         columns, PackedOrder::kEightWaves, stream)) {
      return true;
    }
    for (const Bfloat16GemvGroup& group : groups) {
      RequireRowMajor(group.weights_bfloat16);
    }
    if (groups.size() == 1) {
      return LaunchBfloat16Gemv(groups[0].weights_bfloat16, inputs_bfloat16,
                                groups[0].output, batch, groups[0].rows,
                                columns, stream);
    }
    return LaunchBfloat16GemvGrouped(groups.data(), groups.size(),
                                     inputs_bfloat16, batch, columns, stream);
  }

  bool LaunchGemv(const void* weights, const void* inputs_bfloat16,
                  float* output, std::size_t batch, std::size_t rows,
                  std::size_t columns) {
    const Bfloat16GemvGroup group{weights, output, rows};
    return LaunchGemv(std::span(&group, 1), inputs_bfloat16, batch, columns);
  }

  /// `LaunchBfloat16GemvSwiGlu` from `bfloat16_scratch` into `gate`, over the
  /// packed copies when both matrices have one.
  bool LaunchGemvSwiGlu(const void* gate_weights, const void* up_weights,
                        std::size_t tokens, std::size_t rows,
                        std::size_t columns) {
    const PackedMatrix* packed_gate = packed_weights.Find(gate_weights);
    const PackedMatrix* packed_up = packed_weights.Find(up_weights);
    if (tokens <= kGemmGemvMaxRows && packed_gate != nullptr &&
        packed_up != nullptr &&
        LaunchPackedGemvSwiGlu(*packed_gate, *packed_up, bfloat16_scratch.get(),
                               gate.get(), tokens, rows, columns, stream)) {
      return true;
    }
    if (tokens > kGemmGemvMaxRows) {
      return false;
    }
    RequireRowMajor(gate_weights);
    RequireRowMajor(up_weights);
    return LaunchBfloat16GemvSwiGlu(gate_weights, up_weights,
                                    bfloat16_scratch.get(), gate.get(), tokens,
                                    rows, columns, stream);
  }

  /// The packed matrices and the norms of decoder layers, none when a matrix
  /// has no packed copy.
  template<typename Layers>
  std::vector<DecodeProgramLayer> PackedLayers(const Layers& source) const {
    std::vector<DecodeProgramLayer> packed;
    for (const auto& weights : source) {
      const PackedMatrix* const matrices[] = {
          packed_weights.Find(weights.q),    packed_weights.Find(weights.k),
          packed_weights.Find(weights.v),    packed_weights.Find(weights.o),
          packed_weights.Find(weights.gate), packed_weights.Find(weights.up),
          packed_weights.Find(weights.down)};
      if (std::ranges::find(matrices, nullptr) != std::end(matrices)) {
        return {};
      }
      packed.push_back(
          {*matrices[0], *matrices[1], *matrices[2], *matrices[3], *matrices[4],
           *matrices[5], *matrices[6], weights.input_norm.values.get(),
           weights.post_norm.values.get(), weights.q_norm.values.get(),
           weights.k_norm.values.get()});
    }
    return packed;
  }

  void CreateTalkerPrograms() {
    const auto& config = model.config.talker;
    const std::vector<DecodeProgramLayer> program_layers = PackedLayers(layers);
    if (program_layers.empty()) {
      return;
    }
    const DecodeProgramSource source{
        .layers = program_layers,
        .final_norm = final_norm.values.get(),
        .order = PackedOrder::kEightWaves,
        .hidden_size = config.hidden_size,
        .intermediate_size = config.intermediate_size,
        .num_attention_heads = config.num_attention_heads,
        .num_key_value_heads = config.num_key_value_heads,
        .head_dim = config.head_dim,
        .positions = static_cast<std::uint32_t>(maximum_tokens),
        .rope_theta = config.rope_theta,
        .epsilon = config.rms_norm_eps};
    (void)talker_program.Create(source, stream, BufferCount());
    (void)prompt_program.Create(source, stream, BufferCount());
  }

  void CreatePredictorProgram() {
    const auto& predictor = model.config.code_predictor;
    const std::vector<DecodeProgramLayer> program_layers =
        PackedLayers(predictor_layers);
    if (program_layers.empty()) {
      return;
    }
    std::vector<PackedMatrix> heads;
    for (const void* head : predictor_heads) {
      const PackedMatrix* matrix = packed_weights.Find(head);
      if (matrix == nullptr) {
        return;
      }
      heads.push_back(*matrix);
    }
    std::vector<const void*> embeddings;
    for (const auto& embedding : projected_predictor_embeddings) {
      embeddings.push_back(embedding.get());
    }
    (void)predictor_program.Create(
        {.layers = program_layers,
         .heads = heads,
         .embeddings = embeddings,
         .final_norm = predictor_norm.values.get(),
         .vocab_size = predictor.vocab_size,
         .hidden_size = predictor.hidden_size,
         .intermediate_size = predictor.intermediate_size,
         .num_attention_heads = predictor.num_attention_heads,
         .num_key_value_heads = predictor.num_key_value_heads,
         .head_dim = predictor.head_dim,
         .rope_theta = predictor.rope_theta,
         .epsilon = predictor.rms_norm_eps,
         .params = predictor_sample_params.get(),
         .uniforms = predictor_uniforms.get(),
         .codes = predictor_frame_codes.get(),
         .nonfinite = predictor_nonfinite.get()},
        stream, BufferCount());
  }

  void PrecomputeProjectedEmbeddings() {
    const auto& talker = model.config.talker;
    const auto& predictor = model.config.code_predictor;
    const std::size_t chunk_capacity =
        std::min<std::size_t>(2048, normalized.size() / predictor.hidden_size);
    if (chunk_capacity == 0) {
      return;
    }
    const auto project_table = [&](const void* src_table,
                                   std::size_t vocab_size,
                                   DeviceBuffer<hip_bfloat16>* dst_table) {
      dst_table->Reset(vocab_size * predictor.hidden_size, WeightCount());
      if (count != nullptr) {
        return;
      }
      if (LaunchPrecomputeProjectedEmbeddings(
              predictor_projection, predictor_projection_bias, src_table,
              dst_table->get(), vocab_size, predictor.hidden_size,
              talker.hidden_size, stream)) {
        return;
      }
      const auto* src_bf16 = static_cast<const hip_bfloat16*>(src_table);
      for (std::size_t offset = 0; offset < vocab_size;
           offset += chunk_capacity) {
        const std::size_t count = std::min(chunk_capacity, vocab_size - offset);
        gufo::hip::LaunchHipblasGEMMBF16(
            blas, predictor_projection,
            src_bf16 + (offset * talker.hidden_size), normalized.get(), count,
            predictor.hidden_size, talker.hidden_size, stream);
        LaunchBfloat16BiasToBfloat16(
            normalized.get(), predictor_projection_bias,
            dst_table->get() + (offset * predictor.hidden_size), count,
            predictor.hidden_size, stream);
      }
    };
    project_table(codec_embedding, talker.vocab_size,
                  &projected_codec_embedding);
    const std::size_t feedback_tables =
        predictor_embeddings.size() > 1 ? predictor_embeddings.size() - 1 : 0;
    projected_predictor_embeddings.resize(feedback_tables);
    for (std::size_t group = 0; group < feedback_tables; ++group) {
      project_table(predictor_embeddings[group], predictor.vocab_size,
                    &projected_predictor_embeddings[group]);
    }
    if (count != nullptr) {
      return;
    }
    RequireHip(hipStreamSynchronize(stream),
               "hipStreamSynchronize precomputed predictor embeddings");
    RequireHip(hipGetLastError(),
               "Qwen3-TTS precompute projected predictor embeddings");
  }

  [[nodiscard]] std::size_t talker_code_groups() const {
    return model.config.talker.num_code_groups - 1;
  }

  /// Rows up to which Gemm takes the GEMV. Batched decode reaches the wider
  /// GEMV through GemvDecode instead.
  static constexpr std::size_t kGemmGemvMaxRows = 4;

  void Gemm(const void* weights, const void* inputs_bfloat16, float* output,
            std::size_t batch, std::size_t rows, std::size_t columns) {
    // Decode drives one or two tokens at a time, where the batched GEMM pads
    // the few columns into a tile and reaches only a fraction of DRAM
    // bandwidth. The model-private GEMV streams each weight row instead.
    if (batch <= kGemmGemvMaxRows &&
        LaunchGemv(weights, inputs_bfloat16, output, batch, rows, columns)) {
      return;
    }
    Gemm(weights, inputs_bfloat16, output, batch, rows, columns,
         TiledGemmSingles(batch));
  }

  /// Sums in `order` when the weights are tiled. hipBLAS picks its own from
  /// `batch`.
  void Gemm(const void* weights, const void* inputs_bfloat16, float* output,
            std::size_t batch, std::size_t rows, std::size_t columns,
            TiledGemmOrder order) {
    const TiledProduct product{weights, output, rows};
    if (tiled_weights.Contains(weights) &&
        LaunchTiledGemm(std::span(&product, 1), inputs_bfloat16, batch, columns,
                        order, stream)) {
      return;
    }
    RequireRowMajor(weights);
    gufo::hip::LaunchHipblasGEMMBF16(blas, weights, inputs_bfloat16, output,
                                     batch, rows, columns, stream);
  }

  /// Runs projections that share one input. The grouped GEMV produces the same
  /// values as the per-projection calls, so this only trades dispatches; when
  /// it declines the shape, each group runs on its own.
  void GemmGrouped(std::span<const Bfloat16GemvGroup> groups,
                   const void* inputs_bfloat16, std::size_t batch,
                   std::size_t columns) {
    if (batch <= kGemmGemvMaxRows &&
        LaunchGemv(groups, inputs_bfloat16, batch, columns)) {
      return;
    }
    std::array<TiledProduct, kTiledGemmMaxProducts> products;
    if (groups.size() <= products.size() &&
        std::ranges::all_of(groups, [&](const Bfloat16GemvGroup& group) {
          return tiled_weights.Contains(group.weights_bfloat16);
        })) {
      std::ranges::transform(groups, products.begin(),
                             [](const Bfloat16GemvGroup& group) {
                               return TiledProduct{group.weights_bfloat16,
                                                   group.output, group.rows};
                             });
      if (LaunchTiledGemm(std::span(products).first(groups.size()),
                          inputs_bfloat16, batch, columns,
                          TiledGemmSingles(batch), stream)) {
        return;
      }
    }
    for (const Bfloat16GemvGroup& group : groups) {
      Gemm(group.weights_bfloat16, inputs_bfloat16, group.output, batch,
           group.rows, columns);
    }
  }

  /// Decode-path GEMV that never falls back to hipBLAS when `batch` exceeds
  /// `kBfloat16MaxBatchSlots` (e.g. 2-token predictor step 0 at B = 5..8),
  /// preserving bit-for-bit identical dot-product reduction trees across all
  /// concurrency levels.
  void GemvDecode(const void* weights, const hip_bfloat16* inputs_bfloat16,
                  float* output, std::size_t batch, std::size_t rows,
                  std::size_t columns) {
    std::size_t offset = 0;
    while (offset < batch) {
      const std::size_t chunk =
          std::min<std::size_t>(kBfloat16MaxBatchSlots, batch - offset);
      const hip_bfloat16* chunk_in = inputs_bfloat16 + (offset * columns);
      float* chunk_out = output + (offset * rows);
      if (!LaunchGemv(weights, chunk_in, chunk_out, chunk, rows, columns)) {
        gufo::hip::LaunchHipblasGEMMBF16(blas, weights, chunk_in, chunk_out,
                                         chunk, rows, columns, stream);
      }
      offset += chunk;
    }
  }

  void GemvGroupedDecode(std::span<const Bfloat16GemvGroup> groups,
                         const hip_bfloat16* inputs_bfloat16, std::size_t batch,
                         std::size_t columns) {
    std::size_t offset = 0;
    while (offset < batch) {
      const std::size_t chunk =
          std::min<std::size_t>(kBfloat16MaxBatchSlots, batch - offset);
      const hip_bfloat16* chunk_in = inputs_bfloat16 + (offset * columns);
      std::array<Bfloat16GemvGroup, kBfloat16GemvMaxGroups> shifted{};
      for (std::size_t g = 0; g < groups.size(); ++g) {
        shifted[g] = groups[g];
        shifted[g].output = groups[g].output + (offset * groups[g].rows);
      }
      if (!LaunchGemv(std::span(shifted).first(groups.size()), chunk_in, chunk,
                      columns)) {
        for (std::size_t g = 0; g < groups.size(); ++g) {
          GemvDecode(shifted[g].weights_bfloat16, chunk_in, shifted[g].output,
                     chunk, shifted[g].rows, columns);
        }
      }
      offset += chunk;
    }
  }

  /// Runs gate/up, SwiGLU and down for `tokens` rows of `bfloat16_scratch`.
  /// The fused GEMV reduces each gate and up row in the same order as
  /// `GemmGrouped`, so it only removes a launch and the FP32 gate/up round
  /// trip; shapes it declines (including batch > 4) run the separate kernels.
  void FeedForward(const void* gate_weights, const void* up_weights,
                   const void* down_weights, std::size_t tokens,
                   std::size_t hidden_size, std::size_t intermediate_size) {
    const void* down_input = bfloat16_scratch.get();
    if (LaunchGemvSwiGlu(gate_weights, up_weights, tokens, intermediate_size,
                         hidden_size)) {
      down_input = gate.get();
    } else {
      const std::array<Bfloat16GemvGroup, 2> gate_up{{
          {gate_weights, gate.get(), intermediate_size},
          {up_weights, up.get(), intermediate_size},
      }};
      GemmGrouped(gate_up, bfloat16_scratch.get(), tokens, hidden_size);
      LaunchBfloat16SwiGlu(gate.get(), up.get(), nullptr,
                           bfloat16_scratch.get(), tokens * intermediate_size,
                           stream);
    }
    Gemm(down_weights, down_input, feed_forward_output.get(), tokens,
         hidden_size, intermediate_size);
  }

  /// Batched-decode variant of `FeedForward` matching `GemvGroupedDecode` /
  /// `GemvDecode` for `B = 1..8`: uses `LaunchBfloat16GemvSwiGlu` for `B <= 4`
  /// and keeps the grouped decode GEMV for larger batches.
  void FeedForwardDecode(const void* gate_weights, const void* up_weights,
                         const void* down_weights, std::size_t tokens,
                         std::size_t hidden_size,
                         std::size_t intermediate_size) {
    const hip_bfloat16* down_input = bfloat16_scratch.get();
    if (LaunchGemvSwiGlu(gate_weights, up_weights, tokens, intermediate_size,
                         hidden_size)) {
      down_input = reinterpret_cast<const hip_bfloat16*>(gate.get());
    } else {
      const std::array<Bfloat16GemvGroup, 2> gate_up{{
          {gate_weights, gate.get(), intermediate_size},
          {up_weights, up.get(), intermediate_size},
      }};
      GemvGroupedDecode(gate_up, bfloat16_scratch.get(), tokens, hidden_size);
      LaunchBfloat16SwiGlu(gate.get(), up.get(), nullptr,
                           bfloat16_scratch.get(), tokens * intermediate_size,
                           stream);
    }
    GemvDecode(down_weights, down_input, feed_forward_output.get(), tokens,
               hidden_size, intermediate_size);
  }

  /// The KV caches of one speech. They grow with it, by doubling.
  struct Slot {
    DeviceBuffer<float> key_cache;
    DeviceBuffer<float> value_cache;
    DeviceBuffer<float> predictor_key_cache;
    DeviceBuffer<float> predictor_value_cache;
    std::size_t capacity{0};
    std::size_t cache_tokens{0};
  };

  struct SlotView {
    float* key_cache{nullptr};
    float* value_cache{nullptr};
    float* predictor_key_cache{nullptr};
    float* predictor_value_cache{nullptr};
    std::size_t capacity{0};
    std::size_t* cache_tokens{nullptr};
  };

  // Slot 0 outlives its request, so it starts where most speeches fit.
  static constexpr std::size_t kFirstSlotCapacity = 1024;
  static constexpr std::size_t kExtraSlotCapacity = 128;
  static constexpr std::size_t kSlotHeadroom = 32;

  [[nodiscard]] std::size_t SlotCapacity(std::size_t slot,
                                         std::size_t tokens) const noexcept {
    std::size_t capacity = slot == 0 ? kFirstSlotCapacity : kExtraSlotCapacity;
    while (capacity < tokens && capacity < maximum_tokens) {
      capacity <<= 1U;
    }
    return std::min(capacity, maximum_tokens);
  }

  SlotView EnsureSlot(std::size_t slot, std::size_t prompt_tokens) {
    if (slot >= TalkerHipRuntime::kMaxBatchSlots) {
      throw std::out_of_range("Qwen3-TTS batch slot out of range");
    }
    Slot& s = slots[slot];
    const auto& talker = model.config.talker;
    const auto& predictor = model.config.code_predictor;
    if (s.predictor_key_cache.get() == nullptr) {
      const std::size_t pred_elems =
          static_cast<std::size_t>(predictor.num_hidden_layers) *
          predictor.num_key_value_heads * talker.num_code_groups *
          predictor.head_dim;
      DeviceBuffer<float> pred_k(pred_elems, StateCount());
      DeviceBuffer<float> pred_v(pred_elems, StateCount());
      s.predictor_key_cache = std::move(pred_k);
      s.predictor_value_cache = std::move(pred_v);
    }
    const std::size_t required =
        SlotCapacity(slot, prompt_tokens + kSlotHeadroom);
    if (s.capacity < required) {
      if (slot == 0) {
        cached_kv_tokens = 0;
        cached_exact_tokens = 0;
      }
      const std::size_t kv_elems =
          static_cast<std::size_t>(talker.num_hidden_layers) *
          talker.num_key_value_heads * required * talker.head_dim;
      DeviceBuffer<float> new_key(kv_elems, StateCount());
      DeviceBuffer<float> new_value(kv_elems, StateCount());
      s.key_cache = std::move(new_key);
      s.value_cache = std::move(new_value);
      s.capacity = required;
    }
    return ActiveSlot(slot);
  }

  SlotView GrowSlotForDecode(std::size_t slot, std::size_t required_tokens) {
    if (slots[slot].capacity == 0) {
      throw std::logic_error("Qwen3-TTS batch slot was not prefilled");
    }
    Slot& s = slots[slot];
    if (required_tokens > maximum_tokens) {
      throw std::length_error(
          "Qwen3-TTS batched talker slot cache position is invalid");
    }
    if (s.capacity < required_tokens) {
      const auto& talker = model.config.talker;
      const std::size_t new_cap = SlotCapacity(slot, required_tokens);
      const std::size_t rows =
          static_cast<std::size_t>(talker.num_hidden_layers) *
          talker.num_key_value_heads;
      const std::size_t kv_elems = rows * new_cap * talker.head_dim;
      DeviceBuffer<float> new_key(kv_elems);
      DeviceBuffer<float> new_value(kv_elems);
      if (s.cache_tokens != 0) {
        const std::size_t old_pitch =
            s.capacity * talker.head_dim * sizeof(float);
        const std::size_t new_pitch = new_cap * talker.head_dim * sizeof(float);
        const std::size_t copy_width =
            s.cache_tokens * talker.head_dim * sizeof(float);
        RequireHip(hipMemcpy2DAsync(new_key.get(), new_pitch, s.key_cache.get(),
                                    old_pitch, copy_width, rows,
                                    hipMemcpyDeviceToDevice, stream),
                   "hipMemcpy2DAsync grow slot key cache");
        RequireHip(hipMemcpy2DAsync(new_value.get(), new_pitch,
                                    s.value_cache.get(), old_pitch, copy_width,
                                    rows, hipMemcpyDeviceToDevice, stream),
                   "hipMemcpy2DAsync grow slot value cache");
        // Ensure device-to-device copies finish before the old buffers are
        // freed by move assignment.
        RequireHip(hipStreamSynchronize(stream),
                   "hipStreamSynchronize grow slot kv");
      }
      s.key_cache = std::move(new_key);
      s.value_cache = std::move(new_value);
      s.capacity = new_cap;
    }
    return ActiveSlot(slot);
  }

  SlotView ActiveSlot(std::size_t slot) {
    Slot& s = slots[slot];
    if (s.capacity == 0) {
      throw std::logic_error("Qwen3-TTS batch slot was not prefilled");
    }
    return {s.key_cache.get(),
            s.value_cache.get(),
            s.predictor_key_cache.get(),
            s.predictor_value_cache.get(),
            s.capacity,
            &s.cache_tokens};
  }

  /// Normalizes and rotates q/k and rounds v in one launch where the head fits
  /// a workgroup, otherwise falls back to the separate kernels.
  /// Returns true when the fused kernel also filled the attention cache, which
  /// lets the caller skip the standalone cache-write launch.
  [[nodiscard]] bool NormalizeRotateQkv(
      float* q_values, float* k_values, float* v_values, const float* q_weight,
      const float* k_weight, std::size_t batch_size, std::uint32_t q_heads,
      std::uint32_t kv_heads, std::uint32_t head_dim,
      std::uint32_t start_position, float rope_theta, float epsilon,
      float* key_cache_values, float* value_cache_values,
      std::size_t layer_index, std::size_t max_context) {
    if (LaunchBfloat16QkNormRoPE(
            q_values, k_values, v_values, q_weight, k_weight, batch_size,
            q_heads, kv_heads, head_dim, start_position, rope_theta, epsilon,
            key_cache_values, value_cache_values,
            static_cast<std::uint32_t>(layer_index),
            static_cast<std::uint32_t>(max_context), stream)) {
      return key_cache_values != nullptr;
    }
    LaunchBfloat16PerHeadRMSNorm(q_values, q_weight, batch_size, q_heads,
                                 head_dim, epsilon, stream);
    LaunchBfloat16PerHeadRMSNorm(k_values, k_weight, batch_size, kv_heads,
                                 head_dim, epsilon, stream);
    LaunchBfloat16RoPEAndRoundV(q_values, k_values, v_values, batch_size,
                                q_heads, kv_heads, head_dim, start_position,
                                rope_theta, stream);
    return false;
  }

  void RmsNormToBfloat16(float* input, const float* weight,
                         std::size_t batch_size, std::size_t dimension,
                         float epsilon) {
    LaunchBfloat16ResidualAddRMSNorm(input, nullptr, weight,
                                     bfloat16_scratch.get(), batch_size,
                                     dimension, epsilon, stream);
  }

  /// Folds a residual add into the RMSNorm that always follows it. The float
  /// normalization output is unused inside the layers, so only the BF16 GEMM
  /// input is produced.
  void ResidualAddNormToBfloat16(const float* update, const float* weight,
                                 std::size_t batch_size, std::size_t dimension,
                                 float epsilon) {
    LaunchBfloat16ResidualAddRMSNorm(hidden.get(), update, weight,
                                     bfloat16_scratch.get(), batch_size,
                                     dimension, epsilon, stream);
  }

  // Rows the scratch of a pass starts with; most prompts are shorter.
  static constexpr std::size_t kInitialScratchRows = 1024;

  /// Makes the scratch of a pass hold `rows` rows, growing it by doubling.
  void ReserveRows(std::size_t rows) {
    if (rows <= scratch_rows) {
      return;
    }
    std::size_t capacity = std::max(scratch_rows, kInitialScratchRows);
    while (capacity < rows) {
      capacity <<= 1U;
    }
    capacity = std::min(capacity, maximum_tokens);
    if (count == nullptr) {
      RequireHip(hipStreamSynchronize(stream), "hipStreamSynchronize scratch");
    }
    scratch_rows = 0;
    const auto& config = model.config.talker;
    const std::size_t kv_width =
        static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
    for (auto* const buffer :
         {&hidden, &normalized, &q, &attention_output, &feed_forward_output}) {
      buffer->Reset(capacity * config.hidden_size, BufferCount());
    }
    for (auto* const buffer : {&k, &v}) {
      buffer->Reset(capacity * kv_width, BufferCount());
    }
    for (auto* const buffer : {&gate, &up}) {
      buffer->Reset(capacity * config.intermediate_size, BufferCount());
    }
    bfloat16_scratch.Reset(
        TiledGemmTokenCapacity(capacity) *
            std::max(config.hidden_size, config.intermediate_size),
        BufferCount());
    scratch_rows = capacity;
  }

  std::vector<float> ProjectText(std::span<const std::uint32_t> token_ids) {
    const auto& config = model.config.talker;
    if (token_ids.empty()) {
      return {};
    }
    if (token_ids.size() > maximum_tokens) {
      throw std::length_error("Qwen3-TTS text projection exceeds capacity");
    }
    for (const std::uint32_t token : token_ids) {
      if (token >= config.text_vocab_size) {
        throw std::out_of_range("Qwen3-TTS text token is out of range");
      }
    }
    ReserveRows(token_ids.size());
    const std::size_t elements = token_ids.size() * config.text_hidden_size;
    RequireHip(hipMemcpyAsync(prompt_ids.get(), token_ids.data(),
                              token_ids.size() * sizeof(std::uint32_t),
                              hipMemcpyHostToDevice, stream),
               "hipMemcpyAsync text token ids");
    gufo::hip::LaunchBatchedEmbeddingLookup(
        text_embedding, core::GgmlType::kBF16, prompt_ids.get(), hidden.get(),
        token_ids.size(), config.text_hidden_size, stream);
    gufo::hip::LaunchFloatToBfloat16(hidden.get(), bfloat16_scratch.get(),
                                     elements, stream);
    Gemm(text_projection_fc1, bfloat16_scratch.get(), normalized.get(),
         token_ids.size(), config.text_hidden_size, config.text_hidden_size);
    LaunchBfloat16BiasSilu(normalized.get(), text_projection_fc1_bias,
                           hidden.get(), bfloat16_scratch.get(),
                           token_ids.size(), config.text_hidden_size, stream);
    Gemm(text_projection_fc2, bfloat16_scratch.get(), normalized.get(),
         token_ids.size(), config.hidden_size, config.text_hidden_size);
    LaunchBfloat16Bias(normalized.get(), text_projection_fc2_bias, hidden.get(),
                       token_ids.size(), config.hidden_size, stream);
    std::vector<float> result(token_ids.size() * config.hidden_size);
    RequireHip(hipMemcpyAsync(result.data(), hidden.get(),
                              result.size() * sizeof(float),
                              hipMemcpyDeviceToHost, stream),
               "hipMemcpyAsync projected text");
    RequireHip(hipStreamSynchronize(stream), "hipStreamSynchronize text");
    RequireHip(hipGetLastError(), "Qwen3-TTS text projection");
    return result;
  }

  std::vector<float> LookupCodec(std::span<const std::uint32_t> token_ids) {
    const auto& config = model.config.talker;
    if (token_ids.empty()) {
      return {};
    }
    if (token_ids.size() > maximum_tokens) {
      throw std::length_error("Qwen3-TTS codec lookup exceeds capacity");
    }
    for (const std::uint32_t token : token_ids) {
      if (token >= config.vocab_size) {
        throw std::out_of_range("Qwen3-TTS codec token is out of range");
      }
    }
    ReserveRows(token_ids.size());
    RequireHip(hipMemcpyAsync(prompt_ids.get(), token_ids.data(),
                              token_ids.size() * sizeof(std::uint32_t),
                              hipMemcpyHostToDevice, stream),
               "hipMemcpyAsync codec token ids");
    gufo::hip::LaunchBatchedEmbeddingLookup(
        codec_embedding, core::GgmlType::kBF16, prompt_ids.get(), hidden.get(),
        token_ids.size(), config.hidden_size, stream);
    std::vector<float> result(token_ids.size() * config.hidden_size);
    RequireHip(hipMemcpyAsync(result.data(), hidden.get(),
                              result.size() * sizeof(float),
                              hipMemcpyDeviceToHost, stream),
               "hipMemcpyAsync codec embeddings");
    RequireHip(hipStreamSynchronize(stream), "hipStreamSynchronize codec");
    RequireHip(hipGetLastError(), "Qwen3-TTS codec lookup");
    return result;
  }

  void ProjectPredictorInputTo(const float* input, float* output,
                               std::size_t rows) {
    const auto& talker = model.config.talker;
    const auto& predictor = model.config.code_predictor;
    if (rows == 0 || rows > talker.num_code_groups) {
      throw std::length_error("Qwen3-TTS predictor input shape is invalid");
    }
    gufo::hip::LaunchFloatToBfloat16(input, bfloat16_scratch.get(),
                                     rows * talker.hidden_size, stream);
    GemvDecode(predictor_projection, bfloat16_scratch.get(), output, rows,
               predictor.hidden_size, talker.hidden_size);
    LaunchBfloat16Bias(output, predictor_projection_bias, output, rows,
                       predictor.hidden_size, stream);
  }

  void ProjectPredictorInput(const float* input, std::size_t rows) {
    ProjectPredictorInputTo(input, hidden.get(), rows);
  }

  void LaunchPredictorLayersAndHead(std::size_t tokens,
                                    std::uint32_t start_position,
                                    std::size_t head_index, bool round_logits) {
    const auto& config = model.config.code_predictor;
    const std::size_t context = model.config.talker.num_code_groups;
    const SlotView slot = ActiveSlot(0);
    RmsNormToBfloat16(hidden.get(),
                      predictor_layers.front().input_norm.values.get(), tokens,
                      config.hidden_size, config.rms_norm_eps);
    for (std::size_t layer = 0; layer < predictor_layers.size(); ++layer) {
      const PredictorLayerWeights& weights = predictor_layers[layer];
      const std::array<Bfloat16GemvGroup, 3> qkv{{
          {weights.q, q.get(), config.num_attention_heads * config.head_dim},
          {weights.k, k.get(), config.num_key_value_heads * config.head_dim},
          {weights.v, v.get(), config.num_key_value_heads * config.head_dim},
      }};
      GemmGrouped(qkv, bfloat16_scratch.get(), tokens, config.hidden_size);
      const bool cached = NormalizeRotateQkv(
          q.get(), k.get(), v.get(), weights.q_norm.values.get(),
          weights.k_norm.values.get(), tokens, config.num_attention_heads,
          config.num_key_value_heads, config.head_dim, start_position,
          config.rope_theta, config.rms_norm_eps, slot.predictor_key_cache,
          slot.predictor_value_cache, layer, context);
      LaunchBfloat16Attention(
          q.get(), k.get(), v.get(), slot.predictor_key_cache,
          slot.predictor_value_cache, bfloat16_scratch.get(), layer,
          start_position, tokens, context, config.num_attention_heads,
          config.num_key_value_heads, config.head_dim, stream, cached);
      Gemm(weights.o, bfloat16_scratch.get(), attention_output.get(), tokens,
           config.hidden_size, config.num_attention_heads * config.head_dim);
      ResidualAddNormToBfloat16(attention_output.get(),
                                weights.post_norm.values.get(), tokens,
                                config.hidden_size, config.rms_norm_eps);
      FeedForward(weights.gate, weights.up, weights.down, tokens,
                  config.hidden_size, config.intermediate_size);
      // The next layer opens with an RMSNorm, so the trailing residual folds
      // into it; the last layer folds into the predictor's final norm.
      ResidualAddNormToBfloat16(
          feed_forward_output.get(),
          layer + 1 < predictor_layers.size()
              ? predictor_layers[layer + 1].input_norm.values.get()
              : predictor_norm.values.get(),
          tokens, config.hidden_size, config.rms_norm_eps);
    }

    const auto* last_hidden_bfloat16 =
        bfloat16_scratch.get() + ((tokens - 1) * config.hidden_size);
    Gemm(predictor_heads[head_index], last_hidden_bfloat16, logits.get(), 1,
         config.vocab_size, config.hidden_size);
    if (round_logits) {
      LaunchRoundBfloat16InPlace(logits.get(), config.vocab_size, stream);
    }
  }

  /// Returns whether the predictor program runs the frame.
  bool LaunchPredictorFastBody() {
    const auto& talker = model.config.talker;
    const auto& predictor = model.config.code_predictor;
    if (predictor_program && projected_codec_embedding.size() != 0) {
      ProjectPredictorInputTo(attention_output.get(), predictor_program.input(),
                              1);
      LaunchProjectedPredictorLookupIndirect(
          projected_codec_embedding.get(), predictor_frame_codes.get(),
          talker.vocab_size,
          predictor_program.input() +
              (PredictorProgram::Rows(1) * predictor.hidden_size),
          predictor.hidden_size, stream);
      predictor_program.Launch(1, stream);
      return true;
    }
    ProjectPredictorInput(attention_output.get(), 1);
    LaunchProjectedPredictorLookupIndirect(
        projected_codec_embedding.get(), predictor_frame_codes.get(),
        talker.vocab_size, hidden.get() + predictor.hidden_size,
        predictor.hidden_size, stream);
    LaunchPredictorLayersAndHead(2, 0, 0, /*round_logits=*/false);
    if (!LaunchSamplePredictorToken(
            logits.get(), predictor.vocab_size, /*round_bfloat16=*/true,
            predictor_sample_params.get(), predictor_uniforms.get(),
            predictor_frame_codes.get() + 1, predictor_nonfinite.get(),
            stream)) {
      throw std::runtime_error("Qwen3-TTS GPU predictor sampler failed");
    }
    for (std::size_t head = 1; head < predictor_heads.size(); ++head) {
      LaunchProjectedPredictorLookupIndirect(
          projected_predictor_embeddings[head - 1].get(),
          predictor_frame_codes.get() + head, predictor.vocab_size,
          hidden.get(), predictor.hidden_size, stream);
      LaunchPredictorLayersAndHead(1, static_cast<std::uint32_t>(head + 1),
                                   head, /*round_logits=*/false);
      if (!LaunchSamplePredictorToken(
              logits.get(), predictor.vocab_size, /*round_bfloat16=*/true,
              predictor_sample_params.get(), predictor_uniforms.get() + head,
              predictor_frame_codes.get() + head + 1, predictor_nonfinite.get(),
              stream)) {
        throw std::runtime_error("Qwen3-TTS GPU predictor sampler failed");
      }
    }
    return false;
  }

  void RunPredictorFastFrame(std::span<const float> talker_hidden,
                             bool copy_talker_hidden, std::uint32_t first_code,
                             std::vector<std::uint32_t>* out_codes) {
    const auto& talker = model.config.talker;
    const auto& predictor = model.config.code_predictor;
    if (copy_talker_hidden) {
      RequireHip(hipMemcpyAsync(attention_output.get(), talker_hidden.data(),
                                talker.hidden_size * sizeof(float),
                                hipMemcpyHostToDevice, stream),
                 "hipMemcpyAsync predictor talker hidden");
    }
    RequireHip(
        hipMemcpyAsync(predictor_frame_codes.get(), &first_code,
                       sizeof(first_code), hipMemcpyHostToDevice, stream),
        "hipMemcpyAsync predictor first code");
    const PredictorSampleParams params{
        .top_k = static_cast<std::uint32_t>(predictor_top_k),
        .top_p = predictor_top_p,
        .temperature = predictor_temperature,
        .sample = sampling_rng != nullptr ? 1U : 0U,
    };
    if (!predictor_params_uploaded ||
        std::memcmp(&params, &cached_predictor_params, sizeof(params)) != 0) {
      RequireHip(hipMemcpyAsync(predictor_sample_params.get(), &params,
                                sizeof(params), hipMemcpyHostToDevice, stream),
                 "hipMemcpyAsync predictor sample params");
      cached_predictor_params = params;
      predictor_params_uploaded = true;
    }
    if (sampling_rng != nullptr) {
      predictor_uniforms_host.resize(predictor_heads.size());
      for (std::size_t head = 0; head < predictor_heads.size(); ++head) {
        predictor_uniforms_host[head] = std::generate_canonical<
            double, std::numeric_limits<double>::digits>(*sampling_rng);
      }
      RequireHip(hipMemcpyAsync(predictor_uniforms.get(),
                                predictor_uniforms_host.data(),
                                predictor_uniforms_host.size() * sizeof(double),
                                hipMemcpyHostToDevice, stream),
                 "hipMemcpyAsync predictor uniforms");
    }
    RequireHip(hipMemsetAsync(predictor_nonfinite.get(), 0,
                              sizeof(std::uint32_t), stream),
               "hipMemsetAsync predictor nonfinite");

    const bool programmed = LaunchPredictorFastBody();

    out_codes->resize(talker.num_code_groups);
    std::uint32_t nonfinite = 0;
    do {
      RequireHip(hipMemcpyAsync(out_codes->data(), predictor_frame_codes.get(),
                                talker.num_code_groups * sizeof(std::uint32_t),
                                hipMemcpyDeviceToHost, stream),
                 "hipMemcpyAsync predictor frame codes");
      RequireHip(
          hipMemcpyAsync(&nonfinite, predictor_nonfinite.get(),
                         sizeof(nonfinite), hipMemcpyDeviceToHost, stream),
          "hipMemcpyAsync predictor nonfinite");
      RequireHip(hipStreamSynchronize(stream),
                 "hipStreamSynchronize predictor frame");
      RequireHip(hipGetLastError(), "Qwen3-TTS code predictor frame");
    } while (programmed && predictor_program.Continue(stream));
    if (nonfinite != 0U) {
      throw std::runtime_error("Qwen3-TTS sampler received nonfinite logits");
    }
    for (std::size_t group = 1; group < talker.num_code_groups; ++group) {
      (*out_codes)[group] = gufo::hip::CheckedSampleToken((*out_codes)[group],
                                                          predictor.vocab_size);
    }
  }

  std::uint32_t RunPredictor(std::size_t tokens, std::uint32_t start_position,
                             std::size_t head_index,
                             std::vector<float>* trace_logits) {
    const auto& config = model.config.code_predictor;
    const std::size_t context = model.config.talker.num_code_groups;
    if (tokens == 0 || start_position + tokens > context ||
        head_index >= predictor_heads.size()) {
      throw std::length_error("Qwen3-TTS predictor step is out of range");
    }

    LaunchPredictorLayersAndHead(tokens, start_position, head_index,
                                 /*round_logits=*/true);
    std::vector<float>* host_logits = trace_logits;
    if (sampling_rng != nullptr && host_logits == nullptr) {
      host_logits = &predictor_logit_scratch;
    }
    if (host_logits != nullptr) {
      host_logits->resize(config.vocab_size);
      RequireHip(hipMemcpyAsync(host_logits->data(), logits.get(),
                                config.vocab_size * sizeof(float),
                                hipMemcpyDeviceToHost, stream),
                 "hipMemcpyAsync predictor logits");
    }
    if (sampling_rng != nullptr) {
      RequireHip(hipStreamSynchronize(stream),
                 "hipStreamSynchronize predictor sampling");
      RequireHip(hipGetLastError(), "Qwen3-TTS code predictor sampling");
      candidate_scratch.clear();
      candidate_scratch.reserve(host_logits->size());
      for (std::uint32_t token = 0; token < host_logits->size(); ++token) {
        candidate_scratch.push_back({token, (*host_logits)[token]});
      }
      return SampleCodec(candidate_scratch, predictor_top_k, predictor_top_p,
                         predictor_temperature, sampling_rng);
    }
    gufo::hip::LaunchGPUArgmax(logits.get(), predictor_token.get(),
                               config.vocab_size, stream);
    std::uint32_t token = 0;
    RequireHip(hipMemcpyAsync(&token, predictor_token.get(), sizeof(token),
                              hipMemcpyDeviceToHost, stream),
               "hipMemcpyAsync predictor token");
    RequireHip(hipStreamSynchronize(stream), "hipStreamSynchronize predictor");
    RequireHip(hipGetLastError(), "Qwen3-TTS code predictor");
    return gufo::hip::CheckedSampleToken(token, config.vocab_size);
  }

  /// The codec logits and the FP32 hidden state of the normalized rows.
  void LaunchTalkerHead(const hip_bfloat16* rows, std::size_t batch) {
    const auto& config = model.config.talker;
    GemvDecode(codec_head, rows, logits.get(), batch, config.vocab_size,
               config.hidden_size);
    LaunchRoundBfloat16InPlace(logits.get(), batch * config.vocab_size, stream);
    LaunchBfloat16ToFloat(rows, attention_output.get(),
                          batch * config.hidden_size, stream);
  }

  void RunTalkerToken(TalkerPrefillOutput* output, bool copy_hidden = true) {
    const auto& config = model.config.talker;
    SlotView slot = ActiveSlot(0);
    const std::size_t position = *slot.cache_tokens;
    if (position == 0 || position >= maximum_tokens) {
      throw std::length_error("Qwen3-TTS talker cache position is invalid");
    }
    if (position >= slot.capacity) {
      slot = GrowSlotForDecode(0, position + 1);
    }

    const DecodeRow row{.keys = slot.key_cache,
                        .values = slot.value_cache,
                        .capacity = static_cast<std::uint32_t>(slot.capacity),
                        .position = static_cast<std::uint32_t>(position)};
    const bool programmed =
        talker_program.Launch(hidden.get(), std::span(&row, 1), stream);
    if (!programmed) {
      constexpr std::size_t tokens = 1;
      RmsNormToBfloat16(hidden.get(), layers.front().input_norm.values.get(),
                        tokens, config.hidden_size, config.rms_norm_eps);
      for (std::size_t layer = 0; layer < layers.size(); ++layer) {
        const LayerWeights& weights = layers[layer];
        const std::array<Bfloat16GemvGroup, 3> qkv{{
            {weights.q, q.get(), config.num_attention_heads * config.head_dim},
            {weights.k, k.get(), config.num_key_value_heads * config.head_dim},
            {weights.v, v.get(), config.num_key_value_heads * config.head_dim},
        }};
        GemmGrouped(qkv, bfloat16_scratch.get(), tokens, config.hidden_size);
        const bool cached = NormalizeRotateQkv(
            q.get(), k.get(), v.get(), weights.q_norm.values.get(),
            weights.k_norm.values.get(), tokens, config.num_attention_heads,
            config.num_key_value_heads, config.head_dim,
            static_cast<std::uint32_t>(position), config.rope_theta,
            config.rms_norm_eps, slot.key_cache, slot.value_cache, layer,
            slot.capacity);
        const std::size_t cache_offset =
            layer * static_cast<std::size_t>(config.num_key_value_heads) *
            slot.capacity * config.head_dim;
        const CausalSpan span{
            .keys = slot.key_cache + cache_offset,
            .values = slot.value_cache + cache_offset,
            .capacity = static_cast<std::uint32_t>(slot.capacity),
            .position = static_cast<std::uint32_t>(position),
            .tokens = static_cast<std::uint32_t>(tokens)};
        if (!cached ||
            !LaunchCausalAttention(
                q.get(), nullptr, bfloat16_scratch.get(), std::span(&span, 1),
                config.num_attention_heads, config.num_key_value_heads,
                config.head_dim, stream)) {
          LaunchBfloat16Attention(
              q.get(), k.get(), v.get(), slot.key_cache, slot.value_cache,
              bfloat16_scratch.get(), layer, position, tokens, slot.capacity,
              config.num_attention_heads, config.num_key_value_heads,
              config.head_dim, stream, cached);
        }
        Gemm(weights.o, bfloat16_scratch.get(), attention_output.get(), tokens,
             config.hidden_size, config.num_attention_heads * config.head_dim);
        ResidualAddNormToBfloat16(attention_output.get(),
                                  weights.post_norm.values.get(), tokens,
                                  config.hidden_size, config.rms_norm_eps);
        FeedForward(weights.gate, weights.up, weights.down, tokens,
                    config.hidden_size, config.intermediate_size);
        // The next layer opens with an RMSNorm, so the trailing residual folds
        // into it; the last layer folds into the talker's final norm.
        ResidualAddNormToBfloat16(
            feed_forward_output.get(),
            layer + 1 < layers.size()
                ? layers[layer + 1].input_norm.values.get()
                : final_norm.values.get(),
            tokens, config.hidden_size, config.rms_norm_eps);
      }

      Gemm(codec_head, bfloat16_scratch.get(), logits.get(), 1,
           config.vocab_size, config.hidden_size);
      LaunchRoundBfloat16InPlace(logits.get(), config.vocab_size, stream);
      LaunchBfloat16ToFloat(bfloat16_scratch.get(), attention_output.get(),
                            config.hidden_size, stream);
    }

    do {
      if (programmed)
        LaunchTalkerHead(
            static_cast<const hip_bfloat16*>(talker_program.normalized()), 1);
      if (copy_hidden) {
        output->last_hidden.resize(config.hidden_size);
        RequireHip(
            hipMemcpyAsync(output->last_hidden.data(), attention_output.get(),
                           config.hidden_size * sizeof(float),
                           hipMemcpyDeviceToHost, stream),
            "hipMemcpyAsync talker hidden");
      }
      output->logits.resize(config.vocab_size);
      RequireHip(hipMemcpyAsync(output->logits.data(), logits.get(),
                                config.vocab_size * sizeof(float),
                                hipMemcpyDeviceToHost, stream),
                 "hipMemcpyAsync talker logits");
      RequireHip(hipStreamSynchronize(stream), "hipStreamSynchronize talker");
      RequireHip(hipGetLastError(), "Qwen3-TTS cached talker step");
    } while (programmed && talker_program.Continue(stream));
    *slot.cache_tokens = position + 1;
  }

  void PrepareCodeFrameEmbedding(std::span<const std::uint32_t> codes,
                                 std::span<const float> text_embedding) {
    const auto& talker = model.config.talker;
    if (codes.size() != talker.num_code_groups) {
      throw std::length_error("Qwen3-TTS codec frame group count is invalid");
    }
    RequireHip(hipMemcpyAsync(feed_forward_output.get(), text_embedding.data(),
                              talker.hidden_size * sizeof(float),
                              hipMemcpyHostToDevice, stream),
               "hipMemcpyAsync trailing text embedding");
    // One dispatch replaces a lookup per code group plus the summing pass. The
    // accumulation walks the groups in the same order, so the rounded row is
    // unchanged.
    RequireHip(hipMemcpyAsync(reference_code_ids.get(), codes.data(),
                              codes.size() * sizeof(std::uint32_t),
                              hipMemcpyHostToDevice, stream),
               "hipMemcpyAsync codec frame codes");
    LaunchBatchedCodecEmbeddingSum(
        codec_embedding_tables.get(), reference_code_ids.get(),
        feed_forward_output.get(), hidden.get(), 1, talker.num_code_groups,
        talker.hidden_size, stream);
  }

  void PrepareCodeFrameEmbeddingFromDeviceCodes(
      std::span<const float> text_embedding) {
    const auto& talker = model.config.talker;
    RequireHip(hipMemcpyAsync(feed_forward_output.get(), text_embedding.data(),
                              talker.hidden_size * sizeof(float),
                              hipMemcpyHostToDevice, stream),
               "hipMemcpyAsync trailing text embedding");
    LaunchBatchedCodecEmbeddingSum(
        codec_embedding_tables.get(), predictor_frame_codes.get(),
        feed_forward_output.get(), hidden.get(), 1, talker.num_code_groups,
        talker.hidden_size, stream);
  }

  std::vector<float> BuildReferenceCodecEmbeddings(
      std::span<const std::uint32_t> codes, std::size_t frames) {
    const auto& talker = model.config.talker;
    if (frames == 0 || frames > maximum_tokens ||
        codes.size() != frames * talker.num_code_groups) {
      throw std::length_error(
          "Qwen3-TTS reference codec embedding shape is invalid");
    }
    ReserveRows(frames);
    RequireHip(hipMemcpyAsync(reference_code_ids.get(), codes.data(),
                              codes.size() * sizeof(std::uint32_t),
                              hipMemcpyHostToDevice, stream),
               "hipMemcpyAsync reference codec codes");
    LaunchBatchedCodecEmbeddingSum(codec_embedding_tables.get(),
                                   reference_code_ids.get(), nullptr,
                                   hidden.get(), frames, talker.num_code_groups,
                                   talker.hidden_size, stream);
    std::vector<float> result(frames * talker.hidden_size);
    RequireHip(hipMemcpyAsync(result.data(), hidden.get(),
                              result.size() * sizeof(float),
                              hipMemcpyDeviceToHost, stream),
               "hipMemcpyAsync reference codec embeddings");
    RequireHip(hipStreamSynchronize(stream),
               "hipStreamSynchronize reference codec embeddings");
    RequireHip(hipGetLastError(), "Qwen3-TTS reference codec embeddings");
    return result;
  }

  static constexpr std::size_t kMaxCachedReferenceCodecs = 8;
  // Embeddings take 8 KiB a reference frame on 1.7B; cap the sum so a few
  // long references cannot pin unbounded host memory.
  static constexpr std::size_t kMaxCachedReferenceCodecBytes = 64UL << 20U;
  static constexpr std::size_t kMaxKvSnapshots = 4;
  static constexpr std::size_t kMaxSnapshotTokens = 256;
  static constexpr std::size_t kSnapshotShareThreshold = 12;

  struct ReferenceCodecCacheEntry {
    std::size_t frames{0};
    std::vector<std::uint32_t> codes;
    std::vector<float> embeddings;
  };

  struct KvPrefixSnapshot {
    std::vector<float> prompt_embeddings;
    std::size_t tokens{0};
    /// The order the prompt's projections were summed in.
    TiledGemmOrder order{};
    DeviceBuffer<std::uint16_t> key_bf16;
    DeviceBuffer<std::uint16_t> value_bf16;
    std::size_t exact_tokens{0};
    std::vector<float> exact_last_hidden;
    std::vector<float> exact_logits;
  };

  void EnsureStaticPromptEmbeddings() {
    if (!special_embeddings_cache.empty()) {
      return;
    }
    const auto& config = model.config;
    const auto& talker = config.talker;
    const std::array<std::uint32_t, 3> special_ids{config.tts_bos_token_id,
                                                   config.tts_eos_token_id,
                                                   config.tts_pad_token_id};
    // Fill all three or none: the guard above tests only the first.
    std::vector<float> special = ProjectText(special_ids);
    const std::array<std::uint32_t, 1> codec_pad{talker.codec_pad_id};
    std::vector<float> pad = LookupCodec(codec_pad);
    const std::array<std::uint32_t, 1> reference_bos{talker.codec_bos_id};
    std::vector<float> bos = LookupCodec(reference_bos);
    codec_pad_embedding_cache = std::move(pad);
    reference_bos_embedding_cache = std::move(bos);
    special_embeddings_cache = std::move(special);
  }

  const std::vector<float>& GetOrBuildReferenceCodecEmbeddings(
      std::span<const std::uint32_t> codes, std::size_t frames) {
    if (ReferenceCodecCacheEntry* hit =
            MruFind(reference_codec_cache, [&](const auto& entry) {
              return entry.frames == frames &&
                     std::ranges::equal(entry.codes, codes);
            })) {
      return hit->embeddings;
    }
    const auto& config = model.config;
    const auto& talker = config.talker;
    for (std::size_t frame_index = 0; frame_index < frames; ++frame_index) {
      const auto frame_codes = codes.subspan(
          frame_index * talker.num_code_groups, talker.num_code_groups);
      for (std::size_t group = 0; group < frame_codes.size(); ++group) {
        const std::uint32_t vocabulary =
            group == 0 ? talker.vocab_size : config.code_predictor.vocab_size;
        if (frame_codes[group] >= vocabulary) {
          throw std::out_of_range(
              "Qwen3-TTS reference codec token is out of range");
        }
      }
    }
    ReferenceCodecCacheEntry entry;
    entry.frames = frames;
    entry.codes.assign(codes.begin(), codes.end());
    entry.embeddings = BuildReferenceCodecEmbeddings(codes, frames);
    return MruInsert(reference_codec_cache, std::move(entry),
                     kMaxCachedReferenceCodecs, kMaxCachedReferenceCodecBytes,
                     [](const ReferenceCodecCacheEntry& cached) {
                       return (cached.codes.size() * sizeof(std::uint32_t)) +
                              (cached.embeddings.size() * sizeof(float));
                     })
        .embeddings;
  }

  struct PendingKvSnapshot {
    std::unique_ptr<KvPrefixSnapshot> target;
    DeviceBuffer<std::uint16_t> retired_key;
    DeviceBuffer<std::uint16_t> retired_value;
    std::size_t total_tokens{0};
    std::size_t snap_tokens{0};
  };

  PendingKvSnapshot QueueKvSnapshot(std::span<const float> prompt_embeddings,
                                    std::size_t tokens) {
    PendingKvSnapshot pending;
    const auto& config = model.config.talker;
    const std::size_t snap_tokens = std::min(tokens, kMaxSnapshotTokens);
    if (snap_tokens == 0) {
      return pending;
    }
    const std::size_t total_heads =
        static_cast<std::size_t>(config.num_hidden_layers) *
        config.num_key_value_heads;
    const std::size_t kv_elements = total_heads * snap_tokens * config.head_dim;
    const TiledGemmOrder order = TiledGemmSingles(tokens);

    // Reuse an existing slot that shares the same voice/instruction prefix so
    // repeated turns in one voice do not evict other voices.
    auto slot = kv_snapshots.end();
    std::size_t best_shared = kSnapshotShareThreshold - 1;
    for (auto it = kv_snapshots.begin(); it != kv_snapshots.end(); ++it) {
      if ((*it)->order != order) {
        continue;
      }
      const std::size_t shared = CommonPrefixRows(
          prompt_embeddings, snap_tokens, (*it)->prompt_embeddings,
          (*it)->tokens, config.hidden_size);
      if (shared > best_shared) {
        best_shared = shared;
        slot = it;
      }
    }
    if (slot != kv_snapshots.end() &&
        ((best_shared == snap_tokens && (*slot)->tokens == snap_tokens &&
          (tokens != snap_tokens || (*slot)->exact_tokens == tokens)) ||
         (best_shared >= kSnapshotShareThreshold &&
          (*slot)->tokens >= best_shared && tokens != snap_tokens))) {
      if (slot != kv_snapshots.begin()) {
        std::rotate(kv_snapshots.begin(), slot, slot + 1);
      }
      return pending;
    }
    if (slot != kv_snapshots.end() && best_shared >= kSnapshotShareThreshold &&
        (*slot)->tokens >= best_shared &&
        best_shared < std::min(snap_tokens, (*slot)->tokens)) {
      // Another utterance with the same voice/instruction prefix: the slot
      // already holds the shared prefix, so promote it without re-copying.
      if (slot != kv_snapshots.begin()) {
        std::rotate(kv_snapshots.begin(), slot, slot + 1);
      }
      return pending;
    }
    // Everything that can throw (host copy, device allocation) runs before the
    // snapshot list changes, so a failed store leaves the cache as it was and
    // the caller can drop the store without failing the request.
    const auto victim = slot != kv_snapshots.end()
                            ? slot
                            : (kv_snapshots.size() >= kMaxKvSnapshots
                                   ? std::prev(kv_snapshots.end())
                                   : kv_snapshots.end());
    std::vector<float> rows(
        prompt_embeddings.begin(),
        prompt_embeddings.begin() +
            static_cast<std::ptrdiff_t>(snap_tokens * config.hidden_size));
    const std::size_t alloc_tokens =
        std::min(kMaxSnapshotTokens, ((snap_tokens + 63) / 64) * 64);
    const std::size_t alloc_elements =
        total_heads * alloc_tokens * config.head_dim;
    DeviceBuffer<std::uint16_t> new_key;
    DeviceBuffer<std::uint16_t> new_value;
    const bool grow = victim == kv_snapshots.end() ||
                      (*victim)->key_bf16.size() < kv_elements;
    if (grow) {
      new_key.Reset(alloc_elements);
      new_value.Reset(alloc_elements);
    }
    auto target = victim != kv_snapshots.end()
                      ? std::move(*victim)
                      : std::make_unique<KvPrefixSnapshot>();
    if (victim != kv_snapshots.end()) {
      kv_snapshots.erase(victim);
    }
    pending.target = std::move(target);
    pending.target->prompt_embeddings = std::move(rows);
    pending.target->tokens = snap_tokens;
    pending.target->order = order;
    if (grow) {
      // The old buffers may still be read by this prefill's restore; they are
      // freed only after the stream synchronizes.
      pending.retired_key = std::move(pending.target->key_bf16);
      pending.retired_value = std::move(pending.target->value_bf16);
      pending.target->key_bf16 = std::move(new_key);
      pending.target->value_bf16 = std::move(new_value);
    }
    const SlotView primary = ActiveSlot(0);
    LaunchSaveKvPrefixBf16(
        primary.key_cache, primary.value_cache, pending.target->key_bf16.get(),
        pending.target->value_bf16.get(), total_heads, primary.capacity,
        snap_tokens, config.head_dim, stream);
    pending.total_tokens = tokens;
    pending.snap_tokens = snap_tokens;
    return pending;
  }

  void CommitKvSnapshot(PendingKvSnapshot pending,
                        const std::vector<float>& last_hidden,
                        const std::vector<float>& last_logits) {
    if (!pending.target) {
      return;
    }
    if (pending.total_tokens == pending.snap_tokens) {
      pending.target->exact_tokens = pending.total_tokens;
      pending.target->exact_last_hidden = last_hidden;
      pending.target->exact_logits = last_logits;
    } else {
      pending.target->exact_tokens = 0;
      pending.target->exact_last_hidden.clear();
      pending.target->exact_logits.clear();
    }
    kv_snapshots.insert(kv_snapshots.begin(), std::move(pending.target));
  }

  /// A prompt on its way through the talker. Its KV state goes to `slot`, and
  /// its rows follow those of the prompts packed before it.
  struct PackedPrompt {
    TalkerPrefillRequest* request;
    SlotView slot;
    /// Leading tokens whose KV state is in `snapshot`, or already in the slot.
    std::size_t cached_tokens{0};
    const KvPrefixSnapshot* snapshot{nullptr};
    std::size_t first_row{0};
    /// Tokens of the pass, from `cached_tokens` on.
    std::size_t rows{0};

    [[nodiscard]] std::size_t PrefilledTokens() const {
      return cached_tokens + rows;
    }
    [[nodiscard]] bool Finishes() const {
      return PrefilledTokens() == request->tokens;
    }
  };

  /// True when a row's result depends only on its prompt, not on the rows that
  /// share the pass.
  [[nodiscard]] bool CanPackPrompts() const {
    return tiled_weights.Contains(layers.front().q);
  }

  /// Finds the longest cached prefix of a prompt, which leaves out at least its
  /// last token.
  void FindPrefix(PackedPrompt& prompt) const {
    const TalkerPrefillRequest& request = *prompt.request;
    const std::size_t hidden_size = model.config.talker.hidden_size;
    const TiledGemmOrder order = TiledGemmSingles(request.tokens);
    const auto offer = [&](std::span<const float> embeddings,
                           std::size_t tokens,
                           const KvPrefixSnapshot* snapshot) {
      const std::size_t shared = ReusablePrefixRows(
          CommonPrefixRows(request.input_embeddings, request.tokens, embeddings,
                           tokens, hidden_size),
          request.tokens, 1);
      if (shared > prompt.cached_tokens) {
        prompt.cached_tokens = shared;
        prompt.snapshot = snapshot;
      }
    };
    if (request.slot == 0 && TiledGemmSingles(cached_kv_tokens) == order) {
      offer(cached_prompt_embeddings, cached_kv_tokens, nullptr);
    }
    for (const auto& snapshot : kv_snapshots) {
      if (snapshot->order == order) {
        offer(snapshot->prompt_embeddings, snapshot->tokens, snapshot.get());
      }
    }
  }

  /// Serves a prompt identical to a cached one.
  bool RestorePrompt(TalkerPrefillRequest& request) {
    const auto& config = model.config.talker;
    const std::size_t tokens = request.tokens;
    const std::size_t in_place =
        request.slot != 0
            ? 0
            : CommonPrefixRows(request.input_embeddings, tokens,
                               cached_prompt_embeddings, cached_kv_tokens,
                               config.hidden_size);
    if (in_place == tokens && cached_exact_tokens == tokens) {
      request.output->last_hidden = cached_exact_last_hidden;
      request.output->logits = cached_exact_logits;
      slots.front().cache_tokens = tokens;
      return true;
    }
    const auto found = std::find_if(
        kv_snapshots.begin(), kv_snapshots.end(),
        [&](const std::unique_ptr<KvPrefixSnapshot>& snapshot) {
          return snapshot->exact_tokens == tokens &&
                 CommonPrefixRows(request.input_embeddings, tokens,
                                  snapshot->prompt_embeddings, snapshot->tokens,
                                  config.hidden_size) == tokens;
        });
    if (found == kv_snapshots.end()) {
      return false;
    }
    const SlotView slot = EnsureSlot(request.slot, tokens);
    const std::size_t total_heads =
        static_cast<std::size_t>(config.num_hidden_layers) *
        config.num_key_value_heads;
    LaunchRestoreKvPrefixBf16(
        (*found)->key_bf16.get(), (*found)->value_bf16.get(), slot.key_cache,
        slot.value_cache, total_heads, slot.capacity, (*found)->tokens, tokens,
        config.head_dim, stream);
    RequireHip(hipStreamSynchronize(stream),
               "hipStreamSynchronize restore exact talker KV");
    RequireHip(hipGetLastError(), "Qwen3-TTS restore exact talker KV");
    std::rotate(kv_snapshots.begin(), found, found + 1);
    const KvPrefixSnapshot& snapshot = *kv_snapshots.front();
    request.output->last_hidden = snapshot.exact_last_hidden;
    request.output->logits = snapshot.exact_logits;
    *slot.cache_tokens = tokens;
    if (request.slot == 0) {
      cached_prompt_embeddings = snapshot.prompt_embeddings;
      cached_kv_tokens = tokens;
      cached_exact_tokens = tokens;
      cached_exact_last_hidden = snapshot.exact_last_hidden;
      cached_exact_logits = snapshot.exact_logits;
    }
    return true;
  }

  /// Runs all layers for short prompts at once, if there is a program for them.
  [[nodiscard]] bool LaunchPromptProgram(
      std::span<const PackedPrompt> prompts) {
    std::array<PromptSpan, kPromptProgramMaxSpans> spans{};
    if (prompts.size() > spans.size()) {
      return false;
    }
    std::ranges::transform(
        prompts, spans.begin(), [](const PackedPrompt& prompt) {
          return PromptSpan{
              .keys = prompt.slot.key_cache,
              .values = prompt.slot.value_cache,
              .capacity = static_cast<std::uint32_t>(prompt.slot.capacity),
              .position = static_cast<std::uint32_t>(prompt.cached_tokens),
              .tokens = static_cast<std::uint32_t>(prompt.rows)};
        });
    return prompt_program.Launch(
        hidden.get(), std::span(spans).first(prompts.size()), stream);
  }

  /// Runs the rows of prompts through one pass over the weights. A row sums its
  /// products in the order it has when its whole prompt runs alone.
  void RunPrompts(std::span<const PackedPrompt> prompts, bool capture_layer0,
                  bool keep_snapshot) {
    const auto& config = model.config.talker;
    const std::size_t hidden_size = config.hidden_size;
    const std::size_t query_width =
        static_cast<std::size_t>(config.num_attention_heads) * config.head_dim;
    const std::size_t kv_width =
        static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
    const std::size_t total_heads =
        static_cast<std::size_t>(config.num_hidden_layers) *
        config.num_key_value_heads;
    const std::size_t rows = prompts.back().first_row + prompts.back().rows;
    ReserveRows(rows);
    // The rows of short prompts, which sum differently, come first.
    std::size_t short_rows = 0;
    for (const PackedPrompt& prompt : prompts) {
      const TalkerPrefillRequest& request = *prompt.request;
      if (TiledGemmSingles(request.tokens) == TiledGemmOrder::kSinglesOfThree) {
        short_rows = prompt.first_row + prompt.rows;
      }
      *prompt.slot.cache_tokens = 0;
      if (request.slot == 0) {
        cached_kv_tokens = 0;
        cached_exact_tokens = 0;
      }
      if (prompt.snapshot != nullptr) {
        LaunchRestoreKvPrefixBf16(
            prompt.snapshot->key_bf16.get(), prompt.snapshot->value_bf16.get(),
            prompt.slot.key_cache, prompt.slot.value_cache, total_heads,
            prompt.slot.capacity, prompt.snapshot->tokens, prompt.cached_tokens,
            config.head_dim, stream);
      }
      const std::span<const float> embeddings =
          request.input_embeddings.subspan(prompt.cached_tokens * hidden_size,
                                           prompt.rows * hidden_size);
      RequireHip(hipMemcpyAsync(hidden.get() + (prompt.first_row * hidden_size),
                                embeddings.data(), embeddings.size_bytes(),
                                hipMemcpyHostToDevice, stream),
                 "hipMemcpyAsync prefill embeddings");
    }
    const auto project = [&](const void* weights, float* output,
                             std::size_t outputs, std::size_t inputs) {
      if (short_rows != 0) {
        Gemm(weights, bfloat16_scratch.get(), output, short_rows, outputs,
             inputs, TiledGemmOrder::kSinglesOfThree);
      }
      if (short_rows != rows) {
        Gemm(weights, bfloat16_scratch.get() + (short_rows * inputs),
             output + (short_rows * outputs), rows - short_rows, outputs,
             inputs, TiledGemmOrder::kSingles);
      }
    };

    const bool programmed =
        !capture_layer0 && short_rows == rows && LaunchPromptProgram(prompts);
    if (!programmed) {
      RmsNormToBfloat16(hidden.get(), layers.front().input_norm.values.get(),
                        rows, hidden_size, config.rms_norm_eps);
    }
    for (std::size_t layer = 0; !programmed && layer < layers.size(); ++layer) {
      const LayerWeights& weights = layers[layer];
      project(weights.q, q.get(), query_width, hidden_size);
      project(weights.k, k.get(), kv_width, hidden_size);
      project(weights.v, v.get(), kv_width, hidden_size);
      std::array<CausalSpan, kMaxCausalSpans> spans{};
      for (std::size_t index = 0; index < prompts.size(); ++index) {
        const PackedPrompt& prompt = prompts[index];
        float* const prompt_q = q.get() + (prompt.first_row * query_width);
        float* const prompt_k = k.get() + (prompt.first_row * kv_width);
        float* const prompt_v = v.get() + (prompt.first_row * kv_width);
        const bool cached = NormalizeRotateQkv(
            prompt_q, prompt_k, prompt_v, weights.q_norm.values.get(),
            weights.k_norm.values.get(), prompt.rows,
            config.num_attention_heads, config.num_key_value_heads,
            config.head_dim, static_cast<std::uint32_t>(prompt.cached_tokens),
            config.rope_theta, config.rms_norm_eps, prompt.slot.key_cache,
            prompt.slot.value_cache, layer, prompt.slot.capacity);
        if (!cached) {
          throw std::runtime_error(
              "Qwen3-TTS talker QK-norm/RoPE shape unsupported");
        }
        const std::size_t cache_offset =
            layer * kv_width * prompt.slot.capacity;
        spans[index] = {
            .keys = prompt.slot.key_cache + cache_offset,
            .values = prompt.slot.value_cache + cache_offset,
            .capacity = static_cast<std::uint32_t>(prompt.slot.capacity),
            .position = static_cast<std::uint32_t>(prompt.cached_tokens),
            .tokens = static_cast<std::uint32_t>(prompt.rows)};
      }
      if (!LaunchCausalAttention(q.get(), nullptr, bfloat16_scratch.get(),
                                 std::span(spans).first(prompts.size()),
                                 config.num_attention_heads,
                                 config.num_key_value_heads, config.head_dim,
                                 stream)) {
        for (const PackedPrompt& prompt : prompts) {
          LaunchBfloat16Attention(
              q.get() + (prompt.first_row * query_width), nullptr, nullptr,
              prompt.slot.key_cache, prompt.slot.value_cache,
              bfloat16_scratch.get() + (prompt.first_row * query_width), layer,
              prompt.cached_tokens, prompt.rows, prompt.slot.capacity,
              config.num_attention_heads, config.num_key_value_heads,
              config.head_dim, stream, /*cache_written=*/true);
        }
      }
      project(weights.o, attention_output.get(), hidden_size, query_width);
      ResidualAddNormToBfloat16(attention_output.get(),
                                weights.post_norm.values.get(), rows,
                                hidden_size, config.rms_norm_eps);
      project(weights.gate, gate.get(), config.intermediate_size, hidden_size);
      project(weights.up, up.get(), config.intermediate_size, hidden_size);
      LaunchBfloat16SwiGlu(gate.get(), up.get(), nullptr,
                           bfloat16_scratch.get(),
                           rows * config.intermediate_size, stream);
      project(weights.down, feed_forward_output.get(), hidden_size,
              config.intermediate_size);
      // The next layer opens with an RMSNorm, so the trailing residual folds
      // into it; the last layer folds into the talker's final norm.
      ResidualAddNormToBfloat16(feed_forward_output.get(),
                                layer + 1 < layers.size()
                                    ? layers[layer + 1].input_norm.values.get()
                                    : final_norm.values.get(),
                                rows, hidden_size, config.rms_norm_eps);
      if (capture_layer0 && layer == 0) {
        std::vector<float>& captured =
            prompts.front().request->output->layer0_output;
        captured.resize(rows * hidden_size);
        RequireHip(hipMemcpyAsync(captured.data(), hidden.get(),
                                  captured.size() * sizeof(float),
                                  hipMemcpyDeviceToHost, stream),
                   "hipMemcpyAsync layer0 output");
      }
    }

    const hip_bfloat16* const normalized =
        programmed
            ? static_cast<const hip_bfloat16*>(prompt_program.normalized())
            : bfloat16_scratch.get();
    PendingKvSnapshot pending_snapshot;
    do {
      for (std::size_t i = 0; i < prompts.size(); ++i) {
        if (!prompts[i].Finishes()) {
          continue;
        }
        const TalkerPrefillRequest& request = *prompts[i].request;
        const hip_bfloat16* last_hidden =
            normalized +
            ((prompts[i].first_row + prompts[i].rows - 1) * hidden_size);
        float* const prompt_logits = logits.get() + (i * config.vocab_size);
        float* const prompt_hidden = attention_output.get() + (i * hidden_size);
        Gemm(codec_head, last_hidden, prompt_logits, 1, config.vocab_size,
             hidden_size);
        LaunchRoundBfloat16InPlace(prompt_logits, config.vocab_size, stream);
        LaunchBfloat16ToFloat(last_hidden, prompt_hidden, hidden_size, stream);
        request.output->last_hidden.resize(hidden_size);
        request.output->logits.resize(config.vocab_size);
        RequireHip(hipMemcpyAsync(request.output->last_hidden.data(),
                                  prompt_hidden, hidden_size * sizeof(float),
                                  hipMemcpyDeviceToHost, stream),
                   "hipMemcpyAsync final hidden");
        RequireHip(hipMemcpyAsync(request.output->logits.data(), prompt_logits,
                                  config.vocab_size * sizeof(float),
                                  hipMemcpyDeviceToHost, stream),
                   "hipMemcpyAsync logits");
        if (keep_snapshot && request.slot == 0) {
          // A program that continues replaces the snapshot of its first launch.
          // The snapshot is an optimization: when it cannot be stored (for
          // example the allocation fails), the request still succeeds uncached.
          try {
            pending_snapshot =
                QueueKvSnapshot(request.input_embeddings, request.tokens);
          } catch (const std::exception&) {
            pending_snapshot = {};
          }
        }
      }
      RequireHip(hipStreamSynchronize(stream), "hipStreamSynchronize");
      RequireHip(hipGetLastError(), "Qwen3-TTS HIP prefill");
    } while (programmed && prompt_program.Continue(stream));
    for (const PackedPrompt& prompt : prompts) {
      const TalkerPrefillRequest& request = *prompt.request;
      *prompt.slot.cache_tokens = prompt.PrefilledTokens();
      if (request.slot != 0 || !prompt.Finishes()) {
        continue;
      }
      cached_prompt_embeddings.assign(request.input_embeddings.begin(),
                                      request.input_embeddings.end());
      cached_kv_tokens = request.tokens;
      cached_exact_tokens = request.tokens;
      cached_exact_last_hidden = request.output->last_hidden;
      cached_exact_logits = request.output->logits;
      CommitKvSnapshot(std::move(pending_snapshot), request.output->last_hidden,
                       request.output->logits);
    }
  }

  [[nodiscard]] bool CanUseFastPredictor() const {
    const auto& predictor = model.config.code_predictor;
    return projected_codec_embedding.size() != 0 &&
           projected_predictor_embeddings.size() + 1 >=
               predictor_heads.size() &&
           predictor.vocab_size != 0 && predictor.vocab_size <= 2048;
  }

  gufo::hip::LoadCount* count{nullptr};
  LoadResult model;
  std::size_t maximum_tokens;
  std::vector<float> cached_prompt_embeddings;
  std::size_t cached_kv_tokens{0};
  std::size_t cached_exact_tokens{0};
  std::vector<float> cached_exact_last_hidden;
  std::vector<float> cached_exact_logits;
  std::vector<std::unique_ptr<KvPrefixSnapshot>> kv_snapshots;
  std::vector<float> special_embeddings_cache;
  std::vector<float> codec_pad_embedding_cache;
  std::vector<float> reference_bos_embedding_cache;
  std::vector<ReferenceCodecCacheEntry> reference_codec_cache;
  DeviceRegion main_weights;
  std::vector<LayerWeights> layers;
  std::vector<PredictorLayerWeights> predictor_layers;
  DeviceNorm final_norm;
  DeviceNorm predictor_norm;
  const void* codec_head{nullptr};
  const void* codec_embedding{nullptr};
  const void* text_embedding{nullptr};
  const void* text_projection_fc1{nullptr};
  const void* text_projection_fc1_bias{nullptr};
  const void* text_projection_fc2{nullptr};
  const void* text_projection_fc2_bias{nullptr};
  const void* predictor_projection{nullptr};
  const void* predictor_projection_bias{nullptr};
  std::vector<const void*> predictor_embeddings;
  std::vector<const void*> predictor_heads;
  PackedWeights packed_weights;
  TiledWeights tiled_weights;
  DeviceBuffer<hip_bfloat16> projected_codec_embedding;
  std::vector<DeviceBuffer<hip_bfloat16>> projected_predictor_embeddings;
  DecodeProgram talker_program;
  PromptProgram prompt_program;
  PredictorProgram predictor_program;
  hipStream_t stream{nullptr};
  hipblasHandle_t blas{nullptr};
  // Rows of the pass scratch below.
  std::size_t scratch_rows{0};
  DeviceBuffer<float> hidden;
  DeviceBuffer<float> normalized;
  DeviceBuffer<float> q;
  DeviceBuffer<float> k;
  DeviceBuffer<float> v;
  DeviceBuffer<float> attention_output;
  DeviceBuffer<float> gate;
  DeviceBuffer<float> up;
  DeviceBuffer<float> feed_forward_output;
  DeviceBuffer<hip_bfloat16> bfloat16_scratch;
  DeviceBuffer<float> logits;
  DeviceBuffer<hip_bfloat16> predictor_head_inputs;
  DeviceBuffer<std::uint32_t> batch_token_ids;
  DeviceBuffer<std::uint32_t> prompt_ids;
  DeviceBuffer<std::uint32_t> reference_code_ids;
  DeviceBuffer<const void*> codec_embedding_tables;
  DeviceBuffer<std::uint32_t> predictor_token;
  DeviceBuffer<std::uint32_t> predictor_frame_codes;
  DeviceBuffer<double> predictor_uniforms;
  DeviceBuffer<PredictorSampleParams> predictor_sample_params;
  DeviceBuffer<std::uint32_t> predictor_nonfinite;
  PredictorSampleParams cached_predictor_params{};
  bool predictor_params_uploaded{false};
  std::vector<double> predictor_uniforms_host;
  std::array<Slot, TalkerHipRuntime::kMaxBatchSlots> slots;
  std::vector<float> batch_host_scratch;
  std::vector<std::uint32_t> batch_code_scratch;
  std::mt19937* sampling_rng{nullptr};
  std::size_t predictor_top_k{50};
  float predictor_temperature{0.9F};
  float predictor_top_p{1.0F};
  // Reused across the sixteen sampling steps of every frame so that decode does
  // not allocate per step.
  std::vector<float> predictor_logit_scratch;
  std::vector<TokenScore> candidate_scratch;
  std::vector<std::uint8_t> generated_first_code_flags;
};

TalkerHipRuntime::TalkerHipRuntime(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

TalkerHipRuntime::~TalkerHipRuntime() = default;

std::unique_ptr<TalkerHipRuntime> TalkerHipRuntime::Create(
    const std::string& model_root, std::size_t maximum_tokens,
    std::string* error) {
  if (maximum_tokens == 0) {
    SetError(error, "Qwen3-TTS maximum token count must be positive");
    return nullptr;
  }
  try {
    LoadResult model = LoadModelDirectory(model_root);
    if (!model.ok) {
      SetError(error, std::move(model.error));
      return nullptr;
    }
    auto impl = std::make_unique<Impl>(std::move(model), maximum_tokens);
    return std::unique_ptr<TalkerHipRuntime>(
        new TalkerHipRuntime(std::move(impl)));
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return nullptr;
  }
}

bool TalkerHipRuntime::Count(const std::string& model_root,
                             std::size_t maximum_tokens,
                             gufo::hip::LoadCount& count) {
  LoadResult loaded = LoadModelDirectory(model_root);
  if (!loaded.ok) {
    return false;
  }
  const Impl planned(std::move(loaded), maximum_tokens, &count);
  return true;
}

bool TalkerHipRuntime::Prefill(std::span<const float> input_embeddings,
                               std::size_t tokens, TalkerPrefillOutput* output,
                               std::string* error) {
  return PrefillOne({.input_embeddings = input_embeddings,
                     .tokens = tokens,
                     .output = output},
                    /*capture_layer0=*/true, /*reuse_prompts=*/false, error);
}

bool TalkerHipRuntime::PrefillOne(TalkerPrefillRequest request,
                                  bool capture_layer0, bool reuse_prompts,
                                  std::string* error) {
  PrefillRequests(std::span(&request, 1), capture_layer0, reuse_prompts,
                  request.tokens, [](std::size_t) { return true; });
  if (!request.ok) {
    SetError(error, std::move(request.error));
  }
  return request.ok;
}

std::size_t TalkerHipRuntime::PrefillRequests(
    std::span<TalkerPrefillRequest> requests, bool capture_layer0,
    bool reuse_prompts, std::size_t part_rows,
    const std::function<bool(std::size_t)>& may_run) {
  const auto& config = impl_->model.config.talker;
  std::vector<Impl::PackedPrompt> queued;
  queued.reserve(requests.size());
  for (TalkerPrefillRequest& request : requests) {
    request.ok = false;
    if (request.output == nullptr) {
      request.error = "Qwen3-TTS prefill output must not be null";
      continue;
    }
    *request.output = {};
    if (request.tokens == 0 || request.tokens > impl_->maximum_tokens ||
        request.input_embeddings.size() !=
            request.tokens * config.hidden_size) {
      request.error = "Qwen3-TTS prefill embedding shape is invalid";
      continue;
    }
    try {
      if (request.prefilled == 0 && reuse_prompts &&
          impl_->RestorePrompt(request)) {
        request.ok = true;
        continue;
      }
      queued.push_back({.request = &request,
                        .slot = impl_->EnsureSlot(request.slot, request.tokens),
                        .cached_tokens = request.prefilled});
    } catch (const std::exception& exception) {
      (void)hipStreamSynchronize(impl_->stream);
      (void)hipGetLastError();
      request.error = exception.what();
      *request.output = {};
    }
  }
  // Whoever has the least left goes first. `RunPrompts` wants the short prompts
  // in front.
  std::ranges::stable_sort(queued, {}, [](const Impl::PackedPrompt& prompt) {
    return std::pair(TiledGemmSingles(prompt.request->tokens) !=
                         TiledGemmOrder::kSinglesOfThree,
                     prompt.request->tokens - prompt.cached_tokens);
  });

  const bool can_pack = impl_->CanPackPrompts();
  if (!can_pack) {
    part_rows = std::numeric_limits<std::size_t>::max();
  }
  // The prompts that finish run together, or else a part of the next one.
  std::size_t total_rows = 0;
  std::size_t runs = 0;
  for (Impl::PackedPrompt& prompt : queued) {
    if (reuse_prompts && can_pack && prompt.cached_tokens == 0) {
      impl_->FindPrefix(prompt);
    }
    prompt.rows =
        std::min(prompt.request->tokens - prompt.cached_tokens, part_rows);
    if (runs != 0 && !prompt.Finishes()) {
      break;
    }
    total_rows += prompt.rows;
    ++runs;
    if (!prompt.Finishes()) {
      break;
    }
  }
  if (total_rows == 0 || !may_run(total_rows)) {
    return 0;
  }
  queued.erase(queued.begin() + static_cast<std::ptrdiff_t>(runs),
               queued.end());
  for (std::size_t begin = 0; begin < queued.size();) {
    std::size_t end = begin;
    std::size_t rows = 0;
    do {
      queued[end].first_row = rows;
      rows += queued[end++].rows;
    } while (can_pack && end < queued.size() &&
             rows + queued[end].request->tokens <= impl_->maximum_tokens);
    const auto prompts = std::span(queued).subspan(begin, end - begin);
    begin = end;
    std::string failure;
    try {
      impl_->RunPrompts(prompts, capture_layer0, reuse_prompts);
    } catch (const std::exception& exception) {
      (void)hipStreamSynchronize(impl_->stream);
      (void)hipGetLastError();
      failure = exception.what();
    }
    for (const Impl::PackedPrompt& prompt : prompts) {
      TalkerPrefillRequest& request = *prompt.request;
      request.prefilled = prompt.PrefilledTokens();
      request.ok = failure.empty() && prompt.Finishes();
      if (!failure.empty()) {
        request.error = failure;
        *request.output = {};
      }
    }
  }
  return total_rows;
}

bool TalkerHipRuntime::BuildCustomVoicePrompt(
    std::span<const std::uint32_t> input_ids,
    std::span<const std::uint32_t> instruction_ids, std::string_view speaker,
    std::string_view language, CustomVoicePromptOutput* output,
    std::string* error, bool dual_track, bool end_of_text) {
  return BuildConditionedPrompt(input_ids, instruction_ids, speaker, language,
                                true, dual_track, end_of_text, output, error);
}

bool TalkerHipRuntime::BuildVoiceDesignPrompt(
    std::span<const std::uint32_t> input_ids,
    std::span<const std::uint32_t> instruction_ids, std::string_view language,
    TalkerPromptOutput* output, std::string* error, bool dual_track,
    bool end_of_text) {
  return BuildConditionedPrompt(input_ids, instruction_ids, {}, language, false,
                                dual_track, end_of_text, output, error);
}

bool TalkerHipRuntime::BuildConditionedPrompt(
    std::span<const std::uint32_t> input_ids,
    std::span<const std::uint32_t> instruction_ids, std::string_view speaker,
    std::string_view language, bool include_speaker, bool dual_track,
    bool end_of_text, TalkerPromptOutput* output, std::string* error) {
  if (output == nullptr) {
    SetError(error, "Qwen3-TTS prompt output must not be null");
    return false;
  }
  *output = {};
  const auto& config = impl_->model.config;
  const auto& talker = config.talker;
  if (input_ids.size() < 8) {
    SetError(error, "Qwen3-TTS assistant prompt is too short");
    return false;
  }
  try {
    std::string normalized_language = AsciiLower(language);
    if (normalized_language.empty()) {
      normalized_language = "auto";
    }

    std::optional<std::uint32_t> speaker_token;
    if (include_speaker) {
      const std::string normalized_speaker = AsciiLower(speaker);
      const auto speaker_id = talker.spk_id.find(normalized_speaker);
      if (speaker_id == talker.spk_id.end()) {
        throw std::invalid_argument("unsupported Qwen3-TTS speaker: " +
                                    std::string(speaker));
      }
      speaker_token = speaker_id->second;
      if (normalized_language == "chinese" || normalized_language == "auto") {
        const auto dialect = talker.spk_dialect.find(normalized_speaker);
        if (dialect != talker.spk_dialect.end() &&
            dialect->second.has_value()) {
          normalized_language = *dialect->second;
        }
      }
    }

    std::vector<std::uint32_t> codec_ids;
    if (normalized_language == "auto") {
      codec_ids = {talker.codec_nothink_id, talker.codec_think_bos_id,
                   talker.codec_think_eos_id};
    } else {
      const auto language_id =
          talker.codec_language_id.find(normalized_language);
      if (language_id == talker.codec_language_id.end()) {
        throw std::invalid_argument("unsupported Qwen3-TTS language: " +
                                    std::string(language));
      }
      codec_ids = {talker.codec_think_id, talker.codec_think_bos_id,
                   language_id->second, talker.codec_think_eos_id};
    }
    if (speaker_token.has_value()) {
      codec_ids.push_back(*speaker_token);
    }
    codec_ids.push_back(talker.codec_pad_id);
    codec_ids.push_back(talker.codec_bos_id);

    impl_->EnsureStaticPromptEmbeddings();
    const std::vector<float>& special = impl_->special_embeddings_cache;
    const std::size_t hidden = talker.hidden_size;
    const std::span<const float> tts_bos(special.data(), hidden);
    const std::span<const float> tts_eos(special.data() + hidden, hidden);
    const std::span<const float> tts_pad(special.data() + (2 * hidden), hidden);

    std::vector<float> instruction;
    if (!instruction_ids.empty()) {
      instruction = impl_->ProjectText(instruction_ids);
    }
    const std::vector<float> role = impl_->ProjectText(input_ids.first(3));
    const std::vector<float> codec = impl_->LookupCodec(codec_ids);
    const auto text_ids = input_ids.subspan(3, input_ids.size() - 8);
    const std::vector<float> text = impl_->ProjectText(text_ids);
    const std::vector<float>& codec_pad_embedding =
        impl_->codec_pad_embedding_cache;
    const NonIclPromptInput prompt_input{
        .hidden_size = hidden,
        .instruction = instruction,
        .role = role,
        .codec = codec,
        .text = text,
        .tts_bos = tts_bos,
        .tts_eos = tts_eos,
        .tts_pad = tts_pad,
        .codec_pad = codec_pad_embedding,
    };
    if (!(dual_track ? BuildNonIclDualTrackPrompt(prompt_input, end_of_text,
                                                  output, error)
                     : BuildNonIclPrompt(prompt_input, output, error))) {
      return false;
    }
    if (output->tokens == 0 || output->tokens > impl_->maximum_tokens) {
      throw std::length_error("Qwen3-TTS prompt exceeds runtime capacity");
    }
    return true;
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    *output = {};
    return false;
  }
}

bool TalkerHipRuntime::BuildVoiceClonePrompt(const VoiceClonePromptInput& input,
                                             TalkerPromptOutput* output,
                                             std::string* error) {
  if (output == nullptr) {
    SetError(error, "Qwen3-TTS prompt output must not be null");
    return false;
  }
  *output = {};
  const auto& config = impl_->model.config;
  const auto& talker = config.talker;
  if (input.input_ids.size() < 8) {
    SetError(error, "Qwen3-TTS assistant prompt is too short");
    return false;
  }
  if (input.speaker_embedding.size() != talker.hidden_size) {
    SetError(error, "Qwen3-TTS speaker embedding shape is invalid");
    return false;
  }
  if (input.icl_mode &&
      (input.reference_ids.size() < 5 || input.reference_frames == 0 ||
       input.reference_codes.size() !=
           input.reference_frames * talker.num_code_groups)) {
    SetError(error, "Qwen3-TTS reference prompt is invalid");
    return false;
  }
  try {
    std::string normalized_language = AsciiLower(input.language);
    if (normalized_language.empty()) {
      normalized_language = "auto";
    }
    std::vector<std::uint32_t> codec_ids;
    if (normalized_language == "auto") {
      codec_ids = {talker.codec_nothink_id, talker.codec_think_bos_id,
                   talker.codec_think_eos_id};
    } else {
      const auto language_id =
          talker.codec_language_id.find(normalized_language);
      if (language_id == talker.codec_language_id.end()) {
        throw std::invalid_argument("unsupported Qwen3-TTS language: " +
                                    std::string(input.language));
      }
      codec_ids = {talker.codec_think_id, talker.codec_think_bos_id,
                   language_id->second, talker.codec_think_eos_id};
    }

    impl_->EnsureStaticPromptEmbeddings();
    const std::vector<float>& special = impl_->special_embeddings_cache;
    const std::size_t hidden = talker.hidden_size;
    const std::span<const float> tts_bos(special.data(), hidden);
    const std::span<const float> tts_eos(special.data() + hidden, hidden);
    const std::span<const float> tts_pad(special.data() + (2 * hidden), hidden);
    const std::vector<float> role =
        impl_->ProjectText(input.input_ids.first(3));

    std::vector<float> codec = impl_->LookupCodec(codec_ids);
    codec.insert(codec.end(), input.speaker_embedding.begin(),
                 input.speaker_embedding.end());
    const std::array<std::uint32_t, 2> codec_suffix{talker.codec_pad_id,
                                                    talker.codec_bos_id};
    const std::vector<float> suffix = impl_->LookupCodec(codec_suffix);
    codec.insert(codec.end(), suffix.begin(), suffix.end());

    const auto target_ids =
        input.input_ids.subspan(3, input.input_ids.size() - 8);
    if (!input.icl_mode) {
      const std::vector<float> text = impl_->ProjectText(target_ids);
      const std::vector<float>& codec_pad_embedding =
          impl_->codec_pad_embedding_cache;
      const NonIclPromptInput prompt_input{
          .hidden_size = hidden,
          .instruction = {},
          .role = role,
          .codec = codec,
          .text = text,
          .tts_bos = tts_bos,
          .tts_eos = tts_eos,
          .tts_pad = tts_pad,
          .codec_pad = codec_pad_embedding,
      };
      if (!(input.dual_track
                ? BuildNonIclDualTrackPrompt(prompt_input, input.end_of_text,
                                             output, error)
                : BuildNonIclPrompt(prompt_input, output, error))) {
        return false;
      }
    } else {
      const auto reference_text_ids =
          input.reference_ids.subspan(3, input.reference_ids.size() - 5);
      std::vector<std::uint32_t> combined_ids(reference_text_ids.begin(),
                                              reference_text_ids.end());
      combined_ids.insert(combined_ids.end(), target_ids.begin(),
                          target_ids.end());
      const std::vector<float> combined_text = impl_->ProjectText(combined_ids);

      std::vector<float> reference_codec = impl_->reference_bos_embedding_cache;
      const std::vector<float>& frame_embeddings =
          impl_->GetOrBuildReferenceCodecEmbeddings(input.reference_codes,
                                                    input.reference_frames);
      reference_codec.insert(reference_codec.end(), frame_embeddings.begin(),
                             frame_embeddings.end());
      const IclPromptInput prompt_input{
          .hidden_size = hidden,
          .role = role,
          .codec = codec,
          .combined_text = combined_text,
          .reference_codec = reference_codec,
          .tts_bos = tts_bos,
          .tts_eos = tts_eos,
          .tts_pad = tts_pad,
      };
      if (!BuildIclPrompt(prompt_input, output, error)) {
        return false;
      }
    }
    if (output->tokens == 0 || output->tokens > impl_->maximum_tokens) {
      throw std::length_error("Qwen3-TTS prompt exceeds runtime capacity");
    }
    return true;
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    *output = {};
    return false;
  }
}

bool TalkerHipRuntime::ProjectTextTokens(
    std::span<const std::uint32_t> token_ids, std::vector<float>* embeddings,
    std::string* error) {
  if (embeddings == nullptr) {
    SetError(error, "Qwen3-TTS text projection output must not be null");
    return false;
  }
  embeddings->clear();
  try {
    *embeddings = impl_->ProjectText(token_ids);
    return true;
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    embeddings->clear();
    return false;
  }
}

bool TalkerHipRuntime::PredictCodeFrame(std::span<const float> talker_hidden,
                                        std::uint32_t first_code,
                                        std::vector<std::uint32_t>* codes,
                                        std::string* error) {
  if (codes == nullptr) {
    SetError(error, "Qwen3-TTS codec output must not be null");
    return false;
  }
  CodePredictorOutput output;
  if (!PredictFrame(talker_hidden, first_code, &output, false, error)) {
    codes->clear();
    return false;
  }
  *codes = std::move(output.codes);
  return true;
}

bool TalkerHipRuntime::PredictCodeFrameTrace(
    std::span<const float> talker_hidden, std::uint32_t first_code,
    CodePredictorOutput* output, std::string* error,
    std::span<const std::uint32_t> reference_codes) {
  return PredictFrame(talker_hidden, first_code, output, true, error,
                      reference_codes);
}

bool TalkerHipRuntime::PredictFrame(
    std::span<const float> talker_hidden, std::uint32_t first_code,
    CodePredictorOutput* output, bool collect_logits, std::string* error,
    std::span<const std::uint32_t> reference_codes) {
  if (output == nullptr) {
    SetError(error, "Qwen3-TTS predictor output must not be null");
    return false;
  }
  *output = {};
  const auto& talker = impl_->model.config.talker;
  const auto& predictor = impl_->model.config.code_predictor;
  if (talker_hidden.size() != talker.hidden_size) {
    SetError(error, "Qwen3-TTS talker hidden shape is invalid");
    return false;
  }
  if (first_code >= talker.vocab_size) {
    SetError(error, "Qwen3-TTS first codec token is out of range");
    return false;
  }
  if (!reference_codes.empty() &&
      (reference_codes.size() != talker.num_code_groups ||
       reference_codes.front() != first_code ||
       std::any_of(reference_codes.begin() + 1, reference_codes.end(),
                   [&](std::uint32_t token) {
                     return token >= predictor.vocab_size;
                   }))) {
    SetError(error, "Qwen3-TTS predictor reference history is invalid");
    return false;
  }
  try {
    if (!collect_logits && reference_codes.empty() &&
        impl_->CanUseFastPredictor()) {
      impl_->RunPredictorFastFrame(talker_hidden, /*copy_talker_hidden=*/true,
                                   first_code, &output->codes);
      if (output->codes.size() != talker.num_code_groups) {
        throw std::runtime_error(
            "Qwen3-TTS code predictor output shape mismatch");
      }
      return true;
    }
    // Every frame starts at position zero. Its two prefix rows and each later
    // codec row overwrite K/V before attention can see them.
    RequireHip(
        hipMemcpyAsync(impl_->attention_output.get(), talker_hidden.data(),
                       talker.hidden_size * sizeof(float),
                       hipMemcpyHostToDevice, impl_->stream),
        "hipMemcpyAsync predictor talker hidden");
    gufo::hip::LaunchEmbeddingLookup(
        impl_->codec_embedding, core::GgmlType::kBF16, first_code,
        impl_->attention_output.get() + talker.hidden_size, talker.hidden_size,
        impl_->stream);
    impl_->ProjectPredictorInput(impl_->attention_output.get(), 2);
    if (collect_logits) {
      output->projected_input.resize(2 * predictor.hidden_size);
      RequireHip(
          hipMemcpyAsync(output->projected_input.data(), impl_->hidden.get(),
                         output->projected_input.size() * sizeof(float),
                         hipMemcpyDeviceToHost, impl_->stream),
          "hipMemcpyAsync predictor projected input");
      RequireHip(hipStreamSynchronize(impl_->stream),
                 "hipStreamSynchronize predictor input trace");
    }

    output->codes.reserve(talker.num_code_groups);
    output->codes.push_back(first_code);
    std::vector<float> head_logits;
    // Generation only needs the codes, so the per-head logit rows are copied
    // out for the trace entry point alone.
    std::vector<float>* trace = collect_logits ? &head_logits : nullptr;
    if (collect_logits) {
      output->logits.reserve((talker.num_code_groups - 1) *
                             predictor.vocab_size);
    }
    std::uint32_t code = impl_->RunPredictor(2, 0, 0, trace);
    if (collect_logits) {
      output->logits.insert(output->logits.end(), head_logits.begin(),
                            head_logits.end());
    }
    output->codes.push_back(code);
    for (std::size_t head = 1; head < impl_->predictor_heads.size(); ++head) {
      gufo::hip::LaunchEmbeddingLookup(
          impl_->predictor_embeddings[head - 1], core::GgmlType::kBF16,
          reference_codes.empty() ? code : reference_codes[head],
          impl_->attention_output.get(), talker.hidden_size, impl_->stream);
      impl_->ProjectPredictorInput(impl_->attention_output.get(), 1);
      code = impl_->RunPredictor(1, static_cast<std::uint32_t>(head + 1), head,
                                 trace);
      if (collect_logits) {
        output->logits.insert(output->logits.end(), head_logits.begin(),
                              head_logits.end());
      }
      output->codes.push_back(code);
    }
    if (output->codes.size() != talker.num_code_groups ||
        (collect_logits &&
         output->logits.size() !=
             (talker.num_code_groups - 1) * predictor.vocab_size)) {
      throw std::runtime_error(
          "Qwen3-TTS code predictor output shape mismatch");
    }
    return true;
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    *output = {};
    return false;
  }
}

bool TalkerHipRuntime::DecodeCodeFrame(std::span<const std::uint32_t> codes,
                                       std::span<const float> text_embedding,
                                       TalkerPrefillOutput* output,
                                       std::string* error) {
  if (output == nullptr) {
    SetError(error, "Qwen3-TTS talker output must not be null");
    return false;
  }
  *output = {};
  const auto& talker = impl_->model.config.talker;
  if (codes.size() != talker.num_code_groups ||
      text_embedding.size() != talker.hidden_size) {
    SetError(error, "Qwen3-TTS codec frame shape is invalid");
    return false;
  }
  try {
    for (std::size_t group = 0; group < codes.size(); ++group) {
      const std::uint32_t code = codes[group];
      const std::uint32_t vocabulary =
          group == 0 ? talker.vocab_size
                     : impl_->model.config.code_predictor.vocab_size;
      if (code >= vocabulary) {
        throw std::out_of_range("Qwen3-TTS codec token is out of range");
      }
    }
    impl_->PrepareCodeFrameEmbedding(codes, text_embedding);
    impl_->RunTalkerToken(output);
    return true;
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    *output = {};
    return false;
  }
}

bool TalkerHipRuntime::BuildCodeFrameEmbedding(
    std::span<const std::uint32_t> codes, std::span<const float> text_embedding,
    std::vector<float>* embedding, std::string* error) {
  if (embedding == nullptr) {
    SetError(error, "Qwen3-TTS frame embedding output must not be null");
    return false;
  }
  embedding->clear();
  const auto& talker = impl_->model.config.talker;
  if (codes.size() != talker.num_code_groups ||
      text_embedding.size() != talker.hidden_size) {
    SetError(error, "Qwen3-TTS codec frame shape is invalid");
    return false;
  }
  try {
    for (std::size_t group = 0; group < codes.size(); ++group) {
      const std::uint32_t vocabulary =
          group == 0 ? talker.vocab_size
                     : impl_->model.config.code_predictor.vocab_size;
      if (codes[group] >= vocabulary) {
        throw std::out_of_range("Qwen3-TTS codec token is out of range");
      }
    }
    impl_->PrepareCodeFrameEmbedding(codes, text_embedding);
    embedding->resize(talker.hidden_size);
    RequireHip(hipMemcpyAsync(embedding->data(), impl_->hidden.get(),
                              talker.hidden_size * sizeof(float),
                              hipMemcpyDeviceToHost, impl_->stream),
               "hipMemcpyAsync frame embedding");
    RequireHip(hipStreamSynchronize(impl_->stream),
               "hipStreamSynchronize frame embedding");
    RequireHip(hipGetLastError(), "Qwen3-TTS frame embedding");
    return true;
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    embedding->clear();
    return false;
  }
}

bool TalkerHipRuntime::GenerateGreedy(const CustomVoicePromptOutput& prompt,
                                      std::size_t maximum_new_tokens,
                                      TalkerGenerationOutput* output,
                                      std::string* error) {
  SamplingOptions sampling;
  sampling.sample = false;
  sampling.predictor_sample = false;
  return Generate(prompt, maximum_new_tokens, sampling, output, error);
}

bool TalkerHipRuntime::Generate(const CustomVoicePromptOutput& prompt,
                                std::size_t maximum_new_tokens,
                                const SamplingOptions& sampling,
                                TalkerGenerationOutput* output,
                                std::string* error) {
  return Generate(prompt, maximum_new_tokens, sampling, {}, output, error);
}

bool TalkerHipRuntime::Generate(
    const CustomVoicePromptOutput& prompt, std::size_t maximum_new_tokens,
    const SamplingOptions& sampling, const CancellationCheck& is_cancelled,
    TalkerGenerationOutput* output, std::string* error,
    const std::function<bool(const TalkerGenerationOutput&)>& on_codes) {
  if (output == nullptr) {
    SetError(error, "Qwen3-TTS generation output must not be null");
    return false;
  }
  *output = {};
  const auto& config = impl_->model.config.talker;
  if (prompt.tokens == 0 ||
      prompt.embeddings.size() != prompt.tokens * config.hidden_size ||
      prompt.tts_pad.size() != config.hidden_size ||
      prompt.trailing_text.empty() ||
      prompt.trailing_text.size() % config.hidden_size != 0 ||
      maximum_new_tokens == 0) {
    SetError(error, "Qwen3-TTS generation prompt is invalid");
    return false;
  }
  if (!ValidSamplingOptions(sampling)) {
    SetError(error, "Qwen3-TTS sampling options are invalid");
    return false;
  }
  std::mt19937 random(sampling.seed);
  impl_->sampling_rng = sampling.predictor_sample ? &random : nullptr;
  impl_->predictor_top_k = sampling.predictor_top_k;
  impl_->predictor_temperature = sampling.predictor_temperature;
  impl_->predictor_top_p = sampling.predictor_top_p;
  struct PredictorSamplingReset {
    Impl* impl;
    ~PredictorSamplingReset() { impl->sampling_rng = nullptr; }
  };
  const PredictorSamplingReset reset{impl_.get()};
  try {
    const auto cancelled = [&] {
      if (!is_cancelled || !is_cancelled()) {
        return false;
      }
      SetError(error, "Qwen3-TTS native generation cancelled");
      *output = {};
      return true;
    };
    if (cancelled()) {
      return false;
    }
    TalkerPrefillOutput current;
    if (!PrefillOne({.input_embeddings = prompt.embeddings,
                     .tokens = prompt.tokens,
                     .output = &current},
                    /*capture_layer0=*/false, /*reuse_prompts=*/true, error)) {
      return false;
    }
    output->code_groups = config.num_code_groups;
    output->codes.reserve(maximum_new_tokens * config.num_code_groups);
    std::vector<std::uint8_t>& generated_first_codes =
        impl_->generated_first_code_flags;
    generated_first_codes.assign(config.vocab_size, 0);
    const std::size_t trailing_rows =
        prompt.trailing_text.size() / config.hidden_size;
    const bool fast_predictor = impl_->CanUseFastPredictor();
    std::vector<std::uint32_t> frame;
    for (std::size_t step = 0; step < maximum_new_tokens; ++step) {
      if (cancelled()) {
        return false;
      }
      const std::uint32_t first_code = SelectMainCode(
          current.logits, generated_first_codes, step,
          config.codec_eos_token_id, sampling,
          sampling.sample ? &random : nullptr, &impl_->candidate_scratch);
      if (first_code == config.codec_eos_token_id) {
        break;
      }
      generated_first_codes[first_code] = 1;
      if (fast_predictor) {
        impl_->RunPredictorFastFrame(
            step == 0 ? std::span<const float>(current.last_hidden)
                      : std::span<const float>{},
            /*copy_talker_hidden=*/step == 0, first_code, &frame);
      } else if (!PredictCodeFrame(current.last_hidden, first_code, &frame,
                                   error)) {
        return false;
      }
      output->codes.insert(output->codes.end(), frame.begin(), frame.end());
      ++output->frames;
      if (on_codes && !on_codes(*output)) {
        SetError(error, "Qwen3-TTS audio stream cancelled or failed");
        *output = {};
        return false;
      }
      if (step + 1 == maximum_new_tokens) {
        break;
      }
      const std::span<const float> text_embedding =
          step < trailing_rows
              ? std::span<const float>(
                    prompt.trailing_text.data() + (step * config.hidden_size),
                    config.hidden_size)
              : std::span<const float>(prompt.tts_pad);
      TalkerPrefillOutput next;
      if (fast_predictor) {
        impl_->PrepareCodeFrameEmbeddingFromDeviceCodes(text_embedding);
        impl_->RunTalkerToken(&next, /*copy_hidden=*/false);
      } else if (!DecodeCodeFrame(frame, text_embedding, &next, error)) {
        return false;
      }
      current = std::move(next);
    }
    return true;
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    *output = {};
    return false;
  }
}

std::size_t TalkerHipRuntime::TalkerVocabSize() const noexcept {
  return impl_->model.config.talker.vocab_size;
}

std::size_t TalkerHipRuntime::TalkerHiddenSize() const noexcept {
  return impl_->model.config.talker.hidden_size;
}

std::size_t TalkerHipRuntime::TalkerCodeGroups() const noexcept {
  return impl_->model.config.talker.num_code_groups;
}

std::uint32_t TalkerHipRuntime::TalkerEosTokenId() const noexcept {
  return impl_->model.config.talker.codec_eos_token_id;
}

std::uint32_t TalkerHipRuntime::SelectMainToken(
    std::span<const float> logits,
    std::span<const std::uint8_t> generated_first_codes, std::size_t step,
    const SamplingOptions& sampling, std::mt19937* rng) {
  return SelectMainCode(logits, generated_first_codes, step,
                        impl_->model.config.talker.codec_eos_token_id, sampling,
                        sampling.sample ? rng : nullptr,
                        &impl_->candidate_scratch);
}

void TalkerHipRuntime::ReleaseExtraSlots() {
  const auto extra = std::span(impl_->slots).subspan(1);
  if (std::ranges::all_of(extra, [](const Impl::Slot& slot) {
        return slot.predictor_key_cache.get() == nullptr;
      })) {
    return;
  }
  (void)hipStreamSynchronize(impl_->stream);
  for (Impl::Slot& slot : extra) {
    slot = {};
  }
}

std::size_t TalkerHipRuntime::PrefillSlots(
    std::span<TalkerPrefillRequest> requests,
    const std::function<bool(std::size_t)>& may_run) {
  // A request that comes meanwhile waits for a part only.
  constexpr std::size_t kPartRows = 256;
  return PrefillRequests(requests, /*capture_layer0=*/false,
                         /*reuse_prompts=*/true, kPartRows, may_run);
}

bool TalkerHipRuntime::PredictCodeFramesBatch(
    std::span<const std::size_t> slots,
    std::span<const std::span<const float>> talker_hiddens,
    std::span<const std::uint32_t> first_codes,
    std::span<const SamplingOptions> samplings,
    std::span<std::mt19937* const> rngs,
    std::vector<std::vector<std::uint32_t>>* frames_out, std::string* error) {
  if (frames_out == nullptr || slots.empty() || slots.size() > kMaxBatchSlots ||
      talker_hiddens.size() != slots.size() ||
      first_codes.size() != slots.size() || samplings.size() != slots.size() ||
      rngs.size() != slots.size()) {
    SetError(error, "Qwen3-TTS batched predictor arguments are invalid");
    return false;
  }
  const std::size_t batch = slots.size();
  // Exact zero-overhead C=1 fast path for slot 0.
  if (batch == 1 && slots[0] == 0) {
    impl_->sampling_rng = samplings[0].predictor_sample ? rngs[0] : nullptr;
    impl_->predictor_top_k = samplings[0].predictor_top_k;
    impl_->predictor_temperature = samplings[0].predictor_temperature;
    impl_->predictor_top_p = samplings[0].predictor_top_p;
    struct Reset {
      Impl* impl;
      ~Reset() { impl->sampling_rng = nullptr; }
    } reset{impl_.get()};
    frames_out->resize(1);
    return PredictCodeFrame(talker_hiddens[0], first_codes[0],
                            &(*frames_out)[0], error);
  }
  if (2 * batch > impl_->maximum_tokens) {
    SetError(error,
             "Qwen3-TTS batched predictor exceeds scratch token capacity");
    return false;
  }

  const auto& talker = impl_->model.config.talker;
  const auto& predictor = impl_->model.config.code_predictor;
  const std::size_t pred_context = talker.num_code_groups;
  std::array<bool, kMaxBatchSlots> seen_slots{};
  for (std::size_t b = 0; b < batch; ++b) {
    if (slots[b] >= kMaxBatchSlots || seen_slots[slots[b]]) {
      SetError(error, "Qwen3-TTS batched predictor slot ids are invalid");
      return false;
    }
    seen_slots[slots[b]] = true;
    if (talker_hiddens[b].size() != talker.hidden_size ||
        first_codes[b] >= talker.vocab_size) {
      SetError(error, "Qwen3-TTS batched predictor input shape is invalid");
      return false;
    }
  }

  try {
    BatchedSlotAttentionArgs slot_args{};
    slot_args.slots = static_cast<std::uint32_t>(batch);
    for (std::size_t b = 0; b < batch; ++b) {
      const auto sv = impl_->ActiveSlot(slots[b]);
      slot_args.key_caches[b] = sv.predictor_key_cache;
      slot_args.value_caches[b] = sv.predictor_value_cache;
      slot_args.capacities[b] = static_cast<std::uint32_t>(pred_context);
    }

    frames_out->assign(batch, {});
    for (std::size_t b = 0; b < batch; ++b) {
      (*frames_out)[b].reserve(talker.num_code_groups);
      (*frames_out)[b].push_back(first_codes[b]);
    }

    auto sample_batch_logits = [&](std::size_t head_idx) {
      const std::size_t vocab = predictor.vocab_size;
      const std::size_t total_logits = batch * vocab;
      impl_->predictor_logit_scratch.resize(total_logits);
      RequireHip(
          hipMemcpyAsync(impl_->predictor_logit_scratch.data(),
                         impl_->logits.get(), total_logits * sizeof(float),
                         hipMemcpyDeviceToHost, impl_->stream),
          "hipMemcpyAsync batched predictor logits");
      RequireHip(hipStreamSynchronize(impl_->stream),
                 "hipStreamSynchronize batched predictor");
      RequireHip(hipGetLastError(), "Qwen3-TTS batched predictor step");
      impl_->batch_code_scratch.resize(batch);
      for (std::size_t b = 0; b < batch; ++b) {
        const float* row = impl_->predictor_logit_scratch.data() + (b * vocab);
        std::uint32_t chosen = 0;
        if (samplings[b].predictor_sample && rngs[b] != nullptr) {
          impl_->candidate_scratch.clear();
          impl_->candidate_scratch.reserve(vocab);
          for (std::uint32_t token = 0; token < vocab; ++token) {
            impl_->candidate_scratch.push_back({token, row[token]});
          }
          chosen = SampleCodec(impl_->candidate_scratch,
                               samplings[b].predictor_top_k,
                               samplings[b].predictor_top_p,
                               samplings[b].predictor_temperature, rngs[b]);
        } else {
          float best = -std::numeric_limits<float>::infinity();
          bool found = false;
          for (std::uint32_t token = 0; token < vocab; ++token) {
            const float value = row[token];
            if (!std::isfinite(value)) {
              throw std::runtime_error(
                  "Qwen3-TTS batched predictor produced non-finite logit");
            }
            if (!found || value > best) {
              best = value;
              chosen = token;
              found = true;
            }
          }
        }
        impl_->batch_code_scratch[b] = chosen;
        (*frames_out)[b].push_back(chosen);
      }
      (void)head_idx;
    };

    auto run_predictor_layers = [&](std::size_t total_rows) {
      impl_->RmsNormToBfloat16(
          impl_->hidden.get(),
          impl_->predictor_layers.front().input_norm.values.get(), total_rows,
          predictor.hidden_size, predictor.rms_norm_eps);
      for (std::size_t layer = 0; layer < impl_->predictor_layers.size();
           ++layer) {
        const PredictorLayerWeights& weights = impl_->predictor_layers[layer];
        const std::array<Bfloat16GemvGroup, 3> qkv{{
            {weights.q, impl_->q.get(),
             predictor.num_attention_heads * predictor.head_dim},
            {weights.k, impl_->k.get(),
             predictor.num_key_value_heads * predictor.head_dim},
            {weights.v, impl_->v.get(),
             predictor.num_key_value_heads * predictor.head_dim},
        }};
        impl_->GemvGroupedDecode(qkv, impl_->bfloat16_scratch.get(), total_rows,
                                 predictor.hidden_size);
        if (!LaunchBfloat16QkNormRoPEBatched(
                impl_->q.get(), impl_->k.get(), impl_->v.get(),
                weights.q_norm.values.get(), weights.k_norm.values.get(),
                slot_args, predictor.num_attention_heads,
                predictor.num_key_value_heads, predictor.head_dim,
                predictor.rope_theta, predictor.rms_norm_eps,
                static_cast<std::uint32_t>(layer), impl_->stream)) {
          throw std::runtime_error(
              "Qwen3-TTS batched predictor QK-norm/RoPE shape unsupported");
        }
        LaunchBfloat16AttentionBatched(
            impl_->q.get(), impl_->bfloat16_scratch.get(), slot_args, layer,
            predictor.num_attention_heads, predictor.num_key_value_heads,
            predictor.head_dim, impl_->stream);
        impl_->GemvDecode(weights.o, impl_->bfloat16_scratch.get(),
                          impl_->attention_output.get(), total_rows,
                          predictor.hidden_size,
                          predictor.num_attention_heads * predictor.head_dim);
        impl_->ResidualAddNormToBfloat16(
            impl_->attention_output.get(), weights.post_norm.values.get(),
            total_rows, predictor.hidden_size, predictor.rms_norm_eps);
        impl_->FeedForwardDecode(weights.gate, weights.up, weights.down,
                                 total_rows, predictor.hidden_size,
                                 predictor.intermediate_size);
        impl_->ResidualAddNormToBfloat16(
            impl_->feed_forward_output.get(),
            layer + 1 < impl_->predictor_layers.size()
                ? impl_->predictor_layers[layer + 1].input_norm.values.get()
                : impl_->predictor_norm.values.get(),
            total_rows, predictor.hidden_size, predictor.rms_norm_eps);
      }
    };

    // Fast zero-sync GPU-sampled path using precomputed projected predictor
    // embedding tables: avoids 14 mid-frame host syncs, 15 predictor input
    // projections on steps 1..14, and all host-side codec sorting.
    if (impl_->CanUseFastPredictor()) {
      const std::size_t code_groups = talker.num_code_groups;
      const std::size_t num_heads = impl_->predictor_heads.size();
      const std::size_t vocab = predictor.vocab_size;

      std::array<PredictorSampleParams, kMaxBatchSlots> params_host{};
      impl_->predictor_uniforms_host.assign(batch * num_heads, 0.0);
      impl_->batch_code_scratch.assign(batch * code_groups, 0U);
      impl_->batch_host_scratch.resize(batch * talker.hidden_size);
      for (std::size_t b = 0; b < batch; ++b) {
        const bool do_sample =
            samplings[b].predictor_sample && rngs[b] != nullptr;
        params_host[b] = PredictorSampleParams{
            .top_k = static_cast<std::uint32_t>(samplings[b].predictor_top_k),
            .top_p = samplings[b].predictor_top_p,
            .temperature = samplings[b].predictor_temperature,
            .sample = do_sample ? 1U : 0U,
        };
        impl_->batch_code_scratch[b * code_groups] = first_codes[b];
        if (do_sample) {
          for (std::size_t head = 0; head < num_heads; ++head) {
            impl_->predictor_uniforms_host[(b * num_heads) + head] =
                std::generate_canonical<double,
                                        std::numeric_limits<double>::digits>(
                    *rngs[b]);
          }
        }
        std::copy(talker_hiddens[b].begin(), talker_hiddens[b].end(),
                  impl_->batch_host_scratch.begin() +
                      static_cast<std::ptrdiff_t>(b * talker.hidden_size));
      }
      impl_->predictor_params_uploaded = false;
      RequireHip(
          hipMemcpyAsync(impl_->attention_output.get(),
                         impl_->batch_host_scratch.data(),
                         impl_->batch_host_scratch.size() * sizeof(float),
                         hipMemcpyHostToDevice, impl_->stream),
          "hipMemcpyAsync batched predictor hiddens");
      RequireHip(hipMemcpyAsync(
                     impl_->predictor_frame_codes.get(),
                     impl_->batch_code_scratch.data(),
                     impl_->batch_code_scratch.size() * sizeof(std::uint32_t),
                     hipMemcpyHostToDevice, impl_->stream),
                 "hipMemcpyAsync batched predictor frame codes");
      RequireHip(hipMemcpyAsync(impl_->predictor_sample_params.get(),
                                params_host.data(),
                                batch * sizeof(PredictorSampleParams),
                                hipMemcpyHostToDevice, impl_->stream),
                 "hipMemcpyAsync batched predictor sample params");
      RequireHip(
          hipMemcpyAsync(impl_->predictor_uniforms.get(),
                         impl_->predictor_uniforms_host.data(),
                         impl_->predictor_uniforms_host.size() * sizeof(double),
                         hipMemcpyHostToDevice, impl_->stream),
          "hipMemcpyAsync batched predictor uniforms");
      RequireHip(hipMemsetAsync(impl_->predictor_nonfinite.get(), 0,
                                sizeof(std::uint32_t), impl_->stream),
                 "hipMemsetAsync batched predictor nonfinite");

      const bool programmed = static_cast<bool>(impl_->predictor_program);
      if (programmed) {
        float* const input = impl_->predictor_program.input();
        impl_->ProjectPredictorInputTo(impl_->attention_output.get(), input,
                                       batch);
        LaunchBatchedProjectedPredictorLookupIndirect(
            impl_->projected_codec_embedding.get(),
            impl_->predictor_frame_codes.get(), code_groups, 0,
            talker.vocab_size,
            input + (PredictorProgram::Rows(batch) * predictor.hidden_size), 1,
            0, batch, predictor.hidden_size, impl_->stream);
        impl_->predictor_program.Launch(batch, impl_->stream);
      } else {
        // Step 0: project only the B talker hidden rows, scatter to even rows,
        // and gather precomputed projected first-code embeddings into odd rows.
        impl_->ProjectPredictorInputTo(impl_->attention_output.get(),
                                       impl_->normalized.get(), batch);
        LaunchScatterStridedFloatRows(impl_->normalized.get(),
                                      impl_->hidden.get(), batch, 2, 0,
                                      predictor.hidden_size, impl_->stream);
        LaunchBatchedProjectedPredictorLookupIndirect(
            impl_->projected_codec_embedding.get(),
            impl_->predictor_frame_codes.get(), code_groups, 0,
            talker.vocab_size, impl_->hidden.get(), 2, 1, batch,
            predictor.hidden_size, impl_->stream);
        slot_args.tokens_per_slot = 2;
        for (std::size_t b = 0; b < batch; ++b) {
          slot_args.positions[b] = 0;
        }
        run_predictor_layers(2 * batch);
        LaunchGatherStridedBfloat16Rows(
            impl_->bfloat16_scratch.get(), impl_->predictor_head_inputs.get(),
            batch, 2, 1, predictor.hidden_size, impl_->stream);
        impl_->GemvDecode(
            impl_->predictor_heads[0], impl_->predictor_head_inputs.get(),
            impl_->logits.get(), batch, vocab, predictor.hidden_size);
        for (std::size_t b = 0; b < batch; ++b) {
          if (!LaunchSamplePredictorToken(
                  impl_->logits.get() + (b * vocab),
                  static_cast<std::uint32_t>(vocab), /*round_bfloat16=*/true,
                  impl_->predictor_sample_params.get() + b,
                  impl_->predictor_uniforms.get() + (b * num_heads),
                  impl_->predictor_frame_codes.get() + (b * code_groups) + 1,
                  impl_->predictor_nonfinite.get(), impl_->stream)) {
            throw std::runtime_error(
                "Qwen3-TTS batched GPU predictor sampler failed");
          }
        }

        // Steps 1..14: lookup precomputed projected embeddings indirectly and
        // sample on device with zero intermediate host synchronization.
        slot_args.tokens_per_slot = 1;
        for (std::size_t head = 1; head < num_heads; ++head) {
          LaunchBatchedProjectedPredictorLookupIndirect(
              impl_->projected_predictor_embeddings[head - 1].get(),
              impl_->predictor_frame_codes.get(), code_groups, head,
              static_cast<std::uint32_t>(vocab), impl_->hidden.get(), 1, 0,
              batch, predictor.hidden_size, impl_->stream);
          for (std::size_t b = 0; b < batch; ++b) {
            slot_args.positions[b] = static_cast<std::uint32_t>(head + 1);
          }
          run_predictor_layers(batch);
          impl_->GemvDecode(impl_->predictor_heads[head],
                            impl_->bfloat16_scratch.get(), impl_->logits.get(),
                            batch, vocab, predictor.hidden_size);
          for (std::size_t b = 0; b < batch; ++b) {
            if (!LaunchSamplePredictorToken(
                    impl_->logits.get() + (b * vocab),
                    static_cast<std::uint32_t>(vocab), /*round_bfloat16=*/true,
                    impl_->predictor_sample_params.get() + b,
                    impl_->predictor_uniforms.get() + (b * num_heads) + head,
                    impl_->predictor_frame_codes.get() + (b * code_groups) +
                        head + 1,
                    impl_->predictor_nonfinite.get(), impl_->stream)) {
              throw std::runtime_error(
                  "Qwen3-TTS batched GPU predictor sampler failed");
            }
          }
        }
      }

      std::uint32_t nonfinite = 0;
      do {
        RequireHip(hipMemcpyAsync(
                       impl_->batch_code_scratch.data(),
                       impl_->predictor_frame_codes.get(),
                       impl_->batch_code_scratch.size() * sizeof(std::uint32_t),
                       hipMemcpyDeviceToHost, impl_->stream),
                   "hipMemcpyAsync batched predictor codes out");
        RequireHip(hipMemcpyAsync(&nonfinite, impl_->predictor_nonfinite.get(),
                                  sizeof(nonfinite), hipMemcpyDeviceToHost,
                                  impl_->stream),
                   "hipMemcpyAsync batched predictor nonfinite");
        RequireHip(hipStreamSynchronize(impl_->stream),
                   "hipStreamSynchronize batched fast predictor");
        RequireHip(hipGetLastError(), "Qwen3-TTS batched fast code predictor");
      } while (programmed && impl_->predictor_program.Continue(impl_->stream));
      if (nonfinite != 0) {
        throw std::runtime_error(
            "Qwen3-TTS batched predictor produced non-finite logit");
      }
      for (std::size_t b = 0; b < batch; ++b) {
        const std::uint32_t* base =
            impl_->batch_code_scratch.data() + (b * code_groups);
        for (std::size_t group = 1; group < code_groups; ++group) {
          if (base[group] >= vocab) {
            throw std::out_of_range(
                "Qwen3-TTS batched predictor sampled out-of-range code");
          }
        }
        (*frames_out)[b].assign(base, base + code_groups);
      }
      return true;
    }

    // Step 0: 2 tokens per slot ([talker_hidden, first_code_embedding]) at pos
    // 0.
    RequireHip(hipMemcpyAsync(impl_->batch_token_ids.get(), first_codes.data(),
                              batch * sizeof(std::uint32_t),
                              hipMemcpyHostToDevice, impl_->stream),
               "hipMemcpyAsync batched first codes");
    LaunchBatchedBfloat16EmbeddingLookup(
        impl_->codec_embedding, impl_->batch_token_ids.get(), impl_->gate.get(),
        batch, talker.hidden_size, impl_->stream);
    for (std::size_t b = 0; b < batch; ++b) {
      RequireHip(
          hipMemcpyAsync(
              impl_->attention_output.get() + ((2 * b) * talker.hidden_size),
              talker_hiddens[b].data(), talker.hidden_size * sizeof(float),
              hipMemcpyHostToDevice, impl_->stream),
          "hipMemcpyAsync batched talker hidden");
      RequireHip(hipMemcpyAsync(impl_->attention_output.get() +
                                    (((2 * b) + 1) * talker.hidden_size),
                                impl_->gate.get() + (b * talker.hidden_size),
                                talker.hidden_size * sizeof(float),
                                hipMemcpyDeviceToDevice, impl_->stream),
                 "hipMemcpyAsync batched first code embed");
    }
    impl_->ProjectPredictorInput(impl_->attention_output.get(), 2 * batch);
    slot_args.tokens_per_slot = 2;
    for (std::size_t b = 0; b < batch; ++b) {
      slot_args.positions[b] = 0;
    }
    run_predictor_layers(2 * batch);
    LaunchGatherStridedBfloat16Rows(impl_->bfloat16_scratch.get(),
                                    impl_->predictor_head_inputs.get(), batch,
                                    2, 1, predictor.hidden_size, impl_->stream);
    impl_->GemvDecode(impl_->predictor_heads[0],
                      impl_->predictor_head_inputs.get(), impl_->logits.get(),
                      batch, predictor.vocab_size, predictor.hidden_size);
    LaunchRoundBfloat16InPlace(impl_->logits.get(),
                               batch * predictor.vocab_size, impl_->stream);
    sample_batch_logits(0);

    // Steps 1..14: 1 token per slot at pos = head + 1.
    slot_args.tokens_per_slot = 1;
    for (std::size_t head = 1; head < impl_->predictor_heads.size(); ++head) {
      RequireHip(hipMemcpyAsync(impl_->batch_token_ids.get(),
                                impl_->batch_code_scratch.data(),
                                batch * sizeof(std::uint32_t),
                                hipMemcpyHostToDevice, impl_->stream),
                 "hipMemcpyAsync batched predictor prev codes");
      LaunchBatchedBfloat16EmbeddingLookup(
          impl_->predictor_embeddings[head - 1], impl_->batch_token_ids.get(),
          impl_->attention_output.get(), batch, talker.hidden_size,
          impl_->stream);
      impl_->ProjectPredictorInput(impl_->attention_output.get(), batch);
      for (std::size_t b = 0; b < batch; ++b) {
        slot_args.positions[b] = static_cast<std::uint32_t>(head + 1);
      }
      run_predictor_layers(batch);
      impl_->GemvDecode(impl_->predictor_heads[head],
                        impl_->bfloat16_scratch.get(), impl_->logits.get(),
                        batch, predictor.vocab_size, predictor.hidden_size);
      LaunchRoundBfloat16InPlace(impl_->logits.get(),
                                 batch * predictor.vocab_size, impl_->stream);
      sample_batch_logits(head);
    }
    return true;
  } catch (const std::exception& exception) {
    (void)hipStreamSynchronize(impl_->stream);
    (void)hipGetLastError();
    SetError(error, exception.what());
    frames_out->clear();
    return false;
  }
}

bool TalkerHipRuntime::DecodeCodeFramesBatch(
    std::span<const std::size_t> slots,
    std::span<const std::span<const std::uint32_t>> frames,
    std::span<const std::span<const float>> text_embeddings,
    std::vector<TalkerPrefillOutput>* outputs, std::string* error,
    const std::function<void()>& meanwhile) {
  if (meanwhile) {
    meanwhile();
  }
  if (outputs == nullptr || slots.empty() || slots.size() > kMaxBatchSlots ||
      frames.size() != slots.size() || text_embeddings.size() != slots.size()) {
    SetError(error, "Qwen3-TTS batched decode arguments are invalid");
    return false;
  }
  const std::size_t batch = slots.size();
  if (batch == 1 && slots[0] == 0) {
    outputs->resize(1);
    return DecodeCodeFrame(frames[0], text_embeddings[0], &(*outputs)[0],
                           error);
  }
  const auto& config = impl_->model.config.talker;
  const auto& predictor = impl_->model.config.code_predictor;
  std::array<bool, kMaxBatchSlots> seen_slots{};
  for (std::size_t b = 0; b < batch; ++b) {
    if (slots[b] >= kMaxBatchSlots || seen_slots[slots[b]]) {
      SetError(error, "Qwen3-TTS batched decode slot ids are invalid");
      return false;
    }
    seen_slots[slots[b]] = true;
    if (frames[b].size() != config.num_code_groups ||
        text_embeddings[b].size() != config.hidden_size) {
      SetError(error, "Qwen3-TTS batched decode frame shape is invalid");
      return false;
    }
    for (std::size_t group = 0; group < frames[b].size(); ++group) {
      const std::uint32_t vocabulary =
          group == 0 ? config.vocab_size : predictor.vocab_size;
      if (frames[b][group] >= vocabulary) {
        SetError(error, "Qwen3-TTS codec token is out of range");
        return false;
      }
    }
  }
  try {
    BatchedSlotAttentionArgs slot_args{};
    slot_args.slots = static_cast<std::uint32_t>(batch);
    slot_args.tokens_per_slot = 1;
    std::array<std::size_t*, kMaxBatchSlots> slot_positions{};
    for (std::size_t b = 0; b < batch; ++b) {
      auto sv = impl_->ActiveSlot(slots[b]);
      if (*sv.cache_tokens == 0 || *sv.cache_tokens >= impl_->maximum_tokens) {
        throw std::length_error(
            "Qwen3-TTS batched talker slot cache position is invalid");
      }
      if (*sv.cache_tokens >= sv.capacity) {
        sv = impl_->GrowSlotForDecode(slots[b], *sv.cache_tokens + 1);
      }
      slot_args.key_caches[b] = sv.key_cache;
      slot_args.value_caches[b] = sv.value_cache;
      slot_args.positions[b] = static_cast<std::uint32_t>(*sv.cache_tokens);
      slot_args.capacities[b] = static_cast<std::uint32_t>(sv.capacity);
      slot_positions[b] = sv.cache_tokens;
    }

    impl_->batch_code_scratch.resize(batch * config.num_code_groups);
    impl_->batch_host_scratch.resize(batch * config.hidden_size);
    for (std::size_t b = 0; b < batch; ++b) {
      std::copy(frames[b].begin(), frames[b].end(),
                impl_->batch_code_scratch.begin() +
                    static_cast<std::ptrdiff_t>(b * config.num_code_groups));
      std::copy(text_embeddings[b].begin(), text_embeddings[b].end(),
                impl_->batch_host_scratch.begin() +
                    static_cast<std::ptrdiff_t>(b * config.hidden_size));
    }
    RequireHip(
        hipMemcpyAsync(impl_->reference_code_ids.get(),
                       impl_->batch_code_scratch.data(),
                       impl_->batch_code_scratch.size() * sizeof(std::uint32_t),
                       hipMemcpyHostToDevice, impl_->stream),
        "hipMemcpyAsync batched talker codes");
    RequireHip(hipMemcpyAsync(impl_->feed_forward_output.get(),
                              impl_->batch_host_scratch.data(),
                              impl_->batch_host_scratch.size() * sizeof(float),
                              hipMemcpyHostToDevice, impl_->stream),
               "hipMemcpyAsync batched talker text embeddings");
    LaunchBatchedCodecEmbeddingSum(
        impl_->codec_embedding_tables.get(), impl_->reference_code_ids.get(),
        impl_->feed_forward_output.get(), impl_->hidden.get(), batch,
        config.num_code_groups, config.hidden_size, impl_->stream,
        /*per_frame_text=*/true);

    std::array<DecodeRow, kMaxBatchSlots> rows{};
    for (std::size_t b = 0; b < batch; ++b) {
      rows[b] = {.keys = slot_args.key_caches[b],
                 .values = slot_args.value_caches[b],
                 .capacity = slot_args.capacities[b],
                 .position = slot_args.positions[b]};
    }
    const bool programmed = impl_->talker_program.Launch(
        impl_->hidden.get(), std::span(rows).first(batch), impl_->stream);
    if (!programmed) {
      impl_->RmsNormToBfloat16(impl_->hidden.get(),
                               impl_->layers.front().input_norm.values.get(),
                               batch, config.hidden_size, config.rms_norm_eps);
    }
    for (std::size_t layer = 0; !programmed && layer < impl_->layers.size();
         ++layer) {
      const LayerWeights& weights = impl_->layers[layer];
      const std::array<Bfloat16GemvGroup, 3> qkv{{
          {weights.q, impl_->q.get(),
           config.num_attention_heads * config.head_dim},
          {weights.k, impl_->k.get(),
           config.num_key_value_heads * config.head_dim},
          {weights.v, impl_->v.get(),
           config.num_key_value_heads * config.head_dim},
      }};
      impl_->GemvGroupedDecode(qkv, impl_->bfloat16_scratch.get(), batch,
                               config.hidden_size);
      if (!LaunchBfloat16QkNormRoPEBatched(
              impl_->q.get(), impl_->k.get(), impl_->v.get(),
              weights.q_norm.values.get(), weights.k_norm.values.get(),
              slot_args, config.num_attention_heads, config.num_key_value_heads,
              config.head_dim, config.rope_theta, config.rms_norm_eps,
              static_cast<std::uint32_t>(layer), impl_->stream)) {
        throw std::runtime_error(
            "Qwen3-TTS batched talker QK-norm/RoPE shape unsupported");
      }
      std::array<CausalSpan, kMaxCausalSpans> spans{};
      for (std::size_t b = 0; b < batch; ++b) {
        const std::size_t cache_offset =
            layer * static_cast<std::size_t>(config.num_key_value_heads) *
            slot_args.capacities[b] * config.head_dim;
        spans[b] = {.keys = slot_args.key_caches[b] + cache_offset,
                    .values = slot_args.value_caches[b] + cache_offset,
                    .capacity = slot_args.capacities[b],
                    .position = slot_args.positions[b],
                    .tokens = 1};
      }
      if (!LaunchCausalAttention(
              impl_->q.get(), nullptr, impl_->bfloat16_scratch.get(),
              std::span(spans).first(batch), config.num_attention_heads,
              config.num_key_value_heads, config.head_dim, impl_->stream)) {
        LaunchBfloat16AttentionBatched(
            impl_->q.get(), impl_->bfloat16_scratch.get(), slot_args, layer,
            config.num_attention_heads, config.num_key_value_heads,
            config.head_dim, impl_->stream);
      }
      impl_->GemvDecode(weights.o, impl_->bfloat16_scratch.get(),
                        impl_->attention_output.get(), batch,
                        config.hidden_size,
                        config.num_attention_heads * config.head_dim);
      impl_->ResidualAddNormToBfloat16(impl_->attention_output.get(),
                                       weights.post_norm.values.get(), batch,
                                       config.hidden_size, config.rms_norm_eps);
      impl_->FeedForwardDecode(weights.gate, weights.up, weights.down, batch,
                               config.hidden_size, config.intermediate_size);
      impl_->ResidualAddNormToBfloat16(
          impl_->feed_forward_output.get(),
          layer + 1 < impl_->layers.size()
              ? impl_->layers[layer + 1].input_norm.values.get()
              : impl_->final_norm.values.get(),
          batch, config.hidden_size, config.rms_norm_eps);
    }

    do {
      impl_->LaunchTalkerHead(programmed
                                  ? static_cast<const hip_bfloat16*>(
                                        impl_->talker_program.normalized())
                                  : impl_->bfloat16_scratch.get(),
                              batch);

      impl_->batch_host_scratch.resize(batch * config.hidden_size);
      impl_->predictor_logit_scratch.resize(batch * config.vocab_size);
      RequireHip(hipMemcpyAsync(impl_->batch_host_scratch.data(),
                                impl_->attention_output.get(),
                                batch * config.hidden_size * sizeof(float),
                                hipMemcpyDeviceToHost, impl_->stream),
                 "hipMemcpyAsync batched talker hidden");
      RequireHip(hipMemcpyAsync(impl_->predictor_logit_scratch.data(),
                                impl_->logits.get(),
                                batch * config.vocab_size * sizeof(float),
                                hipMemcpyDeviceToHost, impl_->stream),
                 "hipMemcpyAsync batched talker logits");
      RequireHip(hipStreamSynchronize(impl_->stream),
                 "hipStreamSynchronize batched talker");
      RequireHip(hipGetLastError(), "Qwen3-TTS batched talker step");
    } while (programmed && impl_->talker_program.Continue(impl_->stream));

    outputs->resize(batch);
    for (std::size_t b = 0; b < batch; ++b) {
      auto& out = (*outputs)[b];
      out.last_hidden.assign(
          impl_->batch_host_scratch.begin() +
              static_cast<std::ptrdiff_t>(b * config.hidden_size),
          impl_->batch_host_scratch.begin() +
              static_cast<std::ptrdiff_t>((b + 1) * config.hidden_size));
      out.logits.assign(
          impl_->predictor_logit_scratch.begin() +
              static_cast<std::ptrdiff_t>(b * config.vocab_size),
          impl_->predictor_logit_scratch.begin() +
              static_cast<std::ptrdiff_t>((b + 1) * config.vocab_size));
      ++(*slot_positions[b]);
    }
    return true;
  } catch (const std::exception& exception) {
    (void)hipStreamSynchronize(impl_->stream);
    (void)hipGetLastError();
    SetError(error, exception.what());
    outputs->clear();
    return false;
  }
}

}  // namespace gufo::models::qwen3_tts::hip

#else

namespace gufo::models::qwen3_tts::hip {

struct TalkerHipRuntime::Impl {};

TalkerHipRuntime::TalkerHipRuntime(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

TalkerHipRuntime::~TalkerHipRuntime() = default;

std::unique_ptr<TalkerHipRuntime> TalkerHipRuntime::Create(const std::string&,
                                                           std::size_t,
                                                           std::string* error) {
  if (error != nullptr) {
    *error = "Qwen3-TTS HIP support is not enabled";
  }
  return nullptr;
}

bool TalkerHipRuntime::Prefill(std::span<const float>, std::size_t,
                               TalkerPrefillOutput*, std::string* error) {
  if (error != nullptr) {
    *error = "Qwen3-TTS HIP support is not enabled";
  }
  return false;
}

bool TalkerHipRuntime::BuildCustomVoicePrompt(std::span<const std::uint32_t>,
                                              std::span<const std::uint32_t>,
                                              std::string_view,
                                              std::string_view,
                                              CustomVoicePromptOutput*,
                                              std::string* error, bool, bool) {
  if (error != nullptr) {
    *error = "Qwen3-TTS HIP support is not enabled";
  }
  return false;
}

bool TalkerHipRuntime::BuildVoiceDesignPrompt(std::span<const std::uint32_t>,
                                              std::span<const std::uint32_t>,
                                              std::string_view,
                                              TalkerPromptOutput*,
                                              std::string* error, bool, bool) {
  if (error != nullptr) {
    *error = "Qwen3-TTS HIP support is not enabled";
  }
  return false;
}

bool TalkerHipRuntime::BuildVoiceClonePrompt(const VoiceClonePromptInput&,
                                             TalkerPromptOutput*,
                                             std::string* error) {
  if (error != nullptr) {
    *error = "Qwen3-TTS HIP support is not enabled";
  }
  return false;
}

bool TalkerHipRuntime::ProjectTextTokens(std::span<const std::uint32_t>,
                                         std::vector<float>*,
                                         std::string* error) {
  if (error != nullptr) {
    *error = "Qwen3-TTS HIP support is not enabled";
  }
  return false;
}

bool TalkerHipRuntime::PredictCodeFrame(std::span<const float>, std::uint32_t,
                                        std::vector<std::uint32_t>*,
                                        std::string* error) {
  if (error != nullptr) {
    *error = "Qwen3-TTS HIP support is not enabled";
  }
  return false;
}

bool TalkerHipRuntime::PredictCodeFrameTrace(std::span<const float>,
                                             std::uint32_t,
                                             CodePredictorOutput*,
                                             std::string* error,
                                             std::span<const std::uint32_t>) {
  if (error != nullptr) {
    *error = "Qwen3-TTS HIP support is not enabled";
  }
  return false;
}

bool TalkerHipRuntime::DecodeCodeFrame(std::span<const std::uint32_t>,
                                       std::span<const float>,
                                       TalkerPrefillOutput*,
                                       std::string* error) {
  if (error != nullptr) {
    *error = "Qwen3-TTS HIP support is not enabled";
  }
  return false;
}

bool TalkerHipRuntime::BuildCodeFrameEmbedding(std::span<const std::uint32_t>,
                                               std::span<const float>,
                                               std::vector<float>*,
                                               std::string* error) {
  if (error != nullptr) {
    *error = "Qwen3-TTS HIP support is not enabled";
  }
  return false;
}

bool TalkerHipRuntime::GenerateGreedy(const CustomVoicePromptOutput&,
                                      std::size_t, TalkerGenerationOutput*,
                                      std::string* error) {
  if (error != nullptr) {
    *error = "Qwen3-TTS HIP support is not enabled";
  }
  return false;
}

bool TalkerHipRuntime::Generate(const CustomVoicePromptOutput&, std::size_t,
                                const SamplingOptions&, TalkerGenerationOutput*,
                                std::string* error) {
  if (error != nullptr) {
    *error = "Qwen3-TTS HIP support is not enabled";
  }
  return false;
}

bool TalkerHipRuntime::Generate(
    const CustomVoicePromptOutput&, std::size_t, const SamplingOptions&,
    const CancellationCheck&, TalkerGenerationOutput*, std::string* error,
    const std::function<bool(const TalkerGenerationOutput&)>&) {
  if (error != nullptr) {
    *error = "Qwen3-TTS HIP support is not enabled";
  }
  return false;
}

std::size_t TalkerHipRuntime::TalkerVocabSize() const noexcept {
  return 0;
}
std::size_t TalkerHipRuntime::TalkerHiddenSize() const noexcept {
  return 0;
}
std::size_t TalkerHipRuntime::TalkerCodeGroups() const noexcept {
  return 0;
}
std::uint32_t TalkerHipRuntime::TalkerEosTokenId() const noexcept {
  return 0;
}

bool TalkerHipRuntime::PrefillSlot(std::size_t, std::span<const float>,
                                   std::size_t, TalkerPrefillOutput*,
                                   std::string* error) {
  if (error != nullptr) {
    *error = "Qwen3-TTS HIP support is not enabled";
  }
  return false;
}

void TalkerHipRuntime::ReleaseExtraSlots() {}

std::uint32_t TalkerHipRuntime::SelectMainToken(std::span<const float>,
                                                std::span<const std::uint8_t>,
                                                std::size_t,
                                                const SamplingOptions&,
                                                std::mt19937*) {
  return 0;
}

bool TalkerHipRuntime::PredictCodeFramesBatch(
    std::span<const std::size_t>, std::span<const std::span<const float>>,
    std::span<const std::uint32_t>, std::span<const SamplingOptions>,
    std::span<std::mt19937* const>, std::vector<std::vector<std::uint32_t>>*,
    std::string* error) {
  if (error != nullptr) {
    *error = "Qwen3-TTS HIP support is not enabled";
  }
  return false;
}

bool TalkerHipRuntime::DecodeCodeFramesBatch(
    std::span<const std::size_t>,
    std::span<const std::span<const std::uint32_t>>,
    std::span<const std::span<const float>>, std::vector<TalkerPrefillOutput>*,
    std::string* error, const std::function<void()>&) {
  if (error != nullptr) {
    *error = "Qwen3-TTS HIP support is not enabled";
  }
  return false;
}

}  // namespace gufo::models::qwen3_tts::hip

#endif  // defined(ENGINE_ENABLE_HIP)
