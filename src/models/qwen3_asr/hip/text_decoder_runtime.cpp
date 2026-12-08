#include "src/models/qwen3_asr/hip/text_decoder_runtime.hpp"

#include <utility>

#if defined(ENGINE_ENABLE_HIP)

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <gufo/ext/mapped_prefetch.hpp>
#include <limits>
#include <memory>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "src/models/qwen3_asr/hip/blas.hpp"
#include "src/models/qwen3_asr/hip/text_ops.hpp"
#include "src/models/qwen3_asr/loader.hpp"

namespace gufo::models::qwen3_asr::hip {
namespace {

constexpr std::uint32_t kAudioPadToken = 151676;
constexpr std::uint32_t kEndOfTextToken = 151643;
constexpr std::uint32_t kImEndToken = 151645;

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

template<typename Element>
class DeviceBuffer {
public:
  DeviceBuffer() = default;
  explicit DeviceBuffer(std::size_t count) { Reset(count); }
  ~DeviceBuffer() {
    if (data_ != nullptr) {
      (void)hipFree(data_);
    }
  }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept
      : data_(std::exchange(other.data_, nullptr)),
        count_(std::exchange(other.count_, 0U)) {}
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      if (data_ != nullptr) {
        (void)hipFree(data_);
      }
      data_ = std::exchange(other.data_, nullptr);
      count_ = std::exchange(other.count_, 0U);
    }
    return *this;
  }

  void Reset(std::size_t count) {
    if (data_ != nullptr) {
      RequireHip(hipFree(data_), "hipFree Qwen3-ASR text buffer");
      data_ = nullptr;
      count_ = 0U;
    }
    if (count == 0U) {
      return;
    }
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(Element)) {
      throw std::overflow_error("Qwen3-ASR text buffer size overflow");
    }
    RequireHip(
        hipMalloc(reinterpret_cast<void**>(&data_), count * sizeof(Element)),
        "hipMalloc Qwen3-ASR text buffer");
    count_ = count;
  }

  [[nodiscard]] Element* get() const noexcept { return data_; }

private:
  Element* data_{nullptr};
  std::size_t count_{0U};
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

  [[nodiscard]] bool Initialize(MappedRegion region, const LoadResult& model) {
    host_ = region.data;
    size_ = region.size;
    payload_offset_ = region.payload_offset;
    return TryCopy(model) || TryMap();
  }

  [[nodiscard]] const void* Resolve(const std::byte* pointer) const noexcept {
    const auto address = reinterpret_cast<std::uintptr_t>(pointer);
    const auto base = reinterpret_cast<std::uintptr_t>(host_);
    if (address < base || address - base >= size_) {
      return nullptr;
    }
    return static_cast<const std::byte*>(device_) + (address - base);
  }

private:
  [[nodiscard]] bool TryMap() {
    core::PrefaultMappedRange(host_, size_);
    if (hipHostRegister(const_cast<std::byte*>(host_), size_,
                        hipHostRegisterMapped | hipHostRegisterReadOnly) !=
        hipSuccess) {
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

  [[nodiscard]] bool TryCopy(const LoadResult& model) {
    constexpr std::size_t kLoadAlignment = 16U;
    const std::size_t shift =
        (kLoadAlignment - (payload_offset_ % kLoadAlignment)) % kLoadAlignment;
    if (hipMalloc(&allocation_, size_ + shift) != hipSuccess) {
      allocation_ = nullptr;
      return false;
    }
    owns_device_ = true;
    device_ = static_cast<std::byte*>(allocation_) + shift;
    // Never expose the file mapping to HIP's pageable-copy registration cache:
    // its HMM restore work can repopulate pages after MADV_DONTNEED.
    const bool copied = [&] {
      std::string error;
      auto upload =
          gufo::hip::WeightUpload::Create(model.WeightUploadRegions(), &error);
      return upload && upload->CopyMapped(host_, size_, device_, &error) &&
             upload->Finish(&error);
    }();
    if (copied) {
      return true;
    }
    (void)hipFree(allocation_);
    allocation_ = nullptr;
    device_ = nullptr;
    owns_device_ = false;
    return false;
  }

  const std::byte* host_{nullptr};
  void* device_{nullptr};
  void* allocation_{nullptr};
  std::size_t size_{0U};
  std::size_t payload_offset_{0U};
  bool owns_device_{false};
  bool registered_{false};
};

const Tensor& RequireTensor(const TensorStore& store, std::string_view name,
                            std::span<const std::uint64_t> shape) {
  const Tensor* tensor = store.Find(name);
  if (tensor == nullptr || tensor->dtype != DType::kBF16 ||
      !std::ranges::equal(tensor->shape, shape)) {
    throw std::runtime_error("unexpected Qwen3-ASR text tensor: " +
                             std::string(name));
  }
  return *tensor;
}

const void* ResolveTensor(
    const TensorStore& store,
    const std::vector<std::unique_ptr<DeviceRegion>>& regions,
    std::string_view name, std::span<const std::uint64_t> shape) {
  const Tensor& tensor = RequireTensor(store, name, shape);
  for (const auto& region : regions) {
    if (const void* result = region->Resolve(tensor.data); result != nullptr) {
      return result;
    }
  }
  throw std::runtime_error("Qwen3-ASR tensor is outside GPU weight regions: " +
                           std::string(name));
}

struct DeviceNorm {
  DeviceBuffer<float> values;
};

DeviceNorm UploadNorm(const TensorStore& store,
                      const std::vector<std::unique_ptr<DeviceRegion>>& regions,
                      std::string_view name, std::size_t size,
                      hipStream_t stream) {
  const std::array<std::uint64_t, 1> shape{static_cast<std::uint64_t>(size)};
  const void* source = ResolveTensor(store, regions, name, shape);
  DeviceNorm result{DeviceBuffer<float>(size)};
  LaunchTextBfloat16ToFloat(source, result.values.get(), size, stream);
  return result;
}

std::string LayerName(std::size_t layer, std::string_view suffix) {
  return "thinker.model.layers." + std::to_string(layer) + "." +
         std::string(suffix);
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

bool IsStopToken(std::uint32_t token) {
  return token == kEndOfTextToken || token == kImEndToken;
}

constexpr std::size_t kMaxVerifyLogitBatch = 64U;
constexpr std::uint32_t kMaxGraphSharedTokens = 15360U;

constexpr std::size_t kMinExtraSlotCapacity = 128U;
constexpr std::size_t kInitialExtraSlotHeadroom = 32U;

std::size_t NextPow2Capacity(std::size_t needed, std::size_t limit) {
  std::size_t capacity = kMinExtraSlotCapacity;
  while (capacity < needed && capacity < limit) {
    if (capacity > limit / 2U) {
      return limit;
    }
    capacity *= 2U;
  }
  return std::min(capacity, limit);
}

std::uint32_t SelectGraphBucket(std::size_t sequence,
                                std::size_t maximum_tokens) {
  const std::size_t cap =
      std::min<std::size_t>(maximum_tokens, kMaxGraphSharedTokens);
  if (sequence == 0U || sequence > cap) {
    return 0U;
  }
  static constexpr std::uint32_t kBuckets[] = {
      64U, 128U, 256U, 512U, 1024U, 2048U, 4096U, 8192U, kMaxGraphSharedTokens};
  for (const std::uint32_t bucket : kBuckets) {
    if (sequence <= bucket) {
      return static_cast<std::uint32_t>(std::min<std::size_t>(bucket, cap));
    }
  }
  return static_cast<std::uint32_t>(cap);
}

struct ExtraSlotCache {
  std::size_t capacity{0U};
  DeviceBuffer<float> key_cache;
  DeviceBuffer<float> value_cache;
};

struct StagedPrefillSlot {
  std::size_t slot{0U};
  std::vector<std::uint32_t> prompt_ids;
  std::size_t audio_offset{0U};
  std::size_t audio_tokens{0U};
};

constexpr std::size_t kMaxPackedPrefillTokens = 2048U;

}  // namespace

struct TextDecoderHipRuntime::Impl {
  Impl(LoadResult loaded, std::size_t token_capacity)
      : model(std::move(loaded)),
        maximum_tokens(token_capacity),
        hidden(token_capacity * model.config.text.hidden_size),
        q(token_capacity * model.config.text.num_attention_heads *
          model.config.text.head_dim),
        k(token_capacity * model.config.text.num_key_value_heads *
          model.config.text.head_dim),
        v(token_capacity * model.config.text.num_key_value_heads *
          model.config.text.head_dim),
        attention(token_capacity * model.config.text.hidden_size),
        projection(token_capacity * model.config.text.hidden_size),
        gate(token_capacity * model.config.text.intermediate_size),
        up(token_capacity * model.config.text.intermediate_size),
        feed_forward(token_capacity * model.config.text.hidden_size),
        bfloat16_scratch(token_capacity *
                         std::max(model.config.text.hidden_size,
                                  model.config.text.intermediate_size)),
        gemv_input(std::max(model.config.text.hidden_size,
                            model.config.text.intermediate_size)),
        key_cache(
            static_cast<std::size_t>(model.config.text.num_hidden_layers) *
            model.config.text.num_key_value_heads * token_capacity *
            model.config.text.head_dim),
        value_cache(
            static_cast<std::size_t>(model.config.text.num_hidden_layers) *
            model.config.text.num_key_value_heads * token_capacity *
            model.config.text.head_dim),
        logits(model.config.text.vocab_size),
        argmax_scratch(TextArgmaxScratchElements()),
        token_ids(token_capacity),
        selected_token(1U),
        decode_graph_params(2U),
        batched_selected_tokens(kMaxBatchSlots) {
    if (maximum_tokens == 0U) {
      throw std::invalid_argument(
          "Qwen3-ASR maximum text token count must be positive");
    }
    RequireHip(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking),
               "hipStreamCreate Qwen3-ASR text");
    RequireHipblas(hipblasCreate(&blas), "hipblasCreate Qwen3-ASR text");
    RequireHipblas(hipblasSetStream(blas, stream),
                   "hipblasSetStream Qwen3-ASR text");
    RequireHipblas(hipblasSetAtomicsMode(blas, HIPBLAS_ATOMICS_NOT_ALLOWED),
                   "hipblasSetAtomicsMode Qwen3-ASR text");
    prefill_lt = std::make_unique<GemmLt>();
    weight_regions.reserve(model.mapped_regions.size());
    for (const MappedRegion region :
         model.RegionsFor({"thinker.model.", "thinker.lm_head."})) {
      auto device_region = std::make_unique<DeviceRegion>();
      if (!device_region->Initialize(region, model)) {
        throw std::runtime_error(
            "cannot make Qwen3-ASR safetensors GPU-visible");
      }
      weight_regions.push_back(std::move(device_region));
    }
    LoadWeights();
    // Complete any derived weight work before dropping the host pages.
    RequireHip(hipStreamSynchronize(stream),
               "hipStreamSynchronize Qwen3-ASR text weights");
    if (std::ranges::none_of(weight_regions, [](const auto& region) {
          return region->host_mapped();
        }))
      model.ReleaseHostPages();
  }

  ~Impl() {
    for (auto& [bucket, exec] : decode_graphs) {
      (void)bucket;
      if (exec != nullptr) {
        (void)hipGraphExecDestroy(exec);
      }
    }
    decode_graphs.clear();
    if (blas != nullptr) {
      (void)hipblasDestroy(blas);
    }
    if (stream != nullptr) {
      (void)hipStreamDestroy(stream);
    }
  }

  void LoadWeights() {
    const TensorStore& store = *model.store;
    const TextConfig& config = model.config.text;
    layers.reserve(config.num_hidden_layers);
    for (std::size_t layer = 0; layer < config.num_hidden_layers; ++layer) {
      LayerWeights weights;
      weights.q = ResolveTensor(
          store, weight_regions, LayerName(layer, "self_attn.q_proj.weight"),
          std::array<std::uint64_t, 2>{
              static_cast<std::uint64_t>(config.num_attention_heads) *
                  config.head_dim,
              config.hidden_size});
      weights.k = ResolveTensor(
          store, weight_regions, LayerName(layer, "self_attn.k_proj.weight"),
          std::array<std::uint64_t, 2>{
              static_cast<std::uint64_t>(config.num_key_value_heads) *
                  config.head_dim,
              config.hidden_size});
      weights.v = ResolveTensor(
          store, weight_regions, LayerName(layer, "self_attn.v_proj.weight"),
          std::array<std::uint64_t, 2>{
              static_cast<std::uint64_t>(config.num_key_value_heads) *
                  config.head_dim,
              config.hidden_size});
      weights.o = ResolveTensor(
          store, weight_regions, LayerName(layer, "self_attn.o_proj.weight"),
          std::array<std::uint64_t, 2>{
              config.hidden_size,
              static_cast<std::uint64_t>(config.num_attention_heads) *
                  config.head_dim});
      weights.gate = ResolveTensor(
          store, weight_regions, LayerName(layer, "mlp.gate_proj.weight"),
          std::array<std::uint64_t, 2>{config.intermediate_size,
                                       config.hidden_size});
      weights.up = ResolveTensor(
          store, weight_regions, LayerName(layer, "mlp.up_proj.weight"),
          std::array<std::uint64_t, 2>{config.intermediate_size,
                                       config.hidden_size});
      weights.down = ResolveTensor(
          store, weight_regions, LayerName(layer, "mlp.down_proj.weight"),
          std::array<std::uint64_t, 2>{config.hidden_size,
                                       config.intermediate_size});
      weights.input_norm = UploadNorm(
          store, weight_regions, LayerName(layer, "input_layernorm.weight"),
          config.hidden_size, stream);
      weights.q_norm = UploadNorm(store, weight_regions,
                                  LayerName(layer, "self_attn.q_norm.weight"),
                                  config.head_dim, stream);
      weights.k_norm = UploadNorm(store, weight_regions,
                                  LayerName(layer, "self_attn.k_norm.weight"),
                                  config.head_dim, stream);
      weights.post_norm =
          UploadNorm(store, weight_regions,
                     LayerName(layer, "post_attention_layernorm.weight"),
                     config.hidden_size, stream);
      layers.push_back(std::move(weights));
    }
    final_norm = UploadNorm(store, weight_regions, "thinker.model.norm.weight",
                            config.hidden_size, stream);
    embedding = ResolveTensor(
        store, weight_regions, "thinker.model.embed_tokens.weight",
        std::array<std::uint64_t, 2>{config.vocab_size, config.hidden_size});
    lm_head = ResolveTensor(
        store, weight_regions, "thinker.lm_head.weight",
        std::array<std::uint64_t, 2>{config.vocab_size, config.hidden_size});
  }

  struct GemmProjection {
    const void* weights{nullptr};
    float* output{nullptr};
    std::size_t rows{0U};
  };

  void Gemm(const void* weights, const void* inputs_bfloat16, float* output,
            std::size_t batch, std::size_t rows, std::size_t columns) {
    const GemmProjection projection{
        .weights = weights, .output = output, .rows = rows};
    GemmFused(&projection, 1U, inputs_bfloat16, batch, columns);
  }

  /// Runs projections that share one activation vector. Batch-one decode takes
  /// them as a single fused dispatch over their concatenated rows; prefill
  /// still issues one hipBLAS GEMM per tensor because it is matrix-throughput
  /// bound rather than occupancy bound.
  void GemmFused(const GemmProjection* projections, std::uint32_t count,
                 const void* inputs_bfloat16, std::size_t batch,
                 std::size_t columns) {
    if (batch == 1U && count <= kTextDecodeGemvMaxTensors) {
      std::array<TextDecodeGemvTensor, kTextDecodeGemvMaxTensors> tensors{};
      bool representable = true;
      for (std::uint32_t index = 0U; index < count; ++index) {
        if (projections[index].rows >
            std::numeric_limits<std::uint32_t>::max()) {
          representable = false;
          break;
        }
        tensors[index] = {
            .weights_bfloat16 = projections[index].weights,
            .output = projections[index].output,
            .rows = static_cast<std::uint32_t>(projections[index].rows)};
      }
      if (representable &&
          LaunchTextDecodeGemv(tensors.data(), count, inputs_bfloat16, columns,
                               stream)) {
        return;
      }
    }
    for (std::uint32_t index = 0U; index < count; ++index) {
      if (batch == 1U) {
        // Retained fallback for a geometry the fused kernel rejects.
        LaunchTextBfloat16ToFloat(inputs_bfloat16, gemv_input.get(), columns,
                                  stream);
        LaunchTextRowGemv(projections[index].weights, gemv_input.get(),
                          projections[index].output, projections[index].rows,
                          columns, stream);
        continue;
      }
      if (prefill_lt != nullptr &&
          prefill_lt->Run(projections[index].weights, inputs_bfloat16,
                          projections[index].output, batch,
                          projections[index].rows, columns, stream)) {
        continue;
      }
      LaunchGemmBf16(blas, projections[index].weights, inputs_bfloat16,
                     projections[index].output, batch, projections[index].rows,
                     columns, stream);
    }
  }

  void PreparePrompt(std::span<const std::uint32_t> prompt_ids,
                     const float* audio_embeddings,
                     std::size_t audio_embedding_elements,
                     std::size_t audio_tokens, hipMemcpyKind copy_kind) {
    const TextConfig& config = model.config.text;
    if (prompt_ids.empty() || prompt_ids.size() > maximum_tokens ||
        audio_embeddings == nullptr || audio_tokens == 0U ||
        audio_embedding_elements != audio_tokens * config.hidden_size) {
      throw std::invalid_argument("Qwen3-ASR text prompt shape is invalid");
    }
    std::size_t audio_offset = prompt_ids.size();
    std::size_t found_audio_tokens = 0U;
    for (std::size_t index = 0; index < prompt_ids.size(); ++index) {
      if (prompt_ids[index] >= config.vocab_size) {
        throw std::out_of_range("Qwen3-ASR prompt token is out of range");
      }
      if (prompt_ids[index] == kAudioPadToken) {
        if (found_audio_tokens == 0U) {
          audio_offset = index;
        } else if (index != audio_offset + found_audio_tokens) {
          throw std::invalid_argument(
              "Qwen3-ASR audio prompt tokens must be contiguous");
        }
        ++found_audio_tokens;
      }
    }
    if (found_audio_tokens != audio_tokens) {
      throw std::invalid_argument(
          "Qwen3-ASR prompt/audio embedding count differs");
    }

    RequireHip(hipMemcpyAsync(token_ids.get(), prompt_ids.data(),
                              prompt_ids.size() * sizeof(std::uint32_t),
                              hipMemcpyHostToDevice, stream),
               "hipMemcpyAsync Qwen3-ASR prompt ids");
    LaunchTextEmbeddingLookup(embedding, token_ids.get(), hidden.get(),
                              prompt_ids.size(), config.hidden_size, stream);
    float* audio_destination =
        hidden.get() + (audio_offset * config.hidden_size);
    RequireHip(hipMemcpyAsync(audio_destination, audio_embeddings,
                              audio_embedding_elements * sizeof(float),
                              copy_kind, stream),
               "hipMemcpyAsync Qwen3-ASR audio embeddings");
    LaunchTextRoundBfloat16(audio_destination, audio_embedding_elements,
                            stream);
  }

  void PrepareToken(std::uint32_t token) {
    const TextConfig& config = model.config.text;
    if (token >= config.vocab_size) {
      throw std::out_of_range("Qwen3-ASR generated token is out of range");
    }
    RequireHip(hipMemcpyAsync(token_ids.get(), &token, sizeof(token),
                              hipMemcpyHostToDevice, stream),
               "hipMemcpyAsync Qwen3-ASR generated token");
    LaunchTextEmbeddingLookup(embedding, token_ids.get(), hidden.get(), 1U,
                              config.hidden_size, stream);
  }

  void RunTokens(std::size_t tokens, std::uint32_t start_position,
                 std::vector<float>* layer0_trace) {
    RunTransformerLayersSlot(0U, tokens, start_position, layer0_trace);
    const TextConfig& config = model.config.text;
    const auto* last_hidden =
        bfloat16_scratch.get() + ((tokens - 1U) * config.hidden_size);
    Gemm(lm_head, last_hidden, logits.get(), 1U, config.vocab_size,
         config.hidden_size);
    LaunchTextRoundBfloat16(logits.get(), config.vocab_size, stream);
  }

  void EnsureSlotCapacity(std::size_t slot, std::size_t prompt_tokens) {
    if (slot >= kMaxBatchSlots) {
      throw std::out_of_range("Qwen3-ASR decoder slot index out of range");
    }
    if (prompt_tokens > maximum_tokens) {
      throw std::length_error("Qwen3-ASR slot request exceeds KV capacity");
    }
    if (slot == 0U) {
      return;
    }
    ExtraSlotCache& extra = extra_slots[slot - 1U];
    const std::size_t desired = std::min(
        maximum_tokens, std::max(kMinExtraSlotCapacity,
                                 prompt_tokens + kInitialExtraSlotHeadroom));
    const std::size_t target = NextPow2Capacity(desired, maximum_tokens);
    if (extra.capacity >= target) {
      return;
    }
    const TextConfig& config = model.config.text;
    const std::size_t kv_elements =
        static_cast<std::size_t>(config.num_hidden_layers) *
        config.num_key_value_heads * target * config.head_dim;
    DeviceBuffer<float> new_key(kv_elements);
    DeviceBuffer<float> new_value(kv_elements);
    extra.key_cache = std::move(new_key);
    extra.value_cache = std::move(new_value);
    extra.capacity = target;
  }

  void GrowSlotForDecode(std::size_t slot, std::size_t required_tokens) {
    if (slot == 0U || slot >= kMaxBatchSlots ||
        required_tokens > maximum_tokens) {
      throw std::length_error("Qwen3-ASR generation exceeds KV capacity");
    }
    ExtraSlotCache& extra = extra_slots[slot - 1U];
    if (extra.capacity == 0U) {
      throw std::logic_error("Qwen3-ASR decode slot was not prefilled");
    }
    if (extra.capacity >= required_tokens) {
      return;
    }
    const TextConfig& config = model.config.text;
    std::size_t new_cap = std::max(extra.capacity, kMinExtraSlotCapacity);
    while (new_cap < required_tokens && new_cap < maximum_tokens) {
      if (new_cap > maximum_tokens / 2U) {
        new_cap = maximum_tokens;
        break;
      }
      new_cap *= 2U;
    }
    new_cap = std::min(new_cap, maximum_tokens);
    const std::size_t rows =
        static_cast<std::size_t>(config.num_hidden_layers) *
        config.num_key_value_heads;
    const std::size_t kv_elements = rows * new_cap * config.head_dim;
    DeviceBuffer<float> new_key(kv_elements);
    DeviceBuffer<float> new_value(kv_elements);
    const std::size_t used = slot_cache_tokens[slot];
    if (used != 0U) {
      const std::size_t old_pitch =
          extra.capacity * config.head_dim * sizeof(float);
      const std::size_t new_pitch = new_cap * config.head_dim * sizeof(float);
      const std::size_t copy_width = used * config.head_dim * sizeof(float);
      RequireHip(hipMemcpy2DAsync(new_key.get(), new_pitch,
                                  extra.key_cache.get(), old_pitch, copy_width,
                                  rows, hipMemcpyDeviceToDevice, stream),
                 "hipMemcpy2DAsync grow Qwen3-ASR slot key cache");
      RequireHip(
          hipMemcpy2DAsync(new_value.get(), new_pitch, extra.value_cache.get(),
                           old_pitch, copy_width, rows, hipMemcpyDeviceToDevice,
                           stream),
          "hipMemcpy2DAsync grow Qwen3-ASR slot value cache");
      // Wait for device copies before freeing old buffers on move assignment.
      RequireHip(hipStreamSynchronize(stream),
                 "hipStreamSynchronize grow Qwen3-ASR slot kv");
    }
    extra.key_cache = std::move(new_key);
    extra.value_cache = std::move(new_value);
    extra.capacity = new_cap;
  }

  void ReleaseExtraSlotsImpl() {
    bool any = batched_logits_rows != 0U || packed_buffer_tokens != 0U ||
               packed_last_bf16.get() != nullptr;
    for (const auto& extra : extra_slots) {
      if (extra.capacity != 0U) {
        any = true;
      }
    }
    for (const std::size_t cap : slot_audio_capacity) {
      if (cap != 0U) {
        any = true;
      }
    }
    if (!any) {
      return;
    }
    (void)hipStreamSynchronize(stream);
    for (auto& extra : extra_slots) {
      extra.key_cache.Reset(0U);
      extra.value_cache.Reset(0U);
      extra.capacity = 0U;
    }
    for (std::size_t s = 1U; s < kMaxBatchSlots; ++s) {
      slot_cache_tokens[s] = 0U;
    }
    for (std::size_t s = 0U; s < kMaxBatchSlots; ++s) {
      slot_audio_staging[s].Reset(0U);
      slot_audio_capacity[s] = 0U;
    }
    packed_hidden.Reset(0U);
    packed_q.Reset(0U);
    packed_k.Reset(0U);
    packed_v.Reset(0U);
    packed_work.Reset(0U);
    packed_gate.Reset(0U);
    packed_up.Reset(0U);
    packed_bf16.Reset(0U);
    packed_last_bf16.Reset(0U);
    packed_token_ids.Reset(0U);
    packed_buffer_tokens = 0U;
    batched_logits.Reset(0U);
    batched_logits_rows = 0U;
    staged_prefills.clear();
  }

  float* SlotKeyCache(std::size_t slot) const noexcept {
    return slot == 0U ? key_cache.get()
                      : extra_slots[slot - 1U].key_cache.get();
  }

  float* SlotValueCache(std::size_t slot) const noexcept {
    return slot == 0U ? value_cache.get()
                      : extra_slots[slot - 1U].value_cache.get();
  }

  std::size_t SlotCapacity(std::size_t slot) const noexcept {
    return slot == 0U ? maximum_tokens : extra_slots[slot - 1U].capacity;
  }

  void EnsureBatchedLogits(std::size_t rows) {
    if (rows <= batched_logits_rows) {
      return;
    }
    batched_logits.Reset(rows * model.config.text.vocab_size);
    batched_logits_rows = rows;
  }

  void EnsureVerifyTokens(std::size_t count) {
    if (count <= verify_tokens_capacity) {
      return;
    }
    verify_tokens.Reset(count);
    verify_tokens_capacity = count;
  }

  void GemmFusedBatchedDecode(const GemmProjection* projections,
                              std::uint32_t count, const void* inputs_bfloat16,
                              std::size_t batch, std::size_t columns) {
    if (batch >= 1U && batch <= kMaxBatchSlots &&
        count <= kTextDecodeGemvMaxTensors) {
      std::array<TextDecodeGemvTensor, kTextDecodeGemvMaxTensors> tensors{};
      bool representable = true;
      for (std::uint32_t index = 0U; index < count; ++index) {
        if (projections[index].rows >
            std::numeric_limits<std::uint32_t>::max()) {
          representable = false;
          break;
        }
        tensors[index] = {
            .weights_bfloat16 = projections[index].weights,
            .output = projections[index].output,
            .rows = static_cast<std::uint32_t>(projections[index].rows)};
      }
      if (representable &&
          LaunchTextDecodeGemvBatched(tensors.data(), count, inputs_bfloat16,
                                      batch, columns, stream)) {
        return;
      }
    }
    GemmFused(projections, count, inputs_bfloat16, batch, columns);
  }

  void RunTransformerLayersSlot(std::size_t slot, std::size_t tokens,
                                std::uint32_t start_position,
                                std::vector<float>* layer0_trace) {
    const TextConfig& config = model.config.text;
    const std::size_t slot_capacity = SlotCapacity(slot);
    if (tokens == 0U || tokens > maximum_tokens ||
        static_cast<std::size_t>(start_position) + tokens > slot_capacity) {
      throw std::length_error("Qwen3-ASR text step exceeds KV capacity");
    }
    float* slot_keys = SlotKeyCache(slot);
    float* slot_values = SlotValueCache(slot);
    const std::size_t hidden_elements = tokens * config.hidden_size;
    const std::size_t ffn_elements = tokens * config.intermediate_size;
    LaunchTextRMSNorm(hidden.get(), layers.front().input_norm.values.get(),
                      bfloat16_scratch.get(), tokens, config.hidden_size,
                      config.rms_norm_eps, stream);

    for (std::size_t layer = 0; layer < layers.size(); ++layer) {
      if (cancellation && cancellation()) {
        throw std::runtime_error("Qwen3-ASR generation cancelled");
      }
      const LayerWeights& weights = layers[layer];
      const std::array<GemmProjection, 3> qkv{
          GemmProjection{.weights = weights.q,
                         .output = q.get(),
                         .rows = config.num_attention_heads * config.head_dim},
          GemmProjection{.weights = weights.k,
                         .output = k.get(),
                         .rows = config.num_key_value_heads * config.head_dim},
          GemmProjection{.weights = weights.v,
                         .output = v.get(),
                         .rows = config.num_key_value_heads * config.head_dim}};
      GemmFused(qkv.data(), 3U, bfloat16_scratch.get(), tokens,
                config.hidden_size);
      if (!LaunchTextQkNormRoPE(
              q.get(), k.get(), v.get(), weights.q_norm.values.get(),
              weights.k_norm.values.get(), tokens, config.num_attention_heads,
              config.num_key_value_heads, config.head_dim, start_position,
              config.rope_theta, config.rms_norm_eps, slot_keys, slot_values,
              static_cast<std::uint32_t>(layer),
              static_cast<std::uint32_t>(slot_capacity), stream)) {
        throw std::runtime_error(
            "Qwen3-ASR text q/k normalization shape is unsupported");
      }
      if (tokens != 1U ||
          !LaunchTextDecodeAttention(
              q.get(), slot_keys, slot_values, attention.get(),
              bfloat16_scratch.get(), static_cast<std::uint32_t>(layer),
              start_position, static_cast<std::uint32_t>(slot_capacity),
              config.num_attention_heads, config.num_key_value_heads,
              config.head_dim, stream)) {
        LaunchTextBatchedAttention(
            q.get(), slot_keys, slot_values, attention.get(),
            bfloat16_scratch.get(), static_cast<std::uint32_t>(layer),
            start_position, tokens, static_cast<std::uint32_t>(slot_capacity),
            config.num_attention_heads, config.num_key_value_heads,
            config.head_dim, stream);
      }
      Gemm(weights.o, bfloat16_scratch.get(), projection.get(), tokens,
           config.hidden_size, config.num_attention_heads * config.head_dim);
      LaunchTextResidualAddRMSNorm(
          hidden.get(), projection.get(), weights.post_norm.values.get(),
          bfloat16_scratch.get(), tokens, config.hidden_size,
          config.rms_norm_eps, stream);
      const std::array<GemmProjection, 2> gate_up{
          GemmProjection{.weights = weights.gate,
                         .output = gate.get(),
                         .rows = config.intermediate_size},
          GemmProjection{.weights = weights.up,
                         .output = up.get(),
                         .rows = config.intermediate_size}};
      GemmFused(gate_up.data(), 2U, bfloat16_scratch.get(), tokens,
                config.hidden_size);
      LaunchTextSwiGLU(gate.get(), up.get(), bfloat16_scratch.get(),
                       ffn_elements, stream);
      Gemm(weights.down, bfloat16_scratch.get(), feed_forward.get(), tokens,
           config.hidden_size, config.intermediate_size);
      LaunchTextResidualAddRMSNorm(
          hidden.get(), feed_forward.get(),
          layer + 1U < layers.size()
              ? layers[layer + 1U].input_norm.values.get()
              : final_norm.values.get(),
          bfloat16_scratch.get(), tokens, config.hidden_size,
          config.rms_norm_eps, stream);

      if (layer == 0U && layer0_trace != nullptr) {
        layer0_trace->resize(hidden_elements);
        RequireHip(hipMemcpyAsync(layer0_trace->data(), hidden.get(),
                                  hidden_elements * sizeof(float),
                                  hipMemcpyDeviceToHost, stream),
                   "hipMemcpyAsync Qwen3-ASR text layer 0");
      }
    }
  }

  hipGraphExec_t GetOrCaptureDecodeGraph(std::uint32_t shared_capacity) {
    if (const auto found = decode_graphs.find(shared_capacity);
        found != decode_graphs.end()) {
      return found->second;
    }
    const TextConfig& config = model.config.text;
    if (hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal) !=
        hipSuccess) {
      return nullptr;
    }
    bool ok = true;
    const std::uint32_t* device_token = decode_graph_params.get();
    const std::uint32_t* device_pos = decode_graph_params.get() + 1U;
    LaunchTextEmbeddingLookup(embedding, device_token, hidden.get(), 1U,
                              config.hidden_size, stream);
    LaunchTextRMSNorm(hidden.get(), layers.front().input_norm.values.get(),
                      bfloat16_scratch.get(), 1U, config.hidden_size,
                      config.rms_norm_eps, stream);
    for (std::size_t layer = 0; layer < layers.size() && ok; ++layer) {
      const LayerWeights& weights = layers[layer];
      const std::array<TextDecodeGemvTensor, 3> qkv{
          TextDecodeGemvTensor{
              .weights_bfloat16 = weights.q,
              .output = q.get(),
              .rows = static_cast<std::uint32_t>(config.num_attention_heads *
                                                 config.head_dim)},
          TextDecodeGemvTensor{
              .weights_bfloat16 = weights.k,
              .output = k.get(),
              .rows = static_cast<std::uint32_t>(config.num_key_value_heads *
                                                 config.head_dim)},
          TextDecodeGemvTensor{
              .weights_bfloat16 = weights.v,
              .output = v.get(),
              .rows = static_cast<std::uint32_t>(config.num_key_value_heads *
                                                 config.head_dim)}};
      ok = LaunchTextDecodeGemv(qkv.data(), 3U, bfloat16_scratch.get(),
                                config.hidden_size, stream) &&
           LaunchTextQkNormRoPEIndirectPos(
               q.get(), k.get(), v.get(), weights.q_norm.values.get(),
               weights.k_norm.values.get(), config.num_attention_heads,
               config.num_key_value_heads, config.head_dim, device_pos,
               config.rope_theta, config.rms_norm_eps, key_cache.get(),
               value_cache.get(), static_cast<std::uint32_t>(layer),
               static_cast<std::uint32_t>(maximum_tokens), stream) &&
           LaunchTextDecodeAttentionIndirectPos(
               q.get(), key_cache.get(), value_cache.get(), attention.get(),
               bfloat16_scratch.get(), static_cast<std::uint32_t>(layer),
               device_pos, static_cast<std::uint32_t>(maximum_tokens),
               shared_capacity, config.num_attention_heads,
               config.num_key_value_heads, config.head_dim, stream);
      if (!ok) {
        break;
      }
      const TextDecodeGemvTensor o_proj{
          .weights_bfloat16 = weights.o,
          .output = projection.get(),
          .rows = static_cast<std::uint32_t>(config.hidden_size)};
      ok = LaunchTextDecodeGemv(&o_proj, 1U, bfloat16_scratch.get(),
                                config.num_attention_heads * config.head_dim,
                                stream);
      if (!ok) {
        break;
      }
      LaunchTextResidualAddRMSNorm(
          hidden.get(), projection.get(), weights.post_norm.values.get(),
          bfloat16_scratch.get(), 1U, config.hidden_size, config.rms_norm_eps,
          stream);
      const std::array<TextDecodeGemvTensor, 2> gate_up{
          TextDecodeGemvTensor{
              .weights_bfloat16 = weights.gate,
              .output = gate.get(),
              .rows = static_cast<std::uint32_t>(config.intermediate_size)},
          TextDecodeGemvTensor{
              .weights_bfloat16 = weights.up,
              .output = up.get(),
              .rows = static_cast<std::uint32_t>(config.intermediate_size)}};
      ok = LaunchTextDecodeGemv(gate_up.data(), 2U, bfloat16_scratch.get(),
                                config.hidden_size, stream);
      if (!ok) {
        break;
      }
      LaunchTextSwiGLU(gate.get(), up.get(), bfloat16_scratch.get(),
                       config.intermediate_size, stream);
      const TextDecodeGemvTensor down_proj{
          .weights_bfloat16 = weights.down,
          .output = feed_forward.get(),
          .rows = static_cast<std::uint32_t>(config.hidden_size)};
      ok = LaunchTextDecodeGemv(&down_proj, 1U, bfloat16_scratch.get(),
                                config.intermediate_size, stream);
      if (!ok) {
        break;
      }
      LaunchTextResidualAddRMSNorm(
          hidden.get(), feed_forward.get(),
          layer + 1U < layers.size()
              ? layers[layer + 1U].input_norm.values.get()
              : final_norm.values.get(),
          bfloat16_scratch.get(), 1U, config.hidden_size, config.rms_norm_eps,
          stream);
    }
    if (ok) {
      const TextDecodeGemvTensor lm_proj{
          .weights_bfloat16 = lm_head,
          .output = logits.get(),
          .rows = static_cast<std::uint32_t>(config.vocab_size)};
      ok = LaunchTextDecodeGemv(&lm_proj, 1U, bfloat16_scratch.get(),
                                config.hidden_size, stream);
    }
    if (ok) {
      LaunchTextRoundBfloat16(logits.get(), config.vocab_size, stream);
      LaunchTextArgmax(logits.get(), selected_token.get(), config.vocab_size,
                       argmax_scratch.get(), stream);
    }
    hipGraph_t graph = nullptr;
    const hipError_t end_status = hipStreamEndCapture(stream, &graph);
    if (!ok || end_status != hipSuccess || graph == nullptr) {
      if (graph != nullptr) {
        (void)hipGraphDestroy(graph);
      }
      return nullptr;
    }
    hipGraphExec_t exec = nullptr;
    const hipError_t inst_status =
        hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    (void)hipGraphDestroy(graph);
    if (inst_status != hipSuccess || exec == nullptr) {
      return nullptr;
    }
    decode_graphs.emplace(shared_capacity, exec);
    return exec;
  }

  std::uint32_t RunDecodeGraphSlot0(std::uint32_t input_token,
                                    std::uint32_t position) {
    const TextConfig& config = model.config.text;
    if (input_token >= config.vocab_size) {
      throw std::out_of_range("Qwen3-ASR generated token is out of range");
    }
    const std::size_t sequence = static_cast<std::size_t>(position) + 1U;
    const std::uint32_t bucket = SelectGraphBucket(sequence, maximum_tokens);
    hipGraphExec_t exec =
        bucket != 0U ? GetOrCaptureDecodeGraph(bucket) : nullptr;
    if (exec == nullptr) {
      PrepareToken(input_token);
      RunTokens(1U, position, nullptr);
      return SelectToken();
    }
    host_decode_params[0] = input_token;
    host_decode_params[1] = position;
    RequireHip(hipMemcpyAsync(
                   decode_graph_params.get(), host_decode_params.data(),
                   sizeof(host_decode_params), hipMemcpyHostToDevice, stream),
               "hipMemcpyAsync Qwen3-ASR decode graph params");
    RequireHip(hipGraphLaunch(exec, stream), "hipGraphLaunch Qwen3-ASR decode");
    std::uint32_t result = 0U;
    RequireHip(hipMemcpyAsync(&result, selected_token.get(), sizeof(result),
                              hipMemcpyDeviceToHost, stream),
               "hipMemcpyAsync Qwen3-ASR selected token");
    RequireHip(hipStreamSynchronize(stream),
               "hipStreamSynchronize Qwen3-ASR decode graph");
    RequireHip(hipGetLastError(), "Qwen3-ASR decode graph");
    return result;
  }

  std::uint32_t PrefillSlotDeviceImpl(std::size_t slot,
                                      std::span<const std::uint32_t> prompt_ids,
                                      const float* audio_embeddings,
                                      std::size_t audio_tokens) {
    const TextConfig& config = model.config.text;
    EnsureSlotCapacity(slot, prompt_ids.size());
    PreparePrompt(prompt_ids, audio_embeddings,
                  audio_tokens * config.hidden_size, audio_tokens,
                  hipMemcpyDeviceToDevice);
    RunTransformerLayersSlot(slot, prompt_ids.size(), 0U, nullptr);
    const auto* last_hidden = bfloat16_scratch.get() +
                              ((prompt_ids.size() - 1U) * config.hidden_size);
    Gemm(lm_head, last_hidden, logits.get(), 1U, config.vocab_size,
         config.hidden_size);
    LaunchTextRoundBfloat16(logits.get(), config.vocab_size, stream);
    slot_cache_tokens[slot] = prompt_ids.size();
    if (slot == 0U) {
      cache_tokens = prompt_ids.size();
    }
    return SelectToken();
  }

  void EnsurePackedBuffers(std::size_t tokens) {
    if (tokens <= packed_buffer_tokens) {
      return;
    }
    const TextConfig& config = model.config.text;
    const std::size_t q_dim =
        static_cast<std::size_t>(config.num_attention_heads) * config.head_dim;
    const std::size_t kv_dim =
        static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
    packed_hidden.Reset(tokens * config.hidden_size);
    packed_q.Reset(tokens * q_dim);
    packed_k.Reset(tokens * kv_dim);
    packed_v.Reset(tokens * kv_dim);
    packed_work.Reset(tokens *
                      std::max<std::size_t>(config.hidden_size, q_dim));
    packed_gate.Reset(tokens * config.intermediate_size);
    packed_up.Reset(tokens * config.intermediate_size);
    packed_bf16.Reset(tokens *
                      std::max(config.hidden_size, config.intermediate_size));
    packed_token_ids.Reset(tokens);
    packed_buffer_tokens = tokens;
  }

  void StageSlotPrefillDeviceImpl(std::size_t slot,
                                  std::span<const std::uint32_t> prompt_ids,
                                  const float* audio_embeddings,
                                  std::size_t audio_tokens) {
    const TextConfig& config = model.config.text;
    if (slot >= kMaxBatchSlots) {
      throw std::out_of_range("Qwen3-ASR decoder slot index out of range");
    }
    if (prompt_ids.empty() || prompt_ids.size() > maximum_tokens ||
        audio_embeddings == nullptr || audio_tokens == 0U) {
      throw std::invalid_argument("Qwen3-ASR text prompt shape is invalid");
    }
    std::size_t audio_offset = prompt_ids.size();
    std::size_t found_audio_tokens = 0U;
    for (std::size_t index = 0U; index < prompt_ids.size(); ++index) {
      if (prompt_ids[index] >= config.vocab_size) {
        throw std::out_of_range("Qwen3-ASR prompt token is out of range");
      }
      if (prompt_ids[index] == kAudioPadToken) {
        if (found_audio_tokens == 0U) {
          audio_offset = index;
        } else if (index != audio_offset + found_audio_tokens) {
          throw std::invalid_argument(
              "Qwen3-ASR audio prompt tokens must be contiguous");
        }
        ++found_audio_tokens;
      }
    }
    if (found_audio_tokens != audio_tokens) {
      throw std::invalid_argument(
          "Qwen3-ASR prompt/audio embedding count differs");
    }
    EnsureSlotCapacity(slot, prompt_ids.size());

    const std::size_t floats = audio_tokens * config.hidden_size;
    if (slot_audio_capacity[slot] < floats) {
      slot_audio_staging[slot].Reset(floats);
      slot_audio_capacity[slot] = floats;
    }
    RequireHip(
        hipMemcpyAsync(slot_audio_staging[slot].get(), audio_embeddings,
                       floats * sizeof(float), hipMemcpyDeviceToDevice, stream),
        "hipMemcpyAsync Qwen3-ASR stage audio embeddings");
    // Wait for the D2D staging copy before the caller reuses the audio
    // encoder's output buffer on a separate stream.
    RequireHip(hipStreamSynchronize(stream),
               "hipStreamSynchronize Qwen3-ASR stage audio embeddings");

    StagedPrefillSlot entry;
    entry.slot = slot;
    entry.prompt_ids.assign(prompt_ids.begin(), prompt_ids.end());
    entry.audio_offset = audio_offset;
    entry.audio_tokens = audio_tokens;
    staged_prefills.push_back(std::move(entry));
  }

  void ExecutePackedSubBatch(std::size_t begin, std::size_t end,
                             std::vector<std::uint32_t>* first_tokens) {
    const std::size_t count = end - begin;
    if (count == 1U) {
      const auto& item = staged_prefills[begin];
      first_tokens->push_back(PrefillSlotDeviceImpl(
          item.slot, item.prompt_ids, slot_audio_staging[item.slot].get(),
          item.audio_tokens));
      return;
    }

    const TextConfig& config = model.config.text;
    std::size_t total_tokens = 0U;
    std::array<std::size_t, kMaxBatchSlots> offsets{};
    for (std::size_t i = 0U; i < count; ++i) {
      offsets[i] = total_tokens;
      total_tokens += staged_prefills[begin + i].prompt_ids.size();
    }

    const bool use_existing = total_tokens <= maximum_tokens;
    if (!use_existing) {
      EnsurePackedBuffers(total_tokens);
    }
    float* p_hidden = use_existing ? hidden.get() : packed_hidden.get();
    float* p_q = use_existing ? q.get() : packed_q.get();
    float* p_k = use_existing ? k.get() : packed_k.get();
    float* p_v = use_existing ? v.get() : packed_v.get();
    float* p_work = use_existing ? attention.get() : packed_work.get();
    float* p_gate = use_existing ? gate.get() : packed_gate.get();
    float* p_up = use_existing ? up.get() : packed_up.get();
    hip_bfloat16* p_bf16 =
        use_existing ? bfloat16_scratch.get() : packed_bf16.get();
    std::uint32_t* p_ids =
        use_existing ? token_ids.get() : packed_token_ids.get();

    std::vector<std::uint32_t> combined_ids;
    combined_ids.reserve(total_tokens);
    for (std::size_t i = 0U; i < count; ++i) {
      const auto& item = staged_prefills[begin + i];
      combined_ids.insert(combined_ids.end(), item.prompt_ids.begin(),
                          item.prompt_ids.end());
    }
    RequireHip(hipMemcpyAsync(p_ids, combined_ids.data(),
                              total_tokens * sizeof(std::uint32_t),
                              hipMemcpyHostToDevice, stream),
               "hipMemcpyAsync Qwen3-ASR packed prompt ids");
    LaunchTextEmbeddingLookup(embedding, p_ids, p_hidden, total_tokens,
                              config.hidden_size, stream);
    for (std::size_t i = 0U; i < count; ++i) {
      const auto& item = staged_prefills[begin + i];
      const std::size_t elems = item.audio_tokens * config.hidden_size;
      float* dst =
          p_hidden + ((offsets[i] + item.audio_offset) * config.hidden_size);
      RequireHip(hipMemcpyAsync(dst, slot_audio_staging[item.slot].get(),
                                elems * sizeof(float), hipMemcpyDeviceToDevice,
                                stream),
                 "hipMemcpyAsync Qwen3-ASR packed audio embeddings");
      LaunchTextRoundBfloat16(dst, elems, stream);
    }

    const std::size_t q_dim =
        static_cast<std::size_t>(config.num_attention_heads) * config.head_dim;
    const std::size_t kv_dim =
        static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
    const std::size_t ffn_elements = total_tokens * config.intermediate_size;
    LaunchTextRMSNorm(p_hidden, layers.front().input_norm.values.get(), p_bf16,
                      total_tokens, config.hidden_size, config.rms_norm_eps,
                      stream);

    for (std::size_t layer = 0U; layer < layers.size(); ++layer) {
      if (cancellation && cancellation()) {
        throw std::runtime_error("Qwen3-ASR generation cancelled");
      }
      const LayerWeights& weights = layers[layer];
      const std::array<GemmProjection, 3> qkv{
          GemmProjection{.weights = weights.q, .output = p_q, .rows = q_dim},
          GemmProjection{.weights = weights.k, .output = p_k, .rows = kv_dim},
          GemmProjection{.weights = weights.v, .output = p_v, .rows = kv_dim}};
      GemmFused(qkv.data(), 3U, p_bf16, total_tokens, config.hidden_size);

      for (std::size_t i = 0U; i < count; ++i) {
        const auto& item = staged_prefills[begin + i];
        const std::size_t len = item.prompt_ids.size();
        const std::size_t tok_off = offsets[i];
        float* slot_keys = SlotKeyCache(item.slot);
        float* slot_values = SlotValueCache(item.slot);
        const auto slot_cap =
            static_cast<std::uint32_t>(SlotCapacity(item.slot));
        if (!LaunchTextQkNormRoPE(
                p_q + (tok_off * q_dim), p_k + (tok_off * kv_dim),
                p_v + (tok_off * kv_dim), weights.q_norm.values.get(),
                weights.k_norm.values.get(), len, config.num_attention_heads,
                config.num_key_value_heads, config.head_dim, 0U,
                config.rope_theta, config.rms_norm_eps, slot_keys, slot_values,
                static_cast<std::uint32_t>(layer), slot_cap, stream)) {
          throw std::runtime_error(
              "Qwen3-ASR packed q/k normalization shape is unsupported");
        }
        LaunchTextBatchedAttention(
            p_q + (tok_off * q_dim), slot_keys, slot_values,
            p_work + (tok_off * q_dim), p_bf16 + (tok_off * q_dim),
            static_cast<std::uint32_t>(layer), 0U, len, slot_cap,
            config.num_attention_heads, config.num_key_value_heads,
            config.head_dim, stream);
      }

      Gemm(weights.o, p_bf16, p_work, total_tokens, config.hidden_size, q_dim);
      LaunchTextResidualAddRMSNorm(
          p_hidden, p_work, weights.post_norm.values.get(), p_bf16,
          total_tokens, config.hidden_size, config.rms_norm_eps, stream);
      const std::array<GemmProjection, 2> gate_up{
          GemmProjection{.weights = weights.gate,
                         .output = p_gate,
                         .rows = config.intermediate_size},
          GemmProjection{.weights = weights.up,
                         .output = p_up,
                         .rows = config.intermediate_size}};
      GemmFused(gate_up.data(), 2U, p_bf16, total_tokens, config.hidden_size);
      LaunchTextSwiGLU(p_gate, p_up, p_bf16, ffn_elements, stream);
      Gemm(weights.down, p_bf16, p_work, total_tokens, config.hidden_size,
           config.intermediate_size);
      LaunchTextResidualAddRMSNorm(
          p_hidden, p_work,
          layer + 1U < layers.size()
              ? layers[layer + 1U].input_norm.values.get()
              : final_norm.values.get(),
          p_bf16, total_tokens, config.hidden_size, config.rms_norm_eps,
          stream);
    }

    if (packed_last_bf16.get() == nullptr) {
      packed_last_bf16.Reset(kMaxBatchSlots * config.hidden_size);
    }
    for (std::size_t i = 0U; i < count; ++i) {
      const auto& item = staged_prefills[begin + i];
      const std::size_t last_row = offsets[i] + item.prompt_ids.size() - 1U;
      RequireHip(
          hipMemcpyAsync(packed_last_bf16.get() + (i * config.hidden_size),
                         p_bf16 + (last_row * config.hidden_size),
                         config.hidden_size * sizeof(hip_bfloat16),
                         hipMemcpyDeviceToDevice, stream),
          "hipMemcpyAsync Qwen3-ASR packed last hidden");
    }

    EnsureBatchedLogits(count);
    const GemmProjection lm_proj{.weights = lm_head,
                                 .output = batched_logits.get(),
                                 .rows = config.vocab_size};
    GemmFusedBatchedDecode(&lm_proj, 1U, packed_last_bf16.get(), count,
                           config.hidden_size);
    LaunchTextRoundBfloat16(batched_logits.get(), count * config.vocab_size,
                            stream);
    for (std::size_t i = 0U; i < count; ++i) {
      LaunchTextArgmax(batched_logits.get() + (i * config.vocab_size),
                       batched_selected_tokens.get() + i, config.vocab_size,
                       argmax_scratch.get(), stream);
    }
    std::array<std::uint32_t, kMaxBatchSlots> selected{};
    RequireHip(hipMemcpyAsync(selected.data(), batched_selected_tokens.get(),
                              count * sizeof(std::uint32_t),
                              hipMemcpyDeviceToHost, stream),
               "hipMemcpyAsync Qwen3-ASR packed prefill tokens");
    RequireHip(hipStreamSynchronize(stream),
               "hipStreamSynchronize Qwen3-ASR packed prefill");
    RequireHip(hipGetLastError(), "Qwen3-ASR packed prefill");

    for (std::size_t i = 0U; i < count; ++i) {
      if (selected[i] >= config.vocab_size) {
        throw std::runtime_error(
            "Qwen3-ASR decoder produced non-finite packed prefill logits");
      }
      const auto& item = staged_prefills[begin + i];
      slot_cache_tokens[item.slot] = item.prompt_ids.size();
      if (item.slot == 0U) {
        cache_tokens = item.prompt_ids.size();
      }
      first_tokens->push_back(selected[i]);
    }
  }

  void ExecutePackedPrefillImpl(std::vector<std::uint32_t>* first_tokens) {
    first_tokens->clear();
    first_tokens->reserve(staged_prefills.size());
    std::size_t index = 0U;
    while (index < staged_prefills.size()) {
      std::size_t end = index + 1U;
      std::size_t sum = staged_prefills[index].prompt_ids.size();
      while (end < staged_prefills.size() &&
             sum + staged_prefills[end].prompt_ids.size() <=
                 kMaxPackedPrefillTokens) {
        sum += staged_prefills[end].prompt_ids.size();
        ++end;
      }
      ExecutePackedSubBatch(index, end, first_tokens);
      index = end;
    }
    staged_prefills.clear();
  }

  PrefixVerifyResult PrefillAndVerifyPrefixDeviceImpl(
      std::size_t slot, std::span<const std::uint32_t> prompt_ids,
      const float* audio_embeddings, std::size_t audio_tokens,
      std::span<const std::uint32_t> draft_ids) {
    const TextConfig& config = model.config.text;
    if (prompt_ids.empty() || prompt_ids.size() > maximum_tokens) {
      throw std::invalid_argument("Qwen3-ASR text prompt shape is invalid");
    }
    std::size_t valid_draft = 0U;
    const std::size_t max_draft = maximum_tokens - prompt_ids.size();
    while (valid_draft < draft_ids.size() && valid_draft < max_draft) {
      const std::uint32_t tok = draft_ids[valid_draft];
      if (tok >= config.vocab_size || tok == kAudioPadToken ||
          IsStopToken(tok)) {
        break;
      }
      ++valid_draft;
    }
    if (valid_draft == 0U) {
      const std::uint32_t first = PrefillSlotDeviceImpl(
          slot, prompt_ids, audio_embeddings, audio_tokens);
      return {.accepted = 0U, .next_token = first};
    }

    const std::size_t total_tokens = prompt_ids.size() + valid_draft;
    EnsureSlotCapacity(slot, total_tokens);
    std::vector<std::uint32_t> combined;
    combined.reserve(total_tokens);
    combined.insert(combined.end(), prompt_ids.begin(), prompt_ids.end());
    combined.insert(combined.end(), draft_ids.begin(),
                    draft_ids.begin() + valid_draft);

    PreparePrompt(combined, audio_embeddings, audio_tokens * config.hidden_size,
                  audio_tokens, hipMemcpyDeviceToDevice);
    RunTransformerLayersSlot(slot, total_tokens, 0U, nullptr);

    const std::size_t verify_count = valid_draft + 1U;
    std::size_t max_chunk = std::min(verify_count, kMaxVerifyLogitBatch);
    if (max_chunk > kMaxBatchSlots) {
      std::size_t bucket = 16U;
      while (bucket < max_chunk && bucket < kMaxVerifyLogitBatch) {
        bucket *= 2U;
      }
      max_chunk = std::min(bucket, kMaxVerifyLogitBatch);
    }
    EnsureBatchedLogits(max_chunk);
    EnsureVerifyTokens(verify_count);

    for (std::size_t offset = 0U; offset < verify_count;
         offset += kMaxVerifyLogitBatch) {
      if (cancellation && cancellation()) {
        throw std::runtime_error("Qwen3-ASR generation cancelled");
      }
      const std::size_t chunk =
          std::min(kMaxVerifyLogitBatch, verify_count - offset);
      const std::size_t row_start = prompt_ids.size() - 1U + offset;
      const auto* rows_in =
          bfloat16_scratch.get() + (row_start * config.hidden_size);
      const GemmProjection lm_proj{.weights = lm_head,
                                   .output = batched_logits.get(),
                                   .rows = config.vocab_size};
      if (chunk <= kMaxBatchSlots) {
        GemmFusedBatchedDecode(&lm_proj, 1U, rows_in, chunk,
                               config.hidden_size);
      } else {
        std::size_t launch_rows = chunk;
        for (const std::size_t bucket :
             {std::size_t{16U}, std::size_t{32U}, kMaxVerifyLogitBatch}) {
          if (bucket >= chunk && row_start + bucket <= maximum_tokens &&
              bucket <= batched_logits_rows) {
            launch_rows = bucket;
            break;
          }
        }
        Gemm(lm_head, rows_in, batched_logits.get(), launch_rows,
             config.vocab_size, config.hidden_size);
      }
      LaunchTextRoundBfloat16(batched_logits.get(), chunk * config.vocab_size,
                              stream);
      for (std::size_t row = 0U; row < chunk; ++row) {
        LaunchTextArgmax(batched_logits.get() + (row * config.vocab_size),
                         verify_tokens.get() + offset + row, config.vocab_size,
                         argmax_scratch.get(), stream);
      }
    }

    std::vector<std::uint32_t> predicted(verify_count);
    RequireHip(hipMemcpyAsync(predicted.data(), verify_tokens.get(),
                              verify_count * sizeof(std::uint32_t),
                              hipMemcpyDeviceToHost, stream),
               "hipMemcpyAsync Qwen3-ASR verified tokens");
    RequireHip(hipStreamSynchronize(stream),
               "hipStreamSynchronize Qwen3-ASR prefix verify");
    RequireHip(hipGetLastError(), "Qwen3-ASR prefix verification");

    std::size_t accepted = 0U;
    while (accepted < valid_draft) {
      const std::uint32_t tok = predicted[accepted];
      if (tok >= config.vocab_size) {
        throw std::runtime_error(
            "Qwen3-ASR decoder produced non-finite verify logits");
      }
      if (tok != draft_ids[accepted] || IsStopToken(tok)) {
        break;
      }
      ++accepted;
    }
    const std::uint32_t next_token = predicted[accepted];
    if (next_token >= config.vocab_size) {
      throw std::runtime_error(
          "Qwen3-ASR decoder produced non-finite verify logits");
    }
    slot_cache_tokens[slot] = prompt_ids.size() + accepted;
    if (slot == 0U) {
      cache_tokens = slot_cache_tokens[0];
    }
    return {.accepted = accepted, .next_token = next_token};
  }

  void DecodeStepBatchImpl(std::span<const std::size_t> slots,
                           std::span<const std::uint32_t> input_tokens,
                           std::span<std::uint32_t> next_tokens) {
    const std::size_t batch = slots.size();
    if (batch == 0U || batch > kMaxBatchSlots || batch > maximum_tokens ||
        input_tokens.size() != batch || next_tokens.size() != batch) {
      throw std::invalid_argument("Qwen3-ASR batched decode shape is invalid");
    }
    if (cancellation && cancellation()) {
      throw std::runtime_error("Qwen3-ASR generation cancelled");
    }
    if (batch == 1U && slots[0] == 0U) {
      const std::size_t pos = slot_cache_tokens[0];
      if (pos >= maximum_tokens) {
        throw std::length_error("Qwen3-ASR generation exceeds KV capacity");
      }
      next_tokens[0] =
          RunDecodeGraphSlot0(input_tokens[0], static_cast<std::uint32_t>(pos));
      slot_cache_tokens[0] = pos + 1U;
      cache_tokens = slot_cache_tokens[0];
      return;
    }

    const TextConfig& config = model.config.text;
    TextSlotAttentionArgs slot_args{};
    slot_args.slots = static_cast<std::uint32_t>(batch);
    std::uint32_t max_sequence = 0U;
    std::array<bool, kMaxBatchSlots> seen_slots{};
    for (std::size_t b = 0U; b < batch; ++b) {
      const std::size_t slot = slots[b];
      if (slot >= kMaxBatchSlots || seen_slots[slot]) {
        throw std::out_of_range("Qwen3-ASR decode slot out of range");
      }
      seen_slots[slot] = true;
      if (input_tokens[b] >= config.vocab_size) {
        throw std::out_of_range("Qwen3-ASR generated token is out of range");
      }
      const std::size_t pos = slot_cache_tokens[slot];
      if (pos >= maximum_tokens) {
        throw std::length_error("Qwen3-ASR generation exceeds KV capacity");
      }
      if (slot != 0U && pos >= SlotCapacity(slot)) {
        GrowSlotForDecode(slot, pos + 1U);
      }
      const std::size_t cap = SlotCapacity(slot);
      if (pos >= cap) {
        throw std::length_error("Qwen3-ASR generation exceeds KV capacity");
      }
      slot_args.key_caches[b] = SlotKeyCache(slot);
      slot_args.value_caches[b] = SlotValueCache(slot);
      slot_args.positions[b] = static_cast<std::uint32_t>(pos);
      slot_args.capacities[b] = static_cast<std::uint32_t>(cap);
      max_sequence =
          std::max(max_sequence, static_cast<std::uint32_t>(pos + 1U));
    }

    RequireHip(hipMemcpyAsync(token_ids.get(), input_tokens.data(),
                              batch * sizeof(std::uint32_t),
                              hipMemcpyHostToDevice, stream),
               "hipMemcpyAsync Qwen3-ASR batched tokens");
    LaunchTextEmbeddingLookup(embedding, token_ids.get(), hidden.get(), batch,
                              config.hidden_size, stream);
    LaunchTextRMSNorm(hidden.get(), layers.front().input_norm.values.get(),
                      bfloat16_scratch.get(), batch, config.hidden_size,
                      config.rms_norm_eps, stream);

    const std::size_t ffn_elements = batch * config.intermediate_size;
    for (std::size_t layer = 0U; layer < layers.size(); ++layer) {
      if (cancellation && cancellation()) {
        throw std::runtime_error("Qwen3-ASR generation cancelled");
      }
      const LayerWeights& weights = layers[layer];
      const std::array<GemmProjection, 3> qkv{
          GemmProjection{.weights = weights.q,
                         .output = q.get(),
                         .rows = config.num_attention_heads * config.head_dim},
          GemmProjection{.weights = weights.k,
                         .output = k.get(),
                         .rows = config.num_key_value_heads * config.head_dim},
          GemmProjection{.weights = weights.v,
                         .output = v.get(),
                         .rows = config.num_key_value_heads * config.head_dim}};
      GemmFusedBatchedDecode(qkv.data(), 3U, bfloat16_scratch.get(), batch,
                             config.hidden_size);
      if (!LaunchTextQkNormRoPEBatched(
              q.get(), k.get(), v.get(), weights.q_norm.values.get(),
              weights.k_norm.values.get(), config.num_attention_heads,
              config.num_key_value_heads, config.head_dim, config.rope_theta,
              config.rms_norm_eps, slot_args, static_cast<std::uint32_t>(layer),
              stream)) {
        throw std::runtime_error(
            "Qwen3-ASR batched q/k normalization shape is unsupported");
      }
      if (!LaunchTextAttentionBatched(
              q.get(), attention.get(), bfloat16_scratch.get(), slot_args,
              static_cast<std::uint32_t>(layer), config.num_attention_heads,
              config.num_key_value_heads, config.head_dim, max_sequence,
              stream)) {
        const std::size_t q_stride =
            static_cast<std::size_t>(config.num_attention_heads) *
            config.head_dim;
        for (std::size_t b = 0U; b < batch; ++b) {
          const float* q_slot = q.get() + (b * q_stride);
          float* attn_slot = attention.get() + (b * q_stride);
          hip_bfloat16* bf16_slot = bfloat16_scratch.get() + (b * q_stride);
          if (!LaunchTextDecodeAttention(
                  q_slot, slot_args.key_caches[b], slot_args.value_caches[b],
                  attn_slot, bf16_slot, static_cast<std::uint32_t>(layer),
                  slot_args.positions[b], slot_args.capacities[b],
                  config.num_attention_heads, config.num_key_value_heads,
                  config.head_dim, stream)) {
            LaunchTextBatchedAttention(
                q_slot, slot_args.key_caches[b], slot_args.value_caches[b],
                attn_slot, bf16_slot, static_cast<std::uint32_t>(layer),
                slot_args.positions[b], 1U, slot_args.capacities[b],
                config.num_attention_heads, config.num_key_value_heads,
                config.head_dim, stream);
          }
        }
      }
      const GemmProjection o_proj{.weights = weights.o,
                                  .output = projection.get(),
                                  .rows = config.hidden_size};
      GemmFusedBatchedDecode(&o_proj, 1U, bfloat16_scratch.get(), batch,
                             config.num_attention_heads * config.head_dim);
      LaunchTextResidualAddRMSNorm(
          hidden.get(), projection.get(), weights.post_norm.values.get(),
          bfloat16_scratch.get(), batch, config.hidden_size,
          config.rms_norm_eps, stream);
      const std::array<GemmProjection, 2> gate_up{
          GemmProjection{.weights = weights.gate,
                         .output = gate.get(),
                         .rows = config.intermediate_size},
          GemmProjection{.weights = weights.up,
                         .output = up.get(),
                         .rows = config.intermediate_size}};
      GemmFusedBatchedDecode(gate_up.data(), 2U, bfloat16_scratch.get(), batch,
                             config.hidden_size);
      LaunchTextSwiGLU(gate.get(), up.get(), bfloat16_scratch.get(),
                       ffn_elements, stream);
      const GemmProjection down_proj{.weights = weights.down,
                                     .output = feed_forward.get(),
                                     .rows = config.hidden_size};
      GemmFusedBatchedDecode(&down_proj, 1U, bfloat16_scratch.get(), batch,
                             config.intermediate_size);
      LaunchTextResidualAddRMSNorm(
          hidden.get(), feed_forward.get(),
          layer + 1U < layers.size()
              ? layers[layer + 1U].input_norm.values.get()
              : final_norm.values.get(),
          bfloat16_scratch.get(), batch, config.hidden_size,
          config.rms_norm_eps, stream);
    }

    float* out_logits = logits.get();
    if (batch > 1U) {
      EnsureBatchedLogits(batch);
      out_logits = batched_logits.get();
    }
    const GemmProjection lm_proj{
        .weights = lm_head, .output = out_logits, .rows = config.vocab_size};
    GemmFusedBatchedDecode(&lm_proj, 1U, bfloat16_scratch.get(), batch,
                           config.hidden_size);
    LaunchTextRoundBfloat16(out_logits, batch * config.vocab_size, stream);
    for (std::size_t b = 0U; b < batch; ++b) {
      LaunchTextArgmax(out_logits + (b * config.vocab_size),
                       batched_selected_tokens.get() + b, config.vocab_size,
                       argmax_scratch.get(), stream);
    }
    RequireHip(hipMemcpyAsync(next_tokens.data(), batched_selected_tokens.get(),
                              batch * sizeof(std::uint32_t),
                              hipMemcpyDeviceToHost, stream),
               "hipMemcpyAsync Qwen3-ASR batched selected tokens");
    RequireHip(hipStreamSynchronize(stream),
               "hipStreamSynchronize Qwen3-ASR batched decode");
    RequireHip(hipGetLastError(), "Qwen3-ASR batched decode");

    for (std::size_t b = 0U; b < batch; ++b) {
      ++slot_cache_tokens[slots[b]];
    }
    cache_tokens = slot_cache_tokens[0];
  }

  void Prefill(std::span<const std::uint32_t> prompt_ids,
               std::span<const float> audio_embeddings,
               std::size_t audio_tokens, TextDecoderTrace* trace) {
    PreparePrompt(prompt_ids, audio_embeddings.data(), audio_embeddings.size(),
                  audio_tokens, hipMemcpyHostToDevice);
    RunTokens(prompt_ids.size(), 0U,
              trace != nullptr ? &trace->layer0 : nullptr);
    cache_tokens = prompt_ids.size();
    slot_cache_tokens[0] = prompt_ids.size();
    if (trace != nullptr) {
      trace->logits.resize(model.config.text.vocab_size);
      RequireHip(hipMemcpyAsync(trace->logits.data(), logits.get(),
                                trace->logits.size() * sizeof(float),
                                hipMemcpyDeviceToHost, stream),
                 "hipMemcpyAsync Qwen3-ASR prefill logits");
      RequireHip(hipStreamSynchronize(stream),
                 "hipStreamSynchronize Qwen3-ASR prefill");
      RequireHip(hipGetLastError(), "Qwen3-ASR text prefill");
    }
  }

  void PrefillDevice(std::span<const std::uint32_t> prompt_ids,
                     const float* audio_embeddings, std::size_t audio_tokens) {
    PreparePrompt(prompt_ids, audio_embeddings,
                  audio_tokens * model.config.text.hidden_size, audio_tokens,
                  hipMemcpyDeviceToDevice);
    RunTokens(prompt_ids.size(), 0U, nullptr);
    cache_tokens = prompt_ids.size();
    slot_cache_tokens[0] = prompt_ids.size();
  }

  std::uint32_t SelectToken() {
    LaunchTextArgmax(logits.get(), selected_token.get(),
                     model.config.text.vocab_size, argmax_scratch.get(),
                     stream);
    std::uint32_t result = 0U;
    RequireHip(hipMemcpyAsync(&result, selected_token.get(), sizeof(result),
                              hipMemcpyDeviceToHost, stream),
               "hipMemcpyAsync Qwen3-ASR selected token");
    RequireHip(hipStreamSynchronize(stream),
               "hipStreamSynchronize Qwen3-ASR selected token");
    RequireHip(hipGetLastError(), "Qwen3-ASR text generation");
    return result;
  }

  std::uint32_t DecodeAndSelect(std::uint32_t input_token) {
    if (cache_tokens >= maximum_tokens) {
      throw std::length_error("Qwen3-ASR generation exceeds KV capacity");
    }
    const std::uint32_t next = RunDecodeGraphSlot0(
        input_token, static_cast<std::uint32_t>(cache_tokens));
    ++cache_tokens;
    slot_cache_tokens[0] = cache_tokens;
    return next;
  }

  LoadResult model;
  std::size_t maximum_tokens;
  CancellationCheck cancellation;
  std::size_t cache_tokens{0U};
  std::array<std::size_t, kMaxBatchSlots> slot_cache_tokens{};
  std::array<ExtraSlotCache, kMaxBatchSlots - 1U> extra_slots;
  std::vector<std::unique_ptr<DeviceRegion>> weight_regions;
  std::vector<LayerWeights> layers;
  DeviceNorm final_norm;
  const void* embedding{nullptr};
  const void* lm_head{nullptr};
  hipStream_t stream{nullptr};
  hipblasHandle_t blas{nullptr};
  std::unique_ptr<GemmLt> prefill_lt;
  DeviceBuffer<float> hidden;
  DeviceBuffer<float> q;
  DeviceBuffer<float> k;
  DeviceBuffer<float> v;
  DeviceBuffer<float> attention;
  DeviceBuffer<float> projection;
  DeviceBuffer<float> gate;
  DeviceBuffer<float> up;
  DeviceBuffer<float> feed_forward;
  DeviceBuffer<hip_bfloat16> bfloat16_scratch;
  DeviceBuffer<float> gemv_input;
  DeviceBuffer<float> key_cache;
  DeviceBuffer<float> value_cache;
  DeviceBuffer<float> logits;
  DeviceBuffer<float> batched_logits;
  std::size_t batched_logits_rows{0U};
  DeviceBuffer<float> argmax_scratch;
  DeviceBuffer<std::uint32_t> token_ids;
  DeviceBuffer<std::uint32_t> selected_token;
  DeviceBuffer<std::uint32_t> decode_graph_params;
  DeviceBuffer<std::uint32_t> batched_selected_tokens;
  DeviceBuffer<std::uint32_t> verify_tokens;
  std::size_t verify_tokens_capacity{0U};
  std::array<std::uint32_t, 2> host_decode_params{};
  std::unordered_map<std::uint32_t, hipGraphExec_t> decode_graphs;
  std::vector<StagedPrefillSlot> staged_prefills;
  std::array<DeviceBuffer<float>, kMaxBatchSlots> slot_audio_staging;
  std::array<std::size_t, kMaxBatchSlots> slot_audio_capacity{};
  DeviceBuffer<float> packed_hidden;
  DeviceBuffer<float> packed_q;
  DeviceBuffer<float> packed_k;
  DeviceBuffer<float> packed_v;
  DeviceBuffer<float> packed_work;
  DeviceBuffer<float> packed_gate;
  DeviceBuffer<float> packed_up;
  DeviceBuffer<hip_bfloat16> packed_bf16;
  DeviceBuffer<hip_bfloat16> packed_last_bf16;
  DeviceBuffer<std::uint32_t> packed_token_ids;
  std::size_t packed_buffer_tokens{0U};
};

TextDecoderHipRuntime::TextDecoderHipRuntime(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

TextDecoderHipRuntime::~TextDecoderHipRuntime() = default;

std::unique_ptr<TextDecoderHipRuntime> TextDecoderHipRuntime::Create(
    const std::string& model_root, std::size_t maximum_tokens,
    std::string* error) {
  try {
    LoadResult loaded = LoadModelDirectory(model_root);
    if (!loaded.ok) {
      SetError(error, std::move(loaded.error));
      return nullptr;
    }
    return std::unique_ptr<TextDecoderHipRuntime>(new TextDecoderHipRuntime(
        std::make_unique<Impl>(std::move(loaded), maximum_tokens)));
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return nullptr;
  }
}

bool TextDecoderHipRuntime::Prefill(std::span<const std::uint32_t> prompt_ids,
                                    std::span<const float> audio_embeddings,
                                    std::size_t audio_tokens,
                                    TextDecoderTrace* output,
                                    std::string* error) {
  if (output == nullptr) {
    SetError(error, "Qwen3-ASR text trace output must not be null");
    return false;
  }
  *output = {};
  try {
    impl_->Prefill(prompt_ids, audio_embeddings, audio_tokens, output);
    return true;
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return false;
  }
}

bool TextDecoderHipRuntime::Generate(std::span<const std::uint32_t> prompt_ids,
                                     std::span<const float> audio_embeddings,
                                     std::size_t audio_tokens,
                                     std::size_t maximum_new_tokens,
                                     std::vector<std::uint32_t>* generated_ids,
                                     std::string* error) {
  if (generated_ids == nullptr) {
    SetError(error, "Qwen3-ASR generated-token output must not be null");
    return false;
  }
  generated_ids->clear();
  if (maximum_new_tokens == 0U) {
    return true;
  }
  try {
    if (prompt_ids.size() + maximum_new_tokens > impl_->maximum_tokens) {
      throw std::length_error(
          "Qwen3-ASR requested generation exceeds KV capacity");
    }
    impl_->Prefill(prompt_ids, audio_embeddings, audio_tokens, nullptr);
    std::uint32_t token = impl_->SelectToken();
    if (token >= impl_->model.config.text.vocab_size) {
      throw std::runtime_error(
          "Qwen3-ASR decoder produced non-finite prefill logits");
    }
    generated_ids->push_back(token);
    while (!IsStopToken(token) && generated_ids->size() < maximum_new_tokens) {
      token = impl_->DecodeAndSelect(token);
      if (token >= impl_->model.config.text.vocab_size) {
        throw std::runtime_error(
            "Qwen3-ASR decoder produced non-finite logits at generation "
            "step " +
            std::to_string(generated_ids->size()));
      }
      generated_ids->push_back(token);
    }
    return true;
  } catch (const std::exception& exception) {
    (void)hipStreamSynchronize(impl_->stream);
    generated_ids->clear();
    SetError(error, exception.what());
    return false;
  }
}

bool TextDecoderHipRuntime::GenerateDevice(
    std::span<const std::uint32_t> prompt_ids,
    const float* audio_embeddings_device, std::size_t audio_tokens,
    std::size_t maximum_new_tokens, std::vector<std::uint32_t>* generated_ids,
    std::string* error,
    const std::function<bool(std::span<const std::uint32_t>)>& on_tokens,
    const CancellationCheck& is_cancelled) {
  if (generated_ids == nullptr) {
    SetError(error, "Qwen3-ASR generated-token output must not be null");
    return false;
  }
  generated_ids->clear();
  if (maximum_new_tokens == 0U) {
    return true;
  }
  impl_->cancellation = is_cancelled;
  struct ClearCancellation {
    Impl* impl;
    ~ClearCancellation() { impl->cancellation = {}; }
  } clear{impl_.get()};
  try {
    if (prompt_ids.size() > impl_->maximum_tokens ||
        maximum_new_tokens > impl_->maximum_tokens - prompt_ids.size()) {
      throw std::length_error(
          "Qwen3-ASR requested generation exceeds KV capacity");
    }
    impl_->PrefillDevice(prompt_ids, audio_embeddings_device, audio_tokens);
    std::uint32_t token = impl_->SelectToken();
    if (token >= impl_->model.config.text.vocab_size) {
      throw std::runtime_error(
          "Qwen3-ASR decoder produced non-finite prefill logits");
    }
    generated_ids->push_back(token);
    if (on_tokens && !on_tokens(*generated_ids)) {
      throw std::runtime_error("Qwen3-ASR generation cancelled");
    }
    while (!IsStopToken(token) && generated_ids->size() < maximum_new_tokens) {
      token = impl_->DecodeAndSelect(token);
      if (token >= impl_->model.config.text.vocab_size) {
        throw std::runtime_error(
            "Qwen3-ASR decoder produced non-finite logits at generation "
            "step " +
            std::to_string(generated_ids->size()));
      }
      generated_ids->push_back(token);
      if (on_tokens && !on_tokens(*generated_ids)) {
        throw std::runtime_error("Qwen3-ASR generation cancelled");
      }
    }
    return true;
  } catch (const std::exception& exception) {
    (void)hipStreamSynchronize(impl_->stream);
    generated_ids->clear();
    SetError(error, exception.what());
    return false;
  }
}

bool TextDecoderHipRuntime::PrefillSlotDevice(
    std::size_t slot, std::span<const std::uint32_t> prompt_ids,
    const float* audio_embeddings_device, std::size_t audio_tokens,
    std::uint32_t* first_token, std::string* error,
    const CancellationCheck& is_cancelled) {
  if (first_token == nullptr) {
    SetError(error, "Qwen3-ASR first-token output must not be null");
    return false;
  }
  impl_->cancellation = is_cancelled;
  struct ClearCancellation {
    Impl* impl;
    ~ClearCancellation() { impl->cancellation = {}; }
  } clear{impl_.get()};
  try {
    const std::uint32_t token = impl_->PrefillSlotDeviceImpl(
        slot, prompt_ids, audio_embeddings_device, audio_tokens);
    if (token >= impl_->model.config.text.vocab_size) {
      throw std::runtime_error(
          "Qwen3-ASR decoder produced non-finite prefill logits");
    }
    *first_token = token;
    return true;
  } catch (const std::exception& exception) {
    (void)hipStreamSynchronize(impl_->stream);
    SetError(error, exception.what());
    return false;
  }
}

void TextDecoderHipRuntime::BeginPackedPrefill() {
  impl_->staged_prefills.clear();
}

bool TextDecoderHipRuntime::StageSlotPrefillDevice(
    std::size_t slot, std::span<const std::uint32_t> prompt_ids,
    const float* audio_embeddings_device, std::size_t audio_tokens,
    std::string* error) {
  try {
    impl_->StageSlotPrefillDeviceImpl(slot, prompt_ids, audio_embeddings_device,
                                      audio_tokens);
    return true;
  } catch (const std::exception& exception) {
    (void)hipStreamSynchronize(impl_->stream);
    SetError(error, exception.what());
    return false;
  }
}

bool TextDecoderHipRuntime::ExecutePackedPrefill(
    std::vector<std::uint32_t>* first_tokens, std::string* error,
    const CancellationCheck& is_cancelled) {
  if (first_tokens == nullptr) {
    SetError(error, "Qwen3-ASR packed prefill output must not be null");
    return false;
  }
  impl_->cancellation = is_cancelled;
  struct ClearCancellation {
    Impl* impl;
    ~ClearCancellation() { impl->cancellation = {}; }
  } clear{impl_.get()};
  try {
    impl_->ExecutePackedPrefillImpl(first_tokens);
    return true;
  } catch (const std::exception& exception) {
    (void)hipStreamSynchronize(impl_->stream);
    impl_->staged_prefills.clear();
    first_tokens->clear();
    SetError(error, exception.what());
    return false;
  }
}

bool TextDecoderHipRuntime::PrefillAndVerifyPrefixDevice(
    std::size_t slot, std::span<const std::uint32_t> prompt_ids,
    const float* audio_embeddings_device, std::size_t audio_tokens,
    std::span<const std::uint32_t> draft_ids, PrefixVerifyResult* result,
    std::string* error, const CancellationCheck& is_cancelled) {
  if (result == nullptr) {
    SetError(error, "Qwen3-ASR prefix-verify output must not be null");
    return false;
  }
  *result = {};
  impl_->cancellation = is_cancelled;
  struct ClearCancellation {
    Impl* impl;
    ~ClearCancellation() { impl->cancellation = {}; }
  } clear{impl_.get()};
  try {
    *result = impl_->PrefillAndVerifyPrefixDeviceImpl(
        slot, prompt_ids, audio_embeddings_device, audio_tokens, draft_ids);
    return true;
  } catch (const std::exception& exception) {
    (void)hipStreamSynchronize(impl_->stream);
    *result = {};
    SetError(error, exception.what());
    return false;
  }
}

bool TextDecoderHipRuntime::DecodeStepBatch(
    std::span<const std::size_t> slots,
    std::span<const std::uint32_t> input_tokens,
    std::span<std::uint32_t> next_tokens, std::string* error,
    const CancellationCheck& is_cancelled) {
  impl_->cancellation = is_cancelled;
  struct ClearCancellation {
    Impl* impl;
    ~ClearCancellation() { impl->cancellation = {}; }
  } clear{impl_.get()};
  try {
    impl_->DecodeStepBatchImpl(slots, input_tokens, next_tokens);
    return true;
  } catch (const std::exception& exception) {
    (void)hipStreamSynchronize(impl_->stream);
    SetError(error, exception.what());
    return false;
  }
}

void TextDecoderHipRuntime::ReleaseExtraSlots() {
  impl_->ReleaseExtraSlotsImpl();
}

std::size_t TextDecoderHipRuntime::VocabSize() const noexcept {
  return impl_->model.config.text.vocab_size;
}

}  // namespace gufo::models::qwen3_asr::hip

#else

namespace gufo::models::qwen3_asr::hip {

TextDecoderHipRuntime::~TextDecoderHipRuntime() = default;

std::unique_ptr<TextDecoderHipRuntime> TextDecoderHipRuntime::Create(
    const std::string&, std::size_t, std::string* error) {
  if (error != nullptr) {
    *error = "Qwen3-ASR text decoder requires ENGINE_ENABLE_HIP";
  }
  return nullptr;
}

bool TextDecoderHipRuntime::Prefill(std::span<const std::uint32_t>,
                                    std::span<const float>, std::size_t,
                                    TextDecoderTrace*, std::string* error) {
  if (error != nullptr) {
    *error = "Qwen3-ASR text decoder requires ENGINE_ENABLE_HIP";
  }
  return false;
}

bool TextDecoderHipRuntime::Generate(std::span<const std::uint32_t>,
                                     std::span<const float>, std::size_t,
                                     std::size_t, std::vector<std::uint32_t>*,
                                     std::string* error) {
  if (error != nullptr) {
    *error = "Qwen3-ASR text decoder requires ENGINE_ENABLE_HIP";
  }
  return false;
}

bool TextDecoderHipRuntime::GenerateDevice(
    std::span<const std::uint32_t>, const float*, std::size_t, std::size_t,
    std::vector<std::uint32_t>*, std::string* error,
    const std::function<bool(std::span<const std::uint32_t>)>&,
    const CancellationCheck&) {
  if (error != nullptr) {
    *error = "Qwen3-ASR text decoder requires ENGINE_ENABLE_HIP";
  }
  return false;
}

bool TextDecoderHipRuntime::PrefillSlotDevice(
    std::size_t, std::span<const std::uint32_t>, const float*, std::size_t,
    std::uint32_t*, std::string* error, const CancellationCheck&) {
  if (error != nullptr) {
    *error = "Qwen3-ASR text decoder requires ENGINE_ENABLE_HIP";
  }
  return false;
}

void TextDecoderHipRuntime::BeginPackedPrefill() {}

bool TextDecoderHipRuntime::StageSlotPrefillDevice(
    std::size_t, std::span<const std::uint32_t>, const float*, std::size_t,
    std::string* error) {
  if (error != nullptr) {
    *error = "Qwen3-ASR text decoder requires ENGINE_ENABLE_HIP";
  }
  return false;
}

bool TextDecoderHipRuntime::ExecutePackedPrefill(std::vector<std::uint32_t>*,
                                                 std::string* error,
                                                 const CancellationCheck&) {
  if (error != nullptr) {
    *error = "Qwen3-ASR text decoder requires ENGINE_ENABLE_HIP";
  }
  return false;
}

bool TextDecoderHipRuntime::PrefillAndVerifyPrefixDevice(
    std::size_t, std::span<const std::uint32_t>, const float*, std::size_t,
    std::span<const std::uint32_t>, PrefixVerifyResult*, std::string* error,
    const CancellationCheck&) {
  if (error != nullptr) {
    *error = "Qwen3-ASR text decoder requires ENGINE_ENABLE_HIP";
  }
  return false;
}

bool TextDecoderHipRuntime::DecodeStepBatch(std::span<const std::size_t>,
                                            std::span<const std::uint32_t>,
                                            std::span<std::uint32_t>,
                                            std::string* error,
                                            const CancellationCheck&) {
  if (error != nullptr) {
    *error = "Qwen3-ASR text decoder requires ENGINE_ENABLE_HIP";
  }
  return false;
}

void TextDecoderHipRuntime::ReleaseExtraSlots() {}

std::size_t TextDecoderHipRuntime::VocabSize() const noexcept {
  return 0U;
}

}  // namespace gufo::models::qwen3_asr::hip

#endif
