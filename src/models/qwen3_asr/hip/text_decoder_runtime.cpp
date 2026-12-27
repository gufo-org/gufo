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
#include <gufo/ext/experimental/buffer_sink.hpp>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <gufo/ext/mapped_prefetch.hpp>
#include <initializer_list>
#include <limits>
#include <memory>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/families/qwen/eager/causal_attention.hpp"
#include "src/families/qwen/eager/decode_program.hpp"
#include "src/families/qwen/eager/packed_rows.hpp"
#include "src/families/qwen/eager/tiled_gemm.hpp"
#include "src/models/qwen3_asr/hip/blas.hpp"
#include "src/models/qwen3_asr/hip/draft_decoder.hpp"
#include "src/models/qwen3_asr/hip/text_ops.hpp"
#include "src/models/qwen3_asr/loader.hpp"

namespace gufo::models::qwen3_asr::hip {
namespace {

namespace eager = ::gufo::qwen::eager;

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

  /// With `counting` the request is only added up and there is no memory.
  void Reset(std::size_t count, gufo::hip::BufferSink* counting = nullptr) {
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
    if (counting != nullptr) {
      (void)counting->Loose(&data_, count * sizeof(Element), "buffer");
      count_ = count;
      return;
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
    if (allocation_ != nullptr) {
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

  /// Sets device memory for `region` aside, for `Load` to fill. With
  /// `counting` there is none, and Resolve() gives the addresses in the file
  /// for those on the device, to tell the tensors apart.
  void Reserve(MappedRegion region, gufo::hip::BufferSink* counting = nullptr) {
    host_ = region.data;
    size_ = region.size;
    constexpr std::size_t kLoadAlignment = 16U;
    const std::size_t shift =
        (kLoadAlignment - (region.payload_offset % kLoadAlignment)) %
        kLoadAlignment;
    if (counting != nullptr) {
      (void)counting->Loose(&allocation_, size_ + shift, "weights");
      device_ = const_cast<std::byte*>(host_);
      return;
    }
    if (hipMalloc(&allocation_, size_ + shift) != hipSuccess) {
      allocation_ = nullptr;
      return;
    }
    device_ = static_cast<std::byte*>(allocation_) + shift;
  }

  /// The memory set aside, for any use until `Load`.
  [[nodiscard]] std::span<std::byte> reserved() const noexcept {
    return {static_cast<std::byte*>(allocation_),
            allocation_ != nullptr ? size_ : 0U};
  }

  /// Copies the region with `upload` when there is memory for it, or else has
  /// the GPU read the mapping.
  [[nodiscard]] bool Load(gufo::hip::WeightUpload* upload) {
    // Never expose the file mapping to HIP's pageable-copy registration cache:
    // its HMM restore work can repopulate pages after MADV_DONTNEED.
    std::string error;
    if (allocation_ != nullptr && upload != nullptr &&
        upload->CopyMapped(host_, size_, device_, &error) &&
        upload->Finish(&error)) {
      return true;
    }
    if (allocation_ != nullptr) {
      (void)hipFree(allocation_);
    }
    allocation_ = nullptr;
    device_ = nullptr;
    return TryMap();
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

  const std::byte* host_{nullptr};
  void* device_{nullptr};
  void* allocation_{nullptr};
  std::size_t size_{0U};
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
                      hipStream_t stream, gufo::hip::BufferSink* counting) {
  const std::array<std::uint64_t, 1> shape{static_cast<std::uint64_t>(size)};
  const void* source = ResolveTensor(store, regions, name, shape);
  DeviceNorm result{DeviceBuffer<float>(size, counting)};
  if (counting != nullptr)
    return result;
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

static_assert(kTextMaxBatchSlots == TextDecoderHipRuntime::kMaxBatchSlots,
              "TextDecoderHipRuntime and text_ops batch limits must match");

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

struct ExtraSlotCache {
  std::size_t capacity{0U};
  DeviceBuffer<float> key_cache;
  DeviceBuffer<float> value_cache;
};

}  // namespace

struct TextDecoderHipRuntime::Impl {
  /// With `load_count` it goes through the load without a device and adds up
  /// what the load would take. Such an object serves nothing else.
  Impl(LoadResult loaded, std::size_t token_capacity,
       gufo::hip::LoadCount* load_count = nullptr)
      : count(load_count),
        model(std::move(loaded)),
        maximum_tokens(token_capacity),
        hidden(token_capacity * model.config.text.hidden_size, BufferCount()),
        q(token_capacity * model.config.text.num_attention_heads *
              model.config.text.head_dim,
          BufferCount()),
        k(token_capacity * model.config.text.num_key_value_heads *
              model.config.text.head_dim,
          BufferCount()),
        v(token_capacity * model.config.text.num_key_value_heads *
              model.config.text.head_dim,
          BufferCount()),
        attention(token_capacity * model.config.text.hidden_size,
                  BufferCount()),
        projection(token_capacity * model.config.text.hidden_size,
                   BufferCount()),
        gate(token_capacity * model.config.text.intermediate_size,
             BufferCount()),
        up(token_capacity * model.config.text.intermediate_size, BufferCount()),
        feed_forward(token_capacity * model.config.text.hidden_size,
                     BufferCount()),
        bfloat16_scratch(eager::TiledGemmTokenCapacity(token_capacity) *
                             std::max(model.config.text.hidden_size,
                                      model.config.text.intermediate_size),
                         BufferCount()),
        gemv_input(std::max(model.config.text.hidden_size,
                            model.config.text.intermediate_size),
                   BufferCount()),
        key_cache(
            static_cast<std::size_t>(model.config.text.num_hidden_layers) *
                model.config.text.num_key_value_heads * token_capacity *
                model.config.text.head_dim,
            StateCount()),
        value_cache(
            static_cast<std::size_t>(model.config.text.num_hidden_layers) *
                model.config.text.num_key_value_heads * token_capacity *
                model.config.text.head_dim,
            StateCount()),
        logits(model.config.text.vocab_size, BufferCount()),
        argmax_scratch(TextArgmaxScratchElements(), BufferCount()),
        token_ids(token_capacity, BufferCount()),
        selected_token(1U, BufferCount()),
        choices(kMaxBatchSlots, BufferCount()),
        choice_scratch(TextChoiceScratchElements(kMaxBatchSlots),
                       BufferCount()) {
    if (maximum_tokens == 0U) {
      throw std::invalid_argument(
          "Qwen3-ASR maximum text token count must be positive");
    }
    if (count != nullptr) {
      LoadRegions();
      LoadWeights();
      PrepareWeightLayouts();
      return;
    }
    RequireHip(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking),
               "hipStreamCreate Qwen3-ASR text");
    RequireHipblas(hipblasCreate(&blas), "hipblasCreate Qwen3-ASR text");
    RequireHipblas(hipblasSetStream(blas, stream),
                   "hipblasSetStream Qwen3-ASR text");
    RequireHipblas(hipblasSetAtomicsMode(blas, HIPBLAS_ATOMICS_NOT_ALLOWED),
                   "hipblasSetAtomicsMode Qwen3-ASR text");
    prefill_lt = std::make_unique<GemmLt>();
    LoadRegions();
    LoadWeights();
    PrepareWeightLayouts();
    // Complete any derived weight work before dropping the host pages.
    RequireHip(hipStreamSynchronize(stream),
               "hipStreamSynchronize Qwen3-ASR text weights");
    if (std::ranges::none_of(weight_regions, [](const auto& region) {
          return region->host_mapped();
        }))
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

  /// Makes the tensors GPU-visible: the token tables only as packed copies,
  /// which the memory of the other tensors serves to make, or as rows when
  /// there is none.
  void LoadRegions() {
    std::string error;
    const auto upload = count != nullptr
                            ? nullptr
                            : gufo::hip::WeightUpload::Create(
                                  model.WeightUploadRegions(), &error,
                                  gufo::hip::WeightUpload::Staging::kSmall);
    const auto reserve = [&](std::initializer_list<std::string_view> names) {
      for (const MappedRegion region : model.RegionsFor(names)) {
        weight_regions.push_back(std::make_unique<DeviceRegion>());
        weight_regions.back()->Reserve(region, WeightCount());
      }
    };
    reserve({"thinker.model.layers.", "thinker.model.norm."});
    if (count != nullptr) {
      CountTables();
      return;
    }
    if (upload == nullptr || !PackTables(*upload)) {
      reserve({"thinker.model.embed_tokens.", "thinker.lm_head."});
    }
    for (const auto& region : weight_regions) {
      if (!region->Load(upload.get())) {
        throw std::runtime_error(
            "cannot make Qwen3-ASR safetensors GPU-visible");
      }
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

  /// What PackTables() takes when the embedding is the head's matrix, as in
  /// the published files.
  void CountTables() {
    const TextConfig& config = model.config.text;
    const std::array<std::uint64_t, 2> shape{config.vocab_size,
                                             config.hidden_size};
    const Tensor& head =
        RequireTensor(*model.store, "thinker.lm_head.weight", shape);
    const eager::PackedSource source{head.data, config.vocab_size,
                                     config.hidden_size};
    if (packed_tables.Pack(std::span(&source, 1U), stream, WeightCount())) {
      packed_head = *packed_tables.Find(head.data);
      packed_embedding = packed_head;
    }
  }

  /// Packs the head and the embedding, which is mostly the same matrix.
  bool PackTables(gufo::hip::WeightUpload& upload) {
    const TextConfig& config = model.config.text;
    const std::array<std::uint64_t, 2> shape{config.vocab_size,
                                             config.hidden_size};
    const Tensor& head =
        RequireTensor(*model.store, "thinker.lm_head.weight", shape);
    const Tensor& tokens =
        RequireTensor(*model.store, "thinker.model.embed_tokens.weight", shape);
    std::span<std::byte> memory;
    for (const auto& region : weight_regions) {
      if (region->reserved().size() > memory.size()) {
        memory = region->reserved();
      }
    }
    const std::size_t size =
        config.vocab_size * config.hidden_size * sizeof(hip_bfloat16);
    if (memory.size() < 2U * size) {
      return false;
    }
    std::string error;
    if (!upload.CopyMapped(head.data, size, memory.data(), &error) ||
        !upload.CopyMapped(tokens.data, size, memory.data() + size, &error) ||
        !upload.Finish(&error)) {
      return false;
    }
    const std::array<eager::PackedSource, 2> sources{
        {{memory.data(), config.vocab_size, config.hidden_size},
         {memory.data() + size, config.vocab_size, config.hidden_size}}};
    if (!packed_tables.Pack(std::span(sources).first(1U), stream)) {
      return false;
    }
    if (!packed_tables.Matches(*packed_tables.Find(memory.data()), sources[1],
                               stream) &&
        !packed_tables.Pack(sources, stream)) {
      return false;
    }
    packed_head = *packed_tables.Find(memory.data());
    const eager::PackedMatrix* own = packed_tables.Find(memory.data() + size);
    packed_embedding = own != nullptr ? *own : packed_head;
    return true;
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
          config.hidden_size, stream, WeightCount());
      weights.q_norm = UploadNorm(store, weight_regions,
                                  LayerName(layer, "self_attn.q_norm.weight"),
                                  config.head_dim, stream, WeightCount());
      weights.k_norm = UploadNorm(store, weight_regions,
                                  LayerName(layer, "self_attn.k_norm.weight"),
                                  config.head_dim, stream, WeightCount());
      weights.post_norm =
          UploadNorm(store, weight_regions,
                     LayerName(layer, "post_attention_layernorm.weight"),
                     config.hidden_size, stream, WeightCount());
      layers.push_back(std::move(weights));
    }
    final_norm = UploadNorm(store, weight_regions, "thinker.model.norm.weight",
                            config.hidden_size, stream, WeightCount());
    if (packed_head.units != nullptr) {
      return;
    }
    embedding = ResolveTensor(
        store, weight_regions, "thinker.model.embed_tokens.weight",
        std::array<std::uint64_t, 2>{config.vocab_size, config.hidden_size});
    lm_head = ResolveTensor(
        store, weight_regions, "thinker.lm_head.weight",
        std::array<std::uint64_t, 2>{config.vocab_size, config.hidden_size});
  }

  /// Builds the 12-bit decode copies (`packed_rows.hpp`) of the projections, so
  /// a token reads three quarters of the weight bytes, and rearranges the BF16
  /// projections, then only read by prompts, into the tiles of
  /// `tiled_gemm.hpp`. Everything keeps using the row-major tensors when the
  /// device has no 2 GiB left for the copies.
  void PrepareWeightLayouts() {
    const TextConfig& config = model.config.text;
    const std::size_t hidden_size = config.hidden_size;
    const std::size_t query = config.num_attention_heads * config.head_dim;
    const std::size_t key = config.num_key_value_heads * config.head_dim;
    const std::size_t wide = config.intermediate_size;
    std::vector<eager::PackedSource> sources;
    for (const LayerWeights& weights : layers) {
      sources.insert(sources.end(), {{weights.q, query, hidden_size},
                                     {weights.k, key, hidden_size},
                                     {weights.v, key, hidden_size},
                                     {weights.o, hidden_size, query},
                                     {weights.gate, wide, hidden_size},
                                     {weights.up, wide, hidden_size},
                                     {weights.down, hidden_size, wide}});
    }
    CreateDraftDecoder();
    if (!packed_weights.Pack(sources, stream, WeightCount())) {
      return;
    }
    CreateDecodeProgram();
    // Tiling happens in place.
    if (count != nullptr) {
      return;
    }
    if (std::ranges::none_of(weight_regions, [](const auto& region) {
          return region->host_mapped();
        })) {
      (void)tiled_weights.Tile(sources, stream);
    }
  }

  void CreateDecodeProgram() {
    const TextConfig& config = model.config.text;
    const auto packed = [&](const void* weights) {
      return *packed_weights.Find(weights);
    };
    std::vector<eager::DecodeProgramLayer> sources;
    sources.reserve(layers.size());
    for (const LayerWeights& weights : layers) {
      sources.push_back({.query = packed(weights.q),
                         .key = packed(weights.k),
                         .value = packed(weights.v),
                         .output = packed(weights.o),
                         .gate = packed(weights.gate),
                         .up = packed(weights.up),
                         .down = packed(weights.down),
                         .input_norm = weights.input_norm.values.get(),
                         .post_norm = weights.post_norm.values.get(),
                         .query_norm = weights.q_norm.values.get(),
                         .key_norm = weights.k_norm.values.get()});
    }
    (void)decode_program.Create(
        {.layers = sources,
         .final_norm = final_norm.values.get(),
         .order = eager::PackedOrder::kOneWave,
         .hidden_size = config.hidden_size,
         .intermediate_size = config.intermediate_size,
         .num_attention_heads = config.num_attention_heads,
         .num_key_value_heads = config.num_key_value_heads,
         .head_dim = config.head_dim,
         .positions = static_cast<std::uint32_t>(maximum_tokens),
         .rope_theta = config.rope_theta,
         .epsilon = config.rms_norm_eps},
        stream, BufferCount());
  }

  /// Copies the weights for the drafts, 0.7 GiB, while they still have rows.
  void CreateDraftDecoder() {
    const TextConfig& config = model.config.text;
    std::vector<DraftSourceLayer> sources;
    sources.reserve(layers.size());
    for (const LayerWeights& weights : layers) {
      sources.push_back({.query = weights.q,
                         .key = weights.k,
                         .value = weights.v,
                         .output = weights.o,
                         .gate = weights.gate,
                         .up = weights.up,
                         .down = weights.down,
                         .input_norm = weights.input_norm.values.get(),
                         .post_norm = weights.post_norm.values.get(),
                         .query_norm = weights.q_norm.values.get(),
                         .key_norm = weights.k_norm.values.get()});
    }
    (void)draft_decoder.Create(
        {.layers = sources,
         .final_norm = final_norm.values.get(),
         .embedding = packed_embedding,
         .lm_head = packed_head,
         .stop_tokens = {kEndOfTextToken, kImEndToken},
         .vocab_size = config.vocab_size,
         .hidden_size = config.hidden_size,
         .intermediate_size = config.intermediate_size,
         .num_attention_heads = config.num_attention_heads,
         .num_key_value_heads = config.num_key_value_heads,
         .head_dim = config.head_dim,
         .rope_theta = config.rope_theta,
         .epsilon = config.rms_norm_eps},
        stream, WeightCount());
  }

  void DraftImpl(std::span<const std::size_t> slots,
                 std::span<const std::uint32_t> input_tokens, std::size_t count,
                 std::span<std::uint32_t> drafts,
                 std::span<std::size_t> lengths) {
    std::array<DraftSequence, DraftDecoder::kMaxSequences> sequences{};
    if (slots.size() > sequences.size() ||
        input_tokens.size() != slots.size()) {
      throw std::invalid_argument("Qwen3-ASR draft batch is invalid");
    }
    for (std::size_t i = 0U; i < slots.size(); ++i) {
      const std::size_t slot = slots[i];
      if (slot_cache_tokens.at(slot) + count > SlotCapacity(slot)) {
        throw std::runtime_error("Qwen3-ASR drafts exceed the slot's cache");
      }
      sequences[i] = {
          .key_cache = SlotKeyCache(slot),
          .value_cache = SlotValueCache(slot),
          .capacity = static_cast<std::uint32_t>(SlotCapacity(slot)),
          .position = static_cast<std::uint32_t>(slot_cache_tokens[slot]),
          .token = input_tokens[i]};
    }
    draft_decoder.Draft(std::span(sequences).first(slots.size()), count, drafts,
                        lengths, stream, draft_dispatch);
  }

  /// `LaunchTextDecodeGemv` and its batched form, over the packed copies when
  /// all of `tensors` have one: the results are the same.
  bool LaunchDecodeGemv(std::span<const TextDecodeGemvTensor> tensors,
                        const void* inputs_bfloat16, std::size_t batch,
                        std::size_t columns) {
    std::array<eager::PackedGemvGroup, eager::kPackedGemvMaxGroups> packed{};
    std::size_t count = 0U;
    for (const TextDecodeGemvTensor& tensor : tensors) {
      const eager::PackedMatrix* matrix =
          packed_weights.Find(tensor.weights_bfloat16);
      if (matrix == nullptr || count == packed.size()) {
        break;
      }
      packed[count++] = {*matrix, tensor.output, tensor.rows};
    }
    if (count == tensors.size() &&
        eager::LaunchPackedGemv(std::span(packed).first(count), inputs_bfloat16,
                                batch, columns, eager::PackedOrder::kOneWave,
                                stream)) {
      return true;
    }
    for (const TextDecodeGemvTensor& tensor : tensors) {
      RequireRowMajor(tensor.weights_bfloat16);
    }
    const auto tensor_count = static_cast<std::uint32_t>(tensors.size());
    return batch == 1U ? LaunchTextDecodeGemv(tensors.data(), tensor_count,
                                              inputs_bfloat16, columns, stream)
                       : LaunchTextDecodeGemvBatched(
                             tensors.data(), tensor_count, inputs_bfloat16,
                             batch, columns, stream);
  }

  /// The kernels of last resort read rows. Every shape of the tiled
  /// projections has a kernel of its own, so they never get here.
  void RequireRowMajor(const void* weights) const {
    if (tiled_weights.Contains(weights)) {
      throw std::logic_error("Qwen3-ASR projection holds tiles, not rows");
    }
  }

  using GemmProjection = eager::TiledProduct;

  void Gemm(const void* weights, const void* inputs_bfloat16, float* output,
            std::size_t batch, std::size_t rows, std::size_t columns) {
    const GemmProjection projection{
        .weights = weights, .output = output, .rows = rows};
    GemmFused(&projection, 1U, inputs_bfloat16, batch, columns);
  }

  /// Runs projections that share one activation vector. Batch-one decode takes
  /// them as a single fused dispatch over their concatenated rows; prefill
  /// still issues one GEMM per tensor because it is matrix-throughput bound
  /// rather than occupancy bound.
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
      if (representable && LaunchDecodeGemv(std::span(tensors).first(count),
                                            inputs_bfloat16, 1U, columns)) {
        return;
      }
    }
    const std::span all(projections, count);
    if (std::ranges::all_of(all,
                            [&](const GemmProjection& projection) {
                              return tiled_weights.Contains(projection.weights);
                            }) &&
        eager::LaunchTiledGemm(all, inputs_bfloat16, batch, columns,
                               eager::TiledGemmOrder::kPairs, stream)) {
      return;
    }
    for (std::uint32_t index = 0U; index < count; ++index) {
      RequireRowMajor(projections[index].weights);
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

  /// The logits of `batch` rows, all summed in the order of decode.
  void LaunchHead(const void* inputs_bfloat16, float* output,
                  std::size_t batch) {
    const TextConfig& config = model.config.text;
    if (packed_head.units != nullptr) {
      const eager::PackedGemvGroup head{packed_head, output, config.vocab_size};
      if (!eager::LaunchPackedGemv(std::span(&head, 1U), inputs_bfloat16, batch,
                                   config.hidden_size,
                                   eager::PackedOrder::kOneWave, stream)) {
        throw std::logic_error("Qwen3-ASR head shape is unsupported");
      }
      return;
    }
    const GemmProjection head{
        .weights = lm_head, .output = output, .rows = config.vocab_size};
    GemmFusedBatchedDecode(&head, 1U, inputs_bfloat16, batch,
                           config.hidden_size);
  }

  /// Writes the embeddings of the first `count` of `token_ids` to `hidden`.
  void LookUpEmbeddings(std::size_t count) {
    const std::size_t width = model.config.text.hidden_size;
    if (packed_embedding.units != nullptr) {
      eager::LaunchPackedRowLookup(packed_embedding, token_ids.get(),
                                   hidden.get(), count, width, stream);
      return;
    }
    LaunchTextEmbeddingLookup(embedding, token_ids.get(), hidden.get(), count,
                              width, stream);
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
    LookUpEmbeddings(prompt_ids.size());
    float* audio_destination =
        hidden.get() + (audio_offset * config.hidden_size);
    RequireHip(hipMemcpyAsync(audio_destination, audio_embeddings,
                              audio_embedding_elements * sizeof(float),
                              copy_kind, stream),
               "hipMemcpyAsync Qwen3-ASR audio embeddings");
    LaunchTextRoundBfloat16(audio_destination, audio_embedding_elements,
                            stream);
  }

  void RunTokens(std::size_t tokens, std::uint32_t start_position,
                 std::vector<float>* layer0_trace) {
    RunTransformerLayersSlot(0U, tokens, start_position, layer0_trace);
    const TextConfig& config = model.config.text;
    const auto* last_hidden =
        bfloat16_scratch.get() + ((tokens - 1U) * config.hidden_size);
    LaunchHead(last_hidden, logits.get(), 1U);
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

  void ReleaseExtraSlotsImpl(bool release_batched_logits) {
    bool any = release_batched_logits && batched_logits_rows != 0U;
    for (const auto& extra : extra_slots) {
      if (extra.capacity != 0U) {
        any = true;
      }
    }
    if (!any) {
      return;
    }
    (void)hipStreamSynchronize(stream);
    for (auto& extra : extra_slots) {
      extra.capacity = 0U;
      extra.key_cache.Reset(0U);
      extra.value_cache.Reset(0U);
    }
    for (std::size_t s = 1U; s < kMaxBatchSlots; ++s) {
      slot_cache_tokens[s] = 0U;
    }
    if (release_batched_logits) {
      batched_logits.Reset(0U);
      batched_logits_rows = 0U;
    }
  }

  /// The distance between two layers of a slot's caches.
  std::size_t CacheLayerElements(std::size_t slot) const {
    const TextConfig& config = model.config.text;
    return static_cast<std::size_t>(config.num_key_value_heads) *
           SlotCapacity(slot) * config.head_dim;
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

  /// Grows an extra slot's KV cache, when needed, for its next `tokens`.
  void ReserveSlotForDecode(std::size_t slot, std::size_t tokens) {
    const std::size_t end = slot_cache_tokens.at(slot) + tokens;
    if (slot != 0U && end <= maximum_tokens && end > SlotCapacity(slot)) {
      GrowSlotForDecode(slot, end);
    }
  }

  void EnsureBatchedLogits(std::size_t rows) {
    if (rows <= batched_logits_rows) {
      return;
    }
    batched_logits.Reset(rows * model.config.text.vocab_size);
    batched_logits_rows = rows;
  }

  void EnsureChoices(std::size_t count) {
    if (count > choices_capacity) {
      choices.Reset(count);
      choices_capacity = count;
    }
  }

  /// The greedy tokens after `logits` of `rows` rows, from choice `first` on.
  void Choose(const float* values, std::size_t rows, std::size_t first = 0U) {
    LaunchTextChoose(values, static_cast<std::uint32_t>(rows),
                     model.config.text.vocab_size, choices.get() + first,
                     choice_scratch.get(), stream);
  }

  /// Waits for the first `count` choices.
  std::vector<TextChoice> ReadChoices(std::size_t count) {
    std::vector<TextChoice> result(count);
    RequireHip(
        hipMemcpyAsync(result.data(), choices.get(), count * sizeof(TextChoice),
                       hipMemcpyDeviceToHost, stream),
        "hipMemcpyAsync Qwen3-ASR selected tokens");
    RequireHip(hipStreamSynchronize(stream),
               "hipStreamSynchronize Qwen3-ASR selected tokens");
    RequireHip(hipGetLastError(), "Qwen3-ASR text generation");
    return result;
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
      if (representable && LaunchDecodeGemv(std::span(tensors).first(count),
                                            inputs_bfloat16, batch, columns)) {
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
      const std::size_t cache_offset = layer * CacheLayerElements(slot);
      const eager::CausalSpan span{
          .keys = slot_keys + cache_offset,
          .values = slot_values + cache_offset,
          .capacity = static_cast<std::uint32_t>(slot_capacity),
          .position = start_position,
          .tokens = static_cast<std::uint32_t>(tokens)};
      if (!eager::LaunchCausalAttention(
              q.get(), attention.get(), bfloat16_scratch.get(),
              std::span(&span, 1U), config.num_attention_heads,
              config.num_key_value_heads, config.head_dim, stream)) {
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
      const void* activated = gate.get();
      if (!tiled_weights.Contains(weights.gate) ||
          !tiled_weights.Contains(weights.up) ||
          !eager::LaunchTiledSwiGLU(
              weights.gate, weights.up, bfloat16_scratch.get(), gate.get(),
              tokens, config.intermediate_size, config.hidden_size, stream)) {
        GemmFused(gate_up.data(), 2U, bfloat16_scratch.get(), tokens,
                  config.hidden_size);
        LaunchTextSwiGLU(gate.get(), up.get(), bfloat16_scratch.get(),
                         ffn_elements, stream);
        activated = bfloat16_scratch.get();
      }
      Gemm(weights.down, activated, feed_forward.get(), tokens,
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
    LaunchHead(last_hidden, logits.get(), 1U);
    LaunchTextRoundBfloat16(logits.get(), config.vocab_size, stream);
    slot_cache_tokens[slot] = prompt_ids.size();
    return SelectToken();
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

    // Project verification logits in chunks of up to kMaxBatchSlots through the
    // exact batched decode GEMV rather than padded hipBLASLt GEMM, so lm_head
    // uses the same left-to-right accumulation order as greedy decode and peak
    // scratch stays bounded to kMaxBatchSlots rows (~4.9 MiB).
    const std::size_t verify_count = valid_draft + 1U;
    const std::size_t max_chunk = std::min(verify_count, kMaxBatchSlots);
    if (max_chunk > 1U) {
      EnsureBatchedLogits(max_chunk);
    }
    EnsureChoices(verify_count);

    for (std::size_t offset = 0U; offset < verify_count;
         offset += kMaxBatchSlots) {
      if (cancellation && cancellation()) {
        throw std::runtime_error("Qwen3-ASR generation cancelled");
      }
      const std::size_t chunk = std::min(kMaxBatchSlots, verify_count - offset);
      const std::size_t row_start = prompt_ids.size() - 1U + offset;
      const auto* rows_in =
          bfloat16_scratch.get() + (row_start * config.hidden_size);
      float* out_logits = chunk == 1U ? logits.get() : batched_logits.get();
      LaunchHead(rows_in, out_logits, chunk);
      Choose(out_logits, chunk, offset);
    }

    const std::vector<TextChoice> predicted = ReadChoices(verify_count);

    float lead = predicted[0].lead;
    std::size_t accepted = 0U;
    while (accepted < valid_draft) {
      const std::uint32_t tok = predicted[accepted].token;
      if (tok >= config.vocab_size) {
        throw std::runtime_error(
            "Qwen3-ASR decoder produced non-finite verify logits");
      }
      if (tok != draft_ids[accepted] || IsStopToken(tok)) {
        break;
      }
      ++accepted;
      lead = std::min(lead, predicted[accepted].lead);
    }
    const std::uint32_t next_token = predicted[accepted].token;
    if (next_token >= config.vocab_size) {
      throw std::runtime_error(
          "Qwen3-ASR decoder produced non-finite verify logits");
    }
    slot_cache_tokens[slot] = prompt_ids.size() + accepted;
    return {.accepted = accepted, .next_token = next_token, .lead = lead};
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
    const TextConfig& config = model.config.text;
    TextSlotAttentionArgs slot_args{};
    slot_args.slots = static_cast<std::uint32_t>(batch);
    std::array<eager::CausalSpan, kMaxBatchSlots> spans{};
    std::array<std::size_t, kMaxBatchSlots> span_slots{};
    std::size_t span_count = 0U;
    std::array<std::size_t, kMaxBatchSlots> slot_rows{};
    for (std::size_t b = 0U; b < batch; ++b) {
      const std::size_t slot = slots[b];
      if (slot >= kMaxBatchSlots ||
          (slot_rows[slot] != 0U && slots[b - 1U] != slot)) {
        throw std::out_of_range("Qwen3-ASR decode slot out of range");
      }
      if (input_tokens[b] >= config.vocab_size) {
        throw std::out_of_range("Qwen3-ASR generated token is out of range");
      }
      if (slot_rows[slot] == 0U) {
        ReserveSlotForDecode(
            slot, static_cast<std::size_t>(std::ranges::count(slots, slot)));
      }
      const std::size_t pos = slot_cache_tokens[slot] + slot_rows[slot]++;
      if (pos >= maximum_tokens) {
        throw std::length_error("Qwen3-ASR generation exceeds KV capacity");
      }
      const std::size_t cap = SlotCapacity(slot);
      if (pos >= cap) {
        throw std::length_error("Qwen3-ASR generation exceeds KV capacity");
      }
      slot_args.key_caches[b] = SlotKeyCache(slot);
      slot_args.value_caches[b] = SlotValueCache(slot);
      slot_args.positions[b] = static_cast<std::uint32_t>(pos);
      slot_args.capacities[b] = static_cast<std::uint32_t>(cap);
      if (slot_rows[slot] == 1U) {
        span_slots[span_count] = slot;
        spans[span_count++] = {.capacity = static_cast<std::uint32_t>(cap),
                               .position = static_cast<std::uint32_t>(pos)};
      }
      ++spans[span_count - 1U].tokens;
    }

    RequireHip(hipMemcpyAsync(token_ids.get(), input_tokens.data(),
                              batch * sizeof(std::uint32_t),
                              hipMemcpyHostToDevice, stream),
               "hipMemcpyAsync Qwen3-ASR batched tokens");
    LookUpEmbeddings(batch);
    std::array<eager::DecodeRow, kMaxBatchSlots> rows{};
    for (std::size_t b = 0U; b < batch; ++b) {
      rows[b] = {.keys = slot_args.key_caches[b],
                 .values = slot_args.value_caches[b],
                 .capacity = slot_args.capacities[b],
                 .position = slot_args.positions[b]};
    }
    const bool programmed = decode_program.Launch(
        hidden.get(), std::span(rows).first(batch), stream);
    if (!programmed) {
      LaunchTextRMSNorm(hidden.get(), layers.front().input_norm.values.get(),
                        bfloat16_scratch.get(), batch, config.hidden_size,
                        config.rms_norm_eps, stream);
    }

    const std::size_t ffn_elements = batch * config.intermediate_size;
    for (std::size_t layer = 0U; !programmed && layer < layers.size();
         ++layer) {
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
      for (std::size_t index = 0U; index < span_count; ++index) {
        const std::size_t slot = span_slots[index];
        const std::size_t cache_offset = layer * CacheLayerElements(slot);
        spans[index].keys = SlotKeyCache(slot) + cache_offset;
        spans[index].values = SlotValueCache(slot) + cache_offset;
      }
      if (!eager::LaunchCausalAttention(
              q.get(), attention.get(), bfloat16_scratch.get(),
              std::span(spans).first(span_count), config.num_attention_heads,
              config.num_key_value_heads, config.head_dim, stream)) {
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
    std::vector<TextChoice> chosen;
    do {
      LaunchHead(programmed ? static_cast<const hip_bfloat16*>(
                                  decode_program.normalized())
                            : bfloat16_scratch.get(),
                 out_logits, batch);
      Choose(out_logits, batch);
      chosen = ReadChoices(batch);
    } while (programmed && decode_program.Continue(stream));
    std::ranges::transform(chosen, next_tokens.begin(), &TextChoice::token);

    for (std::size_t b = 0U; b < batch; ++b) {
      ++slot_cache_tokens[slots[b]];
    }
  }

  void Prefill(std::span<const std::uint32_t> prompt_ids,
               std::span<const float> audio_embeddings,
               std::size_t audio_tokens, TextDecoderTrace* trace) {
    PreparePrompt(prompt_ids, audio_embeddings.data(), audio_embeddings.size(),
                  audio_tokens, hipMemcpyHostToDevice);
    RunTokens(prompt_ids.size(), 0U,
              trace != nullptr ? &trace->layer0 : nullptr);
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
    constexpr std::size_t kSlot = 0U;
    std::uint32_t next = 0U;
    DecodeStepBatchImpl(std::span(&kSlot, 1U), std::span(&input_token, 1U),
                        std::span(&next, 1U));
    return next;
  }

  gufo::hip::LoadCount* count{nullptr};
  LoadResult model;
  std::size_t maximum_tokens;
  CancellationCheck cancellation;
  std::array<std::size_t, kMaxBatchSlots> slot_cache_tokens{};
  std::array<ExtraSlotCache, kMaxBatchSlots - 1U> extra_slots;
  std::vector<std::unique_ptr<DeviceRegion>> weight_regions;
  std::vector<LayerWeights> layers;
  DeviceNorm final_norm;
  // The rows of the token tables, unless they are packed.
  const void* embedding{nullptr};
  const void* lm_head{nullptr};
  eager::PackedWeights packed_tables;
  eager::PackedMatrix packed_embedding;
  eager::PackedMatrix packed_head;
  eager::PackedWeights packed_weights;
  eager::DecodeProgram decode_program;
  DraftDecoder draft_decoder;
  DraftDispatch draft_dispatch;
  eager::TiledWeights tiled_weights;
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
  DeviceBuffer<TextChoice> choices;
  std::size_t choices_capacity{kMaxBatchSlots};
  DeviceBuffer<float> choice_scratch;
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

bool TextDecoderHipRuntime::Count(const std::string& model_root,
                                  std::size_t maximum_tokens,
                                  gufo::hip::LoadCount& count) {
  LoadResult loaded = LoadModelDirectory(model_root);
  if (!loaded.ok) {
    return false;
  }
  const Impl planned(std::move(loaded), maximum_tokens, &count);
  return true;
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

bool TextDecoderHipRuntime::ReserveDecodeSlot(std::size_t slot,
                                              std::size_t tokens,
                                              std::string* error) {
  try {
    impl_->ReserveSlotForDecode(slot, tokens);
    return true;
  } catch (const std::exception& exception) {
    (void)hipStreamSynchronize(impl_->stream);
    SetError(error, exception.what());
    return false;
  }
}

bool TextDecoderHipRuntime::CanDraft() const noexcept {
  return static_cast<bool>(impl_->draft_decoder);
}

bool TextDecoderHipRuntime::Draft(std::span<const std::size_t> slots,
                                  std::span<const std::uint32_t> input_tokens,
                                  std::size_t count,
                                  std::span<std::uint32_t> drafts,
                                  std::span<std::size_t> lengths,
                                  std::string* error) {
  try {
    impl_->DraftImpl(slots, input_tokens, count, drafts, lengths);
    return true;
  } catch (const std::exception& exception) {
    (void)hipStreamSynchronize(impl_->stream);
    SetError(error, exception.what());
    return false;
  }
}

std::uint32_t TextDecoderHipRuntime::DraftStops() const noexcept {
  return std::max(impl_->draft_decoder.launches(), 1U) - 1U;
}

void TextDecoderHipRuntime::SetDraftDispatch(
    const DraftDispatch& dispatch) noexcept {
  impl_->draft_dispatch = dispatch;
}

void TextDecoderHipRuntime::RewindSlot(std::size_t slot, std::size_t tokens) {
  std::size_t& cached = impl_->slot_cache_tokens.at(slot);
  cached -= std::min(tokens, cached);
}

void TextDecoderHipRuntime::ReleaseExtraSlots(bool release_batched_logits) {
  impl_->ReleaseExtraSlotsImpl(release_batched_logits);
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

bool TextDecoderHipRuntime::ReserveDecodeSlot(std::size_t, std::size_t,
                                              std::string* error) {
  if (error != nullptr) {
    *error = "Qwen3-ASR text decoder requires ENGINE_ENABLE_HIP";
  }
  return false;
}

bool TextDecoderHipRuntime::CanDraft() const noexcept {
  return false;
}

bool TextDecoderHipRuntime::Draft(std::span<const std::size_t>,
                                  std::span<const std::uint32_t>, std::size_t,
                                  std::span<std::uint32_t>,
                                  std::span<std::size_t>, std::string*) {
  return false;
}

std::uint32_t TextDecoderHipRuntime::DraftStops() const noexcept {
  return 0U;
}

void TextDecoderHipRuntime::SetDraftDispatch(const DraftDispatch&) noexcept {}

void TextDecoderHipRuntime::RewindSlot(std::size_t, std::size_t) {}

void TextDecoderHipRuntime::ReleaseExtraSlots(bool) {}

std::size_t TextDecoderHipRuntime::VocabSize() const noexcept {
  return 0U;
}

}  // namespace gufo::models::qwen3_asr::hip

#endif
