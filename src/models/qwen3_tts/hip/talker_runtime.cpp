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

#include "src/families/qwen/eager/eager_ops.hpp"
#include "src/families/qwen/kernels/ops.hpp"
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

  void Reset(std::size_t count) {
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

  bool Initialize(MappedRegion region, const LoadResult& model,
                  std::string* error) {
    host_ = region.data;
    size_ = region.size;
    payload_offset_ = region.payload_offset;
    // gfx1151 shares one physical memory pool with the host, but
    // device-resident weights still use coarse-grained pages the GPU caches and
    // streams far faster than host-registered pages, so decode prefers the
    // copy.
    if (TryCopy(model) || TryMap())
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

  bool TryCopy(const LoadResult& model) {
    // Safetensors headers are an arbitrary length, so the payload rarely starts
    // on a 16-byte boundary. Padding the copy by that much lets every tensor
    // land where the widest packed loads are legal.
    constexpr std::size_t kLoadAlignment = 16;
    const std::size_t shift =
        (kLoadAlignment - (payload_offset_ % kLoadAlignment)) % kLoadAlignment;
    void* allocation = nullptr;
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
      auto upload =
          gufo::hip::WeightUpload::Create(model.WeightUploadRegions(), &error);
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
                      std::size_t size) {
  const std::array<std::uint64_t, 1> shape{static_cast<std::uint64_t>(size)};
  const Tensor& tensor = RequireTensor(store, name, shape);
  const std::vector<float> host = DecodeBfloat16(tensor);
  DeviceNorm result{DeviceBuffer<float>(host.size())};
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
  Impl(LoadResult loaded, std::size_t token_capacity)
      : model(std::move(loaded)),
        maximum_tokens(token_capacity),
        hidden(token_capacity * model.config.talker.hidden_size),
        normalized(token_capacity * model.config.talker.hidden_size),
        q(token_capacity * model.config.talker.hidden_size),
        k(token_capacity * model.config.talker.num_key_value_heads *
          model.config.talker.head_dim),
        v(token_capacity * model.config.talker.num_key_value_heads *
          model.config.talker.head_dim),
        attention_output(token_capacity * model.config.talker.hidden_size),
        gate(token_capacity * model.config.talker.intermediate_size),
        up(token_capacity * model.config.talker.intermediate_size),
        feed_forward_output(token_capacity * model.config.talker.hidden_size),
        bfloat16_scratch(token_capacity *
                         std::max(model.config.talker.hidden_size,
                                  model.config.talker.intermediate_size)),
        key_cache(
            static_cast<std::size_t>(model.config.talker.num_hidden_layers) *
            model.config.talker.num_key_value_heads * token_capacity *
            model.config.talker.head_dim),
        value_cache(
            static_cast<std::size_t>(model.config.talker.num_hidden_layers) *
            model.config.talker.num_key_value_heads * token_capacity *
            model.config.talker.head_dim),
        predictor_key_cache(static_cast<std::size_t>(
                                model.config.code_predictor.num_hidden_layers) *
                            model.config.code_predictor.num_key_value_heads *
                            model.config.talker.num_code_groups *
                            model.config.code_predictor.head_dim),
        predictor_value_cache(
            static_cast<std::size_t>(
                model.config.code_predictor.num_hidden_layers) *
            model.config.code_predictor.num_key_value_heads *
            model.config.talker.num_code_groups *
            model.config.code_predictor.head_dim),
        logits(TalkerHipRuntime::kMaxBatchSlots *
               std::max(model.config.talker.vocab_size,
                        model.config.code_predictor.vocab_size)),
        predictor_head_inputs(TalkerHipRuntime::kMaxBatchSlots *
                              model.config.code_predictor.hidden_size),
        batch_token_ids(TalkerHipRuntime::kMaxBatchSlots),
        prompt_ids(token_capacity),
        reference_code_ids(token_capacity *
                           model.config.talker.num_code_groups),
        codec_embedding_tables(model.config.talker.num_code_groups),
        predictor_token(1),
        predictor_frame_codes(TalkerHipRuntime::kMaxBatchSlots *
                              model.config.talker.num_code_groups),
        predictor_uniforms(TalkerHipRuntime::kMaxBatchSlots *
                           (model.config.talker.num_code_groups > 1
                                ? model.config.talker.num_code_groups - 1
                                : 1)),
        predictor_sample_params(TalkerHipRuntime::kMaxBatchSlots),
        predictor_nonfinite(1),
        talker_decode_position(1) {
    const auto talker_regions = model.RegionsFor("talker.");
    if (talker_regions.size() != 1 ||
        !main_weights.Initialize(talker_regions.front(), model, nullptr)) {
      throw std::runtime_error(
          "cannot initialize Qwen3-TTS GPU weight mapping");
    }
    RequireHip(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking),
               "hipStreamCreateWithFlags");
    RequireHipblas(hipblasCreate(&blas), "hipblasCreate");
    RequireHipblas(hipblasSetStream(blas, stream), "hipblasSetStream");
    // Prefill projections run through the batch-invariant PrefillGemm; the
    // batched GEMM remains its fallback (which stops prefix reuse) and the
    // decode path's wider shapes, and its split-K reduction is only
    // reproducible without atomics. Top-k
    // sampling sorts near-equal candidates, so a last-bit prefill difference
    // permutes the distribution and changes the drawn codec token.
    RequireHipblas(hipblasSetAtomicsMode(blas, HIPBLAS_ATOMICS_NOT_ALLOWED),
                   "hipblasSetAtomicsMode");
    LoadWeights();
    // The bounded uploads above have finished.
    if (!main_weights.host_mapped())
      model.ReleaseHostPages();
  }

  ~Impl() {
    if (predictor_graph != nullptr) {
      (void)hipGraphExecDestroy(predictor_graph);
    }
    for (hipGraphExec_t& graph : talker_decode_graphs) {
      if (graph != nullptr) {
        (void)hipGraphExecDestroy(graph);
      }
    }
    if (blas != nullptr) {
      (void)hipblasDestroy(blas);
    }
    if (stream != nullptr) {
      (void)hipStreamDestroy(stream);
    }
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
                     config.hidden_size);
      weights.q_norm = UploadNorm(
          store, LayerName(layer, "self_attn.q_norm.weight"), config.head_dim);
      weights.k_norm = UploadNorm(
          store, LayerName(layer, "self_attn.k_norm.weight"), config.head_dim);
      weights.post_norm =
          UploadNorm(store, LayerName(layer, "post_attention_layernorm.weight"),
                     config.hidden_size);
      layers.push_back(std::move(weights));
    }
    final_norm =
        UploadNorm(store, "talker.model.norm.weight", config.hidden_size);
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
                     predictor.hidden_size);
      weights.q_norm = UploadNorm(
          store, PredictorLayerName(layer, "self_attn.q_norm.weight"),
          predictor.head_dim);
      weights.k_norm = UploadNorm(
          store, PredictorLayerName(layer, "self_attn.k_norm.weight"),
          predictor.head_dim);
      weights.post_norm = UploadNorm(
          store, PredictorLayerName(layer, "post_attention_layernorm.weight"),
          predictor.hidden_size);
      predictor_layers.push_back(std::move(weights));
    }
    predictor_norm =
        UploadNorm(store, "talker.code_predictor.model.norm.weight",
                   predictor.hidden_size);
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
    RequireHip(hipMemcpy(codec_embedding_tables.get(), embedding_tables.data(),
                         embedding_tables.size() * sizeof(const void*),
                         hipMemcpyHostToDevice),
               "hipMemcpy codec embedding table pointers");
    PrecomputeProjectedEmbeddings();
    WarmupDecodeGraphs();
  }

  void WarmupDecodeGraphs() {
    if (!predictor_graph_attempted && CanCapturePredictorGraph()) {
      predictor_graph_attempted = true;
      (void)TryCaptureGraph(&predictor_graph,
                            [&] { LaunchPredictorFastBody(); });
    }
    if (CanCaptureTalkerGraph()) {
      // Pre-capture the common context buckets (up to 512 tokens) at load time
      // so the first synthesis request incurs zero graph-instantiation latency.
      for (std::size_t bucket = 0;
           bucket < 3 && bucket < kTalkerGraphBuckets.size(); ++bucket) {
        const std::size_t cap =
            std::min(kTalkerGraphBuckets[bucket], maximum_tokens);
        if (cap == 0 ||
            (bucket > 0 && cap <= kTalkerGraphBuckets[bucket - 1])) {
          continue;
        }
        talker_decode_graph_attempted[bucket] = true;
        (void)TryCaptureGraph(&talker_decode_graphs[bucket],
                              [&] { LaunchTalkerTokenIndirectBody(cap); });
      }
    }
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
      dst_table->Reset(vocab_size * predictor.hidden_size);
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
    // Prompt projections and prefills use PrefillGemm, whose reduction order
    // does not depend on the row count; this path serves the rest.
    if (batch <= kGemmGemvMaxRows &&
        LaunchBfloat16Gemv(weights, inputs_bfloat16, output, batch, rows,
                           columns, stream)) {
      return;
    }
    gufo::hip::LaunchHipblasGEMMBF16(blas, weights, inputs_bfloat16, output,
                                     batch, rows, columns, stream);
  }

  /// Batch-invariant prefill projection. Using one fixed K-reduction order
  /// across every batch size ensures incremental prefix-cached prefills and
  /// `ProjectText` calls produce bit-identical rows regardless of suffix
  /// length.
  void PrefillGemm(const void* weights, const void* inputs_bfloat16,
                   float* output, std::size_t batch, std::size_t rows,
                   std::size_t columns) {
    if (LaunchBfloat16PrefillGemm(weights, inputs_bfloat16, output, batch, rows,
                                  columns, stream)) {
      return;
    }
    // The fallback's reduction order depends on the row count, so a reused
    // prefix would no longer match a cold prefill: stop reusing prefixes.
    prefill_gemm_declined = true;
    Gemm(weights, inputs_bfloat16, output, batch, rows, columns);
  }

  /// Prefix reuse is exact only while every prefill projection ran through
  /// the batch-invariant kernel; alignment decides that once per runtime.
  [[nodiscard]] bool PrefixReuseExact() const noexcept {
    return !prefill_gemm_declined;
  }

  /// Runs projections that share one input. The grouped GEMV produces the same
  /// values as the per-projection calls, so this only trades dispatches; when
  /// it declines the shape, each group runs on its own.
  void GemmGrouped(std::span<const Bfloat16GemvGroup> groups,
                   const void* inputs_bfloat16, std::size_t batch,
                   std::size_t columns) {
    if (batch <= kGemmGemvMaxRows &&
        LaunchBfloat16GemvGrouped(groups.data(), groups.size(), inputs_bfloat16,
                                  batch, columns, stream)) {
      return;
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
      if (!LaunchBfloat16Gemv(weights, chunk_in, chunk_out, chunk, rows,
                              columns, stream)) {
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
      if (!LaunchBfloat16GemvGrouped(shifted.data(), groups.size(), chunk_in,
                                     chunk, columns, stream)) {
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
    if (LaunchBfloat16GemvSwiGlu(gate_weights, up_weights,
                                 bfloat16_scratch.get(), gate.get(), tokens,
                                 intermediate_size, hidden_size, stream)) {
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
    if (LaunchBfloat16GemvSwiGlu(gate_weights, up_weights,
                                 bfloat16_scratch.get(), gate.get(), tokens,
                                 intermediate_size, hidden_size, stream)) {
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

  struct ExtraSlot {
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

  static constexpr std::size_t kMinExtraSlotCapacity = 128;
  static constexpr std::size_t kInitialExtraSlotHeadroom = 32;

  [[nodiscard]] std::size_t InitialExtraSlotCapacity(
      std::size_t prompt_tokens) const noexcept {
    const std::size_t target = std::min(
        maximum_tokens, std::max(kMinExtraSlotCapacity,
                                 prompt_tokens + kInitialExtraSlotHeadroom));
    std::size_t cap = kMinExtraSlotCapacity;
    while (cap < target && cap < maximum_tokens) {
      cap <<= 1U;
    }
    return std::min(cap, maximum_tokens);
  }

  SlotView EnsureSlot(std::size_t slot, std::size_t prompt_tokens) {
    if (slot >= TalkerHipRuntime::kMaxBatchSlots) {
      throw std::out_of_range("Qwen3-TTS batch slot out of range");
    }
    if (slot == 0) {
      return {key_cache.get(),
              value_cache.get(),
              predictor_key_cache.get(),
              predictor_value_cache.get(),
              maximum_tokens,
              &talker_cache_tokens};
    }
    const std::size_t idx = slot - 1;
    if (extra_slots.size() <= idx) {
      extra_slots.resize(idx + 1);
    }
    ExtraSlot& s = extra_slots[idx];
    const auto& talker = model.config.talker;
    const auto& predictor = model.config.code_predictor;
    if (s.predictor_key_cache.get() == nullptr) {
      const std::size_t pred_elems =
          static_cast<std::size_t>(predictor.num_hidden_layers) *
          predictor.num_key_value_heads * talker.num_code_groups *
          predictor.head_dim;
      DeviceBuffer<float> pred_k(pred_elems);
      DeviceBuffer<float> pred_v(pred_elems);
      s.predictor_key_cache = std::move(pred_k);
      s.predictor_value_cache = std::move(pred_v);
    }
    const std::size_t required = InitialExtraSlotCapacity(prompt_tokens);
    if (s.capacity < required) {
      const std::size_t kv_elems =
          static_cast<std::size_t>(talker.num_hidden_layers) *
          talker.num_key_value_heads * required * talker.head_dim;
      DeviceBuffer<float> new_key(kv_elems);
      DeviceBuffer<float> new_value(kv_elems);
      s.key_cache = std::move(new_key);
      s.value_cache = std::move(new_value);
      s.capacity = required;
    }
    return {s.key_cache.get(),
            s.value_cache.get(),
            s.predictor_key_cache.get(),
            s.predictor_value_cache.get(),
            s.capacity,
            &s.cache_tokens};
  }

  SlotView GrowSlotForDecode(std::size_t slot, std::size_t required_tokens) {
    if (slot == 0) {
      throw std::length_error(
          "Qwen3-TTS batched talker slot cache position is invalid");
    }
    const std::size_t idx = slot - 1;
    if (idx >= extra_slots.size() || extra_slots[idx].capacity == 0) {
      throw std::logic_error("Qwen3-TTS batch slot was not prefilled");
    }
    ExtraSlot& s = extra_slots[idx];
    if (required_tokens > maximum_tokens) {
      throw std::length_error(
          "Qwen3-TTS batched talker slot cache position is invalid");
    }
    if (s.capacity < required_tokens) {
      const auto& talker = model.config.talker;
      std::size_t new_cap = std::max(s.capacity, kMinExtraSlotCapacity);
      while (new_cap < required_tokens && new_cap < maximum_tokens) {
        new_cap <<= 1U;
      }
      new_cap = std::min(new_cap, maximum_tokens);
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
    if (slot == 0) {
      return {key_cache.get(),
              value_cache.get(),
              predictor_key_cache.get(),
              predictor_value_cache.get(),
              maximum_tokens,
              &talker_cache_tokens};
    }
    const std::size_t idx = slot - 1;
    if (idx >= extra_slots.size() || extra_slots[idx].capacity == 0) {
      throw std::logic_error("Qwen3-TTS batch slot was not prefilled");
    }
    ExtraSlot& s = extra_slots[idx];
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
    PrefillGemm(text_projection_fc1, bfloat16_scratch.get(), normalized.get(),
                token_ids.size(), config.text_hidden_size,
                config.text_hidden_size);
    LaunchBfloat16BiasSilu(normalized.get(), text_projection_fc1_bias,
                           hidden.get(), bfloat16_scratch.get(),
                           token_ids.size(), config.text_hidden_size, stream);
    PrefillGemm(text_projection_fc2, bfloat16_scratch.get(), normalized.get(),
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

  template<typename CaptureFn>
  bool TryCaptureGraph(hipGraphExec_t* exec_out, CaptureFn&& fn) {
    hipGraph_t graph = nullptr;
    if (hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal) !=
        hipSuccess) {
      return false;
    }
    try {
      fn();
    } catch (...) {
      hipGraph_t abandoned = nullptr;
      (void)hipStreamEndCapture(stream, &abandoned);
      if (abandoned != nullptr) {
        (void)hipGraphDestroy(abandoned);
      }
      throw;
    }
    if (hipStreamEndCapture(stream, &graph) != hipSuccess || graph == nullptr) {
      if (graph != nullptr) {
        (void)hipGraphDestroy(graph);
      }
      return false;
    }
    hipGraphExec_t exec = nullptr;
    const hipError_t inst =
        hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    (void)hipGraphDestroy(graph);
    if (inst != hipSuccess || exec == nullptr) {
      if (exec != nullptr) {
        (void)hipGraphExecDestroy(exec);
      }
      return false;
    }
    *exec_out = exec;
    return true;
  }

  static bool IsGemvAligned(const void* ptr, std::size_t columns) {
    return ptr != nullptr &&
           (reinterpret_cast<std::uintptr_t>(ptr) % sizeof(uint2) == 0) &&
           ((columns * sizeof(std::uint16_t)) % sizeof(uint2) == 0);
  }

  [[nodiscard]] bool CanCapturePredictorGraph() const {
    const auto& talker = model.config.talker;
    const auto& predictor = model.config.code_predictor;
    if (projected_codec_embedding.size() == 0 ||
        projected_predictor_embeddings.size() + 1 < predictor_heads.size() ||
        predictor.vocab_size == 0 || predictor.vocab_size > 2048 ||
        predictor.head_dim > 128 || predictor.head_dim % 2 != 0 ||
        !IsGemvAligned(predictor_projection, talker.hidden_size)) {
      return false;
    }
    for (const PredictorLayerWeights& w : predictor_layers) {
      if (!IsGemvAligned(w.q, predictor.hidden_size) ||
          !IsGemvAligned(w.k, predictor.hidden_size) ||
          !IsGemvAligned(w.v, predictor.hidden_size) ||
          !IsGemvAligned(w.o,
                         predictor.num_attention_heads * predictor.head_dim) ||
          !IsGemvAligned(w.gate, predictor.hidden_size) ||
          !IsGemvAligned(w.up, predictor.hidden_size) ||
          !IsGemvAligned(w.down, predictor.intermediate_size)) {
        return false;
      }
    }
    for (const void* head : predictor_heads) {
      if (!IsGemvAligned(head, predictor.hidden_size)) {
        return false;
      }
    }
    return true;
  }

  [[nodiscard]] bool CanCaptureTalkerGraph() const {
    const auto& config = model.config.talker;
    if (config.head_dim > 128 || config.head_dim % 2 != 0 ||
        !IsGemvAligned(codec_head, config.hidden_size)) {
      return false;
    }
    for (const LayerWeights& w : layers) {
      if (!IsGemvAligned(w.q, config.hidden_size) ||
          !IsGemvAligned(w.k, config.hidden_size) ||
          !IsGemvAligned(w.v, config.hidden_size) ||
          !IsGemvAligned(w.o, config.num_attention_heads * config.head_dim) ||
          !IsGemvAligned(w.gate, config.hidden_size) ||
          !IsGemvAligned(w.up, config.hidden_size) ||
          !IsGemvAligned(w.down, config.intermediate_size)) {
        return false;
      }
    }
    return true;
  }

  void LaunchPredictorLayersAndHead(std::size_t tokens,
                                    std::uint32_t start_position,
                                    std::size_t head_index, bool round_logits) {
    const auto& config = model.config.code_predictor;
    const std::size_t context = model.config.talker.num_code_groups;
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
          config.rope_theta, config.rms_norm_eps, predictor_key_cache.get(),
          predictor_value_cache.get(), layer, context);
      LaunchBfloat16Attention(
          q.get(), k.get(), v.get(), predictor_key_cache.get(),
          predictor_value_cache.get(), bfloat16_scratch.get(), layer,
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

  void LaunchPredictorFastBody() {
    const auto& talker = model.config.talker;
    const auto& predictor = model.config.code_predictor;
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
  }

  void RunPredictorFastFrame(std::span<const float> talker_hidden,
                             bool copy_talker_hidden, std::uint32_t first_code,
                             std::vector<std::uint32_t>* out_codes) {
    const auto& talker = model.config.talker;
    const auto& predictor = model.config.code_predictor;
    if (!predictor_graph_attempted && CanCapturePredictorGraph()) {
      predictor_graph_attempted = true;
      RequireHip(hipStreamSynchronize(stream),
                 "hipStreamSynchronize before predictor graph capture");
      (void)TryCaptureGraph(&predictor_graph,
                            [&] { LaunchPredictorFastBody(); });
    }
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

    if (predictor_graph != nullptr) {
      RequireHip(hipGraphLaunch(predictor_graph, stream),
                 "hipGraphLaunch code predictor");
    } else {
      LaunchPredictorFastBody();
    }

    out_codes->resize(talker.num_code_groups);
    std::uint32_t nonfinite = 0;
    RequireHip(hipMemcpyAsync(out_codes->data(), predictor_frame_codes.get(),
                              talker.num_code_groups * sizeof(std::uint32_t),
                              hipMemcpyDeviceToHost, stream),
               "hipMemcpyAsync predictor frame codes");
    RequireHip(hipMemcpyAsync(&nonfinite, predictor_nonfinite.get(),
                              sizeof(nonfinite), hipMemcpyDeviceToHost, stream),
               "hipMemcpyAsync predictor nonfinite");
    RequireHip(hipStreamSynchronize(stream),
               "hipStreamSynchronize predictor frame");
    RequireHip(hipGetLastError(), "Qwen3-TTS code predictor frame");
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

  void LaunchTalkerTokenIndirectBody(std::size_t shared_capacity) {
    const auto& config = model.config.talker;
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
      const bool cached = LaunchBfloat16QkNormRoPEIndirectPos(
          q.get(), k.get(), v.get(), weights.q_norm.values.get(),
          weights.k_norm.values.get(), config.num_attention_heads,
          config.num_key_value_heads, config.head_dim,
          talker_decode_position.get(), config.rope_theta, config.rms_norm_eps,
          key_cache.get(), value_cache.get(), static_cast<std::uint32_t>(layer),
          static_cast<std::uint32_t>(maximum_tokens), stream);
      LaunchBfloat16AttentionIndirectPos(
          q.get(), k.get(), v.get(), key_cache.get(), value_cache.get(),
          bfloat16_scratch.get(), layer, talker_decode_position.get(),
          shared_capacity, maximum_tokens, config.num_attention_heads,
          config.num_key_value_heads, config.head_dim, stream, cached);
      Gemm(weights.o, bfloat16_scratch.get(), attention_output.get(), tokens,
           config.hidden_size, config.num_attention_heads * config.head_dim);
      ResidualAddNormToBfloat16(attention_output.get(),
                                weights.post_norm.values.get(), tokens,
                                config.hidden_size, config.rms_norm_eps);
      FeedForward(weights.gate, weights.up, weights.down, tokens,
                  config.hidden_size, config.intermediate_size);
      ResidualAddNormToBfloat16(
          feed_forward_output.get(),
          layer + 1 < layers.size() ? layers[layer + 1].input_norm.values.get()
                                    : final_norm.values.get(),
          tokens, config.hidden_size, config.rms_norm_eps);
    }

    Gemm(codec_head, bfloat16_scratch.get(), logits.get(), 1, config.vocab_size,
         config.hidden_size);
    LaunchRoundBfloat16InPlace(logits.get(), config.vocab_size, stream);
    LaunchBfloat16ToFloat(bfloat16_scratch.get(), attention_output.get(),
                          config.hidden_size, stream);
  }

  void RunTalkerToken(TalkerPrefillOutput* output, bool copy_hidden = true) {
    const auto& config = model.config.talker;
    if (talker_cache_tokens == 0 || talker_cache_tokens >= maximum_tokens) {
      throw std::length_error("Qwen3-TTS talker cache position is invalid");
    }

    std::size_t bucket = kTalkerGraphBuckets.size();
    std::size_t shared_cap = 0;
    for (std::size_t i = 0; i < kTalkerGraphBuckets.size(); ++i) {
      const std::size_t cap = std::min(kTalkerGraphBuckets[i], maximum_tokens);
      if (talker_cache_tokens + 1 <= cap) {
        bucket = i;
        shared_cap = cap;
        break;
      }
    }

    bool launched_graph = false;
    if (bucket < kTalkerGraphBuckets.size() && CanCaptureTalkerGraph()) {
      if (!talker_decode_graph_attempted[bucket]) {
        talker_decode_graph_attempted[bucket] = true;
        RequireHip(hipStreamSynchronize(stream),
                   "hipStreamSynchronize before talker graph capture");
        (void)TryCaptureGraph(&talker_decode_graphs[bucket], [&] {
          LaunchTalkerTokenIndirectBody(shared_cap);
        });
      }
      if (talker_decode_graphs[bucket] != nullptr) {
        const std::uint32_t pos =
            static_cast<std::uint32_t>(talker_cache_tokens);
        RequireHip(hipMemcpyAsync(talker_decode_position.get(), &pos,
                                  sizeof(pos), hipMemcpyHostToDevice, stream),
                   "hipMemcpyAsync talker decode position");
        RequireHip(hipGraphLaunch(talker_decode_graphs[bucket], stream),
                   "hipGraphLaunch talker decode");
        launched_graph = true;
      }
    }

    if (!launched_graph) {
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
            static_cast<std::uint32_t>(talker_cache_tokens), config.rope_theta,
            config.rms_norm_eps, key_cache.get(), value_cache.get(), layer,
            maximum_tokens);
        LaunchBfloat16Attention(
            q.get(), k.get(), v.get(), key_cache.get(), value_cache.get(),
            bfloat16_scratch.get(), layer, talker_cache_tokens, tokens,
            maximum_tokens, config.num_attention_heads,
            config.num_key_value_heads, config.head_dim, stream, cached);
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
    ++talker_cache_tokens;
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

    // Reuse an existing slot that shares the same voice/instruction prefix so
    // repeated turns in one voice do not evict other voices.
    auto slot = kv_snapshots.end();
    std::size_t best_shared = kSnapshotShareThreshold - 1;
    for (auto it = kv_snapshots.begin(); it != kv_snapshots.end(); ++it) {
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
    if (grow) {
      // The old buffers may still be read by this prefill's restore; they are
      // freed only after the stream synchronizes.
      pending.retired_key = std::move(pending.target->key_bf16);
      pending.retired_value = std::move(pending.target->value_bf16);
      pending.target->key_bf16 = std::move(new_key);
      pending.target->value_bf16 = std::move(new_value);
    }
    LaunchSaveKvPrefixBf16(
        key_cache.get(), value_cache.get(), pending.target->key_bf16.get(),
        pending.target->value_bf16.get(), total_heads, maximum_tokens,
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

  [[nodiscard]] bool CanUseFastPredictor() const {
    const auto& predictor = model.config.code_predictor;
    return projected_codec_embedding.size() != 0 &&
           projected_predictor_embeddings.size() + 1 >=
               predictor_heads.size() &&
           predictor.vocab_size != 0 && predictor.vocab_size <= 2048;
  }

  static constexpr std::array<std::size_t, 6> kTalkerGraphBuckets{
      32, 256, 512, 1024, 2048, 4096};

  LoadResult model;
  std::size_t maximum_tokens;
  std::size_t talker_cache_tokens{0};
  bool prefill_gemm_declined{false};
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
  DeviceBuffer<hip_bfloat16> projected_codec_embedding;
  std::vector<DeviceBuffer<hip_bfloat16>> projected_predictor_embeddings;
  hipStream_t stream{nullptr};
  hipblasHandle_t blas{nullptr};
  hipGraphExec_t predictor_graph{nullptr};
  bool predictor_graph_attempted{false};
  std::array<hipGraphExec_t, 6> talker_decode_graphs{};
  std::array<bool, 6> talker_decode_graph_attempted{};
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
  DeviceBuffer<float> key_cache;
  DeviceBuffer<float> value_cache;
  DeviceBuffer<float> predictor_key_cache;
  DeviceBuffer<float> predictor_value_cache;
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
  DeviceBuffer<std::uint32_t> talker_decode_position;
  PredictorSampleParams cached_predictor_params{};
  bool predictor_params_uploaded{false};
  std::vector<double> predictor_uniforms_host;
  std::vector<ExtraSlot> extra_slots;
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

bool TalkerHipRuntime::Prefill(std::span<const float> input_embeddings,
                               std::size_t tokens, TalkerPrefillOutput* output,
                               std::string* error) {
  return PrefillInternal(input_embeddings, tokens, output, error,
                         /*capture_layer0=*/true, /*reuse_prefix=*/false);
}

bool TalkerHipRuntime::PrefillInternal(std::span<const float> input_embeddings,
                                       std::size_t tokens,
                                       TalkerPrefillOutput* output,
                                       std::string* error, bool capture_layer0,
                                       bool reuse_prefix) {
  if (output == nullptr) {
    SetError(error, "Qwen3-TTS prefill output must not be null");
    return false;
  }
  *output = {};
  const auto& config = impl_->model.config.talker;
  if (tokens == 0 || tokens > impl_->maximum_tokens ||
      input_embeddings.size() != tokens * config.hidden_size) {
    SetError(error, "Qwen3-TTS prefill embedding shape is invalid");
    return false;
  }

  Impl::PendingKvSnapshot pending_snapshot;
  try {
    std::size_t prefix_tokens = 0;
    const std::size_t total_heads =
        static_cast<std::size_t>(config.num_hidden_layers) *
        config.num_key_value_heads;
    reuse_prefix = reuse_prefix && impl_->PrefixReuseExact();
    if (reuse_prefix && !capture_layer0) {
      const std::size_t in_place = CommonPrefixRows(
          input_embeddings, tokens, impl_->cached_prompt_embeddings,
          impl_->cached_kv_tokens, config.hidden_size);
      if (in_place == tokens && impl_->cached_exact_tokens == tokens) {
        output->last_hidden = impl_->cached_exact_last_hidden;
        output->logits = impl_->cached_exact_logits;
        impl_->talker_cache_tokens = tokens;
        return true;
      }

      std::size_t best_snap_match = 0;
      auto best_snap = impl_->kv_snapshots.end();
      for (auto it = impl_->kv_snapshots.begin();
           it != impl_->kv_snapshots.end(); ++it) {
        const std::size_t matched =
            CommonPrefixRows(input_embeddings, tokens, (*it)->prompt_embeddings,
                             (*it)->tokens, config.hidden_size);
        if (matched > best_snap_match) {
          best_snap_match = matched;
          best_snap = it;
        }
      }

      if (best_snap != impl_->kv_snapshots.end() && best_snap_match == tokens &&
          (*best_snap)->exact_tokens == tokens && best_snap_match > in_place) {
        LaunchRestoreKvPrefixBf16(
            (*best_snap)->key_bf16.get(), (*best_snap)->value_bf16.get(),
            impl_->key_cache.get(), impl_->value_cache.get(), total_heads,
            impl_->maximum_tokens, (*best_snap)->tokens, tokens,
            config.head_dim, impl_->stream);
        RequireHip(hipStreamSynchronize(impl_->stream),
                   "hipStreamSynchronize restore exact talker KV");
        RequireHip(hipGetLastError(), "Qwen3-TTS restore exact talker KV");
        if (best_snap != impl_->kv_snapshots.begin()) {
          std::rotate(impl_->kv_snapshots.begin(), best_snap, best_snap + 1);
        }
        const auto& snap = *impl_->kv_snapshots.front();
        impl_->cached_prompt_embeddings = snap.prompt_embeddings;
        impl_->cached_kv_tokens = tokens;
        impl_->cached_exact_tokens = tokens;
        impl_->cached_exact_last_hidden = snap.exact_last_hidden;
        impl_->cached_exact_logits = snap.exact_logits;
        impl_->talker_cache_tokens = tokens;
        output->last_hidden = snap.exact_last_hidden;
        output->logits = snap.exact_logits;
        return true;
      }

      const std::size_t best_match = std::max(in_place, best_snap_match);
      prefix_tokens = std::min(best_match, tokens - 1);
      if (best_snap != impl_->kv_snapshots.end() &&
          best_snap_match > in_place && prefix_tokens > 0) {
        LaunchRestoreKvPrefixBf16(
            (*best_snap)->key_bf16.get(), (*best_snap)->value_bf16.get(),
            impl_->key_cache.get(), impl_->value_cache.get(), total_heads,
            impl_->maximum_tokens, (*best_snap)->tokens, prefix_tokens,
            config.head_dim, impl_->stream);
      }
    }

    impl_->talker_cache_tokens = 0;
    impl_->cached_kv_tokens = 0;
    impl_->cached_exact_tokens = 0;
    const std::size_t suffix_tokens = tokens - prefix_tokens;
    const std::size_t hidden_elements = suffix_tokens * config.hidden_size;
    const std::size_t ffn_elements = suffix_tokens * config.intermediate_size;
    RequireHip(hipMemcpyAsync(impl_->hidden.get(),
                              input_embeddings.data() +
                                  (prefix_tokens * config.hidden_size),
                              hidden_elements * sizeof(float),
                              hipMemcpyHostToDevice, impl_->stream),
               "hipMemcpyAsync prefill embeddings");
    // Each layer overwrites the suffix range [prefix_tokens, tokens) before
    // causal attention; prefix [0, prefix_tokens) is already resident in K/V.

    impl_->RmsNormToBfloat16(
        impl_->hidden.get(), impl_->layers.front().input_norm.values.get(),
        suffix_tokens, config.hidden_size, config.rms_norm_eps);
    for (std::size_t layer = 0; layer < impl_->layers.size(); ++layer) {
      const LayerWeights& weights = impl_->layers[layer];
      impl_->PrefillGemm(weights.q, impl_->bfloat16_scratch.get(),
                         impl_->q.get(), suffix_tokens,
                         config.num_attention_heads * config.head_dim,
                         config.hidden_size);
      impl_->PrefillGemm(weights.k, impl_->bfloat16_scratch.get(),
                         impl_->k.get(), suffix_tokens,
                         config.num_key_value_heads * config.head_dim,
                         config.hidden_size);
      impl_->PrefillGemm(weights.v, impl_->bfloat16_scratch.get(),
                         impl_->v.get(), suffix_tokens,
                         config.num_key_value_heads * config.head_dim,
                         config.hidden_size);
      const bool cached = impl_->NormalizeRotateQkv(
          impl_->q.get(), impl_->k.get(), impl_->v.get(),
          weights.q_norm.values.get(), weights.k_norm.values.get(),
          suffix_tokens, config.num_attention_heads, config.num_key_value_heads,
          config.head_dim, static_cast<std::uint32_t>(prefix_tokens),
          config.rope_theta, config.rms_norm_eps, impl_->key_cache.get(),
          impl_->value_cache.get(), layer, impl_->maximum_tokens);
      LaunchBfloat16Attention(
          impl_->q.get(), impl_->k.get(), impl_->v.get(),
          impl_->key_cache.get(), impl_->value_cache.get(),
          impl_->bfloat16_scratch.get(), layer, prefix_tokens, suffix_tokens,
          impl_->maximum_tokens, config.num_attention_heads,
          config.num_key_value_heads, config.head_dim, impl_->stream, cached);
      impl_->PrefillGemm(weights.o, impl_->bfloat16_scratch.get(),
                         impl_->attention_output.get(), suffix_tokens,
                         config.hidden_size,
                         config.num_attention_heads * config.head_dim);
      impl_->ResidualAddNormToBfloat16(
          impl_->attention_output.get(), weights.post_norm.values.get(),
          suffix_tokens, config.hidden_size, config.rms_norm_eps);
      impl_->PrefillGemm(weights.gate, impl_->bfloat16_scratch.get(),
                         impl_->gate.get(), suffix_tokens,
                         config.intermediate_size, config.hidden_size);
      impl_->PrefillGemm(weights.up, impl_->bfloat16_scratch.get(),
                         impl_->up.get(), suffix_tokens,
                         config.intermediate_size, config.hidden_size);
      LaunchBfloat16SwiGlu(impl_->gate.get(), impl_->up.get(), nullptr,
                           impl_->bfloat16_scratch.get(), ffn_elements,
                           impl_->stream);
      impl_->PrefillGemm(weights.down, impl_->bfloat16_scratch.get(),
                         impl_->feed_forward_output.get(), suffix_tokens,
                         config.hidden_size, config.intermediate_size);
      // The next layer opens with an RMSNorm, so the trailing residual folds
      // into it; the last layer folds into the talker's final norm.
      impl_->ResidualAddNormToBfloat16(
          impl_->feed_forward_output.get(),
          layer + 1 < impl_->layers.size()
              ? impl_->layers[layer + 1].input_norm.values.get()
              : impl_->final_norm.values.get(),
          suffix_tokens, config.hidden_size, config.rms_norm_eps);

      if (capture_layer0 && layer == 0) {
        output->layer0_output.resize(hidden_elements);
        RequireHip(
            hipMemcpyAsync(output->layer0_output.data(), impl_->hidden.get(),
                           hidden_elements * sizeof(float),
                           hipMemcpyDeviceToHost, impl_->stream),
            "hipMemcpyAsync layer0 output");
      }
    }

    const auto* last_hidden_bfloat16 =
        impl_->bfloat16_scratch.get() +
        ((suffix_tokens - 1) * config.hidden_size);
    impl_->Gemm(impl_->codec_head, last_hidden_bfloat16, impl_->logits.get(), 1,
                config.vocab_size, config.hidden_size);
    LaunchRoundBfloat16InPlace(impl_->logits.get(), config.vocab_size,
                               impl_->stream);

    output->last_hidden.resize(config.hidden_size);
    output->logits.resize(config.vocab_size);
    LaunchBfloat16ToFloat(last_hidden_bfloat16, impl_->attention_output.get(),
                          config.hidden_size, impl_->stream);
    RequireHip(hipMemcpyAsync(output->last_hidden.data(),
                              impl_->attention_output.get(),
                              config.hidden_size * sizeof(float),
                              hipMemcpyDeviceToHost, impl_->stream),
               "hipMemcpyAsync final hidden");
    RequireHip(hipMemcpyAsync(output->logits.data(), impl_->logits.get(),
                              config.vocab_size * sizeof(float),
                              hipMemcpyDeviceToHost, impl_->stream),
               "hipMemcpyAsync logits");
    if (reuse_prefix && !capture_layer0) {
      // The snapshot is an optimization: when it cannot be stored (for
      // example the allocation fails), the request still succeeds uncached.
      try {
        pending_snapshot = impl_->QueueKvSnapshot(input_embeddings, tokens);
      } catch (const std::exception&) {
        pending_snapshot = {};
      }
    }
    RequireHip(hipStreamSynchronize(impl_->stream), "hipStreamSynchronize");
    RequireHip(hipGetLastError(), "Qwen3-TTS HIP prefill");
    impl_->talker_cache_tokens = tokens;
    impl_->cached_prompt_embeddings.assign(input_embeddings.begin(),
                                           input_embeddings.end());
    impl_->cached_kv_tokens = tokens;
    impl_->cached_exact_tokens = tokens;
    impl_->cached_exact_last_hidden = output->last_hidden;
    impl_->cached_exact_logits = output->logits;
    if (reuse_prefix && !capture_layer0) {
      impl_->CommitKvSnapshot(std::move(pending_snapshot), output->last_hidden,
                              output->logits);
    }
    return true;
  } catch (const std::exception& exception) {
    (void)hipStreamSynchronize(impl_->stream);
    (void)hipGetLastError();
    impl_->talker_cache_tokens = 0;
    impl_->cached_kv_tokens = 0;
    impl_->cached_exact_tokens = 0;
    SetError(error, exception.what());
    *output = {};
    return false;
  }
}

bool TalkerHipRuntime::BuildCustomVoicePrompt(
    std::span<const std::uint32_t> input_ids,
    std::span<const std::uint32_t> instruction_ids, std::string_view speaker,
    std::string_view language, CustomVoicePromptOutput* output,
    std::string* error) {
  return BuildConditionedPrompt(input_ids, instruction_ids, speaker, language,
                                true, output, error);
}

bool TalkerHipRuntime::BuildVoiceDesignPrompt(
    std::span<const std::uint32_t> input_ids,
    std::span<const std::uint32_t> instruction_ids, std::string_view language,
    TalkerPromptOutput* output, std::string* error) {
  return BuildConditionedPrompt(input_ids, instruction_ids, {}, language, false,
                                output, error);
}

bool TalkerHipRuntime::BuildConditionedPrompt(
    std::span<const std::uint32_t> input_ids,
    std::span<const std::uint32_t> instruction_ids, std::string_view speaker,
    std::string_view language, bool include_speaker, TalkerPromptOutput* output,
    std::string* error) {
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
    if (!BuildNonIclPrompt(prompt_input, output, error)) {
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
      if (!BuildNonIclPrompt(prompt_input, output, error)) {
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
    if (!PrefillInternal(prompt.embeddings, prompt.tokens, &current, error,
                         /*capture_layer0=*/false, /*reuse_prefix=*/true)) {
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
  if (impl_->extra_slots.empty()) {
    return;
  }
  (void)hipStreamSynchronize(impl_->stream);
  impl_->extra_slots.clear();
}

bool TalkerHipRuntime::PrefillSlot(std::size_t slot,
                                   std::span<const float> input_embeddings,
                                   std::size_t tokens,
                                   TalkerPrefillOutput* output,
                                   std::string* error) {
  if (slot == 0) {
    return PrefillInternal(input_embeddings, tokens, output, error,
                           /*capture_layer0=*/false, /*reuse_prefix=*/true);
  }
  if (output == nullptr) {
    SetError(error, "Qwen3-TTS prefill output must not be null");
    return false;
  }
  *output = {};
  const auto& config = impl_->model.config.talker;
  if (tokens == 0 || tokens > impl_->maximum_tokens ||
      input_embeddings.size() != tokens * config.hidden_size) {
    SetError(error, "Qwen3-TTS prefill embedding shape is invalid");
    return false;
  }
  try {
    const auto sv = impl_->EnsureSlot(slot, tokens);
    if (tokens > sv.capacity) {
      throw std::length_error("Qwen3-TTS prefill exceeds slot capacity");
    }
    *sv.cache_tokens = 0;

    const std::size_t total_heads =
        static_cast<std::size_t>(config.num_hidden_layers) *
        config.num_key_value_heads;
    std::size_t best_snap_match = 0;
    auto best_snap = impl_->kv_snapshots.end();
    const bool reuse = impl_->PrefixReuseExact();
    for (auto it = impl_->kv_snapshots.begin();
         reuse && it != impl_->kv_snapshots.end(); ++it) {
      const std::size_t matched =
          CommonPrefixRows(input_embeddings, tokens, (*it)->prompt_embeddings,
                           (*it)->tokens, config.hidden_size);
      if (matched > best_snap_match) {
        best_snap_match = matched;
        best_snap = it;
      }
    }

    if (best_snap != impl_->kv_snapshots.end() && best_snap_match == tokens &&
        (*best_snap)->exact_tokens == tokens) {
      LaunchRestoreKvPrefixBf16(
          (*best_snap)->key_bf16.get(), (*best_snap)->value_bf16.get(),
          sv.key_cache, sv.value_cache, total_heads, sv.capacity,
          (*best_snap)->tokens, tokens, config.head_dim, impl_->stream);
      RequireHip(hipStreamSynchronize(impl_->stream),
                 "hipStreamSynchronize restore exact slot talker KV");
      RequireHip(hipGetLastError(), "Qwen3-TTS restore exact slot talker KV");
      if (best_snap != impl_->kv_snapshots.begin()) {
        std::rotate(impl_->kv_snapshots.begin(), best_snap, best_snap + 1);
      }
      const auto& snap = *impl_->kv_snapshots.front();
      *sv.cache_tokens = tokens;
      output->last_hidden = snap.exact_last_hidden;
      output->logits = snap.exact_logits;
      return true;
    }

    const std::size_t prefix_tokens =
        best_snap != impl_->kv_snapshots.end()
            ? std::min(best_snap_match, tokens - 1)
            : 0;
    if (prefix_tokens > 0) {
      LaunchRestoreKvPrefixBf16(
          (*best_snap)->key_bf16.get(), (*best_snap)->value_bf16.get(),
          sv.key_cache, sv.value_cache, total_heads, sv.capacity,
          (*best_snap)->tokens, prefix_tokens, config.head_dim, impl_->stream);
    }

    const std::size_t suffix_tokens = tokens - prefix_tokens;
    const std::size_t hidden_elements = suffix_tokens * config.hidden_size;
    const std::size_t ffn_elements = suffix_tokens * config.intermediate_size;
    RequireHip(hipMemcpyAsync(impl_->hidden.get(),
                              input_embeddings.data() +
                                  (prefix_tokens * config.hidden_size),
                              hidden_elements * sizeof(float),
                              hipMemcpyHostToDevice, impl_->stream),
               "hipMemcpyAsync prefill embeddings");
    impl_->RmsNormToBfloat16(
        impl_->hidden.get(), impl_->layers.front().input_norm.values.get(),
        suffix_tokens, config.hidden_size, config.rms_norm_eps);
    for (std::size_t layer = 0; layer < impl_->layers.size(); ++layer) {
      const LayerWeights& weights = impl_->layers[layer];
      impl_->PrefillGemm(weights.q, impl_->bfloat16_scratch.get(),
                         impl_->q.get(), suffix_tokens,
                         config.num_attention_heads * config.head_dim,
                         config.hidden_size);
      impl_->PrefillGemm(weights.k, impl_->bfloat16_scratch.get(),
                         impl_->k.get(), suffix_tokens,
                         config.num_key_value_heads * config.head_dim,
                         config.hidden_size);
      impl_->PrefillGemm(weights.v, impl_->bfloat16_scratch.get(),
                         impl_->v.get(), suffix_tokens,
                         config.num_key_value_heads * config.head_dim,
                         config.hidden_size);
      const bool cached = impl_->NormalizeRotateQkv(
          impl_->q.get(), impl_->k.get(), impl_->v.get(),
          weights.q_norm.values.get(), weights.k_norm.values.get(),
          suffix_tokens, config.num_attention_heads, config.num_key_value_heads,
          config.head_dim, static_cast<std::uint32_t>(prefix_tokens),
          config.rope_theta, config.rms_norm_eps, sv.key_cache, sv.value_cache,
          layer, sv.capacity);
      LaunchBfloat16Attention(
          impl_->q.get(), impl_->k.get(), impl_->v.get(), sv.key_cache,
          sv.value_cache, impl_->bfloat16_scratch.get(), layer, prefix_tokens,
          suffix_tokens, sv.capacity, config.num_attention_heads,
          config.num_key_value_heads, config.head_dim, impl_->stream, cached);
      impl_->PrefillGemm(weights.o, impl_->bfloat16_scratch.get(),
                         impl_->attention_output.get(), suffix_tokens,
                         config.hidden_size,
                         config.num_attention_heads * config.head_dim);
      impl_->ResidualAddNormToBfloat16(
          impl_->attention_output.get(), weights.post_norm.values.get(),
          suffix_tokens, config.hidden_size, config.rms_norm_eps);
      impl_->PrefillGemm(weights.gate, impl_->bfloat16_scratch.get(),
                         impl_->gate.get(), suffix_tokens,
                         config.intermediate_size, config.hidden_size);
      impl_->PrefillGemm(weights.up, impl_->bfloat16_scratch.get(),
                         impl_->up.get(), suffix_tokens,
                         config.intermediate_size, config.hidden_size);
      LaunchBfloat16SwiGlu(impl_->gate.get(), impl_->up.get(), nullptr,
                           impl_->bfloat16_scratch.get(), ffn_elements,
                           impl_->stream);
      impl_->PrefillGemm(weights.down, impl_->bfloat16_scratch.get(),
                         impl_->feed_forward_output.get(), suffix_tokens,
                         config.hidden_size, config.intermediate_size);
      impl_->ResidualAddNormToBfloat16(
          impl_->feed_forward_output.get(),
          layer + 1 < impl_->layers.size()
              ? impl_->layers[layer + 1].input_norm.values.get()
              : impl_->final_norm.values.get(),
          suffix_tokens, config.hidden_size, config.rms_norm_eps);
    }

    const auto* last_hidden_bfloat16 =
        impl_->bfloat16_scratch.get() +
        ((suffix_tokens - 1) * config.hidden_size);
    impl_->Gemm(impl_->codec_head, last_hidden_bfloat16, impl_->logits.get(), 1,
                config.vocab_size, config.hidden_size);
    LaunchRoundBfloat16InPlace(impl_->logits.get(), config.vocab_size,
                               impl_->stream);
    output->last_hidden.resize(config.hidden_size);
    output->logits.resize(config.vocab_size);
    LaunchBfloat16ToFloat(last_hidden_bfloat16, impl_->attention_output.get(),
                          config.hidden_size, impl_->stream);
    RequireHip(hipMemcpyAsync(output->last_hidden.data(),
                              impl_->attention_output.get(),
                              config.hidden_size * sizeof(float),
                              hipMemcpyDeviceToHost, impl_->stream),
               "hipMemcpyAsync slot prefill hidden");
    RequireHip(hipMemcpyAsync(output->logits.data(), impl_->logits.get(),
                              config.vocab_size * sizeof(float),
                              hipMemcpyDeviceToHost, impl_->stream),
               "hipMemcpyAsync slot prefill logits");
    RequireHip(hipStreamSynchronize(impl_->stream),
               "hipStreamSynchronize slot prefill");
    RequireHip(hipGetLastError(), "Qwen3-TTS HIP slot prefill");
    *sv.cache_tokens = tokens;
    return true;
  } catch (const std::exception& exception) {
    (void)hipStreamSynchronize(impl_->stream);
    (void)hipGetLastError();
    SetError(error, exception.what());
    *output = {};
    return false;
  }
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

      // Step 0: project only the B talker hidden rows, scatter to even rows,
      // and gather precomputed projected first-code embeddings into odd rows.
      impl_->ProjectPredictorInputTo(impl_->attention_output.get(),
                                     impl_->normalized.get(), batch);
      LaunchScatterStridedFloatRows(impl_->normalized.get(),
                                    impl_->hidden.get(), batch, 2, 0,
                                    predictor.hidden_size, impl_->stream);
      LaunchBatchedProjectedPredictorLookupIndirect(
          impl_->projected_codec_embedding.get(),
          impl_->predictor_frame_codes.get(), code_groups, 0, talker.vocab_size,
          impl_->hidden.get(), 2, 1, batch, predictor.hidden_size,
          impl_->stream);
      slot_args.tokens_per_slot = 2;
      for (std::size_t b = 0; b < batch; ++b) {
        slot_args.positions[b] = 0;
      }
      run_predictor_layers(2 * batch);
      LaunchGatherStridedBfloat16Rows(
          impl_->bfloat16_scratch.get(), impl_->predictor_head_inputs.get(),
          batch, 2, 1, predictor.hidden_size, impl_->stream);
      impl_->GemvDecode(impl_->predictor_heads[0],
                        impl_->predictor_head_inputs.get(), impl_->logits.get(),
                        batch, vocab, predictor.hidden_size);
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
            static_cast<std::uint32_t>(vocab), impl_->hidden.get(), 1, 0, batch,
            predictor.hidden_size, impl_->stream);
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

      std::uint32_t nonfinite = 0;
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
    std::vector<TalkerPrefillOutput>* outputs, std::string* error) {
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

    impl_->RmsNormToBfloat16(impl_->hidden.get(),
                             impl_->layers.front().input_norm.values.get(),
                             batch, config.hidden_size, config.rms_norm_eps);
    for (std::size_t layer = 0; layer < impl_->layers.size(); ++layer) {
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
      LaunchBfloat16AttentionBatched(
          impl_->q.get(), impl_->bfloat16_scratch.get(), slot_args, layer,
          config.num_attention_heads, config.num_key_value_heads,
          config.head_dim, impl_->stream);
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

    impl_->GemvDecode(impl_->codec_head, impl_->bfloat16_scratch.get(),
                      impl_->logits.get(), batch, config.vocab_size,
                      config.hidden_size);
    LaunchRoundBfloat16InPlace(impl_->logits.get(), batch * config.vocab_size,
                               impl_->stream);
    LaunchBfloat16ToFloat(impl_->bfloat16_scratch.get(),
                          impl_->attention_output.get(),
                          batch * config.hidden_size, impl_->stream);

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
                                              std::string* error) {
  if (error != nullptr) {
    *error = "Qwen3-TTS HIP support is not enabled";
  }
  return false;
}

bool TalkerHipRuntime::BuildVoiceDesignPrompt(std::span<const std::uint32_t>,
                                              std::span<const std::uint32_t>,
                                              std::string_view,
                                              TalkerPromptOutput*,
                                              std::string* error) {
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
    std::string* error) {
  if (error != nullptr) {
    *error = "Qwen3-TTS HIP support is not enabled";
  }
  return false;
}

}  // namespace gufo::models::qwen3_tts::hip

#endif  // defined(ENGINE_ENABLE_HIP)
