#include "encoder_runtime.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <exception>
#include <gufo/ext/experimental/buffer_sink.hpp>
#include <gufo/ext/experimental/hip_utils.hpp>
#include <gufo/ext/memory_need.hpp>
#include <map>
#include <string>
#include <utility>

#include "audio_runtime.hpp"
#include "batch_scheduler.hpp"
#include "image_processor.hpp"
#include "loader.hpp"
#include "projections.hpp"
#include "text_ops.hpp"
#include "vision_ops.hpp"

namespace gufo::models::embedding_gemma2::hip {
namespace {

/// Owning device allocation.
class DeviceBuffer {
public:
  DeviceBuffer() = default;
  /// With `counting` the request is only added up and there is no memory.
  explicit DeviceBuffer(std::size_t bytes,
                        gufo::hip::BufferSink* counting = nullptr)
      : bytes_(bytes) {
    if (counting != nullptr)
      (void)counting->Loose(&data_, bytes, "buffer");
    else
      HIP_CHECK(hipMalloc(&data_, bytes));
  }
  ~DeviceBuffer() {
    if (data_ != nullptr) {
      gufo::hip::LogCleanupError(hipFree(data_));
    }
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept
      : data_(std::exchange(other.data_, nullptr)),
        bytes_(std::exchange(other.bytes_, 0)) {}
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      if (data_ != nullptr) {
        gufo::hip::LogCleanupError(hipFree(data_));
      }
      data_ = std::exchange(other.data_, nullptr);
      bytes_ = std::exchange(other.bytes_, 0);
    }
    return *this;
  }

  template<typename T = void>
  [[nodiscard]] T* get() const {
    return static_cast<T*>(data_);
  }
  [[nodiscard]] std::size_t bytes() const { return bytes_; }

  void Upload(std::size_t offset, const void* host, std::size_t bytes) const {
    HIP_CHECK(hipMemcpy(static_cast<std::byte*>(data_) + offset, host, bytes,
                        hipMemcpyHostToDevice));
  }

  /// Queues the copy on `stream`, ordered with the kernels that read it. The
  /// host memory must stay valid until the stream is synchronized.
  void UploadAsync(std::size_t offset, const void* host, std::size_t bytes,
                   hipStream_t stream) const {
    HIP_CHECK(hipMemcpyAsync(static_cast<std::byte*>(data_) + offset, host,
                             bytes, hipMemcpyHostToDevice, stream));
  }

private:
  void* data_{nullptr};
  std::size_t bytes_{0};
};

/// How the rows of a weight are packed for the kernel that reads it.
struct Packing {
  std::uint32_t inner{0};
  bool gated{false};
  /// Set for the query, key and value projections.
  const QkvLayout* qkv{nullptr};
};

DeviceBuffer UploadPacked(const std::uint16_t* weight, std::size_t count,
                          const Packing& packing,
                          gufo::hip::BufferSink* counting = nullptr) {
  DeviceBuffer buffer(count * sizeof(std::uint16_t), counting);
  if (counting != nullptr)
    return buffer;
  std::vector<std::uint16_t> packed(count);
  if (packing.qkv != nullptr)
    PackQkvWeights(weight, *packing.qkv, packing.inner, packed.data());
  else
    PackWeights(weight, static_cast<std::uint32_t>(count / packing.inner),
                packing.inner, packing.gated, packed.data());
  buffer.Upload(0, packed.data(), buffer.bytes());
  return buffer;
}

/// The rows of the BF16 tensors `names`, one after the other.
DeviceBuffer UploadPacked(const TensorStore& store,
                          const std::vector<std::string>& names,
                          const Packing& packing,
                          gufo::hip::BufferSink* counting = nullptr) {
  std::size_t bytes = 0;
  for (const std::string& name : names)
    bytes += store.Find(name)->byte_count;
  std::vector<std::uint16_t> weight;
  if (counting == nullptr) {
    weight.resize(bytes / sizeof(std::uint16_t));
    std::size_t at = 0;
    for (const std::string& name : names) {
      const Tensor* tensor = store.Find(name);
      std::memcpy(reinterpret_cast<std::byte*>(weight.data()) + at,
                  tensor->data, tensor->byte_count);
      at += tensor->byte_count;
    }
  }
  return UploadPacked(weight.data(), bytes / sizeof(std::uint16_t), packing,
                      counting);
}

/// Rows of cosines and then sines, for every position up to the context limit.
/// The code computes them in double precision so the floats are correctly
/// rounded.
DeviceBuffer BuildRotary(std::uint32_t head_dim, double theta,
                         std::size_t positions,
                         gufo::hip::BufferSink* counting) {
  const std::size_t half = head_dim / 2U;
  DeviceBuffer table(positions * head_dim * sizeof(float), counting);
  if (counting != nullptr)
    return table;
  std::vector<float> values(positions * head_dim);
  for (std::size_t i = 0; i < half; ++i) {
    const double frequency =
        std::pow(theta, -static_cast<double>(2U * i) / head_dim);
    for (std::size_t p = 0; p < positions; ++p) {
      const double angle = static_cast<double>(p) * frequency;
      values[p * head_dim + i] = static_cast<float>(std::cos(angle));
      values[p * head_dim + half + i] = static_cast<float>(std::sin(angle));
    }
  }
  table.Upload(0, values.data(), table.bytes());
  return table;
}

struct LayerWeights {
  DeviceBuffer input_norm, post_attention_norm, pre_feedforward_norm,
      post_feedforward_norm;
  DeviceBuffer qkv, output, query_norm, key_norm;
  DeviceBuffer gate_up, down;
  // The per-layer input block of the text layers.
  DeviceBuffer ple_input, ple_gate, ple_projection, ple_post_norm;
  float layer_scalar{1.0F};
};

// Rows of the chunks that pass through a layer one after the other, except for
// its attention. Their activations and the layer's weights fit in the cache.
constexpr std::size_t kChunkRows = 2048;
static_assert(kMaxSequenceTokens % kChunkRows == 0);

/// Every sequence begins at a multiple of 16 rows. Its embedding is then the
/// same, bit for bit, wherever it is in a batch.
constexpr std::size_t AlignRows(std::size_t rows) {
  return (rows + 15) / 16 * 16;
}

}  // namespace

struct EncoderRuntime::Impl {
  LoadResult loaded;
  std::string model_dir;
  struct Vision {
    DeviceBuffer input, position_table, projection, rotary;
    std::vector<LayerWeights> layers;
    DeviceBuffer pixels, state, normed, query, key, value, context, temp, act,
        pooled, features;
    /// Soft tokens per image the scratch above holds.
    std::size_t capacity{0};
  };
  std::unique_ptr<Vision> vision;
  std::unique_ptr<AudioRuntime> audio;
  hipStream_t stream{nullptr};

  // Host staging for the per-batch index uploads. Asynchronous copies read
  // these until the stream is synchronized, so they outlive RunBatch.
  std::vector<std::uint32_t> host_ids, host_pool;
  std::vector<RowBounds> host_bounds;

  DeviceBuffer embed_table, final_norm, embedding_projection, ple_norm;
  std::vector<LayerWeights> layers;
  std::map<std::pair<std::uint32_t, float>, DeviceBuffer> rope;

  // Scratch, sized for kMaxSequenceTokens.
  DeviceBuffer token_ids, bounds, pool;
  // Of the whole batch. The operands of one layer's attention are read while
  // those of the next are written.
  DeviceBuffer state, embeddings_bf16, projected_f32, sums_f32;
  struct {
    DeviceBuffer query, key, value;
  } operands[2];
  // Of one chunk.
  DeviceBuffer normed_bf16, context_bf16, temp_f32, act_bf16, ple_f32;
  // Target of the device probe that runs after a failed batch.
  DeviceBuffer probe;
  std::atomic<bool> lost{false};

  // Packs concurrent text calls into shared batches, gives each call with an
  // image a batch of its own, and runs one batch at a time.
  BatchScheduler scheduler{
      kMaxSequenceTokens,
      [this](const std::vector<const EncoderSequence*>& sequences,
             std::vector<std::vector<float>>* embeddings, std::string* error) {
        return OnDevice([&] { RunBatch(sequences, embeddings); }, error);
      }};

  ~Impl() {
    audio.reset();
    if (stream != nullptr) {
      gufo::hip::LogCleanupError(hipStreamDestroy(stream));
    }
  }

  /// Reports what the load will hold, by running Upload() and Allocate()
  /// without the device.
  void AnnounceNeed();
  // With `counting` these two only add up what they would take.
  void Upload(gufo::hip::BufferSink* counting = nullptr);
  void LoadVision();
  void ReserveVision(std::size_t soft_tokens);
  void RunVision(const ImagePatches& image, std::size_t rows,
                 std::size_t first);
  /// Replaces the embeddings of `count` rows of a batch of `rows` rows.
  void InsertFeatures(const float* features, std::size_t rows,
                      std::size_t first, std::size_t count);
  void Allocate(gufo::hip::BufferSink* counting = nullptr);
  // Mirrors the text server's probe: after a reset even a 4-byte memset
  // fails, while an ordinary kernel or library failure leaves it working.
  [[nodiscard]] bool DeviceUsable();

  /// Runs a short sequence, so that every kernel is loaded before the first
  /// request.
  void Warmup();

  /// Runs as many of the sequences from `first` on as the scratch has rows for,
  /// and returns the first one that is left.
  std::size_t RunRows(const std::vector<const EncoderSequence*>& sequences,
                      std::size_t first,
                      std::vector<std::vector<float>>* embeddings);
  void RunBatch(const std::vector<const EncoderSequence*>& sequences,
                std::vector<std::vector<float>>* embeddings);
  // Runs scheduled device work and turns a failure into an error, confirming
  // a lost device with the probe.
  bool OnDevice(const std::function<void()>& work, std::string* error);
};

void EncoderRuntime::Impl::AnnounceNeed() {
  // Beside the counted buffers: the runtime's queues, kernel code and pools,
  // and the library's plans after the warm-up (measured).
  constexpr std::uint64_t kRuntimeBytes = std::uint64_t{310} << 20;
  gufo::hip::CountingSink weights;
  gufo::hip::CountingSink buffers;
  Upload(&weights);
  Allocate(&buffers);
  rope.clear();
  ext::AnnounceNeed({.weight_bytes = weights.bytes(),
                     .buffer_bytes = buffers.bytes() + kRuntimeBytes,
                     .error_bytes = ext::kCountedNeedErrorBytes});
}

void EncoderRuntime::Impl::Upload(gufo::hip::BufferSink* counting) {
  const TensorStore& store = *loaded.store;
  const std::string prefix = kTextTensorPrefix;
  const auto upload = [&](const std::string& name) {
    const Tensor* tensor = store.Find(name);
    DeviceBuffer buffer(tensor->byte_count, counting);
    if (counting == nullptr)
      buffer.Upload(0, tensor->data, tensor->byte_count);
    return buffer;
  };
  embed_table = upload(prefix + "embed_tokens.weight");
  final_norm = upload(prefix + "norm.weight");
  ple_norm = upload(prefix + "ple.per_layer_projection_norm.weight");

  const TextConfig& text = loaded.config.text;
  const std::uint32_t hidden = text.hidden_size;
  const std::uint32_t per_layer = text.hidden_size_per_layer_input;
  embedding_projection = UploadPacked(
      store, {prefix + "embedding_projection.weight"}, {hidden}, counting);
  for (const LayerGeometry& geometry : text.layers) {
    const auto key = std::make_pair(geometry.head_dim, geometry.rope_theta);
    if (!rope.contains(key)) {
      rope.emplace(key, BuildRotary(geometry.head_dim, geometry.rope_theta,
                                    kMaxSequenceTokens, counting));
    }
  }
  const Tensor* ple_projection =
      store.Find(prefix + "ple.per_layer_model_projection.weight");
  layers.resize(text.num_hidden_layers);
  for (std::size_t index = 0; index < layers.size(); ++index) {
    const std::string p = prefix + "layers." + std::to_string(index) + ".";
    LayerWeights& layer = layers[index];
    const LayerGeometry& geometry = text.layers[index];
    const QkvLayout layout{text.num_attention_heads,
                           geometry.num_key_value_heads, geometry.head_dim};
    const auto packed = [&](const std::vector<std::string>& names,
                            const Packing& packing) {
      std::vector<std::string> paths;
      for (const std::string& name : names)
        paths.push_back(p + name + ".weight");
      return UploadPacked(store, paths, packing, counting);
    };
    layer.input_norm = upload(p + "input_layernorm.weight");
    layer.post_attention_norm = upload(p + "post_attention_layernorm.weight");
    layer.pre_feedforward_norm = upload(p + "pre_feedforward_layernorm.weight");
    layer.post_feedforward_norm =
        upload(p + "post_feedforward_layernorm.weight");
    std::uint16_t scalar = 0;
    std::memcpy(&scalar, store.Find(p + "layer_scalar")->data, sizeof(scalar));
    layer.layer_scalar =
        std::bit_cast<float>(static_cast<std::uint32_t>(scalar) << 16U);
    layer.qkv =
        packed({"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"},
               {hidden, false, &layout});
    layer.output =
        packed({"self_attn.o_proj"}, {layout.num_heads * layout.head_dim});
    layer.query_norm = upload(p + "self_attn.q_norm.weight");
    layer.key_norm = upload(p + "self_attn.k_norm.weight");
    layer.gate_up = packed({"mlp.gate_proj", "mlp.up_proj"}, {hidden, true});
    layer.down = packed({"mlp.down_proj"}, {text.intermediate_size});
    // This layer's rows of the projection that all layers share.
    const std::size_t share = std::size_t{per_layer} * hidden;
    layer.ple_input = UploadPacked(
        reinterpret_cast<const std::uint16_t*>(ple_projection->data) +
            index * share,
        share, {hidden}, counting);
    layer.ple_gate = packed({"ple_block.per_layer_input_gate"}, {hidden});
    layer.ple_projection =
        packed({"ple_block.per_layer_projection"}, {per_layer});
    layer.ple_post_norm =
        upload(p + "ple_block.post_per_layer_input_norm.weight");
  }
}

void EncoderRuntime::Impl::LoadVision() {
  if (vision)
    return;
  std::string processor_error;
  if (!ValidateImageProcessor(model_dir, &processor_error))
    throw std::runtime_error(processor_error);
  auto weights = LoadModelDirectory(model_dir, true);
  if (!weights.ok)
    throw std::runtime_error(weights.error);
  auto candidate = std::make_unique<Vision>();
  const auto upload = [&](const std::string& name) {
    const auto* tensor = weights.store->Find(name);
    DeviceBuffer buffer(tensor->byte_count);
    buffer.Upload(0, tensor->data, tensor->byte_count);
    return buffer;
  };
  const auto packed = [&](const std::vector<std::string>& names,
                          std::uint32_t inner, bool gated = false) {
    return UploadPacked(*weights.store, names, {inner, gated});
  };
  candidate->input =
      packed({"vision_tower.patch_embedder.input_proj.weight"}, 768);
  candidate->position_table =
      upload("vision_tower.patch_embedder.position_embedding_table");
  candidate->projection =
      packed({"embed_vision.embedding_projection.weight"}, 768);
  std::vector<float> rotary(std::size_t{kVisionPositions} * 32);
  FillVisionRotary(rotary.data());
  candidate->rotary = DeviceBuffer(rotary.size() * sizeof(float));
  candidate->rotary.Upload(0, rotary.data(), rotary.size() * sizeof(float));
  candidate->layers.resize(16);
  for (unsigned i = 0; i < 16; ++i) {
    auto& layer = candidate->layers[i];
    const std::string p =
        "vision_tower.encoder.layers." + std::to_string(i) + ".";
    layer.input_norm = upload(p + "input_layernorm.weight");
    layer.post_attention_norm = upload(p + "post_attention_layernorm.weight");
    layer.pre_feedforward_norm = upload(p + "pre_feedforward_layernorm.weight");
    layer.post_feedforward_norm =
        upload(p + "post_feedforward_layernorm.weight");
    layer.qkv = packed({p + "self_attn.q_proj.linear.weight",
                        p + "self_attn.k_proj.linear.weight",
                        p + "self_attn.v_proj.linear.weight"},
                       768);
    layer.output = packed({p + "self_attn.o_proj.linear.weight"}, 768);
    layer.query_norm = upload(p + "self_attn.q_norm.weight");
    layer.key_norm = upload(p + "self_attn.k_norm.weight");
    layer.gate_up = packed(
        {p + "mlp.gate_proj.linear.weight", p + "mlp.up_proj.linear.weight"},
        768, true);
    layer.down = packed({p + "mlp.down_proj.linear.weight"}, 3072);
  }
  vision = std::move(candidate);
}

// The scratch starts at the default budget and grows to the smallest budget
// that holds a larger image, so requests at the default keep their footprint.
void EncoderRuntime::Impl::ReserveVision(std::size_t soft_tokens) {
  auto& v = *vision;
  if (soft_tokens <= v.capacity)
    return;
  // Validation caps an image at kMaxImageSoftTokens, the largest budget.
  std::size_t tokens = kMaxImageSoftTokens;
  for (const std::size_t budget : kImageSoftTokenBudgets) {
    if (budget >= std::max<std::size_t>(soft_tokens, kDefaultImageSoftTokens)) {
      tokens = budget;
      break;
    }
  }
  // Earlier images may still be using the old buffers.
  HIP_CHECK(hipStreamSynchronize(stream));
  const std::size_t n = tokens * 9, h = 768;
  // The projections read whole tiles of their packed inputs.
  const std::size_t tiled = PaddedRows(n), padded = VisionPaddedPatches(n);
  v.pixels = DeviceBuffer(n * h * sizeof(float));
  v.state = DeviceBuffer(n * h * sizeof(float));
  v.normed = DeviceBuffer(tiled * h * 2);
  v.query = DeviceBuffer(padded * h * 2);
  v.key = DeviceBuffer(padded * h * 2);
  v.value = DeviceBuffer(padded * h * 2);
  v.context = DeviceBuffer(tiled * h * 2);
  v.temp = DeviceBuffer(n * h * sizeof(float));
  v.act = DeviceBuffer(tiled * 3072 * 2);
  v.pooled = DeviceBuffer(PaddedRows(tokens) * h * 2);
  v.features = DeviceBuffer(tokens * 512 * sizeof(float));
  v.capacity = tokens;
}

void EncoderRuntime::Impl::InsertFeatures(const float* features,
                                          std::size_t rows, std::size_t first,
                                          std::size_t count) {
  const std::size_t hidden = loaded.config.text.hidden_size;
  for (std::size_t done = 0; done < count;) {
    const std::size_t row = first + done;
    const std::size_t chunk = row / kChunkRows * kChunkRows;
    const std::size_t part = std::min(count - done, chunk + kChunkRows - row);
    LaunchVisionInsert(
        features + done * hidden, state.get<float>() + chunk * hidden,
        embeddings_bf16.get<std::uint16_t>() + chunk * hidden,
        std::min(rows - chunk, kChunkRows), row - chunk, part, stream);
    done += part;
  }
}

void EncoderRuntime::Impl::RunVision(const ImagePatches& image,
                                     std::size_t rows, std::size_t first) {
  LoadVision();
  ReserveVision(image.soft_tokens());
  auto& v = *vision;
  const std::size_t n = std::size_t{image.rows} * image.columns;
  v.pixels.UploadAsync(0, image.pixels.data(),
                       image.pixels.size() * sizeof(float), stream);
  constexpr std::uint32_t kHidden = 768, kFfn = 3072;
  constexpr float kEpsilon = 1e-6F;
  float* const temp = v.temp.get<float>();
  float* const hidden = v.state.get<float>();
  LaunchVisionPixels(v.pixels.get<float>(), v.normed.get(), n, stream);
  LaunchProjection(v.input.get(), v.normed.get(), n, temp, kHidden, kHidden,
                   stream);
  LaunchVisionPositions(temp, v.position_table.get(), hidden, n, image.columns,
                        stream);
  LaunchPackedNorm(hidden, v.layers.front().input_norm.get(), v.normed.get(), n,
                   kHidden, kEpsilon, stream);
  for (std::size_t index = 0; index < v.layers.size(); ++index) {
    const auto& layer = v.layers[index];
    LaunchVisionQkv(layer.qkv.get(), v.normed.get(), layer.query_norm.get(),
                    layer.key_norm.get(), v.rotary.get<float>(), v.query.get(),
                    v.key.get(), v.value.get(), n, image.columns, stream);
    LaunchVisionAttention(v.query.get(), v.key.get(), v.value.get(),
                          v.context.get(), n, stream);
    LaunchProjection(layer.output.get(), v.context.get(), n, temp, kHidden,
                     kHidden, stream);
    LaunchResidualNorm(temp, layer.post_attention_norm.get(), hidden,
                       layer.pre_feedforward_norm.get(), v.normed.get(), n,
                       kHidden, kEpsilon, stream);
    LaunchGatedProjection(layer.gate_up.get(), v.normed.get(), n, v.act.get(),
                          kFfn, kHidden, stream);
    LaunchProjection(layer.down.get(), v.act.get(), n, temp, kHidden, kFfn,
                     stream);
    const void* const next = index + 1 < v.layers.size()
                                 ? v.layers[index + 1].input_norm.get()
                                 : nullptr;
    LaunchResidualNorm(temp, layer.post_feedforward_norm.get(), hidden, next,
                       v.normed.get(), n, kHidden, kEpsilon, stream);
  }
  LaunchVisionPool(hidden, v.pooled.get(), image.rows, image.columns, stream);
  LaunchProjection(v.projection.get(), v.pooled.get(), image.soft_tokens(),
                   v.features.get<float>(), 512, kHidden, stream);
  InsertFeatures(v.features.get<float>(), rows, first, image.soft_tokens());
  HIP_CHECK(hipGetLastError());
}

void EncoderRuntime::Impl::Allocate(gufo::hip::BufferSink* counting) {
  const TextConfig& text = loaded.config.text;
  std::size_t query_width = 0;
  std::size_t key_width = 0;
  for (const LayerGeometry& layer : text.layers) {
    query_width = std::max<std::size_t>(
        query_width, std::size_t{text.num_attention_heads} * layer.head_dim);
    key_width = std::max<std::size_t>(
        key_width, std::size_t{layer.num_key_value_heads} * layer.head_dim);
  }
  const std::size_t n = kMaxSequenceTokens;
  const std::size_t hidden = text.hidden_size;
  const std::size_t per_layer = text.hidden_size_per_layer_input;
  const auto take = [counting](std::size_t bytes) {
    return DeviceBuffer(bytes, counting);
  };
  token_ids = take(n * sizeof(std::uint32_t));
  bounds = take(n * sizeof(RowBounds));
  pool = take(n * 2U * sizeof(std::uint32_t));
  state = take(n * hidden * sizeof(float));
  embeddings_bf16 = take(n * hidden * 2U);
  for (auto& set : operands) {
    set.query = take(n * query_width * 2U);
    set.key = take(n * key_width * 2U);
    set.value = take(n * key_width * 2U);
  }
  projected_f32 = take(n * text.embedding_dim * sizeof(float));
  sums_f32 = take(n / 16U * text.embedding_dim * sizeof(float));
  normed_bf16 = take(kChunkRows * hidden * 2U);
  context_bf16 = take(kChunkRows * query_width * 2U);
  temp_f32 = take(kChunkRows * hidden * sizeof(float));
  act_bf16 = take(kChunkRows * text.intermediate_size * 2U);
  ple_f32 = take(kChunkRows * per_layer * sizeof(float));
  // Target of the device probe that runs after a failed batch.
  probe = take(sizeof(std::uint32_t));
}

void EncoderRuntime::Impl::Warmup() {
  std::vector<std::vector<float>> unused;
  const EncoderSequence filler{std::vector<std::uint32_t>(16, 1000), {}};
  RunBatch({&filler}, &unused);
}

void EncoderRuntime::Impl::RunBatch(
    const std::vector<const EncoderSequence*>& sequences,
    std::vector<std::vector<float>>* embeddings) {
  for (std::size_t next = 0; next < sequences.size();)
    next = RunRows(sequences, next, embeddings);
}

std::size_t EncoderRuntime::Impl::RunRows(
    const std::vector<const EncoderSequence*>& sequences, std::size_t begin,
    std::vector<std::vector<float>>* embeddings) {
  const TextConfig& text = loaded.config.text;
  const std::uint32_t hidden = text.hidden_size;
  const std::uint32_t per_layer = text.hidden_size_per_layer_input;
  const std::uint32_t ffn = text.intermediate_size;
  const float epsilon = text.rms_norm_eps;

  // Place the sequences and describe each row's sequence.
  host_ids.clear();
  host_bounds.clear();
  host_pool.clear();
  const auto fill = [&](std::size_t row) {
    host_ids.resize(row, 0);
    host_bounds.resize(row, RowBounds{});
  };
  std::size_t end = begin;
  for (; end < sequences.size(); ++end) {
    const std::vector<std::uint32_t>& tokens = sequences[end]->tokens;
    const std::size_t first = AlignRows(host_ids.size());
    if (first + tokens.size() > kMaxSequenceTokens)
      break;
    fill(first);
    host_ids.insert(host_ids.end(), tokens.begin(), tokens.end());
    for (std::uint32_t t = 0; t < tokens.size(); ++t)
      host_bounds.push_back({static_cast<std::uint32_t>(first),
                             static_cast<std::uint32_t>(first + tokens.size()),
                             t});
    host_pool.push_back(static_cast<std::uint32_t>(first));
    host_pool.push_back(static_cast<std::uint32_t>(host_ids.size()));
  }
  fill(AlignRows(host_ids.size()));
  const std::size_t rows = host_ids.size(), count = end - begin;
  token_ids.UploadAsync(0, host_ids.data(), rows * sizeof(std::uint32_t),
                        stream);
  bounds.UploadAsync(0, host_bounds.data(), rows * sizeof(RowBounds), stream);
  pool.UploadAsync(0, host_pool.data(),
                   host_pool.size() * sizeof(std::uint32_t), stream);

  const auto for_chunks = [&](const auto& run) {
    for (std::size_t first = 0; first < rows; first += kChunkRows) {
      run(Chunk{static_cast<std::uint32_t>(rows),
                static_cast<std::uint32_t>(first),
                static_cast<std::uint32_t>(std::min(rows - first, kChunkRows))},
          state.get<float>() + first * hidden,
          embeddings_bf16.get<std::uint16_t>() + first * hidden);
    }
  };
  for_chunks([&](Chunk chunk, float* residual, std::uint16_t* packed) {
    LaunchEmbeddingLookup(
        embed_table.get(), token_ids.get<std::uint32_t>() + chunk.first,
        residual, packed, chunk.count, hidden, kEmbedScale, stream);
  });

  for (std::size_t s = begin; s < end; ++s) {
    const std::size_t first = host_pool[(s - begin) * 2];
    for (const auto& clip : sequences[s]->audio) {
      if (!audio)
        audio = std::make_unique<AudioRuntime>(model_dir, stream);
      const auto* features =
          audio->Run(clip.features, sequences[s]->is_cancelled);
      InsertFeatures(features, rows, first + clip.offset,
                     clip.features.soft_tokens());
    }
    for (const auto& image : sequences[s]->images) {
      if (sequences[s]->is_cancelled && sequences[s]->is_cancelled())
        throw std::runtime_error(kCancelledMessage);
      RunVision(image.patches, rows, first + image.offset);
      // Bound outstanding video work to one frame, so a disconnected long
      // clip releases the device before encoding the remaining frames.
      if (image.token_id == kVideoTokenId)
        HIP_CHECK(hipStreamSynchronize(stream));
    }
  }

  const float ple_scale = 1.0F / std::sqrt(static_cast<float>(hidden));
  float* const temp = temp_f32.get<float>();
  void* const normed = normed_bf16.get();
  void* const act = act_bf16.get();
  const auto layout_of = [&](const LayerGeometry& geometry) {
    return QkvLayout{text.num_attention_heads, geometry.num_key_value_heads,
                     geometry.head_dim};
  };
  // From the normalized activations to the operands of a layer's attention.
  const auto project = [&](std::size_t index, Chunk chunk) {
    const LayerWeights& layer = layers[index];
    const LayerGeometry& geometry = text.layers[index];
    const auto& to = operands[index % 2];
    const DeviceBuffer& rotary =
        rope.at(std::make_pair(geometry.head_dim, geometry.rope_theta));
    if (!LaunchQkv(layer.qkv.get(), normed, layer.query_norm.get(),
                   layer.key_norm.get(), rotary.get<float>(),
                   bounds.get<RowBounds>(), to.query.get(), to.key.get(),
                   to.value.get(), chunk, layout_of(geometry), hidden, epsilon,
                   stream)) {
      throw std::runtime_error("EmbeddingGemma 2 projection geometry");
    }
  };
  for_chunks([&](Chunk chunk, float* residual, const std::uint16_t*) {
    LaunchPackedNorm(residual, layers.front().input_norm.get(), normed,
                     chunk.count, hidden, epsilon, stream);
    project(0, chunk);
  });
  for (std::size_t index = 0; index < layers.size(); ++index) {
    const LayerWeights& layer = layers[index];
    const LayerGeometry& geometry = text.layers[index];
    const QkvLayout layout = layout_of(geometry);
    const auto& from = operands[index % 2];
    const bool full = geometry.type == LayerType::kFullAttention;
    const bool last = index + 1 == layers.size();
    for_chunks([&](Chunk chunk, float* residual, const std::uint16_t* packed) {
      const std::size_t count = chunk.count;
      if (!LaunchAttention(from.query.get(), from.key.get(), from.value.get(),
                           context_bf16.get(), bounds.get<RowBounds>(), chunk,
                           layout, full ? 0U : text.sliding_window, stream)) {
        throw std::runtime_error("EmbeddingGemma 2 attention geometry");
      }
      LaunchProjection(layer.output.get(), context_bf16.get(), count, temp,
                       hidden, layout.num_heads * layout.head_dim, stream);
      LaunchResidualNorm(temp, layer.post_attention_norm.get(), residual,
                         layer.pre_feedforward_norm.get(), normed, count,
                         hidden, epsilon, stream);
      LaunchGatedProjection(layer.gate_up.get(), normed, count, act, ffn,
                            hidden, stream);
      LaunchProjection(layer.down.get(), act, count, temp, hidden, ffn, stream);
      LaunchResidualNorm(temp, layer.post_feedforward_norm.get(), residual,
                         nullptr, normed, count, hidden, epsilon, stream);

      // The per-layer input block projects the embeddings for this layer, then
      // runs a gated bottleneck that mixes them into the residual stream.
      LaunchProjection(layer.ple_input.get(), packed, count,
                       ple_f32.get<float>(), per_layer, hidden, stream);
      LaunchScaledNorm(ple_f32.get<float>(), ple_norm.get(), count, per_layer,
                       ple_scale, epsilon, stream);
      LaunchGate(layer.ple_gate.get(), normed, ple_f32.get<float>(), count, act,
                 per_layer, hidden, stream);
      LaunchProjection(layer.ple_projection.get(), act, count, temp, hidden,
                       per_layer, stream);
      LaunchResidualNorm(
          temp, layer.ple_post_norm.get(), residual,
          last ? final_norm.get() : layers[index + 1].input_norm.get(), normed,
          count, hidden, epsilon, stream, layer.layer_scalar);
      if (last) {
        LaunchProjection(embedding_projection.get(), normed, count,
                         projected_f32.get<float>() +
                             std::size_t{chunk.first} * text.embedding_dim,
                         text.embedding_dim, hidden, stream);
      } else {
        project(index + 1, chunk);
      }
    });
    HIP_CHECK(hipGetLastError());
  }
  LaunchSumRows(projected_f32.get<float>(), pool.get<std::uint32_t>(),
                sums_f32.get<float>(), count, text.embedding_dim, stream);
  HIP_CHECK(hipGetLastError());

  std::vector<float> host(count * text.embedding_dim);
  HIP_CHECK(hipMemcpyAsync(host.data(), sums_f32.get(),
                           host.size() * sizeof(float), hipMemcpyDeviceToHost,
                           stream));
  HIP_CHECK(hipStreamSynchronize(stream));
  // The mean of the rows, scaled to length one, is their sum scaled to it.
  for (std::size_t s = 0; s < count; ++s) {
    const std::span<const float> sums(host.data() + s * text.embedding_dim,
                                      text.embedding_dim);
    double squares = 0.0;
    for (const float x : sums)
      squares += static_cast<double>(x) * x;
    const double scale = squares > 0.0 ? 1.0 / std::sqrt(squares) : 0.0;
    std::vector<float>& embedding =
        embeddings->emplace_back(text.embedding_dim);
    for (std::size_t i = 0; i < sums.size(); ++i)
      embedding[i] = static_cast<float>(sums[i] * scale);
  }
  return end;
}

bool EncoderRuntime::Impl::OnDevice(const std::function<void()>& work,
                                    std::string* error) {
  if (lost.load(std::memory_order_acquire)) {
    *error = kDeviceLostMessage;
    return false;
  }
  try {
    work();
    return true;
  } catch (const std::exception& failure) {
    // Kernels from the failed work may still be queued. They read the index
    // buffers the next batch overwrites, so drain the stream before the next
    // batch starts.
    gufo::hip::LogCleanupError(hipStreamSynchronize(stream));
    if (!DeviceUsable()) {
      lost.store(true, std::memory_order_release);
      *error = std::string(kDeviceLostMessage) + ": " + failure.what();
      return false;
    }
    *error = std::string("embedding_gemma2: ") + failure.what();
    return false;
  }
}

bool EncoderRuntime::Impl::DeviceUsable() {
  (void)hipGetLastError();
  return hipMemsetAsync(probe.get(), 0, probe.bytes(), stream) == hipSuccess &&
         hipStreamSynchronize(stream) == hipSuccess;
}

EncoderRuntime::EncoderRuntime(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

EncoderRuntime::~EncoderRuntime() = default;

std::unique_ptr<EncoderRuntime> EncoderRuntime::Create(
    const std::string& model_dir, std::string* error) {
  const auto fail =
      [&](const std::string& message) -> std::unique_ptr<EncoderRuntime> {
    if (error != nullptr) {
      *error = message;
    }
    return nullptr;
  };
  auto impl = std::make_unique<Impl>();
  try {
    impl->model_dir = model_dir;
    impl->loaded = LoadModelDirectory(model_dir);
    if (!impl->loaded.ok) {
      return fail(impl->loaded.error);
    }
    impl->AnnounceNeed();
    HIP_CHECK(hipStreamCreateWithFlags(&impl->stream, hipStreamNonBlocking));
    impl->Upload();
    impl->Allocate();
    // The device now holds every weight. Unmapping the checkpoint releases
    // its page-cache residency, about 650 MB of host memory.
    impl->loaded.store.reset();
    impl->loaded.mappings.clear();
    impl->Warmup();
    return std::unique_ptr<EncoderRuntime>(new EncoderRuntime(std::move(impl)));
  } catch (const std::exception& failure) {
    // Warm-up copies may still be queued. They read the host staging vectors
    // that `impl` is about to destroy.
    if (impl != nullptr && impl->stream != nullptr) {
      gufo::hip::LogCleanupError(hipStreamSynchronize(impl->stream));
    }
    return fail(std::string("embedding_gemma2: ") + failure.what());
  }
}

const ModelConfig& EncoderRuntime::config() const {
  return impl_->loaded.config;
}

bool EncoderRuntime::device_lost() const noexcept {
  return impl_->lost.load(std::memory_order_acquire);
}

bool EncoderRuntime::Embed(
    const std::vector<std::vector<std::uint32_t>>& sequences,
    std::vector<std::vector<float>>* embeddings, std::string* error,
    const std::function<bool()>& is_cancelled) {
  std::vector<EncoderSequence> inputs;
  inputs.reserve(sequences.size());
  for (const auto& tokens : sequences)
    inputs.push_back({tokens, {}});
  return EmbedMultimodal(inputs, embeddings, error, is_cancelled);
}

bool EncoderRuntime::EmbedMultimodal(
    const std::vector<EncoderSequence>& sequences,
    std::vector<std::vector<float>>* embeddings, std::string* error,
    const std::function<bool()>& is_cancelled, double* queue_ms) {
  const auto fail = [&](const std::string& message) {
    if (error != nullptr) {
      *error = message;
    }
    return false;
  };
  const TextConfig& text = impl_->loaded.config.text;
  for (const auto& sequence : sequences) {
    if (sequence.tokens.empty()) {
      return fail("embedding_gemma2: empty token sequence");
    }
    if (sequence.tokens.size() > kMaxSequenceTokens) {
      return fail("embedding_gemma2: sequence exceeds " +
                  std::to_string(kMaxSequenceTokens) + " tokens");
    }
    std::size_t previous_end = 0;
    for (const auto& image : sequence.images) {
      const auto& patches = image.patches;
      const std::size_t n = patches.soft_tokens();
      if (patches.rows == 0 || patches.columns == 0 || patches.rows % 3 ||
          patches.columns % 3 || n > kMaxImageSoftTokens ||
          patches.pixels.size() != n * 9 * 768 || image.offset < previous_end ||
          image.offset > sequence.tokens.size() ||
          n > sequence.tokens.size() - image.offset) {
        return fail("embedding_gemma2: invalid image patches or token offset");
      }
      for (std::size_t j = 0; j < n; ++j) {
        if ((image.token_id != kImageTokenId &&
             image.token_id != kVideoTokenId) ||
            sequence.tokens[image.offset + j] != image.token_id) {
          return fail("embedding_gemma2: image placeholder mismatch");
        }
      }
      previous_end = image.offset + n;
    }
    previous_end = 0;
    for (const auto& clip : sequence.audio) {
      const auto& features = clip.features;
      const std::size_t n = features.soft_tokens();
      bool padding = false;
      for (const auto valid : features.mask) {
        if (valid > 1 || (padding && valid))
          return fail("embedding_gemma2: invalid audio feature mask");
        padding = padding || !valid;
      }
      if (features.mask.empty() || features.mask.size() > 2999 || n == 0 ||
          features.values.size() != features.mask.size() * 128 ||
          !std::ranges::all_of(features.values,
                               [](float x) { return std::isfinite(x); }) ||
          clip.offset < previous_end || clip.offset > sequence.tokens.size() ||
          n > sequence.tokens.size() - clip.offset)
        return fail("embedding_gemma2: invalid audio features or token offset");
      for (std::size_t j = 0; j < n; ++j)
        if (sequence.tokens[clip.offset + j] != kAudioTokenId)
          return fail("embedding_gemma2: audio placeholder mismatch");
      previous_end = clip.offset + n;
    }
    for (const std::uint32_t id : sequence.tokens) {
      if (id >= text.vocab_size) {
        return fail("embedding_gemma2: token id out of range");
      }
    }
  }
  std::string failure;
  const auto outcome = impl_->scheduler.Run(sequences, is_cancelled, embeddings,
                                            &failure, queue_ms);
  if (outcome == BatchScheduler::Outcome::kOk) {
    return true;
  }
  return fail(outcome == BatchScheduler::Outcome::kCancelled ? kCancelledMessage
                                                             : failure);
}

}  // namespace gufo::models::embedding_gemma2::hip
