#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>

#include "src/families/qwen/vision/encoder.hpp"
#include "src/families/qwen/vision/kernels.hip.hpp"
#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "src/platform/crypto/sha256.hpp"
#include "src/platform/os/prefault.hpp"
#include "src/runtime/hip/host_allocations.hpp"
#include "src/runtime/hip/managed_alloc.hpp"
#include "src/runtime/logging/logging.hpp"

namespace gufo::models::qwen::vision {
namespace {
using ops::kFfn;
using ops::kHeads;
using ops::kHidden;
using ops::kMergeHidden;
using ops::kPatchPixels;

void Check(hipError_t error) {
  if (error != hipSuccess)
    throw std::runtime_error(hipGetErrorString(error));
}

/// Tensors that the kernels read as they are: the norms and the positions.
bool IsPlain(const core::GgufTensorInfo& tensor) {
  return tensor.name.find("ln") != std::string::npos ||
         tensor.name == "v.position_embd.weight";
}

struct Allocation {
  void* data{nullptr};
  Allocation() = default;
  explicit Allocation(std::size_t bytes) { Check(hipMalloc(&data, bytes)); }
  static Allocation Weight(std::size_t bytes) {
    // Keep the copied weights in the device heap when its reserve permits.
    // Movable managed pages can evict text inference queues even when no
    // image request is using this sidecar.
    Allocation allocation;
    Check(gufo::hip::AllocateDevice(&allocation.data, bytes));
    return allocation;
  }
  ~Allocation() {
    if (data != nullptr)
      (void)hipFree(data);
  }
  Allocation(const Allocation&) = delete;
  Allocation& operator=(const Allocation&) = delete;
  Allocation(Allocation&& other) noexcept
      : data(std::exchange(other.data, nullptr)) {}
  Allocation& operator=(Allocation&& other) noexcept {
    if (this != &other) {
      if (data != nullptr)
        (void)hipFree(data);
      data = std::exchange(other.data, nullptr);
    }
    return *this;
  }
  template<class T>
  T* As() const {
    return static_cast<T*>(data);
  }
};

// Pageable async copies leave the source ranges registered in ROCr's SVM
// cache. Moving those file/heap pages can then evict unrelated text queues
// long after upload. Copy through one bounded, explicitly owned host buffer.
class PinnedUpload {
public:
  explicit PinnedUpload(hipStream_t stream, std::size_t bytes = kBytes)
      : capacity_(std::min(bytes, kBytes)), stream_(stream) {
    Check(allocations_.Allocate(&data_, capacity_));
  }
  PinnedUpload(const PinnedUpload&) = delete;
  PinnedUpload& operator=(const PinnedUpload&) = delete;

  void Copy(void* destination, const void* source, std::size_t bytes) {
    auto* out = static_cast<std::byte*>(destination);
    const auto* in = static_cast<const std::byte*>(source);
    for (std::size_t offset = 0; offset < bytes;) {
      const auto count = std::min(capacity_, bytes - offset);
      std::memcpy(data_, in + offset, count);
      Check(hipMemcpyAsync(out + offset, data_, count, hipMemcpyHostToDevice,
                           stream_));
      // The next CPU copy must not overwrite a buffer still read by the GPU.
      Check(hipStreamSynchronize(stream_));
      offset += count;
    }
  }

private:
  static constexpr std::size_t kBytes = 16ULL << 20;
  gufo::hip::HostAllocations allocations_;
  void* data_{nullptr};
  std::size_t capacity_;
  hipStream_t stream_;
};

// Submits the queued kernels in batches of about a tenth of a second. Windows
// resets a GPU that works for two seconds on one submission, and HIP there
// submits only when it has queued 256 commands or something asks for the state
// of the queue. One batch runs while the next one is queued, so that the GPU
// never waits for the host.
class BoundedSubmission {
public:
  /// Multiplications of a batch: 0.1 s on gfx1151.
  static constexpr double kWork = 2.5e12;

  BoundedSubmission(hipStream_t stream, std::function<void()> check_cancelled)
      : stream_(stream), check_cancelled_(std::move(check_cancelled)) {
    for (auto& event : events_)
      Check(hipEventCreateWithFlags(&event, hipEventDisableTiming));
  }
  ~BoundedSubmission() {
    for (auto* event : events_)
      if (event != nullptr)
        (void)hipEventDestroy(event);
  }
  BoundedSubmission(const BoundedSubmission&) = delete;
  BoundedSubmission& operator=(const BoundedSubmission&) = delete;

  /// Comes before the launch of a kernel with this many multiplications.
  void Add(double work) {
    if (pending_ > 0 && pending_ + work > kWork)
      Submit();
    pending_ += work;
  }

private:
  void Submit() {
    Check(hipGetLastError());
    auto* const event = events_[batches_ % 2];
    Check(hipEventRecord(event, stream_));
    if (const auto status = hipEventQuery(event); status != hipErrorNotReady)
      Check(status);
    (void)hipGetLastError();
    if (++batches_ > 1)
      Check(hipEventSynchronize(events_[batches_ % 2]));
    pending_ = 0;
    check_cancelled_();
  }

  hipStream_t stream_;
  std::function<void()> check_cancelled_;
  std::array<hipEvent_t, 2> events_{};
  std::size_t batches_{0};
  double pending_{0};
};

// The names of a projection's tensors and its shape.
struct Projection {
  const char* name;
  std::uint32_t inner, channels;
  ops::Weights kind{ops::Weights::kPlain};
};
constexpr unsigned kLayers = 27;
constexpr std::array kBlockProjections{
    Projection{"attn_qkv", kHidden, 3 * kHidden, ops::Weights::kQkv},
    Projection{"attn_out", kHidden, kHidden},
    Projection{"ffn_up", kHidden, kFfn}, Projection{"ffn_down", kFfn, kHidden}};
}  // namespace

struct Encoder::Impl {
  std::unique_ptr<core::GgufReader> reader;
  std::uint32_t output_width;
  std::string identity;
  std::once_flag identity_once;
  std::atomic<std::size_t> resident_bytes{0};
  /// FP32 norms and biases and FP16 fragments of the projections, by tensor,
  /// all in one allocation: the device rounds every one up by megabytes.
  Allocation weight_memory;
  std::unordered_map<std::string, void*> weights;
  hipStream_t stream{nullptr};
  bool uploaded{false};

  Impl(const std::filesystem::path& path, std::uint32_t width)
      : output_width(width) {
    std::string error;
    reader = core::GgufReader::OpenFile(path, &error);
    if (!reader)
      throw std::invalid_argument(error);
    const auto expect = [&](std::string_view key, std::uint64_t value) {
      if (reader->GetMetadataUint64(key) != value) {
        throw std::invalid_argument("incompatible Qwen vision metadata: " +
                                    std::string(key));
      }
    };
    expect("clip.vision.projection_dim", width);
    expect("clip.vision.patch_size", 16);
    expect("clip.vision.embedding_length", kHidden);
    expect("clip.vision.feed_forward_length", kFfn);
    expect("clip.vision.block_count", 27);
    expect("clip.vision.attention.head_count", kHeads);
    expect("clip.vision.spatial_merge_size", 2);
    expect("clip.vision.image_size", 768);
    if ((width != 5120 && width != 2560 && width != 2048) ||
        reader->GetMetadataString("general.architecture") != "clip" ||
        reader->GetMetadataString("general.type") != "mmproj" ||
        reader->GetMetadataBool("clip.has_vision_encoder") != true ||
        reader->GetMetadataBool("clip.use_gelu") != true ||
        reader->GetMetadataFloat32(
            "clip.vision.attention.layer_norm_epsilon") != 1e-6F) {
      throw std::invalid_argument(
          "vision sidecar does not match the Qwen model");
    }
    for (const auto key : {"clip.vision.image_mean", "clip.vision.image_std"}) {
      const auto* value = reader->FindMetadata(key);
      const auto* array =
          value ? std::get_if<std::vector<double>>(&value->value) : nullptr;
      if (!array || *array != std::vector<double>{0.5, 0.5, 0.5}) {
        throw std::invalid_argument("unsupported Qwen image normalization");
      }
    }
    const auto* deepstack_value =
        reader->FindMetadata("clip.vision.is_deepstack_layers");
    const auto* deepstack =
        deepstack_value
            ? std::get_if<std::vector<std::uint64_t>>(&deepstack_value->value)
            : nullptr;
    if (!deepstack || deepstack->size() != 27 ||
        std::any_of(deepstack->begin(), deepstack->end(),
                    [](auto enabled) { return enabled != 0; })) {
      throw std::invalid_argument(
          "Qwen3.8 vision requires a final-layer-only merger");
    }
    if (reader->GetMetadataString("clip.projector_type") != "qwen3vl_merger") {
      throw std::invalid_argument("unsupported Qwen vision projector");
    }
    const auto require = [&](const std::string& name,
                             std::initializer_list<std::uint64_t> shape,
                             core::GgmlType type) {
      const auto* tensor = reader->FindTensor(name);
      if (tensor == nullptr ||
          tensor->dimensions != std::vector<std::uint64_t>(shape) ||
          tensor->type != type) {
        throw std::invalid_argument("invalid BF16 Qwen vision tensor: " + name);
      }
      const auto bytes =
          tensor->ElementCount() * (type == core::GgmlType::kF32 ? 4 : 2);
      const auto address = reinterpret_cast<std::uintptr_t>(tensor->data);
      const bool mapped = std::any_of(
          reader->GetMappedRegions().begin(), reader->GetMappedRegions().end(),
          [&](const auto& region) {
            const auto begin = reinterpret_cast<std::uintptr_t>(region.data);
            return address >= begin && address - begin <= region.size &&
                   bytes <= region.size - (address - begin);
          });
      if (!mapped)
        throw std::invalid_argument("truncated Qwen vision tensor: " + name);
    };
    for (unsigned layer = 0; layer < kLayers; ++layer) {
      const auto prefix = "v.blk." + std::to_string(layer) + ".";
      for (const auto* norm : {"ln1", "ln2"}) {
        require(prefix + norm + ".weight", {kHidden}, core::GgmlType::kF32);
        require(prefix + norm + ".bias", {kHidden}, core::GgmlType::kF32);
      }
      for (const auto& [name, in, out] :
           std::array{std::tuple{"attn_qkv", kHidden, 3 * kHidden},
                      std::tuple{"attn_out", kHidden, kHidden},
                      std::tuple{"ffn_up", kHidden, kFfn},
                      std::tuple{"ffn_down", kFfn, kHidden}}) {
        require(prefix + name + ".weight", {in, out}, core::GgmlType::kBF16);
        require(prefix + name + ".bias", {out}, core::GgmlType::kF32);
      }
    }
    require("v.patch_embd.weight", {16, 16, 3, kHidden}, core::GgmlType::kF32);
    require("v.patch_embd.weight.1", {16, 16, 3, kHidden},
            core::GgmlType::kF32);
    require("v.patch_embd.bias", {kHidden}, core::GgmlType::kF32);
    require("v.position_embd.weight", {kHidden, 2304}, core::GgmlType::kF32);
    require("v.post_ln.weight", {kHidden}, core::GgmlType::kF32);
    require("v.post_ln.bias", {kHidden}, core::GgmlType::kF32);
    require("mm.0.weight", {kMergeHidden, kMergeHidden}, core::GgmlType::kBF16);
    require("mm.0.bias", {kMergeHidden}, core::GgmlType::kF32);
    require("mm.2.weight", {kMergeHidden, width}, core::GgmlType::kBF16);
    require("mm.2.bias", {width}, core::GgmlType::kF32);
    if (reader->GetTensorCount() != 334) {
      throw std::invalid_argument(
          "unexpected tensors in Qwen vision projector");
    }
  }

  ~Impl() {
    if (stream != nullptr) {
      (void)hipStreamSynchronize(stream);
      (void)hipStreamDestroy(stream);
    }
  }

  /// Every projection of the sidecar but the patch embedding.
  template<class F>
  void ForEachProjection(const F& f) const {
    for (unsigned layer = 0; layer < kLayers; ++layer)
      for (const auto& projection : kBlockProjections)
        f("v.blk." + std::to_string(layer) + "." + projection.name, projection);
    f("mm.0", Projection{"", kMergeHidden, kMergeHidden});
    f("mm.2", Projection{"", kMergeHidden, output_width});
  }
  /// The bytes that Upload() keeps of every tensor, multiples of 256.
  [[nodiscard]] std::vector<std::pair<std::string, std::size_t>> Buffers()
      const {
    std::vector<std::pair<std::string, std::size_t>> buffers;
    const auto projection = [&](const std::string& name, std::uint32_t inner,
                                std::uint32_t channels) {
      const std::size_t padded = ops::PaddedChannels(channels);
      buffers.emplace_back(name + ".weight", padded * inner * 2);
      buffers.emplace_back(name + ".bias", padded * sizeof(float));
    };
    ForEachProjection([&](const std::string& name, const Projection& p) {
      projection(name, p.inner, p.channels);
    });
    projection("v.patch_embd", kPatchPixels, kHidden);
    for (const auto& tensor : reader->GetTensors())
      if (IsPlain(tensor))
        buffers.emplace_back(std::string(tensor.name),
                             tensor.ElementCount() * 4);
    return buffers;
  }

  [[nodiscard]] std::size_t ResidentBytes() const {
    std::size_t bytes = 0;
    for (const auto& [name, size] : Buffers())
      bytes += size;
    return bytes;
  }
  [[nodiscard]] std::uint16_t* Weight(const std::string& projection) const {
    return static_cast<std::uint16_t*>(weights.at(projection + ".weight"));
  }
  [[nodiscard]] float* Floats(const std::string& name) const {
    return static_cast<float*>(weights.at(name));
  }

  void Upload() {
    if (uploaded)
      return;
    if (stream == nullptr)
      Check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    Check(hipStreamSynchronize(stream));
    const auto resident = ResidentBytes();
    weight_memory = {};
    weight_memory = Allocation::Weight(resident);
    auto* memory = weight_memory.As<std::byte>();
    for (const auto& [name, bytes] : Buffers()) {
      weights[name] = memory;
      memory += bytes;
    }
    PinnedUpload upload(stream);
    Allocation staging(std::size_t{kMergeHidden} *
                       std::max(kMergeHidden, output_width) * 2);
    const auto tensor = [&](const std::string& name) {
      return reader->FindTensor(name);
    };
    ForEachProjection([&](const std::string& name, const Projection& p) {
      const std::size_t elements = std::size_t{p.channels} * p.inner;
      upload.Copy(staging.data, tensor(name + ".weight")->data, elements * 2);
      ops::LaunchPackWeights(staging.As<std::uint16_t>(), Weight(name),
                             p.channels, p.inner, p.kind, stream);
      upload.Copy(staging.data, tensor(name + ".bias")->data,
                  std::size_t{p.channels} * sizeof(float));
      ops::LaunchPackBias(staging.As<float>(), Floats(name + ".bias"),
                          p.channels, p.kind, stream);
    });
    {
      // An image repeats its only frame, so that both temporal halves of the
      // patch embedding see the same pixels: add them up. The kernel multiplies
      // a pixel minus 128, not 2 / 255 of a pixel minus 1.
      const auto source = [&](const char* name) {
        return static_cast<const float*>(tensor(name)->data);
      };
      const float* halves[2] = {source("v.patch_embd.weight"),
                                source("v.patch_embd.weight.1")};
      const float* bias = source("v.patch_embd.bias");
      std::vector<float> weight(std::size_t{kHidden} * kPatchPixels);
      std::vector<float> shifted(kHidden);
      for (unsigned h = 0; h < kHidden; ++h) {
        double sum = 0;
        for (unsigned i = 0; i < kPatchPixels; ++i) {
          // Interleaved channels of a pixel, against planes of 16 x 16 pixels.
          const unsigned from = (h * 3 + i % 3) * 256 + i / 3;
          const double w = double{halves[0][from]} + halves[1][from];
          weight[std::size_t{h} * kPatchPixels + i] =
              static_cast<float>(w * 2 / 255);
          sum += w;
        }
        shifted[h] = static_cast<float>(bias[h] + sum / 255);
      }
      upload.Copy(staging.data, weight.data(), weight.size() * sizeof(float));
      ops::LaunchPackWeights(staging.As<float>(), Weight("v.patch_embd"),
                             kHidden, kPatchPixels, stream);
      upload.Copy(Floats("v.patch_embd.bias"), shifted.data(),
                  shifted.size() * sizeof(float));
    }
    for (const auto& info : reader->GetTensors())
      if (IsPlain(info))
        upload.Copy(Floats(std::string(info.name)), info.data,
                    info.ElementCount() * sizeof(float));
    Check(hipGetLastError());
    Check(hipStreamSynchronize(stream));
    for (const auto& region : reader->GetMappedRegions()) {
      platform::ReleaseMappedPages(region.data, region.size);
    }
    resident_bytes.store(resident);
    uploaded = true;
  }
};

Encoder::Encoder(const std::filesystem::path& path, std::uint32_t width)
    : impl_(std::make_unique<Impl>(path, width)) {}
Encoder::~Encoder() = default;
std::shared_ptr<Encoder> Encoder::Open(const std::filesystem::path& target,
                                       const std::filesystem::path& sidecar,
                                       std::uint32_t width) {
  if (!sidecar.empty())
    return std::make_shared<Encoder>(sidecar, width);
  auto directory = target.parent_path();
  for (unsigned level = 0; level < 2; ++level) {
    const auto path = directory / "mmproj-BF16.gguf";
    if (std::filesystem::is_regular_file(path))
      return std::make_shared<Encoder>(path, width);
    directory = directory.parent_path();
  }
  return {};
}
const std::string& Encoder::identity() const {
  std::call_once(impl_->identity_once, [&] {
    // Hash the complete projector once. The hasher uses the CPU's SHA
    // instructions, avoiding seconds of scalar hashing on the first image.
    crypto::Sha256Hasher hash;
    for (const auto& region : impl_->reader->GetMappedRegions()) {
      hash.Update(std::span(static_cast<const std::uint8_t*>(region.data),
                            region.size));
    }
    if (impl_->resident_bytes.load() != 0) {
      for (const auto& region : impl_->reader->GetMappedRegions()) {
        platform::ReleaseMappedPages(region.data, region.size);
      }
    }
    impl_->identity = hash.FinishHex();
  });
  return impl_->identity;
}
std::size_t Encoder::ResidentBytes() const noexcept {
  return impl_->resident_bytes.load();
}
std::uint64_t Encoder::WeightBytes() const noexcept {
  // As Upload() allocates them, also before it ran.
  return gufo::hip::DeviceHeapBytes(impl_->ResidentBytes());
}
void Encoder::Upload() {
  impl_->Upload();
}
Encoder::Embedding::~Embedding() {
  if (data_ != nullptr)
    (void)hipFree(data_);
}

std::shared_ptr<const Encoder::Embedding> Encoder::Encode(
    const core::Image& image, const Observer& observer,
    const CancellationCheck& is_cancelled) {
  const auto* const images = &image;
  return EncodeBatch({&images, 1}, observer, is_cancelled).front();
}

std::vector<std::shared_ptr<const Encoder::Embedding>> Encoder::Encode(
    std::span<const core::Image* const> images,
    const CancellationCheck& is_cancelled) {
  std::vector<std::shared_ptr<const Embedding>> embeddings;
  while (embeddings.size() < images.size()) {
    const auto rest = images.subspan(embeddings.size());
    std::size_t size = 0, patches = 0;
    do {
      patches +=
          ops::PaddedRows(rest[size]->width / 16 * (rest[size]->height / 16));
    } while (++size < rest.size() &&
             patches + std::size_t{rest[size]->width / 16} *
                           (rest[size]->height / 16) <=
                 kBatchPatches);
    for (auto& embedding : EncodeBatch(rest.first(size), {}, is_cancelled))
      embeddings.push_back(std::move(embedding));
  }
  return embeddings;
}

std::vector<std::shared_ptr<const Encoder::Embedding>> Encoder::EncodeBatch(
    std::span<const core::Image* const> images, const Observer& observer,
    const CancellationCheck& is_cancelled) {
  const auto check_cancelled = [&] {
    if (is_cancelled && is_cancelled())
      throw std::runtime_error("vision encoding cancelled");
  };
  check_cancelled();
  // Images take whole tiles of rows. The rest of a tile repeats the last patch.
  struct Item {
    ops::Rows rows;
    std::uint32_t height, width;
    std::size_t pixels;
  };
  std::vector<Item> items;
  std::vector<ops::PatchPosition> positions;
  std::size_t pixel_bytes = 0;
  std::uint32_t longest = 0;
  for (const auto* image : images) {
    if (image->width == 0 || image->height == 0 || image->width % 32 != 0 ||
        image->height % 32 != 0 ||
        std::uint64_t{image->width} * image->height > 16777216 ||
        image->pixels.size() != std::size_t{image->width} * image->height * 3) {
      throw std::invalid_argument(
          "vision encoder requires a resized RGB32 grid");
    }
    const std::uint32_t height = image->height / 16, width = image->width / 16;
    items.push_back(
        {{static_cast<std::uint32_t>(positions.size()), height * width, 0},
         height,
         width,
         pixel_bytes});
    for (std::uint32_t y = 0; y < height; y += 2)
      for (std::uint32_t x = 0; x < width; x += 2)
        for (std::uint32_t i = 0; i < 4; ++i)
          positions.push_back({static_cast<std::uint16_t>(y + i / 2),
                               static_cast<std::uint16_t>(x + i % 2)});
    positions.resize(ops::PaddedRows(positions.size()), positions.back());
    pixel_bytes += image->pixels.size();
    longest = std::max({longest, height, width});
  }
  const auto total = static_cast<std::uint32_t>(positions.size());
  const std::uint32_t merged = total / 4,
                      merged_total = ops::PaddedRows(merged);
  for (auto& item : items)
    item.rows.total = total;
  impl_->Upload();
  const auto stream = impl_->stream;
  // The feed-forward layers take the rows in parts, whose activations stay in
  // the 32 MiB system-level cache.
  constexpr std::uint32_t kPartRows = 2048;
  const std::uint32_t parts = std::max(1U, (total + kPartRows / 2) / kPartRows);
  const std::uint32_t part = ops::PaddedRows((total + parts - 1) / parts);

  std::size_t scratch_bytes = 0;
  const auto reserve = [&](std::size_t bytes) {
    // Kernels may read past the last tile, but use none of it.
    return std::exchange(scratch_bytes,
                         (scratch_bytes + bytes + 8191) / 4096 * 4096);
  };
  const auto pixels_at = reserve(pixel_bytes);
  const auto positions_at =
      reserve(positions.size() * sizeof(ops::PatchPosition));
  const auto rotary_at = reserve(ops::RotaryFloats(longest) * sizeof(float));
  const auto hidden_at = reserve(std::size_t{total} * kHidden * sizeof(float));
  // Normalized rows, or the attention's output.
  const auto packed_at =
      reserve(std::size_t{std::max(total, merged_total * 4)} * kHidden * 2);
  // Queries, keys and values, or activations.
  const auto wide_at =
      reserve(std::max(3 * kHeads * ops::HeadBytes(total),
                       std::max(std::size_t{part} * ops::PaddedChannels(kFfn),
                                std::size_t{merged_total} * kMergeHidden) *
                           2));
  const Allocation scratch(scratch_bytes);
  auto* const memory = scratch.As<std::byte>();
  auto* const h = reinterpret_cast<float*>(memory + hidden_at);
  auto* const x = reinterpret_cast<std::uint16_t*>(memory + packed_at);
  auto* const y = reinterpret_cast<std::uint16_t*>(memory + wide_at);
  auto* const rotary = reinterpret_cast<float*>(memory + rotary_at);
  auto* const patches =
      reinterpret_cast<ops::PatchPosition*>(memory + positions_at);
  {
    // The input images can outlive encoding as part of a cached prompt.
    // Do not leave their pageable vectors in ROCr's implicit SVM copy cache.
    PinnedUpload upload(stream, std::max(pixel_bytes, positions_at));
    for (std::size_t i = 0; i < images.size(); ++i)
      upload.Copy(memory + pixels_at + items[i].pixels,
                  images[i]->pixels.data(), images[i]->pixels.size());
    upload.Copy(patches, positions.data(),
                positions.size() * sizeof(positions[0]));
  }

  const auto packed = [&](const std::string& name) {
    return impl_->Weight(name);
  };
  const auto floats = [&](const std::string& name) {
    return impl_->Floats(name);
  };
  const auto norm = [&](const std::string& name, bool merge = false) {
    return ops::Norm{floats(name + ".weight"), floats(name + ".bias"), merge};
  };
  const auto block = [](unsigned layer) {
    return "v.blk." + std::to_string(layer) + ".";
  };
  const auto observe = [&](const std::string& stage) {
    if (!observer)
      return;
    std::vector<float> tiles(std::size_t{total} * kHidden);
    std::vector<float> rows(std::size_t{items[0].rows.count} * kHidden);
    Check(hipMemcpyAsync(tiles.data(), h, tiles.size() * sizeof(float),
                         hipMemcpyDeviceToHost, stream));
    Check(hipStreamSynchronize(stream));
    for (std::size_t i = 0; i < rows.size(); ++i)
      rows[i] = tiles[ops::HiddenIndex(i / kHidden, i % kHidden)];
    observer(stage, rows);
  };
  BoundedSubmission submission(stream, check_cancelled);
  const auto project = [&](std::uint32_t rows, std::uint32_t channels,
                           std::uint32_t inner) {
    submission.Add(double{1} * rows * channels * inner);
  };

  ops::LaunchRotary(rotary, longest, stream);
  for (const auto& item : items) {
    project(item.rows.count, kHidden, kPatchPixels);
    ops::LaunchPatches(
        reinterpret_cast<const std::uint8_t*>(memory + pixels_at + item.pixels),
        packed("v.patch_embd"), floats("v.patch_embd.bias"),
        floats("v.position_embd.weight"), patches + item.rows.first,
        h + ops::HiddenIndex(item.rows.first, 0), item.height, item.width,
        stream);
  }
  observe("patch");
  ops::LaunchNorm(h, norm(block(0) + "ln1"), x, {0, total, total}, stream);
  for (unsigned layer = 0; layer < kLayers; ++layer) {
    check_cancelled();
    const auto prefix = block(layer);
    project(total, 3 * kHidden, kHidden);
    ops::LaunchQkv(packed(prefix + "attn_qkv"),
                   floats(prefix + "attn_qkv.bias"), x, patches, rotary,
                   longest, y, total, stream);
    for (const auto& item : items) {
      // Attention takes the square of the rows, so that a large image needs
      // several kernels for its queries.
      const double query = 2.0 * item.rows.count * kHeads * ops::kHeadColumns;
      const std::uint32_t queries =
          std::max(
              1U, static_cast<std::uint32_t>(BoundedSubmission::kWork / query) /
                      256U) *
          256U;
      for (std::uint32_t first = 0; first < item.rows.count; first += queries) {
        submission.Add(query * std::min(queries, item.rows.count - first));
        ops::LaunchAttention(y, x, item.rows, first, queries, stream);
      }
    }
    const bool last = layer + 1 == kLayers;
    for (std::uint32_t first = 0; first < total; first += part) {
      const std::uint32_t rows = std::min(part, total - first);
      const ops::Rows all{first, rows, total}, own{0, rows, rows};
      project(rows, 2 * kFfn + kHidden, kHidden);
      ops::LaunchResidual(packed(prefix + "attn_out"),
                          floats(prefix + "attn_out.bias"), x, all, h, first,
                          kHidden, stream);
      ops::LaunchNorm(h, norm(prefix + "ln2"), x, all, stream);
      ops::LaunchActivated(packed(prefix + "ffn_up"),
                           floats(prefix + "ffn_up.bias"), x, all, y, kFfn,
                           kHidden, ops::Gelu::kTanh, stream);
      ops::LaunchResidual(packed(prefix + "ffn_down"),
                          floats(prefix + "ffn_down.bias"), y, own, h, first,
                          kFfn, stream);
      if (!last)
        ops::LaunchNorm(h, norm(block(layer + 1) + "ln1"), x, all, stream);
    }
    // Merged rows are laid out differently: no part may still need `x`.
    if (last)
      ops::LaunchNorm(h, norm("v.post_ln", true), x, {0, total, total}, stream);
    observe("layer" + std::to_string(layer));
  }
  project(merged, kMergeHidden + impl_->output_width, kMergeHidden);
  ops::LaunchActivated(packed("mm.0"), floats("mm.0.bias"), x,
                       {0, merged, merged_total}, y, kMergeHidden, kMergeHidden,
                       ops::Gelu::kErf, stream);
  std::vector<std::shared_ptr<const Embedding>> embeddings;
  for (const auto& item : items) {
    auto embedding = std::shared_ptr<Embedding>(new Embedding);
    embedding->rows_ = item.rows.count / 4;
    embedding->width_ = impl_->output_width;
    Check(hipMalloc(&embedding->data_, std::size_t{embedding->rows_} *
                                           embedding->width_ * sizeof(float)));
    ops::LaunchProjection(packed("mm.2"), floats("mm.2.bias"), y,
                          {item.rows.first / 4, embedding->rows_, merged_total},
                          embedding->data_, embedding->width_, kMergeHidden,
                          stream);
    embeddings.push_back(std::move(embedding));
  }
  Check(hipGetLastError());
  Check(hipStreamSynchronize(stream));
  check_cancelled();
  if (observer) {
    const auto& embedding = *embeddings.front();
    std::vector<float> rows(std::size_t{embedding.rows()} * embedding.width());
    Check(hipMemcpy(rows.data(), embedding.data(), rows.size() * sizeof(float),
                    hipMemcpyDeviceToHost));
    observer("embedding", rows);
  }
  return embeddings;
}

void PrepareForServing(const std::shared_ptr<Encoder>& encoder) {
  if (!encoder)
    return;
  using Clock = std::chrono::steady_clock;
  const auto started = Clock::now();
  (void)encoder->identity();
  const auto hashed = Clock::now();
  try {
    encoder->Upload();
  } catch (const std::exception& e) {
    throw std::runtime_error(
        std::string("could not upload the Qwen vision sidecar: ") + e.what());
  }
  const auto uploaded = Clock::now();
  std::size_t heap_free = 0, heap_total = 0;
  (void)hipMemGetInfo(&heap_free, &heap_total);
  using Milliseconds = std::chrono::duration<double, std::milli>;
  server::Logger::Info(
      "loader", "event=vision_prepared resident_bytes=" +
                    std::to_string(encoder->ResidentBytes()) + " identity_ms=" +
                    std::to_string(Milliseconds(hashed - started).count()) +
                    " upload_ms=" +
                    std::to_string(Milliseconds(uploaded - hashed).count()) +
                    " device_heap_free_bytes=" + std::to_string(heap_free) +
                    " " + server::Logger::MemoryStatus());
}
}  // namespace gufo::models::qwen::vision
