#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

#include "gufo/ext/experimental/device_error.hpp"
#include "gufo/ext/experimental/heap_placement.hpp"
#include "gufo/ext/experimental/host_allocations.hpp"
#include "gufo/ext/experimental/managed_alloc.hpp"
#include "gufo/ext/experimental/weight_upload.hpp"
#include "gufo/ext/gguf_identity.hpp"
#include "gufo/ext/gguf_reader.hpp"
#include "src/models/nemochonk_nano/vision/nemochonk_vision_encoder.hpp"
#include "src/models/nemochonk_nano/vision/nemochonk_vision_kernels.hpp"

namespace gufo::models::nemochonk::vision {
namespace {
using ops::kFfn;
using ops::kHeads;
using ops::kHidden;
using ops::kMergeDim;
using ops::kPatchDim;
using ops::kPatchInner;

constexpr unsigned kLayers = 30;
constexpr unsigned kOut = kOutputWidth;
constexpr float kEps = 1e-5F;
/// The feed-forward layers take the rows in parts, whose activations stay in
/// the 32 MiB system-level cache.
constexpr std::uint32_t kPartRows = 2560;

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    (void)hipGetLastError();
    throw gufo::hip::DeviceError(
        std::string("nemochonk vision: ") + what + ": " + hipGetErrorString(e),
        gufo::hip::IsDeviceLoss(e));
  }
}

struct Buffer {
  void* data{nullptr};
  Buffer() = default;
  Buffer(std::size_t bytes, const char* what) {
    if (bytes != 0)
      Check(gufo::hip::AllocateDevice(&data, bytes), what);
  }
  ~Buffer() {
    if (data != nullptr)
      (void)hipFree(data);
  }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  Buffer(Buffer&& o) noexcept : data(std::exchange(o.data, nullptr)) {}
  Buffer& operator=(Buffer&& o) noexcept {
    std::swap(data, o.data);
    return *this;
  }
};

/// Hands out parts of one allocation: the device rounds every allocation up
/// by megabytes. Kernels may read past the last tile of a part, but use none
/// of it.
class Parts {
public:
  std::size_t Reserve(std::size_t bytes) {
    return std::exchange(bytes_, (bytes_ + bytes + 8191) / 4096 * 4096);
  }
  [[nodiscard]] std::size_t bytes() const { return bytes_; }

private:
  std::size_t bytes_{0};
};

/// Where Encode keeps what in its scratch, for images of `total` padded
/// patches.
struct Scratch {
  std::uint32_t total, merged, merged_total;
  std::uint32_t part;  // rows of a feed-forward part
  std::size_t positions, hidden, packed, wide, bytes;
  explicit Scratch(std::uint32_t padded_patches)
      : total(padded_patches),
        merged(total / 4),
        merged_total(ops::PaddedRows(merged)) {
    const std::uint32_t parts =
        std::max(1U, (total + kPartRows / 2) / kPartRows);
    part = ops::PaddedRows((total + parts - 1) / parts);
    Parts p;
    positions = p.Reserve(std::size_t{total} * sizeof(ops::PatchPosition));
    hidden = p.Reserve(std::size_t{total} * kHidden * sizeof(float));
    // Normalized rows, or the attention's output.
    packed =
        p.Reserve(std::size_t{std::max(total, merged_total * 4)} * kHidden * 2);
    // Queries, keys and values, or activations.
    wide = p.Reserve(std::max({3 * kHeads * ops::HeadBytes(total),
                               std::size_t{part} * kFfn * 2,
                               std::size_t{merged_total} * kHidden * 2}));
    bytes = p.bytes();
  }
};

// Submits the queued kernels in batches of about a tenth of a second. Windows
// resets a GPU that works for two seconds on one submission, and HIP there
// submits only when it has queued 256 commands or something asks for the state
// of the queue. One batch runs while the next one is queued, so that the GPU
// never waits for the host, unless it yields to other work.
class BoundedSubmission {
public:
  /// Multiplications of a batch: 0.1 s on gfx1151.
  static constexpr double kWork = 2.5e12;

  BoundedSubmission(hipStream_t stream, const VisionEncoder::Hooks& hooks)
      : stream_(stream), hooks_(hooks) {
    for (auto& event : events_)
      Check(hipEventCreateWithFlags(&event, hipEventDisableTiming), "event");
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
    Check(hipGetLastError(), "encode");
    auto* const event = events_[batches_ % 2];
    Check(hipEventRecord(event, stream_), "encode");
    if (const auto status = hipEventQuery(event); status != hipErrorNotReady)
      Check(status, "encode");
    (void)hipGetLastError();
    ++batches_;
    pending_ = 0;
    if (hooks_.yield)
      Check(hipEventSynchronize(event), "encode");
    else if (batches_ > 1)
      Check(hipEventSynchronize(events_[batches_ % 2]), "encode");
    if (hooks_.check)
      hooks_.check();
    if (hooks_.yield)
      hooks_.yield();
  }

  hipStream_t stream_;
  const VisionEncoder::Hooks& hooks_;
  std::array<hipEvent_t, 2> events_{};
  std::size_t batches_{0};
  double pending_{0};
};

std::string Block(unsigned layer) {
  return "v.blk." + std::to_string(layer) + ".";
}
}  // namespace

struct VisionEncoder::Impl {
  std::unique_ptr<core::GgufReader> reader;
  std::once_flag identity_once;
  std::string identity;
  std::mutex upload_mutex;
  bool uploaded{false};

  /// A projection: its tensors one after the other, and how it is packed.
  struct Projection {
    std::vector<std::string> tensors;
    std::uint32_t channels, inner;
    ops::Weights kind{ops::Weights::kPlain};
    std::uint32_t source_inner{inner};
  };
  struct Layer {
    std::uint16_t *qkv, *out, *gated, *down;
    float *ln1, *ln2;
  };
  /// FP16 fragments of the projections, FP32 norms and rotary factors.
  Buffer memory;
  std::array<Layer, kLayers> layers{};
  std::uint16_t *patch{}, *merger{}, *w_in{}, *w_out{};
  float *ln_pre{}, *pre_mm_norm{}, *rotary{};

  /// Lays the weights out from `base` on and returns their bytes. Calls
  /// `group` after a layer's worth of tensors; each `project` and `norm` gets
  /// where its tensors go.
  template<class Project, class Norm, class Group>
  std::size_t ForEach(const Project& project, const Norm& norm,
                      const Group& group) {
    using ops::Weights;
    Parts parts;
    auto* const base = static_cast<std::byte*>(memory.data);
    const auto place = [&](auto*& target, std::size_t bytes) {
      const auto at = parts.Reserve(bytes);
      if (base != nullptr)
        target = reinterpret_cast<std::remove_reference_t<decltype(target)>>(
            base + at);
    };
    const auto weights = [&](std::uint16_t*& target, const Projection& p) {
      place(target, std::size_t{p.channels} * p.inner * 2);
      project(target, p);
    };
    const auto floats = [&](float*& target, const std::string& name) {
      place(target, kHidden * sizeof(float));
      norm(target, name);
    };
    weights(patch, {{"v.patch_embd.weight"},
                    kHidden,
                    kPatchInner,
                    Weights::kPlain,
                    kPatchDim});
    floats(ln_pre, "v.pre_ln.weight");
    group();
    for (unsigned i = 0; i < kLayers; ++i) {
      const auto prefix = Block(i);
      auto& layer = layers[i];
      weights(layer.qkv, {{prefix + "attn_q.weight", prefix + "attn_k.weight",
                           prefix + "attn_v.weight"},
                          3 * kHidden,
                          kHidden,
                          Weights::kQkv});
      weights(layer.out, {{prefix + "attn_out.weight"}, kHidden, kHidden});
      weights(layer.gated,
              {{prefix + "ffn_gate.weight", prefix + "ffn_up.weight"},
               2 * kFfn,
               kHidden,
               Weights::kGated});
      weights(layer.down,
              {{prefix + "ffn_down.weight"}, kHidden, kFfn, Weights::kDown});
      floats(layer.ln1, prefix + "ln1.weight");
      floats(layer.ln2, prefix + "ln2.weight");
      group();
    }
    floats(pre_mm_norm, "mm.input_norm.weight");
    weights(merger,
            {{"mm.patch_merger.weight"}, kHidden, kMergeDim, Weights::kMerger});
    weights(w_in, {{"mm.1.weight"}, kOut, kHidden});
    weights(w_out, {{"mm.2.weight"}, kOut, kOut});
    place(rotary, ops::kRotaryFloats * sizeof(float));
    group();
    return parts.bytes();
  }
  [[nodiscard]] std::size_t WeightBytes() {
    const auto nothing = [](auto&&...) {};
    return ForEach(nothing, nothing, nothing);
  }

  void Upload() {
    const std::lock_guard lock(upload_mutex);
    if (uploaded)
      return;
    // The tensors of a layer go to one of two staging buffers on the device
    // and from there to their places, while the other buffer fills up.
    constexpr std::size_t kStaging =
        std::size_t{kHidden} * (4 * kHidden + 3 * kFfn) * 2;
    static_assert(kStaging >= std::size_t{kMergeDim} * kHidden * 4 +
                                  std::size_t{kOut} * (kHidden + kOut) * 2);
    std::string error;
    const auto fail = [&] {
      return std::runtime_error("nemochonk vision: upload: " + error);
    };
    memory = Buffer(WeightBytes(), "weights");
    const Buffer staging(2 * kStaging, "upload staging");
    const auto file =
        gufo::hip::WeightUpload::Create(reader->GetMappedRegions(), &error);
    if (!file)
      throw fail();
    hipStream_t stream{nullptr};
    Check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "stream");
    struct Destroy {
      hipStream_t stream;
      ~Destroy() {
        (void)hipStreamSynchronize(stream);
        (void)hipStreamDestroy(stream);
      }
    } destroy{stream};
    std::array<hipEvent_t, 2> packed{};
    struct DestroyEvents {
      std::array<hipEvent_t, 2>& events;
      ~DestroyEvents() {
        for (auto* event : events)
          if (event != nullptr)
            (void)hipEventDestroy(event);
      }
    } destroy_events{packed};
    for (auto& event : packed)
      Check(hipEventCreateWithFlags(&event, hipEventDisableTiming), "event");
    unsigned side = 0;
    std::size_t used = 0;
    std::vector<std::function<void()>> launches;
    const auto queue = [&](const std::string& name) {
      const auto* tensor = reader->FindTensor(name);
      const std::size_t bytes = tensor->ElementCount() *
                                (tensor->type == core::GgmlType::kF32 ? 4 : 2);
      auto* const at =
          static_cast<std::byte*>(staging.data) + side * kStaging + used;
      used += bytes;
      if (used > kStaging)
        throw std::logic_error("nemochonk vision: upload staging is too small");
      if (!file->CopyMapped(tensor->data, bytes, at, &error))
        throw fail();
      return at;
    };
    const auto project = [&](std::uint16_t* target, const Projection& p) {
      const std::byte* source = nullptr;
      for (const auto& name : p.tensors) {
        const auto* at = queue(name);
        source = source == nullptr ? at : source;
      }
      const bool wide =
          reader->FindTensor(p.tensors[0])->type == core::GgmlType::kF32;
      launches.emplace_back([=] {
        if (wide)
          ops::LaunchPackWeights(reinterpret_cast<const float*>(source), target,
                                 p.channels, p.inner, p.source_inner, p.kind,
                                 stream);
        else
          ops::LaunchPackWeights(reinterpret_cast<const std::uint16_t*>(source),
                                 target, p.channels, p.inner, p.kind, stream);
      });
    };
    const auto norm = [&](float* target, const std::string& name) {
      if (!file->CopyMapped(reader->FindTensor(name)->data,
                            kHidden * sizeof(float), target, &error))
        throw fail();
    };
    const auto pack = [&] {
      if (!file->Wait(file->Position(), &error))
        throw fail();
      for (const auto& launch : launches)
        launch();
      launches.clear();
      Check(hipGetLastError(), "pack");
      Check(hipEventRecord(packed[side], stream), "pack");
      side = 1 - side;
      used = 0;
      Check(hipEventSynchronize(packed[side]), "pack");
    };
    ForEach(project, norm, pack);
    // HIP keeps the pages of a pageable copy registered with the GPU after
    // the copy: migrating or reclaiming them would then evict every GPU queue
    // of the process.
    gufo::hip::HostAllocations host;
    float* factors = nullptr;
    Check(host.Allocate(&factors, ops::kRotaryFloats * sizeof(float)),
          "upload staging");
    ops::FillRotary(factors);
    Check(hipMemcpyAsync(rotary, factors, ops::kRotaryFloats * sizeof(float),
                         hipMemcpyHostToDevice, stream),
          "upload");
    Check(hipStreamSynchronize(stream), "upload");
    if (!file->Finish(&error))
      throw fail();
    uploaded = true;
  }
};

VisionEncoder::VisionEncoder(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
VisionEncoder::~VisionEncoder() = default;

std::unique_ptr<VisionEncoder> VisionEncoder::Open(const std::string& path,
                                                   std::string* error) {
  const auto fail = [&](const std::string& why) {
    if (error != nullptr)
      *error = why;
    return std::unique_ptr<VisionEncoder>();
  };
  auto impl = std::make_unique<Impl>();
  std::string why;
  impl->reader = core::GgufReader::OpenFile(path, &why);
  if (!impl->reader)
    return fail("cannot open " + path + ": " + why);
  const auto& r = *impl->reader;
  if (r.GetMetadataString("general.architecture") != "clip" ||
      r.GetMetadataString("clip.projector_type") != "pixtral" ||
      r.GetMetadataBool("clip.has_vision_encoder") != true)
    return fail(path + " is not a Pixtral (clip) vision projector");
  const auto expect = [&](std::string_view key, std::uint64_t value) {
    return r.GetMetadataUint64(key) == value;
  };
  if (!expect("clip.vision.projection_dim", kOut) ||
      !expect("clip.vision.embedding_length", kHidden) ||
      !expect("clip.vision.feed_forward_length", kFfn) ||
      !expect("clip.vision.block_count", kLayers) ||
      !expect("clip.vision.attention.head_count", kHeads) ||
      !expect("clip.vision.patch_size", kPatchSize) ||
      !expect("clip.vision.image_size", kMaxImageSize) ||
      !expect("clip.vision.spatial_merge_size", kSpatialMerge) ||
      r.GetMetadataBool("clip.use_silu") != true)
    return fail(path + " is not NemoChonk Nano's vision projector");
  const auto eps =
      r.GetMetadataFloat32("clip.vision.attention.layer_norm_epsilon");
  const auto theta = r.GetMetadataFloat32("clip.rope.freq_base");
  if (!eps || std::abs(*eps - kEps) > 1e-9F || theta != 10000.0F)
    return fail(path + ": unexpected epsilon or RoPE base");
  const auto require = [&](const std::string& name,
                           std::initializer_list<std::uint64_t> shape,
                           core::GgmlType type) {
    const auto* t = r.FindTensor(name);
    if (t == nullptr || t->type != type ||
        t->dimensions != std::vector<std::uint64_t>(shape) ||
        t->data == nullptr) {
      why = "invalid vision tensor " + name;
      return false;
    }
    return true;
  };
  constexpr auto kF32 = core::GgmlType::kF32;
  constexpr auto kBF16 = core::GgmlType::kBF16;
  bool ok = true;
  for (unsigned il = 0; il < kLayers && ok; ++il) {
    const std::string p = "v.blk." + std::to_string(il) + ".";
    ok = require(p + "attn_q.weight", {kHidden, kHidden}, kBF16) &&
         require(p + "attn_k.weight", {kHidden, kHidden}, kBF16) &&
         require(p + "attn_v.weight", {kHidden, kHidden}, kBF16) &&
         require(p + "attn_out.weight", {kHidden, kHidden}, kBF16) &&
         require(p + "ffn_gate.weight", {kHidden, kFfn}, kBF16) &&
         require(p + "ffn_up.weight", {kHidden, kFfn}, kBF16) &&
         require(p + "ffn_down.weight", {kFfn, kHidden}, kBF16) &&
         require(p + "ln1.weight", {kHidden}, kF32) &&
         require(p + "ln2.weight", {kHidden}, kF32);
  }
  ok = ok &&
       require("v.patch_embd.weight", {kPatchSize, kPatchSize, 3, kHidden},
               kF32) &&
       require("v.pre_ln.weight", {kHidden}, kF32) &&
       require("mm.input_norm.weight", {kHidden}, kF32) &&
       require("mm.patch_merger.weight", {kMergeDim, kHidden}, kF32) &&
       require("mm.1.weight", {kHidden, kOut}, kBF16) &&
       require("mm.2.weight", {kOut, kOut}, kBF16);
  if (!ok)
    return fail(path + ": " + why);
  // A projector with biases or other extra tensors is another model.
  for (const auto& t : r.GetTensors())
    if (t.name.find(".bias") != std::string::npos)
      return fail(path + ": unexpected tensor " + std::string(t.name));
  return std::unique_ptr<VisionEncoder>(new VisionEncoder(std::move(impl)));
}

void VisionEncoder::Upload() {
  impl_->Upload();
}

const std::string& VisionEncoder::identity() const {
  std::call_once(impl_->identity_once, [&] {
    impl_->identity = core::GgufIdentityHex(*impl_->reader);
  });
  return impl_->identity;
}

std::size_t VisionEncoder::HeapBytes() const {
  // One allocation, `memory`. The staging buffers go before Upload() returns.
  return gufo::hip::DeviceHeapBytes(impl_->WeightBytes());
}

std::size_t VisionEncoder::weight_bytes() const {
  return impl_->WeightBytes();
}

std::size_t VisionEncoder::ScratchBytes(const ImageGrid& grid) {
  return Scratch(ops::PaddedRows(static_cast<std::uint32_t>(grid.patches())))
             .bytes +
         PixelFloats(grid) * sizeof(float);
}

void VisionEncoder::Encode(std::span<const Input> images, hipStream_t stream,
                           const Hooks& hooks) {
  // Images take whole tiles of rows. The rest of a tile repeats the last
  // patch.
  std::vector<ops::Rows> rows;
  std::vector<ops::PatchPosition> positions;
  std::size_t pixel_floats = 0;
  for (const auto& [grid, out, fill] : images) {
    if (grid.cols <= 0 || grid.rows <= 0 || grid.cols > kMaxGridSide ||
        grid.rows > kMaxGridSide)
      throw std::invalid_argument("nemochonk vision: invalid image grid");
    rows.push_back({static_cast<std::uint32_t>(positions.size()),
                    static_cast<std::uint32_t>(grid.patches()), 0});
    for (int y = 0; y < grid.rows; ++y)
      for (int x = 0; x < grid.cols; ++x)
        for (int i = 0; i < 4; ++i)
          positions.push_back({static_cast<std::uint16_t>(2 * y + i / 2),
                               static_cast<std::uint16_t>(2 * x + i % 2)});
    positions.resize(
        ops::PaddedRows(static_cast<std::uint32_t>(positions.size())),
        positions.back());
    pixel_floats += PixelFloats(grid);
  }
  if (images.empty())
    return;
  impl_->Upload();
  const Impl& im = *impl_;
  const Scratch at(static_cast<std::uint32_t>(positions.size()));
  const Buffer scratch(at.bytes, "scratch");
  // The kernels read the pixels where the host writes them.
  gufo::hip::HostAllocations host;
  float* pixels = nullptr;
  Check(host.Allocate(&pixels, pixel_floats * sizeof(float) +
                                   positions.size() * sizeof(positions[0])),
        "pixels");
  float* device_pixels = nullptr;
  Check(hipHostGetDevicePointer(reinterpret_cast<void**>(&device_pixels),
                                pixels, 0),
        "pixels");
  std::memcpy(pixels + pixel_floats, positions.data(),
              positions.size() * sizeof(positions[0]));
  auto* const memory = static_cast<std::byte*>(scratch.data);
  auto* const h = reinterpret_cast<float*>(memory + at.hidden);
  auto* const x = reinterpret_cast<std::uint16_t*>(memory + at.packed);
  auto* const y = reinterpret_cast<std::uint16_t*>(memory + at.wide);
  auto* const patches =
      reinterpret_cast<ops::PatchPosition*>(memory + at.positions);
  // Nothing may still use the memory above when an error unwinds.
  struct Synchronize {
    hipStream_t stream;
    ~Synchronize() { (void)hipStreamSynchronize(stream); }
  } synchronize{stream};

  BoundedSubmission submission(stream, hooks);
  const auto project = [&](std::uint32_t count, std::uint32_t channels,
                           std::uint32_t inner) {
    submission.Add(static_cast<double>(count) * channels * inner);
  };
  Check(hipMemcpyAsync(patches, device_pixels + pixel_floats,
                       positions.size() * sizeof(positions[0]),
                       hipMemcpyDeviceToDevice, stream),
        "positions");
  std::size_t first_pixel = 0;
  for (std::size_t i = 0; i < images.size(); ++i) {
    const auto& grid = images[i].grid;
    images[i].fill({pixels + first_pixel, PixelFloats(grid)});
    rows[i].total = at.total;
    ops::LaunchPatches(
        device_pixels + first_pixel, patches, x,
        {rows[i].first, ops::PaddedRows(rows[i].count), at.total},
        static_cast<std::uint32_t>(grid.height()),
        static_cast<std::uint32_t>(grid.width()), stream);
    first_pixel += PixelFloats(grid);
  }
  const ops::Rows all{0, at.total, at.total};
  project(at.total, kHidden, kPatchInner);
  ops::LaunchResidual(im.patch, x, all, h, 0, kPatchInner, false, stream);
  ops::LaunchNorm(h, im.ln_pre, all, stream);
  ops::LaunchNorm(h, im.layers[0].ln1, x, all, false, stream);
  for (unsigned i = 0; i < kLayers; ++i) {
    const auto& layer = im.layers[i];
    project(at.total, 3 * kHidden, kHidden);
    ops::LaunchQkv(layer.qkv, x, patches, im.rotary, y, at.total, stream);
    for (const auto& image : rows) {
      submission.Add(2.0 * image.count * image.count * kHidden);
      ops::LaunchAttention(y, x, image, stream);
    }
    const bool last = i + 1 == kLayers;
    for (std::uint32_t first = 0; first < at.total; first += at.part) {
      const std::uint32_t count = std::min(at.part, at.total - first);
      const ops::Rows part{first, count, at.total}, own{0, count, count};
      project(count, 3 * kFfn + kHidden, kHidden);
      ops::LaunchResidual(layer.out, x, part, h, first, kHidden, true, stream);
      ops::LaunchNorm(h, layer.ln2, x, part, false, stream);
      ops::LaunchGated(layer.gated, x, part, y, stream);
      ops::LaunchResidual(layer.down, y, own, h, first, kFfn, true, stream);
      if (!last)
        ops::LaunchNorm(h, im.layers[i + 1].ln1, x, part, false, stream);
    }
  }
  // Merged rows are laid out differently: no part may still need `x`.
  ops::LaunchNorm(h, im.pre_mm_norm, x, all, true, stream);
  const ops::Rows merged{0, at.merged, at.merged_total};
  project(at.merged, kHidden, kMergeDim + 3 * kOut);
  ops::LaunchActivated(im.merger, x, merged, y, kHidden, kMergeDim,
                       ops::Activation::kNone, stream);
  ops::LaunchActivated(im.w_in, y, merged, x, kOut, kHidden,
                       ops::Activation::kGeluTanh, stream);
  for (std::size_t i = 0; i < images.size(); ++i)
    ops::LaunchProjection(
        im.w_out, x, {rows[i].first / 4, rows[i].count / 4, at.merged_total},
        images[i].out, kOut, kOut, stream);
  Check(hipGetLastError(), "encode");
  Check(hipStreamSynchronize(stream), "encode");
}

}  // namespace gufo::models::nemochonk::vision
