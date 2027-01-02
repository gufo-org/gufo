#include "src/families/qwen/qwen4exp_engine/rocm/device_model.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstring>
#include <gufo/ext/experimental/ggml_dequant.hpp>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <gufo/ext/platform/prefault.hpp>
#include <initializer_list>
#include <iomanip>
#include <sstream>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/distributed/tp_partition.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_engine/weight_source.hpp"
#include "src/families/qwen/qwen4exp_mmq/qwen4exp_mmq.h"

namespace gufo::models::qwen4exp::rocm {

namespace qx = ext::qwen::qwen4exp;

namespace {

/// The quantized GEMM tier reads whole 256-element k-iterations, so a row
/// whose length is only a multiple of 32 over-reads into the next row and,
/// on the last row, past the tensor. Every upload carries this tail so the
/// over-read stays inside the allocation (the extra bytes meet zeroed
/// activation padding and contribute nothing).
constexpr std::size_t kTailMargin = 4096;

struct Conversion {
  void* source;
  void* destination;
  std::size_t count;
  /// Expands Q8_0 weights to F32 instead of narrowing F32 to F16.
  bool expand_q8{false};
  std::size_t source_bytes{0};
};

/// The trunk and the optional MTP block as one traversal's output.
struct Uploaded {
  DeviceTensor token_embd;
  DeviceTensor output;
  DeviceTensor output_q6k;
  DeviceTensor output_bf16;
  DeviceMixer hc_head;
  std::vector<DeviceLayer> layers;
  DeviceLayer mtp;
};

/// Walks the model's tensors in upload order. With `weights` null the walk
/// only measures: it sums the bytes every allocation would request and does
/// no device work, so the weight placement can be decided from the tensors.
struct Uploader {
  hip::WeightUpload& stager;
  const hip::WeightAllocator* weights;
  std::vector<Conversion>& conversions;
  std::vector<void*>& allocations;
  std::size_t& bytes;
  std::size_t& max_half_cols;
  std::size_t& max_q8_cols;
  std::string* error;
  bool ok{true};
  std::uint32_t shard_base{0};
  std::uint64_t requested{0};
  /// Of those, the bytes of sources that are freed once they are converted.
  std::uint64_t released{0};
  /// The device heap both take (hip::DeviceHeapBytes): what stays held.
  std::uint64_t held{0};
  /// The same in managed memory (hip::ManagedMemoryBytes).
  std::uint64_t managed{0};
  /// Uploads the tensors with format_state; null for a GGUF upload.
  qx::WeightSource* source{nullptr};
  /// Bytes the measuring walk requested: the whole upload.
  std::uint64_t measured{0};
  /// Mapped GGUF regions indexed by `shard_base + t.shard`.
  std::span<const core::GgufMappedRegion> shards{};
  /// This rank's share of a TP split; null or one rank loads every weight.
  const distributed::TpPartition* partition{nullptr};
  const Config* config{nullptr};
  /// Whether HalfProjection's C12 copy replaces the F16 rows instead of
  /// joining them (DeviceModel::RowUse).
  bool drop_half_rows{false};
  /// HalfProjection's host copies, reused from tensor to tensor: fresh pages
  /// take longer than the encoding.
  std::vector<_Float16> half_host;
  std::vector<std::uint8_t> c12_host;
  C11Host c11_host;

  [[nodiscard]] bool Measuring() const noexcept { return weights == nullptr; }

  /// Drops resident file-view pages for a tensor whose payload was just read
  /// directly on the host, keeping peak working-set growth bounded during the
  /// upload.
  void ReleaseTensorPages(const TensorRef& t) const noexcept {
    if (t.shard == kHostShard) {
      return;
    }
    const std::size_t index = static_cast<std::size_t>(shard_base) + t.shard;
    if (index < shards.size()) {
      const auto& region = shards[index];
      platform::ReleaseMappedRange(region.data, region.size, t.data,
                                   t.SizeBytes());
    }
  }

  /// What a weight source's Upload sees of this walk.
  struct Context final : qx::UploadContext {
    Uploader& up;
    explicit Context(Uploader& uploader) : up(uploader) {}
    [[nodiscard]] bool Measuring() const noexcept override {
      return up.Measuring();
    }
    [[nodiscard]] bool Allocate(void** pointer, std::size_t size) override {
      *pointer = nullptr;
      if (up.Allocate(pointer, size) != hipSuccess)
        return false;
      if (!up.Measuring()) {
        up.allocations.push_back(*pointer);
        up.bytes += size;
      }
      return true;
    }
    // The measuring walk copies nothing.
    [[nodiscard]] bool CopyFromRegion(std::uint32_t region,
                                      std::uint64_t offset, std::size_t size,
                                      void* device) override {
      return up.Measuring() || up.stager.Copy(up.shard_base + region, offset,
                                              size, device, up.error);
    }
    [[nodiscard]] bool Finish() override {
      return up.Measuring() || up.stager.Finish(up.error);
    }
    void Fail(std::string_view message) override {
      up.Fail(std::string(message));
    }
  };

  /// Queues one payload copy from a mapped region, or from host memory the
  /// weight source prepared (kHostShard).
  [[nodiscard]] bool Source(const TensorRef& t, std::size_t size,
                            void* device) {
    if (t.shard == kHostShard) {
      if (hipMemcpy(device, t.data, size, hipMemcpyHostToDevice) == hipSuccess)
        return true;
      if (error != nullptr)
        *error = "host tensor copy failed";
      return false;
    }
    return stager.Copy(shard_base + t.shard, t.file_offset, size, device,
                       error);
  }

  DeviceTensor CopyFormat(const TensorRef& t, const qx::UploadHint& hint) {
    if (source == nullptr) {
      Fail("no weight source uploads " + std::string(t.name));
      return {};
    }
    Context context(*this);
    const qx::Tensor d = source->Upload(t, hint, context);
    if (!ok || Measuring())
      return {};
    if (d.empty() || d.format_state() == nullptr) {
      Fail("weight source upload failed for " + std::string(t.name));
      return {};
    }
    // No GGUF route reads an encoded tensor: every type-gated kernel choice
    // (Q8_0 GEMVs, WMMA experts, tiled projections) declines kI32.
    DeviceTensor device = FromTensor(d);
    device.type = core::GgmlType::kI32;
    return device;
  }

  /// A tensor with format_state outside the projections the stages run:
  /// its bytes would reach a raw GGUF kernel.
  bool RejectFormat(const TensorRef& t) {
    if (t.format_state == nullptr)
      return false;
    Fail("encoded tensor " + std::string(t.name) +
         " is only supported on a stage-run projection");
    return true;
  }

  /// A failed allocation of `size` bytes for `name`. The placement and the
  /// share already allocated tell a full device heap (hipMalloc) from
  /// system-wide GPU memory that other processes hold (managed).
  void FailAllocation(std::string_view name, std::size_t size) {
    std::ostringstream message;
    message << "device allocation failed for " << name << " (" << size
            << " bytes";
    if (weights != nullptr) {
      constexpr double kGib = 1024.0 * 1024.0 * 1024.0;
      message << std::fixed << std::setprecision(1) << "; "
              << static_cast<double>(requested - size) / kGib << " of "
              << static_cast<double>(measured) / kGib
              << " GiB of weights allocated, as "
              << (weights->placement() == hip::Placement::kMalloc
                      ? "device memory"
                      : "managed memory");
    }
    message << ')';
    Fail(message.str());
  }

  void Fail(const std::string& message) {
    if (ok && error != nullptr) {
      *error = message;
    }
    ok = false;
  }

  [[nodiscard]] hipError_t Allocate(void** pointer, std::size_t size) {
    requested += size;
    held += hip::DeviceHeapBytes(size);
    managed += hip::ManagedMemoryBytes(size);
    if (Measuring()) {
      return hipSuccess;
    }
    return weights->Allocate(pointer, size);
  }

  /// Notes that an allocation of `size` bytes is freed before the load ends.
  void Released(std::size_t size) {
    released += size;
    held -= hip::DeviceHeapBytes(size);
    managed -= hip::ManagedMemoryBytes(size);
  }

  /// A projection the executor runs through Dense / Experts, which hand
  /// encoded tensors to the stages (Linear, LinearGroup).
  DeviceTensor Projection(const TensorRef& t, const qx::UploadHint& hint = {}) {
    if (t.empty() || !ok)
      return {};
    if (t.format_state != nullptr)
      return CopyFormat(t, hint);
    // The dense kernels decode neither Q6_K nor Q5_K (the model file's MTP
    // block), and the routed ones do not decode BF16 (UD-Q8_K_XL's MTP
    // block); re-encode those as Q8_0. Routed experts keep Q6_K.
    if (t.type == core::GgmlType::kBF16 && t.experts > 1) {
      if (t.cols % 32 != 0) {
        Fail(std::string(t.name) + ": BF16 experts need whole 32-wide blocks");
        return {};
      }
      return CopyAsQ8_0(t, /*bf16=*/true);
    }
    if ((t.type == core::GgmlType::kQ6_K || t.type == core::GgmlType::kQ5_K) &&
        t.experts == 1)
      return CopyAsQ8_0(t);
    DeviceTensor d = Copy(t);
    // Wide BF16 projections (the PLE key and value rows) also keep a
    // 12.25-bit copy for decode rows (SmallGemmC12, BF16 products).
    if (t.type == core::GgmlType::kBF16 && t.experts == 1 &&
        t.cols % kC12ChunkK == 0 && t.rows >= 1024)
      AddBf16C12(t, d);
    return d;
  }

  /// DeviceTensor::c12 of the BF16 tensor `t`, uploaded as `d` unless `packed`
  /// (DeviceTensor::packed). False without it: more than 1% of its blocks
  /// escape, or a failure.
  bool AddBf16C12(const TensorRef& t, DeviceTensor& d, bool packed = false) {
    const std::size_t blocks = t.rows * t.cols / 32;
    const std::size_t c12_bytes = blocks * kC12BlockBytes;
    const std::size_t side_blocks = blocks / 100 + 16;
    const std::size_t side_bytes = side_blocks * 32 * 2;
    const std::size_t total = c12_bytes + side_bytes * (packed ? 2 : 1);
    void* ptr = nullptr;
    if (!ok || Allocate(&ptr, total) != hipSuccess) {
      FailAllocation(t.name, total);
      return false;
    }
    if (Measuring())
      return true;
    if (!packed && d.data == nullptr)
      return false;
    allocations.push_back(ptr);
    bytes += total;
    const auto* src = static_cast<const std::uint16_t*>(t.data);
    std::vector<std::uint8_t> rows(c12_bytes);
    std::vector<std::uint16_t> side;
    const bool encoded =
        EncodeC12(src, src, t.rows, t.cols, rows.data(), &side, side_blocks);
    ReleaseTensorPages(t);
    if (!encoded) {
      return false;
    }
    auto* side_ptr = static_cast<std::uint8_t*>(ptr) + c12_bytes;
    const auto upload = [&](void* to, const void* from, std::size_t size) {
      return size == 0 ||
             hipMemcpy(to, from, size, hipMemcpyHostToDevice) == hipSuccess;
    };
    bool uploaded = upload(ptr, rows.data(), c12_bytes);
    if (packed) {
      std::vector<_Float16> half(side.size());
      for (std::size_t i = 0; i < side.size(); ++i) {
        const float value =
            std::bit_cast<float>(static_cast<std::uint32_t>(side[i]) << 16);
        half[i] = static_cast<_Float16>(value);
        if (std::isfinite(value) && !std::isfinite(float(half[i])))
          return false;  // the F16 routes could not multiply it
      }
      uploaded = uploaded && upload(side_ptr, half.data(), side.size() * 2);
      side_ptr += side_bytes;
    }
    if (!uploaded || !upload(side_ptr, side.data(), side.size() * 2)) {
      Fail("upload failed for " + std::string(t.name));
      return false;
    }
    d.c12 = ptr;
    d.c12_side = side_ptr;
    return true;
  }

  DeviceTensor Copy(const TensorRef& t) {
    DeviceTensor d;
    if (t.empty() || !ok || RejectFormat(t)) {
      return d;
    }
    const std::size_t size = t.SizeBytes();
    void* ptr = nullptr;
    if (Allocate(&ptr, size + kTailMargin) != hipSuccess) {
      FailAllocation(t.name, size + kTailMargin);
      return d;
    }
    if (t.type == core::GgmlType::kBF16 || t.type == core::GgmlType::kF16) {
      max_half_cols = std::max<std::size_t>(max_half_cols, t.cols);
    }
    if (t.type == core::GgmlType::kQ8_0 && t.experts == 1) {
      max_q8_cols = std::max<std::size_t>(max_q8_cols, t.cols);
    }
    if (Measuring()) {
      return d;
    }
    allocations.push_back(ptr);
    bytes += size + kTailMargin;
    if (!Source(t, size, ptr)) {
      Fail("upload failed for " + std::string(t.name) +
           (error != nullptr ? ": " + *error : std::string()));
      return d;
    }
    (void)hipMemsetAsync(static_cast<std::uint8_t*>(ptr) + size, 0, kTailMargin,
                         nullptr);
    d.data = ptr;
    d.type = t.type;
    d.cols = static_cast<std::uint32_t>(t.cols);
    d.rows = static_cast<std::uint32_t>(t.rows);
    d.experts = static_cast<std::uint32_t>(t.experts);
    return d;
  }

  /// Uploads a narrow projection the quantized tier does not cover (the
  /// hyper-connection inject) as F32. A Q8_0 tensor is uploaded as is and
  /// expanded once the disk pipeline drains, so it runs the F32 kernels with
  /// its dequantized values instead of quantizing their activations. A BF16
  /// tensor is widened exactly on the host (see HcInjectUploadFor).
  DeviceTensor CopyF32(const TensorRef& t) {
    if (t.empty() || !ok || RejectFormat(t)) {
      return {};
    }
    // The model file's MTP block: Q5_K rows dequantized on the host.
    if (t.type == core::GgmlType::kQ5_K)
      return UploadWidened(t);
    switch (HcInjectUploadFor(t.type)) {
      case HcInjectUpload::kCopy:
        return Copy(t);
      case HcInjectUpload::kWidenBF16:
        return UploadWidened(t);
      case HcInjectUpload::kExpandQ8_0:
        break;
    }
    DeviceTensor d = Copy(t);
    const std::size_t count = t.cols * t.rows * t.experts;
    void* f32 = nullptr;
    if (!ok) {
      return {};
    }
    if (Allocate(&f32, count * sizeof(float) + kTailMargin) != hipSuccess) {
      FailAllocation(t.name, count * sizeof(float) + kTailMargin);
      return {};
    }
    Released(t.SizeBytes() + kTailMargin);
    if (Measuring()) {
      return {};
    }
    allocations.push_back(f32);
    bytes += count * sizeof(float) + kTailMargin;
    conversions.push_back({d.data, f32, count, true, t.SizeBytes()});
    (void)hipMemsetAsync(static_cast<std::uint8_t*>(f32) + count * 4, 0,
                         kTailMargin, nullptr);
    d.data = f32;
    d.type = core::GgmlType::kF32;
    return d;
  }

  /// A small F16 or BF16 tensor the kernels read as F32 (the PLE conv taps),
  /// widened exactly on the host.
  DeviceTensor Widened(const TensorRef& t) {
    if (t.empty() || !ok || RejectFormat(t)) {
      return {};
    }
    if (t.type != core::GgmlType::kF16 && t.type != core::GgmlType::kBF16) {
      return Copy(t);
    }
    return UploadWidened(t);
  }

  /// Re-encodes an IQ4_NL, Q5_K, Q6_K or BF16 tensor's rows as Q8_0 into
  /// `dst`, row `r` at `dst + r * (cols / 32) * 34`, spread over the host
  /// cores. Rows are independent, so this is a load-time choice, not a
  /// numeric one.
  void EncodeRowsAsQ8(const TensorRef& t, std::uint8_t* dst) const {
    constexpr std::size_t kBlock = 32;
    constexpr std::size_t kBlockBytes = 34;
    const std::size_t rows = t.rows * t.experts;
    const std::size_t blocks_per_row = t.cols / kBlock;
    const std::size_t src_row_bytes = t.RowBytes();
    const auto* src = static_cast<const std::uint8_t*>(t.data);
    const auto encode_rows = [&](std::size_t first, std::size_t last) {
      std::vector<float> values(t.cols);
      for (std::size_t r = first; r < last; ++r) {
        std::uint8_t* out = dst + r * blocks_per_row * kBlockBytes;
        const std::uint8_t* in = src + r * src_row_bytes;
        if (t.type == core::GgmlType::kIQ4_NL) {
          // 18-byte block: F16 scale, then 16 bytes of nibble pairs holding
          // elements j (low) and j + 16 (high).
          for (std::size_t b = 0; b < blocks_per_row; ++b) {
            const std::uint8_t* q = in + b * 18;
            std::uint8_t* o = out + b * kBlockBytes;
            std::memcpy(o, q, 2);
            auto* qs = reinterpret_cast<std::int8_t*>(o + 2);
            for (std::size_t j = 0; j < 16; ++j) {
              qs[j] = quant::kValuesIq4Nl[q[2 + j] & 0x0F];
              qs[j + 16] = quant::kValuesIq4Nl[q[2 + j] >> 4];
            }
          }
          continue;
        }
        if (t.type == core::GgmlType::kQ5_K) {
          quant::DequantizeQ5_K(in, values.data(), t.cols);
        } else if (t.type == core::GgmlType::kBF16) {
          WidenBF16(reinterpret_cast<const std::uint16_t*>(in), values.data(),
                    t.cols);
        } else {
          quant::DequantizeQ6_K(in, values.data(), t.cols);
        }
        for (std::size_t b = 0; b < blocks_per_row; ++b) {
          const float* x = values.data() + b * kBlock;
          float amax = 0.0F;
          for (std::size_t j = 0; j < kBlock; ++j) {
            amax = std::max(amax, std::fabs(x[j]));
          }
          const float scale = amax / 127.0F;
          const float inverse = scale != 0.0F ? 1.0F / scale : 0.0F;
          std::uint8_t* o = out + b * kBlockBytes;
          const auto half = static_cast<_Float16>(scale);
          std::memcpy(o, &half, 2);
          auto* qs = reinterpret_cast<std::int8_t*>(o + 2);
          for (std::size_t j = 0; j < kBlock; ++j) {
            qs[j] = static_cast<std::int8_t>(std::lround(x[j] * inverse));
          }
        }
      }
    };
    const std::size_t workers =
        std::clamp<std::size_t>(std::thread::hardware_concurrency(), 1, 32);
    const std::size_t chunk = (rows + workers - 1) / workers;
    std::vector<std::thread> threads;
    for (std::size_t first = chunk; first < rows; first += chunk) {
      threads.emplace_back(encode_rows, first, std::min(rows, first + chunk));
    }
    encode_rows(0, std::min(rows, chunk));
    for (auto& thread : threads) {
      thread.join();
    }
  }

  /// A tensor in a format the kernels do not decode (IQ4_NL token embedding,
  /// Q6_K output head or routed experts), re-encoded as Q8_0 on the
  /// host. IQ4_NL is exact in Q8_0: both are 32-element blocks with one F16
  /// scale, and the IQ4_NL code book is int8. Q6_K rounds once more, and so
  /// does Q5_K. `bf16` re-encodes BF16 rows of whole 32-value blocks too (the
  /// HC mixers, see Mixer(), and UD-Q8_K_XL's BF16 routed experts); other
  /// callers keep a BF16 tensor as stored.
  DeviceTensor CopyAsQ8_0(const TensorRef& t, bool bf16 = false) {
    if (t.empty() || !ok || RejectFormat(t)) {
      return {};
    }
    if (t.type != core::GgmlType::kIQ4_NL && t.type != core::GgmlType::kQ6_K &&
        t.type != core::GgmlType::kQ5_K &&
        !(bf16 && t.type == core::GgmlType::kBF16 && t.cols % 32 == 0)) {
      return Copy(t);
    }
    constexpr std::size_t kBlock = 32;
    constexpr std::size_t kBlockBytes = 34;
    const std::size_t rows = t.rows * t.experts;
    const std::size_t blocks_per_row = t.cols / kBlock;
    const std::size_t size = rows * blocks_per_row * kBlockBytes;
    DeviceTensor d;
    void* ptr = nullptr;
    if (Allocate(&ptr, size + kTailMargin) != hipSuccess) {
      FailAllocation(t.name, size + kTailMargin);
      return d;
    }
    if (t.experts == 1) {
      max_q8_cols = std::max<std::size_t>(max_q8_cols, t.cols);
    }
    if (Measuring()) {
      return d;
    }
    allocations.push_back(ptr);
    bytes += size + kTailMargin;
    std::vector<std::uint8_t> host(size);
    EncodeRowsAsQ8(t, host.data());
    ReleaseTensorPages(t);
    if (hipMemcpy(ptr, host.data(), size, hipMemcpyHostToDevice) !=
            hipSuccess ||
        hipMemset(static_cast<std::uint8_t*>(ptr) + size, 0, kTailMargin) !=
            hipSuccess) {
      Fail("upload failed for " + std::string(t.name));
      return d;
    }
    d.data = ptr;
    d.type = core::GgmlType::kQ8_0;
    d.cols = static_cast<std::uint32_t>(t.cols);
    d.rows = static_cast<std::uint32_t>(t.rows);
    d.experts = static_cast<std::uint32_t>(t.experts);
    return d;
  }

  /// Bytes DeviceTensor::c11 takes at most: table, headers and data. Zero
  /// for the shapes one-token decode does not read from it.
  static std::size_t C11Bytes(std::size_t rows, std::size_t cols) {
    if (rows < kC11MinRows || rows % 2 != 0 ||
        (cols != kC11ChunkK && cols != 2 * std::size_t{kC11ChunkK}))
      return 0;
    const std::size_t units = rows * cols / (2 * kC11ChunkK);
    const auto words = static_cast<std::size_t>(
        kC11MaxBits / 32 * static_cast<double>(rows * cols));
    return (sizeof(std::uint32_t) << kC11TableBits) + units * kC11HeaderBytes +
           (words + kC11TailWords) * sizeof(std::uint32_t);
  }

  /// Fills `d.c11`, or leaves it empty when the rows do not fit the format.
  bool UploadC11(std::initializer_list<const TensorRef*> parts, void* ptr,
                 std::size_t capacity, DeviceTensor& d) {
    std::vector<const std::uint16_t*> rows;
    const std::size_t cols = (*parts.begin())->cols;
    for (const TensorRef* t : parts)
      for (std::size_t r = 0; r < t->rows; ++r)
        rows.push_back(static_cast<const std::uint16_t*>(t->data) + r * cols);
    C11Host& host = c11_host;
    if (!EncodeC11(rows, cols, &host))
      return true;
    auto* at = static_cast<std::uint8_t*>(ptr);
    const auto put = [&](const auto& v, std::size_t count) {
      const std::size_t size = count * sizeof(v[0]);
      const auto* to = at;
      at += size;
      if (at > static_cast<std::uint8_t*>(ptr) + capacity ||
          hipMemcpy(at - size, v.data(), size, hipMemcpyHostToDevice) !=
              hipSuccess)
        Fail("upload failed for " + std::string((*parts.begin())->name));
      return static_cast<const void*>(to);
    };
    d.c11.table =
        static_cast<const std::uint32_t*>(put(host.table, host.table.size()));
    d.c11.headers =
        static_cast<const std::uint8_t*>(put(host.headers, host.header_bytes));
    d.c11.data =
        static_cast<const std::uint32_t*>(put(host.data, host.data_words));
    d.c11.min_length = host.min_length;
    d.c11_bytes =
        static_cast<std::size_t>(at - static_cast<std::uint8_t*>(ptr));
    return ok;
  }

  /// BF16 projections (UD-Q8_K_XL's attention, SSM and shared-expert
  /// weights) stacked by rows and narrowed to F16 on the host, so the
  /// dense F16 WMMA routes read them as they read decoded Q8_0 codes. A BF16
  /// value is exact in F16 from 2^-14 to 65504; below, F16 subnormals keep
  /// it to 2^-24 (0.2% of these weights, 1e-6 flushed to zero). A finite
  /// value above 65504 fails the load instead of becoming inf.
  DeviceTensor HalfProjection(std::initializer_list<const TensorRef*> parts) {
    DeviceTensor d;
    if (!ok) {
      return d;
    }
    const std::size_t cols = (*parts.begin())->cols;
    std::size_t rows = 0;
    for (const TensorRef* t : parts) {
      if (RejectFormat(*t))
        return d;
      if (t->empty() || t->type != core::GgmlType::kBF16 || t->cols != cols ||
          t->experts != 1) {
        Fail("half projection needs BF16 tensors of one width");
        return d;
      }
      rows += t->rows;
    }
    const std::size_t size = rows * cols * sizeof(std::uint16_t);
    // The 12.25-bit decode copy (DeviceTensor::c12): rows, then room for
    // escaped blocks (0.2% of Qwen4's; past 1% the tensor goes without).
    const bool c12 = cols % kC12ChunkK == 0 || cols == kC12NarrowK;
    void* ptr = nullptr;
    if (!(c12 && drop_half_rows) &&
        Allocate(&ptr, size + kTailMargin) != hipSuccess) {
      FailAllocation((*parts.begin())->name, size + kTailMargin);
      return d;
    }
    const std::size_t c12_bytes = rows * cols / 32 * kC12BlockBytes;
    const std::size_t c12_side_blocks = rows * cols / 32 / 100 + 16;
    const std::size_t c12_total =
        c12_bytes + c12_side_blocks * 32 * sizeof(_Float16);
    void* c12_ptr = nullptr;
    if (c12 && Allocate(&c12_ptr, c12_total) != hipSuccess) {
      FailAllocation((*parts.begin())->name, c12_total);
      return d;
    }
    const std::size_t c11_bytes = C11Bytes(rows, cols);
    void* c11_ptr = nullptr;
    if (c11_bytes != 0 && Allocate(&c11_ptr, c11_bytes) != hipSuccess) {
      FailAllocation((*parts.begin())->name, c11_bytes);
      return d;
    }
    max_half_cols = std::max<std::size_t>(max_half_cols, cols);
    if (Measuring()) {
      return d;
    }
    if (ptr != nullptr) {
      allocations.push_back(ptr);
      bytes += size + kTailMargin;
    }
    if (c12) {
      allocations.push_back(c12_ptr);
      bytes += c12_total;
    }
    if (c11_bytes != 0) {
      allocations.push_back(c11_ptr);
      bytes += c11_bytes;
      if (!UploadC11(parts, c11_ptr, c11_bytes, d))
        return d;
    }
    std::vector<_Float16>& host = half_host;
    if (host.size() < rows * cols)
      host.resize(rows * cols);
    if (c12 && c12_host.size() < c12_bytes)
      c12_host.resize(c12_bytes);
    std::vector<std::uint16_t> c12_side;
    bool c12_ok = c12;
    std::size_t offset = 0;
    for (const TensorRef* t : parts) {
      const auto* src = static_cast<const std::uint16_t*>(t->data);
      const std::size_t count = t->rows * cols;
      _Float16* dst = host.data() + offset;
      // Rows are independent; spread them over the host cores (load time).
      // A finite value past 65504 would become inf in F16; count them.
      std::atomic<std::size_t> overflow{0};
      const auto narrow = [&](std::size_t first, std::size_t last) {
        std::size_t lost = 0;
        for (std::size_t i = first; i < last; ++i) {
          const float value =
              std::bit_cast<float>(static_cast<std::uint32_t>(src[i]) << 16);
          dst[i] = static_cast<_Float16>(value);
          lost += std::isfinite(value) && !std::isfinite(float(dst[i]));
        }
        overflow += lost;
      };
      const std::size_t workers =
          std::clamp<std::size_t>(std::thread::hardware_concurrency(), 1, 32);
      const std::size_t chunk = (count + workers - 1) / workers;
      std::vector<std::thread> threads;
      for (std::size_t first = chunk; first < count; first += chunk) {
        threads.emplace_back(narrow, first, std::min(count, first + chunk));
      }
      narrow(0, std::min(count, chunk));
      for (auto& thread : threads) {
        thread.join();
      }
      if (c12_ok && overflow == 0) {
        c12_ok =
            EncodeC12(src, reinterpret_cast<const std::uint16_t*>(dst), t->rows,
                      cols, c12_host.data() + offset / 32 * kC12BlockBytes,
                      &c12_side, c12_side_blocks);
      }
      ReleaseTensorPages(*t);
      if (overflow != 0) {
        Fail(std::string(t->name) + ": " + std::to_string(overflow.load()) +
             " BF16 weights exceed the F16 range");
        return d;
      }
      offset += count;
    }
    if (ptr == nullptr && !c12_ok) {
      // Too many escapes for C12, which the measuring walk could not know:
      // the F16 rows load after all.
      measured += size + kTailMargin;
      if (Allocate(&ptr, size + kTailMargin) != hipSuccess) {
        FailAllocation((*parts.begin())->name, size + kTailMargin);
        return d;
      }
      allocations.push_back(ptr);
      bytes += size + kTailMargin;
    }
    if (ptr != nullptr && (hipMemcpy(ptr, host.data(), size,
                                     hipMemcpyHostToDevice) != hipSuccess ||
                           hipMemset(static_cast<std::uint8_t*>(ptr) + size, 0,
                                     kTailMargin) != hipSuccess)) {
      Fail("upload failed for " + std::string((*parts.begin())->name));
      return d;
    }
    d.data = ptr;
    d.type = core::GgmlType::kF16;
    d.cols = static_cast<std::uint32_t>(cols);
    d.rows = static_cast<std::uint32_t>(rows);
    d.f16_projection = true;
    if (c12_ok) {
      auto* side_ptr = static_cast<std::uint8_t*>(c12_ptr) + c12_bytes;
      if (hipMemcpy(c12_ptr, c12_host.data(), c12_bytes,
                    hipMemcpyHostToDevice) != hipSuccess ||
          (!c12_side.empty() &&
           hipMemcpy(side_ptr, c12_side.data(),
                     c12_side.size() * sizeof(std::uint16_t),
                     hipMemcpyHostToDevice) != hipSuccess)) {
        Fail("upload failed for " + std::string((*parts.begin())->name));
        return d;
      }
      d.c12 = c12_ptr;
      d.c12_side = side_ptr;
    }
    return d;
  }

  DeviceTensor UploadWidened(const TensorRef& t) {
    DeviceTensor d;
    const std::size_t count = t.cols * t.rows * t.experts;
    void* f32 = nullptr;
    if (Allocate(&f32, count * sizeof(float) + kTailMargin) != hipSuccess) {
      FailAllocation(t.name, count * sizeof(float) + kTailMargin);
      return d;
    }
    if (Measuring()) {
      return d;
    }
    allocations.push_back(f32);
    bytes += count * sizeof(float) + kTailMargin;
    std::vector<float> host(count);
    if (t.type == core::GgmlType::kF16) {
      const auto* half = static_cast<const _Float16*>(t.data);
      for (std::size_t i = 0; i < count; ++i) {
        host[i] = static_cast<float>(half[i]);
      }
    } else if (t.type == core::GgmlType::kQ5_K) {
      const auto* src = static_cast<const std::uint8_t*>(t.data);
      for (std::size_t r = 0; r < t.rows * t.experts; ++r) {
        quant::DequantizeQ5_K(src + r * t.RowBytes(), host.data() + r * t.cols,
                              t.cols);
      }
    } else {
      WidenBF16(static_cast<const std::uint16_t*>(t.data), host.data(), count);
    }
    ReleaseTensorPages(t);
    if (hipMemcpy(f32, host.data(), count * sizeof(float),
                  hipMemcpyHostToDevice) != hipSuccess ||
        hipMemset(static_cast<std::uint8_t*>(f32) + count * sizeof(float), 0,
                  kTailMargin) != hipSuccess) {
      Fail("upload failed for " + std::string(t.name));
      return d;
    }
    d.data = f32;
    d.type = core::GgmlType::kF32;
    d.cols = static_cast<std::uint32_t>(t.cols);
    d.rows = static_cast<std::uint32_t>(t.rows);
    d.experts = static_cast<std::uint32_t>(t.experts);
    return d;
  }

  // GGUF packs [fc_embedding | fc_hidden] across each row. Split on a
  // quantization-block boundary without dequantizing or changing any weight.
  void SplitMtpProjection(const TensorRef& t, DeviceTensor& embedding,
                          DeviceTensor& hidden) {
    if (t.empty() || !ok || RejectFormat(t))
      return;
    // A Q5_K or Q6_K block (the model file's own) is re-encoded as Q8_0 first.
    const bool reencode =
        t.type == core::GgmlType::kQ5_K || t.type == core::GgmlType::kQ6_K;
    const auto combined = reencode ? CopyAsQ8_0(t) : Copy(t);
    if (!ok || (!Measuring() && !stager.Finish(error))) {
      Fail("MTP projection upload failed");
      return;
    }
    const std::size_t combined_bytes =
        reencode ? t.rows * (t.cols / 32) * 34 : t.SizeBytes();
    const std::size_t row_bytes = (combined_bytes / t.rows) / 2;
    const std::size_t part_bytes = row_bytes * t.rows;
    for (std::uint32_t part = 0; part < 2; ++part) {
      auto& dst = part == 0 ? embedding : hidden;
      dst = combined;
      dst.cols /= 2;
      if (Allocate(&dst.data, part_bytes + kTailMargin) != hipSuccess) {
        Fail("MTP split projection allocation failed");
        return;
      }
      if (Measuring()) {
        continue;
      }
      allocations.push_back(dst.data);
      bytes += part_bytes + kTailMargin;
      const auto* src =
          static_cast<const std::uint8_t*>(combined.data) + part * row_bytes;
      if (hipMemcpy2D(dst.data, row_bytes, src, 2 * row_bytes, row_bytes,
                      t.rows, hipMemcpyDeviceToDevice) != hipSuccess ||
          hipMemset(static_cast<std::uint8_t*>(dst.data) + part_bytes, 0,
                    kTailMargin) != hipSuccess) {
        Fail("MTP split projection copy failed");
        return;
      }
    }
    // Each half's 12.25-bit copy for decode rows, as Projection's.
    const std::size_t cols = t.cols / 2;
    if (t.type == core::GgmlType::kBF16 && cols % kC12ChunkK == 0 &&
        t.rows >= 1024) {
      std::vector<std::uint16_t> half(Measuring() ? 0 : t.rows * cols);
      const auto* src = static_cast<const std::uint16_t*>(t.data);
      for (std::size_t part = 0; part < 2; ++part) {
        for (std::size_t r = 0; r * cols < half.size(); ++r)
          std::copy_n(src + (2 * r + part) * cols, cols,
                      half.begin() + static_cast<std::ptrdiff_t>(r * cols));
        TensorRef ref = t;
        ref.cols = cols;
        ref.data = half.data();
        ref.shard = kHostShard;
        AddBf16C12(ref, part == 0 ? embedding : hidden);
      }
      ReleaseTensorPages(t);
    }
    Released(combined_bytes + kTailMargin);
    if (Measuring()) {
      return;
    }
    std::erase(allocations, combined.data);
    (void)hipFree(combined.data);
    bytes -= combined_bytes + kTailMargin;
    if (weights->placement() == hip::Placement::kManaged)
      hip::UncountManaged(combined_bytes + kTailMargin);
  }

  /// Uploads matrices of one type stacked along rows; every input shares
  /// `cols`. An F32 stack (router logits, GDN alpha/beta: the only
  /// unquantized projections) is narrowed to F16, which the wide-batch GEMM
  /// tier runs at speed. A Q8_0 stack merges projections of one input into
  /// a single decode GEMV, unless `expand_q8` asks for the F32 stack's F16
  /// route over its dequantized values. A BF16 stack (GDN alpha/beta in
  /// llama.cpp's Q8_0 conversion) is widened exactly to F32 on the host and
  /// then takes the F32 route.
  DeviceTensor Stack(std::initializer_list<const TensorRef*> parts,
                     bool expand_q8 = false) {
    DeviceTensor d;
    if (!ok) {
      return d;
    }
    std::size_t rows = 0;
    std::size_t size = 0;
    const core::GgmlType type = (*parts.begin())->type;
    const bool widen = type == core::GgmlType::kBF16;
    // A Q5_K or Q6_K stack (the draft block's query, key and value rows) is
    // re-encoded as one Q8_0 tensor, which is what each part takes on its own.
    // Stacking them lets the draft block keep the fused projection and its
    // cache-only catch-up.
    const bool k_stack =
        type == core::GgmlType::kQ5_K || type == core::GgmlType::kQ6_K;
    for (const TensorRef* t : parts) {
      if (RejectFormat(*t))
        return d;
      if (t->empty() || t->type != type || t->cols != (*parts.begin())->cols ||
          (type != core::GgmlType::kF32 && type != core::GgmlType::kQ8_0 &&
           !k_stack && !widen) ||
          (k_stack && t->experts != 1)) {
        Fail(
            "stacked upload needs F32, BF16, Q8_0 or single-expert Q5_K/Q6_K "
            "tensors of one shape");
        return d;
      }
      rows += t->rows;
      size += widen     ? t->rows * t->cols * sizeof(float)
              : k_stack ? t->rows * (t->cols / 32) * 34
                        : t->SizeBytes();
    }
    void* ptr = nullptr;
    if (Allocate(&ptr, size + kTailMargin) != hipSuccess) {
      Fail("stacked tensor allocation failed");
      return d;
    }
    if (!Measuring()) {
      allocations.push_back(ptr);
      bytes += size + kTailMargin;
      std::size_t offset = 0;
      for (const TensorRef* t : parts) {
        if (k_stack) {
          std::vector<std::uint8_t> host(t->rows * (t->cols / 32) * 34);
          EncodeRowsAsQ8(*t, host.data());
          ReleaseTensorPages(*t);
          if (hipMemcpy(static_cast<std::uint8_t*>(ptr) + offset, host.data(),
                        host.size(), hipMemcpyHostToDevice) != hipSuccess) {
            Fail("upload failed for " + std::string(t->name));
            return d;
          }
          offset += host.size();
          continue;
        }
        if (widen) {
          const std::size_t count = t->rows * t->cols;
          std::vector<float> host(count);
          WidenBF16(static_cast<const std::uint16_t*>(t->data), host.data(),
                    count);
          ReleaseTensorPages(*t);
          if (hipMemcpy(static_cast<std::uint8_t*>(ptr) + offset, host.data(),
                        count * sizeof(float),
                        hipMemcpyHostToDevice) != hipSuccess) {
            Fail("upload failed for " + std::string(t->name));
            return d;
          }
          offset += count * sizeof(float);
          continue;
        }
        if (!Source(*t, t->SizeBytes(),
                    static_cast<std::uint8_t*>(ptr) + offset)) {
          Fail("upload failed for " + std::string(t->name));
          return d;
        }
        offset += t->SizeBytes();
      }
    }
    return FinishStack(ptr, size, type,
                       (type == core::GgmlType::kQ8_0 && !expand_q8) || k_stack,
                       (*parts.begin())->cols, rows);
  }

  /// The tail of a stack whose `rows` rows of `cols` were copied to `ptr`
  /// (`size` bytes of `type`): kept as Q8_0 when `keep_q8`, else narrowed to
  /// F16 once the disk pipeline drains (Q8_0 rows expanded to F32 first).
  DeviceTensor FinishStack(void* ptr, std::size_t size, core::GgmlType type,
                           bool keep_q8, std::size_t cols, std::size_t rows) {
    DeviceTensor d;
    if (keep_q8) {
      max_q8_cols = std::max<std::size_t>(max_q8_cols, cols);
      if (Measuring()) {
        return d;
      }
      (void)hipMemsetAsync(static_cast<std::uint8_t*>(ptr) + size, 0,
                           kTailMargin, nullptr);
      d.data = ptr;
      d.type = core::GgmlType::kQ8_0;
      d.cols = static_cast<std::uint32_t>(cols);
      d.rows = static_cast<std::uint32_t>(rows);
      return d;
    }
    void* f32 = ptr;
    std::size_t f32_bytes = size;
    if (type == core::GgmlType::kQ8_0) {
      const std::size_t elements = rows * cols;
      f32_bytes = elements * sizeof(float);
      if (Allocate(&f32, f32_bytes + kTailMargin) != hipSuccess) {
        Fail("stacked tensor allocation failed");
        return d;
      }
      Released(size + kTailMargin);
      if (!Measuring()) {
        allocations.push_back(f32);
        bytes += f32_bytes + kTailMargin;
        conversions.push_back({ptr, f32, elements, true, size});
      }
    }
    const std::size_t count = f32_bytes / sizeof(float);
    void* half = nullptr;
    if (Allocate(&half, count * sizeof(std::uint16_t) + kTailMargin) !=
        hipSuccess) {
      Fail("stacked tensor allocation failed");
      return d;
    }
    Released(f32_bytes + kTailMargin);
    max_half_cols = std::max<std::size_t>(max_half_cols, cols);
    if (Measuring()) {
      return d;
    }
    allocations.push_back(half);
    bytes += count * sizeof(std::uint16_t) + kTailMargin;
    // Keep the small F32 stacks until the disk pipeline drains. Converting
    // each router immediately would serialize every layer's uploads.
    conversions.push_back({f32, half, count, false, f32_bytes});
    (void)hipMemsetAsync(static_cast<std::uint8_t*>(half) + count * 2, 0,
                         kTailMargin, nullptr);
    d.data = half;
    d.type = core::GgmlType::kF16;
    d.cols = static_cast<std::uint32_t>(cols);
    d.rows = static_cast<std::uint32_t>(rows);
    return d;
  }

  // --- TP split: this rank's share of the split weights ----------------

  /// `count` consecutive rows of `t` from row `begin`, or elements of a
  /// single-row tensor.
  struct RowSpan {
    const TensorRef* t;
    std::uint64_t begin;
    std::uint64_t count;
  };
  /// `count` columns from column `begin` of every row.
  struct ColumnSpan {
    std::uint64_t begin;
    std::uint64_t count;
  };

  [[nodiscard]] bool Splitting() const noexcept {
    return partition != nullptr && partition->distributed();
  }

  /// Bytes of `elements` consecutive values of one row, or zero when the
  /// count is not a whole number of quantization blocks.
  static std::size_t SpanBytes(core::GgmlType type, std::uint64_t elements) {
    switch (type) {
      case core::GgmlType::kF32:
        return elements * 4;
      case core::GgmlType::kF16:
      case core::GgmlType::kBF16:
        return elements * 2;
      default:
        return core::QuantizedRowBytes(type, elements);
    }
  }

  /// A tensor a split reads as raw bytes: from the GGUF, not a weight source.
  bool SplitReadable(const TensorRef& t) {
    if (t.empty() || t.format_state != nullptr || t.shard == kHostShard) {
      Fail("TP split needs " + std::string(t.name) + " as a plain GGUF tensor");
      return false;
    }
    return true;
  }

  /// Queues `size` bytes at `offset` into `t`'s payload for `device`.
  bool SourceRange(const TensorRef& t, std::uint64_t offset, std::size_t size,
                   void* device) {
    return stager.Copy(shard_base + t.shard, t.file_offset + offset, size,
                       device, error);
  }

  /// Allocates `size` bytes plus the tail margin for `name`; null when
  /// measuring or on failure.
  void* AllocateSplit(std::string_view name, std::size_t size) {
    void* ptr = nullptr;
    if (Allocate(&ptr, size + kTailMargin) != hipSuccess) {
      FailAllocation(name, size + kTailMargin);
      return nullptr;
    }
    if (Measuring()) {
      return nullptr;
    }
    allocations.push_back(ptr);
    bytes += size + kTailMargin;
    (void)hipMemsetAsync(static_cast<std::uint8_t*>(ptr) + size, 0, kTailMargin,
                         nullptr);
    return ptr;
  }

  /// The listed row runs stacked in order, as Stack stacks whole tensors:
  /// F32 or Q8_0 rows of one width.
  DeviceTensor GatherRows(const std::vector<RowSpan>& spans, bool expand_q8) {
    if (!ok || spans.empty()) {
      return {};
    }
    const TensorRef& first = *spans.front().t;
    const core::GgmlType type = first.type;
    std::size_t rows = 0;
    std::size_t size = 0;
    for (const RowSpan& span : spans) {
      if (!SplitReadable(*span.t)) {
        return {};
      }
      if (span.t->type != type || span.t->cols != first.cols ||
          span.t->experts != 1 ||
          (type != core::GgmlType::kF32 && type != core::GgmlType::kQ8_0) ||
          span.begin + span.count > span.t->rows) {
        Fail("TP split rows need F32 or Q8_0 tensors of one width: " +
             std::string(span.t->name));
        return {};
      }
      rows += span.count;
      size += span.count * span.t->RowBytes();
    }
    void* ptr = nullptr;
    if (Allocate(&ptr, size + kTailMargin) != hipSuccess) {
      FailAllocation(first.name, size + kTailMargin);
      return {};
    }
    if (!Measuring()) {
      allocations.push_back(ptr);
      bytes += size + kTailMargin;
      std::size_t offset = 0;
      for (const RowSpan& span : spans) {
        const std::size_t row_bytes = span.t->RowBytes();
        if (!SourceRange(*span.t, span.begin * row_bytes,
                         span.count * row_bytes,
                         static_cast<std::uint8_t*>(ptr) + offset)) {
          Fail("upload failed for " + std::string(span.t->name));
          return {};
        }
        offset += span.count * row_bytes;
      }
    }
    return FinishStack(ptr, size, type,
                       type == core::GgmlType::kQ8_0 && !expand_q8, first.cols,
                       rows);
  }

  /// Row runs of an F32 tensor kept in F32, as Copy uploads it (the
  /// DeltaNet convolution taps), unlike GatherRows' projection layout.
  DeviceTensor GatherF32Rows(const std::vector<RowSpan>& spans) {
    if (!ok || spans.empty()) {
      return {};
    }
    const TensorRef& first = *spans.front().t;
    std::size_t rows = 0;
    for (const RowSpan& span : spans) {
      if (!SplitReadable(*span.t)) {
        return {};
      }
      if (span.t->type != core::GgmlType::kF32 || span.t->experts != 1 ||
          span.t->cols != first.cols ||
          span.begin + span.count > span.t->rows) {
        Fail("TP split rows need an F32 tensor: " + std::string(span.t->name));
        return {};
      }
      rows += span.count;
    }
    const std::size_t row_bytes = first.cols * sizeof(float);
    void* ptr = AllocateSplit(first.name, rows * row_bytes);
    if (ptr == nullptr) {
      return {};
    }
    std::size_t offset = 0;
    for (const RowSpan& span : spans) {
      if (!SourceRange(*span.t, span.begin * row_bytes, span.count * row_bytes,
                       static_cast<std::uint8_t*>(ptr) + offset)) {
        Fail("upload failed for " + std::string(span.t->name));
        return {};
      }
      offset += span.count * row_bytes;
    }
    DeviceTensor d;
    d.data = ptr;
    d.type = core::GgmlType::kF32;
    d.cols = static_cast<std::uint32_t>(first.cols);
    d.rows = static_cast<std::uint32_t>(rows);
    return d;
  }

  /// Element runs of single-row F32 tensors, side by side in one row.
  DeviceTensor GatherElements(const std::vector<RowSpan>& spans) {
    if (!ok || spans.empty()) {
      return {};
    }
    std::size_t count = 0;
    for (const RowSpan& span : spans) {
      if (!SplitReadable(*span.t)) {
        return {};
      }
      if (span.t->type != core::GgmlType::kF32 || span.t->rows != 1 ||
          span.t->experts != 1 || span.begin + span.count > span.t->cols) {
        Fail("TP split elements need a single F32 row: " +
             std::string(span.t->name));
        return {};
      }
      count += span.count;
    }
    void* ptr = AllocateSplit(spans.front().t->name, count * sizeof(float));
    if (ptr == nullptr) {
      return {};
    }
    std::size_t offset = 0;
    for (const RowSpan& span : spans) {
      if (!SourceRange(*span.t, span.begin * sizeof(float),
                       span.count * sizeof(float),
                       static_cast<std::uint8_t*>(ptr) + offset)) {
        Fail("upload failed for " + std::string(span.t->name));
        return {};
      }
      offset += span.count * sizeof(float);
    }
    DeviceTensor d;
    d.data = ptr;
    d.type = core::GgmlType::kF32;
    d.cols = static_cast<std::uint32_t>(count);
    d.rows = 1;
    return d;
  }

  /// The listed column runs of every row (of every stacked expert), side by
  /// side in order, each on a quantization-block boundary, so no weight is
  /// re-encoded. Streams the tensor once from disk.
  DeviceTensor GatherColumns(const TensorRef& t,
                             const std::vector<ColumnSpan>& spans) {
    if (!ok || !SplitReadable(t)) {
      return {};
    }
    std::vector<hip::WeightUpload::ColumnRange> ranges;
    std::uint64_t cols = 0;
    std::size_t row_bytes = 0;
    for (const ColumnSpan& span : spans) {
      const std::size_t offset = SpanBytes(t.type, span.begin);
      const std::size_t bytes_of_span = SpanBytes(t.type, span.count);
      if (bytes_of_span == 0 || (span.begin != 0 && offset == 0) ||
          span.begin + span.count > t.cols) {
        Fail("TP split of " + std::string(t.name) +
             " does not fall on quantization blocks");
        return {};
      }
      ranges.push_back({offset, bytes_of_span});
      cols += span.count;
      row_bytes += bytes_of_span;
    }
    const std::size_t rows = t.rows * t.experts;
    if (t.type == core::GgmlType::kQ8_0 && t.experts == 1) {
      max_q8_cols = std::max<std::size_t>(max_q8_cols, cols);
    }
    void* ptr = AllocateSplit(t.name, rows * row_bytes);
    if (ptr == nullptr) {
      return {};
    }
    if (!stager.CopyColumns(shard_base + t.shard, t.file_offset, rows,
                            t.RowBytes(), ranges, ptr, error)) {
      Fail("upload failed for " + std::string(t.name));
      return {};
    }
    DeviceTensor d;
    d.data = ptr;
    d.type = t.type;
    d.cols = static_cast<std::uint32_t>(cols);
    d.rows = static_cast<std::uint32_t>(t.rows);
    d.experts = static_cast<std::uint32_t>(t.experts);
    return d;
  }

  /// A routed gate or up projection: this rank's rows of every expert.
  DeviceTensor ExpertRows(const TensorRef& t) {
    if (!ok || !SplitReadable(t)) {
      return {};
    }
    if (t.rows != partition->expert_ff || t.type == core::GgmlType::kBF16) {
      Fail("routed tensor does not match the TP split: " + std::string(t.name));
      return {};
    }
    const std::size_t row_bytes = t.RowBytes();
    const std::size_t share = std::size_t{partition->ff_count} * row_bytes;
    void* ptr = AllocateSplit(t.name, share * t.experts);
    if (ptr == nullptr) {
      return {};
    }
    // Each expert's share is one contiguous run of its rows.
    const hip::WeightUpload::ColumnRange range{
        std::size_t{partition->ff_begin} * row_bytes, share};
    if (!stager.CopyColumns(shard_base + t.shard, t.file_offset, t.experts,
                            t.rows * row_bytes, {&range, 1}, ptr, error)) {
      Fail("upload failed for " + std::string(t.name));
      return {};
    }
    DeviceTensor d;
    d.data = ptr;
    d.type = t.type;
    d.cols = static_cast<std::uint32_t>(t.cols);
    d.rows = partition->ff_count;
    d.experts = static_cast<std::uint32_t>(t.experts);
    return d;
  }

  /// A routed down projection: this rank's columns of every expert's rows.
  DeviceTensor ExpertColumns(const TensorRef& t) {
    if (!ok) {
      return {};
    }
    if (t.cols != partition->expert_ff || t.type == core::GgmlType::kBF16) {
      Fail("routed tensor does not match the TP split: " + std::string(t.name));
      return {};
    }
    if (SpanBytes(t.type, partition->ff_count) == 0) {
      Fail("routed tensor share is not whole quantization blocks: " +
           std::string(t.name) + ": " + std::to_string(partition->ff_count) +
           " columns must be a multiple of the type's block size (32 for "
           "Q8_0 and Q5_1, 256 for Q4_K and Q5_K)");
      return {};
    }
    return GatherColumns(t, {{partition->ff_begin, partition->ff_count}});
  }

  /// This rank's GDN heads: key head h and the value heads that read it
  /// (value head v reads key head v % k), with their conv channels, gates,
  /// decay and output columns.
  void SplitLinear(const LayerWeights& l, DeviceLayer& d) {
    const Config& c = *config;
    const std::uint64_t k = c.ssm_num_k_heads;
    const std::uint64_t dim = c.ssm_head_dim;
    const std::uint64_t k_local = k / partition->world_size;
    const std::uint64_t groups = c.ssm_num_v_heads / k;
    const std::uint64_t first = k_local * partition->rank;
    std::vector<RowSpan> qkv{{&l.ssm_qkv, first * dim, k_local * dim},
                             {&l.ssm_qkv, (k + first) * dim, k_local * dim}};
    std::vector<RowSpan> z, alpha, beta, dt, a;
    std::vector<ColumnSpan> out;
    for (std::uint64_t g = 0; g < groups; ++g) {
      const std::uint64_t head = g * k + first;
      qkv.push_back({&l.ssm_qkv, (2 * k + head) * dim, k_local * dim});
      z.push_back({&l.ssm_gate, head * dim, k_local * dim});
      alpha.push_back({&l.ssm_alpha, head, k_local});
      beta.push_back({&l.ssm_beta, head, k_local});
      dt.push_back({&l.ssm_dt, head, k_local});
      a.push_back({&l.ssm_a, head, k_local});
      out.push_back({head * dim, k_local * dim});
    }
    std::vector<RowSpan> conv;
    for (const RowSpan& span : qkv) {
      conv.push_back({&l.ssm_conv1d, span.begin, span.count});
    }
    std::vector<RowSpan> in = qkv;
    in.insert(in.end(), z.begin(), z.end());
    std::vector<RowSpan> alpha_beta = alpha;
    alpha_beta.insert(alpha_beta.end(), beta.begin(), beta.end());
    d.ssm_in = GatherRows(in, false);
    // As Stack: Q8_0 gate rows are expanded before narrowing to F16.
    d.ssm_alpha_beta = GatherRows(alpha_beta, true);
    d.ssm_conv1d = GatherF32Rows(conv);
    d.ssm_dt = GatherElements(dt);
    d.ssm_a = GatherElements(a);
    d.ssm_norm = Copy(l.ssm_norm);
    d.ssm_out = GatherColumns(l.ssm_out, out);
  }

  /// This rank's attention heads: whole query groups with their KV head
  /// (query head h reads KV head h / (heads / kv_heads)).
  void SplitAttention(const LayerWeights& l, DeviceLayer& d) {
    const Config& c = *config;
    const std::uint64_t dim = c.head_dim;
    const std::uint64_t kv_local = c.num_kv_heads / partition->world_size;
    const std::uint64_t q_local = kv_local * (c.num_heads / c.num_kv_heads);
    const std::uint64_t kv_first = kv_local * partition->rank;
    const std::uint64_t q_first = q_local * partition->rank;
    // Query rows interleave each head's query and output gate.
    d.attn_qkv = GatherRows({{&l.attn_q, q_first * 2 * dim, q_local * 2 * dim},
                             {&l.attn_k, kv_first * dim, kv_local * dim},
                             {&l.attn_v, kv_first * dim, kv_local * dim}},
                            false);
    d.attn_out = GatherColumns(l.attn_out, {{q_first * dim, q_local * dim}});
  }

  /// Splits a Q8_0 shared expert's intermediate dimension across ranks;
  /// false keeps it whole (then only rank 0 adds its output).
  bool SplitSharedExpert(const LayerWeights& l, DeviceLayer& d) {
    const auto q8 = [](const TensorRef& t) {
      return !t.empty() && t.format_state == nullptr && t.shard != kHostShard &&
             t.type == core::GgmlType::kQ8_0 && t.experts == 1;
    };
    if (!q8(l.shexp_gate) || !q8(l.shexp_up) || !q8(l.shexp_down)) {
      return false;
    }
    const std::uint64_t ff = l.shexp_gate.rows;
    const std::uint32_t world = partition->world_size;
    if (ff == 0 || ff % world != 0 || l.shexp_up.rows != ff ||
        l.shexp_down.cols != ff ||
        SpanBytes(l.shexp_down.type, ff / world) == 0) {
      return false;
    }
    const std::uint64_t share = ff / world;
    const std::uint64_t begin = share * partition->rank;
    d.shexp_gate = GatherRows({{&l.shexp_gate, begin, share}}, false);
    d.shexp_up = GatherRows({{&l.shexp_up, begin, share}}, false);
    d.shexp_down = GatherColumns(l.shexp_down, {{begin, share}});
    d.shexp_split = true;
    return true;
  }

  /// Whether the target multiplies `m`'s projections as the GGUF stores them:
  /// BF16 in a layer whose own projections are BF16 (UD-Q8_K_XL). llama.cpp's
  /// Q8_0 conversion also keeps the mixers at BF16, among Q8_0 projections;
  /// those run re-encoded like the rest of its layers.
  [[nodiscard]] bool KeepsMixer(const HcMixer& m, const LayerWeights& l) const {
    const auto geometry = config->MatchGeometry();
    const auto bf16 = [](const TensorRef& t) {
      return !t.empty() && t.format_state == nullptr &&
             t.type == core::GgmlType::kBF16;
    };
    return geometry && HcMixTakesC12(*geometry) && bf16(m.down) && bf16(m.up) &&
           bf16(l.linear ? l.ssm_out : l.attn_out);
  }

  /// `as_stored` (KeepsMixer) uploads BF16 projections losslessly packed.
  DeviceMixer Mixer(const HcMixer& m, bool as_stored = false) {
    DeviceMixer d{Copy(m.norm), {}, {}, {}};
    if (as_stored) {
      const auto packed = [&](const TensorRef& t, DeviceTensor& p) {
        if (!AddBf16C12(t, p, /*packed=*/true))
          return false;
        p.type = core::GgmlType::kBF16;
        p.cols = static_cast<std::uint32_t>(t.cols);
        p.rows = static_cast<std::uint32_t>(t.rows);
        return true;
      };
      if (!packed(m.down, d.down) || !packed(m.up, d.up)) {
        // No release's weights: neither rounded nor on a slow path unnoticed.
        Fail(std::string(m.down.name) + ": BF16 mixer weights do not pack");
        return d;
      }
      d.inject = CopyF32(m.inject);
      return d;
    }
    // The fast mixer paths read Q8_0: the single-launch decode mixer
    // (FusedMixer) and the wide prefill route (W8A8 down, fused HC
    // projection). Q5_K / Q6_K (the model file's MTP block) and BF16 are
    // re-encoded to it; otherwise they would run as separate kernels.
    const auto dense = [&](const TensorRef& t) {
      return t.type == core::GgmlType::kQ5_K ||
                     t.type == core::GgmlType::kQ6_K ||
                     t.type == core::GgmlType::kBF16
                 ? CopyAsQ8_0(t, /*bf16=*/true)
                 : Copy(t);
    };
    d.down = dense(m.down);
    d.up = dense(m.up);
    d.inject = CopyF32(m.inject);
    return d;
  }

  /// BF16 projections HalfProjection uploads: plain tensors of one width.
  static bool Halvable(std::initializer_list<const TensorRef*> parts) {
    for (const TensorRef* t : parts) {
      if (t->empty() || t->format_state != nullptr ||
          t->type != core::GgmlType::kBF16 || t->experts != 1 ||
          t->cols != (*parts.begin())->cols || t->cols % 32 != 0) {
        return false;
      }
    }
    return true;
  }

  /// Projection(), or HalfProjection() for a BF16 one. The upload hint
  /// (shared-expert placement) applies to Projection() only; F16 rows are
  /// one host allocation like the other F16 stacks.
  DeviceTensor DenseProjection(const TensorRef& t,
                               const qx::UploadHint& hint = {}) {
    return Halvable({&t}) ? HalfProjection({&t}) : Projection(t, hint);
  }

  /// `split` loads this rank's heads of the GDN or attention block (`heads`
  /// are then this rank's) and its share of the experts. The target verifies
  /// what a `draft` block proposes, so its mixers need not run as stored.
  DeviceLayer Layer(const LayerWeights& l, const MixerHeads& heads,
                    bool split = false, bool draft = false) {
    DeviceLayer d;
    d.linear = l.linear;
    d.heads = heads;
    d.mixer_split = split;
    d.hc_attn = Mixer(l.hc_attn, !draft && KeepsMixer(l.hc_attn, l));
    d.hc_ffn = Mixer(l.hc_ffn, !draft && KeepsMixer(l.hc_ffn, l));
    // Projections of one input are stacked into one Q8_0 GEMV where the
    // quantization allows; otherwise they stay separate. Q5_K / Q6_K parts
    // (the draft block) are re-encoded as one Q8_0 stack.
    const auto stackable = [](std::initializer_list<const TensorRef*> parts) {
      const core::GgmlType type = (*parts.begin())->type;
      const bool k_quant =
          type == core::GgmlType::kQ5_K || type == core::GgmlType::kQ6_K;
      if (type != core::GgmlType::kQ8_0 && !k_quant) {
        return false;
      }
      for (const TensorRef* t : parts) {
        if (t->empty() || t->format_state != nullptr || t->type != type ||
            t->cols != (*parts.begin())->cols || (k_quant && t->experts != 1)) {
          return false;
        }
      }
      return true;
    };
    if (split && l.linear) {
      SplitLinear(l, d);
    } else if (split) {
      SplitAttention(l, d);
    } else if (l.linear && stackable({&l.ssm_qkv, &l.ssm_gate})) {
      d.ssm_in = Stack({&l.ssm_qkv, &l.ssm_gate});
    } else if (l.linear && Halvable({&l.ssm_qkv, &l.ssm_gate})) {
      d.ssm_in = HalfProjection({&l.ssm_qkv, &l.ssm_gate});
    } else {
      d.ssm_qkv = Projection(l.ssm_qkv);
      d.ssm_gate = Projection(l.ssm_gate);
    }
    if (!split) {
      d.ssm_conv1d = Copy(l.ssm_conv1d);
      if (l.linear) {
        d.ssm_alpha_beta = Stack({&l.ssm_alpha, &l.ssm_beta}, true);
      }
      d.ssm_dt = Copy(l.ssm_dt);
      d.ssm_a = Copy(l.ssm_a);
      d.ssm_norm = Copy(l.ssm_norm);
      d.ssm_out = DenseProjection(l.ssm_out);
      if (!l.linear && stackable({&l.attn_q, &l.attn_k, &l.attn_v})) {
        d.attn_qkv = Stack({&l.attn_q, &l.attn_k, &l.attn_v});
      } else if (!l.linear && Halvable({&l.attn_q, &l.attn_k, &l.attn_v})) {
        d.attn_qkv = HalfProjection({&l.attn_q, &l.attn_k, &l.attn_v});
      } else {
        d.attn_q = Projection(l.attn_q);
        d.attn_k = Projection(l.attn_k);
        d.attn_v = Projection(l.attn_v);
      }
      d.attn_out = DenseProjection(l.attn_out);
    }
    d.attn_q_norm = Copy(l.attn_q_norm);
    d.attn_k_norm = Copy(l.attn_k_norm);
    d.indexer_q = Projection(l.indexer_q);
    d.indexer_k = Projection(l.indexer_k);
    d.indexer_q_norm = Copy(l.indexer_q_norm);
    d.indexer_k_norm = Copy(l.indexer_k_norm);
    d.ple_key = Projection(l.ple_key);
    d.ple_value = Projection(l.ple_value);
    d.ple_norm_key = Copy(l.ple_norm_key);
    d.ple_norm_query = Copy(l.ple_norm_query);
    d.ple_norm_conv = Copy(l.ple_norm_conv);
    d.ple_conv1d = Widened(l.ple_conv1d);
    d.router = Stack({&l.router, &l.shexp_gate_inp});
    constexpr qx::UploadHint kShared{.beside_routed_experts = true};
    if (split) {
      d.ffn_gate_exps = ExpertRows(l.ffn_gate_exps);
      d.ffn_up_exps = ExpertRows(l.ffn_up_exps);
      d.ffn_down_exps = ExpertColumns(l.ffn_down_exps);
    } else {
      d.ffn_gate_exps = Projection(l.ffn_gate_exps);
      d.ffn_up_exps = Projection(l.ffn_up_exps);
      d.ffn_down_exps = Projection(l.ffn_down_exps);
    }
    if (!split || !SplitSharedExpert(l, d)) {
      d.shexp_gate = DenseProjection(l.shexp_gate, kShared);
      d.shexp_up = DenseProjection(l.shexp_up, kShared);
      d.shexp_down = DenseProjection(l.shexp_down, kShared);
    }
    d.nextn_enorm = Copy(l.nextn_enorm);
    d.nextn_hnorm = Copy(l.nextn_hnorm);
    SplitMtpProjection(l.nextn_eh_proj, d.nextn_fc_embedding,
                       d.nextn_fc_hidden);
    if (!l.nextn_fc_embedding.empty()) {
      d.nextn_fc_embedding = Projection(l.nextn_fc_embedding);
      d.nextn_fc_hidden = Projection(l.nextn_fc_hidden);
    }
    d.nextn_head = Mixer(l.nextn_head);
    return d;
  }

  Uploaded Model(const ModelWeights& w, const MtpWeights* mtp,
                 std::uint32_t trunk_shards, const MixerHeads& heads) {
    Uploaded u;
    u.token_embd = CopyAsQ8_0(w.token_embd);
    const bool tied =
        w.output.format_state == nullptr && w.output.data == w.token_embd.data;
    const bool q6k_head = !tied && w.output.format_state == nullptr &&
                          w.output.type == core::GgmlType::kQ6_K;
    if (q6k_head) {
      u.output_q6k = Copy(w.output);
    }
    // A BF16 head scores every target row as stored; only drafters read the
    // Q8_0 copy in output(), and the target verifies what they propose.
    const bool bf16_head = !tied && w.output.format_state == nullptr &&
                           w.output.type == core::GgmlType::kBF16;
    if (bf16_head) {
      u.output_bf16 = Projection(w.output);
    }
    // A Q6_K head is projected in its own bytes (Executor::HeadQ6K), and
    // DFlash2 reads those; only the MTP draft step reads Q8_0 head rows (its
    // draft tables and prefix), so without MTP output() is the Q6_K head
    // itself.
    u.output = tied                         ? u.token_embd
               : q6k_head && mtp == nullptr ? u.output_q6k
               : w.output.format_state == nullptr
                   ? CopyAsQ8_0(w.output, /*bf16=*/true)
                   : Projection(w.output);
    u.hc_head = Mixer(w.hc_head, !w.layers.empty() &&
                                     KeepsMixer(w.hc_head, w.layers.front()));
    u.layers.reserve(w.layers.size());
    for (const auto& l : w.layers) {
      u.layers.push_back(Layer(l, heads, Splitting()));
      if (!ok) {
        return u;
      }
    }
    if (mtp != nullptr) {
      shard_base = trunk_shards;
      // The draft block's K/V catch-up reads a slice of the F16 rows.
      drop_half_rows = false;
      u.mtp = Layer(mtp->block, MixerHeads::All(w.config), /*split=*/false,
                    /*draft=*/true);
    }
    return u;
  }
};

/// Whether `w` can be split as `partition` asks: a supported qwen4exp
/// geometry (Flash-Next or Qwen4-35B-A3B), head counts that divide evenly,
/// and plain Q8_0 trunk projections whose heads are whole rows and whole
/// 32-value blocks.
bool SplitFits(const ModelWeights& w, const distributed::TpPartition& partition,
               std::string* why) {
  const Config& c = w.config;
  const std::uint32_t world = partition.world_size;
  const auto geom = c.MatchGeometry();
  if ((geom != kFlashNextGeometry && geom != kQwen4_35B_A3BGeometry) ||
      world != 2) {
    *why = "TP=2 supports Qwen3.8-Flash-Next and Qwen4-35B-A3B geometries only";
    return false;
  }
  if (!partition.Valid() || partition.expert_ff != c.expert_ff) {
    *why = "the expert partition does not match the model";
    return false;
  }
  if (c.ssm_num_k_heads == 0 || c.ssm_num_k_heads % world != 0 ||
      c.ssm_num_v_heads % c.ssm_num_k_heads != 0 || c.num_kv_heads == 0 ||
      c.num_kv_heads % world != 0 || c.num_heads % c.num_kv_heads != 0 ||
      c.ssm_head_dim % 32 != 0 || c.head_dim % 32 != 0) {
    *why = "head counts";
    return false;
  }
  const auto q8 = [](const TensorRef& t) {
    return !t.empty() && t.format_state == nullptr && t.shard != kHostShard &&
           t.type == core::GgmlType::kQ8_0;
  };
  const auto f32_or_q8 = [](const TensorRef& t) {
    return t.format_state == nullptr && t.shard != kHostShard &&
           (t.type == core::GgmlType::kF32 || t.type == core::GgmlType::kQ8_0);
  };
  const auto f32 = [](const TensorRef& t) {
    return t.format_state == nullptr && t.shard != kHostShard &&
           t.type == core::GgmlType::kF32;
  };
  for (const auto& l : w.layers) {
    const bool fits =
        l.linear
            ? q8(l.ssm_qkv) && q8(l.ssm_gate) && q8(l.ssm_out) &&
                  l.ssm_qkv.cols == l.ssm_gate.cols && f32_or_q8(l.ssm_alpha) &&
                  l.ssm_beta.type == l.ssm_alpha.type &&
                  f32_or_q8(l.ssm_beta) &&
                  l.ssm_beta.cols == l.ssm_alpha.cols && f32(l.ssm_conv1d) &&
                  f32(l.ssm_dt) && f32(l.ssm_a)
            : q8(l.attn_q) && q8(l.attn_k) && q8(l.attn_v) && q8(l.attn_out) &&
                  l.attn_q.cols == l.attn_k.cols &&
                  l.attn_q.cols == l.attn_v.cols;
    if (!fits) {
      *why = "projection types of a trunk layer";
      return false;
    }
  }
  return true;
}

}  // namespace

DeviceModel::~DeviceModel() {
  for (void* p : allocations_) {
    (void)hipFree(p);
  }
}

namespace {
/// What a planned tensor points to, so that it does not read as empty().
/// Nobody may touch it.
std::byte planned_storage{};
}  // namespace

/// Copies the output rows `ids_host` names to `rows` (requantized for a Q8_0
/// head) and their IDs to `ids`.
bool DeviceModel::FillDraftExtension(const std::vector<std::int32_t>& ids_host,
                                     void* rows, void* ids,
                                     std::string* error_msg) const {
  const auto fail = [&](const char* message) {
    if (error_msg != nullptr)
      *error_msg = message;
    return false;
  };
  const DeviceTensor& head = draft_source();
  const std::size_t count = ids_host.size();
  const std::size_t row_bytes = output_row_bytes();
  const bool q4k = draft_extension_.type != head.type;
  const std::size_t rows_bytes =
      count * draft_extension_.row_bytes + kTailMargin;
  const std::size_t ids_bytes = count * sizeof(std::int32_t);
  void* gathered = rows;
  if (q4k && hipMalloc(&gathered, count * row_bytes) != hipSuccess)
    return fail("device allocation failed for the draft extension");
  // One copy per run of consecutive IDs.
  for (std::size_t i = 0; i < count;) {
    std::size_t run = 1;
    while (i + run < count &&
           ids_host[i + run] == ids_host[i] + static_cast<std::int32_t>(run))
      ++run;
    if (hipMemcpyAsync(static_cast<std::uint8_t*>(gathered) + i * row_bytes,
                       static_cast<const std::uint8_t*>(head.data) +
                           static_cast<std::size_t>(ids_host[i]) * row_bytes,
                       run * row_bytes, hipMemcpyDeviceToDevice,
                       nullptr) != hipSuccess) {
      if (gathered != rows)
        (void)hipFree(gathered);
      return fail("draft extension row copy failed");
    }
    i += run;
  }
  if (q4k)
    QuantizeQ8_0ToQ4K(gathered, rows, static_cast<std::uint32_t>(count),
                      head.cols, nullptr);
  auto* tail = static_cast<std::uint8_t*>(rows) + rows_bytes - kTailMargin;
  const bool uploaded =
      hipMemsetAsync(tail, 0, kTailMargin, nullptr) == hipSuccess &&
      hipMemcpyAsync(ids, ids_host.data(), ids_bytes, hipMemcpyHostToDevice,
                     nullptr) == hipSuccess &&
      hipStreamSynchronize(nullptr) == hipSuccess;
  if (gathered != rows)
    (void)hipFree(gathered);
  if (!uploaded)
    return fail("draft extension upload failed");
  return true;
}

bool DeviceModel::KeepDraftSketch(const void* q4k, std::uint32_t rows,
                                  std::uint32_t cols, bool counters_too,
                                  DraftSketch* sketch, std::string* error_msg) {
  const auto fail = [&](const char* message) {
    if (error_msg != nullptr)
      *error_msg = message;
    return false;
  };
  // The one-row route's maximum and exit count, then one maximum per row of
  // the batched route.
  const auto counter_words =
      counters_too
          ? static_cast<std::size_t>(qwen4exp_mmq_q4_K_sketch_counters())
          : 0;
  const std::size_t groups = std::size_t{rows} * (cols / 32);
  void* storage = nullptr;
  if (!Keep(&storage, groups * (sizeof(DraftSketchGroup) + 1) +
                          std::size_t{rows} * sizeof(float) +
                          counter_words * sizeof(std::uint32_t)))
    return fail("device allocation failed for the draft head sketch");
  if (planned_)
    return true;
  auto* codes = static_cast<std::uint8_t*>(storage);
  auto* row_scales =
      reinterpret_cast<float*>(codes + groups * sizeof(DraftSketchGroup));
  auto* counters = reinterpret_cast<std::uint32_t*>(row_scales + rows);
  auto* scales = reinterpret_cast<std::uint8_t*>(counters + counter_words);
  SketchQ4K(q4k, codes, scales, row_scales, rows, cols, nullptr);
  if ((counters_too &&
       hipMemsetAsync(counters, 0, counter_words * sizeof(std::uint32_t),
                      nullptr) != hipSuccess) ||
      hipStreamSynchronize(nullptr) != hipSuccess)
    return fail("draft head sketch failed");
  *sketch = {codes, scales, row_scales, counters_too ? counters : nullptr};
  return true;
}

bool DeviceModel::SetDraftVocab(
    std::uint32_t prefix_rows, std::vector<std::int32_t> specials,
    std::vector<std::vector<std::int32_t>> extension, std::string* error_msg,
    bool skip_prefix_copy) {
  const auto fail = [&](const std::string& message) {
    if (error_msg != nullptr)
      *error_msg = message;
    return false;
  };
  const DeviceTensor& head = draft_source();
  if (head.empty() || head.rows == 0 || head.format_state != nullptr ||
      (draft_source_.empty() && output_bytes_ % head.rows != 0))
    return fail("draft vocabulary needs a row-addressable output head");
  if (prefix_rows == 0 || prefix_rows >= head.rows)
    return fail("draft vocabulary prefix must leave rows out");
  if (specials.size() >= draft_table_rows())
    return fail("draft table must leave rows after its special tokens");
  for (const auto id : specials) {
    if (id < static_cast<std::int32_t>(prefix_rows) ||
        static_cast<std::uint32_t>(id) >= head.rows)
      return fail("draft special tokens must lie above the prefix");
  }
  std::vector<std::int32_t> ids_host;
  std::vector<std::uint32_t> offsets{0};
  for (const auto& group : extension) {
    for (const auto id : group) {
      if (id < static_cast<std::int32_t>(prefix_rows) ||
          static_cast<std::uint32_t>(id) >= head.rows)
        return fail("draft extension tokens must lie above the prefix");
      ids_host.push_back(id);
    }
    offsets.push_back(static_cast<std::uint32_t>(ids_host.size()));
  }
  if (!ids_host.empty()) {
    // Extended tables score these rows in place (Executor::DraftTableLogits).
    // Like the prefix below, a Q8_0 head's rows are requantized to Q4_K:
    // half the bytes per draft step, and only acceptance can change.
    const std::size_t count = ids_host.size();
    const std::size_t row_bytes = output_row_bytes();
    const bool q4k = head.type == core::GgmlType::kQ8_0 && head.cols % 256 == 0;
    const std::size_t stored_row_bytes =
        q4k ? std::size_t{head.cols / 256} * 144 : row_bytes;
    const std::size_t rows_bytes = count * stored_row_bytes + kTailMargin;
    const std::size_t ids_bytes = count * sizeof(std::int32_t);
    void* rows = nullptr;
    void* ids = nullptr;
    if (!Keep(&rows, rows_bytes) || !Keep(&ids, ids_bytes))
      return fail("device allocation failed for the draft extension");
    draft_extension_.count = static_cast<std::uint32_t>(count);
    draft_extension_.type = q4k ? core::GgmlType::kQ4_K : head.type;
    draft_extension_.row_bytes = stored_row_bytes;
    if (!planned_ && !FillDraftExtension(ids_host, rows, ids, error_msg))
      return false;
    draft_extension_.rows = static_cast<std::uint8_t*>(rows);
    draft_extension_.ids = static_cast<const std::int32_t*>(ids);
  }
  draft_extension_.offsets = std::move(offsets);

  draft_output_ = head;
  draft_output_.rows = prefix_rows;
  if (head.type == core::GgmlType::kQ8_0 && head.cols % 256 == 0) {
    if (skip_prefix_copy) {
      // The MTP prefix will be shortlisted directly from head_sketch_ and
      // rescored against target_head(), so we omit the Q4_K prefix copy and
      // its 2.25-bit sketch. Keep only the extension sketch (and its tiny
      // counter words) when script extensions are present.
      if (head.cols <= 3072 && draft_extension_.count != 0) {
        const auto counter_words =
            static_cast<std::size_t>(qwen4exp_mmq_q4_K_sketch_counters());
        void* counters = nullptr;
        if (!Keep(&counters, counter_words * sizeof(std::uint32_t)))
          return fail("device allocation failed for draft extension counters");
        if (!planned_ &&
            (hipMemsetAsync(counters, 0, counter_words * sizeof(std::uint32_t),
                            nullptr) != hipSuccess ||
             hipStreamSynchronize(nullptr) != hipSuccess))
          return fail("draft extension counters failed");
        draft_sketch_.counters = static_cast<std::uint32_t*>(counters);
        if (!KeepDraftSketch(draft_extension_.rows, draft_extension_.count,
                             head.cols, false, &draft_extension_.sketch,
                             error_msg))
          return false;
      }
    } else {
      // Drafts read a Q4_K copy of the Q8_0 prefix: the head is the larger
      // part of each draft step's weight traffic, and its proposals are
      // verified, so this changes acceptance only. Each row of the copy is
      // the same at any batch width.
      const std::size_t bytes =
          std::size_t{prefix_rows} * (head.cols / 256) * 144;
      void* q4k = nullptr;
      if (!Keep(&q4k, bytes + kTailMargin))
        return fail("device allocation failed for the Q4_K draft head");
      if (!planned_) {
        QuantizeQ8_0ToQ4K(head.data, q4k, prefix_rows, head.cols, nullptr);
        if (hipMemsetAsync(static_cast<std::uint8_t*>(q4k) + bytes, 0,
                           kTailMargin, nullptr) != hipSuccess ||
            hipStreamSynchronize(nullptr) != hipSuccess)
          return fail("Q4_K draft head quantization failed");
      }
      draft_output_.data = q4k;
      draft_output_.type = core::GgmlType::kQ4_K;
      // Greedy drafts find their argmax candidates in a two-bit sketch of
      // these rows and rescore only those (Executor::DraftLogits), and so in
      // one of the extension's, which can hold half as many rows again.
      if (head.cols <= 3072 &&
          (!KeepDraftSketch(q4k, prefix_rows, head.cols, true, &draft_sketch_,
                            error_msg) ||
           (draft_extension_.count != 0 &&
            !KeepDraftSketch(draft_extension_.rows, draft_extension_.count,
                             head.cols, false, &draft_extension_.sketch,
                             error_msg))))
        return false;
    }
  }
  draft_specials_ = std::move(specials);
  return true;
}

bool DeviceModel::HeadSketchEligible(bool planar) const noexcept {
  if (tp_world_size_ != 1)
    return false;
  if (!planar && output_bf16_.empty())
    return false;
  const DeviceTensor& head = target_head();
  return qwen4exp_mmq_head_sketch_bytes(static_cast<int>(head.rows),
                                        static_cast<int>(head.cols)) != 0;
}

bool DeviceModel::Keep(void** pointer, std::size_t bytes) {
  if (planned_) {
    *pointer = &planned_storage;
  } else {
    if (hipMalloc(pointer, bytes) != hipSuccess)
      return false;
    allocations_.push_back(*pointer);
  }
  bytes_ += bytes;
  held_bytes_ += hip::DeviceHeapBytes(bytes);
  return true;
}

bool DeviceModel::PlanarHeadEligible(std::string* error_msg) const {
  const DeviceTensor& head = target_head();
  // Without the rows to look at, the kind of head and the GPU decide: the
  // published files of one kind all convert where the layout is supported.
  if (planned_)
    return !planned_tied_head_ && tp_world_size_ == 1 &&
           head.format_state == nullptr &&
           (head.type == core::GgmlType::kQ8_0 ||
            (head.type == core::GgmlType::kQ6_K &&
             qwen4exp_mmq_q6_Kp_supported(static_cast<int>(head.rows),
                                          static_cast<int>(head.cols)) != 0));
  if (!head_planar_ && !output_q6k_.empty())
    return head.format_state == nullptr && head.experts == 1 &&
           tp_world_size_ == 1 && head.data != token_embd_.data &&
           qwen4exp_mmq_q6_Kp_convertible(head.data,
                                          static_cast<int>(head.rows),
                                          static_cast<int>(head.cols)) != 0;
  // The executor's Q8_0 routes of the head (Executor::Dense, DenseBatch):
  // the ones that read the planar layout.
  if (head_planar_ || head.empty() || head.type != core::GgmlType::kQ8_0 ||
      head.format_state != nullptr || !output_q6k_.empty() ||
      head.f16_projection || head.c12 != nullptr || head.experts != 1 ||
      tp_world_size_ != 1 || head.data == token_embd_.data ||
      head.rows > (std::uint32_t{1} << 30))
    return false;
  const int status =
      qwen4exp_mmq_q8_0p_convertible(head.data, static_cast<int>(head.rows),
                                     static_cast<int>(head.cols), nullptr);
  if (status < 0 && error_msg != nullptr)
    *error_msg = "output head layout check failed";
  return status == 0;
}

bool DeviceModel::PrepareHead(bool planar, std::string* error_msg) {
  if (!planar) {
    if (output_bf16_.empty() || tp_world_size_ != 1)
      return true;
    if (!AddHeadSketch(error_msg))
      return false;
    head_screens_ = planned_ ? qwen4exp_mmq_head_sketch_bytes(
                                   static_cast<int>(output_bf16_.rows),
                                   static_cast<int>(output_bf16_.cols)) != 0
                             : head_sketch_ != nullptr;
    return true;
  }
  const DeviceTensor& head = target_head();
  if (!planned_ && (output_q6k_.empty() ? qwen4exp_mmq_q8_0p_convert
                                        : qwen4exp_mmq_q6_Kp_convert)(
                       head.data, static_cast<int>(head.rows),
                       static_cast<int>(head.cols), nullptr) != 0) {
    if (error_msg != nullptr)
      *error_msg = "output head layout conversion failed";
    return false;
  }
  head_planar_ = true;
  head_screens_ = true;
  return AddHeadSketch(error_msg);
}

bool DeviceModel::AddHeadSketch(std::string* error_msg) {
  const DeviceTensor& head = target_head();
  const int rows = static_cast<int>(head.rows);
  const int cols = static_cast<int>(head.cols);
  const std::size_t bytes = qwen4exp_mmq_head_sketch_bytes(rows, cols);
  if (bytes == 0)
    return true;
  void* sketch = nullptr;
  if (!Keep(&sketch, bytes)) {
    if (error_msg != nullptr)
      *error_msg = "device allocation failed for the output head sketch";
    return false;
  }
  const std::size_t mtp_table_bytes =
      !draft_output_.empty() ? qwen4exp_mmq_mtp_draft_table_bytes(
                                   static_cast<int>(draft_output_.rows), cols)
                             : 0;
  void* mtp_table = nullptr;
  if (mtp_table_bytes != 0 && !Keep(&mtp_table, mtp_table_bytes)) {
    if (error_msg != nullptr)
      *error_msg = "device allocation failed for the MTP draft shortlist table";
    return false;
  }
  head_sketched_ = planned_;
  if (planned_)
    return true;
  const auto build = !output_q6k_.empty()    ? qwen4exp_mmq_q6_Kp_head_sketch
                     : !output_bf16_.empty() ? qwen4exp_mmq_bf16_head_sketch
                                             : qwen4exp_mmq_q8_0p_head_sketch;
  const int status = build(head.data, rows, cols, sketch, nullptr);
  if (status < 0) {
    if (error_msg != nullptr)
      *error_msg = "output head sketch failed";
    return false;
  }
  if (status == 0) {
    head_sketch_ = sketch;
    head_sketched_ = true;
    if (mtp_table_bytes != 0) {
      if (qwen4exp_mmq_mtp_draft_table_build(
              sketch, rows, static_cast<int>(draft_output_.rows), cols,
              mtp_table, nullptr) != 0 ||
          hipStreamSynchronize(nullptr) != hipSuccess) {
        if (error_msg != nullptr)
          *error_msg = "MTP draft shortlist table build failed";
        return false;
      }
      mtp_draft_table_ = mtp_table;
    }
  } else if (output_q6k_.empty() && output_bf16_.empty() && head_planar_ &&
             draft_output_.data == output_.data) {
    // SetDraftVocab skipped the Q4_K prefix copy expecting head_sketch_ to
    // drive the MTP shortlist, and output_ was converted in place to planar
    // Q8_0p. Drop the prefix view so fallback drafts score the full planar
    // output_ head rather than treating planar bytes as raw Q8_0.
    draft_output_ = {};
  }
  return true;
}

bool DeviceModel::UseDraftSource(const DeviceTensor& head,
                                 std::string* error_msg) {
  TensorRef ref;
  ref.type = head.type;
  ref.cols = head.cols;
  const std::size_t row_bytes = ref.RowBytes();
  if (head.empty() || head.format_state != nullptr || row_bytes == 0 ||
      head.rows != output_.rows || head.cols != output_.cols ||
      head.experts != 1) {
    if (error_msg != nullptr)
      *error_msg = "draft source must be a GGUF matrix of the head's shape";
    return false;
  }
  draft_source_ = head;
  draft_source_bytes_ = row_bytes * head.rows;
  return true;
}

void WidenBF16(const std::uint16_t* src, float* dst,
               std::size_t count) noexcept {
  for (std::size_t i = 0; i < count; ++i) {
    const std::uint32_t bits = static_cast<std::uint32_t>(src[i]) << 16;
    std::memcpy(dst + i, &bits, sizeof(float));
  }
}

void DeviceModel::PlanHead(const ModelWeights& w, bool mtp) {
  // As Uploader::Model leaves them, without the rows.
  planned_tied_head_ =
      w.output.format_state == nullptr && w.output.data == w.token_embd.data;
  output_.data = &planned_storage;
  output_.format_state = w.output.format_state;
  output_.rows = static_cast<std::uint32_t>(w.output.rows);
  output_.cols = static_cast<std::uint32_t>(w.output.cols);
  output_.experts = 1;
  const bool q6k = !planned_tied_head_ && w.output.format_state == nullptr &&
                   w.output.type == core::GgmlType::kQ6_K;
  if (q6k) {
    output_q6k_ = output_;
    output_q6k_.type = core::GgmlType::kQ6_K;
  }
  if (!planned_tied_head_ && w.output.format_state == nullptr &&
      w.output.type == core::GgmlType::kBF16) {
    output_bf16_ = output_;
    output_bf16_.type = core::GgmlType::kBF16;
  }
  output_.type = q6k && !mtp ? core::GgmlType::kQ6_K : core::GgmlType::kQ8_0;
  TensorRef stored;
  stored.type = output_.type;
  stored.cols = output_.cols;
  output_bytes_ = stored.RowBytes() * output_.rows;
}

std::unique_ptr<DeviceModel> DeviceModel::Upload(
    const ModelWeights& w, const MtpWeights* mtp, qx::WeightSource& source,
    std::string* error_msg, const distributed::TpPartition* partition,
    const MeasuredFn& measured, RowUse row_use) {
  const auto trunk = source.Regions(false);
  std::vector<core::GgufMappedRegion> shards(trunk.begin(), trunk.end());
  const auto shard_count = static_cast<std::uint32_t>(shards.size());
  if (mtp != nullptr) {
    const auto extra = source.Regions(true);
    shards.insert(shards.end(), extra.begin(), extra.end());
  }
  return UploadShards(w, mtp, std::move(shards), shard_count, &source,
                      error_msg, partition, measured, row_use);
}

std::unique_ptr<DeviceModel> DeviceModel::Upload(
    const ModelWeights& w, const core::GgufReader& reader,
    const MtpWeights* mtp, const core::GgufReader* mtp_reader,
    std::string* error_msg, const distributed::TpPartition* partition) {
  const auto regions = reader.GetMappedRegions();
  std::vector<core::GgufMappedRegion> shards(regions.begin(), regions.end());
  const auto shard_count = static_cast<std::uint32_t>(shards.size());
  if (mtp != nullptr) {
    if (mtp_reader == nullptr) {
      if (error_msg)
        *error_msg = "MTP weights require their bound reader";
      return nullptr;
    }
    const auto extra = mtp_reader->GetMappedRegions();
    shards.insert(shards.end(), extra.begin(), extra.end());
  }
  return UploadShards(w, mtp, std::move(shards), shard_count, nullptr,
                      error_msg, partition, {}, RowUse::kBuiltinStages);
}

std::unique_ptr<DeviceModel> DeviceModel::UploadShards(
    const ModelWeights& w, const MtpWeights* mtp,
    std::vector<core::GgufMappedRegion> shards, std::uint32_t shard_count,
    qx::WeightSource* source, std::string* error_msg,
    const distributed::TpPartition* partition, const MeasuredFn& on_measured,
    RowUse row_use) {
  std::unique_ptr<DeviceModel> m(new DeviceModel());
  m->config_ = w.config;
  m->trunk_heads_ = MixerHeads::All(w.config);
  const bool split = partition != nullptr && partition->distributed();
  if (split) {
    std::string why;
    if (!SplitFits(w, *partition, &why)) {
      if (error_msg != nullptr)
        *error_msg = "TP split does not fit the model: " + why;
      return nullptr;
    }
    m->tp_rank_ = partition->rank;
    m->tp_world_size_ = partition->world_size;
    // Each rank keeps its heads of every trunk GDN and attention layer; the
    // draft block, which runs one short step at a time, stays whole.
    m->trunk_heads_.ssm_k /= partition->world_size;
    m->trunk_heads_.ssm_v /= partition->world_size;
    m->trunk_heads_.attn /= partition->world_size;
    m->trunk_heads_.attn_kv /= partition->world_size;
  }
  auto stager = hip::WeightUpload::Create(shards, error_msg);
  if (!stager) {
    return nullptr;
  }
  // Measure first: the placement is decided once, from the bytes this walk
  // will request of the device heap.
  std::uint64_t measured = 0;
  std::optional<hip::WeightAllocator> weights;
  {
    std::vector<Conversion> conversions;
    std::vector<void*> allocations;
    std::size_t bytes = 0;
    std::size_t max_half_cols = 1;
    std::size_t max_q8_cols = 32;
    Uploader measure{*stager, nullptr,       conversions, allocations,
                     bytes,   max_half_cols, max_q8_cols, error_msg};
    measure.source = source;
    measure.partition = split ? partition : nullptr;
    measure.config = &m->config_;
    measure.drop_half_rows = row_use == RowUse::kBuiltinStages;
    (void)measure.Model(w, mtp, shard_count, m->trunk_heads_);
    if (source != nullptr)
      source->UploadDone(true);
    if (!measure.ok) {
      return nullptr;
    }
    measured = measure.requested;
    weights.emplace(measured);
    if (on_measured) {
      // What the load is about to make, for whoever counts the memory: a
      // model of its own without any storage, never the one that loads.
      DeviceModel planned;
      planned.planned_ = true;
      planned.config_ = m->config_;
      planned.trunk_heads_ = m->trunk_heads_;
      planned.tp_rank_ = m->tp_rank_;
      planned.tp_world_size_ = m->tp_world_size_;
      planned.has_mtp_ = mtp != nullptr;
      planned.mtp_.heads = MixerHeads::All(w.config);
      planned.bytes_ = measure.requested - measure.released;
      const bool managed = weights->placement() == hip::Placement::kManaged;
      planned.held_bytes_ = managed ? measure.managed : measure.held;
      planned.planned_managed_bytes_ = managed ? measure.managed : 0;
      planned.max_half_cols_ = max_half_cols;
      planned.max_q8_cols_ = max_q8_cols;
      planned.PlanHead(w, mtp != nullptr);
      on_measured(planned);
    }
  }
  std::vector<Conversion> conversions;
  Uploader up{*stager,   &*weights,         conversions,     m->allocations_,
              m->bytes_, m->max_half_cols_, m->max_q8_cols_, error_msg};
  up.measured = measured;
  up.source = source;
  up.shards = shards;
  up.partition = split ? partition : nullptr;
  up.config = &m->config_;
  up.drop_half_rows = row_use == RowUse::kBuiltinStages;
  Uploaded uploaded = up.Model(w, mtp, shard_count, m->trunk_heads_);
  // The source hears of the walk's end only once its queued region reads
  // have landed, so it may free what they read into.
  bool finished = false;
  if (up.ok)
    finished = stager->Finish(error_msg);
  else if (source != nullptr)
    (void)stager->Finish(nullptr);
  if (source != nullptr)
    source->UploadDone(false);
  if (!up.ok || !finished) {
    return nullptr;
  }
  assert(up.requested == up.measured);
  [[maybe_unused]] const std::size_t kept = up.requested - up.released;
  m->token_embd_ = uploaded.token_embd;
  m->output_ = uploaded.output;
  m->output_q6k_ = uploaded.output_q6k;
  m->output_bf16_ = uploaded.output_bf16;
  // The head may be re-encoded at upload (CopyAsQ8_0); count device bytes.
  m->output_bytes_ = uploaded.output.type == w.output.type
                         ? w.output.SizeBytes()
                         : std::size_t{uploaded.output.rows} *
                               (uploaded.output.cols / 32) * 34;
  m->hc_head_ = uploaded.hc_head;
  m->layers_ = std::move(uploaded.layers);
  m->mtp_ = uploaded.mtp;
  m->has_mtp_ = mtp != nullptr;
  for (const auto& c : conversions) {
    if (c.expand_q8) {
      ExpandQ8_0(c.source, static_cast<float*>(c.destination), c.count,
                 nullptr);
    } else {
      NarrowActivations(static_cast<const float*>(c.source), c.destination,
                        false, c.count, nullptr);
    }
  }
  const auto status = hipDeviceSynchronize();
  if (status != hipSuccess) {
    if (error_msg != nullptr) {
      *error_msg =
          "weight conversion failed: " + std::string(hipGetErrorString(status));
    }
    return nullptr;
  }
  for (const auto& c : conversions) {
    std::erase(m->allocations_, c.source);
    (void)hipFree(c.source);
    m->bytes_ -= c.source_bytes + kTailMargin;
    if (weights->placement() == hip::Placement::kManaged)
      hip::UncountManaged(c.source_bytes + kTailMargin);
  }
  // The walk that measures counts every byte this one keeps.
  assert(kept == m->bytes_);
  m->held_bytes_ =
      weights->placement() == hip::Placement::kManaged ? up.managed : up.held;
  for (std::size_t i = 0; i < shards.size(); ++i) {
    bool duplicate = false;
    for (std::size_t j = 0; j < i; ++j) {
      if (shards[j].data == shards[i].data &&
          shards[j].size == shards[i].size) {
        duplicate = true;
        break;
      }
    }
    if (!duplicate)
      platform::ReleaseMappedPages(shards[i].data, shards[i].size);
  }
  return m;
}

}  // namespace gufo::models::qwen4exp::rocm
