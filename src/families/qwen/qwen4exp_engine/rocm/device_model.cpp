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
  bool drafter{false};
};

/// Existing formats keep their exact upstream Q8_0 conversion path.
[[nodiscard]] bool UsesExactQ8Conversion(core::GgmlType type) noexcept {
  using core::GgmlType;
  return type == GgmlType::kIQ4_NL || type == GgmlType::kQ5_K ||
         type == GgmlType::kQ6_K;
}

/// Dense formats without an exact legacy conversion use the generic
/// dequant/requant upload path.
[[nodiscard]] bool UsesGenericQ8Conversion(core::GgmlType type) noexcept {
  using core::GgmlType;
  return type == GgmlType::kQ4_K || type == GgmlType::kQ5_1 ||
         type == GgmlType::kIQ3_S || type == GgmlType::kIQ4_XS;
}

/// Routed expert formats the native MMQ tier decodes. Anything else (the
/// model file's Q6_K, for instance) must be re-encoded and cannot be streamed
/// straight from the cache.
[[nodiscard]] bool NativeExpertType(core::GgmlType type) noexcept {
  using core::GgmlType;
  switch (type) {
    case GgmlType::kQ4_K:
    case GgmlType::kQ5_K:
    case GgmlType::kQ5_1:
    case GgmlType::kQ8_0:
    case GgmlType::kIQ3_S:
    case GgmlType::kIQ4_XS:
    case GgmlType::kIQ4_NL:
      return true;
    default:
      return false;
  }
}

struct BlockQ5_1 {
  std::uint16_t d;
  std::uint16_t m;
  std::uint32_t qh;
  std::uint8_t qs[16];
};
static_assert(sizeof(BlockQ5_1) == 24);

void DequantizeQ5_1Row(const std::uint8_t* src, float* dst, std::size_t k) {
  for (std::size_t b = 0; b < k / 32; ++b) {
    BlockQ5_1 blk;
    std::memcpy(&blk, src + b * sizeof(BlockQ5_1), sizeof(BlockQ5_1));
    const float d = gufo::quant::Fp16ToFloat(blk.d);
    const float m = gufo::quant::Fp16ToFloat(blk.m);
    float* y = dst + b * 32;
    for (int j = 0; j < 16; ++j) {
      const int xh0 = ((blk.qh >> j) & 1U) << 4;
      const int xh1 = ((blk.qh >> (j + 16)) & 1U) << 4;
      y[j] = static_cast<float>((blk.qs[j] & 0x0F) | xh0) * d + m;
      y[j + 16] = static_cast<float>((blk.qs[j] >> 4) | xh1) * d + m;
    }
  }
}

void DequantizeDenseRow(const TensorRef& t, std::size_t row, float* out) {
  const std::uint8_t* src = t.Expert(0) + row * t.RowBytes();
  const std::size_t k = t.cols;
  switch (t.type) {
    case core::GgmlType::kQ4_K:
      gufo::quant::DequantizeQ4_K(src, out, k);
      break;
    case core::GgmlType::kQ5_K:
      gufo::quant::DequantizeQ5_K(src, out, k);
      break;
    case core::GgmlType::kQ6_K:
      gufo::quant::DequantizeQ6_K(src, out, k);
      break;
    case core::GgmlType::kQ5_1:
      DequantizeQ5_1Row(src, out, k);
      break;
    case core::GgmlType::kIQ3_S:
      gufo::quant::DequantizeIQ3_S(src, out, k);
      break;
    case core::GgmlType::kIQ4_XS:
      gufo::quant::DequantizeIQ4_XS(src, out, k);
      break;
    case core::GgmlType::kIQ4_NL:
      gufo::quant::DequantizeIQ4_NL(src, out, k);
      break;
    default:
      std::memset(out, 0, k * sizeof(float));
      break;
  }
}

void ConvertRowsToQ8_0(const TensorRef& t, std::uint8_t* dst, std::size_t r0,
                       std::size_t rows) {
  const std::size_t cols = t.cols;
  const std::size_t dst_row = cols / 32 * 34;
  std::vector<float> values(cols);
  for (std::size_t r = 0; r < rows; ++r) {
    DequantizeDenseRow(t, r0 + r, values.data());
    std::uint8_t* out = dst + r * dst_row;
    for (std::size_t b = 0; b < cols / 32; ++b) {
      const float* x = values.data() + b * 32;
      float amax = 0.0F;
      for (int i = 0; i < 32; ++i)
        amax = std::max(amax, std::fabs(x[i]));
      const auto scale = static_cast<_Float16>(amax / 127.0F);
      const float d = static_cast<float>(scale);
      const float inverse = d != 0.0F ? 1.0F / d : 0.0F;
      std::memcpy(out + b * 34, &scale, sizeof(scale));
      auto* q = reinterpret_cast<std::int8_t*>(out + b * 34 + 2);
      for (int i = 0; i < 32; ++i) {
        const float v = std::nearbyint(x[i] * inverse);
        q[i] = static_cast<std::int8_t>(std::clamp(v, -127.0F, 127.0F));
      }
    }
  }
}

/// The trunk and the optional MTP block as one traversal's output.
struct Uploaded {
  DeviceTensor token_embd;
  DeviceTensor output;
  DeviceTensor output_q6k;
  DeviceMixer hc_head;
  std::vector<DeviceLayer> layers;
  DeviceLayer mtp;
};

/// Walks the model's tensors in upload order. With `weights` null the walk
/// only measures: it sums the bytes every allocation would request and does
/// no device work, so the weight placement can be decided from the tensors.
struct Uploader {
  hip::WeightUpload* stager;
  const hip::WeightAllocator* weights;
  std::vector<Conversion>& conversions;
  std::vector<void*>& allocations;
  const std::vector<core::GgufMappedRegion>& shard_regions;
  std::size_t& bytes;
  std::size_t& backbone_bytes;
  std::size_t& draft_bytes;
  std::size_t& routed_expert_bytes;
  std::size_t& max_half_cols;
  std::size_t& max_q8_cols;
  std::string* error;
  bool ok{true};
  std::uint32_t shard_base{0};
  bool is_drafter{false};
  bool stream_experts{false};
  std::uint64_t requested{0};
  /// Uploads the tensors with format_state; null for a GGUF upload.
  qx::WeightSource* source{nullptr};
  /// Bytes the measuring walk requested: the whole upload.
  std::uint64_t measured{0};
  /// Mapped GGUF regions indexed by `shard_base + t.shard`.
  std::span<const core::GgufMappedRegion> shards{};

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

  void Account(std::size_t allocation_bytes, bool routed_expert = false) {
    bytes += allocation_bytes;
    if (is_drafter) {
      draft_bytes += allocation_bytes;
    } else if (routed_expert) {
      routed_expert_bytes += allocation_bytes;
    } else {
      backbone_bytes += allocation_bytes;
    }
  }

  void Unaccount(std::size_t allocation_bytes, bool drafter) {
    bytes -= allocation_bytes;
    if (drafter) {
      draft_bytes -= allocation_bytes;
    } else {
      backbone_bytes -= allocation_bytes;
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
        up.Account(size);
      }
      return true;
    }
    // The measuring walk copies nothing.
    [[nodiscard]] bool CopyFromRegion(std::uint32_t region,
                                      std::uint64_t offset, std::size_t size,
                                      void* device) override {
      return up.Measuring() || up.stager->Copy(up.shard_base + region, offset,
                                               size, device, up.error);
    }
    [[nodiscard]] bool Finish() override {
      return up.Measuring() || up.stager->Finish(up.error);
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
    return stager->Copy(shard_base + t.shard, t.file_offset, size, device,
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
    if (Measuring()) {
      return hipSuccess;
    }
    return weights->Allocate(pointer, size);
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
    return Copy(t);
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
    if (Measuring()) {
      return d;
    }
    allocations.push_back(ptr);
    Account(size + kTailMargin, t.experts > 1);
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
    if (t.type == core::GgmlType::kBF16 || t.type == core::GgmlType::kF16) {
      max_half_cols = std::max<std::size_t>(max_half_cols, t.cols);
    }
    if (t.type == core::GgmlType::kQ8_0 && t.experts == 1) {
      max_q8_cols = std::max<std::size_t>(max_q8_cols, t.cols);
    }
    return d;
  }

  DeviceTensor CopyConvertedAsQ8_0(const TensorRef& t) {
    DeviceTensor d;
    if (t.empty() || !ok)
      return d;
    if (!UsesGenericQ8Conversion(t.type) || t.cols % 32 != 0 ||
        t.experts != 1 || t.RowBytes() == 0 || t.format_state != nullptr) {
      Fail("tensor " + std::string(t.name) + " has an unsupported shape");
      return d;
    }
    const std::size_t dst_row = t.cols / 32 * 34;
    const std::size_t size = dst_row * t.rows;
    void* ptr = nullptr;
    if (Allocate(&ptr, size + kTailMargin) != hipSuccess) {
      FailAllocation(t.name, size + kTailMargin);
      return d;
    }
    d.data = ptr;
    d.type = core::GgmlType::kQ8_0;
    d.cols = static_cast<std::uint32_t>(t.cols);
    d.rows = static_cast<std::uint32_t>(t.rows);
    d.experts = 1;
    max_q8_cols = std::max<std::size_t>(max_q8_cols, t.cols);
    if (Measuring())
      return d;
    allocations.push_back(ptr);
    Account(size + kTailMargin);
    constexpr std::size_t kChunkRows = 16384;
    std::vector<std::uint8_t> host(kChunkRows * dst_row);
    const std::size_t workers =
        std::max<std::size_t>(1, std::thread::hardware_concurrency());
    for (std::size_t r0 = 0; r0 < t.rows; r0 += kChunkRows) {
      const std::size_t rows = std::min<std::size_t>(kChunkRows, t.rows - r0);
      const std::size_t per = (rows + workers - 1) / workers;
      std::vector<std::jthread> pool;
      for (std::size_t w = 0; w < workers && w * per < rows; ++w) {
        const std::size_t begin = w * per;
        const std::size_t count = std::min(per, rows - begin);
        pool.emplace_back([&, begin, count] {
          ConvertRowsToQ8_0(t, host.data() + begin * dst_row, r0 + begin,
                            count);
        });
      }
      pool.clear();
      if (hipMemcpy(static_cast<std::uint8_t*>(ptr) + r0 * dst_row, host.data(),
                    rows * dst_row, hipMemcpyHostToDevice) != hipSuccess) {
        Fail("upload failed for " + std::string(t.name));
        return d;
      }
    }
    (void)hipMemset(static_cast<std::uint8_t*>(ptr) + size, 0, kTailMargin);
    return d;
  }

  DeviceTensor CopyDense(const TensorRef& t, const qx::UploadHint& hint = {}) {
    if (t.empty() || !ok)
      return {};
    if (t.format_state != nullptr)
      return CopyFormat(t, hint);
    if (UsesExactQ8Conversion(t.type))
      return CopyAsQ8_0(t);
    if (UsesGenericQ8Conversion(t.type))
      return CopyConvertedAsQ8_0(t);
    return Copy(t);
  }

  /// Small convolution and inject matrices run as F32. F16 and BF16 sources
  /// widen exactly on the host; F32 uploads unchanged.
  DeviceTensor CopyAsF32(const TensorRef& t) {
    DeviceTensor d;
    if (t.empty() || !ok || RejectFormat(t))
      return d;
    if (t.type == core::GgmlType::kF32)
      return Copy(t);
    if ((t.type != core::GgmlType::kF16 && t.type != core::GgmlType::kBF16) ||
        t.experts != 1) {
      Fail("tensor " + std::string(t.name) + " has an unsupported format");
      return d;
    }
    const std::size_t count = t.cols * t.rows;
    const std::size_t size = count * sizeof(float);
    void* ptr = nullptr;
    if (Allocate(&ptr, size + kTailMargin) != hipSuccess) {
      FailAllocation(t.name, size + kTailMargin);
      return d;
    }
    d.data = ptr;
    d.type = core::GgmlType::kF32;
    d.cols = static_cast<std::uint32_t>(t.cols);
    d.rows = static_cast<std::uint32_t>(t.rows);
    d.experts = 1;
    if (Measuring())
      return d;
    allocations.push_back(ptr);
    Account(size + kTailMargin);
    std::vector<float> host(count);
    const auto* src = static_cast<const std::uint16_t*>(t.data);
    if (t.type == core::GgmlType::kF16) {
      for (std::size_t i = 0; i < count; ++i)
        host[i] = gufo::quant::Fp16ToFloat(src[i]);
    } else {
      WidenBF16(src, host.data(), count);
    }
    if (hipMemcpy(ptr, host.data(), size, hipMemcpyHostToDevice) !=
            hipSuccess ||
        hipMemset(static_cast<std::uint8_t*>(ptr) + size, 0, kTailMargin) !=
            hipSuccess) {
      Fail("upload failed for " + std::string(t.name));
      return d;
    }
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
    if (t.type == core::GgmlType::kF16)
      return CopyAsF32(t);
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
    if (Measuring()) {
      return {};
    }
    allocations.push_back(f32);
    Account(count * sizeof(float) + kTailMargin);
    conversions.push_back(
        {d.data, f32, count, true, t.SizeBytes(), is_drafter});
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
    if (Measuring()) {
      return d;
    }
    allocations.push_back(ptr);
    Account(size + kTailMargin, t.experts > 1);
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
    if (t.experts == 1) {
      max_q8_cols = std::max<std::size_t>(max_q8_cols, t.cols);
    }
    return d;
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
    void* ptr = nullptr;
    if (Allocate(&ptr, size + kTailMargin) != hipSuccess) {
      FailAllocation((*parts.begin())->name, size + kTailMargin);
      return d;
    }
    if (Measuring()) {
      return d;
    }
    allocations.push_back(ptr);
    bytes += size + kTailMargin;
    std::vector<_Float16> host(rows * cols);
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
      ReleaseTensorPages(*t);
      if (overflow != 0) {
        Fail(std::string(t->name) + ": " + std::to_string(overflow.load()) +
             " BF16 weights exceed the F16 range");
        return d;
      }
      offset += count;
    }
    if (hipMemcpy(ptr, host.data(), size, hipMemcpyHostToDevice) !=
            hipSuccess ||
        hipMemset(static_cast<std::uint8_t*>(ptr) + size, 0, kTailMargin) !=
            hipSuccess) {
      Fail("upload failed for " + std::string((*parts.begin())->name));
      return d;
    }
    d.data = ptr;
    d.type = core::GgmlType::kF16;
    d.cols = static_cast<std::uint32_t>(cols);
    d.rows = static_cast<std::uint32_t>(rows);
    d.f16_projection = true;
    max_half_cols = std::max<std::size_t>(max_half_cols, d.cols);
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
    Account(count * sizeof(float) + kTailMargin);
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
    const bool exact = UsesExactQ8Conversion(t.type);
    const bool converted = exact || UsesGenericQ8Conversion(t.type);
    // Each split half must land on a whole 32-element Q8_0 block. Validate
    // before conversion so an invalid geometry cannot allocate first.
    if (t.rows == 0 || (converted && t.cols % 64 != 0)) {
      Fail("MTP projection has an unsupported shape");
      return;
    }
    const auto combined = exact       ? CopyAsQ8_0(t)
                          : converted ? CopyConvertedAsQ8_0(t)
                                      : Copy(t);
    if (!ok || (!Measuring() && !stager->Finish(error))) {
      Fail("MTP projection upload failed");
      return;
    }
    // Measurement returns an empty DeviceTensor for exact conversions, so
    // derive the converted row size from the source tensor, not combined.
    const std::size_t full_row =
        converted ? static_cast<std::size_t>(t.cols / 32) * 34
                  : t.SizeBytes() / t.rows;
    const std::size_t row_bytes = full_row / 2;
    const std::size_t part_bytes = row_bytes * t.rows;
    const std::size_t combined_size =
        converted ? full_row * t.rows : t.SizeBytes();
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
      Account(part_bytes + kTailMargin);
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
    if (Measuring()) {
      return;
    }
    std::erase(allocations, combined.data);
    (void)hipFree(combined.data);
    Unaccount(combined_size + kTailMargin, is_drafter);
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
    // A Q5_K stack (the draft block's query, key and value rows of the
    // UD-Q4_K_XL file) is re-encoded as one Q8_0 tensor, which is what each
    // part takes on its own. Stacking them lets the draft block keep the
    // fused projection and its cache-only catch-up.
    const bool q5_stack = type == core::GgmlType::kQ5_K;
    for (const TensorRef* t : parts) {
      if (RejectFormat(*t))
        return d;
      if (t->empty() || t->type != type || t->cols != (*parts.begin())->cols ||
          (type != core::GgmlType::kF32 && type != core::GgmlType::kQ8_0 &&
           !q5_stack && !widen) ||
          (q5_stack && t->experts != 1)) {
        Fail(
            "stacked upload needs F32, BF16, Q8_0 or single-expert Q5_K "
            "tensors of one shape");
        return d;
      }
      rows += t->rows;
      size += widen      ? t->rows * t->cols * sizeof(float)
              : q5_stack ? t->rows * (t->cols / 32) * 34
                         : t->SizeBytes();
    }
    void* ptr = nullptr;
    if (Allocate(&ptr, size + kTailMargin) != hipSuccess) {
      Fail("stacked tensor allocation failed");
      return d;
    }
    if (!Measuring()) {
      allocations.push_back(ptr);
      Account(size + kTailMargin);
      std::size_t offset = 0;
      for (const TensorRef* t : parts) {
        if (q5_stack) {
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
    if ((type == core::GgmlType::kQ8_0 && !expand_q8) || q5_stack) {
      if (Measuring()) {
        return d;
      }
      (void)hipMemsetAsync(static_cast<std::uint8_t*>(ptr) + size, 0,
                           kTailMargin, nullptr);
      d.data = ptr;
      d.type = core::GgmlType::kQ8_0;
      d.cols = static_cast<std::uint32_t>((*parts.begin())->cols);
      d.rows = static_cast<std::uint32_t>(rows);
      max_q8_cols = std::max<std::size_t>(max_q8_cols, d.cols);
      return d;
    }
    void* f32 = ptr;
    std::size_t f32_bytes = size;
    if (type == core::GgmlType::kQ8_0) {
      const std::size_t elements = rows * (*parts.begin())->cols;
      f32_bytes = elements * sizeof(float);
      if (Allocate(&f32, f32_bytes + kTailMargin) != hipSuccess) {
        Fail("stacked tensor allocation failed");
        return d;
      }
      if (!Measuring()) {
        allocations.push_back(f32);
        Account(f32_bytes + kTailMargin);
        conversions.push_back({ptr, f32, elements, true, size, is_drafter});
      }
    }
    const std::size_t count = f32_bytes / sizeof(float);
    void* half = nullptr;
    if (Allocate(&half, count * sizeof(std::uint16_t) + kTailMargin) !=
        hipSuccess) {
      Fail("stacked tensor allocation failed");
      return d;
    }
    if (Measuring()) {
      return d;
    }
    allocations.push_back(half);
    Account(count * sizeof(std::uint16_t) + kTailMargin);
    // Keep the small F32 stacks until the disk pipeline drains. Converting
    // each router immediately would serialize every layer's uploads.
    conversions.push_back({f32, half, count, false, f32_bytes, is_drafter});
    (void)hipMemsetAsync(static_cast<std::uint8_t*>(half) + count * 2, 0,
                         kTailMargin, nullptr);
    d.data = half;
    d.type = core::GgmlType::kF16;
    d.cols = static_cast<std::uint32_t>((*parts.begin())->cols);
    d.rows = static_cast<std::uint32_t>(rows);
    max_half_cols = std::max<std::size_t>(max_half_cols, d.cols);
    return d;
  }

  DeviceMixer Mixer(const HcMixer& m) {
    // The fast mixer paths read Q8_0: the single-launch decode mixer
    // (FusedMixer) and the wide prefill route (W8A8 down, fused HC
    // projection). Q5_K / Q6_K (the model file's MTP block) and BF16
    // (llama.cpp's Q8_0 conversion keeps the mixers at BF16) are re-encoded to
    // it; otherwise they would run as separate kernels. CopyDense also covers
    // the dense I/K-quants PR 1 enables.
    const auto dense = [&](const TensorRef& t) {
      if (t.type == core::GgmlType::kBF16)
        return CopyAsQ8_0(t, /*bf16=*/true);
      return CopyDense(t);
    };
    return {Copy(m.norm), dense(m.down), dense(m.up), CopyF32(m.inject)};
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
    if (Halvable({&t}))
      return HalfProjection({&t});
    if (UsesExactQ8Conversion(t.type) || UsesGenericQ8Conversion(t.type))
      return CopyDense(t, hint);
    return Projection(t, hint);
  }

  DeviceLayer Layer(const LayerWeights& l, const MixerHeads& heads) {
    DeviceLayer d;
    d.linear = l.linear;
    d.heads = heads;
    d.hc_attn = Mixer(l.hc_attn);
    d.hc_ffn = Mixer(l.hc_ffn);
    // Projections of one input are stacked into one Q8_0 GEMV where the
    // quantization allows; otherwise they stay separate. Q5_K parts (the
    // UD-Q4_K_XL draft block) are re-encoded as one Q8_0 stack.
    const auto stackable = [](std::initializer_list<const TensorRef*> parts) {
      const core::GgmlType type = (*parts.begin())->type;
      if (type != core::GgmlType::kQ8_0 && type != core::GgmlType::kQ5_K) {
        return false;
      }
      for (const TensorRef* t : parts) {
        if (t->empty() || t->format_state != nullptr || t->type != type ||
            t->cols != (*parts.begin())->cols ||
            (type == core::GgmlType::kQ5_K && t->experts != 1)) {
          return false;
        }
      }
      return true;
    };
    if (l.linear && stackable({&l.ssm_qkv, &l.ssm_gate})) {
      d.ssm_in = Stack({&l.ssm_qkv, &l.ssm_gate});
    } else if (l.linear && Halvable({&l.ssm_qkv, &l.ssm_gate})) {
      d.ssm_in = HalfProjection({&l.ssm_qkv, &l.ssm_gate});
    } else {
      d.ssm_qkv = CopyDense(l.ssm_qkv);
      d.ssm_gate = CopyDense(l.ssm_gate);
    }
    d.ssm_conv1d = CopyAsF32(l.ssm_conv1d);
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
      d.attn_q = CopyDense(l.attn_q);
      d.attn_k = CopyDense(l.attn_k);
      d.attn_v = CopyDense(l.attn_v);
    }
    d.attn_out = DenseProjection(l.attn_out);
    d.attn_q_norm = Copy(l.attn_q_norm);
    d.attn_k_norm = Copy(l.attn_k_norm);
    d.indexer_q = CopyDense(l.indexer_q);
    d.indexer_k = CopyDense(l.indexer_k);
    d.indexer_q_norm = Copy(l.indexer_q_norm);
    d.indexer_k_norm = Copy(l.indexer_k_norm);
    d.ple_key = CopyDense(l.ple_key);
    d.ple_value = CopyDense(l.ple_value);
    d.ple_norm_key = Copy(l.ple_norm_key);
    d.ple_norm_query = Copy(l.ple_norm_query);
    d.ple_norm_conv = Copy(l.ple_norm_conv);
    d.ple_conv1d = CopyAsF32(l.ple_conv1d);
    d.router = Stack({&l.router, &l.shexp_gate_inp});
    if (stream_experts && !is_drafter && NativeExpertTypes(l)) {
      DeferExperts(l, d);
    } else {
      d.ffn_gate_exps = Projection(l.ffn_gate_exps);
      d.ffn_up_exps = Projection(l.ffn_up_exps);
      d.ffn_down_exps = Projection(l.ffn_down_exps);
    }
    constexpr qx::UploadHint kShared{.beside_routed_experts = true};
    d.shexp_gate = DenseProjection(l.shexp_gate, kShared);
    d.shexp_up = DenseProjection(l.shexp_up, kShared);
    d.shexp_down = DenseProjection(l.shexp_down, kShared);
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

  [[nodiscard]] bool NativeExpertTypes(const LayerWeights& l) const noexcept {
    return NativeExpertType(l.ffn_gate_exps.type) &&
           NativeExpertType(l.ffn_up_exps.type) &&
           NativeExpertType(l.ffn_down_exps.type);
  }

  void DeferExperts(const LayerWeights& l, DeviceLayer& d) {
    const std::array<const TensorRef*, 3> tensors{
        &l.ffn_gate_exps, &l.ffn_up_exps, &l.ffn_down_exps};
    std::array<DeviceTensor*, 3> weights_out{&d.ffn_gate_exps, &d.ffn_up_exps,
                                             &d.ffn_down_exps};
    for (std::size_t i = 0; i < tensors.size(); ++i) {
      const auto& tensor = *tensors[i];
      const std::size_t shard = shard_base + tensor.shard;
      if (tensor.empty() || tensor.format_state != nullptr ||
          tensor.shard == kHostShard || shard >= shard_regions.size() ||
          shard_regions[shard].source_path.empty() || tensor.experts == 0 ||
          tensor.SizeBytes() % tensor.experts != 0) {
        Fail("cannot address routed expert tensor " + std::string(tensor.name));
        return;
      }
      *weights_out[i] = {nullptr, tensor.type,
                         static_cast<std::uint32_t>(tensor.cols),
                         static_cast<std::uint32_t>(tensor.rows),
                         static_cast<std::uint32_t>(tensor.experts)};
      d.expert_sources[i] = {shard_regions[shard].source_path,
                             tensor.file_offset,
                             tensor.SizeBytes() / tensor.experts};
      if (!Measuring())
        routed_expert_bytes += tensor.SizeBytes() + kTailMargin;
    }
    d.experts_streamed = true;
  }

  Uploaded Model(const ModelWeights& w, const MtpWeights* mtp,
                 std::uint32_t trunk_shards, const MixerHeads& heads) {
    Uploaded u;
    u.token_embd = CopyDense(w.token_embd);
    const bool tied =
        w.output.format_state == nullptr && w.output.data == w.token_embd.data;
    u.output = tied                               ? u.token_embd
               : w.output.format_state == nullptr ? CopyDense(w.output)
                                                  : Projection(w.output);
    if (!tied && w.output.format_state == nullptr &&
        w.output.type == core::GgmlType::kQ6_K) {
      u.output_q6k = Copy(w.output);
    }
    u.hc_head = Mixer(w.hc_head);
    u.layers.reserve(w.layers.size());
    for (std::uint32_t il = 0; il < w.layers.size(); ++il) {
      auto layer = Layer(w.layers[il], heads);
      layer.layer_index = il;
      u.layers.push_back(std::move(layer));
      if (!ok) {
        return u;
      }
    }
    if (mtp != nullptr) {
      is_drafter = true;
      shard_base = trunk_shards;
      u.mtp = Layer(mtp->block, MixerHeads::All(w.config));
      u.mtp.layer_index = w.config.num_layers;
      shard_base = 0;
      is_drafter = false;
    }
    return u;
  }
};

}  // namespace

DeviceModel::~DeviceModel() {
  for (void* p : allocations_) {
    (void)hipFree(p);
  }
}

std::vector<gufo::storage::StreamedLayerSpec> DeviceModel::StreamedLayerSpecs()
    const {
  std::vector<gufo::storage::StreamedLayerSpec> specs;
  specs.reserve(layers_.size());
  for (const auto& layer : layers_) {
    specs.push_back({
        .layer_index = layer.layer_index,
        .num_experts = layer.ffn_gate_exps.experts,
        .experts_streamed = layer.experts_streamed,
        .expert_sources = layer.expert_sources,
    });
  }
  return specs;
}

bool DeviceModel::SetDraftVocab(std::uint32_t prefix_rows,
                                std::vector<std::int32_t> specials,
                                std::string* error_msg) {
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
  for (const auto id : specials) {
    if (id < static_cast<std::int32_t>(prefix_rows) ||
        static_cast<std::uint32_t>(id) >= head.rows)
      return fail("draft special tokens must lie above the prefix");
  }
  draft_output_ = head;
  draft_output_.rows = prefix_rows;
  if (head.type == core::GgmlType::kQ8_0 && head.cols % 256 == 0) {
    // Drafts read a Q4_K copy of the Q8_0 prefix: the head is the larger
    // part of each draft step's weight traffic, and its proposals are
    // verified, so this changes acceptance only. Each row of the copy is
    // the same at any batch width.
    const std::size_t bytes =
        std::size_t{prefix_rows} * (head.cols / 256) * 144;
    void* q4k = nullptr;
    if (hipMalloc(&q4k, bytes + kTailMargin) != hipSuccess)
      return fail("device allocation failed for the Q4_K draft head");
    allocations_.push_back(q4k);
    bytes_ += bytes + kTailMargin;
    draft_bytes_ += bytes + kTailMargin;
    QuantizeQ8_0ToQ4K(head.data, q4k, prefix_rows, head.cols, nullptr);
    if (hipMemsetAsync(static_cast<std::uint8_t*>(q4k) + bytes, 0, kTailMargin,
                       nullptr) != hipSuccess ||
        hipStreamSynchronize(nullptr) != hipSuccess)
      return fail("Q4_K draft head quantization failed");
    draft_output_.data = q4k;
    draft_output_.type = core::GgmlType::kQ4_K;
    // Greedy drafts find their argmax candidates in a two-bit sketch of
    // these rows and rescore only those (Executor::DraftLogits).
    if (head.cols <= 3072) {
      const std::size_t groups = std::size_t{prefix_rows} * (head.cols / 32);
      void* sketch = nullptr;
      const std::size_t sketch_bytes =
          groups * (sizeof(DraftSketchGroup) + 1) +
          std::size_t{prefix_rows} * sizeof(float) + 2 * sizeof(std::uint32_t);
      if (hipMalloc(&sketch, sketch_bytes) != hipSuccess)
        return fail("device allocation failed for the draft head sketch");
      allocations_.push_back(sketch);
      bytes_ += sketch_bytes;
      auto* codes = static_cast<std::uint8_t*>(sketch);
      auto* row_scales =
          reinterpret_cast<float*>(codes + groups * sizeof(DraftSketchGroup));
      auto* counters =
          reinterpret_cast<std::uint32_t*>(row_scales + prefix_rows);
      auto* scales = reinterpret_cast<std::uint8_t*>(counters + 2);
      SketchQ4K(q4k, codes, scales, row_scales, prefix_rows, head.cols,
                nullptr);
      if (hipMemsetAsync(counters, 0, 2 * sizeof(std::uint32_t), nullptr) !=
              hipSuccess ||
          hipStreamSynchronize(nullptr) != hipSuccess)
        return fail("draft head sketch failed");
      draft_sketch_ = {codes, scales, row_scales, counters};
    }
  }
  draft_specials_ = std::move(specials);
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

std::optional<DeviceTensor> DeviceModel::UploadDenseForTest(
    const TensorRef& tensor, std::string* error_msg) {
  if (tensor.empty())
    return std::nullopt;
  std::vector<Conversion> conversions;
  std::vector<void*> allocations;
  std::vector<core::GgufMappedRegion> shard_regions;
  std::size_t bytes = 0;
  std::size_t backbone = 0;
  std::size_t draft = 0;
  std::size_t routed = 0;
  std::size_t max_half = 1;
  std::size_t max_q8 = 32;
  const hip::WeightAllocator weights(tensor.SizeBytes() * 4 + 4096);
  Uploader uploader{nullptr,       &weights, conversions, allocations,
                    shard_regions, bytes,    backbone,    draft,
                    routed,        max_half, max_q8,      error_msg};
  DeviceTensor uploaded = uploader.CopyDense(tensor);
  if (!uploader.ok || uploaded.empty())
    return std::nullopt;
  return uploaded;
}

std::optional<std::array<std::uint64_t, 2>>
DeviceModel::SplitMtpProjectionBytesForTest(const TensorRef& tensor,
                                            std::string* error_msg) {
  if (tensor.empty())
    return std::nullopt;
  const auto release = [](std::vector<void*>& allocations) {
    for (void* pointer : allocations)
      (void)hipFree(pointer);
    allocations.clear();
  };
  std::uint64_t measured = 0;
  {
    std::vector<Conversion> conversions;
    std::vector<void*> allocations;
    std::vector<core::GgufMappedRegion> shard_regions;
    std::size_t bytes = 0;
    std::size_t backbone = 0;
    std::size_t draft = 0;
    std::size_t routed = 0;
    std::size_t max_half = 1;
    std::size_t max_q8 = 32;
    Uploader measure{nullptr,       nullptr,  conversions, allocations,
                     shard_regions, bytes,    backbone,    draft,
                     routed,        max_half, max_q8,      error_msg};
    DeviceTensor embedding;
    DeviceTensor hidden;
    measure.SplitMtpProjection(tensor, embedding, hidden);
    if (!measure.ok) {
      release(allocations);
      return std::nullopt;
    }
    measured = measure.requested;
    release(allocations);
  }
  std::vector<Conversion> conversions;
  std::vector<void*> allocations;
  std::vector<core::GgufMappedRegion> shard_regions;
  std::size_t bytes = 0;
  std::size_t backbone = 0;
  std::size_t draft = 0;
  std::size_t routed = 0;
  std::size_t max_half = 1;
  std::size_t max_q8 = 32;
  auto stager = hip::WeightUpload::Create(
      std::span<const core::GgufMappedRegion>{}, error_msg);
  if (!stager) {
    release(allocations);
    return std::nullopt;
  }
  const hip::WeightAllocator weights(measured + 4096);
  Uploader upload{stager.get(),  &weights, conversions, allocations,
                  shard_regions, bytes,    backbone,    draft,
                  routed,        max_half, max_q8,      error_msg};
  DeviceTensor embedding;
  DeviceTensor hidden;
  upload.SplitMtpProjection(tensor, embedding, hidden);
  const std::uint64_t requested = upload.requested;
  const bool ok = upload.ok;
  if (!ok)
    (void)stager->Finish(nullptr);
  release(allocations);
  if (!ok)
    return std::nullopt;
  return std::array<std::uint64_t, 2>{measured, requested};
}

std::unique_ptr<DeviceModel> DeviceModel::Upload(const ModelWeights& w,
                                                 const MtpWeights* mtp,
                                                 qx::WeightSource& source,
                                                 std::string* error_msg,
                                                 bool stream_experts) {
  const auto trunk = source.Regions(false);
  std::vector<core::GgufMappedRegion> shards(trunk.begin(), trunk.end());
  const auto shard_count = static_cast<std::uint32_t>(shards.size());
  if (mtp != nullptr) {
    const auto extra = source.Regions(true);
    shards.insert(shards.end(), extra.begin(), extra.end());
  }
  return UploadShards(w, mtp, std::move(shards), shard_count, &source,
                      error_msg, stream_experts);
}

std::unique_ptr<DeviceModel> DeviceModel::Upload(
    const ModelWeights& w, const core::GgufReader& reader,
    const MtpWeights* mtp, const core::GgufReader* mtp_reader,
    std::string* error_msg, bool stream_experts) {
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
                      error_msg, stream_experts);
}

std::unique_ptr<DeviceModel> DeviceModel::UploadShards(
    const ModelWeights& w, const MtpWeights* mtp,
    std::vector<core::GgufMappedRegion> shards, std::uint32_t shard_count,
    qx::WeightSource* source, std::string* error_msg, bool stream_experts) {
  std::unique_ptr<DeviceModel> m(new DeviceModel());
  m->config_ = w.config;
  m->trunk_heads_ = MixerHeads::All(w.config);
  auto stager = hip::WeightUpload::Create(shards, error_msg);
  if (!stager) {
    return nullptr;
  }
  // Measure first: the placement is decided once, from the bytes this walk
  // will request of the device heap.
  std::uint64_t measured = 0;
  {
    std::vector<Conversion> conversions;
    std::vector<void*> allocations;
    std::size_t bytes = 0;
    std::size_t backbone_bytes = 0;
    std::size_t draft_bytes = 0;
    std::size_t routed_expert_bytes = 0;
    std::size_t max_half_cols = 1;
    std::size_t max_q8_cols = 32;
    Uploader measure{stager.get(),   nullptr,     conversions,
                     allocations,    shards,      bytes,
                     backbone_bytes, draft_bytes, routed_expert_bytes,
                     max_half_cols,  max_q8_cols, error_msg};
    measure.stream_experts = stream_experts;
    measure.source = source;
    (void)measure.Model(w, mtp, shard_count, m->trunk_heads_);
    if (source != nullptr)
      source->UploadDone(true);
    if (!measure.ok) {
      return nullptr;
    }
    measured = measure.requested;
  }
  const hip::WeightAllocator weights(measured);
  std::vector<Conversion> conversions;
  Uploader up{stager.get(),       &weights,        conversions,
              m->allocations_,    shards,          m->bytes_,
              m->backbone_bytes_, m->draft_bytes_, m->routed_expert_bytes_,
              m->max_half_cols_,  m->max_q8_cols_, error_msg};
  up.measured = measured;
  up.stream_experts = stream_experts;
  up.source = source;
  up.shards = shards;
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
  assert(up.requested == measured);
  m->token_embd_ = uploaded.token_embd;
  m->output_ = uploaded.output;
  m->output_q6k_ = uploaded.output_q6k;
  // The head may be re-encoded at upload (CopyAsQ8_0/CopyDense); count the
  // device bytes when its type changed.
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
    const std::size_t released = c.source_bytes + kTailMargin;
    m->bytes_ -= released;
    if (c.drafter) {
      m->draft_bytes_ -= released;
    } else {
      m->backbone_bytes_ -= released;
    }
  }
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
