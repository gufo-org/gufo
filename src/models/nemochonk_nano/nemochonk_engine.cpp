#include "src/models/nemochonk_nano/nemochonk_engine.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <functional>
#include <gufo/ext/experimental/buffer_sink.hpp>
#include <gufo/ext/experimental/device_error.hpp>
#include <gufo/ext/experimental/expert_stream.hpp>
#include <gufo/ext/experimental/host_allocations.hpp>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <gufo/ext/experimental/state_memory.hpp>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/host.hpp>
#include <gufo/ext/platform/prefault.hpp>
#include <gufo/ext/sampling.hpp>
#include <iterator>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <utility>

#include "src/models/nemochonk_nano/hip/nemochonk_mega_batch.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_mega_gdp.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_mega_misc.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_mega_spec.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_prefetch.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_prefill.hpp"
#include "src/models/nemochonk_nano/nemochonk_lora.hpp"
#include "src/models/nemochonk_nano/nemochonk_lora_kernel.hpp"
#include "src/models/nemochonk_nano/nemochonk_weights.hpp"

namespace gufo::models::nemochonk {

namespace {

/// HIP failures are DeviceErrors: the host tells a lost device from a
/// failed request.
void Check(hipError_t e, const char* what);

/// Waits for an event of a prompt pass asleep: HIP's own waits spin a core
/// for the whole pass.
void SleepUntil(hipEvent_t ev, const char* what) {
  hipError_t status;
  while ((status = hipEventQuery(ev)) == hipErrorNotReady)
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  Check(status, what);
}

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess)
    throw hip::DeviceError(
        std::string("nemochonk: ") + what + ": " + hipGetErrorString(e),
        hip::IsDeviceLoss(e));
}

constexpr std::size_t kAlign = 256;
/// Memory the resident model must leave for sessions, the narrow prompt
/// scratch and transient peaks; below it, Load streams the routed experts.
constexpr std::uint64_t kResidentReserveBytes = std::uint64_t{4} << 30;
/// Room for what a resident Load allocates besides the weights, whatever the
/// context: 2.2 to 2.5 GiB, mostly prompt and decode scratch.
constexpr std::uint64_t kResidentScratchBytes = std::uint64_t{5} << 29;
std::size_t Up(std::size_t n) {
  return (n + kAlign - 1) / kAlign * kAlign;
}

/// Row strides of the matrix inputs (xa, xs, xf; hid; the normed latent):
/// padded off multiples of 256 floats, so the rows of a GEMM tile do not
/// share cache sets and DRAM channels.
constexpr int kLdE = hipk::ActStride(Config::kEmbd);
constexpr int kLdU = kLdE;  // mixer/FFN updates and the MTP residual
constexpr int kLdHid = hipk::ActStride(Config::kDenseFf);
constexpr int kLdLat = hipk::ActStride(Config::kLatent);
constexpr int kLdQ = hipk::ActStride(Config::kQ);           // attention o
constexpr int kLdGdp = hipk::ActStride(Config::kGdpInner);  // GDP o

// Weight prefetches of a narrow pass (hipk::Prefetch): the head of the next
// block's input projection (or of an attention's output) and of what follows
// a GDP mixer. 3.5 to 6 MiB and 4 to 16 MiB measured the same.
constexpr std::size_t kPrefetchInputBytes = std::size_t{4} << 20;
constexpr std::size_t kPrefetchTailBytes = std::size_t{8} << 20;

void AddHead(hipk::PrefetchRanges& p, const hipk::QuantMatrix& w,
             std::size_t bytes) {
  if (w.is_q6) {
    p.data[p.n] = w.q6.ql;
    p.bytes[p.n++] = std::min(bytes, static_cast<std::size_t>(w.q6.n) *
                                         static_cast<std::size_t>(w.q6.ld_ql));
    return;
  }
  p.data[p.n] = w.q8.qs;
  p.bytes[p.n++] = std::min(bytes, static_cast<std::size_t>(w.q8.n) *
                                       static_cast<std::size_t>(w.q8.ldq));
}

/// Activations of the prompt passes' matrix-core kernels.
constexpr hipk::ActPrecision kPrefillPrecision = hipk::ActPrecision::kF16;
/// Q and P of the prompt passes' attention.
constexpr hipk::ActPrecision kAttentionPrecision = hipk::ActPrecision::kF16;

/// One GDP block's recurrent state followed by its conv history.
constexpr std::size_t kGdpStateFloats =
    static_cast<std::size_t>(Config::kGdpHeads) * Config::kGdpValue *
    Config::kGdpKey;
constexpr std::size_t kGdpConvFloats =
    static_cast<std::size_t>(Config::kGdpConv - 1) * Config::kGdpChannels;

/// The rows a verification records (hipk::GdpRowLog), for every GDP block:
/// two logs of kLogRows rows, block after block.
constexpr std::size_t kLogRows = Engine::kMaxBatchRows;
constexpr std::size_t kLogFloats =
    kLogRows * (hipk::kGdpLogProj + hipk::kGdpLogConv + hipk::kGdpLogDelta +
                hipk::kGdpLogG);
constexpr std::size_t kLogStride = 2 * kLogFloats;

// Where the indexer selects from the keys above a sampled threshold instead of
// from a stored score of every key; both pick the same keys. A prompt pass
// gains from this position on.
constexpr int kFilterPromptFrom = 49152;
// A decode pass gains from three rows on: with one or two, storing and reading
// back every score costs less than sampling the keys first (whole passes at
// 66,000 and 131,000 tokens).
constexpr bool FilterDecode(std::size_t p0, int rows) {
  return p0 >= 65536 && rows > 2 && rows <= 8;
}

/// Rows row0.. of GDP block `ordinal` in log `side`.
hipk::GdpRowLog RowLog(float* logs, int ordinal, int side, int row0 = 0) {
  const auto r = static_cast<std::size_t>(row0);
  float* p = logs + static_cast<std::size_t>(ordinal) * kLogStride +
             static_cast<std::size_t>(side) * kLogFloats;
  hipk::GdpRowLog log;
  log.proj = p + r * hipk::kGdpLogProj;
  p += kLogRows * hipk::kGdpLogProj;
  log.conv = p + r * hipk::kGdpLogConv;
  p += kLogRows * hipk::kGdpLogConv;
  log.delta = p + r * hipk::kGdpLogDelta;
  p += kLogRows * hipk::kGdpLogDelta;
  log.g = p + r * hipk::kGdpLogG;
  return log;
}

/// GdpReplay::path of the first rows of a chain.
constexpr std::uint64_t kChainPath = 0xFEDCBA9876543210u;
static_assert(Engine::kMaxCopyRows <= 16 &&
              Engine::kMaxCopyRows <= Engine::kMaxBatchRows);

/// `replay` (of the first GDP block) for block `ordinal`.
hipk::GdpReplay ReplayOf(hipk::GdpReplay replay, int ordinal) {
  if (replay.n > 0) {
    const std::size_t off = static_cast<std::size_t>(ordinal) * kLogStride;
    replay.log.proj += off;
    replay.log.conv += off;
    replay.log.delta += off;
    replay.log.g += off;
  }
  return replay;
}

// Draft helpers use layer -1. They must never address a trunk site.
constexpr std::uint32_t BlockSite(int layer, LoraSlot slot) {
  return layer < 0 ? UINT32_MAX
                   : LoraSite(static_cast<std::uint32_t>(layer), slot);
}

void GemvQuant(hipStream_t st, const hipk::QuantMatrix& w, const float* x,
               int ldx, float* y, int ldy, int rows, hipk::Epilogue ep) {
  if (w.is_q6)
    hipk::GemvQ6(st, w.q6, x, ldx, y, ldy, rows, ep);
  else
    hipk::GemvQ8(st, w.q8, x, ldx, y, ldy, rows, ep);
}

void GemmQuant(hipStream_t st, const hipk::QuantMatrix& w, const float* x,
               int ldx, float* y, int ldy, int rows, hipk::Epilogue ep,
               hipk::ActPrecision p = hipk::ActPrecision::kF16) {
  if (w.is_q6)
    hipk::GemmQ6(st, w.q6, x, ldx, y, ldy, rows, ep, p);
  else
    hipk::GemmQ8(st, w.q8, x, ldx, y, ldy, rows, ep, p);
}

void GemmQuant(hipStream_t st, const hipk::QuantMatrix& w, const _Float16* x,
               int ldx, float* y, int ldy, int rows, hipk::Epilogue ep) {
  if (w.is_q6)
    hipk::GemmQ6(st, w.q6, x, ldx, y, ldy, rows, ep);
  else
    hipk::GemmQ8(st, w.q8, x, ldx, y, ldy, rows, ep);
}

void GemmQuant(hipStream_t st, const hipk::QuantMatrix& w, const float* x,
               int ldx, _Float16* y, int ldy, int rows) {
  if (w.is_q6)
    hipk::GemmQ6(st, w.q6, x, ldx, y, ldy, rows);
  else
    hipk::GemmQ8(st, w.q8, x, ldx, y, ldy, rows);
}

void GemmQuant(hipStream_t st, const hipk::QuantMatrix& w, const _Float16* x,
               int ldx, _Float16* y, int ldy, int rows, hipk::Epilogue ep) {
  if (w.is_q6)
    hipk::GemmQ6(st, w.q6, x, ldx, y, ldy, rows, ep);
  else
    hipk::GemmQ8(st, w.q8, x, ldx, y, ldy, rows, ep);
}

void GemmQuantGdpConv(hipStream_t st, const hipk::QuantMatrix& w,
                      const float* x, int ldx, float* proj, int ldp,
                      const float* conv_w, float* hist, float* conv_out,
                      int channels, int norm_channels, int rows,
                      const hipk::RowCaptures* cap = nullptr) {
  if (w.is_q6)
    hipk::GemmQ6GdpConv(st, w.q6, x, ldx, proj, ldp, conv_w, hist, conv_out,
                        channels, norm_channels, rows, cap);
  else
    hipk::GemmQ8GdpConv(st, w.q8, x, ldx, proj, ldp, conv_w, hist, conv_out,
                        channels, norm_channels, rows, cap);
}

void GemmQuantGdpConv(hipStream_t st, const hipk::QuantMatrix& w,
                      const _Float16* x, int ldx, float* proj, int ldp,
                      const float* conv_w, float* hist, float* conv_out,
                      int channels, int norm_channels, int rows,
                      const hipk::RowCaptures* cap = nullptr) {
  if (w.is_q6)
    hipk::GemmQ6GdpConv(st, w.q6, x, ldx, proj, ldp, conv_w, hist, conv_out,
                        channels, norm_channels, rows, cap);
  else
    hipk::GemmQ8GdpConv(st, w.q8, x, ldx, proj, ldp, conv_w, hist, conv_out,
                        channels, norm_channels, rows, cap);
}

void EmbedQuant(hipStream_t st, const hipk::QuantMatrix& w,
                const std::int32_t* ids, int rows, float* streams,
                int copies = 3) {
  if (w.is_q6)
    hipk::EmbedQ6(st, w.q6, ids, rows, streams, copies);
  else
    hipk::EmbedQ8(st, w.q8, ids, rows, streams, copies);
}

void MtpInputQuant(hipStream_t st, const hipk::QuantMatrix& w,
                   const std::int32_t* ids, int rows, float* emb,
                   const float* h, const float* enorm, const float* hnorm,
                   float* hid, int ld_hid, float eps,
                   const hipk::MtpIds& args = {}) {
  if (w.is_q6)
    hipk::MtpInputQ6(st, w.q6.ql, w.q6.qh, w.q6.scales, w.q6.d, w.q6.k,
                     w.q6.ld_ql, ids, rows, emb, h, enorm, hnorm, hid, ld_hid,
                     eps, args);
  else
    hipk::MtpInput(st, w.q8.qs, w.q8.d, w.q8.k, w.q8.ldq, ids, rows, emb, h,
                   enorm, hnorm, hid, ld_hid, eps, args);
}

/// A prompt pass's relu2 FFN pair on F16 x: up writes hid as F16, which the
/// down GEMM rounds its input to anyway (the same values, half the hid
/// traffic, and the down's 192-token F16-x tile).
void UpDownF16(hipStream_t st, const hipk::QuantMatrix& up,
               const hipk::QuantMatrix& down, const float* x, float* hid,
               float* y, int rows) {
  _Float16* h16 = reinterpret_cast<_Float16*>(hid);
  GemmQuant(st, up, reinterpret_cast<const _Float16*>(x), kLdE, h16, kLdHid,
            rows, hipk::Epilogue::kRelu2);
  GemmQuant(st, down, h16, kLdHid, y, kLdU, rows, hipk::Epilogue::kStore);
}

std::size_t Q8Bytes(std::size_t n, std::size_t k) {
  const std::size_t ldq =
      static_cast<std::size_t>(hipk::Q8RowStride(static_cast<int>(k)));
  return Up(n * ldq) + Up(n * k / 32 * sizeof(__half));
}

std::size_t Q6Bytes(std::size_t n, std::size_t k) {
  const std::size_t ld_ql =
      static_cast<std::size_t>(hipk::Q6RowStride(static_cast<int>(k)));
  return Up(n * ld_ql) + Up(n * hipk::Q6QhStride(static_cast<int>(k))) +
         Up(n * hipk::Q6ScStride(static_cast<int>(k))) +
         Up(n * (k / 256) * sizeof(__half));
}

/// The device layout of the weights: sizes first (to place them once with
/// hip::WeightAllocator), then the upload that fills them.
/// Blocks a repacked MXFP4 tensor (k, n, experts) occupies (Mxfp4Blocks).
/// Blocks a repack of `t` stores (paired: exactly its blocks).
std::size_t Mxfp4Stored(Tensor t, bool pairs) {
  if (pairs)
    return t->size_bytes / 17;
  const std::size_t kb = t->dimensions[0] / 32, n = t->dimensions[1];
  return hipk::Mxfp4Blocks(t->size_bytes / 17 / (n * kb), n, kb);
}

class WeightLoader {
public:
  WeightLoader(const core::GgufReader& reader, hipStream_t s)
      : reader_(reader), s_(s) {}

  // ---- planning ----
  /// The matrix has its shape, and in place of its parts an address nobody may
  /// read (Engine::TakeBuffers asks which matrices there are).
  hipk::Q8Matrix PlanQ8(std::size_t n, std::size_t k) {
    static constexpr std::int8_t kPlanned{};
    static const __half kPlannedD{};
    total_ += Q8Bytes(n, k);
    hipk::Q8Matrix m;
    m.n = static_cast<int>(n);
    m.k = static_cast<int>(k);
    m.ldq = hipk::Q8RowStride(m.k);
    m.qs = &kPlanned;
    m.d = &kPlannedD;
    return m;
  }
  hipk::Q6Matrix PlanQ6(std::size_t n, std::size_t k) {
    static constexpr std::uint8_t kPlannedQ6{};
    static constexpr std::int8_t kPlannedSc{};
    static const __half kPlannedD{};
    total_ += Q6Bytes(n, k);
    hipk::Q6Matrix m;
    m.n = static_cast<int>(n);
    m.k = static_cast<int>(k);
    m.ld_ql = hipk::Q6RowStride(m.k);
    m.ql = &kPlannedQ6;
    m.qh = &kPlannedQ6;
    m.scales = &kPlannedSc;
    m.d = &kPlannedD;
    return m;
  }
  hipk::QuantMatrix PlanQuant(std::size_t n, std::size_t k,
                              core::GgmlType type) {
    if (type == core::GgmlType::kQ6_K)
      return {{}, PlanQ6(n, k), true};
    return {PlanQ8(n, k), {}, false};
  }
  hipk::QuantMatrix PlanQuant(Tensor t) {
    return PlanQuant(t->ElementCount() / t->dimensions[0], t->dimensions[0],
                     t->type);
  }
  void PlanBytes(std::size_t bytes) { total_ += Up(bytes); }
  [[nodiscard]] std::size_t total() const { return total_; }

  void Begin(void* arena) {
    base_ = static_cast<std::uint8_t*>(arena);
    used_ = 0;
    std::string error;
    upload_ = hip::WeightUpload::Create(reader_.GetMappedRegions(), &error);
    if (!upload_)
      throw std::runtime_error("nemochonk: weight upload: " + error);
    Check(hip::AllocateDevice(&staging_, kStaging), "staging buffer");
    Check(hipMalloc(&flag_, sizeof(int)), "flag");
  }

  void* Take(std::size_t bytes) {
    void* p = base_ + used_;
    used_ += Up(bytes);
    if (used_ > total_)
      throw std::logic_error("nemochonk: weight arena overflow");
    return p;
  }

  /// A Q8 matrix of `n` rows of `k` whose parts are filled by AddQ8Rows.
  hipk::Q8Matrix NewQ8(int n, int k) {
    hipk::Q8Matrix m;
    m.n = n;
    m.k = k;
    m.ldq = hipk::Q8RowStride(k);
    m.qs = static_cast<std::int8_t*>(Take(static_cast<std::size_t>(n) * m.ldq));
    m.d = static_cast<__half*>(
        Take(static_cast<std::size_t>(n) * k / 32 * sizeof(__half)));
    return m;
  }
  /// Rows [row0, row0 + rows of t) of `m` from Q8_0 tensor `t`.
  void AddQ8Rows(const hipk::Q8Matrix& m, int row0, Tensor t) {
    const std::size_t blocks = t->size_bytes / 34;
    auto* qs =
        const_cast<std::int8_t*>(m.qs) + static_cast<std::size_t>(row0) * m.ldq;
    auto* d =
        const_cast<__half*>(m.d) + static_cast<std::size_t>(row0) * m.k / 32;
    const int k = m.k, ldq = m.ldq;
    Stage(t, [=, this](const void* raw) {
      hipk::RepackQ8(s_, raw, qs, d, blocks, k, ldq);
    });
  }
  hipk::Q8Matrix Q8(Tensor t) {
    const int k = static_cast<int>(t->dimensions[0]);
    const int n = static_cast<int>(t->ElementCount() / t->dimensions[0]);
    auto m = NewQ8(n, k);
    AddQ8Rows(m, 0, t);
    return m;
  }
  /// A Q6_K matrix of `n` rows of `k` whose parts are filled by AddQ6Rows.
  hipk::Q6Matrix NewQ6(int n, int k) {
    hipk::Q6Matrix m;
    m.n = n;
    m.k = k;
    m.ld_ql = hipk::Q6RowStride(k);
    const auto rn = static_cast<std::size_t>(n);
    m.ql = static_cast<std::uint8_t*>(Take(rn * m.ld_ql));
    m.qh = static_cast<std::uint8_t*>(
        Take(rn * hipk::Q6QhStride(static_cast<int>(k))));
    m.scales = static_cast<std::int8_t*>(
        Take(rn * hipk::Q6ScStride(static_cast<int>(k))));
    m.d = static_cast<__half*>(Take(rn * (k / 256) * sizeof(__half)));
    return m;
  }
  /// Rows [row0, row0 + rows of t) of `m` from Q6_K tensor `t`.
  void AddQ6Rows(const hipk::Q6Matrix& m, int row0, Tensor t) {
    const std::size_t blocks = t->size_bytes / 210;
    const auto r = static_cast<std::size_t>(row0);
    auto* ql = const_cast<std::uint8_t*>(m.ql) + r * m.ld_ql;
    auto* qh = const_cast<std::uint8_t*>(m.qh) + r * hipk::Q6QhStride(m.k);
    auto* scales =
        const_cast<std::int8_t*>(m.scales) + r * hipk::Q6ScStride(m.k);
    auto* d = const_cast<__half*>(m.d) + r * (m.k / 256);
    const int k = m.k, ld_ql = m.ld_ql;
    Stage(t, [=, this](const void* raw) {
      hipk::RepackQ6(s_, raw, ql, qh, scales, d, blocks, k, ld_ql);
    });
  }
  hipk::Q6Matrix Q6(Tensor t) {
    const int k = static_cast<int>(t->dimensions[0]);
    const int n = static_cast<int>(t->ElementCount() / t->dimensions[0]);
    auto m = NewQ6(n, k);
    AddQ6Rows(m, 0, t);
    return m;
  }
  hipk::QuantMatrix Quant(Tensor t) {
    if (t->type == core::GgmlType::kQ6_K)
      return {{}, Q6(t), true};
    return {Q8(t), {}, false};
  }
  hipk::Mxfp4Experts Mxfp4(Tensor t, bool pairs) {
    hipk::Mxfp4Experts m;
    m.k = static_cast<int>(t->dimensions[0]);
    m.n = static_cast<int>(t->dimensions[1]);
    m.pairs = pairs;
    const std::size_t blocks = t->size_bytes / 17;
    const std::size_t stored = Mxfp4Stored(t, pairs);
    auto* qs = static_cast<std::uint8_t*>(Take(stored * 16));
    auto* e = static_cast<std::uint8_t*>(Take(stored));
    m.qs = qs;
    m.e = e;
    Stage(t, [=, this](const void* raw) {
      if (pairs)
        hipk::RepackMxfp4Pairs(s_, raw, qs, e, blocks, m.n, m.k);
      else
        hipk::RepackMxfp4(s_, raw, qs, e, blocks, m.n, m.k);
    });
    return m;
  }
  const float* F32(Tensor t) {
    if (t == nullptr)
      return nullptr;
    void* dev = Take(t->size_bytes);
    Queue(t->data, t->size_bytes, dev);
    return static_cast<const float*>(dev);
  }
  /// An F32 matrix held as BF16 when every value is a BF16 value (the
  /// released routers are BF16 widened to F32), otherwise as F32.
  hipk::DenseMatrix Dense(Tensor t) {
    hipk::DenseMatrix m;
    m.k = static_cast<int>(t->dimensions[0]);
    m.n = static_cast<int>(t->ElementCount() / t->dimensions[0]);
    void* dev = Take(t->size_bytes);
    m.data = dev;
    const std::size_t n = t->ElementCount();
    Flush();
    void* raw = staging_;
    Queue(t->data, t->size_bytes, raw, /*staged=*/true);
    Flush();
    Check(hipMemsetAsync(flag_, 0, sizeof(int), s_), "flag");
    hipk::ToBf16(s_, static_cast<const float*>(raw),
                 static_cast<std::uint16_t*>(dev), n, flag_);
    int inexact = 0;
    Check(
        hipMemcpyAsync(&inexact, flag_, sizeof(int), hipMemcpyDeviceToHost, s_),
        "flag");
    Check(hipStreamSynchronize(s_), "router conversion");
    if (inexact != 0) {
      Check(
          hipMemcpyAsync(dev, raw, t->size_bytes, hipMemcpyDeviceToDevice, s_),
          "router copy");
      m.bf16 = false;
    } else {
      m.bf16 = true;
    }
    Check(hipStreamSynchronize(s_), "router copy");
    return m;
  }

  void Finish() {
    Flush();
    std::string error;
    if (upload_ && !upload_->Finish(&error))
      throw std::runtime_error("nemochonk: weight upload: " + error);
    upload_.reset();
    Check(hipStreamSynchronize(s_), "repack");
    (void)hipFree(staging_);
    (void)hipFree(flag_);
    staging_ = nullptr;
    flag_ = nullptr;
  }

  ~WeightLoader() {
    if (upload_) {
      std::string error;
      (void)upload_->Finish(&error);
    }
    if (staging_ != nullptr) {
      (void)hipStreamSynchronize(s_);
      (void)hipFree(staging_);
    }
    if (flag_ != nullptr)
      (void)hipFree(flag_);
  }

private:
  static constexpr std::size_t kStaging = std::size_t{1} << 30;

  void Queue(const void* src, std::size_t bytes, void* dev,
             bool staged = false) {
    (void)staged;
    std::string error;
    if (!upload_->CopyMapped(src, bytes, dev, &error))
      throw std::runtime_error("nemochonk: weight upload: " + error);
  }
  /// Copies a quantized tensor into the staging buffer and runs `repack` on
  /// it once the batch it belongs to has arrived.
  template<class F>
  void Stage(Tensor t, F repack) {
    if (t->size_bytes > kStaging)
      throw std::runtime_error("nemochonk: tensor larger than staging");
    if (staged_ + Up(t->size_bytes) > kStaging)
      Flush();
    void* raw = static_cast<std::uint8_t*>(staging_) + staged_;
    staged_ += Up(t->size_bytes);
    Queue(t->data, t->size_bytes, raw);
    pending_.push_back([repack, raw] { repack(raw); });
  }
  void Flush() {
    if (!upload_)
      return;
    std::string error;
    if (!upload_->Finish(&error))
      throw std::runtime_error("nemochonk: weight upload: " + error);
    for (auto& f : pending_)
      f();
    pending_.clear();
    Check(hipStreamSynchronize(s_), "repack");
    staged_ = 0;
  }

  const core::GgufReader& reader_;
  hipStream_t s_;
  std::size_t total_{0};
  std::uint8_t* base_{nullptr};
  std::size_t used_{0};
  std::unique_ptr<hip::WeightUpload> upload_;
  void* staging_{nullptr};
  std::size_t staged_{0};
  int* flag_{nullptr};
  std::vector<std::function<void()>> pending_;
};

std::size_t Bytes(Tensor t) {
  return t == nullptr ? 0 : t->size_bytes;
}

/// Plans (`plan` true) or uploads one block. With `stream_experts` the
/// routed experts stay in the files: only their shapes are kept.
void LoadBlock(WeightLoader& L, const BlockWeights& w, bool plan,
               DeviceBlock* out, bool stream_experts = false) {
  using C = Config;
  auto f32 = [&](Tensor t) -> const float* {
    if (t == nullptr)
      return nullptr;  // the MTP block has no hyper-connections
    if (plan) {
      L.PlanBytes(Bytes(t));
      return nullptr;
    }
    return L.F32(t);
  };
  auto quant = [&](Tensor t) -> hipk::QuantMatrix {
    if (plan)
      return L.PlanQuant(t);
    return L.Quant(t);
  };
  auto fused = [&](std::initializer_list<Tensor> parts,
                   int k) -> hipk::QuantMatrix {
    const core::GgmlType type = (*parts.begin())->type;
    int n = 0;
    for (auto t : parts)
      n += static_cast<int>(t->ElementCount() / t->dimensions[0]);
    if (plan)
      return L.PlanQuant(n, k, type);
    if (type == core::GgmlType::kQ6_K) {
      auto m = L.NewQ6(n, k);
      int row = 0;
      for (auto t : parts) {
        L.AddQ6Rows(m, row, t);
        row += static_cast<int>(t->ElementCount() / t->dimensions[0]);
      }
      return {{}, m, true};
    }
    auto m = L.NewQ8(n, k);
    int row = 0;
    for (auto t : parts) {
      L.AddQ8Rows(m, row, t);
      row += static_cast<int>(t->ElementCount() / t->dimensions[0]);
    }
    return {m, {}, false};
  };
  // Down experts paired: decode reads only the pairs of nonzero inputs.
  auto mx = [&](Tensor t, bool pairs) -> hipk::Mxfp4Experts {
    if (stream_experts) {
      hipk::Mxfp4Experts m;
      m.k = static_cast<int>(t->dimensions[0]);
      m.n = static_cast<int>(t->dimensions[1]);
      return m;
    }
    if (plan) {
      const std::size_t stored = Mxfp4Stored(t, pairs);
      L.PlanBytes(stored * 16);
      L.PlanBytes(stored);
      return {};
    }
    return L.Mxfp4(t, pairs);
  };
  auto dense = [&](Tensor t) -> hipk::DenseMatrix {
    if (plan) {
      L.PlanBytes(Bytes(t));
      return {};
    }
    return L.Dense(t);
  };
  DeviceBlock& d = *out;
  d.kind = w.kind;
  d.attn_norm = f32(w.attn_norm);
  d.hc_attn_read = f32(w.hc_attn.read);
  d.hc_attn_write = f32(w.hc_attn.write);
  d.hc_attn_mix = f32(w.hc_attn.mix);
  if (w.kind.mixer == Mixer::kGdp) {
    const auto& g = w.gdp;
    d.gdp_proj = fused({g.q, g.k, g.v, g.gate, g.alpha, g.beta}, C::kEmbd);
    d.gdp_out = quant(g.out);
    d.gdp_conv = f32(g.conv);
    d.gdp_a = f32(g.a);
    d.gdp_dt_bias = f32(g.dt_bias);
    d.gdp_norm = f32(g.norm);
  } else {
    const auto& m = w.mqa;
    d.mqa_proj = fused({m.q, m.k, m.v, m.idx_k}, C::kEmbd);
    d.mqa_out = quant(m.out);
    d.idx_q_b = quant(m.idx_q_b);
    d.idx_k_norm = f32(m.idx_k_norm);
    d.idx_k_norm_b = f32(m.idx_k_norm_b);
    d.idx_q_norm = f32(m.idx_q_norm);
    d.idx_q_norm_b = f32(m.idx_q_norm_b);
    d.idx_proj = dense(m.idx_proj);
  }
  if (w.kind.ffn == Ffn::kNone)
    return;
  d.ffn_norm = f32(w.ffn_norm);
  d.hc_ffn_read = f32(w.hc_ffn.read);
  d.hc_ffn_write = f32(w.hc_ffn.write);
  d.hc_ffn_mix = f32(w.hc_ffn.mix);
  if (w.kind.ffn == Ffn::kDense) {
    d.dense_up = quant(w.dense.up);
    d.dense_down = quant(w.dense.down);
    return;
  }
  const auto& m = w.moe;
  d.hc_moe_read = f32(w.hc_moe_read);
  d.pre_exp_norm = f32(m.pre_exp_norm);
  d.router = dense(m.router);
  d.router_bias = f32(m.router_bias);
  d.latent_down = quant(m.latent_down);
  d.latent_up = quant(m.latent_up);
  d.routed_norm = f32(m.routed_norm);
  d.up_exps = mx(m.up_exps, false);
  d.down_exps = mx(m.down_exps, true);
  d.up_shexp = quant(m.up_shexp);
  d.down_shexp = quant(m.down_shexp);
}

/// `count` elements from `sink`, which the engine frees; null when counting.
template<class T>
T* Take(hip::BufferSink& sink, std::size_t count, const char* what) {
  T* p = nullptr;
  if (!sink.Loose(&p, std::max<std::size_t>(count * sizeof(T), 256), what))
    throw std::runtime_error(std::string("nemochonk: no memory for ") + what);
  return p;
}

constexpr std::size_t kScreenInputBytes = Config::kEmbd * sizeof(float);
constexpr auto kSignWords =
    static_cast<std::size_t>(Config::kVocab) * (hipk::kSignDims / 32);

/// The down matrix of a relu2 FFN, which decode reads by columns (Q8_0 only);
/// null in a block without one or when quantized as Q6_K.
const hipk::Q8Matrix* Relu2Down(const DeviceBlock& b) {
  const hipk::QuantMatrix* down = b.kind.ffn == Ffn::kMoe     ? &b.down_shexp
                                  : b.kind.ffn == Ffn::kDense ? &b.dense_down
                                                              : nullptr;
  return down != nullptr && !down->is_q6 && down->q8.qs != nullptr ? &down->q8
                                                                   : nullptr;
}

/// Scales of `w` in the GEMMs' order (hipk::ChunkQ8Scales).
std::size_t ChunkedScales(const hipk::Q8Matrix& w) {
  return static_cast<std::size_t>(w.n) * (w.k / 32);
}

}  // namespace

/// Activations of one pass of up to `rows` rows.
struct Engine::Scratch {
  // Borrow the session's rank buffers for this pass. Prefill and decode
  // have different Scratch objects, so a yield cannot change the bindings.
  std::span<float> lora_main, lora_side;
  void BindLoraScratch(const Session& s) {
    lora_main = s.lora_scratch_;
    lora_side = s.lora_scratch_side_;
  }

  int rows{0};
  std::size_t score_floats{0};  // indexer score buffer size
  std::int32_t* tokens{};
  float* streams{};       // [rows][3][3072]
  float* xa{};            // attention read
  float* xs{};            // MoE routed read (shortcut)
  float* xf{};            // FFN read
  float* proj{};          // [rows][max(18528, 4736)]
  float* conv{};          // [rows][16896]
  float* beta{};          // [rows][72]
  float* g{};             // [rows][24]
  float* o{};             // [rows][4096] (GDP inner 1536 / attention 4096)
  float* upd{};           // [rows][kLdU]
  float* upd2{};          // [rows][kLdU]: the mixer's update while the FFN runs
  float* idxk{};          // [rows][128]
  float* xq{};            // [rows][kLdE] (decode: [rows][3072])
  float* iq{};            // [rows][512]
  float* iw{};            // [rows][4]
  float* score{};         // [rows][keys] for the rows scored at once
  std::int32_t* sel{};    // [rows][2048]
  std::int32_t* count{};  // [rows]
  float* rlogits{};       // [rows][512]
  std::int32_t* ids{};    // [rows][10]
  float* wts{};           // [rows][10]
  float* lat{};           // [rows][768]
  float* latn{};          // normed latent [rows][kLdLat]
  float* h{};             // [rows][10][4096]
  float* yslot{};         // [rows][10][768]
  float* hid{};           // [rows][12288]
  float* xh_all{};        // [rows + 1][3072]: h_last, then the head read
  float* xh{};            // head read [rows][3072] (xh_all + 3072)
  unsigned char* phase{};  // the mixer's buffers, or else the FFN's
  float* mx{};             // MTP eh_proj output [rows][kLdU]
  float* mres{};           // MTP residual [rows][kLdU]
  bool log{false};         // record the GDP blocks' rows (verification)
  // The kept rows this pass applies first (Session::PendingRollback), by
  // lane (one session: [0]), and the log it writes (with `log`).
  hipk::GdpReplay
      replay[std::max(Engine::kMaxVerifyBatch, Engine::kMaxDecodeBatch)];
  int log_side{0};
  std::optional<float> screen;  // screened head margin (Verify)
  // DecodeBatch / VerifyBatch: the pass's rows, lane by lane (null: one
  // session).
  const Lane* lanes{nullptr};
  int nlanes{0};
  // The block's routed experts are queued up to their latent; the mixer
  // releases them (RunExperts).
  bool experts_held{false};
  // In-pass checkpoints (PrefillThrough): the pass-relative last row of each
  // boundary, ascending.
  int captures{0};
  int capture_rows[kMaxPassCheckpoints]{};
  // The rows whose final streams the pass reads, as ascending ranges, or -1
  // for all of them (FinalRows).
  struct RowRange {
    int first, count;
  };
  RowRange final_rows[kMaxPassCheckpoints + 1]{};
  int final_ranges{-1};
  bool hc_read_ready{false};  // the previous block made this block's reads
  // rlogits, ids, wts and lat outside the mixer's buffers (decode and
  // verification), and the block's routed experts queued on side_
  // (QueueExperts).
  bool route_own{false};
  bool routed{false};
  float* lup{};                   // [rows][kLdU]: the routed experts' update
  const float* upd_add{nullptr};  // lup, when the block's last write adds it
  int tree_mode{0};  // 0: linear, 1: [a,d0,d1,d0_alt], 2: [a,d0,d1,d1_alt]
  // Prompt passes run the matrix-core kernels (nemochonk_prefill.hip) for
  // every row count, decode and verification the GEMVs.
  bool prefill{false};
  void* moe_scratch{};
  bool carved{false};        // row buffers from a ScratchArena
  bool shared{false};        // score and moe_scratch belong to another scratch
  bool routes_owned{false};  // rlogits, ids and wts outside `phase`
  // Pinned staging of the host tokens: reused once the last copy is done.
  hip::HostAllocations host_storage;  // host_tokens, kept out of compaction
  std::int32_t* host_tokens{};
  bool counted{false};          // no memory behind any pointer
  std::size_t device_bytes{0};  // what it took, with the runtime's rounding
  std::size_t pinned_bytes{0};
  hipEvent_t copied{};

  /// Queues the copy of `n` host tokens into tokens[0, n).
  /// Throws for an id outside the vocabulary (EmbedQ8 reads its row).
  void CopyTokens(hipStream_t s, const std::int32_t* src, int n) {
    for (int i = 0; i < n; ++i)
      if (src[i] < 0 || static_cast<std::uint32_t>(src[i]) >= Config::kVocab)
        throw std::invalid_argument(
            "nemochonk: token id outside the vocabulary");
    Check(hipEventSynchronize(copied), "token staging");
    std::memcpy(host_tokens, src, static_cast<std::size_t>(n) * sizeof(*src));
    Check(hipMemcpyAsync(tokens, host_tokens, n * sizeof(std::int32_t),
                         hipMemcpyHostToDevice, s),
          "tokens");
    Check(hipEventRecord(copied, s), "token staging");
  }

  /// With `take`, the row buffers come from it (a ScratchArena set the
  /// scratch does not free); with `share`, the score buffer and MoE scratch
  /// are that scratch's (never used by two passes at once).
  using Carve = std::function<void*(std::size_t bytes)>;
  /// `own_routes`: the router's buffers outside the mixer's (RouteEarly
  /// writes them before the mixer runs). With `counter`, everything is only
  /// requested from it and the scratch cannot run a pass.
  Scratch(int r, std::size_t max_context, bool prefill_pass,
          const Carve& take = {}, const Scratch* share = nullptr,
          bool own_routes = false, hip::CountingSink* counter = nullptr)
      : rows(r),
        prefill(prefill_pass),
        carved(static_cast<bool>(take)),
        shared(share != nullptr),
        routes_owned(own_routes),
        counted(counter != nullptr) {
    using C = Config;
    std::vector<void*> none;
    std::string why;
    hip::AllocatingSink own(none, host_storage, &why);
    hip::BufferSink& sink =
        counter != nullptr ? static_cast<hip::BufferSink&>(*counter) : own;
    const std::size_t R = static_cast<std::size_t>(r);
    const auto Alloc = [&]<class T>(std::size_t count, const char* what) {
      if (!take)
        return Take<T>(sink, count, what);
      return static_cast<T*>(
          take(std::max<std::size_t>(count * sizeof(T), 256)));
    };
    tokens = Alloc.template operator()<std::int32_t>(R, "scratch");
    if (!sink.Pinned(&host_tokens, R * sizeof(std::int32_t), "token staging",
                     hipHostMallocNonCoherent))
      throw std::runtime_error("nemochonk: " + why);
    if (!counted)
      Check(hipEventCreateWithFlags(&copied, hipEventDisableTiming),
            "token staging");
    streams =
        Alloc.template operator()<float>(R * C::kStreams * C::kEmbd, "scratch");
    xa = Alloc.template operator()<float>(R * kLdE, "scratch");
    xs = Alloc.template operator()<float>(R * kLdE, "scratch");
    xf = Alloc.template operator()<float>(R * kLdE, "scratch");
    // The mixer's buffers and the FFN's are never live together (a block's
    // mixer output is in upd before its FFN starts; MTP follows the same
    // order), so the two sets share one allocation.
    const auto carve = [&](std::size_t& at, std::size_t bytes) {
      const std::size_t start = at;
      at += (bytes + 255) / 256 * 256;
      return start;
    };
    std::size_t m = 0, f = 0;
    const std::size_t o_proj = carve(m, R * Fused::kGdpRows * 4);
    const std::size_t o_conv = carve(m, R * C::kGdpChannels * 4);
    const std::size_t o_beta = carve(m, R * C::kGdpBeta * 4);
    const std::size_t o_g = carve(m, R * C::kGdpHeads * 4);
    const std::size_t o_o = carve(m, R * kLdQ * 4);
    const std::size_t o_idxk = carve(m, R * C::kIdxDim * 4);
    const std::size_t o_xq = carve(m, R * kLdE * 4);
    const std::size_t o_iq = carve(m, R * C::kIdxDim * C::kIdxHeads * 4);
    const std::size_t o_iw = carve(m, R * C::kIdxHeads * 4);
    const std::size_t o_sel = carve(m, R * C::kIdxTopK * 4);
    const std::size_t o_count = carve(m, R * 4);
    // Prefill MoE at kF16 keeps h as F16: half the F32 size.
    const std::size_t h_floats = R * C::kExpertsUsed * C::kExpertFf;
    const bool h16 = prefill && kPrefillPrecision != hipk::ActPrecision::kF16x2;
    // Decode and verification route on side_ while the mixer runs
    // (Engine::QueueExperts), and streamed experts route before it
    // (RouteEarly): the router's outputs and the latent then get their own
    // bytes after both sets (with own_routes, rlogits/ids/wts are separate
    // allocations).
    route_own = !prefill || own_routes;
    std::size_t rt = 0;
    std::size_t& r_at = route_own ? rt : f;
    std::size_t o_rlogits = 0, o_ids = 0, o_wts = 0;
    if (own_routes) {
      rlogits = Alloc.template operator()<float>(R * C::kExperts, "scratch");
      ids = Alloc.template operator()<std::int32_t>(R * C::kExpertsUsed,
                                                    "scratch");
      wts = Alloc.template operator()<float>(R * C::kExpertsUsed, "scratch");
    } else {
      o_rlogits = carve(r_at, R * C::kExperts * 4);
      o_ids = carve(r_at, R * C::kExpertsUsed * 4);
      o_wts = carve(r_at, R * C::kExpertsUsed * 4);
    }
    const std::size_t o_lat = carve(r_at, R * C::kLatent * 4);
    // So do the routed experts' buffers in decode and verification: they run
    // on side_ beside the mixer too.
    std::size_t& e_at = prefill ? f : rt;
    const std::size_t e_base = prefill ? 0 : 1;  // of route_base
    const std::size_t o_h = carve(e_at, (h16 ? h_floats / 2 : h_floats) * 4);
    const std::size_t o_yslot =
        carve(e_at, R * C::kExpertsUsed * C::kLatent * 4);
    const std::size_t o_hid = carve(f, R * kLdHid * 4);
    const std::size_t o_latn = carve(e_at, R * kLdLat * 4);
    const std::size_t shared_bytes = std::max(m, f);
    const std::size_t route_base = route_own ? shared_bytes : 0;
    phase =
        Alloc.template operator()<unsigned char>(shared_bytes + rt, "scratch");
    const auto at = [&]<class T>(T*& ptr, std::size_t off) {
      ptr = counted ? nullptr : reinterpret_cast<T*>(phase + off);
    };
    at(proj, o_proj);
    at(conv, o_conv);
    at(beta, o_beta);
    at(g, o_g);
    at(o, o_o);
    at(idxk, o_idxk);
    at(xq, o_xq);
    at(iq, o_iq);
    at(iw, o_iw);
    at(sel, o_sel);
    at(count, o_count);
    if (!own_routes) {
      at(rlogits, route_base + o_rlogits);
      at(ids, route_base + o_ids);
      at(wts, route_base + o_wts);
    }
    at(lat, route_base + o_lat);
    at(h, e_base * route_base + o_h);
    at(yslot, e_base * route_base + o_yslot);
    at(hid, o_hid);
    at(latn, e_base * route_base + o_latn);
    upd = Alloc.template operator()<float>(R * kLdU, "scratch");
    upd2 = Alloc.template operator()<float>(R * kLdU, "scratch");
    if (!prefill)
      lup = Alloc.template operator()<float>(R * kLdU, "scratch");
    // At most 256 MiB of scores at once, and at least one context row.
    if (share != nullptr) {
      score_floats = share->score_floats;
      score = share->score;
      moe_scratch = share->moe_scratch;
    } else {
      score_floats = std::max<std::size_t>(
          (std::size_t{256} << 20) / sizeof(float), max_context);
      score = Take<float>(sink, score_floats, "scratch");
      if (prefill &&
          !sink.Loose(&moe_scratch, hipk::MoeGemmScratchBytes(), "MoE scratch",
                      /*heap=*/true))
        throw std::runtime_error("nemochonk: " + why);
    }
    xh_all = Alloc.template operator()<float>((R + 1) * C::kEmbd, "scratch");
    xh = xh_all + C::kEmbd;
    mx = Alloc.template operator()<float>(R * kLdU, "scratch");
    mres = Alloc.template operator()<float>(R * kLdU, "scratch");
    device_bytes = own.bytes();
    pinned_bytes = own.host_bytes();
  }
  ~Scratch() {
    if (counted)
      return;
    (void)hipEventSynchronize(copied);
    (void)hipEventDestroy(copied);
    if (!shared) {
      if (moe_scratch != nullptr)
        (void)hipFree(moe_scratch);
      (void)hipFree(score);
    }
    if (carved)
      return;
    if (routes_owned)
      for (void* p : {static_cast<void*>(rlogits), static_cast<void*>(ids),
                      static_cast<void*>(wts)})
        (void)hipFree(p);
    for (void* p : {static_cast<void*>(tokens), static_cast<void*>(streams),
                    static_cast<void*>(xa), static_cast<void*>(xs),
                    static_cast<void*>(xf), static_cast<void*>(phase),
                    static_cast<void*>(upd), static_cast<void*>(upd2),
                    static_cast<void*>(xh_all), static_cast<void*>(mx),
                    static_cast<void*>(mres)})
      (void)hipFree(p);
  }
};

Session::~Session() {
  // The logs stay the engine's: only its record of the owner goes.
  if (pending_.owners)
    pending_.owners->Drop(this);
}

void Session::SettleRollback(bool wait) const {
  if (pending_.replay.n == 0)
    return;
  // Every GDP block, in one launch (the logs are by GDP ordinal).
  hipk::GdpSettleList list;
  list.replay = pending_.replay;
  list.log_stride = kLogStride;
  for (const Gdp& g : gdp) {
    if (g.state == nullptr)
      continue;
    if (list.n >= hipk::GdpSettleList::kMax)
      throw std::logic_error("nemochonk: rollback list full");
    list.state[list.n] = g.state;
    list.hist[list.n++] = g.conv;
  }
  hipk::GdpSettle(pending_.stream, list);
  const hipStream_t st = pending_.stream;
  if (pending_.owners)
    pending_.owners->Drop(const_cast<Session*>(this));
  pending_ = {};
  if (wait)
    Check(hipStreamSynchronize(st), "rollback");
}

std::shared_ptr<mem::StateAccount> Session::account() const {
  return state_ ? state_->account() : nullptr;
}

void Session::Record(std::size_t pos0, const std::int32_t* tokens, int rows) {
  if (history_.size() < pos0)
    return;
  history_.resize(pos0);
  history_.insert(history_.end(), tokens, tokens + rows);
}

void Session::BackRows(std::size_t first, std::size_t end) {
  std::string error;
  for (const auto& region : regions_)
    if (!region->Ensure(end, &error))
      throw std::runtime_error("nemochonk: cannot back K/V rows: " + error);
  if (regions_.empty())
    return;
  for (const auto& region : regions_)
    if (!region->PrepareWrite(first, end, first, &error))
      throw std::runtime_error("nemochonk: cannot prepare K/V rows: " + error);
  if (!regions_.front()->SettleRemaps(&error))
    throw std::runtime_error("nemochonk: cannot settle K/V pages: " + error);
}

void Session::BackMtpRows(std::size_t first, std::size_t end) {
  std::string error;
  for (const auto& region : mtp_regions_)
    if (!region->Ensure(end, &error))
      throw std::runtime_error("nemochonk: cannot back MTP rows: " + error);
  if (mtp_regions_.empty())
    return;
  for (const auto& region : mtp_regions_)
    if (!region->PrepareWrite(first, end, first, &error))
      throw std::runtime_error("nemochonk: cannot prepare MTP rows: " + error);
  if (!mtp_regions_.front()->SettleRemaps(&error))
    throw std::runtime_error("nemochonk: cannot settle MTP pages: " + error);
}

Engine::~Engine() {
  // The store's reads use the reader's files; its tables, the stream.
  if (stream_ != nullptr)
    (void)hipStreamSynchronize(stream_);
  if (side_ != nullptr)  // a prefetch nothing waited for
    (void)hipStreamSynchronize(side_);
  ReleasePrefillScratch();
  expert_store_.reset();
  if (route_ev_ != nullptr)
    (void)hipEventDestroy(route_ev_);
  for (hipEvent_t ev : predict_.ready)
    (void)hipEventDestroy(ev);
  for (auto ev : {cancel_ev_[0], cancel_ev_[1], pass_ev_, fork_ev_, lat_ev_,
                  join_ev_, idx_ev_})
    if (ev != nullptr)
      (void)hipEventDestroy(ev);
  ReleasePrefillScratch();
  wide_scratch_.reset();
  stream_wide_.clear();
  if (wide_block_ != nullptr)
    (void)hipFree(wide_block_);
  prefill_arena_.reset();
  prefill_scratch_.reset();
  decode_scratch_.reset();
  for (void* p :
       {static_cast<void*>(mtp_hidden_), static_cast<void*>(draft_hidden_),
        static_cast<void*>(sign_bits_), static_cast<void*>(sign_scale_),
        static_cast<void*>(sign_dims_), static_cast<void*>(sl_ids_),
        static_cast<void*>(sl_logits_), static_cast<void*>(logs_),
        static_cast<void*>(cp_state_), static_cast<void*>(cp_conv_),
        static_cast<void*>(cp_logits_), static_cast<void*>(cp_h_last_),
        static_cast<void*>(batch_logits_), static_cast<void*>(lane_h_),
        mtp_arena_})
    if (p != nullptr)
      (void)hipFree(p);
  for (void* p : owned_)
    (void)hipFree(p);
  if (arena_ != nullptr)
    (void)hipFree(arena_);
  if (side_ != nullptr)
    (void)hipStreamDestroy(side_);
  if (idx_side_ != nullptr)
    (void)hipStreamDestroy(idx_side_);
  if (stream_ != nullptr)
    (void)hipStreamDestroy(stream_);
}

namespace {

/// The stream of the routed experts, on 16 of a gfx1151's 20 WGPs: the short
/// launches of the main stream beside them otherwise wait for a slot (4-row
/// verification 25.3 -> 25.1 ms; 18 and 14 WGPs gain less, 12 lose). Other
/// parts, and runtimes without masks, use all of the GPU.
hipStream_t SideStream(int wgps) {
  hipStream_t stream = nullptr;
  constexpr std::uint32_t kMask = 0xFFFFU;  // a bit a WGP
  if (wgps == 20 &&
      hipExtStreamCreateWithCUMask(&stream, 1, &kMask) == hipSuccess)
    return stream;
  Check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "side stream");
  return stream;
}

}  // namespace

std::unique_ptr<Engine> Engine::Load(
    const std::string& model, std::size_t max_context, std::string* error,
    const std::string& mtp_model,
    std::shared_ptr<const core::GgufReader> reader, ExpertStreaming streaming,
    const std::function<void(const Need&)>& announce) {
  try {
    std::unique_ptr<Engine> e(new Engine());
    std::string why;
    e->reader_ = reader ? std::move(reader)
                        : std::shared_ptr<const core::GgufReader>(
                              core::GgufReader::OpenFile(model, &why));
    if (!e->reader_)
      throw std::runtime_error(why + ": " + model);
    auto bound = TrunkWeights::Bind(*e->reader_, &why);
    if (!bound)
      throw std::runtime_error(why);
    const TrunkWeights& w = *bound;
    e->config_ = w.config;
    e->max_context_ = std::min<std::size_t>(
        max_context == 0 ? w.config.context_length : max_context,
        w.config.context_length);
    hipDeviceProp_t prop{};
    int dev = 0;
    Check(hipGetDevice(&dev), "device");
    Check(hipGetDeviceProperties(&prop, dev), "device properties");
    if (prop.warpSize != 32)
      throw std::runtime_error("nemochonk: wave32 device required");
    Check(hipStreamCreateWithFlags(&e->stream_, hipStreamNonBlocking),
          "stream");
    // Create the side stream immediately beside the main stream, before any
    // upload lanes, default-stream calls or auxiliary streams. On Windows a
    // stream keeps the hardware queue it gets at creation, the least used one,
    // so with GPU_MAX_HW_QUEUES >= 2 the two normally stay apart. On Linux,
    // once there are more streams than that cap, the runtime may take the
    // queue of an idle stream back and later give it another one, so the check
    // below holds for the time of loading only. It turns the cross-stream
    // spin-waits (prefetch, one-row expert hold) off when both streams share a
    // queue. The waits are bounded: a queue shared later costs time, not
    // correctness.
    e->side_ = SideStream(prop.multiProcessorCount);
    e->side_concurrent_ = hipk::StreamsConcurrent(e->stream_, e->side_);

    // Plan. The blocks keep the planned shapes until the upload fills them.
    e->blocks_.resize(w.blocks.size());
    const auto plan = [&](WeightLoader& P, bool stream) {
      for (std::size_t i = 0; i < w.blocks.size(); ++i)
        LoadBlock(P, w.blocks[i], true, &e->blocks_[i], stream);
      (void)P.PlanQuant(w.token_embd);  // token_embd
      (void)P.PlanQuant(w.output);      // output
      P.PlanBytes(Bytes(w.output_norm));
      P.PlanBytes(Bytes(w.hc_head_read));
    };
    bool stream = streaming.stream == true || streaming.cache_bytes != 0;
    if (!stream) {
      // Stream when the resident model would not leave the sessions and
      // prompt passes their memory.
      WeightLoader whole(*e->reader_, e->stream_);
      plan(whole, false);
      std::error_code size_error;
      std::uint64_t mtp_bytes = 0;
      if (!mtp_model.empty()) {
        const auto size = std::filesystem::file_size(mtp_model, size_error);
        if (!size_error)
          mtp_bytes = size;
      }
      e->streaming_decision_ = expert_stream::DecideResidency(
          streaming.stream,
          whole.total() + mtp_bytes + streaming.other_resident_bytes,
          kResidentReserveBytes,
          streaming.host_free_bytes != 0 && !streaming.stream.has_value()
              ? kResidentScratchBytes + streaming.host_free_bytes
              : 0);
      if (e->streaming_decision_.residency ==
          expert_stream::Residency::kRefused)
        throw std::runtime_error(
            expert_stream::DescribeResidency(e->streaming_decision_));
      stream = e->streaming_decision_.residency ==
               expert_stream::Residency::kStreamed;
    }
    WeightLoader L(*e->reader_, e->stream_);
    plan(L, stream);
    std::optional<MtpWeights> mtp;
    std::optional<WeightLoader> mtp_loader;
    if (!mtp_model.empty()) {
      e->mtp_reader_ = core::GgufReader::OpenFile(mtp_model, &why);
      if (!e->mtp_reader_)
        throw std::runtime_error(why + ": " + mtp_model);
      auto bound_mtp = MtpWeights::Bind(*e->mtp_reader_, e->config_, &why);
      if (!bound_mtp)
        throw std::runtime_error("MTP model: " + why);
      mtp.emplace(std::move(*bound_mtp));
      WeightLoader& M = mtp_loader.emplace(*e->mtp_reader_, e->stream_);
      const Tensor eh = mtp->eh_proj;
      LoadBlock(M, mtp->block, true, &e->mtp_block_);
      e->mtp_eh_proj_ = M.PlanQuant(eh);
      M.PlanBytes(Bytes(mtp->enorm));
      M.PlanBytes(Bytes(mtp->hnorm));
      M.PlanBytes(Bytes(mtp->shared_head_norm));
    }
    for (const auto& b : e->config_.blocks)
      e->gdp_ordinal_.push_back(b.mixer == Mixer::kGdp ? e->gdp_blocks_++ : -1);
    const hip::WeightAllocator alloc(L.total());
    if (announce)
      announce(e->Count(L.total(), mtp_loader ? mtp_loader->total() : 0, stream,
                        alloc.placement() == hip::Placement::kManaged));
    Check(alloc.Allocate(&e->arena_, L.total()), "weights");
    e->weight_bytes_ = L.total();
    L.Begin(e->arena_);
    for (std::size_t i = 0; i < w.blocks.size(); ++i) {
      DeviceBlock& b = e->blocks_[i];
      b = {};
      LoadBlock(L, w.blocks[i], false, &b, stream);
      if (stream && b.kind.ffn == Ffn::kMoe)
        b.moe_layer = e->moe_layers_++;
    }
    e->token_embd_ = L.Quant(w.token_embd);
    e->output_ = L.Quant(w.output);
    e->output_norm_ = L.F32(w.output_norm);
    e->hc_head_read_ = L.F32(w.hc_head_read);
    L.Finish();
    for (DeviceBlock& b : e->blocks_) {
      if (b.moe_layer < 0)
        e->CheckMoeFold(b);
      e->CheckQ6Fold(b);
    }
    if (e->output_.is_q6)
      e->output_.q6.fold_ok = hipk::Q6ScaleFoldExact(e->stream_, e->output_.q6);
    if (stream) {
      e->CreateExpertStore(w.blocks, streaming.cache_bytes);
      Check(hipEventCreateWithFlags(&e->route_ev_, hipEventDisableTiming),
            "routes");
      for (int i = 0; i < e->moe_layers_; ++i)
        Check(hipEventCreateWithFlags(&e->predict_.ready.emplace_back(),
                                      hipEventDisableTiming),
              "route prediction");
    }
    // Nothing reads the mapping again: drop its pages from the process.
    for (const auto& region : e->reader_->GetMappedRegions())
      platform::ReleaseMappedPages(region.data, region.size);

    if (mtp) {
      WeightLoader& M = *mtp_loader;
      const hip::WeightAllocator mtp_alloc(M.total());
      Check(mtp_alloc.Allocate(&e->mtp_arena_, M.total()), "MTP weights");
      e->mtp_bytes_ = M.total();
      M.Begin(e->mtp_arena_);
      e->mtp_block_ = {};
      LoadBlock(M, mtp->block, false, &e->mtp_block_);
      e->mtp_eh_proj_ = M.Quant(mtp->eh_proj);
      e->mtp_enorm_ = M.F32(mtp->enorm);
      e->mtp_hnorm_ = M.F32(mtp->hnorm);
      e->mtp_head_norm_ = M.F32(mtp->shared_head_norm);
      M.Finish();
      e->CheckMoeFold(e->mtp_block_);
      e->CheckQ6Fold(e->mtp_block_);
      if (e->mtp_eh_proj_.is_q6)
        e->mtp_eh_proj_.q6.fold_ok =
            hipk::Q6ScaleFoldExact(e->stream_, e->mtp_eh_proj_.q6);
      for (const auto& region : e->mtp_reader_->GetMappedRegions())
        platform::ReleaseMappedPages(region.data, region.size);
      e->mtp_loaded_ = true;
    }
    // Decode reads the scales of its wide matrices with their rows. Before the
    // buffers: a matrix whose scales do not fit keeps a second copy of them.
    for (auto& b : e->blocks_)
      for (hipk::QuantMatrix* w :
           {&b.gdp_proj, &b.mqa_proj, &b.dense_up, &b.up_shexp, &b.latent_down})
        if (!w->is_q6)
          w->q8.tail = hipk::PackQ8Tails(e->stream_, w->q8);
    std::vector<void*> none;
    hip::AllocatingSink sink(none, e->host_storage_, &why);
    e->TakeBuffers(sink, stream);
    e->device_bytes_ += sink.bytes();
    e->pinned_bytes_ += sink.host_bytes();
    if (e->mtp_loaded_)
      e->BuildSignHead();
    // Greedy and min-p rows (decode, batched decode, verification) screen
    // the head with its sketch.
    e->BuildScreenHead();
    e->host_out_->wait_gave_up = 0;
    e->waits_.gave_up = &e->host_dev_->wait_gave_up;
    // Column copies of the relu2 down matrices for decode.
    for (auto& b : e->blocks_)
      if (b.down_col.qs != nullptr)
        hipk::BuildColQ8(e->stream_, *Relu2Down(b),
                         const_cast<std::int8_t*>(b.down_col.qs),
                         const_cast<__half*>(b.down_col.d));
    Check(hipStreamSynchronize(e->stream_), "column down");
    // The prompt passes' GEMMs read the scales by chunk: in place of d where
    // decode finds them with the rows, else from the copy TakeBuffers made.
    e->ForChunkedScales([&e](hipk::Q8Matrix& w) {
      w.dc_rows = w.n;
      if (!w.tail) {
        hipk::ChunkQ8Scales(e->stream_, w, const_cast<__half*>(w.dc));
        return;
      }
      const std::size_t bytes = ChunkedScales(w) * sizeof(__half);
      __half* dc = nullptr;
      Check(hip::AllocateDevice(&dc, bytes), "chunked scales");
      hipk::ChunkQ8Scales(e->stream_, w, dc);
      auto* d = const_cast<__half*>(std::exchange(w.d, nullptr));
      Check(hipMemcpyAsync(d, dc, bytes, hipMemcpyDeviceToDevice, e->stream_),
            "chunked scales");
      Check(hipStreamSynchronize(e->stream_), "chunked scales");
      (void)hipFree(dc);
      w.dc = d;
    });
    for (auto& ev : e->cancel_ev_)
      Check(hipEventCreateWithFlags(&ev, hipEventDisableTiming),
            "cancel events");
    Check(hipStreamCreateWithFlags(&e->idx_side_, hipStreamNonBlocking),
          "indexer stream");
    for (auto* ev :
         {&e->pass_ev_, &e->fork_ev_, &e->lat_ev_, &e->join_ev_, &e->idx_ev_})
      Check(hipEventCreateWithFlags(ev, hipEventDisableTiming), "side events");
    Check(hipMemsetAsync(e->gdp_sync_, 0, e->gdp_sync_bytes_, e->stream_),
          "GDP decode counters");
    Check(hipMemsetAsync(e->gdp_pairs_, 0, sizeof(unsigned), e->stream_),
          "GDP pair count");
    Check(hipMemsetAsync(e->down_done_, 0, sizeof(unsigned), e->stream_),
          "down block count");
    Check(hipStreamSynchronize(e->stream_), "GDP decode counters");
    return e;
  } catch (const std::exception& ex) {
    if (error != nullptr)
      *error = ex.what();
    return nullptr;
  }
}

template<class F>
void Engine::ForChunkedScales(F&& visit) {
  for (auto& b : blocks_)
    for (hipk::QuantMatrix* w :
         {&b.gdp_proj, &b.gdp_out, &b.mqa_proj, &b.mqa_out, &b.idx_q_b,
          &b.dense_up, &b.dense_down, &b.up_shexp, &b.down_shexp,
          &b.latent_down, &b.latent_up})
      if (!w->is_q6 && w->q8.qs != nullptr)
        visit(w->q8);
  if (!mtp_eh_proj_.is_q6 && mtp_eh_proj_.q8.qs != nullptr)
    visit(mtp_eh_proj_.q8);
}

void Engine::TakeBuffers(hip::BufferSink& sink, bool stream,
                         hip::CountingSink* counter) {
  using C = Config;
  const auto owned = [this](auto* p) {
    owned_.push_back(p);
    return p;
  };
  if (mtp_loaded_) {
    mtp_hidden_ =
        Take<float>(sink, static_cast<std::size_t>(kMaxVerifyRows) * C::kEmbd,
                    "MTP hidden");
    sign_bits_ = Take<std::uint32_t>(sink, kSignWords, "sign head");
    sign_scale_ = Take<float>(sink, C::kVocab, "sign head");
    sign_dims_ = Take<std::int32_t>(sink, hipk::kSignDims, "sign head");
    // Lane i of a batched draft at i (the single-session draft: lane 0).
    constexpr std::size_t kLanesShortlist =
        std::size_t{kMaxVerifyBatch} * kShortlist;
    sl_ids_ = Take<std::int32_t>(sink, kLanesShortlist, "shortlist");
    sl_logits_ = Take<float>(sink, kLanesShortlist, "shortlist");
    constexpr std::size_t kDraftHidden =
        std::size_t{kMaxVerifyRows} * kMaxVerifyBatch * C::kEmbd;
    draft_hidden_ = Take<float>(sink, kDraftHidden, "MTP hidden");
    mtp_bytes_ +=
        kSignWords * 4 + C::kVocab * 4 + kLanesShortlist * 8 + kDraftHidden * 4;
  }
  {
    const int n = static_cast<int>(C::kVocab), k = static_cast<int>(C::kEmbd);
    const std::size_t scratch = hipk::ScreenScratchBytes(n, hipk::kScreenRows);
    screen_sketch_ =
        owned(Take<std::byte>(sink, hipk::ScreenBytes(n, k), "screen head"));
    screen_scratch_ = owned(Take<std::byte>(sink, scratch, "screen scratch"));
    weight_bytes_ += hipk::ScreenBytes(n, k) + scratch;
  }
  if (!sink.Pinned(&host_out_, sizeof(HostOut), "host results") ||
      !sink.Mapped(&host_dev_, host_out_, "host results"))
    throw std::runtime_error("nemochonk: no memory for host results");
  batch_logits_ =
      Take<float>(sink, static_cast<std::size_t>(kMaxBatchRows) * C::kVocab,
                  "batch logits");
  lane_h_ = Take<float>(
      sink, static_cast<std::size_t>(kMaxBatchRows) * C::kEmbd, "lane h");
  // Verification row logs (MTP or any other drafts).
  logs_ = Take<float>(sink, gdp_blocks_ * kLogStride, "verify row logs");
  constexpr auto cps = static_cast<std::size_t>(kMaxPassCheckpoints);
  const auto gdp = static_cast<std::size_t>(gdp_blocks_);
  cp_state_ =
      Take<float>(sink, cps * gdp * kGdpStateFloats, "checkpoint states");
  cp_conv_ = Take<float>(sink, cps * gdp * kGdpConvFloats, "checkpoint convs");
  cp_logits_ = Take<float>(sink, cps * C::kVocab, "checkpoint logits");
  cp_h_last_ = Take<float>(sink, cps * C::kEmbd, "checkpoint h_last");

  const auto scratch = [&](int rows, bool prefill, const Scratch::Carve& take,
                           const Scratch* share, bool own_routes) {
    auto made = std::make_unique<Scratch>(rows, max_context_, prefill, take,
                                          share, own_routes, counter);
    device_bytes_ += made->device_bytes;
    pinned_bytes_ += made->pinned_bytes;
    return made;
  };
  // Prompt passes up to kLastPassRows rows use a resident scratch. Wider
  // ones (up to kPassRows) use a ScratchArena set mapped only while they
  // run (PrefillPassRows); without demand mapping, one allocation made for
  // the first wide pass that fits, then kept (Windows: the runtime keeps a
  // freed block for the process anyway).
  prefill_scratch_ = scratch(stream ? kNarrowPassRows : kLastPassRows, true, {},
                             nullptr, stream);
  // Sized by a carve that only counts (its addresses are never read).
  std::size_t bytes = 0;
  const Scratch::Carve count = [&bytes](std::size_t n) {
    void* const p = reinterpret_cast<void*>(kWideAlign + bytes);
    bytes += (n + kWideAlign - 1) / kWideAlign * kWideAlign;
    return p;
  };
  const Scratch::Carve carve = [this](std::size_t n) {
    std::string err;
    void* p = prefill_arena_->Take(n, 0, &err);
    if (p == nullptr)
      throw std::runtime_error("nemochonk: wide prefill scratch: " + err);
    return p;
  };
  std::string why;
  if (counter == nullptr)
    prefill_arena_ = mem::ScratchArena::Reserve(
        stream ? kStreamedArenaBytes : kWideArenaBytes, &why);
  // Mapped later; a count adds only the pinned staging, which exists from the
  // load on.
  const bool counted_wide = counter != nullptr && mem::DemandMapped();
  if (stream) {
    // Streamed experts have several widths, whose memory the expert cache
    // gives back (MapStreamedWide); without demand mapping, passes stay
    // narrow.
    if (prefill_arena_ || counted_wide)
      for (const int rows : kStreamedWideRows) {
        if (counted_wide) {
          (void)scratch(rows, true, count, prefill_scratch_.get(), true);
          continue;
        }
        const std::size_t set = prefill_arena_->StartSet();
        if (stream_wide_.empty())
          wide_set_ = set;
        stream_wide_.push_back(
            scratch(rows, true, carve, prefill_scratch_.get(), true));
      }
  } else if (prefill_arena_) {
    wide_set_ = prefill_arena_->StartSet();
    wide_scratch_ =
        scratch(kPassRows, true, carve, prefill_scratch_.get(), false);
  } else if (counter == nullptr) {
    (void)Scratch(kPassRows, max_context_, true, count, prefill_scratch_.get());
    wide_bytes_ = bytes;
  } else if (counted_wide) {
    (void)scratch(kPassRows, true, count, prefill_scratch_.get(), false);
  }
  decode_scratch_ = scratch(kMaxBatchRows, false, {}, nullptr, stream);

  // Column copies of the relu2 down matrices for decode.
  for (auto& b : blocks_) {
    const hipk::Q8Matrix* down = Relu2Down(b);
    if (down == nullptr)
      continue;
    auto* qs = owned(Take<std::int8_t>(
        sink, static_cast<std::size_t>(down->n) * down->k, "column down"));
    auto* d = owned(
        Take<__half>(sink, static_cast<std::size_t>(down->n) * (down->k / 32),
                     "column down"));
    b.down_col = {qs, d, down->n, down->k};
    weight_bytes_ += hipk::ColQ8Bytes(down->n, down->k);
    if (col_scratch_bytes_ == 0) {
      col_scratch_bytes_ =
          hipk::ColGemvScratchBytes(static_cast<int>(C::kEmbd));
      col_scratch_ =
          owned(Take<float>(sink, col_scratch_bytes_ / 4, "column scratch"));
      weight_bytes_ += col_scratch_bytes_;
    }
  }
  // The scales by chunk, a sixteenth of the matrix, where they cannot take
  // the place of d (PackQ8Tails).
  ForChunkedScales([&](hipk::Q8Matrix& w) {
    if (w.tail)
      return;
    w.dc = owned(Take<__half>(sink, ChunkedScales(w), "chunked scales"));
    weight_bytes_ += ChunkedScales(w) * sizeof(__half);
  });
  if (stream) {
    constexpr std::size_t rows = kMaxBatchRows;
    constexpr std::size_t used = rows * C::kExpertsUsed;
    RoutePrediction& p = predict_;
    p.latn = owned(Take<float>(sink, rows * kLdLat, "route prediction"));
    p.upd = owned(Take<float>(sink, rows * kLdU, "route prediction"));
    p.xs = owned(Take<float>(sink, rows * kLdE, "route prediction"));
    p.logits = owned(Take<float>(sink, rows * C::kExperts, "route prediction"));
    p.wts = owned(Take<float>(sink, used, "route prediction"));
    p.ids = owned(Take<std::int32_t>(sink, used, "route prediction"));
    if (!sink.Pinned(&p.host, blocks_.size() * used * sizeof(std::int32_t),
                     "route prediction"))
      throw std::runtime_error("nemochonk: no memory for route prediction");
  }
  // Shared by GdpDecodeFused and GdpLayerMega (both leave it zeroed).
  gdp_sync_bytes_ =
      std::max({hipk::GdpDecodeSyncBytes(), hipk::GdpMegaSyncBytes(),
                hipk::GdpBatchSyncBytes()});
  gdp_sync_ = owned(Take<unsigned>(sink, gdp_sync_bytes_ / sizeof(unsigned),
                                   "GDP decode counters"));
  gdp_pairs_ = owned(Take<unsigned>(sink, 1, "GDP pair count"));
  down_done_ = owned(Take<unsigned>(sink, 1, "down block count"));
}

Engine::Need Engine::Count(std::size_t weights, std::size_t mtp_weights,
                           bool stream, bool managed) const {
  Engine counter;
  counter.config_ = config_;
  counter.max_context_ = max_context_;
  counter.blocks_ = blocks_;
  counter.gdp_blocks_ = gdp_blocks_;
  counter.mtp_eh_proj_ = mtp_eh_proj_;
  counter.mtp_loaded_ = mtp_weights != 0;
  // The scales of the released weights all have a code; the load finds out.
  for (auto& b : counter.blocks_)
    for (hipk::QuantMatrix* w :
         {&b.gdp_proj, &b.mqa_proj, &b.dense_up, &b.up_shexp, &b.latent_down})
      if (!w->is_q6)
        w->q8.tail = hipk::HasQ8TailRoom(w->q8);
  hip::CountingSink sink;
  counter.TakeBuffers(sink, stream, &sink);

  // The upload takes the MTP weights after the trunk's.
  std::size_t free_bytes = 0, total_bytes = 0;
  const bool heap =
      !managed && mem::MemGetInfo(&free_bytes, &total_bytes) == hipSuccess;
  const std::uint64_t trunk = managed ? hip::ManagedMemoryBytes(weights)
                                      : hip::DeviceHeapBytes(weights);
  const bool mtp_managed =
      mtp_weights != 0 &&
      (!heap || free_bytes < trunk ||
       hip::ChooseWeightPlacement(free_bytes - trunk, mtp_weights) ==
           hip::Placement::kManaged);
  const std::uint64_t mtp = mtp_managed ? hip::ManagedMemoryBytes(mtp_weights)
                                        : hip::DeviceHeapBytes(mtp_weights);
  const std::size_t growth = counter.demand_mapped_bytes();
  return {.weight_bytes = trunk + mtp,
          .managed_bytes = (managed ? trunk : 0) + (mtp_managed ? mtp : 0),
          .buffer_bytes = sink.bytes(),
          .host_bytes = sink.host_bytes(),
          .session_bytes = counter.session_bytes() - growth +
                           (counter.mtp_loaded_ ? 0 : kScreenInputBytes),
          .session_growth_bytes = growth,
          .streamed = stream};
}

void Engine::BuildSignHead() {
  using C = Config;
  // Drafts rank the vocabulary with the signs of the output head's strongest
  // columns (1 bit a weight) and rescore the best kShortlist rows in Q8; every
  // draft is still verified against the whole Q8 head.
  std::vector<float> energy(C::kEmbd);
  if (output_.is_q6)
    hipk::ColumnEnergy(stream_, output_.q6, mtp_hidden_);
  else
    hipk::ColumnEnergy(stream_, output_.q8, mtp_hidden_);
  Check(
      hipMemcpyAsync(energy.data(), mtp_hidden_, energy.size() * sizeof(float),
                     hipMemcpyDeviceToHost, stream_),
      "sign head");
  Check(hipStreamSynchronize(stream_), "sign head");
  std::vector<std::int32_t> dims(C::kEmbd);
  std::iota(dims.begin(), dims.end(), 0);
  std::stable_sort(dims.begin(), dims.end(),
                   [&](int a, int b) { return energy[a] > energy[b]; });
  dims.resize(hipk::kSignDims);
  std::sort(dims.begin(), dims.end());
  Check(hipMemcpyAsync(sign_dims_, dims.data(),
                       dims.size() * sizeof(std::int32_t),
                       hipMemcpyHostToDevice, stream_),
        "sign head");
  Check(hipStreamSynchronize(stream_), "sign head");
  if (output_.is_q6)
    hipk::BuildSignMatrix(stream_, output_.q6, sign_dims_, sign_bits_,
                          sign_scale_);
  else
    hipk::BuildSignMatrix(stream_, output_.q8, sign_dims_, sign_bits_,
                          sign_scale_);
  sign_head_ = {sign_bits_, sign_scale_, sign_dims_,
                static_cast<int>(C::kVocab)};
  Check(hipStreamSynchronize(stream_), "sign head");
}

void Engine::BuildScreenHead() {
  using C = Config;
  // The sketch is tightest with each column scaled by sqrt(rms of the head's
  // input there / rms of the column). The input's rms is estimated from the
  // weights: a fit (log scale) of 5,333 head inputs of prose and code by the
  // output norm's gain and the column's rms, and the columns furthest from
  // it by themselves (2953 carries the model's massive activation). Only the
  // speed depends on these numbers.
  constexpr float kGain = 2.36F, kColumn = 0.676F;
  constexpr std::pair<int, float> kOutliers[] = {
      {2953, 31.1F}, {2643, 5.65F}, {1573, 4.02F}, {729, 3.25F},
      {662, 3.18F},  {2186, 3.06F}, {466, 2.90F},  {1721, 2.77F}};
  std::vector<float> column(C::kEmbd), gain(C::kEmbd), mean(C::kEmbd);
  auto* energy = static_cast<float*>(screen_scratch_);
  if (output_.is_q6)
    hipk::ColumnEnergy(stream_, output_.q6, energy, energy + C::kEmbd);
  else
    hipk::ColumnEnergy(stream_, output_.q8, energy, energy + C::kEmbd);
  Check(hipMemcpyAsync(column.data(), energy, C::kEmbd * sizeof(float),
                       hipMemcpyDeviceToHost, stream_),
        "screen head");
  Check(hipMemcpyAsync(mean.data(), energy + C::kEmbd, C::kEmbd * sizeof(float),
                       hipMemcpyDeviceToHost, stream_),
        "screen head");
  Check(hipMemcpyAsync(gain.data(), output_norm_, C::kEmbd * sizeof(float),
                       hipMemcpyDeviceToHost, stream_),
        "screen head");
  Check(hipStreamSynchronize(stream_), "screen head");
  for (std::size_t i = 0; i < C::kEmbd; ++i) {
    const float rms = std::sqrt(column[i] * 16.0F / C::kVocab);
    column[i] = std::sqrt(std::pow(std::abs(gain[i]), kGain) *
                          std::pow(rms, kColumn - 1.0F));
  }
  for (const auto& [i, ratio] : kOutliers)
    column[i] *= std::sqrt(ratio);
  // Any positive factors do: keep them in a range that cannot overflow.
  std::vector<float> sorted = column;
  std::nth_element(sorted.begin(), sorted.begin() + C::kEmbd / 2, sorted.end());
  const float median = sorted[C::kEmbd / 2];
  for (float& f : column)
    f = median > 0.0F && std::isfinite(median) && std::isfinite(f)
            ? std::clamp(f / median, 1.0F / 32, 32.0F)
            : 1.0F;
  for (std::size_t i = 0; i < C::kEmbd; ++i)
    mean[i] *= column[i];
  screen_head_ = output_.is_q6
                     ? hipk::BuildScreen(stream_, output_.q6, column.data(),
                                         mean.data(), screen_sketch_)
                     : hipk::BuildScreen(stream_, output_.q8, column.data(),
                                         mean.data(), screen_sketch_);
  Check(hipStreamSynchronize(stream_), "screen head");
}

Engine::StateLayout Engine::DeclareState() const {
  StateLayout L;
  using C = Config;
  const std::size_t ctx = max_context_;
  for (const auto& b : config_.blocks) {
    if (b.mixer == Mixer::kMqa) {
      L.k.push_back(
          L.state.Context({.row_bytes = C::kHeadDim * 2, .rows = ctx}));
      L.v.push_back(
          L.state.Context({.row_bytes = C::kHeadDim * 2, .rows = ctx}));
      L.idx.push_back(
          L.state.Context({.row_bytes = C::kIdxDim * 2, .rows = ctx}));
      L.gdp.push_back(0);
      L.conv.push_back(0);
    } else {
      L.k.push_back(0);
      L.v.push_back(0);
      L.idx.push_back(0);
      L.gdp.push_back(L.state.Fixed(static_cast<std::size_t>(C::kGdpHeads) *
                                    C::kGdpValue * C::kGdpKey * 4));
      L.conv.push_back(L.state.Fixed(static_cast<std::size_t>(C::kGdpConv - 1) *
                                     C::kGdpChannels * 4));
    }
  }
  L.logits = L.state.Fixed(static_cast<std::size_t>(C::kVocab) * 4);
  L.lora_scratch = L.state.Fixed(hip::kLoraScratchBytes);
  L.lora_scratch_side = L.state.Fixed(hip::kLoraScratchBytes);
  if (mtp_loaded_) {
    L.mtp_k = L.state.Context({.row_bytes = C::kHeadDim * 2, .rows = ctx});
    L.mtp_v = L.state.Context({.row_bytes = C::kHeadDim * 2, .rows = ctx});
    L.mtp_idx = L.state.Context({.row_bytes = C::kIdxDim * 2, .rows = ctx});
    L.h_last = L.state.Fixed(static_cast<std::size_t>(C::kEmbd) * 4);
  }
  return L;
}

std::size_t Engine::session_bytes() const {
  const auto count =
      mem::DemandMapped() ? mem::StateBytes::kPages : mem::StateBytes::kSize;
  return DeclareState().state.Bytes(count);
}

std::size_t Engine::demand_mapped_bytes() const {
  if (!mem::DemandMapped())
    return 0;
  return DeclareState().state.ContextBytes(mem::StateBytes::kPages);
}

std::unique_ptr<Session> Engine::NewSession() {
  std::unique_ptr<Session> s(new Session());
  const StateLayout layout = DeclareState();
  std::string error;
  s->state_ = mem::SessionState::Create(layout.state, &error);
  if (!s->state_)
    throw std::runtime_error("nemochonk: session state: " + error);
  const auto& st = *s->state_;
  s->bytes_ = st.allocated_bytes();
  s->mqa.resize(config_.blocks.size());
  s->gdp.resize(config_.blocks.size());
  for (std::size_t i = 0; i < config_.blocks.size(); ++i) {
    if (config_.blocks[i].mixer == Mixer::kMqa) {
      s->mqa[i] = {st.data<__half>(layout.k[i]), st.data<__half>(layout.v[i]),
                   st.data<__half>(layout.idx[i])};
      s->regions_.push_back(st.region(layout.k[i]));
      s->regions_.push_back(st.region(layout.v[i]));
      s->regions_.push_back(st.region(layout.idx[i]));
    } else {
      s->gdp[i] = {st.data<float>(layout.gdp[i]),
                   st.data<float>(layout.conv[i])};
    }
  }
  s->logits_ = st.data<float>(layout.logits);
  s->lora_scratch_ = {st.data<float>(layout.lora_scratch),
                      hip::kLoraScratchFloats};
  s->lora_scratch_side_ = {st.data<float>(layout.lora_scratch_side),
                           hip::kLoraScratchFloats};
  if (mtp_loaded_) {
    s->mtp = {st.data<__half>(layout.mtp_k), st.data<__half>(layout.mtp_v),
              st.data<__half>(layout.mtp_idx)};
    s->mtp_regions_ = {st.region(layout.mtp_k), st.region(layout.mtp_v),
                       st.region(layout.mtp_idx)};
    s->h_last_ = st.data<float>(layout.h_last);
  } else {
    float* x = nullptr;
    Check(hip::AllocateDevice(&x, kScreenInputBytes), "screen head input");
    s->screen_x_ =
        std::shared_ptr<float>(x, [](float* p) { (void)hipFree(p); });
  }
  return s;
}

/// The trunk's experts by their uses on varied chat answers and documents, most
/// used first, as MoE layer * 512 + expert
/// (tools/expert_stream/rank_experts.py).
constexpr std::uint16_t kExpertRank[] = {
#include "src/models/nemochonk_nano/expert_rank.inc"
};
static_assert(std::size(kExpertRank) == 28 * Config::kExperts);

void Engine::CreateExpertStore(const std::vector<BlockWeights>& blocks,
                               std::uint64_t cache_bytes) {
  // The model's absolute offset space: its files back to back.
  std::vector<expert_stream::Shard> shards;
  const auto regions = reader_->GetMappedRegions();
  std::uint64_t at = 0;
  for (const auto& r : regions) {
    if (r.file_descriptor == platform::kInvalidFile)
      throw std::runtime_error(
          "nemochonk: streamed experts need the model's files");
    shards.push_back({r.file_descriptor, at, r.size});
    at += r.size;
  }
  const auto absolute = [&](Tensor t) {
    const auto* p = static_cast<const std::uint8_t*>(t->data);
    for (std::size_t i = 0; i < regions.size(); ++i) {
      const auto* base = static_cast<const std::uint8_t*>(regions[i].data);
      if (p >= base && p + t->size_bytes <= base + regions[i].size)
        return shards[i].offset + static_cast<std::uint64_t>(p - base);
    }
    throw std::runtime_error(
        "nemochonk: an expert tensor is outside the files");
  };
  expert_stream::Layout layout;
  layout.experts = Config::kExperts;
  layout.top_k = Config::kExpertsUsed;
  layout.pieces = 2;  // up, down: each expert's rows of 17-byte MXFP4 blocks
  layout.max_batch_tokens = static_cast<std::uint32_t>(kNarrowPassRows);
  for (const BlockWeights& b : blocks) {
    if (b.kind.ffn != Ffn::kMoe)
      continue;
    auto& pieces = layout.layers.emplace_back();
    for (Tensor t : {b.moe.up_exps, b.moe.down_exps}) {
      expert_stream::Piece piece;
      if (!expert_stream::FindPiece(
              shards.data(), static_cast<std::uint32_t>(shards.size()),
              absolute(t), t->size_bytes, Config::kExperts, &piece))
        throw std::runtime_error("nemochonk: cannot place the expert tensor " +
                                 std::string(t->name));
      pieces.push_back(piece);
    }
  }
  expert_stream::Policy policy;
  policy.cache_limit_bytes = cache_bytes;
  policy.ranking = expert_stream::RankingFromOrder(
      kExpertRank, std::size(kExpertRank), Config::kExperts);
  policy.ranking_source = "built-in ranking";
  policy.log_tag = "nemochonk";
  // OverlapExperts names nine of ten misses of the next block, so a decode
  // batch may read all its prefetch half holds.
  policy.decode_prefetch_experts = policy.prefetch_stage_rows / 2;
  if (const char* path = std::getenv("NEMOCHONK_EXPERT_TRACE"); path && *path)
    policy.trace_path = path;
  policy.narrow_rows = kStreamedNarrowRows;
  expert_store_ = expert_stream::Store::Create(layout, policy);
  if (!expert_store_)
    throw std::runtime_error("nemochonk: cannot create the expert store");
}

void Engine::CheckMoeFold(DeviceBlock& b) const {
  b.fold_up = b.fold_down = false;
  if (b.kind.ffn != Ffn::kMoe)
    return;
  const int experts = static_cast<int>(Config::kExperts);
  b.fold_up = hipk::Mxfp4ScaleRange(stream_, b.up_exps, experts).FoldExact();
  (void)hipk::TryPackMxfp4E2(stream_, b.up_exps, experts);
  b.fold_down =
      hipk::Mxfp4ScaleRange(stream_, b.down_exps, experts).FoldExact();
}

void Engine::CheckQ6Fold(DeviceBlock& b) const {
  const auto check = [&](hipk::QuantMatrix& m) {
    if (m.is_q6)
      m.q6.fold_ok = hipk::Q6ScaleFoldExact(stream_, m.q6);
  };
  check(b.gdp_proj);
  check(b.gdp_out);
  check(b.mqa_proj);
  check(b.mqa_out);
  check(b.idx_q_b);
  check(b.dense_up);
  check(b.dense_down);
  check(b.latent_down);
  check(b.latent_up);
  check(b.up_shexp);
  check(b.down_shexp);
}

void Engine::Mm(Scratch& sc, const hipk::QuantMatrix& w, const float* x,
                int ldx, float* y, int ldy, int rows, hipk::Epilogue ep) {
  if (sc.prefill)
    GemmQuant(stream_, w, x, ldx, y, ldy, rows, ep, kPrefillPrecision);
  else
    GemvQuant(stream_, w, x, ldx, y, ldy, rows, ep);
}

bool Engine::SiteUpdated(const hip::DeviceLoraPlan* plan, std::uint32_t site) {
  return plan != nullptr && site < plan->sites.size() &&
         !plan->sites[site].empty();
}

void Engine::ApplyLora(const Scratch& sc, const hip::DeviceLoraPlan* plan,
                       std::uint32_t site, const void* x, bool x_f16,
                       std::uint32_t x_pitch, float* y, std::uint32_t y_pitch,
                       int rows, hipStream_t stream) const {
  if (!SiteUpdated(plan, site) || rows <= 0)
    return;
  // Only one auxiliary stream applies LoRA per pass: idx_side_ during
  // resident prefill, side_ during decode. Neither may borrow main scratch.
  const bool on_side = stream != stream_;
  const auto regime =
      sc.prefill ? hip::LowRankRegime::Matrix : hip::LowRankRegime::SmallRows;
  ApplyProjectionLora(plan->sites[site], x, x_f16, x_pitch, y, y_pitch,
                      static_cast<std::uint32_t>(rows), regime,
                      on_side ? sc.lora_side : sc.lora_main, stream);
}

void Engine::ApplyMixerLora(
    const Scratch& sc, const hip::DeviceLoraPlan* plan, int il,
    std::initializer_list<std::pair<LoraSlot, int>> projections, const float* x,
    float* proj, int ld_proj, int rows) const {
  if (!plan || il < 0 || rows <= 0)
    return;
  std::array<ProjectionSlice, kMaxProjectionSlices> slices;
  std::size_t n = 0;
  for (const auto& [slot, offset] : projections)
    if (const auto site = BlockSite(il, slot); SiteUpdated(plan, site))
      slices.at(n++) = {plan->sites[site], static_cast<std::uint32_t>(offset)};
  ApplyProjectionLoras(
      {slices.data(), n}, x, false, kLdE, proj,
      static_cast<std::uint32_t>(ld_proj), static_cast<std::uint32_t>(rows),
      sc.prefill ? hip::LowRankRegime::Matrix : hip::LowRankRegime::SmallRows,
      sc.lora_main, stream_);
}

void Engine::ApplyMqaLora(const Scratch& sc, const hip::DeviceLoraPlan* plan,
                          int il, const float* x, int rows, bool with_q) const {
  if (with_q)
    ApplyMixerLora(sc, plan, il,
                   {{LoraSlot::kAttnQ, 0},
                    {LoraSlot::kAttnK, Fused::kMqaK},
                    {LoraSlot::kAttnV, Fused::kMqaV}},
                   x, sc.proj, Fused::kMqaRows, rows);
  else
    ApplyMixerLora(
        sc, plan, il,
        {{LoraSlot::kAttnK, Fused::kMqaK}, {LoraSlot::kAttnV, Fused::kMqaV}}, x,
        sc.proj, Fused::kMqaRows, rows);
}

std::span<const std::uint32_t> Engine::LoraLogitFlags(const HeadCheck& check,
                                                      int rows) const {
  if (rows < 1 || rows > kMaxBatchRows)
    throw std::logic_error("nemochonk: invalid LoRA check width");
  const auto count = static_cast<std::size_t>(rows);
  Check(hipMemsetAsync(host_dev_->lora_status, 0, count * sizeof(std::uint32_t),
                       stream_),
        "lora status");
  hip::CheckLoraLogits(check.values, host_dev_->lora_status, count, check.width,
                       stream_);
  Check(hipStreamSynchronize(stream_), "lora logits");
  return {host_out_->lora_status, count};
}

void Engine::CheckLoraLogits(const hip::DeviceLoraPlan* plan, HeadCheck check,
                             int rows) const {
  if (!plan)
    return;
  // PrefillRows can request the whole prompt, not just one decode batch.
  for (int i = 0; i < rows; i += kMaxBatchRows) {
    const auto flags = LoraLogitFlags(check, std::min(kMaxBatchRows, rows - i));
    check.values += static_cast<std::size_t>(kMaxBatchRows) * check.width;
    if (std::ranges::any_of(flags, [](auto flag) { return flag != 0; }))
      hip::ReportNonfiniteLora(nullptr);
  }
}

void Engine::FfnPair(Scratch& sc, const DeviceBlock& b, const float* x,
                     bool x_f16, int rows, hipStream_t st, int il,
                     const hip::DeviceLoraPlan* lora) {
  const bool dense = il >= 0 && b.kind.ffn == Ffn::kDense;
  const auto& up = dense ? b.dense_up : b.up_shexp;
  const auto& down = dense ? b.dense_down : b.down_shexp;
  const auto up_site =
      BlockSite(il, dense ? LoraSlot::kFfnUp : LoraSlot::kFfnUpShexp);
  const auto down_site =
      BlockSite(il, dense ? LoraSlot::kFfnDown : LoraSlot::kFfnDownShexp);
  const bool update_up = SiteUpdated(lora, up_site);
  // The fused prompt pair leaves its hidden rows in half precision.
  if (x_f16 && !update_up) {
    UpDownF16(st, up, down, x, sc.hid, sc.upd, rows);
    ApplyLora(sc, lora, down_site, sc.hid, true, kLdHid, sc.upd, kLdU, rows,
              st);
    return;
  }
  const auto ep = update_up ? hipk::Epilogue::kStore : hipk::Epilogue::kRelu2;
  if (x_f16)
    GemmQuant(st, up, reinterpret_cast<const _Float16*>(x), kLdE, sc.hid,
              kLdHid, rows, ep);
  else if (sc.prefill)
    GemmQuant(st, up, x, kLdE, sc.hid, kLdHid, rows, ep, kPrefillPrecision);
  else
    GemvQuant(st, up, x, kLdE, sc.hid, kLdHid, rows, ep);
  if (update_up) {
    ApplyLora(sc, lora, up_site, x, x_f16, kLdE, sc.hid, kLdHid, rows, st);
    ApplyRelu2(sc.hid, kLdHid, up.n(), rows, st);
  }
  if (sc.prefill) {
    GemmQuant(st, down, sc.hid, kLdHid, sc.upd, kLdU, rows,
              hipk::Epilogue::kStore, kPrefillPrecision);
  } else if (!down.is_q6 && b.down_col.qs != nullptr &&
             rows <= hipk::kColGemvTokens && b.down_col.n == down.n()) {
    unsigned* const done =
        side_concurrent_ && st == stream_ ? down_done_ : nullptr;
    const unsigned blocks = hipk::ColGemvQ8(
        st, b.down_col, sc.hid, kLdHid, sc.upd, kLdU, rows, col_scratch_, done);
    if (done != nullptr)
      down_queued_ += blocks;
  } else {
    GemvQuant(st, down, sc.hid, kLdHid, sc.upd, kLdU, rows,
              hipk::Epilogue::kStore);
  }
  ApplyLora(sc, lora, down_site, sc.hid, false, kLdHid, sc.upd, kLdU, rows, st);
}

Engine::HeadCheck Engine::Head(Scratch& sc, const float* x, float* logits,
                               int rows, std::optional<float> screen,
                               const hip::DeviceLoraPlan* plan) {
  const std::uint32_t out_site = LoraOutputSite(config_.n_layers);
  const bool update_out = SiteUpdated(plan, out_site);
  // The stock head's logits are finite exactly when its input is: finite
  // rows leave the output norm bounded, and the head reads every value.
  HeadCheck check{x, Config::kEmbd};
  // Only whole-prompt logit dumps (tests) take the GEMM.
  if (rows > kMaxBatchRows) {
    Mm(sc, output_, x, Config::kEmbd, logits, Config::kVocab, rows,
       hipk::Epilogue::kStore);
    if (update_out) {
      plan->Add(out_site, x, logits, rows, hip::LowRankRegime::Matrix, stream_);
      check = {logits, Config::kVocab};
    }
    return check;
  }
  const bool screened = screen && screen_head_.prefix != nullptr;
  // An adapter's update of the head comes first and on its own: a screened
  // logit is then the sum the full head computes, to the bit. The update also
  // reads every input value, and stays whole where a screened row has -inf.
  if (update_out) {
    float* const update = screened ? head_update_ : logits;
    Check(hipMemsetAsync(
              update, 0,
              static_cast<std::size_t>(rows) * Config::kVocab * sizeof(float),
              stream_),
          "lora head update");
    plan->Add(out_site, x, update, rows, hip::LowRankRegime::SmallRows,
              stream_);
    if (screened)
      check = {update, Config::kVocab};
  }
  if (screened) {
    static_assert(kMaxBatchRows <= hipk::kScreenRows);
    if (output_.is_q6)
      hipk::ScreenHead(stream_, output_.q6, screen_head_, x, Config::kEmbd,
                       logits, Config::kVocab, rows, screen_scratch_, *screen,
                       update_out ? head_update_ : nullptr);
    else
      hipk::ScreenHead(stream_, output_.q8, screen_head_, x, Config::kEmbd,
                       logits, Config::kVocab, rows, screen_scratch_, *screen,
                       update_out ? head_update_ : nullptr);
    return check;
  }
  // A request's logits (its last row, in-pass checkpoint rows) read the
  // head once per few rows: the GEMV, as in decode.
  GemvQuant(stream_, output_, x, Config::kEmbd, logits, Config::kVocab, rows,
            update_out ? hipk::Epilogue::kAdd : hipk::Epilogue::kStore);
  if (update_out)
    check = {logits, Config::kVocab};
  return check;
}

void Engine::MmRead(Scratch& sc, const hipk::QuantMatrix& w, const float* x,
                    bool x_f16, int ldx, float* y, int ldy, int rows,
                    hipk::Epilogue ep) {
  if (x_f16)
    GemmQuant(stream_, w, reinterpret_cast<const _Float16*>(x), ldx, y, ldy,
              rows, ep);
  else
    Mm(sc, w, x, ldx, y, ldy, rows, ep);
}

void Engine::MqaStoreKv(const DeviceBlock& b, Session::Mqa& m, Scratch& sc,
                        int rows, std::size_t pos0, const float* xa,
                        bool with_q, bool xq, int il,
                        const hip::DeviceLoraPlan* lora) {
  using C = Config;
  const hipStream_t st = stream_;
  if (with_q) {
    Mm(sc, b.mqa_proj, xa, kLdE, sc.proj, Fused::kMqaRows, rows,
       hipk::Epilogue::kStore);
  } else {
    // Rows [kMqaK, kMqaRows) of the fused matrix: each output row's
    // arithmetic does not depend on which rows a call computes.
    const hipk::QuantMatrix kv =
        b.mqa_proj.SliceRows(Fused::kMqaK, Fused::kMqaRows - Fused::kMqaK);
    Mm(sc, kv, xa, kLdE, sc.proj + Fused::kMqaK, Fused::kMqaRows, rows,
       hipk::Epilogue::kStore);
  }
  ApplyMqaLora(sc, lora, il, xa, rows, with_q);
  const int p0 = static_cast<int>(pos0);
  if (!sc.prefill) {
    hipk::MqaProjEpilogue(st, sc.proj, Fused::kMqaRows, Fused::kMqaK,
                          Fused::kMqaV, Fused::kMqaIdxK, m.k, m.v, m.idx, p0,
                          rows, b.idx_k_norm, b.idx_k_norm_b, xa, kLdE,
                          b.idx_q_norm, b.idx_q_norm_b, xq ? sc.xq : nullptr,
                          config_.ln_eps);
    return;
  }
  if (xq)
    hipk::LayerNorm(st, xa, kLdE, b.idx_q_norm, b.idx_q_norm_b, sc.xq, kLdE,
                    C::kEmbd, rows, config_.ln_eps);
  hipk::StoreF16Rows(st, sc.proj + Fused::kMqaK, Fused::kMqaRows, m.k,
                     C::kHeadDim, p0, rows);
  hipk::StoreF16Rows(st, sc.proj + Fused::kMqaV, Fused::kMqaRows, m.v,
                     C::kHeadDim, p0, rows);
  hipk::LayerNorm(st, sc.proj + Fused::kMqaIdxK, Fused::kMqaRows, b.idx_k_norm,
                  b.idx_k_norm_b, sc.idxk, C::kIdxDim, C::kIdxDim, rows,
                  config_.ln_eps);
  hipk::StoreF16Rows(st, sc.idxk, C::kIdxDim, m.idx, C::kIdxDim, p0, rows);
}

void Engine::MqaMixer(const DeviceBlock& b, Session::Mqa& m, Scratch& sc,
                      int rows, std::size_t pos0, const float* xa,
                      bool add_later, int il, const hip::DeviceLoraPlan* lora) {
  using C = Config;
  const hipStream_t st = stream_;
  const int p0 = static_cast<int>(pos0);
  const std::size_t n_kv = pos0 + static_cast<std::size_t>(rows);
  const bool sparse = n_kv > C::kIdxTopK;
  // Decode: the indexer's head weights (of xa only) on their own stream,
  // beside the projection (and the routed experts on side_).
  const bool side = sparse && !sc.prefill && idx_side_ != nullptr;
  if (side) {
    Check(hipEventRecord(fork_ev_, st), "indexer weights fork");
    Check(hipStreamWaitEvent(idx_side_, fork_ev_, 0), "indexer weights fork");
    hipk::GemvDense(idx_side_, b.idx_proj, xa, kLdE, sc.iw, C::kIdxHeads, rows);
    Check(hipEventRecord(idx_ev_, idx_side_), "indexer weights");
  }
  MqaStoreKv(b, m, sc, rows, pos0, xa, true, sparse, il, lora);
  if (sparse) {
    // Prompt passes pad the query rows (hipk::ActStride): rows a multiple of
    // 4 KiB apart share the GEMM's cache sets (1.5 -> 0.4 ms at 4,096 rows).
    Mm(sc, b.idx_q_b, sc.xq, sc.prefill ? kLdE : C::kEmbd, sc.iq,
       C::kIdxDim * C::kIdxHeads, rows, hipk::Epilogue::kStore);
    if (side)
      Check(hipStreamWaitEvent(st, idx_ev_, 0), "indexer weights");
    else
      hipk::GemvDense(st, b.idx_proj, xa, kLdE, sc.iw, C::kIdxHeads, rows);
    const float w_scale =
        1.0f / std::sqrt(static_cast<float>(C::kIdxDim * C::kIdxHeads));
    const auto run_dense = [&](int r_begin, int r_end) {
      const std::size_t ld = (n_kv + 3u) & ~std::size_t{3};
      const int chunk = static_cast<int>(std::clamp<std::size_t>(
          sc.score_floats / ld, 1, static_cast<std::size_t>(r_end - r_begin)));
      for (int r0 = r_begin; r0 < r_end; r0 += chunk) {
        const int nr = std::min(chunk, r_end - r0);
        const int kv = p0 + r0 + nr;
        const float* iq =
            sc.iq + static_cast<std::size_t>(r0) * C::kIdxDim * C::kIdxHeads;
        if (sc.prefill)
          hipk::IndexerScoresMma(st, iq, sc.iw + r0 * C::kIdxHeads, w_scale,
                                 m.idx, kv, p0 + r0, nr, sc.score,
                                 static_cast<int>(ld));
        else
          hipk::IndexerScores(st, iq, sc.iw + r0 * C::kIdxHeads, w_scale, m.idx,
                              kv, p0 + r0, nr, sc.score, static_cast<int>(ld),
                              sc.tree_mode);
        const std::size_t used =
            (static_cast<std::size_t>(nr) * ld + 3u) & ~std::size_t{3};
        const std::size_t need =
            (hipk::TopKScratchBytes(nr, kv) + sizeof(float) - 1) /
            sizeof(float);
        void* topk_scratch = (nr <= 8 && used + need <= sc.score_floats)
                                 ? static_cast<void*>(sc.score + used)
                                 : nullptr;
        hipk::TopK(st, sc.score, static_cast<int>(ld), p0 + r0, nr, C::kIdxTopK,
                   sc.sel + static_cast<std::size_t>(r0) * C::kIdxTopK,
                   sc.count + r0, topk_scratch);
      }
    };
    if (sc.prefill && p0 >= kFilterPromptFrom) {
      const int fchunk = p0 >= 393216 ? 256 : 512;
      for (int r0 = 0; r0 < rows; r0 += fchunk) {
        const int nr = std::min(fchunk, rows - r0);
        const int kv = p0 + r0 + nr;
        const float* iq =
            sc.iq + static_cast<std::size_t>(r0) * C::kIdxDim * C::kIdxHeads;
        if (!hipk::IndexerTopKFiltered(
                st, iq, sc.iw + r0 * C::kIdxHeads, w_scale, m.idx, kv, p0 + r0,
                nr, C::kIdxTopK, sc.score, sc.score_floats,
                sc.sel + static_cast<std::size_t>(r0) * C::kIdxTopK,
                sc.count + r0))
          run_dense(r0, r0 + nr);
      }
    } else if (!sc.prefill) {
      // The decode kernels' width: a longer copy's rows in two parts.
      constexpr int kPart = Engine::kMaxVerifyRows;
      for (int r0 = 0; r0 < rows; r0 += kPart) {
        const int nr = std::min(kPart, rows - r0);
        if (!FilterDecode(static_cast<std::size_t>(p0 + r0), nr) ||
            !hipk::IndexerTopKDecodeFiltered(
                st,
                sc.iq +
                    static_cast<std::size_t>(r0) * C::kIdxDim * C::kIdxHeads,
                sc.iw + r0 * C::kIdxHeads, w_scale, m.idx, p0 + r0 + nr,
                p0 + r0, nr, C::kIdxTopK, sc.score, sc.score_floats,
                sc.sel + static_cast<std::size_t>(r0) * C::kIdxTopK,
                sc.count + r0, sc.tree_mode))
          run_dense(r0, r0 + nr);
      }
    } else {
      run_dense(0, rows);
    }
  }
  if (sc.experts_held) {
    Check(hipEventRecord(fork_ev_, st), "experts fork");
    Check(hipStreamWaitEvent(side_, fork_ev_, 0), "experts fork");
    RunExperts(b, sc, rows, add_later, il, lora);
  }
  if (sc.prefill)
    hipk::AttentionPrefill(st, sc.proj, Fused::kMqaRows, m.k, m.v, p0, rows,
                           sparse ? sc.sel : nullptr,
                           sparse ? sc.count : nullptr, C::kIdxTopK, sc.o,
                           kAttentionPrecision, kLdQ);
  else
    hipk::Attention(st, sc.proj, Fused::kMqaRows, m.k, m.v, p0, rows,
                    sparse ? sc.sel : nullptr, sparse ? sc.count : nullptr,
                    C::kIdxTopK, sc.o, kLdQ, sc.score, sc.tree_mode, waits_);
  Mm(sc, b.mqa_out, sc.o, kLdQ, sc.upd, kLdU, rows, hipk::Epilogue::kStore);
  ApplyLora(sc, lora, BlockSite(il, LoraSlot::kMixerOut), sc.o, false, kLdQ,
            sc.upd, kLdU, rows, st);
}

void Engine::BatchMixer(const DeviceBlock& b, int il, Scratch& sc, int rows,
                        const hip::DeviceLoraPlan* lora) {
  using C = Config;
  const hipStream_t st = stream_;
  // Lane l's rows stand at its session's position; every per-lane call is
  // the one MqaMixer makes for that session's rows, so its bytes are equal.
  const auto row = [](auto* base, int r, std::size_t ld) {
    return base + static_cast<std::size_t>(r) * ld;
  };
  const auto lane_mqa = [&](const Lane& L) -> Session::Mqa& {
    return il < 0 ? L.s->mtp : L.s->mqa[il];
  };
  bool any_sparse = false;
  for (int l = 0; l < sc.nlanes; ++l) {
    const Lane& L = sc.lanes[l];
    any_sparse =
        any_sparse || L.pos0 + static_cast<std::size_t>(L.rows) > C::kIdxTopK;
  }
  // As in MqaMixer: the indexer's head weights on their own stream, beside
  // the projection.
  const bool side = any_sparse && idx_side_ != nullptr;
  if (side) {
    Check(hipEventRecord(fork_ev_, st), "indexer weights fork");
    Check(hipStreamWaitEvent(idx_side_, fork_ev_, 0), "indexer weights fork");
    hipk::GemvDense(idx_side_, b.idx_proj, sc.xa, kLdE, sc.iw, C::kIdxHeads,
                    rows);
    Check(hipEventRecord(idx_ev_, idx_side_), "indexer weights");
  }
  Mm(sc, b.mqa_proj, sc.xa, kLdE, sc.proj, Fused::kMqaRows, rows,
     hipk::Epilogue::kStore);
  ApplyMqaLora(sc, lora, il, sc.xa, rows, true);
  // Every lane's K/V/index rows (and the indexer query's LayerNorm) in one
  // launch.
  static_assert(kMaxVerifyBatch <= hipk::kMqaMaxLanes &&
                kMaxDecodeBatch <= hipk::kMqaMaxLanes &&
                kMaxVerifyBatch <= hipk::kAttnMaxLanes &&
                kMaxDecodeBatch <= hipk::kAttnMaxLanes &&
                kMaxVerifyBatch <= hipk::kBatchMaxLanes &&
                kMaxDecodeBatch <= hipk::kBatchMaxLanes &&
                kMaxVerifyBatch <= hipk::IdxScoreLanes::kMax &&
                kMaxDecodeBatch <= hipk::IdxScoreLanes::kMax &&
                hipk::IdxScoreLanes::kMax <= hipk::TopKLanes::kMax);
  hipk::MqaCacheLanes caches;
  for (int l = 0; l < sc.nlanes; ++l) {
    const Lane& L = sc.lanes[l];
    Session::Mqa& m = lane_mqa(L);
    caches.lane[caches.n++] = {m.k, m.v, m.idx, static_cast<int>(L.pos0),
                               L.row0};
  }
  hipk::MqaProjEpilogueLanes(
      st, sc.proj, Fused::kMqaRows, Fused::kMqaK, Fused::kMqaV, Fused::kMqaIdxK,
      caches, rows, b.idx_k_norm, b.idx_k_norm_b, sc.xa, kLdE, b.idx_q_norm,
      b.idx_q_norm_b, any_sparse ? sc.xq : nullptr, config_.ln_eps);
  if (any_sparse) {
    Mm(sc, b.idx_q_b, sc.xq, C::kEmbd, sc.iq, C::kIdxDim * C::kIdxHeads, rows,
       hipk::Epilogue::kStore);
    if (side)
      Check(hipStreamWaitEvent(st, idx_ev_, 0), "indexer weights");
    else
      hipk::GemvDense(st, b.idx_proj, sc.xa, kLdE, sc.iw, C::kIdxHeads, rows);
  }
  const float w_scale =
      1.0f / std::sqrt(static_cast<float>(C::kIdxDim * C::kIdxHeads));
  // Lanes scored by IndexerScores + TopK: all lanes' score rows at once
  // (lane by lane in sc.score), then one launch each for the scores and the
  // TopKSmall selections, when they fit.
  const auto score_ld = [](std::size_t n_kv) {
    return (n_kv + 3u) & ~std::size_t{3};
  };
  const auto plain = [&](const Lane& L) {
    const std::size_t n_kv = L.pos0 + static_cast<std::size_t>(L.rows);
    return n_kv > C::kIdxTopK && !FilterDecode(L.pos0, L.rows);
  };
  std::size_t lanes_used = 0;
  for (int l = 0; l < sc.nlanes; ++l) {
    const Lane& L = sc.lanes[l];
    if (plain(L))
      lanes_used += static_cast<std::size_t>(L.rows) *
                    score_ld(L.pos0 + static_cast<std::size_t>(L.rows));
  }
  const bool lanes_scores = lanes_used <= sc.score_floats;
  hipk::IdxScoreLanes scores;
  int score_row0[hipk::IdxScoreLanes::kMax]{};
  std::size_t score_off = 0;
  hipk::AttnLanes attn;
  for (int l = 0; l < sc.nlanes; ++l) {
    const Lane& L = sc.lanes[l];
    Session::Mqa& m = lane_mqa(L);
    const int p0 = static_cast<int>(L.pos0);
    const std::size_t n_kv = L.pos0 + static_cast<std::size_t>(L.rows);
    const bool sparse = n_kv > C::kIdxTopK;
    if (sparse && plain(L) && lanes_scores) {
      const std::size_t ld = score_ld(n_kv);
      score_row0[scores.n] = L.row0;
      scores.lane[scores.n++] = {row(sc.iq, L.row0, C::kIdxDim * C::kIdxHeads),
                                 row(sc.iw, L.row0, C::kIdxHeads),
                                 m.idx,
                                 static_cast<int>(n_kv),
                                 p0,
                                 L.rows,
                                 sc.score + score_off,
                                 static_cast<int>(ld)};
      score_off += static_cast<std::size_t>(L.rows) * ld;
    } else if (sparse) {
      if (FilterDecode(L.pos0, L.rows) &&
          hipk::IndexerTopKDecodeFiltered(
              st, row(sc.iq, L.row0, C::kIdxDim * C::kIdxHeads),
              row(sc.iw, L.row0, C::kIdxHeads), w_scale, m.idx,
              static_cast<int>(n_kv), p0, L.rows, C::kIdxTopK, sc.score,
              sc.score_floats, row(sc.sel, L.row0, C::kIdxTopK),
              sc.count + L.row0)) {
      } else {
        const std::size_t ld = (n_kv + 3u) & ~std::size_t{3};
        const int chunk = static_cast<int>(std::clamp<std::size_t>(
            sc.score_floats / ld, 1, static_cast<std::size_t>(L.rows)));
        for (int r0 = 0; r0 < L.rows; r0 += chunk) {
          const int nr = std::min(chunk, L.rows - r0);
          const int r = L.row0 + r0;
          hipk::IndexerScores(st, row(sc.iq, r, C::kIdxDim * C::kIdxHeads),
                              row(sc.iw, r, C::kIdxHeads), w_scale, m.idx,
                              p0 + r0 + nr, p0 + r0, nr, sc.score,
                              static_cast<int>(ld));
          const std::size_t used =
              (static_cast<std::size_t>(nr) * ld + 3u) & ~std::size_t{3};
          const std::size_t need =
              (hipk::TopKScratchBytes(nr, p0 + r0 + nr) + sizeof(float) - 1) /
              sizeof(float);
          void* topk_scratch = (nr <= 8 && used + need <= sc.score_floats)
                                   ? static_cast<void*>(sc.score + used)
                                   : nullptr;
          hipk::TopK(st, sc.score, static_cast<int>(ld), p0 + r0, nr,
                     C::kIdxTopK, row(sc.sel, r, C::kIdxTopK), sc.count + r,
                     topk_scratch);
        }
      }
    }
    attn.lane[attn.n++] = {m.k, m.v, p0, L.row0, L.rows, sparse};
  }
  if (scores.n > 0) {
    hipk::IndexerScoresLanes(st, scores, w_scale);
    hipk::TopKLanes small;
    for (int i = 0; i < scores.n; ++i) {
      const hipk::IdxScoreLane& S = scores.lane[i];
      small.lane[small.n++] = {S.score, S.ld, S.pos0, score_row0[i], S.rows};
    }
    // TopKSmall's lanes in one launch, the rest lane by lane (scratch after
    // every lane's scores).
    const unsigned done =
        hipk::TopKSmallLanes(st, small, C::kIdxTopK, sc.sel, sc.count);
    for (int i = 0; i < small.n; ++i) {
      if ((done >> i) & 1u)
        continue;
      const hipk::TopKLane& T = small.lane[i];
      const std::size_t need =
          (hipk::TopKScratchBytes(T.rows, T.pos0 + T.rows) + sizeof(float) -
           1) /
          sizeof(float);
      const std::size_t used = (score_off + 3u) & ~std::size_t{3};
      void* topk_scratch = (T.rows <= 8 && used + need <= sc.score_floats)
                               ? static_cast<void*>(sc.score + used)
                               : nullptr;
      hipk::TopK(st, T.score, T.ld, T.pos0, T.rows, C::kIdxTopK,
                 row(sc.sel, T.row0, C::kIdxTopK), sc.count + T.row0,
                 topk_scratch);
    }
  }
  // Every lane's attention in one launch when each lane's own call would
  // run AttentionSplitCombine; else lane by lane.
  if (!hipk::AttentionSplitCombineLanes(st, sc.proj, Fused::kMqaRows, attn,
                                        sc.sel, sc.count, C::kIdxTopK, sc.o,
                                        kLdQ, sc.score, waits_)) {
    for (int l = 0; l < sc.nlanes; ++l) {
      const Lane& L = sc.lanes[l];
      Session::Mqa& m = lane_mqa(L);
      const int p0 = static_cast<int>(L.pos0);
      const bool sparse =
          L.pos0 + static_cast<std::size_t>(L.rows) > C::kIdxTopK;
      hipk::Attention(st, row(sc.proj, L.row0, Fused::kMqaRows),
                      Fused::kMqaRows, m.k, m.v, p0, L.rows,
                      sparse ? row(sc.sel, L.row0, C::kIdxTopK) : nullptr,
                      sparse ? sc.count + L.row0 : nullptr, C::kIdxTopK,
                      row(sc.o, L.row0, kLdQ), kLdQ, sc.score, 0, waits_);
    }
  }
  Mm(sc, b.mqa_out, sc.o, kLdQ, sc.upd, kLdU, rows, hipk::Epilogue::kStore);
  ApplyLora(sc, lora, BlockSite(il, LoraSlot::kMixerOut), sc.o, false, kLdQ,
            sc.upd, kLdU, rows, st);
}

const hipk::QuantMatrix* Engine::NextInput(const DeviceBlock& b) const {
  if (&b < blocks_.data() || &b + 1 >= blocks_.data() + blocks_.size())
    return nullptr;  // the last block, or the MTP block
  const DeviceBlock& next = *(&b + 1);
  return next.kind.mixer == Mixer::kGdp ? &next.gdp_proj : &next.mqa_proj;
}

void Engine::PrefetchInput(const DeviceBlock& b, int rows) {
  // Wider passes have no idle DRAM there: their experts end last. Only paced
  // by down_done_ when ColGemvQ8 actually ran on b's down matrix.
  const hipk::QuantMatrix* const w = NextInput(b);
  if (!side_concurrent_ || side_ == nullptr || w == nullptr ||
      b.down_col.qs == nullptr || rows > hipk::kColGemvTokens)
    return;
  hipk::PrefetchRanges p;
  AddHead(p, *w, kPrefetchInputBytes);
  hipk::Prefetch(side_, p, down_done_, down_queued_);
}

void Engine::PrefetchAfterGdp(const DeviceBlock& b) {
  if (!side_concurrent_)
    return;
  hipk::PrefetchRanges p;
  if (b.kind.ffn == Ffn::kDense) {
    AddHead(p, b.dense_up, kPrefetchTailBytes);
  } else {
    AddHead(p, b.gdp_out, kPrefetchTailBytes);
    if (const hipk::QuantMatrix* const w = NextInput(b))
      AddHead(p, *w, kPrefetchInputBytes);
  }
  hipk::Prefetch(side_, p, gdp_pairs_, ++gdp_launches_ * hipk::kGdpMegaPairs);
}

bool Engine::QueueExperts(const DeviceBlock& b, Scratch& sc, int rows,
                          const float* xs, bool add_later, const float* mx,
                          bool routes_only, int il,
                          const hip::DeviceLoraPlan* lora) {
  if (sc.prefill || b.moe_layer >= 0 || side_ == nullptr || !sc.route_own)
    return false;
  Check(hipEventRecord(fork_ev_, stream_), "experts fork");
  Check(hipStreamWaitEvent(side_, fork_ev_, 0), "experts fork");
  if (mx != nullptr)
    hipk::RmsNorm(side_, mx, kLdU, b.pre_exp_norm, sc.xs, kLdE, Config::kEmbd,
                  rows, config_.rms_eps);
  // The router, its selection and latent_down as three launches: a
  // one-launch router that waits on its own blocks stalls beside the GDP
  // mixer's grid.
  Route(b, sc, rows, xs, side_);
  GemvQuant(side_, b.latent_down, xs, kLdE, sc.lat, Config::kLatent, rows,
            hipk::Epilogue::kStore);
  ApplyLora(sc, lora, BlockSite(il, LoraSlot::kLatentDown), xs, false, kLdE,
            sc.lat, Config::kLatent, rows, side_);
  if (!routes_only) {
    RunExperts(b, sc, rows, add_later, il, lora);
  } else if (side_concurrent_ && b.kind.mixer == Mixer::kMqa) {
    // The experts wait for the indexer's small launches, which leave the
    // DRAM idle.
    hipk::PrefetchRanges p;
    AddHead(p, b.mqa_out, kPrefetchInputBytes);
    hipk::Prefetch(side_, p);
  }
  return true;
}

void Engine::ExpertSlots(hipStream_t st, const hipk::Mxfp4Experts& up,
                         const hipk::Mxfp4Experts& down, Scratch& sc, int rows,
                         int il, const hip::DeviceLoraPlan* lora) {
  const auto updates =
      [&](LoraSlot slot) -> std::span<const hip::DeviceLoraPlan::Update> {
    const auto site = BlockSite(il, slot);
    if (!SiteUpdated(lora, site))
      return {};
    return lora->sites[site];
  };
  ProjectExpertSlots(st, up, down, sc.lat, sc.ids, sc.h, sc.yslot, rows,
                     updates(LoraSlot::kFfnUpExps),
                     updates(LoraSlot::kFfnDownExps));
}

void ProjectExpertSlots(
    hipStream_t st, const hipk::Mxfp4Experts& up,
    const hipk::Mxfp4Experts& down, const float* latent,
    const std::int32_t* routes, float* h, float* yslot, int rows,
    std::span<const hip::DeviceLoraPlan::Update> up_updates,
    std::span<const hip::DeviceLoraPlan::Update> down_updates) {
  using C = Config;
  // The prompt GEMMs keep h in packed, bucket-ordered halves. An expert
  // adapter needs F32 rows in token/slot order instead. Reuse a small slice
  // of h, keeping the grouping scan bounded and the scratch size unchanged.
  static_assert(Engine::kMaxBatchRows <= kExpertChunkRows);
  static_assert(kExpertChunkRows * C::kExpertsUsed <= hipk::kMoeEntries);
  static_assert(2 * kExpertChunkRows <= Engine::kNarrowPassRows);
  ForEachExpertChunk(rows, [&](int first, int n) {
    const int pairs = n * C::kExpertsUsed;
    const std::size_t offset = first * C::kExpertsUsed;
    const auto* ids = routes + offset;
    const float* lat = latent + first * C::kLatent;
    float* slots = yslot + offset * C::kLatent;
    hipk::MoeUp(st, up, lat, ids, h, n, up_updates.empty());
    if (!up_updates.empty()) {
      ApplyExpertUpLora(up_updates, lat, h, ids, n, C::kExpertsUsed, st);
      ApplyRelu2(h, C::kExpertFf, C::kExpertFf, pairs, st);
    }
    hipk::MoeDownSlots(st, down, h, ids, slots, n);
    // The combine applies the router weight once to the complete slot.
    if (!down_updates.empty())
      ApplyExpertDownLora(down_updates, h, slots, pairs, ids, st);
  });
}

void Engine::RunExperts(const DeviceBlock& b, Scratch& sc, int rows,
                        bool add_later, int il,
                        const hip::DeviceLoraPlan* lora) {
  sc.experts_held = false;
  ExpertSlots(side_, b.up_exps, b.down_exps, sc, rows, il, lora);
  hipk::MoeCombineNorm(side_, sc.yslot, sc.wts, b.routed_norm, sc.latn, kLdLat,
                       config_.rms_eps, rows);
  if (add_later) {
    GemvQuant(side_, b.latent_up, sc.latn, kLdLat, sc.lup, kLdU, rows,
              hipk::Epilogue::kStore);
    sc.upd_add = sc.lup;
  }
  Check(hipEventRecord(lat_ev_, side_), "experts");
}

void Engine::Route(const DeviceBlock& b, Scratch& sc, int rows, const float* xs,
                   hipStream_t on) {
  using C = Config;
  const hipStream_t st = on != nullptr ? on : stream_;
  if (sc.prefill)
    hipk::GemmBf16Split(st, b.router, xs, kLdE, sc.rlogits, C::kExperts, rows);
  else
    hipk::GemvDense(st, b.router, xs, kLdE, sc.rlogits, C::kExperts, rows);
  hipk::RouterSelect(st, sc.rlogits, b.router_bias,
                     config_.expert_weights_scale, sc.ids, sc.wts, rows);
}

void Engine::RouteEarly(const DeviceBlock& b, Scratch& sc, int rows) {
  if (b.moe_layer < 0)
    return;
  Route(b, sc, rows, sc.xs);
  Check(hipEventRecord(route_ev_, stream_), "routes");
}

void Engine::OverlapExperts(const DeviceBlock& b, Scratch& sc, int rows,
                            const hipk::Mxfp4Experts& up,
                            const hipk::Mxfp4Experts& down,
                            const std::int32_t* hit_ids) {
  using C = Config;
  const hipStream_t st = stream_;
  Check(hipStreamWaitEvent(st, lat_ev_, 0), "latent down");
  hipk::MoeUp(st, up, sc.lat, hit_ids, sc.h, rows);
  hipk::MoeDownSlots(st, down, sc.h, hit_ids, sc.yslot, rows);
  // The next MoE block: its router reads the streams this block leaves
  // (shortcut MoE), so with most of this block's experts cached the routes
  // follow from their update. A block without experts between the two is
  // left out.
  if (expert_store_->DecodePrefetchTasks() == 0)
    return;
  const DeviceBlock* next = nullptr;
  for (const DeviceBlock* n = &b + 1;
       n != blocks_.data() + blocks_.size() && next == nullptr; ++n)
    if (n->moe_layer >= 0)
      next = n;
  if (next == nullptr)
    return;
  const RoutePrediction& p = predict_;
  const float eps = config_.rms_eps;
  hipk::MoeCombineNorm(st, sc.yslot, sc.wts, b.routed_norm, p.latn, kLdLat, eps,
                       rows, hit_ids);
  GemvQuant(st, b.latent_up, p.latn, kLdLat, p.upd, kLdU, rows,
            hipk::Epilogue::kStore);
  Check(hipStreamWaitEvent(st, join_ev_, 0), "shared expert join");
  hipk::HcPeek2Read(st, sc.streams, rows, b.hc_attn_mix, b.hc_attn_write,
                    sc.upd2, b.hc_ffn_mix, b.hc_ffn_write, sc.upd, p.upd,
                    next->hc_moe_read, next->pre_exp_norm, p.xs, eps, kLdE,
                    kLdU);
  hipk::GemvDense(st, next->router, p.xs, kLdE, p.logits, C::kExperts, rows);
  hipk::RouterSelect(st, p.logits, next->router_bias,
                     config_.expert_weights_scale, p.ids, p.wts, rows);
  const std::size_t n = static_cast<std::size_t>(rows) * C::kExpertsUsed;
  std::int32_t* const host =
      p.host + static_cast<std::size_t>(next->moe_layer) * kMaxBatchRows *
                   C::kExpertsUsed;
  Check(hipMemcpyAsync(host, p.ids, n * sizeof(std::int32_t),
                       hipMemcpyDeviceToHost, st),
        "route prediction");
  const hipEvent_t ready = p.ready[static_cast<std::size_t>(next->moe_layer)];
  Check(hipEventRecord(ready, st), "route prediction");
  (void)expert_store_->Predict(static_cast<std::uint32_t>(next->moe_layer),
                               ready, host, static_cast<std::uint32_t>(n),
                               false, true);
}

const std::int32_t* Engine::PrepareExperts(const DeviceBlock& b, Scratch& sc,
                                           int rows, hipk::Mxfp4Experts* up,
                                           hipk::Mxfp4Experts* down,
                                           bool update_experts) {
  // A pass that does not continue the last one (a layered prefill between
  // decode steps, a new pass) reopens the store's prediction window.
  if (last_moe_layer_ < 0 || (last_moe_layer_ + 1) % moe_layers_ != b.moe_layer)
    expert_store_->Expect(static_cast<std::uint32_t>(b.moe_layer));
  // The routes were recorded before the mixer (RouteEarly): the store reads
  // the misses while the GPU runs the mixer queued after them.
  struct Work {
    Engine* e;
    const DeviceBlock* b;
    Scratch* sc;
    int rows;
    hipk::Mxfp4Experts *up, *down;
    const std::int32_t* left;
    std::exception_ptr error;
  } work{this, &b, &sc, rows, up, down, sc.ids, nullptr};
  const auto overlap = [](void* context, const expert_stream::Overlap* info) {
    Work& w = *static_cast<Work*>(context);
    if (info->hit_ids == nullptr)
      return true;
    w.up->table = static_cast<const void* const*>(info->table[0]);
    w.down->table = static_cast<const void* const*>(info->table[1]);
    // Nothing may unwind through the store while its workers read.
    try {
      w.e->OverlapExperts(*w.b, *w.sc, w.rows, *w.up, *w.down, info->hit_ids);
    } catch (...) {
      w.error = std::current_exception();
      return false;
    }
    w.left = info->miss_ids;
    return true;
  };
  // An adapted expert projection indexes factors by every route. Wait for
  // the complete table rather than passing -1 for previously computed hits.
  const bool split = !sc.prefill && side_ != nullptr && !update_experts;
  const void* tables[2] = {};
  const bool ok = expert_store_->Prepare(
      static_cast<std::uint32_t>(b.moe_layer), sc.ids,
      static_cast<std::uint32_t>(rows), tables, split ? +overlap : nullptr,
      &work, route_ev_, stream_);
  if (work.error)
    std::rethrow_exception(work.error);
  if (!ok)
    throw std::runtime_error(
        "nemochonk: cannot read the routed experts of "
        "MoE layer " +
        std::to_string(b.moe_layer));
  last_moe_layer_ = b.moe_layer;
  up->table = static_cast<const void* const*>(tables[0]);
  down->table = static_cast<const void* const*>(tables[1]);
  // A wide pass routes to nearly every expert of the next MoE block too, so
  // the drive reads some of its uncached ones while the GPU runs this block's
  // experts and the blocks up to that router.
  if (rows >= kPrefetchPassRows && b.moe_layer + 1 < moe_layers_) {
    static const std::vector<std::int32_t> every = [] {
      std::vector<std::int32_t> v(Config::kExperts);
      std::iota(v.begin(), v.end(), 0);
      return v;
    }();
    (void)expert_store_->Prefetch(
        static_cast<std::uint32_t>(b.moe_layer + 1), every.data(),
        static_cast<std::uint32_t>(every.size()), true);
  }
  return work.left;
}

void Engine::MoeFfn(const DeviceBlock& b, Scratch& sc, int rows,
                    const float* xf, bool xf_f16, const float* xs, int il,
                    const hip::DeviceLoraPlan* lora) {
  using C = Config;
  const hipStream_t st = stream_;
  const float eps = config_.rms_eps;
  const auto latent_down_site = BlockSite(il, LoraSlot::kLatentDown);
  const auto latent_site = BlockSite(il, LoraSlot::kLatentUp);
  const bool update_experts =
      SiteUpdated(lora, BlockSite(il, LoraSlot::kFfnUpExps)) ||
      SiteUpdated(lora, BlockSite(il, LoraSlot::kFfnDownExps));
  if (sc.routed) {
    // QueueExperts' experts run on side_: the shared expert here, then their
    // latent_up, unless the block's last write adds it.
    sc.routed = false;
    FfnPair(sc, b, xf, xf_f16, rows, st, il, lora);
    PrefetchInput(b, rows);
    Check(hipStreamWaitEvent(st, lat_ev_, 0), "routed experts");
    if (sc.upd_add == nullptr)
      GemvQuant(st, b.latent_up, sc.latn, kLdLat, sc.upd, kLdU, rows,
                hipk::Epilogue::kAdd);
    // The deferred output (lup) was written on side_ before lat_ev_.
    ApplyLora(sc, lora, latent_site, sc.latn, false, kLdLat,
              sc.upd_add ? sc.lup : sc.upd, kLdU, rows, st);
    return;
  }
  // Streamed experts: routed before the mixer (RouteEarly); their tables
  // come from the store.
  const bool streamed = b.moe_layer >= 0;
  hipk::Mxfp4Experts up_exps = b.up_exps, down_exps = b.down_exps;
  // The prompt GEMM of the experts reads F16 latents (the streamed one takes
  // no others): stored so by latent_down, or rounded once after its update,
  // to latn, which is free until the norm. Updated experts read F32 rows.
  const bool lat16_used = sc.prefill && !update_experts;
  const bool update_latent = SiteUpdated(lora, latent_down_site);
  auto* lat16 = reinterpret_cast<_Float16*>(update_latent ? sc.latn : sc.lat);
  const auto latent_down = [&](hipStream_t stream) {
    if (lat16_used && !update_latent) {
      GemmQuant(stream, b.latent_down, xs, kLdE, lat16, C::kLatent, rows);
      return;
    }
    if (sc.prefill)
      GemmQuant(stream, b.latent_down, xs, kLdE, sc.lat, C::kLatent, rows,
                hipk::Epilogue::kStore, kPrefillPrecision);
    else
      GemvQuant(stream, b.latent_down, xs, kLdE, sc.lat, C::kLatent, rows,
                hipk::Epilogue::kStore);
    ApplyLora(sc, lora, latent_down_site, xs, false, kLdE, sc.lat, C::kLatent,
              rows, stream);
    if (lat16_used)
      RoundToHalf(sc.lat, lat16, static_cast<std::size_t>(rows) * C::kLatent,
                  stream);
  };
  // The indexer stream is free in resident prefill and has no CU mask.
  // Decode uses side_. Join the latent first and the shared output later.
  const hipStream_t shared = sc.prefill ? idx_side_ : side_;
  const bool parallel = shared && (sc.prefill ? xf_f16 && !streamed : !xf_f16);
  if (parallel) {
    Check(hipEventRecord(fork_ev_, st), "shared expert fork");
    Check(hipStreamWaitEvent(shared, fork_ev_, 0), "shared expert fork");
    latent_down(shared);
    Check(hipEventRecord(lat_ev_, shared), "latent down");
    FfnPair(sc, b, xf, xf_f16, rows, shared, il, lora);
    Check(hipEventRecord(join_ev_, shared), "shared expert join");
  }
  const std::int32_t* ids = sc.ids;  // of the experts still to run
  if (streamed) {
    ids = PrepareExperts(b, sc, rows, &up_exps, &down_exps, update_experts);
  } else {
    Route(b, sc, rows, xs);
  }
  if (parallel)
    Check(hipStreamWaitEvent(st, lat_ev_, 0), "latent down");
  else
    latent_down(st);
  if (sc.prefill) {
    const auto fold = [](bool exact) {
      return exact ? hipk::ActPrecision::kF16Fold : kPrefillPrecision;
    };
    static_assert(kPrefillPrecision != hipk::ActPrecision::kF16x2,
                  "F16 latent: up at kF16 / kF16Fold");
    if (update_experts) {
      ExpertSlots(st, up_exps, down_exps, sc, rows, il, lora);
      hipk::MoeCombine(st, sc.yslot, sc.wts, sc.lat, rows);
    } else {
      hipk::MoeUpGemm(st, up_exps, lat16, sc.ids, sc.h, rows, sc.moe_scratch,
                      fold(b.fold_up));
      hipk::MoeDownGemm(st, down_exps, sc.h, sc.ids, sc.wts, sc.yslot, sc.lat,
                        rows, sc.moe_scratch, fold(b.fold_down));
    }
  } else if (update_experts) {
    ExpertSlots(st, up_exps, down_exps, sc, rows, il, lora);
    hipk::MoeCombineNorm(st, sc.yslot, sc.wts, b.routed_norm, sc.latn, kLdLat,
                         eps, rows);
  } else {
    hipk::MoeUp(st, up_exps, sc.lat, ids, sc.h, rows);
    hipk::MoeDown(st, down_exps, sc.h, ids, sc.wts, sc.yslot, b.routed_norm,
                  sc.latn, kLdLat, eps, rows);
  }
  // The normed latent only feeds latent_up: F16 in prompt passes.
  const bool latn_f16 =
      sc.prefill && kPrefillPrecision == hipk::ActPrecision::kF16;
  if (sc.prefill)
    hipk::RmsNorm(st, sc.lat, C::kLatent, b.routed_norm, sc.latn, kLdLat,
                  C::kLatent, rows, eps, latn_f16);
  if (parallel)
    Check(hipStreamWaitEvent(st, join_ev_, 0), "shared expert join");
  else
    FfnPair(sc, b, xf, xf_f16, rows, st, il, lora);
  MmRead(sc, b.latent_up, sc.latn, latn_f16, kLdLat, sc.upd, kLdU, rows,
         hipk::Epilogue::kAdd);
  ApplyLora(sc, lora, latent_site, sc.latn, latn_f16, kLdLat, sc.upd, kLdU,
            rows, st);
}

void Engine::Block(Session& s, Scratch& sc, int il, int rows,
                   std::size_t pos0) {
  using C = Config;
  const DeviceBlock& b = blocks_[il];
  const hip::DeviceLoraPlan* const lora = s.lora_.get();
  const hipStream_t st = stream_;
  const float eps = config_.rms_eps;
  const bool moe = b.kind.ffn == Ffn::kMoe;
  // HC reads that only prompt-pass GEMMs consume are stored as F16, which
  // those GEMMs round their inputs to anyway: the projection of a GDP block
  // (xa) and the FFN's first matrix (xf).
  const bool f16_reads =
      sc.prefill && !sc.log && kPrefillPrecision == hipk::ActPrecision::kF16;
  const auto gdp_input_adapted_at = [&](int idx) {
    if (lora == nullptr || idx < 0 || idx >= static_cast<int>(blocks_.size()))
      return false;
    if (blocks_[idx].kind.mixer != Mixer::kGdp)
      return false;
    const auto li = static_cast<std::uint32_t>(idx);
    return SiteUpdated(lora, LoraSite(li, LoraSlot::kAttnQ)) ||
           SiteUpdated(lora, LoraSite(li, LoraSlot::kAttnK)) ||
           SiteUpdated(lora, LoraSite(li, LoraSlot::kAttnV)) ||
           SiteUpdated(lora, LoraSite(li, LoraSlot::kAttnGate)) ||
           SiteUpdated(lora, LoraSite(li, LoraSlot::kSsmAlpha)) ||
           SiteUpdated(lora, LoraSite(li, LoraSlot::kSsmBeta));
  };
  const bool gdp_proj_adapted =
      b.kind.mixer == Mixer::kGdp && gdp_input_adapted_at(il);
  const bool gdp_out_adapted =
      SiteUpdated(lora, BlockSite(il, LoraSlot::kMixerOut));
  const auto xa_f16 = [&](int idx) {
    return f16_reads && blocks_[idx].kind.mixer == Mixer::kGdp &&
           !gdp_input_adapted_at(idx);
  };
  const auto apply_gdp_in = [&](float* proj) {
    ApplyMixerLora(sc, lora, il,
                   {{LoraSlot::kAttnQ, 0},
                    {LoraSlot::kAttnK, C::kGdpQ},
                    {LoraSlot::kAttnV, C::kGdpQ + C::kGdpK},
                    {LoraSlot::kAttnGate, Fused::kGdpGate},
                    {LoraSlot::kSsmAlpha, Fused::kGdpAlpha},
                    {LoraSlot::kSsmBeta, Fused::kGdpBeta}},
                   sc.xa, proj, Fused::kGdpRows, rows);
  };
  if (!sc.hc_read_ready)
    hipk::HcRead(st, sc.streams, rows, b.hc_attn_read, b.attn_norm, sc.xa,
                 moe ? b.hc_moe_read : nullptr, b.pre_exp_norm, sc.xs, eps,
                 kLdE, xa_f16(il));
  sc.hc_read_ready = false;
  // The routed experts read xs, made with the block's reads, not the mixer's
  // output: they run on side_ beside the mixer and the shared expert (MoeFfn
  // joins them).
  // One row: a mixer's projection alone keeps the DRAM busy, but not what
  // follows it, so the experts wait for that. (Beside the attention's small
  // launches they would also take every wave slot first.)
  const bool steering = lora != nullptr && lora->Steering();
  const bool add_later = il + 1 < static_cast<int>(blocks_.size()) && !steering;
  const bool hold =
      side_concurrent_ && !sc.prefill && rows == 1 && sc.lanes == nullptr;
  if (moe && !f16_reads)
    sc.routed =
        QueueExperts(b, sc, rows, sc.xs, add_later, nullptr, hold, il, lora);
  sc.experts_held = hold && moe && sc.routed;
  // The block's last write also makes the next block's reads.
  auto write_out = [&](const float* mix, const float* w) {
    if (il + 1 == static_cast<int>(blocks_.size())) {
      hipk::HcWrite(st, sc.streams, rows, mix, w, sc.upd, kLdU);
      return;
    }
    const DeviceBlock& nb = blocks_[il + 1];
    const bool nmoe = nb.kind.ffn == Ffn::kMoe;
    hipk::HcWriteRead(st, sc.streams, rows, mix, w, sc.upd, nb.hc_attn_read,
                      nb.attn_norm, sc.xa, nmoe ? nb.hc_moe_read : nullptr,
                      nb.pre_exp_norm, sc.xs, eps, kLdE, kLdU, xa_f16(il + 1));
    sc.hc_read_ready = true;
  };
  // Shortcut MoE: the router reads the streams the mixer reads, not its
  // output, so a streamed block routes first and its experts are read from
  // the drive while the mixer runs (PrepareExperts).
  if (moe)
    RouteEarly(b, sc, rows);
  // Decode and verification GDP mixer in one launch: the projection and
  // GdpDecodeFused's work; with one row also gdp_out and, when the block has
  // an FFN and a next block, the deferred HC write/read.
  auto mega = hipk::GdpMegaRan::kNo;
  // In a verification the GDP blocks' rows are recorded: their projection,
  // conv and g go to the block's row log in place of the scratch, with the
  // recurrence's delta. Only the launches of GdpLayerMega, GdpDecodeFused and
  // GdpBatchMega write it and take replays.
  hipk::GdpRowLog log{sc.proj, sc.conv, nullptr, sc.g};
  if (b.kind.mixer == Mixer::kGdp && sc.log)
    log = RowLog(logs_, gdp_ordinal_[il], sc.log_side);
  const auto gdp_mega = [&](Session::Gdp& g) {
    hipk::GdpMegaArgs a;
    a.rows = rows;
    a.proj_w = b.gdp_proj;
    a.x = sc.xa;
    a.ldx = kLdE;
    a.proj = log.proj;
    a.ld_proj = Fused::kGdpRows;
    a.hist = g.conv;
    a.replay = ReplayOf(sc.replay[0], gdp_ordinal_[il]);
    a.conv_w = b.gdp_conv;
    a.conv = log.conv;
    a.delta = log.delta;
    a.tree_mode = sc.tree_mode;
    a.alpha_off = Fused::kGdpAlpha;
    a.beta_off = Fused::kGdpBeta;
    a.a = b.gdp_a;
    a.dt_bias = b.gdp_dt_bias;
    a.beta = sc.beta;
    a.g = log.g;
    a.state = g.state;
    a.out = sc.o;
    a.ldo = kLdGdp;
    a.gate = log.proj + Fused::kGdpGate;
    a.ld_gate = Fused::kGdpRows;
    a.norm = b.gdp_norm;
    a.eps = eps;
    a.sync = gdp_sync_;
    a.waits = waits_;
    // An updated output projection follows the launch.
    if (b.kind.ffn != Ffn::kNone && !gdp_out_adapted &&
        il + 1 < static_cast<int>(blocks_.size())) {
      a.out_w = b.gdp_out;
      a.y = sc.upd;
      a.ldy = kLdU;
      a.streams = sc.streams;
      a.mix = b.hc_attn_mix;
      a.write = b.hc_attn_write;
      a.hc_read = b.hc_ffn_read;
      a.hc_norm = b.ffn_norm;
      a.xf = sc.xf;
      a.ldxf = kLdE;
      a.hc_eps = eps;
    }
    // Blocks without routed experts leave side_ and, once the projection is
    // read, the DRAM idle.
    const bool ahead = side_concurrent_ && b.kind.ffn != Ffn::kMoe &&
                       side_ != nullptr && rows <= hipk::kColGemvTokens;
    a.pairs_done = sc.experts_held || ahead ? gdp_pairs_ : nullptr;
    mega = hipk::GdpLayerMega(st, a);
    if (ahead && mega != hipk::GdpMegaRan::kNo)
      PrefetchAfterGdp(b);
    return mega != hipk::GdpMegaRan::kNo;
  };
  // Batched lanes: the projection and every lane's conv, prep, recurrence
  // and gated norm in one launch.
  const auto gdp_batch = [&]() {
    if (gdp_sync_ == nullptr || gdp_proj_adapted)
      return false;
    hipk::GdpBatchArgs a;
    a.rows = rows;
    a.nlanes = sc.nlanes;
    for (int l = 0; l < sc.nlanes; ++l) {
      const Lane& L = sc.lanes[l];
      a.lane[l] = {L.s->gdp[il].conv, L.s->gdp[il].state,
                   ReplayOf(sc.replay[l], gdp_ordinal_[il]), L.row0, L.rows};
    }
    a.proj_w = b.gdp_proj;
    a.x = sc.xa;
    a.ldx = kLdE;
    a.proj = log.proj;
    a.ld_proj = Fused::kGdpRows;
    a.conv_w = b.gdp_conv;
    a.conv = log.conv;
    a.delta = log.delta;
    a.alpha_off = Fused::kGdpAlpha;
    a.beta_off = Fused::kGdpBeta;
    a.a = b.gdp_a;
    a.dt_bias = b.gdp_dt_bias;
    a.beta = sc.beta;
    a.g = log.g;
    a.out = sc.o;
    a.ldo = kLdGdp;
    a.gate = log.proj + Fused::kGdpGate;
    a.ld_gate = Fused::kGdpRows;
    a.norm = b.gdp_norm;
    a.eps = eps;
    a.sync = gdp_sync_;
    a.waits = waits_;
    return hipk::GdpBatchMega(st, a);
  };
  if (b.kind.mixer == Mixer::kGdp) {
    auto& g = s.gdp[il];
    // In-pass checkpoints: the conv history at each boundary (before the
    // conv moves it on), then the state after each boundary's last row.
    hipk::RowCaptures cap;
    const auto ord = static_cast<std::size_t>(gdp_ordinal_[il]);
    const auto gdp = static_cast<std::size_t>(gdp_blocks_);
    cap.n = sc.captures;
    for (int k = 0; k < sc.captures; ++k) {
      cap.rows[k] = sc.capture_rows[k];
      cap.dst[k] = cp_conv_ + (k * gdp + ord) * kGdpConvFloats;
    }
    bool fused = false;  // GdpDecodeFused ran prep, recurrence and norm
    if (xa_f16(il)) {
      // The projection with the conv in its epilogue.
      GemmQuantGdpConv(st, b.gdp_proj, reinterpret_cast<const _Float16*>(sc.xa),
                       kLdE, sc.proj, Fused::kGdpRows, b.gdp_conv, g.conv,
                       sc.conv, C::kGdpChannels, C::kGdpQ + C::kGdpK, rows,
                       sc.captures > 0 ? &cap : nullptr);
    } else if (sc.prefill && !gdp_proj_adapted) {
      GemmQuantGdpConv(st, b.gdp_proj, sc.xa, kLdE, sc.proj, Fused::kGdpRows,
                       b.gdp_conv, g.conv, sc.conv, C::kGdpChannels,
                       C::kGdpQ + C::kGdpK, rows,
                       sc.captures > 0 ? &cap : nullptr);
    } else if (sc.lanes != nullptr && gdp_batch()) {
      fused = true;
    } else if (sc.lanes != nullptr && sc.log) {
      // Logged lanes with an adapted input projection (or a batch shape
      // GdpBatchMega declines): project all rows, add the updates, then run
      // each lane's logged recurrence on its own history and state.
      float* const proj = log.proj;
      Mm(sc, b.gdp_proj, sc.xa, kLdE, proj, Fused::kGdpRows, rows,
         hipk::Epilogue::kStore);
      apply_gdp_in(proj);
      for (int l = 0; l < sc.nlanes; ++l) {
        const Lane& L = sc.lanes[l];
        const std::size_t t = static_cast<std::size_t>(L.row0);
        const float* const lane_proj = proj + t * Fused::kGdpRows;
        if (!hipk::GdpDecodeFused(
                st, lane_proj, Fused::kGdpRows, L.s->gdp[il].conv, b.gdp_conv,
                log.conv + t * hipk::kGdpLogConv, C::kGdpChannels, L.rows,
                sc.tree_mode, Fused::kGdpAlpha, Fused::kGdpBeta, b.gdp_a,
                b.gdp_dt_bias, sc.beta + t * C::kGdpBeta,
                log.g + t * hipk::kGdpLogG, L.s->gdp[il].state,
                sc.o + t * kLdGdp, kLdGdp, lane_proj + Fused::kGdpGate,
                Fused::kGdpRows, b.gdp_norm, eps, gdp_sync_,
                ReplayOf(sc.replay[l], gdp_ordinal_[il]),
                log.delta + t * hipk::kGdpLogDelta, waits_))
          throw std::logic_error("nemochonk: verification rows out of range");
      }
      fused = true;
    } else if (sc.lanes != nullptr) {
      // Each lane's conv on its own session's history, as that session's
      // Decode or Verify of the lane's rows.
      float* const proj = log.proj;
      Mm(sc, b.gdp_proj, sc.xa, kLdE, proj, Fused::kGdpRows, rows,
         hipk::Epilogue::kStore);
      apply_gdp_in(proj);
      for (int l = 0; l < sc.nlanes; ++l) {
        const Lane& L = sc.lanes[l];
        const auto t = static_cast<std::size_t>(L.row0);
        hipk::GdpConv(st, proj + t * Fused::kGdpRows, Fused::kGdpRows,
                      L.s->gdp[il].conv, b.gdp_conv,
                      sc.conv + t * C::kGdpChannels, C::kGdpChannels, L.rows);
      }
    } else if (!sc.prefill && sc.captures == 0 && gdp_sync_ != nullptr &&
               !gdp_proj_adapted && !steering && gdp_mega(g)) {
      fused = true;
    } else if (!sc.prefill && sc.captures == 0 && gdp_sync_ != nullptr) {
      // Decode and verification: the projection, then conv, prep,
      // recurrence and gated norm in one launch.
      Mm(sc, b.gdp_proj, sc.xa, kLdE, log.proj, Fused::kGdpRows, rows,
         hipk::Epilogue::kStore);
      apply_gdp_in(log.proj);
      if (!hipk::GdpDecodeFused(
              st, log.proj, Fused::kGdpRows, g.conv, b.gdp_conv, log.conv,
              C::kGdpChannels, rows, sc.tree_mode, Fused::kGdpAlpha,
              Fused::kGdpBeta, b.gdp_a, b.gdp_dt_bias, sc.beta, log.g, g.state,
              sc.o, kLdGdp, log.proj + Fused::kGdpGate, Fused::kGdpRows,
              b.gdp_norm, eps, gdp_sync_,
              ReplayOf(sc.replay[0], gdp_ordinal_[il]), log.delta, waits_))
        throw std::logic_error("nemochonk: decode rows out of range");
      fused = true;
    } else {
      float* const proj = log.proj;
      Mm(sc, b.gdp_proj, sc.xa, kLdE, proj, Fused::kGdpRows, rows,
         hipk::Epilogue::kStore);
      apply_gdp_in(proj);
      if (sc.captures > 0)
        hipk::GdpConvCapture(st, proj, Fused::kGdpRows, g.conv, C::kGdpChannels,
                             cap);
      hipk::GdpConv(st, proj, Fused::kGdpRows, g.conv, b.gdp_conv, log.conv,
                    C::kGdpChannels, rows);
    }
    for (int k = 0; k < sc.captures; ++k)
      cap.dst[k] = cp_state_ + (k * gdp + ord) * kGdpStateFloats;
    if (!fused)
      hipk::GdpPrep(st, log.proj, Fused::kGdpRows, Fused::kGdpAlpha,
                    Fused::kGdpBeta, b.gdp_a, b.gdp_dt_bias, sc.beta, log.g,
                    rows);
    if (fused) {
      // Done in GdpDecodeFused.
    } else if (sc.lanes != nullptr) {
      for (int l = 0; l < sc.nlanes; ++l) {
        const Lane& L = sc.lanes[l];
        const auto t = static_cast<std::size_t>(L.row0);
        hipk::GdpRecur(st, L.s->gdp[il].state, sc.conv + t * C::kGdpChannels,
                       sc.beta + t * C::kGdpBeta, sc.g + t * C::kGdpHeads,
                       sc.o + t * kLdGdp, L.rows, kLdGdp);
      }
    } else {
      const auto recur = sc.prefill ? hipk::GdpRecurPrefill : hipk::GdpRecur;
      recur(st, g.state, sc.conv, sc.beta, sc.g, sc.o, rows, kLdGdp,
            sc.captures > 0 ? &cap : nullptr);
    }
    // In prompt passes the gated norm goes to xf as F16 (xf is free until
    // the FFN read): only gdp_out reads it, which rounds it to F16 anyway.
    float* o16 = f16_reads ? sc.xf : nullptr;
    if (!fused)
      hipk::GdpGateNorm(st, sc.o, log.proj + Fused::kGdpGate, Fused::kGdpRows,
                        b.gdp_norm, rows, eps, kLdGdp,
                        reinterpret_cast<_Float16*>(o16));
    if (sc.final_ranges >= 0 && il + 1 == static_cast<int>(blocks_.size()) &&
        o16 != nullptr && b.kind.ffn == Ffn::kDense) {
      FinishRows(b, sc, reinterpret_cast<const _Float16*>(o16));
      return;
    }
    if (sc.experts_held) {
      if (mega != hipk::GdpMegaRan::kNo)
        hipk::GdpWaitPairs(side_, gdp_pairs_,
                           ++gdp_launches_ * hipk::kGdpMegaPairs);
      RunExperts(b, sc, rows, add_later, il, lora);
    }
    if (mega != hipk::GdpMegaRan::kAll) {
      MmRead(sc, b.gdp_out, o16 != nullptr ? o16 : sc.o, o16 != nullptr, kLdGdp,
             sc.upd, kLdU, rows, hipk::Epilogue::kStore);
      ApplyLora(sc, lora, BlockSite(il, LoraSlot::kMixerOut), o16 ? o16 : sc.o,
                o16 != nullptr, kLdGdp, sc.upd, kLdU, rows, st);
    }
  } else if (sc.lanes != nullptr) {
    BatchMixer(b, il, sc, rows, lora);
  } else {
    MqaMixer(b, s.mqa[il], sc, rows, pos0, sc.xa, add_later, il, lora);
  }
  const auto steer_write = [&](LoraSlot slot) {
    if (lora == nullptr)
      return;
    const std::uint32_t site = LoraSite(static_cast<std::uint32_t>(il), slot);
    if (lora->Steers(site))
      lora->Steer(
          site, sc.upd,
          hip::SteeringRows{static_cast<std::uint32_t>(rows), C::kEmbd, kLdU},
          st);
  };
  steer_write(LoraSlot::kMixerOut);
  if (b.kind.ffn == Ffn::kNone) {
    write_out(b.hc_attn_mix, b.hc_attn_write);
    return;
  }
  // Unless this is the last block, the mixer's write is not stored: the
  // block's last write applies it again, so the streams are read and written
  // once for both writes.
  const bool defer = il + 1 < static_cast<int>(blocks_.size());
  if (mega == hipk::GdpMegaRan::kAll) {
    std::swap(sc.upd, sc.upd2);  // GdpLayerMega's HcWriteReadDeferred
  } else if (defer) {
    hipk::HcWriteReadDeferred(st, sc.streams, rows, b.hc_attn_mix,
                              b.hc_attn_write, sc.upd, b.hc_ffn_read,
                              b.ffn_norm, sc.xf, eps, kLdE, kLdU, f16_reads);
    std::swap(sc.upd, sc.upd2);
  } else {
    hipk::HcWriteRead(st, sc.streams, rows, b.hc_attn_mix, b.hc_attn_write,
                      sc.upd, b.hc_ffn_read, b.ffn_norm, sc.xf, nullptr,
                      nullptr, nullptr, eps, kLdE, kLdU, f16_reads);
  }
  if (b.kind.ffn == Ffn::kDense) {
    FfnPair(sc, b, sc.xf, f16_reads, rows, st, il, lora);
    if (!sc.prefill)
      PrefetchInput(b, rows);
  } else {
    MoeFfn(b, sc, rows, sc.xf, f16_reads, sc.xs, il, lora);
  }
  steer_write(LoraSlot::kFfnDown);
  if (!defer) {
    write_out(b.hc_ffn_mix, b.hc_ffn_write);
    return;
  }
  const DeviceBlock& nb = blocks_[il + 1];
  const bool nmoe = nb.kind.ffn == Ffn::kMoe;
  hipk::HcWrite2Read(st, sc.streams, rows, b.hc_attn_mix, b.hc_attn_write,
                     sc.upd2, b.hc_ffn_mix, b.hc_ffn_write, sc.upd,
                     nb.hc_attn_read, nb.attn_norm, sc.xa,
                     nmoe ? nb.hc_moe_read : nullptr, nb.pre_exp_norm, sc.xs,
                     eps, kLdE, kLdU, xa_f16(il + 1), sc.upd_add);
  sc.upd_add = nullptr;
  std::swap(sc.upd, sc.upd2);
  sc.hc_read_ready = true;
}

void Engine::FinalRows(Scratch& sc, int rows, int logit_rows,
                       const hip::DeviceLoraPlan* lora) const {
  // The MTP head follows every row.
  sc.final_ranges = -1;
  if (!sc.prefill || mtp_loaded_)
    return;
  // FinishRows runs the last block's stock mixer output and dense FFN.
  if (lora != nullptr) {
    const auto last = static_cast<std::uint32_t>(blocks_.size() - 1);
    if (lora->Steering() ||
        SiteUpdated(lora, LoraSite(last, LoraSlot::kMixerOut)) ||
        SiteUpdated(lora, LoraSite(last, LoraSlot::kFfnUp)) ||
        SiteUpdated(lora, LoraSite(last, LoraSlot::kFfnDown)))
      return;
  }
  int n = 0;
  const int logits = rows - logit_rows;
  for (int k = 0; k < sc.captures; ++k)
    if (sc.capture_rows[k] < logits)
      sc.final_rows[n++] = {sc.capture_rows[k], 1};
  if (logit_rows > 0)
    sc.final_rows[n++] = {logits, logit_rows};
  // Each range reads the block's weights again: only for few of them.
  constexpr int kRowsPerRange = 256;
  if (n * kRowsPerRange <= rows)
    sc.final_ranges = n;
}

void Engine::FinishRows(const DeviceBlock& b, Scratch& sc,
                        const _Float16* mixed) {
  // The rest of the last block as Block runs it, on the ranges alone: no
  // kernel's row depends on the others of its launch. `mixed` shares xf's
  // memory, so its rows are read before any xf row is written.
  const hipStream_t st = stream_;
  const auto each = [&](auto f) {
    for (int i = 0; i < sc.final_ranges; ++i)
      f(static_cast<std::size_t>(sc.final_rows[i].first),
        sc.final_rows[i].count);
  };
  each([&](std::size_t r, int n) {
    GemmQuant(st, b.gdp_out, mixed + r * kLdGdp, kLdGdp, sc.upd + r * kLdU,
              kLdU, n, hipk::Epilogue::kStore);
  });
  each([&](std::size_t r, int n) {
    float* streams = sc.streams + r * Config::kStreams * Config::kEmbd;
    float* upd = sc.upd + r * kLdU;
    hipk::HcWriteRead(st, streams, n, b.hc_attn_mix, b.hc_attn_write, upd,
                      b.hc_ffn_read, b.ffn_norm, sc.xf, nullptr, nullptr,
                      nullptr, config_.rms_eps, kLdE, kLdU, true);
    UpDownF16(st, b.dense_up, b.dense_down, sc.xf, sc.hid, upd, n);
    hipk::HcWrite(st, streams, n, b.hc_ffn_mix, b.hc_ffn_write, upd, kLdU);
  });
}

void Engine::MtpRows(Session& s, Scratch& sc, const std::int32_t* tokens,
                     const float* h, int rows, std::size_t mpos0,
                     float* hidden_out, bool kv_only, std::int32_t token) {
  using C = Config;
  if (rows <= 0)
    return;
  const hipStream_t st = stream_;
  const float eps = config_.rms_eps;
  const DeviceBlock& b = mtp_block_;
  s.BackMtpRows(mpos0, mpos0 + static_cast<std::size_t>(rows));
  // x = eh_proj [enorm(embed) | hnorm(h)]; MTP row p embeds token p + 1.
  const std::size_t in0 = mpos0 + 1, in1 = in0 + static_cast<std::size_t>(rows);
  bool inputs = false;  // rows ApplyInputRows replaces
  for (const Session::InputRows& in : s.input_rows_)
    inputs = inputs || (in.first < in1 && in0 < in.first + in.count);
  if (tokens == nullptr && rows != 1)
    throw std::logic_error("nemochonk: MTP rows without their tokens");
  if (!inputs) {
    // A single token goes as a launch argument (no copy).
    MtpInputQuant(st, token_embd_, tokens, rows, sc.xf, h, mtp_enorm_,
                  mtp_hnorm_, sc.hid, kLdHid, eps, {{token}});
  } else {
    if (tokens == nullptr) {
      sc.CopyTokens(st, &token, 1);
      tokens = sc.tokens;
    }
    EmbedQuant(st, token_embd_, tokens, rows, sc.xf, 1);
    ApplyInputRows(s, sc.xf, 1, in0, rows);
    hipk::RmsNorm(st, sc.xf, C::kEmbd, mtp_enorm_, sc.hid, kLdHid, C::kEmbd,
                  rows, eps);
    hipk::RmsNorm(st, h, C::kEmbd, mtp_hnorm_, sc.hid + C::kEmbd, kLdHid,
                  C::kEmbd, rows, eps);
  }
  Mm(sc, mtp_eh_proj_, sc.hid, kLdHid, sc.mx, kLdU, rows,
     hipk::Epilogue::kStore);
  hipk::RmsNorm(st, sc.mx, kLdU, b.attn_norm, sc.xa, kLdE, C::kEmbd, rows, eps);
  if (kv_only) {
    // Rows nobody reads the output of: only their context rows matter.
    MqaStoreKv(b, s.mtp, sc, rows, mpos0, sc.xa, false);
    return;
  }
  // As in Block; MtpOutput adds their update.
  sc.routed = QueueExperts(b, sc, rows, sc.xs, true, sc.mx);
  const float* xs_w = sc.routed ? nullptr : b.pre_exp_norm;
  MqaMixer(b, s.mtp, sc, rows, mpos0, sc.xa);
  // mres = mx + upd (whole padded rows: the pad columns are added too and
  // never read), then xf and xs (RmsNorm of mres and of mx).
  hipk::MtpResidualNorm(st, sc.mx, sc.upd, sc.mres, kLdU, rows, b.ffn_norm,
                        sc.xf, xs_w, sc.xs, kLdE, eps);
  MoeFfn(b, sc, rows, sc.xf, false, sc.xs);
  // mres += upd; the last row's head norm to hidden_out.
  hipk::MtpOutput(st, sc.mres, sc.upd, kLdU, rows, mtp_head_norm_, hidden_out,
                  eps, false, sc.upd_add);
  sc.upd_add = nullptr;
}

void Engine::ApplyInputRows(const Session& s, float* dst, int copies,
                            std::size_t pos0, int rows) {
  using C = Config;
  const std::size_t end = pos0 + static_cast<std::size_t>(rows);
  constexpr std::size_t kRow = C::kEmbd * sizeof(float);
  for (const Session::InputRows& in : s.input_rows_) {
    const std::size_t a = std::max(in.first, pos0);
    const std::size_t b = std::min(in.first + in.count, end);
    if (a >= b)
      continue;
    const float* src = in.rows + (a - in.first) * C::kEmbd;
    float* row = dst + (a - pos0) * static_cast<std::size_t>(copies) * C::kEmbd;
    for (int c = 0; c < copies; ++c)
      Check(hipMemcpy2DAsync(row + static_cast<std::size_t>(c) * C::kEmbd,
                             kRow * static_cast<std::size_t>(copies), src, kRow,
                             kRow, b - a, hipMemcpyDeviceToDevice, stream_),
            "input rows");
  }
}

void Engine::MtpFollow(Session& s, Scratch& sc, std::size_t pos0, int keep) {
  using C = Config;
  // Row j of sc.xh_all / sc.tokens is position pos0 - 1 + j: the MTP row of
  // that position reads hidden j and token j.
  const std::size_t end = pos0 + static_cast<std::size_t>(keep) - 1;
  const std::size_t first = std::max(s.mtp_rows_, pos0 == 0 ? 0 : pos0 - 1);
  if (first < end) {
    const int j0 = static_cast<int>(first + 1 - pos0);
    // Row 0 is h_last: read in place for one row, else copied before the
    // pass's head reads.
    const float* h = sc.xh_all + static_cast<std::size_t>(j0) * C::kEmbd;
    if (j0 == 0 && keep == 1)
      h = s.h_last_;
    else if (j0 == 0)
      Check(hipMemcpyAsync(sc.xh_all, s.h_last_, C::kEmbd * sizeof(float),
                           hipMemcpyDeviceToDevice, stream_),
            "h_last");
    MtpRows(s, sc, sc.tokens + j0, h, keep - j0, first, nullptr, true);
  }
  s.mtp_rows_ = std::max(s.mtp_rows_, end);
  Check(hipMemcpyAsync(
            s.h_last_, sc.xh_all + static_cast<std::size_t>(keep) * C::kEmbd,
            C::kEmbd * sizeof(float), hipMemcpyDeviceToDevice, stream_),
        "h_last");
}

void Engine::Pass(Session& s, Scratch& sc, const std::int32_t* tokens_host,
                  int rows, int logit_rows, float* logits_out,
                  const PrefillYield* yield, bool follow) {
  using C = Config;
  const std::size_t pos0 = s.pos_;
  if (pos0 + static_cast<std::size_t>(rows) > max_context_)
    throw std::runtime_error("nemochonk: context full");
  std::optional<hip::DeviceLoraPlan::Submission> lora_submission;
  if (s.lora_) {
    sc.BindLoraScratch(s);
    lora_submission.emplace(*s.lora_, stream_);
  }
  s.BackRows(pos0, pos0 + static_cast<std::size_t>(rows));
  s.Record(pos0, tokens_host, rows);
  sc.CopyTokens(stream_, tokens_host, rows);
  // The session's kept rows of its last verification: decode and
  // verification passes apply them (from one log while a verification writes
  // the other), any other pass settles them.
  if (sc.log)
    NextLog();
  sc.log_side = log_side_;
  if (sc.prefill || sc.captures > 0)
    s.SettleRollback(false);
  sc.replay[0] = TakeReplay(s);
  EmbedQuant(stream_, token_embd_, sc.tokens, rows, sc.streams);
  if (s.lora_ != nullptr) {
    const std::uint32_t embed_site = LoraEmbeddingSite(config_.n_layers);
    if (SiteUpdated(s.lora_.get(), embed_site))
      ApplyEmbeddingPlan(s.lora_.get(), embed_site, sc.tokens, sc.streams,
                         C::kStreams * C::kEmbd, C::kStreams, rows, stream_);
  }
  ApplyInputRows(s, sc.streams, 3, pos0, rows);
  sc.hc_read_ready = false;
  sc.routed = false;
  sc.upd_add = nullptr;
  FinalRows(sc, rows, logit_rows, s.lora_.get());
  const int n = static_cast<int>(blocks_.size());
  const int groups = yield != nullptr ? std::clamp(yield->groups, 1, n) : 1;
  int next_group = 1;
  const bool cancellable = yield != nullptr && yield->cancelled;
  for (int il = 0; il < n; ++il) {
    Block(s, sc, il, rows, pos0);
    if (cancellable) {
      // Launches stay one block ahead of the device, so a cancellation
      // stops the pass within about two blocks; the arithmetic is unchanged.
      Check(hipEventRecord(cancel_ev_[il & 1], stream_), "cancel point");
      if (il > 0)
        SleepUntil(cancel_ev_[(il - 1) & 1], "cancel point");
      bool stop = false;
      try {
        stop = yield->cancelled();
      } catch (...) {
        stop = true;
      }
      if (stop) {
        // Nothing queued may outlive the pass: the next one reuses the
        // scratch.
        Check(hipStreamSynchronize(stream_), "cancel");
        throw PrefillCancelled();
      }
    }
    if (groups > 1 && next_group < groups &&
        il + 1 == next_group * n / groups) {
      ++next_group;
      FinishPrefill("prefill group");
      yield->yield();
    }
  }
  // The head read of every row the MTP head follows, else of the logit rows.
  const int head_rows = mtp_loaded_ ? rows : logit_rows;
  if (head_rows > 0) {
    const int r0 = rows - head_rows;
    const float* st =
        sc.streams + static_cast<std::size_t>(r0) * C::kStreams * C::kEmbd;
    hipk::HcRead(stream_, st, head_rows, hc_head_read_, output_norm_,
                 sc.xh + static_cast<std::size_t>(r0) * C::kEmbd, nullptr,
                 nullptr, nullptr, config_.rms_eps);
  }
  if (logit_rows > 0) {
    const int r0 = rows - logit_rows;
    const HeadCheck check =
        Head(sc, sc.xh + static_cast<std::size_t>(r0) * C::kEmbd, logits_out,
             logit_rows, sc.screen, s.lora_.get());
    if (logits_out == s.logits_)
      s.logits_screened_ = false;
    CheckLoraLogits(s.lora_.get(), check, logit_rows);
  }
  // In-pass checkpoints: the logits (and h_last) of each boundary's last row,
  // as a pass ending there makes them. The head's rows do not depend on how
  // many it computes, so one call reads its weights once for all of them.
  for (int k = 0; k < sc.captures; ++k) {
    const int r = sc.capture_rows[k];
    float* xr = sc.xh + static_cast<std::size_t>(r) * C::kEmbd;
    if (r < rows - head_rows)  // not read above
      hipk::HcRead(
          stream_,
          sc.streams + static_cast<std::size_t>(r) * C::kStreams * C::kEmbd, 1,
          hc_head_read_, output_norm_, xr, nullptr, nullptr, nullptr,
          config_.rms_eps);
    Check(hipMemcpyAsync(cp_h_last_ + static_cast<std::size_t>(k) * C::kEmbd,
                         xr, C::kEmbd * sizeof(float), hipMemcpyDeviceToDevice,
                         stream_),
          "checkpoint h_last");
  }
  if (sc.captures > 0) {
    const HeadCheck check = Head(sc, cp_h_last_, cp_logits_, sc.captures,
                                 std::nullopt, s.lora_.get());
    CheckLoraLogits(s.lora_.get(), check, sc.captures);
  }
  // The tokens move one row on for MtpFollow: token j is position pos0 + j,
  // the token MTP row pos0 - 1 + j reads, which is the pass's row j.
  s.pos_ = pos0 + static_cast<std::size_t>(rows);
  sc.replay[0] = {};
  if (mtp_loaded_ && follow)
    MtpFollow(s, sc, pos0, rows);
}

void Engine::Synchronize(const char* what) {
  Check(hipStreamSynchronize(stream_), what);
  if (TakeWaitError())
    throw std::runtime_error(
        std::string("nemochonk: a wait on the GPU ran out (") + what +
        "): the results of this step are wrong");
}

void Engine::Settle() noexcept {
  (void)hipStreamSynchronize(stream_);
  try {
    (void)TakeWaitError();
  } catch (...) {
    // The word stays set: the next step fails and tries again.
    (void)hipGetLastError();
  }
}

bool Engine::TakeWaitError() {
  auto word = std::atomic_ref<unsigned>(host_out_->wait_gave_up);
  if (word.load(std::memory_order_acquire) == 0)
    return false;
  server::Logger::Error(
      "nemochonk",
      "event=gpu_wait_gave_up: blocks of a launch did not run in time (the "
      "GPU queue was probably evicted); the requests of this step fail");
  // Blocks that came late raised counters that were already zeroed.
  hipk::ResetAttentionCounters(stream_);
  if (gdp_sync_ != nullptr)
    Check(hipMemsetAsync(gdp_sync_, 0, gdp_sync_bytes_, stream_),
          "wait counters");
  Check(hipStreamSynchronize(stream_), "wait counters");
  word.store(0, std::memory_order_release);
  return true;
}

void Engine::FinishPrefill(const char* what) {
  Check(hipEventRecord(pass_ev_, stream_), what);
  SleepUntil(pass_ev_, what);
  // Everything queued is done: this only retires the runtime's bookkeeping.
  Synchronize(what);
}

void Engine::Prefill(Session& s, std::span<const std::int32_t> tokens,
                     bool logits, const PrefillYield* yield) {
  std::size_t done = 0;
  try {
    while (done < tokens.size()) {
      std::size_t wanted = tokens.size() - done;
      if (expert_store_ && wanted > PassLimit())
        wanted = PromptPassRows(wanted);
      const int rows = static_cast<int>(PrefillPassRows(wanted));
      const bool last = done + rows == tokens.size();
      Pass(s, PrefillScratch(rows), tokens.data() + done, rows,
           last && logits ? 1 : 0, s.logits_, yield, true);
      done += rows;
    }
    FinishPrefill("prefill");
  } catch (...) {
    Settle();
    ReleasePrefillScratch();
    throw;
  }
}

bool Engine::WideFits() const {
  if (prefill_arena_ ? prefill_arena_->transient_mapped()
                     : wide_scratch_ != nullptr)
    return true;
  if (!prefill_arena_ && wide_bytes_ == 0)
    return false;
  // The set plus room for what the pass maps itself (its K/V rows) must fit
  // the device heap after the state promised to sessions, and, where device
  // pages are host RAM (demand mapping), leave the host its free floor.
  const std::size_t bytes =
      (prefill_arena_ ? prefill_arena_->transient_bytes(wide_set_)
                      : wide_bytes_) +
      kWideSpare;
  std::size_t free_bytes = 0, total_bytes = 0;
  if (mem::MemGetInfo(&free_bytes, &total_bytes) != hipSuccess) {
    (void)hipGetLastError();
    return false;
  }
  return free_bytes >= bytes &&
         (!prefill_arena_ ||
          mem::HostAvailableBytes() >= mem::HostFreeFloorBytes() + bytes);
}

bool Engine::AllocateWideScratch() {
  if (hipMalloc(&wide_block_, wide_bytes_) != hipSuccess) {
    (void)hipGetLastError();
    wide_block_ = nullptr;
    return false;
  }
  std::size_t used = 0;
  const Scratch::Carve carve = [this, &used](std::size_t bytes) {
    void* const p = static_cast<std::byte*>(wide_block_) + used;
    used += (bytes + kWideAlign - 1) / kWideAlign * kWideAlign;
    return p;
  };
  try {
    wide_scratch_ = std::make_unique<Scratch>(kPassRows, max_context_, true,
                                              carve, prefill_scratch_.get());
  } catch (...) {
    (void)hipFree(wide_block_);
    wide_block_ = nullptr;
    return false;
  }
  return true;
}

std::uint64_t Engine::StreamedEviction(std::size_t i) const {
  const std::uint64_t need = prefill_arena_->transient_bytes(wide_set_ + i) +
                             kWideSpare + expert_store_->FloorBytes();
  return need - std::min(need, expert_store_->AvailableBytes());
}

int Engine::StreamedWidthFor(std::size_t remaining, std::size_t limit,
                             std::size_t cover) const {
  std::vector<StreamedWidth> widths;
  for (std::size_t i = 0; i < stream_wide_.size(); ++i)
    widths.push_back(
        {static_cast<std::size_t>(stream_wide_[i]->rows), StreamedEviction(i)});
  const expert_stream::Stats stats = expert_store_->GetStats();
  return PlanStreamedWidth(remaining, limit, cover,
                           static_cast<std::size_t>(prefill_scratch_->rows),
                           widths, stats.cache_bytes, stats.total_expert_bytes);
}

bool Engine::MapStreamedWide(std::size_t rows) {
  std::size_t i = 0;
  while (i < stream_wide_.size() &&
         static_cast<std::size_t>(stream_wide_[i]->rows) < rows)
    ++i;
  if (i == stream_wide_.size())
    return false;
  if (prefill_arena_->transient_mapped()) {
    if (prefill_arena_->mapped_set() >= wide_set_ + i)
      return true;
    ReleasePrefillScratch();
  }
  prefill_arena_->FinishRelease();
  const std::uint64_t bytes = prefill_arena_->transient_bytes(wide_set_ + i);
  // The expert cache cannot make room in a GPU heap it does not live in.
  if (const auto heap = expert_stream::SmallHeapFreeBytes();
      heap && *heap < bytes + kWideSpare)
    return false;
  const std::uint64_t evict = StreamedEviction(i);
  std::uint64_t released = 0;
  if (evict > 0) {
    if (evict > expert_store_->GetStats().cache_bytes)
      return false;
    Synchronize("wide prefill scratch");  // no kernel reads the slots
    released = expert_store_->Release(evict);
    store_held_ = true;
  }
  const bool mapped = StreamedEviction(i) == 0 &&
                      prefill_arena_->MapTransient(nullptr, wide_set_ + i);
  server::Logger::Info("prefill",
                       std::string("event=wide_prefill_acquire mapped=") +
                           (mapped ? "1" : "0") +
                           " rows=" + std::to_string(stream_wide_[i]->rows) +
                           " wide_bytes=" + std::to_string(bytes) +
                           " released_bytes=" + std::to_string(released));
  if (!mapped)
    ReleasePrefillScratch();
  return mapped;
}

std::size_t Engine::PassLimit() const {
  return expert_store_ && stream_wide_.empty()
             ? static_cast<std::size_t>(prefill_scratch_->rows)
             : static_cast<std::size_t>(kPassRows);
}

std::size_t Engine::PromptPassRows(std::size_t remaining, std::size_t limit,
                                   std::size_t cover) const {
  if (expert_store_) {
    const std::size_t want = std::min({remaining, limit, PassLimit()});
    const auto narrow = static_cast<std::size_t>(prefill_scratch_->rows);
    if (want <= narrow || stream_wide_.empty())
      return std::min(want, narrow);
    // Scratch a pass of this prompt mapped stays until its last one.
    if (prefill_arena_->transient_mapped()) {
      const auto rows = static_cast<std::size_t>(
          stream_wide_[prefill_arena_->mapped_set() - wide_set_]->rows);
      if (rows >= cover)
        return std::min(want, rows);
    }
    const int i = StreamedWidthFor(remaining, limit, cover);
    return std::min(
        want, i < 0 ? narrow
                    : static_cast<std::size_t>(
                          stream_wide_[static_cast<std::size_t>(i)]->rows));
  }
  return PlanPassRows(remaining, limit, cover,
                      static_cast<std::size_t>(prefill_scratch_->rows),
                      PassLimit());
}

std::size_t Engine::SharedPassRows() const {
  return static_cast<std::size_t>(expert_store_ ? kStreamedSharedPassRows
                                                : kNarrowPassRows);
}

std::size_t Engine::PrefillPassRows(std::size_t wanted) {
  const auto narrow = static_cast<std::size_t>(prefill_scratch_->rows);
  wanted = std::min<std::size_t>(wanted, PassLimit());
  if (wanted <= narrow)
    return wanted;
  if (expert_store_)
    return MapStreamedWide(wanted) ? wanted : narrow;
  if (!prefill_arena_)
    return PreparePassRows(wanted) ? wanted : narrow;
  if (prefill_arena_->transient_mapped())
    return wanted;
  prefill_arena_->FinishRelease();
  if (WideFits() && prefill_arena_->MapTransient(nullptr, wide_set_))
    return wanted;
  return narrow;
}

bool Engine::PreparePassRows(std::size_t rows) {
  if (rows <= static_cast<std::size_t>(prefill_scratch_->rows))
    return true;
  if (rows > PassLimit())
    return false;
  if (expert_store_)
    return MapStreamedWide(rows);
  if (prefill_arena_)
    return WideFits();
  // The device can refuse what WideFits() admits (on Windows its free
  // memory leaves out other processes'): only an allocated scratch counts.
  return wide_scratch_ != nullptr || (WideFits() && AllocateWideScratch());
}

void Engine::ReleasePrefillScratch() noexcept {
  if (prefill_arena_ && prefill_arena_->transient_mapped())
    prefill_arena_->ReleaseTransient();
  if (!store_held_)
    return;
  store_held_ = false;
  try {
    (void)expert_store_->Restore();
  } catch (...) {  // the cache stays at the size it was held at
  }
}

Engine::Scratch& Engine::PrefillScratch(int rows) {
  if (rows <= prefill_scratch_->rows)
    return *prefill_scratch_;
  if (expert_store_ && prefill_arena_ && prefill_arena_->transient_mapped())
    if (Scratch& sc = *stream_wide_[prefill_arena_->mapped_set() - wide_set_];
        rows <= sc.rows)
      return sc;
  if (wide_scratch_ == nullptr || rows > wide_scratch_->rows ||
      (prefill_arena_ && !prefill_arena_->transient_mapped()))
    throw std::logic_error("nemochonk: wide prefill scratch not mapped");
  return *wide_scratch_;
}

bool Engine::CanCaptureInPass(std::size_t offset, std::size_t consumed,
                              std::size_t boundary) const {
  return consumed > 0 && consumed <= PassLimit() && offset < boundary &&
         boundary < offset + consumed && offset + consumed <= max_context_;
}

std::size_t Engine::PrefillCheckpointScratchBytes() const {
  const auto gdp = static_cast<std::size_t>(gdp_blocks_);
  return (gdp * (kGdpStateFloats + kGdpConvFloats) + Config::kVocab +
          (mtp_loaded_ ? Config::kEmbd : 0)) *
         sizeof(float);
}

void Engine::PrefillThrough(Session& s, std::span<const std::int32_t> tokens,
                            bool logits,
                            std::span<const std::size_t> boundaries,
                            const PrefillCheckpointConsumer& consume,
                            const PrefillYield* yield) {
  const std::size_t pos0 = s.pos_;
  if (boundaries.empty() ||
      boundaries.size() > static_cast<std::size_t>(kMaxPassCheckpoints) ||
      !consume)
    throw std::logic_error("nemochonk: invalid in-pass checkpoint request");
  for (std::size_t i = 0; i < boundaries.size(); ++i)
    if ((i > 0 && boundaries[i] <= boundaries[i - 1]) ||
        !CanCaptureInPass(pos0, tokens.size(), boundaries[i]))
      throw std::logic_error("nemochonk: invalid in-pass checkpoint boundary");
  if (PrefillPassRows(tokens.size()) < tokens.size())
    throw std::runtime_error(
        "nemochonk: no memory for the wide prefill scratch");
  Scratch& sc = PrefillScratch(static_cast<int>(tokens.size()));
  sc.captures = static_cast<int>(boundaries.size());
  for (std::size_t i = 0; i < boundaries.size(); ++i)
    sc.capture_rows[i] = static_cast<int>(boundaries[i] - pos0 - 1);
  try {
    Pass(s, sc, tokens.data(), static_cast<int>(tokens.size()), logits ? 1 : 0,
         s.logits_, yield, true);
  } catch (...) {
    sc.captures = 0;
    Settle();
    ReleasePrefillScratch();
    throw;
  }
  sc.captures = 0;
  FinishPrefill("prefill");
  const auto gdp = static_cast<std::size_t>(gdp_blocks_);
  for (std::size_t i = 0; i < boundaries.size(); ++i) {
    PrefillCheckpoint cp;
    cp.position = boundaries[i];
    cp.logits = cp_logits_ + i * Config::kVocab;
    cp.h_last = mtp_loaded_ ? cp_h_last_ + i * Config::kEmbd : nullptr;
    cp.gdp_state = cp_state_ + i * gdp * kGdpStateFloats;
    cp.gdp_conv = cp_conv_ + i * gdp * kGdpConvFloats;
    consume(i, cp);
  }
}

void Engine::Decode(Session& s, std::span<const std::int32_t> tokens,
                    float* logits_out, std::optional<float> screen) {
  const int rows = static_cast<int>(tokens.size());
  if (rows > decode_scratch_->rows)
    throw std::runtime_error("nemochonk: decode batch too wide");
  Scratch& sc = *decode_scratch_;
  // Only the session's own row is screened: other callers read every logit.
  sc.screen = logits_out == nullptr ? screen : std::nullopt;
  // Without `logits_out`, only the last row's logits (the session's one
  // row).
  try {
    Pass(s, sc, tokens.data(), rows, logits_out != nullptr ? rows : 1,
         logits_out != nullptr ? logits_out : s.logits_, nullptr, true);
  } catch (...) {
    sc.screen.reset();
    throw;
  }
  if (sc.screen && screen_head_.prefix != nullptr) {
    s.logits_screened_ = true;
    s.logits_margin_ = *sc.screen;
    if (!mtp_loaded_)  // with MTP, MtpFollow keeps it in h_last_
      Check(
          hipMemcpyAsync(
              s.screen_x_.get(),
              sc.xh + static_cast<std::size_t>(rows - 1) * Config::kEmbd,
              Config::kEmbd * sizeof(float), hipMemcpyDeviceToDevice, stream_),
          "screen head input");
  }
  sc.screen.reset();
}

void Engine::LanesPass(std::span<const Lane> lanes,
                       std::span<const std::int32_t> tokens, float* logits,
                       std::span<bool> lora_failed) {
  using C = Config;
  Scratch& sc = *decode_scratch_;
  const int rows = static_cast<int>(tokens.size());
  if (lanes.empty() || rows > sc.rows || rows > kMaxBatchRows)
    throw std::logic_error("nemochonk: batch rows");
  if (!lora_failed.empty() && lora_failed.size() != lanes.size())
    throw std::invalid_argument("nemochonk: LoRA failure lane count");
  int next = 0;
  for (std::size_t l = 0; l < lanes.size(); ++l) {
    const Lane& L = lanes[l];
    if (L.row0 != next || L.rows < 1)
      throw std::logic_error("nemochonk: batch lanes");
    if (l > 0 && !hip::DeviceLoraPlan::Compatible(lanes.front().s->lora_.get(),
                                                  L.s->lora_.get()))
      throw std::invalid_argument(
          "nemochonk: one batch cannot mix LoRA selections");
    next += L.rows;
    for (std::size_t q = 0; q < l; ++q)
      if (lanes[q].s == L.s)
        throw std::logic_error("nemochonk: a session twice in one batch");
    if (L.pos0 != L.s->pos_)
      throw std::logic_error("nemochonk: batch lane position");
    if (L.pos0 + static_cast<std::size_t>(L.rows) > max_context_)
      throw std::runtime_error("nemochonk: context full");
  }
  if (next != rows)
    throw std::logic_error("nemochonk: batch lanes");
  // As in Pass: a verification applies each lane's kept rows, a decode
  // reads the sessions' own state.
  if (sc.log)
    NextLog();
  sc.log_side = log_side_;
  for (std::size_t l = 0; l < lanes.size(); ++l) {
    if (!sc.log)
      lanes[l].s->SettleRollback(false);
    sc.replay[l] = TakeReplay(*lanes[l].s);
  }
  for (const Lane& L : lanes) {
    L.s->BackRows(L.pos0, L.pos0 + static_cast<std::size_t>(L.rows));
    L.s->Record(L.pos0, tokens.data() + L.row0, L.rows);
  }
  sc.lanes = lanes.data();
  sc.nlanes = static_cast<int>(lanes.size());
  std::optional<hip::DeviceLoraPlan::Submission> lora_submission;
  if (lanes[0].s->lora_) {
    sc.BindLoraScratch(*lanes[0].s);
    lora_submission.emplace(*lanes[0].s->lora_, stream_);
  }
  try {
    sc.CopyTokens(stream_, tokens.data(), rows);
    EmbedQuant(stream_, token_embd_, sc.tokens, rows, sc.streams);
    if (const auto* lane_plan = lanes[0].s->lora_.get(); lane_plan) {
      const std::uint32_t embed_site = LoraEmbeddingSite(config_.n_layers);
      if (SiteUpdated(lane_plan, embed_site))
        ApplyEmbeddingPlan(lane_plan, embed_site, sc.tokens, sc.streams,
                           C::kStreams * C::kEmbd, C::kStreams, rows, stream_);
    }
    sc.hc_read_ready = false;
    sc.routed = false;
    sc.upd_add = nullptr;
    for (int il = 0; il < static_cast<int>(blocks_.size()); ++il)
      Block(*lanes[0].s, sc, il, rows, 0);
    hipk::HcRead(stream_, sc.streams, rows, hc_head_read_, output_norm_, sc.xh,
                 nullptr, nullptr, nullptr, config_.rms_eps);
    const HeadCheck check =
        Head(sc, sc.xh, logits, rows, sc.screen, lanes[0].s->lora_.get());
    std::span<const std::uint32_t> flags;
    if (lanes.front().s->lora_)
      flags = LoraLogitFlags(check, rows);
    if (CollectLaneFailures(lanes, flags, lora_failed) && lora_failed.empty())
      hip::ReportNonfiniteLora(nullptr);
  } catch (...) {
    sc.lanes = nullptr;
    sc.nlanes = 0;
    throw;
  }
  sc.lanes = nullptr;
  sc.nlanes = 0;
}

void Engine::LaneFollow(const Lane& L, int keep) {
  using C = Config;
  // MtpFollow of the lane's rows: row j of the lane's xh_all is h_last for
  // j = 0, else the head read of lane row j - 1.
  Session& s = *L.s;
  Scratch& sc = *decode_scratch_;
  const std::size_t pos0 = L.pos0;
  const std::size_t end = pos0 + static_cast<std::size_t>(keep) - 1;
  const std::size_t first = std::max(s.mtp_rows_, pos0 == 0 ? 0 : pos0 - 1);
  const float* xh = sc.xh + static_cast<std::size_t>(L.row0) * C::kEmbd;
  if (first < end) {
    const int j0 = static_cast<int>(first + 1 - pos0);
    const float* h =
        j0 > 0 ? xh + static_cast<std::size_t>(j0 - 1) * C::kEmbd : lane_h_;
    if (j0 == 0) {
      Check(hipMemcpyAsync(lane_h_, s.h_last_, C::kEmbd * sizeof(float),
                           hipMemcpyDeviceToDevice, stream_),
            "lane h_last");
      if (keep > 1)
        Check(hipMemcpyAsync(
                  lane_h_ + C::kEmbd, xh,
                  static_cast<std::size_t>(keep - 1) * C::kEmbd * sizeof(float),
                  hipMemcpyDeviceToDevice, stream_),
              "lane hidden");
    }
    MtpRows(s, sc, sc.tokens + L.row0 + j0, h, keep - j0, first, nullptr, true);
  }
  s.mtp_rows_ = std::max(s.mtp_rows_, end);
  Check(hipMemcpyAsync(
            s.h_last_, xh + static_cast<std::size_t>(keep - 1) * C::kEmbd,
            C::kEmbd * sizeof(float), hipMemcpyDeviceToDevice, stream_),
        "h_last");
}

void Engine::LanesFollow(std::span<const Lane> lanes, std::span<const int> keep,
                         std::span<const std::int32_t> tokens) {
  using C = Config;
  Scratch& sc = *decode_scratch_;
  static_assert(kMaxBatchRows <= hipk::MtpIds::kMax);
  // Each lane's MtpRows of LaneFollow, kv only, all lanes' rows after one
  // another: every row's values are its own.
  hipk::MtpIds ids;
  hipk::CopyList hin, hout;
  hipk::MqaCacheLanes caches;
  int n = 0;
  for (std::size_t l = 0; l < lanes.size(); ++l) {
    const Lane& L = lanes[l];
    Session& s = *L.s;
    const std::size_t end = L.pos0 + static_cast<std::size_t>(keep[l]) - 1;
    const std::size_t first =
        std::max(s.mtp_rows_, L.pos0 == 0 ? 0 : L.pos0 - 1);
    bool inputs = false;  // rows ApplyInputRows replaces
    for (const Session::InputRows& in : s.input_rows_)
      inputs =
          inputs || (in.first < end + 1 && first + 1 < in.first + in.count);
    if (inputs) {
      LaneFollow(L, keep[l]);
      continue;
    }
    const float* xh = sc.xh + static_cast<std::size_t>(L.row0) * C::kEmbd;
    if (first < end) {
      s.BackMtpRows(first, end);
      caches.lane[caches.n++] = {s.mtp.k, s.mtp.v, s.mtp.idx,
                                 static_cast<int>(first), n};
      for (std::size_t p = first; p < end; ++p, ++n) {
        // MTP row p: the hidden before lane row j = p + 1 - pos0, its token.
        const std::size_t j = p + 1 - L.pos0;
        hin.src[hin.n] = j == 0 ? s.h_last_ : xh + (j - 1) * C::kEmbd;
        hin.dst[hin.n] = lane_h_ + static_cast<std::size_t>(n) * C::kEmbd;
        hin.floats[hin.n++] = C::kEmbd;
        ids.id[n] = tokens[static_cast<std::size_t>(L.row0) + j];
      }
      s.mtp_rows_ = end;
    }
    hout.src[hout.n] = xh + static_cast<std::size_t>(keep[l] - 1) * C::kEmbd;
    hout.dst[hout.n] = s.h_last_;
    hout.floats[hout.n++] = C::kEmbd;
  }
  const hipStream_t st = stream_;
  if (n > 0) {
    const float eps = config_.rms_eps;
    const DeviceBlock& b = mtp_block_;
    hipk::CopyRegions(st, hin);
    MtpInputQuant(st, token_embd_, nullptr, n, sc.xf, lane_h_, mtp_enorm_,
                  mtp_hnorm_, sc.hid, kLdHid, eps, ids);
    Mm(sc, mtp_eh_proj_, sc.hid, kLdHid, sc.mx, kLdU, n,
       hipk::Epilogue::kStore);
    hipk::RmsNorm(st, sc.mx, kLdU, b.attn_norm, sc.xa, kLdE, C::kEmbd, n, eps);
    // MqaStoreKv's kv-only rows, then every lane's cache rows in one launch.
    const hipk::QuantMatrix kv =
        b.mqa_proj.SliceRows(Fused::kMqaK, Fused::kMqaRows - Fused::kMqaK);
    Mm(sc, kv, sc.xa, kLdE, sc.proj + Fused::kMqaK, Fused::kMqaRows, n,
       hipk::Epilogue::kStore);
    hipk::MqaProjEpilogueLanes(
        st, sc.proj, Fused::kMqaRows, Fused::kMqaK, Fused::kMqaV,
        Fused::kMqaIdxK, caches, n, b.idx_k_norm, b.idx_k_norm_b, sc.xa, kLdE,
        b.idx_q_norm, b.idx_q_norm_b, nullptr, config_.ln_eps);
  }
  hipk::CopyRegions(st, hout);
}

void Engine::DecodeBatch(std::span<Session* const> sessions,
                         std::span<const std::int32_t> tokens,
                         std::optional<float> screen,
                         std::span<bool> lora_failed) {
  using C = Config;
  const int rows = static_cast<int>(sessions.size());
  if (rows < 1 || rows > kMaxDecodeBatch || tokens.size() != sessions.size())
    throw std::logic_error("nemochonk: decode batch size");
  std::vector<Lane> lanes;
  for (int r = 0; r < rows; ++r)
    lanes.push_back({sessions[r], r, 1, sessions[r]->pos_});
  Scratch& sc = *decode_scratch_;
  sc.screen = screen;
  try {
    LanesPass(lanes, tokens, batch_logits_, lora_failed);
  } catch (...) {
    sc.screen.reset();
    throw;
  }
  const bool screened = sc.screen && screen_head_.prefix != nullptr;
  sc.screen.reset();
  // Every valid session's rows in one launch.
  static_assert(2 * kMaxDecodeBatch <= hipk::CopyList::kMax);
  hipk::CopyList kept;
  const auto keep = [&kept](const float* src, float* dst, int floats) {
    kept.src[kept.n] = src;
    kept.dst[kept.n] = dst;
    kept.floats[kept.n++] = static_cast<unsigned>(floats);
  };
  for (std::size_t l = 0; l < lanes.size(); ++l) {
    if (!lora_failed.empty() && lora_failed[l])
      continue;
    const Lane& L = lanes[l];
    const auto row = static_cast<std::size_t>(L.row0);
    keep(batch_logits_ + row * C::kVocab, L.s->logits_, C::kVocab);
    L.s->logits_screened_ = screened;
    L.s->logits_margin_ = screened ? *screen : 0.0f;
    if (screened && !mtp_loaded_)  // with MTP, LaneFollow keeps h_last_
      keep(sc.xh + row * C::kEmbd, L.s->screen_x_.get(), C::kEmbd);
  }
  hipk::CopyRegions(stream_, kept);
  // As after a one-row Decode (MtpFollow with keep 1).
  if (!lora_failed.empty())
    std::erase_if(lanes, [&](const Lane& l) { return lora_failed[l.row0]; });
  if (mtp_loaded_ && !lanes.empty()) {
    const std::vector<int> one(lanes.size(), 1);
    LanesFollow(lanes, one, tokens);
  }
  for (const Lane& L : lanes)
    L.s->pos_ = L.pos0 + 1;
}

void Engine::VerifyBatch(std::span<Session* const> sessions,
                         std::span<const std::span<const std::int32_t>> tokens,
                         float* logits_out, std::optional<float> screen,
                         std::span<bool> lora_failed) {
  const int n = static_cast<int>(sessions.size());
  if (n < 1 || n > kMaxVerifyBatch || tokens.size() != sessions.size())
    throw std::logic_error("nemochonk: verify batch size");
  if (!verify_lanes_.empty() || verify_session_ != nullptr)
    throw std::logic_error("nemochonk: VerifyBatch before the last Accept");
  std::vector<Lane> lanes;
  std::vector<std::int32_t> all;
  int row0 = 0;
  for (int l = 0; l < n; ++l) {
    const int rows = static_cast<int>(tokens[l].size());
    if (rows < 1 || rows > kMaxVerifyRows)
      throw std::logic_error("nemochonk: verify rows out of range");
    lanes.push_back({sessions[l], row0, rows, sessions[l]->pos_});
    all.insert(all.end(), tokens[l].begin(), tokens[l].end());
    row0 += rows;
  }
  Scratch& sc = *decode_scratch_;
  sc.screen = screen;
  sc.log = row0 > n;  // one row each: always kept
  try {
    LanesPass(lanes, all, logits_out, lora_failed);
  } catch (...) {
    sc.log = false;
    sc.screen.reset();
    throw;
  }
  verify_logged_ = sc.log;
  sc.log = false;
  sc.screen.reset();
  // Keep the original token and rollback offsets even across failed lanes.
  verify_tokens_ = std::move(all);
  verify_lanes_.clear();
  verify_lanes_.reserve(lanes.size());
  for (std::size_t l = 0; l < lanes.size(); ++l)
    if (lora_failed.empty() || !lora_failed[l])
      verify_lanes_.push_back(lanes[l]);
}

void Engine::RejectVerification(Session& s) {
  if (!TakeVerification(verify_lanes_, s))
    throw std::logic_error("nemochonk: rejected lane was not pending");
}

void Engine::AbandonVerify() noexcept {
  verify_lanes_.clear();
  verify_session_ = nullptr;
}

void Engine::Verify(Session& s, std::span<const std::int32_t> tokens,
                    float* logits_out, std::optional<float> screen,
                    int tree_mode) {
  const int rows = static_cast<int>(tokens.size());
  if (rows < 1 || rows > kMaxCopyRows)
    throw std::logic_error("nemochonk: verify rows out of range");
  if (!verify_lanes_.empty() || verify_session_ != nullptr)
    throw std::logic_error("nemochonk: Verify before the last Accept");
  if (tree_mode < 0 || tree_mode > 2 || (tree_mode != 0 && rows != 4))
    throw std::logic_error("nemochonk: invalid tree_mode");
  Scratch& sc = *decode_scratch_;
  verify_pos0_ = s.pos_;
  verify_rows_ = rows;
  verify_tree_mode_ = tree_mode;
  verify_row3_token_ = rows == 4 ? tokens[3] : 0;
  verify_session_ = &s;
  sc.log = verify_logged_ = rows > 1;  // one row: always kept
  sc.screen = screen;
  sc.tree_mode = tree_mode;
  try {
    Pass(s, sc, tokens.data(), rows, rows, logits_out, nullptr, false);
  } catch (...) {
    sc.log = false;
    sc.screen.reset();
    sc.tree_mode = 0;
    verify_tree_mode_ = 0;
    verify_session_ = nullptr;
    throw;
  }
  sc.log = false;
  sc.screen.reset();
  sc.tree_mode = 0;
}

void Engine::SetFrontierLogits(Session& s, const float* row, bool screened) {
  const Frontier one[1] = {{&s, row, screened}};
  SetFrontierLogits(one);
}

void Engine::SetFrontierLogits(std::span<const Frontier> rows) {
  static_assert(kMaxVerifyBatch <= hipk::CopyList::kMax &&
                Config::kVocab % 4 == 0);
  if (rows.size() > static_cast<std::size_t>(kMaxVerifyBatch))
    throw std::logic_error("nemochonk: frontier rows");
  hipk::CopyList list;
  for (const Frontier& f : rows) {
    list.src[list.n] = f.row;
    list.dst[list.n] = f.s->logits_;
    list.floats[list.n++] = Config::kVocab;
    f.s->logits_screened_ = f.screened && screen_head_.prefix != nullptr;
    f.s->logits_margin_ = 0.0f;
  }
  hipk::CopyRegions(stream_, list);
}

void Engine::FullLogits(Session& s) {
  if (!s.logits_screened_)
    return;
  // A screened row's head input is the frontier's trunk hidden (h_last).
  // A changed selection invalidates the old frontier rather than applying a
  // new plan to its hidden row, and the row was checked when it was screened.
  Head(*decode_scratch_, s.head_input(), s.logits_, 1, std::nullopt,
       s.lora_.get());
  s.logits_screened_ = false;
}

void Engine::AcceptBatch(std::span<const Kept> kept) {
  std::vector<Lane> lanes;
  std::vector<int> keeps;
  for (const Kept& k : kept) {
    const auto lane = std::find_if(verify_lanes_.begin(), verify_lanes_.end(),
                                   [&](const Lane& L) { return L.s == k.s; });
    if (lane == verify_lanes_.end())
      throw std::logic_error("nemochonk: Accept without its VerifyBatch");
    if (k.keep < 1 || k.keep > lane->rows)
      throw std::logic_error("nemochonk: Accept keep out of range");
    lanes.push_back(*lane);
    keeps.push_back(k.keep);
    verify_lanes_.erase(lane);
  }
  for (std::size_t l = 0; l < lanes.size(); ++l) {
    Session& s = *lanes[l].s;
    KeepRows(s, lanes[l].row0, keeps[l], kChainPath);
    s.pos_ = lanes[l].pos0 + static_cast<std::size_t>(keeps[l]);
    if (s.history_.size() > s.pos_)
      s.history_.resize(s.pos_);
  }
  if (mtp_loaded_)
    LanesFollow(lanes, keeps, verify_tokens_);
}

void Engine::Accept(Session& s, int keep) {
  if (std::any_of(verify_lanes_.begin(), verify_lanes_.end(),
                  [&](const Lane& L) { return L.s == &s; })) {
    const Kept one[1] = {{&s, keep}};
    AcceptBatch(one);
    return;
  }
  if (verify_session_ != &s || keep < 1 || keep > verify_rows_)
    throw std::logic_error("nemochonk: Accept without its Verify");
  verify_session_ = nullptr;
  verify_tree_mode_ = 0;
  KeepRows(s, 0, keep, kChainPath);
  s.pos_ = verify_pos0_ + static_cast<std::size_t>(keep);
  if (s.history_.size() > s.pos_)
    s.history_.resize(s.pos_);
  if (mtp_loaded_)
    MtpFollow(s, *decode_scratch_, verify_pos0_, keep);
}

void Engine::NextLog() {
  log_side_ ^= 1;
  auto& owners = log_owners_->side[log_side_];
  while (!owners.empty())
    owners.back()->SettleRollback(false);
}

hipk::GdpReplay Engine::TakeReplay(Session& s) {
  const hipk::GdpReplay replay = s.pending_.replay;
  if (s.pending_.owners)
    s.pending_.owners->Drop(&s);
  s.pending_ = {};
  return replay;
}

void Engine::KeepRows(Session& s, int row0, int n, std::uint64_t path) {
  if (!verify_logged_)
    return;  // the state is past the rows
  // The session's next pass applies the kept rows, or whatever comes first
  // settles them (Session::SettleRollback).
  s.pending_ = {
      {RowLog(logs_, 0, log_side_, row0), n, path}, stream_, log_owners_};
  log_owners_->side[log_side_].push_back(&s);
}

void Engine::AcceptTree(Session& s, int accept_row) {
  if (verify_session_ != &s || accept_row < 0 || accept_row >= verify_rows_)
    throw std::logic_error("nemochonk: AcceptTree without its Verify");
  const int mode = verify_tree_mode_;
  if (mode == 0 || accept_row < 3) {
    Accept(s, accept_row + 1);
    return;
  }
  // Row 3 won (mode 1: [a, d0_alt], mode 2: [a, d0, d1_alt]).
  // The GDP blocks replay those rows of the log. Copy row 3's MQA K/V/idx
  // into slot dst_slot and fix up sc.tokens / sc.xh_all for MtpFollow.
  using C = Config;
  verify_session_ = nullptr;
  verify_tree_mode_ = 0;
  const int dst_slot = mode == 1 ? 1 : 2;
  const int keep = dst_slot + 1;
  KeepRows(s, 0, keep, mode == 1 ? 0x30u : 0x310u);
  const std::size_t src_pos = verify_pos0_ + 3;
  const std::size_t dst_pos = verify_pos0_ + static_cast<std::size_t>(dst_slot);
  hipk::CopyList list;
  for (std::size_t il = 0; il < blocks_.size(); ++il) {
    if (blocks_[il].kind.mixer != Mixer::kMqa)
      continue;
    Session::Mqa& m = s.mqa[il];
    list.src[list.n] =
        reinterpret_cast<const float*>(m.k + src_pos * C::kHeadDim);
    list.dst[list.n] = reinterpret_cast<float*>(m.k + dst_pos * C::kHeadDim);
    list.floats[list.n++] = static_cast<unsigned>(C::kHeadDim / 2);
    list.src[list.n] =
        reinterpret_cast<const float*>(m.v + src_pos * C::kHeadDim);
    list.dst[list.n] = reinterpret_cast<float*>(m.v + dst_pos * C::kHeadDim);
    list.floats[list.n++] = static_cast<unsigned>(C::kHeadDim / 2);
    list.src[list.n] =
        reinterpret_cast<const float*>(m.idx + src_pos * C::kIdxDim);
    list.dst[list.n] = reinterpret_cast<float*>(m.idx + dst_pos * C::kIdxDim);
    list.floats[list.n++] = static_cast<unsigned>(C::kIdxDim / 2);
  }
  Scratch& sc = *decode_scratch_;
  if (mtp_loaded_) {
    // Move row 3's hidden (xh_all[4]) into xh_all[keep] for MtpFollow's h_last.
    list.src[list.n] = sc.xh_all + std::size_t{4} * C::kEmbd;
    list.dst[list.n] = sc.xh_all + static_cast<std::size_t>(keep) * C::kEmbd;
    list.floats[list.n++] = static_cast<unsigned>(C::kEmbd);
  }
  hipk::CopyRegions(stream_, list);
  s.pos_ = verify_pos0_ + static_cast<std::size_t>(keep);
  if (s.history_.size() > dst_pos)
    s.history_[dst_pos] = verify_row3_token_;
  if (s.history_.size() > s.pos_)
    s.history_.resize(s.pos_);
  if (mtp_loaded_) {
    Check(
        hipMemcpyAsync(sc.tokens + dst_slot, sc.tokens + 3,
                       sizeof(std::int32_t), hipMemcpyDeviceToDevice, stream_),
        "tree token fixup");
    MtpFollow(s, sc, verify_pos0_, keep);
  }
}

void Engine::PrefillRows(Session& s, std::span<const std::int32_t> tokens,
                         float* logits_dev) {
  const int rows = static_cast<int>(tokens.size());
  if (static_cast<std::size_t>(rows) > PassLimit() ||
      PrefillPassRows(static_cast<std::size_t>(rows)) <
          static_cast<std::size_t>(rows))
    throw std::runtime_error("nemochonk: pass too wide");
  Pass(s, PrefillScratch(rows), tokens.data(), rows, rows, logits_dev, nullptr,
       true);
  FinishPrefill("prefill");
}

void Engine::MtpDraft(Session& s, std::int32_t token, int step) {
  using C = Config;
  if (!mtp_loaded_)
    throw std::logic_error("nemochonk: no MTP head loaded");
  if (step < 0 || step >= kMaxVerifyRows || s.pos_ == 0)
    throw std::logic_error("nemochonk: MTP draft step out of range");
  Scratch& sc = *decode_scratch_;
  const std::size_t mpos = s.pos_ - 1 + static_cast<std::size_t>(step);
  if (mpos >= max_context_)
    throw std::runtime_error("nemochonk: context full");
  if (step == 0 && s.mtp_rows_ != s.pos_ - 1)
    throw std::logic_error("nemochonk: MTP rows behind the session");
  if (token < 0 || static_cast<std::uint32_t>(token) >= C::kVocab)
    throw std::invalid_argument("nemochonk: token id outside the vocabulary");
  const float* h =
      step == 0 ? s.h_last_
                : mtp_hidden_ + static_cast<std::size_t>(step - 1) * C::kEmbd;
  float* hid = mtp_hidden_ + static_cast<std::size_t>(step) * C::kEmbd;
  MtpRows(s, sc, nullptr, h, 1, mpos, hid, false, token);
  if (step == 0)
    s.mtp_rows_ = s.pos_;
  hipk::SignScoresChunkTop(stream_, sign_head_, hid,
                           kShortlist / hipk::ChunkCount(C::kVocab), sl_ids_);
  if (output_.is_q6)
    hipk::GatherGemvQ6(stream_, output_.q6, sl_ids_, kShortlist, hid,
                       sl_logits_);
  else
    hipk::GatherGemvQ8(stream_, output_.q8, sl_ids_, kShortlist, hid,
                       sl_logits_);
}

Engine::DraftPick Engine::MtpDraftGreedy(Session& s, std::int32_t token,
                                         int step) {
  MtpDraft(s, token, step);
  hipk::ShortlistPick(stream_, sl_logits_, sl_ids_, kShortlist,
                      &host_dev_->pick_token, &host_dev_->pick_prob);
  Synchronize("draft pick");
  return {host_out_->pick_token, host_out_->pick_prob};
}

void Engine::MtpDraftTop(Session& s, std::int32_t token, int step, int k,
                         std::int32_t* ids, float* logits) {
  if (k < 1 || k > kMaxDraftTop)
    throw std::logic_error("nemochonk: draft top count out of range");
  MtpDraft(s, token, step);
  // Positions in the shortlist (ascending ids within each chunk; ties: the
  // lower position), then their ids.
  if (!hipk::TopRowMapSmall(stream_, sl_logits_, kShortlist, k, sl_ids_,
                            host_dev_->top_ids, host_dev_->top_vals)) {
    hipk::TopRow(stream_, sl_logits_, kShortlist, k, host_dev_->top_ids,
                 host_dev_->top_vals);
    hipk::MapIds(stream_, sl_ids_, host_dev_->top_ids, k);
  }
  Synchronize("draft top");
  std::memcpy(ids, host_out_->top_ids, k * sizeof(std::int32_t));
  std::memcpy(logits, host_out_->top_vals, k * sizeof(float));
}

void Engine::MtpDraftBatch(std::span<Session* const> sessions,
                           std::span<const std::int32_t> tokens, int step) {
  using C = Config;
  if (!mtp_loaded_)
    throw std::logic_error("nemochonk: no MTP head loaded");
  const int n = static_cast<int>(sessions.size());
  if (n < 1 || n > kMaxVerifyBatch || tokens.size() != sessions.size())
    throw std::logic_error("nemochonk: draft batch size");
  if (step < 0 || step >= kMaxVerifyRows)
    throw std::logic_error("nemochonk: MTP draft step out of range");
  static_assert(kMaxVerifyBatch <= kMaxBatchRows);  // lane_h_ rows
  Scratch& sc = *decode_scratch_;
  const std::size_t ld = C::kEmbd;
  float* hid =
      draft_hidden_ + static_cast<std::size_t>(step) * kMaxVerifyBatch * ld;
  // Each row's input hidden (MtpDraft's h) to lane_h_, and its checks.
  hipk::CopyList hin;
  bool inputs = false;  // rows ApplyInputRows replaces
  for (int r = 0; r < n; ++r) {
    Session& s = *sessions[r];
    for (int q = 0; q < r; ++q)
      if (sessions[q] == &s)
        throw std::logic_error("nemochonk: draft batch repeats a session");
    if (s.pos_ == 0)
      throw std::logic_error("nemochonk: MTP draft step out of range");
    const std::size_t mpos = s.pos_ - 1 + static_cast<std::size_t>(step);
    if (mpos >= max_context_)
      throw std::runtime_error("nemochonk: context full");
    if (step == 0 && s.mtp_rows_ != s.pos_ - 1)
      throw std::logic_error("nemochonk: MTP rows behind the session");
    const float* h = s.h_last_;
    if (step > 0) {
      const auto& prev = draft_rows_[static_cast<std::size_t>(step - 1)];
      const auto it = std::find(prev.begin(), prev.end(), &s);
      if (it == prev.end())
        throw std::logic_error("nemochonk: draft batch skips a step");
      h = draft_hidden_ +
          (static_cast<std::size_t>(step - 1) * kMaxVerifyBatch +
           static_cast<std::size_t>(it - prev.begin())) *
              ld;
    }
    hin.src[hin.n] = h;
    hin.dst[hin.n] = lane_h_ + static_cast<std::size_t>(r) * ld;
    hin.floats[hin.n++] = C::kEmbd;
    for (const Session::InputRows& in : s.input_rows_)
      inputs =
          inputs || (in.first <= mpos + 1 && mpos + 1 < in.first + in.count);
  }
  const hipStream_t st = stream_;
  hipk::MtpIds ids;
  if (inputs)
    sc.CopyTokens(st, tokens.data(), n);
  else
    for (int r = 0; r < n; ++r) {
      ids.id[r] = tokens[static_cast<std::size_t>(r)];
      if (ids.id[r] < 0 || static_cast<std::uint32_t>(ids.id[r]) >= C::kVocab)
        throw std::invalid_argument(
            "nemochonk: token id outside the vocabulary");
    }
  auto& rows_of = draft_rows_[static_cast<std::size_t>(step)];
  rows_of.fill(nullptr);
  for (int r = 0; r < n; ++r)
    rows_of[static_cast<std::size_t>(r)] = sessions[r];
  hipk::CopyRegions(st, hin);
  if (inputs) {
    // MtpRows of each row alone (its input rows applied).
    for (int r = 0; r < n; ++r) {
      Session& s = *sessions[r];
      MtpRows(s, sc, sc.tokens + r, lane_h_ + static_cast<std::size_t>(r) * ld,
              1, s.pos_ - 1 + static_cast<std::size_t>(step),
              hid + static_cast<std::size_t>(r) * ld);
    }
  } else {
    // MtpRows of every row at once: the row-wise kernels over n rows and
    // the MQA mixer lane by lane (BatchMixer), each value the one row's.
    const float eps = config_.rms_eps;
    const DeviceBlock& b = mtp_block_;
    std::array<Lane, kMaxVerifyBatch> lanes{};
    for (int r = 0; r < n; ++r) {
      Session& s = *sessions[r];
      const std::size_t mpos = s.pos_ - 1 + static_cast<std::size_t>(step);
      s.BackMtpRows(mpos, mpos + 1);
      lanes[static_cast<std::size_t>(r)] = {&s, r, 1, mpos};
    }
    MtpInputQuant(st, token_embd_, nullptr, n, sc.xf, lane_h_, mtp_enorm_,
                  mtp_hnorm_, sc.hid, kLdHid, eps, ids);
    Mm(sc, mtp_eh_proj_, sc.hid, kLdHid, sc.mx, kLdU, n,
       hipk::Epilogue::kStore);
    hipk::RmsNorm(st, sc.mx, kLdU, b.attn_norm, sc.xa, kLdE, C::kEmbd, n, eps);
    sc.routed = QueueExperts(b, sc, n, sc.xs, true, sc.mx);
    const float* xs_w = sc.routed ? nullptr : b.pre_exp_norm;
    sc.lanes = lanes.data();
    sc.nlanes = n;
    try {
      BatchMixer(b, -1, sc, n);
    } catch (...) {
      sc.lanes = nullptr;
      sc.nlanes = 0;
      throw;
    }
    sc.lanes = nullptr;
    sc.nlanes = 0;
    hipk::MtpResidualNorm(st, sc.mx, sc.upd, sc.mres, kLdU, n, b.ffn_norm,
                          sc.xf, xs_w, sc.xs, kLdE, eps);
    MoeFfn(b, sc, n, sc.xf, false, sc.xs);
    hipk::MtpOutput(st, sc.mres, sc.upd, kLdU, n, mtp_head_norm_, hid, eps,
                    true, sc.upd_add);
    sc.upd_add = nullptr;
  }
  if (step == 0)
    for (int r = 0; r < n; ++r)
      sessions[r]->mtp_rows_ = sessions[r]->pos_;
  for (int r = 0; r < n; r += hipk::kSignMaxLanes)
    hipk::SignScoresChunkTopLanes(
        st, sign_head_, hid + static_cast<std::size_t>(r) * ld, C::kEmbd,
        std::min(n - r, hipk::kSignMaxLanes),
        kShortlist / hipk::ChunkCount(C::kVocab),
        sl_ids_ + static_cast<std::size_t>(r) * kShortlist, kShortlist);
  if (output_.is_q6)
    hipk::GatherGemvQ6Lanes(st, output_.q6, sl_ids_, kShortlist, hid, C::kEmbd,
                            n, sl_logits_);
  else
    hipk::GatherGemvQ8Lanes(st, output_.q8, sl_ids_, kShortlist, hid, C::kEmbd,
                            n, sl_logits_);
}

void Engine::MtpDraftGreedyBatch(std::span<Session* const> sessions,
                                 std::span<const std::int32_t> tokens, int step,
                                 DraftPick* picks) {
  const std::array<int, kMaxVerifyBatch> greedy{};
  if (sessions.size() > greedy.size())
    throw std::logic_error("nemochonk: draft batch size");
  MtpDraftLanes(sessions, tokens, step,
                std::span<const int>(greedy.data(), sessions.size()), picks,
                nullptr, nullptr);
}

void Engine::MtpDraftLanes(std::span<Session* const> sessions,
                           std::span<const std::int32_t> tokens, int step,
                           std::span<const int> top_k, DraftPick* picks,
                           std::int32_t* ids, float* logits) {
  const int n = static_cast<int>(sessions.size());
  if (top_k.size() != sessions.size())
    throw std::logic_error("nemochonk: draft batch size");
  bool greedy = false, top = false;
  for (const int k : top_k) {
    if (k < 0 || k > kMaxDraftTop)
      throw std::logic_error("nemochonk: draft top count out of range");
    greedy = greedy || k == 0;
    top = top || k > 0;
  }
  if (top && (ids == nullptr || logits == nullptr))
    throw std::logic_error("nemochonk: draft top without outputs");
  MtpDraftBatch(sessions, tokens, step);
  if (greedy)
    hipk::ShortlistPickLanes(stream_, sl_logits_, sl_ids_, kShortlist, n,
                             host_dev_->lane_pick, host_dev_->lane_prob);
  // Positions in each shortlist (ascending ids within each chunk; ties: the
  // lower position), then their ids, as MtpDraftTop. Every lane's best
  // max(top_k) in one launch, best first: a lane reads as many as it asked.
  if (top && !hipk::TopRowMapSmall(
                 stream_, sl_logits_, kShortlist,
                 *std::max_element(top_k.begin(), top_k.end()), sl_ids_,
                 host_dev_->lane_ids, host_dev_->lane_vals, n, kMaxDraftTop))
    for (int r = 0; r < n; ++r) {
      const int k = top_k[static_cast<std::size_t>(r)];
      if (k == 0)
        continue;
      const std::size_t sl = static_cast<std::size_t>(r) * kShortlist;
      const std::size_t t = static_cast<std::size_t>(r) * kMaxDraftTop;
      hipk::TopRow(stream_, sl_logits_ + sl, kShortlist, k,
                   host_dev_->lane_ids + t, host_dev_->lane_vals + t);
      hipk::MapIds(stream_, sl_ids_ + sl, host_dev_->lane_ids + t, k);
    }
  Synchronize("draft pick");
  for (int r = 0; r < n; ++r) {
    const auto k = static_cast<std::size_t>(top_k[static_cast<std::size_t>(r)]);
    const std::size_t t = static_cast<std::size_t>(r) * kMaxDraftTop;
    if (k == 0) {
      picks[r] = {host_out_->lane_pick[r], host_out_->lane_prob[r]};
    } else {
      std::copy_n(host_out_->lane_ids + t, k, ids + t);
      std::copy_n(host_out_->lane_vals + t, k, logits + t);
    }
  }
}

void Engine::ArgmaxHost(const float* logits, int rows, std::int32_t* ids,
                        float* values) {
  if (rows < 1 || rows > kMaxBatchRows)
    throw std::logic_error("nemochonk: argmax rows out of range");
  if (values == nullptr) {
    hipk::ArgmaxRows(stream_, logits, Config::kVocab, Config::kVocab, rows,
                     host_dev_->argmax);
  } else if (!hipk::ArgmaxFast(stream_, logits, Config::kVocab, Config::kVocab,
                               rows, host_dev_->argmax,
                               host_dev_->argmax_value)) {
    hipk::ArgmaxRows(stream_, logits, Config::kVocab, Config::kVocab, rows,
                     host_dev_->argmax);
    hipk::PickedValues(stream_, logits, Config::kVocab, Config::kVocab,
                       host_dev_->argmax, rows, host_dev_->argmax_value);
  }
  Synchronize("argmax");
  std::memcpy(ids, host_out_->argmax, rows * sizeof(std::int32_t));
  if (values != nullptr)
    std::memcpy(values, host_out_->argmax_value, rows * sizeof(float));
}

void Engine::Argmax(const float* logits, int rows, std::int32_t* ids_dev) {
  hipk::ArgmaxRows(stream_, logits, Config::kVocab, Config::kVocab, rows,
                   ids_dev);
}

}  // namespace gufo::models::nemochonk
