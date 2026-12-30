// The dense F16 WMMA routes over F16 projection rows (a BF16 projection
// uploaded as F16, DenseWeights::kF16) against the same routes over Q8_0
// codes (DenseWeights::kQ8_0). The F16 rows are the codes' decoded values
// (code * scale, rounded once to F16, as the kernels decode them), so both
// must produce the same bytes: same LDS fragments, same WMMA chains, same
// epilogues. Covers DenseF16Gemm's tile plans (plain, strided SSM output,
// short K, shared-expert, wide and narrow batches, partial tiles), the fused
// SSM projection with its convolution and the fused attention projection,
// at Qwen4-35B-A3B's shapes; then the decode F16 GEMV against
// FP64 and across batch widths, the shared-expert pair launch, and the F16
// SwiGLU of the Q8_0 routed experts; then the 12.25-bit copies against the
// F16 rows they encode: decode GEMVs and the prefill routes.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/c11_weights.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"

namespace {

namespace q = gufo::models::qwen4exp::rocm;

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
}

std::uint32_t Next(std::uint32_t* state) {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

class Device {
public:
  explicit Device(std::size_t bytes) : bytes_(bytes) {
    CheckHip(hipMalloc(&p_, bytes), "hipMalloc");
    CheckHip(hipMemset(p_, 0, bytes), "hipMemset");
  }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  ~Device() { (void)hipFree(p_); }
  template<typename T>
  T* as() const {
    return static_cast<T*>(p_);
  }
  void* get() const { return p_; }
  [[nodiscard]] std::size_t bytes() const { return bytes_; }
  template<typename T>
  void Upload(const std::vector<T>& host) {
    if (host.size() * sizeof(T) > bytes_)
      throw std::runtime_error("upload larger than buffer");
    CheckHip(hipMemcpy(p_, host.data(), host.size() * sizeof(T),
                       hipMemcpyHostToDevice),
             "hipMemcpy");
  }
  [[nodiscard]] std::vector<std::uint8_t> Download() const {
    std::vector<std::uint8_t> host(bytes_);
    CheckHip(hipMemcpy(host.data(), p_, bytes_, hipMemcpyDeviceToHost),
             "hipMemcpy");
    return host;
  }

private:
  void* p_{nullptr};
  std::size_t bytes_;
};

/// Q8_0 rows and the same rows decoded to F16 as the kernels decode them.
struct Weights {
  std::vector<std::uint8_t> q8;
  std::vector<__half> f16;
};

Weights MakeWeights(std::size_t rows, std::size_t k, std::uint32_t seed) {
  Weights w;
  const std::size_t blocks = rows * (k / 32);
  w.q8.resize(blocks * 34);
  w.f16.resize(rows * k);
  for (std::size_t b = 0; b < blocks; ++b) {
    const __half d = __float2half(
        (1.0F + static_cast<float>(Next(&seed) % 64) / 64.0F) / 512.0F);
    std::memcpy(&w.q8[b * 34], &d, 2);
    for (int i = 0; i < 32; ++i) {
      const auto code = static_cast<std::int8_t>(Next(&seed));
      w.q8[b * 34 + 2 + i] = static_cast<std::uint8_t>(code);
      // The F16 product of an int8 code and an F16 scale, rounded once.
      w.f16[b * 32 + i] =
          __float2half(static_cast<float>(code) * __half2float(d));
    }
  }
  return w;
}

std::vector<__half> Activations(std::size_t count, std::uint32_t seed) {
  std::vector<__half> x(count);
  for (auto& v : x)
    v = __float2half(
        static_cast<float>(static_cast<int>(Next(&seed) % 2001) - 1000) /
        1000.0F);
  return x;
}

int failures = 0;

void Same(const Device& a, const Device& b, const std::string& what) {
  if (a.Download() != b.Download()) {
    std::fprintf(stderr, "FAIL %s: Q8_0 and F16 rows differ\n", what.c_str());
    ++failures;
  }
}

void DenseCase(std::size_t m, std::size_t k, std::uint32_t tokens,
               std::size_t stride) {
  const Weights w = MakeWeights(m, k, 11U + static_cast<std::uint32_t>(m + k));
  Device q8(w.q8.size());
  Device f16(w.f16.size() * sizeof(__half));
  q8.Upload(w.q8);
  f16.Upload(w.f16);
  const std::size_t row = stride != 0 ? stride : k;
  Device x(std::size_t{tokens} * row * sizeof(__half));
  x.Upload(Activations(std::size_t{tokens} * row, 12U));
  Device out_q8(std::size_t{tokens} * m * sizeof(float));
  Device out_f16(std::size_t{tokens} * m * sizeof(float));
  if (!q::DenseF16Gemm(q::DenseWeights::kQ8_0, q8.get(), x.as<__half>(),
                       out_q8.as<float>(), tokens, m, k, nullptr, stride) ||
      !q::DenseF16Gemm(q::DenseWeights::kF16, f16.get(), x.as<__half>(),
                       out_f16.as<float>(), tokens, m, k, nullptr, stride))
    throw std::runtime_error("DenseF16Gemm rejected a supported shape");
  CheckHip(hipDeviceSynchronize(), "dense");
  Same(out_q8, out_f16,
       "dense " + std::to_string(m) + "x" + std::to_string(k) + " tokens " +
           std::to_string(tokens) + " stride " + std::to_string(stride));
}

void SsmCase(std::uint32_t tokens) {
  constexpr std::uint32_t m = 12288;
  constexpr std::uint32_t k = 2048;
  constexpr std::uint32_t channels = 8192;
  const Weights w = MakeWeights(m, k, 21U);
  Device q8(w.q8.size());
  Device f16(w.f16.size() * sizeof(__half));
  q8.Upload(w.q8);
  f16.Upload(w.f16);
  Device x(std::size_t{tokens} * k * sizeof(__half));
  x.Upload(Activations(std::size_t{tokens} * k, 22U));
  std::vector<float> taps(channels * 4);
  std::uint32_t seed = 23U;
  for (auto& v : taps)
    v = static_cast<float>(Next(&seed) % 1000) / 2000.0F;
  Device conv(taps.size() * sizeof(float));
  conv.Upload(taps);
  Device history(std::size_t{3} * channels * sizeof(float));
  const std::size_t qkvz_bytes = std::size_t{tokens} * m * sizeof(float);
  const std::size_t conv_bytes = std::size_t{tokens} * channels * sizeof(float);
  Device qkvz_q8(qkvz_bytes);
  Device qkvz_f16(qkvz_bytes);
  Device conv_q8(conv_bytes);
  Device conv_f16(conv_bytes);
  if (!q::DenseF16SsmGemm(q::DenseWeights::kQ8_0, q8.get(), x.as<__half>(),
                          conv.as<float>(), history.as<float>(),
                          qkvz_q8.as<float>(), conv_q8.as<float>(), tokens, m,
                          k, channels, 4, nullptr) ||
      !q::DenseF16SsmGemm(q::DenseWeights::kF16, f16.get(), x.as<__half>(),
                          conv.as<float>(), history.as<float>(),
                          qkvz_f16.as<float>(), conv_f16.as<float>(), tokens, m,
                          k, channels, 4, nullptr))
    throw std::runtime_error("DenseF16SsmGemm rejected a supported shape");
  CheckHip(hipDeviceSynchronize(), "ssm");
  Same(qkvz_q8, qkvz_f16, "ssm raw rows");
  Same(conv_q8, conv_f16, "ssm convolved rows");
}

void AttentionCase(std::uint32_t tokens) {
  constexpr std::uint32_t heads = 16;
  constexpr std::uint32_t m = (2 * heads + 4) * 256;
  constexpr std::uint32_t k = 2048;
  const Weights w = MakeWeights(m, k, 31U);
  Device q8(w.q8.size());
  Device f16(w.f16.size() * sizeof(__half));
  q8.Upload(w.q8);
  f16.Upload(w.f16);
  Device x(std::size_t{tokens} * k * sizeof(__half));
  x.Upload(Activations(std::size_t{tokens} * k, 32U));
  Device gamma(256 * sizeof(float));
  gamma.Upload(std::vector<float>(256, 1.0F));
  Device position(sizeof(std::uint32_t));
  const std::size_t q_bytes = std::size_t{tokens} * heads * 256 * sizeof(float);
  const std::size_t kv_bytes = std::size_t{tokens} * 2 * 256 * sizeof(__half);
  Device query_q8(q_bytes), gate_q8(q_bytes), keys_q8(kv_bytes),
      values_q8(kv_bytes);
  Device query_f16(q_bytes), gate_f16(q_bytes), keys_f16(kv_bytes),
      values_f16(kv_bytes);
  if (!q::AttentionF16Gemm(
          q::DenseWeights::kQ8_0, q8.get(), x.as<__half>(), gamma.as<float>(),
          gamma.as<float>(), query_q8.as<float>(), gate_q8.as<float>(),
          keys_q8.as<__half>(), values_q8.as<__half>(), tokens,
          position.as<std::uint32_t>(), 1.0e7F, 1.0e-6F, heads, k, nullptr) ||
      !q::AttentionF16Gemm(
          q::DenseWeights::kF16, f16.get(), x.as<__half>(), gamma.as<float>(),
          gamma.as<float>(), query_f16.as<float>(), gate_f16.as<float>(),
          keys_f16.as<__half>(), values_f16.as<__half>(), tokens,
          position.as<std::uint32_t>(), 1.0e7F, 1.0e-6F, heads, k, nullptr))
    throw std::runtime_error("AttentionF16Gemm rejected a supported shape");
  CheckHip(hipDeviceSynchronize(), "attention");
  Same(query_q8, query_f16, "attention queries");
  Same(gate_q8, gate_f16, "attention gates");
  Same(keys_q8, keys_f16, "attention keys");
  Same(values_q8, values_f16, "attention values");
}

/// Decode GEMV over F16 rows across batch widths 1..8: checks genuine FP32
/// activations against an FP64 reference (condition-normalized error
/// |y - ref| / sum(|w_i * x_i|)) and verifies bitwise batch-width invariance
/// across n = 1..8.
void SmallCase(std::uint32_t m, std::uint32_t k) {
  const Weights w = MakeWeights(m, k, 21U + m + k);
  Device f16(w.f16.size() * sizeof(__half));
  f16.Upload(w.f16);
  std::mt19937 rng(22U + m + k);
  std::uniform_real_distribution<float> dist(-1.5F, 1.5F);
  std::vector<float> x(std::size_t{8} * k);
  for (float& v : x)
    v = dist(rng);
  Device dx(x.size() * sizeof(float));
  dx.Upload(x);
  const std::string what =
      "small gemm " + std::to_string(m) + "x" + std::to_string(k);
  Device ref_out(std::size_t{8} * m * sizeof(float));
  q::SmallGemm(f16.get(), q::WeightType::kF16, dx.as<float>(),
               ref_out.as<float>(), 8, m, k, nullptr);
  CheckHip(hipDeviceSynchronize(), "small gemm n=8");
  const auto full = ref_out.Download();
  for (std::uint32_t n = 1; n < 8; ++n) {
    Device out(std::size_t{n} * m * sizeof(float));
    q::SmallGemm(f16.get(), q::WeightType::kF16, dx.as<float>(),
                 out.as<float>(), n, m, k, nullptr);
    CheckHip(hipDeviceSynchronize(), "small gemm");
    const auto got = out.Download();
    if (std::memcmp(got.data(), full.data(), got.size()) != 0) {
      std::fprintf(stderr, "FAIL %s: batch widths %u and 8 differ\n",
                   what.c_str(), n);
      ++failures;
    }
  }
  std::vector<float> y(std::size_t{8} * m);
  std::memcpy(y.data(), full.data(), y.size() * sizeof(float));
  double worst = 0.0;
  for (std::size_t t = 0; t < 8; ++t)
    for (std::size_t r = 0; r < m; ++r) {
      double ref = 0.0;
      double scale = 0.0;
      for (std::size_t i = 0; i < k; ++i) {
        const double term =
            double(__half2float(w.f16[r * k + i])) * double(x[t * k + i]);
        ref += term;
        scale += std::fabs(term);
      }
      worst = std::max(worst, std::fabs(double(y[t * m + r]) - ref) /
                                  std::max(scale, 1e-30));
    }
  if (worst > 1e-5) {
    std::fprintf(stderr, "FAIL %s: relative error %g\n", what.c_str(), worst);
    ++failures;
  }
}

/// BF16 rows with ordinary exponent spans and, every `escape_every` blocks,
/// a block spanning more than 16 exponents (an escaped C12 block). `ranged`
/// scales row r by 2^(r % 46 - 24): block bases from below kC12MinBase
/// (F16 subnormal scales) to past kC12MaxBase (F16 overflow).
std::vector<std::uint16_t> Bf16Rows(std::size_t rows, std::size_t k,
                                    std::uint32_t seed,
                                    std::size_t escape_every,
                                    bool ranged = false) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.0F, 0.02F);
  std::vector<std::uint16_t> w(rows * k);
  for (std::size_t i = 0; i < w.size(); ++i) {
    float v = dist(rng);
    if ((i / 32) % escape_every == 0 && i % 32 == 5)
      v = 3.0e-9F;  // far below the block's largest magnitude
    if (ranged)
      v = std::ldexp(v, static_cast<int>((i / k) % 46) - 24);
    w[i] = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(v) >> 16);
  }
  return w;
}

/// The decode projections over 12.25-bit copies (SmallGemmC12, its pair and
/// the shared expert's 512-wide down rows with SwiGLU in the load) against
/// SmallGemm over the F16 rows HalfProjection uploads (or the BF16 rows
/// themselves), byte for byte at every width, escaped blocks included.
void C12Case(std::uint32_t m, std::uint32_t k, bool bf16, bool ranged = false) {
  const auto bf = Bf16Rows(m, k, 41U + m + k, 151, ranged);
  std::vector<std::uint16_t> half(bf.size());
  for (std::size_t i = 0; i < bf.size(); ++i) {
    const auto h = static_cast<_Float16>(
        std::bit_cast<float>(static_cast<std::uint32_t>(bf[i]) << 16));
    half[i] = std::bit_cast<std::uint16_t>(h);
  }
  const std::vector<std::uint16_t>& values = bf16 ? bf : half;
  std::vector<std::uint8_t> rows(std::size_t{m} * k / 32 * q::kC12BlockBytes);
  std::vector<std::uint16_t> side;
  const std::size_t blocks = std::size_t{m} * k / 32;
  if (!q::EncodeC12(bf.data(), values.data(), m, k, rows.data(), &side,
                    ranged ? blocks / 4 : blocks / 100 + 16))
    throw std::runtime_error("EncodeC12 ran out of escape blocks");
  if (side.empty())
    throw std::runtime_error("C12 case has no escaped blocks");
  Device dw(values.size() * 2);
  dw.Upload(values);
  Device dc(rows.size());
  dc.Upload(rows);
  Device ds(side.size() * 2);
  ds.Upload(side);
  const q::C12Weights c12{dc.get(), ds.get(), bf16};
  const q::WeightType type = bf16 ? q::WeightType::kBF16 : q::WeightType::kF16;
  std::mt19937 rng(43U + m);
  std::uniform_real_distribution<float> dist(-1.5F, 1.5F);
  std::vector<float> x(std::size_t{8} * k), up(std::size_t{8} * k);
  for (float& v : x)
    v = dist(rng);
  for (float& v : up)
    v = dist(rng);
  Device dx(x.size() * sizeof(float));
  dx.Upload(x);
  Device dup(up.size() * sizeof(float));
  dup.Upload(up);
  const std::string what = std::string(bf16 ? "bf16" : "f16") +
                           (ranged ? " ranged" : "") + " c12 " +
                           std::to_string(m) + "x" + std::to_string(k);
  for (std::uint32_t n = 1; n <= 8; ++n) {
    Device ref(std::size_t{n} * m * sizeof(float));
    Device got(std::size_t{n} * m * sizeof(float));
    if (k == q::kC12NarrowK && !bf16) {
      // SwiGLU in the load against Swiglu's stored rows.
      Device gate(std::size_t{n} * k * sizeof(float));
      CheckHip(hipMemcpy(gate.get(), dx.get(), gate.bytes(),
                         hipMemcpyDeviceToDevice),
               "copy gate");
      if (!q::SmallGemmC12Swiglu(c12, dx.as<float>(), dup.as<float>(),
                                 got.as<float>(), n, m, nullptr))
        throw std::runtime_error("SmallGemmC12Swiglu rejected " + what);
      q::Swiglu(gate.as<float>(), dup.as<float>(), std::size_t{n} * k, nullptr);
      q::SmallGemm(dw.get(), type, gate.as<float>(), ref.as<float>(), n, m, k,
                   nullptr);
    } else {
      if (!q::SmallGemmC12(c12, dx.as<float>(), got.as<float>(), n, m, k,
                           nullptr))
        throw std::runtime_error("SmallGemmC12 rejected " + what);
      q::SmallGemm(dw.get(), type, dx.as<float>(), ref.as<float>(), n, m, k,
                   nullptr);
    }
    CheckHip(hipDeviceSynchronize(), "c12 gemm");
    if (got.Download() != ref.Download()) {
      std::fprintf(stderr, "FAIL %s n=%u: C12 and SmallGemm differ\n",
                   what.c_str(), n);
      ++failures;
    }
  }
  // A full launch with another one of the pass behind it (`again`) loads its
  // weights another way, for the same bits.
  if (k != q::kC12NarrowK || bf16) {
    Device ref(std::size_t{8} * m * sizeof(float));
    Device got(std::size_t{8} * m * sizeof(float));
    if (!q::SmallGemmC12(c12, dx.as<float>(), got.as<float>(), 8, m, k, nullptr,
                         {}, true))
      throw std::runtime_error("SmallGemmC12 rejected a slice of " + what);
    q::SmallGemm(dw.get(), type, dx.as<float>(), ref.as<float>(), 8, m, k,
                 nullptr);
    CheckHip(hipDeviceSynchronize(), "c12 slice");
    if (got.Download() != ref.Download()) {
      std::fprintf(stderr, "FAIL %s: C12 slice and SmallGemm differ\n",
                   what.c_str());
      ++failures;
    }
  }
  // Nine to sixteen rows in one launch (two tokens per wave) against the
  // same rows in launches of eight and the rest.
  if (k != q::kC12NarrowK && k != q::kC12MixerK) {
    std::vector<float> wide_x(std::size_t{16} * k);
    for (float& v : wide_x)
      v = dist(rng);
    Device dwx(wide_x.size() * sizeof(float));
    dwx.Upload(wide_x);
    for (std::uint32_t n = 9; n <= 16; ++n) {
      Device got(std::size_t{n} * m * sizeof(float));
      Device ref(std::size_t{n} * m * sizeof(float));
      if (!q::SmallGemmC12(c12, dwx.as<float>(), got.as<float>(), n, m, k,
                           nullptr) ||
          !q::SmallGemmC12(c12, dwx.as<float>(), ref.as<float>(), 8, m, k,
                           nullptr) ||
          !q::SmallGemmC12(c12, dwx.as<float>() + std::size_t{8} * k,
                           ref.as<float>() + std::size_t{8} * m, n - 8, m, k,
                           nullptr))
        throw std::runtime_error("SmallGemmC12 rejected wide " + what);
      CheckHip(hipDeviceSynchronize(), "c12 wide");
      if (got.Download() != ref.Download()) {
        std::fprintf(stderr,
                     "FAIL %s n=%u: C12 wide and split launches differ\n",
                     what.c_str(), n);
        ++failures;
      }
      if (n < 16)
        continue;
      if (!q::SmallGemmC12(c12, dwx.as<float>(), got.as<float>(), n, m, k,
                           nullptr, {}, true))
        throw std::runtime_error("SmallGemmC12 rejected a wide slice " + what);
      CheckHip(hipDeviceSynchronize(), "c12 wide slice");
      if (got.Download() != ref.Download()) {
        std::fprintf(stderr, "FAIL %s: C12 wide slice differs\n", what.c_str());
        ++failures;
      }
    }
  }
  if (bf16 || k == q::kC12NarrowK || k == q::kC12MixerK)
    return;
  // The pair launch (gate and up rows of one width) against two launches.
  Device pa(std::size_t{8} * m * sizeof(float));
  Device pb(std::size_t{8} * m * sizeof(float));
  Device sa(std::size_t{8} * m * sizeof(float));
  for (std::uint32_t n = 1; n <= 8; ++n) {
    if (!q::SmallGemmC12Pair(c12, c12, dx.as<float>(), pa.as<float>(),
                             pb.as<float>(), n, m, m, k, nullptr))
      throw std::runtime_error("SmallGemmC12Pair rejected " + what);
    q::SmallGemm(dw.get(), type, dx.as<float>(), sa.as<float>(), n, m, k,
                 nullptr);
    CheckHip(hipDeviceSynchronize(), "c12 pair");
    if (pa.Download() != sa.Download() || pb.Download() != sa.Download()) {
      std::fprintf(stderr, "FAIL %s n=%u: C12 pair and SmallGemm differ\n",
                   what.c_str(), n);
      ++failures;
    }
  }
}

/// Every token width over an entropy-coded copy (SmallGemmC11) against
/// SmallGemm over the F16 rows, bit for bit. Rows of different scale, zeros,
/// F16 subnormals and lone exponents cover the shifts and the escape code;
/// launches on one claim counter cover its reset. One host object encodes
/// every case.
void C11Case(std::uint32_t m, std::uint32_t k, q::C11Host* host) {
  const std::string what = "c11 " + std::to_string(m) + "x" + std::to_string(k);
  std::mt19937 rng(47U + m + k);
  std::normal_distribution<float> dist(0.0F, 0.02F);
  std::vector<std::uint16_t> bf(std::size_t{m} * k), half(bf.size());
  for (std::size_t i = 0; i < bf.size(); ++i) {
    float v = std::ldexp(dist(rng), static_cast<int>(i / k % 3) - 1);
    if (i % 4099 == 0)
      v = i % 2 == 0 ? 0.0F : -0.0F;
    else if (i % 5003 == 0)
      v = std::ldexp(v, i % 2 == 0 ? 4 : -12);
    bf[i] = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(v) >> 16);
    half[i] = std::bit_cast<std::uint16_t>(static_cast<_Float16>(
        std::bit_cast<float>(static_cast<std::uint32_t>(bf[i]) << 16)));
  }
  std::vector<const std::uint16_t*> rows(m);
  for (std::uint32_t r = 0; r < m; ++r)
    rows[r] = bf.data() + std::size_t{r} * k;
  if (!q::EncodeC11(rows, k, host))
    throw std::runtime_error("EncodeC11 rejected " + what);
  Device table(host->table.size() * 4), headers(host->header_bytes),
      data(host->data_words * 4), claims(4), dw(half.size() * 2);
  table.Upload(host->table);
  headers.Upload(std::vector<std::uint8_t>(
      host->headers.begin(),
      host->headers.begin() + static_cast<std::ptrdiff_t>(host->header_bytes)));
  data.Upload(std::vector<std::uint32_t>(
      host->data.begin(),
      host->data.begin() + static_cast<std::ptrdiff_t>(host->data_words)));
  claims.Upload(std::vector<std::uint32_t>{0});
  dw.Upload(half);
  const q::C11Weights c11{data.as<std::uint32_t>(), headers.as<std::uint8_t>(),
                          table.as<std::uint32_t>(), host->min_length};
  std::uniform_real_distribution<float> input(-1.5F, 1.5F);
  const std::uint32_t widest = q::C11MaxRows(k);
  if (widest != (k == 2048 ? 8U : 4U))
    throw std::runtime_error("C11MaxRows changed for " + what);
  for (std::uint32_t launch = 0; launch < widest + 2; ++launch) {
    // One token three times, then the wider passes.
    const std::uint32_t tokens = launch < 3 ? 1 : launch - 1;
    std::vector<float> x(std::size_t{tokens} * k);
    for (float& v : x)
      v = input(rng);
    const std::size_t out_bytes = std::size_t{tokens} * m * sizeof(float);
    Device dx(x.size() * sizeof(float)), got(out_bytes), ref(out_bytes);
    dx.Upload(x);
    if (!q::SmallGemmC11(c11, dx.as<float>(), got.as<float>(), tokens, m, k,
                         claims.as<std::uint32_t>(), nullptr))
      throw std::runtime_error("SmallGemmC11 rejected " + what);
    q::SmallGemm(dw.get(), q::WeightType::kF16, dx.as<float>(), ref.as<float>(),
                 tokens, m, k, nullptr);
    CheckHip(hipDeviceSynchronize(), "c11 gemm");
    const auto left = claims.Download();
    if (got.Download() != ref.Download() ||
        std::any_of(left.begin(), left.end(), [](auto b) { return b != 0; })) {
      std::fprintf(stderr,
                   "FAIL %s launch %u, %u tokens: C11 and SmallGemm differ\n",
                   what.c_str(), launch, tokens);
      ++failures;
    }
  }
  if (q::SmallGemmC11(c11, dw.as<float>(), dw.as<float>(), widest + 1, m, k,
                      claims.as<std::uint32_t>(), nullptr))
    throw std::runtime_error("SmallGemmC11 took too many tokens for " + what);
}

/// What the format cannot hold is refused, not approximated.
void C11Refusals(q::C11Host* host) {
  std::vector<std::uint16_t> row(q::kC11ChunkK, 0x3c00);
  const std::vector<const std::uint16_t*> two(2, row.data());
  if (q::EncodeC11({row.data()}, q::kC11ChunkK, host))
    throw std::runtime_error("EncodeC11 took an odd number of chunks");
  if (q::EncodeC11(two, 512, host))
    throw std::runtime_error("EncodeC11 took a 512-wide row");
  row[7] = 0x4280;  // 64
  if (q::EncodeC11(two, q::kC11ChunkK, host))
    throw std::runtime_error("EncodeC11 took a weight of 64");
  // Uniform exponents need more bits than the copy may take.
  std::mt19937 rng(5U);
  std::vector<std::uint16_t> wide(std::size_t{64} * q::kC11ChunkK);
  for (auto& v : wide)
    v = static_cast<std::uint16_t>((103U + rng() % 30U) << 7 | (rng() & 0x7fU));
  std::vector<const std::uint16_t*> rows;
  for (std::size_t r = 0; r < 64; ++r)
    rows.push_back(wide.data() + r * q::kC11ChunkK);
  if (q::EncodeC11(rows, q::kC11ChunkK, host))
    throw std::runtime_error("EncodeC11 took incompressible exponents");
}

/// The F16 rows of BF16 weights (as HalfProjection uploads them) and their
/// 12.25-bit copy with the escaped blocks' rows after it, as the dense routes
/// read DenseWeights::kC12.
struct C12Rows {
  std::vector<std::uint16_t> f16;
  std::vector<std::uint8_t> c12;
};

C12Rows MakeC12Rows(std::size_t m, std::size_t k, std::uint32_t seed,
                    bool ranged = false) {
  const auto bf = Bf16Rows(m, k, seed, 151, ranged);
  std::vector<std::uint16_t> half(bf.size());
  for (std::size_t i = 0; i < bf.size(); ++i)
    half[i] = std::bit_cast<std::uint16_t>(static_cast<_Float16>(
        std::bit_cast<float>(static_cast<std::uint32_t>(bf[i]) << 16)));
  const std::size_t blocks = m * k / 32;
  std::vector<std::uint8_t> rows(blocks * q::kC12BlockBytes);
  std::vector<std::uint16_t> side;
  if (!q::EncodeC12(bf.data(), half.data(), m, k, rows.data(), &side,
                    ranged ? blocks / 4 : blocks / 100 + 16) ||
      side.empty())
    throw std::runtime_error("C12 rows without escaped blocks");
  rows.resize(rows.size() + side.size() * 2);
  std::memcpy(rows.data() + blocks * q::kC12BlockBytes, side.data(),
              side.size() * 2);
  return {std::move(half), std::move(rows)};
}

void SameRows(const Device& a, const Device& b, const std::string& what) {
  if (a.Download() != b.Download()) {
    std::fprintf(stderr, "FAIL %s: F16 and C12 rows differ\n", what.c_str());
    ++failures;
  }
}

/// The prefill HC mixer over unquantized rows (HcDownF16Gemm, HcMixF16Gemm):
/// the F16 and the 12.25-bit rows against the separate projections, and the
/// last row as a batch of its own.
void HcMixerCase(std::uint32_t tokens) {
  constexpr std::uint32_t hidden = 2048, rank = 256, dim = 4 * hidden;
  constexpr std::size_t pad = 128, stride = dim + pad;
  const C12Rows down = MakeC12Rows(rank, dim, 61U);
  const C12Rows up = MakeC12Rows(dim, rank, 62U);
  Device down_f16(down.f16.size() * 2), down_c12(down.c12.size());
  Device up_f16(up.f16.size() * 2), up_c12(up.c12.size());
  down_f16.Upload(down.f16);
  down_c12.Upload(down.c12);
  up_f16.Upload(up.f16);
  up_c12.Upload(up.c12);
  Device xn(std::size_t{tokens} * stride * sizeof(__half));
  xn.Upload(Activations(std::size_t{tokens} * stride, 63U));
  const std::size_t lows = std::size_t{tokens} * rank;
  const std::size_t outs = std::size_t{tokens} * hidden;
  const std::string what = "HC mixer tokens " + std::to_string(tokens);

  Device low(lows * sizeof(float)), low_ref(lows * sizeof(__half));
  Device gate(std::size_t{tokens} * dim * sizeof(float));
  Device mixed_ref(outs * sizeof(float));
  // UnquantizedF16Gemm's two chains round differently; this one matches.
  if (!q::DenseF16Gemm(q::DenseWeights::kF16, down_f16.get(), xn.as<__half>(),
                       low.as<float>(), tokens, rank, dim, nullptr, stride))
    throw std::runtime_error("HC down reference rejected");
  q::SiluScale(low.as<float>(), 0.25F, lows, nullptr);
  q::NarrowActivations(low.as<float>(), low_ref.get(), false, lows, nullptr);
  if (!q::DenseF16Gemm(q::DenseWeights::kF16, up_f16.get(),
                       low_ref.as<__half>(), gate.as<float>(), tokens, dim,
                       rank, nullptr))
    throw std::runtime_error("HC up reference rejected");
  q::HcMixEpilogueVec4F16(xn.as<__half>(), gate.as<float>(), nullptr,
                          mixed_ref.as<float>(), nullptr, nullptr, nullptr,
                          tokens, hidden, nullptr, 0, pad);
  for (const bool c12 : {false, true}) {
    const auto format = c12 ? q::DenseWeights::kC12 : q::DenseWeights::kF16;
    const void* d = c12 ? down_c12.get() : down_f16.get();
    const void* u = c12 ? up_c12.get() : up_f16.get();
    Device low_out(lows * sizeof(__half)), mixed(outs * sizeof(float));
    if (!q::HcDownF16Gemm(format, d, xn.as<__half>(), stride,
                          low_out.as<__half>(), tokens, rank, dim, nullptr) ||
        !q::HcMixF16Gemm(format, u, low_out.as<__half>(), xn.as<__half>(),
                         nullptr, mixed.as<float>(), nullptr, nullptr, nullptr,
                         tokens, hidden, rank, nullptr, 0, pad))
      throw std::runtime_error("HC mixer rejected its rows");
    CheckHip(hipDeviceSynchronize(), "HC mixer");
    SameRows(low_ref, low_out, what + (c12 ? " C12" : " F16") + " down");
    SameRows(mixed_ref, mixed, what + (c12 ? " C12" : " F16") + " mixed");
    Device low_one(rank * sizeof(__half)), one(hidden * sizeof(float));
    const auto* last = xn.as<__half>() + std::size_t{tokens - 1} * stride;
    if (!q::HcDownF16Gemm(format, d, last, stride, low_one.as<__half>(), 1,
                          rank, dim, nullptr) ||
        !q::HcMixF16Gemm(format, u, low_one.as<__half>(), last, nullptr,
                         one.as<float>(), nullptr, nullptr, nullptr, 1, hidden,
                         rank, nullptr, 0, pad))
      throw std::runtime_error("HC mixer rejected one row");
    CheckHip(hipDeviceSynchronize(), "HC mixer row");
    const auto all = mixed.Download();
    const auto row = one.Download();
    if (!std::equal(row.begin(), row.end(),
                    all.end() - static_cast<std::ptrdiff_t>(row.size()))) {
      std::fprintf(stderr, "FAIL %s: a row depends on its batch\n",
                   what.c_str());
      ++failures;
    }
  }
}

/// DenseF16Gemm's tile plans over the 12.25-bit copy against the F16 rows.
void C12DenseCase(std::size_t m, std::size_t k, std::uint32_t tokens,
                  std::size_t stride, bool ranged = false) {
  const C12Rows host =
      MakeC12Rows(m, k, 51U + static_cast<std::uint32_t>(m + k), ranged);
  Device f16(host.f16.size() * 2), c12(host.c12.size());
  f16.Upload(host.f16);
  c12.Upload(host.c12);
  const std::size_t row = stride != 0 ? stride : k;
  Device x(std::size_t{tokens} * row * sizeof(__half));
  x.Upload(Activations(std::size_t{tokens} * row, 52U));
  Device out_f16(std::size_t{tokens} * m * sizeof(float));
  Device out_c12(std::size_t{tokens} * m * sizeof(float));
  if (!q::DenseF16Gemm(q::DenseWeights::kF16, f16.get(), x.as<__half>(),
                       out_f16.as<float>(), tokens, m, k, nullptr, stride) ||
      !q::DenseF16Gemm(q::DenseWeights::kC12, c12.get(), x.as<__half>(),
                       out_c12.as<float>(), tokens, m, k, nullptr, stride))
    throw std::runtime_error("DenseF16Gemm rejected a C12 shape");
  CheckHip(hipDeviceSynchronize(), "c12 dense");
  SameRows(out_f16, out_c12,
           "c12 dense " + std::to_string(m) + "x" + std::to_string(k) +
               " tokens " + std::to_string(tokens) + " stride " +
               std::to_string(stride) + (ranged ? " ranged" : ""));
}

/// The fused SSM projection (both launches) and the fused attention
/// projection over the 12.25-bit copies.
void C12FusedCase(std::uint32_t tokens) {
  {
    constexpr std::uint32_t m = 12288, k = 2048, channels = 8192;
    const C12Rows host = MakeC12Rows(m, k, 61U);
    Device f16(host.f16.size() * 2), c12(host.c12.size());
    f16.Upload(host.f16);
    c12.Upload(host.c12);
    Device x(std::size_t{tokens} * k * sizeof(__half));
    x.Upload(Activations(std::size_t{tokens} * k, 62U));
    std::vector<float> taps(channels * 4);
    std::uint32_t seed = 63U;
    for (auto& v : taps)
      v = static_cast<float>(Next(&seed) % 1000) / 2000.0F;
    Device conv(taps.size() * sizeof(float));
    conv.Upload(taps);
    Device history(std::size_t{3} * channels * sizeof(float));
    const std::size_t qkvz_bytes = std::size_t{tokens} * m * sizeof(float);
    const std::size_t conv_bytes =
        std::size_t{tokens} * channels * sizeof(float);
    Device qkvz_f16(qkvz_bytes), qkvz_c12(qkvz_bytes);
    Device conv_f16(conv_bytes), conv_c12(conv_bytes);
    hipStream_t z_stream = nullptr;
    hipEvent_t z_start = nullptr;
    CheckHip(hipStreamCreate(&z_stream), "hipStreamCreate");
    CheckHip(hipEventCreateWithFlags(&z_start, hipEventDisableTiming),
             "hipEventCreate");
    const bool ok =
        q::DenseF16SsmGemm(q::DenseWeights::kF16, f16.get(), x.as<__half>(),
                           conv.as<float>(), history.as<float>(),
                           qkvz_f16.as<float>(), conv_f16.as<float>(), tokens,
                           m, k, channels, 4, nullptr) &&
        q::DenseF16SsmGemm(q::DenseWeights::kC12, c12.get(), x.as<__half>(),
                           conv.as<float>(), history.as<float>(),
                           qkvz_c12.as<float>(), conv_c12.as<float>(), tokens,
                           m, k, channels, 4, nullptr, {}, z_stream, z_start);
    CheckHip(hipDeviceSynchronize(), "c12 ssm");
    (void)hipEventDestroy(z_start);
    (void)hipStreamDestroy(z_stream);
    if (!ok)
      throw std::runtime_error("DenseF16SsmGemm rejected a C12 shape");
    SameRows(qkvz_f16, qkvz_c12, "c12 ssm raw rows");
    SameRows(conv_f16, conv_c12, "c12 ssm convolved rows");
  }
  constexpr std::uint32_t heads = 16;
  constexpr std::uint32_t m = (2 * heads + 4) * 256;
  constexpr std::uint32_t k = 2048;
  const C12Rows host = MakeC12Rows(m, k, 71U);
  Device f16(host.f16.size() * 2), c12(host.c12.size());
  f16.Upload(host.f16);
  c12.Upload(host.c12);
  Device x(std::size_t{tokens} * k * sizeof(__half));
  x.Upload(Activations(std::size_t{tokens} * k, 72U));
  Device gamma(256 * sizeof(float));
  gamma.Upload(std::vector<float>(256, 1.0F));
  Device position(sizeof(std::uint32_t));
  const std::size_t q_bytes = std::size_t{tokens} * heads * 256 * sizeof(float);
  const std::size_t kv_bytes = std::size_t{tokens} * 2 * 256 * sizeof(__half);
  Device query_f16(q_bytes), gate_f16(q_bytes), keys_f16(kv_bytes),
      values_f16(kv_bytes);
  Device query_c12(q_bytes), gate_c12(q_bytes), keys_c12(kv_bytes),
      values_c12(kv_bytes);
  if (!q::AttentionF16Gemm(
          q::DenseWeights::kF16, f16.get(), x.as<__half>(), gamma.as<float>(),
          gamma.as<float>(), query_f16.as<float>(), gate_f16.as<float>(),
          keys_f16.as<__half>(), values_f16.as<__half>(), tokens,
          position.as<std::uint32_t>(), 1.0e7F, 1.0e-6F, heads, k, nullptr) ||
      !q::AttentionF16Gemm(
          q::DenseWeights::kC12, c12.get(), x.as<__half>(), gamma.as<float>(),
          gamma.as<float>(), query_c12.as<float>(), gate_c12.as<float>(),
          keys_c12.as<__half>(), values_c12.as<__half>(), tokens,
          position.as<std::uint32_t>(), 1.0e7F, 1.0e-6F, heads, k, nullptr))
    throw std::runtime_error("AttentionF16Gemm rejected a C12 shape");
  CheckHip(hipDeviceSynchronize(), "c12 attention");
  SameRows(query_f16, query_c12, "c12 attention queries");
  SameRows(gate_f16, gate_c12, "c12 attention gates");
  SameRows(keys_f16, keys_c12, "c12 attention keys");
  SameRows(values_f16, values_c12, "c12 attention values");
}

/// The shared-expert gate/up pair in one launch against its two SmallGemm
/// launches, bit for bit (one F16 token row, supporting equal or unequal rows).
void PairCase(std::uint32_t m_a, std::uint32_t m_b, std::uint32_t k) {
  const Weights wa = MakeWeights(m_a, k, 31U + m_a);
  const Weights wb = MakeWeights(m_b, k, 32U + m_b);
  Device a(wa.f16.size() * sizeof(__half));
  Device b(wb.f16.size() * sizeof(__half));
  a.Upload(wa.f16);
  b.Upload(wb.f16);
  std::mt19937 rng(33U + m_a + m_b + k);
  std::uniform_real_distribution<float> dist(-1.5F, 1.5F);
  std::vector<float> x(k);
  for (float& v : x)
    v = dist(rng);
  Device dx(x.size() * sizeof(float));
  dx.Upload(x);
  Device pa(std::size_t{m_a} * sizeof(float));
  Device pb(std::size_t{m_b} * sizeof(float));
  Device sa(std::size_t{m_a} * sizeof(float));
  Device sb(std::size_t{m_b} * sizeof(float));
  if (!q::SmallGemmPair(a.get(), b.get(), q::WeightType::kF16, dx.as<float>(),
                        pa.as<float>(), pb.as<float>(), 1, m_a, m_b, k,
                        nullptr))
    throw std::runtime_error("SmallGemmPair rejected a supported shape");
  if (q::SmallGemmPair(a.get(), b.get(), q::WeightType::kF16, dx.as<float>(),
                       pa.as<float>(), pb.as<float>(), 2, m_a, m_b, k, nullptr))
    throw std::runtime_error("SmallGemmPair accepted n_tokens=2");
  q::SmallGemm(a.get(), q::WeightType::kF16, dx.as<float>(), sa.as<float>(), 1,
               m_a, k, nullptr);
  q::SmallGemm(b.get(), q::WeightType::kF16, dx.as<float>(), sb.as<float>(), 1,
               m_b, k, nullptr);
  CheckHip(hipDeviceSynchronize(), "pair gemm");
  const std::string what = "pair gemm " + std::to_string(m_a) + "+" +
                           std::to_string(m_b) + "x" + std::to_string(k);
  if (pa.Download() != sa.Download() || pb.Download() != sb.Download()) {
    std::fprintf(stderr, "FAIL %s: pair and separate launches differ\n",
                 what.c_str());
    ++failures;
  }
}

/// Edge cases on the cooperative F16 fast path: cancellation-heavy terms,
/// signed zeros, F16/FP32 subnormals, and guard sentinels around output.
void SmallEdgeCase() {
  constexpr std::uint32_t m = 512, k = 2048, n = 4;
  constexpr std::size_t kGuard = 64;
  constexpr std::uint32_t kSentinel = 0xDEADBEEFU;
  std::mt19937 rng(77U);
  std::uniform_real_distribution<float> dist(-0.5F, 0.5F);
  std::vector<__half> w(std::size_t{m} * k);
  std::vector<float> x(std::size_t{n} * k);
  for (std::uint32_t t = 0; t < n; ++t)
    for (std::uint32_t i = 0; i < k; ++i) {
      if (t == 1)
        x[t * k + i] = ((i & 1) ? 512.0F : -512.0F) + dist(rng) * 1e-3F;
      else if (t == 2)
        x[t * k + i] = (i % 3 == 0)   ? -0.0F
                       : (i % 3 == 1) ? 0.0F
                                      : 1e-40F * ((i & 1) ? -1.0F : 1.0F);
      else
        x[t * k + i] = dist(rng);
    }
  for (std::uint32_t r = 0; r < m; ++r)
    for (std::uint32_t i = 0; i < k; ++i) {
      if (r < 128)
        w[r * k + i] =
            __float2half(((i & 2) ? 16.0F : -16.0F) + dist(rng) * 0.01F);
      else if (r < 256)
        w[r * k + i] = std::bit_cast<__half>(
            static_cast<std::uint16_t>(((r + i) & 1) ? 0x8000U : 0x0000U));
      else if (r < 384)
        w[r * k + i] = std::bit_cast<__half>(static_cast<std::uint16_t>(
            ((r * 17 + i) & 0x03FFU) | (((r + i) & 1) ? 0x8000U : 0x0000U)));
      else if (r == 509 && i == 17)
        w[r * k + i] = std::bit_cast<__half>(std::uint16_t{0x7E00U});  // qNaN
      else if (r == 510 && i == 131)
        w[r * k + i] = std::bit_cast<__half>(std::uint16_t{0x7C00U});  // +Inf
      else if (r == 511 && i == 259)
        w[r * k + i] = std::bit_cast<__half>(std::uint16_t{0xFC00U});  // -Inf
      else
        w[r * k + i] = __float2half(dist(rng));
    }
  Device dw(w.size() * sizeof(__half));
  Device dx(x.size() * sizeof(float));
  dw.Upload(w);
  dx.Upload(x);
  const std::size_t elems = std::size_t{n} * m;
  std::vector<std::uint32_t> init(elems + 2 * kGuard, kSentinel);
  Device dout(init.size() * sizeof(std::uint32_t));
  dout.Upload(init);
  q::SmallGemm(dw.get(), q::WeightType::kF16, dx.as<float>(),
               reinterpret_cast<float*>(dout.as<std::uint32_t>() + kGuard), n,
               m, k, nullptr);
  CheckHip(hipDeviceSynchronize(), "small edge");
  const auto bytes = dout.Download();
  std::vector<std::uint32_t> raw(init.size());
  std::memcpy(raw.data(), bytes.data(), bytes.size());
  for (std::size_t i = 0; i < kGuard; ++i) {
    if (raw[i] != kSentinel || raw[kGuard + elems + i] != kSentinel) {
      std::fprintf(stderr, "FAIL small edge: guard sentinel corrupted\n");
      ++failures;
      return;
    }
  }
  // Ensure every interior output element was written (none left at sentinel).
  for (std::size_t j = 0; j < elems; ++j) {
    if (raw[kGuard + j] == kSentinel) {
      std::fprintf(stderr,
                   "FAIL small edge: interior element %zu left unwritten\n", j);
      ++failures;
      return;
    }
  }
  // Independently validate all tokens (including cancellation-heavy token 1
  // and signed-zero/subnormal token 2) against an FP64 reference.
  std::vector<float> y(elems);
  std::memcpy(y.data(), raw.data() + kGuard, elems * sizeof(float));
  double worst = 0.0;
  for (std::uint32_t t = 0; t < n; ++t) {
    for (std::uint32_t r = 0; r < m; ++r) {
      const float got = y[static_cast<std::size_t>(t) * m + r];
      if (r == 509) {
        if (!std::isnan(got)) {
          std::fprintf(stderr, "FAIL small edge: expected NaN at t=%u r=%u\n",
                       t, r);
          ++failures;
          return;
        }
        continue;
      }
      if (r == 510 || r == 511) {
        if (std::isfinite(got)) {
          std::fprintf(
              stderr,
              "FAIL small edge: expected non-finite at Inf row t=%u r=%u\n", t,
              r);
          ++failures;
          return;
        }
        continue;
      }
      if (!std::isfinite(got)) {
        std::fprintf(stderr, "FAIL small edge: non-finite output t=%u r=%u\n",
                     t, r);
        ++failures;
        return;
      }
      if (r >= 128 && r < 256 && got != 0.0F) {
        std::fprintf(stderr,
                     "FAIL small edge: signed-zero row t=%u r=%u got %g\n", t,
                     r, double(got));
        ++failures;
        return;
      }
      double ref = 0.0;
      double scale = 0.0;
      for (std::uint32_t i = 0; i < k; ++i) {
        const double term =
            double(__half2float(w[static_cast<std::size_t>(r) * k + i])) *
            double(x[static_cast<std::size_t>(t) * k + i]);
        ref += term;
        scale += std::fabs(term);
      }
      worst = std::max(worst,
                       std::fabs(double(got) - ref) / std::max(scale, 1e-30));
    }
  }
  if (worst > 1e-5) {
    std::fprintf(stderr, "FAIL small edge: condition-normalized error %g\n",
                 worst);
    ++failures;
  }
  // Verify batch widths 1..3 match the leading tokens of batch-width 4 bitwise.
  for (std::uint32_t nb = 1; nb < n; ++nb) {
    Device dsub(static_cast<std::size_t>(nb) * m * sizeof(float));
    q::SmallGemm(dw.get(), q::WeightType::kF16, dx.as<float>(),
                 dsub.as<float>(), nb, m, k, nullptr);
    CheckHip(hipDeviceSynchronize(), "small edge sub-batch");
    const auto bsub = dsub.Download();
    if (std::memcmp(bsub.data(), bytes.data() + kGuard * sizeof(float),
                    bsub.size()) != 0) {
      std::fprintf(stderr, "FAIL small edge: batch widths %u and %u differ\n",
                   nb, n);
      ++failures;
    }
  }
}

/// Public-API cross-check between the cooperative path (n=1..8), the preserved
/// grouped legacy path (n=16, mixed n=11), and the unaligned fallback (+2 B).
void SmallLegacyCrossCheck() {
  constexpr std::uint32_t m = 512, k = 2048;
  const Weights w = MakeWeights(m, k, 91U);
  std::vector<__half> w_pad(w.f16.size() + 1);
  w_pad[0] = __float2half(0.0F);
  std::copy(w.f16.begin(), w.f16.end(), w_pad.begin() + 1);
  Device dw(w.f16.size() * sizeof(__half));
  Device dw_pad(w_pad.size() * sizeof(__half));
  dw.Upload(w.f16);
  dw_pad.Upload(w_pad);

  std::mt19937 rng(92U);
  std::uniform_real_distribution<float> dist(-1.5F, 1.5F);
  std::vector<float> x(std::size_t{16} * k);
  for (float& v : x)
    v = dist(rng);
  Device dx(x.size() * sizeof(float));
  dx.Upload(x);

  // n=16 runs purely through the preserved grouped legacy kernel (2x8).
  // n=11 mixes 8 legacy grouped rows + 3 cooperative tail rows.
  Device out16(std::size_t{16} * m * sizeof(float));
  Device out11(std::size_t{11} * m * sizeof(float));
  Device out8_coop(std::size_t{8} * m * sizeof(float));
  Device out3_tail(std::size_t{3} * m * sizeof(float));
  Device out4_unal(std::size_t{4} * m * sizeof(float));

  q::SmallGemm(dw.get(), q::WeightType::kF16, dx.as<float>(), out16.as<float>(),
               16, m, k, nullptr);
  q::SmallGemm(dw.get(), q::WeightType::kF16, dx.as<float>(), out11.as<float>(),
               11, m, k, nullptr);
  q::SmallGemm(dw.get(), q::WeightType::kF16, dx.as<float>(),
               out8_coop.as<float>(), 8, m, k, nullptr);
  q::SmallGemm(dw.get(), q::WeightType::kF16, dx.as<float>() + 8 * k,
               out3_tail.as<float>(), 3, m, k, nullptr);
  q::SmallGemm(static_cast<const __half*>(dw_pad.get()) + 1,
               q::WeightType::kF16, dx.as<float>(), out4_unal.as<float>(), 4, m,
               k, nullptr);
  CheckHip(hipDeviceSynchronize(), "small legacy cross-check");

  const auto b16 = out16.Download();
  const auto b11 = out11.Download();
  const auto b8 = out8_coop.Download();
  const auto b3 = out3_tail.Download();
  const auto bu = out4_unal.Download();

  if (std::memcmp(b11.data(), b16.data(), std::size_t{8} * m * sizeof(float)) !=
      0) {
    std::fprintf(stderr, "FAIL small legacy: n=11 and n=16 head rows differ\n");
    ++failures;
  }
  if (std::memcmp(b11.data() + std::size_t{8} * m * sizeof(float), b3.data(),
                  b3.size()) != 0) {
    std::fprintf(stderr, "FAIL small legacy: n=11 tail and n=3 coop differ\n");
    ++failures;
  }
  std::vector<float> y16(std::size_t{8} * m), y8(std::size_t{8} * m),
      yu(std::size_t{4} * m);
  std::memcpy(y16.data(), b16.data(), y16.size() * sizeof(float));
  std::memcpy(y8.data(), b8.data(), y8.size() * sizeof(float));
  std::memcpy(yu.data(), bu.data(), yu.size() * sizeof(float));
  double worst_grouped = 0.0, worst_unal = 0.0;
  for (std::uint32_t t = 0; t < 8; ++t) {
    for (std::uint32_t r = 0; r < m; ++r) {
      double scale = 0.0;
      for (std::uint32_t i = 0; i < k; ++i)
        scale += std::fabs(
            double(__half2float(w.f16[static_cast<std::size_t>(r) * k + i])) *
            double(x[static_cast<std::size_t>(t) * k + i]));
      const double denom = std::max(scale, 1e-30);
      const std::size_t idx = static_cast<std::size_t>(t) * m + r;
      worst_grouped = std::max(
          worst_grouped, std::fabs(double(y8[idx]) - double(y16[idx])) / denom);
      if (t < 4)
        worst_unal = std::max(
            worst_unal, std::fabs(double(y8[idx]) - double(yu[idx])) / denom);
    }
  }
  if (worst_grouped > 1e-5 || worst_unal > 1e-5) {
    std::fprintf(stderr,
                 "FAIL small legacy cross-check: grouped=%g unaligned=%g\n",
                 worst_grouped, worst_unal);
    ++failures;
  }
}

/// NarrowActivationRows stores each row's halves bit for bit as
/// NarrowActivations does, `stride` apart, and leaves the gaps alone. Values
/// cover F16 overflow, subnormals, signed zeros and NaN; more than 65,535
/// rows take several launches.
void NarrowRowsCase(std::size_t rows, std::size_t cols, std::size_t stride) {
  std::vector<float> x(rows * cols);
  std::uint32_t seed = 81U;
  const float edges[] = {65520.0F, -70000.0F, 1e-6F,         -3e-8F,
                         0.0F,     -0.0F,     std::nanf(""), 0.33333334F};
  for (std::size_t i = 0; i < x.size(); ++i)
    x[i] = i % 97 < 8
               ? edges[i % 97]
               : std::ldexp(static_cast<float>(Next(&seed) % 20001) - 10000.0F,
                            static_cast<int>(Next(&seed) % 40) - 34);
  Device dx(x.size() * sizeof(float));
  dx.Upload(x);
  Device plain(x.size() * sizeof(__half));
  Device padded(rows * stride * sizeof(__half));
  CheckHip(hipMemset(padded.get(), 0xa5, padded.bytes()), "hipMemset");
  q::NarrowActivations(dx.as<float>(), plain.get(), false, x.size(), nullptr);
  q::NarrowActivationRows(dx.as<float>(), padded.as<__half>(), rows, cols,
                          stride, nullptr);
  CheckHip(hipDeviceSynchronize(), "narrow rows");
  const auto a = plain.Download();
  const auto b = padded.Download();
  const std::size_t row_bytes = cols * sizeof(__half);
  for (std::size_t r = 0; r < rows; ++r) {
    const auto* got = b.data() + r * stride * sizeof(__half);
    const bool gap_kept =
        std::all_of(got + row_bytes, got + stride * sizeof(__half),
                    [](std::uint8_t v) { return v == 0xa5; });
    if (std::memcmp(got, a.data() + r * row_bytes, row_bytes) != 0 ||
        !gap_kept) {
      std::fprintf(stderr,
                   "FAIL padded narrow rows %zu x %zu (stride %zu) row %zu\n",
                   rows, cols, stride, r);
      ++failures;
      return;
    }
  }
}

}  // namespace

/// SmallGemmWholeRows over a prompt's rows (several weight rows per wave)
/// against the same rows in calls of eight, the decode group route.
void WholeRowsCase(std::uint32_t m, std::uint32_t k, bool bf16) {
  constexpr std::uint32_t n = 64 + 8 + 3;
  const Weights w = MakeWeights(m, k, 57U + m);
  std::vector<std::uint16_t> bits(w.f16.size());
  for (std::size_t i = 0; i < bits.size(); ++i) {
    std::uint16_t h;
    std::memcpy(&h, &w.f16[i], 2);
    // BF16: the F16 bit patterns with the exponent shifted to stay finite.
    bits[i] = bf16 ? static_cast<std::uint16_t>((h & 0x8000U) |
                                                ((h & 0x7fffU) >> 3) | 0x3000U)
                   : h;
  }
  Device dw(bits.size() * 2);
  dw.Upload(bits);
  std::mt19937 rng(77U + k);
  std::uniform_real_distribution<float> dist(-1.5F, 1.5F);
  std::vector<float> x(std::size_t{n} * k);
  for (float& v : x)
    v = dist(rng);
  Device dx(x.size() * sizeof(float));
  dx.Upload(x);
  Device got(std::size_t{n} * m * sizeof(float));
  Device ref(std::size_t{n} * m * sizeof(float));
  const q::WeightType type = bf16 ? q::WeightType::kBF16 : q::WeightType::kF16;
  if (!q::SmallGemmWholeRows(dw.get(), type, dx.as<float>(), got.as<float>(), n,
                             m, k, nullptr))
    throw std::runtime_error("SmallGemmWholeRows rejected the prompt case");
  for (std::uint32_t r = 0; r < n; r += 8) {
    if (!q::SmallGemmWholeRows(dw.get(), type,
                               dx.as<float>() + std::size_t{r} * k,
                               ref.as<float>() + std::size_t{r} * m,
                               std::min(8U, n - r), m, k, nullptr))
      throw std::runtime_error("SmallGemmWholeRows rejected a decode group");
  }
  CheckHip(hipDeviceSynchronize(), "whole rows");
  if (got.Download() != ref.Download()) {
    std::fprintf(stderr, "FAIL whole rows %s %ux%u: prompt and decode differ\n",
                 bf16 ? "bf16" : "f16", m, k);
    ++failures;
  }
}

int main() try {
  // DenseF16Gemm's tile plans at Qwen4-35B-A3B's shapes.
  DenseCase(2048, 4096, 1024, 0);          // SSM output, all row tiles
  DenseCase(2048, 4096, 1024, 4096 + 32);  // strided SSM output
  DenseCase(2560, 6144, 1024, 6144 + 32);  // strided Flash-Next output
  DenseCase(8192, 256, 1024, 0);           // short K (HC up shape)
  DenseCase(2048, 512, 1024, 0);           // shared-expert down
  DenseCase(512, 2048, 200, 0);            // narrow rows
  DenseCase(2048, 512, 64, 0);             // below the wide token tile
  DenseCase(2048, 512, 9, 0);              // partial narrow token tile
  DenseCase(2048, 4096, 500, 0);           // wide tile, 96-1023 tokens
  DenseCase(12288, 2048, 1024 + 64, 0);    // unfused SSM input projection
  DenseCase(9216, 2048, 300, 0);           // unfused attention projection
  // Register-weight tiles whose last token tile has 20 and 52 rows.
  DenseCase(2048, 512, 128 + 20, 0);
  DenseCase(2560, 2560, 128 + 52, 0);
  SsmCase(1024 + 64);
  AttentionCase(1024 + 64);
  SmallCase(2048, 4096);     // cooperative F16 (2 chunks)
  SmallCase(512, 2048);      // shared-expert width (1 chunk)
  SmallCase(2560, 6144);     // Flash-Next output shape (3 chunks)
  SmallCase(2048, 512);      // legacy fallback (k % 2048 != 0)
  SmallCase(1024, 2560);     // Flash-Next legacy fallback (k % 2048 != 0)
  PairCase(512, 512, 2048);  // cooperative shared-expert gate and up (n=1)
  PairCase(512, 768, 2048);  // unequal row counts (n=1)
  PairCase(2048, 2048, 2048);
  PairCase(1024, 1024, 2560);  // legacy pair fallback (k % 2048 != 0)
  SmallEdgeCase();
  SmallLegacyCrossCheck();
  WholeRowsCase(2048, 8192, true);  // MTP hidden projection
  WholeRowsCase(512, 2048, false);
  WholeRowsCase(1024, 512, true);
  NarrowRowsCase(1031, 4096, 4096 + 32);  // padded attention output rows
  NarrowRowsCase(65535 + 3, 4, 12);       // two launches
  C12Case(2048, 4096, false);             // SSM and attention output (2 chunks)
  C12Case(512, 2048, false);         // shared-expert gate and up, pair launch
  C12Case(2048, 512, false);         // shared-expert down, SwiGLU in the load
  C12Case(1024, 2048, true);         // PLE value rows (BF16 products)
  C12Case(8192, 256, true);          // HC mixer up rows (BF16 products)
  C12Case(256, 8192, true);          // HC mixer down rows
  C12Case(2048, 4096, false, true);  // every block base, both edges
  C12Case(1024, 2048, true, true);
  q::C11Host c11;
  C11Case(12288, 2048, &c11);  // SSM input (1 chunk)
  C11Case(2048, 4096, &c11);   // SSM and attention output (2 chunks)
  C11Case(2048, 2048, &c11);
  C11Case(300, 2048, &c11);  // some waves without a second unit
  C11Case(6, 2048, &c11);    // fewer units than waves of a block
  C11Refusals(&c11);
  // The prefill routes over the same copies.
  C12DenseCase(2048, 4096, 1024, 4096 + 32);  // strided SSM output
  C12DenseCase(2048, 4096, 500, 0);           // wide tile, 96-1023 tokens
  C12DenseCase(2048, 4096, 64, 0);            // below the wide token tile
  C12DenseCase(2048, 512, 1024, 0);           // shared-expert down (512 K)
  C12DenseCase(512, 2048, 200, 0);            // narrow rows
  C12DenseCase(2048, 512, 128 + 20, 0);       // short last token tile
  C12DenseCase(512, 2048, 128 + 52, 0, true);
  C12DenseCase(2048, 4096, 500, 0, true);  // every block base
  C12FusedCase(1024 + 64);
  for (const std::uint32_t tokens : {1U, 9U, 96U, 128U + 5U, 1024U + 64U})
    HcMixerCase(tokens);
  if (failures != 0) {
    std::fprintf(stderr, "%d F16 projection route(s) differ\n", failures);
    return 1;
  }
  std::printf("F16 projection routes match Q8_0 codes\n");
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 1;
}
