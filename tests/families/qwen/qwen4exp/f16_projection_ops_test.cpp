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
// SwiGLU of the Q8_0 routed experts.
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
#include <vector>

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
/// activations against an FP64 reference and verifies bitwise batch-width
/// invariance across n = 1..8.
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

/// The shared-expert gate/up pair in one launch against its two SmallGemm
/// launches, bit for bit (n = 1..max_n).
void PairCase(std::uint32_t m, std::uint32_t k, std::uint32_t max_n) {
  const Weights wa = MakeWeights(m, k, 31U + m);
  const Weights wb = MakeWeights(m, k, 32U + m);
  Device a(wa.f16.size() * sizeof(__half));
  Device b(wb.f16.size() * sizeof(__half));
  a.Upload(wa.f16);
  b.Upload(wb.f16);
  std::mt19937 rng(33U + m + k);
  std::uniform_real_distribution<float> dist(-1.5F, 1.5F);
  std::vector<float> x(std::size_t{max_n} * k);
  for (float& v : x)
    v = dist(rng);
  Device dx(x.size() * sizeof(float));
  dx.Upload(x);
  for (std::uint32_t n = 1; n <= max_n; ++n) {
    Device pa(std::size_t{n} * m * sizeof(float));
    Device pb(std::size_t{n} * m * sizeof(float));
    Device sa(std::size_t{n} * m * sizeof(float));
    Device sb(std::size_t{n} * m * sizeof(float));
    if (!q::SmallGemmPair(a.get(), b.get(), q::WeightType::kF16, dx.as<float>(),
                          pa.as<float>(), pb.as<float>(), n, m, m, k, nullptr))
      throw std::runtime_error("SmallGemmPair rejected a supported shape");
    q::SmallGemm(a.get(), q::WeightType::kF16, dx.as<float>(), sa.as<float>(),
                 n, m, k, nullptr);
    q::SmallGemm(b.get(), q::WeightType::kF16, dx.as<float>(), sb.as<float>(),
                 n, m, k, nullptr);
    CheckHip(hipDeviceSynchronize(), "pair gemm");
    const std::string what = "pair gemm " + std::to_string(m) + "x" +
                             std::to_string(k) + " n=" + std::to_string(n);
    if (pa.Download() != sa.Download() || pb.Download() != sb.Download()) {
      std::fprintf(stderr, "FAIL %s: pair and separate launches differ\n",
                   what.c_str());
      ++failures;
    }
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
  // Verify batch-width 1 matches token 0 of batch-width 4 bitwise.
  Device d1(m * sizeof(float));
  q::SmallGemm(dw.get(), q::WeightType::kF16, dx.as<float>(), d1.as<float>(), 1,
               m, k, nullptr);
  CheckHip(hipDeviceSynchronize(), "small edge n=1");
  const auto b1 = d1.Download();
  if (std::memcmp(b1.data(), bytes.data() + kGuard * sizeof(float),
                  b1.size()) != 0) {
    std::fprintf(stderr, "FAIL small edge: n=1 and n=4 token 0 differ\n");
    ++failures;
  }
}

/// SwigluHalfInPlace: up = silu(gate) * up in F32, rounded once to F16,
/// including an odd tail.
void SwigluCase(std::size_t count) {
  const std::vector<__half> gate = Activations(count, 41U);
  std::vector<__half> up = Activations(count, 42U);
  Device dg(count * sizeof(__half));
  Device du(count * sizeof(__half));
  dg.Upload(gate);
  du.Upload(up);
  q::SwigluHalfInPlace(dg.as<__half>(), du.as<__half>(), count, nullptr);
  CheckHip(hipDeviceSynchronize(), "swiglu");
  const auto out = du.Download();
  int bad = 0;
  for (std::size_t i = 0; i < count; ++i) {
    const double gd = __half2float(gate[i]);
    const double ref = gd / (1.0 + std::exp(-gd)) * __half2float(up[i]);
    __half got;
    std::memcpy(&got, out.data() + i * sizeof(__half), sizeof(__half));
    // One F16 rounding of the F32 result, plus F32 silu error.
    if (std::fabs(double(__half2float(got)) - ref) >
        std::fabs(ref) * 1.5e-3 + 1e-7)
      ++bad;
  }
  if (bad != 0) {
    std::fprintf(stderr, "FAIL swiglu %zu: %d values off\n", count, bad);
    ++failures;
  }
}

}  // namespace

int main() try {
  // DenseF16Gemm's tile plans at Qwen4-35B-A3B's shapes.
  DenseCase(2048, 4096, 1024, 0);          // SSM output, all row tiles
  DenseCase(2048, 4096, 1024, 4096 + 32);  // strided SSM output
  DenseCase(8192, 256, 1024, 0);           // short K (HC up shape)
  DenseCase(2048, 512, 1024, 0);           // shared-expert down
  DenseCase(512, 2048, 200, 0);            // narrow rows
  DenseCase(2048, 512, 64, 0);             // below the wide token tile
  DenseCase(2048, 512, 9, 0);              // partial narrow token tile
  DenseCase(2048, 4096, 500, 0);           // wide tile, 96-1023 tokens
  DenseCase(12288, 2048, 1024 + 64, 0);    // unfused SSM input projection
  DenseCase(9216, 2048, 300, 0);           // unfused attention projection
  SsmCase(1024 + 64);
  AttentionCase(1024 + 64);
  SmallCase(2048, 4096);   // cooperative F16 (2 chunks)
  SmallCase(512, 2048);    // shared-expert width (1 chunk)
  SmallCase(2560, 6144);   // Flash-Next output shape (3 chunks)
  SmallCase(2048, 512);    // legacy fallback (k % 2048 != 0)
  SmallCase(1024, 2560);   // Flash-Next legacy fallback (k % 2048 != 0)
  PairCase(512, 2048, 8);  // cooperative shared-expert gate and up (n=1..8)
  PairCase(2048, 2048, 8);
  PairCase(1024, 2560, 1);  // legacy pair fallback (k % 2048 != 0)
  SmallEdgeCase();
  SwigluCase(512 * 2048 + 1);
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
