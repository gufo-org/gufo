// The dense F16 WMMA routes over F16 projection rows (a BF16 projection
// uploaded as F16, DenseWeights::kF16) against the same routes over Q8_0
// codes (DenseWeights::kQ8_0). The F16 rows are the codes' decoded values
// (code * scale, rounded once to F16, as the kernels decode them), so both
// must produce the same bytes: same LDS fragments, same WMMA chains, same
// epilogues. Covers the plain, strided SSM output, HC up, shared-expert and
// narrow-batch DenseF16Gemm tiles, the fused SSM projection with its
// convolution, the fused attention projection and the HC mixer, at
// Qwen4-35B-A3B's shapes.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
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

void HcMixCase(std::uint32_t tokens) {
  constexpr std::uint32_t hidden = 2048;
  constexpr std::uint32_t rank = 256;
  constexpr std::uint32_t rows = 4 * hidden;
  const Weights w = MakeWeights(rows, rank, 41U);
  Device q8(w.q8.size());
  Device f16(w.f16.size() * sizeof(__half));
  q8.Upload(w.q8);
  f16.Upload(w.f16);
  Device low(std::size_t{tokens} * rank * sizeof(__half));
  low.Upload(Activations(std::size_t{tokens} * rank, 42U));
  Device xn(std::size_t{tokens} * rows * sizeof(__half));
  xn.Upload(Activations(std::size_t{tokens} * rows, 43U));
  const std::size_t mixed_bytes = std::size_t{tokens} * hidden * sizeof(float);
  Device mixed_q8(mixed_bytes), mixed_f16(mixed_bytes);
  if (!q::HcMixF16Gemm(q::DenseWeights::kQ8_0, q8.get(), low.as<__half>(),
                       xn.as<__half>(), nullptr, mixed_q8.as<float>(), nullptr,
                       nullptr, nullptr, tokens, hidden, rank, nullptr) ||
      !q::HcMixF16Gemm(q::DenseWeights::kF16, f16.get(), low.as<__half>(),
                       xn.as<__half>(), nullptr, mixed_f16.as<float>(), nullptr,
                       nullptr, nullptr, tokens, hidden, rank, nullptr))
    throw std::runtime_error("HcMixF16Gemm rejected a supported shape");
  CheckHip(hipDeviceSynchronize(), "hc mix");
  Same(mixed_q8, mixed_f16, "HC mixed rows");
}

}  // namespace

int main() try {
  // The F32 / Q8 epilogues and every tile plan of DenseF16Gemm.
  DenseCase(2048, 4096, 1024, 0);          // SSM output, all row tiles
  DenseCase(2048, 4096, 1024, 4096 + 32);  // strided SSM output
  DenseCase(8192, 256, 1024, 0);           // HC up
  DenseCase(2048, 512, 1024, 0);           // shared-expert down
  DenseCase(512, 2048, 200, 0);            // narrow rows
  DenseCase(2048, 512, 64, 0);             // below the wide token tile
  SsmCase(1024 + 64);
  AttentionCase(1024 + 64);
  HcMixCase(1024);
  HcMixCase(96);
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
