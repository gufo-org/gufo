// Times the dense F16 prefill projections on synthetic weights
// (diagnostic): the Q8_0 2560 x 6144 output projection, the 2560 x 640
// shared-expert down projection, the fused SSM projection (16384 x 2560 with
// its convolution, and Qwen4-35B-A3B's 12288 x 2048 as `ssm4`), the stacked
// attention projection (13312 x 2560 with norms and RoPE), and the F16
// router (513 x 2560) and recurrent gates (96 x 2560).
// The `w8a8` mode instead sweeps the int8-activation route over Q8_0 weights
// at the Qwen4-35B-A3B projection shapes, one batch width per line. The
// `f16` mode times Qwen4-35B-A3B's fused SSM, plain and attention projections
// over Q8_0 codes, F16 rows and their 12.25-bit copies (equal hashes for the
// last two), and the BF16 PLE projections.
//
// The `head` mode times the Q6_K output head, dp4a against WMMA.
//
// dense_gemm_bench [tokens] [reps] [w8a8|dense|f16|head]
//
// Each line prints the median launch time, TFLOPS and an FNV-1a hash of the
// output, so launch-order changes can be checked for identical results.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/blaslt.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/dflash2_kernels.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_mmq/qwen4exp_mmq.h"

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

template<typename T>
T* Upload(const std::vector<T>& host) {
  void* p = nullptr;
  CheckHip(hipMalloc(&p, host.size() * sizeof(T)), "hipMalloc");
  CheckHip(
      hipMemcpy(p, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice),
      "hipMemcpy");
  return static_cast<T*>(p);
}

void* Zeros(std::size_t bytes) {
  void* p = nullptr;
  CheckHip(hipMalloc(&p, bytes), "hipMalloc");
  CheckHip(hipMemset(p, 0, bytes), "hipMemset");
  return p;
}

// Q8_0 rows: per 32 codes a F16 scale near 1/256 and random codes.
std::vector<std::uint8_t> Q8Weights(std::size_t rows, std::size_t k,
                                    std::uint32_t seed) {
  const std::size_t blocks = rows * (k / 32);
  std::vector<std::uint8_t> w(blocks * 34);
  for (std::size_t b = 0; b < blocks; ++b) {
    const __half d = __float2half(
        (1.0F + static_cast<float>(Next(&seed) % 64) / 64.0F) / 256.0F);
    std::memcpy(&w[b * 34], &d, 2);
    for (int i = 0; i < 32; ++i)
      w[b * 34 + 2 + i] = static_cast<std::uint8_t>(Next(&seed));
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

/// BF16-valued weights as the F16 rows HalfProjection uploads (`c12` false)
/// or as their 12.25-bit copy with its escape rows after it.
void* HalfOrC12Weights(std::size_t rows, std::size_t k, std::uint32_t seed,
                       bool c12) {
  std::vector<std::uint16_t> bf(rows * k);
  std::vector<std::uint16_t> half(rows * k);
  for (std::size_t i = 0; i < bf.size(); ++i) {
    // Roughly normal magnitudes over ~12 binades, some exact zeros.
    const std::uint32_t r = Next(&seed);
    const float v =
        (r % 65521 == 0)
            ? 0.0F
            : std::ldexp(1.0F + static_cast<float>(r & 0x7f) / 128.0F,
                         -static_cast<int>((r >> 8) % 12) - 4) *
                  ((r >> 20) & 1 ? -1.0F : 1.0F);
    bf[i] = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(v) >> 16);
    half[i] = std::bit_cast<std::uint16_t>(static_cast<_Float16>(
        std::bit_cast<float>(static_cast<std::uint32_t>(bf[i]) << 16)));
  }
  if (!c12)
    return Upload(half);
  const std::size_t blocks = rows * k / 32;
  std::vector<std::uint8_t> out(blocks * q::kC12BlockBytes);
  std::vector<std::uint16_t> side;
  if (!q::EncodeC12(bf.data(), half.data(), rows, k, out.data(), &side,
                    blocks / 100 + 16))
    throw std::runtime_error("EncodeC12");
  out.resize(out.size() + side.size() * 2);
  std::memcpy(out.data() + blocks * q::kC12BlockBytes, side.data(),
              side.size() * 2);
  return Upload(out);
}

std::vector<float> FloatActivations(std::size_t count, std::uint32_t seed) {
  std::vector<float> x(count);
  for (auto& v : x)
    v = static_cast<float>(static_cast<int>(Next(&seed) % 2001) - 1000) /
        1000.0F;
  return x;
}

std::uint64_t Hash(const void* device, std::size_t bytes);

/// Hash of columns `first`.. of [rows][m] floats: the fused SSM projection's Z
/// rows (its raw QKV rows are kept only where a tile edge needs them).
std::uint64_t HashColumns(const float* device, std::size_t rows, std::size_t m,
                          std::size_t first) {
  auto* packed = static_cast<float*>(Zeros(rows * (m - first) * 4));
  CheckHip(hipMemcpy2D(packed, (m - first) * 4, device + first, m * 4,
                       (m - first) * 4, rows, hipMemcpyDeviceToDevice),
           "hipMemcpy2D");
  const auto hash = Hash(packed, rows * (m - first) * 4);
  CheckHip(hipFree(packed), "hipFree");
  return hash;
}

std::uint64_t Hash(const void* device, std::size_t bytes) {
  std::vector<std::uint8_t> host(bytes);
  CheckHip(hipMemcpy(host.data(), device, bytes, hipMemcpyDeviceToHost),
           "hipMemcpy");
  std::uint64_t h = 1469598103934665603ULL;
  for (std::uint8_t c : host)
    h = (h ^ c) * 1099511628211ULL;
  return h;
}

double MedianMs(const std::function<void()>& launch, int reps) {
  hipEvent_t start;
  hipEvent_t stop;
  CheckHip(hipEventCreate(&start), "hipEventCreate");
  CheckHip(hipEventCreate(&stop), "hipEventCreate");
  for (int i = 0; i < 2; ++i)
    launch();
  std::vector<float> ms(reps);
  for (int i = 0; i < reps; ++i) {
    CheckHip(hipEventRecord(start, nullptr), "hipEventRecord");
    launch();
    CheckHip(hipEventRecord(stop, nullptr), "hipEventRecord");
    CheckHip(hipEventSynchronize(stop), "hipEventSynchronize");
    CheckHip(hipEventElapsedTime(&ms[i], start, stop), "hipEventElapsedTime");
  }
  std::sort(ms.begin(), ms.end());
  return ms[reps / 2];
}

/// Median of one launch per repetition, each preceded by a copy larger than
/// the last-level cache so the operands are re-read from memory. The model's
/// own passes share the cache with a 56 GB weight stream, so a kernel's
/// in-model time is closer to this than to the warm median above.
double ColdMedianMs(const std::function<void()>& launch,
                    const std::function<void()>& evict, int reps) {
  hipEvent_t start;
  hipEvent_t stop;
  CheckHip(hipEventCreate(&start), "hipEventCreate");
  CheckHip(hipEventCreate(&stop), "hipEventCreate");
  std::vector<float> ms(reps);
  for (int i = 0; i < reps; ++i) {
    evict();
    CheckHip(hipEventRecord(start, nullptr), "hipEventRecord");
    launch();
    CheckHip(hipEventRecord(stop, nullptr), "hipEventRecord");
    CheckHip(hipEventSynchronize(stop), "hipEventSynchronize");
    CheckHip(hipEventElapsedTime(&ms[i], start, stop), "hipEventElapsedTime");
  }
  std::sort(ms.begin(), ms.end());
  return ms[reps / 2];
}

/// Sweeps the W8A8 route (int8 activations over Q8_0 weights) across prompt
/// widths for the Qwen4-35B-A3B projection shapes that take it. One kernel
/// instance serves every width in a row, so a superlinear row is the
/// kernel's own scaling, not a different route.
void RunW8A8Sweep(const std::vector<std::uint32_t>& batches, int reps) {
  struct Shape {
    const char* name;
    std::size_t m;
    std::size_t k;
  };
  const Shape shapes[] = {
      {"shexp", 512, 2048},    // shared-expert gate and up
      {"mixdown", 256, 8192},  // HC mixer down, 4 x hidden
      {"ssmout", 2048, 4096},  // SSM output
      {"attn", 9216, 2048},    // stacked 16-head attention QKV+gate
  };
  // 256 MB, eight times the 32 MiB MALL: a copy evicts every operand.
  auto* evict_src = Zeros(std::size_t{128} << 20);
  auto* evict_dst = Zeros(std::size_t{128} << 20);
  const auto evict = [&] {
    CheckHip(hipMemcpy(evict_dst, evict_src, std::size_t{128} << 20,
                       hipMemcpyDeviceToDevice),
             "evict");
  };
  for (const Shape& s : shapes) {
    auto* w = Upload(Q8Weights(s.m, s.k, 61U));
    for (const std::uint32_t batch : batches) {
      auto* x = Upload(FloatActivations(std::size_t{batch} * s.k, 62U));
      auto* xt = Zeros(q::Q8TiledBytes(batch, s.k));
      auto* y =
          static_cast<float*>(Zeros(std::size_t{batch} * s.m * sizeof(float)));
      q::QuantizeQ8Tiled(x, xt, batch, s.k, nullptr);
      CheckHip(hipDeviceSynchronize(), "setup");
      const auto gemm = [&] {
        if (!q::W8A8Gemm(w, xt, y, batch, s.m, s.k, nullptr))
          throw std::runtime_error("W8A8Gemm");
      };
      const double hot = MedianMs(gemm, reps);
      const double cold = ColdMedianMs(gemm, evict, reps);
      const std::size_t out_bytes = std::size_t{batch} * s.m * sizeof(float);
      std::printf(
          "%-8s batch %5u  m %5zu  k %5zu  hot %8.3f ms  cold %8.3f ms  "
          "%6.2f / %6.2f TFLOPS  hash %016llx\n",
          s.name, batch, s.m, s.k, hot, cold,
          2.0 * batch * s.m * s.k / hot / 1e9,
          2.0 * batch * s.m * s.k / cold / 1e9,
          static_cast<unsigned long long>(Hash(y, out_bytes)));
      CheckHip(hipFree(x), "hipFree");
      CheckHip(hipFree(xt), "hipFree");
      CheckHip(hipFree(y), "hipFree");
    }
    CheckHip(hipFree(w), "hipFree");
  }
  CheckHip(hipFree(evict_src), "hipFree");
  CheckHip(hipFree(evict_dst), "hipFree");
}

/// Sweeps the dense F16 route at the Qwen4-35B-A3B projection shapes, one
/// line per shape and width. The engine picks its tile plan from (m, k), so
/// a line here is one launch configuration on its own.
void RunDenseSweep(const std::vector<std::uint32_t>& batches, int reps) {
  struct Shape {
    const char* name;
    std::size_t m;
    std::size_t k;
  };
  const Shape shapes[] = {
      {"ssm_qkv", 8192, 2048}, {"ssm_z", 4096, 2048},   {"attn_in", 9216, 2048},
      {"outproj", 2048, 4096}, {"shexp_dn", 2048, 512}, {"hcmix", 8192, 256},
      {"shexp_gu", 512, 2048},
  };
  auto* evict_src = Zeros(std::size_t{128} << 20);
  auto* evict_dst = Zeros(std::size_t{128} << 20);
  const auto evict = [&] {
    CheckHip(hipMemcpy(evict_dst, evict_src, std::size_t{128} << 20,
                       hipMemcpyDeviceToDevice),
             "evict");
  };
  for (const Shape& s : shapes) {
    auto* w = Upload(Q8Weights(s.m, s.k, 71U));
    for (const std::uint32_t batch : batches) {
      auto* x = Upload(Activations(std::size_t{batch} * s.k, 72U));
      auto* y =
          static_cast<float*>(Zeros(std::size_t{batch} * s.m * sizeof(float)));
      const auto gemm = [&] {
        if (!q::DenseF16Gemm(w, x, y, batch, s.m, s.k, nullptr))
          throw std::runtime_error("DenseF16Gemm");
      };
      const double hot = MedianMs(gemm, reps);
      const double cold = ColdMedianMs(gemm, evict, reps);
      const std::size_t out_bytes = std::size_t{batch} * s.m * sizeof(float);
      std::printf(
          "%-8s batch %5u  m %5zu  k %5zu  hot %8.3f ms  cold %8.3f ms  "
          "%6.2f / %6.2f TFLOPS  hash %016llx\n",
          s.name, batch, s.m, s.k, hot, cold,
          2.0 * batch * s.m * s.k / hot / 1e9,
          2.0 * batch * s.m * s.k / cold / 1e9,
          static_cast<unsigned long long>(Hash(y, out_bytes)));
      CheckHip(hipFree(x), "hipFree");
      CheckHip(hipFree(y), "hipFree");
    }
    CheckHip(hipFree(w), "hipFree");
  }
  CheckHip(hipFree(evict_src), "hipFree");
  CheckHip(hipFree(evict_dst), "hipFree");
}

/// The `small` mode: SmallGemm's decode-batch projections (router and GDN
/// alpha/beta in F16, PLE key/value and indexer in BF16) at C8 verify widths.
/// For each group width (token rows per column of the grouped launch) it
/// checks every row against the same row projected alone (one-row SmallGemm)
/// and against eight per-session calls, then times the call cold.
void RunSmallSweep(int reps) {
  struct Shape {
    const char* name;
    q::WeightType type;
    std::uint32_t m, k;
  };
  const Shape shapes[] = {{"router", q::WeightType::kF16, 257, 2048},
                          {"alphabeta", q::WeightType::kF16, 64, 2048},
                          {"plekey", q::WeightType::kBF16, 8192, 2048},
                          {"plevalue", q::WeightType::kBF16, 2048, 2048},
                          {"idxq", q::WeightType::kBF16, 512, 2048},
                          {"idxk", q::WeightType::kBF16, 128, 2048}};
  constexpr std::size_t kEvict = 256u << 20;
  void* evict_src = Zeros(kEvict);
  void* evict_dst = Zeros(kEvict);
  const auto evict = [&] {
    CheckHip(hipMemcpyAsync(evict_dst, evict_src, kEvict,
                            hipMemcpyDeviceToDevice, nullptr),
             "evict");
  };
  constexpr std::uint32_t kMaxRows = 32;
  for (const auto& shape : shapes) {
    const std::size_t elems = std::size_t{shape.m} * shape.k;
    std::vector<std::uint16_t> host(elems);
    std::uint32_t seed = 7U + shape.m;
    for (auto& v : host) {
      const float f =
          static_cast<float>(static_cast<int>(Next(&seed) % 2001) - 1000) /
          16000.0F;
      if (shape.type == q::WeightType::kF16) {
        const __half h = __float2half(f);
        std::memcpy(&v, &h, 2);
      } else {
        std::uint32_t bits;
        std::memcpy(&bits, &f, 4);
        v = static_cast<std::uint16_t>(bits >> 16);
      }
    }
    auto* w = Upload(host);
    auto* x = Upload(FloatActivations(std::size_t{kMaxRows} * shape.k, 3U));
    const std::size_t out_bytes = std::size_t{kMaxRows} * shape.m * 4;
    auto* ref = static_cast<float*>(Zeros(out_bytes));
    auto* sess = static_cast<float*>(Zeros(out_bytes));
    auto* y = static_cast<float*>(Zeros(out_bytes));
    for (std::uint32_t r = 0; r < kMaxRows; ++r)
      q::SmallGemm(w, shape.type, x + std::size_t{r} * shape.k,
                   ref + std::size_t{r} * shape.m, 1, shape.m, shape.k,
                   nullptr);
    CheckHip(hipDeviceSynchronize(), "ref");
    for (const std::uint32_t rows : {9U, 12U, 16U, 20U, 24U, 32U}) {
      const std::size_t bytes = std::size_t{rows} * shape.m * 4;
      const auto expected = Hash(ref, bytes);
      // Eight sessions of near-equal rows, each its own call (as Ple did).
      const auto per_session = [&] {
        for (std::uint32_t s = 0, first = 0; s < 8; ++s) {
          const std::uint32_t n = rows / 8 + (s < rows % 8 ? 1 : 0);
          if (n != 0)
            q::SmallGemm(w, shape.type, x + std::size_t{first} * shape.k,
                         sess + std::size_t{first} * shape.m, n, shape.m,
                         shape.k, nullptr);
          first += n;
        }
      };
      per_session();
      CheckHip(hipDeviceSynchronize(), "sessions");
      const bool sess_ok = Hash(sess, bytes) == expected;
      const double sess_ms = ColdMedianMs(per_session, evict, reps);
      std::printf("%-9s rows %2u  sessions    %8.4f ms  %s\n", shape.name, rows,
                  sess_ms, sess_ok ? "same" : "DIFFERS");
      for (const bool whole : {false, true}) {
        for (const unsigned group : {8U, 4U, 2U, 1U}) {
          const auto launch = [&] {
            q::SmallGemmGrouped(w, shape.type, x, y, rows, shape.m, shape.k,
                                group, whole, nullptr);
          };
          CheckHip(hipMemset(y, 0, out_bytes), "clear");
          launch();
          CheckHip(hipDeviceSynchronize(), "grouped");
          const bool ok = Hash(y, bytes) == expected;
          const double ms = ColdMedianMs(launch, evict, reps);
          std::printf("%-9s rows %2u  %s group %u  %8.4f ms  %s\n", shape.name,
                      rows, whole ? "whole" : "plain", group, ms,
                      ok ? "same" : "DIFFERS");
        }
      }
    }
    for (void* p :
         {static_cast<void*>(w), static_cast<void*>(x), static_cast<void*>(ref),
          static_cast<void*>(sess), static_cast<void*>(y)})
      CheckHip(hipFree(p), "hipFree");
  }
  CheckHip(hipFree(evict_src), "hipFree");
  CheckHip(hipFree(evict_dst), "hipFree");
}

/// SmallGemmC12 at decode widths for Q8_K_XL projection shapes (12.25-bit
/// copies of BF16 rows): median time, bandwidth and an output hash. No
/// eviction copy: the 12288-row copy (38 MB) already exceeds the last-level
/// cache, and the copy's write-back would be timed with the launch.
void RunC12Sweep(int reps) {
  for (const std::uint32_t m : {12288U, 9216U, 2048U}) {
    constexpr std::uint32_t k = 2048;
    void* w = HalfOrC12Weights(m, k, 11U + m, true);
    const q::C12Weights a{w,
                          static_cast<std::uint8_t*>(w) +
                              std::size_t{m} * k / 32 * q::kC12BlockBytes,
                          false};
    auto* x = Upload(FloatActivations(std::size_t{8} * k, 5U));
    auto* y = static_cast<float*>(Zeros(std::size_t{8} * m * 4));
    for (const std::uint32_t rows : {1U, 2U, 4U, 8U}) {
      const auto launch = [&] {
        if (!q::SmallGemmC12(a, x, y, rows, m, k, nullptr))
          throw std::runtime_error("SmallGemmC12");
      };
      launch();
      CheckHip(hipDeviceSynchronize(), "c12");
      const double ms = ColdMedianMs(launch, [] {}, reps);
      std::printf(
          "c12 m %5u rows %u  %8.2f us  %6.1f GB/s  hash %016llx\n", m, rows,
          ms * 1000.0, double(m) * k / 32 * q::kC12BlockBytes / (ms * 1e6),
          static_cast<unsigned long long>(Hash(y, std::size_t{rows} * m * 4)));
    }
    for (void* p : {w, static_cast<void*>(x), static_cast<void*>(y)})
      CheckHip(hipFree(p), "hipFree");
  }
}

}  // namespace

// The Q6_K output head (248320 x 2048, Qwen4-35B-A3B's vocabulary): the
// dp4a head in its 8-input launches against the WMMA head (64 inputs per
// weight pass), per batch width.
void RunHeadSweep(int reps) {
  constexpr std::size_t m = 248320, k = 2048, kMax = 32;
  constexpr std::size_t kBlockBytes = 210;
  std::uint32_t seed = 515U;
  std::vector<std::uint8_t> w(m * (k / 256) * kBlockBytes);
  for (std::size_t b = 0; b < m * (k / 256); ++b) {
    auto* blk = w.data() + b * kBlockBytes;
    for (int i = 0; i < 208; ++i)
      blk[i] = static_cast<std::uint8_t>(Next(&seed));
    const __half d = __float2half(0.001F);
    std::memcpy(blk + 208, &d, 2);
  }
  auto* dw = Upload(w);
  std::vector<float> x(kMax * k);
  for (auto& v : x)
    v = static_cast<float>(Next(&seed) % 2001) / 1000.0F - 1.0F;
  auto* dx = Upload(x);
  void* dq = Zeros(qwen4exp_mmq_q8_1_bytes(kMax, k));
  if (qwen4exp_mmq_quantize_q8_1(dx, dq, kMax, k, nullptr))
    throw std::runtime_error("quantize");
  auto* out = static_cast<float*>(Zeros(kMax * m * sizeof(float)));
  const auto* q8 = static_cast<const std::uint8_t*>(dq);
  for (const int n : {1, 2, 3, 4, 8, 12, 16, 17, 20, 24, 32}) {
    const double dp4a = MedianMs(
        [&] {
          for (int r0 = 0; r0 < n; r0 += 8)
            if (qwen4exp_mmq_q6_K_dense_vec_preq(
                    dw, q8 + qwen4exp_mmq_q8_1_bytes(r0, k),
                    out + static_cast<std::size_t>(r0) * m, m,
                    std::min(8, n - r0), k, nullptr))
              throw std::runtime_error("dp4a head");
        },
        reps);
    const double wmma = MedianMs(
        [&] {
          if (qwen4exp_mmq_q6_K_head_wmma_preq(dw, dq, out, m, n, k, nullptr))
            throw std::runtime_error("wmma head");
        },
        reps);
    std::printf("head  inputs %2d  dp4a %7.3f ms  wmma %7.3f ms  (%.0f GB/s)\n",
                n, dp4a, wmma, static_cast<double>(w.size()) / wmma / 1e6);
  }
  for (void* p : {static_cast<void*>(dw), static_cast<void*>(dx), dq,
                  static_cast<void*>(out)})
    (void)hipFree(p);
}

// Qwen4-35B-A3B's routed gate/up of 2..8 decode rows (256 experts, top-8,
// 2048 -> 512) per weight type; the bandwidth counts each distinct expert's
// gate and up rows once. Token t keeps token 0's expert at a slot with
// probability `share` percent, as verification rows of one request tend to.
void RunMoeVecSweep(int reps, int share) {
  constexpr int experts = 256, used = 8, rows = 512, k = 2048;
  std::uint32_t seed = 77U;
  for (const int type : {12, 13}) {
    const std::size_t block = type == 12 ? 144 : 176;
    const std::size_t bytes = std::size_t{experts} * rows * (k / 256) * block;
    std::vector<std::uint8_t> w(bytes);
    for (std::size_t i = 0; i < bytes; ++i)
      w[i] = static_cast<std::uint8_t>(Next(&seed));
    for (std::size_t b = 0; b < bytes / block; ++b) {
      const __half d = __float2half(0.001F);
      std::memcpy(w.data() + b * block, &d, 2);
      std::memcpy(w.data() + b * block + 2, &d, 2);
    }
    // Eight layers' copies, rotated per launch, so no launch finds its
    // experts in the 32 MiB MALL as one model layer would not.
    constexpr int kLayers = 8;
    std::vector<std::uint8_t*> gates, ups;
    for (int l = 0; l < kLayers; ++l) {
      gates.push_back(Upload(w));
      ups.push_back(Upload(w));
    }
    int layer = 0;
    std::vector<float> x(8 * k);
    for (auto& v : x)
      v = static_cast<float>(Next(&seed) % 2001) / 1000.0F - 1.0F;
    auto* dx = Upload(x);
    void* dq = Zeros(qwen4exp_mmq_q8_1_bytes(8, k));
    if (qwen4exp_mmq_quantize_q8_1(dx, dq, 8, k, nullptr))
      throw std::runtime_error("quantize");
    auto* out = static_cast<float*>(Zeros(8 * used * rows * sizeof(float)));
    auto* ids = static_cast<std::int32_t*>(Zeros(8 * used * 4));
    for (int n = 2; n <= 8; ++n) {
      double total = 0, unique = 0;
      constexpr int kTrials = 8;
      for (int trial = 0; trial < kTrials; ++trial) {
        std::vector<std::int32_t> h(n * used);
        for (int t = 0; t < n; ++t)
          for (int j = 0; j < used; ++j) {
            std::int32_t e;
            do {
              e = t > 0 && static_cast<int>(Next(&seed) % 100) < share
                      ? h[j]
                      : static_cast<std::int32_t>(Next(&seed) % experts);
            } while (std::find(h.begin() + t * used, h.begin() + t * used + j,
                               e) != h.begin() + t * used + j);
            h[t * used + j] = e;
          }
        std::vector<std::int32_t> sorted = h;
        std::sort(sorted.begin(), sorted.end());
        unique += static_cast<double>(
            std::unique(sorted.begin(), sorted.end()) - sorted.begin());
        CheckHip(hipMemcpy(ids, h.data(), h.size() * 4, hipMemcpyHostToDevice),
                 "ids");
        total += MedianMs(
            [&] {
              layer = (layer + 1) % kLayers;
              if (qwen4exp_mmq_moe_gated_vec_preq(
                      type, gates[layer], ups[layer], dq, ids, out, rows, k, n,
                      experts, used, nullptr))
                throw std::runtime_error("moe gated vec");
            },
            reps);
      }
      std::vector<float> host(std::size_t{8} * used * rows);
      CheckHip(hipMemcpy(host.data(), out, host.size() * sizeof(float),
                         hipMemcpyDeviceToHost),
               "download");
      std::uint64_t hash = 1469598103934665603ULL;
      for (std::size_t i = 0; i < static_cast<std::size_t>(n) * used * rows;
           ++i) {
        std::uint32_t b;
        std::memcpy(&b, &host[i], 4);
        hash = (hash ^ b) * 1099511628211ULL;
      }
      const double ms = total / kTrials, distinct = unique / kTrials;
      const double moved = distinct * 2.0 * rows * (k / 256) * block;
      std::printf(
          "moe gated type %d rows %d  distinct %5.1f  %7.1f us  "
          "(%.0f GB/s)  hash %016llx\n",
          type, n, distinct, ms * 1e3, moved / ms / 1e6,
          static_cast<unsigned long long>(hash));
    }
    for (int l = 0; l < kLayers; ++l) {
      (void)hipFree(gates[l]);
      (void)hipFree(ups[l]);
    }
    for (void* p : {static_cast<void*>(dx), dq, static_cast<void*>(out),
                    static_cast<void*>(ids)})
      (void)hipFree(p);
  }
}

// The MTP draft head's two-bit sketch route (98304 x 2048, Q4_K rescore):
// time per launch over four weight copies, the sketch bytes' bandwidth and
// an FNV-1a hash of the logits.
void RunSketchSweep(int reps) {
  constexpr int rows = 98304, k = 2048, groups = k / 32, kCopies = 4;
  std::uint32_t seed = 91U;
  std::vector<std::uint8_t> codes(std::size_t{rows} * groups * 8);
  for (auto& c : codes)
    c = static_cast<std::uint8_t>(Next(&seed));
  std::vector<std::uint8_t> scales(std::size_t{rows} * groups);
  for (auto& c : scales)
    c = static_cast<std::uint8_t>(Next(&seed) % 64);
  std::vector<float> row_scales(rows);
  for (auto& v : row_scales)
    v = 0.01F + static_cast<float>(Next(&seed) % 100) * 1e-4F;
  std::vector<std::uint8_t> w(std::size_t{rows} * (k / 256) * 144);
  for (std::size_t i = 0; i < w.size(); ++i)
    w[i] = static_cast<std::uint8_t>(Next(&seed));
  for (std::size_t b = 0; b < w.size() / 144; ++b) {
    const __half d = __float2half(0.001F);
    std::memcpy(w.data() + b * 144, &d, 2);
    std::memcpy(w.data() + b * 144 + 2, &d, 2);
  }
  std::vector<void*> dc, ds, dr, dw;
  for (int c = 0; c < kCopies; ++c) {
    dc.push_back(Upload(codes));
    ds.push_back(Upload(scales));
    dr.push_back(Upload(row_scales));
    dw.push_back(Upload(w));
  }
  std::vector<float> x(k);
  for (auto& v : x)
    v = static_cast<float>(Next(&seed) % 2001) / 1000.0F - 1.0F;
  auto* dx = Upload(x);
  void* dq = Zeros(qwen4exp_mmq_q8_1_bytes(1, k));
  if (qwen4exp_mmq_quantize_q8_1(dx, dq, 1, k, nullptr))
    throw std::runtime_error("quantize");
  auto* out = static_cast<float*>(Zeros(rows * sizeof(float)));
  auto* counters = static_cast<std::uint32_t*>(Zeros(64));
  int copy = 0;
  const double ms = MedianMs(
      [&] {
        copy = (copy + 1) % kCopies;
        if (qwen4exp_mmq_q4_K_sketch_vec_preq(
                dc[copy], ds[copy], static_cast<const float*>(dr[copy]),
                dw[copy], dq, out, counters, rows, k, 0.5F, nullptr))
          throw std::runtime_error("sketch");
      },
      reps);
  std::vector<float> host(rows);
  CheckHip(
      hipMemcpy(host.data(), out, rows * sizeof(float), hipMemcpyDeviceToHost),
      "download");
  std::uint64_t hash = 1469598103934665603ULL;
  for (const float v : host) {
    std::uint32_t b;
    std::memcpy(&b, &v, 4);
    hash = (hash ^ b) * 1099511628211ULL;
  }
  const double bytes =
      static_cast<double>(codes.size() + scales.size() + row_scales.size() * 4);
  std::printf("sketch rows %d  %7.1f us  (%.0f GB/s sketch)  hash %016llx\n",
              rows, ms * 1e3, bytes / ms / 1e6,
              static_cast<unsigned long long>(hash));
}

// Qwen4-35B-A3B's Q8_0 decode projections at 9..32 rows (the integer
// matrix tiles of multi-session verification), weights evicted per launch.
void RunQ8DecodeSweep(int reps) {
  struct Shape {
    const char* name;
    std::size_t m;
    std::size_t k;
  };
  const Shape shapes[] = {{"outproj", 2048, 4096}, {"attnout", 2048, 6144},
                          {"shexp_dn", 2048, 512}, {"shexp_gu", 512, 2048},
                          {"attn_in", 9216, 2048}, {"ssm_in", 12288, 2048}};
  // Weight copies rotate past the 32 MiB MALL: each launch reads a copy the
  // previous launches evicted, by reads only (no dirty lines to write back).
  for (const Shape& s : shapes) {
    const std::size_t bytes = s.m * s.k / 32 * 34;
    const int copies =
        static_cast<int>(std::max<std::size_t>(4, (160u << 20) / bytes + 1));
    std::vector<void*> w(copies);
    for (int c = 0; c < copies; ++c)
      w[c] = Upload(Q8Weights(s.m, s.k, 71U));
    for (const int n : {1, 8, 9, 12, 16, 20, 24, 32}) {
      auto* x = Upload(FloatActivations(std::size_t{32} * s.k, 72U));
      void* q8 = Zeros(qwen4exp_mmq_q8_1_bytes(32, static_cast<int>(s.k)));
      if (qwen4exp_mmq_quantize_q8_1(x, q8, 32, static_cast<int>(s.k), nullptr))
        throw std::runtime_error("quantize");
      auto* y =
          static_cast<float*>(Zeros(std::size_t{32} * s.m * sizeof(float)));
      int next = 0;
      const auto gemv = [&] {
        if (qwen4exp_mmq_q8_0_dense_vec_preq(w[next], nullptr, q8, y,
                                             static_cast<int>(s.m), n,
                                             static_cast<int>(s.k), nullptr))
          throw std::runtime_error("q8 decode");
        next = (next + 1) % copies;
      };
      for (int i = 0; i < copies; ++i)
        gemv();
      const double ms = ColdMedianMs(gemv, [] {}, reps * copies);
      std::printf(
          "%-8s rows %2d  m %5zu  k %5zu  rotating %7.1f us  (%.0f GB/s)  "
          "hash %016llx\n",
          s.name, n, s.m, s.k, ms * 1e3, bytes / ms / 1e6,
          static_cast<unsigned long long>(Hash(
              y,
              std::size_t{static_cast<std::size_t>(n)} * s.m * sizeof(float))));
      CheckHip(hipFree(x), "hipFree");
      CheckHip(hipFree(q8), "hipFree");
      CheckHip(hipFree(y), "hipFree");
    }
    for (void* p : w)
      CheckHip(hipFree(p), "hipFree");
  }
}

// Qwen4-35B-A3B's decode projections that low-bit files store as K-quants
// (UD-IQ2_XXS: the Q4_K SSM input stack, the Q6_K attention and output
// projections and the vocabulary head): the Q8_0 GEMV over a Q8_0
// re-encoding against the Q4_K and Q6_K dense GEMVs over the stored bytes,
// weights evicted per launch as in RunQ8DecodeSweep.
void RunKQuantDecodeSweep(int reps) {
  struct Shape {
    const char* name;
    std::size_t m;
    std::size_t k;
  };
  struct Format {
    const char* name;
    std::size_t values;  // per block
    std::size_t bytes;   // per block
    std::size_t scale;   // offset of the F16 block scale
  };
  const Shape shapes[] = {{"ssm_in", 12288, 2048},
                          {"attn_in", 9216, 2048},
                          {"outproj", 2048, 4096},
                          {"head", 248320, 2048}};
  const Format formats[] = {{"Q8_0", 32, 34, 0},
                            {"Q4_K", 256, 144, 0},
                            {"Q5_K", 256, 176, 0},
                            {"Q6_K", 256, 210, 208}};
  for (const Shape& s : shapes) {
    auto* x = Upload(FloatActivations(std::size_t{8} * s.k, 72U));
    void* q8 = Zeros(qwen4exp_mmq_q8_1_bytes(8, static_cast<int>(s.k)));
    if (qwen4exp_mmq_quantize_q8_1(x, q8, 8, static_cast<int>(s.k), nullptr))
      throw std::runtime_error("quantize");
    auto* y = static_cast<float*>(Zeros(std::size_t{16} * s.m * sizeof(float)));
    // The int8 WMMA route's inputs: F16 rows and its quantization scratch.
    std::vector<std::uint8_t> half(std::size_t{16} * s.k * 2);
    {
      const auto values = FloatActivations(std::size_t{16} * s.k, 73U);
      for (std::size_t i = 0; i < values.size(); ++i) {
        const auto h = static_cast<_Float16>(values[i]);
        std::memcpy(half.data() + 2 * i, &h, 2);
      }
    }
    const auto* xh = reinterpret_cast<const _Float16*>(Upload(half));
    void* qa = Zeros(std::size_t{16} * s.k);
    auto* qs = static_cast<float*>(Zeros(std::size_t{16} * s.k / 32 * 4));
    auto* xs = static_cast<float*>(Zeros(std::size_t{16} * s.k / 32 * 4));
    auto* xs16 = static_cast<float*>(Zeros(std::size_t{16} * s.k / 16 * 4));
    for (const Format& f : formats) {
      const std::size_t blocks = s.m * (s.k / f.values);
      const std::size_t bytes = blocks * f.bytes;
      std::uint32_t seed = 71U;
      std::vector<std::uint8_t> host(bytes + 256);
      for (std::size_t b = 0; b < blocks; ++b) {
        std::uint8_t* blk = host.data() + b * f.bytes;
        for (std::size_t i = 0; i < f.bytes; ++i)
          blk[i] = static_cast<std::uint8_t>(Next(&seed));
        const __half d = __float2half(1.0F / 4096.0F);
        std::memcpy(blk + f.scale, &d, 2);
        if (f.bytes == 144 || f.bytes == 176)
          std::memcpy(blk + 2, &d, 2);  // the K-quant minimum scale
      }
      const int copies = static_cast<int>(
          std::clamp<std::size_t>((160U << 20) / bytes + 1, 2, 16));
      std::vector<void*> w(copies);
      for (int c = 0; c < copies; ++c)
        w[c] = Upload(host);
      if (f.bytes != 176)  // Q5_K has the int8 WMMA route only
        std::printf("%-8s %-5s", s.name, f.name);
      for (int n = 1; n <= 8 && f.bytes != 176; ++n) {
        int next = 0;
        const auto gemv = [&] {
          const int m = static_cast<int>(s.m);
          const int k = static_cast<int>(s.k);
          const int rc =
              f.bytes == 34 ? qwen4exp_mmq_q8_0_dense_vec_preq(
                                  w[next], nullptr, q8, y, m, n, k, nullptr)
              : f.bytes == 144 ? qwen4exp_mmq_q4_K_dense_vec_preq(
                                     w[next], q8, y, m, n, k, nullptr)
                               : qwen4exp_mmq_q6_K_dense_vec_preq(
                                     w[next], q8, y, m, n, k, nullptr);
          if (rc != 0)
            throw std::runtime_error("K-quant decode");
          next = (next + 1) % copies;
        };
        for (int i = 0; i < copies; ++i)
          gemv();
        const double ms = ColdMedianMs(gemv, [] {}, reps * copies);
        std::printf(" %7.1f", ms * 1e3);
      }
      if (f.bytes != 176)
        std::printf("  us at 1..8 rows (%zu MB)\n", bytes >> 20);
      if (f.bytes != 34) {
        std::printf("%-8s %-4s+", s.name, f.name);
        for (const int n : {1, 2, 4, 8, 16}) {
          int next = 0;
          const int m = static_cast<int>(s.m);
          float* out = y;
          const auto gemv = [&](bool quantized) {
            const void* one = w[next];
            gufo::models::qwen4exp::d2::GemvK(
                nullptr,
                f.bytes == 144   ? 12
                : f.bytes == 176 ? 13
                                 : 14,
                1, &one, &m, static_cast<int>(s.k), xh, &out, n, qa, qs, xs,
                xs16, quantized, true);
            next = (next + 1) % copies;
          };
          gemv(false);
          const double ms =
              ColdMedianMs([&] { gemv(true); }, [] {}, reps * copies);
          std::printf(" %7.1f", ms * 1e3);
        }
        std::printf("  us at 1, 2, 4, 8, 16 rows, int8 WMMA (d2::GemvK)\n");
      }
      for (void* p : w)
        CheckHip(hipFree(p), "hipFree");
    }
    CheckHip(hipFree(x), "hipFree");
    CheckHip(hipFree(q8), "hipFree");
    CheckHip(hipFree(y), "hipFree");
  }
}

/// The cache-invariant Q8_0 projections over many rows (MTP prompt
/// catch-up) and multi-session verify widths: warm medians and output hashes.
void RunQ8WideSweep(int reps) {
  struct Shape {
    const char* name;
    std::size_t m;
    std::size_t k;
    int n;
  };
  const Shape shapes[] = {
      {"fc_emb", 2048, 2048, 7168}, {"fc_hid", 2048, 2048, 28768},
      {"hc_up", 8192, 256, 7168},   {"kv", 1024, 2048, 7168},
      {"ssm_in", 12288, 2048, 40},  {"ssm_in", 12288, 2048, 48},
      {"outproj", 2048, 4096, 64}};
  for (const Shape& s : shapes) {
    auto* w = Upload(Q8Weights(s.m, s.k, 71U));
    auto* x =
        Upload(FloatActivations(static_cast<std::size_t>(s.n) * s.k, 72U));
    void* q8 = Zeros(qwen4exp_mmq_q8_1_bytes(s.n, static_cast<int>(s.k)));
    if (qwen4exp_mmq_quantize_q8_1(x, q8, s.n, static_cast<int>(s.k), nullptr))
      throw std::runtime_error("quantize");
    auto* y = static_cast<float*>(
        Zeros(static_cast<std::size_t>(s.n) * s.m * sizeof(float)));
    const double ms = MedianMs(
        [&] {
          if (qwen4exp_mmq_q8_0_dense_vec_preq(w, nullptr, q8, y,
                                               static_cast<int>(s.m), s.n,
                                               static_cast<int>(s.k), nullptr))
            throw std::runtime_error("q8 wide");
        },
        reps);
    std::printf(
        "%-8s n %5d  m %5zu  k %5zu  %9.1f us  %6.2f TOPS  hash %016llx\n",
        s.name, s.n, s.m, s.k, ms * 1e3, 2.0 * s.n * s.m * s.k / ms / 1e9,
        static_cast<unsigned long long>(
            Hash(y, static_cast<std::size_t>(s.n) * s.m * sizeof(float))));
    CheckHip(hipFree(x), "hipFree");
    CheckHip(hipFree(q8), "hipFree");
    CheckHip(hipFree(y), "hipFree");
    CheckHip(hipFree(w), "hipFree");
  }
}

int main(int argc, char** argv) try {
  const std::uint32_t tokens = argc > 1 ? std::atoi(argv[1]) : 4096;
  const int reps = argc > 2 ? std::atoi(argv[2]) : 10;
  if (argc > 3 && std::string(argv[3]) == "w8a8") {
    RunW8A8Sweep({512, 1024, 2048, 4096, 8192, 16384}, reps);
    return 0;
  }
  if (argc > 3 && std::string(argv[3]) == "q8wide") {
    RunQ8WideSweep(reps);
    return 0;
  }
  if (argc > 3 && std::string(argv[3]) == "kdec") {
    RunKQuantDecodeSweep(reps);
    return 0;
  }
  if (argc > 3 && std::string(argv[3]) == "q8dec") {
    RunQ8DecodeSweep(reps);
    return 0;
  }
  if (argc > 3 && std::string(argv[3]) == "sketch") {
    RunSketchSweep(reps);
    return 0;
  }
  if (argc > 3 && std::string(argv[3]) == "moevec") {
    RunMoeVecSweep(reps, argc > 4 ? std::atoi(argv[4]) : 50);
    return 0;
  }
  if (argc > 3 && std::string(argv[3]) == "head") {
    RunHeadSweep(reps);
    return 0;
  }
  if (argc > 3 && std::string(argv[3]) == "c12") {
    RunC12Sweep(reps);
    return 0;
  }
  if (argc > 3 && std::string(argv[3]) == "small") {
    RunSmallSweep(reps);
    return 0;
  }
  if (argc > 3 && std::string(argv[3]) == "dense") {
    RunDenseSweep({2048, 4096, 8192, 16384}, reps);
    return 0;
  }
  if (argc > 3 && std::string(argv[3]) == "f16") {
    // Qwen4-35B-A3B Q8_K_XL: BF16 projections uploaded as F16 rows.
    const auto report = [&](const char* name, double ms, double flops,
                            std::uint64_t hash) {
      std::printf("%-6s tokens %u  %8.3f ms  %6.2f TFLOPS  hash %016llx\n",
                  name, tokens, ms, flops / ms / 1e9,
                  static_cast<unsigned long long>(hash));
    };
    const auto fmt_of = [](int f) {
      return f == 0 ? q::DenseWeights::kQ8_0
                    : (f == 1 ? q::DenseWeights::kF16 : q::DenseWeights::kC12);
    };
    for (int f16 = 0; f16 < 3; ++f16) {
      const auto fmt = fmt_of(f16);
      const std::uint32_t m = 12288, k = 2048, channels = 8192;
      void* w = f16 ? HalfOrC12Weights(m, k, 21U, f16 == 2)
                    : static_cast<void*>(Upload(Q8Weights(m, k, 21U)));
      auto* x = Upload(Activations(std::size_t{tokens} * k, 22U));
      std::vector<float> conv(channels * 4, 0.25F);
      auto* conv_w = Upload(conv);
      auto* history = static_cast<float*>(Zeros(std::size_t{3} * channels * 4));
      auto* qkvz = static_cast<float*>(Zeros(std::size_t{tokens} * m * 4));
      auto* convolved =
          static_cast<float*>(Zeros(std::size_t{tokens} * channels * 4));
      const double ms = MedianMs(
          [&] {
            if (!q::DenseF16SsmGemm(fmt, w, x, conv_w, history, qkvz, convolved,
                                    tokens, m, k, channels, 4, nullptr))
              throw std::runtime_error("DenseF16SsmGemm");
          },
          reps);
      report(f16 == 2 ? "ssmC12"
             : f16    ? "ssmF16"
                      : "ssmQ8",
             ms, 2.0 * tokens * m * k,
             Hash(convolved, std::size_t{tokens} * channels * 4) ^
                 HashColumns(qkvz, tokens, m, channels));
      {
        // The same rows a cache line apart, as the executor stores them.
        const std::size_t stride = k + 64;
        auto* padded = static_cast<__half*>(
            Zeros(std::size_t{tokens} * stride * sizeof(__half)));
        CheckHip(
            hipMemcpy2D(padded, stride * sizeof(__half), x, k * sizeof(__half),
                        k * sizeof(__half), tokens, hipMemcpyDeviceToDevice),
            "padded activation");
        const double msp = MedianMs(
            [&] {
              if (!q::DenseF16SsmGemm(fmt, w, padded, conv_w, history, qkvz,
                                      convolved, tokens, m, k, channels, 4,
                                      nullptr, {}, nullptr, nullptr, stride))
                throw std::runtime_error("DenseF16SsmGemm");
            },
            reps);
        report(f16 == 2 ? "ssmC12p"
               : f16    ? "ssmF16p"
                        : "ssmQ8p",
               msp, 2.0 * tokens * m * k,
               Hash(convolved, std::size_t{tokens} * channels * 4) ^
                   HashColumns(qkvz, tokens, m, channels));
        CheckHip(hipFree(padded), "hipFree");
      }
      // Plain GEMM over the same rows (no convolution).
      const double ms2 = MedianMs(
          [&] {
            if (!q::DenseF16Gemm(fmt, w, x, qkvz, tokens, m, k, nullptr))
              throw std::runtime_error("DenseF16Gemm");
          },
          reps);
      report(f16 == 2 ? "plnC12"
             : f16    ? "plnF16"
                      : "plnQ8",
             ms2, 2.0 * tokens * m * k,
             Hash(qkvz, std::size_t{tokens} * m * 4));
      // The SSM output projection [2048, 4096] and shared-expert down
      // [2048, 512] over the same rows' storage.
      for (const auto [om, ok] : {std::array<std::uint32_t, 2>{2048, 4096},
                                  std::array<std::uint32_t, 2>{2048, 512}}) {
        // A C12 copy is laid out for its own shape.
        void* wo = f16 == 2 ? HalfOrC12Weights(om, ok, 22U, true) : w;
        auto* xo = Upload(Activations(std::size_t{tokens} * ok, 24U));
        const double ms3 = MedianMs(
            [&] {
              if (!q::DenseF16Gemm(fmt, wo, xo, qkvz, tokens, om, ok, nullptr))
                throw std::runtime_error("DenseF16Gemm");
            },
            reps);
        if (ok == 4096 && tokens >= 1024) {
          // The same rows 32 halves apart, as the GDN output stores them.
          const std::size_t stride = ok + 32;
          auto* padded = static_cast<__half*>(
              Zeros(std::size_t{tokens} * stride * sizeof(__half)));
          CheckHip(hipMemcpy2D(padded, stride * sizeof(__half), xo,
                               ok * sizeof(__half), ok * sizeof(__half), tokens,
                               hipMemcpyDeviceToDevice),
                   "padded activation");
          const double msp = MedianMs(
              [&] {
                if (!q::DenseF16Gemm(fmt, wo, padded, qkvz, tokens, om, ok,
                                     nullptr, stride))
                  throw std::runtime_error("strided DenseF16Gemm");
              },
              reps);
          report(f16 == 2 ? "outC12p"
                 : f16    ? "outF16p"
                          : "outQ8p",
                 msp, 2.0 * tokens * om * ok,
                 Hash(qkvz, std::size_t{tokens} * om * 4));
          CheckHip(hipFree(padded), "hipFree");
        }
        if (wo != w)
          CheckHip(hipFree(wo), "hipFree");
        report(ok == 4096 ? (f16 == 2 ? "outC12"
                             : f16    ? "outF16"
                                      : "outQ8")
               : f16 == 2 ? "dwnC12"
               : f16      ? "dwnF16"
                          : "dwnQ8",
               ms3, 2.0 * tokens * om * ok,
               Hash(qkvz, std::size_t{tokens} * om * 4));
        CheckHip(hipFree(xo), "hipFree");
      }
      for (void* p : {w, static_cast<void*>(x), static_cast<void*>(conv_w),
                      static_cast<void*>(history), static_cast<void*>(qkvz),
                      static_cast<void*>(convolved)})
        CheckHip(hipFree(p), "hipFree");
    }
    // BF16 PLE key [8192, 2048] and value [2048, 2048] rows.
    for (const std::uint32_t m : {8192U, 2048U}) {
      constexpr std::uint32_t k = 2048;
      auto* w = Upload(Activations(std::size_t{m} * k, 41U));
      auto* x = Upload(Activations(std::size_t{tokens} * k, 42U));
      auto* y = static_cast<float*>(Zeros(std::size_t{tokens} * m * 4));
      const double ms = MedianMs(
          [&] {
            if (!q::DenseBf16Gemm(w, x, y, tokens, m, k, nullptr))
              throw std::runtime_error("DenseBf16Gemm");
          },
          reps);
      report(m == 8192 ? "pleK" : "pleV", ms, 2.0 * tokens * m * k,
             Hash(y, std::size_t{tokens} * m * 4));
      for (void* p : {static_cast<void*>(w), static_cast<void*>(x),
                      static_cast<void*>(y)})
        CheckHip(hipFree(p), "hipFree");
    }
    for (int f16 = 0; f16 < 3; ++f16) {
      const auto fmt = fmt_of(f16);
      constexpr std::uint32_t heads = 16, kv_heads = 2;
      constexpr std::uint32_t m = 2 * (heads + kv_heads) * 256, k = 2048;
      void* w = f16 ? HalfOrC12Weights(m, k, 31U, f16 == 2)
                    : static_cast<void*>(Upload(Q8Weights(m, k, 31U)));
      auto* x = Upload(Activations(std::size_t{tokens} * k, 32U));
      std::vector<float> gamma(256, 1.0F);
      auto* q_gamma = Upload(gamma);
      auto* k_gamma = Upload(gamma);
      auto* position = Upload(std::vector<std::uint32_t>{0U});
      const std::size_t q_bytes = std::size_t{tokens} * heads * 256 * 4;
      const std::size_t kv_bytes = std::size_t{tokens} * kv_heads * 256 * 2;
      auto* query = static_cast<float*>(Zeros(q_bytes));
      auto* gate = static_cast<float*>(Zeros(q_bytes));
      auto* keys = static_cast<__half*>(Zeros(kv_bytes));
      auto* values = static_cast<__half*>(Zeros(kv_bytes));
      const double ms = MedianMs(
          [&] {
            if (!q::AttentionF16Gemm(fmt, w, x, q_gamma, k_gamma, query, gate,
                                     keys, values, tokens, position, 1.0e7F,
                                     1.0e-6F, heads, k, nullptr))
              throw std::runtime_error("AttentionF16Gemm");
          },
          reps);
      report(f16 == 2 ? "attC12"
             : f16    ? "attF16"
                      : "attQ8",
             ms, 2.0 * tokens * m * k,
             Hash(query, q_bytes) ^ Hash(gate, q_bytes) ^ Hash(keys, kv_bytes) ^
                 Hash(values, kv_bytes));
      for (void* p : {w, static_cast<void*>(x), static_cast<void*>(q_gamma),
                      static_cast<void*>(k_gamma), static_cast<void*>(position),
                      static_cast<void*>(query), static_cast<void*>(gate),
                      static_cast<void*>(keys), static_cast<void*>(values)})
        CheckHip(hipFree(p), "hipFree");
    }
    return 0;
  }
  const auto report = [&](const char* name, double ms, double flops,
                          std::uint64_t hash) {
    std::printf("%-5s tokens %u  %8.3f ms  %6.2f TFLOPS  hash %016llx\n", name,
                tokens, ms, flops / ms / 1e9,
                static_cast<unsigned long long>(hash));
  };

  // Output projection: [tokens][6144] -> [tokens][2560].
  {
    constexpr std::size_t m = 2560;
    constexpr std::size_t k = 6144;
    auto* w = Upload(Q8Weights(m, k, 11U));
    auto* x = Upload(Activations(tokens * k, 12U));
    auto* y = static_cast<float*>(Zeros(tokens * m * sizeof(float)));
    const double ms = MedianMs(
        [&] {
          if (!q::DenseF16Gemm(w, x, y, tokens, m, k, nullptr))
            throw std::runtime_error("DenseF16Gemm");
        },
        reps);
    report("out", ms, 2.0 * tokens * m * k,
           Hash(y, tokens * m * sizeof(float)));
    if (tokens >= 1024) {
      constexpr auto stride = k + 32;
      auto* padded =
          static_cast<__half*>(Zeros(tokens * stride * sizeof(__half)));
      CheckHip(
          hipMemcpy2D(padded, stride * sizeof(__half), x, k * sizeof(__half),
                      k * sizeof(__half), tokens, hipMemcpyDeviceToDevice),
          "padded activation");
      const auto expected = Hash(y, tokens * m * sizeof(float));
      const double padded_ms = MedianMs(
          [&] {
            if (!q::DenseF16Gemm(w, padded, y, tokens, m, k, nullptr, stride))
              throw std::runtime_error("strided DenseF16Gemm");
          },
          reps);
      const auto actual = Hash(y, tokens * m * sizeof(float));
      if (actual != expected)
        throw std::runtime_error("strided projection changed output");
      report("out-padded", padded_ms, 2.0 * tokens * m * k, actual);
      CheckHip(hipFree(padded), "hipFree");
    }
    CheckHip(hipFree(w), "hipFree");
    CheckHip(hipFree(x), "hipFree");
    CheckHip(hipFree(y), "hipFree");
  }

  // Shared-expert down projection: [tokens][640] -> [tokens][2560].
  {
    constexpr std::size_t m = 2560;
    constexpr std::size_t k = 640;
    auto* w = Upload(Q8Weights(m, k, 41U));
    auto* x = Upload(Activations(tokens * k, 42U));
    auto* y = static_cast<float*>(Zeros(tokens * m * sizeof(float)));
    const double ms = MedianMs(
        [&] {
          if (!q::DenseF16Gemm(w, x, y, tokens, m, k, nullptr))
            throw std::runtime_error("DenseF16Gemm");
        },
        reps);
    report("down", ms, 2.0 * tokens * m * k,
           Hash(y, tokens * m * sizeof(float)));
    CheckHip(hipFree(w), "hipFree");
    CheckHip(hipFree(x), "hipFree");
    CheckHip(hipFree(y), "hipFree");
  }

  // F16 router and recurrent gates (unquantized weights).
  // Flash-Next (k = 2560) and Qwen4-35B-A3B (k = 2048) shapes.
  for (const auto [m, k] : {std::array<std::size_t, 2>{513, 2560},
                            std::array<std::size_t, 2>{96, 2560},
                            std::array<std::size_t, 2>{257, 2048},
                            std::array<std::size_t, 2>{64, 2048}}) {
    auto* w = Upload(Activations(m * k, 51U));
    auto* x = Upload(Activations(tokens * k, 52U));
    auto* y = static_cast<float*>(Zeros(tokens * m * sizeof(float)));
    const double ms = MedianMs(
        [&] {
          if (!q::UnquantizedF16Gemm(w, x, y, tokens, m, k, nullptr))
            throw std::runtime_error("UnquantizedF16Gemm");
        },
        reps);
    report(m == 513   ? "route"
           : m == 96  ? "gates"
           : m == 257 ? "route4"
                      : "gates4",
           ms, 2.0 * tokens * m * k, Hash(y, tokens * m * sizeof(float)));
    CheckHip(hipFree(w), "hipFree");
    CheckHip(hipFree(x), "hipFree");
    CheckHip(hipFree(y), "hipFree");
  }

  // HC up projection fused with the stream mixer: [tokens][rank] gates over
  // four hidden-wide F16 streams into F16 and tiled Q8 mixer rows; Flash-Next
  // (2560, rank 320), then Qwen4-35B-A3B (2048, rank 256) as `hcmix4`.
  for (const auto [hidden, rank] : {std::array<std::uint32_t, 2>{2560, 320},
                                    std::array<std::uint32_t, 2>{2048, 256}}) {
    auto* w = Upload(Q8Weights(4 * hidden, rank, 51U));
    auto* low = Upload(Activations(std::size_t{tokens} * rank, 52U));
    auto* xn = Upload(Activations(std::size_t{tokens} * 4 * hidden, 53U));
    auto* mixed = static_cast<__half*>(
        Zeros(std::size_t{tokens} * hidden * sizeof(__half)));
    const std::size_t q8_bytes =
        ((tokens + 15) / 16) * std::size_t{hidden / 32} * 576;
    auto* mixed_q8 = Zeros(q8_bytes);
    const double ms = MedianMs(
        [&] {
          if (!q::HcMixF16Gemm(w, low, xn, nullptr, nullptr, mixed, mixed_q8,
                               nullptr, tokens, hidden, rank, nullptr))
            throw std::runtime_error("HcMixF16Gemm");
        },
        reps);
    report(hidden == 2560 ? "hcmix" : "hcmix4", ms,
           2.0 * tokens * 4 * hidden * rank,
           Hash(mixed, std::size_t{tokens} * hidden * sizeof(__half)) ^
               Hash(mixed_q8, q8_bytes));
    for (void* p :
         {static_cast<void*>(w), static_cast<void*>(low),
          static_cast<void*>(xn), static_cast<void*>(mixed), mixed_q8})
      CheckHip(hipFree(p), "hipFree");
  }

  // SSM projection fused with the four-tap convolution: Flash-Next, then
  // Qwen4-35B-A3B.
  for (const auto [m, k, channels] :
       {std::array<std::uint32_t, 3>{16384, 2560, 10240},
        std::array<std::uint32_t, 3>{12288, 2048, 8192}}) {
    auto* w = Upload(Q8Weights(m, k, 21U));
    auto* x = Upload(Activations(std::size_t{tokens} * k, 22U));
    std::vector<float> conv(channels * 4);
    std::uint32_t seed = 23U;
    for (auto& v : conv)
      v = static_cast<float>(Next(&seed) % 1000) / 2000.0F;
    auto* conv_w = Upload(conv);
    auto* history =
        static_cast<float*>(Zeros(std::size_t{3} * channels * sizeof(float)));
    auto* qkvz =
        static_cast<float*>(Zeros(std::size_t{tokens} * m * sizeof(float)));
    auto* convolved = static_cast<float*>(
        Zeros(std::size_t{tokens} * channels * sizeof(float)));
    const double ms = MedianMs(
        [&] {
          if (!q::DenseF16SsmGemm(w, x, conv_w, history, qkvz, convolved,
                                  tokens, m, k, channels, 4, nullptr))
            throw std::runtime_error("DenseF16SsmGemm");
        },
        reps);
    report(m == 16384 ? "ssm" : "ssm4", ms, 2.0 * tokens * m * k,
           Hash(convolved, std::size_t{tokens} * channels * sizeof(float)) ^
               HashColumns(qkvz, tokens, m, channels));
    for (void* p : {static_cast<void*>(w), static_cast<void*>(x),
                    static_cast<void*>(conv_w), static_cast<void*>(history),
                    static_cast<void*>(qkvz), static_cast<void*>(convolved)})
      CheckHip(hipFree(p), "hipFree");
  }

  // Stacked attention projection: 24 query, 24 gate, 2 key and 2 value heads.
  {
    constexpr std::uint32_t heads = 24;
    constexpr std::uint32_t kv_heads = 2;
    constexpr std::uint32_t m = 2 * (heads + kv_heads) * 256;
    constexpr std::uint32_t k = 2560;
    auto* w = Upload(Q8Weights(m, k, 31U));
    auto* x = Upload(Activations(std::size_t{tokens} * k, 32U));
    std::vector<float> gamma(256, 1.0F);
    auto* q_gamma = Upload(gamma);
    auto* k_gamma = Upload(gamma);
    auto* position = Upload(std::vector<std::uint32_t>{0U});
    const std::size_t q_bytes =
        std::size_t{tokens} * heads * 256 * sizeof(float);
    const std::size_t kv_bytes =
        std::size_t{tokens} * kv_heads * 256 * sizeof(__half);
    auto* query = static_cast<float*>(Zeros(q_bytes));
    auto* gate = static_cast<float*>(Zeros(q_bytes));
    auto* keys = static_cast<__half*>(Zeros(kv_bytes));
    auto* values = static_cast<__half*>(Zeros(kv_bytes));
    const double ms = MedianMs(
        [&] {
          if (!q::AttentionF16Gemm(w, x, q_gamma, k_gamma, query, gate, keys,
                                   values, tokens, position, 1.0e7F, 1.0e-6F,
                                   heads, k, nullptr))
            throw std::runtime_error("AttentionF16Gemm");
        },
        reps);
    const std::uint64_t hash = Hash(query, q_bytes) ^ Hash(gate, q_bytes) ^
                               Hash(keys, kv_bytes) ^ Hash(values, kv_bytes);
    report("attn", ms, 2.0 * tokens * m * k, hash);
    for (void* p : {static_cast<void*>(w), static_cast<void*>(x),
                    static_cast<void*>(q_gamma), static_cast<void*>(k_gamma),
                    static_cast<void*>(position), static_cast<void*>(query),
                    static_cast<void*>(gate), static_cast<void*>(keys),
                    static_cast<void*>(values)})
      CheckHip(hipFree(p), "hipFree");
  }

  // BF16 indexer projections (query 512 x 2560, key 128 x 2560, and a TP2
  // rank's halves): the library kernel against BlasLt::Gemm's own kernel,
  // which sums every token in K order. Timed at the requested tokens; the two
  // agree to rounding, and the own kernel's rows must not depend on where a
  // token sits in the batch.
  {
    std::string error;
    auto blas = q::BlasLt::Create(nullptr, &error);
    if (!blas)
      throw std::runtime_error(error);
    constexpr int k = 2560;
    const auto bf16 = [](std::size_t count, std::uint32_t seed, float scale) {
      std::vector<std::uint16_t> v(count);
      for (auto& e : v) {
        const float f =
            scale *
            static_cast<float>(static_cast<int>(Next(&seed) % 2001) - 1000) /
            1000.0F;
        std::uint32_t bits = 0;
        std::memcpy(&bits, &f, 4);
        e = static_cast<std::uint16_t>((bits + 0x7FFFU + ((bits >> 16) & 1U)) >>
                                       16);
      }
      return v;
    };
    const auto host = [](const float* d, std::size_t count) {
      std::vector<float> h(count);
      CheckHip(hipMemcpy(h.data(), d, count * 4, hipMemcpyDeviceToHost),
               "hipMemcpy");
      return h;
    };
    for (const int m : {512, 128, 256, 64}) {
      auto* w = Upload(bf16(std::size_t{512} * k, 51U + m, 0.05F));
      auto* x = Upload(bf16(std::size_t{tokens} * k, 52U, 3.0F));
      const std::size_t bytes = std::size_t{tokens} * m * sizeof(float);
      auto* y_lib = static_cast<float*>(Zeros(bytes));
      auto* y_own = static_cast<float*>(Zeros(bytes));
      const auto lib = [&](int n) {
        if (!blas->LibraryGemm(w, x, y_lib, HIP_R_16BF, m, n, k, &error))
          throw std::runtime_error(error);
      };
      const auto own = [&](int n) {
        if (!blas->Gemm(w, x, y_own, HIP_R_16BF, m, n, k, &error))
          throw std::runtime_error(error);
      };
      const int t = static_cast<int>(tokens);
      char name[16];
      std::snprintf(name, sizeof(name), "bf%d", m);
      std::printf("%s-lib", name);
      report("", MedianMs([&] { lib(t); }, reps), 2.0 * tokens * m * k,
             Hash(y_lib, bytes));
      std::printf("%s-own", name);
      report("", MedianMs([&] { own(t); }, reps), 2.0 * tokens * m * k,
             Hash(y_own, bytes));
      if (!q::BlasLt::UsesOwnKernel(HIP_R_16BF, m, k))
        throw std::runtime_error(std::string(name) + " runs the library");
      lib(t);
      own(t);
      CheckHip(hipDeviceSynchronize(), "hipDeviceSynchronize");
      const std::size_t count = std::size_t{static_cast<unsigned>(t)} * m;
      const auto library = host(y_lib, count);
      const auto whole = host(y_own, count);
      double worst = 0.0;
      for (std::size_t i = 0; i < count; ++i)
        worst = std::max(worst, std::abs(double{library[i]} - whole[i]));
      // The same rows at other offsets and batch widths.
      int moved = 0;
      for (const int offset : {1, 31, 37, 128, 777}) {
        if (offset >= t)
          continue;
        const int n = t - offset;
        if (!blas->Gemm(
                w, static_cast<std::uint16_t*>(x) + std::size_t(offset) * k,
                y_own, HIP_R_16BF, m, n, k, &error))
          throw std::runtime_error(error);
        CheckHip(hipDeviceSynchronize(), "hipDeviceSynchronize");
        const auto part =
            host(y_own, std::size_t{static_cast<unsigned>(n)} * m);
        if (std::memcmp(part.data(), whole.data() + std::size_t(offset) * m,
                        part.size() * 4) != 0) {
          ++moved;
          std::printf("%s offset %d DIFF\n", name, offset);
        }
      }
      std::printf(
          "%s n %d: max |own - library| %.3g; rows changed with their "
          "batch offset at %d of 5 offsets\n",
          name, t, worst, moved);
      for (void* p : {static_cast<void*>(w), static_cast<void*>(x),
                      static_cast<void*>(y_lib), static_cast<void*>(y_own)})
        CheckHip(hipFree(p), "hipFree");
    }
  }
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "dense_gemm_bench: %s\n", e.what());
  return 1;
}
