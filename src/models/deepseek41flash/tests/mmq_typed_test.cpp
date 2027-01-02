// The quantized matvec (mmvq), expert GEMV and FP16 matrix-core kernels
// against host dequantized products and each other, for every V4.1 Flash
// weight type.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <gufo/ext/experimental/ggml_dequant.hpp>
#include <random>
#include <vector>

#include "ds41_mmq.h"
#include "ds41_v41.h"
#include "tests/support/parallel_for.hpp"

namespace {

struct TypeCase {
  const char* name;
  int type;
  int block_bytes;
  int block_values;
};

constexpr TypeCase kTypes[] = {
    {"Q8_0", 8, 34, 32},     {"Q5_K", 13, 176, 256}, {"Q6_K", 14, 210, 256},
    {"IQ1_S", 19, 50, 256},  {"IQ1_M", 29, 56, 256}, {"IQ2_XXS", 16, 66, 256},
    {"IQ2_XS", 17, 74, 256}, {"IQ2_S", 22, 82, 256},
};
// The DSpark drafter's dense projections: GEMV cases only.
constexpr TypeCase kQ4K = {"Q4_K", 12, 144, 256};
// Routed projections of the Unsloth Dynamic builds: expert cases only.
constexpr TypeCase kExpertOnlyTypes[] = {
    {"IQ3_XXS", 18, 98, 256},
    {"IQ3_S", 21, 110, 256},
    {"Q2_K", 10, 84, 256},
};
// MXFP4 routed experts (UD-Q4_K_XL's gate, up and down; UD-Q2_K_XL's down in
// some layers): eight 17-byte blocks of 32 values per 256-value block, as the
// kernels take them.
constexpr TypeCase kMxfp4 = {"MXFP4", 39, 136, 256};

// MXFP4 from the OCP Microscaling specification v1.0, independent of the
// kernels' tables: a block is an E8M0 exponent byte (scale 2^(e - 127)) and
// 16 bytes of E2M1 codes, element j in the low nibble of byte j and element
// j + 16 in its high nibble. E2M1: sign, two exponent bits (bias 1), one
// mantissa bit; exponent 0 is subnormal (0 or 0.5).
float E2M1(uint8_t code) {
  const int exponent = (code >> 1) & 3, mantissa = code & 1;
  const float magnitude =
      exponent == 0 ? 0.5f * mantissa
                    : std::ldexp(1.0f + 0.5f * mantissa, exponent - 1);
  return (code & 8) ? -magnitude : magnitude;
}

void DequantizeMxfp4(const uint8_t* src, float* dst, int k) {
  for (int b = 0; b < k / 32; ++b) {
    const uint8_t* block = src + 17 * b;
    const float scale = std::ldexp(1.0f, block[0] - 127);
    for (int j = 0; j < 16; ++j) {
      dst[32 * b + j] = scale * E2M1(block[1 + j] & 0xF);
      dst[32 * b + j + 16] = scale * E2M1(block[1 + j] >> 4);
    }
  }
}

uint16_t RandomHalf(std::mt19937& rng) {
  // Normal f16 scales in [2^-8, 2^-5) with a random sign.
  const uint16_t exponent = static_cast<uint16_t>(7 + rng() % 3);
  return static_cast<uint16_t>((rng() & 1) << 15 | exponent << 10 |
                               (rng() & 0x3ff));
}

std::vector<uint8_t> RandomBlocks(const TypeCase& t, std::size_t blocks,
                                  std::mt19937& rng) {
  std::vector<uint8_t> data(blocks * t.block_bytes);
  // Raw bytes come from a counter-based splitmix64 stream keyed by one draw of
  // the case's generator: one draw per byte from std::mt19937 dominated the
  // run, and the counter form fills on worker threads, the same bytes for
  // any thread count.
  const uint64_t key = rng();
  gufo::test::ParallelFor((data.size() + 7) / 8, [&](std::size_t word) {
    uint64_t z = key + (word + 1) * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= z >> 31;
    std::memcpy(data.data() + 8 * word, &z,
                std::min<std::size_t>(8, data.size() - 8 * word));
  });
  for (std::size_t b = 0; b < blocks; ++b) {
    uint8_t* block = data.data() + b * t.block_bytes;
    auto put = [&](int offset, uint16_t value) {
      std::memcpy(block + offset, &value, 2);
    };
    if (t.type == 29) {
      // IQ1_M keeps its f16 scale in the top nibbles of the four scale words.
      const uint16_t d = RandomHalf(rng) & 0x7fff;
      for (int i = 0; i < 4; ++i) {
        uint16_t word;
        std::memcpy(&word, block + 48 + 2 * i, 2);
        word = static_cast<uint16_t>((word & 0x0fff) | ((d >> (4 * i)) & 0xf)
                                                           << 12);
        put(48 + 2 * i, word);
      }
    } else if (t.type == 39) {
      // MXFP4 scales 2^-7 to 2^0, the routed experts' range.
      for (int i = 0; i < 8; ++i)
        block[17 * i] = static_cast<uint8_t>(120 + rng() % 8);
    } else if (t.type == 14) {
      put(208, RandomHalf(rng));  // Q6_K keeps d after its scales
    } else if (t.type == 10) {
      put(80, RandomHalf(rng));  // Q2_K keeps d and dmin after its codes
      put(82, RandomHalf(rng));
    } else {
      put(0, RandomHalf(rng));
      if (t.type == 13 || t.type == 12)
        put(2, RandomHalf(rng));  // Q4_K/Q5_K dmin
    }
  }
  return data;
}

// Device allocation that reports a failure where it happens: a case whose
// buffers did not fit fails after this note, not as a kernel error.
int g_failed_allocations = 0;

template<typename T>
hipError_t Alloc(T** p, std::size_t bytes) {
  const hipError_t status = hipMalloc(p, bytes);
  if (status != hipSuccess) {
    *p = nullptr;
    std::size_t free_bytes = 0, total_bytes = 0;
    (void)hipMemGetInfo(&free_bytes, &total_bytes);
    std::printf("device allocation of %.1f MiB failed (%s, %.2f GiB free)\n",
                bytes / 1048576.0, hipGetErrorString(status),
                free_bytes / 1073741824.0);
    ++g_failed_allocations;
  }
  return status;
}

template<typename T>
T* Device(const std::vector<T>& host) {
  void* p = nullptr;
  if (Alloc(&p, host.size() * sizeof(T)) != hipSuccess)
    return nullptr;
  (void)hipMemcpy(p, host.data(), host.size() * sizeof(T),
                  hipMemcpyHostToDevice);
  return static_cast<T*>(p);
}

std::vector<float> Host(const float* device, std::size_t n) {
  std::vector<float> out(n);
  (void)hipDeviceSynchronize();
  (void)hipMemcpy(out.data(), device, n * sizeof(float), hipMemcpyDeviceToHost);
  return out;
}

double RelativeError(const std::vector<float>& got,
                     const std::vector<float>& want);

// The doubled E2M1 values of an MXFP4 code: a sign bit and a magnitude index.
constexpr int kMxfp4Values[16] = {0, 1,  2,  3,  4,  6,  8,  12,
                                  0, -1, -2, -3, -4, -6, -8, -12};

// IQ2_XS grid entry zero contains eight 8s; sign index zero is all
// positive and sign index one negates positions 0 and 7. This checks the
// GPU's indices, signs and both scales against an analytic dot product.
bool Iq2XsKnownCase() {
  constexpr int kExperts = 3, M = 33, K = 512, kSlots = 6;
  constexpr std::size_t kBlock = 74, kExpertBytes = M * (K / 256) * kBlock;
  std::vector<uint8_t> w(kExperts * kExpertBytes);
  for (int e = 0; e < kExperts; ++e) {
    for (int r = 0; r < M; ++r) {
      for (int b = 0; b < K / 256; ++b) {
        uint8_t* block =
            w.data() + e * kExpertBytes + (r * (K / 256) + b) * kBlock;
        block[0] = 0;
        block[1] = 0x3c;  // FP16 1.0
        for (int g = 0; g < 32; ++g) {
          const uint16_t q = ((e + r + b + g) & 1) ? 512 : 0;
          std::memcpy(block + 2 + 2 * g, &q, sizeof(q));
        }
        for (int g = 0; g < 8; ++g)
          block[66 + g] = static_cast<uint8_t>((g << 4) | (15 - g));
      }
    }
  }
  std::vector<float> x(kSlots * K);
  for (std::size_t i = 0; i < x.size(); ++i)
    x[i] = static_cast<float>(static_cast<int>(i % 23) - 11) / 13.0f;
  const std::vector<int32_t> ids{2, 0, 1, 2, -1, 1};
  std::vector<float> want(kSlots * M);
  for (int s = 0; s < kSlots; ++s) {
    if (ids[s] < 0)
      continue;
    for (int r = 0; r < M; ++r) {
      double sum = 0;
      for (int i = 0; i < K; ++i) {
        const int b = i / 256, sub = (i % 256) / 32, group = (i % 32) / 8,
                  j = i % 8;
        const int scale = group < 2 ? 15 - sub : sub;
        const bool negative =
            ((ids[s] + r + b + 4 * sub + group) & 1) && (j == 0 || j == 7);
        const double value = (negative ? -1.0 : 1.0) * 2.0 * (0.5 + scale);
        sum += value * x[s * K + i];
      }
      want[s * M + r] = static_cast<float>(sum);
    }
  }
  auto* dw = Device(w);
  auto* dx = Device(x);
  auto* dids = Device(ids);
  float* dy = nullptr;
  bool ok = dw && dx && dids &&
            Alloc(&dy, want.size() * sizeof(float)) == hipSuccess &&
            ds41_v41_gemv_experts(17, dw, kExpertBytes, dids, kSlots, dx, K, 1,
                                  dy, M, K) == 0;
  const double error =
      ok ? RelativeError(Host(dy, want.size()), want) : INFINITY;
  std::printf("IQ2_XS analytic expert dot rel_err=%.2e\n", error);
  for (void* p : {static_cast<void*>(dw), static_cast<void*>(dx),
                  static_cast<void*>(dids), static_cast<void*>(dy)})
    if (p)
      (void)hipFree(p);
  return error < 1e-5;
}

// MXFP4 blocks built from chosen codes and exponents, not the host helper,
// check the GPU's nibble order, code table, and exponent scale against an
// analytic dot product.
bool Mxfp4KnownCase() {
  constexpr int kExperts = 3, M = 33, K = 512, kSlots = 6;
  constexpr std::size_t kExpertBytes = std::size_t{M} * (K / 32) * 17;
  const auto code = [](int e, int r, int i) {
    return (i * 5 + r + 3 * e) % 16;
  };
  const auto exponent = [](int e, int r, int block) {
    return 121 + (e + r + block) % 7;
  };
  std::vector<uint8_t> w(kExperts * kExpertBytes);
  for (int e = 0; e < kExperts; ++e) {
    for (int r = 0; r < M; ++r) {
      for (int block = 0; block < K / 32; ++block) {
        uint8_t* b = w.data() + e * kExpertBytes + (r * (K / 32) + block) * 17;
        b[0] = static_cast<uint8_t>(exponent(e, r, block));
        for (int j = 0; j < 16; ++j)
          b[1 + j] = static_cast<uint8_t>(code(e, r, 32 * block + j) |
                                          code(e, r, 32 * block + 16 + j) << 4);
      }
    }
  }
  std::vector<float> x(kSlots * K);
  for (std::size_t i = 0; i < x.size(); ++i)
    x[i] = static_cast<float>(static_cast<int>(i % 23) - 11) / 13.0f;
  const std::vector<int32_t> ids{2, 0, 1, 2, -1, 1};
  std::vector<float> want(kSlots * M);
  for (int s = 0; s < kSlots; ++s) {
    if (ids[s] < 0)
      continue;
    for (int r = 0; r < M; ++r) {
      double sum = 0;
      for (int i = 0; i < K; ++i) {
        const double value = kMxfp4Values[code(ids[s], r, i)] *
                             std::ldexp(1.0, exponent(ids[s], r, i / 32) - 128);
        sum += value * x[s * K + i];
      }
      want[s * M + r] = static_cast<float>(sum);
    }
  }
  auto* dw = Device(w);
  auto* dx = Device(x);
  auto* dids = Device(ids);
  float* dy = nullptr;
  bool ok = dw && dx && dids &&
            Alloc(&dy, want.size() * sizeof(float)) == hipSuccess &&
            ds41_v41_gemv_experts(39, dw, kExpertBytes, dids, kSlots, dx, K, 1,
                                  dy, M, K) == 0;
  const double error =
      ok ? RelativeError(Host(dy, want.size()), want) : INFINITY;
  std::printf("MXFP4 analytic expert dot rel_err=%.2e\n", error);
  for (void* p : {static_cast<void*>(dw), static_cast<void*>(dx),
                  static_cast<void*>(dids), static_cast<void*>(dy)})
    if (p)
      (void)hipFree(p);
  return error < 1e-5;
}

/* Relative RMS error of `got` against `want`. */
double RelativeError(const std::vector<float>& got,
                     const std::vector<float>& want) {
  double err = 0.0, ref = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    if (!std::isfinite(got[i]))
      return INFINITY;
    err += (got[i] - want[i]) * (got[i] - want[i]);
    ref += want[i] * want[i];
  }
  return std::sqrt(err / std::max(ref, 1e-30));
}

// Host dequantization of one row of any type the vec kernels take.
bool DequantizeRow(int type, const uint8_t* src, float* dst, int k) {
  namespace q = gufo::quant;
  switch (type) {
    case 8:
      q::DequantizeQ8_0(src, dst, k);
      return true;
    case 10:
      q::DequantizeQ2_K(src, dst, k);
      return true;
    case 12:
      q::DequantizeQ4_K(src, dst, k);
      return true;
    case 13:
      q::DequantizeQ5_K(src, dst, k);
      return true;
    case 14:
      q::DequantizeQ6_K(src, dst, k);
      return true;
    case 16:
      q::DequantizeIQ2_XXS(src, dst, k);
      return true;
    case 17:
      q::DequantizeIQ2_XS(src, dst, k);
      return true;
    case 18:
      q::DequantizeIQ3_XXS(src, dst, k);
      return true;
    case 19:
      q::DequantizeIQ1_S(src, dst, k);
      return true;
    case 22:
      q::DequantizeIQ2_S(src, dst, k);
      return true;
    case 21:
      q::DequantizeIQ3_S(src, dst, k);
      return true;
    case 39:
      DequantizeMxfp4(src, dst, k);
      return true;
    case 29:
      q::DequantizeIQ1_M(src, dst, k);
      return true;
    default:
      return false;
  }
}

// want[c * M + r] = W[expert(c)] row r . x[c], in double precision.
std::vector<float> HostProducts(const TypeCase& t,
                                const std::vector<uint8_t>& w,
                                const std::vector<int32_t>& expert_of_col,
                                const std::vector<float>& x, int M, int K) {
  const std::size_t row_bytes =
      static_cast<std::size_t>(K) / t.block_values * t.block_bytes;
  const int cols = static_cast<int>(expert_of_col.size());
  std::vector<float> want(static_cast<std::size_t>(cols) * M, 0.0f);
  std::vector<float> row(K);
  for (int c = 0; c < cols; ++c) {
    const int e = expert_of_col[c];
    if (e < 0)
      continue;
    for (int r = 0; r < M; ++r) {
      if (!DequantizeRow(
              t.type,
              w.data() + (static_cast<std::size_t>(e) * M + r) * row_bytes,
              row.data(), K))
        return {};
      double dot = 0.0;
      for (int i = 0; i < K; ++i)
        dot += static_cast<double>(row[i]) *
               x[static_cast<std::size_t>(c) * K + i];
      want[static_cast<std::size_t>(c) * M + r] = static_cast<float>(dot);
    }
  }
  return want;
}

// The vec kernels quantize the activations to Q8_1, so they differ from the
// FP32-activation reference by that rounding only.
constexpr double kQ8ActivationTolerance = 2e-2;

/* N-column matvecs (N <= 8) against the host dequantized product. */
bool VecCase(const TypeCase& t, int M, int N, int K, std::mt19937& rng) {
  const auto w =
      RandomBlocks(t, static_cast<std::size_t>(M) * K / t.block_values, rng);
  std::normal_distribution<float> normal;
  std::vector<float> x(static_cast<std::size_t>(N) * K);
  for (auto& v : x)
    v = normal(rng);
  const auto want = HostProducts(t, w, std::vector<int32_t>(N, 0), x, M, K);
  auto* dw = Device(w);
  auto* dx = Device(x);
  float* dy = nullptr;
  (void)Alloc(&dy, sizeof(float) * M * N);
  const bool ok = !want.empty() &&
                  ds41_mmq_dense_vec_typed(t.type, dw, dx, dy, M, N, K, 0) == 0;
  const double e =
      ok ? RelativeError(Host(dy, static_cast<std::size_t>(M) * N), want)
         : INFINITY;
  std::printf("vec   %-8s M=%d N=%d K=%d rel_err=%.2e\n", t.name, M, N, K, e);
  (void)hipFree(dw);
  (void)hipFree(dx);
  (void)hipFree(dy);
  return e < kQ8ActivationTolerance;
}

/* Routed matvecs: n_tokens tokens of `used` slots each (one token's input
 * per slot when used == 1) against the host product of each slot's expert;
 * a dropped slot (-1) writes zeros. */
bool MoeVecCase(const TypeCase& t, int M, int K, int n_tokens, int used,
                std::mt19937& rng) {
  constexpr int kExperts = 24;
  const auto w = RandomBlocks(
      t, static_cast<std::size_t>(kExperts) * M * K / t.block_values, rng);
  std::normal_distribution<float> normal;
  std::uniform_int_distribution<int32_t> pick(0, kExperts - 1);
  std::vector<float> x(static_cast<std::size_t>(n_tokens) * K);
  for (auto& v : x)
    v = normal(rng);
  const int slots = n_tokens * used;
  std::vector<int32_t> ids(slots);
  for (auto& id : ids)
    id = pick(rng);
  std::vector<float> slot_x(static_cast<std::size_t>(slots) * K);
  for (int s = 0; s < slots; ++s)
    std::copy_n(x.begin() + static_cast<std::size_t>(s / used) * K, K,
                slot_x.begin() + static_cast<std::size_t>(s) * K);
  const auto want = HostProducts(t, w, ids, slot_x, M, K);
  auto* dw = Device(w);
  auto* dx = Device(x);
  auto* dids = Device(ids);
  float* dy = nullptr;
  (void)Alloc(&dy, sizeof(float) * M * slots);
  const bool ok =
      !want.empty() && ds41_mmq_moe_vec_typed(t.type, dw, dx, dids, dy, M, K,
                                              n_tokens, kExperts, used, 0) == 0;
  const double e =
      ok ? RelativeError(Host(dy, static_cast<std::size_t>(M) * slots), want)
         : INFINITY;
  std::printf("moe   %-8s M=%d K=%d tokens=%d used=%d rel_err=%.2e\n", t.name,
              M, K, n_tokens, used, e);
  (void)hipFree(dw);
  (void)hipFree(dx);
  (void)hipFree(dids);
  (void)hipFree(dy);
  return e < kQ8ActivationTolerance;
}

/* The single-token FP32-activation GEMV against a double-precision dot of
 * the dequantized rows, for every slice count and a grouped layout. */
bool GemvCase(const TypeCase& t, int M, int K, int rows_per_x,
              std::mt19937& rng) {
  const auto w =
      RandomBlocks(t, static_cast<std::size_t>(M) * K / t.block_values, rng);
  const int x_groups = rows_per_x ? M / rows_per_x : 1;
  std::normal_distribution<float> normal;
  std::vector<float> x(static_cast<std::size_t>(x_groups) * K);
  for (auto& v : x)
    v = normal(rng);
  std::vector<float> row(K);
  std::vector<double> want(M);
  const std::size_t row_bytes =
      static_cast<std::size_t>(K) / t.block_values * t.block_bytes;
  for (int r = 0; r < M; ++r) {
    if (t.type == 13)
      gufo::quant::DequantizeQ5_K(w.data() + r * row_bytes, row.data(), K);
    else if (t.type == 12)
      gufo::quant::DequantizeQ4_K(w.data() + r * row_bytes, row.data(), K);
    else if (t.type == 14)
      gufo::quant::DequantizeQ6_K(w.data() + r * row_bytes, row.data(), K);
    else
      gufo::quant::DequantizeQ8_0(w.data() + r * row_bytes, row.data(), K);
    const float* xr =
        x.data() +
        static_cast<std::size_t>(rows_per_x ? r / rows_per_x : 0) * K;
    double dot = 0.0;
    for (int i = 0; i < K; ++i)
      dot += static_cast<double>(row[i]) * xr[i];
    want[r] = dot;
  }
  auto* dw = Device(w);
  auto* dx = Device(x);
  float* dy = nullptr;
  (void)Alloc(&dy, sizeof(float) * M);
  bool ok = true;
  for (const int slices : {1, 2, 4, 8}) {
    double e = INFINITY;
    if (ds41_v41_gemv(t.type, dw, dx, dy, M, K, rows_per_x, slices, 1, K, M) ==
        0) {
      const auto got = Host(dy, M);
      double err = 0.0, ref = 0.0;
      for (int r = 0; r < M; ++r) {
        err += (got[r] - want[r]) * (got[r] - want[r]);
        ref += want[r] * want[r];
      }
      e = std::sqrt(err / std::max(ref, 1e-30));
    }
    std::printf("gemv  %-8s M=%d K=%d rows_per_x=%d slices=%d rel_err=%.2e\n",
                t.name, M, K, rows_per_x, slices, e);
    ok = e < 1e-5 && ok;
  }
  (void)hipFree(dw);
  (void)hipFree(dx);
  (void)hipFree(dy);
  return ok;
}

/* Multi-token launches (plain, grouped, pair, SwiGLU) against one launch
 * per token: every token must match bit for bit. */
bool GemvTokensCase(const TypeCase& t, int M, int K, int rows_per_x, int n,
                    std::mt19937& rng) {
  const auto w =
      RandomBlocks(t, static_cast<std::size_t>(M) * K / t.block_values, rng);
  const auto w2 =
      RandomBlocks(t, static_cast<std::size_t>(M) * K / t.block_values, rng);
  const int x_groups = rows_per_x ? M / rows_per_x : 1;
  const std::size_t x_stride = static_cast<std::size_t>(x_groups) * K + 256;
  std::normal_distribution<float> normal;
  std::vector<float> x(x_stride * n);
  for (auto& v : x)
    v = normal(rng);
  auto* dw = Device(w);
  auto* dw2 = Device(w2);
  auto* dx = Device(x);
  float *batched = nullptr, *single = nullptr, *batched2 = nullptr,
        *single2 = nullptr;
  const std::size_t out = static_cast<std::size_t>(M) * n;
  (void)Alloc(&batched, sizeof(float) * out);
  (void)Alloc(&single, sizeof(float) * out);
  (void)Alloc(&batched2, sizeof(float) * out);
  (void)Alloc(&single2, sizeof(float) * out);
  bool ok = true;
  const auto same = [&](const float* a, const float* b) {
    const auto ha = Host(a, out);
    const auto hb = Host(b, out);
    return std::memcmp(ha.data(), hb.data(), out * sizeof(float)) == 0;
  };
  for (const int slices : {1, 2, 4, 8}) {
    bool launched = ds41_v41_gemv(t.type, dw, dx, batched, M, K, rows_per_x,
                                  slices, n, x_stride, M) == 0;
    for (int c = 0; c < n && launched; ++c)
      launched = ds41_v41_gemv(t.type, dw, dx + c * x_stride, single + c * M, M,
                               K, rows_per_x, slices, 1, x_stride, M) == 0;
    const bool plain = launched && same(batched, single);
    bool fused = true;
    if (rows_per_x == 0) {
      /* Pair and SwiGLU take contiguous tokens of K floats. */
      bool pair_ok = ds41_v41_gemv_pair(t.type, dw, batched, M, dw2, batched2,
                                        M, dx, K, slices, n) == 0;
      for (int c = 0; c < n && pair_ok; ++c)
        pair_ok = ds41_v41_gemv_pair(t.type, dw, single + c * M, M, dw2,
                                     single2 + c * M, M, dx + c * K, K, slices,
                                     1) == 0;
      fused = pair_ok && same(batched, single) && same(batched2, single2);
      bool swiglu_ok = ds41_v41_gemv_swiglu(t.type, dw, dw2, dx, batched, M, K,
                                            10.0f, slices, n) == 0;
      for (int c = 0; c < n && swiglu_ok; ++c)
        swiglu_ok =
            ds41_v41_gemv_swiglu(t.type, dw, dw2, dx + c * K, single + c * M, M,
                                 K, 10.0f, slices, 1) == 0;
      fused = fused && swiglu_ok && same(batched, single);
    }
    std::printf(
        "gemv tokens %-8s M=%d K=%d rows_per_x=%d n=%d slices=%d plain=%s "
        "pair/swiglu=%s\n",
        t.name, M, K, rows_per_x, n, slices, plain ? "exact" : "DIFF",
        rows_per_x ? "-" : (fused ? "exact" : "DIFF"));
    ok = ok && plain && fused;
  }
  (void)hipFree(dw);
  (void)hipFree(dw2);
  (void)hipFree(dx);
  (void)hipFree(batched);
  (void)hipFree(single);
  (void)hipFree(batched2);
  (void)hipFree(single2);
  return ok;
}

/* `groups` matvecs in one launch against one matvec per group. */
bool GroupedCase(const TypeCase& t, int M, int N, int K, int groups,
                 std::mt19937& rng) {
  const auto w = RandomBlocks(
      t, static_cast<std::size_t>(groups) * M * K / t.block_values, rng);
  std::normal_distribution<float> normal;
  std::vector<float> x(static_cast<std::size_t>(N) * groups * K);
  for (auto& v : x)
    v = normal(rng);
  auto* dw = Device(w);
  auto* dx = Device(x);
  const std::size_t n_out = static_cast<std::size_t>(N) * groups * M;
  float *grouped = nullptr, *single = nullptr;
  (void)Alloc(&grouped, sizeof(float) * n_out);
  (void)Alloc(&single, sizeof(float) * n_out);
  bool ok = ds41_mmq_grouped_vec_typed(t.type, dw, dx, grouped, M, N, K, groups,
                                       0) == 0;
  const std::size_t group_bytes =
      static_cast<std::size_t>(M) * K / t.block_values * t.block_bytes;
  for (int col = 0; col < N && ok; ++col)
    for (int g = 0; g < groups && ok; ++g)
      ok = ds41_mmq_dense_vec_typed(
               t.type, reinterpret_cast<const uint8_t*>(dw) + g * group_bytes,
               dx + (static_cast<std::size_t>(col) * groups + g) * K,
               single + (static_cast<std::size_t>(col) * groups + g) * M, M, 1,
               K, 0) == 0;
  // Multi-column launches may pick a different row tiling than N = 1, so
  // only rounding may differ.
  const double e =
      ok ? RelativeError(Host(grouped, n_out), Host(single, n_out)) : INFINITY;
  std::printf("group %-8s M=%d N=%d K=%d groups=%d rel_err=%.2e\n", t.name, M,
              N, K, groups, e);
  (void)hipFree(dw);
  (void)hipFree(dx);
  (void)hipFree(grouped);
  (void)hipFree(single);
  return e < 1e-5;
}

/* Several tokens' slots in one expert launch (slot s reads token s / 6)
 * against one launch per token, plain and fused SwiGLU: bit for bit. */
bool ExpertTokensCase(const TypeCase& t, int M, int K, int n,
                      std::mt19937& rng) {
  constexpr int kExperts = 24;
  constexpr int kSlots = 6;
  const std::size_t expert_bytes =
      static_cast<std::size_t>(M) * K / t.block_values * t.block_bytes;
  const auto wg = RandomBlocks(
      t, static_cast<std::size_t>(kExperts) * M * K / t.block_values, rng);
  const auto wu = RandomBlocks(
      t, static_cast<std::size_t>(kExperts) * M * K / t.block_values, rng);
  std::normal_distribution<float> normal;
  std::uniform_int_distribution<int32_t> pick(0, kExperts - 1);
  std::vector<float> x(static_cast<std::size_t>(n) * K);
  for (auto& v : x)
    v = normal(rng);
  /* Distinct experts per token, as top-k routing selects them. */
  std::vector<int32_t> ids(static_cast<std::size_t>(n) * kSlots);
  std::vector<float> route(ids.size());
  std::vector<int32_t> experts(kExperts);
  for (int c = 0; c < n; ++c) {
    for (int e = 0; e < kExperts; ++e)
      experts[(std::size_t)e] = e;
    std::shuffle(experts.begin(), experts.end(), rng);
    for (int j = 0; j < kSlots; ++j)
      ids[(std::size_t)c * kSlots + j] = experts[(std::size_t)j];
  }
  for (auto& r : route)
    r = std::fabs(normal(rng));
  (void)pick;
  auto* dg = Device(wg);
  auto* du = Device(wu);
  auto* dx = Device(x);
  auto* dids = Device(ids);
  auto* droute = Device(route);
  const std::size_t n_out = static_cast<std::size_t>(M) * ids.size();
  float *batched = nullptr, *single = nullptr;
  (void)Alloc(&batched, sizeof(float) * n_out);
  (void)Alloc(&single, sizeof(float) * n_out);
  const auto same = [&] {
    const auto a = Host(batched, n_out);
    const auto b = Host(single, n_out);
    return std::memcmp(a.data(), b.data(), n_out * sizeof(float)) == 0;
  };
  bool ok = ds41_v41_gemv_experts(t.type, dg, expert_bytes, dids,
                                  (uint32_t)ids.size(), dx, K, kSlots, batched,
                                  M, K) == 0;
  for (int c = 0; ok && c < n; ++c)
    ok = ds41_v41_gemv_experts(t.type, dg, expert_bytes, dids + c * kSlots,
                               kSlots, dx + c * K, 0, 1,
                               single + (std::size_t)c * kSlots * M, M, K) == 0;
  const bool plain = ok && same();
  bool fused = true;
  if (t.type == 19 || t.type == 29 || t.type == 16 || t.type == 22 ||
      t.type == 18) {
    ok = ds41_v41_gemv_experts_swiglu(t.type, dg, du, expert_bytes, dids,
                                      (uint32_t)ids.size(), dx, K, kSlots,
                                      droute, 10.0f, batched, M, K) == 0;
    for (int c = 0; ok && c < n; ++c)
      ok = ds41_v41_gemv_experts_swiglu(
               t.type, dg, du, expert_bytes, dids + c * kSlots, kSlots,
               dx + c * K, 0, 1, droute + c * kSlots, 10.0f,
               single + (std::size_t)c * kSlots * M, M, K) == 0;
    fused = ok && same();
  }
  /* The grouped launch (each expert decoded once for its slots) against the
   * per-slot launch, with duplicated experts across tokens and a dropped slot.
   */
  for (int c = 1; c < n; ++c) {
    for (int j = 0; j < kSlots; ++j)
      if (ids[(std::size_t)c * kSlots + j] == ids[0])
        ids[(std::size_t)c * kSlots + j] = ids[(std::size_t)c * kSlots];
    ids[(std::size_t)c * kSlots] = ids[0];
  }
  ids[1] = -1;
  auto* dgids = Device(ids);
  int32_t* dplan = nullptr;
  (void)Alloc(&dplan, sizeof(int32_t) * DS41_V41_EXPERT_PLAN_INTS(
                                            DS41_V41_EXPERT_PLAN_SLOTS));
  const uint32_t slots = (uint32_t)ids.size();
  ok = ds41_v41_expert_plan(dgids, slots, dplan) == 0 &&
       ds41_v41_gemv_experts_grouped(t.type, dg, nullptr, nullptr, 0.0f,
                                     expert_bytes, dplan, slots, n, dx, K,
                                     kSlots, batched, M, K) == 0 &&
       ds41_v41_gemv_experts(t.type, dg, expert_bytes, dgids, slots, dx, K,
                             kSlots, single, M, K) == 0;
  const bool grouped = ok && same();
  ok = ds41_v41_gemv_experts_grouped(t.type, dg, du, droute, 10.0f,
                                     expert_bytes, dplan, slots, n, dx, K,
                                     kSlots, batched, M, K) == 0 &&
       ds41_v41_gemv_experts_swiglu(t.type, dg, du, expert_bytes, dgids, slots,
                                    dx, K, kSlots, droute, 10.0f, single, M,
                                    K) == 0;
  const bool grouped_swiglu = ok && same();
  /* One input row per slot, as for the down projection. */
  std::vector<float> xs(static_cast<std::size_t>(slots) * K);
  for (auto& v : xs)
    v = normal(rng);
  auto* dxs = Device(xs);
  ok = ds41_v41_gemv_experts_grouped(t.type, dg, nullptr, nullptr, 0.0f,
                                     expert_bytes, dplan, slots, n, dxs, K, 1,
                                     batched, M, K) == 0 &&
       ds41_v41_gemv_experts(t.type, dg, expert_bytes, dgids, slots, dxs, K, 1,
                             single, M, K) == 0;
  const bool grouped_slots = ok && same();
  (void)hipFree(dxs);
  (void)hipFree(dgids);
  (void)hipFree(dplan);
  std::printf(
      "experts tokens %-8s M=%d K=%d n=%d plain=%s swiglu=%s grouped=%s "
      "grouped swiglu=%s grouped per-slot=%s\n",
      t.name, M, K, n, plain ? "exact" : "DIFF", fused ? "exact" : "DIFF",
      grouped ? "exact" : "DIFF", grouped_swiglu ? "exact" : "DIFF",
      grouped_slots ? "exact" : "DIFF");
  fused = fused && grouped && grouped_swiglu && grouped_slots;
  (void)hipFree(dg);
  (void)hipFree(du);
  (void)hipFree(dx);
  (void)hipFree(dids);
  (void)hipFree(droute);
  (void)hipFree(batched);
  (void)hipFree(single);
  return plain && fused;
}

/* Routed-expert GEMV against the ggml matvec (Q8_1 activations, so the
 * agreement is at that rounding, ~5e-3): one shared input (gate/up) or one
 * input per slot (down), with a dropped slot (id -1) that must write 0. */
bool ExpertGemvCase(const TypeCase& t, int M, int K, bool per_slot,
                    std::mt19937& rng) {
  constexpr int kExperts = 24;
  constexpr int kSlots = 6;
  const std::size_t expert_bytes =
      static_cast<std::size_t>(M) * K / t.block_values * t.block_bytes;
  const auto w = RandomBlocks(
      t, static_cast<std::size_t>(kExperts) * M * K / t.block_values, rng);
  std::normal_distribution<float> normal;
  std::vector<float> x(static_cast<std::size_t>(per_slot ? kSlots : 1) * K);
  for (auto& v : x)
    v = normal(rng);
  const std::vector<int32_t> ids = {3, 17, 0, 23, -1, 9};
  std::vector<int32_t> live = ids;
  live[4] = 0;
  auto* dw = Device(w);
  auto* dx = Device(x);
  auto* dids = Device(ids);
  auto* dlive = Device(live);
  const std::size_t n_out = static_cast<std::size_t>(M) * kSlots;
  float *got = nullptr, *want = nullptr;
  (void)Alloc(&got, sizeof(float) * n_out);
  (void)Alloc(&want, sizeof(float) * n_out);
  bool ok = ds41_v41_gemv_experts(t.type, dw, expert_bytes, dids, kSlots, dx,
                                  per_slot ? K : 0, 1, got, M, K) == 0;
  ok =
      ok && (per_slot ? ds41_mmq_moe_vec_typed(t.type, dw, dx, dlive, want, M,
                                               K, kSlots, kExperts, 1, 0)
                      : ds41_mmq_moe_vec_typed(t.type, dw, dx, dlive, want, M,
                                               K, 1, kExperts, kSlots, 0)) == 0;
  std::vector<float> g = ok ? Host(got, n_out) : std::vector<float>();
  std::vector<float> r = ok ? Host(want, n_out) : std::vector<float>();
  bool dropped_zero = ok;
  for (int i = 0; ok && i < M; ++i) {
    dropped_zero = dropped_zero && g[4 * M + i] == 0.0f;
    g[4 * M + i] = r[4 * M + i] = 0.0f;
  }
  const double e = ok ? RelativeError(g, r) : INFINITY;
  std::printf("experts %-8s M=%d K=%d per_slot=%d rel_err=%.2e dropped=%s\n",
              t.name, M, K, per_slot, e, dropped_zero ? "0" : "NONZERO");
  (void)hipFree(dw);
  (void)hipFree(dx);
  (void)hipFree(dids);
  (void)hipFree(dlive);
  (void)hipFree(got);
  (void)hipFree(want);
  return e < 2e-2 && dropped_zero;
}

// The FP32 expert GEMV against the specification's dequantized products in
// double precision, directly and through the streamed store's pointer
// table (which must match bit for bit).
bool ExpertHostCase(const TypeCase& t, int M, int K, bool per_slot,
                    std::mt19937& rng) {
  constexpr int kExperts = 12;
  constexpr int kSlots = 6;
  const std::size_t expert_bytes =
      static_cast<std::size_t>(M) * K / t.block_values * t.block_bytes;
  const auto w = RandomBlocks(
      t, static_cast<std::size_t>(kExperts) * M * K / t.block_values, rng);
  std::normal_distribution<float> normal;
  std::vector<float> x(static_cast<std::size_t>(per_slot ? kSlots : 1) * K);
  for (auto& v : x)
    v = normal(rng);
  const std::vector<int32_t> ids = {3, 11, 0, 7, -1, 5};
  std::vector<float> slot_x(static_cast<std::size_t>(kSlots) * K);
  for (int s = 0; s < kSlots; ++s)
    std::copy_n(x.begin() + (per_slot ? static_cast<std::size_t>(s) * K : 0), K,
                slot_x.begin() + static_cast<std::size_t>(s) * K);
  const auto want = HostProducts(t, w, ids, slot_x, M, K);
  std::vector<const void*> table_host(kExperts);
  auto* dw = Device(w);
  for (int e = 0; e < kExperts; ++e)
    table_host[e] = reinterpret_cast<const uint8_t*>(dw) + e * expert_bytes;
  auto* dtable = Device(table_host);
  auto* dx = Device(x);
  auto* dids = Device(ids);
  const std::size_t n_out = static_cast<std::size_t>(M) * kSlots;
  float *got = nullptr, *got_table = nullptr;
  (void)Alloc(&got, sizeof(float) * n_out);
  (void)Alloc(&got_table, sizeof(float) * n_out);
  bool ok = !want.empty() &&
            ds41_v41_gemv_experts(t.type, dw, expert_bytes, dids, kSlots, dx,
                                  per_slot ? K : 0, 1, got, M, K) == 0 &&
            ds41_v41_gemv_experts(t.type, dw, expert_bytes, dids, kSlots, dx,
                                  per_slot ? K : 0, 1, got_table, M, K,
                                  reinterpret_cast<const void* const*>(dtable),
                                  1) == 0;
  const auto g = ok ? Host(got, n_out) : std::vector<float>();
  const auto gt = ok ? Host(got_table, n_out) : std::vector<float>();
  const double e = ok ? RelativeError(g, want) : INFINITY;
  const bool table_same =
      ok && std::memcmp(g.data(), gt.data(), n_out * sizeof(float)) == 0;
  std::printf("experts host %-8s M=%d K=%d per_slot=%d rel_err=%.2e table=%s\n",
              t.name, M, K, per_slot, e, table_same ? "same" : "DIFFERENT");
  for (void* p : {static_cast<void*>(dw), static_cast<void*>(dtable),
                  static_cast<void*>(dx), static_cast<void*>(dids),
                  static_cast<void*>(got), static_cast<void*>(got_table)})
    (void)hipFree(p);
  return e < 1e-5 && table_same;
}

/* Fused gate/up SwiGLU (dense GEMV for Q5_K/Q8_0, routed experts for the IQ
 * types) against the two unfused matvecs and a host SwiGLU. */
bool SwigluCase(const TypeCase& t, int M, int K, std::mt19937& rng) {
  constexpr int kExperts = 8;
  constexpr int kSlots = 6;
  constexpr float kLimit = 7.0f;
  const bool experts =
      t.type != 8 && t.type != 13 && t.type != 12 && t.type != 14;
  const int matrices = experts ? kExperts : 1;
  const int slots = experts ? kSlots : 1;
  const std::size_t expert_bytes =
      static_cast<std::size_t>(M) * K / t.block_values * t.block_bytes;
  const std::size_t blocks =
      static_cast<std::size_t>(matrices) * M * K / t.block_values;
  const auto gate = RandomBlocks(t, blocks, rng);
  const auto up = RandomBlocks(t, blocks, rng);
  std::normal_distribution<float> normal;
  std::vector<float> x(K), route(slots);
  for (auto& v : x)
    v = normal(rng);
  for (auto& v : route)
    v = 1.0f + 0.1f * normal(rng);
  const std::vector<int32_t> ids = {5, 1, -1, 7, 0, 2};
  auto* dg = Device(gate);
  auto* du = Device(up);
  auto* dx = Device(x);
  auto* dids = Device(ids);
  auto* droute = Device(route);
  const std::size_t n_out = static_cast<std::size_t>(M) * slots;
  float *g = nullptr, *u = nullptr, *y = nullptr;
  (void)Alloc(&g, sizeof(float) * n_out);
  (void)Alloc(&u, sizeof(float) * n_out);
  (void)Alloc(&y, sizeof(float) * n_out);
  bool ok;
  if (experts) {
    ok = ds41_v41_gemv_experts(t.type, dg, expert_bytes, dids, slots, dx, 0, 1,
                               g, M, K) == 0 &&
         ds41_v41_gemv_experts(t.type, du, expert_bytes, dids, slots, dx, 0, 1,
                               u, M, K) == 0 &&
         ds41_v41_gemv_experts_swiglu(t.type, dg, du, expert_bytes, dids, slots,
                                      dx, 0, 1, droute, kLimit, y, M, K) == 0;
  } else {
    ok = ds41_v41_gemv(t.type, dg, dx, g, M, K, 0, 4, 1, K, M) == 0 &&
         ds41_v41_gemv(t.type, du, dx, u, M, K, 0, 4, 1, K, M) == 0 &&
         ds41_v41_gemv_swiglu(t.type, dg, du, dx, y, M, K, kLimit, 4, 1) == 0;
  }
  double e = INFINITY;
  if (ok) {
    const auto hg = Host(g, n_out);
    const auto hu = Host(u, n_out);
    const auto got = Host(y, n_out);
    std::vector<float> want(n_out);
    for (std::size_t i = 0; i < n_out; ++i) {
      const float gv = std::min(hg[i], kLimit);
      const float uv = std::min(std::max(hu[i], -kLimit), kLimit);
      const float h = gv / (1.0f + std::exp(-gv)) * uv;
      want[i] = experts ? route[i / M] * h : h;
    }
    e = RelativeError(got, want);
  }
  std::printf("swiglu %-8s M=%d K=%d rel_err=%.2e\n", t.name, M, K, e);
  for (void* p :
       {static_cast<void*>(dg), static_cast<void*>(du), static_cast<void*>(dx),
        static_cast<void*>(dids), static_cast<void*>(droute),
        static_cast<void*>(g), static_cast<void*>(u), static_cast<void*>(y)})
    (void)hipFree(p);
  return e < 1e-6;
}

/* The FP16 matrix-core dense kernel against the FP32-activation GEMV per
 * token, over `groups` matrices with their own input columns. */
// A chained launch against the two launches it replaces: o_a into o_b
// (grouped inputs) and gate/up SwiGLU into down, bit for bit. Three rounds
// reuse the chain's states.
bool ChainCase(const TypeCase& t, int MA, int KA, int rows_per_x, int MB,
               bool swiglu, int slices_b, std::mt19937& rng) {
  constexpr float kLimit = 7.0f;
  const std::size_t groups = rows_per_x ? MA / rows_per_x : 1;
  const auto wa =
      RandomBlocks(t, static_cast<std::size_t>(MA) * KA / t.block_values, rng);
  const auto wu =
      RandomBlocks(t, static_cast<std::size_t>(MA) * KA / t.block_values, rng);
  const auto wb =
      RandomBlocks(t, static_cast<std::size_t>(MB) * MA / t.block_values, rng);
  std::normal_distribution<float> normal;
  auto* da = Device(wa);
  auto* du = Device(wu);
  auto* db = Device(wb);
  float *y1 = nullptr, *y2 = nullptr, *c1 = nullptr, *c2 = nullptr;
  (void)Alloc(&y1, sizeof(float) * MA);
  (void)Alloc(&y2, sizeof(float) * MB);
  (void)Alloc(&c1, sizeof(float) * MA);
  (void)Alloc(&c2, sizeof(float) * MB);
  bool ok = true;
  for (int round = 0; round < 3 && ok; ++round) {
    std::vector<float> x(groups * KA);
    for (auto& v : x)
      v = normal(rng);
    auto* dx = Device(x);
    const int first =
        swiglu
            ? ds41_v41_gemv_swiglu(t.type, da, du, dx, y1, MA, KA, kLimit, 8, 1)
            : ds41_v41_gemv(t.type, da, dx, y1, MA, KA, rows_per_x, 8, 1,
                            static_cast<uint32_t>(groups * KA), MA);
    ok = first == 0 &&
         ds41_v41_gemv(t.type, db, y1, y2, MB, MA, 0, slices_b, 1, MA, MB) ==
             0 &&
         ds41_v41_gemv_chain(t.type, da, swiglu ? du : nullptr, kLimit, dx, c1,
                             MA, KA, rows_per_x, 8, db, c2, MB, slices_b) == 0;
    if (ok) {
      const auto want1 = Host(y1, MA), want2 = Host(y2, MB);
      const auto got1 = Host(c1, MA), got2 = Host(c2, MB);
      ok = std::memcmp(want1.data(), got1.data(), sizeof(float) * MA) == 0 &&
           std::memcmp(want2.data(), got2.data(), sizeof(float) * MB) == 0 &&
           std::isfinite(got2[0]);
    }
    (void)hipFree(dx);
  }
  std::printf("chain %-8s %s MA=%d KA=%d MB=%d %s\n", t.name,
              swiglu ? "swiglu" : "plain", MA, KA, MB,
              ok ? "identical" : "DIFFERENT");
  for (void* p :
       {static_cast<void*>(da), static_cast<void*>(du), static_cast<void*>(db),
        static_cast<void*>(y1), static_cast<void*>(y2), static_cast<void*>(c1),
        static_cast<void*>(c2)})
    (void)hipFree(p);
  return ok;
}

// A chain that reads the previous chain's output, launched without a barrier
// between them, against the ordered pair. Every round has its own input: a row
// read before it was stored would be the last round's.
bool OverlappedChainCase(const TypeCase& t, int slices_b, std::mt19937& rng) {
  constexpr int kIn = 1024, kMid = 5120, kFf = 2304, kRounds = 300;
  constexpr float kLimit = 7.0f;
  const auto weights = [&](int m, int k) {
    return Device(
        RandomBlocks(t, static_cast<std::size_t>(m) * k / t.block_values, rng));
  };
  auto *a1 = weights(kIn, kIn), *b1 = weights(kMid, kIn);
  auto *gate = weights(kFf, kMid), *up = weights(kFf, kMid),
       *down = weights(kMid, kFf);
  std::vector<float> x(static_cast<std::size_t>(kRounds) * kIn);
  std::normal_distribution<float> normal;
  for (auto& v : x)
    v = normal(rng);
  auto* dx = Device(x);
  const std::size_t total = static_cast<std::size_t>(kRounds) * kMid;
  float *y1 = nullptr, *y2 = nullptr, *y3 = nullptr, *want = nullptr,
        *got = nullptr;
  ds41_v41_ticket ticket{};
  bool ok = Alloc(&y1, sizeof(float) * kIn) == hipSuccess &&
            Alloc(&y2, sizeof(float) * kMid) == hipSuccess &&
            Alloc(&y3, sizeof(float) * kFf) == hipSuccess &&
            Alloc(&want, sizeof(float) * total) == hipSuccess &&
            Alloc(&got, sizeof(float) * total) == hipSuccess &&
            hipMalloc(&ticket.done, sizeof(uint32_t)) == hipSuccess &&
            hipMemset(ticket.done, 0, sizeof(uint32_t)) == hipSuccess;
  for (const bool overlapped : {false, true})
    for (int r = 0; r < kRounds && ok; ++r) {
      ok = ds41_v41_gemv_chain(t.type, a1, nullptr, 0.0f, dx + r * kIn, y1, kIn,
                               kIn, 0, 8, b1, y2, kMid, 8,
                               overlapped ? &ticket : nullptr) == 0;
      const ds41_v41_ticket after = ticket;
      ok = ok &&
           ds41_v41_gemv_chain(
               t.type, gate, up, kLimit, y2, y3, kFf, kMid, 0, 8, down,
               (overlapped ? got : want) + static_cast<std::size_t>(r) * kMid,
               kMid, slices_b, nullptr, overlapped ? &after : nullptr) == 0;
    }
  int wrong = 0;
  if (ok) {
    const auto w = Host(want, total), g = Host(got, total);
    for (int r = 0; r < kRounds; ++r)
      wrong += std::memcmp(&w[static_cast<std::size_t>(r) * kMid],
                           &g[static_cast<std::size_t>(r) * kMid],
                           sizeof(float) * kMid) != 0;
    ok = wrong == 0 && std::isfinite(g[0]);
  }
  std::printf("overlapped chains %-8s %d rounds, %d differ: %s\n", t.name,
              kRounds, wrong, ok ? "identical" : "DIFFERENT");
  for (void* p : {static_cast<void*>(a1), static_cast<void*>(b1),
                  static_cast<void*>(gate), static_cast<void*>(up),
                  static_cast<void*>(down), static_cast<void*>(dx),
                  static_cast<void*>(y1), static_cast<void*>(y2),
                  static_cast<void*>(y3), static_cast<void*>(want),
                  static_cast<void*>(got), static_cast<void*>(ticket.done)})
    (void)hipFree(p);
  return ok;
}

/* Matvecs of several tokens beside each other, each with an area of its own,
 * and one behind them that reads what they wrote, against the same matvecs one
 * after the other. */
bool BesideCase(const TypeCase& t, int tokens, std::mt19937& rng) {
  constexpr int kBeside = DS41_V41_GEMV_AREAS - 1, kRounds = 40;
  constexpr int kIn = 1024, kOut = 512;
  const auto weights = [&](int m, int k) {
    return Device(
        RandomBlocks(t, static_cast<std::size_t>(m) * k / t.block_values, rng));
  };
  std::normal_distribution<float> normal;
  std::vector<float> x(static_cast<std::size_t>(tokens) * kIn);
  for (auto& v : x)
    v = normal(rng);
  float* dx = Device(x);
  uint8_t *first = weights(kIn, kIn), *w[kBeside] = {};
  float *mid = nullptr, *y[2] = {};
  const std::size_t total = static_cast<std::size_t>(kBeside) * tokens * kOut;
  ds41_v41_ticket ticket{};
  bool ok = dx && first &&
            Alloc(&mid, sizeof(float) * tokens * kIn) == hipSuccess &&
            Alloc(&y[0], sizeof(float) * total) == hipSuccess &&
            Alloc(&y[1], sizeof(float) * total) == hipSuccess &&
            Alloc(&ticket.done, sizeof(uint32_t)) == hipSuccess &&
            hipMemset(ticket.done, 0, sizeof(uint32_t)) == hipSuccess;
  for (auto& matrix : w)
    ok = (matrix = weights(kOut, kIn)) && ok;
  int wrong = 0;
  for (int round = 0; ok && round < kRounds; ++round) {
    for (const bool beside : {false, true}) {
      // The last round's inputs are gone before the matvecs read this one's.
      ok = ok &&
           hipMemset(mid, round, sizeof(float) * tokens * kIn) == hipSuccess &&
           ds41_v41_gemv(t.type, first, dx, mid, kIn, kIn, 0, 8, tokens, kIn,
                         kIn, nullptr, beside ? &ticket : nullptr) == 0;
      const ds41_v41_ticket after = ticket;
      for (int b = 0; ok && b < kBeside; ++b)
        ok = ds41_v41_gemv(
                 t.type, w[b], mid,
                 y[beside] + static_cast<std::size_t>(b) * tokens * kOut, kOut,
                 kIn, 0, 8, tokens, kIn, kOut, beside ? &after : nullptr,
                 beside ? &ticket : nullptr, beside ? b + 1 : 0) == 0;
    }
    if (ok) {
      const auto want = Host(y[0], total), got = Host(y[1], total);
      wrong += std::memcmp(want.data(), got.data(), sizeof(float) * total) != 0;
    }
  }
  uint32_t counted = 0;
  ok = ok && wrong == 0 &&
       hipMemcpy(&counted, ticket.done, sizeof(counted),
                 hipMemcpyDeviceToHost) == hipSuccess &&
       counted == ticket.count;
  std::printf("%d matvecs beside each other %-6s n=%d: %d rounds differ: %s\n",
              kBeside, t.name, tokens, wrong, ok ? "identical" : "DIFFERENT");
  for (auto* matrix : w)
    (void)hipFree(matrix);
  for (void* p : {static_cast<void*>(dx), static_cast<void*>(first),
                  static_cast<void*>(mid), static_cast<void*>(y[0]),
                  static_cast<void*>(y[1]), static_cast<void*>(ticket.done)})
    (void)hipFree(p);
  return ok;
}

bool DenseF16Case(const TypeCase& t, int M, int N, int K, int groups,
                  std::mt19937& rng) {
  const auto w = RandomBlocks(
      t, static_cast<std::size_t>(groups) * M * K / t.block_values, rng);
  std::normal_distribution<float> normal;
  std::vector<float> x(static_cast<std::size_t>(N) * groups * K);
  for (auto& v : x)
    v = normal(rng);
  auto* dw = Device(w);
  auto* dx = Device(x);
  const std::size_t n_out = static_cast<std::size_t>(N) * groups * M;
  float *got = nullptr, *want = nullptr;
  (void)Alloc(&got, sizeof(float) * n_out);
  (void)Alloc(&want, sizeof(float) * n_out);
  const std::size_t matrix_bytes =
      static_cast<std::size_t>(M) * K / t.block_values * t.block_bytes;
  bool ok = ds41_v41_dense_f16(t.type, dw, dx, got, M, N, K, groups, 0) == 0;
  /* FP16 activations (rounded as the staging rounds them) and FP16 outputs
   * reproduce the FP32 launch bit for bit. */
  bool same = ok;
  if (ok) {
    uint16_t *x16 = nullptr, *y16 = nullptr;
    float* y = nullptr;
    (void)Alloc(&x16, sizeof(uint16_t) * x.size());
    (void)Alloc(&y16, sizeof(uint16_t) * n_out);
    (void)Alloc(&y, sizeof(float) * n_out);
    const auto ref = Host(got, n_out);
    std::vector<uint16_t> ref16(n_out);
    for (std::size_t i = 0; i < n_out; ++i)
      ref16[i] = std::bit_cast<uint16_t>(static_cast<_Float16>(ref[i]));
    const auto half_out = [&]() {
      std::vector<uint16_t> h(n_out);
      (void)hipMemcpy(h.data(), y16, h.size() * sizeof(uint16_t),
                      hipMemcpyDeviceToHost);
      return h == ref16;
    };
    same = ds41_v41_to_half(dx, x16, x.size()) == 0 &&
           ds41_v41_dense_f16(t.type, dw, x16, y, M, N, K, groups,
                              DS41_V41_DENSE_X_HALF) == 0 &&
           Host(y, n_out) == ref &&
           ds41_v41_dense_f16(t.type, dw, dx, y16, M, N, K, groups,
                              DS41_V41_DENSE_OUT_HALF) == 0 &&
           half_out() &&
           ds41_v41_dense_f16(
               t.type, dw, x16, y16, M, N, K, groups,
               DS41_V41_DENSE_X_HALF | DS41_V41_DENSE_OUT_HALF) == 0 &&
           half_out();
    /* Rows further apart hold the same values, and the gaps stay as they
     * were (a TP2 rank's columns of the joined rows). */
    if (same) {
      const std::size_t width = static_cast<std::size_t>(groups) * M;
      const std::size_t line = width + 256;
      std::vector<uint16_t> want_wide(N * line, 0x7B7B), wide(N * line);
      for (int row = 0; row < N; ++row)
        std::copy_n(&ref16[row * width], width, &want_wide[row * line]);
      uint16_t* yw = nullptr;
      same =
          Alloc(&yw, sizeof(uint16_t) * wide.size()) == hipSuccess &&
          hipMemset(yw, 0x7B, sizeof(uint16_t) * wide.size()) == hipSuccess &&
          ds41_v41_dense_f16(t.type, dw, x16, yw, M, N, K, groups,
                             DS41_V41_DENSE_X_HALF | DS41_V41_DENSE_OUT_HALF,
                             static_cast<uint32_t>(line)) == 0;
      (void)hipMemcpy(wide.data(), yw, wide.size() * sizeof(uint16_t),
                      hipMemcpyDeviceToHost);
      same = same && wide == want_wide;
      (void)hipFree(yw);
      /* So do activation rows further apart; what lies between is unread. */
      const std::size_t taken = static_cast<std::size_t>(groups) * K;
      const std::size_t apart = taken + DS41_V41_ROW_GAP;
      std::vector<uint16_t> packed(x.size());
      (void)hipMemcpy(packed.data(), x16, packed.size() * sizeof(uint16_t),
                      hipMemcpyDeviceToHost);
      std::vector<uint16_t> spread(N * apart, 0x7E00);
      for (int row = 0; row < N; ++row)
        std::copy_n(&packed[row * taken], taken, &spread[row * apart]);
      auto* xs = Device(spread);
      same = same &&
             ds41_v41_dense_f16(t.type, dw, xs, y, M, N, K, groups,
                                DS41_V41_DENSE_X_HALF, 0,
                                static_cast<uint32_t>(apart)) == 0 &&
             Host(y, n_out) == ref;
      (void)hipFree(xs);
    }
    /* QROPE heads: the first 448 rows of each 512 rounded as above, the
     * rope rows the floats. */
    if (same && groups == 1 && M % 512 == 0) {
      const std::size_t heads = n_out / 512;
      std::vector<uint8_t> want_mix(heads * DS41_V41_QROPE_HEAD_BYTES);
      for (std::size_t head = 0; head < heads; ++head)
        for (int d = 0; d < 512; ++d) {
          uint8_t* dst = want_mix.data() + head * DS41_V41_QROPE_HEAD_BYTES;
          if (d < 448)
            std::memcpy(dst + d * 2, &ref16[head * 512 + d], 2);
          else
            std::memcpy(dst + 896 + (d - 448) * 4, &ref[head * 512 + d], 4);
        }
      uint8_t* mix = nullptr;
      (void)Alloc(&mix, want_mix.size());
      const auto mix_out = [&]() {
        std::vector<uint8_t> got_mix(want_mix.size());
        (void)hipMemcpy(got_mix.data(), mix, got_mix.size(),
                        hipMemcpyDeviceToHost);
        return got_mix == want_mix;
      };
      same = ds41_v41_dense_f16(t.type, dw, dx, mix, M, N, K, groups,
                                DS41_V41_DENSE_OUT_QROPE) == 0 &&
             mix_out() &&
             ds41_v41_dense_f16(
                 t.type, dw, x16, mix, M, N, K, groups,
                 DS41_V41_DENSE_X_HALF | DS41_V41_DENSE_OUT_QROPE) == 0 &&
             mix_out();
      (void)hipFree(mix);
    }
    (void)hipFree(x16);
    (void)hipFree(y16);
    (void)hipFree(y);
  }
  /* The first m1 rows and the rest as a second matrix, in one launch or in
   * two, give each part's rows of the single launch bit for bit, also when
   * both parts end in a 128-row block (a TP2 rank's shared expert). */
  for (const int tail : {256, 384}) {
    if (!same || groups != 1 || M < 512)
      break;
    const int m1 = M - tail, m2 = tail;
    float *y1 = nullptr, *y2 = nullptr;
    (void)Alloc(&y1, sizeof(float) * N * m1);
    (void)Alloc(&y2, sizeof(float) * N * m2);
    const auto* w2 =
        static_cast<const uint8_t*>(static_cast<void*>(dw)) +
        static_cast<std::size_t>(m1) * K / t.block_values * t.block_bytes;
    for (const bool pair : {true, false}) {
      same =
          same &&
          (pair ? ds41_v41_dense_f16_pair(t.type, dw, y1, m1, w2, y2, m2, dx, N,
                                          K, 0) == 0
                : ds41_v41_dense_f16(t.type, dw, dx, y1, m1, N, K, 1, 0) == 0 &&
                      ds41_v41_dense_f16(t.type, w2, dx, y2, m2, N, K, 1, 0) ==
                          0);
      if (!same)
        break;
      const auto ref = Host(got, n_out),
                 a = Host(y1, static_cast<std::size_t>(N) * m1),
                 b = Host(y2, static_cast<std::size_t>(N) * m2);
      for (int token = 0; same && token < N; ++token)
        for (int r = 0; same && r < M; ++r)
          same = ref[static_cast<std::size_t>(token) * M + r] ==
                 (r < m1 ? a[static_cast<std::size_t>(token) * m1 + r]
                         : b[static_cast<std::size_t>(token) * m2 + r - m1]);
    }
    (void)hipFree(y1);
    (void)hipFree(y2);
  }
  for (int token = 0; ok && token < N; ++token)
    for (int z = 0; ok && z < groups; ++z)
      ok = ds41_v41_gemv(
               t.type,
               static_cast<const uint8_t*>(static_cast<void*>(dw)) +
                   z * matrix_bytes,
               dx + (static_cast<std::size_t>(token) * groups + z) * K,
               want + (static_cast<std::size_t>(token) * groups + z) * M, M, K,
               0, 4, 1, K, M) == 0;
  const double e =
      ok ? RelativeError(Host(got, n_out), Host(want, n_out)) : INFINITY;
  std::printf(
      "dense f16 %-8s M=%d N=%d K=%d groups=%d rel_err=%.2e fp16 io %s\n",
      t.name, M, N, K, groups, e, same ? "identical" : "DIFFERS");
  (void)hipFree(dw);
  (void)hipFree(dx);
  (void)hipFree(got);
  (void)hipFree(want);
  return e < 2e-3 && same;
}

/* A token's outputs do not depend on the tiles a launch puts it in: N tokens
 * at once (whole tiles, one widened tile, or a tile of its own for the
 * remainder) give what launches of 48 give, bit for bit. */
bool DenseWidthCase(const TypeCase& t, int N, std::mt19937& rng) {
  constexpr int M = 512, K = 1280, kStep = 48;
  const auto w =
      RandomBlocks(t, static_cast<std::size_t>(M) * K / t.block_values, rng);
  std::normal_distribution<float> normal;
  std::vector<float> x(static_cast<std::size_t>(N) * K);
  for (auto& v : x)
    v = normal(rng);
  auto* dw = Device(w);
  auto* dx = Device(x);
  uint16_t* x16 = nullptr;
  const std::size_t n_out = static_cast<std::size_t>(N) * M;
  float *whole = nullptr, *parts = nullptr;
  (void)Alloc(&x16, sizeof(uint16_t) * x.size());
  (void)Alloc(&whole, sizeof(float) * n_out);
  (void)Alloc(&parts, sizeof(float) * n_out);
  bool ok = ds41_v41_to_half(dx, x16, x.size()) == 0;
  for (const bool half : {false, true}) {
    const uint32_t io = half ? DS41_V41_DENSE_X_HALF : 0;
    const auto at = [&](int token) {
      const std::size_t first = static_cast<std::size_t>(token) * K;
      return half ? static_cast<const void*>(x16 + first) : dx + first;
    };
    ok =
        ok && ds41_v41_dense_f16(t.type, dw, at(0), whole, M, N, K, 1, io) == 0;
    for (int token = 0; ok && token < N; token += kStep)
      ok = ds41_v41_dense_f16(t.type, dw, at(token),
                              parts + static_cast<std::size_t>(token) * M, M,
                              std::min(kStep, N - token), K, 1, io) == 0;
    ok = ok && Host(whole, n_out) == Host(parts, n_out);
  }
  std::printf("dense f16 %-8s N=%d against launches of %d: %s\n", t.name, N,
              kStep, ok ? "identical" : "DIFFERS");
  for (void* p :
       {static_cast<void*>(dw), static_cast<void*>(dx), static_cast<void*>(x16),
        static_cast<void*>(whole), static_cast<void*>(parts)})
    (void)hipFree(p);
  return ok;
}

/* The FP16 matrix-core routed kernel against the FP32-activation expert
 * GEMV: the gate/up pair with its SwiGLU store (FP16 or FP32) over
 * per-token inputs, and the single projection over per-slot inputs. */
bool RoutedPlanCase(const std::vector<int32_t>& ids, uint32_t experts,
                    uint32_t tile_slots) {
  const uint32_t slots = (uint32_t)ids.size();
  const uint32_t tile_cap = slots / tile_slots + experts;
  std::vector<int32_t> want(slots + experts + 1 + tile_cap, -9);
  int32_t* bounds = want.data() + slots;
  int32_t* tiles = bounds + experts + 1;
  const uint32_t live = ds41_v41_routed_plan(
      ids.data(), slots, experts, want.data(), bounds, tiles, tile_slots);
  std::fill(tiles + live, tiles + tile_cap, -1);
  // Independently check stable grouping against a standard-library sort.
  std::vector<int32_t> sorted;
  for (uint32_t i = 0; i < slots; i++)
    if (ids[i] >= 0 && (uint32_t)ids[i] < experts)
      sorted.push_back((int32_t)i);
  std::stable_sort(sorted.begin(), sorted.end(),
                   [&](int32_t a, int32_t b) { return ids[a] < ids[b]; });
  if (!std::equal(sorted.begin(), sorted.end(), want.begin()))
    return false;
  auto* dids = Device(ids);
  std::vector<int32_t> got(want.size(), -9);
  auto* dplan = Device(got);
  bool ok = ds41_v41_routed_plan_device(
                dids, slots, experts, dplan, dplan + slots,
                dplan + slots + experts + 1, tile_slots) == 0 &&
            hipMemcpy(got.data(), dplan, got.size() * sizeof(int32_t),
                      hipMemcpyDeviceToHost) == hipSuccess &&
            got == want;
  (void)hipFree(dids);
  (void)hipFree(dplan);
  std::printf("device plan slots=%u experts=%u width=%u tiles=%u/%u %s\n",
              slots, experts, tile_slots, live, tile_cap, ok ? "PASS" : "FAIL");
  return ok;
}

bool RoutedPlanCases(std::mt19937& rng) {
  bool ok = true;
  for (uint32_t experts : {1u, 7u, 384u, 512u}) {
    for (uint32_t slots : {63u, 64u, 65u, 12003u}) {
      std::vector<int32_t> ids(slots);
      for (auto& id : ids)
        id = (int32_t)(rng() % experts);
      for (uint32_t width : {64u, 128u})
        ok = RoutedPlanCase(ids, experts, width) && ok;
    }
  }
  std::vector<int32_t> ids(12288, 3);
  ids[0] = -1;
  ids[31] = 384;
  ids.back() = -1;
  ok = RoutedPlanCase(ids, 384, 64) && ok;
  ok = RoutedPlanCase(ids, 384, 128) && ok;
  std::fill(ids.begin(), ids.end(), -1);
  return RoutedPlanCase(ids, 384, 64) && ok;
}

/* tile_slots 0 takes ds41_v41_routed_tile_slots. */
bool RoutedF16Case(const TypeCase& t, int M, int K, int n_tokens, int n_experts,
                   int used, bool pair, std::mt19937& rng,
                   uint32_t tile_slots = 0) {
  constexpr float kLimit = 7.0f;
  const std::size_t expert_bytes =
      static_cast<std::size_t>(M) * K / t.block_values * t.block_bytes;
  const std::size_t blocks =
      static_cast<std::size_t>(n_experts) * M * K / t.block_values;
  const auto gate = RandomBlocks(t, blocks, rng);
  const auto up = RandomBlocks(t, blocks, rng);
  const int rows = n_tokens * used;
  const int x_rows = pair ? n_tokens : rows;
  std::normal_distribution<float> normal;
  std::vector<float> x(static_cast<std::size_t>(x_rows) * K), route(rows);
  for (auto& v : x)
    v = normal(rng);
  for (auto& v : route)
    v = 1.0f + 0.1f * normal(rng);
  /* Distinct experts per token, as top-k routing gives. */
  std::vector<int32_t> ids(rows);
  for (int token = 0; token < n_tokens; ++token)
    for (int s = 0; s < used; ++s)
      ids[token * used + s] =
          (token % 3 + s * 7 + static_cast<int>(rng() % 2) * 31) % n_experts;
  if (tile_slots == 0)
    tile_slots = ds41_v41_routed_tile_slots(rows, n_experts);
  std::vector<int32_t> plan(rows + (n_experts + 1) + rows / 64 + n_experts);
  int32_t* bounds = plan.data() + rows;
  uint32_t n_tiles =
      ds41_v41_routed_plan(ids.data(), rows, n_experts, plan.data(), bounds,
                           bounds + n_experts + 1, tile_slots);
  /* The reference reads one FP32 input row per slot. */
  std::vector<float> xs(static_cast<std::size_t>(rows) * K);
  for (int slot = 0; slot < rows; ++slot)
    std::memcpy(&xs[static_cast<std::size_t>(slot) * K],
                &x[static_cast<std::size_t>(pair ? slot / used : slot) * K],
                K * sizeof(float));
  auto* dg = Device(gate);
  auto* du = Device(up);
  auto* dx = Device(x);
  auto* dxs = Device(xs);
  auto* dids = Device(ids);
  auto* dplan = Device(plan);
  auto* droute = Device(route);
  const std::size_t n_out = static_cast<std::size_t>(M) * rows;
  float *g = nullptr, *u = nullptr, *y = nullptr;
  uint16_t *x16 = nullptr, *y16 = nullptr;
  (void)Alloc(&g, sizeof(float) * n_out);
  (void)Alloc(&u, sizeof(float) * n_out);
  (void)Alloc(&y, sizeof(float) * n_out);
  (void)Alloc(&y16, sizeof(uint16_t) * n_out);
  (void)Alloc(&x16, sizeof(uint16_t) * x.size());
  const int32_t* dbounds = dplan + rows;
  const bool planned = ds41_v41_routed_plan_device(
                           dids, rows, n_experts, dplan, dplan + rows,
                           dplan + rows + n_experts + 1, tile_slots) == 0;
  n_tiles = (uint32_t)rows / tile_slots + (uint32_t)n_experts;
  bool ok = planned && n_tiles > 0 &&
            ds41_v41_gemv_experts(t.type, dg, expert_bytes, dids, rows, dxs, K,
                                  1, g, M, K) == 0 &&
            ds41_v41_gemv_experts(t.type, du, expert_bytes, dids, rows, dxs, K,
                                  1, u, M, K) == 0 &&
            ds41_v41_to_half(dx, x16, x.size()) == 0;
  if (pair)
    ok = ok &&
         ds41_v41_routed_f16(t.type, dg, du, expert_bytes, x16, used, dplan,
                             dbounds, dbounds + n_experts + 1, n_tiles,
                             tile_slots, droute, kLimit, y, 0, M, K) == 0 &&
         ds41_v41_routed_f16(t.type, dg, du, expert_bytes, x16, used, dplan,
                             dbounds, dbounds + n_experts + 1, n_tiles,
                             tile_slots, droute, kLimit, y16, 1, M, K) == 0;
  else
    ok = ok &&
         ds41_v41_routed_f16(t.type, dg, nullptr, expert_bytes, x16, 1, dplan,
                             dbounds, dbounds + n_experts + 1, n_tiles,
                             tile_slots, nullptr, 0.0f, y, 0, M, K) == 0;
  /* The same launch in three row ranges of the plan, with the sorted layout
   * the TP2 prefill pipelines: a gate/up pair stores plan position p at row
   * p, and a single projection reads position p's activations from row p.
   * Both must equal the unranged launch bit for bit. */
  bool ranged = ok;
  if (ok) {
    std::vector<int32_t> order(rows);
    (void)hipDeviceSynchronize();
    (void)hipMemcpy(order.data(), dplan, rows * sizeof(int32_t),
                    hipMemcpyDeviceToHost);
    const int32_t cut[] = {0, rows / 3, 2 * rows / 3, rows};
    if (pair) {
      uint16_t* ys = nullptr;
      ranged = Alloc(&ys, sizeof(uint16_t) * n_out) == hipSuccess;
      for (int i = 0; ranged && i < 3; ++i)
        ranged =
            ds41_v41_routed_f16_range(
                t.type, dg, du, expert_bytes, x16, used, dplan, dbounds,
                dbounds + n_experts + 1, n_tiles, tile_slots, droute, kLimit,
                ys, 1, M, K, nullptr, nullptr, cut[i], cut[i + 1], 1) == 0;
      if (ranged) {
        std::vector<uint16_t> full(n_out), sorted(n_out);
        (void)hipDeviceSynchronize();
        (void)hipMemcpy(full.data(), y16, n_out * sizeof(uint16_t),
                        hipMemcpyDeviceToHost);
        (void)hipMemcpy(sorted.data(), ys, n_out * sizeof(uint16_t),
                        hipMemcpyDeviceToHost);
        for (int pos = 0; ranged && pos < rows; ++pos)
          ranged = order[pos] >= 0 &&
                   std::memcmp(&sorted[static_cast<std::size_t>(pos) * M],
                               &full[static_cast<std::size_t>(order[pos]) * M],
                               M * sizeof(uint16_t)) == 0;
        /* The same rows further apart, the gaps untouched. */
        const std::size_t line = static_cast<std::size_t>(M) + 256;
        std::vector<uint16_t> want_wide(rows * line, 0x7B7B), wide(rows * line);
        for (int pos = 0; pos < rows; ++pos)
          std::copy_n(&sorted[static_cast<std::size_t>(pos) * M], M,
                      &want_wide[pos * line]);
        uint16_t* yw = nullptr;
        ranged =
            ranged &&
            Alloc(&yw, sizeof(uint16_t) * wide.size()) == hipSuccess &&
            hipMemset(yw, 0x7B, sizeof(uint16_t) * wide.size()) == hipSuccess;
        for (int i = 0; ranged && i < 3; ++i)
          ranged = ds41_v41_routed_f16_range(
                       t.type, dg, du, expert_bytes, x16, used, dplan, dbounds,
                       dbounds + n_experts + 1, n_tiles, tile_slots, droute,
                       kLimit, yw, 1, M, K, nullptr, nullptr, cut[i],
                       cut[i + 1], 1, static_cast<uint32_t>(line)) == 0;
        if (ranged) {
          (void)hipMemcpy(wide.data(), yw, wide.size() * sizeof(uint16_t),
                          hipMemcpyDeviceToHost);
          ranged = wide == want_wide;
        }
        (void)hipFree(yw);
      }
      (void)hipFree(ys);
    } else {
      std::vector<float> xo(static_cast<std::size_t>(rows) * K);
      for (int pos = 0; pos < rows; ++pos)
        std::memcpy(&xo[static_cast<std::size_t>(pos) * K],
                    &x[static_cast<std::size_t>(order[pos]) * K],
                    K * sizeof(float));
      auto* dxo = Device(xo);
      uint16_t* xo16 = nullptr;
      float* ys = nullptr;
      ranged = dxo &&
               Alloc(&xo16, sizeof(uint16_t) * xo.size()) == hipSuccess &&
               Alloc(&ys, sizeof(float) * n_out) == hipSuccess &&
               ds41_v41_to_half(dxo, xo16, xo.size()) == 0;
      for (int i = 0; ranged && i < 3; ++i)
        ranged =
            ds41_v41_routed_f16_range(
                t.type, dg, nullptr, expert_bytes, xo16, 1, dplan, dbounds,
                dbounds + n_experts + 1, n_tiles, tile_slots, nullptr, 0.0f, ys,
                0, M, K, nullptr, nullptr, cut[i], cut[i + 1], 1) == 0;
      ranged = ranged && Host(ys, n_out) == Host(y, n_out);
      for (void* q : {static_cast<void*>(dxo), static_cast<void*>(xo16),
                      static_cast<void*>(ys)})
        (void)hipFree(q);
    }
  }
  double e = INFINITY, e16 = 0.0;
  if (ok) {
    const auto hg = Host(g, n_out);
    const auto hu = Host(u, n_out);
    std::vector<float> want(n_out);
    for (std::size_t i = 0; i < n_out; ++i) {
      const float gv = std::min(hg[i], kLimit);
      const float uv = std::min(std::max(hu[i], -kLimit), kLimit);
      want[i] =
          pair ? route[i / M] * (gv / (1.0f + std::exp(-gv)) * uv) : hg[i];
    }
    e = RelativeError(Host(y, n_out), want);
    if (pair) {
      std::vector<_Float16> h(n_out);
      std::vector<float> got16(n_out);
      (void)hipMemcpy(h.data(), y16, n_out * sizeof(uint16_t),
                      hipMemcpyDeviceToHost);
      for (std::size_t i = 0; i < n_out; ++i)
        got16[i] = static_cast<float>(h[i]);
      e16 = RelativeError(got16, want);
    }
  }
  std::printf(
      "routed f16 %-8s M=%d K=%d tokens=%d experts=%d pair=%d tiles=%u "
      "rel_err=%.2e half_out_err=%.2e ranged=%s\n",
      t.name, M, K, n_tokens, n_experts, pair, n_tiles, e, e16,
      ranged ? "same" : "DIFFERENT");
  for (void* p :
       {static_cast<void*>(dg), static_cast<void*>(du), static_cast<void*>(dx),
        static_cast<void*>(dxs), static_cast<void*>(dids),
        static_cast<void*>(dplan), static_cast<void*>(droute),
        static_cast<void*>(g), static_cast<void*>(u), static_cast<void*>(y),
        static_cast<void*>(y16), static_cast<void*>(x16)})
    (void)hipFree(p);
  return e < 2e-3 && e16 < 2e-3 && ranged;
}

/* Packs MXFP4 rows; how many did not fit, or -1. */
int PackRows(const void* from, void* to, uint64_t rows, int k) {
  auto* count = Device(std::vector<uint32_t>(1));
  uint32_t misfits = 0;
  const bool ok = ds41_v41_pack_mxfp4(from, to, rows, static_cast<uint32_t>(k),
                                      count, nullptr) == 0 &&
                  hipMemcpy(&misfits, count, sizeof(misfits),
                            hipMemcpyDeviceToHost) == hipSuccess;
  (void)hipFree(count);
  return ok ? static_cast<int>(misfits) : -1;
}

/* The checksum of rows on the pair's link against its definition, and with a
 * changed bit and two exchanged words. */
bool ChecksumCase(std::mt19937& rng) {
  std::vector<uint32_t> data(300000);
  for (auto& word : data)
    word = static_cast<uint32_t>(rng());
  auto* scratch = Device(std::vector<uint64_t>(1));
  const auto sum = [&] {
    auto* rows = Device(data);
    uint64_t of_kernel = 0, by_hand = 0;
    for (std::size_t i = 0; i < data.size(); ++i)
      by_hand += data[i] * (2 * i + 1);
    const bool ok = ds41_v41_checksum(rows, data.size() * 4, scratch,
                                      &of_kernel, nullptr) == 0;
    (void)hipFree(rows);
    return ok && of_kernel == by_hand ? of_kernel : 0;
  };
  const uint64_t whole = sum();
  data[262144] ^= 1u << 31;
  const uint64_t changed = sum();
  data[262144] ^= 1u << 31;
  std::swap(data[5], data[299999]);
  const uint64_t exchanged = sum();
  (void)hipFree(scratch);
  const bool ok = whole && changed && exchanged && whole != changed &&
                  whole != exchanged && changed != exchanged;
  std::printf("rows checksum: %s\n", ok ? "ok" : "WRONG");
  return ok;
}

/* MXFP4 rows with their exponents packed (DS41_V41_MXFP4_ROWS) against the same
 * rows as MXFP4 in every kernel that takes routed experts, bit for bit. */
bool PackedRowsCase(int M, int K, int n, std::mt19937& rng) {
  constexpr int kExperts = 40, kUsed = 6;
  constexpr float kLimit = 10.0f;
  const bool pair = K > 2304;  // gate and up, over an input per token
  const uint32_t slots = static_cast<uint32_t>(n * kUsed);
  const std::size_t rows = static_cast<std::size_t>(kExperts) * M;
  const std::size_t bytes[2] = {
      static_cast<std::size_t>(M) * K / 32 * 17,
      static_cast<std::size_t>(M) * DS41_V41_MXFP4_ROW_BYTES(K)};
  const int types[2] = {39, DS41_V41_MXFP4_ROWS};
  std::normal_distribution<float> normal;
  std::vector<float> x(static_cast<std::size_t>(pair ? n : slots) * K);
  for (auto& v : x)
    v = normal(rng);
  std::vector<float> route(slots);
  for (auto& v : route)
    v = std::fabs(normal(rng));
  std::vector<int32_t> ids(slots);
  for (int c = 0; c < n; ++c)
    for (int j = 0; j < kUsed; ++j)
      ids[c * kUsed + j] = (j * 6 + static_cast<int>(rng() % 6)) % kExperts;
  if (n > 1)
    ids[1] = -1;
  void* w[2][2] = {};
  bool ok = true;
  for (int part = 0; part < 1 + pair; ++part) {
    w[0][part] = Device(RandomBlocks(kMxfp4, rows * K / 256, rng));
    ok = ok && Alloc(&w[1][part], kExperts * bytes[1]) == hipSuccess &&
         PackRows(w[0][part], w[1][part], rows, K) == 0;
  }
  auto* dx = Device(x);
  auto* dids = Device(ids);
  auto* droute = Device(route);
  const std::size_t n_out = static_cast<std::size_t>(M) * slots;
  constexpr int kWays = 4;
  float* y[2][kWays] = {};
  uint16_t* x16 = nullptr;
  int32_t *plan = nullptr, *tiles = nullptr;
  ok = Alloc(&x16, sizeof(uint16_t) * x.size()) == hipSuccess &&
       Alloc(&plan, sizeof(int32_t) * DS41_V41_EXPERT_PLAN_INTS(
                                          DS41_V41_EXPERT_PLAN_SLOTS)) ==
           hipSuccess &&
       Alloc(&tiles, sizeof(int32_t) * (2 * slots + 2 * kExperts + 1)) ==
           hipSuccess &&
       ok && ds41_v41_to_half(dx, x16, x.size()) == 0 &&
       ds41_v41_expert_plan(dids, slots, plan) == 0;
  std::string ways;
  for (int way = 0; ok && way < kWays; ++way) {
    const uint32_t tile = way == 2 ? 64 : 128;
    if (way >= 2)
      ok = ds41_v41_routed_plan_device(dids, slots, kExperts, tiles,
                                       tiles + slots,
                                       tiles + slots + kExperts + 1, tile) == 0;
    for (int i = 0; ok && i < 2; ++i) {
      ok = Alloc(&y[i][way], sizeof(float) * n_out) == hipSuccess;
      if (!ok)
        break;
      (void)hipMemsetAsync(y[i][way], 0, sizeof(float) * n_out, 0);
      const uint32_t x_slot = K, per_x = pair ? kUsed : 1;
      if (way == 0 && pair)
        ok = ds41_v41_gemv_experts_swiglu(types[i], w[i][0], w[i][1], bytes[i],
                                          dids, slots, dx, x_slot, per_x,
                                          droute, kLimit, y[i][way], M, K) == 0;
      else if (way == 0)
        ok = ds41_v41_gemv_experts(types[i], w[i][0], bytes[i], dids, slots, dx,
                                   x_slot, per_x, y[i][way], M, K) == 0;
      else if (way == 1)
        ok = ds41_v41_gemv_experts_grouped(
                 types[i], w[i][0], w[i][1], pair ? droute : nullptr,
                 pair ? kLimit : 0.0f, bytes[i], plan, slots, n, dx, x_slot,
                 per_x, y[i][way], M, K) == 0;
      else
        ok = ds41_v41_routed_f16(
                 types[i], w[i][0], w[i][1], bytes[i], x16, per_x, tiles,
                 tiles + slots, tiles + slots + kExperts + 1,
                 slots / tile + kExperts, tile, pair ? droute : nullptr,
                 pair ? kLimit : 0.0f, y[i][way], 0, M, K) == 0;
    }
    if (!ok)
      break;
    const auto a = Host(y[0][way], n_out), b = Host(y[1][way], n_out);
    const bool same =
        std::memcmp(a.data(), b.data(), n_out * sizeof(float)) == 0 &&
        std::any_of(a.begin(), a.end(), [](float v) { return v != 0.0f; }) &&
        /* The grouped launch gives each slot the ungrouped one's values. */
        (way != 1 || a == Host(y[0][0], n_out));
    ways += same ? " exact" : " DIFF";
    ok = same;
  }
  /* One row fewer takes the kernel for any shape, with the same values. */
  for (int i = 0; ok && i < 2; ++i) {
    const int fewer = M - 1;
    float* any = nullptr;
    ok = Alloc(&any, sizeof(float) * fewer * slots) == hipSuccess &&
         (pair ? ds41_v41_gemv_experts_swiglu(
                     types[i], w[i][0], w[i][1], bytes[i], dids, slots, dx, K,
                     kUsed, droute, kLimit, any, fewer, K)
               : ds41_v41_gemv_experts(types[i], w[i][0], bytes[i], dids, slots,
                                       dx, K, 1, any, fewer, K)) == 0;
    if (ok) {
      const auto a = Host(any, static_cast<std::size_t>(fewer) * slots),
                 b = Host(y[i][0], n_out);
      for (uint32_t s = 0; ok && s < slots; ++s)
        ok = std::memcmp(a.data() + static_cast<std::size_t>(s) * fewer,
                         b.data() + static_cast<std::size_t>(s) * M,
                         fewer * sizeof(float)) == 0;
    }
    ways += ok ? " any-shape" : " any-shape DIFF";
    (void)hipFree(any);
  }
  std::printf("packed rows M=%d K=%d n=%d:%s\n", M, K, n, ways.c_str());
  for (void* p : {w[0][0], w[0][1], w[1][0], w[1][1], static_cast<void*>(dx),
                  static_cast<void*>(dids), static_cast<void*>(droute),
                  static_cast<void*>(x16), static_cast<void*>(plan),
                  static_cast<void*>(tiles)})
    (void)hipFree(p);
  for (auto& type : y)
    for (float* p : type)
      (void)hipFree(p);
  return ok;
}

/* The type holds rows whose exponents span seven steps from 112 on: no others,
 * and no wider rows. */
bool PackedRowsLimitsCase() {
  constexpr int M = 3, K = 512;
  const auto held = [&](int low, int high, int k) {
    std::vector<uint8_t> w(static_cast<std::size_t>(M) * k / 32 * 17);
    for (std::size_t i = 0; i < w.size(); i += 17)
      w[i] = static_cast<uint8_t>(low);
    w[w.size() - 17] = static_cast<uint8_t>(high);
    auto* from = Device(w);
    void* to = nullptr;
    const int rc =
        Alloc(&to, w.size()) == hipSuccess ? PackRows(from, to, M, k) : -1;
    (void)hipFree(from);
    (void)hipFree(to);
    return rc;
  };
  const bool ok = held(112, 119, K) == 0 && held(127, 134, K) == 0 &&
                  held(112, 120, K) == 1 && held(111, 112, K) == M &&
                  held(128, 128, K) == M && held(120, 120, 5376) == -1;
  std::printf("packed rows limits: %s\n", ok ? "ok" : "WRONG");
  return ok;
}

/* The draft head's scores against the sketch's definition on the decoded
 * weights, and every width against its single-input columns, bit for bit. */
bool DraftHeadCase(const TypeCase& t, int M, int K, std::mt19937& rng) {
  constexpr int kMax = static_cast<int>(DS41_V41_DRAFT_HEAD_INPUTS);
  constexpr int kSuper = 256;
  const auto w =
      RandomBlocks(t, static_cast<std::size_t>(M) * K / t.block_values, rng);
  std::vector<float> values(static_cast<std::size_t>(M) * K);
  bool ok = DequantizeRow(t.type, w.data(), values.data(), M * K);
  std::normal_distribution<float> normal;
  std::vector<float> x(static_cast<std::size_t>(kMax) * K);
  for (auto& v : x)
    v = normal(rng);
  auto* dw = Device(w);
  auto* dx = Device(x);
  uint8_t* sketch = nullptr;
  float *yn = nullptr, *y1 = nullptr;
  ok = ok && dw && dx &&
       Alloc(&sketch, ds41_v41_draft_head_bytes(M, K)) == hipSuccess &&
       Alloc(&yn, static_cast<std::size_t>(M) * kMax * 4) == hipSuccess &&
       Alloc(&y1, static_cast<std::size_t>(M) * kMax * 4) == hipSuccess &&
       ds41_v41_draft_head_encode(t.type, dw, sketch, M, K) == 0;
  for (int c = 0; ok && c < kMax; ++c)
    ok =
        ds41_v41_draft_head(sketch, dx + static_cast<std::size_t>(c) * K,
                            y1 + static_cast<std::size_t>(c) * M, M, K, 1) == 0;
  const auto one =
      ok ? Host(y1, static_cast<std::size_t>(M) * kMax) : std::vector<float>{};
  double error = 0.0, size = 0.0;
  for (int c = 0; ok && c < 2; ++c)
    for (int r = 0; r < M; ++r) {
      double want = 0.0;
      for (int b = 0; b < K; b += kSuper) {
        const float* wb = &values[static_cast<std::size_t>(r) * K + b];
        const float* xb = &x[static_cast<std::size_t>(c) * K + b];
        double magnitude = 0.0, top = 0.0, dot = 0.0;
        for (int i = 0; i < kSuper; ++i) {
          magnitude += std::fabs(wb[i]) / kSuper;
          top = std::max<double>(top, std::fabs(xb[i]));
        }
        for (int i = 0; i < kSuper; ++i)
          dot += (wb[i] >= 0.0f ? 1.0 : -1.0) * std::rint(xb[i] * 7.0 / top);
        want += magnitude * top / 7.0 * dot;
      }
      error = std::max(
          error, std::fabs(want - one[static_cast<std::size_t>(c) * M + r]));
      size = std::max(size, std::fabs(want));
    }
  // FP16 scales, and inputs that round either way at a tie.
  ok = ok && error < 5e-3 * size;
  std::printf("draft head %-6s M=%d K=%d error %.2e of %.2e %s\n", t.name, M, K,
              error, size, ok ? "ok" : "FAIL");
  for (const int n : {2, 3, 5, 6, 10, 13, 20}) {
    bool same = ok && ds41_v41_draft_head(sketch, dx, yn, M, K, n) == 0;
    if (same) {
      const auto got = Host(yn, static_cast<std::size_t>(M) * n);
      same = std::memcmp(got.data(), one.data(), got.size() * 4) == 0;
    }
    std::printf("draft head %-6s M=%d K=%d n=%d %s\n", t.name, M, K, n,
                same ? "exact" : "DIFF");
    ok = same && ok;
  }
  for (void* p : {static_cast<void*>(dw), static_cast<void*>(dx),
                  static_cast<void*>(sketch), static_cast<void*>(yn),
                  static_cast<void*>(y1)})
    if (p)
      (void)hipFree(p);
  return ok;
}

/* The draft rows' selection: the draft head and the 4-bit Markov W2 screen the
 * vocabulary, alone and for two rows at once, and the exact rows decide. Two
 * rows of each input stand out, as a model's best tokens do: the screen keeps
 * the best two of 128 interleaved parts of the vocabulary, and would lose the
 * best of rows that are all alike. */
bool DraftSelectCase(const TypeCase& t, int M, int K, std::mt19937& rng) {
  const auto w =
      RandomBlocks(t, static_cast<std::size_t>(M) * K / t.block_values, rng);
  std::normal_distribution<float> normal;
  constexpr int N = 2, R = 256;
  std::vector<float> x(static_cast<std::size_t>(N) * K), mx(N * R);
  for (auto& v : x)
    v = normal(rng);
  std::vector<float> values(static_cast<std::size_t>(M) * K);
  bool ok = DequantizeRow(t.type, w.data(), values.data(), M * K);
  for (int row = 0; row < 2 * N; ++row) {
    const float* best = &values[static_cast<std::size_t>(rng() % M) * K];
    double norm = 0.0;
    for (int i = 0; i < K; ++i)
      norm += static_cast<double>(best[i]) * best[i] / K;
    for (int i = 0; i < K; ++i)
      x[static_cast<std::size_t>(row / 2) * K + i] +=
          best[i] / static_cast<float>(std::sqrt(norm));
  }
  for (auto& v : mx)
    v = normal(rng);
  std::vector<uint16_t> w2(static_cast<std::size_t>(M) * R);
  for (auto& v : w2)
    v = RandomHalf(rng);
  const auto value = [](uint16_t h) {
    _Float16 v;
    std::memcpy(&v, &h, 2);
    return static_cast<float>(v);
  };
  auto* dw = Device(w);
  auto* dx = Device(x);
  auto* dw2 = Device(w2);
  auto* dmx = Device(mx);
  auto* d_draw = Device(std::vector<uint64_t>{4194304u, 41u});
  uint8_t *sketch = nullptr, *scratch = nullptr;
  uint32_t* d_qs = nullptr;
  uint16_t* d_sc = nullptr;
  float *y_exact = nullptr, *y = nullptr, *d_next = nullptr;
  int32_t* d_tok = nullptr;
  ds41_v41_proposal* d_prop = nullptr;
  constexpr std::size_t kScratch = DS41_V41_MARKOV_RERANK_SCRATCH_BYTES;
  ok = ok && dw && dx && dw2 && dmx && d_draw &&
       Alloc(&sketch, ds41_v41_draft_head_bytes(M, K)) == hipSuccess &&
       Alloc(&scratch, N * kScratch) == hipSuccess &&
       Alloc(&d_qs, static_cast<std::size_t>(M) * 32 * 4) == hipSuccess &&
       Alloc(&d_sc, static_cast<std::size_t>(M) * 8 * 2) == hipSuccess &&
       Alloc(&y_exact, static_cast<std::size_t>(M) * N * 4) == hipSuccess &&
       Alloc(&y, static_cast<std::size_t>(M) * N * 4) == hipSuccess &&
       Alloc(&d_next, R * 4) == hipSuccess &&
       Alloc(&d_tok, sizeof(int32_t)) == hipSuccess &&
       Alloc(&d_prop, sizeof(ds41_v41_proposal)) == hipSuccess &&
       ds41_v41_draft_head_encode(t.type, dw, sketch, M, K) == 0 &&
       ds41_v41_quantize_markov_q4(dw2, d_qs, d_sc, M) == 0 &&
       ds41_v41_gemv(t.type, dw, dx, y_exact, M, K, 0, 8, N, K, M) == 0 &&
       ds41_v41_draft_head(sketch, dx, y, M, K, N) == 0;
  const auto exact = ok ? Host(y_exact, static_cast<std::size_t>(M) * N)
                        : std::vector<float>{};
  /* Selects row `row` from the candidates in scratch slot `slot`. */
  const auto select = [&](int row, int slot, int selection,
                          const uint64_t* draw, float temperature,
                          int32_t* token, ds41_v41_proposal* proposal) {
    return ds41_v41_markov_q4_finish(
               t.type, dw, dx + static_cast<std::size_t>(row) * K, K, dw2,
               dmx + row * R, selection, draw, temperature,
               scratch + slot * kScratch, d_prop, d_tok, dw2, DS41_V41_ROW_F16,
               d_next) == 0 &&
           hipDeviceSynchronize() == hipSuccess &&
           hipMemcpy(token, d_tok, 4, hipMemcpyDeviceToHost) == hipSuccess &&
           hipMemcpy(proposal, d_prop, sizeof(*proposal),
                     hipMemcpyDeviceToHost) == hipSuccess;
  };
  const auto screen = [&](std::vector<uint32_t> rows) {
    ds41_v41_markov_screen_batch desc{};
    for (const uint32_t r : rows)
      desc.logit_row[desc.count++] = r;
    return ds41_v41_markov_q4_screen(d_qs, d_sc, dmx + rows[0] * R, y, M, desc,
                                     scratch) == 0;
  };
  for (int row = 0; row < N && ok; ++row) {
    int32_t want = 0;
    float best = -INFINITY;
    for (int r = 0; r < M; ++r) {
      double bias = 0.0;
      for (int c = 0; c < R; ++c)
        bias += static_cast<double>(
                    value(w2[static_cast<std::size_t>(r) * R + c])) *
                mx[row * R + c];
      const float s = exact[static_cast<std::size_t>(row) * M + r] +
                      static_cast<float>(bias);
      if (s > best) {
        best = s;
        want = r;
      }
    }
    int32_t token = -1;
    ds41_v41_proposal prop{};
    // Alone, then as one of two rows screened together.
    for (const bool alone : {true, false}) {
      ok = ok &&
           screen(alone ? std::vector<uint32_t>{static_cast<uint32_t>(row)}
                        : std::vector<uint32_t>{0, 1}) &&
           select(row, alone ? 0 : row, DS41_V41_SELECT_ARGMAX, nullptr, 0.0f,
                  &token, &prop) &&
           token == want;
      const auto next = Host(d_next, R);
      for (int c = 0; c < R && ok; ++c)
        ok = next[c] == value(w2[static_cast<std::size_t>(want) * R + c]);
    }
    ok = ok && screen({static_cast<uint32_t>(row)});
    ok =
        ok &&
        select(row, 0, DS41_V41_SELECT_PROPOSAL, d_draw, 1.0f, &token, &prop) &&
        prop.token >= 0 && prop.token == token && prop.ids[0] == want;
    // A keyed row without noise (temperature 0, a greedy request), or with too
    // little to reorder the candidates, proposes the argmax; its lead is a
    // score.
    for (const float temperature : {0.0f, 1e-6f}) {
      float lead = -1.0f;
      ok = ok && select(row, 0, DS41_V41_SELECT_KEYED, d_draw + 1, temperature,
                        &token, &prop);
      std::memcpy(&lead, &prop.masses[1], sizeof(lead));
      ok = ok && token == want && prop.token == want && lead > 0.0f &&
           (temperature == 0.0f || prop.masses[0] == 1u << 24);
    }
  }
  std::printf("draft selection %-6s M=%d K=%d %s\n", t.name, M, K,
              ok ? "ok" : "FAIL");
  for (void* p : {static_cast<void*>(dw), static_cast<void*>(dx),
                  static_cast<void*>(dw2), static_cast<void*>(dmx),
                  static_cast<void*>(d_draw), static_cast<void*>(sketch),
                  static_cast<void*>(scratch), static_cast<void*>(d_qs),
                  static_cast<void*>(d_sc), static_cast<void*>(y_exact),
                  static_cast<void*>(y), static_cast<void*>(d_next),
                  static_cast<void*>(d_tok), static_cast<void*>(d_prop)})
    if (p)
      (void)hipFree(p);
  return ok;
}

}  // namespace

// The vendored SWAR __vcmpne4/__vsub4 match CUDA's per-byte definitions, and
// the wrapping __vsub4 gives the saturating subtraction's bytes for every
// value the IQ1/IQ2/IQ3 loaders and dot products pass it.
bool SignHelpersCase() {
  unsigned int counts[2] = {1, 1};
  const bool ok = ds41_mmq_check_sign_helpers(counts) == 0 && counts[0] == 0 &&
                  counts[1] == 0;
  std::printf("%s sign helpers: %u definition, %u caller mismatches\n",
              ok ? "PASS" : "FAIL", counts[0], counts[1]);
  return ok;
}

/* The FP16 SwiGLU rows are ds41_v41_swiglu's rounded as ds41_v41_to_half does
 * (what the FP16 matrix kernels make of FP32 activations), with subnormal,
 * overflowing and signed-zero values among them, and leave the gaps alone. */
bool SwigluHalfCase(uint32_t rows, uint32_t n, uint32_t stride,
                    std::mt19937& rng) {
  constexpr float kLimit = 300.0f;
  const std::size_t count = static_cast<std::size_t>(rows) * n;
  std::normal_distribution<float> normal;
  std::vector<float> gate(count), up(count);
  for (std::size_t i = 0; i < count; ++i) {
    const float scale = i % 5 == 0 ? 1e-4f : i % 7 == 0 ? 400.0f : 2.0f;
    gate[i] = scale * normal(rng);
    up[i] = i % 11 == 0 ? -0.0f : scale * normal(rng);
  }
  auto* dg = Device(gate);
  auto* du = Device(up);
  float* y = nullptr;
  uint16_t *half = nullptr, *wide = nullptr;
  const std::size_t cells = static_cast<std::size_t>(rows) * stride;
  bool ok = dg && du && Alloc(&y, sizeof(float) * count) == hipSuccess &&
            Alloc(&half, sizeof(uint16_t) * count) == hipSuccess &&
            Alloc(&wide, sizeof(uint16_t) * cells) == hipSuccess &&
            hipMemset(wide, 0x7B, sizeof(uint16_t) * cells) == hipSuccess &&
            ds41_v41_swiglu(dg, du, nullptr, y, rows, n, kLimit) == 0 &&
            ds41_v41_to_half(y, half, count) == 0 &&
            ds41_v41_swiglu_half(dg, du, wide, rows, n, stride, kLimit) == 0;
  std::vector<uint16_t> want(cells, 0x7B7B), packed(count), got(cells);
  if (ok) {
    (void)hipDeviceSynchronize();
    ok = hipMemcpy(packed.data(), half, count * sizeof(uint16_t),
                   hipMemcpyDeviceToHost) == hipSuccess &&
         hipMemcpy(got.data(), wide, cells * sizeof(uint16_t),
                   hipMemcpyDeviceToHost) == hipSuccess;
    for (uint32_t row = 0; row < rows; ++row)
      std::copy_n(&packed[static_cast<std::size_t>(row) * n], n,
                  &want[static_cast<std::size_t>(row) * stride]);
    ok = ok && got == want;
  }
  for (void* q :
       {static_cast<void*>(dg), static_cast<void*>(du), static_cast<void*>(y),
        static_cast<void*>(half), static_cast<void*>(wide)})
    (void)hipFree(q);
  std::printf("swiglu half %u x %u stride %u %s\n", rows, n, stride,
              ok ? "same" : "DIFFERS");
  return ok;
}

int main(int argc, char** argv) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::printf("no HIP device\n");
    return 77;
  }
  if (ds41_mmq_init(0) != 0)
    return 1;
  std::mt19937 rng(41);
  bool ok = RoutedPlanCases(rng);
  ok = Iq2XsKnownCase() && ok;
  ok = Mxfp4KnownCase() && ok;
  ok = SignHelpersCase() && ok;
  ok = SwigluHalfCase(4096, 1152, 2304, rng) && ok;
  ok = SwigluHalfCase(7, 1280, 1280, rng) && ok;
  if (argc == 2 && std::strcmp(argv[1], "--routed-plan") == 0) {
    for (const auto& t : kTypes) {
      if (t.type != 19 && t.type != 29 && t.type != 16 && t.type != 17 &&
          t.type != 22)
        continue;
      ok = RoutedF16Case(t, 256, 1024, 200, 384, 6, true, rng) && ok;
      ok = RoutedF16Case(t, 512, 2304, 200, 384, 6, false, rng) && ok;
      if (t.type == 17) {
        ok = RoutedF16Case(t, 33, 256, 33, 16, 6, true, rng) && ok;
        ok = RoutedF16Case(t, 33, 256, 33, 16, 6, false, rng) && ok;
      }
    }
    ds41_mmq_cleanup();
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
  }
  for (const auto& t : kTypes) {
    if (t.type != 8 && t.type != 14)
      continue;
    ok = ChainCase(t, 8192, 4096, 1024, 5120, false, 8, rng) && ok;
    ok =
        ChainCase(t, 2304, 5120, 0, 5120, true, t.type == 8 ? 4 : 2, rng) && ok;
    ok = OverlappedChainCase(t, t.type == 8 ? 4 : 2, rng) && ok;
    for (const int tokens : {1, 2, 3, 6, 16})
      ok = BesideCase(t, tokens, rng) && ok;
  }
  ok = GemvCase(kQ4K, 300, 1280, 0, rng) && ok;
  ok = GemvCase(kQ4K, 256, 5120, 0, rng) && ok;
  for (const int n : {2, 3, 5, 6, 7, 8, 12, 16})
    ok = GemvTokensCase(kQ4K, 300, 1280, 0, n, rng) && ok;
  ok = SwigluCase(kQ4K, 2304, 5120, rng) && ok;
  for (const auto& t : kTypes) {
    for (const int n : {1, 5, 8})
      ok = VecCase(t, 256, n, 1024, rng) && ok;
    if (t.type == 8 || t.type == 13 || t.type == 14) {
      ok = DenseF16Case(t, 256, 37, 1280, 1, rng) && ok;
      ok = DenseF16Case(t, 512, 300, 2304, 1, rng) && ok;
      ok = DenseF16Case(t, 1024, 37, 512, 1, rng) && ok;
      ok = DenseF16Case(t, 256, 130, 512, 4, rng) && ok;
      for (const int n : {128, 129, 140, 144, 145, 300, 524})
        ok = DenseWidthCase(t, n, rng) && ok;
    }
    if (t.type == 8 || t.type == 13 || t.type == 14) {
      ok = GemvCase(t, 300, 1280, 0, rng) && ok;
      ok = GemvCase(t, 256, 4096, 64, rng) && ok;
      for (const int n : {2, 3, 5, 6, 7, 8, 12, 16}) {
        ok = GemvTokensCase(t, 300, 1280, 0, n, rng) && ok;
        ok = GemvTokensCase(t, 256, 4096, 64, n, rng) && ok;
        // Pairs split at multiples of 32 rows take the task-major kernel.
        ok = GemvTokensCase(t, 320, 1280, 0, n, rng) && ok;
      }
      ok = SwigluCase(t, 2304, 5120, rng) && ok;
      // Q5_K's random minima would make every row of a block look alike.
      if (t.type != 13)
        ok = DraftSelectCase(t, 16384, 1280, rng) && ok;
      ok = DraftHeadCase(t, 320, 1280, rng) && ok;
    }
    if (t.type != 8 && t.type != 13 && t.type != 14) {
      ok = ExpertGemvCase(t, 2304, 5120, false, rng) && ok;
      ok = ExpertGemvCase(t, 512, 2304, true, rng) && ok;
      for (const int n : {2, 3, 4, 5, 6, 7, 8, 12, 16})
        ok = ExpertTokensCase(t, 512, 2304, n, rng) && ok;
      if (t.type == 19 || t.type == 29 || t.type == 16 || t.type == 17 ||
          t.type == 22)
        ok = SwigluCase(t, 2304, 5120, rng) && ok;
    }
    ok = GroupedCase(t, 128, 1, 1024, 8, rng) && ok;
    ok = GroupedCase(t, 256, 3, 512, 8, rng) && ok;
    ok = GroupedCase(t, 256, 8, 512, 8, rng) && ok;
    if (t.type != 8 && t.type != 13 && t.type != 14) {
      ok = MoeVecCase(t, 256, 1024, 1, 6, rng) && ok;
      ok = MoeVecCase(t, 128, 2304, 6, 1, rng) && ok;
    }
    if (t.type == 19 || t.type == 29 || t.type == 16 || t.type == 17 ||
        t.type == 22) {
      for (const int n_experts : {16, 384}) {
        ok = RoutedF16Case(t, 256, 1024, 200, n_experts, 6, true, rng) && ok;
        ok = RoutedF16Case(t, 512, 2304, 200, n_experts, 6, false, rng) && ok;
      }
      // 128-slot tiles, partly filled (75 slots per expert on average).
      ok = RoutedF16Case(t, 256, 1024, 200, 16, 6, true, rng, 128) && ok;
      ok = RoutedF16Case(t, 512, 2304, 200, 16, 6, false, rng, 128) && ok;
      if (t.type == 17) {
        ok = RoutedF16Case(t, 33, 256, 33, 16, 6, true, rng) && ok;
        ok = RoutedF16Case(t, 33, 256, 33, 16, 6, false, rng) && ok;
      }
    }
  }
  ok = DenseF16Case(kQ4K, 256, 37, 1280, 1, rng) && ok;
  ok = DenseF16Case(kQ4K, 512, 300, 2304, 1, rng) && ok;
  ok = DenseF16Case(kQ4K, 256, 130, 512, 4, rng) && ok;
  for (const int n : {128, 129, 140, 144, 145, 300, 524})
    ok = DenseWidthCase(kQ4K, n, rng) && ok;
  for (const auto& t : kExpertOnlyTypes) {
    ok = MoeVecCase(t, 256, 1024, 1, 6, rng) && ok;
    ok = MoeVecCase(t, 128, 2304, 6, 1, rng) && ok;
    ok = ExpertGemvCase(t, 2304, 5120, false, rng) && ok;
    ok = ExpertGemvCase(t, 512, 2304, true, rng) && ok;
    ok = ExpertGemvCase(t, 5120, 2304, true, rng) && ok;
    for (const int n : {2, 3, 4, 5, 6, 7, 8, 12, 16})
      ok = ExpertTokensCase(t, 512, 2304, n, rng) && ok;
    for (const int n_experts : {16, 384})
      ok = RoutedF16Case(t, 512, 2304, 200, n_experts, 6, false, rng) && ok;
    if (t.type == 10)
      ok = RoutedF16Case(t, 256, 1024, 40, 64, 8, true, rng) && ok;
    if (t.type == 18) {
      // IQ3_XXS also serves gate and up.
      ok = SwigluCase(t, 2304, 5120, rng) && ok;
      for (const int n_experts : {16, 384})
        ok = RoutedF16Case(t, 256, 1024, 200, n_experts, 6, true, rng) && ok;
      ok = RoutedF16Case(t, 33, 256, 33, 16, 6, true, rng) && ok;
    }
    ok = RoutedF16Case(t, 5120, 2304, 300, 384, 6, false, rng) && ok;
    ok = RoutedF16Case(t, 512, 2304, 300, 8, 6, false, rng, 128) && ok;
    ok = RoutedF16Case(t, 33, 256, 33, 16, 6, false, rng) && ok;
  }
  /* MXFP4: the vendored mmvq against the specification (checks the host
   * reference too), then the FP32 expert GEMV against both. */
  ok = MoeVecCase(kMxfp4, 256, 1024, 1, 6, rng) && ok;
  ok = MoeVecCase(kMxfp4, 128, 2304, 6, 1, rng) && ok;
  ok = ExpertHostCase(kMxfp4, 2304, 5120, false, rng) && ok;
  ok = ExpertHostCase(kMxfp4, 5120, 2304, true, rng) && ok;
  ok = ExpertHostCase(kMxfp4, 96, 256, true, rng) && ok;
  ok = ExpertGemvCase(kMxfp4, 2304, 5120, false, rng) && ok;
  ok = ExpertGemvCase(kMxfp4, 512, 2304, true, rng) && ok;
  ok = ExpertGemvCase(kMxfp4, 5120, 2304, true, rng) && ok;
  for (const int n : {2, 3, 4, 5, 6, 7, 8, 12, 16})
    ok = ExpertTokensCase(kMxfp4, 512, 2304, n, rng) && ok;
  /* The width of gate and up, whose fused launch reads a row a wave: against
   * the grouped launch's eight rows a wave, bit for bit. */
  for (const int n : {1, 2})
    ok = ExpertTokensCase(kMxfp4, 260, 5120, n, rng) && ok;
  ok = SwigluCase(kMxfp4, 2304, 5120, rng) && ok;
  for (const int n_experts : {16, 384}) {
    ok = RoutedF16Case(kMxfp4, 256, 1024, 200, n_experts, 6, true, rng) && ok;
    ok = RoutedF16Case(kMxfp4, 512, 2304, 200, n_experts, 6, false, rng) && ok;
  }
  ok = RoutedF16Case(kMxfp4, 5120, 2304, 300, 384, 6, false, rng) && ok;
  ok = RoutedF16Case(kMxfp4, 33, 256, 33, 16, 6, true, rng) && ok;
  ok = RoutedF16Case(kMxfp4, 33, 256, 33, 16, 6, false, rng) && ok;
  ok = PackedRowsLimitsCase() && ok;
  ok = ChecksumCase(rng) && ok;
  for (const int n : {1, 2, 3, 5, 8, 16}) {
    ok = PackedRowsCase(256, 5120, n, rng) && ok;
    ok = PackedRowsCase(384, 2304, n, rng) && ok;
  }
  ok = PackedRowsCase(33, 2560, 2, rng) && ok;
  ok = PackedRowsCase(33, 256, 2, rng) && ok;
  ds41_mmq_cleanup();
  if (g_failed_allocations > 0)
    std::printf(
        "%d device allocations failed: the cases after those notes "
        "ran out of memory (another process may hold it) and did not "
        "measure the kernels\n",
        g_failed_allocations);
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
