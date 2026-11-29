// The DFlash2 drafter's int8 WMMA GEMVs (d2::GemvK: Q4_K, Q6_K, Q2_K) against
// a CPU decode of each format, and its draft-only Q8_0 -> Q2_K head copy
// against the Q8_0 rows. No model: random blocks and activations.
//
//   inkling2_dflash2_kernels_test
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "src/models/inkling2/hip/dflash2.hpp"

namespace d2 = gufo::models::inkling2::d2;

namespace {

int g_fail = 0;
#define REQUIRE(c, ...)                                                   \
  do {                                                                    \
    if (!(c)) {                                                           \
      std::fprintf(stderr, "FAIL %s:%d: %s -- ", __FILE__, __LINE__, #c); \
      std::fprintf(stderr, __VA_ARGS__);                                  \
      std::fprintf(stderr, "\n");                                         \
      ++g_fail;                                                           \
    }                                                                     \
  } while (0)

void Hip(hipError_t e) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "HIP: %s\n", hipGetErrorString(e));
    std::exit(1);
  }
}

float H2F(const std::uint8_t* p) {
  __half h;
  std::memcpy(&h, p, 2);
  return __half2float(h);
}
void F2H(float f, std::uint8_t* p) {
  const __half h = __float2half(f);
  std::memcpy(p, &h, 2);
}

int BlockBytes(int type) {
  return type == 12 ? 144 : type == 14 ? 210 : type == 10 ? 84 : 34;
}

// ggml's dequantization of one 256-value block (Q8_0: 32 values).
void Decode(int type, const std::uint8_t* b, float* y) {
  if (type == 12) {  // Q4_K
    const float d = H2F(b), dmin = H2F(b + 2);
    const std::uint8_t* s = b + 4;
    const std::uint8_t* q = b + 16;
    for (int j = 0; j < 8; ++j) {
      int sc, m;
      if (j < 4) {
        sc = s[j] & 63;
        m = s[j + 4] & 63;
      } else {
        sc = (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4);
        m = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
      }
      for (int l = 0; l < 32; ++l) {
        const int byte = q[32 * (j / 2) + l];
        y[32 * j + l] = d * sc * ((j % 2) ? byte >> 4 : byte & 15) - dmin * m;
      }
    }
  } else if (type == 14) {  // Q6_K
    const std::uint8_t* ql = b;
    const std::uint8_t* qh = b + 128;
    const auto* sc = reinterpret_cast<const std::int8_t*>(b + 192);
    const float d = H2F(b + 208);
    for (int n = 0; n < 2; ++n)
      for (int l = 0; l < 32; ++l) {
        const int is = l / 16;
        const int h = qh[32 * n + l];
        const int q1 = ((ql[64 * n + l] & 0xF) | ((h & 3) << 4)) - 32;
        const int q2 =
            ((ql[64 * n + l + 32] & 0xF) | (((h >> 2) & 3) << 4)) - 32;
        const int q3 = ((ql[64 * n + l] >> 4) | (((h >> 4) & 3) << 4)) - 32;
        const int q4 =
            ((ql[64 * n + l + 32] >> 4) | (((h >> 6) & 3) << 4)) - 32;
        y[128 * n + l] = d * sc[8 * n + is] * q1;
        y[128 * n + l + 32] = d * sc[8 * n + is + 2] * q2;
        y[128 * n + l + 64] = d * sc[8 * n + is + 4] * q3;
        y[128 * n + l + 96] = d * sc[8 * n + is + 6] * q4;
      }
  } else if (type == 10) {  // Q2_K
    const std::uint8_t* sc = b;
    const std::uint8_t* q = b + 16;
    const float d = H2F(b + 80), dmin = H2F(b + 82);
    for (int v = 0; v < 256; ++v) {
      const int n = v / 128, j = (v % 128) / 32, l = v % 32, g = v / 16;
      const int qv = (q[32 * n + l] >> (2 * j)) & 3;
      y[v] = d * (sc[g] & 15) * qv - dmin * (sc[g] >> 4);
    }
  } else {  // Q8_0
    const float d = H2F(b);
    for (int i = 0; i < 32; ++i)
      y[i] = d * static_cast<std::int8_t>(b[2 + i]);
  }
}

std::vector<std::uint8_t> RandomBlocks(int type, int m, int k,
                                       std::mt19937& rng) {
  const int bb = BlockBytes(type), per = type == 8 ? 32 : 256;
  std::vector<std::uint8_t> w(static_cast<std::size_t>(m) * (k / per) * bb);
  for (auto& x : w)
    x = static_cast<std::uint8_t>(rng());
  std::uniform_real_distribution<float> scale(0.002f, 0.02f);
  for (std::size_t o = 0; o < w.size(); o += bb) {
    if (type == 12 || type == 10) {
      const int at = type == 12 ? 0 : 80;
      F2H(scale(rng), &w[o + at]);
      F2H(scale(rng), &w[o + at + 2]);
    } else {
      F2H(scale(rng), &w[o + (type == 14 ? 208 : 0)]);
    }
  }
  return w;
}

std::vector<float> Dequant(int type, const std::vector<std::uint8_t>& w, int m,
                           int k) {
  const int bb = BlockBytes(type), per = type == 8 ? 32 : 256;
  std::vector<float> y(static_cast<std::size_t>(m) * k);
  for (std::size_t b = 0; b < y.size() / per; ++b)
    Decode(type, &w[b * bb], &y[b * per]);
  return y;
}

double RelErr(const std::vector<float>& a, const std::vector<double>& ref) {
  double num = 0, den = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    num += (a[i] - ref[i]) * (a[i] - ref[i]);
    den += ref[i] * ref[i];
  }
  return std::sqrt(num / den);
}

struct Scratch {
  void* qa;
  float *qs, *xs, *xs16;
  Scratch() {
    Hip(hipMalloc(&qa, 64 * 9216));
    Hip(hipMalloc(reinterpret_cast<void**>(&qs), 64 * 9216 / 32 * 4));
    Hip(hipMalloc(reinterpret_cast<void**>(&xs), 64 * 9216 / 32 * 4));
    Hip(hipMalloc(reinterpret_cast<void**>(&xs16), 64 * 9216 / 16 * 4));
  }
};

// GemvK of `type` against the CPU product of the decoded weights and the F16
// activations; returns the relative error.
double CheckGemv(int type, int m, int k, int rows, std::mt19937& rng,
                 const Scratch& sc) {
  const auto w = RandomBlocks(type, m, k, rng);
  const auto wf = Dequant(type, w, m, k);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<_Float16> x(static_cast<std::size_t>(rows) * k);
  for (auto& v : x)
    v = static_cast<_Float16>(nd(rng));
  std::vector<double> ref(static_cast<std::size_t>(rows) * m, 0.0);
  for (int r = 0; r < rows; ++r)
    for (int i = 0; i < m; ++i) {
      double a = 0;
      for (int c = 0; c < k; ++c)
        a += static_cast<double>(wf[static_cast<std::size_t>(i) * k + c]) *
             static_cast<float>(x[static_cast<std::size_t>(r) * k + c]);
      ref[static_cast<std::size_t>(r) * m + i] = a;
    }
  void* dw;
  _Float16* dx;
  float* dy;
  Hip(hipMalloc(&dw, w.size()));
  Hip(hipMalloc(reinterpret_cast<void**>(&dx), x.size() * 2));
  Hip(hipMalloc(reinterpret_cast<void**>(&dy), ref.size() * 4));
  Hip(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice));
  Hip(hipMemcpy(dx, x.data(), x.size() * 2, hipMemcpyHostToDevice));
  const void* wp = dw;
  d2::GemvK(nullptr, type, 1, &wp, &m, k, dx, &dy, rows, sc.qa, sc.qs, sc.xs,
            sc.xs16);
  std::vector<float> y(ref.size());
  Hip(hipMemcpy(y.data(), dy, y.size() * 4, hipMemcpyDeviceToHost));
  (void)hipFree(dw);
  (void)hipFree(dx);
  (void)hipFree(dy);
  return RelErr(y, ref);
}

}  // namespace

int main() {
  std::mt19937 rng(1234);
  const Scratch sc;
  // int8 activations bound the agreement (one scale per 32 values).
  struct Shape {
    int m, k;
  } shapes[] = {{576, 2304}, {2304, 6912}, {1024, 2304}};
  for (const int type : {12, 14, 10})
    for (const auto& s : shapes)
      for (const int rows : {1, 8, 40}) {
        const double e = CheckGemv(type, s.m, s.k, rows, rng, sc);
        std::printf("gemv type %d %dx%d rows %d: rel err %.2e\n", type, s.m,
                    s.k, rows, e);
        REQUIRE(e < 2e-2, "type %d %dx%d rows %d: %.3e", type, s.m, s.k, rows,
                e);
      }

  // The Q2_K head copy: its own decode matches the GEMV, and it stays close
  // enough to the Q8_0 rows to rank candidates (plain rounding of 2-bit
  // values: about a third of each row's norm).
  {
    const int m = 256, k = 2304;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<std::uint8_t> q8(static_cast<std::size_t>(m) * (k / 32) * 34);
    for (std::size_t o = 0; o < q8.size(); o += 34) {
      F2H(0.01f, &q8[o]);
      for (int i = 0; i < 32; ++i)
        q8[o + 2 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(
            std::max(-127.f, std::min(127.f, std::round(40.f * nd(rng))))));
    }
    void *d8, *d2k;
    Hip(hipMalloc(&d8, q8.size()));
    Hip(hipMalloc(&d2k, static_cast<std::size_t>(m) * (k / 256) * 84));
    Hip(hipMemcpy(d8, q8.data(), q8.size(), hipMemcpyHostToDevice));
    d2::Q8ToQ2K(nullptr, d8, m, k, d2k);
    std::vector<std::uint8_t> q2(static_cast<std::size_t>(m) * (k / 256) * 84);
    Hip(hipMemcpy(q2.data(), d2k, q2.size(), hipMemcpyDeviceToHost));
    const auto a = Dequant(8, q8, m, k), b = Dequant(10, q2, m, k);
    double num = 0, den = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
      num += (a[i] - b[i]) * (a[i] - b[i]);
      den += a[i] * a[i];
    }
    const double e = std::sqrt(num / den);
    std::printf("q8 -> q2_k head copy: rel err %.3f\n", e);
    REQUIRE(e < 0.45, "q2_k copy rel err %.3f", e);
    (void)hipFree(d8);
    (void)hipFree(d2k);
  }
  std::printf(g_fail ? "FAILED (%d)\n" : "ALL PASS\n", g_fail);
  return g_fail ? 1 : 0;
}
