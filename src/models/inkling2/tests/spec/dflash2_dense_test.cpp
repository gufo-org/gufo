// The dense GEMMs of the DFlash2 drafter's prefill injection on Inkling 2 Mini
// (fs::GemmDenseK: Q4_K, Q6_K) against a CPU decode of each format. The
// drafter's own kernels: tests/runtime/speculative/dflash2_kernels_test.cpp.
// No model: random blocks and activations.
//
//   inkling2_dflash2_dense_test
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "src/models/inkling2/hip/fast.hpp"

namespace fs = gufo::models::inkling2::fast;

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

// fs::GemmDenseK (the prefill injection's dense GEMM) of a K-quant `type`
// against the CPU product of the decoded weights and the F16 activations, in
// `tile`-row items; rows [off, rows) of a second call from row `off` must
// equal the first call's bit for bit (each row's arithmetic is its own).
double CheckDense(int type, int m, int k, int rows, int tile, int off,
                  std::mt19937& rng, bool* same) {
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
  float *dy, *dy2;
  int* it;
  Hip(hipMalloc(&dw, w.size()));
  Hip(hipMalloc(reinterpret_cast<void**>(&dx), x.size() * 2));
  Hip(hipMalloc(reinterpret_cast<void**>(&dy), ref.size() * 4));
  Hip(hipMalloc(reinterpret_cast<void**>(&dy2), ref.size() * 4));
  Hip(hipMalloc(reinterpret_cast<void**>(&it), 4096));
  Hip(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice));
  Hip(hipMemcpy(dx, x.data(), x.size() * 2, hipMemcpyHostToDevice));
  fs::GemmDenseK(nullptr, type, dw, m, k, dx, dy,
                 fs::DenseItemsOf(nullptr, rows, tile, it, 64));
  fs::GemmDenseK(nullptr, type, dw, m, k,
                 dx + static_cast<std::size_t>(off) * k, dy2,
                 fs::DenseItemsOf(nullptr, rows - off, tile, it, 64));
  std::vector<float> y(ref.size()), y2(ref.size());
  Hip(hipMemcpy(y.data(), dy, y.size() * 4, hipMemcpyDeviceToHost));
  Hip(hipMemcpy(y2.data(), dy2, y2.size() * 4, hipMemcpyDeviceToHost));
  *same = std::memcmp(y.data() + static_cast<std::size_t>(off) * m, y2.data(),
                      static_cast<std::size_t>(rows - off) * m * 4) == 0;
  (void)hipFree(dw);
  (void)hipFree(dx);
  (void)hipFree(dy);
  (void)hipFree(dy2);
  (void)hipFree(it);
  return RelErr(y, ref);
}

}  // namespace

int main() {
  std::mt19937 rng(1234);
  struct Shape {
    int m, k;
  };
  // fs::GemmDenseK against the decoded weights: the dense GEMM's F16 weights
  // round each weight once
  for (const int type : {12, 14})
    for (const int tile : {64, 128})
      for (const auto& s : {Shape{1024, 2304}, Shape{2304, 9216}}) {
        bool same = false;
        const double e = CheckDense(type, s.m, s.k, 200, tile, 72, rng, &same);
        std::printf("dense type %d %dx%d rows 200 tile %d: rel err %.2e%s\n",
                    type, s.m, s.k, tile, e, same ? "" : " (rows differ)");
        REQUIRE(e < 3e-3 && same, "dense type %d %dx%d tile %d: %.3e", type,
                s.m, s.k, tile, e);
      }
  std::printf(g_fail ? "FAILED (%d)\n" : "ALL PASS\n", g_fail);
  return g_fail ? 1 : 0;
}
