// Times the DFlash2 drafter's row-invariant context-encoding GemvK at the
// Qwen4-35B-A3B drafter's shapes: the feature projection (Q4_K, 2048 rows of
// 10240 inputs) and the five layers' K projections in one launch (Q4_K, 256
// rows of 2048 each), over passes of 64 and kMaxGemvRows activation rows.
// Weights stay warm across repetitions; prints the median time per pass and
// the int8 TOPS.
//
// qwen4exp_dflash2_gemv_bench [reps]

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/dflash2_kernels.hpp"

namespace d2 = gufo::models::qwen4exp::d2;

namespace {

void Hip(hipError_t e) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "HIP error: %s\n", hipGetErrorString(e));
    std::exit(1);
  }
}

void* RandomQ4K(int m, int k, std::mt19937& rng) {
  std::vector<std::uint8_t> w(static_cast<std::size_t>(m) * (k / 256) * 144);
  for (auto& x : w)
    x = static_cast<std::uint8_t>(rng());
  for (std::size_t o = 0; o < w.size(); o += 144) {
    // d and dmin: small positive F16 (0x2000 is about 0.0078)
    w[o] = 0x00;
    w[o + 1] = 0x20;
    w[o + 2] = 0x00;
    w[o + 3] = 0x1c;
  }
  void* d;
  Hip(hipMalloc(&d, w.size()));
  Hip(hipMemcpy(d, w.data(), w.size(), hipMemcpyHostToDevice));
  return d;
}

}  // namespace

int main(int argc, char** argv) {
  const int reps = argc > 1 ? std::atoi(argv[1]) : 20;
  std::mt19937 rng(7);
  constexpr int kMaxRows = d2::kMaxGemvRows;
  constexpr int kFeat = 10240, kEmbd = 2048, kKv = 256, kLayers = 5;
  void* qa;
  float *qs, *xs, *xs16;
  Hip(hipMalloc(&qa, static_cast<std::size_t>(kMaxRows) * kFeat));
  Hip(hipMalloc(reinterpret_cast<void**>(&qs), kMaxRows * kFeat / 32 * 4));
  Hip(hipMalloc(reinterpret_cast<void**>(&xs), kMaxRows * kFeat / 32 * 4));
  Hip(hipMalloc(reinterpret_cast<void**>(&xs16), kMaxRows * kFeat / 16 * 4));
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<_Float16> x(static_cast<std::size_t>(kMaxRows) * kFeat);
  for (auto& v : x)
    v = static_cast<_Float16>(nd(rng));
  _Float16* dx;
  Hip(hipMalloc(reinterpret_cast<void**>(&dx), x.size() * 2));
  Hip(hipMemcpy(dx, x.data(), x.size() * 2, hipMemcpyHostToDevice));
  float* dy;
  Hip(hipMalloc(reinterpret_cast<void**>(&dy),
                static_cast<std::size_t>(kMaxRows) * kEmbd * 4 * kLayers));

  struct Case {
    const char* name;
    int n, m, k;
    std::vector<void*> w;
  };
  std::vector<Case> cases;
  cases.push_back(
      {"fc 2048x10240", 1, kEmbd, kFeat, {RandomQ4K(kEmbd, kFeat, rng)}});
  Case kv{"k 5x256x2048", kLayers, kKv, kEmbd, {}};
  for (int l = 0; l < kLayers; ++l)
    kv.w.push_back(RandomQ4K(kKv, kEmbd, rng));
  cases.push_back(kv);

  hipEvent_t a, b;
  Hip(hipEventCreate(&a));
  Hip(hipEventCreate(&b));
  for (const auto& c : cases) {
    int m[d2::kMaxGemvMats];
    float* y[d2::kMaxGemvMats];
    for (int i = 0; i < c.n; ++i) {
      m[i] = c.m;
      y[i] = dy + static_cast<std::size_t>(i) * kMaxRows * c.m;
    }
    for (const int rows : {64, kMaxRows}) {
      // Quantize once, then time the products alone.
      d2::GemvK(nullptr, 12, c.n, c.w.data(), m, c.k, dx, y, rows, qa, qs, xs,
                xs16, false, true);
      std::vector<float> ms;
      for (int r = 0; r < reps; ++r) {
        Hip(hipEventRecord(a, nullptr));
        d2::GemvK(nullptr, 12, c.n, c.w.data(), m, c.k, dx, y, rows, qa, qs, xs,
                  xs16, true, true);
        Hip(hipEventRecord(b, nullptr));
        Hip(hipEventSynchronize(b));
        float t = 0.f;
        Hip(hipEventElapsedTime(&t, a, b));
        ms.push_back(t);
      }
      std::sort(ms.begin(), ms.end());
      const float med = ms[ms.size() / 2];
      const double ops = 2.0 * rows * c.m * c.k * c.n;
      std::printf("%-14s rows %3d: %8.1f us  %5.1f TOPS  %7.1f us / 64 rows\n",
                  c.name, rows, med * 1e3, ops / (med * 1e-3) / 1e12,
                  med * 1e3 * 64 / rows);
    }
  }
  return 0;
}
