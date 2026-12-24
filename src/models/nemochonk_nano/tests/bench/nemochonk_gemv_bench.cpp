// Decode GEMV bandwidth per NemoChonk weight shape (random Q8_0 or Q6_K
// weights, rotated over more than the 32 MiB MALL so every call reads DRAM).
//
//   nemochonk_nano_gemv_bench [--q6k] [--pad N] [rows ...]   (default: 1 3)
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "src/models/nemochonk_nano/hip/nemochonk_kernels.hpp"

namespace hipk = gufo::models::nemochonk::hipk;

namespace {

struct Shape {
  const char* name;
  int n, k;
};

void Check(hipError_t e) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "HIP: %s\n", hipGetErrorString(e));
    std::exit(1);
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<int> rows_list;
  int pad = -1;  // -1: the engine's Q8RowStride / Q6RowStride
  bool q6k = false;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--pad" && i + 1 < argc)
      pad = std::atoi(argv[++i]);
    else if (std::string(argv[i]) == "--q6k")
      q6k = true;
    else
      rows_list.push_back(std::atoi(argv[i]));
  }
  if (rows_list.empty())
    rows_list = {1, 3};
  const Shape shapes[] = {
      {"gdp_proj", 18528, 3072},  {"gdp_out", 3072, 1536},
      {"mqa_proj", 4736, 3072},   {"mqa_out", 3072, 4096},
      {"dense_up", 12288, 3072},  {"dense_down", 3072, 12288},
      {"up_shexp", 4096, 3072},   {"down_shexp", 3072, 4096},
      {"latent_down", 768, 3072}, {"latent_up", 3072, 768},
      {"idx_q_b", 512, 3072},     {"eh_proj", 3072, 6144},
      {"head", 262144, 3072},
  };
  float *x = nullptr, *y = nullptr;
  Check(hipMalloc(&x, 16 * 12288 * sizeof(float)));
  Check(hipMalloc(&y, 16 * 262144 * sizeof(float)));
  Check(hipMemset(x, 0, 16 * 12288 * sizeof(float)));
  hipEvent_t a, b;
  Check(hipEventCreate(&a));
  Check(hipEventCreate(&b));
  for (const Shape& sh : shapes) {
    if (q6k) {
      const int ld_ql = pad < 0 ? hipk::Q6RowStride(sh.k) : sh.k / 2 + pad;
      const std::size_t ql_bytes = static_cast<std::size_t>(sh.n) * ld_ql;
      const std::size_t qh_bytes =
          static_cast<std::size_t>(sh.n) * hipk::Q6QhStride(sh.k);
      const std::size_t sc_bytes =
          static_cast<std::size_t>(sh.n) * hipk::Q6ScStride(sh.k);
      const std::size_t d_bytes =
          static_cast<std::size_t>(sh.n) * (sh.k / 256) * 2;
      const std::size_t bytes =
          static_cast<std::size_t>(sh.n) * sh.k * 210 / 256;  // read per call
      const int copies = static_cast<int>(
          std::max<std::size_t>(1, (std::size_t{256} << 20) / bytes));
      std::vector<hipk::Q6Matrix> m(copies);
      for (auto& w : m) {
        std::uint8_t *ql = nullptr, *qh = nullptr;
        std::int8_t* sc = nullptr;
        __half* d = nullptr;
        Check(hipMalloc(&ql, ql_bytes));
        Check(hipMalloc(&qh, qh_bytes));
        Check(hipMalloc(&sc, sc_bytes));
        Check(hipMalloc(&d, d_bytes));
        Check(hipMemset(ql, 1, ql_bytes));
        Check(hipMemset(qh, 1, qh_bytes));
        Check(hipMemset(sc, 1, sc_bytes));
        Check(hipMemset(d, 0, d_bytes));
        w = {ql, qh, sc, d, sh.n, sh.k, ld_ql, false};
      }
      for (int rows : rows_list) {
        const int iters = std::max(copies * 4, 20);
        for (int i = 0; i < copies; ++i)
          hipk::GemvQ6(nullptr, m[i], x, sh.k, y, sh.n, rows,
                       hipk::Epilogue::kStore);
        Check(hipEventRecord(a, nullptr));
        for (int i = 0; i < iters; ++i)
          hipk::GemvQ6(nullptr, m[i % copies], x, sh.k, y, sh.n, rows,
                       hipk::Epilogue::kStore);
        Check(hipEventRecord(b, nullptr));
        Check(hipEventSynchronize(b));
        float ms = 0;
        Check(hipEventElapsedTime(&ms, a, b));
        const double us = 1e3 * ms / iters;
        std::printf("%-12s n=%6d k=%5d rows=%2d %8.1f us %6.1f GB/s (Q6_K)\n",
                    sh.name, sh.n, sh.k, rows, us, bytes / us / 1e3);
      }
      for (auto& w : m) {
        (void)hipFree(const_cast<std::uint8_t*>(w.ql));
        (void)hipFree(const_cast<std::uint8_t*>(w.qh));
        (void)hipFree(const_cast<std::int8_t*>(w.scales));
        (void)hipFree(const_cast<__half*>(w.d));
      }
      continue;
    }
    const int ldq = pad < 0 ? hipk::Q8RowStride(sh.k) : sh.k + pad;
    const std::size_t qbytes = static_cast<std::size_t>(sh.n) * ldq;
    const std::size_t bytes =
        static_cast<std::size_t>(sh.n) * sh.k * 34 / 32;  // read per call
    const int copies = static_cast<int>(
        std::max<std::size_t>(1, (std::size_t{256} << 20) / bytes));
    std::vector<hipk::Q8Matrix> m(copies);
    for (auto& w : m) {
      std::int8_t* qs = nullptr;
      __half* d = nullptr;
      Check(hipMalloc(&qs, qbytes));
      const std::size_t dbytes = static_cast<std::size_t>(sh.n) * sh.k / 32 * 2;
      Check(hipMalloc(&d, dbytes));
      Check(hipMemset(qs, 1, qbytes));
      Check(hipMemset(d, 0, dbytes));
      w = {qs, d, sh.n, sh.k, ldq};
    }
    for (int rows : rows_list) {
      const int iters = std::max(copies * 4, 20);
      for (int i = 0; i < copies; ++i)
        hipk::GemvQ8(nullptr, m[i], x, sh.k, y, sh.n, rows,
                     hipk::Epilogue::kStore);
      Check(hipEventRecord(a, nullptr));
      for (int i = 0; i < iters; ++i)
        hipk::GemvQ8(nullptr, m[i % copies], x, sh.k, y, sh.n, rows,
                     hipk::Epilogue::kStore);
      Check(hipEventRecord(b, nullptr));
      Check(hipEventSynchronize(b));
      float ms = 0;
      Check(hipEventElapsedTime(&ms, a, b));
      const double us = 1e3 * ms / iters;
      std::printf("%-12s n=%6d k=%5d rows=%2d %8.1f us %6.1f GB/s\n", sh.name,
                  sh.n, sh.k, rows, us, bytes / us / 1e3);
    }
    for (auto& w : m) {
      (void)hipFree(const_cast<std::int8_t*>(w.qs));
      (void)hipFree(const_cast<__half*>(w.d));
    }
  }
  return 0;
}
