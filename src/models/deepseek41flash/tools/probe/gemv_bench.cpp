// Decode matvec bandwidth on the V4.1 Flash dense shapes (Q5_K, or the
// type named by the argument: Q6_K, Q8_0) and routed
// expert shapes: the vendored mmvq path (Q8_1 activations) against
// ds41_v41_gemv at every slice count and ds41_v41_gemv_experts.
// Weights rotate through copies larger than the caches, so every launch reads
// DRAM. Rows differ by the Q8_1 activation rounding of mmvq.
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "ds41_mmq.h"
#include "ds41_v41.h"

namespace {

struct Shape {
  const char* name;
  int m, k;
  int rows_per_x = 0;  // grouped output LoRA: rows per activation group
};

struct Dense {
  int type, block_bytes, block_values, d_offset;
};

std::vector<uint8_t> RandomDense(const Dense& t, std::size_t blocks,
                                 std::mt19937& rng) {
  std::vector<uint8_t> data(blocks * t.block_bytes);
  for (auto& b : data)
    b = static_cast<uint8_t>(rng());
  for (std::size_t i = 0; i < blocks; ++i) {
    const uint16_t d = 0x1c00 | (rng() & 0x3ff),
                   dmin = 0x1800 | (rng() & 0x3ff);
    std::memcpy(&data[i * t.block_bytes + t.d_offset], &d, 2);
    if (t.type == 13)
      std::memcpy(&data[i * t.block_bytes + 2], &dmin, 2);
  }
  return data;
}

}  // namespace

int main(int argc, char** argv) {
  if (ds41_mmq_init(0) != 0)
    return 1;
  Dense dense = {13, 176, 256, 0};
  if (argc > 1 && std::strcmp(argv[1], "Q2_S64") == 0) {
    /* The DSpark draft head (129280 x 5120, quantized from random Q8_0) at
     * every token width the runtime launches. */
    constexpr uint32_t m = 129280, k = 5120;
    std::mt19937 rng(7);
    std::vector<uint8_t> q8(static_cast<std::size_t>(m) * k / 32 * 34);
    for (std::size_t i = 0; i < q8.size(); ++i)
      q8[i] =
          static_cast<uint8_t>(i % 34 < 2 ? (i % 34 ? 0x20 : rng()) : rng());
    const std::size_t q2_bytes =
        static_cast<std::size_t>(m) * (k / 256) * DS41_V41_Q2S64_BLOCK_BYTES;
    void *src = nullptr, *q2 = nullptr;
    float *x = nullptr, *y = nullptr;
    const uint32_t widths[] = {1, 2, 4, 5, 8, 10, 16, 20};
    (void)hipMalloc(&src, q8.size());
    (void)hipMalloc(&q2, q2_bytes);
    (void)hipMalloc(&x, 20ull * k * 4);
    (void)hipMalloc(&y, 20ull * m * 4);
    (void)hipMemset(x, 0, 20ull * k * 4);
    (void)hipMemcpy(src, q8.data(), q8.size(), hipMemcpyHostToDevice);
    if (ds41_v41_quantize_q2s64(8, src, q2, m, k) != 0)
      return 1;
    for (const uint32_t n : widths) {
      for (int r = 0; r < 4; ++r)
        ds41_v41_gemv_q2s64(q2, x, y, m, k, n);
      hipEvent_t a, b;
      (void)hipEventCreate(&a);
      (void)hipEventCreate(&b);
      constexpr int kReps = 32;
      (void)hipEventRecord(a, 0);
      for (int r = 0; r < kReps; ++r)
        ds41_v41_gemv_q2s64(q2, x, y, m, k, n);
      (void)hipEventRecord(b, 0);
      (void)hipEventSynchronize(b);
      float ms = 0;
      (void)hipEventElapsedTime(&ms, a, b);
      const double us = ms * 1000.0 / kReps;
      std::printf("q2s64 head n=%-2u %8.1f us %6.1f GB/s\n", n, us,
                  q2_bytes / us / 1e3);
    }
    return 0;
  }
  if (argc > 1 && std::strcmp(argv[1], "Q6_K") == 0)
    dense = {14, 210, 256, 208};
  else if (argc > 1 && std::strcmp(argv[1], "Q8_0") == 0)
    dense = {8, 34, 32, 0};
  else if (argc > 1 && std::strcmp(argv[1], "Q5_K") != 0)
    return 2;
  const Shape shapes[] = {
      {"q_b", 32768, 1280},     {"wq_a", 1280, 5120},
      {"wkv", 512, 5120},       {"wo_b", 5120, 8192},
      {"sh_gate", 2304, 5120},  {"sh_down", 5120, 2304},
      {"output", 129280, 5120}, {"wo_a", 8192, 4096, 1024},
  };
  std::mt19937 rng(41);
  for (const Shape& s : shapes) {
    const std::size_t bytes = static_cast<std::size_t>(s.m) * s.k /
                              dense.block_values * dense.block_bytes;
    const int copies =
        static_cast<int>(std::max<std::size_t>(2, (512u << 20) / bytes));
    const auto host = RandomDense(
        dense, static_cast<std::size_t>(s.m) * s.k / dense.block_values, rng);
    std::vector<void*> w(copies);
    for (auto& p : w) {
      (void)hipMalloc(&p, bytes);
      (void)hipMemcpy(p, host.data(), bytes, hipMemcpyHostToDevice);
    }
    const int x_groups = s.rows_per_x ? s.m / s.rows_per_x : 1;
    std::vector<float> xh(static_cast<std::size_t>(s.k) *
                          std::max(x_groups, 16));
    std::normal_distribution<float> normal;
    for (auto& v : xh)
      v = normal(rng);
    float *x = nullptr, *y0 = nullptr, *y1 = nullptr;
    (void)hipMalloc(&x, xh.size() * 4);
    (void)hipMalloc(&y0, s.m * 4);
    (void)hipMalloc(&y1, static_cast<std::size_t>(s.m) * 16 * 4);
    (void)hipMemcpy(x, xh.data(), xh.size() * 4, hipMemcpyHostToDevice);
    hipEvent_t a, b;
    (void)hipEventCreate(&a);
    (void)hipEventCreate(&b);
    auto time = [&](auto&& launch) {
      for (int i = 0; i < copies; ++i)
        launch(w[i]);
      const int iters = std::max(copies, 40);
      (void)hipEventRecord(a, 0);
      for (int i = 0; i < iters; ++i)
        launch(w[i % copies]);
      (void)hipEventRecord(b, 0);
      (void)hipEventSynchronize(b);
      float ms = 0;
      (void)hipEventElapsedTime(&ms, a, b);
      return ms * 1000.0 / iters;
    };
    const double us_mmvq =
        s.rows_per_x
            ? time([&](void* p) {
                ds41_mmq_grouped_vec_typed(dense.type, p, x, y0, s.rows_per_x,
                                           1, s.k, x_groups, 0);
              })
            : time([&](void* p) {
                ds41_mmq_dense_vec_typed(dense.type, p, x, y0, s.m, 1, s.k, 0);
              });
    std::printf("%-8s %6dx%-5d %6.1f MB  mmvq %6.1f GB/s  ds41", s.name, s.m,
                s.k, bytes / 1e6, bytes / us_mmvq / 1e3);
    for (const int slices : {1, 2, 4, 8}) {
      const double us = time([&](void* p) {
        ds41_v41_gemv(dense.type, p, x, y1, s.m, s.k, s.rows_per_x, slices, 1,
                      s.k, s.m);
      });
      std::vector<float> r0(s.m), r1(s.m);
      (void)hipMemcpy(r0.data(), y0, s.m * 4, hipMemcpyDeviceToHost);
      (void)hipMemcpy(r1.data(), y1, s.m * 4, hipMemcpyDeviceToHost);
      double e = 0, ref = 0;
      for (int i = 0; i < s.m; ++i) {
        e += (r0[i] - r1[i]) * (r0[i] - r1[i]);
        ref += r1[i] * r1[i];
      }
      std::printf("  S%d %6.1f (%.0e)", slices, bytes / us / 1e3,
                  std::sqrt(e / ref));
    }
    std::printf("\n");
    /* Verification widths: the best slice count's time for n tokens. */
    if (!s.rows_per_x) {
      std::printf("%-8s tokens", s.name);
      for (const uint32_t n : {2u, 3u, 4u, 5u, 8u, 12u, 16u}) {
        double best = 1e30;
        for (const int slices : {1, 2, 4, 8})
          best = std::min(best, time([&](void* p) {
                            ds41_v41_gemv(dense.type, p, x, y1, s.m, s.k, 0,
                                          slices, n, s.k, s.m);
                          }));
        std::printf("  n%u %7.1f us", n, best);
      }
      std::printf("\n");
    }
    for (auto* p : w)
      (void)hipFree(p);
    (void)hipFree(x);
    (void)hipFree(y0);
    (void)hipFree(y1);
  }
  // Routed experts: six of 384, a different six per launch so the reads stay
  // DRAM-cold; gate/up share one input, down has one input per slot. Random
  // blocks: the timings do not depend on the values.
  struct Expert {
    const char* name;
    int type, block_bytes, m, k;
    bool per_slot;
  };
  const Expert experts[] = {
      {"iq1s_up", 19, 50, 2304, 5120, false},
      {"iq1s_down", 19, 50, 5120, 2304, true},
      {"iq1m_up", 29, 56, 2304, 5120, false},
      {"iq1m_down", 29, 56, 5120, 2304, true},
      {"iq2xxs_up", 16, 66, 2304, 5120, false},
      {"iq2xxs_down", 16, 66, 5120, 2304, true},
      {"iq2xs_up", 17, 74, 2304, 5120, false},
      {"iq2xs_down", 17, 74, 5120, 2304, true},
      {"iq2s_up", 22, 82, 2304, 5120, false},
      {"iq2s_down", 22, 82, 5120, 2304, true},
      {"iq3xxs_up", 18, 98, 2304, 5120, false},
      {"iq3xxs_down", 18, 98, 5120, 2304, true},
      {"iq3s_down", 21, 110, 5120, 2304, true},
      {"mxfp4_up", 39, 136, 2304, 5120, false},
      {"mxfp4_down", 39, 136, 5120, 2304, true},
      {"q2k_down", 10, 84, 5120, 2304, true},
  };
  constexpr int kExperts = 384;
  constexpr int kRounds = 64;
  std::vector<int32_t> idh(static_cast<std::size_t>(kRounds) * 6);
  for (int r = 0; r < kRounds; ++r)
    for (int j = 0; j < 6; ++j)
      idh[r * 6 + j] = static_cast<int32_t>((r * 6 + j) * 61 % kExperts);
  for (const Expert& e : experts) {
    const std::size_t per_expert =
        static_cast<std::size_t>(e.m) * e.k / 256 * e.block_bytes;
    std::vector<uint8_t> host(per_expert * kExperts);
    for (auto& b : host)
      b = static_cast<uint8_t>(rng());
    std::vector<float> xh(static_cast<std::size_t>(e.per_slot ? 6 : 1) * e.k);
    std::normal_distribution<float> normal;
    for (auto& v : xh)
      v = normal(rng);
    void* w = nullptr;
    float *x = nullptr, *y = nullptr;
    int32_t* ids = nullptr;
    void* table = nullptr;
    (void)hipMalloc(&w, host.size());
    void* w_up = nullptr;  // the fused pass's up matrices
    if (!e.per_slot) {
      (void)hipMalloc(&w_up, host.size());
      (void)hipMemcpy(w_up, host.data(), host.size(), hipMemcpyHostToDevice);
    }
    (void)hipMalloc(&x, xh.size() * sizeof(float));
    (void)hipMalloc(&y, static_cast<std::size_t>(e.m) * 6 * sizeof(float));
    (void)hipMalloc(&ids, idh.size() * sizeof(int32_t));
    (void)hipMalloc(&table, kExperts * sizeof(void*));
    std::vector<const void*> table_host(kExperts);
    for (int expert = 0; expert < kExperts; ++expert)
      table_host[expert] = static_cast<const uint8_t*>(w) +
                           static_cast<std::size_t>(expert) * per_expert;
    (void)hipMemcpy(table, table_host.data(), table_host.size() * sizeof(void*),
                    hipMemcpyHostToDevice);
    (void)hipMemcpy(w, host.data(), host.size(), hipMemcpyHostToDevice);
    (void)hipMemcpy(x, xh.data(), xh.size() * sizeof(float),
                    hipMemcpyHostToDevice);
    (void)hipMemcpy(ids, idh.data(), idh.size() * sizeof(int32_t),
                    hipMemcpyHostToDevice);
    // 0 = mmvq, 1 = FP32 GEMV, 2 = FP32 GEMV over the per-expert pointer
    // table (the streamed store's layout); 2 must match 1 bit for bit.
    // Gate/up shapes add 3 = the fused gate/up SwiGLU pass (this matrix as
    // both), against two mmvq launches (mode 0 twice).
    auto launch = [&](int r, int mode) {
      if (mode == 0) {
        if (e.per_slot)
          ds41_mmq_moe_vec_typed(e.type, w, x, ids + r * 6, y, e.m, e.k, 6,
                                 kExperts, 1, 0);
        else
          ds41_mmq_moe_vec_typed(e.type, w, x, ids + r * 6, y, e.m, e.k, 1,
                                 kExperts, 6, 0);
      } else if (mode == 1)
        ds41_v41_gemv_experts(e.type, w, per_expert, ids + r * 6, 6, x,
                              e.per_slot ? e.k : 0, 1, y, e.m, e.k);
      else if (mode == 2)
        ds41_v41_gemv_experts(e.type, w, per_expert, ids + r * 6, 6, x,
                              e.per_slot ? e.k : 0, 1, y, e.m, e.k,
                              static_cast<const void* const*>(table), 1);
      else
        ds41_v41_gemv_experts_swiglu(e.type, w, w_up, per_expert, ids + r * 6,
                                     6, x, 0, 1, nullptr, 0.0f, y, e.m, e.k);
    };
    std::printf("%-12s %5dx%-5d x6 %5.1f MB", e.name, e.m, e.k,
                6.0 * per_expert / 1e6);
    std::vector<float> reference;
    const int modes = e.per_slot ? 3 : 4;
    for (int mode = 0; mode < modes; ++mode) {
      const char* label = mode == 0   ? "mmvq"
                          : mode == 1 ? "fp32"
                          : mode == 2 ? "table"
                                      : "pair";
      hipEvent_t a, b;
      (void)hipEventCreate(&a);
      (void)hipEventCreate(&b);
      for (int r = 0; r < 8; ++r)
        launch(r, mode);
      (void)hipEventRecord(a, 0);
      for (int r = 0; r < kRounds; ++r)
        launch(r, mode);
      (void)hipEventRecord(b, 0);
      (void)hipEventSynchronize(b);
      float ms = 0;
      (void)hipEventElapsedTime(&ms, a, b);
      const double us = ms * 1000.0 / kRounds;
      const double bytes = (mode == 3 ? 12.0 : 6.0) * per_expert;
      std::printf("  %s %6.1f us %5.1f GB/s", label, us, bytes / us / 1e3);
      (void)hipEventDestroy(a);
      (void)hipEventDestroy(b);
      /* Random blocks can hold NaN scale bits, so compare bit patterns. */
      if (mode == 1)
        reference.resize(static_cast<std::size_t>(e.m) * 6),
            (void)hipMemcpy(reference.data(), y,
                            reference.size() * sizeof(float),
                            hipMemcpyDeviceToHost);
      if (mode == 2) {
        std::vector<float> table_y(static_cast<std::size_t>(e.m) * 6);
        (void)hipMemcpy(table_y.data(), y, table_y.size() * sizeof(float),
                        hipMemcpyDeviceToHost);
        if (memcmp(table_y.data(), reference.data(),
                   table_y.size() * sizeof(float)) != 0)
          std::printf(" TABLE MISMATCH");
      }
    }
    std::printf("\n");
    /* Grouped launches for n tokens (verification batches): top-6 routes
     * per token, each expert's weights read once for its slots; gate/up
     * shapes run the fused SwiGLU pair. Times include no planning. */
    for (const int n : {2, 4, 8, 16}) {
      const int slots = 6 * n;
      std::vector<int32_t> gids(static_cast<std::size_t>(kRounds) * slots);
      std::vector<int> distinct(kRounds);
      for (int r = 0; r < kRounds; ++r) {
        std::vector<bool> used(kExperts);
        for (int t = 0; t < n; ++t) {
          std::vector<bool> mine(kExperts);
          for (int j = 0; j < 6; ++j) {
            int id;
            do
              id = static_cast<int>(rng() % kExperts);
            while (mine[id]);
            mine[id] = true;
            distinct[r] += used[id] ? 0 : 1;
            used[id] = true;
            gids[(static_cast<std::size_t>(r) * n + t) * 6 + j] = id;
          }
        }
      }
      int32_t *dids = nullptr, *plans = nullptr;
      float *gx = nullptr, *gy = nullptr;
      const std::size_t plan_ints = DS41_V41_EXPERT_PLAN_INTS(slots);
      (void)hipMalloc(&dids, gids.size() * sizeof(int32_t));
      (void)hipMalloc(&plans, plan_ints * kRounds * sizeof(int32_t));
      (void)hipMalloc(&gx, static_cast<std::size_t>(slots) * e.k * 4);
      (void)hipMalloc(&gy, static_cast<std::size_t>(slots) * e.m * 4);
      (void)hipMemset(gx, 0, static_cast<std::size_t>(slots) * e.k * 4);
      (void)hipMemcpy(dids, gids.data(), gids.size() * sizeof(int32_t),
                      hipMemcpyHostToDevice);
      for (int r = 0; r < kRounds; ++r)
        ds41_v41_expert_plan(dids + r * slots, slots, plans + r * plan_ints);
      auto run = [&](int r) {
        ds41_v41_gemv_experts_grouped(e.type, w, e.per_slot ? nullptr : w_up,
                                      nullptr, 0.0f, per_expert,
                                      plans + r * plan_ints, slots, n, gx, e.k,
                                      e.per_slot ? 1 : 6, gy, e.m, e.k);
      };
      for (int r = 0; r < 8; ++r)
        run(r);
      hipEvent_t a, b;
      (void)hipEventCreate(&a);
      (void)hipEventCreate(&b);
      (void)hipEventRecord(a, 0);
      for (int r = 0; r < kRounds; ++r)
        run(r);
      (void)hipEventRecord(b, 0);
      (void)hipEventSynchronize(b);
      float ms = 0;
      (void)hipEventElapsedTime(&ms, a, b);
      double experts_read = 0;
      for (const int d : distinct)
        experts_read += d;
      const double us = ms * 1000.0 / kRounds;
      const double bytes =
          experts_read / kRounds * per_expert * (e.per_slot ? 1.0 : 2.0);
      std::printf("%-12s grouped n=%-2d %7.1f us %5.1f GB/s\n", e.name, n, us,
                  bytes / us / 1e3);
      (void)hipEventDestroy(a);
      (void)hipEventDestroy(b);
      (void)hipFree(dids);
      (void)hipFree(plans);
      (void)hipFree(gx);
      (void)hipFree(gy);
    }
    (void)hipFree(w);
    if (w_up)
      (void)hipFree(w_up);
    (void)hipFree(x);
    (void)hipFree(y);
    (void)hipFree(ids);
    (void)hipFree(table);
  }
  ds41_mmq_cleanup();
  return 0;
}
