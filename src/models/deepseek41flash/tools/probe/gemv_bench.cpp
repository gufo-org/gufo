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

/* The routed experts of a pair's rank as MXFP4 and as DS41_V41_MXFP4_ROWS, for
 * 1 to 6 tokens: gate and up, then the down projection. */
int PackedRows() {
  constexpr int kExperts = 192, kUsed = 6, kRounds = 48;
  std::mt19937 rng(11);
  for (const bool down : {false, true}) {
    const uint32_t m = down ? 2560 : 1152, k = down ? 2304 : 5120;
    const uint64_t rows = uint64_t{m} * kExperts;
    const uint64_t bytes[2] = {uint64_t{m} * k / 32 * 17,
                               uint64_t{m} * DS41_V41_MXFP4_ROW_BYTES(k)};
    std::vector<uint8_t> host(rows * k / 32 * 17);
    for (std::size_t i = 0; i < host.size(); ++i)
      host[i] = static_cast<uint8_t>(i % 17 ? rng() : 120 + rng() % 4);
    void* w[2][2] = {};
    uint32_t* misfits = nullptr;
    (void)hipMalloc(&misfits, sizeof(*misfits));
    for (int part = 0; part < 2 - down; ++part) {
      (void)hipMalloc(&w[0][part], host.size());
      (void)hipMalloc(&w[1][part], bytes[1] * kExperts);
      (void)hipMemcpy(w[0][part], host.data(), host.size(),
                      hipMemcpyHostToDevice);
      if (ds41_v41_pack_mxfp4(w[0][part], w[1][part], rows, k, misfits,
                              nullptr) != 0)
        return 1;
    }
    (void)hipFree(misfits);
    for (const int n : {1, 2, 3, 4, 6}) {
      const uint32_t slots = static_cast<uint32_t>(n * kUsed);
      std::vector<int32_t> ids(static_cast<std::size_t>(kRounds) * slots);
      for (std::size_t i = 0; i < ids.size(); ++i)
        ids[i] = static_cast<int32_t>(i * 61 % kExperts);
      constexpr std::size_t kPlan =
          DS41_V41_EXPERT_PLAN_INTS(DS41_V41_EXPERT_PLAN_SLOTS);
      int32_t *dids = nullptr, *plan = nullptr;
      float *x = nullptr, *y = nullptr;
      (void)hipMalloc(&dids, ids.size() * sizeof(int32_t));
      (void)hipMalloc(&plan, kRounds * kPlan * sizeof(int32_t));
      (void)hipMalloc(&x, std::size_t{slots} * k * sizeof(float));
      (void)hipMalloc(&y, std::size_t{slots} * m * sizeof(float));
      (void)hipMemset(x, 0, std::size_t{slots} * k * sizeof(float));
      (void)hipMemcpy(dids, ids.data(), ids.size() * sizeof(int32_t),
                      hipMemcpyHostToDevice);
      for (int r = 0; r < kRounds; ++r)
        (void)ds41_v41_expert_plan(dids + r * slots, slots, plan + r * kPlan);
      double us[2] = {};
      for (int turn = 0; turn < 4; ++turn) {
        const int i = turn % 2;
        const int type = i ? DS41_V41_MXFP4_ROWS : 39;
        hipEvent_t a, b;
        (void)hipEventCreate(&a);
        (void)hipEventCreate(&b);
        (void)hipEventRecord(a, 0);
        for (int r = 0; r < kRounds; ++r) {
          if (n > 1)
            (void)ds41_v41_gemv_experts_grouped(
                type, w[i][0], w[i][1], nullptr, down ? 0.0f : 10.0f, bytes[i],
                plan + r * kPlan, slots, n, x, k, down ? 1 : kUsed, y, m, k);
          else if (down)
            (void)ds41_v41_gemv_experts(type, w[i][0], bytes[i],
                                        dids + r * slots, slots, x, k, 1, y, m,
                                        k);
          else
            (void)ds41_v41_gemv_experts_swiglu(type, w[i][0], w[i][1], bytes[i],
                                               dids + r * slots, slots, x, 0, 1,
                                               nullptr, 10.0f, y, m, k);
        }
        (void)hipEventRecord(b, 0);
        (void)hipEventSynchronize(b);
        float ms = 0;
        (void)hipEventElapsedTime(&ms, a, b);
        us[i] = ms * 1000.0 / kRounds;
      }
      const double read = static_cast<double>(slots) * (2 - down);
      std::printf(
          "%-7s n=%d  MXFP4 %7.1f us %5.1f GB/s  rows %7.1f us %5.1f GB/s  "
          "%+.1f%%\n",
          down ? "down" : "gate/up", n, us[0], read * bytes[0] / us[0] / 1e3,
          us[1], read * bytes[1] / us[1] / 1e3, 100.0 * (us[1] / us[0] - 1.0));
      for (void* p : {static_cast<void*>(dids), static_cast<void*>(plan),
                      static_cast<void*>(x), static_cast<void*>(y)})
        (void)hipFree(p);
    }
    for (auto& type : w)
      for (void* p : type)
        (void)hipFree(p);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (ds41_mmq_init(0) != 0)
    return 1;
  Dense dense = {13, 176, 256, 0};
  if (argc > 1 && std::strcmp(argv[1], "draft_head") == 0) {
    /* The DSpark draft head (129280 x 5120, sketched from random Q8_0) at the
     * widths its kernel has. */
    constexpr uint32_t m = 129280, k = 5120;
    std::mt19937 rng(7);
    std::vector<uint8_t> q8(static_cast<std::size_t>(m) * k / 32 * 34);
    for (std::size_t i = 0; i < q8.size(); ++i)
      q8[i] =
          static_cast<uint8_t>(i % 34 < 2 ? (i % 34 ? 0x20 : rng()) : rng());
    const std::size_t head_bytes = ds41_v41_draft_head_bytes(m, k);
    void *src = nullptr, *head = nullptr;
    float *x = nullptr, *y = nullptr;
    const uint32_t widths[] = {1, 5, 10, 20};
    (void)hipMalloc(&src, q8.size());
    (void)hipMalloc(&head, head_bytes);
    (void)hipMalloc(&x, 20ull * k * 4);
    (void)hipMalloc(&y, 20ull * m * 4);
    (void)hipMemset(x, 0, 20ull * k * 4);
    (void)hipMemcpy(src, q8.data(), q8.size(), hipMemcpyHostToDevice);
    if (ds41_v41_draft_head_encode(8, src, head, m, k) != 0)
      return 1;
    for (const uint32_t n : widths) {
      for (int r = 0; r < 4; ++r)
        (void)ds41_v41_draft_head(head, x, y, m, k, n);
      hipEvent_t a, b;
      (void)hipEventCreate(&a);
      (void)hipEventCreate(&b);
      constexpr int kReps = 32;
      (void)hipEventRecord(a, 0);
      for (int r = 0; r < kReps; ++r)
        (void)ds41_v41_draft_head(head, x, y, m, k, n);
      (void)hipEventRecord(b, 0);
      (void)hipEventSynchronize(b);
      float ms = 0;
      (void)hipEventElapsedTime(&ms, a, b);
      const double us = ms * 1000.0 / kReps;
      std::printf("draft head n=%-2u %8.1f us %6.1f GB/s\n", n, us,
                  head_bytes / us / 1e3);
    }
    return 0;
  }
  if (argc > 1 && std::strcmp(argv[1], "mxfp4_rows") == 0)
    return PackedRows();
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
