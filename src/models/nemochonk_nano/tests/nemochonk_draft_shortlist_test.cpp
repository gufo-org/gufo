// Unit tests and benchmarks for NemoChonk Nano's two-stage fused draft-head
// shortlist (ScreenDraftShortlist reusing ScreenMatrix) against the exact Q8_0
// head:
//   1. Recall@1, Recall@16, Recall@64 on outlier-heavy K=3072 hidden states
//      (including NemoChonk's massive-activation channel 2953).
//   2. Chunk-strided ownership and uniqueness of all m emitted IDs.
//   3. 100% bit-exact batch invariance across rows = 1..16.
//   4. Edge cases: zero input, NaN/Inf input, tiny/huge scales, m = 1, m = V,
//      and non-divisible (blocks, m) shapes.
//   5. Optional `--bench`: cold- and warm-MALL latency at V=262,144, K=3072,
//      m=1024/2048 for N = 1, 2, 4, 8, 16.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <gufo/ext/gguf_reader.hpp>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "src/models/nemochonk_nano/hip/nemochonk_draft_head.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_head_screen.hpp"
#include "src/models/nemochonk_nano/hip/nemochonk_kernels.hpp"

namespace hipk = gufo::models::nemochonk::hipk;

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

struct HostQ8 {
  std::vector<std::int8_t> qs;
  std::vector<__half> d;
  int n, k, ldq;
};

HostQ8 MakeHead(int n, int k, std::mt19937& rng) {
  const int ldq = hipk::Q8RowStride(k);
  const int nblk = k / 32;
  HostQ8 h{std::vector<std::int8_t>(static_cast<std::size_t>(n) * ldq, 0),
           std::vector<__half>(static_cast<std::size_t>(n) * nblk), n, k, ldq};
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<float> mean(k);
  for (int i = 0; i < k; ++i)
    mean[i] = 0.25f * nd(rng);
  for (int r = 0; r < n; ++r) {
    const float c = 0.3f + 0.4f * ((r % 13) / 12.f);
    for (int b = 0; b < nblk; ++b) {
      float vals[32], amax = 0.f;
      for (int j = 0; j < 32; ++j) {
        vals[j] = c * mean[b * 32 + j] + nd(rng);
        amax = std::max(amax, std::fabs(vals[j]));
      }
      const float d = amax > 0.f ? amax / 127.f : 1e-4f;
      const __half dh = __float2half(d);
      h.d[static_cast<std::size_t>(r) * nblk + b] = dh;
      const float inv = __half2float(dh) > 0.f ? 1.f / __half2float(dh) : 0.f;
      for (int j = 0; j < 32; ++j) {
        const int q =
            std::clamp(static_cast<int>(std::lrint(vals[j] * inv)), -127, 127);
        h.qs[static_cast<std::size_t>(r) * ldq + b * 32 + j] =
            static_cast<std::int8_t>(q);
      }
    }
  }
  return h;
}

float ExactDot(const HostQ8& h, int row, const float* x) {
  const int nblk = h.k / 32;
  double acc = 0.0;
  for (int b = 0; b < nblk; ++b) {
    const float d = __half2float(h.d[static_cast<std::size_t>(row) * nblk + b]);
    double s = 0.0;
    for (int j = 0; j < 32; ++j)
      s += static_cast<double>(
               h.qs[static_cast<std::size_t>(row) * h.ldq + b * 32 + j]) *
           x[b * 32 + j];
    acc += d * s;
  }
  return static_cast<float>(acc);
}

/// `kN` rows in blocks of 256, emitting `kM` unique candidate IDs per row via
/// fused strided-block two-stage selection.
template<int kN, int kM>
void CheckCorrectness() {
  constexpr int kK = 3072;
  constexpr int kRows = 16;
  constexpr int kBlocks = kN / 256;
  std::mt19937 rng(777);
  const HostQ8 h = MakeHead(kN, kK, rng);

  std::int8_t* d_qs = nullptr;
  __half* d_d = nullptr;
  Hip(hipMalloc(&d_qs, h.qs.size()));
  Hip(hipMalloc(&d_d, h.d.size() * sizeof(__half)));
  Hip(hipMemcpy(d_qs, h.qs.data(), h.qs.size(), hipMemcpyHostToDevice));
  Hip(hipMemcpy(d_d, h.d.data(), h.d.size() * sizeof(__half),
                hipMemcpyHostToDevice));
  const hipk::Q8Matrix w{d_qs, d_d, kN, kK, h.ldq};

  void *d_sketch = nullptr, *d_scratch = nullptr;
  float* d_x = nullptr;
  std::int32_t* d_ids = nullptr;
  Hip(hipMalloc(&d_sketch, hipk::ScreenBytes(kN, kK)));
  Hip(hipMalloc(&d_scratch, hipk::ScreenScratchBytes(kN, hipk::kScreenRows)));
  Hip(hipMalloc(&d_x, static_cast<std::size_t>(kRows) * kK * sizeof(float)));
  Hip(hipMalloc(&d_ids, static_cast<std::size_t>(kRows) * (kN + 32) *
                            sizeof(std::int32_t)));

  std::vector<float> cols(kK, 1.0f), mean(kK, 0.0f);
  cols[2953] = 5.5f;  // simulate massive-activation column scaling
  for (int i = 0; i < kK; ++i)
    mean[i] = 0.05f * std::sin(static_cast<float>(i));
  const hipk::ScreenMatrix screen =
      hipk::BuildScreen(nullptr, w, cols.data(), mean.data(), d_sketch);
  REQUIRE(screen.prefix != nullptr && screen.rest_signs != nullptr,
          "BuildScreen failed");

  // Peaked + massive-activation inputs (including 30x outlier on dim 2953).
  std::normal_distribution<float> nd(0.f, 0.25f);
  std::vector<float> hx(static_cast<std::size_t>(kRows) * kK);
  for (int r = 0; r < kRows; ++r) {
    float* xr = &hx[static_cast<std::size_t>(r) * kK];
    std::fill(xr, xr + kK, 0.f);
    for (int p = 0; p < 16; ++p) {
      // Spread hot tokens across blocks, with several close together.
      const int tok = (r * 313 + p * 89 + (p < 4 ? p * 257 : 0)) % kN;
      const float amp = 0.35f - 0.012f * p;
      const int nblk = kK / 32;
      for (int b = 0; b < nblk; ++b) {
        const float d =
            __half2float(h.d[static_cast<std::size_t>(tok) * nblk + b]);
        for (int j = 0; j < 32; ++j)
          xr[b * 32 + j] +=
              amp * d *
              static_cast<float>(
                  h.qs[static_cast<std::size_t>(tok) * h.ldq + b * 32 + j]);
      }
    }
    for (int i = 0; i < kK; ++i)
      xr[i] += nd(rng);
    xr[2953] += 30.0f * ((r & 1) ? 1.f : -1.f);
  }
  Hip(hipMemcpy(d_x, hx.data(), hx.size() * sizeof(float),
                hipMemcpyHostToDevice));

  // Batch of 16 rows.
  hipk::ScreenDraftShortlist(nullptr, screen, d_x, kK, kRows, kM, d_scratch,
                             d_ids, kM);
  Hip(hipDeviceSynchronize());
  std::vector<std::int32_t> batch_ids(static_cast<std::size_t>(kRows) * kM);
  Hip(hipMemcpy(batch_ids.data(), d_ids,
                batch_ids.size() * sizeof(std::int32_t),
                hipMemcpyDeviceToHost));

  // Verify strided-block chunk ownership for every emitted candidate.
  const int n_chunks = std::min(kBlocks, std::max(1, (kM + 3) / 4));
  const int base_out = kM / n_chunks;
  const int rem = kM % n_chunks;
  for (int r = 0; r < kRows; ++r) {
    const std::int32_t* ids = &batch_ids[static_cast<std::size_t>(r) * kM];
    int pos = 0;
    for (int c = 0; c < n_chunks; ++c) {
      const int out_c = base_out + (c < rem ? 1 : 0);
      for (int j = 0; j < out_c; ++j, ++pos) {
        const int id = ids[pos];
        REQUIRE(id >= 0 && id < kN, "row %d pos %d OOB id=%d", r, pos, id);
        if (id >= 0 && id < kN) {
          REQUIRE((id / 256) % n_chunks == c,
                  "row %d chunk %d got id=%d (blk=%d, mod=%d)", r, c, id,
                  id / 256, (id / 256) % n_chunks);
        }
      }
    }
    REQUIRE(pos == kM, "row %d expected %d total slots, checked %d", r, kM,
            pos);
  }

  // Verify uniqueness, range, and 100% bit-exact batch invariance vs rows == 1.
  int hit1 = 0, hit16 = 0;
  for (int r = 0; r < kRows; ++r) {
    hipk::ScreenDraftShortlist(nullptr, screen,
                               d_x + static_cast<std::size_t>(r) * kK, kK, 1,
                               kM, d_scratch, d_ids, kM);
    Hip(hipDeviceSynchronize());
    std::vector<std::int32_t> single(kM);
    Hip(hipMemcpy(single.data(), d_ids, kM * sizeof(std::int32_t),
                  hipMemcpyDeviceToHost));
    std::unordered_set<int> uniq;
    for (int j = 0; j < kM; ++j) {
      const int id = batch_ids[static_cast<std::size_t>(r) * kM + j];
      REQUIRE(id == single[j], "row %d pos %d batch=%d single=%d", r, j, id,
              single[j]);
      REQUIRE(id >= 0 && id < kN, "row %d OOB id=%d", r, id);
      uniq.insert(id);
    }
    REQUIRE(static_cast<int>(uniq.size()) == kM,
            "row %d expected %d unique ids, got %zu", r, kM, uniq.size());

    // Compare against exact top-16.
    std::vector<float> exact(kN);
    for (int v = 0; v < kN; ++v)
      exact[v] = ExactDot(h, v, &hx[static_cast<std::size_t>(r) * kK]);
    std::vector<int> order(kN);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(
        order.begin(), order.begin() + 16, order.end(), [&](int a, int b) {
          return exact[a] > exact[b] || (exact[a] == exact[b] && a < b);
        });
    if (uniq.count(order[0]))
      ++hit1;
    for (int j = 0; j < 16; ++j)
      if (uniq.count(order[j]))
        ++hit16;
  }
  const double r1 = 100.0 * hit1 / kRows;
  const double r16 = 100.0 * hit16 / (16 * kRows);
  std::printf(
      "NemoChonk ScreenDraftShortlist V=%d K=%d M=%d: R@1=%.1f%% R@16=%.1f%%\n",
      kN, kK, kM, r1, r16);
  REQUIRE(r1 >= 93.0, "R@1 too low: %.1f%%", r1);
  REQUIRE(r16 >= 85.0, "R@16 too low: %.1f%%", r16);

  // Verify batch invariance across all tile sizes (kT = 1, 2, 4, 8 and partial
  // tiles).
  for (int bsz : {2, 3, 4, 5, 7, 8, 9, 11}) {
    hipk::ScreenDraftShortlist(nullptr, screen, d_x, kK, bsz, kM, d_scratch,
                               d_ids, kM);
    Hip(hipDeviceSynchronize());
    std::vector<std::int32_t> sub_ids(static_cast<std::size_t>(bsz) * kM);
    Hip(hipMemcpy(sub_ids.data(), d_ids, sub_ids.size() * sizeof(std::int32_t),
                  hipMemcpyDeviceToHost));
    for (int r = 0; r < bsz; ++r) {
      for (int j = 0; j < kM; ++j) {
        const int id = sub_ids[static_cast<std::size_t>(r) * kM + j];
        const int ref = batch_ids[static_cast<std::size_t>(r) * kM + j];
        REQUIRE(id == ref, "bsz=%d row %d pos %d got=%d ref=%d", bsz, r, j, id,
                ref);
      }
    }
  }

  // Exercise all fast-path bpc values (1, 2, 3, 4), non-divisible multi-block
  // general paths with rem != 0 (e.g. 99, 101), boundary m = 1 / m = kN, and
  // non-tight ld_ids > m, verifying chunk ownership, uniqueness, and batch
  // invariance against rows == 1.
  std::vector<int> m_alts = {1, 99, 101, kN};
  for (int bpc : {1, 2, 3, 4}) {
    if (kBlocks % bpc == 0)
      m_alts.push_back((kBlocks / bpc) * 4);
  }
  for (int m_alt : m_alts) {
    if (m_alt < 1 || m_alt > kN)
      continue;
    const int ld = m_alt + 17;
    const int n_ch = std::min(kBlocks, std::max(1, (m_alt + 3) / 4));
    const int b_out = m_alt / n_ch;
    const int r_out = m_alt % n_ch;
    hipk::ScreenDraftShortlist(nullptr, screen, d_x, kK, 3, m_alt, d_scratch,
                               d_ids, ld);
    Hip(hipDeviceSynchronize());
    std::vector<std::int32_t> alt(static_cast<std::size_t>(3) * ld);
    Hip(hipMemcpy(alt.data(), d_ids, alt.size() * sizeof(std::int32_t),
                  hipMemcpyDeviceToHost));
    for (int r = 0; r < 3; ++r) {
      hipk::ScreenDraftShortlist(nullptr, screen,
                                 d_x + static_cast<std::size_t>(r) * kK, kK, 1,
                                 m_alt, d_scratch, d_ids, ld);
      Hip(hipDeviceSynchronize());
      std::vector<std::int32_t> alt1(ld);
      Hip(hipMemcpy(alt1.data(), d_ids, ld * sizeof(std::int32_t),
                    hipMemcpyDeviceToHost));
      std::unordered_set<int> u;
      int pos = 0;
      for (int c = 0; c < n_ch; ++c) {
        const int out_c = b_out + (c < r_out ? 1 : 0);
        for (int j = 0; j < out_c; ++j, ++pos) {
          const int id = alt[static_cast<std::size_t>(r) * ld + pos];
          REQUIRE(id == alt1[pos], "m=%d row %d pos %d batch=%d single=%d",
                  m_alt, r, pos, id, alt1[pos]);
          REQUIRE(id >= 0 && id < kN, "m=%d row %d bad id %d", m_alt, r, id);
          if (id >= 0 && id < kN)
            REQUIRE((id / 256) % n_ch == c, "m=%d row %d chunk %d bad id %d",
                    m_alt, r, c, id);
          u.insert(id);
        }
      }
      REQUIRE(static_cast<int>(u.size()) == m_alt,
              "m=%d row %d expected %d unique ids, got %zu", m_alt, r, m_alt,
              u.size());
    }
  }

  // Edge cases: all-zero, NaN/Inf, tiny subnormal (1e-38), huge (1e20, 1e37).
  constexpr int kEdgeRows = 5;
  std::vector<float> edge(kEdgeRows * kK, 0.f);
  edge[1 * kK + 0] = std::numeric_limits<float>::quiet_NaN();
  edge[1 * kK + 1] = std::numeric_limits<float>::infinity();
  edge[1 * kK + 2] = 1.0f;
  for (int i = 0; i < kK; ++i) {
    edge[2 * kK + i] = hx[i] * 1e-38f;
    edge[3 * kK + i] = hx[i] * 1e20f;
    edge[4 * kK + i] = hx[i] * 1e37f;
  }
  Hip(hipMemcpy(d_x, edge.data(), edge.size() * sizeof(float),
                hipMemcpyHostToDevice));
  hipk::ScreenDraftShortlist(nullptr, screen, d_x, kK, kEdgeRows, kM, d_scratch,
                             d_ids, kM);
  Hip(hipDeviceSynchronize());
  std::vector<std::int32_t> eids(kEdgeRows * kM);
  Hip(hipMemcpy(eids.data(), d_ids, eids.size() * sizeof(std::int32_t),
                hipMemcpyDeviceToHost));
  for (int r = 0; r < kEdgeRows; ++r) {
    std::unordered_set<int> u;
    for (int j = 0; j < kM; ++j) {
      const int id = eids[r * kM + j];
      REQUIRE(id >= 0 && id < kN, "edge row %d bad id %d", r, id);
      u.insert(id);
    }
    REQUIRE(static_cast<int>(u.size()) == kM, "edge row %d dupes %zu", r,
            u.size());
  }
  // Verify extreme-magnitude rows preserve top-1 recall (no overflow fallback).
  {
    std::vector<float> exact0(kN);
    for (int v = 0; v < kN; ++v)
      exact0[v] = ExactDot(h, v, &hx[0]);
    const int best0 = static_cast<int>(
        std::max_element(exact0.begin(), exact0.end()) - exact0.begin());
    for (int r : {2, 3, 4}) {
      std::unordered_set<int> u(&eids[r * kM], &eids[(r + 1) * kM]);
      REQUIRE(u.count(best0) == 1, "scaled edge row %d lost top-1 token %d", r,
              best0);
    }
  }

  (void)hipFree(d_qs);
  (void)hipFree(d_d);
  (void)hipFree(d_sketch);
  (void)hipFree(d_scratch);
  (void)hipFree(d_x);
  (void)hipFree(d_ids);
}

void BenchFull() {
  constexpr int kV = 262144, kK = 3072, kM = 2048;
  const int ldq = hipk::Q8RowStride(kK);
  std::mt19937 rng(42);
  std::normal_distribution<float> nd(0.f, 1.f);

  std::int8_t* d_qs = nullptr;
  __half* d_d = nullptr;
  Hip(hipMalloc(&d_qs, static_cast<std::size_t>(kV) * ldq));
  Hip(hipMalloc(&d_d,
                static_cast<std::size_t>(kV) * (kK / 32) * sizeof(__half)));
  std::vector<std::int8_t> h_qs(static_cast<std::size_t>(kV) * ldq);
  for (auto& v : h_qs)
    v = static_cast<std::int8_t>((rng() % 251) - 125);
  std::vector<__half> h_d(static_cast<std::size_t>(kV) * (kK / 32),
                          __float2half(0.0156f));
  Hip(hipMemcpy(d_qs, h_qs.data(), h_qs.size(), hipMemcpyHostToDevice));
  Hip(hipMemcpy(d_d, h_d.data(), h_d.size() * sizeof(__half),
                hipMemcpyHostToDevice));
  const hipk::Q8Matrix w{d_qs, d_d, kV, kK, ldq};

  // Build ScreenMatrix (already present in NemoChonk Engine).
  void *d_sketch = nullptr, *d_scratch = nullptr;
  Hip(hipMalloc(&d_sketch, hipk::ScreenBytes(kV, kK)));
  Hip(hipMalloc(&d_scratch, hipk::ScreenScratchBytes(kV, hipk::kScreenRows)));
  std::vector<float> cols(kK, 1.0f), mean(kK, 0.01f);
  const hipk::ScreenMatrix screen =
      hipk::BuildScreen(nullptr, w, cols.data(), mean.data(), d_sketch);

  // 64 MiB MALL flush buffer for cold-cache measurement.
  void* d_flush = nullptr;
  Hip(hipMalloc(&d_flush, 64ull << 20));
  float *d_x = nullptr, *d_logits = nullptr;
  std::int32_t* d_ids = nullptr;
  std::vector<float> hx(16 * kK);
  for (auto& v : hx)
    v = nd(rng);
  Hip(hipMalloc(&d_x, hx.size() * 4));
  Hip(hipMemcpy(d_x, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
  Hip(hipMalloc(&d_logits, static_cast<std::size_t>(16) * kM * 4));
  Hip(hipMalloc(&d_ids, static_cast<std::size_t>(16) * kM * 4));

  hipEvent_t a, b;
  Hip(hipEventCreate(&a));
  Hip(hipEventCreate(&b));
  std::printf("\n[BENCH NemoChonk V=%d K=%d (cold vs warm MALL)]\n", kV, kK);
  for (int N : {1, 2, 4, 8, 16}) {
    auto bench = [&](auto&& fn, bool cold) {
      for (int i = 0; i < 3; ++i)
        fn();
      Hip(hipDeviceSynchronize());
      std::vector<float> us;
      for (int i = 0; i < 15; ++i) {
        if (cold)
          Hip(hipMemsetAsync(d_flush, i & 0xff, 64ull << 20, nullptr));
        Hip(hipEventRecord(a));
        fn();
        Hip(hipEventRecord(b));
        Hip(hipEventSynchronize(b));
        float ms = 0;
        Hip(hipEventElapsedTime(&ms, a, b));
        us.push_back(ms * 1000.f);
      }
      std::sort(us.begin(), us.end());
      return us[us.size() / 2];
    };
    auto s1_1k = [&] {
      hipk::ScreenDraftShortlist(nullptr, screen, d_x, kK, N, 1024, d_scratch,
                                 d_ids, 1024);
    };
    auto tot_1k = [&] {
      s1_1k();
      if (N == 1)
        hipk::GatherGemvQ8(nullptr, w, d_ids, 1024, d_x, d_logits);
      else
        hipk::GatherGemvQ8Lanes(nullptr, w, d_ids, 1024, d_x, kK, N, d_logits);
    };
    auto tot_2k = [&] {
      hipk::ScreenDraftShortlist(nullptr, screen, d_x, kK, N, kM, d_scratch,
                                 d_ids, kM);
      if (N == 1)
        hipk::GatherGemvQ8(nullptr, w, d_ids, kM, d_x, d_logits);
      else
        hipk::GatherGemvQ8Lanes(nullptr, w, d_ids, kM, d_x, kK, N, d_logits);
    };
    std::printf(
        "  N=%2d: COLD S1=%6.1f  M1024+S2=%6.1f  M2048+S2=%6.1f us | "
        "WARM S1=%6.1f  M1024+S2=%6.1f  M2048+S2=%6.1f us\n",
        N, bench(s1_1k, true), bench(tot_1k, true), bench(tot_2k, true),
        bench(s1_1k, false), bench(tot_1k, false), bench(tot_2k, false));
  }

  (void)hipEventDestroy(a);
  (void)hipEventDestroy(b);
  (void)hipFree(d_flush);
  (void)hipFree(d_qs);
  (void)hipFree(d_d);
  (void)hipFree(d_sketch);
  (void)hipFree(d_scratch);
  (void)hipFree(d_x);
  (void)hipFree(d_logits);
  (void)hipFree(d_ids);
}

void BenchRealModel(const std::string& path) {
  std::string err;
  gufo::core::GgufOpenOptions opt;
  opt.allow_unsized_tensors = true;
  auto r = gufo::core::GgufReader::OpenFile(path, &err, opt);
  if (!r) {
    std::fprintf(stderr, "open %s: %s\n", path.c_str(), err.c_str());
    std::exit(1);
  }
  const auto* out_t = r->FindTensor("output.weight");
  const auto* norm_t = r->FindTensor("output_norm.weight");
  REQUIRE(out_t != nullptr && norm_t != nullptr, "missing output tensors");
  if (!out_t || !norm_t)
    return;
  constexpr int V = 262144, K = 3072, nblk = K / 32, M = 2048, R = 16;
  const int ldq = hipk::Q8RowStride(K);
  std::vector<std::int8_t> h_qs(static_cast<std::size_t>(V) * ldq, 0);
  std::vector<__half> h_d(static_cast<std::size_t>(V) * nblk);
  const auto* raw = static_cast<const std::uint8_t*>(out_t->data);
  for (int row = 0; row < V; ++row) {
    for (int b = 0; b < nblk; ++b) {
      const std::uint8_t* blk =
          raw + (static_cast<std::size_t>(row) * nblk + b) * 34;
      __half dh;
      std::memcpy(&dh, blk, 2);
      h_d[static_cast<std::size_t>(row) * nblk + b] = dh;
      std::memcpy(&h_qs[static_cast<std::size_t>(row) * ldq + b * 32], blk + 2,
                  32);
    }
  }
  std::int8_t* d_qs = nullptr;
  __half* d_d = nullptr;
  Hip(hipMalloc(&d_qs, h_qs.size()));
  Hip(hipMalloc(&d_d, h_d.size() * 2));
  Hip(hipMemcpy(d_qs, h_qs.data(), h_qs.size(), hipMemcpyHostToDevice));
  Hip(hipMemcpy(d_d, h_d.data(), h_d.size() * 2, hipMemcpyHostToDevice));
  const hipk::Q8Matrix w{d_qs, d_d, V, K, ldq};

  void *d_sketch = nullptr, *d_scratch = nullptr;
  Hip(hipMalloc(&d_sketch, hipk::ScreenBytes(V, K)));
  Hip(hipMalloc(&d_scratch, hipk::ScreenScratchBytes(V, hipk::kScreenRows)));
  auto* energy = static_cast<float*>(d_scratch);
  hipk::ColumnEnergy(nullptr, w, energy, energy + K);
  std::vector<float> col(K), mean(K), gain(K);
  Hip(hipMemcpy(col.data(), energy, K * 4, hipMemcpyDeviceToHost));
  Hip(hipMemcpy(mean.data(), energy + K, K * 4, hipMemcpyDeviceToHost));
  std::memcpy(gain.data(), norm_t->data, K * 4);
  constexpr float kGain = 2.36f, kCol = 0.676f;
  constexpr std::pair<int, float> kOutliers[] = {
      {2953, 31.1f}, {2643, 5.65f}, {1573, 4.02f}, {729, 3.25f},
      {662, 3.18f},  {2186, 3.06f}, {466, 2.90f},  {1721, 2.77f}};
  for (int i = 0; i < K; ++i) {
    const float rms = std::sqrt(col[i] * 16.0f / V);
    col[i] = std::sqrt(std::pow(std::abs(gain[i]), kGain) *
                       std::pow(rms, kCol - 1.0f));
  }
  for (const auto& [i, rat] : kOutliers)
    col[i] *= std::sqrt(rat);
  std::vector<float> srt = col;
  std::nth_element(srt.begin(), srt.begin() + K / 2, srt.end());
  const float med = srt[K / 2];
  for (float& f : col)
    f = std::clamp(f / med, 1.f / 32.f, 32.f);
  for (int i = 0; i < K; ++i)
    mean[i] *= col[i];
  const auto screen =
      hipk::BuildScreen(nullptr, w, col.data(), mean.data(), d_sketch);

  std::mt19937 rng(123);
  std::normal_distribution<float> nd(0.f, 0.35f);
  std::vector<float> hx(R * K);
  for (int t = 0; t < R; ++t) {
    float* x = &hx[t * K];
    std::fill(x, x + K, 0.f);
    for (int p = 0; p < 12; ++p) {
      const int tok =
          p < 4 ? (t * 19 + p * 7 + 10) : (t * 7919 + p * 313 + 500) % V;
      const float amp = 2.0f * std::pow(0.88f, p);
      for (int b = 0; b < nblk; ++b) {
        const float d =
            __half2float(h_d[static_cast<std::size_t>(tok) * nblk + b]);
        for (int j = 0; j < 32; ++j)
          x[b * 32 + j] +=
              amp * d * h_qs[static_cast<std::size_t>(tok) * ldq + b * 32 + j];
      }
    }
    for (int i = 0; i < K; ++i)
      x[i] = (x[i] + nd(rng)) * gain[i];
    x[2953] += 31.1f * ((t & 1) ? 1.f : -1.f);
  }
  float *d_x = nullptr, *d_exact = nullptr;
  std::int32_t* d_ids = nullptr;
  Hip(hipMalloc(&d_x, hx.size() * 4));
  Hip(hipMemcpy(d_x, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
  Hip(hipMalloc(&d_exact, static_cast<std::size_t>(R) * V * 4));
  Hip(hipMalloc(&d_ids, static_cast<std::size_t>(R) * M * 4));

  hipk::GemvQ8(nullptr, w, d_x, K, d_exact, V, R, hipk::Epilogue::kStore);
  Hip(hipDeviceSynchronize());
  std::vector<float> exact(static_cast<std::size_t>(R) * V);
  Hip(hipMemcpy(exact.data(), d_exact, exact.size() * 4,
                hipMemcpyDeviceToHost));

  std::printf("\n[REAL NemoChonk output.weight V=%d K=%d]\n", V, K);
  for (int m_eval : {1024, 2048}) {
    hipk::ScreenDraftShortlist(nullptr, screen, d_x, K, R, m_eval, d_scratch,
                               d_ids, m_eval);
    Hip(hipDeviceSynchronize());
    std::vector<std::int32_t> ip(static_cast<std::size_t>(R) * m_eval);
    Hip(hipMemcpy(ip.data(), d_ids, ip.size() * 4, hipMemcpyDeviceToHost));
    int r1 = 0, r16 = 0, r64 = 0;
    for (int t = 0; t < R; ++t) {
      const float* ex = &exact[static_cast<std::size_t>(t) * V];
      std::vector<int> ord(V);
      std::iota(ord.begin(), ord.end(), 0);
      std::partial_sort(ord.begin(), ord.begin() + 64, ord.end(),
                        [&](int a, int b) { return ex[a] > ex[b]; });
      std::unordered_set<int> sp(&ip[static_cast<std::size_t>(t) * m_eval],
                                 &ip[static_cast<std::size_t>(t + 1) * m_eval]);
      r1 += static_cast<int>(sp.count(ord[0]));
      for (int j = 0; j < 16; ++j)
        r16 += static_cast<int>(sp.count(ord[j]));
      for (int j = 0; j < 64; ++j)
        r64 += static_cast<int>(sp.count(ord[j]));
    }
    std::printf(
        "  ScreenDraftShortlist (768+1024d, M=%4d): R@1=%.1f%%  R@16=%.1f%%  "
        "R@64=%.1f%%\n",
        m_eval, 100.0 * r1 / R, 100.0 * r16 / (16 * R), 100.0 * r64 / (64 * R));
  }

  (void)hipFree(d_qs);
  (void)hipFree(d_d);
  (void)hipFree(d_sketch);
  (void)hipFree(d_scratch);
  (void)hipFree(d_x);
  (void)hipFree(d_exact);
  (void)hipFree(d_ids);
}

}  // namespace

int main(int argc, char** argv) {
  bool bench = false;
  std::string model;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--bench")
      bench = true;
    else if (std::string(argv[i]) == "--model" && i + 1 < argc)
      model = argv[++i];
  }
  CheckCorrectness<8192, 256>();    // 32 blocks: general single-block path
  CheckCorrectness<24576, 128>();   // 96 blocks: exercises bpc = 1, 2, 3, 4
  CheckCorrectness<25600, 1024>();  // 100 blocks: uneven general path
  CheckCorrectness<32768, 128>();   // 128 blocks: fast 4-bpc path (0.39% ratio)
  if (bench)
    BenchFull();
  if (!model.empty())
    BenchRealModel(model);
  if (g_fail != 0) {
    std::fprintf(stderr, "%d failure(s)\n", g_fail);
    return 1;
  }
  std::printf("ALL PASS\n");
  return 0;
}
