// Unit tests and microbenchmarks for the DFlash2 PopSieve Hadamard 1-bit
// shortlist (src/runtime/speculative/dflash2/dflash2_popsieve.{hpp,hip}):
//   1. Exact Top-1 and Top-16 recall on outlier-heavy hidden states (both
//      Shape2304x8 and Shape2048x16) against exact Q8_0 logits.
//   2. Bit-exact batch invariance across rows = 1, 2, 4, 7, 8, 15, 28, 56, 64.
//   3. Edge cases: tiny vocab (32), non-multiple vocab (1001), zero and
//      NaN/Inf inputs, out-of-range Rescore/Top16OfList handling.
//   4. Optional `--bench`: Stage-1 + Stage-2 + Top16 latency at Inkling-2-Mini
//      (V=200,058, E=2304) and LFM3 (V=65,536, E=2048) shapes vs Q2_K + TopK
//      and full Q8_0.
#include "src/runtime/speculative/dflash2/dflash2_popsieve.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

#include "src/runtime/speculative/dflash2/dflash2_drafter_kernels.hpp"
#include "src/runtime/speculative/dflash2/dflash2_drafter_q8.hpp"

namespace d2 = gufo::speculative::dflash2;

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

void F2H(float f, std::uint8_t* p) {
  const __half h = __float2half(f);
  std::memcpy(p, &h, 2);
}

float H2F(const std::uint8_t* p) {
  __half h;
  std::memcpy(&h, p, 2);
  return __half2float(h);
}

// Build a synthetic Q8_0 head with shared mean direction + random variance so
// it exercises both mean subtraction and Hadamard rotation.
std::vector<std::uint8_t> MakeQ8Head(int vocab, int embd, std::mt19937& rng) {
  const int nblk = embd / 32;
  std::vector<float> mean(embd);
  std::normal_distribution<float> nd(0.f, 0.35f);
  for (int i = 0; i < embd; ++i)
    mean[i] = nd(rng);
  std::vector<std::uint8_t> out(static_cast<std::size_t>(vocab) * nblk * 34);
  std::normal_distribution<float> wdist(0.f, 1.f);
  for (int r = 0; r < vocab; ++r) {
    const float c = 0.25f + 0.5f * ((r % 17) / 16.0f);
    for (int b = 0; b < nblk; ++b) {
      float vals[32];
      float amax = 0.f;
      for (int j = 0; j < 32; ++j) {
        vals[j] = c * mean[b * 32 + j] + wdist(rng);
        amax = std::max(amax, std::fabs(vals[j]));
      }
      const float d = amax > 0.f ? amax / 127.f : 1e-4f;
      const float inv = 1.f / d;
      std::uint8_t* blk =
          out.data() + (static_cast<std::size_t>(r) * nblk + b) * 34;
      F2H(d, blk);
      const float dh = H2F(blk);
      for (int j = 0; j < 32; ++j) {
        const int q = std::clamp(
            static_cast<int>(std::lrint(vals[j] * (dh > 0.f ? 1.f / dh : inv))),
            -127, 127);
        blk[2 + j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
      }
    }
  }
  return out;
}

std::vector<float> DequantRow(const std::vector<std::uint8_t>& w, int row,
                              int embd) {
  const int nblk = embd / 32;
  std::vector<float> out(embd);
  for (int b = 0; b < nblk; ++b) {
    const std::uint8_t* blk =
        w.data() + (static_cast<std::size_t>(row) * nblk + b) * 34;
    const float d = H2F(blk);
    for (int j = 0; j < 32; ++j)
      out[b * 32 + j] = d * static_cast<std::int8_t>(blk[2 + j]);
  }
  return out;
}

// Create realistic multi-peak + outlier-heavy inputs (12x RMS outlier channels,
// plus 16 peaked candidate tokens with decaying weights, simulating real
// pre-LM-head hidden states).
std::vector<_Float16> MakeOutlierInputs(const std::vector<std::uint8_t>& w,
                                        int vocab, int embd, int rows,
                                        std::mt19937& rng) {
  std::normal_distribution<float> nd(0.f, 0.25f);
  std::vector<_Float16> x(static_cast<std::size_t>(rows) * embd);
  const int n_peaks = std::min(16, vocab);
  for (int r = 0; r < rows; ++r) {
    std::vector<float> acc(embd, 0.f);
    for (int p = 0; p < n_peaks; ++p) {
      const int target = (r * 997 + p * 67 + 13) % vocab;
      const auto wt = DequantRow(w, target, embd);
      const float amp = 0.35f - 0.012f * p;
      for (int i = 0; i < embd; ++i)
        acc[i] += amp * wt[i];
    }
    for (int i = 0; i < embd; ++i) {
      float v = acc[i] + nd(rng);
      if (i == 7 || i == 519 || i == 1777)
        v += 12.0f * ((r & 1) ? 1.f : -1.f);
      x[static_cast<std::size_t>(r) * embd + i] = static_cast<_Float16>(v);
    }
  }
  return x;
}

template<class S>
void CheckShape(int vocab, const char* label) {
  constexpr int kE = S::E;
  std::mt19937 rng(12345 ^ vocab ^ kE);
  const auto h_w = MakeQ8Head(vocab, kE, rng);

  constexpr int kTestRows = 19;
  const auto h_x = MakeOutlierInputs(h_w, vocab, kE, kTestRows, rng);

  void* d_w = nullptr;
  void* d_pop = nullptr;
  void* d_scratch = nullptr;
  _Float16* d_x = nullptr;
  const int m = d2::PopSieveStage1Count(vocab);
  int* d_cand_i = nullptr;
  float* d_cand_x = nullptr;
  float* d_vals = nullptr;
  int* d_ids = nullptr;

  Hip(hipMalloc(&d_w, h_w.size()));
  Hip(hipMemcpy(d_w, h_w.data(), h_w.size(), hipMemcpyHostToDevice));
  Hip(hipMalloc(&d_pop, d2::PopSieveHeadBytes(vocab, kE)));
  Hip(hipMalloc(&d_scratch, d2::PopSieveScratchBytes(kE)));
  Hip(hipMalloc(reinterpret_cast<void**>(&d_x), h_x.size() * 2));
  Hip(hipMemcpy(d_x, h_x.data(), h_x.size() * 2, hipMemcpyHostToDevice));
  Hip(hipMalloc(reinterpret_cast<void**>(&d_cand_i),
                static_cast<std::size_t>(kTestRows) * m * sizeof(int)));
  Hip(hipMalloc(reinterpret_cast<void**>(&d_cand_x),
                static_cast<std::size_t>(kTestRows) * m * sizeof(float)));
  Hip(hipMalloc(
      reinterpret_cast<void**>(&d_vals),
      static_cast<std::size_t>(kTestRows) * d2::kTopK * sizeof(float)));
  Hip(hipMalloc(reinterpret_cast<void**>(&d_ids),
                static_cast<std::size_t>(kTestRows) * d2::kTopK * sizeof(int)));

  const d2::PopSieveHead head =
      d2::BuildPopSieveHead<S>(nullptr, d_w, vocab, d_pop);

  // Batch run (all 19 rows at once -> exercises kT=8 multi-tile dispatch).
  d2::PopSieveShortlist<S>(nullptr, head, d_x, kTestRows, d_scratch, d_cand_i);
  d2::Rescore<S>(nullptr, d_w, d_x, d_cand_i, kTestRows, d_cand_x, m, vocab);
  d2::Top16OfList(nullptr, d_cand_x, d_cand_i, kTestRows, d_vals, d_ids, m);
  Hip(hipDeviceSynchronize());

  std::vector<int> batch_cand(static_cast<std::size_t>(kTestRows) * m);
  std::vector<float> batch_vals(static_cast<std::size_t>(kTestRows) *
                                d2::kTopK);
  std::vector<int> batch_ids(static_cast<std::size_t>(kTestRows) * d2::kTopK);
  Hip(hipMemcpy(batch_cand.data(), d_cand_i, batch_cand.size() * sizeof(int),
                hipMemcpyDeviceToHost));
  Hip(hipMemcpy(batch_vals.data(), d_vals, batch_vals.size() * sizeof(float),
                hipMemcpyDeviceToHost));
  Hip(hipMemcpy(batch_ids.data(), d_ids, batch_ids.size() * sizeof(int),
                hipMemcpyDeviceToHost));

  // Verify bit-exact batch invariance against rows == 1 and rows == 2, 4, 7.
  for (int r = 0; r < kTestRows; ++r) {
    d2::PopSieveShortlist<S>(nullptr, head,
                             d_x + static_cast<std::size_t>(r) * kE, 1,
                             d_scratch, d_cand_i);
    Hip(hipDeviceSynchronize());
    std::vector<int> single(m);
    Hip(hipMemcpy(single.data(), d_cand_i, single.size() * sizeof(int),
                  hipMemcpyDeviceToHost));
    for (int j = 0; j < m; ++j) {
      if (single[j] != batch_cand[static_cast<std::size_t>(r) * m + j]) {
        REQUIRE(false, "%s row %d cand %d batch=%d single=%d", label, r, j,
                batch_cand[static_cast<std::size_t>(r) * m + j], single[j]);
        break;
      }
      REQUIRE(single[j] >= -1 && single[j] < vocab, "%s row %d OOB id %d",
              label, r, single[j]);
    }
  }

  // Verify recall@1 and recall@16 against exact CPU Q8_0 logits.
  int hit1 = 0, hit16 = 0, total16 = 0;
  for (int r = 0; r < kTestRows; ++r) {
    std::vector<float> exact(vocab);
    for (int v = 0; v < vocab; ++v) {
      const auto wv = DequantRow(h_w, v, kE);
      double acc = 0.0;
      for (int i = 0; i < kE; ++i)
        acc += static_cast<double>(wv[i]) *
               static_cast<float>(h_x[static_cast<std::size_t>(r) * kE + i]);
      exact[v] = static_cast<float>(acc);
    }
    std::vector<int> order(vocab);
    std::iota(order.begin(), order.end(), 0);
    const int k = std::min(d2::kTopK, vocab);
    std::partial_sort(
        order.begin(), order.begin() + k, order.end(), [&](int a, int b) {
          return exact[a] > exact[b] || (exact[a] == exact[b] && a < b);
        });
    const int* got = &batch_ids[static_cast<std::size_t>(r) * d2::kTopK];
    const float* got_v = &batch_vals[static_cast<std::size_t>(r) * d2::kTopK];
    if (got[0] == order[0])
      ++hit1;
    std::unordered_set<int> got_set(got, got + k);
    for (int j = 0; j < k; ++j)
      if (got_set.count(order[j]))
        ++hit16;
    total16 += k;
    // Check rescored logit accuracy and descending sort order for all 16.
    for (int j = 0; j < k; ++j) {
      REQUIRE(got[j] >= 0 && got[j] < vocab, "%s row %d slot %d invalid id %d",
              label, r, j, got[j]);
      REQUIRE(std::isfinite(got_v[j]), "%s row %d slot %d non-finite val",
              label, r, j);
      if (j > 0)
        REQUIRE(got_v[j - 1] > got_v[j] ||
                    (got_v[j - 1] == got_v[j] && got[j - 1] < got[j]),
                "%s row %d slot %d out of order", label, r, j);
      const float err = std::fabs(got_v[j] - exact[got[j]]);
      const float scale = std::max(1.f, std::fabs(exact[got[j]]));
      REQUIRE(err / scale < 1e-4f, "%s row %d slot %d rescore err=%.6g", label,
              r, j, err / scale);
    }
  }
  const double r1 = 100.0 * hit1 / kTestRows;
  const double r16 = 100.0 * hit16 / total16;
  std::printf("%s V=%d E=%d M=%d: R@1=%.1f%% R@16=%.1f%%\n", label, vocab, kE,
              m, r1, r16);
  REQUIRE(r1 >= 94.0, "%s R@1 too low: %.1f%%", label, r1);
  REQUIRE(r16 >= 90.0, "%s R@16 too low: %.1f%%", label, r16);

  // Edge cases: all-zero row and NaN/Inf row must produce valid IDs (no
  // 0x7fffffff sentinel when vocab >= 16) and finite rescored logits.
  std::vector<_Float16> edge(2 * kE, static_cast<_Float16>(0.f));
  edge[kE + 0] = static_cast<_Float16>(std::numeric_limits<float>::quiet_NaN());
  edge[kE + 1] = static_cast<_Float16>(std::numeric_limits<float>::infinity());
  edge[kE + 2] = static_cast<_Float16>(1.0f);
  Hip(hipMemcpy(d_x, edge.data(), edge.size() * 2, hipMemcpyHostToDevice));
  d2::PopSieveShortlist<S>(nullptr, head, d_x, 2, d_scratch, d_cand_i);
  d2::Rescore<S>(nullptr, d_w, d_x, d_cand_i, 2, d_cand_x, m, vocab);
  d2::Top16OfList(nullptr, d_cand_x, d_cand_i, 2, d_vals, d_ids, m);
  Hip(hipDeviceSynchronize());
  std::vector<int> edge_ids(2 * d2::kTopK);
  std::vector<float> edge_vals(2 * d2::kTopK);
  Hip(hipMemcpy(edge_ids.data(), d_ids, edge_ids.size() * sizeof(int),
                hipMemcpyDeviceToHost));
  Hip(hipMemcpy(edge_vals.data(), d_vals, edge_vals.size() * sizeof(float),
                hipMemcpyDeviceToHost));
  for (int j = 0; j < d2::kTopK; ++j) {
    // All-zero row has finite exact logits (0.0) and >= 16 valid candidates.
    REQUIRE(edge_ids[j] >= 0 && edge_ids[j] < vocab, "%s zero edge bad id %d",
            label, edge_ids[j]);
    REQUIRE(std::isfinite(edge_vals[j]), "%s zero edge non-finite val", label);
    // A NaN/Inf row's logits become -inf, but its ids must stay real: the
    // drafter reads the codebook rows they name.
    const int id = edge_ids[d2::kTopK + j];
    REQUIRE(id >= 0 && id < vocab, "%s nan edge bad id %d", label, id);
  }

  (void)hipFree(d_w);
  (void)hipFree(d_pop);
  (void)hipFree(d_scratch);
  (void)hipFree(d_x);
  (void)hipFree(d_cand_i);
  (void)hipFree(d_cand_x);
  (void)hipFree(d_vals);
  (void)hipFree(d_ids);
}

// Verify bit-exact batch invariance across all kT dispatch paths (1, 2, 4, 7,
// 8) up to kPopSieveMaxRows (64), plus multi-tile chunk layouts (tiles=2 at
// V=16385, tiles=4 at V=65537) and wide Top16OfList paths.
template<class S>
void CheckDispatchAndWideLayouts(int vocab, const char* label) {
  constexpr int kE = S::E;
  constexpr int kMaxR = d2::kPopSieveMaxRows;
  std::mt19937 rng(7777 ^ vocab ^ kE);
  const int nblk = kE / 32;
  std::vector<std::uint8_t> h_w(static_cast<std::size_t>(vocab) * nblk * 34);
  for (std::size_t i = 0; i < h_w.size(); i += 34) {
    h_w[i] = 0x00;
    h_w[i + 1] = 0x24;
    for (int j = 2; j < 34; ++j)
      h_w[i + j] = static_cast<std::uint8_t>((rng() % 251) - 125);
  }
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<_Float16> h_x(static_cast<std::size_t>(kMaxR) * kE);
  for (auto& v : h_x)
    v = static_cast<_Float16>(nd(rng));
  // Every row points at 16 head rows, far above all others' logits, spread
  // over the whole vocabulary.
  const auto target = [&](int r, int p) {
    return static_cast<int>(
        (r * 997LL + p * (static_cast<long long>(vocab) / 16 + 1) + 13) %
        vocab);
  };
  for (int r = 0; r < kMaxR; ++r) {
    std::vector<float> acc(kE, 0.f);
    for (int p = 0; p < d2::kTopK; ++p) {
      const auto wt = DequantRow(h_w, target(r, p), kE);
      for (int i = 0; i < kE; ++i)
        acc[i] += (0.5f - 0.015f * p) * wt[i];
    }
    for (int i = 0; i < kE; ++i) {
      auto& v = h_x[static_cast<std::size_t>(r) * kE + i];
      v = static_cast<_Float16>(static_cast<float>(v) + acc[i]);
    }
  }

  const int m = d2::PopSieveStage1Count(vocab);
  void *d_w = nullptr, *d_pop = nullptr, *d_scratch = nullptr;
  _Float16* d_x = nullptr;
  int *d_cand_i = nullptr, *d_ids = nullptr;
  float *d_cand_x = nullptr, *d_vals = nullptr;
  Hip(hipMalloc(&d_w, h_w.size()));
  Hip(hipMemcpy(d_w, h_w.data(), h_w.size(), hipMemcpyHostToDevice));
  Hip(hipMalloc(&d_pop, d2::PopSieveHeadBytes(vocab, kE)));
  Hip(hipMalloc(&d_scratch, d2::PopSieveScratchBytes(kE)));
  Hip(hipMalloc(reinterpret_cast<void**>(&d_x), h_x.size() * 2));
  Hip(hipMemcpy(d_x, h_x.data(), h_x.size() * 2, hipMemcpyHostToDevice));
  Hip(hipMalloc(reinterpret_cast<void**>(&d_cand_i),
                static_cast<std::size_t>(kMaxR) * m * sizeof(int)));
  Hip(hipMalloc(reinterpret_cast<void**>(&d_cand_x),
                static_cast<std::size_t>(kMaxR) * m * sizeof(float)));
  Hip(hipMalloc(reinterpret_cast<void**>(&d_vals),
                static_cast<std::size_t>(kMaxR) * d2::kTopK * sizeof(float)));
  Hip(hipMalloc(reinterpret_cast<void**>(&d_ids),
                static_cast<std::size_t>(kMaxR) * d2::kTopK * sizeof(int)));

  const d2::PopSieveHead head =
      d2::BuildPopSieveHead<S>(nullptr, d_w, vocab, d_pop);

  // Reference: rows == 1 for all 64 inputs.
  std::vector<int> ref_cand(static_cast<std::size_t>(kMaxR) * m);
  for (int r = 0; r < kMaxR; ++r) {
    d2::PopSieveShortlist<S>(nullptr, head,
                             d_x + static_cast<std::size_t>(r) * kE, 1,
                             d_scratch, d_cand_i);
    Hip(hipDeviceSynchronize());
    Hip(hipMemcpy(&ref_cand[static_cast<std::size_t>(r) * m], d_cand_i,
                  static_cast<std::size_t>(m) * sizeof(int),
                  hipMemcpyDeviceToHost));
  }

  long found = 0, wanted = 0;
  for (int rows : {2, 3, 4, 5, 7, 8, 14, 15, 28, 56, 57, 64}) {
    d2::PopSieveShortlist<S>(nullptr, head, d_x, rows, d_scratch, d_cand_i);
    d2::Rescore<S>(nullptr, d_w, d_x, d_cand_i, rows, d_cand_x, m, vocab);
    d2::Top16OfList(nullptr, d_cand_x, d_cand_i, rows, d_vals, d_ids, m);
    Hip(hipDeviceSynchronize());
    std::vector<int> got_cand(static_cast<std::size_t>(rows) * m);
    std::vector<int> got_ids(static_cast<std::size_t>(rows) * d2::kTopK);
    std::vector<float> got_vals(static_cast<std::size_t>(rows) * d2::kTopK);
    Hip(hipMemcpy(got_cand.data(), d_cand_i, got_cand.size() * sizeof(int),
                  hipMemcpyDeviceToHost));
    Hip(hipMemcpy(got_ids.data(), d_ids, got_ids.size() * sizeof(int),
                  hipMemcpyDeviceToHost));
    Hip(hipMemcpy(got_vals.data(), d_vals, got_vals.size() * sizeof(float),
                  hipMemcpyDeviceToHost));
    for (int r = 0; r < rows; ++r) {
      for (int j = 0; j < m; ++j) {
        if (got_cand[static_cast<std::size_t>(r) * m + j] !=
            ref_cand[static_cast<std::size_t>(r) * m + j]) {
          REQUIRE(false, "%s rows=%d r=%d j=%d mismatch", label, rows, r, j);
          break;
        }
      }
      for (int k = 0; k < d2::kTopK; ++k) {
        const int id = got_ids[static_cast<std::size_t>(r) * d2::kTopK + k];
        const float v = got_vals[static_cast<std::size_t>(r) * d2::kTopK + k];
        REQUIRE(id >= 0 && id < vocab && std::isfinite(v),
                "%s rows=%d r=%d k=%d bad top16 id=%d", label, rows, r, k, id);
      }
      const int* best = &got_ids[static_cast<std::size_t>(r) * d2::kTopK];
      for (int p = 0; p < d2::kTopK; ++p)
        found += std::count(best, best + d2::kTopK, target(r, p));
      wanted += d2::kTopK;
    }
  }
  std::printf("%s V=%d E=%d M=%d: R@16=%.2f%%\n", label, vocab, kE, m,
              100.0 * found / wanted);
  REQUIRE(found >= wanted * 99 / 100, "%s found %ld of %ld", label, found,
          wanted);

  (void)hipFree(d_w);
  (void)hipFree(d_pop);
  (void)hipFree(d_scratch);
  (void)hipFree(d_x);
  (void)hipFree(d_cand_i);
  (void)hipFree(d_cand_x);
  (void)hipFree(d_vals);
  (void)hipFree(d_ids);
}

// Direct unit tests for Rescore (negative/OOB IDs -> -inf) and Top16OfList
// across all dispatch widths (per_row <= 64, <= 512, cached wide <= 2048,
// uncached wide > 2048) including -1 padding, NaN values, ties, and < 16 valid
// entries sentinel.
void CheckRescoreAndTop16Paths() {
  // Rescore OOB / negative ID guard.
  {
    constexpr int kV = 32, kE = d2::Shape2304x8::E, kM = 8;
    std::mt19937 rng(111);
    const auto h_w = MakeQ8Head(kV, kE, rng);
    std::vector<_Float16> h_x(kE, static_cast<_Float16>(0.5f));
    const int h_ids[kM] = {-1, 0, kV, 5, -99, kV + 100, 15, 31};
    void* d_w = nullptr;
    _Float16* d_x = nullptr;
    int* d_ids = nullptr;
    float* d_out = nullptr;
    Hip(hipMalloc(&d_w, h_w.size()));
    Hip(hipMemcpy(d_w, h_w.data(), h_w.size(), hipMemcpyHostToDevice));
    Hip(hipMalloc(reinterpret_cast<void**>(&d_x), h_x.size() * 2));
    Hip(hipMemcpy(d_x, h_x.data(), h_x.size() * 2, hipMemcpyHostToDevice));
    Hip(hipMalloc(reinterpret_cast<void**>(&d_ids), kM * sizeof(int)));
    Hip(hipMemcpy(d_ids, h_ids, kM * sizeof(int), hipMemcpyHostToDevice));
    Hip(hipMalloc(reinterpret_cast<void**>(&d_out), kM * sizeof(float)));
    d2::Rescore<d2::Shape2304x8>(nullptr, d_w, d_x, d_ids, 1, d_out, kM, kV);
    Hip(hipDeviceSynchronize());
    float got[kM] = {};
    Hip(hipMemcpy(got, d_out, sizeof(got), hipMemcpyDeviceToHost));
    for (int i = 0; i < kM; ++i) {
      if (h_ids[i] < 0 || h_ids[i] >= kV) {
        REQUIRE(got[i] == -std::numeric_limits<float>::infinity(),
                "Rescore invalid id %d produced %.6g", h_ids[i], got[i]);
      } else {
        REQUIRE(std::isfinite(got[i]), "Rescore valid id %d non-finite",
                h_ids[i]);
      }
    }
    (void)hipFree(d_w);
    (void)hipFree(d_x);
    (void)hipFree(d_ids);
    (void)hipFree(d_out);
  }

  std::mt19937 rng(4242);
  std::uniform_real_distribution<float> ud(-10.f, 10.f);
  for (int per_row : {64, 512, 1024, 2500}) {
    constexpr int kRows = 3;
    std::vector<float> h_v(kRows * per_row);
    std::vector<int> h_id(kRows * per_row);
    for (int r = 0; r < kRows; ++r) {
      for (int c = 0; c < per_row; ++c) {
        if (r == 0) {
          // Normal + ties + -1 padding + NaN values.
          if (c % 17 == 0) {
            h_id[r * per_row + c] = -1;
            h_v[r * per_row + c] = 999.0f;
          } else if (c % 23 == 0) {
            h_id[r * per_row + c] = c;
            h_v[r * per_row + c] = std::numeric_limits<float>::quiet_NaN();
          } else {
            h_id[r * per_row + c] = c;
            h_v[r * per_row + c] = (c == 5 || c == 9) ? 42.0f : ud(rng);
          }
        } else if (r == 1) {
          // Only 5 valid candidates -> remaining 11 must be (-inf, 0x7fffffff).
          if (c < 5) {
            h_id[r * per_row + c] = 100 + c;
            h_v[r * per_row + c] = static_cast<float>(c);
          } else {
            h_id[r * per_row + c] = -1;
            h_v[r * per_row + c] = -std::numeric_limits<float>::infinity();
          }
        } else {
          // All valid distinct entries.
          h_id[r * per_row + c] = per_row - 1 - c;
          h_v[r * per_row + c] = ud(rng);
        }
      }
    }
    float *d_v = nullptr, *d_out_v = nullptr;
    int *d_id = nullptr, *d_out_id = nullptr;
    Hip(hipMalloc(reinterpret_cast<void**>(&d_v), h_v.size() * sizeof(float)));
    Hip(hipMalloc(reinterpret_cast<void**>(&d_id), h_id.size() * sizeof(int)));
    Hip(hipMalloc(reinterpret_cast<void**>(&d_out_v),
                  kRows * d2::kTopK * sizeof(float)));
    Hip(hipMalloc(reinterpret_cast<void**>(&d_out_id),
                  kRows * d2::kTopK * sizeof(int)));
    Hip(hipMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float),
                  hipMemcpyHostToDevice));
    Hip(hipMemcpy(d_id, h_id.data(), h_id.size() * sizeof(int),
                  hipMemcpyHostToDevice));
    d2::Top16OfList(nullptr, d_v, d_id, kRows, d_out_v, d_out_id, per_row);
    Hip(hipDeviceSynchronize());
    std::vector<float> got_v(kRows * d2::kTopK);
    std::vector<int> got_id(kRows * d2::kTopK);
    Hip(hipMemcpy(got_v.data(), d_out_v, got_v.size() * sizeof(float),
                  hipMemcpyDeviceToHost));
    Hip(hipMemcpy(got_id.data(), d_out_id, got_id.size() * sizeof(int),
                  hipMemcpyDeviceToHost));
    for (int r = 0; r < kRows; ++r) {
      std::vector<std::pair<float, int>> valid;
      for (int c = 0; c < per_row; ++c) {
        const float fv = h_v[r * per_row + c];
        const int fi = h_id[r * per_row + c];
        if (fi >= 0 && fv == fv)
          valid.emplace_back(fv, fi);
      }
      std::sort(valid.begin(), valid.end(), [](const auto& a, const auto& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
      });
      for (int k = 0; k < d2::kTopK; ++k) {
        const float want_v = k < static_cast<int>(valid.size())
                                 ? valid[k].first
                                 : -std::numeric_limits<float>::infinity();
        const int want_id =
            k < static_cast<int>(valid.size()) ? valid[k].second : 0x7fffffff;
        REQUIRE(got_id[r * d2::kTopK + k] == want_id &&
                    got_v[r * d2::kTopK + k] == want_v,
                "Top16OfList per_row=%d r=%d k=%d got=(%d,%.4g) want=(%d,%.4g)",
                per_row, r, k, got_id[r * d2::kTopK + k],
                got_v[r * d2::kTopK + k], want_id, want_v);
      }
    }
    (void)hipFree(d_v);
    (void)hipFree(d_id);
    (void)hipFree(d_out_v);
    (void)hipFree(d_out_id);
  }
}

template<class S>
void BenchShape(int vocab, const char* label,
                std::initializer_list<int> row_list) {
  constexpr int kE = S::E;
  std::mt19937 rng(999 ^ vocab ^ kE);
  const int head_rows = (vocab + 15) / 16 * 16;
  const int nblk = kE / 32;
  std::vector<std::uint8_t> h_w(static_cast<std::size_t>(head_rows) * nblk *
                                34);
  for (std::size_t i = 0; i < h_w.size(); i += 34) {
    h_w[i] = 0x00;
    h_w[i + 1] = 0x24;
    for (int j = 2; j < 34; ++j)
      h_w[i + j] = static_cast<std::uint8_t>((rng() % 251) - 125);
  }
  void *d_w = nullptr, *d_pop = nullptr, *d_scratch = nullptr,
       *d_head2 = nullptr;
  void* d_qa = nullptr;
  float *d_qs = nullptr, *d_xs = nullptr, *d_xs16 = nullptr,
        *d_logits = nullptr;
  float *d_tk_ws = nullptr, *d_cand_v = nullptr, *d_cand_x = nullptr,
        *d_vals = nullptr;
  int *d_cand_i = nullptr, *d_ids = nullptr;
  _Float16* d_x = nullptr;
  const int m = d2::PopSieveStage1Count(vocab);
  constexpr int kMaxR = 64;

  Hip(hipMalloc(&d_w, h_w.size()));
  Hip(hipMemcpy(d_w, h_w.data(), h_w.size(), hipMemcpyHostToDevice));
  Hip(hipMalloc(&d_pop, d2::PopSieveHeadBytes(vocab, kE)));
  Hip(hipMalloc(&d_scratch, d2::PopSieveScratchBytes(kE)));
  Hip(hipMalloc(&d_head2,
                static_cast<std::size_t>(head_rows) * (kE / 256) * 84));
  Hip(hipMalloc(&d_qa, kMaxR * kE));
  Hip(hipMalloc(reinterpret_cast<void**>(&d_qs), kMaxR * (kE / 32) * 4));
  Hip(hipMalloc(reinterpret_cast<void**>(&d_xs), kMaxR * (kE / 32) * 4));
  Hip(hipMalloc(reinterpret_cast<void**>(&d_xs16), kMaxR * (kE / 16) * 4));
  Hip(hipMalloc(reinterpret_cast<void**>(&d_logits),
                static_cast<std::size_t>(kMaxR) * head_rows * 4));
  Hip(hipMalloc(reinterpret_cast<void**>(&d_tk_ws),
                d2::TopKWorkspace(kMaxR, head_rows) * 4));
  Hip(hipMalloc(reinterpret_cast<void**>(&d_cand_v),
                kMaxR * d2::kShortlist * 4));
  Hip(hipMalloc(
      reinterpret_cast<void**>(&d_cand_x),
      static_cast<std::size_t>(kMaxR) * std::max(m, d2::kShortlist) * 4));
  Hip(hipMalloc(
      reinterpret_cast<void**>(&d_cand_i),
      static_cast<std::size_t>(kMaxR) * std::max(m, d2::kShortlist) * 4));
  Hip(hipMalloc(reinterpret_cast<void**>(&d_vals), kMaxR * d2::kTopK * 4));
  Hip(hipMalloc(reinterpret_cast<void**>(&d_ids), kMaxR * d2::kTopK * 4));

  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<_Float16> h_x(kMaxR * kE);
  for (auto& v : h_x)
    v = static_cast<_Float16>(nd(rng));
  Hip(hipMalloc(reinterpret_cast<void**>(&d_x), h_x.size() * 2));
  Hip(hipMemcpy(d_x, h_x.data(), h_x.size() * 2, hipMemcpyHostToDevice));

  hipEvent_t a, b;
  Hip(hipEventCreate(&a));
  Hip(hipEventCreate(&b));

  Hip(hipEventRecord(a));
  const d2::PopSieveHead head =
      d2::BuildPopSieveHead<S>(nullptr, d_w, vocab, d_pop);
  Hip(hipEventRecord(b));
  Hip(hipEventSynchronize(b));
  float build_pop_ms = 0;
  Hip(hipEventElapsedTime(&build_pop_ms, a, b));

  Hip(hipEventRecord(a));
  d2::Q8ToQ2K(nullptr, d_w, head_rows, kE, d_head2);
  Hip(hipEventRecord(b));
  Hip(hipEventSynchronize(b));
  float build_q2_ms = 0;
  Hip(hipEventElapsedTime(&build_q2_ms, a, b));

  std::printf(
      "\n[BENCH %s V=%d E=%d M=%d] build: PopSieve=%.2f ms (%.1f MiB) vs "
      "Q2_K=%.2f ms (%.1f MiB)\n",
      label, vocab, kE, m, build_pop_ms,
      d2::PopSieveHeadBytes(vocab, kE) / (1024.0 * 1024.0), build_q2_ms,
      (static_cast<double>(head_rows) * (kE / 256) * 84) / (1024.0 * 1024.0));

  for (int rows : row_list) {
    auto time_med = [&](auto&& fn) {
      for (int i = 0; i < 3; ++i)
        fn();
      Hip(hipDeviceSynchronize());
      std::vector<float> us;
      for (int i = 0; i < 15; ++i) {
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

    const float pop_s1 = time_med([&] {
      d2::PopSieveShortlist<S>(nullptr, head, d_x, rows, d_scratch, d_cand_i);
    });
    const float pop_tot = time_med([&] {
      d2::PopSieveShortlist<S>(nullptr, head, d_x, rows, d_scratch, d_cand_i);
      d2::Rescore<S>(nullptr, d_w, d_x, d_cand_i, rows, d_cand_x, m, vocab);
      d2::Top16OfList(nullptr, d_cand_x, d_cand_i, rows, d_vals, d_ids, m);
    });
    const float base_tot = time_med([&] {
      if (rows <= 32) {
        const void* wh = d_head2;
        float* yl = d_logits;
        d2::GemvK(nullptr, 10, 1, &wh, &head_rows, kE, d_x, &yl, rows, d_qa,
                  d_qs, d_xs, d_xs16);
        d2::TopK(nullptr, d_logits, head_rows, vocab, rows, d_tk_ws, d_cand_v,
                 d_cand_i, d2::kShortlist);
        d2::Rescore<S>(nullptr, d_w, d_x, d_cand_i, rows, d_cand_x);
        d2::Top16OfList(nullptr, d_cand_x, d_cand_i, rows, d_vals, d_ids);
      } else {
        d2::q8::Gemv8(nullptr, d_w, head_rows, kE, d_x, d_logits, rows, d_qa,
                      d_qs);
        d2::TopK(nullptr, d_logits, head_rows, vocab, rows, d_tk_ws, d_vals,
                 d_ids);
      }
    });
    std::printf(
        "  rows=%2d: PopSieve S1=%6.1f us  Total=%6.1f us  Baseline=%6.1f us  "
        "Speedup=%.2fx\n",
        rows, pop_s1, pop_tot, base_tot, base_tot / pop_tot);
  }

  (void)hipEventDestroy(a);
  (void)hipEventDestroy(b);
  (void)hipFree(d_w);
  (void)hipFree(d_pop);
  (void)hipFree(d_scratch);
  (void)hipFree(d_head2);
  (void)hipFree(d_qa);
  (void)hipFree(d_qs);
  (void)hipFree(d_xs);
  (void)hipFree(d_xs16);
  (void)hipFree(d_logits);
  (void)hipFree(d_tk_ws);
  (void)hipFree(d_cand_v);
  (void)hipFree(d_cand_x);
  (void)hipFree(d_cand_i);
  (void)hipFree(d_vals);
  (void)hipFree(d_ids);
  (void)hipFree(d_x);
}

}  // namespace

int main(int argc, char** argv) {
  bool bench = false;
  for (int i = 1; i < argc; ++i)
    if (std::string(argv[i]) == "--bench")
      bench = true;

  CheckShape<d2::Shape2304x8>(32, "Inkling2-tiny");
  CheckShape<d2::Shape2304x8>(1001, "Inkling2-odd");
  CheckShape<d2::Shape2304x8>(4096, "Inkling2-4k");
  CheckShape<d2::Shape2048x16>(1001, "LFM3-odd");
  CheckShape<d2::Shape2048x16>(4096, "LFM3-4k");
  CheckDispatchAndWideLayouts<d2::Shape2304x8>(16385, "Inkling2-t2");
  CheckDispatchAndWideLayouts<d2::Shape2304x8>(65537, "Inkling2-t4");
  CheckDispatchAndWideLayouts<d2::Shape2048x16>(16385, "LFM3-t2");
  // The served models' own layouts.
  CheckDispatchAndWideLayouts<d2::Shape2304x8>(200058, "Inkling2");
  CheckDispatchAndWideLayouts<d2::Shape2048x16>(65536, "LFM3");
  CheckRescoreAndTop16Paths();

  if (bench) {
    BenchShape<d2::Shape2304x8>(200058, "Inkling2", {7, 14, 28, 56});
    BenchShape<d2::Shape2048x16>(65536, "LFM3", {15, 30, 45, 60});
  }

  if (g_fail != 0) {
    std::fprintf(stderr, "%d failure(s)\n", g_fail);
    return 1;
  }
  std::printf("ALL PASS\n");
  return 0;
}
