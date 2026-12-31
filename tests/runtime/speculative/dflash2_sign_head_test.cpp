// Unit tests (and optional --bench microbenchmark) for the DFlash2 bitwise
// 3-bit activation x 1-bit weight draft-head shortlist (dflash2_sign_head.hpp)
// and hardened Rescore / Top16OfList (dflash2_drafter_kernels.hpp).
//
//   dflash2_sign_head_test [--bench]
#include "src/runtime/speculative/dflash2/dflash2_sign_head.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string_view>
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

std::uint32_t FloatBits(float f) {
  std::uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

std::vector<std::uint8_t> MakeRandomQ8(int vocab, int embd, std::mt19937& rng,
                                       bool include_zero_rows = false) {
  const int n_blocks = embd / 32;
  std::vector<std::uint8_t> buf(static_cast<std::size_t>(vocab) * n_blocks *
                                34);
  std::uniform_real_distribution<float> sd(0.002f, 0.02f);
  for (int r = 0; r < vocab; ++r) {
    const bool zero_row = include_zero_rows && (r == 0 || r == 7 || r == 13);
    for (int b = 0; b < n_blocks; ++b) {
      std::uint8_t* blk =
          &buf[(static_cast<std::size_t>(r) * n_blocks + b) * 34];
      if (zero_row) {
        std::memset(blk, 0, 34);
        continue;
      }
      F2H(sd(rng), blk);
      for (int i = 0; i < 32; ++i) {
        const int v = static_cast<int>(rng() % 255) - 127;
        blk[2 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(v));
      }
    }
  }
  return buf;
}

float CpuDotQ8(const std::uint8_t* q8_row, const _Float16* x, int embd) {
  const int n_blocks = embd / 32;
  double acc = 0.0;
  for (int b = 0; b < n_blocks; ++b) {
    const std::uint8_t* blk = q8_row + static_cast<std::size_t>(b) * 34;
    const float d = H2F(blk);
    double s = 0.0;
    for (int i = 0; i < 32; ++i)
      s += static_cast<double>(static_cast<std::int8_t>(blk[2 + i])) *
           static_cast<double>(static_cast<float>(x[b * 32 + i]));
    acc += static_cast<double>(d) * s;
  }
  return static_cast<float>(acc);
}

// CPU oracle for BuildSignHead: verifies sign bits and mean(|w|) scales,
// including q = -128 and negative / NaN / +-inf Q8_0 block scales.
template<class S>
void CheckBuildSignHead(int vocab, std::mt19937& rng,
                        bool inject_edge_scales = false) {
  constexpr int kE = S::E;
  constexpr int kWords = kE / 32;
  const int n_waves = d2::SignHeadWaves(vocab);
  const int v_pad = n_waves * 256;
  auto q8 = MakeRandomQ8(vocab, kE, rng, true);
  if (inject_edge_scales && vocab >= 4) {
    std::uint8_t* b1 = &q8[(static_cast<std::size_t>(1) * kWords) * 34];
    F2H(-0.01f, b1);
    b1[2] = static_cast<std::uint8_t>(static_cast<std::int8_t>(-128));
    std::uint8_t* b2 = &q8[(static_cast<std::size_t>(2) * kWords) * 34];
    F2H(std::numeric_limits<float>::quiet_NaN(), b2);
    std::uint8_t* b3 = &q8[(static_cast<std::size_t>(3) * kWords) * 34];
    F2H(std::numeric_limits<float>::infinity(), b3);
    F2H(-std::numeric_limits<float>::infinity(), b3 + 34);
  }

  void* d_q8 = nullptr;
  std::uint32_t* d_tbl = nullptr;
  Hip(hipMalloc(&d_q8, q8.size()));
  Hip(hipMalloc(&d_tbl, d2::SignHeadWords(vocab, kE) * sizeof(std::uint32_t)));
  Hip(hipMemcpy(d_q8, q8.data(), q8.size(), hipMemcpyHostToDevice));
  d2::BuildSignHead<S>(nullptr, d_q8, vocab, d_tbl);

  std::vector<std::uint32_t> tbl(d2::SignHeadWords(vocab, kE));
  Hip(hipMemcpy(tbl.data(), d_tbl, tbl.size() * sizeof(std::uint32_t),
                hipMemcpyDeviceToHost));

  int bit_err = 0;
  double max_scale_err = 0.0;
  for (int slot = 0; slot < v_pad; ++slot) {
    const int w = slot / 256;
    const int local = slot % 256;
    const int orig = local * n_waves + w;
    float got_scale = 0.f;
    std::memcpy(&got_scale,
                &tbl[static_cast<std::size_t>(kWords) * v_pad + slot], 4);
    if (orig >= vocab) {
      for (int wi = 0; wi < kWords; ++wi)
        bit_err += tbl[static_cast<std::size_t>(wi) * v_pad + slot] != 0u;
      bit_err += FloatBits(got_scale) != 0u;
      continue;
    }
    const std::uint8_t* row = &q8[static_cast<std::size_t>(orig) * kWords * 34];
    double sum_abs = 0.0;
    for (int wi = 0; wi < kWords; ++wi) {
      const std::uint8_t* blk = row + static_cast<std::size_t>(wi) * 34;
      const float d = H2F(blk);
      std::uint32_t exp_bits = 0u;
      for (int i = 0; i < 32; ++i) {
        const float val =
            d * static_cast<float>(static_cast<std::int8_t>(blk[2 + i]));
        if (std::isfinite(val))
          sum_abs += std::fabs(val);
        if (val >= 0.f)
          exp_bits |= (1u << i);
      }
      bit_err += tbl[static_cast<std::size_t>(wi) * v_pad + slot] != exp_bits;
    }
    float exp_scale = static_cast<float>(sum_abs / static_cast<double>(kE));
    if (!std::isfinite(exp_scale) || exp_scale <= 0.f)
      exp_scale = 0.f;
    max_scale_err = std::max(
        max_scale_err, static_cast<double>(std::fabs(got_scale - exp_scale)));
  }
  REQUIRE(bit_err == 0, "BuildSignHead vocab=%d E=%d bit_err=%d", vocab, kE,
          bit_err);
  REQUIRE(max_scale_err < 1e-5,
          "BuildSignHead vocab=%d E=%d max_scale_err=%.3e", vocab, kE,
          max_scale_err);
  (void)hipFree(d_q8);
  (void)hipFree(d_tbl);
}

// Verify strict bit-identity across batch sizes (rows == 1 vs batched),
// including kR=1,2,4,8 and wide kR=16, plus full Stage 1 -> Rescore ->
// Top16OfList pipeline consistency.
template<class S>
void CheckBatchBitIdentity(int vocab, const std::vector<int>& batch_sizes,
                           std::mt19937& rng) {
  constexpr int kE = S::E;
  const int max_rows =
      *std::max_element(batch_sizes.begin(), batch_sizes.end());
  const int n_waves = d2::SignHeadWaves(vocab);
  const int m = d2::SignStage1Count(vocab);
  const auto q8 = MakeRandomQ8(vocab, kE, rng, true);

  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<_Float16> h(static_cast<std::size_t>(max_rows) * kE);
  for (auto& v : h)
    v = static_cast<_Float16>(nd(rng));

  void* d_q8 = nullptr;
  std::uint32_t* d_tbl = nullptr;
  _Float16* d_h = nullptr;
  float *d_cx = nullptr, *d_tkv = nullptr;
  int *d_s1i = nullptr, *d_tki = nullptr;
  Hip(hipMalloc(&d_q8, q8.size()));
  Hip(hipMalloc(&d_tbl, d2::SignHeadWords(vocab, kE) * sizeof(std::uint32_t)));
  Hip(hipMalloc(&d_h, h.size() * 2));
  Hip(hipMalloc(&d_s1i, static_cast<std::size_t>(max_rows) * m * 4));
  Hip(hipMalloc(&d_cx, static_cast<std::size_t>(max_rows) * m * 4));
  Hip(hipMalloc(&d_tkv, static_cast<std::size_t>(max_rows) * d2::kTopK * 4));
  Hip(hipMalloc(&d_tki, static_cast<std::size_t>(max_rows) * d2::kTopK * 4));
  Hip(hipMemcpy(d_q8, q8.data(), q8.size(), hipMemcpyHostToDevice));
  Hip(hipMemcpy(d_h, h.data(), h.size() * 2, hipMemcpyHostToDevice));

  d2::BuildSignHead<S>(nullptr, d_q8, vocab, d_tbl);
  const d2::SignHead sh{d_tbl, vocab, kE, n_waves, n_waves * 256, kE / 32};

  // Reference: run every row alone (rows == 1).
  std::vector<int> ref_s1i(static_cast<std::size_t>(max_rows) * m);
  std::vector<float> ref_tkv(static_cast<std::size_t>(max_rows) * d2::kTopK);
  std::vector<int> ref_tki(static_cast<std::size_t>(max_rows) * d2::kTopK);
  for (int r = 0; r < max_rows; ++r) {
    const _Float16* hr = d_h + static_cast<std::size_t>(r) * kE;
    d2::SignShortlist<S>(nullptr, sh, hr, 1, d_s1i);
    d2::Rescore<S>(nullptr, d_q8, vocab, hr, d_s1i, 1, m, d_cx);
    d2::Top16OfList(nullptr, d_cx, d_s1i, 1, m, d_tkv, d_tki);
    Hip(hipMemcpy(&ref_s1i[static_cast<std::size_t>(r) * m], d_s1i, m * 4,
                  hipMemcpyDeviceToHost));
    Hip(hipMemcpy(&ref_tkv[static_cast<std::size_t>(r) * d2::kTopK], d_tkv,
                  d2::kTopK * 4, hipMemcpyDeviceToHost));
    Hip(hipMemcpy(&ref_tki[static_cast<std::size_t>(r) * d2::kTopK], d_tki,
                  d2::kTopK * 4, hipMemcpyDeviceToHost));
  }

  // Batched runs: verify bit-for-bit equality against rows == 1.
  for (const int rows : batch_sizes) {
    d2::SignShortlist<S>(nullptr, sh, d_h, rows, d_s1i);
    d2::Rescore<S>(nullptr, d_q8, vocab, d_h, d_s1i, rows, m, d_cx);
    d2::Top16OfList(nullptr, d_cx, d_s1i, rows, m, d_tkv, d_tki);

    std::vector<int> got_s1i(static_cast<std::size_t>(rows) * m);
    std::vector<float> got_tkv(static_cast<std::size_t>(rows) * d2::kTopK);
    std::vector<int> got_tki(static_cast<std::size_t>(rows) * d2::kTopK);
    Hip(hipMemcpy(got_s1i.data(), d_s1i, got_s1i.size() * 4,
                  hipMemcpyDeviceToHost));
    Hip(hipMemcpy(got_tkv.data(), d_tkv, got_tkv.size() * 4,
                  hipMemcpyDeviceToHost));
    Hip(hipMemcpy(got_tki.data(), d_tki, got_tki.size() * 4,
                  hipMemcpyDeviceToHost));

    int s1_diff = 0, tk_diff = 0;
    for (std::size_t i = 0; i < got_s1i.size(); ++i)
      s1_diff += (got_s1i[i] != ref_s1i[i]);
    for (std::size_t i = 0; i < got_tkv.size(); ++i)
      tk_diff += (FloatBits(got_tkv[i]) != FloatBits(ref_tkv[i])) ||
                 (got_tki[i] != ref_tki[i]);

    REQUIRE(s1_diff == 0,
            "SignShortlist bit-identity V=%d E=%d rows=%d: %d diffs", vocab, kE,
            rows, s1_diff);
    REQUIRE(tk_diff == 0,
            "Pipeline Top16 bit-identity V=%d E=%d rows=%d: %d diffs", vocab,
            kE, rows, tk_diff);
  }

  for (void* p : {d_q8, static_cast<void*>(d_tbl), static_cast<void*>(d_h),
                  static_cast<void*>(d_s1i), static_cast<void*>(d_cx),
                  static_cast<void*>(d_tkv), static_cast<void*>(d_tki)})
    (void)hipFree(p);
}

// Direct unit tests for Top16OfList across all four dispatch paths:
// P = 2 (n <= 64), P = 8 (n <= 256), P = 16 (n <= 512), and wide 256-thread
// block (cached n <= 2048 and streaming n > 2048), including NaN, -0.0f,
// +/-INFINITY, negative sentinel ids, cross-wave tie-breaking (descending ids),
// fewer than 16 valid entries (0x7fffffff -> 0 clamp), duplicate (val, id)
// pairs, rows == 0, and invalid n rejection.
void CheckTop16OfListDirect(std::mt19937& rng) {
  d2::Top16OfList(nullptr, nullptr, nullptr, 0, 1564, nullptr, nullptr);
  std::normal_distribution<float> nd(0.f, 1.f);
  for (const int n :
       {1, 10, 16, 64, 65, 256, 257, 512, 513, 1564, 2048, 2049, 2500}) {
    constexpr int kRows = 7;
    std::vector<float> v(static_cast<std::size_t>(kRows) * n);
    std::vector<int> id(static_cast<std::size_t>(kRows) * n);
    for (int r = 0; r < kRows; ++r) {
      for (int j = 0; j < n; ++j) {
        const std::size_t off = static_cast<std::size_t>(r) * n + j;
        if (r == 0) {
          // Descending ids place top-16 tie winners in the highest wave.
          id[off] = (n - 1 - j) * 3;
          if (j % 5 == 0)
            v[off] = std::numeric_limits<float>::quiet_NaN();
          else if (j % 7 == 0)
            id[off] = -1;
          else
            v[off] = (j & 1) ? -0.0f : 0.0f;
        } else if (r == 1) {
          id[off] = -1;
          v[off] = 1.0f;
        } else if (r == 2) {
          // Sparse valid entries (< 16) with +INF, -INF, and finite values
          // spread across waves, testing valid -INF -> sentinel transition.
          id[off] = -1;
          v[off] = 0.0f;
          if (j == 0) {
            id[off] = 100;
            v[off] = -std::numeric_limits<float>::infinity();
          } else if (j == n - 1) {
            id[off] = 0;
            v[off] = std::numeric_limits<float>::infinity();
          } else if (j == n / 3) {
            id[off] = 42;
            v[off] = 3.5f;
          } else if (j == (2 * n) / 3) {
            id[off] = 17;
            v[off] = -2.25f;
          } else if (j == n / 2 && j != n / 3 && j != (2 * n) / 3 && j != 0 &&
                     j != n - 1) {
            id[off] = 7;
            v[off] = -std::numeric_limits<float>::infinity();
          }
        } else if (r == 3) {
          // Duplicate (val, cid) pairs across waves.
          const int slot = j % 6;
          id[off] = 50 - slot * 7;
          v[off] = static_cast<float>(slot / 2) - 1.0f;
        } else {
          id[off] = j * 3 + r;
          v[off] = std::round(nd(rng) * 8.f) / 8.f;
        }
      }
    }
    float *dv = nullptr, *dvals = nullptr;
    int *di = nullptr, *dids = nullptr;
    Hip(hipMalloc(&dv, v.size() * 4));
    Hip(hipMalloc(&di, id.size() * 4));
    Hip(hipMalloc(&dvals, kRows * d2::kTopK * 4));
    Hip(hipMalloc(&dids, kRows * d2::kTopK * 4));
    Hip(hipMemcpy(dv, v.data(), v.size() * 4, hipMemcpyHostToDevice));
    Hip(hipMemcpy(di, id.data(), id.size() * 4, hipMemcpyHostToDevice));

    d2::Top16OfList(nullptr, dv, di, kRows, n, dvals, dids);
    std::vector<float> got_v(kRows * d2::kTopK);
    std::vector<int> got_i(kRows * d2::kTopK);
    Hip(hipMemcpy(got_v.data(), dvals, got_v.size() * 4,
                  hipMemcpyDeviceToHost));
    Hip(hipMemcpy(got_i.data(), dids, got_i.size() * 4, hipMemcpyDeviceToHost));

    int bad = 0;
    for (int r = 0; r < kRows; ++r) {
      struct Pair {
        float val;
        int cid;
      };
      std::vector<Pair> valid;
      for (int j = 0; j < n; ++j) {
        const float val = v[static_cast<std::size_t>(r) * n + j];
        const int cid = id[static_cast<std::size_t>(r) * n + j];
        if (cid >= 0 && !std::isnan(val))
          valid.push_back({(val == 0.f) ? 0.f : val, cid});
      }
      std::sort(valid.begin(), valid.end(), [](const Pair& a, const Pair& b) {
        return a.val > b.val || (a.val == b.val && a.cid < b.cid);
      });
      valid.erase(std::unique(valid.begin(), valid.end(),
                              [](const Pair& a, const Pair& b) {
                                return FloatBits(a.val) == FloatBits(b.val) &&
                                       a.cid == b.cid;
                              }),
                  valid.end());
      for (int k = 0; k < d2::kTopK; ++k) {
        const float exp_v = (k < static_cast<int>(valid.size()))
                                ? valid[k].val
                                : -std::numeric_limits<float>::infinity();
        const int exp_i =
            (k < static_cast<int>(valid.size())) ? valid[k].cid : 0;
        bad += (FloatBits(got_v[r * d2::kTopK + k]) != FloatBits(exp_v)) ||
               (got_i[r * d2::kTopK + k] != exp_i);
      }
    }
    REQUIRE(bad == 0, "Top16OfList direct n=%d: %d mismatches", n, bad);
    (void)hipFree(dv);
    (void)hipFree(di);
    (void)hipFree(dvals);
    (void)hipFree(dids);
  }

  for (const int bad_n : {0, -1}) {
    bool threw = false;
    try {
      d2::Top16OfList(nullptr, nullptr, nullptr, 1, bad_n, nullptr, nullptr);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    REQUIRE(threw, "Top16OfList expected throw for n=%d", bad_n);
  }
}

// Edge vocabs (12, 256, 257, 2048 [wide Top16OfList kCap], 2500, 4096),
// extreme F16 inputs (0, +-65504, subnormal, +-inf, NaN), and out-of-range
// Rescore ids.
template<class S>
void CheckEdgeInputsAndVocabs(std::mt19937& rng) {
  constexpr int kE = S::E;
  for (const int vocab : {12, 256, 257, 2048, 2500, 4096}) {
    const int n_waves = d2::SignHeadWaves(vocab);
    const int m = d2::SignStage1Count(vocab);
    const auto q8 = MakeRandomQ8(vocab, kE, rng, true);

    constexpr int kRows = 7;
    std::vector<_Float16> h(kRows * kE, static_cast<_Float16>(0.f));
    for (int c = 0; c < kE; ++c)
      h[1 * kE + c] = static_cast<_Float16>((c & 1) ? 65504.f : -65504.f);
    for (int c = 0; c < kE; ++c)
      h[2 * kE + c] =
          static_cast<_Float16>((c & 1) ? 5.960464e-8f : -5.960464e-8f);
    for (int c = 0; c < kE; ++c)
      h[3 * kE + c] = static_cast<_Float16>(
          (c % 17 == 0)
              ? std::numeric_limits<float>::infinity()
              : ((c % 19 == 0) ? -std::numeric_limits<float>::infinity()
                               : 0.5f));
    for (int c = 0; c < kE; ++c)
      h[4 * kE + c] = static_cast<_Float16>(
          (c % 11 == 0) ? std::numeric_limits<float>::quiet_NaN() : 1.0f);
    for (int c = 0; c < kE; ++c)
      h[5 * kE + c] =
          static_cast<_Float16>(std::numeric_limits<float>::quiet_NaN());
    std::normal_distribution<float> nd(0.f, 1.f);
    for (int c = 0; c < kE; ++c)
      h[6 * kE + c] = static_cast<_Float16>(nd(rng));

    void* d_q8 = nullptr;
    std::uint32_t* d_tbl = nullptr;
    _Float16* d_h = nullptr;
    float *d_cx = nullptr, *d_tkv = nullptr;
    int *d_s1i = nullptr, *d_tki = nullptr;
    Hip(hipMalloc(&d_q8, q8.size()));
    Hip(hipMalloc(&d_tbl,
                  d2::SignHeadWords(vocab, kE) * sizeof(std::uint32_t)));
    Hip(hipMalloc(&d_h, h.size() * 2));
    Hip(hipMalloc(&d_s1i, static_cast<std::size_t>(kRows) * m * 4));
    Hip(hipMalloc(&d_cx, static_cast<std::size_t>(kRows) * m * 4));
    Hip(hipMalloc(&d_tkv, static_cast<std::size_t>(kRows) * d2::kTopK * 4));
    Hip(hipMalloc(&d_tki, static_cast<std::size_t>(kRows) * d2::kTopK * 4));
    Hip(hipMemcpy(d_q8, q8.data(), q8.size(), hipMemcpyHostToDevice));
    Hip(hipMemcpy(d_h, h.data(), h.size() * 2, hipMemcpyHostToDevice));

    d2::BuildSignHead<S>(nullptr, d_q8, vocab, d_tbl);
    const d2::SignHead sh{d_tbl, vocab, kE, n_waves, n_waves * 256, kE / 32};
    d2::SignShortlist<S>(nullptr, sh, d_h, kRows, d_s1i);

    std::vector<int> s1i(static_cast<std::size_t>(kRows) * m);
    Hip(hipMemcpy(s1i.data(), d_s1i, s1i.size() * 4, hipMemcpyDeviceToHost));
    for (int r = 0; r < kRows; ++r)
      for (int j = 0; j < m; ++j) {
        const int si = s1i[static_cast<std::size_t>(r) * m + j];
        REQUIRE(si >= -1 && si < vocab,
                "Stage1 out-of-range id=%d vocab=%d r=%d j=%d", si, vocab, r,
                j);
      }

    d2::Rescore<S>(nullptr, d_q8, vocab, d_h, d_s1i, kRows, m, d_cx);
    d2::Top16OfList(nullptr, d_cx, d_s1i, kRows, m, d_tkv, d_tki);

    std::vector<float> tkv(kRows * d2::kTopK);
    std::vector<int> tki(kRows * d2::kTopK);
    Hip(hipMemcpy(tkv.data(), d_tkv, tkv.size() * 4, hipMemcpyDeviceToHost));
    Hip(hipMemcpy(tki.data(), d_tki, tki.size() * 4, hipMemcpyDeviceToHost));

    for (int r = 0; r < kRows; ++r) {
      for (int k = 0; k < d2::kTopK; ++k) {
        const int id = tki[r * d2::kTopK + k];
        const float val = tkv[r * d2::kTopK + k];
        REQUIRE(id >= 0 && id < vocab,
                "edge vocab=%d row=%d k=%d out-of-range id=%d", vocab, r, k,
                id);
        REQUIRE(!std::isnan(val), "edge vocab=%d row=%d k=%d NaN val", vocab, r,
                k);
        if (vocab < d2::kTopK && k >= vocab) {
          REQUIRE(id == 0 && std::isinf(val) && val < 0.f,
                  "vocab=%d pad slot k=%d expected (-inf, 0), got (%f, %d)",
                  vocab, k, val, id);
        }
      }
    }

    // Verify exact Rescore agreement against CPU Q8_0 dot product on row 6,
    // plus out-of-range id bounds guard (-1, vocab, vocab + 99).
    std::vector<int> probe_ids(m);
    for (int j = 0; j < m; ++j)
      probe_ids[j] = j % vocab;
    probe_ids[0] = -1;
    probe_ids[1] = vocab;
    probe_ids[2] = vocab + 99;
    Hip(hipMemcpy(d_s1i, probe_ids.data(), m * 4, hipMemcpyHostToDevice));
    d2::Rescore<S>(nullptr, d_q8, vocab, d_h + static_cast<std::size_t>(6) * kE,
                   d_s1i, 1, m, d_cx);
    std::vector<float> got_rescore(m);
    Hip(hipMemcpy(got_rescore.data(), d_cx, m * 4, hipMemcpyDeviceToHost));
    REQUIRE(std::isinf(got_rescore[0]) && got_rescore[0] < 0.f &&
                std::isinf(got_rescore[1]) && got_rescore[1] < 0.f &&
                std::isinf(got_rescore[2]) && got_rescore[2] < 0.f,
            "Rescore out-of-range guard failed for vocab=%d", vocab);
    double max_err = 0.0;
    for (int j = 3; j < m; ++j) {
      const float ref =
          CpuDotQ8(&q8[static_cast<std::size_t>(probe_ids[j]) * (kE / 32) * 34],
                   &h[6 * kE], kE);
      max_err = std::max(max_err,
                         static_cast<double>(std::fabs(got_rescore[j] - ref)));
    }
    REQUIRE(max_err < 1e-3, "Rescore CPU agreement vocab=%d max_err=%.3e",
            vocab, max_err);

    for (void* p : {d_q8, static_cast<void*>(d_tbl), static_cast<void*>(d_h),
                    static_cast<void*>(d_s1i), static_cast<void*>(d_cx),
                    static_cast<void*>(d_tkv), static_cast<void*>(d_tki)})
      (void)hipFree(p);
  }
}

// Verify shortlist recall (Top-1 and Top-16) on synthetic spiked LM-head rows,
// including low-norm signal rows (simulating high-frequency tokens like space).
template<class S>
void CheckRecall(int vocab, int rows, std::mt19937& rng) {
  constexpr int kE = S::E;
  constexpr int kBlocks = kE / 32;
  const int n_waves = d2::SignHeadWaves(vocab);
  const int m = d2::SignStage1Count(vocab);

  const int head_rows = (vocab + 15) / 16 * 16;
  auto q8 = MakeRandomQ8(head_rows, kE, rng, false);
  if (head_rows > vocab)
    std::memset(&q8[static_cast<std::size_t>(vocab) * kBlocks * 34], 0,
                static_cast<std::size_t>(head_rows - vocab) * kBlocks * 34);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<_Float16> h(static_cast<std::size_t>(rows) * kE);
  for (auto& v : h)
    v = static_cast<_Float16>(nd(rng));
  // Inject 8 outlier activation channels per row (mimicking real LLM hidden
  // states where max(|h|)/rms(h) ~ 10) so the low-norm k == 0 row below tests
  // survival without cross-wave pruning.
  for (int r = 0; r < rows; ++r) {
    for (int oc = 0; oc < 8; ++oc)
      h[static_cast<std::size_t>(r) * kE + oc * 32] =
          static_cast<_Float16>((oc & 1) ? -10.f : 10.f);
  }

  std::unordered_set<int> used;
  for (int r = 0; r < rows; ++r) {
    for (int k = 0; k < d2::kTopK; ++k) {
      int tok = 0;
      do {
        tok = static_cast<int>(rng() % vocab);
      } while (!used.insert(tok).second);
      const bool low_norm = (k == 0);
      const float alpha =
          low_norm ? 0.15f : (0.45f - 0.015f * static_cast<float>(k));
      const float noise = low_norm ? 0.12f : 0.5f;
      for (int b = 0; b < kBlocks; ++b) {
        std::uint8_t* blk =
            &q8[(static_cast<std::size_t>(tok) * kBlocks + b) * 34];
        float vals[32];
        float mx = 0.f;
        for (int i = 0; i < 32; ++i) {
          const int c = b * 32 + i;
          const float hc =
              static_cast<float>(h[static_cast<std::size_t>(r) * kE + c]);
          if (low_norm && i == 0 && b < 8)
            vals[i] = (hc >= 0.f) ? 4.0f : -4.0f;
          else
            vals[i] = alpha * hc + noise * nd(rng);
          mx = std::max(mx, std::fabs(vals[i]));
        }
        const float d = mx > 0.f ? mx / 127.f : 1e-4f;
        F2H(d, blk);
        for (int i = 0; i < 32; ++i) {
          const int qv = static_cast<int>(
              std::max(-127.f, std::min(127.f, std::round(vals[i] / d))));
          blk[2 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(qv));
        }
      }
    }
  }

  void* d_q8 = nullptr;
  std::uint32_t* d_tbl = nullptr;
  _Float16* d_h = nullptr;
  float *d_cx = nullptr, *d_tkv = nullptr;
  int *d_s1i = nullptr, *d_tki = nullptr;
  Hip(hipMalloc(&d_q8, q8.size()));
  Hip(hipMalloc(&d_tbl, d2::SignHeadWords(vocab, kE) * sizeof(std::uint32_t)));
  Hip(hipMalloc(&d_h, h.size() * 2));
  Hip(hipMalloc(&d_s1i, static_cast<std::size_t>(rows) * m * 4));
  Hip(hipMalloc(&d_cx, static_cast<std::size_t>(rows) * m * 4));
  Hip(hipMalloc(&d_tkv, static_cast<std::size_t>(rows) * d2::kTopK * 4));
  Hip(hipMalloc(&d_tki, static_cast<std::size_t>(rows) * d2::kTopK * 4));
  Hip(hipMemcpy(d_q8, q8.data(), q8.size(), hipMemcpyHostToDevice));
  Hip(hipMemcpy(d_h, h.data(), h.size() * 2, hipMemcpyHostToDevice));

  float *d_logits = nullptr, *d_tkws = nullptr, *d_refv = nullptr,
        *d_qs = nullptr;
  int* d_refi = nullptr;
  void* d_qa = nullptr;
  Hip(hipMalloc(&d_logits, static_cast<std::size_t>(rows) * head_rows * 4));
  Hip(hipMalloc(&d_tkws, d2::TopKWorkspace(rows, head_rows) * 4));
  Hip(hipMalloc(&d_refv, static_cast<std::size_t>(rows) * d2::kTopK * 4));
  Hip(hipMalloc(&d_refi, static_cast<std::size_t>(rows) * d2::kTopK * 4));
  Hip(hipMalloc(&d_qa, 64 * kE));
  Hip(hipMalloc(&d_qs, 64 * (kE / 32) * 4));
  d2::q8::Gemv8(nullptr, d_q8, head_rows, kE, d_h, d_logits, rows, d_qa, d_qs);
  d2::TopK(nullptr, d_logits, head_rows, vocab, rows, d_tkws, d_refv, d_refi);
  std::vector<int> ref_top16(rows * d2::kTopK);
  Hip(hipMemcpy(ref_top16.data(), d_refi, ref_top16.size() * 4,
                hipMemcpyDeviceToHost));

  d2::BuildSignHead<S>(nullptr, d_q8, vocab, d_tbl);
  const d2::SignHead sh{d_tbl, vocab, kE, n_waves, n_waves * 256, kE / 32};
  d2::SignShortlist<S>(nullptr, sh, d_h, rows, d_s1i);
  d2::Rescore<S>(nullptr, d_q8, vocab, d_h, d_s1i, rows, m, d_cx);
  d2::Top16OfList(nullptr, d_cx, d_s1i, rows, m, d_tkv, d_tki);

  std::vector<int> got_top16(rows * d2::kTopK);
  Hip(hipMemcpy(got_top16.data(), d_tki, got_top16.size() * 4,
                hipMemcpyDeviceToHost));
  int top1_hit = 0, top16_hit = 0;
  for (int r = 0; r < rows; ++r) {
    if (got_top16[r * d2::kTopK] == ref_top16[r * d2::kTopK])
      ++top1_hit;
    std::unordered_set<int> got_set(got_top16.begin() + r * d2::kTopK,
                                    got_top16.begin() + (r + 1) * d2::kTopK);
    for (int k = 0; k < d2::kTopK; ++k)
      top16_hit += got_set.count(ref_top16[r * d2::kTopK + k]) > 0;
  }
  const double r1 = 100.0 * top1_hit / rows;
  const double r16 = 100.0 * top16_hit / (rows * d2::kTopK);
  std::printf("recall V=%d E=%d M=%d: Top-1 %.2f%%, Top-16 %.2f%%\n", vocab, kE,
              m, r1, r16);
  REQUIRE(r1 >= 99.0, "Top-1 recall %.2f%% < 99%%", r1);
  REQUIRE(r16 >= 99.0, "Top-16 recall %.2f%% < 99%%", r16);

  for (void* p : {d_q8, static_cast<void*>(d_tbl), static_cast<void*>(d_h),
                  static_cast<void*>(d_s1i), static_cast<void*>(d_cx),
                  static_cast<void*>(d_tkv), static_cast<void*>(d_tki),
                  static_cast<void*>(d_logits), static_cast<void*>(d_tkws),
                  static_cast<void*>(d_refv), static_cast<void*>(d_refi), d_qa,
                  static_cast<void*>(d_qs)})
    (void)hipFree(p);
}

template<class S>
void BenchShape(const char* name, int vocab, const std::vector<int>& row_counts,
                std::mt19937& rng) {
  constexpr int kE = S::E;
  const int max_rows = *std::max_element(row_counts.begin(), row_counts.end());
  const int head_rows = (vocab + 15) / 16 * 16;
  const int n_waves = d2::SignHeadWaves(vocab);
  const int m = d2::SignStage1Count(vocab);

  const auto q8 = MakeRandomQ8(head_rows, kE, rng, false);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<_Float16> h(static_cast<std::size_t>(max_rows) * kE);
  for (auto& v : h)
    v = static_cast<_Float16>(nd(rng));

  void *d_q8 = nullptr, *d_q2k = nullptr, *d_qa = nullptr;
  std::uint32_t* d_tbl = nullptr;
  _Float16* d_h = nullptr;
  float *d_logits = nullptr, *d_tkws = nullptr, *d_qs = nullptr,
        *d_xs = nullptr, *d_xs16 = nullptr, *d_candv = nullptr, *d_cx = nullptr,
        *d_tkv = nullptr;
  int *d_s1i = nullptr, *d_ci = nullptr, *d_tki = nullptr;

  Hip(hipMalloc(&d_q8, q8.size()));
  Hip(hipMalloc(&d_q2k, static_cast<std::size_t>(head_rows) * (kE / 256) * 84));
  Hip(hipMalloc(&d_tbl, d2::SignHeadWords(vocab, kE) * sizeof(std::uint32_t)));
  Hip(hipMalloc(&d_h, h.size() * 2));
  Hip(hipMalloc(&d_logits, static_cast<std::size_t>(max_rows) * head_rows * 4));
  Hip(hipMalloc(&d_tkws, d2::TopKWorkspace(max_rows, head_rows) * 4));
  Hip(hipMalloc(&d_qa, 64 * kE));
  Hip(hipMalloc(&d_qs, 64 * (kE / 32) * 4));
  Hip(hipMalloc(&d_xs, 64 * (kE / 32) * 4));
  Hip(hipMalloc(&d_xs16, 64 * (kE / 16) * 4));
  Hip(hipMalloc(&d_s1i, static_cast<std::size_t>(max_rows) * m * 4));
  Hip(hipMalloc(&d_candv,
                static_cast<std::size_t>(max_rows) * d2::kShortlist * 4));
  Hip(hipMalloc(&d_ci,
                static_cast<std::size_t>(max_rows) * d2::kShortlist * 4));
  Hip(hipMalloc(&d_cx, static_cast<std::size_t>(max_rows) * m * 4));
  Hip(hipMalloc(&d_tkv, static_cast<std::size_t>(max_rows) * d2::kTopK * 4));
  Hip(hipMalloc(&d_tki, static_cast<std::size_t>(max_rows) * d2::kTopK * 4));
  Hip(hipMemcpy(d_q8, q8.data(), q8.size(), hipMemcpyHostToDevice));
  Hip(hipMemcpy(d_h, h.data(), h.size() * 2, hipMemcpyHostToDevice));

  hipEvent_t ev0, ev1;
  Hip(hipEventCreate(&ev0));
  Hip(hipEventCreate(&ev1));

  auto time_us = [&](auto&& fn, int warmup = 10, int iters = 50) -> double {
    for (int i = 0; i < warmup; ++i)
      fn();
    Hip(hipDeviceSynchronize());
    Hip(hipEventRecord(ev0, nullptr));
    for (int i = 0; i < iters; ++i)
      fn();
    Hip(hipEventRecord(ev1, nullptr));
    Hip(hipEventSynchronize(ev1));
    float ms = 0.f;
    Hip(hipEventElapsedTime(&ms, ev0, ev1));
    return (static_cast<double>(ms) * 1000.0) / iters;
  };

  const double build_q2k_us =
      time_us([&] { d2::Q8ToQ2K(nullptr, d_q8, head_rows, kE, d_q2k); }, 2, 10);
  const double build_sign_us = time_us(
      [&] { d2::BuildSignHead<S>(nullptr, d_q8, vocab, d_tbl); }, 2, 10);
  const d2::SignHead sh{d_tbl, vocab, kE, n_waves, n_waves * 256, kE / 32};

  std::printf("\n=== Benchmark %s (V=%d, E=%d, M=%d) ===\n", name, vocab, kE,
              m);
  std::printf(
      "Load build: Q8ToQ2K %.2f ms (%.1f MiB) vs BuildSignHead %.2f ms (%.1f "
      "MiB)\n",
      build_q2k_us / 1000.0,
      static_cast<double>(head_rows) * (kE / 256) * 84 / (1024.0 * 1024.0),
      build_sign_us / 1000.0,
      static_cast<double>(d2::SignHeadWords(vocab, kE) * 4) /
          (1024.0 * 1024.0));
  std::printf("%5s | %10s | %10s | %12s | %7s | %s\n", "hrows", "Old (us)",
              "New (us)", "S1/Resc/Top", "Speedup", "Old path");
  for (const int rows : row_counts) {
    const double old_us = time_us([&] {
      if (rows <= 32) {
        const void* wh = d_q2k;
        float* yl = d_logits;
        d2::GemvK(nullptr, 10, 1, &wh, &head_rows, kE, d_h, &yl, rows, d_qa,
                  d_qs, d_xs, d_xs16);
        d2::TopK(nullptr, d_logits, head_rows, vocab, rows, d_tkws, d_candv,
                 d_ci, d2::kShortlist);
        d2::Rescore<S>(nullptr, d_q8, vocab, d_h, d_ci, rows, d2::kShortlist,
                       d_cx);
        d2::Top16OfList(nullptr, d_cx, d_ci, rows, d2::kShortlist, d_tkv,
                        d_tki);
      } else {
        d2::q8::Gemv8(nullptr, d_q8, head_rows, kE, d_h, d_logits, rows, d_qa,
                      d_qs);
        d2::TopK(nullptr, d_logits, head_rows, vocab, rows, d_tkws, d_tkv,
                 d_tki);
      }
    });

    const double new_us = time_us([&] {
      d2::SignShortlist<S>(nullptr, sh, d_h, rows, d_s1i);
      d2::Rescore<S>(nullptr, d_q8, vocab, d_h, d_s1i, rows, m, d_cx);
      d2::Top16OfList(nullptr, d_cx, d_s1i, rows, m, d_tkv, d_tki);
    });
    const double s1_us =
        time_us([&] { d2::SignShortlist<S>(nullptr, sh, d_h, rows, d_s1i); });
    const double resc_us = time_us([&] {
      d2::Rescore<S>(nullptr, d_q8, vocab, d_h, d_s1i, rows, m, d_cx);
    });
    const double top_us = time_us(
        [&] { d2::Top16OfList(nullptr, d_cx, d_s1i, rows, m, d_tkv, d_tki); });
    char breakdown[32];
    std::snprintf(breakdown, sizeof(breakdown), "%.0f/%.0f/%.0f", s1_us,
                  resc_us, top_us);
    std::printf("%5d | %10.1f | %10.1f | %12s | %6.2fx | %s\n", rows, old_us,
                new_us, breakdown, old_us / new_us,
                rows <= 32 ? "Q2_K+TopK64" : "Q8_0+TopK16");
  }

  (void)hipEventDestroy(ev0);
  (void)hipEventDestroy(ev1);
  for (void* p : {d_q8, d_q2k, static_cast<void*>(d_tbl),
                  static_cast<void*>(d_h), static_cast<void*>(d_logits),
                  static_cast<void*>(d_tkws), d_qa, static_cast<void*>(d_qs),
                  static_cast<void*>(d_xs), static_cast<void*>(d_xs16),
                  static_cast<void*>(d_s1i), static_cast<void*>(d_candv),
                  static_cast<void*>(d_ci), static_cast<void*>(d_cx),
                  static_cast<void*>(d_tkv), static_cast<void*>(d_tki)})
    (void)hipFree(p);
}

}  // namespace

int main(int argc, char** argv) {
  bool bench = false;
  for (int i = 1; i < argc; ++i)
    if (std::string_view(argv[i]) == "--bench")
      bench = true;

  std::mt19937 rng(42);

  // 1. CPU oracle for BuildSignHead (including small/boundary vocabs & edge Q8)
  CheckBuildSignHead<d2::Shape2304x8>(1, rng, false);
  CheckBuildSignHead<d2::Shape2304x8>(12, rng, true);
  CheckBuildSignHead<d2::Shape2304x8>(257, rng, true);
  CheckBuildSignHead<d2::Shape2304x8>(2048, rng, false);
  CheckBuildSignHead<d2::Shape2304x8>(2049, rng, false);
  CheckBuildSignHead<d2::Shape2304x8>(4096, rng, false);
  CheckBuildSignHead<d2::Shape2304x8>(32512, rng, false);
  CheckBuildSignHead<d2::Shape2304x8>(32513, rng, false);
  CheckBuildSignHead<d2::Shape2048x16>(1025, rng, true);

  // 2. Top16OfList direct unit tests (all P=2/8/16 and wide cached/streaming)
  CheckTop16OfListDirect(rng);

  // 3. Edge vocabs, extreme F16 inputs, Rescore bounds & CPU accuracy
  CheckEdgeInputsAndVocabs<d2::Shape2304x8>(rng);
  CheckEdgeInputsAndVocabs<d2::Shape2048x16>(rng);

  // 4. Bit-identity across all batch sizes (kR = 1, 2, 4, 8, 16; up to R = 64)
  CheckBatchBitIdentity<d2::Shape2304x8>(
      200058, {1, 2, 3, 4, 5, 7, 8, 9, 14, 16, 28, 56, 64}, rng);
  CheckBatchBitIdentity<d2::Shape2048x16>(65536,
                                          {1, 2, 3, 5, 7, 15, 16, 30, 60}, rng);
  CheckBatchBitIdentity<d2::Shape2304x8>(4096, {1, 7, 16}, rng);
  CheckBatchBitIdentity<d2::Shape2048x16>(257, {1, 8, 16}, rng);

  // 5. Spiked LM-head recall verification (including nw=128 cliff V=32513)
  CheckRecall<d2::Shape2304x8>(200058, 16, rng);
  CheckRecall<d2::Shape2048x16>(65536, 16, rng);
  CheckRecall<d2::Shape2048x16>(32513, 16, rng);

  if (bench) {
    BenchShape<d2::Shape2304x8>("Inkling-2-Mini (Shape2304x8)", 200058,
                                {7, 14, 28, 56}, rng);
    BenchShape<d2::Shape2048x16>("LFM3 (Shape2048x16)", 65536, {15, 30, 60},
                                 rng);
  }

  std::printf(g_fail ? "FAILED (%d)\n" : "ALL PASS\n", g_fail);
  return g_fail ? 1 : 0;
}
