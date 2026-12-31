// The batched mHC state pass against the separate kernels it fuses: the
// expand (or the expand of a sum of rows, or the plain state), the mixes over
// it and the collapse with its RMS norm, on random data with an odd token
// count. The small-batch mix with Sinkhorn (several tokens in one launch)
// must match the one-token launch bit for bit.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#include "ds41_v41.h"

namespace {

constexpr uint32_t kHc = 4, kDim = 5120, kMix = 24;

float* Device(const std::vector<float>& host) {
  void* p = nullptr;
  if (hipMalloc(&p, host.size() * sizeof(float)) != hipSuccess)
    return nullptr;
  (void)hipMemcpy(p, host.data(), host.size() * sizeof(float),
                  hipMemcpyHostToDevice);
  return static_cast<float*>(p);
}

std::vector<float> Host(const float* p, std::size_t count) {
  std::vector<float> out(count);
  (void)hipMemcpy(out.data(), p, count * sizeof(float), hipMemcpyDeviceToHost);
  return out;
}

std::vector<float> Random(std::size_t count, float lo, float hi,
                          std::mt19937& rng) {
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> v(count);
  for (auto& x : v)
    x = dist(rng);
  return v;
}

/* Largest |got - want| relative to the largest |want|. */
double RelErr(const std::vector<float>& got, const std::vector<float>& want) {
  double err = 0.0, ref = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    err = std::max(err, (double)std::fabs(got[i] - want[i]));
    ref = std::max(ref, (double)std::fabs(want[i]));
  }
  return ref > 0.0 ? err / ref : err;
}

/* rows < 0: the plain state; otherwise expanded from y plus `rows` rows. */
bool Case(uint32_t n, int rows, std::mt19937& rng) {
  const bool expand = rows >= 0;
  const uint32_t r = expand ? (uint32_t)rows : 0;
  const float eps = 1e-6f;
  const std::size_t state = (std::size_t)n * kHc * kDim;
  auto* h = Device(Random(state, -2.0f, 2.0f, rng));
  auto* y = Device(Random((std::size_t)n * kDim, -2.0f, 2.0f, rng));
  auto* x = Device(Random((std::size_t)n * (r + 1) * kDim, -2.0f, 2.0f, rng));
  auto* post = Device(Random((std::size_t)n * kHc, 0.0f, 2.0f, rng));
  auto* comb = Device(Random((std::size_t)n * kHc * kHc, 0.0f, 1.0f, rng));
  auto* pre = Device(Random((std::size_t)n * kHc, 0.0f, 1.0f, rng));
  auto* norm_w = Device(Random(kDim, 0.5f, 1.5f, rng));
  auto* fn = Device(Random((std::size_t)kMix * kHc * kDim, -0.05f, 0.05f, rng));
  std::vector<float> zeros(state, 0.0f);
  float* want_h = Device(zeros);
  float* got_h = Device(zeros);
  float* want_mix = Device(std::vector<float>((std::size_t)n * kMix));
  float* got_mix = Device(std::vector<float>((std::size_t)n * kMix));
  float* want_xn = Device(std::vector<float>((std::size_t)n * kDim));
  float* got_xn = Device(std::vector<float>((std::size_t)n * kDim));
  const float* src = h;
  bool ok = true;
  if (expand) {
    ok = ds41_v41_hc_expand_sum(x, y, r, h, post, comb, want_h, kHc, kDim, n) ==
         0;
    src = want_h;
  }
  ok = ok && ds41_v41_hc_mixes(fn, src, want_mix, kHc, kDim, eps, n) == 0 &&
       ds41_v41_hc_collapse_norm(src, pre, norm_w, want_xn, kHc, kDim, eps,
                                 n) == 0 &&
       ds41_v41_hc_state_pass(expand ? y : nullptr, x, r, post, comb, h, got_h,
                              pre, norm_w, got_xn, nullptr, fn, got_mix, kHc,
                              kDim, eps, n) == 0 &&
       hipDeviceSynchronize() == hipSuccess;
  if (!ok) {
    std::printf("hc state pass n=%u rows=%d: launch failed\n", n, rows);
    return false;
  }
  const double e_mix = RelErr(Host(got_mix, (std::size_t)n * kMix),
                              Host(want_mix, (std::size_t)n * kMix));
  const double e_xn = RelErr(Host(got_xn, (std::size_t)n * kDim),
                             Host(want_xn, (std::size_t)n * kDim));
  const double e_h =
      expand ? RelErr(Host(got_h, state), Host(want_h, state)) : 0.0;
  const bool pass = e_mix < 1e-5 && e_xn < 1e-5 && e_h < 1e-6;
  std::printf("hc state pass n=%u rows=%d mixes %.2e xn %.2e state %.2e %s\n",
              n, rows, e_mix, e_xn, e_h, pass ? "ok" : "FAIL");
  for (float* p : {h, y, x, post, comb, pre, norm_w, fn, want_h, got_h,
                   want_mix, got_mix, want_xn, got_xn})
    (void)hipFree(p);
  return pass;
}

/* An attention close that stores no state and the deferred FFN close behind
 * it against the two closes that pass the state through memory: identical
 * state, mixes and rows, with the FP16 rows to_half would give. With `summed`
 * the FFN close adds no routed rows (a TP2 rank's), like six rows of zeros. */
bool DeferredCase(uint32_t n, bool summed, std::mt19937& rng) {
  constexpr uint32_t kRows = 6;
  const float eps = 1e-6f;
  const std::size_t dims = (std::size_t)n * kDim, state = dims * kHc;
  const auto h0 = Random(state, -2.0f, 2.0f, rng);
  float *h = Device(h0), *got_h = Device(h0),
        *h2 = Device(std::vector<float>(state)),
        *y0 = Device(Random(dims, -2.0f, 2.0f, rng)),
        *y = Device(Random(dims, -2.0f, 2.0f, rng)),
        *x = Device(summed ? std::vector<float>(dims * kRows)
                           : Random(dims * kRows, -2.0f, 2.0f, rng)),
        *norm_w = Device(Random(kDim, 0.5f, 1.5f, rng)),
        *fn =
            Device(Random((std::size_t)kMix * kHc * kDim, -0.05f, 0.05f, rng));
  float *post[2], *comb[2], *pre[2], *want_mix[2], *got_mix[2], *want_xn[2],
      *got_xn[2];
  uint16_t *want_half[2], *got_half[2];
  for (int i = 0; i < 2; i++) {
    post[i] = Device(Random((std::size_t)n * kHc, 0.0f, 2.0f, rng));
    comb[i] = Device(Random((std::size_t)n * kHc * kHc, 0.0f, 1.0f, rng));
    pre[i] = Device(Random((std::size_t)n * kHc, 0.0f, 1.0f, rng));
    for (float** p : {&want_mix[i], &got_mix[i]})
      *p = Device(std::vector<float>((std::size_t)n * kMix));
    for (float** p : {&want_xn[i], &got_xn[i]})
      *p = Device(std::vector<float>(dims));
    for (uint16_t** p : {&want_half[i], &got_half[i]})
      (void)hipMalloc(p, dims * sizeof(uint16_t));
  }
  const bool ok =
      ds41_v41_hc_state_pass(y0, nullptr, 0, post[0], comb[0], h, h2, pre[0],
                             norm_w, want_xn[0], nullptr, fn, want_mix[0], kHc,
                             kDim, eps, n) == 0 &&
      ds41_v41_hc_state_pass(y, x, kRows, post[1], comb[1], h2, h, pre[1],
                             norm_w, want_xn[1], nullptr, fn, want_mix[1], kHc,
                             kDim, eps, n) == 0 &&
      ds41_v41_hc_state_pass(y0, nullptr, 0, post[0], comb[0], got_h, nullptr,
                             pre[0], norm_w, got_xn[0], got_half[0], fn,
                             got_mix[0], kHc, kDim, eps, n) == 0 &&
      ds41_v41_hc_state_pass_deferred(
          y0, post[0], comb[0], y, summed ? nullptr : x, summed ? 0 : kRows,
          post[1], comb[1], got_h, pre[1], norm_w, got_xn[1], got_half[1], fn,
          got_mix[1], kHc, kDim, eps, n) == 0 &&
      ds41_v41_to_half(want_xn[0], want_half[0], dims) == 0 &&
      ds41_v41_to_half(want_xn[1], want_half[1], dims) == 0 &&
      hipDeviceSynchronize() == hipSuccess;
  bool same = ok;
  const auto equal = [&](const void* a, const void* b, std::size_t bytes) {
    std::vector<uint8_t> x(bytes), y(bytes);
    (void)hipMemcpy(x.data(), a, bytes, hipMemcpyDeviceToHost);
    (void)hipMemcpy(y.data(), b, bytes, hipMemcpyDeviceToHost);
    return x == y;
  };
  if (ok) {
    same = equal(h, got_h, state * sizeof(float));
    for (int i = 0; i < 2; i++)
      same = same &&
             equal(want_mix[i], got_mix[i],
                   (std::size_t)n * kMix * sizeof(float)) &&
             equal(want_xn[i], got_xn[i], dims * sizeof(float)) &&
             equal(want_half[i], got_half[i], dims * sizeof(uint16_t));
  }
  std::printf("hc deferred closes n=%u%s: %s\n", n, summed ? " summed" : "",
              !ok    ? "launch failed"
              : same ? "identical"
                     : "FAIL");
  for (float* p : {h, got_h, h2, y0, y, x, norm_w, fn})
    (void)hipFree(p);
  for (int i = 0; i < 2; i++) {
    for (float* p : {post[i], comb[i], pre[i], want_mix[i], got_mix[i],
                     want_xn[i], got_xn[i]})
      (void)hipFree(p);
    (void)hipFree(want_half[i]);
    (void)hipFree(got_half[i]);
  }
  return ok && same;
}

/* Tokens in one launch, and in one per rank for `first` of the mixes and the
 * rest, against one launch per token: identical mixes, pre, post and comb. */
bool MixCase(uint32_t n, uint32_t first, std::mt19937& rng) {
  const float eps = 1e-6f, hc_eps = 1e-6f;
  const uint32_t iters = 20;
  auto* h = Device(Random((std::size_t)n * kHc * kDim, -2.0f, 2.0f, rng));
  auto* fn = Device(Random((std::size_t)kMix * kHc * kDim, -0.05f, 0.05f, rng));
  auto* scale = Device(Random(3, 0.5f, 1.5f, rng));
  auto* base = Device(Random(kMix, -0.5f, 0.5f, rng));
  const std::size_t sizes[4] = {(std::size_t)n * kMix, (std::size_t)n * kHc,
                                (std::size_t)n * kHc,
                                (std::size_t)n * kHc * kHc};
  float *want[4], *got[4];
  for (int i = 0; i < 4; i++) {
    want[i] = Device(std::vector<float>(sizes[i]));
    got[i] = Device(std::vector<float>(sizes[i]));
  }
  bool ok = true;
  for (uint32_t t = 0; t < n && ok; t++)
    ok = ds41_v41_hc_mix(fn, h + (std::size_t)t * kHc * kDim, scale, base,
                         want[0] + t * kMix, want[1] + t * kHc,
                         want[2] + t * kHc, want[3] + t * kHc * kHc, kHc, kDim,
                         eps, iters, hc_eps, 1, nullptr, 0) == 0;
  /* The unordered launch shares its partial sums with the one before. */
  ok = ok && hipDeviceSynchronize() == hipSuccess &&
       ds41_v41_hc_mix(fn, h, scale, base, got[0], got[1], got[2], got[3], kHc,
                       kDim, eps, iters, hc_eps, n, nullptr, 1) == 0 &&
       hipDeviceSynchronize() == hipSuccess;
  bool same = ok;
  const auto compare = [&] {
    for (int i = 0; i < 4 && ok; i++) {
      const auto a = Host(want[i], sizes[i]), b = Host(got[i], sizes[i]);
      same = same &&
             std::memcmp(a.data(), b.data(), sizes[i] * sizeof(float)) == 0;
    }
  };
  compare();
  if (n <= 16) {
    const uint32_t width = kHc * kDim, rest = kMix - first;
    float* const parts[2] = {Device(std::vector<float>((std::size_t)n * first)),
                             Device(std::vector<float>((std::size_t)n * rest))};
    ok = ok &&
         ds41_v41_hc_mix_rows(fn, h, parts[0], first, width, eps, n, nullptr) ==
             0 &&
         hipDeviceSynchronize() == hipSuccess &&
         ds41_v41_hc_mix_rows(fn + (std::size_t)first * width, h, parts[1],
                              rest, width, eps, n, nullptr) == 0 &&
         hipDeviceSynchronize() == hipSuccess;
    const auto a = Host(parts[0], (std::size_t)n * first),
               b = Host(parts[1], (std::size_t)n * rest);
    std::vector<float> joined;
    for (uint32_t t = 0; t < n; t++) {
      joined.insert(joined.end(), a.begin() + t * first,
                    a.begin() + (t + 1) * first);
      joined.insert(joined.end(), b.begin() + t * rest,
                    b.begin() + (t + 1) * rest);
    }
    for (int i = 0; i < 4; i++) {
      (void)hipFree(got[i]);
      got[i] = Device(i ? std::vector<float>(sizes[i]) : joined);
    }
    ok = ok &&
         ds41_v41_hc_mix_finish(got[0], scale, base, got[1], got[2], got[3],
                                kHc, iters, hc_eps, n, nullptr) == 0 &&
         hipDeviceSynchronize() == hipSuccess;
    compare();
    for (float* p : parts)
      (void)hipFree(p);
  }
  std::printf("hc mix n=%u against one token per launch: %s\n", n,
              !ok    ? "launch failed"
              : same ? "identical"
                     : "FAIL");
  for (float* p : {h, fn, scale, base})
    (void)hipFree(p);
  for (int i = 0; i < 4; i++) {
    (void)hipFree(want[i]);
    (void)hipFree(got[i]);
  }
  return ok && same;
}

/* Mixes on a side stream (a streamed decoder's expert prediction) overlapping
 * the null stream's must leave both sides' outputs as they are alone. */
bool OverlappedMixCase(uint32_t n, std::mt19937& rng) {
  constexpr int kRounds = 400;
  float* const fn =
      Device(Random((std::size_t)kMix * kHc * kDim, -0.02f, 0.02f, rng));
  float* const scale = Device(Random(3, 0.5f, 1.5f, rng));
  float* const base = Device(Random(kMix, -1.0f, 1.0f, rng));
  const std::size_t state = (std::size_t)n * kHc * kDim;
  float* const h[2] = {Device(Random(state, -1.0f, 1.0f, rng)),
                       Device(Random(state, -1.0f, 1.0f, rng))};
  /* Per side: mixes, pre, post and comb of n tokens. */
  const std::size_t rows = (std::size_t)n * 2 * kMix;
  float* const out[2] = {Device(std::vector<float>(rows)),
                         Device(std::vector<float>(rows))};
  hipStream_t side = nullptr;
  bool ok = fn && scale && base && h[0] && h[1] && out[0] && out[1] &&
            hipStreamCreateWithFlags(&side, hipStreamNonBlocking) == hipSuccess;
  const auto mix = [&](int i, hipStream_t stream) {
    float* const pre = out[i] + (std::size_t)n * kMix;
    float* const post = pre + (std::size_t)n * kHc;
    return ds41_v41_hc_mix(fn, h[i], scale, base, out[i], pre, post,
                           post + (std::size_t)n * kHc, kHc, kDim, 1e-6f, 20,
                           1e-6f, n, stream, 0) == 0;
  };
  std::vector<float> want[2];
  for (int i = 0; i < 2 && ok; ++i) {
    ok = mix(i, nullptr) && hipDeviceSynchronize() == hipSuccess;
    want[i] = Host(out[i], rows);
  }
  int wrong = 0;
  for (int round = 0; round < kRounds && ok; ++round) {
    for (int k = 0; k < 4 && ok; ++k)
      ok = mix(0, nullptr) && mix(1, side);
    ok = ok && hipDeviceSynchronize() == hipSuccess;
    for (int i = 0; i < 2 && ok; ++i)
      wrong += Host(out[i], rows) != want[i];
  }
  for (float* p : {fn, scale, base, h[0], h[1], out[0], out[1]})
    (void)hipFree(p);
  if (side)
    (void)hipStreamDestroy(side);
  std::printf("overlapped mixes n=%u: %d of %d outputs differ\n", n, wrong,
              2 * kRounds);
  return ok && wrong == 0;
}

/* The close of a decode step's attention half reads the post, comb and pre of
 * an unordered mix that counts no steps, so it must be an ordinary launch: one
 * behind a ticket would not wait for the mix. A step that the host counts late
 * holds the mix back, and the close must still give the bits it gives behind
 * an ordinary mix. */
bool HeldMixCase(std::mt19937& rng) {
  constexpr uint32_t n = 1;
  const float eps = 1e-6f, hc_eps = 1e-6f;
  const uint32_t iters = 20;
  const std::size_t state = (std::size_t)n * kHc * kDim,
                    out = (std::size_t)n * kDim,
                    coefficients = (std::size_t)n * (2 * kHc + kHc * kHc);
  float* const h = Device(Random(state, -2.0f, 2.0f, rng));
  float* const y = Device(Random(out, -2.0f, 2.0f, rng));
  float* const fn =
      Device(Random((std::size_t)kMix * kHc * kDim, -0.05f, 0.05f, rng));
  float* const scale = Device(Random(3, 0.5f, 1.5f, rng));
  float* const base = Device(Random(kMix, -0.5f, 0.5f, rng));
  float* const norm_w = Device(Random(kDim, 0.5f, 1.5f, rng));
  float* const mixes = Device(std::vector<float>((std::size_t)n * kMix));
  /* Coefficients that an earlier mix left, unlike this one's. */
  float* const pre = Device(Random(coefficients, 2.0f, 3.0f, rng));
  float* const next = Device(std::vector<float>(state));
  float* const xn = Device(std::vector<float>(out));
  uint32_t* gate = nullptr;
  bool ok = h && y && fn && scale && base && norm_w && mixes && pre && next &&
            xn &&
            hipHostMalloc(&gate, sizeof(uint32_t), hipHostMallocCoherent) ==
                hipSuccess;
  if (ok)
    __atomic_store_n(gate, 0u, __ATOMIC_RELEASE);
  float* const post = pre + (std::size_t)n * kHc;
  float* const comb = post + (std::size_t)n * kHc;
  const auto mix = [&](const ds41_v41_ticket* after) {
    return ds41_v41_hc_mix(fn, h, scale, base, mixes, pre, post, comb, kHc,
                           kDim, eps, iters, hc_eps, n, nullptr, after ? 1 : 0,
                           after) == 0;
  };
  const auto close = [&] {
    return ds41_v41_hc_expand_collapse_norm(y, h, post, comb, next, pre, norm_w,
                                            xn, kHc, kDim, eps, n) == 0;
  };
  const ds41_v41_ticket held{gate, 1};
  ok = ok && hipDeviceSynchronize() == hipSuccess && mix(&held) && close();
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  if (gate)
    __atomic_store_n(gate, 1u, __ATOMIC_RELEASE);
  ok = ok && hipDeviceSynchronize() == hipSuccess;
  const auto held_state = Host(next, state), held_xn = Host(xn, out);
  ok = ok && mix(nullptr) && close() && hipDeviceSynchronize() == hipSuccess;
  const auto want_state = Host(next, state), want_xn = Host(xn, out);
  const bool same = held_state == want_state && held_xn == want_xn;
  std::printf("hc close behind a held-back mix %s\n", !ok    ? "launch failed"
                                                      : same ? "identical"
                                                             : "FAIL");
  for (float* p : {h, y, fn, scale, base, norm_w, mixes, pre, next, xn})
    (void)hipFree(p);
  (void)hipHostFree(gate);
  return ok && same;
}

bool ExpandCollapseCase(uint32_t n, int rows, std::mt19937& rng) {
  const bool sum = rows > 0;
  const uint32_t r = sum ? (uint32_t)rows : 0;
  const float eps = 1e-6f;
  const std::size_t state = (std::size_t)n * kHc * kDim;
  auto* h = Device(Random(state, -2.0f, 2.0f, rng));
  auto* y = Device(Random((std::size_t)n * kDim, -2.0f, 2.0f, rng));
  auto* x = Device(Random((std::size_t)n * (r + 1) * kDim, -2.0f, 2.0f, rng));
  auto* post = Device(Random((std::size_t)n * kHc, 0.0f, 2.0f, rng));
  auto* comb = Device(Random((std::size_t)n * kHc * kHc, 0.0f, 1.0f, rng));
  auto* pre = Device(Random((std::size_t)n * kHc, 0.0f, 1.0f, rng));
  auto* norm_w = Device(Random(kDim, 0.5f, 1.5f, rng));
  auto* want_h = Device(std::vector<float>(state));
  auto* got_h = Device(std::vector<float>(state));
  auto* want_xn = Device(std::vector<float>((std::size_t)n * kDim));
  auto* got_xn = Device(std::vector<float>((std::size_t)n * kDim));
  const bool ticketed = !sum && n <= 16;
  ds41_v41_ticket ticket{};
  bool ok =
      (!ticketed ||
       (hipMalloc(&ticket.done, sizeof(uint32_t)) == hipSuccess &&
        hipMemset(ticket.done, 0, sizeof(uint32_t)) == hipSuccess)) &&
      (sum ? ds41_v41_hc_expand_sum(x, y, r, h, post, comb, want_h, kHc, kDim,
                                    n) == 0
           : ds41_v41_hc_expand(y, h, post, comb, want_h, kHc, kDim, n) == 0) &&
      ds41_v41_hc_collapse_norm(want_h, pre, norm_w, want_xn, kHc, kDim, eps,
                                n) == 0 &&
      (sum ? ds41_v41_hc_expand_sum_collapse_norm(x, y, r, h, post, comb, got_h,
                                                  pre, norm_w, got_xn, kHc,
                                                  kDim, eps, n) == 0
           : ds41_v41_hc_expand_collapse_norm(
                 y, h, post, comb, got_h, pre, norm_w, got_xn, kHc, kDim, eps,
                 n, ticketed ? &ticket : nullptr) == 0) &&
      hipDeviceSynchronize() == hipSuccess;
  // The unordered form counts one step for each token.
  if (ticketed) {
    uint32_t steps = 0;
    ok = ok &&
         hipMemcpy(&steps, ticket.done, sizeof(steps), hipMemcpyDeviceToHost) ==
             hipSuccess &&
         steps == n && ticket.count == n;
    (void)hipFree(ticket.done);
  }
  const auto wh = Host(want_h, state), gh = Host(got_h, state);
  const auto wx = Host(want_xn, (std::size_t)n * kDim),
             gx = Host(got_xn, (std::size_t)n * kDim);
  const bool same =
      ok && std::memcmp(wh.data(), gh.data(), state * sizeof(float)) == 0 &&
      std::memcmp(wx.data(), gx.data(),
                  (std::size_t)n * kDim * sizeof(float)) == 0;
  std::printf("hc expand+collapse n=%u rows=%d: %s (state %.2e xn %.2e)\n", n,
              rows,
              !ok    ? "launch failed"
              : same ? "identical"
                     : "FAIL",
              RelErr(gh, wh), RelErr(gx, wx));
  for (float* p :
       {h, y, x, post, comb, pre, norm_w, want_h, got_h, want_xn, got_xn})
    (void)hipFree(p);
  return ok && same;
}

// The guessed experts are the router's own choice for inputs that are the
// guess's, but for the norms' weights, when three experts stand out for each
// token: the likeliest of every token first, and none twice.
bool RouteGuessCase(std::mt19937& rng) {
  constexpr uint32_t kExperts = 384, kTokens = 2;
  const uint64_t bytes = ds41_v41_route_sketch_bytes(kExperts, kDim);
  if (bytes == 0 || ds41_v41_route_sketch_bytes(kExperts, kDim - 256) != 0)
    return false;
  const auto x = Random(kTokens * kDim, -1.0f, 1.0f, rng);
  const auto from = Random(kDim, 0.5f, 1.5f, rng);
  const auto to = Random(kDim, 0.5f, 1.5f, rng);
  const auto bias = Random(kExperts, -0.2f, 0.2f, rng);
  auto w = Random((std::size_t)kExperts * kDim, -0.1f, 0.1f, rng);
  // The likeliest first; none a multiple of 128 rows from another.
  const int32_t planted[kTokens][3] = {{383, 5, 200}, {17, 5, 301}};
  for (uint32_t t = 0; t < kTokens; ++t)
    for (std::size_t g = 0; g < 3; ++g)
      for (uint32_t i = 0; i < kDim; ++i)
        w[(std::size_t)planted[t][g] * kDim + i] +=
            std::copysign(0.06f - 0.015f * (float)g, x[t * kDim + i]);
  std::vector<uint16_t> narrow(w.size());
  for (std::size_t i = 0; i < w.size(); ++i) {
    uint32_t bits = 0;
    std::memcpy(&bits, &w[i], 4);
    narrow[i] = static_cast<uint16_t>(bits >> 16);
  }
  uint16_t* d_w = nullptr;
  void* sketch = nullptr;
  int32_t* ids = nullptr;
  bool ok =
      hipMalloc(&d_w, narrow.size() * sizeof(uint16_t)) == hipSuccess &&
      hipMemcpy(d_w, narrow.data(), narrow.size() * sizeof(uint16_t),
                hipMemcpyHostToDevice) == hipSuccess &&
      hipMalloc(&sketch, bytes) == hipSuccess &&
      hipMalloc(&ids, DS41_V41_ROUTE_GUESSES * sizeof(int32_t)) == hipSuccess;
  float *d_x = Device(x), *d_from = Device(from), *d_to = Device(to),
        *d_bias = Device(bias);
  ok = ok &&
       ds41_v41_route_sketch(d_w, d_from, d_to, kExperts, kDim, sketch) == 0;
  const std::vector<int32_t> wants[] = {
      {383, 5, 200}, {383, 17, 5, 200, 301}, {383, 5, 200}};
  // In turn: the kernel leaves its words ready for the next launch.
  for (const std::vector<int32_t>& want : wants) {
    std::vector<int32_t> got(want.size(), -1);
    ok = ok &&
         hipMemset(ids, 0xff, want.size() * sizeof(int32_t)) == hipSuccess &&
         hipDeviceSynchronize() == hipSuccess &&
         ds41_v41_guess_routes(sketch, d_x, want.size() > 3 ? kTokens : 1,
                               d_bias, ids, want.size(), kExperts, kDim) == 0 &&
         hipDeviceSynchronize() == hipSuccess &&
         hipMemcpy(got.data(), ids, got.size() * sizeof(int32_t),
                   hipMemcpyDeviceToHost) == hipSuccess &&
         got == want;
  }
  std::printf("route guess: %s\n", ok ? "as expected" : "FAIL");
  for (void* p : {(void*)d_w, sketch, (void*)ids, (void*)d_x, (void*)d_from,
                  (void*)d_to, (void*)d_bias})
    (void)hipFree(p);
  return ok;
}

// The router behind its sketch routes as the whole router does, bit for bit,
// and reads fewer rows: those it leaves out have no logit. Two experts with the
// same row and bias tie. In turn, chained by a ticket and with ranked rows: the
// kernels leave the sketch's words ready for the next launch.
bool RouterSketchCase(uint32_t n, std::mt19937& rng) {
  constexpr uint32_t kExperts = 384, kTop = 6, kRanks = 12;
  auto w = Random((std::size_t)kExperts * kDim, -0.5f, 0.5f, rng);
  auto bias = Random(kExperts, -0.2f, 0.2f, rng);
  std::copy_n(w.begin() + 7 * (std::size_t)kDim, kDim,
              w.begin() + 300 * (std::size_t)kDim);
  bias[300] = bias[7];
  // A block of zeros, and one whose largest weight stands alone.
  std::fill_n(w.begin() + 9 * (std::size_t)kDim + 64, 32, 0.0f);
  w[11 * (std::size_t)kDim + 5] = 3.0f;
  std::vector<uint16_t> narrow(w.size());
  for (std::size_t i = 0; i < w.size(); ++i) {
    uint32_t bits = 0;
    std::memcpy(&bits, &w[i], 4);
    narrow[i] = static_cast<uint16_t>(bits >> 16);
  }
  const uint64_t bytes = ds41_v41_router_sketch_bytes(kExperts, kDim);
  uint16_t* d_w = nullptr;
  void* sketch = nullptr;
  int32_t *d_ids = nullptr, *d_ranked = nullptr;
  ds41_v41_ticket ticket{};
  bool ok = bytes != 0 &&
            ds41_v41_router_sketch_bytes(kExperts, kDim - 256) == 0 &&
            hipMalloc(&d_w, narrow.size() * sizeof(uint16_t)) == hipSuccess &&
            hipMemcpy(d_w, narrow.data(), narrow.size() * sizeof(uint16_t),
                      hipMemcpyHostToDevice) == hipSuccess &&
            hipMalloc(&sketch, bytes) == hipSuccess &&
            hipMalloc(&d_ids, (std::size_t)n * kTop * sizeof(int32_t)) ==
                hipSuccess &&
            hipMalloc(&d_ranked, (std::size_t)n * kRanks * sizeof(int32_t)) ==
                hipSuccess &&
            hipMalloc(&ticket.done, sizeof(uint32_t)) == hipSuccess &&
            hipMemset(ticket.done, 0, sizeof(uint32_t)) == hipSuccess &&
            ds41_v41_router_sketch(d_w, kExperts, kDim, sketch) == 0;
  auto* d_x = Device(Random((std::size_t)n * kDim, -1.0f, 1.0f, rng));
  auto* d_bias = Device(bias);
  auto* d_logits = Device(std::vector<float>((std::size_t)n * kExperts));
  auto* d_weights = Device(std::vector<float>((std::size_t)n * kTop));
  struct Routed {
    std::vector<float> logits, weights;
    std::vector<int32_t> ids, ranked;
  };
  const auto run = [&](void* with, ds41_v41_ticket* on, bool ranks) {
    Routed r;
    r.ids.resize((std::size_t)n * kTop);
    r.ranked.resize((std::size_t)n * kRanks, -1);
    ok = ok &&
         ds41_v41_router_bf16_route(
             d_w, d_x, d_logits, d_bias, d_ids, d_weights, kExperts, kDim, kTop,
             2.5f, n, nullptr, ranks ? d_ranked : nullptr, ranks ? kRanks : 0,
             on, nullptr, nullptr, with) == 0 &&
         hipDeviceSynchronize() == hipSuccess &&
         hipMemcpy(r.ids.data(), d_ids, r.ids.size() * sizeof(int32_t),
                   hipMemcpyDeviceToHost) == hipSuccess &&
         (!ranks || hipMemcpy(r.ranked.data(), d_ranked,
                              r.ranked.size() * sizeof(int32_t),
                              hipMemcpyDeviceToHost) == hipSuccess);
    r.logits = Host(d_logits, (std::size_t)n * kExperts);
    r.weights = Host(d_weights, (std::size_t)n * kTop);
    return r;
  };
  std::size_t left_out = 0;
  for (const bool ranks : {false, true})
    for (ds41_v41_ticket* on : {&ticket, (ds41_v41_ticket*)nullptr}) {
      const Routed want = run(nullptr, on, ranks), got = run(sketch, on, ranks);
      ok = ok && want.ids == got.ids && want.ranked == got.ranked &&
           std::memcmp(want.weights.data(), got.weights.data(),
                       want.weights.size() * sizeof(float)) == 0;
      for (std::size_t i = 0; i < want.logits.size() && ok; ++i) {
        const bool out = got.logits[i] == -INFINITY;
        left_out += out;
        ok = out || got.logits[i] == want.logits[i];
      }
    }
  // A row that one of the tokens needs is computed for all of them.
  ok = ok && left_out > (n == 1 ? 2 * kExperts : 0);
  std::printf("router sketch n=%u: %s, %.0f of %u rows a token left out\n", n,
              ok ? "identical routes" : "FAIL", (double)left_out / (4.0 * n),
              kExperts);
  for (void* p :
       {(void*)d_w, sketch, (void*)d_ids, (void*)d_ranked, (void*)ticket.done,
        (void*)d_x, (void*)d_bias, (void*)d_logits, (void*)d_weights})
    (void)hipFree(p);
  return ok;
}

bool RouterFusedCase(uint32_t n, std::mt19937& rng) {
  constexpr uint32_t kExperts = 384, kTop = 6;
  const float scale = 2.5f;
  const auto wf = Random((std::size_t)kExperts * kDim, -0.5f, 0.5f, rng);
  std::vector<uint16_t> wbf16(wf.size());
  for (std::size_t i = 0; i < wf.size(); ++i) {
    uint32_t bits = 0;
    std::memcpy(&bits, &wf[i], 4);
    wbf16[i] = static_cast<uint16_t>(bits >> 16);
  }
  uint16_t* d_w = nullptr;
  (void)hipMalloc(&d_w, wbf16.size() * sizeof(uint16_t));
  (void)hipMemcpy(d_w, wbf16.data(), wbf16.size() * sizeof(uint16_t),
                  hipMemcpyHostToDevice);
  auto* d_x = Device(Random((std::size_t)n * kDim, -1.0f, 1.0f, rng));
  auto* d_bias = Device(Random(kExperts, -0.2f, 0.2f, rng));
  auto* want_l = Device(std::vector<float>((std::size_t)n * kExperts));
  auto* got_l = Device(std::vector<float>((std::size_t)n * kExperts));
  auto* want_w = Device(std::vector<float>((std::size_t)n * kTop));
  auto* got_w = Device(std::vector<float>((std::size_t)n * kTop));
  int32_t *want_i = nullptr, *got_i = nullptr;
  (void)hipMalloc(&want_i, (std::size_t)n * kTop * sizeof(int32_t));
  (void)hipMalloc(&got_i, (std::size_t)n * kTop * sizeof(int32_t));
  bool ok = true;
  for (uint32_t t = 0; t < n && ok; t += 8) {
    const uint32_t m = std::min(8u, n - t);
    ok = ds41_v41_matmul_bf16(d_w, d_x + (std::size_t)t * kDim,
                              want_l + (std::size_t)t * kExperts, kExperts,
                              kDim, m) == 0;
  }
  // Unordered launches chained by a ticket give the same routes.
  ds41_v41_ticket ticket{};
  ok = ok && hipMalloc(&ticket.done, sizeof(uint32_t)) == hipSuccess &&
       hipMemset(ticket.done, 0, sizeof(uint32_t)) == hipSuccess &&
       ds41_v41_route(want_l, d_bias, want_i, want_w, kExperts, kTop, scale, n,
                      nullptr, 0) == 0 &&
       ds41_v41_router_bf16_route(d_w, d_x, got_l, d_bias, got_i, got_w,
                                  kExperts, kDim, kTop, scale, n, nullptr,
                                  nullptr, 0, &ticket) == 0 &&
       hipDeviceSynchronize() == hipSuccess;
  std::vector<int32_t> wi((std::size_t)n * kTop), gi((std::size_t)n * kTop);
  (void)hipMemcpy(wi.data(), want_i, wi.size() * sizeof(int32_t),
                  hipMemcpyDeviceToHost);
  (void)hipMemcpy(gi.data(), got_i, gi.size() * sizeof(int32_t),
                  hipMemcpyDeviceToHost);
  const auto wl = Host(want_l, (std::size_t)n * kExperts),
             gl = Host(got_l, (std::size_t)n * kExperts);
  const auto ww = Host(want_w, (std::size_t)n * kTop),
             gw = Host(got_w, (std::size_t)n * kTop);
  bool same =
      ok && std::memcmp(wl.data(), gl.data(), wl.size() * sizeof(float)) == 0 &&
      wi == gi &&
      std::memcmp(ww.data(), gw.data(), ww.size() * sizeof(float)) == 0;
  std::printf("router bf16+route n=%u: %s\n", n,
              !ok    ? "launch failed"
              : same ? "identical"
                     : "FAIL");
  // Ranked rows (the store's route_width): both routers again with ranks
  // 7..12 written beside the routes. Routes and weights stay bit-identical;
  // each row's first kTop ranks are its ids and the rest distinct experts.
  constexpr uint32_t kRanks = 12;
  auto* rw_w = Device(std::vector<float>((std::size_t)n * kTop));
  auto* rg_w = Device(std::vector<float>((std::size_t)n * kTop));
  int32_t *rw_i = nullptr, *rg_i = nullptr, *rw_r = nullptr, *rg_r = nullptr;
  (void)hipMalloc(&rw_i, (std::size_t)n * kTop * sizeof(int32_t));
  (void)hipMalloc(&rg_i, (std::size_t)n * kTop * sizeof(int32_t));
  (void)hipMalloc(&rw_r, (std::size_t)n * kRanks * sizeof(int32_t));
  (void)hipMalloc(&rg_r, (std::size_t)n * kRanks * sizeof(int32_t));
  const bool rok = ok &&
                   ds41_v41_route(want_l, d_bias, rw_i, rw_w, kExperts, kTop,
                                  scale, n, rw_r, kRanks) == 0 &&
                   ds41_v41_router_bf16_route(d_w, d_x, got_l, d_bias, rg_i,
                                              rg_w, kExperts, kDim, kTop, scale,
                                              n, nullptr, rg_r, kRanks) == 0 &&
                   hipDeviceSynchronize() == hipSuccess;
  std::vector<int32_t> ri((std::size_t)n * kTop), gri((std::size_t)n * kTop),
      rr((std::size_t)n * kRanks), grr((std::size_t)n * kRanks);
  (void)hipMemcpy(ri.data(), rw_i, ri.size() * sizeof(int32_t),
                  hipMemcpyDeviceToHost);
  (void)hipMemcpy(gri.data(), rg_i, gri.size() * sizeof(int32_t),
                  hipMemcpyDeviceToHost);
  (void)hipMemcpy(rr.data(), rw_r, rr.size() * sizeof(int32_t),
                  hipMemcpyDeviceToHost);
  (void)hipMemcpy(grr.data(), rg_r, grr.size() * sizeof(int32_t),
                  hipMemcpyDeviceToHost);
  const auto rww = Host(rw_w, (std::size_t)n * kTop),
             rgw = Host(rg_w, (std::size_t)n * kTop);
  bool ranks_ok =
      rok && ri == wi && gri == wi && rr == grr &&
      std::memcmp(rww.data(), ww.data(), ww.size() * sizeof(float)) == 0 &&
      std::memcmp(rgw.data(), ww.data(), ww.size() * sizeof(float)) == 0;
  for (uint32_t t = 0; t < n && ranks_ok; ++t) {
    const int32_t* row = rr.data() + (std::size_t)t * kRanks;
    for (uint32_t j = 0; j < kRanks && ranks_ok; ++j) {
      ranks_ok = row[j] >= 0 && row[j] < (int32_t)kExperts &&
                 (j >= kTop || row[j] == wi[(std::size_t)t * kTop + j]);
      for (uint32_t i = 0; i < j && ranks_ok; ++i)
        ranks_ok = row[i] != row[j];
    }
  }
  // CPU reference: the ranks are the row's best 12 by the routing choice
  // sqrt(softplus(logit)) + bias, best first. The tolerance covers only
  // last-bit differences between the device and host math.
  const auto bias = Host(d_bias, kExperts);
  constexpr float kTol = 1e-5f;
  for (uint32_t t = 0; t < n && ranks_ok; ++t) {
    const float* lt = wl.data() + (std::size_t)t * kExperts;
    const auto choice = [&](int32_t e) {
      const float x = lt[e];
      return std::sqrt(x > 20.0f ? x : std::log1p(std::exp(x))) + bias[e];
    };
    const int32_t* row = rr.data() + (std::size_t)t * kRanks;
    for (uint32_t j = 1; j < kRanks && ranks_ok; ++j)
      ranks_ok = choice(row[j]) <= choice(row[j - 1]) + kTol;
    const float last = choice(row[kRanks - 1]);
    for (int32_t e = 0; e < (int32_t)kExperts && ranks_ok; ++e)
      ranks_ok = std::find(row, row + kRanks, e) != row + kRanks ||
                 choice(e) <= last + kTol;
  }
  std::printf("router ranked rows n=%u: %s\n", n,
              !rok       ? "launch failed"
              : ranks_ok ? "identical routes, ranks ok"
                         : "FAIL");
  (void)hipFree(rw_i);
  (void)hipFree(rg_i);
  (void)hipFree(rw_r);
  (void)hipFree(rg_r);
  (void)hipFree(rw_w);
  (void)hipFree(rg_w);
  same = same && ranks_ok;
  (void)hipFree(d_w);
  (void)hipFree(want_i);
  (void)hipFree(got_i);
  for (float* p : {d_x, d_bias, want_l, got_l, want_w, got_w})
    (void)hipFree(p);
  return ok && same;
}

/* Times one layer's two closes of n tokens, the attention's and the FFN's
 * with six routed rows, and hashes the state, mixes and collapsed rows they
 * leave, for comparing kernel builds. */
void Bench(uint32_t n, std::mt19937& rng) {
  const float eps = 1e-6f;
  const std::size_t state = (std::size_t)n * kHc * kDim;
  /* A repeated random pattern. */
  const auto fill = [&](std::size_t count, float lo, float hi) {
    const auto pattern =
        Random(std::min<std::size_t>(count, 1u << 20), lo, hi, rng);
    std::vector<float> v(count);
    for (std::size_t i = 0; i < count; ++i)
      v[i] = pattern[(i + i / pattern.size() * 7919) % pattern.size()];
    return Device(v);
  };
  float *h = fill(state, -2.0f, 2.0f),
        *h2 = fill(state, 0.0f, 1.0f),  // keeps the random sequence
            *attn = fill((std::size_t)n * kDim, -2.0f, 2.0f),
        *sd = fill((std::size_t)n * kDim, -2.0f, 2.0f),
        *down6 = fill((std::size_t)n * 6 * kDim, -2.0f, 2.0f),
        *post = fill((std::size_t)n * kHc, 0.0f, 0.5f),
        *comb = fill((std::size_t)n * kHc * kHc, 0.0f, 0.25f),
        *pre = fill((std::size_t)n * kHc, 0.0f, 1.0f),
        *norm_w = fill(kDim, 0.5f, 1.5f),
        *fn = fill((std::size_t)kMix * kHc * kDim, -0.05f, 0.05f),
        *mixes = fill((std::size_t)n * kMix, 0.0f, 1.0f),
        *xn = fill((std::size_t)n * kDim, 0.0f, 1.0f);
  uint16_t* half = nullptr;
  (void)hipMalloc(&half, (std::size_t)n * kDim * sizeof(uint16_t));
  uint64_t hash = 1469598103934665603ull;
  const auto add = [&](const void* p, std::size_t bytes) {
    std::vector<uint32_t> v(bytes / 4);
    (void)hipMemcpy(v.data(), p, bytes, hipMemcpyDeviceToHost);
    for (const uint32_t w : v)
      hash = (hash ^ w) * 1099511628211ull;
  };
  const auto layer = [&](bool hashed) {
    int rc =
        ds41_v41_hc_state_pass(attn, nullptr, 0, post, comb, h, nullptr, pre,
                               norm_w, xn, half, fn, mixes, kHc, kDim, eps, n);
    if (hashed) {
      add(xn, (std::size_t)n * kDim * 4);
      add(half, (std::size_t)n * kDim * 2);
      add(mixes, (std::size_t)n * kMix * 4);
    }
    rc |= ds41_v41_hc_state_pass_deferred(attn, post, comb, sd, down6, 6, post,
                                          comb, h, pre, norm_w, nullptr, half,
                                          fn, mixes, kHc, kDim, eps, n);
    if (hashed) {
      add(h, state * 4);
      add(half, (std::size_t)n * kDim * 2);
      add(mixes, (std::size_t)n * kMix * 4);
    }
    return rc;
  };
  int rc = layer(true);
  hipEvent_t start, stop;
  (void)hipEventCreate(&start);
  (void)hipEventCreate(&stop);
  constexpr int kReps = 20;
  (void)hipEventRecord(start);
  for (int i = 0; i < kReps; ++i)
    rc |= layer(false);
  (void)hipEventRecord(stop);
  (void)hipEventSynchronize(stop);
  float ms = 0.0f;
  (void)hipEventElapsedTime(&ms, start, stop);
  std::printf("hc closes n=%u %.3f ms a layer hash %016llx%s\n", n, ms / kReps,
              (unsigned long long)hash, rc ? " FAILED" : "");
  for (float* p :
       {h, h2, attn, sd, down6, post, comb, pre, norm_w, fn, mixes, xn})
    (void)hipFree(p);
  (void)hipFree(half);
}

// The rows of attn_q_a and attn_kv that each rank of a pair computes, against
// the launch of both whole matrices: every row bit for bit.
bool DividedInputsCase(int type, uint32_t n, std::mt19937& rng) {
  constexpr uint32_t kQa = 1024, kKv = 512, kFirst = 768, kSlices = 8;
  const std::size_t block = type == 8 ? 34 : 210;  // Q8_0 or Q6_K
  const std::size_t values = type == 8 ? 32 : 256;
  const std::size_t row = kDim / values * block;
  std::vector<uint8_t> w((kQa + kKv) * row);
  for (auto& b : w)
    b = static_cast<uint8_t>(rng());
  // The blocks' FP16 scales, the first or the last two bytes: 1/256 to 1/128.
  for (std::size_t at = type == 8 ? 0 : block - 2; at < w.size(); at += block) {
    const auto scale = static_cast<uint16_t>(0x1c00 | (rng() & 0x3ff));
    std::memcpy(&w[at], &scale, 2);
  }
  uint8_t* d_w = nullptr;
  bool ok =
      hipMalloc(&d_w, w.size()) == hipSuccess &&
      hipMemcpy(d_w, w.data(), w.size(), hipMemcpyHostToDevice) == hipSuccess;
  auto* x = Device(Random((std::size_t)n * kDim, -2.0f, 2.0f, rng));
  const std::vector<float> none((std::size_t)n * (kQa + kKv));
  float *whole = Device(none), *rank0 = Device(none), *rank1 = Device(none);
  float* const whole_kv = whole + (std::size_t)n * kQa;
  float* const rank1_kv = rank1 + (std::size_t)n * (kQa - kFirst);
  const uint8_t* const kv = d_w + kQa * row;
  ok = ok &&
       ds41_v41_gemv_pair(type, d_w, whole, kQa, kv, whole_kv, kKv, x, kDim,
                          kSlices, n) == 0 &&
       ds41_v41_gemv(type, d_w, x, rank0, kFirst, kDim, 0, kSlices, n, kDim,
                     kFirst) == 0 &&
       ds41_v41_gemv_pair(type, d_w + kFirst * row, rank1, kQa - kFirst, kv,
                          rank1_kv, kKv, x, kDim, kSlices, n) == 0 &&
       hipDeviceSynchronize() == hipSuccess;
  const auto want = Host(whole, none.size()), a = Host(rank0, none.size()),
             b = Host(rank1, none.size());
  for (uint32_t t = 0; t < n && ok; ++t) {
    const float* const qa = &want[(std::size_t)t * kQa];
    ok = std::memcmp(qa, &a[(std::size_t)t * kFirst], kFirst * sizeof(float)) ==
             0 &&
         std::memcmp(qa + kFirst, &b[(std::size_t)t * (kQa - kFirst)],
                     (kQa - kFirst) * sizeof(float)) == 0;
  }
  ok = ok && std::isfinite(want[0]) && want[0] != 0.0f &&
       std::memcmp(&want[(std::size_t)n * kQa],
                   &b[(std::size_t)n * (kQa - kFirst)],
                   (std::size_t)n * kKv * sizeof(float)) == 0;
  std::printf("divided inputs type=%d n=%u: %s\n", type, n,
              ok ? "identical" : "FAIL");
  (void)hipFree(d_w);
  for (float* p : {x, whole, rank0, rank1})
    (void)hipFree(p);
  return ok;
}

// A read-ahead whose matvecs never start gives up. The third in a row does so
// at once, and the next ones get another queue.
bool StuckReadOnCase() {
  constexpr uint64_t kBytes = 64ull << 20;  // more than one reads ahead
  uint8_t* w = nullptr;
  bool ok = hipMalloc(&w, kBytes) == hipSuccess &&
            hipDeviceSynchronize() == hipSuccess;
  ds41_v41_read_on_list list{};
  list.next[list.count++] = {.w = w,
                             .up = nullptr,
                             .table = nullptr,
                             .up_table = nullptr,
                             .ids = nullptr,
                             .bytes = kBytes,
                             .slots = 1};
  double ms[5] = {};
  for (double& each : ms) {
    const auto start = std::chrono::steady_clock::now();
    ok = ok && ds41_v41_read_on(&list) == 0;
    ds41_v41_read_on_finish();
    each = std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - start)
               .count();
  }
  ok = ok && ms[2] < ms[1] / 2 && ms[3] > ms[2];
  std::printf("stuck read-ahead: %.2f %.2f %.2f %.2f %.2f ms: %s\n", ms[0],
              ms[1], ms[2], ms[3], ms[4], ok ? "as expected" : "FAIL");
  (void)hipFree(w);
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::printf("no HIP device\n");
    return 77;
  }
  std::mt19937 rng(41);
  /* --bench N: timing and output hash only. */
  if (argc == 3 && !std::strcmp(argv[1], "--bench")) {
    Bench((uint32_t)std::atoi(argv[2]), rng);
    return 0;
  }
  bool ok = true;
  for (uint32_t n : {16u, 37u})
    for (int rows : {-1, 0, 6})
      ok = Case(n, rows, rng) && ok;
  for (uint32_t n : {16u, 37u})
    for (bool summed : {false, true})
      ok = DeferredCase(n, summed, rng) && ok;
  ok = HeldMixCase(rng) && ok;
  for (uint32_t n : {2u, 5u, 6u, 9u, 16u, 17u, 20u, 40u})
    ok = MixCase(n, n % 2 ? 12 : 8, rng) && ok;
  for (uint32_t n : {1u, 5u, 16u})
    ok = OverlappedMixCase(n, rng) && ok;
  /* Up to 16 tokens take the split kernels, more the one-block form. */
  for (uint32_t n : {1u, 4u, 8u, 16u, 17u})
    for (int rows : {0, 6})
      ok = ExpandCollapseCase(n, rows, rng) && ok;
  ok = RouteGuessCase(rng) && ok;
  for (const uint32_t n : {1u, 2u, 3u, 5u, 8u})
    ok = RouterSketchCase(n, rng) && ok;
  for (uint32_t n : {1u, 2u, 3u, 4u, 5u, 8u, 13u, 16u, 32u})
    ok = RouterFusedCase(n, rng) && ok;
  for (const int type : {8, 14})
    for (uint32_t n : {1u, 2u, 5u, 6u})
      ok = DividedInputsCase(type, n, rng) && ok;
  ok = StuckReadOnCase() && ok;
  return ok ? 0 : 1;
}
