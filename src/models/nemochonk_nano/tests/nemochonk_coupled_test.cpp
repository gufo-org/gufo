// Coupled (Gumbel-max) sampling statistics, on the host: the token
// frequencies of the coupled rule (argmax over the min-p set of (l - m) / T +
// CoupledGumbel(key, pos, id)) match softmax(l / T) over that set, whether
// the draws vary the position or the seed; neighbouring positions and seeds
// are independent; the uniforms are uniform and strictly inside (0, 1); and
// CoupledDraftPick picks what the rule picks from a candidate list. Every
// statistic is deterministic (fixed seeds); thresholds are chi-square
// quantiles at p = 1e-4. With a GPU, hipk::CoupledArgmax (CoupledPicker)
// must pick the rule's token from whole, screened and short rows.
#include "src/models/nemochonk_nano/nemochonk_coupled.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "src/models/nemochonk_nano/nemochonk_config.hpp"

namespace {

using namespace gufo::models::nemochonk;

int g_failures = 0;

void Expect(bool ok, const char* what) {
  std::printf("%s: %s\n", ok ? "ok" : "FAIL", what);
  if (!ok)
    ++g_failures;
}

/// The chi-square quantile at 1 - 1e-4 (Wilson-Hilferty).
double Critical(int df) {
  const double z = 3.719;
  const double a = 2.0 / (9.0 * df);
  return df * std::pow(1.0 - a + z * std::sqrt(a), 3.0);
}

/// The coupled rule over a logits vector (ids 0..n-1): the reference the
/// device kernel and CoupledDraftPick implement.
int Pick(const std::vector<float>& l, const CoupledSampling& c,
         std::uint32_t pos) {
  const float m = *std::max_element(l.begin(), l.end());
  const auto key = c.expanded();
  int best = -1;
  float bs = -INFINITY;
  for (int i = 0; i < static_cast<int>(l.size()); ++i) {
    const float d = l[i] - m;
    if (!(d >= c.delta) || !(d > -INFINITY))
      continue;
    const float s =
        d / c.temperature +
        hipk::CoupledGumbel(key, pos, static_cast<std::uint32_t>(i));
    if (s > bs) {
      bs = s;
      best = i;
    }
  }
  return best;
}

/// softmax(l / T) over the min-p set (double).
std::vector<double> Target(const std::vector<float>& l,
                           const CoupledSampling& c) {
  const float m = *std::max_element(l.begin(), l.end());
  std::vector<double> p(l.size(), 0.0);
  double z = 0.0;
  for (std::size_t i = 0; i < l.size(); ++i)
    if (l[i] - m >= c.delta) {
      p[i] = std::exp(static_cast<double>(l[i] - m) / c.temperature);
      z += p[i];
    }
  for (auto& v : p)
    v /= z;
  return p;
}

/// Pearson's statistic of counts against probabilities (cells of
/// probability 0 must stay empty; they are checked, not counted).
double ChiSquare(const std::vector<long>& counts, const std::vector<double>& p,
                 long n, int& df, bool& outside) {
  double x = 0.0;
  df = -1;
  outside = false;
  for (std::size_t i = 0; i < counts.size(); ++i) {
    if (p[i] == 0.0) {
      outside = outside || counts[i] != 0;
      continue;
    }
    const double e = p[i] * static_cast<double>(n);
    x += (static_cast<double>(counts[i]) - e) * (counts[i] - e) / e;
    ++df;
  }
  return x;
}

void Frequencies(const char* name, const std::vector<float>& l, float t,
                 float min_p, bool vary_seed) {
  constexpr long kDraws = 400000;
  std::vector<long> counts(l.size(), 0);
  for (long k = 0; k < kDraws; ++k) {
    const std::uint64_t seed = vary_seed ? static_cast<std::uint64_t>(k) : 7;
    const auto pos = static_cast<std::uint32_t>(vary_seed ? 4096 : k);
    const auto c = MakeCoupledSampling(seed, t, min_p, 1u << 18);
    ++counts[static_cast<std::size_t>(Pick(l, c, pos))];
  }
  const auto c = MakeCoupledSampling(0, t, min_p, 1u << 18);
  int df = 0;
  bool outside = false;
  const double x = ChiSquare(counts, Target(l, c), kDraws, df, outside);
  char what[256];
  std::snprintf(what, sizeof what,
                "%s (%s varying): chi2 %.1f, df %d, critical %.1f, none "
                "outside S: %s",
                name, vary_seed ? "seed" : "position", x, df, Critical(df),
                outside ? "NO" : "yes");
  Expect(!outside && x < Critical(df), what);
}

/// Independence of the picks at (seed, pos) and a neighbour (pos + 1, or
/// seed + 1): chi-square of the joint table against the product of the
/// marginals' target probabilities.
void Independence(bool neighbour_seed) {
  const std::vector<float> l = {2.0f, 1.5f, 1.0f, 0.2f};
  constexpr long kDraws = 300000;
  const auto c0 = MakeCoupledSampling(0, 1.0f, 0.0f, 1u << 18);
  const auto p = Target(l, c0);
  const std::size_t k = l.size();
  std::vector<long> joint(k * k, 0);
  for (long j = 0; j < kDraws; ++j) {
    const std::uint64_t seed =
        neighbour_seed ? static_cast<std::uint64_t>(2 * j) : 99;
    const auto pos = static_cast<std::uint32_t>(neighbour_seed ? 17 : 2 * j);
    const auto a = MakeCoupledSampling(seed, 1.0f, 0.0f, 1u << 18);
    const auto b = MakeCoupledSampling(neighbour_seed ? seed + 1 : seed, 1.0f,
                                       0.0f, 1u << 18);
    const int x = Pick(l, a, pos);
    const int y = Pick(l, b, neighbour_seed ? pos : pos + 1);
    ++joint[static_cast<std::size_t>(x) * k + static_cast<std::size_t>(y)];
  }
  std::vector<double> pj(k * k);
  for (std::size_t x = 0; x < k; ++x)
    for (std::size_t y = 0; y < k; ++y)
      pj[x * k + y] = p[x] * p[y];
  int df = 0;
  bool outside = false;
  const double x = ChiSquare(joint, pj, kDraws, df, outside);
  char what[256];
  std::snprintf(what, sizeof what,
                "independent picks of neighbouring %s: chi2 %.1f, df %d, "
                "critical %.1f",
                neighbour_seed ? "seeds" : "positions", x, df, Critical(df));
  Expect(x < Critical(df), what);
}

/// The uniforms: 64 equal bins over (0, 1), across positions, ids and
/// seeds, and the extremes strictly inside.
void Uniforms() {
  constexpr int kBins = 64;
  std::vector<long> bins(kBins, 0);
  long n = 0;
  bool inside = true;
  for (std::uint64_t seed = 0; seed < 4; ++seed) {
    const auto key = hipk::CoupledExpand(seed);
    for (std::uint32_t pos = 0; pos < 256; ++pos)
      for (std::uint32_t id = 0; id < 256; ++id) {
        const auto j =
            static_cast<std::uint32_t>(hipk::CoupledBits(key, pos, id) >> 41);
        const float u = (static_cast<float>(j) + 0.5f) * (1.0f / 8388608.0f);
        inside = inside && u > 0.0f && u < 1.0f;
        ++bins[static_cast<std::size_t>(u * kBins)];
        ++n;
      }
  }
  const float lo = 0.5f * (1.0f / 8388608.0f);
  const float hi = (8388607.0f + 0.5f) * (1.0f / 8388608.0f);
  inside = inside && lo > 0.0f && hi < 1.0f &&
           std::isfinite(-std::log(-std::log(lo))) &&
           std::isfinite(-std::log(-std::log(hi)));
  std::vector<double> p(kBins, 1.0 / kBins);
  int df = 0;
  bool outside = false;
  const double x = ChiSquare(bins, p, n, df, outside);
  char what[256];
  std::snprintf(what, sizeof what,
                "uniforms: chi2 %.1f, df %d, critical %.1f; strictly inside "
                "(0, 1) with finite Gumbels: %s",
                x, df, Critical(df), inside ? "yes" : "NO");
  Expect(inside && x < Critical(df), what);
}

/// CoupledDraftPick over MtpDraftTop-style candidates (best first, some
/// outside the vocabulary or non-finite) picks the rule's token, and its
/// second-best is the rule's pick without the best.
void DraftPick() {
  bool same = true;
  for (std::uint32_t pos = 0; pos < 2000; ++pos) {
    std::int32_t ids[kCoupledDraftTop];
    float lg[kCoupledDraftTop];
    for (int i = 0; i < kCoupledDraftTop; ++i) {
      ids[i] = static_cast<std::int32_t>((pos * 7919u + i * 104729u) % 1000u);
      lg[i] = 3.0f - 0.6f * i - 0.001f * static_cast<float>(pos % 13);
    }
    ids[5] = 5000;  // past the vocabulary: never picked
    lg[7] = -INFINITY;
    const auto c = MakeCoupledSampling(pos / 100, 0.8f, 0.01f, 1000);
    const auto d = CoupledDraftPick(ids, lg, kCoupledDraftTop, pos, c);
    // The reference over the candidates as a sparse vocabulary.
    const auto key = c.expanded();
    int best = -1, alt = -1;
    float bs = -INFINITY, as = -INFINITY;
    for (int i = 0; i < kCoupledDraftTop; ++i) {
      const float dd = lg[i] - lg[0];
      if (ids[i] >= 1000 || !(dd >= c.delta) || !(dd > -INFINITY))
        continue;
      const float s =
          dd / c.temperature +
          hipk::CoupledGumbel(key, pos, static_cast<std::uint32_t>(ids[i]));
      if (s > bs) {
        as = bs;
        alt = best;
        bs = s;
        best = ids[i];
      } else if (s > as) {
        as = s;
        alt = ids[i];
      }
    }
    same = same && d.best == best && d.alt == alt && d.p_best > 0.0f &&
           d.p_best <= 1.0f && d.p_alt <= d.p_best;
  }
  Expect(same, "CoupledDraftPick == the coupled rule over its candidates");
}

/// CoupledPicker against the rule on device rows: whole rows of random
/// logits, screened rows (-inf outside a margin) and a vocabulary shorter
/// than the row. A different pick is allowed only at a near tie (within
/// 1e-5 of the rule's best score: the device may round the score's
/// multiply-add or log differently).
void DevicePicks() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::printf("skip: no GPU for the device picks\n");
    return;
  }
  constexpr int kRows = 6;
  constexpr std::size_t kV = Config::kVocab;
  std::vector<float> host(kRows * kV);
  std::uint64_t x = 12345;
  const auto next = [&] {
    x = hipk::CoupledMix(x + 0x9E3779B97F4A7C15ULL);
    return static_cast<float>(x >> 40) / 16777216.0f;
  };
  for (int r = 0; r < kRows; ++r)
    for (std::size_t i = 0; i < kV; ++i) {
      float v = 8.0f * next() - 4.0f + (i % 977 == 0 ? 6.0f : 0.0f);
      if (r >= 3 && v < 6.0f)
        v = -INFINITY;  // screened: only the high rows hold values
      host[r * kV + i] = v;
    }
  float* dev = nullptr;
  if (hipMalloc(&dev, host.size() * sizeof(float)) != hipSuccess ||
      hipMemcpy(dev, host.data(), host.size() * sizeof(float),
                hipMemcpyHostToDevice) != hipSuccess) {
    Expect(false, "device rows");
    return;
  }
  CoupledPicker pk;
  bool same = true;
  int near = 0, checked = 0;
  struct Sampler {
    float t, min_p;
    std::uint32_t vocab;
  };
  for (const Sampler sm :
       {Sampler{1.0f, 0.005f, 262144}, Sampler{0.7f, 0.05f, 262144},
        Sampler{1.3f, 0.0f, 200000}}) {
    for (std::uint64_t seed = 0; seed < 3; ++seed) {
      const auto c = MakeCoupledSampling(seed, sm.t, sm.min_p, sm.vocab);
      std::uint32_t pos[kRows];
      for (int r = 0; r < kRows; ++r)
        pos[r] = 1000 + static_cast<std::uint32_t>(r * 3 + seed);
      std::int32_t ids[kRows];
      float vals[kRows];
      pk.Pick(nullptr, dev, kRows, pos, c, ids, vals);
      const auto key = c.expanded();
      const float inv_t = 1.0f / c.temperature;
      for (int r = 0; r < kRows; ++r) {
        const float* row = host.data() + r * kV;
        const float m = *std::max_element(row, row + sm.vocab);
        int best = -1;
        float bs = -INFINITY, dev_score = -INFINITY;
        for (std::uint32_t i = 0; i < sm.vocab; ++i) {
          const float d = row[i] - m;
          if (!(d >= c.delta) || !(d > -INFINITY))
            continue;
          const float sc = d * inv_t + hipk::CoupledGumbel(key, pos[r], i);
          if (sc > bs) {
            bs = sc;
            best = static_cast<int>(i);
          }
          if (static_cast<int>(i) == ids[r])
            dev_score = sc;
        }
        ++checked;
        if (ids[r] == best && vals[r] == row[best])
          continue;
        if (ids[r] >= 0 && std::fabs(dev_score - bs) < 1e-5f) {
          ++near;
          continue;
        }
        same = false;
      }
    }
  }
  (void)hipFree(dev);
  char what[160];
  std::snprintf(what, sizeof what,
                "device picks == the rule (%d rows, %d near ties)", checked,
                near);
  Expect(same, what);
}

}  // namespace

int main() {
  // A peaked and a flat row, the default sampler (T 1, min-p 0.005) and
  // T 0.7 with min-p 0.05 (which drops the tail), and plain temperature.
  const std::vector<float> peaked = {4.0f, 2.5f,  2.2f,  1.0f,  0.5f,
                                     0.0f, -1.0f, -2.0f, -3.0f, -6.0f};
  const std::vector<float> flat = {1.0f, 0.9f, 0.8f, 0.8f, 0.7f,  0.5f,
                                   0.3f, 0.2f, 0.1f, 0.0f, -0.5f, -1.0f};
  for (const bool seed : {false, true}) {
    Frequencies("peaked, T 1, min-p 0.005", peaked, 1.0f, 0.005f, seed);
    Frequencies("peaked, T 0.7, min-p 0.05", peaked, 0.7f, 0.05f, seed);
    Frequencies("flat, T 1.3, no min-p", flat, 1.3f, 0.0f, seed);
  }
  Independence(false);
  Independence(true);
  Uniforms();
  DraftPick();
  DevicePicks();
  std::printf("%s\n", g_failures == 0 ? "ALL PASS" : "FAILED");
  return g_failures == 0 ? 0 : 1;
}
