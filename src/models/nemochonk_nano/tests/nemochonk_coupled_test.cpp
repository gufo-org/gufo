// Coupled (Gumbel-max) sampling statistics, on the host: the token
// frequencies of the coupled rule (argmax over the min-p set of (l - m) / T +
// CoupledGumbel(key, pos, id)) match softmax(l / T) over that set, whether
// the draws vary the position or the seed; neighbouring positions and seeds
// are independent; the uniforms are uniform and strictly inside (0, 1); and
// CoupledDraftPick picks what the rule picks from a candidate list. Every
// statistic is deterministic (fixed seeds); thresholds are chi-square
// quantiles at p = 1e-4. With a GPU, hipk::CoupledArgmax (CoupledPicker)
// must pick the rule's token from whole, screened and short rows.
//
// Guided selection (a grammar's allowed tokens): its frequencies match
// softmax(l / T) over the allowed tokens within T ln(min_p) of the best
// allowed one, also when the row's best tokens are refused; a listed choice
// (GuidedPick) is the whole row's (GuidedPickRow) whenever the list proves
// it; and the device lists every value of the window (CoupledPicker::Near),
// or counts more than it holds.
#include "src/models/nemochonk_nano/nemochonk_coupled.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <utility>
#include <vector>

#include "src/models/nemochonk_nano/nemochonk_config.hpp"
#include "src/models/nemochonk_nano/nemochonk_engine.hpp"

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
/// outside the vocabulary or non-finite) picks the rule's token with the
/// gaps sharpened, its second-best is the pick without the best, and their
/// probabilities are the rule's own.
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
    double z = 0.0, pb = 0.0, pa = 0.0;
    for (int i = 0; i < kCoupledDraftTop; ++i) {
      const float dd = lg[i] - lg[0];
      if (ids[i] >= 1000 || !(dd >= c.delta) || !(dd > -INFINITY))
        continue;
      const float g =
          hipk::CoupledGumbel(key, pos, static_cast<std::uint32_t>(ids[i]));
      const double w = std::exp(static_cast<double>(dd / c.temperature + g));
      const float s = kCoupledDraftSharpness * dd / c.temperature + g;
      z += w;
      if (s > bs) {
        as = bs;
        alt = best;
        pa = pb;
        bs = s;
        best = ids[i];
        pb = w;
      } else if (s > as) {
        as = s;
        alt = ids[i];
        pa = w;
      }
    }
    same = same && d.best == best && d.alt == alt &&
           std::abs(d.p_best - pb / z) < 1e-4 &&
           std::abs(d.p_alt - pa / z) < 1e-4;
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

/// A row's values within `window` of its maximum, as the device lists them.
struct List {
  std::vector<std::int32_t> ids;
  std::vector<float> values;
  float max{0.0f};
};
List Listed(const std::vector<float>& l, float window) {
  List out;
  out.max = *std::max_element(l.begin(), l.end());
  for (std::size_t i = l.size(); i-- > 0;)  // any order
    if (l[i] - out.max >= window) {
      out.ids.push_back(static_cast<std::int32_t>(i));
      out.values.push_back(l[i]);
    }
  return out;
}

/// Guided picks with `allowed` tokens against the masked min-p distribution.
/// `window`: the listed part of the row; `proven` whether it must prove
/// every pick or none (the whole row then decides).
void GuidedFrequencies(const char* name, const std::vector<float>& l,
                       const std::vector<bool>& allowed, float t, float min_p,
                       float window, bool proven) {
  constexpr long kDraws = 400000;
  const auto n = static_cast<std::uint32_t>(l.size());
  std::vector<float> masked = l;
  for (std::size_t i = 0; i < l.size(); ++i)
    if (!allowed[i])
      masked[i] = -INFINITY;
  const auto allows = [&](std::int32_t id) {
    return allowed[static_cast<std::size_t>(id)];
  };
  const auto list = Listed(l, window);
  std::vector<long> counts(l.size(), 0);
  long listed = 0;
  std::size_t queries = 0;
  for (long k = 0; k < kDraws; ++k) {
    const auto g = MakeGuided(MakeCoupledSampling(7, t, min_p, n), n);
    const auto pos = static_cast<std::uint32_t>(k);
    auto id = GuidedPick(g, list.ids, list.values, list.max, window, pos,
                         allows, &queries);
    listed += id ? 1 : 0;
    if (!id)
      id = GuidedPickRow(g, l, pos, allows);
    ++counts[static_cast<std::size_t>(*id)];
  }
  const auto c = MakeCoupledSampling(0, t, min_p, n);
  int df = 0;
  bool outside = false;
  const double x = ChiSquare(counts, Target(masked, c), kDraws, df, outside);
  char what[256];
  std::snprintf(what, sizeof what,
                "guided %s: chi2 %.1f, df %d, critical %.1f, none outside S: "
                "%s, proven by the list %ld of %ld, %.2f queries a pick",
                name, x, df, Critical(df), outside ? "NO" : "yes", listed,
                kDraws, static_cast<double>(queries) / kDraws);
  Expect(!outside && x < Critical(df) && listed == (proven ? kDraws : 0), what);
}

/// Random rows with ties, random masks and windows: a proven GuidedPick is
/// GuidedPickRow's, greedy and coupled, and both kinds of row occur.
void GuidedListed() {
  std::uint64_t x = 99;
  const auto next = [&] {
    x = hipk::CoupledMix(x + 0x9E3779B97F4A7C15ULL);
    return static_cast<float>(x >> 40) / 16777216.0f;
  };
  constexpr std::size_t kN = 400;
  int proven = 0, open = 0;
  bool same = true;
  for (int trial = 0; trial < 6000; ++trial) {
    std::vector<float> l(kN);
    std::vector<bool> allowed(kN);
    const float refuse = trial % 3 == 0 ? 0.98f : 0.5f;
    for (std::size_t i = 0; i < kN; ++i) {
      l[i] = std::round(80.0f * next() * next()) / 8.0f;  // ties
      allowed[i] = next() > refuse;
    }
    allowed[static_cast<std::size_t>(next() * (kN - 1))] = true;
    std::optional<CoupledSampling> c;
    if (trial % 2 != 0)
      c = MakeCoupledSampling(static_cast<std::uint64_t>(trial), 0.8f, 0.05f,
                              kN);
    const auto g = MakeGuided(c, kN);
    const float window = -8.0f * next();
    const auto list = Listed(l, window);
    const auto allows = [&](std::int32_t id) {
      return allowed[static_cast<std::size_t>(id)];
    };
    std::size_t queries = 0;
    const auto pos = static_cast<std::uint32_t>(trial);
    const auto a = GuidedPick(g, list.ids, list.values, list.max, window, pos,
                              allows, &queries);
    if (!a) {
      ++open;
      continue;
    }
    ++proven;
    same = same && *a == GuidedPickRow(g, l, pos, allows);
  }
  char what[160];
  std::snprintf(what, sizeof what,
                "listed guided picks == whole rows (%d proven, %d left to the "
                "whole row)",
                proven, open);
  Expect(same && proven > 1000 && open > 1000, what);
}

/// CoupledPicker::Near: each row's values within the window, exactly; a row
/// with more than it holds says so (its refused leaders could hide S).
void DeviceLists() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::printf("skip: no GPU for the device lists\n");
    return;
  }
  constexpr int kRows = 4;
  constexpr std::size_t kV = Config::kVocab;
  std::vector<float> host(kRows * kV, -INFINITY);
  for (int r = 0; r < kRows; ++r)
    for (std::size_t i = 0; i < kV; ++i)
      if (r != 1 || i % 5 == 0) {  // row 1 screened
        const auto h = hipk::CoupledMix(i * 7 + static_cast<std::size_t>(r));
        host[static_cast<std::size_t>(r) * kV + i] =
            static_cast<float>(h >> 44) / 65536.0f - (h % 512 != 0 ? 14.0f : 0);
      }
  for (std::size_t i = 0; i < 3000; ++i)  // row 3: past the list
    host[3 * kV + i * 80] = 30.0f;
  float* dev = nullptr;
  if (hipMalloc(&dev, host.size() * sizeof(float)) != hipSuccess ||
      hipMemcpy(dev, host.data(), host.size() * sizeof(float),
                hipMemcpyHostToDevice) != hipSuccess) {
    Expect(false, "device rows");
    return;
  }
  CoupledPicker pk;
  bool same = true;
  std::size_t listed = 0;
  for (const std::uint32_t vocab : {262144u, 200000u}) {
    const float window = -7.0f;
    const auto* near = pk.Near(nullptr, dev, kRows, vocab, window);
    for (int r = 0; r < kRows; ++r) {
      const auto* row = host.data() + static_cast<std::size_t>(r) * kV;
      const auto want = Listed(std::vector<float>(row, row + vocab), window);
      same = same && near[r].max == want.max &&
             static_cast<std::size_t>(near[r].count) == want.ids.size();
      if (near[r].count > hipk::kNearCap)
        continue;
      std::vector<std::int32_t> ids(near[r].ids, near[r].ids + near[r].count);
      for (std::size_t i = 0; i < ids.size(); ++i)
        same = same && near[r].values[i] == row[ids[i]];
      std::sort(ids.begin(), ids.end());
      auto w = want.ids;
      std::sort(w.begin(), w.end());
      same = same && ids == w;
      listed += ids.size();
    }
    same = same && near[3].count > hipk::kNearCap;
  }
  (void)hipFree(dev);
  char what[160];
  std::snprintf(what, sizeof what,
                "device lists == the rows' windows (%zu values), and a row "
                "past the list is reported",
                listed);
  Expect(same && listed > 100, what);
}

}  // namespace

/// Filtered sampling: the distribution of a row's device list is the
/// sampler's of the whole row, entry for entry, or not given; also when the
/// values far from the maximum are only bounded from above.
void FilteredRowsMatch() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::printf("skip: no GPU for the filtered rows\n");
    return;
  }
  constexpr int kRows = 8;
  constexpr std::size_t kV = Config::kVocab, kUsed = 262000;
  std::vector<float> host(kRows * kV);
  std::uint64_t x = 99;
  const auto next = [&] {
    x = hipk::CoupledMix(x + 0x9E3779B97F4A7C15ULL);
    return (static_cast<float>(x >> 40) + 0.5f) / 16777216.0f;
  };
  // Heavy-tailed rows from flat to peaked; the last two have equal logits.
  for (int r = 0; r < kRows; ++r)
    for (std::size_t i = 0; i < kV; ++i) {
      float v = -(0.6f + 0.25f * static_cast<float>(r)) *
                std::log(1.0f + next() * 200000.0f);
      if (r >= 6)
        v = std::round(v * 2.0f) / 2.0f;
      host[r * kV + i] = v;
    }
  float *dev = nullptr, *bounds = nullptr;
  if (hipMalloc(&dev, host.size() * sizeof(float)) != hipSuccess ||
      hipMalloc(&bounds, host.size() * sizeof(float)) != hipSuccess ||
      hipMemcpy(dev, host.data(), host.size() * sizeof(float),
                hipMemcpyHostToDevice) != hipSuccess) {
    Expect(false, "device rows");
    return;
  }
  CoupledPicker pk;
  int given = 0, all = 0, bound_given = 0, bound_all = 0;
  bool same = true;
  for (const float t : {0.6f, 1.0f, 1.3f}) {
    gufo::sampling::SamplingConfig nucleus;
    nucleus.temperature = t;
    nucleus.top_k = 0;
    nucleus.top_p = 0.95f;
    const float margin = MakeFilteredRows(nucleus)->margin;
    auto far = host;
    for (int r = 0; r < kRows; ++r) {
      float* row = far.data() + static_cast<std::size_t>(r) * kV;
      const float least = *std::max_element(row, row + kUsed) + margin;
      for (std::size_t i = 0; i < kV; ++i)
        if (row[i] < least)
          row[i] = std::min(row[i] + 4.0f * next(),
                            std::nextafter(least, -INFINITY));
    }
    if (hipMemcpy(bounds, far.data(), far.size() * sizeof(float),
                  hipMemcpyHostToDevice) != hipSuccess) {
      Expect(false, "device bounds");
      return;
    }
    for (const int top_k : {0, 1, 5, 40})
      for (const float top_p : {1.0f, 0.95f, 0.5f, 0.0f})
        for (const float min_p : {0.0f, 0.005f, 0.05f})
          for (const int min_keep : {1, 3}) {
            gufo::sampling::SamplingConfig c;
            c.temperature = t;
            c.top_k = top_k;
            c.top_p = top_p;
            c.min_p = min_p;
            c.min_keep = static_cast<decltype(c.min_keep)>(min_keep);
            c.seed = 1;
            const auto rule = MakeFilteredRows(c);
            if (!rule)
              continue;
            for (int r = 0; r < 2 * kRows; ++r) {
              const bool bounded = r >= kRows;
              // Read by a filter without bounds of its own (a batch's pass
              // has one screen): only min-p stays in its window.
              if (bounded && rule->margin == 0.0f &&
                  (c.top_p < 1.0f || rule->window < margin || min_p == 0.0f))
                break;
              ++(bounded ? bound_all : all);
              const auto at =
                  rule->Rule(static_cast<std::uint32_t>(r % kRows), bounded);
              const auto* near =
                  pk.Near(nullptr, bounded ? bounds : dev, kUsed, {&at, 1});
              const auto got = FilteredDistribution(
                  c, *rule, MakeListedRow(*near, rule->Bounds(bounded)));
              if (bounded && rule->margin == 0.0f) {
                const auto exact = rule->Rule(at.row, false);
                same = same && got.has_value() ==
                                   FilteredDistribution(
                                       c, *rule,
                                       MakeListedRow(*pk.Near(
                                           nullptr, dev, kUsed, {&exact, 1})))
                                       .has_value();
              }
              if (!got)
                continue;
              ++(bounded ? bound_given : given);
              const auto want = gufo::sampling::SamplerState(c).Distribution(
                  std::span<const float>(
                      host.data() + static_cast<std::size_t>(r % kRows) * kV,
                      kUsed));
              const auto a = got->entries(), b = want.entries();
              same =
                  same && a.size() == b.size() &&
                  std::equal(a.begin(), a.end(), b.begin(),
                             [](const auto& p, const auto& q) {
                               return p.token == q.token && p.value == q.value;
                             });
            }
          }
  }
  (void)hipFree(dev);
  (void)hipFree(bounds);
  char what[160];
  std::snprintf(what, sizeof what,
                "filtered lists == the sampler's whole rows (%d of %d given, "
                "with bounds %d of %d)",
                given, all, bound_given, bound_all);
  Expect(same && given > all / 2 && bound_given > bound_all / 4, what);
}

/// VerifyPlanner: rows follow the drafts' certainty and never pass
/// max_rows; a tree needs a likely second-best token and four rows.
void Planner() {
  bool within = true, sure_full = true;
  const auto run = [&](int max_rows, float best, float alt) {
    VerifyPlanner p(max_rows);
    int drafts = 0;
    for (; p.More(); ++drafts)
      p.Add(best, alt);
    const auto plan = p.Choose();
    within = within && drafts < max_rows && plan.drafts <= drafts &&
             plan.drafts + (plan.mode != 0 ? 1 : 0) < max_rows;
    return plan;
  };
  for (int rows = 1; rows <= 8; ++rows) {
    const auto sure = run(rows, 0.9999f, 0.0001f);
    sure_full = sure_full && sure.drafts == rows - 1 && sure.mode == 0;
    for (const float best : {0.0f, 0.2f, 0.5f, 0.8f, 1.0f})
      for (const float alt : {0.0f, 0.1f, 0.5f})
        (void)run(rows, best, std::min(alt, 1.0f - best));
  }
  Expect(within, "planner: within max_rows");
  Expect(sure_full, "planner: sure drafts fill the step");
  Expect(run(8, 0.01f, 0.005f).drafts == 0, "planner: hopeless drafts");
  {
    VerifyPlanner p(8);
    p.Add(0.999f, 0.0005f);
    p.Add(0.5f, 0.49f);
    const auto plan = p.Choose();
    Expect(plan.drafts == 2 && plan.mode == 2, "planner: an even second draft");
    VerifyPlanner q(3);
    q.Add(0.999f, 0.0005f);
    q.Add(0.5f, 0.49f);
    Expect(q.Choose().mode == 0, "planner: no tree in three rows");
  }
}

/// BatchVerifyPlanner: a pass never holds more rows than fit, drawn drafts
/// are always verified, and rows go to the likelier drafts of any session.
void BatchPlanner() {
  bool fits = true, kept = true;
  const auto run = [&](int sessions, std::vector<int> most,
                       const std::vector<float>& p, bool keep) {
    BatchVerifyPlanner planner(sessions, most);
    std::vector<int> made(most.size());
    for (auto next = planner.Next(); !next.empty(); next = planner.Next())
      for (const auto l : next) {
        // A drawn draft needs a row that no other took.
        if (keep && !planner.Worth(l, 1.0f)) {
          planner.Stop(l);
          continue;
        }
        planner.Add(l, p[l], keep);
        ++made[l];
      }
    const auto drafts = planner.Choose();
    int rows = sessions;
    for (std::size_t l = 0; l < drafts.size(); ++l) {
      rows += drafts[l];
      fits = fits && drafts[l] <= made[l] && made[l] <= most[l];
      kept = kept && (!keep || drafts[l] == made[l]);
    }
    fits = fits && rows <= Engine::kMaxBatchRows;
    return drafts;
  };
  const auto sum = [](const std::vector<int>& v) {
    int n = 0;
    for (const int x : v)
      n += x;
    return n;
  };
  bool full = true, hopeless = true;
  for (int n = 1; n <= Engine::kMaxVerifyBatch; ++n) {
    const auto lanes = static_cast<std::size_t>(n);
    const std::vector<int> most(lanes, Engine::kMaxVerifyRows - 1);
    for (const float p : {0.0f, 0.3f, 0.6f, 0.9f, 1.0f})
      for (const bool keep : {false, true})
        (void)run(n, most, std::vector<float>(lanes, p), keep);
    // A draft step of 15 sessions or more is not worth the rows left.
    const int fill = n < 15 ? std::min(n * (Engine::kMaxVerifyRows - 1),
                                       Engine::kMaxBatchRows - n)
                            : 0;
    full = full &&
           sum(run(n, most, std::vector<float>(lanes, 1.0f), false)) == fill;
    hopeless = hopeless &&
               sum(run(n, most, std::vector<float>(lanes, 0.01f), false)) == 0;
  }
  // Sessions that do not draft still hold a row each.
  (void)run(8, {7, 7}, {1.0f, 1.0f}, false);
  Expect(fits, "batch planner: within the pass and each session's limit");
  Expect(kept, "batch planner: drawn drafts are verified");
  Expect(full, "batch planner: sure drafts fill the pass");
  Expect(hopeless, "batch planner: hopeless drafts");
  const auto uneven = run(4, {7, 7, 7, 7}, {0.99f, 0.2f, 0.99f, 0.2f}, false);
  Expect(uneven[0] > 1 && uneven[2] > 1 && uneven[1] == 0 && uneven[3] == 0,
         "batch planner: rows go to the likelier drafts");
  std::vector<float> crowd(12, 0.3f);
  for (const std::size_t l : {2, 5, 8, 11})
    crowd[l] = 0.95f;
  const auto picked = run(12, std::vector<int>(12, 7), crowd, false);
  Expect(
      picked[2] + picked[5] + picked[8] + picked[11] == 4 && sum(picked) == 4,
      "batch planner: more sessions than rows left");
  BatchVerifyPlanner found(2, std::vector<int>{7, 2});
  found.Found(0, 7);
  const auto next = found.Next();
  Expect(next.size() == 1 && next[0] == 1 && found.Choose()[0] > 2,
         "batch planner: drafts found in the context");
}

/// The context matches drafts are copied from.
void Copies() {
  using Tokens = std::vector<std::int32_t>;
  const auto find = [](Tokens context, std::size_t least, std::size_t depth) {
    const std::int32_t current = context.back();
    context.pop_back();
    return FindCopy(context, current, least, depth);
  };
  auto c = find({1, 2, 3, 4, 5, 6, 9, 2, 3, 4}, 3, 2);
  Expect(c.match == 3 && c.tokens == Tokens{5, 6}, "copy: what followed");
  c = find({1, 2, 3, 4, 5, 6, 9, 2, 3, 4}, 4, 2);
  Expect(c.match == 0 && c.tokens.empty(), "copy: a match too short");
  c = find({7, 1, 2, 3, 8, 1, 2, 4, 0, 1, 2}, 2, 1);
  Expect(c.match == 2 && c.tokens == Tokens{4}, "copy: the latest of equals");
  c = find({7, 1, 2, 3, 8, 1, 2, 4, 7, 1, 2}, 2, 1);
  Expect(c.match == 3 && c.tokens == Tokens{3}, "copy: the longest");
  c = find({5, 1, 2, 3, 1, 2, 3}, 3, 7);
  Expect(c.match == 3 && c.tokens == Tokens{1, 2, 3, 1, 2, 3, 1},
         "copy: past the end of the context");
  c = find({6, 6, 6, 6}, 2, 3);
  Expect(c.match == 3 && c.tokens == Tokens{6, 6, 6}, "copy: one token");
  Expect(FindCopy({}, 3, 1, 4).match == 0, "copy: no context");
  Tokens lng;
  for (int r = 0; r < 2; ++r)
    for (int i = 0; i < 40; ++i)
      lng.push_back(i);
  c = find(lng, 4, 15);
  Expect(c.match == 32 && c.tokens.size() == 15 && c.tokens[14] == 14,
         "copy: the longest match counted");
  // A file read long ago: 40 tokens, others until `apart` tokens lie between
  // them and their first 8 written again.
  const auto far = [&](std::size_t apart) {
    Tokens context;
    for (int i = 0; i < 40; ++i)
      context.push_back(i);
    context.resize(apart, 99);
    for (int i = 0; i < 8; ++i)
      context.push_back(i);
    return find(std::move(context), 8, 15);
  };
  c = far(100000);
  Expect(c.match == 8 && c.tokens[0] == 8 && c.tokens[14] == 22,
         "copy: from far back");
  Expect(far(kCopyWindow).match == 0, "copy: before the window");
}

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
  Copies();
  Planner();
  BatchPlanner();
  DevicePicks();
  FilteredRowsMatch();
  {
    // The grammar refuses the two best tokens (and one in the middle): the
    // min-p set is relative to the best allowed one, so it reaches tokens
    // the unmasked set drops (min-p 0.05: 3.0 below).
    std::vector<bool> allowed(peaked.size(), true);
    allowed[0] = allowed[1] = allowed[4] = false;
    GuidedFrequencies("refused leaders, listed", peaked, allowed, 1.0f, 0.05f,
                      -8.0f, true);
    GuidedFrequencies("refused leaders, list too short", peaked, allowed, 1.0f,
                      0.05f, -3.0f, false);
    GuidedFrequencies("nothing refused", peaked,
                      std::vector<bool>(peaked.size(), true), 1.0f, 0.005f,
                      -5.5f, true);
  }
  GuidedListed();
  DeviceLists();
  std::printf("%s\n", g_failures == 0 ? "ALL PASS" : "FAILED");
  return g_failures == 0 ? 0 : 1;
}
