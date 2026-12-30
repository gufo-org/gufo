#include "src/models/nemochonk_nano/nemochonk_coupled.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <gufo/ext/experimental/device_error.hpp>
#include <limits>
#include <stdexcept>
#include <string>

#include "src/models/nemochonk_nano/nemochonk_engine.hpp"
#include "src/models/nemochonk_nano/text/nemochonk_tokenizer.hpp"
#include "src/models/nemochonk_nano/text/nemochonk_tool_dialect.hpp"

namespace gufo::models::nemochonk {
namespace {

void Hip(hipError_t e, const char* what) {
  if (e != hipSuccess)
    throw hip::DeviceError(std::string("nemochonk coupled sampling: ") + what +
                               ": " + hipGetErrorString(e),
                           hip::IsDeviceLoss(e));
}

}  // namespace

CoupledSampling MakeCoupledSampling(std::uint64_t key, float t, float min_p,
                                    std::uint32_t vocab) {
  CoupledSampling c;
  c.key = key;
  c.temperature = t;
  c.vocab = vocab;
  if (min_p > 0.0F) {
    // NemoChonkSampledScreen's threshold and margin (every row within the
    // threshold keeps its exact logit, with slack for the subtraction's
    // rounding), so the decode screen and this one are the same value.
    const float d = t * std::log(min_p);
    c.delta = d;
    if (std::isfinite(d))
      c.screen = d - 1e-3F * (1.0F + std::fabs(d));
  }
  return c;
}

CoupledPicker::CoupledPicker() {
  std::vector<void*> none;
  std::string why;
  hip::AllocatingSink sink(none, host_storage_, &why);
  if (!TakeBuffers(sink))
    throw std::runtime_error("nemochonk coupled sampling: " + why);
  Hip(hipMemset(scratch_, 0, hipk::CoupledScratchBytes()), "scratch");
  Hip(hipDeviceSynchronize(), "scratch");
}

void CoupledPicker::Count(hip::CountingSink& sink) {
  CoupledPicker counter{Unallocated{}};
  (void)counter.TakeBuffers(sink);
}

bool CoupledPicker::TakeBuffers(hip::BufferSink& sink) {
  constexpr std::size_t kRows = hipk::kCoupledMaxRows;
  return sink.Loose(&scratch_, hipk::CoupledScratchBytes(), "scratch",
                    /*heap=*/true) &&
         sink.Pinned(&host_ids_, kRows * sizeof(std::int32_t), "results") &&
         sink.Pinned(&host_values_, kRows * sizeof(float), "results") &&
         sink.Mapped(&dev_ids_, host_ids_, "results") &&
         sink.Mapped(&dev_values_, host_values_, "results") &&
         sink.Pinned(&host_near_, kRows * sizeof(hipk::NearRow),
                     "candidates") &&
         sink.Mapped(&dev_near_, host_near_, "candidates") &&
         sink.Pinned(&host_row_, std::size_t{Config::kVocab} * sizeof(float),
                     "logits staging", hipHostMallocNonCoherent);
}

CoupledPicker::~CoupledPicker() {
  if (scratch_ != nullptr)
    (void)hipFree(scratch_);
}

const hipk::NearRow* CoupledPicker::Near(hipStream_t s, const float* logits,
                                         int rows, std::uint32_t vocab,
                                         float window) {
  if (rows < 1 || rows > hipk::kCoupledMaxRows)
    throw std::logic_error("nemochonk candidates outside their shape");
  std::array<hipk::NearRule, hipk::kCoupledMaxRows> at;
  for (int r = 0; r < rows; ++r)
    at[static_cast<std::size_t>(r)] = {.row = static_cast<std::uint32_t>(r),
                                       .window = window};
  return Near(s, logits, vocab,
              std::span(at).first(static_cast<std::size_t>(rows)));
}

const hipk::NearRow* CoupledPicker::Near(
    hipStream_t s, const float* logits, std::uint32_t vocab,
    std::span<const hipk::NearRule> rules) {
  hipk::NearRules at;
  if (rules.empty() || rules.size() > std::size(at.r))
    throw std::logic_error("nemochonk candidates outside their shape");
  std::copy(rules.begin(), rules.end(), at.r);
  if (!hipk::CollectNear(s, logits, Config::kVocab, static_cast<int>(vocab),
                         static_cast<int>(rules.size()), at, scratch_,
                         dev_near_))
    throw std::logic_error("nemochonk candidates outside their shape");
  Hip(hipStreamSynchronize(s), "candidates");
  return host_near_;
}

std::span<const float> CoupledPicker::HostRow(hipStream_t s,
                                              const float* logits,
                                              std::size_t n) {
  if (n > Config::kVocab)
    throw std::logic_error("nemochonk logits row out of range");
  Hip(hipMemcpyAsync(host_row_, logits, n * sizeof(float),
                     hipMemcpyDeviceToHost, s),
      "logits copy");
  Hip(hipStreamSynchronize(s), "logits copy");
  return {host_row_, n};
}

void CoupledPicker::Pick(hipStream_t s, const float* logits, int rows,
                         const std::uint32_t* positions,
                         const CoupledSampling& c, std::int32_t* ids,
                         float* values) {
  if (rows < 1 || rows > hipk::kCoupledMaxRows)
    throw std::logic_error("nemochonk coupled pick rows out of range");
  std::array<Row, hipk::kCoupledMaxRows> at;
  for (int r = 0; r < rows; ++r)
    at[static_cast<std::size_t>(r)] = {r, positions[r], &c};
  Pick(s, logits, std::span(at).first(static_cast<std::size_t>(rows)), ids,
       values);
}

void CoupledPicker::Pick(hipStream_t s, const float* logits,
                         std::span<const Row> rows, std::int32_t* ids,
                         float* values) {
  if (rows.empty() || rows.size() > hipk::kCoupledMaxRows)
    throw std::logic_error("nemochonk coupled pick rows out of range");
  hipk::CoupledRows at;
  const std::uint32_t vocab = rows.front().rule->vocab;
  for (std::size_t r = 0; r < rows.size(); ++r) {
    const auto& c = *rows[r].rule;
    if (c.vocab != vocab)
      throw std::logic_error("nemochonk coupled pick mixes vocabularies");
    at.r[r] = {.key = c.expanded(),
               .row = static_cast<std::uint32_t>(rows[r].row),
               .pos = rows[r].pos,
               .inv_t = 1.0f / c.temperature,
               .delta = c.delta};
  }
  if (!hipk::CoupledArgmax(s, logits, Config::kVocab, static_cast<int>(vocab),
                           static_cast<int>(rows.size()), at, scratch_,
                           dev_ids_, dev_values_))
    throw std::logic_error("nemochonk coupled pick outside its shape");
  Hip(hipStreamSynchronize(s), "pick");
  std::memcpy(ids, host_ids_, rows.size() * sizeof(*ids));
  if (values != nullptr)
    std::memcpy(values, host_values_, rows.size() * sizeof(*values));
}

namespace {

/// Slack for the float rounding of a margin's comparisons.
float Slack(float margin) {
  return 1e-3F * (1.0F + std::fabs(margin));
}

}  // namespace

// ---- filtered sampling ----

std::optional<FilteredRows> MakeFilteredRows(
    const sampling::SamplingConfig& c) {
  if (!(c.temperature > 0.0F) || !std::isfinite(c.temperature) ||
      (c.top_k <= 0 && c.top_p >= 1.0F) || c.penalties_enabled() ||
      c.constraint != nullptr || c.reasoning_budget != nullptr)
    return std::nullopt;
  // Down to the min-p threshold, or to weights of 1e-5 of the best one's: also
  // with min-p where the window bounds what top-k keeps outside the list, which
  // top-p needs.
  const float deep = c.temperature * -11.5F;
  // Exact values down to 3e-7 of the best weight leave the bounds little mass
  // (11.5 to 18 temperatures measured: 15 is fastest).
  const float exact = c.temperature * -15.0F;
  const bool bounds = c.top_p < 1.0F && c.top_k <= 0;
  const bool sums = c.top_k > 0 && c.top_p < 1.0F;
  const float depth =
      c.min_p > 0.0F && !sums ? c.temperature * std::log(c.min_p) : deep;
  const FilteredRows out{.window = depth - Slack(depth),
                         .inv_t = c.top_p < 1.0F ? 1.0F / c.temperature : 0.0F,
                         .bounded = bounds ? deep - Slack(deep) : 0.0F,
                         .margin = bounds ? exact : 0.0F};
  if (!std::isfinite(out.window) || !std::isfinite(out.inv_t))
    return std::nullopt;
  return out;
}

ListedRow MakeListedRow(const hipk::NearRow& row, bool bounded) {
  ListedRow out;
  out.bounded = bounded;
  if (!std::isfinite(row.max) || row.count < 1 || row.count > hipk::kNearCap)
    return out;
  out.whole = true;
  out.mass = row.mass;
  out.least = row.least;
  out.top.resize(static_cast<std::size_t>(row.count));
  for (std::size_t i = 0; i < out.top.size(); ++i)
    out.top[i] = {static_cast<sampling::TokenId>(row.ids[i]), row.values[i]};
  std::sort(out.top.begin(), out.top.end(), [](const auto& a, const auto& b) {
    return a.value != b.value ? a.value > b.value : a.token < b.token;
  });
  return out;
}

std::optional<sampling::SamplingDistribution> FilteredDistribution(
    const sampling::SamplingConfig& c, const FilteredRows& rule,
    const ListedRow& row) {
  const std::size_t n = row.top.size();
  const auto least = static_cast<std::size_t>(
      std::max<std::size_t>(static_cast<std::size_t>(c.min_keep), 1));
  if (!row.whole || n < least)
    return std::nullopt;
  const double t = c.temperature, best = row.top.front().value;
  const double window = row.bounded ? rule.bounded : rule.window;
  const auto weight = [&](double value) {
    return std::exp((value - best) / t);
  };
  // The sampler's order: top-k, top-p of what it leaves, min-p. `proven`:
  // nothing outside the list can be kept.
  const std::size_t k = c.top_k > 0
                            ? std::max(static_cast<std::size_t>(c.top_k), least)
                            : std::numeric_limits<std::size_t>::max();
  std::size_t keep = std::min(n, k);
  bool proven = k <= n;
  if (c.top_p < 1.0F && k > 1) {
    double low = 0.0, high = 0.0;
    if (c.top_k > 0) {
      for (std::size_t i = 0; i < keep; ++i)
        low += weight(row.top[i].value);
      high = low + static_cast<double>(k - keep) * std::exp(window / t) *
                       (1.0 + hipk::kNearMassError);
    } else {
      low = row.least * (1.0 - hipk::kNearMassError);
      high = row.mass * (1.0 + hipk::kNearMassError);
    }
    const double p = c.top_p;
    std::size_t at_low = 0, at_high = 0;
    double sum = 0.0;
    for (std::size_t i = 0; i < keep && at_high == 0; ++i) {
      sum += weight(row.top[i].value);
      if (i + 1 < least)
        continue;
      if (at_low == 0 && sum >= p * low)
        at_low = i + 1;
      if (sum >= p * high)
        at_high = i + 1;
    }
    if (at_low != at_high)
      return std::nullopt;
    if (at_high != 0) {
      keep = at_high;
      proven = true;
    }
  }
  if (c.min_p > 0.0F) {
    const double threshold = best + t * std::log(static_cast<double>(c.min_p));
    std::size_t above = 0;
    while (above < keep && row.top[above].value >= threshold)
      ++above;
    proven =
        proven || above < keep ||
        threshold - best >= window + 0.5 * Slack(static_cast<float>(window));
    keep = std::min(keep, std::max(above, least));
  }
  if (!proven)
    return std::nullopt;
  // Exactly these tokens, normalized as the sampler does.
  sampling::SamplingConfig kept;
  kept.temperature = c.temperature;
  kept.top_k = static_cast<decltype(kept.top_k)>(keep);
  kept.top_p = 1.0F;
  kept.min_p = 0.0F;
  kept.seed = 0;
  return sampling::SamplerState(kept).DistributionFromCandidates(
      std::span(row.top).first(keep));
}

// ---- guided selection ----

namespace {

/// The window a row screened with `margin` (0 or below) is listed with: a
/// little inside the margin, so the screen holds everything in it.
float ScreenWindow(float margin) {
  return std::min(margin + Slack(margin), 0.0F);
}

/// The window of a whole row whose nearer values did not prove the choice.
constexpr float kWholeWindow = -20.0F;

/// The larger score, then the lower id.
struct Scored {
  float score;
  std::int32_t id;
  bool operator<(const Scored& o) const {
    return score != o.score ? score > o.score : id < o.id;
  }
};

float Score(hipk::CoupledKey key, float inv_t, std::uint32_t pos, float d,
            std::int32_t id) {
  return d * inv_t +
         hipk::CoupledGumbel(key, pos, static_cast<std::uint32_t>(id));
}

void CheckFinite(const hipk::NearRow& row) {
  if (!std::isfinite(row.max))
    throw sampling::NonfiniteLogits("NemoChonk logits are not finite");
}

std::optional<std::int32_t> PickNear(const Guided& g, const hipk::NearRow& row,
                                     float window, std::uint32_t pos,
                                     const sampling::SamplerState& state,
                                     CoupledPicker::GuidedStats& stats) {
  CheckFinite(row);
  if (row.count > hipk::kNearCap)
    return std::nullopt;
  const auto n = static_cast<std::size_t>(row.count);
  return GuidedPick(
      g, {row.ids, n}, {row.values, n}, row.max, window, pos,
      [&](std::int32_t id) {
        return state.AllowsToken(static_cast<sampling::TokenId>(id));
      },
      &stats.queries);
}

}  // namespace

Guided MakeGuided(std::optional<CoupledSampling> coupled, std::uint32_t vocab) {
  Guided g;
  g.vocab = vocab;
  g.coupled = std::move(coupled);
  const float own = g.coupled ? g.coupled->delta : 0.0F;
  if (!std::isfinite(own))
    throw std::logic_error("nemochonk guided sampling needs a min-p threshold");
  g.screen = own - kGuidedReach;
  return g;
}

std::optional<std::int32_t> GuidedPick(
    const Guided& g, std::span<const std::int32_t> ids,
    std::span<const float> values, float max, float window, std::uint32_t pos,
    const std::function<bool(std::int32_t)>& allows, std::size_t* queries) {
  std::vector<Scored> order(ids.size());
  for (std::size_t i = 0; i < ids.size(); ++i)
    order[i] = {values[i], ids[i]};
  std::sort(order.begin(), order.end());
  const auto ask = [&](std::int32_t id) {
    ++*queries;
    return allows(id);
  };
  // The best allowed token: everything above it is listed and refused.
  std::size_t first = 0;
  while (first < order.size() && !ask(order[first].id))
    ++first;
  if (first == order.size())
    return std::nullopt;
  const auto best = order[first];
  if (!g.coupled)
    return best.id;
  // The list holds every value within `window` of the maximum: S whole.
  const auto& c = *g.coupled;
  if (static_cast<double>(best.score) - max + c.delta <
      static_cast<double>(window) + 1e-4 * (1.0 + std::fabs(window)))
    return std::nullopt;
  const auto key = c.expanded();
  const float inv_t = 1.0F / c.temperature;
  std::vector<Scored> kept;
  for (std::size_t i = first; i < order.size(); ++i) {
    const float d = order[i].score - best.score;
    if (!(d >= c.delta))
      break;
    kept.push_back({Score(key, inv_t, pos, d, order[i].id), order[i].id});
  }
  std::sort(kept.begin(), kept.end());
  for (const auto& k : kept)
    if (k.id == best.id || ask(k.id))
      return k.id;
  return std::nullopt;  // unreachable: `best` is kept
}

std::int32_t GuidedPickRow(const Guided& g, std::span<const float> row,
                           std::uint32_t pos,
                           const std::function<bool(std::int32_t)>& allows) {
  std::int32_t best = -1;
  float amax = -INFINITY;
  std::vector<std::int32_t> allowed;
  for (std::size_t i = 0; i < std::min<std::size_t>(row.size(), g.vocab); ++i) {
    const auto id = static_cast<std::int32_t>(i);
    if (!(row[i] > -INFINITY) || !allows(id))
      continue;
    allowed.push_back(id);
    if (row[i] > amax) {
      amax = row[i];
      best = id;
    }
  }
  if (best < 0 || !std::isfinite(amax))
    throw sampling::NonfiniteLogits("NemoChonk logits are not finite");
  if (!g.coupled)
    return best;
  const auto& c = *g.coupled;
  const auto key = c.expanded();
  const float inv_t = 1.0F / c.temperature;
  Scored top{-INFINITY, -1};
  for (const auto id : allowed) {
    const float d = row[static_cast<std::size_t>(id)] - amax;
    if (!(d >= c.delta))
      continue;
    const Scored k{Score(key, inv_t, pos, d, id), id};
    if (top.id < 0 || k < top)
      top = k;
  }
  return top.id;
}

std::int32_t GuidedSelect(Engine& e, Session& s, CoupledPicker& picker,
                          const Guided& g,
                          const sampling::SamplerState& state) {
  if (const auto forced = state.ForcedToken())
    return static_cast<std::int32_t>(*forced);
  auto& stats = picker.guided_stats();
  ++stats.rows;
  const auto pos = static_cast<std::uint32_t>(s.position());
  if (!s.logits_screened() || s.logits_margin() <= g.screen) {
    const float window = ScreenWindow(g.screen);
    const auto* row = picker.Near(e.stream(), s.logits(), 1, g.vocab, window);
    if (const auto id = PickNear(g, *row, window, pos, state, stats))
      return *id;
    ++stats.unproven;
  }
  e.FullLogits(s);
  const auto* row =
      picker.Near(e.stream(), s.logits(), 1, g.vocab, kWholeWindow);
  if (const auto id = PickNear(g, *row, kWholeWindow, pos, state, stats))
    return *id;
  ++stats.host_rows;
  const auto host = picker.HostRow(e.stream(), s.logits(), g.vocab);
  // The state's whole mask, which AllowsToken then reads.
  (void)state.NeedsConstraintMask();
  return GuidedPickRow(g, host, pos, [&](std::int32_t id) {
    return state.AllowsToken(static_cast<sampling::TokenId>(id));
  });
}

std::vector<std::int32_t> GuidedPredict(
    hipStream_t s, CoupledPicker& picker, const Guided& g, const float* logits,
    std::span<const std::int32_t> rows, int mode,
    const std::uint32_t* positions, sampling::SamplerState& state,
    const std::function<bool(std::int32_t)>& is_stop, std::size_t* accepted) {
  const int n = static_cast<int>(rows.size());
  std::vector<std::int32_t> out(rows.size(), kGuidedUnresolved);
  const float window = ScreenWindow(g.screen);
  const auto* near = picker.Near(s, logits, n, g.vocab, window);
  auto& stats = picker.guided_stats();
  const auto parent = [&](int r) {
    return r == 3 && mode != 0 ? mode - 1 : r - 1;
  };
  *accepted = 0;
  for (int row = 0; row < n;) {
    const auto at = static_cast<std::size_t>(row);
    ++stats.rows;
    if (const auto forced = state.ForcedToken()) {
      out[at] = static_cast<std::int32_t>(*forced);
    } else if (const auto id = PickNear(g, near[row], window, positions[row],
                                        state, stats)) {
      out[at] = *id;
    } else {
      ++stats.unproven;
      break;
    }
    if (is_stop(out[at]))
      break;
    // The draft of this row's token, if any: its row is the next.
    int next = row + 1;
    while (next < n && (parent(next) != row ||
                        rows[static_cast<std::size_t>(next)] != out[at]))
      ++next;
    if (next >= n)
      break;
    state.Accept(static_cast<sampling::TokenId>(out[at]));
    ++*accepted;
    row = next;
  }
  return out;
}

CoupledDraft CoupledDraftPick(const std::int32_t* ids, const float* logits,
                              int k, std::uint32_t pos,
                              const CoupledSampling& c) {
  CoupledDraft out;
  if (k < 1 || k > Engine::kMaxDraftTop || !std::isfinite(logits[0]))
    return out;
  const float m = logits[0];
  const float inv_t = 1.0f / c.temperature;
  const auto key = c.expanded();
  // Candidates are ranked by the sharpened score and weighed by the rule's.
  float sb = -INFINITY, sa = -INFINITY;
  float score[Engine::kMaxDraftTop];
  float best_score = 0.0f, alt_score = 0.0f;
  int n = 0;
  for (int i = 0; i < k; ++i) {
    const float d = logits[i] - m;
    if (ids[i] < 0 || static_cast<std::uint32_t>(ids[i]) >= c.vocab ||
        !(d >= c.delta) || !(d > -INFINITY))
      continue;
    const float noise =
        hipk::CoupledGumbel(key, pos, static_cast<std::uint32_t>(ids[i]));
    const float rule = d * inv_t + noise;
    const float sc = kCoupledDraftSharpness * d * inv_t + noise;
    score[n++] = rule;
    // Candidates come best logit first, so a later equal score has the
    // larger position; ties keep the earlier one.
    if (sc > sb) {
      sa = sb;
      out.alt = out.best;
      alt_score = best_score;
      sb = sc;
      out.best = ids[i];
      best_score = rule;
    } else if (sc > sa) {
      sa = sc;
      out.alt = ids[i];
      alt_score = rule;
    }
  }
  if (out.best < 0)
    return out;
  double z = 0.0;
  for (int i = 0; i < n; ++i)
    z += std::exp(static_cast<double>(score[i] - best_score));
  out.p_best = static_cast<float>(1.0 / z);
  out.p_alt =
      out.alt >= 0
          ? static_cast<float>(
                std::exp(static_cast<double>(alt_score - best_score)) / z)
          : 0.0f;
  return out;
}

CoupledDraft CoupledDraftStep(Engine& e, Session& s, std::int32_t token,
                              int step, std::uint32_t pos,
                              const CoupledSampling& c) {
  std::int32_t ids[kCoupledDraftTop];
  float lg[kCoupledDraftTop];
  e.MtpDraftTop(s, token, step, kCoupledDraftTop, ids, lg);
  return CoupledDraftPick(ids, lg, kCoupledDraftTop, pos, c);
}

CoupledDraft GuidedDraftPick(const Guided& g, const std::int32_t* ids,
                             const float* logits, int k, std::uint32_t pos,
                             const sampling::SamplerState& state) {
  CoupledDraft out;
  if (const auto forced = state.ForcedToken()) {
    out.best = static_cast<std::int32_t>(*forced);
    out.p_best = 1.0F;
    return out;
  }
  // The candidates the state has not refused; only the picked ones are asked.
  std::vector<std::int32_t> kept;
  std::vector<float> values;
  for (int i = 0; i < k; ++i)
    if (ids[i] >= 0 && static_cast<std::uint32_t>(ids[i]) < g.vocab &&
        std::isfinite(logits[i])) {
      kept.push_back(ids[i]);
      values.push_back(logits[i]);
    }
  const auto allowed = [&](std::int32_t id) {
    return state.AllowsToken(static_cast<sampling::TokenId>(id));
  };
  std::int32_t known = -1;  // allowed for sure
  while (!kept.empty()) {
    const int n = static_cast<int>(kept.size());
    if (g.coupled) {
      out = CoupledDraftPick(kept.data(), values.data(), n, pos, *g.coupled);
    } else {
      double z = 0.0;
      for (const float v : values)
        z += std::exp(static_cast<double>(v - values[0]));
      out = {};
      out.best = kept[0];
      out.p_best = static_cast<float>(1.0 / z);
      if (n > 1) {
        out.alt = kept[1];
        out.p_alt = static_cast<float>(
            std::exp(static_cast<double>(values[1] - values[0])) / z);
      }
    }
    std::int32_t refused = -1;
    if (out.best >= 0 && out.best != known && !allowed(out.best))
      refused = out.best;
    else if (out.alt >= 0 && out.alt != known && !allowed(out.alt))
      refused = out.alt;
    if (refused < 0)
      return out;
    if (refused != out.best)
      known = out.best;
    const auto at = std::find(kept.begin(), kept.end(), refused);
    values.erase(values.begin() + (at - kept.begin()));
    kept.erase(at);
  }
  return {};
}

std::vector<std::int32_t> GuidedForced(const sampling::SamplerState& state,
                                       const ::nemochonk::text::Tokenizer& tok,
                                       std::size_t limit) {
  std::vector<std::int32_t> out;
  if (!state.HasConstraint() || limit == 0)
    return out;
  // A spelling takes several tokens of its own.
  const auto drafted = state.DraftGrammarTokens(limit + 16);
  const auto& vocabulary = *state.config().constraint->vocabulary;
  std::string text;
  std::vector<std::size_t> at;
  for (const auto t : drafted) {
    at.push_back(text.size());
    text += vocabulary.PieceText(t);
  }
  std::size_t i = 0, next = 0;
  while (i < drafted.size() && out.size() < limit) {
    if (at[i] < next) {  // inside a spelling
      ++i;
      continue;
    }
    if (at[i] != next)
      break;
    const auto rest = std::string_view(text).substr(next);
    bool cut = false;
    std::optional<sampling::TokenId> control;
    for (const std::string_view spelling : {"[TOOL_CALLS]", "[ARGS]"}) {
      const auto streamed =
          ::nemochonk::text::dialect::StreamSpelling(spelling);
      if (rest.starts_with(streamed)) {
        control = tok.FindSpecial(spelling);
        next += streamed.size();
        break;
      }
      cut =
          cut || (rest.size() < streamed.size() && streamed.starts_with(rest));
    }
    if (cut)
      break;
    if (control) {
      out.push_back(static_cast<std::int32_t>(*control));
      continue;
    }
    if (tok.IsStop(drafted[i]))
      break;
    out.push_back(static_cast<std::int32_t>(drafted[i]));
    next += vocabulary.PieceText(drafted[i]).size();
    ++i;
  }
  return out;
}

namespace {

/// A one-row pass is 20.9 ms; with 1..8 rows, relative to it:
constexpr float kPassCost[] = {1.0F,   1.118F, 1.235F, 1.335F,
                               1.481F, 1.568F, 1.675F, 1.758F};
constexpr float kTreeCost = 1.353F;
constexpr float kDraftCost = 0.04F;
/// The passes a token takes (flat: 0.52 to 0.67 give the same speed).
constexpr float kTokenCost = 0.6F;
/// The acceptance expected of a draft not made yet.
constexpr float kNextDraft = 0.6F;
/// The same of the likeliest drafts among more sessions than rows left.
constexpr float kPickedDraft = 0.9F;

float Logit(float p) {
  const float c = std::clamp(p, 1e-3F, 0.999F);
  return std::log(c / (1.0F - c));
}

float Logistic(float x) {
  return 1.0F / (1.0F + std::exp(-x));
}

}  // namespace

VerifyPlanner::VerifyPlanner(int max_rows)
    : max_rows_(std::clamp(max_rows, 1, kMaxRows)) {}

bool VerifyPlanner::More() const {
  if (drafts_ + 1 >= max_rows_)
    return false;
  const float row = kPassCost[drafts_ + 1] - kPassCost[drafts_];
  return reach_ * kNextDraft * kTokenCost > row + kDraftCost;
}

void VerifyPlanner::Add(float p_best, float p_alt) {
  if (drafts_ + 1 >= max_rows_)
    throw std::logic_error("nemochonk: more drafts than rows");
  if (p_alt > 0.0F)
    alt_[drafts_] = reach_ * Logistic(-0.281F + 0.56F * Logit(p_best) +
                                      0.084F * (drafts_ > 0 ? 1.0F : 0.0F) +
                                      1.17F * Logit(p_alt));
  reach_ *= DraftAcceptance(p_best, p_alt, drafts_ > 0);
  expected_[drafts_ + 1] = expected_[drafts_] + reach_;
  ++drafts_;
}

VerifyPlanner::Plan VerifyPlanner::Choose() const {
  Plan out;
  float value = -kPassCost[0];
  const auto take = [&](float tokens, float cost, Plan plan) {
    const float v = tokens * kTokenCost - cost;
    if (v > value) {
      value = v;
      out = plan;
    }
  };
  for (int k = 1; k <= drafts_; ++k)
    take(expected_[k], kPassCost[k], {k, 0});
  if (drafts_ >= 2 && max_rows_ >= 4)
    for (int mode = 1; mode <= 2; ++mode)
      if (alt_[mode - 1] > 0.0F)
        take(expected_[2] + alt_[mode - 1], kTreeCost, {2, mode});
  return out;
}

namespace {

/// Milliseconds of a pass by its sessions and rows (1 to 16 each).
constexpr float kBatchPassMs[Engine::kMaxVerifyBatch][Engine::kMaxBatchRows] = {
    {18.8F, 22.2F, 24.4F, 26.2F, 27.7F, 30.6F, 32.6F, 34.2F, 0, 0, 0, 0, 0, 0,
     0, 0},
    {0, 22.9F, 25.2F, 27.3F, 30.1F, 31.9F, 34.5F, 36.8F, 40.1F, 40.1F, 43.0F,
     44.5F, 46.7F, 48.5F, 49.6F, 50.8F},
    {0, 0, 26.2F, 28.6F, 31.1F, 33.7F, 35.6F, 38.1F, 42.3F, 43.9F, 45.9F, 48.5F,
     49.4F, 51.2F, 53.6F, 54.0F},
    {0, 0, 0, 29.6F, 32.6F, 34.4F, 37.1F, 38.9F, 43.5F, 45.2F, 49.4F, 50.6F,
     53.1F, 53.4F, 56.1F, 57.7F},
    {0, 0, 0, 0, 33.3F, 35.7F, 37.7F, 40.4F, 44.4F, 47.1F, 49.9F, 52.3F, 54.4F,
     56.6F, 58.1F, 60.1F},
    {0, 0, 0, 0, 0, 36.4F, 38.5F, 40.5F, 45.6F, 47.5F, 51.3F, 52.8F, 55.8F,
     56.8F, 59.4F, 60.3F},
    {0, 0, 0, 0, 0, 0, 39.5F, 41.6F, 46.1F, 48.3F, 51.8F, 53.7F, 56.1F, 58.6F,
     59.8F, 61.8F},
    {0, 0, 0, 0, 0, 0, 0, 42.5F, 46.9F, 48.6F, 52.6F, 54.3F, 56.8F, 58.3F,
     61.1F, 62.1F},
    {0, 0, 0, 0, 0, 0, 0, 0, 47.6F, 48.4F, 53.4F, 55.3F, 57.8F, 58.8F, 60.7F,
     61.7F},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 50.7F, 53.1F, 56.2F, 58.5F, 60.2F, 61.4F,
     63.4F},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 55.5F, 56.0F, 59.0F, 61.2F, 62.8F, 64.0F},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 58.6F, 59.0F, 61.6F, 63.3F, 65.5F},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 61.4F, 61.9F, 64.2F, 66.2F},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 64.1F, 64.6F, 67.2F},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 66.5F, 67.0F},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 69.3F},
};
/// Of an MTP step by its sessions.
constexpr float kBatchDraftMs[Engine::kMaxVerifyBatch] = {
    0.85F, 0.95F, 1.14F, 1.24F, 1.44F, 1.56F, 1.73F, 1.81F,
    2.2F,  2.4F,  2.5F,  2.6F,  2.9F,  3.0F,  3.2F,  3.3F};
/// Of a further row by sessions, about.
constexpr float BatchRowMs(int sessions) {
  return sessions <= 8 ? 2.4F : 1.8F;
}
/// What a token is worth by sessions: about the time it takes them
/// (simulated on draft traces of 16 prompts; 1 ms more or less loses 1%).
constexpr float kBatchTokenMs[Engine::kMaxVerifyBatch] = {
    8.0F, 7.5F, 6.5F, 6.0F, 5.5F, 5.5F, 5.5F, 5.0F,
    4.6F, 4.5F, 4.4F, 4.3F, 4.3F, 4.2F, 4.2F, 4.1F};
/// The acceptance of a token found in the context, at any match length.
constexpr float kFoundDraft = 0.88F;

}  // namespace

float DraftAcceptance(float p_best, float p_alt, bool later) {
  const float alt = p_alt > 0.0F ? Logit(p_alt) : -7.0F;
  return Logistic(-0.128F + 1.067F * Logit(p_best) -
                  0.385F * (later ? 1.0F : 0.0F) + 0.526F * alt);
}

float SampledDraftAcceptance(float p_best, float p_alt, bool later) {
  const float alt = p_alt > 0.0F ? Logit(p_alt) : -7.0F;
  return Logistic(-0.102F + 1.17F * Logit(p_best) -
                  0.346F * (later ? 1.0F : 0.0F) + 0.704F * alt);
}

CoupledDraft GreedyDraftPick(const std::int32_t* ids, const float* logits,
                             int k) {
  double sum = 0.0;
  for (int i = 0; i < k; ++i)
    sum += std::exp(static_cast<double>(logits[i] - logits[0]));
  return {.best = ids[0],
          .alt = ids[1],
          .p_best = static_cast<float>(1.0 / sum),
          .p_alt = static_cast<float>(
              std::exp(static_cast<double>(logits[1] - logits[0])) / sum)};
}

BatchVerifyPlanner::BatchVerifyPlanner(int sessions,
                                       std::span<const int> max_drafts)
    : sessions_(sessions), lanes_(max_drafts.size()) {
  if (sessions < 1 || sessions > Engine::kMaxVerifyBatch ||
      max_drafts.size() > static_cast<std::size_t>(sessions))
    throw std::logic_error("nemochonk: batch planner sessions");
  for (std::size_t l = 0; l < lanes_.size(); ++l)
    lanes_[l].max = std::clamp(max_drafts[l], 0, Engine::kMaxVerifyRows - 1);
}

void BatchVerifyPlanner::Found(std::size_t l, int drafts) {
  auto& lane = lanes_[l];
  lane.open = false;
  float reach = 1.0F;
  for (int i = 0; i < std::min(drafts, lane.max); ++i)
    lane.reach.push_back(reach *= kFoundDraft);
}

bool BatchVerifyPlanner::Worth(std::size_t l, float p) const {
  return sessions_ + kept_ < Engine::kMaxBatchRows &&
         lanes_[l].last() * p * kBatchTokenMs[sessions_ - 1] >
             BatchRowMs(sessions_);
}

std::vector<std::size_t> BatchVerifyPlanner::Next() const {
  std::vector<std::size_t> next;
  for (std::size_t l = 0; l < lanes_.size(); ++l) {
    const auto& lane = lanes_[l];
    if (lane.open && static_cast<int>(lane.reach.size()) < lane.max &&
        Worth(l, kNextDraft))
      next.push_back(l);
  }
  // The likeliest first.
  std::stable_sort(next.begin(), next.end(), [&](std::size_t a, std::size_t b) {
    return lanes_[a].last() > lanes_[b].last();
  });
  // Every draft made fits the pass, but for the first of more sessions than
  // it has rows left: the likeliest of theirs get those.
  const auto room = static_cast<std::size_t>(
      std::max(Engine::kMaxBatchRows - sessions_ - drafted_, 0));
  const bool pick = drafted_ == 0 && next.size() > room;
  if (!pick)
    next.resize(std::min(next.size(), room));
  float gain = 0.0F;
  for (std::size_t i = 0; i < std::min(next.size(), room); ++i)
    gain += lanes_[next[i]].last() * (pick ? kPickedDraft : kNextDraft) *
                kBatchTokenMs[sessions_ - 1] -
            BatchRowMs(sessions_);
  if (next.empty() || gain <= kBatchDraftMs[next.size() - 1])
    return {};
  std::sort(next.begin(), next.end());
  return next;
}

void BatchVerifyPlanner::Add(std::size_t l, float p, bool keep) {
  auto& lane = lanes_[l];
  if (static_cast<int>(lane.reach.size()) >= lane.max ||
      (keep && sessions_ + kept_ >= Engine::kMaxBatchRows))
    throw std::logic_error("nemochonk: more drafts than rows");
  lane.reach.push_back(lane.last() * p);
  if (keep) {
    lane.keep = static_cast<int>(lane.reach.size());
    ++kept_;
  }
  ++drafted_;
}

std::vector<int> BatchVerifyPlanner::Choose() const {
  std::vector<int> drafts(lanes_.size());
  int rows = sessions_;
  struct Draft {
    float reach;
    int index;
    std::size_t lane;
  };
  std::vector<Draft> rest;
  for (std::size_t l = 0; l < lanes_.size(); ++l) {
    drafts[l] = lanes_[l].keep;
    rows += drafts[l];
    for (int i = drafts[l]; i < static_cast<int>(lanes_[l].reach.size()); ++i)
      rest.push_back({lanes_[l].reach[static_cast<std::size_t>(i)], i, l});
  }
  // A lane's drafts reach less and less far: in order of reach, every prefix
  // of the list is a prefix of each lane's drafts.
  std::stable_sort(
      rest.begin(), rest.end(), [](const Draft& a, const Draft& b) {
        return a.reach != b.reach ? a.reach > b.reach : a.index < b.index;
      });
  const auto* ms = kBatchPassMs[sessions_ - 1];
  float tokens = 0.0F, best = -ms[rows - 1];
  std::size_t take = 0;
  for (std::size_t i = 0;
       i < rest.size() && rows + static_cast<int>(i) < Engine::kMaxBatchRows;
       ++i) {
    tokens += rest[i].reach;
    const float value = tokens * kBatchTokenMs[sessions_ - 1] -
                        ms[static_cast<std::size_t>(rows) + i];
    if (value > best) {
      best = value;
      take = i + 1;
    }
  }
  for (std::size_t i = 0; i < take; ++i)
    ++drafts[rest[i].lane];
  return drafts;
}

ContextCopy FindCopy(std::span<const std::int32_t> history,
                     std::int32_t current, std::size_t least,
                     std::size_t depth) {
  constexpr std::size_t kLongest = kCopyLongest;
  const std::size_t n = history.size() + 1;
  const auto at = [&](std::size_t i) {
    return i + 1 == n ? current : history[i];
  };
  const std::size_t lo = n > kCopyWindow ? n - kCopyWindow : 0;
  // An occurrence ends before i, and token i follows it.
  ContextCopy out;
  std::size_t from = 0;
  for (std::size_t i = n - 1; i > lo; --i) {
    if (history[i - 1] != current)
      continue;
    const std::size_t limit = std::min(kLongest, i - lo);
    std::size_t len = 1;
    while (len < limit && history[i - 1 - len] == at(n - 1 - len))
      ++len;
    if (len >= least && len > out.match) {
      out.match = len;
      from = i;
      if (len == kLongest)
        break;
    }
  }
  if (out.match == 0)
    return out;
  for (std::size_t j = 0; j < depth; ++j)
    out.tokens.push_back(from + j < n ? at(from + j)
                                      : out.tokens[from + j - n]);
  return out;
}

NemoChonkTreeStep RunNemoChonkTreeStep(
    Engine& e, Session& s, std::int32_t current, float* verify_logits,
    const CoupledSampling* coupled, const GuidedDrafting* guide, int max_rows,
    std::optional<HeadScreen> screen,
    const std::function<void(std::size_t)>& begin_pass,
    const NemoChonkPredict& predict,
    const std::function<bool(std::int32_t)>& is_stop, const ContextCopy& copy) {
  const auto pos0 = static_cast<std::uint32_t>(s.position());
  std::optional<sampling::SamplerState> guided_state;
  if (guide != nullptr)
    guided_state.emplace(guide->state);
  // The draft of `step` after `token` and its second-best: the head's best
  // tokens (greedy), or the coupled or guided picks of the position.
  const auto draft = [&](std::int32_t token, int step) {
    const auto pos = pos0 + 1 + static_cast<std::uint32_t>(step);
    std::int32_t ids[kCoupledDraftTop];
    float lg[kCoupledDraftTop];
    e.MtpDraftTop(s, token, step, kCoupledDraftTop, ids, lg);
    if (guided_state)
      return GuidedDraftPick(guide->rule, ids, lg, kCoupledDraftTop, pos,
                             *guided_state);
    if (coupled != nullptr)
      return CoupledDraftPick(ids, lg, kCoupledDraftTop, pos, *coupled);
    return GreedyDraftPick(ids, lg, kCoupledDraftTop);
  };
  NemoChonkTreeStep out;
  out.rows = {current};
  // The rest of the chain when the grammar forces at least `least` tokens
  // after the drafts so far: it ends the drafting.
  const auto force = [&](std::size_t least) {
    if (!guided_state || guide->tok == nullptr)
      return false;
    const auto room = static_cast<std::size_t>(max_rows) - out.rows.size();
    const auto forced = GuidedForced(*guided_state, *guide->tok, room);
    if (forced.size() < least)
      return false;
    out.rows.insert(out.rows.end(), forced.begin(), forced.end());
    return true;
  };
  // A chain of the copy's first tokens, up to the end of the reply and to
  // what the grammar refuses: of at least `least`, or none.
  const auto take_copy = [&](int depth, std::size_t least) {
    const auto most = std::min<std::size_t>(
        copy.tokens.size(),
        static_cast<std::size_t>(std::min(depth, max_rows - 1)));
    auto state = guided_state;
    std::size_t n = 0;
    for (; n < most && !is_stop(copy.tokens[n]); ++n) {
      const auto token = static_cast<sampling::TokenId>(copy.tokens[n]);
      if (state && !state->AllowsToken(token))
        break;
      if (state)
        state->Accept(token);
    }
    if (n < least)
      return false;
    out.rows.resize(1);
    out.rows.insert(out.rows.end(), copy.tokens.begin(),
                    copy.tokens.begin() + static_cast<std::ptrdiff_t>(n));
    return true;
  };
  int mode = 0;
  if (!force(kGuidedForcedMin) &&
      (copy.match < kCopySure || !take_copy(Engine::kCopyDepth, 1))) {
    VerifyPlanner planner(max_rows);
    std::vector<std::int32_t> alts;
    bool forced = false;  // the rows are a whole chain
    while (!forced && planner.More()) {
      const auto d = draft(out.rows.back(), static_cast<int>(alts.size()));
      // No candidate, or the end of the reply, which no row follows.
      if (d.best < 0 || is_stop(d.best))
        break;
      if (alts.empty() && copy.match >= kCopyLeast &&
          d.best == copy.tokens.front() &&
          take_copy(Engine::kLookupDepth, kCopyUseful)) {
        forced = true;
        break;
      }
      planner.Add(d.p_best, d.alt < 0 ? 0.0F : d.p_alt);
      out.rows.push_back(d.best);
      alts.push_back(d.alt);
      if (guided_state)
        guided_state->Accept(static_cast<sampling::TokenId>(d.best));
      forced = alts.size() + 2 <= kGuidedForcedMin && planner.reach() >= 0.5F &&
               force(kGuidedForcedMin - alts.size());
    }
    if (!forced) {
      const auto plan = planner.Choose();
      mode = plan.mode;
      out.rows.resize(static_cast<std::size_t>(plan.drafts) + 1);
      if (mode != 0)
        out.rows.push_back(alts[static_cast<std::size_t>(mode - 1)]);
    }
  }
  out.mode = mode;
  const auto& rows = out.rows;
  const int n = static_cast<int>(rows.size());
  begin_pass(rows.size());
  e.Verify(s, rows, verify_logits, screen, mode);
  // Row r predicts the token after its own: a chain's rows positions pos0 +
  // 1 + r, a tree's row 3 that of its parent's child.
  std::uint32_t positions[Engine::kMaxCopyRows];
  for (int r = 0; r < n; ++r)
    positions[r] = pos0 + 1 + static_cast<std::uint32_t>(r);
  if (mode != 0)
    positions[3] = pos0 + 1 + static_cast<std::uint32_t>(mode);
  const auto best = predict(verify_logits, rows, mode, positions);
  out.draft_count = mode == 0 ? rows.size() - 1 : 2;
  const auto match = [&](int row, int draft_row) {
    return best[static_cast<std::size_t>(row)] ==
               rows[static_cast<std::size_t>(draft_row)] &&
           !is_stop(best[static_cast<std::size_t>(row)]);
  };
  // Down the chain (a tree's is rows 0..2), then a tree's alternate.
  const int last = mode == 0 ? n - 1 : 2;
  int accept_row = 0;
  auto& emitted = out.emitted;
  while (accept_row < last && match(accept_row, accept_row + 1))
    emitted.push_back(best[static_cast<std::size_t>(accept_row++)]);
  if (mode != 0 && accept_row == mode - 1 && match(accept_row, 3)) {
    emitted.push_back(best[static_cast<std::size_t>(accept_row)]);
    accept_row = 3;
  }
  emitted.push_back(best[static_cast<std::size_t>(accept_row)]);
  out.accept_row = accept_row;
  e.AcceptTree(s, accept_row);
  return out;
}

}  // namespace gufo::models::nemochonk
