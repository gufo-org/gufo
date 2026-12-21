#include "src/models/nemochonk_nano/nemochonk_coupled.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <gufo/ext/experimental/device_error.hpp>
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
  Hip(hipMalloc(reinterpret_cast<void**>(&scratch_),
                hipk::CoupledScratchBytes()),
      "scratch");
  Hip(hipMemset(scratch_, 0, hipk::CoupledScratchBytes()), "scratch");
  Hip(hipHostMalloc(reinterpret_cast<void**>(&host_ids_),
                    hipk::kCoupledMaxRows * sizeof(std::int32_t),
                    hipHostMallocDefault),
      "results");
  Hip(hipHostMalloc(reinterpret_cast<void**>(&host_values_),
                    hipk::kCoupledMaxRows * sizeof(float),
                    hipHostMallocDefault),
      "results");
  Hip(hipHostGetDevicePointer(reinterpret_cast<void**>(&dev_ids_), host_ids_,
                              0),
      "results");
  Hip(hipHostGetDevicePointer(reinterpret_cast<void**>(&dev_values_),
                              host_values_, 0),
      "results");
  Hip(hipHostMalloc(reinterpret_cast<void**>(&host_near_),
                    hipk::kCoupledMaxRows * sizeof(hipk::NearRow),
                    hipHostMallocDefault),
      "candidates");
  Hip(hipHostGetDevicePointer(reinterpret_cast<void**>(&dev_near_), host_near_,
                              0),
      "candidates");
  Hip(hipDeviceSynchronize(), "scratch");
}

CoupledPicker::~CoupledPicker() {
  if (scratch_ != nullptr)
    (void)hipFree(scratch_);
  if (host_ids_ != nullptr)
    (void)hipHostFree(host_ids_);
  if (host_values_ != nullptr)
    (void)hipHostFree(host_values_);
  if (host_near_ != nullptr)
    (void)hipHostFree(host_near_);
}

const hipk::NearRow* CoupledPicker::Near(hipStream_t s, const float* logits,
                                         int rows, std::uint32_t vocab,
                                         float window) {
  if (!hipk::CollectNear(s, logits, Config::kVocab, static_cast<int>(vocab),
                         rows, window, scratch_, dev_near_))
    throw std::logic_error("nemochonk candidates outside their shape");
  Hip(hipStreamSynchronize(s), "candidates");
  return host_near_;
}

void CoupledPicker::Pick(hipStream_t s, const float* logits, int rows,
                         const std::uint32_t* positions,
                         const CoupledSampling& c, std::int32_t* ids,
                         float* values) {
  if (rows < 1 || rows > hipk::kCoupledMaxRows)
    throw std::logic_error("nemochonk coupled pick rows out of range");
  hipk::CoupledRows pos;
  for (int r = 0; r < rows; ++r)
    pos.pos[r] = positions[r];
  if (!hipk::CoupledArgmax(s, logits, Config::kVocab, static_cast<int>(c.vocab),
                           rows, pos, c.expanded(), 1.0f / c.temperature,
                           c.delta, scratch_, dev_ids_, dev_values_))
    throw std::logic_error("nemochonk coupled pick outside its shape");
  Hip(hipStreamSynchronize(s), "pick");
  std::memcpy(ids, host_ids_, static_cast<std::size_t>(rows) * sizeof(*ids));
  if (values != nullptr)
    std::memcpy(values, host_values_,
                static_cast<std::size_t>(rows) * sizeof(*values));
}

// ---- guided selection ----

namespace {

/// Slack for the float rounding of a margin's comparisons.
float Slack(float margin) {
  return 1e-3F * (1.0F + std::fabs(margin));
}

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
  std::vector<float> host(g.vocab);
  Hip(hipMemcpyAsync(host.data(), s.logits(), host.size() * sizeof(float),
                     hipMemcpyDeviceToHost, e.stream()),
      "logits copy");
  Hip(hipStreamSynchronize(e.stream()), "logits copy");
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
  float sb = -INFINITY, sa = -INFINITY;
  float score[Engine::kMaxDraftTop];
  int n = 0;
  for (int i = 0; i < k; ++i) {
    const float d = logits[i] - m;
    if (ids[i] < 0 || static_cast<std::uint32_t>(ids[i]) >= c.vocab ||
        !(d >= c.delta) || !(d > -INFINITY))
      continue;
    const float sc =
        d * inv_t +
        hipk::CoupledGumbel(key, pos, static_cast<std::uint32_t>(ids[i]));
    score[n++] = sc;
    // Candidates come best logit first, so a later equal score has the
    // larger position; ties keep the earlier one.
    if (sc > sb) {
      sa = sb;
      out.alt = out.best;
      sb = sc;
      out.best = ids[i];
    } else if (sc > sa) {
      sa = sc;
      out.alt = ids[i];
    }
  }
  if (out.best < 0)
    return out;
  double z = 0.0;
  for (int i = 0; i < n; ++i)
    z += std::exp(static_cast<double>(score[i] - sb));
  out.p_best = static_cast<float>(1.0 / z);
  out.p_alt =
      out.alt >= 0
          ? static_cast<float>(std::exp(static_cast<double>(sa - sb)) / z)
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

NemoChonkTreeStep RunNemoChonkTreeStep(
    Engine& e, Session& s, std::int32_t current, float* verify_logits,
    const CoupledSampling* coupled, const GuidedDrafting* guide,
    std::optional<float> screen,
    const std::function<void(std::size_t)>& begin_pass,
    const NemoChonkPredict& predict,
    const std::function<bool(std::int32_t)>& is_stop) {
  const auto pos0 = static_cast<std::uint32_t>(s.position());
  const auto top2_probs = [](const float* lg, int k, float& p1, float& p2) {
    float mx = lg[0];
    for (int i = 1; i < k; ++i)
      mx = std::max(mx, lg[i]);
    double sum = 0.0;
    for (int i = 0; i < k; ++i)
      sum += std::exp(static_cast<double>(lg[i] - mx));
    p1 = static_cast<float>(std::exp(static_cast<double>(lg[0] - mx)) / sum);
    p2 = static_cast<float>(std::exp(static_cast<double>(lg[1] - mx)) / sum);
  };
  const auto cur = current;
  // Each draft's best and second-best token and their probabilities: the
  // head's argmax (greedy) or coupled picks of the draft's position.
  std::int32_t best0 = 0, alt0 = 0, best1 = 0, alt1 = 0;
  float p1_0 = 0.0f, p2_0 = 0.0f, p1_1 = 0.0f, p2_1 = 0.0f;
  std::optional<sampling::SamplerState> guided_state;
  if (guide != nullptr)
    guided_state.emplace(guide->state);
  // The guided or coupled draft of `step` after `token`, for position pos.
  const auto draft = [&](std::int32_t token, int step, std::uint32_t pos) {
    if (guide == nullptr)
      return CoupledDraftStep(e, s, token, step, pos, *coupled);
    std::int32_t ids[kCoupledDraftTop];
    float lg[kCoupledDraftTop];
    e.MtpDraftTop(s, token, step, kCoupledDraftTop, ids, lg);
    // Past a draft the state refuses there is no state to ask.
    if (!guided_state)
      return CoupledDraft{.best = ids[0]};
    const auto d = GuidedDraftPick(guide->rule, ids, lg, kCoupledDraftTop, pos,
                                   *guided_state);
    if (d.best < 0 || is_stop(d.best))
      guided_state.reset();
    else
      guided_state->Accept(static_cast<sampling::TokenId>(d.best));
    return d;
  };
  NemoChonkTreeStep out;
  out.rows = {cur};
  // The rest of the chain when the grammar forces at least `least` tokens
  // after the drafts so far: it ends the drafting.
  const auto force = [&](std::size_t least) {
    if (guide == nullptr || guide->tok == nullptr || !guided_state)
      return false;
    const auto room =
        static_cast<std::size_t>(guide->max_rows) - out.rows.size();
    const auto forced = GuidedForced(*guided_state, *guide->tok, room);
    if (forced.size() < least)
      return false;
    out.rows.insert(out.rows.end(), forced.begin(), forced.end());
    return true;
  };
  bool chain = force(kGuidedForcedMin);
  if (chain) {
    // Forced from the start: no MTP draft.
  } else if (coupled == nullptr && guide == nullptr) {
    std::int32_t ids0[8], ids1[8];
    float lg0[8], lg1[8];
    e.MtpDraftTop(s, cur, 0, 8, ids0, lg0);
    top2_probs(lg0, 8, p1_0, p2_0);
    e.MtpDraftTop(s, ids0[0], 1, 8, ids1, lg1);
    top2_probs(lg1, 8, p1_1, p2_1);
    best0 = ids0[0];
    alt0 = ids0[1];
    best1 = ids1[0];
    alt1 = ids1[1];
  } else {
    // A missing candidate (non-finite draft row) drafts token 0: any draft
    // keeps verification exact.
    const auto valid = [](std::int32_t t) { return t < 0 ? 0 : t; };
    const auto c0 = draft(cur, 0, pos0 + 1);
    best0 = valid(c0.best);
    alt0 = valid(c0.alt);
    p1_0 = c0.p_best;
    p2_0 = c0.p_alt;
    out.rows.push_back(best0);
    chain = p1_0 >= 0.5F && force(kGuidedForcedMin - 1);
    if (!chain) {
      const auto c1 = draft(best0, 1, pos0 + 2);
      best1 = valid(c1.best);
      alt1 = valid(c1.alt);
      p1_1 = c1.p_best;
      p2_1 = c1.p_alt;
      out.rows.push_back(best1);
      chain = p1_0 * p1_1 >= 0.5F && force(kGuidedForcedMin - 2);
    }
  }
  int mode = 0;
  if (!chain) {
    const float ev1 = p2_0;
    const float ev2 = p1_0 * p2_1;
    // The chain's discount: coupled drafts branch more (spec_check, 4
    // samplers x 256 tokens, Tree4 tok/s summed: 0.45 331.8, 0.3 334.6, 0.2
    // 339.3, 0.15 339.8, 0.1 340.2).
    const float ev0 = p1_0 * p1_1 * (coupled == nullptr ? 0.45f : 0.15f);
    if (ev1 >= ev2 && ev1 >= ev0)
      mode = 1;
    else if (ev2 >= ev0)
      mode = 2;
    std::int32_t row3 = 0;
    if (mode == 0)
      row3 = coupled == nullptr && guide == nullptr
                 ? e.MtpDraftGreedy(s, best1, 2).token
                 : std::max(draft(best1, 2, pos0 + 3).best, 0);
    else if (mode == 1)
      row3 = alt0;
    else
      row3 = alt1;
    out.rows = {cur, best0, best1, row3};
  }
  out.mode = mode;
  const auto& rows = out.rows;
  const int n = static_cast<int>(rows.size());
  begin_pass(rows.size());
  e.Verify(s, rows, verify_logits, screen, mode);
  // Row r predicts the token after its own: a chain's rows positions pos0 +
  // 1 + r, a tree's row 3 that of its parent's child.
  std::uint32_t positions[Engine::kMaxVerifyRows];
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
