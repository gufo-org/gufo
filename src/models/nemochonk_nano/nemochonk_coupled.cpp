#include "src/models/nemochonk_nano/nemochonk_coupled.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <gufo/ext/experimental/device_error.hpp>
#include <stdexcept>
#include <string>

#include "src/models/nemochonk_nano/nemochonk_engine.hpp"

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
  Hip(hipDeviceSynchronize(), "scratch");
}

CoupledPicker::~CoupledPicker() {
  if (scratch_ != nullptr)
    (void)hipFree(scratch_);
  if (host_ids_ != nullptr)
    (void)hipHostFree(host_ids_);
  if (host_values_ != nullptr)
    (void)hipHostFree(host_values_);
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

NemoChonkTreeStep RunNemoChonkTreeStep(
    Engine& e, Session& s, std::int32_t current, float* verify_logits,
    const CoupledSampling* coupled, const std::function<void()>& begin_pass,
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
  if (coupled == nullptr) {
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
    const auto c0 = CoupledDraftStep(e, s, cur, 0, pos0 + 1, *coupled);
    best0 = valid(c0.best);
    const auto c1 = CoupledDraftStep(e, s, best0, 1, pos0 + 2, *coupled);
    best1 = valid(c1.best);
    alt0 = valid(c0.alt);
    alt1 = valid(c1.alt);
    p1_0 = c0.p_best;
    p2_0 = c0.p_alt;
    p1_1 = c1.p_best;
    p2_1 = c1.p_alt;
  }
  const float ev1 = p2_0;
  const float ev2 = p1_0 * p2_1;
  // The chain's discount: coupled drafts branch more (spec_check, 4
  // samplers x 256 tokens, Tree4 tok/s summed: 0.45 331.8, 0.3 334.6, 0.2
  // 339.3, 0.15 339.8, 0.1 340.2).
  const float ev0 = p1_0 * p1_1 * (coupled == nullptr ? 0.45f : 0.15f);
  int mode = 0;
  if (ev1 >= ev2 && ev1 >= ev0)
    mode = 1;
  else if (ev2 >= ev0)
    mode = 2;
  std::int32_t row3 = 0;
  if (mode == 0)
    row3 =
        coupled == nullptr
            ? e.MtpDraftGreedy(s, best1, 2).token
            : std::max(
                  CoupledDraftStep(e, s, best1, 2, pos0 + 3, *coupled).best, 0);
  else if (mode == 1)
    row3 = alt0;
  else
    row3 = alt1;
  NemoChonkTreeStep out;
  out.mode = mode;
  out.rows[0] = cur;
  out.rows[1] = best0;
  out.rows[2] = best1;
  out.rows[3] = row3;
  const std::int32_t* rows = out.rows;
  begin_pass();
  e.Verify(s, std::span<const std::int32_t>(rows, 4), verify_logits,
           coupled == nullptr ? std::optional<float>(0.0F) : coupled->screen,
           mode);
  // Row r predicts the token after its own: rows 0..2 positions pos0 + 1..3,
  // row 3 that of its parent's child.
  const std::uint32_t positions[4] = {
      pos0 + 1, pos0 + 2, pos0 + 3,
      mode == 0 ? pos0 + 4 : (mode == 1 ? pos0 + 2 : pos0 + 3)};
  const auto best = predict(verify_logits, 4, positions);
  out.draft_count = mode == 0 ? 3 : 2;
  int accept_row = 0;
  const auto match = [&](std::size_t row, std::int32_t tok) {
    return best[row] == tok && !is_stop(best[row]);
  };
  auto& emitted = out.emitted;
  if (match(0, rows[1])) {
    emitted.push_back(best[0]);
    accept_row = 1;
    if (match(1, rows[2])) {
      emitted.push_back(best[1]);
      accept_row = 2;
      if (mode == 0 && match(2, rows[3])) {
        emitted.push_back(best[2]);
        accept_row = 3;
      }
    } else if (mode == 2 && match(1, rows[3])) {
      emitted.push_back(best[1]);
      accept_row = 3;
    }
  } else if (mode == 1 && match(0, rows[3])) {
    emitted.push_back(best[0]);
    accept_row = 3;
  }
  emitted.push_back(best[static_cast<std::size_t>(accept_row)]);
  out.accept_row = accept_row;
  e.AcceptTree(s, accept_row);
  return out;
}

}  // namespace gufo::models::nemochonk
