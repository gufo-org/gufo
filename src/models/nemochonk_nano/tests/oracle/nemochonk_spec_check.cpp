// MTP speculative decoding check for the NemoChonk engine.
//
//   nemochonk_nano_spec_check --model GGUF --mtp MTP_GGUF --ids IDS
//                             [--prompt N] [--gen G] [--depth D]
//                             [--chunk C] [--gate P] [--joint 1]
//                             [--fast 1]
//
// Prefills the first N ids, then generates G greedy tokens twice: one Decode
// per token, and MTP drafts of depth D verified in one Verify call each. The
// two must emit the same tokens with bit-identical logits at every position
// (verification rows equal one-token decodes). A third run prefills in
// chunks of C tokens and must draft exactly as the second (the MTP rows do
// not depend on how the prompt was split). Prints acceptance and speed.
// Then coupled (Gumbel-max) sampling for a few seeds and samplers: one-token
// decoding (screened and whole rows), MTP chains and verification trees
// must emit the same tokens. Then guided selection under a tool grammar
// (nemochonk_guided_checks.hpp); --guided 1 runs only that. --trace <prompts>
// --trace-out <file> only records draft traces (nemochonk_draft_trace.hpp).
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "src/models/nemochonk_nano/nemochonk_coupled.hpp"
#include "src/models/nemochonk_nano/nemochonk_engine.hpp"
#include "src/models/nemochonk_nano/tests/oracle/nemochonk_draft_trace.hpp"
#include "src/models/nemochonk_nano/tests/oracle/nemochonk_guided_checks.hpp"

namespace {

using namespace gufo::models::nemochonk;
constexpr std::size_t kV = Config::kVocab;

std::uint64_t Hash(const float* p, std::size_t n) {
  std::uint64_t h = 1469598103934665603ull;
  const auto* b = reinterpret_cast<const unsigned char*>(p);
  for (std::size_t i = 0; i < n * 4; ++i)
    h = (h ^ b[i]) * 1099511628211ull;
  return h;
}

struct Run {
  std::vector<std::int32_t> tokens;   // emitted
  std::vector<std::uint64_t> hashes;  // logits that chose each token
  std::vector<std::int32_t> drafts;   // every draft proposed
  std::vector<float> values;          // the chosen logit (screened runs)
  std::size_t steps = 0, drafted = 0, accepted = 0;
  std::size_t candidates = 0, rows = 0;  // finite screened logits
  double seconds = 0;
};

void Prefill(Engine& e, Session& s, std::span<const std::int32_t> p,
             std::size_t chunk) {
  for (std::size_t i = 0; i < p.size(); i += chunk)
    e.Prefill(s, p.subspan(i, std::min(chunk, p.size() - i)),
              i + chunk >= p.size());
}

bool g_hash = true;    // --fast: compare tokens only, no logits copies
bool g_values = true;  // screened check: copy the chosen logits (not --fast)
bool g_joint =
    false;  // --joint 1: gate on the product of the draft probabilities
double g_draft_ms = 0, g_accept_ms = 0;
// Verify times by rows, then full head (0) or screened (1).
double g_verify_ms[Engine::kMaxVerifyRows + 1][2] = {};
int g_verify_n[Engine::kMaxVerifyRows + 1][2] = {};

/// A screened row against the whole one.
void CompareScreened(const float* scr, const float* whole,
                     const HeadScreen& screen, Run& r) {
  const float mx = *std::max_element(whole, whole + kV);
  for (std::size_t j = 0; j < kV; ++j) {
    const bool same = std::memcmp(&scr[j], &whole[j], 4) == 0;
    const bool near = whole[j] >= mx + screen.margin;
    const bool exact = screen.bounds ? same : std::isfinite(scr[j]);
    r.rows += exact ? 1 : 0;
    if (screen.bounds ? !same && (near || !(scr[j] >= whole[j]) ||
                                  scr[j] >= mx + screen.margin)
                      : (exact || near) && !same)
      ++r.candidates;
  }
}

/// Greedy AR. With `screen`, screened decode logits: `check` compares each
/// step's screened row with the whole row FullLogits then makes (every row
/// within the margin of the maximum, and every finite one, bit-identical;
/// the counts of mismatches and of finite rows go to r.candidates/r.rows).
/// With bounds, every other value is at least the row's logit and out of the
/// margin (r.rows then counts the exact ones).
Run Ar(Engine& e, std::span<const std::int32_t> prompt, std::size_t gen,
       std::optional<HeadScreen> screen = std::nullopt, bool check = false) {
  Run r;
  auto s = e.NewSession();
  const auto p0 = std::chrono::steady_clock::now();
  Prefill(e, *s, prompt, Engine::kPassRows);
  const double ps =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - p0)
          .count();
  std::printf("prefill %zu tokens %.3f s = %.1f tok/s\n", prompt.size(), ps,
              prompt.size() / ps);
  std::vector<float> host(kV);
  const auto t0 = std::chrono::steady_clock::now();
  while (r.tokens.size() < gen) {
    std::int32_t t = 0;
    e.ArgmaxHost(s->logits(), 1, &t);
    r.tokens.push_back(t);
    if (check && s->logits_screened()) {
      std::vector<float> scr(kV);
      (void)hipMemcpy(scr.data(), s->logits(), kV * 4, hipMemcpyDeviceToHost);
      e.FullLogits(*s);
      e.Synchronize("whole row");  // the copy does not wait for the stream
      (void)hipMemcpy(host.data(), s->logits(), kV * 4, hipMemcpyDeviceToHost);
      CompareScreened(scr.data(), host.data(), *screen, r);
    }
    if (g_hash) {
      (void)hipMemcpy(host.data(), s->logits(), kV * 4, hipMemcpyDeviceToHost);
      r.hashes.push_back(Hash(host.data(), kV));
    }
    if (g_values) {
      float v = 0.0f;
      (void)hipMemcpy(&v, s->logits() + t, 4, hipMemcpyDeviceToHost);
      r.values.push_back(v);
    }
    const std::int32_t one[1] = {t};
    e.Decode(*s, one, nullptr, screen);
  }
  (void)hipStreamSynchronize(e.stream());
  r.seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  return r;
}

Run Spec(Engine& e, std::span<const std::int32_t> prompt, std::size_t gen,
         int depth, std::size_t chunk, float* verify_logits, float gate,
         bool screen = false) {
  Run r;
  auto s = e.NewSession();
  Prefill(e, *s, prompt, chunk);
  std::vector<float> host(kV * Engine::kMaxVerifyRows);
  const float* frontier = s->logits();
  std::int32_t t = 0;
  e.ArgmaxHost(frontier, 1, &t);
  std::uint64_t ht = 0;
  if (g_hash) {
    (void)hipMemcpy(host.data(), frontier, kV * 4, hipMemcpyDeviceToHost);
    ht = Hash(host.data(), kV);
  }
  const auto t0 = std::chrono::steady_clock::now();
  while (r.tokens.size() < gen) {
    const auto td0 = std::chrono::steady_clock::now();
    std::vector<std::int32_t> rows{t};
    float joint = 1.0f;
    for (int d = 0; d < depth; ++d) {
      const auto pick = e.MtpDraftGreedy(*s, rows.back(), d);
      rows.push_back(pick.token);
      r.drafts.push_back(pick.token);
      joint *= pick.prob;
      if ((g_joint ? joint : pick.prob) < gate)
        break;
    }
    const auto td1 = std::chrono::steady_clock::now();
    e.Verify(*s, rows, verify_logits,
             screen ? std::optional<float>(0.0F) : std::nullopt);
    std::int32_t best[Engine::kMaxVerifyRows];
    e.ArgmaxHost(verify_logits, static_cast<int>(rows.size()), best);
    if (g_values && (screen || !g_hash)) {
      // The chosen logit of each row (and, screened, its finite count).
      (void)hipMemcpy(host.data(), verify_logits, rows.size() * kV * 4,
                      hipMemcpyDeviceToHost);
      for (std::size_t i = 0; i < rows.size(); ++i) {
        const float* row = host.data() + i * kV;
        if (screen) {
          for (std::size_t j = 0; j < kV; ++j)
            r.candidates += std::isfinite(row[j]) ? 1 : 0;
          ++r.rows;
        }
        r.values.push_back(row[best[i]]);
      }
    }
    const auto td2 = std::chrono::steady_clock::now();
    int keep = 1;
    while (keep < static_cast<int>(rows.size()) && best[keep - 1] == rows[keep])
      ++keep;
    e.Accept(*s, keep);
    (void)hipStreamSynchronize(e.stream());
    const auto td3 = std::chrono::steady_clock::now();
    using D = std::chrono::duration<double, std::milli>;
    g_draft_ms += D(td1 - td0).count();
    g_verify_ms[rows.size()][screen ? 1 : 0] += D(td2 - td1).count();
    ++g_verify_n[rows.size()][screen ? 1 : 0];
    g_accept_ms += D(td3 - td2).count();
    ++r.steps;
    r.drafted += rows.size() - 1;
    r.accepted += keep - 1;
    if (g_hash && !screen)
      (void)hipMemcpy(host.data(), verify_logits, rows.size() * kV * 4,
                      hipMemcpyDeviceToHost);
    r.tokens.push_back(t);
    r.hashes.push_back(ht);
    for (int i = 1; i < keep; ++i) {
      r.tokens.push_back(rows[i]);
      r.hashes.push_back(g_hash ? Hash(host.data() + (i - 1) * kV, kV) : 0);
    }
    t = best[keep - 1];
    ht = g_hash ? Hash(host.data() + (keep - 1) * kV, kV) : 0;
  }
  r.seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  r.tokens.resize(gen);
  r.hashes.resize(gen);
  return r;
}

Run SpecTree(Engine& e, std::span<const std::int32_t> prompt, std::size_t gen,
             std::size_t chunk, float* verify_logits, bool screen,
             int mode_counts[3], int alt_wins[2]) {
  Run r;
  auto s = e.NewSession();
  Prefill(e, *s, prompt, chunk);
  std::vector<float> host(kV * Engine::kMaxVerifyRows);
  const float* frontier = s->logits();
  std::int32_t t = 0;
  e.ArgmaxHost(frontier, 1, &t);
  std::uint64_t ht = 0;
  if (g_hash) {
    (void)hipMemcpy(host.data(), frontier, kV * 4, hipMemcpyDeviceToHost);
    ht = Hash(host.data(), kV);
  }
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
  const auto t0 = std::chrono::steady_clock::now();
  while (r.tokens.size() < gen) {
    std::int32_t ids0[8], ids1[8];
    float lg0[8], lg1[8];
    e.MtpDraftTop(*s, t, 0, 8, ids0, lg0);
    float p1_0 = 0.0f, p2_0 = 0.0f;
    top2_probs(lg0, 8, p1_0, p2_0);
    e.MtpDraftTop(*s, ids0[0], 1, 8, ids1, lg1);
    float p1_1 = 0.0f, p2_1 = 0.0f;
    top2_probs(lg1, 8, p1_1, p2_1);
    const float ev1 = p2_0;
    const float ev2 = p1_0 * p2_1;
    const float ev0 = p1_0 * p1_1 * 0.45f;
    int mode = 0;
    if (ev1 >= ev2 && ev1 >= ev0)
      mode = 1;
    else if (ev2 >= ev0)
      mode = 2;
    std::int32_t row3 = 0;
    if (mode == 0)
      row3 = e.MtpDraftGreedy(*s, ids1[0], 2).token;
    else if (mode == 1)
      row3 = ids0[1];
    else
      row3 = ids1[1];
    ++mode_counts[mode];
    const std::int32_t rows[4] = {t, ids0[0], ids1[0], row3};
    e.Verify(*s, rows, verify_logits,
             screen ? std::optional<float>(0.0F) : std::nullopt, mode);
    std::int32_t best[4];
    e.ArgmaxHost(verify_logits, 4, best);
    if (g_hash && !screen)
      (void)hipMemcpy(host.data(), verify_logits, 4 * kV * 4,
                      hipMemcpyDeviceToHost);
    int accept_row = 0;
    r.tokens.push_back(t);
    r.hashes.push_back(ht);
    if (best[0] == rows[1]) {
      r.tokens.push_back(rows[1]);
      r.hashes.push_back(g_hash ? Hash(host.data() + 0 * kV, kV) : 0);
      accept_row = 1;
      if (best[1] == rows[2]) {
        r.tokens.push_back(rows[2]);
        r.hashes.push_back(g_hash ? Hash(host.data() + 1 * kV, kV) : 0);
        accept_row = 2;
        if (mode == 0 && best[2] == rows[3]) {
          r.tokens.push_back(rows[3]);
          r.hashes.push_back(g_hash ? Hash(host.data() + 2 * kV, kV) : 0);
          accept_row = 3;
        }
      } else if (mode == 2 && best[1] == rows[3]) {
        r.tokens.push_back(rows[3]);
        r.hashes.push_back(g_hash ? Hash(host.data() + 1 * kV, kV) : 0);
        accept_row = 3;
        ++alt_wins[1];
      }
    } else if (mode == 1 && best[0] == rows[3]) {
      r.tokens.push_back(rows[3]);
      r.hashes.push_back(g_hash ? Hash(host.data() + 0 * kV, kV) : 0);
      accept_row = 3;
      ++alt_wins[0];
    }
    e.AcceptTree(*s, accept_row);
    (void)hipStreamSynchronize(e.stream());
    ++r.steps;
    t = best[accept_row];
    ht = g_hash
             ? Hash(host.data() + static_cast<std::size_t>(accept_row) * kV, kV)
             : 0;
  }
  r.seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  r.tokens.resize(gen);
  r.hashes.resize(gen);
  return r;
}

/// The context match the runner looks for before token `t`.
ContextCopy Copy(const Session& s, std::int32_t t) {
  return FindCopy(s.history(), t, kCopyLeast, Engine::kCopyDepth);
}

/// Greedy steps as the runner makes them (RunNemoChonkTreeStep), with the
/// rows verified counted by `row_counts`. With hashes on, whole rows.
Run SpecPlanned(Engine& e, std::span<const std::int32_t> prompt,
                std::size_t gen, float* verify_logits,
                int row_counts[Engine::kMaxCopyRows + 1]) {
  Run r;
  auto s = e.NewSession();
  Prefill(e, *s, prompt, Engine::kPassRows);
  std::vector<float> host(kV * Engine::kMaxCopyRows);
  std::int32_t t = 0;
  e.ArgmaxHost(s->logits(), 1, &t);
  std::uint64_t ht = 0;
  if (g_hash) {
    (void)hipMemcpy(host.data(), s->logits(), kV * 4, hipMemcpyDeviceToHost);
    ht = Hash(host.data(), kV);
  }
  const auto t0 = std::chrono::steady_clock::now();
  while (r.tokens.size() < gen) {
    const auto step = RunNemoChonkTreeStep(
        e, *s, t, verify_logits, nullptr, nullptr, Engine::kMaxCopyRows,
        g_hash ? std::nullopt : std::optional<float>(0.0F), [](std::size_t) {},
        [&](const float* logits, std::span<const std::int32_t> rows, int,
            const std::uint32_t*) {
          std::vector<std::int32_t> best(rows.size());
          e.ArgmaxHost(logits, static_cast<int>(rows.size()), best.data());
          if (g_hash)
            (void)hipMemcpy(host.data(), logits, rows.size() * kV * 4,
                            hipMemcpyDeviceToHost);
          return best;
        },
        [](std::int32_t) { return false; }, Copy(*s, t));
    (void)hipStreamSynchronize(e.stream());
    ++row_counts[step.rows.size()];
    ++r.steps;
    r.tokens.push_back(t);
    r.hashes.push_back(ht);
    // Accepted draft i was predicted by row i.
    for (std::size_t i = 0; i + 1 < step.emitted.size(); ++i) {
      r.tokens.push_back(step.emitted[i]);
      r.hashes.push_back(g_hash ? Hash(host.data() + i * kV, kV) : 0);
    }
    t = step.emitted.back();
    ht =
        g_hash
            ? Hash(host.data() + static_cast<std::size_t>(step.accept_row) * kV,
                   kV)
            : 0;
  }
  r.seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  r.tokens.resize(gen);
  r.hashes.resize(gen);
  return r;
}

// ---- coupled sampling ----

/// The coupled pick of each row (row r for position pos[r]).
std::vector<std::int32_t> CoupledPicks(Engine& e, CoupledPicker& pk,
                                       const float* logits, int rows,
                                       const std::uint32_t* pos,
                                       const CoupledSampling& c) {
  std::vector<std::int32_t> ids(static_cast<std::size_t>(rows));
  pk.Pick(e.stream(), logits, rows, pos, c, ids.data());
  return ids;
}

/// Coupled one-token decoding (the runner's SelectRow and Advance): screened
/// with the coupled margin, or whole rows.
Run CoupledAr(Engine& e, std::span<const std::int32_t> prompt, std::size_t gen,
              const CoupledSampling& c, CoupledPicker& pk, bool screen) {
  Run r;
  auto s = e.NewSession();
  Prefill(e, *s, prompt, Engine::kPassRows);
  const auto t0 = std::chrono::steady_clock::now();
  while (r.tokens.size() < gen) {
    const auto pos = static_cast<std::uint32_t>(s->position());
    const std::int32_t t = CoupledPicks(e, pk, s->logits(), 1, &pos, c)[0];
    r.tokens.push_back(t);
    const std::int32_t one[1] = {t};
    e.Decode(*s, one, nullptr, screen ? c.screen : std::nullopt);
  }
  (void)hipStreamSynchronize(e.stream());
  r.seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  r.steps = gen;
  return r;
}

/// Coupled MTP chains (NemoChonkMtpDraftBackend's coupled drafts, gated as
/// it gates them, and the verifier's greedy comparison of coupled picks).
Run CoupledChain(Engine& e, std::span<const std::int32_t> prompt,
                 std::size_t gen, int depth, const CoupledSampling& c,
                 CoupledPicker& pk, float* vl) {
  Run r;
  auto s = e.NewSession();
  Prefill(e, *s, prompt, Engine::kPassRows);
  const auto t0 = std::chrono::steady_clock::now();
  auto p0 = static_cast<std::uint32_t>(s->position());
  std::int32_t t = CoupledPicks(e, pk, s->logits(), 1, &p0, c)[0];
  while (r.tokens.size() < gen) {
    const auto pos0 = static_cast<std::uint32_t>(s->position());
    std::vector<std::int32_t> rows{t};
    for (int d = 0; d < depth; ++d) {
      const auto pick = CoupledDraftStep(
          e, *s, rows.back(), d, pos0 + 1 + static_cast<std::uint32_t>(d), c);
      if (pick.best < 0)
        break;
      rows.push_back(pick.best);
      if (pick.p_best < Engine::kDraftGate)
        break;
    }
    e.Verify(*s, rows, vl, c.screen);
    std::uint32_t pos[Engine::kMaxVerifyRows];
    for (std::size_t i = 0; i < rows.size(); ++i)
      pos[i] = pos0 + 1 + static_cast<std::uint32_t>(i);
    const auto best =
        CoupledPicks(e, pk, vl, static_cast<int>(rows.size()), pos, c);
    int keep = 1;
    while (keep < static_cast<int>(rows.size()) && best[keep - 1] == rows[keep])
      ++keep;
    e.Accept(*s, keep);
    ++r.steps;
    r.drafted += rows.size() - 1;
    r.accepted += keep - 1;
    for (int i = 0; i < keep; ++i)
      r.tokens.push_back(rows[i]);
    t = best[keep - 1];
  }
  (void)hipStreamSynchronize(e.stream());
  r.seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  r.tokens.resize(gen);
  return r;
}

/// Coupled verification trees: the runner's RunNemoChonkTreeStep.
Run CoupledTree(Engine& e, std::span<const std::int32_t> prompt,
                std::size_t gen, const CoupledSampling& c, CoupledPicker& pk,
                float* vl, int mode_counts[3]) {
  Run r;
  auto s = e.NewSession();
  Prefill(e, *s, prompt, Engine::kPassRows);
  const auto t0 = std::chrono::steady_clock::now();
  auto p0 = static_cast<std::uint32_t>(s->position());
  std::int32_t t = CoupledPicks(e, pk, s->logits(), 1, &p0, c)[0];
  while (r.tokens.size() < gen) {
    const auto step = RunNemoChonkTreeStep(
        e, *s, t, vl, &c, nullptr, Engine::kMaxCopyRows, c.screen,
        [](std::size_t) {},
        [&](const float* logits, std::span<const std::int32_t> rows, int,
            const std::uint32_t* pos) {
          return CoupledPicks(e, pk, logits, static_cast<int>(rows.size()), pos,
                              c);
        },
        [](std::int32_t) { return false; }, Copy(*s, t));
    (void)hipStreamSynchronize(e.stream());
    ++mode_counts[step.mode];
    ++r.steps;
    r.drafted += step.draft_count;
    r.accepted += step.emitted.size() - 1;
    r.tokens.push_back(t);
    for (std::size_t i = 0; i + 1 < step.emitted.size(); ++i)
      r.tokens.push_back(static_cast<std::int32_t>(step.emitted[i]));
    t = static_cast<std::int32_t>(step.emitted.back());
  }
  r.seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  r.tokens.resize(gen);
  return r;
}

std::size_t FirstDiff(const Run& a, const Run& b) {
  std::size_t i = 0;
  while (i < a.tokens.size() && i < b.tokens.size() &&
         a.tokens[i] == b.tokens[i])
    ++i;
  return i;
}

/// Every coupled case: AR (screened; whole rows for the first) == chain ==
/// tree. False on any mismatch.
bool CoupledChecks(Engine& e, std::span<const std::int32_t> p, std::size_t gen,
                   int depth, float* vl, std::uint32_t vocab) {
  struct Case {
    const char* name;
    float t, min_p;
    std::uint64_t seed;
  };
  const Case cases[] = {
      {"default T1 min_p .005 seed 1", 1.0f, 0.005f, 1},
      {"default T1 min_p .005 seed 2", 1.0f, 0.005f, 2},
      {"T.7 min_p .05 seed 3", 0.7f, 0.05f, 3},
      {"T1 no min_p seed 4", 1.0f, 0.0f, 4},
  };
  CoupledPicker pk;
  bool ok = true;
  bool first = true;
  for (const auto& k : cases) {
    const auto c = MakeCoupledSampling(k.seed, k.t, k.min_p, vocab);
    const Run ar = CoupledAr(e, p, gen, c, pk, true);
    bool full_same = true;
    double full_rate = 0;
    if (first && c.screen) {
      const Run full = CoupledAr(e, p, gen, c, pk, false);
      full_same = full.tokens == ar.tokens;
      full_rate = gen / full.seconds;
      if (!full_same)
        std::fprintf(stderr, "COUPLED SCREEN MISMATCH at %zu\n",
                     FirstDiff(ar, full));
    }
    first = false;
    const Run ch = CoupledChain(e, p, gen, depth, c, pk, vl);
    int modes[3] = {};
    const Run tr = CoupledTree(e, p, gen, c, pk, vl, modes);
    const bool ch_same = ch.tokens == ar.tokens;
    const bool tr_same = tr.tokens == ar.tokens;
    if (!ch_same)
      std::fprintf(stderr, "COUPLED CHAIN MISMATCH at %zu\n",
                   FirstDiff(ar, ch));
    if (!tr_same)
      std::fprintf(stderr, "COUPLED TREE MISMATCH at %zu\n", FirstDiff(ar, tr));
    std::printf(
        "Coupled %s: AR %.1f tok/s, MTP%d %.1f tok/s %.2f tokens/step, "
        "Tree %.1f tok/s %.2f tokens/step modes [%d/%d/%d]; chain == AR: %s, "
        "tree == AR: %s",
        k.name, gen / ar.seconds, depth, gen / ch.seconds,
        static_cast<double>(gen) / ch.steps, gen / tr.seconds,
        static_cast<double>(gen) / tr.steps, modes[0], modes[1], modes[2],
        ch_same ? "yes" : "NO", tr_same ? "yes" : "NO");
    if (full_rate > 0)
      std::printf(", whole rows %.1f tok/s, == screened: %s", full_rate,
                  full_same ? "yes" : "NO");
    std::printf("\n");
    ok = ok && ch_same && tr_same && full_same;
  }
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model, mtp, ids_path, trace, trace_out;
  bool guided_only = false, quick = false;
  std::size_t prompt = 512, gen = 128, chunk = 77;
  int depth = 2;
  float gate = 0.0f;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string a = argv[i], v = argv[i + 1];
    if (a == "--model")
      model = v;
    else if (a == "--mtp")
      mtp = v;
    else if (a == "--ids")
      ids_path = v;
    else if (a == "--prompt")
      prompt = std::strtoull(v.c_str(), nullptr, 10);
    else if (a == "--gen")
      gen = std::strtoull(v.c_str(), nullptr, 10);
    else if (a == "--depth")
      depth = std::atoi(v.c_str());
    else if (a == "--chunk")
      chunk = std::strtoull(v.c_str(), nullptr, 10);
    else if (a == "--joint")
      g_joint = v == "1";
    else if (a == "--gate")
      gate = std::strtof(v.c_str(), nullptr);
    else if (a == "--guided")
      guided_only = v == "1";
    else if (a == "--trace")
      trace = v;
    else if (a == "--trace-out")
      trace_out = v;
    else if (a == "--quick")
      quick = v == "1";
    else if (a == "--fast")
      g_hash = g_values = v == "0";
    else {
      std::fprintf(stderr, "unknown option %s\n", a.c_str());
      return 2;
    }
  }
  if (depth < 1 || depth >= Engine::kMaxVerifyRows) {
    std::fprintf(stderr, "--depth must be 1..%d\n", Engine::kMaxVerifyRows - 1);
    return 2;
  }
  std::vector<std::int32_t> ids;
  {
    std::ifstream g(ids_path, std::ios::binary);
    g.seekg(0, std::ios::end);
    ids.resize(static_cast<std::size_t>(g.tellg()) / 4);
    g.seekg(0);
    g.read(reinterpret_cast<char*>(ids.data()), ids.size() * 4);
  }
  prompt = std::min(prompt, ids.size());
  const std::span<const std::int32_t> p(ids.data(), prompt);
  std::string err;
  auto e = Engine::Load(model, std::max<std::size_t>(prompt + gen + 16, 2048),
                        &err, mtp);
  if (!e) {
    std::fprintf(stderr, "load: %s\n", err.c_str());
    return 1;
  }
  if (e->expert_store())  // unfolded experts: other numbers than resident
    std::fprintf(stderr,
                 "streaming routed experts (the whole model does not "
                 "fit the free memory)\n");
  float* vl = nullptr;
  if (hipMalloc(&vl, kV * 4 * Engine::kMaxBatchRows) != hipSuccess)
    return 1;
  constexpr std::size_t kGuidedGen = 1200;
  if (!trace.empty()) {
    draft_trace::Run(*e, model, trace, trace_out, vl, gen);
    return 0;
  }
  if (guided_only) {
    const bool ok = guided_checks::Run(*e, model, vl, kGuidedGen);
    std::printf("guided selection: every path == whole rows: %s\n",
                ok ? "yes" : "NO");
    return ok ? 0 : 1;
  }
  const Run ar = Ar(*e, p, gen);
  {
    const bool saved = g_hash;
    g_hash = false;
    const Run ar_fast = Ar(*e, p, gen);
    const Run ar_scr = Ar(*e, p, gen, 0.0F);
    const Run ar_minp = Ar(*e, p, gen, -4.61F, true);
    g_hash = saved;
    const bool same = ar_scr.tokens == ar.tokens &&
                      ar_scr.values.size() == ar.values.size() &&
                      std::memcmp(ar_scr.values.data(), ar.values.data(),
                                  ar.values.size() * sizeof(float)) == 0;
    std::printf(
        "AR screened head: %.1f tok/s (full %.1f), tokens and chosen logits "
        "== full: %s; margin -4.61: %.1f finite rows a step, %zu differ from "
        "FullLogits, tokens == full: %s\n",
        gen / ar_scr.seconds, gen / ar_fast.seconds, same ? "yes" : "NO",
        static_cast<double>(ar_minp.rows) / gen, ar_minp.candidates,
        ar_minp.tokens == ar.tokens ? "yes" : "NO");
    // Every logit bounded, for top-p.
    const HeadScreen bounds(-11.5F, true);
    const bool hashes = std::exchange(g_hash, false);
    const Run timed = Ar(*e, p, gen, bounds);
    const Run bounded = Ar(*e, p, gen, bounds, true);
    g_hash = hashes;
    Run verify;
    auto s = e->NewSession();
    Prefill(*e, *s, p, Engine::kPassRows);
    constexpr int kRows = hipk::kBoundRows;
    std::vector<float> scr(kV * kRows), whole(kV * kRows);
    for (int k = 0; k < 24; ++k) {
      const auto rows = std::span(ar.tokens).subspan(k, kRows);
      e->Verify(*s, rows, vl, bounds);
      e->Synchronize("bounded rows");
      (void)hipMemcpy(scr.data(), vl, scr.size() * 4, hipMemcpyDeviceToHost);
      e->FullVerifyLogits(*s, vl, 0, kRows);
      e->Synchronize("whole rows");
      (void)hipMemcpy(whole.data(), vl, scr.size() * 4, hipMemcpyDeviceToHost);
      for (int r = 0; r < kRows; ++r)
        CompareScreened(&scr[r * kV], &whole[r * kV], bounds, verify);
      e->Accept(*s, 1);
    }
    std::printf(
        "AR bounded head: %.1f tok/s, tokens == full: %s; %.1f exact rows a "
        "step, %zu values wrong; verify %d rows: %.1f exact, %zu wrong\n",
        gen / timed.seconds,
        timed.tokens == ar.tokens && bounded.tokens == ar.tokens ? "yes" : "NO",
        static_cast<double>(bounded.rows) / gen, bounded.candidates, kRows,
        static_cast<double>(verify.rows) / (24 * kRows), verify.candidates);
  }
  if (quick) {
    g_hash = false;
    const Run again = Ar(*e, p, gen, 0.0F);
    const Run minp = Ar(*e, p, gen, -5.3F);
    const Run v = Spec(*e, p, gen, depth, Engine::kPassRows, vl, gate, true);
    std::uint64_t h = 1469598103934665603ULL;
    for (const std::uint64_t x : ar.hashes)
      h = (h ^ x) * 1099511628211ULL;
    std::printf(
        "quick: AR logits %016llx, screened again %.2f tok/s, margin -5.3 "
        "%.2f tok/s, MTP%d screened %.2f tok/s, verify %d rows %.2f ms, "
        "%.1f candidates a row, spec == AR: %s\n",
        static_cast<unsigned long long>(h), gen / again.seconds,
        gen / minp.seconds, depth, gen / v.seconds, depth + 1,
        g_verify_ms[depth + 1][1] / std::max(1, g_verify_n[depth + 1][1]),
        v.rows ? static_cast<double>(v.candidates) / v.rows : 0.0,
        v.tokens == ar.tokens && minp.tokens == ar.tokens ? "yes" : "NO");
    return 0;
  }
  const Run sp = Spec(*e, p, gen, depth, Engine::kPassRows, vl, gate);
  const Run sc = Spec(*e, p, gen, depth, chunk, vl, gate);
  const bool saved_hash = g_hash;
  g_hash = false;
  const Run full = Spec(*e, p, gen, depth, Engine::kPassRows, vl, gate);
  const Run scr = Spec(*e, p, gen, depth, Engine::kPassRows, vl, gate, true);
  g_hash = saved_hash;
  const bool screened_same =
      scr.tokens == ar.tokens && scr.drafts == full.drafts &&
      scr.tokens == full.tokens && scr.values.size() == full.values.size() &&
      std::memcmp(scr.values.data(), full.values.data(),
                  scr.values.size() * sizeof(float)) == 0;
  std::printf(
      "screened head: %.1f candidates per row, %.1f tok/s (full %.1f), "
      "tokens and chosen logits == full: %s\n",
      scr.rows ? static_cast<double>(scr.candidates) / scr.rows : 0.0,
      gen / scr.seconds, gen / full.seconds, screened_same ? "yes" : "NO");
  int bad = 0;
  for (std::size_t i = 0; i < gen; ++i)
    if (ar.tokens[i] != sp.tokens[i] ||
        (g_hash && ar.hashes[i] != sp.hashes[i])) {
      std::fprintf(stderr, "MISMATCH at %zu: AR %d spec %d (logits %s)\n", i,
                   ar.tokens[i], sp.tokens[i],
                   !g_hash || ar.hashes[i] == sp.hashes[i] ? "same" : "differ");
      if (++bad > 5)
        break;
    }
  const bool same_drafts = sp.drafts == sc.drafts && sp.tokens == sc.tokens &&
                           sp.hashes == sc.hashes;
  std::printf("drafts per step %.2f\n",
              static_cast<double>(sp.drafted) / sp.steps);
  {
    int steps = 0;
    for (const auto& n : g_verify_n)
      steps += n[0] + n[1];
    std::printf(
        "per step: drafting %.2f ms (%.2f ms per draft), accept %.2f ms\n",
        g_draft_ms / steps,
        g_draft_ms / (2.0 * static_cast<double>(sp.drafted)),
        g_accept_ms / steps);
    for (int r = 1; r <= Engine::kMaxVerifyRows; ++r)
      if (const int n = g_verify_n[r][0] + g_verify_n[r][1]; n > 0) {
        std::printf("  verify %d rows: %d x %.2f ms", r, n,
                    (g_verify_ms[r][0] + g_verify_ms[r][1]) / n);
        for (int k = 0; k < 2; ++k)
          if (g_verify_n[r][k] > 0)
            std::printf(", %s head %d x %.2f ms", k == 0 ? "full" : "screened",
                        g_verify_n[r][k], g_verify_ms[r][k] / g_verify_n[r][k]);
        std::printf("\n");
      }
  }
  std::uint64_t ar_hash = 1469598103934665603ULL;
  for (const std::uint64_t h : ar.hashes)
    ar_hash = (ar_hash ^ h) * 1099511628211ULL;
  std::printf("AR   %zu tokens %.2f s = %.1f tok/s, logits %016llx\n", gen,
              ar.seconds, gen / ar.seconds,
              static_cast<unsigned long long>(ar_hash));
  std::printf(
      "MTP%d %zu tokens %.2f s = %.1f tok/s, %zu steps, accepted "
      "%.1f%% of drafts, %.2f tokens/step\n",
      depth, gen, sp.seconds, gen / sp.seconds, sp.steps,
      100.0 * sp.accepted / (sp.steps * depth),
      static_cast<double>(gen) / sp.steps);
  std::printf("spec == AR: %s; chunk %zu drafts == chunk 512: %s\n",
              bad == 0 ? "yes" : "NO", chunk, same_drafts ? "yes" : "NO");
  int mode_counts[3] = {}, alt_wins[2] = {};
  const Run tr =
      SpecTree(*e, p, gen, Engine::kPassRows, vl, false, mode_counts, alt_wins);
  int t_bad = 0;
  for (std::size_t i = 0; i < gen; ++i)
    if (ar.tokens[i] != tr.tokens[i] ||
        (g_hash && ar.hashes[i] != tr.hashes[i])) {
      std::fprintf(stderr, "TREE MISMATCH at %zu: AR %d tree %d (logits %s)\n",
                   i, ar.tokens[i], tr.tokens[i],
                   !g_hash || ar.hashes[i] == tr.hashes[i] ? "same" : "differ");
      if (++t_bad > 5)
        break;
    }
  int sm_counts[3] = {}, sa_wins[2] = {};
  g_hash = false;
  const Run tr_scr =
      SpecTree(*e, p, gen, Engine::kPassRows, vl, true, sm_counts, sa_wins);
  g_hash = saved_hash;
  const bool tree_scr_same = tr_scr.tokens == ar.tokens;
  std::printf(
      "Tree4 %zu tokens %.2f s = %.1f tok/s (screened %.1f tok/s), %zu steps, "
      "%.2f tokens/step, modes [%d/%d/%d], alt_wins [%d/%d], tree == AR: %s "
      "(screened %s)\n",
      gen, tr.seconds, gen / tr.seconds, gen / tr_scr.seconds, tr.steps,
      static_cast<double>(gen) / tr.steps, mode_counts[0], mode_counts[1],
      mode_counts[2], alt_wins[0], alt_wins[1], t_bad == 0 ? "yes" : "NO",
      tree_scr_same ? "yes" : "NO");
  int unused[Engine::kMaxCopyRows + 1] = {};
  int row_counts[Engine::kMaxCopyRows + 1] = {};
  const Run pl = SpecPlanned(*e, p, gen, vl, unused);
  g_hash = false;
  const Run pl_scr = SpecPlanned(*e, p, gen, vl, row_counts);
  g_hash = saved_hash;
  const bool planned_ok = pl.tokens == ar.tokens &&
                          (!g_hash || pl.hashes == ar.hashes) &&
                          pl_scr.tokens == ar.tokens;
  std::printf("Tree planned: screened %.1f tok/s, %.2f tokens/step, rows",
              gen / pl_scr.seconds, static_cast<double>(gen) / pl_scr.steps);
  for (int n = 1; n <= Engine::kMaxCopyRows; ++n)
    std::printf(" %d", row_counts[n]);
  std::printf(", planned == AR: %s\n", planned_ok ? "yes" : "NO");
  const bool coupled_ok = CoupledChecks(*e, p, gen, depth, vl, Config::kVocab);
  std::printf("coupled sampling: spec == AR: %s\n", coupled_ok ? "yes" : "NO");
  const bool guided_ok = guided_checks::Run(*e, model, vl, kGuidedGen);
  std::printf("guided selection: every path == whole rows: %s\n",
              guided_ok ? "yes" : "NO");
  (void)hipFree(vl);
  return bad == 0 && same_drafts && screened_same && t_bad == 0 &&
                 tree_scr_same && planned_ok && coupled_ok && guided_ok
             ? 0
             : 1;
}
