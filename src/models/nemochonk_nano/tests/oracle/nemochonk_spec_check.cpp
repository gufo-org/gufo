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

#include "src/models/nemochonk_nano/nemochonk_engine.hpp"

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
bool g_joint = false;
double g_draft_ms = 0, g_accept_ms = 0;
double g_verify_ms[Engine::kMaxVerifyRows + 1] = {};
int g_verify_n[Engine::kMaxVerifyRows + 1] =
    {};  // --joint 1: gate on the product of the draft probabilities

/// Greedy AR. With `screen`, screened decode logits: `check` compares each
/// step's screened row with the whole row FullLogits then makes (every row
/// within the margin of the maximum, and every finite one, bit-identical;
/// the counts of mismatches and of finite rows go to r.candidates/r.rows).
Run Ar(Engine& e, std::span<const std::int32_t> prompt, std::size_t gen,
       std::optional<float> screen = std::nullopt, bool check = false) {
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
      (void)hipMemcpy(host.data(), s->logits(), kV * 4, hipMemcpyDeviceToHost);
      const float mx = *std::max_element(host.begin(), host.end());
      for (std::size_t j = 0; j < kV; ++j) {
        const bool fin = std::isfinite(scr[j]);
        r.rows += fin ? 1 : 0;
        if ((fin || host[j] >= mx + *screen) &&
            std::memcmp(&scr[j], &host[j], 4) != 0)
          ++r.candidates;
      }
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
    g_verify_ms[rows.size()] += D(td2 - td1).count();
    ++g_verify_n[rows.size()];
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

}  // namespace

int main(int argc, char** argv) {
  std::string model, mtp, ids_path;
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
  auto e = Engine::Load(model, prompt + gen + 16, &err, mtp);
  if (!e) {
    std::fprintf(stderr, "load: %s\n", err.c_str());
    return 1;
  }
  if (e->expert_store())  // unfolded experts: other numbers than resident
    std::fprintf(stderr,
                 "streaming routed experts (the whole model does not "
                 "fit the free memory)\n");
  float* vl = nullptr;
  if (hipMalloc(&vl, kV * 4 * Engine::kMaxVerifyRows) != hipSuccess)
    return 1;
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
    for (int n : g_verify_n)
      steps += n;
    std::printf(
        "per step: drafting %.2f ms (%.2f ms per draft), accept %.2f ms\n",
        g_draft_ms / steps,
        g_draft_ms / (2.0 * static_cast<double>(sp.drafted)),
        g_accept_ms / steps);
    for (int r = 1; r <= Engine::kMaxVerifyRows; ++r)
      if (g_verify_n[r])
        std::printf("  verify %d rows: %d x %.2f ms\n", r, g_verify_n[r],
                    g_verify_ms[r] / g_verify_n[r]);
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
  (void)hipFree(vl);
  return bad == 0 && same_drafts && screened_same && t_bad == 0 && tree_scr_same
             ? 0
             : 1;
}
