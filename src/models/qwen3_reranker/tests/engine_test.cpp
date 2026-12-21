// GPU test: accuracy against the fp32 reference and the bit-exact guarantees
// (docs/internal/models/qwen3-reranker-0.6b/QUALITY.md).
//
//   qwen3_reranker_engine_test --model DIR [--full] [--max-tokens N]
//
// CTest runs it as qwen3_reranker.engine with the model directory in
// GUFO_QWEN3_RERANKER_MODEL, and skips it (77) without one.
//
// The golden sets (tests/goldens/{g120,g40,long}) are compiled in. --full runs
// every pair of every set, including the 8,192-token ones; the default keeps
// pairs up to N tokens (4,200).
#include "src/models/qwen3_reranker/engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>

#include "tests/support/model_path.hpp"
#include "tests/support/source_path.hpp"

using namespace gufo::models::qwen3_reranker;

namespace {
// QUALITY.md, "Tolerances" (derived from a bf16 emulation of this engine).
constexpr double kHardAbs = 0.15, kMeanAbs = 0.030, kP99Abs = 0.10,
                 kLongAbs = 0.10;
constexpr double kGap = 0.15, kTau40 = 0.98;
constexpr std::size_t kLongTokens = 1000;

std::string Slurp(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}
std::uint32_t Bits(float f) {
  std::uint32_t b;
  std::memcpy(&b, &f, 4);
  return b;
}
int failures = 0;
void Check(bool ok, const std::string& what) {
  std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok)
    ++failures;
}
// A check that has nothing to look at in this run says so instead of passing.
void NotApplicable(const std::string& what, const std::string& why) {
  std::printf("N/A   %s (%s)\n", what.c_str(), why.c_str());
}
using Seqs = std::vector<std::vector<std::int32_t>>;

std::vector<std::uint32_t> Run(Engine& e, const Seqs& s,
                               const std::function<bool()>& c = nullptr,
                               Status* st = nullptr) {
  std::vector<PairScore> r;
  std::string err;
  const auto status = e.Score(s, c, &r, &err);
  if (st)
    *st = status;
  else if (status != Status::kOk) {
    std::printf("FAIL  Score: %s\n", err.c_str());
    std::exit(1);
  }
  std::vector<std::uint32_t> b;
  for (const auto& p : r)
    b.push_back(Bits(p.margin));
  return b;
}

struct Set {
  std::string name;
  std::vector<std::string> ids;
  Seqs seqs;
  std::vector<double> ref;
  std::vector<std::string> query;  // query-set id per pair
  std::vector<PairScore> res;
};

bool LoadSet(const std::string& dir, const std::string& name, bool full,
             std::size_t max_tokens, Set* s) {
  s->name = name;
  const std::string d = dir + "/" + name;
  const auto ids = gufo::json::parse(Slurp(d + "/hf_ids.json"));
  const auto ref = gufo::json::parse(Slurp(d + "/ref_fp32.json"));
  const auto pairs = gufo::json::parse(Slurp(d + "/pairs.json"));
  std::map<std::string, std::string> qset;
  for (const auto& p : pairs.items())
    qset[p.find("id")->str()] = p.find("set")->str();
  for (const auto& kv : ids.members()) {
    if (!full && kv.second.items().size() > max_tokens)
      continue;
    s->ids.push_back(kv.first);
    std::vector<std::int32_t> q;
    for (const auto& v : kv.second.items())
      q.push_back(static_cast<std::int32_t>(v.as_double()));
    s->seqs.push_back(std::move(q));
    s->ref.push_back(ref.find(kv.first)->find("margin")->as_double());
    s->query.push_back(qset[kv.first]);
  }
  return !s->ids.empty();
}

// Accuracy and rank rules of QUALITY.md, "Tolerances". Returns |dmargin| stats
// through the printout.
void Evaluate(const Set& s) {
  const std::size_t n = s.ids.size();
  std::vector<double> d(n);
  double sum = 0, long_max = 0;
  std::size_t worst = 0, n_long = 0;
  for (std::size_t i = 0; i < n; ++i) {
    d[i] = std::fabs(s.res[i].margin - s.ref[i]);
    sum += d[i];
    if (d[i] > d[worst])
      worst = i;
    if (s.seqs[i].size() >= kLongTokens) {
      long_max = std::max(long_max, d[i]);
      ++n_long;
    }
  }
  std::vector<double> sorted = d;
  std::sort(sorted.begin(), sorted.end());
  const double p99 = sorted[std::min(
      n - 1,
      static_cast<std::size_t>(std::ceil(0.99 * static_cast<double>(n))) - 1)];
  const double mean = sum / static_cast<double>(n);
  std::printf(
      "[%s] %zu pairs: |dmargin| mean %.4f p99 %.4f max %.4f (%s, %zu tok), "
      "long(>=%zu tok) max %.4f\n",
      s.name.c_str(), n, mean, p99, d[worst], s.ids[worst].c_str(),
      s.seqs[worst].size(), kLongTokens, long_max);
  Check(d[worst] <= kHardAbs,
        s.name + ": every pair within 0.15 of the fp32 margin");
  Check(mean <= kMeanAbs, s.name + ": mean |dmargin| <= 0.030");
  Check(p99 <= kP99Abs, s.name + ": p99 |dmargin| <= 0.10");
  if (n_long > 0)
    Check(long_max <= kLongAbs,
          s.name + ": long pairs (>= 1,000 tokens) within 0.10");
  else
    NotApplicable(s.name + ": long pairs (>= 1,000 tokens) within 0.10",
                  "no pair of this set has 1,000 tokens");
  std::map<std::string, std::vector<std::size_t>> by_q;
  for (std::size_t i = 0; i < n; ++i)
    by_q[s.query[i]].push_back(i);
  std::size_t gap_viol = 0, top1_bad = 0, topk_bad = 0, tau_bad = 0, big = 0;
  double tau_min = 1, tau_sum = 0;
  for (const auto& kv : by_q) {
    const auto& v = kv.second;
    auto eng = [&](std::size_t i) {
      return static_cast<double>(s.res[i].margin);
    };
    int c = 0, dsc = 0;
    for (std::size_t a = 0; a < v.size(); ++a)
      for (std::size_t b = a + 1; b < v.size(); ++b) {
        const double r = s.ref[v[a]] - s.ref[v[b]], e = eng(v[a]) - eng(v[b]);
        if (std::fabs(r) > kGap && r * e <= 0)
          ++gap_viol;
        if (r * e > 0)
          ++c;
        else if (r * e < 0)
          ++dsc;
      }
    std::vector<std::size_t> rord = v, eord = v;
    std::sort(rord.begin(), rord.end(), [&](std::size_t a, std::size_t b) {
      return s.ref[a] > s.ref[b];
    });
    std::sort(eord.begin(), eord.end(),
              [&](std::size_t a, std::size_t b) { return eng(a) > eng(b); });
    if (v.size() >= 2) {
      const bool tie = s.ref[rord[0]] - s.ref[rord[1]] < kGap;
      if (!(eord[0] == rord[0] || (tie && eord[0] == rord[1])))
        ++top1_bad;
    }
    for (std::size_t k : {5u, 10u}) {
      if (v.size() <= k)
        continue;
      std::set<std::size_t> rs(rord.begin(), rord.begin() + k),
          es(eord.begin(), eord.begin() + k);
      const double kth = s.ref[rord[k - 1]], k1 = s.ref[rord[k]];
      for (auto i : rs)
        if (!es.count(i) && std::fabs(s.ref[i] - kth) > kGap &&
            std::fabs(s.ref[i] - k1) > kGap)
          ++topk_bad;
      for (auto i : es)
        if (!rs.count(i) && std::fabs(s.ref[i] - kth) > kGap &&
            std::fabs(s.ref[i] - k1) > kGap)
          ++topk_bad;
    }
    const double tau = static_cast<double>(c - dsc) / std::max(1, c + dsc);
    if (v.size() >= 40) {
      tau_min = std::min(tau_min, tau);
      tau_sum += tau;
      ++big;
      if (tau < kTau40)
        ++tau_bad;
    }
  }
  std::printf(
      "[%s] %zu queries: gap-rule violations %zu, top-1 mismatches %zu, "
      "top-5/10 set mismatches %zu",
      s.name.c_str(), by_q.size(), gap_viol, top1_bad, topk_bad);
  if (big)
    std::printf(", Kendall tau (40-doc queries) mean %.4f min %.4f",
                tau_sum / static_cast<double>(big), tau_min);
  std::printf("\n");
  Check(gap_viol == 0,
        s.name + ": pairs more than 0.15 apart in fp32 keep their order");
  Check(top1_bad == 0,
        s.name + ": top-1 matches (except fp32 ties within 0.15)");
  Check(topk_bad == 0, s.name +
                           ": top-5 and top-10 sets match (except docs within "
                           "0.15 of the cutoff)");
  if (big > 0)
    Check(tau_bad == 0, s.name +
                            ": Kendall tau >= 0.98 on every 40-doc query (" +
                            std::to_string(big) + " queries)");
  else
    NotApplicable(s.name + ": Kendall tau >= 0.98 on every 40-doc query",
                  "no query of this set has 40 documents");
}

// Prefix reuse == full prefill, per query set: the shared prefix is the longest
// common prefix of the set.
bool PrefixReuse(Engine& eng, const Set& s, std::size_t* sets_checked,
                 std::size_t* min_p) {
  std::map<std::string, std::vector<std::size_t>> by_q;
  for (std::size_t i = 0; i < s.ids.size(); ++i)
    by_q[s.query[i]].push_back(i);
  bool ok = true;
  std::string err;
  for (const auto& kv : by_q) {
    if (kv.second.size() < 2)
      continue;
    Seqs g;
    for (auto i : kv.second)
      g.push_back(s.seqs[i]);
    const std::size_t lcp =
        eng.Boundary(g[0]);  // the pair's canonical boundary: the end of the
                             // template head through "<Document>:"
    bool same = lcp > 0;
    for (const auto& q : g)
      same = same && q.size() > lcp && eng.Boundary(q) == lcp &&
             std::equal(g[0].begin(),
                        g[0].begin() + static_cast<std::ptrdiff_t>(lcp),
                        q.begin());
    if (!same)
      return false;
    std::vector<PairScore> r;
    if (eng.Score(g, nullptr, &r, &err, lcp) != Status::kOk)
      return false;
    for (std::size_t j = 0; j < g.size(); ++j)
      ok &= Bits(r[j].margin) == Bits(s.res[kv.second[j]].margin);
    ++*sets_checked;
    *min_p = std::min(*min_p, lcp);
  }
  return ok;
}
}  // namespace

int main(int argc, char** argv) {
  std::string model;
  bool full = false;
  bool bad_argument = false;
  std::size_t max_tokens = 4200;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--model" && i + 1 < argc) {
      model = argv[++i];
    } else if (a == "--full") {
      full = true;
    } else if (a == "--max-tokens" && i + 1 < argc) {
      max_tokens = static_cast<std::size_t>(std::atol(argv[++i]));
    } else {
      bad_argument = true;
      break;
    }
  }
  if (bad_argument) {
    std::fprintf(stderr, "usage: %s [--model DIR] [--full] [--max-tokens N]\n",
                 argv[0]);
    return 2;
  }
  if (model.empty()) {
    // CTest (and Devlab's bundle) pass the model in the environment.
    model = gufo::testing::ModelPath("qwen3-reranker-0.6b",
                                     "GUFO_QWEN3_RERANKER_MODEL")
                .string();
    if (model.empty()) {
      std::printf(
          "SKIP: pass --model DIR, or set GUFO_MODELS_DIR or "
          "GUFO_QWEN3_RERANKER_MODEL to the Qwen3-Reranker-0.6B directory\n");
      return 77;
    }
  }
  // A test bundle copied off the build host maps the compiled path to its
  // copy of the goldens (tools/ci/ctest_bundle.py).
  const std::string gold =
      gufo::testing::SourcePath(QWEN3_RERANKER_GOLDENS_DIR);
  std::string err;
  EngineOptions opts;
  auto eng = Engine::Create(model, opts, &err);
  if (!eng) {
    std::printf("FAIL  create: %s\n", err.c_str());
    return 1;
  }
  std::vector<Set> sets;
  for (const char* name : {"g120", "g40", "long"}) {
    Set s;
    if (!LoadSet(gold, name, full, max_tokens, &s)) {
      NotApplicable(std::string(name) + ": every check of the set",
                    "no pair within --max-tokens");
      continue;
    }
    if (eng->Score(s.seqs, nullptr, &s.res, &err) != Status::kOk) {
      std::printf("FAIL  score %s: %s\n", name, err.c_str());
      return 1;
    }
    Evaluate(s);
    std::size_t checked = 0, min_p = 1u << 30;
    const bool ok = PrefixReuse(*eng, s, &checked, &min_p);
    Check(ok && checked > 0, s.name + ": prefix reuse == full prefill (" +
                                 std::to_string(checked) +
                                 " query sets, shared prefix >= " +
                                 std::to_string(min_p) + " tokens)");
    sets.push_back(std::move(s));
  }
  if (sets.empty()) {
    std::printf("FAIL  no golden sets found under %s\n", gold.c_str());
    return 1;
  }

  // ---- bit-exact guarantees on up to 16 shorter pairs of the first set ----
  const Set& g = sets[0];
  std::vector<std::size_t> pick;
  for (std::size_t i = 0; i < g.seqs.size() && pick.size() < 16; ++i)
    if (g.seqs[i].size() <= 1300)
      pick.push_back(i);
  Seqs sub;
  for (auto i : pick)
    sub.push_back(g.seqs[i]);
  const auto base = Run(*eng, sub);
  auto same = [&](const std::vector<std::uint32_t>& got,
                  const std::vector<std::size_t>& order) {
    for (std::size_t k = 0; k < order.size(); ++k)
      if (got[k] != base[order[k]])
        return false;
    return true;
  };
  {
    bool ok = true;
    for (std::size_t i = 0; i < sub.size(); ++i)
      ok &= Run(*eng, Seqs{sub[i]})[0] == base[i];
    Check(ok, "packed == alone (" + std::to_string(sub.size()) + " pairs)");
  }
  for (int seed : {0, 1, 2}) {
    std::vector<std::size_t> order(sub.size());
    std::iota(order.begin(), order.end(), 0);
    if (seed == 0)
      std::reverse(order.begin(), order.end());
    else
      std::shuffle(order.begin(), order.end(), std::mt19937(seed));
    Seqs s2;
    for (auto o : order)
      s2.push_back(sub[o]);
    Check(same(Run(*eng, s2), order),
          seed == 0 ? "reversed document order"
                    : "shuffled document order, seed " + std::to_string(seed));
  }
  {
    bool ok = true;
    for (std::size_t cut : {1u, 5u, 8u, 15u}) {
      if (cut >= sub.size())
        continue;
      Seqs a(sub.begin(), sub.begin() + cut), b(sub.begin() + cut, sub.end());
      auto ra = Run(*eng, a), rb = Run(*eng, b);
      for (std::size_t i = 0; i < a.size(); ++i)
        ok &= ra[i] == base[i];
      for (std::size_t i = 0; i < b.size(); ++i)
        ok &= rb[i] == base[cut + i];
    }
    Check(ok,
          "request split in two at 1, 5, 8, 15 (cross-request composition)");
  }
  for (int budget : {1300, 4000}) {
    EngineOptions o2;
    o2.max_batch_tokens = budget;
    auto e2 = Engine::Create(model, o2, &err);
    Check(e2 && Run(*e2, sub) == base,
          "microbatch budget " + std::to_string(budget) + " tokens");
  }
  {
    // A key-slot budget far below the token budget splits the forwards by
    // slots: with and without a shared prefix, every score keeps its bits.
    EngineOptions o2;
    o2.max_kv_slots = 2048;
    auto e2 = Engine::Create(model, o2, &err);
    bool ok = e2 && Run(*e2, sub) == base;
    std::size_t checked = 0, min_p = 1u << 30;
    for (const auto& s : sets)
      if (ok && s.name == "g40")
        ok = PrefixReuse(*e2, s, &checked, &min_p) && checked > 0;
    Check(ok, "key-slot budget 2048 (full prefill and shared prefix)");
  }
  {
    EngineOptions o2;
    o2.last_layer_trim = false;
    auto e2 = Engine::Create(model, o2, &err);
    Check(e2 && Run(*e2, sub) == base, "last-layer trim == untrimmed");
  }
  {
    int polls = 0;
    Status st = Status::kOk;
    (void)Run(*eng, sub, [&] { return ++polls > 5; }, &st);
    Check(st == Status::kCancelled, "cancelled request reports kCancelled");
    Check(Run(*eng, sub) == base, "request after a cancelled one is unchanged");
  }
  // Packing / determinism at full length (long set, full mode only): the three
  // "-cut" pairs are the same document under three ids, cut to the same 8,192
  // tokens, so they must return identical margins wherever they sit in the
  // pack.
  for (const auto& s : sets) {
    if (s.name != "long")
      continue;
    std::vector<std::uint32_t> cut;
    for (std::size_t i = 0; i < s.ids.size(); ++i)
      if (s.ids[i].find("-cut") != std::string::npos)
        cut.push_back(Bits(s.res[i].margin));
    const std::string what =
        "packing/determinism: the same 8,192 tokens at different pack "
        "positions return identical margins";
    if (!full)
      NotApplicable(what, "needs --full; the 8,192-token pairs are skipped");
    else
      Check(cut.size() >= 2 &&
                std::all_of(cut.begin(), cut.end(),
                            [&](std::uint32_t b) { return b == cut[0]; }),
            what);
  }
  std::printf("RESULT engine_test %s sets=%zu\n", failures ? "FAIL" : "PASS",
              sets.size());
  return failures ? 1 : 0;
}
