// Developer CLI for the engine, with no Gufo dependency.
//   rerank_cli --model DIR --ids ids.json [--only id,id] [--out margins.json]
//   [--batch N]
//              [--no-trim] [--repeat N] [--profile] [--order
//              reverse|shuffle:SEED] [--pack-size N]
// ids.json: {"<id>": [token ids], ...} (goldens/hf_ids.json). Output: {"<id>":
// {"margin","l_yes","l_no","bits"}}. `bits` is the margin's IEEE-754 pattern:
// byte-identical dumps compare equal by `bits`.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <numeric>
#include <random>
#include <set>
#include <sstream>

#include "src/models/qwen3_reranker/engine.hpp"

using namespace gufo::models::qwen3_reranker;

int main(int argc, char** argv) {
  std::string model, ids_path, out_path, only, order;
  EngineOptions opts;
  int repeat = 1;
  int replicate = 1;
  long shared = 0;  // --shared-prefix N | auto (longest common prefix of the
                    // selected sequences)
  bool shared_auto = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (a == "--model")
      model = next();
    else if (a == "--ids")
      ids_path = next();
    else if (a == "--out")
      out_path = next();
    else if (a == "--only")
      only = next();
    else if (a == "--batch")
      opts.max_batch_tokens = std::atoi(next().c_str());
    else if (a == "--no-trim")
      opts.last_layer_trim = false;
    else if (a == "--no-canon")
      opts.canonical_tiling =
          false;  // tile every pair from position 0 (the pre-canonical tiling)
    else if (a == "--profile")
      opts.profile = true;
    else if (a == "--repeat")
      repeat = std::atoi(next().c_str());
    else if (a == "--replicate")
      replicate = std::atoi(
          next()
              .c_str());  // repeat the selected list N times (timing payloads)
    else if (a == "--shared-prefix") {
      const std::string v = next();
      if (v == "auto")
        shared_auto = true;
      else
        shared = std::atol(v.c_str());
    } else if (a == "--order")
      order = next();
    else {
      std::fprintf(stderr, "unknown arg %s\n", a.c_str());
      return 2;
    }
  }
  if (model.empty() || ids_path.empty()) {
    std::fprintf(stderr, "need --model and --ids\n");
    return 2;
  }
  std::ifstream f(ids_path);
  std::stringstream ss;
  ss << f.rdbuf();
  const auto root = gufo::json::parse(ss.str());
  std::set<std::string> want;
  if (!only.empty()) {
    std::stringstream os(only);
    for (std::string t; std::getline(os, t, ',');)
      want.insert(t);
  }
  std::vector<std::string> names;
  std::vector<std::vector<std::int32_t>> seqs;
  for (const auto& kv : root.members()) {
    if (!want.empty() && !want.count(kv.first))
      continue;
    names.push_back(kv.first);
    std::vector<std::int32_t> s;
    for (const auto& v : kv.second.items())
      s.push_back(static_cast<std::int32_t>(v.as_double()));
    seqs.push_back(std::move(s));
  }
  std::vector<std::size_t> perm(names.size());
  std::iota(perm.begin(), perm.end(), 0);
  if (order == "reverse")
    std::reverse(perm.begin(), perm.end());
  else if (order.rfind("shuffle:", 0) == 0)
    std::shuffle(perm.begin(), perm.end(),
                 std::mt19937(std::atoi(order.c_str() + 8)));
  std::vector<std::vector<std::int32_t>> run;
  std::vector<std::size_t> run_src;
  for (int r = 0; r < replicate; ++r) {
    for (auto p : perm) {
      run.push_back(seqs[p]);
      run_src.push_back(p);
    }
  }
  std::size_t total_tokens = 0;
  for (const auto& s : run)
    total_tokens += s.size();

  std::string err;
  auto t0 = std::chrono::steady_clock::now();
  auto eng = Engine::Create(model, opts, &err);
  if (!eng) {
    std::fprintf(stderr, "create failed: %s\n", err.c_str());
    return 1;
  }
  std::fprintf(
      stderr, "loaded in %.2f s, device bytes %.2f GiB\n",
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count(),
      static_cast<double>(eng->DeviceBytes()) / (1 << 30));
  if (shared_auto) {  // the canonical boundary of the first selected pair (only
                      // meaningful with --only of one query set)
    shared = run.empty() ? 0 : static_cast<long>(eng->Boundary(run[0]));
    std::fprintf(stderr, "shared prefix: %ld tokens\n", shared);
  }
  std::vector<PairScore> res;
  for (int r = 0; r < repeat; ++r) {
    eng->ResetProfile();
    const auto a = std::chrono::steady_clock::now();
    const auto st =
        eng->Score(run, nullptr, &res, &err, static_cast<std::size_t>(shared));
    const double sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - a)
            .count();
    if (st != Status::kOk) {
      std::fprintf(stderr, "score failed: %s\n", err.c_str());
      return 1;
    }
    std::printf("RESULT rep=%d pairs=%zu tokens=%zu sec=%.4f tok_s=%.0f\n", r,
                run.size(), total_tokens, sec,
                static_cast<double>(total_tokens) / sec);
    if (opts.profile) {
      double sum = 0;
      for (const auto& kv : eng->Profile())
        sum += kv.second;
      for (const auto& kv : eng->Profile())
        std::printf("PROFILE %-14s %9.2f ms %5.1f%%\n", kv.first.c_str(),
                    kv.second, 100 * kv.second / sum);
    }
  }
  if (!out_path.empty()) {
    std::ofstream o(out_path);
    o << "{\n";
    // output keyed by name, in the original (not permuted) order; first
    // occurrence per name
    std::vector<int> seen(names.size(), 0);
    bool first = true;
    std::vector<std::size_t> order_out(names.size());
    std::iota(order_out.begin(), order_out.end(), 0);
    for (std::size_t pos = 0; pos < run.size(); ++pos) {
      const std::size_t src = run_src[pos];
      if (seen[src]++)
        continue;
      (void)order_out;
      std::uint32_t bits;
      std::memcpy(&bits, &res[pos].margin, 4);
      char buf[256];
      std::snprintf(buf, sizeof buf,
                    "%s\"%s\": {\"margin\": %.9g, \"l_yes\": %.9g, \"l_no\": "
                    "%.9g, \"bits\": \"0x%08x\"}",
                    first ? "" : ",\n", names[src].c_str(), res[pos].margin,
                    res[pos].l_yes, res[pos].l_no, bits);
      o << buf;
      first = false;
    }
    o << "\n}\n";
  }
  return 0;
}
