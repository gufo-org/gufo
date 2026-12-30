// Batched decode check for the NemoChonk engine.
//
//   nemochonk_nano_batch_check --model GGUF --ids IDS [--mtp MTP_GGUF]
//                              [--batch B] [--gen G] [--lengths L1,L2,...]
//                              [--costs 1|ROWS]
//
// Prefills B sessions with prompts of different lengths (prefixes of IDS),
// then generates G greedy tokens for each twice: one Decode per session and
// token, and one DecodeBatch of all B sessions per step. Every session's
// logits must be bit-identical at every step. The default lengths put
// sessions on both sides of the indexer's top-k threshold (2048 keys) and
// one across it during generation. With --mtp, each session's MTP rows and
// h_last must also match: its next draft (token and probability) after the
// last step is compared, and the first Engine::kMaxVerifyBatch sessions then
// run G speculative steps (greedy MTP drafts, as the runner drafts) twice:
// Verify and Accept per session, and one VerifyBatch and an Accept of each
// of them per step (accepted in reverse order); tokens and frontier logits must
// match. Then coupled (Gumbel-max) sampling, each session with its own seed
// and sampler: batched speculative steps (MtpDraftLanes drafts and one
// VerifyBatch, as NemoChonkMtpDraftBackend::ProposeBatch and the runner's
// DecodeBatch run them) must emit the tokens of one-token decoding of each
// session alone. Prints the rates. --costs only prints the times of passes
// by sessions and rows (1), or of ROWS rows of all B sessions.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "src/models/nemochonk_nano/nemochonk_coupled.hpp"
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

using Trace = std::vector<std::vector<std::uint64_t>>;  // [session][step]

/// Sessions prefilled once; Rewound() puts them back at the end of their
/// prompts for every phase. Decoding and drafting only append K/V, indexer
/// and MTP rows, so that takes the recurrent states, the logits, h_last and
/// the counts.
class Prompts {
public:
  Prompts(Engine& e, std::span<const std::int32_t> ids,
          std::span<const std::size_t> lengths)
      : e_(e), ids_(ids) {
    for (const std::size_t n : lengths) {
      auto s = e.NewSession();
      e.Prefill(*s, ids.first(n), true);
      Saved& v = saved_.emplace_back();
      v.position = s->position();
      v.mtp_rows = s->mtp_rows();
      (void)hipStreamSynchronize(e.stream());
      for (const Part& p : Parts(*s)) {
        void* copy = nullptr;
        if (hipMalloc(&copy, p.bytes) != hipSuccess ||
            hipMemcpy(copy, p.at, p.bytes, hipMemcpyDeviceToDevice) !=
                hipSuccess) {
          std::fprintf(stderr, "no memory for the prompts' states\n");
          std::exit(1);
        }
        v.parts.push_back(copy);
      }
      sessions_.push_back(std::move(s));
    }
    (void)hipStreamSynchronize(nullptr);  // as in Rewound
  }
  ~Prompts() {
    for (const Saved& v : saved_)
      for (void* p : v.parts)
        (void)hipFree(p);
  }
  Prompts(const Prompts&) = delete;
  Prompts& operator=(const Prompts&) = delete;

  /// The first `n` sessions at the end of their prompts.
  std::vector<Session*> Rewound(std::size_t n) {
    std::vector<Session*> out;
    for (std::size_t i = 0; i < n; ++i) {
      Session& s = *sessions_[i];
      const Saved& v = saved_[i];
      if (used_) {
        // A pass applies the rows the last verification left pending.
        const std::int32_t one[1] = {ids_[0]};
        e_.Decode(s, one, nullptr);
        (void)hipStreamSynchronize(e_.stream());
        // The whole logits again, no longer marked screened.
        e_.SetFrontierLogits(s, static_cast<const float*>(v.parts[0]), false);
        (void)hipStreamSynchronize(e_.stream());
        const auto parts = Parts(s);
        for (std::size_t k = 0; k < parts.size(); ++k)
          (void)hipMemcpy(parts[k].at, v.parts[k], parts[k].bytes,
                          hipMemcpyDeviceToDevice);
        s.set_position(v.position);
        s.set_mtp_rows(v.mtp_rows);
        s.SetHistory(ids_.first(v.position));
      }
      out.push_back(&s);
    }
    // A copy within the device may still run when hipMemcpy returns, and the
    // engine's stream does not wait for the default one.
    (void)hipStreamSynchronize(nullptr);
    used_ = true;
    return out;
  }

private:
  struct Part {
    void* at;
    std::size_t bytes;
  };
  struct Saved {
    std::size_t position{0}, mtp_rows{0};
    std::vector<void*> parts;
  };
  static std::vector<Part> Parts(const Session& s) {
    std::vector<Part> out{{s.logits(), kV * 4}};
    if (s.h_last() != nullptr)
      out.push_back({s.h_last(), std::size_t{Config::kEmbd} * 4});
    for (const auto& g : s.gdp)
      if (g.state != nullptr) {
        out.push_back({g.state, std::size_t{24} * 64 * 128 * 4});
        out.push_back({g.conv, std::size_t{3} * Config::kGdpChannels * 4});
      }
    return out;
  }
  Engine& e_;
  std::span<const std::int32_t> ids_;
  std::vector<std::unique_ptr<Session>> sessions_;
  std::vector<Saved> saved_;
  bool used_{false};
};

std::uint64_t HashLogits(Engine& e, const Session& s, std::vector<float>& h) {
  (void)hipStreamSynchronize(e.stream());
  (void)hipMemcpy(h.data(), s.logits(), kV * 4, hipMemcpyDeviceToHost);
  return Hash(h.data(), kV);
}

/// Median times of a greedy-screened pass by sessions and rows (as even as
/// they go), and of one MTP step of every session: what the batch planner's
/// constants come from. `only` above 1: just passes of that many rows of all
/// sessions.
void PrintCosts(Engine& e, std::span<const std::int32_t> ids,
                std::span<const std::size_t> lengths, std::size_t only) {
  const int runs = only > 1 ? 41 : 9;
  float* vl = nullptr;
  if (hipMalloc(&vl, std::size_t{Engine::kMaxBatchRows} * kV * 4) != hipSuccess)
    return;
  const auto median = [&](const auto& prepare, const auto& run) {
    std::vector<double> ms;
    for (int i = 0; i < runs; ++i) {
      prepare();
      (void)hipStreamSynchronize(e.stream());
      const auto t0 = std::chrono::steady_clock::now();
      run();
      (void)hipStreamSynchronize(e.stream());
      ms.push_back(std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - t0)
                       .count());
    }
    std::sort(ms.begin(), ms.end());
    return ms[ms.size() / 2];
  };
  Prompts prompts(e, ids, lengths);
  for (std::size_t n = only > 1 ? lengths.size() : 1; n <= lengths.size();
       ++n) {
    const auto ss = prompts.Rewound(n);
    const auto& ptrs = ss;
    // Step 0 also runs the MTP row a verification needs.
    const std::vector<std::int32_t> last(n, ids[lengths[0] - 1]);
    const auto draft = [&](int step) {
      std::vector<Engine::DraftPick> picks(n);
      if (e.has_mtp())
        e.MtpDraftGreedyBatch(ptrs, last, step, picks.data());
    };
    std::vector<std::vector<std::int32_t>> tokens(n);
    const auto fill = [&](std::size_t rows) {
      for (std::size_t i = 0; i < n; ++i) {
        const auto at = ids.subspan(ss[i]->position() % (ids.size() - 8),
                                    rows / n + (i < rows % n ? 1 : 0));
        tokens[i].assign(at.begin(), at.end());
      }
      draft(0);
    };
    const auto pass = [&] {
      const std::vector<std::span<const std::int32_t>> spans(tokens.begin(),
                                                             tokens.end());
      std::size_t rows = 0;
      for (const auto& t : tokens)
        rows += t.size();
      std::vector<std::int32_t> best(rows);
      if (n == 1)
        e.Verify(*ptrs[0], spans[0], vl, 0.0F);
      else
        e.VerifyBatch(ptrs, spans, vl, 0.0F);
      e.ArgmaxHost(vl, static_cast<int>(rows), best.data());
      if (n == 1) {
        e.Accept(*ptrs[0], 1);
        return;
      }
      std::vector<Engine::Kept> kept;
      for (auto* s : ptrs)
        kept.push_back({s, 1});
      e.AcceptBatch(kept);
    };
    std::printf("sessions %zu:", n);
    const std::size_t most = std::min<std::size_t>(n * Engine::kMaxVerifyRows,
                                                   Engine::kMaxBatchRows);
    for (std::size_t rows = n; rows <= most; ++rows)
      if (only <= 1 || rows == only)
        std::printf(" %zu:%.2f", rows, median([&] { fill(rows); }, pass));
    fill(n);
    std::printf(" draft0:%.2f", median(pass, [&] { draft(0); }));
    std::printf(" draft1:%.2f", median([] {}, [&] { draft(1); }));
    std::printf("\n");
    std::fflush(stdout);
  }
  (void)hipFree(vl);
}

}  // namespace

int main(int argc, char** argv) {
  // Finished phases show in a log while the next ones run.
  (void)std::setvbuf(stdout, nullptr, _IOLBF, 0);
  std::string model, ids_path, mtp;
  std::size_t gen = 32;
  std::size_t costs = 0;
  int batch = Engine::kMaxDecodeBatch;
  // Nine of the sixteen start past the indexer's threshold.
  std::vector<std::size_t> lengths{300,  2040, 2047, 2100, 777,  3000,
                                   1500, 4096, 1100, 2600, 3500, 2900,
                                   1900, 2300, 3900, 2200};
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string a = argv[i], v = argv[i + 1];
    if (a == "--model") {
      model = v;
    } else if (a == "--mtp") {
      mtp = v;
    } else if (a == "--ids") {
      ids_path = v;
    } else if (a == "--gen") {
      gen = std::strtoull(v.c_str(), nullptr, 10);
    } else if (a == "--batch") {
      batch = std::atoi(v.c_str());
    } else if (a == "--costs") {
      costs = std::strtoull(v.c_str(), nullptr, 10);
    } else if (a == "--lengths") {
      lengths.clear();
      std::stringstream ss(v);
      for (std::string t; std::getline(ss, t, ',');)
        lengths.push_back(std::strtoull(t.c_str(), nullptr, 10));
    } else {
      std::fprintf(stderr, "unknown option %s\n", a.c_str());
      return 2;
    }
  }
  if (batch < 1 || batch > Engine::kMaxDecodeBatch ||
      static_cast<std::size_t>(batch) > lengths.size()) {
    std::fprintf(stderr, "--batch must be 1..%d and at most the lengths\n",
                 Engine::kMaxDecodeBatch);
    return 2;
  }
  lengths.resize(static_cast<std::size_t>(batch));
  std::vector<std::int32_t> ids;
  {
    std::ifstream g(ids_path, std::ios::binary);
    g.seekg(0, std::ios::end);
    ids.resize(static_cast<std::size_t>(g.tellg()) / 4);
    g.seekg(0);
    g.read(reinterpret_cast<char*>(ids.data()), ids.size() * 4);
  }
  const std::size_t longest = *std::max_element(lengths.begin(), lengths.end());
  if (longest > ids.size()) {
    std::fprintf(stderr, "ids hold %zu tokens, a prompt needs %zu\n",
                 ids.size(), longest);
    return 2;
  }
  std::string err;
  // The speculative phase advances up to kMaxVerifyRows a step; --costs one
  // token a pass.
  auto e = Engine::Load(
      model, longest + gen * (Engine::kMaxVerifyRows + 1) + 16, &err, mtp);
  if (!e) {
    std::fprintf(stderr, "load: %s\n", err.c_str());
    return 1;
  }
  const std::span<const std::int32_t> all_ids(ids);
  std::vector<float> host(kV);
  const auto b = static_cast<std::size_t>(batch);

  if (costs > 0) {
    PrintCosts(*e, all_ids, lengths, costs);
    return 0;
  }

  Prompts prompts(*e, all_ids, lengths);
  // One Decode per session and token.
  Trace serial(b), batched(b);
  // With MTP: each session's next draft after the last step, as bits.
  std::vector<std::uint64_t> serial_draft(b), batched_draft(b);
  const auto draft = [&](Session& s) -> std::uint64_t {
    if (!e->has_mtp())
      return 0;
    std::int32_t t = 0;
    e->ArgmaxHost(s.logits(), 1, &t);
    const auto pick = e->MtpDraftGreedy(s, t, 0);
    std::uint32_t bits = 0;
    std::memcpy(&bits, &pick.prob, sizeof bits);
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(pick.token))
            << 32) |
           bits;
  };
  std::vector<std::vector<std::int32_t>> toks(b);
  double serial_s = 0;
  {
    const auto ss = prompts.Rewound(b);
    for (std::size_t i = 0; i < b; ++i) {
      const auto t0 = std::chrono::steady_clock::now();
      for (std::size_t k = 0; k < gen; ++k) {
        serial[i].push_back(HashLogits(*e, *ss[i], host));
        std::int32_t t = 0;
        e->ArgmaxHost(ss[i]->logits(), 1, &t);
        toks[i].push_back(t);
        const std::int32_t one[1] = {t};
        e->Decode(*ss[i], one, nullptr);
      }
      (void)hipStreamSynchronize(e->stream());
      serial_s +=
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
              .count();
      serial_draft[i] = draft(*ss[i]);
    }
  }
  // One DecodeBatch of all sessions per step.
  double batch_s = 0;
  bool same_tokens = true;
  {
    const auto ss = prompts.Rewound(b);
    const auto& ptrs = ss;
    std::vector<std::int32_t> step(b);
    for (std::size_t k = 0; k < gen; ++k) {
      for (std::size_t i = 0; i < b; ++i) {
        batched[i].push_back(HashLogits(*e, *ss[i], host));
        e->ArgmaxHost(ss[i]->logits(), 1, &step[i]);
        same_tokens = same_tokens && step[i] == toks[i][k];
      }
      const auto t0 = std::chrono::steady_clock::now();
      e->DecodeBatch(ptrs, step);
      (void)hipStreamSynchronize(e->stream());
      batch_s +=
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
              .count();
    }
    for (std::size_t i = 0; i < b; ++i)
      batched_draft[i] = draft(*ss[i]);
  }
  // The same batched steps with greedy-screened logits: the same tokens (and
  // MTP drafts), with the output head read through its Q4 screen.
  double screened_s = 0;
  bool screened_same = true;
  {
    const auto ss = prompts.Rewound(b);
    const auto& ptrs = ss;
    std::vector<std::int32_t> step(b);
    for (std::size_t k = 0; k < gen; ++k) {
      for (std::size_t i = 0; i < b; ++i) {
        e->ArgmaxHost(ss[i]->logits(), 1, &step[i]);
        screened_same = screened_same && step[i] == toks[i][k];
      }
      const auto t0 = std::chrono::steady_clock::now();
      e->DecodeBatch(ptrs, step, 0.0F);
      (void)hipStreamSynchronize(e->stream());
      screened_s +=
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
              .count();
    }
    for (std::size_t i = 0; i < b; ++i)
      screened_same = screened_same && draft(*ss[i]) == serial_draft[i];
  }
  std::size_t mismatches = 0;
  for (std::size_t i = 0; i < b; ++i) {
    std::size_t first = gen;
    for (std::size_t k = 0; k < gen; ++k)
      if (serial[i][k] != batched[i][k]) {
        first = std::min(first, k);
        ++mismatches;
      }
    if (serial_draft[i] != batched_draft[i])
      ++mismatches;
    std::printf(
        "session %zu (prompt %zu): %s%s", i, lengths[i],
        first == gen ? "identical" : "DIFFERS",
        serial_draft[i] != batched_draft[i] ? ", MTP draft DIFFERS" : "");
    if (first != gen)
      std::printf(" from step %zu", first);
    std::printf("\n");
  }
  const double n = static_cast<double>(b * gen);
  std::printf("serial %.1f tok/s, batched %.1f tok/s aggregate (x%.2f)\n",
              n / serial_s, n / batch_s, serial_s / batch_s);
  std::printf("screened batched %.1f tok/s aggregate, tokens == serial: %s\n",
              n / screened_s, screened_same ? "yes" : "NO");
  if (!screened_same)
    ++mismatches;
  if (e->has_mtp()) {
    const std::size_t vb = std::min<std::size_t>(
        b, static_cast<std::size_t>(Engine::kMaxVerifyBatch));
    const std::vector<std::size_t> vlen(
        lengths.begin(), lengths.begin() + static_cast<long>(vb));
    float* vl = nullptr;
    if (hipMalloc(&vl, std::size_t{Engine::kMaxBatchRows} * kV * 4) !=
        hipSuccess)
      return 1;
    struct Spec {
      std::vector<std::int32_t> tokens;
      std::vector<std::uint64_t> hashes;  // frontier logits after each step
      std::vector<std::int32_t> drafted;  // every step's rows, drafts too
      std::size_t tokens_out = 0;
    };
    // The runner's drafting: greedy, depth kDraftDepth, gated.
    const auto drafts = [&](Session& s) {
      std::int32_t t = 0;
      e->ArgmaxHost(s.logits(), 1, &t);
      std::vector<std::int32_t> rows{t};
      // As the runner: every session's rows fit one pass of kMaxBatchRows.
      const int depth =
          std::min<int>(Engine::kDraftDepth,
                        Engine::kMaxBatchRows / static_cast<int>(vb) - 1);
      for (int d = 0; d < depth; ++d) {
        const auto pick = e->MtpDraftGreedy(s, rows.back(), d);
        rows.push_back(pick.token);
        if (pick.prob < Engine::kDraftGate)
          break;
      }
      return rows;
    };
    // The same drafting for every session at once (MtpDraftGreedyBatch):
    // each session's rows must be the ones drafts() gives it.
    const auto drafts_batch = [&](std::span<Session* const> ss) {
      std::vector<std::vector<std::int32_t>> rows(ss.size());
      for (std::size_t i = 0; i < ss.size(); ++i) {
        std::int32_t t = 0;
        e->ArgmaxHost(ss[i]->logits(), 1, &t);
        rows[i].push_back(t);
      }
      const int depth =
          std::min<int>(Engine::kDraftDepth,
                        Engine::kMaxBatchRows / static_cast<int>(vb) - 1);
      std::vector<std::size_t> live(ss.size());
      for (std::size_t i = 0; i < ss.size(); ++i)
        live[i] = i;
      for (int d = 0; d < depth && !live.empty(); ++d) {
        std::vector<Session*> act;
        std::vector<std::int32_t> last;
        for (const std::size_t i : live) {
          act.push_back(ss[i]);
          last.push_back(rows[i].back());
        }
        std::vector<Engine::DraftPick> picks(act.size());
        e->MtpDraftGreedyBatch(act, last, d, picks.data());
        std::vector<std::size_t> next;
        for (std::size_t j = 0; j < live.size(); ++j) {
          rows[live[j]].push_back(picks[j].token);
          if (picks[j].prob >= Engine::kDraftGate)
            next.push_back(live[j]);
        }
        live = std::move(next);
      }
      return rows;
    };
    const auto keep_of = [&](const std::vector<std::int32_t>& rows,
                             const std::int32_t* best) {
      int keep = 1;
      while (keep < static_cast<int>(rows.size()) &&
             best[keep - 1] == rows[keep])
        ++keep;
      return keep;
    };
    const auto frontier = [&](Session& s, const float* row) {
      (void)hipMemcpy(s.logits(), row, kV * 4, hipMemcpyDeviceToDevice);
      return HashLogits(*e, s, host);
    };
    std::vector<Spec> one(vb), all(vb);
    double one_s = 0, all_s = 0;
    {
      const auto ss = prompts.Rewound(vb);
      for (std::size_t i = 0; i < vb; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        for (std::size_t k = 0; k < gen; ++k) {
          const auto rows = drafts(*ss[i]);
          one[i].drafted.insert(one[i].drafted.end(), rows.begin(), rows.end());
          e->Verify(*ss[i], rows, vl);
          std::int32_t best[Engine::kMaxVerifyRows];
          e->ArgmaxHost(vl, static_cast<int>(rows.size()), best);
          const int keep = keep_of(rows, best);
          e->Accept(*ss[i], keep);
          one[i].tokens.insert(one[i].tokens.end(), rows.begin(),
                               rows.begin() + keep);
          one[i].hashes.push_back(
              frontier(*ss[i], vl + static_cast<std::size_t>(keep - 1) * kV));
        }
        one_s +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
                .count();
      }
    }
    {
      const auto ss = prompts.Rewound(vb);
      const auto& ptrs = ss;
      const auto t0 = std::chrono::steady_clock::now();
      for (std::size_t k = 0; k < gen; ++k) {
        const auto rows = drafts_batch(ptrs);
        std::vector<std::span<const std::int32_t>> spans;
        for (std::size_t i = 0; i < vb; ++i)
          all[i].drafted.insert(all[i].drafted.end(), rows[i].begin(),
                                rows[i].end());
        std::size_t total = 0;
        for (auto& r : rows) {
          spans.emplace_back(r);
          total += r.size();
        }
        e->VerifyBatch(ptrs, spans, vl);
        std::vector<std::int32_t> best(total);
        e->ArgmaxHost(vl, static_cast<int>(total), best.data());
        std::vector<int> keeps;
        std::size_t row0 = 0;
        for (auto& r : rows) {
          keeps.push_back(keep_of(r, best.data() + row0));
          row0 += r.size();
        }
        // Accepted last session first: the order must not matter.
        for (std::size_t i = vb; i-- > 0;)
          e->Accept(*ptrs[i], keeps[i]);
        row0 = 0;
        for (std::size_t i = 0; i < vb; ++i) {
          all[i].tokens.insert(all[i].tokens.end(), rows[i].begin(),
                               rows[i].begin() + keeps[i]);
          all[i].hashes.push_back(frontier(
              *ptrs[i],
              vl + (row0 + static_cast<std::size_t>(keeps[i] - 1)) * kV));
          row0 += rows[i].size();
        }
      }
      all_s =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
              .count();
    }
    std::size_t out = 0;
    bool same_drafts = true;
    for (std::size_t i = 0; i < vb; ++i) {
      const bool same =
          one[i].tokens == all[i].tokens && one[i].hashes == all[i].hashes;
      if (!same)
        ++mismatches;
      same_drafts = same_drafts && one[i].drafted == all[i].drafted;
      out += one[i].tokens.size();
      std::printf("spec session %zu (prompt %zu): %zu tokens, %s\n", i, vlen[i],
                  one[i].tokens.size(), same ? "identical" : "DIFFERS");
    }
    std::printf(
        "spec: one Verify per session %.1f tok/s, VerifyBatch %.1f tok/s "
        "aggregate (x%.2f)\n",
        static_cast<double>(out) / one_s, static_cast<double>(out) / all_s,
        one_s / all_s);
    std::printf("spec: batched drafts == per-session drafts: %s\n",
                same_drafts ? "yes" : "NO");
    if (!same_drafts)
      ++mismatches;
    // MtpDraftLanes against the single-session steps: greedy and top-k
    // sessions mixed, step d drafting only sessions i with d <= i % 3, in
    // reverse order on odd steps.
    {
      constexpr int kTop = 32;
      constexpr int kSteps = 3;
      struct Draws {
        std::vector<std::int32_t> ids;
        std::vector<float> vals;
      };
      const auto chain_steps = [](std::size_t i) {
        return static_cast<int>(i % kSteps) + 1;
      };
      std::vector<Draws> ref(vb), got(vb);
      std::vector<std::int32_t> next(vb);
      {
        const auto ss = prompts.Rewound(vb);
        for (std::size_t i = 0; i < vb; ++i) {
          std::int32_t t = 0;
          e->ArgmaxHost(ss[i]->logits(), 1, &t);
          for (int d = 0; d < chain_steps(i); ++d) {
            if (i % 2 == 1) {
              std::int32_t ids[kTop];
              float vals[kTop];
              e->MtpDraftTop(*ss[i], t, d, kTop, ids, vals);
              ref[i].ids.insert(ref[i].ids.end(), ids, ids + kTop);
              ref[i].vals.insert(ref[i].vals.end(), vals, vals + kTop);
              t = ids[0];
            } else {
              const auto pick = e->MtpDraftGreedy(*ss[i], t, d);
              ref[i].ids.push_back(pick.token);
              ref[i].vals.push_back(pick.prob);
              t = pick.token;
            }
          }
        }
      }
      {
        const auto ss = prompts.Rewound(vb);
        for (std::size_t i = 0; i < vb; ++i)
          e->ArgmaxHost(ss[i]->logits(), 1, &next[i]);
        for (int d = 0; d < kSteps; ++d) {
          std::vector<std::size_t> lanes;
          for (std::size_t i = 0; i < vb; ++i)
            if (d < chain_steps(i))
              lanes.push_back(i);
          if (lanes.empty())
            break;
          if (d % 2 == 1)
            std::reverse(lanes.begin(), lanes.end());
          std::vector<Session*> act;
          std::vector<std::int32_t> toks;
          std::vector<int> top_k;
          for (const std::size_t i : lanes) {
            act.push_back(ss[i]);
            toks.push_back(next[i]);
            top_k.push_back(i % 2 == 1 ? kTop : 0);
          }
          std::vector<Engine::DraftPick> picks(act.size());
          std::vector<std::int32_t> ids(act.size() * Engine::kMaxDraftTop);
          std::vector<float> vals(act.size() * Engine::kMaxDraftTop);
          e->MtpDraftLanes(act, toks, d, top_k, picks.data(), ids.data(),
                           vals.data());
          for (std::size_t j = 0; j < lanes.size(); ++j) {
            const std::size_t i = lanes[j];
            if (i % 2 == 1) {
              const std::size_t o = j * Engine::kMaxDraftTop;
              got[i].ids.insert(got[i].ids.end(), ids.begin() + o,
                                ids.begin() + o + kTop);
              got[i].vals.insert(got[i].vals.end(), vals.begin() + o,
                                 vals.begin() + o + kTop);
              next[i] = ids[o];
            } else {
              got[i].ids.push_back(picks[j].token);
              got[i].vals.push_back(picks[j].prob);
              next[i] = picks[j].token;
            }
          }
        }
      }
      bool same_lanes = true;
      for (std::size_t i = 0; i < vb; ++i)
        same_lanes = same_lanes && ref[i].ids == got[i].ids &&
                     ref[i].vals.size() == got[i].vals.size() &&
                     std::memcmp(ref[i].vals.data(), got[i].vals.data(),
                                 ref[i].vals.size() * sizeof(float)) == 0;
      std::printf(
          "draft lanes (greedy and top %d, %d steps) == per session: "
          "%s\n",
          kTop, kSteps, same_lanes ? "yes" : "NO");
      if (!same_lanes)
        ++mismatches;
    }
    // Coupled sampling: per-session one-token decoding against batched
    // coupled speculative steps.
    {
      CoupledPicker pk;
      std::vector<CoupledSampling> cs;
      for (std::size_t i = 0; i < vb; ++i)
        cs.push_back(i % 2 == 0 ? MakeCoupledSampling(11 + i, 1.0f, 0.005f, kV)
                                : MakeCoupledSampling(11 + i, 0.7f, 0.05f, kV));
      const auto pick1 = [&](Session& s, const CoupledSampling& c) {
        const auto pos = static_cast<std::uint32_t>(s.position());
        std::int32_t id = -1;
        pk.Pick(e->stream(), s.logits(), 1, &pos, c, &id);
        return id;
      };
      std::vector<std::vector<std::int32_t>> ar(vb), sp(vb);
      double ar_s = 0, sp_s = 0;
      {
        const auto ss = prompts.Rewound(vb);
        const auto t0 = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < vb; ++i)
          while (ar[i].size() < gen) {
            const std::int32_t t = pick1(*ss[i], cs[i]);
            ar[i].push_back(t);
            const std::int32_t one_id[1] = {t};
            e->Decode(*ss[i], one_id, nullptr, cs[i].screen);
          }
        (void)hipStreamSynchronize(e->stream());
        ar_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
                .count();
      }
      std::size_t steps = 0;
      {
        const auto ss = prompts.Rewound(vb);
        const auto& ptrs = ss;
        std::vector<std::int32_t> cur(vb);
        for (std::size_t i = 0; i < vb; ++i)
          cur[i] = pick1(*ss[i], cs[i]);
        const int depth =
            std::min<int>(Engine::kDraftDepth,
                          Engine::kMaxBatchRows / static_cast<int>(vb) - 1);
        const auto t0 = std::chrono::steady_clock::now();
        while (std::any_of(sp.begin(), sp.end(),
                           [&](const auto& v) { return v.size() < gen; })) {
          std::vector<std::vector<std::int32_t>> rows(vb);
          std::vector<std::uint32_t> pos0(vb);
          for (std::size_t i = 0; i < vb; ++i) {
            rows[i].push_back(cur[i]);
            pos0[i] = static_cast<std::uint32_t>(ptrs[i]->position());
          }
          std::vector<std::size_t> live(vb);
          for (std::size_t i = 0; i < vb; ++i)
            live[i] = i;
          for (int d = 0; d < depth && !live.empty(); ++d) {
            std::vector<Session*> act;
            std::vector<std::int32_t> last;
            std::vector<int> top_k;
            for (const std::size_t i : live) {
              act.push_back(ptrs[i]);
              last.push_back(rows[i].back());
              top_k.push_back(kCoupledDraftTop);
            }
            std::vector<Engine::DraftPick> picks(act.size());
            std::vector<std::int32_t> ids(act.size() * Engine::kMaxDraftTop);
            std::vector<float> vals(act.size() * Engine::kMaxDraftTop);
            e->MtpDraftLanes(act, last, d, top_k, picks.data(), ids.data(),
                             vals.data());
            std::vector<std::size_t> next;
            for (std::size_t j = 0; j < live.size(); ++j) {
              const std::size_t i = live[j];
              const auto c = CoupledDraftPick(
                  ids.data() + j * Engine::kMaxDraftTop,
                  vals.data() + j * Engine::kMaxDraftTop, kCoupledDraftTop,
                  pos0[i] + 1 + static_cast<std::uint32_t>(d), cs[i]);
              if (c.best < 0)
                continue;
              rows[i].push_back(c.best);
              if (c.p_best >= Engine::kDraftGate)
                next.push_back(i);
            }
            live = std::move(next);
          }
          std::vector<std::span<const std::int32_t>> spans;
          std::optional<float> screen = 0.0f;
          for (std::size_t i = 0; i < vb; ++i) {
            spans.emplace_back(rows[i]);
            screen =
                screen && cs[i].screen
                    ? std::optional<float>(std::min(*screen, *cs[i].screen))
                    : std::nullopt;
          }
          e->VerifyBatch(ptrs, spans, vl, screen);
          std::size_t row0 = 0;
          std::vector<int> keeps(vb);
          for (std::size_t i = 0; i < vb; ++i) {
            std::uint32_t pos[Engine::kMaxVerifyRows];
            for (std::size_t r = 0; r < rows[i].size(); ++r)
              pos[r] = pos0[i] + 1 + static_cast<std::uint32_t>(r);
            std::int32_t best[Engine::kMaxVerifyRows];
            pk.Pick(e->stream(), vl + row0 * kV,
                    static_cast<int>(rows[i].size()), pos, cs[i], best);
            keeps[i] = keep_of(rows[i], best);
            sp[i].insert(sp[i].end(), rows[i].begin(),
                         rows[i].begin() + keeps[i]);
            cur[i] = best[keeps[i] - 1];
            row0 += rows[i].size();
          }
          // All in one call, as the runner (the greedy phase: one by one).
          std::vector<Engine::Kept> kept;
          for (std::size_t i = vb; i-- > 0;)
            kept.push_back({ptrs[i], keeps[i]});
          e->AcceptBatch(kept);
          ++steps;
        }
        (void)hipStreamSynchronize(e->stream());
        sp_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
                .count();
      }
      bool same = true;
      std::size_t out = 0;
      for (std::size_t i = 0; i < vb; ++i) {
        sp[i].resize(gen);
        same = same && sp[i] == ar[i];
        out += gen;
      }
      std::printf(
          "coupled: one-token decoding %.1f tok/s, VerifyBatch %.1f tok/s "
          "aggregate (%.2f tokens/step a session), batched == serial: %s\n",
          static_cast<double>(out) / ar_s, static_cast<double>(out) / sp_s,
          static_cast<double>(out) / static_cast<double>(steps * vb),
          same ? "yes" : "NO");
      if (!same)
        ++mismatches;
    }
    (void)hipFree(vl);
  }
  const bool ok = mismatches == 0 && same_tokens;
  std::printf("batched == serial: %s\n", ok ? "yes" : "NO");
  return ok ? 0 : 1;
}
