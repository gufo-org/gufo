// GPU check of verification rollback: every way a session can leave a
// Verify, against one-token decoding, bit for bit.
//
//   nemochonk_nano_rollback_check --model GGUF --ids IDS [--mtp MTP_GGUF]
//                                 [--prompt N] [--steps S] [--seed X]
//                                 [--expert-cache-bytes N]
//
// The reference decodes the tokens after the prompt one at a time (two spans
// of them as prompt passes) and records the logits and the recurrent state
// at every position. A Verify of the same tokens may keep any prefix, or a
// branch of a tree, and must leave exactly that state, whether something
// reads it (the kept rows are settled) or the next pass starts from it (the
// pass applies them). Covered:
// 1. Every (rows, keep) of a chain (for the widths only a copy has, some) and
//    every (tree mode, accepted row), each followed by a state read, by a
//    one-token Decode, and by each width of Verify.
// 2. `--steps` random steps over several sessions: Verify, trees, Decode of
//    1..3 rows, DecodeBatch, VerifyBatch with mixed rows and keeps, state
//    reads, prompt passes on both sides of a verification, verifications
//    abandoned before their Accept, and sessions destroyed with kept rows
//    pending.
// 3. Every width of a chain at each of the first positions, and accepted
//    tree branches from each of three offsets.
// Without --prompt the check runs from each of kPrompts: its tokens then
// cross position 256 and 2,048 (where the indexer starts to select keys) and
// run past both.
// --expert-cache-bytes streams the routed experts through a cache of N bytes.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <gufo/ext/experimental/expert_stream.hpp>
#include <iterator>
#include <map>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "src/models/nemochonk_nano/nemochonk_engine.hpp"
#include "src/models/nemochonk_nano/nemochonk_state_layout.hpp"

namespace {

using namespace gufo::models::nemochonk;
constexpr std::size_t kV = Config::kVocab;

std::uint64_t Hash(const void* p, std::size_t bytes) {
  const auto* w = static_cast<const std::uint64_t*>(p);
  std::uint64_t h = 1469598103934665603ull;
  for (std::size_t i = 0; i < bytes / 8; ++i)
    h = (h ^ w[i]) * 0x9E3779B97F4A7C15ull, h ^= h >> 32;
  return h;
}

struct Check {
  Engine& e;
  const std::vector<std::int32_t>& ids;
  std::size_t prompt;
  StateLayout layout;
  std::vector<std::uint64_t> state;   // [offset] before the token there
  std::vector<std::uint64_t> logits;  // [offset] after the token there
  float* rows_dev{};
  std::vector<float> host;
  std::vector<std::uint64_t> buf;
  long bad = 0;
  std::map<std::string, long> count;

  // Prompt passes inside the reference: [first, end) offsets.
  static constexpr std::size_t kSpans[2][2] = {{150, 157}, {260, 300}};
  static constexpr std::size_t kLength = 420;
  static constexpr std::size_t kSpare = 16;

  [[nodiscard]] std::size_t Boundary(std::size_t at) const {
    for (const auto& s : kSpans)
      if (at <= s[0])
        return s[0];
    return kLength;
  }
  [[nodiscard]] std::span<const std::int32_t> Tokens(std::size_t at,
                                                     std::size_t n) const {
    return std::span(ids).subspan(prompt + at, n);
  }
  std::uint64_t State(const Session& s) {
    // As the cache adapter: what the engine queued first.
    (void)hipStreamSynchronize(e.stream());
    std::uint64_t h = 0;
    for (const auto& c : layout.components()) {
      if (c.part != Part::kGdpState && c.part != Part::kGdpConv)
        continue;
      const std::size_t n = c.descriptor.state_bytes;
      buf.resize((n + 7) / 8);
      SessionStateAccess::PrivateOut(
          s, c, 0, n, reinterpret_cast<std::byte*>(buf.data()), nullptr);
      h = (h ^ Hash(buf.data(), n)) * 1099511628211ull;
    }
    return h;
  }
  std::vector<std::uint64_t> Rows(const float* dev, std::size_t rows) {
    (void)hipStreamSynchronize(e.stream());
    host.resize(kV * Engine::kMaxBatchRows);
    (void)hipMemcpy(host.data(), dev, rows * kV * 4, hipMemcpyDeviceToHost);
    std::vector<std::uint64_t> out;
    for (std::size_t r = 0; r < rows; ++r)
      out.push_back(Hash(host.data() + r * kV, kV * 4));
    return out;
  }
  void Expect(bool ok, const std::string& what, std::size_t at) {
    if (!ok && ++bad <= 20)
      std::printf("DIFF %s at offset %zu\n", what.c_str(), at);
  }
  std::unique_ptr<Session> Fresh() {
    auto s = e.NewSession();
    e.Prefill(*s, std::span(ids).first(prompt), true);
    return s;
  }
  [[nodiscard]] std::size_t At(const Session& s) const {
    return s.position() - prompt;
  }
  void Reference() {
    auto s = Fresh();
    state.resize(kLength + 1);
    logits.resize(kLength);
    while (At(*s) < kLength) {
      const std::size_t at = At(*s);
      state[at] = State(*s);
      if (Span(*s))
        logits[At(*s) - 1] = Rows(s->logits(), 1)[0];
      else
        Decode(*s, 1, true);
    }
    state[kLength] = State(*s);
  }
  /// The prompt pass that starts here, if any.
  bool Span(Session& s) {
    const std::size_t at = At(s);
    for (const auto& sp : kSpans)
      if (at == sp[0]) {
        e.Prefill(s, Tokens(at, sp[1] - sp[0]), true);
        ++count["prompt pass"];
        return true;
      }
    return false;
  }
  void Decode(Session& s, int n, bool record = false) {
    const std::size_t at = At(s);
    e.Decode(s, Tokens(at, n), rows_dev);
    const auto h = Rows(rows_dev, n);
    for (int i = 0; i < n; ++i) {
      if (record)
        logits[at + i] = h[i];
      else
        Expect(h[i] == logits[at + i], "decode logits", at + i);
    }
    ++count["decode of " + std::to_string(n)];
  }
  void Read(const Session& s, const std::string& what) {
    Expect(State(s) == state[At(s)], "state after " + what, At(s));
    ++count["state read"];
  }
  void Verify(Session& s, int rows, int keep, bool all = false) {
    const std::size_t at = At(s);
    e.Verify(s, Tokens(at, rows), rows_dev);
    const auto h = Rows(rows_dev, rows);
    for (int i = 0; i < (all ? rows : keep); ++i)
      Expect(h[i] == logits[at + i],
             "verify " + std::to_string(rows) + " logits", at + i);
    e.Accept(s, keep);
    ++count["verify " + std::to_string(rows) + " keep " + std::to_string(keep)];
  }
  /// mode 1: [a, x, x, b]; mode 2: [a, b, x, c]; or a chain's prefix.
  void Tree(Session& s, int mode, int row) {
    const std::size_t at = At(s);
    const auto t = Tokens(at, 4);
    std::vector<std::int32_t> v(t.begin(), t.end());
    int keep = row + 1;
    if (row == 3) {
      keep = mode + 1;
      v[3] = t[mode];
      for (int i = mode; i < 3; ++i)
        v[i] = ids[7 + i];
    }
    e.Verify(s, v, rows_dev, {}, mode);
    const auto h = Rows(rows_dev, 4);
    const std::string what = "tree " + std::to_string(mode) + " row ";
    for (int i = 0; i < keep; ++i) {
      const int r = row == 3 && i == mode ? 3 : i;
      Expect(h[r] == logits[at + i], what + std::to_string(r) + " logits",
             at + i);
    }
    e.AcceptTree(s, row);
    ++count[what + std::to_string(row)];
  }
};

constexpr std::size_t kPrompts[] = {32, 240, 2030, 2100};

long Run(Engine* e, const std::vector<std::int32_t>& ids, std::size_t prompt,
         int steps, unsigned seed);

}  // namespace

int main(int argc, char** argv) {
  std::string model, mtp, ids_path;
  std::vector<std::size_t> prompts(std::begin(kPrompts), std::end(kPrompts));
  ExpertStreaming streaming;
  int steps = 400;
  unsigned seed = 1;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string a = argv[i], v = argv[i + 1];
    if (a == "--model") {
      model = v;
    } else if (a == "--mtp") {
      mtp = v;
    } else if (a == "--ids") {
      ids_path = v;
    } else if (a == "--prompt") {
      prompts = {std::strtoull(v.c_str(), nullptr, 10)};
    } else if (a == "--steps") {
      steps = std::atoi(v.c_str());
    } else if (a == "--seed") {
      seed = static_cast<unsigned>(std::strtoul(v.c_str(), nullptr, 10));
    } else if (a == "--expert-cache-bytes") {
      streaming.stream = true;
      streaming.cache_bytes = std::strtoull(v.c_str(), nullptr, 10);
    } else {
      std::fprintf(stderr, "unknown option %s\n", a.c_str());
      return 2;
    }
  }
  std::vector<std::int32_t> ids;
  {
    std::ifstream g(ids_path, std::ios::binary | std::ios::ate);
    if (!g) {
      std::fprintf(stderr, "cannot read %s\n", ids_path.c_str());
      return 2;
    }
    ids.resize(static_cast<std::size_t>(g.tellg()) / 4);
    g.seekg(0);
    g.read(reinterpret_cast<char*>(ids.data()),
           static_cast<std::streamsize>(ids.size() * 4));
  }
  const auto [least, prompt] = std::ranges::minmax(prompts);
  if (least < 1 || ids.size() < prompt + Check::kLength + Check::kSpare) {
    std::fprintf(stderr, "ids hold %zu tokens, the check needs %zu\n",
                 ids.size(), prompt + Check::kLength + Check::kSpare);
    return 2;
  }
  std::string err;
  auto e = Engine::Load(model, prompt + Check::kLength + 64, &err, mtp, {},
                        streaming);
  if (!e) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 1;
  }
  // Without serving nothing else fills the cache, and every use would miss.
  if (auto* store = e->expert_store();
      store && !gufo::expert_stream::FitAvailable(
                   store, store->AvailableBytes(), std::uint64_t{4} << 30)) {
    std::fprintf(stderr, "cannot fill the expert cache\n");
    return 1;
  }
  long bad = 0;
  for (const std::size_t p : prompts)
    bad += Run(e.get(), ids, p, steps, seed);
  std::printf("rollback == one-token decoding: %s (%ld differences)\n",
              bad == 0 ? "yes" : "NO", bad);
  return bad == 0 ? 0 : 1;
}

namespace {

long Run(Engine* e, const std::vector<std::int32_t>& ids, std::size_t prompt,
         int steps, unsigned seed) {
  std::printf("prompt of %zu tokens\n", prompt);
  Check c{*e, ids, prompt,  StateLayout(e->config(), e->has_mtp()),
          {}, {},  nullptr, {},
          {}, 0,   {}};
  if (hipMalloc(&c.rows_dev, kV * 4 * Engine::kMaxBatchRows) != hipSuccess) {
    std::fprintf(stderr, "no device memory for the logits\n");
    return 1;
  }
  c.Reference();

  // 1. Every outcome of a verification, then every kind of next step.
  {
    auto s = c.Fresh();
    const auto room = [&](std::size_t n) {
      while (c.Boundary(c.At(*s)) - c.At(*s) < n)
        if (c.At(*s) + n > Check::kLength)
          s = c.Fresh();
        else if (!c.Span(*s))
          c.Decode(*s, 1);
    };
    int width = 1;
    const auto outcome = [&](auto&& run, const std::string& what,
                             std::size_t kept = Engine::kMaxVerifyRows) {
      room(kept);
      run();
      c.Read(*s, what);
      room(kept);
      run();
      room(1);
      c.Decode(*s, 1);
      room(kept);
      run();
      room(Engine::kMaxVerifyRows);
      c.Verify(*s, width, 1);
      width = width % Engine::kMaxVerifyRows + 1;
      c.Read(*s, what + " and a verify");
    };
    for (int rows = 1; rows <= Engine::kMaxVerifyRows; ++rows)
      for (int keep = 1; keep <= rows; ++keep)
        outcome(
            [&] { c.Verify(*s, rows, keep); },
            "verify " + std::to_string(rows) + " keep " + std::to_string(keep));
    // Copies: wider than any other verification, a session alone.
    for (const int rows : {9, 12, Engine::kMaxCopyRows})
      for (const int keep : {1, 8, 9, rows})
        outcome(
            [&] { c.Verify(*s, rows, keep); },
            "verify " + std::to_string(rows) + " keep " + std::to_string(keep),
            static_cast<std::size_t>(keep));
    for (int mode = 1; mode <= 2; ++mode)
      for (int row = 0; row < 4; ++row)
        outcome([&] { c.Tree(*s, mode, row); },
                "tree " + std::to_string(mode) + " row " + std::to_string(row));
  }
  std::printf("single steps: %s\n", c.bad == 0 ? "yes" : "NO");

  // 3. Every width at each position in turn, all its rows compared.
  for (int rows = 1; rows <= Engine::kMaxCopyRows;
       rows += rows < Engine::kMaxVerifyRows ? 1 : 4) {
    auto s = c.Fresh();
    while (c.At(*s) < 24)
      c.Verify(*s, rows, 1, true);
    c.Read(*s, "verify " + std::to_string(rows) + " at each position");
  }
  for (int mode = 1; mode <= 2; ++mode)
    for (int from = 0; from < 3; ++from) {
      auto s = c.Fresh();
      for (int i = 0; i < from; ++i)
        c.Decode(*s, 1);
      while (c.At(*s) < 24)
        c.Tree(*s, mode, 3);
      c.Read(*s, "tree branches of mode " + std::to_string(mode));
    }

  // 2. Random steps of several sessions.
  std::mt19937 rng(seed);
  const auto pick = [&](int n) {
    return static_cast<int>(rng() % static_cast<unsigned>(n));
  };
  std::vector<std::unique_ptr<Session>> ss;
  for (int i = 0; i < 4; ++i)
    ss.push_back(c.Fresh());
  for (int step = 0; step < steps; ++step) {
    for (auto& s : ss) {
      while (c.Span(*s)) {
      }
      if (c.At(*s) + Check::kSpare > Check::kLength)
        s = c.Fresh();
    }
    Session& s = *ss[static_cast<std::size_t>(pick(4))];
    const std::size_t left = c.Boundary(c.At(s)) - c.At(s);
    const int op = pick(21);
    if (op < 9) {
      const int rows =
          1 + pick(op < 2 ? Engine::kMaxCopyRows : Engine::kMaxVerifyRows);
      const int most = static_cast<int>(std::min<std::size_t>(left, rows));
      c.Verify(s, rows, 1 + pick(most));
    } else if (op < 12) {
      const int mode = 1 + pick(2);
      int row = pick(4);
      while (static_cast<std::size_t>(row == 3 ? mode + 1 : row + 1) > left)
        row = 0;
      c.Tree(s, mode, row);
    } else if (op < 14) {
      c.Decode(s, 1 + pick(static_cast<int>(std::min<std::size_t>(left, 3))));
    } else if (op < 16) {
      // Two to four sessions, up to 16 rows in all.
      std::shuffle(ss.begin(), ss.end(), rng);
      const int n = 2 + pick(3);
      std::vector<Session*> ptrs;
      std::vector<std::span<const std::int32_t>> toks;
      std::vector<int> keeps;
      std::size_t total = 0;
      for (int i = 0; i < n; ++i) {
        const int rows = 1 + pick(16 / n > 8 ? 8 : 16 / n);
        Session& x = *ss[static_cast<std::size_t>(i)];
        const std::size_t l = c.Boundary(c.At(x)) - c.At(x);
        ptrs.push_back(&x);
        toks.push_back(c.Tokens(c.At(x), static_cast<std::size_t>(rows)));
        keeps.push_back(1 +
                        pick(static_cast<int>(std::min<std::size_t>(l, rows))));
        total += static_cast<std::size_t>(rows);
      }
      e->VerifyBatch(ptrs, toks, c.rows_dev);
      const auto h = c.Rows(c.rows_dev, total);
      std::size_t r0 = 0;
      for (int i = 0; i < n; ++i) {
        const std::size_t at = c.At(*ptrs[i]);
        for (int r = 0; r < keeps[i]; ++r)
          c.Expect(h[r0 + r] == c.logits[at + r], "batched verify logits",
                   at + r);
        r0 += toks[i].size();
      }
      for (int i = n - 1; i >= 0; --i)
        e->Accept(*ptrs[i], keeps[i]);
      ++c.count["verify batch of " + std::to_string(n)];
      if (pick(2) == 0)
        for (Session* x : ptrs)
          c.Read(*x, "a batched verify");
    } else if (op < 17) {
      std::vector<Session*> ptrs;
      std::vector<std::int32_t> toks;
      for (auto& x : ss) {
        ptrs.push_back(x.get());
        toks.push_back(c.Tokens(c.At(*x), 1)[0]);
      }
      e->DecodeBatch(ptrs, toks);
      for (Session* x : ptrs)
        c.Expect(c.Rows(x->logits(), 1)[0] == c.logits[c.At(*x) - 1],
                 "batched decode logits", c.At(*x) - 1);
      ++c.count["decode batch"];
    } else if (op < 19) {
      c.Read(s, "random steps");
    } else if (op < 20) {
      // A verification of one or two sessions given up before its Accept:
      // those sessions are discarded, the others keep their pending rows.
      std::shuffle(ss.begin(), ss.end(), rng);
      const std::size_t n = 1 + static_cast<std::size_t>(pick(2));
      if (n == 1) {
        e->Verify(*ss[0], c.Tokens(c.At(*ss[0]), 4), c.rows_dev);
      } else {
        const std::array<Session*, 2> ptrs = {ss[0].get(), ss[1].get()};
        const std::array<std::span<const std::int32_t>, 2> toks = {
            c.Tokens(c.At(*ss[0]), 4), c.Tokens(c.At(*ss[1]), 4)};
        e->VerifyBatch(ptrs, toks, c.rows_dev);
      }
      e->AbandonVerify();
      for (std::size_t i = 0; i < n; ++i)
        ss[i] = c.Fresh();
      if (pick(2) == 0)
        for (auto& x : ss)
          c.Read(*x, "an abandoned verify");
      ++c.count["verify abandoned"];
    } else {
      // Destroyed, often with kept rows pending.
      ss[static_cast<std::size_t>(pick(4))] = c.Fresh();
      ++c.count["session replaced"];
    }
  }
  for (auto& s : ss)
    c.Read(*s, "random steps");
  for (const auto& [what, n] : c.count)
    std::printf("  %-22s %ld\n", what.c_str(), n);
  (void)hipFree(c.rows_dev);
  return c.bad;
}

}  // namespace
