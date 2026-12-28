// GPU test of the NemoChonk cache layer, without a server.
//
//   nemochonk_nano_cache_test --model GGUF [--mtp MTP_GGUF] --ids ids.bin
//                             [--n N] [--tail T] [--gen G]
//
// The test drives the engine as the runner does (Slot::BeforeWrite before
// every engine call that writes rows, has_logits after it). Every comparison
// is bit for bit (memcmp): the engine is deterministic.
// 0. Chunk invariance: N tokens (N > 2048, so the sparse indexer selects
//    keys) prefilled in one call and in calls of 1 (the first 40 tokens, then
//    512), 77, 300 and 512 tokens: the same final logits, the same next 8
//    greedy decode logits and the same captured state (every component).
// 1. Capture/restore: prefill N tokens in slot A, capture a checkpoint
//    through the adapter (rows in 256-row chunks, private state in 4 KiB
//    pieces); restored into fresh slots, through transfer leases and into a
//    used slot, the next `tail` teacher-forced tokens give the logits of an
//    uninterrupted run. With MTP: greedy speculative decoding (MtpDraftGreedy
//    with the engine's depth and gate, Verify, Accept) after a restore drafts,
//    accepts and verifies exactly as on slot A, both from the prefill
//    checkpoint and from one captured between speculative steps (MTP rows
//    and h_last written by the decode path).
// 2. Layered prefill: slot C prefills the N tokens with PrefillYield (8
//    groups) whose yield decodes on session D; C's state, logits and
//    continuation equal A's, D's logits equal an uninterrupted D.
// 3. Mutation guard: BeforeWrite announces every row component's range
//    before the engine writes it, captures work inside the callback, a
//    restore guards the whole context while the old rows are still readable,
//    a restoring slot refuses execution, Invalidate and slot destruction
//    release.
// 4. In-pass checkpoints (`--inpass M`, default kPassRows + 1104; 0 skips):
// passes over
//    the first M tokens through Engine::PrefillThrough, one from position 0
//    and a full kPassRows pass from a later position, with boundaries near
//    each pass start (conv history from before the pass), around 2048 (the
//    sparse indexer) and before the pass end. Every capture, read through
//    the adapter inside the consumer, equals the checkpoint of a session
//    prefilled to exactly that boundary, component by component; restored,
//    it continues like an uninterrupted run; the live slot ends as a plain
//    prefill does.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <gufo/ext/transfer_pool.hpp>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/models/nemochonk_nano/nemochonk_cache_adapter.hpp"
#include "src/models/nemochonk_nano/nemochonk_engine.hpp"

// An external extension target may not link gufo_cache (the `gufo` binary has
// it), so this tool carries its own copy of the 40 lines of
// cache/completion.cpp (same behaviour).
namespace gufo::cache {
Completion::Completion(std::unique_ptr<CompletionSignal> signal)
    : signal_(std::move(signal)) {}
Completion::~Completion() {
  (void)Wait();
}
Completion::Completion(Completion&& other) noexcept
    : signal_(std::move(other.signal_)),
      result_(std::exchange(other.result_, {})) {}
Completion& Completion::operator=(Completion&& other) noexcept {
  if (this != &other) {
    (void)Wait();
    signal_ = std::move(other.signal_);
    result_ = std::exchange(other.result_, {});
  }
  return *this;
}
bool Completion::Ready() const noexcept {
  return result_.has_value() || !signal_ || signal_->Ready();
}
TransferResult Completion::Wait() noexcept {
  if (!result_)
    result_ = signal_ ? signal_->Wait() : TransferResult::kFailed;
  return *result_;
}
}  // namespace gufo::cache

namespace nc = gufo::models::nemochonk;
namespace gc = gufo::cache;

namespace {

constexpr std::size_t kV = nc::Config::kVocab;

#define REQUIRE(cond, ...)                                                   \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "FAIL %s:%d: %s -- ", __FILE__, __LINE__, #cond); \
      std::fprintf(stderr, __VA_ARGS__);                                     \
      std::fprintf(stderr, "\n");                                            \
      std::exit(1);                                                          \
    }                                                                        \
  } while (0)

void HipOk(hipError_t e, const char* what) {
  REQUIRE(e == hipSuccess, "%s: %s", what, hipGetErrorString(e));
}

class NullStream final : public gc::Stream {
public:
  gc::TransferResult Synchronize() noexcept override {
    return gc::TransferResult::kSucceeded;
  }
};

// A stream for one adapter call: a lease of `pool`, like the serving cache's,
// else a stream the adapter does not know.
struct CallStream {
  NullStream null;
  std::unique_ptr<gufo::hip::TransferStream> lease;
  explicit CallStream(gufo::hip::TransferPool* pool) {
    if (pool != nullptr)
      lease = pool->TryAcquire();
  }
  gc::Stream& get() { return lease ? static_cast<gc::Stream&>(*lease) : null; }
};

struct Checkpoint {
  std::vector<gc::ComponentPosition> positions;
  // per component: rows [lo, hi) or the private bytes
  std::vector<std::vector<std::byte>> data;
};

struct Call {
  gc::ComponentId id;
  gc::Rows first, end;
};

struct CountingGuard final : gc::MutationGuard {
  std::size_t overwrites = 0, releases = 0, resets = 0;
  std::vector<Call> calls;  // BeforeOverwrite since the last clear
  nc::NemoChonkCacheAdapter* adapter = nullptr;
  gc::Slot* slot = nullptr;
  bool capture_inside = false;
  // With `expect`: the rows captured inside the callback must equal it (the
  // old state is still readable when the guard runs).
  const Checkpoint* expect = nullptr;
  std::size_t inside_captures = 0, inside_mismatches = 0;

  void BeforeOverwrite(gc::ComponentId id, gc::Rows first,
                       gc::Rows end) override {
    ++overwrites;
    calls.push_back({id, first, end});
    if (!capture_inside || adapter == nullptr || slot == nullptr)
      return;
    // The cache captures, from inside this callback, what a checkpoint
    // borrows of the rows about to change.
    const auto pos = adapter->Positions(*slot);
    const auto have = pos[id.value - 1].valid_rows;
    if (have == 0)
      return;
    const auto& d = adapter->Components()[id.value - 1];
    const gc::Rows lo = expect != nullptr ? 0 : (have > 64 ? have - 64 : 0);
    std::vector<std::byte> buf((have - lo) * d.row_bytes);
    NullStream st;
    auto done = adapter->CopyRowsOut(*slot, id, lo, have, buf, st);
    if (done.Wait() != gc::TransferResult::kSucceeded)
      return;
    ++inside_captures;
    if (expect != nullptr) {
      const auto& want = expect->data[id.value - 1];
      if (want.size() < buf.size() ||
          std::memcmp(want.data(), buf.data(), buf.size()) != 0)
        ++inside_mismatches;
    }
  }
  void BeforeRelease(gc::ComponentId, gc::Rows, gc::Rows) noexcept override {
    ++releases;
  }
  void AfterReset() noexcept override { ++resets; }
};

double Seconds(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
      .count();
}

// ---- the runner's calls ----

struct Harness {
  nc::Engine& e;
  nc::NemoChonkCacheAdapter& a;
  float* verify_logits{};  // [kMaxVerifyRows][kV] device

  nc::NemoChonkSlot& S(gc::Slot& slot) const { return a.AsSlot(slot); }

  std::vector<float> Logits(const float* dev, std::size_t rows = 1) const {
    HipOk(hipStreamSynchronize(e.stream()), "sync");
    std::vector<float> h(rows * kV);
    HipOk(hipMemcpy(h.data(), dev, h.size() * 4, hipMemcpyDeviceToHost),
          "logits");
    return h;
  }
  std::vector<float> Frontier(gc::Slot& slot) const {
    REQUIRE(S(slot).has_logits, "slot has no logits");
    return Logits(S(slot).session().logits());
  }

  // Calls of `chunk` tokens (the first `first_chunk_tokens` tokens in calls
  // of `first_chunk` when given); logits on the last call only.
  void Prefill(gc::Slot& slot, std::span<const std::int32_t> t,
               std::size_t chunk, const nc::PrefillYield* y = nullptr,
               std::size_t first_chunk = 0,
               std::size_t first_chunk_tokens = 0) const {
    auto& s = S(slot);
    std::size_t at = 0;
    while (at < t.size()) {
      const std::size_t c =
          first_chunk != 0 && at < first_chunk_tokens ? first_chunk : chunk;
      const std::size_t len = std::min(c, t.size() - at);
      const bool last = at + len == t.size();
      const std::size_t pos = s.session().position();
      s.BeforeWrite(pos, pos + len);
      s.has_logits = false;
      e.Prefill(s.session(), t.subspan(at, len), last, y);
      s.has_logits = last;
      at += len;
    }
  }

  void Decode(gc::Slot& slot, std::int32_t token) const {
    auto& s = S(slot);
    const std::size_t pos = s.session().position();
    s.BeforeWrite(pos, pos + 1);
    s.has_logits = false;
    e.Decode(s.session(), std::span<const std::int32_t>(&token, 1), nullptr);
    s.has_logits = true;
  }

  // Teacher-forced: the logits after each token of `t`.
  std::vector<float> Forced(gc::Slot& slot,
                            std::span<const std::int32_t> t) const {
    std::vector<float> all;
    all.reserve(t.size() * kV);
    for (const auto tok : t) {
      Decode(slot, tok);
      const auto l = Frontier(slot);
      all.insert(all.end(), l.begin(), l.end());
    }
    return all;
  }

  // The frontier logits, then those of `steps` greedy decodes.
  std::vector<float> Greedy(gc::Slot& slot, std::size_t steps) const {
    auto all = Frontier(slot);
    for (std::size_t i = 0; i < steps; ++i) {
      std::int32_t t = 0;
      e.ArgmaxHost(S(slot).session().logits(), 1, &t);
      Decode(slot, t);
      const auto l = Frontier(slot);
      all.insert(all.end(), l.begin(), l.end());
    }
    return all;
  }

  struct Spec {
    std::vector<std::int32_t> tokens, drafts;
    std::vector<float> probs;   // each draft's probability
    std::vector<float> logits;  // every verification row
    std::size_t steps = 0, drafted = 0, accepted = 0;
  };
  // Greedy MTP speculative decoding from the slot's frontier logits until
  // `gen` tokens were emitted (the runner's greedy loop).
  Spec SpecLoop(gc::Slot& slot, std::size_t gen) const {
    auto& s = S(slot);
    auto& ss = s.session();
    REQUIRE(s.has_logits, "speculative loop without frontier logits");
    Spec r;
    std::int32_t t = 0;
    e.ArgmaxHost(ss.logits(), 1, &t);
    while (r.tokens.size() < gen) {
      std::vector<std::int32_t> rows{t};
      for (int d = 0; d < nc::Engine::kDraftDepth; ++d) {
        const auto pick = e.MtpDraftGreedy(ss, rows.back(), d);
        rows.push_back(pick.token);
        r.drafts.push_back(pick.token);
        r.probs.push_back(pick.prob);
        if (pick.prob < nc::Engine::kDraftGate)
          break;
      }
      const std::size_t pos = ss.position();
      s.BeforeWrite(pos, pos + rows.size());
      s.has_logits = false;
      e.Verify(ss, rows, verify_logits);
      std::int32_t best[nc::Engine::kMaxVerifyRows];
      e.ArgmaxHost(verify_logits, static_cast<int>(rows.size()), best);
      const auto l = Logits(verify_logits, rows.size());
      r.logits.insert(r.logits.end(), l.begin(), l.end());
      int keep = 1;
      while (keep < static_cast<int>(rows.size()) &&
             best[keep - 1] == rows[keep])
        ++keep;
      e.Accept(ss, keep);
      // The frontier's logits, as the runner keeps them for the cache.
      HipOk(hipMemcpyAsync(
                ss.logits(),
                verify_logits + static_cast<std::size_t>(keep - 1) * kV, kV * 4,
                hipMemcpyDeviceToDevice, e.stream()),
            "frontier logits");
      HipOk(hipStreamSynchronize(e.stream()), "sync");
      s.has_logits = true;
      ++r.steps;
      r.drafted += rows.size() - 1;
      r.accepted += static_cast<std::size_t>(keep - 1);
      for (int i = 0; i < keep; ++i)
        r.tokens.push_back(rows[i]);
      t = best[keep - 1];
    }
    return r;
  }

  // ---- the cache's calls ----

  Checkpoint Capture(gc::Slot& slot,
                     gufo::hip::TransferPool* pool = nullptr) const {
    Checkpoint cp;
    cp.positions = a.Positions(slot);
    const auto comps = a.Components();
    cp.data.resize(comps.size());
    for (std::size_t i = 0; i < comps.size(); ++i) {
      const auto& d = comps[i];
      const auto [lo, hi] =
          nc::StateLayout::RestoreRange(d, cp.positions[i].valid_rows);
      if (d.kind == gc::ComponentKind::kPrivateState) {
        cp.data[i].resize(d.state_bytes);
        // in 4 KiB pieces (the bounded-serialization path)
        for (std::size_t off = 0; off < d.state_bytes; off += 4096) {
          const auto n = std::min<std::size_t>(4096, d.state_bytes - off);
          CallStream st(pool);
          auto c = a.CapturePrivatePiece(
              slot, d.id, off, std::span<std::byte>(cp.data[i]).subspan(off, n),
              st.get());
          REQUIRE(c.Wait() == gc::TransferResult::kSucceeded,
                  "private capture %zu", i);
        }
      } else {
        cp.data[i].resize((hi - lo) * d.row_bytes);
        // in 256-row chunks, like the cache
        for (gc::Rows r = lo; r < hi; r += 256) {
          const auto stop = std::min<gc::Rows>(r + 256, hi);
          CallStream st(pool);
          auto c = a.CopyRowsOut(
              slot, d.id, r, stop,
              std::span<std::byte>(cp.data[i])
                  .subspan((r - lo) * d.row_bytes, (stop - r) * d.row_bytes),
              st.get());
          REQUIRE(c.Wait() == gc::TransferResult::kSucceeded,
                  "rows capture %zu", i);
        }
      }
    }
    return cp;
  }

  void Restore(gc::Slot& slot, const Checkpoint& cp,
               gufo::hip::TransferPool* pool = nullptr) const {
    a.BeginRestore(slot, cp.positions);
    const auto comps = a.Components();
    for (std::size_t i = 0; i < comps.size(); ++i) {
      const auto& d = comps[i];
      const auto [lo, hi] =
          nc::StateLayout::RestoreRange(d, cp.positions[i].valid_rows);
      if (d.kind == gc::ComponentKind::kPrivateState) {
        for (std::size_t off = 0; off < d.state_bytes; off += 4096) {
          const auto n = std::min<std::size_t>(4096, d.state_bytes - off);
          CallStream st(pool);
          auto c = a.LoadPrivatePiece(
              slot, d.id, off,
              std::span<const std::byte>(cp.data[i]).subspan(off, n), st.get());
          REQUIRE(c.Wait() == gc::TransferResult::kSucceeded,
                  "private load %zu", i);
        }
      } else {
        for (gc::Rows r = lo; r < hi; r += 256) {
          const auto stop = std::min<gc::Rows>(r + 256, hi);
          CallStream st(pool);
          auto c = a.CopyRowsIn(
              slot, d.id, r, stop,
              std::span<const std::byte>(cp.data[i])
                  .subspan((r - lo) * d.row_bytes, (stop - r) * d.row_bytes),
              st.get());
          REQUIRE(c.Wait() == gc::TransferResult::kSucceeded, "rows load %zu",
                  i);
        }
      }
    }
    REQUIRE(a.Validate(slot, cp.positions), "Validate refused the restore");
  }
};

// ---- comparisons ----

std::string Describe(const std::vector<float>& a, const std::vector<float>& b,
                     std::size_t row) {
  if (a.size() != b.size())
    return "sizes " + std::to_string(a.size()) + " vs " +
           std::to_string(b.size());
  std::size_t first = a.size();
  double m = 0;
  for (std::size_t i = 0; i < a.size(); ++i)
    if (std::memcmp(&a[i], &b[i], 4) != 0) {
      first = std::min(first, i);
      m = std::max(m, std::fabs(double(a[i]) - double(b[i])));
    }
  char buf[160];
  std::snprintf(buf, sizeof buf, "first diff row %zu col %zu, max |d| %.3e",
                first / row, first % row, m);
  return buf;
}
bool Same(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// The components whose captured bytes differ, as text ("" when equal).
std::string StateDiff(const nc::NemoChonkCacheAdapter& a, const Checkpoint& x,
                      const Checkpoint& y) {
  if (x.positions != y.positions)
    return "positions differ";
  std::string out;
  int listed = 0;
  for (std::size_t i = 0; i < x.data.size(); ++i)
    if (x.data[i] != y.data[i]) {
      const auto part = a.layout().components()[i].part;
      if (listed++ < 8)
        out += " id " + std::to_string(i + 1) + " (part " +
               std::to_string(static_cast<int>(part)) + ")";
    }
  if (listed > 8)
    out += " ... " + std::to_string(listed) + " in all";
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model, mtp, idsf;
  std::size_t n = 2600, tail = 32, gen = 24,
              inpass = nc::Engine::kPassRows + 1104;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    auto next = [&] {
      return i + 1 < argc ? std::string(argv[++i]) : std::string();
    };
    if (k == "--model")
      model = next();
    else if (k == "--mtp")
      mtp = next();
    else if (k == "--ids")
      idsf = next();
    else if (k == "--n")
      n = std::strtoull(next().c_str(), nullptr, 10);
    else if (k == "--tail")
      tail = std::strtoull(next().c_str(), nullptr, 10);
    else if (k == "--gen")
      gen = std::strtoull(next().c_str(), nullptr, 10);
    else if (k == "--inpass")
      inpass = std::strtoull(next().c_str(), nullptr, 10);
    else {
      std::fprintf(stderr, "unknown option %s\n", k.c_str());
      return 2;
    }
  }
  if (model.empty() || idsf.empty() || n < 64) {
    std::fprintf(stderr,
                 "usage: nemochonk_nano_cache_test --model GGUF [--mtp "
                 "MTP_GGUF] --ids ids.bin [--n N] [--tail T] [--gen G] "
                 "[--inpass M]\n");
    return 2;
  }
  std::vector<std::int32_t> ids;
  {
    std::ifstream f(idsf, std::ios::binary);
    f.seekg(0, std::ios::end);
    ids.resize(
        static_cast<std::size_t>(std::max<std::streamoff>(f.tellg(), 0)) / 4);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(ids.data()),
           static_cast<std::streamsize>(ids.size() * 4));
  }
  // The prompt, its continuation, then D's prompt and yield tokens.
  const std::size_t need =
      std::max(n + std::max<std::size_t>(tail, 300), inpass + tail);
  if (ids.size() < need) {
    std::fprintf(stderr, "need %zu ids, have %zu\n", need, ids.size());
    return 2;
  }

  const auto t_load = std::chrono::steady_clock::now();
  std::string err;
  auto access = std::make_shared<nc::EngineAccess>();
  access->engine = nc::Engine::Load(
      model, std::max(n + 4 * gen, inpass + tail) + 256, &err, mtp);
  if (!access->engine) {
    std::fprintf(stderr, "load: %s\n", err.c_str());
    return 1;
  }
  // Streamed experts limit passes to kNarrowPassRows: the in-pass section
  // needs kPassRows ones.
  if (access->engine->expert_store()) {
    std::fprintf(stderr,
                 "the model does not fit the free memory and streams its "
                 "experts; this test needs them resident\n");
    return 1;
  }
  nc::Engine& eng = *access->engine;
  std::fprintf(stderr, "loaded in %.1f s (MTP %s)\n", Seconds(t_load),
               eng.has_mtp() ? "yes" : "no");
  nc::NemoChonkCacheAdapter adapter(access, gc::Identity{'t', 'e', 's', 't'},
                                    false);
  Harness h{eng, adapter};
  HipOk(hipMalloc(&h.verify_logits, kV * 4 * nc::Engine::kMaxVerifyRows),
        "verify logits");
  CountingGuard guard;
  guard.adapter = &adapter;
  const auto comps = adapter.Components();
  std::size_t row_components = 0;
  for (const auto& d : comps)
    row_components += gc::HasRows(d.kind) ? 1 : 0;

  const std::span<const std::int32_t> prompt(ids.data(), n),
      more(ids.data() + n, tail);

  // ---- 0. chunk invariance ----
  std::vector<float> logits_at_n;
  Checkpoint cp_ref;
  {
    const auto t0 = std::chrono::steady_clock::now();
    auto slot_r = adapter.CreateSlot(guard);
    h.Prefill(*slot_r, prompt, n);  // one call
    const double one_call = Seconds(t0);
    logits_at_n = h.Frontier(*slot_r);
    cp_ref = h.Capture(*slot_r);
    const auto want = h.Greedy(*slot_r, 8);
    struct Split {
      std::size_t chunk, first_chunk, first_tokens;
      const char* name;
    };
    const Split splits[] = {{512, 1, 40, "40 x 1 + 512"},
                            {77, 0, 0, "77"},
                            {300, 0, 0, "300"},
                            {512, 0, 0, "512"}};
    int bad = 0;
    for (const auto& sp : splits) {
      const auto t1 = std::chrono::steady_clock::now();
      auto slot_s = adapter.CreateSlot(guard);
      h.Prefill(*slot_s, prompt, sp.chunk, nullptr, sp.first_chunk,
                sp.first_tokens);
      const double secs = Seconds(t1);
      const auto state = StateDiff(adapter, h.Capture(*slot_s), cp_ref);
      const auto got = h.Greedy(*slot_s, 8);
      const bool same = Same(got, want);
      std::fprintf(stderr,
                   "%s chunks of %s (%.1f s): logits + 8 greedy decodes %s, "
                   "state %s%s\n",
                   same && state.empty() ? "same" : "DIFF", sp.name, secs,
                   same ? "identical" : Describe(got, want, kV).c_str(),
                   state.empty() ? "identical" : "differs:", state.c_str());
      bad += !same || !state.empty();
    }
    REQUIRE(bad == 0, "%d chunkings differ from one prefill", bad);
    std::fprintf(stderr,
                 "PASS chunk invariance: 4 chunkings of %zu tokens equal one "
                 "prefill (%.1f s), logits, 8 decodes and every component "
                 "bit for bit (%.1f s)\n",
                 n, one_call, Seconds(t0));
  }

  // ---- 1. capture / restore (and 3. the guard during execution) ----
  const auto t1 = std::chrono::steady_clock::now();
  auto slot_a = adapter.CreateSlot(guard);
  guard.slot = slot_a.get();
  guard.capture_inside = true;
  guard.calls.clear();
  {
    // The guard hears every row component's range before the pass.
    auto& sa = adapter.AsSlot(*slot_a);
    h.Prefill(*slot_a, prompt.first(n - 100), nc::Engine::kPassRows);
    guard.calls.clear();
    const std::size_t pos = sa.session().position();
    h.Prefill(*slot_a, prompt.subspan(n - 100), nc::Engine::kPassRows);
    REQUIRE(guard.calls.size() == row_components,
            "%zu guard calls for one prefill, %zu row components",
            guard.calls.size(), row_components);
    for (const auto& c : guard.calls)
      REQUIRE(c.first == pos && c.end == n &&
                  gc::HasRows(comps[c.id.value - 1].kind),
              "guard range [%zu, %zu) of %u, expected [%zu, %zu)",
              static_cast<std::size_t>(c.first),
              static_cast<std::size_t>(c.end), c.id.value, pos, n);
  }
  guard.capture_inside = false;
  guard.slot = nullptr;
  std::fprintf(stderr,
               "A prefilled %zu tokens; guard overwrites=%zu, in-callback "
               "captures=%zu\n",
               n, guard.overwrites, guard.inside_captures);
  REQUIRE(guard.inside_captures > 0, "no capture ran inside a guard callback");
  REQUIRE(Same(h.Frontier(*slot_a), logits_at_n),
          "A's logits differ from the one-call prefill");
  const auto cp = h.Capture(*slot_a);
  {
    const auto d = StateDiff(adapter, cp, cp_ref);
    REQUIRE(d.empty(), "A's state differs from the one-call prefill:%s",
            d.c_str());
  }
  std::size_t cp_bytes = 0;
  for (const auto& d : cp.data)
    cp_bytes += d.size();
  std::fprintf(stderr, "checkpoint at %zu: %zu components, %.1f MiB\n", n,
               cp.data.size(), cp_bytes / 1048576.0);

  // Speculative decoding on A, with a checkpoint between its steps.
  Harness::Spec spec1, spec2;
  Checkpoint cp_mid;
  if (eng.has_mtp()) {
    spec1 = h.SpecLoop(*slot_a, gen);
    cp_mid = h.Capture(*slot_a);
    spec2 = h.SpecLoop(*slot_a, gen);
    std::fprintf(stderr,
                 "A speculative: %zu + %zu steps, %zu + %zu drafts, %zu + %zu "
                 "accepted\n",
                 spec1.steps, spec2.steps, spec1.drafted, spec2.drafted,
                 spec1.accepted, spec2.accepted);
  }

  // The uninterrupted continuation.
  std::vector<float> ref;
  {
    auto slot_u = adapter.CreateSlot(guard);
    h.Prefill(*slot_u, prompt, nc::Engine::kPassRows);
    ref = h.Forced(*slot_u, more);
  }

  auto slot_b = adapter.CreateSlot(guard);
  h.Restore(*slot_b, cp);
  {
    auto& sb = adapter.AsSlot(*slot_b);
    REQUIRE(sb.session().position() == n, "restored position %zu",
            sb.session().position());
    REQUIRE(!eng.has_mtp() || sb.session().mtp_rows() == n - 1,
            "restored MTP rows %zu", sb.session().mtp_rows());
    REQUIRE(Same(h.Frontier(*slot_b), logits_at_n),
            "restored logits differ from the captured ones");
    const auto got = h.Forced(*slot_b, more);
    REQUIRE(Same(got, ref),
            "logits after a restore differ from the uninterrupted run: %s",
            Describe(got, ref, kV).c_str());
  }
  std::fprintf(stderr, "PASS restore: %zu continuation tokens bit-identical\n",
               tail);

  {
    // Through the serving cache's transfer leases: the same bytes come back
    // and the continuation is unchanged.
    gufo::hip::TransferPool pool(2);
    auto slot_t = adapter.CreateSlot(guard);
    h.Restore(*slot_t, cp, &pool);
    REQUIRE(adapter.AsSlot(*slot_t).session().position() == n &&
                Same(h.Frontier(*slot_t), logits_at_n),
            "a restore through transfer leases differs");
    const auto again = h.Capture(*slot_t, &pool);
    const auto d = StateDiff(adapter, again, cp);
    REQUIRE(d.empty(), "a capture through transfer leases differs:%s",
            d.c_str());
    REQUIRE(Same(h.Forced(*slot_t, more), ref),
            "logits after a transfer-lease restore differ");
    std::fprintf(stderr,
                 "PASS transfer leases: restore and capture identical\n");
  }

  {
    // Restore into a slot that holds another sequence (the cache reuses
    // slots). The guard runs before any of its rows change: captures from
    // inside it still read the old sequence.
    auto slot_x = adapter.CreateSlot(guard);
    h.Prefill(*slot_x, std::span<const std::int32_t>(ids.data() + 100, 700),
              nc::Engine::kPassRows);
    const auto old = h.Capture(*slot_x);
    auto& sx = adapter.AsSlot(*slot_x);
    REQUIRE(sx.session().history().size() == 700, "missing old draft history");
    const std::size_t before = guard.overwrites;
    guard.calls.clear();
    guard.slot = slot_x.get();
    guard.capture_inside = true;
    guard.expect = &old;
    guard.inside_captures = guard.inside_mismatches = 0;
    adapter.BeginRestore(*slot_x, cp.positions);
    REQUIRE(sx.session().history().empty() && !sx.has_logits && !sx.IsValid(),
            "restore exposed the old frontier or draft history");
    guard.capture_inside = false;
    guard.expect = nullptr;
    guard.slot = nullptr;
    REQUIRE(guard.overwrites - before == row_components,
            "a restore guarded %zu ranges, %zu row components",
            guard.overwrites - before, row_components);
    for (const auto& c : guard.calls)
      REQUIRE(c.first == 0 && c.end == eng.max_context(),
              "restore guard [%zu, %zu), expected the whole context",
              static_cast<std::size_t>(c.first),
              static_cast<std::size_t>(c.end));
    REQUIRE(
        guard.inside_captures == row_components && guard.inside_mismatches == 0,
        "captures inside the restore guard: %zu, %zu differ from the old "
        "rows",
        guard.inside_captures, guard.inside_mismatches);
    bool refused = false;
    try {
      adapter.AsSlot(*slot_x).BeforeWrite(n, n + 1);
    } catch (const std::logic_error&) {
      refused = true;
    }
    REQUIRE(refused, "a restoring slot accepted execution");
    REQUIRE(adapter.Invalidate(*slot_x), "Invalidate during a restore");
    h.Restore(*slot_x, cp);
    const auto again = h.Forced(*slot_x, more);
    REQUIRE(Same(again, ref), "restore into a used slot differs: %s",
            Describe(again, ref, kV).c_str());
    // Invalidate returns it to a clean empty slot.
    const std::size_t releases = guard.releases, resets = guard.resets;
    REQUIRE(adapter.Invalidate(*slot_x), "Invalidate");
    REQUIRE(guard.releases - releases == row_components &&
                guard.resets - resets == 1,
            "Invalidate released %zu ranges, reset %zu times",
            guard.releases - releases, guard.resets - resets);
    REQUIRE(sx.session().position() == 0 && !sx.has_logits && sx.IsValid() &&
                sx.session().history().empty() &&
                !sx.session().logits_screened(),
            "slot not empty after Invalidate");
    // And runs a new sequence from scratch like a fresh one.
    h.Prefill(*slot_x, prompt, nc::Engine::kPassRows);
    REQUIRE(Same(h.Frontier(*slot_x), logits_at_n),
            "prefill after Invalidate differs");
    const std::size_t rel = guard.releases;
    slot_x.reset();
    REQUIRE(guard.releases - rel == row_components,
            "slot destruction released %zu ranges", guard.releases - rel);
    std::fprintf(stderr,
                 "PASS restore into a used slot: guarded before the old rows "
                 "changed (%zu in-callback captures equal them), execution "
                 "refused mid-restore, Invalidate and destruction release\n",
                 row_components);
  }

  if (eng.has_mtp()) {
    // MTP rows and h_last came back with the checkpoints: speculative
    // decoding drafts, accepts and verifies as on A.
    auto check = [&](const Checkpoint& c, const Harness::Spec& want,
                     const char* what) {
      auto slot_m = adapter.CreateSlot(guard);
      h.Restore(*slot_m, c);
      const auto got = h.SpecLoop(*slot_m, gen);
      REQUIRE(got.drafts == want.drafts, "%s: drafts differ", what);
      REQUIRE(got.probs.size() == want.probs.size() &&
                  std::memcmp(got.probs.data(), want.probs.data(),
                              got.probs.size() * 4) == 0,
              "%s: draft probabilities differ", what);
      REQUIRE(got.tokens == want.tokens, "%s: tokens differ", what);
      REQUIRE(Same(got.logits, want.logits), "%s: verify logits differ: %s",
              what, Describe(got.logits, want.logits, kV).c_str());
      std::fprintf(stderr,
                   "PASS MTP after a restore %s: %zu steps, %zu drafts (%zu "
                   "accepted) and every verification row identical\n",
                   what, got.steps, got.drafted, got.accepted);
    };
    check(cp, spec1, "at the prefill");
    check(cp_mid, spec2, "between speculative steps");
  }
  std::fprintf(stderr, "case 1 + 3: %.1f s\n", Seconds(t1));

  // ---- 2. layered prefill ----
  {
    const auto t2 = std::chrono::steady_clock::now();
    auto slot_c = adapter.CreateSlot(guard);
    auto slot_d = adapter.CreateSlot(guard);
    const std::span<const std::int32_t> dprompt(ids.data() + n + 100, 64);
    h.Prefill(*slot_d, dprompt, nc::Engine::kPassRows);
    std::vector<std::vector<float>> d_yielded;
    std::size_t yields = 0;
    nc::PrefillYield y;
    y.groups = 8;
    y.yield = [&] {
      ++yields;
      h.Decode(*slot_d, ids[n + 200 + yields]);
      d_yielded.push_back(h.Frontier(*slot_d));
    };
    h.Prefill(*slot_c, prompt, nc::Engine::kPassRows, &y);
    const std::size_t passes =
        (n + nc::Engine::kPassRows - 1) / nc::Engine::kPassRows;
    REQUIRE(yields == passes * 7, "expected %zu yields, got %zu", passes * 7,
            yields);
    REQUIRE(Same(h.Frontier(*slot_c), logits_at_n),
            "layered prefill logits differ from the unsplit prefill");
    const auto d = StateDiff(adapter, h.Capture(*slot_c), cp_ref);
    REQUIRE(d.empty(), "layered prefill state differs:%s", d.c_str());
    const auto c_more = h.Forced(*slot_c, more);
    REQUIRE(Same(c_more, ref), "tokens after a layered prefill differ: %s",
            Describe(c_more, ref, kV).c_str());
    auto slot_d2 = adapter.CreateSlot(guard);
    h.Prefill(*slot_d2, dprompt, nc::Engine::kPassRows);
    for (std::size_t k = 0; k < d_yielded.size(); ++k) {
      h.Decode(*slot_d2, ids[n + 200 + k + 1]);
      REQUIRE(Same(h.Frontier(*slot_d2), d_yielded[k]),
              "decode during a yield differs at yield %zu", k);
    }
    const auto dd = StateDiff(adapter, h.Capture(*slot_d2), h.Capture(*slot_d));
    REQUIRE(dd.empty(), "state of the yielded decodes differs:%s", dd.c_str());
    std::fprintf(stderr,
                 "PASS layered prefill: %zu yields, prefill state + logits + "
                 "continuation and interleaved decodes identical (%.1f s)\n",
                 yields, Seconds(t2));
  }

  // ---- 4. in-pass checkpoints ----
  if (inpass > 0) {
    const auto t4 = std::chrono::steady_clock::now();
    constexpr std::size_t P = nc::Engine::kPassRows;
    REQUIRE(inpass > P + 64, "--inpass must exceed %zu", P + 64);
    // Pass 1: [0, L1) from an empty session; pass 2: P rows from L1.
    const std::size_t L1 = std::min<std::size_t>(inpass - P, 1500);
    const std::size_t L2 = L1 + P;
    const std::span<const std::int32_t> all(ids.data(), L2);
    struct PassPlan {
      std::size_t first, end;
      std::vector<std::size_t> boundaries;
    };
    std::vector<PassPlan> plans = {
        {0, L1, {1, 2, 5, L1 - 1}},
        {L1, L2, {L1 + 1, L1 + 2, L1 + 3, 2048, 2049, L1 + 2500, L2 - 1}},
    };
    auto slot_p = adapter.CreateSlot(guard);
    auto& sp = adapter.AsSlot(*slot_p);
    std::vector<std::pair<std::size_t, Checkpoint>> captured;
    for (const auto& plan : plans) {
      std::vector<std::size_t> order;
      std::vector<std::vector<gc::ComponentPosition>> predicted;
      for (const auto b : plan.boundaries)
        predicted.push_back(adapter.PrefillCheckpointPositions(*slot_p, b));
      sp.BeforeWrite(plan.first, plan.end);
      sp.has_logits = false;
      adapter.PrefillThrough(
          *slot_p, all.subspan(plan.first, plan.end - plan.first),
          plan.end == L2, plan.boundaries, [&](std::size_t index) {
            order.push_back(index);
            const auto pos = adapter.Positions(*slot_p);
            REQUIRE(pos.front().valid_rows == plan.boundaries[index],
                    "boundary %zu exposed at %zu", plan.boundaries[index],
                    static_cast<std::size_t>(pos.front().valid_rows));
            REQUIRE(pos == predicted.at(index),
                    "boundary %zu: positions differ from the prediction",
                    plan.boundaries[index]);
            captured.emplace_back(plan.boundaries[index], h.Capture(*slot_p));
          });
      sp.has_logits = plan.end == L2;
      REQUIRE(order.size() == plan.boundaries.size(),
              "%zu of %zu boundaries consumed", order.size(),
              plan.boundaries.size());
      for (std::size_t i = 0; i < order.size(); ++i)
        REQUIRE(order[i] == i, "boundaries consumed out of order");
      REQUIRE(sp.session().position() == plan.end,
              "position %zu after the pass, expected %zu",
              sp.session().position(), plan.end);
    }
    // The live slot: as a plain prefill of the same passes.
    {
      auto slot_q = adapter.CreateSlot(guard);
      h.Prefill(*slot_q, all.first(L1), P);
      h.Prefill(*slot_q, all.subspan(L1), P);
      const auto d = StateDiff(adapter, h.Capture(*slot_p), h.Capture(*slot_q));
      REQUIRE(d.empty(), "a pass with captures leaves another state:%s",
              d.c_str());
      REQUIRE(Same(h.Frontier(*slot_p), h.Frontier(*slot_q)),
              "a pass with captures leaves other logits");
    }
    // Each capture: the checkpoint of a session prefilled to its boundary
    // (passes ending there: the same pass starts, then one pass to b).
    std::size_t restored = 0;
    for (const auto& [b, got] : captured) {
      auto slot_r = adapter.CreateSlot(guard);
      if (b > L1)
        h.Prefill(*slot_r, all.first(L1), P);
      const std::size_t from = b > L1 ? L1 : 0;
      h.Prefill(*slot_r, all.subspan(from, b - from), P);
      const auto want = h.Capture(*slot_r);
      const auto d = StateDiff(adapter, got, want);
      REQUIRE(d.empty(),
              "in-pass capture at %zu differs from a prefill to it:%s", b,
              d.c_str());
      // Restored from the capture, the continuation equals the
      // uninterrupted one (a few boundaries: the bytes are equal already).
      if (b == 2 || b == L1 + 1 || b == 2049) {
        const auto cont = std::span<const std::int32_t>(ids.data() + b, tail);
        const auto ref_more = h.Forced(*slot_r, cont);
        auto slot_b2 = adapter.CreateSlot(guard);
        h.Restore(*slot_b2, got);
        const auto got_more = h.Forced(*slot_b2, cont);
        REQUIRE(Same(got_more, ref_more),
                "continuation after the in-pass capture at %zu differs: %s", b,
                Describe(got_more, ref_more, kV).c_str());
        ++restored;
      }
      std::fprintf(stderr, "same in-pass capture at %zu\n", b);
    }
    std::fprintf(stderr,
                 "PASS in-pass checkpoints: %zu captures in 2 passes equal "
                 "prefills to their boundaries bit for bit, %zu restores "
                 "continue identically (%.1f s)\n",
                 captured.size(), restored, Seconds(t4));
  }

  HipOk(hipFree(h.verify_logits), "free");
  std::fprintf(stderr,
               "ALL PASS (guard overwrites=%zu releases=%zu resets=%zu)\n",
               guard.overwrites, guard.releases, guard.resets);
  return 0;
}
