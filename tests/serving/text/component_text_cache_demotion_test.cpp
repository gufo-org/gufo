#include <optional>

#include "tests/serving/text/component_text_cache_test_support.hpp"
#include "tests/support/doctest.hpp"

// RAM evictions on their way to disk while the writer is held (#2340). The
// writer blocks where it leases its stream, so nothing here depends on how
// fast a write is.
namespace {
using Tokens = std::vector<TextRunnerToken>;

class WriterGate {
public:
  void Close() {
    const std::lock_guard lock(mutex_);
    closed_ = true;
    entered_ = false;
  }
  void Open() {
    const std::lock_guard lock(mutex_);
    closed_ = false;
    changed_.notify_all();
  }
  void Pass() {
    std::unique_lock lock(mutex_);
    entered_ = true;
    changed_.notify_all();
    changed_.wait(lock, [&] { return !closed_; });
  }
  void AwaitWriter() {
    std::unique_lock lock(mutex_);
    assert(changed_.wait_for(lock, kDiskWriteHang, [&] { return entered_; }));
  }

private:
  std::mutex mutex_;
  std::condition_variable changed_;
  bool closed_{}, entered_{};
};

class GatedRunner final : public Runner {
public:
  std::shared_ptr<WriterGate> gate = std::make_shared<WriterGate>();
  // A write that passes the gate then fails for want of a stream.
  std::shared_ptr<std::atomic<bool>> fail =
      std::make_shared<std::atomic<bool>>(false);
  std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
      cache::ResourceLedger& ledger, std::size_t ram) const override {
    auto resources = Runner::CreateComponentCacheResources(ledger, ram);
    resources->background_stream = [gate = gate, fail = fail] {
      gate->Pass();
      if (*fail)
        throw std::runtime_error("no stream");
      return std::make_unique<FakeStream>(true);
    };
    return resources;
  }
};

// One root on disk and children a few tokens past it: the disk step keeps
// each child in RAM only, so its eviction demotes it. Every checkpoint takes
// one private block, so the pool's size says how many RAM holds.
struct Demotions {
  static constexpr std::size_t kRoot = 8;
  const TemporaryDirectory temp{"gufo-component-demotion-test"};
  TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                  .capacity_bytes = 1 << 26,
                                  .min_checkpoint_step_tokens = 2048};
  std::shared_ptr<GatedRunner> runner = std::make_shared<GatedRunner>();
  std::optional<ComponentTextCache> cache;

  explicit Demotions(std::size_t blocks) {
    runner->private_blocks = blocks;
    runner->check_capacity = true;
  }
  ~Demotions() { runner->gate->Open(); }
  void Start() {
    cache.emplace(runner, 1, std::size_t{4} << 20, disk);
    assert(Store(Root()));
    Settle();
  }
  static Tokens Root() {
    Tokens root(kRoot);
    std::iota(root.begin(), root.end(), 10);
    return root;
  }
  // Child `i`, `kRoot + i` tokens long, so log lines name it.
  static Tokens Child(std::size_t i) {
    auto tokens = Root();
    for (std::size_t n = 0; n < i; ++n)
      tokens.push_back(static_cast<TextRunnerToken>(1000 * i + n));
    return tokens;
  }
  static Tokens Other(std::size_t i, std::size_t size = 6) {
    Tokens tokens(size);
    std::iota(tokens.begin(), tokens.end(), 50000 + 100 * i);
    return tokens;
  }
  // False when the capture was refused.
  bool Store(const Tokens& prompt,
             SnapshotPurpose purpose = SnapshotPurpose::kContinuation) {
    auto lease = cache->Acquire(prompt, {}, {}, true, 0, true);
    auto& state = dynamic_cast<State&>(lease->state());
    const auto tail = std::span(prompt).subspan(lease->cached_tokens());
    if (!tail.empty())
      runner->adapter->Append(state.slot, tail, tail);
    bool stored = false;
    try {
      if (lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(), false,
                                    purpose, prompt)) {
        auto snapshot = lease->Capture();
        if (snapshot)
          stored =
              lease->PublishSnapshot(prompt, std::move(snapshot), false) != 0;
      }
    } catch (const std::exception&) {
    }
    dropped = lease->Metrics().dropped_demotions;
    lease->Invalidate();
    return stored;
  }
  void Settle() {
    const auto deadline = std::chrono::steady_clock::now() + kDiskWriteHang;
    while (cache->PersistenceStats()->pending) {
      assert(std::chrono::steady_clock::now() < deadline);
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
  // Tokens a fresh server restores for `prompt`, all of them from disk.
  std::size_t Restored(const Tokens& prompt) {
    auto lease = cache->Acquire(prompt, {}, {}, true, 0, true);
    const auto cached = lease->cached_tokens();
    lease->Invalidate();
    return cached;
  }
  void Restart() {
    cache.reset();
    runner = std::make_shared<GatedRunner>();
    cache.emplace(runner, 1, std::size_t{4} << 20, disk);
  }
  std::uint32_t dropped{};
};

std::vector<std::size_t> TokensOf(const std::string& log,
                                  std::string_view event) {
  std::vector<std::size_t> tokens;
  for (const auto& line : LogLines(log, event))
    tokens.push_back(std::stoul(line.substr(line.find(" tokens=") + 8)));
  return tokens;
}
}  // namespace

// The issue: a second checkpoint is evicted while the first one's write is
// held. One demotion holds its memory at a time, so the second is lost, and
// the log and the metrics say so.
TEST_CASE("EvictionDuringAPendingDemotionIsReported") {
  Demotions f(4);
  const auto log = CaptureCacheLog([&] {
    f.Start();
    for (std::size_t i = 1; i <= 3; ++i)
      assert(f.Store(f.Child(i)));
    f.Settle();
    f.runner->gate->Close();
    // The pool is full. Child 1 leaves and keeps its block for its write, so
    // child 2 leaves too, and its block is free at once.
    assert(f.Store(f.Child(4)));
    f.runner->gate->AwaitWriter();
    assert(f.dropped == 1);
    f.runner->gate->Open();
    f.Settle();
    // The write ended and freed child 1's block, which child 5 takes. The
    // next eviction, child 3, is demoted again.
    assert(f.Store(f.Child(5)));
    assert(f.dropped == 1);
    f.runner->gate->Close();
    assert(f.Store(f.Child(6)));
    f.runner->gate->AwaitWriter();
    f.runner->gate->Open();
    f.Restart();
  });
  const auto skipped = LogLines(log, "event=persistence_skipped");
  assert(!skipped.empty());
  assert(skipped[0].find("reason=demotion_pending tokens=10 source=demotion "
                         "checkpoint_id=") != std::string::npos);
  assert(skipped[0].find(" pending_checkpoint_id=") != std::string::npos);
  assert(f.Restored(f.Child(3)) == f.kRoot + 3);
  // Child 1 was demoted; only the root is left of child 2.
  assert(f.Restored(f.Child(1)) == f.kRoot + 1);
  assert(f.Restored(f.Child(2)) == f.kRoot);
}
// A checkpoint that is also on disk is not lost when it leaves RAM while a
// demotion is pending, so nothing is reported for it.
TEST_CASE("EvictionOfADiskCheckpointIsNotReported") {
  Demotions f(4);
  std::uint32_t before = 0;
  const auto log = CaptureCacheLog([&] {
    f.Start();
    for (std::size_t i = 1; i <= 3; ++i)
      assert(f.Store(f.Child(i)));
    f.Settle();
    f.runner->gate->Close();
    for (std::size_t i = 1; i <= 3; ++i)
      (void)f.Store(f.Other(i));
    before = f.dropped;
    f.runner->gate->Open();
    f.Settle();
  });
  const auto evicted = TokensOf(log, "event=retention action=2 reason=1 ");
  assert(std::ranges::count(evicted, f.kRoot) == 1);
  const auto skipped = TokensOf(log, "event=persistence_skipped");
  assert((skipped == std::vector<std::size_t>{10, 11}) && before == 2);
}
// A demotion whose disk job cannot reserve its metadata is lost too.
TEST_CASE("DemotionWithoutJobMetadataIsReported") {
  Demotions f(4);
  bool armed = false;
  const auto log = CaptureCacheLog(
      [&] {
        f.Start();
        for (std::size_t i = 1; i <= 3; ++i)
          assert(f.Store(f.Child(i)));
        f.Settle();
        assert(f.Store(f.Child(4)));
        f.Settle();
      },
      // The job's reservation is the first one after the eviction.
      [&](std::string_view line) {
        if (!armed &&
            line.find("event=retention action=2 reason=1 tokens=9 ") !=
                std::string_view::npos) {
          armed = true;
          f.runner->ledger->FailAfter(cache::LedgerStep::kReserve, 0);
        }
      });
  const auto skipped = LogLines(log, "event=persistence_skipped");
  assert(skipped.size() == 1 && f.dropped == 1);
  assert(skipped[0].find("reason=allocation tokens=9 source=demotion "
                         "checkpoint_id=") != std::string::npos);
}
// A demotion the queue accepted is lost when its write fails.
TEST_CASE("DemotionWhoseWriteFailsIsCounted") {
  Demotions f(4);
  const auto log = CaptureCacheLog([&] {
    f.Start();
    for (std::size_t i = 1; i <= 3; ++i)
      assert(f.Store(f.Child(i)));
    f.Settle();
    f.runner->gate->Close();
    assert(f.Store(f.Child(4)));
    f.runner->gate->AwaitWriter();
    // Child 2 found the slot taken; child 1's write is still held.
    assert(f.dropped == 1);
    *f.runner->fail = true;
    f.runner->gate->Open();
    f.Settle();
    *f.runner->fail = false;
    assert(f.Store(f.Child(5)));
    assert(f.dropped == 2);
  });
  const auto incomplete = TokensOf(log, "event=persistence_incomplete");
  assert((incomplete == std::vector<std::size_t>{9}));
}
// Two spaced prompts wait for the writer when RAM drops the end of the second
// one's turn. Its demotion must not take the place of the second prompt: the
// next turn renders that end differently, so it extends only the prompt
// (#2575). Holds after a restart, and while serving once RAM lost the prompt.
TEST_CASE("DemotionKeepsTheQueuedPromptBelowIt") {
  for (const bool restart : {true, false}) {
    CAPTURE(restart);
    Demotions f(4);
    f.disk.min_checkpoint_step_tokens = 4;
    f.Start();
    const auto extend = [](Tokens tokens, std::size_t n, int first) {
      for (std::size_t i = 0; i < n; ++i)
        tokens.push_back(static_cast<TextRunnerToken>(first + i));
      return tokens;
    };
    const auto anchor = extend(f.Root(), 4, 1000);
    const auto prompt = extend(anchor, 4, 2000);
    const auto end = extend(prompt, 1, 3000);
    const auto next = extend(prompt, 3, 4000);
    const auto log = CaptureCacheLog([&] {
      // The held write keeps the two prompts queued.
      f.runner->gate->Close();
      assert(f.Store(f.Other(1)));
      f.runner->gate->AwaitWriter();
      assert(f.Store(anchor));
      assert(f.Store(prompt));
      assert(f.Store(end));
      for (std::size_t i = 2; i <= 6; ++i)
        (void)f.Store(f.Other(i));
      f.runner->gate->Open();
      f.Settle();
      if (restart)
        f.Restart();
      else
        for (std::size_t i = 7; i <= 12; ++i) {
          // Reused, so RAM prefers it to the older conversation.
          (void)f.Store(f.Other(i));
          (void)f.Restored(f.Other(i));
          f.Settle();
        }
    });
    CAPTURE(log);
    const auto evicted = TokensOf(log, "event=retention action=2 reason=1 ");
    CHECK(std::ranges::count(evicted, end.size()) == 1);
    CHECK(std::ranges::count(evicted, prompt.size()) >= !restart);
    const auto written = TokensOf(log, "event=published");
    CHECK(std::ranges::count(written, prompt.size()) == 1);
    CHECK(std::ranges::count(written, end.size()) == 1);
    CHECK(f.Restored(next) == prompt.size());
  }
}
