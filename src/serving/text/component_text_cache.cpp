#include "src/serving/text/component_text_cache.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <new>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

#include "src/platform/crypto/sha256.hpp"
#include "src/platform/os/os_info.hpp"
#include "src/runtime/cache/disk_catalog.hpp"
#include "src/runtime/cache/disk_observers.hpp"
#include "src/runtime/cache/retention.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/runtime/mem/ledger.hpp"
#include "src/serving/text/component_cache_support.hpp"
#include "src/serving/text/frontier_text.hpp"
#include "src/serving/text/selection_partitions.hpp"
#include "src/serving/text/text_model_runner.hpp"
#if defined(ENGINE_ENABLE_HIP)
#include "src/runtime/hip/expert_stream/store.hpp"
#endif

namespace gufo::server {
namespace {
using namespace component_cache_detail;
using Partition = SelectionPartitions::Partition;
thread_local const ComponentTextCache::DiskMetadataTesting*
    disk_metadata_testing{};
thread_local const ComponentTextCache::WriteWaitTesting* write_wait_testing{};
thread_local const ComponentTextCache::DiskClockTesting* disk_clock_testing{};
// The checkpoint DiscardRetiredWrites is discarding on this thread: its
// completion runs inside DiscardPending, here, only when it was discarded.
thread_local std::uint64_t discarding_checkpoint{};
// The terms behind a claimed host ceiling (the last ceiling sample), with the
// sample's own ceiling when the claim differs: a runner clamped or raised it,
// or a later call sampled again (docs/internal/cache.md).
std::string CeilingTermsText(std::optional<std::size_t> claimed) {
  const auto sample = ext::LastSnapshotCeilingSample();
  if (!claimed || !sample)
    return {};
  std::string text = " " + ext::DescribeHostCeilingTerms(*sample);
  if (const auto own = ext::SnapshotCeilingBytes(*sample); own != *claimed)
    text += " sample_ceiling_bytes=" + std::to_string(own);
  return text;
}

// The backing a refused capture had and what stopped it growing: a refusal
// far below the budget is the host's reserve, not the budget (#1898). The
// committed bytes include those given back under host pressure, and the
// payload capacity sits below the budget by the metadata share.
std::string BackingFields(const cache::ComponentCacheResources& resources) {
  if (!resources.committed_backing_bytes)
    return {};
  const char* limit =
      resources.backing_limit ? resources.backing_limit() : nullptr;
  const auto bytes = [](const std::function<std::size_t()>& field) {
    return std::to_string(field ? field() : 0);
  };
  return " backing_committed_bytes=" +
         std::to_string(resources.committed_backing_bytes()) +
         " backing_surrendered_bytes=" +
         bytes(resources.surrendered_backing_bytes) +
         " backing_capacity_bytes=" + bytes(resources.backing_capacity_bytes) +
         " backing_limited=" + (limit ? limit : "none");
}
}  // namespace
struct ComponentTextCache::Impl {
  struct Entry {
    // Guard fallbacks outlive their slots. Idle pieces and capture/load work
    // obtain fresh one-completion leases from the shared transfer pool.
    std::unique_ptr<cache::Stream> preservation;
    std::unique_ptr<cache::LeasedSlot> slot;
    std::optional<cache::IndexEntryId> live;
    std::unique_ptr<cache::ExecutionHistory> history;
    // Identity of uninterrupted native execution; token equality alone does
    // not establish that a durable chunk belongs to this execution.
    std::shared_ptr<const void> branch;
    std::shared_ptr<const cache::DiskDescription> durable;
    // The live frontier's prompt, to tell whether any checkpoint covers it.
    std::vector<cache::Token> live_tokens;
    cache::Identity live_input;
    // The adapter selection its latest lease ran; null for stock.
    std::shared_ptr<const Partition> adapted;
    // Edges of replies within live_tokens, where a chat template trims
    // whitespace from message content: where a reply begins, and where it
    // ends or its final token begins. Kept across live continuations.
    std::vector<std::size_t> reply_starts, reply_ends;
    // Acquisition order; cold assignment replaces the oldest live frontier.
    std::uint64_t used{};
    bool busy{};
    // Pinned by ReserveState for a request about to continue this slot's live
    // frontier, until Acquire takes it or the ticket is destroyed.
    bool reserved{};
    bool frontier_active{};
    std::thread frontier_worker;
    // The session's shared-state account, when sessions share their
    // demand-mapped state (#715).
    std::shared_ptr<mem::StateAccount> account;
    // Disk writes that read this session's rows in place (Observe): the
    // tokens each covers, when it was captured and its checkpoint. Until a
    // write finishes, reclaim keeps those rows mapped and drops the frontier
    // last, and a cold acquire may wait for it (AwaitedWrites).
    struct ObservedWrite {
      std::weak_ptr<cache::BorrowedRows> rows;
      std::size_t tokens{};
      Clock::time_point captured;
      cache::CheckpointId checkpoint{};
    };
    std::vector<ObservedWrite> observed;
    // Consecutive waits for this slot's disk writes that ran out, and how
    // many more acquires of this slot that would wait skip it because of
    // them (AwaitWrites). Per slot, whichever conversation wrote: see
    // kWriteWaitBackoffSteps.
    std::uint32_t write_wait_timeouts{};
    std::uint32_t write_wait_skips{};
    // An acquire waits for this slot's disk writes (AwaitWrites): `busy` for
    // it alone, so the writer does not yield to it.
    bool write_waiting{};
  };
  // Disk writes still reading an entry's rows in place: the deepest one's
  // tokens and when the oldest was captured. Forgets finished and retired
  // writes. Requires mutex.
  struct PendingWrites {
    std::size_t tokens{};
    std::optional<Clock::time_point> since;
  };
  static PendingWrites ObservedWrites(Entry& e) {
    PendingWrites writes;
    std::erase_if(e.observed, [&](const Entry::ObservedWrite& write) {
      const auto rows = write.rows.lock();
      if (!rows || !rows->IsValid())
        return true;
      writes.tokens = std::max(writes.tokens, write.tokens);
      writes.since = writes.since ? std::min(*writes.since, write.captured)
                                  : write.captured;
      return false;
    });
    return writes;
  }
  // A frontier far beyond every checkpoint of its prompt is the only copy of
  // that work. Requires mutex.
  static constexpr std::size_t kUncoveredTokens = 4096;
  bool Uncovered(const Entry& e) const {
    if (!e.live || e.live_tokens.size() <= kUncoveredTokens)
      return false;
    return !index.HasCheckpoint(
        {Compatibility(e.adapted.get()), e.live_tokens,
         cache::InputIdentity(e.live_tokens.size(), e.live_input)},
        e.live_tokens.size() - kUncoveredTokens);
  }
  // Order in which idle slots give up what they hold, cheapest first: no
  // uncovered frontier, completed preservation, no live frontier, a shallow
  // one, then the least recently used. Requires mutex.
  using Rank = std::tuple<bool, bool, bool, bool, std::uint64_t>;
  Rank ColdRank(const Entry& e) const {
    return Rank{Uncovered(e), !e.slot->PreservationComplete(), bool(e.live),
                e.live_tokens.size() >= kUncoveredTokens, e.used};
  }
  // A disk write that a cold acquire of `e` would retire and that is worth
  // waiting for: its checkpoint, the tokens it covers, whether it is a prefix
  // of the prompt (`own`), its in-place component writes, the prefill its
  // publication saves beyond restoring it from disk, and when the queue took
  // it.
  struct WriteCandidate {
    cache::CheckpointId id;
    std::size_t tokens{};
    bool own{};
    std::size_t writes{};
    double saved{};
  };
  // The writes an acquire waits for: their checkpoints and in-place
  // component writes, the deepest-saving one's tokens and `own`, how long to
  // wait at most, and the acquire's lookup, to recheck what each saves as
  // writes settle (AwaitWrites).
  struct WriteWait {
    std::vector<cache::CheckpointId> ids;
    std::size_t writes{};
    std::size_t tokens{};
    bool own{};
    std::chrono::milliseconds limit{};
    cache::PrefixQuery query;
    std::uint64_t waited{};
  };
  auto DigestOf(const cache::Identity& tree) const {  // Reads no registry.
    return SelectionPartitions::DigestOf(identity, digest, tree);
  }
  // A disk-only capture reads its rows in place from the slot, so assigning
  // `e` to another prompt fails its queued write. A write is worth waiting
  // for when the prefill it saves exceeds the cost of restoring it from
  // disk. A prefix of the prompt in its selection saves the request's
  // prefill from its best restorable boundary in `found`; any other write
  // saves its own conversation's prefill past what is published or, in the
  // prompt's selection only, shared with the prompt. Skips `waited`, a write
  // the caller already waited for (the scheduler's publication wait), which
  // decided that waiting longer is not worth it. One candidate per
  // checkpoint, among `only` when given. Requires mutex.
  std::vector<WriteCandidate> WorthyWrites(
      Entry& e, const cache::PrefixQuery& query,
      const cache::PrefixLookup& found, std::uint64_t waited,
      const cache::CostEstimate& estimate,
      std::span<const cache::CheckpointId> only = {}) {
    (void)ObservedWrites(e);
    std::vector<std::pair<cache::CheckpointId, std::size_t>> checkpoints;
    for (const auto& write : e.observed) {
      if ((waited != 0 && write.checkpoint.value == waited) ||
          (!only.empty() &&
           std::ranges::find(only, write.checkpoint) == only.end()))
        continue;
      const auto known = std::ranges::find(
          checkpoints, write.checkpoint,
          &std::pair<cache::CheckpointId, std::size_t>::first);
      if (known != checkpoints.end())
        ++known->second;
      else
        checkpoints.emplace_back(write.checkpoint, 1);
    }
    const auto restorable = [](const cache::PrefixLookup& lookup,
                               std::size_t from) {
      for (const auto& candidate : lookup.candidates)
        if (!candidate.live && (candidate.checkpoint || candidate.durable))
          from = std::max<std::size_t>(from, candidate.boundary);
      return from;
    };
    const auto prompt = query.tokens;
    const std::size_t alignment = std::max<std::size_t>(
        1, runner->Descriptor().capabilities.prefill_alignment);
    const std::size_t best = restorable(found, 0);
    std::vector<WriteCandidate> worthy;
    for (const auto& [id, writes] : checkpoints) {
      const auto capture =
          std::ranges::find_if(pending_durable, [&](const auto& pending) {
            return pending && pending->manifest.checkpoint == id;
          });
      if (capture == pending_durable.end())
        continue;
      const auto& manifest = (*capture)->manifest;
      const auto& tokens = manifest.tokens;
      const bool same = manifest.compatibility == DigestOf(query.compatibility);
      const std::size_t common =
          same ? std::ranges::mismatch(tokens, prompt).in1 - tokens.begin() : 0;
      // No prefix across selections; Acquire skips unaligned interior ones.
      const bool own =
          query.reuse && same && common == tokens.size() &&
          manifest.input == At(query.input, tokens.size()) &&
          (manifest.purpose == cache::CheckpointPurpose::kGenerated ||
           tokens.size() % alignment == 0 || tokens.size() == prompt.size());
      const auto* compatibility = IdentityOf(manifest.compatibility);
      const std::size_t from =
          own ? best
          : compatibility
              ? restorable(index.Lookup({*compatibility, tokens,
                                         cache::InputIdentity(tokens.size(),
                                                              manifest.input)}),
                           common)
              : common;
      if (from >= tokens.size())
        continue;
      const double saved =
          estimate.PrefillSeconds(from, tokens.size()) -
          estimate.RestoreSeconds(PayloadBytes(manifest), true);
      if (saved > 0)
        worthy.push_back({id, tokens.size(), own, writes, saved});
    }
    return worthy;
  }
  // Writes the persistence queue runs before `id`'s, which it may take out
  // of submission order (PersistenceQueue::WritesAhead). Unknown (SIZE_MAX)
  // while the write is not queued, or waits on preservation or another
  // write. Requires mutex; the queue never calls back under its own lock.
  std::size_t WritesAhead(cache::CheckpointId id) const {
    return queue ? queue->WritesAhead(id) : SIZE_MAX;
  }
  // How long `candidate` alone is worth waiting for: its saving, within
  // kWriteWaitCap for a prefix of the prompt and other_write_wait_cap for
  // another conversation's write.
  double WaitSeconds(const WriteCandidate& candidate) const {
    const auto cap = candidate.own
                         ? std::chrono::duration<double>(kWriteWaitCap)
                         : std::chrono::duration<double>(other_write_wait_cap);
    return std::min(candidate.saved, cap.count());
  }
  // When the deepest saving is another conversation's, keeps its writes
  // only when the writer runs them now or next: a backlog behind them would
  // cost the request seconds and is evicted or retired anyway. Requires
  // mutex.
  void KeepNowOrNext(std::vector<WriteCandidate>& candidates) const {
    const auto deepest =
        std::ranges::max_element(candidates, {}, &WriteCandidate::saved);
    if (deepest != candidates.end() && !deepest->own)
      std::erase_if(candidates, [&](const WriteCandidate& candidate) {
        return !candidate.own && WritesAhead(candidate.id) > 1;
      });
  }
  // The writes worth waiting for before a cold acquire of `e` (WorthyWrites),
  // now or next when the deepest saving is another conversation's
  // (KeepNowOrNext). Each write is awaited within its own cap (WaitSeconds),
  // so a prefix of the prompt keeps kWriteWaitCap beside another
  // conversation's write: the limit is the longest. No cost model: no wait.
  // Requires mutex.
  std::optional<WriteWait> AwaitedWrites(Entry& e,
                                         const cache::PrefixQuery& query,
                                         const cache::PrefixLookup& found,
                                         std::uint64_t waited) {
    if (!queue)
      return std::nullopt;
    const auto estimate = resources->adapter->Cost();
    if (!estimate)
      return std::nullopt;
    auto candidates = WorthyWrites(e, query, found, waited, *estimate);
    KeepNowOrNext(candidates);
    if (candidates.empty())
      return std::nullopt;
    const auto& target =
        *std::ranges::max_element(candidates, {}, &WriteCandidate::saved);
    WriteWait wait;
    wait.tokens = target.tokens;
    wait.own = target.own;
    wait.query = query;
    wait.waited = waited;
    double seconds = 0;
    for (const auto& candidate : candidates) {
      wait.ids.push_back(candidate.id);
      wait.writes += candidate.writes;
      seconds = std::max(seconds, WaitSeconds(candidate));
    }
    wait.limit = std::chrono::milliseconds(
        static_cast<std::int64_t>(std::ceil(1000 * seconds)));
    return wait;
  }
  // Waits for `wait`'s writes with `e` held busy and `lock` released,
  // through `run_copies` when given: the wait touches no stream, so running
  // decoders keep stepping beside it. Without `run_copies`, or when the
  // runner keeps a short wait inline, the calling thread blocks. Each time
  // one of the writes settles, the wait rechecks what the rest still save
  // from what is published now, with AwaitedWrites' now-or-next rule: it
  // stops once none is left, and otherwise waits for each at most its
  // saving longer and within its own cap from the wait's start, never past
  // the wait's limit. After a wait runs out, the next 1, 3, 7, then
  // 15 acquires of `e` that would wait skip it, until one that waits finds a
  // write published. A failure to wait is logged; the acquire proceeds as if
  // it had timed out. False when cancelled. Requires `lock` on mutex; holds it
  // again on return.
  bool AwaitWrites(std::unique_lock<std::mutex>& lock, Entry& e,
                   const WriteWait& wait,
                   const std::function<bool()>& cancelled,
                   const RestoreRunner& run_copies) {
    const auto started = Clock::now();
    const auto log = [&](const char* outcome, std::string error = {}) {
      const auto line =
          "schema=component-cache-v1 event=disk_write_awaited tokens=" +
          std::to_string(wait.tokens) + " own=" + std::to_string(wait.own) +
          " writes=" + std::to_string(wait.writes) +
          " checkpoints=" + std::to_string(wait.ids.size()) +
          " limit_ms=" + std::to_string(wait.limit.count()) + " waited_ms=" +
          std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(
                             Clock::now() - started)
                             .count()) +
          " outcome=" + outcome;
      // Log outside the serving mutex; the caller selects again.
      lock.unlock();
      if (error.empty())
        Logger::Info("cache", line);
      else
        Logger::Warn("cache", line + " error=" + error);
      lock.lock();
    };
    if (e.write_wait_skips != 0) {
      --e.write_wait_skips;
      log("backoff");
      return true;
    }
    const auto unsettled = [&] {
      return std::ranges::count_if(pending_durable, [&](const auto& capture) {
        return capture &&
               std::ranges::find(wait.ids, capture->manifest.checkpoint) !=
                   wait.ids.end();
      });
    };
    e.busy = true;
    e.write_waiting = true;
    // Both change under mutex only.
    auto deadline = started + wait.limit;
    auto left = unsettled();
    bool needless = false;
    const auto done = [&] {
      const auto now_left = unsettled();
      if (now_left == 0)
        return true;
      if (now_left == left)
        return false;
      left = now_left;
      try {
        const auto estimate = resources->adapter->Cost();
        auto worthy =
            estimate ? WorthyWrites(e, wait.query, index.Lookup(wait.query),
                                    wait.waited, *estimate, wait.ids)
                     : std::vector<WriteCandidate>{};
        KeepNowOrNext(worthy);
        if (worthy.empty()) {
          needless = true;
          return true;
        }
        // Each write that is left keeps its own cap from the wait's start.
        const auto now = Clock::now();
        auto until = now;
        for (const auto& candidate : worthy) {
          const auto cap = candidate.own
                               ? std::chrono::milliseconds(kWriteWaitCap)
                               : other_write_wait_cap;
          until = std::max(
              until,
              std::min(
                  started + cap,
                  now + std::chrono::milliseconds(static_cast<std::int64_t>(
                            std::ceil(1000 * candidate.saved)))));
        }
        deadline = std::min(deadline, until);
      } catch (...) {
        // Keep waiting as decided.
      }
      return false;
    };
    bool stopped = false;
    const auto await = [&] {
      for (;;) {
        {
          std::unique_lock relock(mutex);
          if (write_settled.wait_until(
                  relock,
                  std::min(deadline,
                           Clock::now() + std::chrono::milliseconds(10)),
                  done) ||
              Clock::now() >= deadline)
            return;
        }
        // Outside the mutex: a cancellation check may take other locks.
        if (cancelled && cancelled()) {
          stopped = true;
          return;
        }
      }
    };
    lock.unlock();
    std::string error;
    try {
      if (run_copies)
        run_copies(
            std::chrono::duration_cast<std::chrono::microseconds>(wait.limit),
            await);
      else
        await();
    } catch (const std::exception& failure) {
      // Waiting is optional, as when AwaitedWrites throws: proceed.
      error = failure.what();
    } catch (...) {
      error = "unknown";
    }
    lock.lock();
    e.busy = false;
    e.write_waiting = false;
    const char* outcome = "failed";
    if (!error.empty())
      outcome = "error";
    else if (stopped)
      outcome = "cancelled";
    // A write that published and was evicted at once reads as failed.
    else if (catalog && std::ranges::any_of(wait.ids, [&](auto id) {
               return catalog->Find(id) != nullptr;
             }))
      outcome = "published";
    else if (!needless && unsettled() != 0)
      outcome = "timeout";
    if (outcome == std::string_view("timeout")) {
      e.write_wait_timeouts = std::min<std::uint32_t>(e.write_wait_timeouts + 1,
                                                      kWriteWaitBackoffSteps);
      e.write_wait_skips = (1U << e.write_wait_timeouts) - 1;
    } else if (outcome == std::string_view("published")) {
      e.write_wait_timeouts = 0;
    }
    log(outcome, std::move(error));
    return !stopped;
  }
  // A cold acquire or a state reclaim retired `e`'s rows: a queued write
  // that reads them in place would fail, but only after its admission
  // evicted disk checkpoints to make room. Discards those before they
  // start, outside mutex; one already writing fails as before. Only a write
  // DiscardPending discards logs `persistence_incomplete reason=retired`:
  // it completes on this thread, inside that call (discarding_checkpoint).
  // Optional: a failure leaves them to fail. A concurrent ObservedWrites(e),
  // as ReclaimState's runs over busy entries too, can erase the retired
  // rows between the retiring Acquire and this call; those writes are then
  // missed and fail after admission, as without the discard. So are rows
  // whose sources the queue moved to a descendant's write when it coalesced
  // theirs (PersistenceQueue): that write keeps another checkpoint ID. Rare
  // and benign: the discard only spares evictions.
  void DiscardRetiredWrites(Entry& e) noexcept {
    if (!queue)
      return;
    try {
      std::vector<cache::CheckpointId> ids;
      {
        const std::lock_guard guard(mutex);
        for (const auto& write : e.observed) {
          const auto rows = write.rows.lock();
          if (rows && !rows->IsValid() &&
              std::ranges::find(ids, write.checkpoint) == ids.end())
            ids.push_back(write.checkpoint);
        }
      }
      struct Discarding {
        explicit Discarding(cache::CheckpointId id) {
          discarding_checkpoint = id.value;
        }
        ~Discarding() { discarding_checkpoint = 0; }
        Discarding(const Discarding&) = delete;
        Discarding& operator=(const Discarding&) = delete;
      };
      for (const auto id : ids) {
        const Discarding discarding(id);
        (void)queue->DiscardPending(id);
      }
    } catch (...) {
    }
  }
  std::shared_ptr<TextModelRunner> runner;
  cache::ResourceLedger ledger;
  std::unique_ptr<ComponentCacheResources> resources;
  cache::Identity identity;
  cache::CompatibilityDigest digest;
  // Adapter selections' partitions; stock needs none. Under mutex.
  std::unique_ptr<SelectionPartitions> selections;
  const cache::Identity& Compatibility(const Partition* partition) const {
    return partition ? partition->identity : identity;
  }
  const cache::CompatibilityDigest& Digest(const Partition* partition) const {
    return partition ? partition->digest : digest;
  }
  // Stock's or a registered selection's tree; null for any other digest.
  const cache::Identity* IdentityOf(
      const cache::CompatibilityDigest& compatibility) const {
    if (compatibility == digest)
      return &identity;
    return selections ? selections->Find(compatibility) : nullptr;
  }
  // A selection's tree: stock's for none, null for an unregistered one.
  const cache::Identity* TreeOf(std::span<const std::uint8_t> selection) const {
    return IdentityOf(SelectionPartitions::DigestFor(digest, selection));
  }
  // A selection's partition, registered if new: an Acquire's, or a recovered
  // or published checkpoint's (Join), even if pruned while it was queued.
  std::shared_ptr<const Partition> Register(
      const cache::CompatibilityDigest& compatibility) {
    if (!selections)
      selections = std::make_unique<SelectionPartitions>(ledger, identity);
    return selections->Register(compatibility, index,
                                resources->adapter->Components());
  }
  const cache::Identity* Join(const cache::CompatibilityDigest& compatibility) {
    return compatibility == digest ? &identity
           : SelectionPartitions::Adapted(digest, compatibility)
               ? &Register(compatibility)->identity
               : nullptr;
  }
  cache::DiskFileId nonce{};
  Events events;
  // Durable descriptions in the index retain a Store facade until index and
  // retention teardown have finished using its publication pins.
  std::unique_ptr<cache::DiskStore> disk;
  cache::PrefixIndex index;
  cache::RetentionPolicy retention;
  mutable std::mutex mutex;
  std::condition_variable frontier_ready;
  std::vector<std::unique_ptr<Entry>> entries;
  std::uint64_t clock{};
  std::unique_ptr<cache::DiskCatalog> catalog;
  std::unique_ptr<cache::StreamedStore> streaming;
  std::unique_ptr<cache::PersistenceQueue> queue;
  // Disk checkpoints read into the page cache ahead of their restore
  // (WarmDisk). Stopped and joined first on teardown.
  struct Warmup {
    cache::CheckpointId id;
    std::uint64_t bytes{};
    std::shared_ptr<std::atomic<bool>> done;
    std::jthread thread;
  };
  std::mutex warm_mutex;
  std::vector<std::unique_ptr<Warmup>> warmups;
  // Payload bytes of disk restores admitted but not captured yet. Their
  // captures share no RAM chunks, so each needs backing for its whole
  // checkpoint, and a new restore must prepare for all of them.
  std::atomic<std::size_t> pending_capture_bytes{};
  static constexpr std::size_t kPersistenceDepth = 8;
  // Backing that disk captures copy through when the RAM cache is off. It
  // equals the small explicit budget used before off existed, and it retains
  // nothing.
  static constexpr std::size_t kDiskOnlyBackingBytes = std::size_t{512} << 20;
  // How long a disk-only capture waits for queued writes to release that
  // backing. Each write releases it within seconds; this bounds a stall.
  static constexpr std::chrono::seconds kStagingWait{20};
  // Signalled when a disk write completes, so waiting captures retry.
  std::mutex staging_mutex;
  std::condition_variable staging_released;
  // A cold acquire waits at most this long for disk writes that read the
  // slot it takes and save its own prompt's prefill (AwaitedWrites).
  // Admission waits meanwhile.
  static constexpr std::chrono::seconds kWriteWaitCap{5};
  // The cap for another conversation's writes, which the request switching
  // branches pays for without using. As of November 2026, Flash-Next
  // branch-switch replays (#1481) published a 2.1 GB side-branch write
  // about 0.9 s into such a wait, which kept a 34 s branch; the next one,
  // 585 tokens deeper, took 2 s more to save 0.375 s. A 2.8 GB write already
  // writing at about 0.4 GB/s published 2 s in, and the 5 s cap timed out
  // on the two queued behind it.
  static constexpr std::chrono::milliseconds kOtherWriteWaitCap{1500};
  // kOtherWriteWaitCap, or a test's WriteWaitTesting at construction.
  std::chrono::milliseconds other_write_wait_cap{
      write_wait_testing ? write_wait_testing->other_cap : kOtherWriteWaitCap};
  // After this many consecutive timeouts a slot's acquires wait at most
  // once in 2^kWriteWaitBackoffSteps (AwaitWrites): at most 5 s per 16
  // turns for a write that cannot finish in time. The count is per slot, not
  // per conversation, since it bounds how long admission stalls on that
  // slot's writes: one conversation's timeout also skips the next wait for
  // another's write on that slot, and a published wait for either resets
  // it. A lineage is no conversation key here: a turn whose write never
  // published and that prefills cold starts a new one, so keying by it would
  // lose the bound for exactly the writes that cannot finish. The timed-out
  // write's prefix identity survives that, but admission stalls per slot
  // whichever conversation's write it waits for.
  static constexpr std::uint32_t kWriteWaitBackoffSteps = 4;
  // Notified, without `mutex`, once a disk write's completion has published
  // or dropped it. Waits on `mutex`.
  std::condition_variable write_settled;
  // Queue ownership plus transient submissions before superseded callbacks
  // release their serving handles. No callback runs under the serving mutex.
  std::array<std::shared_ptr<const cache::Checkpoint>, 2 * kPersistenceDepth>
      pending;
  std::array<std::shared_ptr<DurableCapture>, 2 * kPersistenceDepth>
      pending_durable;
  // Numbers DurableCapture::queued as TrySubmit accepts each capture.
  std::uint64_t queued_sequence{};
  // Coverage of superseded captures whose shared sources the queue moved to
  // another write, while descendants hold it: that write pins itself there
  // when it publishes. Under mutex.
  std::vector<std::weak_ptr<ChunkCoverage>> handed_over;
  // Held from TrySubmit through numbering its write, so the cache numbers
  // writes in the queue's order. Taken before mutex, never under it:
  // TrySubmit runs superseded writes' completions, which take mutex.
  std::mutex submission_mutex;
  // Guarded back-pointer for RAII slot pins held in StateClaim::pinned_slot.
  struct LiveSelf {
    std::mutex mutex;
    Impl* impl{nullptr};
    explicit LiveSelf(Impl* p) noexcept : impl(p) {}
  };
  struct SlotPin {
    std::shared_ptr<LiveSelf> target;
    std::size_t slot{0};
    bool active{false};
    SlotPin(std::shared_ptr<LiveSelf> t, std::size_t s) noexcept
        : target(std::move(t)), slot(s), active(true) {}
    ~SlotPin() {
      if (!active || !target)
        return;
      const std::lock_guard outer(target->mutex);
      if (Impl* cache = target->impl) {
        const std::lock_guard lock(cache->mutex);
        cache->entries.at(slot)->reserved = false;
      }
    }
    SlotPin(const SlotPin&) = delete;
    SlotPin& operator=(const SlotPin&) = delete;
    void Disarm() noexcept { active = false; }
  };
  std::shared_ptr<LiveSelf> live_self{std::make_shared<LiveSelf>(this)};
  std::shared_ptr<SlotPin> PinSlotLocked(std::size_t slot) {
    entries.at(slot)->reserved = true;
    return std::make_shared<SlotPin>(live_self, slot);
  }
  // At most one pressure demotion may hold payload beyond logical removal.
  // A full queue or this occupied slot drops further victims immediately.
  std::shared_ptr<const cache::Checkpoint> demotion;
  cache::CheckpointId demotion_id{};
  std::size_t disk_capacity{}, disk_step{};
  // --cache-disk-max-age; zero keeps disk checkpoints until space is needed.
  std::chrono::seconds disk_max_age{};
  // RAM that disk checkpoint metadata may hold (cache::DiskMetadataAllowance).
  std::size_t disk_metadata_allowance{SIZE_MAX};
  // The cache's own RAM budget. The ledger limit adds what the slots pinned.
  // Zero when the RAM cache is off.
  std::size_t budget{};
  // RAM backing committed only to copy captures on their way to disk.
  std::size_t disk_backing{};
  bool ram_enabled{true};
  // A host-pressure episode was logged; cleared when the shortfall ends.
  bool host_pressure_reported{};  // Packed: sizeof(Impl) is charged.
  // This cache's own share of the state pages it may hold (see budget).
  std::size_t lender_grant{};
  // Checkpoints evicted so sessions could borrow their pages back.
  std::atomic<std::size_t> state_sheds{};
  // Candidates of in-flight RAM restores, under `mutex`. Their restores pin
  // the pages, so evicting them frees nothing, and the restored session needs
  // their records (#1432). Sheds leave them alone.
  std::vector<cache::CheckpointId> restoring;
  cache::ResourceCharge metadata;

  // Sizes a streamed model's expert cache once the sessions exist and the
  // prompt cache committed its backing: what the cache holds plus the memory it
  // may grow into (Store::AvailableBytes), less the runner's headroom and, in
  // host memory, the prompt-cache budget still to commit (`pending`, logged
  // with what the backing committed, which may be less than it prepared).
  void FitExpertCache(const TextRunnerExpertCacheClaim& claim,
                      std::size_t backing_bytes) const {
    if (!claim.store)
      return;
#if defined(ENGINE_ENABLE_HIP)
    // Commit the whole budget before the grant. Where registered pages are
    // charged to the device heap, later growth must also leave the heap's
    // dispatch reserve, which the filled expert cache does not leave: a
    // budget kept back for that growth would stay unused by either cache.
    const bool whole = resources->commit_backing &&
                       resources->prepare_capture &&
                       backing_bytes > cache::kPreparedBackingBytes;
    if (whole) {
      resources->prepare_capture(backing_bytes);
      if (resources->await_capture)
        resources->await_capture();
    }
    std::size_t prepared = 0;
    if (whole)
      prepared = backing_bytes;
    else if (resources->commit_backing)
      prepared = std::min(backing_bytes, cache::kPreparedBackingBytes);
    const std::uint64_t pending = backing_bytes - prepared;
    const std::uint64_t committed = resources->committed_backing_bytes
                                        ? resources->committed_backing_bytes()
                                        : prepared;
    const std::uint64_t cached = claim.store->GetStats().cache_bytes;
    const std::uint64_t available = claim.store->AvailableBytes();
    const std::uint64_t keep =
        claim.headroom_bytes + (claim.store->InDeviceMemory() ? 0 : pending);
    const std::uint64_t grant =
        available > keep ? cached + (available - keep)
                         : cached - std::min(cached, keep - available);
    Logger::Info(
        "cache",
        "schema=component-cache-v1 event=expert_cache_grant "
        "cached_bytes=" +
            std::to_string(cached) +
            " available_bytes=" + std::to_string(available) +
            " headroom_bytes=" + std::to_string(claim.headroom_bytes) +
            " prompt_cache_budget_bytes=" + std::to_string(budget) +
            " prompt_cache_committed_bytes=" + std::to_string(committed) +
            " prompt_cache_pending_bytes=" + std::to_string(pending) +
            " grant_bytes=" + std::to_string(grant));
    if (!claim.store->Fit(grant))
      Logger::Warn("cache",
                   "schema=component-cache-v1 event=expert_cache_fit_failed "
                   "grant_bytes=" +
                       std::to_string(grant));
#else
    (void)backing_bytes;
#endif
  }

  Impl(std::shared_ptr<TextModelRunner> runner, std::size_t count,
       std::size_t ram, std::size_t slot_ceiling,
       const std::optional<TextRunnerDiskCacheOptions>& options,
       bool automatic_ram, bool ram_on, TextRunnerExpertCacheClaim experts,
       std::function<std::size_t()> automatic_ram_limit)
      : runner(std::move(runner)),
        // Disk transfers lease one fixed pinned staging buffer: one piece for
        // writes, whose speed a larger piece does not change (#562), and
        // kDiskRestoreReaders pieces that restores read in parallel.
        // Off disables checkpoint retention, not metadata accounting. Disk
        // recovery and publication must admit their bookkeeping from startup.
        // Persistence pins remain bounded by the disk-capture backing pool.
        ledger([&]() -> cache::ResourceLimits {
          const auto staging = options ? cache::kDefaultDiskStagingBytes : 0;
          if (ram_on)
            return {slot_ceiling + staging, slot_ceiling, staging,
                    slot_ceiling};
          const auto unlimited = std::numeric_limits<std::size_t>::max();
          return {unlimited, unlimited, staging, kDiskOnlyBackingBytes};
        }()),
        resources(this->runner->CreateComponentCacheResourcesForSessions(
            ledger, ram, count)),
        identity(OnThisDevice(*resources->adapter)),
        index(ledger),
        retention(ledger, index, &events),
        ram_enabled(ram_on) {
    metadata = ledger.Reserve(cache::ResourceCategory::kMetadata, sizeof(Impl))
                   .Convert();
    crypto::Sha256Hasher hash;
    hash.Update(identity);
    digest = hash.Finish();
    if (!platform::FillRandomBytes(nonce))
      throw std::runtime_error("cannot obtain cache publication nonce");
    index.Register(identity, resources->adapter->Components(), digest);
    // Recovered checkpoints hand their tokens straight to the catalog's
    // tries as the store decodes them; the catalog takes them over below.
    std::optional<cache::DiskCatalogTokens> recovered_tokens;
    if (options) {
      const auto row_bytes =
          cache::MinimumStagingBytes(resources->adapter->Components());
      // Writes move one staging piece at a time, whole rows per piece.
      if (std::min(ledger.Limits().staging_bytes,
                   cache::kDiskStagingPieceBytes) < row_bytes)
        throw std::logic_error("a " + std::to_string(row_bytes) +
                               "-byte cache row exceeds the disk staging "
                               "piece");
      if (options->staging_capacity_bytes)
        Logger::Warn("cache",
                     "schema=component-cache-v1 event=option_ignored "
                     "option=--cache-disk-staging-bytes requested_bytes=" +
                         std::to_string(options->staging_capacity_bytes) +
                         " staging_capacity_bytes=" +
                         std::to_string(ledger.Limits().staging_bytes));
      // Take directory ownership before slots and backing commit, so a
      // second server fails without claiming its RAM budget first.
      // Disk checkpoint tokens live only in the catalog's and the index's
      // tries; publications release the store's copy once indexed (#1329).
      recovered_tokens.emplace(ledger);
      disk = std::make_unique<cache::DiskStore>(
          ledger, options->directory, options->capacity_bytes,
          cache::DiskTokenStorage::kSeparate, recovered_tokens->Sink());
    }
    for (std::size_t i = 0; i < count; ++i) {
      auto entry = std::make_unique<Entry>();
      entry->preservation = Stream();
      entry->slot = std::make_unique<cache::LeasedSlot>(
          ledger, *resources->adapter, *entry->preservation,
          cache::SlotId{i + 1},
          cache::IdleSpillConfig{1ULL << 20, resources->stream,
                                 [this] {
                                   const std::lock_guard lock(mutex);
                                   return std::ranges::none_of(
                                       entries,
                                       [](const auto& e) { return e->busy; });
                                 },
                                 resources->reassignment_batch_size});
      entries.push_back(std::move(entry));
    }
    // Sessions that share their demand-mapped state (#715): learn each
    // session's account now, so admission can size and reclaim state before
    // a slot is chosen. Leasing an unused slot only creates it.
    if (mem::StateLedger::Process().PromiseCap() != 0)
      for (auto& entry : entries) {
        auto lease = entry->slot->Acquire();
        entry->account =
            this->runner
                ->BindComponentState(*resources->adapter, lease.Execution())
                ->state_account();
      }
    std::size_t automatic_bytes{}, max_bytes{}, slot_pinned_bytes{};
    std::size_t owned_manifest_bytes{};
    // RAM cache limit for a runner that pins its slots; computed before the
    // branch below so a short host refuses the load before anything commits.
    std::size_t pinned{}, limit{}, borrowable{}, own_grant{};
    if (ram_enabled && resources->commit_backing) {
      const auto claim = this->runner->ResourceClaim();
      // This observation is after slots and disk recovery allocated. Pinned
      // slots sit above the cache budget; recovered manifest vectors are
      // already inside it. Compare only the budget's remaining obligations
      // with remaining host headroom. Neither ledger reservations nor its
      // converted overhead estimates establish materialized storage.
      pinned = resources->pinned_bytes ? resources->pinned_bytes() : 0;
      // Recovered tokens sit in the catalog's tries instead of manifests.
      owned_manifest_bytes = disk
                                 ? SaturatingAdd(disk->OwnedManifestBytes(),
                                                 recovered_tokens->TokenBytes())
                                 : 0;
      const auto measured = AutomaticRetainedBytes(claim, count);
      const auto owned = SaturatingAdd(pinned, owned_manifest_bytes);
      // Promised but unwritten session state the cache may borrow; its
      // pages go back to the sessions on demand. Zero without lending.
      borrowable = mem::StateLedger::Process().BorrowableBytes();
      const auto automatic =
          SaturatingAdd(SaturatingAdd(measured, owned / 2), borrowable);
      const auto host_ceiling =
          claim.retained_snapshot_ceiling_bytes.value_or(measured);
      const auto ceiling =
          SaturatingAdd(SaturatingAdd(host_ceiling, owned), borrowable);
      // A configured host reserve replaces the automatic cap: the cache
      // takes what the reserve leaves.
      automatic_bytes =
          mem::HostReserveConfigured()
              ? automatic
              : std::min(TextRunnerRamCacheOptions::kAutomaticMaxBytes,
                         automatic);
      // Staging is pinned host memory too, so the host keeps its reserve
      // only if both fit under the ceiling.
      const auto staging = ledger.Limits().staging_bytes;
      const auto requested = ram;
      max_bytes = ceiling > staging ? ceiling - staging : 0;
      ram = std::min(ram, max_bytes);
      // A bound from outside this host, asked now that the slots exist: a
      // TP2 rank 0 waits here for what rank 1's store can hold.
      const auto outside = automatic_ram && automatic_ram_limit
                               ? automatic_ram_limit()
                               : std::numeric_limits<std::size_t>::max();
      if (automatic_ram) {
        if (outside < std::min(ram, automatic))
          Logger::Info("cache",
                       "schema=component-cache-v1 event=ram_cache_limited "
                       "automatic_bytes=" +
                           std::to_string(std::min(ram, automatic)) +
                           " limit_bytes=" + std::to_string(outside));
        ram = std::min({ram, automatic, outside});
      }
      // Within the host ceiling and the limit the slots allocated under. Other
      // charges above the budget are refused here, as without pins.
      limit = std::min(
          {SaturatingAdd(ram, pinned), max_bytes, ledger.Limits().ram_bytes});
      const auto charged = ledger.Snapshot().ram_bytes;
      const auto granted = std::min(ram, limit > pinned ? limit - pinned : 0);
      // The same grant without borrowing: the cache's own share.
      if (borrowable) {
        const auto own_max =
            max_bytes > borrowable ? max_bytes - borrowable : 0;
        auto own = std::min(requested, own_max);
        if (automatic_ram)
          own = std::min({own, automatic - borrowable, outside});
        const auto own_limit = std::min(
            {SaturatingAdd(own, pinned), own_max, ledger.Limits().ram_bytes});
        own_grant = std::min(own, own_limit > pinned ? own_limit - pinned : 0);
      }
      Logger::Info(
          "cache",
          "schema=component-cache-v1 event=ram_admission "
          "requested_bytes=" +
              std::to_string(requested) +
              " host_ceiling_bytes=" + std::to_string(host_ceiling) +
              CeilingTermsText(claim.retained_snapshot_ceiling_bytes) +
              " owned_manifest_bytes=" + std::to_string(owned_manifest_bytes) +
              " slot_pinned_bytes=" + std::to_string(pinned) +
              " staging_capacity_bytes=" + std::to_string(staging) +
              " ledger_ram_bytes=" + std::to_string(charged) +
              " borrowable_bytes=" + std::to_string(borrowable) +
              " proposed_grant_bytes=" + std::to_string(granted) +
              " additional_bytes=" +
              std::to_string(SaturatingAdd(
                  granted - std::min(granted, owned_manifest_bytes), staging)));
      // The ceiling is measured after the slots allocated. When they leave
      // no RAM for the cache above the host reserve, refuse the load with
      // the remedies instead of serving without the cache the user expects
      // (#1053). An explicit budget below the other charges is the
      // operator's setting, not the host's state.
      const bool host_bound = automatic_ram || ram < requested;
      const bool outside_bound = automatic_ram && outside < automatic;
      if (outside_bound && (!granted || limit < charged))
        throw std::runtime_error(
            "the TP peer can hold " + std::to_string(outside) +
            " bytes of prompt cache, below the " + std::to_string(charged) +
            " bytes this cache already holds for its sessions and metadata: "
            "free host memory on the peer, or run both ranks with "
            "--cache-ram-bytes off");
      if (max_bytes < charged || !granted || (limit < charged && host_bound)) {
        Logger::Warn("cache",
                     "schema=component-cache-v1 event=ram_cache_refused "
                     "sessions=" +
                         std::to_string(count) + " " +
                         ext::DescribeHostMemory(ext::SampleHostMemory()));
        throw std::runtime_error(HostReserveMessage(
            count, requested, max_bytes > pinned ? max_bytes - pinned : 0));
      }
      if (limit < charged)
        throw std::runtime_error(
            "--cache-ram-bytes " + std::to_string(requested) +
            " is below the " + std::to_string(charged) +
            " bytes the cache already holds for its sessions and metadata");
    }
    if (!ram_enabled) {
      // Only disk captures copy through backing, so without a disk cache no
      // pool exists.
      ram = options ? kDiskOnlyBackingBytes : 0;
      disk_backing = ram;
      slot_pinned_bytes =
          resources->pinned_bytes ? resources->pinned_bytes() : 0;
      if (resources->commit_backing) {
        if (ram) {
          // The staging backing is all the cache's own: no part of it stands
          // for promised session state, and it lends no pages (#1260).
          lender_grant = ram;
          mem::StateLedger::Process().AddLenderGrant(lender_grant);
          resources->commit_backing(ram);
        } else {
          // No pool exists, so a payload allocation must fail, not crash.
          resources->prepare_prefill = nullptr;
          resources->prepare_capture = nullptr;
          resources->await_capture = nullptr;
          resources->can_capture = nullptr;
          resources->allocate =
              [](const cache::PayloadRequest&) -> ComponentCaptureBuffer {
            throw cache::ResourceExhausted();
          };
        }
      }
    } else if (resources->commit_backing) {
      const auto staging = ledger.Limits().staging_bytes;
      ledger.ConstrainLimits({limit + staging, limit, staging, limit});
      ram = std::min(ram, limit > pinned ? limit - pinned : 0);
      // Cache pages up to the grant it would have had without borrowing are
      // its own; only those beyond it stand for promised session state. The
      // backing reads it while committing.
      lender_grant = borrowable ? std::min(own_grant, ram) : ram;
      mem::StateLedger::Process().AddLenderGrant(lender_grant);
      resources->commit_backing(ram);
      slot_pinned_bytes = pinned;
    } else {
      // Slots allocated under the host ceiling; return to the budget. This
      // ignores pinned_bytes: a runner that pins must commit backing.
      const auto staging = ledger.Limits().staging_bytes;
      ledger.ConstrainLimits({ram + staging, ram, staging, ram});
    }
    budget = ram_enabled ? ram : 0;
    FitExpertCache(experts, ram);
    if (options) {
      const auto* testing = disk_metadata_testing;
      disk_metadata_allowance = testing ? testing->allowance_bytes
                                        : cache::DiskMetadataAllowance(budget);
      catalog = std::make_unique<cache::DiskCatalog>(
          ledger, *disk, index, options->capacity_bytes,
          disk_metadata_allowance, &*recovered_tokens,
          disk_clock_testing ? disk_clock_testing->clock
                             : cache::DiskWallClock{});
      recovered_tokens.reset();
      if (testing && testing->recovered)
        testing->recovered(*disk);
      // What is too old leaves before either trim ranks what is left, and
      // before indexing, like the metadata trim below.
      disk_max_age = options->max_age;
      (void)RetireAgedDisk();
      // Recovered checkpoints over the allowance retire before indexing, so
      // their index records are never charged; orphan reclamation has not
      // started yet, so no wait is needed.
      if (const auto evicted = catalog->FitMetadata([](const auto& eviction) {
            (void)LogDiskEviction(eviction, "metadata");
          })) {
        Logger::Info(
            "cache",
            "schema=component-cache-v1 event=disk_evicted "
            "reason=metadata entries=" +
                std::to_string(evicted) +
                " metadata_bytes=" + std::to_string(catalog->MetadataBytes()) +
                " allowance_bytes=" + std::to_string(disk_metadata_allowance));
      }
      if (catalog->MetadataBytes() > disk_metadata_allowance)
        Logger::Warn(
            "cache",
            "schema=component-cache-v1 "
            "event=disk_over_metadata_allowance metadata_bytes=" +
                std::to_string(catalog->MetadataBytes()) +
                " allowance_bytes=" + std::to_string(disk_metadata_allowance));
      for (const auto& durable : disk->Entries()) {
        cache::ExecutionHistory::ObserveDurableId(
            durable.Manifest().checkpoint);
        const auto* compatibility = Join(durable.Manifest().compatibility);
        if (!compatibility)
          continue;
        // The store holds no recovered tokens: rebuild each from the
        // catalog's trie, one checkpoint at a time.
        const auto id = durable.Manifest().checkpoint;
        (void)catalog->VisitTokens(id, [&](std::span<const cache::Token> t) {
          (void)index.Insert(*compatibility, catalog->Find(id), t);
        });
      }
      streaming = std::make_unique<cache::StreamedStore>(
          ledger, *disk, ledger.Limits().staging_bytes, resources->staging,
          resources->stream);
      streaming->SetStreamClasses(resources->background_stream,
                                  resources->restore_stream);
      disk_capacity = options->capacity_bytes;
      disk_step = options->min_checkpoint_step_tokens;
      // The adapter's disk-tier observers, when it has any.
      cache::DiskObservers disk_observers;
      if (const auto* observed = dynamic_cast<const cache::DiskObserved*>(
              resources->adapter.get()))
        disk_observers = observed->DiskTierObservers();
      if (disk_observers.removed)
        disk->SetRemovalObserver(disk_observers.removed);
      disk->ReclaimOrphans();
      if (disk->Stats().managed_bytes > disk_capacity) {
        // A lowered --cache-disk-bytes keeps its meaning: reclaim orphans and
        // temporaries first, then evict the oldest checkpoints by creation
        // (startup has no use history) to fit.
        disk->WaitForReclamation();
        std::size_t evicted{};
        while (disk->Stats().managed_bytes > disk_capacity &&
               catalog->EvictOne())
          ++evicted;
        const auto managed = disk->Stats().managed_bytes;
        const auto fields = " managed_bytes=" + std::to_string(managed) +
                            " capacity_bytes=" + std::to_string(disk_capacity);
        if (evicted)
          Logger::Info("cache",
                       "schema=component-cache-v1 event=disk_evicted "
                       "reason=budget entries=" +
                           std::to_string(evicted) + fields);
        if (managed > disk_capacity)
          Logger::Warn(
              "cache",
              "schema=component-cache-v1 event=disk_over_budget" + fields);
      }
      if (disk_observers.opened)
        disk_observers.opened(*disk);
      queue = std::make_unique<cache::PersistenceQueue>(
          ledger, *streaming, kPersistenceDepth, ram,
          // The writer does not yield to a slot that is busy only because
          // an acquire waits for its writes, but still yields to other busy
          // sessions, as long as it would without the wait (yield_limit):
          // decoders running beside the wait keep their ITL. The yield
          // window starts when the writer takes a job, so the awaited write,
          // and each one queued ahead of it, may still yield up to
          // yield_limit to other busy sessions: under concurrent decode, a
          // wait with a shorter limit may time out, inline ones included,
          // though those sessions cannot step then. Idle preservation of
          // other slots (IdleSpillConfig) still pauses while the waiting
          // slot is busy: at most kWriteWaitCap, and resuming it would
          // compete with the write.
          [this] {
            const std::lock_guard lock(mutex);
            return std::ranges::none_of(entries, [](const auto& entry) {
              return entry->busy && !entry->write_waiting;
            });
          },
          [this, published = std::move(disk_observers.published)](
              cache::CheckpointId id, bool success) {
            // The job still holds its sources here.
            if (success && published) {
              try {
                published(*disk, id);
              } catch (const std::exception& exception) {
                Logger::Warn("cache",
                             std::string("event=disk_published_observer_failed "
                                         "reason=") +
                                 exception.what());
              } catch (...) {
                Logger::Warn("cache", "event=disk_published_observer_failed");
              }
            }
            // The job releases its staged backing as it completes; waiting
            // captures also poll, so this only shortens their wait.
            staging_released.notify_all();
            // Wake acquires waiting for this write after it left
            // pending_durable and, on success, was tracked and indexed.
            struct Settled {
              std::condition_variable& settled;
              ~Settled() { settled.notify_all(); }
            } const settled{write_settled};
            if (success)
              WaitForDiskReclamation();
            const std::lock_guard lock(mutex);
            const bool was_demoted = id == demotion_id;
            if (was_demoted)
              demotion_id = {};
            std::size_t tokens = 0;
            std::optional<cache::CompatibilityDigest> partition;
            for (auto& checkpoint : pending)
              if (checkpoint && checkpoint->Id() == id) {
                tokens = checkpoint->Tokens().size();
                partition = DigestOf(checkpoint->Compatibility());
                checkpoint.reset();
              }
            std::shared_ptr<DurableCapture> completed;
            for (auto& capture : pending_durable)
              if (capture && capture->manifest.checkpoint == id) {
                completed = capture;
                tokens = capture->manifest.tokens.size();
                partition = capture->manifest.compatibility;
                capture.reset();
              }
            // Its descendants hold what they need of its coverage.
            struct LetGo {
              DurableCapture* capture;
              ~LetGo() {
                if (capture) {
                  capture->inherits.reset();
                  capture->coverage.reset();
                }
              }
            } const let_go{completed.get()};
            // Once tracked and indexed, the publication's tokens live only
            // in the catalog's and the index's tries; release the store's
            // copy on every exit, including a failed Track.
            struct ReleaseTokens {
              cache::DiskStore& store;
              cache::CheckpointId id;
              ~ReleaseTokens() { store.ReleaseTokens(id); }
            } const release{*disk, id};
            if (!success) {
              if (completed && completed->coverage &&
                  completed->coverage.use_count() > 1 &&
                  !std::ranges::all_of(completed->coverage->provides,
                                       &cache::PersistenceDependency::Lost)) {
                try {
                  std::erase_if(handed_over,
                                [](const auto& c) { return c.expired(); });
                  handed_over.push_back(completed->coverage);
                } catch (const std::bad_alloc&) {
                  // Optional: an unpinned descendant write may fail.
                }
              }
              Logger::Info(
                  "cache",
                  "schema=component-cache-v1 event=persistence_incomplete "
                  "checkpoint_id=" +
                      std::to_string(id.value) +
                      " tokens=" + std::to_string(tokens) +
                      (id.value == discarding_checkpoint ? " reason=retired"
                                                         : ""));
              return;
            }
            // Rejoin its selection's partition before tracking: one pruned
            // while the write was queued registers again. When that does not
            // fit, the publication stays untracked, as after a failed Track,
            // and restart recovers it.
            const auto* compatibility = partition ? Join(*partition) : nullptr;
            // Over the metadata allowance, older checkpoints retire first.
            catalog->Track(id, [](const auto& eviction) {
              (void)LogDiskEviction(eviction, "metadata");
            });
            if (catalog->MetadataBytes() > catalog->MetadataAllowance())
              Logger::Warn(
                  "cache",
                  "schema=component-cache-v1 "
                  "event=disk_metadata_retirement_skipped metadata_bytes=" +
                      std::to_string(catalog->MetadataBytes()) +
                      " allowance_bytes=" +
                      std::to_string(catalog->MetadataAllowance()));
            if (const auto description = catalog->Find(id)) {
              const auto count = description->TokenCount();
              // Captures that inherit this write's chunks, written or not,
              // now keep it alone from eviction until they finish. A capture
              // whose chunks it wrote for a superseded ancestor pins it too.
              // Optional: without the pin, such a write fails, never
              // publishes a missing chunk.
              try {
                if (auto pin = description->Pin()) {
                  if (completed && completed->coverage &&
                      completed->coverage.use_count() > 1) {
                    std::vector<cache::DiskReadPin> pins{pin};
                    completed->coverage->pins.swap(pins);
                    completed->coverage->pending.reset();
                  }
                  const auto wrote = [&](const auto& dependencies) {
                    return std::ranges::any_of(
                        dependencies, [&](const auto& dependency) {
                          return dependency.Writer() == id;
                        });
                  };
                  for (auto& capture : pending_durable)
                    if (capture && capture->inherits &&
                        wrote(capture->dependencies))
                      capture->inherits->pins.push_back(pin);
                  for (const auto& weak : handed_over)
                    if (const auto coverage = weak.lock();
                        coverage && wrote(coverage->provides))
                      coverage->pins.push_back(pin);
                  std::erase_if(handed_over,
                                [](const auto& c) { return c.expired(); });
                }
              } catch (const std::bad_alloc&) {
              }
              if (completed)
                for (auto& entry : entries)
                  if (entry->branch == completed->branch &&
                      (!entry->durable || entry->durable->TokenCount() < count))
                    entry->durable = description;
              auto found =
                  compatibility
                      ? index.Lookup(
                            {*compatibility, description->Tokens(),
                             cache::InputIdentity(
                                 count, description->Manifest().input)})
                      : cache::PrefixLookup{};
              bool attached = false;
              for (const auto& candidate : found.candidates) {
                if (candidate.checkpoint && candidate.checkpoint->Id() == id) {
                  index.AttachDurable(candidate.entry, description);
                  attached = true;
                }
              }
              if (!attached && compatibility)
                (void)index.Insert(*compatibility, description);
              std::size_t prior = 0;
              for (const auto& candidate : found.candidates)
                if (candidate.boundary < count && Published(candidate) &&
                    SpacedCheckpoint(candidate))
                  prior = std::max(
                      prior, static_cast<std::size_t>(candidate.boundary));
              const bool spacing_exempt =
                  description->Manifest().purpose ==
                      cache::CheckpointPurpose::kGenerated ||
                  description->Manifest().purpose ==
                      cache::CheckpointPurpose::kLearned ||
                  (was_demoted && prior && count - prior < disk_step);
              Logger::Info(
                  "cache",
                  "schema=component-cache-v1 event=published tokens=" +
                      std::to_string(count) + " checkpoint_id=" +
                      std::to_string(id.value) + " purpose=" +
                      std::to_string(static_cast<unsigned>(
                          description->Manifest().purpose)) +
                      " spacing_exempt=" + std::to_string(spacing_exempt) +
                      " payload_bytes=" +
                      std::to_string(PayloadBytes(description->Manifest())));
            }
          },
          [this](const cache::DiskManifest& manifest) {
            // A checkpoint larger than the entire disk budget cannot be
            // admitted by deleting other conversations.
            const auto bytes = PayloadBytes(manifest);
            if (bytes > disk_capacity)
              return false;
            WaitForDiskReclamation();
            const std::lock_guard lock(mutex);
            return LogDiskEviction(catalog->EvictOne(&manifest), "admission");
          });
    }
    if (queue && ram_enabled)
      retention.SetDemotion([this](auto checkpoint) {
        if (!demotion_id.value &&
            checkpoint->Purpose() != cache::CheckpointPurpose::kGrid &&
            !OnDisk(*checkpoint)) {
          demotion_id = checkpoint->Id();
          demotion = std::move(checkpoint);
        }
      });
    if (ram_enabled && !automatic_ram)
      WarnBudgetBelowContext();
    Logger::Info(
        "cache",
        "schema=component-cache-v1 event=configured sessions=" +
            std::to_string(count) + " snapshot_entries=128 capacity_bytes=" +
            std::to_string(budget) + " staging_capacity_bytes=" +
            std::to_string(ledger.Limits().staging_bytes) +
            " automatic_bytes=" + std::to_string(automatic_bytes) +
            " max_bytes=" + std::to_string(max_bytes) +
            " disk_capacity_bytes=" + std::to_string(disk_capacity) +
            // Zero: no allowance (no disk cache, or the RAM cache is off).
            " disk_metadata_allowance_bytes=" +
            std::to_string(disk_metadata_allowance == SIZE_MAX
                               ? 0
                               : disk_metadata_allowance) +
            " slot_pinned_bytes=" + std::to_string(slot_pinned_bytes) +
            " owned_manifest_bytes=" + std::to_string(owned_manifest_bytes) +
            " ram_cache=" + (ram_enabled ? "on" : "off") +
            " disk_backing_bytes=" + std::to_string(disk_backing) +
            " borrowable_bytes=" + std::to_string(borrowable) +
            " own_grant_bytes=" + std::to_string(lender_grant));
    // Sessions that need pages back while the host is at its floor evict
    // checkpoints here, as capture pressure does: the state pool's thread
    // then maps the freed pages into the session (no new memory).
    if (ram_enabled && resources->set_shed)
      resources->set_shed([this] {
        DiscardUnusedFrontierWrites();
        bool reclaimed;
        {
          const std::lock_guard lock(mutex);
          cache::RetentionRequest request;
          request.protected_checkpoints = restoring;
          reclaimed = retention.Reclaim(request);
        }
        DrainDemotion();
        if (reclaimed)
          ++state_sheds;
        return reclaimed;
      });
  }
  ~Impl() {
    {
      const std::lock_guard outer(live_self->mutex);
      live_self->impl = nullptr;
    }
    {
      decltype(warmups) stopped;
      {
        const std::lock_guard lock(warm_mutex);
        stopped.swap(warmups);
      }
    }
    if (resources->set_shed) {
      resources->set_shed(nullptr);
      Logger::Info("cache",
                   "schema=component-cache-v1 event=state_lending sheds=" +
                       std::to_string(state_sheds.load()));
    }
    if (lender_grant)
      mem::StateLedger::Process().RemoveLenderGrant(lender_grant);
    for (auto& entry : entries)
      if (entry->frontier_worker.joinable())
        entry->frontier_worker.join();
    retention.SetDemotion({});
    DrainDemotion();
    // Settle immutable-source readers before slots/resources/index unwind.
    if (queue)
      queue->Drain();
    WaitForDiskReclamation();
    if (catalog) {
      if (const auto skipped = catalog->FlushUses())
        Logger::Warn("cache",
                     "schema=component-cache-v1 "
                     "event=disk_use_history_flush_skipped entries=" +
                         std::to_string(skipped));
    }
    for (auto& entry : entries)
      entry->slot->StopIdleSpill();
  }
  // The store reports a failed startup reclamation to every waiter: warn
  // once.
  std::atomic<bool> reclamation_failure_logged{};
  std::size_t RetireAgedDisk() {
    if (!catalog || disk_max_age.count() <= 0)
      return 0;
    WaitForDiskReclamation();
    const std::lock_guard lock(mutex);
    const auto retired =
        catalog->RetireUnusedFor(disk_max_age, [](const auto& eviction) {
          (void)LogDiskEviction(eviction, "max_age");
        });
    if (retired)
      Logger::Info("cache",
                   "schema=component-cache-v1 event=disk_evicted "
                   "reason=max_age entries=" +
                       std::to_string(retired) +
                       " max_age_s=" + std::to_string(disk_max_age.count()));
    return retired;
  }
  void WaitForDiskReclamation() {
    if (!disk)
      return;
    try {
      disk->WaitForReclamation();
    } catch (const std::exception& error) {
      if (reclamation_failure_logged.exchange(true))
        return;
      Logger::Warn("cache", std::string("schema=component-cache-v1 "
                                        "event=disk_reclamation_failed "
                                        "reason=") +
                                error.what());
    }
  }
  std::unique_ptr<cache::Stream> Stream() {
    auto stream = resources->stream();
    if (!stream)
      throw std::runtime_error("component cache transfer pool exhausted");
    return stream;
  }
  cache::DiskFileId File(std::uint64_t kind, std::uint64_t id) const {
    crypto::Sha256Hasher hash;
    hash.Update(nonce);
    std::array<std::uint8_t, 16> suffix{};
    for (std::size_t i = 0; i < 8; ++i) {
      suffix[i] = static_cast<std::uint8_t>(kind >> (8 * i));
      suffix[8 + i] = static_cast<std::uint8_t>(id >> (8 * i));
    }
    hash.Update(suffix);
    const auto bytes = hash.Finish();
    cache::DiskFileId file;
    std::copy_n(bytes.begin(), file.size(), file.begin());
    return file;
  }
  std::size_t Persist(std::shared_ptr<const cache::Checkpoint> checkpoint,
                      bool demoting = false, bool grid = false) {
    // Grid captures support RAM edits during prefill. Persist semantic prompt
    // and learned boundaries, plus the one grid a lease selects to keep a
    // long document's prefix on disk (Lease::PersistGrid). Grids never count
    // as spacing priors, so they cannot consume the allowance of a turn.
    const auto compatibility = DigestOf(checkpoint->Compatibility());
    if (!queue || !compatibility ||
        (checkpoint->Purpose() == cache::CheckpointPurpose::kGrid && !grid))
      return 0;
    {
      const std::lock_guard lock(mutex);
      auto compatible_prefix = [&](const auto& tokens, const auto& input) {
        return input == checkpoint->Input() &&
               tokens.size() <= checkpoint->Boundary() &&
               std::equal(tokens.begin(), tokens.end(),
                          checkpoint->Tokens().begin());
      };
      if (!demoting &&
          checkpoint->Purpose() != cache::CheckpointPurpose::kLearned &&
          checkpoint->Purpose() != cache::CheckpointPurpose::kGenerated) {
        auto found =
            index.Lookup({checkpoint->Compatibility(), checkpoint->Tokens(),
                          cache::InputIdentity(checkpoint->Boundary(),
                                               checkpoint->Input())});
        std::size_t prior = 0;
        for (const auto& candidate : found.candidates)
          if (Published(candidate) && SpacedCheckpoint(candidate))
            prior =
                std::max(prior, static_cast<std::size_t>(candidate.boundary));
        for (const auto& queued : pending)
          if (queued && DigestOf(queued->Compatibility()) == compatibility &&
              compatible_prefix(queued->Tokens(), queued->Input()) &&
              Spaced(queued->Purpose()))
            prior =
                std::max(prior, static_cast<std::size_t>(queued->Boundary()));
        for (const auto& queued : pending_durable)
          if (queued && queued->manifest.compatibility == compatibility &&
              compatible_prefix(queued->manifest.tokens,
                                queued->manifest.input) &&
              Spaced(queued->manifest.purpose))
            prior = std::max(prior, queued->manifest.tokens.size());
        if (prior && checkpoint->Boundary() - prior < disk_step) {
          Logger::Debug(
              "cache",
              "schema=component-cache-v1 event=persistence_refused "
              "reason=min_step tokens=" +
                  std::to_string(checkpoint->Boundary()) +
                  " checkpoint_id=" + std::to_string(checkpoint->Id().value));
          return 0;
        }
      }
    }
    cache::DiskManifest manifest{
        .checkpoint = checkpoint->Id(),
        .lineage = checkpoint->Lineage(),
        .compatibility = *compatibility,
        .input = checkpoint->Input(),
        .tokens = {checkpoint->Tokens().begin(), checkpoint->Tokens().end()},
        .purpose = checkpoint->Purpose(),
        .rank = checkpoint->Rank()};
    std::vector<cache::PersistenceSource> sources;
    std::uint64_t private_id = checkpoint->Id().value;
    auto append = [&](const cache::Payload& payload, std::size_t bytes,
                      bool private_file, cache::DiskFileId file) {
      if (auto rows = payload.BorrowedStorage()) {
        // Read rows still in a slot from there: idle preservation only runs
        // while no request is busy, and a waiting job keeps its pins.
        sources.emplace_back(private_file, file, bytes, 1, std::move(rows),
                             resources->copy_observed_rows);
        return cache::DiskPayload{file, bytes, 0};
      }
      auto owner = payload.Owner();
      if (!owner)
        throw std::logic_error("persistence source is not immutable");
      if (resources->device_only && resources->copy_observed_rows &&
          resources->device_only(owner.get())) {
        // Shared session pages have no host view: the provider copies them
        // out on the writer's own thread where it can, outside the write's
        // stream, else through that stream as rows still in a slot.
        sources.emplace_back(
            private_file, file, bytes, 1, payload.CommittedCharge(), owner,
            [owner, checkpoint, direct = resources->copy_device_only,
             copy = resources->copy_observed_rows](
                std::uint64_t offset, std::span<std::byte> destination,
                cache::Stream& stream) {
              const std::span<const std::byte> source(
                  static_cast<const std::byte*>(owner.get()) + offset,
                  destination.size());
              if (direct && direct(source, destination))
                return cache::Completion(std::make_unique<SettledSignal>());
              return copy(source, destination, stream);
            });
        return cache::DiskPayload{file, bytes, 0};
      }
      sources.emplace_back(
          private_file, file, bytes, 1, payload.CommittedCharge(), owner,
          [owner, checkpoint](std::uint64_t offset,
                              std::span<std::byte> destination,
                              cache::Stream&) {
            std::memcpy(destination.data(),
                        static_cast<const std::byte*>(owner.get()) + offset,
                        destination.size());
            return cache::Completion(std::make_unique<SettledSignal>());
          });
      return cache::DiskPayload{file, bytes, 0};
    };
    for (const auto& c : checkpoint->Components()) {
      cache::DiskComponent component{.descriptor = c.descriptor,
                                     .position = c.position};
      if (c.private_state)
        component.private_state =
            append(*c.private_state, c.descriptor.state_bytes, true,
                   File(2 + c.descriptor.id.value, private_id));
      for (const auto& chunk : c.chunks)
        component.chunks.push_back(
            append(chunk.Storage(),
                   (chunk.End() - chunk.First()) * c.descriptor.row_bytes,
                   false, File(0, chunk.Id().value)));
      if (c.tail)
        component.tail = append(
            *c.tail,
            (c.position.valid_rows % c.descriptor.rows_per_chunk) *
                c.descriptor.row_bytes,
            true, File(0x100000000ULL + c.descriptor.id.value, private_id));
      manifest.components.push_back(std::move(component));
    }
    std::size_t bytes = 0;
    for (const auto& c : manifest.components) {
      for (const auto& chunk : c.chunks)
        bytes += chunk.bytes;
      if (c.tail)
        bytes += c.tail->bytes;
      if (c.private_state)
        bytes += c.private_state->bytes;
    }
    auto job = cache::PersistenceJob(ledger, File(1, private_id), manifest,
                                     std::move(sources));
    // Log outside the serving mutex.
    const auto skipped = [&](const char* reason) {
      try {
        Logger::Info("cache",
                     std::string("schema=component-cache-v1 "
                                 "event=persistence_skipped reason=") +
                         reason +
                         " tokens=" + std::to_string(checkpoint->Boundary()) +
                         " source=" + (demoting ? "demotion" : "checkpoint"));
      } catch (...) {
      }
      return std::size_t{0};
    };
    std::size_t pending_slot;
    {
      const std::lock_guard lock(mutex);
      auto position = std::find(pending.begin(), pending.end(), nullptr);
      pending_slot = position - pending.begin();
      if (position != pending.end())
        *position = checkpoint;
    }
    if (pending_slot == pending.size())
      return skipped("pending_full");
    bool accepted;
    {
      const std::lock_guard submitting(submission_mutex);
      accepted = queue->TrySubmit(std::move(job));
      const std::lock_guard lock(mutex);
      if (!accepted && pending[pending_slot] == checkpoint)
        pending[pending_slot].reset();
    }
    return accepted ? bytes : skipped("queue_refused");
  }
  // Backing bytes that captures hold. Without the RAM cache only captures on
  // their way to disk hold any.
  std::size_t StagedBytes() const {
    const auto snapshot = ledger.Snapshot();
    std::size_t held = 0;
    for (const auto category : {cache::ResourceCategory::kBackingAssigned,
                                cache::ResourceCategory::kBackingMaterialized,
                                cache::ResourceCategory::kPrivateState,
                                cache::ResourceCategory::kPrivateTail})
      held += snapshot.bytes[static_cast<std::size_t>(category)];
    return held;
  }
  // A RAM copy of a disk checkpoint, such as the one a disk restore
  // captures again, is already on disk. Demoting it would write it again
  // and pin its backing until that write ends, so the byte pressure that
  // evicts it would free nothing meanwhile. The disk copy must have the
  // same purpose: disk eviction takes a superseded generated copy first and
  // keeps a learned one as a fork, so a twin of another purpose could lose
  // the boundary that demotion would have kept. The query allocates nothing,
  // since pressure runs it on a full ledger. Caller holds `mutex`.
  bool OnDisk(const cache::Checkpoint& checkpoint) const noexcept {
    try {
      return index.HasDurableCopy(checkpoint);
    } catch (...) {
      return false;
    }
  }
  enum class Reclaim { kFreed, kNothing, kPendingFull };
  // Frees what a capture needs: discards unused frontier writes, then
  // removes one RAM record `retain` may evict. For a disk capture's write
  // (`disk_write`), it evicts nothing while every pending-write slot is
  // still taken after that discard, since Persist would then skip the write
  // (`persistence_skipped reason=pending_full`). This check is defensive:
  // the queue holds at most kPersistenceDepth + 1 of the 2 * kPersistenceDepth
  // slots, so all are taken only while about 7 or more captures race
  // between taking a slot and its completion. No test reaches it. Refusals
  // Persist decides later, `queue_refused` and `allocation`, are not checked.
  Reclaim ReclaimFor(const cache::RetentionRequest& retain,
                     bool disk_write = false) {
    DiscardUnusedFrontierWrites();
    bool reclaimed;
    {
      const std::lock_guard lock(mutex);
      if (disk_write &&
          std::ranges::find(pending_durable, nullptr) == pending_durable.end())
        return Reclaim::kPendingFull;
      reclaimed = retention.Reclaim(retain);
    }
    DrainDemotion();
    return reclaimed ? Reclaim::kFreed : Reclaim::kNothing;
  }
  // Waits up to one short poll for a queued write to release staged backing.
  // False when no capture holds any, or at the deadline.
  bool AwaitStaging(Clock::time_point deadline) {
    const auto now = Clock::now();
    if (now >= deadline || !StagedBytes())
      return false;
    std::unique_lock lock(staging_mutex);
    staging_released.wait_until(
        lock, std::min(deadline, now + std::chrono::milliseconds(20)));
    return true;
  }
  // A checkpoint larger than the RAM budget is captured for disk only, so an
  // explicit budget that cannot hold one of the whole context stops holding
  // a long conversation's checkpoints in RAM past `covered_tokens`. Rows grow
  // with the conversation; private states and windows are a fixed charge.
  // `covered_tokens` is an upper bound: it ignores the metadata the ledger
  // already charges and assumes one conversation, whatever `--sessions` is.
  void WarnBudgetBelowContext() const {
    const auto components = resources->adapter->Components();
    const auto fixed = FixedCheckpointBytes(components);
    std::size_t per_token = 0;
    for (const auto& d : components)
      if (d.kind == cache::ComponentKind::kAppendRows)
        per_token += d.row_bytes;
    const std::size_t context = runner->Descriptor().max_context;
    if (!per_token || !context)
      return;
    const auto covered = budget > fixed ? (budget - fixed) / per_token : 0;
    if (covered >= context)
      return;
    Logger::Warn(
        "cache",
        "schema=component-cache-v1 event=ram_budget_below_context "
        "option=--cache-ram-bytes budget_bytes=" +
            std::to_string(budget) +
            " covered_tokens=" + std::to_string(covered) +
            " context_tokens=" + std::to_string(context) +
            " bytes_per_token=" + std::to_string(per_token) +
            " needed_bytes=" + std::to_string(fixed + context * per_token));
  }
  void DiscardUnusedFrontierWrites() {
    if (!queue)
      return;
    // Select under serving serialization, but discard/callback outside it.
    // An active write is left alone; foreground work never drains disk I/O.
    const auto discard = [&](const auto& jobs, const auto& select) {
      for (std::size_t i = 0; i < jobs.size(); ++i) {
        cache::CheckpointId id{};
        {
          const std::lock_guard lock(mutex);
          if (jobs[i])
            id = select(*jobs[i]);
        }
        if (id.value)
          (void)queue->DiscardPending(id);
      }
    };
    discard(pending, [&](const auto& checkpoint) {
      return retention.IsUnusedFrontier(checkpoint.Id())
                 ? checkpoint.Id()
                 : cache::CheckpointId{};
    });
    // A write a later capture inherits chunks from is not unused: that
    // capture, whose prompt extends it, would fail with it. A chosen write
    // is flagged until discarded, so no capture starts inheriting from it.
    for (std::size_t i = 0; i < pending_durable.size(); ++i) {
      std::shared_ptr<DurableCapture> capture;
      {
        const std::lock_guard lock(mutex);
        capture = pending_durable[i];
        if (!capture ||
            capture->manifest.purpose != cache::CheckpointPurpose::kGenerated ||
            (capture->coverage && capture->coverage.use_count() > 1))
          continue;
        capture->discarding = true;
      }
      // The queue keeps a write it moved another write's chunks into: a
      // capture may inherit them before that write's completion says so.
      if (!queue->DiscardPending(capture->manifest.checkpoint, true)) {
        const std::lock_guard lock(mutex);
        capture->discarding = false;
      }
    }
  }

  void DrainDemotion() noexcept {
    std::shared_ptr<const cache::Checkpoint> checkpoint;
    {
      const std::lock_guard lock(mutex);
      checkpoint = std::move(demotion);
    }
    if (!checkpoint)
      return;
    bool queued = false;
    try {
      queued = Persist(checkpoint, true) != 0;
    } catch (...) {
    }
    if (!queued) {
      const std::lock_guard lock(mutex);
      if (demotion_id == checkpoint->Id())
        demotion_id = {};
    }
  }
  bool WithinDiskStep(std::span<const cache::Token> tokens,
                      const cache::Identity& input,
                      const cache::CompatibilityDigest& own) {
    const std::lock_guard lock(mutex);
    const auto* registered = IdentityOf(own);
    auto found =
        registered ? index.Lookup({*registered, tokens,
                                   cache::InputIdentity(tokens.size(), input)})
                   : cache::PrefixLookup{};
    std::size_t prior = 0;
    for (const auto& candidate : found.candidates)
      if (Published(candidate) && SpacedCheckpoint(candidate))
        prior = std::max(prior, static_cast<std::size_t>(candidate.boundary));
    const auto compatible = [&](auto prefix, const auto& prefix_input) {
      return prefix_input == input && prefix.size() <= tokens.size() &&
             std::equal(prefix.begin(), prefix.end(), tokens.begin());
    };
    for (const auto& checkpoint : pending)
      if (checkpoint && DigestOf(checkpoint->Compatibility()) == own &&
          compatible(checkpoint->Tokens(), checkpoint->Input()) &&
          Spaced(checkpoint->Purpose()))
        prior =
            std::max(prior, static_cast<std::size_t>(checkpoint->Boundary()));
    for (const auto& capture : pending_durable)
      if (capture && capture->manifest.compatibility == own &&
          compatible(capture->manifest.tokens, capture->manifest.input) &&
          Spaced(capture->manifest.purpose))
        prior = std::max(prior, capture->manifest.tokens.size());
    return prior && tokens.size() - prior < disk_step;
  }
  std::size_t Persist(std::shared_ptr<DurableCapture> capture) {
    if (capture->sources.empty()) {
      // Never queued: nothing it inherits needs keeping for it.
      const std::lock_guard lock(mutex);
      if (!capture->queued) {
        capture->inherits.reset();
        capture->coverage.reset();
      }
      return 0;
    }
    // A refused capture pins nothing and keeps no ancestor write from
    // discard. Requires that mutex is not held.
    const auto let_go = [&] {
      const std::lock_guard lock(mutex);
      capture->inherits.reset();
      capture->coverage.reset();
    };
    const auto skipped = [&](const char* reason) {
      let_go();
      try {
        Logger::Info("cache",
                     std::string("schema=component-cache-v1 "
                                 "event=persistence_skipped reason=") +
                         reason + " tokens=" +
                         std::to_string(capture->manifest.tokens.size()) +
                         " source=capture");
      } catch (...) {
      }
      return std::size_t{0};
    };
    // Both the prefix lookup and the job reserve metadata. If either
    // fails, release the observed rows and ancestor pins immediately.
    std::optional<cache::PersistenceJob> job;
    try {
      if (WithinDiskStep(capture->manifest.tokens, capture->manifest.input,
                         capture->manifest.compatibility) &&
          capture->manifest.purpose != cache::CheckpointPurpose::kLearned &&
          capture->manifest.purpose != cache::CheckpointPurpose::kGenerated) {
        capture->sources.clear();
        return skipped("disk_step");
      }
      job.emplace(ledger, File(1, capture->manifest.checkpoint.value),
                  capture->manifest, std::move(capture->sources),
                  capture->dependencies);
    } catch (const std::bad_alloc&) {
      capture->sources.clear();
      let_go();
      Logger::Info("cache",
                   "schema=component-cache-v1 event=persistence_refused "
                   "reason=allocation tokens=" +
                       std::to_string(capture->manifest.tokens.size()));
      return 0;
    }
    std::size_t pending_slot;
    {
      const std::lock_guard lock(mutex);
      const auto position =
          std::find(pending_durable.begin(), pending_durable.end(), nullptr);
      if (position == pending_durable.end()) {
        capture->sources.clear();
        pending_slot = pending_durable.size();
      } else {
        pending_slot = position - pending_durable.begin();
        *position = capture;
        // Dependencies written since capture, possibly by a write that
        // took them over from a superseded ancestor: pin those writers,
        // unless a completion has not tracked one yet and pins it then.
        if (catalog && capture->inherits) {
          try {
            std::vector<cache::CheckpointId> pinned;
            for (const auto& dependency : capture->dependencies) {
              const auto writer = dependency.Writer();
              if (!writer.value ||
                  std::ranges::find(pinned, writer) != pinned.end())
                continue;
              pinned.push_back(writer);
              if (const auto description = catalog->Find(writer))
                if (auto pin = description->Pin())
                  capture->inherits->pins.push_back(std::move(pin));
            }
          } catch (const std::bad_alloc&) {
            // Optional, as at completion: an unpinned write may fail.
          }
        }
      }
    }
    // Log outside the serving mutex.
    if (pending_slot == pending_durable.size())
      return skipped("pending_full");
    // An ancestor's write failed or was dropped: this one would only fail.
    if (std::ranges::any_of(capture->dependencies,
                            &cache::PersistenceDependency::Lost)) {
      {
        const std::lock_guard lock(mutex);
        if (pending_durable[pending_slot] == capture)
          pending_durable[pending_slot].reset();
      }
      job.reset();
      return skipped("ancestor_failed");
    }
    bool accepted;
    {
      const std::lock_guard submitting(submission_mutex);
      accepted = queue->TrySubmit(std::move(*job));
      const std::lock_guard lock(mutex);
      if (accepted)
        capture->queued = ++queued_sequence;
      else if (pending_durable[pending_slot] == capture)
        pending_durable[pending_slot].reset();
    }
    return accepted ? PayloadBytes(capture->manifest)
                    : skipped("queue_refused");
  }
};

struct ComponentTextCache::Lease::Impl {
  ComponentTextCache::Impl* cache;
  ComponentTextCache::Impl::Entry* entry;
  cache::SlotLease slot;
  std::unique_ptr<TextRunnerState> state;
  cache::InputIdentity input;
  // The request's adapter selection; null for stock.
  std::shared_ptr<const Partition> adapted;
  std::vector<cache::Token> prompt;
  std::size_t cached{}, restored{}, stable{}, capture_boundary{};
  // Restored bytes that took no copy: rows whose pages the slot now shares.
  std::size_t remapped{};
  // The planned grid boundary this lease also persists (0: none).
  std::size_t disk_grid{};
  double restore_time{};
  bool disk_hit{}, active{true}, preserve_source{};
  // False keeps every checkpoint this lease captures in RAM only.
  bool persist{true};
  // False skips all RAM, disk, and live-frontier retention for this lease.
  bool capture{true};
  bool generated_frontier{false};
  cache::CheckpointId source{};
  std::array<cache::CheckpointId, cache::RetentionPolicy::kRecordLimit>
      edit_boundaries{};
  std::size_t edit_boundary_count{};
  cache::ResourceCharge edit_metadata;
  SnapshotPurpose purpose{SnapshotPurpose::kContinuation};
  std::vector<cache::Token> capture_tokens;
  // Reply edges of the live frontier this lease continues.
  std::vector<std::size_t> reply_starts, reply_ends;
  ContinuationLookup lookup_result;
  ComponentCacheMetrics metrics;
  // The session's shared-state account; its need returns to the live
  // frontier (or nothing) when the lease ends.
  std::shared_ptr<mem::StateAccount> account;
  // Bytes of a disk restore whose first capture has not run yet, counted in
  // the cache's pending_capture_bytes until then.
  std::size_t pending_capture{};
  ~Impl() {
    SettleCapture();
    if (active && account)
      (void)account->SetNeed(0);
  }
  void SettleCapture() noexcept {
    if (pending_capture)
      cache->pending_capture_bytes.fetch_sub(pending_capture);
    pending_capture = 0;
  }
  Impl(ComponentTextCache::Impl* cache, ComponentTextCache::Impl::Entry* entry,
       cache::SlotLease&& slot, std::span<const cache::Token> prompt,
       cache::InputIdentity input, std::shared_ptr<const Partition> adapted,
       std::size_t stable)
      : cache(cache),
        entry(entry),
        input(std::move(input)),
        adapted(std::move(adapted)),
        prompt(prompt.begin(), prompt.end()),
        stable(stable),
        edit_metadata(cache->ledger
                          .Reserve(cache::ResourceCategory::kMetadata,
                                   sizeof(edit_boundaries))
                          .Convert()) {
    // Leave the caller's lease intact until all fallible setup is complete.
    state = cache->runner->BindComponentState(*cache->resources->adapter,
                                              slot.Execution());
    this->slot = std::move(slot);
  }
  cache::RetentionRequest Retain(
      std::span<const cache::Token> tokens,
      std::optional<std::size_t> new_payload_bytes = {}) const {
    return {
        .tokens = tokens,
        .compatibility = cache->Compatibility(adapted.get()),
        .input = At(input, std::min(tokens.size(), prompt.size())),
        .purpose = Purpose(purpose),
        .stable = std::min(stable, tokens.size()),
        .source = source,
        .preserve_source = preserve_source,
        .new_payload_bytes =
            new_payload_bytes
                ? *new_payload_bytes
                : entry->history->NewPayloadBytes(
                      cache->resources->adapter->Positions(slot.Execution())),
        .protected_checkpoints =
            std::span(edit_boundaries).first(edit_boundary_count),
        .reused = cached != 0,
        .reused_tokens = cached,
        .turn = entry->used,
        .persistable = persist,
        .optional_frontier = generated_frontier};
  }
  [[nodiscard]] bool DiskGrid(std::size_t boundary) const noexcept {
    return disk_grid && boundary == disk_grid;
  }
  using DiskProtected =
      std::array<cache::CheckpointId, cache::RetentionPolicy::kRecordLimit + 1>;
  // What a disk-only capture of `tokens` may reclaim for `bytes` of RAM. A
  // nearby retry copy may replace its source even with preserve_source, but
  // a disk capture publishes no RAM replacement, so this turn's edit
  // boundaries and its restored source are protected explicitly; the
  // request's span points into `protect`.
  cache::RetentionRequest DiskRetain(std::span<const cache::Token> tokens,
                                     std::size_t bytes,
                                     DiskProtected& protect) const {
    auto retain = Retain(tokens, bytes);
    retain.preserve_source = true;
    auto count = retain.protected_checkpoints.size();
    std::ranges::copy(retain.protected_checkpoints, protect.begin());
    if (retain.source.value)
      protect[count++] = retain.source;
    retain.protected_checkpoints = std::span(protect).first(count);
    retain.supersedes_prefixes = true;
    return retain;
  }
  std::unique_ptr<ContinuationSnapshot> CaptureDurable();
};

std::unique_ptr<ContinuationSnapshot>
ComponentTextCache::Lease::Impl::CaptureDurable() {
  const bool grid = purpose == SnapshotPurpose::kHistory;
  if (!persist || !cache->queue || !cache->resources->copy_observed_rows ||
      (grid && !DiskGrid(capture_tokens.size())))
    throw DurableCaptureRefused("not_persisted", 0);
  const auto capture_input =
      At(input, std::min(capture_tokens.size(), prompt.size()));
  if (!generated_frontier && purpose != SnapshotPurpose::kBranchPoint &&
      cache->WithinDiskStep(capture_tokens, capture_input,
                            cache->Digest(adapted.get())))
    return {};
  const auto positions = cache->resources->adapter->Positions(slot.Execution());
  const auto descriptors = cache->resources->adapter->Components();
  struct Copy {
    cache::PayloadRequest request;
    ComponentCaptureBuffer buffer;
    cache::DiskFileId file;
    bool private_file;
  };
  std::size_t pieces = 0;
  for (const auto& d : descriptors) {
    const auto p =
        std::ranges::find(positions, d.id, &cache::ComponentPosition::id);
    if (p == positions.end())
      throw std::logic_error("incomplete durable capture positions");
    pieces += d.kind == cache::ComponentKind::kPrivateState
                  ? 1
                  : (p->valid_rows - cache::FirstChunkRow(d, p->valid_rows)) /
                            d.rows_per_chunk +
                        bool(p->valid_rows % d.rows_per_chunk);
  }
  // Admit metadata before vectors/owners. No append payload allocation is
  // admitted for the native rows: observations may be retired at any guard.
  const auto metadata_bytes =
      sizeof(DurableCapture) + sizeof(ComponentSnapshot) +
      capture_tokens.size() * sizeof(cache::Token) + capture_input.size() +
      descriptors.size() * sizeof(cache::DiskComponent) +
      // inherits and coverage, a few pins each.
      2 * (sizeof(ChunkCoverage) + 4 * sizeof(cache::DiskReadPin)) +
      pieces * (sizeof(cache::DiskPayload) + sizeof(cache::PersistenceSource) +
                sizeof(Copy) + 256 + 2 * sizeof(cache::PersistenceDependency));
  // A full ledger reclaims RAM checkpoints and retries, as staging does
  // below; with nothing left to reclaim, or no pending-write slot for the
  // write (see ReclaimFor), the capture is refused.
  DiskProtected protected_checkpoints{};
  const auto metadata_retain =
      DiskRetain(capture_tokens, metadata_bytes, protected_checkpoints);
  cache::ResourceReservation admission;
  while (true) {
    try {
      admission = cache->ledger.Reserve(cache::ResourceCategory::kMetadata,
                                        metadata_bytes);
      break;
    } catch (const cache::ResourceExhausted&) {
      switch (cache->ReclaimFor(metadata_retain, true)) {
        case ComponentTextCache::Impl::Reclaim::kFreed:
          continue;
        case ComponentTextCache::Impl::Reclaim::kPendingFull:
          throw DurableCaptureRefused("pending_full", metadata_bytes);
        case ComponentTextCache::Impl::Reclaim::kNothing:
          throw DurableCaptureRefused("metadata", metadata_bytes);
      }
    }
  }
  auto durable = std::make_shared<DurableCapture>();
  durable->metadata = admission.Convert();
  std::shared_ptr<const cache::DiskDescription> ancestor;
  std::shared_ptr<DurableCapture> pending_ancestor;
  std::shared_ptr<ChunkCoverage> pending_ancestor_coverage;
  {
    const std::lock_guard lock(cache->mutex);
    durable->branch = entry->branch;
    ancestor = entry->durable;
    // The store no longer holds the ancestor's tokens; its catalog trie path
    // does while it is tracked at this epoch. An untracked ancestor inherits
    // nothing, which costs a full write, never a wrong chunk.
    if (ancestor && !(cache->catalog && cache->catalog->IsPrefixOf(
                                            ancestor->Manifest().checkpoint,
                                            ancestor->Epoch(), capture_tokens)))
      ancestor.reset();
    // Inputs are known up to the prompt: a longer checkpoint's input is
    // its prompt's, as for this capture (capture_input).
    if (ancestor &&
        ancestor->Manifest().input !=
            At(input, std::min(ancestor->TokenCount(), prompt.size())))
      ancestor.reset();
    // A longer prefix whose write the queue has taken but not finished
    // lends its chunks too: this write then waits for that one, and fails
    // with it. Only taken writes, so the queue holds every pending one.
    std::size_t best_tokens = ancestor ? ancestor->TokenCount() : 0;
    for (const auto& queued : cache->pending_durable) {
      if (!queued || !queued->queued || !queued->coverage ||
          queued->branch != entry->branch || queued->discarding ||
          std::ranges::any_of(queued->coverage->provides,
                              &cache::PersistenceDependency::Lost))
        continue;
      const auto queued_tokens = queued->manifest.tokens.size();
      if (queued_tokens <= best_tokens || queued_tokens > capture_tokens.size())
        continue;
      if (!std::ranges::equal(queued->manifest.tokens,
                              std::span<const cache::Token>(capture_tokens)
                                  .first(queued_tokens)) ||
          queued->manifest.input !=
              At(input, std::min(queued_tokens, prompt.size())))
        continue;
      pending_ancestor = queued;
      best_tokens = queued_tokens;
    }
    if (pending_ancestor) {
      ancestor.reset();
      pending_ancestor_coverage = pending_ancestor->coverage;
      durable->inherits = std::make_shared<ChunkCoverage>();
      durable->inherits->pending = pending_ancestor_coverage;
    }
  }
  if (ancestor) {
    auto pin = ancestor->Pin();
    if (pin) {
      durable->inherits = std::make_shared<ChunkCoverage>();
      durable->inherits->pins.push_back(std::move(pin));
    } else
      ancestor.reset();
  }
  durable->coverage = std::make_shared<ChunkCoverage>();
  durable->coverage->pending = durable->inherits;
  auto& manifest = durable->manifest;
  manifest.checkpoint = cache::ExecutionHistory::AllocateCheckpointId();
  manifest.lineage = pending_ancestor ? pending_ancestor->manifest.lineage
                     : ancestor       ? ancestor->Manifest().lineage
                                      : entry->history->Lineage();
  manifest.compatibility = cache->Digest(adapted.get());
  manifest.input = capture_input;
  manifest.tokens = capture_tokens;
  manifest.purpose = generated_frontier ? cache::CheckpointPurpose::kGenerated
                     : purpose == SnapshotPurpose::kBranchPoint
                         ? cache::CheckpointPurpose::kLearned
                     : grid ? cache::CheckpointPurpose::kGrid
                            : cache::CheckpointPurpose::kPrompt;
  manifest.components.reserve(descriptors.size());
  durable->sources.reserve(pieces);
  std::vector<Copy> copies;
  copies.reserve(pieces);
  std::vector<std::shared_ptr<cache::BorrowedRows>> observed;
  const std::vector<cache::DiskComponent>* ancestor_components =
      pending_ancestor ? &pending_ancestor->manifest.components
      : ancestor       ? &ancestor->Manifest().components
                       : nullptr;
  for (const auto& d : descriptors) {
    const auto p =
        std::ranges::find(positions, d.id, &cache::ComponentPosition::id);
    cache::DiskComponent component{.descriptor = d, .position = *p};
    const auto completed =
        cache::HasRows(d.kind)
            ? p->valid_rows / d.rows_per_chunk * d.rows_per_chunk
            : 0;
    // Window components start at their first retained chunk, not row 0.
    const auto start = cache::FirstChunkRow(d, p->valid_rows);
    cache::Rows inherited = start;
    if (completed > start && ancestor_components) {
      const auto& components = *ancestor_components;
      const auto previous = std::ranges::find_if(
          components, [&](const auto& c) { return c.descriptor.id == d.id; });
      if (previous != components.end()) {
        // The ancestor's chunk j covers row previous_first + j rows_per_chunk;
        // its window never starts past this capture's.
        const auto previous_first =
            cache::FirstChunkRow(d, previous->position.valid_rows);
        const auto skip =
            std::min<std::size_t>(previous->chunks.size(),
                                  (start - previous_first) / d.rows_per_chunk);
        const auto chunks =
            std::min<std::size_t>(previous->chunks.size() - skip,
                                  (completed - start) / d.rows_per_chunk);
        component.chunks.assign(previous->chunks.begin() + skip,
                                previous->chunks.begin() + skip + chunks);
        inherited = start + chunks * d.rows_per_chunk;
        if (pending_ancestor)
          for (const auto& chunk : component.chunks) {
            const auto& provides = pending_ancestor_coverage->provides;
            const auto found = std::ranges::lower_bound(
                provides, chunk.file, {}, &cache::PersistenceDependency::File);
            if (found != provides.end() && found->File() == chunk.file)
              durable->dependencies.push_back(*found);
          }
      }
    }
    std::shared_ptr<cache::BorrowedRows> rows;
    if (completed > start) {
      if (inherited != completed) {
        auto view = cache->resources->adapter->BorrowRowsView(
            slot.Execution(), d.id, inherited, completed);
        if (!view.empty()) {
          rows = slot.Observe(d.id, inherited, completed, view);
          observed.push_back(rows);
        }
      }
      component.chunks.reserve((completed - start) / d.rows_per_chunk);
    }
    const auto capture = [&](cache::Rows first, cache::Rows end,
                             bool private_file) {
      const auto bytes = d.kind == cache::ComponentKind::kPrivateState
                             ? d.state_bytes
                             : (end - first) * d.row_bytes;
      const auto file =
          cache->File(0, cache::ExecutionHistory::AllocateCheckpointId().value);
      if (rows && !private_file) {
        durable->sources.emplace_back(false, file, bytes, d.row_bytes, rows,
                                      (first - inherited) * d.row_bytes,
                                      cache->resources->copy_observed_rows);
      } else {
        const cache::PayloadRequest request{
            d.id,
            d.kind == cache::ComponentKind::kPrivateState
                ? cache::ResourceCategory::kPrivateState
            : private_file ? cache::ResourceCategory::kPrivateTail
                           : cache::ResourceCategory::kBackingAssigned,
            first, end, bytes};
        copies.push_back({request, {}, file, private_file});
      }
      return cache::DiskPayload{file, bytes, 0};
    };
    if (d.kind == cache::ComponentKind::kPrivateState)
      component.private_state = capture(0, 0, true);
    else {
      for (cache::Rows first = inherited; first < completed;
           first += d.rows_per_chunk)
        component.chunks.push_back(
            capture(first, first + d.rows_per_chunk, false));
      if (completed != p->valid_rows)
        component.tail = capture(completed, p->valid_rows, true);
    }
    manifest.components.push_back(std::move(component));
  }
  // Private states, tails, and rows the slot cannot lend are staged in RAM
  // backing. Allocate them largest first, as Capture does. Reclaim for the
  // staged bytes only, because Reclaim refuses a request larger than RAM. The
  // disk checkpoint does not replace a retained one, so keep the source.
  std::vector<cache::PayloadRequest> requests;
  requests.reserve(copies.size());
  std::size_t staged = 0;
  for (const auto& copy : copies) {
    requests.push_back(copy.request);
    staged += copy.request.bytes;
  }
  std::vector<std::size_t> allocation_order(copies.size());
  std::iota(allocation_order.begin(), allocation_order.end(), 0);
  std::ranges::sort(allocation_order, [&](auto a, auto b) {
    return requests[a].bytes != requests[b].bytes
               ? requests[a].bytes > requests[b].bytes
               : a < b;
  });
  const auto retain = DiskRetain(capture_tokens, staged, protected_checkpoints);
  // Without the RAM cache the backing retains nothing: it is full only while
  // other captures wait to be written, and each is queued as it is staged
  // (below). Wait for those writes rather than drop this checkpoint (#1260).
  // Exact frontiers stay optional, as in the persistence queue.
  const bool await_staging = !cache->ram_enabled && !generated_frontier;
  const auto wait_start = Clock::now();
  bool waited = false;
  while (!copies.empty()) {
    try {
      if (cache->resources->can_capture &&
          !cache->resources->can_capture(requests))
        throw cache::ResourceExhausted();
      for (const auto i : allocation_order)
        copies[i].buffer = cache->resources->allocate(requests[i]);
      break;
    } catch (const cache::ResourceExhausted&) {
      for (auto& copy : copies)
        copy.buffer = {};
      const auto reclaim = cache->ReclaimFor(retain, true);
      if (reclaim == ComponentTextCache::Impl::Reclaim::kFreed)
        continue;
      if (await_staging &&
          cache->AwaitStaging(wait_start +
                              ComponentTextCache::Impl::kStagingWait)) {
        waited = true;
        continue;
      }
      // Staging allocates from the RAM budget when the RAM cache is on, else
      // from the disk-only backing. A failed log must not replace the refusal.
      try {
        const auto backing =
            cache->ram_enabled ? cache->budget : cache->disk_backing;
        Logger::Info(
            "cache",
            "schema=component-cache-v1 event=staging_exhausted tokens=" +
                std::to_string(capture_tokens.size()) +
                " staged_bytes=" + std::to_string(staged) +
                " held_bytes=" + std::to_string(cache->StagedBytes()) +
                " backing_bytes=" + std::to_string(backing) +
                " waited_ms=" + std::to_string(MillisecondsSince(wait_start)) +
                " frontier=" + (generated_frontier ? "1" : "0") + " ram=" +
                (cache->ram_enabled ? "1" : "0") + " ancestor_tokens=" +
                std::to_string(pending_ancestor
                                   ? pending_ancestor->manifest.tokens.size()
                               : ancestor ? ancestor->TokenCount()
                                          : 0));
      } catch (...) {
      }
      throw DurableCaptureRefused(
          reclaim == ComponentTextCache::Impl::Reclaim::kPendingFull
              ? "pending_full"
              : "staging",
          staged);
    }
  }
  if (waited)
    Logger::Info("cache",
                 "schema=component-cache-v1 event=staging_waited tokens=" +
                     std::to_string(capture_tokens.size()) +
                     " staged_bytes=" + std::to_string(staged) + " waited_ms=" +
                     std::to_string(MillisecondsSince(wait_start)));
  TransferBatch transfers(cache->resources->transfer_batch_size);
  for (auto& copy : copies) {
    const auto& r = copy.request;
    transfers.Add([&] { return cache->resources->stream(); },
                  [&](cache::Stream& stream) {
                    return r.category == cache::ResourceCategory::kPrivateState
                               ? cache->resources->adapter->CapturePrivate(
                                     slot.Execution(), r.component,
                                     copy.buffer.bytes.first(r.bytes), stream)
                               : cache->resources->adapter->CopyRowsOut(
                                     slot.Execution(), r.component, r.first,
                                     r.end, copy.buffer.bytes.first(r.bytes),
                                     stream);
                  });
  }
  transfers.Finish();
  for (auto& copy : copies) {
    auto payload = copy.buffer.finish();
    auto owner = payload.Owner();
    metrics.captured_bytes += payload.Bytes();
    metrics.copied_payload_bytes += copy.request.bytes;
    durable->sources.emplace_back(
        copy.private_file, copy.file, copy.request.bytes,
        copy.request.category == cache::ResourceCategory::kPrivateState
            ? 1
            : std::ranges::find(descriptors, copy.request.component,
                                &cache::ComponentDescriptor::id)
                  ->row_bytes,
        payload.CommittedCharge(), owner,
        [owner](auto offset, auto destination, cache::Stream&) {
          std::memcpy(destination.data(),
                      static_cast<const std::byte*>(owner.get()) + offset,
                      destination.size());
          return cache::Completion(std::make_unique<SettledSignal>());
        });
  }
  auto& provides = durable->coverage->provides;
  provides.reserve(durable->sources.size() + durable->dependencies.size());
  for (auto& source : durable->sources)
    if (auto dependency = source.Dependency())
      provides.push_back(std::move(dependency));
  provides.insert(provides.end(), durable->dependencies.begin(),
                  durable->dependencies.end());
  std::ranges::sort(provides, {}, &cache::PersistenceDependency::File);
  ++metrics.captures;
  metrics.captured_checkpoint_ids.push_back(durable->manifest.checkpoint.value);
  if (!observed.empty()) {
    const std::lock_guard lock(cache->mutex);
    (void)ComponentTextCache::Impl::ObservedWrites(*entry);
    for (auto& rows : observed)
      entry->observed.push_back({std::move(rows), capture_tokens.size(),
                                 Clock::now(), durable->manifest.checkpoint});
  }
  // Without the RAM cache nothing reads this capture but its disk write, and
  // the request may hold it until it ends. Queue it now, so its staged
  // backing returns while other captures wait for it. Publication then finds
  // no sources left to queue.
  if (!cache->ram_enabled) {
    const auto started = Clock::now();
    metrics.disk_queued_bytes += cache->Persist(durable);
    metrics.disk_enqueue_ms +=
        std::chrono::duration<double, std::milli>(Clock::now() - started)
            .count();
  }
  auto snapshot = std::make_unique<ComponentSnapshot>();
  snapshot->bytes = entry->history->NewPayloadBytes(positions);
  snapshot->durable = std::move(durable);
  return snapshot;
}

ComponentTextCache::ComponentTextCache(
    std::shared_ptr<TextModelRunner> runner, std::size_t count, std::size_t ram,
    const std::optional<TextRunnerDiskCacheOptions>& disk, bool automatic_ram,
    std::size_t ceiling, bool ram_enabled, TextRunnerExpertCacheClaim experts,
    std::function<std::size_t()> automatic_ram_limit)
    : impl_(std::make_unique<Impl>(std::move(runner), count, ram,
                                   std::max(ram, ceiling), disk, automatic_ram,
                                   ram_enabled, experts,
                                   std::move(automatic_ram_limit))) {}
ComponentTextCache::DiskMetadataTesting::DiskMetadataTesting(
    std::size_t allowance, std::function<void(cache::DiskStore&)> hook)
    : allowance_bytes(allowance),
      recovered(std::move(hook)),
      previous_(disk_metadata_testing) {
  disk_metadata_testing = this;
}
ComponentTextCache::DiskMetadataTesting::~DiskMetadataTesting() {
  disk_metadata_testing = previous_;
}
ComponentTextCache::DiskClockTesting::DiskClockTesting(Clock wall)
    : clock(std::move(wall)), previous_(disk_clock_testing) {
  disk_clock_testing = this;
}
ComponentTextCache::DiskClockTesting::~DiskClockTesting() {
  disk_clock_testing = previous_;
}
ComponentTextCache::WriteWaitTesting::WriteWaitTesting(
    std::chrono::milliseconds cap)
    : other_cap(cap), previous_(write_wait_testing) {
  write_wait_testing = this;
}
ComponentTextCache::WriteWaitTesting::~WriteWaitTesting() {
  write_wait_testing = previous_;
}
ComponentTextCache::~ComponentTextCache() = default;
std::size_t ComponentTextCache::capacity() const noexcept {
  return impl_->entries.size();
}
std::size_t ComponentTextCache::ram_budget() const noexcept {
  return impl_->budget;
}

std::unique_ptr<ComponentTextCache::Lease> ComponentTextCache::Acquire(
    std::span<const ContinuationToken> prompt,
    const std::function<bool()>& cancelled,
    std::shared_ptr<const TextPromptContext> context, bool reuse,
    std::size_t stable, bool stop_at_eos, bool persist,
    std::size_t state_tokens, mem::StateReservation* reservation,
    const RestoreRunner& run_copies, std::uint64_t waited_checkpoint,
    std::shared_ptr<void>* pinned_slot, bool capture, RequestLora lora) {
  if (cancelled && cancelled())
    return {};
  auto* const pin = pinned_slot && *pinned_slot
                        ? static_cast<Impl::SlotPin*>(pinned_slot->get())
                        : nullptr;
  // Restore copies go beside decoders only on streams decode cannot hold
  // up; a wait for disk writes touches none (AwaitWrites).
  const RestoreRunner restore_copies =
      impl_->resources->restore_beside_decode ? run_copies : RestoreRunner{};
  auto input = Inputs(prompt.size(), lora.Inputs(context.get()));
  std::shared_ptr<const Partition> adapted;
  cache::PrefixLookup found;
  Impl::Entry* entry = nullptr;
  std::optional<cache::BorrowedLocation> live;
  std::vector<std::size_t> reply_starts, reply_ends;
  std::size_t common = 0;
  {
    std::unique_lock lock(impl_->mutex);
    if (!lora.Selection().empty())
      adapted = impl_->Register(
          SelectionPartitions::DigestFor(impl_->digest, lora.Selection()));
    const auto& compatibility = impl_->Compatibility(adapted.get());
    for (bool awaited = false;;) {
      impl_->frontier_ready.wait(lock, [&] {
        return std::ranges::none_of(
            impl_->entries, [](const auto& e) { return e->frontier_active; });
      });
      if (cancelled && cancelled())
        return {};
      if (impl_->catalog)
        impl_->catalog->Reconcile();
      found =
          impl_->index.Lookup({compatibility, prompt, input, stable, reuse});
      // A miss reports how far a stored prompt agreed, so an empty cache can
      // be told apart from one holding only incompatible boundaries.
      if (reuse && !found.selected)
        common =
            impl_->index.CommonPrefixTokens({compatibility, prompt, input});
      if (pin && pin->active) {
        auto& pinned_entry = *impl_->entries.at(pin->slot);
        if (!pinned_entry.busy) {
          entry = &pinned_entry;
          if (found.selected && found.selected->live &&
              found.selected->live->slot.value - 1 == pin->slot)
            live = *found.selected->live;
        }
      } else if (capture && found.selected && found.selected->live) {
        // A read-only lease keeps no frontier when it ends, so continuing
        // an idle one in place would discard that session's live state.
        const auto location = *found.selected->live;
        auto& selected_entry = *impl_->entries.at(location.slot.value - 1);
        if (!selected_entry.busy && !selected_entry.reserved) {
          entry = &selected_entry;
          live = location;
        }
      }
      if (!entry) {
        // A frontier far beyond every checkpoint of its prompt is the only
        // copy of that work, as for a conversation larger than the RAM budget
        // whose captures are refused: take it last. Then completed
        // preservation first: it needs no foreground copy. Among those, a live
        // frontier holds generated tokens no checkpoint covers, such as the
        // tool call the next turn replays. Take a slot without one, then a
        // shallow frontier before a deep one, then the least recently used.
        // Faster idle preservation must not make short side requests evict a
        // deep conversation merely because its backing copy finished earlier.
        constexpr std::size_t kUncoveredTokens = Impl::kUncoveredTokens;
        using Rank = Impl::Rank;
        const auto rank = [&](const Impl::Entry& e) {
          return impl_->ColdRank(e);
        };
        std::optional<Rank> selected_rank;
        for (auto& candidate : impl_->entries) {
          if (candidate->busy || candidate->reserved)
            continue;
          if (!entry) {
            entry = candidate.get();
            continue;
          }
          if (!selected_rank)
            selected_rank = rank(*entry);
          const auto candidate_rank = rank(*candidate);
          if (candidate_rank < *selected_rank) {
            entry = candidate.get();
            selected_rank = candidate_rank;
          }
        }
        // Keep ordinary cold selection unchanged. Only a cancelled executor
        // with outstanding work needs an alternative; do not query every
        // stream or look up exact checkpoint coverage on normal admissions.
        if (entry && !entry->slot->ExecutionComplete()) {
          if (!selected_rank)
            selected_rank = rank(*entry);
          Impl::Entry* ready = nullptr;
          std::optional<Rank> ready_rank;
          for (auto& candidate : impl_->entries) {
            if (candidate.get() == entry || candidate->busy ||
                candidate->reserved || !candidate->slot->ExecutionComplete())
              continue;
            const auto candidate_rank = rank(*candidate);
            // A ready slot must not sacrifice uncovered work or introduce
            // foreground preservation. Keep a deep generated tail unless an
            // exact checkpoint or another idle live copy still covers it.
            const auto live_copy = [&] {
              return candidate->history &&
                     std::ranges::any_of(
                         impl_->entries, [&](const auto& other) {
                           return other != candidate && !other->busy &&
                                  !other->reserved && other->live &&
                                  other->history &&
                                  other->history->Lineage() ==
                                      candidate->history->Lineage() &&
                                  other->live_input == candidate->live_input &&
                                  other->live_tokens == candidate->live_tokens;
                         });
            };
            if (std::tie(std::get<0>(candidate_rank),
                         std::get<1>(candidate_rank)) >
                    std::tie(std::get<0>(*selected_rank),
                             std::get<1>(*selected_rank)) ||
                (candidate->live &&
                 candidate->live_tokens.size() >= kUncoveredTokens &&
                 !impl_->index.HasCheckpoint(
                     {impl_->Compatibility(candidate->adapted.get()),
                      candidate->live_tokens,
                      cache::InputIdentity(candidate->live_tokens.size(),
                                           candidate->live_input)},
                     candidate->live_tokens.size()) &&
                 !live_copy()))
              continue;
            if (!ready || candidate_rank < *ready_rank) {
              ready = candidate.get();
              ready_rank = candidate_rank;
            }
          }
          if (ready)
            entry = ready;
        }
        // A read-only lease that takes the frontier it matches cold would
        // discard it anyway: continue it in place instead of recomputing.
        if (!capture && entry && found.selected && found.selected->live &&
            entry ==
                impl_->entries.at(found.selected->live->slot.value - 1).get())
          live = *found.selected->live;
      }
      if (!entry)
        throw cache::SlotBusy();
      // Taking this slot cold fails disk writes that read its rows in
      // place. Wait once for those worth it, with only `busy` set, so a
      // cancelled or timed-out wait leaves the frontier usable; then select
      // again, finding what they published. Only once: should reselection
      // pick another slot whose writes read it in place, they fail
      // unawaited, as before these waits, rather than stall admission again.
      if (live || awaited)
        break;
      std::optional<Impl::WriteWait> wait;
      try {
        wait = impl_->AwaitedWrites(
            *entry, {compatibility, prompt, input, stable, reuse}, found,
            waited_checkpoint);
      } catch (...) {
        // Waiting is optional: without a lookup or estimate, proceed.
      }
      if (!wait)
        break;
      awaited = true;
      if (!impl_->AwaitWrites(lock, *entry, *wait, cancelled, run_copies))
        return {};
      entry = nullptr;
      common = 0;
    }
    if (pin && pin->active) {
      impl_->entries.at(pin->slot)->reserved = false;
      pin->Disarm();
      pinned_slot->reset();
    }
    entry->busy = true;
    entry->used = ++impl_->clock;
    entry->adapted = adapted;
    if (!live) {
      entry->branch = std::make_shared<const std::uint8_t>(0);
      entry->durable.reset();
    }
    if (entry->live) {
      impl_->index.Erase(*entry->live);
      entry->live.reset();
      entry->live_tokens.clear();
    }
    if (live) {
      reply_starts = std::move(entry->reply_starts);
      reply_ends = std::move(entry->reply_ends);
    }
    entry->reply_starts.clear();
    entry->reply_ends.clear();
  }
  std::unique_ptr<Lease> lease;
  try {
    if (entry->frontier_worker.joinable())
      entry->frontier_worker.join();
    auto slot = entry->slot->Acquire(live);
    if (!live)
      impl_->DiscardRetiredWrites(*entry);
    lease = std::make_unique<Lease>(std::make_unique<Lease::Impl>(
        impl_.get(), entry, std::move(slot), prompt, input, adapted, stable));
    auto& request = *lease->impl_;
    request.persist = persist;
    request.capture = capture;
    // Claim the request's tokens before a restore or prefill writes them.
    // An older frontier's need falls to them; its pages past them stay
    // charged until reclaimed.
    if (state_tokens != 0)
      if (auto account = request.state->state_account()) {
        request.account = account;
        if (!account->Claim(state_tokens, reservation))
          throw StateMemoryShort();
        (void)account->SetNeed(state_tokens);
      }
    request.state->SetCancellationCheck(cancelled);
    request.state->SetStopAtEos(stop_at_eos);
    impl_->runner->SetPromptContext(*request.state, context);
    lora.Install(*impl_->runner, *request.state);
    const auto started = Clock::now();
    // Cold Acquire has already reset the slot. Only an attempted restore (or
    // an unusable live frontier) can require another reset before cold use.
    bool clean = !live;
    // A frontier captured between prefill passes cannot select the next token
    // of a prompt that ends there, and a runner may refuse other prompts; serve
    // those from a shallower boundary.
    const auto decodable = [&](std::size_t boundary) {
      return (boundary < prompt.size() ||
              impl_->runner->HasDecodeFrontier(*request.state)) &&
             impl_->runner->CanContinue(*request.state, prompt.size());
    };
    // Prefill must not resume inside an indivisible input of this prompt,
    // which a checkpoint from another prompt with the same tokens can do.
    const auto whole_inputs = [&](std::size_t boundary) {
      return !context || context->PrefillStop(boundary, false) == boundary;
    };
    if (live && (!decodable(found.selected->boundary) ||
                 !whole_inputs(found.selected->boundary))) {
      live.reset();
      const std::lock_guard lock(impl_->mutex);
      entry->branch = std::make_shared<const std::uint8_t>(0);
      entry->durable.reset();
    }
    bool restored = bool(live);
    if (live) {
      request.cached = found.selected->boundary;
      request.reply_starts = std::move(reply_starts);
      request.reply_ends = std::move(reply_ends);
    }
    // Prefill continues a checkpoint exactly only from an aligned position.
    // The complete prompt stays off the alignment for an unchanged retry,
    // which continues it without prefill; a longer prompt takes an aligned
    // boundary instead (TextRunnerCapabilities::prefill_alignment).
    const std::size_t alignment = std::max<std::size_t>(
        1, impl_->runner->Descriptor().capabilities.prefill_alignment);
    // A restore makes session pages, which at the host's free floor sheds
    // checkpoints. Keep this lookup's candidates out of those sheds until
    // the loop ends: they share the restored rows and free little.
    struct Restoring {
      ComponentTextCache::Impl& cache;
      std::vector<cache::CheckpointId> ids;
      ~Restoring() {
        if (ids.empty())
          return;
        const std::lock_guard lock(cache.mutex);
        // Other sessions' restores may hold the same ids: remove one each.
        for (const auto id : ids)
          if (const auto at = std::ranges::find(cache.restoring, id);
              at != cache.restoring.end())
            cache.restoring.erase(at);
      }
    } restoring{*impl_, {}};
    if (!restored) {
      for (const auto& candidate : found.candidates)
        if (candidate.checkpoint)
          restoring.ids.push_back(candidate.checkpoint->Id());
      const std::lock_guard lock(impl_->mutex);
      impl_->restoring.insert(impl_->restoring.end(), restoring.ids.begin(),
                              restoring.ids.end());
    }
    for (const auto& candidate : found.candidates) {
      if (restored || (cancelled && cancelled()))
        break;
      const bool generated =
          (candidate.checkpoint && candidate.checkpoint->Purpose() ==
                                       cache::CheckpointPurpose::kGenerated) ||
          (candidate.durable && candidate.durable->Manifest().purpose ==
                                    cache::CheckpointPurpose::kGenerated);
      if (candidate.live || !whole_inputs(candidate.boundary) ||
          (!generated && candidate.boundary % alignment != 0 &&
           candidate.boundary < prompt.size()))
        continue;
      try {
        if (candidate.checkpoint) {
          const auto& checkpoint = *candidate.checkpoint;
          std::vector<cache::ComponentPosition> positions;
          for (const auto& c : checkpoint.Components())
            positions.push_back(c.position);
          clean = false;
          // Chunks whose storage the adapter may share take no load: say
          // where they are. Rows still borrowed from a slot are left out;
          // that slot's guard may yet copy them.
          std::vector<cache::RestoreSource> sources;
          std::vector<cache::RowPin> source_pins;
          cache::ResourceReservation source_metadata;
          if (impl_->resources->share &&
              impl_->resources->adapter->GetCapabilities().shared_restore) {
            std::size_t count = 0;
            for (const auto& c : checkpoint.Components())
              if (c.descriptor.kind == cache::ComponentKind::kAppendRows)
                count += c.chunks.size();
            // A checkpoint shorter than one chunk has none: every row is in
            // its tails, and the ledger reserves no empty allocation.
            if (count != 0)
              source_metadata =
                  impl_->ledger.Reserve(cache::ResourceCategory::kMetadata,
                                        count * (sizeof(cache::RowPin) +
                                                 sizeof(cache::RestoreSource)));
            sources.reserve(count);
            source_pins.reserve(count);
            for (const auto& c : checkpoint.Components()) {
              if (c.descriptor.kind != cache::ComponentKind::kAppendRows)
                continue;
              for (const auto& chunk : c.chunks) {
                const auto& storage = chunk.Storage();
                if (storage.BorrowedFrom())
                  continue;
                auto pin = storage.PinRows();
                const auto bytes =
                    (chunk.End() - chunk.First()) * c.descriptor.row_bytes;
                if (pin.Location() || pin.Bytes().size() < bytes)
                  continue;
                sources.push_back({c.descriptor.id, chunk.First(), chunk.End(),
                                   pin.Bytes().first(bytes)});
                source_pins.push_back(std::move(pin));
              }
            }
          }
          // Rows the adapter took in place, ascending per component.
          const auto taken = impl_->resources->adapter->BeginSharedRestore(
              request.slot.Execution(), positions, sources);
          std::size_t taken_bytes = 0;
          for (const auto& rows : taken)
            for (const auto& c : checkpoint.Components())
              if (c.descriptor.id == rows.component)
                taken_bytes += (rows.end - rows.first) * c.descriptor.row_bytes;
          request.remapped += taken_bytes;
          // Every pin outlives all submitted loads, including failure drain.
          // Borrowed views name immutable native rows; materialized views name
          // assigned host backing. No source slot execution lease is needed.
          std::size_t pin_count = 0;
          for (const auto& c : checkpoint.Components())
            pin_count += c.chunks.size() + bool(c.tail) + bool(c.private_state);
          auto pin_metadata =
              impl_->ledger.Reserve(cache::ResourceCategory::kMetadata,
                                    pin_count * sizeof(cache::RowPin));
          std::vector<cache::RowPin> pins;
          pins.reserve(pin_count);
          for (const auto& c : checkpoint.Components()) {
            if (c.private_state)
              pins.push_back(c.private_state->PinRows());
            for (const auto& chunk : c.chunks)
              pins.push_back(chunk.Storage().PinRows());
            if (c.tail)
              pins.push_back(c.tail->PinRows());
          }
          // Restore streams only: this may run beside decode rounds.
          const auto copies = [&] {
            TransferBatch transfers(impl_->resources->transfer_batch_size);
            std::size_t base = 0;
            for (const auto& c : checkpoint.Components()) {
              auto load_piece = [&](const cache::RowPin& pin, cache::Rows base,
                                    cache::Rows first, cache::Rows end) {
                const auto bytes =
                    c.descriptor.kind == cache::ComponentKind::kPrivateState
                        ? c.descriptor.state_bytes
                        : (end - first) * c.descriptor.row_bytes;
                if (pin.Bytes().empty())
                  throw std::logic_error("RAM source has no readable view");
                const std::span<const std::byte> buffer(
                    pin.Bytes().data() +
                        (first - base) * c.descriptor.row_bytes,
                    bytes);
                transfers.Add(
                    [&] {
                      // Restores take their own streams; a busy class falls
                      // back to the shared pool rather than wait.
                      std::unique_ptr<cache::Stream> stream;
                      if (impl_->resources->restore_stream)
                        stream = impl_->resources->restore_stream();
                      return stream ? std::move(stream)
                                    : impl_->resources->stream();
                    },
                    [&](cache::Stream& stream) {
                      return c.descriptor.kind ==
                                     cache::ComponentKind::kPrivateState
                                 ? impl_->resources->adapter->LoadPrivate(
                                       request.slot.Execution(),
                                       c.descriptor.id, buffer, stream)
                                 : impl_->resources->adapter->CopyRowsIn(
                                       request.slot.Execution(),
                                       c.descriptor.id, first, end, buffer,
                                       stream);
                    });
                request.restored += bytes;
              };
              // Loads rows [first, end), whose bytes start at the pin's,
              // except those the adapter already took in place.
              auto load = [&](const cache::RowPin& pin, cache::Rows first,
                              cache::Rows end) {
                auto at = first;
                if (c.descriptor.kind != cache::ComponentKind::kPrivateState)
                  for (const auto& rows : taken) {
                    if (rows.component != c.descriptor.id || rows.end <= at)
                      continue;
                    if (rows.first >= end)
                      break;
                    if (rows.first > at)
                      load_piece(pin, first, at, rows.first);
                    const auto skip = std::min(rows.end, end);
                    request.restored += (skip - std::max(rows.first, at)) *
                                        c.descriptor.row_bytes;
                    at = skip;
                  }
                if (at < end || first == end)
                  load_piece(pin, first, at, end);
              };
              if (c.private_state)
                load(pins[base++], 0, 0);
              auto same_source = [](const cache::RowPin& a,
                                    const cache::RowPin& b) {
                if (a.Location() || b.Location())
                  return a.Location() == b.Location();
                return SameOwner(a.Owner(), b.Owner());
              };
              bool loaded_tail = false;
              for (std::size_t i = 0; i < c.chunks.size();) {
                const auto& chunk = c.chunks[i];
                auto end = chunk.End();
                const auto& pin = pins[base + i];
                const auto* data = pin.Bytes().data();
                auto next = i + 1;
                while (data && next < c.chunks.size() &&
                       c.chunks[next].First() == end &&
                       same_source(pin, pins[base + next]) &&
                       pins[base + next].Bytes().data() ==
                           data +
                               (end - chunk.First()) * c.descriptor.row_bytes) {
                  end = c.chunks[next].End();
                  ++next;
                }
                if (data && next == c.chunks.size() && c.tail &&
                    same_source(pin, pins[base + c.chunks.size()]) &&
                    end == c.position.valid_rows / c.descriptor.rows_per_chunk *
                               c.descriptor.rows_per_chunk &&
                    pins[base + c.chunks.size()].Bytes().data() ==
                        data + (end - chunk.First()) * c.descriptor.row_bytes) {
                  end = c.position.valid_rows;
                  loaded_tail = true;
                }
                load(pin, chunk.First(), end);
                i = next;
              }
              base += c.chunks.size();
              if (c.tail) {
                if (!loaded_tail)
                  load(pins[base],
                       c.position.valid_rows / c.descriptor.rows_per_chunk *
                           c.descriptor.rows_per_chunk,
                       c.position.valid_rows);
                ++base;
              }
            }
            transfers.Finish();
          };
          std::size_t restore_bytes = 0;
          for (const auto& c : checkpoint.Components())
            restore_bytes +=
                c.descriptor.kind == cache::ComponentKind::kPrivateState
                    ? c.descriptor.state_bytes
                    : c.position.valid_rows * c.descriptor.row_bytes;
          restore_bytes -= std::min(restore_bytes, taken_bytes);
          if (restore_copies)
            restore_copies(RestoreEstimate(restore_bytes, false), copies);
          else
            copies();
          if (!impl_->resources->adapter->Validate(request.slot.Execution(),
                                                   positions))
            throw std::runtime_error("component RAM restore validation failed");
          entry->history = std::make_unique<cache::ExecutionHistory>(
              cache::ExecutionHistory::Restored(impl_->ledger, checkpoint));
          request.source = checkpoint.Id();
          {
            const std::lock_guard lock(impl_->mutex);
            // Another session's capture may have evicted the record while the
            // copies ran. The pins kept its rows, and the restore validated:
            // keep it rather than prefill the whole prompt again.
            try {
              impl_->retention.Touch(checkpoint.Id());
            } catch (const std::invalid_argument&) {
              Logger::Info("cache",
                           "schema=component-cache-v1 "
                           "event=restore_source_evicted tokens=" +
                               std::to_string(candidate.boundary));
            }
          }
          restored = true;
        } else if (candidate.durable && impl_->streaming) {
          clean = false;
          cache::TransferTiming timing;
          const auto id = candidate.durable->Manifest().checkpoint;
          // The restored history shares no RAM chunks, so its next capture
          // needs backing for the whole checkpoint: commit it off this
          // thread while the restore reads, along with the backing of
          // restores not captured yet.
          request.SettleCapture();  // An earlier candidate that failed.
          if (request.capture) {
            request.pending_capture =
                PayloadBytes(candidate.durable->Manifest());
            const auto pending = impl_->pending_capture_bytes.fetch_add(
                                     request.pending_capture) +
                                 request.pending_capture;
            if (impl_->resources->prepare_capture)
              impl_->resources->prepare_capture(pending);
          }
          restored = impl_->streaming->Restore(
              id, impl_->Digest(adapted.get()), *impl_->resources->adapter,
              request.slot.Execution(), timing, {}, {},
              [this](bool private_file, cache::DiskFileId file) {
                const std::lock_guard lock(impl_->mutex);
                impl_->catalog->Invalidate(private_file, file);
              },
              restore_copies
                  ? cache::RestoreCopyRunner(
                        [&, estimate = RestoreEstimate(
                                PayloadBytes(candidate.durable->Manifest()),
                                true)](const auto& copies) {
                          // Beside decoders the restore can outrun the
                          // backing its capture needs: wait for it here,
                          // not in the capture on the serving thread.
                          restore_copies(estimate, [&] {
                            copies();
                            if (request.capture &&
                                cache::CopyingBesideDecode() &&
                                impl_->resources->await_capture)
                              impl_->resources->await_capture();
                          });
                        })
                  : cache::RestoreCopyRunner{});
          if (restored) {
            request.disk_hit = true;
            request.restored = timing.bytes;
            Logger::Info(
                "cache",
                "schema=component-cache-v1 event=disk_restore tokens=" +
                    std::to_string(candidate.boundary) +
                    " bytes=" + std::to_string(timing.bytes) + " pieces=" +
                    std::to_string(timing.pieces) + " stream_acquire_ms=" +
                    std::to_string(timing.stream_acquire_ns / 1e6) +
                    " stream_wait_ms=" +
                    std::to_string(timing.stream_wait_ns / 1e6) +
                    " filesystem_ms=" +
                    std::to_string(timing.filesystem_ns / 1e6) +
                    " checksum_ms=" + std::to_string(timing.checksum_ns / 1e6) +
                    " staging_wait_ms=" +
                    std::to_string(timing.staging_wait_ns / 1e6));
            entry->history = std::make_unique<cache::ExecutionHistory>(
                cache::ExecutionHistory::RestoredUnshared(
                    impl_->ledger, impl_->resources->adapter->Components(),
                    impl_->Compatibility(adapted.get())));
            const std::lock_guard lock(impl_->mutex);
            impl_->catalog->Touch(id);
          }
        }
        if (restored && !decodable(candidate.boundary)) {
          if (!impl_->resources->adapter->Invalidate(request.slot.Execution()))
            throw std::runtime_error("component restore reset failed");
          entry->history.reset();
          request.SettleCapture();
          request.source = {};
          request.restored = 0;
          request.remapped = 0;
          request.disk_hit = false;
          restored = false;
          continue;
        }
        if (restored) {
          request.cached = candidate.boundary;
          const std::lock_guard lock(impl_->mutex);
          entry->durable = candidate.durable;
        }
      } catch (...) {
        LogRestoreFailure(candidate.boundary, std::current_exception());
        request.SettleCapture();
        if (!impl_->resources->adapter->Invalidate(request.slot.Execution()))
          throw;
        clean = true;
        request.restored = 0;
        request.remapped = 0;
      }
    }
    if (!restored) {
      request.SettleCapture();
      if (!clean &&
          !impl_->resources->adapter->Invalidate(request.slot.Execution()))
        throw std::runtime_error("component cold initialization failed");
      entry->history = std::make_unique<cache::ExecutionHistory>(
          cache::ExecutionHistory::Cold(impl_->ledger,
                                        impl_->resources->adapter->Components(),
                                        impl_->Compatibility(adapted.get())));
    }
    // Restore/reset may clear the attachment; install this request again.
    impl_->runner->SetPromptContext(*request.state, context);
    lora.Install(*impl_->runner, *request.state);
    impl_->runner->ReconcileComponentState(*request.state, request.cached);
    request.restore_time =
        request.restored
            ? std::chrono::duration<double, std::milli>(Clock::now() - started)
                  .count()
            : 0;
    request.metrics.reuse = live               ? "live"
                            : request.disk_hit ? "disk"
                            : request.cached   ? "ram"
                                               : "none";
    request.metrics.selection_reason = static_cast<std::uint32_t>(found.reason);
    request.metrics.selected = request.cached;
    request.metrics.restored_bytes = request.restored;
    request.metrics.remapped_bytes = request.remapped;
    for (const auto& candidate : found.candidates) {
      auto& deepest = candidate.live         ? request.metrics.deepest_live
                      : candidate.checkpoint ? request.metrics.deepest_ram
                                             : request.metrics.deepest_disk;
      deepest = std::max(deepest, static_cast<std::size_t>(candidate.boundary));
    }
    std::size_t nearest = 0;
    for (const auto& candidate : found.candidates)
      nearest = std::max(nearest, static_cast<std::size_t>(candidate.boundary));
    request.lookup_result = {request.cached      ? ""
                             : !reuse            ? "disabled"
                             : common || nearest ? "no_compatible_boundary"
                                                 : "no_checkpoint",
                             request.cached ? 0 : common,
                             request.cached ? request.cached : nearest};
    Logger::Info("cache",
                 "schema=component-cache-v1 event=acquire reuse=" +
                     std::string(live               ? "live"
                                 : request.disk_hit ? "disk"
                                 : request.cached   ? "ram"
                                                    : "none") +
                     " selected_tokens=" + std::to_string(request.cached) +
                     " restored_bytes=" + std::to_string(request.restored) +
                     " remapped_bytes=" + std::to_string(request.remapped));
    if (const auto estimate = impl_->resources->adapter->Cost())
      Logger::Info(
          "cache",
          "schema=component-cache-v1 event=cost_estimate from=" +
              std::to_string(request.cached) +
              " to=" + std::to_string(prompt.size()) + " prefill_ms=" +
              std::to_string(1000 * estimate->PrefillSeconds(request.cached,
                                                             prompt.size())) +
              " restore_ms=" +
              std::to_string(1000 * estimate->RestoreSeconds(
                                        request.restored, request.disk_hit)));
    return lease;
  } catch (...) {
    if (lease)
      lease->Invalidate();
    else {
      const std::lock_guard lock(impl_->mutex);
      entry->busy = false;
    }
    throw;
  }
}

std::optional<TextPendingPublication> ComponentTextCache::PendingPublication(
    std::span<const ContinuationToken> prompt, const TextPromptContext* context,
    std::uint64_t checkpoint_id) const {
  if (!impl_->queue)
    return std::nullopt;
  const auto input = Inputs(prompt.size(), context);
  const std::size_t alignment = std::max<std::size_t>(
      1, impl_->runner->Descriptor().capabilities.prefill_alignment);
  const auto digest =
      SelectionPartitions::DigestFor(impl_->digest, SelectionOf(context));
  const std::lock_guard lock(impl_->mutex);
  const auto* compatibility = impl_->IdentityOf(digest);
  const auto found =
      compatibility
          ? impl_->index.Lookup({*compatibility, prompt, input, 0, true})
          : cache::PrefixLookup{};
  const std::size_t best = found.selected ? found.selected->boundary : 0;
  std::optional<TextPendingPublication> selected;
  for (const auto& capture : impl_->pending_durable) {
    if (!capture || capture->manifest.compatibility != digest)
      continue;
    const auto id = capture->manifest.checkpoint.value;
    if (checkpoint_id && id != checkpoint_id)
      continue;
    const auto& tokens = capture->manifest.tokens;
    // Acquire skips an unaligned checkpoint below the prompt end.
    if (tokens.size() > prompt.size() ||
        (capture->manifest.purpose != cache::CheckpointPurpose::kGenerated &&
         tokens.size() % alignment != 0 && tokens.size() < prompt.size()) ||
        capture->manifest.input != At(input, tokens.size()) ||
        !std::equal(tokens.begin(), tokens.end(), prompt.begin()))
      continue;
    TextPendingPublication candidate{id, best, tokens.size()};
    if (!checkpoint_id &&
        candidate.Gain() <= TextPendingPublication::kMinimumGainTokens)
      continue;
    if (!selected || candidate.pending_tokens > selected->pending_tokens ||
        (candidate.pending_tokens == selected->pending_tokens &&
         id < selected->checkpoint_id))
      selected = candidate;
  }
  return selected;
}

std::shared_ptr<const std::atomic<bool>> ComponentTextCache::WarmDisk(
    std::span<const ContinuationToken> prompt, const TextPromptContext* context,
    std::size_t stable, std::chrono::microseconds beside_after) {
  if (!impl_->disk || !impl_->streaming)
    return nullptr;
  const auto input = Inputs(prompt.size(), context);
  cache::CheckpointId id{};
  std::size_t boundary{};
  std::uint64_t bytes{};
  {
    const std::lock_guard lock(impl_->mutex);
    const auto* compatibility = impl_->TreeOf(SelectionOf(context));
    if (!compatibility)
      return nullptr;
    const auto found =
        impl_->index.Lookup({*compatibility, prompt, input, stable, true});
    const auto& selected = found.selected;
    if (!selected || selected->live || selected->checkpoint ||
        !selected->durable)
      return nullptr;
    const auto& manifest = selected->durable->Manifest();
    id = manifest.checkpoint;
    boundary = selected->boundary;
    bytes = PayloadBytes(manifest);
  }
  if (RestoreEstimate(bytes, true) >= beside_after) {
    Logger::Info("cache",
                 "schema=component-cache-v1 event=disk_warm skipped=beside "
                 "tokens=" +
                     std::to_string(boundary) +
                     " bytes=" + std::to_string(bytes));
    return nullptr;
  }
  const std::lock_guard lock(impl_->warm_mutex);
  std::erase_if(impl_->warmups, [](const auto& warmup) {
    return warmup->done->load(std::memory_order_acquire);
  });
  std::uint64_t reading{};
  for (const auto& warmup : impl_->warmups) {
    if (warmup->id == id)
      return warmup->done;
    reading += warmup->bytes;
  }
  // Page cache read into the free pages the host keeps would make the kernel
  // reclaim and compact beside running work (RFC §4.4).
  const auto free = mem::HostFreeBytes();
  const auto floor = mem::HostFreeFloorBytes();
  if (free < floor || free - floor < reading + bytes) {
    Logger::Info("cache",
                 "schema=component-cache-v1 event=disk_warm "
                 "skipped=floor tokens=" +
                     std::to_string(boundary) +
                     " bytes=" + std::to_string(bytes) +
                     " free_bytes=" + std::to_string(free) +
                     " floor_bytes=" + std::to_string(floor));
    return nullptr;
  }
  // The restore after this read is captured in full: commit its backing
  // while the request waits, not in its capture beside running decodes.
  // Restores still reading, and restored ones not captured yet, are captured
  // too, so ask for all of them.
  if (impl_->resources->prepare_capture)
    impl_->resources->prepare_capture(impl_->pending_capture_bytes.load() +
                                      reading + bytes);
  auto warmup = std::make_unique<Impl::Warmup>();
  warmup->id = id;
  warmup->bytes = bytes;
  warmup->done = std::make_shared<std::atomic<bool>>(false);
  warmup->thread = std::jthread([disk = impl_->disk.get(), id, boundary,
                                 done = warmup->done](std::stop_token stop) {
    const auto start = Clock::now();
    std::atomic<std::uint64_t> read{};
    try {
      if (const auto snapshot = disk->Open(id)) {
        std::vector<std::pair<bool, const cache::DiskPayload*>> files;
        for (const auto& c : snapshot->Manifest().components) {
          for (const auto& chunk : c.chunks)
            files.emplace_back(false, &chunk);
          if (c.tail)
            files.emplace_back(true, &*c.tail);
          if (c.private_state)
            files.emplace_back(true, &*c.private_state);
        }
        std::atomic<std::size_t> next{};
        std::vector<std::jthread> readers;
        for (std::size_t i = 0;
             i < std::min(cache::kDiskReadsInFlight, files.size()); ++i)
          readers.emplace_back([&] {
            std::vector<std::uint8_t> buffer(cache::kDiskStagingPieceBytes);
            for (std::size_t f; !stop.stop_requested() &&
                                (f = next.fetch_add(1)) < files.size();) {
              try {
                read += disk->WarmPayload(*snapshot, files[f].first,
                                          *files[f].second, buffer, stop);
              } catch (...) {
                // A hint only; the restore validates every file it reads.
              }
            }
          });
      }
    } catch (...) {
    }
    Logger::Info("cache",
                 "schema=component-cache-v1 event=disk_warm tokens=" +
                     std::to_string(boundary) +
                     " bytes=" + std::to_string(read.load()) + " ms=" +
                     std::to_string(std::chrono::duration<double, std::milli>(
                                        Clock::now() - start)
                                        .count()));
    done->store(true, std::memory_order_release);
  });
  auto done = warmup->done;
  impl_->warmups.push_back(std::move(warmup));
  return done;
}

std::size_t ComponentTextCache::CachedPrefixTokens(
    std::span<const ContinuationToken> prompt, const TextPromptContext* context,
    bool common) const {
  const auto input = Inputs(prompt.size(), context);
  const std::lock_guard lock(impl_->mutex);
  const auto* compatibility = impl_->TreeOf(SelectionOf(context));
  if (!compatibility)
    return 0;
  const cache::PrefixQuery query{*compatibility, prompt, input};
  return common ? impl_->index.CommonPrefixTokens(query)
                : impl_->index.CachedPrefixTokens(query);
}

bool ComponentTextCache::AlignToLiveFrontier(
    std::vector<ContinuationToken>& prompt,
    std::shared_ptr<const TextPromptContext>& context, std::size_t& stable,
    std::size_t max_tokens, bool trimmed,
    const cache::Identity& selection) const {
  const std::lock_guard lock(impl_->mutex);
  // A context that holds no token positions follows any tokenization; others
  // move their inputs through Realigned (#1539). An adapter selection's
  // identity covers the whole prompt, so it needs an independent context.
  const bool independent =
      context == nullptr ||
      (context->TokenizationIndependent() && context->cache_identity.empty());
  if (!independent && !selection.empty())
    return false;
  // Only the prompt's selection's frontiers count, live or retained: other
  // selections ran other states. An unregistered selection has none.
  const auto* compatibility = impl_->TreeOf(selection);
  if (!compatibility)
    return false;
  const auto inputs_of = [&](std::size_t count,
                             const TextPromptContext* moved) {
    return independent ? cache::InputIdentity(count, selection)
                       : Inputs(count, moved);
  };
  // The rewritten prompt and context of the deepest frontier so far.
  std::vector<ContinuationToken> selected;
  std::shared_ptr<const TextPromptContext> selected_context;
  std::size_t depth = 0, seam = 0, split = 0, exact_depth = 0,
              aligned_stable = 0;
  // The prompt's own tokens already begin a frontier, as an unchanged retry
  // does. Rewriting it to an older frontier's tokens would only change what
  // the identical request samples.
  bool covered = false;
  const auto prompt_inputs = inputs_of(prompt.size(), context.get());
  const auto consider = [&](std::span<const ContinuationToken> frontier,
                            std::span<const std::uint8_t> frontier_input,
                            TrimEdges edges) {
    const auto common = static_cast<std::size_t>(
        std::ranges::mismatch(frontier, prompt).in1 - frontier.begin());
    if (common == prompt.size()) {
      covered = true;
      return;
    }
    if (common == frontier.size()) {
      // Image placeholders repeat one token: other images are no continuation.
      if (std::ranges::equal(prompt_inputs.At(frontier.size()), frontier_input))
        exact_depth = std::max(exact_depth, frontier.size());
      return;
    }
    if (common == 0 || (depth != 0 && frontier.size() <= depth) ||
        frontier.size() <= exact_depth)
      return;
    auto end = FrontierTextEnd(frontier, prompt, common, *impl_->runner, edges);
    if (!end)
      return;
    std::size_t mapped = 0;
    // A prompt ending inside the frontier gains only from a checkpoint
    // exactly at that end: an unchanged retry of an aligned prompt, whose
    // fresh tokenization would otherwise diverge from the retained one.
    const bool inside = end->frontier < frontier.size();
    if (inside) {
      frontier = frontier.first(end->frontier);
      // The whole prompt is rewritten, so its stable boundary moves to the
      // frontier token boundary ending the same text, if there is one.
      mapped = stable;
      if (stable > common) {
        const auto at =
            FrontierTextEnd(frontier, std::span(prompt).first(stable), common,
                            *impl_->runner, edges);
        if (!at || !at->partial.empty() || at->prompt != stable)
          return;
        mapped = at->frontier;
      }
      if ((depth != 0 && frontier.size() <= depth) ||
          frontier.size() <= exact_depth)
        return;
    } else if (stable != 0 && stable < end->prompt) {
      return;
    } else if (stable != 0) {
      mapped = stable - end->prompt + frontier.size();
    }
    std::vector<ContinuationToken> tail;
    if (!end->partial.empty()) {
      // A fragment that does not tokenize back to its own bytes (a split
      // UTF-8 sequence, say) cannot follow the frontier.
      try {
        tail = impl_->runner->Tokenize(end->partial);
      } catch (const std::exception&) {
        return;
      }
      if (tail.empty() || impl_->runner->Decode(tail) != end->partial)
        return;
    }
    const auto aligned_seam = frontier.size() + tail.size();
    if (aligned_seam + (prompt.size() - end->prompt) >= max_tokens)
      return;
    std::vector<ContinuationToken> aligned;
    aligned.reserve(aligned_seam + prompt.size() - end->prompt);
    aligned.assign(frontier.begin(), frontier.end());
    aligned.insert(aligned.end(), tail.begin(), tail.end());
    aligned.insert(aligned.end(), prompt.begin() + end->prompt, prompt.end());
    // Inputs after the seam move with the rewrite, and those before the
    // frontier's end must be the ones the frontier ran.
    auto moved = context;
    if (!independent && !(moved = context->Realigned(
                              aligned, common, end->prompt, aligned_seam)))
      return;
    const auto inputs = inputs_of(aligned.size(), moved.get());
    if (inside) {
      // The frontier's own identity covers its uncut end, which may hold a
      // later image: the checkpoint at the cut checks the inputs reused
      // (#1725).
      const cache::PrefixQuery query{*compatibility, frontier,
                                     inputs.Through(frontier.size())};
      if (impl_->index.CachedPrefixTokens(query) != frontier.size())
        return;
    } else if (!std::ranges::equal(inputs.At(frontier.size()),
                                   frontier_input)) {
      return;
    }
    selected = std::move(aligned);
    selected_context = std::move(moved);
    depth = frontier.size();
    seam = end->prompt;
    split = tail.size();
    aligned_stable = stable != 0 ? mapped + tail.size() : 0;
  };
  for (const auto& entry : impl_->entries) {
    const auto& frontier = entry->live_tokens;
    if (!entry->live || entry->busy || frontier.empty() ||
        &impl_->Compatibility(entry->adapted.get()) != compatibility)
      continue;
    consider(frontier, entry->live_input,
             trimmed ? TrimEdges{entry->reply_starts, entry->reply_ends}
                     : TrimEdges{});
  }
  // Retained checkpoints have no template whitespace-edge metadata of their
  // own: one that begins a live frontier shares its replies' edges, as when
  // a cancelled stream continued it. Otherwise only byte-identical text may
  // be rewritten, as after a cold assignment/restart. A checkpoint carries
  // its images' identity.
  impl_->index.VisitGenerated(*compatibility, [&](auto frontier, auto input) {
    TrimEdges edges;
    for (const auto& entry : impl_->entries) {
      if (!trimmed || !entry->live || entry->busy ||
          &impl_->Compatibility(entry->adapted.get()) != compatibility ||
          entry->live_tokens.size() < frontier.size() ||
          !std::ranges::equal(
              frontier, std::span(entry->live_tokens).first(frontier.size())))
        continue;
      edges = {entry->reply_starts, entry->reply_ends};
      break;
    }
    consider(frontier, input, edges);
  });
  if (covered || depth == 0 || exact_depth >= depth)
    return false;
  if (Logger::Enabled(LogLevel::kDebug))
    Logger::Debug(
        "cache",
        "event=frontier_aligned frontier_tokens=" + std::to_string(depth) +
            " prompt_seam=" + std::to_string(seam) +
            " split_tokens=" + std::to_string(split) +
            " prompt_tokens=" + std::to_string(prompt.size()));
  stable = aligned_stable;
  prompt = std::move(selected);
  context = std::move(selected_context);
  return true;
}
ComponentTextCache::Lease::Lease(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
ComponentTextCache::Lease::~Lease() {
  Invalidate();
}
ContinuationState& ComponentTextCache::Lease::state() const {
  return *impl_->state;
}
std::size_t ComponentTextCache::Lease::cached_tokens() const noexcept {
  return impl_->cached;
}
std::size_t ComponentTextCache::Lease::restored_snapshot_bytes()
    const noexcept {
  return impl_->restored;
}
double ComponentTextCache::Lease::restore_ms() const noexcept {
  return impl_->restore_time;
}
bool ComponentTextCache::Lease::restored_from_disk() const noexcept {
  return impl_->disk_hit;
}
bool ComponentTextCache::Lease::capturing() const noexcept {
  return impl_->capture;
}
ContinuationLookup ComponentTextCache::Lease::lookup() const noexcept {
  return impl_->lookup_result;
}
bool ComponentTextCache::Lease::HasSnapshotFor(
    std::span<const ContinuationToken> tokens) const {
  const std::lock_guard lock(impl_->cache->mutex);
  return impl_->cache->index.HasCheckpoint(
      {impl_->cache->Compatibility(impl_->adapted.get()), tokens,
       cache::InputIdentity(tokens.size(), At(impl_->input, tokens.size()))},
      tokens.size());
}
bool ComponentTextCache::Lease::TryReserveSnapshot(
    std::size_t bytes, std::size_t boundary, bool preserve,
    SnapshotPurpose purpose, std::span<const ContinuationToken> tokens) {
  if (!impl_->capture)
    return false;
  // Grids stay in RAM, except the one this lease persists.
  const bool ram_only =
      purpose == SnapshotPurpose::kHistory && !impl_->DiskGrid(boundary);
  if (!impl_->cache->ram_enabled && (!impl_->cache->queue || ram_only))
    return false;
  if (!boundary || boundary > impl_->prompt.size() ||
      (bytes > impl_->cache->budget && (!impl_->cache->queue || ram_only)))
    return false;
  if (tokens.empty())
    tokens = std::span<const cache::Token>(impl_->prompt).first(boundary);
  // A capture within the disk step has nowhere to go when the RAM cache is
  // off. Refuse it here so callers do not log it as a failed capture.
  if (!impl_->cache->ram_enabled && purpose != SnapshotPurpose::kBranchPoint &&
      impl_->cache->WithinDiskStep(tokens, At(impl_->input, tokens.size()),
                                   impl_->cache->Digest(impl_->adapted.get())))
    return false;
  impl_->capture_boundary = boundary;
  impl_->capture_tokens.assign(tokens.begin(), tokens.end());
  impl_->preserve_source = preserve;
  impl_->purpose = purpose;
  return true;
}
void ComponentTextCache::Lease::SkipSnapshot(SnapshotEventReason reason,
                                             std::size_t bytes,
                                             std::size_t boundary) noexcept {
  try {
    Logger::Info("cache",
                 "schema=component-cache-v1 event=snapshot_skipped reason=" +
                     std::to_string(static_cast<unsigned>(reason)) +
                     " tokens=" + std::to_string(boundary) +
                     " bytes=" + std::to_string(bytes));
  } catch (...) {
  }
}
void ComponentTextCache::Lease::PreparePrefill(std::size_t tokens) {
  // Between this thread's launches: nothing of the model's is in flight.
  if (impl_->cache->resources->settle)
    impl_->cache->resources->settle();
  if (impl_->cache->resources->prepare_prefill)
    impl_->cache->resources->prepare_prefill(tokens);
}

std::size_t ComponentTextCache::Lease::CaptureBytes() const {
  return impl_->entry->history->NewPayloadBytes(
      impl_->cache->resources->adapter->Positions(impl_->slot.Execution()));
}
std::optional<std::size_t> ComponentTextCache::Lease::CaptureBytes(
    std::size_t boundary) const {
  try {
    return impl_->entry->history->NewPayloadBytes(
        impl_->cache->resources->adapter->PrefillCheckpointPositions(
            impl_->slot.Execution(), boundary));
  } catch (const std::invalid_argument& error) {
    // An in-pass checkpoint is an optimisation; the adapter refusing one
    // here must not fail the request.
    Logger::Info("cache",
                 "schema=component-cache-v1 event=in_pass_unsupported tokens=" +
                     std::to_string(boundary) + " cached_tokens=" +
                     std::to_string(impl_->cached) + " reason=" + error.what());
    return std::nullopt;
  }
}
std::unique_ptr<ContinuationSnapshot> ComponentTextCache::Lease::Capture() {
  auto& request = *impl_;
  auto& cache = *request.cache;
  // After this capture, a restored history shares its chunks like any other.
  struct Settle {
    Impl& request;
    ~Settle() { request.SettleCapture(); }
  } settle{request};
  auto positions =
      cache.resources->adapter->Positions(request.slot.Execution());
  const auto bytes = request.entry->history->NewPayloadBytes(positions);
  const auto retain = request.Retain(request.capture_tokens, bytes);
  // Logs why the capture was refused and returns the exception to throw.
  // `requested` is what `site` asked for: the payload for RAM, the metadata
  // or staged bytes for the disk-only path.
  const auto refused = [&](const char* reason, const char* site,
                           std::size_t requested) {
    // A failed log line must not replace the refusal.
    try {
      Logger::Info(
          "cache",
          std::string(
              "schema=component-cache-v1 event=capture_refused reason=") +
              reason +
              " tokens=" + std::to_string(request.capture_tokens.size()) +
              " bytes=" + std::to_string(bytes) + " budget_bytes=" +
              std::to_string(cache.budget) + " site=" + site +
              " requested_bytes=" + std::to_string(requested) +
              " ledger_ram_bytes=" +
              std::to_string(cache.ledger.Snapshot().ram_bytes) +
              BackingFields(*cache.resources));
    } catch (...) {
    }
    return CaptureRefused(reason, site);
  };
  const auto failed = [](const std::exception& error) {
    Logger::Info(
        "cache",
        std::string("schema=component-cache-v1 event=capture_failed reason=") +
            error.what());
  };
  if (!cache.ram_enabled || bytes > cache.budget) {
    const auto reason = cache.ram_enabled ? "over_budget" : "ram_off";
    try {
      return request.CaptureDurable();
    } catch (const DurableCaptureRefused& error) {
      throw refused(reason, error.what(), error.Requested());
    } catch (const cache::ResourceExhausted&) {
      throw refused(reason, "other", 0);
    } catch (const std::exception& error) {
      failed(error);
      throw;
    }
  }
  const auto reclaim = [&] {
    return cache.ReclaimFor(retain) ==
           ComponentTextCache::Impl::Reclaim::kFreed;
  };
  std::shared_ptr<const cache::Checkpoint> checkpoint;
  std::size_t captured_capacity = 0;
  std::size_t borrowed_capacity = 0, copied_payload = 0, shared_capacity = 0;
  while (true) {
    try {
      captured_capacity = 0;
      borrowed_capacity = copied_payload = shared_capacity = 0;
      cache::ResourceReservation buffer_metadata;
      std::vector<ComponentCaptureBuffer> buffers;
      std::vector<std::span<const std::byte>> borrowed;
      // Payloads that share their rows' storage; they need no buffer.
      std::vector<std::optional<cache::Payload>> shared;
      std::size_t next_buffer = 0;
      checkpoint = request.entry->history->Capture(
          {request.capture_tokens,
           request.input.Through(request.capture_tokens.size()), positions,
           request.generated_frontier ? cache::CheckpointPurpose::kGenerated
           : request.purpose == SnapshotPurpose::kHistory
               ? cache::CheckpointPurpose::kGrid
           : request.purpose == SnapshotPurpose::kBranchPoint
               ? cache::CheckpointPurpose::kLearned
               : cache::CheckpointPurpose::kPrompt,
           0},
          [&](const cache::PayloadRequest&) {
            const auto i = next_buffer++;
            auto& buffer = buffers.at(i);
            const bool taken = bool(shared[i]);
            auto storage = taken ? std::move(*shared[i])
                           : borrowed[i].empty()
                               ? buffer.finish()
                               : buffer.borrow(request.slot, borrowed[i]);
            captured_capacity += storage.Bytes();
            if (taken || !borrowed[i].empty())
              borrowed_capacity += storage.Bytes();
            if (taken)
              shared_capacity += storage.Bytes();
            return storage;
          },
          [&](std::span<const cache::PayloadRequest> payloads) {
            buffer_metadata = cache.ledger.Reserve(
                cache::ResourceCategory::kMetadata,
                payloads.size() *
                    (sizeof(ComponentCaptureBuffer) +
                     sizeof(std::span<const std::byte>) + sizeof(std::size_t) +
                     sizeof(std::optional<cache::Payload>)));
            buffers.reserve(payloads.size());
            borrowed.reserve(payloads.size());
            shared.reserve(payloads.size());
            // Small row/tail allocations must not split the remaining runs
            // that larger private states require. Keep equal-size requests
            // in their original order; transfers still follow component order.
            std::vector<std::size_t> allocation_order(payloads.size());
            std::iota(allocation_order.begin(), allocation_order.end(), 0);
            std::ranges::sort(allocation_order, [&](auto a, auto b) {
              return payloads[a].bytes != payloads[b].bytes
                         ? payloads[a].bytes > payloads[b].bytes
                         : a < b;
            });
            const bool share_rows =
                cache.resources->share &&
                cache.resources->adapter->GetCapabilities().shared_restore;
            while (true) {
              try {
                if (request.generated_frontier &&
                    cache.resources->can_capture) {
                  auto metadata = cache.ledger.Reserve(
                      cache::ResourceCategory::kMetadata,
                      2 * payloads.size() * sizeof(cache::PayloadRequest));
                  std::vector<cache::PayloadRequest> with_headroom(
                      payloads.begin(), payloads.end());
                  with_headroom.insert(with_headroom.end(), payloads.begin(),
                                       payloads.end());
                  if (!cache.resources->can_capture(with_headroom)) {
                    if (reclaim())
                      continue;
                    throw FrontierHeadroomRefused();
                  }
                }
                if (cache.resources->can_capture &&
                    !cache.resources->can_capture(payloads))
                  throw cache::ResourceExhausted();
                buffers.resize(payloads.size());
                borrowed.resize(payloads.size());
                shared.resize(payloads.size());
                for (const auto i : allocation_order) {
                  const auto& payload = payloads[i];
                  const bool rows = payload.category ==
                                    cache::ResourceCategory::kBackingAssigned;
                  // Rows whose pages the cache can share cost no backing
                  // and no copy, now or when the slot moves on.
                  // Only for an adapter that keeps its writes off shared
                  // pages and restores them (Capabilities::shared_restore).
                  std::optional<std::span<const std::byte>> view;
                  if (rows && share_rows) {
                    view = cache.resources->adapter->BorrowRowsView(
                        request.slot.Execution(), payload.component,
                        payload.first, payload.end);
                    if (!view->empty() &&
                        (shared[i] = cache.resources->share(payload, *view)))
                      continue;
                  }
                  buffers[i] = cache.resources->allocate(payload);
                  borrowed[i] =
                      buffers[i].borrow && rows
                          ? view ? *view
                                 : cache.resources->adapter->BorrowRowsView(
                                       request.slot.Execution(),
                                       payload.component, payload.first,
                                       payload.end)
                          : std::span<const std::byte>{};
                }
                break;
              } catch (const cache::ResourceExhausted&) {
                // No transfer has started. Release partial allocations before
                // eviction, but keep the plan's shared chunks alive. Rebuilding
                // the whole checkpoint can otherwise lose those predecessors
                // and allocate their rows again after their last owner leaves.
                borrowed.clear();
                buffers.clear();
                shared.clear();
                if (!reclaim())
                  throw;
              }
            }
            TransferBatch transfers(cache.resources->transfer_batch_size);
            for (std::size_t i = 0; i < payloads.size();) {
              if (shared[i] || !borrowed[i].empty()) {
                ++i;
                continue;
              }
              const auto& payload = payloads[i];
              auto end = payload.end;
              auto bytes = payload.bytes;
              auto next = i + 1;
              if (payload.category != cache::ResourceCategory::kPrivateState)
                while (buffers[i].allocation && next < payloads.size() &&
                       !shared[next] && borrowed[next].empty() &&
                       buffers[next].allocation == buffers[i].allocation &&
                       payloads[next].component == payload.component &&
                       payloads[next].category !=
                           cache::ResourceCategory::kPrivateState &&
                       payloads[next].first == end &&
                       buffers[next].bytes.data() ==
                           buffers[i].bytes.data() + bytes) {
                  end = payloads[next].end;
                  bytes += payloads[next].bytes;
                  ++next;
                }
              const std::span<std::byte> buffer(buffers[i].bytes.data(), bytes);
              transfers.Add(
                  [&] { return cache.resources->stream(); },
                  [&](cache::Stream& stream) {
                    return payload.category ==
                                   cache::ResourceCategory::kPrivateState
                               ? cache.resources->adapter->CapturePrivate(
                                     request.slot.Execution(),
                                     payload.component, buffer, stream)
                               : cache.resources->adapter->CopyRowsOut(
                                     request.slot.Execution(),
                                     payload.component, payload.first, end,
                                     buffer, stream);
                  });
              copied_payload += bytes;
              i = next;
            }
            transfers.Finish();
          });
      break;
    } catch (const FrontierHeadroomRefused&) {
      // Do not bypass the foreground reserve through optional disk staging.
      // The live frontier remains usable until its eventual reassignment.
      Logger::Info("cache", "event=frontier_capture_refused reason=headroom");
      return {};
    } catch (const cache::ResourceExhausted&) {
      if (!reclaim()) {
        // No disk fallback for this capture: RAM was its only place.
        const char* site = "ram";
        std::size_t requested = bytes;
        if (cache.queue && (request.purpose != SnapshotPurpose::kHistory ||
                            request.DiskGrid(request.capture_tokens.size()))) {
          // The disk fallback returning nothing already holds a checkpoint
          // within its step of this boundary.
          site = "disk_step";
          requested = 0;
          try {
            if (auto durable = request.CaptureDurable())
              return durable;
          } catch (const DurableCaptureRefused& error) {
            // Disk staging or its metadata did not fit either.
            site = error.what();
            requested = error.Requested();
          } catch (const cache::ResourceExhausted&) {
            site = "other";
          } catch (const std::exception& error) {
            failed(error);
            throw;
          }
        }
        throw refused("byte_capacity", site, requested);
      }
    } catch (const std::exception& error) {
      failed(error);
      throw;
    }
  }
  ++request.metrics.captures;
  request.metrics.captured_checkpoint_ids.push_back(checkpoint->Id().value);
  request.metrics.captured_bytes += captured_capacity;
  request.metrics.borrowed_capacity_bytes += borrowed_capacity;
  request.metrics.copied_payload_bytes += copied_payload;
  request.metrics.shared_payload_bytes += shared_capacity;
  auto snapshot = std::make_unique<ComponentSnapshot>();
  snapshot->checkpoint = std::move(checkpoint);
  snapshot->bytes = bytes;
  return snapshot;
}
std::size_t ComponentTextCache::Lease::PublishSnapshot(
    std::vector<ContinuationToken> tokens,
    std::shared_ptr<const ContinuationSnapshot> snapshot, bool preserve) {
  const auto* component =
      dynamic_cast<const ComponentSnapshot*>(snapshot.get());
  if (component && component->durable) {
    const auto started = Clock::now();
    impl_->metrics.disk_queued_bytes +=
        impl_->cache->Persist(component->durable);
    impl_->metrics.disk_enqueue_ms +=
        std::chrono::duration<double, std::milli>(Clock::now() - started)
            .count();
    return 0;
  }
  if (!component || !component->checkpoint)
    return 0;
  auto retain = impl_->Retain(tokens);
  retain.preserve_source = preserve;
  bool admitted;
  {
    const std::lock_guard lock(impl_->cache->mutex);
    admitted = impl_->cache->retention.Admit(
        retain, [&] { return component->checkpoint; });
  }
  impl_->cache->DrainDemotion();
  if (!admitted)
    return 0;
  if (retain.purpose == cache::RetentionPurpose::kHistory) {
    if (impl_->edit_boundary_count == impl_->edit_boundaries.size())
      throw std::logic_error("too many edit boundaries in one turn");
    impl_->edit_boundaries[impl_->edit_boundary_count++] =
        component->checkpoint->Id();
  }
  if (!impl_->persist)
    return component->bytes;
  try {
    const auto started = Clock::now();
    impl_->metrics.disk_queued_bytes += impl_->cache->Persist(
        component->checkpoint, false,
        impl_->DiskGrid(component->checkpoint->Boundary()));
    impl_->metrics.disk_enqueue_ms +=
        std::chrono::duration<double, std::milli>(Clock::now() - started)
            .count();
  } catch (const std::exception& error) {
    Logger::Info("cache", std::string("event=persistence_refused reason=") +
                              error.what());
  }
  return component->bytes;
}
std::size_t ComponentTextCache::Lease::Commit(
    std::vector<ContinuationToken> tokens,
    std::shared_ptr<const ContinuationSnapshot> snapshot,
    std::vector<ContinuationToken> live) {
  if (!impl_->capture) {
    Invalidate();
    return 0;
  }
  const auto bytes =
      snapshot ? PublishSnapshot(std::move(tokens), std::move(snapshot), true)
               : 0;
  if (live.empty()) {
    Invalidate();
    return bytes;
  }
  // Optional frontier capture runs after commit when the device is idle.
  // Concurrent foreground leases keep the existing exclusive capture path;
  // an idle task must never race their execution or a new slot admission.
  bool async_frontier = false;
  const bool capture_frontier =
      live.size() > impl_->prompt.size() &&
      (impl_->cache->ram_enabled || (impl_->persist && impl_->cache->queue));
  // Clear admission's barrier even if commit bookkeeping fails before launch.
  struct FrontierBarrier {
    ComponentTextCache::Impl* cache;
    ComponentTextCache::Impl::Entry* entry;
    bool armed{};
    ~FrontierBarrier() {
      if (armed) {
        const std::lock_guard lock(cache->mutex);
        entry->frontier_active = false;
        cache->frontier_ready.notify_all();
      }
    }
  } barrier{impl_->cache, impl_->entry};
  if (capture_frontier) {
    const std::lock_guard lock(impl_->cache->mutex);
    async_frontier =
        std::ranges::none_of(impl_->cache->entries, [&](const auto& e) {
          return e.get() != impl_->entry &&
                 (e->busy || e->reserved || e->frontier_active);
        });
    if (async_frontier) {
      impl_->entry->frontier_active = true;
      barrier.armed = true;
    }
  }
  if (capture_frontier && !async_frontier) {
    try {
      impl_->generated_frontier = true;
      impl_->capture_tokens = live;
      impl_->capture_boundary = live.size();
      impl_->purpose = SnapshotPurpose::kContinuation;
      impl_->preserve_source = false;
      if (auto frontier = Capture())
        (void)PublishSnapshot(live, std::move(frontier), false);
    } catch (const std::exception& error) {
      Logger::Info("cache",
                   "event=frontier_capture_refused " + FrontierRefusal(error));
    }
  }
  auto positions =
      impl_->cache->resources->adapter->Positions(impl_->slot.Execution());
  const auto location = impl_->slot.Location();
  impl_->slot.Commit();
  // The live frontier's index record is optional: a session without one
  // restores from a retained checkpoint, if any. A failed allocation, such as
  // a full ledger, reclaims retained records until the record fits, then
  // leaves the frontier unindexed rather than failing the reply.
  const auto index_live = [&] {
    try {
      impl_->entry->live = impl_->cache->index.Insert(
          cache::LiveFrontier{location, impl_->entry->live_tokens,
                              impl_->cache->Compatibility(impl_->adapted.get()),
                              impl_->entry->live_input, positions});
      return true;
    } catch (const std::bad_alloc&) {
      return false;
    }
  };
  bool indexed;
  {
    const std::lock_guard lock(impl_->cache->mutex);
    auto& starts = impl_->entry->reply_starts;
    auto& ends = impl_->entry->reply_ends;
    starts = std::move(impl_->reply_starts);
    ends = std::move(impl_->reply_ends);
    if (live.size() > impl_->prompt.size()) {
      starts.push_back(impl_->prompt.size());
      ends.push_back(live.size() - 1);
      ends.push_back(live.size());
    }
    impl_->entry->live_tokens = live;
    // The idle session keeps its frontier's pages.
    if (impl_->account)
      (void)impl_->account->SetNeed(live.size());
    // The inputs the frontier ran: prefill may have stopped before a later
    // image of the prompt (#1725).
    impl_->entry->live_input =
        At(impl_->input, std::min(live.size(), impl_->prompt.size()));
    indexed = index_live();
    if (indexed)
      impl_->entry->busy = false;
  }
  if (!indexed) {
    auto& cache = *impl_->cache;
    // Retry under the reclaim's lock, before draining its demotion: the
    // demotion's disk job charges the metadata the reclaim just freed. Queued
    // disk writes are kept, since one may be this turn's frontier checkpoint.
    for (bool reclaimed = true; !indexed && reclaimed;) {
      try {
        const std::lock_guard lock(cache.mutex);
        reclaimed = cache.retention.Reclaim(cache::RetentionRequest{});
        indexed = reclaimed && index_live();
      } catch (const std::exception&) {
        // The reply stands; only the frontier's index record is lost.
        reclaimed = false;
      }
      cache.DrainDemotion();
    }
    {
      const std::lock_guard lock(cache.mutex);
      impl_->entry->busy = false;
    }
    if (!indexed)
      Logger::Info("cache",
                   "schema=component-cache-v1 event=live_frontier_refused "
                   "reason=allocation tokens=" +
                       std::to_string(live.size()));
  }
  impl_->active = false;
  if (async_frontier) {
    auto* cache = impl_->cache;
    auto* entry = impl_->entry;
    try {
      // Publish the joinable handle before completion can wake admission.
      const std::lock_guard launch_lock(cache->mutex);
      // All task inputs are independent of the completed request facade.
      // Teardown joins the bounded per-slot task before draining disk jobs.
      entry->frontier_worker =
          std::thread([cache, entry, location, input = impl_->input,
                       adapted = impl_->adapted, prompt = impl_->prompt,
                       stable = impl_->stable, cached = impl_->cached,
                       source = impl_->source, persist = impl_->persist,
                       live = entry->live_tokens] {
            try {
              auto slot = entry->slot->Acquire(location);
              std::unique_ptr<Impl> request;
              try {
                request =
                    std::make_unique<Impl>(cache, entry, std::move(slot),
                                           prompt, input, adapted, stable);
              } catch (...) {
                slot.Commit();
                throw;
              }
              Lease task(std::move(request));
              task.impl_->active = false;
              try {
                task.impl_->persist = persist;
                task.impl_->cached = cached;
                task.impl_->source = source;
                task.impl_->generated_frontier = true;
                task.impl_->capture_tokens = live;
                task.impl_->capture_boundary = live.size();
                if (auto frontier = task.Capture())
                  (void)task.PublishSnapshot(live, std::move(frontier), false);
              } catch (...) {
                task.impl_->slot.Commit();
                throw;
              }
              task.impl_->slot.Commit();
            } catch (const std::exception& error) {
              Logger::Info("cache", "event=frontier_capture_refused " +
                                        FrontierRefusal(error));
            }
            {
              const std::lock_guard lock(cache->mutex);
              entry->frontier_active = false;
            }
            cache->frontier_ready.notify_all();
          });
      barrier.armed = false;
    } catch (...) {
      // The barrier releases admission; the live frontier stays reusable.
    }
  }
  return bytes;
}
void ComponentTextCache::Lease::Invalidate() noexcept {
  if (!impl_ || !impl_->active)
    return;
  impl_->SettleCapture();
  try {
    impl_->state->SetCancellationCheck({});
    impl_->slot = {};
    if (impl_->account)
      (void)impl_->account->SetNeed(0);
    impl_->entry->history.reset();
    const std::lock_guard lock(impl_->cache->mutex);
    impl_->entry->branch.reset();
    impl_->entry->durable.reset();
    impl_->entry->busy = false;
  } catch (...) {
  }
  impl_->active = false;
}

std::vector<ComponentTextCache::Lease::PlannedCapture>
ComponentTextCache::Lease::PlannedCaptures(
    std::size_t stable, std::span<const std::size_t> branch_points) const {
  // Off with no disk cache, or a read-only lease, keeps no checkpoint.
  if (!impl_->capture || (!impl_->cache->ram_enabled && !impl_->cache->queue))
    return {};
  const auto& adapter = *impl_->cache->resources->adapter;
  // Checkpoints closer than a window share their window rows, so this bound
  // can only plan fewer captures than RAM holds.
  const auto private_bytes = FixedCheckpointBytes(adapter.Components());
  const std::vector<cache::Rows> branches(branch_points.begin(),
                                          branch_points.end());
  const auto plan = cache::PlanCaptures(
      adapter, impl_->slot.Execution(),
      {impl_->prompt.size(),
       impl_->cached,
       stable,
       0,
       true,
       false,
       {},
       cache::GridLimit(impl_->cache->budget, private_bytes),
       branches});
  std::vector<PlannedCapture> captures;
  for (const auto& capture : plan)
    if (!capture.required &&
        !HasSnapshotFor(std::span<const cache::Token>(impl_->prompt)
                            .first(capture.boundary)))
      captures.push_back(
          {static_cast<std::size_t>(capture.boundary),
           capture.purpose == cache::CheckpointPurpose::kLearned});
  return captures;
}
void ComponentTextCache::Lease::PersistGrid(
    std::span<const std::size_t> planned, std::size_t boundary) {
  // A later question about the same long document diverges inside the
  // prompt this lease persists at `boundary`, so that checkpoint cannot
  // serve it. Persist the deepest planned grid clear of the question too.
  // The gap leaves the next prompt checkpoint its disk step above the grid
  // even when that question is up to an eighth of the prompt long.
  impl_->disk_grid = 0;
  if (!impl_->capture || !impl_->persist || !impl_->cache->queue)
    return;
  const auto step = impl_->cache->disk_step;
  const auto gap = std::max(step, boundary / 8) + step;
  for (const auto position : planned)
    if (position < boundary && boundary - position >= gap)
      impl_->disk_grid = std::max(impl_->disk_grid, position);
}
ComponentCacheMetrics ComponentTextCache::Lease::Metrics() const {
  auto report = impl_->metrics;
  report.ledger = impl_->cache->ledger.Snapshot();
  if (impl_->cache->queue)
    report.persistence = impl_->cache->queue->Stats();
  for (const auto& entry : impl_->cache->entries) {
    const auto spill = entry->slot->Metrics();
    report.spill.idle_bytes += spill.idle_bytes;
    report.spill.foreground_bytes += spill.foreground_bytes;
    report.spill.idle_copy_ns += spill.idle_copy_ns;
    report.spill.foreground_copy_ns += spill.foreground_copy_ns;
    report.spill.stream_wait_ns += spill.stream_wait_ns;
    report.spill.residual_wait_ns += spill.residual_wait_ns;
    report.spill.reassignments += spill.reassignments;
    report.spill.idle_failures += spill.idle_failures;
  }
  return report;
}

bool ComponentTextCache::restores_beside_decode() const noexcept {
  return impl_->resources->restore_beside_decode;
}

bool ComponentTextCache::shared_state() const noexcept {
  return mem::StateLedger::Process().PromiseCap() != 0 &&
         std::ranges::any_of(impl_->entries,
                             [](const auto& e) { return bool(e->account); });
}

std::size_t ComponentTextCache::StateBytesFor(std::size_t tokens) const {
  if (!shared_state())
    return 0;
  for (const auto& entry : impl_->entries)
    if (entry->account)
      return entry->account->BytesFor(tokens);
  return 0;
}

std::size_t ComponentTextCache::ReclaimableStateBytes() const {
  if (!shared_state())
    return 0;
  const std::lock_guard lock(impl_->mutex);
  std::size_t bytes = 0;
  for (const auto& entry : impl_->entries)
    if (entry->account && !entry->reserved)
      bytes += entry->busy ? entry->account->tail_bytes()
                           : entry->account->charged_bytes();
  return bytes;
}

std::optional<ComponentTextCache::StateClaim> ComponentTextCache::ReserveState(
    std::size_t bytes, std::span<const ContinuationToken> prompt,
    const TextPromptContext* context, std::chrono::milliseconds write_wait,
    bool reuse, std::size_t stable, bool capture) {
  StateClaim claim{.reservation = mem::StateReservation(bytes)};
  if (claim.reservation.ok())
    return claim;
  if (!shared_state())
    return std::nullopt;

  const std::size_t lookup_stable = std::min(stable, prompt.size());
  std::size_t continued = 0;
  {
    std::unique_lock lock(impl_->mutex);
    impl_->frontier_ready.wait(lock, [&] {
      return std::ranges::none_of(
          impl_->entries, [](const auto& e) { return e->frontier_active; });
    });
    if (impl_->catalog)
      impl_->catalog->Reconcile();
    const auto* compatibility =
        reuse ? impl_->TreeOf(SelectionOf(context)) : nullptr;
    if (compatibility) {
      const auto input = Inputs(prompt.size(), context);
      const auto found = impl_->index.Lookup(
          {*compatibility, prompt, input, lookup_stable, /*reuse=*/true});
      if (found.selected && found.selected->live) {
        const std::size_t slot = found.selected->live->slot.value - 1;
        auto& selected = *impl_->entries.at(slot);
        if (!selected.busy && !selected.reserved && selected.account) {
          continued = selected.account->charged_bytes();
          if (continued != 0)
            claim.pinned_slot = impl_->PinSlotLocked(slot);
        }
      }
    }
  }

  // A read-only request keeps no frontier when it ends, so continuing the
  // pinned one in place would consume another session's live state. While
  // the pin protects it, fit the whole claim beside it when state no disk
  // write reads covers it: busy sessions' tails and idle sessions' state.
  // That reclaim is lossless, so it never waits for or drops a write;
  // otherwise continue the frontier as a capturing request would. A race
  // after this estimate (a session committing, another reservation) can
  // still leave the reclaim short after it freed idle frontiers.
  if (!capture && claim.pinned_slot) {
    const auto& ledger = mem::StateLedger::Process();
    mem::StateReservation beside(bytes);
    std::size_t ready = 0;
    if (!beside.ok()) {
      const std::lock_guard lock(impl_->mutex);
      for (const auto& entry : impl_->entries) {
        if (!entry->account || entry->reserved ||
            Impl::ObservedWrites(*entry).since)
          continue;
        ready += entry->busy ? entry->account->tail_bytes()
                             : entry->account->charged_bytes();
      }
    }
    if (!beside.ok() && ledger.ChargeableBytes() + ready >= bytes &&
        ReclaimState(bytes, prompt, context, write_wait, reuse, lookup_stable,
                     /*lossless=*/true))
      beside = mem::StateReservation(bytes);
    if (beside.ok()) {
      claim.pinned_slot.reset();
      claim.reservation = std::move(beside);
      return claim;
    }
  }

  const std::size_t needed = bytes > continued ? bytes - continued : 0;
  if (needed == 0) {
    claim.reservation = mem::StateReservation(0);
    return claim;
  }
  claim.reservation = mem::StateReservation(needed);
  if (!claim.reservation.ok()) {
    const auto& ledger = mem::StateLedger::Process();
    if (ledger.ChargeableBytes() + ReclaimableStateBytes() < needed ||
        !ReclaimState(needed, prompt, context, write_wait, reuse,
                      lookup_stable))
      return std::nullopt;
    claim.reservation = mem::StateReservation(needed);
    if (!claim.reservation.ok())
      return std::nullopt;
  }
  return claim;
}

std::size_t ComponentTextCache::RelieveHostPressure(
    const ext::HostMemorySample& sample, std::optional<std::uint64_t> reserve) {
  auto& impl = *impl_;
  // Idle: nothing is in flight, so what waits for the device costs nothing.
  if (impl.resources->settle)
    impl.resources->settle();
  const auto shortfall =
      reserve ? (sample.available < *reserve ? *reserve - sample.available : 0)
              : ext::HostReserveShortfallBytes(sample);
  if (!shortfall) {
    impl.host_pressure_reported = false;
    return 0;
  }
  if (!impl.ram_enabled || !impl.resources->release_host)
    return 0;
  const auto want = static_cast<std::size_t>(
      std::min<std::uint64_t>(shortfall + kHostPressureReliefBytes,
                              std::numeric_limits<std::size_t>::max()));
  const auto start = Clock::now();
  std::size_t released = 0, evicted = 0;
  for (;;) {
    released += impl.resources->release_host(want - released);
    if (released >= want)
      break;
    // Free whole units by evicting the least valuable checkpoint, as when
    // sessions borrow the cache's pages back.
    impl.DiscardUnusedFrontierWrites();
    bool reclaimed;
    {
      const std::lock_guard lock(impl.mutex);
      reclaimed = impl.retention.Reclaim(cache::RetentionRequest{});
    }
    impl.DrainDemotion();
    if (!reclaimed)
      break;
    ++evicted;
  }
  // Once per pressure episode when nothing more can go; each release.
  if (released || evicted || !impl.host_pressure_reported) {
    impl.host_pressure_reported = true;
    Logger::Warn("cache",
                 "schema=component-cache-v1 event=host_pressure_release "
                 "shortfall_bytes=" +
                     std::to_string(shortfall) +
                     " wanted_bytes=" + std::to_string(want) +
                     " released_bytes=" + std::to_string(released) +
                     " evicted=" + std::to_string(evicted) + " ms=" +
                     std::to_string(std::chrono::duration<double, std::milli>(
                                        Clock::now() - start)
                                        .count()) +
                     " " + ext::DescribeHostMemory(sample));
  }
  return released;
}

std::size_t ComponentTextCache::RetireAgedDisk() {
  return impl_->RetireAgedDisk();
}

bool ComponentTextCache::ReclaimState(std::size_t bytes,
                                      std::span<const ContinuationToken> prompt,
                                      const TextPromptContext* context,
                                      std::chrono::milliseconds write_wait,
                                      bool reuse, std::size_t stable,
                                      bool lossless) {
  auto& ledger = mem::StateLedger::Process();
  if (!shared_state() || ledger.ChargeableBytes() >= bytes)
    return true;
  const auto start = Clock::now();
  std::size_t tail_bytes = 0, frontier_bytes = 0, frontiers = 0;
  // Frontiers kept for a disk write still reading them, and those dropped
  // with their write after `write_wait`.
  std::size_t deferred = 0, dropped_writes = 0;
  // Where the time goes: unmapping waits for the device; reassigning a slot
  // copies rows checkpoints still borrow from it.
  double unmap_ms = 0, reassign_ms = 0;
  const auto since = [](Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
  };
  const auto log = [&](bool enough) {
    // Dropping a frontier with its disk write loses that checkpoint.
    (dropped_writes != 0 ? Logger::Warn : Logger::Info)(
        "memory",
        "event=state_reclaimed needed_bytes=" + std::to_string(bytes) +
            " tail_bytes=" + std::to_string(tail_bytes) +
            " frontier_bytes=" + std::to_string(frontier_bytes) +
            " frontiers=" + std::to_string(frontiers) +
            " deferred_writes=" + std::to_string(deferred) +
            " dropped_writes=" + std::to_string(dropped_writes) +
            " reassign_ms=" + std::to_string(reassign_ms) +
            " unmap_ms=" + std::to_string(unmap_ms) +
            " chargeable_bytes=" + std::to_string(ledger.ChargeableBytes()) +
            " enough=" + (enough ? "true" : "false") + " ms=" +
            std::to_string(
                std::chrono::duration<double, std::milli>(Clock::now() - start)
                    .count()));
  };
  // 1. Pages mapped past each session's need: ahead mappings and an older,
  // longer conversation's rows. No state is lost. Busy sessions have no
  // work in flight here either, and their need covers what they write. A
  // session without a live frontier may still lend rows past its need to
  // checkpoints that have not copied them (an uncommitted release keeps
  // them borrowed): those go through reassignment below, which preserves
  // them first. A disk write that reads rows in place keeps them mapped
  // until it finishes: unmapped, its later pieces would read pages mapped
  // again, zeroed.
  std::vector<std::pair<Impl::Entry*, std::size_t>> tails;
  {
    const std::lock_guard lock(impl_->mutex);
    for (auto& entry : impl_->entries)
      if (entry->account && !entry->reserved && (entry->busy || entry->live))
        tails.emplace_back(entry.get(), Impl::ObservedWrites(*entry).tokens);
  }
  for (const auto& [entry, written] : tails) {
    if (entry->account->tail_bytes() == 0)
      continue;
    const auto trim_start = Clock::now();
    tail_bytes += entry->account->TrimTo(
        std::max(entry->account->need_tokens(), written));
    unmap_ms += since(trim_start);
    if (ledger.ChargeableBytes() >= bytes) {
      log(true);
      return true;
    }
  }
  // 2. Idle sessions' live frontiers, cheapest to lose first (the order
  // cold admission takes slots in), never the frontier this prompt would
  // continue. Reassigning the slot preserves checkpoints that borrow its
  // rows before they go. A frontier a disk write still reads goes last:
  // reassignment would fail that write, and with it the checkpoint that
  // lets the conversation come back. Within `write_wait` of its capture it
  // stays: the caller retries once the write has finished.
  std::optional<std::size_t> keep;
  struct Candidate {
    Impl::Entry* entry;
    std::optional<Clock::time_point> writing;
  };
  std::vector<Candidate> order;
  {
    const std::lock_guard lock(impl_->mutex);
    if (reuse) {
      const auto input = Inputs(prompt.size(), context);
      if (const auto* compatibility = impl_->TreeOf(SelectionOf(context))) {
        const auto found = impl_->index.Lookup({*compatibility, prompt, input,
                                                std::min(stable, prompt.size()),
                                                /*reuse=*/true});
        if (found.selected && found.selected->live)
          keep = found.selected->live->slot.value - 1;
      }
    }
    for (std::size_t i = 0; i < impl_->entries.size(); ++i) {
      auto& entry = *impl_->entries[i];
      if (entry.busy || entry.reserved || !entry.account ||
          (keep && *keep == i) || entry.account->charged_bytes() == 0)
        continue;
      order.push_back({&entry, Impl::ObservedWrites(entry).since});
    }
    std::ranges::sort(order, [&](const auto& a, const auto& b) {
      return std::pair(a.writing.has_value(), impl_->ColdRank(*a.entry)) <
             std::pair(b.writing.has_value(), impl_->ColdRank(*b.entry));
    });
  }
  const auto now = Clock::now();
  for (const auto& [entry, writing] : order) {
    if (writing && (lossless || now - *writing < write_wait)) {
      ++deferred;
      continue;
    }
    {
      const std::lock_guard lock(impl_->mutex);
      if (entry->busy || entry->reserved)
        continue;
      const bool still_writing = bool(Impl::ObservedWrites(*entry).since);
      if (lossless && still_writing)
        continue;
      if (writing && still_writing)
        ++dropped_writes;
      entry->busy = true;
      if (entry->live) {
        impl_->index.Erase(*entry->live);
        entry->live.reset();
      }
      entry->live_tokens.clear();
      entry->reply_starts.clear();
      entry->reply_ends.clear();
      entry->branch = std::make_shared<const std::uint8_t>(0);
      entry->durable.reset();
    }
    try {
      if (entry->frontier_worker.joinable())
        entry->frontier_worker.join();
      const std::size_t charged = entry->account->charged_bytes();
      {
        const auto reassign_start = Clock::now();
        auto lease = entry->slot->Acquire();
        reassign_ms += since(reassign_start);
        // Its queued in-place writes now fail: drop them before admission.
        impl_->DiscardRetiredWrites(*entry);
        const auto trim_start = Clock::now();
        entry->account->TrimTo(0);
        unmap_ms += since(trim_start);
      }
      frontier_bytes += charged - entry->account->charged_bytes();
      ++frontiers;
    } catch (const std::exception& error) {
      Logger::Warn("memory", std::string("event=state_reclaim_failed reason=") +
                                 error.what());
    }
    {
      const std::lock_guard lock(impl_->mutex);
      entry->busy = false;
    }
    impl_->frontier_ready.notify_all();
    if (ledger.ChargeableBytes() >= bytes) {
      log(true);
      return true;
    }
  }
  // Nothing to free is the common case while requests wait: stay quiet.
  if (tail_bytes != 0 || frontiers != 0)
    log(false);
  return false;
}

}  // namespace gufo::server
