#ifndef GUFO_SERVER_COMPONENT_TEXT_CACHE_HPP_
#define GUFO_SERVER_COMPONENT_TEXT_CACHE_HPP_

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>

#include "gufo/ext/text.hpp"
#include "src/ext/host_budget.hpp"
#include "src/runtime/cache/checkpoint.hpp"
#include "src/runtime/cache/component_resources.hpp"
#include "src/runtime/cache/streaming.hpp"
#include "src/runtime/mem/account.hpp"
#include "src/serving/text/component_cache_metrics.hpp"
#include "src/serving/text/continuation_types.hpp"
#include "src/serving/text/device_identity.hpp"
#include "src/serving/text/text_lora.hpp"
#include "src/serving/text/text_publication_wait.hpp"

namespace gufo::server {
using ext::TextModelRunner;
using ext::TextPromptContext;
using ext::TextRunnerDiskCacheOptions;
using ext::TextRunnerExpertCacheClaim;
using ext::TextRunnerState;

// The capture/backing contracts are cache-owned (RFC step 6); these aliases
// keep the serving spelling.
using cache::ComponentCacheResources;
using cache::ComponentCaptureBuffer;

// Sizes a streamed model's expert cache once the sessions exist and the
// prompt cache committed its backing: what the cache holds plus the memory it
// may grow into (Store::AvailableBytes), less the runner's headroom and, in
// host memory, the prompt-cache budget still to commit (`pending`, logged
// with what the backing committed, which may be less than it prepared).
// `resources` holds the `backing_bytes`; `budget` is the prompt cache's, for
// the log. Both ranks of a TP pair do this for their own store.
void FitExpertCache(const TextRunnerExpertCacheClaim& claim,
                    const ComponentCacheResources& resources,
                    std::size_t backing_bytes, std::size_t budget);

// Model-independent serving orchestration; the model supplies physical storage
// and binds its ordinary execution facade to adapter-owned slots.
class ComponentTextCache {
public:
  struct Impl;
  class Lease {
  public:
    struct Impl;
    explicit Lease(std::unique_ptr<Impl>);
    ~Lease();
    Lease(const Lease&) = delete;
    [[nodiscard]] ContinuationState& state() const;
    [[nodiscard]] bool cache_hit() const noexcept {
      return cached_tokens() != 0;
    }
    [[nodiscard]] std::size_t cached_tokens() const noexcept;
    [[nodiscard]] std::size_t restored_snapshot_bytes() const noexcept;
    [[nodiscard]] double restore_ms() const noexcept;
    [[nodiscard]] bool restored_from_disk() const noexcept;
    [[nodiscard]] bool capturing() const noexcept;
    [[nodiscard]] ContinuationLookup lookup() const noexcept;
    [[nodiscard]] bool HasSnapshotFor(std::span<const ContinuationToken>) const;
    [[nodiscard]] bool TryReserveSnapshot(
        std::size_t, std::size_t, bool = false,
        SnapshotPurpose = SnapshotPurpose::kContinuation,
        std::span<const ContinuationToken> = {});
    void SkipSnapshot(SnapshotEventReason, std::size_t, std::size_t) noexcept;
    std::size_t PublishSnapshot(std::vector<ContinuationToken>,
                                std::shared_ptr<const ContinuationSnapshot>,
                                bool = false);
    std::size_t Commit(std::vector<ContinuationToken>,
                       std::shared_ptr<const ContinuationSnapshot> = {},
                       std::vector<ContinuationToken> = {});
    void Invalidate() noexcept;
    [[nodiscard]] std::size_t CaptureBytes() const;
    // The same for a checkpoint taken at `boundary` inside a prefill pass.
    // Nullopt when the adapter cannot take one there: the caller captures
    // at a pass boundary instead. Never a reason to fail the request (#1240).
    [[nodiscard]] std::optional<std::size_t> CaptureBytes(
        std::size_t boundary) const;
    [[nodiscard]] std::unique_ptr<ContinuationSnapshot> Capture();
    void PreparePrefill(std::size_t tokens);
    [[nodiscard]] ComponentCacheMetrics Metrics() const;
    /// An optional checkpoint prefill captures on the way. `branch` marks a
    /// point other prompts are expected to share, from `branch_points`.
    struct PlannedCapture {
      std::size_t boundary{0};
      bool branch{false};
    };
    [[nodiscard]] std::vector<PlannedCapture> PlannedCaptures(
        std::size_t stable,
        std::span<const std::size_t> branch_points = {}) const;
    /// Also persists one of the `planned` grid captures: the deepest far
    /// enough below the prompt checkpoint at `boundary` to serve another
    /// question about the same prefix after RAM has lost it.
    void PersistGrid(std::span<const std::size_t> planned,
                     std::size_t boundary);

  private:
    friend class ComponentTextCache;
    std::unique_ptr<Impl> impl_;
  };
  // Ledger room for index and request metadata when the RAM cache is off. It
  // caps accounting only; the memory is not reserved. A caller sizing the
  // ledger from host RAM keeps at least this much, so a host short of its
  // reserve still loads the model with the cache off.
  static constexpr std::size_t kOffMetadataBytes = std::size_t{64} << 20;
  // Slots allocate under the larger of ram_bytes and ceiling_bytes, so a
  // smaller budget does not refuse what they pin. The RAM limit then becomes
  // the budget plus those pins, within the host ceiling. With `ram_enabled`
  // false, ram_bytes is ignored: no checkpoint stays in RAM and no backing is
  // committed, unless a disk cache needs some to stage captures. A streamed
  // model's expert cache (`experts`, from the load-time claim) is sized once
  // the prompt cache's backing exists.
  /// Runs a restore's copies (cache::RestoreCopyRunner), told how long they
  /// would stop the calling thread.
  using RestoreRunner =
      std::function<void(std::chrono::microseconds inline_estimate,
                         const std::function<void()>& copies)>;
  ComponentTextCache(std::shared_ptr<TextModelRunner>, std::size_t,
                     std::size_t ram_bytes,
                     const std::optional<TextRunnerDiskCacheOptions>&,
                     bool automatic_ram = false, std::size_t ceiling_bytes = 0,
                     bool ram_enabled = true,
                     TextRunnerExpertCacheClaim experts = {},
                     std::function<std::size_t()> automatic_ram_limit = {});
  ~ComponentTextCache();
  // Tests only. While one is alive, caches constructed on its thread wait at
  // most `other_cap` for another conversation's disk writes that read the
  // slot an acquire takes, in place of 1.5 s, and at most `own_cap`, when
  // given, for writes of a prefix of the prompt, in place of 5 s: a test
  // write may take longer than that on a loaded host or a slow disk.
  class WriteWaitTesting {
  public:
    explicit WriteWaitTesting(
        std::chrono::milliseconds other_cap,
        std::optional<std::chrono::milliseconds> own_cap = std::nullopt);
    ~WriteWaitTesting();
    WriteWaitTesting(const WriteWaitTesting&) = delete;
    WriteWaitTesting& operator=(const WriteWaitTesting&) = delete;
    std::chrono::milliseconds other_cap;
    std::optional<std::chrono::milliseconds> own_cap;

  private:
    const WriteWaitTesting* previous_;
  };
  // Tests only. While one is alive, caches constructed on its thread use
  // `allowance_bytes` in place of cache::DiskMetadataAllowance and pass their
  // disk store to `recovered` before fitting recovered checkpoints to it.
  class DiskMetadataTesting {
  public:
    explicit DiskMetadataTesting(
        std::size_t allowance_bytes,
        std::function<void(cache::DiskStore&)> recovered = {});
    ~DiskMetadataTesting();
    DiskMetadataTesting(const DiskMetadataTesting&) = delete;
    DiskMetadataTesting& operator=(const DiskMetadataTesting&) = delete;
    std::size_t allowance_bytes;
    std::function<void(cache::DiskStore&)> recovered;

  private:
    const DiskMetadataTesting* previous_;
  };
  // Tests only. While one is alive, caches constructed on its thread stamp
  // and age disk checkpoints with `clock` in place of the system clock. The
  // cache keeps a copy; what it captures must outlive the cache.
  class DiskClockTesting {
  public:
    using Clock = std::function<std::chrono::system_clock::time_point()>;
    explicit DiskClockTesting(Clock clock);
    ~DiskClockTesting();
    DiskClockTesting(const DiskClockTesting&) = delete;
    DiskClockTesting& operator=(const DiskClockTesting&) = delete;
    Clock clock;

  private:
    const DiskClockTesting* previous_;
  };
  // State reserved ahead of choosing a session (ReserveState): incremental
  // ledger bytes plus an optional RAII pin on the idle live frontier that
  // `prompt` continues so neither reclaim nor another request can take it
  // before Acquire().
  struct StateClaim {
    mem::StateReservation reservation;
    std::shared_ptr<void> pinned_slot;
  };
  // With `state_tokens`, the session the prompt lands on claims them from
  // the shared state budget (StateAccount::Claim), drawing on
  // `reservation` first. Throws StateMemoryShort when the budget cannot
  // cover them; the scheduler reserves first, so it does not. A restore's
  // copies run through `run_copies` only when restores_beside_decode(); a
  // wait for disk writes that read the slot in place runs through it
  // whenever given, since it touches no stream, and calls the cancellation
  // check on the thread that runs it, not only on the caller's. That wait
  // skips `waited_checkpoint`, a write the caller already waited for as long
  // as it is worth; 0 skips none.
  [[nodiscard]] std::unique_ptr<Lease> Acquire(
      std::span<const ContinuationToken>, const std::function<bool()>&,
      std::shared_ptr<const TextPromptContext>, bool, std::size_t, bool,
      bool persist = true, std::size_t state_tokens = 0,
      mem::StateReservation* reservation = nullptr,
      const RestoreRunner& run_copies = {}, std::uint64_t waited_checkpoint = 0,
      std::shared_ptr<void>* pinned_slot = nullptr, bool capture = true,
      RequestLora lora = {});
  // Whether sessions share their demand-mapped state (#715).
  [[nodiscard]] bool shared_state() const noexcept;
  // Whether restores copy where decode work cannot hold them up, and so may
  // run beside decode (ComponentCacheResources::restore_beside_decode).
  [[nodiscard]] bool restores_beside_decode() const noexcept;
  // Bytes a session that holds nothing would charge for `tokens`; zero
  // without shared state.
  [[nodiscard]] std::size_t StateBytesFor(std::size_t tokens) const;
  // Reserves `bytes` for `prompt`, crediting and pinning the idle live
  // frontier `prompt` continues in the context's adapter selection when `reuse`
  // is set, and reclaiming other sessions' state when short. A read-only
  // request (`capture` false) keeps that frontier pinned while it first tries
  // to fit beside it, reclaiming only state no disk write reads, and is
  // credited with it otherwise.
  [[nodiscard]] std::optional<StateClaim> ReserveState(
      std::size_t bytes, std::span<const ContinuationToken> prompt,
      const TextPromptContext* context,
      std::chrono::milliseconds write_wait = {}, bool reuse = true,
      std::size_t stable = static_cast<std::size_t>(-1), bool capture = true);
  // Frees state pages of sessions until `bytes` can be charged to the
  // shared budget: first pages mapped past each session's need (no state
  // lost), then the live frontiers of idle sessions, the cheapest to lose
  // first, never the one `prompt` would continue. Unmapping waits for the
  // device: call it where no model work is in flight (the scheduler, between
  // work units). Returns whether `bytes` can be charged now.
  //
  // A frontier that a disk write still reads in place goes last, and stays
  // while the write is younger than `write_wait`: dropping it would fail
  // the write. Admission waits for such writes (kStateWriteWait); a running
  // request's decode does not wait. `lossless` skips such frontiers
  // whatever their age, so no write is waited for or dropped.
  [[nodiscard]] bool ReclaimState(
      std::size_t bytes, std::span<const ContinuationToken> prompt,
      const TextPromptContext* context,
      std::chrono::milliseconds write_wait = {}, bool reuse = true,
      std::size_t stable = static_cast<std::size_t>(-1), bool lossless = false);
  // How long admission keeps an idle frontier for a disk write that reads
  // it, from the write's capture. Writes queue one after another and share
  // the disk with restores: three queued 1.9 GB Flash-Next frontiers beside
  // five disk restores took 15 s. Losing one costs its whole prefill when
  // the conversation returns (40 s at 66K tokens).
  static constexpr std::chrono::milliseconds kStateWriteWait{30000};
  // Host memory pressure from other processes (#932). When `sample` leaves
  // MemAvailable short of the host reserve (ext::HostReserveShortfallBytes),
  // gives
  // RAM-cache memory back to the host until the shortfall plus
  // kHostPressureReliefBytes is covered, evicting the least valuable
  // checkpoints as needed (disk copies stay). Returns the bytes released.
  // Releasing device-mapped pages waits for the device: call it only while
  // no work runs (the idle scheduler).
  // `reserve` replaces the host reserve when given (a streamed model's
  // expert-cache floor, TextRunnerPool::Idle).
  // Also returns the pages idle sessions map past their live frontiers to
  // the session page pool when that is short and cannot refill (#2351);
  // those are not in the result.
  std::size_t RelieveHostPressure(
      const ext::HostMemorySample& sample,
      std::optional<std::uint64_t> reserve = std::nullopt);
  // --cache-disk-max-age: retire disk checkpoints whose last store or restore
  // is older than the limit. Call only while no work runs (the idle
  // scheduler); a no-op without the limit. Returns the number retired.
  std::size_t RetireAgedDisk();
  // Released beyond the shortfall, so that pressure hovering at the reserve
  // does not release a little on every idle tick.
  static constexpr std::size_t kHostPressureReliefBytes = std::size_t{2} << 30;
  // Charged bytes that ReclaimState could free: tails of all sessions and
  // idle sessions' frontiers.
  [[nodiscard]] std::size_t ReclaimableStateBytes() const;
  // A disk job is writing a prefix of the prompt much deeper than any
  // restorable boundary; admission may wait for it instead of prefilling.
  // A nonzero checkpoint ID follows that one job, even if another deeper job
  // is submitted later. Its current gain may shrink as usable cache improves.
  // Only jobs of the context's adapter selection (SelectionOf) count, also
  // once its tree is gone; their digests are compared before their inputs.
  [[nodiscard]] std::optional<TextPendingPublication> PendingPublication(
      std::span<const ContinuationToken> prompt,
      const TextPromptContext* context, std::uint64_t checkpoint_id = 0) const;
  // The disk writer's counters; none without a disk cache. `pending` counts
  // each queued or active write until its completion has run and its job,
  // with what it charged, is released.
  [[nodiscard]] std::optional<cache::PersistenceQueueStats> PersistenceStats()
      const;
  // When the checkpoint Acquire would select for `prompt` is only on disk,
  // starts reading its files into the page cache on a worker and returns a
  // flag set when that finishes. Null when there is nothing to read, when
  // the read would take free pages the host keeps (mem::HostFreeFloorBytes),
  // or when the restore would take `beside_after` or longer: the caller then
  // copies it beside running work (RestoreRunner), which reads it there.
  [[nodiscard]] std::shared_ptr<const std::atomic<bool>> WarmDisk(
      std::span<const ContinuationToken> prompt,
      const TextPromptContext* context, std::size_t stable,
      std::chrono::microseconds beside_after =
          std::chrono::microseconds::max());
  [[nodiscard]] std::size_t CachedPrefixTokens(
      std::span<const ContinuationToken>, const TextPromptContext*,
      bool common = false) const;
  // Re-tokenizing a conversation can split a previous answer differently from
  // the tokens the model sampled, and a recurrent frontier cannot rewind to
  // the first difference (#1154). When the prompt repeats the whole text of an
  // idle live frontier, replace that part with the frontier's own tokens.
  // With `trimmed` (a chat template rendered the prompt), whitespace it trimmed
  // from the edges of a reply stays as the model generated it; whitespace
  // missing anywhere else is an edit. A frontier ending inside a prompt token
  // continues with the rest of that token. `stable` follows the rewrite, and
  // the prompt stays below `max_tokens`. A `context` that is not
  // tokenization independent is replaced by its Realigned copy, and the
  // rewrite needs one whose inputs match the frontier's (#1539). Only
  // frontiers that ran `selection` (RequestLora::Selection, empty for stock)
  // qualify, and a non-empty one stands for an independent context's inputs.
  // Returns whether the prompt changed.
  bool AlignToLiveFrontier(std::vector<ContinuationToken>& prompt,
                           std::shared_ptr<const TextPromptContext>& context,
                           std::size_t& stable, std::size_t max_tokens,
                           bool trimmed,
                           const cache::Identity& selection = {}) const;
  [[nodiscard]] std::size_t capacity() const noexcept;
  // RAM the cache may retain after host limits; zero with the RAM cache off.
  [[nodiscard]] std::size_t ram_budget() const noexcept;

private:
  std::unique_ptr<Impl> impl_;
};

// The shared state budget cannot cover a request's tokens.
class StateMemoryShort final : public std::runtime_error {
public:
  StateMemoryShort() : std::runtime_error("shared session state exhausted") {}
};

}  // namespace gufo::server
#endif
