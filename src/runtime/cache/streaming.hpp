#ifndef GUFO_CACHE_STREAMING_HPP_
#define GUFO_CACHE_STREAMING_HPP_

#include <algorithm>
#include <chrono>
#include <functional>
#include <memory>
#include <span>
#include <stop_token>
#include <vector>

#include "src/runtime/cache/adapter.hpp"
#include "src/runtime/cache/disk.hpp"

namespace gufo::cache {
class BorrowedRows;
// Disk writes move two pieces at a time, reading one while writing the other.
// A restore reads and checks files into kDiskRestoreReaders pieces in parallel
// while it copies others out.
inline constexpr std::size_t kDiskStagingPieceBytes = 1ULL << 20;
inline constexpr std::size_t kDiskRestoreReaders = 8;
inline constexpr std::size_t kDefaultDiskStagingBytes =
    kDiskRestoreReaders * kDiskStagingPieceBytes;
// Files read from disk at once by a restore's read-ahead or a warm-up. One
// thread reads the encrypted NVMe of the reference host at 0.8 GB/s; whole
// 1 MiB files at 4 at a time 3.9 GB/s, 16 6.0 GB/s, 32 6.7 GB/s (measured).
inline constexpr std::size_t kDiskReadsInFlight = 16;
inline constexpr std::chrono::milliseconds kPersistenceYieldLimit{500};
// Restores and observed-row captures move whole rows per staging piece; a
// smaller staging budget can never restore a checkpoint of these components.
[[nodiscard]] inline std::size_t MinimumStagingBytes(
    std::span<const ComponentDescriptor> components) {
  std::size_t bytes = 1;
  for (const auto& d : components)
    if (HasRows(d.kind))
      bytes = std::max(bytes, d.row_bytes);
  return bytes;
}
struct StagingAllocation {
  std::shared_ptr<void> owner;
  std::span<std::uint8_t> bytes;
};
using StagingAllocator = std::function<StagingAllocation(std::size_t)>;
using StreamLease = std::function<std::unique_ptr<Stream>()>;

struct TransferTiming {
  std::uint64_t allocator_ns{}, stream_acquire_ns{}, stream_wait_ns{};
  std::uint64_t metadata_lock_ns{}, filesystem_ns{}, fsync_ns{}, checksum_ns{};
  std::uint64_t yield_ns{}, bytes{}, pieces{};
  std::uint64_t staging_wait_ns{}, io_lock_ns{};
};
// Sources retain immutable storage, assigned spill backing or discardable
// observations. Backed borrowers wait for preservation before disk work
// unless they read live pieces; live reads and observations pin one native
// piece until its leased transfer completes.
// Capture supplies private state/tails before submitting a job to the queue.
//
// A later job may reference a shared chunk file that an earlier queued job
// still has to write. The writer's source hands out a dependency on that file:
// pending until the queue publishes the writer, written after, and lost once
// the source is destroyed unwritten (a failed write, or a discarded,
// coalesced or displaced job that no queued job needs the file from). Such a
// job's source otherwise moves to the earliest remaining job that requires it.
class PersistenceDependency {
public:
  PersistenceDependency() = default;
  explicit operator bool() const noexcept { return bool(state_); }
  [[nodiscard]] DiskFileId File() const noexcept;
  // The checkpoint whose publication wrote the file; empty until written.
  [[nodiscard]] CheckpointId Writer() const noexcept;
  [[nodiscard]] bool Written() const noexcept;
  [[nodiscard]] bool Lost() const noexcept;

private:
  friend class PersistenceSource;
  friend class PersistenceJob;
  friend class PersistenceQueue;
  struct State;
  explicit PersistenceDependency(std::shared_ptr<State>);
  std::shared_ptr<State> state_;
};
class PersistenceSource {
public:
  using Copy =
      std::function<Completion(std::uint64_t, std::span<std::byte>, Stream&)>;
  PersistenceSource(bool private_file, DiskFileId, std::uint64_t bytes,
                    std::size_t alignment, ResourceCharge,
                    std::shared_ptr<const void> owner, Copy);
  using CopyRows = std::function<Completion(std::span<const std::byte>,
                                            std::span<std::byte>, Stream&)>;
  // Backed borrowed rows. Without read_live, the writer waits until slot
  // preservation has copied them to their backing. With it, a piece still in
  // the slot is read from there under a reader pin held through completion,
  // so a busy or reused slot cannot hold the job (and its pins) back.
  PersistenceSource(bool private_file, DiskFileId, std::uint64_t bytes,
                    std::size_t alignment, std::shared_ptr<BorrowedRows>,
                    CopyRows read_live = {});
  // Discardable live rows, for histories exceeding RAM. Reads pin exactly
  // one staging piece through completion; mutation retires unread sources.
  // Private state/tails remain immutable committed copies. No publication
  // completes with unread retired rows. No full-history backing is assigned.
  PersistenceSource(bool private_file, DiskFileId, std::uint64_t bytes,
                    std::size_t alignment, std::shared_ptr<BorrowedRows>,
                    std::size_t first_byte, CopyRows);
  PersistenceSource(PersistenceSource&&) noexcept = default;
  PersistenceSource& operator=(PersistenceSource&&) = delete;
  PersistenceSource(const PersistenceSource&) = delete;
  // Marks an unwritten dependency lost.
  ~PersistenceSource();
  // The dependency later jobs take on this source's shared file; empty for
  // private files. Call before submitting the job that owns the source.
  [[nodiscard]] PersistenceDependency Dependency();

private:
  friend class StreamedStore;
  friend class PersistenceJob;
  friend class PersistenceQueue;
  [[nodiscard]] PersistencePin Pin() const;
  [[nodiscard]] std::size_t Capacity() const;
  ResourceCharge charge_;
  PersistencePin pin_;
  std::shared_ptr<const void> owner_;
  std::shared_ptr<BorrowedRows> rows_;
  Copy copy_;
  bool live_reads_{};
  bool private_file_;
  DiskFileId file_;
  std::uint64_t bytes_;
  std::size_t alignment_;
  // Pinned bytes the owning job counted for this source (Capacity() then).
  std::size_t counted_{};
  std::shared_ptr<PersistenceDependency::State> dependency_;
};
// Runs a restore's copy phase: the file reads, checks and the adapter's
// CopyRowsIn/LoadPrivatePiece calls with their completions, no other adapter
// call. It may run `copies` on another thread and do other work meanwhile, but
// returns only once `copies` has, rethrowing what it threw.
using RestoreCopyRunner =
    std::function<void(const std::function<void()>& copies)>;
// Marks the calling thread, for its lifetime, as running a restore's copies
// beside decode. A runner that does so holds one around `copies`, so a
// provider can lease restore streams that never wait behind decode work there
// (ComponentCacheResources::restore_beside_decode) and its faster shared ones
// elsewhere.
class BesideDecodeScope {
public:
  BesideDecodeScope() noexcept;
  ~BesideDecodeScope();
  BesideDecodeScope(const BesideDecodeScope&) = delete;
  BesideDecodeScope& operator=(const BesideDecodeScope&) = delete;

private:
  bool previous_;
};
// Whether the calling thread is inside a BesideDecodeScope.
[[nodiscard]] bool CopyingBesideDecode() noexcept;
// One initialization-time allocation, leased by piece to writers and held by
// foreground restores. Optional yielding never holds staging or a stream. A HIP
// allocator supplies committed pinned storage outside this CPU-only package.
// The disk store, ledger and stream provider must outlive this object.
class StreamedStore {
public:
  // Restores divide staging into pieces of `piece_bytes` (see
  // kDiskRestoreReaders); writes use one.
  StreamedStore(ResourceLedger&, DiskStore&, std::size_t staging_bytes,
                StagingAllocator, StreamLease,
                std::size_t piece_bytes = kDiskStagingPieceBytes);
  StreamedStore(ResourceLedger&, DiskStore&, StagingAllocator, StreamLease);
  ~StreamedStore();
  StreamedStore(const StreamedStore&) = delete;
  StreamedStore& operator=(const StreamedStore&) = delete;
  // Optional stream classes for disk writes and restores; empty leases keep
  // the constructor's. Call before the first Write or Restore.
  void SetStreamClasses(StreamLease write, StreamLease restore);
  void Write(DiskFileId, const DiskManifest&, std::span<PersistenceSource>,
             TransferTiming&, std::stop_token = {},
             const std::function<bool()>& model_idle = {});
  // Invalidation happens before fallback. Cancellation also invalidates, but
  // does not run fallback. All loads and disk pins settle before either path.
  // dependency_failed runs after invalidation and before fallback, only for
  // filesystem/checksum failures; it can quarantine reverse dependencies.
  // BeginRestore, Validate and Invalidate run on the calling thread; an empty
  // run_copies runs the copy phase there too.
  [[nodiscard]] bool Restore(
      CheckpointId, CompatibilityDigest expected_compatibility, Adapter&, Slot&,
      TransferTiming&, std::stop_token = {},
      const std::function<void()>& fallback = {},
      const std::function<void(bool, DiskFileId)>& dependency_failed = {},
      const RestoreCopyRunner& run_copies = {});
  [[nodiscard]] std::size_t StagingBytes() const;
  [[nodiscard]] std::uint64_t StartupAllocatorNanoseconds() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
class PersistenceJob {
public:
  // `dependencies` names shared files the manifest inherits from jobs that may
  // still be queued; the queue writes this job only after each is written,
  // and drops it once one is lost. TrySubmit refuses a dependency that is
  // lost, or pending without a queued job holding it.
  // `demoted` marks a RAM eviction, which skipped the disk spacing check.
  PersistenceJob(ResourceLedger&, DiskFileId, const DiskManifest&,
                 std::vector<PersistenceSource>,
                 std::vector<PersistenceDependency> dependencies = {},
                 bool demoted = false);
  PersistenceJob(PersistenceJob&&) noexcept = default;
  PersistenceJob& operator=(PersistenceJob&&) = delete;
  PersistenceJob(const PersistenceJob&) = delete;

private:
  friend class PersistenceQueue;
  ResourceCharge metadata_;
  DiskFileId file_;
  DiskManifest manifest_;
  std::vector<PersistenceSource> sources_;
  std::vector<PersistenceDependency> requires_;
  // Metadata for sources moved in from coalesced or displaced jobs.
  ResourceCharge transferred_metadata_;
  std::size_t transferred_sources_{};
  std::size_t pinned_bytes_{};
  std::uint64_t submitted_{};
  bool demoted_{};
};
struct PersistenceQueueStats {
  std::uint64_t accepted{}, skipped{}, coalesced{}, superseded{}, completed{},
      failed{};
  std::size_t pending{}, pinned_bytes{}, peak_pending{}, peak_pinned_bytes{};
  TransferTiming timing;
};
// One optional worker. Capacity counts the active job as well as pending jobs;
// TrySubmit never waits for capacity. Stop cancels active/pending work and
// joins. Callbacks must be thread-safe, nonblocking and outlive the queue.
// Model idle is checked between pieces, without holding metadata or
// device-source locks. A job yields for at most yield_limit after its write
// starts, so continuous load cannot hold its pins indefinitely.
// Keep the first pending boundary and coalesce later pending ancestors into
// their newest descendant. A demoted or learned job skipped the disk spacing
// check, so the next turn may not extend it (a prompt's end can render
// differently as history): a prompt checkpoint never coalesces into it. With no
// room, a demoted job that extends a queued prompt checkpoint is refused.
// Generated frontiers coalesce only when the queue has
// no room, keeping two newer ones. Under pressure, recent jobs
// may replace the oldest pending non-learned job; active writes are untouched.
// Completion reports false for superseded work, outside the queue lock.
// Jobs run oldest first among those ready: preserved sources and written
// dependencies. A job whose dependency is lost fails without a write.
class PersistenceQueue {
public:
  PersistenceQueue(
      ResourceLedger&, StreamedStore&, std::size_t max_depth,
      std::size_t max_pinned_bytes, std::function<bool()> model_idle,
      std::function<void(CheckpointId, bool)> completed = {},
      std::function<bool(const DiskManifest&)> reclaim = {},
      std::chrono::milliseconds yield_limit = kPersistenceYieldLimit);
  ~PersistenceQueue();
  PersistenceQueue(const PersistenceQueue&) = delete;
  PersistenceQueue& operator=(const PersistenceQueue&) = delete;
  bool TrySubmit(PersistenceJob);
  // Discard one queued (never active) write and release its source pins.
  // Queued jobs that inherited its shared files take over those sources.
  // Reports false completion outside the queue lock before returning; counted
  // as superseded work. Drain also waits for this completion callback.
  // With `keep_heirs`, a job holding sources moved in from another job is
  // kept: a capture not yet submitted may inherit them.
  bool DiscardPending(CheckpointId, bool keep_heirs = false);
  // Writes the worker runs before `id`'s: 0 while active. SIZE_MAX when `id`
  // is not queued, or waits on slot preservation (directly or through an
  // earlier job's dependency), which completes outside the queue.
  [[nodiscard]] std::size_t WritesAhead(CheckpointId) const;
  void Drain();
  void Stop();
  [[nodiscard]] PersistenceQueueStats Stats() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace gufo::cache
#endif
