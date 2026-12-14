#ifndef GUFO_CACHE_TP_PEER_STORE_HPP_
#define GUFO_CACHE_TP_PEER_STORE_HPP_

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <stop_token>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "src/platform/os/mapped_file.hpp"
#include "src/runtime/cache/component_resources.hpp"
#include "src/runtime/cache/disk.hpp"

namespace gufo::cache {

/// Exclusive ownership of a peer store's disk directory, held while it lives.
/// Rank 1 takes it before it loads its model, so a restarted rank 1 waits for
/// a previous one still finishing its writes instead of loading beside it.
class TpPeerStoreLock final {
public:
  /// Locks the store directory under `disk_directory` (the disk cache root),
  /// waiting up to `wait` while another holder has it; zero tries once.
  /// `on_wait`, if set, runs once when it starts waiting. Throws
  /// std::runtime_error when it cannot: the wait ran out, or locking failed
  /// for another reason than a holder.
  [[nodiscard]] static std::shared_ptr<const TpPeerStoreLock> Acquire(
      const std::filesystem::path& disk_directory,
      std::chrono::milliseconds wait,
      const std::function<void()>& on_wait = {});
  ~TpPeerStoreLock();
  TpPeerStoreLock(const TpPeerStoreLock&) = delete;
  TpPeerStoreLock& operator=(const TpPeerStoreLock&) = delete;
  /// The store directory it locks.
  [[nodiscard]] const std::filesystem::path& directory() const noexcept {
    return directory_;
  }

private:
  TpPeerStoreLock(std::filesystem::path directory,
                  platform::PlatformFile file) noexcept
      : directory_(std::move(directory)), file_(file) {}
  std::filesystem::path directory_;
  platform::PlatformFile file_;
};

struct TpPeerStoreOptions {
  /// Rank 1's pinned backing for checkpoint halves rank 0's cache still holds.
  /// The store keeps its RAM copies within this many bytes; zero leaves the
  /// bound to the allocator alone. The runner that commits the backing sizes
  /// it, as rank 0's cache sizes its own RAM.
  std::size_t ram_bytes{0};
  /// Empty keeps no disk tier: halves live only while rank 0 holds them in
  /// RAM, and rank 0's disk entries cannot be restored on rank 1.
  std::filesystem::path disk_directory;
  /// Required with a disk tier: the store's files stay within this many
  /// bytes, as rank 0's disk tier does. A half that does not fit is not
  /// written, and a load of it misses. The file index is not charged: the
  /// writer compacts it to its live records once it passes twice their size
  /// (and 64 KiB), a few bytes per key against the half each key names.
  std::uint64_t disk_bytes{0};
  /// The disk directory's lock, already held (TpPeerStoreLock::Acquire on
  /// `disk_directory`). Without one the store takes it, waiting up to
  /// `lock_wait`; zero tries once. The store holds it for its lifetime.
  std::shared_ptr<const TpPeerStoreLock> lock;
  std::chrono::milliseconds lock_wait{0};
};

/// One of rank 0's disk-tier files: whether it is a private file, and its id.
using TpDiskFile = std::pair<bool, std::array<std::uint8_t, 16>>;

/// Rank 1's half of every checkpoint in a TP2 pair, under the keys rank 0's
/// cache retains instead of the bytes.
///
/// A stash copies the slot's rows or private state into pinned backing from
/// the model's own pool. Its RAM copy lives while rank 0's cache holds the key
/// in RAM: a release drops it.
///
/// The disk tier mirrors rank 0's. Rank 0 announces each of its disk files
/// that holds references (`Published`), with their keys, and each one it
/// unlinks (`Removed`). A key is written to disk once a published file refers
/// to it and deleted once none does; the file-to-key index persists, so the
/// tier survives a restart, and rank 0's startup list (`Live`) drops whatever
/// it no longer has. The tier therefore needs no eviction policy of its own
/// beyond the spill copies below, which share its bound and give way to a
/// half a published file refers to.
///
/// Notices travel apart from stashes, so one may arrive before its stash; it
/// applies once the stash does. A stash never waits for the disk: once
/// unwritten RAM copies pass half of `ram_bytes`, the writer copies the least
/// recently used ones to disk ahead of need, and when RAM is full the least
/// recently used written copy gives up its RAM, or, if none is written, the
/// least recently used entry is dropped. A load of a key the store no longer
/// has fails, and rank 0's cache then drops its own copy and computes the
/// state again, so a lost half costs time, never correctness.
///
/// Entry files are flushed and published whole. Notices apply in memory; the
/// writer appends their index records in batches, one flush per batch, and
/// cuts a batch that fails to write back, rewriting the index whole with the
/// next one, so a crash loses at most the records not yet flushed. Thread
/// safe. Every disk operation (writes, unlinks, the index) runs on one
/// background thread, never under the lock a stash takes; destruction
/// finishes the work already queued.
class TpPeerStore final {
public:
  using Allocate = std::function<cache::ComponentCaptureBuffer(
      const cache::PayloadRequest&)>;
  /// Fills a stash's bytes and waits until they are complete.
  using Fill = std::function<void(std::span<std::byte>)>;
  /// Hands a load its source bytes and waits until they are consumed.
  using Consume = std::function<void(std::span<const std::byte>)>;
  /// Host memory for a load read back from disk; valid until the next call.
  using Scratch = std::function<std::span<std::byte>(std::size_t)>;

  TpPeerStore(Allocate allocate, TpPeerStoreOptions options);
  /// Reads the header of every stored half under `disk_directory` (the
  /// directory TpPeerStoreOptions names) once and discards it, so that a store
  /// opened there later recovers from the page cache instead of one device
  /// read per file. Rank 1 runs it beside its model load. Returns the files
  /// read; stops early once `stop` is requested and never throws.
  static std::size_t WarmDisk(const std::filesystem::path& disk_directory,
                              std::stop_token stop, std::size_t threads = 8);
  ~TpPeerStore();
  TpPeerStore(const TpPeerStore&) = delete;
  TpPeerStore& operator=(const TpPeerStore&) = delete;

  /// Stores `bytes` for `key`: rows [0, rows) of `component`, or its private
  /// state. Throws when no backing can be found or `fill` throws, and
  /// std::logic_error, before taking any room, when the store already holds
  /// `key` in RAM. A key held only on disk (recovered, or released) is
  /// replaced: its disk copy goes and the files that refer to the key keep
  /// referring to it, now to these bytes. A key names one state, so rank 0
  /// never stashes other bytes under a key its disk files still name, also
  /// across its restarts; the store cannot tell them apart.
  void Stash(std::uint64_t key, const cache::PayloadRequest& request,
             std::size_t rows, const Fill& fill);
  /// Loads `key`'s rows [first, end) (whole for private state) through
  /// `consume`. Throws when the store no longer has the key, or it does not
  /// match the request.
  void Load(std::uint64_t key, cache::ComponentId component, bool is_private,
            std::size_t first, std::size_t end, const Scratch& scratch,
            const Consume& consume);
  /// Whether `key` has a RAM copy now (a load of it needs no disk read).
  [[nodiscard]] bool InRam(std::uint64_t key) const;
  /// Rank 0's cache dropped its RAM copy of `key`.
  void Release(std::uint64_t key) noexcept;
  /// Rank 0 published `file`, which refers to `keys`.
  void Published(const TpDiskFile& file, std::span<const std::uint64_t> keys);
  /// Rank 0 unlinked `file`.
  void Removed(const TpDiskFile& file);
  /// Rank 0's disk tier at its startup: every other file is gone.
  void Live(std::span<const TpDiskFile> files);
  /// Waits up to `timeout` for every queued disk write, unlink and index
  /// record; false if some are still pending. For a pair about to exit. An
  /// index cut back after a failed append is rewritten whole at the next
  /// notice or when the store closes, not by Flush.
  [[nodiscard]] bool Flush(std::chrono::milliseconds timeout);
  /// Drops the queued writes of copies no published file refers to, and
  /// writes no more of them: for a store about to stop, whose next startup
  /// (`Live`) would drop them anyway. Writes rank 0's files need, unlinks and
  /// index records stay queued. Returns the writes dropped.
  std::size_t DropSpillWrites();

  struct Stats {
    std::size_t ram_entries{0}, ram_bytes{0}, disk_entries{0}, disk_bytes{0};
    std::size_t files{0}, spilled{0}, dropped{0}, missed{0};
    /// Halves not written because the disk tier was full.
    std::size_t disk_full{0};
    /// Disk writes that failed. An entry whose write fails is not written
    /// again, and no copies are written ahead of RAM pressure for a while.
    std::size_t write_failed{0};
    /// Disk writes queued and not yet taken by the writer, and their bytes.
    std::size_t queued_writes{0}, queued_write_bytes{0};
  };
  [[nodiscard]] Stats Snapshot() const;

private:
  struct Ram {
    cache::Payload payload;
    std::span<std::byte> bytes;
  };
  struct Entry {
    std::uint32_t component{0};
    bool is_private{false};
    std::size_t rows{0};
    std::size_t bytes{0};
    /// Present while rank 0 holds the key in RAM, until the pool needs room.
    std::shared_ptr<Ram> ram;
    bool on_disk{false};
    bool writing{false};
    /// Written ahead of RAM pressure: the disk copy stands in for the RAM
    /// copy once that goes.
    bool spill{false};
    /// Rank 0 dropped its RAM copy.
    bool released{false};
    /// Its write failed: it keeps its RAM copy and is never queued again.
    bool failed{false};
    /// Rank 0's published files referring to the key.
    std::uint32_t files{0};
    std::uint64_t used{0};
  };
  /// A notice that came before its stash.
  struct Early {
    bool released{false};
    std::uint32_t files{0};
  };

  [[nodiscard]] std::filesystem::path PathOf(std::uint64_t key) const;
  /// Whether a stash of the entry's key would duplicate a RAM copy.
  [[nodiscard]] static bool HeldLocked(const Entry& entry) noexcept {
    return entry.ram != nullptr || entry.writing;
  }
  /// Frees the least recently used RAM copy without touching the disk;
  /// false when there is none.
  [[nodiscard]] bool MakeRoomLocked();
  /// Queues writes of the least recently used unwritten RAM copies once they
  /// pass half of the RAM bound, so MakeRoomLocked finds written ones.
  void QueueSpillsLocked();
  /// Queues `key`'s write if the disk tier has room for it. A write for a
  /// published file makes room by displacing spill-only disk copies: rank 0's
  /// disk tier, which the bound mirrors, comes before copies written ahead of
  /// RAM pressure.
  [[nodiscard]] bool QueueWriteLocked(std::uint64_t key, Entry& entry);
  /// Unlinks spill-only disk copies, least needed first, until `bytes` more
  /// fit; false, displacing none, when they cannot make the room.
  [[nodiscard]] bool DisplaceSpillsLocked(std::size_t bytes);
  /// Settles an entry after the writer's write of its `bytes`; true when
  /// the entry went meanwhile and the caller removes the written file.
  [[nodiscard]] bool FinishWriteLocked(std::uint64_t key, std::size_t bytes,
                                       bool written);
  [[nodiscard]] bool WriteFile(std::uint64_t key, const Entry& entry,
                               std::span<const std::byte> bytes,
                               std::string* error) const;
  /// Brings an entry in line with its references and RAM copy: queues the
  /// write it needs, deletes a disk copy nothing refers to, or erases it.
  /// An allocation failure leaves the entry unsettled, never half changed.
  void SettleLocked(std::uint64_t key) noexcept;
  /// Drops the entry's disk copy; the writer removes the file.
  void UnlinkLocked(std::uint64_t key, Entry& entry);
  void AddFileLocked(const TpDiskFile& file, std::vector<std::uint64_t> keys);
  void RemoveFileLocked(const TpDiskFile& file);
  /// Queues a notice's index record for the writer.
  void QueueIndexLocked(char op, const TpDiskFile& file,
                        std::span<const std::uint64_t> keys);
  /// One record per live file.
  [[nodiscard]] std::vector<std::byte> IndexSnapshotLocked() const;
  /// Appends and flushes records on the writer; cuts a failed append back.
  [[nodiscard]] bool AppendIndex(std::span<const std::byte> records);
  /// Replaces the index with `records` and reopens it, on the writer (or in
  /// Recover, before it starts).
  [[nodiscard]] bool RewriteIndex(std::span<const std::byte> records,
                                  std::string* error);
  [[nodiscard]] Early& EarlyLocked(std::uint64_t key);
  void Recover();
  void Writer();

  Allocate allocate_;
  TpPeerStoreOptions options_;
  mutable std::mutex mutex_;
  std::unordered_map<std::uint64_t, Entry> entries_;
  struct TpDiskFileHash {
    [[nodiscard]] std::size_t operator()(
        const TpDiskFile& file) const noexcept {
      const std::uint64_t hash = cache::DiskFileHash(file.second);
      return static_cast<std::size_t>(file.first ? hash ^ 0x9e3779b97f4a7c15ULL
                                                 : hash);
    }
  };
  /// Rank 0's published files that refer to keys, and those keys.
  std::unordered_map<TpDiskFile, std::vector<std::uint64_t>, TpDiskFileHash>
      files_;
  /// Appended file records; rewritten whole at startup, after Live and after
  /// a batch that failed to write. Only the writer (and Recover, before it)
  /// touches the file.
  platform::PlatformFile index_{platform::kInvalidFile};
  std::uint64_t index_size_{0};
  /// The size of a rewrite: one record per live file.
  std::uint64_t live_index_bytes_{0};
  /// Notices' records the writer has not taken yet.
  std::vector<std::byte> index_records_;
  /// Index work waits for the writer.
  bool index_pending_{false};
  /// Records are applied in memory but not written: the next batch rewrites
  /// the index whole instead of appending.
  bool index_rewrite_{false};
  /// Halves whose files the writer removes before its next write.
  std::vector<std::uint64_t> unlinks_;
  std::unordered_map<std::uint64_t, Early> early_;
  std::deque<std::uint64_t> early_order_;
  static constexpr std::size_t kEarly = 1U << 16;
  std::uint64_t tick_{0};
  std::size_t ram_bytes_{0};
  /// Bytes of stashes between their admission and their insertion.
  std::size_t reserved_bytes_{0};
  std::size_t disk_bytes_{0};
  /// Bytes of queued and running writes.
  std::size_t pending_disk_bytes_{0};
  Stats counters_;
  std::condition_variable wake_;
  std::condition_variable written_;
  /// Queued writes: key and bytes.
  std::deque<std::pair<std::uint64_t, std::size_t>> writes_;
  /// The writer is doing work it took from the queues.
  bool busy_{false};
  /// The last write failed: the next failure is not logged again.
  bool write_failing_{false};
  /// No spill writes are queued before this.
  std::chrono::steady_clock::time_point spill_backoff_until_{};
  /// DropSpillWrites ran: no spill writes are queued again.
  bool spills_stopped_{false};
  /// The disk directory's lock (`options_.lock`), held while the store lives.
  std::shared_ptr<const TpPeerStoreLock> lock_;
  bool stopping_{false};
  std::thread writer_;
};

}  // namespace gufo::cache

#endif  // GUFO_CACHE_TP_PEER_STORE_HPP_
