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
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "src/platform/os/mapped_file.hpp"
#include "src/runtime/cache/component_resources.hpp"
#include "src/runtime/cache/disk.hpp"

namespace gufo::cache {

struct TpPeerStoreOptions {
  /// Rank 1's pinned backing for checkpoint halves rank 0's cache still holds.
  /// The store keeps its RAM copies within this many bytes; zero leaves the
  /// bound to the allocator alone. The runner that commits the backing sizes
  /// it: with `automatic_ram`, no more than its measured snapshot capacity,
  /// as rank 0's cache sizes its own RAM.
  std::size_t ram_bytes{0};
  bool automatic_ram{false};
  /// Empty keeps no disk tier: halves live only while rank 0 holds them in
  /// RAM, and rank 0's disk entries cannot be restored on rank 1.
  std::filesystem::path disk_directory;
  /// Required with a disk tier: the store's files stay within this many
  /// bytes, as rank 0's disk tier does. A half that does not fit is not
  /// written, and a load of it misses.
  std::uint64_t disk_bytes{0};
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
/// it no longer has. The tier therefore needs no eviction policy of its own.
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
/// Entry files are flushed and published whole; each index record is
/// flushed, and one that fails to write is cut back, so a crash loses at most
/// the last record. Thread safe. Disk writes run on one background thread;
/// destruction finishes the writes already queued.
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
  /// Waits up to `timeout` for every queued disk write; false if some are
  /// still pending. For a pair about to exit.
  [[nodiscard]] bool Flush(std::chrono::milliseconds timeout);

  struct Stats {
    std::size_t ram_entries{0}, ram_bytes{0}, disk_entries{0}, disk_bytes{0};
    std::size_t files{0}, spilled{0}, dropped{0}, missed{0};
    /// Halves not written because the disk tier was full.
    std::size_t disk_full{0};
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
  /// Queues `key`'s write if the disk tier has room for it.
  [[nodiscard]] bool QueueWriteLocked(std::uint64_t key, Entry& entry);
  /// Writes an entry to disk on the writer thread, which counted itself in
  /// `active_`, then settles what the entry still needs.
  void Write(std::uint64_t key, std::shared_ptr<Ram> ram, Entry header);
  [[nodiscard]] bool WriteFile(std::uint64_t key, const Entry& entry,
                               std::span<const std::byte> bytes) const;
  /// Brings an entry in line with its references and RAM copy: queues the
  /// write it needs, deletes a disk copy nothing refers to, or erases it.
  void SettleLocked(std::uint64_t key) noexcept;
  void UnlinkLocked(std::uint64_t key, Entry& entry) noexcept;
  void AddFileLocked(const TpDiskFile& file, std::vector<std::uint64_t> keys);
  void RemoveFileLocked(const TpDiskFile& file);
  void AppendIndexLocked(char op, const TpDiskFile& file,
                         std::span<const std::uint64_t> keys);
  /// Replaces the index with one record per live file and reopens it.
  [[nodiscard]] bool RewriteIndexLocked(std::string* error);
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
  /// Appended file records; rewritten whole at startup and after a record
  /// that failed to write.
  platform::PlatformFile index_{platform::kInvalidFile};
  std::uint64_t index_size_{0};
  /// A record was applied in memory but not written: the next one rewrites
  /// the index whole instead of appending.
  bool index_rewrite_{false};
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
  /// Writes in progress, on the writer or a stash's thread.
  std::size_t active_{0};
  bool stopping_{false};
  std::thread writer_;
};

}  // namespace gufo::cache

#endif  // GUFO_CACHE_TP_PEER_STORE_HPP_
