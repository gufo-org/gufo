// Rank 1's store of its half of rank 0's checkpoints (TpPeerStore): stash and
// load, the disk tier mirroring rank 0's published and removed files across a
// restart, notices before their stash, corrupt entries, and pool pressure.

#include "src/runtime/cache/tp_peer_store.hpp"

#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include "src/runtime/cache/ledger.hpp"

namespace {

using gufo::cache::ComponentId;
using gufo::cache::PayloadRequest;
using gufo::cache::ResourceCategory;
using gufo::cache::TpPeerStore;
using gufo::cache::TpPeerStoreOptions;

void Require(bool condition, const std::string& what) {
  if (!condition) {
    std::cerr << "FAIL: " << what << '\n';
    std::exit(1);
  }
}

/// A pool of `blocks` blocks of `block_bytes`, committed up front like the
/// model providers' pinned backing.
class Pool {
public:
  Pool(std::size_t blocks, std::size_t block_bytes)
      : ledger_({1U << 30, 1U << 30, 1U << 20, 1U << 30}),
        data_(std::make_shared<std::vector<std::byte>>(blocks * block_bytes)) {
    for (std::size_t i = 0; i < blocks; ++i) {
      auto reservation =
          ledger_.Reserve(ResourceCategory::kBackingFree, block_bytes);
      const auto bytes =
          std::span(*data_).subspan(i * block_bytes, block_bytes);
      blocks_.push_back({reservation.Convert(), bytes,
                         std::shared_ptr<const void>(data_, bytes.data())});
    }
  }
  [[nodiscard]] TpPeerStore::Allocate Allocator() {
    return [this](const PayloadRequest& request) {
      for (auto& block : blocks_) {
        if (request.bytes > block.bytes.size() ||
            block.pool.Info().category != ResourceCategory::kBackingFree) {
          continue;
        }
        try {
          auto reservation = std::make_shared<gufo::cache::ResourceReservation>(
              block.pool.ReserveBacking(request.category));
          return gufo::cache::ComponentCaptureBuffer{
              block.bytes,
              [reservation, owner = block.owner] {
                return gufo::cache::Payload::Committed(reservation->Convert(),
                                                       owner);
              },
              data_.get(),
              {}};
        } catch (const std::bad_alloc&) {
        }
      }
      throw gufo::cache::ResourceExhausted();
    };
  }
  [[nodiscard]] std::size_t Free() const {
    return static_cast<std::size_t>(
        std::ranges::count_if(blocks_, [](const auto& block) {
          return block.pool.Info().category == ResourceCategory::kBackingFree;
        }));
  }

private:
  struct Block {
    gufo::cache::ResourceCharge pool;
    std::span<std::byte> bytes;
    std::shared_ptr<const void> owner;
  };
  gufo::cache::ResourceLedger ledger_;
  std::shared_ptr<std::vector<std::byte>> data_;
  std::vector<Block> blocks_;
};

constexpr std::size_t kRowBytes = 8;
constexpr std::uint64_t kDisk = std::uint64_t{1} << 30;

[[nodiscard]] PayloadRequest Rows(std::size_t rows) {
  return {ComponentId{3}, ResourceCategory::kBackingAssigned, 0, rows,
          rows * kRowBytes};
}

/// Rows whose bytes encode the key and the row, so a load proves its source.
void Stash(TpPeerStore& store, std::uint64_t key, std::size_t rows) {
  store.Stash(key, Rows(rows), rows, [&](std::span<std::byte> bytes) {
    for (std::size_t i = 0; i < bytes.size(); ++i) {
      bytes[i] = static_cast<std::byte>((key * 31 + i) & 0xff);
    }
  });
}

/// Loads rows [first, end) of `key` and checks them; false when it fails.
[[nodiscard]] bool Loads(TpPeerStore& store, std::uint64_t key,
                         std::size_t first, std::size_t end) {
  std::vector<std::byte> scratch;
  bool exact = false;
  try {
    store.Load(
        key, ComponentId{3}, false, first, end,
        [&](std::size_t bytes) {
          scratch.resize(bytes);
          return std::span(scratch);
        },
        [&](std::span<const std::byte> bytes) {
          exact = bytes.size() == (end - first) * kRowBytes;
          for (std::size_t i = 0; exact && i < bytes.size(); ++i) {
            exact = bytes[i] == static_cast<std::byte>(
                                    (key * 31 + first * kRowBytes + i) & 0xff);
          }
        });
  } catch (const std::runtime_error&) {
    return false;
  }
  return exact;
}

/// Where the stores' directories go: a RAM file system when the host has one.
/// The store flushes every half it writes, and its directory after it, and
/// the restart cases write 1800 halves. On a disk those flushes run one after
/// another on the writer and took 2-10 s, longer under parallel I/O, which
/// outran Settle's deadline; no case here tests what a flush keeps across a
/// crash.
[[nodiscard]] std::filesystem::path TemporaryBase() {
  const std::filesystem::path shm = "/dev/shm";
  std::error_code error;
  if (std::filesystem::is_directory(shm, error) &&
      ::access(shm.c_str(), W_OK | X_OK) == 0) {
    return shm;
  }
  return std::filesystem::temp_directory_path();
}

[[nodiscard]] std::filesystem::path TemporaryRoot(const std::string& name) {
  auto root = TemporaryBase() /
              ("tp-peer-store-" + name + "-" + std::to_string(::getpid()));
  std::filesystem::remove_all(root);
  return root;
}

/// One of rank 0's disk files.
[[nodiscard]] gufo::cache::TpDiskFile File(std::uint8_t id,
                                           bool is_private = false) {
  gufo::cache::TpDiskFile file{is_private, {}};
  file.second[0] = id;
  return file;
}

void Publish(TpPeerStore& store, std::uint8_t file,
             std::vector<std::uint64_t> keys) {
  store.Published(File(file), keys);
}

void Settle(TpPeerStore& store) {
  Require(store.Flush(std::chrono::seconds(10)), "disk writes finish");
}

[[nodiscard]] std::size_t Halves(const std::filesystem::path& root) {
  std::size_t count = 0;
  for (const auto& item :
       std::filesystem::directory_iterator(root / "tp2-peer")) {
    count += item.path().extension() == ".tps";
  }
  return count;
}

/// Gives key's half on disk a write time `order` seconds after a fixed past
/// time. A restart orders halves by write time, and halves written within one
/// file system clock tick tie, so tests that depend on that order set it.
void SetWriteOrder(const std::filesystem::path& root, std::uint64_t key,
                   int order) {
  std::array<char, 17> name{};
  std::snprintf(name.data(), name.size(), "%016llx",
                static_cast<unsigned long long>(key));
  const auto path = root / "tp2-peer" / (std::string(name.data()) + ".tps");
  if (std::filesystem::exists(path)) {
    std::filesystem::last_write_time(
        path, std::filesystem::file_time_type::clock::now() -
                  std::chrono::hours(1) + std::chrono::seconds(order));
  }
}

void TestRamOnly() {
  Pool pool(4, 256);
  TpPeerStore store(pool.Allocator(), {});
  Stash(store, 11, 8);
  Require(Loads(store, 11, 0, 8) && Loads(store, 11, 2, 5),
          "a stash loads whole and in part");
  Require(pool.Free() == 3, "a stash holds one block");
  Publish(store, 1, {11});
  store.Release(11);
  Require(pool.Free() == 4 && !Loads(store, 11, 0, 8),
          "without a disk tier a release frees the entry");
  bool rejected = false;
  try {
    Stash(store, 12, 4);
    Stash(store, 12, 4);
  } catch (const std::logic_error&) {
    rejected = true;
  }
  Require(rejected, "a key is stored once");
}

void TestDuplicateKey() {
  {
    // A duplicate is refused before it makes room: the held copy stays.
    Pool pool(1, 256);
    TpPeerStore store(pool.Allocator(), {});
    Stash(store, 13, 4);
    bool rejected = false;
    try {
      Stash(store, 13, 4);
    } catch (const std::logic_error&) {
      rejected = true;
    }
    Require(rejected && store.Snapshot().dropped == 0 && Loads(store, 13, 0, 4),
            "a duplicate stash evicts nothing");
  }
  // A stash of a key held only on disk replaces that copy and keeps the
  // files that refer to it.
  const auto root = TemporaryRoot("duplicate");
  const TpPeerStoreOptions options{.disk_directory = root, .disk_bytes = kDisk};
  {
    Pool pool(4, 256);
    TpPeerStore store(pool.Allocator(), options);
    Stash(store, 14, 4);
    Publish(store, 1, {14});
    store.Release(14);
    Settle(store);
  }
  {
    Pool pool(4, 256);
    TpPeerStore store(pool.Allocator(), options);
    Require(!store.InRam(14) && store.Snapshot().disk_entries == 1,
            "the restart recovers the half on disk only");
    Stash(store, 14, 4);
    Require(store.InRam(14), "a stash replaces a disk-only copy");
    store.Release(14);
    Settle(store);
    const auto stats = store.Snapshot();
    Require(Loads(store, 14, 0, 4) && stats.disk_entries == 1 &&
                stats.disk_bytes == 32 && Halves(root) == 1,
            "the replacement is written for the file that names it");
    store.Removed(File(1));
    Settle(store);
    Require(!Loads(store, 14, 0, 4) && Halves(root) == 0,
            "the replacement goes with the file");
  }
  std::filesystem::remove_all(root);
}

void TestMirror() {
  const auto root = TemporaryRoot("mirror");
  const TpPeerStoreOptions options{.disk_directory = root, .disk_bytes = kDisk};
  {
    Pool pool(4, 256);
    TpPeerStore store(pool.Allocator(), options);
    Stash(store, 21, 8);
    Stash(store, 22, 4);
    Settle(store);
    Require(store.Snapshot().disk_entries == 0 && Halves(root) == 0,
            "a half no published file names stays in RAM only");
    Publish(store, 1, {21});
    Settle(store);
    Require(store.Snapshot().disk_entries == 1 && pool.Free() == 2,
            "a published half is written and keeps its RAM copy while held");
    Require(store.InRam(21), "a held half has a RAM copy");
    store.Release(21);
    Require(pool.Free() == 3 && !store.InRam(21) && Loads(store, 21, 1, 7),
            "a release frees the RAM copy; the half loads from disk");
    store.Release(22);
    Require(pool.Free() == 4 && !Loads(store, 22, 0, 4),
            "a released half no file names is gone");
  }
  {
    Pool pool(4, 256);
    TpPeerStore store(pool.Allocator(), options);
    Require(Loads(store, 21, 0, 8) && store.Snapshot().files == 1,
            "a restart recovers the index and its halves");
    store.Removed(File(1));
    Settle(store);
    Require(!Loads(store, 21, 0, 8) && Halves(root) == 0,
            "a half goes with the last file that names it");
  }
  std::filesystem::remove_all(root);
}

void TestSharedAndLive() {
  const auto root = TemporaryRoot("live");
  const TpPeerStoreOptions options{.disk_directory = root, .disk_bytes = kDisk};
  {
    Pool pool(4, 256);
    TpPeerStore store(pool.Allocator(), options);
    Stash(store, 31, 4);
    Stash(store, 32, 4);
    Stash(store, 33, 4);
    Publish(store, 3, {31, 33});
    Publish(store, 4, {32, 33});
    for (const auto key : {31, 32, 33}) {
      store.Release(key);
    }
    Settle(store);
    store.Removed(File(3));
    Require(!Loads(store, 31, 0, 4) && Loads(store, 33, 0, 4),
            "a half two files name outlives one of them");
  }
  // The index tolerates a torn tail.
  {
    std::ofstream index(root / "tp2-peer" / "files.idx",
                        std::ios::binary | std::ios::app);
    index << "P\x01torn";
  }
  {
    Pool pool(4, 256);
    TpPeerStore store(pool.Allocator(), options);
    Require(Loads(store, 32, 0, 4) && Loads(store, 33, 0, 4),
            "a torn index tail keeps the records before it");
    const std::array live{File(9)};
    store.Live(live);
    Settle(store);
    Require(!Loads(store, 32, 0, 4) && !Loads(store, 33, 0, 4) &&
                Halves(root) == 0 && store.Snapshot().files == 0,
            "rank 0's startup list drops every file it no longer has");
  }
  std::filesystem::remove_all(root);
}

void TestLiveRewrite() {
  // Rank 0's startup list rewrites the index once from the live files
  // instead of appending a record per gone file.
  const auto root = TemporaryRoot("live-rewrite");
  Pool pool(4, 256);
  TpPeerStore store(pool.Allocator(),
                    {.disk_directory = root, .disk_bytes = kDisk});
  for (std::uint8_t file = 1; file <= 3; ++file) {
    Publish(store, file, {std::uint64_t{90} + file});
  }
  const std::array live{File(2)};
  store.Live(live);
  Settle(store);
  // One record: op, private flag, file id, key count, one key, checksum.
  Require(std::filesystem::file_size(root / "tp2-peer" / "files.idx") ==
              1 + 1 + 16 + 4 + 8 + 8,
          "the startup list leaves one record per live file");
  std::filesystem::remove_all(root);
}

void TestIndexCompaction() {
  // Published and removed files leave records behind; the writer rewrites
  // the index from the live files before it grows without bound.
  const auto root = TemporaryRoot("compaction");
  const TpPeerStoreOptions options{.disk_directory = root, .disk_bytes = kDisk};
  {
    Pool pool(4, 256);
    TpPeerStore store(pool.Allocator(), options);
    Stash(store, 95, 4);
    Publish(store, 1, {95});
    store.Release(95);
    // 3000 publications and removals: about 200 KiB of records.
    for (int i = 0; i < 3000; ++i) {
      store.Published(File(2, i % 2 == 0), std::array{std::uint64_t{96}});
      store.Removed(File(2, i % 2 == 0));
    }
    Settle(store);
    Require(std::filesystem::file_size(root / "tp2-peer" / "files.idx") <
                (std::uint64_t{128} << 10),
            "the index is compacted to its live records");
  }
  Pool pool(4, 256);
  TpPeerStore store(pool.Allocator(), options);
  Require(store.Snapshot().files == 1 && Loads(store, 95, 0, 4),
          "a compacted index keeps the live file");
  std::filesystem::remove_all(root);
}

/// Loads `key` and returns false only when it loads wrong bytes.
[[nodiscard]] bool LoadsRightOrMisses(TpPeerStore& store, std::uint64_t key) {
  std::vector<std::byte> scratch;
  bool exact = true;
  try {
    store.Load(
        key, ComponentId{3}, false, 0, 4,
        [&](std::size_t bytes) {
          scratch.resize(bytes);
          return std::span(scratch);
        },
        [&](std::span<const std::byte> bytes) {
          for (std::size_t i = 0; exact && i < bytes.size(); ++i) {
            exact = bytes[i] == static_cast<std::byte>((key * 31 + i) & 0xff);
          }
        });
  } catch (const std::runtime_error&) {
  }
  return exact;
}

void TestConcurrent() {
  // Stashes, notices and loads from several threads while the writer spills,
  // writes, unlinks and appends the index: every load is right or misses,
  // and the store settles to the files that are left.
  const auto root = TemporaryRoot("concurrent");
  constexpr std::uint64_t kPerThread = 200;
  constexpr std::uint64_t kThreads = 3;
  Pool pool(64, 64);
  TpPeerStore store(
      pool.Allocator(),
      {.ram_bytes = 16 * 32, .disk_directory = root, .disk_bytes = 40 * 32});
  std::atomic<std::uint64_t> newest{0};
  std::atomic<bool> wrong{false};
  {
    std::vector<std::jthread> threads;
    for (std::uint64_t t = 0; t < kThreads; ++t) {
      threads.emplace_back([&, t] {
        for (std::uint64_t i = 1; i <= kPerThread; ++i) {
          const std::uint64_t key = t * 1000 + i;
          try {
            Stash(store, key, 4);
          } catch (const std::exception&) {
            continue;  // no room: the pool is shared
          }
          newest = key;
          const auto file = static_cast<std::uint8_t>(key % 251);
          if (i % 3 == 0) {
            store.Removed(File(file));
            Publish(store, file, {key, key - 1});
          }
          if (i % 2 == 0) {
            store.Release(key - 1);
          }
        }
      });
    }
    threads.emplace_back([&] {
      for (int i = 0; i < 2000; ++i) {
        const auto key = newest.load();
        if (key != 0 && !LoadsRightOrMisses(store, key)) {
          wrong = true;
        }
        (void)store.InRam(key);
      }
    });
  }
  Settle(store);
  Require(!wrong, "a concurrent load is right or misses");
  const auto stats = store.Snapshot();
  Require(stats.disk_bytes <= 40 * 32 && stats.ram_bytes <= 16 * 32 &&
              Halves(root) == stats.disk_entries,
          "concurrent work keeps the bounds and the files in step");
  std::filesystem::remove_all(root);
}

void TestEarlyNotices() {
  {
    // Notices travel apart from stashes and may arrive first.
    Pool pool(4, 256);
    TpPeerStore store(pool.Allocator(), {});
    store.Release(71);
    Stash(store, 71, 4);
    Require(pool.Free() == 4 && !Loads(store, 71, 0, 4),
            "a release that came first frees its stash");
  }
  {
    const auto root = TemporaryRoot("early");
    Pool pool(4, 256);
    TpPeerStore store(pool.Allocator(),
                      {.disk_directory = root, .disk_bytes = kDisk});
    Publish(store, 7, {72});
    store.Release(72);
    Stash(store, 72, 4);
    Settle(store);
    Require(pool.Free() == 4 && Loads(store, 72, 0, 4),
            "a publication and a release that came first keep it on disk");
    std::filesystem::remove_all(root);
  }
}

void TestCorruptEntry() {
  const auto root = TemporaryRoot("corrupt");
  Pool pool(4, 256);
  TpPeerStore store(pool.Allocator(),
                    {.disk_directory = root, .disk_bytes = kDisk});
  Stash(store, 61, 8);
  Publish(store, 6, {61});
  store.Release(61);
  Settle(store);
  for (const auto& item :
       std::filesystem::directory_iterator(root / "tp2-peer")) {
    if (item.path().extension() != ".tps") {
      continue;
    }
    std::fstream file(item.path(),
                      std::ios::binary | std::ios::in | std::ios::out);
    file.seekp(64 + 3);
    file.put('\x5a');
  }
  Require(!Loads(store, 61, 0, 8), "a corrupt disk entry is refused");
  Settle(store);
  Require(store.Snapshot().disk_entries == 0 && Halves(root) == 0,
          "a corrupt disk entry is removed");
  std::filesystem::remove_all(root);
}

void TestSmallScratch() {
  // A disk read never writes past the scratch it was given; the half stays.
  const auto root = TemporaryRoot("scratch");
  Pool pool(4, 256);
  TpPeerStore store(pool.Allocator(),
                    {.disk_directory = root, .disk_bytes = kDisk});
  Stash(store, 62, 8);
  Publish(store, 6, {62});
  store.Release(62);
  Settle(store);
  std::vector<std::byte> buffer(256, std::byte{0x7e});
  bool refused = false;
  try {
    store.Load(
        62, ComponentId{3}, false, 0, 8,
        [&](std::size_t) { return std::span(buffer).first(16); },
        [](std::span<const std::byte>) {});
  } catch (const std::runtime_error&) {
    refused = true;
  }
  Require(refused && std::ranges::all_of(buffer,
                                         [](std::byte value) {
                                           return value == std::byte{0x7e};
                                         }),
          "a load refuses scratch smaller than the half");
  Require(Loads(store, 62, 0, 8), "a refused load keeps the half");
  std::filesystem::remove_all(root);
}

void TestPressure() {
  {
    // Without a disk tier the least recently used entry is dropped.
    Pool pool(2, 256);
    TpPeerStore store(pool.Allocator(), {});
    Stash(store, 41, 4);
    Stash(store, 42, 4);
    Require(Loads(store, 41, 0, 4), "touch the older entry");
    Stash(store, 43, 4);
    Require(Loads(store, 41, 0, 4) && !Loads(store, 42, 0, 4) &&
                Loads(store, 43, 0, 4),
            "pressure drops the least recently used entry");
    Require(store.Snapshot().dropped == 1, "the drop is counted");
  }
  {
    // With one, unwritten RAM copies past half the RAM bound are written
    // ahead of need; under pressure the written one gives up its RAM, still
    // loads from disk, and goes on release.
    const auto root = TemporaryRoot("pressure");
    Pool pool(2, 256);
    TpPeerStore store(
        pool.Allocator(),
        {.ram_bytes = 2 * 32, .disk_directory = root, .disk_bytes = kDisk});
    Stash(store, 51, 4);
    Stash(store, 52, 4);
    Settle(store);
    Require(Halves(root) == 1, "the older half is written ahead of pressure");
    Stash(store, 53, 4);
    Require(Loads(store, 51, 0, 4) && Loads(store, 52, 0, 4) &&
                Loads(store, 53, 0, 4) && store.Snapshot().spilled == 1 &&
                store.Snapshot().dropped == 0,
            "pressure takes a written half's RAM, and it still loads");
    Settle(store);
    store.Release(51);
    Settle(store);
    Require(Halves(root) == 1 && !Loads(store, 51, 0, 4),
            "a spilled half no file names goes on release");
    std::filesystem::remove_all(root);
  }
  {
    // A stash never writes to disk itself: with nothing written to give up
    // its RAM, the least recently used entry is dropped instead.
    const auto root = TemporaryRoot("no-sync-write");
    Pool pool(2, 256);
    TpPeerStore store(pool.Allocator(),
                      {.disk_directory = root, .disk_bytes = kDisk});
    Stash(store, 54, 4);
    Stash(store, 55, 4);
    Stash(store, 56, 4);
    Settle(store);
    Require(!Loads(store, 54, 0, 4) && Loads(store, 56, 0, 4) &&
                store.Snapshot().dropped == 1 && Halves(root) == 0,
            "pressure without a written half drops instead of writing");
    std::filesystem::remove_all(root);
  }
  {
    // The RAM bound holds even when the pool has room.
    Pool pool(4, 256);
    TpPeerStore store(pool.Allocator(), {.ram_bytes = 2 * 32});
    Stash(store, 57, 4);
    Stash(store, 58, 4);
    Stash(store, 59, 4);
    Require(pool.Free() == 2 && store.Snapshot().ram_bytes == 64 &&
                !Loads(store, 57, 0, 4) && Loads(store, 59, 0, 4),
            "the store keeps its RAM copies within ram_bytes");
  }
}

void TestSpillDisplaced() {
  // Copies written ahead of RAM pressure fill the disk tier; a half a
  // published file refers to still finds room, taking a spill copy's place.
  const auto root = TemporaryRoot("spill-displaced");
  Pool pool(8, 256);
  TpPeerStore store(
      pool.Allocator(),
      {.ram_bytes = 4 * 32, .disk_directory = root, .disk_bytes = 2 * 32});
  for (std::uint64_t key = 101; key <= 104; ++key) {
    Stash(store, key, 4);
  }
  Settle(store);
  Require(Halves(root) == 2 && store.Snapshot().disk_bytes == 64,
          "spill copies fill the disk tier");
  Publish(store, 10, {104});
  Settle(store);
  store.Release(104);
  const auto stats = store.Snapshot();
  Require(stats.disk_full == 0 && stats.disk_bytes == 64 && Halves(root) == 2 &&
              !store.InRam(104) && Loads(store, 104, 0, 4),
          "a published half displaces a spill copy");
  Require(Loads(store, 101, 0, 4) && Loads(store, 102, 0, 4),
          "the displaced spill copies keep their RAM copies");
  std::filesystem::remove_all(root);
}

/// Limits the size of files this process writes while it lives.
class FileSizeLimit {
public:
  explicit FileSizeLimit(rlim_t bytes) {
    std::signal(SIGXFSZ, SIG_IGN);
    Require(::getrlimit(RLIMIT_FSIZE, &original_) == 0, "getrlimit");
    rlimit limited = original_;
    limited.rlim_cur = bytes;
    Require(::setrlimit(RLIMIT_FSIZE, &limited) == 0, "setrlimit");
  }
  ~FileSizeLimit() { (void)::setrlimit(RLIMIT_FSIZE, &original_); }
  FileSizeLimit(const FileSizeLimit&) = delete;
  FileSizeLimit& operator=(const FileSizeLimit&) = delete;

private:
  rlimit original_{};
};

void TestFailedWrite() {
  // A write that fails is not queued again, and spills back off: a failing
  // device is not fed the same large writes on every stash.
  const auto root = TemporaryRoot("failed-write");
  Pool pool(8, 256);
  TpPeerStore store(
      pool.Allocator(),
      {.ram_bytes = 3 * 32, .disk_directory = root, .disk_bytes = kDisk});
  {
    const FileSizeLimit limit(16);
    Stash(store, 111, 4);
    Stash(store, 112, 4);
    Settle(store);
  }
  Require(Halves(root) == 0, "the spill write failed");
  for (std::uint64_t key = 113; key <= 117; ++key) {
    Stash(store, key, 4);
    store.Release(key);
  }
  Settle(store);
  Require(Halves(root) == 0 && store.Snapshot().write_failed == 1,
          "a failed write is not retried by later stashes");
  Require(Loads(store, 111, 0, 4) && Loads(store, 112, 0, 4),
          "a failed write keeps the RAM copy");
  std::filesystem::remove_all(root);
}

void TestDiskBound() {
  const auto root = TemporaryRoot("disk-bound");
  {
    Pool pool(4, 256);
    TpPeerStore store(pool.Allocator(),
                      {.disk_directory = root, .disk_bytes = 2 * 32});
    for (std::uint64_t key = 71; key <= 73; ++key) {
      Stash(store, key, 4);
      Publish(store, static_cast<std::uint8_t>(key), {key});
      Settle(store);
      SetWriteOrder(root, key, static_cast<int>(key));
    }
    Require(Halves(root) == 2 && store.Snapshot().disk_full >= 1 &&
                store.Snapshot().disk_bytes == 64,
            "the disk tier stays within disk_bytes");
    for (std::uint64_t key = 71; key <= 73; ++key) {
      store.Release(key);
    }
    Settle(store);
  }
  {
    // A smaller bound at the next start drops the oldest halves.
    Pool pool(4, 256);
    TpPeerStore store(pool.Allocator(),
                      {.disk_directory = root, .disk_bytes = 32});
    Require(Halves(root) == 1 && store.Snapshot().disk_bytes == 32 &&
                Loads(store, 72, 0, 4) && !Loads(store, 71, 0, 4),
            "a restart under a smaller bound keeps the newest halves");
  }
  bool refused = false;
  try {
    Pool pool(1, 256);
    TpPeerStore store(pool.Allocator(), {.disk_directory = root});
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  Require(refused, "a disk tier needs a size");
  std::filesystem::remove_all(root);
}

void TestTornIndexRecord() {
  // An index append that fails part way is cut back, so the records after
  // it survive a restart, and the record itself is written again with them:
  // the store already applied it.
  const auto root = TemporaryRoot("torn-index");
  const auto index = root / "tp2-peer" / "files.idx";
  {
    Pool pool(4, 256);
    TpPeerStore store(pool.Allocator(),
                      {.disk_directory = root, .disk_bytes = kDisk});
    Stash(store, 81, 4);
    Stash(store, 82, 4);
    Publish(store, 7, {81, 82});
    Settle(store);
    // Let the next record write only a few bytes.
    std::signal(SIGXFSZ, SIG_IGN);
    rlimit original{};
    Require(::getrlimit(RLIMIT_FSIZE, &original) == 0, "getrlimit");
    rlimit limited = original;
    limited.rlim_cur = std::filesystem::file_size(index) + 5;
    Require(::setrlimit(RLIMIT_FSIZE, &limited) == 0, "setrlimit");
    Publish(store, 8, {81});
    Settle(store);
    Require(::setrlimit(RLIMIT_FSIZE, &original) == 0, "restore rlimit");
    Publish(store, 9, {82});
    store.Removed(File(7));
    store.Release(81);
    store.Release(82);
    Settle(store);
  }
  Pool pool(4, 256);
  TpPeerStore store(pool.Allocator(),
                    {.disk_directory = root, .disk_bytes = kDisk});
  Require(Loads(store, 82, 0, 4),
          "the record after a failed append survives a restart");
  Require(Loads(store, 81, 0, 4) && store.Snapshot().files == 2,
          "the failed record is rewritten with the next one");
  std::filesystem::remove_all(root);
}

void TestRecoverMany() {
  // Enough halves that the restart scans them on several threads, plus a
  // corrupt half and a stray file, which the scan removes.
  constexpr std::uint64_t kHalves = 1200;
  const auto root = TemporaryRoot("many");
  const TpPeerStoreOptions options{.disk_directory = root, .disk_bytes = kDisk};
  {
    Pool pool(kHalves, 64);
    TpPeerStore store(pool.Allocator(), options);
    std::vector<std::uint64_t> keys;
    for (std::uint64_t key = 1; key <= kHalves; ++key) {
      Stash(store, key, 4);
      keys.push_back(key);
    }
    Publish(store, 7, keys);
    Settle(store);
    for (const auto key : keys) {
      store.Release(key);
    }
    Require(store.Snapshot().disk_entries == kHalves && Halves(root) == kHalves,
            "every published half is on disk");
  }
  std::ofstream(root / "tp2-peer" / "ffffffffffff0001.tps") << "torn";
  std::ofstream(root / "tp2-peer" / "stray.tmp") << "stray";
  {
    Pool pool(4, 64);
    TpPeerStore store(pool.Allocator(), options);
    Require(store.Snapshot().disk_entries == kHalves &&
                Halves(root) == kHalves &&
                !std::filesystem::exists(root / "tp2-peer" / "stray.tmp"),
            "a restart recovers every half and removes the others");
    bool all = true;
    for (std::uint64_t key = 1; key <= kHalves && all; ++key) {
      all = Loads(store, key, 1, 4);
    }
    Require(all, "every recovered half loads");
  }
  std::filesystem::remove_all(root);
}

void TestWarmDisk() {
  // Rank 1 reads the stored halves' headers during its model load; it only
  // reads, so the store opened afterwards recovers exactly as without it.
  constexpr std::uint64_t kHalves = 600;
  const auto root = TemporaryRoot("warm");
  const TpPeerStoreOptions options{.disk_directory = root, .disk_bytes = kDisk};
  Require(TpPeerStore::WarmDisk(root, {}) == 0,
          "warming a missing directory reads nothing");
  {
    Pool pool(kHalves, 64);
    TpPeerStore store(pool.Allocator(), options);
    std::vector<std::uint64_t> keys;
    for (std::uint64_t key = 1; key <= kHalves; ++key) {
      Stash(store, key, 4);
      keys.push_back(key);
    }
    Publish(store, 7, keys);
    Settle(store);
    for (const auto key : keys) {
      store.Release(key);
    }
  }
  std::ofstream(root / "tp2-peer" / "ffffffffffff0001.tps") << "torn";
  std::stop_source stopped;
  stopped.request_stop();
  Require(TpPeerStore::WarmDisk(root, stopped.get_token()) == 0,
          "a stopped warm-up reads nothing");
  Require(TpPeerStore::WarmDisk(root, {}, 4) == kHalves,
          "the warm-up reads every whole header, not the torn file");
  Require(Halves(root) == kHalves + 1, "the warm-up removes nothing");
  {
    Pool pool(4, 64);
    TpPeerStore store(pool.Allocator(), options);
    Require(store.Snapshot().disk_entries == kHalves && Halves(root) == kHalves,
            "a store opened after the warm-up recovers every half");
    bool all = true;
    for (std::uint64_t key = 1; key <= kHalves && all; ++key) {
      all = Loads(store, key, 1, 4);
    }
    Require(all, "every half loads after the warm-up");
  }
  std::filesystem::remove_all(root);
}

}  // namespace

void TestDropSpillWrites() {
  // A store about to stop drops its queued spill writes and queues no more,
  // but still writes the halves rank 0's files refer to.
  const auto root = TemporaryRoot("drop-spills");
  Pool pool(16, 256);
  {
    // Past half of the RAM bound, stashes queue spill writes.
    TpPeerStore store(
        pool.Allocator(),
        {.ram_bytes = 16 * 32, .disk_directory = root, .disk_bytes = kDisk});
    for (std::uint64_t key = 201; key <= 212; ++key) {
      Stash(store, key, 4);
    }
    const auto dropped = store.DropSpillWrites();
    Require(store.Snapshot().queued_writes == 0, "no spill write stays queued");
    Settle(store);
    const auto spilled = Halves(root);
    Require(spilled + dropped <= 4, "a dropped spill is not written");
    for (std::uint64_t key = 213; key <= 215; ++key) {
      Stash(store, key, 4);
    }
    Settle(store);
    Require(Halves(root) == spilled, "no spill write is queued after the drop");
    Publish(store, 20, {215});
    Settle(store);
    Require(Halves(root) == spilled + 1,
            "a half a published file refers to is still written");
    for (std::uint64_t key = 201; key <= 215; ++key) {
      Require(Loads(store, key, 0, 4), "every half keeps its RAM copy");
    }
  }
  {
    TpPeerStore store(pool.Allocator(),
                      {.disk_directory = root, .disk_bytes = kDisk});
    store.Live(std::vector{File(20)});
    Settle(store);
    Require(Loads(store, 215, 0, 4) && Halves(root) == 1,
            "the published half survives a restart, the spills do not");
  }
  std::filesystem::remove_all(root);
}

void TestDirectoryLock() {
  // One store owns a disk directory: a second gives up at once without a
  // wait, and one that waits gets it once the first goes, as a restarted
  // rank 1 waits for the previous one to finish writing.
  const auto root = TemporaryRoot("lock");
  Pool pool(8, 256);
  auto first = std::make_unique<TpPeerStore>(
      pool.Allocator(),
      TpPeerStoreOptions{.disk_directory = root, .disk_bytes = kDisk});
  Stash(*first, 301, 4);
  Publish(*first, 30, {301});
  bool refused = false;
  try {
    TpPeerStore second(pool.Allocator(),
                       {.disk_directory = root, .disk_bytes = kDisk});
  } catch (const std::runtime_error&) {
    refused = true;
  }
  Require(refused, "a second store on a held directory gives up");
  std::promise<void> waiting;
  std::shared_ptr<const gufo::cache::TpPeerStoreLock> lock;
  std::thread waiter([&] {
    lock = gufo::cache::TpPeerStoreLock::Acquire(root, std::chrono::seconds(30),
                                                 [&] { waiting.set_value(); });
  });
  waiting.get_future().get();
  first.reset();
  waiter.join();
  TpPeerStore second(
      pool.Allocator(),
      {.disk_directory = root, .disk_bytes = kDisk, .lock = std::move(lock)});
  second.Live(std::vector{File(30)});
  Require(Loads(second, 301, 0, 4),
          "the waiting store opens once the first finished its writes");
  std::filesystem::remove_all(root);
}

void TestHeldLock() {
  // Rank 1 locks the directory before it loads and hands the lock to its
  // store: no other store opens the directory meanwhile or while it lives.
  const auto root = TemporaryRoot("held-lock");
  Pool pool(8, 256);
  const auto opens = [&] {
    try {
      TpPeerStore other(pool.Allocator(),
                        {.disk_directory = root, .disk_bytes = kDisk});
    } catch (const std::runtime_error&) {
      return false;
    }
    return true;
  };
  auto held = gufo::cache::TpPeerStoreLock::Acquire(root, {});
  Require(!opens(),
          "a held lock keeps other stores out before the store opens");
  bool refused = false;
  try {
    TpPeerStore elsewhere(
        pool.Allocator(),
        {.disk_directory = root / "other", .disk_bytes = kDisk, .lock = held});
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  Require(refused, "a store refuses a lock for another directory");
  {
    TpPeerStore store(
        pool.Allocator(),
        {.disk_directory = root, .disk_bytes = kDisk, .lock = std::move(held)});
    Stash(store, 401, 4);
    Publish(store, 40, {401});
    Settle(store);
    Require(!opens(), "the store keeps the lock it was given");
  }
  Require(opens(), "the lock goes with the store");
  std::filesystem::remove_all(root);
}

int main() {
  TestRamOnly();
  TestDuplicateKey();
  TestMirror();
  TestSharedAndLive();
  TestLiveRewrite();
  TestIndexCompaction();
  TestEarlyNotices();
  TestCorruptEntry();
  TestSmallScratch();
  TestPressure();
  TestSpillDisplaced();
  TestFailedWrite();
  TestDiskBound();
  TestTornIndexRecord();
  TestRecoverMany();
  TestWarmDisk();
  TestConcurrent();
  TestDropSpillWrites();
  TestDirectoryLock();
  TestHeldLock();
  std::cout << "PASS: TP peer store keeps rank 1's checkpoint halves\n";
  return 0;
}
