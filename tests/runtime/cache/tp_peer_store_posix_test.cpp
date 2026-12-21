// TpPeerStore cases that make the store's disk writes fail with
// RLIMIT_FSIZE, which only POSIX has: a failed spill write is not retried,
// and a torn index append is cut back and rewritten.

#include <sys/resource.h>

#include <csignal>
#include <cstdint>
#include <filesystem>
#include <iostream>

#include "src/runtime/cache/tp_peer_store.hpp"
#include "tests/runtime/cache/tp_peer_store_fixture.hpp"

namespace {

using gufo::cache::TpPeerStore;
using namespace gufo::cache::testing;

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

}  // namespace

int main() {
  TestFailedWrite();
  TestTornIndexRecord();
  std::cout << "PASS: TP peer store survives failed disk writes\n";
  return 0;
}
