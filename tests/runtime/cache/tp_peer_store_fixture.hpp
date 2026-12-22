#ifndef GUFO_TESTS_CACHE_TP_PEER_STORE_FIXTURE_HPP_
#define GUFO_TESTS_CACHE_TP_PEER_STORE_FIXTURE_HPP_

// The pool, rows and disk helpers shared by tp_peer_store_test and
// tp_peer_store_posix_test.

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include "src/platform/os/os_info.hpp"
#include "src/runtime/cache/ledger.hpp"
#include "src/runtime/cache/tp_peer_store.hpp"

namespace gufo::cache::testing {

inline void Require(bool condition, const std::string& what) {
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

inline constexpr std::size_t kRowBytes = 8;
inline constexpr std::uint64_t kDisk = std::uint64_t{1} << 30;

[[nodiscard]] inline PayloadRequest Rows(std::size_t rows) {
  return {ComponentId{3}, ResourceCategory::kBackingAssigned, 0, rows,
          rows * kRowBytes};
}

/// Rows whose bytes encode the key and the row, so a load proves its source.
inline void Stash(TpPeerStore& store, std::uint64_t key, std::size_t rows) {
  store.Stash(key, Rows(rows), rows, [&](std::span<std::byte> bytes) {
    for (std::size_t i = 0; i < bytes.size(); ++i) {
      bytes[i] = static_cast<std::byte>((key * 31 + i) & 0xff);
    }
  });
}

/// Loads rows [first, end) of `key` and checks them; false when it fails.
[[nodiscard]] inline bool Loads(TpPeerStore& store, std::uint64_t key,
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

/// A store's directory, on a RAM file system when the host has one we can
/// write. The store flushes every half it writes, and its directory after it,
/// and the restart cases write 1200 halves. On a disk those flushes run one
/// after another on the writer and took 2-10 s, longer under parallel I/O,
/// which outran Settle's deadline; no case here tests what a flush keeps
/// across a crash.
[[nodiscard]] inline std::filesystem::path TemporaryRoot(
    const std::string& name) {
  const auto leaf = "tp-peer-store-" + name + "-" +
                    std::to_string(gufo::platform::ProcessId());
  std::error_code error;
  const std::filesystem::path shm = "/dev/shm";
  if (std::filesystem::is_directory(shm, error)) {
    auto root = shm / leaf;
    std::filesystem::remove_all(root, error);
    if (std::filesystem::create_directory(root, error)) {
      std::filesystem::remove(root, error);
      return root;
    }
  }
  auto root = std::filesystem::temp_directory_path() / leaf;
  std::filesystem::remove_all(root);
  return root;
}

/// One of rank 0's disk files.
[[nodiscard]] inline gufo::cache::TpDiskFile File(std::uint8_t id,
                                                  bool is_private = false) {
  gufo::cache::TpDiskFile file{is_private, {}};
  file.second[0] = id;
  return file;
}

inline void Publish(TpPeerStore& store, std::uint8_t file,
                    std::vector<std::uint64_t> keys) {
  store.Published(File(file), keys);
}

// The bound only catches a stalled writer. Each half costs two flushes, so
// the 600 of a test take about 17 s where a flush costs 14 ms (Windows).
inline void Settle(TpPeerStore& store) {
  Require(store.Flush(std::chrono::seconds(60)), "disk writes finish");
}

[[nodiscard]] inline std::size_t Halves(const std::filesystem::path& root) {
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
inline void SetWriteOrder(const std::filesystem::path& root, std::uint64_t key,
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

}  // namespace gufo::cache::testing

#endif  // GUFO_TESTS_CACHE_TP_PEER_STORE_FIXTURE_HPP_
