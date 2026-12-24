#include <hip/hip_runtime.h>

#if defined(__linux__)
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/types.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <span>
#include <string>
#include <vector>

#include "src/platform/os/mapped_file.hpp"
#include "src/runtime/hip/weight_upload.hpp"
#include "tests/support/temporary_directory.hpp"

using gufo::hip::WeightUpload;

namespace {

void Require(bool ok, const std::string& message) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", message.c_str());
    std::exit(1);
  }
}

struct Device {
  void* data{nullptr};
  explicit Device(std::size_t size) {
    Require(hipMalloc(&data, size) == hipSuccess, "hipMalloc");
  }
  ~Device() { (void)hipFree(data); }
};

#if defined(__linux__)
// While set, reads from O_DIRECT descriptors fail with ENOMEM, the way Windows
// fails an unbuffered read it cannot lock in memory.
std::atomic<bool> fail_direct_reads{false};
std::atomic<int> failed_direct_reads{0};

using Pread = ssize_t (*)(int, void*, size_t, off_t);

ssize_t FaultingPread(Pread next, int fd, void* buffer, size_t size,
                      off_t offset) {
  if (fail_direct_reads && (::fcntl(fd, F_GETFL) & O_DIRECT) != 0) {
    ++failed_direct_reads;
    errno = ENOMEM;
    return -1;
  }
  return next(fd, buffer, size, offset);
}
#endif

}  // namespace

#if defined(__linux__)
// The test links gufo_core statically, so these replace libc's pread for the
// uploader's reads.
extern "C" ssize_t pread(int fd, void* buffer, size_t size, off_t offset) {
  static const auto next = reinterpret_cast<Pread>(::dlsym(RTLD_NEXT, "pread"));
  return FaultingPread(next, fd, buffer, size, offset);
}
extern "C" ssize_t pread64(int fd, void* buffer, size_t size, off_t offset) {
  static const auto next =
      reinterpret_cast<Pread>(::dlsym(RTLD_NEXT, "pread64"));
  return FaultingPread(next, fd, buffer, size, offset);
}
#endif

int main() {
  TemporaryDirectory files("gufo-weight-upload");
  std::array<std::filesystem::path, 2> paths{files.path() / "first",
                                             files.path() / "second"};
  std::array<std::vector<std::uint8_t>, 2> source;
  source[0].resize((35U << 20) + 4079);
  source[1].resize((2U << 20) + 39);
  for (std::size_t shard = 0; shard < source.size(); ++shard) {
    for (std::size_t i = 0; i < source[shard].size(); ++i) {
      source[shard][i] = static_cast<std::uint8_t>((i * 1315423911ULL) ^
                                                   (i >> 13) ^ (shard * 79));
    }
    std::ofstream out(paths[shard], std::ios::binary);
    out.write(reinterpret_cast<const char*>(source[shard].data()),
              static_cast<std::streamsize>(source[shard].size()));
    Require(out.good(), "write shard");
  }

  std::array<gufo::core::GgufMappedRegion, 2> regions;
  for (std::size_t i = 0; i < paths.size(); ++i) {
    regions[i] = {source[i].data(), source[i].size(),
                  gufo::platform::OpenReadFile(paths[i])};
    Require(gufo::platform::FileValid(regions[i].file_descriptor),
            "open original shard");
    std::filesystem::rename(paths[i], paths[i].string() + ".old");
    std::ofstream replacement(paths[i], std::ios::binary);
    replacement << "replacement must never supply model bytes";
  }
  constexpr std::size_t guard = 64;
  std::vector<std::uint8_t> expected(guard, 0xa5);
  struct Slice {
    std::uint32_t shard;
    std::size_t offset;
    std::size_t size;
    std::size_t destination;
  };
  std::vector<Slice> slices;
  const auto slice = [&](std::uint32_t shard, std::size_t offset,
                         std::size_t size) {
    slices.push_back({shard, offset, size, expected.size()});
    expected.insert(expected.end(), source[shard].begin() + offset,
                    source[shard].begin() + offset + size);
    expected.insert(expected.end(), guard, 0xa5);
  };
  // Several staging chunks, unaligned starts, and the partial last page at
  // EOF exercise aligned direct reads without copying surrounding bytes.
  slice(0, 19, source[0].size() - 19);
  slice(1, 33, source[1].size() - 33);
  for (std::size_t i = 0; i < 100; ++i) {
    slice(static_cast<std::uint32_t>(i % 2), i * 4093 + 7, i * 71 + 1);
  }
  Device device(expected.size());
  Require(hipMemset(device.data, 0xa5, expected.size()) == hipSuccess,
          "initialize guards");
  // The uploads run on non-blocking streams, which do not wait for the null
  // stream; a late guard fill would overwrite them.
  Require(hipDeviceSynchronize() == hipSuccess, "wait for guards");
  std::string error;
  auto upload = WeightUpload::Create(regions, &error);
  Require(upload != nullptr, error);
  // These addresses identify file offsets; their contents must never supply
  // upload bytes or enter HIP's pageable host-registration cache.
  const auto expected_source = source;
  for (auto& buffer : source)
    std::fill(buffer.begin(), buffer.end(), 0);
  for (const auto& s : slices) {
    Require(upload->CopyMapped(source[s.shard].data() + s.offset, s.size,
                               static_cast<char*>(device.data) + s.destination,
                               &error),
            error);
  }
  Require(!upload->CopyMapped(&error, 1, device.data, &error),
          "reject a pointer outside the source mappings");
  Require(upload->Copy(1, source[1].size(), 0, nullptr, &error),
          "empty range at EOF");
  // Wait returns once the copies up to its position are on the device, with
  // later ones still queued.
  const auto first_copies = upload->Position();
  Device repeated(expected.size());
  for (int i = 0; i < 4; ++i) {
    Require(
        upload->Copy(0, 0, expected_source[0].size(), repeated.data, &error),
        error);
  }
  Require(upload->Position() > first_copies, "later copies move the position");
  Require(upload->Wait(0, &error) && upload->Wait(first_copies, &error), error);
  std::vector<std::uint8_t> actual(expected.size());
  Require(hipMemcpy(actual.data(), device.data, actual.size(),
                    hipMemcpyDeviceToHost) == hipSuccess,
          "download uploaded bytes");
  Require(actual == expected, "all shard bytes and destination guards match");
  Require(upload->Finish(&error), error);
  Require(upload->Wait(upload->Position(), &error), error);

  // The small staging splits the same ranges into more chunks.
  Require(hipMemset(device.data, 0xa5, expected.size()) == hipSuccess &&
              hipDeviceSynchronize() == hipSuccess,
          "restore guards");
  upload = WeightUpload::Create(regions, &error, WeightUpload::Staging::kSmall);
  Require(upload != nullptr, error);
  for (const auto& s : slices) {
    Require(upload->CopyMapped(source[s.shard].data() + s.offset, s.size,
                               static_cast<char*>(device.data) + s.destination,
                               &error),
            error);
  }
  Require(upload->Finish(&error), error);
  Require(hipMemcpy(actual.data(), device.data, actual.size(),
                    hipMemcpyDeviceToHost) == hipSuccess,
          "download bytes of the small staging");
  Require(actual == expected, "the small staging uploads the same bytes");

  // A rejected range cancels queued reads and still drains active transfers.
  for (int i = 0; i < 32; ++i) {
    Require(upload->Copy(0, 0, 4096, static_cast<char*>(device.data) + i * 4096,
                         &error),
            error);
  }
  Require(!upload->Copy(1, std::numeric_limits<std::uint64_t>::max(), 1,
                        device.data, &error),
          "reject overflowing file offset");
  Require(!upload->Wait(0, &error), "waiting reports an earlier failure");
  Require(!upload->Finish(&error), "failed upload reports failure after drain");
  upload.reset();

  {
    // CopyDual streams one read to two destinations; CopyColumns packs column
    // byte ranges of each row, for this device and a peer, from one read. Rows
    // span several staging chunks and do not divide them evenly.
    upload = WeightUpload::Create(regions, &error);
    Require(upload != nullptr, error);
    constexpr std::size_t kRowBytes = 6151;
    constexpr std::size_t kRows = 5000;
    constexpr std::size_t kOffset = 4099;
    const std::array<WeightUpload::ColumnRange, 2> own{{{0, 1000}, {3000, 17}}};
    const std::array<WeightUpload::ColumnRange, 1> peer{{{1000, 2000}}};
    const auto packed = [&](std::span<const WeightUpload::ColumnRange> ranges) {
      std::vector<std::uint8_t> out;
      for (std::size_t row = 0; row < kRows; ++row) {
        const std::size_t base = kOffset + row * kRowBytes;
        for (const auto& range : ranges) {
          const auto first =
              expected_source[0].begin() + base + range.src_offset;
          out.insert(out.end(), first, first + range.bytes);
        }
      }
      return out;
    };
    const auto own_expected = packed(own);
    const auto peer_expected = packed(peer);
    const std::size_t dual_bytes = (17U << 20) + 333;
    Device dual_a(dual_bytes), dual_b(dual_bytes),
        columns_own(own_expected.size()), columns_peer(peer_expected.size());
    Require(
        upload->CopyDual(0, 5, dual_bytes, dual_a.data, dual_b.data, &error),
        error);
    Require(
        upload->CopyColumns(0, kOffset, kRows, kRowBytes, own, columns_own.data,
                            &error, peer, columns_peer.data),
        error);
    Require(upload->Finish(&error), error);
    const auto download = [](const Device& device, std::size_t size) {
      std::vector<std::uint8_t> bytes(size);
      Require(hipMemcpy(bytes.data(), device.data, size,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "download");
      return bytes;
    };
    const std::vector<std::uint8_t> dual_expected(
        expected_source[0].begin() + 5,
        expected_source[0].begin() + 5 + dual_bytes);
    Require(download(dual_a, dual_bytes) == dual_expected &&
                download(dual_b, dual_bytes) == dual_expected,
            "CopyDual writes the same bytes to both destinations");
    Require(download(columns_own, own_expected.size()) == own_expected,
            "CopyColumns packs this device's columns");
    Require(download(columns_peer, peer_expected.size()) == peer_expected,
            "CopyColumns packs the peer's columns from the same read");
    // Ranges past the row and rows past the shard are refused.
    const std::array<WeightUpload::ColumnRange, 1> outside{{{6000, 200}}};
    Require(!upload->CopyColumns(0, kOffset, kRows, kRowBytes, outside,
                                 columns_own.data, &error),
            "reject a column range past the row");
    upload.reset();
    upload = WeightUpload::Create(regions, &error);
    Require(upload != nullptr, error);
    Require(!upload->CopyColumns(0, 0, source[0].size() / kRowBytes + 1,
                                 kRowBytes, own, columns_own.data, &error),
            "reject rows past the shard");
    upload.reset();

    // Either destination alone: CopyDual with only the peer, CopyColumns with
    // only peer ranges.
    {
      upload = WeightUpload::Create(regions, &error);
      Require(upload != nullptr, error);
      Device peer_only(dual_bytes), columns_peer_only(peer_expected.size());
      Require(
          upload->CopyDual(0, 5, dual_bytes, nullptr, peer_only.data, &error),
          error);
      Require(upload->CopyColumns(0, kOffset, kRows, kRowBytes, {}, nullptr,
                                  &error, peer, columns_peer_only.data),
              error);
      Require(upload->Finish(&error), error);
      Require(download(peer_only, dual_bytes) == dual_expected,
              "CopyDual writes the peer alone");
      Require(
          download(columns_peer_only, peer_expected.size()) == peer_expected,
          "CopyColumns packs the peer's columns alone");
      upload.reset();
    }

    // Each invalid request fails its upload before queueing any work.
    const auto rejects = [&](const auto& request, const char* message) {
      upload = WeightUpload::Create(regions, &error);
      Require(upload != nullptr, error);
      Require(!request(*upload), message);
      upload.reset();
    };
    std::array<WeightUpload::ColumnRange, 17> too_many{};
    for (std::size_t i = 0; i < too_many.size(); ++i)
      too_many[i] = {i, 1};
    rejects(
        [&](WeightUpload& u) {
          return u.CopyColumns(0, kOffset, kRows, kRowBytes, too_many,
                               columns_own.data, &error);
        },
        "reject more than 16 column ranges");
    rejects(
        [&](WeightUpload& u) {
          return u.CopyColumns(0, kOffset, kRows, kRowBytes, own,
                               columns_own.data, &error, too_many,
                               columns_peer.data);
        },
        "reject more than 16 peer column ranges");
    const std::array<WeightUpload::ColumnRange, 1> wide{{{0, 1}}};
    rejects(
        [&](WeightUpload& u) {
          return u.CopyColumns(0, 0, 1, (16U << 20) + 1, wide, columns_own.data,
                               &error);
        },
        "reject a row wider than a staging chunk");
    // Overlapping ranges can pack a row wider than the row itself.
    std::array<WeightUpload::ColumnRange, 9> repeated{};
    repeated.fill({0, 2U << 20});
    rejects(
        [&](WeightUpload& u) {
          return u.CopyColumns(0, 0, 1, 2U << 20, repeated, columns_own.data,
                               &error);
        },
        "reject a packed row wider than a staging chunk");
    const std::array<WeightUpload::ColumnRange, 1> empty_range{{{10, 0}}};
    rejects(
        [&](WeightUpload& u) {
          return u.CopyColumns(0, kOffset, kRows, kRowBytes, empty_range,
                               columns_own.data, &error);
        },
        "reject an empty column range");
    rejects(
        [&](WeightUpload& u) {
          return u.CopyColumns(0, kOffset, kRows, kRowBytes, own, nullptr,
                               &error);
        },
        "reject column ranges without a destination");
    rejects(
        [&](WeightUpload& u) {
          return u.CopyColumns(0, kOffset, kRows, kRowBytes, own,
                               columns_own.data, &error, peer, nullptr);
        },
        "reject peer ranges without a peer destination");
    rejects(
        [&](WeightUpload& u) {
          return u.CopyDual(0, 5, dual_bytes, nullptr, nullptr, &error);
        },
        "reject a dual copy without destinations");
    std::puts("PASS: dual-destination and packed-column uploads");
  }

  upload = WeightUpload::Create(regions, &error);
  Require(upload != nullptr, "reopen shards");
  std::filesystem::resize_file(paths[1].string() + ".old", 17);
  Require(upload->Copy(1, 4096, 8192, device.data, &error),
          "queue a range from the original file extent");
  Require(!upload->Finish(&error), "a truncated shard fails its pending read");
  std::puts(
      "PASS: byte-exact upload, EOF, guards, bounds and failed-read drain");
  upload.reset();

#if defined(__linux__)
  // A failed unbuffered read retries through the buffered descriptor instead
  // of failing the load. Shard 1 was truncated above, so reopen shard 0 only.
  const auto& first = slices.front();
  Require(first.shard == 0, "the first slice reads shard 0");
  Require(hipMemset(device.data, 0, expected.size()) == hipSuccess &&
              hipDeviceSynchronize() == hipSuccess,
          "clear the destination");
  fail_direct_reads = true;
  upload = WeightUpload::Create(std::span(regions).first(1), &error);
  Require(upload != nullptr, error);
  Require(
      upload->Copy(first.shard, first.offset, first.size,
                   static_cast<char*>(device.data) + first.destination, &error),
      error);
  Require(upload->Finish(&error), error);
  fail_direct_reads = false;
  upload.reset();
  std::vector<std::uint8_t> fallback(first.size);
  Require(hipMemcpy(fallback.data(),
                    static_cast<char*>(device.data) + first.destination,
                    fallback.size(), hipMemcpyDeviceToHost) == hipSuccess,
          "download fallback bytes");
  Require(std::equal(fallback.begin(), fallback.end(),
                     expected.begin() + first.destination),
          "buffered fallback supplies the shard bytes");
  if (failed_direct_reads == 0) {
    std::puts("SKIP: this filesystem refused unbuffered opens");
  } else {
    std::puts("PASS: failed unbuffered reads fall back to buffered reads");
  }
#endif
  for (const auto& region : regions)
    gufo::platform::CloseFile(region.file_descriptor);
}
