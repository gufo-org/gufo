#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <string_view>

#include "src/runtime/cache/disk.hpp"

using namespace gufo::cache;
namespace fs = std::filesystem;
namespace {
DiskFileId Id(std::uint64_t n) {
  DiskFileId id{};
  for (unsigned i = 0; i < 8; ++i)
    id[i] = (n >> (8 * i)) & 255;
  return id;
}
void Write(const fs::path& path, std::span<const std::uint8_t> bytes) {
  std::ofstream file(path, std::ios::binary);
  file.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
  if (!file.good())
    throw std::runtime_error("fixture write failed");
}
DiskManifest Manifest(std::size_t tokens, std::uint64_t checkpoint) {
  DiskManifest m;
  m.checkpoint = {checkpoint};
  m.lineage = {1};
  m.compatibility.fill(0x42);
  m.tokens.assign(tokens, 17);
  DiskComponent c{{{1}, 1, ComponentKind::kAppendRows, 4, 2048, 0},
                  {{1}, tokens},
                  {},
                  {},
                  {}};
  for (std::size_t i = 0; i < tokens / 2048; ++i)
    c.chunks.push_back({Id(i + 1), 8192, 1});
  if (tokens % 2048)
    c.tail = DiskPayload{Id(10000 + checkpoint), 4 * (tokens % 2048), 2};
  m.components.push_back(std::move(c));
  m.components.push_back({{{2}, 1, ComponentKind::kPrivateState, 0, 0, 16},
                          {{2}, tokens},
                          {},
                          {},
                          DiskPayload{Id(20000 + checkpoint), 16, 3}});
  return m;
}
// 256 row components of 256 chunks each: the reference limit.
DiskManifest WideManifest() {
  DiskManifest m;
  m.checkpoint = {1};
  m.lineage = {1};
  for (std::uint32_t i = 0; i < 256; ++i) {
    DiskComponent c{{{i + 1}, 1, ComponentKind::kAppendRows, 4, 16, 0},
                    {{i + 1}, 256 * 16},
                    {},
                    {},
                    {}};
    for (unsigned j = 0; j < 256; ++j)
      c.chunks.push_back({Id(i * 256 + j + 1), 64, j});
    m.components.push_back(std::move(c));
  }
  return m;
}
// A manifest whose chunk ids belong to its checkpoint alone, as a real cache's
// do. Manifest() reuses the same ids for every checkpoint, which lets a
// per-file reference scan match on the first manifest and hides its cost.
DiskManifest DistinctManifest(std::size_t tokens, std::uint64_t checkpoint) {
  auto m = Manifest(tokens, checkpoint);
  std::uint64_t id = (checkpoint + 1) * 1000000;
  for (auto& p : m.components[0].chunks)
    p.file = Id(++id);
  return m;
}
// The fastest of `runs` timed calls, in microseconds.
template<class F>
double Best(unsigned runs, F&& call) {
  double best = 1e300;
  for (unsigned i = 0; i < runs; ++i) {
    const auto begin = std::chrono::steady_clock::now();
    call();
    best = std::min(best, std::chrono::duration<double, std::micro>(
                              std::chrono::steady_clock::now() - begin)
                              .count());
  }
  return best;
}
void Codec() {
  const std::pair<const char*, DiskManifest> manifests[] = {
      {"100k_tokens", Manifest(100000, 1)},
      {"2m_tokens", Manifest(2 * 1024 * 1024, 1)},
      {"65536_references", WideManifest()},
  };
  for (const auto& [name, m] : manifests) {
    const auto bytes = EncodeManifest(m);
    std::size_t sink{};
    const auto encode = Best(200, [&] { sink += EncodeManifest(m).size(); });
    const auto decode =
        Best(200, [&] { sink += DecodeManifest(bytes).tokens.size(); });
    std::cout << "manifest=" << name << " bytes=" << bytes.size()
              << " encode_us=" << encode << " decode_us=" << decode
              << " sink=" << sink % 2 << '\n';
  }
}
void Checksum() {
  std::vector<std::uint8_t> data((std::size_t{64} << 20) + 64);
  std::mt19937_64 random(1);
  for (auto& b : data)
    b = random();
  for (std::size_t bytes :
       {std::size_t{40}, std::size_t{64}, std::size_t{128}, std::size_t{255},
        std::size_t{256}, std::size_t{4096}, std::size_t{1} << 16,
        std::size_t{1} << 20, std::size_t{64} << 20}) {
    // Each run covers at least 64 MiB, in pieces of `bytes` at unaligned
    // offsets, as staging pieces can be.
    const std::size_t pieces = std::max<std::size_t>(1, (64 << 20) / bytes);
    std::uint64_t crc{};
    const auto us = Best(10, [&] {
      for (std::size_t i = 0; i < pieces; ++i)
        crc = DiskChecksum(
            std::span(data).subspan(1 + (i * bytes) % (data.size() - bytes - 1),
                                    bytes),
            crc);
    });
    std::cout << "checksum_bytes=" << bytes
              << " gib_per_s=" << double(bytes) * pieces / us * 1e6 / (1 << 30)
              << " ns_per_call=" << us * 1e3 / pieces << " crc=" << crc % 2
              << '\n';
  }
}
// Orphan reclamation sweeps every cached file, so its cost grows with files x
// references unless the live ids are indexed first. Chunk ids belong to one
// checkpoint each here, as they do in a real cache: Manifest() reuses them
// across checkpoints, which lets a per-file scan match on the first manifest
// and hides its cost.
void Reclaim(ResourceLedger& ledger, unsigned count) {
  char name[] = "/tmp/gufo-disk-bench-XXXXXX";
  fs::path root = mkdtemp(name);
  try {
    {
      DiskStore init(ledger, root, UINT64_MAX);
    }
    for (unsigned i = 1; i <= count; ++i) {
      auto m = DistinctManifest(100000, i);
      Write(root / "v2/manifests" / DiskFileName(Id(i)), EncodeManifest(m));
      for (const auto& c : m.components) {
        for (const auto& p : c.chunks) {
          auto path = root / "v2/chunks" / DiskFileName(p.file);
          Write(path, {});
          fs::resize_file(path, p.bytes);
        }
        for (auto p : {c.tail, c.private_state}) {
          if (p) {
            auto path = root / "v2/private" / DiskFileName(p->file);
            Write(path, {});
            fs::resize_file(path, p->bytes);
          }
        }
      }
    }
    // Orphans must exist before the store opens, because that is when it
    // charges them.
    for (unsigned i = 0; i < count; ++i) {
      Write(root / "v2/tmp" / DiskFileName(Id(3000000000 + i)), {});
      auto path = root / "v2/chunks" / DiskFileName(Id(3100000000 + i));
      Write(path, {});
      fs::resize_file(path, 8192);
    }
    DiskStore store(ledger, root, UINT64_MAX);
    assert(store.Entries().size() == count);
    const auto before = store.Stats().managed_bytes;
    const auto begin = std::chrono::steady_clock::now();
    store.ReclaimOrphans();
    store.WaitForReclamation();
    const auto elapsed = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - begin)
                             .count();
    assert(store.Stats().managed_bytes == before - count * 8192);
    assert(!fs::exists(root / "v2/chunks" / DiskFileName(Id(3100000000))));
    std::cout << "manifests=" << count << " reclaim_ms=" << elapsed
              << " orphan_files=" << count
              << " managed_bytes=" << store.Stats().managed_bytes << '\n';
  } catch (...) {
    fs::remove_all(root);
    throw;
  }
  fs::remove_all(root);
}

// A cache of the given shape, kept on disk so that opening it can be timed
// repeatedly: `--scale-make ROOT MANIFESTS ROWS CHUNKS` writes MANIFESTS
// checkpoints of ROWS row components with CHUNKS chunks and a tail each, plus
// ROWS private states; `--scale ROOT` opens and sweeps it. 1816 64 6 is the
// 930k-file cache of #1472.
DiskManifest ScaleManifest(std::uint64_t checkpoint, unsigned rows,
                           unsigned chunks) {
  const std::size_t tokens = std::size_t{chunks} * 2048 + 100;
  DiskManifest m;
  m.checkpoint = {checkpoint};
  m.lineage = {1};
  m.compatibility.fill(0x42);
  m.tokens.assign(tokens, 17);
  std::uint64_t id = checkpoint * 1000000;
  for (std::uint32_t r = 0; r < rows; ++r) {
    DiskComponent c{{{r + 1}, 1, ComponentKind::kAppendRows, 4, 2048, 0},
                    {{r + 1}, tokens},
                    {},
                    {},
                    {}};
    for (unsigned j = 0; j < chunks; ++j)
      c.chunks.push_back({Id(++id), 8192, 1});
    c.tail = DiskPayload{Id(++id), 400, 2};
    m.components.push_back(std::move(c));
  }
  for (std::uint32_t r = 0; r < rows; ++r)
    m.components.push_back(
        {{{rows + r + 1}, 1, ComponentKind::kPrivateState, 0, 0, 16},
         {{rows + r + 1}, tokens},
         {},
         {},
         DiskPayload{Id(++id), 16, 3}});
  return m;
}
void Touch(const fs::path& path, std::uint64_t bytes) {
  const int fd = ::open(path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
  if (fd < 0 || ::ftruncate(fd, bytes) != 0)
    throw std::runtime_error("fixture write failed");
  ::close(fd);
}
int Scale(char** argv) {
  const std::string_view mode = argv[1];
  const fs::path root = argv[2];
  ResourceLedger ledger{{1ULL << 34, 1ULL << 34, 0, 0}};
  if (mode == "--scale-make") {
    const unsigned count = std::stoul(argv[3]), rows = std::stoul(argv[4]),
                   chunks = std::stoul(argv[5]);
    fs::create_directories(root);
    {
      DiskStore init(ledger, root, UINT64_MAX);
    }
    std::size_t files{};
    for (unsigned i = 1; i <= count; ++i) {
      auto m = ScaleManifest(i, rows, chunks);
      Write(root / "v2/manifests" / DiskFileName(Id(i)), EncodeManifest(m));
      for (const auto& c : m.components) {
        for (const auto& p : c.chunks)
          Touch(root / "v2/chunks" / DiskFileName(p.file), p.bytes), ++files;
        for (auto p : {c.tail, c.private_state})
          if (p)
            Touch(root / "v2/private" / DiskFileName(p->file), p->bytes),
                ++files;
      }
    }
    std::cout << "made manifests=" << count << " payload_files=" << files
              << '\n';
    return 0;
  }
  const auto ms = [](auto begin) {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - begin)
        .count();
  };
  auto begin = std::chrono::steady_clock::now();
  DiskStore store(ledger, root, UINT64_MAX);
  const auto open_ms = ms(begin);
  // The first sweep removes what the open listing found; the second lists
  // the cache, as every sweep did before.
  double sweep_ms[2];
  for (auto& elapsed : sweep_ms) {
    begin = std::chrono::steady_clock::now();
    store.ReclaimOrphans();
    store.WaitForReclamation();
    elapsed = ms(begin);
  }
  std::cout << "manifests=" << store.Entries().size() << " open_ms=" << open_ms
            << " first_sweep_ms=" << sweep_ms[0]
            << " full_sweep_ms=" << sweep_ms[1]
            << " managed_bytes=" << store.Stats().managed_bytes << '\n';
  return 0;
}
}  // namespace
int main(int argc, char** argv) {
  if (argc > 2 && std::string_view(argv[1]).starts_with("--scale"))
    return Scale(argv);
  ResourceLedger ledger{{1ULL << 32, 1ULL << 32, 0, 0}};
  std::cout << "100k_token_manifest_bytes="
            << EncodeManifest(Manifest(100000, 1)).size() << '\n';
  Codec();
  Checksum();
  if (argc > 1 && std::string_view(argv[1]) == "--codec")
    return 0;
  for (unsigned count : {100, 1000}) {
    char name[] = "/tmp/gufo-disk-bench-XXXXXX";
    fs::path root = mkdtemp(name);
    try {
      {
        DiskStore init(ledger, root, UINT64_MAX);
      }
      std::size_t expected{};
      for (unsigned i = 1; i <= count; ++i) {
        auto m = Manifest(100000, i);
        auto bytes = EncodeManifest(m);
        expected += bytes.size();
        Write(root / "v2/manifests" / DiskFileName(Id(i)), bytes);
        for (const auto& c : m.components) {
          for (const auto& p : c.chunks) {
            auto path = root / "v2/chunks" / DiskFileName(p.file);
            if (!fs::exists(path)) {
              Write(path, {});
              fs::resize_file(path, p.bytes);
            }
          }
          for (auto p : {c.tail, c.private_state}) {
            if (p) {
              auto path = root / "v2/private" / DiskFileName(p->file);
              Write(path, {});
              fs::resize_file(path, p->bytes);
            }
          }
        }
      }
      auto begin = std::chrono::steady_clock::now();
      DiskStore store(ledger, root, UINT64_MAX);
      auto elapsed = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - begin)
                         .count();
      assert(store.Entries().size() == count);
      assert(store.Stats().manifest_bytes_read == expected);
      std::cout << "manifests=" << count << " startup_ms=" << elapsed
                << " manifest_bytes_read=" << store.Stats().manifest_bytes_read
                << " dependency_stats=" << store.Stats().dependency_stats
                << '\n';
    } catch (...) {
      fs::remove_all(root);
      throw;
    }
    fs::remove_all(root);
  }
  for (unsigned count : {100, 1000})
    Reclaim(ledger, count);
}
