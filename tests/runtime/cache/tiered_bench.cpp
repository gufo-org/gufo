#include <algorithm>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/runtime/cache/disk_catalog.hpp"

using namespace gufo::cache;
namespace fs = std::filesystem;
namespace {
using Clock = std::chrono::steady_clock;
double Milliseconds(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}
DiskFileId Id(unsigned tag, std::uint64_t n) {
  DiskFileId file{};
  file[0] = tag;
  for (unsigned i = 0; i < 8; ++i)
    file[1 + i] = n >> (i * 8);
  return file;
}
struct Directory {
  fs::path path;
  explicit Directory(const fs::path& parent) {
    auto pattern = (parent / "gufo-tiered-bench-XXXXXX").string();
    auto* result = mkdtemp(pattern.data());
    if (!result)
      throw std::runtime_error("cannot create benchmark directory");
    path = result;
  }
  ~Directory() { fs::remove_all(path); }
};
}  // namespace
int main(int argc, char** argv) {
  try {
    Directory directory(argc > 1 ? argv[1] : "/tmp");
    ResourceLedger ledger{{1 << 28, 1 << 27, 1 << 20, 1 << 24}};
    auto source_charge =
        ledger.Reserve(ResourceCategory::kPrivateState, 32).Convert();
    const std::array<std::uint8_t, 32> source{};
    DiskStore disk(ledger, directory.path, 1 << 24);
    PrefixIndex index(ledger);
    CompatibilityDigest digest{};
    digest[0] = 42;
    const std::array<ComponentDescriptor, 1> inventory{
        {{{1}, 1, ComponentKind::kPrivateState, 0, 0, 32}}};
    index.Register({1}, inventory, digest);
    auto prompt_admission =
        ledger.Reserve(ResourceCategory::kMetadata, 1000 * sizeof(Token));
    ResourceCharge prompt_charge;
    std::vector<Token> prompt(1000, 7);
    prompt_charge = prompt_admission.Convert();
    for (unsigned n = 1; n <= 1000; ++n) {
      auto admission = ledger.Reserve(
          ResourceCategory::kMetadata,
          sizeof(DiskManifest) + sizeof(DiskComponent) + n * sizeof(Token));
      ResourceCharge charge;
      DiskManifest manifest;
      manifest.checkpoint = {n};
      manifest.lineage = {1};
      manifest.compatibility = digest;
      manifest.tokens.assign(prompt.begin(), prompt.begin() + n);
      manifest.components.push_back(
          {inventory[0],
           {{1}, n},
           {},
           {},
           DiskPayload{Id(1, n), source.size(), DiskChecksum(source)}});
      charge = admission.Convert();
      const std::array<DiskWriteBuffer, 1> buffers{{{true, Id(1, n), source}}};
      disk.Publish(Id(2, n), manifest, buffers);
    }
    DiskCatalog catalog(ledger, disk, index);
    for (unsigned n = 1; n <= 1000; ++n)
      (void)index.Insert(Identity{1}, catalog.Find({n}));
    PrefixQuery query{{1}, prompt, InputIdentity(prompt.size()), 0};
    auto lookup = [&] {
      const auto result = index.Lookup(query);
      if (!result.selected || result.selected->boundary != 1000 ||
          result.candidates.size() != 1000 ||
          result.reason != SelectionReason::kDeepestDurableCheckpoint)
        throw std::runtime_error("invalid lookup benchmark result");
    };
    for (unsigned n = 0; n < 10; ++n)
      lookup();
    std::cout << "phase,sample,checkpoints,ms,fsync_calls\n";
    for (unsigned n = 0; n < 100; ++n) {
      const auto start = Clock::now();
      lookup();
      std::cout << "lookup," << n << ",1000," << Milliseconds(start) << ",0\n";
    }
    const ComponentDescriptor rows{{2}, 1, ComponentKind::kAppendRows, 8, 1, 0};
    auto publish = [&](unsigned n, DiskFileId chunk, bool new_file) {
      auto admission =
          ledger.Reserve(ResourceCategory::kMetadata,
                         sizeof(DiskManifest) + sizeof(DiskComponent) +
                             sizeof(Token) + sizeof(DiskPayload));
      ResourceCharge charge;
      DiskManifest manifest;
      manifest.checkpoint = {n};
      manifest.lineage = {2};
      manifest.compatibility[0] = 43;
      manifest.tokens = {7};
      manifest.components = {
          {rows,
           {{2}, 1},
           {{chunk, 8, DiskChecksum(std::span(source).first(8))}},
           {},
           {}}};
      charge = admission.Convert();
      const std::array<DiskWriteBuffer, 1> buffers{
          {{false, chunk, std::span(source).first(8)}}};
      disk.Publish(Id(2, n), manifest,
                   new_file ? std::span<const DiskWriteBuffer>(buffers)
                            : std::span<const DiskWriteBuffer>{});
      catalog.Track({n});
    };
    const auto shared = Id(3, 2001), unshared = Id(3, 2003);
    publish(2001, shared, true);
    publish(2002, shared, false);
    publish(2003, unshared, true);
    for (unsigned n = 1; n <= 1000; ++n)
      catalog.Touch({n});
    auto evict = [&](const char* phase) {
      const auto before = disk.PublicationStats();
      const auto count = catalog.Size();
      const auto start = Clock::now();
      if (!catalog.EvictOne())
        throw std::runtime_error("benchmark eviction refused");
      const auto elapsed = Milliseconds(start);
      const auto after = disk.PublicationStats();
      std::cout << phase << ",0," << count << ',' << elapsed << ','
                << after.fsync_calls - before.fsync_calls << '\n';
    };
    evict("evict_shared");
    if (disk.Open({2001}) || !disk.Open({2002}) ||
        !fs::exists(directory.path / "v2/chunks" / DiskFileName(shared)))
      throw std::runtime_error("shared dependency eviction failed");
    catalog.Touch({2002});
    evict("evict_unshared");
    if (disk.Open({2003}) ||
        fs::exists(directory.path / "v2/chunks" / DiskFileName(unshared)))
      throw std::runtime_error("unshared dependency eviction failed");
    // One agent conversation: checkpoint n holds n turns of tokens, a prefix
    // of every later one, as a long conversation publishes them (#1329).
    const std::size_t turns = argc > 2 ? std::stoul(argv[2]) : 300,
                      turn_tokens = argc > 3 ? std::stoul(argv[3]) : 500;
    ResourceLedger nested_ledger{
        {std::size_t{1} << 36, std::size_t{1} << 35, 1 << 20, 1 << 24}};
    Directory nested_directory(directory.path);
    DiskStore nested_disk(nested_ledger, nested_directory.path, 1 << 30,
                          DiskTokenStorage::kSeparate);
    PrefixIndex nested_index(nested_ledger);
    std::vector<Token> conversation(turns * turn_tokens);
    for (std::size_t n = 0; n < conversation.size(); ++n)
      conversation[n] = static_cast<Token>(n % 50000);
    auto nested_publish = [&](std::size_t n) {
      DiskManifest manifest;
      manifest.checkpoint = {n};
      manifest.lineage = {3};
      manifest.compatibility = digest;
      manifest.tokens.assign(conversation.begin(),
                             conversation.begin() + n * turn_tokens);
      manifest.components.push_back(
          {inventory[0],
           {{1}, n * turn_tokens},
           {},
           {},
           DiskPayload{Id(4, n), source.size(), DiskChecksum(source)}});
      const std::array<DiskWriteBuffer, 1> buffers{{{true, Id(4, n), source}}};
      nested_disk.Publish(Id(5, n), manifest, buffers);
    };
    for (std::size_t n = 1; n < turns; ++n)
      nested_publish(n);
    // Recovered metadata sits just under the allowance: the next turn's
    // publication must retire older checkpoints before it is tracked.
    const auto recovered =
        DiskCatalog(nested_ledger, nested_disk, nested_index).MetadataBytes();
    const auto load = Clock::now();
    DiskCatalog nested(nested_ledger, nested_disk, nested_index, UINT64_MAX,
                       recovered + turn_tokens * sizeof(Token));
    std::cout << "nested_load,0," << nested.Size() << ',' << Milliseconds(load)
              << ",0\n";
    // Serving keeps the tokens only in the tries once tracked.
    nested_disk.ReleaseTokens();
    // RAM the recovered conversation holds: the ledger's metadata, which
    // includes the store's decoded manifests, and what the catalog counts.
    std::cout << "nested_metadata," << nested.Size() << ','
              << nested_ledger.Snapshot().bytes[static_cast<std::size_t>(
                     ResourceCategory::kMetadata)]
              << ',' << nested.MetadataBytes() << '\n';
    if (nested.MetadataBytes() > nested.MetadataAllowance())
      throw std::runtime_error("nested metadata exceeds its allowance");
    nested_publish(turns);
    {
      const auto before = nested_disk.PublicationStats();
      const auto count = nested.Size();
      std::size_t retired{};
      const auto start = Clock::now();
      nested.Track({turns}, [&](const DiskEviction&) { ++retired; });
      nested_disk.ReleaseTokens({turns});
      const auto elapsed = Milliseconds(start);
      const auto after = nested_disk.PublicationStats();
      if (!retired || !nested.Find({turns}))
        throw std::runtime_error("metadata eviction did not make room");
      std::cout << "track_metadata_evictions_" << retired << ",0," << count
                << ',' << elapsed << ','
                << after.fsync_calls - before.fsync_calls << '\n';
    }
    for (unsigned n = 0; n < 3; ++n) {
      const auto before = nested_disk.PublicationStats();
      const auto count = nested.Size();
      const auto start = Clock::now();
      if (!nested.EvictOne())
        throw std::runtime_error("nested eviction refused");
      const auto elapsed = Milliseconds(start);
      const auto after = nested_disk.PublicationStats();
      std::cout << "evict_nested," << n << ',' << count << ',' << elapsed << ','
                << after.fsync_calls - before.fsync_calls << '\n';
    }
    // The same conversation published from an empty store under the
    // allowance of a 1 GiB and a 2 GiB RAM budget: every publication, with the
    // passes the allowance starts once it binds.
    const std::size_t steady_turns = argc > 4 ? std::stoul(argv[4]) : 500;
    std::vector<Token> steady_conversation(steady_turns * turn_tokens);
    for (std::size_t n = 0; n < steady_conversation.size(); ++n)
      steady_conversation[n] = static_cast<Token>(n % 50000);
    std::cout << "steady,budget_gib,allowance_bytes,turns,passes,retired,"
                 "worst_ms,pass_median_ms,bound_mean_ms,total_ms,peak_ratio\n";
    for (const std::size_t gib : {1, 2}) {
      ResourceLedger steady_ledger{
          {std::size_t{1} << 36, std::size_t{1} << 35, 1 << 20, 1 << 24}};
      Directory steady_directory(directory.path);
      DiskStore steady_disk(steady_ledger, steady_directory.path, 1 << 30,
                            DiskTokenStorage::kSeparate);
      PrefixIndex steady_index(steady_ledger);
      const auto allowance = DiskMetadataAllowance(gib << 30);
      DiskCatalog steady(steady_ledger, steady_disk, steady_index, UINT64_MAX,
                         allowance);
      std::vector<double> passes;
      double worst{}, total{}, bound{};
      std::size_t retired_total{}, bound_turns{};
      double peak{};
      for (std::size_t n = 1; n <= steady_turns; ++n) {
        DiskManifest manifest;
        manifest.checkpoint = {n};
        manifest.lineage = {4};
        manifest.compatibility = digest;
        manifest.tokens.assign(steady_conversation.begin(),
                               steady_conversation.begin() + n * turn_tokens);
        manifest.components.push_back(
            {inventory[0],
             {{1}, n * turn_tokens},
             {},
             {},
             DiskPayload{Id(6, n), source.size(), DiskChecksum(source)}});
        const std::array<DiskWriteBuffer, 1> buffers{
            {{true, Id(6, n), source}}};
        steady_disk.Publish(Id(7, n), manifest, buffers);
        std::size_t retired{};
        const auto start = Clock::now();
        steady.Track({n}, [&](const DiskEviction&) { ++retired; });
        steady_disk.ReleaseTokens({n});
        const auto elapsed = Milliseconds(start);
        if (!steady.Find({n}))
          throw std::runtime_error("steady publication was not tracked");
        worst = std::max(worst, elapsed);
        total += elapsed;
        if (retired) {
          passes.push_back(elapsed);
          retired_total += retired;
        }
        if (!passes.empty()) {
          bound += elapsed;
          ++bound_turns;
        }
        peak = std::max(peak, static_cast<double>(steady.MetadataBytes()) /
                                  static_cast<double>(allowance));
      }
      std::ranges::sort(passes);
      std::cout << "steady," << gib << ',' << allowance << ',' << steady_turns
                << ',' << passes.size() << ',' << retired_total << ',' << worst
                << ',' << (passes.empty() ? 0.0 : passes[passes.size() / 2])
                << ',' << (bound_turns ? bound / bound_turns : 0.0) << ','
                << total << ',' << peak << '\n';
    }
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
