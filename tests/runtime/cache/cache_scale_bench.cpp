// Prompt cache costs by the number of entries. `index N...` times the prefix
// index over resident checkpoints; `ram N...` times a capture that evicts one
// of N resident checkpoints, at most 128; `disk N...` times what a serving
// thread waits for with N checkpoints on disk, in a directory under TMPDIR.
#include <algorithm>
#include <chrono>
#include <iostream>
#include <string>
#include <vector>

#include "src/runtime/cache/disk_catalog.hpp"
#include "src/runtime/cache/retention.hpp"
#include "tests/runtime/cache/prefix_index_fixture.hpp"
#include "tests/support/temporary_directory.hpp"

using namespace gufo::cache;
using namespace gufo::cache::testing;
namespace {
using Clock = std::chrono::steady_clock;
constexpr ResourceLimits kLimits{1ULL << 42, 1ULL << 42, 1ULL << 42,
                                 1ULL << 42};
// Checkpoint n: turn n % 20 of conversation n / 20. Each conversation starts
// with a system prompt every one shares; each turn adds 500 tokens.
constexpr std::size_t kTurns = 20, kTurnTokens = 500, kSystem = 2000;
std::vector<Token> Conversation(std::size_t n) {
  std::vector<Token> tokens;
  for (std::size_t i = 0; i < kSystem; ++i)
    tokens.push_back(static_cast<Token>(i));
  for (std::size_t i = 0; i < kTurns * kTurnTokens; ++i)
    tokens.push_back(static_cast<Token>((n * 7919 + i * 31) % 150000));
  return tokens;
}
std::size_t Rows(std::size_t n) {
  return kSystem + (n % kTurns + 1) * kTurnTokens;
}
template<class F>
void Report(const char* what, std::size_t entries, std::size_t samples, F run) {
  std::vector<double> times;
  for (std::size_t i = 0; i < samples; ++i) {
    const auto start = Clock::now();
    run(i);
    times.push_back(
        std::chrono::duration<double, std::micro>(Clock::now() - start)
            .count());
  }
  std::ranges::sort(times);
  std::cout << what << ',' << entries << ',' << samples << ','
            << times[times.size() / 2] << ',' << times.back() << '\n';
}
void Index(std::size_t entries) {
  ResourceLedger ledger{kLimits};
  PrefixIndex index{ledger};
  index.Register({1}, kIndexComponents);
  std::vector<std::shared_ptr<const Checkpoint>> checkpoints;
  const auto extra = std::min<std::size_t>(entries, 1000);
  for (std::size_t n = 0; n < entries + extra; ++n) {
    const auto tokens = Conversation(n / kTurns);
    checkpoints.push_back(
        IndexCheckpoint(ledger, std::span(tokens).first(Rows(n))));
  }
  std::vector<IndexEntryId> ids;
  for (std::size_t n = 0; n < entries; ++n)
    ids.push_back(index.Insert(checkpoints[n], ResidentComponents()));
  std::vector<std::vector<Token>> prompts;
  for (std::size_t i = 0; i < 16; ++i)
    prompts.push_back(Conversation(i * (entries / kTurns + 1) / 16));
  std::size_t found = 0;
  Report("index_lookup", entries, 1000, [&](std::size_t i) {
    const auto& prompt = prompts[i % prompts.size()];
    found += index.Lookup({{1}, prompt, InputIdentity(prompt.size())})
                 .candidates.size();
  });
  Report("index_common", entries, 1000, [&](std::size_t i) {
    const auto& prompt = prompts[i % prompts.size()];
    found +=
        index.CommonPrefixTokens({{1}, prompt, InputIdentity(prompt.size())});
  });
  std::vector<IndexEntryId> added;
  Report("index_insert", entries, extra, [&](std::size_t i) {
    added.push_back(
        index.Insert(checkpoints[entries + i], ResidentComponents()));
  });
  Report("index_erase", entries, extra,
         [&](std::size_t i) { index.Erase(added[i]); });
  if (!found)
    throw std::runtime_error("nothing found");
  std::cout << "index_metadata_bytes," << entries << ",1,"
            << index.MetadataBytes() << ",0\n";
}
void Ram(std::size_t entries) {
  ResourceLedger ledger{kLimits};
  PrefixIndex index{ledger};
  index.Register({1}, kIndexComponents);
  RetentionPolicy policy(ledger, index, nullptr, entries);
  constexpr std::size_t kSamples = 500;
  std::vector<std::vector<Token>> prompts;
  std::vector<std::shared_ptr<const Checkpoint>> checkpoints;
  for (std::size_t n = 0; n < entries + kSamples; ++n) {
    auto tokens = Conversation(n / kTurns);
    tokens.resize(Rows(n));
    checkpoints.push_back(IndexCheckpoint(ledger, tokens));
    prompts.push_back(std::move(tokens));
  }
  std::size_t admitted{};
  const auto admit = [&](std::size_t n) {
    RetentionRequest request;
    request.tokens = prompts[n];
    request.compatibility = {1};
    admitted += policy.Admit(request, [&] { return checkpoints[n]; });
  };
  for (std::size_t n = 0; n < entries; ++n)
    admit(n);
  Report("ram_admit_evict", entries, kSamples,
         [&](std::size_t i) { admit(entries + i); });
  if (admitted != entries + kSamples || policy.Size() != entries)
    throw std::runtime_error("captures refused");
}
DiskFileId File(unsigned tag, std::uint64_t n) {
  DiskFileId file{};
  file[0] = static_cast<std::uint8_t>(tag);
  for (unsigned i = 0; i < 8; ++i)
    file[1 + i] = static_cast<std::uint8_t>(n >> (i * 8));
  return file;
}
void Disk(std::size_t entries) {
  const TemporaryDirectory directory("gufo-cache-scale");
  ResourceLedger ledger{kLimits};
  DiskStore disk(ledger, directory.path(), 1ULL << 40,
                 DiskTokenStorage::kSeparate);
  PrefixIndex index(ledger);
  CompatibilityDigest digest{};
  digest[0] = 1;
  const std::array<ComponentDescriptor, 2> inventory{
      {{{1}, 1, ComponentKind::kAppendRows, 1, 500, 0},
       {{3}, 1, ComponentKind::kPrivateState, 0, 0, 32}}};
  index.Register({1}, inventory, digest);
  DiskCatalog catalog(ledger, disk, index);
  const std::vector<std::uint8_t> chunk(500), state(32);
  const auto publish = [&](std::size_t n) {
    const auto tokens = Conversation(n / kTurns);
    DiskManifest manifest;
    manifest.checkpoint = {n + 1};
    manifest.lineage = {n / kTurns + 1};
    manifest.compatibility = digest;
    manifest.tokens.assign(tokens.begin(),
                           tokens.begin() + static_cast<long>(Rows(n)));
    manifest.purpose =
        n % 3 ? CheckpointPurpose::kPrompt : CheckpointPurpose::kGenerated;
    DiskComponent rows{inventory[0], {{1}, Rows(n)}, {}, {}, {}};
    std::vector<DiskWriteBuffer> buffers;
    for (std::size_t i = 0; i < Rows(n) / 500; ++i) {
      rows.chunks.push_back(
          {File(1, n / kTurns * 100 + i), 500, DiskChecksum(chunk)});
      buffers.push_back({false, rows.chunks.back().file, chunk});
    }
    manifest.components.push_back(rows);
    manifest.components.push_back(
        {inventory[1],
         {{3}, Rows(n)},
         {},
         {},
         DiskPayload{File(2, n), 32, DiskChecksum(state)}});
    buffers.push_back({true, File(2, n), state});
    disk.Publish(File(3, n), manifest, buffers);
  };
  const auto track = [&](std::size_t n) {
    catalog.Track({n + 1});
    (void)index.Insert(Identity{1}, catalog.Find({n + 1}));
    disk.ReleaseTokens({n + 1});
  };
  for (std::size_t n = 0; n < entries; ++n) {
    publish(n);
    track(n);
  }
  std::vector<std::vector<Token>> prompts;
  for (std::size_t i = 0; i < 16; ++i)
    prompts.push_back(Conversation(i * (entries / kTurns) / 16));
  std::size_t found = 0;
  Report("disk_lookup", entries, 200, [&](std::size_t i) {
    const auto& prompt = prompts[i % prompts.size()];
    found += index.Lookup({{1}, prompt, InputIdentity(prompt.size())})
                 .candidates.size();
  });
  if (!found)
    throw std::runtime_error("nothing found");
  constexpr std::size_t kNew = 5;
  for (std::size_t i = 0; i < kNew; ++i)
    publish(entries + i);
  Report("disk_track", entries, kNew,
         [&](std::size_t i) { track(entries + i); });
  Report("disk_evict", entries, kNew, [&](std::size_t) {
    if (!catalog.EvictOne())
      throw std::runtime_error("eviction refused");
  });
}
}  // namespace
int main(int argc, char** argv) {
  try {
    if (argc < 3)
      return 2;
    std::cout << "phase,entries,samples,median_us,max_us\n";
    for (int i = 2; i < argc; ++i)
      (argv[1][0] == 'i'   ? Index
       : argv[1][0] == 'r' ? Ram
                           : Disk)(std::stoul(argv[i]));
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
