// Disk-cache maintenance cost on a tier the size of a real cache.
//
// A long-running store recovers hundreds of checkpoints that reference hundreds
// of thousands of payload chunks, and every maintenance path below runs while
// the store's lock is held, so a path that scans the manifest set once per file
// stalls serving for minutes. The cost the code pays is entries x references,
// so the fixture models that rather than file count: one pool of chunk files
// that every checkpoint inherits, as a conversation's checkpoints inherit their
// prefix, and one pool of orphan files that no checkpoint references.
//
// The bytes are simulated. Payload files are created with ftruncate: their
// length is the tier's apparent size and the filesystem allocates no blocks for
// them, so a 96 GiB tier costs only its directory entries. Each measurement is
// process CPU time, which leaves out the fsyncs a real store also pays; the
// wall time beside it shows how much those add.
//
// Each measured path must also cost something: an assertion that a pass stays
// under a budget passes vacuously when the pass never runs, so every phase
// checks that it changed the store, and a printed floor holds when the work it
// claims to measure cannot be cheaper than the files it touches.

#include <fcntl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/runtime/cache/disk.hpp"
#include "src/runtime/cache/disk_catalog.hpp"
#include "src/runtime/cache/prefix_index.hpp"

using namespace gufo::cache;
namespace fs = std::filesystem;

namespace {

// 1024 chunks of 64 MiB per checkpoint: the shared pool is 64 GiB, and a tier
// holds that pool plus the victim's own 512 chunks, 96 GiB of apparent size.
constexpr unsigned kRefs = 1024;
constexpr std::uint64_t kChunkBytes = 64ULL << 20;
constexpr std::uint64_t kRowBytes = 4;
constexpr std::uint64_t kRowsPerChunk = kChunkBytes / kRowBytes;
constexpr unsigned kOrphans = 2000;
constexpr std::uint64_t kBudget = 512ULL << 30;
// The tracking test carries a tier a tenth of the size because a catalog
// flushes two fsyncs and a rename per dirty record at shutdown, which dwarfs
// the measurement.
// Publications, retirements and rankings to repeat; the median of the repeats
// is the reported cost, so one fsync spike cannot set it.
constexpr unsigned kRepeats = 7;
constexpr unsigned kEvictions = 4;

// Budgets for one operation, well above what the paths cost today. Before
// the claim index, retiring one checkpoint cost a pass over every live
// reference and reclaiming cost a store-wide rescan; the budgets sat an
// order under those walks. Retirement now costs the retired references and
// reclamation still sweeps the live ids once per pass, so the budgets stay
// as regression bounds.
constexpr double kRetireBudgetMs = 250;
constexpr double kReclaimBudgetMs = 600;
constexpr double kPublishBudgetMs = 1000;
constexpr double kEvictBudgetMs = 250;

// cpu_ms is the process's CPU time; user_ms is the part spent in user space,
// which is the algorithm itself, and sys_ms the syscalls it makes.
struct Cost {
  double cpu_ms{};
  double wall_ms{};
  double user_ms{};
  double sys_ms{};
};

double Seconds(const timespec& begin, const timespec& end) {
  return double(end.tv_sec - begin.tv_sec) +
         double(end.tv_nsec - begin.tv_nsec) / 1e9;
}

double Milliseconds(const timeval& time) {
  return double(time.tv_sec) * 1e3 + double(time.tv_usec) / 1e3;
}

template<class F>
Cost Measure(F&& call) {
  timespec cpu_begin{}, cpu_end{}, wall_begin{}, wall_end{};
  rusage before{}, after{};
  clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &cpu_begin);
  clock_gettime(CLOCK_MONOTONIC, &wall_begin);
  getrusage(RUSAGE_SELF, &before);
  call();
  clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &cpu_end);
  clock_gettime(CLOCK_MONOTONIC, &wall_end);
  getrusage(RUSAGE_SELF, &after);
  return {Seconds(cpu_begin, cpu_end) * 1e3,
          Seconds(wall_begin, wall_end) * 1e3,
          Milliseconds(after.ru_utime) - Milliseconds(before.ru_utime),
          Milliseconds(after.ru_stime) - Milliseconds(before.ru_stime)};
}

// The middle cost of a repeat set: fsync timing and a loaded host move single
// samples, not the median.
Cost Median(std::vector<Cost> costs) {
  std::ranges::sort(
      costs, [](const Cost& a, const Cost& b) { return a.cpu_ms < b.cpu_ms; });
  return costs[costs.size() / 2];
}

DiskFileId Id(std::uint64_t n) {
  DiskFileId id{};
  for (unsigned i = 0; i < 8; ++i)
    id[i] = (n >> (8 * i)) & 255;
  return id;
}

// Chunk ids belong to one class each, so a scan of the manifest set that stops
// at the first owner cannot hide behind a shared id.
DiskFileId PoolChunk(unsigned ref) {
  return Id(1'000'000 + ref);
}
DiskFileId UniqueChunk(unsigned ref) {
  return Id(2'000'000 + ref);
}
DiskFileId OrphanChunk(unsigned n) {
  return Id(3'000'000 + n);
}

DiskComponent AppendRows(std::span<const DiskFileId> files) {
  DiskComponent c{
      {{1}, 1, ComponentKind::kAppendRows, kRowBytes, kRowsPerChunk, 0},
      {{1}, files.size() * kRowsPerChunk},
      {},
      {},
      {}};
  for (const auto& file : files)
    c.chunks.push_back({file, kChunkBytes, 0});
  return c;
}

DiskManifest TierManifest(unsigned checkpoint,
                          std::span<const DiskFileId> files) {
  DiskManifest m;
  m.checkpoint = {checkpoint};
  m.lineage = {1};
  m.compatibility.fill(0x42);
  m.tokens.assign(16, 7);
  m.components.push_back(AppendRows(files));
  return m;
}

void WriteBytes(const fs::path& path, std::span<const std::uint8_t> bytes) {
  std::ofstream file(path, std::ios::binary);
  file.write(reinterpret_cast<const char*>(bytes.data()),
             static_cast<std::streamsize>(bytes.size()));
  file.flush();
  if (!file.good())
    throw std::runtime_error("fixture write failed: " + path.string());
}

// A file of `bytes` bytes with no blocks behind it.
void WriteSparse(const fs::path& path, std::uint64_t bytes) {
  const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
  if (fd < 0)
    throw std::runtime_error("fixture create failed: " + path.string());
  const bool sized = ::ftruncate(fd, static_cast<off_t>(bytes)) == 0;
  ::close(fd);
  if (!sized)
    throw std::runtime_error("fixture sizing failed: " + path.string());
}

std::uint64_t AllocatedBytes(const fs::path& directory) {
  std::uint64_t allocated{};
  for (const auto& entry : fs::directory_iterator(directory)) {
    struct stat st{};
    if (::stat(entry.path().c_str(), &st) == 0)
      allocated += static_cast<std::uint64_t>(st.st_blocks) * 512;
  }
  return allocated;
}

struct Tier {
  fs::path root;
  unsigned checkpoints{};
  unsigned refs{};
  Cost publish, retire, reclaim, track, evict;
  std::uint64_t payload_bytes() const {
    return std::uint64_t{refs} * kChunkBytes;
  }
};

// The checkpoint's own retirement victim: half its files belong to the shared
// pool and half are its own.
unsigned Victim(const Tier& tier) {
  return tier.checkpoints + 1;
}

// The victim's files, in manifest order: the first half are pool chunks the
// other checkpoints inherit, the second half its own.
std::vector<DiskFileId> VictimFiles(unsigned refs) {
  std::vector<DiskFileId> files;
  for (unsigned ref = 0; ref < refs / 2; ++ref)
    files.push_back(PoolChunk(ref));
  for (unsigned ref = 0; ref < refs / 2; ++ref)
    files.push_back(UniqueChunk(ref));
  return files;
}

// Tier roots, removed even when a phase fails. A deque, because phases hold
// Tier references while the evict tiers are appended later.
struct Tiers {
  std::deque<Tier> tiers;
  ~Tiers() { Cleanup(); }
  void Cleanup() noexcept {
    for (const auto& tier : tiers) {
      std::error_code error;
      fs::remove_all(tier.root, error);
      if (error)
        std::cerr << "cannot remove " << tier.root.string() << ": "
                  << error.message() << '\n';
    }
    tiers.clear();
  }
};

// A failed check aborts without unwinding, so every check routes through
// here: name the tier, remove the roots, abort.
Tiers* g_running{};
[[noreturn]] void Fail(Tier& tier, const std::string& message) {
  std::cerr << message << " (checkpoints=" << tier.checkpoints
            << ", root=" << tier.root.string() << ")\n";
  if (g_running)
    g_running->Cleanup();
  std::abort();
}
[[noreturn]] void Fail(const std::string& message) {
  if (g_running)
    g_running->Cleanup();
  std::cerr << message << '\n';
  std::abort();
}

// Builds one tier into the holder. The root is registered the moment mkdtemp
// returns, so a fixture write that throws leaves the holder a root to remove.
void BuildTier(Tiers& holder, const fs::path& parent, unsigned checkpoints,
               unsigned refs) {
  auto pattern = (parent / "gufo-disk-perf-XXXXXX").string();
  const char* created = mkdtemp(pattern.data());
  if (!created)
    throw std::runtime_error("cannot create tier directory");
  holder.tiers.push_back(Tier{created, checkpoints, refs, {}, {}, {}, {}, {}});
  Tier& tier = holder.tiers.back();
  {
    // A store over the empty directory writes the versioned layout.
    ResourceLedger ledger{
        {std::size_t{1} << 36, std::size_t{1} << 35, 1 << 20, 1 << 24}};
    DiskStore layout(ledger, tier.root, kBudget);
  }
  std::vector<DiskFileId> pool;
  for (unsigned ref = 0; ref < refs; ++ref)
    pool.push_back(PoolChunk(ref));
  const auto write = [&](unsigned checkpoint, std::span<const DiskFileId> files,
                         bool new_files) {
    const auto manifest = TierManifest(checkpoint, files);
    WriteBytes(tier.root / "v2/manifests" / DiskFileName(Id(checkpoint)),
               EncodeManifest(manifest));
    if (new_files)
      for (const auto& file : files)
        WriteSparse(tier.root / "v2/chunks" / DiskFileName(file), kChunkBytes);
  };
  for (const auto& file : pool)
    WriteSparse(tier.root / "v2/chunks" / DiskFileName(file), kChunkBytes);
  for (unsigned checkpoint = 1; checkpoint <= checkpoints; ++checkpoint)
    write(checkpoint, pool, false);
  // The victim's own files only: it shares the pool's first half, so a
  // retirement of it unlinks half its manifest and keeps the other half.
  std::vector<DiskFileId> own;
  for (unsigned ref = 0; ref < refs / 2; ++ref)
    own.push_back(UniqueChunk(ref));
  write(Victim(tier), VictimFiles(refs), false);
  for (const auto& file : own)
    WriteSparse(tier.root / "v2/chunks" / DiskFileName(file), kChunkBytes);
}

// Files the store charges but no manifest references.
void AddOrphans(const Tier& tier) {
  for (unsigned n = 0; n < kOrphans; ++n)
    WriteSparse(tier.root / "v2/chunks" / DiskFileName(OrphanChunk(n)),
                kChunkBytes);
}

ResourceLedger NewLedger() {
  return ResourceLedger{
      {std::size_t{1} << 36, std::size_t{1} << 35, 1 << 20, 1 << 24}};
}

void Report(const char* what, const Tier& tier, const Cost& cost) {
  std::cout << what << " checkpoints=" << tier.checkpoints
            << " refs=" << tier.refs << " cpu_ms=" << cost.cpu_ms
            << " user_ms=" << cost.user_ms << " sys_ms=" << cost.sys_ms
            << " wall_ms=" << cost.wall_ms << std::endl;
}

void AssertUnder(const char* what, Tier& tier, double measured, double budget) {
  if (measured > budget)
    Fail(tier, std::string(what) + ": " + std::to_string(measured) +
                   " ms of CPU over a budget of " + std::to_string(budget) +
                   " ms");
}

// The least CPU the work named by `what` can cost: at this many files to
// touch, a pass that costs less than a microsecond each did not touch them.
void AssertOver(const char* what, Tier& tier, double measured,
                double floor_ms) {
  if (measured < floor_ms)
    Fail(tier, std::string(what) + ": " + std::to_string(measured) +
                   " ms of CPU under a floor of " + std::to_string(floor_ms) +
                   " ms, so the work it claims to measure is missing");
}

// The point of the sparse payloads: the store charges what the files claim
// while the filesystem holds only their directory entries, so a tier of 96 GiB
// needs a few megabytes of blocks, not 96 GiB.
void SparseTierIsChargedWithoutUsingDisk(Tier& tier) {
  auto ledger = NewLedger();
  DiskStore store(ledger, tier.root, kBudget);
  assert(store.Entries().size() == tier.checkpoints + 1);
  const auto charged = store.Stats().managed_bytes;
  const auto allocated = AllocatedBytes(tier.root / "v2/chunks");
  std::cout << "tier checkpoints=" << tier.checkpoints << " refs=" << tier.refs
            << " charged_gib=" << double(charged) / (1 << 30)
            << " allocated_mib=" << double(allocated) / (1 << 20) << std::endl;
  assert(charged >= tier.payload_bytes() + tier.payload_bytes() / 2);
  // Sparse files hold no blocks; allow a percent for filesystem metadata.
  assert(allocated * 100 < charged);
}

// Every publication validates its references against every manifest in the
// store, so the cost grows with the manifest set. It must stay linear in it:
// a publication's latency is what a served request waits on. The median of
// kRepeats publications, each on its own manifest, is the reported cost.
void PublishingDoublesWithTheTier(Tier& tier) {
  auto ledger = NewLedger();
  DiskStore store(ledger, tier.root, kBudget);
  const auto entries_before = store.Entries().size();
  std::vector<Cost> costs;
  for (unsigned n = 0; n < kRepeats; ++n) {
    const std::array<std::uint8_t, 8> payload{};
    DiskManifest m;
    m.checkpoint = {100'000 + n};
    m.lineage = {2};
    m.compatibility.fill(0x42);
    m.tokens = {7};
    m.components.push_back(
        {{{2}, 1, ComponentKind::kAppendRows, payload.size(), 1, 0},
         {{2}, 1},
         {{Id(4'000'000 + n), payload.size(), DiskChecksum(payload)}},
         {},
         {}});
    const std::array<DiskWriteBuffer, 1> buffers{
        {{false, Id(4'000'000 + n), payload}}};
    costs.push_back(
        Measure([&] { store.Publish(Id(5'000'000 + n), m, buffers); }));
  }
  assert(store.Entries().size() == entries_before + kRepeats);
  tier.publish = Median(costs);
  Report("publish", tier, tier.publish);
  // Every publication writes and fsyncs a manifest: it cannot be free.
  AssertOver("publish", tier, tier.publish.cpu_ms, 0.1);
  AssertUnder("publish", tier, tier.publish.cpu_ms, kPublishBudgetMs);
}

// Retiring a checkpoint unlinks the files only it owns and keeps the shared
// ones: the owner counts say which, so the cost is the retired manifest's
// references, not the tier's. The retired checkpoint owns kRefs files; half
// are shared, and the surviving half must still be there afterwards.
void RetiringStaysCheap(Tier& tier) {
  auto ledger = NewLedger();
  DiskStore store(ledger, tier.root, kBudget);
  for (const auto& file : VictimFiles(tier.refs))
    assert(fs::exists(tier.root / "v2/chunks" / DiskFileName(file)));
  const auto victim = Victim(tier);
  bool retired = false;
  tier.retire = Measure([&] { retired = store.Retire(CheckpointId{victim}); });
  if (!retired)
    Fail(tier, "retire: the victim's retirement failed");
  // The pool half stays: the other checkpoints still reference it.
  for (unsigned ref = 0; ref < tier.refs / 2; ++ref)
    assert(fs::exists(tier.root / "v2/chunks" / DiskFileName(PoolChunk(ref))));
  assert(!fs::exists(tier.root / "v2/chunks" /
                     DiskFileName(UniqueChunk(tier.refs / 2 - 1))));
  for (const auto& entry : store.Entries())
    assert(entry.Manifest().checkpoint != CheckpointId{victim});
  Report("retire", tier, tier.retire);
  AssertUnder("retire", tier, tier.retire.cpu_ms, kRetireBudgetMs);
}

// Orphan reclamation sweeps every cached file. The live ids are indexed once,
// so the sweep costs files x log(references); asking every manifest per file is
// files x entries x references. Each round faces a fresh batch of orphans, so
// every measured pass unlinks kOrphans files, and the pass re-derives the
// managed charge by scanning: a round that left orphans behind would report
// their bytes and trip the assertion.
void ReclaimingStaysCheap(Tier& tier) {
  AddOrphans(tier);
  auto ledger = NewLedger();
  DiskStore store(ledger, tier.root, kBudget);
  // Charged at open: the pool, the manifests and this first batch.
  const auto with_orphans = store.Stats().managed_bytes;
  const auto without = with_orphans - std::uint64_t{kOrphans} * kChunkBytes;
  std::vector<Cost> costs;
  for (unsigned n = 0; n < kRepeats; ++n) {
    costs.push_back(Measure([&] {
      store.ReclaimOrphans();
      store.WaitForReclamation();
    }));
    assert(store.Stats().managed_bytes == without);
    if (n + 1 < kRepeats)
      AddOrphans(tier);
  }
  tier.reclaim = Median(costs);
  Report("reclaim", tier, tier.reclaim);
  // The sweep enumerates the directories, indexes every live id, and unlinks
  // kOrphans files: at a microsecond per file it cannot cost less.
  AssertOver("reclaim", tier, tier.reclaim.cpu_ms, double{kOrphans} / 1000);
  AssertUnder("reclaim", tier, tier.reclaim.cpu_ms, kReclaimBudgetMs);
}

// EvictOne ranks the catalog and retires the best-ranked record, the one
// holding the most unique bytes. Ranking is pairwise over records by design;
// what the branch fixed is what a payload asks about its other referencers:
// a reverse-index lookup, not a scan of the manifest set. The absolute budget
// is the guard - a per-file scan at this size costs seconds. The tier is
// fresh: the victim is alive, so the first eviction retires it and unlinks
// its own files while every pool chunk it shared survives in the hands of
// the other records.
void EvictingRanksTheCatalog(Tier& tier) {
  auto ledger = NewLedger();
  DiskStore store(ledger, tier.root, kBudget);
  PrefixIndex index(ledger);
  constexpr std::array<ComponentDescriptor, 1> inventory{{
      {{1}, 1, ComponentKind::kAppendRows, kRowBytes, kRowsPerChunk, 0},
  }};
  CompatibilityDigest digest{};
  digest[0] = 0x42;
  index.Register({1}, inventory, digest);
  DiskCatalog catalog(ledger, store, index);
  const auto tracked = catalog.Size();
  assert(tracked == store.Entries().size());
  std::vector<Cost> costs;
  std::vector<std::uint64_t> gone;
  for (unsigned n = 0; n < kEvictions; ++n) {
    DiskEviction eviction;
    costs.push_back(Measure([&] { eviction = catalog.EvictOne(); }));
    if (!eviction)
      Fail(tier, "evict: nothing to retire on pass " + std::to_string(n));
    gone.push_back(eviction.description->Manifest().checkpoint.value);
  }
  // The victim holds by far the most unique bytes, so the ranking puts it
  // first. None of the shared pool chunks may go with any retirement.
  if (gone.front() != Victim(tier))
    Fail(tier, "evict: the ranking did not retire the unique-bytes leader");
  std::ranges::sort(gone);
  if (std::ranges::adjacent_find(gone) != gone.end())
    Fail(tier, "evict: a retirement released the same checkpoint twice");
  if (catalog.Size() != tracked - kEvictions)
    Fail(tier, "evict: retired " + std::to_string(tracked - catalog.Size()) +
                   " records, expected " + std::to_string(kEvictions));
  for (unsigned ref = 0; ref < tier.refs; ++ref)
    if (!fs::exists(tier.root / "v2/chunks" / DiskFileName(PoolChunk(ref))))
      Fail(tier, "evict: a retirement unlinked a pool chunk still referenced");
  if (fs::exists(tier.root / "v2/chunks" /
                 DiskFileName(UniqueChunk(tier.refs / 2 - 1))))
    Fail(tier, "evict: the victim's own file survived its retirement");
  tier.evict = Median(costs);
  Report("evict", tier, tier.evict);
  // A ranking of the catalog plus a durable retirement, and the median pass
  // retires a checkpoint with no unique files: it cannot cost nothing.
  AssertOver("evict", tier, tier.evict.cpu_ms, 1.0);
  AssertUnder("evict", tier, tier.evict.cpu_ms, kEvictBudgetMs);
}

// A publication that fits its metadata allowance never ranks the catalog.
// Track records the checkpoint and marks every other record dirty so the
// newest byte clock reaches every file at the next flush: one linear sweep
// per tracking, which must not grow into a ranking or a reverse-index pass.
// The tier is a tenth the size because those dirty records each take two
// fsyncs and a rename when the catalog is destroyed.
void TrackingStaysCheap(Tier& tier) {
  auto ledger = NewLedger();
  DiskStore store(ledger, tier.root, kBudget);
  PrefixIndex index(ledger);
  // The pool's own geometry, and the one chunk the tracked publication adds.
  constexpr std::array<ComponentDescriptor, 2> inventory{{
      {{1}, 1, ComponentKind::kAppendRows, kRowBytes, kRowsPerChunk, 0},
      {{5}, 1, ComponentKind::kAppendRows, 8, 1, 0},
  }};
  CompatibilityDigest digest{};
  digest[0] = 0x42;
  index.Register({1}, inventory, digest);
  DiskCatalog catalog(ledger, store, index);
  const auto tracked = catalog.Size();
  assert(tracked == store.Entries().size());

  const auto track = [&](unsigned n) {
    const std::array<std::uint8_t, 8> payload{};
    DiskManifest m;
    m.checkpoint = {200'000 + n};
    m.lineage = {3};
    m.compatibility.fill(0x42);
    m.tokens = {7};
    m.components.push_back(
        {{{5}, 1, ComponentKind::kAppendRows, payload.size(), 1, 0},
         {{5}, 1},
         {{Id(6'000'000 + n), payload.size(), DiskChecksum(payload)}},
         {},
         {}});
    const std::array<DiskWriteBuffer, 1> buffers{
        {{false, Id(6'000'000 + n), payload}}};
    store.Publish(Id(7'000'000 + n), m, buffers);
    return Measure([&] { catalog.Track({200'000 + n}); });
  };
  // The first Track pays for the trie's growth; the median is the steady cost.
  std::vector<Cost> costs;
  for (unsigned n = 0; n < 5; ++n)
    costs.push_back(track(n));
  tier.track = Median(costs);
  assert(catalog.Size() == tracked + 5);
  Report("track", tier, tier.track);
}

}  // namespace

int main() {
  const fs::path parent = fs::current_path();
  // Roots a previous aborted run could not remove. The name, not the full
  // path, decides what goes: a directory containing this build could be
  // named for the test.
  for (const auto& entry : fs::directory_iterator(parent))
    if (entry.path().filename().string().rfind("gufo-disk-perf-", 0) == 0) {
      std::error_code error;
      fs::remove_all(entry.path(), error);
    }
  Tiers holder;
  g_running = &holder;
  double fixture_cpu{}, fixture_wall{};
  const auto build = [&](unsigned checkpoints, unsigned refs) {
    const auto cost =
        Measure([&] { BuildTier(holder, parent, checkpoints, refs); });
    fixture_cpu += cost.cpu_ms;
    fixture_wall += cost.wall_ms;
  };
  try {
    build(500, kRefs);
    build(1000, kRefs);
    Tier& small = holder.tiers[0];
    Tier& large = holder.tiers[1];
    SparseTierIsChargedWithoutUsingDisk(small);
    SparseTierIsChargedWithoutUsingDisk(large);
    PublishingDoublesWithTheTier(small);
    PublishingDoublesWithTheTier(large);
    RetiringStaysCheap(small);
    RetiringStaysCheap(large);
    // The victims of the measured tiers are gone; eviction ranks a tier
    // whose victim is still there. The deque keeps these references valid
    // across the builds that follow.
    build(500, kRefs);
    build(1000, kRefs);
    Tier& evict_small = holder.tiers[2];
    Tier& evict_large = holder.tiers[3];
    build(100, kRefs);
    build(200, kRefs);
    Tier& track_small = holder.tiers[4];
    Tier& track_large = holder.tiers[5];
    std::cout << "fixture cpu_ms=" << fixture_cpu << " wall_ms=" << fixture_wall
              << std::endl;
    ReclaimingStaysCheap(small);
    ReclaimingStaysCheap(large);
    EvictingRanksTheCatalog(evict_small);
    EvictingRanksTheCatalog(evict_large);
    TrackingStaysCheap(track_small);
    TrackingStaysCheap(track_large);
    // Publication validation is linear in the manifest set; a scan of the
    // manifest set per reference doubles twice. Ranking is pairwise by
    // design, so eviction is guarded by its budget, not by a ratio.
    const auto publish_ratio = large.publish.cpu_ms / small.publish.cpu_ms;
    std::cout << "publish ratio=" << publish_ratio << std::endl;
    if (large.publish.cpu_ms > small.publish.cpu_ms * 3)
      Fail("publish: doubling the tier cost " + std::to_string(publish_ratio) +
           "x");
    const auto track_ratio =
        track_large.track.cpu_ms / track_small.track.cpu_ms;
    std::cout << "track ratio=" << track_ratio << std::endl;
    if (track_large.track.cpu_ms > track_small.track.cpu_ms * 2 + 1)
      Fail("track: growing the catalog cost " + std::to_string(track_ratio) +
           "x");
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  std::cout << "disk cache performance passed\n";
}
