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
// process CPU time.
//
// fsync and syncfs only count their calls here (--wrap). They cost CPU as well
// as time: a filesystem commit runs partly in the caller, and syncfs flushes
// what every other process left dirty, so on a busy machine they cost many
// times what the store does and hide it.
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
#include <atomic>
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
std::atomic<unsigned> sync_calls{};
}
extern "C" int __wrap_fsync(int) {
  ++sync_calls;
  return 0;
}
extern "C" int __wrap_syncfs(int) {
  ++sync_calls;
  return 0;
}

namespace {

// 1024 chunks of 64 MiB per checkpoint: the shared pool is 64 GiB, and a tier
// holds that pool plus the victim's own 512 chunks, 96 GiB of apparent size.
constexpr unsigned kRefs = 1024;
constexpr std::uint64_t kChunkBytes = 64ULL << 20;
constexpr std::uint64_t kRowBytes = 4;
constexpr std::uint64_t kRowsPerChunk = kChunkBytes / kRowBytes;
constexpr unsigned kOrphans = 2000;
constexpr std::uint64_t kBudget = 512ULL << 30;
// Operations to repeat on each tier.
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

// An operation costs more on the tier of twice the size only when it exceeds
// the ratio and the difference: the ratio alone would fail on noise, because
// these operations take well under a millisecond.
constexpr double kGrowthRatio = 1.5;
constexpr double kGrowthMs = 0.25;

// cpu_ms is the process's CPU time; user_ms is the part spent in user space,
// which is the algorithm itself, and sys_ms the syscalls it makes.
struct Cost {
  double cpu_ms{};
  double wall_ms{};
  double user_ms{};
  double sys_ms{};
  unsigned syncs{};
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
  const unsigned syncs = sync_calls;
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
          Milliseconds(after.ru_stime) - Milliseconds(before.ru_stime),
          sync_calls - syncs};
}

// The middle cost of a repeat set whose passes do different work.
Cost Median(std::vector<Cost> costs) {
  std::ranges::sort(
      costs, [](const Cost& a, const Cost& b) { return a.cpu_ms < b.cpu_ms; });
  return costs[costs.size() / 2];
}

// The cheapest of repeats that do the same work: other load only adds cost.
Cost Cheapest(const std::vector<Cost>& costs) {
  return *std::ranges::min_element(costs, {}, &Cost::cpu_ms);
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

// Builds one tier into the holder. The root is registered the moment mkdtemp
// returns, so a fixture write that throws leaves the holder a root to remove.
void BuildTier(Tiers& holder, const fs::path& parent, unsigned checkpoints,
               unsigned refs) {
  auto pattern = (parent / "gufo-disk-perf-XXXXXX").string();
  const char* created = mkdtemp(pattern.data());
  if (!created)
    throw std::runtime_error("cannot create tier directory");
  holder.tiers.push_back(Tier{created, checkpoints, refs});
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

// Runs `once(open tier, n)`, which returns the Cost of one operation, on both
// tiers in turns, so load that comes and goes meets both, and fails when the
// operation costs more on the larger one.
template<class Open, class F>
void AssertFlat(const char* what, Open& small, Open& large, F&& once) {
  std::vector<Cost> small_costs, large_costs;
  for (unsigned n = 0; n < kRepeats; ++n) {
    small_costs.push_back(once(small, n));
    large_costs.push_back(once(large, n));
  }
  const auto low = Cheapest(small_costs), high = Cheapest(large_costs);
  Report(what, small.tier, low);
  Report(what, large.tier, high);
  if (high.cpu_ms > low.cpu_ms * kGrowthRatio &&
      high.cpu_ms > low.cpu_ms + kGrowthMs)
    Fail(large.tier, std::string(what) + ": doubling the tier raised " +
                         std::to_string(low.cpu_ms) + " ms of CPU to " +
                         std::to_string(high.cpu_ms) + " ms");
}

struct OpenStore {
  Tier& tier;
  ResourceLedger ledger = NewLedger();
  DiskStore store{ledger, tier.root, kBudget};
};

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

// A checkpoint with one payload of its own, published into `store`.
Cost PublishSmall(DiskStore& store, unsigned n, std::uint32_t component,
                  std::uint64_t base) {
  const std::array<std::uint8_t, 8> payload{};
  DiskManifest m;
  m.checkpoint = {base + n};
  m.lineage = {component};
  m.compatibility.fill(0x42);
  m.tokens = {7};
  m.components.push_back(
      {{{component}, 1, ComponentKind::kAppendRows, payload.size(), 1, 0},
       {{component}, 1},
       {{Id(base * 40 + n), payload.size(), DiskChecksum(payload)}},
       {},
       {}});
  const std::array<DiskWriteBuffer, 1> buffers{
      {{false, Id(base * 40 + n), payload}}};
  return Measure([&] { store.Publish(Id(base * 50 + n), m, buffers); });
}

// The claim index answers what a publication asks about its references and
// what a retirement asks about the files it leaves, so neither may depend on
// the size of the tier: a publication's latency is what a served request waits
// on. The checkpoints published here are the ones retired.
void PublishingAndRetiringIgnoreTheTier(Tier& small_tier, Tier& large_tier) {
  constexpr std::uint64_t kBase = 100'000;
  OpenStore small{small_tier}, large{large_tier};
  AssertFlat("publish", small, large, [&](OpenStore& open, unsigned n) {
    const auto before = open.store.Entries().size();
    const auto cost = PublishSmall(open.store, n, 2, kBase);
    assert(open.store.Entries().size() == before + 1);
    if (!cost.syncs)
      Fail(open.tier, "publish: nothing was made durable");
    AssertUnder("publish", open.tier, cost.cpu_ms, kPublishBudgetMs);
    return cost;
  });
  AssertFlat("retire small", small, large, [&](OpenStore& open, unsigned n) {
    bool retired = false;
    const auto cost =
        Measure([&] { retired = open.store.Retire(CheckpointId{kBase + n}); });
    if (!retired)
      Fail(open.tier, "retire: a published checkpoint's retirement failed");
    return cost;
  });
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
  const auto cost =
      Measure([&] { retired = store.Retire(CheckpointId{victim}); });
  if (!retired)
    Fail(tier, "retire: the victim's retirement failed");
  // The pool half stays: the other checkpoints still reference it.
  for (unsigned ref = 0; ref < tier.refs / 2; ++ref)
    assert(fs::exists(tier.root / "v2/chunks" / DiskFileName(PoolChunk(ref))));
  assert(!fs::exists(tier.root / "v2/chunks" /
                     DiskFileName(UniqueChunk(tier.refs / 2 - 1))));
  for (const auto& entry : store.Entries())
    assert(entry.Manifest().checkpoint != CheckpointId{victim});
  Report("retire", tier, cost);
  AssertUnder("retire", tier, cost.cpu_ms, kRetireBudgetMs);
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
  const auto cost = Cheapest(costs);
  Report("reclaim", tier, cost);
  // The sweep enumerates the directories, indexes every live id, and unlinks
  // kOrphans files: at a microsecond per file it cannot cost less.
  AssertOver("reclaim", tier, cost.cpu_ms, double{kOrphans} / 1000);
  AssertUnder("reclaim", tier, cost.cpu_ms, kReclaimBudgetMs);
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
  const auto cost = Median(costs);
  Report("evict", tier, cost);
  if (!cost.syncs)
    Fail(tier, "evict: the retirement was not made durable");
  AssertUnder("evict", tier, cost.cpu_ms, kEvictBudgetMs);
}

struct OpenCatalog {
  Tier& tier;
  ResourceLedger ledger = NewLedger();
  DiskStore store{ledger, tier.root, kBudget};
  PrefixIndex index{ledger};
  // Registers the geometries before the catalog recovers the tier.
  bool registered = Register(index);
  DiskCatalog catalog{ledger, store, index};

  static bool Register(PrefixIndex& index) {
    // The pool's own geometry, and the one chunk a tracked publication adds.
    constexpr std::array<ComponentDescriptor, 2> inventory{{
        {{1}, 1, ComponentKind::kAppendRows, kRowBytes, kRowsPerChunk, 0},
        {{5}, 1, ComponentKind::kAppendRows, 8, 1, 0},
    }};
    CompatibilityDigest digest{};
    digest[0] = 0x42;
    index.Register({1}, inventory, digest);
    return true;
  }
};

// A publication that fits its metadata allowance never ranks the catalog.
// Track records the checkpoint and marks every other record dirty so the
// newest byte clock reaches every file at the next flush. That sweep is linear
// but takes microseconds, far below kGrowthMs; a ranking or a pass over the
// references takes milliseconds.
void TrackingStaysCheap(Tier& small_tier, Tier& large_tier) {
  OpenCatalog small{small_tier}, large{large_tier};
  AssertFlat("track", small, large, [](OpenCatalog& open, unsigned n) {
    constexpr std::uint64_t kBase = 200'000;
    const auto tracked = open.catalog.Size();
    PublishSmall(open.store, n, 5, kBase);
    const auto cost = Measure([&] { open.catalog.Track({kBase + n}); });
    assert(open.catalog.Size() == tracked + 1);
    return cost;
  });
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
    PublishingAndRetiringIgnoreTheTier(small, large);
    RetiringStaysCheap(small);
    RetiringStaysCheap(large);
    // The victims of the measured tiers are gone; eviction ranks a tier
    // whose victim is still there. The deque keeps these references valid
    // across the builds that follow.
    build(500, kRefs);
    build(1000, kRefs);
    Tier& evict_small = holder.tiers[2];
    Tier& evict_large = holder.tiers[3];
    std::cout << "fixture cpu_ms=" << fixture_cpu << " wall_ms=" << fixture_wall
              << std::endl;
    ReclaimingStaysCheap(small);
    ReclaimingStaysCheap(large);
    EvictingRanksTheCatalog(evict_small);
    EvictingRanksTheCatalog(evict_large);
    TrackingStaysCheap(evict_small, evict_large);
    // Ranking is pairwise by design, so eviction is guarded by its budget, not
    // by its growth.
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  std::cout << "disk cache performance passed\n";
}
