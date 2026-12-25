// GPU checks of demand-mapped state regions (src/runtime/hip/state_*) on the
// current device: segment growth, map-ahead, accounting, recycled-page zeroing
// and graph replay across growth.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "src/platform/os/pages.hpp"
#include "src/runtime/hip/remap_barrier_device.hpp"
#include "src/runtime/hip/state_memory.hpp"
#include "src/runtime/hip/state_page_pool.hpp"
#include "src/runtime/hip/state_region.hpp"
#include "src/runtime/hip/state_shared_page.hpp"
#include "src/runtime/mem/ledger.hpp"
#include "src/runtime/mem/lendable.hpp"
#include "src/runtime/mem/remap_barrier.hpp"

namespace {

using gufo::mem::kPageBytes;
using gufo::mem::PagePool;
using gufo::mem::Region;
using gufo::mem::RemapBarrier;
using gufo::mem::StateLedger;

void Check(hipError_t status, const char* what) {
  if (status != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(status));
    std::exit(1);
  }
}

__global__ void FillRows(std::uint32_t* data, std::size_t stride_words,
                         std::size_t row_words, std::size_t rows,
                         std::uint32_t salt) {
  const std::size_t segment = blockIdx.y;
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
       i < rows * row_words; i += gridDim.x * blockDim.x)
    data[segment * stride_words + i] =
        salt ^ static_cast<std::uint32_t>(segment * 1000003u + i);
}

// Checks read memory with a kernel, through the device's own translation
// of the address. A runtime copy can disagree with it after an address was
// mapped again (mem::RemapBarrier), and the model's kernels are what counts.
__global__ void CountMismatches(const std::uint32_t* data, std::size_t words,
                                std::uint32_t salt, std::uint32_t base,
                                bool constant, std::uint32_t* bad) {
  std::uint32_t local = 0;
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < words;
       i += gridDim.x * blockDim.x)
    local += data[i] !=
             (constant ? salt : salt ^ static_cast<std::uint32_t>(base + i));
  if (local)
    atomicAdd(bad, local);
}

std::uint32_t Mismatches(const void* data, std::size_t words,
                         std::uint32_t salt, std::size_t base, bool constant) {
  static std::uint32_t* bad = nullptr;
  if (bad == nullptr)
    Check(hipMalloc(&bad, sizeof(*bad)), "mismatch counter");
  Check(hipMemset(bad, 0, sizeof(*bad)), "clear counter");
  CountMismatches<<<64, 256>>>(static_cast<const std::uint32_t*>(data), words,
                               salt, static_cast<std::uint32_t>(base), constant,
                               bad);
  Check(hipDeviceSynchronize(), "check words");
  std::uint32_t count = 0;
  Check(hipMemcpy(&count, bad, sizeof(count), hipMemcpyDeviceToHost),
        "read counter");
  return count;
}

// Words [0, words) at `data` hold FillRows' pattern from `first_word` on.
bool WordsMatch(const void* data, std::size_t words, std::uint32_t salt,
                std::size_t first_word = 0) {
  return Mismatches(data, words, salt, first_word, false) == 0;
}

bool WordsAre(const void* data, std::size_t words, std::uint32_t value) {
  return Mismatches(data, words, value, 0, true) == 0;
}

bool RowsMatch(const Region& region, std::size_t rows, std::uint32_t salt) {
  const auto& shape = region.shape();
  const std::size_t stride = shape.segment_stride
                                 ? shape.segment_stride
                                 : shape.rows * shape.row_bytes;
  for (std::size_t s = 0; s < shape.segments; ++s)
    if (!WordsMatch(static_cast<std::uint8_t*>(region.data()) + s * stride,
                    rows * shape.row_bytes / 4, salt, s * 1000003u))
      return false;
  return true;
}

// A consumer on a non-blocking stream can write as soon as Create returns.
void EagerClearBeforeFirstWrite() {
  constexpr std::size_t bytes = 4096;
  hipStream_t writer = nullptr;
  Check(hipStreamCreateWithFlags(&writer, hipStreamNonBlocking), "writer");
  std::uint8_t* host = nullptr;
  Check(hipHostMalloc(&host, bytes, hipHostMallocDefault), "pinned sentinel");
  std::fill_n(host, bytes, 0x5a);

  std::string error;
  auto region = Region::Create({.row_bytes = bytes, .rows = 1}, &error);
  assert(region && !region->demand_mapped());
  Check(hipMemcpyAsync(region->data(), host, bytes, hipMemcpyHostToDevice,
                       writer),
        "first write");
  Check(hipStreamSynchronize(writer), "finish first write");
  Check(hipDeviceSynchronize(), "drain outstanding work");
  Check(hipMemcpy(host, region->data(), bytes, hipMemcpyDeviceToHost),
        "read sentinel");
  assert(std::all_of(host, host + bytes,
                     [](std::uint8_t value) { return value == 0x5a; }));

  Check(hipHostFree(host), "free sentinel");
  Check(hipStreamDestroy(writer), "destroy writer");
}

// Layer-major growth: every segment backs its first rows, odd strides share
// boundary pages, and the address never moves.
void Segments(bool demand) {
  const std::size_t row_bytes = 3 * 1024;  // pages do not divide rows
  const std::size_t rows = 5000;
  const std::size_t segments = 7;
  std::string error;
  auto region = Region::Create(
      {.row_bytes = row_bytes, .rows = rows, .segments = segments}, &error);
  assert(region && error.empty());
  assert(region->demand_mapped() == demand);
  void* const base = region->data();
  assert(region->bytes() == segments * rows * row_bytes);
  const std::size_t words = row_bytes / 4;
  for (const std::size_t backed :
       {std::size_t{1}, std::size_t{700}, std::size_t{2049}, rows}) {
    assert(region->Ensure(backed, &error));
    assert(region->backed_rows() >= backed);
    assert(region->data() == base);
    FillRows<<<dim3(64, segments), 256>>>(static_cast<std::uint32_t*>(base),
                                          rows * words, words, backed, 7);
    Check(hipDeviceSynchronize(), "fill");
    assert(RowsMatch(*region, backed, 7));
  }
  // Rows past the shape clamp instead of failing.
  assert(region->Ensure(rows * 4, &error));
  if (demand)
    assert(region->mapped_bytes() <= gufo::mem::RoundUpToPage(region->bytes()));
}

// The ledger promises the whole region at creation and moves bytes from
// outstanding to mapped as rows are backed; release returns everything.
void Accounting() {
  auto& ledger = StateLedger::Process();
  const auto before = ledger.Totals();
  std::string error;
  {
    auto region =
        Region::Create({.row_bytes = 4096, .rows = 4096}, &error);  // 16 MiB
    assert(region && region->demand_mapped());
    const auto promised = ledger.Totals();
    assert(promised.reserved_bytes == before.reserved_bytes + (16u << 20));
    assert(region->Ensure(512, &error));  // one page
    const auto mapped = ledger.Totals();
    assert(mapped.mapped_bytes == before.mapped_bytes + kPageBytes);
    // MemGetInfo subtracts what is promised but neither mapped nor pooled.
    std::size_t free_less = 0, total = 0, free_raw = 0;
    Check(gufo::mem::MemGetInfo(&free_less, &total), "info");
    Check(hipMemGetInfo(&free_raw, &total), "raw info");
    assert(free_less + mapped.outstanding_bytes >= free_raw - (64u << 20));
  }
  const auto after = ledger.Totals();
  assert(after.reserved_bytes == before.reserved_bytes);
  assert(after.mapped_bytes == before.mapped_bytes);
}

// A session's account charges its regions' pages under a promise cap:
// writes past it fail, map-ahead stops at the need, trimming unmaps the
// pages rows no longer use and keeps the rows that remain readable.
void SharedAccount() {
  using gufo::mem::StateAccount;
  auto& ledger = StateLedger::Process();
  const auto charged_before = ledger.ChargedBytes();
  std::string error;
  {
    auto account = std::make_shared<StateAccount>(/*margin_tokens=*/0);
    // Two segments of 8 MiB, rows of 2 KiB: 1,024 rows per page.
    auto region = Region::Create(
        {.row_bytes = 2048, .rows = 4096, .segments = 2}, &error, account);
    assert(region && region->demand_mapped());
    assert(account->full_bytes() == 8 * kPageBytes);
    ledger.SetPromiseCap(charged_before + 4 * kPageBytes);
    assert(account->Claim(2048));  // two pages per segment
    assert(account->charged_bytes() == 4 * kPageBytes);
    // Map-ahead stops at the need.
    region->MapAhead(4096);
    PagePool::ForDevice(0)->Drain();
    if (!gufo::platform::CanMapPagesBesideLaunches())
      assert(region->backed_rows() == 0 && region->Ensure(2048, &error));
    assert(region->backed_rows() == 2048);
    // A write past the cap fails and maps nothing more.
    assert(!region->Ensure(3000, &error));
    assert(region->mapped_bytes() == 4 * kPageBytes);
    const std::size_t words = 2048 / 4;
    FillRows<<<dim3(64, 2), 256>>>(static_cast<std::uint32_t*>(region->data()),
                                   4096 * words, words, 2048, 11);
    Check(hipDeviceSynchronize(), "fill");
    // Trim to 1,024 rows: one page per segment returns, the rows stay.
    assert(account->TrimTo(1024) == 2 * kPageBytes);
    assert(region->mapped_bytes() == 2 * kPageBytes);
    assert(region->backed_rows() == 1024);
    assert(account->charged_bytes() == 2 * kPageBytes);
    assert(RowsMatch(*region, 1024, 11));
    // Growing again maps zeroed pages.
    assert(account->Claim(2048));
    assert(region->Ensure(2048, &error));
    // The addresses lost their pages a moment ago: the new pages are
    // reachable, and cleared, only after the remap barrier Ensure() ran.
    assert(WordsAre(static_cast<std::uint8_t*>(region->data()) + 1024 * 2048,
                    1024 * words, 0));
    // The rows before them are still the region's own.
    assert(RowsMatch(*region, 1024, 11));
    ledger.SetPromiseCap(0);
  }
  assert(ledger.ChargedBytes() == charged_before);
}

// A remap barrier that cannot flush the device's translations fails what
// needed it: growing a region over addresses that lost their pages, and
// creating one where another gave its addresses back. Nothing of the failed
// growth stays mapped, so the next call maps and settles it again.
void FailedBarrier() {
  auto& ledger = StateLedger::Process();
  const auto reserved_before = ledger.Totals().reserved_bytes;
  std::string error;
  const std::size_t row_bytes = 4096, rows = 4 * kPageBytes / row_bytes;
  const std::size_t words = row_bytes / 4;
  auto region = Region::Create({.row_bytes = row_bytes, .rows = rows}, &error);
  assert(region && region->Ensure(rows, &error));
  FillRows<<<dim3(64, 1), 256>>>(static_cast<std::uint32_t*>(region->data()),
                                 rows * words, words, rows, 21);
  Check(hipDeviceSynchronize(), "fill");
  // A region gives back addresses that had a page, and the upper half of
  // this one its pages: both are dirty, with no barrier since.
  {
    auto gone = Region::Create({.row_bytes = row_bytes, .rows = 16}, &error);
    assert(gone && gone->Ensure(16, &error));
  }
  region->TrimTo(rows / 2);
  assert(region->mapped_bytes() == 2 * kPageBytes);
  RemapBarrier::SetTranslationFlush(+[]() noexcept { return false; });
  const auto before = RemapBarrier::Stats();
  assert(!region->Ensure(rows, &error));
  assert(error.find("remap barrier") != std::string::npos);
  assert(region->backed_rows() == rows / 2);
  assert(region->mapped_bytes() == 2 * kPageBytes);
  // The failed region leaves the ledger as it was.
  const auto reserved = ledger.Totals().reserved_bytes;
  assert(!Region::Create({.row_bytes = row_bytes, .rows = 16}, &error));
  assert(error.find("remap barrier") != std::string::npos);
  assert(ledger.Totals().reserved_bytes == reserved);
  assert(RemapBarrier::Stats().unflushed >= before.unflushed + 2);
  // With the flush back, both work; the new rows are zero, the kept ones the
  // region's own.
  gufo::mem::InstallRemapBarrierDevice();
  assert(region->Ensure(rows, &error));
  assert(WordsAre(
      static_cast<std::uint8_t*>(region->data()) + rows / 2 * row_bytes,
      rows / 2 * words, 0));
  assert(RowsMatch(*region, rows / 2, 21));
  assert(Region::Create({.row_bytes = row_bytes, .rows = 16}, &error));
  region.reset();
  assert(ledger.Totals().reserved_bytes == reserved_before);
}

// Regions a and b over three pages: a holds rows with `salt`, b maps a's
// pages, as a restore does, and then rewinds into page 1, which queues a
// copy of the page whose first 100 rows b keeps.
struct RewoundPair {
  std::shared_ptr<Region> a, b;
  std::vector<std::shared_ptr<gufo::mem::ParkedPage>> parked;
  static constexpr std::size_t kRowBytes = 1024;
  static constexpr std::size_t kRowsPerPage = kPageBytes / kRowBytes;
  static constexpr std::size_t kRows = 3 * kRowsPerPage;
};

// The pair before b's rewind.
RewoundPair Restored(gufo::mem::PagePark& park, std::uint32_t salt) {
  RewoundPair pair;
  constexpr auto row_bytes = RewoundPair::kRowBytes;
  constexpr auto rows = RewoundPair::kRows;
  std::string error;
  pair.a = Region::Create({.row_bytes = row_bytes, .rows = rows}, &error);
  pair.b = Region::Create({.row_bytes = row_bytes, .rows = rows}, &error);
  assert(pair.a && pair.b && pair.a->Ensure(rows, &error));
  FillRows<<<dim3(64, 1), 256>>>(static_cast<std::uint32_t*>(pair.a->data()), 0,
                                 row_bytes / 4, rows, salt);
  Check(hipDeviceSynchronize(), "fill a");
  std::vector<std::shared_ptr<gufo::mem::SharedPage>> plan(3);
  for (std::size_t p = 0; p < 3; ++p) {
    pair.parked.push_back(park.Park(pair.a->Share(p, (p + 1) * kPageBytes)));
    plan[p] = pair.parked.back()->page();
  }
  (void)pair.b->Restore(plan, rows);
  assert(pair.b->SettleRemaps(&error) && pair.b->shared_pages() == 3);
  return pair;
}

// b's rewind into page 1.
bool Rewind(const RewoundPair& pair, std::string* error) {
  const std::size_t rewind = RewoundPair::kRowsPerPage + 100;
  return pair.b->PrepareWrite(rewind, 2 * RewoundPair::kRowsPerPage, rewind,
                              error);
}

RewoundPair Rewound(gufo::mem::PagePark& park, std::uint32_t salt) {
  auto pair = Restored(park, salt);
  std::string error;
  assert(Rewind(pair, &error));
  return pair;
}

// b's page 1 holds its first 100 rows, copied from a's.
bool KeptRowsMatch(const RewoundPair& pair, std::uint32_t salt) {
  const auto* page1 = static_cast<std::uint8_t*>(pair.b->data()) + kPageBytes;
  return WordsMatch(page1, 100 * RewoundPair::kRowBytes / 4, salt,
                    kPageBytes / 4);
}

// The copies one region queued survive a failed barrier in another
// region's SettleRemaps(): the pool serves every region of the device, and
// the next barrier that succeeds runs them.
void SharedCopiesSurviveFailedBarrier() {
  auto park = gufo::mem::PagePark::ForDevice(0);
  if (!park)
    return;
  std::string error;
  const auto pair = Rewound(*park, 0xbbu);
  // a's call meets a failing flush and runs nothing.
  RemapBarrier::SetTranslationFlush(+[]() noexcept { return false; });
  assert(!pair.a->SettleRemaps(&error));
  gufo::mem::InstallRemapBarrierDevice();
  // b's own call still finds its copy.
  assert(pair.b->SettleRemaps(&error));
  assert(KeptRowsMatch(pair, 0xbbu));
}

// The flush of TrimDuringSettle(): its first call on the settling thread
// lets the other thread trim and waits up to 2 s for the trim to end, and
// notes whether it did. Every call flushes when `flush_works`, else fails.
std::atomic<bool> flush_entered, trim_started, trim_done, trim_seen,
    flush_works;
std::thread::id settling_thread;

void WaitFor(const std::atomic<bool>& flag, std::chrono::milliseconds limit) {
  const auto end = std::chrono::steady_clock::now() + limit;
  while (!flag.load() && std::chrono::steady_clock::now() < end)
    std::this_thread::yield();
}

bool FlushAfterTrim() noexcept {
  if (std::this_thread::get_id() == settling_thread &&
      !flush_entered.exchange(true)) {
    WaitFor(trim_started, std::chrono::seconds(5));
    WaitFor(trim_done, std::chrono::seconds(2));
    trim_seen.store(trim_done.load());
  }
  return flush_works.load() && gufo::mem::FlushTranslations();
}

// a's SettleRemaps() takes b's copy into its page 1, and while its barrier
// runs, another thread trims b to `rows`; the barrier then flushes or fails
// (`flush`). Returns whether the trim ended while a's call ran.
bool TrimDuringSettle(const RewoundPair& pair, std::size_t rows, bool flush) {
  for (auto* flag : {&flush_entered, &trim_started, &trim_done, &trim_seen})
    flag->store(false);
  flush_works.store(flush);
  settling_thread = std::this_thread::get_id();
  std::string error;
  RemapBarrier::SetTranslationFlush(&FlushAfterTrim);
  std::thread trimmer([&] {
    Check(hipSetDevice(0), "trim device");
    WaitFor(flush_entered, std::chrono::seconds(5));
    trim_started.store(true);
    pair.b->TrimTo(rows);
    trim_done.store(true);
  });
  assert(pair.a->SettleRemaps(&error) == flush);
  trimmer.join();
  gufo::mem::InstallRemapBarrierDevice();
  assert(flush_entered.load() && pair.b->backed_rows() == rows);
  return trim_seen.load();
}

// A region that unmaps a page while another thread's SettleRemaps() holds
// the copy queued into it does not wait for that call. The call drops the
// copy: a barrier that fails queues it no more, one that succeeds launches
// it into no address that lost its page. A copy into a page the trim keeps
// runs at the next barrier.
void UnmapCancelsSettlingCopies() {
  auto park = gufo::mem::PagePark::ForDevice(0);
  if (!park)
    return;
  const auto pool = PagePool::ForDevice(0);
  constexpr auto rows_per_page = RewoundPair::kRowsPerPage;
  std::string error;
  for (const bool flush : {false, true}) {
    // Trims pages 1 and 2.
    const std::uint32_t salt = flush ? 0xcdu : 0xccu;
    const auto pair = Rewound(*park, salt);
    assert(pool->Stats().fixups == 1);
    assert(TrimDuringSettle(pair, rows_per_page, flush));
    const auto stats = pool->Stats();
    assert(stats.fixups == 0 && stats.aliases == (flush ? 0 : 1));
    assert(pair.a->SettleRemaps(&error) && pool->Stats().aliases == 0);
    assert(WordsMatch(pair.b->data(),
                      rows_per_page * RewoundPair::kRowBytes / 4, salt));
    assert(RowsMatch(*pair.a, RewoundPair::kRows, salt));
  }
  // Trims page 2 alone: the copy into page 1 runs at the next barrier.
  const auto pair = Rewound(*park, 0xddu);
  assert(TrimDuringSettle(pair, 2 * rows_per_page, false));
  assert(pool->Stats().fixups == 1);
  assert(pair.b->SettleRemaps(&error));
  assert(pool->Stats().fixups == 0 && KeptRowsMatch(pair, 0xddu));
}

// A copy dropped before its barrier leaves its alias mapped and its source
// page held. A barrier another caller runs directly, as Region::Create()
// does, answers the remaps but unmaps no alias: the next SettleRemaps()
// still does and lets the page go. A copy after it runs as before.
void DroppedCopyAfterDirectBarrier() {
  auto park = gufo::mem::PagePark::ForDevice(0);
  if (!park)
    return;
  const auto pool = PagePool::ForDevice(0);
  std::string error;
  {
    const auto pair = Rewound(*park, 0xeeu);
    auto stats = pool->Stats();
    assert(stats.fixups == 1 && stats.aliases == 1 && stats.held_sources == 0);
    pair.b->TrimTo(RewoundPair::kRowsPerPage);
    stats = pool->Stats();
    assert(stats.fixups == 0 && stats.aliases == 1 && stats.held_sources == 1);
    // The dropped copy's source: page 1, which a and the park hold too.
    const auto users = pair.parked[1]->page().use_count();
    assert(RemapBarrier::Settle() && !RemapBarrier::Pending());
    assert(pair.b->SettleRemaps(&error));
    stats = pool->Stats();
    assert(stats.aliases == 0 && stats.held_sources == 0);
    assert(pair.parked[1]->page().use_count() == users - 1);
  }
  const auto pair = Rewound(*park, 0xefu);
  assert(pair.b->SettleRemaps(&error) && KeptRowsMatch(pair, 0xefu));
  assert(pool->Stats().aliases == 0);
  // An alias given back unqueued, as by a ReplaceRun() that gave up.
  auto alias = pool->AliasForCopy(pair.parked[0]->page()->handle());
  assert(alias);
  alias.Return(pair.parked[0]->page());
  assert(pool->Stats().aliases == 1 && pool->Stats().held_sources == 1);
  // It goes without a barrier.
  const auto settles = RemapBarrier::Stats().settles;
  RemapBarrier::Hold();
  pool->UnmapDoneAliases();
  RemapBarrier::Release();
  assert(pool->Stats().aliases == 0 && pool->Stats().held_sources == 0);
  assert(RemapBarrier::Stats().settles == settles);
  // One that goes out of scope, with no page to hold, counts the same.
  alias = pool->AliasForCopy(pair.parked[0]->page()->handle());
  assert(alias);
  alias = {};
  assert(pool->Stats().aliases == 1 && pool->Stats().held_sources == 0);
  assert(RemapBarrier::Settle() && pair.b->SettleRemaps(&error));
  assert(pool->Stats().aliases == 0);
  // A done alias goes even when the barrier fails: the device never read
  // it.
  {
    const auto failing = Rewound(*park, 0xf5u);
    failing.b->TrimTo(RewoundPair::kRowsPerPage);
    RemapBarrier::SetTranslationFlush(+[]() noexcept { return false; });
    const bool settled = failing.b->SettleRemaps(&error);
    gufo::mem::InstallRemapBarrierDevice();
    assert(!settled && pool->Stats().aliases == 0 &&
           pool->Stats().held_sources == 0);
    assert(failing.b->SettleRemaps(&error));
  }
}

// An alias a ReplaceRun() holds before it queued its copy stays mapped
// through every SettleRemaps(), after a barrier run directly too: its copy
// reads it later. The alias of a copy that ran goes meanwhile, and the held
// one once it came back.
void UnqueuedAliasStaysMapped() {
  auto park = gufo::mem::PagePark::ForDevice(0);
  if (!park)
    return;
  const auto pool = PagePool::ForDevice(0);
  std::string error;
  const auto pair = Rewound(*park, 0xf1u);
  auto alias = pool->AliasForCopy(pair.parked[0]->page()->handle());
  assert(alias && pool->Stats().aliases == 2);
  // b's copy runs and its alias goes; the held one stays.
  assert(pair.b->SettleRemaps(&error) && KeptRowsMatch(pair, 0xf1u));
  auto stats = pool->Stats();
  assert(stats.fixups == 0 && stats.aliases == 1 && stats.held_sources == 0);
  assert(RemapBarrier::Settle() && pair.a->SettleRemaps(&error));
  assert(pool->Stats().aliases == 1);
  // The held alias still reaches its page: a's rows in page 0.
  assert(WordsMatch(alias.data(), kPageBytes / 4, 0xf1u));
  alias.Return(pair.parked[0]->page());
  assert(pair.a->SettleRemaps(&error));
  stats = pool->Stats();
  assert(stats.aliases == 0 && stats.held_sources == 0);
}

// A rewind that finds every scratch alias held waits for one: another
// thread gives one back meanwhile. With all of them held for longer, it
// fails after PagePool::kAliasWait, and takes none for good.
void FullScratch() {
  auto park = gufo::mem::PagePark::ForDevice(0);
  if (!park)
    return;
  const auto pool = PagePool::ForDevice(0);
  std::string error;
  const auto pair = Restored(*park, 0xf3u);
  const auto handle = pair.parked[0]->page()->handle();
  std::vector<PagePool::CopySource> held;
  std::atomic<bool> holding{false}, given_back{false};
  std::thread holder([&] {
    Check(hipSetDevice(0), "holder device");
    for (std::size_t i = 0; i < PagePool::kScratchPages; ++i) {
      held.push_back(pool->AliasForCopy(handle));
      assert(held.back());
    }
    holding.store(true);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    given_back.store(true);
    held.pop_back();
  });
  while (!holding.load())
    std::this_thread::yield();
  assert(Rewind(pair, &error) && given_back.load());
  holder.join();
  assert(pair.b->SettleRemaps(&error) && KeptRowsMatch(pair, 0xf3u));
  // This thread holds them all now: nobody gives one back.
  const auto again = Restored(*park, 0xf4u);
  held.push_back(pool->AliasForCopy(handle));
  assert(held.back() && pool->Stats().aliases == PagePool::kScratchPages);
  const auto start = std::chrono::steady_clock::now();
  assert(!Rewind(again, &error) &&
         error.find("not settled") != std::string::npos);
  assert(std::chrono::steady_clock::now() - start >= PagePool::kAliasWait);
  assert(pool->Stats().aliases == PagePool::kScratchPages);
  held.clear();
  assert(Rewind(again, &error) && again.b->SettleRemaps(&error) &&
         KeptRowsMatch(again, 0xf4u));
  assert(pool->Stats().aliases == 0);
}

// SettleRemaps() ends this thread's holds also when it runs no barrier, as
// when another thread's barrier answered the remaps they came with: other
// threads' device work goes on at once.
void SettleEndsHolds() {
  const auto pool = PagePool::ForDevice(0);
  assert(pool->SettleRemaps());
  const auto settles = RemapBarrier::Stats().settles;
  RemapBarrier::Hold();
  RemapBarrier::Hold();
  assert(pool->SettleRemaps() && RemapBarrier::Stats().settles == settles);
  const auto start = std::chrono::steady_clock::now();
  std::thread([] { const gufo::mem::DeviceWorkScope work; }).join();
  assert(std::chrono::steady_clock::now() - start <
         RemapBarrier::kHoldLimit / 2);
}

// The pool thread maps ahead; a writer then finds its rows backed. Where
// pages can't be mapped beside launches, the writer maps them itself.
void MapAhead() {
  std::string error;
  auto region = Region::Create(
      {.row_bytes = 2048, .rows = 1 << 16, .segments = 4}, &error);
  assert(region && region->demand_mapped());
  assert(region->Ensure(16, &error));
  region->MapAhead(40000);
  auto pool = PagePool::ForDevice(0);
  pool->Drain();
  assert((region->backed_rows() >= 40000) ==
         gufo::platform::CanMapPagesBesideLaunches());
  assert(region->Ensure(40000, &error));
}

// Pages recycled from a released region come back zeroed, as new ones do;
// so does memory a whole allocation reuses.
void Recycled(bool through_driver) {
  std::string error;
  const std::size_t rows = 8 * kPageBytes / 4096;
  {
    auto dirty = Region::Create({.row_bytes = 4096, .rows = rows}, &error);
    assert(dirty && dirty->Ensure(rows, &error));
    Check(hipMemset(dirty->data(), 0xff, dirty->bytes()), "dirty");
    Check(hipDeviceSynchronize(), "dirty sync");
  }
  if (through_driver) {
    // Nothing is promised any more: the pool gives its pages back to the
    // driver, which may hand out the same ones again.
    const auto pool = PagePool::ForDevice(0);
    const auto until =
        std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (pool->Stats().free_pages != 0 &&
           std::chrono::steady_clock::now() < until)
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    assert(pool->Stats().free_pages == 0);
  }
  auto clean = Region::Create({.row_bytes = 4096, .rows = rows}, &error);
  assert(clean && clean->Ensure(rows, &error));
  std::vector<std::uint8_t> host(clean->bytes());
  Check(
      hipMemcpy(host.data(), clean->data(), host.size(), hipMemcpyDeviceToHost),
      "read clean");
  for (const auto byte : host)
    assert(byte == 0);
}

// A graph captured before growth replays over rows mapped after it.
void GraphAcrossGrowth() {
  std::string error;
  const std::size_t rows = 1 << 15, row_bytes = 1024;
  auto region = Region::Create({.row_bytes = row_bytes, .rows = rows}, &error);
  assert(region && region->Ensure(64, &error));
  hipStream_t stream{};
  Check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "stream");
  auto* data = static_cast<std::uint32_t*>(region->data());
  hipGraph_t graph{};
  hipGraphExec_t exec{};
  Check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal),
        "capture");
  // The pool thread maps while this thread captures.
  region->MapAhead(rows);
  FillRows<<<dim3(64, 1), 256, 0, stream>>>(data, 0, row_bytes / 4, rows, 3);
  Check(hipStreamEndCapture(stream, &graph), "end capture");
  Check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");
  assert(region->Ensure(rows, &error));
  Check(hipGraphLaunch(exec, stream), "launch");
  Check(hipStreamSynchronize(stream), "replay");
  assert(RowsMatch(*region, rows, 3));
  (void)hipGraphExecDestroy(exec);
  (void)hipGraphDestroy(graph);
  (void)hipStreamDestroy(stream);
}

__global__ void CheckWords(const std::uint32_t* data, std::size_t words,
                           std::uint32_t salt, unsigned* bad) {
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < words;
       i += gridDim.x * blockDim.x)
    if (data[i] != (salt ^ static_cast<std::uint32_t>(i)))
      atomicAdd(bad, 1u);
}

// RAM-cache pages: one pointer for the CPU and the GPU; a lent page maps
// into a session (cleared first) and returns to its slot when the session
// ends; the ledger follows every move.
void Lending() {
  auto pool = PagePool::ForDevice(0);
  if (!pool->exportable()) {
    std::puts("mem_region_test: pages not exportable; lending skipped");
    return;
  }
  // Last case: stop the pool thread so it never borrows on its own (it does
  // below the free floor) and pages move only through this test's calls.
  pool->Stop();
  constexpr std::size_t kPages = 16;
  // Lenders get pages from free 2 MiB blocks above the free floor, else by
  // reclaim above the background floor of MemAvailable: a host below both
  // lends nothing, by design.
  if (!gufo::mem::CanCreatePagesWithoutReclaim(kPages * kPageBytes) &&
      gufo::mem::HostAvailableBytes() <
          gufo::mem::HostFloorBytes() + kPages * kPageBytes) {
    std::puts("mem_region_test: host below its floors; lending skipped");
    return;
  }
  auto& ledger = StateLedger::Process();
  const auto before = ledger.Totals();
  auto range = gufo::mem::CreateLendableRange(kPages * kPageBytes - 1);
  assert(range && range->bytes() == kPages * kPageBytes);
  assert(range->page_bytes() == kPageBytes);
  assert(range->Commit(0, kPages, true));
  assert(ledger.Totals().lendable_bytes ==
         before.lendable_bytes + kPages * kPageBytes);
  // CPU writes, GPU reads through the same pointer, and back.
  auto* words = reinterpret_cast<std::uint32_t*>(range->data());
  const std::size_t count = range->bytes() / 4;
  for (std::size_t i = 0; i < count; ++i)
    words[i] = 0x5a5a5a5au ^ static_cast<std::uint32_t>(i);
  unsigned* bad = nullptr;
  Check(hipMalloc(&bad, sizeof(unsigned)), "bad");
  Check(hipMemset(bad, 0, sizeof(unsigned)), "bad clear");
  CheckWords<<<256, 256>>>(words, count, 0x5a5a5a5au, bad);
  unsigned mismatches = 1;
  Check(hipMemcpy(&mismatches, bad, sizeof(unsigned), hipMemcpyDeviceToHost),
        "cpu to gpu");
  assert(mismatches == 0);
  FillRows<<<dim3(64, 1), 256>>>(words, 0, count, 1, 0x1234u);
  Check(hipDeviceSynchronize(), "gpu fill");
  for (std::size_t i = 0; i < count; ++i)
    assert(words[i] == (0x1234u ^ static_cast<std::uint32_t>(i)));
  // Lend the top two pages; nothing is lent without an owner.
  std::vector<std::size_t> restored;
  assert(pool->Borrow(2) == 0);
  range->SetOwner(
      [](std::size_t pages, std::vector<std::size_t>& out) {
        for (std::size_t p = kPages; p-- > 0 && out.size() < pages;)
          out.push_back(p);
        return out.size();
      },
      [&](std::size_t page) { restored.push_back(page); });
  const auto lent_before = pool->Stats().lent;
  assert(pool->Borrow(2) == 2);
  assert(pool->Stats().lent == lent_before + 2);
  assert(ledger.Totals().lendable_bytes ==
         before.lendable_bytes + (kPages - 2) * kPageBytes);
  {
    // A region takes the lent pages first; they arrive cleared.
    std::string error;
    auto region = Region::Create(
        {.row_bytes = 4096, .rows = 2 * kPageBytes / 4096}, &error);
    assert(region && region->Ensure(2 * kPageBytes / 4096, &error));
    std::vector<std::uint32_t> host(2 * kPageBytes / 4);
    Check(hipMemcpy(host.data(), region->data(), host.size() * 4,
                    hipMemcpyDeviceToHost),
          "read lent");
    for (const auto word : host)
      assert(word == 0);
    // The cache still maps them: the session's writes show there too.
    FillRows<<<dim3(64, 1), 256>>>(static_cast<std::uint32_t*>(region->data()),
                                   0, host.size(), 1, 0x77u);
    Check(hipDeviceSynchronize(), "session fill");
  }
  // The session ended: both pages are back with the range.
  std::ranges::sort(restored);
  assert((restored == std::vector<std::size_t>{kPages - 2, kPages - 1}));
  assert(ledger.Totals().lendable_bytes ==
         before.lendable_bytes + kPages * kPageBytes);
  range->ClearOwner();
  range.reset();
  const auto after = ledger.Totals();
  assert(after.lendable_bytes == before.lendable_bytes);
  (void)hipFree(bad);
}

// A checkpoint keeps a session's pages instead of copying its rows: the
// park maps them a second time, a second session restores them by mapping,
// the writer copies a page only when it rewrites shared rows, and the ledger
// counts every page once.
void SharedPages() {
  auto park = gufo::mem::PagePark::ForDevice(0);
  if (!park) {
    std::puts("mem_region_test: pages cannot be shared; sharing skipped");
    return;
  }
  auto pool = PagePool::ForDevice(0);
  auto& ledger = StateLedger::Process();
  const auto before = ledger.Totals();
  const auto used_before = pool->Stats().pages_in_use;
  const std::size_t row_bytes = 1024, rows_per_page = kPageBytes / row_bytes;
  const std::size_t pages = 6, rows = pages * rows_per_page;
  const std::size_t page_words = kPageBytes / 4;
  std::string error;
  auto a = Region::Create({.row_bytes = row_bytes, .rows = rows}, &error);
  auto b = Region::Create({.row_bytes = row_bytes, .rows = rows}, &error);
  assert(a && b);
  assert(Region::Find(a->data()) == a);
  assert(Region::Find(static_cast<std::uint8_t*>(a->data()) + a->bytes() - 1) ==
         a);
  assert(Region::Find(static_cast<std::uint8_t*>(b->data()) + 5) == b);
  // The writer fills four pages and half of the fifth.
  const std::size_t frontier = 4 * rows_per_page + rows_per_page / 2;
  assert(a->Ensure(frontier, &error));
  auto* a_words = static_cast<std::uint32_t*>(a->data());
  FillRows<<<dim3(64, 1), 256>>>(a_words, 0, row_bytes / 4, frontier, 0xaau);
  Check(hipDeviceSynchronize(), "fill a");
  const auto mapped = ledger.Totals().mapped_bytes;
  // A checkpoint shares the rows written so far: no copy, no new page.
  std::vector<std::shared_ptr<gufo::mem::ParkedPage>> parked;
  for (std::size_t p = 0; p < 5; ++p) {
    const auto end = std::min((p + 1) * kPageBytes, frontier * row_bytes);
    auto page = a->Share(p, end);
    assert(page);
    parked.push_back(park->Park(page));
    assert(parked.back() && parked.back()->page() == page);
    assert(park->Park(page) == parked.back());  // One address per page.
    assert(park->Find(parked.back()->data() + 4096) == parked.back());
    assert(park->Contains(parked.back()->data()));
  }
  assert(!park->Contains(a->data()));
  assert(a->shared_pages() == 5);
  assert(ledger.Totals().mapped_bytes == mapped);
  assert(ledger.Totals().lendable_bytes == before.lendable_bytes);
  assert(pool->Stats().pages_in_use == used_before + 5);
  for (std::size_t p = 0; p < 4; ++p)
    assert(WordsMatch(parked[p]->data(), page_words, 0xaau, p * page_words));
  // Appending past the shared rows writes in place, even in a shared page.
  assert(a->PrepareWrite(frontier, frontier + 16, frontier, &error));
  assert(a->shared_pages() == 5);
  // A second session restores the four whole pages by mapping them and
  // leaves the fifth, which the checkpoint only half fills, to a load.
  std::vector<std::shared_ptr<gufo::mem::SharedPage>> plan(pages);
  for (std::size_t p = 0; p < 4; ++p)
    plan[p] = parked[p]->page();
  auto adopted = b->Restore(plan, frontier);
  assert(b->SettleRemaps(&error));
  assert((adopted == std::vector<bool>{true, true, true, true, false, false}));
  assert(b->backed_rows() == 4 * rows_per_page && b->shared_pages() == 4);
  assert(ledger.Totals().mapped_bytes == mapped);  // Still counted once.
  assert(b->Ensure(frontier, &error));
  assert(ledger.Totals().mapped_bytes == mapped + kPageBytes);
  assert(WordsMatch(b->data(), 4 * page_words, 0xaau));
  // Restoring the same checkpoint again keeps what is already mapped.
  adopted = b->Restore(plan, frontier);
  assert(b->SettleRemaps(&error));
  assert(adopted[0] && adopted[3] && b->shared_pages() == 4);
  // The second session rewinds into page 2 and rewrites from there: it gets
  // a copy of page 2, whose first rows it keeps, and a cleared page 3; the
  // others stay shared.
  const std::size_t rewind = 2 * rows_per_page + 100;
  assert(b->PrepareWrite(rewind, 4 * rows_per_page, rewind, &error));
  // The new pages are reachable, copied and cleared only after the barrier.
  assert(b->SettleRemaps(&error));
  assert(b->shared_pages() == 2);
  assert(ledger.Totals().mapped_bytes == mapped + 3 * kPageBytes);
  assert(WordsMatch(b->data(), 3 * page_words, 0xaau));
  assert(WordsAre(static_cast<std::uint8_t*>(b->data()) + 3 * kPageBytes,
                  page_words, 0));
  auto* b_words = static_cast<std::uint32_t*>(b->data());
  FillRows<<<dim3(64, 1), 256>>>(b_words + rewind * row_bytes / 4, 0,
                                 row_bytes / 4, 4 * rows_per_page - rewind,
                                 0xbbu);
  Check(hipDeviceSynchronize(), "rewrite b");
  assert(WordsMatch(b->data(), rewind * row_bytes / 4, 0xaau));
  assert(WordsMatch(b_words + rewind * row_bytes / 4, 1024, 0xbbu));
  // Neither the writer nor the checkpoint saw that.
  assert(WordsMatch(a->data(), frontier * row_bytes / 4, 0xaau));
  assert(WordsMatch(parked[3]->data(), page_words, 0xaau, 3 * page_words));
  // The writer is given to another conversation: the checkpoint keeps the
  // pages, now cache memory, and the writer maps new ones as it writes.
  (void)a->Restore({}, rows);
  assert(a->SettleRemaps(&error));
  assert(a->backed_rows() == 0 && a->shared_pages() == 0);
  // Pages 0 and 1 are still mapped by the second session; 2, 3 and 4 only
  // by the checkpoint.
  assert(ledger.Totals().mapped_bytes == mapped);
  assert(ledger.Totals().lendable_bytes ==
         before.lendable_bytes + 3 * kPageBytes);
  // Evicting the checkpoint would return just those.
  for (std::size_t p = 0; p < 5; ++p)
    assert(parked[p]->page()->Mapped() == (p < 2));
  assert(a->Ensure(frontier, &error));
  FillRows<<<dim3(64, 1), 256>>>(a_words, 0, row_bytes / 4, frontier, 0xccu);
  Check(hipDeviceSynchronize(), "refill a");
  for (std::size_t p = 0; p < 4; ++p)
    assert(WordsMatch(parked[p]->data(), page_words, 0xaau, p * page_words));
  // The first session restores the checkpoint into its new pages: it takes
  // the shared pages back, and its own pages there return to the pool.
  adopted = a->Restore(plan, frontier);
  assert(a->SettleRemaps(&error));
  assert(adopted[0] && adopted[3] && !adopted[4]);
  assert(WordsMatch(a->data(), 4 * page_words, 0xaau));
  // The checkpoint is evicted: pages no session maps return to the pool,
  // the others stay with their sessions, and the park addresses go at the
  // next sweep.
  const auto stats = park->Stats();
  assert(stats.parked == 5);
  parked.clear();
  plan.clear();
  assert(park->Stats().parked == 0 && park->Stats().stale >= 5);
  assert(ledger.Totals().lendable_bytes == before.lendable_bytes);
  assert(park->Sweep() >= 5 && park->Stats().stale == 0);
  assert(WordsMatch(a->data(), 4 * page_words, 0xaau));
  assert(WordsMatch(b->data(), rewind * row_bytes / 4, 0xaau));
  // A page with a single user left is that user's again: writes go in place.
  const auto mapped_now = ledger.Totals().mapped_bytes;
  assert(a->shared_pages() == 2 && b->shared_pages() == 2);
  assert(a->PrepareWrite(2 * rows_per_page, 3 * rows_per_page,
                         2 * rows_per_page, &error));
  assert(ledger.Totals().mapped_bytes == mapped_now);
  // Pages 0 and 1 are still shared by the two sessions: rewriting page 0 in
  // place copies it, rows included.
  assert(b->PrepareWrite(0, rows_per_page, rows_per_page, &error));
  assert(b->SettleRemaps(&error));
  assert(ledger.Totals().mapped_bytes == mapped_now + kPageBytes);
  assert(a->shared_pages() == 1 && b->shared_pages() == 1);
  assert(WordsMatch(a->data(), 4 * page_words, 0xaau));
  assert(WordsMatch(b->data(), rewind * row_bytes / 4, 0xaau));
  a.reset();
  b.reset();
  const auto after = ledger.Totals();
  assert(after.mapped_bytes == before.mapped_bytes);
  assert(after.lendable_bytes == before.lendable_bytes);
  assert(pool->Stats().pages_in_use == used_before);
}

// A region of several segments shares pages when each segment starts on a
// page: every segment's rows are shared, restored and rewritten as one
// segment's are.
void SharedSegments() {
  auto park = gufo::mem::PagePark::ForDevice(0);
  if (!park)
    return;
  auto pool = PagePool::ForDevice(0);
  auto& ledger = StateLedger::Process();
  const auto before = ledger.Totals();
  const auto used_before = pool->Stats().pages_in_use;
  const std::size_t row_bytes = 1024, rows_per_page = kPageBytes / row_bytes;
  const std::size_t segments = 3, segment_pages = 4;
  const std::size_t rows = segment_pages * rows_per_page;
  std::string error;
  const gufo::mem::RegionShape shape{
      .row_bytes = row_bytes, .rows = rows, .segments = segments};
  auto a = Region::Create(shape, &error);
  auto b = Region::Create(shape, &error);
  assert(a && b);
  const std::size_t stride = rows * row_bytes;
  const std::size_t frontier = 2 * rows_per_page + rows_per_page / 2;
  assert(a->Ensure(frontier, &error));
  FillRows<<<dim3(64, segments), 256>>>(static_cast<std::uint32_t*>(a->data()),
                                        stride / 4, row_bytes / 4, frontier,
                                        0xaau);
  Check(hipDeviceSynchronize(), "fill segments");
  assert(RowsMatch(*a, frontier, 0xaau));
  const auto mapped = ledger.Totals().mapped_bytes;
  std::vector<std::shared_ptr<gufo::mem::ParkedPage>> parked;
  std::vector<std::shared_ptr<gufo::mem::SharedPage>> plan(segments *
                                                           segment_pages);
  for (std::size_t s = 0; s < segments; ++s)
    for (std::size_t p = 0; p < 3; ++p) {
      const std::size_t page = s * segment_pages + p;
      auto shared = a->Share(page, s * stride + std::min((p + 1) * kPageBytes,
                                                         frontier * row_bytes));
      assert(shared);
      parked.push_back(park->Park(shared));
      assert(parked.back());
      if (p < 2)
        plan[page] = shared;
    }
  assert(a->shared_pages() == 9 && ledger.Totals().mapped_bytes == mapped);
  // Appending past the shared rows writes in place in every segment.
  assert(a->PrepareWrite(frontier, frontier + 16, frontier, &error));
  assert(a->shared_pages() == 9);
  // A second region restores the whole pages of every segment by mapping.
  const auto adopted = b->Restore(plan, frontier);
  assert(b->SettleRemaps(&error));
  for (std::size_t page = 0; page < adopted.size(); ++page)
    assert(adopted[page] == (page % segment_pages < 2));
  assert(b->backed_rows() == 2 * rows_per_page && b->shared_pages() == 6);
  assert(ledger.Totals().mapped_bytes == mapped);
  assert(b->Ensure(frontier, &error));
  assert(ledger.Totals().mapped_bytes == mapped + segments * kPageBytes);
  assert(RowsMatch(*b, 2 * rows_per_page, 0xaau));
  // It rewinds into the second page: a copy of that page in every segment,
  // whose first rows it keeps; the first pages stay shared.
  const std::size_t rewind = rows_per_page + 100;
  // One page per segment is copied, back to back: every copy must reach its
  // own new page, which it does only after the barrier.
  assert(b->PrepareWrite(rewind, frontier, rewind, &error));
  assert(b->SettleRemaps(&error));
  assert(b->shared_pages() == 3);
  assert(ledger.Totals().mapped_bytes == mapped + 2 * segments * kPageBytes);
  assert(RowsMatch(*b, rewind, 0xaau));
  // Its new rows reach neither the writer nor the checkpoint.
  FillRows<<<dim3(64, segments), 256>>>(
      static_cast<std::uint32_t*>(b->data()) + rewind * row_bytes / 4,
      stride / 4, row_bytes / 4, frontier - rewind, 0xbbu);
  Check(hipDeviceSynchronize(), "rewrite segments");
  assert(RowsMatch(*b, rewind, 0xaau) && RowsMatch(*a, frontier, 0xaau));
  for (std::size_t s = 0; s < segments; ++s)
    assert(WordsMatch(parked[s * 3 + 1]->data(), kPageBytes / 4, 0xaau,
                      s * 1000003u + kPageBytes / 4));
  // A restore that maps nothing releases what others share in the rows it
  // brings, in every segment.
  (void)a->Restore({}, frontier);
  assert(a->SettleRemaps(&error));
  assert(a->shared_pages() == 0 && a->backed_rows() == 0);
  // Segments that do not start on a page share nothing.
  auto c =
      Region::Create({.row_bytes = 1000, .rows = 5000, .segments = 2}, &error);
  assert(c && c->Ensure(5000, &error) && !c->Share(0, 1000));
  parked.clear();
  plan.clear();
  (void)park->Sweep();
  a.reset();
  b.reset();
  c.reset();
  const auto after = ledger.Totals();
  assert(after.mapped_bytes == before.mapped_bytes);
  assert(after.lendable_bytes == before.lendable_bytes);
  assert(pool->Stats().pages_in_use == used_before);
}

// Reclaim stops once the host reads back the cache it evicted, and goes on
// while no one does. The pool sees no free blocks, plenty of MemAvailable and
// a fake workingset_refault_file counter.
void RefaultBrake() {
  for (const bool read_back : {false, true}) {
    auto refaulted = std::make_shared<std::atomic<std::uint64_t>>(1000);
    PagePool pool(
        0, [](std::uint64_t) { return false; },
        [] { return std::uint64_t{1} << 40; }, 0,
        [refaulted] {
          return std::optional<std::uint64_t>(refaulted->load());
        });
    std::vector<hipMemGenericAllocationHandle_t> pages(2);
    assert(pool.AcquireForLender(&pages[0], true));
    assert(pool.Stats().created_by_reclaim == 1);
    if (read_back)
      *refaulted += PagePool::kRefaultMinBytes;
    // Two checks of the window.
    std::this_thread::sleep_for(3 * PagePool::kRefaultCheck);
    assert(pool.Stats().reclaim_brakes == (read_back ? 1u : 0u));
    // Paused, reclaim makes no page; without free blocks, none comes
    // without reclaim either.
    assert(pool.AcquireForLender(&pages[1], true) == !read_back);
    hipMemGenericAllocationHandle_t spare{};
    assert(!pool.AcquireForLender(&spare, false));
    for (std::size_t i = 0; i < (read_back ? 1u : 2u); ++i)
      Check(hipMemRelease(pages[i]), "release lender page");
    pool.Stop();
  }
}

// A pool below its low watermark that can neither create nor borrow a page
// says so (serving then trims idle sessions), and no longer once it needs
// none or gets some.
void Starved() {
  auto& ledger = StateLedger::Process();
  std::atomic<bool> room{false};
  PagePool pool(
      0, [&](std::uint64_t) { return room.load(); },
      [] { return std::uint64_t{0}; }, kPageBytes);
  const auto wait = [&](auto&& done) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (!done(pool.Stats())) {
      assert(std::chrono::steady_clock::now() < deadline);
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  };
  // Nothing is promised, so the pool wants no page.
  assert(!pool.Stats().starved);
  ledger.AddReserved(4 * kPageBytes);
  wait([](const auto& stats) { return stats.starved; });
  assert(pool.Stats().free_pages == 0);
  ledger.RemoveReserved(4 * kPageBytes);
  wait([](const auto& stats) { return !stats.starved; });
  ledger.AddReserved(4 * kPageBytes);
  wait([](const auto& stats) { return stats.starved; });
  room = true;
  wait([](const auto& stats) { return stats.free_pages == 4; });
  assert(!pool.Stats().starved);
  ledger.RemoveReserved(4 * kPageBytes);
  pool.Stop();
}

}  // namespace

int main() {
  Check(hipSetDevice(0), "device");
  const bool demand = PagePool::ForDevice(0) != nullptr;
  if (!demand)
    EagerClearBeforeFirstWrite();
  Segments(demand);
  Recycled(/*through_driver=*/false);
  if (demand)
    Recycled(/*through_driver=*/true);
  if (!demand) {
    std::puts("mem_region_test: no demand mapping; whole-allocation path ok");
    return 0;
  }
  Accounting();
  SharedAccount();
  FailedBarrier();
  SharedCopiesSurviveFailedBarrier();
  UnmapCancelsSettlingCopies();
  DroppedCopyAfterDirectBarrier();
  UnqueuedAliasStaysMapped();
  FullScratch();
  SettleEndsHolds();
  MapAhead();
  GraphAcrossGrowth();
  SharedPages();
  SharedSegments();
  Lending();
  RefaultBrake();
  Starved();
  const auto stats =
      PagePool::ForDevice(0)->Stats();  // after Stop: counters only
  std::printf(
      "mem_region_test: ok (pool free=%zu in_use=%zu ahead=%zu "
      "on_demand=%zu)\n",
      stats.free_pages, stats.pages_in_use, stats.created_ahead,
      stats.created_on_demand);
  return 0;
}
