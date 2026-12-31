// GPU checks of the RAM cache on state pages (src/runtime/hip/committed_backing
// with a mem::LendableRange): segments take state pages or pinned host pages,
// only state pages are lent to sessions, a lent page's blocks stay reserved
// until it comes back, and the cache's checkpoints are evicted (shed) to free
// whole pages. A backing that may not lend gives sessions none.
#include <hip/hip_runtime.h>

#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "src/runtime/cache/ledger.hpp"
#include "src/runtime/hip/committed_backing.hpp"
#include "src/runtime/hip/state_page_pool.hpp"
#include "src/runtime/hip/state_region.hpp"
#include "src/runtime/mem/account.hpp"
#include "src/runtime/mem/ledger.hpp"
#include "src/runtime/mem/lendable.hpp"

namespace {

using gufo::cache::ResourceCategory;
using gufo::mem::kPageBytes;

constexpr std::size_t kBlock = 64 << 10;
constexpr std::size_t kSegment = 8 * kPageBytes;  // 16 MiB
constexpr std::size_t kSegments = 2;

std::size_t FreeBytes(const gufo::cache::ResourceLedger& ledger) {
  return ledger.Snapshot()
      .bytes[static_cast<std::size_t>(ResourceCategory::kBackingFree)];
}

}  // namespace

int main() {
  if (hipSetDevice(0) != hipSuccess)
    return 1;
  auto pool = gufo::mem::PagePool::ForDevice(0);
  if (!pool || !pool->exportable()) {
    std::puts("mem_cache_lending_test: no exportable state pages; skipped");
    return 0;
  }
  // Without a region the pool thread has nothing to do; stop it so it never
  // borrows on its own (it does below the free floor, as right after a large
  // build) and every page moves only through this test's calls.
  pool->Stop();
  const std::size_t capacity = kSegments * kSegment;
  const std::size_t metadata = (1 << 20) + capacity / kBlock * 1024;
  gufo::cache::ResourceLedger ledger({capacity + metadata + (1 << 20),
                                      capacity + metadata, 1 << 20,
                                      capacity + metadata});
  auto range = gufo::mem::CreateLendableRange(capacity);
  assert(range);
  // The first segment takes state pages, the second pinned host pages.
  int state_segments = 1;
  int sheds = 0;
  bool may_lend = false;
  std::vector<std::pair<std::size_t, std::size_t>> host_pages;
  std::vector<std::optional<gufo::hip::BackingBlock>> held;
  auto backing = std::make_unique<gufo::hip::CommittedBackingPool>(
      ledger, gufo::hip::BackingPoolConfig{
                  capacity + metadata, kBlock, metadata, kSegment,
                  [](std::size_t) { return true; }, nullptr, range,
                  [&](std::size_t) { return state_segments-- > 0; },
                  [&] {
                    // Eviction: drop one held payload, as retention would.
                    if (held.empty())
                      return false;
                    held.pop_back();
                    ++sheds;
                    return true;
                  },
                  [&] { return may_lend; }, nullptr,
                  [&](std::size_t segment, std::size_t committed) {
                    host_pages.emplace_back(segment, committed);
                  }});
  assert(backing->Lends());
  // Fill both segments with one 2 MiB payload per page, so no page is free
  // and each eviction frees exactly one: the host-page segment's first (they
  // were taken last), which are never lent, then state pages.
  for (std::size_t i = 0; i < capacity / kPageBytes; ++i) {
    auto block =
        backing->TryAcquire(ResourceCategory::kBackingAssigned, kPageBytes);
    assert(block);
    std::memset(block->Bytes().data(), 0x5a, kPageBytes);
    held.emplace_back(std::move(block));
  }
  assert(backing->CommittedBytes() == capacity);
  // Reported for the segment on host pages, not for the one on state pages.
  assert(host_pages.size() == 1);
  assert(host_pages.front() == std::pair(kSegment, capacity));
  // Evicting a payload of the first segment gives sessions its page, one of
  // the second nothing.
  assert(backing->OnStatePage(held.front()->Bytes().data()));
  assert(backing->OnStatePage(held[kSegment / kPageBytes - 1]->Bytes().data()));
  assert(!backing->OnStatePage(held[kSegment / kPageBytes]->Bytes().data()));
  assert(!backing->OnStatePage(held.back()->Bytes().data()));
  assert(!backing->OnStatePage(nullptr));
  // The state segment's pages are one pointer for the CPU and the GPU.
  const auto first = held.front()->Bytes();
  std::byte* device = nullptr;
  assert(hipMalloc(&device, kPageBytes) == hipSuccess);
  assert(hipMemcpy(device, first.data(), kPageBytes, hipMemcpyDeviceToDevice) ==
         hipSuccess);
  std::vector<std::byte> copy(kPageBytes);
  assert(hipMemcpy(copy.data(), device, kPageBytes, hipMemcpyDeviceToHost) ==
         hipSuccess);
  assert(std::memcmp(copy.data(), first.data(), kPageBytes) == 0);
  (void)hipFree(device);

  // A backing that may not lend (with the RAM cache off it only stages disk
  // captures) gives sessions no page and sheds nothing.
  const std::size_t state_pages = kSegment / kPageBytes;
  assert(pool->Borrow(state_pages) == 0);
  assert(backing->LentPages() == 0 && sheds == 0);
  may_lend = true;
  // Lending sheds held payloads until state pages are free; host-page
  // segments are never lent.
  const auto lent = pool->Borrow(state_pages + 4);
  assert(lent == state_pages);
  assert(backing->LentPages() == state_pages);
  assert(sheds > 0);
  // The lent pages' blocks are reserved: the cache cannot hand them out.
  const auto free_before = FreeBytes(ledger);
  {
    std::string error;
    auto account = std::make_shared<gufo::mem::StateAccount>();
    const std::size_t rows = state_pages * kPageBytes / 4096;
    auto region = gufo::mem::Region::Create({.row_bytes = 4096, .rows = rows},
                                            &error, account, 1);
    assert(region);
    assert(account->Claim(rows));
    assert(account->SetNeed(rows));
    assert(region->Ensure(region->shape().rows, &error));
    assert(backing->LentPages() == state_pages);
    // Simulate -j 1 compaction: SetNeed() alone does not trim high-water KV
    // pages, so lent pages stay trapped in the region until TrimTo() runs.
    assert(account->SetNeed(1));
    assert(backing->LentPages() == state_pages);
    assert(account->tail_bytes() > 0);
    const std::uint64_t stale_gen = region->trim_gen();
    const std::size_t trimmed = account->TrimTo(1);
    assert(trimmed > 0);
    assert(region->trim_gen() == stale_gen + 1);
    assert(backing->LentPages() < state_pages);
    const std::size_t backed_after_trim = region->backed_rows();
    // Stale EnsureAhead with the pre-trim generation must abort immediately
    // without remapping any pages past the trim point.
    assert(!region->EnsureAhead(rows, stale_gen));
    assert(region->backed_rows() == backed_after_trim);
    // Queued or in-flight MapAhead must be cancelled/clamped by TrimTo().
    pool->MapAhead(region, rows);
    account->TrimTo(1);
    pool->Drain();
    assert(region->backed_rows() == backed_after_trim);
  }
  // The region released the pages: they are back, their blocks free again.
  assert(backing->LentPages() == 0);
  assert(FreeBytes(ledger) >= free_before + kSegment);
  assert(backing->LentPagesTotal() == state_pages);
  held.clear();
  backing.reset();
  range.reset();

  // Verify PagePool::ReleaseFree() pauses background refills for
  // kPressureRefillPause, background Acquire(clear_pressure_pause=false)
  // preserves the pause, and Warm() clears it immediately.
  {
    using namespace std::chrono_literals;
    auto& state_ledger = gufo::mem::StateLedger::Process();
    state_ledger.AddReserved(16 * kPageBytes);
    gufo::mem::PagePool pause_pool(
        0, [](std::uint64_t) { return true; },
        []() -> std::uint64_t { return std::uint64_t{64} << 30; }, 0);
    const auto wait_for = [](auto pred, std::chrono::milliseconds limit) {
      const auto deadline = std::chrono::steady_clock::now() + limit;
      while (!pred() && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(5ms);
      return pred();
    };
    pause_pool.Warm(4 * kPageBytes);
    assert(
        wait_for([&] { return pause_pool.Stats().free_pages >= 4; }, 2000ms));
    const std::size_t released =
        pause_pool.ReleaseFree(pause_pool.Stats().free_pages * kPageBytes);
    assert(released > 0);
    const auto after_release = pause_pool.Stats();
    assert(after_release.free_pages == 0);
    // During the refill pause, the pool thread must not refill free_pages.
    std::this_thread::sleep_for(150ms);
    assert(pause_pool.Stats().free_pages == 0);
    assert(pause_pool.Stats().created_ahead == after_release.created_ahead);
    // Background Acquire(clear_pressure_pause=false) must not cancel the pause
    // even though it notifies the pool thread.
    hipMemGenericAllocationHandle_t handle{};
    bool recycled = false;
    assert(pause_pool.Acquire(&handle, &recycled,
                              /*clear_pressure_pause=*/false));
    std::this_thread::sleep_for(150ms);
    assert(pause_pool.Stats().free_pages == 0);
    assert(pause_pool.Stats().created_ahead == after_release.created_ahead);
    pause_pool.Release(handle);
    assert(pause_pool.ReleaseFree(kPageBytes) == kPageBytes);
    // Warm() clears the pressure pause and resumes background refill.
    pause_pool.Warm(2 * kPageBytes);
    assert(
        wait_for([&] { return pause_pool.Stats().free_pages >= 2; }, 2000ms));
    pause_pool.Stop();
    state_ledger.RemoveReserved(16 * kPageBytes);
  }
  std::printf("mem_cache_lending_test: ok (lent %zu pages, %d sheds)\n", lent,
              sheds);
  return 0;
}
