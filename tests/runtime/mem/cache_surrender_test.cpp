// GPU checks of giving RAM-cache backing back to the host under memory
// pressure (CommittedBackingPool::Surrender, #932): only units whose blocks
// are all free go (whole state pages, whole pinned segments), the payloads
// that stay keep their bytes for the CPU and the GPU, the released blocks stay
// reserved, and growth commits them again before new segments, under the same
// admission rules. Tearing the pool down after a surrender leaves no HIP
// error.
#include <hip/hip_runtime.h>

#include <cassert>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "src/runtime/cache/ledger.hpp"
#include "src/runtime/hip/committed_backing.hpp"
#include "src/runtime/hip/state_memory.hpp"
#include "src/runtime/hip/state_page_pool.hpp"
#include "src/runtime/mem/ledger.hpp"
#include "src/runtime/mem/lendable.hpp"
#include "src/runtime/mem/releasable.hpp"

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

std::size_t HeapFree() {
  std::size_t free = 0, total = 0;
  assert(gufo::mem::MemGetInfo(&free, &total) == hipSuccess);
  return free;
}

// The payload's bytes as the CPU and the GPU read them.
bool Holds(const gufo::hip::BackingBlock& block, std::byte value) {
  const auto bytes = block.Bytes();
  for (const auto b : bytes)
    if (b != value)
      return false;
  std::byte* device = nullptr;
  assert(hipMalloc(&device, bytes.size()) == hipSuccess);
  assert(hipMemcpy(device, bytes.data(), bytes.size(),
                   hipMemcpyDeviceToDevice) == hipSuccess);
  std::vector<std::byte> copy(bytes.size());
  assert(hipMemcpy(copy.data(), device, bytes.size(), hipMemcpyDeviceToHost) ==
         hipSuccess);
  (void)hipFree(device);
  return std::memcmp(copy.data(), bytes.data(), bytes.size()) == 0;
}

}  // namespace

int main() {
  if (hipSetDevice(0) != hipSuccess)
    return 1;
  auto pool = gufo::mem::PagePool::ForDevice(0);
  if (!pool || !pool->exportable()) {
    std::puts("mem_cache_surrender_test: no exportable state pages; skipped");
    return 0;
  }
  // Every page moves only through this test's calls.
  pool->Stop();
  const std::size_t capacity = kSegments * kSegment;
  const std::size_t metadata = (1 << 20) + capacity / kBlock * 1024;
  gufo::cache::ResourceLedger ledger({capacity + metadata + (1 << 20),
                                      capacity + metadata, 1 << 20,
                                      capacity + metadata});
  auto range = gufo::mem::CreateLendableRange(capacity);
  assert(range);
  // The first segment takes state pages, the second pinned host pages; later
  // state pages only while `host_has_room`.
  int state_segments = 1;
  bool filled = false;
  bool host_has_room = true;
  bool state_pages_free = true;  // Free 2 MiB blocks above the free floor.
  std::vector<std::optional<gufo::hip::BackingBlock>> held;
  auto backing = std::make_unique<gufo::hip::CommittedBackingPool>(
      ledger, gufo::hip::BackingPoolConfig{
                  capacity + metadata, kBlock, metadata, kSegment,
                  [&](std::size_t) { return host_has_room; }, nullptr, range,
                  [&](std::size_t) {
                    if (!host_has_room || !state_pages_free)
                      return false;
                    return filled || state_segments-- > 0;
                  },
                  [] { return false; }});
  // One 2 MiB payload per page: page i of the state segment, then the host
  // segment.
  const std::size_t pages = capacity / kPageBytes;
  for (std::size_t i = 0; i < pages; ++i) {
    auto block =
        backing->TryAcquire(ResourceCategory::kBackingAssigned, kPageBytes);
    assert(block);
    std::memset(block->Bytes().data(), 0x5a, kPageBytes);
    held.emplace_back(std::move(block));
  }
  assert(backing->CommittedBytes() == capacity);
  filled = true;

  // Nothing is free: nothing goes, and nothing is evicted here.
  assert(backing->Surrender(capacity) == 0);
  assert(backing->SurrenderedBytes() == 0);

  // Free every other state page and the whole host segment, then give
  // everything free back.
  const std::size_t state_pages = kSegment / kPageBytes;
  for (std::size_t i = 0; i < state_pages; i += 2)
    held[i].reset();
  for (std::size_t i = state_pages; i < pages; ++i)
    held[i].reset();
  const auto heap_before = HeapFree();
  const auto released = backing->Surrender(capacity);
  const auto heap_after = HeapFree();
  assert(released == state_pages / 2 * kPageBytes + kSegment);
  assert(backing->SurrenderedBytes() == released);
  // The state pages went back to the driver (the host segment's pinned host
  // pages are not device heap).
  assert(heap_after >= heap_before + state_pages / 2 * kPageBytes);
  // Released blocks are reserved, not free; the payloads that stayed are
  // intact for the CPU and the GPU.
  assert(FreeBytes(ledger) == 0);
  for (std::size_t i = 1; i < state_pages; i += 2)
    assert(held[i] && Holds(*held[i], std::byte{0x5a}));
  // A second call finds nothing more.
  assert(backing->Surrender(capacity) == 0);

  // CanFit includes surrendered bytes by default when CommittedBytes() ==
  // capacity, and excludes them when checking speculative frontier headroom.
  host_has_room = true;
  state_pages_free = true;
  const gufo::cache::PayloadRequest req{
      {1}, ResourceCategory::kBackingAssigned, 0, 1, kPageBytes};
  const bool can_fit = backing->CanFit(std::span(&req, 1));
  const bool can_fit_headroom =
      backing->CanFit(std::span(&req, 1), 0, /*include_surrendered=*/false);
  assert(can_fit);
  assert(!can_fit_headroom);

  // Fragmented-page storm guard: with alternating 2 MiB surrendered state
  // pages and live odd pages, requesting a contiguous 4 MiB block must skip
  // isolated 2 MiB islands and recommit the contiguous pinned host segment.
  {
    auto big =
        backing->TryAcquire(ResourceCategory::kPrivateState, 2 * kPageBytes);
    assert(big);
    assert(backing->SurrenderedBytes() == state_pages / 2 * kPageBytes);
    big.reset();
    // Re-surrender the host segment so the existing test steps below run from
    // the exact state they expect.
    assert(backing->Surrender(kSegment) == kSegment);
    assert(backing->SurrenderedBytes() == released);
  }

  // While the host refuses new pages, nothing comes back.
  host_has_room = false;
  assert(!backing->TryAcquire(ResourceCategory::kBackingAssigned, kPageBytes));
  assert(backing->SurrenderedBytes() == released);

  // While state pages are refused but pinned host pages are not (free pages
  // below the floor, as page cache leaves them while serving), the released
  // host segment still comes back; the released state pages wait.
  host_has_room = true;
  state_pages_free = false;
  std::vector<std::optional<gufo::hip::BackingBlock>> again;
  for (std::size_t i = 0; i < kSegment / kPageBytes; ++i) {
    auto block =
        backing->TryAcquire(ResourceCategory::kBackingAssigned, kPageBytes);
    assert(block);
    again.emplace_back(std::move(block));
  }
  assert(backing->SurrenderedBytes() == state_pages / 2 * kPageBytes);
  assert(!backing->TryAcquire(ResourceCategory::kBackingAssigned, kPageBytes));
  again.clear();

  // With room again, growth commits the released units first, and their
  // pages work for the CPU and the GPU.
  state_pages_free = true;
  for (std::size_t i = 0; i < state_pages / 2 + kSegment / kPageBytes; ++i) {
    auto block =
        backing->TryAcquire(ResourceCategory::kBackingAssigned, kPageBytes);
    assert(block);
    std::memset(block->Bytes().data(), 0x3c, kPageBytes);
    assert(Holds(*block, std::byte{0x3c}));
    again.emplace_back(std::move(block));
  }
  assert(backing->SurrenderedBytes() == 0);
  assert(backing->CommittedBytes() == capacity);
  assert(!backing->TryAcquire(ResourceCategory::kBackingAssigned, kPageBytes));
  for (std::size_t i = 1; i < state_pages; i += 2)
    assert(Holds(*held[i], std::byte{0x5a}));

  // Teardown after a surrender: released units hold no pages and leave no
  // HIP error behind.
  again.clear();
  held.clear();
  (void)hipGetLastError();
  assert(backing->Surrender(capacity) == capacity);
  backing.reset();
  range.reset();
  assert(hipGetLastError() == hipSuccess);

  // The same with pinned host segments only, as without state pages.
  {
    gufo::cache::ResourceLedger host_ledger({capacity + metadata + (1 << 20),
                                             capacity + metadata, 1 << 20,
                                             capacity + metadata});
    auto host = std::make_unique<gufo::hip::CommittedBackingPool>(
        host_ledger, gufo::hip::BackingPoolConfig{
                         capacity + metadata, kBlock, metadata, kSegment,
                         [](std::size_t) { return true; }, nullptr});
    // What the servers tell each other follows the pinned segments.
    const auto& releasable = gufo::mem::ReleasableMemory::Process();
    assert(releasable.bytes() == 0);
    auto block =
        host->TryAcquire(ResourceCategory::kBackingAssigned, kPageBytes);
    assert(block);
    block.reset();
    assert(releasable.bytes() == kSegment);
    assert(host->Surrender(capacity) == kSegment);
    assert(releasable.bytes() == 0);
    // A full pool that gave units back grows ahead again: a restore's
    // prepare_capture brings them back off the serving thread.
    std::vector<gufo::hip::BackingBlock> all;
    while (auto next =
               host->TryAcquire(ResourceCategory::kBackingAssigned, kPageBytes))
      all.push_back(std::move(*next));
    assert(host->CommittedBytes() == capacity && host->SurrenderedBytes() == 0);
    assert(releasable.bytes() == capacity);
    all.clear();
    assert(host->Surrender(capacity) == capacity);
    host->GrowAhead(kSegment);
    host->WaitForGrowth();
    assert(host->SurrenderedBytes() == capacity - kSegment);
    assert(releasable.bytes() == kSegment);
    host.reset();
    assert(releasable.bytes() == 0);
    assert(hipGetLastError() == hipSuccess);
  }
  // A payload of several pages brings back one run of them, not one page in
  // every run that would be long enough: the host may admit only a few.
  for (const std::size_t admitted : {std::size_t{1000}, std::size_t{4}}) {
    constexpr std::size_t kRun = 4;
    constexpr std::size_t kLong = 32 * kPageBytes;
    gufo::cache::ResourceLedger run_ledger({kLong + metadata + (1 << 20),
                                            kLong + metadata, 1 << 20,
                                            kLong + metadata});
    auto run_range = gufo::mem::CreateLendableRange(kLong);
    assert(run_range);
    bool loaded = false;
    std::size_t left = admitted;
    gufo::hip::CommittedBackingPool runs(
        run_ledger, gufo::hip::BackingPoolConfig{
                        kLong + metadata, kBlock, metadata, kLong,
                        [](std::size_t) { return false; }, nullptr, run_range,
                        [&](std::size_t) {
                          if (!std::exchange(loaded, true))
                            return true;
                          return left != 0 && left-- != 0;
                        },
                        [] { return false; }});
    assert(runs.TryAcquire(ResourceCategory::kPrivateState, kPageBytes));
    assert(runs.Surrender(kLong) == kLong);
    assert(runs.TryAcquire(ResourceCategory::kPrivateState, kRun * kPageBytes));
    assert(runs.SurrenderedBytes() == kLong - kRun * kPageBytes);
  }
  std::printf("mem_cache_surrender_test: ok (released %zu MiB)\n",
              released >> 20);
  return 0;
}
