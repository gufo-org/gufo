// GPU checks of device address ranges mapped by hand
// (src/runtime/hip/address_space.*): the driver may hand a range given back to
// the next reservation, and the device reaches the pages last unmapped there
// until a remap barrier. The stamp of ranges given back only rises, and a
// region, a scratch arena or a lendable range that gave back pages raises
// it; a scratch arena, the page park and a lendable range reserved after
// that run the barrier, or note a remap for it, before the device uses
// them; the park refuses the page when that barrier fails. Runs in a process
// of its own: the park reserves its first chunk here.
#include <hip/hip_runtime.h>

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>

#include "src/runtime/hip/address_space.hpp"
#include "src/runtime/hip/remap_barrier_device.hpp"
#include "src/runtime/hip/scratch_arena.hpp"
#include "src/runtime/hip/state_lendable_range.hpp"
#include "src/runtime/hip/state_page_pool.hpp"
#include "src/runtime/hip/state_region.hpp"
#include "src/runtime/hip/state_shared_page.hpp"
#include "src/runtime/mem/ledger.hpp"
#include "src/runtime/mem/remap_barrier.hpp"

namespace {

using gufo::mem::FreeAddresses;
using gufo::mem::kPageBytes;
using gufo::mem::Region;
using gufo::mem::RemapBarrier;
using gufo::mem::ReserveAddresses;
using gufo::mem::ScratchArena;

void Check(hipError_t status, const char* what) {
  if (status != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(status));
    std::exit(1);
  }
}

// Whether the ranges given back so far leave a new reservation clean.
bool GivenBackClean() {
  std::uint64_t freed_at = 0;
  void* const base = ReserveAddresses(kPageBytes, &freed_at);
  assert(base != nullptr);
  FreeAddresses(base, kPageBytes, 0);
  return RemapBarrier::Clean(freed_at);
}

// Ends a region that had a page mapped: the device may still reach it.
void GiveBackMappedRegion() {
  std::string error;
  auto region = Region::Create({.row_bytes = kPageBytes, .rows = 1}, &error);
  assert(region && region->Ensure(1, &error));
  region.reset();
  assert(!GivenBackClean());
}

// Ranges given back on two threads may arrive out of order: the later
// stamp stays.
void GivenBackStampOnlyRises() {
  std::uint64_t freed_at = 0;
  void* const first = ReserveAddresses(kPageBytes, &freed_at);
  void* const second = ReserveAddresses(kPageBytes, &freed_at);
  assert(first && second);
  const auto older = RemapBarrier::Stamp();
  assert(RemapBarrier::Settle());
  const auto newer = RemapBarrier::Stamp();
  assert(newer > older);
  FreeAddresses(first, kPageBytes, newer);
  FreeAddresses(second, kPageBytes, older);
  void* const next = ReserveAddresses(kPageBytes, &freed_at);
  assert(next && freed_at == newer);
  FreeAddresses(next, kPageBytes, 0);
  assert(RemapBarrier::Settle() && GivenBackClean());
}

// A region that never mapped a page leaves the next reservation clean.
void RegionWithoutPagesLeavesClean() {
  std::string error;
  auto region = Region::Create({.row_bytes = kPageBytes, .rows = 1}, &error);
  assert(region && GivenBackClean());
  region.reset();
  assert(GivenBackClean());
}

// The park maps a page at a new chunk where another range gave back pages:
// it returns the page only after the barrier. So it does for any barrier
// still pending, as when it reuses an address before its barrier because
// the park is full.
void ParkSettlesBeforeReturning() {
  const auto park = gufo::mem::PagePark::ForDevice(0);
  if (!park) {
    std::puts("mem_address_reuse_test: pages cannot be shared; park skipped");
    return;
  }
  std::string error;
  auto region = Region::Create({.row_bytes = kPageBytes, .rows = 1}, &error);
  assert(region && region->Ensure(1, &error) && region->SettleRemaps(&error));
  const auto page = region->Share(0, kPageBytes);
  assert(page);
  GiveBackMappedRegion();
  auto settles = RemapBarrier::Stats().settles;
  auto parked = park->Park(page);
  assert(parked && RemapBarrier::Stats().settles == settles + 1);
  assert(!RemapBarrier::Pending());
  RemapBarrier::NoteRemap();
  settles = RemapBarrier::Stats().settles;
  assert(park->Park(page) == parked);
  assert(RemapBarrier::Stats().settles == settles + 1);
  assert(!RemapBarrier::Pending());
}

// A barrier that fails refuses the page: the address the park mapped it at
// waits for its sweep, and the next Park() with a working barrier parks it.
void ParkRefusesWithoutBarrier() {
  const auto park = gufo::mem::PagePark::ForDevice(0);
  if (!park)
    return;
  std::string error;
  auto region = Region::Create({.row_bytes = kPageBytes, .rows = 1}, &error);
  assert(region && region->Ensure(1, &error) && region->SettleRemaps(&error));
  const auto page = region->Share(0, kPageBytes);
  assert(page);
  const auto before = park->Stats();
  RemapBarrier::SetTranslationFlush(+[]() noexcept { return false; });
  RemapBarrier::NoteRemap();
  assert(!park->Park(page));
  assert(RemapBarrier::Pending());
  const auto refused = park->Stats();
  assert(refused.parked == before.parked);
  assert(refused.stale == before.stale + 1);
  gufo::mem::InstallRemapBarrierDevice();
  const auto parked = park->Park(page);
  assert(parked && !RemapBarrier::Pending());
  assert(park->Stats().parked == before.parked + 1);
}

// An arena reserved after a range gave back pages settles before the first
// pages it maps there, wide or resident, and only then; one that gave back
// pages itself leaves the next reservation dirty, one that mapped none does
// not.
void ScratchArenaSettlesFirst() {
  constexpr std::size_t kPage = ScratchArena::kPage;
  std::string error;
  for (const std::size_t resident : {std::size_t{0}, kPage}) {
    GiveBackMappedRegion();
    const auto settles = RemapBarrier::Stats().settles;
    auto arena = ScratchArena::Reserve(4 * kPage, &error);
    assert(arena && RemapBarrier::Stats().settles == settles);
    assert(arena->Take(2 * kPage, resident, &error));
    assert(RemapBarrier::Stats().settles == settles + (resident ? 1 : 0));
    assert(arena->MapTransient(&error));
    assert(RemapBarrier::Stats().settles == settles + 1);
    arena.reset();
    assert(!GivenBackClean());
  }
  assert(RemapBarrier::Settle());
  auto arena = ScratchArena::Reserve(4 * kPage, &error);
  assert(arena);
  arena.reset();
  assert(GivenBackClean());
}

// A lendable range reserved after a range gave back pages notes a remap for
// the first page it commits, so the cache settles before the device writes
// a capture there; its end leaves the next reservation dirty.
void LendableRangeNotesRemap() {
  GiveBackMappedRegion();
  auto range = gufo::mem::CreateVmmLendableRange(kPageBytes);
  if (!range) {
    std::puts("mem_address_reuse_test: no lendable range; skipped");
    assert(RemapBarrier::Settle());
    return;
  }
  assert(!RemapBarrier::Pending());
  assert(range->Commit(0, 1, true));
  assert(RemapBarrier::Pending());
  assert(RemapBarrier::Settle() && GivenBackClean());
  range.reset();
  assert(!GivenBackClean());
  assert(RemapBarrier::Settle());
}

}  // namespace

int main() {
  Check(hipSetDevice(0), "device");
  if (!gufo::mem::DemandMapped()) {
    std::puts("mem_address_reuse_test: no demand mapping; skipped");
    return 0;
  }
  gufo::mem::InstallRemapBarrierDevice();
  ParkSettlesBeforeReturning();
  ParkRefusesWithoutBarrier();
  GivenBackStampOnlyRises();
  RegionWithoutPagesLeavesClean();
  ScratchArenaSettlesFirst();
  LendableRangeNotesRemap();
  std::puts("mem_address_reuse_test: ok");
  return 0;
}
