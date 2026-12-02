// GPU checks of the state pages' failure paths (src/runtime/hip/state_*): HIP
// calls made to fail here (-Wl,--wrap) leave no page mapped that the device
// could reach unsettled, uncleared or without access, a thread learns of the
// work it queued that another call gave up, and a scratch address the driver
// did not unmap is not handed out again and keeps its page from the pool,
// while one it did unmap is free again.
#include <hip/hip_runtime.h>

#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "src/runtime/hip/remap_barrier_device.hpp"
#include "src/runtime/hip/state_page_pool.hpp"
#include "src/runtime/hip/state_region.hpp"
#include "src/runtime/hip/state_shared_page.hpp"
#include "src/runtime/mem/ledger.hpp"
#include "src/runtime/mem/remap_barrier.hpp"

namespace {

// Per thread, since the pool's thread maps ahead meanwhile: the calls of a
// kind left to succeed before `count` of them fail; negative: none fails.
struct Fault {
  int before = -1;
  int count = 1;
};
thread_local Fault map_fault, access_fault;
std::atomic<bool> fail_unmaps{false}, fail_clears{false};
// What hipMemGetAccess returns instead of asking the driver; hipSuccess:
// it asks.
std::atomic<hipError_t> access_query_answer{hipSuccess};
// An unmap of more than one page unmaps the first and then fails.
std::atomic<bool> fail_runs_partway{false};

bool Fails(Fault& fault) {
  if (fault.before != 0) {
    fault.before -= fault.before > 0;
    return false;
  }
  if (--fault.count == 0)
    fault = {};
  return true;
}

}  // namespace

extern "C" {
hipError_t __real_hipMemMap(void*, std::size_t, std::size_t,
                            hipMemGenericAllocationHandle_t,
                            unsigned long long);
hipError_t __wrap_hipMemMap(void* ptr, std::size_t size, std::size_t offset,
                            hipMemGenericAllocationHandle_t handle,
                            unsigned long long flags) {
  return Fails(map_fault) ? hipErrorOutOfMemory
                          : __real_hipMemMap(ptr, size, offset, handle, flags);
}
hipError_t __real_hipMemSetAccess(void*, std::size_t, const hipMemAccessDesc*,
                                  std::size_t);
hipError_t __wrap_hipMemSetAccess(void* ptr, std::size_t size,
                                  const hipMemAccessDesc* desc,
                                  std::size_t count) {
  return Fails(access_fault) ? hipErrorOutOfMemory
                             : __real_hipMemSetAccess(ptr, size, desc, count);
}
hipError_t __real_hipMemUnmap(void*, std::size_t);
hipError_t __wrap_hipMemUnmap(void* ptr, std::size_t size) {
  if (fail_runs_partway && size > gufo::mem::kPageBytes) {
    (void)__real_hipMemUnmap(ptr, gufo::mem::kPageBytes);
    return hipErrorUnknown;
  }
  return fail_unmaps ? hipErrorInvalidValue : __real_hipMemUnmap(ptr, size);
}
hipError_t __real_hipMemGetAccess(unsigned long long*, const hipMemLocation*,
                                  void*);
hipError_t __wrap_hipMemGetAccess(unsigned long long* flags,
                                  const hipMemLocation* location, void* ptr) {
  const hipError_t answer = access_query_answer;
  return answer != hipSuccess ? answer
                              : __real_hipMemGetAccess(flags, location, ptr);
}
hipError_t __real_hipMemsetAsync(void*, int, std::size_t, hipStream_t);
hipError_t __wrap_hipMemsetAsync(void* dst, int value, std::size_t bytes,
                                 hipStream_t stream) {
  return fail_clears ? hipErrorInvalidValue
                     : __real_hipMemsetAsync(dst, value, bytes, stream);
}
}  // extern "C"

namespace {

using gufo::mem::kPageBytes;
using gufo::mem::PagePool;
using gufo::mem::Region;
using gufo::mem::RegionShape;
using gufo::mem::RemapBarrier;
using gufo::mem::StateLedger;

void Check(hipError_t status, const char* what) {
  if (status != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(status));
    std::exit(1);
  }
}

// Reads with a kernel, through the device's own translation of the address.
__global__ void CountNot(const std::uint32_t* data, std::size_t words,
                         std::uint32_t value, std::uint32_t* bad) {
  std::uint32_t local = 0;
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < words;
       i += gridDim.x * blockDim.x)
    local += data[i] != value;
  if (local)
    atomicAdd(bad, local);
}

bool WordsAre(const void* data, std::size_t bytes, std::uint32_t value) {
  std::uint32_t* bad = nullptr;
  Check(hipMalloc(&bad, sizeof(*bad)), "counter");
  Check(hipMemset(bad, 0, sizeof(*bad)), "clear counter");
  CountNot<<<64, 256>>>(static_cast<const std::uint32_t*>(data), bytes / 4,
                        value, bad);
  Check(hipDeviceSynchronize(), "check words");
  std::uint32_t count = 0;
  Check(hipMemcpy(&count, bad, sizeof(count), hipMemcpyDeviceToHost),
        "read counter");
  Check(hipFree(bad), "free counter");
  return count == 0;
}

constexpr std::size_t kRowBytes = 4096;
constexpr std::size_t kRowsPerPage = kPageBytes / kRowBytes;

// A map that fails partway gives back the pages it mapped at dirty
// addresses before it: they never got the barrier, and the next call would
// find them mapped and skip it.
void FailedMapGivesBackUnsettledPages() {
  constexpr std::size_t rows = 4 * kRowsPerPage;
  std::string error;
  auto region = Region::Create({.row_bytes = kRowBytes, .rows = rows}, &error);
  assert(region && region->Ensure(rows, &error));
  Check(hipMemset(region->data(), 0x5a, rows * kRowBytes), "fill rows");
  Check(hipDeviceSynchronize(), "fill rows");
  // Every address is dirty now; its old page may come back recycled.
  region->TrimTo(0);
  map_fault = {.before = 2};
  assert(!region->Ensure(rows, &error));
  map_fault = {};
  assert(error == "state page map failed");
  assert(region->mapped_bytes() == 0 && region->backed_rows() == 0);
  assert(region->Ensure(rows, &error));
  assert(WordsAre(region->data(), rows * kRowBytes, 0));
}

// A failed access change gives back the pages it covered: the next call
// would find them mapped and leave the device without access to them.
void FailedAccessGivesBackPages() {
  constexpr std::size_t rows = 2 * kRowsPerPage;
  std::string error;
  auto region = Region::Create({.row_bytes = kRowBytes, .rows = rows}, &error);
  assert(region && region->Ensure(kRowsPerPage, &error));
  access_fault = {.before = 0};
  assert(!region->Ensure(rows, &error));
  access_fault = {};
  assert(error == "state page access failed");
  assert(region->mapped_bytes() == kPageBytes &&
         region->backed_rows() == kRowsPerPage);
  assert(region->Ensure(rows, &error));
  Check(hipMemset(region->data(), 0x3c, rows * kRowBytes), "write rows");
  assert(WordsAre(region->data(), rows * kRowBytes, 0x3c3c3c3cu));
}

// Two pages of `source` in the park, as a checkpoint keeps them, and a
// `target` that maps nothing yet. False without a park.
struct SharedPages {
  static constexpr std::size_t kRows = 2 * kRowsPerPage;
  std::shared_ptr<Region> source, target;
  std::vector<std::shared_ptr<gufo::mem::ParkedPage>> parked;
  std::vector<std::shared_ptr<gufo::mem::SharedPage>> plan;
};

bool Park(SharedPages& pages) {
  const auto park = gufo::mem::PagePark::ForDevice(0);
  if (!park)
    return false;
  std::string error;
  const RegionShape shape{.row_bytes = kRowBytes, .rows = SharedPages::kRows};
  pages.source = Region::Create(shape, &error);
  pages.target = Region::Create(shape, &error);
  assert(pages.source && pages.target &&
         pages.source->Ensure(SharedPages::kRows, &error));
  for (std::size_t p = 0; p < 2; ++p) {
    pages.parked.push_back(
        park->Park(pages.source->Share(p, (p + 1) * kPageBytes)));
    assert(pages.parked.back());
    pages.plan.push_back(pages.parked.back()->page());
  }
  return true;
}

// A restore whose access change fails keeps none of those pages: the loads
// copy their rows instead of the device meeting pages it cannot reach.
void FailedRestoreAccessLeavesRowsForLoads() {
  SharedPages pages;
  if (!Park(pages))
    return;
  constexpr auto rows = SharedPages::kRows;
  std::string error;
  access_fault = {.before = 0};
  const auto adopted = pages.target->Restore(pages.plan, rows);
  access_fault = {};
  assert(!adopted[0] && !adopted[1]);
  assert(pages.target->mapped_bytes() == 0 &&
         pages.target->shared_pages() == 0);
  assert(pages.target->SettleRemaps(&error) &&
         pages.target->Ensure(rows, &error));
  assert(WordsAre(pages.target->data(), rows * kRowBytes, 0));
}

// A rewrite whose access change fails gives back the pages that replaced
// the shared ones, with the clears queued into them.
void FailedReplaceAccessGivesBackPages() {
  SharedPages pages;
  if (!Park(pages))
    return;
  constexpr auto rows = SharedPages::kRows;
  std::string error;
  const auto adopted = pages.target->Restore(pages.plan, rows);
  assert(adopted[0] && adopted[1] && pages.target->SettleRemaps(&error) &&
         pages.target->shared_pages() == 2);
  access_fault = {.before = 0};
  assert(!pages.target->PrepareWrite(0, rows, 0, &error));
  access_fault = {};
  assert(error == "state page map failed");
  assert(pages.target->mapped_bytes() == 0 &&
         pages.target->backed_rows() == 0 &&
         PagePool::ForDevice(0)->Stats().fixups == 0);
  assert(pages.target->SettleRemaps(&error) &&
         pages.target->Ensure(rows, &error));
  assert(WordsAre(pages.target->data(), rows * kRowBytes, 0));
}

// A clear this thread queued and another thread's SettleRemaps() gave up
// fails this thread's next call, once: not a SettleBarrier() within a map or
// a write, and also when that call fails for its own barrier.
void GivenUpWorkFailsItsOwner() {
  const auto pool = PagePool::ForDevice(0);
  void* target = nullptr;
  Check(hipMalloc(&target, kPageBytes), "clear target");
  const auto given_up_elsewhere = [&] {
    pool->QueueClear(static_cast<std::byte*>(target), kPageBytes);
    fail_clears = true;
    bool other = true;
    std::thread settler([&] {
      Check(hipSetDevice(0), "settler device");
      other = pool->SettleRemaps();
    });
    settler.join();
    fail_clears = false;
    assert(!other && pool->Stats().fixups == 0);
  };
  given_up_elsewhere();
  assert(pool->SettleBarrier());
  assert(!pool->SettleRemaps());
  assert(pool->SettleRemaps());
  given_up_elsewhere();
  RemapBarrier::NoteRemap();
  RemapBarrier::SetTranslationFlush(+[]() noexcept { return false; });
  assert(!pool->SettleRemaps());
  gufo::mem::InstallRemapBarrierDevice();
  assert(pool->SettleRemaps());
  Check(hipFree(target), "free clear target");
}

// An alias whose unmap the driver refused stays out of use until a later
// call unmaps it, also when asking whether it is mapped fails
// (`query`) other than as for an address with nothing mapped; the next copy
// gets another scratch address.
void StuckAliasIsNotHandedOut(hipError_t query) {
  const auto pool = PagePool::ForDevice(0);
  assert(pool->Stats().aliases == 0);
  hipMemGenericAllocationHandle_t first{}, second{};
  bool recycled = false;
  assert(pool->Acquire(&first, &recycled) && pool->Acquire(&second, &recycled));
  std::byte* const alias = pool->AliasForCopy(first);
  assert(alias != nullptr);
  pool->ReturnAlias(alias, nullptr);
  fail_unmaps = true;
  access_query_answer = query;
  assert(pool->SettleRemaps());
  fail_unmaps = false;
  access_query_answer = hipSuccess;
  assert(pool->Stats().aliases == 1);
  std::byte* const next = pool->AliasForCopy(second);
  assert(next != nullptr && next != alias);
  pool->ReturnAlias(next, nullptr);
  // A call that runs work unmaps both.
  assert(pool->SettleRemaps() && pool->Stats().aliases == 0);
  pool->Release(first);
  pool->Release(second);
}

// A run of aliases whose unmap failed partway frees every slot it did
// unmap: the driver refuses to unmap those again.
void PartlyUnmappedRunFreesItsAliases() {
  const auto pool = PagePool::ForDevice(0);
  assert(pool->Stats().aliases == 0);
  hipMemGenericAllocationHandle_t first{}, second{};
  bool recycled = false;
  assert(pool->Acquire(&first, &recycled) && pool->Acquire(&second, &recycled));
  std::byte* const a = pool->AliasForCopy(first);
  std::byte* const b = pool->AliasForCopy(second);
  assert(a != nullptr && b == a + kPageBytes);
  pool->ReturnAlias(a, nullptr);
  pool->ReturnAlias(b, nullptr);
  fail_runs_partway = true;
  assert(pool->SettleRemaps());
  fail_runs_partway = false;
  assert(pool->Stats().aliases == 0);
  pool->Release(first);
  pool->Release(second);
}

// Unmaps the done and stuck aliases now, as a region that gave its aliases
// back does.
void UnmapDoneAliases(PagePool& pool) {
  RemapBarrier::Hold();
  pool.UnmapDoneAliases();
  RemapBarrier::Release();
}

// A page that comes back to the pool while a stuck alias maps it goes back
// only once the alias is unmapped, which ReleaseFree() tries: one the device
// got no access to, and one a copy-on-write short of scratch addresses gave
// back unqueued, after the region and every other holder let go of it. Until
// then it is not pooled: no region can take it.
void StuckAliasesKeepTheirPages() {
  const auto pool = PagePool::ForDevice(0);
  assert(pool->Stats().aliases == 0 && pool->Stats().held_sources == 0);
  {
    // No map-ahead job changes the counts meanwhile. With no region
    // promising rows the pool thread makes no pages; it only gives free ones
    // back, as ReleaseFree() does, so the pooled bytes change only with the
    // page below.
    pool->Drain();
    assert(StateLedger::Process().UnmappedBytes() == 0);
    (void)pool->ReleaseFree(SIZE_MAX);
    const auto pooled = StateLedger::Process().Totals().pooled_bytes;
    hipMemGenericAllocationHandle_t handle{};
    bool recycled = false;
    assert(pool->Acquire(&handle, &recycled));
    access_fault = {.before = 0};
    assert(pool->AliasForCopy(handle) == nullptr);
    fail_unmaps = true;
    assert(pool->SettleRemaps());
    fail_unmaps = false;
    const auto in_use = pool->Stats().pages_in_use;
    pool->Release(handle);
    auto stats = pool->Stats();
    assert(stats.aliases == 1 && stats.held_sources == 1 &&
           stats.pages_in_use == in_use);
    assert(StateLedger::Process().Totals().pooled_bytes == pooled);
    // Giving free pages back to the host tries the unmap again first.
    (void)pool->ReleaseFree(0);
    stats = pool->Stats();
    assert(stats.aliases == 0 && stats.held_sources == 0 &&
           stats.pages_in_use == in_use - 1);
    // The page was pooled once it came back, and is given back with the rest.
    (void)pool->ReleaseFree(SIZE_MAX);
    assert(StateLedger::Process().Totals().pooled_bytes == pooled);
  }
  SharedPages pages;
  if (!Park(pages))
    return;
  constexpr auto rows = SharedPages::kRows;
  std::string error;
  const auto adopted = pages.target->Restore(pages.plan, rows);
  assert(adopted[0] && adopted[1] && pages.target->SettleRemaps(&error));
  // The first page gets its scratch address, the second none in either
  // attempt; the unmap of the first is refused.
  map_fault = {.before = 1, .count = 2};
  fail_unmaps = true;
  assert(!pages.target->PrepareWrite(0, rows, rows, &error));
  map_fault = {};
  fail_unmaps = false;
  assert(pool->Stats().aliases == 1 && pool->Stats().held_sources == 0);
  pages = {};
  assert(pool->Stats().aliases == 1 && pool->Stats().held_sources == 1);
  UnmapDoneAliases(*pool);
  assert(pool->Stats().aliases == 0 && pool->Stats().held_sources == 0);
}

}  // namespace

int main() {
  Check(hipSetDevice(0), "device");
  if (PagePool::ForDevice(0) == nullptr) {
    std::puts("mem_region_fault_test: no demand mapping");
    return 0;
  }
  FailedMapGivesBackUnsettledPages();
  FailedAccessGivesBackPages();
  FailedRestoreAccessLeavesRowsForLoads();
  FailedReplaceAccessGivesBackPages();
  GivenUpWorkFailsItsOwner();
  StuckAliasIsNotHandedOut(hipSuccess);
  StuckAliasIsNotHandedOut(hipErrorNotSupported);
  PartlyUnmappedRunFreesItsAliases();
  StuckAliasesKeepTheirPages();
  std::puts("mem_region_fault_test: ok");
  return 0;
}
