// GPU checks of the state pages' failure paths (src/runtime/hip/state_*): HIP
// calls made to fail here (-Wl,--wrap) leave no page mapped that the device
// could reach unsettled, uncleared or without access, a thread learns of the
// work it queued that another call gave up, and a scratch address the driver
// did not unmap is not handed out again, keeps its page from the pool and
// shortens copy runs, also within a write, while one it did unmap is free
// again; so do others' held past the wait for them. HIP calls held up here
// show what another thread's settle finds meanwhile: no copy queued before
// the device may reach its page, no wait for copies that are not its own,
// and a trim that waits for a copy launched into its page; and what a
// request for scratch addresses waiting for that settle still waits for.
// That wait ends while another thread keeps queueing copies, its later
// settles wait for another thread's only while it lasts and some address is
// free to take, and a write waits once for all its runs. A host allocation
// that fails leaves no scratch address taken.
#include <hip/hip_runtime.h>

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <new>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "src/runtime/hip/remap_barrier_device.hpp"
#include "src/runtime/hip/state_page_pool.hpp"
#include "src/runtime/hip/state_region.hpp"
#include "src/runtime/hip/state_shared_page.hpp"
#include "src/runtime/mem/ledger.hpp"
#include "src/runtime/mem/remap_barrier.hpp"

namespace {
// The next host allocation on this thread fails.
thread_local bool fail_next_allocation = false;
}  // namespace

// Inlined, GCC pairs the replacement new with free and warns.
#if defined(__GNUC__)
#define FAULT_TEST_NOINLINE [[gnu::noinline]]
#else
#define FAULT_TEST_NOINLINE
#endif

FAULT_TEST_NOINLINE void* operator new(std::size_t bytes) {
  if (fail_next_allocation) {
    fail_next_allocation = false;
    throw std::bad_alloc();
  }
  if (void* memory = std::malloc(bytes ? bytes : 1))
    return memory;
  throw std::bad_alloc();
}
FAULT_TEST_NOINLINE void operator delete(void* memory) noexcept {
  std::free(memory);
}
FAULT_TEST_NOINLINE void operator delete(void* memory, std::size_t) noexcept {
  std::free(memory);
}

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
// Called in an access change at `access_hook_at` on this thread, before it.
thread_local void* access_hook_at = nullptr;
thread_local void (*access_hook)() = nullptr;
// The next stream wait on this thread waits for `sync_release` first, after
// setting `sync_entered`.
std::atomic<std::thread::id> sync_blocked{};
std::atomic<bool> sync_entered{false}, sync_release{false};
// An unmap that covers this address fails, as for a page still mapped there.
std::atomic<std::uintptr_t> stuck_unmap_at{0};
// When set, the stream waits ('s') and unmaps ('u') of this thread, in order.
thread_local std::string* hip_calls = nullptr;

void WaitFor(const std::atomic<bool>& flag, std::chrono::milliseconds limit) {
  const auto end = std::chrono::steady_clock::now() + limit;
  while (!flag.load() && std::chrono::steady_clock::now() < end)
    std::this_thread::yield();
}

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
  if (access_hook != nullptr && ptr == access_hook_at)
    std::exchange(access_hook, nullptr)();
  return Fails(access_fault) ? hipErrorOutOfMemory
                             : __real_hipMemSetAccess(ptr, size, desc, count);
}
hipError_t __real_hipStreamSynchronize(hipStream_t);
hipError_t __wrap_hipStreamSynchronize(hipStream_t stream) {
  if (hip_calls != nullptr)
    hip_calls->push_back('s');
  auto me = std::this_thread::get_id();
  if (sync_blocked.compare_exchange_strong(me, std::thread::id{})) {
    sync_entered = true;
    WaitFor(sync_release, std::chrono::seconds(10));
  }
  return __real_hipStreamSynchronize(stream);
}
hipError_t __real_hipMemUnmap(void*, std::size_t);
hipError_t __wrap_hipMemUnmap(void* ptr, std::size_t size) {
  if (hip_calls != nullptr)
    hip_calls->push_back('u');
  const auto begin = reinterpret_cast<std::uintptr_t>(ptr);
  if (const std::uintptr_t stuck = stuck_unmap_at;
      stuck != 0 && begin <= stuck && stuck < begin + size)
    return hipErrorInvalidValue;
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
  // No SettleRemaps() follows a failed write: its holds ended with it, and
  // other threads' device work goes on at once.
  const auto start = std::chrono::steady_clock::now();
  std::thread([] { const gufo::mem::DeviceWorkScope work; }).join();
  assert(std::chrono::steady_clock::now() - start <
         RemapBarrier::kHoldLimit / 2);
  assert(pages.target->mapped_bytes() == 0 &&
         pages.target->backed_rows() == 0 &&
         PagePool::ForDevice(0)->Stats().fixups == 0);
  assert(pages.target->SettleRemaps(&error) &&
         pages.target->Ensure(rows, &error));
  assert(WordsAre(pages.target->data(), rows * kRowBytes, 0));
}

// What ReplaceQueuesAfterAccess() saw in the rewrite's access change.
std::atomic<std::size_t> fixups_at_access{0};
std::atomic<bool> settled_at_access{false};

// A rewrite queues its copies only once the device may reach the pages
// they fill: a SettleRemaps() another thread runs before the access change
// finds none of them, and they run in the rewrite's own call.
void ReplaceQueuesAfterAccess() {
  SharedPages pages;
  if (!Park(pages))
    return;
  constexpr auto rows = SharedPages::kRows;
  std::string error;
  Check(hipMemset(pages.source->data(), 0x6b, rows * kRowBytes), "fill rows");
  Check(hipDeviceSynchronize(), "fill rows");
  const auto adopted = pages.target->Restore(pages.plan, rows);
  assert(adopted[0] && adopted[1] && pages.target->SettleRemaps(&error));
  access_hook_at = pages.target->data();
  access_hook = [] {
    fixups_at_access = PagePool::ForDevice(0)->Stats().fixups;
    std::thread settler([] {
      Check(hipSetDevice(0), "settler device");
      settled_at_access = PagePool::ForDevice(0)->SettleRemaps();
    });
    settler.join();
  };
  // Both pages keep their rows: one run of copies.
  const bool prepared = pages.target->PrepareWrite(0, rows, rows, &error);
  assert(access_hook == nullptr);
  access_hook_at = nullptr;
  assert(fixups_at_access == 0 && settled_at_access && prepared);
  assert(PagePool::ForDevice(0)->Stats().fixups == 2);
  assert(pages.target->SettleRemaps(&error));
  assert(pages.target->shared_pages() == 0);
  assert(WordsAre(pages.target->data(), rows * kRowBytes, 0x6b6b6b6bu));
}

// While one thread's SettleRemaps() waits for the copies it runs, another
// thread's call waits for it only when it may run work of its own: a thread
// with none queued returns at once, and the thread that queued the copies
// returns only after they ran.
void SettleWaitsOnlyForOwnWork() {
  SharedPages pages;
  if (!Park(pages))
    return;
  const auto pool = PagePool::ForDevice(0);
  constexpr auto rows = SharedPages::kRows;
  std::string error;
  Check(hipMemset(pages.source->data(), 0x2d, rows * kRowBytes), "fill rows");
  Check(hipDeviceSynchronize(), "fill rows");
  const auto adopted = pages.target->Restore(pages.plan, rows);
  assert(adopted[0] && adopted[1] && pages.target->SettleRemaps(&error));
  assert(pages.target->PrepareWrite(0, rows, rows, &error));
  sync_entered = false;
  sync_release = false;
  std::thread settler([&] {
    Check(hipSetDevice(0), "settler device");
    sync_blocked = std::this_thread::get_id();
    assert(pool->SettleRemaps());
  });
  WaitFor(sync_entered, std::chrono::seconds(5));
  assert(sync_entered);
  std::atomic<bool> idle_done{false};
  std::thread idle([&] {
    Check(hipSetDevice(0), "idle device");
    assert(pool->SettleRemaps());
    idle_done = true;
  });
  WaitFor(idle_done, std::chrono::seconds(2));
  const bool idle_returned = idle_done;
  std::thread releaser([] {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    sync_release = true;
  });
  assert(pages.target->SettleRemaps(&error));
  const bool released = sync_release;
  sync_release = true;
  releaser.join();
  idle.join();
  settler.join();
  assert(idle_returned && released);
  assert(pool->Stats().fixups == 0);
  assert(WordsAre(pages.target->data(), rows * kRowBytes, 0x2d2d2d2du));
}

// A region that unmaps a page while another thread's SettleRemaps() waits
// for the copy it launched into it waits for that copy before the unmap.
// The settle lets go of the dropped copy without queueing it again.
void TrimAfterLaunchWaitsForTheCopy() {
  SharedPages pages;
  if (!Park(pages))
    return;
  const auto pool = PagePool::ForDevice(0);
  constexpr auto rows = SharedPages::kRows;
  std::string error;
  Check(hipMemset(pages.source->data(), 0x37, rows * kRowBytes), "fill rows");
  Check(hipDeviceSynchronize(), "fill rows");
  const auto adopted = pages.target->Restore(pages.plan, rows);
  assert(adopted[0] && adopted[1] && pages.target->SettleRemaps(&error));
  assert(pages.target->PrepareWrite(0, rows, rows, &error));
  assert(pool->Stats().fixups == 2);
  sync_entered = false;
  sync_release = false;
  std::thread settler([&] {
    Check(hipSetDevice(0), "settler device");
    sync_blocked = std::this_thread::get_id();
    assert(pool->SettleRemaps());
  });
  // Both copies launched: the settle waits for them.
  WaitFor(sync_entered, std::chrono::seconds(5));
  assert(sync_entered);
  std::string calls;
  hip_calls = &calls;
  pages.target->TrimTo(kRowsPerPage);
  hip_calls = nullptr;
  sync_release = true;
  settler.join();
  assert(calls.find('u') != std::string::npos &&
         calls.find('s') < calls.find('u'));
  assert(pool->Stats().fixups == 0 && pool->Stats().aliases == 0);
  assert(pages.target->SettleRemaps(&error));
  assert(WordsAre(pages.target->data(), kRowsPerPage * kRowBytes, 0x37373737u));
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
  auto alias = pool->AliasForCopy(first);
  assert(alias);
  const std::byte* const stuck = alias.data();
  alias.Return();
  fail_unmaps = true;
  access_query_answer.store(query);
  assert(pool->SettleRemaps());
  fail_unmaps = false;
  access_query_answer.store(hipSuccess);
  assert(pool->Stats().aliases == 1);
  auto next = pool->AliasForCopy(second);
  assert(next && next.data() != stuck);
  next.Return();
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
  auto a = pool->AliasForCopy(first);
  auto b = pool->AliasForCopy(second);
  assert(a && b.data() == a.data() + kPageBytes);
  a.Return();
  b.Return();
  fail_runs_partway = true;
  assert(pool->SettleRemaps());
  fail_runs_partway = false;
  assert(pool->Stats().aliases == 0);
  pool->Release(first);
  pool->Release(second);
}

// A stuck scratch address shortens copy runs instead of failing them: a
// write that copies 64 pages runs as 63 and 1 at once. Asking for more
// scratch addresses than are not stuck gets those at once, without the wait
// for other threads'.
void StuckAliasShortensCopyRuns() {
  const auto park = gufo::mem::PagePark::ForDevice(0);
  if (!park)
    return;
  const auto pool = PagePool::ForDevice(0);
  assert(pool->Stats().aliases == 0);
  constexpr std::size_t pages = PagePool::kScratchPages;
  constexpr std::size_t rows = pages * kRowsPerPage;
  std::string error;
  const RegionShape shape{.row_bytes = kRowBytes, .rows = rows};
  auto source = Region::Create(shape, &error);
  auto target = Region::Create(shape, &error);
  assert(source && target && source->Ensure(rows, &error));
  Check(hipMemset(source->data(), 0x4e, rows * kRowBytes), "fill rows");
  Check(hipDeviceSynchronize(), "fill rows");
  std::vector<std::shared_ptr<gufo::mem::ParkedPage>> parked;
  std::vector<std::shared_ptr<gufo::mem::SharedPage>> plan;
  for (std::size_t p = 0; p < pages; ++p) {
    parked.push_back(park->Park(source->Share(p, (p + 1) * kPageBytes)));
    assert(parked.back());
    plan.push_back(parked.back()->page());
  }
  (void)target->Restore(plan, rows);
  assert(target->SettleRemaps(&error) && target->shared_pages() == pages);
  hipMemGenericAllocationHandle_t handle{};
  bool recycled = false;
  assert(pool->Acquire(&handle, &recycled));
  auto alias = pool->AliasForCopy(handle);
  assert(alias);
  alias.Return();
  fail_unmaps = true;
  assert(pool->SettleRemaps());
  fail_unmaps = false;
  assert(pool->Stats().aliases == 1 && pool->CopyRunLimit() == pages - 1);
  auto start = std::chrono::steady_clock::now();
  const std::vector<hipMemGenericAllocationHandle_t> all(pages, handle);
  assert(pool->AliasesForCopy(all).size() == pages - 1);
  assert(std::chrono::steady_clock::now() - start < PagePool::kAliasWait / 2);
  start = std::chrono::steady_clock::now();
  assert(target->PrepareWrite(0, rows, rows, &error));
  assert(std::chrono::steady_clock::now() - start < PagePool::kAliasWait / 2);
  assert(target->SettleRemaps(&error) && target->shared_pages() == 0);
  assert(WordsAre(target->data(), rows * kRowBytes, 0x4e4e4e4eu));
  // A call that ran work unmapped the stuck one too.
  assert(pool->Stats().aliases == 0);
  pool->Release(handle);
}

// 128 pages of `source`, filled with `fill`, in the park, and a `target`
// whose rows all share them, as after a restore. False without a park.
struct ParkedRows {
  static constexpr std::size_t kPages = 2 * PagePool::kScratchPages;
  static constexpr std::size_t kRows = kPages * kRowsPerPage;
  std::shared_ptr<Region> source, target;
  std::vector<std::shared_ptr<gufo::mem::ParkedPage>> parked;
};

bool ParkRows(int fill, ParkedRows& rows) {
  const auto park = gufo::mem::PagePark::ForDevice(0);
  if (!park)
    return false;
  std::string error;
  const RegionShape shape{.row_bytes = kRowBytes, .rows = ParkedRows::kRows};
  rows.source = Region::Create(shape, &error);
  rows.target = Region::Create(shape, &error);
  assert(rows.source && rows.target &&
         rows.source->Ensure(ParkedRows::kRows, &error));
  Check(hipMemset(rows.source->data(), fill, ParkedRows::kRows * kRowBytes),
        "fill rows");
  Check(hipDeviceSynchronize(), "fill rows");
  std::vector<std::shared_ptr<gufo::mem::SharedPage>> plan;
  for (std::size_t p = 0; p < ParkedRows::kPages; ++p) {
    rows.parked.push_back(
        park->Park(rows.source->Share(p, (p + 1) * kPageBytes)));
    assert(rows.parked.back());
    plan.push_back(rows.parked.back()->page());
  }
  (void)rows.target->Restore(plan, ParkedRows::kRows);
  assert(rows.target->SettleRemaps(&error) &&
         rows.target->shared_pages() == ParkedRows::kPages);
  return true;
}

// A scratch address whose unmap the driver refuses within a write, in the
// settle that frees the aliases for its next run, shortens that run instead
// of failing it: a write that copies 128 pages runs as 64, 63 and 1, at
// once.
void StuckWithinWriteShortensTheRun() {
  const auto pool = PagePool::ForDevice(0);
  assert(pool->Stats().aliases == 0);
  ParkedRows parked;
  if (!ParkRows(0x5a, parked))
    return;
  const auto& target = parked.target;
  constexpr std::size_t rows = ParkedRows::kRows;
  std::string error;
  // The first scratch address: the write's first run takes it too.
  hipMemGenericAllocationHandle_t handle{};
  bool recycled = false;
  assert(pool->Acquire(&handle, &recycled));
  auto alias = pool->AliasForCopy(handle);
  assert(alias);
  const auto first = reinterpret_cast<std::uintptr_t>(alias.data());
  alias.Return();
  assert(pool->SettleRemaps() && pool->Stats().aliases == 0);
  pool->Release(handle);
  stuck_unmap_at = first;
  const auto start = std::chrono::steady_clock::now();
  const bool prepared = target->PrepareWrite(0, rows, rows, &error);
  const auto took = std::chrono::steady_clock::now() - start;
  const auto limit = pool->CopyRunLimit();
  stuck_unmap_at = 0;
  assert(prepared && took < PagePool::kAliasWait / 2);
  assert(limit == PagePool::kScratchPages - 1);
  assert(target->SettleRemaps(&error) && target->shared_pages() == 0);
  assert(WordsAre(target->data(), rows * kRowBytes, 0x5a5a5a5au));
  // A call that ran work unmapped the stuck one too.
  assert(pool->Stats().aliases == 0);
}

// Scratch addresses another thread still holds once the wait for them ran
// out leave a request those free: a copy run goes on shorter instead of
// failing.
void TakesFreeAliasesAfterTheWait() {
  const auto pool = PagePool::ForDevice(0);
  assert(pool->SettleRemaps() && pool->Stats().aliases == 0);
  hipMemGenericAllocationHandle_t handle{};
  bool recycled = false;
  assert(pool->Acquire(&handle, &recycled));
  std::vector<PagePool::CopySource> held;
  std::thread([&] {
    Check(hipSetDevice(0), "holder device");
    held = pool->AliasesForCopy(
        std::vector<hipMemGenericAllocationHandle_t>(2, handle));
  }).join();
  assert(held.size() == 2);
  const std::vector<hipMemGenericAllocationHandle_t> all(
      PagePool::kScratchPages, handle);
  const auto start = std::chrono::steady_clock::now();
  auto got = pool->AliasesForCopy(all);
  const auto took = std::chrono::steady_clock::now() - start;
  assert(got.size() == PagePool::kScratchPages - 2 &&
         took >= PagePool::kAliasWait);
  got.clear();
  held.clear();
  assert(pool->SettleRemaps() && pool->Stats().aliases == 0);
  pool->Release(handle);
}

// The wait for other threads' scratch addresses leaves out the settles that
// free them: a request that first waits longer than PagePool::kAliasWait
// for another thread's settle still waits for the address a third thread
// gives back after it.
void AliasWaitLeavesOutSettles() {
  const auto pool = PagePool::ForDevice(0);
  assert(pool->SettleRemaps() && pool->Stats().aliases == 0);
  hipMemGenericAllocationHandle_t handle{};
  bool recycled = false;
  assert(pool->Acquire(&handle, &recycled));
  auto held = pool->AliasForCopy(handle);
  assert(held);
  void* target = nullptr;
  Check(hipMalloc(&target, kPageBytes), "clear target");
  sync_entered = false;
  sync_release = false;
  std::thread settler([&] {
    Check(hipSetDevice(0), "settler device");
    pool->QueueClear(static_cast<std::byte*>(target), kPageBytes);
    sync_blocked = std::this_thread::get_id();
    assert(pool->SettleRemaps());
  });
  WaitFor(sync_entered, std::chrono::seconds(5));
  assert(sync_entered);
  std::size_t got = 0;
  std::thread asker([&] {
    Check(hipSetDevice(0), "asker device");
    got = pool->AliasesForCopy(std::vector<hipMemGenericAllocationHandle_t>(
                                   PagePool::kScratchPages, handle))
              .size();
  });
  std::this_thread::sleep_for(PagePool::kAliasWait +
                              std::chrono::milliseconds(50));
  sync_release = true;
  settler.join();
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  held.Return();
  asker.join();
  assert(got == PagePool::kScratchPages);
  assert(pool->SettleRemaps() && pool->Stats().aliases == 0 &&
         pool->Stats().fixups == 0);
  Check(hipFree(target), "free clear target");
  pool->Release(handle);
}

// The wait for scratch addresses ends also while another thread keeps
// queueing copies with one more held: the settles after the first count
// against it, and the call takes the addresses free then. The other thread
// leaves half of them free, as it would by not asking for addresses at all:
// one thread per process asks, and a second one that took the last free
// ones just before the wait ran out would leave this call none.
void AliasWaitEndsUnderSteadyQueueing() {
  const auto pool = PagePool::ForDevice(0);
  assert(pool->SettleRemaps() && pool->Stats().aliases == 0);
  hipMemGenericAllocationHandle_t handle{};
  bool recycled = false;
  assert(pool->Acquire(&handle, &recycled));
  void* target = nullptr;
  Check(hipMalloc(&target, kPageBytes), "copy target");
  std::atomic<bool> stop{false}, holding{false};
  std::thread queuer([&] {
    Check(hipSetDevice(0), "queuer device");
    auto held = pool->AliasForCopy(handle);
    assert(held);
    holding = true;
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!stop && std::chrono::steady_clock::now() < end) {
      if (pool->Stats().aliases >= PagePool::kScratchPages / 2) {
        std::this_thread::yield();
        continue;
      }
      auto next = pool->AliasForCopy(handle);
      if (!next)
        continue;
      pool->QueueCopy(static_cast<std::byte*>(target), std::move(held),
                      nullptr);
      held = std::move(next);
    }
    held = {};
    assert(pool->SettleRemaps());
  });
  WaitFor(holding, std::chrono::seconds(5));
  assert(holding);
  const std::vector<hipMemGenericAllocationHandle_t> all(
      PagePool::kScratchPages, handle);
  const auto start = std::chrono::steady_clock::now();
  auto got = pool->AliasesForCopy(all);
  const auto took = std::chrono::steady_clock::now() - start;
  stop = true;
  queuer.join();
  assert(!got.empty() && took < 4 * PagePool::kAliasWait);
  got.clear();
  assert(pool->SettleRemaps() && pool->Stats().aliases == 0 &&
         pool->Stats().fixups == 0);
  Check(hipFree(target), "free copy target");
  pool->Release(handle);
}

// Until one AliasesForCopy() call waits for other threads' aliases, past
// its first settle.
void WaitForAliasWait(const PagePool& pool) {
  const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (pool.Stats().alias_waits == 0 &&
         std::chrono::steady_clock::now() < end)
    std::this_thread::yield();
  assert(pool.Stats().alias_waits == 1);
}

// A later settle of a request for scratch addresses waits for another
// thread's settle only while the request's wait lasts: with that settle held
// up in its stream wait, the request takes the 63 addresses free once the
// wait ran out instead of waiting for the settle to end.
void LaterSettleWaitsOnlyWhileTheWaitLasts() {
  const auto pool = PagePool::ForDevice(0);
  assert(pool->SettleRemaps() && pool->Stats().aliases == 0);
  hipMemGenericAllocationHandle_t handle{};
  bool recycled = false;
  assert(pool->Acquire(&handle, &recycled));
  auto held = pool->AliasForCopy(handle);
  assert(held);
  void* target = nullptr;
  Check(hipMalloc(&target, kPageBytes), "clear target");
  std::size_t got = 0;
  std::atomic<bool> asked{false};
  std::thread asker([&] {
    Check(hipSetDevice(0), "asker device");
    got = pool->AliasesForCopy(std::vector<hipMemGenericAllocationHandle_t>(
                                   PagePool::kScratchPages, handle))
              .size();
    asked = true;
  });
  // Past its first settle, the request waits for the held alias.
  WaitForAliasWait(*pool);
  // Then another thread's settle, held up in its stream wait.
  sync_entered = false;
  sync_release = false;
  std::thread settler([&] {
    Check(hipSetDevice(0), "settler device");
    pool->QueueClear(static_cast<std::byte*>(target), kPageBytes);
    sync_blocked = std::this_thread::get_id();
    assert(pool->SettleRemaps());
  });
  WaitFor(sync_entered, std::chrono::seconds(5));
  assert(sync_entered);
  // Wakes the request for a settle that would wait for that one.
  held.Return();
  WaitFor(asked, std::chrono::seconds(2));
  const bool before_release = asked;
  sync_release = true;
  settler.join();
  asker.join();
  assert(before_release && got == PagePool::kScratchPages - 1);
  assert(pool->SettleRemaps() && pool->Stats().aliases == 0 &&
         pool->Stats().fixups == 0);
  Check(hipFree(target), "free clear target");
  pool->Release(handle);
}

// With no scratch address free, a later settle of a request waits for
// another thread's settle to the end, however long: giving up would leave
// nothing to take, and the aliases that settle frees serve the request.
void LaterSettleWaitsWhenNoneIsFree() {
  const auto pool = PagePool::ForDevice(0);
  assert(pool->SettleRemaps() && pool->Stats().aliases == 0);
  hipMemGenericAllocationHandle_t handle{};
  bool recycled = false;
  assert(pool->Acquire(&handle, &recycled));
  auto held = pool->AliasesForCopy(std::vector<hipMemGenericAllocationHandle_t>(
      PagePool::kScratchPages, handle));
  assert(held.size() == PagePool::kScratchPages);
  void* target = nullptr;
  Check(hipMalloc(&target, kPageBytes), "copy target");
  constexpr std::size_t kWanted = 4;
  std::size_t got = 0;
  std::atomic<bool> asked{false};
  std::thread asker([&] {
    Check(hipSetDevice(0), "asker device");
    got = pool->AliasesForCopy(
                  std::vector<hipMemGenericAllocationHandle_t>(kWanted, handle))
              .size();
    asked = true;
  });
  WaitForAliasWait(*pool);
  // Another thread's settle, held up in its stream wait with a clear of its
  // own, before this thread queues the copies that read every alias.
  sync_entered = false;
  sync_release = false;
  std::thread settler([&] {
    Check(hipSetDevice(0), "settler device");
    pool->QueueClear(static_cast<std::byte*>(target), kPageBytes);
    sync_blocked = std::this_thread::get_id();
    assert(pool->SettleRemaps());
  });
  WaitFor(sync_entered, std::chrono::seconds(5));
  assert(sync_entered);
  for (auto& source : held)
    pool->QueueCopy(static_cast<std::byte*>(target), std::move(source),
                    nullptr);
  held.clear();
  // Longer than the request's whole wait.
  WaitFor(asked, PagePool::kAliasWait + PagePool::kAliasWait / 2);
  const bool before_release = asked;
  sync_release = true;
  settler.join();
  asker.join();
  assert(!before_release && got == kWanted);
  assert(pool->SettleRemaps() && pool->Stats().aliases == 0 &&
         pool->Stats().fixups == 0);
  Check(hipFree(target), "free copy target");
  pool->Release(handle);
}

// A write waits for scratch addresses other threads hold once, not once per
// run: with one held throughout, a write that copies 128 pages waits
// PagePool::kAliasWait in all and runs as 63, 63 and 2.
void WriteSharesTheAliasWait() {
  const auto pool = PagePool::ForDevice(0);
  assert(pool->Stats().aliases == 0);
  ParkedRows parked;
  if (!ParkRows(0x29, parked))
    return;
  constexpr std::size_t rows = ParkedRows::kRows;
  hipMemGenericAllocationHandle_t handle{};
  bool recycled = false;
  assert(pool->Acquire(&handle, &recycled));
  PagePool::CopySource held;
  std::thread([&] {
    Check(hipSetDevice(0), "holder device");
    held = pool->AliasForCopy(handle);
  }).join();
  assert(held);
  std::string error;
  const auto start = std::chrono::steady_clock::now();
  const bool prepared = parked.target->PrepareWrite(0, rows, rows, &error);
  const auto took = std::chrono::steady_clock::now() - start;
  held = {};
  assert(prepared && took >= PagePool::kAliasWait &&
         took < PagePool::kAliasWait + PagePool::kAliasWait / 2);
  assert(parked.target->SettleRemaps(&error) &&
         parked.target->shared_pages() == 0);
  assert(WordsAre(parked.target->data(), rows * kRowBytes, 0x29292929u));
  assert(pool->SettleRemaps() && pool->Stats().aliases == 0);
  pool->Release(handle);
}

// A call within a map or a write runs none of the queued work, and the
// barrier only while a remap is pending: another thread's clear waits for
// that thread's SettleRemaps().
void SettleBarrierLeavesQueuedWork() {
  const auto pool = PagePool::ForDevice(0);
  void* target = nullptr;
  Check(hipMalloc(&target, kPageBytes), "clear target");
  Check(hipMemset(target, 0x11, kPageBytes), "fill clear target");
  Check(hipDeviceSynchronize(), "fill clear target");
  assert(pool->SettleRemaps() && !RemapBarrier::Pending());
  pool->QueueClear(static_cast<std::byte*>(target), kPageBytes);
  const auto settles = RemapBarrier::Stats().settles;
  bool other = false;
  std::thread([&] {
    Check(hipSetDevice(0), "other device");
    other = pool->SettleBarrier();
  }).join();
  assert(other && pool->Stats().fixups == 1 &&
         RemapBarrier::Stats().settles == settles);
  RemapBarrier::NoteRemap();
  other = false;
  std::thread([&] {
    Check(hipSetDevice(0), "other device");
    other = pool->SettleBarrier();
  }).join();
  assert(other && !RemapBarrier::Pending() && pool->Stats().fixups == 1 &&
         RemapBarrier::Stats().settles == settles + 1);
  assert(pool->SettleRemaps() && pool->Stats().fixups == 0);
  assert(WordsAre(target, kPageBytes, 0));
  Check(hipFree(target), "free clear target");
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
    assert(!pool->AliasForCopy(handle));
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
  // The first page gets its scratch address, the second none; the unmap of
  // the first is refused.
  map_fault = {.before = 1};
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

// A page that two given-back aliases map comes back only once both are
// unmapped: the first one's unmap hands it to the second, whose unmap the
// driver refused.
void PageWaitsForEveryAlias() {
  const auto pool = PagePool::ForDevice(0);
  assert(pool->Stats().aliases == 0 && pool->Stats().held_sources == 0);
  // As in StuckAliasesKeepTheirPages(): only the page below changes the
  // pooled bytes.
  pool->Drain();
  assert(StateLedger::Process().UnmappedBytes() == 0);
  (void)pool->ReleaseFree(SIZE_MAX);
  const auto pooled = StateLedger::Process().Totals().pooled_bytes;
  hipMemGenericAllocationHandle_t handle{};
  bool recycled = false;
  assert(pool->Acquire(&handle, &recycled));
  auto both = pool->AliasesForCopy(
      std::vector<hipMemGenericAllocationHandle_t>(2, handle));
  assert(both.size() == 2);
  stuck_unmap_at = reinterpret_cast<std::uintptr_t>(both[1].data());
  both.clear();
  const auto in_use = pool->Stats().pages_in_use;
  pool->Release(handle);
  auto stats = pool->Stats();
  assert(stats.aliases == 2 && stats.held_sources == 1 &&
         stats.pages_in_use == in_use);
  UnmapDoneAliases(*pool);
  stats = pool->Stats();
  assert(stats.aliases == 1 && stats.held_sources == 1 &&
         stats.pages_in_use == in_use);
  assert(StateLedger::Process().Totals().pooled_bytes == pooled);
  stuck_unmap_at = 0;
  UnmapDoneAliases(*pool);
  stats = pool->Stats();
  assert(stats.aliases == 0 && stats.held_sources == 0 &&
         stats.pages_in_use == in_use - 1);
  (void)pool->ReleaseFree(SIZE_MAX);
  assert(StateLedger::Process().Totals().pooled_bytes == pooled);
}

// A host allocation that fails leaves no scratch address taken: in
// AliasesForCopy() before it takes one, and in QueueCopy() before the queued
// work takes the alias, which goes back (here on a thread that queues for
// the first time, so that its first allocation is the one that fails).
void AllocationFailureTakesNoAlias() {
  const auto pool = PagePool::ForDevice(0);
  assert(pool->Stats().aliases == 0);
  std::vector<hipMemGenericAllocationHandle_t> handles(2);
  for (auto& handle : handles) {
    bool recycled = false;
    assert(pool->Acquire(&handle, &recycled));
  }
  bool threw = false;
  fail_next_allocation = true;
  try {
    (void)pool->AliasesForCopy(handles);
  } catch (const std::bad_alloc&) {
    threw = true;
  }
  fail_next_allocation = false;
  assert(threw && pool->Stats().aliases == 0);
  std::byte* target = nullptr;
  Check(hipMalloc(&target, kPageBytes), "copy target");
  threw = false;
  std::thread([&] {
    Check(hipSetDevice(0), "queuer device");
    auto source = pool->AliasForCopy(handles[0]);
    assert(source);
    fail_next_allocation = true;
    try {
      pool->QueueCopy(target, std::move(source), nullptr);
    } catch (const std::bad_alloc&) {
      threw = true;
    }
    fail_next_allocation = false;
  }).join();
  assert(threw && pool->Stats().fixups == 0);
  // Given back: the next call unmaps it.
  assert(pool->SettleRemaps() && pool->Stats().aliases == 0);
  assert(pool->CopyRunLimit() == PagePool::kScratchPages);
  Check(hipFree(target), "free copy target");
  for (const auto handle : handles)
    pool->Release(handle);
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
  ReplaceQueuesAfterAccess();
  SettleWaitsOnlyForOwnWork();
  TrimAfterLaunchWaitsForTheCopy();
  GivenUpWorkFailsItsOwner();
  StuckAliasIsNotHandedOut(hipSuccess);
  StuckAliasIsNotHandedOut(hipErrorNotSupported);
  PartlyUnmappedRunFreesItsAliases();
  StuckAliasShortensCopyRuns();
  StuckWithinWriteShortensTheRun();
  TakesFreeAliasesAfterTheWait();
  AliasWaitLeavesOutSettles();
  AliasWaitEndsUnderSteadyQueueing();
  LaterSettleWaitsOnlyWhileTheWaitLasts();
  LaterSettleWaitsWhenNoneIsFree();
  WriteSharesTheAliasWait();
  SettleBarrierLeavesQueuedWork();
  StuckAliasesKeepTheirPages();
  PageWaitsForEveryAlias();
  AllocationFailureTakesNoAlias();
  std::puts("mem_region_fault_test: ok");
  return 0;
}
