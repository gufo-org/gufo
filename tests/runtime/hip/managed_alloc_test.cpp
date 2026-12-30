// Weights whose place was decided before other processes filled the device
// heap: the load must go on in managed memory, and the announced need must say
// so. Runs on a fake HIP with a heap of its own.
#include "src/runtime/hip/managed_alloc.hpp"

#include <cstdint>
#include <cstdlib>
#include <iostream>

#include "src/ext/memory_need.hpp"

namespace {

constexpr std::uint64_t kGiB = 1ull << 30;
std::uint64_t heap_free = 0;
std::uint64_t managed = 0;
bool heap_taken = false;
std::uint64_t heap_asked = 0;
std::byte storage;
int failures = 0;

void Expect(bool condition, const char* what) {
  if (condition)
    return;
  std::cerr << "FAILED: " << what << '\n';
  ++failures;
}

}  // namespace

hipError_t hipMemGetInfo(std::size_t* free, std::size_t* total) {
  *free = heap_free;
  *total = 124 * kGiB;
  return hipSuccess;
}
hipError_t hipMalloc(void** pointer, std::size_t bytes) {
  if (heap_taken || bytes > heap_free)
    return hipErrorOutOfMemory;
  heap_free -= bytes;
  heap_asked = bytes;
  *pointer = &storage;
  return hipSuccess;
}
hipError_t hipMallocManaged(void** pointer, std::size_t bytes, unsigned) {
  managed += bytes;
  *pointer = &storage;
  return hipSuccess;
}
hipError_t hipMemAdvise(const void*, std::size_t, hipMemoryAdvise, int) {
  return hipSuccess;
}
hipError_t hipGetLastError() {
  return hipSuccess;
}

namespace {

namespace hip = gufo::hip;
namespace ext = gufo::ext;

// As expert_stream::Store grows its cache before the load completes.
void CacheBesideTheNeed() {
  heap_free = 60 * kGiB;
  ext::AnnounceNeed({.weight_bytes = 40 * kGiB, .buffer_bytes = 2 * kGiB});
  const hip::WeightAllocator weights(40 * kGiB);
  void* pointer = nullptr;
  Expect(weights.Allocate(&pointer, 40 * kGiB) == hipSuccess && managed == 0,
         "the weights go to the heap");
  bool cached = true;
  for (int chunk = 0; chunk < 240; ++chunk)
    cached &= hip::AllocateUncountedManaged(&pointer, 128 << 20) == hipSuccess;
  Expect(cached && managed == 30 * kGiB, "the cache is in managed memory");

  ext::CorrectManaged(hip::ManagedBytes());
  const auto corrected = ext::AnnouncedNeed();
  Expect(corrected && corrected->managed_bytes == 0 &&
             corrected->gpu_bytes() == 42 * kGiB,
         "the cache is no managed part of the need");
  managed = 0;
}

}  // namespace

int main() {
  CacheBesideTheNeed();
  heap_free = 60 * kGiB;
  const hip::WeightAllocator weights(40 * kGiB);
  Expect(weights.placement() == hip::Placement::kMalloc,
         "the weights fit the heap when the place is decided");
  const ext::MemoryNeed need{
      .weight_bytes = 40 * kGiB, .buffer_bytes = 2 * kGiB, .error_bytes = 11};
  ext::AnnounceNeed(need);

  void* pointer = nullptr;
  Expect(weights.Allocate(&pointer, 10 * kGiB) == hipSuccess && managed == 0,
         "the first part goes to the heap");
  heap_free = 5 * kGiB;  // another server took the rest
  Expect(weights.Allocate(&pointer, 30 * kGiB) == hipSuccess &&
             managed == 30 * kGiB,
         "a part that no longer fits goes to managed memory");
  Expect(hip::ManagedBytes() == 30 * kGiB, "managed memory is counted");

  ext::CorrectManaged(hip::ManagedBytes());
  const auto corrected = ext::AnnouncedNeed();
  Expect(corrected && corrected->managed_bytes == 30 * kGiB &&
             corrected->gpu_bytes() == 12 * kGiB,
         "the need names the managed part");
  Expect(corrected && corrected->ready_bytes() == need.ready_bytes(),
         "the whole need stays");
  Expect(corrected && !corrected->error_bytes,
         "a load that was not placed as planned has no error");

  // Weights that were planned as managed and placed so are nothing to correct.
  auto planned = need;
  planned.managed_bytes = 30 * kGiB;
  ext::AnnounceNeed(planned);
  ext::CorrectManaged(hip::ManagedBytes());
  Expect(ext::AnnouncedNeed()->error_bytes == need.error_bytes,
         "a planned place keeps its error");

  hip::CountManaged(1);
  hip::UncountManaged(4096);
  Expect(hip::ManagedBytes() == 30 * kGiB, "managed memory takes whole pages");

  heap_free = 10 * kGiB;
  const hip::WeightAllocator managed_weights(40 * kGiB);
  Expect(managed_weights.placement() == hip::Placement::kManaged &&
             managed_weights.Allocate(&pointer, 8 * kGiB) == hipSuccess &&
             hip::ManagedBytes() == 38 * kGiB,
         "weights placed in managed memory are counted");
  heap_free = hip::kDispatchReserve;
  Expect(hip::AllocateDevice(&pointer, kGiB) == hipSuccess &&
             hip::ManagedBytes() == 39 * kGiB,
         "state that finds the heap short is counted");

  // A session's rollback row: freed while other sessions run, so it must not
  // share a huge page with its neighbour.
  constexpr std::uint64_t kRow = 5985792;
  managed = 0;
  Expect(hip::AllocateDevice(&pointer, kRow) == hipSuccess &&
             managed == 6 << 20 && hip::ManagedBytes() == 39 * kGiB + (6 << 20),
         "state in managed memory takes whole huge pages");
  managed = 0;
  Expect(hip::AllocateDevice(&pointer, 4096) == hipSuccess && managed == 4096,
         "a small buffer takes no whole huge page");
  managed = 0;
  heap_free = hip::kDispatchReserve + 8 * kGiB;
  Expect(hip::AllocateDevice(&pointer, kRow) == hipSuccess && managed == 0 &&
             heap_asked == kRow,
         "the heap is asked for the bytes alone");
  // The heap reads free, then another process takes it.
  heap_taken = true;
  Expect(
      hip::AllocateDevice(&pointer, kRow) == hipSuccess && managed == 6 << 20,
      "state that the heap refuses takes whole huge pages");
  // Weights stay for the server's life, and there are thousands of them.
  managed = 0;
  Expect(
      managed_weights.Allocate(&pointer, kRow) == hipSuccess && managed == kRow,
      "weights take only their pages");
  return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
