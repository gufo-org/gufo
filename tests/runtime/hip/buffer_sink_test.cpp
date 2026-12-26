// One walk over a load's buffers must request the same bytes from the counter
// as from the allocator, and a buffer taken past the walk must show. Runs on a
// fake HIP that adds up what it hands out.
#include "src/runtime/hip/buffer_sink.hpp"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr std::size_t kMiB = std::size_t{1} << 20;
std::uint64_t device_bytes = 0;
hipError_t next_error = hipSuccess;  // what hipMalloc answers
int failures = 0;

void Expect(bool condition, const char* what) {
  if (condition)
    return;
  std::cerr << "FAILED: " << what << '\n';
  ++failures;
}

/// Requests of both kinds, below and above the runtime's packing limit.
/// `forgotten`: one more buffer that the walk does not ask the sink for.
bool Walk(gufo::hip::BufferSink& sink, std::vector<void*>& loose,
          bool forgotten) {
  void *a = nullptr, *b = nullptr;
  float* pinned = nullptr;
  float* mapped = nullptr;
  bool ok = sink.Take<float>(100) != nullptr;
  ok = ok && sink.Take<std::byte>(3 * kMiB) != nullptr;
  ok = ok && sink.Loose(&a, 5 * kMiB, "loose") &&
       sink.Loose(&b, 2 * kMiB, "loose from the heap", /*heap=*/true) &&
       sink.Pinned(&pinned, 4096, "pinned") &&
       sink.Mapped(&mapped, pinned, "mapped");
  loose.insert(loose.end(), {a, b});
  if (forgotten) {
    void* c = nullptr;
    ok = ok && hipMalloc(&c, 7 * kMiB) == hipSuccess;
    loose.push_back(c);
  }
  return ok && sink.ok();
}

/// Whether the counter's bytes are what the fake runtime gave to the load.
bool Equal(bool forgotten) {
  std::vector<void*> none, owned, loose;
  gufo::hip::CountingSink counter;
  device_bytes = 0;
  Expect(Walk(counter, none, false), "counting succeeds");
  Expect(device_bytes == 0, "counting allocates nothing");

  gufo::hip::HostAllocations host;
  std::string error;
  gufo::hip::AllocatingSink sink(owned, host, &error);
  Expect(Walk(sink, loose, forgotten), "allocating succeeds");
  Expect(sink.bytes() == counter.bytes() &&
             sink.host_bytes() == counter.host_bytes() &&
             counter.host_bytes() == 4096,
         "both sinks add up the same requests");
  for (auto* list : {&owned, &loose})
    for (void* p : *list)
      (void)hipFree(p);
  return device_bytes == counter.bytes();
}

/// Whether a failed request says that the device is lost.
bool Lost(hipError_t error, bool loose) {
  std::vector<void*> owned;
  gufo::hip::HostAllocations host;
  gufo::hip::AllocatingSink sink(owned, host, nullptr);
  void* p = nullptr;
  next_error = error;
  const bool done = loose ? sink.Loose(&p, kMiB, "loose", /*heap=*/true)
                          : sink.Take<std::byte>(kMiB) != nullptr;
  next_error = hipSuccess;
  Expect(!done && !sink.ok(), "a failed request fails the walk");
  return sink.lost();
}

}  // namespace

hipError_t hipMemGetInfo(std::size_t* free, std::size_t* total) {
  *free = *total = std::size_t{64} << 30;
  return hipSuccess;
}
hipError_t hipMalloc(void** pointer, std::size_t bytes) {
  if (next_error != hipSuccess)
    return next_error;
  device_bytes += gufo::hip::DeviceHeapBytes(bytes);
  *pointer = std::malloc(bytes);
  return hipSuccess;
}
hipError_t hipMallocManaged(void**, std::size_t, unsigned) {
  return hipErrorOutOfMemory;
}
hipError_t hipFree(void* pointer) {
  std::free(pointer);
  return hipSuccess;
}
hipError_t hipMemset(void*, int, std::size_t) {
  return hipSuccess;
}
hipError_t hipMemAdvise(const void*, std::size_t, hipMemoryAdvise, int) {
  return hipSuccess;
}
hipError_t hipHostGetDevicePointer(void** device, void* host, unsigned) {
  *device = host;
  return hipSuccess;
}
hipError_t hipGetLastError() {
  return hipSuccess;
}
const char* hipGetErrorString(hipError_t) {
  return "fake error";
}

namespace gufo::hip {
HostAllocations::~HostAllocations() {
  Reset();
}
hipError_t HostAllocations::Allocate(void** pointer, std::size_t bytes,
                                     unsigned) {
  *pointer = std::malloc(bytes);
  allocations_.push_back({*pointer, bytes, -1});
  return hipSuccess;
}
void HostAllocations::Reset() noexcept {
  for (const auto& allocation : allocations_)
    std::free(allocation.data);
  allocations_.clear();
}
}  // namespace gufo::hip

int main() {
  Expect(Equal(false), "the count is what the load allocates");
  Expect(!Equal(true), "a buffer past the walk is found");
  for (const bool loose : {false, true}) {
    Expect(Lost(hipErrorLaunchFailure, loose), "a lost device is told");
    Expect(!Lost(hipErrorOutOfMemory, loose), "full memory loses no device");
  }
  return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
