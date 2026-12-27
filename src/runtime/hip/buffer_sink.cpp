#include "src/runtime/hip/buffer_sink.hpp"

#include "src/runtime/hip/device_error.hpp"
#include "src/runtime/hip/managed_alloc.hpp"

namespace gufo::hip {

void* AllocatingSink::Device(std::size_t bytes) {
  void* p = nullptr;
  const hipError_t status = AllocateDevice(&p, bytes);
  lost_ = lost_ || IsDeviceLoss(status);
  if (Count(status == hipSuccess, bytes)) {
    (void)hipMemset(p, 0, bytes);
  } else {
    p = nullptr;
    if (error_ != nullptr)
      *error_ = "allocation of " + std::to_string(bytes) + " bytes failed";
  }
  device_.push_back(p);
  return p;
}

bool AllocatingSink::PinnedBytes(void** pointer, std::size_t bytes,
                                 const char* what, unsigned flags) {
  const bool done =
      Count(Check(host_.Allocate(pointer, bytes, flags), what), 0);
  host_bytes_ += done ? bytes : 0;
  return done;
}

bool AllocatingSink::MappedView(void** pointer, void* pinned,
                                const char* what) {
  return Count(Check(hipHostGetDevicePointer(pointer, pinned, 0), what), 0);
}

bool AllocatingSink::LooseBytes(void** pointer, std::size_t bytes,
                                const char* what, bool heap) {
  return Count(
      Check(heap ? hipMalloc(pointer, bytes) : AllocateDevice(pointer, bytes),
            what),
      bytes);
}

bool AllocatingSink::Check(hipError_t status, const char* what) {
  if (status == hipSuccess)
    return true;
  lost_ = lost_ || IsDeviceLoss(status);
  if (error_ != nullptr)
    *error_ = std::string(what) + ": " + hipGetErrorString(status);
  return false;
}

bool AllocatingSink::Count(bool done, std::size_t bytes) noexcept {
  ok_ = ok_ && done;
  bytes_ += done ? DeviceHeapBytes(bytes) : 0;
  return done;
}

}  // namespace gufo::hip
