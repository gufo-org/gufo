#ifndef GUFO_CORE_HIP_BUFFER_SINK_HPP_
#define GUFO_CORE_HIP_BUFFER_SINK_HPP_

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

#include "src/runtime/hip/device_error.hpp"
#include "src/runtime/hip/heap_placement.hpp"
#include "src/runtime/hip/host_allocations.hpp"
#include "src/runtime/hip/managed_alloc.hpp"

namespace gufo::hip {

/// Where an engine's load-time buffers come from: the allocator, or a counter
/// that adds up the same requests. One walk serves both, so the announced need
/// cannot miss a buffer the load makes.
class BufferSink {
public:
  BufferSink() = default;
  BufferSink(const BufferSink&) = delete;
  BufferSink& operator=(const BufferSink&) = delete;
  virtual ~BufferSink() = default;

  /// `count` zeroed elements on the device, owned by the sink's owner; null
  /// on failure, which ok() then reports too.
  template<typename T>
  [[nodiscard]] T* Take(std::size_t count) {
    return static_cast<T*>(Device(std::max<std::size_t>(1, count) * sizeof(T)));
  }
  /// Pinned host memory, owned by the sink's owner.
  template<typename T>
  [[nodiscard]] bool Pinned(T** pointer, std::size_t bytes, const char* what,
                            unsigned flags = hipHostMallocDefault) {
    return PinnedBytes(reinterpret_cast<void**>(pointer), bytes, what, flags);
  }
  /// The device's view of Pinned() memory; allocates nothing.
  template<typename T>
  [[nodiscard]] bool Mapped(T** pointer, void* pinned, const char* what) {
    return MappedView(reinterpret_cast<void**>(pointer), pinned, what);
  }
  /// Device memory the caller frees itself, not zeroed. `heap`: from the
  /// device heap only.
  template<typename T>
  [[nodiscard]] bool Loose(T** pointer, std::size_t bytes, const char* what,
                           bool heap = false) {
    return LooseBytes(reinterpret_cast<void**>(pointer), bytes, what, heap);
  }

  [[nodiscard]] bool ok() const noexcept { return ok_; }
  /// A failure lost the device, not only this request (DeviceError::lost).
  [[nodiscard]] bool lost() const noexcept { return lost_; }
  /// GPU memory taken so far, with the runtime's rounding.
  [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
  /// Pinned host memory taken so far.
  [[nodiscard]] std::size_t host_bytes() const noexcept { return host_bytes_; }

protected:
  [[nodiscard]] virtual void* Device(std::size_t bytes) = 0;
  [[nodiscard]] virtual bool PinnedBytes(void** pointer, std::size_t bytes,
                                         const char* what, unsigned flags) = 0;
  [[nodiscard]] virtual bool MappedView(void** pointer, void* pinned,
                                        const char* what) = 0;
  [[nodiscard]] virtual bool LooseBytes(void** pointer, std::size_t bytes,
                                        const char* what, bool heap) = 0;
  bool ok_{true};
  bool lost_{false};
  std::size_t bytes_{0};
  std::size_t host_bytes_{0};
};

class AllocatingSink final : public BufferSink {
public:
  AllocatingSink(std::vector<void*>& device, HostAllocations& host,
                 std::string* error)
      : device_(device), host_(host), error_(error) {}

private:
  void* Device(std::size_t bytes) override {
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
  bool PinnedBytes(void** pointer, std::size_t bytes, const char* what,
                   unsigned flags) override {
    const bool done =
        Count(Check(host_.Allocate(pointer, bytes, flags), what), 0);
    host_bytes_ += done ? bytes : 0;
    return done;
  }
  bool MappedView(void** pointer, void* pinned, const char* what) override {
    return Count(Check(hipHostGetDevicePointer(pointer, pinned, 0), what), 0);
  }
  bool LooseBytes(void** pointer, std::size_t bytes, const char* what,
                  bool heap) override {
    return Count(
        Check(heap ? hipMalloc(pointer, bytes) : AllocateDevice(pointer, bytes),
              what),
        bytes);
  }
  bool Check(hipError_t status, const char* what) {
    if (status == hipSuccess)
      return true;
    lost_ = lost_ || IsDeviceLoss(status);
    if (error_ != nullptr)
      *error_ = std::string(what) + ": " + hipGetErrorString(status);
    return false;
  }
  bool Count(bool done, std::size_t bytes) noexcept {
    ok_ = ok_ && done;
    bytes_ += done ? DeviceHeapBytes(bytes) : 0;
    return done;
  }

  std::vector<void*>& device_;
  HostAllocations& host_;
  std::string* error_;
};

/// Adds up the requests. It never calls the HIP runtime and hands out no
/// memory: Device() returns the address of a byte nobody may touch, so that
/// "is there such a buffer" reads the same as in a load.
class CountingSink final : public BufferSink {
private:
  void* Device(std::size_t bytes) override {
    bytes_ += DeviceHeapBytes(bytes);
    return &nothing_;
  }
  bool PinnedBytes(void**, std::size_t bytes, const char*, unsigned) override {
    host_bytes_ += bytes;
    return true;
  }
  bool MappedView(void**, void*, const char*) override { return true; }
  bool LooseBytes(void**, std::size_t bytes, const char*, bool) override {
    bytes_ += DeviceHeapBytes(bytes);
    return true;
  }

  std::byte nothing_{};
};

}  // namespace gufo::hip

#endif  // GUFO_CORE_HIP_BUFFER_SINK_HPP_
