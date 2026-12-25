#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_BUFFER_SINK_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_BUFFER_SINK_HPP_

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/executor_internal.hpp"
#include "src/runtime/hip/host_allocations.hpp"
#include "src/runtime/hip/managed_alloc.hpp"

namespace gufo::models::qwen4exp::rocm {

/// Where the executor's load-time buffers come from (Executor::TakeBuffers).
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
  /// Bytes requested so far, device and pinned host together.
  [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }

protected:
  [[nodiscard]] virtual void* Device(std::size_t bytes) = 0;
  [[nodiscard]] virtual bool PinnedBytes(void** pointer, std::size_t bytes,
                                         const char* what, unsigned flags) = 0;
  [[nodiscard]] virtual bool MappedView(void** pointer, void* pinned,
                                        const char* what) = 0;
  [[nodiscard]] virtual bool LooseBytes(void** pointer, std::size_t bytes,
                                        const char* what, bool heap) = 0;
  bool ok_{true};
  std::size_t bytes_{0};
};

class AllocatingSink final : public BufferSink {
public:
  AllocatingSink(std::vector<void*>& device, hip::HostAllocations& host,
                 std::string* error)
      : device_(device), host_(host), error_(error) {}

private:
  void* Device(std::size_t bytes) override {
    void* p = Alloc<std::byte>(device_, bytes, error_);
    Count(p != nullptr, bytes);
    return p;
  }
  bool PinnedBytes(void** pointer, std::size_t bytes, const char* what,
                   unsigned flags) override {
    return Count(Check(host_.Allocate(pointer, bytes, flags), what, error_),
                 bytes);
  }
  bool MappedView(void** pointer, void* pinned, const char* what) override {
    return Count(
        Check(hipHostGetDevicePointer(pointer, pinned, 0), what, error_), 0);
  }
  bool LooseBytes(void** pointer, std::size_t bytes, const char* what,
                  bool heap) override {
    return Count(Check(heap ? hipMalloc(pointer, bytes)
                            : hip::AllocateDevice(pointer, bytes),
                       what, error_),
                 bytes);
  }
  bool Count(bool done, std::size_t bytes) noexcept {
    ok_ = ok_ && done;
    bytes_ += done ? bytes : 0;
    return done;
  }

  std::vector<void*>& device_;
  hip::HostAllocations& host_;
  std::string* error_;
};

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_BUFFER_SINK_HPP_
