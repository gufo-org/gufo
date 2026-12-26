#include "src/families/qwen/eager/program_run.hpp"

#include <atomic>
#include <stdexcept>
#include <string>
#include <utility>

namespace gufo::qwen::eager {
namespace {

void RequireHip(hipError_t status, const char* operation) {
  if (status != hipSuccess)
    throw std::runtime_error(std::string("Qwen program: ") + operation + ": " +
                             hipGetErrorString(status));
}

}  // namespace

ProgramRun::~ProgramRun() {
  if (stopped_ != nullptr)
    (void)hipHostFree(stopped_);
}

bool ProgramRun::Create(ProgramCounters* counters) {
  counters_ = counters;
  if (stopped_ != nullptr)
    return true;
  void* host = nullptr;
  void* device = nullptr;
  if (hipHostMalloc(&host, sizeof(std::uint32_t), hipHostMallocCoherent) !=
      hipSuccess)
    return false;
  if (hipHostGetDevicePointer(&device, host, 0) != hipSuccess) {
    (void)hipHostFree(host);
    return false;
  }
  stopped_ = static_cast<std::uint32_t*>(host);
  device_stopped_ = static_cast<std::uint32_t*>(device);
  *stopped_ = 0;
  return true;
}

void ProgramRun::Start(Dispatch dispatch, hipStream_t stream) {
  dispatch_ = std::move(dispatch);
  std::atomic_ref(*stopped_).store(0, std::memory_order_relaxed);
  started_at_ = 0;
  launches_ = 0;
  RequireHip(hipMemsetAsync(counters_, 0, sizeof(ProgramCounters), stream),
             "clear counters");
  Launch();
}

void ProgramRun::Launch() {
  dispatch_({.stopped = device_stopped_,
             .polls = limits_.polls,
             .delay = limits_.delay});
  ++launches_;
}

bool ProgramRun::Continue(hipStream_t stream) {
  if (std::atomic_ref(*stopped_).load(std::memory_order_acquire) == 0)
    return false;
  RequireHip(hipMemcpyAsync(&next_, counters_, sizeof(next_),
                            hipMemcpyDeviceToHost, stream),
             "read counters");
  RequireHip(hipStreamSynchronize(stream), "read counters");
  const auto completed = static_cast<std::uint32_t>(next_.progress);
  // Every launch completes the first stage it finds, which waits for nothing.
  if (completed <= started_at_)
    throw std::runtime_error("Qwen program made no progress");
  if (launches_ >= limits_.max_launches)
    throw std::runtime_error(
        "Qwen program stopped too often: the GPU held back workgroups");
  std::atomic_ref(*stopped_).store(0, std::memory_order_relaxed);
  started_at_ = completed;
  next_.claimed = completed;
  next_.progress = completed;
  RequireHip(hipMemcpyAsync(counters_, &next_, sizeof(next_),
                            hipMemcpyHostToDevice, stream),
             "continue");
  Launch();
  return true;
}

}  // namespace gufo::qwen::eager
