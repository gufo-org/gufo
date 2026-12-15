#include "src/serving/launch/serve_process.hpp"

#include <csignal>
#include <cstdlib>
#include <exception>
#include <sstream>
#include <thread>
#include <utility>

#include "src/ext/host_budget.hpp"
#include "src/runtime/diagnostics/linux_sysfs.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/runtime/mem/ledger.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime_api.h>
#endif

namespace gufo::server {
namespace {

/// GPU memory at a failed load, after its partial allocations are freed.
/// On Linux the runtime's free bytes are what the kernel still lets this
/// process map (GTT, TTM and the system-wide GPU limit, which counts other
/// processes); with plenty of host memory available, a small value names
/// another GPU user. On Windows they count only this process's allocations.
/// GTT counters come from amdgpu sysfs and are absent on Windows.
std::string GpuMemoryStatus() {
  std::ostringstream out;
#if defined(ENGINE_ENABLE_HIP)
  std::size_t free = 0, total = 0;
  if (hipMemGetInfo(&free, &total) == hipSuccess) {
    out << " gpu_device_free_mib=" << free / (1024 * 1024)
        << " gpu_device_total_mib=" << total / (1024 * 1024);
  } else {
    (void)hipGetLastError();
  }
#endif
  if (const auto gtt = diagnostics::LinuxSysfs().QueryGtt()) {
    out << " gtt_used_mib=" << gtt->used_bytes / (1024 * 1024)
        << " gtt_total_mib=" << gtt->total_bytes / (1024 * 1024);
  }
  return out.str();
}

}  // namespace

ModelLoadLog::ModelLoadLog(std::string kind,
                           const std::filesystem::path& artifact)
    : kind_(std::move(kind)), start_(std::chrono::steady_clock::now()) {
  // Under a cgroup limit, the first sample is the baseline from which the
  // host budget tells whether this kernel charges GTT to the cgroup; take it
  // before weights and session state allocate.
  (void)ext::SampleHostMemory();
  Logger::Info("loader", "event=load_started kind=" + kind_ + " artifact=" +
                             artifact.string() + " " + Logger::MemoryStatus());
}

ModelLoadLog::~ModelLoadLog() {
  if (!completed_) {
    try {
      Logger::Error("loader", "event=load_failed kind=" + kind_ + " " +
                                  Logger::MemoryStatus() + GpuMemoryStatus());
    } catch (...) {
    }
  }
}

void ModelLoadLog::Complete(std::string_view details, bool gpu_loaded) {
  completed_ = true;
  std::ostringstream out;
  out << "event=load_completed kind=" << kind_ << " elapsed_ms="
      << std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now() - start_)
             .count()
      << " monotonic_us="
      << std::chrono::duration_cast<std::chrono::microseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
             .count()
      << ' ' << details << ' ' << Logger::MemoryStatus();
#if defined(ENGINE_ENABLE_HIP)
  std::size_t free = 0, total = 0;
  if (gpu_loaded && hipMemGetInfo(&free, &total) == hipSuccess) {
    out << " gpu_device_used_mib=" << (total - free) / (1024 * 1024)
        << " gpu_device_total_mib=" << total / (1024 * 1024);
  }
  // State promised to sessions at full context but mapped only as written.
  if (const auto state = mem::StateLedger::Process().Totals();
      state.reserved_bytes != 0)
    out << " state_reserved_mib=" << state.reserved_bytes / (1024 * 1024)
        << " state_mapped_mib=" << state.mapped_bytes / (1024 * 1024)
        << " state_pooled_mib=" << state.pooled_bytes / (1024 * 1024)
        << " state_outstanding_mib=" << state.outstanding_bytes / (1024 * 1024);
#else
  (void)gpu_loaded;
#endif
  Logger::Info("loader", out.str());
}

void ReportTerminationReason() {
  static std::terminate_handler previous = nullptr;
  previous = std::set_terminate([] {
    std::string reason = "unknown";
    if (std::current_exception() != nullptr) {
      try {
        std::rethrow_exception(std::current_exception());
      } catch (const std::exception& error) {
        reason = error.what();
      } catch (...) {
        reason = "non-standard exception";
      }
    }
    try {
      Logger::Error("server", "event=terminated reason=" + reason);
    } catch (...) {
      // The handler must not throw on its way out.
    }
    if (previous != nullptr) {
      previous();
    }
    std::abort();
  });
}

void ShutdownAfterDeviceLoss() {
  constexpr auto kShutdownTimeout = std::chrono::seconds(10);
  // Arm the watchdog before logging or shutdown: neither a blocked log sink
  // nor a dead-device join may prevent the forced exit.
  try {
    std::thread([kShutdownTimeout] {
      std::this_thread::sleep_for(kShutdownTimeout);
      ::_exit(kDeviceLostExitStatus);
    }).detach();
  } catch (...) {
    ::_exit(kDeviceLostExitStatus);
  }
  Logger::Error("server",
                "event=device_lost_shutdown exit_status=" +
                    std::to_string(kDeviceLostExitStatus) +
                    " timeout_s=" + std::to_string(kShutdownTimeout.count()));
  (void)std::raise(SIGTERM);
}

}  // namespace gufo::server
