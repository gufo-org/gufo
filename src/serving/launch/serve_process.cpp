#include "src/serving/launch/serve_process.hpp"

#include <cstdint>
#include <cstdlib>
#include <exception>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>

#include "src/ext/memory_need.hpp"
#include "src/ext/process_gtt.hpp"
#include "src/runtime/diagnostics/machine_inventory.hpp"
#include "src/runtime/hip/heap_placement.hpp"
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
  if (const auto gtt = diagnostics::QueryGtt()) {
    out << " gtt_used_mib=" << gtt->used_bytes / (1024 * 1024)
        << " gtt_total_mib=" << gtt->total_bytes / (1024 * 1024);
  }
  return out.str();
}

/// Compares the need the model announced with what this process holds. The
/// kernel counts the process alone, so servers beside it do not matter. Pages
/// that follow the free memory and not the model are taken out: the state
/// pool's and the ones the prompt cache can lend back. Empty when the model
/// announced nothing or the kernel does not say. A model that loads on demand
/// may hold nothing yet.
std::string ModelNeedLine(std::string_view kind) {
  const auto need = ext::AnnouncedNeed();
  const std::uint64_t npu =
      need && need->npu_bytes ? ext::ReadProcessNpuBytes() : 0;
  const std::uint64_t held = ext::ReadProcessGttBytes() + npu;
  if (!need || (need->npu_bytes && npu == 0) ||
      (held == 0 && need->later_bytes == 0))
    return {};
  const auto state = mem::StateLedger::Process().Totals();
  const std::uint64_t flexible =
      state.pooled_bytes + state.releasing_bytes + state.lendable_bytes;
  const std::uint64_t fixed = held > flexible ? held - flexible : 0;
  const auto mib = [](std::uint64_t bytes) {
    return static_cast<std::int64_t>(bytes / (1024 * 1024));
  };
  const std::uint64_t announced = need->gpu_bytes() + need->npu_bytes;
  std::ostringstream out;
  out << "event=model_need kind=" << kind << " announced_mib=" << mib(announced)
      << " held_mib=" << mib(fixed)
      << " difference_mib=" << mib(fixed) - mib(announced)
      << " weights_mib=" << mib(need->weight_bytes)
      << " managed_mib=" << mib(need->managed_bytes)
      << " buffers_mib=" << mib(need->buffer_bytes)
      << " state_mib=" << mib(need->state_bytes)
      << " host_mib=" << mib(need->host_bytes)
      << " npu_mib=" << mib(need->npu_bytes)
      << " growth_mib=" << mib(need->growth_bytes)
      << " later_mib=" << mib(need->later_bytes)
      << " flexible_mib=" << mib(flexible);
  if (need->error_bytes) {
    out << " error_mib=" << mib(*need->error_bytes);
    if ((fixed > announced ? fixed - announced : announced - fixed) >
        *need->error_bytes)
      out << " note=\"the count is further off than its error allows; the "
             "model serves as usual\"";
  }
  return out.str();
}

}  // namespace

ModelLoadLog::ModelLoadLog(std::string kind,
                           const std::filesystem::path& artifact)
    : kind_(std::move(kind)), start_(std::chrono::steady_clock::now()) {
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
  ext::CorrectManaged(hip::ManagedBytes());
  if (const auto line = ModelNeedLine(kind_); !line.empty())
    Logger::Info("loader", line);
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

}  // namespace gufo::server
