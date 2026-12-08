#include <hip/hip_runtime.h>

#include <iomanip>
#include <sstream>
#include <string>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"

namespace gufo::models::qwen4exp {

std::string Model::SsdStatsReport() const {
  std::string report =
      ssd_stats_ != nullptr ? ssd_stats_->Format() : std::string{};
  if (!memory_budget_)
    return report;
  std::size_t free_bytes = 0;
  std::size_t total_bytes = 0;
  const bool has_hip = hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess;
  const auto mode = (HasMtp() || dflash_) ? core::SessionMode::kSpeculative
                                          : core::SessionMode::kAutoregressive;
  const auto per_session = SessionBytes(mode, options_.max_context);
  std::ostringstream out;
  constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
  out << std::fixed << std::setprecision(3) << "memory_accounting\n"
      << "  continuation_reserve_gib: "
      << static_cast<double>(memory_budget_->continuation_cache_bytes) / kGiB
      << '\n'
      << "  session_reserve_gib:      "
      << static_cast<double>(per_session * options_.reserved_sessions) / kGiB
      << '\n'
      << "  vision_session_reserve:   "
      << (vision_ && options_.reserve_vision_session_bytes ? "yes" : "no")
      << '\n'
      << "  expert_cache_planned_gib: "
      << static_cast<double>(memory_budget_->expert_cache_bytes) / kGiB << '\n'
      << "  expert_cache_actual_gib:  "
      << static_cast<double>(executor_->ExpertCacheBytes()) / kGiB << '\n'
      << "  expert_cache_slots:       " << executor_->ExpertCacheSlots() << '\n'
      << "  hip_free_gib:             ";
  if (has_hip)
    out << static_cast<double>(free_bytes) / kGiB << '\n';
  else
    out << "not reported\n";
  out << "  hip_total_gib:            ";
  if (has_hip)
    out << static_cast<double>(total_bytes) / kGiB << '\n';
  else
    out << "not reported\n";
  if (executor_ != nullptr) {
    out << executor_->ShadowProbeReport();
    out << executor_->ShadowPrefetchReport();
  }
  return report + out.str();
}

}  // namespace gufo::models::qwen4exp
