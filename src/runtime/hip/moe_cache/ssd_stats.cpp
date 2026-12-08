#include "src/runtime/hip/moe_cache/ssd_stats.hpp"

#include <algorithm>
#include <iomanip>
#include <limits>
#include <sstream>
#include <vector>

#include "src/platform/os/os_info.hpp"

namespace gufo::storage {
namespace {

constexpr double kBytesPerGiB = 1024.0 * 1024.0 * 1024.0;
constexpr double kBytesPerMiB = 1024.0 * 1024.0;

using MemorySample = platform::ProcessMemory;

MemorySample ReadMemorySample() noexcept {
  return platform::ReadProcessMemory();
}

double Percent(std::uint64_t numerator, std::uint64_t denominator) {
  return denominator == 0 ? 0.0
                          : 100.0 * static_cast<double>(numerator) /
                                static_cast<double>(denominator);
}

std::int64_t SignedDelta(std::uint64_t current,
                         std::uint64_t baseline) noexcept {
  constexpr auto max =
      static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
  if (current >= baseline)
    return static_cast<std::int64_t>(std::min(current - baseline, max));
  return -static_cast<std::int64_t>(std::min(baseline - current, max));
}

}  // namespace

SsdStats::~SsdStats() {
  stop_monitor_.store(true, std::memory_order_release);
  if (monitor_.joinable())
    monitor_.join();
}

void SsdStats::Start(std::size_t budget_bytes) {
  bool expected = false;
  if (!enabled_.compare_exchange_strong(expected, true,
                                        std::memory_order_acq_rel))
    return;
  budget_bytes_ = budget_bytes;
  started_ = std::chrono::steady_clock::now();
  const auto initial = ReadMemorySample();
  swap_at_start_bytes_ = initial.swap_used_bytes;
  peak_working_set_bytes_.store(initial.working_set_bytes,
                                std::memory_order_relaxed);
  swap_now_bytes_.store(initial.swap_used_bytes, std::memory_order_relaxed);
  monitor_ = std::thread([this] { MonitorMemory(); });
}

void SsdStats::RecordExpertDemand(std::uint64_t requests,
                                  std::uint64_t resident_hits,
                                  std::uint64_t prefetched_hits_in_time,
                                  std::uint64_t cold_misses,
                                  std::uint64_t late_prefetch_requests,
                                  std::chrono::nanoseconds hard_stall,
                                  bool prefill) noexcept {
  if (!enabled_.load(std::memory_order_relaxed))
    return;
  auto& phase = phase_counters_[prefill ? 0 : 1];
  expert_requests_.fetch_add(requests, std::memory_order_relaxed);
  resident_hits_.fetch_add(resident_hits, std::memory_order_relaxed);
  prefetched_hits_in_time_.fetch_add(prefetched_hits_in_time,
                                     std::memory_order_relaxed);
  cold_misses_.fetch_add(cold_misses, std::memory_order_relaxed);
  late_prefetch_requests_.fetch_add(late_prefetch_requests,
                                    std::memory_order_relaxed);
  phase.expert_requests.fetch_add(requests, std::memory_order_relaxed);
  phase.cache_hits.fetch_add(resident_hits + prefetched_hits_in_time,
                             std::memory_order_relaxed);
  phase.cold_misses.fetch_add(cold_misses, std::memory_order_relaxed);
  phase.late_prefetch_requests.fetch_add(late_prefetch_requests,
                                         std::memory_order_relaxed);
  if (hard_stall.count() > 0) {
    const auto ns = static_cast<std::uint64_t>(hard_stall.count());
    hard_stall_nanoseconds_.fetch_add(ns, std::memory_order_relaxed);
    phase.hard_stall_nanoseconds.fetch_add(ns, std::memory_order_relaxed);
  }
}

void SsdStats::RecordLayerDemand(std::uint32_t layer_id,
                                 std::uint64_t resident_hits,
                                 std::uint64_t cold_misses,
                                 bool prefill) noexcept {
  if (prefill || !enabled_.load(std::memory_order_relaxed) ||
      layer_id >= kMaxTrackedLayers) {
    return;
  }
  auto& layer = layer_counters_[layer_id];
  layer.resident_hits.fetch_add(resident_hits, std::memory_order_relaxed);
  layer.cold_misses.fetch_add(cold_misses, std::memory_order_relaxed);
  std::uint32_t count = decode_layer_count_.load(std::memory_order_relaxed);
  const std::uint32_t required = layer_id + 1;
  while (count < required && !decode_layer_count_.compare_exchange_weak(
                                 count, required, std::memory_order_relaxed)) {
  }
}

void SsdStats::RecordPrefetchRequests(std::uint64_t requests,
                                      bool prefill) noexcept {
  if (enabled_.load(std::memory_order_relaxed)) {
    prefetch_requests_.fetch_add(requests, std::memory_order_relaxed);
    phase_counters_[prefill ? 0 : 1].prefetch_requests.fetch_add(
        requests, std::memory_order_relaxed);
  }
}

void SsdStats::RecordPrefetchUnused(std::uint64_t requests,
                                    bool prefill) noexcept {
  if (enabled_.load(std::memory_order_relaxed)) {
    prefetch_unused_.fetch_add(requests, std::memory_order_relaxed);
    phase_counters_[prefill ? 0 : 1].prefetch_unused.fetch_add(
        requests, std::memory_order_relaxed);
  }
}

void SsdStats::RecordPrefetchSkipped(bool prefill) noexcept {
  if (enabled_.load(std::memory_order_relaxed)) {
    prefetch_skipped_cap_.fetch_add(1, std::memory_order_relaxed);
    phase_counters_[prefill ? 0 : 1].prefetch_skipped_cap.fetch_add(
        1, std::memory_order_relaxed);
  }
}

void SsdStats::RecordPleLookup(bool cache_hit, bool prefill) noexcept {
  if (!enabled_.load(std::memory_order_relaxed))
    return;
  ple_requests_.fetch_add(1, std::memory_order_relaxed);
  auto& phase = phase_counters_[prefill ? 0 : 1];
  phase.ple_requests.fetch_add(1, std::memory_order_relaxed);
  if (cache_hit) {
    ple_hits_.fetch_add(1, std::memory_order_relaxed);
    phase.ple_hits.fetch_add(1, std::memory_order_relaxed);
  }
}

void SsdStats::RecordStorageRead(std::uint64_t bytes,
                                 std::chrono::nanoseconds elapsed, bool prefill,
                                 bool prefetch) noexcept {
  if (!enabled_.load(std::memory_order_relaxed))
    return;
  RecordStorageBytes(bytes, prefill, prefetch);
  RecordStorageElapsed(elapsed, prefill, prefetch);
}

void SsdStats::RecordStorageBytes(std::uint64_t bytes, bool prefill,
                                  bool prefetch) noexcept {
  if (enabled_.load(std::memory_order_relaxed)) {
    ssd_bytes_read_.fetch_add(bytes, std::memory_order_relaxed);
    auto& phase = phase_counters_[prefill ? 0 : 1];
    (prefetch ? phase.prefetch_bytes_read : phase.demand_bytes_read)
        .fetch_add(bytes, std::memory_order_relaxed);
  }
}

void SsdStats::RecordStorageElapsed(std::chrono::nanoseconds elapsed,
                                    bool prefill, bool prefetch) noexcept {
  if (!enabled_.load(std::memory_order_relaxed))
    return;
  if (elapsed.count() > 0) {
    const auto ns = static_cast<std::uint64_t>(elapsed.count());
    ssd_read_nanoseconds_.fetch_add(ns, std::memory_order_relaxed);
    auto& phase = phase_counters_[prefill ? 0 : 1];
    (prefetch ? phase.prefetch_read_nanoseconds : phase.demand_read_nanoseconds)
        .fetch_add(ns, std::memory_order_relaxed);
  }
}

void SsdStats::RecordPleStorageBytes(std::uint64_t bytes,
                                     bool prefill) noexcept {
  if (!enabled_.load(std::memory_order_relaxed))
    return;
  ssd_bytes_read_.fetch_add(bytes, std::memory_order_relaxed);
  ple_bytes_read_.fetch_add(bytes, std::memory_order_relaxed);
  phase_counters_[prefill ? 0 : 1].ple_bytes_read.fetch_add(
      bytes, std::memory_order_relaxed);
}

void SsdStats::RecordPleStorageElapsed(std::chrono::nanoseconds elapsed,
                                       bool prefill) noexcept {
  if (!enabled_.load(std::memory_order_relaxed) || elapsed.count() <= 0)
    return;
  const auto ns = static_cast<std::uint64_t>(elapsed.count());
  ssd_read_nanoseconds_.fetch_add(ns, std::memory_order_relaxed);
  ple_read_nanoseconds_.fetch_add(ns, std::memory_order_relaxed);
  phase_counters_[prefill ? 0 : 1].ple_read_nanoseconds.fetch_add(
      ns, std::memory_order_relaxed);
}

SsdPhaseStatsSnapshot SsdStats::PhaseSnapshot(bool prefill) const noexcept {
  const auto& phase = phase_counters_[prefill ? 0 : 1];
  return {
      .expert_requests = phase.expert_requests.load(std::memory_order_relaxed),
      .cache_hits = phase.cache_hits.load(std::memory_order_relaxed),
      .cold_misses = phase.cold_misses.load(std::memory_order_relaxed),
      .prefetch_requests =
          phase.prefetch_requests.load(std::memory_order_relaxed),
      .late_prefetch_requests =
          phase.late_prefetch_requests.load(std::memory_order_relaxed),
      .prefetch_unused = phase.prefetch_unused.load(std::memory_order_relaxed),
      .prefetch_skipped_cap =
          phase.prefetch_skipped_cap.load(std::memory_order_relaxed),
      .hard_stall_nanoseconds =
          phase.hard_stall_nanoseconds.load(std::memory_order_relaxed),
      .demand_bytes_read =
          phase.demand_bytes_read.load(std::memory_order_relaxed),
      .prefetch_bytes_read =
          phase.prefetch_bytes_read.load(std::memory_order_relaxed),
      .ple_bytes_read = phase.ple_bytes_read.load(std::memory_order_relaxed),
      .demand_read_nanoseconds =
          phase.demand_read_nanoseconds.load(std::memory_order_relaxed),
      .prefetch_read_nanoseconds =
          phase.prefetch_read_nanoseconds.load(std::memory_order_relaxed),
      .ple_read_nanoseconds =
          phase.ple_read_nanoseconds.load(std::memory_order_relaxed),
      .ple_requests = phase.ple_requests.load(std::memory_order_relaxed),
      .ple_hits = phase.ple_hits.load(std::memory_order_relaxed),
  };
}

void SsdStats::RecordVerifyTailWaste(std::uint64_t cold_misses,
                                     std::uint64_t bytes,
                                     std::uint64_t stall_nanoseconds) noexcept {
  if (!enabled_.load(std::memory_order_relaxed))
    return;
  wasted_tail_cold_misses_.fetch_add(cold_misses, std::memory_order_relaxed);
  wasted_tail_bytes_read_.fetch_add(bytes, std::memory_order_relaxed);
  wasted_tail_stall_nanoseconds_.fetch_add(stall_nanoseconds,
                                           std::memory_order_relaxed);
}

SsdStatsSnapshot SsdStats::Snapshot() const noexcept {
  if (enabled_.load(std::memory_order_relaxed))
    const_cast<SsdStats*>(this)->SampleMemory();
  const auto now = std::chrono::steady_clock::now();
  const auto elapsed =
      enabled_.load(std::memory_order_relaxed)
          ? std::chrono::duration_cast<std::chrono::nanoseconds>(now - started_)
                .count()
          : 0;
  const std::uint64_t resident_hits =
      resident_hits_.load(std::memory_order_relaxed);
  const std::uint64_t prefetched_hits =
      prefetched_hits_in_time_.load(std::memory_order_relaxed);
  SsdStatsSnapshot snapshot{
      .budget_bytes = budget_bytes_,
      .peak_working_set_bytes =
          peak_working_set_bytes_.load(std::memory_order_relaxed),
      .swap_delta_bytes =
          SignedDelta(swap_now_bytes_.load(std::memory_order_relaxed),
                      swap_at_start_bytes_),
      .expert_requests = expert_requests_.load(std::memory_order_relaxed),
      .resident_hits = resident_hits,
      .prefetched_hits_in_time = prefetched_hits,
      .cache_hits = resident_hits + prefetched_hits,
      .prefetch_requests = prefetch_requests_.load(std::memory_order_relaxed),
      .cold_misses = cold_misses_.load(std::memory_order_relaxed),
      .late_prefetch_requests =
          late_prefetch_requests_.load(std::memory_order_relaxed),
      .prefetch_unused = prefetch_unused_.load(std::memory_order_relaxed),
      .prefetch_skipped_cap =
          prefetch_skipped_cap_.load(std::memory_order_relaxed),
      .hard_stall_nanoseconds =
          hard_stall_nanoseconds_.load(std::memory_order_relaxed),
      .wasted_tail_cold_misses =
          wasted_tail_cold_misses_.load(std::memory_order_relaxed),
      .wasted_tail_bytes_read =
          wasted_tail_bytes_read_.load(std::memory_order_relaxed),
      .wasted_tail_stall_nanoseconds =
          wasted_tail_stall_nanoseconds_.load(std::memory_order_relaxed),
      .ple_requests = ple_requests_.load(std::memory_order_relaxed),
      .ple_hits = ple_hits_.load(std::memory_order_relaxed),
      .ssd_bytes_read = ssd_bytes_read_.load(std::memory_order_relaxed),
      .ple_bytes_read = ple_bytes_read_.load(std::memory_order_relaxed),
      .ssd_read_nanoseconds =
          ssd_read_nanoseconds_.load(std::memory_order_relaxed),
      .ple_read_nanoseconds =
          ple_read_nanoseconds_.load(std::memory_order_relaxed),
      .elapsed_nanoseconds = static_cast<std::uint64_t>(elapsed),
      .prefill = PhaseSnapshot(true),
      .decode = PhaseSnapshot(false),
  };
  snapshot.decode_layer_count = std::min<std::size_t>(
      decode_layer_count_.load(std::memory_order_relaxed), kMaxTrackedLayers);
  for (std::size_t layer = 0; layer < snapshot.decode_layer_count; ++layer) {
    snapshot.decode_layer_cold_misses[layer] =
        layer_counters_[layer].cold_misses.load(std::memory_order_relaxed);
    snapshot.decode_layer_resident_hits[layer] =
        layer_counters_[layer].resident_hits.load(std::memory_order_relaxed);
  }
  return snapshot;
}

std::string SsdStats::Format() const {
  const auto stats = Snapshot();
  const double bandwidth =
      stats.ssd_read_nanoseconds == 0
          ? 0.0
          : static_cast<double>(stats.ssd_bytes_read) * 1.0e9 /
                static_cast<double>(stats.ssd_read_nanoseconds) / kBytesPerGiB;
  std::ostringstream out;
  out << std::fixed << std::setprecision(3) << "ssd_stats\n"
      << "  target_memory_budget_gib: "
      << static_cast<double>(stats.budget_bytes) / kBytesPerGiB << '\n'
      << "  peak_working_set_gib:     "
      << static_cast<double>(stats.peak_working_set_bytes) / kBytesPerGiB
      << '\n'
      << "  os_swap_delta_mib:        "
      << static_cast<double>(stats.swap_delta_bytes) / kBytesPerMiB << '\n'
      << "  expert_requests:          " << stats.expert_requests << '\n'
      << "  cache_hit_pct:            "
      << Percent(stats.cache_hits, stats.expert_requests) << '\n'
      << "  cache_hit_resident:       " << stats.resident_hits << '\n'
      << "  prefetch_requests:        " << stats.prefetch_requests << '\n'
      << "  prefetched_in_time_pct:   "
      << Percent(stats.prefetched_hits_in_time, stats.prefetch_requests) << '\n'
      << "  prefetched_hit_async:     " << stats.prefetched_hits_in_time << '\n'
      << "  prefetch_late_waits:      " << stats.late_prefetch_requests << '\n'
      << "  prefetch_unused:          " << stats.prefetch_unused << '\n'
      << "  prefetch_skipped_cap:     " << stats.prefetch_skipped_cap << '\n'
      << "  cold_misses_sync:         " << stats.cold_misses << '\n'
      << "  hard_stall_pct:           "
      << Percent(stats.cold_misses + stats.late_prefetch_requests,
                 stats.expert_requests)
      << '\n'
      << "  hard_stall_ms:            "
      << static_cast<double>(stats.hard_stall_nanoseconds) / 1.0e6 << '\n'
      << "  wasted_tail_cold_misses:  " << stats.wasted_tail_cold_misses << '\n'
      << "  wasted_tail_bytes_read:   " << stats.wasted_tail_bytes_read << '\n'
      << "  wasted_tail_stall_ms:     "
      << static_cast<double>(stats.wasted_tail_stall_nanoseconds) / 1.0e6
      << '\n'
      << "  ple_shelf_requests:       " << stats.ple_requests << '\n'
      << "  ple_shelf_bytes_read:     " << stats.ple_bytes_read << '\n'
      << "  ple_shelf_read_ms:        "
      << static_cast<double>(stats.ple_read_nanoseconds) / 1.0e6 << '\n'
      << "  ple_shelf_hit_pct:        "
      << Percent(stats.ple_hits, stats.ple_requests) << '\n'
      << "  ssd_bytes_read:           " << stats.ssd_bytes_read << '\n'
      << "  effective_nvme_gib_s:     " << bandwidth << '\n'
      << "  inference_window_ms:      "
      << static_cast<double>(stats.elapsed_nanoseconds) / 1.0e6 << '\n';
  if (stats.decode_layer_count != 0) {
    std::vector<std::uint64_t> cold(
        stats.decode_layer_cold_misses.begin(),
        stats.decode_layer_cold_misses.begin() +
            static_cast<std::ptrdiff_t>(stats.decode_layer_count));
    std::vector<std::uint64_t> sorted = cold;
    std::sort(sorted.begin(), sorted.end());
    std::vector<std::size_t> hottest(stats.decode_layer_count);
    for (std::size_t layer = 0; layer < hottest.size(); ++layer)
      hottest[layer] = layer;
    std::sort(hottest.begin(), hottest.end(),
              [&](std::size_t lhs, std::size_t rhs) {
                if (cold[lhs] != cold[rhs])
                  return cold[lhs] > cold[rhs];
                return lhs < rhs;
              });
    out << "  decode_layer_cold_miss_skew:\n"
        << "    tracked_layers:         " << stats.decode_layer_count << '\n'
        << "    cold_min_median_max:    " << sorted.front() << '/'
        << sorted[sorted.size() / 2] << '/' << sorted.back() << '\n'
        << "    layer_cold/hits:";
    for (std::size_t layer = 0; layer < stats.decode_layer_count; ++layer) {
      out << " L" << layer << '=' << stats.decode_layer_cold_misses[layer]
          << '/' << stats.decode_layer_resident_hits[layer];
    }
    out << "\n    hottest_cold_layers:";
    const std::size_t top = std::min<std::size_t>(8, hottest.size());
    for (std::size_t i = 0; i < top; ++i) {
      const std::size_t layer = hottest[i];
      out << " L" << layer << '=' << cold[layer];
    }
    out << '\n';
  }
  const auto write_phase = [&](const char* name,
                               const SsdPhaseStatsSnapshot& phase) {
    out << "  " << name << "_phase:\n"
        << "    expert_requests:        " << phase.expert_requests << '\n'
        << "    cache_hits:             " << phase.cache_hits << '\n'
        << "    cold_misses_sync:       " << phase.cold_misses << '\n'
        << "    prefetch_requests:      " << phase.prefetch_requests << '\n'
        << "    prefetch_late_waits:    " << phase.late_prefetch_requests
        << '\n'
        << "    prefetch_unused:        " << phase.prefetch_unused << '\n'
        << "    prefetch_skipped_cap:   " << phase.prefetch_skipped_cap << '\n'
        << "    hard_stall_ms:          "
        << static_cast<double>(phase.hard_stall_nanoseconds) / 1.0e6 << '\n'
        << "    demand_bytes_read:      " << phase.demand_bytes_read << '\n'
        << "    prefetch_bytes_read:    " << phase.prefetch_bytes_read << '\n'
        << "    ple_bytes_read:         " << phase.ple_bytes_read << '\n'
        << "    demand_read_ms:         "
        << static_cast<double>(phase.demand_read_nanoseconds) / 1.0e6 << '\n'
        << "    prefetch_read_ms:       "
        << static_cast<double>(phase.prefetch_read_nanoseconds) / 1.0e6 << '\n'
        << "    ple_read_ms:            "
        << static_cast<double>(phase.ple_read_nanoseconds) / 1.0e6 << '\n'
        << "    ple_shelf_requests:     " << phase.ple_requests << '\n'
        << "    ple_shelf_hit_pct:      "
        << Percent(phase.ple_hits, phase.ple_requests) << '\n';
  };
  write_phase("prefill", stats.prefill);
  write_phase("decode", stats.decode);
  return out.str();
}

void SsdStats::SampleMemory() noexcept {
  const auto sample = ReadMemorySample();
  auto previous = peak_working_set_bytes_.load(std::memory_order_relaxed);
  while (previous < sample.working_set_bytes &&
         !peak_working_set_bytes_.compare_exchange_weak(
             previous, sample.working_set_bytes, std::memory_order_relaxed)) {
  }
  swap_now_bytes_.store(sample.swap_used_bytes, std::memory_order_relaxed);
}

void SsdStats::MonitorMemory() noexcept {
  while (!stop_monitor_.load(std::memory_order_acquire)) {
    SampleMemory();
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
  }
  SampleMemory();
}

}  // namespace gufo::storage
