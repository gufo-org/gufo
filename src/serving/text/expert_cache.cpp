#include "src/serving/text/expert_cache.hpp"

#include <algorithm>
#include <chrono>
#include <string>

#include "src/runtime/logging/logging.hpp"
#include "src/serving/text/component_cache_support.hpp"
#include "src/serving/text/component_text_cache.hpp"
#if defined(ENGINE_ENABLE_HIP)
#include "src/runtime/hip/expert_stream/store.hpp"
#endif

namespace gufo::server {

void FitExpertCache(const ext::TextModelRunner& runner,
                    const ext::TextRunnerExpertCacheClaim& claim,
                    const cache::ComponentCacheResources& resources,
                    std::size_t backing_bytes, std::size_t budget) {
  if (!claim.store)
    return;
#if defined(ENGINE_ENABLE_HIP)
  // Commit the whole budget before the grant. Where registered pages are
  // charged to the device heap, later growth must also leave the heap's
  // dispatch reserve, which the filled expert cache does not leave: a
  // budget kept back for that growth would stay unused by either cache.
  const bool whole = resources.commit_backing && resources.prepare_capture &&
                     backing_bytes > cache::kPreparedBackingBytes;
  if (whole) {
    resources.prepare_capture(backing_bytes);
    if (resources.await_capture)
      resources.await_capture();
  }
  std::size_t prepared = 0;
  if (whole)
    prepared = backing_bytes;
  else if (resources.commit_backing)
    prepared = std::min(backing_bytes, cache::kPreparedBackingBytes);
  const std::uint64_t pending = backing_bytes - prepared;
  const std::uint64_t committed = resources.committed_backing_bytes
                                      ? resources.committed_backing_bytes()
                                      : prepared;
  const std::uint64_t cached = claim.store->GetStats().cache_bytes;
  const std::uint64_t available = claim.store->AvailableBytes(committed);
  const std::uint64_t keep =
      claim.headroom_bytes + (claim.store->InDeviceMemory() ? 0 : pending);
  const std::uint64_t grant = available > keep
                                  ? cached + (available - keep)
                                  : cached - std::min(cached, keep - available);
  Logger::Info(
      "cache",
      "schema=component-cache-v1 event=expert_cache_grant "
      "cached_bytes=" +
          std::to_string(cached) +
          " available_bytes=" + std::to_string(available) +
          " headroom_bytes=" + std::to_string(claim.headroom_bytes) +
          " prompt_cache_budget_bytes=" + std::to_string(budget) +
          " prompt_cache_committed_bytes=" + std::to_string(committed) +
          " prompt_cache_pending_bytes=" + std::to_string(pending) +
          " grant_bytes=" + std::to_string(grant));
  component_cache_detail::CheckExpertFit(runner, grant,
                                         claim.store->Fit(grant));
#else
  (void)runner;
  (void)resources;
  (void)backing_bytes;
  (void)budget;
#endif
}

std::optional<std::uint64_t> ExpertCacheRelief::Reserve(
    const ext::HostMemorySample& sample) const {
#if defined(ENGINE_ENABLE_HIP)
  if (store_ && !store_->InDeviceMemory())
    return std::max<std::uint64_t>(sample.cma_free, store_->FloorBytes());
#endif
  (void)sample;
  return std::nullopt;
}

ext::HostMemorySample ExpertCacheRelief::Sample(ext::HostMemorySample sample,
                                                std::uint64_t reserve) const {
#if defined(ENGINE_ENABLE_HIP)
  const auto floor = store_->FloorBytes();
  const auto extra = reserve - std::min(reserve, floor);
  if (sample.cgroup_available <
      sample.available - std::min(sample.available, extra))
    sample.available = sample.cgroup_available + extra;
#else
  (void)reserve;
#endif
  return sample;
}

void ExpertCacheRelief::Relieve(ext::HostMemorySample& sample,
                                std::uint64_t reserve,
                                const HostSampler& host_sample) {
#if defined(ENGINE_ENABLE_HIP)
  const std::uint64_t relief = ComponentTextCache::kHostPressureReliefBytes;
  if (sample.available < reserve) {
    const auto shortfall = reserve - sample.available;
    const auto start = std::chrono::steady_clock::now();
    const auto released = store_->Release(shortfall + relief);
    if (released || !pressure_reported_)
      Logger::Warn(
          "cache",
          "schema=component-cache-v1 event=expert_cache_release "
          "shortfall_bytes=" +
              std::to_string(shortfall) +
              " released_bytes=" + std::to_string(released) + " cache_bytes=" +
              std::to_string(store_->GetStats().cache_bytes) + " ms=" +
              std::to_string(std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - start)
                                 .count()) +
              " floor_bytes=" + std::to_string(reserve) + " " +
              ext::DescribeHostMemory(sample));
    pressure_reported_ = true;
    if (released)
      sample = Sample(host_sample(), reserve);
    return;
  }
  pressure_reported_ = false;
  // Restore also when Release held the cache without freeing anything (it
  // was empty): Restore returns 0 when nothing is held back.
  const auto released = store_->ReleasedBytes();
  if (sample.available > reserve + released + kRestoreMarginBytes)
    if (const auto raised = store_->Restore())
      Logger::Info("cache",
                   "schema=component-cache-v1 event=expert_cache_restore "
                   "raised_bytes=" +
                       std::to_string(raised) + " " +
                       ext::DescribeHostMemory(sample));
#else
  (void)sample;
  (void)reserve;
  (void)host_sample;
#endif
}

}  // namespace gufo::server
