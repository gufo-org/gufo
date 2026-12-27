#include "src/serving/text/model/cpp/scheduler_setup.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

#include "src/runtime/logging/logging.hpp"

namespace gufo::server::detail {
namespace {

std::size_t ResidentKiB() {
  std::ifstream status("/proc/self/status");
  for (std::string line; std::getline(status, line);) {
    if (line.starts_with("VmRSS:")) {
      std::istringstream value(line.substr(6));
      std::size_t kib = 0;
      if (value >> kib)
        return kib;
    }
  }
  return 0;
}

// The first constrained request would otherwise build the vocabulary inside
// its queue time (about 30 ms for Flash-Next's 248,320 tokens).
void PrepareStructuredOutput(const TextModelRunner& runner) {
  const auto resident = ResidentKiB();
  const auto started = std::chrono::steady_clock::now();
  const auto tokens = runner.PrepareConstraintVocabulary();
  if (tokens == 0)
    return;
  const std::chrono::duration<double, std::milli> elapsed =
      std::chrono::steady_clock::now() - started;
  std::ostringstream line;
  line << "event=structured_output_prepared vocabulary_tokens=" << tokens
       << " prepare_ms=" << std::fixed << std::setprecision(1)
       << elapsed.count() << " rss_delta_kib="
       << static_cast<long long>(ResidentKiB()) -
              static_cast<long long>(resident)
       << ' ' << Logger::MemoryStatus();
  Logger::Info("loader", line.str());
}

/// The runner's scheduling profile, which every text runner declares.
GufoSchedulerProfile SchedulingProfile(
    const std::shared_ptr<TextRunnerPool>& pool,
    const TextSchedulerPolicy& scheduler_policy) {
  if (pool == nullptr) {
    throw std::invalid_argument(
        "text generation scheduler runner pool must not be null");
  }
  const auto profile = pool->runner().Descriptor().scheduling;
  if (scheduler_policy.prefill_unit_tokens == 0)
    throw std::invalid_argument("prefill unit must be at least one token");
  if (profile.pass_tokens == 0)
    throw std::invalid_argument(
        "text runner declares no scheduling profile "
        "(TextRunnerDescriptor::scheduling)");
  if (profile.max_layer_groups == 0 || profile.max_yield_decode_width == 0)
    throw std::invalid_argument("invalid text scheduling profile");
  return {.unit_tokens = scheduler_policy.prefill_unit_tokens,
          .pass_tokens = profile.pass_tokens,
          .max_layer_groups = profile.max_layer_groups,
          .max_yield_decode_width = profile.max_yield_decode_width,
          .shared_pass_tokens = profile.shared_pass_tokens};
}

template<class Duration>
std::uint64_t Milliseconds(Duration duration) {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::milliseconds>(duration).count());
}

}  // namespace

SchedulerSetup::SchedulerSetup(std::shared_ptr<TextRunnerPool> runner_pool,
                               const TextSchedulerPolicy& policy)
    : host_(std::move(runner_pool)), table_(host_.Table()) {
  const auto profile = SchedulingProfile(host_.pool, policy);
  if (policy.max_pending_requests_per_client > policy.max_pending_requests ||
      policy.max_output_bytes_per_request == 0 ||
      policy.max_buffered_output_bytes_per_request == 0 ||
      policy.max_buffered_output_bytes_total == 0 ||
      policy.request_timeout.count() < 0 || policy.stall_timeout.count() < 0) {
    throw std::invalid_argument("invalid text scheduler limits");
  }
  auto& pool = *host_.pool;
  PrepareStructuredOutput(pool.runner());
  const std::size_t capacity = pool.capacity();
  const auto capabilities = pool.runner().Descriptor().capabilities;
  for (std::size_t width = 1; width <= capacity; ++width) {
    const auto plan = pool.SelectDecodePlan(width);
    plans_.push_back({.width = plan.physical_width,
                      .batched = plan.kind == TextExecutionPlanKind::kBatched});
  }
  options_ = {
      .host = &table_,
      .plans = plans_.data(),
      .profile = profile,
      .capacity = capacity,
      .max_pending_requests = policy.max_pending_requests,
      .max_pending_requests_per_client = policy.max_pending_requests_per_client,
      .max_output_bytes_per_request = policy.max_output_bytes_per_request,
      .max_buffered_output_bytes_per_request =
          policy.max_buffered_output_bytes_per_request,
      .max_buffered_output_bytes_total = policy.max_buffered_output_bytes_total,
      .device_probe_interval_ms = Milliseconds(policy.device_probe_interval),
      .idle_interval_ms = Milliseconds(policy.idle_interval),
      .stall_timeout_ms = Milliseconds(policy.stall_timeout),
      .restore_beside_decoders_after_us = static_cast<std::uint64_t>(
          policy.restore_beside_decoders_after.count()),
      .restore_beside_rounds = policy.restore_beside_rounds,
      .batched_multi_token_decode_max_width =
          capabilities.batched_multi_token_decode_max_width,
      .shared_prefix_min_tokens =
          TextRunnerPool::Request::kSharedPrefixMinTokens,
      .log_progress = policy.log_progress,
      .shared_state = pool.shared_state(),
      .restores_beside_decode = pool.restores_beside_decode(),
      .incremental_prefill = capabilities.incremental_prefill,
      // Leaving the final selected token unexecuted saves a decode step only
      // when no state outlives the request. A retained frontier covers every
      // generated token, as after EOS or a multi-token step, so the next
      // turn continues the same history whether or not this one ran
      // speculatively.
      .skip_final_advance = !capabilities.final_token_advance_required &&
                            !capabilities.prefix_reuse,
      .incremental_text_is_exact = capabilities.incremental_text_is_exact,
      .multi_token_decode = capabilities.multi_token_decode,
      .constrained_multi_token_decode =
          capabilities.constrained_multi_token_decode,
      .batched_multi_token_decode = capabilities.batched_multi_token_decode,
  };
}

}  // namespace gufo::server::detail
