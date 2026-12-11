#ifndef GUFO_SERVING_TEXT_SHARED_PREFILL_HPP_
#define GUFO_SERVING_TEXT_SHARED_PREFILL_HPP_

#include <cstddef>
#include <deque>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "src/runtime/sched/policy.hpp"
#include "src/serving/text/scheduled_text_request.hpp"
#include "src/serving/text/text_model_runner.hpp"

namespace gufo::server::detail {

/// How long a lone prompt waits for simultaneous arrivals before its pass.
/// Shorter than a pass by three orders of magnitude; a request that misses it
/// costs one pass of weight reads.
inline constexpr std::chrono::milliseconds kSharedPrefillGather{1};

/// The chosen request and the peers that share one pass with it, in queue
/// order, or empty when the unit must stay unsplit for decoders (it runs with
/// layer groups) or fewer than two requests fit. A shared pass cannot yield
/// between layer groups, so it never widens one that does. Beside decoders,
/// the policy sized the unit for the chosen request alone, so a peer joins
/// only while the serial rate puts the whole pass within the decoders' wait
/// target.
std::vector<std::shared_ptr<ScheduledRequest>> SharedPrefillMembers(
    const std::deque<std::shared_ptr<ScheduledRequest>>& queue,
    std::size_t first, std::size_t budget, bool beside_decoders,
    const TextRunnerPool& pool, const sched::PrefillRate& rate,
    std::size_t unit_tokens);

/// What a shared prefill pass needs from the scheduler that runs it.
struct SharedPrefillSink {
  /// Whether the request stopped or failed before the pass; a stopped request
  /// leaves the pass.
  std::function<bool(const std::shared_ptr<ScheduledRequest>&)>
      complete_if_stopped;
  /// Runs one request alone when the group cannot share a pass after all.
  std::function<void(const std::shared_ptr<ScheduledRequest>&,
                     const sched::PrefillWork&)>
      step_alone;
  /// Fails a request whose share did not complete.
  std::function<void(const std::shared_ptr<ScheduledRequest>&,
                     std::exception_ptr)>
      fail;
  /// Records one share's step against its request.
  std::function<void(const std::shared_ptr<ScheduledRequest>&,
                     const TextPrefillStep&, double)>
      account_step;
};

/// Prefills `members` in one pass and accounts each share. Members that
/// stopped are dropped; a group of fewer than two left, or a pass that fed
/// nothing, falls back to `sink.step_alone` on the front request and leaves
/// the rest where they are.
void StepSharedPrefill(
    std::span<const std::shared_ptr<ScheduledRequest>> members,
    const sched::PrefillWork& work, std::size_t budget, TextRunnerPool& pool,
    bool incremental_prefill_supported,
    std::size_t& consecutive_active_prefill_chunks,
    const SharedPrefillSink& sink);

}  // namespace gufo::server::detail

#endif  // GUFO_SERVING_TEXT_SHARED_PREFILL_HPP_
