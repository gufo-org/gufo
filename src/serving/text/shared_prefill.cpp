#include "src/serving/text/shared_prefill.hpp"

#include <algorithm>
#include <chrono>
#include <exception>
#include <iomanip>
#include <sstream>

#include "src/runtime/logging/logging.hpp"

namespace gufo::server::detail {
namespace {

double TokensPerSecond(std::size_t tokens, double elapsed_ms) {
  return elapsed_ms > 0.0 ? static_cast<double>(tokens) * 1000.0 / elapsed_ms
                          : 0.0;
}

}  // namespace

std::vector<std::shared_ptr<ScheduledRequest>> SharedPrefillMembers(
    const std::deque<std::shared_ptr<ScheduledRequest>>& queue,
    std::size_t first, std::size_t budget, bool beside_decoders,
    const TextRunnerPool& pool, const sched::PrefillRate& rate,
    std::size_t unit_tokens) {
  std::vector<std::shared_ptr<ScheduledRequest>> members;
  if (budget == 0 || first >= queue.size())
    return members;
  const std::size_t cap = pool.BatchPrefillRows();
  std::size_t rows = 0;
  for (std::size_t index = first; index < queue.size() && members.size() < 8;
       ++index) {
    const auto& request = queue[index];
    // A pass reads one set of weights: a peer with a different adapter
    // selection must run on its own.
    if (!members.empty() && !members.front()->lora.Compatible(request->lora))
      continue;
    const std::size_t chunk = request->runner_request.BatchPrefillChunk(budget);
    // The policy chose the first request: when it cannot join, it runs alone.
    // Peers that ran instead would requeue behind it and leave it at the
    // front, skipped again every round.
    if (chunk == 0 && index == first)
      return {};
    if (chunk == 0)
      continue;
    // The first share sizes the pass: if it alone does not fit, this unit runs
    // alone, as it would have without a batch.
    if (members.empty() && chunk > cap)
      return {};
    if (rows + chunk > cap)
      continue;
    if (beside_decoders && !members.empty()) {
      // A short remainder attends over its whole context for a few tokens,
      // which the per-token rate does not price. The policy splits the chosen
      // request for it, and a shared pass cannot split: a peer the policy
      // would have split must not widen this one.
      const auto& peer = request->runner_request;
      const std::size_t position = peer.prefill_position();
      if (!sched::SharedPassFitsDecoderWait(rate, rows + chunk, position,
                                            peer.prompt_tokens() - position,
                                            unit_tokens))
        continue;
    }
    rows += chunk;
    members.push_back(request);
  }
  if (members.size() < 2)
    members.clear();
  return members;
}

void StepSharedPrefill(
    std::span<const std::shared_ptr<ScheduledRequest>> members,
    const sched::PrefillWork& work, std::size_t budget, TextRunnerPool& pool,
    bool incremental_prefill_supported,
    std::size_t& consecutive_active_prefill_chunks,
    const SharedPrefillSink& sink) {
  std::vector<std::shared_ptr<ScheduledRequest>> live;
  for (const auto& member : members) {
    if (!sink.complete_if_stopped(member))
      live.push_back(member);
  }
  if (live.size() < 2) {
    if (!live.empty())
      sink.step_alone(live.front(), work);
    return;
  }
  std::vector<TextRunnerPool::Request*> requests;
  requests.reserve(live.size());
  for (const auto& member : live) {
    if ((work.beside_decoders || pool.capacity() > 1) &&
        !incremental_prefill_supported) {
      member->result.prefill_fallback_reason =
          "incremental_prefill_unavailable";
    }
    member->phase.store(TextRequestPhase::kPrefilling,
                        std::memory_order_release);
    requests.push_back(&member->runner_request);
  }
  const auto start = std::chrono::steady_clock::now();
  std::vector<TextPrefillStep> steps;
  try {
    steps = pool.PrefillBatch(requests, budget);
  } catch (const std::invalid_argument&) {
    // The group no longer fits one pass (nothing was fed): run the front
    // request alone and let the rest keep their queue places.
    for (const auto& member : live)
      if (member->result.prefill_fallback_reason.empty())
        member->result.prefill_fallback_reason = "shared_prefill_unavailable";
    sink.step_alone(live.front(), work);
    return;
  } catch (...) {
    const auto failure = std::current_exception();
    for (const auto& member : live) {
      if (!sink.complete_if_stopped(member))
        sink.fail(member, failure);
    }
    return;
  }
  const double step_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - start)
                             .count();
  // A shared pass reads the weights once for several prompts, so its rows
  // arrive together and no single request's progress line shows it.
  if (Logger::Enabled(LogLevel::kInfo)) {
    try {
      std::size_t rows = 0;
      for (const auto& step : steps)
        rows += step.consumed_tokens;
      std::ostringstream line;
      line << "pass=shared requests=" << live.size() << " rows=" << rows
           << " pass_tps=" << TokensPerSecond(rows, step_ms);
      Logger::Info("prefill_plan", line.str());
    } catch (...) {
    }
  }
  // The rate sizes serial passes (layer groups, publication waits); a shared
  // pass reads its weights once for several prompts and would make a serial
  // pass look cheaper than it is.
  for (std::size_t index = 0; index < live.size(); ++index) {
    const auto& member = live[index];
    sink.account_step(member, steps[index], step_ms);
  }
  if (work.beside_decoders) {
    ++consecutive_active_prefill_chunks;
  } else {
    consecutive_active_prefill_chunks = 0;
  }
  for (std::size_t index = 0; index < live.size(); ++index) {
    const auto& member = live[index];
    if (work.beside_decoders) {
      ++member->result.active_decode_prefill_chunks;
      member->result.max_consecutive_active_prefill_chunks =
          std::max(member->result.max_consecutive_active_prefill_chunks,
                   consecutive_active_prefill_chunks);
    }
    if (sink.complete_if_stopped(member))
      continue;
    member->phase.store(steps[index].decode_ready
                            ? TextRequestPhase::kDecodeReady
                            : TextRequestPhase::kPrefilling,
                        std::memory_order_release);
  }
}

}  // namespace gufo::server::detail
