#include "src/serving/text/shared_state_queue.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <exception>
#include <iterator>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "src/runtime/logging/logging.hpp"
#include "src/runtime/mem/ledger.hpp"
#include "src/serving/text/generation_metrics.hpp"

namespace gufo::server::detail {
namespace {
using Clock = TextGenerationScheduler::Clock;
constexpr auto kArrival = [](const SharedStateQueue::Request& request) {
  return request->id;
};
}  // namespace

void SharedStateQueue::Log(const ScheduledRequest& request,
                           std::string_view event) {
  std::ostringstream line;
  line << "event=" << event << " request=" << request.id << " prompt_tokens="
       << (request.runner_request ? request.runner_request.prompt_tokens()
                                  : request.prompt.size())
       << " generated_tokens=" << request.result.tokens.size()
       << " chargeable_bytes=" << mem::StateLedger::Process().ChargeableBytes();
  if (request.memory_wait_start)
    line << " wait_ms="
         << std::chrono::duration<double, std::milli>(
                Clock::now() - *request.memory_wait_start)
                .count();
  Logger::Info("memory", line.str());
}

bool SharedStateQueue::Reserve(ScheduledRequest& request) {
  if (request.state_ticket)
    return true;
  const auto tokens =
      pool_->StateClaimTokens(request.prompt.size(), request.token_limit);
  if (!tokens)
    throw TextGenerationError(
        TextGenerationErrorCode::kInsufficientMemoryPermanent,
        "prompt has " + std::to_string(request.prompt.size()) +
            " tokens but the shared session state holds at most " +
            std::to_string(pool_->MaxPromptTokens()));
  auto ticket = pool_->ReserveState(
      *tokens, request.prompt, request.CacheInputs(), request.cache_prompt,
      request.cache_prefix_tokens, request.cache_capture);
  if (!ticket)
    return false;
  request.state_ticket = std::move(*ticket);
  return true;
}

void SharedStateQueue::Wait(ScheduledRequest& request) {
  request.memory_waiting = true;
  request.memory_wait_start = Clock::now();
  waits.fetch_add(1, std::memory_order_relaxed);
  Log(request, "state_wait");
}

void SharedStateQueue::EndWait(ScheduledRequest& request) {
  Log(request, "state_wait_end");
  request.memory_waiting = false;
  request.memory_wait_start.reset();
}

bool SharedStateQueue::Park(ScheduledRequest& request) {
  try {
    if (!pool_->ParkState(request.runner_request))
      return false;
  } catch (const std::exception& error) {
    Logger::Warn("scheduler", "event=state_park_failed request=" +
                                  std::to_string(request.id) +
                                  " reason=" + error.what());
    return false;
  }
  parks.fetch_add(1, std::memory_order_relaxed);
  Log(request, "state_parked");
  return true;
}

bool SharedStateQueue::Grow(ScheduledRequest& request, std::size_t least) {
  const auto account = request.runner_request.state_account();
  if (!account)
    return true;
  const std::size_t prompt = request.runner_request.prompt_tokens();
  const std::size_t position = prompt + request.result.tokens.size();
  // Where this request ends: its token limit, or the context.
  const std::size_t context = pool_->runner().Descriptor().max_context;
  const std::size_t end = std::min(context, prompt + request.token_limit);
  const std::size_t need = account->need_tokens();
  if (need >= end || need >= position + kLeadTokens)
    return true;
  for (std::size_t step = TextRunnerPool::kStateDecodeTokens; step >= least;
       step /= 2) {
    if (pool_->ExtendState(request.runner_request,
                           std::min(end, position + step)))
      return true;
  }
  return false;
}

void SharedStateQueue::Extend(
    Queue& decoding, Queue& paused,
    const std::function<void(std::size_t)>& leaving,
    const std::function<void(ScheduledRequest&)>& resuming) {
  std::ranges::sort(paused, {}, kArrival);
  // A younger one never passes an older one, whose state it would take.
  while (!paused.empty() && Grow(*paused.front())) {
    auto request = std::move(paused.front());
    paused.pop_front();
    Log(*request, "state_resumed");
    request->memory_wait_start.reset();
    resuming(*request);
    decoding.push_back(std::move(request));
  }
  const auto pause = [&](const Request& request) {
    const auto it = std::ranges::find(decoding, request);
    if (it == decoding.end())
      return;
    request->memory_wait_start = Clock::now();
    pauses.fetch_add(1, std::memory_order_relaxed);
    Log(*request, "state_paused");
    leaving(static_cast<std::size_t>(it - decoding.begin()));
    paused.push_back(request);
    decoding.erase(it);
  };
  const auto make_room = [&](std::uint64_t id) {
    Request newest;
    for (const auto* queue : {&decoding, &paused}) {
      for (const auto& request : *queue) {
        if (request->id > (newest ? newest->id : id) &&
            !request->runner_request.state_parked())
          newest = request;
      }
    }
    if (!newest || !Park(*newest))
      return false;
    pause(newest);
    return true;
  };
  // Oldest first, so none parks for a request that then parks itself.
  std::vector<Request> running(decoding.begin(), decoding.end());
  std::ranges::sort(running, {}, kArrival);
  for (const auto& request : running) {
    while (!request->runner_request.state_parked() &&
           !Grow(*request, 2 * kLeadTokens)) {
      if (make_room(request->id))
        continue;
      pause(request);
      break;
    }
  }
}

SharedStateQueue::Request SharedStateQueue::Preempt(Queue& paused) {
  std::ranges::sort(paused, {}, kArrival);
  // Never the oldest: the others make room for it. Stopping a parked one
  // would free no session state.
  auto stopped = std::prev(paused.end());
  for (std::size_t i = paused.size(); i-- > 1;) {
    if (paused[i]->runner_request.state_parked())
      continue;
    if (Park(*paused[i]))
      return nullptr;
    stopped = paused.begin() + static_cast<std::ptrdiff_t>(i);
    break;
  }
  auto request = std::move(*stopped);
  paused.erase(stopped);
  preemptions.fetch_add(1, std::memory_order_relaxed);
  Metrics().request_preemptions.Add(1);
  Log(*request, "state_preempted");
  return request;
}

}  // namespace gufo::server::detail
