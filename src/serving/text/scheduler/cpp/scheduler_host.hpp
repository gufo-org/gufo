#pragma once

#include <atomic>
#include <cstdint>
#include <deque>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "gufo/text_scheduler.h"
#include "src/runtime/sched/policy.hpp"
#include "src/serving/text/logprobs.hpp"
#include "src/serving/text/text_generation_scheduler.hpp"
#include "src/serving/text/text_lora.hpp"
#include "src/serving/text/text_model_runner.hpp"
#include "src/serving/text/text_publication_wait.hpp"

namespace gufo::server::detail {

/// The model side of one scheduled request (`lane` in gufo/text_scheduler.h).
/// The scheduler's worker uses it until the request ends, its consumer
/// afterwards.
struct SchedulerLane {
  std::string client_id;
  std::vector<TextRunnerToken> prompt;
  std::shared_ptr<const TextPromptContext> prompt_context;
  RequestLora lora;
  // A row with input positions stays outside its mixed group. The scheduler
  // compares every peer with the first row, so a text row must never bridge
  // an image and a different scale.
  bool separate_decode{false};
  bool cache_prompt{true};
  bool cache_persist{true};
  bool cache_capture{true};
  std::size_t cache_prefix_tokens{0};
  // Tokens of the shared instructions (the leading system turns) the
  // runner may checkpoint for other conversations (#1672).
  std::size_t shared_prefix_tokens{0};
  bool chat_template{false};
  bool stop_at_eos{true};
  std::size_t requested_max_tokens{0};
  sampling::SamplingConfig sampling;
  TextGenerationScheduler::CancellationCheck external_cancellation;

  TextRunnerPool::Request runner_request;
  // Set while a worker reads the prompt's checkpoint into the page cache.
  std::shared_ptr<const std::atomic<bool>> disk_warm;
  // Shared session state (#715) reserved until the session claims it.
  std::optional<TextRunnerPool::StateTicket> state_ticket;
  // Set at admission: the runner can stop within a prompt.
  bool incremental_prefill{false};

  // The exception that ends the request, or its last work unit.
  std::exception_ptr failure;
  std::optional<ComponentCacheMetrics> component_cache;
  std::string cache_miss_reason;
  // References stay valid while it grows: queued pieces point into it.
  std::deque<DecodedLogprobs> logprobs;
  LogprobDecoder logprob_decoder;

  // What the last call lends to the scheduler.
  TextDecodeStep step;
  std::vector<GufoSchedulerToken> tokens;
  std::string text;

  // Set `prompt_context` first.
  void SetLora(LoraSnapshot selection) {
    separate_decode = selection && selection->decode_group && prompt_context &&
                      !prompt_context->TokenizationIndependent();
    lora = RequestLora(std::move(selection), prompt_context.get());
  }
  [[nodiscard]] const TextPromptContext* CacheInputs() const {
    return lora.Inputs(prompt_context.get());
  }
};

/// Runs the scheduler's work units on the pool. Everything but the lanes
/// belongs to the scheduler's worker thread.
class SchedulerHost {
public:
  SchedulerHost(std::shared_ptr<TextRunnerPool> runner_pool,
                sched::Policy scheduling_policy)
      : pool(std::move(runner_pool)), policy(std::move(scheduling_policy)) {}

  /// The function table, with this host as its context.
  [[nodiscard]] GufoSchedulerHost Table();

  const std::shared_ptr<TextRunnerPool> pool;
  const sched::Policy policy;
  PublicationWaitEstimate prefill_rate;
  // Reused by every decision.
  std::vector<sched::PrefillingRequest> prefilling;
  std::vector<sched::DecodingRequest> decoding;
};

}  // namespace gufo::server::detail
