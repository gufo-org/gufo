#pragma once

#include <atomic>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "gufo/text_model.h"
#include "gufo/text_scheduler.h"
#include "src/serving/text/logprobs.hpp"
#include "src/serving/text/model/cpp/generation_trace.hpp"
#include "src/serving/text/text_lora.hpp"
#include "src/serving/text/text_model_runner.hpp"

namespace gufo::server {
struct TpConstraintSource;
}  // namespace gufo::server

namespace gufo::server::detail {

struct TextModelState;

/// A token's probabilities, and the same as the C interface names them: what
/// the `logprobs` of a scheduler event points to.
struct KeptLogprobs : GufoTextModelLogprobs {
  explicit KeptLogprobs(DecodedLogprobs token);
  // The views point into `decoded`.
  KeptLogprobs(const KeptLogprobs&) = delete;
  KeptLogprobs& operator=(const KeptLogprobs&) = delete;

  DecodedLogprobs decoded;

private:
  std::vector<GufoTextModelLogprob> views_;
};

/// The model side of one scheduled request (`lane` in gufo/text_scheduler.h).
/// The scheduler's worker uses it until the request ends, its consumer
/// afterwards.
struct SchedulerLane {
  // What the consumer still decodes with, also after the scheduler went.
  // First, so that it goes last. A lane never holds the backend: the
  // scheduler's own thread may release it.
  std::shared_ptr<TextRunnerPool> pool;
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
  sampling::SamplingConfig sampling;
  std::function<bool()> external_cancellation;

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
  std::deque<KeptLogprobs> logprobs;
  LogprobDecoder logprob_decoder;

  // What the last call lends to the scheduler.
  TextDecodeStep step;
  std::vector<GufoSchedulerToken> tokens;
  std::string text;

  // The consumer's: where the output starts, for the reasoning count and for
  // the trace, which has none for a raw completion.
  InitialOutputState initial{InitialOutputState::kContent};
  std::optional<InitialOutputState> traced_initial;
  /// Present only while `--trace` is armed.
  std::optional<GenerationTrace> trace;
  // What the end of the request lends.
  std::vector<GufoTextModelLogprobs> ended_logprobs;
  std::string component_cache_json;

  // A TP2 request, before `tp_begin`: the pair it runs on, what rank 1
  // rebuilds its constraint from, and why its options are invalid, which is
  // reported only after the pair had room for it.
  std::shared_ptr<const TextModelState> tp_model;
  std::shared_ptr<const TpConstraintSource> constraint_source;
  std::exception_ptr invalid;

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
  explicit SchedulerHost(std::shared_ptr<TextRunnerPool> runner_pool)
      : pool(std::move(runner_pool)) {}

  /// The function table, with this host as its context.
  [[nodiscard]] GufoSchedulerHost Table();

  const std::shared_ptr<TextRunnerPool> pool;
};

}  // namespace gufo::server::detail
