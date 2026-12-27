// TEST-ONLY, never linked into the product.
#include "tests/support/text/text_generation_scheduler.hpp"

#include <exception>
#include <stdexcept>
#include <utility>

#include "src/runtime/logging/trace.hpp"
#include "src/serving/text/model/cpp/scheduler_setup.hpp"
#include "src/serving/text/model/cpp/text_model_calls.hpp"
#include "src/serving/text/model/cpp/text_model_state.hpp"
#include "src/serving/text/scheduler/cpp/scheduler_host.hpp"
#include "src/serving/text/stop_sequences.hpp"
#include "tests/support/text/text_bridge.hpp"

namespace gufo::server {

using detail::SchedulerLane;

struct TextGenerationScheduler::Request::Impl {
  Impl(GufoTestTextRequest* started, SchedulerLane* its_lane)
      : request(started), lane(its_lane) {}

  testing::RustRequest request;
  // The request's, freed with it.
  SchedulerLane* lane;
  bool waited{false};
};

struct TextGenerationScheduler::Impl {
  struct Free {
    void operator()(GufoTestTextScheduler* scheduler) const noexcept {
      gufo_test_text_scheduler_free(scheduler);
    }
  };

  Impl(std::shared_ptr<TextRunnerPool> runner_pool,
       const TextSchedulerPolicy& policy)
      : setup(runner_pool, policy), pool(std::move(runner_pool)) {
    auto state = std::make_shared<detail::TextModelState>();
    state->pool = pool;
    state->max_context = pool->runner().Descriptor().max_context;
    model.state = std::move(state);
    calls = detail::ModelCalls(model, false);
    const auto& claim = pool->resource_claim();
    const bool budgeted = claim.prompt_state_bytes_per_token &&
                          claim.prompt_admission_budget_bytes;
    const GufoTextBackendOptions options{
        .model = &calls,
        .scheduler = &setup.options(),
        .max_context = pool->runner().Descriptor().max_context,
        .state_bytes_per_token =
            budgeted ? *claim.prompt_state_bytes_per_token : 0,
        .state_budget_bytes =
            budgeted && *claim.prompt_state_bytes_per_token != 0
                ? *claim.prompt_admission_budget_bytes
                : 0,
        .request_timeout_ms =
            static_cast<std::uint64_t>(policy.request_timeout.count()),
        .stream_start_delay_ms =
            static_cast<std::uint64_t>(policy.stream_start_delay.count()),
    };
    scheduler.reset(gufo_test_text_scheduler_new(&options));
    if (!scheduler)
      throw std::runtime_error("text generation scheduler did not start");
  }

  [[nodiscard]] const GufoTextBackend* backend() const {
    return gufo_test_text_scheduler_backend(scheduler.get());
  }
  [[nodiscard]] GufoSchedulerStats Stats() const {
    GufoSchedulerStats stats{};
    gufo_test_text_stats(backend(), &stats);
    return stats;
  }

  detail::SchedulerSetup setup;
  std::shared_ptr<TextRunnerPool> pool;
  detail::TextModelHost model;
  GufoTextModel calls{};
  // Last: it ends before what it uses.
  std::unique_ptr<GufoTestTextScheduler, Free> scheduler;
};

TextGenerationScheduler::Request::Request() = default;
TextGenerationScheduler::Request::Request(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
TextGenerationScheduler::Request::~Request() = default;
TextGenerationScheduler::Request::Request(Request&&) noexcept = default;
TextGenerationScheduler::Request& TextGenerationScheduler::Request::operator=(
    Request&&) noexcept = default;

TextGenerationScheduler::Request::operator bool() const noexcept {
  return impl_ != nullptr;
}

std::uint64_t TextGenerationScheduler::Request::id() const noexcept {
  return *this ? impl_->request.id() : 0;
}

TextRequestPhase TextGenerationScheduler::Request::phase() const noexcept {
  return *this ? static_cast<TextRequestPhase>(impl_->request.phase())
               : TextRequestPhase::kTerminal;
}

#ifdef GUFO_CACHE_TESTING
bool SnapshotPendingForTesting(
    const TextGenerationScheduler::Request& request) {
  return request && request.impl_->lane->runner_request.SnapshotPending();
}
#endif

TextGenerationScheduler::Result TextGenerationScheduler::Request::Wait(
    const TokenCallback& on_token, const ProgressCallback& on_progress,
    const StartCallback& on_start) {
  if (!*this)
    throw std::logic_error("text scheduler request is empty");
  if (std::exchange(impl_->waited, true))
    throw std::logic_error("text scheduler request was already consumed");
  auto result = impl_->request.Wait(on_token, on_progress, on_start);
  // The C interface gives neither token ids nor the cache's whole account.
  result.component_cache = impl_->lane->component_cache;
  result.logprobs.clear();
  for (const auto& token : impl_->lane->logprobs)
    result.logprobs.push_back(token.decoded);
  // An ended request does not keep the sessions of a scheduler that is gone.
  impl_->lane->pool = nullptr;
  return result;
}

void TextGenerationScheduler::Request::Cancel() noexcept {
  if (*this)
    impl_->request.Cancel();
}

TextGenerationScheduler::TextGenerationScheduler(
    std::shared_ptr<TextRunnerPool> runner_pool,
    TextSchedulerPolicy scheduler_policy)
    : impl_(std::make_unique<Impl>(std::move(runner_pool), scheduler_policy)) {}

TextGenerationScheduler::~TextGenerationScheduler() = default;

const TextModelRunner& TextGenerationScheduler::runner() const noexcept {
  return impl_->pool->runner();
}

std::size_t TextGenerationScheduler::capacity() const noexcept {
  return impl_->pool->capacity();
}

bool TextGenerationScheduler::device_lost() const noexcept {
  return gufo_text_backend_device_lost(impl_->backend());
}

std::vector<TextGenerationScheduler::SessionState>
TextGenerationScheduler::SessionStates() const {
  std::vector<SessionState> states;
  for (const auto& session : testing::SessionsOf(impl_->backend()))
    states.push_back(testing::SessionStateOf(
        session, gufo_test_text_speculative(impl_->backend())));
  return states;
}

std::size_t TextGenerationScheduler::buffered_output_bytes() const noexcept {
  return impl_->Stats().buffered_output_bytes;
}

std::size_t TextGenerationScheduler::max_buffered_output_bytes()
    const noexcept {
  return impl_->Stats().max_buffered_output_bytes;
}

std::optional<TextGenerationScheduler::PromptAdmissionBudget>
TextGenerationScheduler::PromptAdmissionBudgetSnapshot() const {
  GufoTestTextBudget budget{};
  if (!gufo_test_text_prompt_budget(impl_->backend(), &budget))
    return std::nullopt;
  return PromptAdmissionBudget{.budget_bytes = budget.budget_bytes,
                               .used_bytes = budget.used_bytes,
                               .available_bytes = budget.available_bytes};
}

std::optional<TextGenerationBackend::SharedState>
TextGenerationScheduler::SharedStateSnapshot() const {
  return testing::SharedStateOf(impl_->calls, impl_->backend());
}

TextGenerationScheduler::Request TextGenerationScheduler::Submit(
    std::vector<TextRunnerToken> prompt, std::size_t max_tokens,
    const sampling::SamplingConfig& sampling,
    const CancellationCheck& is_cancelled, bool publish_token_pieces) {
  return Submit(std::move(prompt), max_tokens, sampling, is_cancelled,
                publish_token_pieces, RequestMetadata{});
}

TextGenerationScheduler::Request TextGenerationScheduler::Submit(
    std::vector<TextRunnerToken> prompt, std::size_t max_tokens,
    const sampling::SamplingConfig& sampling,
    const CancellationCheck& is_cancelled, bool publish_token_pieces,
    RequestMetadata metadata) {
  const auto prompt_tokens = prompt.size();
  // As the model checks a request's options: a prompt's length goes first.
  if (prompt_tokens != 0 &&
      prompt_tokens < impl_->pool->runner().Descriptor().max_context) {
    sampling.Validate();
    ValidateStopSequences(metadata.stop_sequences);
  }

  auto lane = std::make_unique<SchedulerLane>();
  lane->pool = impl_->pool;
  lane->client_id =
      metadata.client_id.empty() ? "anonymous" : std::move(metadata.client_id);
  lane->prompt = std::move(prompt);
  lane->prompt_context = std::move(metadata.prompt_context);
  lane->SetLora(std::move(metadata.lora));
  lane->cache_prompt = metadata.cache_prompt;
  lane->cache_persist = metadata.cache_persist;
  lane->cache_capture = metadata.cache_capture;
  lane->cache_prefix_tokens = metadata.cache_prefix_tokens;
  lane->shared_prefix_tokens = metadata.shared_prefix_tokens;
  lane->chat_template = metadata.chat_template;
  lane->stop_at_eos = metadata.stop_at_eos;
  lane->sampling = sampling;
  lane->external_cancellation = is_cancelled;
  lane->traced_initial = metadata.initial_output_state;
  if (metadata.initial_output_state)
    lane->initial = *metadata.initial_output_state;

  std::vector<GufoTextModelBytes> stops;
  stops.reserve(metadata.stop_sequences.size());
  for (const auto& sequence : metadata.stop_sequences)
    stops.push_back(testing::Bytes(sequence));
  const auto now = Clock::now();
  const auto nanoseconds = [](Clock::duration duration) {
    return std::chrono::nanoseconds(duration).count();
  };
  const auto request_id = Trace::CurrentRequest();
  // The request owns the lane from here, also when it is refused.
  auto* kept = lane.release();
  const std::string client_id = kept->client_id;
  const GufoTestTextSubmit submit{
      .caller = {.request_id = testing::Bytes(request_id),
                 .client = testing::Bytes(client_id)},
      .lane = {.lane = kept,
               .prompt_tokens = prompt_tokens,
               .cache_prompt = kept->cache_prompt,
               .cache_capture = kept->cache_capture,
               .adapted = kept->lora.active(),
               .external_cancellation = kept->external_cancellation != nullptr},
      .max_tokens = max_tokens,
      .stops = stops.data(),
      .stop_count = stops.size(),
      .observe = publish_token_pieces,
      .return_progress = metadata.return_progress,
      .age_ns = nanoseconds(now - metadata.request_start),
      .deadline_ns = metadata.deadline ? nanoseconds(*metadata.deadline - now)
                                       : GUFO_SCHEDULER_NEVER,
  };
  testing::Received received;
  auto* request =
      gufo_test_text_submit(impl_->scheduler.get(), &submit, received.out());
  received.Check();
  if (request == nullptr)
    throw std::runtime_error("text generation scheduler failed internally");
  return Request(std::make_unique<Request::Impl>(request, kept));
}

TextGenerationScheduler::Request TextGenerationScheduler::Submit(
    std::vector<TextRunnerToken> prompt, std::size_t max_tokens,
    float temperature, const CancellationCheck& is_cancelled,
    bool publish_token_pieces) {
  return Submit(std::move(prompt), max_tokens, temperature, is_cancelled,
                publish_token_pieces, RequestMetadata{});
}

TextGenerationScheduler::Request TextGenerationScheduler::Submit(
    std::vector<TextRunnerToken> prompt, std::size_t max_tokens,
    float temperature, const CancellationCheck& is_cancelled,
    bool publish_token_pieces, RequestMetadata metadata) {
  sampling::SamplingConfig config;
  config.temperature = temperature;
  return Submit(std::move(prompt), max_tokens, config, is_cancelled,
                publish_token_pieces, std::move(metadata));
}

}  // namespace gufo::server
