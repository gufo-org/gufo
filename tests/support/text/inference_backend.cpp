// TEST-ONLY, never linked into the product.
#include "tests/support/text/inference_backend.hpp"

#include <stdexcept>
#include <utility>

#include "src/runtime/logging/trace.hpp"
#include "src/serving/text/generation_parse/cpp/generation_parse.hpp"
#include "src/serving/text/model/cpp/text_model_state.hpp"
#include "tests/support/text/text_bridge.hpp"

namespace gufo::server {
namespace {

using testing::Bytes;
using testing::Received;

/// What the loaded model says of itself; null before a load.
std::shared_ptr<const detail::TextModelState> StateOf(const TextModel& model) {
  return static_cast<const detail::TextModelHost*>(model.Table().context)
      ->Snapshot();
}

/// The names a call goes by.
struct Caller {
  explicit Caller(std::string_view client)
      : request_id(Trace::CurrentRequest()), client_id(client) {}

  std::string request_id;
  std::string client_id;
  GufoTextModelCaller view{.request_id = Bytes(request_id),
                           .client = Bytes(client_id)};
};

GufoTestTextStart StartOf(std::size_t max_tokens, bool observe,
                          bool return_progress,
                          const testing::SharedCancel& cancel) {
  return {.max_tokens = max_tokens,
          .observe = observe,
          .return_progress = return_progress,
          .cancel = cancel.get()};
}

/// A raw prompt as C names it; the arguments outlive it.
struct Completion {
  Completion(std::string_view prompt, const sampling::SamplingConfig& sampling,
             const std::vector<std::string>& stop_sequences,
             std::span<const ext::TextLoraScale> adapters)
      : view{} {
    for (const auto& stop : stop_sequences)
      stops.push_back(Bytes(stop));
    for (const auto& adapter : adapters)
      lora.push_back({.id = static_cast<std::uint32_t>(adapter.id),
                      .scale = adapter.scale});
    view.prompt = Bytes(prompt);
    view.own_sampling = &sampling;
    view.stops = stops.data();
    view.stop_count = stops.size();
    view.lora = lora.data();
    view.lora_count = lora.size();
    view.has_logprobs = sampling.logprobs.has_value();
    view.top_logprobs = sampling.logprobs.value_or(0);
  }

  std::vector<GufoTextModelBytes> stops;
  std::vector<GufoTextModelLora> lora;
  GufoTextModelCompletion view;
};

class StartedRequest final : public TextGenerationBackend::GenerationRequest {
public:
  StartedRequest(std::shared_ptr<TextModel> model, GufoTestTextRequest* request,
                 const GufoTextModelChat* chat)
      : model_(std::move(model)),
        request_(request),
        parse_(chat == nullptr ? nullptr : model_->Table().chat_parse(chat)) {}

  TextGenerationBackend::Result Wait(
      const TextGenerationBackend::TokenCallback& on_token,
      const TextGenerationBackend::ProgressCallback& on_progress,
      const TextGenerationBackend::StartCallback& on_start) override {
    return request_.Wait(on_token, on_progress, on_start);
  }
  void Cancel() noexcept override { request_.Cancel(); }
  [[nodiscard]] bool EnforcesToolArguments() const override {
    return parse_ == nullptr ||
           (parse_->flags & GUFO_GENERATION_UNENFORCED_VALUES) == 0;
  }

private:
  // A deferred chat still prepares its prompt after its backend went.
  std::shared_ptr<TextModel> model_;
  testing::RustRequest request_;
  // The chat's, which the request keeps.
  const GufoGenerationConfig* parse_;
};

std::shared_ptr<TextGenerationBackend::GenerationRequest> Started(
    const std::shared_ptr<TextModel>& model, GufoTestTextRequest* request,
    const Received& received, const GufoTextModelChat* chat = nullptr) {
  received.Check();
  if (request == nullptr)
    throw std::runtime_error("text request failed internally");
  return std::make_shared<StartedRequest>(model, request, chat);
}

/// A call of the model's table that gives a value.
template<class T, class F>
std::optional<T> Asked(const F& call) {
  Received received;
  T value{};
  const bool done = call(&value, received);
  if (received.missing())
    return std::nullopt;
  received.Check();
  return done ? std::optional(std::move(value)) : std::nullopt;
}

/// `call` with the chat as C names it.
template<class F>
void WithChat(const TextModel& model, const GufoTextModel& calls,
              const ChatRequest& request, const F& call) {
  DecodedChatRequest decoded;
  decoded.chat = request;
  GufoTextModelChatFacts facts{};
  const std::unique_ptr<GufoTextModelChat, void (*)(GufoTextModelChat*)> chat(
      model.NewChat(std::move(decoded), &facts), calls.release_chat);
  call(chat.get());
}

}  // namespace

InferenceBackend::InferenceBackend() : model_(std::make_shared<TextModel>()) {}
InferenceBackend::InferenceBackend(std::shared_ptr<TextModel> model)
    : model_(std::move(model)) {}
InferenceBackend::~InferenceBackend() = default;

bool InferenceBackend::load(const std::string& model_path, std::string* error,
                            std::uint32_t max_context,
                            std::size_t session_count,
                            TextSchedulerPolicy scheduler_policy,
                            const TextSpeculativeConfig& speculative_config,
                            const TextDiskCacheConfig& disk_cache_config,
                            const std::string& vision_model_path,
                            TextRunnerRamCacheOptions ram_cache_config,
                            bool enable_yarn,
                            const PrepareRunnerOptions& prepare_runner_options,
                            const LoadProgress& on_progress) {
  return model_->load(model_path, error, max_context, session_count,
                      scheduler_policy, speculative_config, disk_cache_config,
                      vision_model_path, ram_cache_config, enable_yarn,
                      prepare_runner_options, on_progress);
}

bool InferenceBackend::load(std::shared_ptr<ext::TextModelRunner> runner,
                            std::string* error, std::size_t session_count,
                            TextSchedulerPolicy scheduler_policy,
                            const TextDiskCacheConfig& disk_cache_config,
                            TextRunnerRamCacheOptions ram_cache_config,
                            const ext::TextLoraOptions& lora) {
  return model_->load(std::move(runner), error, session_count, scheduler_policy,
                      disk_cache_config, ram_cache_config, lora);
}

void InferenceBackend::set_tp_pair(std::shared_ptr<TpServePair> pair) {
  model_->set_tp_pair(std::move(pair));
}
bool InferenceBackend::run_tp_worker(std::string* error) {
  return model_->run_tp_worker(error);
}
void InferenceBackend::end_tp_pair() noexcept {
  model_->end_tp_pair();
}
void InferenceBackend::stop_tp_worker() noexcept {
  model_->stop_tp_worker();
}
bool InferenceBackend::finish_tp_store(bool peer_ended) {
  return model_->finish_tp_store(peer_ended);
}
std::string InferenceBackend::tp_failure() const {
  return model_->tp_failure();
}

std::vector<LoraListing> InferenceBackend::lora_adapters() const {
  const auto state = StateOf(*model_);
  return state && state->registry ? state->registry->List()
                                  : std::vector<LoraListing>{};
}

std::vector<std::string> InferenceBackend::model_ids() const {
  const auto state = StateOf(*model_);
  if (state == nullptr)
    return {"unknown"};
  std::vector<std::string> ids{state->model_id};
  ids.insert(ids.end(), state->extra_model_ids.begin(),
             state->extra_model_ids.end());
  return ids;
}
std::string InferenceBackend::model_path() const {
  const auto state = StateOf(*model_);
  return state ? state->model_path : std::string();
}
std::string InferenceBackend::build_info() const {
  const auto state = StateOf(*model_);
  return state ? state->build_info : std::string();
}
InferenceBackend::RequestCapabilities InferenceBackend::request_capabilities()
    const {
  const auto state = StateOf(*model_);
  return {state && state->supports_images,
          state && state->registry ? state->registry->size() : 0};
}
ModelRecord InferenceBackend::served() const {
  const auto state = StateOf(*model_);
  return state ? *state->record : TextGenerationBackend::served();
}

void InferenceBackend::replace_lora(
    std::span<const ext::TextLoraScale> entries) {
  std::vector<GufoTextModelLora> lora;
  lora.reserve(entries.size());
  for (const auto& entry : entries)
    lora.push_back(
        {.id = static_cast<std::uint32_t>(entry.id), .scale = entry.scale});
  const auto calls = model_->Table();
  Received received;
  calls.replace_lora(calls.context, lora.data(), lora.size(), received.out());
  if (received.missing())
    return TextGenerationBackend::replace_lora(entries);
  received.Check();
}

std::string InferenceBackend::model_id() const {
  return model_->model_id();
}
bool InferenceBackend::ready() const {
  return model_->ready();
}
bool InferenceBackend::device_lost() const {
  return model_->device_lost();
}
std::uint32_t InferenceBackend::max_context() const {
  return model_->max_context();
}
std::optional<std::uint32_t> InferenceBackend::draft_limit() const {
  return model_->draft_limit();
}
InferenceBackend::SamplingDefaults InferenceBackend::sampling_defaults() const {
  return model_->sampling_defaults();
}
ReasoningOptions InferenceBackend::reasoning_defaults() const {
  return model_->reasoning_defaults();
}
InferenceBackend::InitialOutputState InferenceBackend::initial_output_state(
    const ChatRequest& request) const {
  return model_->initial_output_state(request);
}
void InferenceBackend::set_model_ids(std::vector<std::string> model_ids) {
  model_->set_model_ids(std::move(model_ids));
}
void InferenceBackend::set_served_artifact(const std::string& model_path,
                                           const std::string& build_info) {
  model_->set_served_artifact(model_path, build_info);
}
void InferenceBackend::set_sampling_defaults(
    std::size_t max_tokens, const sampling::SamplingConfig& sampling,
    sampling::SamplingOverrides supplied) {
  model_->set_sampling_defaults(max_tokens, sampling, supplied);
}
void InferenceBackend::set_reasoning_defaults(
    const ReasoningOptions& reasoning) {
  model_->set_reasoning_defaults(reasoning);
}

std::vector<InferenceBackend::SessionState> InferenceBackend::session_states()
    const {
  std::vector<SessionState> states;
  const auto* backend = rust();
  if (backend == nullptr)
    return states;
  for (const auto& session : testing::SessionsOf(backend))
    states.push_back(
        testing::SessionStateOf(session, gufo_test_text_speculative(backend)));
  return states;
}

std::optional<InferenceBackend::SharedState> InferenceBackend::shared_state()
    const {
  const auto* backend = rust();
  return backend == nullptr ? std::nullopt
                            : testing::SharedStateOf(model_->Table(), backend);
}

std::optional<InferenceBackend::PromptAdmissionBudget>
InferenceBackend::prompt_admission_budget() const {
  GufoTestTextBudget budget{};
  const auto* backend = rust();
  if (backend == nullptr || !gufo_test_text_prompt_budget(backend, &budget))
    return std::nullopt;
  return PromptAdmissionBudget{.budget_bytes = budget.budget_bytes,
                               .used_bytes = budget.used_bytes,
                               .available_bytes = budget.available_bytes};
}

InferenceBackend::Result InferenceBackend::complete(
    std::string_view prompt, std::size_t max_tokens,
    const sampling::SamplingConfig& sampling,
    const CancellationCheck& is_cancelled, const TokenCallback& on_token,
    std::string_view client_id, const std::vector<std::string>& stop_sequences,
    bool cache_prompt, bool cache_persist, bool cache_capture) {
  const auto* backend = rust();
  if (backend == nullptr)
    return {};
  if (on_token)
    return start_complete(prompt, max_tokens, sampling, is_cancelled, true,
                          false, client_id, stop_sequences, false, cache_prompt,
                          cache_persist, cache_capture, {})
        ->Wait(on_token);
  const Caller caller(client_id);
  const testing::SharedCancel cancel(is_cancelled);
  Completion completion(prompt, sampling, stop_sequences, {});
  completion.view.cache_prompt = cache_prompt;
  completion.view.cache_persist = cache_persist;
  completion.view.cache_capture = cache_capture;
  const auto start = StartOf(max_tokens, false, false, cancel);
  Received received;
  Result result;
  gufo_test_text_complete(backend, &caller.view, &completion.view, &start,
                          testing::KeepResult, &result, received.out());
  received.Check();
  return result;
}

std::shared_ptr<InferenceBackend::GenerationRequest>
InferenceBackend::start_complete(
    std::string_view prompt, std::size_t max_tokens,
    const sampling::SamplingConfig& sampling,
    const CancellationCheck& is_cancelled, bool stream_output, bool ignore_eos,
    std::string_view client_id, const std::vector<std::string>& stop_sequences,
    bool return_progress, bool cache_prompt, bool cache_persist,
    bool cache_capture, std::span<const ext::TextLoraScale> lora) {
  const auto* backend = rust();
  if (backend == nullptr)
    return TextGenerationBackend::start_complete(
        prompt, max_tokens, sampling, is_cancelled, stream_output, ignore_eos,
        client_id, stop_sequences, return_progress, cache_prompt, cache_persist,
        cache_capture, lora);
  const Caller caller(client_id);
  const testing::SharedCancel cancel(is_cancelled);
  Completion completion(prompt, sampling, stop_sequences, lora);
  completion.view.cache_prompt = cache_prompt;
  completion.view.cache_persist = cache_persist;
  completion.view.cache_capture = cache_capture;
  completion.view.ignore_eos = ignore_eos;
  const auto start =
      StartOf(max_tokens, stream_output, return_progress, cancel);
  Received received;
  auto* request = gufo_test_text_start_completion(
      backend, &caller.view, &completion.view, &start, received.out());
  return Started(model_, request, received);
}

std::shared_ptr<InferenceBackend::GenerationRequest>
InferenceBackend::start_chat(const ChatRequest& request, std::size_t max_tokens,
                             const sampling::SamplingConfig& sampling,
                             const CancellationCheck& is_cancelled,
                             bool stream_output) {
  const auto* backend = rust();
  if (backend == nullptr)
    return TextGenerationBackend::start_chat(request, max_tokens, sampling,
                                             is_cancelled, stream_output);
  const Caller caller(request.client_id);
  const testing::SharedCancel cancel(is_cancelled);
  DecodedChatRequest decoded;
  decoded.chat = request;
  decoded.sampling = sampling;
  decoded.stream = stream_output;
  GufoTextModelChatFacts facts{};
  auto* chat = model_->NewChat(std::move(decoded), &facts);
  const auto start =
      StartOf(max_tokens, stream_output, request.return_progress, cancel);
  Received received;
  auto* started = gufo_test_text_start_chat(backend, &caller.view, chat, &facts,
                                            &start, received.out());
  return Started(model_, started, received, chat);
}

InferenceBackend::Result InferenceBackend::chat(
    const ChatRequest& request, std::size_t max_tokens,
    const sampling::SamplingConfig& sampling,
    const CancellationCheck& is_cancelled, const TokenCallback& on_token) {
  if (rust() == nullptr)
    return {};
  return start_chat(request, max_tokens, sampling, is_cancelled,
                    on_token != nullptr)
      ->Wait(on_token);
}

InferenceBackend::Result InferenceBackend::chat(
    const std::vector<tokenization::ChatMessage>& messages,
    std::size_t max_tokens, const sampling::SamplingConfig& sampling,
    const CancellationCheck& is_cancelled) {
  return chat(ChatRequest{messages}, max_tokens, sampling, is_cancelled);
}

std::size_t InferenceBackend::count_tokens(std::string_view text) const {
  const auto tokens = tokenize(text);
  return tokens ? tokens->size() : 0;
}

std::optional<std::vector<std::uint32_t>> InferenceBackend::tokenize(
    std::string_view text) const {
  const auto calls = model_->Table();
  const Caller caller({});
  return Asked<std::vector<std::uint32_t>>([&](auto* tokens, auto& received) {
    const bool done = calls.tokenize(calls.context, &caller.view, Bytes(text),
                                     received.out());
    *tokens = std::move(received.tokens);
    return done;
  });
}

std::optional<std::size_t> InferenceBackend::count_chat_tokens(
    const ChatRequest& request) const {
  if (rust() == nullptr)
    return std::nullopt;
  const auto calls = model_->Table();
  const Caller caller(request.client_id);
  std::optional<std::size_t> count;
  WithChat(*model_, calls, request, [&](const GufoTextModelChat* chat) {
    count = Asked<std::size_t>([&](auto* tokens, auto& received) {
      return calls.count_chat(calls.context, &caller.view, chat, tokens,
                              received.out());
    });
  });
  return count;
}

std::optional<std::string> InferenceBackend::render_chat_prompt(
    const ChatRequest& request) const {
  if (rust() == nullptr)
    return std::nullopt;
  const auto calls = model_->Table();
  const Caller caller(request.client_id);
  std::optional<std::string> prompt;
  WithChat(*model_, calls, request, [&](const GufoTextModelChat* chat) {
    prompt = Asked<std::string>([&](auto* text, auto& received) {
      const bool done =
          calls.render_chat(calls.context, &caller.view, chat, received.out());
      *text = std::move(received.text);
      return done;
    });
  });
  return prompt;
}

}  // namespace gufo::server
