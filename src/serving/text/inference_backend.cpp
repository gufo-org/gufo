#include "src/serving/text/inference_backend.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gufo/ext/text.hpp"
#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/serving/text/text_generation_scheduler.hpp"
#include "src/serving/text/text_model_runner.hpp"

namespace gufo::server {

namespace {

using Clock = std::chrono::steady_clock;

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

bool DiskCacheEnabled(const TextDiskCacheConfig& config) {
  return !config.directory.empty() && config.capacity_bytes > 0;
}

}  // namespace

std::size_t CountReasoningTokens(
    std::string_view text, std::span<const std::size_t> ends,
    TextGenerationBackend::InitialOutputState initial,
    const ext::ReasoningMarkup& reasoning) {
  using State = TextGenerationBackend::InitialOutputState;
  if (TextGenerationBackend::IsContent(initial) || reasoning.close.empty() ||
      (initial == State::kAuto && reasoning.open.empty()))
    return 0;
  std::size_t begin = 0;
  if (initial == State::kAuto) {
    const auto leading = text.find_first_not_of(" \t\r\n");
    if (leading == std::string_view::npos ||
        !text.substr(leading).starts_with(reasoning.open))
      return 0;
    begin = leading + reasoning.open.size();
  } else if (text.starts_with(reasoning.open)) {
    begin = reasoning.open.size();
  }
  const auto end = std::min(text.find(reasoning.close, begin), text.size());
  if (begin >= end)
    return 0;
  const auto first = std::ranges::upper_bound(ends, begin);
  const auto last = std::lower_bound(first, ends.end(), end);
  return static_cast<std::size_t>(last - first) + 1;
}

std::size_t CountReasoningTokens(
    std::span<const tokenization::TokenId> tokens,
    TextGenerationBackend::InitialOutputState initial,
    const ext::ReasoningMarkup& reasoning,
    const std::function<std::string(tokenization::TokenId)>& decode) {
  // The parsers match delimiters in text, and tokens at their edges can merge
  // with neighbouring output, so match in text too and map back to tokens.
  std::string text;
  std::vector<std::size_t> ends;
  ends.reserve(tokens.size());
  for (const auto token : tokens) {
    text += decode(token);
    ends.push_back(text.size());
  }
  return CountReasoningTokens(text, ends, initial, reasoning);
}

struct InferenceBackend::Impl {
  struct State {
    std::shared_ptr<TextGenerationScheduler> scheduler;
    std::shared_ptr<TextLoraRegistry> registry;
    LoraSnapshot Admit(std::span<const ext::TextLoraScale> entries) const {
      if (registry)
        return registry->Admit(entries);
      if (!entries.empty())
        throw std::invalid_argument("lora entry 0: no registered adapters");
      return {};
    }
    std::string model_id;
    std::vector<std::string> extra_model_ids;
    SamplingDefaults sampling_defaults;
    std::uint32_t max_context{0};
    bool supports_images{false};
    ReasoningOptions reasoning_defaults;
    std::string model_path;
    std::string build_info;
  };

  class ScheduledGenerationRequest final : public GenerationRequest {
  public:
    ScheduledGenerationRequest(
        std::shared_ptr<const State> model_state,
        TextGenerationScheduler::Request scheduled_request,
        InitialOutputState initial = InitialOutputState::kContent,
        std::optional<sampling::JsonConstraint::ToolFormat> tool_format = {},
        std::string tool_dialect = {}, bool qwen_verbatim_values = false)
        : state_(std::move(model_state)),
          request_(std::move(scheduled_request)),
          tool_format_(tool_format),
          tool_dialect_(std::move(tool_dialect)),
          qwen_verbatim_values_(qwen_verbatim_values),
          initial_(initial),
          reasoning_(state_->scheduler->runner().ReasoningDelimiters()) {}

    Result Wait(const TokenCallback& on_token,
                const ProgressCallback& on_progress,
                const StartCallback& on_start) override {
      auto result = request_.Wait(on_token, on_progress, on_start);
      const auto& runner = state_->scheduler->runner();
      // A runner may publish markup its raw tokens never spell, so count in
      // the emitted text when the scheduler recorded it.
      result.reasoning_tokens =
          !result.piece_ends.empty()
              ? CountReasoningTokens(result.text, result.piece_ends, initial_,
                                     reasoning_)
              : CountReasoningTokens(
                    result.tokens, initial_, reasoning_,
                    [&runner](tokenization::TokenId token) {
                      return runner.Decode(std::span(&token, 1));
                    });
      return result;
    }

    void Cancel() noexcept override { request_.Cancel(); }

    ext::ReasoningMarkup ReasoningDelimiters() const override {
      return reasoning_;
    }

    std::optional<sampling::JsonConstraint::ToolFormat> ToolFormat()
        const override {
      return tool_format_;
    }

    std::optional<std::string> ToolDialectId() const override {
      return tool_dialect_;
    }

    bool QwenVerbatimValues() const override { return qwen_verbatim_values_; }

  private:
    std::shared_ptr<const State> state_;
    TextGenerationScheduler::Request request_;
    const std::optional<sampling::JsonConstraint::ToolFormat> tool_format_;
    const std::string tool_dialect_;
    const bool qwen_verbatim_values_;
    const InitialOutputState initial_;
    const ext::ReasoningMarkup reasoning_;
  };

  // Prepares and runs a chat when waited, with the selection admitted at
  // its start.
  class DeferredChat final : public GenerationRequest {
  public:
    using Run =
        std::function<Result(const TokenCallback&, const CancellationCheck&)>;
    DeferredChat(Run run, CancellationCheck external)
        : run_(std::move(run)), external_(std::move(external)) {}
    Result Wait(const TokenCallback& on_token, const ProgressCallback&,
                const StartCallback&) override {
      if (waited_.exchange(true, std::memory_order_acq_rel))
        throw std::logic_error("generation request was already consumed");
      return run_(on_token, [this] {
        return cancelled_.load(std::memory_order_acquire) ||
               (external_ && external_());
      });
    }
    void Cancel() noexcept override {
      cancelled_.store(true, std::memory_order_release);
    }

  private:
    Run run_;
    CancellationCheck external_;
    std::atomic<bool> waited_{false}, cancelled_{false};
  };

  // Uses only `state`, so a deferred request may outlive the backend.
  static Result Chat(const std::shared_ptr<const State>& state,
                     const ChatRequest& request, LoraSnapshot selection,
                     std::size_t max_tokens,
                     const sampling::SamplingConfig& sampling_config,
                     const CancellationCheck& is_cancelled,
                     const TokenCallback& on_token);

  [[nodiscard]] std::shared_ptr<const State> Snapshot() const {
    const std::lock_guard<std::mutex> lock(state_mutex);
    return state;
  }

  static Result GenerateScheduled(
      std::shared_ptr<const State> current,
      std::vector<TextRunnerToken> prompt_tokens,
      Clock::time_point request_start, std::size_t max_tokens,
      const sampling::SamplingConfig& sampling,
      const CancellationCheck& is_cancelled, const TokenCallback& on_token,
      std::string client_id,
      std::shared_ptr<const TextPromptContext> context = {},
      bool cache_prompt = true, std::size_t cache_prefix_tokens = 0,
      const std::vector<std::string>& stop_sequences = {},
      InitialOutputState initial = InitialOutputState::kContent,
      bool cache_persist = true, bool chat_template = false,
      bool cache_capture = true, LoraSnapshot lora = {},
      std::size_t shared_prefix_tokens = 0) {
    Result result;
    result.prompt_tokens = prompt_tokens.size();
    result.client_id = client_id.empty() ? "anonymous" : client_id;
    if (current == nullptr || prompt_tokens.empty()) {
      return result;
    }
    if (is_cancelled && is_cancelled()) {
      result.cancelled = true;
      return result;
    }

    auto request = current->scheduler->Submit(
        std::move(prompt_tokens), max_tokens, sampling, is_cancelled,
        static_cast<bool>(on_token),
        TextRequestMetadata{
            .client_id = std::move(client_id),
            .deadline = std::nullopt,
            .request_start = request_start,
            .prompt_context = std::move(context),
            .lora = std::move(lora),
            .cache_prompt = cache_prompt,
            .cache_persist = cache_persist,
            .cache_capture = cache_capture,
            .cache_prefix_tokens = cache_prefix_tokens,
            .shared_prefix_tokens = shared_prefix_tokens,
            .stop_sequences = stop_sequences,
            .chat_template = chat_template,
            .initial_output_state = {},
        });
    ScheduledGenerationRequest generation(std::move(current),
                                          std::move(request), initial);
    return generation.Wait(on_token, {}, {});
  }

  mutable std::mutex state_mutex;
  std::shared_ptr<const State> state;
};

InferenceBackend::InferenceBackend() : impl_(std::make_unique<Impl>()) {}

InferenceBackend::~InferenceBackend() = default;

bool InferenceBackend::load(std::shared_ptr<ext::TextModelRunner> runner,
                            std::string* error, std::size_t session_count,
                            TextSchedulerPolicy scheduler_policy,
                            const TextDiskCacheConfig& disk_cache_config,
                            TextRunnerRamCacheOptions ram_cache_config,
                            const ext::TextLoraOptions& lora) {
  if (runner == nullptr) {
    if (error && error->empty()) {
      SetError(error, "Runner must not be null");
    }
    return false;
  }
  if (session_count == 0) {
    SetError(error, "HTTP session count must be at least one");
    return false;
  }
  try {
    const auto desc = runner->Descriptor();
    if (desc.sampling_defaults.has_value()) {
      sampling::ValidateTextSamplingDefaults(*desc.sampling_defaults);
    }
    auto new_state = std::make_unique<Impl::State>();
    if (!lora.files.empty()) {
      new_state->registry = std::make_shared<TextLoraRegistry>(*runner, lora);
      runner->TextLora()->FinalizeRegistration(session_count);
    }
    new_state->model_path = desc.model_id;
    new_state->sampling_defaults.max_tokens = 0;
    new_state->sampling_defaults.provider =
        desc.sampling_defaults.has_value()
            ? desc.sampling_defaults
            : sampling::PresetDefaults(desc.sampling_preset);
    new_state->sampling_defaults.sampling = sampling::SamplingConfig{};
    new_state->sampling_defaults.supplied = {};
    new_state->supports_images = desc.capabilities.supports_vision;
    new_state->model_id = desc.model_id;
    new_state->max_context = desc.max_context;
    std::optional<TextRunnerDiskCacheOptions> runner_disk_cache;
    if (DiskCacheEnabled(disk_cache_config)) {
      runner_disk_cache = TextRunnerDiskCacheOptions{
          .directory = disk_cache_config.directory,
          .capacity_bytes = disk_cache_config.capacity_bytes,
          .staging_capacity_bytes = disk_cache_config.staging_capacity_bytes,
      };
    }
    Logger::Info("loader",
                 "event=load_phase phase=sessions " + Logger::MemoryStatus());
    // Functional checks accept drafts in a drafterless mode only from a
    // runner that verifies grammar forced tokens (tests/functional/run.py).
    if (desc.capabilities.constrained_multi_token_decode)
      Logger::Info("loader",
                   "event=runner_capability "
                   "constrained_multi_token_decode=on");
    auto runner_pool = std::make_shared<TextRunnerPool>(
        std::move(runner), session_count, std::move(runner_disk_cache),
        ram_cache_config);
    new_state->scheduler = std::make_shared<TextGenerationScheduler>(
        std::move(runner_pool), scheduler_policy);
    {
      const std::lock_guard<std::mutex> lock(impl_->state_mutex);
      impl_->state = std::move(new_state);
    }
    return true;
  } catch (const std::bad_alloc&) {
    SetError(error, "out of host memory while preparing " +
                        std::to_string(session_count) + " sessions");
    return false;
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return false;
  }
}

#if defined(ENGINE_ENABLE_HIP)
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
  // Stage boundaries, as rough shares of a typical load: the runner loads the
  // weights, then the sessions are prepared and the disk tier is walked.
  const auto report = [&](double progress, std::string_view message) {
    if (on_progress)
      on_progress(progress, message);
  };
  report(0.0, "Opening model");
  std::shared_ptr<const core::GgufReader> reader;
  const ext::TextProvider* provider = nullptr;
  if (std::error_code ec; std::filesystem::is_directory(model_path, ec)) {
    provider = ext::ProbeTextProvider(std::string_view(model_path));
  } else {
    std::string load_error;
    auto reader_owner = core::GgufReader::OpenFile(
        model_path, &load_error, {.allow_unsized_tensors = true});
    if (reader_owner == nullptr) {
      SetError(error, "Failed to open GGUF: " + load_error);
      return false;
    }
    reader = std::move(reader_owner);
    provider = ext::ProbeTextProvider(*reader);
    if (provider == nullptr && reader->FirstUnsizedTensor() != nullptr) {
      // No provider owns this layout: keep the reader's own diagnostic.
      SetError(error, "Failed to open GGUF: " + reader->UnsizedTensorError());
      return false;
    }
  }
  if (provider == nullptr || provider->create == nullptr) {
    SetError(error, "No text provider found for model architecture");
    return false;
  }
  ext::TextRunnerOptions options{
      .model_path = model_path,
      .reader = reader,
      .max_context = max_context,
      .session_count = session_count,
      .speculative = speculative_config,
      .vision_model_path = vision_model_path,
      .disk_cache = disk_cache_config,
      .ram_cache = ram_cache_config,
      .enable_yarn = enable_yarn,
  };
  if (prepare_runner_options &&
      !prepare_runner_options(*provider, reader.get(), &options, error)) {
    return false;
  }
  report(0.05, "Loading weights");
  auto runner = provider->create(options, error);
  if (runner == nullptr) {
    return false;
  }
  report(0.9, "Preparing sessions and cache");
  return load(std::move(runner), error, session_count, scheduler_policy,
              disk_cache_config, ram_cache_config, options.lora);
}

#else
bool InferenceBackend::load(const std::string&, std::string* error,
                            std::uint32_t, std::size_t, TextSchedulerPolicy,
                            const TextSpeculativeConfig&,
                            const TextDiskCacheConfig&, const std::string&,
                            TextRunnerRamCacheOptions, bool,
                            const PrepareRunnerOptions&, const LoadProgress&) {
  SetError(error, "HIP engine is disabled");
  return false;
}
#endif

std::vector<LoraListing> InferenceBackend::lora_adapters() const {
  auto state = impl_->Snapshot();
  return state && state->registry ? state->registry->List()
                                  : std::vector<LoraListing>{};
}
void InferenceBackend::replace_lora(
    std::span<const ext::TextLoraScale> entries) {
  auto state = impl_->Snapshot();
  if (state && state->registry)
    state->registry->Replace(entries);
  else
    TextGenerationBackend::replace_lora(entries);
}
std::string InferenceBackend::model_id() const {
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->model_id : "unknown";
}

std::vector<std::string> InferenceBackend::model_ids() const {
  const auto state = impl_->Snapshot();
  if (state == nullptr)
    return {"unknown"};
  std::vector<std::string> ids{state->model_id};
  ids.insert(ids.end(), state->extra_model_ids.begin(),
             state->extra_model_ids.end());
  return ids;
}

bool InferenceBackend::ready() const {
  return impl_->Snapshot() != nullptr;
}

bool InferenceBackend::device_lost() const {
  const auto state = impl_->Snapshot();
  return state != nullptr && state->scheduler->device_lost();
}

InferenceBackend::RequestCapabilities InferenceBackend::request_capabilities()
    const {
  const auto state = impl_->Snapshot();
  return {state && state->supports_images,
          state && state->registry ? state->registry->size() : 0};
}

std::uint32_t InferenceBackend::max_context() const {
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->max_context : 0;
}

std::vector<InferenceBackend::SessionState> InferenceBackend::session_states()
    const {
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->scheduler->SessionStates()
                          : std::vector<SessionState>{};
}

std::optional<InferenceBackend::SharedState> InferenceBackend::shared_state()
    const {
  const auto state = impl_->Snapshot();
  if (state == nullptr)
    return std::nullopt;
  return state->scheduler->SharedStateSnapshot();
}

std::optional<InferenceBackend::PromptAdmissionBudget>
InferenceBackend::prompt_admission_budget() const {
  const auto state = impl_->Snapshot();
  if (state == nullptr)
    return std::nullopt;
  auto budget = state->scheduler->PromptAdmissionBudgetSnapshot();
  if (!budget.has_value())
    return std::nullopt;
  return PromptAdmissionBudget{
      .budget_bytes = budget->budget_bytes,
      .used_bytes = budget->used_bytes,
      .available_bytes = budget->available_bytes,
  };
}

InferenceBackend::SamplingDefaults InferenceBackend::sampling_defaults() const {
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->sampling_defaults : SamplingDefaults{};
}

ReasoningOptions InferenceBackend::reasoning_defaults() const {
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->reasoning_defaults : ReasoningOptions{};
}

InferenceBackend::InitialOutputState InferenceBackend::initial_output_state(
    const ChatRequest& request) const {
  const auto state = impl_->Snapshot();
  return state != nullptr
             ? state->scheduler->runner().InitialOutputState(request)
             : InitialOutputState::kAuto;
}

std::string InferenceBackend::model_path() const {
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->model_path : std::string{};
}

std::string InferenceBackend::build_info() const {
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->build_info : std::string{};
}

void InferenceBackend::set_served_artifact(const std::string& model_path,
                                           const std::string& build_info) {
  const std::lock_guard<std::mutex> lock(impl_->state_mutex);
  if (impl_->state == nullptr) {
    return;
  }
  auto updated = std::make_shared<Impl::State>(*impl_->state);
  updated->model_path = model_path;
  updated->build_info = build_info;
  impl_->state = std::move(updated);
}

void InferenceBackend::set_model_ids(std::vector<std::string> model_ids) {
  if (model_ids.empty()) {
    return;
  }
  const std::lock_guard<std::mutex> lock(impl_->state_mutex);
  if (impl_->state == nullptr) {
    return;
  }
  auto updated = std::make_shared<Impl::State>(*impl_->state);
  updated->model_id = std::move(model_ids.front());
  updated->extra_model_ids.assign(
      std::make_move_iterator(model_ids.begin() + 1),
      std::make_move_iterator(model_ids.end()));
  impl_->state = std::move(updated);
}

void InferenceBackend::set_sampling_defaults(
    std::size_t max_tokens, const sampling::SamplingConfig& sampling_config,
    sampling::SamplingOverrides supplied) {
  sampling_config.Validate();
  const std::lock_guard<std::mutex> lock(impl_->state_mutex);
  if (impl_->state == nullptr) {
    return;
  }
  auto updated = std::make_shared<Impl::State>(*impl_->state);
  updated->sampling_defaults.max_tokens = max_tokens;
  updated->sampling_defaults.sampling = sampling_config;
  updated->sampling_defaults.supplied = supplied;
  impl_->state = std::move(updated);
}

void InferenceBackend::set_reasoning_defaults(
    const ReasoningOptions& reasoning) {
  const std::lock_guard<std::mutex> lock(impl_->state_mutex);
  if (impl_->state == nullptr) {
    return;
  }
  auto updated = std::make_shared<Impl::State>(*impl_->state);
  updated->reasoning_defaults = reasoning;
  impl_->state = std::move(updated);
}

InferenceBackend::Result InferenceBackend::complete(
    std::string_view prompt, std::size_t max_tokens,
    const sampling::SamplingConfig& sampling_config,
    const CancellationCheck& is_cancelled, const TokenCallback& on_token,
    std::string_view client_id, const std::vector<std::string>& stop_sequences,
    bool cache_prompt, bool cache_persist, bool cache_capture) {
  const auto request_start = Clock::now();
  const auto state = impl_->Snapshot();
  if (state == nullptr) {
    return {};
  }
  auto selection = state->Admit({});
  auto prompt_tokens = state->scheduler->runner().Tokenize(prompt);
  return impl_->GenerateScheduled(
      state, std::move(prompt_tokens), request_start, max_tokens,
      sampling_config, is_cancelled, on_token, std::string(client_id), {},
      cache_prompt, 0, stop_sequences, InitialOutputState::kContent,
      cache_persist, false, cache_capture, std::move(selection));
}

InferenceBackend::Result InferenceBackend::chat(
    const ChatRequest& request, std::size_t max_tokens,
    const sampling::SamplingConfig& sampling_config,
    const CancellationCheck& is_cancelled, const TokenCallback& on_token) {
  const auto state = impl_->Snapshot();
  if (state == nullptr) {
    return {};
  }
  return impl_->Chat(state, request, state->Admit(request.lora), max_tokens,
                     sampling_config, is_cancelled, on_token);
}

InferenceBackend::Result InferenceBackend::Impl::Chat(
    const std::shared_ptr<const State>& state, const ChatRequest& request,
    LoraSnapshot selection, std::size_t max_tokens,
    const sampling::SamplingConfig& sampling_config,
    const CancellationCheck& is_cancelled, const TokenCallback& on_token) {
  const auto request_start = Clock::now();
  auto effective_sampling = sampling_config;
  auto constrained = ConstrainChatRequest(request, state->scheduler->runner(),
                                          &effective_sampling);
  const auto& effective_request = constrained ? *constrained : request;
  auto prompt = state->scheduler->runner().PreparePrompt(effective_request);
  if (!prompt.has_value() || prompt->tokens.empty()) {
    return {};
  }
  const auto initial =
      state->scheduler->runner().InitialOutputState(effective_request);
  if (request.reasoning.budget_tokens &&
      !TextGenerationBackend::IsContent(initial))
    effective_sampling.reasoning_budget =
        state->scheduler->runner().BuildReasoningBudget(
            *request.reasoning.budget_tokens, prompt->tokens, initial);
  return GenerateScheduled(
      state, std::move(prompt->tokens), request_start, max_tokens,
      effective_sampling, is_cancelled, on_token, request.client_id,
      std::move(prompt->context), request.cache_prompt,
      prompt->cache_prefix_tokens, request.stop_sequences, initial,
      request.cache_persist, true, request.cache_capture, std::move(selection),
      prompt->shared_prefix_tokens);
}

std::shared_ptr<InferenceBackend::GenerationRequest>
InferenceBackend::start_complete(
    std::string_view prompt, std::size_t max_tokens,
    const sampling::SamplingConfig& sampling_config,
    const CancellationCheck& is_cancelled, bool stream_output, bool ignore_eos,
    std::string_view client_id, const std::vector<std::string>& stop_sequences,
    bool return_progress, bool cache_prompt, bool cache_persist,
    bool cache_capture, std::span<const ext::TextLoraScale> lora) {
  const auto request_start = Clock::now();
  const auto state = impl_->Snapshot();
  if (state == nullptr) {
    return TextGenerationBackend::start_complete(
        prompt, max_tokens, sampling_config, is_cancelled, stream_output,
        ignore_eos, client_id, stop_sequences, return_progress, cache_prompt,
        cache_persist, cache_capture, lora);
  }
  auto selection = state->Admit(lora);
  auto prompt_tokens = state->scheduler->runner().Tokenize(prompt);
  auto scheduled_request = state->scheduler->Submit(
      std::move(prompt_tokens), max_tokens, sampling_config, is_cancelled,
      stream_output,
      TextRequestMetadata{
          .client_id = client_id.empty() ? "anonymous" : std::string(client_id),
          .deadline = std::nullopt,
          .request_start = request_start,
          .prompt_context = {},
          .lora = std::move(selection),
          .cache_prompt = cache_prompt,
          .cache_persist = cache_persist,
          .cache_capture = cache_capture,
          .cache_prefix_tokens = 0,
          .stop_at_eos = !ignore_eos,
          .stop_sequences = stop_sequences,
          .return_progress = return_progress,
          .initial_output_state = {},
      });
  return std::make_shared<Impl::ScheduledGenerationRequest>(
      state, std::move(scheduled_request));
}

std::shared_ptr<InferenceBackend::GenerationRequest>
InferenceBackend::start_chat(const ChatRequest& request, std::size_t max_tokens,
                             const sampling::SamplingConfig& sampling_config,
                             const CancellationCheck& is_cancelled,
                             bool stream_output) {
  const auto request_start = Clock::now();
  const auto state = impl_->Snapshot();
  if (state == nullptr) {
    return TextGenerationBackend::start_chat(
        request, max_tokens, sampling_config, is_cancelled, stream_output);
  }

  auto selection = state->Admit(request.lora);
  auto effective_sampling = sampling_config;
  std::optional<sampling::JsonConstraint::ToolFormat> tool_format;
  std::string tool_dialect;
  auto constrained =
      ConstrainChatRequest(request, state->scheduler->runner(),
                           &effective_sampling, &tool_format, &tool_dialect);
  const auto& effective_request = constrained ? *constrained : request;
  auto prompt = state->scheduler->runner().PreparePrompt(effective_request);
  if (!prompt.has_value() || prompt->tokens.empty()) {
    // As the generic fallback, prepare again when waited, keeping the
    // selection admitted now.
    return std::make_shared<Impl::DeferredChat>(
        [state, request, max_tokens, sampling_config,
         selection = std::move(selection)](const TokenCallback& on_token,
                                           const CancellationCheck& cancelled) {
          return Impl::Chat(state, request, selection, max_tokens,
                            sampling_config, cancelled, on_token);
        },
        is_cancelled);
  }

  const auto initial =
      state->scheduler->runner().InitialOutputState(effective_request);
  if (request.reasoning.budget_tokens &&
      !TextGenerationBackend::IsContent(initial))
    effective_sampling.reasoning_budget =
        state->scheduler->runner().BuildReasoningBudget(
            *request.reasoning.budget_tokens, prompt->tokens, initial);
  const std::string client_id =
      request.client_id.empty() ? "anonymous" : request.client_id;
  auto scheduled_request = state->scheduler->Submit(
      std::move(prompt->tokens), max_tokens, effective_sampling, is_cancelled,
      stream_output,
      TextRequestMetadata{
          .client_id = client_id,
          .deadline = std::nullopt,
          .request_start = request_start,
          .prompt_context = std::move(prompt->context),
          .lora = std::move(selection),
          .cache_prompt = request.cache_prompt,
          .cache_persist = request.cache_persist,
          .cache_capture = request.cache_capture,
          .cache_prefix_tokens = prompt->cache_prefix_tokens,
          .shared_prefix_tokens = prompt->shared_prefix_tokens,
          .stop_sequences = request.stop_sequences,
          .return_progress = request.return_progress,
          .chat_template = true,
          .initial_output_state = initial,
      });
  return std::make_shared<Impl::ScheduledGenerationRequest>(
      state, std::move(scheduled_request), initial, tool_format,
      std::move(tool_dialect),
      QwenVerbatimValues(state->scheduler->runner(), effective_request));
}

InferenceBackend::Result InferenceBackend::chat(
    const std::vector<tokenization::ChatMessage>& messages,
    std::size_t max_tokens, const sampling::SamplingConfig& sampling_config,
    const CancellationCheck& is_cancelled) {
  return chat(ChatRequest{messages}, max_tokens, sampling_config, is_cancelled);
}

std::size_t InferenceBackend::count_tokens(std::string_view text) const {
  const auto state = impl_->Snapshot();
  if (state == nullptr) {
    return 0;
  }
  return state->scheduler->runner().Tokenize(text).size();
}

std::optional<std::size_t> InferenceBackend::count_chat_tokens(
    const ChatRequest& request) const {
  const auto state = impl_->Snapshot();
  if (state == nullptr) {
    return std::nullopt;
  }
  // The same validation and preparation as chat(): an adapter selection
  // chat() would refuse is refused here, and constrained tool or format
  // requests add prompt text before the template is rendered.
  (void)state->Admit(request.lora);
  auto sampling = sampling::SamplingConfig{};
  auto constrained =
      ConstrainChatRequest(request, state->scheduler->runner(), &sampling);
  const auto& effective_request = constrained ? *constrained : request;
  return state->scheduler->runner().CountPromptTokens(effective_request);
}

std::optional<std::string> InferenceBackend::render_chat_prompt(
    const ChatRequest& request) const {
  const auto state = impl_->Snapshot();
  if (state == nullptr) {
    return std::nullopt;
  }
  // The same validation and preparation as count_chat_tokens(), so the text
  // is what chat() would tokenize.
  (void)state->Admit(request.lora);
  auto sampling = sampling::SamplingConfig{};
  auto constrained =
      ConstrainChatRequest(request, state->scheduler->runner(), &sampling);
  const auto& effective_request = constrained ? *constrained : request;
  return state->scheduler->runner().RenderPrompt(effective_request);
}

std::optional<std::vector<std::uint32_t>> InferenceBackend::tokenize(
    std::string_view text) const {
  const auto state = impl_->Snapshot();
  if (state == nullptr) {
    return std::nullopt;
  }
  return state->scheduler->runner().Tokenize(text);
}

}  // namespace gufo::server
