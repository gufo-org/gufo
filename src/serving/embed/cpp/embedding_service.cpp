#include "src/serving/embed/cpp/embedding_service.hpp"

#include <mutex>
#include <utility>

#include "gufo/ext/registry.hpp"
#include "src/serving/launch/serve_host/cpp/serve_bytes.hpp"

namespace gufo::server {
namespace {

static_assert(GUFO_EMBED_MAX_INPUT_TOKENS == ext::kMaxInputTokens);

constexpr const char* kDefaultModelId = "embeddinggemma-2";
constexpr const char* kInvalidModel =
    "embedding service requires a valid model directory";

/// Serializes an injected runner, which has no device turns of its own.
class InjectedEmbeddingRunner : public ext::EmbeddingRunner {
public:
  explicit InjectedEmbeddingRunner(EmbeddingServiceOptions::Runner runner)
      : runner_(std::move(runner)) {}

  EmbeddingStatus EmbedInputs(const std::vector<EmbeddingInput>& inputs,
                              const std::function<bool()>& /*is_cancelled*/,
                              EmbeddingBatch* batch, std::string* error,
                              const EmbeddingRequestOptions& request) override {
    const std::lock_guard lock(mutex_);
    return runner_(inputs, request, batch, error);
  }

private:
  EmbeddingServiceOptions::Runner runner_;
  std::mutex mutex_;
};

GufoEmbedOutcome OutcomeOf(EmbeddingStatus status) {
  switch (status) {
    case EmbeddingStatus::kOk:
      return GUFO_EMBED_OK;
    case EmbeddingStatus::kCancelled:
      return GUFO_EMBED_CANCELLED;
    case EmbeddingStatus::kInputTooLong:
    case EmbeddingStatus::kInvalidInput:
    case EmbeddingStatus::kInvalidAudioInput:
    case EmbeddingStatus::kInvalidVideoInput:
      return GUFO_EMBED_INVALID;
    case EmbeddingStatus::kFailed:
      return GUFO_EMBED_FAILED;
    case EmbeddingStatus::kDeviceLost:
      return GUFO_EMBED_DEVICE_LOST;
  }
  return GUFO_EMBED_FAILED;
}

class EmbeddingCall : public EmbedCall {
public:
  EmbeddingCall(ext::EmbeddingRunner* runner,
                const std::vector<EmbeddingInput>& inputs,
                const EmbeddingRequestOptions& request,
                const std::function<bool()>& is_cancelled,
                EmbeddingBatch* batch, std::string* error)
      : EmbedCall(is_cancelled, error),
        runner_(runner),
        inputs_(inputs),
        request_(request),
        batch_(batch) {}

  void Run(GufoEmbedReport* report) override {
    status =
        runner_->EmbedInputs(inputs_, is_cancelled, batch_, error, request_);
    vectors_.reserve(batch_->embeddings.size());
    for (const auto& values : batch_->embeddings)
      vectors_.push_back({values.data(), values.size()});
    *report = {.outcome = OutcomeOf(status),
               .device_lost = runner_->device_lost(),
               .queue_ms = batch_->queue_ms,
               .token_counts = batch_->token_counts.data(),
               .token_count_count = batch_->token_counts.size(),
               .vectors = vectors_.data(),
               .vector_count = vectors_.size()};
  }

  EmbeddingStatus status{EmbeddingStatus::kFailed};

private:
  ext::EmbeddingRunner* runner_;
  const std::vector<EmbeddingInput>& inputs_;
  const EmbeddingRequestOptions& request_;
  EmbeddingBatch* batch_;
  std::vector<GufoEmbedFloats> vectors_;
};

/// Opens the runner into `runner` and starts the service around it.
EmbedServiceHandle Start(const EmbeddingServiceOptions& options,
                         std::unique_ptr<ext::EmbeddingRunner>* runner) {
  std::string error;
  *runner = OpenEmbeddingRunner(options, &error);
  const auto names = ServedNameBytes(options.model_id, options.model_aliases);
  std::vector<GufoEmbedPrompt> prompts;
  for (const auto& [name, prefix] : options.prompts)
    prompts.push_back({ServeBytes(name), ServeBytes(prefix)});
  const GufoEmbedServiceOptions service{
      .capability = GUFO_EMBED_EMBEDDING,
      .names = names.data(),
      .name_count = names.size(),
      .runner_name = {},
      .model = {},
      .prompts = prompts.data(),
      .prompt_count = prompts.size(),
      .default_prompt_name = ServeBytes(options.default_prompt_name),
      .error = ServeBytes(error),
  };
  return EmbedServiceHandle(gufo_embed_service_new(&service));
}

}  // namespace

std::unique_ptr<ext::EmbeddingRunner> OpenEmbeddingRunner(
    EmbeddingServiceOptions options, std::string* error) {
  const std::string root = options.model_root.string();
  const ext::EmbeddingProvider* provider = nullptr;
  const auto find_provider = [&] {
    if (!options.model_root.empty())
      provider = ext::ProbeEmbeddingProvider(root);
    if (!provider)
      provider = ext::FindEmbeddingProvider(
          options.model_id.empty() ? kDefaultModelId : options.model_id);
  };
  if (options.runner) {
    // An injected runner needs no checkpoint, so the model is not validated
    // unless the caller asks for it.
    if (options.validate_model && !options.model_root.empty()) {
      find_provider();
      if (!provider || !provider->probe || !provider->probe(root)) {
        *error = kInvalidModel;
        return nullptr;
      }
    }
    return std::make_unique<InjectedEmbeddingRunner>(std::move(options.runner));
  }
#if defined(ENGINE_ENABLE_HIP)
  find_provider();
  if (!provider || (!provider->create && !provider->create_with_options)) {
    *error = "embedding provider not available for model: " + root;
    return nullptr;
  }
  if (options.validate_model && provider->probe && !provider->probe(root)) {
    *error = kInvalidModel;
    return nullptr;
  }
  std::string reason;
  auto runner =
      provider->create_with_options
          ? provider->create_with_options(
                {.model_root = root,
                 .provider_options = std::move(options.provider_options)},
                &reason)
          : provider->create(root, &reason);
  if (!runner)
    *error = "embedding encoder failed to load: " + reason;
  return runner;
#else
  *error = "embedding service requires the HIP backend";
  return nullptr;
#endif
}

EmbeddingService::EmbeddingService(EmbeddingServiceOptions options)
    : service_(Start(options, &runner_)),
      injected_(options.runner != nullptr) {}

EmbeddingService::EmbeddingService(EmbedServiceHandle service,
                                   std::unique_ptr<ext::EmbeddingRunner> runner)
    : runner_(std::move(runner)), service_(std::move(service)) {}

EmbeddingService::~EmbeddingService() = default;

bool EmbeddingService::ready() const noexcept {
  return service_.ready();
}

bool EmbeddingService::device_lost() const noexcept {
  return service_.device_lost();
}

std::string EmbeddingService::initialization_error() const {
  return service_.Text(GUFO_EMBED_TEXT_ERROR);
}

std::string EmbeddingService::model_id() const {
  return service_.Text(GUFO_EMBED_TEXT_MODEL_ID);
}

bool EmbeddingService::serves_model(std::string_view name) const {
  return service_.Serves(name);
}

std::vector<std::string> EmbeddingService::model_aliases() const {
  return service_.Aliases();
}

std::string_view EmbeddingService::backend_name() const {
#if defined(ENGINE_ENABLE_HIP)
  return injected_ ? "custom" : "hip";
#else
  return "custom";
#endif
}

std::optional<std::string> EmbeddingService::prompt(
    std::string_view name) const {
  return service_.Prompt(name);
}

std::string EmbeddingService::default_prompt_name() const {
  return service_.Text(GUFO_EMBED_TEXT_DEFAULT_PROMPT_NAME);
}

std::string EmbeddingService::RenderMetrics() const {
  return service_.Text(GUFO_EMBED_TEXT_METRICS);
}

EmbeddingStatus EmbeddingService::Embed(
    const std::vector<std::string>& texts,
    const std::function<bool()>& is_cancelled, EmbeddingBatch* batch,
    std::string* error) {
  std::vector<EmbeddingInput> inputs;
  inputs.reserve(texts.size());
  for (const auto& text : texts) {
    inputs.push_back({{{EmbeddingPart::Type::kText, text}}});
  }
  return EmbedInputs(inputs, is_cancelled, batch, error);
}

EmbeddingStatus EmbeddingService::EmbedInputs(
    const std::vector<EmbeddingInput>& inputs,
    const std::function<bool()>& is_cancelled, EmbeddingBatch* batch,
    std::string* error, const EmbeddingRequestOptions& request,
    std::size_t truncate_to) {
  *batch = {};
  GufoEmbedRequest counts{};
  counts.inputs = inputs.size();
  counts.truncate_to = truncate_to;
  for (const auto& input : inputs) {
    for (const auto& part : input.content) {
      switch (part.type) {
        case EmbeddingPart::Type::kText:
          ++counts.text_parts;
          break;
        case EmbeddingPart::Type::kImage:
          ++counts.image_parts;
          break;
        case EmbeddingPart::Type::kAudio:
          ++counts.audio_parts;
          break;
        case EmbeddingPart::Type::kVideo:
          ++counts.video_parts;
          break;
      }
    }
  }
  EmbeddingCall call(runner_.get(), inputs, request, is_cancelled, batch,
                     error);
  switch (service_.Run(counts, call)) {
    case GUFO_EMBED_OK:
      return EmbeddingStatus::kOk;
    case GUFO_EMBED_CANCELLED:
      return EmbeddingStatus::kCancelled;
    case GUFO_EMBED_INVALID:
      return call.status;
    case GUFO_EMBED_DEVICE_LOST:
      return EmbeddingStatus::kDeviceLost;
    case GUFO_EMBED_FAILED:
    case GUFO_EMBED_RAISED:
    case GUFO_EMBED_INTERNAL:
      break;
  }
  return EmbeddingStatus::kFailed;
}

}  // namespace gufo::server
