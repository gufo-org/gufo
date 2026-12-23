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

std::string EmbeddingService::RenderMetrics() const {
  return service_.Text(GUFO_EMBED_TEXT_METRICS);
}

}  // namespace gufo::server
