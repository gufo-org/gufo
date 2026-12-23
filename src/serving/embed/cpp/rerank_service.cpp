#include "src/serving/embed/cpp/rerank_service.hpp"

#include <mutex>
#include <utility>

#include "gufo/ext/registry.hpp"
#include "src/serving/launch/serve_host/cpp/serve_bytes.hpp"

namespace gufo::server {
namespace {

constexpr const char* kInvalidModel =
    "rerank service requires a valid model directory";

/// Serializes an injected runner, which has no device turns of its own.
class InjectedRerankRunner : public ext::RerankRunner {
public:
  explicit InjectedRerankRunner(RerankServiceOptions::Runner runner)
      : runner_(std::move(runner)) {}

  RerankStatus Rerank(const RerankInput& query,
                      std::span<const RerankInput> documents,
                      const std::function<bool()>& is_cancelled,
                      RerankScores* scores, std::string* error,
                      const RerankRequestOptions& request) override {
    const std::lock_guard lock(mutex_);
    return runner_(query, documents, request, is_cancelled, scores, error);
  }

private:
  RerankServiceOptions::Runner runner_;
  std::mutex mutex_;
};

GufoEmbedOutcome OutcomeOf(RerankStatus status) {
  switch (status) {
    case RerankStatus::kOk:
      return GUFO_EMBED_OK;
    case RerankStatus::kCancelled:
      return GUFO_EMBED_CANCELLED;
    case RerankStatus::kInputTooLong:
    case RerankStatus::kInvalidInput:
    case RerankStatus::kUnsupportedInput:
      return GUFO_EMBED_INVALID;
    case RerankStatus::kFailed:
      return GUFO_EMBED_FAILED;
    case RerankStatus::kDeviceLost:
      return GUFO_EMBED_DEVICE_LOST;
  }
  return GUFO_EMBED_FAILED;
}

class RerankCall : public EmbedCall {
public:
  RerankCall(ext::RerankRunner* runner, const RerankInput& query,
             std::span<const RerankInput> documents,
             const RerankRequestOptions& request,
             const std::function<bool()>& is_cancelled, RerankScores* scores,
             std::string* error)
      : EmbedCall(is_cancelled, error),
        runner_(runner),
        query_(query),
        documents_(documents),
        request_(request),
        scores_(scores) {}

  void Run(GufoEmbedReport* report) override {
    status = runner_->Rerank(query_, documents_, is_cancelled, scores_, error,
                             request_);
    vector_ = {scores_->scores.data(), scores_->scores.size()};
    *report = {.outcome = OutcomeOf(status),
               .device_lost = runner_->device_lost(),
               .queue_ms = -1.0,
               .token_counts = scores_->token_counts.data(),
               .token_count_count = scores_->token_counts.size(),
               .vectors = &vector_,
               .vector_count = 1};
  }

  RerankStatus status{RerankStatus::kFailed};

private:
  ext::RerankRunner* runner_;
  const RerankInput& query_;
  std::span<const RerankInput> documents_;
  const RerankRequestOptions& request_;
  RerankScores* scores_;
  GufoEmbedFloats vector_{};
};

/// Opens the runner into `runner` and starts the service around it.
EmbedServiceHandle Start(const RerankServiceOptions& options,
                         std::unique_ptr<ext::RerankRunner>* runner) {
  std::string error;
  *runner = OpenRerankRunner(options, &error);
  const auto names = ServedNameBytes(options.model_id, options.model_aliases);
  const std::string runner_name = *runner ? (*runner)->ModelId() : "";
  const std::string model = ServePathBytes(options.model_root);
  const GufoEmbedServiceOptions service{
      .capability = GUFO_EMBED_RERANK,
      .names = names.data(),
      .name_count = names.size(),
      .runner_name = ServeBytes(runner_name),
      .model = ServeBytes(model),
      .prompts = nullptr,
      .prompt_count = 0,
      .default_prompt_name = {},
      .error = ServeBytes(error),
  };
  return EmbedServiceHandle(gufo_embed_service_new(&service));
}

}  // namespace

std::unique_ptr<ext::RerankRunner> OpenRerankRunner(
    RerankServiceOptions options, std::string* error) {
  const std::string root = options.model_root.string();
  const ext::RerankProvider* provider =
      options.model_root.empty() ? nullptr : ext::ProbeRerankProvider(root);
  if (options.runner) {
    // An injected runner needs no checkpoint, so the model is not validated
    // unless the caller asks for it.
    if (options.validate_model && !options.model_root.empty() &&
        (!provider || !provider->probe || !provider->probe(root))) {
      *error = kInvalidModel;
      return nullptr;
    }
    return std::make_unique<InjectedRerankRunner>(std::move(options.runner));
  }
  if (!provider || !provider->create_with_options) {
    *error = "rerank provider not available for model: " + root;
    return nullptr;
  }
  if (options.validate_model && provider->probe && !provider->probe(root)) {
    *error = kInvalidModel;
    return nullptr;
  }
  std::string reason;
  if (provider->resolve && !provider->resolve(root, &reason)) {
    *error = "rerank model artifacts are incomplete: " + reason;
    return nullptr;
  }
  reason.clear();
  auto runner = provider->create_with_options(
      {.model_root = root,
       .provider_options = std::move(options.provider_options)},
      &reason);
  if (!runner)
    *error = "rerank model failed to load: " + reason;
  return runner;
}

RerankService::RerankService(RerankServiceOptions options)
    : service_(Start(options, &runner_)),
      injected_(options.runner != nullptr) {}

RerankService::RerankService(EmbedServiceHandle service,
                             std::unique_ptr<ext::RerankRunner> runner)
    : runner_(std::move(runner)), service_(std::move(service)) {}

RerankService::~RerankService() = default;

bool RerankService::ready() const noexcept {
  return service_.ready();
}

bool RerankService::device_lost() const noexcept {
  return service_.device_lost();
}

std::string RerankService::initialization_error() const {
  return service_.Text(GUFO_EMBED_TEXT_ERROR);
}

std::string RerankService::model_id() const {
  return service_.Text(GUFO_EMBED_TEXT_MODEL_ID);
}

bool RerankService::serves_model(std::string_view name) const {
  return service_.Serves(name);
}

std::vector<std::string> RerankService::model_aliases() const {
  return service_.Aliases();
}

std::string_view RerankService::backend_name() const {
  return injected_ ? "custom" : "extension";
}

std::string RerankService::RenderMetrics() const {
  return service_.Text(GUFO_EMBED_TEXT_METRICS);
}

RerankStatus RerankService::Rerank(const RerankInput& query,
                                   std::span<const RerankInput> documents,
                                   const std::function<bool()>& is_cancelled,
                                   RerankScores* scores, std::string* error,
                                   const RerankRequestOptions& request) {
  *scores = {};
  GufoEmbedRequest counts{};
  counts.inputs = documents.size();
  RerankCall call(runner_.get(), query, documents, request, is_cancelled,
                  scores, error);
  switch (service_.Run(counts, call)) {
    case GUFO_EMBED_OK:
      return RerankStatus::kOk;
    case GUFO_EMBED_CANCELLED:
      return RerankStatus::kCancelled;
    case GUFO_EMBED_INVALID:
      return call.status;
    case GUFO_EMBED_DEVICE_LOST:
      return RerankStatus::kDeviceLost;
    case GUFO_EMBED_FAILED:
    case GUFO_EMBED_RAISED:
    case GUFO_EMBED_INTERNAL:
      break;
  }
  return RerankStatus::kFailed;
}

}  // namespace gufo::server
