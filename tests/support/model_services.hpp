#ifndef GUFO_TESTS_SUPPORT_MODEL_SERVICES_HPP_
#define GUFO_TESTS_SUPPORT_MODEL_SERVICES_HPP_

// The embedding, rerank and decision services with a runner made up by a
// test: what the serve command and its C++ side own together in a server.
#include <gufo/api.h>
#include <gufo/decision.h>
#include <gufo/embed.h>

#include <cstddef>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gufo/ext/registry.hpp"
#include "src/serving/api/model_service_host.hpp"
#include "src/serving/decision/cpp/decision_runner.hpp"
#include "src/serving/embed/cpp/embed_runner.hpp"
#include "src/serving/launch/serve_host/cpp/serve_bytes.hpp"

namespace gufo::server {

using ext::EmbeddingVideoOptions;
using VideoOptions = ext::EmbeddingVideoOptions;
using ext::kDefaultImageSoftTokens;
using ext::kMaxImageSoftTokens;
using ext::kMaxVideoSoftTokens;

struct EmbeddingServiceOptions {
  using Runner =
      std::function<EmbeddingStatus(const std::vector<EmbeddingInput>& inputs,
                                    const EmbeddingRequestOptions& request,
                                    EmbeddingBatch* batch, std::string* error)>;

  std::filesystem::path model_root;
  /// Values of the provider's declared `serve embedding` options.
  ext::ParsedOptions provider_options;
  bool validate_model{true};
  std::string model_id;
  /// Additional IDs accepted from requests; `model_id` stays primary in
  /// listings and responses (#957).
  std::vector<std::string> model_aliases;
  /// Named input prefixes, as in a checkpoint's
  /// config_sentence_transformers.json `prompts`.
  std::map<std::string, std::string> prompts;
  /// Prompt applied when a request names none; empty applies none. Must name
  /// an entry of `prompts`.
  std::string default_prompt_name;
  /// Replaces the HIP encoder. The service serializes calls to it.
  Runner runner;
};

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

struct RerankServiceOptions {
  using Runner = std::function<RerankStatus(
      const RerankInput& query, std::span<const RerankInput> documents,
      const RerankRequestOptions& request,
      const std::function<bool()>& is_cancelled, RerankScores* scores,
      std::string* error)>;

  std::filesystem::path model_root;
  /// Values of the provider's declared `serve rerank` options.
  ext::ParsedOptions provider_options;
  bool validate_model{true};
  /// The name clients see. Empty takes the runner's `ModelId()`, then the
  /// model directory's name.
  std::string model_id;
  /// Additional IDs accepted from requests; `model_id` stays primary in
  /// listings and responses.
  std::vector<std::string> model_aliases;
  /// Replaces the provider's runner. The service serializes calls to it.
  Runner runner;
};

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

/// The Rust service around an embedding or rerank runner.
class EmbedService {
public:
  EmbedService(const EmbedService&) = delete;
  EmbedService& operator=(const EmbedService&) = delete;
  EmbedService(EmbedService&&) = delete;
  EmbedService& operator=(EmbedService&&) = delete;

  [[nodiscard]] bool ready() const { return initialization_error().empty(); }
  /// True once any request reported its device lost.
  [[nodiscard]] bool device_lost() const {
    return gufo_embed_service_device_lost(service_.get());
  }
  [[nodiscard]] std::string initialization_error() const {
    return Texts(GUFO_EMBED_TEXT_ERROR).at(0);
  }
  [[nodiscard]] std::string model_id() const {
    return Texts(GUFO_EMBED_TEXT_MODEL_ID).at(0);
  }
  [[nodiscard]] std::vector<std::string> model_aliases() const {
    return Texts(GUFO_EMBED_TEXT_ALIASES);
  }
  [[nodiscard]] std::string RenderMetrics() const {
    return Texts(GUFO_EMBED_TEXT_METRICS).at(0);
  }
  [[nodiscard]] std::string_view backend_name() const { return backend_; }

  /// What the routes use; valid while this object lives.
  [[nodiscard]] const GufoApiModelRunner& host() const { return host_; }

protected:
  explicit EmbedService(std::string_view backend) : backend_(backend) {}
  ~EmbedService() = default;

  void Start(const GufoEmbedServiceOptions& options, GufoApiModelRunner host) {
    service_.reset(gufo_embed_service_new(&options));
    if (!service_)
      throw std::logic_error("Rust embed service failed to start");
    host_ = host;
    host_.service = service_.get();
  }

private:
  struct Free {
    void operator()(GufoEmbedService* service) const noexcept {
      gufo_embed_service_free(service);
    }
  };

  [[nodiscard]] std::vector<std::string> Texts(GufoEmbedText text) const {
    ServeSink sink;
    sink.Check(
        gufo_embed_service_text(service_.get(), text, ServeSink::Write, &sink));
    return std::move(sink.items);
  }

  std::string_view backend_;
  std::unique_ptr<GufoEmbedService, Free> service_;
  GufoApiModelRunner host_{};
};

class EmbeddingService : public EmbedService {
public:
  static constexpr std::size_t kMaxInputTokens = ext::kMaxInputTokens;

  explicit EmbeddingService(EmbeddingServiceOptions options)
      : EmbedService(options.runner || !kHip ? "custom" : "hip") {
    std::string error;
    runner_ = Open(options, &error);
    const auto names = ServedNameBytes(options.model_id, options.model_aliases);
    std::vector<GufoEmbedPrompt> prompts;
    for (const auto& [name, prefix] : options.prompts)
      prompts.push_back({ServeBytes(name), ServeBytes(prefix)});
    Start({.capability = GUFO_EMBED_EMBEDDING,
           .names = names.data(),
           .name_count = names.size(),
           .runner_name = {},
           .model = {},
           .prompts = prompts.data(),
           .prompt_count = prompts.size(),
           .default_prompt_name = ServeBytes(options.default_prompt_name),
           .error = ServeBytes(error)},
          EmbeddingHost(runner_.get(), backend_name()));
  }
  /// An unnamed service around `runner`.
  explicit EmbeddingService(std::unique_ptr<ext::EmbeddingRunner> runner)
      : EmbedService("custom"), runner_(std::move(runner)) {
    Start({}, EmbeddingHost(runner_.get(), backend_name()));
  }

private:
#if defined(ENGINE_ENABLE_HIP)
  static constexpr bool kHip = true;
#else
  static constexpr bool kHip = false;
#endif

  static std::unique_ptr<ext::EmbeddingRunner> Open(
      EmbeddingServiceOptions& options, std::string* error) {
    const std::string root = options.model_root.string();
    if (!options.runner)
      return OpenEmbeddingRunner(
          {.model_root = root,
           .provider_options = std::move(options.provider_options)},
          options.model_id, error);
    if (options.validate_model && !root.empty() &&
        ext::ProbeEmbeddingProvider(root) == nullptr) {
      *error = "embedding service requires a valid model directory";
      return nullptr;
    }
    return std::make_unique<InjectedEmbeddingRunner>(options.runner);
  }

  std::unique_ptr<ext::EmbeddingRunner> runner_;
};

class RerankService : public EmbedService {
public:
  /// Most documents one request may carry.
  static constexpr std::size_t kMaxDocuments = GUFO_API_MAX_DOCUMENTS;

  explicit RerankService(RerankServiceOptions options)
      : EmbedService(options.runner ? "custom" : "extension") {
    std::string error;
    runner_ = Open(options, &error);
    const auto names = ServedNameBytes(options.model_id, options.model_aliases);
    const std::string runner_name = runner_ ? runner_->ModelId() : "";
    const std::string model = ServePathBytes(options.model_root);
    Start({.capability = GUFO_EMBED_RERANK,
           .names = names.data(),
           .name_count = names.size(),
           .runner_name = ServeBytes(runner_name),
           .model = ServeBytes(model),
           .prompts = nullptr,
           .prompt_count = 0,
           .default_prompt_name = {},
           .error = ServeBytes(error)},
          RerankHost(runner_.get(), backend_name()));
  }
  /// An unnamed service around `runner`.
  explicit RerankService(std::unique_ptr<ext::RerankRunner> runner)
      : EmbedService("custom"), runner_(std::move(runner)) {
    GufoEmbedServiceOptions options{};
    options.capability = GUFO_EMBED_RERANK;
    Start(options, RerankHost(runner_.get(), backend_name()));
  }

private:
  static std::unique_ptr<ext::RerankRunner> Open(RerankServiceOptions& options,
                                                 std::string* error) {
    const std::string root = options.model_root.string();
    if (!options.runner)
      return OpenRerankRunner(
          {.model_root = root,
           .provider_options = std::move(options.provider_options)},
          error);
    if (options.validate_model && !root.empty() &&
        ext::ProbeRerankProvider(root) == nullptr) {
      *error = "rerank service requires a valid model directory";
      return nullptr;
    }
    return std::make_unique<InjectedRerankRunner>(options.runner);
  }

  std::unique_ptr<ext::RerankRunner> runner_;
};

class DecisionService {
public:
  /// `runner_name` is the primary name when `model_id` is empty.
  DecisionService(std::unique_ptr<ext::DecisionRunner> runner,
                  const std::string& runner_name,
                  const std::string& model_id = {},
                  const std::vector<std::string>& model_aliases = {})
      : runner_(std::move(runner)), host_(DecisionHost(runner_.get())) {
    const auto names = ServedNameBytes(model_id, model_aliases);
    service_.reset(gufo_decision_service_new(names.data(), names.size(),
                                             ServeBytes(runner_name)));
    if (!service_)
      throw std::logic_error("Rust decision service failed to start");
    host_.service = service_.get();
  }

  /// What the routes use; valid while this object lives.
  [[nodiscard]] const GufoApiDecisionRunner& host() const { return host_; }

private:
  struct Free {
    void operator()(GufoDecisionService* service) const noexcept {
      gufo_decision_service_free(service);
    }
  };
  std::unique_ptr<ext::DecisionRunner> runner_;
  std::unique_ptr<GufoDecisionService, Free> service_;
  GufoApiDecisionRunner host_;
};

}  // namespace gufo::server

#endif  // GUFO_TESTS_SUPPORT_MODEL_SERVICES_HPP_
