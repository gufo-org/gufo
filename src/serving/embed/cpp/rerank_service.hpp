#ifndef GUFO_SERVER_RERANK_SERVICE_HPP_
#define GUFO_SERVER_RERANK_SERVICE_HPP_

#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "gufo/ext/rerank.hpp"
#include "src/serving/embed/cpp/embed_service.hpp"

namespace gufo::server {

using ext::RerankInput;
using ext::RerankRequestOptions;
using ext::RerankScores;
using ext::RerankStatus;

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

/// Loads the runner of a service: the injected one, or the one of the
/// provider that knows `model_root`. Null with `error` when there is none.
[[nodiscard]] std::unique_ptr<ext::RerankRunner> OpenRerankRunner(
    RerankServiceOptions options, std::string* error);

/// Serves one reranking model through a registered `RerankProvider`: the
/// model's runner, and the Rust service (gufo-embed) that admits, checks and
/// counts its requests.
class RerankService {
public:
  /// Most documents one request may carry.
  static constexpr std::size_t kMaxDocuments = 2048;

  explicit RerankService(RerankServiceOptions options);
  /// A launched service and the runner its launch opened.
  RerankService(EmbedServiceHandle service,
                std::unique_ptr<ext::RerankRunner> runner);
  ~RerankService();

  RerankService(const RerankService&) = delete;
  RerankService& operator=(const RerankService&) = delete;
  RerankService(RerankService&&) = delete;
  RerankService& operator=(RerankService&&) = delete;

  [[nodiscard]] bool ready() const noexcept;
  /// True once any request reported `RerankStatus::kDeviceLost`.
  [[nodiscard]] bool device_lost() const noexcept;
  [[nodiscard]] std::string initialization_error() const;
  [[nodiscard]] std::string model_id() const;
  /// True for the primary ID or a configured alias.
  [[nodiscard]] bool serves_model(std::string_view name) const;
  [[nodiscard]] std::vector<std::string> model_aliases() const;
  [[nodiscard]] std::string_view backend_name() const;

  /// The Rust service, and the model it admits requests to; the HTTP routes
  /// use both. The runner is null when `ready` is false.
  [[nodiscard]] const GufoEmbedService* service() const noexcept {
    return service_.get();
  }
  [[nodiscard]] ext::RerankRunner* runner() const noexcept {
    return runner_.get();
  }
  [[nodiscard]] std::string RenderMetrics() const;

  /// Scores `documents` against `query` as one request. The runner receives
  /// the whole request. On success `scores` holds one score and one token
  /// count per document, all finite.
  [[nodiscard]] RerankStatus Rerank(const RerankInput& query,
                                    std::span<const RerankInput> documents,
                                    const std::function<bool()>& is_cancelled,
                                    RerankScores* scores,
                                    std::string* error = nullptr,
                                    const RerankRequestOptions& request = {});

private:
  // Null when the service is not ready.
  std::unique_ptr<ext::RerankRunner> runner_;
  EmbedServiceHandle service_;
  bool injected_{false};
};

}  // namespace gufo::server

#endif  // GUFO_SERVER_RERANK_SERVICE_HPP_
