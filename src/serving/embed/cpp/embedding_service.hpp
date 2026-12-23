#ifndef GUFO_SERVER_EMBEDDING_SERVICE_HPP_
#define GUFO_SERVER_EMBEDDING_SERVICE_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "gufo/ext/embeddings.hpp"
#include "src/serving/embed/cpp/embed_service.hpp"

namespace gufo::server {

using ext::EmbeddingBatch;
using ext::EmbeddingInput;
using ext::EmbeddingPart;
using ext::EmbeddingRequestOptions;
using ext::EmbeddingStatus;
using ext::EmbeddingVideoOptions;
using VideoOptions = ext::EmbeddingVideoOptions;
using ext::kDefaultImageSoftTokens;
using ext::kMaxAudio;
using ext::kMaxImages;
using ext::kMaxImageSoftTokens;
using ext::kMaxInputTokens;
using ext::kMaxVideoFrames;
using ext::kMaxVideos;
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

/// Loads the runner of a service: the injected one, or the one of the
/// provider that knows `model_root`. Null with `error` when there is none.
[[nodiscard]] std::unique_ptr<ext::EmbeddingRunner> OpenEmbeddingRunner(
    EmbeddingServiceOptions options, std::string* error);

/// Native HIP text, image and audio embedding service: the model's runner,
/// and the Rust service (gufo-embed) that admits, checks and counts its
/// requests.
class EmbeddingService {
public:
  /// Longest accepted input in tokens, including the surrounding markers.
  static constexpr std::size_t kMaxInputTokens = ext::kMaxInputTokens;

  static constexpr std::size_t kMaxImages = ext::kMaxImages;
  static constexpr std::size_t kMaxAudio = ext::kMaxAudio;
  static constexpr std::size_t kMaxVideos = ext::kMaxVideos;
  static constexpr std::size_t kMaxVideoFrames = ext::kMaxVideoFrames;
  static constexpr std::size_t kMaxVideoSoftTokens = ext::kMaxVideoSoftTokens;

  explicit EmbeddingService(EmbeddingServiceOptions options);
  /// A launched service and the runner its launch opened.
  EmbeddingService(EmbedServiceHandle service,
                   std::unique_ptr<ext::EmbeddingRunner> runner);
  ~EmbeddingService();

  EmbeddingService(const EmbeddingService&) = delete;
  EmbeddingService& operator=(const EmbeddingService&) = delete;
  EmbeddingService(EmbeddingService&&) = delete;
  EmbeddingService& operator=(EmbeddingService&&) = delete;

  [[nodiscard]] bool ready() const noexcept;
  /// True once any request reported `EmbeddingStatus::kDeviceLost`.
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
  [[nodiscard]] ext::EmbeddingRunner* runner() const noexcept {
    return runner_.get();
  }
  /// The prefix registered under `name`, if any.
  [[nodiscard]] std::optional<std::string> prompt(std::string_view name) const;
  [[nodiscard]] std::string default_prompt_name() const;

  /// Embeds `texts` as one request. Concurrent requests share device batches
  /// in arrival order, and a long request does not block shorter ones until
  /// it finishes. Returns `kCancelled` for a request cancelled before one of
  /// its batches reaches the device.
  [[nodiscard]] EmbeddingStatus Embed(const std::vector<std::string>& texts,
                                      const std::function<bool()>& is_cancelled,
                                      EmbeddingBatch* batch,
                                      std::string* error = nullptr);

  /// A nonzero `truncate_to` is the dimension count the caller keeps. The
  /// call fails when an embedding's prefix of that length has no usable norm.
  [[nodiscard]] EmbeddingStatus EmbedInputs(
      const std::vector<EmbeddingInput>& inputs,
      const std::function<bool()>& is_cancelled, EmbeddingBatch* batch,
      std::string* error = nullptr, const EmbeddingRequestOptions& request = {},
      std::size_t truncate_to = 0);

  [[nodiscard]] std::string RenderMetrics() const;

private:
  // Null when the service is not ready.
  std::unique_ptr<ext::EmbeddingRunner> runner_;
  EmbedServiceHandle service_;
  bool injected_{false};
};

}  // namespace gufo::server

#endif  // GUFO_SERVER_EMBEDDING_SERVICE_HPP_
