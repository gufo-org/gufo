#ifndef GUFO_SERVING_API_API_HOST_HPP_
#define GUFO_SERVING_API_API_HOST_HPP_

#include <atomic>
#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <string>

#include "src/serving/text/text_generation_backend.hpp"

struct GufoApiHost;

namespace gufo::server {

class VideoJobService;
class TtsService;
class AsrService;
class ImageService;
class EmbeddingService;
class DecisionService;
class RerankService;
class MediaService;

/// The models one server answers for; the ones it does not serve are null.
struct ServedModels {
  std::shared_ptr<TextGenerationBackend> backend{};
  std::shared_ptr<VideoJobService> video_jobs{};
  std::shared_ptr<TtsService> tts{};
  std::shared_ptr<AsrService> asr{};
  std::shared_ptr<ImageService> images{};
  std::shared_ptr<EmbeddingService> embeddings{};
  std::shared_ptr<DecisionService> decisions{};
  std::shared_ptr<RerankService> rerank{};
  std::shared_ptr<MediaService> media{};
};

/// The limits of a server that its models depend on.
struct ApiLimits {
  std::size_t max_request_body_bytes{0};
  std::size_t max_connections{0};
};

class CacheEvents;
struct TextHostContext;

/// The C++ side of the Rust routes (router/include/gufo/api.h): the served
/// models, their metrics, the log and the trace.
class ApiHost {
public:
  /// `on_device_lost` is called once, on the listener or a request thread,
  /// when a model reports a lost device. Health, readiness and generation
  /// answer 503 `device_lost` from then on; the hook decides how the process
  /// exits.
  ApiHost(ServedModels models, const ApiLimits& limits,
          std::function<void()> on_device_lost = {});
  ~ApiHost();

  ApiHost(const ApiHost&) = delete;
  ApiHost& operator=(const ApiHost&) = delete;
  ApiHost(ApiHost&&) = delete;
  ApiHost& operator=(ApiHost&&) = delete;

  /// The callbacks of the routes; valid while this lives.
  [[nodiscard]] GufoApiHost Table() const;

private:
  /// The ID of a model that can serve now, if any; like `device_lost`, without
  /// the models whose Rust service the routes ask. `lost` is what those say.
  std::optional<std::string> ready_model() const;
  bool device_lost(bool lost);

  ServedModels models_;
  std::function<void()> on_device_lost_;
  /// What the Rust text routes call; set with a text model.
  std::unique_ptr<TextHostContext> text_host_;
  /// Set with --cache-events.
  std::unique_ptr<CacheEvents> cache_events_;
  std::function<std::string()> metrics_;
  std::atomic<bool> device_lost_reported_{false};
};

}  // namespace gufo::server

#endif  // GUFO_SERVING_API_API_HOST_HPP_
