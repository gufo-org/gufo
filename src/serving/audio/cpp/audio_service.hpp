#ifndef GUFO_SERVING_AUDIO_AUDIO_SERVICE_HPP_
#define GUFO_SERVING_AUDIO_AUDIO_SERVICE_HPP_

#include <gufo/audio.h>

#include <memory>
#include <string>
#include <vector>

namespace gufo::server {

/// A Rust speech or transcription service (include/gufo/audio.h), which holds
/// its model. The Rust routes use it through `get`.
class AudioService {
public:
  /// Takes `service`; throws when it is null.
  AudioService(GufoAudioService* service,
               std::vector<std::string> model_aliases);

  [[nodiscard]] bool ready() const noexcept;
  /// Why the service is not ready; empty when it is.
  [[nodiscard]] std::string initialization_error() const;
  [[nodiscard]] const std::string& model_id() const { return model_id_; }
  [[nodiscard]] const std::vector<std::string>& model_aliases() const {
    return model_aliases_;
  }
  /// The Prometheus text of a transcription service.
  [[nodiscard]] std::string RenderMetrics() const;
  [[nodiscard]] const GufoAudioService* get() const noexcept {
    return service_.get();
  }

private:
  [[nodiscard]] std::string Text(GufoAudioText text) const;

  std::shared_ptr<GufoAudioService> service_;
  std::string model_id_;
  std::vector<std::string> model_aliases_;
};

}  // namespace gufo::server

#endif  // GUFO_SERVING_AUDIO_AUDIO_SERVICE_HPP_
