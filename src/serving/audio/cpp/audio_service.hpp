#ifndef GUFO_SERVING_AUDIO_AUDIO_SERVICE_HPP_
#define GUFO_SERVING_AUDIO_AUDIO_SERVICE_HPP_

// What AsrService and TtsService share: the Rust service behind them
// (include/gufo/audio.h) and the C++ side of one request.
#include <gufo/audio.h>

#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::server {

struct FreeAudioService {
  void operator()(GufoAudioService* service) const noexcept {
    gufo_audio_service_free(service);
  }
};

/// Owns a Rust service.
class AudioServiceHandle {
public:
  AudioServiceHandle() = default;
  /// Takes a service from gufo_audio_asr_new, gufo_audio_tts_new or
  /// gufo_audio_launch; throws when it is null.
  explicit AudioServiceHandle(GufoAudioService* service);

  [[nodiscard]] GufoAudioService* get() const noexcept {
    return service_.get();
  }
  [[nodiscard]] bool ready() const noexcept;
  [[nodiscard]] bool Serves(std::string_view name) const;
  [[nodiscard]] std::string Text(GufoAudioText text) const;
  [[nodiscard]] std::vector<std::string> Voices() const;

private:
  std::unique_ptr<GufoAudioService, FreeAudioService> service_;
};

/// Runs one request of `service` on this thread. `run` calls the runner and
/// reports what it answered; `error` may be null. Rethrows what `is_cancelled`
/// and `run` throw.
GufoAudioOutcome RunAudio(const GufoAudioService* service,
                          const std::function<bool()>& is_cancelled,
                          const std::function<void(GufoAudioReport*)>& run,
                          std::string* error);

}  // namespace gufo::server

#endif  // GUFO_SERVING_AUDIO_AUDIO_SERVICE_HPP_
