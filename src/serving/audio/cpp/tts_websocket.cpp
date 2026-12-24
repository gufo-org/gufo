#include <gufo/audio.h>

#include <stdexcept>
#include <string>

#include "src/runtime/logging/logging.hpp"
#include "src/serving/api/websocket_upgrade.hpp"
#include "src/serving/audio/cpp/audio_websocket.hpp"
#include "src/serving/audio/cpp/speech_runner.hpp"
#include "src/serving/audio/cpp/tts_service.hpp"
#include "src/serving/launch/serve_host/cpp/serve_bytes.hpp"

namespace gufo::server {
namespace {

/// Stands for an exception that is no std::exception and has no message.
struct RunnerRaised {};

}  // namespace

HttpResponse HandleTtsWebSocket(const HttpRequest& request,
                                TtsService& service) {
  return UpgradeWebSocket(
      request, [&service, id = request.request_id](WebSocket& socket) mutable {
        const GufoSpeechRunner runner = SpeechRunner(service);
        const auto result = gufo_audio_serve_speech(
            service.rust_service(), socket.session(), &runner, &id,
            [](void* context, GufoServeBytes line) noexcept {
              try {
                Logger::Info("tts",
                             "request=" + *static_cast<std::string*>(context) +
                                 " " + std::string(ServeText(line)));
              } catch (...) {
                // A line that cannot be written is dropped.
              }
            });
        if (result == GUFO_AUDIO_CALL_RAISED)
          throw RunnerRaised{};
        if (result != GUFO_AUDIO_CALL_OK)
          socket.Close(1011);
      });
}

}  // namespace gufo::server
