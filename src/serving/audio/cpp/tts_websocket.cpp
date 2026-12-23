#include <gufo/audio.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#include "src/platform/ffi/cpp/rust_callback.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/serving/api/audio_tts_api.hpp"
#include "src/serving/api/websocket_upgrade.hpp"
#include "src/serving/audio/cpp/audio_websocket.hpp"
#include "src/serving/audio/cpp/socket_callback.hpp"

namespace gufo::server {
namespace {

using Result = std::optional<std::string>;

// The speech service behind one Rust speech session (include/gufo/audio.h),
// which owns the socket's protocol and the thread of a live utterance.
struct Host {
  WebSocket& socket;
  TtsService& service;
  const std::string& request_id;
  core::ffi::CallbackFailure failure;

  [[nodiscard]] HttpRequest Speech(GufoServeBytes body) const {
    return {.method = "POST",
            .path = "/v1/audio/speech",
            .body = SocketText(body),
            .is_cancelled = [&socket = socket] { return socket.cancelled(); }};
  }
};

Host& Of(void* context) {
  return *static_cast<Host*>(context);
}

// An utterance whose text arrives while it is spoken.
struct LiveSpeech {
  TtsService& service;
  ext::SynthesisRequest request;
};

ext::TtsTextInput NextText(const GufoAudioLiveSpeech& speech,
                           std::string* chunk, std::chrono::milliseconds wait) {
  const auto write = [](void* context, const std::uint8_t* data,
                        std::size_t len) noexcept {
    static_cast<std::string*>(context)->assign(
        reinterpret_cast<const char*>(data), len);
  };
  const auto wait_ms =
      static_cast<std::uint64_t>(std::max<std::int64_t>(wait.count(), 0));
  switch (speech.next_text(speech.call, wait_ms, write, chunk)) {
    case GUFO_AUDIO_INPUT_TEXT:
      return ext::TtsTextInput::kText;
    case GUFO_AUDIO_INPUT_WAITING:
      return ext::TtsTextInput::kWaiting;
    case GUFO_AUDIO_INPUT_END:
      return ext::TtsTextInput::kEnd;
    case GUFO_AUDIO_INPUT_CANCELLED:
      break;
  }
  return ext::TtsTextInput::kCancelled;
}

// Runs on the utterance's own thread, so an exception ends here: the session's
// `failure` belongs to the thread that serves the socket.
GufoAudioCall RunLive(LiveSpeech& live, const GufoAudioLiveSpeech& speech,
                      const GufoAudioSink* sink) noexcept {
  core::ffi::CallbackFailure failure;
  return RunSocketCall(failure, sink, [&](std::string* error) -> Result {
    live.request.next_text = [&speech](std::string* chunk,
                                       std::chrono::milliseconds wait) {
      return NextText(speech, chunk, wait);
    };
    live.request.on_audio = [&speech](std::span<const float> samples) {
      return speech.on_audio(speech.call, samples.data(), samples.size());
    };
    ext::SynthesisResult result;
    if (live.service.Synthesize(
            live.request, [&speech] { return speech.cancelled(speech.call); },
            &result, error))
      return "";
    if (*error == kInvalidSynthesisResultError)
      *error = "invalid_audio";
    return std::nullopt;
  });
}

GufoAudioSpeaker Speaker(Host* host) {
  const auto& conditioning = host->service.conditioning();
  const bool describes =
      conditioning.instructions == ext::TtsConditioningMode::kRequired;
  return {
      .context = host,
      .task_base = conditioning.reference_audio !=
                       ext::TtsConditioningMode::kUnsupported ||
                   conditioning.reference_presets,
      .task_voice_design = describes,
      .task_custom_voice = conditioning.unconditioned && !describes,
      .log_info =
          [](void* context, GufoServeBytes line) noexcept {
            Of(context).failure.Guard([&] {
              Logger::Info("tts", "request=" + Of(context).request_id + " " +
                                      SocketText(line));
            });
          },
      .validate =
          [](void* context, GufoServeBytes body,
             const GufoAudioSink* sink) noexcept {
            Host& host = Of(context);
            return RunSocketCall(
                host.failure, sink, [&](std::string* error) -> Result {
                  auto validation =
                      ValidateAudioTtsRequest(host.Speech(body), host.service);
                  if (validation.status == 200)
                    return "";
                  *error = std::move(validation.body);
                  return std::nullopt;
                });
          },
      .synthesize =
          [](void* context, GufoServeBytes body, bool* chunked,
             const GufoAudioSink* sink) noexcept {
            Host& host = Of(context);
            return RunSocketCall(
                host.failure, sink, [&](std::string* error) -> Result {
                  const auto speech = host.Speech(body);
                  auto response =
                      HandleAudioTtsApiRequest(speech, host.service);
                  if (response.status != 200) {
                    *error = std::move(response.body);
                    return std::nullopt;
                  }
                  const auto send = [&](std::string_view bytes) {
                    return sink->on_piece(sink->call, SocketBytes(bytes));
                  };
                  *chunked = static_cast<bool>(response.streaming_body);
                  if (!*chunked) {
                    (void)send(response.body);
                    return "";
                  }
                  response.streaming_body(send);
                  const auto& log = response.stream_log;
                  if (!log || log->error_code.empty())
                    return "";
                  *error = log->error_code;
                  return std::nullopt;
                });
          },
      .live_open =
          [](void* context, GufoServeBytes body, void** live,
             const GufoAudioSink* sink) noexcept {
            Host& host = Of(context);
            return RunSocketCall(
                host.failure, sink, [&](std::string* error) -> Result {
                  auto speech = std::make_unique<LiveSpeech>(host.service);
                  if (auto rejection = DecodeAudioTtsRequest(
                          host.Speech(body), host.service, &speech->request)) {
                    *error = std::move(rejection->body);
                    return std::nullopt;
                  }
                  speech->request.text.clear();
                  *live = speech.release();
                  return "";
                });
          },
      .live_run =
          [](void* live, const GufoAudioLiveSpeech* speech,
             const GufoAudioSink* sink) noexcept {
            return RunLive(*static_cast<LiveSpeech*>(live), *speech, sink);
          },
      .live_free =
          [](void* live) noexcept { delete static_cast<LiveSpeech*>(live); },
  };
}

}  // namespace

HttpResponse HandleTtsWebSocket(const HttpRequest& request,
                                TtsService& service) {
  return UpgradeWebSocket(request, [&service, id = request.request_id](
                                       WebSocket& socket) {
    Host host{
        .socket = socket, .service = service, .request_id = id, .failure = {}};
    const auto speaker = Speaker(&host);
    const bool served = gufo_audio_serve_speech(service.rust_service(),
                                                socket.session(), &speaker);
    host.failure.Rethrow();
    if (!served)
      socket.Close(1011);
  });
}

}  // namespace gufo::server
