#include <gufo/audio.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/platform/ffi/cpp/rust_callback.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/serving/api/websocket_upgrade.hpp"
#include "src/serving/audio/cpp/asr_service.hpp"
#include "src/serving/audio/cpp/audio_buffer.hpp"
#include "src/serving/audio/cpp/audio_websocket.hpp"
#include "src/serving/audio/cpp/socket_callback.hpp"

namespace gufo::server {
namespace {

// The model behind one Rust transcription session (include/gufo/audio.h),
// which owns the socket's protocol, its audio and its turn detection.
struct Host {
  WebSocket& socket;
  AsrService& service;
  const std::string& request_id;
  core::ffi::CallbackFailure failure;

  [[nodiscard]] ext::CancellationCheck Cancelled() const {
    return [&socket = socket] { return socket.cancelled(); };
  }
};

Host& Of(void* context) {
  return *static_cast<Host*>(context);
}

std::optional<std::string> Language(GufoServeBytes language) {
  return language.len == 0 ? std::nullopt : std::optional(SocketText(language));
}

LiveTranscription& Live(void* live) {
  return *static_cast<LiveTranscription*>(live);
}

// Runs `call(host, on_text, &error)`, whose text goes to the session.
template<class F>
GufoAudioCall Run(void* context, const GufoAudioSink* sink, F&& call) noexcept {
  Host& host = Of(context);
  return RunSocketCall(host.failure, sink, [&](std::string* error) {
    return call(
        host,
        [sink](std::string_view text) {
          return sink->on_piece(sink->call, SocketBytes(text));
        },
        error);
  });
}

GufoAudioTranscriber Transcriber(Host* host) {
  return {
      .context = host,
      .supports_live = host->service.supports_live(),
      .input_sample_rate = host->service.input_sample_rate(),
      .log_info =
          [](void* context, GufoServeBytes line) noexcept {
            Of(context).failure.Guard([&] {
              Logger::Info("asr", "request=" + Of(context).request_id + " " +
                                      SocketText(line));
            });
          },
      .transcribe =
          [](void* context, const GufoAudioClip* clip, std::size_t* chunks,
             const GufoAudioSink* sink) noexcept {
            return Run(
                context, sink,
                [&](Host& host, auto on_text,
                    std::string* error) -> std::optional<std::string> {
                  const std::span samples(clip->samples, clip->sample_count);
                  const auto rate = host.service.input_sample_rate();
                  std::vector<std::byte> wav;
                  if (rate != 16000)
                    wav = EncodeMonoFloatWav(samples, rate);
                  ext::TranscriptionResult result;
                  const bool ok = host.service.Transcribe(
                      {.wav = wav,
                       .context = SocketText(clip->prompt),
                       .language = Language(clip->language),
                       .max_new_tokens = host.service.default_new_tokens(),
                       .pcm16k =
                           rate == 16000 ? samples : std::span<const float>(),
                       .on_text = on_text},
                      host.Cancelled(), &result, error);
                  *chunks = result.chunks;
                  if (!ok)
                    return std::nullopt;
                  return std::move(result.text);
                });
          },
      .live_open =
          [](void* context, std::uint32_t rate, GufoServeBytes language,
             void** live, const GufoAudioSink* sink) noexcept {
            return Run(context, sink,
                       [&](Host& host, auto,
                           std::string* error) -> std::optional<std::string> {
                         *live = host.service
                                     .CreateLiveTranscription(
                                         {.rate = rate,
                                          .language = Language(language),
                                          .is_cancelled = host.Cancelled()},
                                         error)
                                     .release();
                         if (*live == nullptr)
                           return std::nullopt;
                         return "";
                       });
          },
      .live_push =
          [](void* context, void* live, const float* samples,
             std::size_t sample_count, const GufoAudioSink* sink) noexcept {
            return Run(context, sink,
                       [&](Host&, auto on_text,
                           std::string* error) -> std::optional<std::string> {
                         if (!Live(live).Push(std::span(samples, sample_count),
                                              on_text, error))
                           return std::nullopt;
                         return "";
                       });
          },
      .live_finish =
          [](void* context, void* live, const GufoAudioSink* sink) noexcept {
            return Run(context, sink,
                       [&](Host&, auto on_text,
                           std::string* error) -> std::optional<std::string> {
                         if (!Live(live).Finish(on_text, error))
                           return std::nullopt;
                         return Live(live).text();
                       });
          },
      .live_free = [](void* live) noexcept { delete &Live(live); },
  };
}

}  // namespace

HttpResponse HandleAsrWebSocket(const HttpRequest& request,
                                AsrService& service) {
  const auto model = request.query_param("model");
  const auto intent = request.query_param("intent");
  if ((!model.empty() && !service.serves_model(model)) ||
      (!intent.empty() && intent != "transcription"))
    return {
        .status = 400,
        .reason = "Bad Request",
        .body =
            R"({"error":{"message":"unsupported realtime model or intent","code":"invalid_model"}})"};
  // Without an intent, models that hear and speak hold a conversation.
  if (intent.empty() && service.supports_voice())
    return HandleVoiceWebSocket(request, service);
  return UpgradeWebSocket(request, [&service, id = request.request_id](
                                       WebSocket& socket) {
    Host host{
        .socket = socket, .service = service, .request_id = id, .failure = {}};
    const auto transcriber = Transcriber(&host);
    const bool served =
        gufo_audio_serve_transcription(service.rust_service(), socket.session(),
                                       SocketBytes(id), &transcriber);
    host.failure.Rethrow();
    if (!served)
      socket.Close(1011);
  });
}

}  // namespace gufo::server
