#include <gufo/audio.h>
#include <gufo/http_server.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#include "src/platform/ffi/cpp/rust_callback.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/serving/audio/cpp/asr_service.hpp"
#include "src/serving/audio/cpp/clip_transcription.hpp"
#include "src/serving/audio/cpp/socket_callback.hpp"
#include "src/serving/audio/cpp/socket_models.hpp"

namespace gufo::server {
namespace {

// The model behind one Rust transcription session (include/gufo/audio.h),
// which owns the socket's protocol, its audio and its turn detection.
struct Host final : SocketModel {
  Host(const GufoWsSession* socket, AsrService& asr, std::string id)
      : session(socket), service(asr), request_id(std::move(id)) {}

  [[nodiscard]] ext::CancellationCheck Cancelled() const {
    return
        [session = session] { return gufo_ws_session_is_closed(session) != 0; };
  }

  void Finish() override { failure.Rethrow(); }

  const GufoWsSession* session;
  AsrService& service;
  std::string request_id;
  core::ffi::CallbackFailure failure;
};

Host& Of(void* context) {
  return *static_cast<Host*>(context);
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
            return Run(context, sink,
                       [&](Host& host, auto on_text,
                           std::string* error) -> std::optional<std::string> {
                         ext::TranscriptionResult result;
                         const bool ok = TranscribeClip(
                             host.service, *clip,
                             host.service.default_new_tokens(), on_text,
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
                                          .language = ClipLanguage(language),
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

std::unique_ptr<SocketModel> OpenTranscriber(AsrService& service,
                                             const GufoWsSession* session,
                                             std::string request_id,
                                             GufoAudioTranscriber* callbacks) {
  auto host = std::make_unique<Host>(session, service, std::move(request_id));
  *callbacks = Transcriber(host.get());
  return host;
}

}  // namespace gufo::server
