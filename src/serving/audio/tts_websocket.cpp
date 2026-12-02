#include <gufo/speech_stream.h>

#include <cstdint>
#include <exception>
#include <memory>
#include <string>
#include <string_view>

#include "src/platform/ffi/cpp/rust_callback.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/serving/api/audio_tts_api.hpp"
#include "src/serving/api/websocket_upgrade.hpp"
#include "src/serving/audio/audio_websocket.hpp"

namespace gufo::server {
namespace {

// The socket and the speech service behind one Rust speech stream session
// (include/gufo/speech_stream.h), which owns all protocol state.
struct Host {
  WebSocket& socket;
  TtsService& service;
  const std::string& request_id;
  core::ffi::CallbackFailure failure;
};

Host& Of(void* context) {
  return *static_cast<Host*>(context);
}

std::string_view View(const std::uint8_t* data, std::size_t len) {
  return {reinterpret_cast<const char*>(data), len};
}

const std::uint8_t* Data(std::string_view text) {
  return reinterpret_cast<const std::uint8_t*>(text.data());
}

GufoSpeechCall Report(GufoSpeechBytesFn on_error, void* error_ctx,
                      std::string_view text, GufoSpeechCall result) {
  on_error(error_ctx, Data(text), text.size());
  return result;
}

// A speech service call; a std::exception reports what() as THREW.
template<class F>
GufoSpeechCall Run(void* context, GufoSpeechBytesFn on_error, void* error_ctx,
                   F&& call) noexcept {
  return Of(context).failure.Guard(GUFO_SPEECH_CALL_THREW, [&] {
    try {
      return call(Of(context));
    } catch (const std::exception& exception) {
      return Report(on_error, error_ctx, exception.what(),
                    GUFO_SPEECH_CALL_THREW);
    }
  });
}

HttpRequest Speech(Host& host, const std::uint8_t* body, std::size_t len) {
  return HttpRequest{
      .method = "POST",
      .path = "/v1/audio/speech",
      .body = std::string(View(body, len)),
      .is_cancelled = [&host] { return host.socket.cancelled(); }};
}

GufoSpeechStreamHost Callbacks(Host* host) {
  return {
      .context = host,
      .send_text =
          [](void* c, const std::uint8_t* data, std::size_t len) noexcept {
            return Of(c).failure.Guard(
                false, [&] { return Of(c).socket.SendText(View(data, len)); });
          },
      .send_binary =
          [](void* c, const std::uint8_t* data, std::size_t len) noexcept {
            return Of(c).failure.Guard(false, [&] {
              return Of(c).socket.SendBinary(View(data, len));
            });
          },
      .cancelled =
          [](void* c) noexcept {
            return Of(c).failure.Guard(
                true, [&] { return Of(c).socket.cancelled(); });
          },
      .log_info =
          [](void* c, const std::uint8_t* line, std::size_t len) noexcept {
            Of(c).failure.Guard([&] {
              Logger::Info("tts", "request=" + Of(c).request_id + " " +
                                      std::string(View(line, len)));
            });
          },
      .validate =
          [](void* c, const std::uint8_t* body, std::size_t len,
             GufoSpeechBytesFn on_error, void* error_ctx) noexcept {
            return Run(c, on_error, error_ctx, [&](Host& host) {
              const auto validation = ValidateAudioTtsRequest(
                  Speech(host, body, len), host.service);
              return validation.status == 200
                         ? GUFO_SPEECH_CALL_OK
                         : Report(on_error, error_ctx, validation.body,
                                  GUFO_SPEECH_CALL_FAILED);
            });
          },
      .synthesize =
          [](void* c, const std::uint8_t* body, std::size_t len,
             GufoSpeechSinkFn on_audio, void* audio_ctx, bool* chunked,
             GufoSpeechBytesFn on_error, void* error_ctx) noexcept {
            return Run(c, on_error, error_ctx, [&](Host& host) {
              const auto speech = Speech(host, body, len);
              auto response = HandleAudioTtsApiRequest(speech, host.service);
              if (response.status != 200)
                return Report(on_error, error_ctx, response.body,
                              GUFO_SPEECH_CALL_FAILED);
              const auto sink = [&](std::string_view bytes) {
                return on_audio(audio_ctx, Data(bytes), bytes.size());
              };
              *chunked = static_cast<bool>(response.streaming_body);
              if (*chunked)
                response.streaming_body(sink);
              else
                (void)sink(response.body);
              const auto& log = response.stream_log;
              return *chunked && log && !log->error_code.empty()
                         ? Report(on_error, error_ctx, log->error_code,
                                  GUFO_SPEECH_CALL_FAILED)
                         : GUFO_SPEECH_CALL_OK;
            });
          },
  };
}

}  // namespace

HttpResponse HandleTtsWebSocket(const HttpRequest& request,
                                TtsService& service) {
  return UpgradeWebSocket(request, [&service, id = request.request_id](
                                       WebSocket& socket) {
    Host host{
        .socket = socket, .service = service, .request_id = id, .failure = {}};
    const auto& cond = service.conditioning();
    const auto model = service.model_id();
    const GufoSpeechStreamService facts{
        .model_id = Data(model),
        .model_id_len = model.size(),
        .sample_rate = service.sample_rate(),
        .task_base =
            cond.reference_audio != ext::TtsConditioningMode::kUnsupported ||
            cond.reference_presets,
        .task_voice_design =
            cond.instructions == ext::TtsConditioningMode::kRequired,
        .task_custom_voice =
            cond.unconditioned &&
            cond.instructions != ext::TtsConditioningMode::kRequired,
    };
    const auto callbacks = Callbacks(&host);
    const std::unique_ptr<GufoSpeechStream, decltype(&gufo_speech_stream_free)>
        stream(gufo_speech_stream_new(&facts, &callbacks),
               &gufo_speech_stream_free);
    std::uint16_t close = stream ? 0 : 1011;
    std::string raw;
    while (close == 0 && socket.Receive(&raw))
      close = gufo_speech_stream_handle(stream.get(), Data(raw), raw.size());
    host.failure.Rethrow();
    if (close == 1011)
      socket.Close(1011);
  });
}

}  // namespace gufo::server
