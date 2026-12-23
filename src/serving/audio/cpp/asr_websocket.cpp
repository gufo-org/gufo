#include <gufo/realtime_voice.h>

#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/platform/ffi/cpp/rust_callback.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/serving/api/websocket_upgrade.hpp"
#include "src/serving/audio/cpp/asr_service.hpp"
#include "src/serving/audio/cpp/audio_buffer.hpp"
#include "src/serving/audio/cpp/audio_stream.hpp"
#include "src/serving/audio/cpp/audio_websocket.hpp"
#include "src/serving/audio/cpp/voice_activity.hpp"

namespace gufo::server {
namespace {

// The socket and the ASR service behind one Rust transcription session
// (include/gufo/realtime_voice.h), which owns all protocol state and the
// live streams and detectors it opens here.
struct Host {
  WebSocket& socket;
  AsrService& service;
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

// Ends a runner call with its transcript (OK) or failure.
GufoRealtimeCall Result(const GufoRealtimeRun* run, std::string_view text,
                        GufoRealtimeCall result) {
  run->on_result(run->call, Data(text), text.size());
  return result;
}

// A runner call: text goes to Rust, a std::exception is THREW with what().
template<class F>
GufoRealtimeCall Run(void* context, const GufoRealtimeRun* run,
                     F&& call) noexcept {
  return Of(context).failure.Guard(GUFO_REALTIME_CALL_THREW, [&] {
    try {
      std::string failure;
      const auto text = [run](std::string_view piece) {
        return run->on_text(run->call, Data(piece), piece.size());
      };
      const auto transcript = call(Of(context), text, &failure);
      return transcript ? Result(run, *transcript, GUFO_REALTIME_CALL_OK)
                        : Result(run, failure, GUFO_REALTIME_CALL_FAILED);
    } catch (const std::exception& exception) {
      return Result(run, exception.what(), GUFO_REALTIME_CALL_THREW);
    }
  });
}

LiveTranscription& Live(void* live) {
  return *static_cast<LiveTranscription*>(live);
}

VoiceActivity& Vad(void* vad) {
  return *static_cast<VoiceActivity*>(vad);
}

using Transcript = std::optional<std::string>;

GufoRealtimeTranscriptionHost Callbacks(Host* host) {
  return {
      .context = host,
      .send_text =
          [](void* c, const std::uint8_t* data, std::size_t len) noexcept {
            return Of(c).failure.Guard(
                false, [&] { return Of(c).socket.SendText(View(data, len)); });
          },
      .cancelled =
          [](void* c) noexcept {
            return Of(c).failure.Guard(
                true, [&] { return Of(c).socket.cancelled(); });
          },
      .serves_model =
          [](void* c, const std::uint8_t* name, std::size_t len) noexcept {
            return Of(c).failure.Guard(false, [&] {
              return Of(c).service.serves_model(View(name, len));
            });
          },
      .log_info =
          [](void* c, const std::uint8_t* line, std::size_t len) noexcept {
            Of(c).failure.Guard([&] {
              Logger::Info("asr", "request=" + Of(c).request_id + " " +
                                      std::string(View(line, len)));
            });
          },
      .transcribe =
          [](void* c, const std::uint8_t* pcm16, std::size_t len,
             GufoRealtimeVoiceBytes language, GufoRealtimeVoiceBytes prompt,
             std::size_t* chunks, std::size_t* samples,
             const GufoRealtimeRun* run) noexcept {
            return Run(
                c, run, [&](Host& host, auto text, std::string* failure) {
                  const auto input = ResampleForTranscription(
                      {.sample_rate = 24000,
                       .channels = 1,
                       .samples = DecodePcm16(View(pcm16, len))},
                      host.service.input_sample_rate());
                  *samples = input.samples;
                  const std::string lang(View(language.data, language.len));
                  ext::TranscriptionResult result;
                  const bool ok = host.service.Transcribe(
                      {.wav = input.wav,
                       .context = std::string(View(prompt.data, prompt.len)),
                       .language =
                           lang.empty() ? std::nullopt : std::optional(lang),
                       .max_new_tokens = host.service.default_new_tokens(),
                       .pcm16k = input.pcm16k,
                       .on_text = text},
                      [&host] { return host.socket.cancelled(); }, &result,
                      failure);
                  *chunks = result.chunks;
                  return ok ? Transcript{result.text} : Transcript{};
                });
          },
      .live_open =
          [](void* c, GufoRealtimeVoiceBytes language,
             const GufoRealtimeRun* run) noexcept {
            void* live = nullptr;
            (void)Run(c, run, [&](Host& host, auto, std::string* failure) {
              const std::string lang(View(language.data, language.len));
              live = host.service
                         .CreateLiveTranscription(
                             {.rate = 24000,
                              .language = lang.empty() ? std::nullopt
                                                       : std::optional(lang),
                              .is_cancelled =
                                  [&host] { return host.socket.cancelled(); }},
                             failure)
                         .release();
              return live ? Transcript{""} : Transcript{};
            });
            return live;
          },
      .live_push =
          [](void* c, void* live, const float* samples, std::size_t n,
             const GufoRealtimeRun* run) noexcept {
            return Run(c, run, [&](Host&, auto text, std::string* failure) {
              return Live(live).Push(std::span(samples, n), text, failure)
                         ? Transcript{""}
                         : Transcript{};
            });
          },
      .live_finish =
          [](void* c, void* live, const GufoRealtimeRun* run) noexcept {
            return Run(c, run, [&](Host&, auto text, std::string* failure) {
              return Live(live).Finish(text, failure)
                         ? Transcript{Live(live).text()}
                         : Transcript{};
            });
          },
      .live_free = [](void*, void* live) noexcept { delete &Live(live); },
      .vad_open =
          [](void* c, double threshold, std::int32_t silence_duration_ms,
             const GufoRealtimeRun* run) noexcept {
            void* vad = nullptr;
            (void)Run(c, run, [&](Host&, auto, std::string*) {
              vad = new VoiceActivity(
                  {.threshold = threshold,
                   .silence_duration_ms = silence_duration_ms},
                  24000);
              return Transcript{""};
            });
            return vad;
          },
      .vad_push =
          [](void* c, void* vad, const float* samples, std::size_t n,
             void (*on_event)(void*, const GufoRealtimeVadEvent*),
             void* events) noexcept {
            return Of(c).failure.Guard(false, [&] {
              for (const auto& event : Vad(vad).Push(std::span(samples, n))) {
                const GufoRealtimeVadEvent out{
                    .start = event.start,
                    .noise = !event.start &&
                             event.voiced_ms < VoiceActivity::kMinSpeechMs,
                    .sample = event.sample,
                    .offset = event.offset};
                on_event(events, &out);
              }
              return Vad(vad).speaking();
            });
          },
      .vad_free = [](void*, void* vad) noexcept { delete &Vad(vad); },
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
    const auto callbacks = Callbacks(&host);
    const auto model_id = service.model_id();
    const std::unique_ptr<GufoRealtimeTranscription,
                          decltype(&gufo_realtime_transcription_free)>
        session(gufo_realtime_transcription_new(
                    Data(id), id.size(), Data(model_id), model_id.size(),
                    service.supports_live(), &callbacks),
                &gufo_realtime_transcription_free);
    auto status = session ? gufo_realtime_transcription_start(session.get())
                          : GUFO_REALTIME_VOICE_INTERNAL;
    std::string raw;
    while (status == GUFO_REALTIME_VOICE_OK && socket.Receive(&raw))
      status = gufo_realtime_transcription_handle(session.get(), Data(raw),
                                                  raw.size());
    host.failure.Rethrow();
    if (status == GUFO_REALTIME_VOICE_INTERNAL)
      socket.Close(1011);
  });
}

}  // namespace gufo::server
