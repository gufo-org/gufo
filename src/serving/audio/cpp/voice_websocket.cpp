#include <gufo/audio.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/platform/ffi/cpp/rust_callback.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/serving/api/websocket_upgrade.hpp"
#include "src/serving/audio/cpp/asr_service.hpp"
#include "src/serving/audio/cpp/audio_websocket.hpp"
#include "src/serving/audio/cpp/clip_transcription.hpp"
#include "src/serving/audio/cpp/socket_callback.hpp"

namespace gufo::server {
namespace {

// The model behind one Rust voice session (include/gufo/audio.h), which owns
// the socket's protocol, its threads, its audio and its turn detection.
struct Host {
  AsrService& service;
  const std::string& request_id;
  std::unique_ptr<VoiceConversation> conversation;
  core::ffi::CallbackFailure failure;

  void Log(std::string_view line) const {
    Logger::Info("asr", "request=" + request_id + " " + std::string(line));
  }
};

Host& Of(void* context) {
  return *static_cast<Host*>(context);
}

VoiceConversation::Settings SettingsOf(
    const GufoAudioConversationSettings& raw) {
  VoiceConversation::Settings settings;
  settings.instructions = SocketText(raw.instructions);
  settings.tools.reserve(raw.tool_count);
  for (const auto& tool : std::span(raw.tools, raw.tool_count))
    settings.tools.push_back(SocketText(tool));
  settings.audio_output = raw.audio_output;
  settings.reasoning = raw.reasoning;
  settings.max_output_tokens = raw.max_output_tokens;
  settings.voice = SocketText(raw.voice);
  settings.response_instructions = SocketText(raw.response_instructions);
  settings.call_tools = raw.call_tools;
  settings.out_of_band = raw.out_of_band;
  return settings;
}

// Runs `call(host, &error)` as RunSocketCall does, but the session goes on
// after any exception.
template<class F>
GufoAudioCall RunCall(void* context, const GufoAudioSink* sink,
                      F&& call) noexcept {
  Host& host = Of(context);
  return RunSocketCall(host.failure, sink,
                       [&](std::string* error) -> std::optional<std::string> {
                         try {
                           return call(host, error);
                         } catch (const std::exception&) {
                           throw;
                         } catch (...) {
                           throw std::runtime_error("internal error");
                         }
                       });
}

// For a `call` that returns false after it set the error.
template<class F>
GufoAudioCall Run(void* context, const GufoAudioSink* sink, F&& call) noexcept {
  return RunCall(context, sink, [&](Host& host, std::string* error) {
    return call(host, error) ? std::optional<std::string>("") : std::nullopt;
  });
}

GufoAudioCall Open(void* context, std::uint32_t rate,
                   const GufoAudioSink* sink) noexcept {
  Host& host = Of(context);
  return host.failure.Guard(GUFO_AUDIO_CALL_RAISED, [&] {
    std::string error;
    host.conversation = host.service.CreateVoiceConversation(rate, &error);
    if (host.conversation == nullptr)
      return EndSocketCall(sink, error, GUFO_AUDIO_CALL_FAILED);
    host.Log("event=conversation_open");
    return EndSocketCall(sink, "", GUFO_AUDIO_CALL_OK);
  });
}

GufoAudioCall Respond(void* context,
                      const GufoAudioConversationSettings* settings,
                      const GufoAudioReplyEvents* events, GufoAudioReply* facts,
                      const GufoAudioSink* sink) noexcept {
  return Run(context, sink, [&](Host& host, std::string* error) {
    VoiceConversation::Callbacks callbacks;
    callbacks.on_reasoning = [events](std::string_view text) {
      return events->on_reasoning(events->call, SocketBytes(text));
    };
    callbacks.on_text = [events](std::string_view text) {
      return events->on_text(events->call, SocketBytes(text));
    };
    callbacks.on_audio = [events](std::span<const float> samples) {
      return events->on_audio(events->call, samples.data(), samples.size());
    };
    callbacks.cancelled = [events] { return events->cancelled(events->call); };
    VoiceConversation::Reply reply;
    const bool ok = host.conversation->Respond(SettingsOf(*settings), callbacks,
                                               &reply, error);
    *facts = {
        .cancelled = reply.cancelled,
        .incomplete = reply.incomplete,
        .input_tokens = reply.input_tokens,
        .output_tokens = reply.output_tokens,
        .audio_samples = reply.audio_samples,
        .first_text_ms = reply.first_text_ms,
        .first_audio_ms = reply.first_audio_ms,
        .total_ms = reply.total_ms,
    };
    for (const auto& call : reply.calls)
      events->on_tool_call(events->call, SocketBytes(call.name),
                           SocketBytes(call.arguments));
    return ok;
  });
}

GufoAudioConversation Conversation(Host* host) {
  return {
      .context = host,
      .input_sample_rate = host->service.input_sample_rate(),
      .log_info =
          [](void* context, GufoServeBytes line) noexcept {
            Of(context).failure.Guard(
                [&] { Of(context).Log(SocketText(line)); });
          },
      .open = Open,
      .audio_open =
          [](void* context) noexcept {
            return Of(context).conversation->audio_open();
          },
      .supports_response_options =
          [](void* context) noexcept {
            return Of(context).conversation->supports_response_options();
          },
      .voices =
          [](void* context, const GufoAudioSink* sink) noexcept {
            return Run(context, sink, [&](Host& host, std::string*) {
              for (const auto& voice : host.conversation->voices())
                sink->on_piece(sink->call, SocketBytes(voice));
              return true;
            });
          },
      .configure =
          [](void* context, const GufoAudioConversationSettings* settings,
             const GufoAudioSink* sink) noexcept {
            return Run(context, sink, [&](Host& host, std::string* error) {
              return host.conversation->Configure(SettingsOf(*settings), error);
            });
          },
      .append_audio =
          [](void* context, const float* samples, std::size_t sample_count,
             const GufoAudioSink* sink) noexcept {
            return Run(context, sink, [&](Host& host, std::string* error) {
              return host.conversation->AppendAudio({samples, sample_count},
                                                    error);
            });
          },
      .commit_audio =
          [](void* context, bool* committed,
             const GufoAudioSink* sink) noexcept {
            return Run(context, sink, [&](Host& host, std::string* error) {
              std::size_t samples = 0;
              *committed = host.conversation->CommitAudio(&samples, error);
              // An empty turn is no error.
              return *committed || error->empty();
            });
          },
      .clear_audio =
          [](void* context, const GufoAudioSink* sink) noexcept {
            return Run(context, sink, [](Host& host, std::string* error) {
              return host.conversation->ClearAudio(error);
            });
          },
      .truncate_reply =
          [](void* context, std::size_t samples,
             const GufoAudioSink* sink) noexcept {
            return Run(context, sink, [&](Host& host, std::string* error) {
              return host.conversation->TruncateReply(samples, error);
            });
          },
      .add_user_text =
          [](void* context, GufoServeBytes text,
             const GufoAudioSink* sink) noexcept {
            return Run(context, sink, [&](Host& host, std::string* error) {
              return host.conversation->AddUserText(SocketText(text), error);
            });
          },
      .add_tool_outputs =
          [](void* context, const GufoServeBytes* outputs,
             std::size_t output_count, const GufoAudioSink* sink) noexcept {
            return Run(context, sink, [&](Host& host, std::string* error) {
              std::vector<std::string> texts;
              texts.reserve(output_count);
              for (const auto& output : std::span(outputs, output_count))
                texts.push_back(SocketText(output));
              return host.conversation->AddToolOutputs(texts, error);
            });
          },
      .delete_user_turn =
          [](void* context, const GufoAudioSink* sink) noexcept {
            return Run(context, sink, [](Host& host, std::string* error) {
              return host.conversation->DeleteUserTurn(error);
            });
          },
      .transcribe =
          [](void* context, const GufoAudioClip* clip,
             std::size_t max_new_tokens, bool (*cancelled)(void*), void* call,
             const GufoAudioSink* sink) noexcept {
            return RunCall(
                context, sink,
                [&](Host& host,
                    std::string* error) -> std::optional<std::string> {
                  ext::TranscriptionResult result;
                  if (!TranscribeClip(
                          host.service, *clip, max_new_tokens, {},
                          [cancelled, call] { return cancelled(call); },
                          &result, error))
                    return std::nullopt;
                  return std::move(result.text);
                });
          },
      .respond = Respond,
  };
}

}  // namespace

HttpResponse HandleVoiceWebSocket(const HttpRequest& request,
                                  AsrService& service) {
  return UpgradeWebSocket(
      request, [&service, id = request.request_id](WebSocket& socket) {
        Host host{.service = service,
                  .request_id = id,
                  .conversation = nullptr,
                  .failure = {}};
        const auto conversation = Conversation(&host);
        const bool served = gufo_audio_serve_conversation(
            service.rust_service(), socket.session(), SocketBytes(id),
            &conversation);
        if (host.conversation != nullptr) {
          host.conversation.reset();
          host.Log("event=conversation_closed");
        }
        host.failure.Rethrow();
        if (!served)
          socket.Close(1011);
      });
}

std::string_view VoicePage() {
  const auto page = gufo_audio_voice_page();
  return {reinterpret_cast<const char*>(page.data), page.len};
}

}  // namespace gufo::server
