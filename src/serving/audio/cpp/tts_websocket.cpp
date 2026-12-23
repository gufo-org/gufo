#include <gufo/speech_stream.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

#include "gufo/ext/tts.hpp"
#include "src/formats/json/cpp/json.hpp"
#include "src/platform/ffi/cpp/rust_callback.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/serving/api/audio_tts_api.hpp"
#include "src/serving/api/websocket_upgrade.hpp"
#include "src/serving/audio/cpp/audio_stream.hpp"
#include "src/serving/audio/cpp/audio_websocket.hpp"

namespace gufo::server {
namespace {

// Text deltas of the live utterance, from the session's thread to the
// synthesis thread. The session caps an utterance at 16 KiB of text, which
// bounds the queue.
class DualTrackQueue {
public:
  void Push(std::string_view text) {
    if (text.empty())
      return;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (cancelled_ || eof_)
        return;
      chunks_.emplace_back(text);
    }
    cv_.notify_one();
  }

  void Finish() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      eof_ = true;
    }
    cv_.notify_all();
  }

  void Cancel() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      cancelled_ = true;
    }
    cv_.notify_all();
  }

  // Whether text other than whitespace is queued and not yet read.
  bool HoldsText() {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& chunk : chunks_)
      if (chunk.find_first_not_of(" \t\r\n") != std::string::npos)
        return true;
    return false;
  }

  ext::TtsTextInput Pull(std::string* out, std::chrono::milliseconds wait) {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait_for(lock, wait,
                 [&] { return !chunks_.empty() || eof_ || cancelled_; });
    if (cancelled_)
      return ext::TtsTextInput::kCancelled;
    if (!chunks_.empty()) {
      *out = std::move(chunks_.front());
      chunks_.pop_front();
      return ext::TtsTextInput::kText;
    }
    return eof_ ? ext::TtsTextInput::kEnd : ext::TtsTextInput::kWaiting;
  }

private:
  std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<std::string> chunks_;
  bool eof_{false};
  bool cancelled_{false};
};

// The socket and the speech service behind one Rust speech stream session
// (include/gufo/speech_stream.h), which owns all protocol state.
struct Host {
  WebSocket& socket;
  TtsService& service;
  const std::string& request_id;
  core::ffi::CallbackFailure failure;
  // The synthesis thread of a live utterance sends audio while the session's
  // thread sends events.
  std::mutex send_mutex{};
  std::shared_ptr<DualTrackQueue> dual_queue{};
  std::thread dual_worker{};
  // Set while the session ends the utterance itself, whose failure it does
  // not report.
  std::atomic<bool> dual_stopping{false};
  std::atomic<bool> dual_failed{false};
  // Set when the live utterance's speech ended without an error.
  std::atomic<bool> dual_done{false};
  std::mutex dual_error_mutex{};
  std::string dual_error{};

  ~Host() { StopDualTrack(); }

  void StopDualTrack() {
    dual_stopping.store(true, std::memory_order_release);
    if (dual_queue)
      dual_queue->Cancel();
    if (dual_worker.joinable())
      dual_worker.join();
    dual_queue.reset();
  }

  bool SendText(std::string_view text) {
    std::lock_guard<std::mutex> lock(send_mutex);
    return socket.SendText(text);
  }

  bool SendBinary(std::string_view bytes) {
    std::lock_guard<std::mutex> lock(send_mutex);
    return socket.SendBinary(bytes);
  }

  // Reports a failed live utterance at once, as the session would on its
  // next call, and closes the socket, which ends the session's wait for a
  // message. The session's own report then finds the socket closed.
  void ReportDualFailure(const std::string& message) {
    if (dual_stopping.load(std::memory_order_acquire) || socket.cancelled())
      return;
    json::Value event = json::Value::object();
    event["type"] = "error";
    event["message"] = message;
    // One lock, so no event from the session's thread lands in between.
    std::lock_guard<std::mutex> lock(send_mutex);
    (void)socket.SendText(event.dump());
    socket.Close(1011);
  }

  std::string TakeDualError() {
    std::lock_guard<std::mutex> lock(dual_error_mutex);
    return dual_error.empty() ? std::string("generation_failed") : dual_error;
  }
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
                false, [&] { return Of(c).SendText(View(data, len)); });
          },
      .send_binary =
          [](void* c, const std::uint8_t* data, std::size_t len) noexcept {
            return Of(c).failure.Guard(
                false, [&] { return Of(c).SendBinary(View(data, len)); });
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
      .dual_track_start =
          [](void* c, const std::uint8_t* body, std::size_t len,
             GufoSpeechBytesFn on_error, void* error_ctx) noexcept {
            return Run(c, on_error, error_ctx, [&](Host& host) {
              host.StopDualTrack();
              host.dual_stopping.store(false, std::memory_order_release);
              host.dual_done.store(false, std::memory_order_release);
              ext::SynthesisRequest synthesis;
              if (auto rejection = DecodeAudioTtsRequest(
                      Speech(host, body, len), host.service, &synthesis)) {
                return Report(on_error, error_ctx, rejection->body,
                              GUFO_SPEECH_CALL_FAILED);
              }
              synthesis.text.clear();
              auto queue = std::make_shared<DualTrackQueue>();
              host.dual_queue = queue;
              host.dual_failed.store(false, std::memory_order_release);
              {
                std::lock_guard<std::mutex> lock(host.dual_error_mutex);
                host.dual_error.clear();
              }
              host.dual_worker = std::thread([&host, queue,
                                              synthesis = std::move(
                                                  synthesis)]() mutable {
                // An exception must not leave this thread.
                try {
                  bool disconnected = false;
                  bool invalid_audio = false;
                  synthesis.next_text = [&host, queue](
                                            std::string* chunk,
                                            std::chrono::milliseconds wait) {
                    if (host.socket.cancelled())
                      return ext::TtsTextInput::kCancelled;
                    return queue->Pull(chunk, wait);
                  };
                  synthesis.on_audio = [&](std::span<const float> chunk) {
                    if (host.socket.cancelled())
                      return false;
                    const std::string bytes = EncodePcm16(chunk);
                    if (!chunk.empty() && bytes.empty()) {
                      invalid_audio = true;
                      return false;
                    }
                    if (!host.SendBinary(bytes)) {
                      disconnected = true;
                      return false;
                    }
                    return true;
                  };
                  const auto check_cancel = [&] {
                    return disconnected || invalid_audio ||
                           host.socket.cancelled();
                  };
                  ext::SynthesisResult result;
                  std::string error;
                  bool ok = false;
                  try {
                    ok = host.service.Synthesize(synthesis, check_cancel,
                                                 &result, &error);
                  } catch (const std::exception& exception) {
                    error = exception.what();
                  }
                  if (!ok) {
                    const bool invalid =
                        invalid_audio || error == kInvalidSynthesisResultError;
                    std::string message = invalid          ? "invalid_audio"
                                          : check_cancel() ? "cancelled"
                                          : error.empty()  ? "generation_failed"
                                                           : error;
                    {
                      std::lock_guard<std::mutex> lock(host.dual_error_mutex);
                      host.dual_error = message;
                    }
                    host.ReportDualFailure(message);
                    host.dual_failed.store(true, std::memory_order_release);
                  } else {
                    host.dual_done.store(true, std::memory_order_release);
                  }
                } catch (...) {
                  try {
                    host.ReportDualFailure("generation_failed");
                  } catch (...) {
                  }
                  host.dual_failed.store(true, std::memory_order_release);
                }
              });
              return GUFO_SPEECH_CALL_OK;
            });
          },
      .dual_track_push =
          [](void* c, const std::uint8_t* text, std::size_t len,
             GufoSpeechBytesFn on_error, void* error_ctx) noexcept {
            return Run(c, on_error, error_ctx, [&](Host& host) {
              if (host.dual_failed.load(std::memory_order_acquire)) {
                host.StopDualTrack();
                return Report(on_error, error_ctx, host.TakeDualError(),
                              GUFO_SPEECH_CALL_FAILED);
              }
              if (!host.dual_queue) {
                return Report(on_error, error_ctx,
                              "dual-track session inactive",
                              GUFO_SPEECH_CALL_FAILED);
              }
              // Text after the speech ended would be dropped.
              if (host.dual_done.load(std::memory_order_acquire) &&
                  View(text, len).find_first_not_of(" \t\r\n") !=
                      std::string_view::npos) {
                host.StopDualTrack();
                return Report(on_error, error_ctx,
                              "speech ended before its text input",
                              GUFO_SPEECH_CALL_FAILED);
              }
              host.dual_queue->Push(View(text, len));
              return GUFO_SPEECH_CALL_OK;
            });
          },
      .dual_track_finish =
          [](void* c, GufoSpeechBytesFn on_error, void* error_ctx) noexcept {
            return Run(c, on_error, error_ctx, [&](Host& host) {
              if (host.dual_queue)
                host.dual_queue->Finish();
              if (host.dual_worker.joinable())
                host.dual_worker.join();
              // Text pushed after the speech ended was never read.
              const bool unread =
                  host.dual_queue &&
                  host.dual_done.load(std::memory_order_acquire) &&
                  host.dual_queue->HoldsText();
              host.dual_queue.reset();
              if (unread) {
                return Report(on_error, error_ctx,
                              "speech ended before its text input",
                              GUFO_SPEECH_CALL_FAILED);
              }
              if (host.dual_failed.load(std::memory_order_acquire)) {
                return Report(on_error, error_ctx, host.TakeDualError(),
                              GUFO_SPEECH_CALL_FAILED);
              }
              return GUFO_SPEECH_CALL_OK;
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
        .supports_text_streaming = service.supports_text_streaming(),
    };
    const auto callbacks = Callbacks(&host);
    const std::unique_ptr<GufoSpeechStream, decltype(&gufo_speech_stream_free)>
        stream(gufo_speech_stream_new(&facts, &callbacks),
               &gufo_speech_stream_free);
    std::uint16_t close = stream ? 0 : 1011;
    std::string raw;
    while (close == 0 && socket.Receive(&raw))
      close = gufo_speech_stream_handle(stream.get(), Data(raw), raw.size());
    host.StopDualTrack();
    host.failure.Rethrow();
    if (close == 1011)
      socket.Close(1011);
  });
}

}  // namespace gufo::server
