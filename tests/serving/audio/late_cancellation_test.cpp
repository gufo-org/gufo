// A runner that keeps the cancellation check of a call: once the call is over
// its copy answers "cancelled" and no longer reaches the caller's check.
#undef NDEBUG
#include <atomic>
#include <cassert>
#include <cstddef>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "src/serving/audio/cpp/asr_service.hpp"
#include "src/serving/audio/cpp/tts_service.hpp"
#include "tests/serving/api/route_answer.hpp"

namespace {
using namespace gufo;
using Check = std::function<bool()>;

/// A caller whose check must not run after its call.
struct Caller {
  std::atomic<bool> cancelled{false};
  std::atomic<bool> gone{false};
  std::atomic<int> late{0};

  Check check() {
    return [this] {
      late += gone;
      return cancelled.load();
    };
  }
};

/// Polls a copy of the check on its own thread, during the call and after it.
class Keeper {
public:
  void Keep(const Check& check) {
    assert(check && !check());
    kept_ = check;
    poller_ = std::jthread([this, check](const std::stop_token& stop) {
      while (!stop.stop_requested()) {
        check();
        ++polls_;
      }
    });
    Polled();
  }
  void Polled() const {
    for (const int before = polls_; polls_ < before + 100;)
      std::this_thread::yield();
  }
  bool Cancelled() const { return kept_(); }
  /// The call that lent the check to the runner is over.
  void Ended(Caller& caller) {
    caller.gone = true;
    Polled();
    poller_ = {};
    assert(kept_() && caller.late == 0);
  }

private:
  Check kept_;
  std::atomic<int> polls_{0};
  std::jthread poller_;
};

class Live final : public server::LiveTranscription {
public:
  bool Push(std::span<const float> /*samples*/, const Text& /*on_text*/,
            std::string* /*error*/) override {
    return true;
  }
  bool Finish(const Text& /*on_text*/, std::string* /*error*/) override {
    return true;
  }
  const std::string& text() const override { return text_; }

private:
  std::string text_;
};

class Conversation final : public server::VoiceConversation {
public:
  explicit Conversation(Keeper& keeper) : keeper_(keeper) {}
  bool Configure(const Settings& /*settings*/,
                 std::string* /*error*/) override {
    return true;
  }
  bool AppendAudio(std::span<const float> /*samples*/,
                   std::string* /*error*/) override {
    return true;
  }
  bool CommitAudio(std::size_t* /*samples*/, std::string* /*error*/) override {
    return true;
  }
  bool ClearAudio(std::string* /*error*/) override { return true; }
  bool audio_open() const override { return false; }
  bool AddUserText(std::string_view /*text*/, std::string* /*error*/) override {
    return true;
  }
  bool AddToolOutputs(std::span<const std::string> /*outputs*/,
                      std::string* /*error*/) override {
    return true;
  }
  bool Respond(const Settings& /*settings*/, const Callbacks& callbacks,
               Reply* /*reply*/, std::string* /*error*/) override {
    keeper_.Keep(callbacks.cancelled);
    return true;
  }
  bool TruncateReply(std::size_t /*samples*/, std::string* /*error*/) override {
    return true;
  }

private:
  Keeper& keeper_;
};

void Speech() {
  Keeper keeper;
  server::TtsService service(server::TtsServiceOptions{
      .validate_model = false,
      .variant = ext::TtsVariant::kCustomVoice,
      .voices = {"vivian"},
      .runner = [&](const auto&, const auto& cancelled, auto* result, auto*) {
        keeper.Keep(cancelled);
        *result = {.sample_rate = 24000, .code_groups = 16, .samples = {0.5F}};
        return true;
      }});
  Caller caller;
  server::HttpRequest request;
  request.method = "POST";
  request.path = "/v1/audio/speech";
  request.headers = {{"content-type", "application/json"}};
  request.body = R"({"model":")" + service.model_id() +
                 R"(","input":"hi","voice":"vivian"})";
  request.is_cancelled = caller.check();
  const auto reply = test::HandleAudioTtsApiRequest(request, service);
  assert(reply.status == 200);
  keeper.Ended(caller);
}

/// Four silent samples at 16 kHz.
std::string Wav() {
  using namespace std::string_literals;
  return "RIFF\x2c\0\0\0WAVEfmt \x10\0\0\0\1\0\1\0\x80\x3e\0\0"s
         "\0\x7d\0\0\2\0\x10\0data\x08\0\0\0\0\0\0\0\0\0\0\0"s;
}

void Transcription() {
  Keeper keeper;
  bool lent = true;
  server::AsrService service(server::AsrServiceOptions{
      .validate_model = false,
      .runner = [&](const auto&, const auto& cancelled, auto*, auto*) {
        lent = static_cast<bool>(cancelled);
        if (lent)
          keeper.Keep(cancelled);
        return true;
      }});
  Caller caller;
  ext::TranscriptionResult result;
  std::string error;
  assert(service.Transcribe({}, caller.check(), &result, &error));
  keeper.Ended(caller);

  // The route lends the check of its request.
  Caller client;
  server::HttpRequest request;
  request.method = "POST";
  request.path = "/v1/audio/transcriptions";
  request.headers = {{"content-type", "multipart/form-data; boundary=b"}};
  request.body =
      "--b\r\nContent-Disposition: form-data; name=\"file\"\r\n\r\n" + Wav() +
      "\r\n--b--\r\n";
  request.is_cancelled = client.check();
  assert(test::HandleAudioAsrApiRequest(request, service).status == 200);
  keeper.Ended(client);
  // A caller without a check lends none.
  assert(service.Transcribe({}, {}, &result, &error) && !lent);
}

void Sessions() {
  Keeper live_keeper;
  Keeper voice_keeper;
  server::AsrService service(server::AsrServiceOptions{
      .validate_model = false,
      .runner = [](const auto&, const auto&, auto*, auto*) { return true; },
      .live =
          [&](const ext::LiveTranscriptionOptions& options, std::string*) {
            live_keeper.Keep(options.is_cancelled);
            return std::make_unique<Live>();
          },
      .voice =
          [&](std::uint32_t, std::string*) {
            return std::make_unique<Conversation>(voice_keeper);
          }});
  std::string error;
  Caller listener;
  auto live = service.CreateLiveTranscription(
      {.is_cancelled = listener.check()}, &error);
  // The stream's check stays the caller's between its calls.
  assert(live && live->Push({}, {}, &error));
  assert(!live_keeper.Cancelled());
  listener.cancelled = true;
  assert(live_keeper.Cancelled());
  live.reset();
  live_keeper.Ended(listener);

  Caller speaker;
  auto voice = service.CreateVoiceConversation(24000, &error);
  server::VoiceConversation::Reply reply;
  assert(voice && voice->Respond({},
                                 {.on_reasoning = {},
                                  .on_text = {},
                                  .on_audio = {},
                                  .cancelled = speaker.check()},
                                 &reply, &error));
  voice_keeper.Ended(speaker);
}
}  // namespace

int main() {
  Speech();
  Transcription();
  Sessions();
}
