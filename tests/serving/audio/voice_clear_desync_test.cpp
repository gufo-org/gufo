// GF0019: the voice WebSocket session must keep its recorded copy of the
// open user turn in step with the provider's VoiceConversation turn.
//
// Oracle contract (the fixed text hashed into contract_sha256): the session
// driver keeps turn_pcm_/committed_pcm_ as the recorded mirror of the
// provider turn, and the transcript of a committed user item reads
// committed_pcm_ (src/serving/audio/voice_websocket.cpp, comment 757-759).
// Per src/ext/asr.hpp every VoiceConversation transition is bool with a
// std::string* error channel; false with an error means the transition did
// not happen: a failed commit keeps the turn open with its audio
// (voice_websocket.cpp 402-408) and the Rust protocol keeps state.turn_samples
// and sends no input_audio_buffer.cleared when host.clear_audio fails
// (src/protocol/realtime_voice/session.rs 1029-1035, 435-454). Therefore a
// ClearAudio that returns false with an error must leave the session's
// recorded turn audio intact, and the transcript of the next committed turn
// must cover exactly the audio of the whole committed turn:
// TranscriptionRequest.wav is empty and request.pcm16k equals the
// 24 kHz -> 16 kHz resample (output frames = ceil(in*16000/24000)) of the
// concatenation of every span accepted since the last SUCCESSFUL ClearAudio
// or CommitAudio. A successful clear drops the recorded audio. Sign-coded
// fixtures (raw PCM16 -12000 prefix, +12000 suffix) pin prefix
// presence/absence and the exact stream length.
//
// The oracle model is computed here, not from the driver's buffers: each
// case states the spans the fake conversation accepted and where clears
// succeeded; the expected 16 kHz stream length and sign content follow.
// Cases:
//   control-noclear  append low -> append high -> commit: the transcript
//                    covers both spans. Passes on a healthy driver.
//   control-clear    append low -> clear OK -> append high -> commit: a
//                    successful clear drops the prefix. Passes on a healthy
//                    driver.
//   boundary-resync  failed clears followed by a successful clear: the
//                    transcript covers only the audio after that clear.
//   defect           append low -> ClearAudio returns false with an error
//                    (the turn stays open with its audio) -> append high ->
//                    commit: the conversation commits the whole turn, so the
//                    transcript input must still contain the low prefix.

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "src/formats/json/cpp/json.hpp"
#include "src/platform/os/net.hpp"
#include "src/serving/api/api_routes.hpp"
#include "src/serving/audio/asr_service.hpp"
#include "src/serving/audio/audio_stream.hpp"

namespace {
namespace net = gufo::net;
namespace json = gufo::json;
using namespace gufo::server;

constexpr char kCaseId[] = "GF0019";
constexpr char kContractSha256[] =
    "8e47f4f1d88dec94afcd8ba11047a0f706a2e83415ea7b2abb8d7debf9a25b94";

// Raw little-endian PCM16 amplitudes that DecodePcm16 maps to about +/-0.366.
constexpr std::int16_t kLowRaw = -12000;
constexpr std::int16_t kHighRaw = 12000;

std::string PcmRaw(std::size_t samples, std::int16_t value) {
  std::string bytes(samples * 2, '\0');
  const auto bits =
      static_cast<unsigned int>(static_cast<std::uint16_t>(value));
  for (std::size_t i = 0; i < samples; ++i) {
    bytes[2 * i] = static_cast<char>(bits & 255);
    bytes[2 * i + 1] = static_cast<char>((bits >> 8) & 255);
  }
  return bytes;
}

// Independent model of the 24 kHz -> 16 kHz frame count.
std::size_t Resampled16k(std::size_t in_samples) {
  return (in_samples * 16000 + 24000 - 1) / 24000;
}

class Client {
public:
  explicit Client(int port) {
    fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd_ < 0 || !net::SetSocketTimeouts(fd_, 3'000))
      return;
    sockaddr_in address{.sin_family = AF_INET, .sin_port = htons(port)};
    if (::inet_pton(AF_INET, "127.0.0.1", &address.sin_addr) != 1 ||
        ::connect(fd_, reinterpret_cast<sockaddr*>(&address),
                  sizeof(address)) != 0)
      return;
    ok_ = SendAll(
        "GET /v1/realtime HTTP/1.1\r\nHost: localhost\r\n"
        "Upgrade: websocket\r\nConnection: Upgrade\r\n"
        "Sec-WebSocket-Version: 13\r\n"
        "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n");
    while (ok_ && !headers_.ends_with("\r\n\r\n")) {
      char c;
      ok_ = RecvExact(&c, 1);
      headers_ += c;
    }
    ok_ = ok_ && headers_.starts_with("HTTP/1.1 101");
  }
  ~Client() {
    if (fd_ >= 0) {
      ::shutdown(fd_, SHUT_RDWR);
      net::CloseSocket(fd_);
    }
  }
  bool ok() const { return ok_; }

  bool Text(std::string_view payload) {
    std::string frame(1, static_cast<char>(128 | 1));
    if (payload.size() < 126)
      frame += static_cast<char>(128 | payload.size());
    else {
      frame += static_cast<char>(128 | 126);
      frame += static_cast<char>(payload.size() >> 8);
      frame += static_cast<char>(payload.size() & 255);
    }
    frame += "abcd";
    for (std::size_t i = 0; i < payload.size(); ++i)
      frame += static_cast<char>(payload[i] ^ "abcd"[i % 4]);
    return SendAll(frame);
  }

  bool Next(json::Value* event) {
    std::array<unsigned char, 2> head{};
    if (!RecvExact(reinterpret_cast<char*>(head.data()), 2))
      return false;
    if (!(head[0] & 128) || (head[1] & 128))
      return false;
    std::size_t size = head[1] & 127;
    if (size >= 126) {
      const int count = size == 126 ? 2 : 8;
      size = 0;
      for (int i = 0; i < count; ++i) {
        unsigned char byte;
        if (!RecvExact(reinterpret_cast<char*>(&byte), 1))
          return false;
        size = size * 256 + byte;
      }
    }
    std::string payload(size, '\0');
    if (!RecvExact(payload.data(), size))
      return false;
    if (head[0] % 16 != 1)
      return false;  // A close or binary frame ends the session's texts.
    *event = json::parse(payload);
    return true;
  }

  // Reads text events until one has `type`; skipped types are recorded.
  bool WaitFor(std::string_view type, json::Value* event,
               std::vector<std::string>* seen) {
    while (Next(event)) {
      const auto got = event->member_str("type");
      if (got == type)
        return true;
      seen->push_back(got);
    }
    return false;
  }

private:
  bool SendAll(std::string_view bytes) {
    while (!bytes.empty()) {
      const auto count = static_cast<ssize_t>(
          net::SendNoSignal(fd_, bytes.data(), bytes.size()));
      if (count <= 0)
        return false;
      bytes.remove_prefix(static_cast<std::size_t>(count));
    }
    return true;
  }
  bool RecvExact(char* bytes, std::size_t size) {
    while (size) {
      const auto count = ::recv(fd_, bytes, size, 0);
      if (count <= 0)
        return false;
      bytes += count;
      size -= static_cast<std::size_t>(count);
    }
    return true;
  }

  int fd_{-1};
  bool ok_{false};
  std::string headers_;
};

// The provider side: a VoiceConversation whose ClearAudio fails while
// scripted, honouring the extension contract that a transition returning
// false with an error did not happen (its turn and audio remain).
class ScriptedVoice final : public VoiceConversation {
public:
  ScriptedVoice(std::vector<std::string>* calls, std::mutex* calls_mutex,
                std::deque<std::string> clear_outcomes)
      : calls_(calls),
        calls_mutex_(calls_mutex),
        clear_outcomes_(std::move(clear_outcomes)) {}

  bool Configure(const Settings&, std::string*) override { return true; }
  bool AppendAudio(std::span<const float> samples, std::string*) override {
    const std::lock_guard lock(mutex_);
    turn_samples_ += samples.size();
    Record("append " + std::to_string(samples.size()));
    return true;
  }
  bool CommitAudio(std::size_t* samples, std::string*) override {
    const std::lock_guard lock(mutex_);
    *samples = turn_samples_;
    committed_ = turn_samples_;
    turn_samples_ = 0;
    Record("commit " + std::to_string(*samples));
    return *samples > 0;
  }
  bool ClearAudio(std::string* error) override {
    const std::lock_guard lock(mutex_);
    std::string outcome = "ok";
    if (!clear_outcomes_.empty()) {
      outcome = clear_outcomes_.front();
      clear_outcomes_.pop_front();
    }
    Record("clear " + outcome);
    if (outcome == "fail") {
      // The documented failure channel: the turn keeps its audio.
      *error = "busy";
      return false;
    }
    turn_samples_ = 0;
    return true;
  }
  bool audio_open() const override {
    const std::lock_guard lock(mutex_);
    return turn_samples_ > 0;
  }
  bool AddUserText(std::string_view, std::string*) override { return true; }
  bool AddToolOutputs(std::span<const std::string>, std::string*) override {
    return true;
  }
  bool Respond(const Settings&, const Callbacks&, Reply* reply,
               std::string*) override {
    *reply = {};
    reply->text = "Hi";
    return true;
  }
  bool TruncateReply(std::size_t, std::string*) override { return true; }

private:
  void Record(std::string call) const {
    const std::lock_guard lock(*calls_mutex_);
    calls_->push_back(std::move(call));
  }

  std::vector<std::string>* calls_;
  std::mutex* calls_mutex_;
  std::deque<std::string> clear_outcomes_;
  mutable std::mutex mutex_;
  std::size_t turn_samples_{0};
  std::size_t committed_{0};
};

struct CapturedRequest {
  std::vector<float> pcm;
  bool wav_empty{false};
  bool has_language{false};
  std::string language;
};

struct Harness {
  std::mutex mutex;
  std::vector<CapturedRequest> requests;
  std::mutex voice_mutex;
  std::vector<std::string> voice_calls;
};

// The audio the transcript input must cover: samples of each sign since the
// last successful clear or commit, plus the whole turn the conversation
// commits (the premise the transcript must agree with).
struct Expectation {
  std::size_t low_in{0};
  std::size_t high_in{0};
  std::size_t conversation_committed{0};
};

struct CaseResult {
  std::string name;
  std::string transcript;
  std::size_t conversation_committed{0};
  std::size_t frames{0};
  std::size_t low{0};
  std::size_t high{0};
  std::vector<std::string> problems;
};

// One realtime session driven by `actions`.
CaseResult RunCase(const std::string& name,
                   const std::deque<std::string>& clear_outcomes,
                   const std::vector<std::string>& actions,
                   const Expectation& expect) {
  CaseResult result;
  result.name = name;
  Harness harness;
  auto asr = std::make_shared<AsrService>(AsrServiceOptions{
      .validate_model = false,
      .model_id = "voice",
      .runner =
          [&harness](const gufo::ext::TranscriptionRequest& request,
                     const auto&, gufo::ext::TranscriptionResult* out,
                     std::string*) {
            CapturedRequest capture;
            capture.wav_empty = request.wav.empty();
            capture.pcm.assign(request.pcm16k.begin(), request.pcm16k.end());
            capture.has_language = request.language.has_value();
            capture.language = request.language.value_or("");
            const std::lock_guard lock(harness.mutex);
            harness.requests.push_back(std::move(capture));
            out->text = "captured";
            out->chunks = 1;
            return true;
          },
      .voice =
          [&harness, clear_outcomes](std::uint32_t rate, std::string*) {
            if (rate != 24000)
              return std::unique_ptr<VoiceConversation>();
            return std::unique_ptr<VoiceConversation>(new ScriptedVoice(
                &harness.voice_calls, &harness.voice_mutex, clear_outcomes));
          }});
  if (!asr->ready() || !asr->supports_voice()) {
    result.problems.push_back("asr service is not voice-ready: " +
                              asr->initialization_error());
    return result;
  }
  HttpServer server("127.0.0.1", 0, nullptr, nullptr, nullptr, asr, {});
  std::string error;
  if (!server.start(&error)) {
    result.problems.push_back("server start failed: " + error);
    return result;
  }
  std::jthread worker([&] { server.run(); });

  const auto describe = [&](const std::vector<std::string>& seen) {
    std::string text;
    for (const auto& type : seen)
      text += " " + type;
    return text;
  };

  std::vector<std::string> seen;
  {
    Client client(server.port());
    if (!client.ok()) {
      result.problems.push_back("websocket upgrade failed");
    } else {
      json::Value event;
      bool alive = client.WaitFor("session.created", &event, &seen);
      for (const auto& action : actions) {
        if (!alive)
          break;
        if (action == "update") {
          alive = client.Text(
              R"json({"type":"session.update","session":{"audio":{"input":{)json"
              R"json("transcription":{"model":"voice","language":"en"}}}}})json");
          if (alive)
            alive = client.WaitFor("session.updated", &event, &seen);
          if (!alive)
            result.problems.push_back("no session.updated");
        } else if (action.rfind("append ", 0) == 0) {
          // "append <samples> <low|high>"
          const std::size_t space = action.find(' ', 7);
          const auto samples = std::stoull(action.substr(7, space - 7));
          const bool low = action.substr(space + 1) == "low";
          json::Value message = json::Value::object();
          message["type"] = "input_audio_buffer.append";
          message["audio"] =
              EncodeAudioBase64(PcmRaw(samples, low ? kLowRaw : kHighRaw));
          alive = client.Text(message.dump());
        } else if (action == "clear-fail") {
          alive = client.Text(R"({"type":"input_audio_buffer.clear"})");
          json::Value error_event;
          if (alive)
            alive = client.WaitFor("error", &error_event, &seen);
          if (!alive) {
            result.problems.push_back("failed clear produced no error event");
          } else if (const auto message =
                         error_event["error"].member_str("message");
                     message != "busy") {
            result.problems.push_back("failed clear error message is " +
                                      message);
          }
        } else if (action == "clear-ok") {
          alive = client.Text(R"({"type":"input_audio_buffer.clear"})");
          if (alive)
            alive = client.WaitFor("input_audio_buffer.cleared", &event, &seen);
          if (!alive)
            result.problems.push_back(
                "successful clear produced no cleared event");
        } else if (action == "commit") {
          alive = client.Text(R"({"type":"input_audio_buffer.commit"})");
          json::Value committed;
          if (alive)
            alive = client.WaitFor("input_audio_buffer.committed", &committed,
                                   &seen);
          if (alive)
            alive = client.WaitFor("conversation.item.created", &event, &seen);
          if (alive)
            alive = client.WaitFor(
                "conversation.item.input_audio_transcription.completed", &event,
                &seen);
          if (!alive) {
            result.problems.push_back(
                "the committed turn never reached a "
                "completed transcript; events seen:" +
                describe(seen));
          } else {
            result.transcript = event.member_str("transcript");
            if (event.member_str("item_id") != committed.member_str("item_id"))
              result.problems.push_back(
                  "the transcript item is not the committed item");
          }
        } else {
          result.problems.push_back("unknown action " + action);
          alive = false;
        }
      }
    }
  }
  server.stop();
  worker.join();

  {
    const std::lock_guard lock(harness.mutex);
    if (harness.requests.size() == 1) {
      const auto& capture = harness.requests.front();
      result.frames = capture.pcm.size();
      for (const float sample : capture.pcm) {
        if (sample < -0.2F)
          ++result.low;
        else if (sample > 0.2F)
          ++result.high;
      }
      if (!capture.wav_empty)
        result.problems.push_back(
            "the transcription request carried a "
            "WAV source as well");
      if (!capture.has_language || capture.language != "en")
        result.problems.push_back("the transcription language is not en");
    } else {
      result.problems.push_back("the runner saw " +
                                std::to_string(harness.requests.size()) +
                                " transcription requests");
    }
  }
  {
    const std::lock_guard lock(harness.voice_mutex);
    for (const auto& call : harness.voice_calls)
      if (call.rfind("commit ", 0) == 0)
        result.conversation_committed = std::stoull(call.substr(7));
  }

  // The independent oracle.
  if (result.frames != Resampled16k(expect.low_in + expect.high_in))
    result.problems.push_back(
        "the transcript input holds " + std::to_string(result.frames) +
        " frames; the model of the turn requires " +
        std::to_string(Resampled16k(expect.low_in + expect.high_in)));
  if (expect.low_in > 0) {
    if (result.low + 96 < Resampled16k(expect.low_in))
      result.problems.push_back(
          "the transcript input lost the pre-failure prefix: " +
          std::to_string(result.low) + " low frames, the model requires at " +
          "least " + std::to_string(Resampled16k(expect.low_in) - 96));
  } else if (result.low != 0) {
    result.problems.push_back("audio dropped by a successful clear survived: " +
                              std::to_string(result.low) + " low frames");
  }
  if (result.high + 96 < Resampled16k(expect.high_in))
    result.problems.push_back(
        "the transcript input lost the post-clear "
        "audio: " +
        std::to_string(result.high) +
        " high frames, the model requires at least " +
        std::to_string(Resampled16k(expect.high_in) - 96));
  if (result.conversation_committed != expect.conversation_committed)
    result.problems.push_back("the conversation committed " +
                              std::to_string(result.conversation_committed) +
                              " samples, expected " +
                              std::to_string(expect.conversation_committed));
  if (result.transcript != "captured")
    result.problems.push_back(
        "the completed transcript is not the runner's "
        "text");
  return result;
}

struct Spec {
  const char* name;
  std::deque<std::string> clears;
  std::vector<std::string> actions;
  Expectation expect;
};

const std::vector<Spec>& Specs() {
  static const std::vector<Spec> specs = {
      {"control-noclear",
       {},
       {"update", "append 3200 low", "append 1600 high", "commit"},
       {3200, 1600, 4800}},
      {"control-clear",
       {"ok"},
       {"update", "append 3200 low", "clear-ok", "append 2560 high", "commit"},
       {0, 2560, 2560}},
      {"boundary-resync",
       {"fail", "ok"},
       {"update", "append 3200 low", "clear-fail", "append 1600 high",
        "clear-ok", "append 2560 high", "commit"},
       {0, 2560, 2560}},
      {"defect",
       {"fail"},
       {"update", "append 3200 low", "clear-fail", "append 1600 high",
        "commit"},
       {3200, 1600, 4800}},
  };
  return specs;
}

}  // namespace

int main(int argc, char** argv) {
  std::string only;
  if (argc > 1) {
    if (std::string_view(argv[1]) == "--case" && argc > 2)
      only = argv[2];
    else {
      std::fprintf(stderr, "usage: %s [--case NAME]\n", argv[0]);
      return 2;
    }
  }

  bool pass = true;
  std::size_t selected = 0;
  for (const auto& spec : Specs()) {
    if (!only.empty() && only != spec.name)
      continue;
    ++selected;
    const auto result =
        RunCase(spec.name, spec.clears, spec.actions, spec.expect);
    const bool case_pass = result.problems.empty();
    pass = pass && case_pass;
    std::printf(
        "GF0019 case=%s RESULT=%s frames=%zu low=%zu high=%zu "
        "conversation_committed=%zu transcript=%s\n",
        spec.name, case_pass ? "pass" : "fail", result.frames, result.low,
        result.high, result.conversation_committed, result.transcript.c_str());
    for (const auto& problem : result.problems)
      std::printf("GF0019 case=%s problem=%s\n", spec.name, problem.c_str());
  }
  if (selected == 0) {
    std::fprintf(stderr, "no case named %s\n", only.c_str());
    return 2;
  }

  json::Value check = json::Value::object();
  check["case_id"] = std::string(kCaseId);
  check["status"] = std::string(pass ? "pass" : "fail");
  check["contract_sha256"] = std::string(kContractSha256);
  check["executed"] = true;
  std::printf("GUFO_CHECK %s\n", check.dump().c_str());
  std::fflush(stdout);
  return pass ? 0 : 1;
}
