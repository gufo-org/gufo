#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <semaphore>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "src/formats/json/cpp/json.hpp"
#include "src/platform/os/net.hpp"
#include "src/serving/api/api_routes.hpp"
#include "src/serving/audio/cpp/asr_service.hpp"
#include "src/serving/audio/cpp/audio_stream.hpp"
#include "src/serving/audio/cpp/tts_service.hpp"
#include "tests/support/websocket_client.hpp"

// How far a client may get ahead of a socket session, and how a session ends
// that is behind.
namespace {
using namespace gufo::server;
namespace json = gufo::json;
namespace net = gufo::net;
using Client = gufo::test::WebSocketClient;

class Server {
public:
  Server(std::shared_ptr<TtsService> tts, std::shared_ptr<AsrService> asr)
      : http("127.0.0.1", 0, nullptr, nullptr, std::move(tts), std::move(asr),
             {}) {
    std::string error;
    if (!http.start(&error))
      std::abort();
    worker_ = std::jthread([this] { http.run(); });
  }
  ~Server() { http.stop(); }
  Server(const Server&) = delete;
  Server& operator=(const Server&) = delete;
  HttpServer http;

private:
  std::jthread worker_;
};

// Its reply lasts until the client cancels it.
class WaitingVoice final : public VoiceConversation {
public:
  bool Configure(const Settings&, std::string*) override { return true; }
  bool AppendAudio(std::span<const float>, std::string*) override {
    return true;
  }
  bool CommitAudio(std::size_t*, std::string*) override { return false; }
  bool ClearAudio(std::string*) override { return true; }
  bool audio_open() const override { return false; }
  bool AddUserText(std::string_view, std::string*) override { return true; }
  bool AddToolOutputs(std::span<const std::string>, std::string*) override {
    return true;
  }
  bool TruncateReply(std::size_t, std::string*) override { return true; }
  bool Respond(const Settings&, const Callbacks& callbacks, Reply* reply,
               std::string*) override {
    if (!callbacks.on_text("Well"))
      return false;
    while (!callbacks.cancelled())
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    reply->cancelled = true;
    return true;
  }
};

// Reads up to an event of `type`; the connection must stay open.
void ReadUntil(Client& client, std::string_view type) {
  while (true) {
    const auto [opcode, payload] = client.Receive();
    assert(opcode != 8);
    if (opcode == 1 && json::parse(payload).member_str("type") == type)
      return;
  }
}

// A client may be 128 messages ahead of a session that waits for its model.
// One more ends the session with 1009, and the client still reads everything
// the server sent, also when it had sent more than the server read.
void MessagesAheadOfTheSession() {
  std::counting_semaphore<> started(0), release(0);
  const auto block = [&] {
    started.release();
    release.acquire();
    return true;
  };
  Server server(
      std::make_shared<TtsService>(TtsServiceOptions{
          .validate_model = false,
          .voices = {"ryan"},
          .runner =
              [&](const auto&, const auto&, auto* result, auto*) {
                result->sample_rate = 24000;
                result->samples = {0.25F};
                return block();
              }}),
      std::make_shared<AsrService>(AsrServiceOptions{
          .validate_model = false,
          .runner = [&](const auto&, const auto&, auto* result, auto*) {
            result->text = "Words.";
            return block();
          }}));
  struct Endpoint {
    std::string_view path;
    // Messages up to a call of the model, and the last event it leads to.
    std::vector<std::string> work;
    std::string_view done;
    // A message that is answered with one event, after all others.
    std::string next, answer;
  };
  const std::string audio = R"({"type":"input_audio_buffer.append","audio":")" +
                            EncodeAudioBase64(std::string(4800, '\1')) + "\"}";
  const std::vector<Endpoint> endpoints = {
      {"/v1/audio/speech/stream",
       {R"({"type":"session.config","response_format":"pcm","voice":"ryan"})",
        R"({"type":"input.text","text":"Hello."})", R"({"type":"input.done"})"},
       "session.done",
       R"({"type":"bogus"})",
       "error"},
      {"/v1/realtime?intent=transcription",
       {audio, R"({"type":"input_audio_buffer.commit"})"},
       "conversation.item.input_audio_transcription.completed",
       R"({"type":"input_audio_buffer.clear"})",
       "input_audio_buffer.cleared"},
  };
  for (const auto& endpoint : endpoints)
    for (const int ahead : {128, 129, 400}) {
      Client client(server.http.port(), endpoint.path);
      for (const auto& message : endpoint.work)
        client.Text(message);
      started.acquire();  // the session has taken all messages so far
      std::string frames;
      for (int i = 0; i < ahead; ++i)
        frames += Client::Frame(endpoint.next);
      client.Send(frames);
      if (ahead == 128) {
        // Answered by the reader of the socket, once it has queued the others.
        client.Send(Client::Frame("ping", 9));
        while (client.Receive().first != 10) {
        }
        release.release();
        ReadUntil(client, endpoint.done);
        for (int i = 0; i < ahead; ++i)
          client.Event(endpoint.answer);
        continue;
      }
      while (true) {
        const auto [opcode, payload] = client.Receive();
        if (opcode == 8) {
          assert(payload == "\x03\xF1");  // 1009
          break;
        }
      }
      release.release();
      // An orderly end, not a reset.
      char byte = 0;
      assert(net::Receive(client.fd, &byte, 1) == 0);
    }
}

// The reader of a spoken conversation does not wait for the model: more
// messages than that wait for a reply to end.
void MessagesDuringAReply() {
  Server server(
      nullptr,
      std::make_shared<AsrService>(AsrServiceOptions{
          .validate_model = false,
          .runner = [](const auto&, const auto&, auto*, auto*) { return true; },
          .voice = [](std::uint32_t,
                      std::string*) -> std::unique_ptr<VoiceConversation> {
            return std::make_unique<WaitingVoice>();
          }}));
  Client client(server.http.port(), "/v1/realtime");
  client.Event("session.created");
  client.Text(
      R"({"type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"input_text","text":"wait"}]}})");
  client.Text(R"({"type":"response.create"})");
  ReadUntil(client, "response.output_audio_transcript.delta");
  constexpr int kMessages = 400;
  for (int sent = 0; sent < kMessages; sent += 50) {
    std::string frames;
    for (int i = 0; i < 50; ++i)
      frames += Client::Frame(R"({"type":"input_audio_buffer.clear"})");
    // The session refuses this at once, after it took all messages before it.
    client.Send(frames + Client::Frame(R"({"type":"_taken"})"));
    ReadUntil(client, "error");
  }
  client.Text(R"({"type":"response.cancel"})");
  for (int cleared = 0; cleared < kMessages;) {
    const auto [opcode, payload] = client.Receive();
    assert(opcode == 1);
    const auto type = json::parse(payload).member_str("type");
    assert(type != "error");
    cleared += type == "input_audio_buffer.cleared";
  }
}

}  // namespace

int main() {
  MessagesAheadOfTheSession();
  MessagesDuringAReply();
}
