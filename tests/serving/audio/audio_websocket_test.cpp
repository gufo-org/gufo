#include <gufo/speech_stream.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <initializer_list>
#include <map>
#include <memory>
#include <mutex>
#include <numbers>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "src/formats/json/cpp/json.hpp"
#include "src/platform/os/net.hpp"
#include "src/serving/api/api_routes.hpp"
#include "src/serving/api/websocket_upgrade.hpp"
#include "src/serving/audio/cpp/asr_service.hpp"
#include "src/serving/audio/cpp/audio_buffer.hpp"
#include "src/serving/audio/cpp/audio_stream.hpp"
#include "src/serving/audio/cpp/realtime_audio.hpp"
#include "src/serving/audio/cpp/tts_service.hpp"
#include "src/serving/audio/cpp/voice_activity.hpp"

namespace {
namespace net = gufo::net;
using namespace gufo::server;
namespace json = gufo::json;

class Client {
public:
  Client(int port, std::string_view path, std::string first = {},
         std::string_view key = "dGhlIHNhbXBsZSBub25jZQ==",
         std::string_view authorization = "", std::string_view extra = {}) {
    fd = net::CreateStreamSocket(AF_INET);
    assert(fd != net::kInvalidSocket);
    assert(net::SetSocketTimeouts(fd, 3'000));
    sockaddr_in address{.sin_family = AF_INET, .sin_port = htons(port)};
    assert(::inet_pton(AF_INET, "127.0.0.1", &address.sin_addr) == 1);
    assert(::connect(fd, reinterpret_cast<sockaddr*>(&address),
                     sizeof(address)) == 0);
    Send("GET " + std::string(path) +
         " HTTP/1.1\r\nHost: localhost\r\nUpgrade: other,\twebsocket\r\n"
         "Connection: keep-alive,\tUpgrade\r\nSec-WebSocket-Version: "
         "13\r\nSec-WebSocket-Key: " +
         std::string(key) + "\r\n" +
         (authorization.empty()
              ? std::string()
              : "Authorization: " + std::string(authorization) + "\r\n") +
         std::string(extra) + "\r\n" + first);
    while (!headers.ends_with("\r\n\r\n")) {
      char c;
      Read(&c, 1);
      headers += c;
    }
  }
  ~Client() {
    net::ShutdownSocket(fd, net::ShutdownHow::kReadWrite);
    net::CloseSocket(fd);
  }
  void Send(std::string_view bytes) {
    while (!bytes.empty()) {
      const auto count = net::SendNoSignal(fd, bytes.data(), bytes.size());
      assert(count > 0);
      bytes.remove_prefix(static_cast<std::size_t>(count));
    }
  }
  static std::string Frame(std::string_view payload, unsigned opcode = 1,
                           bool final = true, bool masked = true) {
    std::string frame(1, static_cast<char>((final ? 128 : 0) | opcode));
    const unsigned mask = masked ? 128 : 0;
    if (payload.size() < 126)
      frame += static_cast<char>(mask | payload.size());
    else if (payload.size() <= 65535) {
      frame += static_cast<char>(mask | 126);
      frame += static_cast<char>(payload.size() >> 8);
      frame += static_cast<char>(payload.size() & 255);
    } else {
      frame += static_cast<char>(mask | 127);
      for (int shift = 56; shift >= 0; shift -= 8)
        frame += static_cast<char>((payload.size() >> shift) & 255);
    }
    if (masked)
      frame += "abcd";
    for (std::size_t i = 0; i < payload.size(); ++i)
      frame += static_cast<char>(payload[i] ^ (masked ? "abcd"[i % 4] : 0));
    return frame;
  }
  void Text(std::string_view text) { Send(Frame(text)); }
  std::pair<unsigned, std::string> Receive() {
    std::array<unsigned char, 2> head{};
    Read(reinterpret_cast<char*>(head.data()), 2);
    assert((head[0] & 128) && !(head[1] & 128));
    std::size_t size = head[1] & 127;
    if (size >= 126) {
      const int count = size == 126 ? 2 : 8;
      size = 0;
      for (int i = 0; i < count; ++i) {
        unsigned char byte;
        Read(reinterpret_cast<char*>(&byte), 1);
        size = size * 256 + byte;
      }
    }
    assert(size < (4U << 20));
    std::string payload(size, '\0');
    Read(payload.data(), payload.size());
    return {head[0] & 15, std::move(payload)};
  }
  std::string Next() {
    auto [opcode, payload] = Receive();
    assert(opcode == 1);
    return json::parse(payload).member_str("type");
  }
  json::Value Event(std::string_view type) {
    auto [opcode, payload] = Receive();
    assert(opcode == 1);
    auto event = json::parse(payload);
    if (event.member_str("type") != type)
      std::fprintf(stderr, "expected %s, got %s\n", std::string(type).c_str(),
                   payload.c_str());
    assert(event.member_str("type") == type);
    return event;
  }
  net::Socket fd;
  std::string headers;

private:
  void Read(char* bytes, std::size_t size) {
    while (size) {
      const auto count = net::Receive(fd, bytes, size);
      assert(count > 0);
      bytes += count;
      size -= static_cast<std::size_t>(count);
    }
  }
};

// The raw response to a JSON POST.
std::string HttpPost(int port, std::string_view path, std::string_view body) {
  const net::Socket fd = net::CreateStreamSocket(AF_INET);
  assert(fd != net::kInvalidSocket && net::SetSocketTimeouts(fd, 3'000));
  sockaddr_in address{.sin_family = AF_INET, .sin_port = htons(port)};
  assert(::inet_pton(AF_INET, "127.0.0.1", &address.sin_addr) == 1);
  assert(::connect(fd, reinterpret_cast<sockaddr*>(&address),
                   sizeof(address)) == 0);
  const std::string request =
      "POST " + std::string(path) +
      " HTTP/1.1\r\nHost: localhost\r\n"
      "Content-Type: application/json\r\nContent-Length: " +
      std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" +
      std::string(body);
  assert(net::SendNoSignal(fd, request.data(), request.size()) ==
         static_cast<std::intptr_t>(request.size()));
  std::string response;
  char buffer[4096];
  for (std::intptr_t n; (n = net::Receive(fd, buffer, sizeof(buffer))) > 0;)
    response.append(buffer, std::size_t(n));
  net::CloseSocket(fd);
  return response;
}

// The raw response to a plain GET.
std::string HttpGet(int port, std::string_view path) {
  const net::Socket fd = net::CreateStreamSocket(AF_INET);
  assert(fd != net::kInvalidSocket && net::SetSocketTimeouts(fd, 3'000));
  sockaddr_in address{.sin_family = AF_INET, .sin_port = htons(port)};
  assert(::inet_pton(AF_INET, "127.0.0.1", &address.sin_addr) == 1);
  assert(::connect(fd, reinterpret_cast<sockaddr*>(&address),
                   sizeof(address)) == 0);
  const std::string request = "GET " + std::string(path) +
                              " HTTP/1.1\r\nHost: localhost\r\nConnection: "
                              "close\r\n\r\n";
  assert(net::SendNoSignal(fd, request.data(), request.size()) ==
         static_cast<std::intptr_t>(request.size()));
  std::string response;
  char buffer[4096];
  for (std::intptr_t n; (n = net::Receive(fd, buffer, sizeof(buffer))) > 0;)
    response.append(buffer, std::size_t(n));
  net::CloseSocket(fd);
  return response;
}
// Text of every pushed piece of nonzero audio; the transcript of a stream is
// its pieces' text.
class FakeLive final : public LiveTranscription {
public:
  bool Push(std::span<const float> samples, const Text& on_text,
            std::string*) override {
    assert(!samples.empty());
    text_ += "a";
    return on_text("a");
  }
  bool Finish(const Text& on_text, std::string*) override {
    text_ += ".";
    return on_text(".");
  }
  const std::string& text() const override { return text_; }

private:
  std::string text_;
};
// Replies "Hi" with three samples of speech; "call" asks for a tool and
// "wait" runs until cancelled.
// With `deleted`, it lists voices and deletes turns, counting them there;
// without, it keeps the interface's defaults.
class FakeVoice final : public VoiceConversation {
public:
  explicit FakeVoice(std::atomic<int>* deleted = nullptr) : deleted_(deleted) {}
  bool Configure(const Settings& settings, std::string*) override {
    settings_ = settings;
    return true;
  }
  bool AppendAudio(std::span<const float> samples, std::string*) override {
    audio_ += samples.size();
    return true;
  }
  bool CommitAudio(std::size_t* samples, std::string*) override {
    *samples = audio_;
    audio_ = 0;
    last_ = "audio";
    return *samples > 0;
  }
  bool ClearAudio(std::string*) override {
    audio_ = 0;
    return true;
  }
  bool audio_open() const override { return audio_ > 0; }
  bool TruncateReply(std::size_t samples, std::string*) override {
    truncated = samples;
    return true;
  }
  std::size_t truncated{0};
  std::vector<std::string> voices() const override {
    if (!deleted_)
      return {};
    return {"female", "male"};
  }
  bool supports_response_options() const override { return deleted_; }
  bool DeleteUserTurn(std::string* error) override {
    if (!deleted_)
      return VoiceConversation::DeleteUserTurn(error);
    ++*deleted_;
    return true;
  }
  bool AddUserText(std::string_view text, std::string*) override {
    last_ = text;
    return true;
  }
  bool AddToolOutputs(std::span<const std::string> outputs,
                      std::string*) override {
    assert(outputs.size() == 1 && outputs[0] == "{\"ok\":true}");
    last_ = "tool";
    return true;
  }
  bool Respond(const Settings& settings, const Callbacks& callbacks,
               Reply* reply, std::string*) override {
    *reply = {};
    if (last_ == "call") {
      assert(settings_.tools.size() == 1 &&
             settings_.tools[0] ==
                 R"({"name":"set_volume","parameters":{"type":"object"}})");
      reply->calls.push_back({"set_volume", "{\"volume\":30}"});
      return true;
    }
    if (last_ == "wait") {
      const auto deadline =
          std::chrono::steady_clock::now() + std::chrono::seconds(2);
      while (!callbacks.cancelled() &&
             std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
      reply->cancelled = callbacks.cancelled();
      return true;
    }
    assert(!deleted_ || settings.voice == "female");
    const std::vector<float> speech{-.5F, 0, .5F};
    reply->text = "Hi";
    reply->audio_samples = speech.size();
    return callbacks.on_text("Hi") &&
           (!settings.audio_output || callbacks.on_audio(speech));
  }

private:
  std::atomic<int>* deleted_;
  Settings settings_;
  std::size_t audio_{0};
  std::string last_;
};

// Routes a test adds get a reference to the server's text backend, so those
// servers need one, though the routes never use it.
class UnusedBackend final : public TextGenerationBackend {
public:
  using TextGenerationBackend::chat;
  using TextGenerationBackend::complete;
  std::string model_id() const override { return "unused"; }
  bool ready() const override { return false; }
  Result complete(std::string_view, std::size_t,
                  const gufo::sampling::SamplingConfig&,
                  const CancellationCheck&, const TokenCallback&,
                  std::string_view, const std::vector<std::string>&, bool, bool,
                  bool) override {
    std::abort();
  }
  Result chat(const ChatRequest&, std::size_t,
              const gufo::sampling::SamplingConfig&, const CancellationCheck&,
              const TokenCallback&) override {
    std::abort();
  }
  std::size_t count_tokens(std::string_view) const override { std::abort(); }
};

// A client that only listens to streamed output stays connected while the
// server sends binary frames.
void ListeningClientIsNotIdle() {
  HttpServer server("127.0.0.1", 0, std::make_shared<UnusedBackend>());
  server.add("GET", "/ws-stream", [](const HttpRequest& req, auto&) {
    return UpgradeWebSocket(req, [](WebSocket& socket) {
      for (int i = 0; i < 10; ++i) {
        assert(socket.SendBinary("audio"));
        assert(!socket.cancelled());
        if (i + 1 < 10)
          std::this_thread::sleep_for(std::chrono::milliseconds(20));
      }
      socket.Close(1000);
    });
  });
  std::string error;
  assert(server.start(&error));
  std::jthread thread([&] { server.run(); });

  Client client(server.port(), "/ws-stream");
  assert(client.headers.find("101 ") != std::string::npos);
  for (int i = 0; i < 10; ++i) {
    const auto [opcode, payload] = client.Receive();
    assert(opcode == 2 && payload == "audio");
  }
  assert(client.Receive().first == 8);
  server.stop();
}

// An upgraded session keeps its connection slot until it ends, so open
// WebSockets count toward the connection limit like any request in progress.
void WebSocketHoldsConnectionSlot() {
  HttpServer server("127.0.0.1", 0, std::make_shared<UnusedBackend>(), nullptr,
                    nullptr, nullptr, {.max_connections = 1});
  server.add("GET", "/ws-echo", [](const HttpRequest& req, auto&) {
    return UpgradeWebSocket(req, [](WebSocket& socket) {
      std::string text;
      while (socket.Receive(&text) && text != "bye")
        assert(socket.SendText(text));
    });
  });
  std::string error;
  assert(server.start(&error));
  std::jthread thread([&] { server.run(); });
  {
    Client client(server.port(), "/ws-echo");
    assert(client.headers.starts_with("HTTP/1.1 101"));
    client.Text("ping");
    const auto [opcode, payload] = client.Receive();
    assert(opcode == 1 && payload == "ping");
    assert(HttpGet(server.port(), "/missing").starts_with("HTTP/1.1 503"));
    client.Text("bye");
    assert(client.Receive().first == 8);
  }
  // The slot frees once the session has closed.
  bool admitted = false;
  for (int attempt = 0; attempt < 200 && !admitted; ++attempt) {
    admitted = HttpGet(server.port(), "/missing").starts_with("HTTP/1.1 404");
    if (!admitted)
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  assert(admitted);
  server.stop();
}

// 24 kHz PCM16 of silence (quiet noise) or a speech-loud tone.
std::string Pcm(double seconds, bool loud) {
  std::vector<float> samples(std::size_t(seconds * 24000));
  std::uint32_t state = 7;
  for (std::size_t i = 0; i < samples.size(); ++i) {
    state = state * 1664525U + 1013904223U;
    const float noise = (float(state >> 8) / float(1U << 24) - 0.5F) * 0.002F;
    samples[i] = noise + (loud ? 0.3F * std::sin(0.11F * float(i)) : 0.0F);
  }
  return EncodePcm16(samples);
}
void VoiceActivityDetects() {
  VoiceActivity vad({.threshold = 0.5, .silence_duration_ms = 300}, 24000);
  auto samples = [](const std::string& pcm) {
    std::vector<float> out(pcm.size() / 2);
    for (std::size_t i = 0; i < out.size(); ++i)
      out[i] = float(std::int16_t(std::uint16_t(
                   static_cast<unsigned char>(pcm[2 * i]) |
                   (static_cast<unsigned char>(pcm[2 * i + 1]) << 8)))) /
               32768.0F;
    return out;
  };
  assert(vad.Push(samples(Pcm(1.0, false))).empty());
  const auto start = vad.Push(samples(Pcm(0.5, true)));
  assert(start.size() == 1 && start[0].start);
  // The first voiced frame, within one frame of the tone's onset.
  assert(start[0].sample >= 24000 && start[0].sample <= 24000 + 480);
  assert(vad.speaking());
  const auto stop = vad.Push(samples(Pcm(0.5, false)));
  assert(stop.size() == 1 && !stop[0].start);
  assert(stop[0].sample >= 36000 + 7200 && stop[0].sample <= 36000 + 7680);
  assert(!vad.speaking());
  // A 60 ms click starts nothing; 140 ms of speech is too little for a turn.
  assert(vad.Push(samples(Pcm(0.06, true) + Pcm(0.5, false))).empty());
  const auto burst = vad.Push(samples(Pcm(0.14, true) + Pcm(0.5, false)));
  assert(burst.size() == 2 && burst[1].voiced_ms < VoiceActivity::kMinSpeechMs);
  // While the reply plays, quiet speech (its echo) starts no turn; loud
  // speech does.
  vad.Guard(true);
  std::vector<float> quiet(12000);
  for (std::size_t i = 0; i < quiet.size(); ++i)
    quiet[i] = 0.01F * std::sin(0.11F * float(i));
  assert(vad.Push(quiet).empty());
  assert(vad.Push(samples(Pcm(0.3, true))).size() == 1);
  // Steady loud noise is the floor, not speech.
  VoiceActivity steady({}, 24000);
  bool started = false;
  for (int i = 0; i < 20; ++i)
    for (const auto& event : steady.Push(samples(Pcm(0.25, true))))
      started = started || (event.start && event.sample > 24000 * 4);
  assert(!started);
}
// Live transcription and spoken conversations of a model that hears and
// speaks, against fake streams.
void RealtimeStreams() {
  auto asr = std::make_shared<AsrService>(AsrServiceOptions{
      .validate_model = false,
      .model_id = "voice",
      .runner = [](const auto&, const auto&, auto*, auto*) { return false; },
      .live =
          [](const gufo::ext::LiveTranscriptionOptions& options, std::string*) {
            assert(options.rate == 24000);
            return std::unique_ptr<LiveTranscription>(new FakeLive);
          },
      .voice =
          [](std::uint32_t rate, std::string*) {
            assert(rate == 24000);
            return std::unique_ptr<VoiceConversation>(new FakeVoice);
          }});
  HttpServer server("127.0.0.1", 0, nullptr, nullptr, nullptr, asr, {});
  std::string error;
  assert(server.start(&error));
  std::jthread worker([&] { server.run(); });
  const auto append = [](std::size_t bytes) {
    return R"({"type":"input_audio_buffer.append","audio":")" +
           EncodeAudioBase64(std::string(bytes, '\1')) + "\"}";
  };
  {
    // Text arrives while audio is appended, for the item commit creates.
    Client client(server.port(), "/v1/realtime?intent=transcription");
    client.Event("session.created");
    client.Text(append(4800));
    auto delta =
        client.Event("conversation.item.input_audio_transcription.delta");
    assert(delta.member_str("delta") == "a");
    const auto item = delta.member_str("item_id");
    client.Text(R"({"type":"input_audio_buffer.commit"})");
    assert(client.Event("input_audio_buffer.committed").member_str("item_id") ==
           item);
    client.Event("conversation.item.created");
    assert(client.Event("conversation.item.input_audio_transcription.delta")
               .member_str("delta") == ".");
    auto done =
        client.Event("conversation.item.input_audio_transcription.completed");
    assert(done.member_str("transcript") == "a." &&
           done.member_str("item_id") == item);
    // Cleared audio leaves no transcript behind.
    client.Text(append(4800));
    client.Event("conversation.item.input_audio_transcription.delta");
    client.Text(R"({"type":"input_audio_buffer.clear"})");
    client.Event("input_audio_buffer.cleared");
    client.Text(append(4800));
    client.Event("conversation.item.input_audio_transcription.delta");
    client.Text(R"({"type":"input_audio_buffer.commit"})");
    client.Event("input_audio_buffer.committed");
    client.Event("conversation.item.created");
    client.Event("conversation.item.input_audio_transcription.delta");
    assert(client.Event("conversation.item.input_audio_transcription.completed")
               .member_str("transcript") == "a.");
  }
  {
    // Without an intent the session is a conversation.
    Client client(server.port(), "/v1/realtime");
    assert(client.Event("session.created")["session"].member_str("type") ==
           "realtime");
    client.Text(append(4800));
    client.Text(R"({"type":"input_audio_buffer.commit"})");
    client.Event("input_audio_buffer.committed");
    auto user = client.Event("conversation.item.created");
    assert(user["item"].member_str("role") == "user");
    client.Text(R"({"type":"response.create"})");
    auto created = client.Event("response.created");
    const auto id = created["response"].member_str("id");
    auto added = client.Event("response.output_item.added");
    assert(added["item"].member_str("type") == "message");
    client.Event("response.content_part.added");
    assert(client.Event("response.output_audio_transcript.delta")
               .member_str("delta") == "Hi");
    assert(client.Event("response.output_audio.delta").member_str("delta") ==
           EncodeAudioBase64(EncodePcm16(std::vector<float>{-.5F, 0, .5F})));
    client.Event("response.output_audio.done");
    assert(client.Event("response.output_audio_transcript.done")
               .member_str("transcript") == "Hi");
    client.Event("response.content_part.done");
    client.Event("response.output_item.done");
    auto done = client.Event("response.done");
    assert(done["response"].member_str("id") == id &&
           done["response"].member_str("status") == "completed");
    // Text replies; tools are listed without their Realtime type.
    client.Text(
        R"({"type":"session.update","session":{"output_modalities":["text"],"tools":[{"type":"function","name":"set_volume","parameters":{"type":"object"}}]}})");
    client.Event("session.updated");
    client.Text(
        R"({"type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"input_text","text":"call"}]}})");
    client.Event("conversation.item.created");
    client.Text(R"({"type":"response.create"})");
    client.Event("response.created");
    auto call = client.Event("response.output_item.added");
    assert(call["item"].member_str("type") == "function_call" &&
           call["item"].member_str("name") == "set_volume");
    auto arguments = client.Event("response.function_call_arguments.done");
    assert(arguments.member_str("arguments") == R"({"volume":30})");
    client.Event("response.output_item.done");
    done = client.Event("response.done");
    assert(done["response"]["output"].items().size() == 1);
    client.Text(
        R"({"type":"conversation.item.create","item":{"type":"function_call_output","call_id":")" +
        arguments.member_str("call_id") + R"(","output":"{\"ok\":true}"}})");
    client.Event("conversation.item.created");
    client.Text(R"({"type":"response.create"})");
    client.Event("response.created");
    client.Event("response.output_item.added");
    client.Event("response.content_part.added");
    assert(client.Event("response.output_text.delta").member_str("delta") ==
           "Hi");
    client.Event("response.output_text.done");
    client.Event("response.content_part.done");
    client.Event("response.output_item.done");
    client.Event("response.done");
    // response.cancel interrupts a running reply.
    client.Text(
        R"({"type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"input_text","text":"wait"}]}})");
    client.Event("conversation.item.created");
    client.Text(R"({"type":"response.create"})");
    client.Event("response.created");
    client.Text(R"({"type":"response.cancel"})");
    assert(client.Event("response.done")["response"].member_str("status") ==
           "cancelled");
    client.Text(R"({"type":"response.cancel"})");
    assert(client.Event("error")["error"].member_str("code") ==
           "response_cancel_not_active");
    client.Text(
        R"({"type":"session.update","session":{"audio":{"input":{"turn_detection":{"type":"semantic_vad"}}}}})");
    client.Event("error");
    // Conversations without voices or deletion keep rejecting both.
    client.Text(
        R"({"type":"session.update","session":{"audio":{"output":{"voice":"female"}}}})");
    assert(client.Event("error")["error"].member_str("message") ==
           "audio.output.voice female is not available: this model speaks "
           "its own voice");
    client.Text(
        R"({"type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"input_text","text":"x"}]}})");
    const auto text_item =
        client.Event("conversation.item.created")["item"].member_str("id");
    client.Text(R"({"type":"conversation.item.delete","item_id":")" +
                text_item + R"("})");
    assert(client.Event("error")["error"].member_str("message") ==
           "this conversation cannot delete items");
    // Server turn detection: speech commits itself and gets a reply.
    client.Text(
        R"({"type":"session.update","session":{"output_modalities":["audio"],"tools":[],"audio":{"input":{"turn_detection":{"type":"server_vad","silence_duration_ms":200}}}}})");
    auto updated = client.Event("session.updated");
    assert(updated["session"]["audio"]["input"]["turn_detection"].member_str(
               "type") == "server_vad");
    const auto speak = [&](const std::string& pcm) {
      for (std::size_t at = 0; at < pcm.size(); at += 4800)
        client.Text(R"({"type":"input_audio_buffer.append","audio":")" +
                    EncodeAudioBase64(pcm.substr(at, 4800)) + "\"}");
    };
    speak(Pcm(0.5, false) + Pcm(0.6, true) + Pcm(0.4, false));
    auto started = client.Event("input_audio_buffer.speech_started");
    assert(started.find("audio_start_ms")->as_double() >= 480 &&
           started.find("audio_start_ms")->as_double() <= 520);
    const auto spoken = started.member_str("item_id");
    client.Event("input_audio_buffer.speech_stopped");
    assert(client.Event("input_audio_buffer.committed").member_str("item_id") ==
           spoken);
    client.Event("conversation.item.created");
    client.Event("response.created");
    auto message = client.Event("response.output_item.added");
    const auto reply_item = message["item"].member_str("id");
    for (const auto* type :
         {"response.content_part.added",
          "response.output_audio_transcript.delta",
          "response.output_audio.delta", "response.output_audio.done",
          "response.output_audio_transcript.done", "response.content_part.done",
          "response.output_item.done"})
      client.Event(type);
    assert(client.Event("response.done")["response"].member_str("status") ==
           "completed");
    client.Text(R"({"type":"conversation.item.truncate","item_id":")" +
                reply_item + R"(","content_index":0,"audio_end_ms":40})");
    assert(client.Event("conversation.item.truncated")
               .find("audio_end_ms")
               ->as_double() == 40);
    // Speech during a reply interrupts it.
    client.Text(
        R"({"type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"input_text","text":"wait"}]}})");
    client.Event("conversation.item.created");
    client.Text(R"({"type":"response.create"})");
    client.Event("response.created");
    speak(Pcm(0.6, true));
    client.Event("input_audio_buffer.speech_started");
    assert(client.Event("response.done")["response"].member_str("status") ==
           "cancelled");
    // Wait for cancellation before sending silence: the response worker and
    // incoming audio run independently, so their events can otherwise race.
    speak(Pcm(0.4, false));
    client.Event("input_audio_buffer.speech_stopped");
    client.Event("input_audio_buffer.committed");
    client.Event("conversation.item.created");
    client.Event("response.created");
  }
  {
    // Transcription with server turn detection commits by itself.
    Client client(server.port(), "/v1/realtime?intent=transcription");
    client.Event("session.created");
    client.Text(
        R"({"type":"session.update","session":{"type":"transcription","audio":{"input":{"turn_detection":{"type":"server_vad","silence_duration_ms":200}}}}})");
    client.Event("session.updated");
    const auto pcm = Pcm(0.3, false) + Pcm(0.6, true) + Pcm(0.4, false);
    for (std::size_t at = 0; at < pcm.size(); at += 4800)
      client.Text(R"({"type":"input_audio_buffer.append","audio":")" +
                  EncodeAudioBase64(pcm.substr(at, 4800)) + "\"}");
    const auto item =
        client.Event("input_audio_buffer.speech_started").member_str("item_id");
    std::string type;
    while ((type = client.Next()) ==
           "conversation.item.input_audio_transcription.delta") {
    }
    assert(type == "input_audio_buffer.speech_stopped");
    assert(client.Event("input_audio_buffer.committed").member_str("item_id") ==
           item);
    client.Event("conversation.item.created");
    while ((type = client.Next()) ==
           "conversation.item.input_audio_transcription.delta") {
    }
    assert(type == "conversation.item.input_audio_transcription.completed");
  }
  {
    // Browsers may keep offering the legacy key subprotocol; the handshake
    // selects "realtime" and ignores the rest.
    Client browser(server.port(), "/v1/realtime", {},
                   "dGhlIHNhbXBsZSBub25jZQ==", "",
                   "Sec-WebSocket-Protocol: realtime, "
                   "openai-insecure-api-key.test\r\n");
    assert(browser.headers.starts_with("HTTP/1.1 101"));
    auto lower_headers = browser.headers;
    for (char& c : lower_headers)
      c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    assert(lower_headers.find("sec-websocket-protocol: realtime") !=
           std::string::npos);
    browser.Event("session.created");
    const auto page = HttpGet(server.port(), "/voice");
    assert(page.starts_with("HTTP/1.1 200") &&
           page.find("text/html") != std::string::npos &&
           page.find("/v1/realtime") != std::string::npos);
  }
  server.stop();
  worker.join();
}
// Open WebUI 0.13 voice calls: the session.update it sends, a transcript
// for each turn before the client asks for the reply, and deletion of turns
// without one. The llama-swap playground asks for both output modalities.
void OpenWebUiVoiceCall() {
  std::atomic<int> turns{0}, deleted{0};
  auto asr = std::make_shared<AsrService>(AsrServiceOptions{
      .validate_model = false,
      .model_id = "voice",
      .runner =
          [&](const auto& request, const auto&, auto* result, auto* error) {
            // The turn from its prefix padding to the end of the silence
            // that ends it, at 16 kHz.
            assert(request.wav.empty() && request.pcm16k.size() >= 14400 &&
                   request.pcm16k.size() <= 30400);
            assert(request.language == std::optional<std::string>("en"));
            if (turns++ > 0) {
              *error = "decoder failed";
              return false;
            }
            result->text = "Hello there.";
            return true;
          },
      .voice =
          [&](std::uint32_t, std::string*) {
            return std::unique_ptr<VoiceConversation>(new FakeVoice(&deleted));
          }});
  HttpServer server("127.0.0.1", 0, nullptr, nullptr, nullptr, asr, {});
  std::string error;
  assert(server.start(&error));
  std::jthread worker([&] { server.run(); });
  Client client(server.port(), "/v1/realtime?model=voice");
  client.Event("session.created");
  client.Text(
      R"({"type":"session.update","session":{"type":"realtime","output_modalities":["audio"],"instructions":"Be brief.","audio":{"input":{"format":{"type":"audio/pcm","rate":24000},"transcription":{"model":"voice","language":"en"},"turn_detection":{"type":"server_vad","interrupt_response":false,"create_response":false}},"output":{"format":{"type":"audio/pcm","rate":24000},"voice":"female"}},"tools":[{"type":"function","name":"generate_chat_completion","parameters":{"type":"object"}}],"tool_choice":"auto"}})");
  auto updated = client.Event("session.updated");
  assert(updated["session"]["audio"]["output"].member_str("voice") == "female");
  assert(updated["session"]["audio"]["input"]["transcription"].member_str(
             "model") == "voice");
  const auto speak = [&](const std::string& pcm) {
    for (std::size_t at = 0; at < pcm.size(); at += 4800)
      client.Text(R"({"type":"input_audio_buffer.append","audio":")" +
                  EncodeAudioBase64(pcm.substr(at, 4800)) + "\"}");
  };
  const auto turn = [&] {
    speak(Pcm(0.5, false) + Pcm(0.6, true) + Pcm(0.8, false));
    const auto item =
        client.Event("input_audio_buffer.speech_started").member_str("item_id");
    client.Event("input_audio_buffer.speech_stopped");
    assert(client.Event("input_audio_buffer.committed").member_str("item_id") ==
           item);
    client.Event("conversation.item.created");
    return item;
  };
  // Chat snapshots: system items that replace each other.
  const auto snapshot = [&](int n) {
    client.Text(
        R"({"type":"conversation.item.create","item":{"id":"chat_context_)" +
        std::to_string(n) +
        R"(","type":"message","role":"system","content":[{"type":"input_text","text":"Snapshot."}]}})");
    client.Event("conversation.item.created");
  };
  snapshot(1);
  snapshot(2);
  client.Text(
      R"({"type":"conversation.item.delete","item_id":"chat_context_1"})");
  client.Event("conversation.item.deleted");
  auto item = turn();
  assert(client.Event("conversation.item.input_audio_transcription.delta")
             .member_str("delta") == "Hello there.");
  auto done =
      client.Event("conversation.item.input_audio_transcription.completed");
  assert(done.member_str("item_id") == item &&
         done.member_str("transcript") == "Hello there.");
  // No reply starts by itself: the next event answers the next request.
  client.Text(R"({"type":"conversation.item.delete","item_id":"missing"})");
  client.Event("error");
  client.Text(
      R"({"type":"response.create","response":{"metadata":{"input_item_id":")" +
      item + R"("},"tools":[],"tool_choice":"none"}})");
  assert(client.Event("response.created")["response"]["metadata"].member_str(
             "input_item_id") == item);
  for (const auto* type :
       {"response.output_item.added", "response.content_part.added",
        "response.output_audio_transcript.delta", "response.output_audio.delta",
        "response.output_audio.done", "response.output_audio_transcript.done",
        "response.content_part.done", "response.output_item.done"})
    client.Event(type);
  assert(client.Event("response.done")["response"].member_str("status") ==
         "completed");
  // A failed transcript; the client deletes the turn.
  item = turn();
  auto failed =
      client.Event("conversation.item.input_audio_transcription.failed");
  assert(failed.member_str("item_id") == item &&
         failed["error"].member_str("message") == "decoder failed");
  client.Text(R"({"type":"conversation.item.delete","item_id":")" + item +
              R"("})");
  assert(client.Event("conversation.item.deleted").member_str("item_id") ==
         item);
  assert(deleted == 1);
  // An out-of-band status line.
  client.Text(
      R"({"type":"response.create","response":{"conversation":"none","input":[],"tools":[],"tool_choice":"none","instructions":"Say: still working.","metadata":{"status":"working"}}})");
  auto status = client.Event("response.created")["response"];
  assert(status["metadata"].member_str("status") == "working" &&
         status["conversation_id"].is_null());
  std::string kind;
  while ((kind = client.Next()) != "response.done") {
  }
  // Voices are the conversation's; another model cannot transcribe.
  client.Text(
      R"({"type":"session.update","session":{"audio":{"output":{"voice":"robot"}}}})");
  assert(client.Event("error")["error"].member_str("message") ==
         "audio.output.voice robot is not one of female male");
  client.Text(
      R"({"type":"session.update","session":{"audio":{"input":{"transcription":{"model":"whisper-1"}}}}})");
  client.Event("error");
  client.Text(
      R"({"type":"session.update","session":{"output_modalities":["audio","text"]}})");
  client.Event("session.updated");
  server.stop();
  worker.join();
}

// A 2-sample mono 24 kHz PCM16 WAV, base64.
constexpr std::string_view kReferenceWav =
    "UklGRiwAAABXQVZFZm10IBAAAAABAAEAwF0AAIC7AAACABAAZGF0YQgAAAAAAOgD"
    "GPwAAA==";

// Golden ASR and TTS WebSocket sessions (#1507). The protocols run inside
// the server, so the oracle is what the server sends: every frame in and out
// and the close codes, recorded in
// tests/serving/audio/audio_websocket_golden.jsonl from main before the
// protocols move to Rust. GUFO_AUDIO_WEBSOCKET_GOLDEN_WRITE=1 rewrites the
// file; regenerate it only for an intended behavior change and list each
// difference.
// Committed realtime buffers reach a provider at its declared rate: 24 kHz
// audio goes to a 24 kHz provider unchanged, with no 16 kHz step in between.
std::vector<float> native_rate_expected;
std::atomic<int> native_rate_calls{0};

class NativeRateRunner final : public gufo::ext::AsrRunner {
public:
  std::uint32_t InputSampleRate() const override { return 24000; }
  bool Transcribe(const gufo::ext::TranscriptionRequest& request,
                  const gufo::ext::CancellationCheck&,
                  gufo::ext::TranscriptionResult* result,
                  std::string* error) override {
    assert(request.pcm16k.empty());
    AudioBuffer audio;
    assert(DecodeWav(request.wav, &audio, error));
    assert(audio.sample_rate == 24000 && audio.channels == 1);
    assert(audio.samples == native_rate_expected);
    ++native_rate_calls;
    result->text = "heard";
    return !request.on_text || request.on_text(result->text);
  }
  bool SupportsVoiceConversation() const override { return true; }
  std::unique_ptr<VoiceConversation> CreateVoiceConversation(
      std::uint32_t, std::string*) override {
    return std::make_unique<FakeVoice>();
  }
};

void RealtimeTurnsUseProviderRate() {
  gufo::ext::RegisterAsrProvider(
      {.id = "ws-native-rate",
       .create = [](const std::string&, std::size_t,
                    std::string*) -> std::unique_ptr<gufo::ext::AsrRunner> {
         return std::make_unique<NativeRateRunner>();
       }});
  auto asr = std::make_shared<AsrService>(
      AsrServiceOptions{.validate_model = false, .model_id = "ws-native-rate"});
  assert(asr->ready() && asr->input_sample_rate() == 24000);
  // A 10 kHz tone, which 16 kHz audio cannot carry.
  std::vector<float> tone(4800);
  for (std::size_t i = 0; i < tone.size(); ++i)
    tone[i] =
        0.5F * static_cast<float>(std::sin(2.0 * std::numbers::pi * 10000.0 *
                                           static_cast<double>(i) / 24000.0));
  const auto pcm = EncodePcm16(tone);
  native_rate_expected = DecodePcm16(pcm);
  const auto append = R"({"type":"input_audio_buffer.append","audio":")" +
                      EncodeAudioBase64(pcm) + "\"}";
  HttpServer server("127.0.0.1", 0, nullptr, nullptr, nullptr, asr, {});
  std::string error;
  assert(server.start(&error));
  std::jthread worker([&] { server.run(); });
  {
    Client client(server.port(), "/v1/realtime?intent=transcription");
    client.Event("session.created");
    client.Text(append);
    client.Text(R"({"type":"input_audio_buffer.commit"})");
    client.Event("input_audio_buffer.committed");
    client.Event("conversation.item.created");
    client.Event("conversation.item.input_audio_transcription.delta");
    assert(client.Event("conversation.item.input_audio_transcription.completed")
               .member_str("transcript") == "heard");
  }
  {
    Client client(server.port(), "/v1/realtime");
    client.Event("session.created");
    client.Text(
        R"({"type":"session.update","session":{"type":"realtime","audio":{"input":{"transcription":{"model":"ws-native-rate"},"turn_detection":null}}}})");
    client.Event("session.updated");
    client.Text(append);
    client.Text(R"({"type":"input_audio_buffer.commit"})");
    client.Event("input_audio_buffer.committed");
    client.Event("conversation.item.created");
    client.Event("conversation.item.input_audio_transcription.delta");
    assert(client.Event("conversation.item.input_audio_transcription.completed")
               .member_str("transcript") == "heard");
  }
  assert(native_rate_calls == 2);
  server.stop();
}

namespace golden {

// What the scripted fakes do next ("ok" once a queue is empty) and what they
// were asked, in order.
struct Script {
  std::mutex mutex;
  std::map<std::string, std::deque<std::string>, std::less<>> outcomes;
  std::vector<std::string> asked;

  void Ask(std::string line) {
    const std::lock_guard lock(mutex);
    asked.push_back(std::move(line));
  }
  // Waits until the fakes were asked `line`.
  void Await(std::string_view line) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (true) {
      {
        const std::lock_guard lock(mutex);
        if (std::ranges::find(asked, line) != asked.end())
          return;
      }
      if (std::chrono::steady_clock::now() > deadline) {
        std::fprintf(stderr, "the fakes were never asked: %s\n",
                     std::string(line).c_str());
        std::abort();
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
  std::string Next(std::string_view fake) {
    const std::lock_guard lock(mutex);
    auto queue = outcomes.find(fake);
    if (queue == outcomes.end() || queue->second.empty())
      return "ok";
    auto outcome = std::move(queue->second.front());
    queue->second.pop_front();
    return outcome;
  }
};
Script& Fakes() {
  static Script script;
  return script;
}
void Queue(std::string_view fake, std::initializer_list<std::string> outcomes) {
  const std::lock_guard lock(Fakes().mutex);
  auto& queue = Fakes().outcomes[std::string(fake)];
  queue.insert(queue.end(), outcomes.begin(), outcomes.end());
}

// Long frames keep their start, size and hash, so the file stays readable.
std::string Short(std::string_view text) {
  if (text.size() <= 512)
    return std::string(text);
  std::uint64_t hash = 14695981039346656037ULL;
  for (const char c : text) {
    hash ^= static_cast<unsigned char>(c);
    hash *= 1099511628211ULL;
  }
  char digest[17];
  std::snprintf(digest, sizeof(digest), "%016llx",
                static_cast<unsigned long long>(hash));
  return std::string(text.substr(0, 96)) + "...<" +
         std::to_string(text.size()) + " bytes, fnv1a64 " + digest + ">";
}
std::string Hex(std::string_view bytes) {
  std::string out;
  for (const char c : bytes) {
    char pair[3];
    std::snprintf(pair, sizeof(pair), "%02x", static_cast<unsigned char>(c));
    out += pair;
  }
  return out;
}

// A live stream that hears "a" per push and "." at the end, unless the
// script makes the push or finish fail or throw.
class ScriptedLive final : public LiveTranscription {
public:
  bool Push(std::span<const float>, const Text& on_text,
            std::string* error) override {
    const auto outcome = Fakes().Next("live.push");
    if (outcome == "fail") {
      *error = "scripted push failure";
      return false;
    }
    if (outcome == "throw")
      throw std::runtime_error("scripted push throw");
    text_ += "a";
    return on_text("a");
  }
  bool Finish(const Text& on_text, std::string* error) override {
    const auto outcome = Fakes().Next("live.finish");
    if (outcome == "fail") {
      *error = "scripted finish failure";
      return false;
    }
    if (outcome == "throw")
      throw std::runtime_error("scripted finish throw");
    text_ += ".";
    return on_text(".");
  }
  const std::string& text() const override { return text_; }

private:
  std::string text_;
};

AsrServiceOptions::Runner ScriptedTranscriber() {
  return [](const gufo::ext::TranscriptionRequest& request, const auto&,
            gufo::ext::TranscriptionResult* result, std::string* error) {
    const auto outcome = Fakes().Next("asr");
    if (outcome == "fail") {
      *error = "scripted failure";
      return false;
    }
    if (outcome == "throw")
      throw std::runtime_error("scripted throw");
    // Cumulative text; the repeat is an unchanged step.
    for (const char* text : {"Hello", "Hello", "Hello world."})
      if (request.on_text && !request.on_text(text))
        return false;
    result->text = "Hello world.";
    result->chunks = 1;
    return true;
  };
}

TtsServiceOptions::Runner ScriptedSynthesizer() {
  return [](const gufo::ext::SynthesisRequest& request, const auto&,
            gufo::ext::SynthesisResult* result, std::string* error) {
    const auto outcome = Fakes().Next("tts");
    if (outcome == "fail") {
      *error = "scripted failure";
      return false;
    }
    if (outcome == "throw")
      throw std::runtime_error("scripted throw");
    result->sample_rate = 24000;
    result->code_groups = 16;
    result->samples = {-.5F, 0, .5F};
    if (!request.on_audio)
      return true;
    if (!request.on_audio(result->samples))
      return false;
    if (outcome == "fail_after_audio") {
      *error = "scripted failure after audio";
      return false;
    }
    return request.on_audio(result->samples);
  };
}

// Speaks each piece of live text as it comes: one sample per byte. "early"
// ends the speech, "fail" and "throw" break it, "flood" speaks until the
// client is gone.
TtsServiceOptions::Runner ScriptedLiveSynthesizer() {
  return [](const gufo::ext::SynthesisRequest& request, const auto& cancelled,
            gufo::ext::SynthesisResult* result, std::string* error) {
    using gufo::ext::TtsTextInput;
    result->sample_rate = 24000;
    Fakes().Ask("speak voice=" + request.speaker + " text='" + request.text +
                "' live=" + std::to_string(bool(request.next_text)));
    if (!request.next_text) {
      result->samples = {0.5F};
      return !request.on_audio || request.on_audio(result->samples);
    }
    const auto ended = [](std::string_view how) {
      Fakes().Ask("speech " + std::string(how));
      return how == "ended" || how == "ended early";
    };
    while (true) {
      std::string text;
      const auto input = request.next_text(&text, std::chrono::milliseconds(5));
      if (input == TtsTextInput::kWaiting)
        continue;
      if (input == TtsTextInput::kCancelled) {
        *error = "scripted cancel";
        return ended("cancelled");
      }
      if (input == TtsTextInput::kEnd)
        return ended("ended");
      Fakes().Ask("text '" + Short(text) + "'");
      if (text == "fail") {
        *error = "scripted failure";
        return ended("failed");
      }
      if (text == "silent fail")
        return ended("failed");
      if (text == "throw")
        throw std::runtime_error("scripted throw");
      if (text == "early")
        return ended("ended early");
      if (text == "rate") {
        result->sample_rate = 8000;
        return ended("ended early");
      }
      if (text == "flood") {
        const std::vector<float> second(24000);
        while (request.on_audio(second)) {
        }
        Fakes().Ask("flood refused, cancelled=" + std::to_string(cancelled()));
        return ended("refused");
      }
      if (!request.on_audio(std::vector<float>(text.size(), 0.25F)))
        return ended("refused");
    }
  };
}

// A conversation that records what it is asked. The last user text picks its
// reply; every call can also be scripted to fail or throw.
class ScriptedVoice final : public VoiceConversation {
public:
  explicit ScriptedVoice(bool options) : options_(options) {}
  ~ScriptedVoice() override { Fakes().Ask("conversation closed"); }
  bool Configure(const Settings& settings, std::string* error) override {
    return Does("configure", Describe(settings), error);
  }
  bool AppendAudio(std::span<const float> samples,
                   std::string* error) override {
    if (!Does("append", std::to_string(samples.size()), error))
      return false;
    audio_ += samples.size();
    return true;
  }
  bool CommitAudio(std::size_t* samples, std::string* error) override {
    if (!Does("commit", std::to_string(audio_), error))
      return false;
    *samples = std::exchange(audio_, 0);
    last_ = "audio";
    return *samples > 0;
  }
  bool ClearAudio(std::string* error) override {
    if (!Does("clear", std::to_string(audio_), error))
      return false;
    audio_ = 0;
    return true;
  }
  bool audio_open() const override { return audio_ > 0; }
  bool TruncateReply(std::size_t samples, std::string* error) override {
    return Does("truncate", std::to_string(samples), error);
  }
  std::vector<std::string> voices() const override {
    return options_ ? std::vector<std::string>{"female", "male"}
                    : std::vector<std::string>{};
  }
  bool supports_response_options() const override { return options_; }
  bool DeleteUserTurn(std::string* error) override {
    return options_ ? Does("delete", "", error)
                    : VoiceConversation::DeleteUserTurn(error);
  }
  bool AddUserText(std::string_view text, std::string* error) override {
    last_ = text;
    return Does("text", Short(text), error);
  }
  bool AddToolOutputs(std::span<const std::string> outputs,
                      std::string* error) override {
    std::string all;
    for (const auto& output : outputs)
      all += '[' + output + ']';
    last_ = "tools";
    return Does("tools", all, error);
  }
  bool Respond(const Settings& settings, const Callbacks& callbacks,
               Reply* reply, std::string* error) override {
    *reply = {};
    if (!Does("respond", last_ + ' ' + Describe(settings), error))
      return false;
    const std::vector<float> speech{-.5F, 0, .5F};
    if (last_ == "wait") {
      if (!callbacks.on_text("Well"))
        return false;
      while (!callbacks.cancelled())
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      Fakes().Ask("cancelled");
      reply->cancelled = true;
      return true;
    }
    if (last_ == "flood") {
      Fakes().Ask("flooding");
      const std::vector<float> second(24000);
      while (callbacks.on_audio(second)) {
      }
      Fakes().Ask("flood refused, cancelled=" +
                  std::to_string(callbacks.cancelled()));
      return true;
    }
    if (last_ == "reason" && !(callbacks.on_reasoning("Let me ") &&
                               callbacks.on_reasoning("think.")))
      return false;
    if (last_ == "calls")
      reply->calls = {{"set_volume", R"({"volume":30})"}, {"stop", "{}"}};
    if (last_ == "silent")
      return true;
    reply->incomplete = last_ == "incomplete";
    reply->input_tokens = 5;
    reply->output_tokens = 7;
    if (last_ != "calls" &&
        !(callbacks.on_text("Hi") && callbacks.on_text(" you")))
      return false;
    if (last_ != "calls" && settings.audio_output) {
      // "long" is ten seconds of speech.
      const std::size_t count = last_ == "long" ? 80'000 : 1;
      std::vector<float> audio;
      for (std::size_t i = 0; i < count; ++i)
        audio.insert(audio.end(), speech.begin(), speech.end());
      reply->audio_samples = 2 * audio.size();
      if (!callbacks.on_audio(audio) || !callbacks.on_audio(audio))
        return false;
    }
    if (last_ == "late fail") {
      *error = "scripted late failure";
      return false;
    }
    return true;
  }

private:
  static std::string Describe(const Settings& settings) {
    std::string out = "instructions='" + settings.instructions +
                      "' audio=" + std::to_string(settings.audio_output) +
                      " max=" + std::to_string(settings.max_output_tokens) +
                      " reasoning=" + std::to_string(settings.reasoning) +
                      " voice='" + settings.voice + "' response='" +
                      settings.response_instructions +
                      "' call=" + std::to_string(settings.call_tools) +
                      " apart=" + std::to_string(settings.out_of_band);
    for (const auto& tool : settings.tools)
      out += " tool=" + tool;
    return out;
  }
  static bool Does(const std::string& what, const std::string& with,
                   std::string* error) {
    Fakes().Ask(what + ' ' + with);
    const auto outcome = Fakes().Next("voice." + what);
    if (outcome == "throw")
      throw std::runtime_error("scripted " + what + " throw");
    if (outcome == "fail")
      *error = "scripted " + what + " failure";
    return outcome == "ok";
  }
  bool options_;
  std::size_t audio_{0};
  std::string last_;
};

// One recorded session: the frames it sent and received, in order, the
// server's close, and what the fakes were asked.
class Recorder {
public:
  Recorder(std::vector<std::string>* lines, std::string name, int port,
           std::string_view path)
      : lines_(lines), name_(std::move(name)) {
    client_.emplace(port, path);
    if (!client_->headers.starts_with("HTTP/1.1 101"))
      Fail("no WebSocket upgrade: " + client_->headers);
    // Back-to-back frames would otherwise wait for delayed ACKs.
    const int on = 1;
    assert(::setsockopt(client_->fd, IPPROTO_TCP, TCP_NODELAY,
                        reinterpret_cast<const char*>(&on), sizeof(on)) == 0);
  }
  void Send(std::string_view text) {
    auto record = Record("in");
    record["text"] = Short(text);
    records_.push_back(std::move(record));
    client_->Text(text);
  }
  // Sends `text`, then reads the `count` frames it answers with.
  void Exchange(std::string_view text, int count) {
    Send(text);
    Read(count);
  }
  void Read(int count) {
    for (int i = 0; i < count; ++i)
      if (Receive() == 8)
        Fail("closed while reading frame " + std::to_string(i + 1) + " of " +
             std::to_string(count));
  }
  // Reads until a text event of `type`.
  void Until(std::string_view type) {
    while (true) {
      if (Receive() == 8)
        Fail("closed before " + std::string(type));
      if (last_opcode_ == 1 &&
          json::parse(last_payload_).member_str("type") == type)
        return;
    }
  }
  // The item of the last frame.
  std::string LastItem() const {
    return json::parse(last_payload_)["item"].member_str("id");
  }
  // 100 ms appends of 24 kHz PCM16.
  void Speak(const std::string& pcm) {
    for (std::size_t at = 0; at < pcm.size(); at += 4800)
      Send(R"({"type":"input_audio_buffer.append","audio":")" +
           EncodeAudioBase64(pcm.substr(at, 4800)) + "\"}");
  }
  // The client closes with 1000 and records the server's reply.
  void Close() {
    auto record = Record("in");
    record["close"] = 1000;
    records_.push_back(std::move(record));
    client_->Send(Client::Frame(std::string("\x03\xE8", 2), 8));
    ServerClose();
  }
  // The client leaves without a close; what the fakes did is recorded once
  // `last` was asked.
  void Drop(std::string_view last) {
    client_.reset();
    Fakes().Await(last);
    Finish();
  }
  // The server ends the connection; records the bytes it still sent. Waits
  // like Drop.
  void ServerGone(std::string_view last) {
    std::string rest;
    char bytes[256];
    while (true) {
      if (net::WaitReadable(client_->fd, 5'000) != net::WaitResult::kReady)
        Fail("the server kept the connection open");
      const auto count = net::Receive(client_->fd, bytes, sizeof(bytes));
      if (count <= 0)
        break;
      rest.append(bytes, static_cast<std::size_t>(count));
    }
    auto record = Record("gone");
    record["binary"] = Hex(rest);
    records_.push_back(std::move(record));
    client_.reset();
    Fakes().Await(last);
    Finish();
  }
  // Records frames up to the server's close.
  void ServerClose() {
    while (Receive() != 8) {
    }
    // The handler has returned once the server shuts the connection down.
    net::ShutdownSocket(client_->fd, net::ShutdownHow::kWrite);
    char sink[256];
    while (true) {
      if (net::WaitReadable(client_->fd, 5'000) != net::WaitResult::kReady)
        Fail("the server kept the connection open after its close");
      if (net::Receive(client_->fd, sink, sizeof(sink)) <= 0)
        break;
    }
    client_.reset();
    Finish();
  }

private:
  void Finish() {
    {
      const std::lock_guard lock(Fakes().mutex);
      for (const auto& [fake, queue] : Fakes().outcomes)
        if (!queue.empty())
          Fail("unused scripted outcome for " + fake);
      for (auto& line : std::exchange(Fakes().asked, {})) {
        auto record = Record("asked");
        record["text"] = std::move(line);
        records_.push_back(std::move(record));
      }
    }
    // The session's request ID, from its first sess_r<n>.
    std::string id;
    for (const auto& record : records_) {
      constexpr std::string_view kMarker = "sess_r";
      const auto text = record.dump();
      if (const auto at = text.find(kMarker); at != std::string::npos) {
        auto end = at + kMarker.size();
        while (end < text.size() && std::isdigit(text[end]))
          ++end;
        id =
            text.substr(at + kMarker.size() - 1, end - at - kMarker.size() + 1);
        break;
      }
    }
    for (const auto& record : records_)
      lines_->push_back(Normalize(record.dump(), id));
    records_.clear();
  }
  json::Value Record(std::string_view direction) const {
    auto record = json::Value::object();
    record["case"] = name_;
    record["dir"] = std::string(direction);
    return record;
  }
  int Receive() {
    if (net::WaitReadable(client_->fd, 5'000) != net::WaitResult::kReady)
      Fail("timed out waiting for a frame");
    auto [opcode, payload] = client_->Receive();
    auto record = Record(opcode == 8 ? "close" : "out");
    if (opcode == 1)
      record["text"] = Short(payload);
    else if (opcode == 2)
      record["binary"] = Hex(payload);
    else if (opcode == 8)
      record["code"] = payload.size() >= 2
                           ? (static_cast<unsigned char>(payload[0]) << 8) |
                                 static_cast<unsigned char>(payload[1])
                           : 1005;
    else
      Fail("unexpected opcode " + std::to_string(opcode));
    records_.push_back(std::move(record));
    last_opcode_ = opcode;
    last_payload_ = std::move(payload);
    return static_cast<int>(opcode);
  }
  // The session's request ID varies with the order of connections.
  static std::string Normalize(std::string text, const std::string& id) {
    if (id.empty())
      return text;
    for (const std::string_view prefix : {"sess_", "event_", "item_"}) {
      const auto needle = std::string(prefix) + id;
      for (auto at = text.find(needle); at != std::string::npos;
           at = text.find(needle, at + 1)) {
        const auto end = at + needle.size();
        if (end < text.size() && std::isdigit(text[end]))
          continue;
        text.replace(at + prefix.size(), id.size(), "<id>");
      }
    }
    return text;
  }
  [[noreturn]] void Fail(const std::string& message) {
    std::fprintf(stderr, "golden case %s: %s\n", name_.c_str(),
                 message.c_str());
    for (const auto& record : records_)
      std::fprintf(stderr, "  %s\n", record.dump().c_str());
    std::abort();
  }

  std::vector<std::string>* lines_;
  std::string name_;
  std::optional<Client> client_;
  std::vector<json::Value> records_;
  unsigned last_opcode_{0};
  std::string last_payload_;
};

}  // namespace golden

// A server with one speech or transcription service for recorded sessions.
class GoldenServer {
public:
  GoldenServer(std::shared_ptr<TtsService> tts, std::shared_ptr<AsrService> asr)
      : http("127.0.0.1", 0, nullptr, nullptr, std::move(tts), std::move(asr),
             {}) {
    std::string error;
    if (!http.start(&error))
      std::abort();
    worker_ = std::jthread([this] { http.run(); });
  }
  ~GoldenServer() { http.stop(); }
  GoldenServer(const GoldenServer&) = delete;
  GoldenServer& operator=(const GoldenServer&) = delete;
  HttpServer http;

private:
  std::jthread worker_;
};

// Live text-to-speech: audio before the text ends, and every way a live
// utterance ends.
void LiveSpeechSequences(std::vector<std::string>* lines) {
  using golden::Fakes;
  using golden::Recorder;
  GoldenServer server(std::make_shared<TtsService>(TtsServiceOptions{
                          .validate_model = false,
                          .voices = {"ryan"},
                          .runner = golden::ScriptedLiveSynthesizer(),
                          .concurrent = true,
                          .supports_text_streaming = true}),
                      nullptr);
  const std::string config =
      R"({"type":"session.config","voice":"ryan","response_format":"pcm","stream_audio":true})";
  const std::string done = R"({"type":"input.done"})";
  const auto text = [](std::string_view value) {
    auto message = json::Value::object();
    message["type"] = "input.text";
    message["text"] = std::string(value);
    return message.dump();
  };
  const auto session = [&](std::string name) {
    auto s = std::make_unique<Recorder>(
        lines, std::move(name), server.http.port(), "/v1/audio/speech/stream");
    s->Exchange(config, 0);
    return s;
  };
  {
    auto s = session("tts.dual");
    s->Exchange(text("Hello "), 2);  // audio.start and its audio
    s->Exchange(text("world. "), 1);
    s->Exchange(text(""), 0);
    s->Exchange(text("  "), 1);
    s->Exchange(config, 1);  // an utterance is open
    s->Exchange(text("One. Two! "), 1);
    s->Exchange(done, 2);  // audio.done, session.done
    s->Exchange(text("Again"), 2);
    s->Exchange(done, 2);
    s->Exchange(done, 1);  // nothing was said
    s->Exchange(text(" \n"), 0);
    s->Exchange(done, 1);
    s->Exchange(text(std::string(16000, 'a')), 2);
    s->Exchange(text(std::string(385, 'b')), 1);  // over 16 KiB
    s->Exchange(text(std::string(384, 'c')), 1);
    s->Exchange(done, 2);
    // Only unsplit PCM streams its text.
    s->Exchange(
        R"({"type":"session.config","voice":"ryan","response_format":"pcm","stream_audio":true,"split_granularity":"sentence"})",
        0);
    s->Exchange(text("Split. "), 3);
    s->Exchange(done, 1);
    s->Exchange(
        R"({"type":"session.config","voice":"ryan","response_format":"wav"})",
        0);
    s->Exchange(text("Whole"), 0);
    s->Exchange(done, 4);
    s->Close();
  }
  for (const char* fails : {"fail", "silent fail", "throw", "rate"}) {
    // Reported while the client sends nothing more.
    auto s = session("tts.dual_" + std::string(fails));
    s->Exchange(text("Hello "), 2);
    s->Send(text(fails));
    s->ServerClose();
  }
  for (const bool more : {false, true}) {
    // The speech ends before the text does.
    auto s = session(more ? "tts.dual_early" : "tts.dual_early_done");
    s->Exchange(text("Hello "), 2);
    s->Send(text("early"));
    Fakes().Await("speech ended early");
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    s->Exchange(text(" "), 0);
    if (!more) {
      s->Exchange(done, 2);
      s->Close();
      continue;
    }
    s->Send(text("more"));
    s->ServerClose();
  }
  {
    auto s = session("tts.dual_session_close");
    s->Exchange(text("Hello "), 2);
    s->Send(R"({"type":"session.close"})");
    s->ServerClose();
  }
  {
    auto s = session("tts.dual_close");
    s->Exchange(text("Hello "), 2);
    s->Close();
  }
  {
    auto s = session("tts.dual_drop");
    s->Exchange(text("Hello "), 2);
    s->Drop("speech cancelled");
  }
  {
    // A client that does not read holds back no other session.
    auto stuck =
        std::make_unique<Client>(server.http.port(), "/v1/audio/speech/stream");
    stuck->Text(config);
    stuck->Text(text("flood"));
    Fakes().Await("text 'flood'");
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    auto s = session("tts.dual_beside_a_slow_client");
    s->Exchange(text("Hello "), 2);
    s->Exchange(done, 2);
    s->Exchange(R"({"type":"bogus"})", 1);
    stuck.reset();
    Fakes().Await("speech refused");
    s->Close();
  }
  {
    auto s = session("tts.dual_server_stop");
    s->Exchange(text("Hello "), 2);
    server.http.stop();
    s->ServerGone("speech cancelled");
  }
}

// Spoken conversations: what the client hears and what the model is asked.
void VoiceSequences(std::vector<std::string>* lines) {
  using golden::Fakes;
  using golden::Queue;
  using golden::Recorder;
  std::atomic<bool> options{true};
  GoldenServer server(
      nullptr,
      std::make_shared<AsrService>(AsrServiceOptions{
          .validate_model = false,
          .model_id = "voice",
          .runner =
              [](const gufo::ext::TranscriptionRequest& request, const auto&,
                 auto* result, std::string* error) {
                // Loudness tells silence, speech and the wrong rate apart; the
                // resampler's own bits have their own test.
                double sum = 0;
                for (const float sample : request.pcm16k)
                  sum += double(sample) * sample;
                Fakes().Ask(
                    "transcribe " + std::to_string(request.pcm16k.size()) +
                    " db=" +
                    std::to_string(std::lround(
                        10 * std::log10(sum / request.pcm16k.size() + 1e-9))) +
                    " language=" + request.language.value_or("none") +
                    " prompt=" + request.context +
                    " tokens=" + std::to_string(request.max_new_tokens));
                const auto outcome = Fakes().Next("asr");
                if (outcome == "throw")
                  throw std::runtime_error("scripted throw");
                if (outcome == "fail")
                  *error = "scripted failure";
                result->text = "What I said.";
                return outcome == "ok";
              },
          .voice = [&](std::uint32_t rate, std::string* error)
              -> std::unique_ptr<VoiceConversation> {
            Fakes().Ask("open " + std::to_string(rate));
            const auto outcome = Fakes().Next("voice.open");
            if (outcome == "ok")
              return std::make_unique<golden::ScriptedVoice>(options.load());
            *error = "scripted open failure";
            return nullptr;
          }}));
  const auto session = [&](std::string name) {
    auto s = std::make_unique<Recorder>(lines, std::move(name),
                                        server.http.port(), "/v1/realtime");
    s->Read(1);  // session.created
    return s;
  };
  const auto append = [](std::size_t bytes) {
    return R"({"type":"input_audio_buffer.append","audio":")" +
           EncodeAudioBase64(std::string(bytes, '\1')) + "\"}";
  };
  const auto update = [](std::string_view inner) {
    return R"({"type":"session.update","session":)" + std::string(inner) + "}";
  };
  const auto say = [](std::string_view value) {
    return R"({"type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"input_text","text":")" +
           std::string(value) + R"("}]}})";
  };
  const std::string commit = R"({"type":"input_audio_buffer.commit"})";
  const std::string clear = R"({"type":"input_audio_buffer.clear"})";
  const std::string respond = R"({"type":"response.create"})";
  const std::string cancel = R"({"type":"response.cancel"})";
  const auto vad = [&](std::string_view more) {
    return update(
        R"({"audio":{"input":{"turn_detection":{"type":"server_vad","silence_duration_ms":200)" +
        std::string(more) + "}}}}");
  };
  // Replies are guarded against their own echo until 300 ms after they end.
  const auto echo_ends = [] {
    std::this_thread::sleep_for(std::chrono::milliseconds(400));
  };
  {
    auto s = session("voice.turns");
    s->Send(append(4800));
    s->Exchange(commit, 2);  // committed, created
    s->Send(respond);
    s->Until("response.done");
    s->Exchange(commit, 1);  // nothing buffered
    s->Send(append(4800));
    s->Exchange(clear, 1);
    s->Exchange(append(4801), 1);  // odd byte count
    for (const char* text :
         {"hello", "reason", "silent", "incomplete", "late fail", "calls"}) {
      s->Exchange(say(text), 1);
      s->Send(respond);
      s->Until("response.done");
    }
    s->Exchange(cancel, 1);  // nothing to cancel
    s->Exchange(
        update(
            R"({"output_modalities":["text"],"instructions":"Be kind.","max_output_tokens":99,"tools":[{"type":"function","name":"stop","parameters":{"type":"object"}}],"audio":{"output":{"voice":"male"}}})"),
        1);
    s->Exchange(say("hello"), 1);
    s->Send(respond);
    s->Until("response.done");
    s->Exchange(update(R"({"audio":{"output":{"voice":"nobody"}}})"), 1);
    s->Exchange(update(R"({"model":"other"})"), 1);
    s->Exchange("{", 1);
    s->Exchange(R"({"type":"bogus","event_id":"evt_1"})", 1);
    s->Close();
  }
  options = false;
  {
    auto s = session("voice.plain");
    s->Exchange(update(R"({"audio":{"output":{"voice":"female"}}})"), 1);
    s->Exchange(say("hello"), 1);
    s->Exchange(
        R"({"type":"response.create","response":{"instructions":"Be brief."}})",
        1);
    s->Close();
  }
  options = true;
  {
    // Each call of the conversation fails, then throws; the session goes on.
    auto s = session("voice.failures");
    for (const char* outcome : {"fail", "throw"}) {
      Queue("voice.configure", {outcome});
      s->Exchange(update(R"({"instructions":"x"})"), 1);
      Queue("voice.append", {outcome});
      s->Exchange(append(4800), 1);
      s->Send(append(4800));
      Queue("voice.commit", {outcome});
      s->Exchange(commit, 1);
      Queue("voice.clear", {outcome});
      s->Exchange(clear, 1);
      s->Exchange(clear, 1);
      Queue("voice.text", {outcome});
      s->Exchange(say("hello"), 1);
    }
    s->Exchange(say("hello"), 1);
    Queue("voice.respond", {"fail"});
    s->Send(respond);
    s->Until("response.done");
    s->Send(respond);
    s->Until("response.done");
    s->Close();
  }
  {
    auto s = session("voice.cancel");
    s->Exchange(say("wait"), 1);
    s->Exchange(respond, 1);  // response.created
    s->Until("response.output_audio_transcript.delta");
    // Handled in order once the reply ends.
    s->Exchange(say("hello"), 0);
    s->Exchange(respond, 0);
    s->Send(cancel);
    s->Until("response.done");
    s->Until("response.done");
    s->Close();
  }
  {
    // 8 MiB of events wait behind a reply; the next one is refused.
    auto s = session("voice.queue");
    s->Exchange(say("wait"), 1);
    s->Send(respond);
    s->Until("response.output_audio_transcript.delta");
    s->Send(append(2'880'000));
    s->Send(append(2'880'000));
    s->Exchange(append(2'880'000), 1);
    s->Send(clear);
    s->Send(cancel);
    s->Until("input_audio_buffer.cleared");
    s->Close();
  }
  const auto utterance = Pcm(0.3, false) + Pcm(0.6, true) + Pcm(0.4, false);
  {
    auto s = session("voice.vad");
    s->Exchange(vad(""), 1);
    s->Speak(utterance);
    s->Until("response.done");
    echo_ends();
    s->Speak(Pcm(0.14, true) + Pcm(0.5, false));  // noise
    s->Until("input_audio_buffer.cleared");
    // Speech while a reply runs interrupts it.
    s->Exchange(say("wait"), 1);
    s->Send(respond);
    s->Until("response.output_audio_transcript.delta");
    s->Speak(Pcm(0.3, false) + Pcm(0.6, true));
    s->Until("response.done");
    s->Speak(Pcm(0.4, false));
    s->Until("response.done");
    s->Exchange(vad(R"(,"create_response":false)"), 1);
    echo_ends();
    s->Speak(utterance);
    s->Until("conversation.item.created");
    s->Close();
  }
  {
    // A reply that is not to be interrupted goes on while the user speaks.
    auto s = session("voice.vad_no_interrupt");
    s->Exchange(vad(R"(,"interrupt_response":false,"create_response":false)"),
                1);
    s->Exchange(say("wait"), 1);
    s->Send(respond);
    s->Until("response.output_audio_transcript.delta");
    s->Speak(utterance);
    s->Until("input_audio_buffer.speech_stopped");
    s->Send(cancel);
    s->Until("conversation.item.created");
    s->Close();
  }
  {
    // While the client still plays a reply, its quiet echo starts no turn,
    // and truncating the reply ends that. The echo is 40 dB under the speech.
    auto s = session("voice.playback");
    s->Exchange(vad(R"(,"create_response":false)"), 1);
    s->Exchange(say("long"), 1);
    s->Send(respond);
    s->Until("response.output_item.done");
    const auto item = s->LastItem();
    s->Until("response.done");
    auto echo = DecodePcm16(Pcm(0.6, true));
    double peak = 0;
    for (const float sample : echo)
      peak = std::max(peak, std::abs(double(sample)));
    for (float& sample : echo)
      sample = float(sample * 0.012 / peak);
    const auto quiet = Pcm(0.3, false) + EncodePcm16(echo) + Pcm(0.4, false);
    s->Speak(quiet);
    s->Exchange(R"({"type":"conversation.item.truncate","item_id":")" + item +
                    R"(","content_index":0,"audio_end_ms":40})",
                1);
    echo_ends();
    s->Speak(quiet);
    s->Until("conversation.item.created");
    s->Close();
  }
  {
    auto s = session("voice.transcripts");
    s->Exchange(
        update(
            R"({"audio":{"input":{"transcription":{"model":"voice","language":"en","prompt":"Names."}}}})"),
        1);
    const auto turn = [&](const std::string& pcm) {
      s->Speak(pcm);
      s->Send(commit);
    };
    turn(Pcm(0.6, true));
    s->Until("conversation.item.input_audio_transcription.completed");
    turn(Pcm(0.3, false));
    s->Until("conversation.item.input_audio_transcription.completed");
    for (const char* outcome : {"fail", "throw"}) {
      Queue("asr", {outcome});
      turn(Pcm(0.2, true));
      s->Until("conversation.item.input_audio_transcription.failed");
    }
    // Cleared audio is in no transcript.
    s->Speak(Pcm(0.2, true));
    s->Exchange(clear, 1);
    turn(Pcm(0.2, true));
    s->Until("conversation.item.input_audio_transcription.completed");
    s->Close();
  }
  {
    Queue("voice.open", {"fail"});
    auto s = session("voice.unavailable");
    s->ServerClose();
  }
  {
    auto s = session("voice.drop");
    s->Exchange(say("wait"), 1);
    s->Send(respond);
    s->Until("response.output_audio_transcript.delta");
    s->Drop("conversation closed");
  }
  {
    auto stuck = std::make_unique<Client>(server.http.port(), "/v1/realtime");
    stuck->Text(say("flood"));
    stuck->Text(respond);
    Fakes().Await("flooding");
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    auto s = session("voice.beside_a_slow_client");
    s->Exchange(say("hello"), 1);
    s->Send(respond);
    s->Until("response.done");
    stuck.reset();
    Fakes().Await("conversation closed");
    s->Close();
  }
  {
    auto s = session("voice.server_stop");
    s->Exchange(say("wait"), 1);
    s->Send(respond);
    s->Until("response.output_audio_transcript.delta");
    server.http.stop();
    s->ServerGone("conversation closed");
  }
}

void GoldenSequences() {
  using golden::Queue;
  using golden::Recorder;
  const auto started = std::chrono::steady_clock::now();
  auto asr = std::make_shared<AsrService>(AsrServiceOptions{
      .validate_model = false, .runner = golden::ScriptedTranscriber()});
  auto live_asr = std::make_shared<AsrService>(AsrServiceOptions{
      .validate_model = false,
      .runner = golden::ScriptedTranscriber(),
      .live = [](const gufo::ext::LiveTranscriptionOptions&,
                 std::string* error) -> std::unique_ptr<LiveTranscription> {
        const auto outcome = golden::Fakes().Next("live.open");
        if (outcome == "fail") {
          *error = "scripted open failure";
          return nullptr;
        }
        if (outcome == "throw")
          throw std::runtime_error("scripted open throw");
        return std::make_unique<golden::ScriptedLive>();
      }});
  auto tts = std::make_shared<TtsService>(TtsServiceOptions{
      .validate_model = false,
      .conditioning =
          gufo::ext::TtsConditioningCapabilities{
              .unconditioned = true,
              .require_voice = false,
              .default_voice = "vivian",
              .reference_audio = gufo::ext::TtsConditioningMode::kOptional,
              .reference_presets = false,
              .instructions = gufo::ext::TtsConditioningMode::kOptional,
          },
      .voices = {"vivian", "clone"},
      .runner = golden::ScriptedSynthesizer()});
  HttpServer server("127.0.0.1", 0, nullptr, nullptr, tts, asr, {});
  HttpServer live_server("127.0.0.1", 0, nullptr, nullptr, nullptr, live_asr,
                         {});
  std::string error;
  assert(server.start(&error) && live_server.start(&error));
  std::jthread worker([&] { server.run(); });
  std::jthread live_worker([&] { live_server.run(); });
  std::vector<std::string> lines;
  const auto asr_session = [&](std::string name, bool live = false) {
    auto session = std::make_unique<Recorder>(
        &lines, std::move(name), live ? live_server.port() : server.port(),
        "/v1/realtime?intent=transcription");
    session->Read(1);  // session.created
    return session;
  };
  const auto tts_session = [&](std::string name) {
    return std::make_unique<Recorder>(&lines, std::move(name), server.port(),
                                      "/v1/audio/speech/stream");
  };
  const auto append = [](std::size_t bytes, char value = '\0') {
    return R"({"type":"input_audio_buffer.append","audio":")" +
           EncodeAudioBase64(std::string(bytes, value)) + "\"}";
  };
  const auto update = [](std::string_view session) {
    return R"({"type":"session.update","session":)" + std::string(session) +
           "}";
  };
  const auto input = [&update](std::string_view inner) {
    return update(R"({"audio":{"input":)" + std::string(inner) + "}}");
  };
  const std::string commit = R"({"type":"input_audio_buffer.commit"})";
  const std::string clear = R"({"type":"input_audio_buffer.clear"})";
  const std::string done = R"({"type":"input.done"})";
  const auto text = [](std::string_view value) {
    auto message = json::Value::object();
    message["type"] = "input.text";
    message["text"] = std::string(value);
    return message.dump();
  };
  // A turn: committed, created, two deltas and completed.
  constexpr int kTurn = 5;

  {
    auto s = asr_session("asr.buffered");
    s->Send(append(4800));
    s->Exchange(commit, kTurn);
    s->Send(append(4800));
    s->Exchange(commit, kTurn);  // previous_item_id chains the items
    s->Send(append(4800));
    s->Exchange(clear, 1);
    s->Exchange(commit, 1);  // nothing buffered
    s->Send(append(4798));
    s->Exchange(commit, 1);  // under 100 ms
    s->Exchange(clear, 1);
    s->Exchange(append(4801), 1);  // odd byte count
    s->Exchange(R"({"type":"input_audio_buffer.append","audio":"@@@@"})", 1);
    s->Exchange(R"({"type":"input_audio_buffer.append","audio":5})", 1);
    s->Exchange(R"({"type":"input_audio_buffer.append"})", 1);
    s->Exchange(R"({"type":"input_audio_buffer.append","audio":""})", 0);
    // The 120-second budget: 2,880,000 bytes twice fill it.
    s->Send(append(2'880'000));
    s->Exchange(append(2'880'002), 1);
    s->Exchange(clear, 1);
    s->Close();
  }
  {
    auto s = asr_session("asr.runner");
    Queue("asr", {"fail"});
    s->Send(append(4800));
    s->Exchange(commit, 3);  // committed, created, failed
    Queue("asr", {"throw"});
    s->Send(append(4800));
    s->Exchange(commit, 3);  // committed, created, error
    s->Send(append(9600));
    s->Exchange(commit, kTurn);  // the next item
    s->Close();
  }
  {
    auto s = asr_session("asr.update");
    s->Exchange(
        update(
            R"({"type":"transcription","include":[],"audio":{"input":{"format":{"type":"audio/pcm","rate":24000},"transcription":{"model":"qwen3-asr","language":"en","prompt":"Names: Gufo."},"turn_detection":{"type":"server_vad","threshold":0.25,"prefix_padding_ms":200,"silence_duration_ms":400,"create_response":false,"interrupt_response":false,"idle_timeout_ms":null},"noise_reduction":null}}})"),
        1);
    for (
        const auto& message : {
            std::string(R"({"type":"session.update"})"),
            std::string(R"({"type":"session.update","session":{},"extra":1})"),
            update("[]"),
            update(R"({"tools":[]})"),
            update(R"({"type":"realtime"})"),
            update(R"({"type":5})"),
            update(
                R"({"include":["item.input_audio_transcription.logprobs"]})"),
            update(R"({"include":"none"})"),
            update(R"({"audio":[]})"),
            update(R"({"audio":{"output":{}}})"),
            input(R"({"speed":1})"),
            input(R"({"format":{"type":"audio/pcmu"}})"),
            input(R"({"format":{"rate":24000}})"),
            input(R"({"format":{"type":"audio/pcm","rate":16000}})"),
            input(R"({"format":{"type":"audio/pcm","rate":"24000"}})"),
            input(R"({"format":{"type":"audio/pcm","channels":1}})"),
            input(R"({"noise_reduction":{"type":"near_field"}})"),
            input(R"({"turn_detection":"server_vad"})"),
            input(R"({"turn_detection":{"type":"semantic_vad"}})"),
            input(R"({"turn_detection":{"threshold":0.5}})"),
            input(
                R"({"turn_detection":{"type":"server_vad","eagerness":"auto"}})"),
            input(R"({"turn_detection":{"type":"server_vad","threshold":2}})"),
            input(
                R"({"turn_detection":{"type":"server_vad","prefix_padding_ms":1.5}})"),
            input(
                R"({"turn_detection":{"type":"server_vad","silence_duration_ms":10001}})"),
            input(
                R"({"turn_detection":{"type":"server_vad","create_response":"yes"}})"),
            input(
                R"({"turn_detection":{"type":"server_vad","idle_timeout_ms":100}})"),
            input(R"({"transcription":[]})"),
            input(R"({"transcription":{"temperature":0}})"),
            input(R"({"transcription":{"language":5}})"),
            input(R"({"transcription":{"model":"whisper-1"}})"),
            input(R"({"transcription":{"prompt":")" + std::string(16385, 'p') +
                  "\"}}"),
            input(R"({"transcription":{"language":")" + std::string(65, 'l') +
                  "\"}}"),
        })
      s->Exchange(message, 1);
    // Limits that fit; an empty language clears it; null turns VAD off.
    s->Exchange(
        input(R"({"transcription":{"prompt":")" + std::string(16384, 'p') +
              R"(","language":")" + std::string(64, 'l') + "\"}}"),
        1);
    s->Exchange(
        input(
            R"({"transcription":{"prompt":"","language":""},"turn_detection":null})"),
        1);
    s->Exchange(update("{}"), 1);
    s->Send(append(4800));
    s->Exchange(update("{}"), 1);  // audio is pending
    s->Exchange(clear, 1);
    s->Exchange(
        R"({"type":"session.update","event_id":"evt_update","session":{"type":"x"}})",
        1);
    s->Close();
  }
  {
    auto s = asr_session("asr.frames");
    for (
        const std::string_view message :
        {"{", R"({"type":"input_audio_buffer.clear")", "[]", R"("text")", "{}",
         R"({"type":5})", R"({"type":"response.create"})",
         R"({"type":"input_audio_buffer.clear","extra":true})",
         R"({"type":"input_audio_buffer.clear","type":"input_audio_buffer.commit"})",
         R"({"type":"input_audio_buffer.commit","event_id":"evt_7"})",
         R"({"type":"input_audio_buffer.clear","event_id":5})",
         R"({"type":"input_audio_buffer.clear","event_id":"evt_8"})",
         R"({"type":"input_audio_buffer.commit","event_id":"evt_9","x":1})"})
      s->Exchange(message, 1);
    s->Close();
  }
  {
    auto s = asr_session("asr.live", true);
    s->Exchange(append(4800, '\1'), 1);  // delta
    s->Exchange(append(4800, '\1'), 1);
    s->Exchange(commit, 4);  // committed, created, delta, completed
    s->Exchange(append(4800, '\1'), 1);
    s->Exchange(clear, 1);
    s->Exchange(commit, 1);  // the live audio is gone
    s->Exchange(append(4800, '\1'), 1);
    s->Exchange(update("{}"), 1);  // live audio is pending
    s->Exchange(clear, 1);
    // A language other than English, or a prompt, keeps the audio buffered.
    s->Exchange(input(R"({"transcription":{"language":"fr"}})"), 1);
    s->Send(append(4800, '\1'));
    s->Exchange(commit, kTurn);
    s->Exchange(
        input(R"({"transcription":{"language":"English","prompt":"Names."}})"),
        1);
    s->Send(append(4800, '\1'));
    s->Exchange(commit, kTurn);
    s->Exchange(input(R"({"transcription":{"language":"EN","prompt":""}})"), 1);
    s->Exchange(append(4800, '\1'), 1);
    s->Exchange(commit, 4);
    s->Close();
  }
  {
    auto s = asr_session("asr.live_failures", true);
    Queue("live.open", {"fail"});
    s->Exchange(append(4800, '\1'), 1);  // error
    Queue("live.open", {"throw"});
    s->Exchange(append(4800, '\1'), 1);
    Queue("live.push", {"fail"});
    s->Exchange(append(4800, '\1'), 1);
    // A push that throws keeps the stream and its bytes.
    Queue("live.push", {"throw"});
    s->Exchange(append(4800, '\1'), 1);
    s->Exchange(commit, 4);  // committed, created, delta, completed
    s->Exchange(append(4800, '\1'), 1);
    Queue("live.finish", {"fail"});
    s->Exchange(commit, 3);  // committed, created, failed
    s->Exchange(append(4800, '\1'), 1);
    Queue("live.finish", {"throw"});
    s->Exchange(commit, 3);  // committed, created, error
    s->Exchange(append(4800, '\1'), 1);
    s->Exchange(commit, 4);
    s->Close();
  }
  const std::string vad = input(
      R"({"turn_detection":{"type":"server_vad","silence_duration_ms":200}})");
  const auto utterance = Pcm(0.3, false) + Pcm(0.6, true) + Pcm(0.4, false);
  {
    auto s = asr_session("asr.vad");
    s->Exchange(vad, 1);
    // Start, stop and the commit after its trailing silence.
    s->Speak(utterance);
    s->Until("conversation.item.input_audio_transcription.completed");
    // A 140 ms burst is noise: cleared, not committed.
    s->Speak(Pcm(0.14, true) + Pcm(0.5, false));
    s->Until("input_audio_buffer.cleared");
    // Clear while speaking drops the turn and restarts detection.
    s->Speak(Pcm(0.3, false) + Pcm(0.4, true));
    s->Until("input_audio_buffer.speech_started");
    s->Exchange(clear, 1);
    s->Speak(Pcm(0.5, false));
    // A commit while speaking takes the audio so far; the stop that follows
    // leaves under 100 ms behind.
    s->Exchange(
        input(
            R"({"turn_detection":{"type":"server_vad","silence_duration_ms":0}})"),
        1);
    s->Speak(Pcm(0.3, false) + Pcm(0.6, true));
    s->Until("input_audio_buffer.speech_started");
    s->Exchange(commit, kTurn);
    s->Speak(Pcm(0.4, false));
    s->Until("input_audio_buffer.speech_stopped");
    // The audio after that stop stays buffered and blocks session.update.
    const std::string reset = input(
        R"({"turn_detection":{"type":"server_vad","silence_duration_ms":200,"prefix_padding_ms":0}})");
    s->Speak(Pcm(0.5, false));
    s->Exchange(reset, 1);
    s->Exchange(clear, 1);
    // Another session.update resets detection and its prefix padding.
    s->Speak(Pcm(0.5, false));
    s->Exchange(reset, 1);
    s->Speak(utterance);
    s->Until("conversation.item.input_audio_transcription.completed");
    s->Exchange(input(R"({"turn_detection":null})"), 1);
    s->Close();
  }
  {
    auto s = asr_session("asr.vad_live", true);
    s->Exchange(vad, 1);
    s->Speak(utterance);
    s->Until("conversation.item.input_audio_transcription.completed");
    s->Close();
  }
  const std::string stream_config =
      R"({"type":"session.config","response_format":"pcm","stream_audio":true,"split_granularity":"sentence"})";
  // audio.start, two binary chunks and audio.done.
  constexpr int kStreamed = 4;
  {
    auto s = tts_session("tts.config");
    s->Exchange(text("Hi."), 1);  // before session.config
    s->Exchange(done, 1);
    for (
        const std::string_view message : {
            R"({"type":"session.config","split_granularity":"word"})",
            R"({"type":"session.config","split_granularity":5})",
            R"({"type":"session.config","stream_audio":"yes"})",
            R"({"type":"session.config","word_timestamps":true})",
            R"({"type":"session.config","word_timestamps":"no"})",
            R"({"type":"session.config","input":"Hi."})",
            R"({"type":"session.config","stream_format":"sse"})",
            R"({"type":"session.config","x_vector_only_mode":"yes"})",
            R"({"type":"session.config","task_type":5})",
            R"({"type":"session.config","task_type":"VoiceDesign"})",
            R"({"type":"session.config","stream_audio":true})",
            R"({"type":"session.config","stream_audio":true,"response_format":"wav"})",
            R"({"type":"session.config","response_format":"mp3"})",
            R"({"type":"session.config","voice":"nobody"})",
            R"({"type":"session.config","model":"other"})",
            R"({"type":"session.config","speed":2})",
            R"({"type":"session.config","ref_text":"Clone ref."})",
            R"({"type":"session.config","x_vector_only_mode":false,"ref_audio":"UklG"})",
        })
      s->Exchange(message, 1);
    // Defaults: the service's model, WAV, one segment, buffered.
    s->Exchange(R"({"type":"session.config","word_timestamps":false})", 0);
    s->Exchange(text("Hello there. Bye."), 0);
    s->Exchange(done, 4);  // audio.start, WAV, audio.done, session.done
    // Fields pass through to the speech request, mapped where they differ.
    s->Exchange(
        std::string(
            R"({"type":"session.config","task_type":"Base","voice":"clone","ref_audio":")") +
            std::string(kReferenceWav) +
            R"(","ref_text":"Clone ref.","response_format":"pcm","language":"italian","seed":7,"max_new_tokens":99,"instructions":"Calm."})",
        0);
    s->Exchange(text("Ciao."), 0);
    s->Exchange(done, 4);  // audio.start, PCM, audio.done, session.done
    s->Exchange(
        std::string(
            R"({"type":"session.config","task_type":"CustomVoice","ref_audio":")") +
            std::string(kReferenceWav) +
            R"(","x_vector_only_mode":true,"response_format":"pcm","stream_audio":true,"split_granularity":"none","speed":1})",
        0);
    s->Exchange(text("Embedding only."), 0);
    s->Exchange(done, kStreamed + 1);
    // Reconfiguring waits for the utterance to finish.
    s->Exchange(text("Partial"), 0);
    s->Exchange(stream_config, 1);
    s->Exchange(done, kStreamed + 1);
    s->Close();
  }
  {
    auto s = tts_session("tts.text");
    s->Exchange(stream_config, 0);
    s->Exchange(text("One. Two! Thr"), 2 * kStreamed);
    // The newline ends a whitespace-only segment, which is skipped.
    s->Exchange(text("ee? 3.14 is pi.\nFour"), 2 * kStreamed);
    s->Exchange(done, kStreamed + 1);
    s->Exchange(done, 1);  // an empty utterance
    s->Exchange(text("  \n\t "), 0);
    s->Exchange(text("Hi.  \n . "), 2 * kStreamed);
    s->Exchange(done, 1);
    s->Exchange(
        R"({"type":"session.config","response_format":"pcm","split_granularity":"clause"})",
        0);
    // Buffered: audio.start, one PCM frame, audio.done.
    s->Exchange(text("First, second; third: fourth"), 9);
    s->Exchange(text("。中文，句子！"), 9);
    s->Exchange(text("देवनागरी। end"), 3);
    s->Exchange(done, 4);
    s->Exchange(
        R"({"type":"session.config","response_format":"pcm","stream_audio":true})",
        0);
    s->Exchange(text("No split. At all! "), 0);
    s->Exchange(done, kStreamed + 1);
    for (const std::string_view message :
         {R"({"type":"input.text","text":5})", R"({"type":"input.text"})",
          R"({"type":"input.text","text":"x","extra":1})",
          R"({"type":"input.done","text":"x"})",
          R"({"type":"session.close","reason":"x"})", R"({"type":"bogus"})",
          R"({"type":5})", "[]", "{"})
      s->Exchange(message, 1);
    // The 16 KiB cap counts the whole utterance.
    s->Exchange(text(std::string(16000, 'a')), 0);
    s->Exchange(text(std::string(385, 'b')), 1);
    s->Exchange(text(std::string(384, 'c')), 0);
    s->Exchange(text("d"), 1);
    s->Exchange(done, kStreamed + 1);
    s->Exchange(text("Again."), 0);
    s->Exchange(done, kStreamed + 1);
    s->Close();
  }
  {
    // 64 speech segments per utterance, then 1011.
    auto s = tts_session("tts.segment_limit");
    s->Exchange(
        R"({"type":"session.config","response_format":"pcm","split_granularity":"sentence"})",
        0);
    std::string many;
    for (int i = 0; i < 65; ++i)
      many += "A. ";
    s->Exchange(text(many), 64 * 3 + 1);
    s->ServerClose();
  }
  for (
      const auto& [name, config, outcome, count] : std::initializer_list<
          std::tuple<std::string, std::string, std::string, int>>{
          // Stream error_code: audio.start, then error.
          {"tts.stream_failure", stream_config, "fail", 2},
          {"tts.stream_failure_after_audio", stream_config, "fail_after_audio",
           3},
          {"tts.buffered_failure",
           R"({"type":"session.config","response_format":"pcm","split_granularity":"sentence"})",
           "fail", 2},
          // A non-200 response.
          {"tts.wav_failure",
           R"({"type":"session.config","split_granularity":"sentence"})",
           "fail", 2}}) {
    auto s = tts_session(name);
    s->Exchange(config, 0);
    Queue("tts", {outcome});
    s->Exchange(text("Hello. "), count);
    s->ServerClose();
  }
  {
    // A runner that throws reports the error and keeps the session.
    auto s = tts_session("tts.throw");
    s->Exchange(stream_config, 0);
    Queue("tts", {"throw"});
    s->Exchange(text("Hello. "), 2);  // audio.start, error
    s->Exchange(text("Next. "), kStreamed);
    s->Exchange(done, 1);
    Queue("tts", {"throw"});
    s->Exchange(R"({"type":"session.config","response_format":"wav"})", 0);
    s->Exchange(text("Whole."), 0);
    s->Exchange(done, 2);  // audio.start, error; the utterance stays open
    s->Exchange(done, 1);
    s->Close();
  }
  {
    auto s = tts_session("tts.session_close");
    s->Exchange(stream_config, 0);
    s->Exchange(text("Open"), 0);
    s->Send(R"({"type":"session.close"})");
    s->ServerClose();
  }
  LiveSpeechSequences(&lines);
  VoiceSequences(&lines);
  server.stop();
  live_server.stop();
  worker.join();
  live_worker.join();

  const std::string path = GUFO_AUDIO_WEBSOCKET_GOLDEN;
  if (const char* write = std::getenv("GUFO_AUDIO_WEBSOCKET_GOLDEN_WRITE");
      write && std::string_view(write) == "1") {
    std::FILE* file = std::fopen(path.c_str(), "w");
    assert(file);
    for (const auto& line : lines)
      std::fprintf(file, "%s\n", line.c_str());
    std::fclose(file);
    std::fprintf(stderr, "wrote %zu golden records to %s\n", lines.size(),
                 path.c_str());
  } else {
    std::FILE* file = std::fopen(path.c_str(), "r");
    if (!file) {
      std::fprintf(stderr, "missing golden file %s\n", path.c_str());
      std::exit(1);
    }
    std::vector<std::string> expected;
    std::string current;
    for (int c; (c = std::fgetc(file)) != EOF;) {
      if (c == '\n') {
        expected.push_back(std::move(current));
        current.clear();
      } else
        current += static_cast<char>(c);
    }
    std::fclose(file);
    for (std::size_t i = 0; i < std::max(expected.size(), lines.size()); ++i) {
      const auto* want = i < expected.size() ? &expected[i] : nullptr;
      const auto* got = i < lines.size() ? &lines[i] : nullptr;
      if (want && got && *want == *got)
        continue;
      std::fprintf(stderr,
                   "%s:%zu differs from the server\n  expected: %s\n  "
                   "actual:   %s\nRegenerate with "
                   "GUFO_AUDIO_WEBSOCKET_GOLDEN_WRITE=1 only for an intended "
                   "change, and list each difference.\n",
                   path.c_str(), i + 1, want ? want->c_str() : "<end>",
                   got ? got->c_str() : "<end>");
      std::exit(1);
    }
  }
  std::fprintf(stderr, "golden sequences: %zu records in %lld ms\n",
               lines.size(),
               static_cast<long long>(
                   std::chrono::duration_cast<std::chrono::milliseconds>(
                       std::chrono::steady_clock::now() - started)
                       .count()));
}

// A frozen copy of the C++ TakeSpeechSegments that the Rust speech stream
// replaced. Delete it once Rust tests pin the expected segments.
std::vector<std::string> FrozenTakeSpeechSegments(std::string* pending,
                                                  std::string_view granularity,
                                                  bool flush) {
  std::vector<std::string> result;
  if (granularity != "none") {
    std::size_t start = 0;
    for (std::size_t i = 0; i < pending->size(); ++i) {
      const char c = (*pending)[i];
      const bool latin =
          c == '.' || c == '!' || c == '?' ||
          (granularity == "clause" && (c == ',' || c == ';' || c == ':'));
      std::size_t end = 0;
      if (c == '\n')
        end = i + 1;
      if (latin && i + 1 < pending->size() &&
          ((*pending)[i + 1] == ' ' || (*pending)[i + 1] == '\n' ||
           (*pending)[i + 1] == '\t'))
        end = i + 1;
      const auto tail = std::string_view(*pending).substr(i);
      for (const auto mark : {std::string_view("。"), std::string_view("！"),
                              std::string_view("？"), std::string_view("।")})
        if (tail.starts_with(mark))
          end = i + mark.size();
      if (granularity == "clause")
        for (const auto mark : {std::string_view("，"), std::string_view("；"),
                                std::string_view("："), std::string_view("،")})
          if (tail.starts_with(mark))
            end = i + mark.size();
      if (end != 0) {
        result.push_back(pending->substr(start, end - start));
        start = end;
        i = end - 1;
      }
    }
    pending->erase(0, start);
  }
  if (flush && !pending->empty()) {
    result.push_back(std::move(*pending));
    pending->clear();
  }
  return result;
}

// Streams seeded random texts through the Rust speech stream's C ABI, with a
// service that accepts every body, and compares each audio.start with the
// frozen segmenter. Splits fall on character boundaries, as WebSocket text
// frames must be UTF-8.
void SegmenterMatchesFrozenCopy() {
  using Starts = std::vector<std::pair<std::int64_t, std::string>>;
  const auto started = std::chrono::steady_clock::now();
  Starts actual;
  const GufoSpeechStreamHost host{
      .context = &actual,
      .send_text =
          [](void* c, const std::uint8_t* data, std::size_t len) noexcept {
            const auto event = json::parse(
                std::string(reinterpret_cast<const char*>(data), len));
            if (event.member_str("type") == "audio.start")
              static_cast<Starts*>(c)->emplace_back(
                  static_cast<std::int64_t>(
                      event.member_size("sentence_index")),
                  event.member_str("sentence_text"));
            return true;
          },
      .send_binary = [](void*, const std::uint8_t*,
                        std::size_t) noexcept { return true; },
      .cancelled = [](void*) noexcept { return false; },
      .log_info = [](void*, const std::uint8_t*, std::size_t) noexcept {},
      .validate = [](void*, const std::uint8_t*, std::size_t, GufoSpeechBytesFn,
                     void*) noexcept { return GUFO_SPEECH_CALL_OK; },
      .synthesize = [](void*, const std::uint8_t*, std::size_t,
                       GufoSpeechSinkFn, void*, bool*, GufoSpeechBytesFn,
                       void*) noexcept { return GUFO_SPEECH_CALL_OK; },
  };
  const GufoSpeechStreamService service{.model_id = nullptr,
                                        .model_id_len = 0,
                                        .sample_rate = 24000,
                                        .task_base = false,
                                        .task_voice_design = false,
                                        .task_custom_voice = false};
  const std::vector<std::string> alphabet = {
      "a",  "B",  "z",  ".", "!",  "?",  ",",  ";", ":", " ", "\t", "\n",
      "。", "！", "？", "।", "，", "；", "：", "،", "3", ".", "1",  "4"};
  std::mt19937 random(1507);
  std::size_t texts = 0, segments = 0;
  for (const std::string granularity : {"none", "sentence", "clause"}) {
    const std::unique_ptr<GufoSpeechStream, decltype(&gufo_speech_stream_free)>
        stream(gufo_speech_stream_new(&service, &host),
               &gufo_speech_stream_free);
    const auto handle = [&](const std::string& message) {
      if (gufo_speech_stream_handle(
              stream.get(),
              reinterpret_cast<const std::uint8_t*>(message.data()),
              message.size()) != 0) {
        std::fprintf(stderr, "speech stream closed on %s\n", message.c_str());
        std::exit(1);
      }
    };
    auto config = json::Value::object();
    config["type"] = "session.config";
    config["response_format"] = "pcm";
    config["split_granularity"] = granularity;
    handle(config.dump());
    for (int n = 0; n < 100; ++n) {
      std::vector<std::string> parts(1);
      std::string pending, text;
      Starts expected;
      const auto take = [&](bool flush) {
        for (auto& part :
             FrozenTakeSpeechSegments(&pending, granularity, flush))
          if (part.find_first_not_of(" \r\n\t") != std::string::npos)
            expected.emplace_back(expected.size(), std::move(part));
      };
      const bool each_character = n < 20;
      while (text.size() < 200 - 4) {
        auto unit = alphabet[random() % alphabet.size()];
        if (random() % 16 == 0)
          unit = "3.14";
        text += unit;
        if (!parts.back().empty() && (each_character || random() % 24 == 0))
          parts.emplace_back();
        parts.back() += unit;
      }
      for (const auto& part : parts) {
        pending += part;
        take(false);
      }
      take(true);
      if (expected.size() > 64)
        continue;
      actual.clear();
      for (const auto& part : parts) {
        auto message = json::Value::object();
        message["type"] = "input.text";
        message["text"] = part;
        handle(message.dump());
      }
      handle(R"({"type":"input.done"})");
      if (actual != expected) {
        std::fprintf(stderr, "segments differ (%s): %s\n", granularity.c_str(),
                     json::Value(text).dump().c_str());
        std::exit(1);
      }
      ++texts;
      segments += expected.size();
    }
  }
  std::fprintf(stderr,
               "segmenter differential: %zu texts, %zu segments in %lld ms\n",
               texts, segments,
               static_cast<long long>(
                   std::chrono::duration_cast<std::chrono::milliseconds>(
                       std::chrono::steady_clock::now() - started)
                       .count()));
}
}  // namespace

// Live text through a text-streaming runner: audio starts before
// input.done, a runner failure is reported without waiting for the client's
// next message, and session.close mid-utterance ends without an error.
void LiveTextStreams() {
  std::mutex mutex;
  std::string spoken;
  auto tts = std::make_shared<TtsService>(TtsServiceOptions{
      .validate_model = false,
      .voices = {"ryan"},
      .runner =
          [&](const gufo::ext::SynthesisRequest& request, const auto&,
              auto* result, std::string* error) {
            assert(request.next_text && request.text.empty());
            result->sample_rate = 24000;
            result->code_groups = 16;
            std::string text;
            for (;;) {
              std::string chunk;
              const auto input =
                  request.next_text(&chunk, std::chrono::milliseconds(10));
              if (input == gufo::ext::TtsTextInput::kCancelled) {
                *error = "cancelled";
                return false;
              }
              if (input == gufo::ext::TtsTextInput::kEnd)
                break;
              if (input == gufo::ext::TtsTextInput::kWaiting)
                continue;
              text += chunk;
              if (text.find("fail") != std::string::npos) {
                *error = "runner failed";
                return false;
              }
              const std::vector<float> audio = {0.25F};
              if (!request.on_audio(audio))
                return false;
            }
            std::lock_guard<std::mutex> lock(mutex);
            spoken = text;
            return true;
          },
      .concurrent = true,
      .supports_text_streaming = true});
  HttpServer server("127.0.0.1", 0, nullptr, nullptr, tts, nullptr, {});
  std::string error;
  assert(server.start(&error));
  std::jthread worker([&] { server.run(); });
  const std::string config =
      R"({"type":"session.config","voice":"ryan","response_format":"pcm","stream_audio":true})";
  {
    Client client(server.port(), "/v1/audio/speech/stream");
    client.Text(config);
    client.Text(R"({"type":"input.text","text":"Hello "})");
    const auto start = client.Event("audio.start");
    assert(start.member_str("sentence_text").empty());
    // Audio for the first word, before any more text or input.done.
    assert(client.Receive().first == 2);
    client.Text(R"({"type":"input.text","text":"world"})");
    assert(client.Receive().first == 2);
    client.Text(R"({"type":"input.done"})");
    client.Event("audio.done");
    client.Event("session.done");
    {
      std::lock_guard<std::mutex> lock(mutex);
      assert(spoken == "Hello world");
    }
    // A second live utterance on the same socket starts a new synthesis.
    client.Text(R"({"type":"input.text","text":"Again "})");
    assert(client.Event("audio.start").member_size("utterance_index") == 1);
    assert(client.Receive().first == 2);
    client.Text(R"({"type":"input.done"})");
    client.Event("audio.done");
    assert(client.Event("session.done").member_size("total_sentences") == 1);
    std::lock_guard<std::mutex> lock(mutex);
    assert(spoken == "Again ");
  }
  {
    Client client(server.port(), "/v1/audio/speech/stream");
    client.Text(config);
    client.Text(R"({"type":"input.text","text":"then fail "})");
    client.Event("audio.start");
    // Reported while the client sends nothing more.
    assert(client.Event("error").member_str("message") == "runner failed");
    const auto [opcode, close] = client.Receive();
    assert(opcode == 8 && close.starts_with(std::string("\x03\xF3", 2)));
  }
  {
    Client client(server.port(), "/v1/audio/speech/stream");
    client.Text(config);
    client.Text(R"({"type":"input.text","text":"Hold "})");
    client.Event("audio.start");
    assert(client.Receive().first == 2);
    client.Text(R"({"type":"session.close"})");
    const auto [opcode, close] = client.Receive();
    assert(opcode == 8 && close.starts_with(std::string("\x03\xE8", 2)));
  }
  server.stop();
  worker.join();
}

int main() {
  ListeningClientIsNotIdle();
  WebSocketHoldsConnectionSlot();
  VoiceActivityDetects();
  std::atomic<int> tts_calls{0}, asr_calls{0};
  std::atomic<bool> entered{false}, cancelled{false};
  auto tts = std::make_shared<TtsService>(TtsServiceOptions{
      .validate_model = false,
      .model_aliases = {"tts-alias"},
      .voices = {"vivian"},
      .runner = [&](const auto& request, const auto& check, auto* result,
                    auto*) {
        ++tts_calls;
        if (request.text == "wait") {
          entered = true;
          const auto deadline =
              std::chrono::steady_clock::now() + std::chrono::seconds(2);
          while (!check() && std::chrono::steady_clock::now() < deadline)
            std::this_thread::yield();
          cancelled = check();
          return false;
        }
        result->sample_rate = 24000;
        result->code_groups = 16;
        result->samples = {-.5F, 0, .5F};
        if (request.on_audio)
          return request.on_audio(result->samples) &&
                 request.on_audio(result->samples);
        return true;
      }});
  auto asr = std::make_shared<AsrService>(AsrServiceOptions{
      .validate_model = false,
      .model_aliases = {"asr-alias"},
      .runner = [&](const auto& request, const auto&, auto* result, auto*) {
        ++asr_calls;
        assert(request.pcm16k.size() == 1600);
        assert(request.language == "en");
        result->text = "Hello world.";
        result->chunks = 1;
        return !request.on_text ||
               (request.on_text("Hello") && request.on_text(result->text));
      }});
  HttpServer server("127.0.0.1", 0, nullptr, nullptr, tts, asr, {});
  std::string error;
  assert(server.start(&error));
  std::jthread worker([&] { server.run(); });
  {
    Client invalid(server.port(), "/v1/realtime", {}, "bad");
    assert(invalid.headers.starts_with("HTTP/1.1 400"));
  }
  {
    Client client(
        server.port(), "/v1/realtime?intent=transcription",
        Client::Frame(
            R"({"type":"session.update","session":{"type":"transcription","audio":{"input":{"transcription":{"model":"qwen3-asr","language":"en"},"turn_detection":null}}}})"));
    assert(client.headers.starts_with("HTTP/1.1 101"));
    assert(client.headers.find("s3pPLMBiTxaQ9kYGzzhZRbK+xOo=") !=
           std::string::npos);
    assert(client.headers.find("Connection: close") == std::string::npos);
    client.Event("session.created");
    client.Event("session.updated");
    std::string previous;
    for (int turn = 0; turn < 2; ++turn) {
      const auto encoded = EncodeAudioBase64(std::string(4800, '\0'));
      client.Text(R"({"type":"input_audio_buffer.append","audio":")" + encoded +
                  "\"}");
      client.Text(R"({"type":"input_audio_buffer.commit"})");
      const auto committed = client.Event("input_audio_buffer.committed");
      assert(committed.member_str("previous_item_id") == previous);
      previous = committed.member_str("item_id");
      client.Event("conversation.item.created");
      assert(client.Event("conversation.item.input_audio_transcription.delta")
                 .member_str("delta") == "Hello");
      assert(client.Event("conversation.item.input_audio_transcription.delta")
                 .member_str("delta") == " world.");
      assert(
          client.Event("conversation.item.input_audio_transcription.completed")
              .member_str("transcript") == "Hello world.");
    }
    client.Text(
        R"({"type":"session.update","session":{"audio":{"input":{"turn_detection":{"type":"semantic_vad"}}}}})");
    client.Event("error");
    client.Text(R"({"type":"input_audio_buffer.commit"})");
    client.Event("error");
    assert(asr_calls == 2);
  }
  {
    Client client(server.port(), "/v1/audio/speech/stream");
    client.Text(
        R"({"type":"session.config","voice":"vivian","response_format":"pcm","stream_audio":true,"split_granularity":"sentence"})");
    const std::string message = R"({"type":"input.text","text":"Hello é. "})";
    const auto split = message.find("é") + 1;
    client.Send(
        Client::Frame(std::string_view(message).substr(0, split), 1, false));
    client.Send(Client::Frame("ping", 9));
    assert(client.Receive() == std::make_pair(10U, std::string("ping")));
    client.Send(Client::Frame(std::string_view(message).substr(split), 0));
    auto first_start = client.Event("audio.start");
    assert(first_start.member_str("sentence_text") == "Hello é.");
    assert(first_start.find("sample_rate")->as_double() == 24000);
    const auto expected = EncodePcm16(std::vector<float>{-.5F, 0, .5F});
    assert(client.Receive() == std::make_pair(2U, expected));
    assert(client.Receive() == std::make_pair(2U, expected));
    client.Event("audio.done");
    client.Text(R"({"type":"input.done"})");
    client.Event("session.done");
    client.Text(
        R"({"type":"session.config","voice":"vivian","response_format":"pcm","stream_audio":true})");
    client.Text(R"({"type":"input.text","text":"Next utterance"})");
    client.Text(R"({"type":"input.done"})");
    client.Event("audio.start");
    client.Receive();
    client.Receive();
    client.Event("audio.done");
    client.Event("session.done");
    assert(tts_calls == 2);
    client.Send(Client::Frame("unmasked", 1, true, false));
    auto [opcode, close] = client.Receive();
    assert(opcode == 8 && close == std::string("\x03\xEA", 2));
  }
  {
    Client client(server.port(), "/v1/audio/speech/stream");
    client.Text(
        R"({"type":"session.config","voice":"vivian","response_format":"pcm","stream_audio":true})");
    client.Text(R"({"type":"input.text","text":"wait"})");
    client.Text(R"({"type":"input.done"})");
    client.Event("audio.start");
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!entered && std::chrono::steady_clock::now() < deadline)
      std::this_thread::yield();
    assert(entered);
    client.Send(Client::Frame(std::string("\x03\xE8", 2), 8));
    assert(client.Receive().first == 8);
    while (!cancelled && std::chrono::steady_clock::now() < deadline)
      std::this_thread::yield();
    assert(cancelled);
  }
  // Exercise closure before/while the consumer waits for its first message.
  // Every connection must release its worker and admission slot.
  for (int i = 0; i < 32; ++i) {
    Client client(server.port(), "/v1/audio/speech/stream");
    client.Send(Client::Frame(std::string("\x03\xE8", 2), 8));
    const auto reply = client.Receive();
    assert(reply.first == 8 && reply.second == std::string("\x03\xE8", 2));
  }
  {
    // Request-level aliases (#957): a configured alias synthesizes, an
    // unserved name is refused, both aliases are listed, and the realtime
    // handshake accepts the ASR alias.
    const auto aliased =
        HttpPost(server.port(), "/v1/audio/speech",
                 R"({"model":"tts-alias","input":"Hi","voice":"vivian"})");
    assert(aliased.starts_with("HTTP/1.1 200"));
    assert(HttpPost(server.port(), "/v1/audio/speech",
                    R"({"model":"tts-typo","input":"Hi","voice":"vivian"})")
               .starts_with("HTTP/1.1 400"));
    const auto models = HttpGet(server.port(), "/v1/models");
    assert(models.find("\"id\":\"tts-alias\"") != std::string::npos);
    assert(models.find("\"id\":\"asr-alias\"") != std::string::npos);
    const auto asr_alias =
        HttpGet(server.port(), "/v1/realtime?model=asr-alias");
    // Without the upgrade headers the handshake cannot complete, but the
    // model check must not reject the configured alias up front.
    assert(asr_alias.find("invalid_model") == std::string::npos);
    assert(HttpGet(server.port(), "/v1/realtime?model=asr-typo")
               .find("invalid_model") != std::string::npos);
  }
  server.stop();
  worker.join();
  {
    bool mismatch_rate = false;
    auto tts_44k = std::make_shared<TtsService>(TtsServiceOptions{
        .validate_model = false,
        .sample_rate = 44100,
        .model_id = "fish-drama-3",
        .voices = {"default"},
        .runner = [&](const auto& request, const auto&, auto* result, auto*) {
          result->sample_rate = mismatch_rate ? 24000 : 44100;
          result->code_groups = 10;
          result->samples = {-.25F, 0.0F, .25F};
          return !request.on_audio || request.on_audio(result->samples);
        }});
    HttpServer server_44k("127.0.0.1", 0, nullptr, nullptr, tts_44k, nullptr,
                          {});
    assert(server_44k.start(&error));
    std::jthread worker_44k([&] { server_44k.run(); });
    {
      Client client(server_44k.port(), "/v1/audio/speech/stream");
      client.Text(
          R"({"type":"session.config","model":"fish-drama-3","voice":"default","response_format":"pcm","stream_audio":true})");
      client.Text(R"({"type":"input.text","text":"Forty-four one."})");
      client.Text(R"({"type":"input.done"})");
      auto start = client.Event("audio.start");
      assert(start.find("sample_rate")->as_double() == 44100);
      const auto expected = EncodePcm16(std::vector<float>{-.25F, 0.0F, .25F});
      assert(client.Receive() == std::make_pair(2U, expected));
      client.Event("audio.done");
      client.Event("session.done");

      mismatch_rate = true;
      client.Text(R"({"type":"input.text","text":"Mismatch."})");
      client.Text(R"({"type":"input.done"})");
      assert(client.Event("audio.start").find("sample_rate")->as_double() ==
             44100);
      assert(client.Receive() == std::make_pair(2U, expected));
      assert(client.Event("error").member_str("message") == "invalid_audio");
    }
    server_44k.stop();
    worker_44k.join();
  }
  {
    gufo::ext::SynthesisRequest last_request;
    auto hybrid_tts = std::make_shared<TtsService>(TtsServiceOptions{
        .validate_model = false,
        .variant = gufo::ext::TtsVariant::kBase,
        .conditioning =
            gufo::ext::TtsConditioningCapabilities{
                .unconditioned = true,
                .require_voice = false,
                .default_voice = "default",
                .reference_audio = gufo::ext::TtsConditioningMode::kOptional,
                .reference_presets = true,
                .instructions = gufo::ext::TtsConditioningMode::kOptional,
            },
        .model_id = "fish-drama-3",
        .voices = {"default", "voice-clone"},
        .voice_presets = {{"narrator",
                           {.reference_audio = {.sample_rate = 24000,
                                                .channels = 1,
                                                .samples = {0.2F, -0.2F}},
                            .reference_text = "Narrator ref."}}},
        .runner = [&](const auto& request, const auto&, auto* result, auto*) {
          last_request = request;
          last_request.on_audio = {};
          result->sample_rate = 24000;
          result->code_groups = 10;
          result->samples = {-.25F, 0.0F, .25F};
          return !request.on_audio || request.on_audio(result->samples);
        }});
    HttpServer hybrid_server("127.0.0.1", 0, nullptr, nullptr, hybrid_tts,
                             nullptr, {});
    assert(hybrid_server.start(&error));
    std::jthread hybrid_worker([&] { hybrid_server.run(); });
    {
      Client client(hybrid_server.port(), "/v1/audio/speech/stream");
      client.Text(
          R"({"type":"session.config","model":"fish-drama-3","task_type":"CustomVoice","response_format":"pcm","stream_audio":true})");
      client.Text(R"({"type":"input.text","text":"Default voice."})");
      client.Text(R"({"type":"input.done"})");
      client.Event("audio.start");
      client.Receive();
      client.Event("audio.done");
      client.Event("session.done");
      assert(last_request.speaker == "default" &&
             last_request.reference_audio.samples.empty());

      client.Text(
          std::string(
              R"({"type":"session.config","model":"fish-drama-3","task_type":"Base","voice":"voice-clone","ref_audio":")") +
          std::string(kReferenceWav) +
          R"(","ref_text":"Clone ref.","response_format":"pcm","stream_audio":true})");
      client.Text(R"({"type":"input.text","text":"Cloned voice."})");
      client.Text(R"({"type":"input.done"})");
      client.Event("audio.start");
      client.Receive();
      client.Event("audio.done");
      client.Event("session.done");
      assert(last_request.speaker == "voice-clone" &&
             last_request.reference_audio.samples.size() == 4 &&
             last_request.reference_text == "Clone ref.");

      client.Text(
          R"({"type":"session.config","model":"fish-drama-3","voice":"narrator","response_format":"pcm","stream_audio":true})");
      client.Text(R"({"type":"input.text","text":"Preset voice."})");
      client.Text(R"({"type":"input.done"})");
      client.Event("audio.start");
      client.Receive();
      client.Event("audio.done");
      client.Event("session.done");
      assert(last_request.speaker == "narrator" &&
             last_request.reference_audio.samples.size() == 2 &&
             last_request.reference_text == "Narrator ref.");

      client.Text(
          std::string(
              R"({"type":"session.config","model":"fish-drama-3","voice":"narrator","ref_audio":")") +
          std::string(kReferenceWav) + R"(","ref_text":"conflict"})");
      assert(client.Event("error").member_str("message").find(
                 "unsupported_field") != std::string::npos);

      client.Text(
          R"({"type":"session.config","model":"fish-drama-3","task_type":"VoiceDesign","instructions":"warm"})");
      assert(client.Event("error").member_str("message").find("task_type") !=
             std::string::npos);
    }
    hybrid_server.stop();
    hybrid_worker.join();
  }
  RealtimeStreams();
  OpenWebUiVoiceCall();
  GoldenSequences();
  SegmenterMatchesFrozenCopy();
  RealtimeTurnsUseProviderRate();
  LiveTextStreams();
}
