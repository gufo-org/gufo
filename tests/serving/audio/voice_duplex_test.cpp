// A continuous provider behind the real WebSocket worker, with inference in
// AppendAudio. Each client event must be the next one, so a stray audio
// delta or error fails the test.
#undef NDEBUG
#include <atomic>
#include <cassert>
#include <cstddef>
#include <memory>
#include <semaphore>
#include <span>
#include <string>
#include <string_view>
#include <thread>

#include "src/serving/audio/cpp/audio_buffer.hpp"
#include "tests/support/audio_services.hpp"
#include "tests/support/audio_stream.hpp"
#include "tests/support/http_server.hpp"
#include "tests/support/websocket_client.hpp"

namespace {
using namespace gufo::server;

constexpr std::size_t kUnit = 1920;  // 80 ms, sent as two packets

/// The provider is inside a call until the test lets it go on.
struct Gate {
  std::binary_semaphore entered{0}, proceed{0};
  void Block() {
    entered.release();
    proceed.acquire();
  }
};

struct Script {
  Gate append, respond;
  std::atomic<int> interrupts{0};
  std::atomic<int> replies{0};
  std::string results;
};

class Duplex final : public VoiceConversation {
public:
  explicit Duplex(Script& script) : script_(script) {}
  bool Configure(const Settings& /*settings*/,
                 std::string* /*error*/) override {
    return true;
  }
  DuplexState duplex_state() const noexcept override {
    return ready_ ? DuplexState::kReplyReady : DuplexState::kListening;
  }
  std::size_t duplex_unit_samples() const noexcept override { return kUnit; }
  bool AppendAudio(std::span<const float> samples,
                   std::string* /*error*/) override {
    assert(!ready_);
    partial_ += samples.size();
    if (partial_ < kUnit)
      return true;
    partial_ -= kUnit;
    ready_ = true;
    if (++unit_ == 1)
      script_.append.Block();
    return true;
  }
  bool CommitAudio(std::size_t* /*samples*/, std::string* /*error*/) override {
    return false;
  }
  bool ClearAudio(std::string* /*error*/) override { return true; }
  bool audio_open() const override { return partial_ != 0; }
  bool AddUserText(std::string_view /*text*/, std::string* /*error*/) override {
    return false;
  }
  bool AddToolOutputs(std::span<const std::string> /*outputs*/,
                      std::string* /*error*/) override {
    return false;
  }
  bool AddToolOutput(std::string_view call_id, std::string_view output,
                     std::string* /*error*/) override {
    // The client answered in the middle of a unit.
    assert(partial_ == kUnit / 2);
    script_.results.append(call_id).append("=").append(output).append(";");
    return true;
  }
  bool Interrupt(std::string* /*error*/) override {
    ++script_.interrupts;
    ready_ = false;
    return true;
  }
  bool Respond(const Settings& /*settings*/, const Callbacks& callbacks,
               Reply* reply, std::string* /*error*/) override {
    ready_ = false;
    ++script_.replies;
    if (unit_ == 2) {
      script_.respond.Block();
      // Ends only if the poll sees the cancel. The test times out otherwise.
      while (!callbacks.cancelled())
        std::this_thread::yield();
      reply->cancelled = true;
    } else if (unit_ == 3) {
      reply->turn = Turn::kYielded;
      reply->calls = {{"lookup", "{}", "a"}, {"lookup", "{}", "b"}};
    } else if (unit_ == 4) {
      // Returns without another poll, so it never sees the cancel.
      script_.respond.Block();
      reply->calls = {{"lookup", "{}", "c"}};
    }
    return true;
  }
  bool TruncateReply(std::size_t /*samples*/, std::string* /*error*/) override {
    return false;
  }

private:
  Script& script_;
  std::size_t partial_{0};
  int unit_{0};
  bool ready_{false};
};
}  // namespace

int main() {
  Script script;
  auto asr = std::make_shared<AsrService>(AsrServiceOptions{
      .validate_model = false,
      .model_id = "duplex",
      .runner = [](const auto&, const auto&, auto*, auto*) { return false; },
      .voice = [&](std::uint32_t,
                   std::string*) -> std::unique_ptr<VoiceConversation> {
        return std::make_unique<Duplex>(script);
      }});
  HttpServer server("127.0.0.1", 0, nullptr, nullptr, nullptr, asr, {});
  std::string error;
  assert(server.start(&error));
  std::jthread worker([&] { server.run(); });
  {
    gufo::test::WebSocketClient client(server.port(), "/v1/realtime");
    auto created = client.Event("session.created");
    assert(created["session"]["duplex"].find("unit_samples")->as_double() ==
           kUnit);
    const auto packet = R"({"type":"input_audio_buffer.append","audio":")" +
                        EncodeAudioBase64(std::string(kUnit, '\0')) + "\"}";
    const auto unit = [&] {
      client.Text(packet);
      client.Text(packet);
    };
    const auto cancelled = [&](std::string_view reason) {
      auto done = client.Event("response.done");
      assert(done["response"].member_str("status") == "cancelled");
      assert(done["response"]["status_details"].member_str("reason") == reason);
    };
    // The reader answers this at once, so what was sent before it is queued.
    const auto queued = [&] {
      client.Text("[]");
      client.Event("error");
    };

    // A cancel during inference stops the reply before any of it is sent.
    unit();
    script.append.entered.acquire();
    client.Text(R"({"type":"response.cancel"})");
    queued();
    script.append.proceed.release();
    client.Event("response.created");
    cancelled("client_cancelled");
    assert(script.interrupts == 1 && script.replies == 0);

    // A cancel that names the reply reaches a running Respond.
    unit();
    const std::string id{
        client.Event("response.created")["response"].member_str("id")};
    script.respond.entered.acquire();
    client.Text(R"({"type":"response.cancel","response_id":")" + id + "\"}");
    queued();
    script.respond.proceed.release();
    cancelled("client_cancelled");

    const auto called = [&](std::string_view call) {
      client.Event("response.output_item.added");
      assert(client.Event("response.function_call_arguments.done")
                 .member_str("call_id") == call);
      client.Event("response.output_item.done");
    };
    const auto answer = [&](std::string_view call) {
      client.Text(
          R"({"type":"conversation.item.create","item":{"type":"function_call_output","output":"ok","call_id":")" +
          std::string(call) + "\"}}");
      client.Event("conversation.item.created");
    };

    // A yield still publishes its calls, and results match by ID.
    unit();
    client.Event("response.created");
    called("a");
    called("b");
    cancelled("turn_detected");
    assert(script.interrupts == 2 && script.replies == 2);
    client.Text(packet);
    answer("b");
    answer("a");
    assert(script.results == "b=ok;a=ok;");

    // So does a cancel that lands after the last poll of Respond.
    client.Text(packet);
    client.Event("response.created");
    script.respond.entered.acquire();
    client.Text(R"({"type":"response.cancel"})");
    queued();
    script.respond.proceed.release();
    called("c");
    cancelled("client_cancelled");
    assert(script.interrupts == 3 && script.replies == 3);
    client.Text(packet);
    answer("c");
    assert(script.results == "b=ok;a=ok;c=ok;");
  }
  server.stop();
}
