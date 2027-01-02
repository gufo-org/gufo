// Pictures, system messages and consumed items behind the real WebSocket
// worker. Each client event must be the next one, so a stray or repeated
// event fails the test.
#undef NDEBUG
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <semaphore>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "src/serving/audio/cpp/audio_buffer.hpp"
#include "tests/support/audio_services.hpp"
#include "tests/support/audio_stream.hpp"
#include "tests/support/doctest.hpp"
#include "tests/support/http_server.hpp"
#include "tests/support/websocket_client.hpp"

namespace {
using namespace gufo::server;
using Item = VoiceConversation::Item;
using Role = Item::Role;
using Detail = VoiceConversation::ImageDetail;

constexpr std::size_t kUnit = 1920;
constexpr auto kTestTimeout = std::chrono::seconds(10);

/// What a provider got. The test reads it once an event shows that the
/// worker is done with the call.
struct Record {
  std::vector<Item> items;
  std::vector<std::string> texts, outputs, instructions;
  int interrupts{0};
  /// The next step stops inside AppendAudio until the test goes on.
  std::atomic<bool> block{false};
  std::binary_semaphore entered{0}, proceed{0}, closed{0};
};

/// Implements what every provider must, and no item features.
class Plain : public VoiceConversation {
public:
  Plain(Record& record, bool continuous)
      : record_(record), continuous_(continuous) {}
  ~Plain() override { record_.closed.release(); }
  bool Configure(const Settings& settings, std::string* /*error*/) override {
    record_.instructions.push_back(settings.instructions);
    return true;
  }
  DuplexState duplex_state() const noexcept override {
    if (!continuous_)
      return DuplexState::kTurnBased;
    return ready_ ? DuplexState::kReplyReady : DuplexState::kListening;
  }
  std::size_t duplex_unit_samples() const noexcept override {
    return continuous_ ? kUnit : 0;
  }
  bool AppendAudio(std::span<const float> samples,
                   std::string* /*error*/) override {
    audio_ += samples.size();
    if (continuous_ && audio_ >= kUnit) {
      audio_ -= kUnit;
      if (record_.block.exchange(false)) {
        record_.entered.release();
        (void)record_.proceed.try_acquire_for(kTestTimeout);
      }
      Step();
    }
    return true;
  }
  bool CommitAudio(std::size_t* samples, std::string* /*error*/) override {
    *samples = std::exchange(audio_, 0);
    return *samples > 0;
  }
  bool ClearAudio(std::string* /*error*/) override {
    audio_ = 0;
    return true;
  }
  bool audio_open() const override { return audio_ != 0; }
  bool AddUserText(std::string_view text, std::string* /*error*/) override {
    record_.texts.emplace_back(text);
    return true;
  }
  bool AddToolOutputs(std::span<const std::string> outputs,
                      std::string* /*error*/) override {
    record_.outputs.insert(record_.outputs.end(), outputs.begin(),
                           outputs.end());
    return true;
  }
  bool AddToolOutput(std::string_view call_id, std::string_view output,
                     std::string* /*error*/) override {
    record_.outputs.push_back(std::string(call_id) + "=" + std::string(output));
    return true;
  }
  bool Interrupt(std::string* /*error*/) override {
    ++record_.interrupts;
    ready_ = false;
    return true;
  }
  bool Respond(const Settings& /*settings*/, const Callbacks& /*callbacks*/,
               Reply* reply, std::string* /*error*/) override {
    ready_ = false;
    if (!std::exchange(called_, true))
      reply->calls = {{"lookup", "{}", "call"}};
    return true;
  }
  bool TruncateReply(std::size_t /*samples*/, std::string* /*error*/) override {
    return false;
  }

protected:
  virtual void Step() { ready_ = !called_; }

  Record& record_;
  bool continuous_;
  bool ready_{false};
  bool called_{false};

private:
  std::size_t audio_{0};
};

/// Holds two items until its next step reads both. Speaks when one of them
/// says so, and is silent otherwise.
class Featured final : public Plain {
public:
  using Plain::Plain;
  ItemFeatures item_features() const noexcept override {
    return {.images = true, .system_messages = true, .consumed = true};
  }
  bool AddItem(const Item& item, std::string* error) override {
    if (waiting_.size() == 2) {
      *error = "two items wait already";
      return false;
    }
    record_.items.push_back(item);
    waiting_.push_back(item);
    return true;
  }
  std::vector<std::string> TakeConsumedItems() override {
    return std::exchange(read_, {});
  }
  bool Respond(const Settings& settings, const Callbacks& callbacks,
               Reply* reply, std::string* error) override {
    if (!continuous_)
      Step();
    return Plain::Respond(settings, callbacks, reply, error);
  }

private:
  void Step() override {
    for (const auto& item : waiting_) {
      for (const auto& part : item.parts)
        ready_ |= part.text == "speak";
      read_.push_back(item.id);
    }
    waiting_.clear();
  }

  std::vector<Item> waiting_;
  std::vector<std::string> read_;
};

/// A server whose conversations are `Provider`s, and one client of it.
template<class Provider>
class Served {
public:
  explicit Served(bool continuous = true)
      : asr_(std::make_shared<AsrService>(AsrServiceOptions{
            .validate_model = false,
            .model_id = "items",
            .runner = [](const auto&, const auto&, auto*,
                         auto*) { return false; },
            .voice = [this, continuous](std::uint32_t, std::string*)
                -> std::unique_ptr<VoiceConversation> {
              return std::make_unique<Provider>(record, continuous);
            }})),
        server_("127.0.0.1", 0, nullptr, nullptr, nullptr, asr_, {}) {
    std::string error;
    REQUIRE(server_.start(&error));
    worker_ = std::jthread([this] { server_.run(); });
    Connect();
  }
  ~Served() {
    client.reset();
    server_.stop();
  }
  void Connect() {
    client = std::make_unique<gufo::test::WebSocketClient>(server_.port(),
                                                           "/v1/realtime");
    session = client->Event("session.created")["session"];
  }

  void Unit() {
    client->Text(R"({"type":"input_audio_buffer.append","audio":")" +
                 EncodeAudioBase64(std::string(kUnit * 2, '\0')) + "\"}");
  }
  void Create(std::string_view item) {
    client->Text(R"({"type":"conversation.item.create","event_id":"sent",)"
                 R"("item":)" +
                 std::string(item) + "}");
  }
  void Created(std::string_view id) {
    CHECK(client->Event("conversation.item.created")["item"].member_str("id") ==
          id);
  }
  void Consumed(std::string_view id) {
    CHECK(client->Event("conversation.item.consumed").member_str("item_id") ==
          id);
  }
  std::string Error() {
    auto error = client->Event("error");
    return std::string(error["error"].member_str("message"));
  }
  /// The worker answers this in order, so nothing else was sent before it.
  void Quiet() {
    client->Text(R"({"type":"unknown"})");
    CHECK(Error().find("unsupported") != std::string::npos);
  }

  Record record;
  std::unique_ptr<gufo::test::WebSocketClient> client;
  gufo::json::Value session;

private:
  std::shared_ptr<AsrService> asr_;
  HttpServer server_;
  std::jthread worker_;
};

std::string Message(std::string_view id, std::string_view role,
                    std::string_view content) {
  return R"({"type":"message","id":")" + std::string(id) + R"(","role":")" +
         std::string(role) + R"(","content":[)" + std::string(content) + "]}";
}
std::string Text(std::string_view text) {
  return R"({"type":"input_text","text":")" + std::string(text) + "\"}";
}
std::string Picture(std::string_view file, std::string_view rest = "") {
  return R"({"type":"input_image","image_url":"data:image/jpeg;base64,)" +
         EncodeAudioBase64(file) + "\"" + std::string(rest) + "}";
}
std::string Bytes(const VoiceConversation::ItemPart& part) {
  return {part.image.begin(), part.image.end()};
}
}  // namespace

TEST_CASE("pictures arrive encoded in order with their detail") {
  Served<Featured> served;
  auto& features = served.session["item_features"];
  CHECK(served.session.find("duplex") != nullptr);
  CHECK(features.find("images")->as_bool());
  CHECK(features.find("system_messages")->as_bool());
  CHECK(features.find("consumed")->as_bool());

  served.Create(Message(
      "m", "user",
      Text("before") + "," + Picture("one", R"(,"detail":"low")") + "," +
          Text("between") + "," + Picture("two", R"(,"detail":"original")") +
          "," + Picture("three")));
  auto created = served.client->Event("conversation.item.created");
  // The client has the files, so they do not come back.
  CHECK(created["item"]["content"].size() == 5);
  CHECK(created.dump().find("image_url") == std::string::npos);
  REQUIRE(served.record.items.size() == 1);
  const auto& item = served.record.items[0];
  CHECK(item.id == "m");
  CHECK(item.role == Role::kUser);
  CHECK(item.call_id.empty());
  REQUIRE(item.parts.size() == 5);
  CHECK(item.parts[0].text == "before");
  CHECK(Bytes(item.parts[1]) == "one");
  CHECK(item.parts[1].detail == Detail::kLow);
  CHECK(item.parts[2].text == "between");
  CHECK(Bytes(item.parts[3]) == "two");
  CHECK(item.parts[3].detail == Detail::kHigh);
  CHECK(Bytes(item.parts[4]) == "three");
  CHECK(item.parts[4].detail == Detail::kAuto);
}

TEST_CASE("a silent step reports its items once and a reply comes after") {
  Served<Featured> served;
  served.Create(Message("a", "user", Picture("frame")));
  served.Created("a");
  served.Create(Message("b", "system", Text("the job finished")));
  served.Created("b");
  served.Quiet();
  served.Unit();
  served.Consumed("a");
  served.Consumed("b");
  served.Unit();
  served.Quiet();
  CHECK(served.record.items[1].role == Role::kSystem);
  CHECK(served.record.items[1].parts[0].text == "the job finished");
  CHECK(served.record.instructions.empty());

  served.Create(Message("c", "user", Text("speak")));
  served.Created("c");
  served.Unit();
  served.Consumed("c");
  served.client->Event("response.created");
  served.client->Event("response.output_item.added");
  served.client->Event("response.function_call_arguments.done");
  served.client->Event("response.output_item.done");
  served.client->Event("response.done");

  // A result is reported by its item ID, not by its call ID.
  served.Create(R"({"type":"function_call_output","id":"d","call_id":"call",)"
                R"("output":"sunny"})");
  served.Created("d");
  served.Unit();
  served.Consumed("d");
  served.Quiet();
  const auto& result = served.record.items.back();
  CHECK(result.role == Role::kTool);
  CHECK(result.call_id == "call");
  CHECK(result.parts[0].text == "sunny");
}

TEST_CASE("a refused item can be sent again") {
  Served<Featured> served;
  for (const std::string_view id : {"a", "b"}) {
    served.Create(Message(id, "user", Picture("frame")));
    served.Created(id);
  }
  const auto late = Message("c", "user", Picture("late"));
  served.Create(late);
  auto refused = served.client->Event("error");
  CHECK(refused["error"].member_str("message") == "two items wait already");
  CHECK(refused["error"].member_str("event_id") == "sent");
  served.Unit();
  served.Consumed("a");
  served.Consumed("b");
  served.Create(late);
  served.Created("c");
  served.Unit();
  served.Consumed("c");
  CHECK(served.record.items.size() == 3);
}

TEST_CASE("bad pictures reach no provider and leave the session open") {
  Served<Featured> served;
  const std::vector<std::pair<std::string, std::string>> cases{
      {R"({"type":"input_image","image_url":"https://example.com/a.png"})",
       "not fetched"},
      {R"({"type":"input_image","image_url":"data:image/png;base64,A"})",
       "valid base64"},
      {R"({"type":"input_image","image_url":"data:image/gif;base64,AQID"})",
       "PNG, JPEG or WebP"},
      {Picture("frame", R"(,"detail":"best")"), "detail must be"},
  };
  for (const auto& [part, reason] : cases) {
    served.Create(Message("m", "user", Text("look") + "," + part));
    CHECK(served.Error().find(reason) != std::string::npos);
  }
  CHECK(served.record.items.empty());
  served.Create(Message("m", "user", Picture("frame")));
  served.Created("m");
}

TEST_CASE("a picture can fill a message but not exceed it") {
  Served<Featured> served;
  const std::string large(3'000'000, 'x');
  served.Create(Message("m", "user", Picture(large)));
  served.Created("m");
  CHECK(Bytes(served.record.items[0].parts[0]) == large);

  // The server may stop reading before it has the whole message.
  const auto over =
      gufo::test::WebSocketClient::Frame(std::string((4U << 20) + 1, ' '));
  served.client->Send(std::string_view(over).substr(0, 14));
  const auto [opcode, payload] = served.client->Receive();
  CHECK(opcode == 8);
  CHECK(payload.substr(0, 2) == "\x03\xf1");  // 1009, message too big
  CHECK(served.record.items.size() == 1);
}

TEST_CASE("interrupting and clearing keep accepted items") {
  Served<Featured> served;
  served.Create(Message("a", "user", Picture("frame")));
  served.Created("a");
  served.client->Text(R"({"type":"response.cancel"})");
  served.client->Text(R"({"type":"input_audio_buffer.clear"})");
  served.client->Event("input_audio_buffer.cleared");
  CHECK(served.record.interrupts == 1);
  served.Unit();
  served.Consumed("a");

  // A cancel during the step that reads an item does not lose the event.
  served.Create(Message("b", "user", Text("speak")));
  served.Created("b");
  served.record.block = true;
  served.Unit();
  REQUIRE(served.record.entered.try_acquire_for(kTestTimeout));
  served.client->Text(R"({"type":"response.cancel"})");
  // The reader answers this at once, so the cancel is queued.
  served.client->Text("[]");
  served.Error();
  served.record.proceed.release();
  served.Consumed("b");
  served.client->Event("response.created");
  auto done = served.client->Event("response.done");
  CHECK(done["response"].member_str("status") == "cancelled");
  served.Quiet();
}

TEST_CASE("a session can close while an item waits") {
  Served<Featured> served;
  served.Create(Message("a", "user", Picture("frame")));
  served.Created("a");
  served.record.block = true;
  served.Unit();
  REQUIRE(served.record.entered.try_acquire_for(kTestTimeout));
  served.client.reset();
  served.record.proceed.release();
  REQUIRE(served.record.closed.try_acquire_for(kTestTimeout));

  // The next session knows nothing of it.
  served.Connect();
  served.Unit();
  served.Quiet();
  served.Create(Message("a", "user", Picture("frame")));
  served.Created("a");
}

TEST_CASE("a turn-based provider can have the features") {
  Served<Featured> served(false);
  CHECK(served.session.find("duplex") == nullptr);
  CHECK(served.session.find("item_features") != nullptr);
  served.Create(Message("a", "user", Picture("frame")));
  served.Created("a");
  served.Create(
      R"({"type":"function_call_output","id":"r","call_id":"x","output":"1"})");
  served.Created("r");
  served.Create(Message("b", "system", Text("note")));
  served.Created("b");
  // Its results still come as a batch.
  CHECK(served.record.outputs == std::vector<std::string>{"1"});
  CHECK(served.record.items.size() == 2);
  served.client->Text(R"({"type":"response.create"})");
  served.client->Event("response.created");
  served.Consumed("a");
  served.Consumed("b");
  served.client->Event("response.output_item.added");
}

TEST_CASE("a provider without the features behaves as before") {
  for (const bool continuous : {true, false}) {
    CAPTURE(continuous);
    Served<Plain> served(continuous);
    CHECK(served.session.find("item_features") == nullptr);
    served.Create(Message("a", "user", Picture("frame")));
    CHECK(served.Error() == "unsupported content part field: image_url");
    served.Create(Message("b", "user", Text("one ") + "," + Text("two")));
    served.Created("b");
    CHECK(served.record.texts == std::vector<std::string>{"one two"});
    served.Create(Message("c", "system", Text("Be brief.")));
    served.Created("c");
    CHECK(served.record.instructions == std::vector<std::string>{"Be brief."});
    if (continuous)
      served.Unit();
    else
      served.client->Text(R"({"type":"response.create"})");
    served.client->Event("response.created");
    const auto call =
        served.client->Event("response.output_item.added")["item"];
    served.client->Event("response.function_call_arguments.done");
    served.client->Event("response.output_item.done");
    served.client->Event("response.done");
    const auto id = call.member_str("call_id");
    served.Create(R"({"type":"function_call_output","id":"d","output":"ok",)"
                  R"("call_id":")" +
                  id + "\"}");
    served.Created("d");
    if (!continuous) {
      served.client->Text(R"({"type":"response.create"})");
      served.client->Event("response.created");
      served.client->Event("response.done");
    }
    served.Quiet();
    CHECK(served.record.outputs ==
          std::vector<std::string>{continuous ? "call=ok" : "ok"});
  }
}
