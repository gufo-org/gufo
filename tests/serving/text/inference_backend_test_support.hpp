#pragma once

// A server with the real InferenceBackend and scheduler around a scripted
// runner, for the inference_backend_test sources.

#include <array>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "src/formats/json/cpp/json.hpp"
#include "src/serving/text/inference_backend.hpp"
#include "tests/serving/api/http_server_test_support.hpp"
#include "tests/serving/metrics/metrics_values.hpp"
#include "tests/serving/text/text_generation_scheduler_test_support.hpp"
#include "tests/support/doctest.hpp"

namespace {

using gufo::server::InferenceBackend;
using Phase = gufo::ext::InitialOutputState;

/// A prompt is its decimal numbers, one token each. The first is the request's
/// label, which FakeControl's gates and events name.
class ScriptedRunner final : public AdapterRunner {
public:
  explicit ScriptedRunner(std::shared_ptr<FakeControl> control)
      : AdapterRunner(control), control_(std::move(control)) {}

  std::string name{"scripted"};
  Phase initial{Phase::kText};
  /// Raises while the backend prepares a prompt.
  std::function<void()> prepare;
  /// Runs before each decode advance, with the request's label and its
  /// cancellation check.
  std::function<void(TextRunnerToken,
                     const TextRunnerState::CancellationCheck&)>
      before_advance;

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    auto descriptor = AdapterRunner::Descriptor();
    descriptor.model_id = name;
    return descriptor;
  }
  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    if (prepare)
      prepare();
    std::istringstream words{std::string(text)};
    std::vector<TextRunnerToken> tokens;
    for (TextRunnerToken token = 0; words >> token;)
      tokens.push_back(token);
    return tokens;
  }
  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    std::string text;
    for (const auto& message : request.messages)
      text += message.content + " ";
    return Tokenize(text);
  }
  [[nodiscard]] Phase InitialOutputState(const ChatRequest&) const override {
    return initial;
  }
  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    if (before_advance) {
      const auto& fake = RequireFakeState(state);
      before_advance(fake.label, fake.cancelled);
    }
    AdapterRunner::Advance(state, token);
  }
  [[nodiscard]] TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      gufo::sampling::SamplerState& sampler) const override {
    auto step = AdapterRunner::DecodeStep(state, max_tokens, sampler);
    if (control_->multi_token_decode) {
      step.lookup_tokens = 2;
      step.lookup_accepted_tokens = 1;
    }
    return step;
  }

private:
  std::shared_ptr<FakeControl> control_;
};

/// A client's whole reply.
struct Reply {
  int status{0};
  std::string head;
  std::string body;

  [[nodiscard]] gufo::json::Value json() const {
    return gufo::json::parse(body);
  }
  /// The value of the response header `name`, or empty.
  [[nodiscard]] std::string header(std::string_view name) const {
    std::istringstream lines(head);
    for (std::string line; std::getline(lines, line);) {
      const auto colon = line.find(": ");
      if (colon != name.size())
        continue;
      if (std::equal(name.begin(), name.end(), line.begin(),
                     [](unsigned char a, unsigned char b) {
                       return std::tolower(a) == std::tolower(b);
                     }))
        return line.substr(colon + 2, line.size() - colon - 3);
    }
    return {};
  }
  /// The JSON events of a stream.
  [[nodiscard]] std::vector<gufo::json::Value> events() const {
    std::vector<gufo::json::Value> values;
    std::istringstream lines(body);
    for (std::string line; std::getline(lines, line);)
      if (line.starts_with("data: {"))
        values.push_back(gufo::json::parse(line.substr(6)));
    return values;
  }
};

inline Reply ParseReply(const std::string& bytes) {
  Reply reply;
  const auto end = bytes.find("\r\n\r\n");
  REQUIRE(end != std::string::npos);
  reply.head = bytes.substr(0, end + 2);
  reply.status = std::stoi(bytes.substr(bytes.find(' ') + 1, 3));
  reply.body = reply.header("transfer-encoding") == "chunked"
                   ? ChunkedBody(bytes)
                   : bytes.substr(end + 4);
  return reply;
}

struct ServeOptions {
  std::size_t sessions{1};
  TextSchedulerPolicy policy;
  gufo::ext::TextLoraOptions lora;
};

/// `control` and `runner` are set up before Start.
struct Serve {
  std::shared_ptr<FakeControl> control = std::make_shared<FakeControl>();
  std::shared_ptr<ScriptedRunner> runner =
      std::make_shared<ScriptedRunner>(control);
  std::shared_ptr<InferenceBackend> backend =
      std::make_shared<InferenceBackend>();
  std::unique_ptr<RunningServer> http;

  Serve() { control->incremental_text_is_exact = true; }

  void Start(const ServeOptions& options = {}) {
    std::string error;
    REQUIRE_MESSAGE(backend->load(runner, &error, options.sessions,
                                  options.policy, {}, {}, options.lora),
                    error);
    http = std::make_unique<RunningServer>(gufo::server::HttpServerOptions{},
                                           false, "127.0.0.1", backend);
  }
  [[nodiscard]] static std::string Request(std::string_view path,
                                           std::string_view body,
                                           std::string_view headers = {}) {
    return "POST " + std::string(path) + " HTTP/1.1\r\n" +
           std::string(headers) +
           "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" +
           std::string(body);
  }
  Reply Post(std::string_view path, std::string_view body,
             std::string_view headers = {}) {
    return ParseReply(http->Send(Request(path, body, headers)));
  }
  Reply Get(std::string_view path) {
    return ParseReply(
        http->Send("GET " + std::string(path) + " HTTP/1.1\r\n\r\n"));
  }
};

/// Polls `done` until it holds or the test's bound passes.
inline bool Eventually(const std::function<bool()>& done) {
  const auto deadline = std::chrono::steady_clock::now() + kTestTimeout;
  while (!done()) {
    if (std::chrono::steady_clock::now() >= deadline)
      return false;
    std::this_thread::yield();
  }
  return true;
}

/// One of the routes that generate text.
struct TextRoute {
  std::string_view path;
  std::string_view prompt_key;
  std::string_view limit_key;
  bool messages;
};

inline constexpr std::array<TextRoute, 4> kTextRoutes{{
    {"/v1/chat/completions", "messages", "max_tokens", true},
    {"/v1/completions", "prompt", "max_tokens", false},
    {"/v1/responses", "input", "max_output_tokens", false},
    {"/v1/messages", "messages", "max_tokens", true},
}};

/// A request for `prompt`; `extra` is more members, each after a comma.
inline std::string TextBody(const TextRoute& route, std::string_view prompt,
                            std::size_t max_tokens, bool stream = false,
                            std::string_view extra = {}) {
  std::string body =
      R"({"model":"scripted",")" + std::string(route.prompt_key) + "\":";
  const std::string text = "\"" + std::string(prompt) + "\"";
  body += route.messages ? R"([{"role":"user","content":)" + text + "}]" : text;
  body +=
      ",\"" + std::string(route.limit_key) + "\":" + std::to_string(max_tokens);
  if (stream)
    body += R"(,"stream":true)";
  return body + std::string(extra) + "}";
}

inline bool Prefilled(const FakeControl& control, TextRunnerToken label) {
  const auto events = control.Events();
  return EventIndex(events, EventKind::kPrefill, label) != events.size();
}

}  // namespace
