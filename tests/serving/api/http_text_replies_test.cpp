// Whole replies, streams and log lines of the text routes that can stream:
// Chat Completions, Completions, Responses and Messages. A scripted model
// gives its pieces, results and failures; the replies are compared with
// http_text_replies.golden. `--record` prints a new one.
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "src/runtime/model/prompt_too_long.hpp"
#include "src/serving/text/logprobs.hpp"
#include "tests/serving/api/http_replies_server.hpp"
#include "tests/support/text/text_generation_backend.hpp"

namespace {

using namespace gufo::http_replies;

namespace ext = gufo::ext;
namespace server = gufo::server;
using Backend = server::TextGenerationBackend;
using Code = server::TextGenerationErrorCode;
using Format = gufo::sampling::JsonConstraint::ToolFormat;

/// What the model does with one request.
struct Script {
  std::vector<std::string> pieces{"hel", "lo"};
  Backend::Result result = Plain();
  Backend::InitialOutputState initial{Backend::InitialOutputState::kContent};
  std::optional<Format> tools;
  std::vector<Backend::PromptProgress> progress;
  bool logprobs{false};
  /// Raises before the request is admitted.
  std::function<void()> refuse;
  /// Raises already when the route asks how the output starts.
  std::function<void()> refuse_state;
  /// Raises after `fail_after` pieces.
  std::function<void()> fail;
  std::size_t fail_after{0};
  /// Waits after `hold_after` pieces until the request is cancelled.
  std::optional<std::size_t> hold_after;

  static Backend::Result Plain() {
    Backend::Result result;
    result.prompt_tokens = 7;
    result.completion_tokens = 2;
    result.prefill_tokens = 7;
    result.prefill_ms = 14;
    result.decode_ms = 4;
    result.ttft_ms = 15;
    return result;
  }
};

class ScriptedRequest final : public Backend::GenerationRequest {
public:
  ScriptedRequest(Script script, Backend::CancellationCheck cancelled,
                  std::atomic<int>& held)
      : script_(std::move(script)),
        cancelled_(std::move(cancelled)),
        held_(held) {}

  Backend::Result Wait(const Backend::TokenCallback& on_token,
                       const Backend::ProgressCallback& on_progress,
                       const Backend::StartCallback& on_start) override {
    auto result = script_.result;
    const auto stopped = [&] {
      result.cancelled = true;
      result.finish_reason = Backend::FinishReason::kCancelled;
      return result;
    };
    for (const auto& progress : script_.progress)
      if (on_progress && !on_progress(progress))
        return stopped();
    if (!script_.fail && on_start && !on_start())
      return stopped();
    for (std::size_t i = 0; i <= script_.pieces.size(); ++i) {
      if (script_.fail && i == script_.fail_after)
        script_.fail();
      if (script_.hold_after == i) {
        ++held_;
        while (!cancel_ && !(cancelled_ && cancelled_()))
          std::this_thread::yield();
        return stopped();
      }
      if (i == script_.pieces.size())
        break;
      const std::string& piece = script_.pieces[i];
      result.text += piece;
      result.piece_ends.push_back(result.text.size());
      server::DecodedLogprobs logprobs;
      logprobs.entries = {{.id = 11, .token = piece, .logprob = -0.25},
                          {.id = 12, .token = "\"\xff", .logprob = -1.5}};
      if (script_.logprobs)
        result.logprobs.push_back(logprobs);
      if (on_token &&
          !on_token({piece, script_.logprobs ? &logprobs : nullptr}))
        return stopped();
    }
    return result;
  }
  void Cancel() noexcept override { cancel_ = true; }
  std::optional<Format> ToolFormat() const override { return script_.tools; }

private:
  Script script_;
  Backend::CancellationCheck cancelled_;
  std::atomic<int>& held_;
  std::atomic<bool> cancel_{false};
};

class ScriptedBackend final : public Backend {
public:
  std::string model_id() const override { return "scripted"; }
  bool ready() const override { return true; }
  std::uint32_t max_context() const override { return 4096; }
  bool device_lost() const override { return lost; }
  RequestCapabilities request_capabilities() const override {
    return {.images = true, .lora_count = 2};
  }
  InitialOutputState initial_output_state(
      const server::ChatRequest&) const override {
    if (script.refuse_state)
      script.refuse_state();
    return script.initial;
  }
  std::shared_ptr<GenerationRequest> start_chat(
      const server::ChatRequest& chat, std::size_t max_tokens,
      const gufo::sampling::SamplingConfig& sampling,
      const CancellationCheck& cancelled, bool stream) override {
    transcript << "asked: messages=" << chat.messages.size()
               << " tools=" << chat.tools.size() << " tokens=" << max_tokens
               << " temperature=" << sampling.temperature
               << " logprobs=" << sampling.logprobs.has_value()
               << " format=" << (chat.response_format != nullptr) << " effort="
               << (chat.reasoning.effort
                       ? static_cast<int>(*chat.reasoning.effort)
                       : -1)
               << " enabled=" << chat.reasoning.enabled.value_or(false) << '/'
               << chat.reasoning.enabled.has_value()
               << " progress=" << chat.return_progress << " stream=" << stream
               << '\n';
    return Start(cancelled);
  }
  std::shared_ptr<GenerationRequest> start_complete(
      std::string_view prompt, std::size_t max_tokens,
      const gufo::sampling::SamplingConfig& sampling,
      const CancellationCheck& cancelled, bool stream, bool ignore_eos,
      std::string_view client, const std::vector<std::string>& stops,
      bool progress, bool, bool, bool,
      std::span<const ext::TextLoraScale> lora) override {
    transcript << "asked: prompt=" << prompt << " tokens=" << max_tokens
               << " logprobs=" << sampling.logprobs.has_value()
               << " stream=" << stream << " ignore_eos=" << ignore_eos
               << " client=" << client << " stops=" << stops.size()
               << " progress=" << progress << " lora=" << lora.size() << '\n';
    return Start(cancelled);
  }
  Result chat(const server::ChatRequest&, std::size_t,
              const gufo::sampling::SamplingConfig&, const CancellationCheck&,
              const TokenCallback&) override {
    throw std::logic_error("the routes start their requests");
  }

  Result complete(std::string_view, std::size_t,
                  const gufo::sampling::SamplingConfig&,
                  const CancellationCheck&, const TokenCallback&,
                  std::string_view, const std::vector<std::string>&, bool, bool,
                  bool) override {
    throw std::logic_error("the routes start their requests");
  }

  std::size_t count_tokens(std::string_view text) const override {
    return text.size();
  }

  Script script;
  std::atomic<int> held{0};
  std::atomic<bool> lost{false};

private:
  std::shared_ptr<GenerationRequest> Start(const CancellationCheck& cancelled) {
    if (script.refuse)
      script.refuse();
    return std::make_shared<ScriptedRequest>(script, cancelled, held);
  }
};

struct Route {
  std::string_view path;
  /// The members every request needs.
  std::string_view members;
};
constexpr Route kChat{"/v1/chat/completions",
                      R"("messages":[{"role":"user","content":"hi"}])"};
constexpr Route kCompletions{"/v1/completions", R"("prompt":"hi")"};
constexpr Route kResponses{"/v1/responses", R"("input":"hi")"};
constexpr Route kMessages{
    "/v1/messages",
    R"("max_tokens":16,"messages":[{"role":"user","content":"hi"}])"};
constexpr Route kRoutes[] = {kChat, kCompletions, kResponses, kMessages};

std::string Body(const Route& route, std::string_view extra, bool stream) {
  return "{" + std::string(route.members) + std::string(extra) +
         (stream ? R"(,"stream":true})" : "}");
}

/// A reply without the headers that every reply carries, which
/// http_replies_test records.
std::string Short(std::string reply) {
  return Visible(Replace(
      Stable(std::move(reply)),
      "\r\n(Access-Control-[^\r]*|X-Request-Id: [^\r]*|Date: [^\r]*)", ""));
}

void Post(const Served& served, std::string_view name, std::string_view path,
          const std::string& body) {
  transcript << "--- " << name << ": POST " << path << '\n'
             << Short(served.Raw("POST " + std::string(path) +
                                 " HTTP/1.1\r\nHost: test\r\nContent-Length: " +
                                 std::to_string(body.size()) + "\r\n\r\n" +
                                 body));
}

/// The script's reply on `route`, whole and as a stream.
void Both(const Served& served, std::string_view name, const Route& route,
          std::string_view extra = {}) {
  Post(served, name, route.path, Body(route, extra, false));
  Post(served, std::string(name) + " stream", route.path,
       Body(route, extra, true));
}

constexpr std::string_view kChatTools =
    R"(,"tools":[{"type":"function","function":{"name":"look","description":null,"parameters":{"type":"object","properties":{"at":{"type":"string"}}}}}])";
constexpr std::string_view kResponsesTools =
    R"(,"tools":[{"type":"function","name":"look","parameters":{"type":"object","properties":{"at":{"type":"string"}}}}])";
constexpr std::string_view kMessagesTools =
    R"(,"tools":[{"name":"look","input_schema":{"type":"object","properties":{"at":{"type":"string"}}}}])";

std::string Call(std::string_view at) {
  return "<tool_call>\n<function=look>\n<parameter=at>\n" + std::string(at) +
         "\n</parameter>\n</function>\n</tool_call>";
}

/// `text` cut into pieces of three bytes, also within a character.
std::vector<std::string> Cut(std::string_view text) {
  std::vector<std::string> pieces;
  for (; !text.empty();
       text.remove_prefix(std::min<std::size_t>(3, text.size())))
    pieces.emplace_back(text.substr(0, 3));
  return pieces;
}

void Outputs() {
  const auto backend = std::make_shared<ScriptedBackend>();
  const Served served(Make({.text = backend}));
  const auto run = [&](std::string_view name, Script script,
                       std::string_view extra = {}) {
    backend->script = std::move(script);
    for (const Route& route : kRoutes)
      Both(served, name, route, extra);
  };
  using Finish = Backend::FinishReason;
  Section("text output");
  run("plain", {});
  run("nothing", {.pieces = {}});
  run("empty pieces", {.pieces = {"", "a", "", "b", ""}});
  run("characters in parts",
      {.pieces = {"\xe2", "\x82", "\xac", "\xf0\x9f", "\x98\x80"}});
  run("not UTF-8", {.pieces = {"a\xff", "b\xe2\x82"}});
  run("control bytes", {.pieces = {std::string("a\0b", 3), "\x1b\"\\\n"}});
  for (const auto& [name, reason] :
       {std::pair{"length", Finish::kLength},
        std::pair{"stop sequence", Finish::kStopSequence},
        std::pair{"cancelled", Finish::kCancelled}}) {
    Script script;
    script.result.finish_reason = reason;
    if (reason == Finish::kStopSequence)
      script.result.stop_sequence = "end\"";
    script.result.cancelled = reason == Finish::kCancelled;
    run(name, script);
  }
  Script counted;
  counted.result.cached_prompt_tokens = 5;
  counted.result.prefill_tokens = 2;
  counted.result.reasoning_tokens = 1;
  counted.result.draft_rounds = 3;
  counted.result.draft_tokens = 9;
  counted.result.draft_accepted_tokens = 4;
  run("counters", counted);
  run("usage", counted, R"(,"stream_options":{"include_usage":true})");
  run("no usage", counted, R"(,"stream_options":{"include_usage":false})");
  run("progress",
      {.progress = {{.total = 7, .cache = 5, .processed = 5, .time_ms = 1},
                    {.total = 7, .cache = 5, .processed = 7, .time_ms = 2}}},
      R"(,"return_progress":true)");
  run("client id", {}, R"(,"user":"someone")");

  Section("reasoning");
  using State = Backend::InitialOutputState;
  for (const auto& [name, state] :
       {std::pair{"starts in content", State::kContent},
        std::pair{"starts in reasoning", State::kReasoning},
        std::pair{"content after reasoning", State::kContentAfterReasoning}}) {
    for (const std::string_view text :
         {"<think>why</think>\n\nso", "why\n</think>\n\nso", "why", "</think>",
          "<think>", "a <think> b </think> c </think> d"}) {
      transcript << "text: " << Visible(text);
      run(name, {.pieces = Cut(text), .initial = state});
    }
  }
  run("effort", {}, R"(,"reasoning_effort":"low")");
  run("bad effort", {}, R"(,"reasoning_effort":"huge")");
  run("reasoning object", {}, R"(,"reasoning":{"effort":"low"})");
  run("thinking", {}, R"(,"thinking":{"type":"enabled","budget_tokens":1024})");
  run("template switch", {},
      R"(,"chat_template_kwargs":{"enable_thinking":false})");
}

void Probabilities() {
  Section("logprobs");
  const auto backend = std::make_shared<ScriptedBackend>();
  const Served served(Make({.text = backend}));
  for (const auto& pieces : std::vector<std::vector<std::string>>{
           {"hel", "lo"}, {"<think>a", "</think>", "b\xe2", "\x82\xac"}, {}}) {
    backend->script = {.pieces = pieces, .logprobs = true};
    for (const std::string_view extra :
         {R"(,"logprobs":true)", R"(,"logprobs":true,"top_logprobs":2)",
          R"(,"logprobs":2)", R"(,"logprobs":false)", R"(,"top_logprobs":2)",
          R"(,"top_logprobs":2,"include":["message.output_text.logprobs"])"})
      for (const Route& route : kRoutes) {
        transcript << "extra: " << extra << '\n';
        Both(served, "logprobs", route, extra);
      }
  }
}

void Tools() {
  Section("tool calls");
  const auto backend = std::make_shared<ScriptedBackend>();
  const Served served(Make({.text = backend}));
  const std::pair<Route, std::string_view> routes[] = {
      {kChat, kChatTools},
      {kResponses, kResponsesTools},
      {kMessages, kMessagesTools}};
  const std::string texts[] = {
      Call("a \"b\""),
      "first " + Call("x"),
      Call("x") + "\n" + Call("y"),
      Call("x") + " after",
      "<think>why</think>" + Call("x"),
      "<tool_call>\n<function=look>\n<parameter=at>\nnever closed",
      "<tool_call>\n<function=other>\n</function>\n</tool_call>",
      "<tool_call>\n{\"name\":\"look\",\"arguments\":{\"at\":\"x\"}}\n"
      "</tool_call>",
      "<tool_call> is only text",
      Call("\xe2\x82\xac\n<b>")};
  for (const auto tools :
       {std::optional<Format>(), std::optional(Format::kQwen),
        std::optional(Format::kJson)}) {
    transcript << "dialect: "
               << (tools ? ext::BuiltinToolDialectId(*tools) : "none") << '\n';
    for (const std::string& text : texts) {
      transcript << "text: " << Visible(text);
      Script script{.pieces = Cut(text), .tools = tools};
      for (const auto& [route, extra] : routes) {
        backend->script = script;
        Both(served, "tools", route, extra);
      }
    }
  }
  backend->script = {.pieces = Cut(Call("x")), .tools = Format::kQwen};
  for (const std::string_view choice : {"auto", "none", "required"})
    Both(served, "choice " + std::string(choice), kChat,
         std::string(kChatTools) + R"(,"tool_choice":")" + std::string(choice) +
             "\"");
  Both(served, "named choice", kChat,
       std::string(kChatTools) +
           R"(,"tool_choice":{"type":"function","function":{"name":"look"}})");
  Both(served, "any choice", kMessages,
       std::string(kMessagesTools) + R"(,"tool_choice":{"type":"any"})");
  Both(served, "one at a time", kChat,
       std::string(kChatTools) + R"(,"parallel_tool_calls":false)");
  // A cancelled reply is whatever the model wrote until then, also when the
  // client asked for a call.
  Script cancelled{.tools = Format::kQwen};
  cancelled.result.finish_reason = Backend::FinishReason::kCancelled;
  cancelled.result.cancelled = true;
  for (const std::string& text :
       {std::string("so far"), Call("x"), "first " + Call("x"),
        std::string("<tool_call>\n<function=look>\n<parameter=at>\nnev"),
        std::string("<tool_call>\n<fun")}) {
    transcript << "text: " << Visible(text);
    cancelled.pieces = Cut(text);
    backend->script = cancelled;
    for (const auto& [route, extra] : routes)
      Both(served, "cancelled", route, extra);
    for (const auto& [route, extra] : {routes[0], routes[1]})
      Both(served, "cancelled, required", route,
           std::string(extra) + R"(,"tool_choice":"required")");
    Both(served, "cancelled, any", kMessages,
         std::string(kMessagesTools) + R"(,"tool_choice":{"type":"any"})");
    Both(served, "cancelled", kCompletions);
  }
  backend->script = {.pieces = Cut(Call("x")), .tools = Format::kQwen};
  // The model answers a request without tools with a call.
  for (const Route& route : kRoutes)
    Both(served, "undeclared", route);
}

/// Requests with members beyond the text itself.
void Requests() {
  Section("requests");
  const auto backend = std::make_shared<ScriptedBackend>();
  const Served served(Make({.text = backend}));
  // What strict clients of Chat Completions send, see #2422.
  const std::string strict = R"({"model":"scripted","messages":[
    {"role":"system","content":"be brief"},
    {"role":"user","content":[{"type":"text","text":"hi"}]},
    {"role":"assistant","content":null,"tool_calls":[{"id":"call_1",
      "type":"function","function":{"name":"look","arguments":"{}"},
      "thought":"why"}]},
    {"role":"tool","tool_call_id":"call_1","content":"seen",
      "is_error":false}],"max_completion_tokens":256,"temperature":0.3,
    "tool_choice":"auto","response_format":{"type":"json_schema",
      "json_schema":{"name":"structured_output","strict":true,"schema":{
      "type":"object","properties":{"result":{"type":"string"}},
      "required":["result"],"additionalProperties":false}}})" +
                             std::string(kChatTools);
  for (const std::string_view extra :
       {"}", R"(,"reasoning_effort":"low"})",
        R"(,"stream":true,"stream_options":{"include_usage":true}})"})
    Post(served, "strict client", kChat.path, strict + std::string(extra));
  const std::string_view extras[] = {
      R"(,"model":"scripted")",
      R"(,"model":"")",
      R"(,"model":7)",
      R"(,"n":1)",
      R"(,"n":2)",
      R"(,"stop":["a","b"])",
      R"(,"stop":7)",
      R"(,"temperature":0.5,"top_p":0.9,"seed":1)",
      R"(,"temperature":-1)",
      R"(,"max_tokens":3)",
      R"(,"max_tokens":0)",
      R"(,"max_output_tokens":3)",
      R"(,"max_completion_tokens":3)",
      R"(,"response_format":{"type":"json_object"})",
      R"(,"response_format":{"type":"xml"})",
      R"(,"text":{"format":{"type":"json_object"}})",
      R"(,"previous_response_id":"resp_1")",
      R"(,"store":true)",
      R"(,"store":false)",
      R"(,"background":true)",
      R"(,"instructions":"be brief")",
      R"(,"system":"be brief")",
      R"(,"metadata":{"a":"b"})",
      R"(,"echo":true)",
      R"(,"suffix":"x")",
      R"(,"best_of":2)",
      R"(,"ignore_eos":true)",
      R"(,"lora":[{"id":0,"scale":0.5}])",
      R"(,"lora":[{"id":9,"scale":0.5}])",
      R"(,"stream":1)",
      R"(,"stream_options":7)",
      R"(,"draft_x":1)",
      R"(,"timings_per_token":true)"};
  for (const std::string_view extra : extras) {
    transcript << "extra: " << extra << '\n';
    for (const Route& route : kRoutes)
      Both(served, "extra", route, extra);
  }
}

[[noreturn]] void Raise(Code code) {
  if (code == Code::kInsufficientMemory ||
      code == Code::kInsufficientMemoryPermanent)
    throw server::TextGenerationError(code, "no \"room\"", 1024, 512);
  throw server::TextGenerationError(code, "no \"room\"");
}

void Failures() {
  Section("failures");
  const auto backend = std::make_shared<ScriptedBackend>();
  const Served served(Make({.text = backend}));
  std::vector<std::pair<std::string, std::function<void()>>> failures;
  for (int code = 0; code <= static_cast<int>(Code::kMemoryPressure); ++code)
    failures.emplace_back("code " + std::to_string(code),
                          [code] { Raise(static_cast<Code>(code)); });
  failures.emplace_back("runtime error",
                        [] { throw std::runtime_error("it \"broke\"\n\xff"); });
  failures.emplace_back("invalid argument",
                        [] { throw std::invalid_argument("not that"); });
  failures.emplace_back("too long",
                        [] { throw std::length_error("prompt too long"); });
  failures.emplace_back("over the context", [] {
    throw gufo::core::PromptTooLong(5000, 4096, "prompt has 5000 tokens");
  });
  failures.emplace_back("no memory", [] { throw std::bad_alloc(); });
  failures.emplace_back("no exception type", [] { throw 7; });
  for (const auto& [name, raise] : failures)
    for (const Route& route : kRoutes) {
      backend->script = {.refuse_state = raise};
      Both(served, name + " before the start", route);
      backend->script = {.refuse = raise};
      Both(served, name + " at the start", route);
      backend->script = {.fail = raise, .fail_after = 0};
      Both(served, name + " before a piece", route);
      backend->script = {.fail = raise, .fail_after = 1};
      Both(served, name + " after a piece", route);
    }
  backend->script = {};
  backend->lost = true;
  for (const Route& route : kRoutes)
    Both(served, "after the loss", route);
}

/// The log lines of requests; when the server says that it listens varies.
std::string RequestLog(const std::string& log) {
  std::string text = ByRequest(StableLog(log));
  return Visible(text.substr(std::min(text.find("INFO] [http]"), text.size())));
}

/// Waits until the model holds the request, and until the first piece of a
/// stream has come. Then the client leaves, or `stop` runs and the client
/// reads what still comes.
void Interrupt(const Served& served, const ScriptedBackend& backend,
               const Route& route, bool stream,
               const std::function<void()>& stop) {
  const std::string body = Body(route, "", stream);
  const net::Socket fd = ConnectTo("127.0.0.1", served.server->port());
  const std::string request = "POST " + std::string(route.path) +
                              " HTTP/1.1\r\nHost: test\r\nContent-Length: " +
                              std::to_string(body.size()) + "\r\n\r\n" + body;
  (void)net::SendNoSignal(fd, request.data(), request.size());
  while (backend.held == 0)
    std::this_thread::yield();
  std::string reply;
  std::array<char, 4096> buffer{};
  const auto read = [&] {
    const auto count = net::Receive(fd, buffer.data(), buffer.size());
    if (count > 0)
      reply.append(buffer.data(), static_cast<std::size_t>(count));
    return count > 0;
  };
  while (stream && reply.find("hel") == std::string::npos && read()) {
  }
  if (stop) {
    stop();
    while (read()) {
    }
    transcript << Short(reply);
  }
  net::CloseSocket(fd);
}

void Leaving() {
  Section("a client leaves, or the server stops");
  for (const Route& route : kRoutes)
    for (const bool stream : {false, true})
      for (const bool stop : {false, true}) {
        transcript << "--- " << (stop ? "stop" : "leave")
                   << (stream ? " stream " : " ") << route.path << '\n';
        const std::string log = Capture(LogLevel::kInfo, [&] {
          const auto backend = std::make_shared<ScriptedBackend>();
          backend->script = {.hold_after = 1};
          const Served served(Make({.text = backend}));
          Interrupt(served, *backend, route, stream,
                    stop ? std::function<void()>([&] { served.server->stop(); })
                         : std::function<void()>());
          // The server is gone once every request has ended.
        });
        // Whether the last bytes still leave the server is a race.
        transcript << Replace(RequestLog(log),
                              "(INFO|WARN)\\] \\[http\\] (request=r[0-9]+ "
                              "event=completed)([^\n]*) outcome=[a-z]+",
                              "<level>] [http] $2$3 outcome=<race>");
      }
}

void Logs() {
  Section("logs");
  const auto backend = std::make_shared<ScriptedBackend>();
  const Served served(Make({.text = backend}));
  Script counted;
  counted.result.cached_prompt_tokens = 5;
  counted.result.queue_ms = 3;
  counted.result.draft_rounds = 3;
  counted.result.draft_tokens = 9;
  counted.result.draft_accepted_tokens = 4;
  counted.result.cache_miss_reason = "new";
  const std::pair<std::string_view, Script> scripts[] = {
      {"plain", {}},
      {"counters", counted},
      {"refused", {.refuse = [] { Raise(Code::kQueueFull); }}},
      {"fails at once", {.fail = [] { Raise(Code::kOutputLimit); }}},
      {"fails late",
       {.fail = [] { throw std::runtime_error("broke"); }, .fail_after = 1}},
      {"device lost",
       {.fail = [] { Raise(Code::kDeviceLost); }, .fail_after = 1}}};
  for (const auto& [name, script] : scripts)
    for (const Route& route : kRoutes)
      for (const bool stream : {false, true}) {
        backend->script = script;
        transcript << "--- " << name << (stream ? " stream " : " ")
                   << route.path << '\n';
        const std::string body = Body(route, "", stream);
        const std::string log = Capture(LogLevel::kDebug, [&] {
          const Served fresh(Make({.text = backend}));
          (void)fresh.Raw("POST " + std::string(route.path) +
                          " HTTP/1.1\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body);
        });
        transcript << RequestLog(log);
      }
}

/// The prompt tokens that /metrics has counted.
std::string PromptTokens(const Served& served) {
  std::string counted;
  std::istringstream lines(
      served.Raw("GET /metrics HTTP/1.1\r\nHost: test\r\n\r\n"));
  for (std::string line; std::getline(lines, line);)
    if (line.starts_with("llamacpp:prompt_tokens_total"))
      counted += line + '\n';
  return counted;
}

/// Cases that no other section asks.
void Corners() {
  Section("corners");
  const auto backend = std::make_shared<ScriptedBackend>();
  const Served served(Make({.text = backend}));
  using Finish = Backend::FinishReason;
  // Offsets count characters, not bytes.
  backend->script = {.pieces = {"\u00e9", "x"}, .logprobs = true};
  Both(served, "offsets", kCompletions, R"(,"logprobs":1)");
  // A call between two texts, and a reply that ends within a call.
  backend->script = {.pieces = Cut("before " + Call("x") + " after"),
                     .tools = Format::kQwen};
  Both(served, "text, call, text", kResponses, kResponsesTools);
  for (const Finish reason : {Finish::kLength, Finish::kStop}) {
    Script open{.pieces = Cut("a<tool_call>\n<function=look>\n<parameter=at>\n"
                              "never"),
                .tools = Format::kQwen};
    open.result.finish_reason = reason;
    backend->script = open;
    for (const auto& [route, extra] :
         {std::pair{kChat, kChatTools}, std::pair{kResponses, kResponsesTools},
          std::pair{kMessages, kMessagesTools}})
      Both(served,
           reason == Finish::kLength ? "open call, length" : "open call", route,
           extra);
  }
  // Responses repeats the request's tool controls.
  backend->script = {.pieces = Cut(Call("x")), .tools = Format::kQwen};
  for (const std::string_view extra :
       {R"(,"tool_choice":"required")", R"(,"tool_choice":"none")",
        R"(,"parallel_tool_calls":false)",
        R"(,"tool_choice":{"type":"function","name":"look"})"})
    Both(served, "tool controls", kResponses,
         std::string(kResponsesTools) + std::string(extra));
  // The first of several faults is the one the client hears of.
  backend->script = {};
  for (const std::string_view body :
       {R"({"prompt":""})", R"({"prompt":7,"stop":7})", R"({"prompt":7})",
        R"({"prompt":"","stop":7})", R"({"stop":7})"}) {
    transcript << "body: " << body << '\n';
    Post(served, "completions", kCompletions.path, std::string(body));
  }
  backend->script = {.refuse = [] {
    throw gufo::core::PromptTooLong(5000, 4096, "5000 tokens \xff");
  }};
  for (const Route& route : kRoutes)
    Both(served, "too long, not UTF-8", route);
  // The tokens of a prompt count although its reply was cancelled.
  Script cancelled{.pieces = {}};
  cancelled.result.finish_reason = Finish::kCancelled;
  cancelled.result.cancelled = true;
  for (const Route& route : kRoutes) {
    backend->script = cancelled;
    transcript << "before: " << PromptTokens(served);
    Both(served, "cancelled after the prompt", route);
    transcript << "after: " << PromptTokens(served);
  }
  backend->script = {};
  backend->lost = true;
  for (const Route& route : kRoutes)
    Post(served, "lost, broken body", route.path, "{");
}

}  // namespace

int main(int argc, char** argv) {
  std::ostringstream logs;
  auto* sink = std::clog.rdbuf(logs.rdbuf());
  Outputs();
  Probabilities();
  Tools();
  Requests();
  Failures();
  Leaving();
  Logs();
  Corners();
  std::clog.rdbuf(sink);
  if (argc > 1 && std::string_view(argv[1]) == "--record") {
    std::cout << transcript.str();
    return 0;
  }
  std::ifstream golden(GUFO_HTTP_TEXT_REPLIES, std::ios::binary);
  if (const int failures = Compare(golden); failures != 0) {
    std::cerr << "http_text_replies_test: " << failures
              << " section(s) differ\n";
    return 1;
  }
  std::cout << "http_text_replies_test: ok\n";
  return 0;
}
