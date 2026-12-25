#pragma once

// Fakes and helpers shared by the openai_chat_test sources and by model
// suites that run the same chat API cases with their own tool dialect
// (src/models/<model>/tests/openai_chat_test.cpp).

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "src/families/qwen/control_tokens/control_tokens.hpp"
#include "src/formats/json/cpp/json.hpp"
#include "src/runtime/constraint/json_constraint.hpp"
#include "src/serving/text/chat_request.hpp"
#include "tests/serving/api/chat_route_answer.hpp"
#include "tests/support/chat_decode_support.hpp"

using gufo::tokenization::kImEnd;

namespace gufo::test {

/// The extension tool dialect a suite registers, which Dialect::kExtension
/// selects: its registered id and its grammar syntax. Shared by every source
/// of the suite (external linkage), set by the suite's gufo::test::Setup.
struct ExtensionDialect {
  std::string id;
  gufo::sampling::JsonConstraint::ToolSyntax syntax;
};

inline std::optional<ExtensionDialect>& RegisteredExtensionDialect() {
  static std::optional<ExtensionDialect> dialect;
  return dialect;
}

}  // namespace gufo::test

namespace {

using namespace std::chrono_literals;

/// The tool dialects these tests select: the built-in JSON and Qwen formats
/// and the extension dialect the suite registers (RegisteredExtensionDialect).
enum class Dialect { kJson, kQwen, kExtension };

inline const gufo::test::ExtensionDialect& ExtensionDialect() {
  const auto& dialect = gufo::test::RegisteredExtensionDialect();
  if (!dialect) {
    std::cerr << "Assertion failed: the suite registers an extension tool "
                 "dialect before selecting it\n";
    std::exit(1);
  }
  return *dialect;
}

inline std::shared_ptr<const gufo::sampling::JsonConstraint> WithTools(
    std::shared_ptr<const gufo::sampling::JsonConstraint> answer,
    std::vector<gufo::sampling::JsonConstraint::Tool> tools, bool required,
    bool parallel, Dialect dialect) {
  using JsonConstraint = gufo::sampling::JsonConstraint;
  if (dialect == Dialect::kExtension)
    return JsonConstraint::WithTools(std::move(answer), std::move(tools),
                                     required, parallel,
                                     ExtensionDialect().syntax);
  return JsonConstraint::WithTools(
      std::move(answer), std::move(tools), required, parallel,
      dialect == Dialect::kQwen ? JsonConstraint::ToolFormat::kQwen
                                : JsonConstraint::ToolFormat::kJson);
}

inline std::shared_ptr<const gufo::sampling::JsonConstraint> ToolParameters(
    const gufo::json::Value& schema, bool strict, Dialect dialect) {
  using JsonConstraint = gufo::sampling::JsonConstraint;
  if (dialect == Dialect::kExtension)
    return JsonConstraint::ToolParameters(schema, strict,
                                          ExtensionDialect().syntax);
  return JsonConstraint::ToolParameters(
      schema, strict,
      dialect == Dialect::kQwen ? JsonConstraint::ToolFormat::kQwen
                                : JsonConstraint::ToolFormat::kJson);
}

inline void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "Assertion failed: " << message << "\n";
    std::exit(1);
  }
}

inline bool Accepts(const gufo::sampling::JsonConstraint& grammar,
                    std::string_view text) {
  auto state = grammar.Start();
  for (const unsigned char byte : text) {
    state = grammar.Advance(state, byte);
    if (state.empty())
      return false;
  }
  return grammar.Complete(state);
}

/// Streaming splits deltas differently from the buffered path, so content that
/// differs only in surrounding whitespace is the same response.
inline std::string Trimmed(const std::string& value) {
  const auto first = value.find_first_not_of(" \t\r\n");
  if (first == std::string::npos)
    return {};
  return value.substr(first, value.find_last_not_of(" \t\r\n") - first + 1);
}

/// Reports fixed prompt progress before delegating token generation.
class ProgressRequest final
    : public gufo::server::TextGenerationBackend::GenerationRequest {
public:
  using Backend = gufo::server::TextGenerationBackend;

  ProgressRequest(
      std::shared_ptr<GenerationRequest> inner,
      std::vector<Backend::PromptProgress> progress,
      std::optional<gufo::sampling::JsonConstraint::ToolFormat> tool_format =
          {},
      gufo::ext::ReasoningMarkup reasoning = {"<think>", "</think>"},
      std::optional<std::string> tool_dialect = {},
      bool qwen_verbatim_values = false, bool qwen_compact_call_header = false,
      bool enforces_tool_arguments = true)
      : inner_(std::move(inner)),
        progress_(std::move(progress)),
        tool_format_(tool_format),
        reasoning_(std::move(reasoning)),
        tool_dialect_(std::move(tool_dialect)),
        qwen_verbatim_values_(qwen_verbatim_values),
        qwen_compact_call_header_(qwen_compact_call_header),
        enforces_tool_arguments_(enforces_tool_arguments) {}

  Backend::Result Wait(const Backend::TokenCallback& on_token,
                       const Backend::ProgressCallback& on_progress,
                       const Backend::StartCallback& on_start) override {
    for (const auto& value : progress_) {
      if (on_progress && !on_progress(value)) {
        inner_->Cancel();
        break;
      }
    }
    return inner_->Wait(on_token, on_progress, on_start);
  }
  void Cancel() noexcept override { inner_->Cancel(); }
  std::optional<gufo::sampling::JsonConstraint::ToolFormat> ToolFormat()
      const override {
    return tool_format_;
  }
  gufo::ext::ReasoningMarkup ReasoningDelimiters() const override {
    return reasoning_;
  }
  std::optional<std::string> ToolDialectId() const override {
    return tool_dialect_ ? tool_dialect_ : GenerationRequest::ToolDialectId();
  }
  bool QwenVerbatimValues() const override { return qwen_verbatim_values_; }
  bool QwenCompactCallHeader() const override {
    return qwen_compact_call_header_;
  }
  bool EnforcesToolArguments() const override {
    return enforces_tool_arguments_;
  }

private:
  std::shared_ptr<GenerationRequest> inner_;
  std::vector<Backend::PromptProgress> progress_;
  const std::optional<gufo::sampling::JsonConstraint::ToolFormat> tool_format_;
  const gufo::ext::ReasoningMarkup reasoning_;
  const std::optional<std::string> tool_dialect_;
  const bool qwen_verbatim_values_;
  const bool qwen_compact_call_header_;
  const bool enforces_tool_arguments_;
};

class FakeBackend final : public gufo::server::TextGenerationBackend {
public:
  std::vector<gufo::server::DecodedLogprobs> logprob_pieces;
  [[nodiscard]] std::string model_id() const override { return "test-model"; }
  [[nodiscard]] std::vector<std::string> model_ids() const override {
    return names;
  }
  [[nodiscard]] bool ready() const override { return true; }
  [[nodiscard]] SamplingDefaults sampling_defaults() const override {
    return defaults;
  }
  [[nodiscard]] gufo::ReasoningOptions reasoning_defaults() const override {
    return reasoning_defaults_value;
  }
  [[nodiscard]] InitialOutputState initial_output_state(
      const gufo::server::ChatRequest& request) const override {
    if (initial_output_state_override)
      return *initial_output_state_override;
    return request.reasoning.enabled.value_or(false)
               ? InitialOutputState::kReasoning
               : InitialOutputState::kContent;
  }

  Result complete(std::string_view, std::size_t,
                  const gufo::sampling::SamplingConfig&,
                  const CancellationCheck&, const TokenCallback&,
                  std::string_view, const std::vector<std::string>&, bool, bool,
                  bool) override {
    return {};
  }

  Result chat(const gufo::server::ChatRequest& request, std::size_t max_tokens,
              const gufo::sampling::SamplingConfig& sampling,
              const CancellationCheck& is_cancelled,
              const TokenCallback& on_token) override {
    ++chat_calls;
    last_request = request;
    last_max_tokens = max_tokens;
    last_temperature = sampling.temperature;
    last_sampling = sampling;

    Result result;
    result.prompt_tokens = 7;
    result.cached_prompt_tokens = 5;
    result.prefill_tokens = 2;
    result.reasoning_tokens = reasoning_tokens;
    result.prefill_chunks = 1;
    result.queue_depth_at_submit = 3;
    result.client_queue_depth_at_submit = 1;
    result.resident_requests_at_admission = 2;
    result.requested_logical_concurrency = 4;
    result.physical_execution_width = 2;
    result.queue_ms = 1.25;
    result.prefill_ms = 2.5;
    result.decode_ms = 4.0;
    result.ttft_ms = 3.75;
    result.mean_inter_token_ms = 2.0;
    result.max_inter_token_ms = 2.5;
    result.execution_plan = "serial-fallback";
    result.cache_hit = cache_miss_reason.empty();
    result.cache_miss_reason = cache_miss_reason;
    if (!result.cache_hit) {
      result.cached_prompt_tokens = 0;
      result.prefill_tokens = result.prompt_tokens;
      result.cache_common_prefix_tokens = 2;
      result.cache_checkpoint_tokens = 5;
    }
    for (const std::string& piece : pieces) {
      const auto* probabilities =
          sampling.logprobs && result.tokens.size() < logprob_pieces.size()
              ? &logprob_pieces[result.tokens.size()]
              : nullptr;
      if (probabilities)
        result.logprobs.push_back(*probabilities);
      if ((is_cancelled && is_cancelled()) ||
          (on_token &&
           !on_token(gufo::server::TokenPiece(piece, probabilities)))) {
        result.cancelled = true;
        result.finish_reason = FinishReason::kCancelled;
        return result;
      }
      result.text += piece;
      result.tokens.push_back(
          static_cast<gufo::tokenization::TokenId>(result.tokens.size()));
      if (block_after_first_piece &&
          result.tokens.size() == static_cast<std::size_t>(1)) {
        {
          const std::lock_guard<std::mutex> lock(mutex);
          first_piece_emitted = true;
        }
        condition.notify_all();
        std::unique_lock<std::mutex> lock(mutex);
        condition.wait(lock, [&] { return released; });
      }
    }
    result.completion_tokens = result.tokens.size();
    result.finish_reason = finish_reason;
    result.stop_sequence = stop_sequence;
    completed.store(true);
    return result;
  }

  std::shared_ptr<GenerationRequest> start_chat(
      const gufo::server::ChatRequest& request, std::size_t max_tokens,
      const gufo::sampling::SamplingConfig& sampling,
      const CancellationCheck& is_cancelled, bool stream_output) override {
    if (reject_on_start.has_value()) {
      throw gufo::server::TextGenerationError(
          *reject_on_start, "injected admission rejection",
          reject_required_bytes, reject_remaining_bytes);
    }
    return std::make_shared<ProgressRequest>(
        TextGenerationBackend::start_chat(request, max_tokens, sampling,
                                          is_cancelled, stream_output),
        progress, tool_format, reasoning, tool_dialect, qwen_verbatim_values,
        qwen_compact_call_header, enforces_tool_arguments);
  }

  [[nodiscard]] std::size_t count_tokens(std::string_view text) const override {
    return text.size();
  }
  [[nodiscard]] RequestCapabilities request_capabilities() const override {
    return {.images = image_support};
  }
  bool image_support{true};

  bool WaitForFirstPiece() {
    std::unique_lock<std::mutex> lock(mutex);
    return condition.wait_for(lock, 2s, [&] { return first_piece_emitted; });
  }

  void Release() {
    {
      const std::lock_guard<std::mutex> lock(mutex);
      released = true;
    }
    condition.notify_all();
  }

  std::vector<std::string> names{"test-model"};
  std::vector<std::string> pieces;
  std::vector<PromptProgress> progress;
  std::optional<gufo::sampling::JsonConstraint::ToolFormat> tool_format;
  // Selects the parsers by identity instead of tool_format.
  std::optional<std::string> tool_dialect;
  bool qwen_verbatim_values{false};
  bool qwen_compact_call_header{false};
  bool enforces_tool_arguments{true};
  void Use(Dialect dialect) {
    using Format = gufo::sampling::JsonConstraint::ToolFormat;
    tool_format.reset();
    tool_dialect.reset();
    if (dialect == Dialect::kExtension)
      tool_dialect = ExtensionDialect().id;
    else
      tool_format = dialect == Dialect::kQwen ? Format::kQwen : Format::kJson;
  }
  gufo::ext::ReasoningMarkup reasoning{"<think>", "</think>"};
  std::string cache_miss_reason;
  FinishReason finish_reason{FinishReason::kStop};
  std::string stop_sequence;
  bool block_after_first_piece{false};
  std::atomic<bool> completed{false};
  std::atomic<int> chat_calls{0};
  gufo::server::ChatRequest last_request;
  SamplingDefaults defaults;
  gufo::ReasoningOptions reasoning_defaults_value;
  std::optional<InitialOutputState> initial_output_state_override;
  std::size_t last_max_tokens{0};
  std::size_t reasoning_tokens{0};
  float last_temperature{0.0F};
  gufo::sampling::SamplingConfig last_sampling;
  std::optional<gufo::server::TextGenerationErrorCode> reject_on_start;
  std::optional<std::size_t> reject_required_bytes;
  std::optional<std::size_t> reject_remaining_bytes;

private:
  std::mutex mutex;
  std::condition_variable condition;
  bool first_piece_emitted{false};
  bool released{false};
};

inline gufo::server::HttpRequest Request(
    std::string body,
    std::vector<std::pair<std::string, std::string>> headers = {}) {
  return {
      .method = "POST",
      .path = "/v1/chat/completions",
      .query = {},
      .body = std::move(body),
      .headers = std::move(headers),
      .is_cancelled = {},
  };
}

inline void AppendToolDeltas(std::vector<gufo::json::Value>& calls,
                             const gufo::json::Value& deltas, bool stream) {
  for (const auto& delta : deltas.items()) {
    if (!stream) {
      calls.push_back(delta);
      continue;
    }
    const auto index = delta.member_size("index");
    Expect(index <= calls.size(), "tool indexes have no gaps");
    if (index == calls.size())
      calls.push_back(gufo::json::Value::object());
    auto& call = calls[index];
    if (!delta.member_str("id").empty()) {
      Expect(call.member_str("id").empty(), "tool ID is sent once");
      call["id"] = delta.member_str("id");
      call["type"] = delta.member_str("type");
    }
    if (const auto* function = delta.find("function"))
      for (const auto* key : {"name", "arguments"})
        call["function"][key] =
            call["function"].member_str(key) + function->member_str(key);
  }
}

// Case bodies shared with model suites, which run them with their registered
// dialect (Dialect::kExtension). Each names the case that uses it.

/// TestToolChoiceEnforcement: a call `text` in a dialect (the backend's
/// default without one) enters API output only when its tool is declared and
/// tool_choice allows calls; required cannot silently return text.
inline void CheckToolChoiceEnforcement(const char* text,
                                       std::optional<Dialect> dialect) {
  for (bool stream : {false, true}) {
    for (const auto* choice : {"auto", "none", "required"}) {
      for (const auto* declared : {"", "f", "other"}) {
        auto body = gufo::json::parse(
            R"({"model":"test-model","messages":[{"role":"user","content":"use a tool"}]})");
        body["stream"] = stream;
        body["tool_choice"] = choice;
        if (*declared) {
          auto tool = gufo::json::parse(
              R"({"type":"function","function":{"name":"f","parameters":{"type":"object"}}})");
          tool["function"]["name"] = declared;
          body["tools"] = gufo::json::Value::array();
          body["tools"].push_back(std::move(tool));
        }
        FakeBackend backend;
        if (dialect)
          backend.Use(*dialect);
        backend.pieces = {text};
        const auto response =
            gufo::test::HandleOpenAiChat(Request(body.dump()), backend);
        const bool required = std::string_view(choice) == "required";
        if (required && !*declared) {
          Expect(response.status == 400, "required needs declared tools");
          continue;
        }
        std::string output = response.body;
        if (response.streaming_body)
          response.streaming_body([&](std::string_view part) {
            output += part;
            return true;
          });
        const bool allowed = std::string_view(declared) == "f" &&
                             std::string_view(choice) != "none";
        Expect((output.find("\"tool_calls\":") != std::string::npos) == allowed,
               "only declared, enabled tool calls can enter API output");
        if (required && !allowed)
          Expect(output.find("tool_choice_unsatisfied") != std::string::npos &&
                     (stream || response.status == 502),
                 "required cannot silently return text");
      }
    }
  }
}

/// TestStructuredRequiredHoldsCallSeparator: in a length-limited structured
/// request with tools, a dialect's call opener (pieces) is withheld from
/// content and never becomes a call; other text stays content.
struct HeldCallCase {
  Dialect format;
  std::vector<std::string> pieces;
  const char* choice;
  std::string content;
};

inline void CheckHeldCallOpener(const HeldCallCase& item) {
  for (const bool stream : {false, true}) {
    auto body = gufo::json::parse(R"({"model":"test-model",
        "reasoning_effort":"none","max_completion_tokens":1,
        "messages":[{"role":"user","content":"Return the object."}],
        "response_format":{"type":"json_schema","json_schema":{"name":"o",
          "strict":true,"schema":{"type":"object","properties":{
            "text":{"type":"string"}},"required":["text"],
            "additionalProperties":false}}},
        "tools":[{"type":"function","function":{"name":"echo","strict":true,
          "parameters":{"type":"object","properties":{
            "text":{"type":"string"}},"required":["text"],
            "additionalProperties":false}}}]})");
    body["tool_choice"] = item.choice;
    body["stream"] = stream;
    FakeBackend backend;
    backend.Use(item.format);
    backend.finish_reason = FakeBackend::FinishReason::kLength;
    backend.pieces = item.pieces;
    const auto response =
        gufo::test::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(response.status == 200, "limited structured tool request runs");
    std::string output = response.body;
    std::string content;
    if (stream) {
      response.streaming_body([&](std::string_view chunk) {
        output += chunk;
        return true;
      });
      for (std::size_t cursor = 0;
           (cursor = output.find("data: ", cursor)) != std::string::npos;) {
        const auto begin = cursor + 6;
        cursor = output.find('\n', begin);
        const auto payload = output.substr(begin, cursor - begin);
        if (payload == "[DONE]")
          break;
        const auto event = gufo::json::parse(payload);
        for (const auto& choice : event.find("choices")->items())
          if (const auto* delta = choice.find("delta"))
            content += delta->member_str("content");
      }
    } else {
      content = gufo::json::parse(response.body)
                    .find("choices")
                    ->items()[0]
                    .find("message")
                    ->member_str("content");
    }
    Expect(content == item.content,
           "only a held call opener is withheld from limited content");
    Expect(output.find("\"tool_calls\":") == std::string::npos &&
               output.find(R"("finish_reason":"length")") != std::string::npos,
           "a held call opener is not a call");
  }
}

/// TestToolCallRenderParseRoundTrip: string values a chat template renders
/// into a historical call; `render` returns the call text for a value.
inline const std::vector<std::string>& RoundTripValues() {
  static const std::vector<std::string> values = {

      "plain",
      "ends with a newline\n",
      "  indented first line\n    and a second\n",
      "",
      "\nstarts with a newline",
      "blank\n\nlines\n\n",
      "tab\tand trailing space ",
      "quoted <b>markup</b> and \"quotes\"",
  };
  return values;
}

/// The rendered call `text` of RoundTripValues()[index] parses back as one
/// call whose string arguments survive byte for byte.
inline void CheckRenderedCallParsesBack(const std::string& text,
                                        std::size_t index,
                                        std::optional<Dialect> dialect,
                                        std::string_view name) {
  const auto& value = RoundTripValues()[index];
  FakeBackend backend;
  if (dialect)
    backend.Use(*dialect);
  backend.pieces = {text};
  const auto response = gufo::test::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"record"}],
        "tools":[{"type":"function","function":{"name":"record",
          "parameters":{"type":"object","properties":{
            "text":{"type":"string"},"other":{"type":"string"}}}}}],
        "stream":false
      })"),
                                                     backend);
  const std::string label =
      std::string(name) + " case " + std::to_string(index);
  Expect(response.status == 200, label + ": request is accepted");
  const auto body = gufo::json::parse(response.body);
  const auto* choices = body.find("choices");
  const auto* message = choices != nullptr && !choices->items().empty()
                            ? choices->items()[0].find("message")
                            : nullptr;
  const auto* calls =
      message != nullptr ? message->find("tool_calls") : nullptr;
  Expect(calls != nullptr && calls->items().size() == 1,
         label + ": the rendered call parses back as one call");
  const auto* function = calls->items()[0].find("function");
  Expect(function != nullptr, label + ": the call has a function");
  const auto arguments = gufo::json::parse(function->member_str("arguments"));
  const auto* text_argument = arguments.find("text");
  Expect(text_argument != nullptr && text_argument->is_string() &&
             text_argument->get_str() == value &&
             arguments.member_str("other") == "x",
         label +
             ": string arguments survive the round trip byte for "
             "byte");
}

/// TestStopInsideToolArguments: a stop inside an unfinished call's
/// arguments (`raw`, after an earlier complete call or not) withholds the
/// unfinished markup and keeps the text and reasoning before it. `markup`
/// names the dialect's own tag text, which must not reach content either.
inline void CheckStopInsideToolArguments(Dialect dialect, bool stream,
                                         bool thinking, bool earlier_call,
                                         const std::string& raw,
                                         std::string_view markup) {
  using Finish = gufo::server::TextGenerationBackend::FinishReason;
  FakeBackend backend;
  backend.Use(dialect);
  backend.finish_reason = Finish::kStopSequence;
  backend.stop_sequence = "STOP";
  backend.pieces = {"safe"};
  // Constrained reasoning must close before a tool can start.
  if (thinking)
    backend.pieces.emplace_back("</think>");
  // Exercise splits inside XML delimiters and multibyte tags.
  for (const char byte : raw)
    backend.pieces.emplace_back(1, byte);
  auto body = gufo::json::parse(
      R"({"model":"test-model","messages":[{"role":"user","content":"call f"}],
                  "tools":[{"type":"function","function":{"name":"f","parameters":{}}}],
                  "tool_choice":"required","stop":"STOP"})");
  body["stream"] = stream;
  body["chat_template_kwargs"] = gufo::json::Value::object();
  body["chat_template_kwargs"]["enable_thinking"] = thinking;
  const auto response =
      gufo::test::HandleOpenAiChat(Request(body.dump()), backend);
  Expect(response.status == 200, "a stop inside a tool argument succeeds");
  std::string output = response.body;
  if (response.streaming_body)
    response.streaming_body([&](std::string_view piece) {
      output += piece;
      return true;
    });
  Expect(output.find("partial-") == std::string::npos &&
             output.find("<tool_call>") == std::string::npos &&
             output.find(markup) == std::string::npos,
         "unfinished tool markup is never emitted as ordinary content");
  Expect((output.find("\"tool_calls\":") != std::string::npos) == earlier_call,
         "only calls completed before the stop can be emitted");
  Expect(
      output.find("\"finish_reason\":\"stop\"") != std::string::npos &&
          output.find(thinking ? "\"reasoning_content\":\"safe\""
                               : "\"content\":\"safe\"") != std::string::npos,
      "preceding text and reasoning survive interrupted calls");
}

/// TestNativeToolImplicitReasoningEnd: a native `call` ends reasoning the
/// model never closed; a quoted one stays reasoning and an interrupted one
/// keeps only its unfinished prefix. With `separator_trimmed`, the two
/// newlines before the call are its separator (llama.cpp's TC_SEPARATOR),
/// not reasoning, including when the model omitted the reasoning closer.
inline void CheckNativeToolImplicitReasoningEnd(Dialect format,
                                                const std::string& call,
                                                bool separator_trimmed) {
  using Finish = gufo::server::TextGenerationBackend::FinishReason;
  for (const bool responses : {false, true})
    for (const bool stream : {false, true})
      for (const bool quoted : {false, true})
        for (const bool interrupted : {false, true}) {
          const std::string thought =
              quoted ? "Example:\n```xml\n" + call + "\n```\nRead the file.\n\n"
                     : "Read the file.\n\n";
          const std::string text =
              thought + (quoted ? "</think>" : "") +
              (interrupted ? call.substr(0, call.find("file.txt") + 4) : call);
          const std::string expected_thought =
              !separator_trimmed || quoted
                  ? thought
                  : thought.substr(0, thought.size() - 2);
          auto body = gufo::json::parse(R"({
              "model":"test-model","messages":[{"role":"user","content":"read the file"}],
              "reasoning_effort":"low","tool_choice":"required","parallel_tool_calls":false,
              "tools":[{"type":"function","function":{"name":"read","parameters":{
                "type":"object","properties":{"path":{"type":"string"}},
                "required":["path"],"additionalProperties":false}}}]})");
          body["stream"] = stream;
          FakeBackend backend;
          backend.Use(format);
          backend.finish_reason = interrupted ? Finish::kLength : Finish::kStop;
          for (const char byte : text)
            backend.pieces.emplace_back(1, byte);
          gufo::server::HttpResponse response;
          if (responses) {
            auto flat = *body["tools"].items()[0].find("function");
            flat["type"] = "function";
            body["tools"] = gufo::json::Value::array();
            body["tools"].push_back(std::move(flat));
            gufo::server::ChatRequest chat;
            chat.reasoning.enabled = true;
            Expect(!gufo::test::DecodeResponseControls(body, &chat),
                   "implicit tool fixture has valid Responses controls");
            response = gufo::test::CreateOpenAiResponse(
                Request(body.dump()), backend, chat, 512, {}, stream);
          } else {
            response =
                gufo::test::HandleOpenAiChat(Request(body.dump()), backend);
          }
          Expect(response.status == 200,
                 "implicit native tool request succeeds");
          gufo::json::Value result;
          std::string streamed_reasoning, streamed_content;
          std::string streamed_arguments, finish;
          if (!stream)
            result = gufo::json::parse(response.body);
          else
            response.streaming_body([&](std::string_view piece) {
              if (piece == "data: [DONE]\n\n")
                return true;
              const auto event =
                  gufo::json::parse(piece.substr(piece.find("data: ") + 6));
              if (responses) {
                if (event.member_str("type") ==
                    "response.reasoning_summary_text.delta")
                  streamed_reasoning += event.member_str("delta");
                if (event.member_str("type") == "response.output_text.delta")
                  streamed_content += event.member_str("delta");
                if (event.member_str("type") == "response.completed" ||
                    event.member_str("type") == "response.incomplete")
                  result = *event.find("response");
              } else if (const auto* choices = event.find("choices")) {
                for (const auto& choice : choices->items()) {
                  if (!choice.member_str("finish_reason").empty())
                    finish = choice.member_str("finish_reason");
                  if (const auto* delta = choice.find("delta")) {
                    streamed_reasoning +=
                        delta->member_str("reasoning_content");
                    streamed_content += delta->member_str("content");
                    if (const auto* tools = delta->find("tool_calls"))
                      for (const auto& tool : tools->items())
                        streamed_arguments +=
                            tool.find("function")->member_str("arguments");
                  }
                }
              }
              return true;
            });
          std::string reasoning, content;
          std::size_t calls = 0;
          if (responses) {
            for (const auto& item : result.find("output")->items()) {
              if (item.member_str("type") == "function_call") {
                calls += item.member_str("status") == "completed";
                streamed_arguments = item.member_str("arguments");
              }
              for (const auto* field : {"summary", "content"})
                if (const auto* parts = item.find(field))
                  for (const auto& part : parts->items())
                    (std::string_view(field) == "summary" ? reasoning
                                                          : content) +=
                        part.member_str("text");
            }
          } else if (!stream) {
            const auto& message =
                *result.find("choices")->items()[0].find("message");
            reasoning = message.member_str("reasoning_content");
            content = message.member_str("content");
            if (const auto* tools = message.find("tool_calls"))
              calls = tools->size();
          } else {
            reasoning = streamed_reasoning;
            content = streamed_content;
            calls = finish == "tool_calls";
          }
          Expect(calls == (interrupted ? 0u : 1u),
                 "only a complete unquoted native call is invoked");
          if (stream && interrupted)
            Expect(streamed_arguments == R"({"path":"file)",
                   "an interrupted call retains only its unfinished prefix");
          Expect(content.empty() && reasoning == expected_thought,
                 "implicit call markup is not leaked into either output "
                 "channel");
          if (stream)
            Expect(streamed_content.empty() &&
                       streamed_reasoning == expected_thought,
                   "implicit reasoning boundary is correct during streaming");
        }
}

/// TestNativeToolTransports: a string argument full of other calls' markup,
/// in every dialect's framing.
inline const std::string& NativeTransportsLiteral() {
  static const std::string literal =
      " <think>literal</think><tool_call></tool_call>"
      "<tool_call>{\"name\":\"f\",\"arguments\":{\"text\":\"nested\"}}</"
      "tool_call>"
      "<｜DSML｜ calls><｜DSML｜ invoke name=\"f\"></｜DSML｜ invoke>"
      "</｜DSML｜ calls>"
      "</function></｜DSML｜ invoke> \"42\" \\\nπ🦉\n \r";
  return literal;
}

inline gufo::json::Value NativeTransportsArguments() {
  auto args = gufo::json::Value::object();
  args["text"] = NativeTransportsLiteral();
  return args;
}

/// A native or JSON `call` carrying NativeTransportsLiteral() survives both
/// APIs and transports, binds decoding constraints and keeps its tags out of
/// reasoning; `dialect` is the registered dialect the call needs, if any.
inline void CheckNativeToolTransport(const std::string& call,
                                     std::optional<Dialect> dialect) {
  using gufo::json::Value;
  const auto args = NativeTransportsArguments();
  for (bool thinking : {false, true})
    for (bool stream : {false, true})
      for (bool parallel : {false, true})
        for (bool responses : {false, true})
          for (bool constrained : {false, true}) {
            auto body = gufo::json::parse(R"({
            "model":"test-model","messages":[{"role":"user","content":"call f"}],
            "tools":[{"type":"function","function":{"name":"f","strict":false,
              "parameters":{"type":"object","properties":{"text":{"type":"string"}},
              "required":["text"],"additionalProperties":false}}}],
            "tool_choice":"required"})");
            body["stream"] = stream;
            body["parallel_tool_calls"] = parallel;
            body["tool_choice"] = constrained ? "required" : "auto";
            body["chat_template_kwargs"]["enable_thinking"] = thinking;
            FakeBackend backend;
            // The JSON fallback parses only Qwen calls: an extension's calls
            // need its registered dialect.
            if (dialect)
              backend.Use(*dialect);
            else if (constrained)
              backend.Use(Dialect::kQwen);
            const auto raw =
                (thinking ? "Reasoning.</think>" : "") + call + " \n";
            for (char byte : raw)
              backend.pieces.emplace_back(1, byte);
            gufo::server::HttpResponse response;
            if (responses) {
              // Exercise the actual flat Responses function shape.
              auto flat = *body["tools"].items()[0].find("function");
              flat["type"] = "function";
              body["tools"] = Value::array();
              body["tools"].push_back(std::move(flat));
              gufo::server::ChatRequest chat;
              chat.reasoning.enabled = thinking;
              Expect(!gufo::test::DecodeResponseControls(body, &chat),
                     "Responses shares tool controls");
              response = gufo::test::CreateOpenAiResponse(
                  Request(body.dump()), backend, chat, 256, {}, stream);
            } else {
              response =
                  gufo::test::HandleOpenAiChat(Request(body.dump()), backend);
            }
            Expect(response.status == 200, "native tool request succeeds");
            std::vector<Value> output;
            if (stream) {
              response.streaming_body([&](std::string_view chunk) {
                auto pos = chunk.find("data: ");
                if (pos != std::string_view::npos &&
                    !chunk.substr(pos + 6).starts_with("[DONE]"))
                  output.push_back(gufo::json::parse(chunk.substr(pos + 6)));
                return true;
              });
            } else {
              output.push_back(gufo::json::parse(response.body));
            }
            std::string arguments, reasoning;
            std::size_t call_count = 0;
            for (const auto& event : output) {
              if (responses) {
                if (event.member_str("type") ==
                    "response.function_call_arguments.done")
                  Expect(event.member_str("name") == "f" &&
                             event.member_str("arguments") == args.dump(),
                         "Responses argument completion identifies the "
                         "function");
                const auto* result = stream ? event.find("response") : &event;
                if (result && result->member_str("status") == "completed")
                  for (const auto& item : result->find("output")->items())
                    if (item.member_str("type") == "function_call") {
                      ++call_count;
                      arguments = item.member_str("arguments");
                    }
              } else if (const auto* choices = event.find("choices")) {
                for (const auto& choice : choices->items()) {
                  const auto* message =
                      choice.find(stream ? "delta" : "message");
                  if (!message)
                    continue;
                  reasoning += message->member_str("reasoning_content");
                  if (const auto* tools = message->find("tool_calls"))
                    for (const auto& tool : tools->items()) {
                      call_count += !stream || !tool.member_str("id").empty();
                      arguments +=
                          tool.find("function")->member_str("arguments");
                    }
                }
              }
            }
            Expect(call_count == 1 && arguments == args.dump(),
                   "native and JSON arguments survive both API transports");
            Expect(backend.last_request.constrained_tools,
                   "automatic non-strict tools also bind decoding constraints");
            Expect(reasoning.find("literal") == std::string::npos,
                   "argument tags never enter reasoning");
          }
}

/// Every truncation of `call` emits complete arguments only.
inline void CheckNativeToolTruncations(const std::string& call,
                                       std::optional<Dialect> dialect) {
  using Finish = gufo::server::TextGenerationBackend::FinishReason;
  const auto args = NativeTransportsArguments();
  for (const auto finish : {Finish::kLength, Finish::kStopSequence})
    for (std::size_t length = 0; length < call.size(); ++length) {
      FakeBackend backend;
      if (dialect)
        backend.Use(*dialect);
      backend.pieces = {call.substr(0, length)};
      backend.finish_reason = finish;
      auto body = gufo::json::parse(R"({
      "model":"test-model","messages":[{"role":"user","content":"call f"}],
      "tool_choice":"required","tools":[{"type":"function","function":{
        "name":"f","parameters":{}}}]})");
      const auto result =
          gufo::test::HandleOpenAiChat(Request(body.dump()), backend);
      Expect(result.status == 200, "tool truncation terminates successfully");
      const auto output = gufo::json::parse(result.body);
      const auto* emitted =
          output.find("choices")->items()[0].find("message")->find(
              "tool_calls");
      // An invocation may finish before its outer list closes. Never
      // recover a nested literal call from a truncated argument.
      if (emitted)
        Expect(
            emitted->size() == 1 &&
                emitted->items()[0].find("function")->member_str("arguments") ==
                    args.dump(),
            "every native truncation preserves complete arguments only");
    }
}

/// TestNativeToolDialectSelection: under `format`, only the actual `call`
/// (reading fixture.xml) reaches the client; another dialect's wrapper and
/// example call (`foreign_*`) stay literal visible content, and both satisfy
/// the production tool grammar.
inline void CheckNativeToolDialectSelection(
    Dialect format, const std::string& call, const std::string& foreign_wrapper,
    const std::string& foreign_example) {
  using gufo::json::Value;
  const auto schema = gufo::json::parse(R"({"type":"object",
  "properties":{"path":{"type":"string"}},
  "required":["path"],"additionalProperties":false})");
  const auto parameters = ToolParameters(schema, false, format);
  Expect(parameters != nullptr, "file tool has a supported wire format");
  const auto grammar =
      WithTools(nullptr, {{"read", parameters}}, false, true, format);
  // As in llama.cpp, calls end the output in both formats.
  const std::string suffix;
  for (const std::string& prefix :
       {std::string{"The XML root is `<tool_calls></tool_calls>`.\n"},
        std::string{"The foreign wrapper is `"} + foreign_wrapper + "`.\n",
        "Example syntax:\n" + foreign_example +
            "\nNow inspect the fixture.\n"}) {
    const auto raw = prefix + call + suffix;
    auto state = grammar->Start();
    for (const unsigned char byte : raw)
      state = grammar->Advance(state, byte);
    Expect(grammar->Complete(state),
           "foreign visible literals and the actual call satisfy the "
           "production tool grammar");
    for (const bool responses : {false, true}) {
      for (const bool stream : {false, true}) {
        auto body = gufo::json::parse(R"({
        "model":"test-model","reasoning_effort":"none",
        "messages":[{"role":"user","content":"Inspect fixture.xml and its tool_calls root element."}],
        "tool_choice":"auto","tools":[{"type":"function","function":{
          "name":"read","strict":false}}]})");
        auto tool = body["tools"].items()[0];
        tool["function"]["parameters"] = schema;
        body["tools"] = Value::array();
        body["tools"].push_back(std::move(tool));
        body["stream"] = stream;
        FakeBackend backend;
        backend.Use(format);
        for (const char byte : raw)
          backend.pieces.emplace_back(1, byte);
        gufo::server::HttpResponse response;
        if (responses) {
          gufo::server::ChatRequest chat;
          chat.reasoning.enabled = false;
          Expect(!gufo::test::DecodeResponseControls(body, &chat),
                 "Responses accepts the file tool");
          response = gufo::test::CreateOpenAiResponse(
              Request(body.dump()), backend, chat, 256, {}, stream);
        } else {
          response =
              gufo::test::HandleOpenAiChat(Request(body.dump()), backend);
        }
        Expect(response.status == 200, "native file tool request succeeds");
        // A later backend configuration must not change an admitted stream's
        // format. The fake snapshots this metadata on its GenerationRequest.
        backend.tool_format.reset();
        backend.tool_dialect.reset();
        std::string content;
        std::vector<std::string> arguments;
        const auto collect = [&](const Value& event) {
          if (responses) {
            const auto* result = stream ? event.find("response") : &event;
            if (!result || result->member_str("status") != "completed")
              return;
            for (const auto& item : result->find("output")->items()) {
              if (item.member_str("type") == "function_call")
                arguments.push_back(item.member_str("arguments"));
              else if (item.member_str("type") == "message")
                for (const auto& part : item.find("content")->items())
                  content += part.member_str("text");
            }
          } else {
            for (const auto& choice : event.find("choices")->items()) {
              const auto* message = choice.find(stream ? "delta" : "message");
              content += message->member_str("content");
              if (const auto* calls = message->find("tool_calls"))
                for (const auto& item : calls->items()) {
                  const auto index =
                      stream ? item.member_size("index") : arguments.size();
                  if (index == arguments.size())
                    arguments.emplace_back();
                  Expect(index < arguments.size(), "tool index is stable");
                  arguments[index] +=
                      item.find("function")->member_str("arguments");
                }
            }
          }
        };
        if (stream) {
          response.streaming_body([&](std::string_view chunk) {
            const auto payload = chunk.substr(chunk.find("data: ") + 6);
            if (!payload.starts_with("[DONE]"))
              collect(gufo::json::parse(payload));
            return true;
          });
        } else {
          collect(gufo::json::parse(response.body));
        }
        Expect(
            arguments == std::vector<std::string>{R"({"path":"fixture.xml"})"},
            "only the actual selected-dialect call reaches the client");
        Expect(content == prefix + suffix,
               "foreign tool syntax remains literal visible content");
      }
    }
  }
}

/// TestNativeToolTextOutsideEnvelopes: ordinary text outside complete call
/// envelopes survives; calls and their literal arguments keep ownership.
/// `extension_close` closes an extension dialect's envelope: its grammar
/// admits output only up to there.
struct EnvelopeFixture {
  Dialect format;
  std::string raw;
  std::string text;
  std::vector<std::string> paths;
  bool complete{true};
  bool canonical{true};
  gufo::server::TextGenerationBackend::FinishReason finish{
      gufo::server::TextGenerationBackend::FinishReason::kStop};
  bool required{false};
  std::optional<Dialect> admitted_format{};
};

/// The read tool's path schema.
inline gufo::json::Value ReadPathSchema() {
  return gufo::json::parse(R"({"type":"object",
    "properties":{"path":{"type":"string"}},
    "required":["path"],"additionalProperties":false})");
}

/// A finite set of read paths, for runners whose only call syntax is the JSON
/// envelope.
inline gufo::json::Value FiniteReadEnum() {
  return gufo::json::parse(
      R"([{"path":"fixture.txt"},{"path":"example.txt"}])");
}

inline void CheckToolTextOutsideEnvelopes(
    const std::vector<EnvelopeFixture>& fixtures,
    std::string_view extension_close) {
  using gufo::json::Value;
  using Format = Dialect;
  using Finish = gufo::server::TextGenerationBackend::FinishReason;
  const auto schema = ReadPathSchema();
  for (const auto& fixture : fixtures) {
    auto parameters_schema = schema;
    if (fixture.format == Format::kJson)
      parameters_schema["enum"] = FiniteReadEnum();
    if (fixture.canonical) {
      const auto parameters =
          ToolParameters(parameters_schema, false, fixture.format);
      Expect(parameters != nullptr, "native tool schema is supported");
      const auto grammar = WithTools(nullptr, {{"read", parameters}},
                                     fixture.required, true, fixture.format);
      // As in llama.cpp, native calls end the output (Qwen may add the
      // whitespace llama.cpp's `space` admits). Text after them is reachable
      // only without that grammar, e.g. the JSON envelope runners use.
      std::string_view admitted = fixture.raw;
      if (fixture.format == Format::kExtension) {
        const std::string_view kClose = extension_close;
        admitted = admitted.substr(0, admitted.find(kClose) + kClose.size());
      } else if (fixture.format == Format::kQwen) {
        constexpr std::string_view kClose = "</tool_call>";
        auto end = admitted.find(kClose) + kClose.size();
        while (end < admitted.size() && admitted[end] == '\n')
          ++end;
        admitted = admitted.substr(0, end);
      }
      auto state = grammar->Start();
      for (const unsigned char byte : admitted) {
        state = grammar->Advance(state, byte);
        Expect(!state.empty(), "fixture is admitted by the production grammar");
      }
      Expect(grammar->Complete(state) ==
                 (fixture.complete || admitted.size() < fixture.raw.size()),
             "only complete fixture may terminate normally");
      if (admitted.size() < fixture.raw.size())
        Expect(grammar
                   ->Advance(state, static_cast<unsigned char>(
                                        fixture.raw[admitted.size()]))
                   .empty(),
               "native output ends after its calls");
    }
    for (const bool responses : {false, true})
      for (const bool stream : {false, true})
        for (const bool fragmented : {false, true}) {
          auto body = gufo::json::parse(R"({"model":"test-model",
            "reasoning_effort":"none","tool_choice":"auto",
            "messages":[{"role":"user","content":"Read the fixtures."}],
            "tools":[{"type":"function","function":{"name":"read",
              "strict":false}}]})");
          auto tool = body["tools"].items()[0];
          tool["function"]["parameters"] = parameters_schema;
          body["tools"] = Value::array();
          body["tools"].push_back(responses ? *tool.find("function") : tool);
          if (responses) {
            auto flat = body["tools"].items()[0];
            flat["type"] = "function";
            body["tools"] = Value::array();
            body["tools"].push_back(std::move(flat));
          }
          body["stream"] = stream;
          body["tool_choice"] = fixture.required ? "required" : "auto";
          FakeBackend backend;
          // Without admitted metadata the JSON fallback parses only Qwen
          // calls, so extension fixtures always select their dialect.
          if (fixture.admitted_format) {
            backend.Use(*fixture.admitted_format);
          } else if (fixture.format == Format::kExtension) {
            // A native dialect streams an interrupted call's arguments as
            // they arrive (TestIncrementalToolArguments), so only buffered
            // output can show that the unfinished call is withheld.
            if (stream && !fixture.complete)
              continue;
            backend.Use(Format::kExtension);
          }
          backend.finish_reason =
              fixture.complete ? fixture.finish : Finish::kLength;
          if (fragmented)
            for (const char byte : fixture.raw)
              backend.pieces.emplace_back(1, byte);
          else
            backend.pieces = {fixture.raw};
          gufo::server::HttpResponse response;
          if (responses) {
            gufo::server::ChatRequest chat;
            chat.reasoning.enabled = false;
            Expect(!gufo::test::DecodeResponseControls(body, &chat),
                   "Responses accepts tool controls");
            response = gufo::test::CreateOpenAiResponse(
                Request(body.dump()), backend, chat, 512, {}, stream);
          } else {
            response =
                gufo::test::HandleOpenAiChat(Request(body.dump()), backend);
          }
          Expect(response.status == 200, "native tool request succeeds");
          backend.tool_format.reset();
          backend.tool_dialect.reset();
          std::string text, deltas;
          std::vector<std::string> paths;
          std::vector<Value> chat_calls;
          const auto call = [&](const Value& function) {
            Expect(function.member_str("name") == "read",
                   "only the declared intended call is returned");
            const auto arguments =
                gufo::json::parse(function.member_str("arguments"));
            Expect(arguments.size() == 1, "call has exactly its path argument");
            paths.push_back(arguments.member_str("path"));
          };
          const auto collect = [&](const Value& event) {
            if (responses) {
              if (event.member_str("type") == "response.output_text.delta")
                deltas += event.member_str("delta");
              const auto* result = stream ? event.find("response") : &event;
              if (!result ||
                  (stream && event.member_str("type") != "response.completed" &&
                   event.member_str("type") != "response.incomplete"))
                return;
              for (const auto& item : result->find("output")->items())
                if (item.member_str("type") == "function_call")
                  call(item);
                else if (item.member_str("type") == "message")
                  for (const auto& part : item.find("content")->items())
                    text += part.member_str("text");
            } else {
              for (const auto& choice : event.find("choices")->items()) {
                const auto* message = choice.find(stream ? "delta" : "message");
                text += message->member_str("content");
                if (const auto* calls = message->find("tool_calls"))
                  AppendToolDeltas(chat_calls, *calls, stream);
              }
            }
          };
          if (stream)
            response.streaming_body([&](std::string_view chunk) {
              const auto data = chunk.find("data: ");
              Expect(data != std::string_view::npos, "stream uses SSE framing");
              const auto payload = chunk.substr(data + 6);
              if (!payload.starts_with("[DONE]"))
                collect(gufo::json::parse(payload));
              return true;
            });
          else
            collect(gufo::json::parse(response.body));
          for (const auto& tool : chat_calls)
            call(*tool.find("function"));
          Expect(backend.last_request.constrained_tools && backend.completed,
                 "tool request uses constrained generation");
          Expect(paths == fixture.paths,
                 "complete calls and literal arguments retain ownership");
          Expect(text == fixture.text,
                 "ordinary text outside complete tool envelopes survives");
          if (responses && stream)
            Expect(deltas == text,
                   "Responses text deltas agree with the final output");
        }
  }
}

/// TestWildcardToolTypes: a schema whose patternProperties admit typed
/// wildcard parameters, and arguments using them.
inline gufo::json::Value WildcardSchema() {
  return gufo::json::parse(R"({"type":"object",
    "properties":{"value":{"type":"string"}},"required":["value"],
    "patternProperties":{"^x_":{"type":"integer"}}})");
}

inline gufo::json::Value WildcardArguments() {
  return gufo::json::parse(
      R"({"value":"alpha","x_n":1,"x_b":true,"x_z":null,"x_a":[1],"x_o":{"n":1},"x_s":"1"})");
}

/// The production grammar for the wildcard record tool in `format`.
inline std::shared_ptr<const gufo::sampling::JsonConstraint> WildcardGrammar(
    Dialect format) {
  const auto parameters = ToolParameters(WildcardSchema(), false, format);
  Expect(parameters != nullptr, "wildcard tools keep native framing");
  return WithTools(nullptr, {{"record", parameters}}, true, false, format);
}

/// A wildcard `call` in `format` is grammar-admissible and its arguments
/// reach both APIs as `expected`.
inline void CheckWildcardCall(
    Dialect format,
    const std::shared_ptr<const gufo::sampling::JsonConstraint>& grammar,
    const std::string& call, const gufo::json::Value& expected) {
  using gufo::json::Value;
  using Format = Dialect;
  const auto schema = WildcardSchema();
  auto state = grammar->Start();
  for (unsigned char byte : call)
    state = grammar->Advance(state, byte);
  Expect(grammar->Complete(state), "round-trip call is grammar-admissible");
  for (bool responses : {false, true}) {
    auto body = gufo::json::parse(R"({"model":"test-model",
      "messages":[{"role":"user","content":"call record"}],
      "tools":[{"type":"function","function":{"name":"record","strict":false}}],
      "tool_choice":"auto"})");
    auto tool = body["tools"].items()[0];
    tool["function"]["parameters"] = schema;
    body["tools"] = Value::array();
    body["tools"].push_back(std::move(tool));
    FakeBackend backend;
    if (format == Format::kExtension)
      backend.Use(format);
    backend.pieces = {call};
    gufo::server::HttpResponse response;
    if (responses) {
      gufo::server::ChatRequest chat;
      Expect(!gufo::test::DecodeResponseControls(body, &chat),
             "wildcard Responses controls are accepted");
      response = gufo::test::CreateOpenAiResponse(Request(body.dump()), backend,
                                                  chat, 256, {}, false);
    } else {
      response = gufo::test::HandleOpenAiChat(Request(body.dump()), backend);
    }
    Expect(response.status == 200, "wildcard call succeeds");
    const auto output = gufo::json::parse(response.body);
    const auto encoded =
        responses
            ? output.find("output")->items().back().member_str("arguments")
            : output.find("choices")
                  ->items()[0]
                  .find("message")
                  ->find("tool_calls")
                  ->items()[0]
                  .find("function")
                  ->member_str("arguments");
    Expect(encoded == expected.dump(), "wildcard JSON types survive transport");
  }
}

/// TestResponsesLogprobs: only visible source tokens carry Responses scores,
/// identically buffered and streamed. A tool fixture's calls use `dialect`.
struct LogprobFixture {
  std::vector<std::string> pieces;
  std::vector<std::size_t> visible;
  gufo::server::TextGenerationBackend::InitialOutputState initial =
      gufo::server::TextGenerationBackend::InitialOutputState::kContent;
  bool tools = false;
  bool structured = false;
  Dialect dialect = Dialect::kQwen;
};

inline void CheckResponsesLogprobs(
    const std::vector<LogprobFixture>& fixtures) {
  using Backend = gufo::server::TextGenerationBackend;
  using Value = gufo::json::Value;
  for (std::size_t fixture_index = 0; fixture_index < fixtures.size();
       ++fixture_index) {
    const auto& fixture = fixtures[fixture_index];
    for (const unsigned count : {0U, 2U, 20U}) {
      for (const bool limited : {false, true}) {
        FakeBackend backend;
        backend.initial_output_state_override = fixture.initial;
        backend.pieces = fixture.pieces;
        backend.finish_reason = limited ? Backend::FinishReason::kLength
                                        : Backend::FinishReason::kStop;
        gufo::server::ChatRequest chat;
        if (fixture.tools) {
          const auto body = gufo::json::parse(R"({"tools":[{"type":"function",
            "name":"record","parameters":{"type":"object","properties":{
            "value":{"type":"string"}},"required":["value"]}}]})");
          Expect(!gufo::test::DecodeResponseControls(body, &chat),
                 "Responses logprobs tool fixture parses");
          backend.Use(fixture.dialect);
        }
        if (fixture.structured) {
          Expect(!gufo::test::DecodeResponseControls(
                     gufo::json::parse(
                         R"({"text":{"format":{"type":"json_object"}}})"),
                     &chat),
                 "Responses logprobs structured fixture parses");
        }
        // Independent scores identify the source token even when its spelling
        // is repeated in thought, a tool argument and visible text.
        gufo::server::LogprobDecoder decoder;
        for (std::size_t i = 0; i < backend.pieces.size(); ++i) {
          const auto id = static_cast<gufo::sampling::TokenId>(i);
          auto values = decoder.DecodeToken(
              {{id, -1.0 - i}, {}},
              [&](auto token) { return backend.pieces.at(token); });
          for (unsigned top = 1; top < 20; ++top)
            values.entries.push_back({1000 + top, "alternative", -100.0 - top});
          backend.logprob_pieces.push_back(std::move(values));
        }
        const auto baseline =
            gufo::json::parse(gufo::test::CreateOpenAiResponse(
                                  Request("{}"), backend, chat, 128, {}, false)
                                  .body);
        const auto visible_text = [](const Value& response) {
          std::string text;
          for (const auto& item : response.find("output")->items())
            if (item.member_str("type") == "message")
              for (const auto& part : item.find("content")->items())
                text += part.member_str("text");
          return text;
        };
        gufo::sampling::SamplingConfig sampling;
        sampling.logprobs = count;
        const auto buffered = gufo::test::CreateOpenAiResponse(
            Request("{}"), backend, chat, 128, sampling, false);
        const auto body = gufo::json::parse(buffered.body);
        Expect(visible_text(body) == visible_text(baseline),
               "enabling Responses logprobs preserves visible text");
        Expect(body.find("usage")->dump() == baseline.find("usage")->dump(),
               "enabling Responses logprobs preserves usage");
        std::vector<std::size_t> actual;
        const auto check_entries = [&](const Value& entries, bool bytes) {
          std::vector<std::size_t> indices;
          for (const auto& entry : entries.items()) {
            const auto value = entry.find("logprob")->as_double();
            Expect(
                value <= -1 &&
                    value >= -static_cast<double>(fixture.pieces.size()),
                "Responses preserves independently assigned selected scores");
            indices.push_back(static_cast<std::size_t>(-value - 1));
            Expect(entry.find("top_logprobs")->size() == count,
                   "Responses retains the requested candidate count");
            Expect(entry.contains("bytes") == bytes,
                   "Responses uses the part/event byte schemas");
          }
          return indices;
        };
        const auto check_output = [&](const Value& output) {
          auto parts = Value::array();
          for (const auto& item : output.items()) {
            if (item.member_str("type") != "message")
              continue;
            for (const auto& part : item.find("content")->items()) {
              const auto indices = check_entries(*part.find("logprobs"), true);
              actual.insert(actual.end(), indices.begin(), indices.end());
              parts.push_back(part);
            }
          }
          return parts;
        };
        const auto buffered_parts = check_output(*body.find("output"));
        if (actual != fixture.visible)
          std::cerr << "Responses logprobs fixture " << fixture_index << " got "
                    << body.dump() << '\n';
        Expect(actual == fixture.visible,
               "only visible source tokens have Responses scores");
        auto streamed_indices = std::vector<std::size_t>{};
        std::vector<std::size_t> item_indices;
        Value terminal;
        std::size_t sequence = 0;
        const auto stream = gufo::test::CreateOpenAiResponse(
            Request("{}"), backend, chat, 128, sampling, true);
        stream.streaming_body([&](std::string_view chunk) {
          const auto event =
              gufo::json::parse(chunk.substr(chunk.find("\ndata: ") + 7));
          Expect(event.member_size("sequence_number") == sequence++,
                 "logprob events keep contiguous sequence numbers");
          const auto type = event.member_str("type");
          if (type == "response.output_text.delta") {
            const auto indices = check_entries(*event.find("logprobs"), false);
            streamed_indices.insert(streamed_indices.end(), indices.begin(),
                                    indices.end());
            item_indices.insert(item_indices.end(), indices.begin(),
                                indices.end());
          } else if (type == "response.output_text.done") {
            Expect(
                check_entries(*event.find("logprobs"), false) == item_indices,
                "done events contain exactly the accumulated delta scores");
            item_indices.clear();
          } else if (type == "response.content_part.done") {
            (void)check_entries(*event.find("part")->find("logprobs"), true);
          } else if (type.starts_with("response.reasoning") ||
                     type.starts_with("response.function_call_arguments")) {
            Expect(!event.contains("logprobs"),
                   "reasoning and tool events do not acquire text scores");
          }
          if (type == "response.completed" || type == "response.incomplete")
            terminal = *event.find("response");
          return true;
        });
        Expect(streamed_indices == fixture.visible,
               "streaming preserves token order without duplicates");
        actual.clear();
        Expect(
            check_output(*terminal.find("output")).dump() ==
                buffered_parts.dump(),
            "buffered and streamed Responses have identical text and logprobs");
        Expect(terminal.find("usage")->dump() == body.find("usage")->dump(),
               "logprob transport leaves usage unchanged");
      }
    }
  }
}

/// TestToolClosingFraming: the fixtures' calls and client envelopes.
struct ClosingFramingCase {
  std::string text;
  std::size_t calls;
  std::string argument;
  std::string content;
};

inline const std::string& ClosingFramingCall() {
  static const std::string call =
      "<tool_call><function=f><parameter=text>\n42\n</parameter></function></"
      "tool_call>";
  return call;
}

inline const std::string& ClosingFramingEnvelope() {
  static const std::string envelope =
      "<invoke name=\"f\"><parameter name=\"text\">x</parameter></invoke>";
  return envelope;
}

/// Under `format`, only complete declared calls are emitted, and literal
/// content and framing are told apart from request context.
inline void CheckToolClosingFraming(
    Dialect format, const std::vector<ClosingFramingCase>& cases) {
  using gufo::json::Value;
  const auto schema = gufo::json::parse(R"({
    "model":"test-model", "messages":[{"role":"user","content":"use f"}],
    "tools":[{"type":"function","function":{"name":"f","parameters":{
      "type":"object","properties":{"text":{"type":"string"}},
      "required":["text"],"additionalProperties":false}}}]
  })");
  for (const auto& item : cases) {
    for (bool stream : {false, true}) {
      for (bool bytewise : {false, true}) {
        auto body = schema;
        body["stream"] = stream;
        body["tool_choice"] = "auto";
        FakeBackend backend;
        backend.Use(format);
        if (bytewise)
          for (const char byte : item.text)
            backend.pieces.emplace_back(1, byte);
        else
          backend.pieces.push_back(item.text);
        const auto response =
            gufo::test::HandleOpenAiChat(Request(body.dump()), backend);
        Expect(response.status == 200, "framing request succeeds");
        std::vector<Value> calls;
        std::string content;
        std::string finish;
        if (!stream) {
          const auto output = gufo::json::parse(response.body);
          const auto& choice = output.find("choices")->items()[0];
          const auto& message = *choice.find("message");
          content = message.member_str("content");
          finish = choice.member_str("finish_reason");
          if (const auto* found = message.find("tool_calls"))
            calls.assign(found->items().begin(), found->items().end());
        } else {
          response.streaming_body([&](std::string_view part) {
            if (part == "data: [DONE]\n\n")
              return true;
            const auto event = gufo::json::parse(part.substr(6));
            if (event.contains("error"))
              std::cerr << "Framing input: " << item.text
                        << "\nStream error: " << event.dump() << '\n';
            Expect(!event.contains("error"),
                   "quoted examples do not start tentative tool calls");
            for (const auto& choice : event.find("choices")->items()) {
              finish += choice.member_str("finish_reason");
              if (const auto* delta = choice.find("delta")) {
                content += delta->member_str("content");
                if (const auto* found = delta->find("tool_calls"))
                  AppendToolDeltas(calls, *found, stream);
              }
            }
            return true;
          });
        }
        if (calls.size() != item.calls || content != item.content) {
          std::cerr << "Framing input: " << item.text << "\nstream=" << stream
                    << " bytewise=" << bytewise
                    << "\nExpected content: " << item.content
                    << "\nActual content: " << content
                    << "\nExpected calls: " << item.calls
                    << ", actual: " << calls.size() << '\n';
        }
        Expect(calls.size() == item.calls,
               "only complete declared calls are emitted");
        Expect(content == item.content,
               "literal content and framing are distinguished using request "
               "context");
        Expect(finish == (item.calls ? "tool_calls" : "stop"),
               "finish reason agrees with parsed calls");
        if (!calls.empty())
          Expect(calls.back().find("function")->member_str("arguments") ==
                     item.argument,
                 "literal arguments survive exactly");
      }
    }
  }
}

/// Tool calls in `format` as a client sees them through one of the three APIs
/// (0 Chat, 1 Responses, 2 Messages).
struct ToolBoundaryOutput {
  std::string content, reasoning, finish;
  std::vector<std::string> arguments, names;
  bool failed{false};
};

// Exercise public serializers with independent fixtures. Validate event
// ownership too: a delta cannot precede its header or follow its block's close.
// A provider dialect request: its identity, tools and reasoning markup.
struct DialectRequest {
  std::string id;
  std::string tool_choice{"auto"};
  std::string tools;
  gufo::ext::ReasoningMarkup reasoning{"<think>", "</think>"};
  // Responses and Messages only: parse without the tool grammar's framing.
  bool unconstrained{false};
};

inline ToolBoundaryOutput ToolBoundaryRequest(
    const std::vector<std::string>& pieces, Dialect format, int api,
    bool stream,
    FakeBackend::InitialOutputState initial =
        FakeBackend::InitialOutputState::kContent,
    FakeBackend::FinishReason finish = FakeBackend::FinishReason::kStop,
    const DialectRequest* dialect = nullptr) {
  using gufo::json::Value;
  FakeBackend backend;
  backend.pieces = pieces;
  backend.Use(format);
  backend.initial_output_state_override = initial;
  backend.finish_reason = finish;
  backend.stop_sequence = "HALT";
  if (dialect) {
    backend.tool_dialect = dialect->id;
    backend.reasoning = dialect->reasoning;
  }
  auto body = gufo::json::parse(R"({
    "model":"test-model","messages":[{"role":"user","content":"test framing"}],
    "tool_choice":"auto","tools":[
      {"type":"function","function":{"name":"record","parameters":{
        "type":"object","properties":{"text":{"type":"string"},
          "data":{"type":"object"}},"additionalProperties":false}}},
      {"type":"function","function":{"name":"noop","parameters":{
        "type":"object","properties":{},"additionalProperties":false}}}
    ]})");
  body["stream"] = stream;
  body["reasoning_effort"] =
      initial == FakeBackend::InitialOutputState::kContent ? "none" : "low";
  if (dialect) {
    body["tool_choice"] = dialect->tool_choice;
    if (!dialect->tools.empty())
      body["tools"] = gufo::json::parse(dialect->tools);
  }
  gufo::server::HttpResponse response;
  if (api == 0)
    response = gufo::test::HandleOpenAiChat(Request(body.dump()), backend);
  else {
    gufo::server::ChatRequest chat;
    Expect(!gufo::test::DecodeResponseControls(body, &chat),
           "tag boundary controls parse");
    if (dialect && dialect->unconstrained)
      chat.constrained_tools = false;
    response = api == 1 ? gufo::test::CreateOpenAiResponse(
                              Request("{}"), backend, chat, 4096, {}, stream)
                        : gufo::test::CreateAnthropicMessage(
                              Request("{}"), backend, chat, 4096, {}, stream);
  }
  Expect(response.status == 200, "tag boundary request is accepted");
  ToolBoundaryOutput out;
  std::vector<Value> chat_calls;
  std::map<std::size_t, bool> open;
  std::map<std::size_t, std::size_t> tools;
  bool terminal = false;
  const auto header = [&](std::size_t index, const Value& item) {
    Expect(!tools.contains(index), "tool header occurs once");
    Expect(!item.member_str("call_id", item.member_str("id")).empty(),
           "tool header has an ID");
    tools[index] = out.arguments.size();
    out.arguments.emplace_back();
    out.names.push_back(item.member_str("name"));
  };
  const auto item = [&](const Value& value) {
    const auto type = value.member_str("type");
    if (type == "function_call" || type == "tool_use") {
      out.names.push_back(value.member_str("name"));
      out.arguments.push_back(type == "function_call"
                                  ? value.member_str("arguments")
                                  : value.find("input")->dump());
    } else if (type == "thinking")
      out.reasoning += value.member_str("thinking");
    else if (type == "text")
      out.content += value.member_str("text");
    else
      for (const auto* key : {"summary", "content"})
        if (const auto* parts = value.find(key))
          for (const auto& part : parts->items())
            (std::string_view(key) == "summary" ? out.reasoning
                                                : out.content) +=
                part.member_str("text");
  };
  const auto collect = [&](const Value& event) {
    const auto type = event.member_str("type");
    const auto* error = event.find("error");
    if ((error && !error->is_null()) || type == "response.failed") {
      out.failed = true;
      return;
    }
    if (api == 0) {
      for (const auto& choice : event.find("choices")->items()) {
        const auto* message = choice.find(stream ? "delta" : "message");
        out.content += message->member_str("content");
        out.reasoning += message->member_str("reasoning_content");
        if (const auto* calls = message->find("tool_calls")) {
          Expect(!terminal, "tool deltas precede the terminal event");
          AppendToolDeltas(chat_calls, *calls, stream);
        }
        if (!choice.member_str("finish_reason").empty()) {
          Expect(!terminal, "one terminal choice");
          terminal = true;
          out.finish = choice.member_str("finish_reason");
        }
      }
    } else if (!stream) {
      for (const auto& value :
           event.find(api == 1 ? "output" : "content")->items())
        item(value);
      out.finish = event.member_str(api == 1 ? "status" : "stop_reason");
      terminal = true;
    } else {
      const auto index = event.member_size(api == 1 ? "output_index" : "index");
      if (type == "response.output_item.added" ||
          type == "content_block_start") {
        if (terminal || open.contains(index)) {
          std::cerr << "duplicate block api=" << api
                    << " event=" << event.dump() << "\nraw=";
          for (const auto& piece : pieces)
            std::cerr << piece;
          std::cerr << '\n';
        }
        Expect(!terminal && !open.contains(index),
               "each output block starts exactly once");
        open[index] = true;
        const auto& value = *event.find(api == 1 ? "item" : "content_block");
        if (value.member_str("type") == "function_call" ||
            value.member_str("type") == "tool_use")
          header(index, value);
      } else if (type == "response.output_item.done" ||
                 type == "content_block_stop") {
        Expect(open.contains(index) && open[index],
               "each output block closes exactly once");
        if (api == 1 && tools.contains(index))
          Expect(event.find("item")->member_str("arguments") ==
                     out.arguments[tools.at(index)],
                 "done tool item equals its accumulated deltas");
        open[index] = false;
      } else if (type == "response.function_call_arguments.delta" ||
                 type == "content_block_delta") {
        Expect(!terminal && open.contains(index) && open[index],
               "deltas belong to an open block");
        const auto* delta = event.find("delta");
        if (api == 1 || delta->member_str("type") == "input_json_delta") {
          Expect(tools.contains(index), "arguments follow their tool header");
          out.arguments[tools.at(index)] +=
              api == 1 ? event.member_str("delta")
                       : delta->member_str("partial_json");
        } else if (delta->member_str("type") == "thinking_delta")
          out.reasoning += delta->member_str("thinking");
        else if (delta->member_str("type") == "text_delta")
          out.content += delta->member_str("text");
      } else if (type == "response.function_call_arguments.done") {
        Expect(
            open.contains(index) && open[index] && tools.contains(index) &&
                event.member_str("arguments") == out.arguments[tools.at(index)],
            "argument done event matches its live tool");
      } else if (type == "response.output_text.delta")
        out.content += event.member_str("delta");
      else if (type == "response.reasoning_summary_text.delta")
        out.reasoning += event.member_str("delta");
      else if (type == "response.completed" || type == "response.incomplete" ||
               type == "message_delta") {
        Expect(!terminal, "one terminal event");
        terminal = true;
        for (const auto& [_, active] : open)
          Expect(!active, "all blocks close before the terminal event");
        out.finish = api == 1 ? event.find("response")->member_str("status")
                              : event.find("delta")->member_str("stop_reason");
      }
    }
  };
  if (stream)
    response.streaming_body([&](std::string_view chunk) {
      if (chunk != "data: [DONE]\n\n")
        collect(gufo::json::parse(chunk.substr(chunk.find("data: ") + 6)));
      return true;
    });
  else
    collect(gufo::json::parse(response.body));
  for (const auto& call : chat_calls) {
    Expect(!call.member_str("id").empty(), "Chat tools have stable identities");
    out.names.push_back(call.find("function")->member_str("name"));
    out.arguments.push_back(call.find("function")->member_str("arguments"));
  }
  Expect(terminal || out.failed, "stream terminates or reports its error");
  return out;
}

/// TestToolTagBoundaries: every split and interruption of a call framed by
/// one of `framings` (opening and closing around its text argument), and of
/// a following `noop` call, preserves values, phases and preceding calls.
inline void CheckToolTagBoundaries(
    Dialect format,
    const std::vector<std::pair<std::string, std::string>>& framings,
    const std::string& noop) {
  using Initial = FakeBackend::InitialOutputState;
  using Finish = FakeBackend::FinishReason;
  const auto bytewise = [](const std::string& raw) {
    std::vector<std::string> pieces;
    for (const char byte : raw)
      pieces.emplace_back(1, byte);
    return pieces;
  };
  for (const auto initial : {Initial::kReasoning, Initial::kAuto})
    for (const auto finish : {Finish::kLength, Finish::kStopSequence}) {
      const std::string phase = "<think>Check.</think>\n";
      for (const int api : {0, 1, 2})
        for (std::size_t cut = 0; cut <= phase.size(); ++cut) {
          const auto raw = phase.substr(0, cut);
          const auto buffered =
              ToolBoundaryRequest({raw}, format, api, false, initial, finish);
          const auto streamed = ToolBoundaryRequest(bytewise(raw), format, api,
                                                    true, initial, finish);
          Expect(!streamed.failed && !buffered.failed &&
                     streamed.arguments.empty() &&
                     streamed.content == buffered.content &&
                     streamed.reasoning == buffered.reasoning &&
                     streamed.reasoning.find("<think>") == std::string::npos &&
                     streamed.reasoning.find("</think>") == std::string::npos,
                 "interruption within a thinking tag preserves the admitted "
                 "phase without opening a tool");
        }
    }
  for (const auto& [opening, closing] : framings) {
    for (const std::string value :
         {"", "\r", "\n", " \t\r\n", "café 🍵 \"quoted\" \\",
          "literal <think></think> <tool_call></tool_call> <|im_end|>",
          "line\n</parameter> is data\n</parameter>\rX\nlast"}) {
      const auto raw = opening + value + closing;
      auto expected = gufo::json::Value::object();
      expected["text"] = value;
      for (const int api : {0, 1, 2}) {
        const auto buffered = ToolBoundaryRequest({raw}, format, api, false);
        if (buffered.failed ||
            buffered.arguments != std::vector<std::string>{expected.dump()} ||
            !buffered.content.empty() || !buffered.reasoning.empty()) {
          std::cerr << "buffered boundary api=" << api << " raw=" << raw
                    << " content=" << buffered.content
                    << " reasoning=" << buffered.reasoning << '\n';
          for (const auto& argument : buffered.arguments)
            std::cerr << "arguments=" << argument << '\n';
        }
        Expect(!buffered.failed &&
                   buffered.arguments ==
                       std::vector<std::string>{expected.dump()} &&
                   buffered.content.empty() && buffered.reasoning.empty(),
               "buffered fixture retains the independent literal value");
        // Every two-piece split, plus a stream that splits every byte.
        for (std::size_t cut = 0; cut <= raw.size() + 1; ++cut) {
          const auto streamed = ToolBoundaryRequest(
              cut > raw.size() ? bytewise(raw)
                               : std::vector<std::string>{raw.substr(0, cut),
                                                          raw.substr(cut)},
              format, api, true);
          if (streamed.failed || streamed.arguments != buffered.arguments)
            std::cerr << "tag split format=" << static_cast<int>(format)
                      << " api=" << api << " cut=" << cut << " raw=" << raw
                      << '\n';
          Expect(!streamed.failed && streamed.arguments == buffered.arguments &&
                     streamed.names == buffered.names &&
                     streamed.content.empty() && streamed.reasoning.empty(),
                 "all tag splits preserve values and hide native framing");
        }
      }
    }
    const std::string call = opening + "value" + closing;
    for (const auto initial :
         {Initial::kContent, Initial::kReasoning, Initial::kAuto})
      for (const bool implicit : {false, true}) {
        if (implicit && initial != Initial::kReasoning)
          continue;
        const auto prefix = initial == Initial::kContent ? std::string{}
                            : implicit
                                ? std::string("Check tags.\n\n")
                                : (initial == Initial::kAuto ? "<think>" : "") +
                                      std::string("Check tags.</think>\n");
        const auto raw = prefix + call + "\n" + noop;
        for (const int api : {0, 1, 2}) {
          const auto buffered =
              ToolBoundaryRequest({raw}, format, api, false, initial);
          for (std::size_t cut = 0; cut <= raw.size(); ++cut) {
            const auto streamed =
                ToolBoundaryRequest({raw.substr(0, cut), raw.substr(cut)},
                                    format, api, true, initial);
            if (streamed.failed || streamed.arguments != buffered.arguments ||
                Trimmed(streamed.reasoning) != Trimmed(buffered.reasoning))
              std::cerr << "phase split api=" << api << " cut=" << cut
                        << " initial=" << static_cast<int>(initial)
                        << " implicit=" << implicit << " raw=" << raw
                        << "\nstreamed reasoning=" << streamed.reasoning
                        << "\nbuffered reasoning=" << buffered.reasoning
                        << '\n';
            Expect(
                !streamed.failed && !buffered.failed &&
                    streamed.arguments == buffered.arguments &&
                    streamed.names ==
                        std::vector<std::string>{"record", "noop"} &&
                    Trimmed(streamed.reasoning) ==
                        Trimmed(buffered.reasoning) &&
                    Trimmed(streamed.reasoning) ==
                        (initial == Initial::kContent ? "" : "Check tags.") &&
                    streamed.content == buffered.content &&
                    Trimmed(streamed.content).empty(),
                "reasoning boundaries and successive calls agree across "
                "transports");
          }
        }
      }
    for (const int api : {0, 1, 2})
      for (const bool enabled : {false, true}) {
        const auto raw = "<think>Check tags.</think>\n" + call;
        const auto initial = enabled ? Initial::kReasoning : Initial::kContent;
        for (const bool stream : {false, true}) {
          const auto output =
              ToolBoundaryRequest(bytewise(raw), format, api, stream, initial);
          Expect(
              !output.failed &&
                  Trimmed(output.reasoning) == (enabled ? "Check tags." : "") &&
                  output.content ==
                      (enabled ? "" : "<think>Check tags.</think>\n") &&
                  output.arguments ==
                      std::vector<std::string>{R"({"text":"value"})"},
              "an opening think tag follows the admitted initial phase");
        }
      }
    // Stop/length at every byte of both calls, including their opening and
    // closing tags. A partial JSON prefix must never be repaired into a call.
    for (const auto finish : {Finish::kLength, Finish::kStopSequence})
      for (const int api : {0, 1, 2})
        for (std::size_t cut = 0; cut <= call.size(); ++cut) {
          const auto raw =
              "Check.</think>\n" + noop + "\n" + call.substr(0, cut);
          const auto buffered = ToolBoundaryRequest(
              {raw}, format, api, false, Initial::kReasoning, finish);
          const auto streamed = ToolBoundaryRequest(
              bytewise(raw), format, api, true, Initial::kReasoning, finish);
          Expect(
              !streamed.failed && !buffered.failed &&
                  streamed.arguments.size() >= buffered.arguments.size() &&
                  streamed.arguments.size() <= buffered.arguments.size() + 1 &&
                  streamed.content == buffered.content &&
                  Trimmed(streamed.reasoning) == "Check.",
              "interrupted tags retain preceding calls and reasoning");
          for (std::size_t i = 0; i < buffered.arguments.size(); ++i)
            Expect(streamed.arguments[i] == buffered.arguments[i],
                   "calls completed before interruption remain unchanged");
          if (streamed.arguments.size() > buffered.arguments.size()) {
            bool invalid = false;
            try {
              (void)gufo::json::parse(streamed.arguments.back());
            } catch (const std::exception&) {
              invalid = true;
            }
            Expect(invalid, "an interrupted prefix is not executable JSON");
          }
        }
  }
}

/// TestStreamingQuotedAndMalformedTools: typed `data` and backticks stay
/// argument data, quoted example calls never stream as calls, and conflicting
/// duplicate parameters fail. `parameter` frames a string text parameter and
/// `typed_parameter` a typed (JSON) data parameter.
inline void CheckQuotedAndMalformedTools(
    Dialect format, const std::string& opening,
    const std::function<std::string(const std::string&)>& parameter,
    const std::function<std::string(const std::string&)>& typed_parameter,
    const std::string& closing, const std::string& data) {
  const auto call = opening + parameter("value") + closing;
  for (const int api : {0, 1, 2}) {
    {
      const auto raw = opening + typed_parameter(data) + closing;
      std::vector<std::string> pieces;
      for (const char byte : raw)
        pieces.emplace_back(1, byte);
      const auto output = ToolBoundaryRequest(pieces, format, api, true);
      auto expected = gufo::json::Value::object();
      expected["data"] = gufo::json::parse(data);
      Expect(
          !output.failed &&
              output.arguments == std::vector<std::string>{expected.dump()} &&
              output.content.empty() && output.reasoning.empty(),
          "JSON string delimiters inside typed parameters remain argument "
          "data");
    }
    {
      const auto raw = opening + parameter("unmatched ` in data") + closing +
                       "\n" + opening + parameter("later ` in data") + closing;
      std::vector<std::string> pieces;
      for (const char byte : raw)
        pieces.emplace_back(1, byte);
      for (const bool stream : {false, true}) {
        const auto output = ToolBoundaryRequest(pieces, format, api, stream);
        Expect(
            !output.failed && Trimmed(output.content).empty() &&
                output.reasoning.empty() &&
                output.arguments ==
                    std::vector<std::string>{
                        R"({"text":"unmatched ` in data"})",
                        R"({"text":"later ` in data"})"},
            "backticks inside arguments cannot quote a subsequent tool call");
      }
    }
    for (const auto& quote : {std::string("`"), std::string("```\n")}) {
      const auto example = "Example: " + quote + call + quote + "\n";
      for (const bool reasoning : {false, true}) {
        const auto raw = example + (reasoning ? "</think>\n" : "") + call;
        std::vector<std::string> pieces;
        for (const char byte : raw)
          pieces.emplace_back(1, byte);
        const auto initial = reasoning
                                 ? FakeBackend::InitialOutputState::kReasoning
                                 : FakeBackend::InitialOutputState::kContent;
        const auto buffered =
            ToolBoundaryRequest({raw}, format, api, false, initial);
        const auto streamed =
            ToolBoundaryRequest(pieces, format, api, true, initial);
        Expect(!streamed.failed && !buffered.failed &&
                   streamed.names == std::vector<std::string>{"record"} &&
                   streamed.arguments ==
                       std::vector<std::string>{R"({"text":"value"})"} &&
                   streamed.content == buffered.content &&
                   Trimmed(streamed.reasoning) == Trimmed(buffered.reasoning),
               "closing quotes never turn a streamed example into a phantom "
               "call");
      }
    }
    // Keep existing duplicate-parameter semantics. Once conflicting bytes
    // have been streamed, report failure instead of completing an unsafe
    // call.
    for (const bool conflicting : {false, true}) {
      const auto raw = opening + parameter("value") +
                       parameter(conflicting ? "changed" : "value") + closing;
      std::vector<std::string> pieces;
      for (const char byte : raw)
        pieces.emplace_back(1, byte);
      const auto streamed = ToolBoundaryRequest(pieces, format, api, true);
      if (!conflicting) {
        Expect(!streamed.failed &&
                   streamed.arguments ==
                       std::vector<std::string>{R"({"text":"value"})"},
               "identical duplicate parameters do not duplicate argument "
               "deltas");
      } else {
        Expect(streamed.failed && streamed.finish.empty() &&
                   !streamed.arguments.empty(),
               "conflicting parameters fail without a successful terminal "
               "event");
        bool invalid = false;
        try {
          (void)gufo::json::parse(streamed.arguments.back());
        } catch (const std::exception&) {
          invalid = true;
        }
        Expect(invalid,
               "conflicting tool data is never completed into executable JSON");
      }
    }
  }
}

/// TestStreamingStopsAtRejectedParameter: a streamed call whose `raw` text
/// carries a schema-rejected data parameter fails safely, streaming neither
/// it nor the arguments after it.
inline void CheckStreamingStopsAtRejectedParameter(Dialect format,
                                                   const std::string& raw) {
  std::vector<std::string> bytewise;
  for (const char byte : raw)
    bytewise.emplace_back(1, byte);
  for (const auto& pieces : {std::vector<std::string>{raw}, bytewise}) {
    for (const int api : {0, 1, 2}) {
      const auto output = ToolBoundaryRequest(pieces, format, api, true);
      Expect(output.failed, "a rejected streamed call fails safely");
      for (const auto& arguments : output.arguments) {
        Expect(arguments.find("data") == std::string::npos,
               "a schema-rejected parameter is not streamed");
        Expect(arguments.find("later") == std::string::npos,
               "arguments after a rejected parameter are not streamed");
      }
    }
  }
}

/// TestIncrementalToolArguments: a call's string argument, framed by
/// `opening` and `closing`, streams incrementally through all three APIs,
/// and a disconnect mid-call cancels generation.
inline void CheckIncrementalToolArguments(Dialect format,
                                          const std::string& opening,
                                          const std::string& closing) {
  using gufo::json::Value;
  const std::string value =
      "first line\nliteral </parameter> is data\n"
      "<tool_call> and <|im_end|> stay literal; \"quoted\" \\ café";
  for (const int api : {0, 1, 2})
    for (const bool reasoning : {false, true}) {
      FakeBackend backend;
      backend.Use(format);
      backend.block_after_first_piece = true;
      backend.pieces = {(reasoning ? "Check briefly.</think>\n" : "") +
                        opening + value.substr(0, 10)};
      // Exercise every byte boundary, including UTF-8 and escaped JSON.
      for (const char byte : value.substr(10) + closing)
        backend.pieces.emplace_back(1, byte);
      auto body = gufo::json::parse(R"({
        "model":"test-model","stream":true,
        "messages":[{"role":"user","content":"record the literal text"}],
        "tools":[{"type":"function","function":{"name":"record",
          "parameters":{"type":"object","properties":{"text":{"type":"string"}},
            "required":["text"],"additionalProperties":false}}}],
        "tool_choice":"required"})");
      if (reasoning)
        body["reasoning_effort"] = "low";
      gufo::server::HttpResponse response;
      if (api == 0) {
        response = gufo::test::HandleOpenAiChat(Request(body.dump()), backend);
      } else {
        gufo::server::ChatRequest chat;
        Expect(!gufo::test::DecodeResponseControls(body, &chat),
               "stream fixture controls parse");
        chat.reasoning.enabled = reasoning;
        response = api == 1 ? gufo::test::CreateOpenAiResponse(
                                  Request("{}"), backend, chat, 512, {}, true)
                            : gufo::test::CreateAnthropicMessage(
                                  Request("{}"), backend, chat, 512, {}, true);
      }
      std::mutex mutex;
      std::condition_variable condition;
      std::string arguments, name, id, content;
      std::size_t fragments = 0, headers = 0;
      bool failed = false;
      std::jthread writer([&] {
        response.streaming_body([&](std::string_view chunk) {
          if (chunk == "data: [DONE]\n\n")
            return true;
          const auto event =
              gufo::json::parse(chunk.substr(chunk.find("data: ") + 6));
          const std::lock_guard lock(mutex);
          failed |= event.contains("error") ||
                    event.member_str("type") == "response.failed";
          const auto append = [&](std::string piece) {
            if (!piece.empty()) {
              arguments += piece;
              ++fragments;
            }
          };
          const auto header = [&](const Value& item) {
            name = item.member_str("name");
            id = item.member_str("call_id", item.member_str("id"));
            ++headers;
          };
          if (api == 0) {
            if (const auto* choices = event.find("choices"))
              for (const auto& choice : choices->items()) {
                const auto* delta = choice.find("delta");
                content += delta->member_str("content");
                if (const auto* calls = delta->find("tool_calls"))
                  for (const auto& call : calls->items()) {
                    Expect(call.member_size("index") == 0,
                           "argument deltas keep their tool index");
                    if (!call.member_str("id").empty()) {
                      id = call.member_str("id");
                      name = call.find("function")->member_str("name");
                      ++headers;
                    }
                    append(call.find("function")->member_str("arguments"));
                  }
              }
          } else if (api == 1) {
            if (event.member_str("type") == "response.output_item.added" &&
                event.find("item")->member_str("type") == "function_call")
              header(*event.find("item"));
            if (event.member_str("type") ==
                "response.function_call_arguments.delta")
              append(event.member_str("delta"));
            if (event.member_str("type") == "response.output_text.delta")
              content += event.member_str("delta");
          } else {
            if (event.member_str("type") == "content_block_start" &&
                event.find("content_block")->member_str("type") == "tool_use")
              header(*event.find("content_block"));
            if (const auto* delta = event.find("delta")) {
              if (delta->member_str("type") == "input_json_delta")
                append(delta->member_str("partial_json"));
              if (delta->member_str("type") == "text_delta")
                content += delta->member_str("text");
            }
          }
          condition.notify_all();
          return true;
        });
      });
      Expect(backend.WaitForFirstPiece(), "model reaches the partial call");
      bool live = false;
      {
        std::unique_lock lock(mutex);
        live = condition.wait_for(lock, 2s, [&] {
          return arguments.find("first line") != std::string::npos;
        });
        Expect(!backend.completed, "generation is still blocked");
      }
      backend.Release();
      writer.join();
      Expect(live, "tool argument bytes arrive before generation completes");
      Expect(!failed, "fragmented tool stream completes without an error");
      Expect(headers == 1 && !id.empty() && name == "record",
             "one stable tool header is emitted");
      Expect(fragments > 2, "arguments arrive incrementally");
      Expect(gufo::json::parse(arguments).member_str("text") == value,
             "fragment assembly preserves literal argument bytes");
      Expect(content.empty(), "tool markup does not leak into content");
      // Disconnect while the same backend is still producing arguments.
      // The compatibility serializers must propagate a failed writer too.
      backend.completed = false;
      backend.block_after_first_piece = false;
      gufo::server::ChatRequest cancelled_chat;
      Expect(!gufo::test::DecodeResponseControls(body, &cancelled_chat),
             "cancelled tool controls parse");
      cancelled_chat.reasoning.enabled = reasoning;
      auto cancelled_response =
          api == 0 ? gufo::test::HandleOpenAiChat(Request(body.dump()), backend)
          : api == 1
              ? gufo::test::CreateOpenAiResponse(Request("{}"), backend,
                                                 cancelled_chat, 512, {}, true)
              : gufo::test::CreateAnthropicMessage(
                    Request("{}"), backend, cancelled_chat, 512, {}, true);
      bool disconnected = false;
      cancelled_response.streaming_body([&](std::string_view chunk) {
        if (chunk == "data: [DONE]\n\n")
          return true;
        const auto event =
            gufo::json::parse(chunk.substr(chunk.find("data: ") + 6));
        if (const auto* choices = event.find("choices"))
          for (const auto& choice : choices->items())
            disconnected |= choice.find("delta")->contains("tool_calls");
        disconnected |= event.member_str("type") ==
                        "response.function_call_arguments.delta";
        if (const auto* delta = event.find("delta");
            delta && delta->is_object())
          disconnected |= delta->member_str("type") == "input_json_delta";
        return !disconnected;
      });
      Expect(disconnected && !backend.completed,
             "disconnecting a partial tool cancels backend generation");
    }
}

/// TestModelSamplingDefaults: the backend's output constraint, which model
/// sampling presets must preserve.
inline void ConstrainDefaultOutput(FakeBackend& backend) {
  auto constraint = std::make_shared<gufo::sampling::TokenConstraint>();
  constraint->grammar = gufo::sampling::JsonConstraint::Object();
  constraint->vocabulary =
      std::make_shared<gufo::sampling::ConstraintVocabulary>(
          2, [](std::uint32_t id) {
            return gufo::sampling::ConstraintVocabulary::Piece{
                .text = id == 0 ? "{}" : "", .stop = id == 1};
          });
  backend.defaults.sampling.constraint = constraint;
}

/// Sends a request with extra `fields` and returns the sampling the backend
/// received.
inline gufo::sampling::SamplingConfig SendWithModelDefaults(
    FakeBackend& backend, std::string fields) {
  const auto response = gufo::test::HandleOpenAiChat(
      Request("{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\","
              "\"content\":\"hello\"}]" +
              fields + "}"),
      backend);
  Expect(response.status == 200, "Model default request accepted");
  Expect(
      backend.last_sampling.constraint == backend.defaults.sampling.constraint,
      "Model presets preserve output constraints");
  return backend.last_sampling;
}

}  // namespace
