#include "src/serving/api/openai_chat.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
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
#include "src/models/deepseek41flash/chat_template.hpp"
#include "src/models/deepseek41flash/text_contract.hpp"
#include "src/runtime/constraint/json_constraint.hpp"

using gufo::tokenization::kImEnd;

namespace {

using namespace std::chrono_literals;

/// The tool dialects these tests select: the built-in JSON and Qwen formats
/// and DeepSeek V4.1's registered dialect, which main() registers.
enum class Dialect { kJson, kQwen, kDeepSeek };

const gufo::sampling::JsonConstraint::ToolSyntax& DeepSeekSyntax() {
  return gufo::models::deepseek_v41_flash::ToolGrammarSyntax();
}

std::shared_ptr<const gufo::sampling::JsonConstraint> WithTools(
    std::shared_ptr<const gufo::sampling::JsonConstraint> answer,
    std::vector<gufo::sampling::JsonConstraint::Tool> tools, bool required,
    bool parallel, Dialect dialect) {
  using JsonConstraint = gufo::sampling::JsonConstraint;
  if (dialect == Dialect::kDeepSeek)
    return JsonConstraint::WithTools(std::move(answer), std::move(tools),
                                     required, parallel, DeepSeekSyntax());
  return JsonConstraint::WithTools(
      std::move(answer), std::move(tools), required, parallel,
      dialect == Dialect::kQwen ? JsonConstraint::ToolFormat::kQwen
                                : JsonConstraint::ToolFormat::kJson);
}

std::shared_ptr<const gufo::sampling::JsonConstraint> ToolParameters(
    const gufo::json::Value& schema, bool strict, Dialect dialect) {
  using JsonConstraint = gufo::sampling::JsonConstraint;
  if (dialect == Dialect::kDeepSeek)
    return JsonConstraint::ToolParameters(schema, strict, DeepSeekSyntax());
  return JsonConstraint::ToolParameters(
      schema, strict,
      dialect == Dialect::kQwen ? JsonConstraint::ToolFormat::kQwen
                                : JsonConstraint::ToolFormat::kJson);
}

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "Assertion failed: " << message << "\n";
    std::exit(1);
  }
}

bool Accepts(const gufo::sampling::JsonConstraint& grammar,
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
std::string Trimmed(const std::string& value) {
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
      bool qwen_verbatim_values = false, bool qwen_compact_call_header = false)
      : inner_(std::move(inner)),
        progress_(std::move(progress)),
        tool_format_(tool_format),
        reasoning_(std::move(reasoning)),
        tool_dialect_(std::move(tool_dialect)),
        qwen_verbatim_values_(qwen_verbatim_values),
        qwen_compact_call_header_(qwen_compact_call_header) {}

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

private:
  std::shared_ptr<GenerationRequest> inner_;
  std::vector<Backend::PromptProgress> progress_;
  const std::optional<gufo::sampling::JsonConstraint::ToolFormat> tool_format_;
  const gufo::ext::ReasoningMarkup reasoning_;
  const std::optional<std::string> tool_dialect_;
  const bool qwen_verbatim_values_;
  const bool qwen_compact_call_header_;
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
    for (std::size_t index = 0; index < pieces.size(); ++index) {
      const std::string& piece = pieces[index];
      const std::optional<gufo::tokenization::TokenId> piece_id =
          index < piece_ids.size() ? piece_ids[index] : std::nullopt;
      const auto* probabilities =
          sampling.logprobs && result.tokens.size() < logprob_pieces.size()
              ? &logprob_pieces[result.tokens.size()]
              : nullptr;
      if (probabilities)
        result.logprobs.push_back(*probabilities);
      if ((is_cancelled && is_cancelled()) ||
          (on_token && !on_token(gufo::server::TokenPiece(piece, probabilities,
                                                          piece_id)))) {
        result.cancelled = true;
        result.finish_reason = FinishReason::kCancelled;
        return result;
      }
      result.text += piece;
      result.tokens.push_back(
          piece_id.value_or(static_cast<gufo::tokenization::TokenId>(index)));
      result.piece_ends.push_back(
          (result.piece_ends.empty() ? 0 : result.piece_ends.back()) +
          piece.size());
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
        qwen_compact_call_header);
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
  void Use(Dialect dialect) {
    using Format = gufo::sampling::JsonConstraint::ToolFormat;
    tool_format.reset();
    tool_dialect.reset();
    if (dialect == Dialect::kDeepSeek)
      tool_dialect =
          std::string(gufo::models::deepseek_v41_flash::kToolDialectId);
    else
      tool_format = dialect == Dialect::kQwen ? Format::kQwen : Format::kJson;
  }
  gufo::ext::ReasoningMarkup reasoning{"<think>", "</think>"};
  std::string cache_miss_reason;
  // The control tokens this backend emits by id, and the id each piece was
  // emitted under; empty means the backend reports no token identities.
  std::vector<std::pair<std::string, std::uint32_t>> control_vocabulary;
  std::vector<std::optional<gufo::tokenization::TokenId>> piece_ids;
  [[nodiscard]] std::vector<std::pair<std::string, std::uint32_t>>
  SpecialTokenVocabulary() const override {
    return control_vocabulary;
  }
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

gufo::server::HttpRequest Request(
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

void AppendToolDeltas(std::vector<gufo::json::Value>& calls,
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

void TestStreamingIsLive() {
  FakeBackend backend;
  backend.pieces = {"Hel<tool_call>", "lo"};
  backend.finish_reason =
      gufo::server::TextGenerationBackend::FinishReason::kLength;
  backend.block_after_first_piece = true;

  auto response = gufo::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"hello"}],
        "max_tokens":2,
        "stream":true,
        "stream_options":{"include_usage":true}
      })"),
                                                 backend);
  Expect(response.status == 200, "Streaming request is accepted");
  Expect(static_cast<bool>(response.streaming_body),
         "Streaming request returns a streaming body");

  std::mutex output_mutex;
  std::condition_variable output_condition;
  std::string output;
  std::jthread writer([&] {
    response.streaming_body([&](std::string_view chunk) {
      {
        const std::lock_guard<std::mutex> lock(output_mutex);
        output.append(chunk);
      }
      output_condition.notify_all();
      return true;
    });
  });

  Expect(backend.WaitForFirstPiece(), "Backend emits the first token");
  {
    std::unique_lock<std::mutex> lock(output_mutex);
    Expect(output_condition.wait_for(
               lock, 2s,
               [&] {
                 return output.find(R"("content":"Hel<tool_call>")") !=
                        std::string::npos;
               }),
           "First content delta is written promptly");
    Expect(!backend.completed.load(),
           "First content delta arrives before generation completes");
  }

  backend.Release();
  writer.join();

  Expect(output.find(R"("finish_reason":"length")") != std::string::npos,
         "Token limit is reported as finish_reason length");
  Expect(output.find(R"("prompt_tokens":7)") != std::string::npos,
         "Usage is emitted when requested");
  Expect(output.find(R"("cached_tokens":5)") != std::string::npos,
         "Usage reports transparently reused prompt tokens");
  Expect(output.find(R"("prefill_tokens":2)") != std::string::npos,
         "Usage reports actual prefill work");
  Expect(output.find(R"("prompt_n":2)") != std::string::npos,
         "Timings exclude cached tokens");
  Expect(output.find(R"("prompt_tokens_per_second":800)") != std::string::npos,
         "Usage throughput counts only tokens actually prefilled");
  Expect(output.find(R"("prefill_ms":2.5)") != std::string::npos,
         "Usage reports server prefill time");
  Expect(output.find(R"("decode_ms":4)") != std::string::npos,
         "Usage reports server decode time");
  Expect(
      output.find(R"("requested_logical_concurrency":4)") != std::string::npos,
      "Usage reports configured logical concurrency");
  Expect(
      output.find(R"("execution_plan":"serial-fallback")") != std::string::npos,
      "Usage reports the executed serving plan");
  Expect(output.ends_with("data: [DONE]\n\n"),
         "Stream terminates with the OpenAI DONE sentinel");
  Expect(response.stream_log &&
             response.stream_log->details.find("cached_tokens=5") !=
                 std::string::npos &&
             response.stream_log->details.find("finish=length") !=
                 std::string::npos,
         "Streaming completion retains request diagnostics");
}

void TestLessThanProseStreamsBeforeCompletion() {
  FakeBackend backend;
  backend.pieces = {"3 < 5 and x < y", " are comparisons."};
  backend.block_after_first_piece = true;
  auto response = gufo::server::HandleOpenAiChat(Request(R"({
    "model":"test-model","messages":[{"role":"user","content":"explain"}],
    "tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}],
    "stream":true,"reasoning_effort":"none"
  })"),
                                                 backend);
  std::mutex mutex;
  std::condition_variable ready;
  std::string content;
  std::jthread writer([&] {
    response.streaming_body([&](std::string_view part) {
      if (part == "data: [DONE]\n\n")
        return true;
      const auto event = gufo::json::parse(part.substr(6));
      {
        const std::lock_guard lock(mutex);
        for (const auto& choice : event.find("choices")->items()) {
          if (const auto* delta = choice.find("delta"))
            content += delta->member_str("content");
        }
      }
      ready.notify_all();
      return true;
    });
  });
  Expect(backend.WaitForFirstPiece(), "backend reaches the comparison prose");
  bool arrived;
  {
    std::unique_lock lock(mutex);
    arrived =
        ready.wait_for(lock, 2s, [&] { return content == backend.pieces[0]; });
  }
  const auto completed = backend.completed.load();
  backend.Release();
  writer.join();
  Expect(arrived && !completed,
         "all comparison prose streams while generation is still blocked");
  Expect(content == "3 < 5 and x < y are comparisons.",
         "comparison content stays exact");
}

void TestCachePromptOption() {
  for (bool stream : {false, true}) {
    for (const auto value : {"true", "false", "null", "0", "\"false\""}) {
      FakeBackend backend;
      auto response = gufo::server::HandleOpenAiChat(
          Request(
              std::string(
                  R"({"model":"test-model","messages":[{"role":"user","content":"hello"}],"stream":)") +
              (stream ? "true" : "false") + R"(,"cache_prompt":)" + value +
              "}"),
          backend);
      // As in llama-server, null keeps the default.
      const bool valid = std::string_view(value) == "true" ||
                         std::string_view(value) == "false" ||
                         std::string_view(value) == "null";
      Expect(response.status == (valid ? 200 : 400),
             "cache_prompt accepts only JSON booleans or null");
      if (valid) {
        if (response.streaming_body)
          response.streaming_body([](std::string_view) { return true; });
        Expect(backend.last_request.cache_prompt ==
                   (std::string_view(value) != "false"),
               "cache_prompt reaches both buffered and streaming backends");
      }
    }
  }
}

void TestCachePersistOption() {
  for (bool stream : {false, true}) {
    for (const auto value : {"true", "false", "null", "0", "\"false\""}) {
      FakeBackend backend;
      auto response = gufo::server::HandleOpenAiChat(
          Request(
              std::string(
                  R"({"model":"test-model","messages":[{"role":"user","content":"hello"}],"stream":)") +
              (stream ? "true" : "false") + R"(,"cache_persist":)" + value +
              "}"),
          backend);
      const bool valid = std::string_view(value) == "true" ||
                         std::string_view(value) == "false" ||
                         std::string_view(value) == "null";
      Expect(response.status == (valid ? 200 : 400),
             "cache_persist accepts only JSON booleans or null");
      if (valid) {
        if (response.streaming_body)
          response.streaming_body([](std::string_view) { return true; });
        Expect(backend.last_request.cache_persist ==
                   (std::string_view(value) != "false"),
               "cache_persist reaches both buffered and streaming backends");
        Expect(backend.last_request.cache_prompt,
               "cache_persist leaves prompt reuse enabled");
      } else {
        Expect(response.body.find("invalid_cache_persist") != std::string::npos,
               "a non-boolean cache_persist names its error code");
      }
    }
  }
}

void TestCacheCaptureOption() {
  for (bool stream : {false, true}) {
    for (const auto value : {"true", "false", "null", "0", "\"false\""}) {
      FakeBackend backend;
      auto response = gufo::server::HandleOpenAiChat(
          Request(
              std::string(
                  R"({"model":"test-model","messages":[{"role":"user","content":"hello"}],"stream":)") +
              (stream ? "true" : "false") + R"(,"cache_capture":)" + value +
              "}"),
          backend);
      const bool valid = std::string_view(value) == "true" ||
                         std::string_view(value) == "false" ||
                         std::string_view(value) == "null";
      Expect(response.status == (valid ? 200 : 400),
             "cache_capture accepts only JSON booleans or null");
      if (valid) {
        if (response.streaming_body)
          response.streaming_body([](std::string_view) { return true; });
        Expect(backend.last_request.cache_capture ==
                   (std::string_view(value) != "false"),
               "cache_capture reaches both buffered and streaming backends");
        Expect(backend.last_request.cache_prompt,
               "cache_capture leaves prompt reuse enabled");
        Expect(backend.last_request.cache_persist,
               "cache_capture leaves cache_persist unchanged");
      } else {
        Expect(response.body.find("invalid_cache_capture") != std::string::npos,
               "a non-boolean cache_capture names its error code");
      }
    }
  }
}

void TestStreamingWithoutUsage() {
  for (const auto* options :
       {"", R"(,"stream_options":{"include_usage":false})"}) {
    FakeBackend backend;
    backend.pieces = {"ok"};
    auto response = gufo::server::HandleOpenAiChat(
        Request(
            std::string(
                R"({"model":"test-model","messages":[{"role":"user","content":"hello"}],"stream":true)") +
            options + "}"),
        backend);
    Expect(response.status == 200 && response.streaming_body,
           "Stream without usage is accepted");
    std::string output;
    response.streaming_body([&](std::string_view chunk) {
      output += chunk;
      return true;
    });
    Expect(output.find(R"("usage":)") == std::string::npos &&
               output.ends_with("data: [DONE]\n\n"),
           "Usage chunk is opt-in");
    Expect(
        output.find(R"("prompt_per_second":800)") != std::string::npos &&
            output.find(R"("cache_n":5)") != std::string::npos,
        "Terminal timings survive omitted or disabled usage on cached turns");
    Expect(response.stream_log &&
               response.stream_log->details.find("generated_tokens=1") !=
                   std::string::npos,
           "Request diagnostics do not depend on client usage preference");
  }
}

void TestUtf8Output() {
  const auto check = [](std::vector<std::string> pieces,
                        const std::string& expected, bool reasoning) {
    FakeBackend backend;
    backend.pieces = std::move(pieces);
    auto body = gufo::json::parse(R"({
      "model":"test-model","messages":[{"role":"user","content":"hello"}]
    })");
    body["chat_template_kwargs"]["enable_thinking"] = reasoning;
    const auto field = reasoning ? "reasoning_content" : "content";
    const auto complete =
        gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(complete.status == 200, "Unicode completion succeeds");
    const auto parsed = gufo::json::parse(complete.body);
    Expect(
        parsed.find("choices")->items().front().find("message")->member_str(
            field) == expected,
        "Non-streaming UTF-8 preserves scalars and replaces malformed bytes");
    body["stream"] = true;
    const auto stream =
        gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(stream.status == 200 && stream.streaming_body,
           "Unicode stream succeeds");
    std::string text;
    stream.streaming_body([&](std::string_view chunk) {
      if (chunk == "data: [DONE]\n\n")
        return true;
      Expect(chunk.starts_with("data: ") && chunk.ends_with("\n\n"),
             "SSE has a data prefix and terminator");
      const auto event = gufo::json::parse(chunk.substr(6));
      // The stream writer serializes frames by hand; they must be the exact
      // bytes the JSON library would have written for the same value.
      Expect(event.dump() == chunk.substr(6, chunk.size() - 8),
             "Streamed frames match canonical JSON serialization");
      for (const auto& choice : event.find("choices")->items()) {
        const auto* delta = choice.find("delta");
        if (delta)
          text += delta->member_str(field);
      }
      Expect(expected.starts_with(text) &&
                 (text.size() == expected.size() ||
                  (static_cast<unsigned char>(expected[text.size()]) & 0xC0) !=
                      0x80),
             "Every SSE event ends at a complete Unicode scalar");
      return true;
    });
    Expect(text == expected, "Streaming and non-streaming UTF-8 agree");
  };
  const std::string valid = "Aé中┌😀Z";
  const std::string replacement = "\xEF\xBF\xBD";
  for (const bool reasoning : {false, true}) {
    for (std::size_t split = 1; split < valid.size(); ++split)
      check({valid.substr(0, split), valid.substr(split)}, valid, reasoning);
    std::vector<std::string> bytes;
    for (char byte : valid)
      bytes.emplace_back(1, byte);
    check(bytes, valid, reasoning);
    check({"\xE2\x82", "X"}, replacement + "X", reasoning);
    check({"\xF0", "\x9F"}, replacement, reasoning);
    check({"\x80", "ok"}, replacement + "ok", reasoning);
    check({"\xC0\xAF"}, replacement + replacement, reasoning);
    // The stream writer escapes text itself rather than through a JSON DOM;
    // every JSON-significant and control byte must survive the round trip.
    std::string escapes = "quote\" back\\ slash/ \b\f\n\r\t";
    for (char byte = 1; byte < 0x20; ++byte)
      escapes += byte;
    escapes += "\x7f";
    check({escapes.substr(0, 9), escapes.substr(9)}, escapes, reasoning);
    check({"\xED", "\xA0\x80"}, replacement + replacement + replacement,
          reasoning);
    check({"\xF4\x90\x80\x80"},
          replacement + replacement + replacement + replacement, reasoning);
  }
}

void TestCachedPrefillMetrics() {
  FakeBackend backend;
  backend.pieces = {"ok"};
  const auto response = gufo::server::HandleOpenAiChat(
      Request(
          R"({"model":"test-model","messages":[{"role":"user","content":"hello"}]})"),
      backend);
  Expect(response.status == 200, "Cached non-streaming response succeeds");
  const auto body = gufo::json::parse(response.body);
  const auto* usage = body.find("usage");
  const auto* timings = body.find("timings");
  Expect(body.find("metrics") == nullptr,
         "One timing schema prevents proxies from subtracting cached tokens "
         "twice");
  Expect(usage && usage->member_size("prompt_tokens") == 7,
         "Token usage includes cached tokens");
  const auto* compatibility_metrics = usage ? usage->find("gufo") : nullptr;
  Expect(compatibility_metrics &&
             compatibility_metrics->find("cache_shared_bytes") &&
             compatibility_metrics->member_size("cache_shared_bytes") == 0,
         "Deprecated shared-byte metric remains present and zero");
  Expect(timings && timings->member_size("prompt_n") == 2 &&
             timings->member_double("prompt_per_second") == 800 &&
             timings->member_double("prompt_per_token_ms") == 1.25,
         "Non-streaming timings report executed prefill work");

  gufo::server::TextGenerationBackend::Result cached;
  cached.prompt_tokens = cached.cached_prompt_tokens = 1024;
  cached.prefill_ms = 0.01;
  Expect(gufo::server::PrefillTokensPerSecond(cached) == 0,
         "Full cache hits cannot report artificial prefill throughput");
  cached.prefill_tokens = 10;
  cached.prefill_ms = 0;
  Expect(gufo::server::PrefillTokensPerSecond(cached) == 0,
         "Untimed work does not divide by zero");
  cached.component_cache.emplace();
  cached.component_cache->borrowed_capacity_bytes = 4096;
  const auto component_timings = gufo::server::GenerationTimings(cached);
  const auto* component = component_timings.find("component_cache");
  Expect(component && component->member_str("schema") == "component-cache-v1" &&
             component->member_size("borrowed_capacity_bytes") == 4096,
         "Shared Chat/Responses/Messages timings retain component cache work");

  backend.cache_miss_reason = "prefix_changed";
  const auto miss = gufo::server::HandleOpenAiChat(
      Request(
          R"({"model":"test-model","messages":[{"role":"user","content":"changed"}]})"),
      backend);
  const auto miss_body = gufo::json::parse(miss.body);
  const auto* miss_usage = miss_body.find("usage");
  const auto* metrics = miss_usage ? miss_usage->find("gufo") : nullptr;
  Expect(metrics &&
             metrics->member_str("cache_miss_reason") == "prefix_changed" &&
             metrics->member_size("cache_common_prefix_tokens") == 2 &&
             metrics->member_size("cache_checkpoint_tokens") == 5,
         "Usage explains cache misses without exposing prompt text");
}

void TestToolCallsAreStructured() {
  FakeBackend backend;
  backend.pieces = {
      "<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n"
      "</parameter>\n</function>\n</tool_call>",
  };

  const auto response = gufo::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"weather in Rome"}],
        "tools":[{
          "type":"function",
          "function":{
            "name":"get_weather",
            "description":"Get weather",
            "parameters":{
              "type":"object",
              "properties":{"city":{"type":"string"}},
              "required":["city"]
            }
          }
        }],
        "tool_choice":"required",
        "stream":false
      })"),
                                                       backend);

  Expect(response.status == 200, "Tool request is accepted");
  Expect(response.body.find(R"("finish_reason":"tool_calls")") !=
             std::string::npos,
         "Tool generation reports tool_calls finish reason");
  Expect(response.body.find(R"("name":"get_weather")") != std::string::npos,
         "Tool name is translated to OpenAI format");
  Expect(response.body.find(R"(\"city\":\"Rome\")") != std::string::npos,
         "Tool arguments are translated to JSON");
  Expect(backend.last_request.tools.size() == 1,
         "Tool schema reaches the model backend");
  Expect(backend.last_request.tool_choice ==
             gufo::server::ChatRequest::ToolChoice::kRequired,
         "Required tool choice reaches the model backend");
}

void TestToolParameterCompatibility() {
  using gufo::json::Value;
  const std::pair<const char*, const char*> cases[] = {
      {R"({"name":"f"})", "{}"},
      {R"({"name":"f","parameters":null})", "{}"},
      {R"({"name":"f","parameters":{}})", "{}"},
      {R"({"name":"f","parametersJsonSchema":null})", "{}"},
      {R"({"name":"f","parametersJsonSchema":{"type":"object"}})",
       R"({"type":"object"})"},
      {R"({"name":"f","parameters":null,"parametersJsonSchema":{"type":"object"}})",
       R"({"type":"object"})"},
      {R"({"name":"f","parameters":{},"parametersJsonSchema":"ignored"})",
       "{}"},
  };
  for (bool flat : {false, true}) {
    for (bool stream : {false, true}) {
      for (const auto& [function_json, expected_parameters] : cases) {
        FakeBackend backend;
        backend.pieces = {
            "<tool_call>\n<function=f>\n</function>\n</tool_call>"};
        auto body = gufo::json::parse(R"({
          "model":"test-model","messages":[{"role":"user","content":"call f"}],
          "tool_choice":"required","tools":[]
        })");
        auto definition = Value::object();
        definition["type"] = "function";
        auto function = gufo::json::parse(function_json);
        if (flat) {
          for (const auto& [key, value] : function.members())
            definition.append_member(key, value);
        } else {
          definition["function"] = function;
        }
        body["tools"].push_back(std::move(definition));
        body["stream"] = stream;
        const auto response =
            gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
        Expect(response.status == 200, "Compatible tool schema is accepted");
        std::string output = response.body;
        if (stream) {
          Expect(static_cast<bool>(response.streaming_body),
                 "Compatible tool request supports streaming");
          response.streaming_body([&](std::string_view chunk) {
            output += chunk;
            return true;
          });
        }
        Expect(output.find(R"("name":"f")") != std::string::npos &&
                   output.find(R"("finish_reason":"tool_calls")") !=
                       std::string::npos,
               "No-argument function returns a structured tool call");
        Expect(backend.last_request.tools.size() == 1,
               "Normalized tool reaches the backend");
        const auto& tool = backend.last_request.tools.front();
        Expect(tool.parameters_json == expected_parameters,
               "Missing/null schemas normalize and parameters take precedence");
        auto expected_function = Value::object();
        expected_function["name"] = "f";
        expected_function["parameters"] =
            gufo::json::parse(expected_parameters);
        auto expected_definition = Value::object();
        expected_definition["type"] = "function";
        expected_definition["function"] = expected_function;
        Expect(tool.definition_json == expected_definition.dump(),
               "Templates receive the normalized nested definition");
      }
    }
  }
}

void TestInvalidToolsFailBeforeGeneration() {
  const char* invalid[] = {
      "null",
      "42",
      R"({"function":{"name":"f"}})",
      R"({"type":42,"function":{"name":"f"}})",
      R"({"type":"custom","custom":{"name":"shell"}})",
      R"({"type":"function","function":null,"name":"f"})",
      R"({"type":"function","function":[],"name":"f"})",
      R"({"type":"function","function":{}})",
      R"({"type":"function","name":""})",
      R"({"type":"function","name":42})",
      R"({"type":"function","name":"f","parameters":"bad"})",
      R"({"type":"function","name":"f","parameters":[]})",
      R"({"type":"function","name":"f","parameters":false})",
      R"({"type":"function","name":"f","parametersJsonSchema":[]})",
  };
  for (bool stream : {false, true}) {
    for (bool valid_first : {false, true}) {
      for (const char* entry : invalid) {
        FakeBackend backend;
        auto body = gufo::json::parse(R"({
          "model":"test-model","messages":[{"role":"user","content":"use tools"}],
          "tools":[]
        })");
        if (valid_first)
          body["tools"].push_back(gufo::json::parse(
              R"({"type":"function","function":{"name":"valid","parameters":{}}})"));
        body["tools"].push_back(gufo::json::parse(entry));
        body["stream"] = stream;
        const auto response =
            gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
        Expect(response.status == 400 &&
                   response.body.find("invalid_tools") != std::string::npos &&
                   !response.streaming_body && backend.chat_calls == 0,
               "Invalid tools fail before generation, including mixed lists");
      }
    }
  }
}

void TestResponsesToolStrictness() {
  // llama.cpp retains the parameter schema for omitted/null strictness. Pi
  // omits strict, so optional arguments must remain optional on that path too.
  for (const bool namespaced : {false, true}) {
    for (const std::string strict : {"omitted", "null", "false", "true"}) {
      auto tool = gufo::json::parse(R"({
        "type":"function","name":"todo","parameters":{"type":"object",
          "properties":{"action":{"type":"string"},"status":{"type":"string"},
            "id":{"type":"integer"}},"required":["action"],
          "additionalProperties":false}})");
      if (strict != "omitted")
        tool["strict"] = gufo::json::parse(strict);
      if (strict == "true")
        tool["parameters"]["required"] =
            gufo::json::parse(R"(["action","status","id"])");
      auto body = gufo::json::parse(R"({"tools":[]})");
      if (namespaced) {
        auto group = gufo::json::parse(
            R"({"type":"namespace","name":"tasks","tools":[]})");
        group["tools"].push_back(tool);
        body["tools"].push_back(std::move(group));
      } else {
        body["tools"].push_back(tool);
      }
      gufo::server::ChatRequest chat;
      Expect(
          !gufo::server::ParseOpenAiResponseControls(body, &chat) &&
              chat.tools.size() == 1 && chat.constrained_tools,
          "Responses accepts each tool strictness without disabling grammar");
      auto expected = gufo::json::Value::object();
      for (const auto& [key, value] : tool.members())
        if (key != "type")
          expected.append_member(key, value);
      const auto definition =
          gufo::json::parse(chat.tools.front().definition_json);
      Expect(definition.find("function")->dump() == expected.dump() &&
                 chat.tools.front().parameters_json ==
                     expected.find("parameters")->dump(),
             "Responses preserves the supplied schema for every strictness");
    }
  }
  gufo::server::ChatRequest invalid;
  Expect(gufo::server::ParseOpenAiResponseControls(
             gufo::json::parse(R"({"tools":[{"type":"function","name":"todo",
               "strict":true,"parameters":{"type":"object","properties":{
                 "id":{"type":"integer"}},"required":[],
               "additionalProperties":false}}]})"),
             &invalid)
             .has_value(),
         "Explicit strict true still rejects optional fields");
}

void TestResponsesClientCompatTolerances() {
  // Hosted tool types (Responses-only) are skipped, not rejected. Namespaces
  // group client-executed functions and flatten to the function list, while a
  // malformed function still fails the controls.
  {
    auto body = gufo::json::parse(R"({
      "tools":[
        {"type":"function","name":"exec","parameters":{"type":"object",
          "properties":{"cmd":{"type":"string"}},"required":["cmd"]}},
        {"type":"web_search","external_web_access":false},
        {"type":"namespace","name":"agents","tools":[{"type":"function",
          "name":"spawn"}]},
        {"type":"code_interpreter"}]})");
    gufo::server::ChatRequest chat;
    Expect(!gufo::server::ParseOpenAiResponseControls(body, &chat),
           "Responses skips hosted tool types without failing");
    Expect(chat.tools.size() == 2 && chat.tools[0].name == "exec" &&
               chat.tools[1].name == "spawn",
           "Function tools survive, including those nested in namespaces");
  }
  {
    // A namespace is a client-side grouping, not a hosted tool: its functions
    // must reach the model with their schema and strictness intact.
    gufo::server::ChatRequest chat;
    Expect(!gufo::server::ParseOpenAiResponseControls(
               gufo::json::parse(R"({"tools":[{"type":"namespace","name":"crm",
                 "description":"Local customer tools","tools":[{"type":"function",
                 "name":"lookup","parameters":{"type":"object","properties":{},
                 "required":[],"additionalProperties":false},"strict":true}]}]})"),
               &chat) &&
               chat.tools.size() == 1 && chat.tools[0].name == "lookup" &&
               chat.tools[0].definition_json.find("\"strict\":true") !=
                   std::string::npos,
           "Namespace function tools are flattened with their definitions");
    // Rejected parses leave the request untouched, so every case parses into
    // fresh state instead of inheriting tools from a previous parse.
    gufo::server::ChatRequest ambiguous;
    Expect(gufo::server::ParseOpenAiResponseControls(
               gufo::json::parse(R"({"tools":[
                 {"type":"function","name":"lookup"},
                 {"type":"namespace","name":"crm","tools":[{"type":"function",
                  "name":"lookup"}]}]})"),
               &ambiguous)
               .has_value(),
           "Namespace routing is rejected when function names are ambiguous");
    gufo::server::ChatRequest malformed;
    Expect(gufo::server::ParseOpenAiResponseControls(
               gufo::json::parse(R"({"tools":[{"type":"namespace",
                 "name":"crm"}]})"),
               &malformed)
               .has_value(),
           "A namespace without a tools array is rejected");
  }
  {
    // #820: no fixed function count. Claude Code with MCP servers sends
    // more than 128 tools; the request body size bounds the count.
    std::string nested = R"({"type":"namespace","name":"crm","tools":[)";
    for (int i = 0; i < 128; ++i) {
      if (i != 0)
        nested += ",";
      nested += R"({"type":"function","name":"f)" + std::to_string(i) + "\"}";
    }
    nested += "]}";
    const std::string outside = R"({"type":"function","name":"outside"})";
    for (const bool outside_first : {false, true}) {
      const auto body = outside_first
                            ? R"({"tools":[)" + outside + "," + nested + "]}"
                            : R"({"tools":[)" + nested + "," + outside + "]}";
      gufo::server::ChatRequest accepted;
      Expect(!gufo::server::ParseOpenAiResponseControls(gufo::json::parse(body),
                                                        &accepted)
                     .has_value() &&
                 accepted.tools.size() == 129,
             "Both orderings accept a 129th flattened function");
    }
    const std::string duplicate = R"({"type":"function","name":"f127"})";
    gufo::server::ChatRequest repeated;
    Expect(gufo::server::ParseOpenAiResponseControls(
               gufo::json::parse(R"({"tools":[)" + nested + "," + duplicate +
                                 "]}"),
               &repeated)
               .has_value(),
           "A name repeated after a namespace is still rejected");
  }
  {
    // The Messages tools of Claude Code with MCP servers (#820).
    std::string tools = "[";
    for (int i = 0; i < 200; ++i) {
      if (i != 0)
        tools += ",";
      tools +=
          R"({"name":"mcp__srv__t)" + std::to_string(i) +
          R"(","input_schema":{"type":"object","properties":{"q":{"type":"string"}}}})";
    }
    tools += "]";
    gufo::server::ChatRequest chat;
    Expect(!gufo::server::ParseAnthropicToolControls(
                gufo::json::parse(R"({"tools":)" + tools + "}"), &chat)
                   .has_value() &&
               chat.tools.size() == 200 &&
               chat.tools.back().name == "mcp__srv__t199",
           "Messages accepts 200 custom tools");
  }
  {
    gufo::server::ChatRequest chat;
    Expect(
        gufo::server::ParseOpenAiResponseControls(
            gufo::json::parse(
                R"({"tools":[{"type":"function","function":null,"name":"f"}]})"),
            &chat)
            .has_value(),
        "Responses still rejects a malformed function tool");
  }

  // reasoning.summary is accepted and ignored; effort still applies; a
  // genuinely unknown reasoning member still fails.
  {
    gufo::server::ChatRequest chat;
    Expect(!gufo::server::ParseOpenAiResponseControls(
               gufo::json::parse(
                   R"({"reasoning":{"effort":"low","summary":"auto"}})"),
               &chat) &&
               chat.reasoning.enabled == true &&
               chat.reasoning.effort == gufo::ReasoningEffort::kLow,
           "reasoning.summary is accepted while effort still applies");
    Expect(gufo::server::ParseOpenAiResponseControls(
               gufo::json::parse(R"({"reasoning":{"effort":"low","bogus":1}})"),
               &chat)
               .has_value(),
           "Unknown reasoning members are still rejected");
  }

  // text.verbosity is accepted and leaves the response format unset;
  // text.format still applies beside it; an unknown text member still fails.
  {
    gufo::server::ChatRequest chat;
    Expect(!gufo::server::ParseOpenAiResponseControls(
               gufo::json::parse(R"({"text":{"verbosity":"low"}})"), &chat) &&
               !chat.response_format,
           "text.verbosity is accepted without forcing a response format");
    gufo::server::ChatRequest formatted;
    Expect(!gufo::server::ParseOpenAiResponseControls(
               gufo::json::parse(R"({"text":{"format":{"type":"json_object"},
                 "verbosity":"low"}})"),
               &formatted) &&
               formatted.response_format,
           "text.format still applies alongside verbosity");
    gufo::server::ChatRequest rejected;
    Expect(gufo::server::ParseOpenAiResponseControls(
               gufo::json::parse(R"({"text":{"bogus":1}})"), &rejected)
               .has_value(),
           "Unknown text members are still rejected");
  }

  // Codex routes calls by namespace and name: a flattened function call must
  // carry its namespace, while a top-level function call carries none.
  for (const bool stream : {false, true}) {
    auto body = gufo::json::parse(R"({"input":"go","tools":[
      {"type":"function","name":"exec","strict":false,
       "parameters":{"type":"object","properties":{}}},
      {"type":"namespace","name":"multi_agent_v1","tools":[
        {"type":"function","name":"close_agent","strict":false,
         "parameters":{"type":"object","properties":{}}}]}]})");
    body["stream"] = stream;
    gufo::server::ChatRequest chat;
    Expect(!gufo::server::ParseOpenAiResponseControls(body, &chat),
           "Responses accepts a namespace beside a function");
    FakeBackend backend;
    backend.pieces = {
        "<tool_call>{\"name\":\"close_agent\",\"arguments\":{}}</tool_call>"
        "<tool_call>{\"name\":\"exec\",\"arguments\":{}}</tool_call>"};
    auto response = gufo::server::CreateOpenAiResponse(
        Request(body.dump()), backend, chat, 256, {}, stream);
    Expect(response.status == 200, "namespaced tool request succeeds");
    std::vector<gufo::json::Value> results;
    if (stream) {
      response.streaming_body([&](std::string_view chunk) {
        auto pos = chunk.find("data: ");
        if (pos != std::string_view::npos &&
            !chunk.substr(pos + 6).starts_with("[DONE]")) {
          auto event = gufo::json::parse(chunk.substr(pos + 6));
          if (event.member_str("type") == "response.completed")
            results.push_back(*event.find("response"));
        }
        return true;
      });
    } else {
      results.push_back(gufo::json::parse(response.body));
    }
    std::map<std::string, std::string> namespaces;
    for (const auto& result : results)
      for (const auto& item : result.find("output")->items())
        if (item.member_str("type") == "function_call")
          namespaces[item.member_str("name")] =
              item.contains("namespace") ? item.member_str("namespace") : "-";
    Expect(namespaces.size() == 2 &&
               namespaces["close_agent"] == "multi_agent_v1" &&
               namespaces["exec"] == "-",
           "function calls echo only their own namespace");
  }
}

void TestMidConversationSystemMessagesKeepOrder() {
  // Codex sends developer messages mid-conversation. The adapter keeps them in
  // place; each model template decides how to render them.
  FakeBackend backend;
  const auto body = gufo::json::parse(R"({
    "model":"test-model","messages":[
      {"role":"user","content":"first"},
      {"role":"assistant","content":"noted"},
      {"role":"developer","content":"compacted state"},
      {"role":"user","content":"second"}]})");
  const auto response =
      gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
  Expect(response.status == 200 && backend.last_request.messages.size() == 4 &&
             backend.last_request.messages[0].content == "first" &&
             backend.last_request.messages[1].content == "noted" &&
             backend.last_request.messages[2].role ==
                 gufo::tokenization::ChatRole::kDeveloper &&
             backend.last_request.messages[2].content == "compacted state" &&
             backend.last_request.messages[3].content == "second",
         "Mid-conversation developer messages reach the backend in place");
}

void TestToolNameCharacters() {
  const auto declare = [](const std::string& name) {
    auto body = gufo::json::parse(R"({
      "model":"test-model","messages":[{"role":"user","content":"use it"}],
      "tools":[]
    })");
    auto tool = gufo::json::parse(
        R"({"type":"function","function":{"name":"PLACEHOLDER",
            "parameters":{"type":"object","properties":{}}}})");
    tool["function"]["name"] = name;
    body["tools"].push_back(std::move(tool));
    return body.dump();
  };
  const auto replay = [](const std::string& name) {
    auto body = gufo::json::parse(R"({
      "model":"test-model","messages":[{"role":"user","content":"use it"}]
    })");
    auto assistant =
        gufo::json::parse(R"({"role":"assistant","tool_calls":[]})");
    auto call = gufo::json::parse(
        R"({"id":"call_1","type":"function","function":{"name":"PLACEHOLDER",
            "arguments":"{\"path\":\"a.txt\"}"}})");
    call["function"]["name"] = name;
    assistant["tool_calls"].push_back(std::move(call));
    body["messages"].push_back(std::move(assistant));
    body["messages"].push_back(gufo::json::parse(
        R"({"role":"tool","tool_call_id":"call_1","content":"done"})"));
    return body.dump();
  };

  // Agent harnesses name bridged tools after their server. Nothing between
  // the request and either renderer treats these characters as structure.
  const std::vector<std::string> renderable{
      "read_file",   "read-file", "readFile",
      "server:tool", "fs/read",   "github.create_issue",
      "tool@v1",     "a.b.c~d+e", std::string(64, 'n')};
  for (const std::string& name : renderable) {
    FakeBackend declared;
    const auto response =
        gufo::server::HandleOpenAiChat(Request(declare(name)), declared);
    Expect(response.status == 200 && declared.last_request.tools.size() == 1 &&
               declared.last_request.tools.front().name == name,
           "A renderable tool name reaches the backend unchanged");

    FakeBackend replayed;
    Expect(gufo::server::HandleOpenAiChat(Request(replay(name)), replayed)
                       .status == 200 &&
               replayed.chat_calls == 1,
           "The same name is accepted when a message replays a call");
  }

  // New declarations retain their name restrictions. Historical calls are
  // records from an earlier turn and must not strand the conversation (#357).
  const std::vector<std::string> unrenderable{"bad>name",
                                              "bad<name",
                                              "bad\"name",
                                              "bad\\name",
                                              "bad name",
                                              "bad\nname",
                                              "bad\x7F"
                                              "name",
                                              "outil_traçage",
                                              "…",
                                              "reаd",
                                              "​read",
                                              std::string(65, 'n')};
  for (const std::string& name : unrenderable) {
    FakeBackend declared;
    const auto response =
        gufo::server::HandleOpenAiChat(Request(declare(name)), declared);
    Expect(response.status == 400 &&
               response.body.find("invalid_tools") != std::string::npos &&
               declared.chat_calls == 0,
           "An unrenderable declared name fails with invalid_tools");

    FakeBackend replayed;
    const auto replay_response =
        gufo::server::HandleOpenAiChat(Request(replay(name)), replayed);
    Expect(replay_response.status == 200 && replayed.chat_calls == 1 &&
               replayed.last_request.messages[1].tool_calls[0].name == name &&
               replayed.last_request.messages[1].tool_calls[0].id == "call_1" &&
               replayed.last_request.messages[2].tool_call_id == "call_1",
           "Historical names and result pairing survive unchanged");

    auto item = gufo::json::parse(
        R"({"type":"function_call","call_id":"call_1","name":"placeholder",
            "arguments":"{\"path\":\"a.txt\"}"})");
    item["name"] = name;
    gufo::tokenization::ChatMessage message;
    gufo::core::ImageReadBudget budget;
    std::string error;
    Expect(gufo::server::ParseOpenAiResponseMessage(item, &message, budget,
                                                    &error) &&
               message.tool_calls.size() == 1 &&
               message.tool_calls[0].name == name &&
               message.tool_calls[0].id == "call_1" &&
               message.tool_calls[0].arguments[0].value == "a.txt",
           "Responses preserves the same historical names and arguments");
  }
}

// Chat templates render typed arguments with Jinja tojson, so the model
// generates that spelling. Replayed history must render it the same way, or
// the next turn re-prefills the call it generated.
void TestHistoricalTypedArgumentsUseTojson() {
  const auto item = gufo::json::parse(
      R"({"type":"function_call","call_id":"call_1","name":"edit",
          "arguments":"{\"path\":\"a.txt\",\"edits\":[{\"oldText\":\"a\",\"newText\":\"b\"}],\"n\":2}"})");
  gufo::tokenization::ChatMessage message;
  gufo::core::ImageReadBudget budget;
  std::string error;
  Expect(gufo::server::ParseOpenAiResponseMessage(item, &message, budget,
                                                  &error) &&
             message.tool_calls.size() == 1 &&
             message.tool_calls[0].arguments.size() == 3 &&
             message.tool_calls[0].arguments[0].value == "a.txt" &&
             message.tool_calls[0].arguments[0].is_string &&
             message.tool_calls[0].arguments[1].value ==
                 R"([{"oldText": "a", "newText": "b"}])" &&
             !message.tool_calls[0].arguments[1].is_string &&
             message.tool_calls[0].arguments[2].value == "2",
         "Typed historical arguments render as the template's tojson");
  // tojson writes integers in decimal, as the model generated them.
  const auto large = gufo::json::parse(
      R"({"type":"function_call","call_id":"call_1","name":"read",
          "arguments":"{\"limit\":100000,\"offsets\":[1000000]}"})");
  gufo::tokenization::ChatMessage replayed;
  Expect(gufo::server::ParseOpenAiResponseMessage(large, &replayed, budget,
                                                  &error) &&
             replayed.tool_calls.size() == 1 &&
             replayed.tool_calls[0].arguments.size() == 2 &&
             replayed.tool_calls[0].arguments[0].value == "100000" &&
             replayed.tool_calls[0].arguments[1].value == "[1000000]",
         "Typed historical integers render in decimal");
  // Numbers replay as the client sent them back: the spelling this server
  // returned from the model's tokens, not a double's (#1141).
  const auto spelled = gufo::json::parse(
      R"({"type":"function_call","call_id":"call_1","name":"read",
          "arguments":"{\"id\":9007199254740993,\"ratio\":1.0,\"scale\":1e5,\"zero\":-0.0,\"pair\":[1.0,{\"x\":2.50}]}"})");
  gufo::tokenization::ChatMessage numbers;
  Expect(
      gufo::server::ParseOpenAiResponseMessage(spelled, &numbers, budget,
                                               &error) &&
          numbers.tool_calls.size() == 1 &&
          numbers.tool_calls[0].arguments.size() == 5 &&
          numbers.tool_calls[0].arguments[0].value == "9007199254740993" &&
          numbers.tool_calls[0].arguments[1].value == "1.0" &&
          numbers.tool_calls[0].arguments[2].value == "1e5" &&
          numbers.tool_calls[0].arguments[3].value == "-0.0" &&
          numbers.tool_calls[0].arguments[4].value == R"([1.0, {"x": 2.50}])",
      "Typed historical numbers keep their spelling");
}

// The legacy schema check after an unfinished reasoning quote reads the
// canonical spelling, which the native number grammar accepts. The client
// still receives the model's spelling (#1141).
void TestSchemaCheckedNumbersKeepSpelling() {
  const std::string call =
      "<tool_call><function=f><parameter=count>1.0</parameter>"
      "<parameter=id>9007199254740993</parameter><parameter=ratio>1e5"
      "</parameter></function></tool_call>";
  for (const auto* prefix : {"", "Check `foo then\n"})
    for (const bool stream : {false, true}) {
      gufo::server::ChatRequest chat;
      chat.reasoning.enabled = true;
      Expect(
          !gufo::server::ParseOpenAiResponseControls(
              gufo::json::parse(
                  R"({"tools":[{"type":"function","name":"f","parameters":{"type":"object","properties":{"count":{"type":"integer"},"id":{"type":"integer"},"ratio":{"type":"number"}},"required":["count","id","ratio"],"additionalProperties":false}}]})"),
              &chat),
          "schema-checked number fixture has valid controls");
      chat.constrained_tools = false;
      FakeBackend backend;
      backend.tool_format = gufo::sampling::JsonConstraint::ToolFormat::kQwen;
      backend.pieces = {std::string(prefix) + (*prefix ? "" : "</think>") +
                        call};
      const auto response = gufo::server::CreateOpenAiResponse(
          Request("{}"), backend, chat, 512, {}, stream);
      gufo::json::Value output;
      if (!stream)
        output = gufo::json::parse(response.body);
      else
        response.streaming_body([&](std::string_view chunk) {
          const auto event =
              gufo::json::parse(chunk.substr(chunk.find("data: ") + 6));
          if (event.member_str("type") == "response.completed")
            output = *event.find("response");
          return true;
        });
      std::vector<std::string> arguments;
      for (const auto& part : output.find("output")->items())
        if (part.member_str("type") == "function_call")
          arguments.push_back(part.member_str("arguments"));
      if (arguments.size() != 1)
        std::cerr << "Schema-checked numbers: prefix=" << prefix
                  << " stream=" << stream << " calls=" << arguments.size()
                  << '\n';
      Expect(arguments.size() == 1 &&
                 arguments[0] ==
                     R"({"count":1.0,"id":9007199254740993,"ratio":1e5})",
             "schema-checked calls keep the model's number spelling");
    }
}

void TestMalformedHistoricalFunctions() {
  for (const auto source :
       {R"({"arguments":"{}"})", R"({"name":"","arguments":"{}"})",
        R"({"name":null,"arguments":"{}"})", R"({"name":42,"arguments":"{}"})",
        R"({"name":"read"})", R"({"name":"read","arguments":{}})",
        R"({"name":"read","arguments":null})",
        R"({"name":"read","arguments":"[]"})",
        R"({"name":"read","arguments":"["})",
        R"({"name":"read","arguments":"{\"x\":\"raw\nnewline\"}"})",
        R"({"name":"read\u0000file","arguments":"{}"})"}) {
    const auto function = gufo::json::parse(source);
    auto body = gufo::json::parse(R"({
      "model":"test-model","messages":[{"role":"user","content":"continue"}]
    })");
    auto assistant =
        gufo::json::parse(R"({"role":"assistant","tool_calls":[]})");
    auto call = gufo::json::parse(R"({"id":"call_1","type":"function"})");
    call["function"] = function;
    assistant["tool_calls"].push_back(std::move(call));
    body["messages"].push_back(std::move(assistant));
    FakeBackend backend;
    const auto response =
        gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(response.status == 400 && backend.chat_calls == 0 &&
               response.body.find("invalid_messages") != std::string::npos,
           "Malformed history is rejected before model work");
    auto item = function;
    item["type"] = "function_call";
    item["call_id"] = "call_1";
    gufo::tokenization::ChatMessage message;
    gufo::core::ImageReadBudget budget;
    std::string error;
    Expect(!gufo::server::ParseOpenAiResponseMessage(item, &message, budget,
                                                     &error) &&
               !error.empty(),
           "Responses rejects malformed history with an explanation");
  }
}

void TestQwenToolBoundariesAndSchema() {
  using gufo::json::Value;
  const auto schema = gufo::json::parse(R"({
    "model":"test-model", "messages":[{"role":"user","content":"use f"}],
    "tools":[{"type":"function","function":{"name":"f","parameters":{
      "type":"object","properties":{"text":{"type":"string"},
      "count":{"type":"integer"},"flag":{"type":"boolean"},
      "limit":{"type":["integer","null"]},"tags":{"type":"array"},
      "ratio":{"type":"number"}}}}}]
  })");
  const std::string good =
      "<tool_call><function=f><parameter=text>42</parameter>"
      "<parameter=count>42</parameter></function></tool_call>";
  struct Case {
    std::string text;
    std::size_t calls;
    std::string argument;
  };
  for (const auto& item :
       {Case{good, 1, R"({"text":"42","count":42})"},
        Case{"<tool_call><function=f><parameter=text>literal </tool_call> "
             "and </function></parameter></function></tool_call>",
             1, R"({"text":"literal </tool_call> and </function>"})"},
        Case{"<tool_call><function=f><parameter=text>ok</parameter>"
             "<parameter=count>oops</parameter></function></tool_call>",
             0, ""},
        Case{"<tool_call><function=f><parameter=text>ok</parameter>"
             "<parameter=count>42</function></tool_call>",
             0, ""},
        Case{"<tool_call><function=f><parameter=text>ok</parameter>"
             "<parameter=count>42</function></tool_call>" +
                 good,
             1, R"({"text":"42","count":42})"},
        Case{"<tool_call><function=f><parameter=text>unclosed" + good, 1,
             R"({"text":"42","count":42})"},
        Case{"<tool_call><function=f><parameter=text>literal </think>"
             "</parameter></function></tool_call>",
             1, R"({"text":"literal </think>"})"},
        // A pipe-wrapped spelling that is not a vocabulary token is argument
        // data, not framing: nothing in the output made it a control token.
        Case{"<tool_call><function=f><parameter=text>\n<|not_a_vocab_entry|>\n"
             "</parameter></function></tool_call>",
             1, R"({"text":"<|not_a_vocab_entry|>"})"},
        // One newline on each side of a value is template framing; a file's
        // final newline, indentation and an empty value survive.
        Case{"<tool_call>\n<function=f>\n<parameter=text>\n  line 1\n"
             "line 2\n\n</parameter>\n<parameter=count>\n42\n</parameter>\n"
             "</function>\n</tool_call>",
             1, R"({"text":"  line 1\nline 2\n","count":42})"},
        Case{"<tool_call>\n<function=f>\n<parameter=text>\n\n</parameter>\n"
             "</function>\n</tool_call>",
             1, R"({"text":""})"},
        Case{"<tool_call>\r\n<function=f>\r\n<parameter=text>\r\n\r\nx\r\n"
             "</parameter>\r\n</function>\r\n</tool_call>",
             1, R"({"text":"\r\nx"})"},
        // A compact closer may end a value that begins with a framing
        // newline, never a framed closer further on (#2020).
        Case{"<tool_call><function=f><parameter=text>\nindented</parameter>"
             "</function></tool_call>",
             1, R"({"text":"indented"})"},
        Case{"<tool_call><function=f><parameter=text>\nfirst</parameter>"
             "</function></tool_call><tool_call><function=f><parameter=text>"
             "\nsecond\n</parameter></function></tool_call>",
             2, R"({"text":"second"})"},
        // Python literals where the schema wants JSON; a string keeps them.
        Case{"<tool_call><function=f><parameter=flag>\nTrue\n</parameter>"
             "<parameter=limit>None</parameter><parameter=tags>"
             "[False, \"None\", \"a \\\" True\"]</parameter>"
             "<parameter=text>True</parameter></function></tool_call>",
             1,
             R"({"flag":true,"limit":null,"tags":[false,"None","a \" True"],)"
             R"("text":"True"})"},
        Case{"<tool_call><function=f><parameter=flag>Yes</parameter>"
             "</function></tool_call>",
             0, ""},
        // A repeated parameter with the same value is dropped; a conflicting
        // repeat still rejects the call.
        Case{"<tool_call>\n<function=f>\n<parameter=text>\na\n</parameter>\n"
             "<parameter=count>42</parameter><parameter=flag>True</parameter>"
             "<parameter=text>a</parameter><parameter=count>\n42\n"
             "</parameter><parameter=flag>true</parameter>\n</function>\n"
             "</tool_call>",
             1, R"({"text":"a","count":42,"flag":true})"},
        Case{"<tool_call><function=f><parameter=text>a</parameter>"
             "<parameter=text>b</parameter></function></tool_call>",
             0, ""},
        Case{"<tool_call><function=f><parameter=text>a</parameter>"
             "<parameter=text>a </parameter></function></tool_call>",
             0, ""},
        // A name that is only whitespace names no parameter.
        Case{"<tool_call><function=f><parameter= >x</parameter>"
             "</function></tool_call>",
             0, ""},
        // Recovery resumes after a rejected parameter, so the bytes of later
        // parameters are scanned again.
        Case{"<tool_call><function=f><parameter=count>\noops\n</parameter>"
             "<parameter=text>\n<tool_call><function=f><parameter=count>5"
             "</parameter></function></tool_call>\n</parameter></function>"
             "</tool_call>",
             1, R"({"count":5})"},
        Case{"<tool_call>{\"name\":\"f\",\"arguments\":{\"text\":"
             "\"literal </tool_call>\"}}</tool_call>",
             1, R"({"text":"literal </tool_call>"})"},
        // Integers stream as the model wrote them, not as 1e+05.
        Case{"<tool_call><function=f><parameter=count>100000</parameter>"
             "<parameter=tags>[1000000, -100000]</parameter></function>"
             "</tool_call>",
             1, R"({"count":100000,"tags":[1000000,-100000]})"},
        Case{"<tool_call>{\"name\":\"f\",\"arguments\":{\"count\":"
             "100000}}</tool_call>",
             1, R"({"count":100000})"},
        // Every number keeps the model's spelling, as in llama.cpp: a double
        // would change 2^53 + 1, 1.0, 1e5 and -0.0 (#1141).
        Case{"<tool_call><function=f><parameter=count>9007199254740993"
             "</parameter><parameter=ratio>1.0</parameter><parameter=limit>"
             "1e5</parameter><parameter=tags>[-0.0, 1E-7, 2.50]</parameter>"
             "</function></tool_call>",
             1,
             R"({"count":9007199254740993,"ratio":1.0,"limit":1e5,)"
             R"("tags":[-0.0,1E-7,2.50]})"},
        Case{"<tool_call>{\"name\":\"f\",\"arguments\":{\"count\":"
             "9007199254740993,\"ratio\":1.0,\"tags\":[1e5]}}</tool_call>",
             1, R"({"count":9007199254740993,"ratio":1.0,"tags":[1e5]})"}}) {
    for (bool reasoning : {false, true}) {
      for (bool stream : {false, true}) {
        auto body = schema;
        body["stream"] = stream;
        body["chat_template_kwargs"] = Value::object();
        body["chat_template_kwargs"]["enable_thinking"] = reasoning;
        FakeBackend backend;
        const auto text =
            (reasoning ? "Considering. </think>" : "") + item.text;
        // Split every marker and argument across token callbacks.
        for (char c : text)
          backend.pieces.emplace_back(1, c);
        const auto response =
            gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
        Expect(response.status == 200, "tool boundary request succeeds");
        std::vector<Value> calls;
        if (!stream) {
          const auto output = gufo::json::parse(response.body);
          const auto& message =
              *output.find("choices")->items()[0].find("message");
          if (const auto* found = message.find("tool_calls"))
            calls.assign(found->items().begin(), found->items().end());
        } else {
          std::string output;
          response.streaming_body([&](std::string_view part) {
            output += part;
            return true;
          });
          std::size_t cursor = 0;
          while ((cursor = output.find("data: ", cursor)) !=
                 std::string::npos) {
            const auto begin = cursor + 6;
            cursor = output.find('\n', begin);
            const auto payload = output.substr(begin, cursor - begin);
            if (payload == "[DONE]")
              break;
            const auto event = gufo::json::parse(payload);
            const auto* choices = event.find("choices");
            if (!choices || choices->empty())
              continue;
            const auto* delta = choices->items()[0].find("delta");
            if (const auto* found = delta ? delta->find("tool_calls") : nullptr)
              AppendToolDeltas(calls, *found, stream);
            if (item.calls && delta)
              Expect(delta->member_str("reasoning_content").find('<') ==
                         std::string::npos,
                     "tool markers do not leak into reasoning deltas");
          }
        }
        if (calls.size() != item.calls)
          std::cerr << "Tool input: " << item.text
                    << "\nExpected calls: " << item.calls
                    << ", actual: " << calls.size() << '\n';
        Expect(calls.size() == item.calls, "only complete tool calls emitted");
        if (!calls.empty()) {
          if (calls.back().find("function")->member_str("arguments") !=
              item.argument)
            std::cerr << "Tool input: " << item.text
                      << "\nExpected: " << item.argument << "\nActual: "
                      << calls.back().find("function")->member_str("arguments")
                      << '\n';
          Expect(calls.back().find("function")->member_str("arguments") ==
                     item.argument,
                 "tool argument values and schema types preserved");
        }
      }
    }
  }
}

// #2020: a runner whose grammar spells Qwen values without framing newlines
// (MiMo's <parameter=k>VALUE</parameter>) keeps every byte of a value, as
// llama.cpp, vLLM and SGLang read MiMo; Qwen's framing is stripped otherwise.
void TestQwenVerbatimValues() {
  using gufo::json::Value;
  const auto schema = gufo::json::parse(R"({
    "model":"test-model", "messages":[{"role":"user","content":"use f"}],
    "tools":[{"type":"function","function":{"name":"f","parameters":{
      "type":"object","properties":{"text":{"type":"string"},
      "count":{"type":"integer"}}}}}]
  })");
  struct Case {
    std::string text;
    std::vector<std::string> verbatim;
    std::vector<std::string> framed;
  };
  const std::vector<Case> cases{
      {"<tool_call><function=f><parameter=text>plain</parameter></function>"
       "</tool_call>",
       {R"({"text":"plain"})"},
       {R"({"text":"plain"})"}},
      {"<tool_call><function=f><parameter=text>\nindented</parameter>"
       "</function></tool_call>",
       {R"({"text":"\nindented"})"},
       {R"({"text":"indented"})"}},
      {"<tool_call><function=f><parameter=text>\nboth\n</parameter>"
       "</function></tool_call>",
       {R"({"text":"\nboth\n"})"},
       {R"({"text":"both"})"}},
      {"<tool_call><function=f><parameter=text>\nfirst</parameter>"
       "</function></tool_call><tool_call><function=f><parameter=text>"
       "\nsecond\n</parameter></function></tool_call>",
       {R"({"text":"\nfirst"})", R"({"text":"\nsecond\n"})"},
       {R"({"text":"first"})", R"({"text":"second"})"}},
      {"<tool_call><function=f><parameter=text>\n\n</parameter>"
       "<parameter=count>\n7\n</parameter></function></tool_call>",
       {R"({"text":"\n\n","count":7})"},
       {R"({"text":"","count":7})"}},
      // The canonical layout streams partial arguments.
      {"<tool_call>\n<function=f>\n<parameter=text>\nx\n</parameter>\n"
       "</function>\n</tool_call>",
       {R"({"text":"\nx\n"})"},
       {R"({"text":"x"})"}},
  };
  for (const auto& item : cases) {
    for (bool verbatim : {false, true}) {
      for (bool stream : {false, true}) {
        auto body = schema;
        body["stream"] = stream;
        FakeBackend backend;
        backend.tool_format = gufo::sampling::JsonConstraint::ToolFormat::kQwen;
        backend.qwen_verbatim_values = verbatim;
        for (char c : item.text)
          backend.pieces.emplace_back(1, c);
        const auto response =
            gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
        Expect(response.status == 200, "verbatim value request succeeds");
        std::vector<Value> calls;
        if (!stream) {
          const auto output = gufo::json::parse(response.body);
          const auto& message =
              *output.find("choices")->items()[0].find("message");
          if (const auto* found = message.find("tool_calls"))
            calls.assign(found->items().begin(), found->items().end());
        } else {
          std::string output;
          response.streaming_body([&](std::string_view part) {
            output += part;
            return true;
          });
          std::size_t cursor = 0;
          while ((cursor = output.find("data: ", cursor)) !=
                 std::string::npos) {
            const auto begin = cursor + 6;
            cursor = output.find('\n', begin);
            const auto payload = output.substr(begin, cursor - begin);
            if (payload == "[DONE]")
              break;
            const auto event = gufo::json::parse(payload);
            const auto* choices = event.find("choices");
            if (!choices || choices->empty())
              continue;
            const auto* delta = choices->items()[0].find("delta");
            if (const auto* found = delta ? delta->find("tool_calls") : nullptr)
              AppendToolDeltas(calls, *found, stream);
          }
        }
        const auto& want = verbatim ? item.verbatim : item.framed;
        std::vector<std::string> got;
        for (const auto& call : calls)
          got.push_back(call.find("function")->member_str("arguments"));
        if (got != want) {
          std::cerr << "Verbatim input: " << item.text
                    << "\nverbatim=" << verbatim << " stream=" << stream
                    << " calls=" << got.size() << '\n';
          for (const auto& arguments : got)
            std::cerr << "  " << arguments << '\n';
        }
        Expect(got == want, "Qwen values keep exactly the model's data bytes");
      }
    }
  }
}

void TestToolChoiceEnforcement() {
  for (bool stream : {false, true}) {
    for (const auto* text :
         {"<tool_call><function=f></function></tool_call>",
          "<｜DSML｜ calls><｜DSML｜ invoke "
          "name=\"f\"></｜DSML｜ invoke></｜DSML｜ calls>"}) {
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
          if (std::string_view(text).starts_with("<｜DSML｜"))
            backend.Use(Dialect::kDeepSeek);
          backend.pieces = {text};
          const auto response =
              gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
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
          Expect(
              (output.find("\"tool_calls\":") != std::string::npos) == allowed,
              "only declared, enabled tool calls can enter API output");
          if (required && !allowed)
            Expect(
                output.find("tool_choice_unsatisfied") != std::string::npos &&
                    (stream || response.status == 502),
                "required cannot silently return text");
        }
      }
    }
  }
  FakeBackend backend;
  backend.pieces = {"ordinary text"};
  auto body = gufo::json::parse(
      R"({"model":"test-model","messages":[{"role":"user","content":"call f"}],"tool_choice":"required","tools":[{"type":"function","function":{"name":"f","parameters":{}}}]})");
  Expect(gufo::server::HandleOpenAiChat(Request(body.dump()), backend).status ==
             502,
         "ordinary text cannot fulfill required tool choice");
}

void TestStructuredRequiredHoldsCallSeparator() {
  using Format = Dialect;
  struct Case {
    Format format;
    std::vector<std::string> pieces;
    const char* choice;
    std::string content;
  };
  const std::vector<Case> cases{
      {Format::kDeepSeek, {"\n\n"}, "required", ""},
      {Format::kDeepSeek, {"\n", "\n"}, "required", ""},
      {Format::kDeepSeek, {"\n\n"}, "auto", "\n\n"},
      {Format::kDeepSeek, {"Plain."}, "required", "Plain."},
      {Format::kQwen, {"\n\n"}, "required", "\n\n"},
  };
  for (const auto& item : cases)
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
          gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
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
      Expect(
          output.find("\"tool_calls\":") == std::string::npos &&
              output.find(R"("finish_reason":"length")") != std::string::npos,
          "a held call opener is not a call");
    }
}

void TestDeepSeekToolCallsAreStructured() {
  FakeBackend backend;
  backend.Use(Dialect::kDeepSeek);
  backend.pieces = {
      "<｜DSML｜ calls>\n"
      "<｜DS｜ invoke name=\"read\">\n"
      "<｜DS｜ parameter name=\"path\" string=\"true\">"
      "/etc/hostname</｜DS｜ parameter>\n"
      "</｜DS｜ invoke>\n"
      "</｜DSML｜ calls>",
  };

  const auto response = gufo::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"read the hostname"}],
        "tools":[{
          "type":"function",
          "function":{
            "name":"read",
            "description":"Read a file",
            "parameters":{
              "type":"object",
              "properties":{"path":{"type":"string"}},
              "required":["path"]
            }
          }
        }],
        "stream":false
      })"),
                                                       backend);

  Expect(response.status == 200, "DeepSeek tool request is accepted");
  Expect(response.body.find(R"("finish_reason":"tool_calls")") !=
             std::string::npos,
         "Hybrid DeepSeek syntax reports tool_calls finish reason");
  Expect(response.body.find(R"("name":"read")") != std::string::npos,
         "Hybrid DeepSeek tool name is translated");
  Expect(
      response.body.find(R"(\"path\":\"/etc/hostname\")") != std::string::npos,
      "Hybrid DeepSeek tool arguments are translated");
}

void TestDeepSeekRepeatedToolParameters() {
  const auto call = [](std::string_view repeat) {
    return "<｜DSML｜ calls><｜DSML｜ invoke name=\"read\">"
           "<｜DSML｜ parameter name=\"path\" string=\"true\">/a"
           "</｜DSML｜ parameter><｜DSML｜ parameter name=\"path\" "
           "string=\"true\">" +
           std::string(repeat) +
           "</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>";
  };
  for (const auto& [repeat, accepted] :
       {std::pair{"/a", true}, std::pair{"\n/a\n", false},
        std::pair{"/b", false}}) {
    FakeBackend backend;
    backend.Use(Dialect::kDeepSeek);
    backend.pieces = {call(repeat)};
    const auto response = gufo::server::HandleOpenAiChat(
        Request(
            R"({"model":"test-model","messages":[{"role":"user","content":"read"}],)"
            R"("tools":[{"type":"function","function":{"name":"read",)"
            R"("parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}]})"),
        backend);
    Expect(response.status == 200, "DeepSeek repeated parameter request");
    Expect((response.body.find(R"("arguments":"{\"path\":\"/a\"}")") !=
            std::string::npos) == accepted,
           "identical DeepSeek repeats are dropped, conflicts rejected");
    Expect((response.body.find(R"("finish_reason":"tool_calls")") !=
            std::string::npos) == accepted,
           "a conflicting DeepSeek repeat is not a tool call");
  }
}

// #290: a non-string DSML parameter that does not parse as its declared type
// rejects the call, as for Qwen arguments. Strings and unknown parameters stay
// as the dialect wrote them.
void TestDeepSeekSchemaCheckedArguments() {
  const auto call = [](std::string_view name, std::string_view string_attr,
                       std::string_view value) {
    return "<｜DSML｜ calls><｜DSML｜ invoke name=\"run\">"
           "<｜DSML｜ parameter name=\"" +
           std::string(name) + "\" string=\"" + std::string(string_attr) +
           "\">" + std::string(value) +
           "</｜DSML｜ parameter>"
           "</｜DSML｜ invoke></｜DSML｜ calls>";
  };
  struct Case {
    std::string text;
    bool accepted;
    std::string arguments;
  };
  for (const auto& item :
       {Case{call("tags", "false", "[1,2]"), true, R"({"tags":[1,2]})"},
        Case{call("tags", "false", "oops"), false, ""},
        Case{call("tags", "false", R"({"a":1})"), false, ""},
        Case{call("tags", "true", "oops"), true, R"({"tags":"oops"})"},
        // The dialect's string attribute is authoritative; a declared string is
        // not retyped from the schema.
        Case{call("tags", "true", "[1]"), true, R"({"tags":"[1]"})"},
        // An undeclared parameter still has to satisfy the dialect's JSON
        // claim.
        Case{call("unknown", "false", "oops"), false, ""},
        Case{call("unknown", "false", "[1]"), true, R"({"unknown":[1]})"},
        Case{call("unknown", "true", "oops"), true, R"({"unknown":"oops"})"}}) {
    FakeBackend backend;
    backend.Use(Dialect::kDeepSeek);
    backend.pieces = {item.text};
    const auto response = gufo::server::HandleOpenAiChat(
        Request(
            R"({"model":"test-model","messages":[{"role":"user","content":"run"}],)"
            R"("tools":[{"type":"function","function":{"name":"run",)"
            R"("parameters":{"type":"object","properties":{"tags":{"type":"array"}}}}}]})"),
        backend);
    Expect(response.status == 200, "DeepSeek schema request is accepted");
    const auto output = gufo::json::parse(response.body);
    const auto* choices = output.find("choices");
    const auto* message = choices != nullptr && !choices->items().empty()
                              ? choices->items()[0].find("message")
                              : nullptr;
    const auto* calls =
        message != nullptr ? message->find("tool_calls") : nullptr;
    const bool accepted = calls != nullptr && calls->items().size() == 1;
    Expect(accepted == item.accepted,
           "declared DSML parameter types are enforced: " + item.text);
    if (accepted) {
      const auto arguments = gufo::json::parse(
          calls->items()[0].find("function")->member_str("arguments"));
      Expect(arguments.dump() == item.arguments,
             "declared DSML arguments keep their JSON form: " + item.text);
    }
  }
}

void TestBackendSamplingDefaults() {
  FakeBackend backend;
  backend.defaults = {
      .max_tokens = 37,
      .sampling = {.temperature = 0.25F},
  };

  const auto default_response = gufo::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"hello"}]
      })"),
                                                               backend);
  Expect(default_response.status == 200, "Defaulted request is accepted");
  Expect(backend.last_max_tokens == 37,
         "Backend max-token default reaches generation");
  Expect(backend.last_temperature > 0.24F && backend.last_temperature < 0.26F,
         "Backend temperature default reaches generation");

  const auto override_response = gufo::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"hello"}],
        "max_tokens":11,
        "temperature":0
      })"),
                                                                backend);
  Expect(override_response.status == 200, "Sampling override is accepted");
  Expect(backend.last_max_tokens == 11,
         "Explicit max tokens override the backend default");
  Expect(backend.last_temperature == 0.0F,
         "Explicit temperature overrides the backend default");
}

void TestModelSamplingDefaults() {
  using gufo::sampling::TextModelPreset;
  FakeBackend backend;
  backend.defaults.provider =
      gufo::sampling::PresetDefaults(TextModelPreset::kQwen38);
  backend.defaults.supplied = {};
  auto constraint = std::make_shared<gufo::sampling::TokenConstraint>();
  constraint->grammar = gufo::sampling::JsonConstraint::Object();
  constraint->vocabulary =
      std::make_shared<gufo::sampling::ConstraintVocabulary>(
          2, [](std::uint32_t id) {
            return gufo::sampling::ConstraintVocabulary::Piece{
                .text = id == 0 ? "{}" : "", .stop = id == 1};
          });
  backend.defaults.sampling.constraint = constraint;
  auto send = [&](std::string fields) {
    const auto response = gufo::server::HandleOpenAiChat(
        Request("{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\","
                "\"content\":\"hello\"}]" +
                fields + "}"),
        backend);
    Expect(response.status == 200, "Model default request accepted");
    Expect(backend.last_sampling.constraint ==
               backend.defaults.sampling.constraint,
           "Model presets preserve output constraints");
    return backend.last_sampling;
  };
  auto config = send("");
  Expect(config.temperature == 1.0F && config.top_p == 0.95F &&
             config.top_k == 20 && config.presence_penalty == 0.0F,
         "Qwen defaults follow thinking-on template");
  config = send(R"(,"chat_template_kwargs":{"enable_thinking":false})");
  Expect(config.temperature == 0.7F && config.top_p == 0.8F &&
             config.presence_penalty == 1.5F,
         "Request thinking-off selects its model preset");
  backend.reasoning_defaults_value.enabled = false;
  config = send(R"(,"temperature":null,"top_p":null,"presence_penalty":null)");
  Expect(config.temperature == 0.7F && config.presence_penalty == 1.5F,
         "Nulls inherit effective server thinking preset");
  config = send(R"(,"reasoning_effort":"high")");
  Expect(config.temperature == 1.0F && config.presence_penalty == 0.0F,
         "Effort enables thinking before sampling resolves");
  backend.defaults.sampling.temperature = 0.2F;
  backend.defaults.sampling.top_k = 0;
  backend.defaults.supplied.temperature = true;
  backend.defaults.supplied.top_k = true;
  config = send("");
  Expect(config.temperature == 0.2F && config.top_k == 0 &&
             config.top_p == 0.8F && config.presence_penalty == 1.5F,
         "Partial server override preserves other model defaults");
  config = send(R"(,"temperature":0,"presence_penalty":0,"top_k":40)");
  Expect(config.temperature == 0.0F && config.presence_penalty == 0.0F &&
             config.top_k == 40,
         "Explicit request zero overrides server and model presets");
  backend.defaults.provider =
      gufo::models::deepseek_v41_flash::SamplingDefaults();
  backend.defaults.supplied = {};
  for (const bool thinking : {false, true}) {
    backend.reasoning_defaults_value.enabled = thinking;
    config = send("");
    Expect(config.temperature == 1.0F && config.top_p == 1.0F &&
               config.top_k == 0 && config.min_p == 0.0F &&
               config.presence_penalty == 0.0F &&
               config.frequency_penalty == 0.0F &&
               config.repeat_penalty == 1.0F,
           "DeepSeek agentic defaults do not depend on reasoning");
  }
  backend.defaults.supplied = gufo::sampling::SamplingOverrides::All();
  config = send("");
  Expect(config.constraint == backend.defaults.sampling.constraint,
         "Explicit public-API configuration preserves its output constraint");
}

// A provider-defined policy absent from core: different values per thinking
// mode, including controls no preset sets and an explicit zero.
void TestProviderSamplingDefaults() {
  using gufo::sampling::TextSamplingDefaults;
  using gufo::sampling::TextSamplingValues;
  FakeBackend backend;
  TextSamplingDefaults provider;
  provider.thinking_enabled = {.temperature = 0.6F,
                               .top_k = 64,
                               .top_p = 0.9F,
                               .min_p = 0.05F,
                               .min_keep = 2,
                               .repeat_penalty = 1.1F,
                               .repeat_last_n = 32,
                               .frequency_penalty = 0.3F};
  provider.thinking_disabled = {
      .temperature = 0.0F, .top_p = 0.5F, .presence_penalty = 0.25F};
  provider.thinking_unspecified = {.temperature = 0.45F, .top_k = 7};
  backend.defaults.provider = provider;
  backend.defaults.supplied = {};
  auto constraint = std::make_shared<gufo::sampling::TokenConstraint>();
  constraint->grammar = gufo::sampling::JsonConstraint::Object();
  constraint->vocabulary =
      std::make_shared<gufo::sampling::ConstraintVocabulary>(
          2, [](std::uint32_t id) {
            return gufo::sampling::ConstraintVocabulary::Piece{
                .text = id == 0 ? "{}" : "", .stop = id == 1};
          });
  backend.defaults.sampling.constraint = constraint;
  auto send = [&](const std::string& fields) {
    const auto response = gufo::server::HandleOpenAiChat(
        Request("{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\","
                "\"content\":\"hello\"}]" +
                fields + "}"),
        backend);
    Expect(response.status == 200, "Provider default request accepted");
    Expect(backend.last_sampling.constraint == constraint,
           "Provider defaults preserve the caller's output constraint");
    return backend.last_sampling;
  };
  backend.reasoning_defaults_value.enabled = true;
  auto config = send("");
  Expect(config.temperature == 0.6F && config.top_k == 64 &&
             config.top_p == 0.9F && config.min_p == 0.05F &&
             config.min_keep == 2 && config.repeat_penalty == 1.1F &&
             config.repeat_last_n == 32 && config.frequency_penalty == 0.3F &&
             config.presence_penalty == 0.0F && config.seed == -1,
         "Provider thinking-on defaults apply; unset controls stay neutral");
  config = send(R"(,"chat_template_kwargs":{"enable_thinking":false})");
  Expect(config.temperature == 0.0F && config.top_p == 0.5F &&
             config.presence_penalty == 0.25F && config.top_k == 0 &&
             config.min_p == 0.0F && config.repeat_penalty == 1.0F &&
             config.repeat_last_n == 64,
         "Request thinking-off selects the provider's disabled defaults, "
         "including a zero temperature");
  backend.reasoning_defaults_value.enabled = std::nullopt;
  config = send("");
  Expect(
      config.temperature == 0.45F && config.top_k == 7 && config.top_p == 1.0F,
      "Unspecified thinking selects the provider's unspecified defaults");
  backend.reasoning_defaults_value.enabled = true;
  backend.defaults.sampling.temperature = 0.0F;
  backend.defaults.sampling.top_k = 0;
  backend.defaults.sampling.seed = 0;
  backend.defaults.supplied.temperature = true;
  backend.defaults.supplied.top_k = true;
  backend.defaults.supplied.seed = true;
  config = send("");
  Expect(config.temperature == 0.0F && config.top_k == 0 && config.seed == 0 &&
             config.top_p == 0.9F && config.min_p == 0.05F,
         "Explicit server zeros beat provider defaults; the rest remain");
  config = send(R"(,"temperature":0.8,"top_k":3,"top_p":0,"min_p":0)");
  Expect(config.temperature == 0.8F && config.top_k == 3 &&
             config.top_p == 0.0F && config.min_p == 0.0F && config.seed == 0,
         "Request values, including zero, beat server and provider values");
  config = send(R"(,"temperature":null,"top_p":null)");
  Expect(config.temperature == 0.0F && config.top_p == 0.9F,
         "Null request values inherit the resolved defaults");
}

void TestCompleteToolDefinitionsReachTemplate() {
  FakeBackend backend;
  const auto response = gufo::server::HandleOpenAiChat(Request(R"({
    "model":"test-model",
    "messages":[{"role":"user","content":"Emit a value."}],
    "tools":[{"type":"function","function":{"parameters":{
      "type":"object","additionalProperties":false},"strict":true,
      "description":"","name":"emit"},
      "vendor":{"version":2}}]
  })"),
                                                       backend);
  Expect(response.status == 200 && backend.last_request.tools.size() == 1,
         "complete function definition reaches the backend");
  const auto& tool = backend.last_request.tools.front();
  Expect(
      tool.definition_json ==
          R"({"type":"function","function":{"parameters":{"type":"object","additionalProperties":false},"strict":true,"description":"","name":"emit"},"vendor":{"version":2}})",
      "Valid nested definitions retain every field and its original order");
  gufo::tokenization::ChatTemplateOptions options;
  options.enable_thinking = false;
  const auto rendered = gufo::tokenization::QwenChatTemplate::Render(
      backend.last_request.messages, backend.last_request.tools, options);
  Expect(
      rendered.has_value() &&
          rendered->find(
              R"({"type": "function", "function": {"parameters": {"type": "object", "additionalProperties": false}, "strict": true, "description": "", "name": "emit"}, "vendor": {"version": 2}})") !=
              std::string::npos,
      "Existing valid tool JSON is unchanged in the Qwen prompt");
}

void TestFlatToolFieldsReachTemplate() {
  for (const char* strict : {"true", "false", "null"}) {
    FakeBackend backend;
    auto body = gufo::json::parse(R"({
      "model":"test-model","messages":[{"role":"user","content":"use f"}],
      "tools":[]
    })");
    auto function = gufo::json::parse(R"({
      "name":"f","description":"","parameters":{"type":"object","additionalProperties":false},
      "strict":null,"vendor":{"version":2}
    })");
    function["strict"] = gufo::json::parse(strict);
    auto flat = function;
    flat["type"] = "function";
    body["tools"].push_back(flat);
    const auto response =
        gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(response.status == 200 && backend.last_request.tools.size() == 1,
           "Flat function with additional fields is accepted");
    const auto flat_tools = backend.last_request.tools;
    const auto definition = gufo::json::parse(flat_tools[0].definition_json);
    const auto* nested = definition.find("function");
    Expect(nested && nested->dump() == function.dump() &&
               !definition.contains("strict") && !definition.contains("vendor"),
           "All flat function fields survive nested function extraction");
    gufo::tokenization::ChatTemplateOptions options;
    options.enable_thinking = false;
    const auto flat_prompt = gufo::tokenization::QwenChatTemplate::Render(
        backend.last_request.messages, flat_tools, options);
    auto canonical = gufo::json::Value::object();
    canonical["type"] = "function";
    canonical["function"] = function;
    body["tools"] = gufo::json::Value::array();
    body["tools"].push_back(canonical);
    const auto nested_response =
        gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(nested_response.status == 200, "Nested equivalent is accepted");
    const auto nested_prompt = gufo::tokenization::QwenChatTemplate::Render(
        backend.last_request.messages, backend.last_request.tools, options);
    Expect(flat_prompt.has_value() && nested_prompt == flat_prompt,
           "Flat and nested tools produce identical Qwen prompts");
  }
}

// Each dialect's renderer and parser describe one wire format. Render a
// historical call through the model's own chat template, hand exactly those
// bytes back as generated text, and require every string argument to return
// unchanged (#290).
void TestToolCallRenderParseRoundTrip() {
  const std::vector<std::string> values = {
      "plain",
      "ends with a newline\n",
      "  indented first line\n    and a second\n",
      "",
      "\nstarts with a newline",
      "blank\n\nlines\n\n",
      "tab\tand trailing space ",
      "quoted <b>markup</b> and \"quotes\"",
  };
  for (const bool deepseek : {false, true}) {
    for (std::size_t index = 0; index < values.size(); ++index) {
      const auto& value = values[index];
      std::string text;
      if (deepseek) {
        gufo::models::deepseek_v41_flash::ChatMessage call;
        call.role = "assistant";
        call.tool_calls.push_back(
            {.name = "record",
             .arguments = {{.name = "text", .value = value},
                           {.name = "other", .value = "x"}},
             .id = "call_0"});
        const auto rendered = gufo::models::deepseek_v41_flash::RenderChat(
            std::vector<gufo::models::deepseek_v41_flash::ChatMessage>{
                {.role = "user", .content = "go"}, call});
        const auto begin = rendered.find("<｜DSML｜ calls>");
        const auto end_tag = std::string_view("</｜DSML｜ calls>");
        const auto end = rendered.find(end_tag);
        Expect(begin != std::string::npos && end != std::string::npos,
               "DeepSeek renders a historical call");
        text = rendered.substr(begin, end + end_tag.size() - begin);
      } else {
        gufo::tokenization::ChatMessage call;
        call.role = gufo::tokenization::ChatRole::kAssistant;
        call.tool_calls.push_back(
            {.id = "call_0",
             .name = "record",
             .arguments = {{.name = "text", .value = value},
                           {.name = "other", .value = "x"}}});
        std::vector<gufo::tokenization::ChatMessage> history = {
            {gufo::tokenization::ChatRole::kUser, "go"}, call};
        gufo::tokenization::ChatTemplateOptions options;
        options.enable_thinking = false;
        const auto rendered =
            gufo::tokenization::QwenChatTemplate::Render(history, {}, options);
        Expect(rendered.has_value(), "Qwen renders a historical call");
        const auto begin = rendered->find("<tool_call>");
        const auto end_tag = std::string_view("</tool_call>");
        const auto end = rendered->find(end_tag);
        Expect(begin != std::string::npos && end != std::string::npos,
               "Qwen renders a historical call envelope");
        text = rendered->substr(begin, end + end_tag.size() - begin);
      }

      FakeBackend backend;
      if (deepseek)
        backend.Use(Dialect::kDeepSeek);
      backend.pieces = {text};
      const auto response = gufo::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"record"}],
        "tools":[{"type":"function","function":{"name":"record",
          "parameters":{"type":"object","properties":{
            "text":{"type":"string"},"other":{"type":"string"}}}}}],
        "stream":false
      })"),
                                                           backend);
      const std::string label = std::string(deepseek ? "DeepSeek" : "Qwen") +
                                " case " + std::to_string(index);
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
      const auto arguments =
          gufo::json::parse(function->member_str("arguments"));
      const auto* text_argument = arguments.find("text");
      Expect(text_argument != nullptr && text_argument->is_string() &&
                 text_argument->get_str() == value &&
                 arguments.member_str("other") == "x",
             label +
                 ": string arguments survive the round trip byte for "
                 "byte");
    }
  }
}

void TestAllSamplingControlsReachBackend() {
  FakeBackend backend;
  const auto response = gufo::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"hello"}],
        "temperature":0.8,
        "top_k":40,
        "top_p":0.9,
        "min_p":0.05,
        "min_keep":3,
        "seed":123,
        "repeat_penalty":1.1,
        "repeat_last_n":32,
        "frequency_penalty":0.25,
        "presence_penalty":0.5
      })"),
                                                       backend);

  Expect(response.status == 200, "Complete sampling request is accepted");
  const auto& sampling = backend.last_sampling;
  Expect(sampling.temperature > 0.79F && sampling.temperature < 0.81F,
         "temperature reaches backend");
  Expect(sampling.top_k == 40, "top-k reaches backend");
  Expect(sampling.top_p > 0.89F && sampling.top_p < 0.91F,
         "top-p reaches backend");
  Expect(sampling.min_p > 0.04F && sampling.min_p < 0.06F,
         "min-p reaches backend");
  Expect(sampling.min_keep == 3, "min-keep reaches backend");
  Expect(sampling.seed == 123, "seed reaches backend");
  Expect(sampling.repeat_penalty > 1.09F && sampling.repeat_penalty < 1.11F,
         "repeat penalty reaches backend");
  Expect(sampling.repeat_last_n == 32, "repeat window reaches backend");
  Expect(
      sampling.frequency_penalty > 0.24F && sampling.frequency_penalty < 0.26F,
      "frequency penalty reaches backend");
  Expect(sampling.presence_penalty > 0.49F && sampling.presence_penalty < 0.51F,
         "presence penalty reaches backend");
}

void TestUnsupportedSamplingControlsAreRejected() {
  FakeBackend backend;
  for (const auto& [field, value] :
       {std::pair{"temperature", 2.01}, std::pair{"presence_penalty", 2.01},
        std::pair{"frequency_penalty", -2.01}}) {
    for (const bool stream : {false, true}) {
      auto request = Request(
          R"({"model":"test-model","messages":[{"role":"user","content":"hello"}]})");
      auto body = gufo::json::parse(request.body);
      body[field] = value;
      body["stream"] = stream;
      request.body = body.dump();
      const auto response = gufo::server::HandleOpenAiChat(request, backend);
      Expect(response.status == 400 &&
                 response.body.find(std::string("invalid_") + field) !=
                     std::string::npos,
             "out-of-range OpenAI sampling fails before streaming");
    }
  }
  for (const double choices : {0.0, 1.4, 2.0, 1e100}) {
    auto request = Request(
        R"({"model":"test-model","messages":[{"role":"user","content":"hello"}]})");
    auto body = gufo::json::parse(request.body);
    body["n"] = choices;
    request.body = body.dump();
    Expect(gufo::server::HandleOpenAiChat(request, backend).status == 400,
           "n must be exactly one, without truncation or overflow");
  }
  for (const auto* field :
       {"draft_temperature", "temperature_draft", "draft_top_k", "draft_top_p",
        "draft_min_p", "draft_seed", "draft_policy", "samplers", "typical_p",
        "mirostat", "dynatemp_range", "xtc_probability", "dry_multiplier",
        "top_n_sigma", "logit_bias", "xtc_unknown", "dry_unknown"}) {
    auto request = Request(
        R"({"model":"test-model","messages":[{"role":"user","content":"hello"}]})");
    auto body = gufo::json::parse(request.body);
    body[field] = 0.8;
    request.body = body.dump();
    const auto response = gufo::server::HandleOpenAiChat(request, backend);
    Expect(response.status == 400 &&
               response.body.find("unsupported_sampling") != std::string::npos,
           "unsupported sampling must not be silently ignored");
  }
}

// llama.cpp sampler fields gufo does not implement are accepted when absent,
// null or neutral (the llama.cpp chain is unchanged) and rejected when they
// would activate the sampler (#720).
void TestNeutralLlamaSamplerFields() {
  FakeBackend baseline;
  const auto plain = Request(
      R"({"model":"test-model","messages":[{"role":"user","content":"hello"}]})");
  Expect(gufo::server::HandleOpenAiChat(plain, baseline).status == 200,
         "plain sampling request is accepted");
  const auto run = [&](std::string_view fields) {
    FakeBackend backend;
    auto request = plain;
    auto body = gufo::json::parse(request.body);
    const auto extra = gufo::json::parse(std::string(fields));
    for (const auto& [field, value] : extra.members()) {
      body[field] = value;
    }
    request.body = body.dump();
    auto response = gufo::server::HandleOpenAiChat(request, backend);
    if (response.status == 200) {
      Expect(backend.last_sampling.temperature ==
                     baseline.last_sampling.temperature &&
                 backend.last_sampling.top_k == baseline.last_sampling.top_k &&
                 backend.last_sampling.top_p == baseline.last_sampling.top_p,
             std::string("neutral fields changed sampling: ") +
                 std::string(fields));
    }
    return response;
  };
  for (const auto* fields : {
           // Open WebUI 0.12 payloads.
           R"({"mirostat":0,"mirostat_eta":0.1,"mirostat_tau":5.0})",
           R"({"mirostat":0,"mirostat_eta":0,"mirostat_tau":0})",
           R"({"mirostat":-1})",
           R"({"mirostat_tau":5.0})",
           R"({"typical_p":1.0})",
           R"({"typical_p":1.5})",
           R"({"tfs_z":0.5})",
           R"({"dynatemp_range":0,"dynatemp_exponent":2})",
           R"({"dynatemp_range":-1})",
           R"({"top_n_sigma":0})",
           R"({"top_n_sigma":-1})",
           R"({"xtc_probability":0,"xtc_threshold":0.1})",
           R"({"xtc_probability":0.5,"xtc_threshold":0.51})",
           R"({"xtc_probability":-0.5})",
           R"({"xtc_threshold":0.3})",
           R"({"dry_multiplier":0,"dry_base":1.75,"dry_allowed_length":2,)"
           R"("dry_penalty_last_n":64,"dry_sequence_breakers":["\n"]})",
           R"({"dry_multiplier":0.8,"dry_penalty_last_n":0})",
           R"({"dry_base":0.5})",
           R"({"mirostat":null,"mirostat_tau":null,"mirostat_eta":null,)"
           R"("typical_p":null,"tfs_z":null,"dynatemp_range":null,)"
           R"("dynatemp_exponent":null,"top_n_sigma":null,)"
           R"("xtc_probability":null,"xtc_threshold":null,)"
           R"("dry_multiplier":null,"dry_base":null,)"
           R"("dry_allowed_length":null,"dry_penalty_last_n":null,)"
           R"("dry_sequence_breakers":null})",
       }) {
    const auto response = run(fields);
    Expect(response.status == 200,
           std::string("neutral llama.cpp sampler fields are accepted: ") +
               fields);
  }
  for (const auto* fields : {
           R"({"mirostat":1})",
           R"({"mirostat":2,"mirostat_tau":5.0})",
           R"({"typical_p":0.99})",
           R"({"dynatemp_range":0.5})",
           R"({"top_n_sigma":1})",
           R"({"xtc_probability":0.5})",
           R"({"xtc_probability":0.5,"xtc_threshold":0.5})",
           R"({"xtc_probability":2,"xtc_threshold":-1})",
           R"({"dry_multiplier":0.8})",
           R"({"dry_multiplier":0.8,"dry_penalty_last_n":1})",
           R"({"dry_multiplier":-0.8,"dry_base":0.5})",
       }) {
    const auto response = run(fields);
    Expect(response.status == 400 &&
               response.body.find("unsupported_sampling") != std::string::npos,
           std::string("active llama.cpp samplers are rejected: ") + fields);
  }
  for (const auto* fields : {
           R"({"mirostat":"0"})",
           R"({"tfs_z":true})",
           R"({"mirostat_eta":[0.1]})",
           R"({"dry_allowed_length":-1})",
           R"({"dry_penalty_last_n":2147483648})",
           R"({"dry_penalty_last_n":1.5})",
           R"({"dry_sequence_breakers":[]})",
           R"({"dry_sequence_breakers":[1]})",
           R"({"dry_sequence_breakers":"\n"})",
       }) {
    const auto response = run(fields);
    Expect(response.status == 400 &&
               response.body.find("invalid_sampling") != std::string::npos,
           std::string("malformed llama.cpp sampler fields are rejected: ") +
               fields);
  }
}

void TestSamplingRanges() {
  FakeBackend backend;
  backend.pieces = {"ok"};
  for (const auto* field : {"temperature", "top_p", "min_p",
                            "frequency_penalty", "presence_penalty"}) {
    const bool penalty = std::string_view(field).ends_with("penalty");
    const double minimum = penalty ? -2 : 0;
    const double maximum =
        penalty || std::string_view(field) == "temperature" ? 2 : 1;
    for (const auto value :
         {minimum - 1e-8, minimum, maximum, maximum + 1e-8}) {
      auto request = Request(
          R"({"model":"test-model","messages":[{"role":"user","content":"hello"}]})");
      auto body = gufo::json::parse(request.body);
      body[field] = value;
      request.body = body.dump();
      const auto response = gufo::server::HandleOpenAiChat(request, backend);
      Expect(
          response.status == (value < minimum || value > maximum ? 400 : 200),
          "sampling range is inclusive and checked before float rounding");
    }
  }
}

void TestAssistantReasoningContentReachesBackend() {
  FakeBackend backend;
  backend.pieces = {"Blue"};
  const auto response = gufo::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[
          {"role":"user","content":"Name one color."},
          {
            "role":"assistant",
            "reasoning_content":"I should answer concisely.",
            "content":"Red"
          },
          {"role":"user","content":"Name another."}
        ],
        "max_tokens":1
      })"),
                                                       backend);

  Expect(response.status == 200, "Assistant reasoning history is accepted");
  Expect(backend.last_request.messages.size() == 3,
         "Complete reasoning history reaches the backend");
  Expect(
      backend.last_request.messages[1].thought == "I should answer concisely.",
      "Assistant reasoning_content reaches the model template");
  Expect(backend.last_request.messages[1].content == "Red",
         "Assistant visible content remains separate from reasoning");
}

void TestPiReasoningControlsAndOutputFraming() {
  FakeBackend backend;
  backend.pieces = {"I should verify this.", "</think>\n\n", "Forty-two."};
  const auto response = gufo::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"What is six times seven?"}],
        "reasoning_effort":"high",
        "chat_template_kwargs":{
          "enable_thinking":true,
          "reasoning_effort":"high",
          "preserve_thinking":false
        }
      })"),
                                                       backend);

  Expect(response.status == 200, "Pi reasoning request is accepted");
  Expect(backend.last_request.reasoning.enabled == true,
         "Pi enable_thinking reaches the backend");
  Expect(backend.last_request.reasoning.effort == gufo::ReasoningEffort::kHigh,
         "Pi reasoning effort reaches the backend");
  Expect(backend.last_request.reasoning.preserve_thinking == false,
         "Pi preservation control reaches the backend");
  Expect(response.body.find(R"("reasoning_content":"I should verify this.")") !=
             std::string::npos,
         "Prompt-opened reasoning is returned separately");
  Expect(response.body.find(R"("content":"Forty-two.")") != std::string::npos,
         "Visible answer excludes reasoning");

  for (const auto effort : {"low", "medium", "xhigh"}) {
    const auto native = gufo::server::HandleOpenAiChat(
        Request("{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\","
                "\"content\":\"hello\"}],\"chat_template_kwargs\":{"
                "\"reasoning_effort\":\"" +
                std::string(effort) + "\"}}"),
        backend);
    Expect(
        native.status == 200 && backend.last_request.reasoning.enabled == true,
        "Native effort alone enables thinking");
  }
  backend.pieces = {"Done."};
  const auto disabled = gufo::server::HandleOpenAiChat(
      Request(
          R"({"model":"test-model","messages":[{"role":"user","content":"hello"}],
                  "chat_template_kwargs":{"enable_thinking":false,"reasoning_effort":"low"}})"),
      backend);
  Expect(
      disabled.status == 200 && backend.last_request.reasoning.enabled == false,
      "Template enable_thinking=false suppresses the configured effort");
  Expect(disabled.body.find(R"("content":"Done.")") != std::string::npos,
         "Explicit thinking-off produces visible content");
  const auto vision_ids = gufo::server::HandleOpenAiChat(
      Request(
          R"({"model":"test-model","messages":[{"role":"user","content":"hello"}],
                  "chat_template_kwargs":{"add_vision_id":true}})"),
      backend);
  Expect(vision_ids.status == 200 && backend.last_request.add_vision_id,
         "Official add_vision_id option reaches the model formatter");
  const auto invalid_ids = gufo::server::HandleOpenAiChat(
      Request(
          R"({"model":"test-model","messages":[{"role":"user","content":"hello"}],
                  "chat_template_kwargs":{"add_vision_id":"true"}})"),
      backend);
  Expect(invalid_ids.status == 400, "add_vision_id requires a boolean");
}

void TestPiNativeDeepSeekThinkingObject() {
  FakeBackend backend;
  backend.pieces = {"Check.", "</think>", "Done."};
  const auto response = gufo::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"Check this."}],
        "thinking":{"type":"enabled"},
        "reasoning_effort":"high"
      })"),
                                                       backend);
  Expect(response.status == 200,
         "Pi native DeepSeek thinking object is accepted");
  Expect(backend.last_request.reasoning.enabled == true,
         "Pi DeepSeek thinking.type enables reasoning");
  Expect(backend.last_request.reasoning.effort == gufo::ReasoningEffort::kHigh,
         "Pi DeepSeek reasoning effort reaches the backend");

  const auto disabled = gufo::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"Answer directly."}],
        "thinking":{"type":"disabled"}
      })"),
                                                       backend);
  Expect(disabled.status == 200,
         "Pi native DeepSeek disabled thinking object is accepted");
  Expect(backend.last_request.reasoning.enabled == false,
         "Pi DeepSeek thinking.type disables reasoning");
}

/// An external provider whose reasoning framing shares nothing with Qwen or
/// DeepSeek. The opener spans several tokens and carries a newline, as native
/// channel framing does.
struct ExternalDialect {
  static constexpr std::string_view kOpen = "[[ponder>>\n";
  static constexpr std::string_view kClose = "<<ponder]]";
};

struct DialectResult {
  std::string content;
  std::string reasoning;
  std::string tools;
};

DialectResult RunExternalDialect(const std::vector<std::string>& pieces,
                                 FakeBackend::InitialOutputState initial,
                                 bool stream, bool responses,
                                 std::string_view tool_json = {}) {
  using gufo::json::Value;
  FakeBackend backend;
  backend.pieces = pieces;
  backend.initial_output_state_override = initial;
  backend.reasoning = {std::string(ExternalDialect::kOpen),
                       std::string(ExternalDialect::kClose)};
  auto body = gufo::json::parse(R"({"model":"test-model","messages":[
    {"role":"user","content":"Reason about it."}]})");
  body["stream"] = stream;
  if (!tool_json.empty()) {
    backend.tool_format = gufo::sampling::JsonConstraint::ToolFormat::kQwen;
    body["tools"] = gufo::json::parse(tool_json);
    if (responses) {
      auto flat = *body["tools"].items()[0].find("function");
      flat["type"] = "function";
      body["tools"] = Value::array();
      body["tools"].push_back(std::move(flat));
    }
  }
  DialectResult out;
  if (responses) {
    gufo::server::ChatRequest chat;
    chat.reasoning.enabled = true;
    Expect(!gufo::server::ParseOpenAiResponseControls(body, &chat),
           "external dialect fixture has valid Responses controls");
    const auto response = gufo::server::CreateOpenAiResponse(
        Request(body.dump()), backend, chat, 512, {}, stream);
    Expect(response.status == 200, "external dialect Responses request works");
    Value result;
    if (!stream)
      result = gufo::json::parse(response.body);
    else
      response.streaming_body([&](std::string_view piece) {
        if (piece == "data: [DONE]\n\n")
          return true;
        const auto event =
            gufo::json::parse(piece.substr(piece.find("data: ") + 6));
        if (event.member_str("type") == "response.reasoning_summary_text.delta")
          out.reasoning += event.member_str("delta");
        if (event.member_str("type") == "response.output_text.delta")
          out.content += event.member_str("delta");
        if (event.member_str("type") == "response.completed")
          result = *event.find("response");
        return true;
      });
    for (const auto& item : result.find("output")->items()) {
      if (item.member_str("type") == "function_call")
        out.tools += item.member_str("name") + ";";
      if (stream)
        continue;
      for (const auto* field : {"summary", "content"})
        if (const auto* parts = item.find(field))
          for (const auto& part : parts->items())
            (std::string_view(field) == "summary" ? out.reasoning
                                                  : out.content) +=
                part.member_str("text");
    }
    return out;
  }
  const auto response =
      gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
  Expect(response.status == 200, "external dialect chat request works");
  const auto collect = [&](const Value& message) {
    out.content += message.member_str("content");
    out.reasoning += message.member_str("reasoning_content");
    if (const auto* calls = message.find("tool_calls"))
      for (const auto& call : calls->items())
        if (const auto* function = call.find("function"))
          if (!function->member_str("name").empty())
            out.tools += function->member_str("name") + ";";
  };
  if (stream) {
    response.streaming_body([&](std::string_view chunk) {
      const auto payload = chunk.substr(chunk.find("data: ") + 6);
      if (!payload.starts_with("[DONE]")) {
        const auto event = gufo::json::parse(payload);
        for (const auto& choice : event.find("choices")->items())
          collect(*choice.find("delta"));
      }
      return true;
    });
  } else {
    const auto output = gufo::json::parse(response.body);
    collect(*output.find("choices")->items()[0].find("message"));
  }
  return out;
}

/// Every two-way and every single-byte split of `text`.
std::vector<std::vector<std::string>> Splits(const std::string& text) {
  std::vector<std::vector<std::string>> all;
  all.push_back({text});
  for (std::size_t cut = 1; cut < text.size(); ++cut)
    all.push_back({text.substr(0, cut), text.substr(cut)});
  std::vector<std::string> bytes;
  for (const char byte : text)
    bytes.emplace_back(1, byte);
  all.push_back(std::move(bytes));
  return all;
}

void TestExternalReasoningDialect() {
  using Initial = FakeBackend::InitialOutputState;
  const std::string open(ExternalDialect::kOpen);
  const std::string close(ExternalDialect::kClose);
  const auto check = [&](const std::string& text, Initial initial,
                         const std::string& reasoning,
                         const std::string& content, const char* what) {
    for (const auto& pieces : Splits(text))
      for (const bool stream : {false, true})
        for (const bool responses : {false, true}) {
          const auto got =
              RunExternalDialect(pieces, initial, stream, responses);
          Expect(got.reasoning == reasoning && got.content == content, what);
        }
  };
  // Prompt-opened reasoning, with and without a repeated opener.
  check("Plan the steps." + close + "\n\nAnswer.", Initial::kReasoning,
        "Plan the steps.", "Answer.", "open-at-start reasoning splits");
  check(open + "Plan the steps." + close + "\n\nAnswer.", Initial::kReasoning,
        "Plan the steps.", "Answer.", "a repeated opener is framing");
  // Initially open reasoning that never closes is reasoning, not content.
  check("Still thinking", Initial::kReasoning, "Still thinking", "",
        "unfinished reasoning never reaches content");
  check(open + "Still thinking", Initial::kReasoning, "Still thinking", "",
        "unfinished reasoning after an opener never reaches content");
  // Automatic detection needs the declared opener.
  check(open + "Weigh it." + close + "Done.", Initial::kAuto, "Weigh it.",
        "Done.", "an auto-detected opener starts reasoning");
  check("Done.", Initial::kAuto, "", "Done.", "no opener means content");
  // Think tags of other dialects, and this dialect's markers in content, are
  // literal text.
  check("<think>a</think>b", Initial::kAuto, "", "<think>a</think>b",
        "foreign reasoning tags stay content");
  check("<think>a</think>b", Initial::kReasoning, "<think>a</think>b", "",
        "foreign tags do not close dialect reasoning");
  check("see " + open + "x" + close + " here", Initial::kContent, "",
        "see " + open + "x" + close + " here",
        "markers in content-phase output are data");
  // Incomplete closers are held and then released as the text they are.
  check("Mind <<ponder] only", Initial::kReasoning, "Mind <<ponder] only", "",
        "an incomplete closer remains reasoning text");
  check("Mind " + close.substr(0, close.size() - 1), Initial::kReasoning,
        "Mind " + close.substr(0, close.size() - 1), "",
        "an unfinished closer at the end is reasoning");

  // Reasoning that ends in a tool call keeps the call, with and without a
  // closer, through chat and Responses, buffered and streamed.
  const char* tools = R"([{"type":"function","function":{"name":"read",
    "parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}])";
  const std::string call =
      "<tool_call>\n<function=read>\n<parameter=path>\nf.txt\n</parameter>\n"
      "</function>\n</tool_call>";
  for (const bool closed : {false, true})
    for (const bool responses : {false, true})
      for (const bool stream : {false, true})
        for (const auto& pieces :
             Splits("Read it." + (closed ? close : std::string()) + call)) {
          const auto got = RunExternalDialect(pieces, Initial::kReasoning,
                                              stream, responses, tools);
          Expect(got.reasoning == "Read it." && got.content.empty() &&
                     got.tools == "read;",
                 "reasoning to tool transition keeps reasoning and call");
        }

  // After reasoning the prompt closed, this dialect's separator is line
  // breaks, before an answer as before a call.
  check("\r\n\r\nAnswer.", Initial::kContentAfterReasoning, "", "Answer.",
        "the separator after prompt-closed reasoning is not content");
  check(" Answer.", Initial::kContentAfterReasoning, "", " Answer.",
        "other whitespace after prompt-closed reasoning is content");
  for (const bool responses : {false, true})
    for (const bool stream : {false, true})
      for (const auto& pieces : Splits("\n" + call)) {
        const auto got = RunExternalDialect(
            pieces, Initial::kContentAfterReasoning, stream, responses, tools);
        Expect(got.reasoning.empty() && got.content.empty() &&
                   got.tools == "read;",
               "a call after prompt-closed reasoning keeps no separator");
      }
}

void TestStreamingPromptOpenedReasoning() {
  FakeBackend backend;
  backend.pieces = {"Check", " carefully", "</thi", "nk>\n\n", "Done"};
  auto response = gufo::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"Check it."}],
        "reasoning_effort":"xhigh",
        "stream":true
      })"),
                                                 backend);
  Expect(response.status == 200, "Streaming reasoning request is accepted");
  std::string output;
  response.streaming_body([&](std::string_view chunk) {
    output.append(chunk);
    return true;
  });
  Expect(output.find(R"("reasoning_content":"Check")") != std::string::npos,
         "Streaming reasoning uses reasoning_content deltas");
  Expect(output.find(R"("content":"Done")") != std::string::npos,
         "Streaming answer switches to content after think end");
  Expect(output.find(R"("content":"Check")") == std::string::npos,
         "Reasoning is never exposed as visible content");
}

void TestInitialOutputPhases() {
  using gufo::json::Value;
  struct Case {
    std::string text;
    bool automatic{false};
  };
  for (const auto& item :
       {Case{"<think>literal example</think>"},
        Case{" \n<think>literal example</think>\nanswer"},
        Case{"<think>unfinished example"},
        Case{"<think>Check carefully.</think>\nAnswer.", true}}) {
    for (const bool stream : {false, true}) {
      FakeBackend backend;
      // Disabled thinking starts in the content phase. Tags requested as
      // literal output remain data. Automatic detection still recognizes an
      // initial reasoning block, including across token boundaries.
      if (item.automatic)
        backend.initial_output_state_override =
            FakeBackend::InitialOutputState::kAuto;
      for (const char byte : item.text)
        backend.pieces.emplace_back(1, byte);
      auto body = gufo::json::parse(R"({
        "model":"test-model","messages":[]
      })");
      if (!item.automatic)
        body["reasoning_effort"] = "none";
      auto message = Value::object();
      message["role"] = "user";
      message["content"] =
          item.automatic
              ? "Answer carefully."
              : "Copy this XML exactly, without code fences: " + item.text;
      body["messages"].push_back(std::move(message));
      body["stream"] = stream;
      const auto response =
          gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
      Expect(response.status == 200, "output-phase request succeeds");
      std::string content, reasoning;
      const auto collect = [&](const Value& message) {
        content += message.member_str("content");
        reasoning += message.member_str("reasoning_content");
      };
      if (stream) {
        response.streaming_body([&](std::string_view chunk) {
          const auto payload = chunk.substr(chunk.find("data: ") + 6);
          if (!payload.starts_with("[DONE]")) {
            const auto event = gufo::json::parse(payload);
            for (const auto& choice : event.find("choices")->items())
              collect(*choice.find("delta"));
          }
          return true;
        });
      } else {
        const auto output = gufo::json::parse(response.body);
        collect(*output.find("choices")->items()[0].find("message"));
      }
      Expect(content == (item.automatic ? "Answer." : item.text) &&
                 reasoning == (item.automatic ? "Check carefully." : ""),
             "initial output phase controls reasoning tag interpretation");
    }
  }
}

void TestReasoningAnswerSeparator() {
  using gufo::json::Value;
  using Initial = FakeBackend::InitialOutputState;
  // No reasoning, reasoning the model closed, and reasoning the prompt closed.
  for (const auto initial : {Initial::kContent, Initial::kReasoning,
                             Initial::kContentAfterReasoning})
    for (const bool stream : {false, true})
      for (const bool split : {false, true})
        for (const int mode : {0, 1, 2})
          for (const std::string separator :
               {"", "\n\n", "\r\n\r\n", " \t\n\n\f\v"})
            for (const bool truncated : {false, true}) {
              const std::string answer =
                  truncated   ? ""
                  : mode == 2 ? R"({"answer":9,"text":"\n\nliteral"})"
                              : "9\n\nNext paragraph.\n    Indented line.";
              const bool thinking = initial == Initial::kReasoning;
              const std::string raw =
                  (thinking ? "Check</think>" : "") + separator + answer;
              FakeBackend backend;
              backend.initial_output_state_override = initial;
              if (truncated)
                backend.finish_reason = FakeBackend::FinishReason::kLength;
              backend.tool_format =
                  gufo::sampling::JsonConstraint::ToolFormat::kQwen;
              if (split) {
                for (const char byte : raw)
                  backend.pieces.emplace_back(1, byte);
              } else {
                backend.pieces = {raw};
              }
              auto body = gufo::json::parse(R"({
            "model":"test-model","messages":[{"role":"user","content":"4+5?"}],
            "temperature":0})");
              body["stream"] = stream;
              body["reasoning_effort"] = thinking ? "low" : "none";
              if (mode == 1) {
                body["tools"] =
                    gufo::json::parse(R"([{"type":"function","function":{
              "name":"unused","parameters":{"type":"object","properties":{},
              "additionalProperties":false}}}])");
                body["tool_choice"] = "auto";
              } else if (mode == 2) {
                body["response_format"] = gufo::json::parse(R"({
              "type":"json_schema","json_schema":{"name":"answer","strict":true,
              "schema":{"type":"object","properties":{"answer":{"type":"integer"},
              "text":{"type":"string"}},
              "required":["answer","text"],"additionalProperties":false}}})");
              }
              const auto response =
                  gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
              Expect(response.status == 200,
                     "reasoning separator request succeeds");
              std::string content;
              if (stream) {
                response.streaming_body([&](std::string_view piece) {
                  const auto payload = piece.substr(piece.find("data: ") + 6);
                  if (!payload.starts_with("[DONE]")) {
                    const auto event = gufo::json::parse(payload);
                    for (const auto& choice : event.find("choices")->items())
                      if (const auto* delta = choice.find("delta"))
                        content += delta->member_str("content");
                  }
                  return true;
                });
              } else {
                const auto parsed = gufo::json::parse(response.body);
                content = parsed.find("choices")
                              ->items()[0]
                              .find("message")
                              ->member_str("content");
              }
              const auto expected =
                  initial == Initial::kContent ? separator + answer : answer;
              if (content != expected)
                std::cerr << "separator initial=" << static_cast<int>(initial)
                          << " stream=" << stream << " split=" << split
                          << " mode=" << mode << " truncated=" << truncated
                          << " content=" << Value(content).dump() << "\n";
              Expect(content == expected,
                     "only the reasoning separator is removed; answer "
                     "whitespace survives");
            }
}

// A template that ends in "<think></think>" leaves the separator to the model.
// It is framing before a call as before an answer; returned as content, the
// replayed turn would no longer render as the generated tokens.
void TestToolCallAfterPromptClosedReasoning() {
  using gufo::json::Value;
  const std::string call =
      "<tool_call>\n<function=read>\n<parameter=path>\n"
      "fixture.xml\n</parameter>\n</function>\n"
      "</tool_call>";
  for (const std::string separator : {"\n", "\n\n"})
    for (const bool stream : {false, true})
      for (const bool split : {false, true}) {
        auto body = gufo::json::parse(R"({
        "model":"test-model","reasoning_effort":"none",
        "messages":[{"role":"user","content":"Read fixture.xml."}],
        "tool_choice":"auto","tools":[{"type":"function","function":{
          "name":"read","parameters":{"type":"object",
          "properties":{"path":{"type":"string"}},"required":["path"]}}}]})");
        body["stream"] = stream;
        FakeBackend backend;
        backend.tool_format = gufo::sampling::JsonConstraint::ToolFormat::kQwen;
        backend.initial_output_state_override =
            FakeBackend::InitialOutputState::kContentAfterReasoning;
        const auto raw = separator + call;
        if (split) {
          for (const char byte : raw)
            backend.pieces.emplace_back(1, byte);
        } else {
          backend.pieces = {raw};
        }
        const auto response =
            gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
        std::string content;
        std::string arguments;
        std::size_t calls = 0;
        bool content_delta = false;
        const auto collect = [&](const Value& event) {
          for (const auto& choice : event.find("choices")->items()) {
            const auto* message = choice.find(stream ? "delta" : "message");
            const auto* text = message->find("content");
            if (text != nullptr && text->is_string()) {
              content += text->str();
              content_delta = content_delta || !text->str().empty();
            }
            if (const auto* found = message->find("tool_calls"))
              for (const auto& item : found->items()) {
                calls += !stream || !item.member_str("id").empty();
                if (const auto* function = item.find("function"))
                  arguments += function->member_str("arguments");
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
        Expect(response.status == 200 && calls == 1 && content.empty() &&
                   !content_delta &&
                   gufo::json::parse(arguments).member_str("path") ==
                       "fixture.xml",
               "the separator before a call after prompt-closed reasoning "
               "is not content");
      }
}

void TestConflictingReasoningControlsAreRejected() {
  FakeBackend backend;
  const auto response = gufo::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"hello"}],
        "reasoning_effort":"high",
        "chat_template_kwargs":{"enable_thinking":false}
      })"),
                                                       backend);
  Expect(response.status == 400, "Conflicting reasoning controls are rejected");
  Expect(response.body.find("invalid_reasoning") != std::string::npos,
         "Reasoning conflict has a stable error code");
  Expect(backend.chat_calls.load() == 0,
         "Invalid reasoning request never reaches generation");
}

void TestWrongModelIsRejected() {
  FakeBackend backend;
  const auto response = gufo::server::HandleOpenAiChat(Request(R"({
        "model":"wrong-model",
        "messages":[{"role":"user","content":"hello"}]
      })"),
                                                       backend);

  Expect(response.status == 404, "Unknown model is rejected");
  Expect(response.body.find("model_not_found") != std::string::npos,
         "Unknown model returns a stable error code");
  Expect(backend.chat_calls.load() == 0,
         "Rejected request never reaches the backend");
}

void TestServedModelNamesAreEchoed() {
  FakeBackend backend;
  backend.names = {"test-model", "additional"};
  backend.pieces = {"ok"};
  for (const std::string model : {"test-model", "additional"}) {
    for (const bool stream : {false, true}) {
      auto response = gufo::server::HandleOpenAiChat(
          Request(
              R"({"model":")" + model +
              R"(","messages":[{"role":"user","content":"hello"}],"stream":)" +
              (stream ? "true}" : "false}")),
          backend);
      Expect(response.status == 200, "Every served model name is accepted");
      std::string body = response.body;
      if (stream)
        response.streaming_body([&](std::string_view chunk) {
          body.append(chunk);
          return true;
        });
      Expect(body.find(R"("model":")" + model + R"(")") != std::string::npos,
             "The response names the model the request selected");
    }
  }
  backend.names = {"test-model"};
  const auto response = gufo::server::HandleOpenAiChat(
      Request(
          R"({"model":"additional","messages":[{"role":"user","content":"hi"}]})"),
      backend);
  Expect(response.status == 404 &&
             response.body.find("model_not_found") != std::string::npos,
         "A single served name accepts nothing else");
}

void TestClientIdentityReachesBackend() {
  FakeBackend backend;
  backend.pieces = {"ok"};
  for (const auto* header : {"pi-agent-2", "contains spaces", "rotated"}) {
    auto request = Request(
        R"({"model":"test-model","messages":[{"role":"user","content":"hello"}]})",
        {{"X-Client-ID", header}});
    request.client_id = "192.0.2.7";
    const auto response = gufo::server::HandleOpenAiChat(request, backend);
    Expect(response.status == 200 &&
               backend.last_request.client_id == request.client_id,
           "untrusted headers cannot change the transport identity");
  }
}

void TestStreamingOverloadIsRejectedBeforeHeaders() {
  FakeBackend backend;
  backend.reject_on_start = gufo::server::TextGenerationErrorCode::kQueueFull;
  const auto response = gufo::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"hello"}],
        "stream":true
      })"),
                                                       backend);

  Expect(response.status == 429,
         "streaming overload is rejected synchronously");
  Expect(!response.streaming_body,
         "overloaded stream does not commit successful SSE headers");
  Expect(response.body.find("queue_full") != std::string::npos,
         "overload response carries a stable retry code");
  bool retry_after = false;
  for (const auto& [name, value] : response.headers) {
    retry_after = retry_after || (name == "Retry-After" && value == "1");
  }
  Expect(retry_after, "retryable overload advertises Retry-After");
}

void TestInsufficientMemoryExplainsThePromptBudget() {
  FakeBackend backend;
  backend.reject_on_start =
      gufo::server::TextGenerationErrorCode::kInsufficientMemory;
  backend.reject_required_bytes = 4096;
  backend.reject_remaining_bytes = 512;
  const auto response = gufo::server::HandleOpenAiChat(Request(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"hello"}]
      })"),
                                                       backend);

  Expect(response.status == 503, "an unaffordable prompt is refused with 503");
  const auto body = gufo::json::parse(response.body);
  const auto* error = body.find("error");
  Expect(error != nullptr &&
             error->member_str("code") == "insufficient_memory" &&
             error->member_size("required_bytes") == 4096 &&
             error->member_size("remaining_bytes") == 512,
         "the error body names the budget shortfall");
  const auto* usage = body.find("usage");
  const auto* gufo = usage != nullptr ? usage->find("gufo") : nullptr;
  Expect(gufo != nullptr && gufo->member_str("code") == "insufficient_memory" &&
             gufo->member_size("required_bytes") == 4096 &&
             gufo->member_size("remaining_bytes") == 512,
         "usage.gufo repeats the machine-readable reason");
}

void TestImagePartsRetainOrderAndIdentity() {
  FakeBackend backend;
  backend.pieces = {"ok"};
  const auto response = gufo::server::HandleOpenAiChat(Request(R"({
    "model":"test-model",
    "stop":["END"],
    "messages":[{"role":"user","content":[
      {"type":"text","text":"left"},
      {"type":"image_url","image_url":{"url":"data:image/png;base64,AQID","detail":"auto"}},
      {"type":"text","text":"right"},
      {"type":"image_url","image_url":{"url":"data:image/jpeg;base64,BAUG"}}
    ]}]
  })"),
                                                       backend);
  Expect(response.status == 200, "image content parts reach the backend");
  Expect(backend.last_request.stop_sequences == std::vector<std::string>{"END"},
         "image requests preserve explicit stop sequences");
  const auto& message = backend.last_request.messages.front();
  Expect(message.content == "leftright" && message.images.size() == 2,
         "images do not become text placeholders before model preparation");
  Expect(message.images[0].offset == 4 && message.images[1].offset == 9,
         "image placement relative to text is preserved");
  Expect(*message.images[0].bytes == std::vector<std::uint8_t>({1, 2, 3}) &&
             *message.images[1].bytes == std::vector<std::uint8_t>({4, 5, 6}),
         "each image retains its own decoded transport bytes");
  for (
      const auto* body :
      {R"({"messages":[{"role":"assistant","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AQID"}}]}]})",
       R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AQID","detail":"ultra"}}]}]})",
       R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AQID","detail":1}}]}]})",
       R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"file:///tmp/image.png"}}]}]})"}) {
    Expect(gufo::server::HandleOpenAiChat(Request(body), backend).status == 400,
           "unsupported image role, policy and URL are rejected");
  }
  // Codex sends "high" from view_image. Only low changes the resolution.
  using Detail = gufo::tokenization::ChatMessage::ImageDetail;
  for (const std::string detail : {"auto", "low", "high", "original"}) {
    const auto accepted = gufo::server::HandleOpenAiChat(
        Request(
            R"({"model":"test-model","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AQID","detail":")" +
            detail + R"("}}]}]})"),
        backend);
    const auto& images = backend.last_request.messages.front().images;
    Expect(accepted.status == 200 && images.size() == 1 &&
               images[0].detail ==
                   (detail == "low" ? Detail::kLow : Detail::kAuto),
           "standard image detail values are accepted, and only low bounds "
           "the resolution");
  }
}

void TestTextOnlyBackendRefusesImagesBeforeReading() {
  FakeBackend backend;
  backend.image_support = false;
  // An unresolvable HTTPS host would fail differently if it were fetched, and
  // a data URL would fail differently if it were decoded.
  for (const auto* url : {"https://image-fetch-must-not-happen.invalid/x.png",
                          "data:image/png;base64,!!!not-base64!!!"}) {
    const auto body =
        std::string(R"({"model":"test-model","messages":[{"role":"user",)"
                    R"("content":[{"type":"image_url","image_url":{"url":")") +
        url + R"("}}]}]})";
    const auto response =
        gufo::server::HandleOpenAiChat(Request(body), backend);
    Expect(response.status == 400 &&
               response.body.find("does not support image input") !=
                   std::string::npos,
           "a text-only model refuses images before reading them");
  }
}

void TestImageCountAndByteBudget() {
  const auto message = gufo::json::parse(R"({"role":"user","content":[
    {"type":"image_url","image_url":{"url":"data:image/png;base64,AQID"}}]})");
  for (const unsigned count : {17u, 257u}) {
    for (const bool split : {false, true}) {
      FakeBackend backend;
      auto body = gufo::json::Value::object();
      body["model"] = "test-model";
      body["messages"] = gufo::json::Value::array();
      if (split) {
        for (unsigned i = 0; i < count; ++i)
          body["messages"].push_back(message);
      } else {
        auto combined = message;
        for (unsigned i = 1; i < count; ++i)
          combined["content"].push_back(message.find("content")->items()[0]);
        body["messages"].push_back(std::move(combined));
      }
      const auto response =
          gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
      std::size_t observed = 0;
      for (const auto& parsed : backend.last_request.messages)
        observed += parsed.images.size();
      Expect(response.status == 200 && observed == count,
             "all image parts reach the model within the byte budget");
    }
  }
  const auto response_message = gufo::json::parse(R"({
    "role":"user","content":[{"type":"input_image",
    "image_url":"data:image/png;base64,AQID"}]})");
  gufo::core::ImageReadBudget budget;
  budget.remaining_bytes = 17 * 3;
  std::string error;
  for (unsigned i = 0; i < 17; ++i) {
    gufo::tokenization::ChatMessage parsed;
    Expect(gufo::server::ParseOpenAiResponseMessage(response_message, &parsed,
                                                    budget, &error) &&
               parsed.images.size() == 1,
           "Responses accepts more than sixteen images across messages");
  }
  gufo::tokenization::ChatMessage parsed;
  Expect(!gufo::server::ParseOpenAiResponseMessage(response_message, &parsed,
                                                   budget, &error) &&
             error.find("byte") != std::string::npos,
         "aggregate byte protection still covers every message");
}

void TestRequestImageBudget() {
  Expect(gufo::server::RequestImageBudgetBytes(std::size_t{8} << 20) ==
                 gufo::core::kMaxEncodedImageBytes &&
             gufo::server::RequestImageBudgetBytes(std::size_t{128} << 20) ==
                 std::size_t{96} << 20,
         "requests read 3/4 of the body limit as images, at least 20 MiB");
  const std::string body =
      R"({"model":"test-model","messages":[{"role":"user","content":[)"
      R"({"type":"image_url","image_url":{"url":"data:image/png;base64,AQID"}},)"
      R"({"type":"image_url","image_url":{"url":"data:image/png;base64,BAUG"}}]}]})";
  for (const std::size_t budget : {5U, 6U}) {
    FakeBackend backend;
    auto request = Request(body);
    request.image_budget_bytes = budget;
    const auto response = gufo::server::HandleOpenAiChat(request, backend);
    Expect(budget == 6 ? response.status == 200
                       : response.status == 400 &&
                             response.body.find("image byte budget") !=
                                 std::string::npos,
           "a request's images share its image byte budget");
  }
}

void TestToolImagesRetainOrderAndIdentity() {
  using gufo::json::parse;
  using gufo::tokenization::ChatRole;
  FakeBackend backend;
  backend.pieces = {"ok"};
  const auto response = gufo::server::HandleOpenAiChat(Request(R"({
    "model":"test-model",
    "messages":[{"role":"tool","tool_call_id":"call_picture","content":[
      {"type":"text","text":"left "},
      {"type":"image_url","image_url":{"url":"data:image/png;base64,AQID"}},
      {"type":"text","text":" right"},
      {"type":"image_url","image_url":{"url":"data:image/png;base64,BAUG"}}
    ]}]
  })"),
                                                       backend);
  Expect(response.status == 200, "Chat tool images reach the backend");
  const auto& chat = backend.last_request.messages.front();
  Expect(chat.role == ChatRole::kTool && chat.tool_call_id == "call_picture" &&
             chat.content == "left  right" && chat.images.size() == 2 &&
             chat.images[0].offset == 5 && chat.images[1].offset == 11,
         "Chat images stay attached to the tool result at their text offsets");
  {
    using Detail = gufo::tokenization::ChatMessage::ImageDetail;
    const auto detailed = gufo::server::HandleOpenAiChat(Request(R"({
      "model":"test-model",
      "messages":[{"role":"tool","tool_call_id":"call_picture","content":[
        {"type":"image_url","image_url":{"url":"data:image/png;base64,AQID","detail":"low"}}
      ]}]
    })"),
                                                         backend);
    Expect(detailed.status == 200 &&
               backend.last_request.messages.front().images.size() == 1 &&
               backend.last_request.messages.front().images[0].detail ==
                   Detail::kLow,
           "tool images carry their requested detail");
    auto item =
        parse(R"({"type":"function_call_output","call_id":"call_picture",
      "output":[{"type":"input_image","detail":"low",
                 "image_url":"data:image/png;base64,AQID"}]})");
    gufo::core::ImageReadBudget budget;
    gufo::tokenization::ChatMessage message;
    std::string error;
    Expect(gufo::server::ParseOpenAiResponseMessage(item, &message, budget,
                                                    &error) &&
               message.images.size() == 1 &&
               message.images[0].detail == Detail::kLow,
           "Responses input_image.detail reaches the image part: " + error);
  }

  for (const auto* kind : {"function_call_output", "custom_tool_call_output"}) {
    for (const bool text : {false, true}) {
      auto item = parse(R"({"call_id":"call_picture","output":[
        {"type":"input_image","image_url":"data:image/png;base64,AQID"}
      ]})");
      item["type"] = kind;
      if (text)
        item["output"] = parse(R"([
          {"type":"input_text","text":"left "},
          {"type":"input_image","image_url":"data:image/png;base64,AQID"},
          {"type":"input_text","text":" right"}
        ])");
      gufo::core::ImageReadBudget budget;
      budget.remaining_bytes = 3;
      gufo::tokenization::ChatMessage message;
      std::string error;
      Expect(gufo::server::ParseOpenAiResponseMessage(item, &message, budget,
                                                      &error),
             "Responses accepts image-bearing tool outputs: " + error);
      Expect(
          message.role == ChatRole::kTool &&
              message.tool_call_id == "call_picture" &&
              message.content == (text ? "left  right" : "") &&
              message.images.size() == 1 &&
              message.images[0].offset == (text ? 5 : 0) &&
              *message.images[0].bytes == std::vector<std::uint8_t>({1, 2, 3}),
          "Responses retains call association, image bytes and order");
      gufo::tokenization::ChatMessage overflow;
      Expect(!gufo::server::ParseOpenAiResponseMessage(item, &overflow, budget,
                                                       &error),
             "tool output images consume the shared request byte budget");
    }
    auto literal = parse(R"({"call_id":"literal",
      "output":"data:image/png;base64,AQID"})");
    literal["type"] = kind;
    gufo::core::ImageReadBudget budget;
    budget.remaining_bytes = 0;
    gufo::tokenization::ChatMessage message;
    std::string error;
    Expect(gufo::server::ParseOpenAiResponseMessage(literal, &message, budget,
                                                    &error) &&
               message.images.empty() &&
               message.content == "data:image/png;base64,AQID",
           "string tool output stays literal text even when it spells an image "
           "URL");
  }
  for (const auto* role : {"assistant", "system", "developer"}) {
    auto message = parse(R"({"content":[
      {"type":"image_url","image_url":{"url":"data:image/png;base64,AQID"}}
    ]})");
    message["role"] = role;
    auto body = gufo::json::Value::object();
    body["model"] = "test-model";
    body["messages"] = gufo::json::Value::array();
    body["messages"].push_back(std::move(message));
    Expect(
        gufo::server::HandleOpenAiChat(Request(body.dump()), backend).status ==
            400,
        "images remain rejected on non-observation roles");
  }
  for (const auto* image :
       {R"({"url":17})",
        R"({"url":"data:image/png;base64,AQID","detail":"ultra"})",
        R"({"url":"file:///tmp/image.png"})",
        R"({"url":"data:image/png;base64,A==="})"}) {
    auto part = parse(R"({"type":"image_url"})");
    part["image_url"] = parse(image);
    auto message = parse(R"({"role":"tool","content":[]})");
    message["content"].push_back(std::move(part));
    auto body = parse(R"({"messages":[]})");
    body["model"] = "test-model";
    body["messages"].push_back(std::move(message));
    Expect(
        gufo::server::HandleOpenAiChat(Request(body.dump()), backend).status ==
            400,
        "tool images preserve URL, encoding and resolution validation");
  }
}

void TestStopSequencesAndDefaultFields() {
  using gufo::json::Value;
  const auto base = gufo::json::parse(
      R"({"model":"test-model","messages":[{"role":"user","content":"hello"}]})");
  for (const auto& [field, value, message] :
       {std::tuple{"model", "5", "'model' must be a string"},
        std::tuple{"reasoning_effort", "\"bogus\"",
                   "reasoning_effort must be none, minimal"}}) {
    auto invalid = base;
    invalid[field] = gufo::json::parse(value);
    FakeBackend backend;
    const auto response =
        gufo::server::HandleOpenAiChat(Request(invalid.dump()), backend);
    Expect(response.status == 400 &&
               response.body.find(message) != std::string::npos,
           "validation errors describe the accepted values");
  }
  for (const auto* stop : {"null", "[]", "\"END\"", "[\"END\",\"終\"]"}) {
    auto body = base;
    body["stop"] = gufo::json::parse(stop);
    FakeBackend backend;
    backend.pieces = {"hello"};
    const auto response =
        gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(response.status == 200, "supported stop forms are accepted");
    const auto& expected = body["stop"];
    const std::size_t count = expected.is_null()     ? 0
                              : expected.is_string() ? 1
                                                     : expected.items().size();
    Expect(backend.last_request.stop_sequences.size() == count,
           "stop sequences reach the backend");
    if (count)
      Expect(backend.last_request.stop_sequences.front() == "END",
             "stop string bytes are preserved");
  }
  for (const bool stream : {false, true}) {
    for (const auto* stop :
         {"true", "123", "{}", "\"\"", "[\"\"]", "[\"END\",null]",
          "[\"1\",\"2\",\"3\",\"4\",\"5\"]"}) {
      auto body = base;
      body["stream"] = stream;
      body["stop"] = gufo::json::parse(stop);
      FakeBackend backend;
      const auto response =
          gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
      Expect(response.status == 400 && backend.chat_calls == 0 &&
                 !response.streaming_body,
             "invalid stops fail before generation or streaming headers");
    }
  }
  auto body = base;
  body["stop"] = std::string(4097, 's');
  FakeBackend backend;
  Expect(gufo::server::HandleOpenAiChat(Request(body.dump()), backend).status ==
             400,
         "oversized stop sequences are bounded");
  backend.defaults.max_tokens = 37;
  backend.defaults.sampling.temperature = 0.7F;
  backend.defaults.sampling.top_p = 0.9F;
  backend.defaults.sampling.seed = 123;
  backend.defaults.sampling.frequency_penalty = 0.5F;
  backend.defaults.sampling.presence_penalty = 0.3F;
  body = base;
  for (const auto* field :
       {"tools", "tool_choice", "stream", "stream_options", "n", "max_tokens",
        "max_completion_tokens", "logprobs", "top_logprobs", "response_format",
        "modalities", "audio", "temperature", "top_p", "seed", "logit_bias",
        "frequency_penalty", "presence_penalty", "reasoning_effort"})
    body[field] = Value();
  Expect(gufo::server::HandleOpenAiChat(Request(body.dump()), backend).status ==
             200,
         "nullable API defaults do not enable unsupported features");
  Expect(backend.last_max_tokens == backend.defaults.max_tokens,
         "null token limits retain the configured default");
  Expect(backend.last_sampling.temperature ==
                 backend.defaults.sampling.temperature &&
             backend.last_sampling.top_p == backend.defaults.sampling.top_p &&
             backend.last_sampling.seed == backend.defaults.sampling.seed &&
             backend.last_sampling.frequency_penalty ==
                 backend.defaults.sampling.frequency_penalty &&
             backend.last_sampling.presence_penalty ==
                 backend.defaults.sampling.presence_penalty,
         "null sampling fields retain server defaults");
  for (const std::string field : {"max_tokens", "max_completion_tokens"}) {
    auto invalid = base;
    invalid[field] = 0;
    const auto response =
        gufo::server::HandleOpenAiChat(Request(invalid.dump()), backend);
    Expect(
        response.status == 400 &&
            response.body.find("'" + field + "' must be a positive integer") !=
                std::string::npos,
        "an invalid token limit names the field that carried it");
  }
  body["logprobs"] = false;
  body["logit_bias"] = Value::object();
  body["response_format"] = gufo::json::parse(R"({"type":"text"})");
  body["modalities"] = gufo::json::parse(R"(["text"])");
  Expect(gufo::server::HandleOpenAiChat(Request(body.dump()), backend).status ==
             200,
         "explicit text-only and disabled logprobs defaults work");
  for (const auto* request :
       {R"({"logprobs":1})", R"({"top_logprobs":3})",
        R"({"modalities":["text","audio"]})", R"({"audio":{}})",
        R"({"response_format":{"type":"text","unexpected":true}})"}) {
    auto invalid = base;
    const auto fields = gufo::json::parse(request);
    for (const auto& [key, value] : fields.members())
      invalid[key] = value;
    const auto before = backend.chat_calls.load();
    Expect(gufo::server::HandleOpenAiChat(Request(invalid.dump()), backend)
                       .status == 400 &&
               backend.chat_calls == before,
           "actual unsupported feature requests remain explicit errors");
  }
}

void TestStructuredResponseFormat() {
  FakeBackend backend;
  backend.reasoning_defaults_value.enabled = true;
  auto body = gufo::json::parse(
      R"({"model":"test-model", "messages":[{"role":"user","content":"Return a value"}]})");
  for (
      const char* format :
      {R"({"type":"json_object"})",
       R"({"type":"json_schema","json_schema":{"name":"Reply","strict":true,"schema":{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}}})",
       // The Vercel AI SDK always declares the dialect (#1057).
       R"({"type":"json_schema","json_schema":{"name":"Reply","strict":true,"schema":{"$schema":"https://json-schema.org/draft/2020-12/schema","type":"object","properties":{"ok":{"type":"boolean","default":false}},"required":["ok"],"additionalProperties":false}}})"}) {
    body["response_format"] = gufo::json::parse(format);
    const auto response =
        gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(response.status == 200 && backend.last_request.response_format,
           "compiled format reaches backend");
    Expect(backend.last_request.reasoning.enabled == true,
           "structured output retains the model reasoning default");
    for (
        const char* incompatible :
        {R"({"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}]})"}) {
      auto request = body;
      const auto fields = gufo::json::parse(incompatible);
      for (const auto& [key, value] : fields.members())
        request[key] = value;
      const auto accepted =
          gufo::server::HandleOpenAiChat(Request(request.dump()), backend);
      Expect(accepted.status == 200 && backend.last_request.tools.size() == 1,
             "structured requests keep their active tools");
    }
  }
  body["response_format"]["json_schema"]["description"] =
      "Use the requested labels.";
  Expect(gufo::server::HandleOpenAiChat(Request(body.dump()), backend).status ==
                 200 &&
             backend.last_request.response_format_description ==
                 "Use the requested labels.",
         "format description reaches the model request");
  const std::string literal =
      R"({"text":"<think>literal</think> <tool_call>literal</tool_call> ┌"})";
  backend.pieces = {literal.substr(0, literal.size() - 4),
                    literal.substr(literal.size() - 4, 1),
                    literal.substr(literal.size() - 3)};
  body["response_format"] = gufo::json::parse(R"({"type":"json_object"})");
  body["reasoning_effort"] = "none";
  const auto buffered =
      gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
  Expect(gufo::json::parse(buffered.body)
                 .find("choices")
                 ->items()[0]
                 .find("message")
                 ->member_str("content") == literal,
         "JSON strings do not activate output protocol markers");
  body["stream"] = true;
  const auto streamed =
      gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
  std::string content;
  streamed.streaming_body([&](std::string_view chunk) {
    if (chunk == "data: [DONE]\n\n")
      return true;
    const auto event = gufo::json::parse(chunk.substr(6));
    for (const auto& choice : event.find("choices")->items()) {
      const auto* delta = choice.find("delta");
      if (delta) {
        Expect(!delta->contains("reasoning_content") &&
                   !delta->contains("tool_calls"),
               "JSON literals remain ordinary content in SSE");
        content += delta->member_str("content");
      }
    }
    return true;
  });
  Expect(content == literal,
         "streaming retains JSON bytes and UTF-8 boundaries");
  for (const bool stream : {false, true}) {
    body["stream"] = stream;
    body["reasoning_effort"] = "high";
    backend.pieces = {"Consider <tool_call> as text.", "</thi", "nk>", literal};
    const auto reply =
        gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(reply.status == 200, "thinking and structured output coexist");
    std::string answer, reasoning;
    if (stream) {
      reply.streaming_body([&](std::string_view chunk) {
        if (chunk == "data: [DONE]\n\n")
          return true;
        const auto event = gufo::json::parse(chunk.substr(6));
        for (const auto& choice : event.find("choices")->items()) {
          if (const auto* delta = choice.find("delta")) {
            answer += delta->member_str("content");
            reasoning += delta->member_str("reasoning_content");
          }
        }
        return true;
      });
    } else {
      const auto response = gufo::json::parse(reply.body);
      const auto* message =
          response.find("choices")->items()[0].find("message");
      answer = message->member_str("content");
      reasoning = message->member_str("reasoning_content");
    }
    Expect(answer == literal && reasoning == "Consider <tool_call> as text.",
           "only the reasoning delimiter changes structured-output phase");
  }
  // #580: as in llama.cpp, response schemas that omit additionalProperties
  // are admitted and keep declared objects closed; additionalProperties true
  // or a schema admits extra keys. Strict tool parameters keep requiring
  // explicitly closed objects.
  {
    auto open = gufo::json::parse(
        R"({"model":"test-model","messages":[{"role":"user","content":"Who?"}],
            "response_format":{"type":"json_schema","json_schema":{
              "name":"person","strict":true,"schema":{"type":"object",
              "properties":{"name":{"type":"string"},
                "born":{"type":"integer","description":"birth year"}},
              "required":["name","born"]}}}})");
    for (const bool stream : {false, true}) {
      open["stream"] = stream;
      const auto response =
          gufo::server::HandleOpenAiChat(Request(open.dump()), backend);
      Expect(response.status == 200 && backend.last_request.response_format,
             "response schemas without additionalProperties are admitted");
      Expect(
          Accepts(*backend.last_request.response_format,
                  R"({"name":"Nostradamus","born":1503})") &&
              !Accepts(*backend.last_request.response_format,
                       R"({"name":"Nostradamus","born":1503,"note":"seer"})") &&
              !Accepts(*backend.last_request.response_format,
                       R"({"name":"Nostradamus"})"),
          "omitted additionalProperties keeps declared objects closed");
    }
    open["stream"] = false;
    open["tools"] = gufo::json::parse(
        R"([{"type":"function","function":{"name":"f","strict":true,
            "parameters":{"type":"object","properties":{"x":{"type":"string"}},
            "required":["x"]}}}])");
    const auto calls = backend.chat_calls.load();
    const auto rejected =
        gufo::server::HandleOpenAiChat(Request(open.dump()), backend);
    Expect(rejected.status == 400 && backend.chat_calls == calls &&
               rejected.body.find("invalid_tools") != std::string::npos,
           "strict tools still require closed parameter objects");
    gufo::server::ChatRequest responses;
    Expect(!gufo::server::ParseOpenAiResponseControls(
               gufo::json::parse(R"({"text":{"format":{"type":"json_schema",
                 "name":"person","strict":true,"schema":{"type":"object",
                 "properties":{"name":{"type":"string"}},"required":["name"],
                 "additionalProperties":{"type":"integer"}}}}})"),
               &responses) &&
               responses.response_format &&
               Accepts(*responses.response_format, R"({"name":"a","b":1})") &&
               !Accepts(*responses.response_format, R"({"name":"a","b":"1"})"),
           "Responses text.format admits typed additional properties");
  }
  body["stop"] = "END";
  Expect(gufo::server::HandleOpenAiChat(Request(body.dump()), backend).status ==
             200,
         "structured requests accept explicit stops");
  body = gufo::json::parse(
      R"({"model":"test-model","messages":[{"role":"user","content":"value"}]})");
  for (
      const char* invalid :
      {R"({"type":"unknown"})",
       R"({"type":"json_schema","json_schema":{"name":"bad name","schema":{}}})",
       R"({"type":"json_schema","json_schema":{"name":"Reply","strict":1,"schema":{}}})",
       R"({"type":"json_schema","json_schema":{"name":"Reply","schema":{"type":"object","properties":{},"additionalProperties":false,"not":{}}}})"}) {
    body["response_format"] = gufo::json::parse(invalid);
    body["stream"] = true;
    const auto calls = backend.chat_calls.load();
    const auto rejected =
        gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(
        rejected.status == 400 && !rejected.streaming_body &&
            backend.chat_calls == calls &&
            rejected.body.find("invalid_response_format") != std::string::npos,
        "invalid schema fails before stream headers or admission");
  }
}

void TestExplicitStopOutputFraming() {
  using Finish = gufo::server::TextGenerationBackend::FinishReason;
  for (const bool stream : {false, true}) {
    for (const bool thinking : {false, true}) {
      FakeBackend backend;
      // The scheduler already removed the stop marker. Test protocol framing
      // independently, including a required tool interrupted before its call.
      backend.pieces = {"safe"};
      backend.finish_reason = Finish::kStopSequence;
      backend.stop_sequence = "END";
      auto body = gufo::json::parse(
          R"({"model":"test-model","messages":[{"role":"user","content":"hello"}],
              "tools":[{"type":"function","function":{"name":"f","parameters":{}}}],
              "tool_choice":"required","stop":"END"})");
      body["stream"] = stream;
      body["chat_template_kwargs"] = gufo::json::Value::object();
      body["chat_template_kwargs"]["enable_thinking"] = thinking;
      const auto response =
          gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
      Expect(response.status == 200, "explicit stop completes successfully");
      std::string output = response.body;
      if (response.streaming_body)
        response.streaming_body([&](std::string_view piece) {
          output += piece;
          return true;
        });
      Expect(output.find("\"finish_reason\":\"stop\"") != std::string::npos &&
                 output.find("tool_choice_unsatisfied") == std::string::npos &&
                 output.find("END") == std::string::npos,
             "explicit stop wins over required tools and hides its marker");
      Expect(
          output.find(thinking ? "\"reasoning_content\":\"safe\""
                               : "\"content\":\"safe\"") != std::string::npos,
          "stopped text retains reasoning/content framing");
    }
  }
}

void TestStructuredToolTruncation() {
  const std::string call =
      R"(<tool_call>{"name":"f","arguments":{}}</tool_call>)";
  for (const bool stream : {false, true}) {
    for (std::size_t length = 0; length <= call.size(); ++length) {
      FakeBackend backend;
      backend.pieces = {call.substr(0, length)};
      backend.finish_reason =
          gufo::server::TextGenerationBackend::FinishReason::kLength;
      auto body = gufo::json::parse(R"({
        "model":"test-model","messages":[{"role":"user","content":"call f"}],
        "response_format":{"type":"json_object"},"reasoning_effort":"none",
        "tool_choice":"required",
        "tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}]
      })");
      body["stream"] = stream;
      const auto response =
          gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
      Expect(response.status == 200,
             "truncated constrained tool is a length result");
      if (stream) {
        std::string output;
        response.streaming_body([&](std::string_view chunk) {
          output += chunk;
          return true;
        });
        Expect(
            output.find("\"finish_reason\":\"length\"") != std::string::npos &&
                output.find("\"error\"") == std::string::npos &&
                output.find("<tool") == std::string::npos,
            "partial tool delimiters are not exposed as structured content");
      } else {
        const auto output = gufo::json::parse(response.body);
        const auto& choice = output.find("choices")->items()[0];
        Expect(choice.member_str("finish_reason") == "length" &&
                   choice.find("message")->member_str("content").empty() &&
                   choice.find("message")->contains("tool_calls") ==
                       (length == call.size()),
               "buffered truncated tools retain the length contract");
      }
    }
  }
}

void TestStrictToolSchema() {
  auto body = gufo::json::parse(R"({
    "model":"test-model","messages":[{"role":"user","content":"call f"}],
    "reasoning_effort":"none","parallel_tool_calls":false,
    "tools":[{"type":"function","function":{"name":"f","strict":true,
      "parameters":{"type":"object","properties":{"text":{"type":"string"}},
        "required":["text"],"additionalProperties":false}}}]
  })");
  const std::string call =
      R"(<tool_call>{"name":"f","arguments":{"text":"<think>x</think></tool_call>"}}</tool_call>)";
  for (const bool stream : {false, true}) {
    FakeBackend backend;
    backend.pieces = {"Calling f. "};
    for (char byte : call)
      backend.pieces.emplace_back(1, byte);
    backend.pieces.emplace_back(" After f.");
    body["stream"] = stream;
    body["tool_choice"] =
        gufo::json::parse(R"({"type":"function","function":{"name":"f"}})");
    const auto response =
        gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
    std::string output = response.body;
    std::string content;
    const auto collect = [&](const gufo::json::Value& event) {
      for (const auto& choice : event.find("choices")->items()) {
        const auto* message = choice.find(stream ? "delta" : "message");
        if (message)
          content += message->member_str("content");
      }
    };
    if (response.streaming_body)
      response.streaming_body([&](std::string_view chunk) {
        output += chunk;
        if (chunk != "data: [DONE]\n\n")
          collect(gufo::json::parse(chunk.substr(6)));
        return true;
      });
    else
      collect(gufo::json::parse(response.body));
    Expect(response.status == 200 && backend.last_request.constrained_tools &&
               !backend.last_request.response_format &&
               !backend.last_request.parallel_tool_calls &&
               backend.last_request.tool_choice ==
                   gufo::server::ChatRequest::ToolChoice::kRequired,
           "strict tool schemas and forced choice reach the runner "
           "independently of response_format");
    Expect(
        output.find("\"finish_reason\":\"tool_calls\"") != std::string::npos &&
            content == "Calling f.  After f." &&
            output.find("<think>x</think></tool_call>") != std::string::npos &&
            output.find("reasoning_content") == std::string::npos,
        "strict tool payload markers remain argument data in buffered and "
        "streaming responses");
  }
  body["tool_choice"] = "auto";
  body["parallel_tool_calls"] = true;
  for (const bool stream : {false, true}) {
    FakeBackend backend;
    const auto raw = " Before " + call + " between " + call + " after <";
    for (char byte : raw)
      backend.pieces.emplace_back(1, byte);
    body["stream"] = stream;
    const auto response =
        gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
    std::string content;
    if (stream) {
      response.streaming_body([&](std::string_view chunk) {
        if (chunk == "data: [DONE]\n\n")
          return true;
        const auto event = gufo::json::parse(chunk.substr(6));
        for (const auto& choice : event.find("choices")->items())
          if (const auto* delta = choice.find("delta"))
            content += delta->member_str("content");
        return true;
      });
    } else {
      content = gufo::json::parse(response.body)
                    .find("choices")
                    ->items()[0]
                    .find("message")
                    ->member_str("content");
    }
    Expect(content == " Before  between  after <",
           "parallel strict calls preserve surrounding prose and whitespace");
  }
  body["parallel_tool_calls"] = false;
  for (
      const char* invalid :
      {R"({"tool_choice":{"type":"function","function":{"name":"absent"}}})",
       R"({"parallel_tool_calls":"false"})",
       R"({"tools":[{"type":"function","function":{"name":"bad<name","parameters":{}}}]})",
       R"({"tools":[{"type":"function","function":{"name":"f"}},{"type":"function","function":{"name":"f"}}]})",
       R"({"tools":[{"type":"function","function":{"name":"bad","strict":true,"parameters":{"type":"object"}}}]})"}) {
    FakeBackend backend;
    auto request = body;
    const auto fields = gufo::json::parse(invalid);
    for (const auto& [key, value] : fields.members())
      request[key] = value;
    Expect(gufo::server::HandleOpenAiChat(Request(request.dump()), backend)
                       .status == 400 &&
               backend.chat_calls == 0,
           "invalid tool constraints fail before generation");
  }
  body["tool_choice"] = "auto";
  for (const bool stream : {false, true}) {
    FakeBackend prose;
    prose.pieces = {"A literal ", "<"};
    body["stream"] = stream;
    const auto response =
        gufo::server::HandleOpenAiChat(Request(body.dump()), prose);
    std::string content;
    if (response.streaming_body)
      response.streaming_body([&](std::string_view chunk) {
        if (chunk == "data: [DONE]\n\n")
          return true;
        const auto event = gufo::json::parse(chunk.substr(6));
        for (const auto& choice : event.find("choices")->items())
          if (const auto* delta = choice.find("delta"))
            content += delta->member_str("content");
        return true;
      });
    else
      content = gufo::json::parse(response.body)
                    .find("choices")
                    ->items()[0]
                    .find("message")
                    ->member_str("content");
    Expect(
        response.status == 200 && content == "A literal <",
        "automatic strict tools preserve ordinary text ending with a partial "
        "marker");
  }
  for (std::size_t length = 1; length < call.size(); ++length) {
    FakeBackend backend;
    backend.pieces = {"Calling f. ", call.substr(0, length)};
    backend.finish_reason =
        gufo::server::TextGenerationBackend::FinishReason::kLength;
    body["stream"] = false;
    const auto response =
        gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(response.status == 200 &&
               response.body.find("\"finish_reason\":\"length\"") !=
                   std::string::npos &&
               response.body.find("\"tool_calls\"") == std::string::npos,
           "incomplete strict calls never become API tool calls");
  }
  FakeBackend no_arguments;
  no_arguments.pieces = {
      R"(<tool_call>{"name":"f","arguments":{}}</tool_call>)"};
  body["tools"] = gufo::json::parse(
      R"([{"type":"function","function":{"name":"f","strict":true}}])");
  const auto response =
      gufo::server::HandleOpenAiChat(Request(body.dump()), no_arguments);
  Expect(response.status == 200 && no_arguments.last_request.constrained_tools,
         "omitted parameters define a strict function without arguments");
  body["tools"] = gufo::json::parse(
      R"([{"type":"function","function":{"name":"f","parameters":{"type":"object"},"strict":false}}])");
  body["parallel_tool_calls"] = false;
  FakeBackend non_strict;
  non_strict.pieces = no_arguments.pieces;
  Expect(
      gufo::server::HandleOpenAiChat(Request(body.dump()), non_strict).status ==
              200 &&
          non_strict.last_request.constrained_tools,
      "parallel_tool_calls false also constrains non-strict tools");
}

void TestStopInsideToolArguments() {
  using Finish = gufo::server::TextGenerationBackend::FinishReason;
  for (const bool stream : {false, true}) {
    for (const bool thinking : {false, true}) {
      for (const bool deepseek : {false, true}) {
        // A native dialect streams partial arguments as they arrive
        // (TestIncrementalToolArguments); this covers what a stop withholds
        // from buffered native and from JSON-fallback output.
        if (deepseek && stream)
          continue;
        for (const bool earlier_call : {false, true}) {
          FakeBackend backend;
          backend.Use(deepseek ? Dialect::kDeepSeek : Dialect::kJson);
          backend.finish_reason = Finish::kStopSequence;
          backend.stop_sequence = "STOP";
          // DeepSeek calls share one block: an earlier call is a complete
          // invocation before the unfinished one.
          const std::string earlier =
              deepseek ? "<｜DSML｜ invoke name=\"f\"></｜DSML｜ invoke>"
                       : "<tool_call><function=f></function></tool_call>";
          const std::string raw =
              deepseek ? "<｜DSML｜ calls>" + (earlier_call ? earlier : "") +
                             "<｜DSML｜ invoke name=\"f\">"
                             "<｜DSML｜ parameter name=\"text\" "
                             "string=\"true\">partial-"
                       : (earlier_call ? earlier : "") +
                             "<tool_call><function=f><parameter=text>partial-";
          backend.pieces = {"safe"};
          // Constrained reasoning must close before a tool can start.
          if (thinking)
            backend.pieces.emplace_back("</think>");
          // Exercise splits inside XML delimiters and multibyte DSML tags.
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
              gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
          Expect(response.status == 200,
                 "a stop inside a tool argument succeeds");
          std::string output = response.body;
          if (response.streaming_body)
            response.streaming_body([&](std::string_view piece) {
              output += piece;
              return true;
            });
          Expect(output.find("partial-") == std::string::npos &&
                     output.find("<tool_call>") == std::string::npos &&
                     output.find("DSML") == std::string::npos,
                 "unfinished tool markup is never emitted as ordinary content");
          Expect((output.find("\"tool_calls\":") != std::string::npos) ==
                     earlier_call,
                 "only calls completed before the stop can be emitted");
          Expect(
              output.find("\"finish_reason\":\"stop\"") != std::string::npos &&
                  output.find(thinking ? "\"reasoning_content\":\"safe\""
                                       : "\"content\":\"safe\"") !=
                      std::string::npos,
              "preceding text and reasoning survive interrupted calls");
        }
      }
    }
  }
}

void TestNativeToolImplicitReasoningEnd() {
  using Format = Dialect;
  using Finish = gufo::server::TextGenerationBackend::FinishReason;
  for (const auto format : {Format::kQwen, Format::kDeepSeek}) {
    const bool qwen = format == Format::kQwen;
    const std::string call =
        qwen ? "<tool_call>\n<function=read>\n<parameter=path>\nfile.txt\n"
               "</parameter>\n</function>\n</tool_call>"
             : "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read\">\n"
               "<｜DSML｜ parameter name=\"path\" string=\"true\">file.txt"
               "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    for (const bool responses : {false, true})
      for (const bool stream : {false, true})
        for (const bool quoted : {false, true})
          for (const bool interrupted : {false, true}) {
            const std::string thought = quoted ? "Example:\n```xml\n" + call +
                                                     "\n```\nRead the file.\n\n"
                                               : "Read the file.\n\n";
            const std::string text =
                thought + (quoted ? "</think>" : "") +
                (interrupted ? call.substr(0, call.find("file.txt") + 4)
                             : call);
            // llama.cpp treats the two newlines before a DeepSeek call as
            // TC_SEPARATOR, including when the model omitted </think>.
            const std::string expected_thought =
                qwen || quoted ? thought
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
            backend.finish_reason =
                interrupted ? Finish::kLength : Finish::kStop;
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
              Expect(!gufo::server::ParseOpenAiResponseControls(body, &chat),
                     "implicit tool fixture has valid Responses controls");
              response = gufo::server::CreateOpenAiResponse(
                  Request(body.dump()), backend, chat, 512, {}, stream);
            } else {
              response =
                  gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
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
}

// MiMo's grammar ends reasoning at its compact header <tool_call><function=,
// and the model calls tools from inside the thought without </think>, as
// vLLM's and SGLang's Qwen3 reasoning parsers allow. The response parsers end
// reasoning at the same header; Qwen's own grammar never ends it there, so a
// compact call in a Qwen thought stays reasoning.
void TestQwenCompactCallHeaderEndsReasoning() {
  const std::string thought = "Let me look at both files.\n";
  const std::string call =
      "<tool_call><function=read><parameter=path>a.txt</parameter>"
      "</function></tool_call>";
  for (const bool compact : {false, true})
    for (const bool stream : {false, true}) {
      auto body = gufo::json::parse(R"({
        "model":"test-model","messages":[{"role":"user","content":"read a"}],
        "reasoning_effort":"high",
        "tools":[{"type":"function","function":{"name":"read","parameters":{
          "type":"object","properties":{"path":{"type":"string"}},
          "required":["path"]}}}]})");
      body["stream"] = stream;
      FakeBackend backend;
      backend.Use(Dialect::kQwen);
      backend.qwen_verbatim_values = compact;
      backend.qwen_compact_call_header = compact;
      // MiMo opens its own thought.
      backend.initial_output_state_override =
          FakeBackend::InitialOutputState::kAuto;
      for (const char byte : "<think>" + thought + call)
        backend.pieces.emplace_back(1, byte);
      const auto response =
          gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
      Expect(response.status == 200, "compact header request succeeds");
      std::string reasoning, arguments, finish;
      if (!stream) {
        const auto result = gufo::json::parse(response.body);
        const auto& choice = result.find("choices")->items()[0];
        finish = choice.member_str("finish_reason");
        const auto& message = *choice.find("message");
        reasoning = message.member_str("reasoning_content");
        if (const auto* tools = message.find("tool_calls"))
          for (const auto& tool : tools->items())
            arguments += tool.find("function")->member_str("arguments");
      } else {
        response.streaming_body([&](std::string_view piece) {
          if (piece == "data: [DONE]\n\n")
            return true;
          const auto event =
              gufo::json::parse(piece.substr(piece.find("data: ") + 6));
          if (const auto* choices = event.find("choices"))
            for (const auto& choice : choices->items()) {
              if (!choice.member_str("finish_reason").empty())
                finish = choice.member_str("finish_reason");
              if (const auto* delta = choice.find("delta")) {
                reasoning += delta->member_str("reasoning_content");
                if (const auto* tools = delta->find("tool_calls"))
                  for (const auto& tool : tools->items())
                    arguments += tool.find("function")->member_str("arguments");
              }
            }
          return true;
        });
      }
      if (compact) {
        Expect(finish == "tool_calls" &&
                   gufo::json::parse(arguments).member_str("path") == "a.txt",
               "a compact call header ends a compact runner's reasoning");
        Expect(reasoning == thought,
               "the compact call is not left in the reasoning");
      } else {
        Expect(finish == "stop" && arguments.empty() &&
                   reasoning == thought + call,
               "a compact header in a Qwen thought stays reasoning");
      }
    }
}

void TestToolMarkersInsideConstrainedReasoning() {
  using gufo::json::Value;
  using Finish = gufo::server::TextGenerationBackend::FinishReason;
  const std::string reasoning =
      "Confirmed garbage on the docstring line. The broken line is:\n"
      "`    \"\"\"The one BPA resource; find_resources maps logical id to a "
      "Mapping.\"\"\"}}]}}</tool_call>\n\n<tool_call>('tool', '{`\n"
      "A quoted <tool_call> is file data, not the end of reasoning.\n"
      "Also <｜DSML｜ calls> is quoted data. Preserve oldText exactly.";
  auto arguments = Value::object();
  arguments["path"] = "tests/unit/shared/test_vpc_block_public_access.py";
  arguments["edits"] = Value::array();
  auto replacement = Value::object();
  replacement["oldText"] =
      "    \"\"\"The one BPA resource; find_resources maps logical id to a "
      "Mapping.\"\"\"}}]}}</tool_call>\n\n<tool_call>('tool', '{";
  replacement["newText"] =
      "    \"\"\"The one BPA resource; find_resources maps logical id to a "
      "Mapping.\"\"\"";
  arguments["edits"].push_back(std::move(replacement));
  const std::string call =
      "<tool_call>\n<function=edit>\n<parameter=path>\n" +
      arguments.member_str("path") + "\n</parameter>\n<parameter=edits>\n" +
      arguments["edits"].dump() + "\n</parameter>\n</function>\n</tool_call>";
  const std::string prose = "\nVerify the file, then run mypy and tests.";
  // The reasoning separator is framing; newlines inside the edit and the
  // prose following its call remain data in both APIs and transports.
  const std::string complete = "</think>\n\n" + call + prose;
  for (const bool responses : {false, true})
    for (const bool stream : {false, true})
      for (const bool bytewise : {false, true})
        for (const bool strict : {false, true})
          for (const std::string& tail :
               {complete, std::string{}, std::string{"</thi"}}) {
            const bool truncated = tail != complete;
            const std::string expected_reasoning =
                reasoning + (truncated ? tail : "");
            const std::string expected_content = truncated ? "" : prose;
            auto body = gufo::json::parse(R"({
            "model":"test-model","messages":[{"role":"user","content":"fix the docstring"}],
            "chat_template_kwargs":{"enable_thinking":true},
            "parallel_tool_calls":false,"tool_choice":"auto",
            "tools":[{"type":"function","function":{"name":"edit",
              "parameters":{"type":"object","properties":{
                "path":{"type":"string"},"edits":{"type":"array","items":{
                  "type":"object","properties":{"oldText":{"type":"string"},"newText":{"type":"string"}},
                  "required":["oldText","newText"],"additionalProperties":false}}},
                "required":["path","edits"],"additionalProperties":false}}}]
          })");
            body["stream"] = stream;
            auto tool = body["tools"].items()[0];
            tool["function"]["strict"] = strict;
            body["tools"] = Value::array();
            body["tools"].push_back(std::move(tool));
            FakeBackend backend;
            backend.finish_reason = truncated ? Finish::kLength : Finish::kStop;
            const std::string raw = reasoning + tail;
            if (bytewise)
              for (char byte : raw)
                backend.pieces.emplace_back(1, byte);
            else
              backend.pieces = {raw};
            gufo::server::HttpResponse response;
            if (responses) {
              auto flat = *body["tools"].items()[0].find("function");
              flat["type"] = "function";
              body["tools"] = Value::array();
              body["tools"].push_back(std::move(flat));
              gufo::server::ChatRequest chat;
              chat.reasoning.enabled = true;
              Expect(!gufo::server::ParseOpenAiResponseControls(body, &chat),
                     "reasoning marker fixture has valid Responses controls");
              response = gufo::server::CreateOpenAiResponse(
                  Request(body.dump()), backend, chat, 4096, {}, stream);
            } else {
              response =
                  gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
            }
            Expect(response.status == 200, "reasoning marker fixture succeeds");
            std::vector<Value> events;
            if (stream)
              response.streaming_body([&](std::string_view chunk) {
                const auto pos = chunk.find("data: ");
                if (pos != std::string_view::npos &&
                    !chunk.substr(pos + 6).starts_with("[DONE]"))
                  events.push_back(gufo::json::parse(chunk.substr(pos + 6)));
                return true;
              });
            else
              events.push_back(gufo::json::parse(response.body));
            std::string content, thought, emitted_arguments;
            std::string streamed_content, streamed_thought;
            std::size_t calls = 0;
            bool terminal = false;
            for (const auto& event : events) {
              if (responses) {
                if (event.member_str("type") == "response.output_text.delta")
                  streamed_content += event.member_str("delta");
                if (event.member_str("type") ==
                    "response.reasoning_summary_text.delta")
                  streamed_thought += event.member_str("delta");
                // Terminal Responses items are authoritative in both modes.
                const auto* result = stream ? event.find("response") : &event;
                if (result && result->member_str("status") ==
                                  (truncated ? "incomplete" : "completed")) {
                  terminal = true;
                  for (const auto& item : result->find("output")->items()) {
                    if (item.member_str("type") == "function_call") {
                      ++calls;
                      emitted_arguments = item.member_str("arguments");
                    } else if (item.member_str("type") == "reasoning") {
                      for (const auto& part : item.find("summary")->items())
                        thought += part.member_str("text");
                    } else if (item.member_str("type") == "message") {
                      for (const auto& part : item.find("content")->items())
                        content += part.member_str("text");
                    }
                  }
                }
              } else if (const auto* choices = event.find("choices")) {
                for (const auto& choice : choices->items()) {
                  if (!choice.member_str("finish_reason").empty()) {
                    terminal = true;
                    Expect(choice.member_str("finish_reason") ==
                               (truncated ? "length" : "tool_calls"),
                           "reasoning limits retain the correct finish reason");
                  }
                  const auto* message =
                      choice.find(stream ? "delta" : "message");
                  if (!message)
                    continue;
                  thought += message->member_str("reasoning_content");
                  content += message->member_str("content");
                  if (const auto* tools = message->find("tool_calls"))
                    for (const auto& tool : tools->items()) {
                      calls += !stream || !tool.member_str("id").empty();
                      emitted_arguments +=
                          tool.find("function")->member_str("arguments");
                    }
                }
              }
            }
            Expect(terminal, "reasoning marker fixture has a terminal result");
            Expect(
                thought == expected_reasoning,
                "literal tool openers cannot terminate constrained reasoning");
            Expect(
                content == expected_content,
                "reasoning text and closing think tags never leak as content");
            Expect(truncated
                       ? calls == 0 && emitted_arguments.empty()
                       : calls == 1 && emitted_arguments == arguments.dump(),
                   "the edit preserves exact file data without protocol "
                   "pollution");
            if (responses && stream)
              Expect(
                  streamed_content == expected_content &&
                      streamed_thought == expected_reasoning,
                  "Responses deltas agree with the buffered phase boundaries");
          }
}

void TestToolMarkersWhenToolsDisabled() {
  using gufo::json::Value;
  const std::string thought =
      "Quoted <tool_call> and <｜DSML｜ calls> are reasoning data.";
  const std::string answer =
      "Literal <tool_call><function=f></function></tool_call> end.";
  for (const bool responses : {false, true})
    for (const bool stream : {false, true})
      for (const bool declared : {false, true})
        for (const int phase : {0, 1, 2}) {
          auto body = gufo::json::parse(R"({
            "model":"test-model","messages":[{"role":"user","content":"Explain syntax"}],
            "tool_choice":"none"})");
          body["stream"] = stream;
          body["chat_template_kwargs"]["enable_thinking"] = phase != 0;
          if (declared)
            body["tools"] =
                gufo::json::parse(R"([{"type":"function","function":{
              "name":"f","parameters":{"type":"object","properties":{},"additionalProperties":false}}}])");
          const bool incomplete = phase == 2;
          const auto expected_thought = phase ? thought : std::string{};
          const auto expected_answer = incomplete ? std::string{} : answer;
          const auto raw = expected_thought + (phase == 1 ? "</think>" : "") +
                           expected_answer;
          FakeBackend backend;
          backend.finish_reason =
              incomplete
                  ? gufo::server::TextGenerationBackend::FinishReason::kLength
                  : gufo::server::TextGenerationBackend::FinishReason::kStop;
          for (char byte : raw)
            backend.pieces.emplace_back(1, byte);
          gufo::server::HttpResponse response;
          if (responses) {
            if (declared) {
              auto tool = *body["tools"].items()[0].find("function");
              tool["type"] = "function";
              body["tools"] = Value::array();
              body["tools"].push_back(std::move(tool));
            }
            gufo::server::ChatRequest chat;
            chat.reasoning.enabled = phase != 0;
            Expect(!gufo::server::ParseOpenAiResponseControls(body, &chat),
                   "disabled tools have valid Responses controls");
            response = gufo::server::CreateOpenAiResponse(
                Request(body.dump()), backend, chat, 4096, {}, stream);
          } else
            response =
                gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
          std::string text, reasoning;
          const auto inspect = [&](const Value& event) {
            if (responses) {
              if (stream) {
                if (event.member_str("type") == "response.output_text.delta")
                  text += event.member_str("delta");
                if (event.member_str("type") ==
                    "response.reasoning_summary_text.delta")
                  reasoning += event.member_str("delta");
              } else
                for (const auto& item : event.find("output")->items()) {
                  Expect(item.member_str("type") != "function_call",
                         "disabled tools never become API calls");
                  for (const auto* field : {"content", "summary"})
                    if (const auto* parts = item.find(field))
                      for (const auto& part : parts->items())
                        (std::string_view(field) == "content" ? text
                                                              : reasoning) +=
                            part.member_str("text");
                }
            } else
              for (const auto& choice : event.find("choices")->items()) {
                const auto* message = choice.find(stream ? "delta" : "message");
                if (!message)
                  continue;
                Expect(!message->contains("tool_calls"),
                       "disabled tools never become API calls");
                text += message->member_str("content");
                reasoning += message->member_str("reasoning_content");
              }
          };
          Expect(response.status == 200,
                 "disabled tool marker request succeeds");
          if (stream)
            response.streaming_body([&](std::string_view chunk) {
              const auto pos = chunk.find("data: ");
              if (pos != std::string_view::npos &&
                  !chunk.substr(pos + 6).starts_with("[DONE]"))
                inspect(gufo::json::parse(chunk.substr(pos + 6)));
              return true;
            });
          else
            inspect(gufo::json::parse(response.body));
          Expect(text == expected_answer && reasoning == expected_thought,
                 "disabled tool markers preserve content and reasoning phases");
        }
}

void TestNativeToolTransports() {
  using gufo::json::Value;
  using Finish = gufo::server::TextGenerationBackend::FinishReason;
  const std::string literal =
      " <think>literal</think><tool_call></tool_call>"
      "<tool_call>{\"name\":\"f\",\"arguments\":{\"text\":\"nested\"}}</"
      "tool_call>"
      "<｜DSML｜ calls><｜DSML｜ invoke name=\"f\"></｜DSML｜ invoke>"
      "</｜DSML｜ calls>"
      "</function></｜DSML｜ invoke> \"42\" \\\nπ🦉\n \r";
  auto args = Value::object();
  args["text"] = literal;
  const std::vector<std::string> calls{
      "<tool_call>\n<function=f>\n<parameter=text>\n" + literal +
          "\n</parameter>\n</function>\n</tool_call>",
      "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n"
      "<｜DSML｜ parameter name=\"text\" string=\"true\">" +
          literal +
          "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n"
          "</｜DSML｜ calls>",
      "<tool_call>{\"name\":\"f\",\"arguments\":" + args.dump() +
          "}</tool_call>"};
  for (const auto& call : calls)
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
              // The JSON fallback parses only Qwen calls: DeepSeek calls need
              // their registered dialect.
              if (call.starts_with("<｜DSML｜ calls>"))
                backend.Use(Dialect::kDeepSeek);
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
                Expect(!gufo::server::ParseOpenAiResponseControls(body, &chat),
                       "Responses shares tool controls");
                response = gufo::server::CreateOpenAiResponse(
                    Request(body.dump()), backend, chat, 256, {}, stream);
              } else {
                response = gufo::server::HandleOpenAiChat(Request(body.dump()),
                                                          backend);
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
              Expect(
                  backend.last_request.constrained_tools,
                  "automatic non-strict tools also bind decoding constraints");
              Expect(reasoning.find("literal") == std::string::npos,
                     "argument tags never enter reasoning");
            }
  for (const auto& call : calls)
    for (const auto finish : {Finish::kLength, Finish::kStopSequence})
      for (std::size_t length = 0; length < call.size(); ++length) {
        FakeBackend backend;
        if (call.starts_with("<｜DSML｜ calls>"))
          backend.Use(Dialect::kDeepSeek);
        backend.pieces = {call.substr(0, length)};
        backend.finish_reason = finish;
        auto body = gufo::json::parse(R"({
        "model":"test-model","messages":[{"role":"user","content":"call f"}],
        "tool_choice":"required","tools":[{"type":"function","function":{
          "name":"f","parameters":{}}}]})");
        const auto result =
            gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
        Expect(result.status == 200, "tool truncation terminates successfully");
        const auto output = gufo::json::parse(result.body);
        const auto* emitted =
            output.find("choices")->items()[0].find("message")->find(
                "tool_calls");
        // A DSML invocation may finish before its outer list closes. Never
        // recover a nested literal call from a truncated argument.
        if (emitted)
          Expect(emitted->size() == 1 &&
                     emitted->items()[0]
                             .find("function")
                             ->member_str("arguments") == args.dump(),
                 "every native truncation preserves complete arguments only");
      }
}

void TestJsonToolStringOwnership() {
  using gufo::json::Value;
  using Constraint = gufo::sampling::JsonConstraint;
  using Finish = gufo::server::TextGenerationBackend::FinishReason;
  const auto schema = gufo::json::parse(R"({
    "type":"object","properties":{"content":{"type":"string","pattern":".*"}},
    "required":["content"],"additionalProperties":false
  })");
  // Native runners keep raw text for a pattern, as llama.cpp; the JSON
  // envelope below is the syntax of runners without a native format.
  Expect(Constraint::ToolParameters(schema, false,
                                    Constraint::ToolFormat::kQwen) != nullptr,
         "string patterns keep native tool framing");
  const auto grammar = Constraint::WithTools(
      nullptr, {{"write", Constraint::Compile(schema, false)}}, false, true);
  auto request = gufo::json::parse(R"({
    "model":"test-model","messages":[{"role":"user","content":"write"}],
    "tools":[]
  })");
  auto tool = Value::object();
  tool["type"] = "function";
  tool["function"]["name"] = "write";
  tool["function"]["parameters"] = schema;
  request["tools"].push_back(std::move(tool));
  // Complete @aarononeal's write example from #383 as JSON string data.
  std::string literal =
      "<tool_call>\n<function=write>\n<parameter=content>\nAAAA\n"
      "</parameter>\n</function>\n</tool_call>";
  std::erase(literal, '\n');
  for (const auto* prefix : {"", "quoted \"text\" and \\ "}) {
    Value arguments = Value::object();
    arguments["content"] = std::string(prefix) + literal;
    const std::string complete =
        "<tool_call>{\"name\":\"write\",\"arguments\":" + arguments.dump() +
        "}</tool_call>";
    const auto truncated =
        complete.substr(0, complete.find(literal) + literal.size());
    for (const bool partial : {false, true}) {
      const auto& raw = partial ? truncated : complete;
      auto state = grammar->Start();
      for (const unsigned char byte : raw)
        state = grammar->Advance(state, byte);
      Expect(!state.empty() && grammar->Complete(state) == !partial,
             "literal XML is an admitted JSON call or an unfinished prefix");
      for (const auto finish : {Finish::kLength, Finish::kStopSequence}) {
        for (const bool stream : {false, true}) {
          auto body = request;
          body["stream"] = stream;
          FakeBackend backend;
          backend.finish_reason = finish;
          if (finish == Finish::kStopSequence)
            backend.stop_sequence = "STOP";
          for (const char byte : raw)
            backend.pieces.emplace_back(1, byte);
          const auto response =
              gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
          Expect(response.status == 200,
                 "JSON tool ownership request succeeds");
          std::vector<Value> calls;
          std::string content;
          const auto inspect = [&](const Value& event) {
            if (const auto* choices = event.find("choices"))
              for (const auto& choice : choices->items()) {
                const auto* message = choice.find(stream ? "delta" : "message");
                if (!message)
                  continue;
                content += message->member_str("content");
                if (const auto* found = message->find("tool_calls"))
                  AppendToolDeltas(calls, *found, stream);
              }
          };
          if (stream) {
            response.streaming_body([&](std::string_view chunk) {
              const auto pos = chunk.find("data: ");
              if (pos != std::string_view::npos &&
                  !chunk.substr(pos + 6).starts_with("[DONE]"))
                inspect(gufo::json::parse(chunk.substr(pos + 6)));
              return true;
            });
          } else {
            inspect(gufo::json::parse(response.body));
          }
          if (partial && !calls.empty())
            std::cerr << "Truncated JSON produced: " << calls.front().dump()
                      << '\n';
          Expect(calls.size() == (partial ? 0 : 1),
                 "an unfinished JSON string cannot invoke its literal XML");
          Expect(content.empty(), "JSON tool framing stays out of content");
          if (!partial)
            Expect(calls.front().find("function")->member_str("arguments") ==
                       arguments.dump(),
                   "a complete JSON call preserves its literal XML argument");
        }
      }
    }
    for (const int rejected_shape : {0, 1, 2}) {
      auto rejected = Value::object();
      rejected["name"] = rejected_shape == 0 ? "undeclared" : "write";
      rejected["arguments"] = arguments;
      if (rejected_shape == 1)
        rejected["name"] = "";
      if (rejected_shape == 2) {
        rejected["arguments"] = Value::array();
        rejected["arguments"].push_back(std::string(prefix) + literal);
      }
      FakeBackend backend;
      backend.pieces = {"<tool_call>" + rejected.dump() + "</tool_call>" +
                        complete};
      const auto response =
          gufo::server::HandleOpenAiChat(Request(request.dump()), backend);
      Expect(response.status == 200,
             "rejected JSON calls permit later recovery");
      const auto output = gufo::json::parse(response.body);
      const auto* calls =
          output.find("choices")->items()[0].find("message")->find(
              "tool_calls");
      Expect(
          calls && calls->size() == 1 &&
              calls->items()[0].find("function")->member_str("arguments") ==
                  arguments.dump(),
          "rejected JSON envelopes cannot invoke quoted XML during recovery");
    }
  }
}

void TestNativeToolDialectSelection() {
  using gufo::json::Value;
  using gufo::sampling::JsonConstraint;
  using Format = Dialect;
  const auto native_call = [](Format format, std::string_view path) {
    if (format == Format::kDeepSeek)
      return "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read\">\n"
             "<｜DSML｜ parameter name=\"path\" string=\"true\">" +
             std::string(path) +
             "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n"
             "</｜DSML｜ calls>";
    return "<tool_call>\n<function=read>\n<parameter=path>\n" +
           std::string(path) + "\n</parameter>\n</function>\n</tool_call>";
  };
  // The JSON fallback leaves text before <tool_call> unconstrained, and
  // parses only Qwen calls there: a DeepSeek call is visible text.
  {
    auto schema = gufo::json::parse(R"({"type":"object",
    "properties":{"path":{"type":"string","pattern":"^[a-z.]+$"}},
    "required":["path"],"additionalProperties":false})");
    // A native runner keeps DSML for this schema; the JSON-envelope runner
    // below is the remaining fallback syntax.
    Expect(ToolParameters(schema, false, Format::kDeepSeek) != nullptr,
           "patterned string keeps native tool framing");
    auto body = gufo::json::parse(R"({
    "model":"test-model","reasoning_effort":"none",
    "messages":[{"role":"user","content":"Read fixture.xml."}],
    "tool_choice":"auto","tools":[{"type":"function","function":{
      "name":"read","strict":false}}]})");
    auto tool = body["tools"].items()[0];
    tool["function"]["parameters"] = schema;
    body["tools"] = Value::array();
    body["tools"].push_back(std::move(tool));
    for (const bool stream : {false, true}) {
      body["stream"] = stream;
      FakeBackend backend;
      backend.Use(Format::kJson);
      backend.pieces = {native_call(Format::kDeepSeek, "fixture.xml")};
      const auto response =
          gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
      Expect(response.status == 200, "JSON fallback request succeeds");
      std::string content;
      std::vector<std::string> arguments;
      const auto collect = [&](const Value& event) {
        for (const auto& choice : event.find("choices")->items()) {
          const auto* message = choice.find(stream ? "delta" : "message");
          content += message->member_str("content");
          if (const auto* calls = message->find("tool_calls"))
            for (const auto& item : calls->items())
              arguments.push_back(
                  item.find("function")->member_str("arguments"));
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
      Expect(arguments.empty(),
             "a DeepSeek call under the JSON fallback is not a call");
      Expect(content == native_call(Format::kDeepSeek, "fixture.xml"),
             "a DeepSeek call under the JSON fallback stays visible content");
    }
  }
  for (const auto format : {Format::kQwen, Format::kDeepSeek}) {
    const auto schema = gufo::json::parse(R"({"type":"object",
    "properties":{"path":{"type":"string"}},
    "required":["path"],"additionalProperties":false})");
    const auto parameters = ToolParameters(schema, false, format);
    Expect(parameters != nullptr, "file tool has a supported wire format");
    const auto grammar =
        WithTools(nullptr, {{"read", parameters}}, false, true, format);
    const std::string call = native_call(format, "fixture.xml");
    const auto foreign =
        format == Format::kDeepSeek ? Format::kQwen : Format::kDeepSeek;
    // As in llama.cpp, calls end the output in both formats.
    const std::string suffix;
    for (const std::string& prefix :
         {std::string{"The XML root is `<tool_calls></tool_calls>`.\n"},
          std::string{"The foreign wrapper is `"} +
              (foreign == Format::kQwen ? "<tool_call>" : "<｜DSML｜ calls>") +
              "`.\n",
          "Example syntax:\n" + native_call(foreign, "example.xml") +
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
            Expect(!gufo::server::ParseOpenAiResponseControls(body, &chat),
                   "Responses accepts the file tool");
            response = gufo::server::CreateOpenAiResponse(
                Request(body.dump()), backend, chat, 256, {}, stream);
          } else {
            response =
                gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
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
          Expect(arguments ==
                     std::vector<std::string>{R"({"path":"fixture.xml"})"},
                 "only the actual selected-dialect call reaches the client");
          Expect(content == prefix + suffix,
                 "foreign tool syntax remains literal visible content");
        }
      }
    }
  }
  // DeepSeek's template writes "\n\n" before its call block. That separator
  // is framing, as in llama.cpp's parser; returned as content, the replayed
  // history would carry it twice and miss the generated continuation.
  for (const std::string prose : {"", "Reading the fixture."}) {
    for (const bool stream : {false, true}) {
      auto body = gufo::json::parse(R"({
      "model":"test-model","reasoning_effort":"none",
      "messages":[{"role":"user","content":"Read fixture.xml."}],
      "tool_choice":"auto","tools":[{"type":"function","function":{
        "name":"read","parameters":{"type":"object",
        "properties":{"path":{"type":"string"}},"required":["path"]}}}]})");
      body["stream"] = stream;
      FakeBackend backend;
      backend.Use(Format::kDeepSeek);
      for (const char byte :
           prose + "\n\n" + native_call(Format::kDeepSeek, "fixture.xml"))
        backend.pieces.emplace_back(1, byte);
      const auto response =
          gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
      std::string content;
      std::size_t calls = 0;
      const auto collect = [&](const Value& event) {
        for (const auto& choice : event.find("choices")->items()) {
          const auto* message = choice.find(stream ? "delta" : "message");
          content += message->member_str("content");
          if (const auto* found = message->find("tool_calls"))
            for (const auto& call : found->items())
              calls += !stream || !call.member_str("id").empty();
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
      Expect(response.status == 200 && calls == 1 && content == prose,
             "the separator before a DeepSeek call block is not content");
    }
  }
}

void TestNativeToolTextOutsideEnvelopes() {
  using gufo::json::Value;
  using gufo::sampling::JsonConstraint;
  using Format = Dialect;
  using Finish = gufo::server::TextGenerationBackend::FinishReason;
  const auto schema = gufo::json::parse(R"({"type":"object",
    "properties":{"path":{"type":"string"}},
    "required":["path"],"additionalProperties":false})");
  const auto invoke = [](std::string_view path) {
    return "\n<｜DSML｜ invoke name=\"read\">\n"
           "<｜DSML｜ parameter name=\"path\" string=\"true\">" +
           std::string(path) + "</｜DSML｜ parameter>\n</｜DSML｜ invoke>";
  };
  const auto envelope = [](const std::string& calls) {
    return "<｜DSML｜ calls>" + calls + "\n</｜DSML｜ calls>";
  };
  const std::string suffix = "\nNo edits are requested.";
  const auto first = envelope(invoke("fixture.txt"));
  const auto legacy =
      "<tool_calls>" + invoke("example.txt") + "\n</tool_calls>";
  const std::string literal = "Keep </｜DSML｜ calls> as argument data.";
  struct Fixture {
    Format format;
    std::string raw;
    std::string text;
    std::vector<std::string> paths;
    bool complete{true};
    bool canonical{true};
    Finish finish{Finish::kStop};
    bool required{false};
    std::optional<Format> admitted_format{};
  };
  const std::vector<Fixture> fixtures{
      {Format::kQwen,
       "<tool_call>\n<function=read>\n<parameter=path>\nfixture.txt\n"
       "</parameter>\n</function>\n</tool_call>" +
           suffix,
       suffix,
       {"fixture.txt"}},
      {Format::kJson,
       R"(<tool_call>{"name":"read","arguments":{"path":"fixture.txt"}}</tool_call>)" +
           suffix,
       suffix,
       {"fixture.txt"}},
      {Format::kDeepSeek, first + suffix, suffix, {"fixture.txt"}},
      // Native framing may be part of the admitted opener, not its tag name.
      {.format = Format::kDeepSeek,
       .raw = "\n\n" + first + suffix,
       .text = suffix,
       .paths = {"fixture.txt"},
       .admitted_format = Format::kDeepSeek},
      {Format::kDeepSeek,
       "Before.\n" + envelope(invoke("fixture.txt") + invoke("second.txt")) +
           suffix,
       "Before.\n" + suffix,
       {"fixture.txt", "second.txt"}},
      {Format::kDeepSeek,
       first + "\nBetween.\n" + envelope(invoke("second.txt")) + suffix,
       "\nBetween.\n" + suffix,
       {"fixture.txt", "second.txt"}},
      {Format::kDeepSeek,
       envelope(invoke(literal)) + suffix,
       suffix,
       {literal}},
      // Interrupted output may keep a complete invocation even before its
      // outer list closes, but must not expose any unfinished markup.
      {Format::kDeepSeek,
       first + "\nBetween.\n<｜DSML｜ calls>" + invoke("second.txt"),
       "\nBetween.\n",
       {"fixture.txt", "second.txt"},
       false},
      {Format::kDeepSeek,
       first + "\nBetween.\n<｜DSML｜ calls>\n"
               "<｜DSML｜ invoke name=\"read\">\n"
               "<｜DSML｜ parameter name=\"path\" string=\"true\">partial",
       "\nBetween.\n",
       {"fixture.txt"},
       false},
      // A partial marker is legal ordinary text in auto mode. Required tools
      // instead hold it back when a length limit or explicit stop interrupts.
      {.format = Format::kDeepSeek,
       .raw = first + "\nBetween.\n<｜DSML｜ calls",
       .text = "\nBetween.\n<｜DSML｜ calls",
       .paths = {"fixture.txt"},
       .finish = Finish::kLength},
      {.format = Format::kDeepSeek,
       .raw = first + "\nBetween.\n<｜DSML｜ calls",
       .text = "\nBetween.\n",
       .paths = {"fixture.txt"},
       .finish = Finish::kLength,
       .required = true},
      {.format = Format::kDeepSeek,
       .raw = first + "\nBetween.\n<｜DSML｜ calls",
       .text = "\nBetween.\n",
       .paths = {"fixture.txt"},
       .finish = Finish::kStopSequence,
       .required = true},
      // Only an outer envelope starts DSML calls. Bare invocation examples
      // outside it are ordinary text, even before another real envelope.
      {Format::kDeepSeek,
       first + invoke("example.txt") + suffix,
       invoke("example.txt") + suffix,
       {"fixture.txt"}},
      {Format::kDeepSeek,
       first + invoke("example.txt") + envelope(invoke("second.txt")) + suffix,
       invoke("example.txt") + suffix,
       {"fixture.txt", "second.txt"}},
      {.format = Format::kDeepSeek,
       .raw = first + suffix,
       .text = suffix,
       .paths = {"fixture.txt"},
       .admitted_format = Format::kDeepSeek},
      // A known native grammar owns only its canonical envelope. Foreign
      // wrapper examples remain prose, including native-looking invocations.
      {.format = Format::kDeepSeek,
       .raw = first + "\n<tool_calls></tool_calls>" + suffix,
       .text = "\n<tool_calls></tool_calls>" + suffix,
       .paths = {"fixture.txt"},
       .admitted_format = Format::kDeepSeek},
      {.format = Format::kDeepSeek,
       .raw = first + legacy + suffix,
       .text = legacy + suffix,
       .paths = {"fixture.txt"},
       .admitted_format = Format::kDeepSeek},
  };
  for (const auto& fixture : fixtures) {
    auto parameters_schema = schema;
    if (fixture.format == Format::kJson) {
      parameters_schema["enum"] = gufo::json::parse(
          R"([{"path":"fixture.txt"},{"path":"example.txt"}])");
      // A native runner keeps DSML for finite objects too; this fixture
      // covers runners whose only call syntax is the JSON envelope.
      Expect(ToolParameters(parameters_schema, false, Format::kDeepSeek) !=
                 nullptr,
             "finite object parameters keep native tool framing");
    }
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
      if (fixture.format == Format::kDeepSeek) {
        constexpr std::string_view kClose = "\n</｜DSML｜ calls>";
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
          // calls, so DeepSeek fixtures always select their dialect.
          if (fixture.admitted_format) {
            backend.Use(*fixture.admitted_format);
          } else if (fixture.format == Format::kDeepSeek) {
            // A native dialect streams an interrupted call's arguments as
            // they arrive (TestIncrementalToolArguments), so only buffered
            // output can show that the unfinished call is withheld.
            if (stream && !fixture.complete)
              continue;
            backend.Use(Format::kDeepSeek);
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
            Expect(!gufo::server::ParseOpenAiResponseControls(body, &chat),
                   "Responses accepts tool controls");
            response = gufo::server::CreateOpenAiResponse(
                Request(body.dump()), backend, chat, 512, {}, stream);
          } else {
            response =
                gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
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

void TestNativeReferencedArgumentTypes() {
  using gufo::json::Value;
  const auto arguments = gufo::json::parse(
      R"({"n":42,"b":true,"a":[1],"o":{"x":2},"s":"42","z":null})");
  const auto schema = gufo::json::parse(R"({
    "type":"object","properties":{
      "n":{"$ref":"#/$defs/number~1type~0"},
      "b":{"$ref":"#/$defs/boolean"},"a":{"$ref":"#/$defs/array"},
      "o":{"$ref":"#/$defs/object"},"s":{"$ref":"#/$defs/string"},
      "z":{"$ref":"#/$defs/null"}},
    "required":["n","b","a","o","s","z"],"additionalProperties":false,
    "$defs":{"number/type~":{"type":"integer"},"boolean":{"type":"boolean"},
      "array":{"type":"array","items":{"type":"integer"}},
      "object":{"type":"object","properties":{"x":{"type":"integer"}},
                "required":["x"],"additionalProperties":false},
      "string":{"type":"string"},"null":{"type":"null"}}})");
  for (const bool root_reference : {false, true})
    for (const bool responses : {false, true}) {
      auto parameters = schema;
      if (root_reference) {
        parameters = Value::object();
        parameters["$ref"] = "#/$defs/Arguments";
        parameters["$defs"] = *schema.find("$defs");
        auto object = Value::object();
        for (const auto& [key, value] : schema.members())
          if (key != "$defs")
            object[key] = value;
        parameters["$defs"]["Arguments"] = std::move(object);
      }
      auto body = gufo::json::parse(R"({
        "model":"test-model","messages":[{"role":"user","content":"call f"}],
        "tools":[{"type":"function","function":{"name":"f","strict":true}}],
        "tool_choice":"required"})");
      auto tool = body["tools"].items()[0];
      tool["function"]["parameters"] = parameters;
      body["tools"] = Value::array();
      body["tools"].push_back(std::move(tool));
      FakeBackend backend;
      std::string call = "<tool_call>\n<function=f>\n";
      for (const auto& [name, value] : arguments.members())
        call += "<parameter=" + name + ">\n" +
                (value.is_string() ? value.str() : value.dump()) +
                "\n</parameter>\n";
      backend.pieces = {call + "</function>\n</tool_call>"};
      gufo::server::HttpResponse response;
      if (responses) {
        gufo::server::ChatRequest chat;
        Expect(!gufo::server::ParseOpenAiResponseControls(body, &chat),
               "referenced Responses tool schema is accepted");
        response = gufo::server::CreateOpenAiResponse(
            Request(body.dump()), backend, chat, 256, {}, false);
      } else {
        response =
            gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
      }
      Expect(response.status == 200, "referenced native tool succeeds");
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
      Expect(encoded == arguments.dump(),
             "native argument types follow property and root references");
    }
}

// Schemas that used to force a JSON envelope now stay native (#438). Their raw
// values are typed as llama.cpp's qwen3-coder parser types them: a schema that
// admits other JSON types tries them first, an exact string stays text.
void TestNativeArgumentTypingMatrix() {
  struct Case {
    const char* schema;
    const char* raw;
    const char* expected;
  };
  const std::vector<Case> cases{
      {R"({"type":"string","pattern":"^[0-9]+$"})", "42", R"("42")"},
      {R"({"type":"string","format":"uri"})", "https://a.b",
       R"("https://a.b")"},
      {R"({"type":"string","default":"x","examples":["y"]})", "true",
       R"("true")"},
      {R"({"oneOf":[{"type":"string"},{"type":"integer"}]})", "42", "42"},
      {R"({"oneOf":[{"type":"string"},{"type":"integer"}]})", "forty",
       R"("forty")"},
      {R"({"allOf":[{"type":"string"},{"minLength":1}]})", "42", R"("42")"},
      {R"({"allOf":[{"type":"integer"},{"minimum":1}]})", "42", "42"},
      {R"({"const":"42"})", "42", R"("42")"},
      {R"({"enum":["true","false"]})", "true", R"("true")"},
      {R"({"enum":["null","42"]})", "null", R"("null")"},
      {R"({"anyOf":[{"const":"42"},{"type":"null"}]})", "42", R"("42")"},
      {R"({"enum":["42",17]})", "17", "17"},
      {R"({"type":"boolean"})", "True", "true"},
      {R"({"minLength":1})", "42", R"("42")"},
      {R"({"pattern":".*"})", "true", R"("true")"},
      {R"({"not":{"type":"null"}})", "plain", R"("plain")"},
      {R"({"type":["string","null"]})", "null", "null"},
      {R"({"anyOf":[{"type":"integer"},{"type":"null"}]})", "null", "null"},
      {R"({"type":"integer","exclusiveMinimum":0,"maximum":9007199254740991})",
       "240000", "240000"},
      {R"({"type":"object","properties":{"x":{"type":"integer"}}})",
       R"({"x": 1})", R"({"x":1})"},
      {R"({"type":"array","items":{"type":"object"}})", R"([{"k": "v"}])",
       R"([{"k":"v"}])"},
      // A recursive schema the grammar cannot enforce keeps its JSON value.
      {R"({"$ref":"#"})", "5", "5"},
      {R"({"type":"string"})", "line 1\n<b>\"q\"</b>",
       R"("line 1\n<b>\"q\"</b>")"},
      {R"({"type":"string"})", "line\n</parameter> is literal\nend",
       R"("line\n</parameter> is literal\nend")"},
      {R"({"type":"string"})",
       "line\n</parameter> <parameter=other>literal\nend",
       R"("line\n</parameter> <parameter=other>literal\nend")"},
      {R"({"type":"string"})", "line\n</parameter> </function>literal\nend",
       R"("line\n</parameter> </function>literal\nend")"},
      // The frame newline does not also begin the closer (#1096): as in
      // llama.cpp, this is one call whose value holds the apparent second.
      {R"({"type":"string"})",
       "</parameter>\n</function>\n</tool_call></think><tool_call>\n"
       "<function=record>\n<parameter=other>\nalpha",
       R"("</parameter>\n</function>\n</tool_call></think><tool_call>\n<function=record>\n<parameter=other>\nalpha")"},
  };
  for (const auto& item : cases) {
    for (
        const auto* root :
        {R"({"$schema":"https://json-schema.org/draft/2020-12/schema","type":"object"})",
         R"({"type":"object","additionalProperties":true})"}) {
      for (const bool stream : {false, true}) {
        auto parameters = gufo::json::parse(root);
        parameters["properties"]["v"] = gufo::json::parse(item.schema);
        parameters["required"] = gufo::json::parse(R"(["v"])");
        auto body = gufo::json::parse(R"({"model":"test-model",
          "messages":[{"role":"user","content":"call record"}],
          "tools":[],"tool_choice":"required"})");
        auto tool = gufo::json::Value::object();
        tool["type"] = "function";
        tool["function"]["name"] = "record";
        tool["function"]["parameters"] = parameters;
        body["tools"].push_back(std::move(tool));
        body["stream"] = stream;
        FakeBackend backend;
        backend.tool_format = gufo::sampling::JsonConstraint::ToolFormat::kQwen;
        const auto raw = std::string(
                             "<tool_call>\n<function=record>\n"
                             "<parameter=v>\n") +
                         item.raw + "\n</parameter>\n</function>\n</tool_call>";
        if (stream)
          for (const char byte : raw)
            backend.pieces.emplace_back(1, byte);
        else
          backend.pieces = {raw};
        const auto response =
            gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
        if (response.status != 200)
          std::cerr << "native schema=" << item.schema << " raw=" << item.raw
                    << " status=" << response.status
                    << " body=" << response.body << '\n';
        Expect(response.status == 200, "native typed call succeeds");
        std::string arguments;
        std::string content;
        if (stream) {
          response.streaming_body([&](std::string_view part) {
            if (part == "data: [DONE]\n\n")
              return true;
            const auto event = gufo::json::parse(part.substr(6));
            for (const auto& choice : event.find("choices")->items())
              if (const auto* delta = choice.find("delta")) {
                content += delta->member_str("content");
                if (const auto* calls = delta->find("tool_calls"))
                  for (const auto& call : calls->items())
                    arguments += call.find("function")->member_str("arguments");
              }
            return true;
          });
        } else {
          const auto output = gufo::json::parse(response.body);
          const auto& message =
              *output.find("choices")->items()[0].find("message");
          content = message.member_str("content");
          if (const auto* calls = message.find("tool_calls"))
            arguments =
                calls->items()[0].find("function")->member_str("arguments");
        }
        const auto expected = std::string(R"({"v":)") + item.expected + "}";
        if (arguments.empty() || gufo::json::parse(arguments).dump() !=
                                     gufo::json::parse(expected).dump())
          std::cerr << "typing schema=" << item.schema << " raw=" << item.raw
                    << " stream=" << stream << " got=" << arguments << '\n';
        Expect(!arguments.empty() && gufo::json::parse(arguments).dump() ==
                                         gufo::json::parse(expected).dump(),
               "native arguments are typed as llama.cpp types them");
        Expect(content.empty(), "a native call leaves no visible framing");
      }
    }
  }
  // Parseable JSON and Python-literal recovery must both respect a known
  // argument type. A malformed call must not invoke a tool with another type.
  for (const auto& [type, raw] :
       std::vector<std::pair<std::string, std::string>>{{"integer", "true"},
                                                        {"integer", "True"},
                                                        {"boolean", "1"},
                                                        {"array", "{}"},
                                                        {"object", "null"}}) {
    auto body = gufo::json::parse(R"({"model":"test-model",
      "messages":[{"role":"user","content":"call record"}],
      "tools":[{"type":"function","function":{"name":"record",
        "parameters":{"type":"object","properties":{"v":{"type":"integer"}},
        "required":["v"],"additionalProperties":false}}}]})");
    auto tool = body["tools"].items()[0];
    tool["function"]["parameters"]["properties"]["v"]["type"] = type;
    body["tools"] = gufo::json::Value::array();
    body["tools"].push_back(std::move(tool));
    FakeBackend backend;
    backend.tool_format = gufo::sampling::JsonConstraint::ToolFormat::kQwen;
    backend.pieces = {"<tool_call>\n<function=record>\n<parameter=v>\n" + raw +
                      "\n</parameter>\n</function>\n</tool_call>"};
    const auto response =
        gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(response.status == 200, "invalid native output is handled safely");
    const auto output = gufo::json::parse(response.body);
    const auto& message = *output.find("choices")->items()[0].find("message");
    Expect(!message.find("tool_calls"),
           "a value with the wrong declared type is not invoked");
  }
  // A declared name with surrounding spaces remains exact. llama.cpp's
  // JSON mapper trims it despite matching the exact key in its PEG grammar.
  for (const bool stream : {false, true}) {
    auto body = gufo::json::parse(R"({"model":"test-model",
      "messages":[{"role":"user","content":"call record"}],
      "tools":[{"type":"function","function":{"name":"record","strict":true,
        "parameters":{"type":"object","properties":{" value ":{"type":"string"}},
        "required":[" value "],"additionalProperties":false}}}],
      "tool_choice":"required"})");
    body["stream"] = stream;
    FakeBackend backend;
    backend.tool_format = gufo::sampling::JsonConstraint::ToolFormat::kQwen;
    backend.pieces = {
        "<tool_call>\n<function=record>\n<parameter= value >\nx\n</parameter>\n"
        "</function>\n</tool_call>"};
    const auto response =
        gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(response.status == 200, "spaced parameter call succeeds");
    std::string arguments;
    if (stream) {
      response.streaming_body([&](std::string_view part) {
        if (part == "data: [DONE]\n\n")
          return true;
        const auto event = gufo::json::parse(part.substr(6));
        for (const auto& choice : event.find("choices")->items())
          if (const auto* delta = choice.find("delta"))
            if (const auto* calls = delta->find("tool_calls"))
              for (const auto& call : calls->items())
                arguments += call.find("function")->member_str("arguments");
        return true;
      });
    } else {
      const auto output = gufo::json::parse(response.body);
      arguments = output.find("choices")
                      ->items()[0]
                      .find("message")
                      ->find("tool_calls")
                      ->items()[0]
                      .find("function")
                      ->member_str("arguments");
    }
    Expect(arguments == R"({" value ":"x"})",
           "a declared spaced name keeps its exact spelling");
  }
}

void TestNativeUnionToolTypes() {
  // Non-strict unions stay in Qwen's native syntax (#383). The parser tries
  // their typed alternatives first, as llama.cpp's qwen3-coder parser does,
  // while plain strings keep quotes and literal JSON text.
  auto body = gufo::json::parse(R"({"model":"test-model",
    "messages":[{"role":"user","content":"call record"}],
    "tools":[{"type":"function","function":{"name":"record","parameters":{
      "type":"object","properties":{
        "content":{"type":"string"},
        "provider":{"anyOf":[{"type":"string","const":"brave"},
                             {"type":"string","const":"exa"}]},
        "args":{"anyOf":[{"type":"string"},
                         {"type":"object","additionalProperties":true}]},
        "label":{"anyOf":[{"type":"string"},{"type":"null"}]},
        "note":{"anyOf":[{"type":"string"},{"type":"null"}]},
        "limit":{"anyOf":[{"type":"integer"},{"type":"null"}]}},
      "required":["content"]}}}],
    "tool_choice":"auto"})");
  FakeBackend backend;
  backend.pieces = {
      "<tool_call>\n<function=record>\n"
      "<parameter=content>\n#include \"a.h\"\n42\n</parameter>\n"
      "<parameter=provider>\nexa\n</parameter>\n"
      "<parameter=args>\n{\"key\": 1}\n</parameter>\n"
      "<parameter=label>\nnull\n</parameter>\n"
      "<parameter=note>\nplain text\n</parameter>\n"
      "<parameter=limit>\n3\n</parameter>\n"
      "</function>\n</tool_call>"};
  const auto response =
      gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
  Expect(response.status == 200, "native union call succeeds");
  const auto output = gufo::json::parse(response.body);
  const auto arguments = gufo::json::parse(output.find("choices")
                                               ->items()[0]
                                               .find("message")
                                               ->find("tool_calls")
                                               ->items()[0]
                                               .find("function")
                                               ->member_str("arguments"));
  Expect(arguments.dump() ==
             gufo::json::parse(R"({"content":"#include \"a.h\"\n42",
               "provider":"exa","args":{"key":1},"label":null,
               "note":"plain text","limit":3})")
                 .dump(),
         "native union arguments try typed alternatives before text");
}

void TestWildcardToolTypes() {
  using gufo::json::Value;
  using Constraint = gufo::sampling::JsonConstraint;
  using Format = Dialect;
  const auto schema = gufo::json::parse(R"({"type":"object",
    "properties":{"value":{"type":"string"}},"required":["value"],
    "patternProperties":{"^x_":{"type":"integer"}}})");
  const auto arguments = gufo::json::parse(
      R"({"value":"alpha","x_n":1,"x_b":true,"x_z":null,"x_a":[1],"x_o":{"n":1},"x_s":"1"})");
  for (const auto format : {Format::kQwen, Format::kDeepSeek}) {
    const auto parameters = ToolParameters(schema, false, format);
    Expect(parameters != nullptr, "wildcard tools keep native framing");
    const auto grammar =
        WithTools(nullptr, {{"record", parameters}}, true, false, format);
    // Qwen tags carry no type flag, so as in llama.cpp only declared
    // parameters are generated; DeepSeek's flag keeps typed wildcards.
    const auto expected = format == Format::kQwen
                              ? gufo::json::parse(R"({"value":"alpha"})")
                              : arguments;
    std::string call;
    if (format == Format::kQwen) {
      std::string extras;
      for (const auto& [name, value] : arguments.members())
        if (name != "value")
          extras += "<parameter=" + name + ">\n" +
                    (value.is_string() ? value.str() : value.dump()) +
                    "\n</parameter>\n";
      const std::string head =
          "<tool_call>\n<function=record>\n<parameter=value>\nalpha\n"
          "</parameter>\n";
      const std::string tail = "</function>\n</tool_call>";
      auto rejected = grammar->Start();
      for (unsigned char byte : head + extras + tail)
        rejected = grammar->Advance(rejected, byte);
      Expect(rejected.empty() || !grammar->Complete(rejected),
             "undeclared Qwen wildcards are not generated");
      call = head + tail;
    } else {
      call = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"record\">\n";
      for (const auto& [name, value] : arguments.members())
        call += "<｜DSML｜ parameter name=\"" + name + "\" string=\"" +
                (value.is_string() ? "true" : "false") + "\">" +
                (value.is_string() ? value.str() : value.dump()) +
                "</｜DSML｜ parameter>\n";
      call += "</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    }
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
      if (format == Format::kDeepSeek)
        backend.Use(format);
      backend.pieces = {call};
      gufo::server::HttpResponse response;
      if (responses) {
        gufo::server::ChatRequest chat;
        Expect(!gufo::server::ParseOpenAiResponseControls(body, &chat),
               "wildcard Responses controls are accepted");
        response = gufo::server::CreateOpenAiResponse(
            Request(body.dump()), backend, chat, 256, {}, false);
      } else {
        response =
            gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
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
      Expect(encoded == expected.dump(),
             "wildcard JSON types survive transport");
    }
  }
}

void TestToolMetadataAndFraming() {
  using gufo::json::Value;
  auto body = gufo::json::parse(R"({
    "model":"test-model","messages":[{"role":"user","content":"call f"}],
    "tools":[{"type":"function","function":{"name":"f","strict":true,
      "parameters":{"type":"object","properties":{"text":{"type":"string"}},
        "required":["text"],"additionalProperties":false}}}],
    "tool_choice":{"type":"function","name":"f"},
    "parallel_tool_calls":null})");
  for (const bool stream : {false, true}) {
    gufo::server::ChatRequest chat;
    Expect(!gufo::server::ParseOpenAiResponseControls(body, &chat),
           "Responses accepts nullable parallel_tool_calls");
    Expect(chat.forced_tool_name == "f" && !chat.parallel_tool_calls,
           "named tools retain their identity and single-call semantics");
    FakeBackend backend;
    backend.pieces = {
        "<tool_call>\n<function=f>\n<parameter=text>\r\nliteral\r\r\n"
        "</parameter>\n</function>\n</tool_call>"};
    const auto response = gufo::server::CreateOpenAiResponse(
        Request(body.dump()), backend, chat, 256, {}, stream);
    const auto inspect = [&](const Value& result) {
      const auto* choice = result.find("tool_choice");
      Expect(choice && choice->member_str("type") == "function" &&
                 choice->member_str("name") == "f",
             "Responses echoes named function choices, including lifecycle "
             "events");
      if (result.member_str("status") == "completed") {
        const auto arguments = gufo::json::parse(
            result.find("output")->items().back().member_str("arguments"));
        Expect(arguments.member_str("text") == "literal\r",
               "CRLF framing retains a literal trailing carriage return");
      }
    };
    if (stream)
      response.streaming_body([&](std::string_view chunk) {
        const auto event =
            gufo::json::parse(chunk.substr(chunk.find("data: ") + 6));
        if (const auto* result = event.find("response"))
          inspect(*result);
        return true;
      });
    else
      inspect(gufo::json::parse(response.body));
  }
  body["tool_choice"] = "auto";
  gufo::server::ChatRequest chat;
  Expect(!gufo::server::ParseOpenAiResponseControls(body, &chat) &&
             chat.parallel_tool_calls && chat.forced_tool_name.empty(),
         "null Responses parallel control retains default");
  chat.forced_tool_name = "f";
  Expect(!gufo::server::ParseOpenAiResponseControls(
             gufo::json::parse(R"({"tool_choice":"none"})"), &chat) &&
             chat.forced_tool_name.empty() &&
             chat.tool_choice == gufo::server::ChatRequest::ToolChoice::kNone,
         "an explicit choice clears inherited named-tool metadata");
  FakeBackend backend;
  Expect(gufo::server::HandleOpenAiChat(Request(body.dump()), backend).status ==
             400,
         "Chat Completions parallel control still requires a boolean");
}

void TestResponsesOutput() {
  using Backend = gufo::server::TextGenerationBackend;
  for (const bool reasoning : {false, true}) {
    for (const bool limited : {false, true}) {
      FakeBackend backend;
      backend.pieces =
          reasoning ? std::vector<std::string>{"Check ", "\xE2\x94",
                                               "\x8C</think>", "\nAnswer"}
                    : std::vector<std::string>{"Answer ", "\xE2\x94", "\x8C"};
      backend.finish_reason = limited ? Backend::FinishReason::kLength
                                      : Backend::FinishReason::kStop;
      backend.reasoning_tokens = reasoning ? 3 : 0;
      gufo::server::ChatRequest chat;
      chat.reasoning.enabled = reasoning;
      const auto buffered = gufo::server::CreateOpenAiResponse(
          Request("{}"), backend, chat, 0, {}, false);
      const auto body = gufo::json::parse(buffered.body);
      const auto stream = gufo::server::CreateOpenAiResponse(
          Request("{}"), backend, chat, 0, {}, true);
      std::vector<gufo::json::Value> events;
      std::string text, thought;
      stream.streaming_body([&](std::string_view chunk) {
        const auto begin = chunk.find("\ndata: ");
        Expect(begin != std::string::npos, "Responses SSE has event and data");
        auto event = gufo::json::parse(chunk.substr(begin + 7));
        const auto type = event.member_str("type");
        Expect(chunk.starts_with("event: " + type + "\n"),
               "SSE name matches the semantic event type");
        Expect(event.member_size("sequence_number") == events.size(),
               "Responses events have consecutive sequence numbers");
        if (type == "response.output_text.delta")
          text += event.member_str("delta");
        if (type == "response.reasoning_summary_text.delta")
          thought += event.member_str("delta");
        if (const auto* response = event.find("response")) {
          Expect(response->find("parallel_tool_calls") &&
                     !response->find("parallel_tool_calls")->as_bool() &&
                     response->member_str("tool_choice") == "none" &&
                     response->find("tools")->items().empty(),
                 "Lifecycle events declare the supported tool policy");
        }
        events.push_back(std::move(event));
        return true;
      });
      Expect(events.front().member_str("type") == "response.created" &&
                 events[1].member_str("type") == "response.in_progress",
             "Responses starts with the lifecycle events");
      Expect(events.back().member_str("type") ==
                 (limited ? "response.incomplete" : "response.completed"),
             "Responses reports its terminal status");
      const auto& terminal = *events.back().find("response");
      Expect(text == (reasoning ? "Answer" : "Answer ┌") &&
                 thought == (reasoning ? "Check ┌" : ""),
             "Responses preserves UTF-8 and separates reasoning from text");
      const auto& items = terminal.find("output")->items();
      const auto& buffered_items = body.find("output")->items();
      Expect(items.size() == buffered_items.size(),
             "Buffered and streamed Responses have the same output items");
      for (std::size_t i = 0; i < items.size(); ++i) {
        const auto field =
            items[i].member_str("type") == "reasoning" ? "summary" : "content";
        Expect(items[i].find(field)->dump() ==
                   buffered_items[i].find(field)->dump(),
               "Buffered and streamed text/reasoning agree");
      }
      Expect(terminal.find("usage")
                     ->find("input_tokens_details")
                     ->member_size("cached_tokens") == 5,
             "Responses retains prompt-cache usage");
      for (const auto* response : {&body, &terminal}) {
        Expect(response->find("parallel_tool_calls") &&
                   !response->find("parallel_tool_calls")->as_bool() &&
                   response->member_str("tool_choice") == "none" &&
                   response->find("tools")->items().empty(),
               "Responses includes SDK-required tool fields");
        const auto& usage = *response->find("usage");
        Expect(usage.find("input_tokens_details")
                           ->member_size("cache_write_tokens") == 2 &&
                   usage.find("output_tokens_details")
                           ->member_size("reasoning_tokens") ==
                       backend.reasoning_tokens &&
                   usage.member_size("output_tokens") == backend.pieces.size(),
               "Responses includes new-cache and actual reasoning usage");
      }
    }
  }
}

void TestResponsesLogprobs() {
  using Backend = gufo::server::TextGenerationBackend;
  using Value = gufo::json::Value;
  using Initial = Backend::InitialOutputState;
  const std::string call =
      "<tool_call>\n<function=record>\n<parameter=value>repeat\n"
      "</parameter>\n</function>\n</tool_call>";
  struct Fixture {
    std::vector<std::string> pieces;
    std::vector<std::size_t> visible;
    Initial initial = Initial::kContent;
    bool tools = false;
    bool structured = false;
    bool deepseek = false;
  };
  const std::vector<Fixture> fixtures{
      {{"Hel", "lo", ""}, {0, 1}},
      // Separator-only tokens are hidden; a token spanning the boundary still
      // supplies the score for its visible answer text.
      {{"\r", "\n", "answer"}, {2}, Initial::kContentAfterReasoning},
      {{"\nanswer"}, {0}, Initial::kContentAfterReasoning},
      {{"\n", call, "\n", "repeat"},
       {2, 3},
       Initial::kContentAfterReasoning,
       true},
      {{"\r", "\n", "{\"answer\":9}"},
       {2},
       Initial::kContentAfterReasoning,
       false,
       true},
      {{"only thought", ""}, {}, Initial::kReasoning},
      {{call, "\n"}, {}, Initial::kContent, true},
      {{"repeat" + call + "repeat"}, {0}, Initial::kContent, true},
      {{"repeat", "<｜DSML｜ calls><｜DSML｜ invoke name=\"record\">",
        "<｜DSML｜ parameter name=\"value\" "
        "string=\"true\">repeat</｜DSML｜ parameter>",
        "</｜DSML｜ invoke></｜DSML｜ calls>", "repeat"},
       {0, 4},
       Initial::kContent,
       true,
       false,
       true},
      {{"<think>", "repeat", "</thi", "nk>", "\n", "repeat", "!"},
       {5, 6},
       Initial::kReasoning},
      {{" \n", "<thi", "nk>", "secret", "</think>", "\n", "answer"},
       {6},
       Initial::kAuto},
      {{"secret</think>answer"}, {0}, Initial::kReasoning},
      {{"A", "\xc3", "\xa9", "Z"}, {0, 1, 2, 3}},
      {{"\xe2", "A", "\xe2"}, {0, 1, 2}},
      {{"literal <", "tool_call>", "text"}, {0, 1, 2}},
      {{"repeat", " <", "not-a-call>"}, {0, 1, 2}, Initial::kContent, true},
      {{"repeat", " ", "<tool", "_call>\n<function=record>\n",
        "<parameter=value>repeat\n</parameter>\n</function>\n</tool_call>",
        "\n", "repeat"},
       {0, 1, 5, 6},
       Initial::kContent,
       true},
      {{call, "\n", "repeat"}, {1, 2}, Initial::kContent, true},
      {{"repeat", "</think>\n", call, "\n", "repeat"},
       {3, 4},
       Initial::kReasoning,
       true},
      {{"{\"tag\":\"", "<think>", "<tool_call>", "\"}"},
       {0, 1, 2, 3},
       Initial::kContent,
       false,
       true},
  };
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
          Expect(!gufo::server::ParseOpenAiResponseControls(body, &chat),
                 "Responses logprobs tool fixture parses");
          backend.Use(fixture.deepseek ? Dialect::kDeepSeek : Dialect::kQwen);
        }
        if (fixture.structured) {
          Expect(!gufo::server::ParseOpenAiResponseControls(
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
            gufo::json::parse(gufo::server::CreateOpenAiResponse(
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
        const auto buffered = gufo::server::CreateOpenAiResponse(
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
        const auto stream = gufo::server::CreateOpenAiResponse(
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

void TestResponsesLiveAndCancellation() {
  FakeBackend backend;
  gufo::sampling::SamplingConfig sampling;
  sampling.logprobs = 1;
  backend.logprob_pieces = {{{{1, "<tool_call>first", -1}}},
                            {{{2, "second", -2}}}};
  backend.pieces = {"<tool_call>first", "second"};
  backend.block_after_first_piece = true;
  auto response = gufo::server::CreateOpenAiResponse(Request("{}"), backend, {},
                                                     0, sampling, true);
  std::atomic<bool> first{false};
  std::jthread writer([&] {
    response.streaming_body([&](std::string_view chunk) {
      if (chunk.find("event: response.output_text.delta") !=
          std::string::npos) {
        if (!first)
          Expect(chunk.find(R"("logprob":-1)") != std::string::npos,
                 "Responses streams logprobs before generation finishes");
        first = true;
      }
      return true;
    });
  });
  Expect(backend.WaitForFirstPiece() && first && !backend.completed,
         "Responses sends text before generation completes");
  backend.Release();
  writer.join();

  backend.block_after_first_piece = false;
  backend.completed = false;
  auto cancelled = gufo::server::CreateOpenAiResponse(Request("{}"), backend,
                                                      {}, 0, sampling, true);
  bool terminal = false;
  cancelled.streaming_body([&](std::string_view chunk) {
    terminal |= chunk.find("event: response.completed") != std::string::npos;
    return chunk.find("event: response.output_text.delta") == std::string::npos;
  });
  Expect(!terminal && !backend.completed,
         "Responses disconnect cancels generation without a completed event");
}

}  // namespace

void TestStreamingPromptProgress() {
  FakeBackend backend;
  backend.pieces = {"Hel", "lo"};
  backend.progress = {{.total = 7, .cache = 5, .processed = 5, .time_ms = 0},
                      {.total = 7, .cache = 5, .processed = 7, .time_ms = 3}};
  const auto stream = [&](std::string_view options) {
    auto response = gufo::server::HandleOpenAiChat(
        Request(
            R"({"model":"test-model","messages":[{"role":"user","content":"hello"}],)"
            R"("stream":true)" +
            std::string(options) + "}"),
        backend);
    Expect(response.status == 200 && response.streaming_body,
           "progress request streams");
    std::string output;
    response.streaming_body([&](std::string_view chunk) {
      output.append(chunk);
      return true;
    });
    return output;
  };

  const auto output = stream(R"(,"return_progress":true)");
  const auto first = output.find(
      R"("delta":{},"finish_reason":null}],)"
      R"("prompt_progress":{"total":7,"cache":5,"processed":5,"time_ms":0}})");
  const auto last = output.find(
      R"("delta":{},"finish_reason":null}],)"
      R"("prompt_progress":{"total":7,"cache":5,"processed":7,"time_ms":3}})");
  const auto content = output.find(R"("content":"Hel")");
  Expect(first != std::string::npos && last != std::string::npos &&
             first < last && last < content,
         "empty-delta prompt progress chunks precede streamed content");

  for (const auto* options :
       {"", R"(,"return_progress":false)", R"(,"return_progress":null)"}) {
    Expect(stream(options).find("prompt_progress") == std::string::npos,
           "prompt progress is opt-in");
  }

  const auto invalid = gufo::server::HandleOpenAiChat(
      Request(
          R"({"model":"test-model","messages":[{"role":"user","content":"hello"}],)"
          R"("stream":true,"return_progress":"yes"})"),
      backend);
  Expect(invalid.status == 400 &&
             invalid.body.find("invalid_return_progress") != std::string::npos,
         "return_progress must be a boolean");
}

void TestResponsesPromptProgress() {
  FakeBackend backend;
  backend.pieces = {"Hel", "lo"};
  backend.progress = {{.total = 7, .cache = 5, .processed = 5, .time_ms = 0},
                      {.total = 7, .cache = 5, .processed = 7, .time_ms = 3}};
  for (const auto* setting : {"true", "false", "null"}) {
    gufo::server::ChatRequest chat;
    const auto body = gufo::json::parse(std::string(R"({"return_progress":)") +
                                        setting + "}");
    Expect(!gufo::server::ParseOpenAiResponseControls(body, &chat),
           "Responses accepts boolean and null progress settings");
    const auto response = gufo::server::CreateOpenAiResponse(
        Request(body.dump()), backend, chat, 8, {}, true);
    std::size_t sequence = 0, progress_count = 0;
    bool content_seen = false;
    response.streaming_body([&](std::string_view chunk) {
      const auto offset = chunk.find("data: ");
      Expect(offset != std::string_view::npos, "Responses SSE contains data");
      const auto event = gufo::json::parse(chunk.substr(offset + 6));
      Expect(event.member_size("sequence_number") == sequence++,
             "progress preserves contiguous Responses sequence numbers");
      if (const auto* progress = event.find("prompt_progress")) {
        Expect(
            !content_seen &&
                event.member_str("type") == "response.in_progress" &&
                event.find("response")->member_str("status") == "in_progress",
            "Responses progress precedes content in an in_progress event");
        Expect(
            progress->member_size("processed") == (progress_count == 0 ? 5 : 7),
            "Responses progress preserves cached and processed counts");
        ++progress_count;
      }
      content_seen |= event.member_str("type") == "response.output_text.delta";
      return true;
    });
    Expect(content_seen && progress_count == (chat.return_progress ? 2 : 0),
           "Responses progress is opt-in and preserves content");
  }
  gufo::server::ChatRequest chat;
  Expect(gufo::server::ParseOpenAiResponseControls(
             gufo::json::parse(R"({"return_progress":1})"), &chat)
             .has_value(),
         "Responses rejects non-boolean progress settings");
}

// Issue #383: the model repeats the closing framing of a call it just made, and
// a client that stores assistant content replays that markup as history on
// every later turn. Issue #266: the same framing folded into an argument value
// or an unfinished call silently dropped. Both are parse-path defects, so they
// are covered here for buffered and streamed transports.
void TestToolClosingFraming() {
  using gufo::json::Value;
  const auto schema = gufo::json::parse(R"({
    "model":"test-model", "messages":[{"role":"user","content":"use f"}],
    "tools":[{"type":"function","function":{"name":"f","parameters":{
      "type":"object","properties":{"text":{"type":"string"}},
      "required":["text"],"additionalProperties":false}}}]
  })");
  const std::string call =
      "<tool_call><function=f><parameter=text>\n42\n</parameter></function></"
      "tool_call>";
  const std::string inline_call =
      "<tool_call><function=f><parameter=text>42</parameter></function></"
      "tool_call>";
  const std::string envelope =
      "<invoke name=\"f\"><parameter name=\"text\">x</parameter></invoke>";
  const std::string raw_xml =
      "<invoke name=\"documentation\"><parameter "
      "name=\"text\">x</parameter></invoke>";
  struct Case {
    std::string text;
    std::size_t calls;
    std::string argument;
    std::string content;
  };
  const std::vector<Case> qwen_cases{
      {"I'll update `config.py\n" + call, 1, R"({"text":"42"})",
       "I'll update `config.py\n"},
      {"Let`s write it.\n" + call, 1, R"({"text":"42"})", "Let`s write it.\n"},
      {"looks like `" + call + "` and no call.", 0, "",
       "looks like `" + call + "` and no call."},
      {"looks like ``" + call + "`` and no call.", 0, "",
       "looks like ``" + call + "`` and no call."},
      {"looks like `" + call, 1, R"({"text":"42"})", "looks like `"},
      {"looks like ``" + call, 1, R"({"text":"42"})", "looks like ``"},
      {"`example\n\n" + call, 1, R"({"text":"42"})", "`example\n\n"},
      {"looks like `literal <think>\n" + call + "`", 0, "",
       "looks like `literal <think>\n" + call + "`"},
      {call + "\n</invoke>\n</parameter>\n</function>\n", 1, R"({"text":"42"})",
       ""},
      {call + "\n</function>\n" + call, 2, R"({"text":"42"})", ""},
      {call + "\n" + envelope, 1, R"({"text":"42"})", ""},
      {call + "\n</invoke>\n<|im_end|>", 1, R"({"text":"42"})",
       std::string(kImEnd)},
      {"</invoke>\n" + call, 1, R"({"text":"42"})", "</invoke>\n"},
      // #786: these are parser fixtures, independent of whether a model obeys
      // a request to copy a literal closer. Qwen27 Q4 omits it before a call;
      // Q8 can emit a call when asked for the closer alone.
      {call, 1, R"({"text":"42"})", ""},
      {"</invoke>\n\n" + call, 1, R"({"text":"42"})", "</invoke>\n\n"},
      {"</invoke>", 0, "", "</invoke>"},
      // The prose shapes of tool_reasoning.py ENVELOPE_CASES, which Qwen27 Q4
      // answers with a terminal call instead of writing them.
      {"</invoke>\nIt closes an invoke element.", 0, "",
       "</invoke>\nIt closes an invoke element."},
      {"<｜DSML｜ invoke name=\"f\">", 0, "", "<｜DSML｜ invoke name=\"f\">"},
      {"The call opens with `<invoke name=\"f\">` and that is only the opener.",
       0, "",
       "The call opens with `<invoke name=\"f\">` and that is only the "
       "opener."},
      {"Text </parameter>", 0, "", "Text </parameter>"},
      {"The token is <|im_end|>", 0, "", "The token is <|im_end|>"},
      {"<parameter>x</parameter>", 0, "", "<parameter>x</parameter>"},
      {raw_xml, 0, "", raw_xml},
      {"Raw XML: " + raw_xml, 0, "", "Raw XML: " + raw_xml},
      {envelope, 0, "", ""},
      {"Planning.\n" + envelope, 0, "", "Planning."},
      {"<invoke name=\"f\"><parameter name=\"text\">x", 0, "", ""},
      {"Planning.\n<parameter=text>\nx\n</parameter>\n</function>\n</"
       "tool_call>",
       0, "",
       "Planning.\n<parameter=text>\nx\n</parameter>\n</function>\n</"
       "tool_call>"},
      {"<function=f><parameter=text>x</parameter></function>", 0, "",
       "<function=f><parameter=text>x</parameter></function>"},
      {"```xml\n" + envelope + "\n```", 0, "", "```xml\n" + envelope + "\n```"},
      {"`" + envelope + "` and prose", 0, "", "`" + envelope + "` and prose"},
      {"```python\nprint(1)\n" + call, 1, R"({"text":"42"})",
       "```python\nprint(1)\n"},
      {"```xml\n" + call + "\n```", 0, "", "```xml\n" + call + "\n```"},
      {"```xml\n" + call + "\n```\n" + call, 1, R"({"text":"42"})",
       "```xml\n" + call + "\n```\n"},
      {"`" + inline_call + "`", 0, "", "`" + inline_call + "`"},
      {"``" + inline_call + "``", 0, "", "``" + inline_call + "``"},
      {"```xml\n<tool_call><function=unknown></function></tool_call>", 0, "",
       "```xml\n<tool_call><function=unknown></function></tool_call>"},
      {"```xml\n<tool_call><function=f></function></tool_call>", 0, "",
       "```xml\n<tool_call><function=f></function></tool_call>"},
      {"```xml\n<tool_call><function=f><parameter=extra>x</parameter></"
       "function></tool_call>",
       0, "",
       "```xml\n<tool_call><function=f><parameter=extra>x</parameter></"
       "function></tool_call>"},
      {"<tool_call><function=f><parameter=text>\nEOS = "
       "\"<|im_end|>\"\n</parameter></function></tool_call>",
       1, R"({"text":"EOS = \"<|im_end|>\""})", ""},
      {"<tool_call><function=f><parameter=text>\n<|im_start|><|endoftext|>"
       "<|not_a_vocab_entry|>\n</parameter></function></tool_call>",
       1, R"({"text":"<|im_start|><|endoftext|><|not_a_vocab_entry|>"})", ""},
      {"<tool_call><function=f><parameter=text>\n</invoke>\n</parameter></"
       "function></tool_call>",
       1, R"({"text":"</invoke>"})", ""},
  };
  // As in llama.cpp, DeepSeek output is content outside its native block,
  // which ends the output: client envelopes and closers are never removed.
  const std::string dsml =
      "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n"
      "<｜DSML｜ parameter name=\"text\" string=\"true\">42"
      "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
  const std::vector<Case> deepseek_cases{
      {envelope, 0, "", envelope},
      {"Planning.\n" + envelope, 0, "", "Planning.\n" + envelope},
      {"<invoke name=\"f\"><parameter name=\"text\">x", 0, "",
       "<invoke name=\"f\"><parameter name=\"text\">x"},
      {"</invoke>\n</parameter>", 0, "", "</invoke>\n</parameter>"},
      {call, 0, "", call},
      {"</invoke>" + dsml, 1, R"({"text":"42"})", "</invoke>"},
      {"Planning.\n" + envelope + dsml, 1, R"({"text":"42"})",
       "Planning.\n" + envelope},
  };
  using Format = Dialect;
  for (const auto& [format, cases] :
       {std::pair{Format::kQwen, &qwen_cases},
        std::pair{Format::kDeepSeek, &deepseek_cases}})
    for (const auto& item : *cases) {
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
              gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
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

void TestUnconstrainedQuoteFallbackChecksSchema() {
  const std::string prefix = "```python\nprint(1)\n";
  const std::string valid =
      "<tool_call>\n<function=f>\n<parameter=text>42</parameter>\n</"
      "function>\n</tool_call>";
  const std::string wrong =
      "<tool_call><function=f><parameter=text>43</parameter></function></"
      "tool_call>";
  const std::string missing = "<tool_call><function=f></function></tool_call>";
  struct Case {
    std::string text;
    bool call;
    std::string content;
  };
  for (const auto& item : std::vector<Case>{
           {prefix + valid, true, prefix},
           {prefix + wrong, false, prefix + wrong},
           {prefix + missing, false, prefix + missing},
           {"looks like `" + valid + "`", false, "looks like `" + valid + "`"},
           {"looks like ``" + valid + "``", false,
            "looks like ``" + valid + "``"},
           {"looks like `" + valid, true, "looks like `"},
           {"I'll update `config.py\n" + valid, true,
            "I'll update `config.py\n"},
           {"Let`s write it.\n" + valid, true, "Let`s write it.\n"},
           {"looks like ``" + valid, true, "looks like ``"},
           {"looks like `" + wrong, false, "looks like `" + wrong},
           {"looks like `" + missing, false, "looks like `" + missing},
           {"looks like `" + wrong + "\n\n", false,
            "looks like `" + wrong + "\n\n"},
       }) {
    for (const bool constrained : {false, true}) {
      for (const bool stream : {false, true}) {
        for (const bool bytewise : {false, true}) {
          gufo::server::ChatRequest chat;
          chat.reasoning.enabled = false;
          Expect(
              !gufo::server::ParseOpenAiResponseControls(
                  gufo::json::parse(
                      R"({"tools":[{"type":"function","name":"f","parameters":{"type":"object","properties":{"text":{"type":"string","const":"42"}},"required":["text"],"additionalProperties":false}}]})"),
                  &chat),
              "fallback fixture has valid tool controls");
          chat.constrained_tools = constrained;
          FakeBackend backend;
          backend.tool_format =
              gufo::sampling::JsonConstraint::ToolFormat::kQwen;
          if (bytewise)
            for (const char byte : item.text)
              backend.pieces.emplace_back(1, byte);
          else
            backend.pieces.push_back(item.text);
          const auto response = gufo::server::CreateOpenAiResponse(
              Request("{}"), backend, chat, 512, {}, stream);
          gufo::json::Value output;
          std::string streamed;
          if (!stream)
            output = gufo::json::parse(response.body);
          else
            response.streaming_body([&](std::string_view chunk) {
              const auto offset = chunk.find("data: ");
              const auto event = gufo::json::parse(chunk.substr(offset + 6));
              if (event.member_str("type") == "response.output_text.delta")
                streamed += event.member_str("delta");
              if (event.member_str("type") == "response.completed")
                output = *event.find("response");
              return true;
            });
          std::string content;
          std::size_t calls = 0;
          for (const auto& part : output.find("output")->items()) {
            if (part.member_str("type") == "function_call") {
              ++calls;
              Expect(part.member_str("name") == "f" &&
                         part.member_str("arguments") == R"({"text":"42"})",
                     "fallback emits exactly the declared schema-valid call");
            }
            if (part.member_str("type") == "message") {
              for (const auto& text : part.find("content")->items())
                content += text.member_str("text");
            }
          }
          Expect(calls == (item.call ? 1u : 0u),
                 "both parser paths apply unfinished-quote schema checks and "
                 "protect "
                 "inline quotations");
          Expect(content == item.content,
                 "quoted documentation and invalid fence examples stay "
                 "byte-exact");
          if (stream)
            Expect(streamed == content,
                   "streamed documentation agrees with the final response");
        }
      }
    }
  }
}

void TestUnfinishedInlineReasoningFallback() {
  const std::string prefix = "Check `foo then\n";
  const std::string valid =
      "<tool_call><function=f><parameter=text>42</parameter></function></"
      "tool_call>";
  const std::string wrong =
      "<tool_call><function=f><parameter=text>43</parameter></function></"
      "tool_call>";
  const std::string missing = "<tool_call><function=f></function></tool_call>";
  struct Case {
    std::string text;
    bool call;
    std::string reasoning;
    std::string content;
  };
  for (const auto& item : std::vector<Case>{
           {prefix + valid, true, prefix, ""},
           {prefix + valid + "</think>", true, prefix, ""},
           {prefix + wrong, false, prefix + wrong, ""},
           {prefix + missing, false, prefix + missing, ""},
           {prefix + wrong + "</think>Answer", false, prefix + wrong, "Answer"},
           {prefix + valid + "`</think>Answer", false, prefix + valid + "`",
            "Answer"},
           {prefix + valid + "`</think>" + valid, true, prefix + valid + "`",
            ""},
       }) {
    for (const bool stream : {false, true})
      for (const bool bytewise : {false, true}) {
        gufo::server::ChatRequest chat;
        chat.reasoning.enabled = true;
        Expect(
            !gufo::server::ParseOpenAiResponseControls(
                gufo::json::parse(
                    R"({"tools":[{"type":"function","name":"f","parameters":{"type":"object","properties":{"text":{"type":"string","const":"42"}},"required":["text"],"additionalProperties":false}}]})"),
                &chat),
            "reasoning fallback fixture has valid controls");
        // Exercise the legacy implicit transition before </think>. Constrained
        // reasoning deliberately requires the explicit phase delimiter.
        chat.constrained_tools = false;
        FakeBackend backend;
        backend.tool_format = gufo::sampling::JsonConstraint::ToolFormat::kQwen;
        const auto& raw = item.text;
        if (bytewise)
          for (const char byte : raw)
            backend.pieces.emplace_back(1, byte);
        else
          backend.pieces = {raw};
        const auto response = gufo::server::CreateOpenAiResponse(
            Request("{}"), backend, chat, 512, {}, stream);
        gufo::json::Value output;
        std::string streamed_content, streamed_reasoning;
        if (!stream)
          output = gufo::json::parse(response.body);
        else
          response.streaming_body([&](std::string_view chunk) {
            const auto event =
                gufo::json::parse(chunk.substr(chunk.find("data: ") + 6));
            if (event.member_str("type") == "response.output_text.delta")
              streamed_content += event.member_str("delta");
            if (event.member_str("type") ==
                "response.reasoning_summary_text.delta")
              streamed_reasoning += event.member_str("delta");
            if (event.member_str("type") == "response.completed")
              output = *event.find("response");
            return true;
          });
        std::string content, reasoning;
        std::size_t calls = 0;
        for (const auto& part : output.find("output")->items()) {
          if (part.member_str("type") == "function_call") {
            ++calls;
            Expect(part.member_str("name") == "f" &&
                       part.member_str("arguments") == R"({"text":"42"})",
                   "recovered reasoning call satisfies its complete schema");
          }
          for (const auto* field : {"content", "summary"})
            if (const auto* parts = part.find(field)) {
              for (const auto& text : parts->items())
                (std::string_view(field) == "summary" ? reasoning : content) +=
                    text.member_str("text");
            }
        }
        if (calls != (item.call ? 1u : 0u) || content != item.content ||
            Trimmed(reasoning) != Trimmed(item.reasoning)) {
          std::cerr << "Reasoning fallback: " << raw << "\nstream=" << stream
                    << " bytewise=" << bytewise << "\ncontent=" << content
                    << "\nreasoning=" << reasoning << "\ncalls=" << calls
                    << '\n';
        }
        Expect(calls == (item.call ? 1u : 0u),
               "an unfinished reasoning quote recovers only a declared "
               "schema-valid call");
        Expect(content == item.content &&
                   Trimmed(reasoning) == Trimmed(item.reasoning),
               "quoted or rejected examples remain in their original phase");
        if (stream)
          Expect(streamed_content == content &&
                     Trimmed(streamed_reasoning) == Trimmed(reasoning),
                 "held reasoning and content agree with final output");
      }
  }
}

// Issue #383 follow-up: a model answering *about* the dialect names its tags,
// and that prose must survive as content. Captured from the live session whose
// reply was truncated at the first inline mention (assistant row 103597) while
// a phantom `terminal` call carrying "..." reached the client and ran.
void TestProseAboutTheDialectIsNotACall() {
  using gufo::json::Value;
  const auto schema = gufo::json::parse(R"({
    "model":"test-model",
    "messages":[{"role":"user","content":"why was it a bug"}],
    "tools":[{"type":"function","function":{"name":"f","parameters":{
      "type":"object","properties":{"text":{"type":"string"}},
      "required":["text"]}}}]
  })");
  const std::string message =
      "Got it — no comment posted. Here's the explanation, just for you.\n"
      "\n"
      "## Why it was a bug\n"
      "\n"
      "**The setup.** The Qwen chat model was trained to signal tool calls "
      "with special markup: `<tool_call>`. The server's job is to act as a "
      "**translator**: it watches the raw token stream, converts that markup "
      "into the structured tool_calls field of the OpenAI API, and makes sure "
      "the *rest* of the markup never appears as text.\n"
      "\n"
      "1. **Closing tags escaped into content.** When the call parsed, gufo "
      "removed the opening envelope but let the tail — `</parameter>`, "
      "`</invoke>`, `</function>` — escape into content.\n"
      "\n"
      "The client repeats `<invoke name=\"terminal\">` in history, so the "
      "model mimics that dialect. Quoted, the shape is:\n"
      "\n"
      "```\n"
      "<invoke name=\"f\">\n"
      "<parameter name=\"text\">x</parameter>\n"
      "</invoke>\n"
      "```\n"
      "\n"
      "The same holds for `<|tool_call|>` and for `<function=f>`. Nothing "
      "above is a call being made, and none of it may be cut.";
  for (bool stream : {false, true}) {
    for (bool bytewise : {false, true}) {
      auto body = schema;
      body["stream"] = stream;
      body["tool_choice"] = "auto";
      FakeBackend backend;
      if (bytewise) {
        for (char byte : message)
          backend.pieces.emplace_back(1, byte);
      } else {
        backend.pieces.push_back(message);
      }
      const auto response =
          gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
      Expect(response.status == 200, "an answer about the dialect is served");
      std::vector<Value> calls;
      std::string content;
      if (!stream) {
        const auto output = gufo::json::parse(response.body);
        const auto& choice =
            *output.find("choices")->items()[0].find("message");
        if (const auto* text = choice.find("content");
            text && text->is_string())
          content = text->get_str();
        if (const auto* found = choice.find("tool_calls"))
          calls.assign(found->items().begin(), found->items().end());
      } else {
        std::string output;
        response.streaming_body([&](std::string_view part) {
          output += part;
          return true;
        });
        std::size_t cursor = 0;
        while ((cursor = output.find("data: ", cursor)) != std::string::npos) {
          const auto begin = cursor + 6;
          cursor = output.find('\n', begin);
          const auto payload = output.substr(begin, cursor - begin);
          if (payload == "[DONE]")
            break;
          const auto event = gufo::json::parse(payload);
          const auto* choices = event.find("choices");
          if (!choices || choices->empty())
            continue;
          const auto* delta = choices->items()[0].find("delta");
          if (!delta)
            continue;
          content += delta->member_str("content");
          if (const auto* found = delta->find("tool_calls"))
            AppendToolDeltas(calls, *found, stream);
        }
      }
      if (calls.empty() && Trimmed(content) != Trimmed(message))
        std::cerr << "Prose about the dialect, stream=" << stream
                  << " bytewise=" << bytewise
                  << "\nExpected content: " << message
                  << "\nActual content: " << content << '\n';
      Expect(calls.empty(), "prose that names the dialect is not a call");
      Expect(Trimmed(content) == Trimmed(message),
             "an answer about the dialect survives in full");
    }
  }
}

/// A bracket-dense line, in units that never split across pieces.
std::string AngleUnits(std::size_t units) {
  std::string text;
  text.reserve(units * 3);
  for (std::size_t i = 0; i < units; ++i)
    text += "<a>";
  return text;
}

/// Bracket-dense content is ordinary text: every '<' in it is one probe for the
/// parser, and a held or dropped run shows up as text that lost its brackets.
///
/// This is the deterministic form of the live case. Asked to repeat such a
/// line, a model runs away into a repetition loop and never stops, so the live
/// case reports a model runaway rather than a framing failure.
void TestBracketDenseContent() {
  constexpr std::size_t kUnits = 2000;
  constexpr std::size_t kUnitsPerPiece = 30;
  const std::string dense = AngleUnits(kUnits);
  // The tail is what the framing rules act on: a pipe-shaped spelling the
  // vocabulary does not own is prose, whether it is complete or still arriving.
  const std::vector<std::string> tails{"", "<|not_a_vocab|>",
                                       "<|not_a_vocab_entry"};
  for (const std::string& tail : tails) {
    FakeBackend backend;
    for (std::size_t offset = 0; offset < dense.size();
         offset += kUnitsPerPiece * 3)
      backend.pieces.push_back(dense.substr(offset, kUnitsPerPiece * 3));
    if (!tail.empty())
      backend.pieces.push_back(tail);

    auto body = gufo::json::parse(
        R"({"model":"test-model","messages":[{"role":"user","content":"echo it"}],)"
        R"("reasoning_effort":"none"})");
    const auto buffered =
        gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
    const auto parsed = gufo::json::parse(buffered.body);
    const auto* message = parsed.find("choices")->items()[0].find("message");
    Expect(message->member_str("content") == dense + tail,
           "bracket-dense prose and its tail survive verbatim");

    body["stream"] = true;
    const auto streamed =
        gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
    std::string content;
    streamed.streaming_body([&](std::string_view chunk) {
      if (chunk == "data: [DONE]\n\n")
        return true;
      const auto event = gufo::json::parse(chunk.substr(6));
      for (const auto& choice : event.find("choices")->items()) {
        const auto* delta = choice.find("delta");
        if (delta)
          content += delta->member_str("content");
      }
      return true;
    });
    Expect(content == dense + tail,
           "the streaming path retains bracket-dense prose and its tail");
  }
}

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

ToolBoundaryOutput ToolBoundaryRequest(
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
    response = gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
  else {
    gufo::server::ChatRequest chat;
    Expect(!gufo::server::ParseOpenAiResponseControls(body, &chat),
           "tag boundary controls parse");
    if (dialect && dialect->unconstrained)
      chat.constrained_tools = false;
    response = api == 1 ? gufo::server::CreateOpenAiResponse(
                              Request("{}"), backend, chat, 4096, {}, stream)
                        : gufo::server::CreateAnthropicMessage(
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

void TestToolTagBoundaries() {
  using Format = Dialect;
  using Initial = FakeBackend::InitialOutputState;
  using Finish = FakeBackend::FinishReason;
  const auto bytewise = [](const std::string& raw) {
    std::vector<std::string> pieces;
    for (const char byte : raw)
      pieces.emplace_back(1, byte);
    return pieces;
  };
  for (const auto format : {Format::kQwen, Format::kDeepSeek}) {
    const bool qwen = format == Format::kQwen;
    for (const auto initial : {Initial::kReasoning, Initial::kAuto})
      for (const auto finish : {Finish::kLength, Finish::kStopSequence}) {
        const std::string phase = "<think>Check.</think>\n";
        for (const int api : {0, 1, 2})
          for (std::size_t cut = 0; cut <= phase.size(); ++cut) {
            const auto raw = phase.substr(0, cut);
            const auto buffered =
                ToolBoundaryRequest({raw}, format, api, false, initial, finish);
            const auto streamed = ToolBoundaryRequest(
                bytewise(raw), format, api, true, initial, finish);
            Expect(
                !streamed.failed && !buffered.failed &&
                    streamed.arguments.empty() &&
                    streamed.content == buffered.content &&
                    streamed.reasoning == buffered.reasoning &&
                    streamed.reasoning.find("<think>") == std::string::npos &&
                    streamed.reasoning.find("</think>") == std::string::npos,
                "interruption within a thinking tag preserves the admitted "
                "phase without opening a tool");
          }
      }
    for (const std::string frame : {"\n", "\r\n"}) {
      if (!qwen && frame == "\r\n")
        continue;
      const std::string opening =
          qwen ? "<tool_call>\n<function=record>\n<parameter=text>" + frame
               : "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"record\">\n"
                 "<｜DSML｜ parameter name=\"text\" string=\"true\">";
      const std::string closing =
          qwen ? frame + "</parameter>" + frame + "</function>\n</tool_call>"
               : "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</"
                 "｜DSML｜ calls>";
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
              std::cerr << "tag split format=" << qwen << " api=" << api
                        << " cut=" << cut << " raw=" << raw << '\n';
            Expect(!streamed.failed &&
                       streamed.arguments == buffered.arguments &&
                       streamed.names == buffered.names &&
                       streamed.content.empty() && streamed.reasoning.empty(),
                   "all tag splits preserve values and hide native framing");
          }
        }
      }
      const std::string call = opening + "value" + closing;
      const std::string noop =
          qwen ? "<tool_call>\n<function=noop>\n</function>\n</tool_call>"
               : "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"noop\">\n"
                 "</｜DSML｜ invoke>\n</｜DSML｜ calls>";
      for (const auto initial :
           {Initial::kContent, Initial::kReasoning, Initial::kAuto})
        for (const bool implicit : {false, true}) {
          if (implicit && initial != Initial::kReasoning)
            continue;
          const auto prefix =
              initial == Initial::kContent ? std::string{}
              : implicit                   ? std::string("Check tags.\n\n")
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
          const auto initial =
              enabled ? Initial::kReasoning : Initial::kContent;
          for (const bool stream : {false, true}) {
            const auto output = ToolBoundaryRequest(bytewise(raw), format, api,
                                                    stream, initial);
            Expect(!output.failed &&
                       Trimmed(output.reasoning) ==
                           (enabled ? "Check tags." : "") &&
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
            Expect(!streamed.failed && !buffered.failed &&
                       streamed.arguments.size() >= buffered.arguments.size() &&
                       streamed.arguments.size() <=
                           buffered.arguments.size() + 1 &&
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
}

void TestStreamingQuotedAndMalformedTools() {
  using Format = Dialect;
  for (const auto format : {Format::kQwen, Format::kDeepSeek}) {
    const bool qwen = format == Format::kQwen;
    const std::string opening =
        qwen ? "<tool_call>\n<function=record>\n"
             : "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"record\">\n";
    const auto parameter = [&](const std::string& value) {
      return qwen ? "<parameter=text>\n" + value + "\n</parameter>\n"
                  : "<｜DSML｜ parameter name=\"text\" string=\"true\">" +
                        value + "</｜DSML｜ parameter>\n";
    };
    const std::string closing = qwen ? "</function>\n</tool_call>"
                                     : "</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    const auto call = opening + parameter("value") + closing;
    for (const int api : {0, 1, 2}) {
      {
        const std::string data =
            R"({"literal":"</parameter></｜DSML｜ parameter>","phase":"<think></think>","nested":"<tool_call><function=noop>"})";
        const auto raw =
            opening +
            (qwen ? "<parameter=data>\n" + data + "\n</parameter>\n"
                  : "<｜DSML｜ parameter name=\"data\" string=\"false\">" +
                        data + "</｜DSML｜ parameter>\n") +
            closing;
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
                         "\n" + opening + parameter("later ` in data") +
                         closing;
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
          Expect(
              invalid,
              "conflicting tool data is never completed into executable JSON");
        }
      }
    }
  }
}

// A parameter the schema rejects ends a streamed call's arguments; neither the
// rejected parameter nor a later unfinished value is published.
void TestStreamingStopsAtRejectedParameter() {
  using Format = Dialect;
  for (const auto format : {Format::kQwen, Format::kDeepSeek}) {
    const std::string raw =
        format == Format::kQwen
            ? "<tool_call>\n<function=record>\n<parameter=data>\nnot json\n"
              "</parameter>\n<parameter=text>\nlater value\n</parameter>\n"
              "</function>\n</tool_call>"
            : "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"record\">\n"
              "<｜DSML｜ parameter name=\"data\" string=\"false\">[]"
              "</｜DSML｜ parameter>\n"
              "<｜DSML｜ parameter name=\"text\" string=\"true\">later value"
              "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n"
              "</｜DSML｜ calls>";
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
}

void TestIncrementalToolArguments() {
  using gufo::json::Value;
  using Format = Dialect;
  const std::string value =
      "first line\nliteral </parameter> is data\n"
      "<tool_call> and <|im_end|> stay literal; \"quoted\" \\ café";
  for (const auto format : {Format::kQwen, Format::kDeepSeek})
    for (const int api : {0, 1, 2})
      for (const bool reasoning : {false, true}) {
        FakeBackend backend;
        backend.Use(format);
        backend.block_after_first_piece = true;
        const bool qwen = format == Format::kQwen;
        const std::string opening =
            qwen ? "<tool_call>\n<function=record>\n<parameter=text>\n"
                 : "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"record\">\n"
                   "<｜DSML｜ parameter name=\"text\" string=\"true\">";
        const std::string closing =
            qwen ? "\n</parameter>\n</function>\n</tool_call>"
                 : "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n"
                   "</｜DSML｜ calls>";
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
          response =
              gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
        } else {
          gufo::server::ChatRequest chat;
          Expect(!gufo::server::ParseOpenAiResponseControls(body, &chat),
                 "stream fixture controls parse");
          chat.reasoning.enabled = reasoning;
          response = api == 1
                         ? gufo::server::CreateOpenAiResponse(
                               Request("{}"), backend, chat, 512, {}, true)
                         : gufo::server::CreateAnthropicMessage(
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
        Expect(
            !gufo::server::ParseOpenAiResponseControls(body, &cancelled_chat),
            "cancelled tool controls parse");
        cancelled_chat.reasoning.enabled = reasoning;
        auto cancelled_response =
            api == 0
                ? gufo::server::HandleOpenAiChat(Request(body.dump()), backend)
            : api == 1
                ? gufo::server::CreateOpenAiResponse(
                      Request("{}"), backend, cancelled_chat, 512, {}, true)
                : gufo::server::CreateAnthropicMessage(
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

void TestParallelCallSeparatorIsNotContent() {
  // Qwen writes a newline between parallel calls and may end with one. That
  // layout is not a reply: the turn has null content, as with one call (#673).
  const std::string alpha =
      "<tool_call>\n<function=get_alpha>\n</function>\n</tool_call>";
  const std::string beta =
      "<tool_call>\n<function=get_beta>\n</function>\n</tool_call>";
  for (const bool thinking : {false, true})
    for (const bool stream : {false, true})
      for (const bool constrained : {false, true})
        for (const std::string separator : {"\n", "\n\n", " \n"}) {
          auto body = gufo::json::parse(R"({
            "model":"test-model","messages":[{"role":"user","content":"both"}],
            "parallel_tool_calls":true,"tool_choice":"auto",
            "tools":[{"type":"function","function":{"name":"get_alpha",
              "parameters":{"type":"object","properties":{}}}},
             {"type":"function","function":{"name":"get_beta",
              "parameters":{"type":"object","properties":{}}}}]})");
          body["stream"] = stream;
          body["chat_template_kwargs"]["enable_thinking"] = thinking;
          FakeBackend backend;
          if (constrained)
            backend.tool_format =
                gufo::sampling::JsonConstraint::ToolFormat::kQwen;
          const std::string raw = (thinking ? "Plan.</think>\n\n" : "") +
                                  alpha + separator + beta + "\n";
          for (char byte : raw)
            backend.pieces.emplace_back(1, byte);
          const auto response =
              gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
          std::string content;
          std::set<std::string> names;
          bool null_content = false;
          if (stream) {
            response.streaming_body([&](std::string_view chunk) {
              if (chunk == "data: [DONE]\n\n")
                return true;
              const auto event = gufo::json::parse(chunk.substr(6));
              for (const auto& choice : event.find("choices")->items())
                if (const auto* delta = choice.find("delta")) {
                  content += delta->member_str("content");
                  if (const auto* calls = delta->find("tool_calls"))
                    for (const auto& call : calls->items())
                      if (const auto* function = call.find("function"))
                        if (!function->member_str("name").empty())
                          names.insert(function->member_str("name"));
                }
              return true;
            });
          } else {
            const auto parsed = gufo::json::parse(response.body);
            const auto& message =
                *parsed.find("choices")->items()[0].find("message");
            null_content = message.find("content")->is_null();
            for (const auto& call : message.find("tool_calls")->items())
              names.insert(call.find("function")->member_str("name"));
          }
          Expect(names == std::set<std::string>{"get_alpha", "get_beta"},
                 "both parallel calls are returned");
          Expect(stream ? content.empty() : null_content,
                 "whitespace between parallel calls is not content");
        }
  // Responses and Messages share the parser; neither reports a text item.
  const std::string noop =
      "<tool_call>\n<function=noop>\n</function>\n</tool_call>";
  std::vector<std::string> pieces;
  for (char byte : noop + "\n" + noop + "\n")
    pieces.emplace_back(1, byte);
  for (const int api : {1, 2})
    for (const bool stream : {false, true}) {
      const auto out = ToolBoundaryRequest(pieces, Dialect::kQwen, api, stream);
      Expect(!out.failed && out.names.size() == 2 && out.content.empty(),
             "Responses and Messages omit whitespace between parallel calls");
    }
}

void TestLogprobs() {
  using gufo::json::Value;
  for (const bool stream : {false, true}) {
    for (const unsigned count : {0U, 1U, 2U, 20U}) {
      FakeBackend backend;
      backend.pieces = {"A", "é"};
      // Independent vLLM v0.32.0 fixture: selected token is outside top two.
      backend.logprob_pieces = {
          {{{3, "A", -3.0}, {1, "B", -0.5}, {2, "C", -1.5}}},
          {{{4, "é", -0.25}, {1, "B", -10000.0}}}};
      auto body = gufo::json::parse(
          R"({"model":"test-model","messages":[{"role":"user","content":"go"}],"logprobs":true})");
      body["stream"] = stream;
      body["top_logprobs"] = static_cast<int>(count);
      const auto response =
          gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
      Expect(response.status == 200, "logprobs request accepted");
      std::vector<Value> entries;
      const auto collect = [&](const Value& payload) {
        for (const auto& choice : payload.find("choices")->items())
          if (const auto* probabilities = choice.find("logprobs");
              probabilities && !probabilities->is_null())
            for (const auto& entry : probabilities->find("content")->items())
              entries.push_back(entry);
      };
      if (stream) {
        response.streaming_body([&](std::string_view chunk) {
          if (chunk != "data: [DONE]\n\n")
            collect(gufo::json::parse(chunk.substr(6)));
          return true;
        });
      } else {
        collect(gufo::json::parse(response.body));
      }
      Expect(backend.last_sampling.logprobs == count, "count reaches backend");
      Expect(entries.size() == 2 && entries[0].member_str("token") == "A" &&
                 entries[0].find("logprob")->as_double() == -3.0,
             "selected probability remains independent of alternatives");
      Expect(entries[1].find("bytes")->dump() == "[195,169]",
             "UTF-8 byte arrays");
      const auto& top = entries[0].find("top_logprobs")->items();
      Expect(top.size() == std::min<std::size_t>(count, 3),
             "chat candidate limit");
      if (count)
        Expect(top[0].member_str("token") == "A",
               "vLLM sampled-first ordering");
    }
  }
  for (const bool tools : {false, true}) {
    for (const bool stream : {false, true}) {
      FakeBackend backend;
      backend.pieces =
          tools
              ? std::vector<
                    std::
                        string>{"<tool_call>",
                                R"({"name":"get_weather","arguments":{"city":"Rome"}})",
                                "</tool_call>"}
              : std::vector<std::string>{"consider", "</think>", "answer"};
      for (std::size_t i = 0; i < backend.pieces.size(); ++i)
        backend.logprob_pieces.push_back(
            {{{static_cast<unsigned>(i), backend.pieces[i], -1.0}}});
      auto body = gufo::json::parse(
          R"({"model":"test-model","messages":[{"role":"user","content":"go"}],"logprobs":true})");
      body["stream"] = stream;
      body["chat_template_kwargs"]["enable_thinking"] = !tools;
      if (tools)
        body["tools"] = gufo::json::parse(
            R"([{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}])");
      const auto response =
          gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
      Expect(response.status == 200, "parsed logprob request accepted");
      std::vector<std::string> tokens;
      std::string wire;
      const auto collect = [&](const Value& payload) {
        for (const auto& choice : payload.find("choices")->items())
          if (const auto* probabilities = choice.find("logprobs");
              probabilities && !probabilities->is_null())
            for (const auto& entry : probabilities->find("content")->items())
              tokens.push_back(entry.member_str("token"));
      };
      if (stream) {
        response.streaming_body([&](std::string_view chunk) {
          wire += chunk;
          if (chunk != "data: [DONE]\n\n")
            collect(gufo::json::parse(chunk.substr(6)));
          return true;
        });
        Expect(wire.ends_with("data: [DONE]\n\n"), "logprob stream terminates");
      } else {
        wire = response.body;
        collect(gufo::json::parse(wire));
      }
      Expect(tokens == backend.pieces,
             "reasoning and tool markers retain their token metadata");
      Expect(wire.find(tools ? "tool_calls" : "reasoning_content") !=
                 std::string::npos,
             "logprobs preserve parser output");
    }
  }
  for (const auto* fields :
       {R"({"logprobs":"true"})", R"({"logprobs":true,"top_logprobs":-1})",
        R"({"logprobs":true,"top_logprobs":21})",
        R"({"logprobs":true,"top_logprobs":1.5})",
        R"({"logprobs":true,"top_logprobs":true})",
        R"({"logprobs":false,"top_logprobs":1})"}) {
    FakeBackend backend;
    auto body = gufo::json::parse(
        R"({"model":"test-model","messages":[{"role":"user","content":"go"}]})");
    const auto parsed_fields = gufo::json::parse(fields);
    for (const auto& [key, value] : parsed_fields.members())
      body[key] = value;
    Expect(
        gufo::server::HandleOpenAiChat(Request(body.dump()), backend).status ==
                400 &&
            backend.chat_calls == 0,
        "invalid logprobs rejected before generation");
  }
}

void TestChatUsageReportsReasoningTokens() {
  for (const std::size_t reasoning : {std::size_t{0}, std::size_t{3}}) {
    FakeBackend backend;
    backend.pieces = {"Answer"};
    backend.reasoning_tokens = reasoning;
    auto response = gufo::server::HandleOpenAiChat(
        Request(
            R"({"model":"test-model","messages":[{"role":"user","content":"hello"}]})"),
        backend);
    Expect(response.status == 200, "Chat completion succeeds");
    const auto body = gufo::json::parse(response.body);
    const auto* usage = body.find("usage");
    const auto* details =
        usage ? usage->find("completion_tokens_details") : nullptr;
    Expect(details && details->member_size("reasoning_tokens") == reasoning,
           "Chat usage reports the reasoning split");
  }
}

// An invented provider dialect, absent from ToolFormat and distinct from the
// Qwen, DeepSeek and Gemma framings, with non-JSON value framing:
// `<<invoke:NAME>>{key:«text»,n:1,o:{k:true},a:[1]}<</invoke>>`.
constexpr std::string_view kLedgerOpen = "<<invoke:";
constexpr std::string_view kLedgerClose = "<</invoke>>";

// Reads ledger values into JSON. kShort: the text ends inside the value.
class LedgerReader {
public:
  enum class Read { kOk, kBad, kShort };
  explicit LedgerReader(std::string_view text, std::size_t pos)
      : text_(text), pos_(pos) {}
  [[nodiscard]] std::size_t pos() const { return pos_; }
  [[nodiscard]] bool AtEnd() const { return pos_ >= text_.size(); }
  [[nodiscard]] char Peek() const { return text_[pos_]; }
  void Skip() { ++pos_; }
  [[nodiscard]] std::string_view Rest() const { return text_.substr(pos_); }

  // A string's text, or its prefix so far when it is still open.
  Read String(std::string* out) {
    constexpr std::string_view open = "«", close = "»";
    if (!Rest().starts_with(open))
      return Read::kBad;
    const auto end = text_.find(close, pos_ + open.size());
    *out = std::string(
        text_.substr(pos_ + open.size(), end == std::string_view::npos
                                             ? std::string_view::npos
                                             : end - pos_ - open.size()));
    if (end == std::string_view::npos)
      return Read::kShort;
    pos_ = end + close.size();
    return Read::kOk;
  }
  Read Key(std::string* out) {
    if (AtEnd())
      return Read::kShort;
    if (Rest().starts_with("«"))
      return String(out);
    const auto end = text_.find(':', pos_);
    if (end == std::string_view::npos)
      return Read::kShort;
    *out = std::string(text_.substr(pos_, end - pos_));
    if (out->empty() || out->find_first_of("{}[],") != std::string::npos)
      return Read::kBad;
    pos_ = end;
    return Read::kOk;
  }
  Read Value(gufo::json::Value* out, int depth = 0) {
    if (AtEnd())
      return Read::kShort;
    if (depth > 16)
      return Read::kBad;
    if (Rest().starts_with("«")) {
      std::string text;
      const auto read = String(&text);
      *out = gufo::json::Value(std::move(text));
      return read;
    }
    if (Peek() == '{' || Peek() == '[') {
      const bool object = Peek() == '{';
      const char end = object ? '}' : ']';
      *out = object ? gufo::json::Value::object() : gufo::json::Value::array();
      Skip();
      if (AtEnd())
        return Read::kShort;
      if (Peek() == end) {
        Skip();
        return Read::kOk;
      }
      while (true) {
        std::string key;
        if (object) {
          if (const auto read = Key(&key); read != Read::kOk)
            return read;
          if (AtEnd())
            return Read::kShort;
          if (Peek() != ':')
            return Read::kBad;
          Skip();
        }
        gufo::json::Value item;
        if (const auto read = Value(&item, depth + 1); read != Read::kOk)
          return read;
        if (object)
          (*out)[key] = std::move(item);
        else
          out->push_back(std::move(item));
        if (AtEnd())
          return Read::kShort;
        if (Peek() == end) {
          Skip();
          return Read::kOk;
        }
        if (Peek() != ',')
          return Read::kBad;
        Skip();
      }
    }
    // A scalar ends at the next structural byte.
    const auto end = text_.find_first_of(",}]", pos_);
    if (end == std::string_view::npos)
      return Read::kShort;
    try {
      *out = gufo::json::parse(text_.substr(pos_, end - pos_));
    } catch (...) {
      return Read::kBad;
    }
    if (out->is_string() || out->is_object() || out->is_array())
      return Read::kBad;
    pos_ = end;
    return Read::kOk;
  }

private:
  std::string_view text_;
  std::size_t pos_;
};

void ScanLedgerToolCalls(
    std::string_view text, std::span<const std::string_view> markers,
    std::vector<gufo::ext::ScannedToolCall>* calls,
    std::vector<std::pair<std::size_t, std::size_t>>* spans, bool partial) {
  Expect(markers.size() == 1 && markers.front() == kLedgerOpen,
         "the scanner receives its own markers");
  using Read = LedgerReader::Read;
  std::size_t cursor = 0;
  while ((cursor = text.find(kLedgerOpen, cursor)) != std::string_view::npos) {
    const auto begin = cursor;
    gufo::ext::ScannedToolCall call;
    const auto name_end = text.find(">>", begin + kLedgerOpen.size());
    if (name_end == std::string_view::npos)
      return;  // Nothing is known until the name ends.
    call.name = std::string(text.substr(begin + kLedgerOpen.size(),
                                        name_end - begin - kLedgerOpen.size()));
    LedgerReader reader(text, name_end + 2);
    // Top-level members are read one at a time so a partial call reports the
    // members already closed and a string still open.
    const auto members = [&]() -> Read {
      if (reader.AtEnd())
        return Read::kShort;
      if (reader.Peek() != '{')
        return Read::kBad;
      reader.Skip();
      if (!reader.AtEnd() && reader.Peek() == '}') {
        reader.Skip();
        return Read::kOk;
      }
      while (true) {
        std::string key;
        if (const auto read = reader.Key(&key); read != Read::kOk)
          return read;
        if (reader.AtEnd())
          return Read::kShort;
        if (reader.Peek() != ':')
          return Read::kBad;
        reader.Skip();
        gufo::json::Value value;
        const auto read = reader.Value(&value);
        if (read == Read::kShort && value.is_string() && partial)
          call.unfinished = gufo::ext::ScannedToolArgument{
              .name = key, .value = value.get_str(), .is_string = true};
        if (read != Read::kOk)
          return read;
        if (reader.AtEnd())
          return Read::kShort;
        if (reader.Peek() != ',' && reader.Peek() != '}')
          return Read::kBad;
        call.arguments.push_back(
            {.name = key,
             .value = value.is_string() ? value.get_str() : value.dump(),
             .is_string = value.is_string()});
        reader.Skip();
        if (text[reader.pos() - 1] == '}')
          return Read::kOk;
      }
    };
    auto read = members();
    if (read == Read::kOk) {
      const auto rest = reader.Rest();
      if (rest.starts_with(kLedgerClose)) {
        call.valid = call.complete = true;
        cursor = reader.pos() + kLedgerClose.size();
        if (spans)
          spans->emplace_back(begin, cursor);
        calls->push_back(std::move(call));
        continue;
      }
      read = kLedgerClose.starts_with(rest) ? Read::kShort : Read::kBad;
    }
    // Only a call later text could still complete is reported unfinished; a
    // malformed one is rejected outright.
    if (read == Read::kShort && partial)
      calls->push_back(std::move(call));
    return;
  }
}

gufo::sampling::JsonConstraint::ToolSyntax LedgerSyntax() {
  return {
      .open = std::string(kLedgerOpen),
      .name_suffix = ">>",
      .close = std::string(kLedgerClose),
      .name_delimiters = ">",
      .values = {.string_open = "«",
                 .string_close = "»",
                 .bare_keys = true,
                 .whitespace = false,
                 .sorted_keys = true},
      .reasoning_header = true,
  };
}

void RegisterLedgerToolDialect() {
  gufo::ext::RegisterToolDialect({
      .markers = {kLedgerOpen},
      .reasoning_markers = {kLedgerOpen},
      .closers = {kLedgerClose},
      .scan_tool_calls = &ScanLedgerToolCalls,
      .id = "ledger",
      .syntax = LedgerSyntax(),
  });
}

void TestProviderToolDialect() {
  using Format = gufo::sampling::JsonConstraint::ToolFormat;
  using Initial = FakeBackend::InitialOutputState;
  using Finish = FakeBackend::FinishReason;
  const std::string tools = R"([
    {"type":"function","function":{"name":"weather","parameters":{
      "type":"object","properties":{"city":{"type":"string"},
        "days":{"type":"integer"},"options":{"type":"object","properties":{
          "metric":{"type":"boolean"}},"additionalProperties":false}},
      "required":["city"],"additionalProperties":false}}},
    {"type":"function","function":{"name":"clock","parameters":{
      "type":"object","properties":{},"additionalProperties":false}}}])";
  const std::string weather =
      "<<invoke:weather>>{city:«Paris, \"FR\"»,days:3,"
      "options:{metric:true}}<</invoke>>";
  const std::string weather_arguments =
      R"({"city":"Paris, \"FR\"","days":3,"options":{"metric":true}})";
  const std::string clock = "<<invoke:clock>>{}<</invoke>>";
  // Other dialects' markup, which this dialect treats as ordinary text.
  const std::string foreign =
      "Compare <tool_call>\n<function=weather>\n</function>\n</tool_call>, "
      "<｜DSML｜ calls>, <|tool_call>call:clock{}<tool_call|> and "
      "</invoke>.";
  // The dialect's own marker, quoted as an example.
  const std::string quoted = "Write `<<invoke:clock>>{}` to call it.";
  struct Case {
    std::string name;
    std::string raw;
    std::string choice;
    std::vector<std::string> names;
    std::vector<std::string> arguments;
    std::string content;
    std::string reasoning{};
    Initial initial{Initial::kContent};
    Finish finish{Finish::kStop};
  };
  const std::vector<Case> cases{
      {"auto call after text",
       "Checking. " + weather,
       "auto",
       {"weather"},
       {weather_arguments},
       "Checking."},
      {"required call",
       weather,
       "required",
       {"weather"},
       {weather_arguments},
       ""},
      {"multiple calls",
       weather + "\n" + clock,
       "auto",
       {"weather", "clock"},
       {weather_arguments, "{}"},
       ""},
      {"echoed closer",
       clock + kLedgerClose.data(),
       "auto",
       {"clock"},
       {"{}"},
       ""},
      {"foreign markers are prose", foreign, "auto", {}, {}, foreign},
      {"foreign markers before a call",
       foreign + "\n" + clock,
       "auto",
       {"clock"},
       {"{}"},
       foreign},
      {"quoted marker", quoted, "auto", {}, {}, quoted},
      {"quoted marker before a call",
       quoted + "\n" + clock,
       "auto",
       {"clock"},
       {"{}"},
       quoted},
      {"tool choice none", weather, "none", {}, {}, weather},
      {"malformed arguments",
       "<<invoke:weather>>{city:«Paris»,days:}" + std::string(kLedgerClose),
       "auto",
       {},
       {},
       "<<invoke:weather>>{city:«Paris»,days:}" + std::string(kLedgerClose)},
      {"undeclared tool",
       "<<invoke:other>>{}" + std::string(kLedgerClose),
       "auto",
       {},
       {},
       "<<invoke:other>>{}" + std::string(kLedgerClose)},
      {"reasoning ends at a call",
       "Need data, not <tool_call>." + clock,
       "auto",
       {"clock"},
       {"{}"},
       "",
       "Need data, not <tool_call>.",
       Initial::kReasoning},
      {"reasoning then call",
       "Plan.<<ponder]]Calling. " + clock,
       "auto",
       {"clock"},
       {"{}"},
       "Calling.",
       "Plan.",
       Initial::kReasoning},
      {"reasoning opened by the model",
       "[[ponder>>\nPlan.<<ponder]]" + weather,
       "auto",
       {"weather"},
       {weather_arguments},
       "",
       "Plan.",
       Initial::kAuto},
  };
  for (const auto& item : cases)
    for (const bool unconstrained : {false, true})
      for (int api = 0; api < 3; ++api) {
        // Unconstrained streaming stops at a marker whose quotation is still
        // open; only constrained output is covered here.
        if (unconstrained &&
            (api == 0 || item.name == "quoted marker before a call"))
          continue;
        for (const bool stream : {false, true})
          for (const bool bytewise : {false, true}) {
            if (bytewise && !stream)
              continue;
            std::vector<std::string> pieces;
            if (bytewise)
              for (const char byte : item.raw)
                pieces.emplace_back(1, byte);
            else
              pieces.push_back(item.raw);
            const DialectRequest dialect{
                .id = "ledger",
                .tool_choice = item.choice,
                .tools = tools,
                .reasoning = {"[[ponder>>\n", "<<ponder]]"},
                .unconstrained = unconstrained,
            };
            const auto out =
                ToolBoundaryRequest(pieces, Dialect::kJson, api, stream,
                                    item.initial, item.finish, &dialect);
            if (bytewise && item.name == "malformed arguments") {
              // The call was streamed while it could still complete; its
              // rejection then ends the stream with an error, never a call.
              Expect(out.failed, "a streamed call that fails is an error");
              continue;
            }
            if (out.failed || out.names != item.names ||
                out.arguments != item.arguments ||
                Trimmed(out.content) != item.content ||
                Trimmed(out.reasoning) != item.reasoning)
              std::cerr << "Ledger case: " << item.name << " api=" << api
                        << " stream=" << stream << " bytewise=" << bytewise
                        << " unconstrained=" << unconstrained
                        << "\ncontent: " << out.content
                        << "\nreasoning: " << out.reasoning
                        << "\ncalls: " << out.names.size() << '\n';
            Expect(!out.failed && out.names == item.names &&
                       out.arguments == item.arguments,
                   "the provider dialect parses exactly its own calls");
            Expect(Trimmed(out.content) == item.content &&
                       Trimmed(out.reasoning) == item.reasoning,
                   "content and reasoning exclude only provider markup");
          }
      }

  // A truncated call streams the arguments it has closed, and its open string,
  // but never becomes a final call.
  const std::string truncated = "<<invoke:weather>>{days:3,city:«Par";
  std::vector<std::string> bytes;
  for (const char byte : truncated)
    bytes.emplace_back(1, byte);
  const DialectRequest dialect{.id = "ledger", .tools = tools};
  const auto streamed =
      ToolBoundaryRequest(bytes, Dialect::kJson, 0, true, Initial::kContent,
                          Finish::kLength, &dialect);
  Expect(!streamed.failed &&
             streamed.names == std::vector<std::string>{"weather"} &&
             streamed.arguments ==
                 std::vector<std::string>{R"({"days":3,"city":"Par)"},
         "partial provider calls stream closed members and open strings");
  Expect(Trimmed(streamed.content).empty(),
         "partial provider markup is not content");
  for (int api = 0; api < 3; ++api) {
    const auto buffered =
        ToolBoundaryRequest({truncated}, Dialect::kJson, api, false,
                            Initial::kContent, Finish::kLength, &dialect);
    Expect(!buffered.failed && buffered.names.empty() &&
               Trimmed(buffered.content).empty(),
           "a truncated provider call is neither a call nor content");
  }

  // A required call that the model did not make is an error.
  for (const bool stream : {false, true}) {
    FakeBackend backend;
    backend.tool_dialect = "ledger";
    backend.pieces = {"No call."};
    auto body = gufo::json::parse(R"({"model":"test-model",
      "messages":[{"role":"user","content":"go"}],"tool_choice":"required"})");
    body["tools"] = gufo::json::parse(tools);
    body["stream"] = stream;
    const auto response =
        gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
    std::string events;
    if (stream)
      response.streaming_body([&](std::string_view part) {
        events += part;
        return true;
      });
    Expect(stream ? events.find("\"error\"") != std::string::npos
                  : response.status != 200,
           "an unsatisfied required provider call is an error");
  }

  // Without the identity the same text is no call; an unknown identity
  // recognizes none.
  for (const std::optional<std::string>& id :
       {std::optional<std::string>{}, std::optional<std::string>{"absent"}}) {
    FakeBackend backend;
    backend.tool_dialect = id;
    backend.pieces = {clock};
    auto body = gufo::json::parse(R"({"model":"test-model",
      "messages":[{"role":"user","content":"go"}],"tool_choice":"auto"})");
    body["tools"] = gufo::json::parse(tools);
    const auto response =
        gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
    const auto output = gufo::json::parse(response.body);
    const auto* message = output.find("choices")->items()[0].find("message");
    Expect(response.status == 200 && !message->contains("tool_calls") &&
               message->member_str("content") == clock,
           "only the selected dialect's markers start calls");
  }
}

// Control-token text assembled from its parts, so no vocabulary literal is
// written out here: these tests are about the bytes the engine must not treat
// as structure when it sees them in generated text.
std::string ControlText(std::string_view word) {
  return std::string(1, '<') + std::string(word) + std::string(1, '>');
}

std::string ControlCloseText(std::string_view word) {
  return std::string(1, '<') + "/" + std::string(word) + std::string(1, '>');
}

// Ids from the deployed qwen3.8-flash-next special table (248k vocab).
constexpr gufo::tokenization::TokenId kToolCallOpenId = 248058;
constexpr gufo::tokenization::TokenId kToolCallCloseId = 248059;
constexpr gufo::tokenization::TokenId kReasoningOpenId = 248068;
constexpr gufo::tokenization::TokenId kReasoningCloseId = 248069;

/// The vocabulary a request reports when its backend emits control tokens by
/// id, which is what makes the parsers require an id for structure.
std::vector<std::pair<std::string, std::uint32_t>> TestControlVocabulary() {
  return {{ControlText("tool_call"), kToolCallOpenId},
          {ControlCloseText("tool_call"), kToolCallCloseId},
          {ControlText("think"), kReasoningOpenId},
          {ControlCloseText("think"), kReasoningCloseId}};
}

/// Drives an SSE response the way a client does and reports what it sees. The
/// buffered transport puts the answer in the body; the streaming transport
/// only produces it when the body writer is driven.
struct VisibleReply {
  std::string content;
  std::string reasoning;
  bool tool_calls{false};
};

VisibleReply VisibleAnswer(gufo::server::HttpResponse response) {
  VisibleReply reply;
  if (!response.streaming_body) {
    reply.tool_calls =
        response.body.find(R"("tool_calls")") != std::string::npos;
    const auto parsed = gufo::json::parse(response.body);
    if (const auto* choices = parsed.find("choices"))
      for (const auto& choice : choices->items())
        if (const auto* message = choice.find("message")) {
          reply.content = message->member_str("content");
          reply.reasoning = message->member_str("reasoning_content");
        }
    return reply;
  }
  response.streaming_body([&](std::string_view chunk) {
    if (chunk.find("tool_calls") != std::string_view::npos)
      reply.tool_calls = true;
    if (chunk == "data: [DONE]\n\n" || !chunk.starts_with("data: "))
      return true;
    const auto event = gufo::json::parse(chunk.substr(6));
    const auto* choices = event.find("choices");
    if (!choices)
      return true;
    for (const auto& choice : choices->items())
      if (const auto* delta = choice.find("delta")) {
        reply.content += delta->member_str("content");
        reply.reasoning += delta->member_str("reasoning_content");
      }
    return true;
  });
  return reply;
}

/// Feed `text` to the model as `pieces`, concatenated exactly back into it,
/// and report everything a client that joins the deltas sees. The text must
/// arrive byte-identical - the model's prose is the user's text - while a
/// spelling assembled from ordinary ids must trigger no structure.
[[nodiscard]] VisibleReply ConcatenatedClientText(const std::string& text,
                                                  std::size_t piece_length,
                                                  bool reasoning_phase) {
  std::vector<std::string> pieces;
  for (std::size_t offset = 0; offset < text.size(); offset += piece_length)
    pieces.push_back(text.substr(offset, piece_length));

  FakeBackend backend;
  backend.control_vocabulary = TestControlVocabulary();
  backend.initial_output_state_override =
      reasoning_phase ? FakeBackend::InitialOutputState::kReasoning
                      : FakeBackend::InitialOutputState::kContent;
  backend.pieces = pieces;
  backend.piece_ids = std::vector<std::optional<gufo::tokenization::TokenId>>(
      pieces.size(), std::nullopt);
  const auto response = gufo::server::HandleOpenAiChat(Request(R"({
        "model":"test-model","messages":[{"role":"user","content":"go"}],
        "stream":true
      })"),
                                                       backend);
  return VisibleAnswer(response);
}

/// Every way a reserved spelling can be split across streaming pieces: the
/// client receives the model's bytes unchanged, and the assembled spelling
/// triggers no structure - no reasoning transition. The reasoning delimiters
/// are the markers that trigger structure without a tools field, so the test
/// spells one of them: an opener in the content phase, a closer in the
/// reasoning phase. Chunk lengths run from one byte to the whole reply, and
/// the spelling is placed mid-answer and at the tail.
void TestStreamingSplitsNeverTriggerStructureFromSpelledTokens() {
  for (const bool reasoning_phase : {false, true}) {
    const std::string marker =
        reasoning_phase ? ControlCloseText("think") : ControlText("think");
    for (const char* affix : {"Answer ", ""}) {
      const std::string text = std::string(affix) + marker + " trailing text";
      for (std::size_t piece_length = 1; piece_length <= text.size();
           ++piece_length) {
        const auto visible =
            ConcatenatedClientText(text, piece_length, reasoning_phase);
        const std::string joined = visible.content + visible.reasoning;
        Expect(joined == text,
               ("the client must receive the model's bytes unchanged at " +
                std::to_string(piece_length) + "-byte pieces")
                   .c_str());
        if (reasoning_phase)
          Expect(visible.content.empty(),
                 "a spelled reasoning-close assembled from ordinary pieces "
                 "does not close reasoning");
        else
          Expect(visible.reasoning.empty(),
                 "a spelled reasoning-open assembled from ordinary pieces "
                 "does not open reasoning");
      }
    }
  }
}

void TestSpelledReasoningCloseMidReasoningStaysInReasoning() {
  for (const bool stream : {false, true}) {
    FakeBackend backend;
    backend.control_vocabulary = TestControlVocabulary();
    backend.initial_output_state_override =
        FakeBackend::InitialOutputState::kAuto;
    backend.pieces = {
        ControlText("think"),
        "prose before " + ControlCloseText("think") + " prose after",
        ControlCloseText("think"), "\nThe answer."};
    backend.piece_ids = {kReasoningOpenId, std::nullopt, kReasoningCloseId,
                         std::nullopt};
    auto body = gufo::json::parse(
        R"({"model":"test-model","messages":[{"role":"user","content":"go"}]})");
    body["stream"] = stream;
    const auto response =
        gufo::server::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(response.status == 200, "request is accepted");
    const auto visible = VisibleAnswer(response);
    Expect(visible.reasoning.find("prose after") != std::string::npos,
           "spelled reasoning-close did NOT end reasoning");
    Expect(visible.content == "The answer.",
           "only the text after the emitted close is content");
  }
}

int main() {
  gufo::ext::RegisterToolDialect(
      gufo::models::deepseek_v41_flash::ToolDialect());
  RegisterLedgerToolDialect();
  TestProviderToolDialect();
  TestLogprobs();
  TestToolCallRenderParseRoundTrip();
  TestToolTagBoundaries();
  TestStreamingQuotedAndMalformedTools();
  TestIncrementalToolArguments();
  TestHistoricalTypedArgumentsUseTojson();
  TestSchemaCheckedNumbersKeepSpelling();
  TestStreamingPromptProgress();
  TestResponsesPromptProgress();
  TestToolMarkersInsideConstrainedReasoning();
  TestNativeToolImplicitReasoningEnd();
  TestQwenCompactCallHeaderEndsReasoning();
  TestToolMarkersWhenToolsDisabled();
  TestBracketDenseContent();
  TestStopSequencesAndDefaultFields();
  TestStructuredResponseFormat();
  TestStructuredToolTruncation();
  TestStrictToolSchema();
  TestExplicitStopOutputFraming();
  TestStopInsideToolArguments();
  TestResponsesOutput();
  TestChatUsageReportsReasoningTokens();
  TestResponsesLogprobs();
  TestNativeToolTransports();
  TestParallelCallSeparatorIsNotContent();
  TestJsonToolStringOwnership();
  TestNativeToolDialectSelection();
  TestNativeToolTextOutsideEnvelopes();
  TestNativeReferencedArgumentTypes();
  TestWildcardToolTypes();
  TestNativeUnionToolTypes();
  TestNativeArgumentTypingMatrix();
  TestToolMetadataAndFraming();
  TestResponsesLiveAndCancellation();
  TestCachePromptOption();
  TestCachePersistOption();
  TestCacheCaptureOption();
  TestToolChoiceEnforcement();
  TestStructuredRequiredHoldsCallSeparator();
  TestStreamingIsLive();
  TestLessThanProseStreamsBeforeCompletion();
  TestStreamingWithoutUsage();
  TestUtf8Output();
  TestCachedPrefillMetrics();
  TestBackendSamplingDefaults();
  TestModelSamplingDefaults();
  TestProviderSamplingDefaults();
  TestCompleteToolDefinitionsReachTemplate();
  TestFlatToolFieldsReachTemplate();
  TestAllSamplingControlsReachBackend();
  TestUnsupportedSamplingControlsAreRejected();
  TestNeutralLlamaSamplerFields();
  TestSamplingRanges();
  TestAssistantReasoningContentReachesBackend();
  TestPiReasoningControlsAndOutputFraming();
  TestPiNativeDeepSeekThinkingObject();
  TestStreamingPromptOpenedReasoning();
  TestExternalReasoningDialect();
  TestInitialOutputPhases();
  TestReasoningAnswerSeparator();
  TestToolCallAfterPromptClosedReasoning();
  TestConflictingReasoningControlsAreRejected();
  TestSpelledReasoningCloseMidReasoningStaysInReasoning();
  TestStreamingSplitsNeverTriggerStructureFromSpelledTokens();
  TestToolCallsAreStructured();
  TestToolParameterCompatibility();
  TestInvalidToolsFailBeforeGeneration();
  TestResponsesToolStrictness();
  TestResponsesClientCompatTolerances();
  TestMidConversationSystemMessagesKeepOrder();
  TestToolNameCharacters();
  TestMalformedHistoricalFunctions();
  TestToolClosingFraming();
  TestUnconstrainedQuoteFallbackChecksSchema();
  TestUnfinishedInlineReasoningFallback();
  TestProseAboutTheDialectIsNotACall();
  TestQwenToolBoundariesAndSchema();
  TestQwenVerbatimValues();
  TestDeepSeekToolCallsAreStructured();
  TestDeepSeekRepeatedToolParameters();
  TestDeepSeekSchemaCheckedArguments();
  TestStreamingStopsAtRejectedParameter();
  TestWrongModelIsRejected();
  TestServedModelNamesAreEchoed();
  TestClientIdentityReachesBackend();
  TestStreamingOverloadIsRejectedBeforeHeaders();
  TestInsufficientMemoryExplainsThePromptBudget();
  TestImagePartsRetainOrderAndIdentity();
  TestTextOnlyBackendRefusesImagesBeforeReading();
  TestImageCountAndByteBudget();
  TestRequestImageBudget();
  TestToolImagesRetainOrderAndIdentity();
  std::cout << "All OpenAI chat protocol tests passed\n";
  return 0;
}
