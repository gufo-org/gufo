#pragma once

// Fakes and helpers shared by the openai_chat_test sources.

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
#include "src/serving/api/openai_chat.hpp"

using gufo::tokenization::kImEnd;
namespace {

using namespace std::chrono_literals;

/// The tool dialects these tests select: the built-in JSON and Qwen formats
/// and DeepSeek V4.1's registered dialect, which main() registers.
enum class Dialect { kJson, kQwen, kDeepSeek };

inline const gufo::sampling::JsonConstraint::ToolSyntax& DeepSeekSyntax() {
  return gufo::models::deepseek_v41_flash::ToolGrammarSyntax();
}

inline std::shared_ptr<const gufo::sampling::JsonConstraint> WithTools(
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

inline std::shared_ptr<const gufo::sampling::JsonConstraint> ToolParameters(
    const gufo::json::Value& schema, bool strict, Dialect dialect) {
  using JsonConstraint = gufo::sampling::JsonConstraint;
  if (dialect == Dialect::kDeepSeek)
    return JsonConstraint::ToolParameters(schema, strict, DeepSeekSyntax());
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

}  // namespace
