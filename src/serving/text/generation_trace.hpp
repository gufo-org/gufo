#pragma once

#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <optional>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "src/runtime/logging/trace.hpp"
#include "src/serving/text/generation_metrics.hpp"
#include "src/serving/text/scheduled_text_request.hpp"

namespace gufo::server::detail {

/// The `--trace` generation record as known at submission: the effective
/// limits and sampling, and the prompt as the model reads it. Captured on the
/// submitting thread before the scheduler takes the prompt over.
struct GenerationTrace {
  json::Value record;
  std::string prompt;
  /// The end offset of each piece delivered to the consumer, which the
  /// output parser read one at a time.
  std::vector<std::size_t> piece_ends;
};

inline const char* InitialOutputStateName(
    TextGenerationBackend::InitialOutputState state) {
  using State = TextGenerationBackend::InitialOutputState;
  switch (state) {
    case State::kAuto:
      return "auto";
    case State::kReasoning:
      return "reasoning";
    case State::kContent:
      return "content";
    case State::kContentAfterReasoning:
      return "content_after_reasoning";
  }
  return "auto";
}

// The shortest decimal that round-trips the float, so a configured 0.7 reads
// 0.7 rather than its widened 0.699999988.
inline double TraceFloat(float value) {
  std::array<char, 32> buffer{};
  const auto [end, error] =
      std::to_chars(buffer.data(), buffer.data() + buffer.size(), value);
  if (error != std::errc{}) {
    return value;
  }
  return std::strtod(std::string(buffer.data(), end).c_str(), nullptr);
}

inline GenerationTrace StartGenerationTrace(
    const ScheduledRequest& request, const TextModelRunner& runner,
    std::optional<TextGenerationBackend::InitialOutputState> initial) {
  GenerationTrace trace{
      .record = Trace::Record("generation", Trace::CurrentRequest()),
      // Special tokens decode to their spelling, so this is the rendered
      // template for every model without a per-model hook.
      .prompt = Trace::Text(runner.Decode(request.prompt)),
  };
  trace.record["generation"] = request.id;
  trace.record["max_tokens"] = request.token_limit;
  json::Value sampling = json::Value::object();
  sampling["temperature"] = TraceFloat(request.sampling.temperature);
  sampling["top_k"] = request.sampling.top_k;
  sampling["top_p"] = TraceFloat(request.sampling.top_p);
  sampling["min_p"] = TraceFloat(request.sampling.min_p);
  sampling["seed"] = request.sampling.seed;
  sampling["repeat_penalty"] = TraceFloat(request.sampling.repeat_penalty);
  sampling["repeat_last_n"] = request.sampling.repeat_last_n;
  sampling["frequency_penalty"] =
      TraceFloat(request.sampling.frequency_penalty);
  sampling["presence_penalty"] = TraceFloat(request.sampling.presence_penalty);
  sampling["constrained"] = request.sampling.constraint != nullptr;
  trace.record["sampling"] = std::move(sampling);
  // What the output parser reads the generated text with.
  trace.record["tool_dialect"] = runner.ToolDialectId();
  const auto reasoning = runner.ReasoningDelimiters();
  json::Value markup = json::Value::object();
  markup["open"] = Trace::Text(reasoning.open);
  markup["close"] = Trace::Text(reasoning.close);
  trace.record["reasoning"] = std::move(markup);
  if (initial)
    trace.record["initial_output_state"] = InitialOutputStateName(*initial);
  return trace;
}

inline const char* FinishName(const TextGenerationScheduler::Result& result) {
  if (result.cancelled) {
    return "cancelled";
  }
  switch (result.finish_reason) {
    case TextGenerationBackend::FinishReason::kStop:
      return "stop";
    case TextGenerationBackend::FinishReason::kStopSequence:
      return "stop_sequence";
    case TextGenerationBackend::FinishReason::kLength:
      return "length";
    case TextGenerationBackend::FinishReason::kCancelled:
      return "cancelled";
  }
  return "stop";
}

inline void WriteGenerationTrace(GenerationTrace trace,
                                 const TextGenerationScheduler::Result& result,
                                 const std::exception_ptr& failure) {
  auto& record = trace.record;
  if (result.component_cache)
    record["component_cache"] = ComponentCacheJson(*result.component_cache);
  record["prompt_tokens"] = result.prompt_tokens;
  record["cache"] = result.cache_disk_hit ? "disk"
                    : result.cache_hit    ? "memory"
                                          : "miss";
  record["cached_tokens"] = result.cached_prompt_tokens;
  if (!result.cache_hit && !result.cache_miss_reason.empty()) {
    record["cache_miss_reason"] = result.cache_miss_reason;
    record["common_prefix_tokens"] = result.cache_common_prefix_tokens;
    record["nearest_checkpoint_tokens"] = result.cache_checkpoint_tokens;
  }
  record["generated_tokens"] = result.tokens.size();
  record["finish"] = FinishName(result);
  if (result.stop_token)
    record["stop_token"] = static_cast<std::uint64_t>(*result.stop_token);
  if (!result.stop_sequence.empty()) {
    record["stop_sequence"] = Trace::Text(result.stop_sequence);
  }
  if (failure != nullptr) {
    try {
      std::rethrow_exception(failure);
    } catch (const std::exception& error) {
      record["error"] = Trace::Text(error.what());
    } catch (...) {
      record["error"] = "unknown";
    }
  }
  record["prompt"] = std::move(trace.prompt);
  record["output"] = Trace::Text(result.text);
  // Piece boundaries as delivered, else as generated (byte offsets into the
  // raw output, before malformed UTF-8 is replaced).
  json::Value pieces = json::Value::array();
  for (const auto end :
       trace.piece_ends.empty() ? result.piece_ends : trace.piece_ends)
    pieces.push_back(end);
  record["pieces"] = std::move(pieces);
  Trace::Write(record);
}

}  // namespace gufo::server::detail
