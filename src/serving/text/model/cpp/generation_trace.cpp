#include "src/serving/text/model/cpp/generation_trace.hpp"

#include <array>
#include <charconv>
#include <cstdlib>
#include <string>
#include <string_view>
#include <utility>

#include "src/runtime/logging/trace.hpp"
#include "src/serving/text/component_cache_metrics.hpp"
#include "src/serving/text/scheduler/cpp/scheduler_host.hpp"

namespace gufo::server::detail {
namespace {

const char* InitialOutputStateName(InitialOutputState state) {
  using State = InitialOutputState;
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
double TraceFloat(float value) {
  std::array<char, 32> buffer{};
  const auto [end, error] =
      std::to_chars(buffer.data(), buffer.data() + buffer.size(), value);
  if (error != std::errc{}) {
    return value;
  }
  return std::strtod(std::string(buffer.data(), end).c_str(), nullptr);
}

const char* FinishName(const GufoSchedulerNumbers& numbers, bool cancelled) {
  if (cancelled || numbers.cancelled)
    return "cancelled";
  switch (numbers.finish_reason) {
    case GUFO_SCHEDULER_FINISH_STOP:
      return "stop";
    case GUFO_SCHEDULER_FINISH_STOP_SEQUENCE:
      return "stop_sequence";
    case GUFO_SCHEDULER_FINISH_LENGTH:
      return "length";
    case GUFO_SCHEDULER_FINISH_CANCELLED:
      return "cancelled";
  }
  return "stop";
}

std::string Text(GufoSchedulerBytes bytes) {
  return Trace::Text({reinterpret_cast<const char*>(bytes.data), bytes.len});
}

}  // namespace

void StartTrace(SchedulerLane& lane, std::uint64_t id,
                std::size_t token_limit) {
  const auto& runner = lane.pool->runner();
  GenerationTrace trace{
      .record = Trace::Record("generation", Trace::CurrentRequest()),
      // Special tokens decode to their spelling, so this is the rendered
      // template for every model without a per-model hook.
      .prompt = Trace::Text(runner.Decode(lane.prompt)),
  };
  trace.record["generation"] = id;
  trace.record["max_tokens"] = token_limit;
  json::Value sampling = json::Value::object();
  sampling["temperature"] = TraceFloat(lane.sampling.temperature);
  sampling["top_k"] = lane.sampling.top_k;
  sampling["top_p"] = TraceFloat(lane.sampling.top_p);
  sampling["min_p"] = TraceFloat(lane.sampling.min_p);
  sampling["seed"] = lane.sampling.seed;
  sampling["repeat_penalty"] = TraceFloat(lane.sampling.repeat_penalty);
  sampling["repeat_last_n"] = lane.sampling.repeat_last_n;
  sampling["frequency_penalty"] = TraceFloat(lane.sampling.frequency_penalty);
  sampling["presence_penalty"] = TraceFloat(lane.sampling.presence_penalty);
  sampling["constrained"] = lane.sampling.constraint != nullptr;
  trace.record["sampling"] = std::move(sampling);
  // What the output parser reads the generated text with.
  trace.record["tool_dialect"] = runner.ToolDialectId();
  const auto reasoning = runner.ReasoningDelimiters();
  json::Value markup = json::Value::object();
  markup["open"] = Trace::Text(reasoning.open);
  markup["close"] = Trace::Text(reasoning.close);
  trace.record["reasoning"] = std::move(markup);
  if (lane.traced_initial)
    trace.record["initial_output_state"] =
        InitialOutputStateName(*lane.traced_initial);
  lane.trace = std::move(trace);
}

void EndTrace(SchedulerLane& lane, const GufoSchedulerEvent& end,
              bool cancelled, std::span<const std::size_t> piece_ends) {
  if (!lane.trace)
    return;
  auto trace = *std::exchange(lane.trace, std::nullopt);
  const auto& numbers = end.numbers;
  auto& record = trace.record;
  if (lane.component_cache)
    record["component_cache"] = ComponentCacheJson(*lane.component_cache);
  record["prompt_tokens"] = numbers.prompt_tokens;
  record["cache"] = numbers.cache_disk_hit ? "disk"
                    : numbers.cache_hit    ? "memory"
                                           : "miss";
  record["cached_tokens"] = numbers.cached_prompt_tokens;
  if (!numbers.cache_hit && !lane.cache_miss_reason.empty()) {
    record["cache_miss_reason"] = lane.cache_miss_reason;
    record["common_prefix_tokens"] = numbers.cache_common_prefix_tokens;
    record["nearest_checkpoint_tokens"] = numbers.cache_checkpoint_tokens;
  }
  record["generated_tokens"] = end.token_count;
  record["finish"] = FinishName(numbers, cancelled);
  if (numbers.has_stop_token)
    record["stop_token"] = static_cast<std::uint64_t>(numbers.stop_token);
  if (end.stop_sequence.len != 0)
    record["stop_sequence"] = Text(end.stop_sequence);
  if (end.failed && lane.failure) {
    try {
      std::rethrow_exception(lane.failure);
    } catch (const std::exception& error) {
      record["error"] = Trace::Text(error.what());
    } catch (...) {
      record["error"] = "unknown";
    }
  }
  record["prompt"] = std::move(trace.prompt);
  record["output"] = Text(end.text);
  // Piece boundaries as delivered, else as generated (byte offsets into the
  // raw output, before malformed UTF-8 is replaced).
  json::Value pieces = json::Value::array();
  for (const auto offset : piece_ends.empty()
                               ? std::span(end.piece_ends, end.piece_end_count)
                               : piece_ends)
    pieces.push_back(offset);
  record["pieces"] = std::move(pieces);
  Trace::Write(record);
}

}  // namespace gufo::server::detail
