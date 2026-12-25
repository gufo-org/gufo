#ifndef GUFO_SERVER_GENERATION_METRICS_HPP_
#define GUFO_SERVER_GENERATION_METRICS_HPP_

#include <algorithm>
#include <array>
#include <cstdint>
#include <iomanip>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "src/formats/json/cpp/json.hpp"
#include "src/serving/metrics/cpp/metrics.hpp"
#include "src/serving/text/text_generation_backend.hpp"

namespace gufo::server {

/// One execution session's share of the scheduled token and time totals,
/// labelled by its index in the session pool. The handles point into the
/// never-destroyed registry, so copies stay valid.
struct SlotMetrics {
  core::metrics::Counter prompt_tokens;
  core::metrics::FloatCounter prefill_seconds;
  core::metrics::Counter generated_tokens;
  core::metrics::FloatCounter decode_seconds;
  core::metrics::Counter draft_tokens;
  core::metrics::Counter draft_accepted_tokens;
};

/// Schedulers add their own deltas to the request gauges, so a draining
/// scheduler and its replacement can both contribute during a model reload.
struct TextMetrics {
  TextMetrics();

  /// Series for sessions [0, count), created on first use. The `slot` label
  /// is therefore bounded by the largest session pool this process ran; a
  /// draining scheduler and its replacement share the indices they both have.
  [[nodiscard]] std::vector<SlotMetrics> Slots(std::size_t count);

  core::metrics::Registry registry;
  core::metrics::Counter device_lost;
  core::metrics::Counter prompt_tokens;
  core::metrics::Counter cached_prompt_tokens;
  core::metrics::FloatCounter prompt_seconds;
  core::metrics::Counter gen_tokens;
  core::metrics::FloatCounter gen_seconds;
  core::metrics::MaxCounter max_sequence_tokens;
  core::metrics::Counter draft_rounds;
  core::metrics::Counter draft_tokens;
  core::metrics::Counter draft_accepted_tokens;
  core::metrics::Counter lookup_tokens;
  core::metrics::Counter lookup_accepted_tokens;
  core::metrics::Gauge last_prompt_speed;
  core::metrics::Gauge last_gen_speed;
  core::metrics::IntGauge requests_processing;
  core::metrics::IntGauge requests_deferred;
  core::metrics::Gauge kv_cache_usage_ratio;
  core::metrics::Histogram queue_seconds;
  core::metrics::Histogram first_token_seconds;
  core::metrics::Histogram e2e_request_seconds;
  core::metrics::Histogram time_per_output_token_seconds;
  core::metrics::Histogram inter_token_seconds;
  core::metrics::Histogram decode_submission_rows;
  core::metrics::Histogram request_prefill_seconds;
  core::metrics::Histogram request_decode_seconds;
  core::metrics::Histogram request_prompt_tokens;
  core::metrics::Histogram request_generation_tokens;
  core::metrics::Histogram request_params_n;
  core::metrics::Histogram request_params_max_tokens;
  core::metrics::Counter prefix_cache_queries;
  core::metrics::Counter prefix_cache_hits;
  core::metrics::Counter logical_prompt_tokens;
  core::metrics::Counter requests_finished_stop;
  core::metrics::Counter requests_finished_length;
  core::metrics::Counter request_preemptions;

  struct SharedState {
    core::metrics::UintGauge bytes;
    core::metrics::UintGauge charged_bytes;
    core::metrics::UintGauge reclaimable_bytes;
    core::metrics::UintGauge max_prompt_tokens;
    core::metrics::Counter waits;
    core::metrics::Counter pauses;
    core::metrics::Counter parks;
    core::metrics::Counter preemptions;
    std::vector<core::metrics::Visibility> families;

    void Show(bool visible) const {
      for (const auto& family : families)
        family.Set(visible);
    }
  } shared_state;
  struct PromptState {
    core::metrics::UintGauge budget_bytes;
    core::metrics::UintGauge reserved_bytes;
    core::metrics::UintGauge available_bytes;
    std::vector<core::metrics::Visibility> families;

    void Show(bool visible) const {
      for (const auto& family : families)
        family.Set(visible);
    }
  } prompt_state;

private:
  struct SlotFamilies {
    core::metrics::Family<core::metrics::Counter> prompt_tokens;
    core::metrics::Family<core::metrics::FloatCounter> prefill_seconds;
    core::metrics::Family<core::metrics::Counter> generated_tokens;
    core::metrics::Family<core::metrics::FloatCounter> decode_seconds;
    core::metrics::Family<core::metrics::Counter> draft_tokens;
    core::metrics::Family<core::metrics::Counter> draft_accepted_tokens;
  };
  std::optional<SlotFamilies> slot_families_;
  std::mutex slots_mutex_;
  std::vector<SlotMetrics> slots_;
};

inline TextMetrics::TextMetrics() {
  using namespace core::metrics;
  device_lost = registry.Add<Counter>("gufo_device_lost_total",
                                      "Confirmed GPU context losses");
  prompt_tokens = registry.Add<Counter>(
      "llamacpp:prompt_tokens_total",
      "Total prompt tokens processed, excluding cache hits");
  cached_prompt_tokens =
      registry.Add<Counter>("llamacpp:prompt_tokens_cached_total",
                            "Total prompt tokens reused from cache");
  prompt_seconds = registry.Add<FloatCounter>("llamacpp:prompt_seconds_total",
                                              "Prompt process time");
  gen_tokens = registry.Add<Counter>("llamacpp:tokens_predicted_total",
                                     "Total tokens generated");
  gen_seconds = registry.Add<FloatCounter>(
      "llamacpp:tokens_predicted_seconds_total", "Predict process time");
  max_sequence_tokens = registry.Add<MaxCounter>("llamacpp:n_tokens_max",
                                                 "Largest observed n_tokens.");
  draft_rounds = registry.Add<Counter>("llamacpp:spec_decode_num_drafts_total",
                                       "Total speculative verification rounds");
  draft_tokens =
      registry.Add<Counter>("llamacpp:spec_decode_num_draft_tokens_total",
                            "Total draft tokens proposed");
  draft_accepted_tokens =
      registry.Add<Counter>("llamacpp:spec_decode_num_accepted_tokens_total",
                            "Total draft tokens accepted");
  lookup_tokens = registry.Add<Counter>("gufo_spec_lookup_tokens_total",
                                        "Total prompt-lookup copies proposed");
  lookup_accepted_tokens =
      registry.Add<Counter>("gufo_spec_lookup_accepted_tokens_total",
                            "Total prompt-lookup copies accepted");
  last_prompt_speed =
      registry.Add<Gauge>("llamacpp:prompt_tokens_seconds",
                          "Prompt processing speed in tokens per second");
  last_gen_speed = registry.Add<Gauge>("llamacpp:predicted_tokens_seconds",
                                       "Generation speed in tokens per second");
  requests_processing = registry.Add<IntGauge>(
      "llamacpp:requests_processing",
      "Number of admitted requests, including cache preparation");
  requests_deferred = registry.Add<IntGauge>(
      "llamacpp:requests_deferred", "Number of requests waiting for a session");
  kv_cache_usage_ratio = registry.Add<Gauge>(
      "llamacpp:kv_cache_usage_ratio",
      "In-flight prompt and generated tokens over sessions times context; "
      "excludes retained cache");
  // Prompts can wait or prefill for minutes, so the range reaches 20 minutes.
  static constexpr std::array<double, 16> kRequestLatencySeconds = {
      0.001, 0.01, 0.05, 0.1,  0.25,  0.5,   1.0,   2.5,
      5.0,   10.0, 30.0, 60.0, 120.0, 300.0, 600.0, 1200.0};
  queue_seconds = registry.Add<Histogram>(
      "gufo_request_queue_seconds",
      "Time from request arrival until a session admits it, including cache "
      "preparation; requests that end before admission are not counted",
      kRequestLatencySeconds);
  first_token_seconds = registry.Add<Histogram>(
      "gufo_time_to_first_token_seconds",
      "Time from request arrival until the first generated token; requests "
      "that end before one are not counted",
      kRequestLatencySeconds);
  static constexpr std::array<double, 13> kTokenLatencySeconds = {
      0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25,
      0.5,   1.0,   2.5,  5.0,  10.0, 30.0};
  e2e_request_seconds = registry.Add<Histogram>(
      "gufo_e2e_request_latency_seconds",
      "Time from request arrival until successful engine completion",
      kRequestLatencySeconds);
  time_per_output_token_seconds = registry.Add<Histogram>(
      "gufo_time_per_output_token_seconds",
      "Mean time between generated tokens in a successful request with at "
      "least two generated tokens",
      kTokenLatencySeconds);
  inter_token_seconds = registry.Add<Histogram>(
      "gufo_inter_token_latency_seconds",
      "Time between consecutive generated tokens within a request",
      kTokenLatencySeconds);
  static constexpr std::array<double, 11> kDecodeRows = {1, 2, 3,  4,  5, 6,
                                                         7, 8, 16, 32, 64};
  decode_submission_rows = registry.Add<Histogram>(
      "gufo_decode_submission_rows",
      "Rows submitted per text runner decode call, including failed calls",
      kDecodeRows);
  request_prefill_seconds = registry.Add<Histogram>(
      "gufo_request_prefill_time_seconds",
      "Timed prefill work per successful request", kRequestLatencySeconds);
  request_decode_seconds = registry.Add<Histogram>(
      "gufo_request_decode_time_seconds",
      "Timed decode work per successful request", kRequestLatencySeconds);
  static constexpr std::array<double, 21> kRequestTokenCounts = {
      1,     2,     4,     8,      16,     32,     64,
      128,   256,   512,   1024,   2048,   4096,   8192,
      16384, 32768, 65536, 131072, 262144, 524288, 1048576};
  static constexpr std::array<double, 1> kCompletionCounts = {1};
  request_prompt_tokens = registry.Add<Histogram>(
      "gufo_request_prompt_tokens",
      "Prompt tokens per successful request, including cached tokens",
      kRequestTokenCounts);
  request_generation_tokens = registry.Add<Histogram>(
      "gufo_request_generation_tokens",
      "Generated tokens per successful request", kRequestTokenCounts);
  request_params_n = registry.Add<Histogram>(
      "gufo_request_params_n",
      "Number of completions requested per successful request",
      kCompletionCounts);
  request_params_max_tokens = registry.Add<Histogram>(
      "gufo_request_params_max_tokens",
      "Positive output token limit per successful request before engine caps, "
      "including configured defaults",
      kRequestTokenCounts);
  prefix_cache_queries = registry.Add<Counter>(
      "gufo_prefix_cache_queries_total",
      "Prompt tokens queried on successful cache-enabled admission");
  prefix_cache_hits = registry.Add<Counter>(
      "gufo_prefix_cache_hits_total",
      "Prompt tokens reused on successful cache-enabled admission");
  logical_prompt_tokens = registry.Add<Counter>(
      "gufo_prompt_tokens_total",
      "Total prompt tokens admitted, including cached tokens");
  const auto successful_requests = registry.AddFamily<Counter>(
      "gufo_request_success_total", "Successful requests by finish reason");
  requests_finished_stop =
      successful_requests.Add({{"finished_reason", "stop"}});
  requests_finished_length =
      successful_requests.Add({{"finished_reason", "length"}});
  request_preemptions =
      registry.Add<Counter>("gufo_request_preemptions_total",
                            "Requests stopped to free shared session state");

  const auto optional = [this](std::vector<Visibility>& group, auto& metric,
                               std::string_view name, std::string_view help) {
    using Metric = std::remove_reference_t<decltype(metric)>;
    const auto family = registry.AddFamily<Metric>(name, help);
    metric = family.Add();
    group.push_back(family.visibility());
  };
  optional(shared_state.families, shared_state.bytes, "gufo_shared_state_bytes",
           "Session state the configured sessions share when they do not all "
           "fit at full context");
  optional(shared_state.families, shared_state.charged_bytes,
           "gufo_shared_state_charged_bytes",
           "Shared session state charged to sessions");
  optional(shared_state.families, shared_state.reclaimable_bytes,
           "gufo_shared_state_reclaimable_bytes",
           "Charged session state held by idle sessions or mapped past a "
           "session's need");
  optional(shared_state.families, shared_state.max_prompt_tokens,
           "gufo_shared_state_max_prompt_tokens",
           "Longest prompt the shared session state holds");
  optional(shared_state.families, shared_state.waits,
           "gufo_shared_state_waits_total",
           "Requests that waited for shared session state");
  optional(shared_state.families, shared_state.pauses,
           "gufo_shared_state_pauses_total",
           "Decoding requests paused until shared session state freed");
  optional(shared_state.families, shared_state.parks,
           "gufo_shared_state_parks_total",
           "Paused requests whose state moved to the RAM cache until older "
           "requests left room");
  optional(shared_state.families, shared_state.preemptions,
           "gufo_shared_state_preemptions_total",
           "Requests stopped with memory_pressure so others could continue");
  optional(prompt_state.families, prompt_state.budget_bytes,
           "gufo_prompt_state_budget_bytes",
           "Host RAM prompt state may claim before admission refuses");
  optional(prompt_state.families, prompt_state.reserved_bytes,
           "gufo_prompt_state_reserved_bytes",
           "Host prompt state charged to in-flight requests");
  optional(prompt_state.families, prompt_state.available_bytes,
           "gufo_prompt_state_available_bytes",
           "Remaining host prompt state budget");
  shared_state.Show(false);
  prompt_state.Show(false);
  slot_families_.emplace(SlotFamilies{
      registry.AddFamily<Counter>(
          "gufo_slot_prompt_tokens_total",
          "Prompt tokens prefilled by each session, excluding cache hits"),
      registry.AddFamily<FloatCounter>(
          "gufo_slot_prefill_seconds_total",
          "Timed prefill work of each session's requests"),
      registry.AddFamily<Counter>("gufo_slot_generated_tokens_total",
                                  "Tokens generated by each session"),
      registry.AddFamily<FloatCounter>(
          "gufo_slot_decode_seconds_total",
          "Timed decode work of each session's requests"),
      registry.AddFamily<Counter>("gufo_slot_draft_tokens_total",
                                  "Draft tokens proposed by each session"),
      registry.AddFamily<Counter>("gufo_slot_draft_accepted_tokens_total",
                                  "Draft tokens accepted by each session"),
  });
}

inline std::vector<SlotMetrics> TextMetrics::Slots(std::size_t count) {
  const std::lock_guard<std::mutex> lock(slots_mutex_);
  while (slots_.size() < count) {
    const std::string slot = std::to_string(slots_.size());
    const auto& families = *slot_families_;
    slots_.push_back({families.prompt_tokens.Add({{"slot", slot}}),
                      families.prefill_seconds.Add({{"slot", slot}}),
                      families.generated_tokens.Add({{"slot", slot}}),
                      families.decode_seconds.Add({{"slot", slot}}),
                      families.draft_tokens.Add({{"slot", slot}}),
                      families.draft_accepted_tokens.Add({{"slot", slot}})});
  }
  return {slots_.begin(), slots_.begin() + static_cast<std::ptrdiff_t>(count)};
}

/// Never destroyed, so late updates during process shutdown stay valid.
inline TextMetrics& Metrics() {
  static TextMetrics* const metrics = new TextMetrics;
  return *metrics;
}

inline double PrefillTokensPerSecond(
    const TextGenerationBackend::Result& result) {
  return result.prefill_ms > 0.0 ? static_cast<double>(result.prefill_tokens) *
                                       1000.0 / result.prefill_ms
                                 : 0.0;
}

/// Adds speculative work to the aggregate counters: the scheduler once per
/// decode step, other backends once when a request ends.
inline void RecordDraftMetrics(std::size_t rounds, std::size_t tokens,
                               std::size_t accepted, std::size_t lookup_tokens,
                               std::size_t lookup_accepted) {
  TextMetrics& metrics = Metrics();
  metrics.draft_rounds.Add(rounds);
  metrics.draft_tokens.Add(tokens);
  metrics.draft_accepted_tokens.Add(accepted);
  metrics.lookup_tokens.Add(lookup_tokens);
  metrics.lookup_accepted_tokens.Add(lookup_accepted);
}

/// Adds one finished request to the request totals and speed gauges. The
/// scheduler calls this when a request ends, whether or not its client reads
/// the result; failed requests are not added.
inline void RecordRequestMetrics(const TextGenerationBackend::Result& result) {
  TextMetrics& metrics = Metrics();
  metrics.cached_prompt_tokens.Add(
      std::min(result.cached_prompt_tokens, result.prompt_tokens));
  metrics.prompt_seconds.Add(result.prefill_ms / 1000.0);
  metrics.gen_seconds.Add(result.decode_ms / 1000.0);
  metrics.max_sequence_tokens.Observe(result.prompt_tokens +
                                      result.completion_tokens);
  const double prompt_per_second = PrefillTokensPerSecond(result);
  const double tok_per_sec =
      (result.decode_ms > 0.0 && result.completion_tokens > 0)
          ? (static_cast<double>(result.completion_tokens) /
             (result.decode_ms / 1000.0))
          : 0.0;

  if (prompt_per_second > 0.0)
    metrics.last_prompt_speed.Set(prompt_per_second);
  if (tok_per_sec > 0.0)
    metrics.last_gen_speed.Set(tok_per_sec);
}

inline std::string GenerationLogDetails(
    const TextGenerationBackend::Result& result) {
  std::ostringstream out;
  out << std::fixed << std::setprecision(1)
      << "prompt_tokens=" << result.prompt_tokens
      << " prefill_tokens=" << result.prefill_tokens
      << " generated_tokens=" << result.completion_tokens << " finish="
      << (result.cancelled ? "cancelled"
          : result.finish_reason == TextGenerationBackend::FinishReason::kLength
              ? "length"
          : result.finish_reason ==
                  TextGenerationBackend::FinishReason::kStopSequence
              ? "stop_sequence"
              : "stop")
      << " cache="
      << (result.cache_disk_hit ? "disk"
          : result.cache_hit    ? "memory"
                                : "miss")
      << " cached_tokens=" << result.cached_prompt_tokens
      << " cache_restore_ms=" << result.cache_restore_ms
      << " queue_depth=" << result.queue_depth_at_submit
      << " resident_at_admission=" << result.resident_requests_at_admission
      << " queue_ms=" << result.queue_ms
      << " shared_prefix_wait_ms=" << result.shared_prefix_wait_ms
      << " ttft_ms=" << result.ttft_ms
      << " prefill_tps=" << PrefillTokensPerSecond(result) << " decode_tps="
      << (result.decode_ms > 0
              ? 1000.0 * result.completion_tokens / result.decode_ms
              : 0.0)
      << " batch_width=" << result.physical_execution_width
      << " plan=" << result.execution_plan
      << " draft_accepted=" << result.draft_accepted_tokens
      << " draft_proposed=" << result.draft_tokens
      << " draft_rounds=" << result.draft_rounds;
  if (result.component_cache)
    out << " cache_schema=component-cache-v1 cache_reuse="
        << result.component_cache->reuse
        << " cache_captures=" << result.component_cache->captures
        << " cache_captured_capacity_bytes="
        << result.component_cache->captured_bytes
        << " cache_global_ledger_bytes="
        << result.component_cache->ledger.total_bytes;
  if (result.draft_tokens > 0)
    out << " acceptance_pct="
        << 100.0 * result.draft_accepted_tokens / result.draft_tokens;
  if (result.lookup_tokens > 0)
    out << " lookup_accepted=" << result.lookup_accepted_tokens
        << " lookup_proposed=" << result.lookup_tokens;
  if (result.ngram_rows > 0)
    out << " ngram_rows=" << result.ngram_rows
        << " ngram_dedup_rows=" << result.ngram_dedup_rows
        << " ngram_cache_hits=" << result.ngram_cache_hits
        << " ngram_disk_reads=" << result.ngram_disk_reads;
  if (result.cache_snapshot_bytes > 0)
    out << " cache_snapshot_bytes=" << result.cache_snapshot_bytes;
  if (result.cache_disk_queued_bytes > 0)
    out << " cache_disk_queued_bytes=" << result.cache_disk_queued_bytes;
  if (!result.cache_hit && !result.cache_miss_reason.empty())
    out << " cache_miss_reason=" << result.cache_miss_reason
        << " common_prefix_tokens=" << result.cache_common_prefix_tokens
        << " nearest_checkpoint_tokens=" << result.cache_checkpoint_tokens;
  return out.str();
}

/// Timed prefill counts work actually executed; usage counts the full prompt.
inline json::Value GenerationTimings(
    const TextGenerationBackend::Result& result) {
  json::Value timings = json::Value::object();
  timings["prompt_n"] = result.prefill_tokens;
  timings["prompt_ms"] = result.prefill_ms;
  timings["prompt_per_token_ms"] =
      result.prefill_tokens > 0
          ? result.prefill_ms / static_cast<double>(result.prefill_tokens)
          : 0.0;
  timings["prompt_per_second"] = PrefillTokensPerSecond(result);
  timings["predicted_n"] = result.completion_tokens;
  timings["predicted_ms"] = result.decode_ms;
  timings["predicted_per_token_ms"] =
      result.completion_tokens > 0
          ? result.decode_ms / static_cast<double>(result.completion_tokens)
          : 0.0;
  timings["predicted_per_second"] =
      result.decode_ms > 0.0 ? static_cast<double>(result.completion_tokens) *
                                   1000.0 / result.decode_ms
                             : 0.0;
  timings["cache_n"] = result.cached_prompt_tokens;
  timings["cache_restore_ms"] = result.cache_restore_ms;
  timings["cache_snapshot_ms"] = result.cache_snapshot_ms;
  timings["cache_disk_enqueue_ms"] = result.cache_disk_enqueue_ms;
  timings["draft_rounds"] = result.draft_rounds;
  timings["draft_n"] = result.draft_tokens;
  timings["draft_n_accepted"] = result.draft_accepted_tokens;
  if (result.component_cache)
    timings["component_cache"] = ComponentCacheJson(*result.component_cache);
  if (result.lookup_tokens > 0) {
    timings["lookup_n"] = result.lookup_tokens;
    timings["lookup_n_accepted"] = result.lookup_accepted_tokens;
  }
  return timings;
}

/// Scheduled requests are recorded by the scheduler when they finish. Other
/// backends contribute here, at completion.
inline void RecordServerMetrics(const TextGenerationBackend::Result& result) {
  if (result.token_metrics_recorded)
    return;
  // Older backends may only report prompt/cache totals. Infer their completed
  // uncached prompt, but never infer work for a partially cancelled request.
  const auto prompt_tokens =
      result.prefill_tokens > 0 || result.cancelled
          ? result.prefill_tokens
          : result.prompt_tokens -
                std::min(result.prompt_tokens, result.cached_prompt_tokens);
  Metrics().prompt_tokens.Add(prompt_tokens);
  Metrics().gen_tokens.Add(result.completion_tokens);
  RecordDraftMetrics(result.draft_rounds, result.draft_tokens,
                     result.draft_accepted_tokens, result.lookup_tokens,
                     result.lookup_accepted_tokens);
  RecordRequestMetrics(result);
}

}  // namespace gufo::server

#endif  // GUFO_SERVER_GENERATION_METRICS_HPP_
