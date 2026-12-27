#ifndef GUFO_TESTS_SUPPORT_TEXT_GENERATION_METRICS_HPP_
#define GUFO_TESTS_SUPPORT_TEXT_GENERATION_METRICS_HPP_

// TEST-ONLY, never linked into the product: the text model's `/metrics` and
// `timings`, which Rust keeps and writes, as the C++ tests read them.
#include <gufo/text_backend_testing.h>
#include <gufo/text_scheduler_testing.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/formats/json/cpp/json.hpp"
#include "src/serving/metrics/cpp/metrics.hpp"
#include "tests/support/text/text_bridge.hpp"
#include "tests/support/text/text_generation_backend.hpp"

namespace gufo::server {

/// A series of the text model's `/metrics`, which Rust keeps
/// (src/serving/text/scheduler/src/metrics.rs).
template<class Metric>
Metric TextSeries(std::string_view family, std::string_view label = {}) {
  const auto bytes = [](std::string_view text) -> GufoSchedulerBytes {
    return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
  };
  const auto* cell = gufo_text_metrics_series(bytes(family), bytes(label));
  if (cell == nullptr)
    throw std::logic_error("no series " + std::string(family));
  return Metric(cell);
}

/// One execution session's share of the scheduled token and time totals.
struct SlotMetrics {
  explicit SlotMetrics(const std::string& slot)
      : prompt_tokens(TextSeries<core::metrics::Counter>(
            "gufo_slot_prompt_tokens_total", slot)),
        prefill_seconds(TextSeries<core::metrics::FloatCounter>(
            "gufo_slot_prefill_seconds_total", slot)),
        generated_tokens(TextSeries<core::metrics::Counter>(
            "gufo_slot_generated_tokens_total", slot)),
        decode_seconds(TextSeries<core::metrics::FloatCounter>(
            "gufo_slot_decode_seconds_total", slot)),
        draft_tokens(TextSeries<core::metrics::Counter>(
            "gufo_slot_draft_tokens_total", slot)),
        draft_accepted_tokens(TextSeries<core::metrics::Counter>(
            "gufo_slot_draft_accepted_tokens_total", slot)) {}

  core::metrics::Counter prompt_tokens;
  core::metrics::FloatCounter prefill_seconds;
  core::metrics::Counter generated_tokens;
  core::metrics::FloatCounter decode_seconds;
  core::metrics::Counter draft_tokens;
  core::metrics::Counter draft_accepted_tokens;
};

/// What tests set and read of the text model's `/metrics`.
struct TextMetrics {
  /// Series for sessions [0, count), created on first use.
  [[nodiscard]] static std::vector<SlotMetrics> Slots(std::size_t count) {
    gufo_text_metrics_slots(count);
    std::vector<SlotMetrics> slots;
    for (std::size_t slot = 0; slot < count; ++slot)
      slots.emplace_back(std::to_string(slot));
    return slots;
  }

  struct {
    [[nodiscard]] std::string Render() const {
      return core::metrics::Render(gufo_text_metrics_registry());
    }
  } registry;
  core::metrics::Counter device_lost =
      TextSeries<core::metrics::Counter>("gufo_device_lost_total");
  core::metrics::IntGauge requests_processing =
      TextSeries<core::metrics::IntGauge>("llamacpp:requests_processing");
  core::metrics::IntGauge requests_deferred =
      TextSeries<core::metrics::IntGauge>("llamacpp:requests_deferred");
  core::metrics::Gauge kv_cache_usage_ratio =
      TextSeries<core::metrics::Gauge>("llamacpp:kv_cache_usage_ratio");

  struct SharedState {
    core::metrics::UintGauge bytes =
        TextSeries<core::metrics::UintGauge>("gufo_shared_state_bytes");
    core::metrics::UintGauge charged_bytes =
        TextSeries<core::metrics::UintGauge>("gufo_shared_state_charged_bytes");
    core::metrics::UintGauge reclaimable_bytes =
        TextSeries<core::metrics::UintGauge>(
            "gufo_shared_state_reclaimable_bytes");
    core::metrics::UintGauge max_prompt_tokens =
        TextSeries<core::metrics::UintGauge>(
            "gufo_shared_state_max_prompt_tokens");
    core::metrics::Counter waits =
        TextSeries<core::metrics::Counter>("gufo_shared_state_waits_total");
    core::metrics::Counter pauses =
        TextSeries<core::metrics::Counter>("gufo_shared_state_pauses_total");
    core::metrics::Counter preemptions = TextSeries<core::metrics::Counter>(
        "gufo_shared_state_preemptions_total");

    void Show(bool visible) const {
      gufo_text_metrics_show_shared_state(visible);
    }
  } shared_state;
  struct PromptState {
    core::metrics::UintGauge budget_bytes =
        TextSeries<core::metrics::UintGauge>("gufo_prompt_state_budget_bytes");
    core::metrics::UintGauge reserved_bytes =
        TextSeries<core::metrics::UintGauge>(
            "gufo_prompt_state_reserved_bytes");
    core::metrics::UintGauge available_bytes =
        TextSeries<core::metrics::UintGauge>(
            "gufo_prompt_state_available_bytes");

    void Show(bool visible) const {
      gufo_text_metrics_show_prompt_state(visible);
    }
  } prompt_state;
};

/// Never destroyed, so late updates during process shutdown stay valid.
inline TextMetrics& Metrics() {
  static TextMetrics* const metrics = new TextMetrics;
  return *metrics;
}

/// The `timings` of a reply with this result, which Rust writes.
inline json::Value GenerationTimings(
    const TextGenerationBackend::Result& result) {
  const testing::GeneratedView view(result);
  testing::Received received;
  gufo_test_text_timings(view.get(), received.out());
  received.Check();
  return json::parse(received.text);
}

inline double PrefillTokensPerSecond(
    const TextGenerationBackend::Result& result) {
  return GenerationTimings(result).find("prompt_per_second")->as_double();
}

/// Scheduled requests are recorded by the scheduler when they finish. Other
/// backends contribute here, at completion.
inline void RecordServerMetrics(const TextGenerationBackend::Result& result) {
  if (result.token_metrics_recorded)
    return;
  const GufoSchedulerNumbers numbers{
      .prompt_tokens = result.prompt_tokens,
      .cached_prompt_tokens = result.cached_prompt_tokens,
      .completion_tokens = result.completion_tokens,
      .draft_rounds = result.draft_rounds,
      .draft_tokens = result.draft_tokens,
      .draft_accepted_tokens = result.draft_accepted_tokens,
      .lookup_tokens = result.lookup_tokens,
      .lookup_accepted_tokens = result.lookup_accepted_tokens,
      .prefill_tokens = result.prefill_tokens,
      .prefill_ms = result.prefill_ms,
      .decode_ms = result.decode_ms,
      .cancelled = result.cancelled,
  };
  gufo_text_metrics_record(&numbers);
}

}  // namespace gufo::server

#endif  // GUFO_TESTS_SUPPORT_TEXT_GENERATION_METRICS_HPP_
