#include "src/serving/api/model_facts_host.hpp"

#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/serving/api/model_service_host.hpp"
#include "src/serving/audio/cpp/asr_service.hpp"
#include "src/serving/audio/cpp/tts_service.hpp"
#include "src/serving/text/generation_metrics.hpp"
#include "src/serving/text/text_generation_backend.hpp"

namespace gufo::server {
namespace {

// The primary ID followed by its accepted aliases, in listing order.
std::vector<std::string> ServedIds(const std::string& primary,
                                   const std::vector<std::string>& aliases) {
  std::vector<std::string> ids{primary};
  ids.insert(ids.end(), aliases.begin(), aliases.end());
  return ids;
}

/// Context held by in-flight requests across all sessions.
double KvCacheUsageRatio(const TextGenerationBackend& b) {
  const auto sessions = b.session_states();
  const std::size_t capacity = sessions.size() * b.max_context();
  if (capacity == 0) {
    return 0.0;
  }
  std::size_t used = 0;
  for (const auto& session : sessions) {
    used += session.prompt_tokens + session.generated_tokens;
  }
  return static_cast<double>(used) / static_cast<double>(capacity);
}

std::string LlamaMetrics(TextGenerationBackend& b) {
  // The cells are process-global, so a concurrent scrape could Show or Set
  // between this scrape's updates and its render.
  static std::mutex scrape_mutex;
  const std::lock_guard<std::mutex> lock(scrape_mutex);
  TextMetrics& metrics = Metrics();
  metrics.kv_cache_usage_ratio.Set(KvCacheUsageRatio(b));
  const auto shared = b.shared_state();
  metrics.shared_state.Show(shared.has_value());
  if (shared) {
    metrics.shared_state.bytes.Set(shared->shared_bytes);
    metrics.shared_state.charged_bytes.Set(shared->charged_bytes);
    metrics.shared_state.reclaimable_bytes.Set(shared->reclaimable_bytes);
    metrics.shared_state.max_prompt_tokens.Set(shared->max_prompt_tokens);
    metrics.shared_state.waits.Set(shared->waits);
    metrics.shared_state.pauses.Set(shared->pauses);
    metrics.shared_state.preemptions.Set(shared->preemptions);
  }
  const auto budget = b.prompt_admission_budget();
  metrics.prompt_state.Show(budget.has_value());
  if (budget) {
    metrics.prompt_state.budget_bytes.Set(budget->budget_bytes);
    metrics.prompt_state.reserved_bytes.Set(budget->used_bytes);
    metrics.prompt_state.available_bytes.Set(budget->available_bytes);
  }
  return metrics.registry.Render();
}

}  // namespace

void VisitModels(const TtsService* tts, const AsrService* asr,
                 const std::function<void(const GufoApiModel&)>& add) {
  const auto add_all =
      [&](const std::string& primary, const std::vector<std::string>& aliases,
          std::string_view owner, std::string_view capability) {
        for (const auto& id : ServedIds(primary, aliases))
          add({.id = Slice(id),
               .owned_by = Slice(owner),
               .context_length = 0,
               .root = {},
               .capability = Slice(capability),
               .gufo = {},
               .modalities = 0});
      };
  if (tts != nullptr && tts->ready())
    add_all(tts->model_id(), tts->model_aliases(), "operator-supplied-qwen",
            "audio_tts");
  if (asr != nullptr && asr->ready())
    add_all(asr->model_id(), asr->model_aliases(), "operator-supplied-qwen",
            "audio_asr");
}

void VisitProps(const TextGenerationBackend& b,
                const std::function<void(const GufoApiProps&)>& visit) {
  const auto shared = b.shared_state();
  visit({.slots = b.session_states().size(),
         .shared_state = shared.has_value(),
         .max_prompt_tokens = shared ? shared->max_prompt_tokens : 0});
}

void VisitSlots(const TextGenerationBackend& b,
                const std::function<void(const GufoApiSlot&)>& visit) {
  auto sessions = b.session_states();
  if (sessions.empty())
    sessions.emplace_back();
  const std::string model = b.model_id();
  for (const auto& session : sessions)
    visit({.model = Slice(model),
           .context = b.max_context(),
           .processing = session.processing,
           .speculative = session.speculative,
           .request = session.request_id,
           .prompt_tokens = session.prompt_tokens,
           .cached_prompt_tokens = session.cached_prompt_tokens,
           .processed_prompt_tokens = session.processed_prompt_tokens,
           .generated_tokens = session.generated_tokens,
           .remaining_tokens = session.remaining_tokens,
           .prefill_ms = session.prefill_ms,
           .decode_ms = session.decode_ms,
           .draft_rounds = session.draft_rounds,
           .draft_tokens = session.draft_tokens,
           .draft_accepted_tokens = session.draft_accepted_tokens});
}

std::function<std::string()> MetricsEndpoint(
    const std::shared_ptr<TextGenerationBackend>& text,
    const std::shared_ptr<AsrService>& asr) {
  if (text != nullptr)
    return [text] { return LlamaMetrics(*text); };
  if (asr != nullptr)
    return [asr] { return asr->RenderMetrics(); };
  return {};
}

}  // namespace gufo::server
