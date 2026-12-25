#include "src/serving/api/model_facts_host.hpp"

#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/serving/api/media_model.hpp"
#include "src/serving/api/model_service_host.hpp"
#include "src/serving/audio/cpp/asr_service.hpp"
#include "src/serving/audio/cpp/tts_service.hpp"
#include "src/serving/decision/cpp/decision_service.hpp"
#include "src/serving/embed/cpp/embedding_service.hpp"
#include "src/serving/embed/cpp/rerank_service.hpp"
#include "src/serving/media/media_service/cpp/media_service.hpp"
#include "src/serving/text/generation_metrics.hpp"
#include "src/serving/text/text_generation_backend.hpp"
#include "src/serving/vision/image_service/cpp/image_service.hpp"
#include "src/serving/vision/video_jobs/cpp/video_jobs.hpp"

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
    metrics.shared_state.parks.Set(shared->parks);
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

/// Passes every served model to `add`, in listing order.
void VisitModels(TextGenerationBackend* backend,
                 const VideoJobService* video_jobs, const TtsService* tts,
                 const AsrService* asr, const ImageService* images,
                 const EmbeddingService* embeddings,
                 const DecisionService* decisions, const RerankService* rerank,
                 const MediaService* media,
                 const std::function<void(const GufoApiModel&)>& add) {
  const auto add_all =
      [&](const std::string& primary, const std::vector<std::string>& aliases,
          std::string_view owner, std::string_view capability,
          std::string_view gufo = {}, std::uint32_t modalities = 0) {
        for (const auto& id : ServedIds(primary, aliases))
          add({.id = Slice(id),
               .owned_by = Slice(owner),
               .context_length = 0,
               .root = {},
               .capability = Slice(capability),
               .gufo = Slice(gufo),
               .modalities = modalities});
      };
  if (backend != nullptr) {
    const std::uint32_t modalities =
        GUFO_API_TEXT |
        (backend->request_capabilities().images ? GUFO_API_IMAGE : 0U);
    for (const auto& id : backend->model_ids())
      add({.id = Slice(id),
           .owned_by = Slice("gufo"),
           .context_length = backend->max_context(),
           .root = {},
           .capability = {},
           .gufo = {},
           .modalities = modalities});
  }
  if (video_jobs != nullptr && video_jobs->ready()) {
    const auto add_video = [&](std::string_view id, std::string_view root) {
      add({.id = Slice(id),
           .owned_by = Slice("operator-supplied-minimax"),
           .context_length = 0,
           .root = Slice(root),
           .capability = Slice("video"),
           .gufo = {},
           .modalities = 0});
    };
    add_video("minimax-h3", {});
    for (const std::string_view preset :
         {"minimax-h3-exact", "minimax-h3-fast", "minimax-h3-aggressive",
          "minimax-h3-dev", "minimax-h3-fullres"})
      add_video(preset, "minimax-h3");
    // Configured `--served-model-name` aliases of the root model (#957).
    for (const auto& alias : video_jobs->model_aliases())
      add_video(alias, "minimax-h3");
  }
  if (tts != nullptr && tts->ready())
    add_all(tts->model_id(), tts->model_aliases(), "operator-supplied-qwen",
            "audio_tts");
  if (asr != nullptr && asr->ready())
    add_all(asr->model_id(), asr->model_aliases(), "operator-supplied-qwen",
            "audio_asr");
  if (images != nullptr)
    add_all(images->model_id(), images->model_aliases(),
            "operator-supplied-qwen", "image");
  if (embeddings != nullptr && embeddings->ready())
    add_all(embeddings->model_id(), embeddings->model_aliases(),
            "operator-supplied-gemma", "embedding");
  if (rerank != nullptr && rerank->ready())
    add_all(rerank->model_id(), rerank->model_aliases(), "gufo", "rerank");
  if (media != nullptr && media->ready())
    add_all(media->model_id(), media->model_aliases(), "gufo",
            CapabilityName(media->capability()), MediaModelJson(*media).dump());
  if (decisions != nullptr)
    add_all(
        decisions->model_id(), decisions->model_aliases(), "gufo", "decision",
        {},
        GUFO_API_TEXT |
            (decisions->multimodal() ? GUFO_API_IMAGE | GUFO_API_AUDIO : 0U));
}

void VisitProps(const TextGenerationBackend& b,
                const std::function<void(const GufoApiProps&)>& visit) {
  const std::string model = b.model_id();
  const std::string path = b.model_path();
  const std::string build = b.build_info();
  const auto shared = b.shared_state();
  const auto defaults = b.sampling_defaults();
  const auto sampling = defaults.Resolve(b.reasoning_defaults().enabled);
  visit({.model = Slice(model),
         .model_path = Slice(path),
         .build_info = Slice(build),
         .slots = b.session_states().size(),
         .shared_state = shared.has_value(),
         .max_prompt_tokens = shared ? shared->max_prompt_tokens : 0,
         .context = b.max_context(),
         .images = b.request_capabilities().images,
         .temperature = sampling.temperature,
         .top_k = static_cast<double>(static_cast<int>(sampling.top_k)),
         .top_p = sampling.top_p,
         .min_p = sampling.min_p,
         .seed = static_cast<double>(static_cast<long long>(sampling.seed)),
         .repeat_penalty = sampling.repeat_penalty,
         .repeat_last_n = static_cast<double>(sampling.repeat_last_n),
         .frequency_penalty = sampling.frequency_penalty,
         .presence_penalty = sampling.presence_penalty,
         .max_tokens = defaults.max_tokens});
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
    const std::shared_ptr<EmbeddingService>& embeddings,
    const std::shared_ptr<AsrService>& asr,
    const std::shared_ptr<RerankService>& rerank) {
  if (text != nullptr)
    return [text] { return LlamaMetrics(*text); };
  if (embeddings != nullptr)
    return [embeddings] { return embeddings->RenderMetrics(); };
  if (asr != nullptr)
    return [asr] { return asr->RenderMetrics(); };
  if (rerank != nullptr)
    return [rerank] { return rerank->RenderMetrics(); };
  return {};
}

}  // namespace gufo::server
