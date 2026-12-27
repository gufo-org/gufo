#include "src/serving/api/model_facts_host.hpp"

#include <string>
#include <string_view>
#include <vector>

#include "src/serving/api/model_service_host.hpp"
#include "src/serving/audio/cpp/audio_service.hpp"

namespace gufo::server {
namespace {

// The primary ID followed by its accepted aliases, in listing order.
std::vector<std::string> ServedIds(const std::string& primary,
                                   const std::vector<std::string>& aliases) {
  std::vector<std::string> ids{primary};
  ids.insert(ids.end(), aliases.begin(), aliases.end());
  return ids;
}

}  // namespace

void VisitModels(const AudioService* tts, const AudioService* asr,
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

std::function<std::string()> MetricsEndpoint(
    const std::shared_ptr<AudioService>& tts,
    const std::shared_ptr<AudioService>& asr) {
  if (const auto& audio = asr != nullptr ? asr : tts; audio != nullptr)
    return [audio] { return audio->RenderMetrics(); };
  return {};
}

}  // namespace gufo::server
