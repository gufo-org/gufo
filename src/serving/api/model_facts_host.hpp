#ifndef GUFO_SERVING_API_MODEL_FACTS_HOST_HPP_
#define GUFO_SERVING_API_MODEL_FACTS_HOST_HPP_

#include <gufo/api.h>

#include <functional>
#include <memory>
#include <string>

namespace gufo::server {

class AsrService;
class DecisionService;
class EmbeddingService;
class ImageService;
class MediaService;
class RerankService;
class TextGenerationBackend;
class TtsService;
class VideoJobService;

/// What /v1/models lists of the services that are set.
void VisitModels(TextGenerationBackend* backend,
                 const VideoJobService* video_jobs, const TtsService* tts,
                 const AsrService* asr, const ImageService* images,
                 const EmbeddingService* embeddings,
                 const DecisionService* decisions, const RerankService* rerank,
                 const MediaService* media,
                 const std::function<void(const GufoApiModel&)>& add);
/// What /props and /slots say of the text model.
void VisitProps(const TextGenerationBackend& b,
                const std::function<void(const GufoApiProps&)>& visit);
void VisitSlots(const TextGenerationBackend& b,
                const std::function<void(const GufoApiSlot&)>& visit);

/// Renders /metrics of the first of these that is set; empty without one.
std::function<std::string()> MetricsEndpoint(
    const std::shared_ptr<TextGenerationBackend>& text,
    const std::shared_ptr<EmbeddingService>& embeddings,
    const std::shared_ptr<AsrService>& asr,
    const std::shared_ptr<RerankService>& rerank);

}  // namespace gufo::server

#endif  // GUFO_SERVING_API_MODEL_FACTS_HOST_HPP_
