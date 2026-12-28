#include "src/serving/launch/model_serve_launch.hpp"

#include <gufo/api.h>
#include <gufo/decision.h>

#include <memory>
#include <utility>

#include "src/serving/api/model_service_host.hpp"
#include "src/serving/decision/cpp/decision_runner.hpp"
#include "src/serving/embed/cpp/embed_runner.hpp"
#include "src/serving/launch/serve_host/cpp/serve_host.hpp"
#include "src/serving/launch/serve_launch_context.hpp"
#include "src/serving/media/media_service/cpp/media_serve_launch.hpp"
#include "src/serving/vision/image_service/cpp/image_serve_launch.hpp"
#include "src/serving/vision/video_jobs/cpp/video_model.hpp"

namespace gufo::server {
namespace {

/// Loads the model; `text` receives its own name or why it cannot run.
bool Open(const ModelServeConfig& config, const std::string& root,
          ext::ParsedOptions options, OwnedModel* model,
          GufoDecisionLaunch* decision, std::string* text) {
  if (config.capability == ext::Capability::kEmbeddings) {
    auto runner = OpenEmbeddingRunner(
        {.model_root = root, .provider_options = std::move(options)},
        config.served_model_name, text);
    if (runner)
      model->embeddings = EmbeddingHost(runner.get(), "hip");
    model->runner = std::move(runner);
  } else if (config.capability == ext::Capability::kRerank) {
    auto runner = OpenRerankRunner(
        {.model_root = root, .provider_options = std::move(options)}, text);
    if (runner) {
      *text = runner->ModelId();
      model->rerank = RerankHost(runner.get(), "extension");
    }
    model->runner = std::move(runner);
  } else {
    auto runner = OpenDecisionRunner({.model_root = root,
                                      .projector_path = config.projector,
                                      .maximum_context_tokens = config.context,
                                      .provider_options = std::move(options)},
                                     text, &decision->context_tokens);
    if (runner)
      model->decisions = DecisionHost(runner.get());
    model->runner = std::move(runner);
  }
  return model->runner != nullptr;
}

}  // namespace

std::optional<ServeResult> LaunchModelServer(ServeLaunchContext& context,
                                             ModelServeConfig& config) {
  // Before the host: a failed launch logs event=load_failed, then unloads.
  OwnedModel model;
  GufoDecisionLaunch decision{};
  ServeHost serve_host(context,
                       [&](const std::filesystem::path& root,
                           ext::ParsedOptions options, std::string* text) {
                         return Open(config, root.string(), std::move(options),
                                     &model, &decision, text);
                       });
  // A media or image launch selects the provider before it loads the model.
  MediaLaunch media(context.registry(), config.capability, config.model,
                    serve_host, &model.runner);
  const GufoMediaHost media_host = media.host();
  GufoServeHost host = serve_host.host();
  host.modality = &media_host;
  if (config.capability == ext::Capability::kDecision)
    host.modality = &decision;
  ImageLaunch image(context.registry(), config.model, serve_host,
                    &model.runner);
  const GufoImageHost image_host = image.host();
  if (config.capability == ext::Capability::kImageGeneration)
    host.modality = &image_host;
  VideoLaunch video(config.model, config.manifest, config.loras, &model.runner);
  const GufoVideoHost video_host = video.host();
  if (config.capability == ext::Capability::kVideoGeneration)
    host.modality = &video_host;
  const void* service = nullptr;
  const auto exit_code =
      config.launch->launch(config.launch->context, &host, &service);
  if (service == nullptr)
    return serve_host.Stopped(exit_code);
  model.service.reset(config.launch);
  serve_host.Rethrow();
  if (config.capability == ext::Capability::kEmbeddings)
    model.embeddings.service = static_cast<const GufoEmbedService*>(service);
  else if (config.capability == ext::Capability::kRerank)
    model.rerank.service = static_cast<const GufoEmbedService*>(service);
  else if (config.capability == ext::Capability::kImageGeneration)
    model.images = static_cast<const GufoImageService*>(service);
  else if (config.capability == ext::Capability::kVideoGeneration)
    model.video = static_cast<const GufoVideoJobs*>(service);
  else if (config.capability != ext::Capability::kDecision)
    model.media = static_cast<const GufoMediaService*>(service);
  else
    model.decisions.service = static_cast<const GufoDecisionService*>(service);
  context.services().model = std::move(model);
  return std::nullopt;
}

}  // namespace gufo::server
