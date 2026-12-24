// The C++ side of a launch the gufo-embed crate runs: it opens the model's
// runner and puts the started service into the context.
#include "src/serving/embed/cpp/embed_serve_launch.hpp"

#include <gufo/embed.h>

#include <memory>
#include <string>
#include <utility>

#include "src/serving/embed/cpp/embedding_service.hpp"
#include "src/serving/embed/cpp/rerank_service.hpp"
#include "src/serving/launch/serve_host/cpp/serve_host.hpp"
#include "src/serving/launch/serve_launch_context.hpp"

namespace gufo::server {
namespace {

/// Runs the launch of `Service`. `open` loads the runner, and `name(runner)`
/// is the runner's own model name.
template<typename Service, typename Runner, typename Open, typename Name>
std::optional<ServeResult> Launch(ServeLaunchContext& context,
                                  GufoEmbedLaunch launch,
                                  const std::filesystem::path& model,
                                  const std::vector<std::string>& names,
                                  std::shared_ptr<Service>* started, Open open,
                                  Name name) {
  // Before the host: a failed launch logs event=load_failed, then unloads.
  std::unique_ptr<Runner> runner;
  ServeHost serve_host(context,
                       [&](const std::filesystem::path& root,
                           ext::ParsedOptions options, std::string* text) {
                         runner = open(root, std::move(options), text);
                         if (runner)
                           *text = name(*runner);
                         return runner != nullptr;
                       });
  const std::string model_bytes = ServePathBytes(model);
  const std::string model_id = PrimaryModelName(names);
  const auto aliases = ModelAliases(names);
  const auto name_bytes = ServedNameBytes(model_id, aliases);
  launch.model = ServeBytes(model_bytes);
  launch.served_model_names = name_bytes.data();
  launch.served_model_name_count = name_bytes.size();
  const GufoServeHost host = serve_host.host();
  GufoEmbedService* service = nullptr;
  const auto exit_code = gufo_embed_launch(&host, &launch, &service);
  if (service == nullptr)
    return serve_host.Stopped(exit_code);
  EmbedServiceHandle handle(service);
  serve_host.Rethrow();
  *started = std::make_shared<Service>(std::move(handle), std::move(runner));
  return std::nullopt;
}

}  // namespace

std::optional<ServeResult> LaunchEmbeddingServer(ServeLaunchContext& context,
                                                 EmbeddingServeConfig& config) {
  GufoEmbedLaunch launch{};
  launch.capability = GUFO_EMBED_EMBEDDING;
  launch.default_prompt_name = ServeBytes(config.default_prompt_name);
  return Launch<EmbeddingService, ext::EmbeddingRunner>(
      context, launch, config.model, config.served_model_names,
      &context.services().embeddings,
      [&](std::filesystem::path model, ext::ParsedOptions options,
          std::string* error) {
        EmbeddingServiceOptions service;
        service.model_root = std::move(model);
        service.provider_options = std::move(options);
        service.model_id = PrimaryModelName(config.served_model_names);
        return OpenEmbeddingRunner(std::move(service), error);
      },
      [](const ext::EmbeddingRunner&) { return std::string(); });
}

std::optional<ServeResult> LaunchRerankServer(ServeLaunchContext& context,
                                              RerankServeConfig& config) {
  GufoEmbedLaunch launch{};
  launch.capability = GUFO_EMBED_RERANK;
  return Launch<RerankService, ext::RerankRunner>(
      context, launch, config.model, config.served_model_names,
      &context.services().rerank,
      [](std::filesystem::path model, ext::ParsedOptions options,
         std::string* error) {
        RerankServiceOptions service;
        service.model_root = std::move(model);
        service.provider_options = std::move(options);
        return OpenRerankRunner(std::move(service), error);
      },
      [](const ext::RerankRunner& runner) { return runner.ModelId(); });
}

}  // namespace gufo::server
