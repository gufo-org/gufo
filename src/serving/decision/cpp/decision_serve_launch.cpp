// The C++ side of a launch the gufo-decision crate runs: it opens the
// model's runner and puts the started service into the context.
#include "src/serving/decision/cpp/decision_serve_launch.hpp"

#include <gufo/decision.h>

#include <memory>
#include <string>
#include <utility>

#include "src/serving/decision/cpp/decision_service.hpp"
#include "src/serving/launch/serve_host/cpp/serve_host.hpp"
#include "src/serving/launch/serve_launch_context.hpp"

namespace gufo::server {

std::optional<ServeResult> LaunchDecisionServer(ServeLaunchContext& context,
                                                DecisionServeConfig& config) {
  // Before the host: a failed launch logs event=load_failed, then unloads.
  std::unique_ptr<ext::DecisionRunner> runner;
  ServeHost serve_host(
      context, [&](const std::filesystem::path& model,
                   ext::ParsedOptions options, std::string* text) {
        runner = OpenDecisionRunner({.model_root = model.string(),
                                     .projector_path = config.mmproj.string(),
                                     .maximum_context_tokens = config.context,
                                     .provider_options = std::move(options)},
                                    text);
        return runner != nullptr;
      });
  const std::string model = ServePathBytes(config.model);
  const std::string model_id = PrimaryModelName(config.served_model_names);
  const auto aliases = ModelAliases(config.served_model_names);
  const auto names = ServedNameBytes(model_id, aliases);
  const GufoDecisionLaunch launch{.model = ServeBytes(model),
                                  .served_model_names = names.data(),
                                  .served_model_name_count = names.size(),
                                  .context_tokens = config.context};
  const GufoServeHost host = serve_host.host();
  GufoDecisionService* service = nullptr;
  const auto exit_code = gufo_decision_launch(&host, &launch, &service);
  if (service == nullptr)
    return serve_host.Stopped(exit_code);
  auto started = std::make_shared<DecisionService>(service, std::move(runner));
  serve_host.Rethrow();
  context.services().decisions = std::move(started);
  return std::nullopt;
}

}  // namespace gufo::server
