#include "src/serving/decision/decision_serve_launch.hpp"

#include <iostream>
#include <string>

#include "src/serving/decision/decision_service.hpp"
#include "src/serving/launch/serve_launch_context.hpp"
#include "src/serving/launch/serve_process.hpp"

namespace gufo::server {
std::optional<ServeResult> LaunchDecisionServer(ServeLaunchContext& context,
                                                DecisionServeConfig& config) {
  auto provider_options = context.ParseProviderOptions();
  if (!provider_options)
    return ServeResult{.exit_code = 2};
  if (!context.PrepareServerOptions("decision"))
    return ServeResult{.exit_code = 2};
  if (config.model.empty() || config.context == 0) {
    std::cerr << "Error: --model and a positive --context are required for "
                 "decision server\n";
    return ServeResult{.exit_code = 2};
  }
  if (context.check_only())
    return ServeResult{.exit_code = 0};
  ModelLoadLog load_log("decision", config.model);
  std::string error;
  context.services().decisions = CreateDecisionService(
      {.model_root = config.model.string(),
       .projector_path = config.mmproj.string(),
       .maximum_context_tokens = config.context,
       .provider_options = *provider_options},
      PrimaryModelName(config.served_model_names), &error);
  if (!context.services().decisions) {
    std::cerr << "Error loading decision model: " << error << '\n';
    return ServeResult{.exit_code = 1};
  }
  context.services().decisions->model_aliases =
      ModelAliases(config.served_model_names);
  load_log.Complete("model=" + context.services().decisions->model_id +
                    " context_tokens=" + std::to_string(config.context));
  return std::nullopt;
}

}  // namespace gufo::server
