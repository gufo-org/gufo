#include "src/serving/embed/rerank_serve_launch.hpp"

#include <exception>
#include <iostream>
#include <memory>
#include <string>
#include <utility>

#include "src/serving/embed/rerank_service.hpp"
#include "src/serving/launch/serve_launch_context.hpp"
#include "src/serving/launch/serve_process.hpp"

namespace gufo::server {
std::optional<ServeResult> LaunchRerankServer(ServeLaunchContext& context,
                                              RerankServeConfig& config) {
  auto provider_options = context.ParseProviderOptions();
  if (!provider_options)
    return ServeResult{.exit_code = 2};
  if (!context.PrepareServerOptions("rerank"))
    return ServeResult{.exit_code = 2};
  if (config.model.empty()) {
    std::cerr << "Error: --model <DIR> is required for rerank server\n";
    return ServeResult{.exit_code = 2};
  }
  if (context.check_only())
    return ServeResult{.exit_code = 0};
  const auto& names = config.served_model_names;
  ModelLoadLog load_log("rerank", config.model);
  try {
    context.services().rerank =
        std::make_shared<RerankService>(RerankServiceOptions{
            .model_root = config.model,
            .provider_options = std::move(*provider_options),
            .validate_model = true,
            .model_id = names.empty() ? std::string() : names.front(),
            .model_aliases = ModelAliases(names),
            .runner = {},
        });
  } catch (const std::exception& error) {
    std::cerr << "Error loading rerank model: " << error.what() << '\n';
    return ServeResult{.exit_code = 1};
  }
  if (!context.services().rerank->ready()) {
    std::cerr << "Error enabling rerank service: "
              << context.services().rerank->initialization_error() << '\n';
    return ServeResult{.exit_code = 1};
  }
  load_log.Complete("model=" + context.services().rerank->model_id());
  return std::nullopt;
}

}  // namespace gufo::server
