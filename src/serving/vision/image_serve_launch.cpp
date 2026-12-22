#include "src/serving/vision/image_serve_launch.hpp"

#include <algorithm>
#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

#include "src/serving/launch/serve_launch_context.hpp"
#include "src/serving/launch/serve_process.hpp"
#include "src/serving/vision/image_service.hpp"

namespace gufo::server {
std::optional<ServeResult> LaunchImageServer(ServeLaunchContext& context,
                                             ImageServeConfig& config) {
  auto provider_options = context.ParseProviderOptions();
  if (!provider_options)
    return ServeResult{.exit_code = 2};
  if (!context.PrepareServerOptions("image"))
    return ServeResult{.exit_code = 2};
  if (config.model.empty()) {
    std::cerr << "Error: --model <DIR> is required for image server\n";
    return ServeResult{.exit_code = 2};
  }
  // Adapter names and defaults are usage errors: report them before the
  // runner loads any weights.
  try {
    ValidateLoraOptions(config.loras);
  } catch (const std::invalid_argument& error) {
    std::cerr << "Error: " << error.what() << '\n';
    return ServeResult{.exit_code = 2};
  }
  if (context.check_only())
    return ServeResult{.exit_code = 0};
  // Selection reads only the probe's metadata, so option errors (another
  // provider's option, a missing sidecar path) stop before any weights load.
  const ext::ImageProvider* provider = nullptr;
  try {
    provider = &SelectImageProvider(context.registry(), config.model,
                                    *provider_options);
  } catch (const std::invalid_argument& error) {
    std::cerr << "Error: " << error.what() << '\n';
    return ServeResult{.exit_code = 2};
  } catch (const std::exception& error) {
    std::cerr << "Error loading image model: " << error.what() << '\n';
    return ServeResult{.exit_code = 1};
  }
  const auto& names = config.served_model_names;
  std::string kind = provider->id;
  std::ranges::replace(kind, '-', '_');
  ModelLoadLog load_log(kind, config.model);
  try {
    context.services().images = std::make_shared<ImageService>(
        CreateImageRunner(*provider, config.model, *provider_options),
        names.empty() ? (provider->id == "qwen-image-21" ||
                                 provider->id == "qwen-image-2.1"
                             ? "Qwen-Image-2.1"
                             : provider->id)
                      : names.front(),
        ModelAliases(names), config.loras, config.steps_default);
  } catch (const std::exception& error) {
    std::cerr << "Error loading image model " << provider->id << ": "
              << error.what() << '\n';
    return ServeResult{.exit_code = 1};
  }
  std::string loaded = "model=" + context.services().images->model_id() +
                       " provider=" + provider->id +
                       " weights=mapped upload=on_demand";
  if (!config.loras.files.empty())
    loaded += " loras=" + std::to_string(config.loras.files.size());
  load_log.Complete(loaded);
  return std::nullopt;
}

}  // namespace gufo::server
