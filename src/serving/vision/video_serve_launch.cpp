#include "src/serving/vision/video_serve_launch.hpp"

#include <chrono>
#include <cstdint>
#include <exception>
#include <iostream>
#include <memory>

#include "src/serving/launch/serve_launch_context.hpp"
#include "src/serving/launch/serve_process.hpp"
#include "src/serving/vision/video_jobs/cpp/video_jobs.hpp"

namespace gufo::server {
std::optional<ServeResult> LaunchVideoServer(ServeLaunchContext& context,
                                             VideoServeConfig& config) {
  if (!context.PrepareServerOptions("video")) {
    return ServeResult{.exit_code = 2};
  }

  if (config.ttl_seconds == 0 ||
      config.ttl_seconds >
          static_cast<std::uint64_t>(std::chrono::seconds::max().count())) {
    std::cerr << "Error: --ttl must be a positive duration\n";
    return ServeResult{.exit_code = 2};
  }

  if (config.model.empty()) {
    std::cerr << "Error: --model <DIR> is required for video server\n";
    return ServeResult{.exit_code = 2, .print_usage = true};
  }

  if (context.check_only())
    return ServeResult{.exit_code = 0};
  ModelLoadLog load_log("video_inventory", config.model);
  // A provider that throws while restart recovery checks a stored job stops
  // the start; report it like any other startup failure.
  try {
    context.services().video_jobs =
        std::make_shared<VideoJobService>(VideoJobServiceOptions{
            .model_root = config.model,
            .source_manifest = config.manifest,
            .storage_root = config.root,
            .queue_capacity = 1,
            .artifact_ttl = std::chrono::seconds(
                static_cast<std::chrono::seconds::rep>(config.ttl_seconds)),
            // Video's canonical names select presets, so every supplied
            // name is an accepted alias of the root minimax-h3 (#957).
            .model_aliases = config.served_model_names,
            .loras = config.loras,
            .validate_model_inventory = true,
            .id_factory = {},
            .now = {},
            .runner = {},
        });
  } catch (const std::exception& error) {
    std::cerr << "Error enabling MiniMax H3 video service: " << error.what()
              << '\n';
    return ServeResult{.exit_code = 1};
  }
  if (!context.services().video_jobs->ready()) {
    std::cerr << "Error enabling MiniMax H3 video service: "
              << context.services().video_jobs->initialization_error() << '\n';
    return ServeResult{.exit_code = 1};
  }
  load_log.Complete("model=minimax-h3 sessions=1 queue_capacity=1 weights=lazy"
                    " loras=" + std::to_string(config.loras.size()),
                    false);
  return std::nullopt;
}

}  // namespace gufo::server
