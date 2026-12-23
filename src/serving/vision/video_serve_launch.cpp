// The C++ side of the launch the gufo-video-jobs crate runs: it starts the job
// service.
#include "src/serving/vision/video_serve_launch.hpp"

#include <gufo/video_jobs.h>

#include <chrono>
#include <cstdint>
#include <memory>
#include <string>

#include "src/serving/launch/serve_host/cpp/serve_host.hpp"
#include "src/serving/launch/serve_launch_context.hpp"
#include "src/serving/vision/video_jobs/cpp/video_jobs.hpp"

namespace gufo::server {
std::optional<ServeResult> LaunchVideoServer(ServeLaunchContext& context,
                                             VideoServeConfig& config) {
  ServeHost serve_host(
      context, [&](const std::filesystem::path&, const ext::ParsedOptions&,
                   std::string* text) {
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
                .validate_model_inventory = true,
                .id_factory = {},
                .now = {},
                .runner = {},
            });
        const auto& service = *context.services().video_jobs;
        *text = service.ready() ? "" : service.initialization_error();
        return service.ready();
      });
  const std::string model = ServePathBytes(config.model);
  const GufoServeHost host = serve_host.host();
  std::int32_t exit_code = 0;
  if (!gufo_video_jobs_launch(&host, ServeBytes(model), config.ttl_seconds,
                              &exit_code))
    return serve_host.Stopped(exit_code);
  serve_host.Rethrow();
  return std::nullopt;
}

}  // namespace gufo::server
