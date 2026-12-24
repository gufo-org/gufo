#ifndef GUFO_SERVING_MEDIA_MEDIA_SERVE_LAUNCH_HPP_
#define GUFO_SERVING_MEDIA_MEDIA_SERVE_LAUNCH_HPP_

// `gufo serve audio-generation`, `gufo serve frame-postprocess` and
// `gufo serve object-generation`: the experimental media modalities, run by
// `RunServer` (src/serving/launch/serve_launch.hpp).
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "gufo/ext/registry.hpp"
#include "src/serving/launch/serve_config.hpp"
#include "src/serving/media/media_service/cpp/media_service.hpp"

namespace gufo::server {

struct MediaServeConfig {
  MediaCapability capability = MediaCapability::kAudioGeneration;
  std::filesystem::path model;
  std::filesystem::path root = "media-jobs";
  std::uint64_t ttl_seconds = 3600;
  std::vector<std::string> served_model_names;
};

/// The `gufo serve` subcommand of a capability, for example
/// "audio-generation".
[[nodiscard]] std::string_view MediaSubcommand(MediaCapability capability);

/// The registry's name for a capability.
[[nodiscard]] ext::Capability MediaProviderCapability(
    MediaCapability capability);

class ServeLaunchContext;

/// Selects the provider that claims `config.model` by probing, loads it and
/// sets the media service of `context`; nullopt when the server should start,
/// or the result to return after the error was reported.
std::optional<ServeResult> LaunchMediaServer(ServeLaunchContext& context,
                                             MediaServeConfig& config);

}  // namespace gufo::server

#endif  // GUFO_SERVING_MEDIA_MEDIA_SERVE_LAUNCH_HPP_
