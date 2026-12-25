#ifndef GUFO_SERVING_MEDIA_MEDIA_SERVE_LAUNCH_HPP_
#define GUFO_SERVING_MEDIA_MEDIA_SERVE_LAUNCH_HPP_

// Opens the model of `gufo serve audio-generation`, `frame-postprocess` and
// `object-generation` for the launch of their Rust service.
#include <gufo/media_service.h>

#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <string_view>

#include "gufo/ext/registry.hpp"
#include "src/serving/launch/serve_host/cpp/serve_host.hpp"
#include "src/serving/media/media_service/cpp/media_model.hpp"

namespace gufo::server {

class MediaLaunch {
public:
  /// The arguments outlive the launch. `host` has the provider options, and
  /// `model` receives what the launch loads.
  MediaLaunch(const ext::Registry& registry, ext::Capability capability,
              const std::filesystem::path& root, const ServeHost& host,
              std::shared_ptr<void>* model)
      : registry_(registry),
        capability_(capability),
        root_(root),
        host_(host),
        model_(model) {}
  MediaLaunch(const MediaLaunch&) = delete;
  MediaLaunch& operator=(const MediaLaunch&) = delete;

  /// The calls that open the model are valid while this object lives.
  [[nodiscard]] GufoMediaHost host();

private:
  std::string Choose();
  template<typename Runner, typename Provider>
  std::string Choose(std::string_view command, std::string_view capability,
                     const Provider* (*find)(std::string_view));

  const ext::Registry& registry_;
  ext::Capability capability_;
  const std::filesystem::path& root_;
  const ServeHost& host_;
  std::shared_ptr<void>* model_;
  /// Loads the runner of the chosen provider.
  std::function<std::shared_ptr<MediaModel>()> load_;
};

}  // namespace gufo::server

#endif  // GUFO_SERVING_MEDIA_MEDIA_SERVE_LAUNCH_HPP_
