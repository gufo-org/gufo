#ifndef GUFO_SERVING_VISION_IMAGE_SERVE_LAUNCH_HPP_
#define GUFO_SERVING_VISION_IMAGE_SERVE_LAUNCH_HPP_

// The C++ side of a `gufo serve image` launch, which gufo-image-service runs:
// it selects the provider and loads its runner.
#include <gufo/image_service.h>

#include <filesystem>
#include <memory>

#include "gufo/ext/registry.hpp"
#include "src/ext/image.hpp"
#include "src/serving/launch/serve_host/cpp/serve_host.hpp"

namespace gufo::server {

class ImageLaunch {
public:
  /// The arguments outlive the launch. `host` has the provider options, and
  /// `model` receives what the launch loads.
  ImageLaunch(const ext::Registry& registry, const std::filesystem::path& root,
              const ServeHost& host, std::shared_ptr<void>* model)
      : registry_(registry), root_(root), host_(host), model_(model) {}
  ImageLaunch(const ImageLaunch&) = delete;
  ImageLaunch& operator=(const ImageLaunch&) = delete;

  /// Valid while this object lives.
  [[nodiscard]] GufoImageHost host();

private:
  const ext::Registry& registry_;
  const std::filesystem::path& root_;
  const ServeHost& host_;
  std::shared_ptr<void>* model_;
  const ext::ImageProvider* provider_{nullptr};
};

}  // namespace gufo::server

#endif  // GUFO_SERVING_VISION_IMAGE_SERVE_LAUNCH_HPP_
