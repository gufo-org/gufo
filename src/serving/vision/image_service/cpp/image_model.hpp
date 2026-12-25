#ifndef GUFO_SERVING_VISION_IMAGE_MODEL_HPP_
#define GUFO_SERVING_VISION_IMAGE_MODEL_HPP_

// An image runner behind the calls of gufo/image_service.h, and how `gufo serve
// image` finds and creates it. The gufo-image-service crate beside this
// directory holds everything else: names, request bounds, adapters, one
// generation at a time, compositing, PNG coding and the log.
#include <gufo/image_service.h>

#include <cstdint>
#include <exception>
#include <filesystem>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>

#include "src/ext/image.hpp"
#include "src/serving/launch/serve_host/cpp/serve_bytes.hpp"

namespace gufo::ext {
class Registry;
}

namespace gufo::server {

/// Runs the body of a callback that returns a GufoImageStatus, and writes the
/// message of an exception.
template<class F>
int ImageStatus(GufoServeWriteFn write, void* write_ctx,
                const F& body) noexcept {
  const auto say = [&](std::string_view text) {
    const auto bytes = ServeBytes(text);
    write(write_ctx, bytes.data, bytes.len);
  };
  try {
    return static_cast<int>(body());
  } catch (const std::invalid_argument& e) {
    say(e.what());
    return GUFO_IMAGE_INVALID;
  } catch (const ext::ImageResourceError& e) {
    say(e.what());
    return GUFO_IMAGE_NO_GPU_MEMORY;
  } catch (const std::exception& e) {
    say(e.what());
    return GUFO_IMAGE_FAILED;
  } catch (...) {
    return GUFO_IMAGE_UNKNOWN;
  }
}

class ImageModel {
public:
  /// Throws `std::invalid_argument` without a runner.
  explicit ImageModel(std::shared_ptr<ext::ImageRunner> runner);
  ImageModel(const ImageModel&) = delete;
  ImageModel& operator=(const ImageModel&) = delete;

  /// Valid while this object lives.
  [[nodiscard]] GufoImageModel calls();

private:
  std::shared_ptr<ext::ImageRunner> runner_;
  /// Of the adapter registered last.
  ext::ImageLoraInfo adapter_;
};

/// Selects the image provider for a model directory: the provider whose probe
/// claims it, else the built-in Qwen-Image provider (historical default).
/// Explicit startup options are then validated against the selected provider:
/// options of another provider, a missing provider registration and `path`
/// values that do not exist throw `std::invalid_argument`. No weights load.
const ext::ImageProvider& SelectImageProvider(
    const ext::Registry& registry, const std::filesystem::path& root,
    const ext::ParsedOptions& options);

/// Creates the runner through the provider's factory, forwarding only the
/// validated options. Throws `std::runtime_error` when the factory fails or
/// the provider has no execution factory in this build.
std::shared_ptr<ext::ImageRunner> CreateImageRunner(
    const ext::ImageProvider& provider, const std::filesystem::path& root,
    const ext::ParsedOptions& options);

/// PNG, JPEG or WebP bytes to RGBA within the encoded-size and pixel limits;
/// throws `std::invalid_argument`.
ext::ImageBuffer DecodeImage(std::span<const std::uint8_t> bytes);

/// Writes a line of the service to the log.
void LogImage(GufoServeBytes line) noexcept;

}  // namespace gufo::server

#endif  // GUFO_SERVING_VISION_IMAGE_MODEL_HPP_
