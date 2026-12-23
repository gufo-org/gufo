#ifndef GUFO_SERVING_VISION_IMAGE_SERVICE_ABI_HPP_
#define GUFO_SERVING_VISION_IMAGE_SERVICE_ABI_HPP_

// Requests and adapters as they cross include/gufo/image_service.h. Each view
// borrows what it was built from.
#include <gufo/image_service.h>

#include <string>
#include <vector>

#include "src/ext/image.hpp"
#include "src/platform/ffi/cpp/rust_callback.hpp"
#include "src/serving/launch/serve_host/cpp/serve_bytes.hpp"
#include "src/serving/vision/image_service/cpp/image_service.hpp"

namespace gufo::server {

/// An `ext::ImageRequest`, without a copy of its pixels.
class ImageRequestView {
public:
  explicit ImageRequestView(const ext::ImageRequest& request);
  ImageRequestView(const ImageRequestView&) = delete;
  ImageRequestView& operator=(const ImageRequestView&) = delete;

  [[nodiscard]] const GufoImageServiceRequest* get() const { return &view_; }

private:
  // Its own: a job lends its runner the request with another prompt while Rust
  // still reads this one.
  std::string prompt_;
  std::vector<GufoImageServicePixels> images_;
  GufoImageServicePixels init_image_{};
  GufoImageServicePixels mask_{};
  std::vector<GufoImageServiceLora> loras_;
  GufoImageServiceRequest view_{};
};

/// The adapters of a server.
class ImageAdaptersView {
public:
  /// `with_files` is false for a check of the names, which reads no path.
  ImageAdaptersView(const ImageLoraOptions& loras, bool with_files);
  ImageAdaptersView(const ImageAdaptersView&) = delete;
  ImageAdaptersView& operator=(const ImageAdaptersView&) = delete;

  [[nodiscard]] const GufoImageServiceAdapters& get() const { return view_; }

private:
  std::vector<std::string> texts_;
  std::vector<GufoImageServiceAdapter> files_;
  std::vector<GufoImageServiceLora> defaults_;
  GufoImageServiceAdapters view_{};
};

/// Rethrows a callback's exception, or throws what `status` stands for with
/// the reason in `sink`.
void CheckImageService(GufoImageServiceStatus status, const ServeSink& sink,
                       const core::ffi::CallbackFailure& failure = {});

}  // namespace gufo::server

#endif  // GUFO_SERVING_VISION_IMAGE_SERVICE_ABI_HPP_
