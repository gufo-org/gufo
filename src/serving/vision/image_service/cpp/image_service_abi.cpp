#include "src/serving/vision/image_service/cpp/image_service_abi.hpp"

#include <stdexcept>

namespace gufo::server {
namespace {

std::vector<GufoImageServiceLora> Loras(
    const std::vector<ext::ImageLora>& loras) {
  std::vector<GufoImageServiceLora> views;
  views.reserve(loras.size());
  for (const auto& lora : loras)
    views.push_back({ServeBytes(lora.name), lora.scale});
  return views;
}

}  // namespace

ImageAdaptersView::ImageAdaptersView(const ImageLoraOptions& loras,
                                     bool with_files)
    : defaults_(Loras(loras.defaults)) {
  // Reserved: the views point into these strings.
  texts_.reserve(2 * loras.files.size());
  files_.reserve(loras.files.size());
  for (const auto& [name, path] : loras.files) {
    GufoImageServiceAdapter adapter{.name = ServeBytes(name)};
    if (with_files) {
      adapter.file = ServeBytes(texts_.emplace_back(path.filename().string()));
      adapter.path = ServeBytes(texts_.emplace_back(path.generic_string()));
    }
    files_.push_back(adapter);
  }
  view_ = {files_.data(), files_.size(), defaults_.data(), defaults_.size()};
}

void CheckImageService(GufoImageServiceStatus status, const ServeSink& sink,
                       const core::ffi::CallbackFailure& failure) {
  failure.Rethrow();
  sink.failure.Rethrow();
  const auto reason = [&] {
    return sink.items.empty() ? std::string() : sink.items.front();
  };
  switch (status) {
    case GUFO_IMAGE_SERVICE_OK:
      return;
    case GUFO_IMAGE_SERVICE_INVALID:
      throw std::invalid_argument(reason());
    case GUFO_IMAGE_SERVICE_FAILED:
      throw std::runtime_error(reason());
    case GUFO_IMAGE_SERVICE_RAISED:
    case GUFO_IMAGE_SERVICE_INTERNAL:
      break;
  }
  throw std::logic_error("Rust image service failed internally");
}

}  // namespace gufo::server
