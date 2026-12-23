#include "src/serving/vision/image_service/cpp/image_service_abi.hpp"

#include <cstdint>
#include <stdexcept>

#include "src/formats/image/image.hpp"

namespace gufo::server {
namespace {

static_assert(GUFO_IMAGE_SERVICE_MAX_PIXELS == core::kMaxImagePixels);

GufoImageServicePixels Pixels(int width, int height,
                              const std::vector<std::uint8_t>& bytes) {
  return {width, height, {bytes.data(), bytes.size()}};
}

std::vector<GufoImageServiceLora> Loras(
    const std::vector<ext::ImageLora>& loras) {
  std::vector<GufoImageServiceLora> views;
  views.reserve(loras.size());
  for (const auto& lora : loras)
    views.push_back({ServeBytes(lora.name), lora.scale});
  return views;
}

GufoImageServiceBackground Background(ext::ImageBackground background) {
  switch (background) {
    case ext::ImageBackground::kAuto:
      return GUFO_IMAGE_SERVICE_AUTO;
    case ext::ImageBackground::kOpaque:
      return GUFO_IMAGE_SERVICE_OPAQUE;
    case ext::ImageBackground::kTransparent:
      return GUFO_IMAGE_SERVICE_TRANSPARENT;
  }
  throw std::logic_error("unknown image background");
}

}  // namespace

ImageRequestView::ImageRequestView(const ext::ImageRequest& request)
    : prompt_(request.prompt), loras_(Loras(request.loras)) {
  images_.reserve(request.images.size());
  for (const auto& image : request.images)
    images_.push_back(Pixels(image.width, image.height, image.rgba));
  if (const auto& image = request.init_image)
    init_image_ = Pixels(image->width, image->height, image->rgba);
  if (const auto& mask = request.mask)
    mask_ = Pixels(mask->width, mask->height, mask->values);
  view_ = {
      .prompt = ServeBytes(prompt_),
      .negative_prompt = ServeBytes(request.negative_prompt),
      .width = request.width,
      .height = request.height,
      .steps = request.steps,
      .seed = request.seed,
      .background = Background(request.background),
      .strength = request.strength,
      .has_guidance_scale = request.guidance_scale.has_value(),
      .guidance_scale = request.guidance_scale.value_or(0),
      .images = images_.data(),
      .image_count = images_.size(),
      .init_image = request.init_image ? &init_image_ : nullptr,
      .mask = request.mask ? &mask_ : nullptr,
      .loras = loras_.data(),
      .lora_count = loras_.size(),
  };
}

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
