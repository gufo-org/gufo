
#include <algorithm>
#include <cstdint>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/ext/image.hpp"
#include "src/formats/base64/cpp/base64.hpp"
#include "src/formats/image/image.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/serving/api/model_service_host.hpp"
#include "src/serving/vision/image_service/cpp/image_service.hpp"

/// A request while it is read and run, and the last image made for it.
struct GufoApiImage {
  gufo::ext::ImageRequest request;
  gufo::ext::ImageResult result;
};

namespace gufo::server {
namespace {

/// Runs the body of an image call and sorts its exceptions as the routes
/// answer them.
template<class F>
std::uint32_t Sorted(GufoHttpBytesSink error, void* out,
                     const F& body) noexcept {
  try {
    return body();
  } catch (const std::invalid_argument& e) {
    Pass(error, out, e.what());
    return GUFO_API_IMAGE_INVALID;
  } catch (const ext::ImageResourceError& e) {
    Pass(error, out, e.what());
    return GUFO_API_IMAGE_NO_GPU_MEMORY;
  } catch (const std::exception& e) {
    Pass(error, out, e.what());
  } catch (...) {
    return GUFO_API_IMAGE_UNKNOWN;
  }
  return GUFO_API_IMAGE_FAILED;
}

bool IsMask(std::int32_t source) {
  return source == GUFO_API_IMAGE_MASK_UPLOAD ||
         source == GUFO_API_IMAGE_MASK_INLINE;
}

/// An upload's bytes, or base64 or a data URL inline; URLs are never fetched.
/// Nullopt for inline text that is not base64.
std::optional<ext::ImageBuffer> Decode(std::int32_t source,
                                       GufoHttpSliceView bytes) {
  if (source == GUFO_API_IMAGE_UPLOAD || source == GUFO_API_IMAGE_MASK_UPLOAD)
    return DecodeImage(std::span(bytes.data, bytes.len));
  const auto text = Text(bytes);
  if (text.starts_with("data:"))
    return DecodeImage(core::ReadImageUrl(text));
  std::vector<std::uint8_t> decoded;
  if (core::DecodeBase64(text, {.max_decoded = core::kMaxEncodedImageBytes},
                         decoded) != core::Base64Status::kOk)
    return std::nullopt;
  return DecodeImage(decoded);
}

GufoApiPixels PixelsOf(ext::ImageBuffer& image) {
  return {image.width, image.height, image.rgba.data(), image.rgba.size()};
}

const float* ScaleOf(const std::vector<ext::ImageLora>& loras,
                     std::string_view name) {
  const auto found = std::ranges::find(loras, name, &ext::ImageLora::name);
  return found == loras.end() ? nullptr : &found->scale;
}

}  // namespace

GufoApiImageRunner ImageHost(const ImageService& service) {
  GufoApiImageRunner host{};
  host.service = service.service();
  // The callbacks take a pointer without const; they only read the service.
  host.context = const_cast<ImageService*>(&service);
  host.steps_default = service.steps_default();
  host.image_new = []() noexcept -> GufoApiImage* {
    return new (std::nothrow) GufoApiImage;
  };
  host.image_free = [](GufoApiImage* image) noexcept { delete image; };
  host.load = [](GufoApiImage* image, std::int32_t source,
                 GufoHttpSliceView bytes, GufoApiPixels* pixels,
                 GufoHttpBytesSink error, void* out) noexcept -> std::uint32_t {
    return Sorted(error, out, [&]() -> std::uint32_t {
      auto loaded = Decode(source, bytes);
      if (!loaded)
        return GUFO_API_IMAGE_NOT_BASE64;
      auto& request = image->request;
      if (IsMask(source)) {
        auto& mask = request.mask.emplace(
            ext::ImageMask{loaded->width, loaded->height, {}});
        mask.values.resize(loaded->rgba.size() / 4);
        if (!gufo_image_service_write_mask(
                {loaded->rgba.data(), loaded->rgba.size()},
                source == GUFO_API_IMAGE_MASK_UPLOAD, mask.values.data(),
                mask.values.size()))
          throw std::logic_error("Rust image service failed internally");
        *pixels = {mask.width, mask.height, mask.values.data(),
                   mask.values.size()};
      } else if (source == GUFO_API_IMAGE_UPLOAD) {
        *pixels = PixelsOf(request.images.emplace_back(std::move(*loaded)));
      } else {
        *pixels = PixelsOf(request.init_image.emplace(std::move(*loaded)));
      }
      return GUFO_API_IMAGE_OK;
    });
  };
  host.start_from_upload = [](GufoApiImage* image) noexcept -> bool {
    auto& [request, result] = *image;
    if (request.images.empty())
      return false;
    request.init_image = std::move(request.images.front());
    request.images.erase(request.images.begin());
    return true;
  };
  host.set = [](GufoApiImage* image, const GufoApiImageOptions* options,
                GufoHttpBytesSink error, void* out) noexcept -> std::uint32_t {
    return Sorted(error, out, [&]() -> std::uint32_t {
      auto& request = image->request;
      request.prompt = Text(options->prompt);
      request.negative_prompt = Text(options->negative_prompt);
      request.width = options->width;
      request.height = options->height;
      request.steps = options->steps;
      request.background =
          static_cast<ext::ImageBackground>(options->background);
      request.strength = options->strength;
      if (options->has_guidance)
        request.guidance_scale = options->guidance_scale;
      for (const auto& lora : std::span(options->loras, options->loras_len))
        request.loras.push_back(
            {.name = std::string(Text(lora.name)), .scale = lora.scale});
      return GUFO_API_IMAGE_OK;
    });
  };
  host.validate = [](void* context, const GufoApiImage* image,
                     GufoHttpBytesSink error,
                     void* out) noexcept -> std::uint32_t {
    return Sorted(error, out, [&]() -> std::uint32_t {
      static_cast<const ImageService*>(context)->runner().ValidateRequest(
          image->request);
      return GUFO_API_IMAGE_OK;
    });
  };
  host.run = [](void* context, GufoApiImage* image, std::uint64_t seed,
                GufoHttpSliceView prompt, GufoApiCancel cancel,
                GufoApiPixels* pixels, GufoApiImageMetrics* metrics,
                GufoHttpBytesSink error, void* out) noexcept -> std::uint32_t {
    return Sorted(error, out, [&]() -> std::uint32_t {
      auto& [request, result] = *image;
      request.seed = seed;
      std::string own;
      if (prompt.len != 0)
        own = std::exchange(request.prompt, std::string(Text(prompt)));
      auto& runner = static_cast<const ImageService*>(context)->runner();
      try {
        result = runner.Generate(request, Cancellation(cancel));
      } catch (const std::exception& e) {
        if (!runner.DeviceLost())
          throw;
        // The client learns of the loss alone, so the log keeps its cause. No
        // later request reaches the runner to log another.
        Logger::Error("image", "event=device_lost remedy=restart reason=" +
                                   std::string(e.what()));
        return GUFO_API_IMAGE_DEVICE_LOST;
      }
      if (prompt.len != 0)
        request.prompt = std::move(own);
      *pixels = PixelsOf(result.image);
      const auto& made = result.metrics;
      *metrics = {.prompt_ms = made.prompt_ms,
                  .denoise_ms = made.denoise_ms,
                  .vae_ms = made.vae_ms,
                  .total_ms = made.total_ms,
                  .lora_ms = made.lora_ms,
                  .resident_weight_bytes = made.resident_weight_bytes,
                  .steps = made.steps,
                  .has_guidance = made.guidance_scale.has_value(),
                  .guidance_scale = made.guidance_scale.value_or(0)};
      return GUFO_API_IMAGE_OK;
    });
  };
  host.lost = [](void* context) noexcept {
    try {
      return static_cast<const ImageService*>(context)->runner().DeviceLost();
    } catch (...) {
      return false;
    }
  };
  host.adapters = [](void* context, GufoApiImageAdapterFn adapter,
                     GufoHttpBytesSink error, void* out) noexcept -> int {
    const auto& images = *static_cast<const ImageService*>(context);
    return Ask(error, out, [&] {
      const auto active = images.ActiveLoras();
      for (const auto& [name, path] : images.loras().files) {
        const auto& info = images.lora_info(name);
        const GufoApiImageAdapter entry{
            .name = Slice(name),
            .format = Slice(info.format),
            .targets = info.targets,
            .min_rank = info.min_rank,
            .max_rank = info.max_rank,
            .default_scale = ScaleOf(images.loras().defaults, name),
            .active_scale = ScaleOf(active, name)};
        adapter(out, &entry);
      }
      return true;
    });
  };
  return host;
}

}  // namespace gufo::server
