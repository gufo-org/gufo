#include "src/serving/vision/image_service/cpp/image_model.hpp"

#include <algorithm>
#include <atomic>
#include <memory>
#include <new>
#include <optional>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "gufo/ext/registry.hpp"
#include "src/formats/base64/cpp/base64.hpp"
#include "src/formats/image/image.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/serving/launch/serve_host/cpp/held_check.hpp"

/// A request while it is read and run, and the last image made for it.
struct GufoImage {
  gufo::ext::ImageRequest request;
  gufo::ext::ImageResult result;
};

namespace gufo::server {
namespace {

/// An upload's bytes, or base64 or a data URL inline; URLs are never fetched.
/// Nullopt for inline text that is not base64.
std::optional<ext::ImageBuffer> Decode(std::int32_t source,
                                       GufoServeBytes bytes) {
  if (source == GUFO_IMAGE_UPLOAD || source == GUFO_IMAGE_MASK_UPLOAD)
    return DecodeImage(std::span(bytes.data, bytes.len));
  const auto text = ServeText(bytes);
  if (text.starts_with("data:"))
    return DecodeImage(core::ReadImageUrl(text));
  std::vector<std::uint8_t> decoded;
  if (core::DecodeBase64(text, {.max_decoded = core::kMaxEncodedImageBytes},
                         decoded) != core::Base64Status::kOk)
    return std::nullopt;
  return DecodeImage(decoded);
}

GufoImagePixels PixelsOf(ext::ImageBuffer& image) {
  return {image.width, image.height, image.rgba.data(), image.rgba.size()};
}

GufoImageStatus Load(ext::ImageRequest& request, std::int32_t source,
                     GufoServeBytes bytes, GufoImagePixels* pixels) {
  auto loaded = Decode(source, bytes);
  if (!loaded)
    return GUFO_IMAGE_NOT_BASE64;
  if (source == GUFO_IMAGE_MASK_UPLOAD || source == GUFO_IMAGE_MASK_INLINE) {
    auto& mask =
        request.mask.emplace(ext::ImageMask{loaded->width, loaded->height, {}});
    mask.values.resize(loaded->rgba.size() / 4);
    if (!gufo_image_service_write_mask(
            {loaded->rgba.data(), loaded->rgba.size()},
            source == GUFO_IMAGE_MASK_UPLOAD, mask.values.data(),
            mask.values.size()))
      throw std::logic_error("Rust image service failed internally");
    *pixels = {mask.width, mask.height, mask.values.data(), mask.values.size()};
  } else if (source == GUFO_IMAGE_UPLOAD) {
    *pixels = PixelsOf(request.images.emplace_back(std::move(*loaded)));
  } else {
    *pixels = PixelsOf(request.init_image.emplace(std::move(*loaded)));
  }
  return GUFO_IMAGE_OK;
}

void Fill(ext::ImageRequest& request, const GufoImageOptions& options) {
  if (options.start_from_upload) {
    // Moves keep the pixels in place, where the service still reads them.
    request.init_image = std::move(request.images.at(0));
    request.images.erase(request.images.begin());
  }
  request.prompt = ServeText(options.prompt);
  request.negative_prompt = ServeText(options.negative_prompt);
  request.width = options.width;
  request.height = options.height;
  request.steps = options.steps;
  request.background = static_cast<ext::ImageBackground>(options.background);
  request.strength = options.strength;
  if (options.has_guidance)
    request.guidance_scale = options.guidance_scale;
  if (options.loras_len == 0)
    return;
  for (const auto& lora : std::span(options.loras, options.loras_len))
    request.loras.push_back(
        {.name = std::string(ServeText(lora.name)), .scale = lora.scale});
}

GufoImageStatus Run(ext::ImageRunner& runner, GufoImage& image,
                    std::uint64_t seed, std::string_view prompt,
                    GufoImageCancel cancel, GufoImagePixels* pixels,
                    GufoImageMetrics* metrics) {
  auto& [request, result] = image;
  request.seed = seed;
  std::string own;
  if (!prompt.empty())
    own = std::exchange(request.prompt, std::string(prompt));
  // Shared, as the runner may keep a copy of the check.
  const auto left = std::make_shared<std::atomic<bool>>(false);
  ext::CancellationCheck check = HeldCheck(cancel);
  if (check)
    check = [left, held = std::move(check)] {
      if (!held())
        return false;
      *left = true;
      return true;
    };
  try {
    result = runner.Generate(request, check);
  } catch (const std::exception& e) {
    if (!runner.DeviceLost()) {
      // What a runner throws once it saw the client leave is its way to stop.
      if (*left)
        return GUFO_IMAGE_CANCELLED;
      throw;
    }
    // The client learns of the loss alone, so the log keeps its cause. No
    // later request reaches the runner to log another.
    Logger::Error("image", "event=device_lost remedy=restart reason=" +
                               std::string(e.what()));
    return GUFO_IMAGE_DEVICE_LOST;
  }
  if (!prompt.empty())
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
  return GUFO_IMAGE_OK;
}

}  // namespace

ext::ImageBuffer DecodeImage(std::span<const std::uint8_t> bytes) {
  if (bytes.size() > core::kMaxEncodedImageBytes || bytes.size() < 8)
    throw std::invalid_argument("invalid or oversized input image");
  auto image = core::DecodeImageRgba(bytes);
  return {static_cast<int>(image.width), static_cast<int>(image.height),
          std::move(image.rgba)};
}

const ext::ImageProvider& SelectImageProvider(
    const ext::Registry& registry, const std::filesystem::path& root,
    const ext::ParsedOptions& options) {
  const auto* provider = ext::ProbeImageProvider(root.string());
  if (!provider) {
    provider = ext::FindImageProvider("qwen-image-21");
  }
  if (!provider) {
    provider = ext::FindImageProvider("qwen-image-2.1");
  }
  if (!provider) {
    throw std::runtime_error("extension 'qwen_image_21' is not registered");
  }
  if (options.empty())
    return *provider;
  // Explicit options must belong to the provider that claims the model; the
  // parser accepted the union of every available provider's declarations.
  const auto& info = registry.Provider(provider->id);
  ext::ValidateSelectedOptions(registry, ext::kImageServeCommand, info,
                               options);
  for (const auto& [name, value] : options) {
    const auto spec =
        std::ranges::find_if(info.options, [&](const ext::OptionSpec& option) {
          return option.name == name &&
                 ext::OptionApplies(option, ext::kImageServeCommand);
        });
    if (spec == info.options.end() || spec->type != ext::OptionType::kPath)
      continue;
    const auto& path = std::get<std::string>(value);
    std::error_code error;
    if (path.empty() || !std::filesystem::exists(path, error))
      throw std::invalid_argument(name + " does not exist: " + path);
  }
  return *provider;
}

std::shared_ptr<ext::ImageRunner> CreateImageRunner(
    const ext::ImageProvider& provider, const std::filesystem::path& root,
    const ext::ParsedOptions& options) {
  std::string error;
  std::unique_ptr<ext::ImageRunner> runner;
  if (provider.create_with_options) {
    runner = provider.create_with_options(
        {.model_root = root.string(), .options = options}, &error);
  } else if (!options.empty()) {
    throw std::runtime_error("image provider " + provider.id +
                             " declares startup options but has no "
                             "options-aware factory");
  } else if (provider.create) {
    runner = provider.create(root.string(), &error);
  } else {
    throw std::runtime_error("image provider " + provider.id +
                             " cannot run in this build");
  }
  if (!runner) {
    throw std::runtime_error("failed to create runner for " + root.string() +
                             (error.empty() ? "" : ": " + error));
  }
  return runner;
}

ImageModel::ImageModel(std::shared_ptr<ext::ImageRunner> runner)
    : runner_(std::move(runner)) {
  if (runner_ == nullptr)
    throw std::invalid_argument("image service requires a runner");
}

GufoImageModel ImageModel::calls() {
  const auto can = runner_->Capabilities();
  const auto declared = can.value_or(ext::ImageCapabilities{});
  return {
      .context = this,
      .declared = can.has_value(),
      .edits = declared.edits,
      .transparent_background = declared.transparent_background,
      .guidance = declared.guidance,
      .image_to_image = declared.image_to_image,
      .inpainting = declared.inpainting,
      .add_adapter = [](void* context, const GufoImageAdapter* adapter,
                        GufoImageAdapterInfo* info, GufoServeWriteFn write,
                        void* write_ctx) noexcept -> int {
        auto& self = *static_cast<ImageModel*>(context);
        const int status = ImageStatus(write, write_ctx, [&] {
          const std::string name(ServeText(adapter->name));
          self.adapter_ =
              self.runner_->AddLora(name, ServePathOf(adapter->path).string());
          if (adapter->sigmas_len != 0) {
            const std::span sigmas(adapter->sigmas, adapter->sigmas_len);
            self.runner_->SetLoraSchedule(
                name, {.sigmas = {sigmas.begin(), sigmas.end()},
                       .shift = adapter->shift});
          }
          *info = {ServeBytes(self.adapter_.format), self.adapter_.targets,
                   self.adapter_.min_rank, self.adapter_.max_rank};
          return GUFO_IMAGE_OK;
        });
        // No service starts now: the weights go before the error is reported.
        if (status != GUFO_IMAGE_OK)
          self.runner_.reset();
        return status;
      },
      .active_loras = [](void* context, GufoImageLoraFn lora, void* out,
                         GufoServeWriteFn write,
                         void* write_ctx) noexcept -> int {
        return ImageStatus(write, write_ctx, [&] {
          for (const auto& [name, scale] :
               static_cast<ImageModel*>(context)->runner_->ActiveLoras()) {
            const GufoImageLora active{ServeBytes(name), scale};
            lora(out, &active);
          }
          return GUFO_IMAGE_OK;
        });
      },
      .lost = [](void* context) noexcept -> bool {
        try {
          return static_cast<ImageModel*>(context)->runner_->DeviceLost();
        } catch (...) {
          return false;
        }
      },
      .image_new = []() noexcept -> GufoImage* {
        return new (std::nothrow) GufoImage;
      },
      .image_free = [](GufoImage* image) noexcept { delete image; },
      .load = [](GufoImage* image, std::int32_t source, GufoServeBytes bytes,
                 GufoImagePixels* pixels, GufoServeWriteFn write,
                 void* write_ctx) noexcept -> int {
        return ImageStatus(write, write_ctx, [&] {
          return Load(image->request, source, bytes, pixels);
        });
      },
      .prepare = [](void* context, GufoImage* image,
                    const GufoImageOptions* options, GufoServeWriteFn write,
                    void* write_ctx) noexcept -> int {
        return ImageStatus(write, write_ctx, [&] {
          Fill(image->request, *options);
          static_cast<ImageModel*>(context)->runner_->ValidateRequest(
              image->request);
          return GUFO_IMAGE_OK;
        });
      },
      .run = [](void* context, GufoImage* image, std::uint64_t seed,
                GufoServeBytes prompt, GufoImageCancel cancel,
                GufoImagePixels* pixels, GufoImageMetrics* metrics,
                GufoServeWriteFn write, void* write_ctx) noexcept -> int {
        return ImageStatus(write, write_ctx, [&] {
          return Run(*static_cast<ImageModel*>(context)->runner_, *image, seed,
                     ServeText(prompt), cancel, pixels, metrics);
        });
      },
  };
}

void LogImage(GufoServeBytes line) noexcept {
  try {
    Logger::Info("image", ServeText(line));
  } catch (...) {
  }
}

}  // namespace gufo::server
