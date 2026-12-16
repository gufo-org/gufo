#include "src/serving/vision/image_service.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <variant>

#include "gufo/ext/registry.hpp"
#include "src/ext/image.hpp"
#include "src/formats/base64/cpp/base64.hpp"
#include "src/formats/image/image.hpp"
#include "src/platform/ffi/cpp/rust_callback.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/serving/api/api_routes.hpp"

namespace gufo::server {
namespace {

template<typename T>
std::string Shortest(T value) {
  char text[32];
  return {text, std::to_chars(text, text + sizeof(text), value).ptr};
}

void CheckImage(const ext::ImageBuffer& image) {
  if (image.width <= 0 || image.height <= 0 ||
      static_cast<std::uint64_t>(image.width) * image.height >
          core::kMaxImagePixels ||
      image.rgba.size() !=
          static_cast<std::size_t>(image.width) * image.height * 4)
    throw std::invalid_argument("invalid RGBA image dimensions");
}

std::string LoraList(const std::vector<ext::ImageLora>& loras) {
  std::ostringstream list;
  for (const auto& lora : loras)
    if (lora.scale != 0)
      list << (list.tellp() > 0 ? "," : "") << lora.name << ':' << lora.scale;
  return list.tellp() > 0 ? list.str() : "none";
}

}  // namespace

ext::ImageBuffer DecodeImage(std::span<const std::uint8_t> bytes) {
  if (bytes.size() > core::kMaxEncodedImageBytes || bytes.size() < 8)
    throw std::invalid_argument("invalid or oversized input image");
  auto image = core::DecodeImageRgba(bytes);
  return {static_cast<int>(image.width), static_cast<int>(image.height),
          std::move(image.rgba)};
}

std::vector<std::uint8_t> EncodePng(const ext::ImageBuffer& image) {
  CheckImage(image);
  return core::EncodePngRgba(static_cast<std::uint32_t>(image.width),
                             static_cast<std::uint32_t>(image.height),
                             image.rgba);
}

void ValidateImageRequest(const ext::ImageRequest& request) {
  if (request.prompt.size() > (64U << 10U))
    throw std::invalid_argument("image prompt exceeds 64 KiB");
  // 4.5 MiP admits every Qwen-Image-2.1 recommended size; the largest,
  // 2400 x 1792, is 4.1 MiP (#1324).
  if (request.width < 32 || request.height < 32 || request.width % 32 ||
      request.height % 32 || request.width > 4096 || request.height > 4096 ||
      static_cast<std::uint64_t>(request.width) * request.height > 4718592)
    throw std::invalid_argument(
        "image size must be multiples of 32, at most 4096 per side and "
        "4.5 megapixels");
  if (request.steps != 0 && (request.steps < 2 || request.steps > 100))
    throw std::invalid_argument("image steps must be between 2 and 100");
  if (request.images.size() > 10)
    throw std::invalid_argument(
        "image edits accept at most 10 reference images");
  std::size_t pixels = 0;
  for (const auto& image : request.images) {
    CheckImage(image);
    pixels += static_cast<std::size_t>(image.width) * image.height;
  }
  if (pixels > core::kMaxImagePixels)
    throw std::invalid_argument(
        "reference images exceed 32 megapixels combined");
  if (request.negative_prompt.size() > (64U << 10U))
    throw std::invalid_argument("negative_prompt exceeds 64 KiB");
  if (request.guidance_scale &&
      !(*request.guidance_scale >= 0 && *request.guidance_scale <= 100))
    throw std::invalid_argument("guidance_scale must be from 0 to 100");
  if (!(request.strength >= 0.01 && request.strength <= 1))
    throw std::invalid_argument("strength must be from 0.01 to 1");
  if (request.strength < 1 && !request.init_image)
    throw std::invalid_argument("strength below 1 requires an input image");
  if (request.init_image)
    CheckImage(*request.init_image);
  if (request.mask) {
    const auto& mask = *request.mask;
    if (!request.init_image)
      throw std::invalid_argument("mask requires a start image");
    if (mask.width != request.init_image->width ||
        mask.height != request.init_image->height ||
        mask.values.size() != static_cast<std::size_t>(mask.width) *
                                  static_cast<std::size_t>(mask.height))
      throw std::invalid_argument(
          "mask must have the start image's size (" +
          std::to_string(request.init_image->width) + 'x' +
          std::to_string(request.init_image->height) + ')');
    if (std::ranges::all_of(mask.values,
                            [](std::uint8_t value) { return value == 0; }))
      throw std::invalid_argument(
          "mask selects no pixels to repaint (transparent pixels on "
          "/v1/images/edits; white pixels on img2img, black with "
          "inpainting_mask_invert)");
  }
  if (request.loras.size() > 16)
    throw std::invalid_argument("image requests apply at most 16 LoRAs");
  for (std::size_t i = 0; i < request.loras.size(); ++i) {
    const auto& lora = request.loras[i];
    if (lora.name.empty())
      throw std::invalid_argument("LoRA name must not be empty");
    for (std::size_t j = 0; j < i; ++j)
      if (request.loras[j].name == lora.name)
        throw std::invalid_argument("duplicate LoRA " + lora.name);
    if (!std::isfinite(lora.scale) || std::abs(lora.scale) > 10)
      throw std::invalid_argument(
          "LoRA scale must be finite and at most 10 in magnitude");
  }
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

ImageService::ImageService(std::shared_ptr<ext::ImageRunner> runner,
                           std::string model_id,
                           std::vector<std::string> model_aliases,
                           ImageLoraOptions loras, int steps_default)
    : model_id_(std::move(model_id)),
      model_aliases_(std::move(model_aliases)),
      loras_(std::move(loras)),
      steps_default_(steps_default),
      model_(std::move(runner)) {
  if (model_id_.empty())
    throw std::invalid_argument("image model ID must not be empty");
  if (!model_)
    throw std::invalid_argument("image service requires a runner");
  capabilities_ = model_->Capabilities();
  ValidateLoraOptions(loras_);
  for (const auto& [name, path] : loras_.files) {
    const auto& info = lora_info_[name] = model_->AddLora(name, path.string());
    Logger::Info("image", "event=lora_registered name=" + name +
                              " file=" + path.filename().string() +
                              " format=" + info.format +
                              " targets=" + std::to_string(info.targets) +
                              " rank=" + std::to_string(info.min_rank) + '-' +
                              std::to_string(info.max_rank));
  }
}

ImageService::~ImageService() = default;

void ValidateLoraOptions(const ImageLoraOptions& loras) {
  std::set<std::string_view> names;
  for (const auto& [name, path] : loras.files) {
    (void)path;
    if (name.empty() || name.size() > 64 ||
        name.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrs"
                               "tuvwxyz0123456789._-") != std::string::npos)
      throw std::invalid_argument("LoRA name '" + name +
                                  "' must be 1-64 of [A-Za-z0-9._-]");
    if (!names.insert(name).second)
      throw std::invalid_argument("duplicate --lora name '" + name + "'");
  }
  for (const auto& lora : loras.defaults)
    if (!names.contains(lora.name))
      throw std::invalid_argument("--lora-default names unknown adapter '" +
                                  lora.name + "'");
  ext::ImageRequest defaults;
  defaults.loras = loras.defaults;
  ValidateImageRequest(defaults);
}

std::vector<ImageLoraListing> ImageService::LoraListings() const {
  std::map<std::string, int> shared;
  for (const auto& [name, path] : loras_.files)
    ++shared[path.filename().string()];
  std::vector<ImageLoraListing> listings;
  for (const auto& [name, path] : loras_.files) {
    const auto file = path.filename().string();
    if (shared[file] == 1)
      listings.push_back({file, file});
    else
      listings.push_back({name + '/' + file, path.generic_string()});
  }
  return listings;
}

void ImageService::Validate(const Request& request) const {
  if (!request.images.empty() && !capabilities().edits)
    throw std::invalid_argument("model " + model_id_ +
                                " does not support image edits");
  if ((!request.negative_prompt.empty() ||
       request.guidance_scale.value_or(1) > 1) &&
      !capabilities().guidance)
    throw std::invalid_argument(
        "model " + model_id_ +
        " does not support negative_prompt or guidance_scale");
  if (request.strength < 1 && !capabilities().image_to_image)
    throw std::invalid_argument("model " + model_id_ +
                                " does not support image to image (strength)");
  if (request.mask && !capabilities().inpainting)
    throw std::invalid_argument("model " + model_id_ +
                                " does not support inpainting (mask)");
  if (request.background == ext::ImageBackground::kTransparent &&
      !capabilities().transparent_background)
    throw std::invalid_argument(
        "model " + model_id_ +
        " does not support transparent backgrounds; use background auto or "
        "opaque");
  model_->ValidateRequest(request);
}

bool ImageService::HasLora(std::string_view name) const {
  return lora_info_.contains(name);
}

const ext::ImageLoraInfo& ImageService::lora_info(std::string_view name) const {
  return lora_info_.find(name)->second;
}

std::vector<ext::ImageLora> ImageService::ActiveLoras() const {
  return model_->ActiveLoras();
}

ImageService::Result ImageService::Generate(
    const Request& request, const CancellationCheck& cancelled) {
  pending_.fetch_add(1, std::memory_order_relaxed);
  const std::unique_ptr<std::atomic<int>, void (*)(std::atomic<int>*)> done(
      &pending_, [](std::atomic<int>* pending) {
        pending->fetch_sub(1, std::memory_order_relaxed);
      });
  std::unique_lock<std::timed_mutex> lock(gate_, std::defer_lock);
  while (!lock.try_lock_for(std::chrono::milliseconds(20)))
    if (cancelled && cancelled())
      throw std::runtime_error("image request cancelled");
  if (cancelled && cancelled())
    throw std::runtime_error("image request cancelled");
  if (!capabilities_ &&
      request.background == ext::ImageBackground::kTransparent) {
    auto legacy = request;
    legacy.prompt =
        "This is an RGBA image with transparency. " + request.prompt +
        " The image has alpha channel and the background is transparent.";
    return model_->Generate(legacy, cancelled);
  }
  return model_->Generate(request, cancelled);
}

std::uint64_t RandomImageSeed() {
  std::random_device entropy;
  return ((static_cast<std::uint64_t>(entropy()) << 21) ^ entropy()) &
         kMaxImageSeed;
}

std::vector<GeneratedImage> GenerateImages(
    ImageService& service, ext::ImageRequest request, std::size_t count,
    std::string_view request_id, std::string_view mode,
    const ext::CancellationCheck& cancelled) {
  std::vector<GeneratedImage> images;
  images.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    auto result = service.Generate(request, cancelled);
    if (request.background == ext::ImageBackground::kOpaque) {
      for (std::size_t p = 0; p < result.image.rgba.size(); p += 4) {
        const int a = result.image.rgba[p + 3];
        for (int c = 0; c < 3; ++c)
          result.image.rgba[p + c] = static_cast<std::uint8_t>(
              (result.image.rgba[p + c] * a + 255 * (255 - a) + 127) / 255);
        result.image.rgba[p + 3] = 255;
      }
    }
    images.push_back({.png = EncodePng(result.image),
                      .seed = request.seed,
                      .metrics = result.metrics});
    std::ostringstream details;
    details << "request=" << request_id << " event=generated mode=" << mode
            << " seed=" << request.seed << " size=" << request.width << 'x'
            << request.height << " references=" << request.images.size()
            << " steps=" << result.metrics.steps;
    if (request.init_image)
      details << " init_image=" << request.init_image->width << 'x'
              << request.init_image->height << " strength=" << request.strength;
    if (request.mask)
      details << " mask=1";
    if (const auto scale = request.guidance_scale
                               ? request.guidance_scale
                               : result.metrics.guidance_scale)
      details << " guidance_scale=" << Shortest(*scale);
    if (!service.loras().files.empty())
      details << " loras=" << LoraList(request.loras)
              << " lora_ms=" << result.metrics.lora_ms;
    details << " prompt_ms=" << result.metrics.prompt_ms
            << " denoise_ms=" << result.metrics.denoise_ms
            << " vae_ms=" << result.metrics.vae_ms
            << " total_ms=" << result.metrics.total_ms
            << " resident_weight_mib="
            << result.metrics.resident_weight_bytes / (1024 * 1024);
    Logger::Info("image", details.str());
    request.seed = (request.seed + 1) & kMaxImageSeed;
  }
  return images;
}

namespace {

/// What the Rust image request decoder asks and reports.
struct ImageDecoder {
  const ImageService& service;
  ext::ImageRequest request{};
  std::vector<GufoImageLora> loras{};
  std::optional<ImageRequestRejection> rejection{};
  core::ffi::CallbackFailure failure{};
};

std::string_view View(const std::uint8_t* data, std::size_t len) {
  return len == 0 ? std::string_view()
                  : std::string_view(reinterpret_cast<const char*>(data), len);
}

GufoImageText Borrow(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

/// An upload's bytes, or base64 or a data URL inline; URLs are never fetched.
/// Nullopt for inline text that is not base64.
std::optional<ext::ImageBuffer> LoadImage(std::int32_t source,
                                          std::span<const std::uint8_t> bytes) {
  if (source == GUFO_IMAGE_UPLOAD || source == GUFO_IMAGE_MASK_UPLOAD)
    return DecodeImage(bytes);
  const auto text = View(bytes.data(), bytes.size());
  if (text.starts_with("data:"))
    return DecodeImage(core::ReadImageUrl(text));
  std::vector<std::uint8_t> decoded;
  if (core::DecodeBase64(text, {.max_decoded = core::kMaxEncodedImageBytes},
                         decoded) != core::Base64Status::kOk)
    return std::nullopt;
  return DecodeImage(decoded);
}

/// OpenAI edit masks repaint transparent pixels; A1111 masks repaint white
/// ones, by Pillow's integer luma (mode "L").
ext::ImageMask ToMask(const ext::ImageBuffer& image, bool alpha) {
  ext::ImageMask mask{image.width, image.height, {}};
  mask.values.resize(image.rgba.size() / 4);
  for (std::size_t i = 0; i < mask.values.size(); ++i) {
    const auto* pixel = &image.rgba[i * 4];
    mask.values[i] =
        static_cast<std::uint8_t>(alpha ? 255 - pixel[3]
                                        : (pixel[0] * 19595 + pixel[1] * 38470 +
                                           pixel[2] * 7471 + 0x8000) >>
                                              16);
  }
  return mask;
}

constexpr GufoImageHost kImageHost{
    .serves_model = [](void* context, const std::uint8_t* name,
                       std::size_t len) noexcept -> int {
      return core::ffi::Call<ImageDecoder>(
          context, -1, [&](ImageDecoder& decoder) {
            return decoder.service.serves_model(View(name, len)) ? 1 : 0;
          });
    },
    .load_image = [](void* context, std::int32_t source,
                     const std::uint8_t* bytes, std::size_t len,
                     std::int32_t* width,
                     std::int32_t* height) noexcept -> int {
      return core::ffi::Call<ImageDecoder>(
          context, -1, [&](ImageDecoder& decoder) {
            auto image = LoadImage(source, std::span(bytes, len));
            if (!image)
              return 1;
            *width = image->width;
            *height = image->height;
            if (source == GUFO_IMAGE_MASK_UPLOAD ||
                source == GUFO_IMAGE_MASK_INLINE)
              decoder.request.mask =
                  ToMask(*image, source == GUFO_IMAGE_MASK_UPLOAD);
            else if (source == GUFO_IMAGE_UPLOAD)
              decoder.request.images.push_back(std::move(*image));
            else
              decoder.request.init_image = std::move(image);
            return 0;
          });
    },
    .accept = [](void* context,
                 const GufoImageAccepted* accepted) noexcept -> int {
      return core::ffi::Call<ImageDecoder>(
          context, -1, [&](ImageDecoder& decoder) {
            const auto text = [](GufoImageText value) {
              return std::string(View(value.data, value.len));
            };
            decoder.request.prompt = text(accepted->prompt);
            decoder.request.negative_prompt = text(accepted->negative_prompt);
            if (accepted->lora_count != 0)
              decoder.loras.assign(accepted->loras,
                                   accepted->loras + accepted->lora_count);
            return 0;
          });
    },
    .reject =
        [](void* context, std::int32_t status, const std::uint8_t* message,
           std::size_t len) noexcept {
          core::ffi::Call<ImageDecoder>(context, [&](ImageDecoder& decoder) {
            if (status != 400 && status != 404)
              throw std::logic_error(
                  "image decoder rejected with a status it does not answer");
            decoder.rejection = {status, std::string(View(message, len))};
          });
        },
};

}  // namespace

std::variant<DecodedImageRequest, ImageRequestRejection> DecodeImageRequest(
    GufoImageApi api, const HttpRequest& request, const ImageService& service) {
  // sdapi selects adapters by listing path, OpenAI by name.
  const auto& files = service.loras().files;
  const bool sdapi =
      api == GUFO_IMAGE_API_TXT2IMG || api == GUFO_IMAGE_API_IMG2IMG;
  const auto listings =
      sdapi ? service.LoraListings() : std::vector<ImageLoraListing>{};
  std::vector<GufoImageText> names, paths;
  names.reserve(files.size());
  for (const auto& [name, path] : files)
    names.push_back(Borrow(name));
  for (const auto& listing : listings)
    paths.push_back(Borrow(listing.path));
  const std::string content_type = request.header("content-type");
  const GufoImageRequest input{
      .api = static_cast<std::int32_t>(api),
      .content_type = Borrow(content_type),
      .body = Borrow(request.body),
      .loras = {
          .names = names.data(), .paths = paths.data(), .count = names.size()}};
  // The request defaults go in; the decoded values come out.
  ImageDecoder decoder{.service = service};
  GufoImageOptions options{};
  options.width = decoder.request.width;
  options.height = decoder.request.height;
  options.strength = decoder.request.strength;
  const auto status =
      gufo_image_decode(&input, &options, &kImageHost, &decoder);
  decoder.failure.Rethrow();
  switch (status) {
    case GUFO_IMAGE_ACCEPTED:
      break;
    case GUFO_IMAGE_REJECTED:
      if (decoder.rejection)
        return std::move(*decoder.rejection);
      throw std::logic_error("image decoder rejected without a reason");
    case GUFO_IMAGE_NO_MEMORY:
      throw std::bad_alloc();
    case GUFO_IMAGE_MULTIPART_INTERNAL:
      throw std::runtime_error("Rust multipart parser failed internally");
    case GUFO_IMAGE_STOPPED:
    case GUFO_IMAGE_INTERNAL:
      throw std::logic_error("image request decoder failed");
  }
  auto& generation = decoder.request;
  generation.width = options.width;
  generation.height = options.height;
  generation.steps =
      options.steps != 0 ? options.steps : service.steps_default();
  generation.strength = options.strength;
  if (options.has_guidance)
    generation.guidance_scale = static_cast<float>(options.guidance_scale);
  generation.seed = options.random_seed ? RandomImageSeed() : options.seed;
  if (options.default_loras)
    generation.loras = service.loras().defaults;
  for (const auto& lora : decoder.loras)
    // Converting an out-of-range double to float is undefined; the decoder
    // bounds every scale to 10 in magnitude.
    generation.loras.push_back({.name = files.at(lora.index).first,
                                .scale = static_cast<float>(lora.scale)});
  if (options.mask_invert && generation.mask)
    for (auto& value : generation.mask->values)
      value = static_cast<std::uint8_t>(255 - value);
  if (options.init_from_upload) {
    // Below full strength or with a mask, the first upload is the start
    // image; any further images stay references.
    if (generation.images.empty())
      throw std::logic_error("image decoder chose a missing upload");
    generation.init_image = std::move(generation.images.front());
    generation.images.erase(generation.images.begin());
  }
  switch (options.background) {
    case 0:
      generation.background = ext::ImageBackground::kAuto;
      break;
    case 1:
      generation.background = ext::ImageBackground::kOpaque;
      break;
    case 2:
      generation.background = ext::ImageBackground::kTransparent;
      break;
    default:
      throw std::logic_error("image decoder returned an unknown background");
  }
  return DecodedImageRequest{.request = std::move(generation),
                             .count = options.count};
}

}  // namespace gufo::server
