#include "src/serving/vision/image_service/cpp/image_service.hpp"

#include <algorithm>
#include <map>
#include <memory>
#include <optional>
#include <random>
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
#include "src/serving/launch/serve_host/cpp/serve_bytes.hpp"
#include "src/serving/text/text_generation_backend.hpp"
#include "src/serving/vision/image_service/cpp/image_service_abi.hpp"

namespace gufo::server {
namespace {

/// The runner of a service that starts.
struct ImageModel {
  ext::ImageRunner* runner;
  const ImageLoraOptions& loras;
  std::optional<ext::ImageCapabilities>& capabilities;
  std::map<std::string, ext::ImageLoraInfo, std::less<>>& lora_info;
  core::ffi::CallbackFailure failure{};
};

/// The images of one request.
struct ImageJob {
  ext::ImageRunner& runner;
  ext::ImageRequest& request;
  const ext::CancellationCheck& is_cancelled;
  std::vector<GeneratedImage>* images{nullptr};
  ext::ImageResult result{};
  core::ffi::CallbackFailure failure{};
};

void LogImage(void* /*context*/, GufoServeBytes line) noexcept {
  try {
    Logger::Info("image", ServeText(line));
  } catch (...) {
  }
}

/// Runs `job` with the seed and the prompt of one image, and puts the
/// request's own back.
void RunImage(ImageJob& job, std::uint64_t seed, std::string_view prompt) {
  struct Restore {
    ext::ImageRequest& request;
    std::uint64_t seed{request.seed};
    std::optional<std::string> prompt{};
    ~Restore() {
      request.seed = seed;
      if (prompt)
        request.prompt.swap(*prompt);
    }
  } restore{job.request};
  job.request.seed = seed;
  if (!prompt.empty()) {
    restore.prompt.emplace(prompt);
    job.request.prompt.swap(*restore.prompt);
  }
  try {
    job.result = job.runner.Generate(job.request, job.is_cancelled);
  } catch (const std::exception& error) {
    if (!job.runner.DeviceLost())
      throw;
    // The client learns of the loss alone, so the log keeps its cause. No
    // later request reaches the runner to log another.
    Logger::Error("image", "event=device_lost remedy=restart reason=" +
                               std::string(error.what()));
    throw ImageDeviceLostError();
  }
}

GufoImageServiceJob JobCallbacks(ImageJob& job) {
  return {
      .context = &job,
      .cancelled = [](void* context) noexcept -> int {
        return core::ffi::Call<ImageJob>(context, -1, [](ImageJob& self) {
          // Before the client's check: the loss stops the server, and a
          // request that saw the stop is no longer answered.
          if (self.runner.DeviceLost())
            throw ImageDeviceLostError();
          return self.is_cancelled && self.is_cancelled() ? 1 : 0;
        });
      },
      .run = [](void* context, std::uint64_t seed, GufoServeBytes prompt,
                GufoImageServiceRendered* out) noexcept -> bool {
        return core::ffi::Call<ImageJob>(context, false, [&](ImageJob& self) {
          RunImage(self, seed, ServeText(prompt));
          auto& [image, metrics] = self.result;
          *out = {.width = image.width,
                  .height = image.height,
                  .rgba = image.rgba.data(),
                  .rgba_len = image.rgba.size(),
                  .metrics = {
                      .prompt_ms = metrics.prompt_ms,
                      .denoise_ms = metrics.denoise_ms,
                      .vae_ms = metrics.vae_ms,
                      .total_ms = metrics.total_ms,
                      .lora_ms = metrics.lora_ms,
                      .resident_weight_bytes = metrics.resident_weight_bytes,
                      .steps = metrics.steps,
                      .has_guidance_scale = metrics.guidance_scale.has_value(),
                      .guidance_scale = metrics.guidance_scale.value_or(0),
                  }};
          return true;
        });
      },
      .image = [](void* context, std::uint64_t seed,
                  GufoServeBytes png) noexcept -> bool {
        return core::ffi::Call<ImageJob>(context, false, [&](ImageJob& self) {
          if (self.images != nullptr)
            self.images->push_back({.png = {png.data, png.data + png.len},
                                    .seed = seed,
                                    .metrics = self.result.metrics});
          // The next image can wait long for its turn.
          self.result.image = {};
          return true;
        });
      },
      .log = LogImage,
  };
}

}  // namespace

ImageDeviceLostError::ImageDeviceLostError()
    : std::runtime_error(kDeviceLostMessage) {}

ext::ImageBuffer DecodeImage(std::span<const std::uint8_t> bytes) {
  if (bytes.size() > core::kMaxEncodedImageBytes || bytes.size() < 8)
    throw std::invalid_argument("invalid or oversized input image");
  auto image = core::DecodeImageRgba(bytes);
  return {static_cast<int>(image.width), static_cast<int>(image.height),
          std::move(image.rgba)};
}

std::vector<std::uint8_t> EncodePng(const ext::ImageBuffer& image) {
  const GufoImageServicePixels pixels{
      image.width, image.height, {image.rgba.data(), image.rgba.size()}};
  ServeSink sink;
  CheckImageService(
      gufo_image_service_encode_png(&pixels, ServeSink::Write, &sink), sink);
  const auto& png = sink.items.at(0);
  return {png.begin(), png.end()};
}

void ValidateImageRequest(const ext::ImageRequest& request) {
  const ImageRequestView view(request);
  ServeSink sink;
  CheckImageService(
      gufo_image_service_check_request(view.get(), ServeSink::Write, &sink),
      sink);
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
  const ImageAdaptersView adapters(loras_, true);
  const auto names = ServedNameBytes(model_id_, model_aliases_);
  ImageModel model{model_.get(), loras_, capabilities_, lora_info_};
  const GufoImageServiceModel callbacks{
      .context = &model,
      .capabilities = [](void* context,
                         GufoImageServiceCapabilities* out) noexcept -> bool {
        return core::ffi::Call<ImageModel>(
            context, false, [&](ImageModel& self) {
              if (self.runner == nullptr)
                throw std::invalid_argument("image service requires a runner");
              self.capabilities = self.runner->Capabilities();
              if (const auto& can = self.capabilities)
                *out = {.declared = true,
                        .edits = can->edits,
                        .transparent_background = can->transparent_background,
                        .guidance = can->guidance,
                        .image_to_image = can->image_to_image,
                        .inpainting = can->inpainting};
              return true;
            });
      },
      .add_adapter = [](void* context, std::size_t index,
                        GufoImageServiceAdapterInfo* out) noexcept -> bool {
        return core::ffi::Call<ImageModel>(
            context, false, [&](ImageModel& self) {
              const auto& [name, path] = self.loras.files.at(index);
              const auto& info = self.lora_info[name] =
                  self.runner->AddLora(name, path.string());
              *out = {ServeBytes(info.format), info.targets, info.min_rank,
                      info.max_rank};
              return true;
            });
      },
      .log = LogImage,
  };
  GufoImageService* service = nullptr;
  ServeSink sink;
  const auto status =
      gufo_image_service_new(names.data(), names.size(), &adapters.get(),
                             &callbacks, &service, ServeSink::Write, &sink);
  service_.reset(service);
  CheckImageService(status, sink, model.failure);
}

void ValidateLoraOptions(const ImageLoraOptions& loras) {
  const ImageAdaptersView adapters(loras, false);
  ServeSink sink;
  CheckImageService(gufo_image_service_check_adapters(&adapters.get(),
                                                      ServeSink::Write, &sink),
                    sink);
}

bool ImageService::serves_model(std::string_view name) const {
  return gufo_image_service_serves(service_.get(), ServeBytes(name));
}

int ImageService::pending() const {
  return static_cast<int>(gufo_image_service_pending(service_.get()));
}

std::vector<ImageLoraListing> ImageService::LoraListings() const {
  ServeSink sink;
  sink.Check(
      gufo_image_service_listings(service_.get(), ServeSink::Write, &sink));
  std::vector<ImageLoraListing> listings;
  for (std::size_t i = 0; i + 1 < sink.items.size(); i += 2)
    listings.push_back(
        {std::move(sink.items[i]), std::move(sink.items[i + 1])});
  return listings;
}

void ImageService::Validate(const Request& request) const {
  const ImageRequestView view(request);
  ServeSink sink;
  CheckImageService(gufo_image_service_check_capabilities(
                        service_.get(), view.get(), ServeSink::Write, &sink),
                    sink);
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
    Request request, const CancellationCheck& cancelled) {
  const ImageRequestView view(request);
  ImageJob job{*model_, request, cancelled};
  const auto callbacks = JobCallbacks(job);
  ServeSink sink;
  CheckImageService(gufo_image_service_run(service_.get(), view.get(),
                                           &callbacks, ServeSink::Write, &sink),
                    sink, job.failure);
  return std::move(job.result);
}

std::uint64_t RandomImageSeed() {
  std::random_device entropy;
  return ((static_cast<std::uint64_t>(entropy()) << 21) ^ entropy()) &
         kMaxImageSeed;
}

std::vector<GeneratedImage> GenerateImages(
    ImageService& service, ext::ImageRequest& request, std::size_t count,
    std::string_view request_id, std::string_view mode,
    const ext::CancellationCheck& cancelled) {
  std::vector<GeneratedImage> images;
  images.reserve(count);
  const ImageRequestView view(request);
  ImageJob job{*service.model_, request, cancelled, &images};
  const auto callbacks = JobCallbacks(job);
  ServeSink sink;
  CheckImageService(
      gufo_image_service_generate(service.service_.get(), view.get(), count,
                                  ServeBytes(request_id), ServeBytes(mode),
                                  &callbacks, ServeSink::Write, &sink),
      sink, job.failure);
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

ext::ImageMask ToMask(const ext::ImageBuffer& image, bool alpha) {
  ext::ImageMask mask{image.width, image.height, {}};
  mask.values.resize(image.rgba.size() / 4);
  if (!gufo_image_service_write_mask({image.rgba.data(), image.rgba.size()},
                                     alpha, mask.values.data(),
                                     mask.values.size()))
    throw std::logic_error("Rust image service failed internally");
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
