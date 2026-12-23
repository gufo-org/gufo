#include "src/serving/vision/image_service/cpp/image_service.hpp"

#include <algorithm>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <system_error>

#include "gufo/ext/registry.hpp"
#include "src/ext/image.hpp"
#include "src/formats/image/image.hpp"
#include "src/platform/ffi/cpp/rust_callback.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/serving/launch/serve_host/cpp/serve_bytes.hpp"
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

void LogImage(void* /*context*/, GufoServeBytes line) noexcept {
  try {
    Logger::Info("image", ServeText(line));
  } catch (...) {
  }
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

const ext::ImageLoraInfo& ImageService::lora_info(std::string_view name) const {
  return lora_info_.find(name)->second;
}

std::vector<ext::ImageLora> ImageService::ActiveLoras() const {
  return model_->ActiveLoras();
}

}  // namespace gufo::server
