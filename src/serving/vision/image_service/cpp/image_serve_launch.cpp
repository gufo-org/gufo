// The C++ side of the launch the gufo-image-service crate runs: it selects the
// provider and starts the service around the provider's runner.
#include "src/serving/vision/image_service/cpp/image_serve_launch.hpp"

#include <gufo/image_service.h>

#include <cstdint>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/serving/launch/serve_host/cpp/serve_host.hpp"
#include "src/serving/launch/serve_launch_context.hpp"
#include "src/serving/vision/image_service/cpp/image_service.hpp"
#include "src/serving/vision/image_service/cpp/image_service_abi.hpp"

namespace gufo::server {
namespace {

struct ProviderChoice {
  ServeLaunchContext& context;
  const ServeHost& host;
  const std::filesystem::path& model;
  core::ffi::CallbackFailure& failure;
  const ext::ImageProvider*& provider;
};

int Select(void* context, GufoServeWriteFn write, void* write_ctx) noexcept {
  return core::ffi::Call<ProviderChoice>(
      context, static_cast<int>(GUFO_IMAGE_SERVICE_RAISED),
      [&](ProviderChoice& choice) {
        const auto answer = [&](GufoImageServiceStatus status,
                                std::string_view text) {
          const auto bytes = ServeBytes(text);
          write(write_ctx, bytes.data, bytes.len);
          return static_cast<int>(status);
        };
        try {
          choice.provider =
              &SelectImageProvider(choice.context.registry(), choice.model,
                                   choice.host.provider_options());
          return answer(GUFO_IMAGE_SERVICE_OK, choice.provider->id);
        } catch (const std::invalid_argument& error) {
          return answer(GUFO_IMAGE_SERVICE_INVALID, error.what());
        } catch (const std::exception& error) {
          return answer(GUFO_IMAGE_SERVICE_FAILED, error.what());
        }
      });
}

std::string ModelId(const ext::ImageProvider& provider,
                    const std::vector<std::string>& names) {
  if (!names.empty())
    return names.front();
  return provider.id == "qwen-image-21" || provider.id == "qwen-image-2.1"
             ? "Qwen-Image-2.1"
             : provider.id;
}

}  // namespace

std::optional<ServeResult> LaunchImageServer(ServeLaunchContext& context,
                                             ImageServeConfig& config) {
  const auto& names = config.served_model_names;
  const ext::ImageProvider* provider = nullptr;
  std::shared_ptr<ImageService> service;
  ServeHost serve_host(context, [&](const std::filesystem::path& model,
                                    const ext::ParsedOptions& options,
                                    std::string* text) {
    // Complete or gone: a failure unloads the runner before its error is
    // reported.
    service = std::make_shared<ImageService>(
        CreateImageRunner(*provider, model, options), ModelId(*provider, names),
        ModelAliases(names), config.loras, config.steps_default);
    *text = service->model_id();
    return true;
  });
  ProviderChoice choice{context, serve_host, config.model, serve_host.failure,
                        provider};
  const std::string model_bytes = ServePathBytes(config.model);
  const ImageAdaptersView adapters(config.loras, false);
  const GufoImageServiceLaunch launch{
      .model = ServeBytes(model_bytes),
      .adapters = adapters.get(),
      .select_context = &choice,
      .select_provider = Select,
  };
  const GufoServeHost host = serve_host.host();
  std::int32_t exit_code = 0;
  if (!gufo_image_service_launch(&host, &launch, &exit_code))
    return serve_host.Stopped(exit_code);
  serve_host.Rethrow();
  context.services().images = std::move(service);
  return std::nullopt;
}

}  // namespace gufo::server
