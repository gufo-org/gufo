#ifndef GUFO_TESTS_SUPPORT_IMAGE_SERVICE_HPP_
#define GUFO_TESTS_SUPPORT_IMAGE_SERVICE_HPP_

// The image service with a runner made up by a test: what the serve command
// and its C++ side own together in a server.
#include <gufo/image_service.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/ext/image.hpp"
#include "src/serving/launch/serve_host/cpp/serve_bytes.hpp"
#include "src/serving/vision/image_service/cpp/image_model.hpp"

namespace gufo::server {

/// Adapts a callback to `ext::ImageRunner` with explicit capabilities.
class CallbackImageRunner final : public ext::ImageRunner {
public:
  using Callback = std::function<ext::ImageResult(
      const ext::ImageRequest&, const ext::CancellationCheck&)>;
  CallbackImageRunner(Callback callback, ext::ImageCapabilities capabilities)
      : callback_(std::move(callback)), capabilities_(capabilities) {}
  ext::ImageResult Generate(const ext::ImageRequest& request,
                            const ext::CancellationCheck& cancelled) override {
    return callback_(request, cancelled);
  }
  std::optional<ext::ImageCapabilities> Capabilities() const override {
    return capabilities_;
  }
  /// Accepts every adapter without reading it.
  ext::ImageLoraInfo AddLora(const std::string&, const std::string&) override {
    return {};
  }

private:
  Callback callback_;
  ext::ImageCapabilities capabilities_;
};

/// `--lora` and `--lora-default`.
struct ImageLoraOptions {
  std::vector<std::pair<std::string, std::filesystem::path>> files;
  std::vector<ext::ImageLora> defaults;
};

/// The options of a service as its C API takes them; valid while the arguments
/// and this object live.
class ImageOptionBytes {
public:
  ImageOptionBytes(std::vector<GufoServeBytes> names,
                   const ImageLoraOptions& loras, int steps_default)
      : names_(std::move(names)), steps_default_(steps_default) {
    paths_.reserve(loras.files.size());
    for (const auto& [name, path] : loras.files) {
      paths_.push_back(ServePathBytes(path));
      adapters_.push_back({.name = ServeBytes(name),
                           .path = ServeBytes(paths_.back()),
                           .sigmas = nullptr,
                           .sigmas_len = 0,
                           .shift = false});
    }
    for (const auto& lora : loras.defaults)
      defaults_.push_back({ServeBytes(lora.name), lora.scale});
  }
  ImageOptionBytes(const ImageOptionBytes&) = delete;
  ImageOptionBytes& operator=(const ImageOptionBytes&) = delete;

  [[nodiscard]] GufoImageServiceOptions get() const {
    return {.names = names_.data(),
            .names_len = names_.size(),
            .adapters = adapters_.data(),
            .adapters_len = adapters_.size(),
            .defaults = defaults_.data(),
            .defaults_len = defaults_.size(),
            .steps_default = steps_default_};
  }

private:
  std::vector<GufoServeBytes> names_;
  std::vector<std::string> paths_;
  std::vector<GufoImageAdapter> adapters_;
  std::vector<GufoImageLora> defaults_;
  int steps_default_;
};

/// The Rust service around `runner`, which goes after it.
class ImageService {
public:
  /// Throws what kept the service from starting.
  explicit ImageService(std::shared_ptr<ext::ImageRunner> runner,
                        const std::string& model_id = "Qwen-Image-2.1",
                        const std::vector<std::string>& model_aliases = {},
                        const ImageLoraOptions& loras = {},
                        int steps_default = 0)
      : runner_(std::move(runner)) {
    const GufoImageHost host{
        .context = this,
        .select_provider = [](void*, GufoServeWriteFn, void*) noexcept -> int {
          return GUFO_IMAGE_OK;
        },
        .open_model = [](void* context, GufoImageModel* calls,
                         GufoServeWriteFn write,
                         void* write_ctx) noexcept -> int {
          return ImageStatus(write, write_ctx, [&] {
            auto& self = *static_cast<ImageService*>(context);
            self.model_ = std::make_unique<ImageModel>(std::move(self.runner_));
            *calls = self.model_->calls();
            return GUFO_IMAGE_OK;
          });
        },
        .log = LogImage,
    };
    const ImageOptionBytes options(ServedNameBytes(model_id, model_aliases),
                                   loras, steps_default);
    const auto service = options.get();
    ServeSink error;
    std::int32_t status = GUFO_IMAGE_UNKNOWN;
    service_.reset(gufo_image_service_new(&host, &service, &status,
                                          ServeSink::Write, &error));
    if (service_)
      return;
    const std::string reason =
        error.items.empty() ? "no reason" : error.items.front();
    if (status == GUFO_IMAGE_INVALID)
      throw std::invalid_argument(reason);
    if (status == GUFO_IMAGE_NO_GPU_MEMORY)
      throw ext::ImageResourceError(reason);
    throw std::runtime_error(reason);
  }
  ImageService(const ImageService&) = delete;
  ImageService& operator=(const ImageService&) = delete;

  /// What the routes use; valid while this object lives.
  [[nodiscard]] const GufoImageService* get() const { return service_.get(); }

private:
  struct Free {
    void operator()(GufoImageService* service) const noexcept {
      gufo_image_service_free(service);
    }
  };
  std::shared_ptr<ext::ImageRunner> runner_;
  std::unique_ptr<ImageModel> model_;
  std::unique_ptr<GufoImageService, Free> service_;
};

}  // namespace gufo::server

#endif  // GUFO_TESTS_SUPPORT_IMAGE_SERVICE_HPP_
