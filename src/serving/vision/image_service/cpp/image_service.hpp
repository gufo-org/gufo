#ifndef GUFO_SERVER_IMAGE_SERVICE_HPP_
#define GUFO_SERVER_IMAGE_SERVICE_HPP_

// The C++ side of image serving. The gufo-image-service crate beside this
// directory holds the service: names, request bounds, capabilities, adapters,
// one generation at a time, compositing, PNG coding and the log. This side
// selects and owns the model runner. The Rust routes use the service directly
// and reach the runner through src/serving/api/image_runner_host.cpp.

#include <gufo/image_service.h>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/ext/image.hpp"

namespace gufo::ext {
class Registry;
}

namespace gufo::server {

/// Adapts a callback to `ext::ImageRunner` with explicit capabilities; used to
/// inject runners in tests and embeddings without a registered provider.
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

/// Selects the image provider for a model directory: the provider whose probe
/// claims it, else the built-in Qwen-Image provider (historical default).
/// Explicit startup options are then validated against the selected provider:
/// options of another provider, a missing provider registration and `path`
/// values that do not exist throw `std::invalid_argument`. No weights load.
const ext::ImageProvider& SelectImageProvider(
    const ext::Registry& registry, const std::filesystem::path& root,
    const ext::ParsedOptions& options);

/// Creates the runner through the provider's factory, forwarding only the
/// validated options. Throws `std::runtime_error` when the factory fails or
/// the provider has no execution factory in this build.
std::shared_ptr<ext::ImageRunner> CreateImageRunner(
    const ext::ImageProvider& provider, const std::filesystem::path& root,
    const ext::ParsedOptions& options);

/// Adapters registered at startup and the set applied when a request omits
/// its adapter list.
struct ImageLoraOptions {
  std::vector<std::pair<std::string, std::filesystem::path>> files;
  std::vector<ext::ImageLora> defaults;
};

/// Checks adapter names and defaults without opening any file; throws
/// `std::invalid_argument`.
void ValidateLoraOptions(const ImageLoraOptions& loras);

class ImageService {
public:
  explicit ImageService(std::shared_ptr<ext::ImageRunner> runner,
                        std::string model_id = "Qwen-Image-2.1",
                        std::vector<std::string> model_aliases = {},
                        ImageLoraOptions loras = {}, int steps_default = 0);
  const std::string& model_id() const { return model_id_; }
  /// True for the primary ID or a configured alias (#957).
  bool serves_model(std::string_view name) const;
  const std::vector<std::string>& model_aliases() const {
    return model_aliases_;
  }
  ext::ImageCapabilities capabilities() const {
    return capabilities_.value_or(ext::ImageCapabilities{true, true});
  }
  const ImageLoraOptions& loras() const { return loras_; }
  /// Steps for requests that omit them; zero keeps the checkpoint default.
  int steps_default() const { return steps_default_; }
  /// The adapter must be registered. Empty for a CallbackImageRunner (no
  /// files are read).
  const ext::ImageLoraInfo& lora_info(std::string_view name) const;
  std::vector<ext::ImageLora> ActiveLoras() const;
  /// The Rust service and the model behind it, for the Rust routes.
  const GufoImageService* service() const { return service_.get(); }
  ext::ImageRunner& runner() const { return *model_; }
  /// The model's GPU context failed; the server must restart.
  bool device_lost() const { return model_ && model_->DeviceLost(); }

private:
  struct Free {
    void operator()(GufoImageService* service) const noexcept {
      gufo_image_service_free(service);
    }
  };

  std::string model_id_;
  std::vector<std::string> model_aliases_;
  ImageLoraOptions loras_;
  int steps_default_{0};
  std::map<std::string, ext::ImageLoraInfo, std::less<>> lora_info_;
  std::shared_ptr<ext::ImageRunner> model_;
  std::optional<ext::ImageCapabilities> capabilities_;
  std::unique_ptr<GufoImageService, Free> service_;
};

/// PNG, JPEG or WebP bytes to RGBA within the encoded-size and pixel limits;
/// throws `std::invalid_argument`.
ext::ImageBuffer DecodeImage(std::span<const std::uint8_t> bytes);

}  // namespace gufo::server
#endif
