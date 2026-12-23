#ifndef GUFO_SERVER_IMAGE_SERVICE_HPP_
#define GUFO_SERVER_IMAGE_SERVICE_HPP_

// Image serving shared by the HTTP API layers (OpenAI `image_api`, A1111
// `sdapi`). The gufo-image-service crate beside this directory holds the
// service: names, request bounds, capabilities, adapters, one generation at a
// time, compositing, PNG coding and the log. This side selects and owns the
// model runner and keeps every image. The API layers own their payloads and
// never share them.

#include <gufo/image_request.h>
#include <gufo/image_service.h>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "src/ext/image.hpp"

namespace gufo::ext {
class Registry;
}

namespace gufo::server {

struct HttpRequest;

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

/// How `GET /sdapi/v1/loras` lists a registered adapter, as in
/// stable-diffusion.cpp: `path` is a unique selection ID (the file name,
/// or `NAME/file name` when several adapters share it) and `display_path`
/// the file name (the full path when shared).
struct ImageLoraListing {
  std::string path;
  std::string display_path;
};

/// Thrown when a request gets no image because the GPU context is lost, to the
/// request that ran into it and to those that wait or come later. Only a new
/// process recovers, so the APIs answer HTTP 503 `device_lost`.
class ImageDeviceLostError final : public std::runtime_error {
public:
  ImageDeviceLostError();
};

struct GeneratedImage {
  std::vector<std::uint8_t> png;
  std::uint64_t seed{0};
  ext::ImageMetrics metrics;
};

class ImageService {
public:
  using Request = ext::ImageRequest;
  using Result = ext::ImageResult;
  using CancellationCheck = ext::CancellationCheck;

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
  /// Capability and provider validation; throws `std::invalid_argument`.
  void Validate(const Request& request) const;
  const ImageLoraOptions& loras() const { return loras_; }
  /// Steps for requests that omit them; zero keeps the checkpoint default.
  int steps_default() const { return steps_default_; }
  /// Parallel to `loras().files`.
  std::vector<ImageLoraListing> LoraListings() const;
  bool HasLora(std::string_view name) const;
  /// Empty for a CallbackImageRunner (no files are read).
  const ext::ImageLoraInfo& lora_info(std::string_view name) const;
  std::vector<ext::ImageLora> ActiveLoras() const;
  /// One image, straight from the runner. Throws what the runner throws, or
  /// `ImageDeviceLostError`.
  Result Generate(Request request, const CancellationCheck& cancelled);
  /// Generations waiting for or holding the model.
  int pending() const;
  /// The Rust service and the model behind it, for the Rust routes.
  const GufoImageService* service() const { return service_.get(); }
  ext::ImageRunner& runner() const { return *model_; }
  /// The model's GPU context failed; the server must restart.
  bool device_lost() const { return model_ && model_->DeviceLost(); }

private:
  friend std::vector<GeneratedImage> GenerateImages(
      ImageService& service, ext::ImageRequest& request, std::size_t count,
      std::string_view request_id, std::string_view mode,
      const ext::CancellationCheck& cancelled);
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

/// Seeds are exact in a JSON double: [0, 2^53).
inline constexpr std::uint64_t kMaxImageSeed = (1ULL << 53) - 1;
std::uint64_t RandomImageSeed();

/// PNG, JPEG or WebP bytes to RGBA within the encoded-size and pixel limits;
/// throws `std::invalid_argument`.
ext::ImageBuffer DecodeImage(std::span<const std::uint8_t> bytes);
std::vector<std::uint8_t> EncodePng(const ext::ImageBuffer& image);

/// Host bounds every API applies before the service and provider checks;
/// throws `std::invalid_argument`.
void ValidateImageRequest(const ext::ImageRequest& request);

/// A request body decoded by the Rust image request decoder
/// (src/protocol/image_request), with the number of images it asks for.
struct DecodedImageRequest {
  ext::ImageRequest request;
  std::size_t count{1};
};
/// A body the API rejects: 400, or 404 for a model this service does not
/// serve. Each API answers it in its own error shape.
struct ImageRequestRejection {
  int status{400};
  std::string message;
};
/// Decodes the body of `request` for `api`, loading its images. Throws what
/// image decoding throws, std::bad_alloc, or std::runtime_error.
std::variant<DecodedImageRequest, ImageRequestRejection> DecodeImageRequest(
    GufoImageApi api, const HttpRequest& request, const ImageService& service);

/// Runs `count` generations of `request`, the seed advancing by one per
/// image, and logs each one under `request_id` with `mode`. The request must
/// already have passed `ValidateImageRequest` and `ImageService::Validate`; it
/// is the same again when this returns. Throws as `ImageService::Generate`.
std::vector<GeneratedImage> GenerateImages(
    ImageService& service, ext::ImageRequest& request, std::size_t count,
    std::string_view request_id, std::string_view mode,
    const ext::CancellationCheck& cancelled);

}  // namespace gufo::server
#endif
