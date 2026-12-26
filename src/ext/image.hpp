#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "gufo/ext/options.hpp"
#include "src/formats/image/image.hpp"

namespace gufo::ext {

struct ImageBuffer {
  int width{0};
  int height{0};
  std::vector<std::uint8_t> rgba;
};

/// One byte per pixel, row-major: 255 repaints the pixel, 0 keeps it.
/// Runners may threshold values in between.
struct ImageMask {
  int width{0};
  int height{0};
  std::vector<std::uint8_t> values;
};

struct ImageMetrics {
  double prompt_ms{0};
  double denoise_ms{0};
  double vae_ms{0};
  double total_ms{0};  // Includes lora_ms.
  std::size_t resident_weight_bytes{0};
  int steps{0};       // Denoising steps executed after resolving the default.
  double lora_ms{0};  // Adapter switch, before prompt encoding.
  /// Classifier-free guidance scale applied after resolving the default
  /// (at most 1 is unguided); nullopt when the runner does not report it.
  std::optional<float> guidance_scale{};
};

/// A LoRA adapter registered with ImageRunner::AddLora, selected by name; the
/// scale multiplies the adapter's own alpha/rank.
struct ImageLora {
  std::string name;
  float scale{1};
  bool operator==(const ImageLora&) const = default;
};

/// Noise schedule a few-step distilled adapter was trained for.
struct ImageLoraSchedule {
  /// 2 to 100 noise levels, strictly decreasing from exactly 1, all above 0;
  /// one denoising step each. The host checks them.
  std::vector<float> sigmas;
  /// Apply the model's resolution-dependent time shift to `sigmas`; otherwise
  /// they are used as given.
  bool shift{false};
};

struct ImageLoraInfo {
  std::string format;
  std::size_t targets{0};  // Base weights the adapter patches.
  int min_rank{0};
  int max_rank{0};
};

/// Caller's background intent, forwarded unchanged from the HTTP request.
/// kAuto leaves the background to the model and returns its pixels as
/// produced. kOpaque asks for an opaque image; the host composites any
/// remaining alpha over white after generation, so every provider supports it.
/// kTransparent asks for a transparent background. An explicit capability
/// declaration must support it and owns model-specific conditioning. Legacy
/// runners retain the host's historical transparent prompt framing.
enum class ImageBackground : std::uint8_t { kAuto, kOpaque, kTransparent };

struct ImageRequest {
  std::string prompt;
  std::vector<ImageBuffer> images;
  int width{1024};
  int height{1024};
  // Zero selects the checkpoint's default; runners reject unsupported counts.
  int steps{0};
  std::uint64_t seed{0};
  ImageBackground background{ImageBackground::kAuto};
  // Applied in order; scale 0 entries are ignored.
  std::vector<ImageLora> loras{};
  /// Classifier-free guidance: text the result should move away from, and
  /// the scale in [0, 100]. nullopt selects the runner's default for the
  /// given `negative_prompt`; a scale of at most 1 keeps a single unguided
  /// pass. Requires `ImageCapabilities::guidance` when `negative_prompt` is
  /// non-empty or the scale is above 1.
  std::string negative_prompt{};
  std::optional<float> guidance_scale{};
  /// Image to image: the start image and the share of the `steps` schedule
  /// that denoises it, in [0.01, 1], as Diffusers' img2img `strength` (the
  /// last `steps * strength` steps run). 1 starts from pure noise (the start
  /// image only sets the canvas of a size "auto" request). Below 1 requires
  /// `init_image` and `ImageCapabilities::image_to_image`.
  std::optional<ImageBuffer> init_image{};
  double strength{1};
  /// Inpainting: the region of `init_image` to repaint, at its size, with at
  /// least one nonzero value. The rest of the start image is kept. Applies at
  /// any `strength`; at 1 the region starts from pure noise. Requires
  /// `init_image` and `ImageCapabilities::inpainting`.
  std::optional<ImageMask> mask{};
};

/// Request features a runner accepts beyond text-to-image generation. The
/// host rejects unsupported requests with HTTP 400 before inference. An
/// explicit empty declaration accepts neither feature.
struct ImageCapabilities {
  /// Accepts reference images (`/v1/images/edits`).
  bool edits{false};
  /// Accepts `ImageBackground::kTransparent`.
  bool transparent_background{false};
  /// Accepts `negative_prompt` and `guidance_scale` (classifier-free
  /// guidance).
  bool guidance{false};
  /// Accepts `init_image` with `strength` below 1.
  bool image_to_image{false};
  /// Accepts `mask` with `init_image`, at any `strength`.
  bool inpainting{false};
};

/// Thrown by `ImageRunner::Generate` when the request does not fit into the
/// device memory free now; it may fit later or with fewer inputs. The host
/// answers HTTP 503 and keeps serving.
class ImageResourceError : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

struct ImageResult {
  ImageBuffer image;
  ImageMetrics metrics;
};

using CancellationCheck = std::function<bool()>;

/// Abstract capability runner for image generation models.
class ImageRunner {
public:
  virtual ~ImageRunner() = default;

  [[nodiscard]] virtual ImageResult Generate(
      const ImageRequest& request,
      const CancellationCheck& is_cancelled = {}) = 0;
  /// Explicit feature declaration, or nullopt for legacy runners. Legacy
  /// runners keep edits enabled and receive the historical RGBA prompt framing
  /// for transparent requests. Declaring capabilities opts into unchanged
  /// prompts and provider-owned conditioning.
  [[nodiscard]] virtual std::optional<ImageCapabilities> Capabilities() const {
    return std::nullopt;
  }
  /// Optional provider-specific request validation, called after the host's
  /// general checks and capability checks but before `Generate`. Throw
  /// `std::invalid_argument` to reject the request with HTTP 400.
  virtual void ValidateRequest(const ImageRequest& request) const {
    (void)request;
  }

  /// Validate and register an adapter before serving. Runners without
  /// adapter support reject every adapter.
  virtual ImageLoraInfo AddLora(const std::string& name,
                                const std::string& path) {
    (void)path;
    throw std::invalid_argument(
        "this image model does not support LoRA "
        "adapters: " +
        name);
  }
  /// Give the registered adapter `name` its own noise schedule, before
  /// serving. Requests that apply the adapter then run this schedule instead
  /// of the checkpoint's. Runners without support reject it.
  virtual void SetLoraSchedule(const std::string& name,
                               const ImageLoraSchedule& schedule) {
    (void)schedule;
    throw std::invalid_argument(
        "this image model does not support LoRA schedules: " + name);
  }
  /// Adapters applied to the weights now; empty while a switch is unfinished.
  [[nodiscard]] virtual std::vector<ImageLora> ActiveLoras() const {
    return {};
  }
  /// True after a failed request left the device context unusable; the host
  /// then reports the device as lost so the process can be restarted.
  [[nodiscard]] virtual bool DeviceLost() const { return false; }
};

/// Command whose manifest options reach an image provider. A declaration for
/// the bare `serve` command also applies (see `OptionApplies`).
inline constexpr std::string_view kImageServeCommand = "serve image";

/// Startup inputs for an image runner. `options` holds only explicitly
/// supplied manifest options of the selected provider, already parsed to their
/// declared types and checked by `ValidateSelectedOptions`; existing `path`
/// values name existing files or directories. Defaults for absent options
/// (for example a sidecar beside the model) remain the provider's choice.
struct ImageRunnerOptions {
  std::string model_root;
  ParsedOptions options;
};

using ImageProbe = bool (*)(std::string_view model_root);
using ImageArtifactResolver = bool (*)(std::string_view model_root,
                                       std::string* error);
using ImageRunnerFactory = std::unique_ptr<ImageRunner> (*)(
    const std::string& model_root, std::string* error);
using ImageRunnerOptionsFactory = std::unique_ptr<ImageRunner> (*)(
    const ImageRunnerOptions& options, std::string* error);

struct ImageProvider {
  std::string id;
  ImageProbe probe = nullptr;
  ImageArtifactResolver resolve = nullptr;
  ImageRunnerFactory create = nullptr;
  /// Preferred over create when set; receives validated startup options. A
  /// provider that declares manifest options for `serve image` must set it.
  ImageRunnerOptionsFactory create_with_options = nullptr;
};

void RegisterImageProvider(ImageProvider provider);
const ImageProvider* FindImageProvider(std::string_view id);
const ImageProvider* ProbeImageProvider(std::string_view model_root);

}  // namespace gufo::ext
