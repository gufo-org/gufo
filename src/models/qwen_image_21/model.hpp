#ifndef GUFO_MODELS_QWEN_IMAGE_21_MODEL_HPP_
#define GUFO_MODELS_QWEN_IMAGE_21_MODEL_HPP_

#include <cstdint>
#include <filesystem>
#include <functional>
#include <gufo/ext/image.hpp>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::qwen_image_21 {

using Image = ext::ImageBuffer;
using Mask = ext::ImageMask;
using Request = ext::ImageRequest;
using Metrics = ext::ImageMetrics;
using Result = ext::ImageResult;
using CancellationCheck = ext::CancellationCheck;
using Lora = ext::ImageLora;
using LoraInfo = ext::ImageLoraInfo;
using LoraSchedule = ext::ImageLoraSchedule;

Image DecodeImage(std::span<const std::uint8_t> bytes);
std::vector<std::uint8_t> EncodePng(const Image& image);
Image ResizeImage(const Image& image, int width, int height);
/// Keep edit noise independent of the noise that generated its references.
/// Supply the canonical resized RGBA references; generation retains its seed.
/// Image to image additionally binds the start image (already resized to the
/// output size), so its noise never replays the noise that generated it.
std::uint64_t InitialNoiseSeed(std::uint64_t seed,
                               std::span<const Image> images,
                               const Image* init_image = nullptr);

/// The request does not fit into free GPU memory (checked before the
/// condition caches fill, and per step for large requests). The model stays
/// usable; the host answers 503.
using InsufficientMemory = ext::ImageResourceError;
/// Development observer; tensors are FP32 views of the actual BF16 boundary.
struct Observer {
  std::function<void(std::string_view, std::span<const float>, int, int)> write;
  // Filter before copying tensors to the host, so trajectory checks do not
  // download every intermediate block.
  std::function<bool(std::string_view)> include;
  bool Wants(std::string_view name) const {
    return write && (!include || include(name));
  }
};

void ValidateRequest(const Request& request);
/// Opt-in First-Block Cache (FBCache): when `threshold > 0`, runs transformer
/// block 0 on intermediate steps and skips blocks 1-31 whenever the relative L1
/// change in block 0's residual stays below `threshold`, reusing the cached
/// residual of blocks 1-31. Disabled (`threshold == 0`) by default so the
/// qualified BF16 path remains byte-identical.
struct StepCacheConfig {
  float threshold{0.0F};
  int warmup_steps{1};
  int cooldown_steps{1};
  int max_consecutive_skips{0};
  bool Enabled() const { return threshold > 0.0F; }
};
void ValidateStepCache(const StepCacheConfig& config);
/// True CFG (`negative + scale * (positive - negative)`, Diffusers
/// `true_cfg_scale`) runs above 1. An omitted scale is 1 (unguided), as the
/// Qwen-Image-2.1 pipeline's default: a negative prompt alone has no effect.
float ResolveGuidance(const Request& request);
/// Model prompt for the caller's prompt and background intent. Transparent
/// requests receive the RGBA framing Qwen-Image-2.1 needs for alpha output;
/// auto and opaque requests keep the prompt unchanged.
std::string ConditionPrompt(std::string_view prompt,
                            ext::ImageBackground background);
/// Qwen-Image-2.1 accepts reference images, transparent backgrounds, true
/// classifier-free guidance, image to image and inpainting.
inline constexpr ext::ImageCapabilities kCapabilities{
    .edits = true,
    .transparent_background = true,
    .guidance = true,
    .image_to_image = true,
    .inpainting = true};
/// Inpainting mask on the latent token grid of a `width` x `height` output,
/// one value per 16 x 16 pixel token, row-major: 1 repaints the token, 0 keeps
/// it. The mask is resized to the output size as the start image is, then a
/// token repaints when any of its pixels is at least 128 (max-pooled, so
/// edges stay inside the repainted region). Throws `std::invalid_argument`
/// when no token repaints.
std::vector<float> TokenMask(const Mask& mask, int width, int height);
std::vector<float> FlowSigmas(int steps, int image_tokens);
/// Image to image as Diffusers' img2img `strength`: the tail of a full
/// schedule that runs its last `steps * strength` steps (at least one).
/// Strength 1 returns the schedule unchanged.
std::vector<float> StrengthTail(std::vector<float> sigmas, double strength);

/// Base flow matching, the qualified checkpoint-supplied Turbo schedule, or the
/// schedule of a few-step LoRA.
struct SamplingConfig {
  std::vector<float> sample_sigmas;
  /// Replaces the base schedule while its adapter is applied.
  LoraSchedule lora{};
  bool IsTurbo() const { return !sample_sigmas.empty(); }
  int DefaultSteps() const {
    if (!lora.sigmas.empty())
      return static_cast<int>(lora.sigmas.size());
    return IsTurbo() ? 8 : 40;
  }
  int ResolveSteps(int requested) const;
  std::vector<float> Sigmas(int requested, int image_tokens) const;
  /// Sigmas() truncated by StrengthTail(), for the flow and the fixed Turbo
  /// and LoRA schedules.
  std::vector<float> DenoiseSigmas(int requested, double strength,
                                   int image_tokens) const;
};

class Model {
public:
  explicit Model(const std::filesystem::path& root,
                 StepCacheConfig step_cache = {});
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  /// One execution at a time. Requests have independent RNG; the conditioning
  /// of the last one is kept, and reusing it does not change an image.
  Result Generate(const Request& request,
                  const CancellationCheck& cancelled = {},
                  const Observer& observer = {});
  std::vector<std::uint32_t> Tokenize(std::string_view text) const;
  const SamplingConfig& sampling() const;
  /// Validate and register an adapter before serving; requests select it by
  /// name.
  LoraInfo AddLora(const std::string& name, const std::filesystem::path& path);
  /// Give a registered adapter its own noise schedule, before serving. Turbo
  /// keeps the schedule of its checkpoint and rejects others.
  void SetLoraSchedule(const std::string& name, const LoraSchedule& schedule);
  /// Adapters merged into the transformer weights now (does not wait for
  /// Generate); empty while a switch is in progress or after one failed.
  std::vector<Lora> ActiveLoras() const;
  /// True after a failed request left the HIP context unusable (a sticky
  /// launch failure or a failed library call); only a new process recovers.
  bool DeviceLost() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::qwen_image_21
#endif
