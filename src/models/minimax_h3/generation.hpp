#ifndef GUFO_MODELS_MINIMAX_H3_GENERATION_HPP_
#define GUFO_MODELS_MINIMAX_H3_GENERATION_HPP_

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/minimax_h3/audio_vae.hpp"
#include "src/models/minimax_h3/conditioning.hpp"
#include "src/models/minimax_h3/denoiser.hpp"
#include "src/models/minimax_h3/h3_lora.hpp"
#include "src/models/minimax_h3/media.hpp"
#include "src/models/minimax_h3/prompt_encoder.hpp"
#include "src/models/minimax_h3/reference_conditioning.hpp"
#include "src/models/minimax_h3/runtime.hpp"
#include "src/models/minimax_h3/tokenizer.hpp"
#include "src/models/minimax_h3/video_vae.hpp"

namespace gufo::minimax_h3 {

inline constexpr std::string_view kH3GenerationSchema =
    "gufo.minimax-h3-text-generation.v1";

struct GenerationParameters {
  std::string preset;
  int internal_width{0};
  int internal_height{0};
  int output_width{0};
  int output_height{0};
  int frames{0};
  int evaluations{0};
  int active_blocks{0};
  int reuse_interval{0};
  bool row_parallel_attention{true};
  bool decode_audio{true};
  bool mux{true};
  std::vector<int> selected_frames;
  /// "W:H" for a canvas of that shape within the sizes above; empty keeps them.
  std::string aspect_ratio{};
};

[[nodiscard]] std::optional<GenerationParameters> ResolveGenerationPreset(
    std::string_view name, std::string* error = nullptr);
/// Frames of a requested duration, 4 to 15 seconds at 24 fps, rounded up to
/// the VAE's frame grid: 15 seconds are 362 frames. "1" selects the 22-frame
/// diagnostic extension.
[[nodiscard]] std::optional<int> ResolveDurationFrames(
    std::string_view seconds, std::string* error = nullptr);
/// The parameters with a canvas of the given aspect ratio, by the released
/// rule: the preset's internal canvas sets the short edge and pixel budget, so
/// the 1344x768 preset resolves exactly as upstream does and smaller presets
/// keep their cost. A preset that upscales its output keeps that scale per axis
/// (rounded to even). Everything else is copied from `parameters`.
[[nodiscard]] std::optional<GenerationParameters> ResolveCanvasParameters(
    const GenerationParameters& parameters, double aspect_width,
    double aspect_height, std::string* error = nullptr);
/// The canvas `parameters.aspect_ratio` asks for; the parameters themselves
/// without one.
[[nodiscard]] std::optional<GenerationParameters> ResolveAspectRatioParameters(
    const GenerationParameters& parameters, std::string* error = nullptr);
/// Canvas for a keyframe-conditioned request: the geometry-anchor keyframe
/// (packed index 0) sets the aspect ratio. Refuses a canvas below the vision
/// tower's minimum.
[[nodiscard]] std::optional<GenerationParameters> ResolveKeyframeParameters(
    const GenerationParameters& parameters, int keyframe_width,
    int keyframe_height, std::string* error = nullptr);
/// Whether the transformer can take a video of `parameters` with these
/// references and prompt, by the lengths their files declare.
[[nodiscard]] bool CheckReferencedSequence(
    const GenerationParameters& parameters,
    std::span<const Reference> references, std::size_t prompt_tokens,
    std::string* error = nullptr);
[[nodiscard]] bool ValidateGenerationParameters(
    const GenerationParameters& parameters, std::string* error = nullptr);
[[nodiscard]] std::string GenerationParametersJson(
    const GenerationParameters& parameters, std::uint64_t seed,
    std::string_view prompt_sha256);

// Publishes a complete diagnostic PPM frame set by renaming one sibling
// staging directory. Existing output is preserved and never replaced.
[[nodiscard]] bool WriteDiagnosticFrames(const std::filesystem::path& directory,
                                         const VideoFrames& frames,
                                         const CancellationToken* cancellation,
                                         std::string* error = nullptr);
[[nodiscard]] bool WriteDiagnosticLatents(
    const std::filesystem::path& directory, const GenerationGeometry& geometry,
    std::span<const float> video, std::span<const float> audio,
    const CancellationToken* cancellation, std::string* error = nullptr);

struct GenerationRequest {
  std::filesystem::path model_root;
  std::filesystem::path source_manifest;
  std::filesystem::path output_path;
  std::filesystem::path frames_directory;
  std::filesystem::path latents_directory;
  std::string prompt;
  std::uint64_t seed{0};
  GenerationParameters parameters;
  // FL2VA keyframe anchors (issue #177). Empty keeps the text-only path
  // bit-identical. The packed-index-0 keyframe (first, or a lone last) sets
  // the canvas aspect via ResolveKeyframeParameters, with the preset as the
  // size budget; it is then stretched onto that canvas only to absorb the
  // rounding, and a follower is cover-cropped (the released index rule).
  std::filesystem::path first_frame_path;
  std::filesystem::path last_frame_path;
  // Ref2VA: pictures, videos and sounds that the prompt refers to by number.
  // They need the other transformer and exclude keyframes.
  std::vector<std::filesystem::path> reference_paths;
  // Added to the transformer in this order. The turbo presets need one that
  // was trained for few steps.
  std::vector<LoraFile> loras;
};

struct GenerationTelemetry {
  double inventory_ms{0.0};
  double tokenizer_ms{0.0};
  double prompt_ms{0.0};
  double denoiser_ms{0.0};
  double video_vae_ms{0.0};
  double first_preview_ms{0.0};
  double audio_vae_ms{0.0};
  double media_ms{0.0};
  double total_ms{0.0};
  std::size_t prompt_tokens{0};
  // The canvas actually generated: the preset's, or the one a geometry-anchor
  // keyframe resolved (ResolveKeyframeParameters).
  int internal_width{0};
  int internal_height{0};
  int output_width{0};
  int output_height{0};
  InspectionTelemetry inventory;
  PromptEncoderTelemetry prompt_encoder;
  DenoiserTelemetry denoiser;
  VideoVaeTelemetry video_vae;
  AudioVaeTelemetry audio_vae;
  MediaMuxTelemetry media;
};

/// What one generation leaves for the next one of the same model: the weights
/// that fit in memory together, the parsed LoRA files and the last prompt's
/// conditioning. Results do not depend on it.
struct GenerationCache {
  std::filesystem::path model_root;
  std::filesystem::path source_manifest;
  std::optional<Tokenizer> tokenizer;
  // The conditioning belongs to this prompt and these keyframe pixels or
  // references. It is empty (no tokens) until a prompt has been encoded.
  std::string prompt;
  std::vector<PreparedKeyframe> keyframes;
  // The contents of the reference files and how much of them is used; their
  // latents do not depend on the prompt.
  std::string references;
  std::vector<ReferenceLatent> reference_latents;
  PromptEmbedding embedding;
  // `denoiser` holds this transformer with these updates.
  Transformer transformer{Transformer::kFl2va};
  std::vector<LoraFile> loras;
  std::optional<LoraSet> lora_set;
  DenoiserReuse denoiser;
  std::shared_ptr<const VideoVaeWeights> video_vae;
};

/// Reports what a job takes, as nothing is loaded before the first one.
void AnnounceNeed();

using GenerationProgress = void (*)(std::string_view phase, int completed,
                                    int total, void* opaque);

[[nodiscard]] bool GenerateTextVideo(const GenerationRequest& request,
                                     const CancellationToken* cancellation,
                                     GenerationProgress progress,
                                     void* progress_opaque,
                                     GenerationTelemetry* telemetry,
                                     std::string* error = nullptr,
                                     GenerationCache* cache = nullptr);

[[nodiscard]] std::string GenerationTelemetryJson(
    const GenerationTelemetry& telemetry);

}  // namespace gufo::minimax_h3

#endif  // GUFO_MODELS_MINIMAX_H3_GENERATION_HPP_
