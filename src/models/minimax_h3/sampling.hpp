#ifndef GUFO_MODELS_MINIMAX_H3_SAMPLING_HPP_
#define GUFO_MODELS_MINIMAX_H3_SAMPLING_HPP_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::minimax_h3 {

inline constexpr int kH3CanvasMultiple = 32;
/// Released canvas rule (diffusers modular_pipelines/minimax_h3
/// resolve_canvas_size): a 768-pixel short edge within a 768*1344 area budget,
/// over aspect ratios 1:4 to 4:1.
inline constexpr int kH3CanvasShortEdge = 768;
inline constexpr std::int64_t kH3CanvasPixelBudget = 768LL * 1344LL;
inline constexpr double kH3MinimumAspectRatio = 1.0 / 4.0;
inline constexpr double kH3MaximumAspectRatio = 4.0;
/// Largest canvas the rule can produce. Both axes round to the multiple after
/// the budget is applied, so a resolved canvas may exceed the budget; the
/// extreme is 1856x576 (+3.6%), found by sweeping the released rule.
inline constexpr std::int64_t kH3MaximumPixels = 1856LL * 576LL;
inline constexpr int kH3FramesPerSecond = 24;
inline constexpr int kH3AudioLatentFramesPerSecond = 40;
inline constexpr int kH3VaeSpatialRatio = 16;
/// The released 15-second maximum, 360 frames, on the VAE's 17n+5 grid.
inline constexpr int kH3MaximumFrames = 362;
inline constexpr int kH3MaximumEvaluations = 1000;

struct TemporalShape {
  int frames{0};
  int video_latent_frames{0};
  int audio_latent_frames{0};
};

struct GenerationGeometry {
  int width{0};
  int height{0};
  int latent_width{0};
  int latent_height{0};
  TemporalShape temporal;
};

[[nodiscard]] int AlignFrameCount(int requested_frames) noexcept;
[[nodiscard]] int VideoLatentFrameCount(int frame_count) noexcept;
// Rows of the packed sequence that the generated sound and video take.
[[nodiscard]] std::size_t TargetRows(
    const GenerationGeometry& geometry) noexcept;
[[nodiscard]] std::optional<GenerationGeometry> ResolveGenerationGeometry(
    int width, int height, int requested_frames, std::string* error = nullptr);

struct CanvasSize {
  int width{0};
  int height{0};
};

/// The released canvas rule for a display aspect ratio: the short edge starts
/// at `short_edge`, the area is capped at `max_pixels`, then both axes round
/// to the nearest `kH3CanvasMultiple` (Python round-half-to-even). Only the
/// ratio of `aspect_width` to `aspect_height` matters; pass either a ratio or
/// a keyframe's pixel size. Ratios outside 1:4..4:1 are rejected.
[[nodiscard]] std::optional<CanvasSize> ResolveCanvasSize(
    double aspect_width, double aspect_height, int short_edge,
    std::int64_t max_pixels, std::string* error = nullptr);

/// Size at which a reference image conditions a generation: a short edge of
/// 2048, also for smaller images, each side to the nearest multiple of 32.
inline constexpr int kH3ReferenceImageShortEdge = 2048;
[[nodiscard]] std::optional<CanvasSize> ResolveReferenceImageSize(
    int width, int height, std::string* error = nullptr);

struct SigmaSchedule {
  std::vector<float> video;
  std::vector<float> audio;

  [[nodiscard]] int evaluations() const noexcept {
    return video.empty() ? 0 : static_cast<int>(video.size()) - 1;
  }
};

[[nodiscard]] std::optional<SigmaSchedule> BuildServingSchedule(
    int evaluations, std::string* error = nullptr);

struct TimeRowSchedule {
  std::vector<std::uint32_t> video_rows;
  std::vector<std::uint32_t> audio_rows;
  // Empty when the sequence holds no keyframe or visual reference; otherwise
  // one row id per step holding max(video timestep,
  // kH3KeyframeConditionTimestep).
  std::vector<std::uint32_t> condition_rows;
  // The same for audio references, which hold kH3AudioConditionTimestep.
  std::vector<std::uint32_t> audio_condition_rows;
  std::uint32_t time_rows{0};
};

[[nodiscard]] std::optional<TimeRowSchedule> BuildTimeRowSchedule(
    const SigmaSchedule& schedule, std::string* error = nullptr);
// Adds the rows of the conditions a layout holds.
[[nodiscard]] std::optional<TimeRowSchedule> BuildConditionedTimeRowSchedule(
    const SigmaSchedule& schedule, bool visual_conditions,
    bool audio_conditions, std::string* error = nullptr);
// The timestep of every time row.
[[nodiscard]] std::vector<float> TimeRowValues(const SigmaSchedule& schedule,
                                               const TimeRowSchedule& rows);

struct Position3D {
  double temporal{0.0};
  double height{0.0};
  double width{0.0};
};

enum class SegmentKind : std::uint8_t {
  kText,
  kAudioTarget,
  kVideoTarget,
  kVideoCondition,
  kAudioCondition,
};

[[nodiscard]] std::string_view ToString(SegmentKind kind) noexcept;

struct LayoutSegment {
  std::size_t begin{0};
  std::size_t end{0};
  SegmentKind kind{SegmentKind::kText};
};

struct PackedLayout {
  std::vector<Position3D> positions;
  std::vector<LayoutSegment> segments;
  std::size_t text_rows{0};
  std::size_t audio_target_rows{0};
  std::size_t video_target_rows{0};
  std::size_t video_condition_rows{0};
  std::size_t audio_condition_rows{0};
  int video_latent_frames{0};
  int latent_height{0};
  int latent_width{0};
  int audio_latent_frames{0};

  [[nodiscard]] std::size_t rows() const noexcept { return positions.size(); }
  // Rows before the generated audio: text, then every condition. They hold
  // the same tokens in every step.
  [[nodiscard]] std::size_t prefix_rows() const noexcept {
    return text_rows + video_condition_rows + audio_condition_rows;
  }
};

[[nodiscard]] std::optional<PackedLayout> BuildTextOnlyLayout(
    std::size_t text_rows, const GenerationGeometry& geometry,
    std::string* error = nullptr);
// FL2VA keyframe anchors: extra leading video rows in the packed sequence,
// ordered [text | video-condition | audio | video-target]. anchor_temporal
// holds the fp64 rotary time of each anchor (packed order: first, then last)
// and every anchor occupies one full target-canvas frame grid.
[[nodiscard]] std::optional<PackedLayout> BuildKeyframeLayout(
    std::size_t text_rows, const GenerationGeometry& geometry,
    std::span<const double> anchor_temporal, std::string* error = nullptr);
// Anchors and visual references hold per-row timestep max(video timestep,
// 0.999) for the whole trajectory (reference keyframe_noise_aug level). Audio
// references are never noised.
inline constexpr float kH3KeyframeConditionTimestep = 0.999F;
inline constexpr float kH3AudioConditionTimestep = 1.0F;

// The latent shape of one Ref2VA reference. An image has one latent frame, an
// audio reference none; the audio latents of a video are its soundtrack.
// The longest sequence of text, references, sound and video together. Attention
// time grows with its square.
inline constexpr std::size_t kH3MaximumSequenceRows = 262'144;
[[nodiscard]] bool CheckSequenceRows(std::size_t rows,
                                     std::string* error = nullptr);

struct ReferenceShape {
  int video_latent_frames{0};
  int latent_height{0};
  int latent_width{0};
  int audio_latent_frames{0};
  bool still{false};
};

// Ref2VA references: [text | reference blocks | audio | video-target]. Blocks
// keep the request order. Each moves the shared audio/video clock on by the
// time it covers, and the soundtrack rows of a video come before its own.
[[nodiscard]] std::optional<PackedLayout> BuildReferenceLayout(
    std::size_t text_rows, const GenerationGeometry& geometry,
    std::span<const ReferenceShape> references, std::string* error = nullptr);
// Rotary times for the supported anchors given the text row count and the
// generated latent frame count, in packed order: first, then last. The
// last-anchor time reproduces the reference numpy pairwise sum exactly.
[[nodiscard]] std::optional<std::vector<double>> KeyframeAnchorTimes(
    std::size_t text_rows, int video_latent_frames, bool have_first,
    bool have_last, std::string* error = nullptr);
[[nodiscard]] std::optional<std::vector<std::uint32_t>> BuildModulationRowMap(
    const TimeRowSchedule& time_rows, int step, const PackedLayout& layout,
    std::span<const std::uint8_t> text_tags = {}, std::string* error = nullptr);
[[nodiscard]] std::string PackedLayoutSha256(const PackedLayout& layout);
[[nodiscard]] std::string ModulationRowMapSha256(
    std::span<const std::uint32_t> rows);

[[nodiscard]] bool PatchifyVideo(std::span<const float> latent, int channels,
                                 int time, int height, int width,
                                 std::span<float> rows,
                                 std::string* error = nullptr);
[[nodiscard]] bool UnpatchifyVideo(std::span<const float> rows, int channels,
                                   int time, int height, int width,
                                   std::span<float> latent,
                                   std::string* error = nullptr);
[[nodiscard]] bool PackAudio(std::span<const float> latent, int channels,
                             int time, std::span<float> rows,
                             std::string* error = nullptr);
[[nodiscard]] bool UnpackAudio(std::span<const float> rows, int channels,
                               int time, std::span<float> latent,
                               std::string* error = nullptr);

class NormalRng {
public:
  explicit NormalRng(std::uint64_t seed) noexcept;

  [[nodiscard]] std::uint32_t NextU32() noexcept;
  [[nodiscard]] float NextNormal() noexcept;
  void Fill(std::span<float> output) noexcept;

private:
  std::uint64_t state_{0};
  std::uint64_t increment_{0};
  float spare_{0.0F};
  bool has_spare_{false};
};

struct InitialNoise {
  std::vector<float> video;
  std::vector<float> audio;
  // FL2VA augmentation noise: one tensor per keyframe anchor (z_norm shape,
  // 24*latent_height*latent_width elements each), consumed from the request
  // stream BEFORE video and audio noise, in packed order.
  std::vector<std::vector<float>> conditions;
};

[[nodiscard]] std::optional<InitialNoise> BuildInitialNoise(
    std::uint64_t seed, std::size_t video_elements, int audio_channels,
    int audio_time, std::string* error = nullptr);
[[nodiscard]] std::optional<InitialNoise> BuildInitialNoise(
    std::uint64_t seed, const std::vector<std::size_t>& condition_elements,
    std::size_t video_elements, int audio_channels, int audio_time,
    std::string* error = nullptr);

struct EulerStepPlan {
  bool evaluate{false};
  int last_evaluated{-1};
  int previous_evaluated{-1};
  float video_sigma_from_timestep{0.0F};
  float audio_sigma_from_timestep{0.0F};
  float video_ratio{0.0F};
  float audio_ratio{0.0F};
  float video_extrapolation{0.0F};
  float audio_extrapolation{0.0F};
};

[[nodiscard]] float VelocityExtrapolationRatio(float current_sigma,
                                               float last_sigma,
                                               float previous_sigma,
                                               bool have_previous) noexcept;
[[nodiscard]] std::optional<std::vector<std::uint8_t>> BuildReuseSelection(
    int steps, int reuse_interval, std::string* error = nullptr);
[[nodiscard]] std::optional<std::vector<EulerStepPlan>> BuildEulerPlan(
    const SigmaSchedule& schedule, int reuse_interval,
    std::string* error = nullptr);

// sample_f32, last_f32, and previous_f32 must point to device memory.
// stream is a hipStream_t passed opaquely to keep the public host header free
// from ROCm headers. The update remains in device F32 between DiT evaluations.
[[nodiscard]] bool HipEulerUpdate(
    void* sample_f32, std::size_t sample_elements, std::size_t sample_offset,
    const void* last_f32, const void* previous_f32,
    std::size_t velocity_elements, float sigma_from_timestep, float ratio,
    float extrapolation, void* stream, std::string* error = nullptr);

}  // namespace gufo::minimax_h3

#endif  // GUFO_MODELS_MINIMAX_H3_SAMPLING_HPP_
