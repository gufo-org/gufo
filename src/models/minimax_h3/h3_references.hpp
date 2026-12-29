#ifndef GUFO_MODELS_MINIMAX_H3_H3_REFERENCES_HPP_
#define GUFO_MODELS_MINIMAX_H3_H3_REFERENCES_HPP_

// The images, videos and sounds that a Ref2VA prompt refers to: what they may
// be, and how they are prepared. An image goes to the prompt encoder and to
// the VisualVAE at a short edge of 2048; a video at 24 frames per second on
// the canvas of its own shape; sound only to the AudioVAE.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "src/models/minimax_h3/runtime.hpp"
#include "src/models/minimax_h3/vision_tower.hpp"

namespace gufo::minimax_h3 {

// MiniMax's published limits.
inline constexpr std::size_t kH3MaximumReferences = 12;
inline constexpr std::size_t kH3MaximumReferenceImages = 9;
inline constexpr std::size_t kH3MaximumReferenceVideos = 3;
inline constexpr std::size_t kH3MaximumReferenceSounds = 3;
inline constexpr double kH3MinimumClipSeconds = 2.0;
inline constexpr double kH3MaximumClipSeconds = 15.0;
inline constexpr double kH3MinimumVideoSeconds = 4.0;
inline constexpr double kH3MaximumVideoSeconds = 15.0;

enum class ReferenceKind : std::uint8_t { kImage, kVideo, kSound };

struct Reference {
  ReferenceKind kind{ReferenceKind::kImage};
  std::filesystem::path path;
  // Prepared picture size: multiples of 32. Zero for sound.
  int width{0};
  int height{0};
  // Length of the pictures of a video, or of a sound.
  double seconds{0.0};
  // Length of its sound, which may differ from that of a video's pictures.
  double sound_seconds{0.0};
  // Streams of a video or sound file; `audio_stream` is -1 without sound.
  int video_stream{-1};
  int audio_stream{-1};
  int audio_sample_rate{0};

  [[nodiscard]] bool HasSound() const noexcept { return audio_stream >= 0; }
};

// Reads what each file holds, by content, and applies the limits. The message
// names the file by its number, from 1.
[[nodiscard]] bool InspectReferences(
    std::span<const std::filesystem::path> paths,
    std::vector<Reference>* references, std::string* error = nullptr);

// The length of a video whose request names none, by the released rule: that of
// the only reference with sound, as `ResolveDurationFrames` reads it. Empty
// when not exactly one has sound; none, with an error, when no video can last
// that long.
[[nodiscard]] std::optional<std::string> ReferenceDuration(
    std::span<const Reference> references, std::string* error = nullptr);

struct PreparedReference {
  // `frames` RGB24 pictures of the reference's size; one for an image.
  std::string rgb24;
  int frames{0};
  // Stereo F32 at the AudioVAE's rate, channel-major. Empty for a video whose
  // soundtrack holds nothing.
  std::vector<float> sound;
};

// Decodes a reference for a generation of `target_frames`, which also bounds
// how much of a video or sound is used.
[[nodiscard]] bool PrepareReference(const Reference& reference,
                                    int target_frames,
                                    const CancellationToken* cancellation,
                                    PreparedReference* prepared,
                                    std::string* error = nullptr);

// Frames of a reference video that the VisualVAE encodes: the longest 17n+5 of
// them, at least 22.
[[nodiscard]] constexpr int ReferenceVideoFrames(int frames) noexcept {
  return (frames > 22 ? (frames - 5) / 17 : 1) * 17 + 5;
}

// The pairs of frames, two a second, that the prompt encoder sees of a video,
// and the times it is told, in seconds.
struct SampledFrames {
  std::vector<int> first;
  std::vector<int> second;
  std::vector<double> seconds;
};
[[nodiscard]] SampledFrames SampleReferenceVideo(int frames);

// Size at which `sampled_frames` pictures of a video enter the vision tower: a
// long video exceeds its budget and is scaled down.
struct VisionSize {
  int width{0};
  int height{0};
};
[[nodiscard]] VisionSize ReferenceVideoVisionSize(int width, int height,
                                                  int sampled_frames);

// Rows of the packed sequence that the references take in a generation of
// `target_frames`: their pictures in the prompt and their latents. Labels are
// left out, and a clip counts with the length its file declares.
[[nodiscard]] std::size_t ReferenceRows(std::span<const Reference> references,
                                        int target_frames);

// The vision tower's input for an image or for each pair of a video.
[[nodiscard]] bool BuildReferenceVision(const Reference& reference,
                                        const PreparedReference& prepared,
                                        std::vector<KeyframeVision>* visions,
                                        std::string* error = nullptr);

}  // namespace gufo::minimax_h3

#endif  // GUFO_MODELS_MINIMAX_H3_H3_REFERENCES_HPP_
