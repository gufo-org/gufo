#include "src/models/minimax_h3/h3_references.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <exception>
#include <fstream>
#include <string_view>
#include <utility>

#include "src/models/minimax_h3/audio_vae.hpp"
#include "src/models/minimax_h3/conditioning.hpp"
#include "src/models/minimax_h3/image_processor.hpp"
#include "src/models/minimax_h3/media.hpp"
#include "src/models/minimax_h3/sampling.hpp"

namespace gufo::minimax_h3 {
namespace {

bool SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
  return false;
}

// How often the prompt encoder looks at a video, and how many frames it merges.
constexpr int kSampleStride = kH3FramesPerSecond / 2;
constexpr int kTemporalPatch = 2;
// The size limits of FL2VA/processor/video_preprocessor_config.json, over all
// sampled frames of one video.
constexpr std::int64_t kVideoMinimumPixels = 4096;
constexpr std::int64_t kVideoMaximumPixels = 25165824;
// A clip of 15 seconds may last a little longer: this model's own have 362
// frames, 15.08 seconds.
constexpr double kClipTolerance = 0.1;

bool IsImageFile(const std::filesystem::path& path) {
  std::array<char, 12> head{};
  std::ifstream file(path, std::ios::binary);
  file.read(head.data(), head.size());
  const std::string_view bytes(head.data(),
                               static_cast<std::size_t>(file.gcount()));
  return bytes.starts_with("\x89PNG") || bytes.starts_with("\xFF\xD8\xFF") ||
         (bytes.starts_with("RIFF") && bytes.ends_with("WEBP"));
}

bool CheckClipSeconds(double seconds, std::string* error) {
  if (seconds >= kH3MinimumClipSeconds - kClipTolerance &&
      seconds <= kH3MaximumClipSeconds + kClipTolerance) {
    return true;
  }
  return SetError(error, "a clip must last 2 to 15 seconds");
}

bool InspectReference(const std::filesystem::path& path, Reference* reference,
                      std::string* error) {
  *reference = {};
  reference->path = path;
  std::error_code filesystem_error;
  if (!std::filesystem::is_regular_file(path, filesystem_error)) {
    return SetError(error, "cannot read " + path.string());
  }
  if (IsImageFile(path)) {
    core::Image image;
    if (!DecodeKeyframe(path, &image, error)) {
      return false;
    }
    const auto size = ResolveReferenceImageSize(
        static_cast<int>(image.width), static_cast<int>(image.height), error);
    if (!size.has_value()) {
      return false;
    }
    reference->kind = ReferenceKind::kImage;
    reference->width = size->width;
    reference->height = size->height;
    return true;
  }
  ClipProbe probe;
  std::string reason;
  if (!ProbeClip(path, &probe, &reason)) {
    return SetError(error, reason.starts_with("not a readable")
                               ? "not a readable PNG, JPEG, WebP, MP4, MOV, "
                                 "Matroska, WebM, WAV, MP3, FLAC or Ogg file"
                               : reason);
  }
  reference->audio_stream = probe.audio_stream;
  reference->audio_sample_rate = probe.audio_sample_rate;
  reference->sound_seconds = probe.audio_seconds;
  if (probe.video_stream < 0) {
    reference->kind = ReferenceKind::kSound;
    reference->seconds = probe.audio_seconds;
    return CheckClipSeconds(reference->seconds, error);
  }
  const auto canvas =
      ResolveCanvasSize(probe.display_width, probe.display_height,
                        kH3CanvasShortEdge, kH3CanvasPixelBudget, error);
  if (!canvas.has_value()) {
    return false;
  }
  reference->kind = ReferenceKind::kVideo;
  reference->video_stream = probe.video_stream;
  reference->width = canvas->width;
  reference->height = canvas->height;
  reference->seconds = probe.video_seconds;
  return CheckClipSeconds(reference->seconds, error);
}

}  // namespace

bool InspectReferences(std::span<const std::filesystem::path> paths,
                       std::vector<Reference>* references, std::string* error) {
  if (references == nullptr) {
    return SetError(error, "invalid MiniMax H3 reference arguments");
  }
  references->clear();
  if (paths.empty() || paths.size() > kH3MaximumReferences) {
    return SetError(error, "MiniMax H3 takes 1 to 12 references");
  }
  std::array<std::size_t, 3> counts{};
  std::array<double, 3> seconds{};
  for (const std::filesystem::path& path : paths) {
    Reference reference;
    std::string reason;
    if (!InspectReference(path, &reference, &reason)) {
      return SetError(error, "reference " +
                                 std::to_string(references->size() + 1) + ": " +
                                 reason);
    }
    const auto kind = static_cast<std::size_t>(reference.kind);
    ++counts[kind];
    seconds[kind] += reference.seconds;
    references->push_back(std::move(reference));
  }
  const auto [images, videos, sounds] = counts;
  if (images > kH3MaximumReferenceImages ||
      videos > kH3MaximumReferenceVideos ||
      sounds > kH3MaximumReferenceSounds) {
    return SetError(error,
                    "MiniMax H3 takes at most 9 images, 3 videos and 3 sounds "
                    "as references");
  }
  if (std::ranges::any_of(seconds, [](double total) {
        return total > kH3MaximumClipSeconds + kClipTolerance;
      })) {
    return SetError(error,
                    "the reference videos, and likewise the sounds, may last "
                    "15 seconds in total");
  }
  if (images + videos == 0) {
    return SetError(error,
                    "a reference sound needs an image or a video beside it");
  }
  return true;
}

std::optional<std::string> ReferenceDuration(
    std::span<const Reference> references, std::string* error) {
  if (std::ranges::count_if(references, &Reference::HasSound) != 1) {
    return std::string();
  }
  const double seconds =
      std::ranges::find_if(references, &Reference::HasSound)->sound_seconds;
  const auto text = [](double value) {
    std::array<char, 32> digits{};
    const auto end = std::to_chars(digits.data(), digits.data() + digits.size(),
                                   std::round(value * 1e6) / 1e6)
                         .ptr;
    return std::string(digits.data(), end);
  };
  if (seconds < kH3MinimumVideoSeconds ||
      seconds > kH3MaximumVideoSeconds + kClipTolerance) {
    SetError(error, "the reference sound lasts " + text(seconds) +
                        " seconds and a video 4 to 15, so the request must "
                        "give the video's length");
    return std::nullopt;
  }
  return text(std::min(seconds, kH3MaximumVideoSeconds));
}

bool PrepareReference(const Reference& reference, int target_frames,
                      const CancellationToken* cancellation,
                      PreparedReference* prepared, std::string* error) {
  if (prepared == nullptr || target_frames <= 0) {
    return SetError(error, "invalid MiniMax H3 reference arguments");
  }
  *prepared = {};
  if (reference.kind == ReferenceKind::kImage) {
    core::Image image;
    std::vector<std::uint8_t> pixels;
    if (!DecodeKeyframe(reference.path, &image, error) ||
        !image_processor::PrepareKeyframe(
            image, reference.width, reference.height,
            image_processor::KeyframeFit::kStretch, &pixels, error)) {
      return false;
    }
    prepared->rgb24.assign(pixels.begin(), pixels.end());
    prepared->frames = 1;
    return true;
  }
  if (reference.kind == ReferenceKind::kVideo &&
      !DecodeClipFrames(reference.path, reference.video_stream, reference.width,
                        reference.height, target_frames, cancellation,
                        &prepared->rgb24, &prepared->frames, error)) {
    return false;
  }
  // The first group of latents needs that many. A file can declare more than it
  // holds.
  if (reference.kind == ReferenceKind::kVideo &&
      prepared->frames < ReferenceVideoFrames(prepared->frames)) {
    return SetError(error,
                    "a reference video must hold at least 22 frames at "
                    "24 per second, not " +
                        std::to_string(prepared->frames));
  }
  if (reference.HasSound()) {
    // The released pipeline extracts the sound of a video at 44.1 kHz and
    // keeps the rate of a sound file; one more step reaches the AudioVAE's.
    const bool video = reference.kind == ReferenceKind::kVideo;
    const int rate = video ? 44100 : reference.audio_sample_rate;
    if (!DecodeClipSound(
            reference.path, reference.audio_stream, rate, video,
            static_cast<double>(target_frames) / kH3FramesPerSecond,
            cancellation, &prepared->sound, error)) {
      return false;
    }
    if (prepared->sound.empty()) {
      // A video may have a soundtrack without sound where it is used.
      return video || SetError(error, "a reference sound file holds no sound");
    }
    if (rate != kH3AudioVaeSampleRate) {
      prepared->sound =
          ResampleSound(prepared->sound, kH3AudioVaeStereoChannels, rate,
                        kH3AudioVaeSampleRate);
    }
  }
  return true;
}

SampledFrames SampleReferenceVideo(int frames) {
  SampledFrames sampled;
  const int count = (std::max(frames, 1) - 1) / kSampleStride + 1;
  for (int index = 0; index < count; index += kTemporalPatch) {
    const int next = std::min(index + 1, count - 1);
    sampled.first.push_back(index * kSampleStride);
    sampled.second.push_back(next * kSampleStride);
    sampled.seconds.push_back((index / 2.0 + next / 2.0) / 2.0);
  }
  return sampled;
}

VisionSize ReferenceVideoVisionSize(int width, int height, int sampled_frames) {
  // transformers' smart_resize for videos; both sides are multiples of 32.
  constexpr int kMultiple = kH3CanvasMultiple;
  const auto frames =
      static_cast<std::int64_t>(std::nearbyint(sampled_frames / 2.0)) * 2;
  const std::int64_t pixels = frames * width * height;
  const double exact = static_cast<double>(sampled_frames) * height * width;
  if (pixels > kVideoMaximumPixels) {
    const double shrink = std::sqrt(exact / kVideoMaximumPixels);
    const auto fit = [&](int side) {
      return std::max(
          kMultiple,
          static_cast<int>(std::floor(side / shrink / kMultiple)) * kMultiple);
    };
    return {.width = fit(width), .height = fit(height)};
  }
  if (pixels < kVideoMinimumPixels) {
    const double grow = std::sqrt(kVideoMinimumPixels / exact);
    const auto fit = [&](int side) {
      return static_cast<int>(std::ceil(side * grow / kMultiple)) * kMultiple;
    };
    return {.width = fit(width), .height = fit(height)};
  }
  return {.width = width, .height = height};
}

std::size_t ReferenceRows(std::span<const Reference> references,
                          int target_frames) {
  // Both the vision tower and the transformer merge 32x32 pixels to a row.
  const auto cells = [](int width, int height) {
    return static_cast<std::size_t>(width / kH3CanvasMultiple) *
           static_cast<std::size_t>(height / kH3CanvasMultiple);
  };
  const double target_seconds =
      static_cast<double>(target_frames) / kH3FramesPerSecond;
  std::size_t rows = 0;
  for (const Reference& reference : references) {
    const std::size_t picture = cells(reference.width, reference.height);
    if (reference.kind == ReferenceKind::kImage) {
      rows += 2U * picture;
    }
    if (reference.kind == ReferenceKind::kVideo) {
      const int frames = std::clamp(
          static_cast<int>(std::ceil(reference.seconds * kH3FramesPerSecond)),
          1, target_frames);
      const SampledFrames sampled = SampleReferenceVideo(frames);
      const VisionSize size = ReferenceVideoVisionSize(
          reference.width, reference.height, (frames - 1) / kSampleStride + 1);
      rows += sampled.first.size() * cells(size.width, size.height) +
              static_cast<std::size_t>(
                  VisualLatentFrames(ReferenceVideoFrames(frames))) *
                  picture;
    }
    if (reference.HasSound()) {
      const double seconds = std::min(reference.seconds, target_seconds);
      rows += 2U * static_cast<std::size_t>(
                       std::ceil(seconds * kH3AudioLatentFramesPerSecond));
    }
  }
  return rows;
}

bool BuildReferenceVision(const Reference& reference,
                          const PreparedReference& prepared,
                          std::vector<KeyframeVision>* visions,
                          std::string* error) {
  const std::size_t frame_bytes =
      static_cast<std::size_t>(reference.width) * reference.height * 3U;
  if (visions == nullptr || frame_bytes == 0 || prepared.frames <= 0 ||
      prepared.rgb24.size() != frame_bytes * prepared.frames) {
    return SetError(error, "invalid MiniMax H3 reference pictures");
  }
  const auto frame = [&](int index) {
    return std::span(
        reinterpret_cast<const std::uint8_t*>(prepared.rgb24.data()) +
            index * frame_bytes,
        frame_bytes);
  };
  if (reference.kind == ReferenceKind::kImage) {
    visions->emplace_back();
    return image_processor::BuildVision(frame(0), frame(0), reference.width,
                                        reference.height, &visions->back(),
                                        error);
  }
  const SampledFrames sampled = SampleReferenceVideo(prepared.frames);
  const int count = (prepared.frames - 1) / kSampleStride + 1;
  if (count < kTemporalPatch) {
    return SetError(error, "a reference video needs at least 13 frames");
  }
  const VisionSize size =
      ReferenceVideoVisionSize(reference.width, reference.height, count);
  const bool resized =
      size.width != reference.width || size.height != reference.height;
  for (std::size_t pair = 0; pair < sampled.first.size(); ++pair) {
    visions->emplace_back();
    std::array<std::span<const std::uint8_t>, 2> pictures{
        frame(sampled.first[pair]), frame(sampled.second[pair])};
    std::array<std::vector<std::uint8_t>, 2> storage;
    if (resized) {
      for (std::size_t index = 0; index < pictures.size(); ++index) {
        storage[index] = image_processor::ResizeBicubic(
            pictures[index], reference.width, reference.height, size.width,
            size.height);
        pictures[index] = storage[index];
      }
    }
    if (!image_processor::BuildVision(pictures[0], pictures[1], size.width,
                                      size.height, &visions->back(), error)) {
      return false;
    }
  }
  return true;
}

}  // namespace gufo::minimax_h3
