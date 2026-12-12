#pragma once

// Experimental `frame_postprocess` capability: image and video upscaling and
// frame interpolation, one frame step per call. Reach it through
// `gufo/ext/experimental/frame_postprocess.hpp`; it may change without an
// extension API record until it is promoted.
//
// The core owns everything around the step: decoding uploads, the frame rate
// schedule, encoding, and copying a video's audio track.

#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "gufo/ext/options.hpp"
#include "src/ext/image.hpp"
#include "src/ext/media_support.hpp"

namespace gufo::ext::experimental {

/// Command whose manifest options reach `FramePostprocessRunnerOptions`.
inline constexpr std::string_view kFramePostprocessServeCommand =
    "serve frame-postprocess";

struct FramePostprocessCapabilities {
  /// Integer factors `Upscale` produces, for example {4}; empty when the
  /// runner does not upscale. A request for another `scale` answers 400.
  std::vector<int> upscale_factors;
  /// The runner implements `Interpolate`.
  bool interpolate{false};
  /// Most intermediate times in one `Interpolate` call; 0 means no bound. The
  /// host splits larger schedules into several calls on the same pair.
  int max_interpolation_times{0};
  /// Largest input frame; 0 means no bound on that axis.
  int max_input_width{0};
  int max_input_height{0};
  MediaRequestOptions request_options;
};

/// Abstract capability runner for frame postprocessing models.
class FramePostprocessRunner {
public:
  virtual ~FramePostprocessRunner() = default;

  [[nodiscard]] virtual FramePostprocessCapabilities Capabilities() const = 0;

  /// Called before the first frame of each image or video with its input
  /// size, so a runner can plan buffers. Returning false fails the request.
  [[nodiscard]] virtual bool Prepare(int width, int height,
                                     const ParsedOptions& options,
                                     std::string* error) {
    (void)width;
    (void)height;
    (void)options;
    (void)error;
    return true;
  }

  /// Writes `input` scaled by `factor`, one of `upscale_factors`, to
  /// `output`: exactly `factor` times each dimension.
  [[nodiscard]] virtual bool Upscale(const ImageBuffer& input, int factor,
                                     const ParsedOptions& options,
                                     const CancellationCheck& is_cancelled,
                                     ImageBuffer* output, std::string* error) {
    (void)input;
    (void)factor;
    (void)options;
    (void)is_cancelled;
    (void)output;
    if (error)
      *error = "this model does not upscale";
    return false;
  }

  /// Writes one frame between `first` and `second` for each time in `times`,
  /// in order. Each time lies strictly between 0 (`first`) and 1 (`second`).
  /// Both inputs have the same size; outputs have it too.
  [[nodiscard]] virtual bool Interpolate(const ImageBuffer& first,
                                         const ImageBuffer& second,
                                         std::span<const float> times,
                                         const ParsedOptions& options,
                                         const CancellationCheck& is_cancelled,
                                         std::vector<ImageBuffer>* output,
                                         std::string* error) {
    (void)first;
    (void)second;
    (void)times;
    (void)options;
    (void)is_cancelled;
    (void)output;
    if (error)
      *error = "this model does not interpolate frames";
    return false;
  }

  /// Public model ID when the operator names none; empty uses the provider
  /// ID.
  [[nodiscard]] virtual std::string ModelId() const { return {}; }
  /// True after a failure left the device unusable.
  [[nodiscard]] virtual bool DeviceLost() const { return false; }
};

/// Model artifacts and validated manifest options for
/// `kFramePostprocessServeCommand`.
struct FramePostprocessRunnerOptions {
  std::string model_root;
  ParsedOptions options;
};

using FramePostprocessProbe = bool (*)(std::string_view model_root);
using FramePostprocessArtifactResolver = bool (*)(std::string_view model_root,
                                                  std::string* error);
using FramePostprocessRunnerFactory =
    std::unique_ptr<FramePostprocessRunner> (*)(
        const FramePostprocessRunnerOptions& options, std::string* error);

struct FramePostprocessProvider {
  std::string id;
  FramePostprocessProbe probe = nullptr;
  FramePostprocessArtifactResolver resolve = nullptr;
  FramePostprocessRunnerFactory create = nullptr;
};

/// A later registration with the same ID replaces the earlier one.
void RegisterFramePostprocessProvider(FramePostprocessProvider provider);
const FramePostprocessProvider* FindFramePostprocessProvider(
    std::string_view id);
const FramePostprocessProvider* ProbeFramePostprocessProvider(
    std::string_view model_root);

/// The frame times the core asks for when converting `source_frames` frames
/// at `source_fps` to `target_fps`: output frame k sits at source position
/// k * source_fps / target_fps. Each entry is one output frame: `index` is
/// the source frame at or before it and `time` its offset towards the next
/// source frame, 0 for a copy. The last output frame is at or before the last
/// source frame.
struct FrameScheduleEntry {
  std::size_t index{0};
  float time{0.0F};
};
[[nodiscard]] std::vector<FrameScheduleEntry> InterpolationSchedule(
    std::size_t source_frames, double source_fps, double target_fps);

}  // namespace gufo::ext::experimental
