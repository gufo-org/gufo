#pragma once

// Experimental `audio_generation` capability: music, sound effects and foley
// from text, lyrics, a score, reference audio, a video or an image. Reach it
// through `gufo/ext/experimental/audio_generation.hpp`; it may change without
// an extension API record until it is promoted.

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "gufo/ext/options.hpp"
#include "src/ext/image.hpp"
#include "src/ext/media_support.hpp"
#include "src/ext/tts.hpp"

namespace gufo::ext::experimental {

/// Command whose manifest options reach `AudioGenerationRunnerOptions`.
inline constexpr std::string_view kAudioGenerationServeCommand =
    "serve audio-generation";

/// The route a request arrived on. One runner may serve both.
enum class AudioGenerationKind : std::uint8_t {
  /// `POST /v1/audio/music`.
  kMusic,
  /// `POST /v1/audio/sound-effects`: sound effects and foley.
  kSoundEffects,
};

/// What `AudioGenerationRequest::duration_seconds` means to a runner.
enum class AudioDurationControl : std::uint8_t {
  /// The output has the requested length. A request must give one, unless it
  /// carries a video: the host then asks for the video's length.
  kExact,
  /// The output ends where the model stops, at most the requested length.
  kMaximum,
  /// The model alone chooses the length; a request must not give one.
  kNone,
};

/// How the host decodes `AudioGenerationRequest::video` for the runner.
struct AudioVideoFormat {
  /// Frames per second to sample; 0 keeps the source rate.
  double fps{0.0};
  /// Largest frame size; the host scales down, keeping the aspect ratio. 0
  /// keeps the source size on that axis.
  int max_width{0};
  int max_height{0};
};

/// Request fields a runner accepts. The host rejects every field the runner
/// declares unsupported, and every required field a request omits, with HTTP
/// 400 naming the field before inference, so `Generate` never sees either.
struct AudioGenerationCapabilities {
  /// Routes the runner serves.
  bool music{true};
  bool sound_effects{false};
  /// Style or scene text.
  MediaSupport prompt{MediaSupport::kRequired};
  MediaSupport negative_prompt{MediaSupport::kUnsupported};
  /// Music route only. Empty lyrics mean instrumental.
  MediaSupport lyrics{MediaSupport::kUnsupported};
  /// Music route only: `bpm`, `key` and `beats_per_bar`, all or none.
  MediaSupport tempo_key_meter{MediaSupport::kUnsupported};
  /// Music route only.
  MediaSupport language{MediaSupport::kUnsupported};
  MediaSupport reference_audio{MediaSupport::kUnsupported};
  /// A video to score or to add sound to (foley).
  MediaSupport video{MediaSupport::kUnsupported};
  AudioVideoFormat video_format;
  /// A still image to condition on.
  MediaSupport image{MediaSupport::kUnsupported};
  /// Music route only: a symbolic score the runner plays instead of planning
  /// one, in one of `score_formats` (for example "abc").
  MediaSupport score{MediaSupport::kUnsupported};
  std::vector<std::string> score_formats;
  /// The runner returns the score it planned or played.
  bool score_output{false};
  /// The runner can stop after planning (`AudioGenerationRequest::plan_only`);
  /// requires `score_output`.
  bool plan_only{false};
  bool guidance{false};
  bool steps{false};
  bool seed{true};
  AudioDurationControl duration{AudioDurationControl::kExact};
  /// Longest output in seconds; 0 means the host's bound of one hour.
  double max_seconds{0.0};
  MediaRequestOptions request_options;
};

/// Frame-interleaved `[frames][channels]` float PCM at `sample_rate`.
using MediaAudio = TtsAudioBuffer;

struct AudioGenerationRequest {
  AudioGenerationKind kind{AudioGenerationKind::kMusic};
  std::string prompt;
  std::string negative_prompt;
  std::string lyrics;
  std::optional<std::string> language;
  std::optional<double> bpm;
  std::optional<std::string> key;
  std::optional<int> beats_per_bar;
  /// Meaning set by `AudioGenerationCapabilities::duration`.
  std::optional<double> duration_seconds;
  /// Empty when none was given.
  MediaAudio reference_audio;
  /// Decoded as `AudioGenerationCapabilities::video_format` asks.
  std::optional<MediaVideo> video;
  std::optional<ImageBuffer> image;
  /// Empty means the runner plans its own score.
  std::string score;
  std::string score_format;
  /// Stop after the score; `AudioGenerationResult::audio` stays empty.
  bool plan_only{false};
  std::optional<float> guidance;
  std::optional<int> steps;
  /// Empty means the runner's own default seed.
  std::optional<std::uint64_t> seed;
  /// Declared `request_options` the client gave, parsed to their types.
  ParsedOptions options;
};

enum class AudioGenerationFinish : std::uint8_t {
  kComplete,
  /// A generation budget ended a stage early; the audio still plays.
  kTruncated,
};

struct AudioGenerationResult {
  /// At `SampleRate()` with `Channels()` channels; empty for a plan-only
  /// request.
  MediaAudio audio;
  std::string score;
  std::string score_format;
  AudioGenerationFinish finish{AudioGenerationFinish::kComplete};
  /// The seed used, when the runner reports it.
  std::optional<std::uint64_t> seed;
  /// JSON object of provider timings and counters.
  std::string telemetry_json;
};

/// Abstract capability runner for audio generation models.
class AudioGenerationRunner {
public:
  virtual ~AudioGenerationRunner() = default;

  /// A cancelled generation fails with an error and no partial result.
  [[nodiscard]] virtual bool Generate(const AudioGenerationRequest& request,
                                      const CancellationCheck& is_cancelled,
                                      const MediaProgress& progress,
                                      AudioGenerationResult* result,
                                      std::string* error) = 0;

  [[nodiscard]] virtual AudioGenerationCapabilities Capabilities() const = 0;
  /// Provider-specific checks after the host applied `Capabilities()`; runs
  /// before the job is queued. Returning false answers HTTP 400; set `field`
  /// to the offending request field when there is one. The host decodes a
  /// video only once the job runs, so here a sent video is an empty
  /// `request.video` (no frames, fps 0). When the host then takes an exact
  /// duration from the decoded video, it calls this again with the frames
  /// and that duration; a refusal fails the job with `invalid_input`.
  [[nodiscard]] virtual bool ValidateRequest(
      const AudioGenerationRequest& request, std::string* field,
      std::string* error) const {
    (void)request;
    (void)field;
    (void)error;
    return true;
  }
  /// Output sample rate in Hz, in [1, 192000].
  [[nodiscard]] virtual std::uint32_t SampleRate() const = 0;
  [[nodiscard]] virtual std::uint32_t Channels() const { return 2; }
  /// Public model ID when the operator names none; empty uses the provider
  /// ID.
  [[nodiscard]] virtual std::string ModelId() const { return {}; }
  /// True after a failure left the device unusable.
  [[nodiscard]] virtual bool DeviceLost() const { return false; }
};

/// Model artifacts and validated manifest options for
/// `kAudioGenerationServeCommand`. Absent options keep the provider's own
/// defaults.
struct AudioGenerationRunnerOptions {
  std::string model_root;
  ParsedOptions options;
};

using AudioGenerationProbe = bool (*)(std::string_view model_root);
using AudioGenerationArtifactResolver = bool (*)(std::string_view model_root,
                                                 std::string* error);
using AudioGenerationRunnerFactory = std::unique_ptr<AudioGenerationRunner> (*)(
    const AudioGenerationRunnerOptions& options, std::string* error);

struct AudioGenerationProvider {
  std::string id;
  AudioGenerationProbe probe = nullptr;
  AudioGenerationArtifactResolver resolve = nullptr;
  AudioGenerationRunnerFactory create = nullptr;
};

/// A later registration with the same ID replaces the earlier one.
void RegisterAudioGenerationProvider(AudioGenerationProvider provider);
const AudioGenerationProvider* FindAudioGenerationProvider(std::string_view id);
const AudioGenerationProvider* ProbeAudioGenerationProvider(
    std::string_view model_root);

/// The host's check of a request against declared capabilities, before
/// inference. Returns false with the offending request field in `field` (for
/// example "bpm"), a message in `error` and the API error code in `code`:
/// "unsupported_parameter", "missing_parameter" or "invalid_value". Request
/// options are checked when the host parses them, not here.
[[nodiscard]] bool ValidateAudioGenerationRequest(
    const AudioGenerationCapabilities& capabilities,
    const AudioGenerationRequest& request, std::string* field,
    std::string* error, std::string* code = nullptr);

}  // namespace gufo::ext::experimental
