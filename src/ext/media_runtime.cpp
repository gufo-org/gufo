// Registries and host checks of the experimental media capabilities.
#include <algorithm>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

#include "src/ext/audio_generation.hpp"
#include "src/ext/frame_postprocess.hpp"
#include "src/ext/media_support.hpp"
#include "src/ext/object_generation.hpp"

namespace gufo::ext::experimental {
namespace {

template<typename Provider>
void Register(std::vector<Provider>& providers, Provider provider) {
  for (auto& existing : providers) {
    if (existing.id == provider.id) {
      existing = std::move(provider);
      return;
    }
  }
  providers.push_back(std::move(provider));
}

template<typename Provider>
const Provider* Find(const std::vector<Provider>& providers,
                     std::string_view id) {
  for (const auto& provider : providers) {
    if (provider.id == id)
      return &provider;
  }
  return nullptr;
}

template<typename Provider>
const Provider* Probe(const std::vector<Provider>& providers,
                      std::string_view model_root) {
  for (const auto& provider : providers) {
    if (provider.probe && provider.probe(model_root))
      return &provider;
  }
  return nullptr;
}

// Function-local statics: registration runs from generated code, never from
// static initializers, but tests may register before any other use.
std::vector<AudioGenerationProvider>& AudioProviders() {
  static std::vector<AudioGenerationProvider> providers;
  return providers;
}
std::vector<FramePostprocessProvider>& FrameProviders() {
  static std::vector<FramePostprocessProvider> providers;
  return providers;
}
std::vector<ObjectGenerationProvider>& ObjectProviders() {
  static std::vector<ObjectGenerationProvider> providers;
  return providers;
}

bool Fail(std::string_view name, std::string message, std::string* field,
          std::string* error) {
  if (field)
    *field = std::string(name);
  if (error)
    *error = std::move(message);
  return false;
}

}  // namespace

bool CheckMediaSupport(MediaSupport support, bool present,
                       std::string_view field, std::string* error) {
  if (present && support == MediaSupport::kUnsupported) {
    if (error)
      *error = "this model does not accept '" + std::string(field) + "'";
    return false;
  }
  if (!present && support == MediaSupport::kRequired) {
    if (error)
      *error = "this model requires '" + std::string(field) + "'";
    return false;
  }
  return true;
}

void RegisterAudioGenerationProvider(AudioGenerationProvider provider) {
  Register(AudioProviders(), std::move(provider));
}
const AudioGenerationProvider* FindAudioGenerationProvider(
    std::string_view id) {
  return Find(AudioProviders(), id);
}
const AudioGenerationProvider* ProbeAudioGenerationProvider(
    std::string_view model_root) {
  return Probe(AudioProviders(), model_root);
}

void RegisterFramePostprocessProvider(FramePostprocessProvider provider) {
  Register(FrameProviders(), std::move(provider));
}
const FramePostprocessProvider* FindFramePostprocessProvider(
    std::string_view id) {
  return Find(FrameProviders(), id);
}
const FramePostprocessProvider* ProbeFramePostprocessProvider(
    std::string_view model_root) {
  return Probe(FrameProviders(), model_root);
}

void RegisterObjectGenerationProvider(ObjectGenerationProvider provider) {
  Register(ObjectProviders(), std::move(provider));
}
const ObjectGenerationProvider* FindObjectGenerationProvider(
    std::string_view id) {
  return Find(ObjectProviders(), id);
}
const ObjectGenerationProvider* ProbeObjectGenerationProvider(
    std::string_view model_root) {
  return Probe(ObjectProviders(), model_root);
}

bool ValidateAudioGenerationRequest(
    const AudioGenerationCapabilities& capabilities,
    const AudioGenerationRequest& request, std::string* field,
    std::string* error) {
  const bool music = request.kind == AudioGenerationKind::kMusic;
  if (music ? !capabilities.music : !capabilities.sound_effects) {
    return Fail("model",
                std::string("this model does not generate ") +
                    (music ? "music" : "sound effects"),
                field, error);
  }
  const auto check = [&](MediaSupport support, bool present,
                         std::string_view name) {
    std::string message;
    if (CheckMediaSupport(support, present, name, &message))
      return true;
    return Fail(name, std::move(message), field, error);
  };
  if (!check(capabilities.prompt, !request.prompt.empty(), "prompt") ||
      !check(capabilities.negative_prompt, !request.negative_prompt.empty(),
             "negative_prompt") ||
      !check(capabilities.reference_audio,
             !request.reference_audio.samples.empty(), "reference_audio") ||
      !check(capabilities.video, request.video.has_value(), "video") ||
      !check(capabilities.image, request.image.has_value(), "image"))
    return false;
  // Musical fields belong to the music route; a sound effect request that
  // names one never reaches here.
  if (music) {
    if (!check(capabilities.lyrics, !request.lyrics.empty(), "lyrics") ||
        !check(capabilities.language, request.language.has_value(),
               "language") ||
        !check(capabilities.score, !request.score.empty(), "score"))
      return false;
    const bool bpm = request.bpm.has_value();
    const bool key = request.key.has_value();
    const bool meter = request.beats_per_bar.has_value();
    if (capabilities.tempo_key_meter == MediaSupport::kUnsupported) {
      if (bpm || key || meter)
        return check(MediaSupport::kUnsupported, true,
                     bpm ? "bpm" : (key ? "key" : "beats_per_bar"));
    } else if (bpm || key || meter ||
               capabilities.tempo_key_meter == MediaSupport::kRequired) {
      if (!bpm)
        return Fail("bpm", "bpm, key and beats_per_bar go together", field,
                    error);
      if (!key)
        return Fail("key", "bpm, key and beats_per_bar go together", field,
                    error);
      if (!meter)
        return Fail("beats_per_bar", "bpm, key and beats_per_bar go together",
                    field, error);
    }
    if (bpm && !(*request.bpm > 0.0 && std::isfinite(*request.bpm)))
      return Fail("bpm", "bpm must be positive", field, error);
    if (meter && *request.beats_per_bar <= 0)
      return Fail("beats_per_bar", "beats_per_bar must be positive", field,
                  error);
    if (!request.score.empty() &&
        std::ranges::find(capabilities.score_formats, request.score_format) ==
            capabilities.score_formats.end())
      return Fail("score_format",
                  "unsupported score_format '" + request.score_format + "'",
                  field, error);
    if (request.plan_only && !capabilities.plan_only)
      return check(MediaSupport::kUnsupported, true, "plan_only");
  } else {
    const char* musical = !request.lyrics.empty()  ? "lyrics"
                          : request.language       ? "language"
                          : request.bpm            ? "bpm"
                          : request.key            ? "key"
                          : request.beats_per_bar  ? "beats_per_bar"
                          : !request.score.empty() ? "score"
                          : request.plan_only      ? "plan_only"
                                                   : nullptr;
    if (musical != nullptr)
      return Fail(musical, "musical fields belong to /v1/audio/music", field,
                  error);
  }
  if (request.guidance && !capabilities.guidance)
    return check(MediaSupport::kUnsupported, true, "guidance");
  if (request.steps && !capabilities.steps)
    return check(MediaSupport::kUnsupported, true, "steps");
  if (request.steps && *request.steps <= 0)
    return Fail("steps", "steps must be positive", field, error);
  if (request.seed && !capabilities.seed)
    return check(MediaSupport::kUnsupported, true, "seed");
  if (request.duration_seconds) {
    const double seconds = *request.duration_seconds;
    if (capabilities.duration == AudioDurationControl::kNone)
      return check(MediaSupport::kUnsupported, true, "duration");
    if (!(seconds > 0.0) || !std::isfinite(seconds))
      return Fail("duration", "duration must be positive", field, error);
    // Without a declared bound the host still caps what a client can ask
    // the runner to allocate.
    constexpr double kHostMaxSeconds = 3600.0;
    const double limit =
        capabilities.max_seconds > 0.0
            ? std::min(capabilities.max_seconds, kHostMaxSeconds)
            : kHostMaxSeconds;
    if (seconds > limit)
      return Fail(
          "duration",
          "duration must be at most " + std::to_string(limit) + " seconds",
          field, error);
  } else if (capabilities.duration == AudioDurationControl::kExact &&
             !request.video && !request.plan_only) {
    return Fail("duration", "this model requires 'duration'", field, error);
  }
  return true;
}

std::vector<FrameScheduleEntry> InterpolationSchedule(std::size_t source_frames,
                                                      double source_fps,
                                                      double target_fps) {
  std::vector<FrameScheduleEntry> schedule;
  if (source_frames == 0 || !(source_fps > 0.0) || !(target_fps > 0.0))
    return schedule;
  const double step = source_fps / target_fps;
  const double last = static_cast<double>(source_frames - 1);
  // Exact multiples land on source frames; the epsilon absorbs the rounding
  // of k * step so a 2x schedule copies every other frame exactly.
  constexpr double kEpsilon = 1e-6;
  for (std::size_t k = 0;; ++k) {
    const double position = static_cast<double>(k) * step;
    if (position > last + kEpsilon)
      break;
    double index = std::floor(position + kEpsilon);
    double time = position - index;
    if (time < kEpsilon)
      time = 0.0;
    if (index >= last) {
      index = last;
      time = 0.0;
    }
    schedule.push_back({.index = static_cast<std::size_t>(index),
                        .time = static_cast<float>(time)});
  }
  return schedule;
}

}  // namespace gufo::ext::experimental
