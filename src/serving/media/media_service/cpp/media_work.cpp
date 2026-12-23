// The work of the media jobs: the runner, its inputs and its results, which
// the gufo-media-service crate reaches through the callbacks here.
#include <gufo/media_service.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/formats/json/cpp/json.hpp"
#include "src/serving/launch/serve_host/cpp/lent_check.hpp"
#include "src/serving/media/media_service/cpp/media_abi.hpp"
#include "src/serving/media/media_service/cpp/media_service.hpp"

namespace gufo::server {
namespace {

namespace experimental = ext::experimental;

/// Lends a runner the progress callback of one job, as `LentCheck` lends the
/// check: a copy the runner keeps does nothing once this object is gone, and
/// returns false as for a cancelled job.
class LentProgress {
public:
  explicit LentProgress(MediaJobContext* job)
      : state_(std::make_shared<State>()) {
    state_->job = job;
  }
  /// Waits for a report that runs on another thread.
  ~LentProgress() {
    state_->over = true;
    const std::unique_lock lock(state_->mutex);
    state_->job = nullptr;
  }
  LentProgress(const LentProgress&) = delete;
  LentProgress& operator=(const LentProgress&) = delete;

  [[nodiscard]] experimental::MediaProgress get() const {
    return [state = state_](std::string_view phase, std::uint64_t completed,
                            std::uint64_t total) {
      if (state->over)
        return false;
      const std::shared_lock lock(state->mutex);
      return state->job != nullptr &&
             state->job->Progress(phase, completed, total);
    };
  }

private:
  struct State {
    std::atomic<bool> over{false};
    std::shared_mutex mutex;
    MediaJobContext* job{nullptr};
  };
  std::shared_ptr<State> state_;
};

/// One call into the library, the context of all its callbacks.
struct Work {
  Work(MediaService& owner, MediaJobContext* running,
       const ext::CancellationCheck* check = nullptr)
      : service(owner),
        job(running),
        is_cancelled(check),
        lent(std::make_unique<LentCheck>(
            check != nullptr ? *check : ext::CancellationCheck([running] {
              return running->cancelled();
            }))),
        progress(std::make_unique<LentProgress>(running)) {}

  MediaService& service;
  /// Null for a synchronous image.
  MediaJobContext* job;
  /// Asked while a synchronous image waits for the runner.
  const ext::CancellationCheck* is_cancelled;
  /// What the runner and FFmpeg poll; they may keep a copy.
  std::unique_ptr<LentCheck> lent;
  /// What the runner reports to; it may keep a copy as well.
  std::unique_ptr<LentProgress> progress;
  std::unique_lock<std::timed_mutex> held;
  /// The runner's telemetry, when it reports any.
  std::string telemetry;
  ServeSink sink;
  core::ffi::CallbackFailure failure;

  [[nodiscard]] bool Lock() {
    std::unique_lock lock(service.runner_mutex(), std::defer_lock);
    if (is_cancelled == nullptr) {
      lock.lock();
    } else {
      // A video job holds the runner for its whole clip. Wait for it, but
      // stop when the client goes away or the server stops, so a waiting
      // request never holds a connection or shutdown for the rest of that
      // job.
      while (!lock.try_lock()) {
        if (*is_cancelled && (*is_cancelled)())
          return false;
        if (lock.try_lock_for(std::chrono::milliseconds(10)))
          break;
      }
    }
    held = std::move(lock);
    return true;
  }

  bool Finish(GufoMediaStatus status, std::string* error) const {
    failure.Rethrow();
    sink.failure.Rethrow();
    if (status == GUFO_MEDIA_RAISED)
      throw std::logic_error("Rust media service failed internally");
    if (status != GUFO_MEDIA_OK && error)
      *error = SinkText(sink);
    return status == GUFO_MEDIA_OK;
  }
};

/// Runs `body(state, &error)` for a callback that returns a GufoMediaStatus.
template<typename State, typename Body>
int Step(void* context, GufoServeWriteFn set_error, void* error_ctx,
         Body&& body) noexcept {
  return core::ffi::Call<State>(context, static_cast<int>(GUFO_MEDIA_RAISED),
                                [&](State& state) {
                                  std::string error;
                                  if (body(state, &error))
                                    return static_cast<int>(GUFO_MEDIA_OK);
                                  WriteText(set_error, error_ctx, error);
                                  return static_cast<int>(GUFO_MEDIA_FAILED);
                                });
}

GufoMediaTask Task(Work& work, const std::string& directory) {
  return {
      .context = &work,
      .directory = ServeBytes(directory),
      .cancelled =
          [](void* context) noexcept {
            return core::ffi::Call<Work>(context, true, [](Work& self) {
              return self.job->cancelled();
            });
          },
      .progress =
          [](void* context, GufoServeBytes phase, std::uint64_t completed,
             std::uint64_t total) noexcept {
            return core::ffi::Call<Work>(context, false, [&](Work& self) {
              return self.job->Progress(ServeText(phase), completed, total);
            });
          },
      .publish =
          [](void* context, GufoServeBytes name,
             GufoServeBytes media_type) noexcept {
            core::ffi::Call<Work>(context, [&](Work& self) {
              self.job->Publish(std::string(ServeText(name)),
                                std::string(ServeText(media_type)));
            });
          },
      .set_error_code =
          [](void* context, GufoServeBytes code) noexcept {
            core::ffi::Call<Work>(context, [&](Work& self) {
              self.job->SetErrorCode(std::string(ServeText(code)));
            });
          },
      .set_metadata =
          [](void* context, const GufoMediaMember* members,
             std::size_t count) noexcept {
            core::ffi::Call<Work>(context, [&](Work& self) {
              auto metadata = json::Value::object();
              for (const auto& member : std::span(members, count)) {
                auto& value = metadata[std::string(ServeText(member.name))];
                if (member.is_number)
                  value = member.number;
                else
                  value = std::string(ServeText(member.text));
              }
              self.job->SetMetadata(metadata);
            });
          },
  };
}

GufoMediaCodec Codec(Work& work) {
  return {
      .context = &work,
      .limits = MediaLimits(work.service.video_limits()),
      .decode =
          [](void* context, GufoServeBytes input,
             const GufoMediaDecodeOptions* options, GufoServeBytes raw,
             GufoMediaVideoInfo* info, GufoServeWriteFn set_error,
             void* error_ctx) noexcept {
            return Step<Work>(
                context, set_error, error_ctx,
                [&](Work& self, std::string* error) {
                  MediaVideoInfo decoded;
                  const auto& limits = options->limits;
                  if (!self.service.video_io().Decode(
                          ServePathOf(input),
                          {.fps = options->fps,
                           .max_width = options->max_width,
                           .max_height = options->max_height,
                           .limits =
                               {.max_frames =
                                    static_cast<std::size_t>(limits.max_frames),
                                .max_frame_pixels = limits.max_frame_pixels,
                                .max_total_pixels = limits.max_total_pixels}},
                          ServePathOf(raw), &decoded, error, self.lent->get()))
                    return false;
                  *info = {.width = decoded.width,
                           .height = decoded.height,
                           .fps = decoded.fps,
                           .frames = decoded.frames,
                           .has_audio = decoded.has_audio};
                  return true;
                });
          },
      .encode =
          [](void* context, GufoServeBytes raw, std::int32_t width,
             std::int32_t height, double fps, GufoServeBytes audio_source,
             GufoServeBytes output, GufoServeWriteFn set_error,
             void* error_ctx) noexcept {
            return Step<Work>(context, set_error, error_ctx,
                              [&](Work& self, std::string* error) {
                                return self.service.video_io().Encode(
                                    ServePathOf(raw), width, height, fps,
                                    ServePathOf(audio_source),
                                    ServePathOf(output), error,
                                    self.lent->get());
                              });
          },
      .replace_audio =
          [](void* context, GufoServeBytes video, GufoServeBytes wav,
             GufoServeBytes output, GufoServeWriteFn set_error,
             void* error_ctx) noexcept {
            return Step<Work>(context, set_error, error_ctx,
                              [&](Work& self, std::string* error) {
                                return self.service.video_io().ReplaceAudio(
                                    ServePathOf(video), ServePathOf(wav),
                                    ServePathOf(output), error,
                                    self.lent->get());
                              });
          },
  };
}

GufoMediaTurn Turn(Work& work) {
  return {
      .context = &work,
      .lock =
          [](void* context) noexcept {
            return core::ffi::Call<Work>(
                context, false, [](Work& self) { return self.Lock(); });
          },
      // Not guarded: an earlier failure must not keep the runner locked.
      .unlock =
          [](void* context) noexcept {
            static_cast<Work*>(context)->held = {};
          },
  };
}

// Telemetry the runner reported, when it is a JSON object.
void SetTelemetry(void* context) noexcept {
  core::ffi::Call<Work>(context, [](Work& self) {
    if (self.telemetry.empty())
      return;
    json::Value value;
    try {
      value = json::parse(self.telemetry);
    } catch (const std::exception&) {
      return;
    }
    if (!value.is_object())
      return;
    auto members = json::Value::object();
    members["telemetry"] = std::move(value);
    self.job->SetMetadata(members);
  });
}

struct AudioWork : Work {
  AudioJob input;
  experimental::MediaVideo video{};
  experimental::AudioGenerationResult result{};
};

struct ObjectWork : Work {
  const experimental::ObjectGenerationRequest& request;
  experimental::ObjectGenerationResult result{};
};

struct FramesWork : Work {
  const ext::ParsedOptions& options;
  /// The frame `Upscale` scales and `Interpolate` ends at.
  const ext::ImageBuffer* input;
  ext::ImageBuffer current{};
  ext::ImageBuffer previous{};
  std::vector<ext::ImageBuffer> produced{};
  std::vector<GufoMediaFrame> views{};
  std::vector<experimental::FrameScheduleEntry> schedule{};
  ext::ImageBuffer output{};
};

GufoMediaFrame Frame(const ext::ImageBuffer& image) {
  return {.width = image.width,
          .height = image.height,
          .rgba = {image.rgba.data(), image.rgba.size()}};
}

std::size_t FrameBytes(int width, int height) {
  return static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 4;
}

// The schedule crosses as it is.
static_assert(sizeof(experimental::FrameScheduleEntry) ==
              sizeof(GufoMediaScheduled));
static_assert(offsetof(experimental::FrameScheduleEntry, index) ==
              offsetof(GufoMediaScheduled, index));
static_assert(offsetof(experimental::FrameScheduleEntry, time) ==
              offsetof(GufoMediaScheduled, time));

GufoMediaFrames Frames(FramesWork& work) {
  const auto& capabilities = work.service.frame_capabilities();
  return {
      .turn = Turn(work),
      .max_width = capabilities.max_input_width,
      .max_height = capabilities.max_input_height,
      .max_times = capabilities.max_interpolation_times,
      .frame = [](void* context, std::int32_t width,
                  std::int32_t height) noexcept -> std::uint8_t* {
        return core::ffi::Call<FramesWork>(
            context, static_cast<std::uint8_t*>(nullptr),
            [&](FramesWork& self) {
              self.current.width = width;
              self.current.height = height;
              self.current.rgba.resize(FrameBytes(width, height));
              return self.current.rgba.data();
            });
      },
      .advance =
          [](void* context) noexcept {
            core::ffi::Call<FramesWork>(context, [](FramesWork& self) {
              std::swap(self.previous, self.current);
            });
          },
      .prepare =
          [](void* context, std::int32_t width, std::int32_t height,
             GufoServeWriteFn set_error, void* error_ctx) noexcept {
            return Step<FramesWork>(context, set_error, error_ctx,
                                    [&](FramesWork& self, std::string* error) {
                                      return self.service.frames()->Prepare(
                                          width, height, self.options, error);
                                    });
          },
      .upscale =
          [](void* context, std::int32_t factor, GufoMediaFrame* output,
             GufoServeWriteFn set_error, void* error_ctx) noexcept {
            return Step<FramesWork>(
                context, set_error, error_ctx,
                [&](FramesWork& self, std::string* error) {
                  // Empty for the runner, but it keeps its memory from frame to
                  // frame.
                  self.output.width = 0;
                  self.output.height = 0;
                  self.output.rgba.clear();
                  if (!self.service.frames()->Upscale(
                          *self.input, factor, self.options, self.lent->get(),
                          &self.output, error))
                    return false;
                  *output = Frame(self.output);
                  return true;
                });
          },
      .interpolate =
          [](void* context, const float* times, std::size_t count,
             const GufoMediaFrame** outputs, std::size_t* output_count,
             GufoServeWriteFn set_error, void* error_ctx) noexcept {
            return Step<FramesWork>(
                context, set_error, error_ctx,
                [&](FramesWork& self, std::string* error) {
                  self.produced.clear();
                  if (!self.service.frames()->Interpolate(
                          self.previous, self.current, std::span(times, count),
                          self.options, self.lent->get(), &self.produced,
                          error))
                    return false;
                  self.views.clear();
                  for (const auto& frame : self.produced)
                    self.views.push_back(Frame(frame));
                  *outputs = self.views.data();
                  *output_count = self.views.size();
                  return true;
                });
          },
      .schedule =
          [](void* context, std::uint64_t frames, double source_fps,
             double target_fps, const GufoMediaScheduled** entries,
             std::size_t* count) noexcept {
            return core::ffi::Call<FramesWork>(
                context, false, [&](FramesWork& self) {
                  self.schedule = experimental::InterpolationSchedule(
                      static_cast<std::size_t>(frames), source_fps, target_fps);
                  *entries = reinterpret_cast<const GufoMediaScheduled*>(
                      self.schedule.data());
                  *count = self.schedule.size();
                  return true;
                });
          },
  };
}

}  // namespace

bool RunAudioJob(MediaService& service, AudioJob job, MediaJobContext& context,
                 std::string* error) {
  const auto& capabilities = service.audio_capabilities();
  const auto& format = capabilities.video_format;
  AudioWork work{Work(service, &context), std::move(job)};
  const GufoMediaAudio audio{
      .turn = Turn(work),
      .video_input = work.input.video_input,
      .fps = format.fps,
      .max_width = format.max_width,
      .max_height = format.max_height,
      // An exact-length model follows the video when no duration was asked.
      .duration_from_video =
          !work.input.request.duration_seconds &&
          capabilities.duration == experimental::AudioDurationControl::kExact,
      .plan_only = work.input.request.plan_only,
      .mp4 = work.input.mp4,
      .float32 = work.input.float32,
      .sample_rate = service.sample_rate(),
      .channels = service.channels(),
      .add_frame = [](void* state, std::int32_t width,
                      std::int32_t height) noexcept -> std::uint8_t* {
        return core::ffi::Call<AudioWork>(
            state, static_cast<std::uint8_t*>(nullptr), [&](AudioWork& self) {
              auto& frame = self.video.frames.emplace_back();
              frame.width = width;
              frame.height = height;
              frame.rgba.resize(FrameBytes(width, height));
              return frame.rgba.data();
            });
      },
      .end_video =
          [](void* state, double fps, std::size_t frames) noexcept {
            core::ffi::Call<AudioWork>(state, [&](AudioWork& self) {
              self.video.fps = fps;
              self.video.frames.resize(frames);
              self.input.request.video = std::move(self.video);
            });
          },
      .set_duration =
          [](void* state, double seconds, GufoServeWriteFn set_error,
             void* error_ctx) noexcept {
            return Step<AudioWork>(
                state, set_error, error_ctx,
                [&](AudioWork& self, std::string* reason) {
                  auto& request = self.input.request;
                  request.duration_seconds = seconds;
                  std::string field;
                  return experimental::ValidateAudioGenerationRequest(
                             self.service.audio_capabilities(), request, &field,
                             reason) &&
                         self.service.audio()->ValidateRequest(request, &field,
                                                               reason);
                });
          },
      .generate =
          [](void* state, GufoMediaAudioResult* output,
             GufoServeWriteFn set_error, void* error_ctx) noexcept {
            return Step<AudioWork>(
                state, set_error, error_ctx,
                [&](AudioWork& self, std::string* reason) {
                  auto& result = self.result;
                  if (!self.service.audio()->Generate(
                          self.input.request, self.lent->get(),
                          self.progress->get(), &result, reason))
                    return false;
                  self.input.request.video.reset();
                  self.telemetry = std::move(result.telemetry_json);
                  *output = {
                      .samples = {.data = result.audio.samples.data(),
                                  .count = result.audio.samples.size(),
                                  .sample_rate = result.audio.sample_rate,
                                  .channels = result.audio.channels},
                      .score = ServeBytes(result.score),
                      .score_format = ServeBytes(result.score_format),
                      .truncated =
                          result.finish ==
                          experimental::AudioGenerationFinish::kTruncated,
                      .has_seed = result.seed.has_value(),
                      .seed = result.seed.value_or(0),
                  };
                  return true;
                });
          },
      .set_telemetry = SetTelemetry,
  };
  const std::string directory = ServePathBytes(context.directory());
  const auto task = Task(work, directory);
  const auto codec = Codec(work);
  return work.Finish(
      gufo_media_run_audio(&task, &codec, &audio, ServeSink::Write, &work.sink),
      error);
}

ext::ImageBuffer UpscaleImage(MediaService& service,
                              const ext::ImageBuffer& input, int factor,
                              const ext::ParsedOptions& options,
                              const ext::CancellationCheck& is_cancelled) {
  FramesWork work{Work(service, nullptr, &is_cancelled), options, &input};
  const auto frames = Frames(work);
  std::string error;
  if (!work.Finish(
          gufo_media_upscale_image(&frames, input.width, input.height, factor,
                                   ServeSink::Write, &work.sink),
          &error))
    throw std::runtime_error(error);
  return std::move(work.output);
}

bool RunVideoUpscaleJob(MediaService& service, const VideoUpscaleJob& job,
                        MediaJobContext& context, std::string* error) {
  FramesWork work{Work(service, &context), job.options, nullptr};
  work.input = &work.current;
  const std::string directory = ServePathBytes(context.directory());
  const auto task = Task(work, directory);
  const auto codec = Codec(work);
  const auto frames = Frames(work);
  return work.Finish(gufo_media_run_upscale(&task, &codec, &frames, job.factor,
                                            ServeSink::Write, &work.sink),
                     error);
}

bool RunVideoInterpolateJob(MediaService& service,
                            const VideoInterpolateJob& job,
                            MediaJobContext& context, std::string* error) {
  FramesWork work{Work(service, &context), job.options, nullptr};
  const std::string directory = ServePathBytes(context.directory());
  const auto task = Task(work, directory);
  const auto codec = Codec(work);
  const auto frames = Frames(work);
  return work.Finish(
      gufo_media_run_interpolate(&task, &codec, &frames, job.fps,
                                 job.multiplier, ServeSink::Write, &work.sink),
      error);
}

bool RunObjectJob(MediaService& service,
                  const experimental::ObjectGenerationRequest& job,
                  MediaJobContext& context, std::string* error) {
  ObjectWork work{Work(service, &context), job};
  const GufoMediaObject object{
      .turn = Turn(work),
      .format = ServeBytes(job.format),
      .generate =
          [](void* state, GufoMediaObjectResult* output,
             GufoServeWriteFn set_error, void* error_ctx) noexcept {
            return Step<ObjectWork>(
                state, set_error, error_ctx,
                [&](ObjectWork& self, std::string* reason) {
                  auto& result = self.result;
                  if (!self.service.objects()->Generate(
                          self.request, self.lent->get(), self.progress->get(),
                          &result, reason))
                    return false;
                  self.telemetry = std::move(result.telemetry_json);
                  *output = {.data = {result.data.data(), result.data.size()},
                             .has_seed = result.seed.has_value(),
                             .seed = result.seed.value_or(0)};
                  return true;
                });
          },
      .set_telemetry = SetTelemetry,
  };
  const std::string directory = ServePathBytes(context.directory());
  const auto task = Task(work, directory);
  return work.Finish(
      gufo_media_run_object(&task, &object, ServeSink::Write, &work.sink),
      error);
}

}  // namespace gufo::server
