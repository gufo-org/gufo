#include "src/serving/media/media_service/cpp/media_model.hpp"

#include <atomic>
#include <cstddef>
#include <exception>
#include <functional>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/formats/audio_decode/cpp/audio.hpp"
#include "src/formats/image/image.hpp"
#include "src/serving/launch/serve_host/cpp/lent_check.hpp"
#include "src/serving/launch/serve_host/cpp/serve_bytes.hpp"
#include "src/serving/media/media_service/cpp/media_description.hpp"

namespace experimental = gufo::ext::experimental;
using gufo::server::MediaModel;
using gufo::server::ServeBytes;
using gufo::server::ServeText;

struct GufoMediaImage {
  gufo::ext::ImageBuffer image;
};
struct GufoMediaAudio {
  experimental::MediaAudio audio;
};

namespace {

/// Lends a runner the progress callback of one job, as `LentCheck` lends the
/// check: a copy the runner keeps does nothing once this object is gone, and
/// returns false as for a cancelled job.
class LentProgress {
public:
  explicit LentProgress(const GufoMediaControl& control)
      : state_(std::make_shared<State>()) {
    state_->control = control;
  }
  /// Waits for a report that runs on another thread.
  ~LentProgress() {
    state_->over = true;
    const std::unique_lock lock(state_->mutex);
    state_->control.reset();
  }
  LentProgress(const LentProgress&) = delete;
  LentProgress& operator=(const LentProgress&) = delete;

  [[nodiscard]] experimental::MediaProgress get() const {
    return [state = state_](std::string_view phase, std::uint64_t completed,
                            std::uint64_t total) {
      if (state->over)
        return false;
      const std::shared_lock lock(state->mutex);
      const auto& control = state->control;
      return control && control->progress(control->job, ServeBytes(phase),
                                          completed, total);
    };
  }

private:
  struct State {
    std::atomic<bool> over{false};
    std::shared_mutex mutex;
    std::optional<GufoMediaControl> control;
  };
  std::shared_ptr<State> state_;
};

}  // namespace

struct GufoMediaWork {
  GufoMediaWork() = default;
  GufoMediaWork(const GufoMediaWork&) = delete;
  GufoMediaWork& operator=(const GufoMediaWork&) = delete;
  virtual ~GufoMediaWork() = default;

  /// The next frame the caller fills.
  virtual gufo::ext::ImageBuffer* NextFrame() { return nullptr; }

  /// What the runner polls. It may keep a copy, so all calls lend the same.
  std::function<bool()> Cancelled(const GufoMediaControl& control) {
    if (!lent)
      lent.emplace([control] { return control.cancelled(control.job); });
    return lent->get();
  }
  experimental::MediaProgress Progress(const GufoMediaControl& control) {
    if (!progress)
      progress.emplace(control);
    return progress->get();
  }

  std::optional<gufo::server::LentCheck> lent;
  std::optional<LentProgress> progress;
  /// For an exception of no known type.
  std::string_view unknown{"unknown failure"};
};

namespace {

struct AudioWork final : GufoMediaWork {
  gufo::ext::ImageBuffer* NextFrame() override {
    return &video.frames.emplace_back();
  }

  MediaModel::AudioRunner* runner{};
  const experimental::AudioGenerationCapabilities* capabilities{};
  experimental::AudioGenerationRequest request;
  experimental::MediaVideo video;
  experimental::AudioGenerationResult result;
};

struct FramesWork final : GufoMediaWork {
  gufo::ext::ImageBuffer* NextFrame() override { return &current; }

  MediaModel::FrameRunner* runner{};
  gufo::ext::ParsedOptions options;
  /// The frame `Upscale` scales.
  const gufo::ext::ImageBuffer* input{&current};
  /// The frames `Interpolate` works between.
  gufo::ext::ImageBuffer previous;
  gufo::ext::ImageBuffer current;
  gufo::ext::ImageBuffer output;
  std::vector<gufo::ext::ImageBuffer> produced;
  std::vector<GufoMediaFrame> views;
  std::vector<experimental::FrameScheduleEntry> schedule;
};

struct ObjectWork final : GufoMediaWork {
  MediaModel::ObjectRunner* runner{};
  experimental::ObjectGenerationRequest request;
  experimental::ObjectGenerationResult result;
};

/// Where a callback says why it failed.
struct Reason {
  GufoServeWriteFn write;
  void* context;
  void operator()(std::string_view text) const {
    const auto bytes = ServeBytes(text);
    write(context, bytes.data, bytes.len);
  }
};

/// Runs `body(work, &error)` for a callback that returns a GufoMediaStatus.
template<typename Work, typename Body>
int Step(GufoMediaWork* work, GufoServeWriteFn set_error, void* error_ctx,
         const Body& body) noexcept {
  const Reason reason{set_error, error_ctx};
  try {
    std::string error;
    if (body(static_cast<Work&>(*work), &error))
      return GUFO_MEDIA_OK;
    reason(error);
    return GUFO_MEDIA_FAILED;
  } catch (const std::invalid_argument& error) {
    reason(error.what());
    return GUFO_MEDIA_RAISED_INVALID;
  } catch (const std::exception& error) {
    reason(error.what());
  } catch (...) {
    reason(work->unknown);
  }
  return GUFO_MEDIA_RAISED;
}

struct Refusal {
  std::string param;
  std::string message;
  std::string code{"invalid_request"};
};

[[noreturn]] void Reject(std::string field, std::string message) {
  throw Refusal{std::move(field), message.empty()
                                      ? "the model rejected the request"
                                      : std::move(message)};
}

/// The work `make` returns, or null after refusing with what it throws.
template<typename Make>
GufoMediaWork* Checked(GufoMediaRefuseFn refuse, void* out,
                       const Make& make) noexcept {
  const auto say = [&](int status, std::string_view param,
                       std::string_view message, std::string_view code) {
    refuse(out, status, ServeBytes(param), ServeBytes(message),
           ServeBytes(code));
  };
  try {
    std::unique_ptr<GufoMediaWork> work = make();
    return work.release();
  } catch (const Refusal& refusal) {
    say(400, refusal.param, refusal.message, refusal.code);
  } catch (const std::invalid_argument& error) {
    say(400, {}, error.what(), "invalid_request");
  } catch (const std::exception& error) {
    say(500, {}, error.what(), "media_failed");
  } catch (...) {
    say(500, {}, "unknown server error", "media_failed");
  }
  return nullptr;
}

/// What `decode` returns, or null after writing what it throws.
template<typename Decode>
auto Decoded(Reason reason, const Decode& decode) noexcept
    -> decltype(decode().release()) {
  try {
    return decode().release();
  } catch (const std::exception& error) {
    reason(error.what());
  } catch (...) {
    reason("unknown server error");
  }
  return nullptr;
}

GufoMediaImage* DecodeImage(GufoServeBytes bytes, std::int32_t* width,
                            std::int32_t* height, GufoServeWriteFn set_error,
                            void* error_ctx) noexcept {
  return Decoded({set_error, error_ctx}, [&] {
    auto image = gufo::core::DecodeImageRgba(std::span(bytes.data, bytes.len));
    *width = static_cast<int>(image.width);
    *height = static_cast<int>(image.height);
    return std::make_unique<GufoMediaImage>(gufo::ext::ImageBuffer{
        .width = *width, .height = *height, .rgba = std::move(image.rgba)});
  });
}

GufoMediaAudio* DecodeAudio(GufoServeBytes bytes, GufoServeWriteFn set_error,
                            void* error_ctx) noexcept {
  return Decoded({set_error, error_ctx}, [&] {
    auto audio =
        gufo::core::DecodeAudio(std::as_bytes(std::span(ServeText(bytes))),
                                {.formats = gufo::core::AudioFormats::kAll,
                                 .max_channels = 8,
                                 .min_sample_rate = 1,
                                 .max_sample_rate = 192000,
                                 .max_seconds = 600,
                                 .max_pcm_bits = 32,
                                 .downmix_mono = false});
    return std::make_unique<GufoMediaAudio>(
        experimental::MediaAudio{.sample_rate = audio.sample_rate,
                                 .channels = audio.channels,
                                 .samples = std::move(audio.samples)});
  });
}

gufo::ext::ParsedOptions OptionsOf(const GufoMediaOption* options,
                                   std::size_t count) {
  gufo::ext::ParsedOptions parsed;
  for (const auto& option : std::span(options, count)) {
    std::string name(ServeText(option.name));
    switch (option.kind) {
      case GUFO_MEDIA_BOOLEAN:
        parsed.emplace(std::move(name), option.boolean);
        break;
      case GUFO_MEDIA_INTEGER:
        parsed.emplace(std::move(name), option.integer);
        break;
      case GUFO_MEDIA_NUMBER:
        parsed.emplace(std::move(name), option.number);
        break;
      default:
        parsed.emplace(std::move(name), std::string(ServeText(option.text)));
    }
  }
  return parsed;
}

template<class T>
std::optional<T> Optional(const T* value) {
  return value == nullptr ? std::nullopt : std::optional<T>(*value);
}

std::optional<std::string> OptionalText(const GufoServeBytes* value) {
  if (value == nullptr)
    return std::nullopt;
  return std::string(ServeText(*value));
}

std::unique_ptr<AudioWork> NewAudio(
    MediaModel::AudioRunner& runner,
    const experimental::AudioGenerationCapabilities& capabilities,
    const GufoMediaAudioRequest& asked) {
  auto work = std::make_unique<AudioWork>();
  work->runner = &runner;
  work->capabilities = &capabilities;
  auto& request = work->request;
  request.kind = asked.music ? experimental::AudioGenerationKind::kMusic
                             : experimental::AudioGenerationKind::kSoundEffects;
  request.prompt = ServeText(asked.prompt);
  request.negative_prompt = ServeText(asked.negative_prompt);
  request.lyrics = ServeText(asked.lyrics);
  request.language = OptionalText(asked.language);
  request.bpm = Optional(asked.bpm);
  request.key = OptionalText(asked.key);
  request.beats_per_bar = Optional(asked.beats_per_bar);
  request.duration_seconds = Optional(asked.duration);
  request.score = ServeText(asked.score);
  request.score_format = ServeText(asked.score_format);
  request.plan_only = asked.plan_only;
  request.guidance = Optional(asked.guidance);
  request.steps = Optional(asked.steps);
  request.seed = Optional(asked.seed);
  // Present-or-absent is all validation reads; the job decodes the video.
  if (asked.video)
    request.video = experimental::MediaVideo{};
  if (asked.image != nullptr)
    request.image = std::move(asked.image->image);
  if (asked.reference_audio != nullptr)
    request.reference_audio = std::move(asked.reference_audio->audio);
  request.options = OptionsOf(asked.options, asked.options_len);
  Refusal refusal;
  if (!experimental::ValidateAudioGenerationRequest(
          capabilities, request, &refusal.param, &refusal.message,
          &refusal.code))
    throw refusal;
  if (!runner.ValidateRequest(request, &refusal.param, &refusal.message))
    Reject(refusal.param, refusal.message);
  request.video.reset();
  return work;
}

std::unique_ptr<ObjectWork> NewObject(MediaModel::ObjectRunner& runner,
                                      const GufoMediaObjectRequest& asked) {
  auto work = std::make_unique<ObjectWork>();
  work->runner = &runner;
  auto& request = work->request;
  request.prompt = ServeText(asked.prompt);
  if (asked.image != nullptr)
    request.image = std::move(asked.image->image);
  request.seed = Optional(asked.seed);
  request.steps = Optional(asked.steps);
  request.guidance = Optional(asked.guidance);
  request.format = ServeText(asked.format);
  request.options = OptionsOf(asked.options, asked.options_len);
  std::string field;
  std::string message;
  if (!runner.ValidateRequest(request, &field, &message))
    Reject(field, message);
  return work;
}

std::uint8_t* NextFrame(GufoMediaWork* work, std::int32_t width,
                        std::int32_t height) noexcept {
  try {
    auto* frame = work->NextFrame();
    if (frame == nullptr)
      return nullptr;
    frame->width = width;
    frame->height = height;
    frame->rgba.resize(static_cast<std::size_t>(width) *
                       static_cast<std::size_t>(height) * 4);
    return frame->rgba.data();
  } catch (...) {
    return nullptr;
  }
}

int EndVideo(GufoMediaWork* work, double fps, std::size_t frames,
             GufoServeWriteFn set_error, void* error_ctx) noexcept {
  return Step<AudioWork>(work, set_error, error_ctx,
                         [&](AudioWork& self, std::string*) {
                           self.video.fps = fps;
                           self.video.frames.resize(frames);
                           self.request.video = std::move(self.video);
                           return true;
                         });
}

int SetDuration(GufoMediaWork* work, double seconds, GufoServeWriteFn set_error,
                void* error_ctx) noexcept {
  return Step<AudioWork>(
      work, set_error, error_ctx, [&](AudioWork& self, std::string* error) {
        self.request.duration_seconds = seconds;
        std::string field;
        return experimental::ValidateAudioGenerationRequest(
                   *self.capabilities, self.request, &field, error) &&
               self.runner->ValidateRequest(self.request, &field, error);
      });
}

int GenerateAudio(GufoMediaWork* work, const GufoMediaControl* control,
                  GufoMediaAudioResult* output, GufoServeWriteFn set_error,
                  void* error_ctx) noexcept {
  return Step<AudioWork>(
      work, set_error, error_ctx, [&](AudioWork& self, std::string* error) {
        auto& result = self.result;
        if (!self.runner->Generate(self.request, self.Cancelled(*control),
                                   self.Progress(*control), &result, error))
          return false;
        self.request.video.reset();
        *output = {
            .samples = {.data = result.audio.samples.data(),
                        .count = result.audio.samples.size(),
                        .sample_rate = result.audio.sample_rate,
                        .channels = result.audio.channels},
            .score = ServeBytes(result.score),
            .score_format = ServeBytes(result.score_format),
            .truncated = result.finish ==
                         experimental::AudioGenerationFinish::kTruncated,
            .has_seed = result.seed.has_value(),
            .seed = result.seed.value_or(0),
            .telemetry = ServeBytes(result.telemetry_json),
        };
        return true;
      });
}

GufoMediaFrame ViewOf(const gufo::ext::ImageBuffer& image) {
  return {.width = image.width,
          .height = image.height,
          .rgba = {image.rgba.data(), image.rgba.size()}};
}

int Prepare(GufoMediaWork* work, std::int32_t width, std::int32_t height,
            GufoServeWriteFn set_error, void* error_ctx) noexcept {
  return Step<FramesWork>(
      work, set_error, error_ctx, [&](FramesWork& self, std::string* error) {
        return self.runner->Prepare(width, height, self.options, error);
      });
}

int Upscale(GufoMediaWork* work, std::int32_t factor,
            const GufoMediaControl* control, GufoMediaFrame* output,
            GufoServeWriteFn set_error, void* error_ctx) noexcept {
  return Step<FramesWork>(
      work, set_error, error_ctx, [&](FramesWork& self, std::string* error) {
        // Empty for the runner, but it keeps its memory from frame to frame.
        self.output.width = 0;
        self.output.height = 0;
        self.output.rgba.clear();
        if (!self.runner->Upscale(*self.input, factor, self.options,
                                  self.Cancelled(*control), &self.output,
                                  error))
          return false;
        *output = ViewOf(self.output);
        return true;
      });
}

int Interpolate(GufoMediaWork* work, const float* times, std::size_t count,
                const GufoMediaControl* control, const GufoMediaFrame** outputs,
                std::size_t* output_count, GufoServeWriteFn set_error,
                void* error_ctx) noexcept {
  return Step<FramesWork>(
      work, set_error, error_ctx, [&](FramesWork& self, std::string* error) {
        self.produced.clear();
        if (!self.runner->Interpolate(
                self.previous, self.current, std::span(times, count),
                self.options, self.Cancelled(*control), &self.produced, error))
          return false;
        self.views.clear();
        for (const auto& frame : self.produced)
          self.views.push_back(ViewOf(frame));
        *outputs = self.views.data();
        *output_count = self.views.size();
        return true;
      });
}

// The schedule crosses as it is.
static_assert(sizeof(experimental::FrameScheduleEntry) ==
              sizeof(GufoMediaScheduled));
static_assert(offsetof(experimental::FrameScheduleEntry, index) ==
              offsetof(GufoMediaScheduled, index));
static_assert(offsetof(experimental::FrameScheduleEntry, time) ==
              offsetof(GufoMediaScheduled, time));

int Schedule(GufoMediaWork* work, std::uint64_t frames, double source_fps,
             double target_fps, const GufoMediaScheduled** entries,
             std::size_t* count, GufoServeWriteFn set_error,
             void* error_ctx) noexcept {
  return Step<FramesWork>(
      work, set_error, error_ctx, [&](FramesWork& self, std::string*) {
        self.schedule = experimental::InterpolationSchedule(
            static_cast<std::size_t>(frames), source_fps, target_fps);
        *entries =
            reinterpret_cast<const GufoMediaScheduled*>(self.schedule.data());
        *count = self.schedule.size();
        return true;
      });
}

int GenerateObject(GufoMediaWork* work, const GufoMediaControl* control,
                   GufoMediaObjectResult* output, GufoServeWriteFn set_error,
                   void* error_ctx) noexcept {
  return Step<ObjectWork>(
      work, set_error, error_ctx, [&](ObjectWork& self, std::string* error) {
        auto& result = self.result;
        if (!self.runner->Generate(self.request, self.Cancelled(*control),
                                   self.Progress(*control), &result, error))
          return false;
        *output = {.data = {result.data.data(), result.data.size()},
                   .has_seed = result.seed.has_value(),
                   .seed = result.seed.value_or(0),
                   .telemetry = ServeBytes(result.telemetry_json)};
        return true;
      });
}

std::vector<GufoServeBytes> Texts(const std::vector<std::string>& texts) {
  std::vector<GufoServeBytes> views;
  for (const auto& text : texts)
    views.push_back(ServeBytes(text));
  return views;
}

std::vector<GufoMediaOption> Declared(
    const experimental::MediaRequestOptions& options) {
  const auto kind = [](gufo::ext::OptionType type) {
    switch (type) {
      case gufo::ext::OptionType::kBoolean:
        return GUFO_MEDIA_BOOLEAN;
      case gufo::ext::OptionType::kInteger:
        return GUFO_MEDIA_INTEGER;
      case gufo::ext::OptionType::kNumber:
        return GUFO_MEDIA_NUMBER;
      case gufo::ext::OptionType::kString:
        return GUFO_MEDIA_STRING;
      case gufo::ext::OptionType::kPath:
        break;
    }
    return GUFO_MEDIA_PATH;
  };
  std::vector<GufoMediaOption> views;
  for (const auto& option : options) {
    GufoMediaOption view{};
    view.name = ServeBytes(option.name);
    view.kind = kind(option.type);
    views.push_back(view);
  }
  return views;
}

std::uint32_t SupportOf(experimental::MediaSupport support) {
  switch (support) {
    case experimental::MediaSupport::kUnsupported:
      return GUFO_MEDIA_UNSUPPORTED;
    case experimental::MediaSupport::kRequired:
      return GUFO_MEDIA_REQUIRED;
    case experimental::MediaSupport::kOptional:
      break;
  }
  return GUFO_MEDIA_OPTIONAL;
}

}  // namespace

namespace gufo::server {

MediaModel::MediaModel(std::unique_ptr<AudioRunner> runner)
    : audio_(std::move(runner)), audio_capabilities_(audio_->Capabilities()) {}
MediaModel::MediaModel(std::unique_ptr<FrameRunner> runner)
    : frames_(std::move(runner)),
      frame_capabilities_(frames_->Capabilities()) {}
MediaModel::MediaModel(std::unique_ptr<ObjectRunner> runner)
    : objects_(std::move(runner)),
      object_capabilities_(objects_->Capabilities()) {}

void MediaModel::Pass(GufoMediaModelFn opened, void* out) {
  GufoMediaFacts facts{};
  std::string model_id;
  std::string description;
  std::vector<GufoServeBytes> formats;
  std::vector<GufoMediaOption> options;
  std::vector<std::int32_t> factors;
  if (audio_) {
    const auto& can = audio_capabilities_;
    facts.capability = GUFO_MEDIA_AUDIO_GENERATION;
    model_id = audio_->ModelId();
    facts.image = SupportOf(can.image);
    facts.video = SupportOf(can.video);
    facts.reference_audio = SupportOf(can.reference_audio);
    formats = Texts(can.score_formats);
    options = Declared(can.request_options);
    facts.sample_rate = audio_->SampleRate();
    facts.channels = audio_->Channels();
    facts.plan_only = can.plan_only;
    facts.score_output = can.score_output;
    facts.exact_duration =
        can.duration == experimental::AudioDurationControl::kExact;
    facts.video_fps = can.video_format.fps;
    facts.video_max_width = can.video_format.max_width;
    facts.video_max_height = can.video_format.max_height;
    description = MediaDescription(can, facts.sample_rate, facts.channels);
  } else if (frames_) {
    const auto& can = frame_capabilities_;
    facts.capability = GUFO_MEDIA_FRAME_POSTPROCESS;
    model_id = frames_->ModelId();
    options = Declared(can.request_options);
    facts.interpolate = can.interpolate;
    factors.assign(can.upscale_factors.begin(), can.upscale_factors.end());
    facts.max_width = can.max_input_width;
    facts.max_height = can.max_input_height;
    facts.max_times = can.max_interpolation_times;
    description = MediaDescription(can);
  } else {
    const auto& can = object_capabilities_;
    facts.capability = GUFO_MEDIA_OBJECT_GENERATION;
    model_id = objects_->ModelId();
    facts.prompt = SupportOf(can.prompt);
    facts.image = SupportOf(can.image);
    facts.seed = can.seed;
    facts.steps = can.steps;
    facts.guidance = can.guidance;
    formats = Texts(can.formats);
    options = Declared(can.request_options);
    description = MediaDescription(can);
  }
  facts.model_id = ServeBytes(model_id);
  facts.description = ServeBytes(description);
  facts.formats = formats.data();
  facts.formats_len = formats.size();
  facts.options = options.data();
  facts.options_len = options.size();
  facts.factors = factors.data();
  facts.factors_len = factors.size();
  const auto table = Table();
  opened(out, &facts, &table);
}

GufoMediaModel MediaModel::Table() {
  static constexpr auto kSelf = [](void* context) -> MediaModel& {
    return *static_cast<MediaModel*>(context);
  };
  return {
      .context = this,
      .device_lost = [](void* context) noexcept -> bool {
        try {
          const auto& model = kSelf(context);
          return (model.audio_ && model.audio_->DeviceLost()) ||
                 (model.frames_ && model.frames_->DeviceLost()) ||
                 (model.objects_ && model.objects_->DeviceLost());
        } catch (...) {
          return false;
        }
      },
      .decode_image = DecodeImage,
      .image_free = [](GufoMediaImage* image) noexcept { delete image; },
      .decode_audio = DecodeAudio,
      .audio_free = [](GufoMediaAudio* audio) noexcept { delete audio; },
      .audio_new =
          [](void* context, const GufoMediaAudioRequest* request,
             GufoMediaRefuseFn refuse, void* out) noexcept {
            return Checked(refuse, out, [&] {
              auto& model = kSelf(context);
              return NewAudio(*model.audio_, model.audio_capabilities_,
                              *request);
            });
          },
      .frames_new =
          [](void* context, const GufoMediaImage* image,
             const GufoMediaOption* options, std::size_t options_len,
             GufoMediaRefuseFn refuse, void* out) noexcept {
            return Checked(refuse, out, [&] {
              auto work = std::make_unique<FramesWork>();
              work->runner = kSelf(context).frames_.get();
              work->options = OptionsOf(options, options_len);
              if (image != nullptr) {
                work->input = &image->image;
                work->unknown = "unknown server error";
              }
              return work;
            });
          },
      .object_new =
          [](void* context, const GufoMediaObjectRequest* request,
             GufoMediaRefuseFn refuse, void* out) noexcept {
            return Checked(refuse, out, [&] {
              return NewObject(*kSelf(context).objects_, *request);
            });
          },
      .work_free = [](GufoMediaWork* work) noexcept { delete work; },
      .frame = NextFrame,
      .end_video = EndVideo,
      .set_duration = SetDuration,
      .generate_audio = GenerateAudio,
      .prepare = Prepare,
      .upscale = Upscale,
      .advance =
          [](GufoMediaWork* work) noexcept {
            auto& self = static_cast<FramesWork&>(*work);
            std::swap(self.previous, self.current);
          },
      .interpolate = Interpolate,
      .schedule = Schedule,
      .generate_object = GenerateObject,
  };
}

}  // namespace gufo::server
