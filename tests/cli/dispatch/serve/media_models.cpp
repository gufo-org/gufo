// The models of `gufo serve audio-generation|frame-postprocess|
// object-generation` in gufo_services_program. The option `do` of a request
// says what the model does; media_program_test.py runs them.
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "src/ext/audio_generation.hpp"
#include "src/ext/frame_postprocess.hpp"
#include "src/ext/object_generation.hpp"
#include "tests/cli/dispatch/serve/fake_model.hpp"

namespace gufo::fake {
namespace {

namespace media = ext::experimental;

std::string loaded;

std::string NameOf(std::string_view name) {
  return loaded == "unnamed" ? std::string() : std::string(name);
}

std::string TaskOf(const ext::ParsedOptions& options) {
  const auto found = options.find("do");
  return found == options.end() ? "answer"
                                : std::get<std::string>(found->second);
}

const media::MediaRequestOptions kOptions{
    {"do", ext::OptionType::kString, {}, "What the model does"}};

/// What a media model may keep of a job; it asks both after the job ended.
struct Kept {
  Cancel cancelled;
  media::MediaProgress progress;
  Unload unload;

  void Keep(const Cancel& cancel, const media::MediaProgress& report) {
    unload.Keep(cancel);
    cancelled = cancel;
    progress = report;
  }
  ~Kept() {
    if (progress)
      Tell(progress("late", 1, 1) ? "a late report counts"
                                  : "a late report does not count");
  }
};

/// Runs what every model can be asked; false when that ended the work.
bool Work(const std::string& task, const Kept& kept, bool* lost,
          std::string* error) {
  if (!Obey(task, kept.cancelled, lost)) {
    if (kept.progress)
      Tell(kept.progress("stop", 2, 2) ? "a report after it counts"
                                       : "a report after it does not count");
    return false;
  }
  if (task == "fail")
    *error = "the graph failed";
  if (*lost)
    *error = "the device is lost";
  return task != "fail" && task != "silent" && !*lost;
}

struct Musician final : media::AudioGenerationRunner {
  bool Generate(const media::AudioGenerationRequest& request,
                const Cancel& cancelled, const media::MediaProgress& progress,
                media::AudioGenerationResult* result,
                std::string* error) override {
    kept.Keep(cancelled, progress);
    if (request.video)
      Tell("video frames=" + std::to_string(request.video->frames.size()) +
           " fps=" + std::to_string(request.video->fps));
    Tell("duration=" + std::to_string(request.duration_seconds.value_or(-1)));
    (void)progress("compose", 1, 2);
    if (!Work(TaskOf(request.options), kept, &lost, error))
      return false;
    result->audio.samples = {0.0F, 0.5F, -0.5F, 1.0F};
    result->audio.sample_rate = 8000;
    result->audio.channels = 1;
    if (request.kind == media::AudioGenerationKind::kMusic) {
      result->score = "X:1";
      result->score_format = "abc";
    }
    result->seed = request.seed;
    result->telemetry_json = R"({"steps":2})";
    return true;
  }
  media::AudioGenerationCapabilities Capabilities() const override {
    media::AudioGenerationCapabilities can;
    can.sound_effects = true;
    can.video = media::MediaSupport::kOptional;
    can.video_format = {.fps = 2, .max_width = 4, .max_height = 4};
    can.score_output = true;
    can.score_formats = {"abc"};
    can.plan_only = true;
    can.max_seconds = 60;
    can.request_options = kOptions;
    return can;
  }
  bool ValidateRequest(const media::AudioGenerationRequest& request,
                       std::string* field, std::string* error) const override {
    if (TaskOf(request.options) != "refuse")
      return true;
    *field = "prompt";
    *error = "the model cannot play this";
    return false;
  }
  std::uint32_t SampleRate() const override { return 8000; }
  std::uint32_t Channels() const override { return 1; }
  std::string ModelId() const override { return NameOf("fake-musician"); }
  bool DeviceLost() const override { return lost; }
  bool lost{false};
  Kept kept;
};

struct Painter final : media::FramePostprocessRunner {
  media::FramePostprocessCapabilities Capabilities() const override {
    media::FramePostprocessCapabilities can;
    can.upscale_factors = {2, 4};
    can.interpolate = true;
    can.max_interpolation_times = 2;
    can.max_input_width = 64;
    can.max_input_height = 64;
    can.request_options = kOptions;
    return can;
  }
  bool Prepare(int width, int height, const ext::ParsedOptions& options,
               std::string* error) override {
    Tell("prepare " + std::to_string(width) + "x" + std::to_string(height));
    *error = "too large to plan";
    return TaskOf(options) != "refuse";
  }
  bool Upscale(const ext::ImageBuffer& input, int factor,
               const ext::ParsedOptions& options, const Cancel& cancelled,
               ext::ImageBuffer* output, std::string* error) override {
    kept.Keep(cancelled, {});
    if (!Work(TaskOf(options), kept, &lost, error))
      return false;
    output->width = input.width * factor;
    output->height = input.height * factor;
    output->rgba.assign(
        static_cast<std::size_t>(output->width) * output->height * 4,
        input.rgba[0]);
    return true;
  }
  bool Interpolate(const ext::ImageBuffer& first, const ext::ImageBuffer&,
                   std::span<const float> times,
                   const ext::ParsedOptions& options, const Cancel& cancelled,
                   std::vector<ext::ImageBuffer>* output,
                   std::string* error) override {
    kept.Keep(cancelled, {});
    if (!Work(TaskOf(options), kept, &lost, error))
      return false;
    output->assign(times.size(), first);
    return true;
  }
  std::string ModelId() const override { return NameOf("fake-painter"); }
  bool DeviceLost() const override { return lost; }
  bool lost{false};
  Kept kept;
};

struct Sculptor final : media::ObjectGenerationRunner {
  bool Generate(const media::ObjectGenerationRequest& request,
                const Cancel& cancelled, const media::MediaProgress& progress,
                media::ObjectGenerationResult* result,
                std::string* error) override {
    kept.Keep(cancelled, progress);
    (void)progress("carve", 3, 4);
    if (!Work(TaskOf(request.options), kept, &lost, error))
      return false;
    const std::string_view file = "a solid";
    result->data.assign(file.begin(), file.end());
    result->seed = request.seed;
    result->telemetry_json = "not JSON";
    return true;
  }
  media::ObjectGenerationCapabilities Capabilities() const override {
    media::ObjectGenerationCapabilities can;
    can.prompt = media::MediaSupport::kRequired;
    can.image = media::MediaSupport::kOptional;
    can.formats = {"glb", "stl"};
    can.request_options = kOptions;
    return can;
  }
  bool ValidateRequest(const media::ObjectGenerationRequest& request,
                       std::string*, std::string*) const override {
    return TaskOf(request.options) != "refuse";
  }
  std::string ModelId() const override { return NameOf("fake-sculptor"); }
  bool DeviceLost() const override { return lost; }
  bool lost{false};
  Kept kept;
};

/// The directory's name says how the load goes.
template<typename Runner, typename Base, typename Options>
std::unique_ptr<Base> Load(const Options& options, std::string* error) {
  const auto name =
      std::filesystem::path(options.model_root).filename().string();
  if (name == "broken")
    throw std::runtime_error("the load threw");
  if (name == "refused") {
    *error = "weights are missing";
    return nullptr;
  }
  Tell("loaded " + name + " options=" + std::to_string(options.options.size()));
  loaded = name;
  return std::make_unique<Runner>();
}

bool Known(std::string_view root) {
  return !root.ends_with("unknown");
}

bool Resolve(std::string_view root, std::string* error) {
  *error = "tokenizer.json is missing";
  return !root.ends_with("incomplete");
}

}  // namespace

void RegisterMediaModels() {
  media::RegisterAudioGenerationProvider(
      {.id = "fake-musician",
       .probe = Known,
       .resolve = Resolve,
       .create = Load<Musician, media::AudioGenerationRunner,
                      media::AudioGenerationRunnerOptions>});
  media::RegisterFramePostprocessProvider(
      {.id = "fake-painter",
       .probe = Known,
       .resolve = Resolve,
       .create = Load<Painter, media::FramePostprocessRunner,
                      media::FramePostprocessRunnerOptions>});
  media::RegisterObjectGenerationProvider(
      {.id = "fake-sculptor",
       .probe = Known,
       .resolve = Resolve,
       .create = Load<Sculptor, media::ObjectGenerationRunner,
                      media::ObjectGenerationRunnerOptions>});
}

void ListMediaModels(ext::Registry& registry) {
  const auto add = [&](std::string id, ext::Capability capability,
                       std::string_view command) {
    registry.AddProvider({.id = std::move(id),
                          .capability = capability,
                          .options = {{"--fake-size",
                                       ext::OptionType::kInteger,
                                       {std::string(command)},
                                       "What the runner reports"}}});
  };
  add("fake-musician", ext::Capability::kAudioGeneration,
      media::kAudioGenerationServeCommand);
  add("fake-painter", ext::Capability::kFramePostprocess,
      media::kFramePostprocessServeCommand);
  add("fake-sculptor", ext::Capability::kObjectGeneration,
      media::kObjectGenerationServeCommand);
}

}  // namespace gufo::fake
