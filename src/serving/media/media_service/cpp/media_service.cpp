#include "src/serving/media/media_service/cpp/media_service.hpp"

#include <gufo/media_service.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/serving/media/media_service/cpp/media_abi.hpp"

namespace gufo::server {
namespace {

namespace experimental = ext::experimental;

// Throws what `check` wrote when a runner's declaration is wrong.
template<typename Check>
void Require(const Check& check) {
  ServeSink sink;
  const bool valid = check(ServeSink::Write, &sink);
  sink.failure.Rethrow();
  if (!valid)
    throw std::invalid_argument(SinkText(sink));
}

void CheckOptions(const experimental::MediaRequestOptions& options) {
  std::vector<GufoMediaRequestOption> views;
  views.reserve(options.size());
  for (const auto& option : options)
    views.push_back({.name = ServeBytes(option.name),
                     .is_path = option.type == ext::OptionType::kPath});
  Require([&](GufoServeWriteFn write, void* sink) {
    return gufo_media_check_options(views.data(), views.size(), write, sink);
  });
}

}  // namespace

std::string_view CapabilityName(MediaCapability capability) {
  switch (capability) {
    case MediaCapability::kAudioGeneration:
      return "audio_generation";
    case MediaCapability::kFramePostprocess:
      return "frame_postprocess";
    case MediaCapability::kObjectGeneration:
      return "object_generation";
  }
  return "unknown";
}

MediaService::MediaService(MediaCapability capability,
                           std::string runner_model_id,
                           MediaServiceOptions options)
    : capability_(capability),
      model_id_(!options.model_id.empty()  ? std::move(options.model_id)
                : !runner_model_id.empty() ? std::move(runner_model_id)
                                           : options.default_model_id),
      aliases_(std::move(options.model_aliases)),
      video_io_(options.video_io ? std::move(options.video_io)
                                 : MakeFfmpegVideoIo()),
      video_limits_(options.video_limits),
      store_(std::make_unique<MediaJobStore>(MediaJobStoreOptions{
          .root = std::move(options.storage_root),
          .queue_capacity = options.queue_capacity,
          .ttl = options.ttl,
          .id_factory = {},
          .now = {},
      })) {}

MediaService::MediaService(
    std::unique_ptr<experimental::AudioGenerationRunner> runner,
    MediaServiceOptions options)
    : MediaService(MediaCapability::kAudioGeneration,
                   runner ? runner->ModelId() : std::string(),
                   std::move(options)) {
  if (!runner)
    throw std::invalid_argument("audio generation runner is null");
  audio_capabilities_ = runner->Capabilities();
  CheckOptions(audio_capabilities_.request_options);
  sample_rate_ = runner->SampleRate();
  channels_ = runner->Channels();
  Require([&](GufoServeWriteFn write, void* sink) {
    return gufo_media_check_audio(
        sample_rate_, channels_, audio_capabilities_.plan_only,
        audio_capabilities_.score_output, write, sink);
  });
  audio_ = std::move(runner);
}

MediaService::MediaService(
    std::unique_ptr<experimental::FramePostprocessRunner> runner,
    MediaServiceOptions options)
    : MediaService(MediaCapability::kFramePostprocess,
                   runner ? runner->ModelId() : std::string(),
                   std::move(options)) {
  if (!runner)
    throw std::invalid_argument("frame postprocess runner is null");
  frame_capabilities_ = runner->Capabilities();
  CheckOptions(frame_capabilities_.request_options);
  const std::vector<std::int32_t> factors(
      frame_capabilities_.upscale_factors.begin(),
      frame_capabilities_.upscale_factors.end());
  Require([&](GufoServeWriteFn write, void* sink) {
    return gufo_media_check_factors(factors.data(), factors.size(), write,
                                    sink);
  });
  frames_ = std::move(runner);
}

MediaService::MediaService(
    std::unique_ptr<experimental::ObjectGenerationRunner> runner,
    MediaServiceOptions options)
    : MediaService(MediaCapability::kObjectGeneration,
                   runner ? runner->ModelId() : std::string(),
                   std::move(options)) {
  if (!runner)
    throw std::invalid_argument("object generation runner is null");
  object_capabilities_ = runner->Capabilities();
  CheckOptions(object_capabilities_.request_options);
  if (object_capabilities_.formats.empty())
    throw std::invalid_argument(
        "object generation runner declares no output format");
  objects_ = std::move(runner);
}

bool MediaService::serves_model(std::string_view name) const {
  return name == model_id_ ||
         std::ranges::find(aliases_, name) != aliases_.end();
}

bool MediaService::device_lost() const {
  return (audio_ && audio_->DeviceLost()) ||
         (frames_ && frames_->DeviceLost()) ||
         (objects_ && objects_->DeviceLost());
}

std::string EncodeMediaWav(const experimental::MediaAudio& audio,
                           bool float32) {
  struct Output {
    std::string bytes;
    core::ffi::CallbackFailure failure;
  } output;
  const GufoMediaSamples samples{.data = audio.samples.data(),
                                 .count = audio.samples.size(),
                                 .sample_rate = audio.sample_rate,
                                 .channels = audio.channels};
  const bool encoded = gufo_media_encode_wav(
      &samples, float32,
      [](void* context, const std::uint8_t* data, std::size_t len) noexcept {
        core::ffi::Call<Output>(context, [&](Output& self) {
          self.bytes.append(ServeText({data, len}));
        });
      },
      &output);
  output.failure.Rethrow();
  return encoded ? std::move(output.bytes) : std::string();
}

}  // namespace gufo::server
