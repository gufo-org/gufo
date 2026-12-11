#include "src/serving/media/media_service.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

#include "src/formats/json/cpp/json.hpp"

namespace gufo::server {
namespace {

namespace experimental = ext::experimental;

void AppendU16(std::string* output, std::uint16_t value) {
  output->push_back(static_cast<char>(value & 0xffU));
  output->push_back(static_cast<char>((value >> 8) & 0xffU));
}

void AppendU32(std::string* output, std::uint32_t value) {
  for (int shift = 0; shift < 32; shift += 8)
    output->push_back(static_cast<char>((value >> shift) & 0xffU));
}

bool WriteFile(const std::filesystem::path& path, std::string_view contents,
               std::string* error) {
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  output.write(contents.data(), static_cast<std::streamsize>(contents.size()));
  output.close();
  if (output.fail()) {
    if (error)
      *error = "cannot write " + path.filename().string();
    return false;
  }
  return true;
}

bool Fail(std::string message, std::string* error) {
  if (error)
    *error = std::move(message);
  return false;
}

// Telemetry the runner reported, when it is a JSON object.
void SetTelemetry(MediaJobContext& context, const std::string& telemetry) {
  if (telemetry.empty())
    return;
  try {
    auto value = json::parse(telemetry);
    if (value.is_object()) {
      auto members = json::Value::object();
      members["telemetry"] = std::move(value);
      context.SetMetadata(members);
    }
  } catch (const std::exception&) {
  }
}

// Decodes the staged input video of `context` into raw frames.
// A video conditioning an audio job is held in memory as RGBA frames: at
// most 1 GiB of them.
constexpr std::uint64_t kAudioVideoPixels = std::uint64_t{256} * 1024 * 1024;

// An unreadable or oversized video is the client's to fix: the job fails
// with `invalid_input`. `max_total_pixels`, when set, tightens the service
// limit.
bool DecodeInput(MediaService& service, MediaJobContext& context,
                 MediaVideoDecodeOptions options,
                 const std::filesystem::path& raw, MediaVideoInfo* info,
                 std::string* error, std::uint64_t max_total_pixels = 0) {
  options.limits = service.video_limits();
  if (max_total_pixels > 0)
    options.limits.max_total_pixels =
        std::min(options.limits.max_total_pixels, max_total_pixels);
  if (!context.Progress("decode", 0, 0))
    return Fail("the job was cancelled", error);
  if (service.video_io().Decode(
          context.directory() / std::string(kInputVideoFile), options, raw,
          info, error))
    return true;
  context.SetErrorCode("invalid_input");
  return false;
}

// Request options arrive from clients: no paths, one declaration per name.
void CheckRequestOptions(const experimental::MediaRequestOptions& options) {
  for (std::size_t i = 0; i < options.size(); ++i) {
    if (options[i].name.empty())
      throw std::invalid_argument("a request option has no name");
    if (options[i].type == ext::OptionType::kPath)
      throw std::invalid_argument("request option " + options[i].name +
                                  " cannot be a path");
    for (std::size_t j = 0; j < i; ++j) {
      if (options[j].name == options[i].name)
        throw std::invalid_argument("request option " + options[i].name +
                                    " is declared twice");
    }
  }
}

// The size limit a frame model declares, checked once the video is decoded.
bool CheckInputSize(const MediaService& service, const MediaVideoInfo& info,
                    MediaJobContext& context, std::string* error) {
  const auto& capabilities = service.frame_capabilities();
  if ((capabilities.max_input_width > 0 &&
       info.width > capabilities.max_input_width) ||
      (capabilities.max_input_height > 0 &&
       info.height > capabilities.max_input_height)) {
    context.SetErrorCode("invalid_input");
    return Fail("the video is " + std::to_string(info.width) + "x" +
                    std::to_string(info.height) +
                    "; this model accepts at most " +
                    std::to_string(capabilities.max_input_width) + "x" +
                    std::to_string(capabilities.max_input_height),
                error);
  }
  return true;
}

bool CheckOutputSize(const MediaService& service, std::uint64_t width,
                     std::uint64_t height, std::uint64_t frames,
                     std::string* error) {
  const auto& limits = service.video_limits();
  if (width * height > limits.max_frame_pixels)
    return Fail("the output frames would be too large", error);
  if (frames > limits.max_frames * 8 ||
      width * height * frames > limits.max_total_pixels)
    return Fail("the output video would be too large", error);
  return true;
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
  CheckRequestOptions(audio_capabilities_.request_options);
  sample_rate_ = runner->SampleRate();
  channels_ = runner->Channels();
  if (sample_rate_ == 0 || sample_rate_ > 192000 || channels_ == 0 ||
      channels_ > 8)
    throw std::invalid_argument(
        "audio generation runner declares an invalid sample rate or channel "
        "count");
  if (audio_capabilities_.plan_only && !audio_capabilities_.score_output)
    throw std::invalid_argument(
        "audio generation runner declares plan_only without score_output");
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
  CheckRequestOptions(frame_capabilities_.request_options);
  for (const int factor : frame_capabilities_.upscale_factors) {
    if (factor < 2 || factor > 16)
      throw std::invalid_argument(
          "frame postprocess runner declares an upscale factor outside "
          "[2, 16]");
  }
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
  CheckRequestOptions(object_capabilities_.request_options);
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
  const std::uint32_t channels = audio.channels;
  const std::uint32_t width = float32 ? 4 : 2;
  // RIFF sizes are 32-bit: an 8-channel hour at 192 kHz does not fit.
  if (channels == 0 || channels > 8 || audio.sample_rate == 0 ||
      audio.samples.size() % channels != 0 ||
      audio.samples.size() >
          (std::numeric_limits<std::uint32_t>::max() - 64U) / width)
    return {};
  const std::uint32_t block_align = channels * width;
  const auto data_bytes =
      static_cast<std::uint32_t>(audio.samples.size() * width);
  std::string output;
  output.reserve(44U + data_bytes);
  output.append("RIFF", 4);
  AppendU32(&output, 36U + data_bytes);
  output.append("WAVEfmt ", 8);
  AppendU32(&output, 16);
  // 1 is integer PCM, 3 is IEEE float.
  AppendU16(&output, float32 ? 3 : 1);
  AppendU16(&output, static_cast<std::uint16_t>(channels));
  AppendU32(&output, audio.sample_rate);
  AppendU32(&output, audio.sample_rate * block_align);
  AppendU16(&output, static_cast<std::uint16_t>(block_align));
  AppendU16(&output, static_cast<std::uint16_t>(width * 8));
  output.append("data", 4);
  AppendU32(&output, data_bytes);
  for (const float sample : audio.samples) {
    if (!std::isfinite(sample))
      return {};
    const float bounded = std::clamp(sample, -1.0F, 1.0F);
    if (float32) {
      AppendU32(&output, std::bit_cast<std::uint32_t>(bounded));
    } else {
      AppendU16(&output, static_cast<std::uint16_t>(static_cast<std::int16_t>(
                             std::lround(bounded * 32767.0F))));
    }
  }
  return output;
}

std::string ObjectMediaType(std::string_view format) {
  if (format == "glb")
    return "model/gltf-binary";
  if (format == "gltf")
    return "model/gltf+json";
  if (format == "obj")
    return "model/obj";
  if (format == "stl")
    return "model/stl";
  return "application/octet-stream";
}

bool RunAudioJob(MediaService& service, AudioJob job, MediaJobContext& context,
                 std::string* error) {
  auto& runner = *service.audio();
  const auto& capabilities = service.audio_capabilities();
  const auto raw = context.directory() / "video.rgba";
  if (job.video_input) {
    MediaVideoInfo info;
    if (!DecodeInput(service, context,
                     {.fps = capabilities.video_format.fps,
                      .max_width = capabilities.video_format.max_width,
                      .max_height = capabilities.video_format.max_height,
                      .limits = {}},
                     raw, &info, error, kAudioVideoPixels))
      return false;
    experimental::MediaVideo video{.fps = info.fps, .frames = {}};
    video.frames.reserve(info.frames);
    RawFrameReader reader(raw, info.width, info.height);
    ext::ImageBuffer frame;
    while (video.frames.size() < info.frames && reader.Next(&frame))
      video.frames.push_back(std::move(frame));
    std::error_code ignored;
    std::filesystem::remove(raw, ignored);
    job.request.video = std::move(video);
    // An exact-length model follows the video when no duration was asked.
    // The request was validated before the length was known, so the derived
    // duration meets the same bounds now.
    if (!job.request.duration_seconds &&
        capabilities.duration == experimental::AudioDurationControl::kExact) {
      job.request.duration_seconds =
          static_cast<double>(info.frames) / info.fps;
      std::string field;
      std::string message;
      if (!experimental::ValidateAudioGenerationRequest(
              capabilities, job.request, &field, &message) ||
          !runner.ValidateRequest(job.request, &field, &message)) {
        context.SetErrorCode("invalid_input");
        return Fail("the video is " +
                        std::to_string(*job.request.duration_seconds) +
                        " seconds long: " + message,
                    error);
      }
    }
  }
  experimental::AudioGenerationResult result;
  {
    const std::lock_guard lock(service.runner_mutex());
    if (context.cancelled())
      return Fail("the job was cancelled", error);
    if (!runner.Generate(
            job.request, [&context] { return context.cancelled(); },
            [&context](std::string_view phase, std::uint64_t completed,
                       std::uint64_t total) {
              return context.Progress(phase, completed, total);
            },
            &result, error))
      return false;
  }
  job.request.video.reset();
  auto metadata = json::Value::object();
  metadata["finish"] =
      result.finish == experimental::AudioGenerationFinish::kTruncated
          ? "truncated"
          : "complete";
  if (result.seed)
    metadata["seed"] = static_cast<double>(*result.seed);
  if (!result.score.empty()) {
    if (!WriteFile(context.directory() / std::string(kScoreFile), result.score,
                   error))
      return false;
    context.Publish(std::string(kScoreFile), "text/plain; charset=utf-8");
    metadata["score_format"] = result.score_format;
  }
  if (job.request.plan_only) {
    if (result.score.empty())
      return Fail("the model returned no score", error);
    if (!WriteFile(context.directory() / std::string(kContentFile),
                   result.score, error))
      return false;
    context.Publish(std::string(kContentFile), "text/plain; charset=utf-8");
    context.SetMetadata(metadata);
    SetTelemetry(context, result.telemetry_json);
    return true;
  }
  auto& audio = result.audio;
  if (audio.sample_rate == 0)
    audio.sample_rate = service.sample_rate();
  if (audio.channels == 0)
    audio.channels = service.channels();
  if (audio.channels != service.channels() || audio.samples.empty() ||
      audio.samples.size() % audio.channels != 0 || audio.sample_rate > 192000)
    return Fail("the model returned invalid audio", error);
  const std::string wav = EncodeMediaWav(audio, job.float32);
  if (wav.empty())
    return Fail("the model returned non-finite audio or audio too long for WAV",
                error);
  metadata["sample_rate"] = static_cast<double>(audio.sample_rate);
  metadata["channels"] = static_cast<double>(audio.channels);
  metadata["seconds"] = static_cast<double>(audio.samples.size()) /
                        audio.channels / audio.sample_rate;
  if (job.mp4) {
    const auto wav_path = context.directory() / "audio.wav";
    if (!WriteFile(wav_path, wav, error) || !context.Progress("encode", 0, 0) ||
        !service.video_io().ReplaceAudio(
            context.directory() / std::string(kInputVideoFile), wav_path,
            context.directory() / std::string(kContentFile), error))
      return false;
    context.Publish(std::string(kContentFile), "video/mp4");
  } else {
    if (!WriteFile(context.directory() / std::string(kContentFile), wav, error))
      return false;
    context.Publish(std::string(kContentFile), "audio/wav");
  }
  context.SetMetadata(metadata);
  SetTelemetry(context, result.telemetry_json);
  return true;
}

ext::ImageBuffer UpscaleImage(MediaService& service,
                              const ext::ImageBuffer& input, int factor,
                              const ext::ParsedOptions& options,
                              const ext::CancellationCheck& is_cancelled) {
  auto& runner = *service.frames();
  ext::ImageBuffer output;
  std::string error;
  // A video job holds the runner for its whole clip. Wait for it, but stop
  // when the client goes away or the server stops, so a waiting request
  // never holds a connection or shutdown for the rest of that job.
  std::unique_lock lock(service.runner_mutex(), std::defer_lock);
  while (!lock.try_lock()) {
    if (is_cancelled && is_cancelled())
      throw std::runtime_error("the request was cancelled");
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  if (!runner.Prepare(input.width, input.height, options, &error) ||
      !runner.Upscale(input, factor, options, is_cancelled, &output, &error))
    throw std::runtime_error(error.empty() ? "upscaling failed" : error);
  if (output.width != input.width * factor ||
      output.height != input.height * factor ||
      output.rgba.size() != static_cast<std::size_t>(output.width) *
                                static_cast<std::size_t>(output.height) * 4)
    throw std::runtime_error("the model returned an image of the wrong size");
  return output;
}

bool RunVideoUpscaleJob(MediaService& service, const VideoUpscaleJob& job,
                        MediaJobContext& context, std::string* error) {
  auto& runner = *service.frames();
  const auto input_raw = context.directory() / "input.rgba";
  const auto output_raw = context.directory() / "output.rgba";
  MediaVideoInfo info;
  if (!DecodeInput(service, context, {}, input_raw, &info, error) ||
      !CheckInputSize(service, info, context, error))
    return false;
  const auto width = static_cast<std::uint64_t>(info.width) * job.factor;
  const auto height = static_cast<std::uint64_t>(info.height) * job.factor;
  if (!CheckOutputSize(service, width, height, info.frames, error)) {
    context.SetErrorCode("invalid_input");
    return false;
  }
  {
    const std::lock_guard lock(service.runner_mutex());
    if (!runner.Prepare(info.width, info.height, job.options, error))
      return false;
    RawFrameReader reader(input_raw, info.width, info.height);
    RawFrameWriter writer(output_raw);
    ext::ImageBuffer frame;
    ext::ImageBuffer upscaled;
    for (std::size_t index = 0; index < info.frames; ++index) {
      if (!context.Progress("upscale", index, info.frames))
        return Fail("the job was cancelled", error);
      if (!reader.Next(&frame))
        return Fail("the decoded video ended early", error);
      upscaled = {};
      if (!runner.Upscale(
              frame, job.factor, job.options,
              [&context] { return context.cancelled(); }, &upscaled, error))
        return false;
      if (static_cast<std::uint64_t>(upscaled.width) != width ||
          static_cast<std::uint64_t>(upscaled.height) != height ||
          upscaled.rgba.size() != width * height * 4)
        return Fail("the model returned a frame of the wrong size", error);
      if (!writer.Write(upscaled))
        return Fail("cannot write upscaled frames", error);
    }
    if (!writer.Close())
      return Fail("cannot write upscaled frames", error);
  }
  std::error_code ignored;
  std::filesystem::remove(input_raw, ignored);
  if (!context.Progress("encode", info.frames, info.frames) ||
      !service.video_io().Encode(
          output_raw, static_cast<int>(width), static_cast<int>(height),
          info.fps,
          info.has_audio ? context.directory() / std::string(kInputVideoFile)
                         : std::filesystem::path(),
          context.directory() / std::string(kContentFile), error))
    return false;
  std::filesystem::remove(output_raw, ignored);
  context.Publish(std::string(kContentFile), "video/mp4");
  auto metadata = json::Value::object();
  metadata["size"] = std::to_string(width) + "x" + std::to_string(height);
  metadata["frames"] = static_cast<double>(info.frames);
  metadata["fps"] = info.fps;
  context.SetMetadata(metadata);
  return true;
}

bool RunVideoInterpolateJob(MediaService& service,
                            const VideoInterpolateJob& job,
                            MediaJobContext& context, std::string* error) {
  auto& runner = *service.frames();
  const auto max_times = static_cast<std::size_t>(
      std::max(0, service.frame_capabilities().max_interpolation_times));
  const auto input_raw = context.directory() / "input.rgba";
  const auto output_raw = context.directory() / "output.rgba";
  MediaVideoInfo info;
  if (!DecodeInput(service, context, {}, input_raw, &info, error) ||
      !CheckInputSize(service, info, context, error))
    return false;
  const double target = job.fps > 0.0 ? job.fps : info.fps * job.multiplier;
  if (!(target > info.fps)) {
    context.SetErrorCode("invalid_input");
    return Fail("the target frame rate must exceed the source rate of " +
                    std::to_string(info.fps) + " fps",
                error);
  }
  // A multiplier meets the same ceiling as a requested `fps`.
  constexpr double kMaxTargetFps = 240.0;
  if (target > kMaxTargetFps) {
    context.SetErrorCode("invalid_input");
    return Fail("the target frame rate " + std::to_string(target) +
                    " fps is above 240 fps",
                error);
  }
  // Bound the output before building the schedule, which holds one entry
  // per output frame.
  const double estimate =
      std::floor(static_cast<double>(info.frames - 1) * target / info.fps) + 2;
  if (!CheckOutputSize(service, static_cast<std::uint64_t>(info.width),
                       static_cast<std::uint64_t>(info.height),
                       static_cast<std::uint64_t>(std::min(estimate, 1e15)),
                       error)) {
    context.SetErrorCode("invalid_input");
    return false;
  }
  const auto schedule =
      experimental::InterpolationSchedule(info.frames, info.fps, target);
  {
    const std::lock_guard lock(service.runner_mutex());
    if (!runner.Prepare(info.width, info.height, job.options, error))
      return false;
    RawFrameReader reader(input_raw, info.width, info.height);
    RawFrameWriter writer(output_raw);
    // `next` is source frame `loaded - 1`.
    ext::ImageBuffer next;
    std::size_t loaded = 0;
    if (!reader.Next(&next))
      return Fail("the decoded video is empty", error);
    loaded = 1;
    std::size_t position = 0;
    std::vector<float> times;
    std::vector<ext::ImageBuffer> produced;
    while (position < schedule.size()) {
      const std::size_t index = schedule[position].index;
      while (loaded < index + 1) {
        if (!reader.Next(&next))
          return Fail("the decoded video ended early", error);
        ++loaded;
      }
      if (!context.Progress("interpolate", position, schedule.size()))
        return Fail("the job was cancelled", error);
      if (schedule[position].time == 0.0F) {
        if (!writer.Write(next))
          return Fail("cannot write interpolated frames", error);
        ++position;
        continue;
      }
      // Intermediate frames between `index` and `index + 1`.
      ext::ImageBuffer first = std::move(next);
      if (!reader.Next(&next))
        return Fail("the decoded video ended early", error);
      ++loaded;
      times.clear();
      while (position + times.size() < schedule.size() &&
             schedule[position + times.size()].index == index &&
             schedule[position + times.size()].time > 0.0F)
        times.push_back(schedule[position + times.size()].time);
      for (std::size_t start = 0; start < times.size();) {
        const std::size_t count =
            max_times == 0 ? times.size() - start
                           : std::min(max_times, times.size() - start);
        produced.clear();
        if (!runner.Interpolate(
                first, next, std::span(times).subspan(start, count),
                job.options, [&context] { return context.cancelled(); },
                &produced, error))
          return false;
        if (produced.size() != count)
          return Fail("the model returned the wrong number of frames", error);
        for (const auto& frame : produced) {
          if (frame.width != info.width || frame.height != info.height ||
              frame.rgba.size() != static_cast<std::size_t>(info.width) *
                                       static_cast<std::size_t>(info.height) *
                                       4)
            return Fail("the model returned a frame of the wrong size", error);
          if (!writer.Write(frame))
            return Fail("cannot write interpolated frames", error);
        }
        start += count;
      }
      position += times.size();
    }
    if (!writer.Close())
      return Fail("cannot write interpolated frames", error);
  }
  std::error_code ignored;
  std::filesystem::remove(input_raw, ignored);
  if (!context.Progress("encode", schedule.size(), schedule.size()) ||
      !service.video_io().Encode(
          output_raw, info.width, info.height, target,
          info.has_audio ? context.directory() / std::string(kInputVideoFile)
                         : std::filesystem::path(),
          context.directory() / std::string(kContentFile), error))
    return false;
  std::filesystem::remove(output_raw, ignored);
  context.Publish(std::string(kContentFile), "video/mp4");
  auto metadata = json::Value::object();
  metadata["size"] =
      std::to_string(info.width) + "x" + std::to_string(info.height);
  metadata["frames"] = static_cast<double>(schedule.size());
  metadata["source_frames"] = static_cast<double>(info.frames);
  metadata["fps"] = target;
  metadata["source_fps"] = info.fps;
  context.SetMetadata(metadata);
  return true;
}

bool RunObjectJob(MediaService& service,
                  const experimental::ObjectGenerationRequest& job,
                  MediaJobContext& context, std::string* error) {
  experimental::ObjectGenerationResult result;
  {
    const std::lock_guard lock(service.runner_mutex());
    if (context.cancelled())
      return Fail("the job was cancelled", error);
    if (!service.objects()->Generate(
            job, [&context] { return context.cancelled(); },
            [&context](std::string_view phase, std::uint64_t completed,
                       std::uint64_t total) {
              return context.Progress(phase, completed, total);
            },
            &result, error))
      return false;
  }
  if (result.data.empty())
    return Fail("the model returned no object", error);
  if (!WriteFile(
          context.directory() / std::string(kContentFile),
          std::string_view(reinterpret_cast<const char*>(result.data.data()),
                           result.data.size()),
          error))
    return false;
  context.Publish(std::string(kContentFile), ObjectMediaType(job.format));
  auto metadata = json::Value::object();
  metadata["format"] = job.format;
  if (result.seed)
    metadata["seed"] = static_cast<double>(*result.seed);
  context.SetMetadata(metadata);
  SetTelemetry(context, result.telemetry_json);
  return true;
}

}  // namespace gufo::server
