#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "src/ext/audio_generation.hpp"
#include "src/formats/audio_decode/cpp/audio.hpp"
#include "src/formats/image/image.hpp"
#include "src/formats/json/cpp/json.hpp"
#include "src/serving/api/model_service_host.hpp"
#include "src/serving/media/media_service/cpp/media_service.hpp"

struct GufoApiMediaImage {
  gufo::ext::ImageBuffer image;
};
struct GufoApiMediaAudio {
  gufo::ext::experimental::MediaAudio audio;
};

namespace gufo::server {
namespace {

namespace experimental = ext::experimental;

struct Refusal {
  int status{400};
  std::string param;
  std::string message;
  std::string code{"invalid_request"};
};

struct Refuse {
  GufoApiMediaRefuseFn refuse;
  void* out;

  void operator()(int status, std::string_view param, std::string_view message,
                  std::string_view code) const {
    refuse(out, status, Slice(param), Slice(message), Slice(code));
  }

  /// Runs `body`, and refuses with what it throws.
  template<class F>
  void Guard(const F& body) const noexcept {
    try {
      body();
    } catch (const Refusal& refusal) {
      (*this)(refusal.status, refusal.param, refusal.message, refusal.code);
    } catch (const std::invalid_argument& error) {
      (*this)(400, {}, error.what(), "invalid_request");
    } catch (const std::exception& error) {
      (*this)(500, {}, error.what(), "media_failed");
    } catch (...) {
      (*this)(500, {}, "unknown server error", "media_failed");
    }
  }
};

std::uint32_t SupportOf(experimental::MediaSupport support) {
  switch (support) {
    case experimental::MediaSupport::kUnsupported:
      return GUFO_API_MEDIA_UNSUPPORTED;
    case experimental::MediaSupport::kOptional:
      return GUFO_API_MEDIA_OPTIONAL;
    case experimental::MediaSupport::kRequired:
      return GUFO_API_MEDIA_REQUIRED;
  }
  throw std::logic_error("unknown media support");
}

std::uint32_t TypeOf(ext::OptionType type) {
  switch (type) {
    case ext::OptionType::kBoolean:
      return GUFO_API_OPTION_BOOLEAN;
    case ext::OptionType::kInteger:
      return GUFO_API_OPTION_INTEGER;
    case ext::OptionType::kNumber:
      return GUFO_API_OPTION_NUMBER;
    case ext::OptionType::kString:
    case ext::OptionType::kPath:
      return GUFO_API_OPTION_STRING;
  }
  throw std::logic_error("unknown option type");
}

MediaService& ServiceOf(void* context) {
  return *static_cast<MediaService*>(context);
}

void Facts(void* context, GufoApiMediaFactsFn pass, GufoApiMediaRefuseFn refuse,
           void* out) noexcept {
  Refuse{refuse, out}.Guard([&] {
    const auto& service = ServiceOf(context);
    GufoApiMediaFacts facts{};
    facts.model = Slice(service.model_id());
    std::vector<GufoHttpSliceView> formats;
    std::vector<std::int32_t> factors;
    std::vector<GufoApiMediaOption> options;
    const auto add_formats = [&](const std::vector<std::string>& names) {
      for (const auto& name : names)
        formats.push_back(Slice(name));
    };
    const auto add_options = [&](const experimental::MediaRequestOptions& all) {
      for (const auto& spec : all) {
        GufoApiMediaOption option{};
        option.name = Slice(spec.name);
        option.kind = TypeOf(spec.type);
        options.push_back(option);
      }
    };
    switch (service.capability()) {
      case MediaCapability::kAudioGeneration: {
        const auto& can = service.audio_capabilities();
        facts.image = SupportOf(can.image);
        facts.video = SupportOf(can.video);
        facts.reference_audio = SupportOf(can.reference_audio);
        add_formats(can.score_formats);
        add_options(can.request_options);
        break;
      }
      case MediaCapability::kFramePostprocess: {
        const auto& can = service.frame_capabilities();
        facts.interpolate = can.interpolate;
        factors.assign(can.upscale_factors.begin(), can.upscale_factors.end());
        facts.max_width = can.max_input_width;
        facts.max_height = can.max_input_height;
        add_options(can.request_options);
        break;
      }
      case MediaCapability::kObjectGeneration: {
        const auto& can = service.object_capabilities();
        facts.prompt = SupportOf(can.prompt);
        facts.image = SupportOf(can.image);
        facts.seed = can.seed;
        facts.steps = can.steps;
        facts.guidance = can.guidance;
        add_formats(can.formats);
        add_options(can.request_options);
        break;
      }
    }
    facts.formats = formats.data();
    facts.formats_len = formats.size();
    facts.factors = factors.data();
    facts.factors_len = factors.size();
    facts.options = options.data();
    facts.options_len = options.size();
    pass(out, &facts);
  });
}

ext::ParsedOptions OptionsOf(const GufoApiMediaOption* options,
                             std::size_t count) {
  ext::ParsedOptions parsed;
  for (const auto& option : std::span(options, count)) {
    std::string name(Text(option.name));
    switch (option.kind) {
      case GUFO_API_OPTION_BOOLEAN:
        parsed.emplace(std::move(name), option.boolean);
        break;
      case GUFO_API_OPTION_INTEGER:
        parsed.emplace(std::move(name), option.integer);
        break;
      case GUFO_API_OPTION_NUMBER:
        parsed.emplace(std::move(name), option.number);
        break;
      default:
        parsed.emplace(std::move(name), std::string(Text(option.text)));
    }
  }
  return parsed;
}

template<class T>
std::optional<T> Optional(const T* value) {
  return value == nullptr ? std::nullopt : std::optional<T>(*value);
}

std::optional<std::string> OptionalText(const GufoHttpSliceView* value) {
  if (value == nullptr)
    return std::nullopt;
  return std::string(Text(*value));
}

bool HasVideo(const GufoApiMediaVideo& video) {
  return video.bytes.len != 0 || video.job.len != 0;
}

/// Puts the input video into the job's directory. The store calls it before
/// `Create` returns, so it may borrow the request.
MediaStage StageVideo(MediaService& service, const GufoApiMediaVideo& video) {
  return [&service, &video](const std::filesystem::path& directory,
                            std::string* error) {
    const auto destination = directory / std::string(kInputVideoFile);
    if (video.bytes.len != 0) {
      const auto bytes = Text(video.bytes);
      std::ofstream output(destination, std::ios::binary | std::ios::trunc);
      output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
      output.close();
      if (output.fail()) {
        *error = "cannot store the uploaded video";
        return false;
      }
      return true;
    }
    if (video.job.len == 0)
      return true;
    MediaJobFile file;
    std::error_code copy_error;
    if (service.store().File(Text(video.job), kContentFile, &file) ==
        MediaJobResult::kOk)
      std::filesystem::copy_file(file.path, destination, copy_error);
    else
      copy_error = std::make_error_code(std::errc::no_such_file_or_directory);
    if (copy_error) {
      *error = "the video_id content is no longer available";
      return false;
    }
    return true;
  };
}

/// What a call that creates a job was given.
struct Creation {
  MediaService& service;
  const GufoApiMediaJobRequest& request;
  GufoApiMediaCreatedFn created;
  void* out;

  void Create(std::string_view prefix, std::string_view kind,
              json::Value metadata, MediaWork work) const {
    if (request.check_only)
      return;
    auto made = service.store().Create(
        prefix, std::string(kind), service.model_id(), std::move(metadata),
        HasVideo(request.video) ? StageVideo(service, request.video)
                                : MediaStage{},
        std::move(work), std::string(Text(request.suffix)));
    switch (made.result) {
      case MediaJobResult::kOk:
        break;
      case MediaJobResult::kQueueFull:
        throw Refusal{429, {}, made.error, "queue_full"};
      case MediaJobResult::kExists:
        throw Refusal{409, {}, made.error, "job_exists"};
      case MediaJobResult::kStageFailed:
        throw Refusal{400, {}, made.error, "invalid_request"};
      default:
        throw Refusal{503, {}, made.error, "storage_unavailable"};
    }
    const std::string fields = made.job->metadata.dump();
    created(out, Slice(made.job->id), made.job->created_at, Slice(fields));
  }
};

[[noreturn]] void Reject(std::string field, std::string message) {
  throw Refusal{
      400, std::move(field),
      message.empty() ? "the model rejected the request" : std::move(message)};
}

void CreateAudio(void* context, const GufoApiMediaJobRequest* request,
                 const GufoApiAudioJob* asked, GufoApiMediaCreatedFn created,
                 GufoApiMediaRefuseFn refuse, void* out) noexcept {
  Refuse{refuse, out}.Guard([&] {
    auto& service = ServiceOf(context);
    experimental::AudioGenerationRequest generation;
    generation.kind = asked->music
                          ? experimental::AudioGenerationKind::kMusic
                          : experimental::AudioGenerationKind::kSoundEffects;
    generation.prompt = Text(asked->prompt);
    generation.negative_prompt = Text(asked->negative_prompt);
    generation.lyrics = Text(asked->lyrics);
    generation.language = OptionalText(asked->language);
    generation.bpm = Optional(asked->bpm);
    generation.key = OptionalText(asked->key);
    generation.beats_per_bar = Optional(asked->beats_per_bar);
    generation.duration_seconds = Optional(asked->duration);
    generation.score = Text(asked->score);
    generation.score_format = Text(asked->score_format);
    generation.plan_only = asked->plan_only;
    generation.guidance = Optional(asked->guidance);
    generation.steps = Optional(asked->steps);
    generation.seed = Optional(asked->seed);
    const bool video = HasVideo(request->video);
    // Present-or-absent is all validation reads; the job decodes the video.
    if (video)
      generation.video = experimental::MediaVideo{};
    if (asked->image != nullptr)
      generation.image = std::move(asked->image->image);
    if (asked->reference_audio != nullptr)
      generation.reference_audio = std::move(asked->reference_audio->audio);
    generation.options = OptionsOf(request->options, request->options_len);
    std::string field;
    std::string message;
    std::string code;
    if (!experimental::ValidateAudioGenerationRequest(
            service.audio_capabilities(), generation, &field, &message, &code))
      throw Refusal{400, field, message, code};
    if (!service.audio()->ValidateRequest(generation, &field, &message))
      Reject(field, message);
    generation.video.reset();
    const auto format = Text(asked->response_format);
    auto metadata = json::Value::object();
    metadata["response_format"] =
        generation.plan_only ? "score" : std::string(format);
    if (generation.duration_seconds)
      metadata["duration"] = *generation.duration_seconds;
    AudioJob job{.request = std::move(generation),
                 .video_input = video,
                 .mp4 = format == "mp4",
                 .float32 = format == "wav_float"};
    Creation{service, *request, created, out}.Create(
        "audio", asked->music ? "music" : "sound_effects", std::move(metadata),
        // The store runs the work once: hand the request, with its decoded
        // audio and image, to the job without a copy.
        [&service, job = std::move(job)](MediaJobContext& running,
                                         std::string* error) mutable {
          return RunAudioJob(service, std::move(job), running, error);
        });
  });
}

void CreateUpscale(void* context, const GufoApiMediaJobRequest* request,
                   std::int32_t factor, GufoApiMediaCreatedFn created,
                   GufoApiMediaRefuseFn refuse, void* out) noexcept {
  Refuse{refuse, out}.Guard([&] {
    auto& service = ServiceOf(context);
    VideoUpscaleJob job{
        .factor = factor,
        .options = OptionsOf(request->options, request->options_len)};
    auto metadata = json::Value::object();
    metadata["scale"] = factor;
    Creation{service, *request, created, out}.Create(
        "video", "video_upscale", std::move(metadata),
        [&service, job = std::move(job)](MediaJobContext& running,
                                         std::string* error) {
          return RunVideoUpscaleJob(service, job, running, error);
        });
  });
}

void CreateInterpolate(void* context, const GufoApiMediaJobRequest* request,
                       const double* fps, const double* multiplier,
                       GufoApiMediaCreatedFn created,
                       GufoApiMediaRefuseFn refuse, void* out) noexcept {
  Refuse{refuse, out}.Guard([&] {
    auto& service = ServiceOf(context);
    VideoInterpolateJob job{
        .fps = Optional(fps).value_or(0.0),
        .multiplier = Optional(multiplier).value_or(0.0),
        .options = OptionsOf(request->options, request->options_len)};
    auto metadata = json::Value::object();
    if (fps != nullptr)
      metadata["fps"] = *fps;
    else
      metadata["multiplier"] = *multiplier;
    Creation{service, *request, created, out}.Create(
        "video", "video_interpolate", std::move(metadata),
        [&service, job = std::move(job)](MediaJobContext& running,
                                         std::string* error) {
          return RunVideoInterpolateJob(service, job, running, error);
        });
  });
}

void CreateObject(void* context, const GufoApiMediaJobRequest* request,
                  const GufoApiObjectJob* asked, GufoApiMediaCreatedFn created,
                  GufoApiMediaRefuseFn refuse, void* out) noexcept {
  Refuse{refuse, out}.Guard([&] {
    auto& service = ServiceOf(context);
    experimental::ObjectGenerationRequest generation;
    generation.prompt = Text(asked->prompt);
    if (asked->image != nullptr)
      generation.image = std::move(asked->image->image);
    generation.seed = Optional(asked->seed);
    generation.steps = Optional(asked->steps);
    generation.guidance = Optional(asked->guidance);
    generation.format = Text(asked->format);
    generation.options = OptionsOf(request->options, request->options_len);
    std::string field;
    std::string message;
    if (!service.objects()->ValidateRequest(generation, &field, &message))
      Reject(field, message);
    auto metadata = json::Value::object();
    metadata["format"] = generation.format;
    Creation{service, *request, created, out}.Create(
        "object", "object", std::move(metadata),
        [&service, generation = std::move(generation)](MediaJobContext& running,
                                                       std::string* error) {
          return RunObjectJob(service, generation, running, error);
        });
  });
}

}  // namespace

GufoApiMediaRunner MediaHost(MediaService& service) {
  GufoApiMediaRunner host{};
  host.context = &service;
  host.jobs = service.store().jobs();
  switch (service.capability()) {
    case MediaCapability::kAudioGeneration:
      host.capability = GUFO_API_AUDIO_GENERATION;
      break;
    case MediaCapability::kFramePostprocess:
      host.capability = GUFO_API_FRAME_POSTPROCESS;
      break;
    case MediaCapability::kObjectGeneration:
      host.capability = GUFO_API_OBJECT_GENERATION;
      break;
  }
  host.facts = Facts;
  host.serves = [](void* context, GufoHttpSliceView model) noexcept {
    return ServiceOf(context).serves_model(Text(model));
  };
  host.decode_image = [](GufoHttpSliceView bytes, std::int32_t* width,
                         std::int32_t* height, GufoApiMediaRefuseFn refuse,
                         void* out) noexcept -> GufoApiMediaImage* {
    std::unique_ptr<GufoApiMediaImage> decoded;
    Refuse{refuse, out}.Guard([&] {
      auto image = core::DecodeImageRgba(std::span(bytes.data, bytes.len));
      decoded = std::make_unique<GufoApiMediaImage>(
          ext::ImageBuffer{.width = static_cast<int>(image.width),
                           .height = static_cast<int>(image.height),
                           .rgba = std::move(image.rgba)});
      *width = decoded->image.width;
      *height = decoded->image.height;
    });
    return decoded.release();
  };
  host.image_free = [](GufoApiMediaImage* image) noexcept { delete image; };
  host.decode_audio = [](GufoHttpSliceView bytes, GufoApiMediaRefuseFn refuse,
                         void* out) noexcept -> GufoApiMediaAudio* {
    std::unique_ptr<GufoApiMediaAudio> decoded;
    Refuse{refuse, out}.Guard([&] {
      auto audio = core::DecodeAudio(std::as_bytes(std::span(Text(bytes))),
                                     {.formats = core::AudioFormats::kAll,
                                      .max_channels = 8,
                                      .min_sample_rate = 1,
                                      .max_sample_rate = 192000,
                                      .max_seconds = 600,
                                      .max_pcm_bits = 32,
                                      .downmix_mono = false});
      decoded = std::make_unique<GufoApiMediaAudio>(
          experimental::MediaAudio{.sample_rate = audio.sample_rate,
                                   .channels = audio.channels,
                                   .samples = std::move(audio.samples)});
    });
    return decoded.release();
  };
  host.audio_free = [](GufoApiMediaAudio* audio) noexcept { delete audio; };
  host.create_audio = CreateAudio;
  host.create_upscale = CreateUpscale;
  host.create_interpolate = CreateInterpolate;
  host.create_object = CreateObject;
  host.upscale = [](void* context, const GufoApiMediaImage* image,
                    std::int32_t factor, const GufoApiMediaOption* options,
                    std::size_t options_len, GufoApiCancel cancel,
                    GufoApiMediaPngFn pass, GufoApiMediaRefuseFn refuse,
                    void* out) noexcept {
    Refuse{refuse, out}.Guard([&] {
      const auto upscaled =
          UpscaleImage(ServiceOf(context), image->image, factor,
                       OptionsOf(options, options_len), Cancellation(cancel));
      const auto png = core::EncodePngRgba(
          static_cast<std::uint32_t>(upscaled.width),
          static_cast<std::uint32_t>(upscaled.height), upscaled.rgba);
      pass(out, upscaled.width, upscaled.height, {png.data(), png.size()});
    });
  };
  return host;
}

}  // namespace gufo::server
