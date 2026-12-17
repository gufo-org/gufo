#include "src/serving/api/media_api.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <exception>
#include <fstream>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "src/formats/audio_decode/cpp/audio.hpp"
#include "src/formats/base64/cpp/base64.hpp"
#include "src/formats/image/image.hpp"
#include "src/platform/os/mapped_file.hpp"
#include "src/serving/api/api_routes.hpp"
#include "src/serving/api/multipart.hpp"

namespace gufo::server {
namespace {

namespace experimental = ext::experimental;
using experimental::MediaSupport;

// One job route family.
struct Route {
  std::string_view path;
  std::string_view kind;
  std::string_view object;
  std::string_view id_prefix;
  MediaCapability capability;
};

constexpr Route kMusic{"/v1/audio/music", "music", "audio.music", "audio",
                       MediaCapability::kAudioGeneration};
constexpr Route kSoundEffects{"/v1/audio/sound-effects", "sound_effects",
                              "audio.sound_effects", "audio",
                              MediaCapability::kAudioGeneration};
constexpr Route kVideoUpscale{"/v1/videos/upscale", "video_upscale",
                              "video.upscale", "video",
                              MediaCapability::kFramePostprocess};
constexpr Route kVideoInterpolate{"/v1/videos/interpolate", "video_interpolate",
                                  "video.interpolation", "video",
                                  MediaCapability::kFramePostprocess};
constexpr Route kObjects{"/v1/3d/generations", "object", "3d.generation",
                         "object", MediaCapability::kObjectGeneration};
constexpr std::string_view kImageUpscalePath = "/v1/images/upscale";

constexpr Route kJobRoutes[] = {kMusic, kSoundEffects, kVideoUpscale,
                                kVideoInterpolate, kObjects};

// An answer before inference, naming the offending field when there is one.
struct RequestError {
  int status{400};
  std::string param;
  std::string message;
  std::string code{"invalid_request"};
};

[[noreturn]] void Reject(std::string param, std::string message,
                         std::string code = "invalid_request") {
  throw RequestError{.status = 400,
                     .param = std::move(param),
                     .message = std::move(message),
                     .code = std::move(code)};
}

std::string_view Reason(int status) {
  switch (status) {
    case 200:
      return "OK";
    case 202:
      return "Accepted";
    case 400:
      return "Bad Request";
    case 404:
      return "Not Found";
    case 405:
      return "Method Not Allowed";
    case 409:
      return "Conflict";
    case 429:
      return "Too Many Requests";
    case 503:
      return "Service Unavailable";
    default:
      return "Internal Server Error";
  }
}

HttpResponse JsonResponse(int status, const json::Value& body) {
  return {.status = status,
          .reason = std::string(Reason(status)),
          .body = body.dump(),
          .headers = {{"Content-Type", "application/json"}},
          .streaming_body = {},
          .log_details = {}};
}

HttpResponse ErrorResponse(int status, const std::string& message,
                           const std::string& code,
                           const std::string& param = {}) {
  auto error = json::Value::object();
  error["message"] = message;
  error["type"] = status < 500 ? "invalid_request_error" : "server_error";
  error["code"] = code;
  if (param.empty())
    error["param"] = nullptr;
  else
    error["param"] = param;
  auto body = json::Value::object();
  body["error"] = std::move(error);
  return JsonResponse(status, body);
}

// ---------------------------------------------------------------------------
// Request bodies: JSON or multipart/form-data, read into one shape.
// ---------------------------------------------------------------------------

struct Form {
  json::Value fields = json::Value::object();
  std::map<std::string, std::string, std::less<>> uploads;

  [[nodiscard]] bool has(std::string_view name) const {
    return fields.find(std::string(name)) != nullptr ||
           uploads.find(name) != uploads.end();
  }
};

Form ReadForm(const HttpRequest& request) {
  Form form;
  const std::string content_type = request.header("content-type");
  if (content_type.starts_with("application/json")) {
    try {
      form.fields = json::parse(request.body);
    } catch (const std::exception& error) {
      Reject({}, std::string("invalid JSON: ") + error.what(), "invalid_json");
    }
    if (!form.fields.is_object())
      Reject({}, "the request body must be a JSON object", "invalid_json");
    return form;
  }
  if (!content_type.starts_with("multipart/form-data"))
    Reject({}, "Content-Type must be application/json or multipart/form-data",
           "invalid_content_type");
  const MultipartResult result = ParseMultipart(
      content_type, request.body, {.max_fields = 64, .unique_names = true},
      [&form](const MultipartField& field) {
        const std::string name(field.name);
        // `gufo` is JSON whether sent as text or as a file part
        // (`curl -F gufo=@options.json`); an upload would never be read.
        if (name == "gufo") {
          try {
            form.fields[name] = json::parse(field.content);
          } catch (const std::exception&) {
            Reject("gufo", "gufo must be a JSON object", "invalid_type");
          }
        } else if (field.has_filename) {
          form.uploads.emplace(name, std::string(field.content));
        } else {
          form.fields[name] = std::string(field.content);
        }
        return true;
      });
  if (result.status == MultipartStatus::kDuplicateField)
    Reject(result.detail, "multipart field is repeated: " + result.detail,
           "invalid_multipart");
  if (result.status != MultipartStatus::kComplete)
    Reject({},
           result.detail.empty() ? "invalid multipart/form-data body"
                                 : result.detail,
           "invalid_multipart");
  return form;
}

// Every field outside `allowed` is refused: unknown fields are never dropped.
void CheckKnownFields(const Form& form,
                      std::span<const std::string_view> allowed) {
  const auto known = [&](std::string_view name) {
    return std::ranges::find(allowed, name) != allowed.end();
  };
  for (const auto& [name, value] : form.fields.members()) {
    if (!known(name))
      Reject(name, "unknown parameter '" + name + "' for this route",
             "unknown_parameter");
  }
  for (const auto& [name, value] : form.uploads) {
    if (!known(name))
      Reject(name, "unknown parameter '" + name + "' for this route",
             "unknown_parameter");
  }
}

std::optional<std::string> String(const Form& form, const std::string& name) {
  if (form.uploads.contains(name))
    Reject(name, name + " must be a string", "invalid_type");
  const auto* value = form.fields.find(name);
  if (value == nullptr || value->is_null())
    return std::nullopt;
  if (!value->is_string())
    Reject(name, name + " must be a string", "invalid_type");
  return value->str();
}

std::optional<double> Number(const Form& form, const std::string& name) {
  if (form.uploads.contains(name))
    Reject(name, name + " must be a number", "invalid_type");
  const auto* value = form.fields.find(name);
  if (value == nullptr || value->is_null())
    return std::nullopt;
  double number = 0.0;
  if (value->is_number()) {
    number = value->as_double();
  } else if (value->is_string()) {
    // Multipart text fields carry numbers as text.
    const std::string& text = value->str();
    std::size_t end = 0;
    try {
      number = std::stod(text, &end);
    } catch (const std::exception&) {
      end = 0;
    }
    if (text.empty() || end != text.size())
      Reject(name, name + " must be a number", "invalid_type");
  } else {
    Reject(name, name + " must be a number", "invalid_type");
  }
  if (!std::isfinite(number))
    Reject(name, name + " must be finite", "invalid_value");
  return number;
}

std::optional<std::int64_t> Integer(const Form& form, const std::string& name) {
  const auto number = Number(form, name);
  if (!number)
    return std::nullopt;
  constexpr double kLimit = 9007199254740992.0;  // 2^53
  if (std::trunc(*number) != *number || std::fabs(*number) > kLimit)
    Reject(name, name + " must be an integer", "invalid_type");
  return static_cast<std::int64_t>(*number);
}

std::optional<bool> Boolean(const Form& form, const std::string& name) {
  if (form.uploads.contains(name))
    Reject(name, name + " must be a boolean", "invalid_type");
  const auto* value = form.fields.find(name);
  if (value == nullptr || value->is_null())
    return std::nullopt;
  if (value->is_bool())
    return value->as_bool();
  if (value->is_string() && (value->str() == "true" || value->str() == "false"))
    return value->str() == "true";
  Reject(name, name + " must be a boolean", "invalid_type");
}

// An upload, or a string holding a base64 data URL.
std::optional<std::string> MediaBytes(const Form& form,
                                      const std::string& name) {
  if (const auto upload = form.uploads.find(name);
      upload != form.uploads.end()) {
    if (upload->second.empty())
      Reject(name, name + " is empty", "invalid_value");
    return upload->second;
  }
  const auto text = String(form, name);
  if (!text)
    return std::nullopt;
  const std::string_view url = *text;
  const auto comma = url.find(',');
  if (!url.starts_with("data:") || comma == std::string_view::npos ||
      !url.substr(0, comma).ends_with(";base64"))
    Reject(name, name + " must be a file upload or a base64 data URL",
           "invalid_value");
  std::string bytes;
  if (core::DecodeBase64(url.substr(comma + 1), {.canonical = false}, bytes) !=
          core::Base64Status::kOk ||
      bytes.empty())
    Reject(name, name + " is not valid base64", "invalid_value");
  return bytes;
}

ext::ImageBuffer DecodeImageField(const std::string& name,
                                  const std::string& bytes) {
  try {
    auto image = core::DecodeImageRgba(std::span<const std::uint8_t>(
        reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()));
    return {.width = static_cast<int>(image.width),
            .height = static_cast<int>(image.height),
            .rgba = std::move(image.rgba)};
  } catch (const std::exception& error) {
    Reject(name, name + ": " + error.what(), "invalid_image");
  }
}

experimental::MediaAudio DecodeAudioField(const std::string& name,
                                          const std::string& bytes) {
  try {
    auto audio = core::DecodeAudio(std::as_bytes(std::span(bytes)),
                                   {.formats = core::AudioFormats::kAll,
                                    .max_channels = 8,
                                    .min_sample_rate = 1,
                                    .max_sample_rate = 192000,
                                    .max_seconds = 600,
                                    .max_pcm_bits = 32,
                                    .downmix_mono = false});
    return {.sample_rate = audio.sample_rate,
            .channels = audio.channels,
            .samples = std::move(audio.samples)};
  } catch (const std::exception& error) {
    Reject(name, name + ": " + error.what(), "invalid_audio");
  }
}

// Declared request options from the `gufo` object.
ext::ParsedOptions RequestOptions(
    const Form& form, const experimental::MediaRequestOptions& specs) {
  ext::ParsedOptions options;
  const auto* object = form.fields.find("gufo");
  if (object == nullptr || object->is_null())
    return options;
  if (!object->is_object())
    Reject("gufo", "gufo must be a JSON object", "invalid_type");
  for (const auto& [name, value] : object->members()) {
    const std::string param = "gufo." + name;
    const auto spec = std::ranges::find(specs, name, &ext::OptionSpec::name);
    if (spec == specs.end())
      Reject(param, "this model does not accept '" + param + "'",
             "unsupported_parameter");
    switch (spec->type) {
      case ext::OptionType::kBoolean:
        if (!value.is_bool())
          Reject(param, param + " must be a boolean", "invalid_type");
        options.emplace(name, value.as_bool());
        break;
      case ext::OptionType::kInteger: {
        const double number = value.as_double();
        if (!value.is_number() || std::trunc(number) != number ||
            std::fabs(number) > 9007199254740992.0)
          Reject(param, param + " must be an integer", "invalid_type");
        options.emplace(name, static_cast<std::int64_t>(number));
        break;
      }
      case ext::OptionType::kNumber:
        if (!value.is_number())
          Reject(param, param + " must be a number", "invalid_type");
        options.emplace(name, value.as_double());
        break;
      case ext::OptionType::kString:
      case ext::OptionType::kPath:
        if (!value.is_string())
          Reject(param, param + " must be a string", "invalid_type");
        options.emplace(name, value.str());
        break;
    }
  }
  return options;
}

void CheckModel(const Form& form, const MediaService& service) {
  if (const auto model = String(form, "model");
      model && !service.serves_model(*model))
    throw RequestError{.status = 404,
                       .param = "model",
                       .message = "model '" + *model + "' is not served here",
                       .code = "model_not_found"};
}

void CheckSupport(MediaSupport support, bool present, const std::string& name) {
  std::string message;
  if (!experimental::CheckMediaSupport(support, present, name, &message))
    Reject(name, message,
           present ? "unsupported_parameter" : "missing_parameter");
}

std::optional<std::uint64_t> Seed(const Form& form) {
  const auto seed = Integer(form, "seed");
  if (!seed)
    return std::nullopt;
  if (*seed < 0)
    Reject("seed", "seed must not be negative", "invalid_value");
  return static_cast<std::uint64_t>(*seed);
}

std::optional<int> Steps(const Form& form) {
  const auto steps = Integer(form, "steps");
  if (!steps)
    return std::nullopt;
  if (*steps <= 0 || *steps > 10000)
    Reject("steps", "steps must be in [1, 10000]", "invalid_value");
  return static_cast<int>(*steps);
}

// ---------------------------------------------------------------------------
// Video inputs: an upload or data URL, or a completed video job of this
// server.
// ---------------------------------------------------------------------------

struct VideoInput {
  std::optional<std::string> bytes;
  std::filesystem::path job_file;

  [[nodiscard]] bool present() const {
    return bytes.has_value() || !job_file.empty();
  }
};

VideoInput ReadVideo(const Form& form, MediaService& service) {
  VideoInput input;
  input.bytes = MediaBytes(form, "video");
  const auto id = String(form, "video_id");
  if (id && input.bytes)
    Reject("video_id", "give video or video_id, not both", "invalid_value");
  if (id) {
    MediaJobFile file;
    if (service.store().File(*id, kContentFile, &file) != MediaJobResult::kOk ||
        file.media_type != "video/mp4")
      Reject("video_id", "video_id must name a completed video job",
             "invalid_value");
    input.job_file = file.path;
  }
  return input;
}

MediaStage StageVideo(VideoInput input) {
  return [input = std::move(input)](const std::filesystem::path& directory,
                                    std::string* error) {
    const auto destination = directory / std::string(kInputVideoFile);
    if (input.bytes) {
      std::ofstream output(destination, std::ios::binary | std::ios::trunc);
      output.write(input.bytes->data(),
                   static_cast<std::streamsize>(input.bytes->size()));
      output.close();
      if (output.fail()) {
        *error = "cannot store the uploaded video";
        return false;
      }
      return true;
    }
    if (input.job_file.empty())
      return true;
    std::error_code copy_error;
    std::filesystem::copy_file(input.job_file, destination, copy_error);
    if (copy_error) {
      *error = "the video_id content is no longer available";
      return false;
    }
    return true;
  };
}

// ---------------------------------------------------------------------------
// Job responses.
// ---------------------------------------------------------------------------

const Route* RouteOfKind(std::string_view kind) {
  for (const auto& route : kJobRoutes) {
    if (route.kind == kind)
      return &route;
  }
  return nullptr;
}

json::Value JobJson(const MediaJobSnapshot& job) {
  const Route* route = RouteOfKind(job.kind);
  auto root = json::Value::object();
  root["id"] = job.id;
  root["object"] = std::string(route ? route->object : "media.job");
  root["created_at"] = static_cast<long long>(job.created_at);
  root["status"] = std::string(ToString(job.status));
  root["model"] = job.model;
  int progress = 0;
  if (job.status == MediaJobStatus::kCompleted)
    progress = 100;
  else if (job.total > 0)
    progress = static_cast<int>(
        std::min<std::uint64_t>(99, job.completed * 100 / job.total));
  root["progress"] = progress;
  if (job.completed_at > 0)
    root["completed_at"] = static_cast<long long>(job.completed_at);
  else
    root["completed_at"] = nullptr;
  if (job.expires_at > 0)
    root["expires_at"] = static_cast<long long>(job.expires_at);
  else
    root["expires_at"] = nullptr;
  if (job.error_code.empty()) {
    root["error"] = nullptr;
  } else {
    auto error = json::Value::object();
    error["code"] = job.error_code;
    error["message"] = job.error_message;
    root["error"] = std::move(error);
  }
  auto gufo = job.metadata.is_object() ? job.metadata : json::Value::object();
  gufo["phase"] = job.phase;
  gufo["completed"] = static_cast<double>(job.completed);
  gufo["total"] = static_cast<double>(job.total);
  auto files = json::Value::array();
  for (const auto& [name, type] : job.files)
    files.push_back(name);
  gufo["files"] = std::move(files);
  root["gufo"] = std::move(gufo);
  return root;
}

HttpResponse JobResponse(int status, const MediaJobSnapshot& job,
                         const Route& route) {
  auto response = JsonResponse(status, JobJson(job));
  response.headers.emplace_back("Location",
                                std::string(route.path) + "/" + job.id);
  response.log_details = "job=" + job.id +
                         " state=" + std::string(ToString(job.status)) +
                         " model=" + job.model;
  return response;
}

HttpResponse FileResponse(const MediaJobSnapshot& job, std::string_view name,
                          MediaService& service) {
  MediaJobFile file;
  switch (service.store().File(job.id, name, &file)) {
    case MediaJobResult::kOk:
      break;
    case MediaJobResult::kNotReady:
      return ErrorResponse(409, "the job has not completed", "job_not_ready");
    case MediaJobResult::kNotFound:
      return ErrorResponse(404, "the job has no " + std::string(name),
                           "content_not_found");
    default:
      return ErrorResponse(503, "the job content is unavailable",
                           "content_unavailable");
  }
  // Stream from a handle opened now: the file stays readable if the job is
  // deleted or expires mid-download, and a large result never sits in
  // memory. The platform handle shares delete access on Windows, where an
  // ifstream would keep the job's files, and so its ID, from being removed.
  struct OpenFile {
    platform::PlatformFile handle;
    ~OpenFile() { platform::CloseFile(handle); }
  };
  auto input = std::make_shared<OpenFile>(platform::OpenReadFile(file.path));
  if (!platform::FileValid(input->handle))
    return ErrorResponse(503, "the job content is unavailable",
                         "content_unavailable");
  return {.status = 200,
          .reason = "OK",
          .body = {},
          .headers = {{"Content-Type", file.media_type}},
          .streaming_body =
              [input](const HttpResponse::BodyWriter& write) {
                std::string chunk(std::size_t{1} << 20, '\0');
                std::uint64_t offset = 0;
                while (true) {
                  const std::size_t count = platform::ReadFileAt(
                      input->handle, chunk.data(), chunk.size(), offset);
                  if (count == 0 ||
                      !write(std::string_view(chunk.data(), count)))
                    return;
                  offset += count;
                }
              },
          .log_details = "job=" + job.id + " file=" + std::string(name)};
}

// `Prefer: wait` blocks until the job ends; `wait=N` for at most N seconds.
std::optional<std::chrono::seconds> PreferWait(const HttpRequest& request) {
  const std::string prefer = request.header("prefer");
  std::optional<std::chrono::seconds> wait;
  std::size_t start = 0;
  while (start <= prefer.size()) {
    auto end = prefer.find_first_of(",;", start);
    if (end == std::string::npos)
      end = prefer.size();
    std::string token = prefer.substr(start, end - start);
    token.erase(0, token.find_first_not_of(" \t"));
    token.erase(token.find_last_not_of(" \t") + 1);
    std::string lower = token;
    std::ranges::transform(lower, lower.begin(), [](unsigned char c) {
      return static_cast<char>(std::tolower(c));
    });
    if (lower == "wait") {
      wait = std::chrono::hours(24);
    } else if (lower.starts_with("wait=")) {
      // Longer waits than a day, ones too long for an integer included, are
      // a day; the deadline must not overflow. A malformed value is ignored,
      // as RFC 7240 asks, and keeps any earlier wait.
      const std::string value = lower.substr(5);
      if (!value.empty() && std::ranges::all_of(value, [](unsigned char c) {
            return std::isdigit(c) != 0;
          })) {
        const auto digits = value.find_first_not_of('0');
        wait = std::chrono::seconds(
            digits == std::string::npos ? 0
            : value.size() - digits > 5
                ? 86400
                : std::min(std::stoll(value.substr(digits)), 86400LL));
      }
    }
    start = end + 1;
  }
  return wait;
}

// `X-Gufo-Job-ID` chooses the hex digits of the job's ID, so a client that
// holds its POST with `Prefer: wait` can read or cancel the job meanwhile.
std::string JobSuffix(const HttpRequest& request) {
  std::string suffix = request.header("x-gufo-job-id");
  if (!suffix.empty() &&
      (suffix.size() != 24 ||
       suffix.find_first_not_of("0123456789abcdef") != std::string::npos))
    Reject("X-Gufo-Job-ID", "X-Gufo-Job-ID must be 24 lowercase hex digits",
           "invalid_value");
  return suffix;
}

HttpResponse CreateJob(const HttpRequest& request, MediaService& service,
                       const Route& route, json::Value metadata,
                       const MediaStage& stage, MediaWork work) {
  auto created = service.store().Create(
      route.id_prefix, std::string(route.kind), service.model_id(),
      std::move(metadata), stage, std::move(work), JobSuffix(request));
  switch (created.result) {
    case MediaJobResult::kOk:
      break;
    case MediaJobResult::kQueueFull:
      return ErrorResponse(429, created.error, "queue_full");
    case MediaJobResult::kExists:
      return ErrorResponse(409, created.error, "job_exists");
    case MediaJobResult::kStageFailed:
      return ErrorResponse(400, created.error, "invalid_request");
    default:
      return ErrorResponse(503, created.error, "storage_unavailable");
  }
  const auto& job = *created.job;
  const auto wait = PreferWait(request);
  if (!wait)
    return JobResponse(202, job, route);
  const auto finished = service.store().Wait(
      job.id, std::chrono::steady_clock::now() + *wait, request.is_cancelled);
  if (!finished)
    return ErrorResponse(404, "the job was deleted", "job_not_found");
  if (!IsTerminal(finished->status))
    return JobResponse(202, *finished, route);
  if (finished->status == MediaJobStatus::kFailed) {
    // An input the job could only judge once decoded is still the client's.
    auto response =
        ErrorResponse(finished->error_code == "invalid_input" ? 400 : 500,
                      finished->error_message, finished->error_code);
    response.headers.emplace_back("Location",
                                  std::string(route.path) + "/" + job.id);
    return response;
  }
  if (finished->status == MediaJobStatus::kCancelled)
    return ErrorResponse(409, "the job was cancelled", "job_cancelled");
  auto response = FileResponse(*finished, kContentFile, service);
  response.headers.emplace_back("Preference-Applied", "wait");
  response.headers.emplace_back("Location",
                                std::string(route.path) + "/" + job.id);
  return response;
}

// ---------------------------------------------------------------------------
// Routes.
// ---------------------------------------------------------------------------

constexpr std::string_view kMusicFields[] = {"model",
                                             "prompt",
                                             "negative_prompt",
                                             "lyrics",
                                             "language",
                                             "bpm",
                                             "key",
                                             "beats_per_bar",
                                             "duration",
                                             "seed",
                                             "steps",
                                             "guidance",
                                             "score",
                                             "score_format",
                                             "plan_only",
                                             "reference_audio",
                                             "video",
                                             "video_id",
                                             "image",
                                             "response_format",
                                             "gufo"};
constexpr std::string_view kSoundEffectFields[] = {
    "model", "prompt",   "negative_prompt", "duration",
    "seed",  "steps",    "guidance",        "reference_audio",
    "video", "video_id", "image",           "response_format",
    "gufo"};
constexpr std::string_view kImageUpscaleFields[] = {"model", "image", "scale",
                                                    "response_format", "gufo"};
constexpr std::string_view kVideoUpscaleFields[] = {
    "model", "video", "video_id", "scale", "gufo"};
constexpr std::string_view kVideoInterpolateFields[] = {
    "model", "video", "video_id", "fps", "multiplier", "gufo"};
constexpr std::string_view kObjectFields[] = {
    "model", "prompt",   "image",           "seed",
    "steps", "guidance", "response_format", "gufo"};

HttpResponse CreateAudio(const HttpRequest& request, MediaService& service,
                         const Route& route) {
  const bool music = route.kind == kMusic.kind;
  const Form form = ReadForm(request);
  CheckKnownFields(
      form, music ? std::span<const std::string_view>(kMusicFields)
                  : std::span<const std::string_view>(kSoundEffectFields));
  CheckModel(form, service);
  const auto& capabilities = service.audio_capabilities();
  experimental::AudioGenerationRequest generation;
  generation.kind = music ? experimental::AudioGenerationKind::kMusic
                          : experimental::AudioGenerationKind::kSoundEffects;
  generation.prompt = String(form, "prompt").value_or("");
  generation.negative_prompt = String(form, "negative_prompt").value_or("");
  generation.lyrics = String(form, "lyrics").value_or("");
  generation.language = String(form, "language");
  generation.bpm = Number(form, "bpm");
  generation.key = String(form, "key");
  if (const auto meter = Integer(form, "beats_per_bar")) {
    if (*meter <= 0 || *meter > 64)
      Reject("beats_per_bar", "beats_per_bar must be in [1, 64]",
             "invalid_value");
    generation.beats_per_bar = static_cast<int>(*meter);
  }
  generation.duration_seconds = Number(form, "duration");
  generation.score = String(form, "score").value_or("");
  generation.score_format = String(form, "score_format").value_or("");
  if (!generation.score_format.empty() && generation.score.empty())
    Reject("score_format", "score_format needs a score", "invalid_value");
  // A score without a format is in the model's first declared format.
  if (!generation.score.empty() && generation.score_format.empty() &&
      !capabilities.score_formats.empty())
    generation.score_format = capabilities.score_formats.front();
  generation.plan_only = Boolean(form, "plan_only").value_or(false);
  if (const auto guidance = Number(form, "guidance"))
    generation.guidance = static_cast<float>(*guidance);
  generation.steps = Steps(form);
  generation.seed = Seed(form);
  const std::string format = String(form, "response_format").value_or("wav");
  if (format != "wav" && format != "wav_float" && format != "mp4")
    Reject("response_format", "response_format must be wav, wav_float or mp4",
           "invalid_value");
  VideoInput video = ReadVideo(form, service);
  if (format == "mp4" && (!video.present() || generation.plan_only))
    Reject("response_format",
           "response_format mp4 adds the audio to a video: give video or "
           "video_id",
           "invalid_value");
  // Present-or-absent is all validation reads; the job decodes the video.
  // Report the field the client used.
  if (video.present()) {
    CheckSupport(capabilities.video, true,
                 form.has("video") ? "video" : "video_id");
    generation.video = experimental::MediaVideo{};
  }
  if (const auto image = MediaBytes(form, "image")) {
    CheckSupport(capabilities.image, true, "image");
    generation.image = DecodeImageField("image", *image);
  }
  if (const auto audio = MediaBytes(form, "reference_audio")) {
    CheckSupport(capabilities.reference_audio, true, "reference_audio");
    generation.reference_audio = DecodeAudioField("reference_audio", *audio);
  }
  generation.options = RequestOptions(form, capabilities.request_options);
  std::string field;
  std::string message;
  std::string code;
  if (!experimental::ValidateAudioGenerationRequest(capabilities, generation,
                                                    &field, &message, &code))
    Reject(field, message, code);
  if (!service.audio()->ValidateRequest(generation, &field, &message))
    Reject(field, message.empty() ? "the model rejected the request" : message);
  generation.video.reset();
  auto metadata = json::Value::object();
  metadata["response_format"] = generation.plan_only ? "score" : format;
  if (generation.duration_seconds)
    metadata["duration"] = *generation.duration_seconds;
  const bool video_input = video.present();
  AudioJob job{.request = std::move(generation),
               .video_input = video_input,
               .mp4 = format == "mp4",
               .float32 = format == "wav_float"};
  return CreateJob(request, service, route, std::move(metadata),
                   StageVideo(std::move(video)),
                   // The store runs the work once: hand the request, with
                   // its decoded audio and image, to the job without a copy.
                   [&service, job = std::move(job)](
                       MediaJobContext& context, std::string* error) mutable {
                     return RunAudioJob(service, std::move(job), context,
                                        error);
                   });
}

int UpscaleFactor(const Form& form, const MediaService& service) {
  const auto& factors = service.frame_capabilities().upscale_factors;
  if (factors.empty())
    Reject("model", "model " + service.model_id() + " does not upscale",
           "unsupported_parameter");
  const auto scale = Integer(form, "scale");
  if (!scale)
    return factors.front();
  if (std::ranges::find(factors, *scale) == factors.end()) {
    std::string list;
    for (const int factor : factors)
      list += (list.empty() ? "" : ", ") + std::to_string(factor);
    Reject("scale", "this model upscales by " + list, "unsupported_parameter");
  }
  return static_cast<int>(*scale);
}

void CheckInputSize(const MediaService& service, int width, int height,
                    const std::string& field) {
  const auto& capabilities = service.frame_capabilities();
  if ((capabilities.max_input_width > 0 &&
       width > capabilities.max_input_width) ||
      (capabilities.max_input_height > 0 &&
       height > capabilities.max_input_height))
    Reject(field,
           field + " is larger than " +
               std::to_string(capabilities.max_input_width) + "x" +
               std::to_string(capabilities.max_input_height),
           "invalid_value");
}

HttpResponse UpscaleImageRoute(const HttpRequest& request,
                               MediaService& service) {
  const Form form = ReadForm(request);
  CheckKnownFields(form, kImageUpscaleFields);
  CheckModel(form, service);
  const int factor = UpscaleFactor(form, service);
  if (const auto format = String(form, "response_format");
      format && *format != "b64_json")
    Reject("response_format", "response_format must be b64_json",
           "invalid_value");
  const auto bytes = MediaBytes(form, "image");
  if (!bytes)
    Reject("image", "image is required", "missing_parameter");
  const auto options =
      RequestOptions(form, service.frame_capabilities().request_options);
  const auto image = DecodeImageField("image", *bytes);
  CheckInputSize(service, image.width, image.height, "image");
  const auto output_pixels = static_cast<std::uint64_t>(image.width) * factor *
                             static_cast<std::uint64_t>(image.height) * factor;
  if (output_pixels > core::kMaxImagePixels)
    Reject("image", "the upscaled image would be too large", "invalid_value");
  const auto upscaled =
      UpscaleImage(service, image, factor, options, request.is_cancelled);
  const auto png = core::EncodePngRgba(
      static_cast<std::uint32_t>(upscaled.width),
      static_cast<std::uint32_t>(upscaled.height), upscaled.rgba);
  auto item = json::Value::object();
  item["b64_json"] = core::EncodeBase64(std::span<const std::uint8_t>(png));
  auto data = json::Value::array();
  data.push_back(std::move(item));
  auto body = json::Value::object();
  body["created"] = static_cast<long long>(std::time(nullptr));
  body["data"] = std::move(data);
  auto gufo = json::Value::object();
  gufo["size"] =
      std::to_string(upscaled.width) + "x" + std::to_string(upscaled.height);
  gufo["scale"] = factor;
  body["gufo"] = std::move(gufo);
  return JsonResponse(200, body);
}

VideoInput RequiredVideo(const Form& form, MediaService& service) {
  VideoInput video = ReadVideo(form, service);
  if (!video.present())
    Reject("video", "video or video_id is required", "missing_parameter");
  return video;
}

HttpResponse CreateVideoUpscale(const HttpRequest& request,
                                MediaService& service) {
  const Form form = ReadForm(request);
  CheckKnownFields(form, kVideoUpscaleFields);
  CheckModel(form, service);
  VideoUpscaleJob job;
  job.factor = UpscaleFactor(form, service);
  job.options =
      RequestOptions(form, service.frame_capabilities().request_options);
  VideoInput video = RequiredVideo(form, service);
  auto metadata = json::Value::object();
  metadata["scale"] = job.factor;
  return CreateJob(request, service, kVideoUpscale, std::move(metadata),
                   StageVideo(std::move(video)),
                   [&service, job = std::move(job)](MediaJobContext& context,
                                                    std::string* error) {
                     return RunVideoUpscaleJob(service, job, context, error);
                   });
}

HttpResponse CreateVideoInterpolate(const HttpRequest& request,
                                    MediaService& service) {
  const Form form = ReadForm(request);
  CheckKnownFields(form, kVideoInterpolateFields);
  CheckModel(form, service);
  if (!service.frame_capabilities().interpolate)
    Reject("model",
           "model " + service.model_id() + " does not interpolate frames",
           "unsupported_parameter");
  VideoInterpolateJob job;
  const auto fps = Number(form, "fps");
  const auto multiplier = Number(form, "multiplier");
  if (fps && multiplier)
    Reject("multiplier", "give fps or multiplier, not both", "invalid_value");
  if (!fps && !multiplier)
    Reject("fps", "fps or multiplier is required", "missing_parameter");
  if (fps && !(*fps > 0.0 && *fps <= 240.0))
    Reject("fps", "fps must be in (0, 240]", "invalid_value");
  if (multiplier && !(*multiplier > 1.0 && *multiplier <= 16.0))
    Reject("multiplier", "multiplier must be in (1, 16]", "invalid_value");
  job.fps = fps.value_or(0.0);
  job.multiplier = multiplier.value_or(0.0);
  job.options =
      RequestOptions(form, service.frame_capabilities().request_options);
  VideoInput video = RequiredVideo(form, service);
  auto metadata = json::Value::object();
  if (fps)
    metadata["fps"] = *fps;
  else
    metadata["multiplier"] = *multiplier;
  return CreateJob(request, service, kVideoInterpolate, std::move(metadata),
                   StageVideo(std::move(video)),
                   [&service, job = std::move(job)](MediaJobContext& context,
                                                    std::string* error) {
                     return RunVideoInterpolateJob(service, job, context,
                                                   error);
                   });
}

HttpResponse CreateObject(const HttpRequest& request, MediaService& service) {
  const Form form = ReadForm(request);
  CheckKnownFields(form, kObjectFields);
  CheckModel(form, service);
  const auto& capabilities = service.object_capabilities();
  experimental::ObjectGenerationRequest generation;
  generation.prompt = String(form, "prompt").value_or("");
  CheckSupport(capabilities.prompt, !generation.prompt.empty(), "prompt");
  const auto image = MediaBytes(form, "image");
  CheckSupport(capabilities.image, image.has_value(), "image");
  generation.seed = Seed(form);
  if (generation.seed && !capabilities.seed)
    CheckSupport(MediaSupport::kUnsupported, true, "seed");
  generation.steps = Steps(form);
  if (generation.steps && !capabilities.steps)
    CheckSupport(MediaSupport::kUnsupported, true, "steps");
  if (const auto guidance = Number(form, "guidance")) {
    if (!capabilities.guidance)
      CheckSupport(MediaSupport::kUnsupported, true, "guidance");
    generation.guidance = static_cast<float>(*guidance);
  }
  generation.format =
      String(form, "response_format").value_or(capabilities.formats.front());
  if (std::ranges::find(capabilities.formats, generation.format) ==
      capabilities.formats.end())
    Reject("response_format",
           "this model does not write '" + generation.format + "'",
           "unsupported_parameter");
  generation.options = RequestOptions(form, capabilities.request_options);
  if (image)
    generation.image = DecodeImageField("image", *image);
  std::string field;
  std::string message;
  if (!service.objects()->ValidateRequest(generation, &field, &message))
    Reject(field, message.empty() ? "the model rejected the request" : message);
  auto metadata = json::Value::object();
  metadata["format"] = generation.format;
  return CreateJob(request, service, kObjects, std::move(metadata), {},
                   [&service, generation = std::move(generation)](
                       MediaJobContext& context, std::string* error) {
                     return RunObjectJob(service, generation, context, error);
                   });
}

HttpResponse JobRequest(const HttpRequest& request, MediaService& service,
                        const Route& route, std::string_view rest) {
  const auto slash = rest.find('/');
  const std::string_view id = rest.substr(0, slash);
  const std::string_view file = slash == std::string_view::npos
                                    ? std::string_view()
                                    : rest.substr(slash + 1);
  const auto job = service.store().Get(id);
  if (!job || job->kind != route.kind)
    return ErrorResponse(404, "job not found", "job_not_found");
  if (file.empty()) {
    if (request.method == "GET")
      return JobResponse(200, *job, route);
    if (request.method == "DELETE") {
      const auto deleted = service.store().Delete(id);
      if (!deleted)
        return ErrorResponse(404, "job not found", "job_not_found");
      auto body = json::Value::object();
      body["id"] = deleted->id;
      body["object"] = std::string(route.object) + ".deleted";
      body["deleted"] = true;
      return JsonResponse(200, body);
    }
    return ErrorResponse(405, "use GET or DELETE", "method_not_allowed");
  }
  if (file != kContentFile && file != kScoreFile)
    return ErrorResponse(404, "not found", "not_found");
  if (request.method != "GET")
    return ErrorResponse(405, "use GET", "method_not_allowed");
  return FileResponse(*job, file, service);
}

HttpResponse Unavailable(MediaCapability needed) {
  return ErrorResponse(
      503,
      "no " + std::string(CapabilityName(needed)) + " model is loaded here",
      "media_service_unavailable");
}

}  // namespace

bool IsMediaApiPath(std::string_view path) noexcept {
  if (path == kImageUpscalePath)
    return true;
  for (const auto& route : kJobRoutes) {
    if (path == route.path ||
        (path.starts_with(route.path) && path.size() > route.path.size() &&
         path[route.path.size()] == '/'))
      return true;
  }
  return false;
}

HttpResponse HandleMediaApiRequest(const HttpRequest& request,
                                   MediaService& service) {
  try {
    if (request.path == kImageUpscalePath) {
      if (service.capability() != MediaCapability::kFramePostprocess)
        return Unavailable(MediaCapability::kFramePostprocess);
      if (request.method != "POST")
        return ErrorResponse(405, "use POST", "method_not_allowed");
      return UpscaleImageRoute(request, service);
    }
    for (const auto& route : kJobRoutes) {
      if (!request.path.starts_with(route.path))
        continue;
      const std::string_view rest =
          std::string_view(request.path).substr(route.path.size());
      if (!rest.empty() && rest.front() != '/')
        continue;
      if (service.capability() != route.capability)
        return Unavailable(route.capability);
      if (rest.size() > 1)
        return JobRequest(request, service, route, rest.substr(1));
      if (request.method != "POST")
        return ErrorResponse(405, "use POST", "method_not_allowed");
      if (route.kind == kMusic.kind || route.kind == kSoundEffects.kind)
        return CreateAudio(request, service, route);
      if (route.kind == kVideoUpscale.kind)
        return CreateVideoUpscale(request, service);
      if (route.kind == kVideoInterpolate.kind)
        return CreateVideoInterpolate(request, service);
      return CreateObject(request, service);
    }
    return ErrorResponse(404, "not found", "not_found");
  } catch (const RequestError& error) {
    return ErrorResponse(error.status, error.message, error.code, error.param);
  } catch (const std::invalid_argument& error) {
    return ErrorResponse(400, error.what(), "invalid_request");
  } catch (const std::exception& error) {
    return ErrorResponse(500, error.what(), "media_failed");
  }
}

namespace {

std::string_view SupportName(MediaSupport support) {
  return support == MediaSupport::kRequired ? "required" : "optional";
}

void AddField(json::Value& fields, std::string_view name,
              MediaSupport support) {
  if (support != MediaSupport::kUnsupported)
    fields[std::string(name)] = std::string(SupportName(support));
}

void AddFlag(json::Value& fields, std::string_view name, bool accepted) {
  if (accepted)
    fields[std::string(name)] = "optional";
}

json::Value OptionsJson(const experimental::MediaRequestOptions& options) {
  auto list = json::Value::array();
  for (const auto& option : options) {
    auto item = json::Value::object();
    item["name"] = option.name;
    switch (option.type) {
      case ext::OptionType::kBoolean:
        item["type"] = "boolean";
        break;
      case ext::OptionType::kInteger:
        item["type"] = "integer";
        break;
      case ext::OptionType::kNumber:
        item["type"] = "number";
        break;
      case ext::OptionType::kString:
      case ext::OptionType::kPath:
        item["type"] = "string";
        break;
    }
    item["help"] = option.help;
    list.push_back(std::move(item));
  }
  return list;
}

}  // namespace

json::Value MediaModelJson(const MediaService& service) {
  auto gufo = json::Value::object();
  gufo["experimental"] = true;
  auto routes = json::Value::array();
  auto fields = json::Value::object();
  switch (service.capability()) {
    case MediaCapability::kAudioGeneration: {
      const auto& c = service.audio_capabilities();
      if (c.music)
        routes.push_back(std::string(kMusic.path));
      if (c.sound_effects)
        routes.push_back(std::string(kSoundEffects.path));
      AddField(fields, "prompt", c.prompt);
      AddField(fields, "negative_prompt", c.negative_prompt);
      AddField(fields, "lyrics", c.lyrics);
      for (const auto name : {"bpm", "key", "beats_per_bar"})
        AddField(fields, name, c.tempo_key_meter);
      AddField(fields, "language", c.language);
      AddField(fields, "reference_audio", c.reference_audio);
      AddField(fields, "video", c.video);
      AddField(fields, "video_id", c.video);
      AddField(fields, "image", c.image);
      AddField(fields, "score", c.score);
      AddField(fields, "score_format", c.score);
      AddFlag(fields, "plan_only", c.plan_only);
      AddFlag(fields, "guidance", c.guidance);
      AddFlag(fields, "steps", c.steps);
      AddFlag(fields, "seed", c.seed);
      if (c.duration != experimental::AudioDurationControl::kNone)
        fields["duration"] =
            c.duration == experimental::AudioDurationControl::kExact
                ? "required"
                : "optional";
      fields["response_format"] = "optional";
      gufo["duration"] =
          c.duration == experimental::AudioDurationControl::kExact ? "exact"
          : c.duration == experimental::AudioDurationControl::kMaximum
              ? "maximum"
              : "none";
      if (c.max_seconds > 0.0)
        gufo["max_seconds"] = c.max_seconds;
      auto formats = json::Value::array();
      for (const auto& format : c.score_formats)
        formats.push_back(format);
      gufo["score_formats"] = std::move(formats);
      gufo["score_output"] = c.score_output;
      gufo["sample_rate"] = static_cast<double>(service.sample_rate());
      gufo["channels"] = static_cast<double>(service.channels());
      gufo["options"] = OptionsJson(c.request_options);
      break;
    }
    case MediaCapability::kFramePostprocess: {
      const auto& c = service.frame_capabilities();
      if (!c.upscale_factors.empty()) {
        routes.push_back(std::string(kImageUpscalePath));
        routes.push_back(std::string(kVideoUpscale.path));
        fields["scale"] = "optional";
      }
      if (c.interpolate) {
        routes.push_back(std::string(kVideoInterpolate.path));
        fields["fps"] = "optional";
        fields["multiplier"] = "optional";
      }
      fields["image"] = "optional";
      fields["video"] = "optional";
      fields["video_id"] = "optional";
      auto scales = json::Value::array();
      for (const int factor : c.upscale_factors)
        scales.push_back(factor);
      gufo["scales"] = std::move(scales);
      if (c.max_input_width > 0)
        gufo["max_input_width"] = c.max_input_width;
      if (c.max_input_height > 0)
        gufo["max_input_height"] = c.max_input_height;
      gufo["options"] = OptionsJson(c.request_options);
      break;
    }
    case MediaCapability::kObjectGeneration: {
      const auto& c = service.object_capabilities();
      routes.push_back(std::string(kObjects.path));
      AddField(fields, "prompt", c.prompt);
      AddField(fields, "image", c.image);
      AddFlag(fields, "seed", c.seed);
      AddFlag(fields, "steps", c.steps);
      AddFlag(fields, "guidance", c.guidance);
      fields["response_format"] = "optional";
      auto formats = json::Value::array();
      for (const auto& format : c.formats)
        formats.push_back(format);
      gufo["formats"] = std::move(formats);
      gufo["options"] = OptionsJson(c.request_options);
      break;
    }
  }
  gufo["routes"] = std::move(routes);
  gufo["fields"] = std::move(fields);
  return gufo;
}

}  // namespace gufo::server
