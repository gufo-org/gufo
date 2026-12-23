#include "src/serving/api/video_api.hpp"

#include <gufo/video_request.h>

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <fstream>
#include <limits>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "src/ext/video.hpp"
#include "src/formats/image/image.hpp"
#include "src/formats/json/cpp/json.hpp"
#include "src/platform/ffi/cpp/rust_callback.hpp"

namespace gufo::server {
namespace {

std::optional<int> ResolveDurationFrames(std::string_view seconds,
                                         std::string* error = nullptr) {
  const auto* provider = ext::FindVideoProvider("minimax-h3");
  if (provider && provider->resolve_duration_frames) {
    return provider->resolve_duration_frames(seconds, error);
  }
  if (error)
    *error = "video provider 'minimax-h3' not available";
  return std::nullopt;
}

std::optional<ext::VideoParameters> ResolveGenerationPreset(
    std::string_view preset, std::string* error = nullptr) {
  const auto* provider = ext::FindVideoProvider("minimax-h3");
  if (provider && provider->resolve_preset) {
    return provider->resolve_preset(preset, error);
  }
  if (error)
    *error = "video provider 'minimax-h3' not available";
  return std::nullopt;
}

bool ValidateGenerationParameters(const ext::VideoParameters& parameters,
                                  std::string* error = nullptr) {
  const auto* provider = ext::FindVideoProvider("minimax-h3");
  if (provider && provider->validate_parameters) {
    return provider->validate_parameters(parameters, error);
  }
  if (error)
    *error = "video provider 'minimax-h3' not available";
  return false;
}

constexpr std::string_view kVideosPath = "/v1/videos";

HttpResponse Error(int status, std::string reason, std::string message,
                   std::string code) {
  json::Value root = json::Value::object();
  json::Value error = json::Value::object();
  error["message"] = std::move(message);
  error["type"] = "invalid_request_error";
  error["code"] = std::move(code);
  root["error"] = std::move(error);
  return {
      .status = status,
      .reason = std::move(reason),
      .body = root.dump(),
      .headers = {},
      .streaming_body = {},
  };
}

json::Value SnapshotValue(const VideoJobSnapshot& snapshot) {
  json::Value root = json::Value::object();
  root["id"] = snapshot.id;
  root["object"] = "video";
  root["schema"] = std::string(kVideoApiSchema);
  root["created_at"] = static_cast<long long>(snapshot.created_at);
  root["status"] = std::string(ToString(snapshot.status));
  root["progress"] = snapshot.progress;
  root["model"] = snapshot.model;
  root["size"] = snapshot.size;
  root["seconds"] = snapshot.seconds;
  root["output_format"] = snapshot.output_format;
  if (snapshot.completed_at > 0) {
    root["completed_at"] = static_cast<long long>(snapshot.completed_at);
  } else {
    root["completed_at"] = json::Value();
  }
  if (snapshot.expires_at > 0) {
    root["expires_at"] = static_cast<long long>(snapshot.expires_at);
  } else {
    root["expires_at"] = json::Value();
  }
  if (snapshot.error_code.empty()) {
    root["error"] = json::Value();
  } else {
    json::Value error = json::Value::object();
    error["code"] = snapshot.error_code;
    error["message"] = snapshot.error_message;
    root["error"] = std::move(error);
  }
  return root;
}

HttpResponse SnapshotResponse(int status, std::string reason,
                              const VideoJobSnapshot& snapshot) {
  return {
      .status = status,
      .reason = std::move(reason),
      .body = SnapshotValue(snapshot).dump(),
      .headers = {},
      .streaming_body = {},
      .log_details = "job=" + snapshot.id +
                     " state=" + std::string(ToString(snapshot.status)) +
                     " model=" + snapshot.model + " size=" + snapshot.size,
  };
}

/// What the Rust video request decoder asks and reports.
struct VideoDecoder {
  const VideoJobService& service;
  VideoJobRequest request{};
  std::string preset{};
  int duration_frames{0};
  std::optional<int> frames{};
  std::optional<int> selected_frame{};
  std::optional<int> steps{};
  std::int32_t first_source{GUFO_VIDEO_KEYFRAME_NONE};
  std::int32_t last_source{GUFO_VIDEO_KEYFRAME_NONE};
  std::string first_url{};
  std::string last_url{};
  std::string duration_error{};
  std::optional<HttpResponse> rejection{};
  core::ffi::CallbackFailure failure{};
};

std::string_view View(const std::uint8_t* data, std::size_t len) {
  return len == 0 ? std::string_view()
                  : std::string_view(reinterpret_cast<const char*>(data), len);
}

std::string Text(GufoVideoText text) {
  return std::string(View(text.data, text.len));
}

constexpr GufoVideoHost kVideoHost{
    .normalize_model = [](void* context, const std::uint8_t* name,
                          std::size_t len) noexcept -> int {
      return core::ffi::Call<VideoDecoder>(
          context, -1, [&](VideoDecoder& decoder) {
            const std::string_view given = View(name, len);
            const std::string model = decoder.service.normalize_model(given);
            if (model == given)
              return 0;
            if (model == "minimax-h3")
              return 1;
            throw std::logic_error("video model normalized to an unknown name");
          });
    },
    .duration_frames = [](void* context, const std::uint8_t* seconds,
                          std::size_t len, std::int32_t* frames,
                          GufoVideoText* error) noexcept -> int {
      return core::ffi::Call<VideoDecoder>(
          context, -1, [&](VideoDecoder& decoder) {
            const auto resolved = ResolveDurationFrames(
                View(seconds, len), &decoder.duration_error);
            if (!resolved) {
              *error = {reinterpret_cast<const std::uint8_t*>(
                            decoder.duration_error.data()),
                        decoder.duration_error.size()};
              return 1;
            }
            *frames = *resolved;
            return 0;
          });
    },
    .accept = [](void* context,
                 const GufoVideoAccepted* accepted) noexcept -> int {
      return core::ffi::Call<VideoDecoder>(
          context, -1, [&](VideoDecoder& decoder) {
            auto& request = decoder.request;
            request.model = Text(accepted->model);
            request.prompt = Text(accepted->prompt);
            request.size = Text(accepted->size);
            request.seconds = Text(accepted->seconds);
            request.output_format = Text(accepted->output_format);
            request.seed = accepted->seed;
            decoder.preset = Text(accepted->preset);
            decoder.duration_frames = accepted->duration_frames;
            if (accepted->frames >= 0)
              decoder.frames = accepted->frames;
            if (accepted->selected_frame >= 0)
              decoder.selected_frame = accepted->selected_frame;
            if (accepted->steps >= 0)
              decoder.steps = accepted->steps;
            // Uploads are copied once, into the request; data URLs load later.
            const auto keyframe = [](std::uint8_t source, GufoVideoText bytes,
                                     std::vector<std::uint8_t>* upload,
                                     std::string* url) {
              if (source == GUFO_VIDEO_KEYFRAME_UPLOAD)
                upload->assign(bytes.data, bytes.data + bytes.len);
              else if (source == GUFO_VIDEO_KEYFRAME_DATA_URL)
                *url = Text(bytes);
              return static_cast<std::int32_t>(source);
            };
            decoder.first_source =
                keyframe(accepted->first_frame_source, accepted->first_frame,
                         &request.first_frame_bytes, &decoder.first_url);
            decoder.last_source =
                keyframe(accepted->last_frame_source, accepted->last_frame,
                         &request.last_frame_bytes, &decoder.last_url);
            return 0;
          });
    },
    .reject =
        [](void* context, std::int32_t status, const std::uint8_t* code,
           std::size_t code_len, const std::uint8_t* message,
           std::size_t len) noexcept {
          core::ffi::Call<VideoDecoder>(context, [&](VideoDecoder& decoder) {
            if (status != 400 && status != 415)
              throw std::logic_error(
                  "video decoder rejected with a status it does not answer");
            decoder.rejection =
                Error(status,
                      status == 415 ? "Unsupported Media Type" : "Bad Request",
                      std::string(View(message, len)),
                      std::string(View(code, code_len)));
          });
        },
};

HttpResponse CreateVideo(const HttpRequest& request, VideoJobService& service) {
  auto decoded = DecodeVideoRequest(request, service);
  if (auto* rejection = std::get_if<HttpResponse>(&decoded)) {
    return std::move(*rejection);
  }
  const VideoJobCreateResult created =
      service.Create(std::get<VideoJobRequest>(decoded));
  if (created.result == VideoJobResult::kQueueFull) {
    HttpResponse response =
        Error(429, "Too Many Requests", created.error, "video_queue_full");
    response.headers.emplace_back("Retry-After", "1");
    return response;
  }
  if (created.result != VideoJobResult::kOk || !created.job.has_value()) {
    const int status = created.result == VideoJobResult::kIoError ? 503 : 400;
    return Error(
        status, status == 503 ? "Service Unavailable" : "Bad Request",
        created.error,
        status == 503 ? "video_service_unavailable" : "invalid_video_request");
  }
  HttpResponse response = SnapshotResponse(202, "Accepted", *created.job);
  response.headers.emplace_back("Location", "/v1/videos/" + created.job->id);
  return response;
}

HttpResponse LookupVideo(std::string_view id, VideoJobService& service) {
  const VideoJobLookupResult lookup = service.Get(id);
  if (lookup.result != VideoJobResult::kOk || !lookup.job.has_value()) {
    return Error(404, "Not Found", "video job not found", "video_not_found");
  }
  return SnapshotResponse(200, "OK", *lookup.job);
}

struct ByteRange {
  std::uint64_t first{0};
  std::uint64_t last{0};
};

bool ParseUnsigned(std::string_view text, std::uint64_t* result) {
  if (text.empty() || result == nullptr) {
    return false;
  }
  const char* begin = text.data();
  const char* end = begin + text.size();
  const auto parsed = std::from_chars(begin, end, *result);
  return parsed.ec == std::errc() && parsed.ptr == end;
}

std::optional<ByteRange> ParseRange(std::string_view header,
                                    std::uint64_t bytes) {
  constexpr std::string_view prefix = "bytes=";
  const auto lower_ascii = [](char c) {
    return c >= 'A' && c <= 'Z' ? static_cast<char>(c + ('a' - 'A')) : c;
  };
  if (bytes == 0 || !std::ranges::equal(header.substr(0, prefix.size()), prefix,
                                        {}, lower_ascii)) {
    return std::nullopt;
  }
  const std::string_view value = header.substr(prefix.size());
  if (value.find(',') != std::string_view::npos) {
    return std::nullopt;
  }
  const std::size_t dash = value.find('-');
  if (dash == std::string_view::npos) {
    return std::nullopt;
  }
  const std::string_view first_text = value.substr(0, dash);
  const std::string_view last_text = value.substr(dash + 1);
  if (first_text.empty()) {
    std::uint64_t suffix = 0;
    if (!ParseUnsigned(last_text, &suffix) || suffix == 0) {
      return std::nullopt;
    }
    suffix = std::min(suffix, bytes);
    return ByteRange{.first = bytes - suffix, .last = bytes - 1};
  }
  std::uint64_t first = 0;
  if (!ParseUnsigned(first_text, &first) || first >= bytes) {
    return std::nullopt;
  }
  std::uint64_t last = bytes - 1;
  if (!last_text.empty() &&
      (!ParseUnsigned(last_text, &last) || last < first)) {
    return std::nullopt;
  }
  return ByteRange{.first = first, .last = std::min(last, bytes - 1)};
}

HttpResponse VideoContent(std::string_view id, const HttpRequest& request,
                          VideoJobService& service) {
  const VideoJobContentResult result = service.Content(id);
  if (result.result == VideoJobResult::kNotFound) {
    return Error(404, "Not Found", "video job not found", "video_not_found");
  }
  if (result.result == VideoJobResult::kNotReady) {
    return Error(409, "Conflict", "video content is not ready",
                 "video_not_ready");
  }
  if (result.result != VideoJobResult::kOk || !result.content.has_value()) {
    return Error(503, "Service Unavailable", "video content is unavailable",
                 "video_content_unavailable");
  }

  const VideoJobContent& content = *result.content;
  const std::string range_header = request.header("range");
  ByteRange range{
      .first = 0,
      .last = content.bytes == 0 ? 0 : content.bytes - 1,
  };
  bool partial = false;
  if (!range_header.empty()) {
    const auto parsed = ParseRange(range_header, content.bytes);
    if (!parsed.has_value()) {
      HttpResponse response = Error(416, "Range Not Satisfiable",
                                    "invalid byte range", "invalid_range");
      response.headers.emplace_back("Content-Range",
                                    "bytes */" + std::to_string(content.bytes));
      response.headers.emplace_back("Accept-Ranges", "bytes");
      return response;
    }
    range = *parsed;
    partial = true;
  }

  const std::uint64_t count =
      content.bytes == 0 ? 0 : range.last - range.first + 1;
  if (count >
      static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max())) {
    return Error(503, "Service Unavailable", "video content is too large",
                 "video_content_unavailable");
  }
  std::ifstream input(content.path, std::ios::binary);
  input.seekg(static_cast<std::streamoff>(range.first));
  std::string body(static_cast<std::size_t>(count), '\0');
  input.read(body.data(), static_cast<std::streamsize>(count));
  if (!input && input.gcount() != static_cast<std::streamsize>(count)) {
    return Error(503, "Service Unavailable", "video content is unavailable",
                 "video_content_unavailable");
  }

  HttpResponse response{
      .status = partial ? 206 : 200,
      .reason = partial ? "Partial Content" : "OK",
      .body = std::move(body),
      .headers =
          {
              {"Content-Type", content.media_type},
              {"Accept-Ranges", "bytes"},
              {"Content-Disposition",
               "attachment; filename=\"" + std::string(id) +
                   (content.media_type == "video/mp4" ? ".mp4\"" : ".ppm\"")},
          },
      .streaming_body = {},
  };
  if (partial) {
    response.headers.emplace_back("Content-Range",
                                  "bytes " + std::to_string(range.first) + "-" +
                                      std::to_string(range.last) + "/" +
                                      std::to_string(content.bytes));
  }
  return response;
}

HttpResponse DeleteVideo(std::string_view id, VideoJobService& service) {
  const VideoJobLookupResult deleted = service.Delete(id);
  if (deleted.result != VideoJobResult::kOk || !deleted.job.has_value()) {
    return Error(404, "Not Found", "video job not found", "video_not_found");
  }
  json::Value root = json::Value::object();
  root["id"] = deleted.job->id;
  root["object"] = "video.deleted";
  root["deleted"] = true;
  return {
      .status = 200,
      .reason = "OK",
      .body = root.dump(),
      .headers = {},
      .streaming_body = {},
  };
}

std::optional<std::pair<std::string_view, bool>> ParseVideoPath(
    std::string_view path) {
  constexpr std::string_view prefix = "/v1/videos/";
  if (!path.starts_with(prefix)) {
    return std::nullopt;
  }
  std::string_view remainder = path.substr(prefix.size());
  bool content = false;
  constexpr std::string_view kContentSuffix = "/content";
  if (remainder.ends_with(kContentSuffix)) {
    remainder.remove_suffix(kContentSuffix.size());
    content = true;
  }
  if (remainder.empty() || remainder.find('/') != std::string_view::npos) {
    return std::nullopt;
  }
  return std::pair{remainder, content};
}

}  // namespace

std::variant<VideoJobRequest, HttpResponse> DecodeVideoRequest(
    const HttpRequest& request, const VideoJobService& service) {
  const std::string content_type = request.header("content-type");
  const GufoVideoRequest input{
      .content_type = {reinterpret_cast<const std::uint8_t*>(
                           content_type.data()),
                       content_type.size()},
      .body = {reinterpret_cast<const std::uint8_t*>(request.body.data()),
               request.body.size()},
  };
  VideoDecoder decoder{.service = service};
  const auto status = gufo_video_decode(&input, &kVideoHost, &decoder);
  decoder.failure.Rethrow();
  switch (status) {
    case GUFO_VIDEO_ACCEPTED:
      break;
    case GUFO_VIDEO_REJECTED:
      if (decoder.rejection)
        return std::move(*decoder.rejection);
      throw std::logic_error("video decoder rejected without a reason");
    case GUFO_VIDEO_NO_MEMORY:
      throw std::bad_alloc();
    case GUFO_VIDEO_MULTIPART_INTERNAL:
      throw std::runtime_error("Rust multipart parser failed internally");
    case GUFO_VIDEO_STOPPED:
    case GUFO_VIDEO_INTERNAL:
      throw std::logic_error("video request decoder failed");
  }
  auto& job = decoder.request;
  std::string preset_error;
  auto parameters = ResolveGenerationPreset(decoder.preset, &preset_error);
  if (!parameters.has_value()) {
    return Error(400, "Bad Request", preset_error, "invalid_preset");
  }
  parameters->frames = decoder.frames.value_or(decoder.duration_frames);
  if (decoder.steps.has_value()) {
    parameters->evaluations = *decoder.steps;
  }
  if (job.output_format == "ppm") {
    if (parameters->preset != "development-256" || job.size != "256x256") {
      return Error(400, "Bad Request",
                   "PPM output requires preset 'dev' and size '256x256'",
                   "invalid_output_format");
    }
    parameters->selected_frames = {
        decoder.selected_frame.value_or(parameters->frames / 2)};
  } else if (job.output_format == "mp4") {
    if (!parameters->mux || decoder.selected_frame.has_value()) {
      return Error(400, "Bad Request",
                   "MP4 output requires a supported preset, duration, and "
                   "resolution combination",
                   "invalid_output_format");
    }
  } else {
    return Error(400, "Bad Request",
                 "'gufo.output_format' must be 'mp4' or 'ppm'",
                 "invalid_output_format");
  }
  std::string parameter_error;
  if (!ValidateGenerationParameters(*parameters, &parameter_error)) {
    return Error(400, "Bad Request", parameter_error, "invalid_frames");
  }
  if (parameters->frames != decoder.duration_frames) {
    return Error(400, "Bad Request",
                 "'gufo.frames' must match the aligned 'seconds' duration",
                 "invalid_frames");
  }

  // Keyframe anchors (issue #177): multipart file parts or base64 data URLs,
  // validated to decodable PNG/JPEG/WebP (display orientation applied by
  // the shared decoder) before admission; raw bytes are staged into the
  // job directory by the service.
  const auto load_keyframe = [](std::string_view field, std::int32_t source,
                                const std::string& url,
                                std::vector<std::uint8_t>* out) {
    if (source == GUFO_VIDEO_KEYFRAME_NONE) {
      return std::optional<std::string>{};
    }
    if (source == GUFO_VIDEO_KEYFRAME_DATA_URL) {
      // Only inline data URLs: the video endpoint never fetches remote
      // imagery on the client's behalf.
      try {
        core::ImageReadBudget budget;
        const std::vector<std::uint8_t> bytes = core::ReadImageUrl(url, budget);
        out->assign(bytes.begin(), bytes.end());
      } catch (const std::exception&) {
        out->clear();
        return std::optional<std::string>{
            "'" + std::string(field) +
            "' could not be read; provide an image data URL or file upload"};
      }
    } else if (source != GUFO_VIDEO_KEYFRAME_UPLOAD) {
      return std::optional<std::string>{
          "'" + std::string(field) +
          "' must be a base64 image data URL or file upload"};
    }
    if (out->empty() || out->size() > core::kMaxEncodedImageBytes) {
      return std::optional<std::string>{
          "'" + std::string(field) +
          "' is empty or exceeds the encoded image limit"};
    }
    try {
      const core::Image decoded =
          core::DecodeImage(std::span<const std::uint8_t>(*out));
      if (decoded.width == 0 || decoded.height == 0) {
        throw std::invalid_argument("empty decode");
      }
    } catch (const std::exception&) {
      return std::optional<std::string>{
          "'" + std::string(field) +
          "' is not a decodable PNG, JPEG, or WebP image"};
    }
    return std::optional<std::string>{};
  };
  const std::optional<std::string> first_error =
      load_keyframe("first_frame", decoder.first_source, decoder.first_url,
                    &job.first_frame_bytes);
  const std::optional<std::string> last_error =
      load_keyframe("last_frame", decoder.last_source, decoder.last_url,
                    &job.last_frame_bytes);
  if (first_error.has_value() || last_error.has_value()) {
    return Error(400, "Bad Request",
                 first_error.has_value() ? *first_error : *last_error,
                 "invalid_frame_image");
  }
  job.parameters = std::move(*parameters);
  return std::move(job);
}

bool IsVideoApiPath(std::string_view path) noexcept {
  return path == kVideosPath || path.starts_with("/v1/videos/");
}

HttpResponse HandleVideoApiRequest(const HttpRequest& request,
                                   VideoJobService& service) {
  if (request.path == kVideosPath) {
    if (request.method == "POST") {
      return CreateVideo(request, service);
    }
    return Error(405, "Method Not Allowed", "method is not allowed",
                 "method_not_allowed");
  }

  const auto parsed = ParseVideoPath(request.path);
  if (!parsed.has_value()) {
    return Error(404, "Not Found", "video job not found", "video_not_found");
  }
  const auto [id, content] = *parsed;
  if (content) {
    if (request.method == "GET") {
      return VideoContent(id, request, service);
    }
    return Error(405, "Method Not Allowed", "method is not allowed",
                 "method_not_allowed");
  }
  if (request.method == "GET") {
    return LookupVideo(id, service);
  }
  if (request.method == "DELETE") {
    return DeleteVideo(id, service);
  }
  return Error(405, "Method Not Allowed", "method is not allowed",
               "method_not_allowed");
}

}  // namespace gufo::server
