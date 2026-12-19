#include "src/serving/api/embeddings_api.hpp"

#include <gufo/embedding_request.h>

#include <bit>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/formats/base64/cpp/base64.hpp"
#include "src/formats/image/image_fetch.hpp"
#include "src/formats/json/cpp/json.hpp"
#include "src/platform/ffi/cpp/rust_callback.hpp"

namespace gufo::server {
namespace {

constexpr std::string_view kEmbeddingsPath = "/v1/embeddings";
// llama.cpp's non-OpenAI routes. Both share one handler there.
constexpr std::string_view kNativeEmbeddingsPath = "/embeddings";
constexpr std::string_view kLegacyEmbeddingPath = "/embedding";

std::string_view ReasonPhrase(int status) {
  switch (status) {
    case 400:
      return "Bad Request";
    case 404:
      return "Not Found";
    case 405:
      return "Method Not Allowed";
    case 499:
      return "Client Closed Request";
    case 503:
      return "Service Unavailable";
    default:
      return "Internal Server Error";
  }
}

HttpResponse Error(int status, std::string message, std::string code) {
  json::Value root = json::Value::object();
  json::Value error = json::Value::object();
  error["message"] = std::move(message);
  error["type"] = status < 500 ? "invalid_request_error" : "server_error";
  error["code"] = std::move(code);
  error["param"] = nullptr;
  root["error"] = std::move(error);
  return {
      .status = status,
      .reason = std::string(ReasonPhrase(status)),
      .body = root.dump(),
      .headers = {{"Content-Type", "application/json"}},
      .streaming_body = {},
      .log_details = {},
  };
}

HttpResponse BadRequest(std::string message, std::string code) {
  return Error(400, std::move(message), std::move(code));
}

/// Little-endian IEEE-754 binary32, as OpenAI's base64 format specifies.
std::string EncodeBase64Floats(std::span<const float> values) {
  std::vector<std::uint8_t> bytes;
  bytes.reserve(values.size() * sizeof(float));
  for (const float value : values) {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    for (unsigned shift = 0; shift < 32U; shift += 8U) {
      bytes.push_back(static_cast<std::uint8_t>((bits >> shift) & 0xFFU));
    }
  }
  return core::EncodeBase64(bytes);
}

/// Shortest decimal text that parses back to the same float.
void AppendFloats(std::string* out, std::span<const float> values) {
  *out += '[';
  char buffer[32];
  bool first = true;
  for (const float value : values) {
    if (!first) {
      *out += ',';
    }
    first = false;
    const auto result = std::to_chars(buffer, buffer + sizeof(buffer), value);
    out->append(buffer, result.ptr);
  }
  *out += ']';
}

/// Matryoshka truncation keeps the leading components and renormalizes them.
/// The service has already checked that the prefix has a usable norm.
void TruncateAndNormalize(std::span<const float> full, std::size_t dimensions,
                          std::vector<float>* out) {
  double sum = 0.0;
  for (std::size_t i = 0; i < dimensions; ++i) {
    sum += static_cast<double>(full[i]) * static_cast<double>(full[i]);
  }
  const double scale = 1.0 / std::sqrt(sum);
  out->resize(dimensions);
  for (std::size_t i = 0; i < dimensions; ++i) {
    (*out)[i] = static_cast<float>(static_cast<double>(full[i]) * scale);
  }
}

static_assert(GUFO_EMBEDDING_MAX_IMAGES == EmbeddingService::kMaxImages);
static_assert(GUFO_EMBEDDING_MAX_AUDIO == EmbeddingService::kMaxAudio);
static_assert(GUFO_EMBEDDING_MAX_VIDEOS == EmbeddingService::kMaxVideos);
static_assert(GUFO_EMBEDDING_MAX_IMAGE_SOFT_TOKENS == kMaxImageSoftTokens);
static_assert(static_cast<int>(EmbeddingPart::Type::kText) ==
              GUFO_EMBEDDING_PART_TEXT);
static_assert(static_cast<int>(EmbeddingPart::Type::kImage) ==
              GUFO_EMBEDDING_PART_IMAGE);
static_assert(static_cast<int>(EmbeddingPart::Type::kAudio) ==
              GUFO_EMBEDDING_PART_AUDIO);
static_assert(static_cast<int>(EmbeddingPart::Type::kVideo) ==
              GUFO_EMBEDDING_PART_VIDEO);

std::string Text(const std::uint8_t* data, std::size_t len) {
  return len == 0 ? std::string()
                  : std::string(reinterpret_cast<const char*>(data), len);
}

const std::uint8_t* Bytes(std::string_view text) {
  return reinterpret_cast<const std::uint8_t*>(text.data());
}

/// What the Rust decoder (src/protocol/embedding_request) asks and reports.
struct Decoder {
  EmbeddingService& service;
  std::vector<EmbeddingInput> inputs;
  std::optional<HttpResponse> rejection;
  core::ffi::CallbackFailure failure;
};

constexpr GufoEmbeddingHost kHost{
    .serves_model = [](void* context, const std::uint8_t* name,
                       std::size_t len) noexcept -> int {
      return core::ffi::Call<Decoder>(context, -1, [&](Decoder& decoder) {
        return decoder.service.serves_model(Text(name, len)) ? 1 : 0;
      });
    },
    .prompt = [](void* context, const std::uint8_t* name, std::size_t len,
                 const std::uint8_t** prefix,
                 std::size_t* prefix_len) noexcept -> int {
      return core::ffi::Call<Decoder>(context, -1, [&](Decoder& decoder) {
        const std::string* found = decoder.service.prompt(Text(name, len));
        if (found == nullptr)
          return 0;
        *prefix = Bytes(*found);
        *prefix_len = found->size();
        return 1;
      });
    },
    .input = [](void* context) noexcept -> int {
      return core::ffi::Call<Decoder>(context, -1, [&](Decoder& decoder) {
        decoder.inputs.emplace_back();
        return 0;
      });
    },
    .part = [](void* context, GufoEmbeddingPart type, const std::uint8_t* value,
               std::size_t len) noexcept -> int {
      return core::ffi::Call<Decoder>(context, -1, [&](Decoder& decoder) {
        if (decoder.inputs.empty())
          throw std::logic_error("embedding part outside an input");
        auto& content = decoder.inputs.back().content;
        switch (type) {
          case GUFO_EMBEDDING_PART_TEXT:
          case GUFO_EMBEDDING_PART_IMAGE:
          case GUFO_EMBEDDING_PART_AUDIO:
          case GUFO_EMBEDDING_PART_VIDEO:
            content.push_back(
                {static_cast<EmbeddingPart::Type>(type), Text(value, len)});
            return 0;
          case GUFO_EMBEDDING_PART_JPEG_BASE64:
            content.push_back({EmbeddingPart::Type::kImage,
                               "data:image/jpeg;base64," + Text(value, len)});
            return 0;
        }
        throw std::logic_error("unknown embedding part");
      });
    },
    .reject =
        [](void* context, std::int32_t status, const std::uint8_t* code,
           std::size_t code_len, const std::uint8_t* message,
           std::size_t message_len) noexcept {
          core::ffi::Call<Decoder>(context, [&](Decoder& decoder) {
            decoder.rejection =
                Error(status, Text(message, message_len), Text(code, code_len));
          });
        },
};

/// `native` selects llama.cpp's `POST /embeddings` request and response form.
HttpResponse Embed(const HttpRequest& request, EmbeddingService& service,
                   bool native) {
  // The Rust decoder checks the body and reports its inputs; the route and
  // the request option defaults go in, the decoded values come out.
  const EmbeddingRequestOptions defaults;
  GufoEmbeddingOptions decoded{
      .native = native,
      .base64 = 0,
      .truncate = defaults.truncate,
      .video_timestamps = defaults.video.timestamps,
      .video_truncate_overflow = defaults.video.truncate_overflow,
      .image_soft_tokens = defaults.image_soft_tokens,
      .video_max_soft_tokens = defaults.video.max_soft_tokens,
      .dimensions = 0,
      .video_max_frames = defaults.video.max_frames,
      .video_fps = defaults.video.fps,
  };
  Decoder decoder{
      .service = service, .inputs = {}, .rejection = {}, .failure = {}};
  const std::string& prompt_name = service.default_prompt_name();
  const auto status = gufo_embedding_decode(
      Bytes(request.body), request.body.size(), Bytes(prompt_name),
      prompt_name.size(), &decoded, &kHost, &decoder);
  decoder.failure.Rethrow();
  switch (status) {
    case GUFO_EMBEDDING_ACCEPTED:
      break;
    case GUFO_EMBEDDING_REJECTED:
      if (!decoder.rejection)
        throw std::logic_error("embedding decoder rejected without a response");
      return std::move(*decoder.rejection);
    case GUFO_EMBEDDING_NO_MEMORY:
      throw std::bad_alloc();
    default:
      throw std::logic_error("embedding decoder failed");
  }
  native = decoded.native != 0;
  const bool base64 = decoded.base64 != 0;
  // 0 means the model's full width.
  const auto dimensions = static_cast<std::size_t>(decoded.dimensions);
  const std::vector<EmbeddingInput>& inputs = decoder.inputs;
  // Enforce at the API boundary so extension runners cannot bypass policy.
  if (!request.allow_remote_media) {
    for (const auto& input : inputs) {
      for (const auto& part : input.content) {
        if (part.type == EmbeddingPart::Type::kText)
          continue;
        const bool allow_raw_base64 = part.type != EmbeddingPart::Type::kImage;
        if (core::IsRemoteMediaUrl(part.value, allow_raw_base64)) {
          const char* code = part.type == EmbeddingPart::Type::kVideo
                                 ? "invalid_video_input"
                             : part.type == EmbeddingPart::Type::kAudio
                                 ? "invalid_audio_input"
                                 : "invalid_image_input";
          return BadRequest(std::string(core::kRemoteMediaDisabledError), code);
        }
      }
    }
  }
  EmbeddingRequestOptions options;
  options.truncate = decoded.truncate != 0;
  options.image_soft_tokens = decoded.image_soft_tokens;
  options.video = {
      .fps = decoded.video_fps,
      .max_frames = static_cast<std::size_t>(decoded.video_max_frames),
      .timestamps = decoded.video_timestamps != 0,
      .truncate_overflow = decoded.video_truncate_overflow != 0,
      .max_soft_tokens = decoded.video_max_soft_tokens,
  };
  EmbeddingBatch batch;
  std::string error;
  switch (service.EmbedInputs(inputs, request.is_cancelled, &batch, &error,
                              options, dimensions)) {
    case EmbeddingStatus::kOk:
      break;
    case EmbeddingStatus::kCancelled:
      return Error(499, "embedding request cancelled", "cancelled");
    case EmbeddingStatus::kInputTooLong:
      return BadRequest("input at index " + std::to_string(batch.failed_index) +
                            " exceeds the " +
                            std::to_string(EmbeddingService::kMaxInputTokens) +
                            "-token context window",
                        "context_length_exceeded");
    case EmbeddingStatus::kInvalidVideoInput:
      return BadRequest(error, "invalid_video_input");
    case EmbeddingStatus::kInvalidAudioInput:
      return BadRequest(error, "invalid_audio_input");
    case EmbeddingStatus::kInvalidInput:
      return BadRequest(
          error.empty() ? "invalid embedding input" : std::move(error),
          "invalid_image_input");
    case EmbeddingStatus::kFailed:
      return Error(500, error.empty() ? "embedding failed" : std::move(error),
                   "embedding_failed");
    case EmbeddingStatus::kDeviceLost:
      return Error(503, "GPU device lost; restart the server", "device_lost");
  }

  std::size_t prompt_tokens = 0;
  for (const std::size_t count : batch.token_counts) {
    prompt_tokens += count;
  }

  // llama.cpp's native form is a bare array whose items nest the pooled
  // vector in a one-element list, without model or usage.
  std::string body = native ? "[" : R"({"object":"list","data":[)";
  std::vector<float> truncated;
  for (std::size_t index = 0; index < batch.embeddings.size(); ++index) {
    std::span<const float> values = batch.embeddings[index];
    if (dimensions != 0 && dimensions < values.size()) {
      TruncateAndNormalize(values, dimensions, &truncated);
      values = truncated;
    }
    if (index != 0) {
      body += ',';
    }
    if (native) {
      body += R"({"index":)" + std::to_string(index) + R"(,"embedding":[)";
      AppendFloats(&body, values);
      body += "]}";
      continue;
    }
    body += R"({"object":"embedding","index":)" + std::to_string(index) +
            R"(,"embedding":)";
    if (base64) {
      body += '"' + EncodeBase64Floats(values) + '"';
    } else {
      AppendFloats(&body, values);
    }
    body += '}';
  }
  if (native)
    body += ']';
  else
    body += R"(],"model":)" + json::Value(service.model_id()).dump() +
            R"(,"usage":{"prompt_tokens":)" + std::to_string(prompt_tokens) +
            R"(,"total_tokens":)" + std::to_string(prompt_tokens) + "}}";

  HttpResponse response;
  response.status = 200;
  response.reason = "OK";
  response.body = std::move(body);
  response.headers = {
      {"Content-Type", "application/json"},
      {"X-Gufo-Schema", std::string(kEmbeddingsApiSchema)},
      {"X-Gufo-Embedding-Backend", service.backend_name()},
  };
  response.log_details =
      "model=" + service.model_id() +
      " inputs=" + std::to_string(inputs.size()) +
      " prompt_tokens=" + std::to_string(prompt_tokens) + " dimensions=" +
      std::to_string(dimensions != 0 ? dimensions
                                     : batch.embeddings.front().size()) +
      " encoding_format=" + (base64 ? "base64" : "float") +
      (native ? " shape=llama.cpp" : "");
  return response;
}

}  // namespace

bool IsEmbeddingsApiPath(std::string_view path) noexcept {
  return path == kEmbeddingsPath || path == kNativeEmbeddingsPath ||
         path == kLegacyEmbeddingPath;
}

HttpResponse HandleEmbeddingsApiRequest(const HttpRequest& request,
                                        EmbeddingService& service) {
  if (IsEmbeddingsApiPath(request.path) && request.method == "POST") {
    return Embed(request, service, request.path != kEmbeddingsPath);
  }
  return Error(405, "HTTP method is not supported for this embeddings endpoint",
               "method_not_allowed");
}

}  // namespace gufo::server
