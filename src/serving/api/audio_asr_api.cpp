#include "src/serving/api/audio_asr_api.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "src/formats/json/cpp/json.hpp"
#include "src/formats/utf8/utf8.hpp"
#include "src/serving/api/audio_asr_result.hpp"
#include "src/serving/api/multipart.hpp"
#include "src/serving/audio/cpp/audio_buffer.hpp"

namespace gufo::server {
namespace {

constexpr std::string_view kTranscriptionsPath = "/v1/audio/transcriptions";
constexpr std::size_t kMaximumTextFieldBytes = 16U << 10U;
constexpr std::size_t kMaximumFields = 12;

struct MultipartPart {
  std::string body;
};

using Multipart = std::unordered_map<std::string, MultipartPart>;

std::string Lower(std::string_view value) {
  std::string result(value);
  std::ranges::transform(result, result.begin(), [](unsigned char character) {
    return static_cast<char>(std::tolower(character));
  });
  return result;
}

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
      .log_details = {},
  };
}

const char* InvalidInputCode(const ext::TranscriptionResult& result) {
  if (result.invalid_audio)
    return "invalid_audio_input";
  if (result.invalid_request)
    return "invalid_transcription_request";
  return nullptr;
}

const MultipartPart* Find(const Multipart& parts, std::string_view name) {
  const auto iterator = parts.find(std::string(name));
  return iterator == parts.end() ? nullptr : &iterator->second;
}

bool ParsePositiveSize(std::string_view value, std::size_t maximum,
                       std::size_t* output) {
  std::size_t parsed = 0;
  const auto result =
      std::from_chars(value.data(), value.data() + value.size(), parsed);
  if (result.ec != std::errc{} || result.ptr != value.data() + value.size() ||
      parsed == 0U || parsed > maximum) {
    return false;
  }
  *output = parsed;
  return true;
}

std::string ServerTiming(const ext::TranscriptionTimings& timings) {
  std::ostringstream value;
  value << "decode_audio;dur=" << timings.decode_audio_ms
        << ", features;dur=" << timings.feature_extraction_ms
        << ", audio_encoder;dur=" << timings.audio_encoder_ms
        << ", text_decoder;dur=" << timings.text_decoder_ms;
  return value.str();
}

// Use only validated, clamped times. Some providers report speaker activity
// separately from the words. In that case each labelled word is one exact
// interval. Joining neighbouring words could invent speech across a gap.
void Diarize(json::Value* body) {
  const auto* rows = body->find("segments");
  std::string_view key = "text";
  if (body->contains("words") &&
      std::ranges::none_of(rows->items(), [](const auto& row) {
        return !row.member_str("text").empty();
      })) {
    rows = body->find("words");
    key = "word";
  }
  auto segments = json::Value::array();
  std::unordered_set<std::string> speakers;
  // Forced alignment can omit words entirely. Every remaining word may
  // have a speaker even though only part of the transcript was attributed.
  bool missing = key == "word" && body->contains("unaligned_words");
  for (const auto& row : rows->items()) {
    const auto text = row.member_str(std::string(key));
    if (text.empty())
      continue;
    if (!row.contains("speaker")) {
      missing = true;
      continue;
    }
    auto segment = json::Value::object();
    segment["type"] = "transcript.text.segment";
    segment["id"] = "seg_" + std::to_string(segments.size());
    const auto speaker = row.member_str("speaker");
    speakers.insert(speaker);
    segment["speaker"] = speaker;
    segment["text"] = text;
    segment["start"] = row.member_double("start");
    segment["end"] = row.member_double("end");
    segments.push_back(std::move(segment));
  }
  auto usage = json::Value::object();
  usage["type"] = "duration";
  usage["seconds"] = std::round(body->member_double("duration"));
  auto output = json::Value::object();
  for (const auto* field :
       {"task", "type", "text", "duration", "incomplete",
        "timestamp_failure_reason", "alignment_status", "unaligned_words"}) {
    if (const auto* value = body->find(field))
      output[field] = *value;
  }
  output["speaker_count"] = speakers.size();
  if (segments.empty() && (!body->member_str("text").empty() || missing))
    output["diarization_status"] = "unavailable";
  else if (missing)
    output["diarization_status"] = "partial";
  else if (!segments.empty())
    output["diarization_status"] = "complete";
  output["segments"] = std::move(segments);
  output["usage"] = std::move(usage);
  *body = std::move(output);
}

HttpResponse Transcribe(const HttpRequest& request, AsrService& service) {
  Multipart parts;
  TranscriptionFields requested{.segments = false, .words = false};
  bool invalid_granularity = false;
  std::optional<std::string> duplicate;
  MultipartResult form = ParseMultipart(
      request.header("content-type"), request.body,
      {.max_fields = kMaximumFields, .unique_names = false},
      [&](const MultipartField& field) {
        if (field.name == "timestamp_granularities[]") {
          if (field.content == "segment")
            requested.segments = true;
          else if (field.content == "word")
            requested.words = true;
          else
            invalid_granularity = true;
          return true;
        }
        // Only the array can repeat. Stop before copying a second file.
        auto [it, inserted] = parts.try_emplace(std::string(field.name));
        if (!inserted) {
          duplicate = it->first;
          return false;
        }
        it->second.body = field.content;
        return true;
      });
  if (form.status == MultipartStatus::kNotFormData ||
      form.status == MultipartStatus::kBadBoundary) {
    return Error(400, "Bad Request",
                 "Content-Type must be multipart/form-data with a boundary",
                 "invalid_content_type");
  }
  if (form.status == MultipartStatus::kTooManyFields) {
    form.detail = "multipart request contains too many fields";
  } else if (duplicate) {
    form.detail = "multipart field is duplicated: " + *duplicate;
  }
  if (form.status != MultipartStatus::kComplete) {
    return Error(400, "Bad Request", std::move(form.detail),
                 "invalid_multipart");
  }
  // As in vLLM and the other OpenAI-compatible servers, unknown fields are
  // ignored.

  const MultipartPart* file = Find(parts, "file");
  if (file == nullptr || file->body.empty()) {
    return Error(400, "Bad Request", "a non-empty audio 'file' is required",
                 "missing_file");
  }
  const MultipartPart* model = Find(parts, "model");
  if (model != nullptr && !service.serves_model(model->body)) {
    return Error(400, "Bad Request", "unsupported transcription model",
                 "invalid_model");
  }
  const MultipartPart* language = Find(parts, "language");
  const MultipartPart* prompt = Find(parts, "prompt");
  if ((language != nullptr && language->body.size() > kMaximumTextFieldBytes) ||
      (prompt != nullptr && prompt->body.size() > kMaximumTextFieldBytes)) {
    return Error(400, "Bad Request",
                 "transcription text fields exceed 16384 bytes",
                 "field_too_large");
  }
  const MultipartPart* response_format = Find(parts, "response_format");
  const std::string format =
      response_format == nullptr ? "json" : response_format->body;
  const bool diarized = format == "diarized_json";
  if (format != "json" && format != "text" && format != "verbose_json" &&
      !diarized) {
    return Error(
        400, "Bad Request",
        "response_format must be json, text, verbose_json, or diarized_json",
        "invalid_response_format");
  }
  if (const MultipartPart* temperature = Find(parts, "temperature");
      temperature != nullptr) {
    double value = 0.0;
    const auto parsed = std::from_chars(
        temperature->body.data(),
        temperature->body.data() + temperature->body.size(), value);
    if (parsed.ec != std::errc{} ||
        parsed.ptr != temperature->body.data() + temperature->body.size() ||
        !std::isfinite(value) || value != 0.0) {
      return Error(400, "Bad Request",
                   "transcription supports temperature 0 only",
                   "invalid_temperature");
    }
  }
  if (invalid_granularity) {
    return Error(400, "Bad Request",
                 "timestamp_granularities[] must be segment or word",
                 "invalid_timestamp_granularity");
  }
  if (!requested.segments && !requested.words) {
    requested = {};
  } else if (format != "verbose_json") {
    return Error(400, "Bad Request",
                 "timestamp_granularities[] requires verbose_json",
                 "unsupported_option");
  }
  // `include[]` only requests logprobs, which this server cannot return.
  if (Find(parts, "include[]") != nullptr) {
    return Error(400, "Bad Request", "transcription logprobs are not supported",
                 "unsupported_option");
  }
  bool stream = false;
  if (const auto* value = Find(parts, "stream")) {
    if (value->body != "true" && value->body != "false") {
      return Error(400, "Bad Request", "'stream' must be true or false",
                   "invalid_parameter_type");
    }
    stream = value->body == "true";
  }
  if (stream && format != "json" && !diarized) {
    return Error(400, "Bad Request",
                 "streaming transcription requires json or diarized_json",
                 "invalid_response_format");
  }
  std::size_t maximum_tokens = service.default_new_tokens();
  if (const MultipartPart* value = Find(parts, "max_tokens");
      value != nullptr &&
      !ParsePositiveSize(value->body, service.maximum_new_tokens(),
                         &maximum_tokens)) {
    return Error(400, "Bad Request",
                 "max_tokens must be between 1 and " +
                     std::to_string(service.maximum_new_tokens()),
                 "invalid_max_tokens");
  }

  // Every provider gets mono audio at its declared rate, whatever the client
  // uploaded: Open WebUI sends MP3, browsers record WebM/Opus (#1418), Signal
  // and iPhone voice notes are M4A/AAC (#1959). The upload is resampled once,
  // straight to that rate; 16 kHz goes in pcm16k, any other rate in a mono
  // float32 WAV.
  const auto decode_begin = std::chrono::steady_clock::now();
  std::vector<float> pcm;
  std::vector<std::byte> wav;
  {
    AudioBuffer audio;
    std::string audio_error;
    if (!DecodeTranscriptionAudio(
            std::as_bytes(std::span(file->body.data(), file->body.size())),
            request.is_cancelled, &audio, &audio_error,
            service.maximum_audio_seconds())) {
      if (request.is_cancelled && request.is_cancelled()) {
        return Error(499, "Client Closed Request", "transcription cancelled",
                     "cancelled");
      }
      return Error(400, "Bad Request", std::move(audio_error),
                   "invalid_audio_input");
    }
    try {
      auto input = ResampleForTranscription(audio, service.input_sample_rate());
      pcm = std::move(input.pcm16k);
      wav = std::move(input.wav);
    } catch (const std::invalid_argument& failure) {
      // Out-of-range float samples can resample past the float range.
      return Error(400, "Bad Request", failure.what(), "invalid_audio_input");
    }
  }
  const double decode_ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - decode_begin)
                               .count();
  if (stream) {
    HttpResponse response;
    response.headers = {{"Content-Type", "text/event-stream"},
                        {"Cache-Control", "no-cache"},
                        {"X-Accel-Buffering", "no"},
                        {"X-Gufo-Schema", std::string(kAudioAsrApiSchema)},
                        {"X-Gufo-ASR-Backend", service.backend_name()}};
    response.stream_log = std::make_shared<HttpResponse::StreamLog>();
    response.streaming_body =
        [&service, pcm = std::move(pcm), wav = std::move(wav),
         context = prompt == nullptr ? std::string{} : prompt->body,
         language = language == nullptr || language->body.empty()
                        ? std::optional<std::string>{}
                        : std::optional<std::string>{language->body},
         maximum_tokens, diarized, cancelled = request.is_cancelled,
         log = response.stream_log](const HttpResponse::BodyWriter& write) {
          bool connected = true;
          auto send = [&](json::Value event) {
            if (!connected)
              return false;
            connected = write("event: " + event.member_str("type") +
                              "\ndata: " + event.dump() + "\n\n");
            return connected;
          };
          std::string published;
          const auto progress = [&](std::string_view text) {
            if (!text.starts_with(published)) {
              // Committed SSE deltas cannot be retracted.
              throw std::runtime_error(
                  "ASR transcript changed its committed prefix");
            }
            if (text.size() == published.size())
              return connected;
            auto event = json::Value::object();
            event["type"] = "transcript.text.delta";
            event["delta"] = std::string(text.substr(published.size()));
            published = text;
            return send(std::move(event));
          };
          ext::TranscriptionRequest input{
              .wav = wav,
              .context = context,
              .language = language,
              .max_new_tokens = maximum_tokens,
              .pcm16k = pcm,
              .on_text = progress,
          };
          ext::TranscriptionResult result;
          std::string error;
          const auto stop = [&] {
            return !connected || (cancelled && cancelled());
          };
          if (!service.Transcribe(input, stop, &result, &error)) {
            if (stop()) {
              log->error_code = "cancelled";
              return;
            }
            const auto* code = InvalidInputCode(result);
            log->error_code = code ? code : "transcription_failed";
            auto event = json::Value::object();
            event["type"] = "error";
            event["code"] = log->error_code;
            event["message"] = error;
            log->error_event_sent = send(std::move(event));
            return;
          }
          auto done = json::Value::object();
          done["type"] = "transcript.text.done";
          done["text"] = result.text;
          if (!AppendTranscriptionTimestamps(result, &done, &error)) {
            log->error_code = "invalid_transcription_result";
            auto event = json::Value::object();
            event["type"] = "error";
            event["code"] = log->error_code;
            event["message"] = error;
            log->error_event_sent = send(std::move(event));
            return;
          }
          try {
            if (!progress(result.text))
              return;
          } catch (const std::exception& failure) {
            log->error_code = "transcription_failed";
            auto event = json::Value::object();
            event["type"] = "error";
            event["code"] = log->error_code;
            event["message"] = failure.what();
            log->error_event_sent = send(std::move(event));
            return;
          }
          if (diarized) {
            Diarize(&done);
            for (const auto& segment : done.find("segments")->items()) {
              if (!send(segment)) {
                log->error_code = "cancelled";
                return;
              }
            }
          }
          send(std::move(done));
          log->details = "model=" + service.model_id() +
                         " chunks=" + std::to_string(result.chunks) +
                         " generated_tokens=" +
                         std::to_string(result.generated_token_count.value_or(
                             result.generated_ids.size()));
        };
    return response;
  }
  ext::TranscriptionResult result;
  std::string error;
  if (!service.Transcribe(
          ext::TranscriptionRequest{
              .wav = wav,
              .context = prompt == nullptr ? std::string{} : prompt->body,
              .language = language == nullptr || language->body.empty()
                              ? std::nullopt
                              : std::optional<std::string>(language->body),
              .max_new_tokens = maximum_tokens,
              .pcm16k = pcm,
          },
          request.is_cancelled, &result, &error)) {
    if (request.is_cancelled && request.is_cancelled()) {
      return Error(499, "Client Closed Request", "transcription cancelled",
                   "cancelled");
    }
    if (const auto* code = InvalidInputCode(result))
      return Error(400, "Bad Request", std::move(error), code);
    return Error(500, "Internal Server Error", std::move(error),
                 "transcription_failed");
  }
  result.timings.decode_audio_ms += decode_ms;

  HttpResponse response;
  response.status = 200;
  response.reason = "OK";
  if (format == "text") {
    response.body = core::Utf8Decoder{}.Push(result.text, true);
    response.headers.emplace_back("Content-Type", "text/plain; charset=utf-8");
  } else {
    json::Value body = json::Value::object();
    body["text"] = core::Utf8Decoder{}.Push(result.text, true);
    if (format == "verbose_json" || diarized) {
      body["task"] = "transcribe";
      body["language"] = Lower(result.language);
      if (!AppendTranscriptionTimestamps(result, &body, &error, requested)) {
        return Error(500, "Internal Server Error", std::move(error),
                     "invalid_transcription_result");
      }
    }
    if (diarized)
      Diarize(&body);
    response.body = body.dump();
  }
  response.headers.emplace_back("X-Gufo-Schema",
                                std::string(kAudioAsrApiSchema));
  response.headers.emplace_back("X-Gufo-ASR-Backend", service.backend_name());
  response.headers.emplace_back("Server-Timing", ServerTiming(result.timings));
  response.log_details =
      "model=" + service.model_id() +
      " chunks=" + std::to_string(result.chunks) +
      " audio_tokens=" + std::to_string(result.audio_tokens) +
      " generated_tokens=" +
      std::to_string(
          result.generated_token_count.value_or(result.generated_ids.size())) +
      " audio_ms=" +
      std::to_string(1000ULL * result.audio_samples /
                     std::max(1U, result.sample_rate)) +
      " feature_ms=" + std::to_string(result.timings.feature_extraction_ms) +
      " encoder_ms=" + std::to_string(result.timings.audio_encoder_ms) +
      " decoder_ms=" + std::to_string(result.timings.text_decoder_ms);
  return response;
}

}  // namespace

bool IsAudioAsrApiPath(std::string_view path) noexcept {
  return path == kTranscriptionsPath;
}

HttpResponse HandleAudioAsrApiRequest(const HttpRequest& request,
                                      AsrService& service) {
  if (request.path == kTranscriptionsPath && request.method == "POST") {
    return Transcribe(request, service);
  }
  return Error(405, "Method Not Allowed",
               "HTTP method is not supported for this transcription endpoint",
               "method_not_allowed");
}

}  // namespace gufo::server
