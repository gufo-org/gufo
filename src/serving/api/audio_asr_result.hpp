#ifndef GUFO_SERVER_AUDIO_ASR_RESULT_HPP_
#define GUFO_SERVER_AUDIO_ASR_RESULT_HPP_

#include <array>
#include <charconv>
#include <cmath>
#include <string>
#include <string_view>
#include <utility>

#include "gufo/ext/asr.hpp"
#include "src/formats/json/cpp/json.hpp"
#include "src/formats/utf8/utf8.hpp"

namespace gufo::server {

/// A bound at most this far outside the audio is clamped to it: frame or
/// chunk rounding at either end, not a wrong time.
inline constexpr double kTranscriptionBoundSlackSeconds = 1.0;

// Select rows only after validating the full result, so filtering cannot
// conceal broken timestamps or change the completion status.
struct TranscriptionFields {
  bool segments = true;
  bool words = true;
};

/// Adds typed results to HTTP verbose_json or CLI JSON. Text modes and live
/// callbacks do not use it. A row Gufo cannot report as given (a non-finite,
/// reversed or out-of-range bound, an empty speaker, or rows without a
/// timestamp source) drops every time, never the text: `segments` is empty,
/// `words` is absent, and `incomplete` and `timestamp_failure_reason` say why.
/// Fails, leaving the body unchanged, only for a result without a sample rate.
inline bool AppendTranscriptionTimestamps(
    const ext::TranscriptionResult& result, json::Value* body,
    std::string* error, TranscriptionFields fields = {}) {
  if (result.sample_rate == 0) {
    if (error != nullptr)
      *error = "transcription sample rate must be positive";
    return false;
  }
  const double duration =
      static_cast<double>(result.audio_samples) / result.sample_rate;
  const auto source_name = [](ext::TranscriptionTimestampSource source) {
    switch (source) {
      case ext::TranscriptionTimestampSource::kNative:
        return "native";
      case ext::TranscriptionTimestampSource::kForcedAlignment:
        return "forced_alignment";
      case ext::TranscriptionTimestampSource::kChunkBounds:
        return "chunk_bounds";
    }
    return "";
  };
  const auto seconds = [](double value) {
    std::array<char, 32> text{};
    const auto end =
        std::to_chars(text.data(), text.data() + text.size(), value).ptr;
    return std::string(text.data(), end) + " s";
  };
  const auto clamp = [&](double bound) {
    if (bound < 0 && bound >= -kTranscriptionBoundSlackSeconds)
      return 0.0;
    if (bound > duration && bound <= duration + kTranscriptionBoundSlackSeconds)
      return duration;
    return bound;
  };
  std::string invalid;
  // Segments are numbered by position, as OpenAI verbose_json segments are;
  // words are not.
  const auto serialize = [&](const auto& rows, const auto& source,
                             std::string_view kind, std::string_view text_key,
                             bool numbered, json::Value* output) {
    if (!rows.empty() && (!source || *source_name(*source) == '\0')) {
      invalid = std::string(kind) + "s have no timestamp source";
      return false;
    }
    for (const auto& row : rows) {
      const auto reject = [&](const std::string& reason) {
        invalid = std::string(kind) + " " + std::to_string(output->size()) +
                  " " + reason;
        return false;
      };
      if (!std::isfinite(row.start) || !std::isfinite(row.end))
        return reject("has a non-finite bound");
      const double start = clamp(row.start);
      const double end = clamp(row.end);
      if (start < 0)
        return reject("starts at " + seconds(row.start) + ", before the audio");
      if (end > duration)
        return reject("ends at " + seconds(row.end) + ", after the " +
                      seconds(duration) + " of audio");
      if (end < start)
        return reject("ends before it starts");
      if (row.speaker && row.speaker->empty())
        return reject("has an empty speaker");
      auto item = json::Value::object();
      if (numbered)
        item["id"] = output->size();
      item["start"] = start;
      item["end"] = end;
      item[std::string(text_key)] = core::Utf8Decoder{}.Push(row.text, true);
      if (row.speaker)
        item["speaker"] = core::Utf8Decoder{}.Push(*row.speaker, true);
      output->push_back(std::move(item));
    }
    return true;
  };
  auto segments = json::Value::array();
  auto words = json::Value::array();
  const bool timed = serialize(result.segments, result.segment_timestamp_source,
                               "segment", "text", true, &segments) &&
                     serialize(result.words, result.word_timestamp_source,
                               "word", "word", false, &words);
  (*body)["duration"] = duration;
  if (result.generated_token_count)
    (*body)["generated_tokens"] = *result.generated_token_count;
  if (result.report_raw_model_text && !result.decoded.empty())
    (*body)["raw_model_text"] = core::Utf8Decoder{}.Push(result.decoded, true);
  if (fields.segments) {
    (*body)["segments"] = timed ? std::move(segments) : json::Value::array();
    if (timed && !result.segments.empty())
      (*body)["segment_timestamp_source"] =
          source_name(*result.segment_timestamp_source);
  }
  if (fields.words && timed && !result.words.empty()) {
    (*body)["words"] = std::move(words);
    (*body)["word_timestamp_source"] =
        source_name(*result.word_timestamp_source);
  }
  if (!timed || result.incomplete || result.unaligned_words != 0)
    (*body)["incomplete"] = true;
  if (result.unaligned_words != 0)
    (*body)["unaligned_words"] = result.unaligned_words;
  if (result.alignment_status)
    (*body)["alignment_status"] =
        core::Utf8Decoder{}.Push(*result.alignment_status, true);
  std::string failure =
      timed ? std::string{} : "timestamps dropped: " + invalid;
  if (result.timestamp_failure_reason)
    failure += (failure.empty() ? "" : "; ") + *result.timestamp_failure_reason;
  if (!timed || result.timestamp_failure_reason)
    (*body)["timestamp_failure_reason"] =
        core::Utf8Decoder{}.Push(failure, true);
  if (result.inference_provenance) {
    const auto device = [](const ext::TranscriptionDeviceProof& proof) {
      auto value = json::Value::object();
      value["backend"] = core::Utf8Decoder{}.Push(proof.backend, true);
      value["device_type"] = core::Utf8Decoder{}.Push(proof.device_type, true);
      value["device_name"] = core::Utf8Decoder{}.Push(proof.device_name, true);
      value["execution_verified"] = proof.execution_verified;
      value["cpu_fallback"] = proof.cpu_fallback;
      return value;
    };
    const auto& provenance = *result.inference_provenance;
    auto value = json::Value::object();
    value["source"] = core::Utf8Decoder{}.Push(provenance.source, true);
    value["audio_encoder"] = device(provenance.audio_encoder);
    value["text_decoder"] = device(provenance.text_decoder);
    (*body)["inference_provenance"] = std::move(value);
  }
  return true;
}

}  // namespace gufo::server

#endif  // GUFO_SERVER_AUDIO_ASR_RESULT_HPP_
