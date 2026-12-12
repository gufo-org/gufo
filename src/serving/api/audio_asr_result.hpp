#ifndef GUFO_SERVER_AUDIO_ASR_RESULT_HPP_
#define GUFO_SERVER_AUDIO_ASR_RESULT_HPP_

#include <cmath>
#include <string>
#include <string_view>
#include <utility>

#include "gufo/ext/asr.hpp"
#include "src/formats/json/cpp/json.hpp"
#include "src/formats/utf8/utf8.hpp"

namespace gufo::server {

/// Adds typed results to HTTP verbose_json or CLI JSON. Failure leaves the
/// response body unchanged. Text modes and live callbacks do not use it.
inline bool AppendTranscriptionTimestamps(
    const ext::TranscriptionResult& result, json::Value* body,
    std::string* error) {
  const auto fail = [&](std::string message) {
    if (error != nullptr)
      *error = std::move(message);
    return false;
  };
  if (result.sample_rate == 0)
    return fail("transcription sample rate must be positive");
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
  // Segments are numbered by position, as OpenAI verbose_json segments are;
  // words are not.
  const auto serialize = [&](const auto& rows, const auto& source,
                             std::string_view text_key, bool numbered,
                             json::Value* output) {
    if (!rows.empty() && (!source || *source_name(*source) == '\0'))
      return false;
    for (const auto& row : rows) {
      if (!std::isfinite(row.start) || !std::isfinite(row.end) ||
          row.start < 0 || row.end < row.start || row.end > duration ||
          (row.speaker && row.speaker->empty()))
        return false;
      auto item = json::Value::object();
      if (numbered)
        item["id"] = output->size();
      item["start"] = row.start;
      item["end"] = row.end;
      item[std::string(text_key)] = core::Utf8Decoder{}.Push(row.text, true);
      if (row.speaker)
        item["speaker"] = core::Utf8Decoder{}.Push(*row.speaker, true);
      output->push_back(std::move(item));
    }
    return true;
  };
  auto segments = json::Value::array();
  auto words = json::Value::array();
  if (!serialize(result.segments, result.segment_timestamp_source, "text",
                 true, &segments) ||
      !serialize(result.words, result.word_timestamp_source, "word", false,
                 &words))
    return fail(
        "invalid transcription timestamp bounds, speaker or provenance");
  (*body)["duration"] = duration;
  if (result.generated_token_count)
    (*body)["generated_tokens"] = *result.generated_token_count;
  if (result.report_raw_model_text && !result.decoded.empty())
    (*body)["raw_model_text"] = core::Utf8Decoder{}.Push(result.decoded, true);
  (*body)["segments"] = std::move(segments);
  if (!result.segments.empty())
    (*body)["segment_timestamp_source"] =
        source_name(*result.segment_timestamp_source);
  if (!result.words.empty()) {
    (*body)["words"] = std::move(words);
    (*body)["word_timestamp_source"] =
        source_name(*result.word_timestamp_source);
  }
  if (result.incomplete || result.unaligned_words != 0)
    (*body)["incomplete"] = true;
  if (result.unaligned_words != 0)
    (*body)["unaligned_words"] = result.unaligned_words;
  if (result.alignment_status)
    (*body)["alignment_status"] =
        core::Utf8Decoder{}.Push(*result.alignment_status, true);
  if (result.timestamp_failure_reason)
    (*body)["timestamp_failure_reason"] =
        core::Utf8Decoder{}.Push(*result.timestamp_failure_reason, true);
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
