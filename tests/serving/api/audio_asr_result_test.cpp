#include "src/serving/api/audio_asr_result.hpp"

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numbers>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/serving/api/audio_asr_api.hpp"
#include "src/serving/audio/cpp/audio_buffer.hpp"

namespace {

using gufo::ext::TranscriptionResult;
using Source = gufo::ext::TranscriptionTimestampSource;
using gufo::json::Value;
using gufo::server::AppendTranscriptionTimestamps;

TranscriptionResult TimedResult() {
  TranscriptionResult result;
  result.sample_rate = 16000;
  result.audio_samples = 32000;
  result.segments = {{0.0, 1.5, "Hello", "speaker-0"},
                     {0.5, 2.0, "Yes", "speaker-1"}};
  result.words = {{0.1, 0.6, "Hello", "speaker-0"},
                  {0.5, 0.9, "Yes", "speaker-1"}};
  result.segment_timestamp_source = Source::kNative;
  result.word_timestamp_source = Source::kForcedAlignment;
  result.generated_token_count = 37;
  return result;
}

void TestTimedResult() {
  auto result = TimedResult();
  auto body = Value::object();
  body["text"] = "Hello Yes";
  std::string error;
  assert(AppendTranscriptionTimestamps(result, &body, &error));
  assert(body.member_double("duration") == 2.0);
  assert(body.member_size("generated_tokens") == 37);
  assert(body.member_str("text") == "Hello Yes");
  assert(body.member_str("segment_timestamp_source") == "native");
  assert(body.member_str("word_timestamp_source") == "forced_alignment");
  const auto& segments = body.find("segments")->items();
  assert(segments.size() == 2);
  // Segment IDs are positions, first in each row; words have none.
  assert(segments[0].members().front().first == "id");
  assert(segments[0].member_size("id", 99) == 0);
  assert(segments[1].member_size("id") == 1);
  assert(segments[0].member_double("end") == 1.5);
  assert(segments[1].member_double("start") == 0.5);
  assert(segments[1].member_str("speaker") == "speaker-1");
  const auto& words = body.find("words")->items();
  assert(words[0].member_str("word") == "Hello");
  assert(!words[0].contains("text"));
  assert(!words[0].contains("id"));
  assert(!body.dump().empty());
}

void TestTextOnlyAndOptionalSpeakers() {
  TranscriptionResult legacy;
  auto body = Value::object();
  assert(AppendTranscriptionTimestamps(legacy, &body, nullptr));
  assert(body.find("segments")->empty());
  assert(!body.contains("words"));
  assert(!body.contains("segment_timestamp_source"));
  assert(!body.contains("inference_provenance"));
  assert(!body.contains("generated_tokens"));
  assert(!body.contains("raw_model_text"));
  auto timed = TimedResult();
  timed.segments[0].speaker.reset();
  timed.word_timestamp_source = Source::kChunkBounds;
  assert(AppendTranscriptionTimestamps(timed, &body, nullptr));
  assert(!body.find("segments")->items()[0].contains("speaker"));
  assert(body.member_str("word_timestamp_source") == "chunk_bounds");
}

void TestRawModelText() {
  auto result = TimedResult();
  result.segments.push_back({1.0, 1.0, "point", "speaker-0"});
  result.words.push_back({1.0, 1.0, "point", "speaker-0"});
  auto expected = Value::object();
  expected["text"] = "Hello Yes";
  assert(AppendTranscriptionTimestamps(result, &expected, nullptr));
  assert(!expected.contains("raw_model_text"));
  const std::string raw = "<spk0>Héllo \"quoted\"\n<spk1>Yes<end>";
  result.decoded = raw;
  // Decoder output stays internal unless the provider opts in, as Qwen3-ASR's
  // "language English<asr_text>" prefix does.
  auto internal = Value::object();
  internal["text"] = "Hello Yes";
  assert(AppendTranscriptionTimestamps(result, &internal, nullptr));
  assert(internal.dump() == expected.dump());
  result.report_raw_model_text = true;
  auto actual = Value::object();
  actual["text"] = "Hello Yes";
  assert(AppendTranscriptionTimestamps(result, &actual, nullptr));
  assert(actual.member_str("raw_model_text") == raw);
  // Raw decoder text must not rewrite plain text, overlaps, point events,
  // speaker identities or any other structured result field.
  assert(actual.size() == expected.size() + 1);
  for (const auto& [key, value] : expected.members()) {
    const auto* emitted = actual.find(key);
    assert(emitted != nullptr && emitted->dump() == value.dump());
  }
  const auto& segments = actual.find("segments")->items();
  assert(segments.size() == 3);
  assert(segments[2].member_double("start") == 1.0);
  assert(segments[2].member_double("end") == 1.0);
  // A malformed byte becomes U+FFFD so the response stays valid JSON.
  result.decoded = "<spk0>\xff";
  actual = Value::object();
  assert(AppendTranscriptionTimestamps(result, &actual, nullptr));
  assert(actual.member_str("raw_model_text") == "<spk0>\xEF\xBF\xBD");
  assert(gufo::json::parse(actual.dump()).member_str("raw_model_text") ==
         "<spk0>\xEF\xBF\xBD");
}

// One bad row keeps the text and every other field but drops every time.
void ExpectTimesDropped(const TranscriptionResult& result,
                        std::string_view reason) {
  auto body = Value::object();
  body["text"] = "kept";
  std::string error;
  assert(AppendTranscriptionTimestamps(result, &body, &error));
  assert(error.empty());
  assert(body.member_str("text") == "kept");
  assert(body.member_double("duration") == 2.0);
  assert(body.member_size("generated_tokens") == 37);
  assert(body.find("segments")->is_array() && body.find("segments")->empty());
  assert(!body.contains("words"));
  assert(!body.contains("segment_timestamp_source"));
  assert(!body.contains("word_timestamp_source"));
  assert(body.find("incomplete")->as_bool());
  const auto failure = body.member_str("timestamp_failure_reason");
  assert(failure.starts_with("timestamps dropped: "));
  assert(failure.find(reason) != std::string::npos);
}

void TestInvalidProviderResults() {
  auto result = TimedResult();
  result.segments[0].start = -1.5;
  ExpectTimesDropped(result, "segment 0 starts at -1.5 s, before the audio");
  result = TimedResult();
  result.words[0].end = std::numeric_limits<double>::infinity();
  ExpectTimesDropped(result, "word 0 has a non-finite bound");
  result = TimedResult();
  result.segments[1].start = std::numeric_limits<double>::quiet_NaN();
  ExpectTimesDropped(result, "segment 1 has a non-finite bound");
  result = TimedResult();
  result.words[1].end = 3.25;
  ExpectTimesDropped(result, "word 1 ends at 3.25 s, after the 2 s of audio");
  result = TimedResult();
  result.words[0].start = 1.0;
  ExpectTimesDropped(result, "word 0 ends before it starts");
  result = TimedResult();
  result.segment_timestamp_source.reset();
  ExpectTimesDropped(result, "segments have no timestamp source");
  result = TimedResult();
  result.word_timestamp_source = static_cast<Source>(100);
  ExpectTimesDropped(result, "words have no timestamp source");
  result = TimedResult();
  result.words[0].speaker = "";
  ExpectTimesDropped(result, "word 0 has an empty speaker");
  // The provider's own reason follows the host's.
  result = TimedResult();
  result.words[0].start = 1.0;
  result.timestamp_failure_reason = "aligner stopped early";
  ExpectTimesDropped(result,
                     "word 0 ends before it starts; aligner stopped early");
  // Only a result without a sample rate still fails, leaving the body as is.
  result = TimedResult();
  result.sample_rate = 0;
  auto body = Value::object();
  body["text"] = "unchanged";
  std::string error;
  assert(!AppendTranscriptionTimestamps(result, &body, &error));
  assert(!error.empty());
  assert(body.dump() == "{\"text\":\"unchanged\"}");
}

void TestRoundingClamped() {
  // Up to a second outside the 2 s of audio is rounding: clamped, not dropped.
  auto result = TimedResult();
  result.segments[1].end = 2.75;
  result.words[0].start = -0.25;
  result.words.push_back({2.5, 3.0, "tail", "speaker-1"});
  auto body = Value::object();
  assert(AppendTranscriptionTimestamps(result, &body, nullptr));
  assert(!body.contains("incomplete"));
  assert(!body.contains("timestamp_failure_reason"));
  const auto& segments = body.find("segments")->items();
  assert(segments[1].member_double("end") == 2.0);
  const auto& words = body.find("words")->items();
  assert(words[0].member_double("start") == 0.0);
  assert(words[2].member_double("start") == 2.0);
  assert(words[2].member_double("end") == 2.0);
}

void TestIncompleteAlignment() {
  auto result = TimedResult();
  result.unaligned_words = 2;
  result.alignment_status = "partial";
  result.timestamp_failure_reason = "two words could not be aligned";
  auto body = Value::object();
  assert(AppendTranscriptionTimestamps(result, &body, nullptr));
  assert(body.find("incomplete")->as_bool());
  assert(body.member_size("unaligned_words") == 2);
  assert(body.member_str("alignment_status") == "partial");
  assert(body.member_str("timestamp_failure_reason") ==
         "two words could not be aligned");
  TranscriptionResult legacy;
  auto empty = Value::object();
  assert(AppendTranscriptionTimestamps(legacy, &empty, nullptr));
  assert(!empty.contains("incomplete"));
  result = TimedResult();
  result.incomplete = true;
  body = Value::object();
  assert(AppendTranscriptionTimestamps(result, &body, nullptr));
  assert(body.find("incomplete")->as_bool());
}

class DefaultRunner : public gufo::ext::AsrRunner {
public:
  bool Transcribe(const gufo::ext::TranscriptionRequest&,
                  const gufo::ext::CancellationCheck&, TranscriptionResult*,
                  std::string*) override {
    return false;
  }
};

class LongRecordingRunner final : public DefaultRunner {
public:
  std::size_t DefaultNewTokens() const override { return 32768; }
  std::size_t MaximumNewTokens() const override { return 65536; }
  std::uint64_t MaximumAudioSeconds() const override { return 3600; }
  std::string BackendName() const override { return "nemo-sdk-vulkan"; }
};

void TestProviderCapabilities() {
  const DefaultRunner legacy;
  const LongRecordingRunner long_recording;
  assert(legacy.DefaultNewTokens() == 256);
  assert(legacy.MaximumNewTokens() == 512);
  assert(legacy.MaximumAudioSeconds() == 1800);
  assert(legacy.BackendName() == "native-hip");
  assert(legacy.InputSampleRate() == 16000);
  const gufo::ext::AsrRunner& provider = long_recording;
  assert(provider.DefaultNewTokens() == 32768);
  assert(provider.MaximumNewTokens() == 65536);
  assert(provider.MaximumAudioSeconds() == 3600);
  assert(provider.BackendName() == "nemo-sdk-vulkan");
}

void TestExecutionProvenance() {
  auto result = TimedResult();
  result.inference_provenance = gufo::ext::TranscriptionInferenceProvenance{
      .source = "mock-scheduled-ops-v1",
      .audio_encoder = {.backend = "vulkan",
                        .device_type = "gpu",
                        .device_name = "mock GPU",
                        .execution_verified = true,
                        .cpu_fallback = false},
      .text_decoder = {},
  };
  auto body = Value::object();
  assert(AppendTranscriptionTimestamps(result, &body, nullptr));
  const auto* provenance = body.find("inference_provenance");
  assert(provenance->member_str("source") == "mock-scheduled-ops-v1");
  const auto* encoder = provenance->find("audio_encoder");
  assert(encoder->find("execution_verified")->as_bool());
  assert(!encoder->find("cpu_fallback")->as_bool());
  const auto* decoder = provenance->find("text_decoder");
  assert(!decoder->find("execution_verified")->as_bool());
  assert(decoder->find("cpu_fallback")->as_bool());
}

// Two seconds of 16 kHz mono PCM16 silence.
std::string SilentWav() {
  std::string wav = "RIFF";
  const auto u16 = [&](std::uint16_t value) {
    wav += static_cast<char>(value);
    wav += static_cast<char>(value >> 8);
  };
  const auto u32 = [&](std::uint32_t value) {
    u16(static_cast<std::uint16_t>(value));
    u16(static_cast<std::uint16_t>(value >> 16));
  };
  u32(36 + 64000);
  wav += "WAVEfmt ";
  u32(16);
  u16(1);
  u16(1);
  u32(16000);
  u32(32000);
  u16(2);
  u16(16);
  wav += "data";
  u32(64000);
  wav.append(64000, '\0');
  return wav;
}

gufo::server::HttpResponse PostTranscription(
    gufo::server::AsrService& service,
    const std::vector<std::pair<std::string, std::string>>& fields) {
  std::string body;
  for (const auto& [name, value] : fields)
    body += "--asr-result-test\r\nContent-Disposition: form-data; name=\"" +
            name + "\"\r\n\r\n" + value + "\r\n";
  body +=
      "--asr-result-test\r\nContent-Disposition: form-data; name=\"file\"; "
      "filename=\"audio.wav\"\r\nContent-Type: audio/wav\r\n\r\n" +
      SilentWav() + "\r\n--asr-result-test--\r\n";
  const gufo::server::HttpRequest request{
      .method = "POST",
      .path = "/v1/audio/transcriptions",
      .query = {},
      .body = std::move(body),
      .headers = {
          {"Content-Type", "multipart/form-data; boundary=asr-result-test"}}};
  return gufo::server::HandleAudioAsrApiRequest(request, service);
}

// A registered provider, so the service reads its declared limits.
std::size_t budget_default = 256;
std::size_t budget_maximum = 512;
std::size_t budget_received = 0;

class BudgetRunner final : public DefaultRunner {
public:
  bool Transcribe(const gufo::ext::TranscriptionRequest& request,
                  const gufo::ext::CancellationCheck&,
                  TranscriptionResult* result, std::string*) override {
    budget_received = request.max_new_tokens;
    result->text = "budget";
    return true;
  }
  std::size_t DefaultNewTokens() const override { return budget_default; }
  std::size_t MaximumNewTokens() const override { return budget_maximum; }
};

void TestProviderTokenBudget() {
  gufo::ext::RegisterAsrProvider(
      {.id = "asr-budget-test",
       .create = +[](const std::string&, std::size_t,
                     std::string*) -> std::unique_ptr<gufo::ext::AsrRunner> {
         return std::make_unique<BudgetRunner>();
       }});
  const auto service = [](std::size_t default_tokens,
                          std::size_t maximum_tokens) {
    budget_default = default_tokens;
    budget_maximum = maximum_tokens;
    return std::make_unique<gufo::server::AsrService>(
        gufo::server::AsrServiceOptions{.validate_model = false,
                                        .model_id = "asr-budget-test"});
  };
  const gufo::server::AsrService invalid(
      {.validate_model = true, .model_id = "asr-budget-test"});
  assert(!invalid.ready());
  assert(invalid.initialization_error().find("asr-budget-test") !=
         std::string::npos);
  // A request without max_tokens gets the provider's default, not 256.
  auto long_recording = service(20000, 65536);
  assert(long_recording->ready());
  assert(long_recording->default_new_tokens() == 20000);
  budget_received = 0;
  auto hot = PostTranscription(*long_recording, {{"temperature", "1"}});
  assert(hot.status == 400 &&
         hot.body.find("invalid_temperature") != std::string::npos);
  assert(hot.body.find("Qwen3-ASR") == std::string::npos);
  assert(budget_received == 0);
  assert(PostTranscription(*long_recording, {}).status == 200);
  assert(budget_received == 20000);
  assert(PostTranscription(*long_recording, {{"max_tokens", "65536"}}).status ==
         200);
  assert(budget_received == 65536);
  auto above = PostTranscription(*long_recording, {{"max_tokens", "65537"}});
  assert(above.status == 400);
  assert(above.body.find("between 1 and 65536") != std::string::npos);
  // The defaults keep today's budget.
  auto legacy = service(256, 512);
  assert(legacy->ready());
  assert(PostTranscription(*legacy, {}).status == 200);
  assert(budget_received == 256);
  assert(PostTranscription(*legacy, {{"max_tokens", "513"}}).status == 400);
  // A default the maximum does not cover, or no default, cannot load.
  auto small = service(256, 128);
  assert(!small->ready());
  assert(small->initialization_error().find("maximum of 128") !=
         std::string::npos);
  assert(!service(0, 512)->ready());
  auto equal = service(128, 128);
  assert(equal->ready());
  assert(PostTranscription(*equal, {}).status == 200);
  assert(budget_received == 128);
}

void TestProviderRequestError() {
  gufo::server::AsrService service(
      {.validate_model = false,
       .model_id = "asr-result-test",
       .runner = [](const gufo::ext::TranscriptionRequest& request,
                    const gufo::ext::CancellationCheck&,
                    TranscriptionResult* out, std::string* error) {
         if (request.context.empty() && !request.language) {
           out->text = "ok";
           return true;
         }
         // The same diagnostic can describe a bad request or a broken model.
         *error = "unsupported token";
         out->invalid_request =
             request.context == "reserved" || request.language.has_value();
         return false;
       }});
  auto rejected = PostTranscription(service, {{"prompt", "reserved"}});
  assert(rejected.status == 400);
  const auto body = gufo::json::parse(rejected.body);
  const auto* error = body.find("error");
  assert(error && error->member_str("type") == "invalid_request_error");
  assert(error->member_str("code") == "invalid_transcription_request");
  assert(error->member_str("message") == "unsupported token");

  auto stream =
      PostTranscription(service, {{"language", "bad"}, {"stream", "true"}});
  assert(stream.status == 200 && stream.streaming_body);
  std::string events;
  stream.streaming_body([&](std::string_view bytes) {
    events += bytes;
    return true;
  });
  assert(stream.stream_log->error_event_sent);
  assert(stream.stream_log->error_code == "invalid_transcription_request");
  assert(events.find(R"("code":"invalid_transcription_request")") !=
         std::string::npos);
  assert(events.find("transcript.text.done") == std::string::npos);

  auto failed = PostTranscription(service, {{"prompt", "ordinary"}});
  assert(failed.status == 500);
  assert(gufo::json::parse(failed.body).find("error")->member_str("code") ==
         "transcription_failed");
  assert(PostTranscription(service, {}).status == 200);
}

void TestTimestampGranularities() {
  int calls = 0;
  auto result = TimedResult();
  result.text = "Hello Yes";
  gufo::server::AsrService service(
      {.validate_model = false,
       .model_id = "asr-result-test",
       .runner = [&](const gufo::ext::TranscriptionRequest&,
                     const gufo::ext::CancellationCheck&,
                     TranscriptionResult* out, std::string*) {
         ++calls;
         *out = result;
         return true;
       }});
  using Field = std::pair<std::string, std::string>;
  const Field verbose{"response_format", "verbose_json"};
  const Field word{"timestamp_granularities[]", "word"};
  const Field segment{"timestamp_granularities[]", "segment"};
  const auto post = [&](std::vector<Field> fields) {
    auto response = PostTranscription(service, fields);
    assert(response.status == 200);
    return gufo::json::parse(response.body);
  };
  auto all = post({verbose});
  assert(all.contains("segments") && all.contains("words"));
  assert(post({word, verbose, segment}).dump() == all.dump());
  auto words = post({verbose, word, word});
  assert(words.find("words")->items().size() == 2);
  assert(words.contains("word_timestamp_source"));
  assert(!words.contains("segments") &&
         !words.contains("segment_timestamp_source"));
  auto segments = post({segment, verbose});
  assert(segments.find("segments")->items().size() == 2);
  assert(segments.contains("segment_timestamp_source"));
  assert(!segments.contains("words") &&
         !segments.contains("word_timestamp_source"));
  assert(PostTranscription(service, {word}).status == 400);
  assert(PostTranscription(
             service, {verbose, word, {"timestamp_granularities[]", "bad"}})
             .status == 400);
  for (const Field& field :
       {verbose, Field{"file", "other"}, Field{"unknown", "x"}}) {
    auto duplicate = PostTranscription(service, {field, field});
    assert(duplicate.status == 400);
    assert(duplicate.body.find("invalid_multipart") != std::string::npos);
  }
  assert(calls == 4);
  result.words.front().end = 10.0;
  auto invalid = post({verbose, segment});
  assert(invalid.contains("incomplete") && invalid.find("segments")->empty());
  result = {};
  result.text = "untimed";
  auto untimed = post({verbose, word});
  assert(untimed.member_str("text") == "untimed" && !untimed.contains("words"));
}

void TestDiarizedJson() {
  auto result = TimedResult();
  result.text = "Hello Yes";
  gufo::server::AsrService service(
      {.validate_model = false,
       .model_id = "asr-result-test",
       .runner = [&](const gufo::ext::TranscriptionRequest&,
                     const gufo::ext::CancellationCheck&,
                     TranscriptionResult* out, std::string*) {
         *out = result;
         return true;
       }});
  const std::pair<std::string, std::string> format{"response_format",
                                                   "diarized_json"};
  const auto post = [&] {
    auto response = PostTranscription(service, {format});
    assert(response.status == 200);
    return gufo::json::parse(response.body);
  };
  auto body = post();
  assert(body.member_str("task") == "transcribe");
  assert(body.find("usage")->member_size("seconds") == 2);
  assert(!body.contains("words"));
  assert(body.member_size("speaker_count") == 2);
  assert(body.member_str("diarization_status") == "complete");
  const auto& segments = body.find("segments")->items();
  assert(segments.size() == 2);
  assert(segments[0].member_str("id") != segments[1].member_str("id"));
  assert(segments[0].member_str("type") == "transcript.text.segment");
  assert(segments[0].member_double("end") > segments[1].member_double("start"));
  assert(segments[1].member_str("speaker") == "speaker-1");
  auto stream = PostTranscription(service, {format, {"stream", "true"}});
  assert(stream.status == 200 && stream.streaming_body);
  std::vector<std::string> events;
  stream.streaming_body([&](std::string_view data) {
    events.emplace_back(data);
    return true;
  });
  assert(events.size() == 4);
  for (std::size_t i = 0; i < 2; ++i)
    assert(events[i + 1] == "event: transcript.text.segment\ndata: " +
                                segments[i].dump() + "\n\n");
  assert(events.back().starts_with("event: transcript.text.done"));
  auto close = PostTranscription(service, {format, {"stream", "true"}});
  int writes = 0;
  close.streaming_body([&](std::string_view) { return ++writes < 2; });
  assert(writes == 2 && close.stream_log->error_code == "cancelled");

  result.segments[0].speaker = "speaker-1";
  auto single = post();
  assert(single.member_size("speaker_count") == 1);
  assert(single.member_str("diarization_status") == "complete");
  result.segments[0].speaker.reset();
  auto partial = post();
  assert(partial.member_str("text") == result.text);
  assert(partial.member_str("diarization_status") == "partial");
  assert(partial.find("segments")->size() == 1);
  for (auto& row : result.segments)
    row.text.clear();
  auto words = post();
  assert(words.find("segments")->items()[0].member_str("text") == "Hello");
  assert(words.find("segments")->items()[0].member_double("start") == 0.1);
  result.unaligned_words = 1;
  result.alignment_status = "partial";
  auto unaligned = post();
  assert(unaligned.member_str("diarization_status") == "partial");
  assert(unaligned.member_size("unaligned_words") == 1);
  assert(unaligned.member_str("alignment_status") == "partial");
  assert(unaligned.member_size("speaker_count") == 2);
  assert(unaligned.member_str("text") == result.text);
  result.words[0].end = 10.0;
  auto invalid = post();
  assert(invalid.contains("speaker_count") &&
         invalid.member_size("speaker_count") == 0);
  assert(invalid.member_str("text") == result.text &&
         invalid.contains("incomplete"));
  assert(invalid.find("segments")->empty());
  assert(invalid.member_str("diarization_status") == "unavailable");
}

enum class SseMode {
  kComplete,
  kPartial,
  kInvalidBounds,
  kChangedPrefix,
  kDisconnect
};

void TestSseResult(SseMode mode) {
  bool cancellation_observed = false;
  gufo::server::AsrService service(
      {.validate_model = false,
       .model_id = "asr-result-test",
       .runner = [&](const gufo::ext::TranscriptionRequest& request,
                     const gufo::ext::CancellationCheck& stopped,
                     TranscriptionResult* result, std::string* error) {
         // A default-rate service keeps the 16 kHz PCM path.
         assert(request.wav.empty() && request.pcm16k.size() == 32000);
         if (!request.on_text("Hello") || !request.on_text("Hello Yes")) {
           cancellation_observed = stopped();
           *error = "transcription cancelled";
           return false;
         }
         *result = TimedResult();
         result->text =
             mode == SseMode::kChangedPrefix ? "Changed" : "Hello Yes";
         result->decoded = "<spk:0> Hello <spk:1> Yes";
         result->report_raw_model_text = true;
         result->words.push_back({1.0, 1.0, "point", "speaker-0"});
         result->alignment_status = "aligned";
         const gufo::ext::TranscriptionDeviceProof proof{
             .backend = "vulkan",
             .device_type = "gpu",
             .device_name = "mock GPU",
             .execution_verified = true,
             .cpu_fallback = false};
         result->inference_provenance =
             gufo::ext::TranscriptionInferenceProvenance{
                 .source = "mock-executed-ops",
                 .audio_encoder = proof,
                 .text_decoder = proof};
         if (mode == SseMode::kPartial) {
           result->incomplete = true;
           result->unaligned_words = 1;
           result->alignment_status = "partial";
         }
         if (mode == SseMode::kInvalidBounds)
           result->words[0].end = 4.0;
         return true;
       }});
  assert(service.ready());
  auto response = PostTranscription(service, {{"stream", "true"}});
  assert(response.status == 200 && response.streaming_body);
  bool backend_header = false;
  for (const auto& [name, value] : response.headers)
    backend_header |= name == "X-Gufo-ASR-Backend" && value == "native-hip";
  assert(backend_header);
  std::vector<Value> events;
  response.streaming_body([&](std::string_view bytes) {
    if (mode == SseMode::kDisconnect)
      return false;
    const auto begin = bytes.find("\ndata: ");
    assert(begin != std::string_view::npos);
    events.push_back(
        gufo::json::parse(bytes.substr(begin + 7, bytes.size() - begin - 9)));
    return true;
  });
  if (mode == SseMode::kDisconnect) {
    assert(cancellation_observed && events.empty());
    assert(response.stream_log->error_code == "cancelled");
    return;
  }
  assert(events.size() == 3);
  assert(events[0].member_str("type") == "transcript.text.delta");
  assert(events[0].member_str("delta") == "Hello");
  const auto& terminal = events.back();
  if (mode == SseMode::kChangedPrefix) {
    assert(terminal.member_str("type") == "error");
    assert(response.stream_log->error_event_sent);
    assert(terminal.member_str("code") == "transcription_failed");
    return;
  }
  assert(terminal.member_str("type") == "transcript.text.done");
  assert(terminal.member_str("text") == "Hello Yes");
  assert(response.stream_log->error_code.empty());
  if (mode == SseMode::kInvalidBounds) {
    // The decoded transcript survives a bad time; only the times are dropped.
    assert(terminal.find("segments")->empty());
    assert(!terminal.contains("words"));
    assert(terminal.find("incomplete")->as_bool());
    assert(terminal.member_str("timestamp_failure_reason")
               .find("word 0 ends at 4 s") != std::string::npos);
    assert(terminal.member_str("raw_model_text") ==
           "<spk:0> Hello <spk:1> Yes");
    return;
  }
  assert(terminal.member_str("raw_model_text") == "<spk:0> Hello <spk:1> Yes");
  assert(terminal.member_double("duration") == 2.0);
  const auto& segments = terminal.find("segments")->items();
  assert(segments[0].member_double("end") > segments[1].member_double("start"));
  assert(segments[1].member_size("id") == 1);
  assert(terminal.find("words")->items().size() == 3);
  const auto& point = terminal.find("words")->items().back();
  assert(point.member_double("start") == point.member_double("end"));
  assert(terminal.find("inference_provenance")->member_str("source") ==
         "mock-executed-ops");
  assert(terminal.find("streaming_capabilities") == nullptr);
  if (mode == SseMode::kPartial) {
    assert(terminal.find("incomplete")->as_bool());
    assert(terminal.member_size("unaligned_words") == 1);
  }
}

std::uint32_t rate_under_test = 24000;
bool native_rate_received = false;

class NativeRateRunner final : public DefaultRunner {
public:
  std::uint32_t InputSampleRate() const override { return rate_under_test; }
  bool Transcribe(const gufo::ext::TranscriptionRequest& request,
                  const gufo::ext::CancellationCheck&,
                  TranscriptionResult* result, std::string* error) override {
    assert(request.pcm16k.empty());
    gufo::server::AudioBuffer audio;
    assert(gufo::server::DecodeWav(request.wav, &audio, error));
    assert(audio.sample_rate == 24000 && audio.channels == 1);
    assert(audio.samples.size() == 24000);
    double power = 0.0;
    for (const float sample : audio.samples)
      power += static_cast<double>(sample) * sample;
    // A 10 kHz tone survives 48 kHz -> 24 kHz (RMS 0.7 / sqrt(2) = 0.49).
    // A 16 kHz step in between would remove it.
    assert(std::sqrt(power / static_cast<double>(audio.samples.size())) > 0.3);
    native_rate_received = true;
    result->text = "heard";
    result->sample_rate = audio.sample_rate;
    result->audio_samples = audio.samples.size();
    if (request.on_text)
      assert(request.on_text("heard"));
    return true;
  }
};

std::unique_ptr<gufo::ext::AsrRunner> MakeNativeRateRunner(const std::string&,
                                                           std::size_t,
                                                           std::string*) {
  return std::make_unique<NativeRateRunner>();
}

void TestNativeInputRate() {
  gufo::ext::RegisterAsrProvider(
      {.id = "native-rate-test", .create = MakeNativeRateRunner});
  for (const std::uint32_t bad : {0U, 7999U, 192001U}) {
    rate_under_test = bad;
    gufo::server::AsrService service(
        {.validate_model = false, .model_id = "native-rate-test"});
    assert(!service.ready());
    assert(service.initialization_error().find("sample rate") !=
           std::string::npos);
  }
  rate_under_test = 24000;
  std::vector<float> tone(48000);
  for (std::size_t i = 0; i < tone.size(); ++i)
    tone[i] =
        0.7F * static_cast<float>(std::sin(2.0 * std::numbers::pi * 10000.0 *
                                           static_cast<double>(i) / 48000.0));
  const auto wav = gufo::server::EncodeMonoFloatWav(tone, 48000);
  for (const bool stream : {false, true}) {
    native_rate_received = false;
    gufo::server::AsrService service(
        {.validate_model = false, .model_id = "native-rate-test"});
    assert(service.ready() && service.input_sample_rate() == 24000);
    std::string body =
        "--native-rate-test\r\nContent-Disposition: form-data; name=\"file\"; "
        "filename=\"audio.wav\"\r\n\r\n";
    body.append(reinterpret_cast<const char*>(wav.data()), wav.size());
    if (stream)
      body +=
          "\r\n--native-rate-test\r\nContent-Disposition: form-data; "
          "name=\"stream\"\r\n\r\ntrue";
    body += "\r\n--native-rate-test--\r\n";
    const gufo::server::HttpRequest request{
        .method = "POST",
        .path = "/v1/audio/transcriptions",
        .query = {},
        .body = body,
        .headers = {{"Content-Type",
                     "multipart/form-data; boundary=native-rate-test"}}};
    auto response = gufo::server::HandleAudioAsrApiRequest(request, service);
    assert(response.status == 200);
    if (stream)
      response.streaming_body([](std::string_view) { return true; });
    assert(native_rate_received);
  }
}

}  // namespace

int main() {
  TestNativeInputRate();
  TestTimedResult();
  TestTextOnlyAndOptionalSpeakers();
  TestRawModelText();
  TestInvalidProviderResults();
  TestRoundingClamped();
  TestIncompleteAlignment();
  TestProviderCapabilities();
  TestProviderTokenBudget();
  TestProviderRequestError();
  TestTimestampGranularities();
  TestDiarizedJson();
  TestExecutionProvenance();
  for (const auto mode :
       {SseMode::kComplete, SseMode::kPartial, SseMode::kInvalidBounds,
        SseMode::kChangedPrefix, SseMode::kDisconnect})
    TestSseResult(mode);
}
