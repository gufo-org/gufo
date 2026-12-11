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
#include <vector>

#include "src/serving/api/audio_asr_api.hpp"
#include "src/serving/audio/audio_buffer.hpp"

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
  assert(segments[0].member_double("end") == 1.5);
  assert(segments[1].member_double("start") == 0.5);
  assert(segments[1].member_str("speaker") == "speaker-1");
  const auto& words = body.find("words")->items();
  assert(words[0].member_str("word") == "Hello");
  assert(!words[0].contains("text"));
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

void Reject(const TranscriptionResult& result) {
  auto body = Value::object();
  body["text"] = "unchanged";
  const auto original = body.dump();
  std::string error;
  assert(!AppendTranscriptionTimestamps(result, &body, &error));
  assert(!error.empty());
  assert(body.dump() == original);
}

void TestInvalidProviderResults() {
  auto result = TimedResult();
  result.segments[0].start = -0.1;
  Reject(result);
  result = TimedResult();
  result.words[0].end = std::numeric_limits<double>::infinity();
  Reject(result);
  result = TimedResult();
  result.segments[0].start = std::numeric_limits<double>::quiet_NaN();
  Reject(result);
  result = TimedResult();
  result.words[0].end = 2.1;
  Reject(result);
  result = TimedResult();
  result.words[0].start = 1.0;
  Reject(result);
  result = TimedResult();
  result.sample_rate = 0;
  Reject(result);
  result = TimedResult();
  result.segment_timestamp_source.reset();
  Reject(result);
  result = TimedResult();
  result.word_timestamp_source = static_cast<Source>(100);
  Reject(result);
  result = TimedResult();
  result.words[0].speaker = "";
  Reject(result);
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
  std::size_t MaximumNewTokens() const override { return 65536; }
  std::uint64_t MaximumAudioSeconds() const override { return 3600; }
  std::string BackendName() const override { return "nemo-sdk-vulkan"; }
};

void TestProviderCapabilities() {
  const DefaultRunner legacy;
  const LongRecordingRunner long_recording;
  assert(legacy.MaximumNewTokens() == 512);
  assert(legacy.MaximumAudioSeconds() == 1800);
  assert(legacy.BackendName() == "native-hip");
  assert(legacy.InputSampleRate() == 16000);
  const gufo::ext::AsrRunner& provider = long_recording;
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

std::string SseRequestBody() {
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
  return "--asr-result-test\r\nContent-Disposition: form-data; "
         "name=\"stream\"\r\n\r\ntrue\r\n"
         "--asr-result-test\r\nContent-Disposition: form-data; name=\"file\"; "
         "filename=\"audio.wav\"\r\n"
         "Content-Type: audio/wav\r\n\r\n" +
         wav + "\r\n--asr-result-test--\r\n";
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
           result->words[0].end = 3.0;
         return true;
       }});
  assert(service.ready());
  const gufo::server::HttpRequest request{
      .method = "POST",
      .path = "/v1/audio/transcriptions",
      .query = {},
      .body = SseRequestBody(),
      .headers = {
          {"Content-Type", "multipart/form-data; boundary=asr-result-test"}}};
  auto response = gufo::server::HandleAudioAsrApiRequest(request, service);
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
  if (mode == SseMode::kInvalidBounds || mode == SseMode::kChangedPrefix) {
    assert(terminal.member_str("type") == "error");
    assert(response.stream_log->error_event_sent);
    assert(terminal.member_str("code") == (mode == SseMode::kInvalidBounds
                                               ? "invalid_transcription_result"
                                               : "transcription_failed"));
    return;
  }
  assert(terminal.member_str("type") == "transcript.text.done");
  assert(terminal.member_str("text") == "Hello Yes");
  assert(terminal.member_str("raw_model_text") == "<spk:0> Hello <spk:1> Yes");
  assert(terminal.member_double("duration") == 2.0);
  const auto& segments = terminal.find("segments")->items();
  assert(segments[0].member_double("end") > segments[1].member_double("start"));
  assert(terminal.find("words")->items().size() == 3);
  const auto& point = terminal.find("words")->items().back();
  assert(point.member_double("start") == point.member_double("end"));
  assert(terminal.find("inference_provenance")->member_str("source") ==
         "mock-executed-ops");
  const auto* streaming = terminal.find("streaming_capabilities");
  assert(streaming->find("generated_text")->as_bool());
  assert(!streaming->find("incremental_audio")->as_bool());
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
  TestIncompleteAlignment();
  TestProviderCapabilities();
  TestExecutionProvenance();
  for (const auto mode :
       {SseMode::kComplete, SseMode::kPartial, SseMode::kInvalidBounds,
        SseMode::kChangedPrefix, SseMode::kDisconnect})
    TestSseResult(mode);
}
