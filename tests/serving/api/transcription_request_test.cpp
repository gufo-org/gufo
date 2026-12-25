// Checks replies of /v1/audio/transcriptions with generated forms and
// generated results of the model: the choice of errors, the members of every
// response format, the events of a stream, and clients that leave. The
// outcomes were pinned from the C++ handler that the Rust route replaced.
#include <cstddef>
#include <cstdint>
#include <exception>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/ext/asr.hpp"
#include "src/serving/audio/cpp/asr_service.hpp"
#include "tests/serving/api/pinned_outcomes.hpp"
#include "tests/serving/api/route_answer.hpp"

namespace {

namespace ext = gufo::ext;
namespace server = gufo::server;
using Random = std::mt19937_64;

/// What the model does with the next request.
struct Script {
  enum class End { kResult, kInvalidAudio, kInvalidRequest, kFailed, kThrown };
  ext::TranscriptionResult result;
  std::vector<std::string> progress;
  End end = End::kResult;
};
Script script;

bool Hear(const ext::TranscriptionRequest& request,
          const ext::CancellationCheck& cancelled,
          ext::TranscriptionResult* result, std::string* error) {
  *result = script.result;
  if (request.on_text)
    for (const auto& text : script.progress)
      if (!request.on_text(text)) {
        *error = "stopped";
        return false;
      }
  if (cancelled && cancelled()) {
    *error = "cancelled";
    return false;
  }
  switch (script.end) {
    case Script::End::kResult:
      return true;
    case Script::End::kThrown:
      throw std::runtime_error("the model \"threw\"");
    case Script::End::kInvalidAudio:
      result->invalid_audio = true;
      break;
    case Script::End::kInvalidRequest:
      result->invalid_request = true;
      break;
    case Script::End::kFailed:
      break;
  }
  *error = "the model\nfailed";
  return false;
}

template<class T, std::size_t N>
const T& Any(Random& random, const T (&items)[N]) {
  return items[random() % N];
}

bool OneIn(Random& random, unsigned count) {
  return random() % count == 0;
}

std::string Words(Random& random) {
  static const std::string kWords[] = {"one",
                                       " two",
                                       "",
                                       " \"three\"",
                                       "\n",
                                       " h\xc3\xa9llo",
                                       " \xf0\x9f\x98\x80",
                                       " \xff",
                                       " \xe2\x82",
                                       " \\ \x01",
                                       " 4"};
  std::string text;
  for (std::size_t left = random() % 5; left > 0; --left)
    text += Any(random, kWords);
  return text;
}

template<class Row>
std::vector<Row> Rows(Random& random, bool speakers) {
  static const std::string kSpeakers[] = {"A", "B", "speaker \xc3\xa9", ""};
  std::vector<Row> rows;
  double at = 0;
  for (std::size_t left = random() % 5; left > 0; --left) {
    Row row;
    row.start = at;
    at += static_cast<double>(random() % 400) / 1000.0;
    row.end = OneIn(random, 40) ? -1.0 : at;
    row.text = Words(random);
    if (speakers && !OneIn(random, 6))
      row.speaker = Any(random, kSpeakers);
    rows.push_back(std::move(row));
  }
  return rows;
}

double Milliseconds(Random& random) {
  static const double kScales[] = {0.0, 1e-7, 1e-3, 1.0, 1e4};
  return static_cast<double>(random() % 100000) / 100.0 * Any(random, kScales);
}

Script NextScript(Random& random) {
  using Source = ext::TranscriptionTimestampSource;
  static const Source kSources[] = {Source::kNative, Source::kForcedAlignment,
                                    Source::kChunkBounds};
  static const std::string kLanguages[] = {"English", "", "PORTUGU\xc3\x8aS"};
  static const std::uint32_t kRates[] = {16000, 16000, 24000, 44100, 0};
  Script next;
  auto& result = next.result;
  result.text = Words(random);
  result.decoded = OneIn(random, 3) ? "<raw>" + result.text : "";
  result.report_raw_model_text = OneIn(random, 2);
  result.language = Any(random, kLanguages);
  result.sample_rate = Any(random, kRates);
  result.audio_samples = random() % 60000;
  result.audio_tokens = random() % 100;
  result.chunks = random() % 4;
  result.generated_ids.resize(random() % 5);
  if (OneIn(random, 3))
    result.generated_token_count = random() % 50;
  const bool speakers = OneIn(random, 2);
  if (!OneIn(random, 3)) {
    result.segments = Rows<ext::TranscriptionSegment>(random, speakers);
    if (!OneIn(random, 12))
      result.segment_timestamp_source = Any(random, kSources);
  }
  if (OneIn(random, 2)) {
    result.words = Rows<ext::TranscriptionWord>(random, speakers);
    if (!OneIn(random, 12))
      result.word_timestamp_source = Any(random, kSources);
  }
  result.incomplete = OneIn(random, 8);
  if (OneIn(random, 6)) {
    result.alignment_status = "partial";
    result.unaligned_words = random() % 3;
  }
  if (OneIn(random, 8))
    result.timestamp_failure_reason = "no \"times\"";
  if (OneIn(random, 6))
    result.inference_provenance = ext::TranscriptionInferenceProvenance{
        .source = "test",
        .audio_encoder = {.backend = "hip", .device_name = "a device"},
        .text_decoder = {.backend = "hip", .execution_verified = true}};
  result.timings.feature_extraction_ms = Milliseconds(random);
  result.timings.audio_encoder_ms = Milliseconds(random);
  result.timings.text_decoder_ms = Milliseconds(random);
  if (OneIn(random, 5))
    next.end = static_cast<Script::End>(1 + random() % 4);
  // Text so far, which sometimes is not a start of the transcript.
  std::size_t length = 0;
  for (std::size_t left = random() % 4; left > 0; --left) {
    length += random() % (result.text.size() - length + 1);
    next.progress.push_back(result.text.substr(0, length));
  }
  if (OneIn(random, 12))
    next.progress.emplace_back("something else");
  return next;
}

using Fields = std::vector<std::pair<std::string, std::string>>;

Fields NextForm(Random& random, const std::string& audio) {
  static const std::string kModels[] = {"asr-test", "asr-test", "asr-alias",
                                        "asr-test", "other",    ""};
  static const std::string kFormats[] = {
      "json", "text",          "verbose_json",  "verbose_json",
      "srt",  "diarized_json", "diarized_json", "verbose_json"};
  static const std::string kZeros[] = {
      "0",   "0.0", "-0",    ".0", "0.", "0e9", "0e999",  "+0",
      "1",   "0.2", "",      " 0", "0 ", "nan", "inf",    "1e-400",
      "0x0", "0e",  "1e999", "-",  ".",  "0e+", "-0.0e-1"};
  static const std::string kTokens[] = {"1",
                                        "512",
                                        "513",
                                        "0",
                                        "-1",
                                        "+1",
                                        "007",
                                        "1 ",
                                        "",
                                        "1.0",
                                        "9a",
                                        "256",
                                        "18446744073709551617"};
  static const std::string kGranularities[] = {"segment", "word", "segment",
                                               "word",    "",     "words"};
  static const std::string kStreams[] = {"true", "false", "true", "1", ""};
  Fields form;
  const auto add = [&](std::string name, const auto& values, unsigned one_in) {
    if (OneIn(random, one_in))
      form.emplace_back(std::move(name), Any(random, values));
  };
  if (!OneIn(random, 30))
    form.emplace_back("file", OneIn(random, 30)   ? ""
                              : OneIn(random, 30) ? "no audio"
                                                  : audio);
  add("model", kModels, 3);
  if (!OneIn(random, 4))
    form.emplace_back("response_format", Any(random, kFormats));
  add("temperature", kZeros, 6);
  add("max_tokens", kTokens, 8);
  add("timestamp_granularities[]", kGranularities, 6);
  add("timestamp_granularities[]", kGranularities, 8);
  add("stream", kStreams, 2);
  add("language", kModels, 6);
  if (OneIn(random, 6))
    form.emplace_back("prompt", std::string(OneIn(random, 4) ? 16385 : 7, 'p'));
  if (OneIn(random, 40))
    form.emplace_back("include[]", "logprobs");
  if (OneIn(random, 20))
    form.emplace_back("unknown", "x");
  if (OneIn(random, 30) && !form.empty())
    form.push_back(form[random() % form.size()]);
  gufo::test::Shuffle(form, random);
  return form;
}

/// `outcome` without the measured time of decoding the audio.
std::string WithoutClock(std::string value) {
  constexpr std::string_view kStart = "decode_audio;dur=";
  if (value.starts_with(kStart))
    value.erase(kStart.size(), value.find(',') - kStart.size());
  return value;
}

std::string Outcome(const server::HttpRequest& request,
                    server::AsrService& service, std::size_t events) {
  std::string out;
  try {
    auto response = gufo::test::HandleAudioAsrApiRequest(request, service);
    out = gufo::test::StatusOutcome(response);
    for (const auto& [name, value] : response.headers)
      out += '\n' + name + ": " + WithoutClock(value);
    out += '\n' + response.body + '\n' + response.log_details;
    if (response.streaming_body) {
      std::size_t left = events;
      try {
        response.streaming_body([&](std::string_view piece) {
          out += piece;
          return left == 0 || --left > 0;
        });
      } catch (const std::exception& failure) {
        out += std::string("raised in the stream: ") + failure.what();
      }
      out += response.stream_log->details + '|' +
             response.stream_log->error_code + '|' +
             (response.stream_log->error_event_sent ? "sent" : "");
    }
  } catch (const std::exception& failure) {
    out = std::string("raised: ") + failure.what();
  }
  return out;
}

std::string SilentWav() {
  std::string wav("RIFF\x64\x01\0\0WAVEfmt \x10\0\0\0\1\0\1\0", 24);
  wav += std::string("\x80\x3e\0\0\0\x7d\0\0\2\0\x10\0data\x40\x01\0\0", 20);
  return wav + std::string(320, '\0');
}

#include "tests/serving/api/transcription_request_expected.inc"

}  // namespace

int main(int argc, char** argv) {
  gufo::test::PinnedOutcomes pinned(argc, argv, kEdgeOutcomes, kClasses,
                                    kGeneratedDigest);
  server::AsrService service({.model_root = {},
                              .projector_path = {},
                              .provider_options = {},
                              .validate_model = false,
                              .model_id = "asr-test",
                              .model_aliases = {"asr-alias"},
                              .runner = Hear,
                              .live = {},
                              .voice = {}});
  const std::string audio = SilentWav();
  for (const std::string method : {"GET", "POST"}) {
    server::HttpRequest request;
    request.method = method;
    request.path = "/v1/audio/transcriptions";
    request.body = "{}";
    request.headers = {{"Content-Type", "application/json"}};
    pinned.Edge(method, Outcome(request, service, 0));
  }
  Random random(2441);
  for (int round = 0; round < 6000; ++round) {
    script = NextScript(random);
    std::string body;
    std::string fields;
    for (const auto& [field, value] : NextForm(random, audio)) {
      body += "--B\r\nContent-Disposition: form-data; name=\"" + field + "\"" +
              (field == "file" ? "; filename=\"a.wav\"" : "") + "\r\n\r\n" +
              value + "\r\n";
      fields += field + '=' + (value.size() > 40 ? "(long)" : value) + ' ';
    }
    server::HttpRequest request;
    request.method = "POST";
    request.path = "/v1/audio/transcriptions";
    request.body = body + "--B--\r\n";
    request.headers = {{"Content-Type", "multipart/form-data; boundary=B"}};
    // Some clients leave: before the audio is read, or after some events.
    const bool left = OneIn(random, 25);
    request.is_cancelled = [left] { return left; };
    const std::size_t events = OneIn(random, 5) ? 1 + random() % 4 : 0;
    pinned.Generated("", Outcome(request, service, events) + "\n" + fields);
  }
  return pinned.Finish();
}
