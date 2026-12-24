#include "src/cli/transcribe/transcribe.hpp"

#include <cstdint>
#include <gufo/ext/asr.hpp>
#include <gufo/ext/registry.hpp>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>

#include "src/formats/json/cpp/json.hpp"

namespace {

bool created = false;
bool transcribed = false;
bool live_opened = false;
std::size_t requested_tokens = 0;
enum class Mode { kLegacy, kTimed, kInvalidTime, kLiveOneSecond };
Mode mode = Mode::kLegacy;
const std::string raw_model_text =
    "<spk0>Héllo \"quoted\"\n<spk1>ASR transcript<end>";

class FakeAsr final : public gufo::ext::AsrRunner {
public:
  bool Transcribe(const gufo::ext::TranscriptionRequest& request,
                  const gufo::ext::CancellationCheck&,
                  gufo::ext::TranscriptionResult* result,
                  std::string*) override {
    transcribed = !request.wav.empty();
    requested_tokens = request.max_new_tokens;
    *result = {};
    result->text = "registered ASR transcript";
    result->generated_ids = {11, 12, 13};
    // As Qwen3-ASR's decoder output: internal, so not reported by default.
    result->decoded = "language English<asr_text>registered ASR transcript";
    if (mode != Mode::kLegacy) {
      result->decoded = raw_model_text;
      result->report_raw_model_text = true;
      using Source = gufo::ext::TranscriptionTimestampSource;
      result->audio_samples = 32000;
      result->generated_ids.clear();
      result->generated_token_count = 37;
      result->segments = {{0.0, 1.5, "registered", "speaker-0"},
                          {0.5, 2.0, "ASR transcript", "speaker-1"}};
      result->words = {{0.1, 0.6, "registered", "speaker-0"}};
      result->segment_timestamp_source = Source::kNative;
      result->word_timestamp_source = Source::kForcedAlignment;
      result->incomplete = true;
      result->unaligned_words = 2;
      result->alignment_status = "partial";
      result->timestamp_failure_reason = "mock unaligned words";
      result->inference_provenance =
          gufo::ext::TranscriptionInferenceProvenance{
              .source = "mock-scheduled-ops-v1",
              .audio_encoder = {.backend = "vulkan",
                                .device_type = "gpu",
                                .device_name = "mock GPU",
                                .execution_verified = true,
                                .cpu_fallback = false},
              .text_decoder = {},
          };
      if (mode == Mode::kInvalidTime)
        result->segments[0].end = 4.0;
    }
    return transcribed;
  }
  std::string BackendName() const override {
    return mode == Mode::kLegacy ? "native-hip" : "test-native";
  }
  std::size_t DefaultNewTokens() const override {
    return mode == Mode::kLegacy ? 256 : 300;
  }
  std::uint64_t MaximumAudioSeconds() const override {
    return mode == Mode::kLiveOneSecond ? 1 : 1800;
  }
  bool SupportsLiveTranscription() const override {
    return mode == Mode::kLiveOneSecond;
  }
  using gufo::ext::AsrRunner::CreateLiveTranscription;
  std::unique_ptr<gufo::ext::LiveTranscription> CreateLiveTranscription(
      std::uint32_t, std::string* error) override {
    live_opened = true;
    *error = "test provider has no live stream";
    return nullptr;
  }
};

}  // namespace

// Stand in for generated extension registration, which must happen before
// probing: this provider deliberately has no built-in Qwen provider ID.
void gufo::ext::RegisterBuiltExtensions(gufo::ext::Registry& registry) {
  registry.AddAsrProvider({
      .id = "test-asr",
      .probe = +[](std::string_view root) { return root == "test-model"; },
      .create = +[](const std::string& root, std::size_t capacity,
                    std::string*) -> std::unique_ptr<gufo::ext::AsrRunner> {
        created = root == "test-model" && capacity == 1024;
        return std::make_unique<FakeAsr>();
      },
  });
}

int main(int argc, char** argv) {
  if (argc != 2) {
    return 2;
  }
  // src/cli/cli_host.cpp opens the registry this way before the command line
  // is read; the run probes the providers it registered.
  gufo::ext::Registry registry;
  gufo::ext::RegisterBuiltExtensions(registry);
  std::ostringstream output;
  auto* previous = std::cout.rdbuf(output.rdbuf());
  const int status = gufo::cli::RunTranscribe(
      registry, {.model = "test-model", .audio = argv[1]});
  std::cout.rdbuf(previous);
  if (status != 0 || !created || !transcribed ||
      output.str() != "registered ASR transcript\n") {
    std::cerr
        << "FAIL: transcribe must discover and run its built ASR provider\n";
    return 1;
  }
  const auto json_run = [&](Mode selected) {
    mode = selected;
    output.str("");
    output.clear();
    auto* saved = std::cout.rdbuf(output.rdbuf());
    const int code = gufo::cli::RunTranscribe(
        registry, {.model = "test-model", .audio = argv[1], .format = "json"});
    std::cout.rdbuf(saved);
    return code;
  };
  if (json_run(Mode::kLegacy) != 0 || requested_tokens != 256)
    return 1;
  const auto legacy = gufo::json::parse(output.str());
  if (legacy.member_str("schema") != "gufo.transcription.v1" ||
      legacy.member_str("backend") != "native-hip" ||
      legacy.member_size("generated_tokens") != 3 ||
      !legacy.find("segments")->empty() || legacy.contains("words") ||
      legacy.contains("incomplete") || legacy.contains("raw_model_text"))
    return 1;
  if (json_run(Mode::kTimed) != 0 || requested_tokens != 300) {
    std::cerr << "FAIL: no --max-tokens must take the provider's default\n";
    return 1;
  }
  const auto timed = gufo::json::parse(output.str());
  if (timed.member_str("schema") != "gufo.transcription.v1" ||
      timed.member_str("backend") != "test-native" ||
      timed.member_size("generated_tokens") != 37 ||
      timed.member_str("text") != "registered ASR transcript" ||
      timed.member_str("raw_model_text") != raw_model_text ||
      timed.find("segments")->items().size() != 2 ||
      timed.find("segments")->items()[1].member_double("start") != 0.5 ||
      timed.find("segments")->items()[1].member_size("id") != 1 ||
      timed.find("words")->items()[0].member_str("word") != "registered" ||
      timed.member_str("word_timestamp_source") != "forced_alignment" ||
      !timed.find("incomplete")->as_bool() ||
      timed.member_size("unaligned_words") != 2 ||
      timed.member_str("alignment_status") != "partial" ||
      timed.member_str("timestamp_failure_reason") != "mock unaligned words" ||
      timed.find("inference_provenance")->member_str("source") !=
          "mock-scheduled-ops-v1")
    return 1;
  output.str("");
  output.clear();
  auto* saved = std::cout.rdbuf(output.rdbuf());
  const int text_status = gufo::cli::RunTranscribe(
      registry, {.model = "test-model", .audio = argv[1], .maximum_tokens = 7});
  std::cout.rdbuf(saved);
  if (text_status != 0 || output.str() != "registered ASR transcript\n" ||
      requested_tokens != 7) {
    std::cerr << "FAIL: --max-tokens must override the provider's default\n";
    return 1;
  }
  if (json_run(Mode::kInvalidTime) != 0) {
    std::cerr << "FAIL: an invalid time must not lose the transcript\n";
    return 1;
  }
  const auto dropped = gufo::json::parse(output.str());
  if (dropped.member_str("text") != "registered ASR transcript" ||
      !dropped.find("segments")->empty() || dropped.contains("words") ||
      !dropped.find("incomplete")->as_bool() ||
      dropped.member_str("timestamp_failure_reason") !=
          "timestamps dropped: segment 0 ends at 4 s, after the 2 s of audio; "
          "mock unaligned words")
    return 1;
  // --live decodes the file itself: the provider's duration limit applies.
  mode = Mode::kLiveOneSecond;
  output.str("");
  output.clear();
  auto* saved_error = std::cerr.rdbuf(output.rdbuf());
  const int live_status = gufo::cli::RunTranscribe(
      registry, {.model = "test-model", .audio = argv[1], .live = true});
  std::cerr.rdbuf(saved_error);
  if (live_status != 1 || live_opened ||
      output.str().find("audio must be at most 1 seconds") ==
          std::string::npos) {
    std::cerr << "FAIL: --live must apply the provider's duration limit\n";
    return 1;
  }
  return 0;
}
