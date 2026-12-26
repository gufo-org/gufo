#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <gufo/ext/asr.hpp>
#include <gufo/ext/registry.hpp>
#include <iostream>
#include <iterator>
#include <memory>
#include <string>
#include <string_view>

#include "src/formats/json/cpp/json.hpp"
#include "src/serving/program/model/cpp/cli_host.hpp"
#include "src/serving/program/model/cpp/transcribe_host.hpp"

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

namespace {

using gufo::cli::kTranscribeHost;

GufoCliBytes Bytes(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

std::string Text(GufoCliBytes bytes) {
  return {reinterpret_cast<const char*>(bytes.data), bytes.len};
}

void Keep(void* context, GufoCliBytes text) {
  *static_cast<std::string*>(context) = Text(text);
}

/// Keeps the text or the failure of a call in `kept`.
GufoCliOut Out(std::string* kept) {
  return {.out = kept,
          .failed = [](void* context, std::int32_t,
                       GufoCliBytes message) { Keep(context, message); },
          .text = Keep};
}

void Check(bool ok, const char* what) {
  if (!ok) {
    std::cerr << "FAIL: " << what << '\n';
    std::exit(1);
  }
}

/// The transcript and facts of one command with the model in `selected` mode.
struct Heard {
  std::string text;
  std::string backend;
  std::size_t generated_tokens = 0;
  gufo::json::Value facts;
};

struct Transcriber {
  GufoCliRegistry registry;
  GufoCliTranscriber* handle = nullptr;
  GufoCliTranscribeModel model{};
  std::string error;

  explicit Transcriber(Mode selected) {
    mode = selected;
    // src/serving/program/model/cpp/cli_host.cpp opens the registry this way
    // before the command line is read; the run probes the providers it
    // registered.
    gufo::ext::RegisterBuiltExtensions(registry.registry);
    handle = kTranscribeHost.create(&registry, nullptr, 0, Out(&error));
    Check(handle != nullptr, "no provider options are valid ones");
    GufoCliTranscribeProvider provider{};
    Check(kTranscribeHost.probe(handle, Bytes("test-model"), &provider) &&
              provider.opens && !provider.takes_mmproj &&
              kTranscribeHost.load(handle, Bytes("test-model"), {}, 1024,
                                   &model, Out(&error)),
          "transcribe must discover and load its built ASR provider");
  }
  Transcriber(const Transcriber&) = delete;
  Transcriber& operator=(const Transcriber&) = delete;
  ~Transcriber() { kTranscribeHost.free(handle); }

  Heard Run(std::string_view audio) {
    const GufoCliTranscribeOptions options{
        .language = {},
        .context = {},
        .maximum_new_tokens = model.default_new_tokens};
    GufoCliTranscript transcript{};
    Check(kTranscribeHost.run(handle, Bytes(audio), &options, &transcript,
                              Out(&error)),
          "the model must transcribe");
    Heard heard{.text = Text(transcript.text),
                .backend = Text(transcript.backend),
                .generated_tokens = transcript.generated_tokens,
                .facts = {}};
    Check(kTranscribeHost.facts(handle, Out(&error)), "the facts must fit");
    heard.facts = gufo::json::parse(error);
    return heard;
  }
};

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    return 2;
  }
  std::ifstream file(argv[1], std::ios::binary);
  const std::string audio{std::istreambuf_iterator<char>(file), {}};

  const auto legacy = Transcriber(Mode::kLegacy).Run(audio);
  Check(created && transcribed && requested_tokens == 256,
        "the provider's default token budget");
  Check(legacy.text == "registered ASR transcript" &&
            legacy.backend == "native-hip" && legacy.generated_tokens == 3 &&
            legacy.facts.find("segments")->empty() &&
            !legacy.facts.contains("words") &&
            !legacy.facts.contains("incomplete") &&
            !legacy.facts.contains("raw_model_text"),
        "a text-only provider");

  const auto timed = Transcriber(Mode::kTimed).Run(audio);
  Check(requested_tokens == 300, "another default token budget");
  Check(timed.backend == "test-native" && timed.generated_tokens == 37 &&
            !timed.facts.contains("generated_tokens") &&
            timed.facts.member_str("raw_model_text") == raw_model_text &&
            timed.facts.find("segments")->items().size() == 2 &&
            timed.facts.find("segments")->items()[1].member_double("start") ==
                0.5 &&
            timed.facts.member_str("word_timestamp_source") ==
                "forced_alignment" &&
            timed.facts.find("incomplete")->as_bool() &&
            timed.facts.member_size("unaligned_words") == 2 &&
            timed.facts.find("inference_provenance")->member_str("source") ==
                "mock-scheduled-ops-v1",
        "a provider with timestamps");

  const auto dropped = Transcriber(Mode::kInvalidTime).Run(audio);
  Check(dropped.text == "registered ASR transcript" &&
            dropped.facts.find("segments")->empty() &&
            !dropped.facts.contains("words") &&
            dropped.facts.member_str("timestamp_failure_reason") ==
                "timestamps dropped: segment 0 ends at 4 s, after the 2 s of "
                "audio; mock unaligned words",
        "an invalid time must not lose the transcript");

  // --live decodes the file itself: the provider's duration limit applies.
  Transcriber live(Mode::kLiveOneSecond);
  std::size_t samples = 0;
  std::uint32_t rate = 0;
  Check(live.model.supports_live, "a live provider");
  Check(!kTranscribeHost.live_audio(live.handle, Bytes(audio), &samples, &rate,
                                    Out(&live.error)) &&
            live.error.find("audio must be at most 1 seconds") !=
                std::string::npos &&
            !live_opened,
        "--live must apply the provider's duration limit");
  std::cout << "PASS: the model side of gufo transcribe\n";
  return 0;
}
