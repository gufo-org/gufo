#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <gufo/ext/asr.hpp>
#include <gufo/ext/registry.hpp>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

#include "gufo/ext/generated/transcribe_fixture_constants.hpp"

// A model named `fixture-<behavior>`. Its transcript repeats what the command
// asked for, and its times are fixed. `plain-<behavior>` is the same model
// from a provider that takes no projector.

namespace {

using namespace gufo::ext;

std::string Describe(const std::optional<std::string>& language,
                     std::string_view context, std::size_t tokens) {
  return "language=" + language.value_or("<none>") +
         " context=" + std::string(context) +
         " tokens=" + std::to_string(tokens);
}

/// Works until the command is interrupted.
bool WaitForInterrupt(const CancellationCheck& cancelled, std::string* error) {
  std::cerr << "fixture: waiting\n" << std::flush;
  while (!cancelled())
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  *error = "fixture cancelled";
  return false;
}

class Live final : public LiveTranscription {
public:
  Live(std::string behavior, LiveTranscriptionOptions options)
      : behavior_(std::move(behavior)), options_(std::move(options)) {}

  bool Push(std::span<const float> samples, const Text& on_text,
            std::string* error) override {
    samples_ += samples.size();
    if (behavior_ == "live-wait" && pieces_ == 1)
      return WaitForInterrupt(options_.is_cancelled, error);
    if (behavior_ == "live-interrupted" && pieces_ == 1) {
      // Ctrl-C while the model says something.
      (void)std::raise(SIGINT);
      *error = "fixture stopped";
      return Say("late", on_text);
    }
    if (behavior_ == "live-failing" && pieces_ == 1) {
      *error = "fixture push failed";
      return false;
    }
    return Say(pieces_++ % 40 == 0 ? "[" + std::to_string(samples.size()) + "]"
                                   : std::string{},
               on_text);
  }
  bool Finish(const Text& on_text, std::string* error) override {
    if (behavior_ == "live-unfinished") {
      *error = "fixture finish failed";
      return false;
    }
    return Say(" rate=" + std::to_string(options_.rate) +
                   " samples=" + std::to_string(samples_) +
                   " pieces=" + std::to_string(pieces_) + " " +
                   Describe(options_.language, options_.context,
                            options_.max_new_tokens),
               on_text);
  }
  const std::string& text() const override { return text_; }

private:
  bool Say(const std::string& piece, const Text& on_text) {
    text_ += piece;
    return piece.empty() || on_text(piece);
  }

  std::string behavior_;
  LiveTranscriptionOptions options_;
  std::string text_;
  std::size_t samples_ = 0;
  std::size_t pieces_ = 0;
};

class Runner final : public AsrRunner {
public:
  Runner(std::string behavior, std::string loaded)
      : behavior_(std::move(behavior)), loaded_(std::move(loaded)) {}
  Runner(const Runner&) = delete;
  Runner& operator=(const Runner&) = delete;
  ~Runner() override { std::cerr << "fixture: freed\n"; }

  bool Transcribe(const TranscriptionRequest& request,
                  const CancellationCheck& cancelled,
                  TranscriptionResult* result, std::string* error) override {
    ++runs_;
    if (behavior_ == "failing" || (behavior_ == "failing-later" && runs_ > 1)) {
      *error = "fixture run " + std::to_string(runs_) + " failed";
      return false;
    }
    if (behavior_ == "wait")
      return WaitForInterrupt(cancelled, error);
    *result = {};
    result->language = "English";
    result->text =
        loaded_ + " bytes=" + std::to_string(request.wav.size()) + " " +
        Describe(request.language, request.context, request.max_new_tokens);
    if (behavior_ == "changing")
      result->text += " run=" + std::to_string(runs_);
    if (behavior_ == "raw")
      result->text += " \"quoted\"\\\n\t\x01\x7f caff\xc3\xa8 \xff\xfe end";
    result->decoded = "internal";
    result->generated_ids = {1, 2, 3};
    result->audio_samples = 160000;
    result->mel_frames = 1000;
    result->audio_tokens = 125;
    result->prompt_tokens = 140;
    result->chunks = 2;
    const auto run = static_cast<double>(runs_);
    result->timings = {.decode_audio_ms = 0.1,
                       .feature_extraction_ms = 1e-7,
                       .audio_encoder_ms = 12345678.875,
                       .text_decoder_ms = 1.0 / 3.0,
                       .total_ms = 100.0 * run};
    if (behavior_ == "timed" || behavior_ == "mistimed") {
      using Source = TranscriptionTimestampSource;
      result->sample_rate = 16000;
      result->generated_token_count = 37;
      result->segments = {
          {0.0, 1.5, "one", "speaker-0"},
          {0.5, behavior_ == "timed" ? 10.25 : 40.0, "two", std::nullopt}};
      result->words = {{0.1, 0.6, "one", "speaker-0"}};
      result->segment_timestamp_source = Source::kNative;
      result->word_timestamp_source = Source::kForcedAlignment;
      result->report_raw_model_text = true;
      result->incomplete = true;
      result->unaligned_words = 2;
      result->alignment_status = "partial";
      result->inference_provenance = TranscriptionInferenceProvenance{
          .source = "fixture", .audio_encoder = {.backend = "none"}};
    }
    return true;
  }
  std::size_t DefaultNewTokens() const override { return 300; }
  std::string BackendName() const override { return "fixture-backend"; }
  std::uint64_t MaximumAudioSeconds() const override {
    return behavior_ == "live-short" ? 1 : 1800;
  }
  bool SupportsLiveTranscription() const override {
    return behavior_.starts_with("live");
  }
  using AsrRunner::CreateLiveTranscription;
  std::unique_ptr<LiveTranscription> CreateLiveTranscription(
      const LiveTranscriptionOptions& options, std::string* error) override {
    if (behavior_ == "live-refused") {
      *error = "fixture has no stream";
      return nullptr;
    }
    return std::make_unique<Live>(behavior_, options);
  }

private:
  std::string behavior_;
  std::string loaded_;
  std::size_t runs_ = 0;
};

/// The behavior a model path names after `prefix`, or nothing.
std::optional<std::string> Behavior(std::string_view path,
                                    std::string_view prefix) {
  const auto name = path.substr(path.find_last_of("/\\") + 1);
  if (!name.starts_with(prefix))
    return std::nullopt;
  return std::string(name.substr(prefix.size()));
}

std::unique_ptr<AsrRunner> Create(const std::string& behavior,
                                  std::string loaded, std::string* error) {
  std::cerr << "fixture: loading\n";
  if (behavior == "broken") {
    *error = "fixture cannot load";
    return nullptr;
  }
  return std::make_unique<Runner>(behavior, std::move(loaded));
}

}  // namespace

void transcribe_fixture_provider_register(Registry& registry) {
  registry.AddProvider(
      generated::extension_transcribe_fixture::kProvider_transcribe_fixture);
  registry.AddAsrProvider({
      .id = "transcribe-fixture",
      .probe =
          +[](std::string_view root) {
            return Behavior(root, "fixture-").has_value();
          },
      .create_with_options =
          +[](const AsrRunnerOptions& options, std::string* error) {
            return Create(
                *Behavior(options.model_root, "fixture-"),
                "capacity=" + std::to_string(options.maximum_context_tokens) +
                    " mmproj=" + options.projector_path + " options=" +
                    std::to_string(options.provider_options.size()),
                error);
          },
  });
  registry.AddAsrProvider({
      .id = "transcribe-fixture-plain",
      .probe =
          +[](std::string_view root) {
            return Behavior(root, "plain-").has_value();
          },
      .create =
          +[](const std::string& root, std::size_t capacity,
              std::string* error) {
            return Create(*Behavior(root, "plain-"),
                          "capacity=" + std::to_string(capacity), error);
          },
  });
}
