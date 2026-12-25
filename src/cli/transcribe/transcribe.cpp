#include "src/cli/transcribe/transcribe.hpp"

#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gufo/ext/asr.hpp"
#include "gufo/ext/options.hpp"
#include "gufo/ext/registry.hpp"
#include "src/cli/cli_host.hpp"
#include "src/formats/json/cpp/json.hpp"
#include "src/serving/api/audio_asr_result.hpp"
#include "src/serving/audio/cpp/audio_buffer.hpp"

struct GufoCliTranscriber {
  gufo::ext::ParsedOptions options;
  std::unique_ptr<gufo::ext::AsrRunner> runner;
  std::string backend;
  gufo::ext::TranscriptionResult result;
  // A live transcription: its audio, and the stream that hears it.
  std::vector<float> pcm;
  std::uint32_t rate = 0;
  std::unique_ptr<gufo::ext::LiveTranscription> live;
};

namespace gufo::cli {
namespace {

using Result = GufoCliTranscribeTextFn;

volatile std::sig_atomic_t g_cancel_requested = 0;  // NOLINT

void HandleInterrupt(int) {
  g_cancel_requested = 1;
}

bool Cancelled() {
  return g_cancel_requested != 0;
}

GufoCliBytes Bytes(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

/// Ends a call: gives `result` the text, after what the model printed.
void Give(void* context, Result result, std::string_view text) {
  FlushOutput();
  result(context, Bytes(text));
}

bool End(bool ok, const std::string& error, void* context, Result result) {
  Give(context, result, ok ? std::string_view{} : error);
  return ok;
}

std::optional<std::string> LanguageOf(const GufoCliTranscribeOptions& options) {
  if (options.language.len == 0)
    return std::nullopt;
  return Native(options.language);
}

std::span<const std::byte> FileOf(GufoCliBytes file) {
  return std::as_bytes(std::span(file.data, file.len));
}

GufoCliTranscriber* Create(GufoCliRegistry* registry,
                           const GufoCliBytes* options,
                           std::size_t option_count, void* context,
                           Result result) noexcept {
  const auto tokens = Strings(options, option_count);
  try {
    auto transcriber = std::make_unique<GufoCliTranscriber>();
    transcriber->options = ext::ParseOptions(
        registry->registry, "transcribe",
        std::vector<std::string_view>(tokens.begin(), tokens.end()));
    return transcriber.release();
  } catch (const std::invalid_argument& error) {
    Give(context, result, error.what());
    return nullptr;
  }
}

std::int32_t Load(GufoCliTranscriber* transcriber, GufoCliBytes model,
                  GufoCliBytes mmproj, std::uint64_t capacity,
                  GufoCliTranscribeModel* loaded, void* context,
                  Result result) noexcept {
  const auto fail = [&](std::int32_t code, std::string_view message) {
    Give(context, result, message);
    return code;
  };
  const std::string root = PathOf(model).string();
  const std::string projector = PathOf(mmproj).string();
  const ext::AsrProvider* provider = ext::ProbeAsrProvider(root);
  if (!provider)
    provider = ext::FindAsrProvider("qwen3-asr");
  if (!provider || (!provider->create && !provider->create_with_options))
    return fail(1, "Error loading ASR: provider not available");
  if (!projector.empty() && !provider->create_with_options)
    return fail(2, "Error: this model does not take --mmproj");

  std::string error;
  const auto begin = std::chrono::steady_clock::now();
  transcriber->runner =
      provider->create_with_options
          ? provider->create_with_options(
                {.model_root = root,
                 .maximum_context_tokens = capacity,
                 .projector_path = projector,
                 .provider_options = std::move(transcriber->options)},
                &error)
          : provider->create(root, capacity, &error);
  const auto end = std::chrono::steady_clock::now();
  if (!transcriber->runner)
    return fail(1, "Error loading ASR model: " + error);
  *loaded = {
      .default_new_tokens = transcriber->runner->DefaultNewTokens(),
      .supports_live = transcriber->runner->SupportsLiveTranscription(),
      .load_ms = std::chrono::duration<double, std::milli>(end - begin).count(),
  };
  return fail(0, {});
}

bool Run(GufoCliTranscriber* transcriber, GufoCliBytes file,
         const GufoCliTranscribeOptions* options, GufoCliTranscript* transcript,
         void* context, Result result) noexcept {
  const ext::TranscriptionRequest request{
      .wav = FileOf(file),
      .context = Native(options->context),
      .language = LanguageOf(*options),
      .max_new_tokens = options->maximum_new_tokens,
  };
  std::string error;
  auto& heard = transcriber->result;
  const bool ok =
      transcriber->runner->Transcribe(request, Cancelled, &heard, &error);
  if (ok) {
    transcriber->backend = transcriber->runner->BackendName();
    const auto& timings = heard.timings;
    *transcript = {
        .backend = Bytes(transcriber->backend),
        .language = Bytes(heard.language),
        .text = Bytes(heard.text),
        .audio_samples = heard.audio_samples,
        .sample_rate = heard.sample_rate,
        .mel_frames = heard.mel_frames,
        .audio_tokens = heard.audio_tokens,
        .prompt_tokens = heard.prompt_tokens,
        .generated_tokens =
            heard.generated_token_count.value_or(heard.generated_ids.size()),
        .chunks = heard.chunks,
        .decode_audio_ms = timings.decode_audio_ms,
        .feature_extraction_ms = timings.feature_extraction_ms,
        .audio_encoder_ms = timings.audio_encoder_ms,
        .text_decoder_ms = timings.text_decoder_ms,
        .total_ms = timings.total_ms,
    };
  }
  return End(ok, error, context, result);
}

bool Facts(GufoCliTranscriber* transcriber, void* context,
           Result result) noexcept {
  // The transcript reports this count already.
  transcriber->result.generated_token_count.reset();
  auto facts = json::Value::object();
  std::string error;
  const bool ok = server::AppendTranscriptionTimestamps(transcriber->result,
                                                        &facts, &error);
  Give(context, result, ok ? facts.dump() : error);
  return ok;
}

bool LiveAudio(GufoCliTranscriber* transcriber, GufoCliBytes file,
               std::size_t* samples, std::uint32_t* rate, void* context,
               Result result) noexcept {
  std::string error;
  server::AudioBuffer decoded;
  if (!server::DecodeTranscriptionAudio(
          FileOf(file), {}, &decoded, &error,
          transcriber->runner->MaximumAudioSeconds()))
    return End(false, error, context, result);
  transcriber->rate = decoded.sample_rate;
  transcriber->pcm = server::ResampleMono(decoded, decoded.sample_rate);
  *samples = transcriber->pcm.size();
  *rate = transcriber->rate;
  return End(true, error, context, result);
}

bool LiveOpen(GufoCliTranscriber* transcriber,
              const GufoCliTranscribeOptions* options, void* context,
              Result result) noexcept {
  std::string error;
  transcriber->live = transcriber->runner->CreateLiveTranscription(
      ext::LiveTranscriptionOptions{
          .rate = transcriber->rate,
          .language = LanguageOf(*options),
          .context = Native(options->context),
          .max_new_tokens = options->maximum_new_tokens,
          .is_cancelled = Cancelled,
      },
      &error);
  return End(transcriber->live != nullptr, error, context, result);
}

ext::LiveTranscription::Text Listener(void* context, Result on_text) {
  return [context, on_text](std::string_view piece) {
    Give(context, on_text, piece);
    return !Cancelled();
  };
}

bool LivePush(GufoCliTranscriber* transcriber, std::size_t begin,
              std::size_t count, void* context, Result on_text,
              Result result) noexcept {
  std::string error;
  const bool ok = transcriber->live->Push(
      std::span<const float>(transcriber->pcm).subspan(begin, count),
      Listener(context, on_text), &error);
  return End(ok, error, context, result);
}

bool LiveFinish(GufoCliTranscriber* transcriber, void* context, Result on_text,
                Result result) noexcept {
  std::string error;
  const bool ok = transcriber->live->Finish(Listener(context, on_text), &error);
  return End(ok, error, context, result);
}

GufoCliBytes LiveText(GufoCliTranscriber* transcriber) noexcept {
  return Bytes(transcriber->live->text());
}

void Free(GufoCliTranscriber* transcriber) noexcept {
  delete transcriber;
  FlushOutput();
}

void CatchInterrupt(bool on) noexcept {
  static void (*previous)(int) = SIG_DFL;
  if (on) {
    g_cancel_requested = 0;
    previous = std::signal(SIGINT, HandleInterrupt);
  } else {
    (void)std::signal(SIGINT, previous);
  }
}

bool Interrupted() noexcept {
  return Cancelled();
}

void NativePath(GufoCliBytes path, void* context, Result result) noexcept {
  Give(context, result, PathOf(path).string());
}

}  // namespace

// A model's exception escapes as it escaped the command before: noexcept
// turns it into std::terminate.
const GufoCliTranscribeHost kTranscribeHost = {
    .create = Create,
    .load = Load,
    .run = Run,
    .facts = Facts,
    .live_audio = LiveAudio,
    .live_open = LiveOpen,
    .live_push = LivePush,
    .live_finish = LiveFinish,
    .live_text = LiveText,
    .free = Free,
    .catch_interrupt = CatchInterrupt,
    .interrupted = Interrupted,
    .native = NativePath,
};

}  // namespace gufo::cli
