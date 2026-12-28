#include "src/serving/program/model/cpp/transcribe_host.hpp"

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
#include "src/formats/json/cpp/json.hpp"
#include "src/runtime/diagnostics/kfd_refusal.hpp"
#include "src/serving/api/audio_asr_result.hpp"
#include "src/serving/audio/cpp/audio_buffer.hpp"
#include "src/serving/program/model/cpp/cli_host.hpp"
#include "src/serving/program/model/cpp/interrupt.hpp"

struct GufoCliTranscriber {
  // The selected provider, which the registry holds.
  const gufo::ext::AsrProvider* provider = nullptr;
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

GufoCliBytes Bytes(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

/// Ends a call of the model.
bool End(bool ok, const GufoCliOut& out, const std::string& error) {
  FlushOutput();
  return ok || Fail(out, 1, error);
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
                           std::size_t option_count, GufoCliOut out) noexcept {
  const auto tokens = Strings(options, option_count);
  try {
    auto transcriber = std::make_unique<GufoCliTranscriber>();
    transcriber->options = ext::ParseOptions(
        registry->registry, "transcribe",
        std::vector<std::string_view>(tokens.begin(), tokens.end()));
    return transcriber.release();
  } catch (const std::invalid_argument& error) {
    Fail(out, 2, error.what());
    return nullptr;
  }
}

bool Select(GufoCliTranscriber* transcriber, const ext::AsrProvider* provider,
            GufoCliTranscribeProvider* selected) {
  FlushOutput();
  transcriber->provider = provider;
  if (provider == nullptr)
    return false;
  *selected = {
      .opens = provider->create != nullptr ||
               provider->create_with_options != nullptr,
      .takes_mmproj = provider->create_with_options != nullptr,
  };
  return true;
}

bool Probe(GufoCliTranscriber* transcriber, GufoCliBytes model,
           GufoCliTranscribeProvider* selected) noexcept {
  return Select(transcriber, ext::ProbeAsrProvider(Native(model)), selected);
}

bool Find(GufoCliTranscriber* transcriber, GufoCliBytes id,
          GufoCliTranscribeProvider* selected) noexcept {
  return Select(transcriber, ext::FindAsrProvider(View(id)), selected);
}

bool Load(GufoCliTranscriber* transcriber, GufoCliBytes model,
          GufoCliBytes mmproj, std::uint64_t capacity,
          GufoCliTranscribeModel* loaded, GufoCliOut out) noexcept {
  const auto& provider = *transcriber->provider;
  const std::string root = Native(model);
  std::string error;
  diagnostics::LogKfdMapRefusal();
  transcriber->runner =
      provider.create_with_options
          ? provider.create_with_options(
                {.model_root = root,
                 .maximum_context_tokens = capacity,
                 .projector_path = Native(mmproj),
                 .provider_options = std::move(transcriber->options)},
                &error)
          : provider.create(root, capacity, &error);
  if (!transcriber->runner)
    return Fail(out, 1, error);
  *loaded = {
      .default_new_tokens = transcriber->runner->DefaultNewTokens(),
      .supports_live = transcriber->runner->SupportsLiveTranscription(),
  };
  FlushOutput();
  return true;
}

bool Run(GufoCliTranscriber* transcriber, GufoCliBytes file,
         const GufoCliTranscribeOptions* options, GufoCliTranscript* transcript,
         GufoCliOut out) noexcept {
  const ext::TranscriptionRequest request{
      .wav = FileOf(file),
      .context = Native(options->context),
      .language = LanguageOf(*options),
      .max_new_tokens = options->maximum_new_tokens,
  };
  std::string error;
  auto& heard = transcriber->result;
  const bool ok =
      transcriber->runner->Transcribe(request, Interrupted, &heard, &error);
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
  return End(ok, out, error);
}

bool Facts(GufoCliTranscriber* transcriber, GufoCliOut out) noexcept {
  // The transcript reports this count already.
  transcriber->result.generated_token_count.reset();
  auto facts = json::Value::object();
  std::string error;
  const bool ok = server::AppendTranscriptionTimestamps(transcriber->result,
                                                        &facts, &error);
  if (!ok)
    return Fail(out, 1, error);
  Give(out, facts.dump());
  return true;
}

bool LiveAudio(GufoCliTranscriber* transcriber, GufoCliBytes file,
               std::size_t* samples, std::uint32_t* rate,
               GufoCliOut out) noexcept {
  std::string error;
  server::AudioBuffer decoded;
  if (!server::DecodeTranscriptionAudio(
          FileOf(file), {}, &decoded, &error,
          transcriber->runner->MaximumAudioSeconds()))
    return End(false, out, error);
  transcriber->rate = decoded.sample_rate;
  transcriber->pcm = server::ResampleMono(decoded, decoded.sample_rate);
  *samples = transcriber->pcm.size();
  *rate = transcriber->rate;
  return End(true, out, error);
}

bool LiveOpen(GufoCliTranscriber* transcriber,
              const GufoCliTranscribeOptions* options,
              GufoCliOut out) noexcept {
  std::string error;
  transcriber->live = transcriber->runner->CreateLiveTranscription(
      ext::LiveTranscriptionOptions{
          .rate = transcriber->rate,
          .language = LanguageOf(*options),
          .context = Native(options->context),
          .max_new_tokens = options->maximum_new_tokens,
          .is_cancelled = Interrupted,
      },
      &error);
  return End(transcriber->live != nullptr, out, error);
}

ext::LiveTranscription::Text Listener(const GufoCliOut& out) {
  return [out](std::string_view piece) {
    Give(out, piece);
    return !Interrupted();
  };
}

bool LivePush(GufoCliTranscriber* transcriber, std::size_t begin,
              std::size_t count, GufoCliOut out) noexcept {
  std::string error;
  const bool ok = transcriber->live->Push(
      std::span<const float>(transcriber->pcm).subspan(begin, count),
      Listener(out), &error);
  return End(ok, out, error);
}

bool LiveFinish(GufoCliTranscriber* transcriber, GufoCliOut out) noexcept {
  std::string error;
  const bool ok = transcriber->live->Finish(Listener(out), &error);
  return End(ok, out, error);
}

GufoCliBytes LiveText(GufoCliTranscriber* transcriber) noexcept {
  return Bytes(transcriber->live->text());
}

void Free(GufoCliTranscriber* transcriber) noexcept {
  delete transcriber;
  FlushOutput();
}

void NativePath(GufoCliBytes path, GufoCliOut out) noexcept {
  Give(out, Native(path));
}

}  // namespace

// A model's exception escapes as it escaped the command before: noexcept
// turns it into std::terminate.
const GufoCliTranscribeHost kTranscribeHost = {
    .create = Create,
    .probe = Probe,
    .find = Find,
    .load = Load,
    .run = Run,
    .facts = Facts,
    .live_audio = LiveAudio,
    .live_open = LiveOpen,
    .live_push = LivePush,
    .live_finish = LiveFinish,
    .live_text = LiveText,
    .free = Free,
    .native = NativePath,
};

}  // namespace gufo::cli
