#include "src/serving/audio/cpp/transcription_runner.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

#include "src/ext/asr.hpp"
#include "src/formats/json/cpp/json.hpp"
#include "src/serving/api/audio_asr_result.hpp"
#include "src/serving/audio/cpp/asr_service.hpp"
#include "src/serving/audio/cpp/audio_buffer.hpp"
#include "src/serving/audio/cpp/runner_call.hpp"
#include "src/serving/launch/serve_host/cpp/lent_check.hpp"
#include "src/serving/launch/serve_host/cpp/serve_bytes.hpp"

namespace gufo::server {
namespace {

/// The audio of a request, then its result.
struct Transcription {
  TranscriptionAudio audio;
  ext::TranscriptionResult result;
};

Transcription& Of(void* request) {
  return *static_cast<Transcription*>(request);
}

const AsrService& ServiceOf(void* context) {
  return *static_cast<const AsrService*>(context);
}

std::function<bool()> Cancelled(const GufoTranscriptionEvents& events) {
  return [&events] { return events.cancelled(events.call); };
}

// Every provider gets mono audio at its declared rate, whatever the client
// uploaded: Open WebUI sends MP3, browsers record WebM/Opus (#1418), Signal
// and iPhone voice notes are M4A/AAC (#1959). The upload is resampled once,
// straight to that rate; 16 kHz goes in pcm16k, any other rate in a mono
// float32 WAV.
bool Read(const AsrService& service, GufoServeBytes file,
          const GufoTranscriptionEvents& events, TranscriptionAudio* out,
          std::string* error) {
  AudioBuffer audio;
  if (!DecodeTranscriptionAudio(std::as_bytes(std::span(file.data, file.len)),
                                Cancelled(events), &audio, error,
                                service.maximum_audio_seconds()))
    return false;
  try {
    *out = ResampleForTranscription(audio, service.input_sample_rate());
    return true;
  } catch (const std::invalid_argument& failure) {
    // Out-of-range float samples can resample past the float range.
    *error = failure.what();
    return false;
  }
}

bool Transcribe(const AsrService& service, Transcription& request,
                const GufoTranscriptionOptions& options,
                const GufoTranscriptionEvents& events, GufoAudioReport* report,
                std::string* error) {
  ext::TranscriptionRequest input{
      .wav = request.audio.wav,
      .context = std::string(ServeText(options.prompt)),
      .language = options.language.len == 0
                      ? std::nullopt
                      : std::optional(std::string(ServeText(options.language))),
      .max_new_tokens = options.maximum_new_tokens,
      .pcm16k = request.audio.pcm16k,
      .on_text = {},
  };
  if (events.on_text != nullptr)
    input.on_text = [&events](std::string_view text) {
      const auto verdict = events.on_text(events.call, ServeBytes(text));
      // Committed SSE deltas cannot be retracted.
      if (verdict < 0)
        throw std::runtime_error("ASR transcript changed its committed prefix");
      return verdict != 0;
    };
  const LentCheck cancelled(Cancelled(events));
  auto& result = request.result;
  result = {};
  report->ok = service.Hear(input, cancelled.get(), &result, error);
  FillReport(result, report);
  return report->ok;
}

GufoTranscript TranscriptOf(const ext::TranscriptionResult& result) {
  const auto& timings = result.timings;
  return {
      .text = ServeBytes(result.text),
      .language = ServeBytes(result.language),
      .invalid_audio = result.invalid_audio,
      .invalid_request = result.invalid_request,
      .chunks = result.chunks,
      .audio_tokens = result.audio_tokens,
      .generated_tokens =
          result.generated_token_count.value_or(result.generated_ids.size()),
      .audio_samples = result.audio_samples,
      .sample_rate = result.sample_rate,
      .decode_audio_ms = timings.decode_audio_ms,
      .feature_extraction_ms = timings.feature_extraction_ms,
      .audio_encoder_ms = timings.audio_encoder_ms,
      .text_decoder_ms = timings.text_decoder_ms,
  };
}

}  // namespace

GufoTranscriptionRunner TranscriptionRunner(const AsrService& service) {
  GufoTranscriptionRunner runner{};
  // The callbacks take a pointer without const; they only read the service.
  runner.context = const_cast<AsrService*>(&service);
  runner.backend = ServeBytes(service.backend_name());
  runner.default_new_tokens = service.default_new_tokens();
  runner.maximum_new_tokens = service.maximum_new_tokens();
  runner.request_new = []() noexcept -> void* {
    return new (std::nothrow) Transcription;
  };
  runner.request_free = [](void* request) noexcept {
    delete static_cast<Transcription*>(request);
  };
  runner.audio = [](void* context, void* request, GufoServeBytes file,
                    const GufoTranscriptionEvents* events,
                    const GufoAudioSink* sink) noexcept {
    return RunnerCall(sink, [&](std::string* error) {
      return Read(ServiceOf(context), file, *events, &Of(request).audio, error);
    });
  };
  runner.run = [](void* context, void* request,
                  const GufoTranscriptionOptions* options,
                  const GufoTranscriptionEvents* events,
                  GufoAudioReport* report, const GufoAudioSink* sink) noexcept {
    return RunnerCall(sink, [&](std::string* error) {
      return Transcribe(ServiceOf(context), Of(request), *options, *events,
                        report, error);
    });
  };
  runner.transcript = [](void* request, GufoTranscript* transcript) noexcept {
    *transcript = TranscriptOf(Of(request).result);
  };
  runner.timestamps = [](void* request, bool segments, bool words,
                         const GufoAudioSink* sink) noexcept {
    return RunnerCall(sink, [&](std::string* text) {
      auto body = json::Value::object();
      if (!AppendTranscriptionTimestamps(
              Of(request).result, &body, text,
              {.segments = segments, .words = words}))
        return false;
      *text = body.dump();
      return true;
    });
  };
  return runner;
}

}  // namespace gufo::server
