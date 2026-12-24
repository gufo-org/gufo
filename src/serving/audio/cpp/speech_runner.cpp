#include "src/serving/audio/cpp/speech_runner.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <new>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#include "src/ext/tts.hpp"
#include "src/serving/audio/cpp/audio_buffer.hpp"
#include "src/serving/audio/cpp/tts_service.hpp"
#include "src/serving/launch/serve_host/cpp/lent_check.hpp"
#include "src/serving/launch/serve_host/cpp/serve_bytes.hpp"

namespace gufo::server {
namespace {

static_assert(GUFO_SPEECH_MODE_UNSUPPORTED ==
              static_cast<int>(ext::TtsConditioningMode::kUnsupported));
static_assert(GUFO_SPEECH_MODE_OPTIONAL ==
              static_cast<int>(ext::TtsConditioningMode::kOptional));
static_assert(GUFO_SPEECH_MODE_REQUIRED ==
              static_cast<int>(ext::TtsConditioningMode::kRequired));

/// A request while it is read and spoken.
struct SpeechRequest {
  ext::SynthesisRequest synthesis;
  /// The service's, when the request names a registered voice.
  const TtsVoicePreset* preset{nullptr};
};

SpeechRequest& Of(void* request) {
  return *static_cast<SpeechRequest*>(request);
}

/// Runs `call(&error)`, which returns false after it set `error`.
template<class F>
GufoAudioCall Sorted(const GufoAudioSink* sink, const F& call) noexcept {
  const auto end = [sink](std::string_view text, GufoAudioCall result) {
    sink->on_result(sink->call, ServeBytes(text));
    return result;
  };
  try {
    std::string error;
    return call(&error) ? GUFO_AUDIO_CALL_OK
                        : end(error, GUFO_AUDIO_CALL_FAILED);
  } catch (const std::exception& e) {
    return end(e.what(), GUFO_AUDIO_CALL_THREW);
  } catch (...) {
    return GUFO_AUDIO_CALL_RAISED;
  }
}

ext::TtsAudioBuffer TtsAudio(AudioBuffer audio) {
  return {.sample_rate = audio.sample_rate,
          .channels = audio.channels,
          .samples = std::move(audio.samples)};
}

void Accept(SpeechRequest& request, const GufoSpeechStrings& strings,
            const GufoSpeechOptions& options) {
  const auto text = [](GufoSpeechText value) {
    return ServeText({.data = value.data, .len = value.len});
  };
  auto& [synthesis, preset] = request;
  synthesis.text = text(strings.text);
  synthesis.speaker = text(strings.speaker);
  synthesis.instruct = text(strings.instruct);
  // A registered voice may declare the language it speaks, which spares
  // callers from repeating it -- naming an Italian voice without a language
  // would otherwise synthesize it as English. An explicit request language
  // still wins, so one voice can be driven in another language on purpose.
  synthesis.language = text(strings.language);
  if (synthesis.language.empty())
    synthesis.language = preset != nullptr && !preset->language.empty()
                             ? preset->language
                             : "english";
  // A preset carries its reference; otherwise it is the body's.
  if (preset != nullptr) {
    synthesis.reference_audio = TtsAudio(preset->reference_audio);
    synthesis.reference_text = preset->reference_text;
    synthesis.speaker_embedding_only = preset->speaker_embedding_only;
  } else {
    synthesis.reference_text = text(strings.reference_text);
    synthesis.speaker_embedding_only = options.speaker_embedding_only != 0;
  }
  synthesis.max_new_tokens = options.max_new_tokens;
  synthesis.sampling = {
      .sample = options.sample != 0,
      .seed = options.seed,
      .top_k = options.top_k,
      .temperature = options.temperature,
      .top_p = options.top_p,
      .predictor_sample = options.predictor_sample != 0,
      .predictor_top_k = options.predictor_top_k,
      .predictor_temperature = options.predictor_temperature,
      .predictor_top_p = options.predictor_top_p,
      .repetition_penalty = options.repetition_penalty,
  };
}

ext::TtsTextInput NextText(const GufoSpeechEvents& events, std::string* chunk,
                           std::chrono::milliseconds wait) {
  const auto write = [](void* context, const std::uint8_t* data,
                        std::size_t len) noexcept {
    static_cast<std::string*>(context)->assign(
        reinterpret_cast<const char*>(data), len);
  };
  const auto wait_ms =
      static_cast<std::uint64_t>(std::max<std::int64_t>(wait.count(), 0));
  switch (events.next_text(events.call, wait_ms, write, chunk)) {
    case GUFO_AUDIO_INPUT_TEXT:
      return ext::TtsTextInput::kText;
    case GUFO_AUDIO_INPUT_WAITING:
      return ext::TtsTextInput::kWaiting;
    case GUFO_AUDIO_INPUT_END:
      return ext::TtsTextInput::kEnd;
    case GUFO_AUDIO_INPUT_CANCELLED:
      break;
  }
  return ext::TtsTextInput::kCancelled;
}

bool Speak(const TtsService& service, ext::SynthesisRequest& synthesis,
           const GufoSpeechEvents& events, GufoAudioReport* report,
           std::string* error) {
  if (events.on_audio != nullptr)
    synthesis.on_audio = [&events](std::span<const float> samples) {
      return events.on_audio(events.call, samples.data(), samples.size());
    };
  if (events.next_text != nullptr)
    synthesis.next_text = [&events](std::string* chunk,
                                    std::chrono::milliseconds wait) {
      return NextText(events, chunk, wait);
    };
  const LentCheck cancelled(
      [&events] { return events.cancelled(events.call); });
  ext::SynthesisResult result;
  report->ok = service.Speak(synthesis, cancelled.get(), &result, error);
  report->has_result = true;
  report->sample_rate = result.sample_rate;
  if (!report->ok)
    return false;
  const GufoSpeechAudio audio{
      .samples = result.samples.data(),
      .sample_count = result.samples.size(),
      .sample_rate = result.sample_rate,
      .codec_steps =
          result.codes.size() / std::max<std::uint32_t>(1, result.code_groups)};
  events.on_result(events.call, &audio);
  return true;
}

}  // namespace

GufoSpeechRunner SpeechRunner(const TtsService& service) {
  const auto& conditioning = service.conditioning();
  const auto& default_voice = conditioning.default_voice;
  const ext::SynthesisRequest defaults;
  const ext::TtsSamplingOptions& sampling = defaults.sampling;
  GufoSpeechRunner runner{};
  // The callbacks take a pointer without const; they only read the service.
  runner.context = const_cast<TtsService*>(&service);
  runner.backend = ServeBytes("native-hip");
  runner.conditioning = {
      .voices = nullptr,
      .voice_count = 0,
      .default_voice = {reinterpret_cast<const std::uint8_t*>(
                            default_voice.data()),
                        default_voice.size()},
      .unconditioned = conditioning.unconditioned,
      .require_voice = conditioning.require_voice,
      .reference_presets = conditioning.reference_presets,
      .reference_audio =
          static_cast<std::uint8_t>(conditioning.reference_audio),
      .instructions = static_cast<std::uint8_t>(conditioning.instructions)};
  runner.defaults.seed = sampling.seed;
  runner.defaults.max_new_tokens = defaults.max_new_tokens;
  runner.defaults.top_k = sampling.top_k;
  runner.defaults.predictor_top_k = sampling.predictor_top_k;
  runner.defaults.temperature = sampling.temperature;
  runner.defaults.top_p = sampling.top_p;
  runner.defaults.predictor_temperature = sampling.predictor_temperature;
  runner.defaults.predictor_top_p = sampling.predictor_top_p;
  runner.defaults.repetition_penalty = sampling.repetition_penalty;
  runner.request_new = []() noexcept -> void* {
    return new (std::nothrow) SpeechRequest;
  };
  runner.request_free = [](void* request) noexcept {
    delete static_cast<SpeechRequest*>(request);
  };
  runner.preset = [](void* context, void* request, GufoServeBytes name,
                     const GufoAudioSink* sink) noexcept {
    return Sorted(sink, [&](std::string*) {
      Of(request).preset =
          static_cast<const TtsService*>(context)->voice_preset(
              std::string(ServeText(name)));
      return Of(request).preset != nullptr;
    });
  };
  runner.reference = [](void*, void* request, GufoServeBytes base64,
                        const GufoAudioSink* sink) noexcept {
    return Sorted(sink, [&](std::string* error) {
      AudioBuffer audio;
      if (!DecodeBase64Wav(ServeText(base64), &audio, error))
        return false;
      Of(request).synthesis.reference_audio = TtsAudio(std::move(audio));
      return true;
    });
  };
  runner.accept = [](void* request, const GufoSpeechStrings* strings,
                     const GufoSpeechOptions* options,
                     const GufoAudioSink* sink) noexcept {
    return Sorted(sink, [&](std::string*) {
      Accept(Of(request), *strings, *options);
      return true;
    });
  };
  runner.run = [](void* context, void* request, const GufoSpeechEvents* events,
                  GufoAudioReport* report, const GufoAudioSink* sink) noexcept {
    return Sorted(sink, [&](std::string* error) {
      return Speak(*static_cast<const TtsService*>(context),
                   Of(request).synthesis, *events, report, error);
    });
  };
  return runner;
}

}  // namespace gufo::server
