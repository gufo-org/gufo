#include "src/serving/audio/model/cpp/tts_model.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "src/serving/audio/model/cpp/model_call.hpp"
#include "src/serving/launch/serve_host/cpp/lent_check.hpp"
#include "src/serving/launch/serve_host/cpp/serve_bytes.hpp"

namespace gufo::server {
namespace {

/// What a table's context points to, with the ranges of its facts.
struct Model {
  std::shared_ptr<ext::TtsRunner> runner;
  std::string name;
  std::string default_voice;
  std::vector<std::string> voices;
  std::vector<GufoServeBytes> voice_bytes;
};

GufoTtsVariant VariantOf(ext::TtsVariant variant) {
  switch (variant) {
    case ext::TtsVariant::kBase:
      return GUFO_TTS_BASE;
    case ext::TtsVariant::kVoiceDesign:
      return GUFO_TTS_VOICE_DESIGN;
    case ext::TtsVariant::kCustomVoice:
      return GUFO_TTS_CUSTOM_VOICE;
    case ext::TtsVariant::kUnsupported:
      break;
  }
  return GUFO_TTS_UNSUPPORTED;
}

GufoTtsMode ModeOf(ext::TtsConditioningMode mode) {
  switch (mode) {
    case ext::TtsConditioningMode::kOptional:
      return GUFO_TTS_MODE_OPTIONAL;
    case ext::TtsConditioningMode::kRequired:
      return GUFO_TTS_MODE_REQUIRED;
    case ext::TtsConditioningMode::kUnsupported:
      break;
  }
  return GUFO_TTS_MODE_UNSUPPORTED;
}

GufoTtsSampling DefaultSampling() {
  const ext::SynthesisRequest defaults;
  const ext::TtsSamplingOptions& sampling = defaults.sampling;
  return {.max_new_tokens = defaults.max_new_tokens,
          .sample = sampling.sample,
          .predictor_sample = sampling.predictor_sample,
          .seed = sampling.seed,
          .top_k = sampling.top_k,
          .predictor_top_k = sampling.predictor_top_k,
          .temperature = sampling.temperature,
          .top_p = sampling.top_p,
          .predictor_temperature = sampling.predictor_temperature,
          .predictor_top_p = sampling.predictor_top_p,
          .repetition_penalty = sampling.repetition_penalty};
}

ext::SynthesisRequest RequestOf(const GufoTtsInput& input) {
  const std::span reference(input.reference_samples,
                            input.reference_sample_count);
  ext::SynthesisRequest request;
  request.text = ServeText(input.text);
  request.speaker = ServeText(input.speaker);
  request.language = ServeText(input.language);
  request.instruct = ServeText(input.instruct);
  request.reference_audio = {.sample_rate = input.reference_sample_rate,
                             .channels = input.reference_channels,
                             .samples = {reference.begin(), reference.end()}};
  request.reference_text = ServeText(input.reference_text);
  request.speaker_embedding_only = input.speaker_embedding_only;
  request.max_new_tokens = input.sampling.max_new_tokens;
  request.sampling = {
      .sample = input.sampling.sample,
      .seed = input.sampling.seed,
      .top_k = input.sampling.top_k,
      .temperature = input.sampling.temperature,
      .top_p = input.sampling.top_p,
      .predictor_sample = input.sampling.predictor_sample,
      .predictor_top_k = input.sampling.predictor_top_k,
      .predictor_temperature = input.sampling.predictor_temperature,
      .predictor_top_p = input.sampling.predictor_top_p,
      .repetition_penalty = input.sampling.repetition_penalty,
  };
  return request;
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

bool Speak(void* context, const GufoTtsInput* input,
           const GufoSpeechEvents* events,
           const GufoAudioModelOut* out) noexcept {
  return ModelCall(out, [&](std::string* error) {
    auto request = RequestOf(*input);
    if (events->on_audio != nullptr)
      request.on_audio = [events](std::span<const float> samples) {
        return events->on_audio(events->call, samples.data(), samples.size());
      };
    if (events->next_text != nullptr)
      request.next_text = [events](std::string* chunk,
                                   std::chrono::milliseconds wait) {
        return NextText(*events, chunk, wait);
      };
    const LentCheck cancelled(
        [events] { return events->cancelled(events->call); });
    ext::SynthesisResult result;
    if (!static_cast<Model*>(context)->runner->Synthesize(
            request, cancelled.get(), &result, error))
      return false;
    const GufoSpeechAudio audio{
        .samples = result.samples.data(),
        .sample_count = result.samples.size(),
        .sample_rate = result.sample_rate,
        .codec_steps = result.codes.size() /
                       std::max<std::uint32_t>(1, result.code_groups)};
    events->on_result(events->call, &audio);
    return true;
  });
}

}  // namespace

const ext::TtsProvider* SelectTtsProvider(const TtsModelOptions& options,
                                          std::string* error) {
  const std::string root = options.model_root.string();
  const ext::TtsProvider* provider = nullptr;
  if (!options.model_root.empty())
    provider = ext::ProbeTtsProvider(root);
  if (!provider && !options.model_id.empty())
    provider = ext::FindTtsProvider(options.model_id);
  if (options.validate_model &&
      (!provider || !provider->probe || !provider->probe(root))) {
    *error = "Qwen3-TTS service requires a supported 1.7B model";
    return nullptr;
  }
  return provider;
}

std::unique_ptr<ext::TtsRunner> OpenTtsRunner(const TtsModelOptions& options,
                                              std::string* error) {
  const auto* provider = SelectTtsProvider(options, error);
  if (!provider && options.validate_model)
    return nullptr;
  const std::string root = options.model_root.string();
  if (!provider || (!provider->create && !provider->create_with_options)) {
    *error = "TTS provider not available for model: " + root;
    return nullptr;
  }
  if (provider->create_with_options)
    return provider->create_with_options(
        {.model_root = root,
         .maximum_context_tokens = options.native_context_tokens,
         .projector_path = options.projector_path.string(),
         .provider_options = options.provider_options},
        error);
  if (!options.projector_path.empty()) {
    *error = "this TTS model does not take a projector sidecar";
    return nullptr;
  }
  return provider->create(root, options.native_context_tokens, error);
}

GufoTtsModel TtsModelTable(std::shared_ptr<ext::TtsRunner> runner) {
  auto model = std::make_unique<Model>();
  const auto conditioning = runner->Conditioning();
  model->name = runner->ModelId();
  model->default_voice = conditioning.default_voice;
  model->voices = runner->Voices();
  for (const auto& voice : model->voices)
    model->voice_bytes.push_back(ServeBytes(voice));
  model->runner = std::move(runner);
  const auto& loaded = *model->runner;
  GufoTtsModel table{};
  table.free = [](void* context) noexcept {
    delete static_cast<Model*>(context);
  };
  table.name = ServeBytes(model->name);
  table.backend = ServeBytes("native-hip");
  table.sample_rate = loaded.SampleRate();
  table.variant = VariantOf(loaded.Variant());
  table.unconditioned = conditioning.unconditioned;
  table.require_voice = conditioning.require_voice;
  table.reference_presets = conditioning.reference_presets;
  table.reference_audio = ModeOf(conditioning.reference_audio);
  table.instructions = ModeOf(conditioning.instructions);
  table.default_voice = ServeBytes(model->default_voice);
  table.voices = model->voice_bytes.data();
  table.voice_count = model->voice_bytes.size();
  table.concurrent = loaded.Concurrent();
  table.text_streaming = loaded.SupportsTextStreaming();
  table.defaults = DefaultSampling();
  table.speak = Speak;
  table.context = model.release();
  return table;
}

}  // namespace gufo::server
