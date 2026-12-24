#include "src/serving/audio/cpp/tts_service.hpp"

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "src/serving/launch/serve_host/cpp/lent_check.hpp"
#include "src/serving/launch/serve_host/cpp/serve_bytes.hpp"

namespace gufo::server {
namespace {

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

ext::TtsConditioningCapabilities ConditioningOf(
    const TtsServiceOptions& options) {
  return options.conditioning
             ? *options.conditioning
             : ext::DefaultTtsConditioningCapabilities(options.variant);
}

}  // namespace

bool OpenTtsRunner(TtsServiceOptions& options,
                   std::unique_ptr<ext::TtsRunner>* runner,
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
    return false;
  }
  if (options.runner)
    return true;
  if (!provider || (!provider->create && !provider->create_with_options)) {
    *error = "TTS provider not available for model: " + root;
    return false;
  }
  if (provider->create_with_options)
    *runner = provider->create_with_options(
        {.model_root = root,
         .maximum_context_tokens = options.native_context_tokens,
         .projector_path = options.projector_path.string(),
         .provider_options = options.provider_options},
        error);
  else if (!options.projector_path.empty())
    *error = "this TTS model does not take a projector sidecar";
  else
    *runner = provider->create(root, options.native_context_tokens, error);
  if (*runner == nullptr)
    return false;
  const auto& loaded = **runner;
  options.sample_rate = loaded.SampleRate();
  options.variant = loaded.Variant();
  if (!options.conditioning)
    options.conditioning = loaded.Conditioning();
  options.concurrent = options.concurrent || loaded.Concurrent();
  options.supports_text_streaming =
      options.supports_text_streaming || loaded.SupportsTextStreaming();
  if (options.voices.empty())
    options.voices = loaded.Voices();
  return true;
}

TtsRunnerFacts::TtsRunnerFacts(const TtsServiceOptions& options,
                               const ext::TtsRunner* loaded)
    : name_(loaded ? loaded->ModelId() : ""),
      conditioning_(ConditioningOf(options)) {
  for (const auto& voice : options.voices)
    voices_.push_back(ServeBytes(voice));
  for (const auto& [name, unused] : options.voice_presets) {
    (void)unused;
    presets_.push_back(ServeBytes(name));
  }
  runner = {.name = ServeBytes(name_),
            .sample_rate = options.sample_rate,
            .variant = VariantOf(options.variant),
            .unconditioned = conditioning_.unconditioned,
            .reference_presets = conditioning_.reference_presets,
            .reference_audio = ModeOf(conditioning_.reference_audio),
            .instructions = ModeOf(conditioning_.instructions),
            .default_voice = ServeBytes(conditioning_.default_voice),
            .voices = voices_.data(),
            .voice_count = voices_.size(),
            .presets = presets_.data(),
            .preset_count = presets_.size(),
            .concurrent = options.concurrent,
            .text_streaming = options.supports_text_streaming};
}

struct TtsService::Impl {
  explicit Impl(TtsServiceOptions supplied) : options(std::move(supplied)) {
    std::string error;
    const bool opened = OpenTtsRunner(options, &native, &error);
    const TtsRunnerFacts facts(options, native.get());
    const auto names = ServedNameBytes(options.model_id, options.model_aliases);
    const GufoServeBytes reason = ServeBytes(error);
    const GufoAudioServiceOptions service_options{
        .names = names.data(),
        .name_count = names.size(),
        .error = opened ? nullptr : &reason};
    service =
        AudioServiceHandle(gufo_audio_tts_new(&service_options, &facts.runner));
    Start();
  }
  Impl(AudioServiceHandle started, TtsServiceOptions supplied,
       std::unique_ptr<ext::TtsRunner> loaded)
      : options(std::move(supplied)),
        native(std::move(loaded)),
        service(std::move(started)) {
    Start();
  }

  void Start() {
    options.model_id = service.Text(GUFO_AUDIO_TEXT_MODEL_ID);
    options.voices = service.Voices();
    if (service.ready())
      options.conditioning = ConditioningOf(options);
  }

  TtsServiceOptions options;
  std::unique_ptr<ext::TtsRunner> native;
  AudioServiceHandle service;
};

TtsService::TtsService(TtsServiceOptions options)
    : impl_(std::make_unique<Impl>(std::move(options))) {}

TtsService::TtsService(AudioServiceHandle service, TtsServiceOptions options,
                       std::unique_ptr<ext::TtsRunner> runner)
    : impl_(std::make_unique<Impl>(std::move(service), std::move(options),
                                   std::move(runner))) {}

TtsService::~TtsService() = default;

bool TtsService::ready() const noexcept {
  return impl_->service.ready();
}

std::string TtsService::initialization_error() const {
  return impl_->service.Text(GUFO_AUDIO_TEXT_ERROR);
}

std::string TtsService::model_id() const {
  return impl_->options.model_id;
}

bool TtsService::serves_model(std::string_view name) const {
  return impl_->service.Serves(name);
}

const std::vector<std::string>& TtsService::model_aliases() const {
  return impl_->options.model_aliases;
}

std::vector<std::string> TtsService::voices() const {
  return impl_->options.voices;
}

const TtsVoicePreset* TtsService::voice_preset(const std::string& name) const {
  const auto found = impl_->options.voice_presets.find(name);
  return found == impl_->options.voice_presets.end() ? nullptr : &found->second;
}

std::uint32_t TtsService::sample_rate() const noexcept {
  return impl_->options.sample_rate;
}

ext::TtsVariant TtsService::variant() const noexcept {
  return impl_->options.variant;
}

const ext::TtsConditioningCapabilities& TtsService::conditioning()
    const noexcept {
  // Construction always fills `conditioning` before the service can become
  // ready; the fallback only guards use on a service that failed to start.
  static const ext::TtsConditioningCapabilities kNoneSupported{
      /*unconditioned=*/false,
      /*require_voice=*/false,
      /*default_voice=*/{},
      /*reference_audio=*/ext::TtsConditioningMode::kUnsupported,
      /*reference_presets=*/false,
      /*instructions=*/ext::TtsConditioningMode::kUnsupported};
  return impl_->options.conditioning.has_value() ? *impl_->options.conditioning
                                                 : kNoneSupported;
}

bool TtsService::supports_text_streaming() const noexcept {
  return gufo_audio_service_text_streaming(impl_->service.get());
}

const GufoAudioService* TtsService::rust_service() const noexcept {
  return impl_->service.get();
}

bool TtsService::Speak(const ext::SynthesisRequest& request,
                       const ext::CancellationCheck& cancelled,
                       ext::SynthesisResult* result, std::string* error) const {
  return impl_->native
             ? impl_->native->Synthesize(request, cancelled, result, error)
             : impl_->options.runner(request, cancelled, result, error);
}

bool TtsService::Synthesize(const ext::SynthesisRequest& request,
                            const ext::CancellationCheck& is_cancelled,
                            ext::SynthesisResult* result, std::string* error) {
  const LentCheck lent(is_cancelled);
  const auto run = [&](GufoAudioReport* report) {
    report->ok = Speak(request, lent.get(), result, error);
    if (result == nullptr)
      return;
    report->has_result = true;
    report->sample_rate = result->sample_rate;
  };
  const auto outcome = impl_->service.Run(is_cancelled, run, error);
  if (outcome == GUFO_AUDIO_INVALID_RESULT && error != nullptr)
    *error = kInvalidSynthesisResultError;
  if ((outcome == GUFO_AUDIO_INVALID_RESULT || outcome == GUFO_AUDIO_REFUSED) &&
      result != nullptr)
    *result = {};
  return outcome == GUFO_AUDIO_OK;
}

}  // namespace gufo::server
