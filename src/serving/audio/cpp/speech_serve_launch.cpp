// The C++ side of a launch the gufo-audio crate runs: it finds the model's
// provider, decodes the voice presets, opens the runner and puts the started
// service into the context.
#include "src/serving/audio/cpp/speech_serve_launch.hpp"

#include <gufo/audio.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "gufo/ext/registry.hpp"
#include "src/platform/ffi/cpp/rust_callback.hpp"
#include "src/serving/audio/cpp/asr_service.hpp"
#include "src/serving/audio/cpp/audio_buffer.hpp"
#include "src/serving/audio/cpp/tts_service.hpp"
#include "src/serving/launch/serve_host/cpp/serve_host.hpp"
#include "src/serving/launch/serve_launch_context.hpp"

namespace gufo::server {
namespace {

/// The hardware queues the provider of `config.model` asks for, found from
/// the model files alone, by the probe the service runs to select it.
std::uint32_t HardwareQueues(const ServeLaunchContext& context,
                             const SpeechServeConfig& config) {
  if (config.model.empty())
    return 0;
  const std::string model_root = config.model.string();
  std::string provider_id;
  if (config.tts) {
    if (const auto* found = ext::ProbeTtsProvider(model_root))
      provider_id = found->id;
  } else if (const auto* found = ext::ProbeAsrProvider(model_root)) {
    provider_id = found->id;
  }
  std::uint32_t queues = 0;
  for (const auto& info : context.registry().Providers()) {
    if (!provider_id.empty() && info.id == provider_id)
      queues = info.hardware_queues;
  }
  return queues;
}

/// What the launch keeps in C++. A runner is described while it opens, so
/// that what it throws then counts as a failed load.
struct SpeechLaunch {
  const SpeechServeConfig& config;
  TtsServiceOptions tts{};
  std::unique_ptr<ext::TtsRunner> tts_runner{};
  std::optional<TtsRunnerFacts> tts_facts{};
  std::unique_ptr<ext::AsrRunner> asr_runner{};
  std::string asr_name{};
  GufoAsrRunner asr_facts{};
  core::ffi::CallbackFailure failure{};

  bool Open(const std::filesystem::path& model, ext::ParsedOptions options,
            std::string* text) {
    const auto fill = [&](auto& service) {
      service.model_root = model;
      service.projector_path = config.mmproj;
      service.provider_options = std::move(options);
      service.native_context_tokens = config.context;
      service.model_id = PrimaryModelName(config.served_model_names);
      service.model_aliases = ModelAliases(config.served_model_names);
    };
    if (config.tts) {
      fill(tts);
      if (!OpenTtsRunner(tts, &tts_runner, text))
        return false;
      tts_facts.emplace(tts, tts_runner.get());
      return true;
    }
    AsrServiceOptions asr;
    fill(asr);
    if (!OpenAsrRunner(asr, &asr_runner, text))
      return false;
    asr_facts = DescribeAsrRunner(*asr_runner, &asr_name);
    return true;
  }

  bool AddVoice(const GufoAudioVoice& voice, std::string* error) {
    TtsVoicePreset preset;
    if (!DecodeWav(std::as_bytes(std::span(voice.wav.data, voice.wav.len)),
                   &preset.reference_audio, error))
      return false;
    preset.reference_text = ServeText(voice.text);
    // Without a transcript the voice clones from the speaker embedding alone.
    preset.speaker_embedding_only = preset.reference_text.empty();
    preset.language = ServeText(voice.language);
    tts.voice_presets.emplace(ServeText(voice.name), std::move(preset));
    return true;
  }
};

using Specs = std::vector<std::pair<std::string, std::string>>;

/// `specs` with their values, which name files, as paths cross the C
/// interface. The command line keeps them in the native encoding.
template<typename Native>
Specs WithPathBytes(const Native& specs) {
  Specs paths;
  for (const auto& [name, value] : specs)
    paths.emplace_back(name, ServePathBytes(std::filesystem::path(value)));
  return paths;
}

/// The ranges point into `specs`, which must outlive every use of the result.
template<typename Named>
std::vector<GufoAudioNamed> NamedBytes(const Named& specs) {
  std::vector<GufoAudioNamed> named;
  for (const auto& [name, value] : specs)
    named.push_back({ServeBytes(name), ServeBytes(value)});
  return named;
}
template<typename Named>
std::vector<GufoAudioNamed> NamedBytes(const Named&&) = delete;

}  // namespace

std::optional<ServeResult> LaunchSpeechServer(ServeLaunchContext& context,
                                              SpeechServeConfig& config) {
  // Before the host: a failed launch logs event=load_failed, then unloads.
  SpeechLaunch state{.config = config};
  ServeHost serve_host(
      context,
      [&](const std::filesystem::path& model, ext::ParsedOptions options,
          std::string* text) {
        return state.Open(model, std::move(options), text);
      },
      [&] { return HardwareQueues(context, config); });
  const std::string model = ServePathBytes(config.model);
  // Named: the ranges below point into them.
  const std::string primary = PrimaryModelName(config.served_model_names);
  const std::vector<std::string> aliases =
      ModelAliases(config.served_model_names);
  const auto names = ServedNameBytes(primary, aliases);
  const Specs voice_paths = WithPathBytes(config.voice_specs);
  const Specs text_paths = WithPathBytes(config.voice_text_specs);
  const auto voices = NamedBytes(voice_paths);
  const auto texts = NamedBytes(text_paths);
  const auto languages = NamedBytes(config.voice_lang_specs);
  const GufoAudioLaunch launch{
      .speech = config.tts,
      .model = ServeBytes(model),
      .served_model_names = names.data(),
      .served_model_name_count = names.size(),
      .context_tokens = config.context,
      .voices = voices.data(),
      .voice_count = voices.size(),
      .voice_texts = texts.data(),
      .voice_text_count = texts.size(),
      .voice_languages = languages.data(),
      .voice_language_count = languages.size(),
      .context = &state,
      .add_voice = [](void* state, const GufoAudioVoice* voice,
                      GufoServeWriteFn write,
                      void* write_ctx) noexcept -> bool {
        return core::ffi::Call<SpeechLaunch>(
            state, false, [&](SpeechLaunch& launch) {
              std::string error;
              const bool added = launch.AddVoice(*voice, &error);
              if (!added) {
                const auto bytes = ServeBytes(error);
                write(write_ctx, bytes.data, bytes.len);
              }
              return added;
            });
      },
      .asr_runner = [](void* state, GufoAsrRunner* runner) noexcept -> bool {
        *runner = static_cast<SpeechLaunch*>(state)->asr_facts;
        return true;
      },
      .tts_runner = [](void* state, GufoTtsRunner* runner) noexcept -> bool {
        const auto& facts = static_cast<SpeechLaunch*>(state)->tts_facts;
        if (facts)
          *runner = facts->runner;
        return facts.has_value();
      },
  };
  const GufoServeHost host = serve_host.host();
  GufoAudioService* service = nullptr;
  const auto exit_code = gufo_audio_launch(&host, &launch, &service);
  std::optional<AudioServiceHandle> handle;
  if (service != nullptr)
    handle.emplace(service);
  state.failure.Rethrow();
  if (!handle)
    return serve_host.Stopped(exit_code);
  serve_host.Rethrow();
  if (config.tts)
    context.services().tts = std::make_shared<TtsService>(
        std::move(*handle), std::move(state.tts), std::move(state.tts_runner));
  else
    context.services().asr = std::make_shared<AsrService>(
        std::move(*handle), std::move(state.asr_runner),
        ModelAliases(config.served_model_names));
  return std::nullopt;
}

}  // namespace gufo::server
