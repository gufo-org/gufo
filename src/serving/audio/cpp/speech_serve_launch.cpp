// The C++ side of a launch the gufo-audio crate runs: it finds the model's
// provider, opens the runner and puts the started service into the context.
#include "src/serving/audio/cpp/speech_serve_launch.hpp"

#include <gufo/audio.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "gufo/ext/registry.hpp"
#include "src/serving/audio/cpp/audio_service.hpp"
#include "src/serving/audio/model/cpp/asr_model.hpp"
#include "src/serving/audio/model/cpp/tts_model.hpp"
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

/// What the launch keeps in C++: the runner, which goes after the host logged a
/// failed launch, and its table until the launch takes it. The table is made
/// while the runner opens, so that what the runner throws then counts as a
/// failed load.
struct SpeechLaunch {
  explicit SpeechLaunch(const SpeechServeConfig& launched) : config(launched) {}
  SpeechLaunch(const SpeechLaunch&) = delete;
  SpeechLaunch& operator=(const SpeechLaunch&) = delete;
  ~SpeechLaunch() {
    if (tts)
      tts->free(tts->context);
    if (asr)
      asr->free(asr->context);
  }

  bool Open(const std::filesystem::path& model, ext::ParsedOptions options,
            std::string* error) {
    const auto fill = [&](auto opening) {
      opening.model_root = model;
      opening.projector_path = config.mmproj;
      opening.provider_options = std::move(options);
      opening.native_context_tokens = config.context;
      opening.model_id = PrimaryModelName(config.served_model_names);
      return opening;
    };
    if (config.tts) {
      tts_runner = OpenTtsRunner(fill(TtsModelOptions{}), error);
      if (tts_runner)
        tts = TtsModelTable(tts_runner);
      return tts.has_value();
    }
    asr_runner = OpenAsrRunner(fill(AsrModelOptions{}), error);
    if (asr_runner)
      asr = AsrModelTable(asr_runner);
    return asr.has_value();
  }

  const SpeechServeConfig& config;
  std::shared_ptr<ext::TtsRunner> tts_runner;
  std::shared_ptr<ext::AsrRunner> asr_runner;
  std::optional<GufoTtsModel> tts;
  std::optional<GufoAsrModel> asr;
};

/// Gives the launch the reference of `table`.
template<class Model>
bool Take(std::optional<Model>& table, Model* model) noexcept {
  if (!table)
    return false;
  *model = *table;
  table.reset();
  return true;
}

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
  SpeechLaunch state(config);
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
      .asr_model = [](void* state, GufoAsrModel* model) noexcept -> bool {
        return Take(static_cast<SpeechLaunch*>(state)->asr, model);
      },
      .tts_model = [](void* state, GufoTtsModel* model) noexcept -> bool {
        return Take(static_cast<SpeechLaunch*>(state)->tts, model);
      },
  };
  const GufoServeHost host = serve_host.host();
  GufoAudioService* service = nullptr;
  const auto exit_code = gufo_audio_launch(&host, &launch, &service);
  std::shared_ptr<AudioService> started;
  if (service != nullptr)
    started = std::make_shared<AudioService>(service, aliases);
  if (!started)
    return serve_host.Stopped(exit_code);
  serve_host.Rethrow();
  (config.tts ? context.services().tts : context.services().asr) =
      std::move(started);
  return std::nullopt;
}

}  // namespace gufo::server
