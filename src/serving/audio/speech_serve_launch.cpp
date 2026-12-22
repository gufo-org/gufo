#include "src/serving/audio/speech_serve_launch.hpp"

#include <cstdint>
#include <exception>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "gufo/ext/registry.hpp"
#include "src/serving/audio/asr_service.hpp"
#include "src/serving/audio/audio_buffer.hpp"
#include "src/serving/audio/tts_service.hpp"
#include "src/serving/launch/serve_launch_context.hpp"
#include "src/serving/launch/serve_process.hpp"

namespace gufo::server {
namespace {

std::optional<std::string> ReadTextFile(const std::filesystem::path& path) {
  std::ifstream file(path);
  if (!file) {
    return std::nullopt;
  }
  std::string text{std::istreambuf_iterator<char>(file),
                   std::istreambuf_iterator<char>()};
  while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) {
    text.pop_back();
  }
  return text;
}

// Resolve a `--voice-text` value: an existing file is read for its contents,
// anything else is taken as the transcript itself.
std::string ResolveReferenceText(const std::string& value) {
  std::error_code ec;
  if (std::filesystem::is_regular_file(std::filesystem::path(value), ec)) {
    if (const auto text = ReadTextFile(std::filesystem::path(value))) {
      return *text;
    }
  }
  return value;
}

// Build the registered voices from `--voice NAME=WAV` and the optional
// `--voice-text NAME=<text|path>` overrides. Resolution happens after parsing
// so the two flags may appear in any order.
bool BuildVoicePresets(
    const std::vector<std::pair<std::string, std::string>>& voice_specs,
    const std::map<std::string, std::string>& text_specs,
    const std::map<std::string, std::string>& language_specs,
    std::map<std::string, TtsVoicePreset>* presets, std::string* error) {
  for (const auto& [name, wav] : voice_specs) {
    if (presets->contains(name)) {
      *error = "duplicate --voice name '" + name + "'";
      return false;
    }
    const std::filesystem::path wav_path(wav);
    std::ifstream wav_file(wav_path, std::ios::binary);
    if (!wav_file) {
      *error = "cannot open voice reference " + wav_path.string();
      return false;
    }
    const std::vector<char> wav_bytes{std::istreambuf_iterator<char>(wav_file),
                                      std::istreambuf_iterator<char>()};

    TtsVoicePreset preset;
    std::string decode_error;
    if (!DecodeWav(std::as_bytes(std::span<const char>(wav_bytes)),
                   &preset.reference_audio, &decode_error)) {
      *error = wav_path.string() + ": " + decode_error;
      return false;
    }

    // An explicit --voice-text wins; otherwise fall back to a `.txt` sidecar
    // beside the WAV. With neither, the voice clones from the speaker
    // embedding alone, which needs no transcript.
    if (const auto override_text = text_specs.find(name);
        override_text != text_specs.end()) {
      preset.reference_text = ResolveReferenceText(override_text->second);
    } else {
      std::filesystem::path sidecar = wav_path;
      sidecar.replace_extension(".txt");
      if (const auto text = ReadTextFile(sidecar)) {
        preset.reference_text = *text;
      }
    }
    preset.speaker_embedding_only = preset.reference_text.empty();
    if (const auto language = language_specs.find(name);
        language != language_specs.end()) {
      preset.language = language->second;
    }
    presets->emplace(name, std::move(preset));
  }

  for (const auto& [name, unused] : text_specs) {
    (void)unused;
    if (!presets->contains(name)) {
      *error = "--voice-text names unknown voice '" + name + "'";
      return false;
    }
  }
  for (const auto& [name, unused] : language_specs) {
    (void)unused;
    if (!presets->contains(name)) {
      *error = "--voice-lang names unknown voice '" + name + "'";
      return false;
    }
  }
  return true;
}

}  // namespace

std::optional<ServeResult> LaunchSpeechServer(ServeLaunchContext& context,
                                              SpeechServeConfig& config) {
  const bool is_tts = config.tts;
  const std::string subcommand = is_tts ? "tts" : "asr";
  auto provider_options = context.ParseProviderOptions();
  if (!provider_options)
    return ServeResult{.exit_code = 2};
  // The queue cap is fixed by the first HIP dispatch, so the provider is
  // found here from the model files alone, by the probe the service runs to
  // select it.
  std::uint32_t provider_hardware_queues = 0;
  if (!config.model.empty()) {
    const std::string model_root = config.model.string();
    std::string provider_id;
    if (is_tts) {
      if (const auto* found = ext::ProbeTtsProvider(model_root))
        provider_id = found->id;
    } else if (const auto* found = ext::ProbeAsrProvider(model_root)) {
      provider_id = found->id;
    }
    for (const auto& info : context.registry().Providers()) {
      if (!provider_id.empty() && info.id == provider_id)
        provider_hardware_queues = info.hardware_queues;
    }
  }
  if (!context.PrepareServerOptions(subcommand, provider_hardware_queues))
    return ServeResult{.exit_code = 2};
  if (config.model.empty()) {
    std::cerr << "Error: --model <DIR> is required for " << subcommand
              << " server\n";
    return ServeResult{.exit_code = 2};
  }
  if (config.context < (is_tts ? 1U : 32U)) {
    std::cerr << "Error: --context must be at least " << (is_tts ? 1 : 32)
              << '\n';
    return ServeResult{.exit_code = 2};
  }
  std::map<std::string, TtsVoicePreset> voice_presets;
  if (std::string error;
      is_tts &&
      !BuildVoicePresets(config.voice_specs, config.voice_text_specs,
                         config.voice_lang_specs, &voice_presets, &error)) {
    std::cerr << "Error: " << error << '\n';
    return ServeResult{.exit_code = 2};
  }
  if (context.check_only())
    return ServeResult{.exit_code = 0};
  ModelLoadLog load_log(subcommand, config.model);
  const auto& names = config.served_model_names;
  if (is_tts) {
    try {
      context.services().tts = std::make_shared<TtsService>(TtsServiceOptions{
          .model_root = config.model,
          .projector_path = config.mmproj,
          .provider_options = *provider_options,
          .native_context_tokens = config.context,
          .validate_model = true,
          .model_id = PrimaryModelName(names),
          .model_aliases = ModelAliases(names),
          .voices = {},
          .voice_presets = std::move(voice_presets),
          .runner = {},
      });
    } catch (const std::exception& error) {
      std::cerr << "Error loading Qwen3-TTS: " << error.what() << '\n';
      return ServeResult{.exit_code = 1};
    }
    if (!context.services().tts->ready()) {
      std::cerr << "Error enabling Qwen3-TTS service: "
                << context.services().tts->initialization_error() << '\n';
      return ServeResult{.exit_code = 1};
    }
    load_log.Complete(
        "model=" + context.services().tts->model_id() +
        " sessions=1 context_tokens=" + std::to_string(config.context));
  } else {
    try {
      context.services().asr = std::make_shared<AsrService>(AsrServiceOptions{
          .model_root = config.model,
          .projector_path = config.mmproj,
          .provider_options = *provider_options,
          .native_context_tokens = config.context,
          .validate_model = true,
          .model_id = PrimaryModelName(names),
          .model_aliases = ModelAliases(names),
          .runner = {},
      });
    } catch (const std::exception& error) {
      std::cerr << "Error loading Qwen3-ASR: " << error.what() << '\n';
      return ServeResult{.exit_code = 1};
    }
    if (!context.services().asr->ready()) {
      std::cerr << "Error enabling Qwen3-ASR service: "
                << context.services().asr->initialization_error() << '\n';
      return ServeResult{.exit_code = 1};
    }
    load_log.Complete(
        "model=" + context.services().asr->model_id() +
        " sessions=1 context_tokens=" + std::to_string(config.context));
  }
  return std::nullopt;
}

}  // namespace gufo::server
