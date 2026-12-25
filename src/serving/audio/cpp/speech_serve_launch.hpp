#ifndef GUFO_SERVING_AUDIO_SPEECH_SERVE_LAUNCH_HPP_
#define GUFO_SERVING_AUDIO_SPEECH_SERVE_LAUNCH_HPP_

// `gufo serve` for the speech modality: its configuration and launcher,
// run by `LoadedServer` (src/serving/launch/serve_launch.hpp).
#include <cstddef>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "src/serving/launch/serve_config.hpp"

namespace gufo::server {

/// `gufo serve tts` and `gufo serve asr`.
struct SpeechServeConfig {
  bool tts = false;
  std::filesystem::path model;
  std::filesystem::path mmproj;
  std::size_t context = 0;
  std::vector<std::string> served_model_names;
  /// `--voice NAME=PATH`, in command-line order.
  std::vector<std::pair<std::string, std::string>> voice_specs;
  /// `--voice-text NAME=TEXT|PATH`.
  std::map<std::string, std::string> voice_text_specs;
  /// `--voice-lang NAME=LANGUAGE`.
  std::map<std::string, std::string> voice_lang_specs;
};

class ServeLaunchContext;

/// Validates `config`, parses the provider options and loads the speech
/// services into `context`; nullopt when the server should start, or the
/// result to return after the error was reported.
std::optional<ServeResult> LaunchSpeechServer(ServeLaunchContext& context,
                                              SpeechServeConfig& config);

}  // namespace gufo::server

#endif  // GUFO_SERVING_AUDIO_SPEECH_SERVE_LAUNCH_HPP_
