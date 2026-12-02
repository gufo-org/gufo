#include "src/cli/speak/speak.hpp"

#include <csignal>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "gufo/ext/registry.hpp"
#include "gufo/ext/tts.hpp"

namespace gufo::cli {
namespace {
volatile std::sig_atomic_t g_speak_cancel = 0;  // NOLINT
void HandleSpeakInterrupt(int) {
  g_speak_cancel = 1;
}
}  // namespace

int RunSpeak(ext::SpeakOptions o, const std::vector<std::string>& positionals) {
  if (o.text.empty() && positionals.size() == 1)
    o.text = positionals.front();
  else if (!positionals.empty()) {
    std::cerr << "Error: supply the text once\n";
    return 2;
  }
  const bool text_mode = o.mode == "text";
  if (o.model.empty() || (o.mode != "tts" && o.mode != "chat" && !text_mode) ||
      (o.format != "text" && o.format != "json") ||
      o.output_path.empty() != text_mode || !o.max_frames ||
      o.max_frames >= o.context || (o.text.empty() && o.audio_path.empty())) {
    std::cerr << "Error: speak needs --model, a known --mode and --format, "
                 "text or --audio, --output except in text mode, and "
                 "--max-frames below --context\n";
    return 2;
  }
  ext::Registry registry;
  ext::RegisterBuiltExtensions(registry);
  const auto* provider = ext::ProbeTtsProvider(o.model);
  if (provider == nullptr) {
    std::cerr << "Error: no speech model claims " << o.model << '\n';
    return 2;
  }
  if (provider->speak_driver == nullptr) {
    std::cerr << "Error: " << provider->id
              << (provider->create || provider->create_with_options
                      ? " does not support gufo speak; use gufo serve tts\n"
                      : " is not available in this build\n");
    return 1;
  }
  g_speak_cancel = 0;
  const auto previous = std::signal(SIGINT, HandleSpeakInterrupt);
  o.cancelled = [] { return g_speak_cancel != 0; };
  const int status = provider->speak_driver(o);
  (void)std::signal(SIGINT, previous);
  return status;
}

}  // namespace gufo::cli
