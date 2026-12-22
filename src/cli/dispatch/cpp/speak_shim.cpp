#include <csignal>
#include <cstdint>
#include <string>
#include <string_view>

#include "gufo/cli.h"
#include "gufo/ext/registry.hpp"
#include "gufo/ext/tts.hpp"
#include "src/cli/cli_host.hpp"

namespace {

std::string_view View(GufoCliBytes bytes) {
  return {reinterpret_cast<const char*>(bytes.data), bytes.len};
}

GufoCliBytes Bytes(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

volatile std::sig_atomic_t g_speak_cancel = 0;  // NOLINT
void HandleSpeakInterrupt(int) {
  g_speak_cancel = 1;
}

}  // namespace

// The Rust command validates and selects the provider. This shim only exposes
// the extension registry probe and the provider's own driver to that Rust
// command; it does not implement the command's validation or error policy.
bool ProbeSpeak(GufoCliBytes model, void* context,
                GufoCliSpeakProviderFn report) noexcept {
  gufo::ext::Registry registry;
  gufo::ext::RegisterBuiltExtensions(registry);
  const std::string model_root = gufo::cli::Native(model);
  const auto* provider = gufo::ext::ProbeTtsProvider(model_root);
  if (provider == nullptr || report == nullptr) {
    gufo::cli::FlushOutput();
    return false;
  }
  const GufoCliSpeakProvider described{
      .id = Bytes(provider->id),
      .has_driver = provider->speak_driver != nullptr,
      .has_create = provider->create != nullptr ||
                    provider->create_with_options != nullptr,
  };
  report(context, &described);
  gufo::cli::FlushOutput();
  return true;
}

std::int32_t SpeakDriver(GufoCliBytes provider_id,
                         const GufoCliSpeakRequest* request) noexcept {
  // ProbeSpeak registered the built-ins for this command; reuse that provider
  // set instead of registering every extension a second time.
  const auto* provider = gufo::ext::FindTtsProvider(View(provider_id));
  if (provider == nullptr || provider->speak_driver == nullptr) {
    gufo::cli::FlushOutput();
    return 1;
  }

  gufo::ext::SpeakOptions options;
  options.model = gufo::cli::Native(request->model);
  options.projector_path = gufo::cli::Native(request->mmproj);
  options.text = gufo::cli::Native(request->text);
  options.audio_path = gufo::cli::Native(request->audio);
  options.mode = gufo::cli::Native(request->mode);
  options.system = gufo::cli::Native(request->system);
  options.tools_path = gufo::cli::Native(request->tools);
  options.reasoning = request->reasoning;
  options.language = gufo::cli::Native(request->language);
  options.voice = gufo::cli::Native(request->voice);
  options.output_path = gufo::cli::Native(request->output);
  options.format = gufo::cli::Native(request->format);
  options.max_frames = request->max_frames;
  options.context = request->context;
  options.seed = request->seed;
  options.temperature = request->temperature;
  options.top_k = request->top_k;

  g_speak_cancel = 0;
  const auto previous = std::signal(SIGINT, HandleSpeakInterrupt);
  options.cancelled = [] { return g_speak_cancel != 0; };
  const int status = provider->speak_driver(options);
  (void)std::signal(SIGINT, previous);
  gufo::cli::FlushOutput();
  return status;
}
