#include "src/serving/audio/cpp/audio_service.hpp"

#include <stdexcept>
#include <utility>

#include "src/platform/ffi/cpp/rust_callback.hpp"
#include "src/serving/launch/serve_host/cpp/serve_bytes.hpp"

namespace gufo::server {
namespace {

struct AudioCall {
  const std::function<bool()>& is_cancelled;
  const std::function<void(GufoAudioReport*)>& run;
  std::string* error;
  core::ffi::CallbackFailure failure{};
};

}  // namespace

AudioServiceHandle::AudioServiceHandle(GufoAudioService* service)
    : service_(service) {
  if (!service_)
    throw std::logic_error("Rust audio service failed to start");
}

bool AudioServiceHandle::ready() const noexcept {
  return gufo_audio_service_ready(service_.get());
}

bool AudioServiceHandle::Serves(std::string_view name) const {
  return gufo_audio_service_serves(service_.get(), ServeBytes(name));
}

std::string AudioServiceHandle::Text(GufoAudioText text) const {
  ServeSink sink;
  sink.Check(
      gufo_audio_service_text(service_.get(), text, ServeSink::Write, &sink));
  return std::move(sink.items.at(0));
}

std::vector<std::string> AudioServiceHandle::Voices() const {
  ServeSink sink;
  sink.Check(
      gufo_audio_service_voices(service_.get(), ServeSink::Write, &sink));
  return std::move(sink.items);
}

GufoAudioOutcome RunAudio(const GufoAudioService* service,
                          const std::function<bool()>& is_cancelled,
                          const std::function<void(GufoAudioReport*)>& run,
                          std::string* error) {
  AudioCall call{.is_cancelled = is_cancelled, .run = run, .error = error};
  const GufoAudioRequest request{
      .context = &call,
      .cancelled = [](void* context) noexcept -> int {
        return core::ffi::Call<AudioCall>(context, -1, [](AudioCall& call) {
          return call.is_cancelled && call.is_cancelled() ? 1 : 0;
        });
      },
      .run = [](void* context, GufoAudioReport* report) noexcept -> bool {
        return core::ffi::Call<AudioCall>(context, false, [&](AudioCall& call) {
          call.run(report);
          return true;
        });
      },
      .set_error =
          [](void* context, GufoServeBytes message) noexcept {
            core::ffi::Call<AudioCall>(context, [&](AudioCall& call) {
              if (call.error != nullptr)
                *call.error = ServeText(message);
            });
          },
  };
  const auto outcome = gufo_audio_service_run(service, &request);
  call.failure.Rethrow();
  if (outcome == GUFO_AUDIO_RAISED || outcome == GUFO_AUDIO_INTERNAL)
    throw std::logic_error("Rust audio service failed internally");
  return outcome;
}

}  // namespace gufo::server
