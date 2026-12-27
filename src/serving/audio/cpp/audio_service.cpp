#include "src/serving/audio/cpp/audio_service.hpp"

#include <stdexcept>
#include <utility>

#include "src/serving/launch/serve_host/cpp/serve_bytes.hpp"

namespace gufo::server {

AudioService::AudioService(GufoAudioService* service,
                           std::vector<std::string> model_aliases)
    : service_(service,
               [](GufoAudioService* owned) { gufo_audio_service_free(owned); }),
      model_aliases_(std::move(model_aliases)) {
  if (!service_)
    throw std::logic_error("Rust audio service failed to start");
  model_id_ = Text(GUFO_AUDIO_TEXT_MODEL_ID);
}

bool AudioService::ready() const noexcept {
  return gufo_audio_service_ready(service_.get());
}

std::string AudioService::initialization_error() const {
  return Text(GUFO_AUDIO_TEXT_ERROR);
}

std::string AudioService::RenderMetrics() const {
  return Text(GUFO_AUDIO_TEXT_METRICS);
}

std::string AudioService::Text(GufoAudioText text) const {
  ServeSink sink;
  sink.Check(
      gufo_audio_service_text(service_.get(), text, ServeSink::Write, &sink));
  return std::move(sink.items.at(0));
}

}  // namespace gufo::server
