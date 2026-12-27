#ifndef GUFO_SERVING_API_MODEL_FACTS_HOST_HPP_
#define GUFO_SERVING_API_MODEL_FACTS_HOST_HPP_

#include <gufo/api.h>

#include <functional>
#include <memory>
#include <string>

namespace gufo::server {

class AudioService;

/// What /v1/models lists of the services that are set, in listing order. The
/// routes add the text model and the models whose Rust service they ask.
void VisitModels(const AudioService* tts, const AudioService* asr,
                 const std::function<void(const GufoApiModel&)>& add);
/// Renders /metrics of the speech recognition or speech synthesis model; empty
/// without one.
std::function<std::string()> MetricsEndpoint(
    const std::shared_ptr<AudioService>& tts,
    const std::shared_ptr<AudioService>& asr);

}  // namespace gufo::server

#endif  // GUFO_SERVING_API_MODEL_FACTS_HOST_HPP_
