#ifndef GUFO_TESTS_SERVING_AUDIO_SYNTHESIZE_HPP_
#define GUFO_TESTS_SERVING_AUDIO_SYNTHESIZE_HPP_

#include <functional>
#include <string>

#include "gufo/ext/tts.hpp"
#include "src/serving/audio/cpp/audio_service.hpp"
#include "src/serving/audio/cpp/tts_service.hpp"

namespace gufo::test {

/// One request in the queue of `service`, as a WebSocket session takes its
/// turn. A refused or wrong result comes back empty.
inline bool Synthesize(const server::TtsService& service,
                       const ext::SynthesisRequest& request,
                       const std::function<bool()>& cancelled,
                       ext::SynthesisResult* result, std::string* error) {
  const auto outcome = server::RunAudio(
      service.rust_service(), cancelled,
      [&](GufoAudioReport* report) {
        report->ok = service.Speak(request, cancelled, result, error);
        if (result == nullptr)
          return;
        report->has_result = true;
        report->sample_rate = result->sample_rate;
      },
      error);
  if (outcome == GUFO_AUDIO_INVALID_RESULT && error != nullptr)
    *error = "TTS provider returned an invalid synthesis result";
  if ((outcome == GUFO_AUDIO_INVALID_RESULT || outcome == GUFO_AUDIO_REFUSED) &&
      result != nullptr)
    *result = {};
  return outcome == GUFO_AUDIO_OK;
}

}  // namespace gufo::test

#endif  // GUFO_TESTS_SERVING_AUDIO_SYNTHESIZE_HPP_
