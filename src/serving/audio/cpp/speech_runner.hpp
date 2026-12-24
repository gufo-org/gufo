#ifndef GUFO_SERVING_AUDIO_SPEECH_RUNNER_HPP_
#define GUFO_SERVING_AUDIO_SPEECH_RUNNER_HPP_

#include <gufo/audio.h>

namespace gufo::server {

class TtsService;

/// The model side of a speech request, for the Rust route and WebSocket
/// session. The service must outlive it.
[[nodiscard]] GufoSpeechRunner SpeechRunner(const TtsService& service);

}  // namespace gufo::server

#endif  // GUFO_SERVING_AUDIO_SPEECH_RUNNER_HPP_
