#ifndef GUFO_SERVING_AUDIO_TRANSCRIPTION_RUNNER_HPP_
#define GUFO_SERVING_AUDIO_TRANSCRIPTION_RUNNER_HPP_

#include <gufo/audio.h>

namespace gufo::server {

class AsrService;

/// The model side of a transcription request, for the Rust route. The service
/// must outlive it.
[[nodiscard]] GufoTranscriptionRunner TranscriptionRunner(
    const AsrService& service);

}  // namespace gufo::server

#endif  // GUFO_SERVING_AUDIO_TRANSCRIPTION_RUNNER_HPP_
