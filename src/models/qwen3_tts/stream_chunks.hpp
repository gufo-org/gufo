#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>

namespace gufo::models::qwen3_tts {

/// The audio of one codec frame.
inline constexpr std::chrono::milliseconds kFrameAudio{80};

/// Frames of the next streamed chunk: 1, 1, 2, 3, 4, 6, 9, 14, then 16.
///
/// The first frame plays as soon as it exists. Every later chunk adds one frame
/// to half of the audio already sent, so it arrives before that audio ends when
/// speech is generated at 1.5x real time or faster. Longer chunks cost the
/// waveform decoder less per frame.
[[nodiscard]] constexpr std::size_t NextStreamChunkFrames(
    std::size_t emitted_frames) noexcept {
  return std::min<std::size_t>((emitted_frames / 2) + 1, 16);
}

/// Whether a stream sends what it has before its next chunk is complete,
/// because the next frame may come after its audio ends. `audio_left` is
/// negative once it ran dry. `frame_time` is how long a frame of all streams
/// takes when each sends it as a chunk of its own. The caller takes it from its
/// last chunks, so it is somewhat too long after chunks of several frames,
/// which favors longer chunks near the limit. Where it is not shorter than the
/// frame plays, as with several voices on a GPU that also runs a text model,
/// sending early only slows every stream down: they would stay late and send
/// single frames until they end. The longer chunks let them catch up.
[[nodiscard]] constexpr bool SendsChunkEarly(
    std::size_t emitted_frames, std::chrono::nanoseconds audio_left,
    std::chrono::nanoseconds frame_time) noexcept {
  return emitted_frames != 0 && frame_time < kFrameAudio &&
         audio_left < frame_time * 5 / 4;
}

}  // namespace gufo::models::qwen3_tts
