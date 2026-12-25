#ifndef GUFO_MODELS_QWEN3_TTS_AUDIO_HPP_
#define GUFO_MODELS_QWEN3_TTS_AUDIO_HPP_

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/ext/tts.hpp"

namespace gufo::models::qwen3_tts {

using AudioBuffer = ext::TtsAudioBuffer;

[[nodiscard]] bool DecodeWav(std::span<const std::byte> bytes,
                             AudioBuffer* output, std::string* error = nullptr);

[[nodiscard]] std::vector<float> ResampleMono(const AudioBuffer& audio,
                                              std::uint32_t output_sample_rate);

/// How many codec frames the speech encoder makes of `audio`: one for every
/// 80 ms, the last of which may be partial. 0 for audio it refuses.
[[nodiscard]] std::size_t SpeechFrames(const AudioBuffer& audio);

}  // namespace gufo::models::qwen3_tts

#endif  // GUFO_MODELS_QWEN3_TTS_AUDIO_HPP_
