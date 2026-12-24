#ifndef GUFO_SERVER_AUDIO_BUFFER_HPP_
#define GUFO_SERVER_AUDIO_BUFFER_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::server {

struct AudioBuffer {
  std::uint32_t sample_rate{0};
  std::uint32_t channels{0};
  // Interleaved float samples [-1.0, 1.0].
  std::vector<float> samples;
};

[[nodiscard]] bool DecodeWav(std::span<const std::byte> bytes,
                             AudioBuffer* output, std::string* error = nullptr);

[[nodiscard]] bool DecodeBase64Wav(std::string_view encoded,
                                   AudioBuffer* output,
                                   std::string* error = nullptr);

// Decodes an uploaded transcription file: WAV, FLAC, MP3, Ogg Vorbis, Ogg
// Opus, WebM (Opus or Vorbis) or M4A (AAC, ALAC or Opus), at most
// maximum_seconds (default 30 minutes) and 8 channels. PCM16, PCM24, PCM32 and
// float32 WAV keep every channel, as Qwen3-ASR has always read them; other
// inputs are mixed down to mono while decoding. Returns false with an English
// message when the input cannot be decoded, or when should_stop returns true.
[[nodiscard]] bool DecodeTranscriptionAudio(
    std::span<const std::byte> bytes, const std::function<bool()>& should_stop,
    AudioBuffer* output, std::string* error,
    std::uint64_t maximum_seconds = 1800);

[[nodiscard]] std::vector<float> ResampleMono(const AudioBuffer& audio,
                                              std::uint32_t output_sample_rate);

// Mono IEEE float32 WAV of samples at sample_rate (8000..192000 Hz). Every
// sample is stored bit for bit; DecodeWav returns the same values. Throws
// std::invalid_argument for an empty or oversized input, another rate, or a
// non-finite sample.
[[nodiscard]] std::vector<std::byte> EncodeMonoFloatWav(
    std::span<const float> samples, std::uint32_t sample_rate);

[[nodiscard]] std::vector<float> ResampleMono16k(const AudioBuffer& audio);

// Audio for one AsrRunner::Transcribe call at the provider's input rate,
// resampled once from the decoded audio's own rate. At 16000 Hz it fills
// pcm16k; at any other rate a mono float32 WAV in wav (EncodeMonoFloatWav).
// The other field stays empty. samples counts the mono samples at that rate.
struct TranscriptionAudio {
  std::vector<float> pcm16k;
  std::vector<std::byte> wav;
  std::size_t samples{0};
};

// Throws std::invalid_argument for invalid audio, a rate outside 8000..192000
// Hz, or a resampled sample that is not finite.
[[nodiscard]] TranscriptionAudio ResampleForTranscription(
    const AudioBuffer& audio, std::uint32_t input_sample_rate);

}  // namespace gufo::server

#endif  // GUFO_SERVER_AUDIO_BUFFER_HPP_
