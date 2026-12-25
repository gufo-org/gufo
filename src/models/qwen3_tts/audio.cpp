#include "src/models/qwen3_tts/audio.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gufo/ext/audio.hpp"
#include "gufo/ext/experimental/audio_resample.hpp"

namespace gufo::models::qwen3_tts {
namespace {

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

std::string_view WavMessage(core::AudioStatus status) {
  switch (status) {
    case core::AudioStatus::kUnrecognized:
      return "Qwen3-TTS reference audio must be a RIFF WAV";
    case core::AudioStatus::kMalformedHeader:
      return "Qwen3-TTS reference WAV fmt is invalid";
    case core::AudioStatus::kUnsupportedCodec:
    case core::AudioStatus::kOutOfBounds:
    case core::AudioStatus::kNoAudio:
      return "Qwen3-TTS reference WAV format is unsupported";
    case core::AudioStatus::kUnsupportedLayout:
      return "Qwen3-TTS supports PCM16 or float32 interleaved WAV";
    case core::AudioStatus::kTooLong:
      return "Qwen3-TTS reference WAV must be at most 30 seconds";
    case core::AudioStatus::kTruncated:
      return "Qwen3-TTS reference WAV is truncated";
    case core::AudioStatus::kNonFinite:
      return "Qwen3-TTS reference WAV contains non-finite samples";
    case core::AudioStatus::kStopped:
      break;
  }
  return "Qwen3-TTS reference WAV could not be decoded";
}

AudioBuffer DecodeWavBytes(std::span<const std::byte> bytes) {
  try {
    core::DecodedAudio wav = core::DecodeAudio(bytes, core::AudioLimits{});
    return AudioBuffer{
        .sample_rate = wav.sample_rate,
        .channels = wav.channels,
        .samples = std::move(wav.samples),
    };
  } catch (const core::AudioError& error) {
    throw std::invalid_argument(std::string(WavMessage(error.status())));
  }
}

}  // namespace

bool DecodeWav(std::span<const std::byte> bytes, AudioBuffer* output,
               std::string* error) {
  if (output == nullptr) {
    SetError(error, "Qwen3-TTS reference audio output must not be null");
    return false;
  }
  *output = {};
  try {
    *output = DecodeWavBytes(bytes);
    return true;
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return false;
  }
}

std::vector<float> ResampleMono(const AudioBuffer& audio,
                                std::uint32_t output_sample_rate) {
  if (audio.sample_rate == 0 || audio.channels == 0 || audio.samples.empty() ||
      audio.samples.size() % audio.channels != 0 || output_sample_rate == 0) {
    throw std::invalid_argument("Qwen3-TTS audio buffer is invalid");
  }
  const std::size_t input_frames = audio.samples.size() / audio.channels;
  std::vector<float> mono(input_frames, 0.0F);
  for (std::size_t frame = 0; frame < input_frames; ++frame) {
    double sum = 0.0;
    for (std::uint32_t channel = 0; channel < audio.channels; ++channel) {
      sum += audio.samples[frame * audio.channels + channel];
    }
    mono[frame] = static_cast<float>(sum / static_cast<double>(audio.channels));
  }
  return core::ResampleWindowedSinc(std::move(mono), audio.sample_rate,
                                    output_sample_rate);
}

std::size_t SpeechFrames(const AudioBuffer& audio) {
  // 1920 samples at 24 kHz, which is 12.5 frames per second. Rounding up the
  // resampled length and then the frames gives the same as rounding up once.
  if (audio.sample_rate == 0 || audio.channels == 0) {
    return 0;
  }
  const std::uint64_t samples = audio.samples.size() / audio.channels;
  const std::uint64_t scaled = std::uint64_t{2} * audio.sample_rate;
  return static_cast<std::size_t>(((samples * 25) + scaled - 1) / scaled);
}

}  // namespace gufo::models::qwen3_tts
