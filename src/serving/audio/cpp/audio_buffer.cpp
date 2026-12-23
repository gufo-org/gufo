#include "src/serving/audio/cpp/audio_buffer.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "src/formats/audio_decode/cpp/audio.hpp"
#include "src/formats/base64/cpp/base64.hpp"

namespace gufo::server {
namespace {

constexpr std::size_t kMaximumEncodedBytes = 12U << 20U;
constexpr std::int64_t kResamplerRadius = 24;
constexpr std::size_t kResamplerTaps =
    2U * static_cast<std::size_t>(kResamplerRadius);

struct ResamplerPhase {
  std::array<double, kResamplerTaps> weights{};
  std::array<std::int64_t, kResamplerTaps> offsets{};
  std::size_t taps{0U};
  double normalization{0.0};
};

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

std::int64_t ReflectIndex(std::int64_t index, std::int64_t length) {
  if (length <= 1) {
    return 0;
  }
  while (index < 0 || index >= length) {
    index = index < 0 ? -index : 2 * length - index - 2;
  }
  return index;
}

std::vector<std::byte> DecodeBase64(std::string_view encoded) {
  constexpr std::string_view prefix = "data:audio/wav;base64,";
  if (encoded.starts_with(prefix)) {
    encoded.remove_prefix(prefix.size());
  }
  if (encoded.empty() || encoded.size() > kMaximumEncodedBytes ||
      encoded.size() % 4 != 0) {
    throw std::invalid_argument("reference audio base64 is invalid");
  }
  // Nonzero bits under the padding are accepted here.
  std::vector<std::byte> output;
  switch (core::DecodeBase64(encoded, {.canonical = false}, output)) {
    case core::Base64Status::kOk:
      return output;
    case core::Base64Status::kPadding:
    case core::Base64Status::kAfterPadding:
      throw std::invalid_argument("reference audio base64 padding is invalid");
    case core::Base64Status::kLength:
    case core::Base64Status::kCharacter:
    case core::Base64Status::kNonCanonical:
    case core::Base64Status::kTooLong:
      break;
  }
  throw std::invalid_argument("reference audio base64 is invalid");
}

std::string_view WavMessage(core::AudioStatus status) {
  switch (status) {
    case core::AudioStatus::kUnrecognized:
      return "reference audio must be a RIFF WAV";
    case core::AudioStatus::kMalformedHeader:
      return "reference WAV fmt is invalid";
    case core::AudioStatus::kUnsupportedCodec:
    case core::AudioStatus::kOutOfBounds:
    case core::AudioStatus::kNoAudio:
      return "reference WAV format is unsupported";
    case core::AudioStatus::kUnsupportedLayout:
      return "supports PCM16 or float32 interleaved WAV";
    case core::AudioStatus::kTooLong:
      return "reference WAV must be at most 30 seconds";
    case core::AudioStatus::kTruncated:
      return "reference WAV is truncated";
    case core::AudioStatus::kNonFinite:
      return "reference WAV contains non-finite samples";
    case core::AudioStatus::kStopped:
      break;
  }
  return "reference WAV could not be decoded";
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

// The strict reader Qwen3-ASR has always used for PCM and float WAV, so the
// samples of those files, and therefore their transcripts, do not change.
constexpr std::uint64_t kMaximumTranscriptionSeconds =
    static_cast<std::uint64_t>(30U) * 60U;
constexpr core::AudioLimits kTranscriptionWavLimits{
    .max_channels = 8,
    .max_sample_rate = 192000,
    .max_seconds = kMaximumTranscriptionSeconds,
    .max_pcm_bits = 32,
};
// Everything else the shared decoder reads. Transcription only needs mono,
// so the channels are mixed down while decoding.
constexpr core::AudioLimits kTranscriptionEncodedLimits{
    .formats = core::AudioFormats::kAll,
    .max_channels = kTranscriptionWavLimits.max_channels,
    .max_sample_rate = kTranscriptionWavLimits.max_sample_rate,
    .max_seconds = kTranscriptionWavLimits.max_seconds,
    .downmix_mono = true,
};

std::string_view TranscriptionMessage(core::AudioStatus status) {
  switch (status) {
    case core::AudioStatus::kUnrecognized:
    case core::AudioStatus::kUnsupportedCodec:
    case core::AudioStatus::kUnsupportedLayout:
      return "audio must be WAV, FLAC, MP3, Ogg Vorbis, Ogg Opus, WebM or M4A";
    case core::AudioStatus::kMalformedHeader:
      return "audio header is invalid";
    case core::AudioStatus::kOutOfBounds:
      return "audio must have 1 to 8 channels and at most 192 kHz";
    case core::AudioStatus::kNoAudio:
      return "audio contains no samples";
    case core::AudioStatus::kTooLong:
      return "audio must be at most 30 minutes";
    case core::AudioStatus::kTruncated:
      return "audio is truncated";
    case core::AudioStatus::kNonFinite:
      return "audio contains non-finite samples";
    case core::AudioStatus::kStopped:
      return "audio decoding was cancelled";
  }
  return "audio could not be decoded";
}

AudioBuffer ToBuffer(core::DecodedAudio audio) {
  return AudioBuffer{
      .sample_rate = audio.sample_rate,
      .channels = audio.channels,
      .samples = std::move(audio.samples),
  };
}

}  // namespace

bool DecodeTranscriptionAudio(std::span<const std::byte> bytes,
                              const std::function<bool()>& should_stop,
                              AudioBuffer* output, std::string* error,
                              std::uint64_t maximum_seconds) {
  *output = {};
  if (maximum_seconds == 0) {
    SetError(error, "maximum transcription duration must be positive");
    return false;
  }
  const auto fail = [&](core::AudioStatus status) {
    if (status == core::AudioStatus::kTooLong &&
        maximum_seconds != kMaximumTranscriptionSeconds)
      SetError(error, "audio must be at most " +
                          std::to_string(maximum_seconds) + " seconds");
    else
      SetError(error, std::string(TranscriptionMessage(status)));
    return false;
  };
  auto wav_limits = kTranscriptionWavLimits;
  auto encoded_limits = kTranscriptionEncodedLimits;
  wav_limits.max_seconds = maximum_seconds;
  encoded_limits.max_seconds = maximum_seconds;
  try {
    *output = ToBuffer(core::DecodeAudio(bytes, wav_limits, should_stop));
    return true;
  } catch (const core::AudioError& audio_error) {
    // Only a container, codec or sample width the strict reader does not
    // take goes on to the shared decoder; a WAV it rejected for any other
    // reason, such as its length, would be rejected there too.
    if (audio_error.status() != core::AudioStatus::kUnrecognized &&
        audio_error.status() != core::AudioStatus::kUnsupportedCodec &&
        audio_error.status() != core::AudioStatus::kUnsupportedLayout) {
      return fail(audio_error.status());
    }
  }
  try {
    *output = ToBuffer(core::DecodeAudio(bytes, encoded_limits, should_stop));
    return true;
  } catch (const core::AudioError& audio_error) {
    return fail(audio_error.status());
  }
}

bool DecodeWav(std::span<const std::byte> bytes, AudioBuffer* output,
               std::string* error) {
  if (output == nullptr) {
    SetError(error, "audio output must not be null");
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

bool DecodeBase64Wav(std::string_view encoded, AudioBuffer* output,
                     std::string* error) {
  if (output == nullptr) {
    SetError(error, "reference audio output must not be null");
    return false;
  }
  *output = {};
  try {
    const std::vector<std::byte> bytes = DecodeBase64(encoded);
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
    throw std::invalid_argument("audio buffer is invalid");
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
  if (audio.sample_rate == output_sample_rate) {
    return mono;
  }
  const std::size_t output_frames = static_cast<std::size_t>(
      (static_cast<std::uint64_t>(input_frames) * output_sample_rate +
       audio.sample_rate - 1) /
      audio.sample_rate);
  std::vector<float> result(output_frames, 0.0F);
  const double scale = static_cast<double>(audio.sample_rate) /
                       static_cast<double>(output_sample_rate);
  const double cutoff =
      std::min(1.0, static_cast<double>(output_sample_rate) /
                        static_cast<double>(audio.sample_rate));
  std::unordered_map<std::uint64_t, ResamplerPhase> phases;
  for (std::size_t frame = 0; frame < output_frames; ++frame) {
    const double position = static_cast<double>(frame) * scale;
    const auto center = static_cast<std::int64_t>(std::floor(position));
    const double fraction = position - static_cast<double>(center);
    const std::uint64_t key = std::bit_cast<std::uint64_t>(fraction);

    auto entry = phases.find(key);
    if (entry == phases.end()) {
      ResamplerPhase phase_taps;
      for (std::int64_t tap = -kResamplerRadius + 1; tap <= kResamplerRadius;
           ++tap) {
        const double distance = position - static_cast<double>(center + tap);
        const double window_position =
            std::abs(distance) / static_cast<double>(kResamplerRadius);
        if (window_position >= 1.0) {
          continue;
        }
        const double phase = std::numbers::pi * cutoff * distance;
        const double sinc = phase == 0.0 ? 1.0 : std::sin(phase) / phase;
        const double window =
            0.5 + 0.5 * std::cos(std::numbers::pi * window_position);
        const double weight = cutoff * sinc * window;
        phase_taps.offsets[phase_taps.taps] = tap;
        phase_taps.weights[phase_taps.taps] = weight;
        ++phase_taps.taps;
        phase_taps.normalization += weight;
      }
      entry = phases.emplace(key, phase_taps).first;
    }

    const ResamplerPhase& phase_taps = entry->second;
    double weighted = 0.0;
    for (std::size_t tap = 0; tap < phase_taps.taps; ++tap) {
      const std::int64_t reflected =
          ReflectIndex(center + phase_taps.offsets[tap],
                       static_cast<std::int64_t>(input_frames));
      weighted +=
          static_cast<double>(mono[static_cast<std::size_t>(reflected)]) *
          phase_taps.weights[tap];
    }
    result[frame] =
        phase_taps.normalization == 0.0
            ? 0.0F
            : static_cast<float>(weighted / phase_taps.normalization);
  }
  return result;
}

std::vector<std::byte> EncodeMonoFloatWav(std::span<const float> samples,
                                          std::uint32_t sample_rate) {
  if (sample_rate < 8000 || sample_rate > 192000 || samples.empty() ||
      samples.size() > (std::numeric_limits<std::uint32_t>::max() - 36U) / 4U) {
    throw std::invalid_argument("invalid mono float WAV dimensions");
  }
  std::vector<std::byte> bytes(44U + samples.size() * 4U);
  const auto tag = [&](std::size_t offset, std::string_view text) {
    for (std::size_t i = 0; i < text.size(); ++i)
      bytes[offset + i] = static_cast<std::byte>(text[i]);
  };
  const auto put = [&](std::size_t offset, std::uint32_t value,
                       unsigned width) {
    for (unsigned i = 0; i < width; ++i)
      bytes[offset + i] = static_cast<std::byte>((value >> (8U * i)) & 0xFFU);
  };
  const auto payload = static_cast<std::uint32_t>(samples.size() * 4U);
  tag(0, "RIFF");
  put(4, 36U + payload, 4);
  tag(8, "WAVEfmt ");
  put(16, 16, 4);
  put(20, 3, 2);  // WAVE_FORMAT_IEEE_FLOAT
  put(22, 1, 2);
  put(24, sample_rate, 4);
  put(28, sample_rate * 4U, 4);
  put(32, 4, 2);
  put(34, 32, 2);
  tag(36, "data");
  put(40, payload, 4);
  for (std::size_t i = 0; i < samples.size(); ++i) {
    if (!std::isfinite(samples[i]))
      throw std::invalid_argument("mono float WAV sample is not finite");
    put(44U + i * 4U, std::bit_cast<std::uint32_t>(samples[i]), 4);
  }
  return bytes;
}

std::vector<float> ResampleMono16k(const AudioBuffer& audio) {
  return ResampleMono(audio, 16000);
}

TranscriptionAudio ResampleForTranscription(const AudioBuffer& audio,
                                            std::uint32_t input_sample_rate) {
  TranscriptionAudio result;
  result.pcm16k = ResampleMono(audio, input_sample_rate);
  result.samples = result.pcm16k.size();
  if (input_sample_rate != 16000) {
    result.wav = EncodeMonoFloatWav(result.pcm16k, input_sample_rate);
    result.pcm16k = {};
  }
  return result;
}

}  // namespace gufo::server
