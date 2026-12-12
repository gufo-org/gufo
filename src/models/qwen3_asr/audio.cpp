#include "src/models/qwen3_asr/audio.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gufo/ext/audio.hpp"

namespace gufo::models::qwen3_asr {
namespace {

constexpr std::uint64_t kMaximumSeconds = static_cast<std::uint64_t>(30U) * 60U;
constexpr std::size_t kFrequencyBins = kAudioFftSize / 2U + 1U;
constexpr std::size_t kCenterPadding = kAudioFftSize / 2U;
constexpr std::size_t kAudioChunkFrames = 100U;
constexpr std::size_t kAudioChunkTokens = 13U;

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

// PCM and float WAV keep the strict reader they have always used, so their
// samples, and therefore transcripts, do not change.
constexpr core::AudioLimits kWavLimits{
    .max_channels = 8,
    .max_sample_rate = 192000,
    .max_seconds = kMaximumSeconds,
    .max_pcm_bits = 32,
};

// Everything else the shared decoder reads: FLAC, MP3, Ogg and WebM Vorbis
// and Opus, MP4/M4A AAC, ALAC and Opus, ADTS AAC, and 8-bit, float64, A-law,
// mu-law and ADPCM WAV. ASR only needs mono, so the channels are mixed down
// while decoding instead of being held until resampling.
constexpr core::AudioLimits kEncodedLimits{
    .formats = core::AudioFormats::kAll,
    .max_channels = kWavLimits.max_channels,
    .max_sample_rate = kWavLimits.max_sample_rate,
    .max_seconds = kWavLimits.max_seconds,
    .downmix_mono = true,
};

std::string_view AudioMessage(core::AudioStatus status) {
  switch (status) {
    case core::AudioStatus::kUnrecognized:
    case core::AudioStatus::kUnsupportedCodec:
    case core::AudioStatus::kUnsupportedLayout:
      return "Qwen3-ASR input must be WAV, FLAC, MP3, Ogg, WebM or M4A";
    case core::AudioStatus::kMalformedHeader:
      return "Qwen3-ASR audio header is invalid";
    case core::AudioStatus::kOutOfBounds:
      return "Qwen3-ASR audio must have 1 to 8 channels and at most 192 kHz";
    case core::AudioStatus::kNoAudio:
      return "Qwen3-ASR audio contains no samples";
    case core::AudioStatus::kTooLong:
      return "Qwen3-ASR audio must be at most 30 minutes";
    case core::AudioStatus::kTruncated:
      return "Qwen3-ASR audio is truncated";
    case core::AudioStatus::kNonFinite:
      return "Qwen3-ASR audio contains non-finite samples";
    case core::AudioStatus::kStopped:
      break;
  }
  return "Qwen3-ASR audio could not be decoded";
}

AudioBuffer ToBuffer(core::DecodedAudio audio) {
  return AudioBuffer{
      .sample_rate = audio.sample_rate,
      .channels = audio.channels,
      .samples = std::move(audio.samples),
  };
}

AudioBuffer DecodeAudioBytes(std::span<const std::byte> bytes) {
  try {
    return ToBuffer(core::DecodeAudio(bytes, kWavLimits));
  } catch (const core::AudioError& error) {
    // Only a container, codec or sample width the strict reader does not
    // take goes on to the shared decoder; a WAV it rejected for any other
    // reason, such as its length, would be rejected there too.
    if (error.status() != core::AudioStatus::kUnrecognized &&
        error.status() != core::AudioStatus::kUnsupportedCodec &&
        error.status() != core::AudioStatus::kUnsupportedLayout) {
      throw std::invalid_argument(std::string(AudioMessage(error.status())));
    }
  }
  try {
    return ToBuffer(core::DecodeAudio(bytes, kEncodedLimits));
  } catch (const core::AudioError& error) {
    throw std::invalid_argument(std::string(AudioMessage(error.status())));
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

double HertzToSlaneyMel(double hertz) {
  constexpr double kMinLogHertz = 1000.0;
  constexpr double kMinLogMel = 15.0;
  const double kLogStep = 27.0 / std::log(6.4);
  if (hertz >= kMinLogHertz) {
    return kMinLogMel + std::log(hertz / kMinLogHertz) * kLogStep;
  }
  return 3.0 * hertz / 200.0;
}

double SlaneyMelToHertz(double mel) {
  constexpr double kMinLogHertz = 1000.0;
  constexpr double kMinLogMel = 15.0;
  const double kLogStep = std::log(6.4) / 27.0;
  if (mel >= kMinLogMel) {
    return kMinLogHertz * std::exp(kLogStep * (mel - kMinLogMel));
  }
  return 200.0 * mel / 3.0;
}

using MelFilterbank = std::array<float, kFrequencyBins * kAudioMelBins>;

MelFilterbank MakeMelFilterbank() {
  std::array<double, kAudioMelBins + 2U> filter_frequencies{};
  const double minimum_mel = HertzToSlaneyMel(0.0);
  const double maximum_mel =
      HertzToSlaneyMel(static_cast<double>(kAudioSampleRate) / 2.0);
  for (std::size_t index = 0; index < filter_frequencies.size(); ++index) {
    const double mel =
        minimum_mel + (maximum_mel - minimum_mel) * static_cast<double>(index) /
                          static_cast<double>(kAudioMelBins + 1U);
    filter_frequencies[index] = SlaneyMelToHertz(mel);
  }

  MelFilterbank result{};
  for (std::size_t bin = 0; bin < kFrequencyBins; ++bin) {
    const double frequency = (static_cast<double>(kAudioSampleRate) / 2.0) *
                             static_cast<double>(bin) /
                             static_cast<double>(kFrequencyBins - 1U);
    for (std::size_t mel = 0; mel < kAudioMelBins; ++mel) {
      const double left = filter_frequencies[mel];
      const double center = filter_frequencies[mel + 1U];
      const double right = filter_frequencies[mel + 2U];
      const double lower = (frequency - left) / (center - left);
      const double upper = (right - frequency) / (right - center);
      const double triangle = std::max(0.0, std::min(lower, upper));
      const double slaney_normalization = 2.0 / (right - left);
      result[bin * kAudioMelBins + mel] =
          static_cast<float>(triangle * slaney_normalization);
    }
  }
  return result;
}

struct DftTable {
  std::array<float, kFrequencyBins * kAudioFftSize> real{};
  std::array<float, kFrequencyBins * kAudioFftSize> imaginary{};
};

DftTable MakeDftTable() {
  DftTable result;
  for (std::size_t bin = 0; bin < kFrequencyBins; ++bin) {
    for (std::size_t sample = 0; sample < kAudioFftSize; ++sample) {
      const double window =
          0.5 -
          0.5 * std::cos(2.0 * std::numbers::pi * static_cast<double>(sample) /
                         static_cast<double>(kAudioFftSize));
      const double phase = -2.0 * std::numbers::pi *
                           static_cast<double>(bin * sample) /
                           static_cast<double>(kAudioFftSize);
      const std::size_t index = bin * kAudioFftSize + sample;
      result.real[index] = static_cast<float>(window * std::cos(phase));
      result.imaginary[index] = static_cast<float>(window * std::sin(phase));
    }
  }
  return result;
}

/// Splits `count` items across the available cores and runs `body(begin, end)`
/// on each contiguous range. Ranges never overlap and each range keeps its
/// items in ascending order, so any per-item computation stays bit-identical to
/// the serial loop.
template<typename Body>
void ForEachRange(std::size_t count, const Body& body) {
  const unsigned int cores = std::max(1U, std::thread::hardware_concurrency());
  const std::size_t workers =
      std::min<std::size_t>(cores, std::max<std::size_t>(1U, count));
  if (workers <= 1U) {
    body(0U, count);
    return;
  }
  const std::size_t span = (count + workers - 1U) / workers;
  std::vector<std::thread> threads;
  threads.reserve(workers - 1U);
  for (std::size_t worker = 1U; worker < workers; ++worker) {
    const std::size_t begin = worker * span;
    if (begin >= count) {
      break;
    }
    threads.emplace_back([&body, begin, end = std::min(begin + span, count)] {
      body(begin, end);
    });
  }
  body(0U, std::min(span, count));
  for (std::thread& thread : threads) {
    thread.join();
  }
}

constexpr std::int64_t kResamplerRadius = 24;
constexpr std::size_t kResamplerTaps =
    2U * static_cast<std::size_t>(kResamplerRadius);

/// One windowed-sinc resampler tap set for a single fractional output phase.
struct ResamplerPhase {
  std::array<double, kResamplerTaps> weights{};
  std::array<std::int64_t, kResamplerTaps> offsets{};
  std::size_t taps{0U};
  double normalization{0.0};
};

}  // namespace

bool DecodeWav(std::span<const std::byte> bytes, AudioBuffer* output,
               std::string* error) {
  if (output == nullptr) {
    SetError(error, "Qwen3-ASR audio output must not be null");
    return false;
  }
  *output = {};
  try {
    *output = DecodeAudioBytes(bytes);
    return true;
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return false;
  }
}

std::vector<float> ResampleMono16k(const AudioBuffer& audio) {
  if (audio.sample_rate == 0U || audio.channels == 0U ||
      audio.samples.empty() || audio.samples.size() % audio.channels != 0U) {
    throw std::invalid_argument("Qwen3-ASR audio buffer is invalid");
  }
  const std::size_t input_frames = audio.samples.size() / audio.channels;
  std::vector<float> mono(input_frames, 0.0F);
  for (std::size_t frame = 0; frame < input_frames; ++frame) {
    double sum = 0.0;
    for (std::uint32_t channel = 0; channel < audio.channels; ++channel) {
      sum += audio.samples[frame * audio.channels + channel];
    }
    mono[frame] = static_cast<float>(sum / audio.channels);
  }
  if (audio.sample_rate == kAudioSampleRate) {
    return mono;
  }

  // A compact windowed-sinc converter avoids folding ultrasonic energy into
  // the speech band when validating 24 kHz Qwen3-TTS output. The 16 kHz
  // reference path above intentionally remains an exact copy.
  const std::size_t output_frames = static_cast<std::size_t>(
      (static_cast<std::uint64_t>(input_frames) * kAudioSampleRate +
       audio.sample_rate - 1U) /
      audio.sample_rate);
  std::vector<float> result(output_frames, 0.0F);
  const double scale = static_cast<double>(audio.sample_rate) /
                       static_cast<double>(kAudioSampleRate);
  const double cutoff =
      std::min(1.0, static_cast<double>(kAudioSampleRate) /
                        static_cast<double>(audio.sample_rate));
  // Each tap weight depends only on `position - source`, and with
  // `source = floor(position) + tap` that difference is the correctly-rounded
  // value of `frac - tap` where `frac = position - floor(position)`. Two output
  // frames with a bit-identical `frac` therefore produce bit-identical weights,
  // so the 48 sine and cosine evaluations per output frame collapse to one
  // evaluation per distinct fractional phase. A rate that is an exact multiple
  // of 16 kHz has a single phase; 44.1 kHz has 160.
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

LogMelFeatures ComputeLogMelFeatures(std::span<const float> waveform) {
  if (waveform.size() <= kCenterPadding) {
    throw std::invalid_argument(
        "Qwen3-ASR input is too short for reflected STFT padding");
  }
  if (waveform.size() >
      static_cast<std::size_t>(kMaximumSeconds) * kAudioSampleRate) {
    throw std::length_error("Qwen3-ASR input must be at most 30 minutes");
  }
  if (!std::all_of(waveform.begin(), waveform.end(),
                   [](float value) { return std::isfinite(value); })) {
    throw std::invalid_argument("Qwen3-ASR input contains non-finite samples");
  }

  std::vector<float> padded(waveform.size() + 2U * kCenterPadding);
  for (std::size_t index = 0; index < padded.size(); ++index) {
    const std::int64_t source =
        ReflectIndex(static_cast<std::int64_t>(index) -
                         static_cast<std::int64_t>(kCenterPadding),
                     static_cast<std::int64_t>(waveform.size()));
    padded[index] = waveform[static_cast<std::size_t>(source)];
  }

  const std::size_t stft_frames =
      1U + (padded.size() - kAudioFftSize) / kAudioHopLength;
  // WhisperFeatureExtractor intentionally drops the final centered STFT bin.
  const std::size_t frames = stft_frames - 1U;
  // The windowed DFT is the dominant cost of the request's CPU work: 201 bins
  // times 400 samples per frame, times about a hundred frames per audio second.
  // Frames are independent and each frame keeps its own accumulation order, so
  // spreading them across cores is bit-identical to the serial loop.
  std::vector<float> power(kFrequencyBins * frames, 0.0F);
  static const DftTable dft = MakeDftTable();
  ForEachRange(frames, [&](std::size_t begin, std::size_t end) {
    for (std::size_t frame = begin; frame < end; ++frame) {
      const float* samples = padded.data() + frame * kAudioHopLength;
      for (std::size_t bin = 0; bin < kFrequencyBins; ++bin) {
        double real = 0.0;
        double imaginary = 0.0;
        const std::size_t table_offset = bin * kAudioFftSize;
        for (std::size_t sample = 0; sample < kAudioFftSize; ++sample) {
          real += static_cast<double>(samples[sample]) *
                  dft.real[table_offset + sample];
          imaginary += static_cast<double>(samples[sample]) *
                       dft.imaginary[table_offset + sample];
        }
        power[bin * frames + frame] =
            static_cast<float>(real * real + imaginary * imaginary);
      }
    }
  });

  static const MelFilterbank filters = MakeMelFilterbank();
  LogMelFeatures result;
  result.frames = frames;
  result.values.resize(kAudioMelBins * frames);
  // Mel bands are independent too, and the running maximum is
  // order-independent, so each worker keeps a private maximum that is combined
  // afterwards.
  std::vector<float> worker_maxima(kAudioMelBins,
                                   -std::numeric_limits<float>::infinity());
  ForEachRange(kAudioMelBins, [&](std::size_t begin, std::size_t end) {
    for (std::size_t mel = begin; mel < end; ++mel) {
      float band_maximum = -std::numeric_limits<float>::infinity();
      for (std::size_t frame = 0; frame < frames; ++frame) {
        float sum = 0.0F;
        for (std::size_t bin = 0; bin < kFrequencyBins; ++bin) {
          sum +=
              filters[bin * kAudioMelBins + mel] * power[bin * frames + frame];
        }
        const float value = std::log10(std::max(sum, 1.0e-10F));
        result.values[mel * frames + frame] = value;
        band_maximum = std::max(band_maximum, value);
      }
      worker_maxima[mel] = band_maximum;
    }
  });
  float maximum = -std::numeric_limits<float>::infinity();
  for (const float value : worker_maxima) {
    maximum = std::max(maximum, value);
  }
  const float floor = maximum - 8.0F;
  for (float& value : result.values) {
    value = (std::max(value, floor) + 4.0F) / 4.0F;
  }
  return result;
}

std::size_t AudioEmbeddingTokenCount(std::size_t feature_frames) {
  if (feature_frames == 0U) {
    throw std::invalid_argument(
        "Qwen3-ASR audio token count requires log-mel frames");
  }
  const std::size_t chunks = 1U + (feature_frames - 1U) / kAudioChunkFrames;
  const std::size_t tail_frames =
      feature_frames - (chunks - 1U) * kAudioChunkFrames;
  const std::size_t tail_tokens = (tail_frames + 7U) / 8U;
  if (chunks - 1U > (std::numeric_limits<std::size_t>::max() - tail_tokens) /
                        kAudioChunkTokens) {
    throw std::overflow_error("Qwen3-ASR audio token count overflow");
  }
  return (chunks - 1U) * kAudioChunkTokens + tail_tokens;
}

std::size_t AudioSamplesForTokenBudget(std::size_t tokens) {
  if (tokens == 0) {
    return 0;
  }
  std::size_t low = 0;
  std::size_t high = 1200 * kAudioSampleRate / kAudioHopLength;
  while (low < high) {
    const std::size_t middle = low + (high - low + 1) / 2;
    if (AudioEmbeddingTokenCount(middle) <= tokens) {
      low = middle;
    } else {
      high = middle - 1;
    }
  }
  return std::min<std::size_t>((low + 1) * kAudioHopLength - 1,
                               1200 * kAudioSampleRate);
}

std::vector<AudioChunk> SplitAudio(std::span<const float> waveform,
                                   std::size_t maximum_samples) {
  if (!waveform.empty() && waveform.size() <= maximum_samples)
    return {{0, waveform.size()}};
  if (waveform.empty() || maximum_samples < kAudioSampleRate / 2) {
    throw std::invalid_argument("Qwen3-ASR audio chunk capacity is too small");
  }
  std::vector<AudioChunk> chunks;
  std::size_t offset = 0;
  const std::size_t search =
      std::min<std::size_t>(5 * kAudioSampleRate, maximum_samples / 4);
  constexpr std::size_t window = kAudioSampleRate / 10;
  while (waveform.size() - offset > maximum_samples) {
    const std::size_t right = offset + maximum_samples;
    const std::size_t left = right - 2 * search;
    double sum = 0;
    for (std::size_t i = left; i < left + window; ++i) {
      sum += std::abs(waveform[i]);
    }
    double minimum = sum;
    std::size_t best = left;
    for (std::size_t i = left + window; i < right; ++i) {
      sum += static_cast<double>(std::abs(waveform[i])) -
             std::abs(waveform[i - window]);
      if (sum < minimum) {
        minimum = sum;
        best = i - window + 1;
      }
    }
    std::size_t boundary = best;
    for (std::size_t i = best + 1; i < best + window; ++i) {
      if (std::abs(waveform[i]) < std::abs(waveform[boundary])) {
        boundary = i;
      }
    }
    chunks.push_back({offset, boundary - offset});
    offset = boundary;
  }
  chunks.push_back({offset, waveform.size() - offset});
  return chunks;
}

}  // namespace gufo::models::qwen3_asr
