#include "src/models/qwen3_asr/audio.hpp"

#include <algorithm>
#include <array>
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
#include <utility>
#include <vector>

#include "gufo/ext/audio.hpp"
#include "gufo/ext/experimental/audio_resample.hpp"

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

/// The filters are triangles: each mel band covers only a few adjacent bins.
struct MelBand {
  std::size_t begin{0U};
  std::size_t end{0U};
};

std::array<MelBand, kAudioMelBins> MakeMelBands(const MelFilterbank& filters) {
  std::array<MelBand, kAudioMelBins> bands{};
  for (std::size_t mel = 0; mel < kAudioMelBins; ++mel) {
    MelBand& band = bands[mel];
    for (std::size_t bin = 0; bin < kFrequencyBins; ++bin) {
      if (filters[bin * kAudioMelBins + mel] != 0.0F) {
        band.begin = band.end == 0U ? bin : band.begin;
        band.end = bin + 1U;
      }
    }
  }
  return bands;
}

// The DFT sums a block of outputs, one per lane, over all samples before it
// goes on to the next block, so that the sums stay in registers.
constexpr std::size_t kDftLanes = 8U;
constexpr std::size_t kDftBlockVectors = 17U;
constexpr std::size_t kDftBlockOutputs = kDftBlockVectors * kDftLanes;
constexpr std::size_t kDftBlocks = 3U;
constexpr std::size_t kDftOutputs = kDftBlocks * kDftBlockOutputs;
static_assert(kDftOutputs >= 2U * kFrequencyBins);

using DftSums = std::array<double, kDftOutputs>;

struct DftTable {
  /// Real parts of all bins, then imaginary parts: [block][sample][output].
  std::array<float, kDftOutputs * kAudioFftSize> values{};

  float& At(std::size_t output, std::size_t sample) {
    const std::size_t block = output / kDftBlockOutputs;
    return values[(block * kAudioFftSize + sample) * kDftBlockOutputs +
                  output % kDftBlockOutputs];
  }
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
      result.At(bin, sample) = static_cast<float>(window * std::cos(phase));
      result.At(kFrequencyBins + bin, sample) =
          static_cast<float>(window * std::sin(phase));
    }
  }
  return result;
}

/// The windowed DFT of one frame. Each output adds its products in sample
/// order, and a product of two floats is exact in double, so neither the lane
/// count nor a fused multiply-add changes a bit.
[[gnu::always_inline]] inline void SumDft(const DftTable& table,
                                          const float* samples, DftSums& sums) {
  using Doubles = double __attribute__((vector_size(kDftLanes * 8U)));
  using Floats = float __attribute__((vector_size(kDftLanes * 4U)));
  const float* row = table.values.data();
  for (std::size_t block = 0; block < kDftBlocks; ++block) {
    Doubles totals[kDftBlockVectors] = {};
    for (std::size_t sample = 0; sample < kAudioFftSize; ++sample) {
      const double value = samples[sample];
      for (Doubles& total : totals) {
        Floats factors;
        std::memcpy(&factors, row, sizeof(factors));
        total += value * __builtin_convertvector(factors, Doubles);
        row += kDftLanes;
      }
    }
    std::memcpy(sums.data() + block * kDftBlockOutputs, totals, sizeof(totals));
  }
}

#if defined(__x86_64__)
__attribute__((target("avx512f"))) void ComputeDftAvx512(const DftTable& table,
                                                         const float* samples,
                                                         DftSums& sums) {
  SumDft(table, samples, sums);
}
#endif

void ComputeDft(const DftTable& table, const float* samples, DftSums& sums) {
#if defined(__x86_64__)
  static const bool has_avx512f = __builtin_cpu_supports("avx512f");
  if (has_avx512f) {
    ComputeDftAvx512(table, samples, sums);
    return;
  }
#endif
  SumDft(table, samples, sums);
}

/// Splits `count` items across the available cores and runs `body(begin, end)`
/// on each contiguous range, with at least `grain` items to pay for a thread.
/// Ranges never overlap and each range keeps its items in ascending order, so
/// any per-item computation stays bit-identical to the serial loop.
template<typename Body>
void ForEachRange(std::size_t count, std::size_t grain, const Body& body) {
  const unsigned int cores = std::max(1U, std::thread::hardware_concurrency());
  const std::size_t workers =
      std::min<std::size_t>(cores, std::max<std::size_t>(1U, count / grain));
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
  // A compact windowed-sinc converter avoids folding ultrasonic energy into
  // the speech band when validating 24 kHz Qwen3-TTS output. The 16 kHz
  // reference path intentionally remains an exact copy.
  return core::ResampleWindowedSinc(std::move(mono), audio.sample_rate,
                                    kAudioSampleRate);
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

  // Longer than the padding, so each side reflects only once.
  std::vector<float> padded;
  padded.reserve(waveform.size() + 2U * kCenterPadding);
  const auto head = waveform.subspan(1U, kCenterPadding);
  padded.assign(head.rbegin(), head.rend());
  padded.insert(padded.end(), waveform.begin(), waveform.end());
  const auto tail = waveform.last(kCenterPadding + 1U).first(kCenterPadding);
  padded.insert(padded.end(), tail.rbegin(), tail.rend());

  const std::size_t stft_frames =
      1U + (padded.size() - kAudioFftSize) / kAudioHopLength;
  // WhisperFeatureExtractor intentionally drops the final centered STFT bin.
  const std::size_t frames = stft_frames - 1U;
  static const DftTable dft = MakeDftTable();
  static const MelFilterbank filters = MakeMelFilterbank();
  static const std::array<MelBand, kAudioMelBins> bands = MakeMelBands(filters);
  LogMelFeatures result;
  result.frames = frames;
  result.values.resize(kAudioMelBins * frames);
  // Frames are independent and each one keeps its own accumulation order, so
  // spreading them across cores is bit-identical to the serial loop.
  constexpr std::size_t kFramesPerThread = 48U;
  ForEachRange(
      frames, kFramesPerThread, [&](std::size_t begin, std::size_t end) {
        DftSums sums;
        std::array<float, kFrequencyBins> power;
        for (std::size_t frame = begin; frame < end; ++frame) {
          ComputeDft(dft, padded.data() + frame * kAudioHopLength, sums);
          for (std::size_t bin = 0; bin < kFrequencyBins; ++bin) {
            const double real = sums[bin];
            const double imaginary = sums[kFrequencyBins + bin];
            power[bin] =
                static_cast<float>(real * real + imaginary * imaginary);
          }
          for (std::size_t mel = 0; mel < kAudioMelBins; ++mel) {
            float sum = 0.0F;
            for (std::size_t bin = bands[mel].begin; bin < bands[mel].end;
                 ++bin) {
              sum += filters[bin * kAudioMelBins + mel] * power[bin];
            }
            result.values[mel * frames + frame] =
                std::log10(std::max(sum, 1.0e-10F));
          }
        }
      });
  float maximum = -std::numeric_limits<float>::infinity();
  for (const float value : result.values) {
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
