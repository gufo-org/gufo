#include "src/models/qwen3_tts/speaker_features.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <numbers>
#include <span>
#include <stdexcept>
#include <thread>
#include <vector>

namespace gufo::models::qwen3_tts {
namespace {

constexpr std::size_t kSampleRate = 24000;
constexpr std::size_t kMelBins = kSpeakerMelBins;
constexpr std::size_t kFft = 1024;
constexpr std::size_t kFrequencyBins = kFft / 2 + 1;
constexpr std::size_t kHop = 256;
constexpr std::size_t kPrepad = (kFft - kHop) / 2;
/// Frames transformed together.
constexpr std::size_t kLanes = 8;
/// Frames worth a thread, about 0.5 ms of work.
constexpr std::size_t kFramesPerThread = 64;

std::int64_t ReflectIndex(std::int64_t index, std::int64_t length) {
  if (length <= 1) {
    return 0;
  }
  while (index < 0 || index >= length) {
    index = index < 0 ? -index : 2 * length - index - 2;
  }
  return index;
}

/// One value of each of the frames transformed together.
using Lanes = std::array<float, kLanes>;

struct Spectrum {
  std::array<Lanes, kFft> real;
  std::array<Lanes, kFft> imaginary;
};

std::array<std::size_t, kFft> MakeBitReversal() {
  std::array<std::size_t, kFft> reversed{};
  for (std::size_t index = 1; index < kFft; ++index) {
    reversed[index] = reversed[index / 2] / 2 + (index % 2) * (kFft / 2);
  }
  return reversed;
}

/// The factors of every butterfly length, shortest length first.
std::array<std::complex<float>, kFft - 1> MakeFftFactors() {
  std::array<std::complex<float>, kFft - 1> factors;
  for (std::size_t half = 1; half < kFft; half *= 2) {
    const float angle =
        -2.0F * std::numbers::pi_v<float> / static_cast<float>(2 * half);
    const float root_real = std::cos(angle);
    const float root_imaginary = std::sin(angle);
    float real = 1.0F;
    float imaginary = 0.0F;
    for (std::size_t index = 0; index < half; ++index) {
      factors[half - 1 + index] = {real, imaginary};
      // One product per statement: LLVM folds a constant a * b + c as a fused
      // operation, which rounds differently from the loop at run time.
      const float real_real = real * root_real;
      const float imaginary_imaginary = imaginary * root_imaginary;
      const float real_imaginary = real * root_imaginary;
      const float imaginary_real = imaginary * root_real;
      real = real_real - imaginary_imaginary;
      imaginary = real_imaginary + imaginary_real;
    }
  }
  return factors;
}

/// Transforms values that are in bit-reversed order.
void Fft(Spectrum& values) {
  static const std::array<std::complex<float>, kFft - 1> factors =
      MakeFftFactors();
  for (std::size_t half = 1; half < kFft; half *= 2) {
    for (std::size_t offset = 0; offset < kFft; offset += 2 * half) {
      for (std::size_t index = 0; index < half; ++index) {
        const float factor_real = factors[half - 1 + index].real();
        const float factor_imaginary = factors[half - 1 + index].imag();
        Lanes& even_real = values.real[offset + index];
        Lanes& even_imaginary = values.imaginary[offset + index];
        Lanes& odd_real = values.real[offset + index + half];
        Lanes& odd_imaginary = values.imaginary[offset + index + half];
        for (std::size_t lane = 0; lane < kLanes; ++lane) {
          const float real = factor_real * odd_real[lane] -
                             factor_imaginary * odd_imaginary[lane];
          const float imaginary = factor_real * odd_imaginary[lane] +
                                  factor_imaginary * odd_real[lane];
          odd_real[lane] = even_real[lane] - real;
          odd_imaginary[lane] = even_imaginary[lane] - imaginary;
          even_real[lane] += real;
          even_imaginary[lane] += imaginary;
        }
      }
    }
  }
}

float HertzToMel(float hertz) {
  constexpr float scale = 200.0F / 3.0F;
  constexpr float boundary_hertz = 1000.0F;
  constexpr float boundary_mel = boundary_hertz / scale;
  constexpr float log_step = 0.06875177742094912F;
  return hertz >= boundary_hertz
             ? boundary_mel + std::log(hertz / boundary_hertz) / log_step
             : hertz / scale;
}

float MelToHertz(float mel) {
  constexpr float scale = 200.0F / 3.0F;
  constexpr float boundary_hertz = 1000.0F;
  constexpr float boundary_mel = boundary_hertz / scale;
  constexpr float log_step = 0.06875177742094912F;
  return mel >= boundary_mel
             ? boundary_hertz * std::exp(log_step * (mel - boundary_mel))
             : mel * scale;
}

/// The weights of one mel filter, from its first nonzero bin to its last.
struct MelBand {
  std::size_t first_bin{0};
  std::vector<float> weights;
};

std::array<MelBand, kMelBins> MakeMelBands() {
  const float mel_min = HertzToMel(0.0F);
  const float mel_max = HertzToMel(12000.0F);
  std::vector<float> hertz(kMelBins + 2);
  for (std::size_t index = 0; index < hertz.size(); ++index) {
    const float mel = mel_min + (mel_max - mel_min) *
                                    static_cast<float>(index) /
                                    static_cast<float>(kMelBins + 1);
    hertz[index] = MelToHertz(mel);
  }
  std::array<MelBand, kMelBins> bands;
  for (std::size_t mel = 0; mel < kMelBins; ++mel) {
    const float left = hertz[mel];
    const float center = hertz[mel + 1];
    const float right = hertz[mel + 2];
    const float normalization = 2.0F / std::max(right - left, 1.0e-12F);
    for (std::size_t bin = 0; bin < kFrequencyBins; ++bin) {
      const float frequency = static_cast<float>(kSampleRate) * 0.5F *
                              static_cast<float>(bin) /
                              static_cast<float>(kFrequencyBins - 1);
      const float lower =
          (frequency - left) / std::max(center - left, 1.0e-12F);
      const float upper =
          (right - frequency) / std::max(right - center, 1.0e-12F);
      const float weight =
          std::max(0.0F, std::min(lower, upper)) * normalization;
      if (weight == 0.0F) {
        continue;
      }
      if (bands[mel].weights.empty()) {
        bands[mel].first_bin = bin;
      }
      bands[mel].weights.push_back(weight);
    }
  }
  return bands;
}

/// Writes the log-mel rows of frames `begin` to `end`.
void ComputeFrames(std::span<const float> padded, std::size_t begin,
                   std::size_t end, std::span<float> output) {
  static const std::array<MelBand, kMelBins> bands = MakeMelBands();
  static const std::array<std::size_t, kFft> reversed = MakeBitReversal();
  static const std::array<float, kFft> window = [] {
    std::array<float, kFft> values{};
    for (std::size_t index = 0; index < kFft; ++index) {
      values[index] = 0.5F - 0.5F * std::cos(2.0F * std::numbers::pi_v<float> *
                                             static_cast<float>(index) /
                                             static_cast<float>(kFft));
    }
    return values;
  }();
  Spectrum spectrum;
  std::array<Lanes, kFrequencyBins> magnitude;
  for (std::size_t first = begin; first < end; first += kLanes) {
    // Unused lanes of the last block repeat its last frame.
    for (std::size_t index = 0; index < kFft; ++index) {
      Lanes& real = spectrum.real[reversed[index]];
      for (std::size_t lane = 0; lane < kLanes; ++lane) {
        const std::size_t frame = std::min(first + lane, end - 1);
        real[lane] = padded[frame * kHop + index] * window[index];
      }
    }
    spectrum.imaginary = {};
    Fft(spectrum);
    for (std::size_t bin = 0; bin < kFrequencyBins; ++bin) {
      const Lanes& real = spectrum.real[bin];
      const Lanes& imaginary = spectrum.imaginary[bin];
      for (std::size_t lane = 0; lane < kLanes; ++lane) {
        magnitude[bin][lane] = std::sqrt(
            (real[lane] * real[lane] + imaginary[lane] * imaginary[lane]) +
            1.0e-9F);
      }
    }
    for (std::size_t mel = 0; mel < kMelBins; ++mel) {
      const MelBand& band = bands[mel];
      std::array<long double, kLanes> sums{};
      for (std::size_t bin = 0; bin < band.weights.size(); ++bin) {
        const auto weight = static_cast<long double>(band.weights[bin]);
        const Lanes& values = magnitude[band.first_bin + bin];
        for (std::size_t lane = 0; lane < kLanes; ++lane) {
          sums[lane] += weight * values[lane];
        }
      }
      for (std::size_t frame = first; frame < std::min(first + kLanes, end);
           ++frame) {
        output[frame * kMelBins + mel] = std::log(
            std::max(static_cast<float>(sums[frame - first]), 1.0e-5F));
      }
    }
  }
}

}  // namespace

SpeakerFeatures ComputeSpeakerFeatures(const AudioBuffer& audio) {
  std::vector<float> waveform = ResampleMono(audio, kSampleRate);
  if (waveform.empty()) {
    throw std::invalid_argument(
        "Qwen3-TTS speaker encoder requires reference audio");
  }
  std::vector<float> padded(waveform.size() + 2 * kPrepad);
  for (std::size_t index = 0; index < padded.size(); ++index) {
    const std::int64_t source = ReflectIndex(
        static_cast<std::int64_t>(index) - static_cast<std::int64_t>(kPrepad),
        static_cast<std::int64_t>(waveform.size()));
    padded[index] = waveform[static_cast<std::size_t>(source)];
  }
  if (padded.size() < kFft) {
    throw std::invalid_argument(
        "Qwen3-TTS reference audio is too short for speaker encoding");
  }
  const std::size_t frames = 1 + (padded.size() - kFft) / kHop;
  SpeakerFeatures result;
  result.frames = frames;
  result.values.resize(frames * kMelBins);
  // Frames are independent, so they spread across cores.
  const std::size_t threads = std::clamp<std::size_t>(
      frames / kFramesPerThread, 1,
      std::max(1U, std::thread::hardware_concurrency()));
  const std::size_t span = (frames + threads - 1) / threads;
  std::vector<std::jthread> workers;
  workers.reserve(threads - 1);
  for (std::size_t begin = span; begin < frames; begin += span) {
    workers.emplace_back([&, begin] {
      ComputeFrames(padded, begin, std::min(begin + span, frames),
                    result.values);
    });
  }
  ComputeFrames(padded, 0, std::min(span, frames), result.values);
  workers.clear();
  return result;
}

}  // namespace gufo::models::qwen3_tts
