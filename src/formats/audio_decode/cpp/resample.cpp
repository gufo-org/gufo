#include "src/formats/audio_decode/cpp/resample.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <span>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

namespace gufo::core {
namespace {

constexpr std::int64_t kResamplerRadius = 24;
constexpr std::size_t kResamplerTaps =
    2U * static_cast<std::size_t>(kResamplerRadius);
/// Output frames convolved together.
constexpr std::size_t kResamplerLanes = 8;

/// Output frames worth a thread, about 0.5 ms of work.
constexpr std::size_t kResamplerFramesPerThread = 32768;

struct ResamplerPhase {
  std::array<double, kResamplerTaps> weights{};
  double normalization{0.0};
};

std::int64_t ReflectIndex(std::int64_t index, std::int64_t length) {
  if (length <= 1) {
    return 0;
  }
  while (index < 0 || index >= length) {
    index = index < 0 ? -index : 2 * length - index - 2;
  }
  return index;
}

/// The taps of output frames `fraction` past an input frame. The first is
/// kResamplerRadius - 1 frames before it.
ResamplerPhase MakeResamplerPhase(double fraction, double cutoff) {
  ResamplerPhase result;
  for (std::size_t tap = 0; tap < kResamplerTaps; ++tap) {
    const double distance =
        fraction - static_cast<double>(static_cast<std::int64_t>(tap) -
                                       kResamplerRadius + 1);
    const double window_position =
        std::abs(distance) / static_cast<double>(kResamplerRadius);
    if (window_position >= 1.0) {
      continue;
    }
    const double phase = std::numbers::pi * cutoff * distance;
    const double sinc = phase == 0.0 ? 1.0 : std::sin(phase) / phase;
    const double window =
        0.5 + 0.5 * std::cos(std::numbers::pi * window_position);
    result.weights[tap] = cutoff * sinc * window;
    result.normalization += result.weights[tap];
  }
  return result;
}

/// Writes output frames `begin` to `begin + output.size()`.
void ResampleRange(std::span<const float> input, double scale, double cutoff,
                   std::size_t begin, std::span<float> output) {
  // Frames at the same fractional position share their taps: 24 kHz to 16 kHz
  // has two sets, 44.1 kHz has 160 and their rounding variants.
  std::unordered_map<std::uint64_t, ResamplerPhase> phases;
  std::array<const ResamplerPhase*, kResamplerLanes> lane_phases{};
  std::array<std::array<float, kResamplerTaps>, kResamplerLanes> edges;
  std::array<const float*, kResamplerLanes> inputs{};
  for (std::size_t first = 0; first < output.size(); first += kResamplerLanes) {
    // Unused lanes of the last block repeat its last frame.
    for (std::size_t lane = 0; lane < kResamplerLanes; ++lane) {
      const std::size_t frame =
          begin + std::min(first + lane, output.size() - 1);
      const double position = static_cast<double>(frame) * scale;
      const double center = std::floor(position);
      const double fraction = position - center;
      const auto [entry, added] =
          phases.try_emplace(std::bit_cast<std::uint64_t>(fraction));
      if (added) {
        entry->second = MakeResamplerPhase(fraction, cutoff);
      }
      lane_phases[lane] = &entry->second;
      const std::int64_t source =
          static_cast<std::int64_t>(center) - kResamplerRadius + 1;
      const auto length = static_cast<std::int64_t>(input.size());
      if (source >= 0 &&
          source + static_cast<std::int64_t>(kResamplerTaps) <= length) {
        inputs[lane] = input.data() + source;
        continue;
      }
      for (std::size_t tap = 0; tap < kResamplerTaps; ++tap) {
        edges[lane][tap] = input[static_cast<std::size_t>(
            ReflectIndex(source + static_cast<std::int64_t>(tap), length))];
      }
      inputs[lane] = edges[lane].data();
    }
    // Each addition waits for the one before it in its frame, so the frames of
    // a block take turns.
    std::array<double, kResamplerLanes> sums{};
    for (std::size_t tap = 0; tap < kResamplerTaps; ++tap) {
      for (std::size_t lane = 0; lane < kResamplerLanes; ++lane) {
        sums[lane] += static_cast<double>(inputs[lane][tap]) *
                      lane_phases[lane]->weights[tap];
      }
    }
    const std::size_t count = std::min(kResamplerLanes, output.size() - first);
    for (std::size_t lane = 0; lane < count; ++lane) {
      const double normalization = lane_phases[lane]->normalization;
      output[first + lane] =
          normalization == 0.0 ? 0.0F
                               : static_cast<float>(sums[lane] / normalization);
    }
  }
}

}  // namespace

std::vector<float> ResampleWindowedSinc(std::vector<float> samples,
                                        std::uint32_t from_rate,
                                        std::uint32_t to_rate) {
  if (from_rate == 0 || to_rate == 0) {
    throw std::invalid_argument("ResampleWindowedSinc: a rate is 0");
  }
  if (samples.empty() || from_rate == to_rate) {
    return samples;
  }
  const std::size_t output_frames = static_cast<std::size_t>(
      (static_cast<std::uint64_t>(samples.size()) * to_rate + from_rate - 1) /
      from_rate);
  std::vector<float> result(output_frames, 0.0F);
  const double scale =
      static_cast<double>(from_rate) / static_cast<double>(to_rate);
  const double cutoff = std::min(
      1.0, static_cast<double>(to_rate) / static_cast<double>(from_rate));
  const std::size_t threads = std::clamp<std::size_t>(
      output_frames / kResamplerFramesPerThread, 1,
      std::max(1U, std::thread::hardware_concurrency()));
  const std::size_t span = (output_frames + threads - 1) / threads;
  const auto resample = [&](std::size_t begin) {
    ResampleRange(samples, scale, cutoff, begin,
                  std::span(result).subspan(
                      begin, std::min(span, output_frames - begin)));
  };
  std::vector<std::jthread> workers;
  workers.reserve(threads - 1);
  for (std::size_t begin = span; begin < output_frames; begin += span) {
    workers.emplace_back(resample, begin);
  }
  resample(0);
  workers.clear();
  return result;
}

}  // namespace gufo::core
