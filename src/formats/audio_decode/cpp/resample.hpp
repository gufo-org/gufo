#ifndef GUFO_FORMATS_AUDIO_DECODE_CPP_RESAMPLE_HPP_
#define GUFO_FORMATS_AUDIO_DECODE_CPP_RESAMPLE_HPP_

#include <cstdint>
#include <vector>

namespace gufo::core {

/// Resamples one channel with a 48-tap Hann-windowed sinc, normalized at every
/// output frame, and returns samples.size() * to_rate / from_rate frames
/// rounded up. The input reflects at both ends. This is the converter the Qwen
/// speech models were validated with. It keeps less of the band below Nyquist
/// than Resample does. Throws std::invalid_argument when a rate is 0.
[[nodiscard]] std::vector<float> ResampleWindowedSinc(
    std::vector<float> samples, std::uint32_t from_rate, std::uint32_t to_rate);

}  // namespace gufo::core

#endif  // GUFO_FORMATS_AUDIO_DECODE_CPP_RESAMPLE_HPP_
