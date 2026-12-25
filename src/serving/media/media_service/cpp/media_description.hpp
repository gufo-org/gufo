#ifndef GUFO_SERVING_MEDIA_MEDIA_DESCRIPTION_HPP_
#define GUFO_SERVING_MEDIA_MEDIA_DESCRIPTION_HPP_

#include <cstdint>
#include <string>

#include "src/ext/audio_generation.hpp"
#include "src/ext/frame_postprocess.hpp"
#include "src/ext/object_generation.hpp"

namespace gufo::server {

/// The routes and request fields a model accepts, as the `gufo` member of its
/// `/v1/models` entry.
[[nodiscard]] std::string MediaDescription(
    const ext::experimental::AudioGenerationCapabilities& c,
    std::uint32_t sample_rate, std::uint32_t channels);
[[nodiscard]] std::string MediaDescription(
    const ext::experimental::FramePostprocessCapabilities& c);
[[nodiscard]] std::string MediaDescription(
    const ext::experimental::ObjectGenerationCapabilities& c);

}  // namespace gufo::server

#endif  // GUFO_SERVING_MEDIA_MEDIA_DESCRIPTION_HPP_
