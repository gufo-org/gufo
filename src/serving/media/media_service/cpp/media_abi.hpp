#ifndef GUFO_SERVING_MEDIA_MEDIA_ABI_HPP_
#define GUFO_SERVING_MEDIA_MEDIA_ABI_HPP_

// What the C++ side of include/gufo/media_service.h shares.
#include <gufo/media_service.h>

#include <string>
#include <string_view>

#include "src/platform/ffi/cpp/rust_callback.hpp"
#include "src/serving/launch/serve_host/cpp/serve_bytes.hpp"
#include "src/serving/media/media_service/cpp/media_video.hpp"

namespace gufo::server {

inline void WriteText(GufoServeWriteFn write, void* context,
                      std::string_view text) {
  const auto bytes = ServeBytes(text);
  write(context, bytes.data, bytes.len);
}

/// What the library wrote in one piece, or nothing.
inline std::string SinkText(const ServeSink& sink) {
  return sink.items.empty() ? std::string() : sink.items.front();
}

inline GufoMediaLimits MediaLimits(const MediaVideoLimits& limits) {
  return {.max_frames = limits.max_frames,
          .max_frame_pixels = limits.max_frame_pixels,
          .max_total_pixels = limits.max_total_pixels};
}

}  // namespace gufo::server

#endif  // GUFO_SERVING_MEDIA_MEDIA_ABI_HPP_
