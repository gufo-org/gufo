#ifndef GUFO_SERVING_API_MEDIA_API_HPP_
#define GUFO_SERVING_API_MEDIA_API_HPP_

// The experimental media routes over a `MediaService`:
//   POST /v1/audio/music, /v1/audio/sound-effects        (audio_generation)
//   POST /v1/images/upscale                              (frame_postprocess)
//   POST /v1/videos/upscale, /v1/videos/interpolate      (frame_postprocess)
//   POST /v1/3d/generations                              (object_generation)
// Every route but /v1/images/upscale creates a job under its own path:
// GET {route}/{id}, GET {route}/{id}/content and DELETE {route}/{id}.

#include <string_view>

#include "src/formats/json/cpp/json.hpp"
#include "src/serving/media/media_service/cpp/media_service.hpp"

namespace gufo::server {

struct HttpRequest;
struct HttpResponse;

[[nodiscard]] bool IsMediaApiPath(std::string_view path) noexcept;
[[nodiscard]] HttpResponse HandleMediaApiRequest(const HttpRequest& request,
                                                 MediaService& service);

/// The routes and request fields the loaded model accepts, as the `gufo`
/// member of its `/v1/models` entry.
[[nodiscard]] json::Value MediaModelJson(const MediaService& service);

}  // namespace gufo::server

#endif  // GUFO_SERVING_API_MEDIA_API_HPP_
