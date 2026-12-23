#ifndef GUFO_SERVING_API_MEDIA_MODEL_HPP_
#define GUFO_SERVING_API_MEDIA_MODEL_HPP_

#include "src/formats/json/cpp/json.hpp"

namespace gufo::server {

class MediaService;

/// The routes and request fields the loaded model accepts, as the `gufo`
/// member of its `/v1/models` entry.
[[nodiscard]] json::Value MediaModelJson(const MediaService& service);

}  // namespace gufo::server

#endif  // GUFO_SERVING_API_MEDIA_MODEL_HPP_
