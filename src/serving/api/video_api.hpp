#ifndef GUFO_SERVER_VIDEO_API_HPP_
#define GUFO_SERVER_VIDEO_API_HPP_

#include <string_view>
#include <variant>

#include "src/serving/api/api_routes.hpp"
#include "src/serving/vision/video_jobs/cpp/video_jobs.hpp"

namespace gufo::server {

inline constexpr std::string_view kVideoApiSchema = "gufo.video-api.v1";

[[nodiscard]] bool IsVideoApiPath(std::string_view path) noexcept;
/// Decodes a POST /v1/videos body into the job request, or the response that
/// rejects it; nothing reaches the service.
[[nodiscard]] std::variant<VideoJobRequest, HttpResponse> DecodeVideoRequest(
    const HttpRequest& request, const VideoJobService& service);
[[nodiscard]] HttpResponse HandleVideoApiRequest(const HttpRequest& request,
                                                 VideoJobService& service);

}  // namespace gufo::server

#endif  // GUFO_SERVER_VIDEO_API_HPP_
