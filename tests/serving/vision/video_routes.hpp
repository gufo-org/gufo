// A client of the video routes for the tests of the job service: the Rust
// routes and store behind a socket, with the C++ model behind them.
#ifndef GUFO_TESTS_SERVING_VISION_VIDEO_ROUTES_HPP_
#define GUFO_TESTS_SERVING_VISION_VIDEO_ROUTES_HPP_

#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "src/formats/base64/cpp/base64.hpp"
#include "src/formats/json/cpp/json.hpp"
#include "tests/serving/api/http_replies_server.hpp"
#include "tests/support/video_jobs.hpp"

namespace gufo::server::testing {

/// A 1 x 1 PNG, for keyframes. Any bytes after it are ignored by the decoder.
inline std::string KeyframePng(std::string_view rest = {}) {
  static constexpr std::string_view kPng =
      "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGA"
      "WjR9awAAAABJRU5ErkJggg==";
  std::string bytes;
  if (core::DecodeBase64(kPng, core::Base64Options{}, bytes) !=
      core::Base64Status::kOk)
    throw std::logic_error("the keyframe is no base64");
  return bytes + std::string(rest);
}

/// The members of a request; an empty one is left out.
struct VideoRouteRequest {
  std::string model{"minimax-h3"};
  std::string prompt;
  std::string preset;
  std::string size{"512x512"};
  std::string seconds{"1"};
  std::string output_format{"mp4"};
  std::uint64_t seed{42};
  std::optional<int> selected_frame;
  /// Encoded images.
  std::string first_frame;
  std::string last_frame;

  [[nodiscard]] std::string Json() const {
    json::Value options = json::Value::object();
    if (!preset.empty())
      options["preset"] = preset;
    options["seed"] = static_cast<std::int64_t>(seed);
    options["output_format"] = output_format;
    if (selected_frame)
      options["selected_frame"] = *selected_frame;
    json::Value body = json::Value::object();
    body["model"] = model;
    body["prompt"] = prompt;
    body["size"] = size;
    body["seconds"] = seconds;
    body["gufo"] = options;
    for (const auto& [name, image] :
         {std::pair{"first_frame", &first_frame}, {"last_frame", &last_frame}})
      if (!image->empty())
        body[name] = "data:image/png;base64," + core::EncodeBase64(*image);
    return body.dump();
  }
};

/// A reply of the routes: a job, or the content of one, or an error.
struct VideoRouteReply {
  int status{0};
  std::string media_type;
  std::string body;
  json::Value json;

  [[nodiscard]] bool ok() const { return status == 200 || status == 202; }
  /// The members of a job.
  [[nodiscard]] std::string Text(const std::string& name) const {
    return json.member_str(name);
  }
  [[nodiscard]] std::int64_t Number(const std::string& name) const {
    const auto* value = json.find(name);
    return value == nullptr || value->is_null()
               ? 0
               : static_cast<std::int64_t>(value->as_double());
  }
  /// `code` or `message` of the reply's error, or of a failed job's.
  [[nodiscard]] std::string Error(const std::string& name) const {
    const auto* error = json.find("error");
    return error == nullptr || error->is_null() ? "" : error->member_str(name);
  }
};

/// The job service behind an HTTP server.
class VideoRoutes {
public:
  explicit VideoRoutes(VideoJobServiceOptions options)
      : VideoRoutes(std::make_shared<VideoJobService>(std::move(options))) {}
  explicit VideoRoutes(std::shared_ptr<VideoJobService> service)
      : service_(std::move(service)),
        served_(http_replies::Make({.video = service_})) {}

  [[nodiscard]] bool ready() const { return service_->ready(); }
  [[nodiscard]] std::string initialization_error() const {
    return service_->initialization_error();
  }
  [[nodiscard]] VideoJobCounts counts() const { return service_->counts(); }

  [[nodiscard]] VideoRouteReply Create(const VideoRouteRequest& request) const {
    return Ask("POST", "", request.Json());
  }
  [[nodiscard]] VideoRouteReply Get(std::string_view id) const {
    return Ask("GET", '/' + std::string(id));
  }
  [[nodiscard]] VideoRouteReply Content(std::string_view id) const {
    return Ask("GET", '/' + std::string(id) + "/content");
  }
  [[nodiscard]] VideoRouteReply Delete(std::string_view id) const {
    return Ask("DELETE", '/' + std::string(id));
  }

  /// What /v1/models lists.
  [[nodiscard]] json::Value::Array Models() const {
    return Request("GET", "/v1/models").json.find("data")->items();
  }

private:
  [[nodiscard]] VideoRouteReply Ask(std::string_view method,
                                    const std::string& path,
                                    const std::string& body = {}) const {
    return Request(method, "/v1/videos" + path, body);
  }
  [[nodiscard]] VideoRouteReply Request(std::string_view method,
                                        const std::string& path,
                                        const std::string& body = {}) const {
    const std::string raw = served_.Raw(
        std::string(method) + ' ' + path +
        " HTTP/1.1\r\nHost: test\r\nContent-Type: application/json\r\n"
        "Content-Length: " +
        std::to_string(body.size()) + "\r\n\r\n" + body);
    const auto head = raw.find("\r\n\r\n");
    if (!raw.starts_with("HTTP/1.1 ") || head == std::string::npos)
      throw std::runtime_error("no reply: " + raw);
    VideoRouteReply reply;
    reply.status = std::stoi(raw.substr(9, 3));
    static constexpr std::string_view kType = "Content-Type: ";
    if (const auto type = raw.find(kType); type < head)
      reply.media_type = raw.substr(
          type + kType.size(), raw.find("\r\n", type) - type - kType.size());
    reply.body = raw.substr(head + 4);
    if (reply.media_type.starts_with("application/json"))
      reply.json = json::parse(reply.body);
    return reply;
  }

  std::shared_ptr<VideoJobService> service_;
  http_replies::Served served_;
};

}  // namespace gufo::server::testing

#endif  // GUFO_TESTS_SERVING_VISION_VIDEO_ROUTES_HPP_
