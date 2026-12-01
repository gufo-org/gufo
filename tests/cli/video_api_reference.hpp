// A frozen copy of the C++ video handler (src/serving/api/video_api.cpp before
// the Rust decoder), which video_request_test compares against. Its
// VideoJobService records the request Create gets and admits none, so no job
// or storage is touched. Remove it once expected-result tests replace the
// comparison.
#ifndef GUFO_TESTS_CLI_VIDEO_API_REFERENCE_HPP_
#define GUFO_TESTS_CLI_VIDEO_API_REFERENCE_HPP_

#include <optional>
#include <string>
#include <string_view>

#include "src/serving/api/video_api.hpp"

namespace gufo::server::video_api_reference {

/// Found by the copy's unqualified lookup; names resolve as the real
/// service resolves them.
class VideoJobService {
public:
  explicit VideoJobService(const server::VideoJobService& real) : real_(real) {}

  [[nodiscard]] std::string normalize_model(std::string_view name) const {
    return real_.normalize_model(name);
  }
  [[nodiscard]] VideoJobCreateResult Create(const VideoJobRequest& request) {
    created = request;
    return {.result = VideoJobResult::kQueueFull,
            .job = std::nullopt,
            .error = "recorded"};
  }
  [[nodiscard]] VideoJobLookupResult Get(std::string_view) { return {}; }
  [[nodiscard]] VideoJobContentResult Content(std::string_view) { return {}; }
  [[nodiscard]] VideoJobLookupResult Delete(std::string_view) { return {}; }

  std::optional<VideoJobRequest> created;

private:
  const server::VideoJobService& real_;
};

[[nodiscard]] bool IsVideoApiPath(std::string_view path) noexcept;
[[nodiscard]] HttpResponse HandleVideoApiRequest(const HttpRequest& request,
                                                 VideoJobService& service);

}  // namespace gufo::server::video_api_reference

#endif  // GUFO_TESTS_CLI_VIDEO_API_REFERENCE_HPP_
