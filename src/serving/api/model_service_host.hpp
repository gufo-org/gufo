#ifndef GUFO_SERVER_MODEL_SERVICE_HOST_HPP_
#define GUFO_SERVER_MODEL_SERVICE_HOST_HPP_

#include <gufo/api.h>

#include <concepts>
#include <cstdint>
#include <exception>
#include <functional>
#include <string>
#include <string_view>
#include <type_traits>

#include "gufo/ext/registry.hpp"

namespace gufo::server {

class ImageService;
class AsrService;
class MediaService;
class VideoJobService;

inline GufoHttpSliceView Slice(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

/// A view of a temporary string would dangle.
template<class T>
  requires std::same_as<std::remove_cv_t<T>, std::string>
GufoHttpSliceView Slice(T&&) = delete;

inline std::string_view Text(GufoHttpSliceView bytes) {
  return {reinterpret_cast<const char*>(bytes.data), bytes.len};
}

inline void Pass(GufoHttpBytesSink sink, void* out, std::string_view text) {
  sink(out, reinterpret_cast<const std::uint8_t*>(text.data()), text.size());
}

/// Runs the body of a data callback of gufo/api.h: `body` returns its result,
/// and the message of an exception goes to `error`.
template<class F>
int Ask(GufoHttpBytesSink error, void* out, const F& body) noexcept {
  try {
    return static_cast<int>(body());
  } catch (const std::exception& e) {
    Pass(error, out, e.what());
  } catch (...) {
    Pass(error, out, "unknown server error");
  }
  return -1;
}

/// The check a runner gets. A copy it keeps stays valid after the request.
std::function<bool()> Cancellation(GufoApiCancel cancel);

/// The calls of a model for the Rust routes, without its Rust service, which
/// the caller adds. The runner and `backend` must outlive them.
GufoApiModelRunner EmbeddingHost(ext::EmbeddingRunner* runner,
                                 std::string_view backend);
GufoApiModelRunner RerankHost(ext::RerankRunner* runner,
                              std::string_view backend);
GufoApiDecisionRunner DecisionHost(ext::DecisionRunner* runner);
/// The same for a model's C++ service and what it owns; the service must
/// outlive them.
GufoApiImageRunner ImageHost(const ImageService& service);
GufoApiMediaRunner MediaHost(MediaService& service);
GufoApiVideoRunner VideoHost(VideoJobService& service);
/// The models behind /v1/realtime; the service must outlive them.
GufoApiSocketModels SocketModelsHost(AsrService& service);
/// What a request without options gets.
GufoEmbeddingOptions EmbeddingDefaults();

}  // namespace gufo::server

#endif  // GUFO_SERVER_MODEL_SERVICE_HOST_HPP_
