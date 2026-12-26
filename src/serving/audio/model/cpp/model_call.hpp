#ifndef GUFO_SERVING_AUDIO_MODEL_CALL_HPP_
#define GUFO_SERVING_AUDIO_MODEL_CALL_HPP_

// How a speech model's calls end for the Rust audio services.
#include <gufo/audio_model.h>

#include <exception>
#include <string>
#include <string_view>

#include "src/serving/launch/serve_host/cpp/serve_bytes.hpp"

namespace gufo::server {

/// Runs `call(&error)`, which returns false with why the model refused in
/// `error`, and tells `out` of any failure.
template<class F>
bool ModelCall(const GufoAudioModelOut* out, const F& call) noexcept {
  const auto fail = [out](GufoAudioModelFailureKind kind,
                          std::string_view message) {
    const GufoAudioModelFailure failure{.kind = kind,
                                        .message = ServeBytes(message)};
    out->failed(out->out, &failure);
    return false;
  };
  try {
    std::string error;
    return call(&error) || fail(GUFO_AUDIO_MODEL_REFUSED, error);
  } catch (const std::exception& e) {
    return fail(GUFO_AUDIO_MODEL_THREW, e.what());
  } catch (...) {
    return fail(GUFO_AUDIO_MODEL_UNKNOWN, {});
  }
}

}  // namespace gufo::server

#endif  // GUFO_SERVING_AUDIO_MODEL_CALL_HPP_
