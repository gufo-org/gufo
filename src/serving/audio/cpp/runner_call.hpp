#ifndef GUFO_SERVING_AUDIO_RUNNER_CALL_HPP_
#define GUFO_SERVING_AUDIO_RUNNER_CALL_HPP_

// How a model runner's calls end for the Rust audio service.
#include <gufo/audio.h>

#include <exception>
#include <string>
#include <string_view>

#include "src/serving/launch/serve_host/cpp/serve_bytes.hpp"

namespace gufo::server {

/// Runs `call(&text)`, which returns false with why it failed in `text`, or
/// true with its result there.
template<class F>
GufoAudioCall RunnerCall(const GufoAudioSink* sink, const F& call) noexcept {
  const auto end = [sink](std::string_view text, GufoAudioCall result) {
    sink->on_result(sink->call, ServeBytes(text));
    return result;
  };
  try {
    std::string text;
    const bool ok = call(&text);
    return end(text, ok ? GUFO_AUDIO_CALL_OK : GUFO_AUDIO_CALL_FAILED);
  } catch (const std::exception& e) {
    return end(e.what(), GUFO_AUDIO_CALL_THREW);
  } catch (...) {
    return GUFO_AUDIO_CALL_RAISED;
  }
}

}  // namespace gufo::server

#endif  // GUFO_SERVING_AUDIO_RUNNER_CALL_HPP_
