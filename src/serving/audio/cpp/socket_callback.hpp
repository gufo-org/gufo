#ifndef GUFO_SERVING_AUDIO_SOCKET_CALLBACK_HPP_
#define GUFO_SERVING_AUDIO_SOCKET_CALLBACK_HPP_

// The C++ side of the callbacks of a Rust socket session
// (include/gufo/audio.h).
#include <gufo/audio.h>

#include <cstdint>
#include <exception>
#include <optional>
#include <string>
#include <string_view>

#include "src/platform/ffi/cpp/rust_callback.hpp"

namespace gufo::server {

inline GufoServeBytes SocketBytes(std::string_view text) {
  return {.data = reinterpret_cast<const std::uint8_t*>(text.data()),
          .len = text.size()};
}

inline std::string SocketText(GufoServeBytes text) {
  return {reinterpret_cast<const char*>(text.data), text.len};
}

/// Ends a callback with its result or the reason of its failure.
inline GufoAudioCall EndSocketCall(const GufoAudioSink* sink,
                                   std::string_view text,
                                   GufoAudioCall result) {
  sink->on_result(sink->call, SocketBytes(text));
  return result;
}

/// Runs `call(&error)`, which returns the callback's result, or nothing after
/// it set `error`. A std::exception is a failure with its message; `failure`
/// keeps any other for the session's caller.
template<class F>
GufoAudioCall RunSocketCall(core::ffi::CallbackFailure& failure,
                            const GufoAudioSink* sink, F&& call) noexcept {
  return failure.Guard(GUFO_AUDIO_CALL_RAISED, [&] {
    try {
      std::string error;
      const std::optional<std::string> result = call(&error);
      return result ? EndSocketCall(sink, *result, GUFO_AUDIO_CALL_OK)
                    : EndSocketCall(sink, error, GUFO_AUDIO_CALL_FAILED);
    } catch (const std::exception& exception) {
      return EndSocketCall(sink, exception.what(), GUFO_AUDIO_CALL_THREW);
    }
  });
}

}  // namespace gufo::server

#endif  // GUFO_SERVING_AUDIO_SOCKET_CALLBACK_HPP_
