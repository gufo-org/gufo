#ifndef GUFO_SERVING_LAUNCH_SERVE_HOST_CPP_HELD_CHECK_HPP_
#define GUFO_SERVING_LAUNCH_SERVE_HOST_CPP_HELD_CHECK_HPP_

#include <functional>
#include <memory>

namespace gufo::server {

/// The cancellation check a route passes, as a runner takes it. Returns an
/// empty check when `cancelled` is null (without retaining `context`). The
/// runner may keep a copy after the request ends: it holds a reference to the
/// context, unless `retain` is null for a context that outlives every use.
template<class Cancel>
std::function<bool()> HeldCheck(Cancel cancel) {
  if (cancel.cancelled == nullptr)
    return {};
  if (cancel.retain == nullptr)
    return [cancel] { return cancel.cancelled(cancel.context) != 0; };
  const std::shared_ptr<const void> held(
      cancel.retain(cancel.context), [release = cancel.release](const void* p) {
        if (release != nullptr)
          release(p);
      });
  return [cancelled = cancel.cancelled, held] {
    return cancelled(held.get()) != 0;
  };
}

}  // namespace gufo::server

#endif  // GUFO_SERVING_LAUNCH_SERVE_HOST_CPP_HELD_CHECK_HPP_
