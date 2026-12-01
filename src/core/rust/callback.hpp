#pragma once

#include <exception>
#include <utility>

namespace gufo::core::ffi {

// A noexcept C callback records the first exception here, then the caller
// rethrows it after Rust returns. Never unwind a C++ exception through Rust.
class CallbackFailure {
public:
  template<class T, class F>
  T Guard(T fallback, F&& call) noexcept {
    if (failure_)
      return fallback;
    try {
      return std::forward<F>(call)();
    } catch (...) {
      failure_ = std::current_exception();
      return fallback;
    }
  }

  template<class F>
  void Guard(F&& call) noexcept {
    Guard(false, [&] {
      std::forward<F>(call)();
      return true;
    });
  }

  void Rethrow() const {
    if (failure_)
      std::rethrow_exception(failure_);
  }

private:
  std::exception_ptr failure_;
};

// Runs `body` on the `State` that a C callback's `context` points to, under
// the state's `failure` guard, which returns `fallback` after an exception.
template<class State, class R, class F>
R Call(void* context, R fallback, F&& body) noexcept {
  auto& state = *static_cast<State*>(context);
  return state.failure.Guard(fallback,
                             [&] { return std::forward<F>(body)(state); });
}

template<class State, class F>
void Call(void* context, F&& body) noexcept {
  auto& state = *static_cast<State*>(context);
  state.failure.Guard([&] { std::forward<F>(body)(state); });
}

}  // namespace gufo::core::ffi
