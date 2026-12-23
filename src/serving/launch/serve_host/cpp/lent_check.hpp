#ifndef GUFO_SERVING_LAUNCH_SERVE_HOST_LENT_CHECK_HPP_
#define GUFO_SERVING_LAUNCH_SERVE_HOST_LENT_CHECK_HPP_

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <utility>

namespace gufo::server {

/// Lends a runner the cancellation check of one call. A copy the runner keeps
/// answers "cancelled" once this object is gone, and no longer touches what
/// the check refers to.
class LentCheck {
public:
  explicit LentCheck(std::function<bool()> check) {
    if (check)
      state_ = std::make_shared<State>(std::move(check));
  }
  /// Waits for a check that runs on another thread. `over` keeps later polls
  /// off the lock, which readers could otherwise hold in turns without end.
  ~LentCheck() {
    if (!state_)
      return;
    state_->over = true;
    const std::unique_lock lock(state_->mutex);
    state_->check = nullptr;
  }
  LentCheck(const LentCheck&) = delete;
  LentCheck& operator=(const LentCheck&) = delete;
  LentCheck(LentCheck&&) = delete;
  LentCheck& operator=(LentCheck&&) = delete;

  /// Empty when the check is.
  [[nodiscard]] std::function<bool()> get() const {
    if (!state_)
      return {};
    return [state = state_] {
      if (state->over)
        return true;
      const std::shared_lock lock(state->mutex);
      return !state->check || state->check();
    };
  }

private:
  struct State {
    explicit State(std::function<bool()> lent) : check(std::move(lent)) {}
    std::atomic<bool> over{false};
    std::shared_mutex mutex;
    std::function<bool()> check;
  };
  std::shared_ptr<State> state_;
};

}  // namespace gufo::server

#endif  // GUFO_SERVING_LAUNCH_SERVE_HOST_LENT_CHECK_HPP_
