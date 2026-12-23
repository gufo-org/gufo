// The lock every Loom call of a model runs under.
#ifndef GUFO_LOOM_LOCK_HPP_
#define GUFO_LOOM_LOCK_HPP_

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <thread>

namespace gufo::loom {

// A recursive mutex that hands itself to its longest-waiting thread.
//
// The scheduler releases the lock after each epoch and takes it again at once
// for the next one. std::recursive_mutex lets it: the waiter it wakes finds
// the lock taken again, so a checkpoint capture or a prompt being prepared on
// another thread can wait for seconds beside decoding requests. Here unlock()
// makes the first waiter the owner before anyone else can take the lock, so a
// thread waits for the current holder and the threads that queued before it.
// Without waiters, no thread is woken and nothing is handed over.
//
// Meets Lockable's lock/unlock half, for std::lock_guard and
// std::unique_lock.
class FairRecursiveMutex {
public:
  FairRecursiveMutex() = default;
  FairRecursiveMutex(const FairRecursiveMutex&) = delete;
  FairRecursiveMutex& operator=(const FairRecursiveMutex&) = delete;

  void lock() {
    const auto self = std::this_thread::get_id();
    // Only this thread stores its own id, so a match cannot be stale.
    if (owner_.load(std::memory_order_relaxed) == self) {
      ++depth_;
      return;
    }
    std::unique_lock guard(mutex_);
    if (owner_.load(std::memory_order_relaxed) == std::thread::id{}) {
      owner_.store(self, std::memory_order_relaxed);
    } else {
      // Queued on this stack: unlock() removes the node, under mutex_, before
      // this thread can return.
      Waiter waiter{.thread = self};
      (last_ != nullptr ? last_->next : first_) = &waiter;
      last_ = &waiter;
      ++waiting_;
      waiter.granted.wait(guard, [&] { return waiter.owns; });
    }
    depth_ = 1;
  }

  void unlock() {
    if (--depth_ != 0)
      return;
    const std::lock_guard guard(mutex_);
    Waiter* const next = first_;
    if (next == nullptr) {
      owner_.store(std::thread::id{}, std::memory_order_relaxed);
      return;
    }
    first_ = next->next;
    if (first_ == nullptr)
      last_ = nullptr;
    --waiting_;
    owner_.store(next->thread, std::memory_order_relaxed);
    next->owns = true;
    // Under mutex_: the waiter's node is gone once it can run.
    next->granted.notify_one();
  }

  // Threads queued for the lock (tests).
  [[nodiscard]] std::size_t waiting() const {
    const std::lock_guard guard(mutex_);
    return waiting_;
  }

private:
  struct Waiter {
    std::thread::id thread;
    std::condition_variable granted{};
    Waiter* next{nullptr};
    bool owns{false};
  };

  // Guards the queue and changes of owner; held for a few instructions.
  mutable std::mutex mutex_;
  std::atomic<std::thread::id> owner_{};
  // Touched by the owner only.
  std::size_t depth_{0};
  Waiter* first_{nullptr};
  Waiter* last_{nullptr};
  std::size_t waiting_{0};
};

}  // namespace gufo::loom

#endif  // GUFO_LOOM_LOCK_HPP_
