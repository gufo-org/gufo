#ifndef GUFO_RUNTIME_DISTRIBUTED_GPU_STOP_WATCH_HPP_
#define GUFO_RUNTIME_DISTRIBUTED_GPU_STOP_WATCH_HPP_

#include <chrono>
#include <functional>

namespace gufo::distributed {

/// How a rank restarts its GPU when a compute queue stops with work pending.
struct GpuStopConfig {
  using Clock = std::chrono::steady_clock;
  /// The GPU gets this long without progress before its queues are remapped.
  /// The longest ordinary wait measured is 0.1 s; a remap that was not needed
  /// costs a running queue about a millisecond.
  std::chrono::milliseconds stop_time{250};
  /// How long one queue's remap gets to show progress before the next one's.
  std::chrono::milliseconds remap_time{20};
  /// Rounds over all queues, each after another stop_time.
  int rounds{5};
  /// platform::RemapGpuQueue and the clock; tests replace them.
  std::function<bool(int)> remap;
  std::function<Clock::time_point()> now{Clock::now};
};

/// One wait of this rank for its own GPU. Remaps this process's GPU queues,
/// one after the other until the GPU makes progress, each time it has made
/// none for stop_time. HIP does not say which queue a stream runs on, so each
/// round starts with the queue that helped last.
class GpuStopWatch {
public:
  using Clock = GpuStopConfig::Clock;
  /// `last` holds the queue that helped last and outlives the watch.
  GpuStopWatch(const GpuStopConfig& config, Clock::time_point start, int* last)
      : config_(config),
        start_(start),
        next_(start + config.stop_time),
        last_(last),
        first_(*last) {}

  /// False once every round has passed without progress.
  [[nodiscard]] bool active() const { return round_ < config_.rounds; }
  /// When Look acts next.
  [[nodiscard]] Clock::time_point next() const { return next_; }
  /// The GPU has made no progress by `now`.
  void Look(Clock::time_point now);
  /// The GPU made progress: the wait is over.
  void Progress();

private:
  const GpuStopConfig& config_;
  Clock::time_point start_;
  Clock::time_point next_;
  int* last_;
  int first_;
  int tried_{0};
  int round_{0};
  int queue_{-1};
  int remaps_{0};
};

}  // namespace gufo::distributed

#endif  // GUFO_RUNTIME_DISTRIBUTED_GPU_STOP_WATCH_HPP_
