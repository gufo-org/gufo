#ifndef GUFO_FAMILIES_QWEN_NPU_CPU_TEAM_HPP_
#define GUFO_FAMILIES_QWEN_NPU_CPU_TEAM_HPP_

// A few CPU threads for work in many short parallel steps: awake, they spin
// between the steps; between sessions they sleep. They spread over the CCDs,
// each of which has its own cache and path to memory.

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace gufo::npu {

class CpuTeam {
public:
  explicit CpuTeam(int threads);
  ~CpuTeam();
  CpuTeam(const CpuTeam&) = delete;
  CpuTeam& operator=(const CpuTeam&) = delete;

  /// How many CPUs this process may use.
  [[nodiscard]] static int Allowed();

  [[nodiscard]] int size() const noexcept { return threads_; }

  /// Wakes the threads, calls `body` on one of them and returns when it is
  /// done. The other threads spin between the body's Runs.
  void Session(const std::function<void()>& body) {
    Begin(body);
    Finish();
  }
  /// The same in two steps: `body` runs in between, and must live until then.
  void Begin(const std::function<void()>& body);
  void Finish();
  /// Within a session's body: every thread calls step(thread); returns when
  /// all have. A step must not throw.
  void Run(const std::function<void(int)>& step);
  /// Within a step: waits until every thread is here.
  void Barrier() noexcept;

  /// Thread `t`'s part of n items, in steps of `unit`.
  void Part(int t, int n, int unit, int* begin, int* end) const noexcept {
    const int units = n / unit;
    *begin = units * t / threads_ * unit;
    *end = units * (t + 1) / threads_ * unit;
  }

private:
  void Start();
  void Stop() noexcept;
  void Loop(int t);

  int threads_;
  std::vector<std::thread> team_;
  std::mutex mutex_;
  std::condition_variable wake_, ended_;
  const std::function<void()>* body_{};
  const std::function<void(int)>* step_{};
  std::exception_ptr error_;
  bool stop_{};
  std::uint64_t session_{}, finished_{};
  alignas(64) std::atomic<std::uint64_t> job_{0};
  alignas(64) std::atomic<bool> asleep_{true};
  alignas(64) std::atomic<int> waiting_{0};
  alignas(64) std::atomic<std::uint64_t> phase_{0};
};

}  // namespace gufo::npu

#endif  // GUFO_FAMILIES_QWEN_NPU_CPU_TEAM_HPP_
