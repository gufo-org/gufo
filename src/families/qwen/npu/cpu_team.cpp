#include "src/families/qwen/npu/cpu_team.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstddef>
#include <utility>

#include "src/platform/os/cpu_topology.hpp"

namespace gufo::npu {

CpuTeam::CpuTeam(int threads) : threads_(std::max(1, threads)) {
  try {
    Start();
  } catch (...) {
    Stop();  // a thread failed to start: joinable threads must not leak
    throw;
  }
}

CpuTeam::~CpuTeam() {
  Stop();
}

int CpuTeam::Allowed() {
  return int(gufo::platform::AllowedCpus().size());
}

// Joins the threads started so far.
void CpuTeam::Stop() noexcept {
  {
    std::lock_guard lock(mutex_);
    stop_ = true;
  }
  asleep_.store(true);
  wake_.notify_all();
  for (auto& t : team_)
    t.join();
  team_.clear();
}

void CpuTeam::Start() {
  std::vector<std::vector<int>> groups = gufo::platform::LastLevelCacheGroups();
  const auto group = [&](int t) {
    return std::size_t(t) * groups.size() / std::size_t(threads_);
  };
  // Pin only when every group has a CPU for each thread placed in it: two
  // spinning threads on one CPU wait a time slice at every barrier.
  for (std::size_t g = 0; g < groups.size(); ++g) {
    std::size_t placed = 0;
    for (int t = 0; t < threads_; ++t)
      placed += group(t) == g;
    if (groups[g].size() < placed) {
      groups.clear();
      break;
    }
  }
  for (int t = 0; t < threads_; ++t)
    team_.emplace_back(
        [this, t,
         cpus = groups.empty() ? std::vector<int>() : groups[group(t)]] {
          if (!cpus.empty())
            gufo::platform::PinCurrentThread(cpus);
          Loop(t);
        });
}

void CpuTeam::Loop(int t) {
  std::uint64_t seen = 0, done = 0;
  for (;;) {
    {
      std::unique_lock lock(mutex_);
      wake_.wait(lock, [&] { return stop_ || session_ != seen; });
      if (stop_)
        return;
      seen = session_;
    }
    if (t == 0) {
      std::exception_ptr failure;
      try {
        (*body_)();
      } catch (...) {
        failure = std::current_exception();
      }
      asleep_.store(true, std::memory_order_release);
      std::lock_guard lock(mutex_);
      error_ = failure;
      finished_ = seen;
      ended_.notify_all();
      continue;
    }
    while (!asleep_.load(std::memory_order_acquire)) {
      const std::uint64_t now = job_.load(std::memory_order_acquire);
      if (now == done) {
        _mm_pause();
        continue;
      }
      done = now;
      (*step_)(t);
      Barrier();
    }
  }
}

void CpuTeam::Begin(const std::function<void()>& body) {
  std::lock_guard lock(mutex_);
  body_ = &body;
  asleep_.store(false, std::memory_order_release);
  ++session_;
  wake_.notify_all();
}

void CpuTeam::Finish() {
  std::unique_lock lock(mutex_);
  ended_.wait(lock, [&] { return finished_ == session_; });
  if (error_)
    std::rethrow_exception(std::exchange(error_, nullptr));
}

void CpuTeam::Run(const std::function<void(int)>& step) {
  step_ = &step;
  job_.fetch_add(1, std::memory_order_release);
  step(0);
  Barrier();
}

void CpuTeam::Barrier() noexcept {
  const std::uint64_t now = phase_.load(std::memory_order_relaxed);
  if (waiting_.fetch_add(1, std::memory_order_acq_rel) + 1 == threads_) {
    waiting_.store(0, std::memory_order_relaxed);
    phase_.store(now + 1, std::memory_order_release);
    return;
  }
  while (phase_.load(std::memory_order_acquire) == now)
    _mm_pause();
}

}  // namespace gufo::npu
