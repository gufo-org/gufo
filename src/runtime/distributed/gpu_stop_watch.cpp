#include "src/runtime/distributed/gpu_stop_watch.hpp"

#include <string>

#include "src/platform/os/gpu_queue_remap.hpp"
#include "src/runtime/logging/logging.hpp"

namespace gufo::distributed {
namespace {

using server::Logger;

long long Milliseconds(GpuStopWatch::Clock::duration time) {
  return std::chrono::duration_cast<std::chrono::milliseconds>(time).count();
}

}  // namespace

void GpuStopWatch::Look(Clock::time_point now) {
  if (now < next_ || !active()) {
    return;
  }
  while (tried_ < platform::kGpuQueueIds) {
    const int id = (first_ + tried_++) % platform::kGpuQueueIds;
    if (config_.remap(id)) {
      queue_ = id;
      ++remaps_;
      next_ = config_.now() + config_.remap_time;
      return;
    }
  }
  tried_ = 0;
  next_ = now + stop_time_;
  if (++round_ == config_.rounds) {
    Logger::Error("tp", "event=gpu_queue_stopped waited_ms=" +
                            std::to_string(Milliseconds(now - start_)) +
                            " remaps=" + std::to_string(remaps_));
    queue_ = -1;
  }
}

void GpuStopWatch::Progress() {
  if (queue_ < 0) {
    return;
  }
  *last_ = queue_;
  Warn("gpu_queue_restarted");
  queue_ = -1;
}

GpuStopWatch::~GpuStopWatch() {
  if (queue_ >= 0) {
    Warn("gpu_queue_remapped");
  }
}

void GpuStopWatch::Warn(const char* event) const {
  Logger::Warn("tp", "event=" + std::string(event) + " waited_ms=" +
                         std::to_string(Milliseconds(config_.now() - start_)) +
                         " queue=" + std::to_string(queue_) +
                         " remaps=" + std::to_string(remaps_));
}

}  // namespace gufo::distributed
