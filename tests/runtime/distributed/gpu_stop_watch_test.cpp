// When a rank remaps its GPU queues, on a clock of the test's own: not before
// the stop time, one queue at a time, first the one that helped last, and no
// longer than the configured rounds.

#include "src/runtime/distributed/gpu_stop_watch.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace {

using gufo::distributed::GpuStopConfig;
using gufo::distributed::GpuStopWatch;
using std::chrono::milliseconds;

void Require(bool condition, const std::string& message) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", message.c_str());
    std::exit(1);
  }
}

constexpr std::size_t kNarrow = 4096;
constexpr std::size_t kWide = 2 << 20;

/// A process with GPU queues 0, 1 and 2; each remap takes 5 ms.
struct Fixture {
  GpuStopWatch::Clock::time_point now{};
  std::vector<int> remapped;
  int last{0};
  GpuStopConfig config{.stop_time = milliseconds(250),
                       .wide_stop_time = milliseconds(3000),
                       .remap_time = milliseconds(20),
                       .rounds = 2,
                       .remap =
                           [this](int id) {
                             if (id > 2) {
                               return false;
                             }
                             now += milliseconds(5);
                             remapped.push_back(id);
                             return true;
                           },
                       .now = [this] { return now; }};

  /// Looks every millisecond for `time`.
  void Wait(GpuStopWatch& watch, milliseconds time) {
    for (const auto end = now + time; now < end; now += milliseconds(1)) {
      watch.Look(now);
    }
  }
};

void AnOrdinaryWaitRemapsNothing() {
  Fixture f;
  GpuStopWatch watch(f.config, f.now, kNarrow, &f.last);
  f.Wait(watch, milliseconds(250));
  watch.Progress();
  Require(f.remapped.empty(), "a wait below the stop time remapped a queue");
}

void AWidePassWaitsLonger() {
  Fixture f;
  GpuStopWatch watch(f.config, f.now, kWide, &f.last);
  f.Wait(watch, milliseconds(3000));
  Require(f.remapped.empty(), "a wide pass was not given its longer time");
  f.Wait(watch, milliseconds(1));
  Require(f.remapped == std::vector<int>{0}, "a wide pass is never remapped");
}

void QueuesAreRemappedOneAtATime() {
  Fixture f;
  GpuStopWatch watch(f.config, f.now, kNarrow, &f.last);
  f.Wait(watch, milliseconds(251));
  Require(f.remapped == std::vector<int>{0}, "the first remap is not queue 0");
  f.Wait(watch, milliseconds(19));
  Require(f.remapped.size() == 1, "the second remap did not wait");
  f.Wait(watch, milliseconds(8));
  Require(f.remapped == std::vector<int>{0, 1}, "the second is not queue 1");
  watch.Progress();
  Require(f.last == 1, "the queue that helped is not remembered");

  f.remapped.clear();
  GpuStopWatch later(f.config, f.now, kNarrow, &f.last);
  f.Wait(later, milliseconds(330));
  Require(f.remapped == std::vector<int>{1, 2, 0},
          "a later stop does not start with the queue that helped");
}

void ItGivesUpAfterItsRounds() {
  Fixture f;
  GpuStopWatch watch(f.config, f.now, kNarrow, &f.last);
  f.Wait(watch, milliseconds(10'000));
  Require(f.remapped == std::vector<int>{0, 1, 2, 0, 1, 2},
          "two rounds are not two remaps of each queue");
  Require(!watch.active(), "the watch did not end");
}

/// One line per watch that remapped a queue, however it ends; none otherwise.
void EveryRemapIsLogged() {
  const std::string path = "gpu_stop_watch_test.log";
  if (std::freopen(path.c_str(), "w", stderr) == nullptr) {
    std::puts("FAIL: the log could not be redirected");
    std::exit(1);
  }
  const auto watch_for = [](milliseconds time, bool progress) {
    Fixture f;
    GpuStopWatch watch(f.config, f.now, kNarrow, &f.last);
    f.Wait(watch, time);
    if (progress) {
      watch.Progress();
    }
  };
  watch_for(milliseconds(250), false);
  watch_for(milliseconds(250), true);
  watch_for(milliseconds(260), true);
  watch_for(milliseconds(260), false);
  watch_for(milliseconds(10'000), false);
  watch_for(milliseconds(10'000), true);
  std::fflush(stderr);
  std::string events;
  std::ifstream log(path);
  for (std::string line; std::getline(log, line);) {
    const auto at = line.find("event=");
    if (at != std::string::npos) {
      events += line.substr(at + 6, line.find(' ', at) - at - 6) + ";";
    }
  }
  if (events !=
      "gpu_queue_restarted;gpu_queue_remapped;gpu_queue_stopped;gpu_queue_"
      "stopped;") {
    std::printf("FAIL: logged %s\n", events.c_str());
    std::exit(1);
  }
}

}  // namespace

int main() {
  AnOrdinaryWaitRemapsNothing();
  AWidePassWaitsLonger();
  QueuesAreRemappedOneAtATime();
  ItGivesUpAfterItsRounds();
  EveryRemapIsLogged();
  std::puts("distributed_gpu_stop_watch_test: ok");
}
