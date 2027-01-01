#ifndef GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_ENGRAM_READ_WATCH_H_
#define GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_ENGRAM_READ_WATCH_H_

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <utility>

/* Says in the log when the host waits for Engram rows that arrive far too
 * slowly. Nothing else shows such a wait: the GPU runs dry, and the other rank
 * of a TP2 pair only sees a late peer.
 *
 * The time waited cannot tell a slow drive from a long job: a pass of 16,384
 * tokens reads 393,216 rows per Engram layer, 39 s on a healthy drive at its
 * slowest. So the rows read in each Config::window of a wait decide. Healthy
 * drives deliver 10,000 to 170,000 rows/s, the least while they throttle
 * themselves. A pair that paused for up to 38 s got about 2,400, estimated from
 * the lengths of its pauses. Waits shorter than Config::window are never looked
 * at.
 *
 * A slow wait logs one line while it runs and one when it ends. For
 * Config::quiet after the first line, other slow waits get none; one that is
 * still slow after that does. The next line counts those that ended without. */
class EngramReadWatch {
public:
  using Clock = std::chrono::steady_clock;
  struct Config {
    std::chrono::milliseconds window{5000};
    std::chrono::milliseconds quiet{60000};
    uint64_t least_rows_per_s = 5000;
  };
  /* A wait: who waits for what, and its rows, as a running count of the rows
   * read and the count at which it ends. */
  struct Reads {
    int rank = -1;   // of a TP2 pair
    int layer = -1;  // the Engram layer, or -1 when unused rows are awaited
    const char* file = "";
    uint64_t end = 0;
  };
  using Log = std::function<void(const std::string&)>;

  explicit EngramReadWatch(Log log) : EngramReadWatch(std::move(log), {}) {}
  EngramReadWatch(Log log, Config config)
      : log_(std::move(log)), config_(config) {}

  /* Waits on `done_cv` until done(). `lock` guards both functions; it is
   * released while a line is logged. */
  template<typename Done, typename RowsRead>
  void Wait(std::unique_lock<std::mutex>& lock,
            std::condition_variable& done_cv, const Reads& reads, Done done,
            RowsRead rows_read) {
    if (done())
      return;
    const Clock::time_point start = Clock::now();
    const uint64_t first = rows_read();
    Clock::time_point window_start = start;
    uint64_t window_first = first;
    bool slow = false, logged = false;
    while (!done_cv.wait_until(lock, window_start + config_.window, done)) {
      const Clock::time_point now = Clock::now();
      const uint64_t rows = rows_read();
      if (!logged && Rate(rows - window_first, now - window_start) <
                         config_.least_rows_per_s) {
        slow = true;
        logged = !quiet_until_ || now >= *quiet_until_;
        if (logged) {
          quiet_until_ = now + config_.quiet;
          Say(lock, "waiting", reads, rows - first, reads.end - first,
              now - start);
        }
      }
      window_start = now;
      window_first = rows;
    }
    if (logged)
      Say(lock, "done", reads, reads.end - first, reads.end - first,
          Clock::now() - start);
    else if (slow)
      ++unlogged_;
  }

private:
  static uint64_t Rate(uint64_t rows, Clock::duration time) {
    return (uint64_t)((double)rows /
                      std::chrono::duration<double>(time).count());
  }

  void Say(std::unique_lock<std::mutex>& lock, const char* state,
           const Reads& reads, uint64_t rows, uint64_t of,
           Clock::duration waited) {
    std::string line = std::string("event=engram_reads_slow state=") + state;
    if (reads.rank >= 0)
      line += " rank=" + std::to_string(reads.rank);
    line +=
        " layer=" + (reads.layer >= 0 ? std::to_string(reads.layer) : "none") +
        " waited_ms=" +
        std::to_string(
            std::chrono::duration_cast<std::chrono::milliseconds>(waited)
                .count()) +
        " rows=" + std::to_string(rows) + " of=" + std::to_string(of) +
        " rows_per_s=" + std::to_string(Rate(rows, waited)) +
        " unlogged_waits=" + std::to_string(std::exchange(unlogged_, 0)) +
        " file=" + reads.file;
    lock.unlock();
    log_(line);
    lock.lock();
  }

  Log log_;
  Config config_;
  std::optional<Clock::time_point> quiet_until_;
  uint64_t unlogged_ = 0;  // slow waits since the last line
};

#endif  // GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_ENGRAM_READ_WATCH_H_
