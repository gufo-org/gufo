// The warning about slow Engram reads, with reader threads whose reads of a
// real file are delayed: a slow or stuck drive is named while the wait still
// runs and once more when it ends, further slow waits are only counted, and a
// long wait on a healthy drive logs nothing.

#include "runtime/engram_read_watch.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

using std::chrono::milliseconds;
using Lines = std::vector<std::string>;

std::atomic<int> failures = 0;

void Check(bool pass, const char* label, const Lines& lines) {
  if (pass)
    return;
  std::fprintf(stderr, "engram_read_watch check failed: %s\n", label);
  for (const std::string& line : lines)
    std::fprintf(stderr, "  %s\n", line.c_str());
  ++failures;
}

bool Has(const std::string& line, const char* text) {
  return line.find(text) != std::string::npos;
}

/* A drive: each row's read returns after `delay`. */
class Drive {
public:
  explicit Drive(EngramReadWatch::Config config)
      : watch_(
            [this](const std::string& line) {
              std::lock_guard lock(mutex_);  // the watch must not hold it
              lines_.push_back(line);
              reading_when_logged_.push_back(read_ < submitted_);
            },
            config) {}

  void Read(uint64_t rows, milliseconds delay, int rank = -1) {
    std::unique_lock lock(mutex_);
    submitted_ += rows;
    const uint64_t end = submitted_;
    std::thread reader([this, rows, delay] {
      std::FILE* file = std::fopen(__FILE__, "rb");
      for (uint64_t i = 0; i < rows; i++) {
        std::this_thread::sleep_for(delay);
        if (file) {
          std::rewind(file);
          (void)std::fgetc(file);
        }
        std::lock_guard read_lock(mutex_);
        if (++read_ == submitted_)
          done_.notify_all();
      }
      if (file)
        std::fclose(file);
    });
    watch_.Wait(
        lock, done_,
        {.rank = rank, .layer = 14, .file = "table.gguf", .end = end},
        [&] { return read_ >= end; }, [&] { return read_; });
    lock.unlock();
    reader.join();
  }

  Lines lines_;
  std::vector<bool> reading_when_logged_;

private:
  std::mutex mutex_;
  std::condition_variable done_;
  uint64_t submitted_ = 0, read_ = 0;
  EngramReadWatch watch_;
};

/* Windows far longer than a late wake-up; the rates differ by 10 or more. */
constexpr EngramReadWatch::Config kConfig{.window = milliseconds(200),
                                          .quiet = std::chrono::minutes(10),
                                          .least_rows_per_s = 20};

void SlowDriveIsNamedOnce() {
  Drive drive(kConfig);
  drive.Read(2, milliseconds(450), 1);
  const Lines& lines = drive.lines_;
  Check(lines.size() == 2, "one line during the wait, one after it", lines);
  if (lines.size() != 2)
    return;
  Check(drive.reading_when_logged_[0] && !drive.reading_when_logged_[1],
        "the first line comes while the rows are still read", lines);
  Check(Has(lines[0],
            "event=engram_reads_slow state=waiting rank=1 layer=14 "
            "waited_ms=") &&
            Has(lines[0], " rows=0 of=2 rows_per_s=0 ") &&
            Has(lines[0], " file=table.gguf"),
        "the line names rank, wait, rows, rate and file", lines);
  Check(Has(lines[1], "state=done rank=1 layer=14 ") &&
            Has(lines[1], " rows=2 of=2 "),
        "the last line has the whole wait", lines);

  drive.Read(1, milliseconds(450), 1);
  Check(lines.size() == 2, "a second slow wait is not logged", lines);
}

void LaterSlowWaitsAreCounted() {
  EngramReadWatch::Config config = kConfig;
  config.quiet = milliseconds(700);
  Drive drive(config);
  drive.Read(1, milliseconds(300));  // logged at 200 ms, quiet until 900
  drive.Read(1, milliseconds(300));  // slow at 500 ms: counted
  std::this_thread::sleep_for(milliseconds(700));
  drive.Read(1, milliseconds(300));
  const Lines& lines = drive.lines_;
  Check(lines.size() == 4, "the quiet time ends", lines);
  if (lines.size() != 4)
    return;
  Check(Has(lines[0], " unlogged_waits=0 ") &&
            Has(lines[2], " unlogged_waits=1 ") &&
            Has(lines[3], " unlogged_waits=0 "),
        "the next line counts the waits without one", lines);
  Check(!Has(lines[0], "rank="), "no rank without a pair", lines);
}

void HealthyDriveIsSilent() {
  Drive drive(kConfig);
  drive.Read(400, milliseconds(2));  // four windows and more
  drive.Read(1, milliseconds(20));   // a low rate, but a short wait
  Check(drive.lines_.empty(), "long and short healthy waits", drive.lines_);
}

void DriveThatStopsMidwayIsNamed() {
  Drive drive(kConfig);
  drive.Read(200, milliseconds(1));
  Check(drive.lines_.empty(), "fast reads", drive.lines_);
  drive.Read(1, milliseconds(450));
  Check(drive.lines_.size() == 2, "then a stuck one", drive.lines_);
}

}  // namespace

int main() {
  // The cases mostly sleep.
  std::thread cases[] = {std::thread(SlowDriveIsNamedOnce),
                         std::thread(LaterSlowWaitsAreCounted),
                         std::thread(HealthyDriveIsSilent),
                         std::thread(DriveThatStopsMidwayIsNamed)};
  for (std::thread& test_case : cases)
    test_case.join();
  return failures == 0 ? 0 : 1;
}
