// The Engram reader pool with delayed reads: the rows arrive whole, and a slow
// or stuck drive is named in the log while the wait still runs and once more
// when it ends. Other slow waits in the quiet time are counted, one that
// outlasts it is named too, and a long wait on a healthy drive logs nothing.

#include "runtime/engram_pool.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

using std::chrono::milliseconds;
using Lines = std::vector<std::string>;

std::atomic<int> failures = 0;

void Check(bool pass, const char* label, const Lines& lines = {}) {
  if (pass)
    return;
  std::fprintf(stderr, "engram_pool check failed: %s\n", label);
  for (const std::string& line : lines)
    std::fprintf(stderr, "  %s\n", line.c_str());
  ++failures;
}

bool Has(const std::string& line, const char* text) {
  return line.find(text) != std::string::npos;
}

constexpr uint64_t kRowBytes = sizeof(uint64_t);

/* A table whose row r holds the number r. A file's number is its delay per
 * read in milliseconds, so each pool has its own drives. */
struct Table {
  explicit Table(int delay_ms) {
    engram.file.shard_fd[0] = File(delay_ms);
    engram.table = &tensor;
    engram.row_bytes = kRowBytes;
    engram.path = path;
  }
  static gufo::platform::PlatformFile File(int delay_ms) {
    return (gufo::platform::PlatformFile)(intptr_t)delay_ms;
  }
  char path[16] = "table.gguf";
  ds41_tensor tensor{};
  ds41_engram_tables engram{};
};

std::size_t DelayedRead(gufo::platform::PlatformFile file, void* output,
                        std::size_t bytes, uint64_t offset) {
  std::this_thread::sleep_for(milliseconds((int)(intptr_t)file));
  const uint64_t row = offset / kRowBytes;
  std::memcpy(output, &row, bytes);
  return bytes;
}

bool Dequant(uint32_t, const uint8_t* raw, float* out, uint32_t n) {
  uint64_t row;
  std::memcpy(&row, raw, sizeof row);
  std::fill_n(out, n, (float)row);
  return true;
}

/* Windows far longer than a late wake-up. A rate below 100 rows/s is slow:
 * healthy reads here deliver over 1,000, slow ones under 60. */
constexpr EngramReadWatch::Config kConfig{.window = milliseconds(200),
                                          .quiet = std::chrono::minutes(10),
                                          .least_rows_per_s = 100};

class Pool {
public:
  explicit Pool(EngramReadWatch::Config config = kConfig)
      : pool_(Dequant, DelayedRead, config, [this](const std::string& line) {
          lines.push_back(line);  // by the thread in Read
        }) {}

  /* Reads `rows` rows with `delay_ms` each and checks them. */
  void Read(uint32_t rows, int delay_ms, int rank = -1, int layer = 14) {
    Table table(delay_ms);
    /* One of a token's columns: a rank reads a share of them. */
    constexpr uint32_t kColumn = 5;
    std::vector<int64_t> ids((uint64_t)rows * DS41_ENGRAM_COLS, -1);
    for (uint32_t t = 0; t < rows; t++)
      ids[(uint64_t)t * DS41_ENGRAM_COLS + kColumn] = t + 3;
    std::vector<float> out((uint64_t)rows * DS41_ENGRAM_HEAD_DIM);
    const uint64_t ticket = pool_.Submit(
        {.tables = &table.engram, .columns = {kColumn, 1}, .rank = rank},
        ids.data(), rows, {.lo = out.data()});
    Check(pool_.Wait(ticket, layer), "the reads succeed");
    bool whole = true;
    for (uint32_t t = 0; t < rows; t++)
      whole &=
          out[(uint64_t)t * DS41_ENGRAM_HEAD_DIM] == (float)(t + 3) &&
          out[(uint64_t)(t + 1) * DS41_ENGRAM_HEAD_DIM - 1] == (float)(t + 3);
    Check(whole, "every row arrives in its place");
  }

  Lines lines;

private:
  EngramPool pool_;
};

void SlowDriveIsNamedOnce() {
  Pool pool;
  const Lines& lines = pool.lines;
  pool.Read(8, 500, 1);
  Check(lines.size() == 2, "one line during the wait, one after it", lines);
  if (lines.size() != 2)
    return;
  Check(Has(lines[0],
            "event=engram_reads_slow state=waiting rank=1 layer=14 "
            "waited_ms=") &&
            Has(lines[0], " rows=0 of=8 rows_per_s=0 ") &&
            Has(lines[0], " file=table.gguf"),
        "the line names rank, wait, rows, rate and file", lines);
  Check(Has(lines[1], "state=done rank=1 layer=14 ") &&
            Has(lines[1], " rows=8 of=8 "),
        "the last line has the whole wait", lines);
  pool.Read(1, 500, 1);
  Check(lines.size() == 2, "a second slow wait is not logged", lines);
}

void RowsOfASlowWaitAreCounted() {
  Pool pool;
  pool.Read(48, 700, -1, -1);  // 32 rows by 700 ms, all by 1,400
  const Lines& lines = pool.lines;
  Check(lines.size() == 2 && Has(lines[0], " layer=none ") &&
            Has(lines[0], " rows=0 of=48 ") && !Has(lines[0], "rank=") &&
            Has(lines[1], " rows=48 of=48 "),
        "no rank without a pair, no layer for unused rows", lines);
}

void LaterSlowWaitsAreCounted() {
  EngramReadWatch::Config config = kConfig;
  config.quiet = milliseconds(1000);
  Pool pool(config);
  pool.Read(1, 300);  // named at 200 ms, quiet until 1,200
  pool.Read(1, 300);  // slow at 500 ms: counted
  std::this_thread::sleep_for(milliseconds(1000));
  pool.Read(1, 300);
  const Lines& lines = pool.lines;
  Check(lines.size() == 4, "the quiet time ends", lines);
  if (lines.size() == 4)
    Check(Has(lines[0], " unlogged_waits=0 ") &&
              Has(lines[2], " unlogged_waits=1 ") &&
              Has(lines[3], " unlogged_waits=0 "),
          "the next line counts the waits without one", lines);
}

void WaitThatOutlastsTheQuietTimeIsNamed() {
  EngramReadWatch::Config config = kConfig;
  config.quiet = milliseconds(700);
  Pool pool(config);
  pool.Read(1, 300);   // named at 200 ms, quiet until 900
  pool.Read(1, 1500);  // slow from 500 ms on, until 1,800
  const Lines& lines = pool.lines;
  Check(lines.size() == 4 && Has(lines[2], "state=waiting ") &&
            Has(lines[3], "state=done "),
        "a stuck wait is named once the quiet time is over", lines);
  for (const std::string& line : lines)
    Check(Has(line, " unlogged_waits=0 "), "and not counted as well", lines);
}

void HealthyDriveIsSilent() {
  Pool pool;
  pool.Read(4000, 5);  // three windows and more
  pool.Read(1, 50);    // a low rate, but a short wait
  Check(pool.lines.empty(), "long and short healthy waits", pool.lines);
  pool.Read(1, 500);
  Check(pool.lines.size() == 2, "then a stuck read", pool.lines);
}

}  // namespace

int main() {
  // The cases mostly sleep.
  std::thread cases[] = {std::thread(SlowDriveIsNamedOnce),
                         std::thread(RowsOfASlowWaitAreCounted),
                         std::thread(LaterSlowWaitsAreCounted),
                         std::thread(WaitThatOutlastsTheQuietTimeIsNamed),
                         std::thread(HealthyDriveIsSilent)};
  for (std::thread& test_case : cases)
    test_case.join();
  return failures == 0 ? 0 : 1;
}
