#ifndef GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_ENGRAM_POOL_H_
#define GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_ENGRAM_POOL_H_

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <gufo/ext/host.hpp>
#include <gufo/ext/platform/mapped_file.hpp>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "drive_keeper.h"
#include "engram_read_watch.h"
#include "engram_row_cache.h"
#include "model_data_internal.h"

inline constexpr uint64_t kEngramRowsPerThread = 4;

/* Pinned host rows of a batch's Engram layer: rows below split in lo, the
 * rest in hi (a wide batch's extra rows, allocated while it runs). A TP2 rank
 * packs the columns it reads. */
struct HostRows {
  float* lo = nullptr;
  float* hi = nullptr;
  uint64_t split = UINT64_MAX;
  float* row(uint64_t t, uint64_t width) const {
    return t < split ? lo + t * width : hi + (t - split) * width;
  }
};

/* The columns of each token's Engram rows this GPU's host reads in a pass of n
 * tokens: all of them, or a TP2 rank's share. */
struct EngramColumns {
  uint32_t first = 0;
  uint32_t count = DS41_ENGRAM_COLS;
  uint64_t width() const { return (uint64_t)count * DS41_ENGRAM_HEAD_DIM; }
};

/* Where the rows of a pass come from. */
struct EngramSource {
  const ds41_engram_tables* tables = nullptr;
  EngramColumns columns;
  int rank = -1;            // of a TP2 pair, for messages
  bool keep_awake = false;  // the drive, between reads (drive_keeper.h)
};

/* Persistent worker pool for parallel Engram row reads + dequant jobs. Jobs run
 * strictly in FIFO submission order (layer 1 before layer 14, current batch
 * before lookahead), eliminating per-step thread spawns and std::async. */
class EngramPool {
public:
  static constexpr uint32_t kMaxWorkers = 32;
  static constexpr uint32_t kRing = 16;

  using Dequant = bool (*)(uint32_t type, const uint8_t* row, float* out,
                           uint32_t n);
  using ReadAt = std::size_t (*)(gufo::platform::PlatformFile file,
                                 void* output, std::size_t bytes,
                                 uint64_t offset);

  explicit EngramPool(Dequant dequant)
      : EngramPool(dequant, ReadFile, {}, [](const std::string& line) {
          gufo::server::Logger::Warn("ds41", line);
        }) {}
  /* For tests: another way to read, and what becomes of the warnings. */
  EngramPool(Dequant dequant, ReadAt read_at, EngramReadWatch::Config config,
             EngramReadWatch::Log log)
      : dequant_(dequant), read_at_(read_at), watch_(std::move(log), config) {}
  ~EngramPool() { Shutdown(); }

  uint64_t Submit(const EngramSource& source, const int64_t* rows, uint32_t n,
                  HostRows out) {
    const uint64_t count = (uint64_t)n * source.columns.count;
    if (source.keep_awake)
      keeper_.Touch(source.tables->file.shard_fd[0]);
    std::unique_lock<std::mutex> lock(mu_);
    EnsureWorkersLocked();
    done_cv_.wait(lock, [&] { return tail_ - completed_ < kRing; });
    const uint64_t ticket = ++tail_;
    Job& j = ring_[(ticket - 1) % kRing];
    j.source = source;
    j.rows = rows;
    j.out = out;
    j.count = count;
    j.end = submitted_rows_ += count;
    j.chunk = Chunk(count);
    j.in_flight = 0;
    j.next.store(0, std::memory_order_relaxed);
    j.read.store(0, std::memory_order_relaxed);
    j.ok.store(true, std::memory_order_relaxed);
    if (head_ + 1 == ticket) {
      if (count == 0) {
        ok_ring_[head_ % kRing] = true;
        ++head_;
        completed_ = head_;
        done_cv_.notify_all();
      } else {
        WakeForLocked(count);
      }
    }
    return ticket;
  }

  /* `layer` is the Engram layer that needs the rows, or -1 when they are only
   * awaited before their buffers go. */
  bool Wait(uint64_t ticket, int layer = -1) {
    if (ticket == 0)
      return true;
    std::unique_lock<std::mutex> lock(mu_);
    const Job& job = ring_[(ticket - 1) % kRing];
    watch_.Wait(
        lock, done_cv_,
        {.rank = job.source.rank,
         .layer = layer,
         .file = job.source.tables->path,
         .end = job.end},
        [&] { return completed_ >= ticket; }, [&] { return RowsReadLocked(); });
    return ok_ring_[(ticket - 1) % kRing];
  }

  void Shutdown() {
    keeper_.Stop();
    {
      std::lock_guard<std::mutex> lock(mu_);
      stop_ = true;
    }
    work_cv_.notify_all();
    for (std::thread& t : workers_)
      if (t.joinable())
        t.join();
    workers_.clear();
  }

private:
  struct Job {
    EngramSource source;
    const int64_t* rows = nullptr;  // [token][DS41_ENGRAM_COLS]
    HostRows out;
    uint64_t count = 0;
    uint64_t end = 0;  // rows submitted up to this job's last
    uint64_t chunk = kEngramRowsPerThread;
    uint32_t in_flight = 0;
    std::atomic<uint64_t> next{0};  // the first row nobody claimed
    std::atomic<uint64_t> read{0};  // rows done
    std::atomic<bool> ok{true};
  };

  static std::size_t ReadFile(gufo::platform::PlatformFile file, void* output,
                              std::size_t bytes, uint64_t offset) {
    return gufo::platform::ReadFileAt(file, output, bytes, offset);
  }

  /* Rows read since the pool began. */
  uint64_t RowsReadLocked() const {
    if (head_ == tail_)
      return submitted_rows_;
    const Job& job = ring_[head_ % kRing];
    return job.end - job.count + job.read.load(std::memory_order_relaxed);
  }

  void EnsureWorkersLocked() {
    if (!workers_.empty())
      return;
    workers_.reserve(kMaxWorkers);
    for (uint32_t w = 0; w < kMaxWorkers; ++w)
      workers_.emplace_back([this] { WorkerLoop(); });
  }

  /* Rows a worker claims at a time. A decode step's 24 rows each take their
   * own worker: a row the page cache lacks is one drive read, and four of
   * them in a row on one worker outlasted the layer they hide behind. */
  static uint64_t Chunk(uint64_t count) {
    return std::clamp<uint64_t>(count / kMaxWorkers, 1, kEngramRowsPerThread);
  }

  void WakeForLocked(uint64_t count) {
    const uint64_t chunk = Chunk(count);
    const uint32_t want =
        (uint32_t)std::min<uint64_t>(kMaxWorkers, (count + chunk - 1) / chunk);
    if (want >= kMaxWorkers) {
      work_cv_.notify_all();
    } else {
      for (uint32_t i = 0; i < want; ++i)
        work_cv_.notify_one();
    }
  }

  void DrainEmptyLocked() {
    bool drained = false;
    while (head_ < tail_ && ring_[head_ % kRing].count == 0) {
      ok_ring_[head_ % kRing] = true;
      ++head_;
      completed_ = head_;
      drained = true;
    }
    if (drained)
      done_cv_.notify_all();
  }

  void WorkerLoop() {
    std::vector<uint8_t> raw;
    std::unique_lock<std::mutex> lock(mu_);
    for (;;) {
      DrainEmptyLocked();
      if (stop_)
        return;
      if (head_ >= tail_ ||
          ring_[head_ % kRing].next.load(std::memory_order_relaxed) >=
              ring_[head_ % kRing].count) {
        work_cv_.wait(lock);
        continue;
      }
      Job* job = &ring_[head_ % kRing];
      ++job->in_flight;
      const ds41_engram_tables* e = job->source.tables;
      const ds41_tensor* table = e->table;
      const uint64_t base = table->abs_offset - e->file.shard_offset[0];
      const gufo::platform::PlatformFile fd = e->file.shard_fd[0];
      const uint64_t row_bytes = e->row_bytes;
      EngramRowCache* const cache = e->rows;
      const uint32_t type = table->type;
      const int64_t* rows = job->rows;
      const EngramColumns columns = job->source.columns;
      const HostRows out = job->out;
      const uint64_t count = job->count;
      const uint64_t chunk = job->chunk;
      lock.unlock();

      if (raw.size() < row_bytes)
        raw.resize(row_bytes);
      for (;;) {
        const uint64_t i0 =
            job->next.fetch_add(chunk, std::memory_order_relaxed);
        if (i0 >= count)
          break;
        const uint64_t end = std::min(i0 + chunk, count);
        for (uint64_t i = i0; i < end; ++i) {
          if (!job->ok.load(std::memory_order_relaxed))
            break;
          const uint64_t t = i / columns.count, column = i % columns.count;
          float* dst =
              out.row(t, columns.width()) + column * DS41_ENGRAM_HEAD_DIM;
          const int64_t row =
              rows[t * DS41_ENGRAM_COLS + columns.first + column];
          if (row < 0) {
            std::fill_n(dst, DS41_ENGRAM_HEAD_DIM, 0.0f);
            continue;
          }
          const uint64_t at = base + (uint64_t)row * row_bytes;
          bool ok = cache && cache->Get(row, raw.data());
          if (!ok) {
            ok = read_at_(fd, raw.data(), row_bytes, at) == row_bytes;
            if (ok && cache)
              cache->Put(row, raw.data());
          }
          if (!ok || !dequant_(type, raw.data(), dst, DS41_ENGRAM_HEAD_DIM))
            job->ok.store(false, std::memory_order_relaxed);
        }
        job->read.fetch_add(end - i0, std::memory_order_relaxed);
      }

      lock.lock();
      --job->in_flight;
      if (job->in_flight == 0 &&
          job->next.load(std::memory_order_relaxed) >= count) {
        const bool ok = job->ok.load(std::memory_order_relaxed);
        if (!ok)
          fprintf(stderr, "ds41: Engram row read failed\n");
        ok_ring_[head_ % kRing] = ok;
        ++head_;
        completed_ = head_;
        DrainEmptyLocked();
        done_cv_.notify_all();
        if (head_ < tail_)
          WakeForLocked(ring_[head_ % kRing].count);
      }
    }
  }

  DriveKeeper keeper_;
  std::mutex mu_;
  std::condition_variable work_cv_;
  std::condition_variable done_cv_;
  std::vector<std::thread> workers_;
  Job ring_[kRing];
  bool ok_ring_[kRing] = {};
  uint64_t head_ = 0;
  uint64_t tail_ = 0;
  uint64_t completed_ = 0;
  uint64_t submitted_rows_ = 0;
  const Dequant dequant_;
  const ReadAt read_at_;
  EngramReadWatch watch_;
  bool stop_ = false;
};

#endif  // GUFO_MODELS_DEEPSEEK_V41_FLASH_RUNTIME_ENGRAM_POOL_H_
