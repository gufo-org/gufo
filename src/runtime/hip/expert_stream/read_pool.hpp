#pragma once

/* The expert store's read pool (store.cpp): workers that read expert bytes
 * from the model files into pinned buffers and upload them, for demand
 * phases and background prefetch jobs. */

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include "src/platform/os/mapped_file.hpp"
#include "src/runtime/hip/expert_stream/file_reads.hpp"
#include "src/runtime/hip/expert_stream/store.hpp"
#include "src/runtime/mem/remap_barrier.hpp"

namespace gufo::expert_stream {

inline constexpr uint32_t kReadWorkers = 32;

struct ReadTask {
  platform::PlatformFile file;
  platform::PlatformFile direct;
  uint64_t offset;
  uint64_t bytes;
  uint8_t* destination;
  /* Prefetch bookkeeping of the owning job; null for demand reads. */
  std::atomic<uint64_t>* job_bytes = nullptr;
  std::atomic<bool>* job_failed = nullptr;
};

/* A background read job submitted between demand phases. Workers run its
 * tasks whenever no demand phase is active; the next prepare of the same
 * layer adopts the still-unrun tasks of the experts it routes into its
 * phase, any other prepare drops the job after the in-flight tasks drain.
 * Tasks are grouped per expert so adoption can skip unrouted experts:
 * waiting for a wrong prediction would cost the phase its whole read. */
struct PrefetchJob {
  std::vector<ReadTask> tasks;
  std::vector<uint32_t> task_begin;  // first task per expert
  std::vector<uint32_t> task_count;  // tasks per expert
  std::vector<uint32_t> row_of;      // compact stage row per expert
  std::vector<uint32_t> experts;     // experts the completed job stages
  std::atomic<uint64_t> bytes{0};
  std::atomic<bool> failed{false};
  uint32_t layer = 0;
  uint64_t window = 0;  // the prediction window it was built for
  /* A prefill-scale prediction; only a batch-scale prepare adopts it, so a
   * decode step never inherits a whole-prompt expert set. */
  bool wide = false;
  size_t taken = 0;  // tasks already handed to workers
};

/* The queue is sorted before dispatch. Workers read independent ranges into
 * their own pinned buffers and upload on their own streams, so the copies
 * overlap the legacy stream's kernels instead of queueing behind them; each
 * upload is awaited before its buffer is reused. Demand phases always
 * preempt the background prefetch sweep, which resumes between phases. No
 * work outlives Execute, so stage buffers and shard descriptors stay
 * valid. */
class ReadPool {
public:
  ReadPool(const std::array<uint8_t*, kReadWorkers>& buffers, int device)
      : buffers_(buffers), device_(device) {
    bool streams_ok = true;
    for (uint32_t i = 0; i < kReadWorkers && streams_ok; ++i)
      streams_ok = hipStreamCreateWithFlags(
                       &streams_[i], hipStreamNonBlocking) == hipSuccess &&
                   hipEventCreateWithFlags(&events_[i],
                                           hipEventDisableTiming) == hipSuccess;
    if (!streams_ok) {
      ReleaseResources();
      throw std::runtime_error("expert read pool streams");
    }
    try {
      for (uint32_t i = 0; i < kReadWorkers; ++i)
        threads_.emplace_back([this, i] { Work(i); });
    } catch (...) {
      Stop();
      throw;
    }
  }
  ~ReadPool() {
    Stop();
    ReleaseResources();
  }

  /* Runs one demand phase for `layer`: resolves any background job (adopting
   * a same-layer, healthy job whose reads the batch will consume, parking a
   * next-layer job for after the phase, dropping anything overtaken), lets
   * `build` assemble the task list around the adopted job, then keeps the
   * workers on it while the caller's overlap callback runs. `adopt_wide`
   * gates prefill-scale jobs, which a small batch must drop instead of
   * reading a whole prompt's experts. */
  /* Resolves the background job before a demand phase of `layer` is
   * planned: quiesces its tasks and adopts a healthy same-layer job (a wide
   * one only when adopt_wide), parks a next-layer job to resume after the
   * phase, and drops anything overtaken. Callers need the adopted job's row
   * assignment to build the weight table, which is why this is separate
   * from RunPhase. A job submitted between Resolve and RunPhase runs as
   * background after the phase and is simply double-read if it targeted
   * this layer — harmless, and rarer than the prediction it loses. Jobs are
   * matched by prediction window: `window` is the phase's own (kNoWindow
   * when nothing may be adopted), `next` the one its prepare opened. */
  std::shared_ptr<PrefetchJob> Resolve(uint64_t window, uint64_t next,
                                       bool adopt_wide,
                                       uint64_t* dropped_bytes) {
    std::unique_lock lock(mutex_);
    // One thread stops the background job at a time: a submission that is
    // replacing it finishes first. Two waiters would race on pf_idle_: if the
    // submission woke first it restarted the workers with pf_stop_ cleared,
    // so they never signalled this wait again (a hang); if this wait woke
    // first it reset pf_, which the submission then dereferenced.
    pf_idle_.wait(lock, [this] { return !resolving_; });
    if (!pf_run_)
      return nullptr;
    std::shared_ptr<PrefetchJob> job;
    pf_stop_ = true;
    resolving_ = true;
    pf_idle_.wait(lock, [this] { return pf_inflight_ == 0; });
    pf_run_ = false;
    pf_stop_ = false;
    resolving_ = false;
    pf_->taken = pf_next_;
    if (pf_->window == window && !pf_->failed.load() &&
        (adopt_wide || !pf_->wide))
      job = pf_;  // its un-run, routed tasks join the phase
    else if (pf_->window == next && !pf_->failed.load())
      parked_ = pf_;  // the next window's half is free; resume after
    else
      *dropped_bytes += pf_->bytes.load();
    pf_.reset();
    pf_next_ = 0;
    return job;
  }

  bool RunPhase(uint64_t next, const std::vector<ReadTask>& tasks,
                bool (*overlap)(void*, const Overlap*), void* overlap_context,
                const Overlap& info) {
    /* A phase runs once per layer of every pass and decode step, so it wakes
     * only as many workers as it has tasks: waking all 32 for a few reads
     * queued them on the mutex ahead of the thread that launches the model's
     * kernels, and cost a 400-row UD-IQ2_XXS prompt pass after a 12K-token
     * prompt 5% against 16 workers (now level). It ends once its tasks
     * finished and no prefetch task is in flight: a worker busy with one
     * joins the phase when that task ends. */
    {
      std::lock_guard lock(mutex_);
      demand_ = &tasks;
      demand_next_ = 0;
      demand_done_ = 0;
      phase_failed_.store(false);
      ++wake_;
    }
    for (size_t i = 0, n = std::min(tasks.size(), threads_.size()); i < n; ++i)
      start_.notify_one();
    const bool overlap_ok = !overlap || overlap(overlap_context, &info);
    {
      const auto wait_start = std::chrono::steady_clock::now();
      std::unique_lock lock(mutex_);
      done_.wait(lock, [this] { return PhaseDone(); });
      last_wait_ns_ = std::chrono::duration_cast<std::chrono::nanoseconds>(
                          std::chrono::steady_clock::now() - wait_start)
                          .count();
      demand_ = nullptr;
      /* After the phase: a job submitted mid-phase runs next; otherwise the
       * parked next-window job resumes. Both target `next`; anything else
       * was overtaken by events and is not queued in the first place. */
      std::shared_ptr<PrefetchJob> resume;
      if (pending_ && pending_->window == next)
        resume = std::move(pending_);
      else if (parked_ && parked_->window == next)
        resume = std::move(parked_);
      pending_.reset();
      parked_.reset();
      if (resume) {
        pf_ = std::move(resume);
        pf_next_ = pf_->taken;  // a parked job resumes where it stopped
        pf_run_ = true;
        ++wake_;
      }
    }
    /* Also wakes the workers the phase left asleep, whose older wake count
     * lets them join the resumed job: without them a cold 1500-token prompt
     * prefetched less and ran 12% slower. */
    start_.notify_all();
    return overlap_ok && !phase_failed_.load();
  }

  /* Under mutex_ during a phase: its tasks finished, and no prefetch task
   * runs. */
  bool PhaseDone() const {
    return demand_done_ == demand_->size() && pf_inflight_ == 0;
  }

  /* Time the last phase blocked on its reads after the overlapped work. */
  uint64_t last_wait_ns() const { return last_wait_ns_; }

  /* `expected` is the prediction window of the next prepare. Checked under
   * the lock a prepare's Resolve takes after advancing it, so a job that an
   * evaluation overtook while it was built never starts: its half may hold
   * the rows the current layer's kernels are reading. */
  bool SubmitPrefetch(std::shared_ptr<PrefetchJob> job,
                      const std::atomic<uint64_t>& expected) {
    std::unique_lock lock(mutex_);
    // A submission racing a phase's job resolution is simply dropped: the
    // prediction is best effort, and adopting half-resolved state is unsound.
    if (stopping_ || resolving_ || !job || job->tasks.empty() ||
        job->window != expected.load(std::memory_order_acquire))
      return false;
    if (demand_) {
      // Submitted mid-phase: run right after it, replacing any queued job
      // (a queued job has not run, so nothing is wasted).
      pending_ = std::move(job);
      return true;
    }
    if (pf_run_) {
      pf_stop_ = true;
      resolving_ = true;
      pf_idle_.wait(lock, [this] { return pf_inflight_ == 0; });
      pf_stop_ = false;
      resolving_ = false;
      orphaned_.fetch_add(pf_->bytes.load());
    }
    pf_ = std::move(job);
    pf_next_ = 0;
    pf_run_ = true;
    ++wake_;
    start_.notify_all();
    pf_idle_.notify_all();  // a Resolve may wait for this replacement
    return true;
  }

  /* Stops and drops the background job, queued or running, so the caller
   * may move slots while no phase runs (Store::Release); prefetch is best
   * effort. Its bytes count as displaced (TakeOrphaned). No submission may
   * race it. */
  void Cancel() {
    std::unique_lock lock(mutex_);
    pf_idle_.wait(lock, [this] { return !resolving_; });
    if (pf_run_) {
      pf_stop_ = true;
      resolving_ = true;
      pf_idle_.wait(lock, [this] { return pf_inflight_ == 0; });
      pf_run_ = false;
      pf_stop_ = false;
      resolving_ = false;
    }
    for (const auto* job : {&pf_, &pending_, &parked_})
      if (*job)
        orphaned_.fetch_add((*job)->bytes.load());
    pf_.reset();
    pending_.reset();
    parked_.reset();
    pf_next_ = 0;
    pf_idle_.notify_all();
  }

  /* Bytes of jobs displaced before any phase consumed them; the store folds
   * them into its statistics from its own thread. */
  uint64_t TakeOrphaned() { return orphaned_.exchange(0); }

  /* Idle for the caller's fast path: no phase is running and no prefetch
   * task is queued or in flight. A job whose tasks all completed still
   * waits for the next phase to resolve it. */
  bool Idle() {
    std::lock_guard lock(mutex_);
    return !demand_ && !pending_ && pf_inflight_ == 0 &&
           (!pf_run_ || pf_next_ >= pf_->tasks.size());
  }

  uint64_t direct_reads() const { return direct_reads_.load(); }
  uint64_t buffered_reads() const { return buffered_reads_.load(); }

private:
  void ReleaseResources() {
    for (uint32_t i = 0; i < kReadWorkers; ++i) {
      if (events_[i])
        (void)hipEventDestroy(events_[i]);
      if (streams_[i])
        (void)hipStreamDestroy(streams_[i]);
      events_[i] = nullptr;
      streams_[i] = nullptr;
    }
  }
  void Stop() {
    {
      std::lock_guard lock(mutex_);
      stopping_ = true;
    }
    start_.notify_all();
    for (std::thread& thread : threads_)
      if (thread.joinable())
        thread.join();
  }

  bool RunTask(const ReadTask& task, uint32_t index) {
    const uintptr_t raw = reinterpret_cast<uintptr_t>(buffers_[index]);
    auto* buffer = reinterpret_cast<uint8_t*>((raw + kDirectAlign - 1) /
                                              kDirectAlign * kDirectAlign);
    uint64_t skip = 0;
    const bool direct =
        read_direct(task.direct, buffer, task.bytes, task.offset, &skip);
    if (direct)
      ++direct_reads_;
    else {
      skip = 0;
      ++buffered_reads_;
    }
    if (!direct && !read_all(task.file, buffer, task.bytes, task.offset))
      return false;
    {
      // Device work of this thread's own: a remap barrier elsewhere waits
      // for it and holds the next upload back (RemapBarrier).
      const mem::DeviceWorkScope device_work;
      if (hipMemcpyAsync(task.destination, buffer + skip, task.bytes,
                         hipMemcpyHostToDevice,
                         streams_[index]) != hipSuccess ||
          hipEventRecord(events_[index], streams_[index]) != hipSuccess ||
          hipEventSynchronize(events_[index]) != hipSuccess)
        return false;
    }
    if (task.job_bytes)
      task.job_bytes->fetch_add(task.bytes);
    return true;
  }

  void Work(uint32_t index) {
    const bool device_ok = hipSetDevice(device_) == hipSuccess;
    uint64_t seen = 0;
    for (;;) {
      std::unique_lock lock(mutex_);
      start_.wait(lock, [&] { return stopping_ || wake_ != seen; });
      if (stopping_)
        return;
      seen = wake_;
      lock.unlock();
      for (;;) {
        const ReadTask* task = nullptr;
        bool demand = false;
        {
          std::lock_guard lock(mutex_);
          if (stopping_)
            return;
          if (demand_) {
            if (demand_next_ < demand_->size()) {
              task = &(*demand_)[demand_next_++];
              demand = true;
            } else {
              /* Leave the phase once: a worker that joined it from a
               * prefetch task still holds an older wake count and would
               * otherwise wake for this phase again. */
              seen = wake_;
              break;
            }
          } else if (pf_run_ && !pf_stop_ && pf_next_ < pf_->tasks.size()) {
            task = &pf_->tasks[pf_next_++];
            demand = false;
            ++pf_inflight_;
          } else {
            break;
          }
        }
        const bool ok = device_ok && RunTask(*task, index);
        std::lock_guard lock(mutex_);
        if (demand) {
          // Adopted prefetch tails carry job pointers but belong to the
          // phase, so their failure ends the evaluation like a demand read.
          if (!ok)
            phase_failed_.store(true);
          ++demand_done_;
          if (PhaseDone())
            done_.notify_one();
        } else {
          --pf_inflight_;
          if (!ok && task->job_failed)
            task->job_failed->store(true);
          if (demand_ && PhaseDone())
            done_.notify_one();
          if (pf_stop_ && pf_inflight_ == 0)
            pf_idle_.notify_all();
        }
      }
    }
  }

  std::array<uint8_t*, kReadWorkers> buffers_;
  int device_;
  std::vector<std::thread> threads_;
  std::array<hipStream_t, kReadWorkers> streams_{};
  std::array<hipEvent_t, kReadWorkers> events_{};
  std::mutex mutex_;
  std::condition_variable start_, done_, pf_idle_;
  const std::vector<ReadTask>* demand_ = nullptr;
  size_t demand_next_ = 0;
  size_t demand_done_ = 0;  // the phase's tasks finished
  std::atomic<bool> phase_failed_{false};
  std::shared_ptr<PrefetchJob> pf_, pending_, parked_;
  bool pf_run_ = false, pf_stop_ = false, resolving_ = false;
  size_t pf_next_ = 0;
  uint32_t pf_inflight_ = 0;
  uint64_t last_wait_ns_ = 0;
  uint64_t wake_ = 0;
  bool stopping_ = false;
  std::atomic<uint64_t> direct_reads_{0}, buffered_reads_{0};
  std::atomic<uint64_t> orphaned_{0};
};

}  // namespace gufo::expert_stream
