#include "src/runtime/hip/moe_cache/ssd_batch_reader.hpp"

#include <algorithm>
#include <cerrno>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <future>
#include <iostream>
#include <limits>
#include <mutex>
#include <new>
#include <set>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "src/platform/os/mapped_file.hpp"
#include "src/platform/os/pages.hpp"

namespace gufo::storage {
namespace {

constexpr std::size_t kAlignment = SsdBatchReader::Alignment();

std::size_t AlignUp(std::size_t bytes) {
  if (bytes > std::numeric_limits<std::size_t>::max() - (kAlignment - 1))
    throw std::overflow_error("SSD scratch-buffer alignment overflows");
  return (bytes + kAlignment - 1) & ~(kAlignment - 1);
}

using platform::AllocateAligned;
using platform::FreeAligned;

bool DirectEligible(const SsdReadRequest& request) {
  return request.file_offset % kAlignment == 0 &&
         request.bytes % kAlignment == 0 &&
         reinterpret_cast<std::uintptr_t>(request.destination) % kAlignment ==
             0;
}

bool PrepareRequest(SsdReadRequest& request, std::string* error_msg) {
  request.payload_offset = 0;
  request.file_subpage_offset = 0;
  request.aligned_bytes = 0;
  request.transferred_bytes = 0;
  request.system_error = 0;
  request.completed = false;
  request.used_scratch = false;
  if (request.bytes == 0 || request.destination == nullptr) {
    if (error_msg != nullptr)
      *error_msg = "SSD read needs a non-empty range and destination";
    return false;
  }
  if (request.bytes > request.destination_capacity) {
    if (error_msg != nullptr)
      *error_msg = "SSD read destination is smaller than the payload";
    return false;
  }
  if (request.file_offset >
      std::numeric_limits<std::uint64_t>::max() - request.bytes) {
    if (error_msg != nullptr)
      *error_msg = "SSD read file range overflows";
    return false;
  }
  const auto begin = request.file_offset & ~(std::uint64_t{kAlignment} - 1);
  const auto delta = request.file_offset - begin;
  const auto end = request.file_offset + request.bytes;
  if (end > std::numeric_limits<std::uint64_t>::max() - (kAlignment - 1)) {
    if (error_msg != nullptr)
      *error_msg = "SSD read aligned range overflows";
    return false;
  }
  const auto aligned_end =
      (end + kAlignment - 1) & ~(std::uint64_t{kAlignment} - 1);
  const auto aligned_bytes = aligned_end - begin;
  if (aligned_bytes > std::numeric_limits<std::size_t>::max()) {
    if (error_msg != nullptr)
      *error_msg = "SSD read aligned range exceeds the host size range";
    return false;
  }
  request.file_subpage_offset = static_cast<std::size_t>(delta);
  request.aligned_bytes = static_cast<std::size_t>(aligned_bytes);
  request.used_scratch = !DirectEligible(request);
  if (!request.used_scratch) {
    if (request.aligned_bytes > request.destination_capacity) {
      if (error_msg != nullptr)
        *error_msg = "aligned direct-read window exceeds destination capacity";
      return false;
    }
  }
  return true;
}

std::vector<std::size_t> SortedRequestIndices(
    std::span<const SsdReadRequest> requests) {
  std::vector<std::size_t> order(requests.size());
  for (std::size_t i = 0; i < order.size(); ++i)
    order[i] = i;
  std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    const auto& left = requests[a];
    const auto& right = requests[b];
    const std::uint64_t left_begin =
        left.file_offset - left.file_subpage_offset;
    const std::uint64_t right_begin =
        right.file_offset - right.file_subpage_offset;
    return left_begin != right_begin ? left_begin < right_begin
                                     : left.aligned_bytes < right.aligned_bytes;
  });
  return order;
}

void WarnBufferedFallback(const std::filesystem::path& path, int error) {
  static std::mutex warning_mutex;
  static std::set<std::filesystem::path> warned_paths;
  const std::lock_guard<std::mutex> lock(warning_mutex);
  if (warned_paths.insert(path).second) {
    std::clog << "ssd_reader_buffered_fallback path=" << path.string()
              << " direct_open_errno=" << error << '\n';
  }
}

}  // namespace

struct SsdScratchPool::Impl {
  ~Impl() {
    for (void* buffer : buffers)
      FreeAligned(buffer);
  }

  std::vector<void*> buffers;
  std::deque<std::size_t> free;
  std::size_t buffer_bytes{0};
  std::size_t demand_waiters{0};
  std::size_t room_waiters{0};
  std::size_t speculative_waiters{0};
  mutable std::mutex mutex;
  std::condition_variable available;
};

SsdScratchPool::SsdScratchPool(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

std::shared_ptr<SsdScratchPool> SsdScratchPool::Create(
    std::size_t buffer_count, std::size_t buffer_bytes) {
  if (buffer_count == 0 || buffer_bytes == 0 ||
      buffer_count > std::numeric_limits<std::size_t>::max() / buffer_bytes) {
    throw std::invalid_argument("SSD shared scratch-pool geometry is invalid");
  }
  auto impl = std::make_unique<Impl>();
  impl->buffer_bytes = AlignUp(buffer_bytes);
  if (buffer_count >
      std::numeric_limits<std::size_t>::max() / impl->buffer_bytes) {
    throw std::invalid_argument("SSD shared scratch-pool size overflows");
  }
  impl->buffers.reserve(buffer_count);
  for (std::size_t i = 0; i < buffer_count; ++i) {
    void* buffer = AllocateAligned(impl->buffer_bytes);
    if (buffer == nullptr)
      throw std::bad_alloc();
    impl->buffers.push_back(buffer);
    impl->free.push_back(i);
  }
  return std::shared_ptr<SsdScratchPool>(new SsdScratchPool(std::move(impl)));
}

SsdScratchPool::~SsdScratchPool() = default;

std::size_t SsdScratchPool::buffer_count() const noexcept {
  return impl_ != nullptr ? impl_->buffers.size() : 0;
}

std::size_t SsdScratchPool::buffer_bytes() const noexcept {
  return impl_ != nullptr ? impl_->buffer_bytes : 0;
}

std::size_t SsdScratchPool::allocated_bytes() const noexcept {
  return buffer_count() * buffer_bytes();
}

std::size_t SsdScratchPool::Acquire(SsdReadPriority priority) {
  if (impl_ == nullptr)
    throw std::logic_error("SSD shared scratch pool is unavailable");
  std::unique_lock<std::mutex> lock(impl_->mutex);
  std::size_t& waiters =
      priority == SsdReadPriority::kDemand
          ? impl_->demand_waiters
          : (priority == SsdReadPriority::kRoom ? impl_->room_waiters
                                                : impl_->speculative_waiters);
  ++waiters;
  impl_->available.wait(lock, [&] {
    return !impl_->free.empty() &&
           (priority == SsdReadPriority::kDemand ||
            (priority == SsdReadPriority::kRoom &&
             impl_->demand_waiters == 0) ||
            (priority == SsdReadPriority::kSpeculative &&
             impl_->demand_waiters == 0 && impl_->room_waiters == 0));
  });
  --waiters;
  const std::size_t lease = impl_->free.front();
  impl_->free.pop_front();
  return lease;
}

void* SsdScratchPool::Buffer(std::size_t lease) const noexcept {
  return impl_ != nullptr && lease < impl_->buffers.size()
             ? impl_->buffers[lease]
             : nullptr;
}

void SsdScratchPool::Release(std::size_t lease) noexcept {
  if (impl_ == nullptr || lease >= impl_->buffers.size())
    return;
  {
    const std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->free.push_back(lease);
  }
  impl_->available.notify_all();
}

std::size_t SsdScratchPool::EstimateBufferBytes(
    std::size_t max_aligned_read_bytes) {
  if (max_aligned_read_bytes == 0 ||
      max_aligned_read_bytes >
          std::numeric_limits<std::size_t>::max() - kAlignment) {
    throw std::invalid_argument("SSD scratch-buffer size is invalid");
  }
  return AlignUp(max_aligned_read_bytes + kAlignment);
}

namespace {
std::size_t& NextSubmissionFaultForTest() {
  static thread_local std::size_t jobs = 0;
  return jobs;
}
}  // namespace

void SsdBatchReader::SetNextSubmissionFaultForTest(std::size_t jobs) {
  NextSubmissionFaultForTest() = jobs;
}

std::size_t SsdBatchReader::TakeNextSubmissionFaultForTest() {
  const std::size_t jobs = NextSubmissionFaultForTest();
  NextSubmissionFaultForTest() = 0;
  return jobs;
}

struct SsdBatchReader::Impl {
  struct BatchJob {
    SsdBatchReader::BatchId id{0};
    SsdReadPriority priority{SsdReadPriority::kDemand};
    std::vector<SsdReadRequest> requests;
    std::promise<SsdReadBatchResult> completion;
  };

  explicit Impl(const std::filesystem::path& path, Options options) {
    if (options.io_threads == 0 || options.io_threads > 64)
      throw std::invalid_argument("SSD reader thread count must be in 1..64");
    if (options.max_inflight_reads == 0 || options.max_inflight_reads > 64)
      throw std::invalid_argument(
          "SSD reader in-flight request limit must be in 1..64");
    if (options.max_scratch_bytes == 0 ||
        options.max_scratch_bytes >
            std::numeric_limits<std::size_t>::max() - kAlignment) {
      throw std::invalid_argument("SSD reader scratch size is invalid");
    }
    max_inflight_reads = options.max_inflight_reads;
    fail_after_published_jobs =
        SsdBatchReader::TakeNextSubmissionFaultForTest();
    scratch_pool = std::move(options.scratch_pool);
    scratch_capacity = scratch_pool != nullptr
                           ? scratch_pool->buffer_bytes()
                           : AlignUp(options.max_scratch_bytes + kAlignment);
    if (scratch_capacity == 0 ||
        (scratch_pool != nullptr && scratch_pool->buffer_count() == 0))
      throw std::invalid_argument("SSD scratch pool has no buffers");
    std::string open_error;
    fd = platform::OpenReadFile(path, &open_error);
    if (!platform::FileValid(fd)) {
      throw std::runtime_error(open_error.empty() ? "cannot open SSD reader"
                                                  : open_error);
    }
    bool direct = false;
    auto direct_fd = platform::ReopenRandomReadFile(fd, direct);
    if (platform::FileValid(direct_fd)) {
      platform::CloseFile(fd);
      fd = direct_fd;
    } else {
      WarnBufferedFallback(path, 0);
    }
    try {
      if (scratch_pool == nullptr)
        AllocateScratch(options.io_threads);
      worker_queues.resize(options.io_threads);
      workers.reserve(options.io_threads);
      for (std::size_t i = 0; i < options.io_threads; ++i) {
        workers.emplace_back([this, i] { ReadWorker(i); });
      }
      batch_worker = std::thread([this] { BatchWorker(); });
    } catch (...) {
      {
        const std::lock_guard<std::mutex> lock(batch_mutex);
        stopping = true;
      }
      batch_ready.notify_all();
      if (batch_worker.joinable())
        batch_worker.join();
      {
        const std::lock_guard<std::mutex> lock(queue_mutex);
        worker_stopping = true;
      }
      work_ready.notify_all();
      for (auto& worker : workers)
        worker.join();
      FreeScratch();
      platform::CloseFile(fd);
      fd = platform::kInvalidFile;
      throw;
    }
  }

  ~Impl() {
    {
      const std::lock_guard<std::mutex> lock(batch_mutex);
      stopping = true;
    }
    batch_ready.notify_all();
    if (batch_worker.joinable())
      batch_worker.join();
    {
      const std::lock_guard<std::mutex> lock(queue_mutex);
      worker_stopping = true;
    }
    work_ready.notify_all();
    for (auto& worker : workers) {
      if (worker.joinable())
        worker.join();
    }
    FreeScratch();
    platform::CloseFile(fd);
  }

  void AllocateScratch(std::size_t count) {
    scratch_buffers.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
      void* scratch = AllocateAligned(scratch_capacity);
      if (scratch == nullptr) {
        FreeScratch();
        throw std::bad_alloc();
      }
      scratch_buffers.push_back(scratch);
    }
  }

  void FreeScratch() {
    for (void* scratch : scratch_buffers)
      FreeAligned(scratch);
    scratch_buffers.clear();
  }

  bool ReadBatch(std::span<SsdReadRequest> requests, std::string* error_msg) {
    return ReadBatch(requests, error_msg, nullptr);
  }

  bool ReadBatch(std::span<SsdReadRequest> requests, std::string* error_msg,
                 std::uint64_t* bytes_read) {
    if (error_msg != nullptr)
      error_msg->clear();
    if (bytes_read != nullptr)
      *bytes_read = 0;
    std::vector<SsdReadRequest> owned(requests.begin(), requests.end());
    auto future =
        EnqueueBatch(std::move(owned), SsdReadPriority::kDemand, nullptr);
    SsdReadBatchResult result = future.get();
    if (result.requests.size() == requests.size())
      std::copy(result.requests.begin(), result.requests.end(),
                requests.begin());
    if (error_msg != nullptr)
      *error_msg = result.error;
    if (bytes_read != nullptr)
      *bytes_read = result.bytes_read;
    return result.success;
  }

  std::future<SsdReadBatchResult> EnqueueBatch(
      std::vector<SsdReadRequest> requests, SsdReadPriority priority,
      SsdBatchReader::BatchId* batch_id) {
    auto job = std::make_shared<BatchJob>();
    job->priority = priority;
    job->requests = std::move(requests);
    auto future = job->completion.get_future();
    if (job->requests.empty()) {
      SsdReadBatchResult result;
      result.requests = std::move(job->requests);
      result.elapsed = std::chrono::nanoseconds{0};
      result.success = true;
      job->completion.set_value(std::move(result));
      if (batch_id != nullptr)
        *batch_id = 0;
      return future;
    }
    {
      const std::lock_guard<std::mutex> lock(batch_mutex);
      if (stopping) {
        SsdReadBatchResult result;
        result.requests = std::move(job->requests);
        result.error = "SSD reader is stopping";
        job->completion.set_value(std::move(result));
        if (batch_id != nullptr)
          *batch_id = 0;
        return future;
      }
      job->id = ++next_batch_id;
      switch (priority) {
        case SsdReadPriority::kDemand:
          demand_batches.push_back(job);
          break;
        case SsdReadPriority::kRoom:
          room_batches.push_back(job);
          break;
        case SsdReadPriority::kSpeculative:
          speculative_batches.push_back(job);
          break;
      }
    }
    if (batch_id != nullptr)
      *batch_id = job->id;
    batch_ready.notify_one();
    return future;
  }

  bool PromotePrefetch(SsdBatchReader::BatchId batch_id) {
    const std::lock_guard<std::mutex> lock(batch_mutex);
    const auto promote = [&](auto& queue) {
      const auto found =
          std::find_if(queue.begin(), queue.end(),
                       [&](const auto& job) { return job->id == batch_id; });
      if (found == queue.end())
        return false;
      auto job = std::move(*found);
      queue.erase(found);
      job->priority = SsdReadPriority::kDemand;
      demand_batches.push_back(std::move(job));
      return true;
    };
    if (!promote(room_batches) && !promote(speculative_batches))
      return false;
    batch_ready.notify_one();
    return true;
  }

  bool CancelPrefetch(SsdBatchReader::BatchId batch_id) {
    std::shared_ptr<BatchJob> cancelled;
    {
      const std::lock_guard<std::mutex> lock(batch_mutex);
      const auto cancel = [&](auto& queue) {
        const auto found =
            std::find_if(queue.begin(), queue.end(),
                         [&](const auto& job) { return job->id == batch_id; });
        if (found == queue.end())
          return false;
        cancelled = std::move(*found);
        queue.erase(found);
        return true;
      };
      if (!cancel(room_batches) && !cancel(speculative_batches))
        return false;
    }
    SsdReadBatchResult result;
    result.requests = std::move(cancelled->requests);
    result.error = "prefetch batch cancelled before submission";
    result.elapsed = std::chrono::nanoseconds{0};
    result.bytes_read = 0;
    result.success = false;
    for (auto& request : result.requests) {
      request.completed = false;
      request.transferred_bytes = 0;
      request.system_error = static_cast<std::uint32_t>(
          std::make_error_code(std::errc::operation_canceled).value());
    }
    cancelled->completion.set_value(std::move(result));
    return true;
  }

  void BatchWorker() {
    for (;;) {
      std::shared_ptr<BatchJob> job;
      {
        std::unique_lock<std::mutex> lock(batch_mutex);
        batch_ready.wait(lock, [&] {
          return stopping || !demand_batches.empty() || !room_batches.empty() ||
                 !speculative_batches.empty();
        });
        if (demand_batches.empty() && room_batches.empty() &&
            speculative_batches.empty() && stopping)
          return;
        auto& queue =
            !demand_batches.empty()
                ? demand_batches
                : (!room_batches.empty() ? room_batches : speculative_batches);
        job = queue.front();
        queue.pop_front();
      }
      SsdReadBatchResult result;
      result.requests = std::move(job->requests);
      const auto start = std::chrono::steady_clock::now();
      try {
        result.success = ReadBatchInline(result.requests, &result.error,
                                         &result.bytes_read, job->priority);
      } catch (const std::exception& error) {
        // ReadBatchPosix drains published workers before rethrowing, so the
        // caller keeps its non-throwing result contract.
        result.error = error.what();
        result.success = false;
      } catch (...) {
        result.error = "SSD batch reader failed with an unknown exception";
        result.success = false;
      }
      result.elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now() - start);
      job->completion.set_value(std::move(result));
      batch_ready.notify_one();
    }
  }

  bool ReadBatchInline(std::span<SsdReadRequest> requests,
                       std::string* error_msg, std::uint64_t* bytes_read,
                       SsdReadPriority priority) {
    if (error_msg != nullptr)
      error_msg->clear();
    if (bytes_read != nullptr)
      *bytes_read = 0;
    for (auto& request : requests) {
      if (!PrepareRequest(request, error_msg))
        return false;
      if (request.used_scratch && request.aligned_bytes > scratch_capacity) {
        if (error_msg != nullptr)
          *error_msg = "unaligned SSD read exceeds the worker scratch capacity";
        return false;
      }
    }
    if (requests.empty())
      return true;
    batch_bytes_read = 0;
    const bool success = ReadBatchPosix(requests, error_msg, priority);
    if (bytes_read != nullptr)
      *bytes_read = batch_bytes_read;
    return success;
  }

  struct ReadSegment {
    std::size_t request_index{0};
    std::size_t buffer_offset{0};
  };

  struct ReadGroup {
    std::uint64_t file_offset{0};
    std::size_t bytes{0};
    std::vector<ReadSegment> segments;
  };

  struct Job {
    std::span<SsdReadRequest> requests;
    std::vector<ReadSegment> segments;
    std::uint64_t file_offset{0};
    std::size_t bytes{0};
    void* io_buffer{nullptr};
    bool uses_scratch{false};
    std::size_t scratch_lease{std::numeric_limits<std::size_t>::max()};
  };

  void ReadWorker(std::size_t worker_index) {
    for (;;) {
      Job job;
      {
        std::unique_lock<std::mutex> lock(queue_mutex);
        work_ready.wait(lock, [&] {
          return worker_stopping || !worker_queues[worker_index].empty();
        });
        if (worker_stopping && worker_queues[worker_index].empty())
          return;
        job = std::move(worker_queues[worker_index].front());
        worker_queues[worker_index].pop_front();
      }
      auto* destination = static_cast<std::uint8_t*>(job.io_buffer);
      std::size_t required = 0;
      for (const auto& segment : job.segments) {
        const auto& request = job.requests[segment.request_index];
        required =
            std::max(required, segment.buffer_offset +
                                   request.file_subpage_offset + request.bytes);
      }
      std::size_t done = 0;
      std::uint32_t error = 0;
      while (done < job.bytes) {
        const std::size_t remaining = job.bytes - done;
        const std::size_t count = platform::ReadFileAt(
            fd, destination + done, remaining, job.file_offset + done);
        if (count == 0) {
          if (done < required)
            error = static_cast<std::uint32_t>(EIO);
          break;
        }
        done += static_cast<std::size_t>(count);
        if (done >= job.bytes)
          break;
        if (done >= required && static_cast<std::size_t>(count) < remaining)
          break;
        if (done < job.bytes && (done % kAlignment != 0 ||
                                 (job.file_offset + done) % kAlignment != 0)) {
          error = static_cast<std::uint32_t>(EINVAL);
          break;
        }
      }
      for (const auto& segment : job.segments) {
        auto& request = job.requests[segment.request_index];
        const std::size_t request_end =
            segment.buffer_offset + request.file_subpage_offset + request.bytes;
        request.completed = done >= request_end;
        request.system_error = request.completed ? 0 : error;
        request.transferred_bytes =
            done > segment.buffer_offset
                ? std::min(request.aligned_bytes, done - segment.buffer_offset)
                : 0;
        if (!request.completed) {
          if (request.system_error == 0)
            request.system_error = static_cast<std::uint32_t>(EIO);
          continue;
        }
        if (job.uses_scratch) {
          std::memcpy(
              request.destination,
              destination + segment.buffer_offset + request.file_subpage_offset,
              request.bytes);
          request.payload_offset = 0;
          request.used_scratch = true;
        } else {
          request.payload_offset = request.file_subpage_offset;
          request.used_scratch = false;
        }
      }
      if (scratch_pool != nullptr &&
          job.scratch_lease != std::numeric_limits<std::size_t>::max())
        scratch_pool->Release(job.scratch_lease);
      {
        const std::lock_guard<std::mutex> lock(queue_mutex);
        ++completed;
        batch_bytes_read += done;
      }
      completion_ready.notify_one();
    }
  }

  bool ReadBatchPosix(std::span<SsdReadRequest> requests,
                      std::string* error_msg, SsdReadPriority priority) {
    const auto order = SortedRequestIndices(requests);
    std::vector<ReadGroup> groups;
    groups.reserve(order.size());
    for (const std::size_t request_index : order) {
      const auto& request = requests[request_index];
      const std::uint64_t begin =
          request.file_offset - request.file_subpage_offset;
      const std::uint64_t end = begin + request.aligned_bytes;
      bool merged = false;
      if (!groups.empty()) {
        auto& previous = groups.back();
        const std::uint64_t previous_end =
            previous.file_offset + previous.bytes;
        const std::uint64_t combined_end = std::max(previous_end, end);
        if (begin <= previous_end &&
            combined_end - previous.file_offset <= scratch_capacity) {
          previous.segments.push_back(
              {request_index,
               static_cast<std::size_t>(begin - previous.file_offset)});
          previous.bytes =
              static_cast<std::size_t>(combined_end - previous.file_offset);
          merged = true;
        }
      }
      if (!merged) {
        ReadGroup group;
        group.file_offset = begin;
        group.bytes = request.aligned_bytes;
        group.segments.push_back({request_index, 0});
        groups.push_back(std::move(group));
      }
    }
    const std::size_t wave_size =
        scratch_pool != nullptr ? std::min({max_inflight_reads, workers.size(),
                                            scratch_pool->buffer_count()})
                                : workers.size();
    for (std::size_t base = 0; base < groups.size(); base += wave_size) {
      const std::size_t count = std::min(wave_size, groups.size() - base);
      {
        const std::lock_guard<std::mutex> lock(queue_mutex);
        completed = 0;
      }
      std::size_t published = 0;
      try {
        for (std::size_t lane = 0; lane < count; ++lane) {
          const auto& group = groups[base + lane];
          std::size_t lease = std::numeric_limits<std::size_t>::max();
          bool submitted = false;
          try {
            void* scratch = nullptr;
            if (scratch_pool != nullptr) {
              lease = scratch_pool->Acquire(priority);
              scratch = scratch_pool->Buffer(lease);
            } else {
              scratch = scratch_buffers[lane];
            }
            const bool uses_scratch =
                group.segments.size() != 1 ||
                requests[group.segments.front().request_index].used_scratch;
            const auto& first_request =
                requests[group.segments.front().request_index];
            Job job{requests,
                    std::move(groups[base + lane].segments),
                    group.file_offset,
                    group.bytes,
                    uses_scratch ? scratch : first_request.destination,
                    uses_scratch,
                    lease};
            {
              const std::lock_guard<std::mutex> lock(queue_mutex);
              worker_queues[lane].push_back(std::move(job));
            }
            submitted = true;
            ++published;
            // Workers sleep on one shared condition variable with per-worker
            // queues, so notify_all is required: notify_one can wake a worker
            // whose own queue is empty, leaving this job unclaimed forever.
            work_ready.notify_all();
            if (fail_after_published_jobs != 0 &&
                published == fail_after_published_jobs) {
              fail_after_published_jobs = 0;
              throw std::runtime_error("injected SSD submission failure");
            }
          } catch (...) {
            if (!submitted && scratch_pool != nullptr &&
                lease != std::numeric_limits<std::size_t>::max())
              scratch_pool->Release(lease);
            throw;
          }
        }
        std::unique_lock<std::mutex> lock(queue_mutex);
        completion_ready.wait(lock, [&] { return completed == count; });
      } catch (...) {
        // Submission failed after some jobs were published. Wake and drain
        // them so no worker keeps reading into storage the caller is about to
        // unwind, then let the batch future carry the exception.
        work_ready.notify_all();
        if (published != 0) {
          std::unique_lock<std::mutex> lock(queue_mutex);
          completion_ready.wait(lock, [&] { return completed >= published; });
        }
        throw;
      }
    }
    for (const auto& request : requests) {
      if (!request.completed) {
        if (error_msg != nullptr)
          *error_msg = "direct SSD read failed (errno " +
                       std::to_string(request.system_error) + ")";
        return false;
      }
    }
    return true;
  }

  std::mutex batch_mutex;
  std::condition_variable batch_ready;
  std::deque<std::shared_ptr<BatchJob>> demand_batches;
  std::deque<std::shared_ptr<BatchJob>> room_batches;
  std::deque<std::shared_ptr<BatchJob>> speculative_batches;
  std::thread batch_worker;
  SsdBatchReader::BatchId next_batch_id{0};
  bool stopping{false};
  std::mutex completion_mutex;
  std::condition_variable completion_ready;
  std::size_t completed{0};
  std::uint64_t batch_bytes_read{0};
  std::vector<std::thread> workers;
  std::vector<void*> scratch_buffers;
  std::size_t scratch_capacity{0};
  std::size_t max_inflight_reads{0};
  std::size_t fail_after_published_jobs{0};
  std::shared_ptr<SsdScratchPool> scratch_pool;
  platform::PlatformFile fd{platform::kInvalidFile};
  std::mutex queue_mutex;
  std::condition_variable work_ready;
  std::vector<std::deque<Job>> worker_queues;
  bool worker_stopping{false};
};

SsdBatchReader::SsdBatchReader(std::filesystem::path path)
    : SsdBatchReader(std::move(path), Options{}) {}

SsdBatchReader::SsdBatchReader(std::filesystem::path path, Options options)
    : impl_(std::make_unique<Impl>(path, options)) {}

SsdBatchReader::~SsdBatchReader() = default;
SsdBatchReader::SsdBatchReader(SsdBatchReader&&) noexcept = default;
SsdBatchReader& SsdBatchReader::operator=(SsdBatchReader&&) noexcept = default;

bool SsdBatchReader::ReadBatch(std::span<SsdReadRequest> requests,
                               std::string* error_msg,
                               std::uint64_t* bytes_read) {
  return impl_ != nullptr && impl_->ReadBatch(requests, error_msg, bytes_read);
}

std::future<SsdReadBatchResult> SsdBatchReader::SubmitBatchAsync(
    std::vector<SsdReadRequest> requests, BatchId* batch_id, bool speculative) {
  if (impl_ == nullptr) {
    std::promise<SsdReadBatchResult> promise;
    auto future = promise.get_future();
    SsdReadBatchResult result;
    result.error = "SSD reader is unavailable";
    promise.set_value(std::move(result));
    if (batch_id != nullptr)
      *batch_id = 0;
    return future;
  }
  return impl_->EnqueueBatch(
      std::move(requests),
      speculative ? SsdReadPriority::kSpeculative : SsdReadPriority::kRoom,
      batch_id);
}

std::future<SsdReadBatchResult> SsdBatchReader::SubmitBatchDemand(
    std::vector<SsdReadRequest> requests) {
  if (impl_ == nullptr) {
    std::promise<SsdReadBatchResult> promise;
    auto future = promise.get_future();
    SsdReadBatchResult result;
    result.error = "SSD reader is unavailable";
    promise.set_value(std::move(result));
    return future;
  }
  return impl_->EnqueueBatch(std::move(requests), SsdReadPriority::kDemand,
                             nullptr);
}

bool SsdBatchReader::PromotePrefetch(BatchId batch_id) {
  return impl_ != nullptr && impl_->PromotePrefetch(batch_id);
}

bool SsdBatchReader::CancelPrefetch(BatchId batch_id) {
  return impl_ != nullptr && impl_->CancelPrefetch(batch_id);
}

}  // namespace gufo::storage
