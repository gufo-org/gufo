#include "src/runtime/hip/weight_upload.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "src/platform/os/fs.hpp"
#include "src/runtime/hip/host_allocations.hpp"

namespace gufo::hip {
namespace {

constexpr std::size_t kAlignment = 4096;
constexpr std::size_t kLargeChunkBytes = 16ULL << 20;
constexpr std::size_t kLargeReaders = 16;
constexpr std::size_t kSmallChunkBytes = 4ULL << 20;
constexpr std::size_t kSmallReaders = 8;
constexpr std::size_t kMaxColumnRanges = 16;

void PackColumnRanges(const void* payload, void* pack_buffer, std::size_t rows,
                      std::size_t src_row_bytes, std::size_t dst_row_bytes,
                      const WeightUpload::ColumnRange* ranges,
                      std::uint32_t range_count) noexcept {
  const auto* src = static_cast<const std::uint8_t*>(payload);
  auto* dst = static_cast<std::uint8_t*>(pack_buffer);
  if (range_count == 1) {
    const std::size_t off = ranges[0].src_offset;
    const std::size_t len = ranges[0].bytes;
    for (std::size_t r = 0; r < rows; ++r) {
      std::memcpy(dst + r * dst_row_bytes, src + r * src_row_bytes + off, len);
    }
    return;
  }
  for (std::size_t r = 0; r < rows; ++r) {
    const std::uint8_t* row_src = src + r * src_row_bytes;
    std::uint8_t* row_dst = dst + r * dst_row_bytes;
    for (std::uint32_t j = 0; j < range_count; ++j) {
      std::memcpy(row_dst, row_src + ranges[j].src_offset, ranges[j].bytes);
      row_dst += ranges[j].bytes;
    }
  }
}

bool ReadFully(platform::PlatformFile fd, void* buffer, std::uint64_t offset,
               std::size_t length, std::size_t required, std::error_code& ec) {
  std::size_t got = 0;
  while (got < required) {
    const auto n = platform::ReadAt(
        fd, offset + got, static_cast<char*>(buffer) + got, length - got, ec);
    if (n == 0 && ec == std::errc::interrupted) {
      continue;
    }
    if (n == 0) {
      if (!ec) {
        // End of file before the required bytes.
        ec = std::make_error_code(std::errc::io_error);
      }
      return false;
    }
    got += n;
  }
  return true;
}

}  // namespace

struct WeightUpload::State {
  struct Shard {
    platform::PlatformFile fd{platform::kInvalidFile};
    std::uint64_t size{0};
    const void* mapping{nullptr};
  };
  struct Slot {
    void* buffer{nullptr};
    void* pack_buffer{nullptr};
    hipStream_t stream{nullptr};
    // One unbuffered description per reader, reopened when the reader moves
    // to another shard: independent file objects keep concurrent readers off
    // one synchronous handle.
    platform::PlatformFile direct{platform::kInvalidFile};
    std::uint32_t direct_shard{0xffffffffu};
    // Position of the task being transferred.
    std::uint64_t running{UINT64_MAX};
  };
  struct Task {
    std::uint64_t position{0};
    std::uint32_t shard{0};
    std::uint64_t offset{0};
    std::size_t size{0};
    void* destination{nullptr};
    void* peer_destination{nullptr};
    std::size_t rows{0};
    std::size_t src_row_bytes{0};
    std::size_t dst_row_bytes{0};
    std::size_t peer_row_bytes{0};
    std::array<ColumnRange, kMaxColumnRanges> ranges{};
    std::uint32_t range_count{0};
    std::array<ColumnRange, kMaxColumnRanges> peer_ranges{};
    std::uint32_t peer_range_count{0};
  };

  std::size_t chunk_bytes{kLargeChunkBytes};
  std::vector<Shard> shards;
  HostAllocations host_allocations;
  int device{0};
  std::vector<hipStream_t> streams;
  std::vector<Slot> slots;
  std::vector<std::jthread> readers;
  std::mutex mutex;
  std::condition_variable changed;
  std::condition_variable completed;
  std::deque<Task> queue;
  std::uint64_t queued{0};
  bool stopping{false};
  std::string failure;

  ~State() {
    {
      std::lock_guard lock(mutex);
      stopping = true;
    }
    changed.notify_all();
    // Workers finish queued and in-flight copies before their buffers or the
    // caller's destinations can be freed, even on a failed upload.
    readers.clear();
    for (auto& slot : slots) {
      platform::CloseFile(slot.direct);
    }
    for (hipStream_t stream : streams) {
      (void)hipStreamDestroy(stream);
    }
    for (const auto& shard : shards) {
      platform::CloseFile(shard.fd);
    }
  }

  bool Status(std::string* error) const {
    if (!failure.empty() && error != nullptr) {
      *error = failure;
    }
    return failure.empty();
  }

  void Fail(std::string message) {
    // Caller holds mutex (or workers have not started yet).
    if (failure.empty()) {
      failure = std::move(message);
    }
    queue.clear();
    changed.notify_all();
    completed.notify_all();
  }

  void Push(Task task) {
    // Caller holds mutex.
    task.position = queued++;
    queue.push_back(task);
    changed.notify_one();
  }

  // Every task before this position is done or was dropped by a failure.
  std::uint64_t Completed() const {
    auto position = queue.empty() ? queued : queue.front().position;
    for (const auto& slot : slots) {
      position = std::min(position, slot.running);
    }
    return position;
  }

  bool EnsurePackBuffer(Slot& slot) {
    if (slot.pack_buffer != nullptr) {
      return true;
    }
    std::lock_guard lock(mutex);
    if (slot.pack_buffer != nullptr) {
      return true;
    }
    return host_allocations.Allocate(&slot.pack_buffer, chunk_bytes) ==
           hipSuccess;
  }

  std::string TransferPacked(const void* payload, Slot& slot, void* dst,
                             std::size_t rows, std::size_t src_row_bytes,
                             std::size_t dst_row_bytes,
                             const ColumnRange* ranges,
                             std::uint32_t range_count) {
    if (range_count == 0 || rows == 0 || dst_row_bytes == 0) {
      return {};
    }
    if (!EnsurePackBuffer(slot)) {
      return "weight pack staging allocation failed";
    }
    PackColumnRanges(payload, slot.pack_buffer, rows, src_row_bytes,
                     dst_row_bytes, ranges, range_count);
    auto status = hipMemcpyAsync(dst, slot.pack_buffer, rows * dst_row_bytes,
                                 hipMemcpyHostToDevice, slot.stream);
    if (status == hipSuccess) {
      status = hipStreamSynchronize(slot.stream);
    }
    if (status != hipSuccess) {
      return "weight upload failed: " + std::string(hipGetErrorString(status));
    }
    return {};
  }

  std::string Transfer(const Task& task, Slot& slot) {
    const auto& shard = shards[task.shard];
    const void* payload = slot.buffer;
    std::error_code ec;
    bool read = false;
    // Each reader keeps an unbuffered description of the shard it reads, so
    // concurrent readers never queue on one synchronous handle: Windows
    // serializes synchronous I/O per file object, not per process.
    if (slot.direct_shard != task.shard) {
      platform::CloseFile(slot.direct);
      slot.direct = platform::kInvalidFile;
      slot.direct_shard = task.shard;
    }
    if (!platform::FileValid(slot.direct)) {
      slot.direct = platform::ReopenUnbuffered(shard.fd);
    }
    if (platform::FileValid(slot.direct)) {
      const auto begin = task.offset & ~(kAlignment - 1);
      const auto skip = static_cast<std::size_t>(task.offset - begin);
      const auto length =
          (skip + task.size + kAlignment - 1) & ~(kAlignment - 1);
      read = ReadFully(slot.direct, slot.buffer, begin, length,
                       skip + task.size, ec);
      payload = static_cast<const char*>(slot.buffer) + skip;
    }
    if (!read) {
      // A failed unbuffered read retries through the buffered descriptor,
      // which reports its own error. Some filesystems accept unbuffered opens
      // but reject aligned reads, and Windows refuses an unbuffered read with
      // ERROR_NO_SYSTEM_RESOURCES when it cannot lock the pages in memory.
      ec = {};
      if (!ReadFully(shard.fd, slot.buffer, task.offset, task.size, task.size,
                     ec)) {
        return "shard read failed: " + ec.message();
      }
      payload = slot.buffer;
      platform::Advise(shard.fd, platform::AdviseHint::kDontNeed, task.offset,
                       task.size);
    }
    if (task.range_count == 0 && task.peer_range_count == 0) {
      hipError_t status = hipSuccess;
      if (task.destination != nullptr) {
        status = hipMemcpyAsync(task.destination, payload, task.size,
                                hipMemcpyHostToDevice, slot.stream);
      }
      if (status == hipSuccess && task.peer_destination != nullptr) {
        status = hipMemcpyAsync(task.peer_destination, payload, task.size,
                                hipMemcpyHostToDevice, slot.stream);
      }
      if (status == hipSuccess) {
        status = hipStreamSynchronize(slot.stream);
      }
      if (status != hipSuccess) {
        return "weight upload failed: " +
               std::string(hipGetErrorString(status));
      }
      return {};
    }
    if (auto err = TransferPacked(payload, slot, task.destination, task.rows,
                                  task.src_row_bytes, task.dst_row_bytes,
                                  task.ranges.data(), task.range_count);
        !err.empty()) {
      return err;
    }
    if (auto err =
            TransferPacked(payload, slot, task.peer_destination, task.rows,
                           task.src_row_bytes, task.peer_row_bytes,
                           task.peer_ranges.data(), task.peer_range_count);
        !err.empty()) {
      return err;
    }
    return {};
  }

  void Run(Slot& slot) {
    (void)hipSetDevice(device);
    for (;;) {
      Task task{};
      {
        std::unique_lock lock(mutex);
        changed.wait(lock, [&] { return stopping || !queue.empty(); });
        if (queue.empty()) {
          return;
        }
        task = queue.front();
        queue.pop_front();
        slot.running = task.position;
        changed.notify_one();
      }
      auto error = Transfer(task, slot);
      {
        std::lock_guard lock(mutex);
        slot.running = UINT64_MAX;
        if (!error.empty()) {
          Fail(std::move(error));
          continue;
        }
      }
      completed.notify_all();
    }
  }
};

WeightUpload::WeightUpload() : state_(std::make_unique<State>()) {}
WeightUpload::~WeightUpload() = default;

std::unique_ptr<WeightUpload> WeightUpload::Create(
    std::span<const core::GgufMappedRegion> regions, std::string* error,
    Staging staging) {
  std::unique_ptr<WeightUpload> uploader(new WeightUpload());
  auto& s = *uploader->state_;
  (void)hipGetDevice(&s.device);
  const bool small = staging == Staging::kSmall;
  s.chunk_bytes = small ? kSmallChunkBytes : kLargeChunkBytes;
  s.slots.resize(small ? kSmallReaders : kLargeReaders);
  for (const auto& region : regions) {
    auto& shard = s.shards.emplace_back();
    shard.fd = platform::DuplicateFile(region.file_descriptor);
    std::error_code ec;
    platform::FileInfo info{};
    if (!platform::FileValid(shard.fd) ||
        !platform::Stat(shard.fd, &info, ec) || info.size == 0 ||
        info.size != region.size) {
      s.Fail("cannot read the mapped GGUF shard");
      s.Status(error);
      return nullptr;
    }
    shard.size = info.size;
    shard.mapping = region.data;
  }
  for (std::size_t i = 0; i < s.slots.size(); ++i) {
    auto& slot = s.slots[i];
    // An unaligned read starts up to kAlignment - 1 bytes early and rounds
    // its end up, so a read of a full chunk needs at most one more kAlignment.
    const std::size_t bytes = s.chunk_bytes + kAlignment;
    std::string what = "host buffer of " + std::to_string(bytes) + " bytes";
    auto status = s.host_allocations.Allocate(&slot.buffer, bytes);
    if (status == hipSuccess && (!small || s.streams.empty())) {
      what = "stream";
      hipStream_t stream = nullptr;
      status = hipStreamCreateWithFlags(&stream, hipStreamNonBlocking);
      if (status == hipSuccess) {
        s.streams.push_back(stream);
      }
    }
    if (status != hipSuccess) {
      s.Fail("weight upload staging allocation failed: slot " +
             std::to_string(i) + " of " + std::to_string(s.slots.size()) +
             ", " + what + ": " + hipGetErrorName(status) + " (" +
             hipGetErrorString(status) + ")");
      s.Status(error);
      return nullptr;
    }
    slot.stream = s.streams.back();
  }
  try {
    for (auto& slot : s.slots) {
      s.readers.emplace_back([&s, &slot] { s.Run(slot); });
    }
  } catch (const std::system_error& e) {
    std::lock_guard lock(s.mutex);
    s.Fail("weight upload worker creation failed: " + std::string(e.what()));
    s.Status(error);
    return nullptr;
  }
  return uploader;
}

bool WeightUpload::Copy(std::uint32_t shard, std::uint64_t offset,
                        std::size_t size, void* device, std::string* error) {
  return CopyDual(shard, offset, size, device, nullptr, error);
}

bool WeightUpload::CopyDual(std::uint32_t shard, std::uint64_t offset,
                            std::size_t size, void* device, void* peer_device,
                            std::string* error) {
  auto& s = *state_;
  std::unique_lock lock(s.mutex);
  if (shard >= s.shards.size() || offset > s.shards[shard].size ||
      size > s.shards[shard].size - offset ||
      (size != 0 && !device && !peer_device)) {
    s.Fail("weight upload range is outside its shard");
  }
  std::size_t done = 0;
  while (s.Status(error) && done < size) {
    s.changed.wait(lock, [&] {
      return !s.failure.empty() || s.queue.size() < 2 * s.slots.size();
    });
    if (!s.Status(error)) {
      break;
    }
    const auto count = std::min(size - done, s.chunk_bytes);
    State::Task task;
    task.shard = shard;
    task.offset = offset + done;
    task.size = count;
    task.destination = device ? static_cast<char*>(device) + done : nullptr;
    task.peer_destination =
        peer_device ? static_cast<char*>(peer_device) + done : nullptr;
    s.Push(task);
    done += count;
  }
  return s.Status(error);
}

bool WeightUpload::CopyColumns(std::uint32_t shard, std::uint64_t offset,
                               std::size_t rows, std::size_t src_row_bytes,
                               std::span<const ColumnRange> ranges,
                               void* device, std::string* error,
                               std::span<const ColumnRange> peer_ranges,
                               void* peer_device) {
  auto& s = *state_;
  std::unique_lock lock(s.mutex);
  std::size_t dst_row_bytes = 0;
  std::size_t peer_row_bytes = 0;
  bool valid = shard < s.shards.size() && offset <= s.shards[shard].size &&
               rows > 0 && src_row_bytes > 0 &&
               src_row_bytes <= s.chunk_bytes &&
               rows <= (s.shards[shard].size - offset) / src_row_bytes &&
               ranges.size() <= kMaxColumnRanges &&
               peer_ranges.size() <= kMaxColumnRanges &&
               (!ranges.empty() || !peer_ranges.empty());
  if (valid) {
    for (const ColumnRange& r : ranges) {
      if (r.bytes == 0 || r.src_offset > src_row_bytes ||
          r.bytes > src_row_bytes - r.src_offset) {
        valid = false;
        break;
      }
      dst_row_bytes += r.bytes;
    }
    for (const ColumnRange& r : peer_ranges) {
      if (r.bytes == 0 || r.src_offset > src_row_bytes ||
          r.bytes > src_row_bytes - r.src_offset) {
        valid = false;
        break;
      }
      peer_row_bytes += r.bytes;
    }
    const std::size_t max_row =
        std::max({src_row_bytes, dst_row_bytes, peer_row_bytes});
    if (max_row > s.chunk_bytes || (dst_row_bytes > 0 && !device) ||
        (peer_row_bytes > 0 && !peer_device)) {
      valid = false;
    }
  }
  if (!valid) {
    s.Fail("column weight upload range is invalid");
    return s.Status(error);
  }
  const std::size_t max_row =
      std::max({src_row_bytes, dst_row_bytes, peer_row_bytes});
  const std::size_t rows_per_chunk =
      std::max<std::size_t>(1, s.chunk_bytes / max_row);
  std::size_t done_rows = 0;
  while (s.Status(error) && done_rows < rows) {
    s.changed.wait(lock, [&] {
      return !s.failure.empty() || s.queue.size() < 2 * s.slots.size();
    });
    if (!s.Status(error)) {
      break;
    }
    const std::size_t batch_rows = std::min(rows - done_rows, rows_per_chunk);
    State::Task task;
    task.shard = shard;
    task.offset =
        offset + static_cast<std::uint64_t>(done_rows) * src_row_bytes;
    task.size = batch_rows * src_row_bytes;
    task.destination = dst_row_bytes > 0 ? static_cast<char*>(device) +
                                               done_rows * dst_row_bytes
                                         : nullptr;
    task.peer_destination =
        peer_row_bytes > 0
            ? static_cast<char*>(peer_device) + done_rows * peer_row_bytes
            : nullptr;
    task.rows = batch_rows;
    task.src_row_bytes = src_row_bytes;
    task.dst_row_bytes = dst_row_bytes;
    task.peer_row_bytes = peer_row_bytes;
    task.range_count = static_cast<std::uint32_t>(ranges.size());
    std::copy(ranges.begin(), ranges.end(), task.ranges.begin());
    task.peer_range_count = static_cast<std::uint32_t>(peer_ranges.size());
    std::copy(peer_ranges.begin(), peer_ranges.end(), task.peer_ranges.begin());
    s.Push(task);
    done_rows += batch_rows;
  }
  return s.Status(error);
}

bool WeightUpload::CopyMapped(const void* source, std::size_t size,
                              void* device, std::string* error) {
  const auto address = reinterpret_cast<std::uintptr_t>(source);
  for (std::size_t i = 0; i < state_->shards.size(); ++i) {
    const auto& shard = state_->shards[i];
    const auto base = reinterpret_cast<std::uintptr_t>(shard.mapping);
    if (shard.mapping != nullptr && address >= base &&
        address - base < shard.size) {
      return Copy(static_cast<std::uint32_t>(i), address - base, size, device,
                  error);
    }
  }
  if (error)
    *error = "weight upload source is outside its mappings";
  return false;
}

std::uint64_t WeightUpload::Position() const {
  std::lock_guard lock(state_->mutex);
  return state_->queued;
}

bool WeightUpload::Wait(std::uint64_t position, std::string* error) {
  auto& s = *state_;
  std::unique_lock lock(s.mutex);
  s.completed.wait(lock, [&] { return s.Completed() >= position; });
  return s.Status(error);
}

bool WeightUpload::Finish(std::string* error) {
  return Wait(Position(), error);
}

}  // namespace gufo::hip
