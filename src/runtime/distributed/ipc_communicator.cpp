#include "src/runtime/distributed/ipc_communicator.hpp"

#include <hip/hip_runtime.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "src/runtime/distributed/tp_exchange_kernels.hpp"

namespace gufo::distributed {
namespace {

constexpr std::uint32_t kIpcMagic = 0x43504947U;  // "GIPC"
constexpr std::uint32_t kIpcVersion = 2U;
constexpr std::size_t kRingSlots = 4;
constexpr std::uint32_t kFastSlots = 4;
constexpr std::size_t kFastSlotBytes = std::size_t{4} << 20;
constexpr std::size_t kCommEvents = 8;
constexpr std::size_t kSdmaThresholdBytes = 65536;
constexpr std::size_t kFastAllReduceMaxBytes = std::size_t{512} << 10;

struct IpcHello {
  std::uint32_t magic{kIpcMagic};
  std::uint32_t version{kIpcVersion};
  std::uint32_t rank{0};
  std::int32_t hip_device{0};
  std::uint64_t window_bytes{0};
  std::uint64_t fast_offset{0};
  std::uint64_t fast_slot_bytes{0};
  std::uint64_t flag_offset{0};
  std::uint64_t host_hash{0};
  hipIpcMemHandle_t handle{};
};

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

std::uint64_t LocalHostHash() {
  std::string id;
  std::ifstream f("/etc/machine-id");
  if (f) {
    std::getline(f, id);
  }
  if (id.empty()) {
    char host[256] = {};
    if (gethostname(host, sizeof(host) - 1) == 0) {
      id = host;
    }
  }
  // FNV-1a 64-bit.
  std::uint64_t h = 14695981039346656037ULL;
  for (unsigned char c : id) {
    h ^= c;
    h *= 1099511628211ULL;
  }
  return h;
}

std::size_t AlignUp(std::size_t value, std::size_t align) noexcept {
  return (value + align - 1) / align * align;
}

std::size_t EffectiveWindowBytes(std::size_t configured) noexcept {
  return AlignUp(std::max<std::size_t>(configured, 4096), 4096);
}

class HipIpcCommunicator final : public TpCommunicator {
public:
  HipIpcCommunicator(IpcCommunicatorConfig config, net::Socket watch_socket)
      : config_(std::move(config)), watch_socket_(watch_socket) {
    config_.window_bytes = EffectiveWindowBytes(config_.window_bytes);
  }

  ~HipIpcCommunicator() override {
    stop_watch_.store(true, std::memory_order_release);
    if (watch_thread_.joinable()) {
      watch_thread_.join();
    }
    int prev_device = 0;
    const bool restore = hipGetDevice(&prev_device) == hipSuccess;
    (void)hipSetDevice(config_.hip_device);
    if (comm_stream_ != nullptr) {
      (void)hipStreamSynchronize(comm_stream_);
      (void)hipStreamDestroy(comm_stream_);
      comm_stream_ = nullptr;
    }
    for (auto& ev : comm_events_) {
      if (ev != nullptr) {
        (void)hipEventDestroy(ev);
        ev = nullptr;
      }
    }
    for (auto& ev : comm_done_events_) {
      if (ev != nullptr) {
        (void)hipEventDestroy(ev);
        ev = nullptr;
      }
    }
    if (abort_stream_ != nullptr) {
      (void)hipStreamSynchronize(abort_stream_);
      (void)hipStreamDestroy(abort_stream_);
      abort_stream_ = nullptr;
    }
    if (peer_ipc_base_ != nullptr) {
      (void)hipIpcCloseMemHandle(peer_ipc_base_);
      peer_ipc_base_ = nullptr;
    }
    for (auto& mapped : opened_peer_bases_) {
      if (mapped.base != nullptr) {
        (void)hipIpcCloseMemHandle(mapped.base);
      }
    }
    opened_peer_bases_.clear();
    if (local_ipc_base_ != nullptr) {
      (void)hipFree(local_ipc_base_);
      local_ipc_base_ = nullptr;
    }
    if (arrivals_ != nullptr) {
      (void)hipFree(arrivals_);
      arrivals_ = nullptr;
    }
    if (fast_arrivals_ != nullptr) {
      (void)hipFree(fast_arrivals_);
      fast_arrivals_ = nullptr;
    }
    if (d_fast_seq_ != nullptr) {
      (void)hipFree(d_fast_seq_);
      d_fast_seq_ = nullptr;
    }
    if (timed_out_ != nullptr) {
      (void)hipHostFree(timed_out_);
      timed_out_ = nullptr;
    }
    if (restore) {
      (void)hipSetDevice(prev_device);
    }
  }

  bool Initialize(TpBootstrap& bootstrap, std::string* error) {
    if (config_.rank > 1) {
      SetError(error, "HIP IPC communicator supports rank 0 or 1 only");
      return false;
    }
    if (hipSetDevice(config_.hip_device) != hipSuccess) {
      SetError(error, "hipSetDevice(" + std::to_string(config_.hip_device) +
                          ") failed");
      return false;
    }
    int clock_khz = 0;
    if (hipDeviceGetAttribute(&clock_khz, hipDeviceAttributeWallClockRate,
                              config_.hip_device) != hipSuccess ||
        clock_khz <= 0) {
      (void)hipGetLastError();
      clock_khz = 100000;  // 100 MHz safe fallback
    }
    const auto timeout_ms =
        std::max<std::int64_t>(1000, config_.exchange_timeout.count());
    wait_ticks_ = static_cast<std::uint64_t>(clock_khz) *
                  static_cast<std::uint64_t>(timeout_ms);

    fast_slot_bytes_ = kFastSlotBytes;
    fast_offset_ = AlignUp(kRingSlots * config_.window_bytes, 4096);
    flag_offset_ = AlignUp(fast_offset_ + kFastSlots * fast_slot_bytes_, 4096);
    total_ipc_bytes_ = flag_offset_ + 4096;
    auto hip_check = [&](hipError_t e, const char* what) {
      if (e != hipSuccess) {
        SetError(error, std::string("HIP IPC ") + what +
                            " failed: " + hipGetErrorString(e));
        return false;
      }
      return true;
    };
    hipError_t alloc_err = hipExtMallocWithFlags(
        &local_ipc_base_, total_ipc_bytes_, hipDeviceMallocUncached);
    if (alloc_err != hipSuccess) {
      (void)hipGetLastError();
      alloc_err = hipMalloc(&local_ipc_base_, total_ipc_bytes_);
    }
    int least_prio = 0;
    int greatest_prio = 0;
    (void)hipDeviceGetStreamPriorityRange(&least_prio, &greatest_prio);
    if (!hip_check(alloc_err, "hipMalloc(window)") ||
        !hip_check(hipMemset(local_ipc_base_, 0, total_ipc_bytes_),
                   "hipMemset(window)") ||
        !hip_check(hipMalloc(&arrivals_, sizeof(std::uint32_t)),
                   "hipMalloc(arrivals)") ||
        !hip_check(hipMemset(arrivals_, 0, sizeof(std::uint32_t)),
                   "hipMemset(arrivals)") ||
        !hip_check(hipMalloc(&fast_arrivals_, sizeof(std::uint32_t)),
                   "hipMalloc(fast_arrivals)") ||
        !hip_check(hipMemset(fast_arrivals_, 0, sizeof(std::uint32_t)),
                   "hipMemset(fast_arrivals)") ||
        !hip_check(hipMalloc(&d_fast_seq_, sizeof(std::uint64_t)),
                   "hipMalloc(d_fast_seq)") ||
        !hip_check(hipMemset(d_fast_seq_, 0, sizeof(std::uint64_t)),
                   "hipMemset(d_fast_seq)") ||
        !hip_check(hipHostMalloc(&timed_out_, sizeof(std::uint32_t),
                                 hipHostMallocMapped | hipHostMallocCoherent),
                   "hipHostMalloc(timed_out)") ||
        !hip_check(
            hipStreamCreateWithFlags(&abort_stream_, hipStreamNonBlocking),
            "hipStreamCreateWithFlags(abort)") ||
        !hip_check(hipStreamCreateWithPriority(
                       &comm_stream_, hipStreamNonBlocking, greatest_prio),
                   "hipStreamCreateWithPriority(comm)")) {
      return false;
    }
    for (auto& ev : comm_events_) {
      if (!hip_check(hipEventCreateWithFlags(&ev, hipEventDisableTiming),
                     "hipEventCreateWithFlags(comm)")) {
        return false;
      }
    }
    for (auto& ev : comm_done_events_) {
      if (!hip_check(hipEventCreateWithFlags(&ev, hipEventDisableTiming),
                     "hipEventCreateWithFlags(comm_done)")) {
        return false;
      }
    }
    *timed_out_ = 0;

    local_fast_slots_ = reinterpret_cast<float*>(
        static_cast<std::uint8_t*>(local_ipc_base_) + fast_offset_);
    local_arrived_ = reinterpret_cast<std::uint64_t*>(
        static_cast<std::uint8_t*>(local_ipc_base_) + flag_offset_);
    local_fast_flag_ = reinterpret_cast<std::uint64_t*>(
        static_cast<std::uint8_t*>(local_ipc_base_) + flag_offset_ + 64);
    local_sp_flag_ = reinterpret_cast<std::uint64_t*>(
        static_cast<std::uint8_t*>(local_ipc_base_) + flag_offset_ + 128);

    IpcHello mine{};
    mine.rank = config_.rank;
    mine.hip_device = config_.hip_device;
    mine.window_bytes = config_.window_bytes;
    mine.fast_offset = fast_offset_;
    mine.fast_slot_bytes = fast_slot_bytes_;
    mine.flag_offset = flag_offset_;
    mine.host_hash = LocalHostHash();
    if (const hipError_t e = hipIpcGetMemHandle(&mine.handle, local_ipc_base_);
        e != hipSuccess) {
      SetError(error, std::string("hipIpcGetMemHandle failed: ") +
                          hipGetErrorString(e));
      return false;
    }

    std::vector<std::uint8_t> remote_bytes;
    if (!bootstrap.Exchange(
            {reinterpret_cast<const std::uint8_t*>(&mine), sizeof(mine)},
            &remote_bytes, error)) {
      return false;
    }
    if (remote_bytes.size() != sizeof(IpcHello)) {
      SetError(error, "TP IPC bootstrap received wrong hello size");
      return false;
    }
    IpcHello peer{};
    std::memcpy(&peer, remote_bytes.data(), sizeof(peer));
    if (peer.magic != kIpcMagic || peer.version != kIpcVersion) {
      SetError(error, "TP IPC bootstrap received invalid header");
      return false;
    }
    if (peer.rank != 1 - config_.rank) {
      SetError(error, "TP IPC peer reported mismatched rank");
      return false;
    }
    if (peer.host_hash != mine.host_hash) {
      SetError(error, "TP IPC requires both ranks on the same host");
      return false;
    }
    if (peer.hip_device == mine.hip_device) {
      SetError(error,
               "TP IPC requires distinct HIP devices (both ranks on GPU " +
                   std::to_string(mine.hip_device) + ")");
      return false;
    }
    if (peer.window_bytes != mine.window_bytes ||
        peer.fast_offset != mine.fast_offset ||
        peer.fast_slot_bytes != mine.fast_slot_bytes ||
        peer.flag_offset != mine.flag_offset) {
      SetError(error, "TP IPC ranks disagree on window size");
      return false;
    }
    peer_device_ = peer.hip_device;

    int can_access = 0;
    if (hipDeviceCanAccessPeer(&can_access, config_.hip_device, peer_device_) !=
            hipSuccess ||
        can_access == 0) {
      SetError(error, "HIP P2P not supported between GPU " +
                          std::to_string(config_.hip_device) + " and GPU " +
                          std::to_string(peer_device_));
      return false;
    }
    const hipError_t p2p_err = hipDeviceEnablePeerAccess(peer_device_, 0);
    if (p2p_err != hipSuccess && p2p_err != hipErrorPeerAccessAlreadyEnabled) {
      SetError(error, std::string("hipDeviceEnablePeerAccess failed: ") +
                          hipGetErrorString(p2p_err));
      return false;
    }
    if (p2p_err == hipErrorPeerAccessAlreadyEnabled) {
      (void)hipGetLastError();
    }

    if (const hipError_t e = hipIpcOpenMemHandle(&peer_ipc_base_, peer.handle,
                                                 hipIpcMemLazyEnablePeerAccess);
        e != hipSuccess) {
      SetError(error, std::string("hipIpcOpenMemHandle failed: ") +
                          hipGetErrorString(e));
      return false;
    }
    peer_fast_slots_ = reinterpret_cast<float*>(
        static_cast<std::uint8_t*>(peer_ipc_base_) + fast_offset_);
    peer_arrived_ = reinterpret_cast<std::uint64_t*>(
        static_cast<std::uint8_t*>(peer_ipc_base_) + flag_offset_);
    peer_fast_flag_ = reinterpret_cast<std::uint64_t*>(
        static_cast<std::uint8_t*>(peer_ipc_base_) + flag_offset_ + 64);
    peer_sp_flag_ = reinterpret_cast<std::uint64_t*>(
        static_cast<std::uint8_t*>(peer_ipc_base_) + flag_offset_ + 128);

    if (watch_socket_ != net::kInvalidSocket) {
      watch_thread_ = std::thread([this] { WatchPeer(); });
    }
    return true;
  }

  [[nodiscard]] std::uint32_t rank() const noexcept override {
    return config_.rank;
  }
  [[nodiscard]] int device_index() const noexcept override {
    return config_.hip_device;
  }
  [[nodiscard]] std::string Describe() const override {
    return "transport=hip_ipc hip_device=" +
           std::to_string(config_.hip_device) +
           " peer_device=" + std::to_string(peer_device_) +
           " window_mib=" + std::to_string(config_.window_bytes >> 20) +
           " slots=" + std::to_string(kRingSlots);
  }
  [[nodiscard]] std::size_t MaxPartialBytes() const noexcept override {
    return config_.window_bytes;
  }
  [[nodiscard]] Resident ResidentBytes() const noexcept override {
    return {.device_bytes = total_ipc_bytes_ + sizeof(std::uint32_t),
            .pinned_host_bytes = sizeof(std::uint32_t)};
  }

  [[nodiscard]] bool BeginOperation(std::uint64_t scope_id,
                                    std::string* error) override {
    const std::lock_guard lock(mutex_);
    if (!CheckPoisonLocked(error)) {
      return false;
    }
    if (in_operation_) {
      SetError(error, "TP IPC operation already active");
      return false;
    }
    in_operation_ = true;
    scope_id_ = scope_id;
    return true;
  }

  [[nodiscard]] bool EndOperation(std::uint64_t scope_id,
                                  std::string* error) override {
    const std::lock_guard lock(mutex_);
    if (!in_operation_ || scope_id_ != scope_id) {
      SetError(error, "TP IPC EndOperation scope mismatch");
      return false;
    }
    in_operation_ = false;
    if (!started_.empty()) {
      SetError(error, "TP IPC EndOperation with unfinished StartPartial");
      return false;
    }
    return CheckPoisonLocked(error);
  }

  [[nodiscard]] const float* ExchangePartial(const float* data,
                                             std::size_t bytes,
                                             hipStream_t stream,
                                             std::string* error) override {
    QueuedPartial q;
    if (!QueuePartial(bytes, &q, error)) {
      return nullptr;
    }
    StagePartial(data, q.send, bytes / sizeof(float), q.arrivals, q.ready,
                 q.arrived, q.value, stream);
    WaitValue(q.arrived, q.value, q.wait_ticks, q.timed_out, stream);
    return q.peer;
  }

  [[nodiscard]] bool StartPartial(const float* data, std::size_t bytes,
                                  hipStream_t stream,
                                  std::string* error) override {
    QueuedPartial q;
    {
      const std::lock_guard lock(mutex_);
      if (started_.size() >= 2) {
        SetError(error, "TP IPC StartPartial exceeded 2 in-flight exchanges");
        return false;
      }
    }
    std::string start_err;
    if (!QueueStartPartial(data, bytes, stream, &q, &start_err)) {
      if (!start_err.empty()) {
        SetError(error, std::move(start_err));
        return false;
      }
      if (!QueuePartial(bytes, &q, error)) {
        return false;
      }
      StagePartial(data, q.send, bytes / sizeof(float), q.arrivals, q.ready,
                   q.arrived, q.value, stream);
    }
    const std::lock_guard lock(mutex_);
    started_.push_back({q, bytes, stream});
    return true;
  }

  [[nodiscard]] const float* FinishPartial(std::size_t bytes,
                                           std::string* error) override {
    StartedExchange entry;
    {
      const std::lock_guard lock(mutex_);
      if (!CheckPoisonLocked(error)) {
        return nullptr;
      }
      if (started_.empty() || started_.front().bytes != bytes) {
        SetError(error, "TP IPC FinishPartial mismatch");
        return nullptr;
      }
      entry = started_.front();
      started_.pop_front();
    }
    WaitValue(entry.partial.arrived, entry.partial.value,
              entry.partial.wait_ticks, entry.partial.timed_out, entry.stream);
    return entry.partial.peer;
  }

  [[nodiscard]] bool QueuePartial(std::size_t bytes, QueuedPartial* partial,
                                  std::string* error) override {
    const std::lock_guard lock(mutex_);
    if (!CheckPoisonLocked(error)) {
      return false;
    }
    if (bytes > config_.window_bytes || bytes % sizeof(float) != 0) {
      SetError(error, "TP IPC exchange of " + std::to_string(bytes) +
                          " bytes exceeds window (" +
                          std::to_string(config_.window_bytes) + ")");
      return false;
    }
    const std::uint64_t value = ++sequence_;
    const std::size_t slot = static_cast<std::size_t>((value - 1) % kRingSlots);
    const std::size_t offset = slot * config_.window_bytes;
    partial->send = reinterpret_cast<float*>(
        static_cast<std::uint8_t*>(peer_ipc_base_) + offset);
    partial->peer = reinterpret_cast<const float*>(
        static_cast<const std::uint8_t*>(local_ipc_base_) + offset);
    partial->ready = peer_arrived_;
    partial->arrived = local_arrived_;
    partial->value = value;
    partial->arrivals = arrivals_;
    partial->timed_out = timed_out_;
    partial->wait_ticks = wait_ticks_;
    return true;
  }

  [[nodiscard]] bool CheckQueued(std::string* error) override {
    const std::lock_guard lock(mutex_);
    if (!CheckPoisonLocked(error)) {
      return false;
    }
    if (*timed_out_ != 0) {
      poison_error_ = "TP IPC peer exchange timed out";
      poisoned_.store(true, std::memory_order_release);
      SetError(error, poison_error_);
      return false;
    }
    return true;
  }

  [[nodiscard]] bool SupportsDeviceGraph() const noexcept override {
    return true;
  }

  [[nodiscard]] bool GetDeviceFastRing(
      DeviceFastRing* out) const noexcept override {
    if (out == nullptr || peer_fast_slots_ == nullptr ||
        local_fast_slots_ == nullptr) {
      return false;
    }
    out->peer_slots = peer_fast_slots_;
    out->local_slots = local_fast_slots_;
    out->slot_floats = fast_slot_bytes_ / sizeof(float);
    out->slot_mask = kFastSlots - 1u;
    out->peer_flag = peer_fast_flag_;
    out->local_flag = local_fast_flag_;
    out->d_seq = d_fast_seq_;
    out->timed_out = timed_out_;
    out->wait_ticks = wait_ticks_;
    return true;
  }

  [[nodiscard]] bool QueueBarrier(hipStream_t stream,
                                  std::string* error) override {
    if (poisoned_.load(std::memory_order_acquire)) {
      const std::lock_guard lock(mutex_);
      return CheckPoisonLocked(error);
    }
    IpcBarrier(peer_fast_flag_, local_fast_flag_, d_fast_seq_, timed_out_,
               wait_ticks_, stream);
    return true;
  }

  [[nodiscard]] bool QueueStartPartial(const float* data, std::size_t bytes,
                                       hipStream_t stream,
                                       QueuedPartial* partial,
                                       std::string* error) override {
    if (bytes < kSdmaThresholdBytes) {
      return false;
    }
    hipStreamCaptureStatus cap_status = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(stream, &cap_status) == hipSuccess &&
        cap_status != hipStreamCaptureStatusNone) {
      return false;
    }
    if (!QueuePartial(bytes, partial, error)) {
      return false;
    }
    const std::size_t ev_idx =
        comm_event_idx_.fetch_add(1, std::memory_order_relaxed) % kCommEvents;
    hipEvent_t ev = comm_events_[ev_idx];
    if (const hipError_t e = hipEventRecord(ev, stream); e != hipSuccess) {
      SetError(error, std::string("TP IPC comm hipEventRecord failed: ") +
                          hipGetErrorString(e));
      return false;
    }
    if (const hipError_t e = hipStreamWaitEvent(comm_stream_, ev, 0);
        e != hipSuccess) {
      SetError(error, std::string("TP IPC comm hipStreamWaitEvent failed: ") +
                          hipGetErrorString(e));
      return false;
    }
    if (const hipError_t e = hipMemcpyAsync(
            partial->send, data, bytes, hipMemcpyDeviceToDevice, comm_stream_);
        e != hipSuccess) {
      SetError(error, std::string("TP IPC comm hipMemcpyAsync failed: ") +
                          hipGetErrorString(e));
      return false;
    }
    hipEvent_t done_ev = comm_done_events_[ev_idx];
    if (const hipError_t e = hipEventRecord(done_ev, comm_stream_);
        e != hipSuccess) {
      SetError(error, std::string("TP IPC comm done hipEventRecord failed: ") +
                          hipGetErrorString(e));
      return false;
    }
    partial->send_done = done_ev;
    SignalValue(partial->ready, partial->arrived, partial->value, comm_stream_);
    return true;
  }

  [[nodiscard]] bool QueueFusedAllReduce(float* data, std::size_t bytes,
                                         hipStream_t stream,
                                         std::string* error) override {
    if (poisoned_.load(std::memory_order_acquire)) {
      const std::lock_guard lock(mutex_);
      return CheckPoisonLocked(error);
    }
    // Use the GPU-autonomous fast IPC ring for decode, speculative verify, and
    // C=2..8 batched decode sizes (<= 512 KiB, i.e. 1..64 tokens); larger
    // prefill payloads use the overlapped SDMA comm_stream_ path.
    if (bytes > kFastAllReduceMaxBytes || bytes > fast_slot_bytes_ ||
        bytes % sizeof(float) != 0) {
      return false;
    }
    FusedIpcAllReduceF32(data, peer_fast_slots_, local_fast_slots_,
                         fast_slot_bytes_ / sizeof(float), kFastSlots,
                         peer_fast_flag_, local_fast_flag_, d_fast_seq_,
                         fast_arrivals_, timed_out_, wait_ticks_,
                         bytes / sizeof(float), stream);
    return true;
  }

  [[nodiscard]] bool QueueAllGather(const float* local_src, float* peer_dst,
                                    std::size_t bytes, hipStream_t stream,
                                    std::string* error) override {
    if (poisoned_.load(std::memory_order_acquire)) {
      const std::lock_guard lock(mutex_);
      return CheckPoisonLocked(error);
    }
    if (bytes > fast_slot_bytes_ || bytes % sizeof(float) != 0) {
      SetError(error, "TP IPC AllGather exceeds fast slot");
      return false;
    }
    IpcAllGatherF32(local_src, peer_dst, peer_fast_slots_, local_fast_slots_,
                    fast_slot_bytes_ / sizeof(float), kFastSlots,
                    peer_fast_flag_, local_fast_flag_, d_fast_seq_,
                    fast_arrivals_, timed_out_, wait_ticks_,
                    bytes / sizeof(float), stream);
    return true;
  }

  [[nodiscard]] bool QueueAllGatherRows(const float* local_packed,
                                        float* full_out, std::size_t rows,
                                        std::size_t half_cols,
                                        hipStream_t stream,
                                        std::string* error) override {
    if (poisoned_.load(std::memory_order_acquire)) {
      const std::lock_guard lock(mutex_);
      return CheckPoisonLocked(error);
    }
    const std::size_t bytes = rows * half_cols * sizeof(float);
    if (bytes > fast_slot_bytes_ || (half_cols % 4 != 0)) {
      SetError(error, "TP IPC AllGatherRows exceeds fast slot or alignment");
      return false;
    }
    IpcAllGatherRowsF32(local_packed, full_out, peer_fast_slots_,
                        local_fast_slots_, fast_slot_bytes_ / sizeof(float),
                        kFastSlots, peer_fast_flag_, local_fast_flag_,
                        d_fast_seq_, fast_arrivals_, timed_out_, wait_ticks_,
                        rows, half_cols, config_.rank, stream);
    return true;
  }

  [[nodiscard]] bool MapPeerPointer(const void* local_ptr, void** peer_out,
                                    hipStream_t stream,
                                    std::string* error) override {
    if (local_ptr == nullptr || peer_out == nullptr) {
      SetError(error, "MapPeerPointer received null pointer");
      return false;
    }
    int prev = 0;
    const bool restore = hipGetDevice(&prev) == hipSuccess;
    (void)hipSetDevice(config_.hip_device);
    struct PeerPtrMsg {
      hipIpcMemHandle_t handle{};
      std::size_t offset{0};
    };
    PeerPtrMsg mine{};
    hipDeviceptr_t base_ptr = nullptr;
    std::size_t base_size = 0;
    const hipError_t range_err = hipMemGetAddressRange(
        &base_ptr, &base_size,
        reinterpret_cast<hipDeviceptr_t>(const_cast<void*>(local_ptr)));
    if (range_err != hipSuccess || base_ptr == nullptr) {
      if (restore)
        (void)hipSetDevice(prev);
      SetError(error, std::string("MapPeerPointer hipMemGetAddressRange: ") +
                          hipGetErrorString(range_err));
      return false;
    }
    mine.offset = reinterpret_cast<std::uintptr_t>(local_ptr) -
                  reinterpret_cast<std::uintptr_t>(base_ptr);
    const hipError_t handle_err =
        hipIpcGetMemHandle(&mine.handle, reinterpret_cast<void*>(base_ptr));
    if (handle_err != hipSuccess) {
      if (restore)
        (void)hipSetDevice(prev);
      SetError(error, std::string("MapPeerPointer hipIpcGetMemHandle: ") +
                          hipGetErrorString(handle_err));
      return false;
    }
    PeerPtrMsg peer{};
    if (!TransferBulk(&mine, sizeof(mine), false, &peer, sizeof(peer), false,
                      stream, error)) {
      if (restore)
        (void)hipSetDevice(prev);
      return false;
    }
    void* peer_base = nullptr;
    for (const auto& entry : opened_peer_bases_) {
      if (std::memcmp(&entry.handle, &peer.handle, sizeof(peer.handle)) == 0) {
        peer_base = entry.base;
        break;
      }
    }
    if (peer_base == nullptr) {
      const hipError_t open_err = hipIpcOpenMemHandle(
          &peer_base, peer.handle, hipIpcMemLazyEnablePeerAccess);
      if (open_err != hipSuccess) {
        if (restore)
          (void)hipSetDevice(prev);
        SetError(error, std::string("MapPeerPointer hipIpcOpenMemHandle: ") +
                            hipGetErrorString(open_err));
        return false;
      }
      opened_peer_bases_.push_back({peer.handle, peer_base});
    }
    *peer_out = static_cast<std::uint8_t*>(peer_base) + peer.offset;
    if (restore)
      (void)hipSetDevice(prev);
    return true;
  }

  [[nodiscard]] bool QueueSpSignal(std::uint64_t seq, hipStream_t stream,
                                   std::string* error) override {
    if (poisoned_.load(std::memory_order_acquire)) {
      const std::lock_guard lock(mutex_);
      return CheckPoisonLocked(error);
    }
    SignalValue(peer_sp_flag_, local_arrived_, seq, stream);
    return true;
  }

  [[nodiscard]] bool QueueSpWait(std::uint64_t seq, hipStream_t stream,
                                 std::string* error) override {
    if (poisoned_.load(std::memory_order_acquire)) {
      const std::lock_guard lock(mutex_);
      return CheckPoisonLocked(error);
    }
    WaitValue(local_sp_flag_, seq, wait_ticks_, timed_out_, stream);
    return true;
  }

  [[nodiscard]] bool TransferBulk(const void* send_data, std::size_t send_bytes,
                                  bool send_is_device, void* recv_data,
                                  std::size_t recv_bytes, bool recv_is_device,
                                  hipStream_t stream,
                                  std::string* error) override {
    {
      const std::lock_guard lock(mutex_);
      if (!CheckPoisonLocked(error)) {
        return false;
      }
      if (!started_.empty()) {
        SetError(error, "TP IPC TransferBulk called with exchange in flight");
        return false;
      }
    }
    const std::size_t max_bytes = std::max(send_bytes, recv_bytes);
    if (max_bytes == 0) {
      return true;
    }
    const auto* src = static_cast<const std::uint8_t*>(send_data);
    auto* dst = static_cast<std::uint8_t*>(recv_data);
    std::size_t sent = 0;
    std::size_t recvd = 0;
    while (sent < send_bytes || recvd < recv_bytes) {
      QueuedPartial q;
      if (!QueuePartial(0, &q, error)) {
        return false;
      }
      const std::size_t s_chunk =
          std::min(send_bytes - sent, config_.window_bytes);
      const std::size_t r_chunk =
          std::min(recv_bytes - recvd, config_.window_bytes);
      if (s_chunk > 0) {
        const hipError_t e = hipMemcpyAsync(
            q.send, src + sent, s_chunk,
            send_is_device ? hipMemcpyDeviceToDevice : hipMemcpyHostToDevice,
            stream);
        if (e != hipSuccess) {
          Abort(std::string("TP IPC TransferBulk send failed: ") +
                hipGetErrorString(e));
          SetError(error, poison_error_);
          return false;
        }
        sent += s_chunk;
      }
      // Publish sequence after the async copy completes on `stream`.
      StagePartial(q.send, q.send, 0, q.arrivals, q.ready, q.arrived, q.value,
                   stream);
      WaitValue(q.arrived, q.value, q.wait_ticks, q.timed_out, stream);
      if (r_chunk > 0) {
        const hipError_t e = hipMemcpyAsync(
            dst + recvd, q.peer, r_chunk,
            recv_is_device ? hipMemcpyDeviceToDevice : hipMemcpyDeviceToHost,
            stream);
        if (e != hipSuccess) {
          Abort(std::string("TP IPC TransferBulk recv failed: ") +
                hipGetErrorString(e));
          SetError(error, poison_error_);
          return false;
        }
        recvd += r_chunk;
      }
      // Keep bulk chunks strictly ordered across ring reuse by draining when
      // more chunks remain.
      if (sent < send_bytes || recvd < recv_bytes) {
        if (const hipError_t e = hipStreamSynchronize(stream);
            e != hipSuccess) {
          Abort(std::string("TP IPC TransferBulk sync failed: ") +
                hipGetErrorString(e));
          SetError(error, poison_error_);
          return false;
        }
        if (!CheckQueued(error)) {
          return false;
        }
      }
    }
    if (const hipError_t e = hipStreamSynchronize(stream); e != hipSuccess) {
      Abort(std::string("TP IPC TransferBulk sync failed: ") +
            hipGetErrorString(e));
      SetError(error, poison_error_);
      return false;
    }
    return CheckQueued(error);
  }

  void Abort(const std::string& reason) noexcept override {
    AbortInternal(reason, /*signal_peer=*/true);
  }

private:
  void AbortInternal(const std::string& reason, bool signal_peer) noexcept {
    const std::lock_guard lock(mutex_);
    if (!poisoned_.exchange(true, std::memory_order_acq_rel)) {
      poison_error_ = reason.empty() ? "TP IPC aborted" : reason;
    }
    SignalAbortFlagsLocked(signal_peer);
  }

  struct StartedExchange {
    QueuedPartial partial;
    std::size_t bytes{0};
    hipStream_t stream{nullptr};
  };

  bool CheckPoisonLocked(std::string* error) const {
    if (!poisoned_.load(std::memory_order_acquire)) {
      return true;
    }
    SetError(error, poison_error_.empty() ? "TP IPC communicator failed"
                                          : poison_error_);
    return false;
  }

  void SignalAbortFlagsLocked(bool signal_peer) noexcept {
    if (abort_stream_ == nullptr) {
      return;
    }
    int prev = 0;
    const bool restore = hipGetDevice(&prev) == hipSuccess;
    if (hipSetDevice(config_.hip_device) == hipSuccess) {
      if (local_arrived_ != nullptr) {
        WriteAbortFlag(local_arrived_, abort_stream_);
      }
      if (local_fast_flag_ != nullptr) {
        WriteAbortFlag(local_fast_flag_, abort_stream_);
      }
      if (local_sp_flag_ != nullptr) {
        WriteAbortFlag(local_sp_flag_, abort_stream_);
      }
      if (signal_peer) {
        if (peer_arrived_ != nullptr) {
          WriteAbortFlag(peer_arrived_, abort_stream_);
        }
        if (peer_fast_flag_ != nullptr) {
          WriteAbortFlag(peer_fast_flag_, abort_stream_);
        }
        if (peer_sp_flag_ != nullptr) {
          WriteAbortFlag(peer_sp_flag_, abort_stream_);
        }
      }
    }
    if (restore) {
      (void)hipSetDevice(prev);
    }
  }

  void WatchPeer() {
    while (!stop_watch_.load(std::memory_order_acquire)) {
      pollfd pfd{};
      pfd.fd = watch_socket_;
      pfd.events = POLLIN | POLLERR | POLLHUP;
      const int rc = ::poll(&pfd, 1, 100);
      if (rc > 0 && (pfd.revents & (POLLIN | POLLERR | POLLHUP | POLLNVAL))) {
        char probe = 0;
        const ssize_t n =
            ::recv(watch_socket_, &probe, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK &&
                       errno != EINTR)) {
          AbortInternal("TP IPC peer process disconnected",
                        /*signal_peer=*/false);
          return;
        }
      }
    }
  }

  IpcCommunicatorConfig config_;
  net::Socket watch_socket_{net::kInvalidSocket};
  int peer_device_{-1};
  std::size_t fast_offset_{0};
  std::size_t fast_slot_bytes_{0};
  std::size_t flag_offset_{0};
  std::size_t total_ipc_bytes_{0};
  std::uint64_t wait_ticks_{0};

  void* local_ipc_base_{nullptr};
  void* peer_ipc_base_{nullptr};
  float* local_fast_slots_{nullptr};
  float* peer_fast_slots_{nullptr};
  std::uint64_t* local_arrived_{nullptr};
  std::uint64_t* peer_arrived_{nullptr};
  std::uint64_t* local_fast_flag_{nullptr};
  std::uint64_t* peer_fast_flag_{nullptr};
  std::uint64_t* local_sp_flag_{nullptr};
  std::uint64_t* peer_sp_flag_{nullptr};
  struct OpenedPeerBase {
    hipIpcMemHandle_t handle{};
    void* base{nullptr};
  };
  std::vector<OpenedPeerBase> opened_peer_bases_;
  std::uint32_t* arrivals_{nullptr};
  std::uint32_t* fast_arrivals_{nullptr};
  std::uint64_t* d_fast_seq_{nullptr};
  std::uint32_t* timed_out_{nullptr};
  hipStream_t abort_stream_{nullptr};
  hipStream_t comm_stream_{nullptr};
  std::array<hipEvent_t, kCommEvents> comm_events_{};
  std::array<hipEvent_t, kCommEvents> comm_done_events_{};
  std::atomic<std::size_t> comm_event_idx_{0};

  mutable std::mutex mutex_;
  std::atomic<bool> poisoned_{false};
  std::string poison_error_;
  bool in_operation_{false};
  std::uint64_t scope_id_{0};
  std::uint64_t sequence_{0};
  std::deque<StartedExchange> started_;

  std::atomic<bool> stop_watch_{false};
  std::thread watch_thread_;
};

}  // namespace

std::shared_ptr<TpCommunicator> CreateIpcCommunicator(
    const IpcCommunicatorConfig& config, TpBootstrap& bootstrap,
    std::string* error) {
  auto comm = std::make_shared<HipIpcCommunicator>(config, bootstrap.watch());
  if (!comm->Initialize(bootstrap, error)) {
    return nullptr;
  }
  return comm;
}

}  // namespace gufo::distributed
