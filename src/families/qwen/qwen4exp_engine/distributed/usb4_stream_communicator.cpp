#include "src/families/qwen/qwen4exp_engine/distributed/usb4_stream_communicator.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/distributed/tp_exchange_kernels.hpp"
#include "src/families/qwen/qwen4exp_engine/distributed/tp_exchange_protocol.hpp"
#include "src/platform/os/net.hpp"
#include "src/platform/os/usb4_stream.hpp"

namespace gufo::models::qwen4exp::distributed {
namespace {

namespace usb4 = platform::usb4_stream;
using Clock = std::chrono::steady_clock;

constexpr std::uint32_t kBootstrapMagic = 0x47555354U;  // "GUST"
constexpr std::uint32_t kBootstrapVersion = 1;
constexpr std::uint32_t kBootstrapOk = 0;
constexpr std::uint32_t kBootstrapFailed = 1;
constexpr std::uint32_t kBootstrapReady = 0x47555244U;  // "GURD"
constexpr int kSetupRounds = 2;

constexpr std::uint32_t kStreamFrameMagic = 0x47555346U;  // "GUSF"
constexpr std::uint32_t kStreamFrameVersion = 1;

enum class StreamFrameKind : std::uint32_t {
  kReady = 0,
  kData = 1,
  kAbort = 2,
};

/// Fixed 64-byte frame header placed immediately before each window's payload
/// so header + payload go out in a single contiguous write() and the payload
/// remains 64-byte aligned for vectorized StagePartial / AddPeerPartial.
constexpr std::size_t kHeaderBytes = 64;
struct StreamHeader {
  std::uint32_t magic{kStreamFrameMagic};
  std::uint32_t version{kStreamFrameVersion};
  std::uint32_t kind{static_cast<std::uint32_t>(StreamFrameKind::kData)};
  std::uint32_t reserved{0};
  std::uint64_t scope_id{0};
  std::uint64_t operation_id{0};
  std::uint64_t bytes{0};
  std::uint64_t pad[3]{};
};
static_assert(sizeof(StreamHeader) == kHeaderBytes);

constexpr std::size_t kWindows = 3;
constexpr std::size_t kStartedExchanges = 4;
constexpr std::size_t kUnfinishedExchanges = 2;
static_assert(kUnfinishedExchanges < kWindows &&
              kUnfinishedExchanges <= kStartedExchanges);
constexpr std::size_t kQueuedExchanges = 4096;

constexpr std::size_t kReadyOffset = 0;
constexpr std::size_t kArrivedOffset = 64;
constexpr std::size_t kTimedOutOffset = 128;
constexpr std::size_t kFlagBytes = 4096;

// Interleave non-blocking TX and RX in 256 KiB slices so multi-MiB full-duplex
// exchanges and bulk transfers stay deadlock-free and saturate both directions.
constexpr std::size_t kIoChunkBytes = 256U << 10;
constexpr auto kSpinWindow = std::chrono::milliseconds(5);
constexpr auto kGpuWaitMargin = std::chrono::minutes(1);
constexpr auto kAbortWriteBudget = std::chrono::milliseconds(100);
constexpr auto kAbortFlushBudget = std::chrono::milliseconds(50);

struct SetupMessage {
  std::uint32_t magic{kBootstrapMagic};
  std::uint32_t version{kBootstrapVersion};
  std::uint32_t status{kBootstrapOk};
  std::uint32_t rank{0};
  std::uint64_t window_bytes{0};
};

struct ReadyMessage {
  std::uint32_t magic{kBootstrapMagic};
  std::uint32_t version{kBootstrapVersion};
  std::uint32_t status{kBootstrapOk};
  std::uint32_t ready{kBootstrapReady};
};

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

inline void SpinPause(std::uint32_t* spins) noexcept {
  if ((++*spins & 63U) == 0) {
    std::this_thread::yield();
  } else {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield");
#else
    std::this_thread::yield();
#endif
  }
}

struct SetupRounds {
  int completed{0};
  bool exchange_failed{false};
};

template<class Message>
bool SetupRound(TpBootstrap& bootstrap, SetupRounds* rounds,
                const Message& local, Message* remote, std::string* error) {
  std::vector<std::uint8_t> reply;
  if (!bootstrap.Exchange(
          std::span<const std::uint8_t>(
              reinterpret_cast<const std::uint8_t*>(&local), sizeof(local)),
          &reply, error)) {
    rounds->exchange_failed = true;
    return false;
  }
  ++rounds->completed;
  if (reply.size() != sizeof(Message)) {
    SetError(error, "TP USB4STREAM bootstrap message has the wrong size");
    return false;
  }
  std::memcpy(remote, reply.data(), sizeof(Message));
  if (remote->magic != kBootstrapMagic ||
      remote->version != kBootstrapVersion) {
    SetError(error, "TP USB4STREAM bootstrap message is not valid");
    return false;
  }
  if (remote->status != kBootstrapOk) {
    SetError(error, "the peer rank failed TP USB4STREAM setup");
    return false;
  }
  return true;
}

void FailSetup(TpBootstrap& bootstrap, const SetupRounds& rounds) noexcept {
  if (rounds.exchange_failed) {
    return;
  }
  try {
    std::string ignored;
    std::vector<std::uint8_t> reply;
    if (rounds.completed == 0) {
      SetupMessage failed;
      failed.status = kBootstrapFailed;
      if (!bootstrap.Exchange(
              std::span<const std::uint8_t>(
                  reinterpret_cast<const std::uint8_t*>(&failed),
                  sizeof(failed)),
              &reply, &ignored)) {
        return;
      }
    }
    if (rounds.completed < kSetupRounds) {
      ReadyMessage failed;
      failed.status = kBootstrapFailed;
      (void)bootstrap.Exchange(
          std::span<const std::uint8_t>(
              reinterpret_cast<const std::uint8_t*>(&failed), sizeof(failed)),
          &reply, &ignored);
    }
  } catch (...) {
    // Best effort: the peer times out or sees the closed bootstrap link.
  }
}

class Usb4StreamCommunicator final : public TpCommunicator {
public:
  Usb4StreamCommunicator(const Usb4StreamCommunicatorConfig& config,
                         std::unique_ptr<usb4::Channel> channel,
                         net::Socket watch)
      : config_(config), channel_(std::move(channel)), watch_(watch) {}
  ~Usb4StreamCommunicator() override { Cleanup(); }

  Usb4StreamCommunicator(const Usb4StreamCommunicator&) = delete;
  Usb4StreamCommunicator& operator=(const Usb4StreamCommunicator&) = delete;

  [[nodiscard]] bool Initialize(TpBootstrap& bootstrap, std::string* error) {
    SetupRounds rounds;
    if (Setup(bootstrap, &rounds, error)) {
      initialized_ = true;
      return true;
    }
    FailSetup(bootstrap, rounds);
    return false;
  }

  [[nodiscard]] std::uint32_t rank() const noexcept override {
    return config_.rank;
  }

  [[nodiscard]] int device_index() const noexcept override {
    return config_.hip_device;
  }

  [[nodiscard]] std::size_t MaxPartialBytes() const noexcept override {
    return config_.window_bytes - kHeaderBytes;
  }

  [[nodiscard]] Resident ResidentBytes() const noexcept override {
    const std::size_t windows = 2 * kWindows * config_.window_bytes;
    return {.device_bytes = sizeof(std::uint32_t),
            .pinned_host_bytes = windows + kFlagBytes};
  }

  [[nodiscard]] std::string Describe() const override {
    const std::string dev = channel_ ? channel_->path() : config_.device_path;
    return "usb4_stream=" + dev +
           " windows=host window_bytes=" + std::to_string(config_.window_bytes);
  }

  [[nodiscard]] bool BeginOperation(std::uint64_t scope_id,
                                    std::string* error) override {
    std::lock_guard lock(mutex_);
    if (!Usable(error)) {
      return false;
    }
    if (scope_id == kBulkScope) {
      SetError(error, "TP operation scope " + std::to_string(scope_id) +
                          " is reserved for bulk transfers");
      return false;
    }
    if (bound_scope_.has_value()) {
      Poison(error, "another TP operation scope is already bound");
      return false;
    }
    bound_scope_ = scope_id;
    return true;
  }

  [[nodiscard]] bool EndOperation(std::uint64_t scope_id,
                                  std::string* error) override {
    std::lock_guard lock(mutex_);
    if (!Usable(error)) {
      return false;
    }
    if (!bound_scope_.has_value()) {
      SetError(error, "TP operation scope is not bound");
      return false;
    }
    if (*bound_scope_ != scope_id) {
      Poison(error, "TP operation scope end mismatch: bound=" +
                        std::to_string(*bound_scope_) +
                        " requested=" + std::to_string(scope_id));
      return false;
    }
    if (started_ != 0 || queued_ != 0) {
      Poison(error, "TP operation scope ended with exchanges in flight");
      return false;
    }
    bound_scope_.reset();
    return true;
  }

  [[nodiscard]] const float* ExchangePartial(const float* data,
                                             std::size_t bytes,
                                             hipStream_t stream,
                                             std::string* error) override {
    std::lock_guard lock(mutex_);
    if (!CheckExchange(data, bytes, error)) {
      return nullptr;
    }
    if (started_ != 0 || queued_ != 0) {
      Poison(error, "TP exchange started with overlapped ones in flight");
      return nullptr;
    }
    if (!CopyAndWait(SendHostWindow(next_operation_) + kHeaderBytes, data,
                     bytes, hipMemcpyDeviceToHost, stream)) {
      Poison(error, "HIP staging of a TP exchange failed");
      return nullptr;
    }
    std::string transfer_error;
    const float* peer =
        Transfer(*bound_scope_, next_operation_, bytes, &transfer_error);
    if (peer == nullptr) {
      Poison(error, std::move(transfer_error));
      return nullptr;
    }
    ++next_operation_;
    return peer;
  }

  [[nodiscard]] bool StartPartial(const float* data, std::size_t bytes,
                                  hipStream_t stream,
                                  std::string* error) override {
    std::lock_guard lock(mutex_);
    if (!CheckExchange(data, bytes, error)) {
      return false;
    }
    if (queued_ != 0 || started_ >= kUnfinishedExchanges) {
      Poison(error, "too many overlapped TP exchanges in flight");
      return false;
    }
    if (std::string worker_error; !StartWorker(&worker_error)) {
      Poison(error, std::move(worker_error));
      return false;
    }
    const std::uint64_t operation = next_operation_;
    hipEvent_t ready = ready_events_[operation % kStartedExchanges];
    if (hipEventRecord(ready, stream) != hipSuccess) {
      Poison(error, "overlapped TP exchange event record failed");
      return false;
    }
    {
      std::lock_guard jobs(jobs_mutex_);
      jobs_.push_back({.ready = ready,
                       .data = data,
                       .bytes = bytes,
                       .scope_id = *bound_scope_,
                       .operation_id = operation});
    }
    ++next_operation_;
    ++started_;
    jobs_ready_.notify_one();
    return true;
  }

  [[nodiscard]] const float* FinishPartial(std::size_t bytes,
                                           std::string* error) override {
    {
      std::lock_guard lock(mutex_);
      if (started_ == 0) {
        Poison(error, "no overlapped TP exchange is in flight");
        return nullptr;
      }
    }
    Finished finished;
    bool arrived = false;
    {
      std::unique_lock jobs(jobs_mutex_);
      arrived = finished_ready_.wait_for(
          jobs, config_.exchange_timeout + kGpuWaitMargin, [this] {
            return !finished_.empty() ||
                   worker_failed_.load(std::memory_order_acquire);
          });
      if (arrived && finished_.empty()) {
        finished.error = "the TP exchange thread failed (out of memory)";
      } else if (arrived) {
        finished = std::move(finished_.front());
        finished_.pop_front();
      }
    }
    std::lock_guard lock(mutex_);
    --started_;
    if (!arrived) {
      Poison(error, "an overlapped TP exchange did not finish in time");
      return nullptr;
    }
    if (finished.peer != nullptr && !Usable(error)) {
      return nullptr;
    }
    if (finished.peer != nullptr && finished.bytes != bytes) {
      finished.peer = nullptr;
      finished.error = "overlapped TP exchange size mismatch";
    }
    if (finished.peer == nullptr) {
      Poison(error, finished.error);
    }
    return finished.peer;
  }

  [[nodiscard]] bool QueuePartial(std::size_t bytes, QueuedPartial* partial,
                                  std::string* error) override {
    std::lock_guard lock(mutex_);
    if (!CheckExchange(reinterpret_cast<const float*>(flags_device_), bytes,
                       error)) {
      return false;
    }
    if (started_ != 0 || queued_ == kQueuedExchanges) {
      Poison(error, "TP exchange queued with too many in flight");
      return false;
    }
    if (std::string worker_error; !StartWorker(&worker_error)) {
      Poison(error, std::move(worker_error));
      return false;
    }
    const std::uint64_t operation = next_operation_;
    auto* flags = static_cast<std::uint8_t*>(flags_device_);
    *partial = {
        .send = reinterpret_cast<float*>(SendDeviceWindow(operation) +
                                         kHeaderBytes),
        .peer = reinterpret_cast<const float*>(ReceiveDeviceWindow(operation) +
                                               kHeaderBytes),
        .ready = reinterpret_cast<std::uint64_t*>(flags + kReadyOffset),
        .arrived =
            reinterpret_cast<const std::uint64_t*>(flags + kArrivedOffset),
        .value = operation + 1,
        .arrivals = static_cast<std::uint32_t*>(arrivals_),
        .timed_out = reinterpret_cast<std::uint32_t*>(flags + kTimedOutOffset),
        .wait_ticks = wait_ticks_,
    };
    {
      std::lock_guard jobs(jobs_mutex_);
      jobs_.push_back({.bytes = bytes,
                       .scope_id = *bound_scope_,
                       .operation_id = operation,
                       .queued = true});
    }
    ++next_operation_;
    ++queued_;
    jobs_ready_.notify_one();
    return true;
  }

  [[nodiscard]] bool CheckQueued(std::string* error) override {
    std::lock_guard lock(mutex_);
    if (!poisoned_.load(std::memory_order_acquire) &&
        Flag<std::uint32_t>(kTimedOutOffset).load(std::memory_order_acquire) !=
            0) {
      Poison(nullptr, "a GPU wait for a queued TP exchange timed out");
    }
    return Usable(error);
  }

  [[nodiscard]] bool TransferBulk(const void* send_data, std::size_t send_bytes,
                                  bool send_is_device, void* recv_data,
                                  std::size_t recv_bytes, bool recv_is_device,
                                  hipStream_t stream,
                                  std::string* error) override {
    std::lock_guard lock(mutex_);
    if (!Usable(error)) {
      return false;
    }
    if (started_ != 0 || queued_ != 0) {
      Poison(error, "TP bulk transfer started with exchanges in flight");
      return false;
    }
    if ((send_bytes != 0 && send_data == nullptr) ||
        (recv_bytes != 0 && recv_data == nullptr)) {
      Poison(error, "TP bulk transfer buffer is invalid");
      return false;
    }
    constexpr std::size_t kBulkChunkBytes = 32ULL << 20;
    const std::size_t chunk_cap =
        std::min(kBulkChunkBytes, MaxPartialBytes() & ~(kHeaderBytes - 1));
    std::size_t sent = 0;
    std::size_t received = 0;
    while (sent < send_bytes || received < recv_bytes) {
      if (next_operation_ == std::numeric_limits<std::uint64_t>::max()) {
        Poison(error, "TP exchange sequence exhausted");
        return false;
      }
      const std::size_t send_chunk = std::min(send_bytes - sent, chunk_cap);
      const std::size_t receive_chunk =
          std::min(recv_bytes - received, chunk_cap);
      const std::uint64_t operation = next_operation_;
      if (send_chunk != 0) {
        const void* source = static_cast<const std::uint8_t*>(send_data) + sent;
        std::uint8_t* target = SendHostWindow(operation) + kHeaderBytes;
        if (send_is_device) {
          if (!CopyAndWait(target, source, send_chunk, hipMemcpyDeviceToHost,
                           stream)) {
            Poison(error, "HIP staging of a TP bulk transfer failed");
            return false;
          }
        } else {
          std::memcpy(target, source, send_chunk);
        }
      }
      std::string transfer_error;
      if (!TransferChunk(kBulkScope, operation, send_chunk, receive_chunk,
                         &transfer_error)) {
        Poison(error, std::move(transfer_error));
        return false;
      }
      ++next_operation_;
      if (receive_chunk != 0) {
        void* target = static_cast<std::uint8_t*>(recv_data) + received;
        const std::uint8_t* source =
            ReceiveHostWindow(operation) + kHeaderBytes;
        if (recv_is_device) {
          if (!CopyAndWait(target, source, receive_chunk, hipMemcpyHostToDevice,
                           stream)) {
            Poison(error, "HIP unstaging of a TP bulk transfer failed");
            return false;
          }
        } else {
          std::memcpy(target, source, receive_chunk);
        }
      }
      sent += send_chunk;
      received += receive_chunk;
    }
    return true;
  }

  void Abort(const std::string& reason) noexcept override {
    try {
      Poison(nullptr, "TP rank aborted: " + reason);
    } catch (...) {
      poisoned_.store(true, std::memory_order_release);
      PublishArrived(kArrivedFailed);
      try {
        (void)SendAbort(nullptr);
      } catch (...) {
        // Peer learns from watch close or exchange timeout.
      }
    }
    if (channel_) {
      channel_->Interrupt();
    }
  }

private:
  struct Job {
    hipEvent_t ready{nullptr};
    const float* data{nullptr};
    std::size_t bytes{0};
    std::uint64_t scope_id{0};
    std::uint64_t operation_id{0};
    bool queued{false};
  };
  struct Finished {
    const float* peer{nullptr};
    std::size_t bytes{0};
    std::string error;
  };

  [[nodiscard]] bool Setup(TpBootstrap& bootstrap, SetupRounds* rounds,
                           std::string* error) {
    if (config_.rank > 1 || config_.window_bytes < (64U << 10) ||
        config_.window_bytes % 4096 != 0 ||
        config_.window_bytes > std::numeric_limits<std::uint32_t>::max()) {
      SetError(error,
               "TP USB4STREAM communicator needs rank 0 or 1 and page-multiple "
               "windows of 64 KiB to 4 GiB");
      return false;
    }
    if (hipSetDevice(config_.hip_device) != hipSuccess) {
      SetError(error, "hipSetDevice for the TP USB4STREAM communicator failed");
      return false;
    }
    if (!channel_) {
      channel_ = usb4::Channel::Open(config_.device_path, error);
      if (!channel_) {
        return false;
      }
    }
    if (!AllocateFlags(error) || !AllocateHostWindows(error)) {
      return false;
    }
    SetupMessage local{
        .rank = config_.rank,
        .window_bytes = config_.window_bytes,
    };
    SetupMessage remote;
    if (!SetupRound(bootstrap, rounds, local, &remote, error)) {
      return false;
    }
    if (remote.rank != 1U - config_.rank ||
        remote.window_bytes != config_.window_bytes) {
      SetError(error, "TP USB4STREAM peer disagrees on rank or window size");
      return false;
    }
    ReadyMessage ready;
    ReadyMessage peer_ready;
    if (!SetupRound(bootstrap, rounds, ready, &peer_ready, error)) {
      return false;
    }
    if (peer_ready.ready != kBootstrapReady) {
      SetError(error, "TP USB4STREAM readiness exchange failed");
      return false;
    }
    // Verify the physical stream endpoints are connected to each other before
    // returning: exchanges a single 64-byte kReady frame carrying each rank.
    if (!ExchangeReadyFrame(error)) {
      return false;
    }
    return true;
  }

  [[nodiscard]] bool ExchangeReadyFrame(std::string* error) {
    const StreamHeader outgoing{
        .magic = kStreamFrameMagic,
        .version = kStreamFrameVersion,
        .kind = static_cast<std::uint32_t>(StreamFrameKind::kReady),
        .reserved = 0,
        .scope_id = config_.rank,
        .operation_id = 0,
        .bytes = 0,
    };
    StreamHeader incoming{};
    const auto* tx = reinterpret_cast<const std::uint8_t*>(&outgoing);
    auto* rx = reinterpret_cast<std::uint8_t*>(&incoming);
    std::size_t tx_done = 0;
    std::size_t rx_done = 0;
    const auto start = Clock::now();
    auto last_progress = start;
    const auto deadline = start + config_.exchange_timeout;
    std::uint32_t spins = 0;
    while (tx_done < sizeof(outgoing) || rx_done < sizeof(incoming)) {
      bool progressed = false;
      if (tx_done < sizeof(outgoing)) {
        const std::ptrdiff_t n =
            channel_->TryWrite(tx + tx_done, sizeof(outgoing) - tx_done, error);
        if (n < 0) {
          return false;
        }
        if (n > 0) {
          tx_done += static_cast<std::size_t>(n);
          progressed = true;
        }
      }
      if (rx_done < sizeof(incoming)) {
        const std::ptrdiff_t n =
            channel_->TryRead(rx + rx_done, sizeof(incoming) - rx_done, error);
        if (n < 0) {
          return false;
        }
        if (n > 0) {
          rx_done += static_cast<std::size_t>(n);
          progressed = true;
        }
      }
      if (progressed) {
        last_progress = Clock::now();
        continue;
      }
      if (!WaitControlStep(last_progress, deadline, &spins,
                           "TP USB4STREAM readiness handshake", error)) {
        return false;
      }
    }
    if (incoming.magic != kStreamFrameMagic ||
        incoming.version != kStreamFrameVersion ||
        incoming.kind != static_cast<std::uint32_t>(StreamFrameKind::kReady) ||
        incoming.scope_id != 1U - config_.rank) {
      SetError(error,
               "TP USB4STREAM readiness frame mismatch (check device pairing)");
      return false;
    }
    return true;
  }

  [[nodiscard]] static bool CopyAndWait(void* target, const void* source,
                                        std::size_t bytes, hipMemcpyKind kind,
                                        hipStream_t stream) {
    return (bytes == 0 || hipMemcpyAsync(target, source, bytes, kind, stream) ==
                              hipSuccess) &&
           hipStreamSynchronize(stream) == hipSuccess;
  }

  void Poison(std::string* error, std::string message) {
    {
      std::lock_guard lock(error_mutex_);
      if (first_error_.empty()) {
        first_error_ = message;
      }
    }
    poisoned_.store(true, std::memory_order_release);
    PublishArrived(kArrivedFailed);
    std::string abort_error;
    if (!SendAbort(&abort_error)) {
      abort_error = "the abort did not reach the TP peer (" + abort_error + ")";
      std::lock_guard lock(error_mutex_);
      abort_error_ = abort_error;
      message += "; " + abort_error;
    }
    SetError(error, std::move(message));
  }

  void PublishArrived(std::uint64_t value) noexcept {
    if (flags_ == nullptr) {
      return;
    }
    auto arrived = Flag<std::uint64_t>(kArrivedOffset);
    std::uint64_t current = arrived.load(std::memory_order_relaxed);
    while (current != kArrivedFailed &&
           !arrived.compare_exchange_weak(current, value,
                                          std::memory_order_release,
                                          std::memory_order_relaxed)) {
    }
  }

  /// Writes a 64-byte kAbort frame immediately under `tx_mutex_` when no data
  /// frame is mid-transmission, or defers it to the end of the active frame so
  /// the byte stream stays aligned on frame boundaries.
  [[nodiscard]] bool SendAbort(std::string* error) {
    if (!initialized_ || !channel_ || abort_sent_.exchange(true)) {
      return true;
    }
    std::lock_guard lock(tx_mutex_);
    if (tx_frame_active_) {
      abort_deferred_.store(true, std::memory_order_release);
      return true;
    }
    return WriteAbortFrameLocked(error);
  }

  [[nodiscard]] bool WriteAbortFrameLocked(std::string* error) {
    if (!channel_ || abort_written_) {
      return true;
    }
    const StreamHeader abort_frame{
        .magic = kStreamFrameMagic,
        .version = kStreamFrameVersion,
        .kind = static_cast<std::uint32_t>(StreamFrameKind::kAbort),
        .reserved = 0,
        .scope_id = 0,
        .operation_id = 0,
        .bytes = 0,
    };
    const auto* raw = reinterpret_cast<const std::uint8_t*>(&abort_frame);
    std::size_t written = 0;
    const auto deadline = Clock::now() + kAbortWriteBudget;
    std::uint32_t spins = 0;
    while (written < sizeof(abort_frame)) {
      const std::ptrdiff_t n = channel_->TryWrite(
          raw + written, sizeof(abort_frame) - written, error);
      if (n < 0) {
        return false;
      }
      if (n > 0) {
        written += static_cast<std::size_t>(n);
        continue;
      }
      if (Clock::now() >= deadline) {
        SetError(error, "abort frame write timed out");
        return false;
      }
      SpinPause(&spins);
    }
    abort_written_ = true;
    return true;
  }

  [[nodiscard]] bool Usable(std::string* error) const {
    if (!initialized_) {
      SetError(error, "TP USB4STREAM communicator is not initialized");
      return false;
    }
    if (poisoned_.load(std::memory_order_acquire)) {
      std::lock_guard lock(error_mutex_);
      std::string message =
          first_error_.empty()
              ? "TP USB4STREAM communicator failed"
              : "TP USB4STREAM communicator failed: " + first_error_;
      if (!abort_error_.empty() &&
          message.find(abort_error_) == std::string::npos) {
        message += "; " + abort_error_;
      }
      SetError(error, std::move(message));
      return false;
    }
    return true;
  }

  [[nodiscard]] bool CheckExchange(const float* data, std::size_t bytes,
                                   std::string* error) {
    if (!Usable(error)) {
      return false;
    }
    if (!bound_scope_.has_value()) {
      Poison(error, "TP collective has no bound operation scope");
      return false;
    }
    if (bytes % sizeof(float) != 0 || (bytes != 0 && data == nullptr)) {
      Poison(error, "TP all-reduce buffer is invalid");
      return false;
    }
    if (next_operation_ == std::numeric_limits<std::uint64_t>::max()) {
      Poison(error, "TP exchange sequence exhausted");
      return false;
    }
    if (bytes > MaxPartialBytes()) {
      Poison(error, "TP all-reduce payload of " + std::to_string(bytes) +
                        " bytes exceeds the window of " +
                        std::to_string(MaxPartialBytes()));
      return false;
    }
    return true;
  }

  [[nodiscard]] bool AllocateFlags(std::string* error) {
    if (hipHostMalloc(&flags_, kFlagBytes,
                      hipHostMallocMapped | hipHostMallocCoherent) !=
            hipSuccess ||
        hipHostGetDevicePointer(&flags_device_, flags_, 0) != hipSuccess ||
        hipMalloc(&arrivals_, sizeof(std::uint32_t)) != hipSuccess ||
        hipMemset(arrivals_, 0, sizeof(std::uint32_t)) != hipSuccess) {
      SetError(error, "TP exchange flag allocation failed");
      return false;
    }
    std::memset(flags_, 0, kFlagBytes);
    int clock_khz = 0;
    if (hipDeviceGetAttribute(&clock_khz, hipDeviceAttributeWallClockRate,
                              config_.hip_device) != hipSuccess ||
        clock_khz <= 0) {
      SetError(error, "device wall clock rate is unknown");
      return false;
    }
    const auto wait = std::chrono::duration_cast<std::chrono::seconds>(
        config_.exchange_timeout + kGpuWaitMargin);
    wait_ticks_ = static_cast<std::uint64_t>(clock_khz) * 1000 *
                  static_cast<std::uint64_t>(wait.count());
    return true;
  }

  [[nodiscard]] bool AllocateHostWindows(std::string* error) {
    const std::size_t bytes = kWindows * config_.window_bytes;
    if (hipHostMalloc(&send_host_, bytes,
                      hipHostMallocMapped | hipHostMallocCoherent) !=
            hipSuccess ||
        hipHostMalloc(&receive_host_, bytes,
                      hipHostMallocMapped | hipHostMallocCoherent) !=
            hipSuccess ||
        hipHostGetDevicePointer(&send_host_device_, send_host_, 0) !=
            hipSuccess ||
        hipHostGetDevicePointer(&receive_host_device_, receive_host_, 0) !=
            hipSuccess) {
      SetError(error, "TP exchange host window allocation failed");
      return false;
    }
    return true;
  }

  template<typename T>
  [[nodiscard]] std::atomic_ref<T> Flag(std::size_t offset) const {
    return std::atomic_ref<T>(
        *reinterpret_cast<T*>(static_cast<std::uint8_t*>(flags_) + offset));
  }

  [[nodiscard]] std::uint8_t* SendHostWindow(std::uint64_t operation) const {
    return static_cast<std::uint8_t*>(send_host_) +
           (operation % kWindows) * config_.window_bytes;
  }

  [[nodiscard]] std::uint8_t* ReceiveHostWindow(std::uint64_t operation) const {
    return static_cast<std::uint8_t*>(receive_host_) +
           (operation % kWindows) * config_.window_bytes;
  }

  [[nodiscard]] std::uint8_t* SendDeviceWindow(std::uint64_t operation) const {
    return static_cast<std::uint8_t*>(send_host_device_) +
           (operation % kWindows) * config_.window_bytes;
  }

  [[nodiscard]] std::uint8_t* ReceiveDeviceWindow(
      std::uint64_t operation) const {
    return static_cast<std::uint8_t*>(receive_host_device_) +
           (operation % kWindows) * config_.window_bytes;
  }

  [[nodiscard]] bool WaitControlStep(Clock::time_point last_progress,
                                     Clock::time_point deadline,
                                     std::uint32_t* spins, const char* what,
                                     std::string* error) {
    if (stopping_.load(std::memory_order_relaxed) ||
        poisoned_.load(std::memory_order_acquire) || channel_->interrupted()) {
      SetError(error, "TP exchange interrupted: the communicator stopped");
      return false;
    }
    const auto now = Clock::now();
    if (now >= deadline) {
      SetError(error, std::string(what) + " timed out waiting for the peer");
      return false;
    }
    const bool spinning = (now - last_progress) < kSpinWindow;
    if (spinning && ((*spins & 63U) != 0)) {
      SpinPause(spins);
      return true;
    }
    const int wait_ms =
        spinning
            ? 0
            : static_cast<int>(std::min<std::int64_t>(
                  1,
                  std::chrono::ceil<std::chrono::milliseconds>(deadline - now)
                      .count()));
    switch (channel_->PollControl(wait_ms, watch_, error)) {
      case usb4::Wait::kTimeout:
        if (spinning) {
          SpinPause(spins);
        }
        return true;
      case usb4::Wait::kInterrupted:
        SetError(error, "TP exchange interrupted: the communicator stopped");
        return false;
      case usb4::Wait::kPeerClosed:
        SetError(error, "the TP peer closed its connection");
        return false;
      case usb4::Wait::kError:
        return false;
    }
    return true;
  }

  [[nodiscard]] static bool CheckIncomingHeader(const StreamHeader& incoming,
                                                std::uint64_t scope_id,
                                                std::uint64_t operation,
                                                std::size_t expected_bytes,
                                                std::string* error) {
    if (incoming.magic != kStreamFrameMagic ||
        incoming.version != kStreamFrameVersion) {
      SetError(error, "TP exchange " + std::to_string(operation) +
                          ": the peer's stream frame header is not valid");
      return false;
    }
    if (incoming.kind == static_cast<std::uint32_t>(StreamFrameKind::kAbort)) {
      SetError(error, "the peer rank failed and aborted the TP exchanges");
      return false;
    }
    if (incoming.kind != static_cast<std::uint32_t>(StreamFrameKind::kData)) {
      SetError(error, "TP exchange " + std::to_string(operation) +
                          ": unexpected stream frame kind");
      return false;
    }
    if (incoming.scope_id != scope_id || incoming.operation_id != operation ||
        incoming.bytes != expected_bytes) {
      SetError(error, "TP exchange identity or size mismatch: incoming=" +
                          std::to_string(incoming.scope_id) + "/" +
                          std::to_string(incoming.operation_id) + "/" +
                          std::to_string(incoming.bytes) +
                          " expected=" + std::to_string(scope_id) + "/" +
                          std::to_string(operation) + "/" +
                          std::to_string(expected_bytes));
      return false;
    }
    return true;
  }

  [[nodiscard]] const float* Transfer(std::uint64_t scope_id,
                                      std::uint64_t operation,
                                      std::size_t bytes, std::string* error) {
    if (!TransferChunk(scope_id, operation, bytes, bytes, error)) {
      return nullptr;
    }
    return reinterpret_cast<const float*>(ReceiveDeviceWindow(operation) +
                                          kHeaderBytes);
  }

  [[nodiscard]] bool TransferChunk(std::uint64_t scope_id,
                                   std::uint64_t operation,
                                   std::size_t send_bytes,
                                   std::size_t receive_bytes,
                                   std::string* error) {
    std::uint8_t* send_base = SendHostWindow(operation);
    std::uint8_t* recv_base = ReceiveHostWindow(operation);
    const StreamHeader outgoing{
        .magic = kStreamFrameMagic,
        .version = kStreamFrameVersion,
        .kind = static_cast<std::uint32_t>(StreamFrameKind::kData),
        .reserved = 0,
        .scope_id = scope_id,
        .operation_id = operation,
        .bytes = send_bytes,
    };
    std::memcpy(send_base, &outgoing, sizeof(outgoing));

    const std::size_t tx_total = kHeaderBytes + send_bytes;
    const std::size_t rx_total = kHeaderBytes + receive_bytes;
    std::size_t tx_done = 0;
    std::size_t rx_done = 0;
    if (prefetched_rx_op_.has_value() && *prefetched_rx_op_ == operation) {
      rx_done = std::min(prefetched_rx_bytes_, rx_total);
      prefetched_rx_bytes_ = 0;
      prefetched_rx_op_.reset();
    }
    bool hdr_checked = false;
    const auto start = Clock::now();
    auto last_progress = start;
    const auto deadline = start + config_.exchange_timeout;
    std::uint32_t spins = 0;

    while (tx_done < tx_total || rx_done < rx_total) {
      if (!hdr_checked && rx_done >= kHeaderBytes) {
        StreamHeader incoming{};
        std::memcpy(&incoming, recv_base, sizeof(incoming));
        if (!CheckIncomingHeader(incoming, scope_id, operation, receive_bytes,
                                 error)) {
          FlushPendingTxBeforeAbort();
          return false;
        }
        hdr_checked = true;
      }

      bool progressed = false;
      if (tx_done < tx_total) {
        std::lock_guard lock(tx_mutex_);
        if (tx_done == 0 && (poisoned_.load(std::memory_order_acquire) ||
                             abort_sent_.load(std::memory_order_acquire))) {
          SetError(error, "TP exchange interrupted: the communicator stopped");
          return false;
        }
        const std::size_t chunk =
            std::min<std::size_t>(tx_total - tx_done, kIoChunkBytes);
        const std::ptrdiff_t n =
            channel_->TryWrite(send_base + tx_done, chunk, error);
        if (n < 0) {
          tx_frame_active_ = false;
          return false;
        }
        if (n > 0) {
          tx_done += static_cast<std::size_t>(n);
          tx_frame_active_ = tx_done < tx_total;
          progressed = true;
          if (!tx_frame_active_ && abort_deferred_.exchange(false)) {
            std::string ignored;
            (void)WriteAbortFrameLocked(&ignored);
          }
        }
      }

      if (rx_done < rx_total) {
        const std::size_t chunk =
            std::min<std::size_t>(rx_total - rx_done, kIoChunkBytes);
        const std::ptrdiff_t n =
            channel_->TryRead(recv_base + rx_done, chunk, error);
        if (n < 0) {
          FlushPendingTxBeforeAbort();
          return false;
        }
        if (n > 0) {
          rx_done += static_cast<std::size_t>(n);
          progressed = true;
        }
      }

      if (progressed) {
        last_progress = Clock::now();
        continue;
      }

      // If this rank was aborted mid-frame, finish the remaining bytes of this
      // frame briefly so the deferred kAbort frame lands on a clean boundary.
      if (tx_done > 0 && tx_done < tx_total &&
          (poisoned_.load(std::memory_order_acquire) ||
           channel_->interrupted())) {
        FinishTxAndSendDeferredAbort(send_base, tx_done, tx_total);
        SetError(error, "TP exchange interrupted: the communicator stopped");
        return false;
      }

      if (!WaitControlStep(last_progress, deadline, &spins, "TP exchange",
                           error)) {
        return false;
      }
    }

    if (!hdr_checked) {
      StreamHeader incoming{};
      std::memcpy(&incoming, recv_base, sizeof(incoming));
      if (!CheckIncomingHeader(incoming, scope_id, operation, receive_bytes,
                               error)) {
        return false;
      }
    }
    return true;
  }

  void FlushPendingTxBeforeAbort() noexcept {
    std::lock_guard lock(tx_mutex_);
    tx_frame_active_ = false;
  }

  void FinishTxAndSendDeferredAbort(const std::uint8_t* send_base,
                                    std::size_t tx_done,
                                    std::size_t tx_total) noexcept {
    const auto flush_deadline = Clock::now() + kAbortFlushBudget;
    std::uint32_t spins = 0;
    std::string ignored;
    while (tx_done < tx_total && Clock::now() < flush_deadline) {
      std::lock_guard lock(tx_mutex_);
      const std::size_t chunk =
          std::min<std::size_t>(tx_total - tx_done, kIoChunkBytes);
      const std::ptrdiff_t n =
          channel_->TryWrite(send_base + tx_done, chunk, &ignored);
      if (n < 0) {
        tx_frame_active_ = false;
        return;
      }
      if (n > 0) {
        tx_done += static_cast<std::size_t>(n);
        if (tx_done >= tx_total) {
          tx_frame_active_ = false;
          if (abort_deferred_.exchange(false)) {
            (void)WriteAbortFrameLocked(&ignored);
          }
          return;
        }
      } else {
        SpinPause(&spins);
      }
    }
    std::lock_guard lock(tx_mutex_);
    tx_frame_active_ = false;
  }

  /// Waits until the GPU publishes `job.operation_id + 1` in `ready`, while
  /// simultaneously draining any early bytes of the peer's frame (and catching
  /// a peer kAbort frame immediately instead of waiting for GPU compute).
  [[nodiscard]] bool WaitReady(const Job& job, std::string* error) {
    const std::uint64_t value = job.operation_id + 1;
    std::uint8_t* recv_base = ReceiveHostWindow(job.operation_id);
    const std::size_t rx_limit = kHeaderBytes + job.bytes;
    prefetched_rx_op_ = job.operation_id;
    prefetched_rx_bytes_ = 0;

    const auto start = Clock::now();
    auto last_progress = start;
    const auto deadline = start + config_.exchange_timeout;
    std::uint32_t spins = 0;

    while (Flag<std::uint64_t>(kReadyOffset).load(std::memory_order_acquire) <
           value) {
      if (stopping_.load(std::memory_order_relaxed) ||
          poisoned_.load(std::memory_order_acquire) ||
          channel_->interrupted()) {
        SetError(error, "TP USB4STREAM communicator stopped");
        return false;
      }
      if (prefetched_rx_bytes_ < rx_limit) {
        const std::size_t chunk = std::min<std::size_t>(
            rx_limit - prefetched_rx_bytes_, kIoChunkBytes);
        const std::ptrdiff_t n =
            channel_->TryRead(recv_base + prefetched_rx_bytes_, chunk, error);
        if (n < 0) {
          return false;
        }
        if (n > 0) {
          prefetched_rx_bytes_ += static_cast<std::size_t>(n);
          last_progress = Clock::now();
          if (prefetched_rx_bytes_ >= kHeaderBytes) {
            StreamHeader incoming{};
            std::memcpy(&incoming, recv_base, sizeof(incoming));
            if (incoming.magic == kStreamFrameMagic &&
                incoming.version == kStreamFrameVersion &&
                incoming.kind ==
                    static_cast<std::uint32_t>(StreamFrameKind::kAbort)) {
              SetError(error,
                       "the peer rank failed and aborted the TP exchanges");
              return false;
            }
          }
          continue;
        }
      }
      if (!WaitControlStep(last_progress, deadline, &spins,
                           "TP exchange waiting for GPU", error)) {
        return false;
      }
    }
    return true;
  }

  [[nodiscard]] bool StartWorker(std::string* error) {
    if (worker_.joinable()) {
      return true;
    }
    if (copy_stream_ == nullptr &&
        hipStreamCreateWithFlags(&copy_stream_, hipStreamNonBlocking) !=
            hipSuccess) {
      copy_stream_ = nullptr;
      SetError(error, "overlapped TP exchange stream creation failed");
      return false;
    }
    for (hipEvent_t& event : ready_events_) {
      if (event == nullptr &&
          hipEventCreateWithFlags(&event, hipEventDisableTiming) !=
              hipSuccess) {
        event = nullptr;
        SetError(error, "overlapped TP exchange event creation failed");
        return false;
      }
    }
    try {
      worker_ = std::thread([this] {
        try {
          Work();
        } catch (...) {
          poisoned_.store(true, std::memory_order_release);
          PublishArrived(kArrivedFailed);
          {
            std::lock_guard jobs(jobs_mutex_);
            worker_failed_.store(true, std::memory_order_release);
          }
          finished_ready_.notify_all();
        }
      });
    } catch (const std::system_error&) {
      SetError(error, "overlapped TP exchange thread creation failed");
      return false;
    }
    return true;
  }

  void Work() {
    const bool device = hipSetDevice(config_.hip_device) == hipSuccess;
    for (;;) {
      Job job;
      {
        std::unique_lock jobs(jobs_mutex_);
        jobs_ready_.wait(jobs, [this] {
          return stopping_.load(std::memory_order_relaxed) || !jobs_.empty();
        });
        if (stopping_.load(std::memory_order_relaxed)) {
          return;
        }
        job = jobs_.front();
        jobs_.pop_front();
      }
      Finished finished;
      finished.bytes = job.bytes;
      if (!Usable(&finished.error)) {
        // Reported as it is.
      } else if (job.queued) {
        if (WaitReady(job, &finished.error)) {
          finished.peer = Transfer(job.scope_id, job.operation_id, job.bytes,
                                   &finished.error);
        }
      } else if (!device ||
                 hipStreamWaitEvent(copy_stream_, job.ready, 0) != hipSuccess ||
                 (job.bytes != 0 &&
                  hipMemcpyAsync(
                      SendHostWindow(job.operation_id) + kHeaderBytes, job.data,
                      job.bytes, hipMemcpyDeviceToHost,
                      copy_stream_) != hipSuccess) ||
                 hipStreamSynchronize(copy_stream_) != hipSuccess) {
        finished.error = "HIP staging of an overlapped TP exchange failed";
      } else {
        finished.peer = Transfer(job.scope_id, job.operation_id, job.bytes,
                                 &finished.error);
      }
      const bool failed = finished.peer == nullptr;
      if (failed) {
        Poison(nullptr, finished.error);
      }
      if (job.queued) {
        {
          std::lock_guard lock(mutex_);
          --queued_;
        }
        PublishArrived(failed ? kArrivedFailed : job.operation_id + 1);
        continue;
      }
      {
        std::lock_guard jobs(jobs_mutex_);
        finished_.push_back(std::move(finished));
      }
      finished_ready_.notify_all();
    }
  }

  void StopWorker() noexcept {
    {
      std::lock_guard jobs(jobs_mutex_);
      stopping_.store(true, std::memory_order_relaxed);
    }
    jobs_ready_.notify_all();
    if (worker_.joinable()) {
      if (channel_) {
        channel_->Interrupt();
      }
      worker_.join();
    }
    PublishArrived(kArrivedFailed);
    for (hipEvent_t& event : ready_events_) {
      if (event != nullptr) {
        (void)hipEventDestroy(event);
        event = nullptr;
      }
    }
    if (copy_stream_ != nullptr) {
      (void)hipStreamDestroy(copy_stream_);
      copy_stream_ = nullptr;
    }
  }

  void Cleanup() noexcept {
    if (initialized_ && !poisoned_.load(std::memory_order_acquire)) {
      try {
        Poison(nullptr, "this rank closed its TP communicator");
      } catch (...) {
        poisoned_.store(true, std::memory_order_release);
      }
    }
    StopWorker();
    if (initialized_) {
      int current = 0;
      const bool restore = hipGetDevice(&current) == hipSuccess;
      if (hipSetDevice(config_.hip_device) == hipSuccess) {
        (void)hipDeviceSynchronize();
      }
      if (restore) {
        (void)hipSetDevice(current);
      }
    }
    channel_.reset();
    for (void** host : {&send_host_, &receive_host_, &flags_}) {
      if (*host != nullptr) {
        (void)hipHostFree(*host);
        *host = nullptr;
      }
    }
    if (arrivals_ != nullptr) {
      (void)hipFree(arrivals_);
      arrivals_ = nullptr;
    }
  }

  Usb4StreamCommunicatorConfig config_;
  std::unique_ptr<usb4::Channel> channel_;
  net::Socket watch_;
  bool initialized_{false};

  void* send_host_{nullptr};
  void* receive_host_{nullptr};
  void* send_host_device_{nullptr};
  void* receive_host_device_{nullptr};

  void* flags_{nullptr};
  void* flags_device_{nullptr};
  void* arrivals_{nullptr};
  std::uint64_t wait_ticks_{0};

  // Worker-thread only: bytes already received into ReceiveHostWindow(op)
  // while WaitReady was spinning for the GPU to publish the local partial.
  std::optional<std::uint64_t> prefetched_rx_op_;
  std::size_t prefetched_rx_bytes_{0};

  // Lock order: mutex_, jobs_mutex_, error_mutex_, tx_mutex_.
  std::mutex mutex_;
  std::optional<std::uint64_t> bound_scope_;
  std::uint64_t next_operation_{0};
  std::size_t started_{0};
  std::size_t queued_{0};

  std::atomic<bool> poisoned_{false};
  mutable std::mutex error_mutex_;
  std::string first_error_;
  std::string abort_error_;
  std::atomic<bool> abort_sent_{false};
  std::atomic<bool> abort_deferred_{false};

  std::mutex tx_mutex_;
  bool tx_frame_active_{false};
  bool abort_written_{false};

  std::thread worker_;
  hipStream_t copy_stream_{nullptr};
  std::array<hipEvent_t, kStartedExchanges> ready_events_{};
  std::deque<Job> jobs_;
  std::deque<Finished> finished_;
  std::atomic<bool> stopping_{false};
  std::mutex jobs_mutex_;
  std::condition_variable jobs_ready_;
  std::condition_variable finished_ready_;
  std::atomic<bool> worker_failed_{false};
};

}  // namespace

std::shared_ptr<TpCommunicator> CreateUsb4StreamCommunicator(
    const Usb4StreamCommunicatorConfig& config, TpBootstrap& bootstrap,
    std::string* error) {
  return CreateUsb4StreamCommunicatorForChannel(config, nullptr, bootstrap,
                                                error);
}

std::shared_ptr<TpCommunicator> CreateUsb4StreamCommunicatorForChannel(
    const Usb4StreamCommunicatorConfig& config,
    std::unique_ptr<platform::usb4_stream::Channel> channel,
    TpBootstrap& bootstrap, std::string* error) {
  auto communicator = std::make_shared<Usb4StreamCommunicator>(
      config, std::move(channel), bootstrap.watch());
  if (!communicator->Initialize(bootstrap, error)) {
    return nullptr;
  }
  return communicator;
}

}  // namespace gufo::models::qwen4exp::distributed
