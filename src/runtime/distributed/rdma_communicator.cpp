#include "src/runtime/distributed/rdma_communicator.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "src/platform/os/cpu_topology.hpp"
#include "src/platform/os/rdma.hpp"
#include "src/runtime/distributed/gpu_stop_watch.hpp"
#include "src/runtime/distributed/rdma_cable.hpp"
#include "src/runtime/distributed/rdma_gid.hpp"
#include "src/runtime/distributed/tp_exchange_kernels.hpp"
#include "src/runtime/distributed/tp_exchange_protocol.hpp"

namespace gufo::distributed {
namespace {

namespace rdma = platform::rdma;
using Clock = std::chrono::steady_clock;

constexpr std::uint32_t kMagic = 0x47555443U;  // "GUTC"
constexpr std::uint32_t kVersion = 4;
constexpr std::uint32_t kReady = 0x47555244U;  // "GURD"
// Exchanges use the windows in turn. Three, because the add reading an
// overlapped exchange's partial may still be queued when the exchange after
// the next one lands (see TpCommunicator), and a queued exchange's partial is
// staged while the previous one is in flight. A host window starts with the
// writer's header and the partial follows at kHostDataOffset; a device window
// holds only the partial, which the completion's length and immediate
// describe.
constexpr std::size_t kWindows = 3;
constexpr std::uint32_t kGenericReceives = 4;
// Overlapped exchanges started and not yet finished, each with its own
// readiness event; queued exchanges not yet complete (a forward queues one
// per layer).
constexpr std::size_t kStartedExchanges = 4;
// A third exchange started before the first finished would post the receive
// for the first one's window before its add could be queued (the add of
// exchange k precedes exchange k+2), so the peer could overwrite it.
constexpr std::size_t kUnfinishedExchanges = 2;
static_assert(kUnfinishedExchanges < kWindows &&
              kUnfinishedExchanges <= kStartedExchanges);
constexpr std::size_t kQueuedExchanges = 4096;
// The work request id of the abort send, outside every exchange's.
constexpr std::uint64_t kAbortSend = kSendTag | (1ULL << 60);
// Flag words, a cache line apart: written by the GPU, by the host, and by a
// GPU wait that timed out.
constexpr std::size_t kReadyOffset = 0;
constexpr std::size_t kArrivedOffset = 64;
constexpr std::size_t kTimedOutOffset = 128;
constexpr std::size_t kFlagBytes = 4096;
// An exchange waits for a layer of GPU work, or a peer a layer behind:
// spinning that long keeps the wake-up latency off every decode exchange.
constexpr auto kSpinWindow = std::chrono::milliseconds(5);
// A spinning wait for the GPU keeps the link's controller awake
// (rdma::Device::Touch): decode's partials are 90-600 us apart, and after
// 60 us without traffic a send takes about 15 us instead of 7.
constexpr auto kTouchInterval = std::chrono::microseconds(25);
// A GPU wait gives up well after the exchange thread's own timeout.
constexpr auto kGpuWaitMargin = std::chrono::minutes(1);
// How long closing the communicator waits for its abort to leave: destroying
// the queue pair flushes a send still queued.
constexpr auto kAbortDrain = std::chrono::milliseconds(100);
// Part of every RdmaLinkStoppedMessage, so a message is wrapped once.
constexpr std::string_view kLinkStoppedMarker =
    "docs/two-machines/troubleshooting.md";

// The bootstrap runs four rounds: devices, placement, link and ready. A rank
// that fails between rounds still sends the next round, marked failed, so the
// peer stops there instead of waiting for a message that never comes.
constexpr int kSetupRounds = 4;
constexpr std::uint32_t kSetupOk = 0;
constexpr std::uint32_t kSetupFailed = 1;

// Verbs device names and node descriptions are at most 64 bytes with their
// terminator (IB_DEVICE_NAME_MAX, IB_DEVICE_NODE_DESC_MAX).
constexpr std::size_t kNameBytes = 64;
constexpr std::size_t kMaxDevices = 16;

struct DeviceEntry {
  char name[kNameBytes]{};
  char node_desc[kNameBytes]{};
  std::uint32_t active{0};
  std::uint32_t reserved{0};
};

/// A rank's verbs devices that have the TP port, and the device it was
/// given, for the ranks to choose a pair on one cable (SelectRdmaDevices).
struct DevicesMessage {
  std::uint32_t magic{kMagic};
  std::uint32_t version{kVersion};
  std::uint32_t status{kSetupOk};
  std::uint32_t rank{0};
  std::uint32_t count{0};
  std::uint32_t reserved{0};
  char requested[kNameBytes]{};
  DeviceEntry devices[kMaxDevices]{};
};

/// Copies `text` into a fixed field, cut to leave its terminator.
template<std::size_t N>
void CopyName(char (&field)[N], const std::string& text) {
  const std::size_t bytes = std::min(text.size(), N - 1);
  std::memcpy(field, text.data(), bytes);
  field[bytes] = '\0';
}

template<std::size_t N>
std::string ReadName(const char (&field)[N]) {
  return std::string(field, strnlen(field, N));
}

struct PlacementMessage {
  std::uint32_t magic{kMagic};
  std::uint32_t version{kVersion};
  std::uint32_t status{kSetupOk};
  std::uint32_t rank{0};
  std::uint32_t device_windows{0};
  std::uint32_t reserved{0};
  std::uint64_t window_bytes{0};
};

struct LinkMessage {
  std::uint32_t magic{kMagic};
  std::uint32_t version{kVersion};
  std::uint32_t status{kSetupOk};
  std::uint32_t rank{0};
  std::uint32_t qp_number{0};
  std::uint32_t packet_sequence{0};
  std::uint32_t mtu{0};
  std::uint8_t gid[16]{};
  std::uint32_t link_layer{0};
  std::uint32_t receive_key{0};
  std::uint32_t reserved{0};
  std::uint64_t receive_address{0};
};

struct ReadyMessage {
  std::uint32_t magic{kMagic};
  std::uint32_t version{kVersion};
  std::uint32_t status{kSetupOk};
  std::uint32_t ready{kReady};
};

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

// Moves the process off the CPUs that take the RDMA devices' interrupts
// (and their SMT siblings): a busy thread there delays the driver's
// completion work by a scheduler slice, a 1-3 ms stall of an exchange.
// Keeps the affinity when that would leave fewer than two CPUs.
void KeepOffInterruptCpus() noexcept {
  try {
    const auto busy = platform::rdma::InterruptCpus();
    if (busy.empty())
      return;
    std::vector<int> cpus;
    for (const int cpu : platform::AllowedCpus())
      if (!std::binary_search(busy.begin(), busy.end(), cpu))
        cpus.push_back(cpu);
    if (cpus.size() >= 2)
      (void)platform::PinProcess(cpus);
  } catch (...) {
  }
}

// Eases a spin loop off the core's shared resources and the SoC power budget,
// which the GPU draws from too, and lets the CPU's kernel workers run now and
// then: a per-CPU worker finishes the RDMA device's completions (the USB4
// driver's ring work), and a thread spinning on that CPU holds it off for a
// scheduler slice.
inline void SpinPause(std::uint32_t* spins) noexcept {
  if ((++*spins & 63U) == 0) {
    std::this_thread::yield();
  } else {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#endif
  }
}

template<typename Message>
bool ExchangeMessage(TpBootstrap& bootstrap, const Message& local,
                     Message* remote, std::string* error) {
  std::vector<std::uint8_t> received;
  const auto* bytes = reinterpret_cast<const std::uint8_t*>(&local);
  if (!bootstrap.Exchange({bytes, sizeof(local)}, &received, error)) {
    return false;
  }
  if (received.size() != sizeof(Message)) {
    SetError(error, "TP RDMA bootstrap message has the wrong size");
    return false;
  }
  std::memcpy(remote, received.data(), sizeof(Message));
  return true;
}

/// Where the bootstrap is: the next round, and whether the peer waits in it.
struct SetupRounds {
  int next{0};
  bool peer_waits{true};
};

/// Runs the next bootstrap round. The peer waits in the round after it only
/// when it answered this one in this protocol and without failing.
template<typename Message>
bool SetupRound(TpBootstrap& bootstrap, SetupRounds* rounds,
                const Message& local, Message* remote, std::string* error) {
  rounds->peer_waits = false;
  if (!ExchangeMessage(bootstrap, local, remote, error)) {
    return false;
  }
  if (remote->magic != kMagic || remote->version != kVersion) {
    SetError(error, "TP RDMA peer speaks another bootstrap protocol version");
    return false;
  }
  if (remote->status != kSetupOk) {
    SetError(error, "the TP peer failed its setup");
    return false;
  }
  ++rounds->next;
  rounds->peer_waits = rounds->next < kSetupRounds;
  return true;
}

/// After a local failure, sends the round the peer waits in, marked failed.
void FailSetup(TpBootstrap& bootstrap, const SetupRounds& rounds) {
  if (!rounds.peer_waits) {
    return;
  }
  std::string ignored;
  switch (rounds.next) {
    case 0: {
      DevicesMessage remote;
      (void)ExchangeMessage(bootstrap, DevicesMessage{.status = kSetupFailed},
                            &remote, &ignored);
      break;
    }
    case 1: {
      PlacementMessage remote;
      (void)ExchangeMessage(bootstrap, PlacementMessage{.status = kSetupFailed},
                            &remote, &ignored);
      break;
    }
    case 2: {
      LinkMessage remote;
      (void)ExchangeMessage(bootstrap, LinkMessage{.status = kSetupFailed},
                            &remote, &ignored);
      break;
    }
    default: {
      ReadyMessage remote;
      (void)ExchangeMessage(bootstrap, ReadyMessage{.status = kSetupFailed},
                            &remote, &ignored);
      break;
    }
  }
}

/// Chooses the GID: the configured one, else 0 on InfiniBand and the port's
/// RoCE v2 GID on RoCE.
bool SelectGid(const RdmaCommunicatorConfig& config, rdma::LinkLayer* layer,
               std::uint32_t* index, std::string* error) {
  std::vector<rdma::DeviceInfo> devices;
  if (!rdma::ListDevices(&devices, error)) {
    return false;
  }
  const rdma::PortInfo* found = nullptr;
  std::string names;
  for (const auto& device : devices) {
    names += (names.empty() ? "" : ", ") + device.name;
    for (const auto& port : device.ports) {
      if (device.name == config.rdma_device &&
          port.number == config.rdma_port) {
        found = &port;
      }
    }
  }
  if (found == nullptr) {
    SetError(error, "RDMA device " + config.rdma_device + " port " +
                        std::to_string(config.rdma_port) + " not found (have " +
                        (names.empty() ? "none" : names) + ")");
    return false;
  }
  *layer = found->link_layer;
  const bool roce = found->link_layer == rdma::LinkLayer::kEthernet;
  if (config.gid_index.has_value()) {
    *index = *config.gid_index;
    if (roce) {
      const auto entry = std::find_if(
          found->gids.begin(), found->gids.end(),
          [&](const rdma::GidEntry& gid) { return gid.index == *index; });
      if (entry == found->gids.end() || entry->type != rdma::GidType::kRoceV2) {
        SetError(error, "GID " + std::to_string(*index) +
                            " is not a RoCE v2 GID of the RDMA port");
        return false;
      }
    }
    return true;
  }
  if (!roce) {
    *index = 0;
    return true;
  }
  std::vector<RdmaGidEntry> entries;
  for (const auto& gid : found->gids) {
    entries.push_back(RdmaGidEntry{
        .index = gid.index,
        .type = gid.type == rdma::GidType::kRoceV2   ? RdmaGidType::kRoceV2
                : gid.type == rdma::GidType::kRoceV1 ? RdmaGidType::kRoceV1
                                                     : RdmaGidType::kInfiniBand,
        .gid = gid.gid});
  }
  const auto chosen = SelectRoceV2Gid(entries, error);
  if (!chosen.has_value()) {
    return false;
  }
  *index = *chosen;
  return true;
}

class RdmaCommunicator final : public TpCommunicator {
public:
  RdmaCommunicator(const RdmaCommunicatorConfig& config, net::Socket watch)
      : config_(config), watch_(watch) {
    gpu_waits_.reserve(16);  // threads that wait at once
  }
  ~RdmaCommunicator() override { Cleanup(); }

  RdmaCommunicator(const RdmaCommunicator&) = delete;
  RdmaCommunicator& operator=(const RdmaCommunicator&) = delete;

  /// Sets the link up with the peer; on a failure the peer stops at the same
  /// bootstrap round.
  [[nodiscard]] bool Initialize(TpBootstrap& bootstrap, std::string* error) {
    SetupRounds rounds;
    if (Setup(bootstrap, &rounds, error)) {
      initialized_ = true;
      return true;
    }
    if (error != nullptr && device_ != nullptr && device_->LinkStopped()) {
      *error = RdmaLinkStoppedMessage(config_.rdma_device, *error);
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
  void SetSmallExchangeBytes(std::size_t bytes) override {
    std::lock_guard lock(mutex_);
    scope_lengths_.SetSmall(bytes);
  }

  [[nodiscard]] std::size_t MaxPartialBytes() const noexcept override {
    return config_.window_bytes - data_offset_;
  }
  [[nodiscard]] Resident ResidentBytes() const noexcept override {
    const std::size_t windows = 2 * kWindows * config_.window_bytes;
    const bool device = placement_ == Placement::kWindowSend;
    return {.device_bytes = (device ? windows : 0) + sizeof(std::uint32_t),
            .pinned_host_bytes = (device ? 0 : windows) + kFlagBytes};
  }
  [[nodiscard]] std::string Describe() const override {
    return "rdma_device=" + config_.rdma_device +
           " peer_rdma_device=" + peer_rdma_device_ +
           " rdma_pairing=" + (paired_by_cable_ ? "cable" : "names") +
           " rdma_lanes=" + std::to_string(lanes_) +
           " port=" + std::to_string(config_.rdma_port) + " link=" +
           (link_layer_ == rdma::LinkLayer::kEthernet ? "roce_v2"
                                                      : "infiniband") +
           " gid_index=" + std::to_string(device_->gid_index()) +
           " mtu=" + std::to_string(128U << std::min(device_->mtu(), 5U)) +
           (placement_ == Placement::kWindowSend
                ? " windows=device"
                : " windows=host" + (device_unavailable_.empty()
                                         ? std::string()
                                         : " (" + device_unavailable_ + ")")) +
           (blocking_sync_ ? " sync=blocking" : " sync=default");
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
    scope_lengths_.Reset();
    return true;
  }

  [[nodiscard]] bool EndOperation(std::uint64_t scope_id,
                                  std::string* error) override {
    std::unique_lock lock(mutex_);
    DrainQueued(&lock);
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
    std::unique_lock lock(mutex_);
    DrainQueued(&lock);
    if (!CheckExchange(data, bytes, error)) {
      return nullptr;
    }
    if (started_ != 0 || queued_ != 0) {
      Poison(error, "TP exchange started with overlapped ones in flight");
      return nullptr;
    }
    // Synchronizing also retires this rank's adds of earlier exchanges,
    // whose windows the peer's next messages reuse.
    if (!CopyAndWait(SendWindow(next_operation_) + data_offset_, data, bytes,
                     StagingKind(), stream)) {
      Poison(error, "HIP staging of a TP exchange failed");
      return nullptr;
    }
    std::string transfer_error;
    const float* peer = Transfer(*bound_scope_, next_operation_, bytes,
                                 ScopeLength(bytes), &transfer_error);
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
    std::unique_lock lock(mutex_);
    DrainQueued(&lock);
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
    // At most kStartedExchanges are in flight, so the exchange that last
    // used this event has finished and the worker no longer waits on it.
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
                       .length = ScopeLength(bytes),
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
    // The worker bounds each exchange by exchange_timeout; the margin covers
    // staging behind the caller's stream.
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
    // A failure elsewhere since the exchange finished fails it too.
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
    if (operation != queued_end_) {
      queued_begin_ = operation;
    }
    queued_end_ = operation + 1;
    const std::size_t length = ScopeLength(bytes);
    auto* flags = static_cast<std::uint8_t*>(flags_device_);
    *partial = {
        .send = reinterpret_cast<float*>(SendDeviceWindow(operation) +
                                         data_offset_),
        .peer = reinterpret_cast<const float*>(ReceiveDeviceWindow(operation) +
                                               data_offset_),
        .ready = reinterpret_cast<std::uint64_t*>(flags + kReadyOffset),
        .arrived =
            reinterpret_cast<const std::uint64_t*>(flags + kArrivedOffset),
        // Flags start at zero, so exchange k publishes k + 1.
        .value = operation + 1,
        .arrivals = static_cast<std::uint32_t*>(arrivals_),
        .timed_out = reinterpret_cast<std::uint32_t*>(flags + kTimedOutOffset),
        .wait_ticks = wait_ticks_,
        // The send window's last message has left once the exchange after it
        // is done. Only queued ones raise the flag; the others end before the
        // next one starts.
        .after = operation >= queued_begin_ + kWindows - 1
                     ? operation + 2 - kWindows
                     : 0,
        .lands_early = true,
        .length = length,
        .lanes = placement_ == Placement::kWindowSend ? lanes_ : 1,
    };
    {
      std::lock_guard jobs(jobs_mutex_);
      pass_bytes_ = std::max(pass_bytes_, bytes);
      jobs_.push_back({.bytes = bytes,
                       .length = length,
                       .scope_id = *bound_scope_,
                       .operation_id = operation,
                       .pass_bytes = pass_bytes_,
                       .queued = true});
    }
    ++next_operation_;
    ++queued_;
    jobs_ready_.notify_one();
    return true;
  }

  // Neither wakes the exchange thread, which looks in time by itself.
  std::uint64_t BeginGpuWait() override {
    const auto now = Clock::now();
    std::lock_guard jobs(jobs_mutex_);
    gpu_waits_.push_back({++last_gpu_wait_, now, pass_bytes_});
    return last_gpu_wait_;
  }

  void EndGpuWait(std::uint64_t wait) override {
    std::lock_guard jobs(jobs_mutex_);
    std::erase_if(gpu_waits_,
                  [wait](const OpenWait& open) { return open.id == wait; });
  }

  [[nodiscard]] bool CheckQueued(std::string* error) override {
    std::unique_lock lock(mutex_);
    DrainQueued(&lock);
    {
      std::lock_guard jobs(jobs_mutex_);
      pass_bytes_ = 0;
    }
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
    std::unique_lock lock(mutex_);
    DrainQueued(&lock);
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
        std::min(kBulkChunkBytes, (config_.window_bytes - data_offset_) &
                                      ~(kWindowLengthAlign - 1));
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
        std::uint8_t* target = SendWindow(operation) + data_offset_;
        const hipMemcpyKind kind =
            placement_ == Placement::kWindowSend
                ? (send_is_device ? hipMemcpyDeviceToDevice
                                  : hipMemcpyHostToDevice)
                : (send_is_device ? hipMemcpyDeviceToHost
                                  : hipMemcpyHostToHost);
        if (!CopyAndWait(target, source, send_chunk, kind, stream)) {
          Poison(error, "HIP staging of a TP bulk transfer failed");
          return false;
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
            placement_ == Placement::kWindowSend
                ? ReceiveDeviceWindow(operation)
                : static_cast<const std::uint8_t*>(receive_host_) +
                      (operation % kWindows) * config_.window_bytes +
                      kHostDataOffset;
        const hipMemcpyKind kind =
            placement_ == Placement::kWindowSend
                ? (recv_is_device ? hipMemcpyDeviceToDevice
                                  : hipMemcpyDeviceToHost)
                : (recv_is_device ? hipMemcpyHostToDevice
                                  : hipMemcpyHostToHost);
        if (!CopyAndWait(target, source, receive_chunk, kind, stream)) {
          Poison(error, "HIP unstaging of a TP bulk transfer failed");
          return false;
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
        // Out of memory: the peer learns from its watch or its timeout.
      }
    }
    // Wakes an exchange waiting on this rank's thread.
    if (cq_) {
      cq_->Interrupt();
    }
  }

private:
  /// Makes the device's host waits block instead of spin. A thread spinning
  /// in a HIP wait holds off the per-CPU kernel work that completes this
  /// link's transfers until the scheduler preempts it, milliseconds later:
  /// with spinning waits, 1 to 2% of decode-sized queued exchanges took 2 to
  /// 9 ms instead of 20 to 40 us. A failure keeps the default and shows in
  /// Describe.
  void UseBlockingSync() noexcept {
    unsigned flags = 0;
    if (hipGetDeviceFlags(&flags) != hipSuccess) {
      return;
    }
    if ((flags & hipDeviceScheduleMask) == hipDeviceScheduleBlockingSync) {
      blocking_sync_ = true;
      return;
    }
    blocking_sync_ =
        hipSetDeviceFlags(
            (flags & ~static_cast<unsigned>(hipDeviceScheduleMask)) |
            hipDeviceScheduleBlockingSync) == hipSuccess;
  }

  /// The bootstrap and the link; `rounds` says where a failure left the
  /// peer.
  [[nodiscard]] bool Setup(TpBootstrap& bootstrap, SetupRounds* rounds,
                           std::string* error) {
    if (config_.rank > 1 || config_.rdma_port == 0 ||
        config_.window_bytes < (64U << 10) ||
        config_.window_bytes % 4096 != 0 ||
        config_.window_bytes > std::numeric_limits<std::uint32_t>::max()) {
      SetError(error,
               "TP RDMA communicator needs rank 0 or 1, an RDMA port and "
               "page-multiple windows of 64 KiB to 4 GiB");
      return false;
    }
    if (hipSetDevice(config_.hip_device) != hipSuccess) {
      SetError(error, "hipSetDevice for the TP RDMA communicator failed");
      return false;
    }
    UseBlockingSync();
    if (!ChooseDevice(bootstrap, rounds, error)) {
      return false;
    }
    std::uint32_t gid_index = 0;
    if (!SelectGid(config_, &link_layer_, &gid_index, error)) {
      return false;
    }
    device_ = rdma::Device::Open(config_.rdma_device, config_.rdma_port,
                                 static_cast<int>(gid_index), error);
    if (!device_) {
      return false;
    }
    KeepOffInterruptCpus();
    cq_ = rdma::CompletionQueue::Create(*device_, 64, error);
    qp_ = cq_ ? rdma::QueuePair::Create(*device_, *cq_, *cq_, 16, 16, error)
              : nullptr;
    if (!qp_) {
      return false;
    }
    if (!AllocateFlags(error)) {
      return false;
    }

    // Device windows when the RDMA device can register DMA-BUF memory, on
    // both ranks; otherwise mapped host windows. A device without DMA-BUF
    // support refuses the registration, so this needs no option.
    const bool local_device =
        config_.device_windows &&
        AllocateDeviceWindows(&send_windows_, &device_unavailable_) &&
        AllocateDeviceWindows(&receive_windows_, &device_unavailable_);
    if (!config_.device_windows) {
      device_unavailable_ = "device windows are off";
    }
    PlacementMessage placement{
        .rank = config_.rank,
        .device_windows = local_device ? 1U : 0U,
        .window_bytes = config_.window_bytes,
    };
    PlacementMessage peer_placement;
    if (!SetupRound(bootstrap, rounds, placement, &peer_placement, error)) {
      return false;
    }
    if (peer_placement.rank != 1U - config_.rank ||
        peer_placement.device_windows > 1 ||
        peer_placement.window_bytes != config_.window_bytes) {
      SetError(error, "TP RDMA peer disagrees on rank or window size");
      return false;
    }
    placement_ = local_device && peer_placement.device_windows != 0
                     ? Placement::kWindowSend
                     : Placement::kHostWrite;
    if (local_device && placement_ == Placement::kHostWrite) {
      device_unavailable_ = "the peer has no device windows";
    }
    if (placement_ == Placement::kWindowSend) {
      data_offset_ = 0;
    } else {
      ReleaseDeviceWindows(&send_windows_);
      ReleaseDeviceWindows(&receive_windows_);
      if (!AllocateHostWindows(error)) {
        return false;
      }
    }
    sequence_.emplace(placement_);

    LinkMessage local{
        .rank = config_.rank,
        .qp_number = qp_->number(),
        .packet_sequence = qp_->packet_sequence(),
        .mtu = device_->mtu(),
        .link_layer = static_cast<std::uint32_t>(link_layer_),
    };
    std::memcpy(local.gid, device_->gid().data(), sizeof(local.gid));
    if (placement_ == Placement::kHostWrite) {
      // The peer writes each partial into this rank's receive windows.
      local.receive_address = receive_region_->address();
      local.receive_key = receive_region_->remote_key();
    }
    LinkMessage remote;
    if (!SetupRound(bootstrap, rounds, local, &remote, error)) {
      return false;
    }
    if (remote.rank != 1U - config_.rank || remote.qp_number == 0 ||
        remote.link_layer != local.link_layer || remote.mtu < 1 ||
        remote.mtu > 5 ||
        (placement_ == Placement::kWindowSend) !=
            (remote.receive_address == 0 && remote.receive_key == 0)) {
      SetError(error, "TP RDMA bootstrap metadata is invalid");
      return false;
    }
    rdma::Peer peer;
    std::memcpy(peer.gid.data(), remote.gid, peer.gid.size());
    peer.qp_number = remote.qp_number;
    peer.packet_sequence = remote.packet_sequence;
    peer.mtu = remote.mtu;
    if (!qp_->Connect(peer, error)) {
      return false;
    }
    remote_address_ = remote.receive_address;
    remote_key_ = remote.receive_key;
    // Every exchange consumes a posted receive: a generic one for a write
    // with immediate data, or its window's. Post them before the peer can be
    // told this rank is ready; every window is free before the first one.
    if (placement_ == Placement::kWindowSend) {
      while (next_window_receive_ < kWindows) {
        if (!PostWindowReceive(next_window_receive_, error)) {
          return false;
        }
        ++next_window_receive_;
      }
    } else {
      for (std::uint32_t at = 0; at < kGenericReceives; ++at) {
        if (!qp_->PostReceive(kGenericReceive, error)) {
          return false;
        }
      }
    }
    ReadyMessage ready;
    ReadyMessage peer_ready;
    if (!SetupRound(bootstrap, rounds, ready, &peer_ready, error)) {
      return false;
    }
    if (peer_ready.ready != kReady) {
      SetError(error, "TP RDMA readiness exchange failed");
      return false;
    }
    return true;
  }

  /// The first bootstrap round: the ranks describe their devices and choose
  /// a pair on one cable unless the configured names already are one. Sets
  /// `config_.rdma_device` to this rank's choice.
  [[nodiscard]] bool ChooseDevice(TpBootstrap& bootstrap, SetupRounds* rounds,
                                  std::string* error) {
    std::vector<rdma::DeviceInfo> listed;
    if (!rdma::ListDevices(&listed, error)) {
      return false;
    }
    DevicesMessage local{.rank = config_.rank};
    CopyName(local.requested, config_.rdma_device);
    std::vector<RdmaDeviceEntry> mine;
    for (const auto& device : listed) {
      const auto port = std::find_if(device.ports.begin(), device.ports.end(),
                                     [&](const rdma::PortInfo& info) {
                                       return info.number == config_.rdma_port;
                                     });
      if (!device.error.empty() || port == device.ports.end() ||
          device.name.size() >= kNameBytes || mine.size() == kMaxDevices) {
        continue;
      }
      DeviceEntry& entry = local.devices[mine.size()];
      CopyName(entry.name, device.name);
      CopyName(entry.node_desc, device.node_desc);
      entry.active = port->active ? 1U : 0U;
      mine.push_back({.name = device.name,
                      .node_desc = ReadName(entry.node_desc),
                      .active = port->active});
    }
    local.count = static_cast<std::uint32_t>(mine.size());
    DevicesMessage remote;
    if (!SetupRound(bootstrap, rounds, local, &remote, error)) {
      return false;
    }
    if (remote.rank != 1U - config_.rank || remote.count > kMaxDevices) {
      SetError(error,
               "TP RDMA peer disagrees on rank or lists too many devices");
      return false;
    }
    std::vector<RdmaDeviceEntry> theirs;
    for (std::uint32_t at = 0; at < remote.count; ++at) {
      theirs.push_back({.name = ReadName(remote.devices[at].name),
                        .node_desc = ReadName(remote.devices[at].node_desc),
                        .active = remote.devices[at].active != 0});
    }
    std::array<std::string, 2> names;
    names[config_.rank] = config_.rdma_device;
    names[1U - config_.rank] = ReadName(remote.requested);
    const auto& rank0 = config_.rank == 0 ? mine : theirs;
    const auto& rank1 = config_.rank == 0 ? theirs : mine;
    const auto choice = SelectRdmaDevices(rank0, rank1, names, error);
    if (!choice.has_value()) {
      return false;
    }
    config_.rdma_device = choice->device[config_.rank];
    peer_rdma_device_ = choice->device[1U - config_.rank];
    paired_by_cable_ = choice->by_cable;
    lanes_ = choice->lanes;
    return true;
  }

  struct Job {
    hipEvent_t ready{nullptr};
    const float* data{nullptr};
    std::size_t bytes{0};
    /// The padded message length (ScopeLength at enqueue time).
    std::size_t length{0};
    std::uint64_t scope_id{0};
    std::uint64_t operation_id{0};
    /// The widest exchange of its pass so far (QueuePartial).
    std::size_t pass_bytes{0};
    /// A QueuePartial exchange: the GPU stages it and waits for it.
    bool queued{false};
  };
  struct Finished {
    const float* peer{nullptr};
    std::size_t bytes{0};
    std::string error;
  };
  /// One window in device memory: its own allocation, exported as its own
  /// DMA-BUF and registered as its own region, so the set may exceed the
  /// largest DMA-BUF the RDMA device imports. Its I/O address is its device
  /// pointer.
  struct DeviceWindow {
    void* device{nullptr};
    int fd{-1};
    std::unique_ptr<rdma::Region> region;
  };
  using DeviceWindows = std::array<DeviceWindow, kWindows>;

  /// Copies on `stream` and waits for the copy and all work before it. A
  /// plain hipMemcpy may return before a copy within device memory lands, and
  /// the NIC must not read a window the copy is still writing.
  [[nodiscard]] bool CopyAndWait(void* target, const void* source,
                                 std::size_t bytes, hipMemcpyKind kind,
                                 hipStream_t stream) {
    const GpuWait wait(this);
    return (bytes == 0 || hipMemcpyAsync(target, source, bytes, kind, stream) ==
                              hipSuccess) &&
           hipStreamSynchronize(stream) == hipSuccess;
  }

  /// Records the first failure, tells the peer once, and reports `message`;
  /// when the abort could not be posted, every report says so, for the
  /// caller to tell the peer over its control channel. Any thread; under no
  /// lock but its own.
  void Poison(std::string* error, std::string message) {
    // A stopped link fails every later exchange too: say what brings it back.
    if (device_ != nullptr && device_->LinkStopped() &&
        message.find(kLinkStoppedMarker) == std::string::npos) {
      message = RdmaLinkStoppedMessage(config_.rdma_device, message);
    }
    {
      std::lock_guard lock(error_mutex_);
      if (first_error_.empty()) {
        first_error_ = message;
      }
    }
    poisoned_.store(true, std::memory_order_release);
    // Releases the GPU's waits and stops its stages.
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

  /// Stores `value` in the arrived flag, never replacing kArrivedFailed.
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

  /// A zero-length send with the abort immediate: the peer's current or next
  /// exchange fails with it instead of waiting. Once; false with the reason
  /// when it could not be posted, for example on a queue pair in error.
  [[nodiscard]] bool SendAbort(std::string* error) {
    if (!initialized_ || abort_sent_.exchange(true)) {
      return true;
    }
    const rdma::Region* region = placement_ == Placement::kWindowSend
                                     ? send_windows_[0].region.get()
                                     : send_region_.get();
    if (region == nullptr) {
      SetError(error, "no registered send window");
      return false;
    }
    std::lock_guard lock(send_mutex_);
    if (!qp_->PostSend(kAbortSend, *region, 0, 0, error, kAbortImmediate)) {
      return false;
    }
    abort_posted_.store(true, std::memory_order_release);
    return true;
  }

  /// Polls until the abort send completes, for at most kAbortDrain. Only
  /// once nothing else polls the completion queue.
  void AwaitAbortSend() noexcept {
    if (!abort_posted_.load(std::memory_order_acquire) ||
        abort_completed_.load(std::memory_order_relaxed)) {
      return;
    }
    try {
      const auto deadline = Clock::now() + kAbortDrain;
      std::array<rdma::Completion, 16> completions{};
      std::string error;
      while (Clock::now() < deadline) {
        const int found = cq_->Poll(
            completions.data(), static_cast<int>(completions.size()), &error);
        if (found < 0) {
          return;
        }
        for (int at = 0; at < found; ++at) {
          if (completions[at].id == kAbortSend) {
            return;
          }
        }
        if (found == 0) {
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
      }
    } catch (...) {
      // Best effort: the queue pair goes regardless.
    }
  }

  /// False with the first failure once the communicator is poisoned.
  [[nodiscard]] bool Usable(std::string* error) const {
    if (!initialized_) {
      SetError(error, "TP RDMA communicator is not initialized");
      return false;
    }
    if (poisoned_.load(std::memory_order_acquire)) {
      std::lock_guard lock(error_mutex_);
      std::string message =
          first_error_.empty() ? "TP RDMA communicator failed"
                               : "TP RDMA communicator failed: " + first_error_;
      if (!abort_error_.empty() &&
          message.find(abort_error_) == std::string::npos) {
        message += "; " + abort_error_;
      }
      SetError(error, std::move(message));
      return false;
    }
    return true;
  }

  /// Validates an exchange of `bytes` at `data` under `mutex_`.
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

  [[nodiscard]] bool AllocateDeviceWindows(DeviceWindows* windows,
                                           std::string* error) {
    for (DeviceWindow& window : *windows) {
      // Uncached: the NIC reads what the stage kernel wrote and the add
      // reads what the NIC placed, with no cache between them.
      if (hipExtMallocWithFlags(&window.device, config_.window_bytes,
                                hipDeviceMallocUncached) != hipSuccess ||
          window.device == nullptr) {
        window.device = nullptr;
        SetError(error, "uncached exchange window allocation failed");
        return false;
      }
      if (hipMemset(window.device, 0, config_.window_bytes) != hipSuccess ||
          hipDeviceSynchronize() != hipSuccess ||
          hipMemGetHandleForAddressRange(
              &window.fd, reinterpret_cast<hipDeviceptr_t>(window.device),
              config_.window_bytes, hipMemRangeHandleTypeDmaBufFd,
              0) != hipSuccess ||
          window.fd < 0) {
        window.fd = -1;
        SetError(error, "exchange window DMA-BUF export failed");
        return false;
      }
      window.region = rdma::Region::RegisterDmabuf(
          *device_, window.fd, 0, config_.window_bytes,
          reinterpret_cast<std::uintptr_t>(window.device), false, error);
      if (!window.region) {
        return false;
      }
    }
    return true;
  }

  void ReleaseDeviceWindows(DeviceWindows* windows) noexcept {
    for (DeviceWindow& window : *windows) {
      window.region.reset();
      if (window.fd >= 0) {
        rdma::CloseDmabuf(window.fd);
        window.fd = -1;
      }
      if (window.device != nullptr) {
        (void)hipFree(window.device);
        window.device = nullptr;
      }
    }
  }

  /// Pinned host windows the GPU maps, used without device windows. The GPU
  /// stages queued partials straight into the send windows and adds the
  /// peer's partial straight from the receive windows, both coherent.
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
    send_region_ =
        rdma::Region::RegisterHost(*device_, send_host_, bytes, false, error);
    receive_region_ = send_region_
                          ? rdma::Region::RegisterHost(*device_, receive_host_,
                                                       bytes, true, error)
                          : nullptr;
    if (receive_region_ != nullptr) {
      return true;
    }
    // Registering pins host memory against RLIMIT_MEMLOCK, which is often
    // far below two sets of windows; say so, and why they are on the host.
    // Checked only on failure: CAP_IPC_LOCK registers past the limit.
    if (const auto limit = rdma::LockedMemoryLimit();
        limit.has_value() && 2 * bytes > *limit) {
      SetError(error,
               "TP exchange host windows need " + std::to_string(2 * bytes) +
                   " bytes of registered memory but RLIMIT_MEMLOCK is " +
                   std::to_string(*limit) +
                   " (raise it, for example with LimitMEMLOCK=infinity); "
                   "device windows are not used because " +
                   (device_unavailable_.empty() ? std::string("unknown")
                                                : device_unavailable_) +
                   (error != nullptr ? " (" + *error + ")" : std::string()));
    }
    return false;
  }

  template<typename T>
  [[nodiscard]] std::atomic_ref<T> Flag(std::size_t offset) const {
    return std::atomic_ref<T>(
        *reinterpret_cast<T*>(static_cast<std::uint8_t*>(flags_) + offset));
  }

  /// The window of `operation` that HIP copies stage into: host memory, or
  /// device memory with device windows.
  [[nodiscard]] std::uint8_t* SendWindow(std::uint64_t operation) const {
    return placement_ == Placement::kWindowSend
               ? static_cast<std::uint8_t*>(
                     send_windows_[operation % kWindows].device)
               : static_cast<std::uint8_t*>(send_host_) +
                     (operation % kWindows) * config_.window_bytes;
  }
  /// The device addresses of `operation`'s send and receive windows.
  [[nodiscard]] std::uint8_t* SendDeviceWindow(std::uint64_t operation) const {
    return placement_ == Placement::kWindowSend
               ? SendWindow(operation)
               : static_cast<std::uint8_t*>(send_host_device_) +
                     (operation % kWindows) * config_.window_bytes;
  }
  [[nodiscard]] std::uint8_t* ReceiveDeviceWindow(
      std::uint64_t operation) const {
    return placement_ == Placement::kWindowSend
               ? static_cast<std::uint8_t*>(
                     receive_windows_[operation % kWindows].device)
               : static_cast<std::uint8_t*>(receive_host_device_) +
                     (operation % kWindows) * config_.window_bytes;
  }
  [[nodiscard]] hipMemcpyKind StagingKind() const noexcept {
    return placement_ == Placement::kWindowSend ? hipMemcpyDeviceToDevice
                                                : hipMemcpyDeviceToHost;
  }

  /// Waits for the exchange thread to finish every queued exchange, which a
  /// drained stream may be a moment ahead of (QueuedPartial::lands_early).
  void DrainQueued(std::unique_lock<std::mutex>* lock) {
    drained_.wait(*lock, [this] { return queued_ == 0; });
  }

  /// Posts the device receive window of `operation`. Posting it hands the
  /// window to the peer, so the add of the exchange that last used it must
  /// have run.
  [[nodiscard]] bool PostWindowReceive(std::uint64_t operation,
                                       std::string* error) {
    return qp_->PostReceive(
        kReceiveTag | operation, *receive_windows_[operation % kWindows].region,
        0, static_cast<std::uint32_t>(config_.window_bytes), error);
  }

  /// Hands the windows up to `operation + 1` to the peer: this rank's partial
  /// of `operation` is ready, which follows its add of the exchange two
  /// before, the last one to read the window of `operation + 1`.
  [[nodiscard]] bool PostWindowsThrough(std::uint64_t operation,
                                        std::string* error) {
    while (next_window_receive_ <= operation + 1) {
      if (!PostWindowReceive(next_window_receive_, error)) {
        return false;
      }
      ++next_window_receive_;
    }
    return true;
  }

  /// The length of the bound scope's next exchange, of `bytes`. Under
  /// `mutex_`, in exchange order.
  [[nodiscard]] std::size_t ScopeLength(std::size_t bytes) noexcept {
    return scope_lengths_.Next(bytes);
  }

  /// Sends the partial staged for `operation` and waits for the peer's.
  /// Returns the peer's partial on the GPU, or null.
  [[nodiscard]] const float* Transfer(std::uint64_t scope_id,
                                      std::uint64_t operation,
                                      std::size_t bytes, std::size_t length,
                                      std::string* error) {
    if (!TransferChunk(scope_id, operation, bytes, bytes, error, length)) {
      return nullptr;
    }
    return reinterpret_cast<const float*>(ReceiveDeviceWindow(operation) +
                                          data_offset_);
  }

  /// Sends `send_bytes` staged for `operation` and waits for the peer's
  /// `receive_bytes`. With device windows, one send with immediate data into
  /// the peer's posted window; its immediate names the scope, exchange and
  /// size and its length the padded size, so the CPU never touches a window.
  /// With host
  /// windows, one write with immediate data of a header and the partial into
  /// the peer's window, then a check of the peer's header. The peer is done
  /// with that window: it sent its previous message only once its partial of
  /// that exchange was ready, which follows its add of the exchange three
  /// before this one.
  [[nodiscard]] bool TransferChunk(std::uint64_t scope_id,
                                   std::uint64_t operation,
                                   std::size_t send_bytes,
                                   std::size_t receive_bytes,
                                   std::string* error, std::size_t length = 0) {
    const std::size_t window = (operation % kWindows) * config_.window_bytes;
    if (placement_ == Placement::kWindowSend) {
      if (!PostWindowsThrough(operation, error)) {
        return false;
      }
      const ExpectedMessage outgoing =
          WindowMessage(scope_id, operation, send_bytes, length);
      {
        std::lock_guard lock(send_mutex_);
        if (!qp_->PostSend(kSendTag | operation,
                           *send_windows_[operation % kWindows].region, 0,
                           outgoing.length, error, outgoing.immediate)) {
          return false;
        }
      }
      return WaitForExchange(
          operation, WindowMessage(scope_id, operation, receive_bytes, length),
          error);
    }
    const HostHeader outgoing{
        .scope_id = scope_id,
        .operation_id = operation,
        .bytes = send_bytes,
    };
    std::memcpy(static_cast<std::uint8_t*>(send_host_) + window, &outgoing,
                sizeof(outgoing));
    {
      std::lock_guard lock(send_mutex_);
      if (!qp_->PostWrite(
              kSendTag | operation, *send_region_, window,
              static_cast<std::uint32_t>(kHostDataOffset + send_bytes),
              remote_address_ + window, remote_key_, error,
              HostImmediate(operation))) {
        return false;
      }
    }
    if (!WaitForExchange(operation, {}, error)) {
      return false;
    }
    HostHeader incoming;
    std::memcpy(&incoming,
                static_cast<const std::uint8_t*>(receive_host_) + window,
                sizeof(incoming));
    return CheckHostHeader(incoming, scope_id, operation, receive_bytes, error);
  }

  /// Waits until the peer's message for `operation` has arrived and this
  /// rank's earlier sends have completed. This one's completion waits for
  /// the peer's acknowledgement, which comes after its partial; its window is
  /// reused three exchanges later, and a failure fails the next exchange.
  /// Spins briefly, then sleeps on the completion channel, which also wakes
  /// for a closed watch connection, a device event or Abort.
  [[nodiscard]] bool WaitForExchange(std::uint64_t operation,
                                     const ExpectedMessage& expected,
                                     std::string* error) {
    if (!sequence_->Begin(operation, expected, error)) {
      return false;
    }
    const auto start = Clock::now();
    const auto spin_deadline = start + kSpinWindow;
    const auto deadline = start + config_.exchange_timeout;
    std::uint32_t spins = 0;
    std::array<rdma::Completion, 16> completions{};
    while (!sequence_->done()) {
      const int found = cq_->Poll(completions.data(),
                                  static_cast<int>(completions.size()), error);
      if (found < 0) {
        return false;
      }
      for (int at = 0; at < found; ++at) {
        if (completions[at].id == kAbortSend) {
          abort_completed_.store(true, std::memory_order_relaxed);
          continue;
        }
        bool repost = false;
        const bool taken = sequence_->Take(completions[at], &repost, error);
        if (repost) {
          std::string repost_error;
          if (!qp_->PostReceive(kGenericReceive, &repost_error) && taken) {
            SetError(error, std::move(repost_error));
            return false;
          }
        }
        if (!taken) {
          return false;
        }
      }
      if (found > 0) {
        continue;
      }
      const auto now = Clock::now();
      if (now < spin_deadline) {
        SpinPause(&spins);
        continue;
      }
      if (now >= deadline) {
        SetError(error, "TP exchange " + std::to_string(operation) +
                            " timed out waiting for the peer");
        return false;
      }
      const auto remaining =
          std::chrono::ceil<std::chrono::milliseconds>(deadline - now);
      switch (cq_->Await(static_cast<int>(remaining.count()), watch_, error)) {
        case rdma::Wait::kCompletion:
        case rdma::Wait::kTimeout:
          break;
        case rdma::Wait::kInterrupted:
          SetError(error, "TP exchange interrupted: the communicator stopped");
          return false;
        case rdma::Wait::kPeerClosed:
          SetError(error, "the TP peer closed its connection");
          return false;
        case rdma::Wait::kError:
          return false;
      }
    }
    return true;
  }

  /// Waits until the GPU has published the partial of queued exchange
  /// `value - 1`: spins briefly, then polls. `pass_bytes` is the widest
  /// exchange of its pass up to that one.
  [[nodiscard]] bool WaitReady(std::uint64_t value, std::size_t pass_bytes,
                               std::string* error) {
    const auto start = Clock::now();
    const auto spin_deadline = start + kSpinWindow;
    const auto deadline = start + config_.exchange_timeout;
    auto touch = start + kTouchInterval;
    GpuStopWatch stop(config_.gpu_stop, start, pass_bytes, &stopped_queue_);
    std::uint32_t spins = 0;
    while (Flag<std::uint64_t>(kReadyOffset).load(std::memory_order_acquire) <
           value) {
      if (stopping_.load(std::memory_order_relaxed) ||
          poisoned_.load(std::memory_order_acquire)) {
        SetError(error, "TP RDMA communicator stopped");
        return false;
      }
      const auto now = Clock::now();
      if (now >= deadline) {
        SetError(error, "TP exchange timed out waiting for the GPU");
        return false;
      }
      stop.Look(now);
      if (now >= spin_deadline) {
        std::this_thread::sleep_for(std::chrono::microseconds(20));
      } else if (now >= touch) {
        device_->Touch();
        touch = now + kTouchInterval;
      } else {
        SpinPause(&spins);
      }
    }
    stop.Progress();
    return true;
  }

  /// Starts the thread that runs overlapped and queued exchanges, under
  /// `mutex_`.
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
        // An exception would end the process; out of memory fails the
        // communicator instead.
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

  /// Waits for a job and watches the GPU meanwhile, for the oldest GpuWait.
  /// A wait that begins now has its whole time left, so with none open it is
  /// enough to look once per stop time. False when the thread is to stop.
  [[nodiscard]] bool AwaitJob(std::unique_lock<std::mutex>& jobs) {
    const auto woken = [this] {
      return stopping_.load(std::memory_order_relaxed) || !jobs_.empty();
    };
    const auto idle = Clock::now();
    auto wake = idle + config_.gpu_stop.stop_time;
    while (!jobs_ready_.wait_until(jobs, wake, woken)) {
      const auto now = Clock::now();
      wake = now + config_.gpu_stop.stop_time;
      if (gpu_waits_.empty()) {
        continue;
      }
      const OpenWait oldest = gpu_waits_.front();
      {
        // Time before `idle` belonged to an exchange.
        GpuStopWatch stop(config_.gpu_stop, std::max(oldest.start, idle),
                          std::max(oldest.pass_bytes, pass_bytes_),
                          &stopped_queue_);
        if (stop.next() > now) {
          wake = std::min(wake, stop.next());
          continue;
        }
        const bool ended = WatchGpuWait(jobs, oldest.id, woken, &stop);
        jobs.unlock();
        if (ended) {
          stop.Progress();
        }
      }
      jobs.lock();
      wake = now;
    }
    return !stopping_.load(std::memory_order_relaxed);
  }

  /// Remaps queues until GpuWait `wait` ends, true, or `woken`. Holds `jobs`
  /// except while it looks.
  template<typename Woken>
  [[nodiscard]] bool WatchGpuWait(std::unique_lock<std::mutex>& jobs,
                                  std::uint64_t wait, const Woken& woken,
                                  GpuStopWatch* stop) {
    const auto ended = [this, wait] {
      return gpu_waits_.empty() || gpu_waits_.front().id != wait;
    };
    while (!ended() && !woken()) {
      // The end of a wait wakes nobody; the next one's time runs from then on.
      auto wake = Clock::now() + config_.gpu_stop.stop_time;
      if (stop->active()) {
        wake = std::min(wake, stop->next());
      }
      if (!jobs_ready_.wait_until(jobs, wake, woken) && !ended()) {
        jobs.unlock();
        stop->Look(Clock::now());
        jobs.lock();
      }
    }
    return ended();
  }

  /// Runs exchanges in order. A started exchange's staging copy runs on a
  /// stream of its own, which waits for the partial without waiting for the
  /// work queued behind it; a queued exchange's GPU stages it and publishes
  /// it, and learns of its arrival through the arrived flag.
  void Work() {
    const bool device = hipSetDevice(config_.hip_device) == hipSuccess;
    for (;;) {
      Job job;
      {
        std::unique_lock jobs(jobs_mutex_);
        if (!AwaitJob(jobs)) {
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
        if (WaitReady(job.operation_id + 1, job.pass_bytes, &finished.error)) {
          finished.peer = Transfer(job.scope_id, job.operation_id, job.bytes,
                                   job.length, &finished.error);
        }
      } else if (!device ||
                 hipStreamWaitEvent(copy_stream_, job.ready, 0) != hipSuccess ||
                 (job.bytes != 0 &&
                  hipMemcpyAsync(SendWindow(job.operation_id) + data_offset_,
                                 job.data, job.bytes, StagingKind(),
                                 copy_stream_) != hipSuccess) ||
                 hipStreamSynchronize(copy_stream_) != hipSuccess) {
        finished.error = "HIP staging of an overlapped TP exchange failed";
      } else {
        finished.peer = Transfer(job.scope_id, job.operation_id, job.bytes,
                                 job.length, &finished.error);
      }
      const bool failed = finished.peer == nullptr;
      if (failed) {
        Poison(nullptr, finished.error);
      }
      if (job.queued) {
        {
          // Counted out before the GPU learns of the arrival, so a scope
          // that ends once the stream has drained finds nothing in flight.
          std::lock_guard lock(mutex_);
          --queued_;
        }
        drained_.notify_all();
        // A failure releases every wait: the stream runs to its end and the
        // caller learns of the failure from CheckQueued.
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
      // Wakes an exchange the worker waits for.
      cq_->Interrupt();
      worker_.join();
    }
    // Nothing will answer a wait still queued on a stream.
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
    // A living peer learns at once that this rank is gone, unless a failure
    // already told it. Best effort: the abort is a send, which needs a
    // receive the peer has posted; when this rank is an exchange ahead, it
    // may be dropped with the queue pair, and the peer then learns through
    // its watch connection (or its exchange timeout).
    if (initialized_ && !poisoned_.load(std::memory_order_acquire)) {
      try {
        Poison(nullptr, "this rank closed its TP communicator");
      } catch (...) {
        poisoned_.store(true, std::memory_order_release);
      }
    }
    // The worker uses the queue pair and windows until it stops; the queue
    // pair goes before its completion queue and the memory it may touch.
    StopWorker();
    AwaitAbortSend();
    // Released waits let the caller's queued stages and adds run on; they
    // read the windows and flags freed below.
    // The destroying thread may have another device current. This waits for
    // every stream on the device, without a bound if the GPU is wedged.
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
    qp_.reset();
    cq_.reset();
    send_region_.reset();
    receive_region_.reset();
    ReleaseDeviceWindows(&send_windows_);
    ReleaseDeviceWindows(&receive_windows_);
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
    device_.reset();
  }

  RdmaCommunicatorConfig config_;
  net::Socket watch_;
  // The peer's device, and whether the pair was chosen by cable.
  std::string peer_rdma_device_;
  bool paired_by_cable_{false};
  // The link's lanes (RdmaDeviceChoice).
  std::uint32_t lanes_{0};
  rdma::LinkLayer link_layer_{rdma::LinkLayer::kUnspecified};
  std::unique_ptr<rdma::Device> device_;
  std::unique_ptr<rdma::CompletionQueue> cq_;
  std::unique_ptr<rdma::QueuePair> qp_;
  bool initialized_{false};
  Placement placement_{Placement::kHostWrite};
  std::string device_unavailable_;
  bool blocking_sync_{false};
  std::size_t data_offset_{kHostDataOffset};
  // Device windows, with device placement.
  DeviceWindows send_windows_{};
  DeviceWindows receive_windows_{};
  // The next exchange whose device receive window is not yet posted.
  std::uint64_t next_window_receive_{0};
  // Host windows, with host placement, and where the peer's are.
  void* send_host_{nullptr};
  void* receive_host_{nullptr};
  void* send_host_device_{nullptr};
  void* receive_host_device_{nullptr};
  std::unique_ptr<rdma::Region> send_region_;
  std::unique_ptr<rdma::Region> receive_region_;
  std::uint64_t remote_address_{0};
  std::uint32_t remote_key_{0};
  // Queued exchanges' flags (kReadyOffset...) in host memory the GPU maps,
  // and the stage kernel's block counter.
  void* flags_{nullptr};
  void* flags_device_{nullptr};
  void* arrivals_{nullptr};
  std::uint64_t wait_ticks_{0};
  // The exchange thread's view of the queue pair's completions.
  std::optional<ExchangeSequence> sequence_;
  // Sequence state, under `mutex_`. Lock order: mutex_, jobs_mutex_,
  // error_mutex_, send_mutex_.
  std::mutex mutex_;
  std::optional<std::uint64_t> bound_scope_;
  ScopeLengths scope_lengths_;
  // Monotonic for the communicator's lifetime; the scope supplies the
  // request's identity.
  std::uint64_t next_operation_{0};
  std::size_t started_{0};
  std::size_t queued_{0};
  std::condition_variable drained_;
  /// The last run of queued exchanges without another kind between them.
  std::uint64_t queued_begin_{0}, queued_end_{0};
  // The first failure, readable from any thread.
  std::atomic<bool> poisoned_{false};
  mutable std::mutex error_mutex_;
  std::string first_error_;
  // Why the abort could not be posted, if it could not.
  std::string abort_error_;
  std::atomic<bool> abort_sent_{false};
  // The abort send was posted, and its completion seen.
  std::atomic<bool> abort_posted_{false};
  std::atomic<bool> abort_completed_{false};
  // Posting sends, which Abort does from any thread.
  std::mutex send_mutex_;
  // Overlapped and queued exchanges: the worker takes jobs in order and hands
  // back started ones' results in the same order.
  std::thread worker_;
  hipStream_t copy_stream_{nullptr};
  std::array<hipEvent_t, kStartedExchanges> ready_events_{};
  std::deque<Job> jobs_;
  std::deque<Finished> finished_;
  std::atomic<bool> stopping_{false};
  // The GpuWaits alive, oldest first, and the last one's number; guarded by
  // jobs_mutex_.
  struct OpenWait {
    std::uint64_t id;
    Clock::time_point start;
    // pass_bytes_ when it began.
    std::size_t pass_bytes;
  };
  std::vector<OpenWait> gpu_waits_;
  std::uint64_t last_gpu_wait_{0};
  // The widest exchange queued since CheckQueued; guarded by jobs_mutex_.
  std::size_t pass_bytes_{0};
  // The queue whose remap last brought progress; the exchange thread's.
  int stopped_queue_{0};
  std::mutex jobs_mutex_;
  std::condition_variable jobs_ready_;
  std::condition_variable finished_ready_;
  // The worker thread ended on an exception; waits for it fail at once.
  std::atomic<bool> worker_failed_{false};
};

}  // namespace

std::shared_ptr<TpCommunicator> CreateRdmaCommunicator(
    const RdmaCommunicatorConfig& config, TpBootstrap& bootstrap,
    std::string* error) {
  auto communicator =
      std::make_shared<RdmaCommunicator>(config, bootstrap.watch());
  if (!communicator->Initialize(bootstrap, error)) {
    return nullptr;
  }
  return communicator;
}

}  // namespace gufo::distributed
