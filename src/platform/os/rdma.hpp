#ifndef GUFO_CORE_PLATFORM_RDMA_HPP_
#define GUFO_CORE_PLATFORM_RDMA_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "src/platform/os/net.hpp"

namespace gufo::platform::rdma {

// Reliable-connected RDMA queue pairs through libibverbs, which is loaded on
// first use: a build or host without rdma-core runs everything else, and
// reports the missing library only when an RDMA link is asked for. Linux only;
// elsewhere every call reports that RDMA is unavailable. A thin facade over
// the verbs: devices, protection domains, completion queues, queue pairs,
// memory registration, posting and polling. Policy (rings, windows, striping)
// belongs to the callers.

using Gid = std::array<std::uint8_t, 16>;

/// Whether libibverbs loads; false with the reason in `error` otherwise.
[[nodiscard]] bool Available(std::string* error);

enum class LinkLayer : std::uint8_t { kUnspecified, kInfiniBand, kEthernet };
enum class GidType : std::uint8_t { kInfiniBand, kRoceV1, kRoceV2 };

/// A set entry of a port's GID table.
struct GidEntry {
  std::uint32_t index{0};
  Gid gid{};
  /// kInfiniBand also when libibverbs is too old to report the type.
  GidType type{GidType::kInfiniBand};
};

struct PortInfo {
  std::uint8_t number{0};
  bool active{false};
  /// The active MTU as `ibv_mtu` (1 = 256 bytes ... 5 = 4096).
  std::uint32_t mtu{0};
  LinkLayer link_layer{LinkLayer::kUnspecified};
  std::vector<GidEntry> gids;
};

struct DeviceInfo {
  std::string name;
  /// The device's node description (sysfs `node_desc`), which the USB4 RDMA
  /// driver uses to name the device's cable; empty when the OS does not say.
  std::string node_desc;
  std::vector<PortInfo> ports;
  /// Why the device could not be opened or queried (for example
  /// /dev/infiniband permissions); empty when its ports are listed.
  std::string error;
};

/// Every verbs device of the host with its ports. A host without RDMA
/// hardware or kernel support has none. A device that cannot be opened or
/// queried is listed with its `error` and does not hide the others; false
/// with `error` only when libibverbs cannot load or the device list cannot
/// be read.
[[nodiscard]] bool ListDevices(std::vector<DeviceInfo>* devices,
                               std::string* error);

/// The CPUs that currently take the interrupts of the host's verbs devices
/// (the PCI functions behind them, such as a USB4 host controller), with
/// their SMT siblings, ascending. Empty when the OS does not say.
[[nodiscard]] std::vector<int> InterruptCpus();

/// An open verbs device port and its protection domain. It must outlive its
/// regions, completion queues and queue pairs.
class Device {
public:
  /// Opens `name` (for example usb4_rdma0) at `port`, using GID table entry
  /// `gid_index` as this side's address.
  [[nodiscard]] static std::unique_ptr<Device> Open(const std::string& name,
                                                    std::uint8_t port,
                                                    int gid_index,
                                                    std::string* error);
  ~Device();
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;

  [[nodiscard]] const std::string& name() const noexcept;
  [[nodiscard]] std::uint8_t port() const noexcept;
  [[nodiscard]] int gid_index() const noexcept;
  [[nodiscard]] const Gid& gid() const noexcept;
  /// The port's active MTU as `ibv_mtu` (1 = 256 bytes ... 5 = 4096).
  [[nodiscard]] std::uint32_t mtu() const noexcept;
  [[nodiscard]] LinkLayer link_layer() const noexcept;

  /// Reads the device's pending asynchronous events without blocking: port
  /// state changes, fatal queue pair and device errors. False with `error`
  /// while the port is down or after a fatal device error. Completion queue
  /// waits read them too, so a waiting transport learns of a dead link
  /// without polling of its own. Any thread may call it.
  [[nodiscard]] bool CheckEvents(std::string* error);

  /// Whether a work request of this device's queues completed flushed or out
  /// of retries, or creating, posting to or connecting one of its queue pairs
  /// found it not connected: the driver stopped the link, and only reloading it
  /// on both hosts brings it back. Any thread may call it.
  [[nodiscard]] bool LinkStopped() const noexcept;

  /// Reads the vendor id of the device's PCI function, which keeps the
  /// function's path to the CPU awake: a USB4 host controller left alone for
  /// about 60 us takes some 10 us longer to accept the next send. Costs about
  /// 2.5 us; does nothing when the OS offers no such read. For one thread at a
  /// time.
  void Touch() const noexcept;

  struct Impl;
  [[nodiscard]] Impl& impl() const noexcept { return *impl_; }

private:
  explicit Device(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

/// Closes a DMA-BUF descriptor, such as one HIP exported for RegisterDmabuf,
/// once its regions are gone.
void CloseDmabuf(int fd) noexcept;

/// The soft limit on locked memory that registering host memory counts
/// against (RLIMIT_MEMLOCK), in bytes; unset when unlimited or unknown. A
/// process with CAP_IPC_LOCK registers past it.
[[nodiscard]] std::optional<std::uint64_t> LockedMemoryLimit() noexcept;

/// Memory registered with a device; the peer may write it when registered
/// with `remote_write`.
class Region {
public:
  /// Page-aligned, zeroed host memory that the region owns.
  [[nodiscard]] static std::unique_ptr<Region> Register(Device& device,
                                                        std::size_t bytes,
                                                        bool remote_write,
                                                        std::string* error);
  /// Host memory the caller owns, for example HIP pinned memory, and keeps
  /// alive while the region exists.
  [[nodiscard]] static std::unique_ptr<Region> RegisterHost(Device& device,
                                                            void* data,
                                                            std::size_t bytes,
                                                            bool remote_write,
                                                            std::string* error);
  /// `bytes` of a DMA-BUF at `offset` of descriptor `fd`, for example GPU
  /// memory exported by HIP, which the NIC then reads and writes directly.
  /// `address` is the I/O virtual address work requests use for its first
  /// byte, usually the device pointer; data() returns it, and the host must
  /// not dereference it. The caller owns the memory and the descriptor and
  /// keeps the memory alive while the region exists. Fails when the device,
  /// or a libibverbs older than rdma-core 34, cannot register DMA-BUF memory.
  [[nodiscard]] static std::unique_ptr<Region> RegisterDmabuf(
      Device& device, int fd, std::uint64_t offset, std::size_t bytes,
      std::uint64_t address, bool remote_write, std::string* error);
  ~Region();
  Region(const Region&) = delete;
  Region& operator=(const Region&) = delete;

  [[nodiscard]] std::byte* data() const noexcept { return data_; }
  [[nodiscard]] std::size_t size() const noexcept { return bytes_; }
  [[nodiscard]] std::uint32_t local_key() const noexcept;
  [[nodiscard]] std::uint32_t remote_key() const noexcept;
  [[nodiscard]] std::uint64_t address() const noexcept {
    return reinterpret_cast<std::uintptr_t>(data_);
  }

private:
  Region(std::byte* data, std::size_t bytes, void* registration, bool owned);
  std::byte* data_;
  std::size_t bytes_;
  void* registration_;
  bool owned_;
};

/// The other side of a queue pair, as it describes itself.
struct Peer {
  Gid gid{};
  std::uint32_t qp_number{0};
  std::uint32_t packet_sequence{0};
  std::uint32_t mtu{0};
};

enum class CompletionKind : std::uint8_t {
  kSend,
  kWrite,
  /// A peer's send into a posted receive.
  kReceive,
  /// A peer's write with immediate data, which consumed a posted receive.
  kReceiveWrite,
  kOther,
};

struct Completion {
  std::uint64_t id{0};
  /// Bytes received; zero for a send or write.
  std::uint32_t bytes{0};
  bool receive{false};
  CompletionKind kind{CompletionKind::kSend};
  /// The local queue pair the work request was posted to.
  std::uint32_t queue_pair{0};
  /// The sender's immediate data, in host byte order.
  std::optional<std::uint32_t> immediate;
};

enum class Wait { kCompletion, kTimeout, kInterrupted, kPeerClosed, kError };

/// A completion queue with its completion channel. Several queue pairs of
/// one device may share it; each completion names its queue pair, and
/// `depth` must cover the work requests of all of them (an overrun fails the
/// queue). Polling and waiting are for one thread at a time; Interrupt from
/// any thread.
class CompletionQueue {
public:
  [[nodiscard]] static std::unique_ptr<CompletionQueue> Create(
      Device& device, std::uint32_t depth, std::string* error);
  ~CompletionQueue();
  CompletionQueue(const CompletionQueue&) = delete;
  CompletionQueue& operator=(const CompletionQueue&) = delete;

  /// Completed work requests, at most `max` (and at most 16); -1 with
  /// `error` when one failed (its queue pair is then in error and the link is
  /// lost). Completions polled before a failed one are returned first; the
  /// failure follows on the next call and on every later one, for every
  /// queue pair on this queue, and completions polled after it are lost.
  [[nodiscard]] int Poll(Completion* out, int max, std::string* error);
  /// Waits up to `timeout_ms` (negative: no limit) for a completion, an
  /// Interrupt, the peer closing `watch` (unless kInvalidSocket), or a device
  /// event; kError when the events report the port down, the device lost,
  /// this queue overrun or a queue pair posting to it failed.
  /// A completion may already be queued when it returns kCompletion; poll
  /// before waiting again.
  [[nodiscard]] Wait Await(int timeout_ms, net::Socket watch,
                           std::string* error);
  /// Wakes Await, now and on every later call, for every queue pair on this
  /// queue.
  void Interrupt() noexcept;

  struct Impl;
  [[nodiscard]] Impl& impl() const noexcept { return *impl_; }

private:
  explicit CompletionQueue(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

/// A reliable-connected queue pair. Posting and polling one direction is for
/// one thread at a time, and Interrupt from any thread. The two directions
/// may run concurrently only on separate completion queues: polling and
/// waiting follow the completion queue, so queue pairs sharing one take turns.
class QueuePair {
public:
  /// A queue pair with completion queues of its own: sends and writes
  /// complete on one, receives on the other.
  [[nodiscard]] static std::unique_ptr<QueuePair> Create(
      Device& device, std::uint32_t send_depth, std::uint32_t receive_depth,
      std::string* error);
  /// A queue pair on the caller's completion queues of `device`, which may be
  /// one queue and may be shared with other queue pairs. They must outlive
  /// the queue pair.
  [[nodiscard]] static std::unique_ptr<QueuePair> Create(
      Device& device, CompletionQueue& send, CompletionQueue& receive,
      std::uint32_t send_depth, std::uint32_t receive_depth,
      std::string* error);
  ~QueuePair();
  QueuePair(const QueuePair&) = delete;
  QueuePair& operator=(const QueuePair&) = delete;

  [[nodiscard]] std::uint32_t number() const noexcept;
  /// This side's random first packet sequence number.
  [[nodiscard]] std::uint32_t packet_sequence() const noexcept;

  /// Moves the queue pair to ready-to-send with `peer`, at the smaller MTU.
  [[nodiscard]] bool Connect(const Peer& peer, std::string* error);

  [[nodiscard]] bool PostReceive(std::uint64_t id, const Region& region,
                                 std::size_t offset, std::uint32_t bytes,
                                 std::string* error);
  /// A receive without a buffer, which a peer's write with immediate data or
  /// a zero-length send consumes.
  [[nodiscard]] bool PostReceive(std::uint64_t id, std::string* error);
  /// A signaled send of `bytes` at `offset` of `region` (no data for zero),
  /// carrying `immediate` when given.
  [[nodiscard]] bool PostSend(std::uint64_t id, const Region& region,
                              std::size_t offset, std::uint32_t bytes,
                              std::string* error,
                              std::optional<std::uint32_t> immediate = {});
  /// A signaled write of `bytes` at `offset` of `region` to the peer's
  /// `remote_address`, registered with `remote_key`. With `immediate` it also
  /// consumes one of the peer's posted receives, whose completion carries the
  /// value.
  [[nodiscard]] bool PostWrite(std::uint64_t id, const Region& region,
                               std::size_t offset, std::uint32_t bytes,
                               std::uint64_t remote_address,
                               std::uint32_t remote_key, std::string* error,
                               std::optional<std::uint32_t> immediate = {});

  /// Completed sends and writes, at most `max`, from the send completion
  /// queue; -1 with `error` when one failed (the queue pair is then in error
  /// and the link is lost). A shared queue also yields other queue pairs'.
  [[nodiscard]] int PollSend(Completion* out, int max, std::string* error);
  /// Completed receives, as PollSend, from the receive completion queue.
  [[nodiscard]] int PollReceive(Completion* out, int max, std::string* error);

  /// Await on the receive completion queue.
  [[nodiscard]] Wait WaitReceive(int timeout_ms, net::Socket watch,
                                 std::string* error);
  /// Interrupts the receive completion queue, for every queue pair on it.
  void Interrupt() noexcept;

  /// Reads pending device events; false with `error` once the device
  /// reported this queue pair failed, the port down or the device lost.
  [[nodiscard]] bool CheckEvents(std::string* error);

  struct Impl;

private:
  explicit QueuePair(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::platform::rdma

#endif  // GUFO_CORE_PLATFORM_RDMA_HPP_
