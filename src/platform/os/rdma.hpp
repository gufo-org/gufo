#ifndef GUFO_CORE_PLATFORM_RDMA_HPP_
#define GUFO_CORE_PLATFORM_RDMA_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "src/platform/os/net.hpp"

namespace gufo::platform::rdma {

// Reliable-connected RDMA queue pairs through libibverbs, which is loaded on
// first use: a build or host without rdma-core runs everything else, and
// reports the missing library only when an RDMA link is asked for. Linux only;
// elsewhere every call reports that RDMA is unavailable.

using Gid = std::array<std::uint8_t, 16>;

/// An open verbs device port and its protection domain.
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

  [[nodiscard]] const Gid& gid() const noexcept;
  /// The port's active MTU as `ibv_mtu` (1 = 256 bytes ... 5 = 4096).
  [[nodiscard]] std::uint32_t mtu() const noexcept;

  struct Impl;
  [[nodiscard]] Impl& impl() const noexcept { return *impl_; }

private:
  explicit Device(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

/// Page-aligned host memory registered with a device; the peer may write it
/// when registered with `remote_write`.
class Region {
public:
  [[nodiscard]] static std::unique_ptr<Region> Register(Device& device,
                                                        std::size_t bytes,
                                                        bool remote_write,
                                                        std::string* error);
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
  Region(std::byte* data, std::size_t bytes, void* registration);
  std::byte* data_;
  std::size_t bytes_;
  void* registration_;
};

/// The other side of a queue pair, as it describes itself.
struct Peer {
  Gid gid{};
  std::uint32_t qp_number{0};
  std::uint32_t packet_sequence{0};
  std::uint32_t mtu{0};
};

struct Completion {
  std::uint64_t id{0};
  /// Bytes received; zero for a send or write.
  std::uint32_t bytes{0};
  bool receive{false};
};

enum class Wait { kCompletion, kTimeout, kInterrupted, kPeerClosed, kError };

/// A reliable-connected queue pair with one completion queue per direction.
/// Posting and polling one direction is for one thread at a time; the two
/// directions may run concurrently, and Interrupt from any thread.
class QueuePair {
public:
  [[nodiscard]] static std::unique_ptr<QueuePair> Create(
      Device& device, std::uint32_t send_depth, std::uint32_t receive_depth,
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
  /// A signaled send of `bytes` at `offset` of `region`.
  [[nodiscard]] bool PostSend(std::uint64_t id, const Region& region,
                              std::size_t offset, std::uint32_t bytes,
                              std::string* error);
  /// A signaled write of `bytes` at `offset` of `region` to the peer's
  /// `remote_address`, registered with `remote_key`.
  [[nodiscard]] bool PostWrite(std::uint64_t id, const Region& region,
                               std::size_t offset, std::uint32_t bytes,
                               std::uint64_t remote_address,
                               std::uint32_t remote_key, std::string* error);

  /// Completed sends and writes, at most `max`; -1 with `error` when one
  /// failed (the queue pair is then in error and the link is lost).
  [[nodiscard]] int PollSend(Completion* out, int max, std::string* error);
  /// Completed receives, as PollSend.
  [[nodiscard]] int PollReceive(Completion* out, int max, std::string* error);

  /// Waits up to `timeout_ms` (negative: no limit) for a receive completion,
  /// an Interrupt, or the peer closing `watch` (unless kInvalidSocket). A
  /// completion may already be queued when it returns kCompletion; poll
  /// before waiting again.
  [[nodiscard]] Wait WaitReceive(int timeout_ms, net::Socket watch,
                                 std::string* error);
  /// Wakes WaitReceive, now and on every later call.
  void Interrupt() noexcept;

  struct Impl;

private:
  explicit QueuePair(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::platform::rdma

#endif  // GUFO_CORE_PLATFORM_RDMA_HPP_
