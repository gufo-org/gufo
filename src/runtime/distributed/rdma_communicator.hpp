#ifndef GUFO_RUNTIME_DISTRIBUTED_RDMA_COMMUNICATOR_HPP_
#define GUFO_RUNTIME_DISTRIBUTED_RDMA_COMMUNICATOR_HPP_

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "src/platform/os/gpu_queue_remap.hpp"
#include "src/platform/os/net.hpp"
#include "src/runtime/distributed/gpu_stop_watch.hpp"
#include "src/runtime/distributed/tp_communicator.hpp"

namespace gufo::distributed {

/// How the two ranks describe their queue pairs and windows to each other.
/// The descriptions carry queue pair numbers and memory keys that let the
/// peer write into this rank's memory, so the caller's channel must be
/// authenticated (the serving layer uses its paired control channel).
class TpBootstrap {
public:
  virtual ~TpBootstrap() = default;
  /// Sends `local` and returns the peer's message of the same round. It must
  /// fail within a bounded time when the peer sends nothing: a peer that
  /// dies or hangs mid-setup leaves this rank waiting in it. A peer that
  /// fails its own setup still answers the round, marked failed.
  [[nodiscard]] virtual bool Exchange(std::span<const std::uint8_t> local,
                                      std::vector<std::uint8_t>* remote,
                                      std::string* error) = 0;
  /// A connection the peer holds open while it lives: it becomes readable or
  /// closes when the peer goes away. Waits watch it to fail at once instead
  /// of after the transport's retries; kInvalidSocket for none. It must
  /// outlive the communicator.
  [[nodiscard]] virtual net::Socket watch() const noexcept = 0;
};

struct RdmaCommunicatorConfig {
  std::uint32_t rank{0};
  /// HIP device of this rank.
  int hip_device{0};
  /// The verbs device and port, for example usb4_rdma0 and 1. The ranks
  /// choose a pair of devices on one cable from their node descriptions when
  /// the device is empty on either rank or the two are not on one cable
  /// (SelectRdmaDevices).
  std::string rdma_device;
  std::uint8_t rdma_port{1};
  /// The GID table entry; unset uses 0 on InfiniBand and on RoCE the port's
  /// RoCE v2 GID (SelectRoceV2Gid).
  std::optional<std::uint32_t> gid_index;
  /// Each of the three windows per direction holds one exchange: one prefill
  /// batch's partial (4,224 rows of 2,560 floats fit 48 MiB).
  std::size_t window_bytes{48U << 20};
  /// Exchange in device memory when both ranks can register DMA-BUF memory;
  /// false keeps the mapped host windows.
  bool device_windows{true};
  /// How long one exchange waits for a living peer. A dead peer closes the
  /// watch connection, and a lost link raises a device event, long before.
  std::chrono::milliseconds exchange_timeout{std::chrono::minutes(3)};
  /// How the exchange thread restarts this rank's GPU when it stops before
  /// it publishes a queued partial or before it drains (ExpectDrain).
  GpuStopConfig gpu_stop{.remap = platform::RemapGpuQueue};
};

/// A two-rank reliable-connected RDMA communicator. Each exchange is one
/// message with immediate data into the peer's window of that exchange:
/// with device windows a send into a posted receive window, so the NIC reads
/// and writes GPU memory directly; otherwise a write into mapped host
/// windows. Completions wake an event-driven completion channel after a
/// short spin. Overlapped and queued exchanges run on a background thread.
[[nodiscard]] std::shared_ptr<TpCommunicator> CreateRdmaCommunicator(
    const RdmaCommunicatorConfig& config, TpBootstrap& bootstrap,
    std::string* error);

}  // namespace gufo::distributed

#endif  // GUFO_RUNTIME_DISTRIBUTED_RDMA_COMMUNICATOR_HPP_
