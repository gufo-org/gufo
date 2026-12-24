#ifndef GUFO_RUNTIME_DISTRIBUTED_IPC_COMMUNICATOR_HPP_
#define GUFO_RUNTIME_DISTRIBUTED_IPC_COMMUNICATOR_HPP_

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "src/runtime/distributed/rdma_communicator.hpp"
#include "src/runtime/distributed/tp_communicator.hpp"

namespace gufo::distributed {

struct IpcCommunicatorConfig {
  std::uint32_t rank{0};
  int hip_device{0};
  /// Size of each ring-buffer receive window on each rank. Four windows are
  /// allocated per rank in one contiguous VRAM region so serial and overlapped
  /// (at most two in-flight) exchanges never race on slot reuse.
  std::size_t window_bytes{48U << 20};
  std::chrono::milliseconds exchange_timeout{std::chrono::minutes(3)};
};

/// A two-rank single-host HIP IPC P2P communicator. Each rank allocates a
/// 4-slot VRAM ring buffer plus an atomic arrival flag and exports one
/// hipIpcMemHandle_t over `bootstrap`. Exchanges write directly over PCIe P2P
/// into the peer GPU's VRAM and signal its arrival flag with system-scope
/// atomics — no host bounce thread on the critical path.
[[nodiscard]] std::shared_ptr<TpCommunicator> CreateIpcCommunicator(
    const IpcCommunicatorConfig& config, TpBootstrap& bootstrap,
    std::string* error);

}  // namespace gufo::distributed

#endif  // GUFO_RUNTIME_DISTRIBUTED_IPC_COMMUNICATOR_HPP_
