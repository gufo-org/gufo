#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_DISTRIBUTED_USB4_STREAM_COMMUNICATOR_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_DISTRIBUTED_USB4_STREAM_COMMUNICATOR_HPP_

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "src/families/qwen/qwen4exp_engine/distributed/rdma_communicator.hpp"
#include "src/families/qwen/qwen4exp_engine/distributed/tp_communicator.hpp"
#include "src/platform/os/usb4_stream.hpp"

namespace gufo::models::qwen4exp::distributed {

struct Usb4StreamCommunicatorConfig {
  std::uint32_t rank{0};
  /// HIP device of this rank.
  int hip_device{0};
  /// Linux thunderbolt_stream character device, for example /dev/tbstream0.
  std::string device_path;
  /// Each of the three windows per direction holds one framed exchange: one
  /// prefill batch's partial (4,224 rows of 2,560 floats fit 48 MiB).
  std::size_t window_bytes{48U << 20};
  /// How long one exchange waits for a living peer before timing out.
  std::chrono::milliseconds exchange_timeout{std::chrono::minutes(3)};
};

/// A two-rank TP=2 communicator over Linux's in-tree thunderbolt_stream
/// (/dev/tbstream*) character device, requiring no out-of-tree kernel module
/// and no rdma-core / libibverbs dependency.
///
/// Uses three coherent GPU-mapped pinned host windows per direction, reusing
/// StagePartial / WaitValue / AddPeerPartial so queued decode exchanges run
/// without mid-layer host synchronization. Full-duplex non-blocking reads and
/// writes pump each framed exchange over the stream while monitoring Abort and
/// the bootstrap watch socket.
[[nodiscard]] std::shared_ptr<TpCommunicator> CreateUsb4StreamCommunicator(
    const Usb4StreamCommunicatorConfig& config, TpBootstrap& bootstrap,
    std::string* error);

/// Same as CreateUsb4StreamCommunicator, adopting an already-open channel
/// (such as platform::usb4_stream::Channel::CreateLoopbackPair for single-host
/// tests).
[[nodiscard]] std::shared_ptr<TpCommunicator>
CreateUsb4StreamCommunicatorForChannel(
    const Usb4StreamCommunicatorConfig& config,
    std::unique_ptr<platform::usb4_stream::Channel> channel,
    TpBootstrap& bootstrap, std::string* error);

}  // namespace gufo::models::qwen4exp::distributed

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_DISTRIBUTED_USB4_STREAM_COMMUNICATOR_HPP_
