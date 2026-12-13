#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_DISTRIBUTED_TP_EXCHANGE_KERNELS_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_DISTRIBUTED_TP_EXCHANGE_KERNELS_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::models::qwen4exp::distributed {

/// The arrived value of a failed communicator: it releases every wait, and
/// StagePartial then leaves the send window alone.
inline constexpr std::uint64_t kArrivedFailed = ~0ULL;

/// Copies `count` floats of `partial` into the exchange's `send` window and
/// then publishes `value` in `ready`: every block's copies reach the system
/// scope first, so the host that reads `value` also sees the whole partial.
/// `send` and `partial` are copied in 16-byte vectors when both are 16-byte
/// aligned, else one float at a time.
/// `arrivals` is a zeroed device counter that the kernel resets. Once
/// `*arrived` holds kArrivedFailed it copies nothing and publishes nothing:
/// after a failure the NIC may still read the send window, and the peer must
/// not accept a partial torn by a later copy.
void StagePartial(const float* partial, float* send, std::size_t count,
                  std::uint32_t* arrivals, std::uint64_t* ready,
                  const std::uint64_t* arrived, std::uint64_t value,
                  hipStream_t stream);

/// Holds `stream` until `*flag` reaches `value`, or sets `*timed_out` after
/// `ticks` of the device wall clock and lets it run on.
void WaitValue(const std::uint64_t* flag, std::uint64_t value,
               std::uint64_t ticks, std::uint32_t* timed_out,
               hipStream_t stream);

/// Adds `count` floats of the peer's partial to this rank's in place. Both
/// ranks add the same two operands, so their sums are bit-identical.
void AddPeerPartial(const float* peer, float* data, std::size_t count,
                    hipStream_t stream);

}  // namespace gufo::models::qwen4exp::distributed

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_DISTRIBUTED_TP_EXCHANGE_KERNELS_HPP_
