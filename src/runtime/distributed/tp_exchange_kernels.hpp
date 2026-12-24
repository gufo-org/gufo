#ifndef GUFO_RUNTIME_DISTRIBUTED_TP_EXCHANGE_KERNELS_HPP_
#define GUFO_RUNTIME_DISTRIBUTED_TP_EXCHANGE_KERNELS_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::distributed {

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

/// Publishes `value` into `*ready` at system scope unless `*arrived` holds
/// kArrivedFailed. Used after an async SDMA P2P copy on a dedicated comm
/// stream.
void SignalValue(std::uint64_t* ready, const std::uint64_t* arrived,
                 std::uint64_t value, hipStream_t stream);

/// Publishes kArrivedFailed into `*flag` at system scope (used on a dedicated
/// non-blocking abort stream so a blocked WaitValue releases immediately).
void WriteAbortFlag(std::uint64_t* flag, hipStream_t stream);

/// Graph-capturable 1-thread GPU-to-GPU barrier over the IPC fast sequence
/// ring. Synchronizes both ranks on `stream` in ~2 us without host calls.
void IpcBarrier(std::uint64_t* peer_flag, const std::uint64_t* local_flag,
                std::uint64_t* d_seq, std::uint32_t* timed_out,
                std::uint64_t wait_ticks, hipStream_t stream);

/// Adds `count` floats of the peer's partial to this rank's in place. Both
/// ranks add the same two operands, so their sums are bit-identical.
void AddPeerPartial(const float* peer, float* data, std::size_t count,
                    hipStream_t stream);

/// Joins the two ranks' column blocks of a row-major `rows` x
/// (`cols0` + `cols1`) matrix of `element_bytes`-byte elements (2 or 4):
/// row r of `out` is rank 0's `cols0` columns, then rank 1's `cols1`. `own`
/// is this rank's block and `peer` the other rank's, each row-major and
/// packed. For row-split TP the matrix is the full output each rank computes
/// a block of; a copy, so both ranks hold the same bits. `out` must not
/// overlap `own` or `peer`.
void GatherColumns(const void* own, const void* peer, void* out,
                   std::size_t rows, std::size_t cols0, std::size_t cols1,
                   std::size_t element_bytes, std::uint32_t rank,
                   hipStream_t stream);

/// Graph-capturable, device-autonomous fused HIP P2P IPC AllReduce (sum) of
/// `count` floats in place. Advances `*d_seq` on the GPU so repeated launches
/// (including HIP graph replays) stay in lockstep with zero host calls.
/// `num_slots` must be a power of two; `slot_stride_floats` is the stride in
/// floats between ring slots.
void FusedIpcAllReduceF32(float* data, float* peer_slots,
                          const float* local_slots,
                          std::size_t slot_stride_floats,
                          std::uint32_t num_slots, std::uint64_t* peer_flag,
                          const std::uint64_t* local_flag, std::uint64_t* d_seq,
                          std::uint32_t* arrivals, std::uint32_t* timed_out,
                          std::uint64_t wait_ticks, std::size_t count,
                          hipStream_t stream);

/// Graph-capturable HIP P2P IPC AllGather of `count` floats: sends `local_src`
/// to the peer and copies the peer's `count` floats into `peer_dst`.
void IpcAllGatherF32(const float* local_src, float* peer_dst, float* peer_slots,
                     const float* local_slots, std::size_t slot_stride_floats,
                     std::uint32_t num_slots, std::uint64_t* peer_flag,
                     const std::uint64_t* local_flag, std::uint64_t* d_seq,
                     std::uint32_t* arrivals, std::uint32_t* timed_out,
                     std::uint64_t wait_ticks, std::size_t count,
                     hipStream_t stream);

/// Graph-capturable HIP P2P IPC AllGather for `rows` x `half_cols` float
/// blocks packed in `local_packed`, scattering rank 0's and rank 1's halves
/// into row-major `full_out` (`rows` x `2 * half_cols`).
void IpcAllGatherRowsF32(const float* local_packed, float* full_out,
                         float* peer_slots, const float* local_slots,
                         std::size_t slot_stride_floats,
                         std::uint32_t num_slots, std::uint64_t* peer_flag,
                         const std::uint64_t* local_flag, std::uint64_t* d_seq,
                         std::uint32_t* arrivals, std::uint32_t* timed_out,
                         std::uint64_t wait_ticks, std::size_t rows,
                         std::size_t half_cols, std::uint32_t rank,
                         hipStream_t stream);

}  // namespace gufo::distributed

#endif  // GUFO_RUNTIME_DISTRIBUTED_TP_EXCHANGE_KERNELS_HPP_
