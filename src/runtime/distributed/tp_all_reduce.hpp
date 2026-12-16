#ifndef GUFO_RUNTIME_DISTRIBUTED_TP_ALL_REDUCE_HPP_
#define GUFO_RUNTIME_DISTRIBUTED_TP_ALL_REDUCE_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <functional>
#include <memory>
#include <span>
#include <string>

#include "src/runtime/distributed/tp_communicator.hpp"

namespace gufo::distributed {

/// The executor's TP=2 sum (rocm::Executor::Options::all_reduce and
/// reduce_status) over `communicator`'s queued exchanges: the GPU stages
/// each partial and waits for the peer's on its own stream, then adds it in
/// place, so the host queues a whole forward without waiting.
///
/// `start` and `finish` are the two halves of `reduce`: start stages the
/// partial, and finish waits for the peer's and adds it, so the stream can
/// compute other rows while the partials cross the link. Sums finish in the
/// order they started, at most two are in flight, and `reduce` needs none.
struct TpAllReduce {
  using Sum =
      std::function<bool(float*, std::size_t, hipStream_t, std::string*)>;
  Sum reduce;
  Sum start;
  Sum finish;
  std::function<bool(std::string*)> status;
};
[[nodiscard]] TpAllReduce MakeTpAllReduce(
    std::shared_ptr<TpCommunicator> communicator);

/// One row-split output of a gather (QueueGather): this rank's packed `rows`
/// x `cols[rank]` block of `element_bytes`-byte elements (2 or 4) lies at
/// `offset` bytes into the sent region on both ranks, and the joined full
/// rows go to `out` (GatherColumns), which must not overlap the region.
struct GatherBlock {
  std::size_t offset{0};
  void* out{nullptr};
  std::size_t rows{0};
  std::size_t cols0{0};
  std::size_t cols1{0};
  std::size_t element_bytes{4};
};
/// The bytes a block takes in the sent region: the wider rank's block,
/// rounded to 16 bytes, so both ranks place the next block at one offset.
[[nodiscard]] std::size_t GatherBlockBytes(std::size_t rows, std::size_t cols0,
                                           std::size_t cols1,
                                           std::size_t element_bytes) noexcept;
/// Queues one exchange of the region at `own` holding `blocks` on `stream`
/// without waiting: the GPU stages the region, waits for the peer's and joins
/// each block, so both ranks hold the same full rows. Fails, queuing nothing,
/// for a region over MaxPartialBytes or blocks that do not fit it in order.
/// CheckQueued reports a failed exchange.
[[nodiscard]] bool QueueGather(TpCommunicator& communicator, const void* own,
                               std::span<const GatherBlock> blocks,
                               hipStream_t stream, std::string* error);

/// QueueGather in two halves, so the stream computes other work while the
/// region is in flight: StartGather queues the staging of a single block's
/// region (and the send), FinishGather the wait for the peer's region and the
/// join. Between them the stream may queue anything that leaves the region
/// at `own` and the block's output unread and unwritten, including one more
/// StartGather on the same communicator (QueuePartial's rule) or gathers on
/// another communicator. Finish every started gather, in order per
/// communicator, before CheckQueued.
struct StartedGather {
  TpCommunicator::QueuedPartial queued;
  const void* own{nullptr};
  GatherBlock block;
  std::uint32_t rank{0};
};
[[nodiscard]] bool StartGather(TpCommunicator& communicator, const void* own,
                               const GatherBlock& block, hipStream_t stream,
                               StartedGather* started, std::string* error);
void FinishGather(const StartedGather& started, hipStream_t stream);

}  // namespace gufo::distributed

#endif  // GUFO_RUNTIME_DISTRIBUTED_TP_ALL_REDUCE_HPP_
