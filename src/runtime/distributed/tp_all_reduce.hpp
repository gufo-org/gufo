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
/// x `cols[rank]` block of `element_bytes`-byte elements (2 or 4) is sent, and
/// the joined full rows go to `out` (GatherColumns), which must not overlap
/// the sent region. A region holds its blocks one after the other, each
/// starting on a 16-byte boundary: a rank's offsets follow its own columns.
struct GatherBlock {
  void* out{nullptr};
  std::size_t rows{0};
  std::size_t cols0{0};
  std::size_t cols1{0};
  std::size_t element_bytes{4};
  std::size_t out_stride{0};  ///< elements between rows of `out`, 0 if packed
};
/// The bytes a rank's block of `cols` columns takes in its region.
[[nodiscard]] constexpr std::size_t GatherBlockBytes(
    std::size_t rows, std::size_t cols, std::size_t element_bytes) noexcept {
  return (rows * cols * element_bytes + 15) / 16 * 16;
}
/// The bytes that a small exchange of a region of `bytes` sends
/// (ExchangeColumns).
[[nodiscard]] constexpr std::size_t GatherMessageBytes(
    std::size_t bytes) noexcept {
  return (bytes / sizeof(float) + 2) / 3 * 16;
}
/// The bytes of the wider rank's region, which both ranks send.
[[nodiscard]] std::size_t GatherRegionBytes(
    std::span<const GatherBlock> blocks) noexcept;
/// Queues one exchange of the region at `own` holding `blocks` on `stream`
/// without waiting: the GPU stages the region, waits for the peer's and joins
/// each block, so both ranks hold the same full rows. Fails, queuing nothing,
/// for a region over MaxPartialBytes.
/// CheckQueued reports a failed exchange. With `step`, a gather that takes a
/// single launch adds one to the device counter `step->done` once the rows are
/// stored, so a launch without the stream's barrier can wait for them alone.
/// With `step->add` the region is a sum that the gather takes itself
/// (ExchangeColumnsJob::add): it fails for one that a single launch cannot.
inline constexpr std::size_t kGatherAddRows = 6;  ///< of a sum
struct GatherStep {
  std::uint32_t* done{nullptr};
  const float* add{nullptr};
  bool counted{false};  ///< set when the gather will add its step
};
[[nodiscard]] bool QueueGather(TpCommunicator& communicator, const void* own,
                               std::span<const GatherBlock> blocks,
                               hipStream_t stream, std::string* error,
                               GatherStep* step = nullptr);

/// QueueGather in two halves, so the stream computes other work while the
/// region is in flight: StartGather queues the staging of a single block's
/// region (and the send), FinishGather the wait for the peer's region and the
/// join. Between them the stream may queue anything that leaves the region
/// at `own` and the block's output unread and unwritten, including one more
/// StartGather on the same communicator (QueuePartial's rule) or gathers on
/// another communicator. Finish every started gather, in order per
/// communicator, before CheckQueued. A null `own` says that this rank's
/// columns are in the block's output already: they are sent from there, may be
/// read before the finish, and only the peer's are stored.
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

/// A gather whose joined rows only one rank needs: rank r computed its columns
/// of all rows, sends the `rows[r]` ones that the peer keeps, and joins the
/// `rows[1 - r]` ones it keeps itself. StartCross sends this rank's packed
/// block at `send`; FinishCross joins `own`, its packed block of the rows it
/// keeps, with the peer's into `out`. StartGather's rules hold for both blocks.
/// Rows at `send` lie `send_stride` elements apart (0: packed), so a rank can
/// send columns from the full rows it wrote them to; a null `own` says that its
/// columns of the kept rows are in `out` already.
struct CrossGather {
  void* out{nullptr};
  std::size_t rows[2]{};
  std::size_t cols[2]{};
  std::size_t element_bytes{4};
  std::size_t send_stride{0};
  std::size_t out_stride{0};  ///< elements between rows of `out`, 0 if packed
};
struct StartedCross {
  TpCommunicator::QueuedPartial queued;
  CrossGather gather;
  std::uint32_t rank{0};
};
[[nodiscard]] bool StartCross(TpCommunicator& communicator, const void* send,
                              const CrossGather& gather, hipStream_t stream,
                              StartedCross* started, std::string* error);
void FinishCross(const StartedCross& started, const void* own,
                 hipStream_t stream);

/// An array of rows that both ranks end up holding whole, while each computed
/// a part of them. Rows take a multiple of 16 bytes and start on one.
struct RowArray {
  void* rows{nullptr};
  std::size_t row_bytes{0};
};
/// The exchange of up to kRowArrays arrays' rows in one region, in the two
/// halves of StartGather and FinishGather and under their rules: rank 0
/// computed rows 0 to `split` of `rows`, rank 1 the rest. StartRows sends this
/// rank's rows, FinishRows stores the peer's in place; between them this
/// rank's rows may be read, and the peer's not touched.
inline constexpr std::size_t kRowArrays = 4;
struct StartedRows {
  TpCommunicator::QueuedPartial queued;
  RowArray arrays[kRowArrays]{};
  std::size_t count{0};
  std::size_t rows{0};
  std::size_t split{0};
  std::uint32_t rank{0};
};
[[nodiscard]] bool StartRows(TpCommunicator& communicator,
                             std::span<const RowArray> arrays, std::size_t rows,
                             std::size_t split, hipStream_t stream,
                             StartedRows* started, std::string* error);
void FinishRows(const StartedRows& started, hipStream_t stream);

}  // namespace gufo::distributed

#endif  // GUFO_RUNTIME_DISTRIBUTED_TP_ALL_REDUCE_HPP_
