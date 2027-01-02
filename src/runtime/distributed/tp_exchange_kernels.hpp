#ifndef GUFO_RUNTIME_DISTRIBUTED_TP_EXCHANGE_KERNELS_HPP_
#define GUFO_RUNTIME_DISTRIBUTED_TP_EXCHANGE_KERNELS_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/runtime/distributed/tp_exchange_protocol.hpp"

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
/// not accept a partial torn by a later copy. Before that it waits until
/// `*arrived` reaches `after`, from when on the send window is free.
void StagePartial(const float* partial, float* send, std::size_t count,
                  std::uint32_t* arrivals, std::uint64_t* ready,
                  const std::uint64_t* arrived, std::uint64_t value,
                  hipStream_t stream, std::uint64_t after = 0);

/// StagePartial for `cols` columns of a row-major matrix that stay where they
/// are: row r starts at `columns` + r * `stride` elements of `element_bytes`
/// (2 or 4), and `send` takes the rows packed.
void StageColumns(const void* columns, float* send, std::size_t rows,
                  std::size_t cols, std::size_t stride,
                  std::size_t element_bytes, std::uint32_t* arrivals,
                  std::uint64_t* ready, const std::uint64_t* arrived,
                  std::uint64_t value, hipStream_t stream,
                  std::uint64_t after = 0);

/// Holds `stream` until `*flag` reaches `value`, or sets `*timed_out` after
/// `ticks` of the device wall clock and lets it run on.
void WaitValue(const std::uint64_t* flag, std::uint64_t value,
               std::uint64_t ticks, std::uint32_t* timed_out,
               hipStream_t stream);

/// StagePartial, WaitValue and GatherColumns of a small exchange in one
/// launch: a decoded token makes about 200 of them, and each launch that
/// waits for the one before costs about 2 us. `own` and the regions hold up
/// to kExchangeColumnsBlocks column blocks, whose sizes and offsets count
/// 16-byte vectors, on which the buffers are aligned.
///
/// A message carries the region in marked vectors, three floats and a mark of
/// the exchange each. A driver tells of a message several handoffs after its
/// data landed, and a rank often finds its peer's there already: with `early`
/// the kernel takes every vector as soon as it holds the exchange's mark, and
/// `arrived` only releases what never comes. The mark is a NaN, which no
/// earlier contents of the window hold.
inline constexpr std::uint32_t kExchangeColumnsBlocks = 3;
struct ExchangeColumnsJob {
  const float4* own{nullptr};
  float4* send{nullptr};
  const float4* peer{nullptr};
  std::uint32_t* arrivals{nullptr};  ///< as StagePartial's
  std::uint64_t* ready{nullptr};
  const std::uint64_t* arrived{nullptr};
  std::uint64_t value{0};
  std::uint64_t after{0};  ///< as StagePartial's
  std::uint64_t wait_ticks{0};
  std::uint32_t* timed_out{nullptr};
  struct Block {
    float4* out;
    std::uint32_t offset0, offset1;  ///< in each rank's region
    std::uint32_t rows, cols0, cols1;
  } blocks[kExchangeColumnsBlocks]{};
  std::uint32_t vectors{0};  ///< of the wider region, which both ranks send
  std::uint32_t count{0};    ///< blocks
  std::uint32_t rank{0};
  std::uint32_t early{0};
  LaneFrames lanes{};  ///< the frames of `send` and `peer`
  /// A device counter that gains a step once the rows are stored, or null.
  std::uint32_t* done{nullptr};
  /// For a region of one block of floats, or null: kExchangeAddRows rows that
  /// join each of its rows in turn on the way out. Float i of row t is
  /// own[t][i] + add[t][0][i] + add[t][1][i] + ...
  const float* add{nullptr};
};
inline constexpr std::uint32_t kExchangeAddRows = 6;
/// The bytes of the message for a region of `vectors`.
[[nodiscard]] constexpr std::size_t MarkedBytes(std::size_t vectors) noexcept {
  return (vectors * 4 + 2) / 3 * 16;
}
void ExchangeColumns(const ExchangeColumnsJob& job, hipStream_t stream);

/// Up to kRowSpans copies made by one launch, in 16-byte vectors.
inline constexpr std::uint32_t kRowSpans = 4;
struct RowSpans {
  struct Span {
    const float4* from;
    float4* to;
    std::size_t vectors;
  } spans[kRowSpans]{};
  std::uint32_t count{0};
};
/// StagePartial for a partial that lies in several places: `spans` copy it
/// into the send window.
void StageRows(const RowSpans& spans, std::uint32_t* arrivals,
               std::uint64_t* ready, const std::uint64_t* arrived,
               std::uint64_t value, hipStream_t stream,
               std::uint64_t after = 0);
void CopyRows(const RowSpans& spans, hipStream_t stream);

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
/// overlap `own` or `peer`; its rows start `out_stride` elements apart, or
/// follow each other (0). A null `own` leaves this rank's columns of `out`,
/// which hold its block already, and stores the peer's beside them.
void GatherColumns(const void* own, const void* peer, void* out,
                   std::size_t rows, std::size_t cols0, std::size_t cols1,
                   std::size_t element_bytes, std::uint32_t rank,
                   hipStream_t stream, std::size_t out_stride = 0);

}  // namespace gufo::distributed

#endif  // GUFO_RUNTIME_DISTRIBUTED_TP_EXCHANGE_KERNELS_HPP_
