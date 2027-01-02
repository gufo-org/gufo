#include "src/runtime/distributed/tp_all_reduce.hpp"

#include <algorithm>
#include <cstdint>
#include <deque>
#include <string>
#include <utility>

#include "src/runtime/distributed/tp_exchange_kernels.hpp"

namespace gufo::distributed {

TpAllReduce MakeTpAllReduce(std::shared_ptr<TpCommunicator> communicator) {
  struct Started {
    TpCommunicator::QueuedPartial partial;
    const float* data{nullptr};
    std::size_t bytes{0};
  };
  auto started = std::make_shared<std::deque<Started>>();
  TpAllReduce result;
  result.start = [communicator, started](float* data, std::size_t bytes,
                                         hipStream_t stream,
                                         std::string* error) {
    // The communicator reuses a window two exchanges on.
    if (started->size() >= 2) {
      if (error != nullptr)
        *error = "a third TP sum started with two in flight";
      return false;
    }
    TpCommunicator::QueuedPartial queued;
    if (!communicator->QueuePartial(bytes, &queued, error))
      return false;
    StagePartial(data, queued.send, bytes / sizeof(float), queued.arrivals,
                 queued.ready, queued.arrived, queued.value, stream,
                 queued.after);
    started->push_back({queued, data, bytes});
    return true;
  };
  result.finish = [started](float* data, std::size_t bytes, hipStream_t stream,
                            std::string* error) {
    if (started->empty() || started->front().data != data ||
        started->front().bytes != bytes) {
      if (error != nullptr)
        *error = "TP sums finished out of order";
      return false;
    }
    const auto queued = started->front().partial;
    started->pop_front();
    WaitValue(queued.arrived, queued.value, queued.wait_ticks, queued.timed_out,
              stream);
    AddPeerPartial(queued.peer, data, bytes / sizeof(float), stream);
    return true;
  };
  result.reduce = [start = result.start, finish = result.finish](
                      float* data, std::size_t bytes, hipStream_t stream,
                      std::string* error) {
    return start(data, bytes, stream, error) &&
           finish(data, bytes, stream, error);
  };
  result.status = [communicator = std::move(communicator)](std::string* error) {
    return communicator->CheckQueued(error);
  };
  return result;
}

std::size_t GatherRegionBytes(std::span<const GatherBlock> blocks) noexcept {
  std::size_t bytes0 = 0, bytes1 = 0;
  for (const GatherBlock& block : blocks) {
    bytes0 += GatherBlockBytes(block.rows, block.cols0, block.element_bytes);
    bytes1 += GatherBlockBytes(block.rows, block.cols1, block.element_bytes);
  }
  return std::max(bytes0, bytes1);
}

namespace {

// The single launch of a gather, for one of decode's small exchanges of whole
// 16-byte vectors.
bool PlanExchangeColumns(const void* own, std::span<const GatherBlock> blocks,
                         std::size_t bytes, std::uint32_t rank,
                         ExchangeColumnsJob* job) {
  constexpr std::size_t kMaxBytes = std::size_t{512} << 10;
  constexpr std::size_t kVector = sizeof(float4);
  const auto aligned = [](const void* p) {
    return reinterpret_cast<std::uintptr_t>(p) % kVector == 0;
  };
  if (bytes > kMaxBytes || blocks.size() > kExchangeColumnsBlocks ||
      !aligned(own)) {
    return false;
  }
  *job = {
      .own = static_cast<const float4*>(own),
      .vectors = static_cast<std::uint32_t>(bytes / kVector),
      .count = static_cast<std::uint32_t>(blocks.size()),
      .rank = rank,
  };
  std::size_t offset0 = 0, offset1 = 0;
  for (std::size_t b = 0; b < blocks.size(); ++b) {
    const GatherBlock& block = blocks[b];
    const std::size_t bytes0 = block.cols0 * block.element_bytes;
    const std::size_t bytes1 = block.cols1 * block.element_bytes;
    if (bytes0 % kVector != 0 || bytes1 % kVector != 0 || !aligned(block.out) ||
        block.out_stride != 0) {
      return false;
    }
    job->blocks[b] = {
        .out = static_cast<float4*>(block.out),
        .offset0 = static_cast<std::uint32_t>(offset0 / kVector),
        .offset1 = static_cast<std::uint32_t>(offset1 / kVector),
        .rows = static_cast<std::uint32_t>(block.rows),
        .cols0 = static_cast<std::uint32_t>(bytes0 / kVector),
        .cols1 = static_cast<std::uint32_t>(bytes1 / kVector),
    };
    offset0 += block.rows * bytes0;
    offset1 += block.rows * bytes1;
  }
  return true;
}

}  // namespace

static_assert(kGatherAddRows == kExchangeAddRows);

bool QueueGather(TpCommunicator& communicator, const void* own,
                 std::span<const GatherBlock> blocks, hipStream_t stream,
                 std::string* error, GatherStep* step) {
  const std::uint32_t rank = communicator.rank();
  const std::size_t bytes = GatherRegionBytes(blocks);
  bool valid = !blocks.empty();
  for (const GatherBlock& block : blocks) {
    const std::size_t own_bytes = block.rows *
                                  (rank == 0 ? block.cols0 : block.cols1) *
                                  block.element_bytes;
    valid = valid && (block.element_bytes == 2 || block.element_bytes == 4) &&
            own_bytes % sizeof(float) == 0;
  }
  if (!valid || bytes > communicator.MaxPartialBytes()) {
    if (error != nullptr) {
      *error = "TP gather of " + std::to_string(bytes) +
               " bytes does not fit one exchange";
    }
    return false;
  }
  TpCommunicator::QueuedPartial queued;
  ExchangeColumnsJob job;
  const bool columns =
      PlanExchangeColumns(own, blocks, bytes, rank, &job) &&
      MarkedBytes(job.vectors) <= communicator.MaxPartialBytes();
  if (step != nullptr && step->add != nullptr &&
      (!columns || blocks.size() != 1 || blocks[0].cols0 == 0 ||
       blocks[0].cols1 == 0 || blocks[0].element_bytes != sizeof(float))) {
    if (error != nullptr) {
      *error = "TP gather of sums does not fit one launch";
    }
    return false;
  }
  if (!communicator.QueuePartial(columns ? MarkedBytes(job.vectors) : bytes,
                                 &queued, error)) {
    return false;
  }
  if (columns) {
    job.send = reinterpret_cast<float4*>(queued.send);
    job.peer = reinterpret_cast<const float4*>(queued.peer);
    job.arrivals = queued.arrivals;
    job.ready = queued.ready;
    job.arrived = queued.arrived;
    job.value = queued.value;
    job.after = queued.after;
    job.wait_ticks = queued.wait_ticks;
    job.timed_out = queued.timed_out;
    job.early = queued.lands_early ? 1 : 0;
    job.lanes = SplitLanes(queued.length, queued.lanes);
    if (step != nullptr) {
      job.done = step->done;
      job.add = step->add;
      step->counted = step->done != nullptr;
    }
    ExchangeColumns(job, stream);
    return true;
  }
  StagePartial(static_cast<const float*>(own), queued.send,
               bytes / sizeof(float), queued.arrivals, queued.ready,
               queued.arrived, queued.value, stream, queued.after);
  WaitValue(queued.arrived, queued.value, queued.wait_ticks, queued.timed_out,
            stream);
  const auto* mine = static_cast<const char*>(own);
  const auto* theirs = reinterpret_cast<const char*>(queued.peer);
  for (const GatherBlock& block : blocks) {
    GatherColumns(mine, theirs, block.out, block.rows, block.cols0, block.cols1,
                  block.element_bytes, rank, stream, block.out_stride);
    const std::size_t bytes0 =
        GatherBlockBytes(block.rows, block.cols0, block.element_bytes);
    const std::size_t bytes1 =
        GatherBlockBytes(block.rows, block.cols1, block.element_bytes);
    mine += rank == 0 ? bytes0 : bytes1;
    theirs += rank == 0 ? bytes1 : bytes0;
  }
  return true;
}

bool StartGather(TpCommunicator& communicator, const void* own,
                 const GatherBlock& block, hipStream_t stream,
                 StartedGather* started, std::string* error) {
  const std::uint32_t rank = communicator.rank();
  const std::size_t own_bytes = block.rows *
                                (rank == 0 ? block.cols0 : block.cols1) *
                                block.element_bytes;
  const std::size_t bytes = GatherRegionBytes({&block, 1});
  if ((block.element_bytes != 2 && block.element_bytes != 4) ||
      own_bytes % sizeof(float) != 0 ||
      bytes > communicator.MaxPartialBytes()) {
    if (error != nullptr) {
      *error = "TP gather of " + std::to_string(bytes) +
               " bytes does not fit one exchange";
    }
    return false;
  }
  started->own = own;
  started->block = block;
  started->rank = rank;
  if (!communicator.QueuePartial(bytes, &started->queued, error)) {
    return false;
  }
  const auto& q = started->queued;
  if (own == nullptr) {
    StageColumns(
        static_cast<const char*>(block.out) +
            (rank == 0 ? 0 : block.cols0) * block.element_bytes,
        q.send, block.rows, rank == 0 ? block.cols0 : block.cols1,
        block.out_stride != 0 ? block.out_stride : block.cols0 + block.cols1,
        block.element_bytes, q.arrivals, q.ready, q.arrived, q.value, stream,
        q.after);
    return true;
  }
  StagePartial(static_cast<const float*>(own), q.send, bytes / sizeof(float),
               q.arrivals, q.ready, q.arrived, q.value, stream, q.after);
  return true;
}

void FinishGather(const StartedGather& started, hipStream_t stream) {
  const auto& q = started.queued;
  WaitValue(q.arrived, q.value, q.wait_ticks, q.timed_out, stream);
  const GatherBlock& block = started.block;
  GatherColumns(static_cast<const char*>(started.own),
                reinterpret_cast<const char*>(q.peer), block.out, block.rows,
                block.cols0, block.cols1, block.element_bytes, started.rank,
                stream, block.out_stride);
}

bool StartCross(TpCommunicator& communicator, const void* send,
                const CrossGather& gather, hipStream_t stream,
                StartedCross* started, std::string* error) {
  const std::uint32_t rank = communicator.rank();
  std::size_t sent[2];
  for (int r = 0; r < 2; ++r) {
    sent[r] = gather.rows[r] * gather.cols[r] * gather.element_bytes;
  }
  const std::size_t bytes = std::max(sent[0], sent[1]);
  if ((gather.element_bytes != 2 && gather.element_bytes != 4) ||
      sent[0] % sizeof(float) != 0 || sent[1] % sizeof(float) != 0 ||
      bytes > communicator.MaxPartialBytes()) {
    if (error != nullptr) {
      *error = "TP gather of " + std::to_string(bytes) +
               " bytes does not fit one exchange";
    }
    return false;
  }
  started->gather = gather;
  started->rank = rank;
  if (!communicator.QueuePartial(bytes, &started->queued, error)) {
    return false;
  }
  const auto& q = started->queued;
  if (gather.send_stride != 0) {
    StageColumns(send, q.send, gather.rows[rank], gather.cols[rank],
                 gather.send_stride, gather.element_bytes, q.arrivals, q.ready,
                 q.arrived, q.value, stream, q.after);
    return true;
  }
  StagePartial(static_cast<const float*>(send), q.send,
               sent[rank] / sizeof(float), q.arrivals, q.ready, q.arrived,
               q.value, stream, q.after);
  return true;
}

void FinishCross(const StartedCross& started, const void* own,
                 hipStream_t stream) {
  const auto& q = started.queued;
  WaitValue(q.arrived, q.value, q.wait_ticks, q.timed_out, stream);
  const CrossGather& gather = started.gather;
  GatherColumns(own, q.peer, gather.out, gather.rows[1 - started.rank],
                gather.cols[0], gather.cols[1], gather.element_bytes,
                started.rank, stream, gather.out_stride);
}

bool StartRows(TpCommunicator& communicator, std::span<const RowArray> arrays,
               std::size_t rows, std::size_t split, hipStream_t stream,
               StartedRows* started, std::string* error) {
  static_assert(kRowArrays <= kRowSpans);
  constexpr std::size_t kVector = sizeof(float4);
  std::size_t line = 0;
  bool valid = !arrays.empty() && arrays.size() <= kRowArrays && split <= rows;
  for (const RowArray& array : arrays) {
    line += array.row_bytes;
    valid = valid && array.row_bytes % kVector == 0 &&
            reinterpret_cast<std::uintptr_t>(array.rows) % kVector == 0;
  }
  const std::size_t bytes = std::max(split, rows - split) * line;
  if (!valid || bytes > communicator.MaxPartialBytes()) {
    if (error != nullptr) {
      *error = "TP exchange of " + std::to_string(bytes) +
               " bytes of rows does not fit one exchange";
    }
    return false;
  }
  started->rows = rows;
  started->split = split;
  started->rank = communicator.rank();
  started->count = arrays.size();
  std::copy(arrays.begin(), arrays.end(), started->arrays);
  if (!communicator.QueuePartial(bytes, &started->queued, error)) {
    return false;
  }
  const auto& q = started->queued;
  const std::size_t first = started->rank == 0 ? 0 : split;
  const std::size_t own = started->rank == 0 ? split : rows - split;
  RowSpans spans{.count = static_cast<std::uint32_t>(arrays.size())};
  auto* send = reinterpret_cast<float4*>(q.send);
  for (std::size_t i = 0; i < arrays.size(); ++i) {
    const std::size_t vectors = arrays[i].row_bytes / kVector;
    spans.spans[i] = {
        static_cast<const float4*>(arrays[i].rows) + first * vectors, send,
        own * vectors};
    send += own * vectors;
  }
  StageRows(spans, q.arrivals, q.ready, q.arrived, q.value, stream, q.after);
  return true;
}

void FinishRows(const StartedRows& started, hipStream_t stream) {
  const auto& q = started.queued;
  WaitValue(q.arrived, q.value, q.wait_ticks, q.timed_out, stream);
  const std::size_t first = started.rank == 0 ? started.split : 0;
  const std::size_t theirs =
      started.rank == 0 ? started.rows - started.split : started.split;
  RowSpans spans{.count = static_cast<std::uint32_t>(started.count)};
  const auto* peer = reinterpret_cast<const float4*>(q.peer);
  for (std::size_t i = 0; i < started.count; ++i) {
    const std::size_t vectors = started.arrays[i].row_bytes / sizeof(float4);
    spans.spans[i] = {
        peer, static_cast<float4*>(started.arrays[i].rows) + first * vectors,
        theirs * vectors};
    peer += theirs * vectors;
  }
  CopyRows(spans, stream);
}

}  // namespace gufo::distributed
