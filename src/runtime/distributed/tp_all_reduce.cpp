#include "src/runtime/distributed/tp_all_reduce.hpp"

#include <algorithm>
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
                 queued.ready, queued.arrived, queued.value, stream);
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

std::size_t GatherBlockBytes(std::size_t rows, std::size_t cols0,
                             std::size_t cols1,
                             std::size_t element_bytes) noexcept {
  return (rows * std::max(cols0, cols1) * element_bytes + 15) / 16 * 16;
}

bool QueueGather(TpCommunicator& communicator, const void* own,
                 std::span<const GatherBlock> blocks, hipStream_t stream,
                 std::string* error) {
  const std::uint32_t rank = communicator.rank();
  std::size_t bytes = 0;
  bool valid = !blocks.empty();
  for (const GatherBlock& block : blocks) {
    const std::size_t own_bytes = block.rows *
                                  (rank == 0 ? block.cols0 : block.cols1) *
                                  block.element_bytes;
    valid = valid && (block.element_bytes == 2 || block.element_bytes == 4) &&
            own_bytes % sizeof(float) == 0 && block.offset % 16 == 0 &&
            block.offset >= bytes;
    bytes = block.offset + GatherBlockBytes(block.rows, block.cols0,
                                            block.cols1, block.element_bytes);
  }
  if (!valid || bytes > communicator.MaxPartialBytes()) {
    if (error != nullptr) {
      *error = "TP gather of " + std::to_string(bytes) +
               " bytes does not fit one exchange";
    }
    return false;
  }
  TpCommunicator::QueuedPartial queued;
  if (!communicator.QueuePartial(bytes, &queued, error)) {
    return false;
  }
  StagePartial(static_cast<const float*>(own), queued.send,
               bytes / sizeof(float), queued.arrivals, queued.ready,
               queued.arrived, queued.value, stream);
  WaitValue(queued.arrived, queued.value, queued.wait_ticks, queued.timed_out,
            stream);
  const auto* mine = static_cast<const char*>(own);
  const auto* theirs = reinterpret_cast<const char*>(queued.peer);
  for (const GatherBlock& block : blocks) {
    GatherColumns(mine + block.offset, theirs + block.offset, block.out,
                  block.rows, block.cols0, block.cols1, block.element_bytes,
                  rank, stream);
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
  const std::size_t bytes = GatherBlockBytes(block.rows, block.cols0,
                                             block.cols1, block.element_bytes);
  if ((block.element_bytes != 2 && block.element_bytes != 4) ||
      own_bytes % sizeof(float) != 0 || block.offset != 0 ||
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
  StagePartial(static_cast<const float*>(own), q.send, bytes / sizeof(float),
               q.arrivals, q.ready, q.arrived, q.value, stream);
  return true;
}

void FinishGather(const StartedGather& started, hipStream_t stream) {
  const auto& q = started.queued;
  WaitValue(q.arrived, q.value, q.wait_ticks, q.timed_out, stream);
  const GatherBlock& block = started.block;
  GatherColumns(static_cast<const char*>(started.own),
                reinterpret_cast<const char*>(q.peer), block.out, block.rows,
                block.cols0, block.cols1, block.element_bytes, started.rank,
                stream);
}

}  // namespace gufo::distributed
