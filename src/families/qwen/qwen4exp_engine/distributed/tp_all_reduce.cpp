#include "src/families/qwen/qwen4exp_engine/distributed/tp_all_reduce.hpp"

#include <utility>

#include "src/families/qwen/qwen4exp_engine/distributed/tp_exchange_kernels.hpp"

namespace gufo::models::qwen4exp::distributed {

TpAllReduce MakeTpAllReduce(std::shared_ptr<TpCommunicator> communicator) {
  TpAllReduce result;
  result.reduce = [communicator](float* data, std::size_t bytes,
                                 hipStream_t stream, std::string* error) {
    TpCommunicator::QueuedPartial queued;
    if (!communicator->QueuePartial(bytes, &queued, error)) {
      return false;
    }
    const std::size_t count = bytes / sizeof(float);
    StagePartial(data, queued.send, count, queued.arrivals, queued.ready,
                 queued.arrived, queued.value, stream);
    WaitValue(queued.arrived, queued.value, queued.wait_ticks, queued.timed_out,
              stream);
    AddPeerPartial(queued.peer, data, count, stream);
    return true;
  };
  result.status = [communicator = std::move(communicator)](std::string* error) {
    return communicator->CheckQueued(error);
  };
  return result;
}

}  // namespace gufo::models::qwen4exp::distributed
