#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_DISTRIBUTED_TP_ALL_REDUCE_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_DISTRIBUTED_TP_ALL_REDUCE_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <functional>
#include <memory>
#include <string>

#include "src/families/qwen/qwen4exp_engine/distributed/tp_communicator.hpp"

namespace gufo::models::qwen4exp::distributed {

/// The executor's TP=2 sum (rocm::Executor::Options::all_reduce and
/// reduce_status) over `communicator`'s queued exchanges: the GPU stages
/// each partial and waits for the peer's on its own stream, then adds it in
/// place, so the host queues a whole forward without waiting.
struct TpAllReduce {
  std::function<bool(float*, std::size_t, hipStream_t, std::string*)> reduce;
  std::function<bool(std::string*)> status;
};
[[nodiscard]] TpAllReduce MakeTpAllReduce(
    std::shared_ptr<TpCommunicator> communicator);

}  // namespace gufo::models::qwen4exp::distributed

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_DISTRIBUTED_TP_ALL_REDUCE_HPP_
