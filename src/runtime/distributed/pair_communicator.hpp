#ifndef GUFO_RUNTIME_DISTRIBUTED_PAIR_COMMUNICATOR_HPP_
#define GUFO_RUNTIME_DISTRIBUTED_PAIR_COMMUNICATOR_HPP_

#include <memory>
#include <string>

#include "src/ext/text_tp.hpp"
#include "src/runtime/distributed/tp_communicator.hpp"

namespace gufo::distributed {

/// The RDMA communicator of a TP2 rank that serving paired as `pair`, on the
/// current HIP device: it sets up over the pair's bootstrap with the pair's
/// transport settings. The returned pointer owns the bootstrap too, which
/// the communicator watches and which outlives it. Null with `*error` when
/// the pair is not two ranks with an RDMA device, or the transport fails.
[[nodiscard]] std::shared_ptr<TpCommunicator> CreatePairCommunicator(
    const ext::experimental::TpPair& pair, std::string* error);

}  // namespace gufo::distributed

#endif  // GUFO_RUNTIME_DISTRIBUTED_PAIR_COMMUNICATOR_HPP_
