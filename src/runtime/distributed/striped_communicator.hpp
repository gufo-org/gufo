#ifndef GUFO_RUNTIME_DISTRIBUTED_STRIPED_COMMUNICATOR_HPP_
#define GUFO_RUNTIME_DISTRIBUTED_STRIPED_COMMUNICATOR_HPP_

#include <memory>
#include <vector>

#include "src/runtime/distributed/tp_communicator.hpp"

namespace gufo::distributed {

/// Stripes exchanges over several RDMA communicators (rails): exchange n goes
/// to rail n % rails.size(). Both ranks walk the same call sequence, so they
/// pick the same rail for every exchange. Each rail runs its own ordered
/// exchange sequence, so the ordinals stay in step too. One rail returns that
/// communicator unchanged.
[[nodiscard]] std::shared_ptr<TpCommunicator> CreateStripedCommunicator(
    std::vector<std::shared_ptr<TpCommunicator>> rails);

}  // namespace gufo::distributed

#endif  // GUFO_RUNTIME_DISTRIBUTED_STRIPED_COMMUNICATOR_HPP_
