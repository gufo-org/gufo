#include "src/runtime/distributed/rdma_communicator.hpp"

namespace gufo::distributed {

// The HIP SDK on Windows exports no DMA-BUF handles and the platform has no
// verbs provider, so TP=2 has no communicator here.
std::shared_ptr<TpCommunicator> CreateRdmaCommunicator(
    const RdmaCommunicatorConfig&, TpBootstrap&, std::string* error) {
  if (error)
    *error = "TP=2 is not supported on this platform";
  return nullptr;
}

}  // namespace gufo::distributed
