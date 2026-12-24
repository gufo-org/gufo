#include "src/runtime/distributed/pair_communicator.hpp"

#include <hip/hip_runtime.h>

#include <span>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include "src/runtime/distributed/ipc_communicator.hpp"
#endif
#include "src/runtime/distributed/rdma_communicator.hpp"

namespace gufo::distributed {
namespace {

/// The serving layer's bootstrap as the communicator's.
class PairBootstrap final : public TpBootstrap {
public:
  explicit PairBootstrap(std::shared_ptr<ext::experimental::TpBootstrap> pair)
      : pair_(std::move(pair)) {}
  bool Exchange(std::span<const std::uint8_t> local,
                std::vector<std::uint8_t>* remote,
                std::string* error) override {
    return pair_->Exchange(local, remote, error);
  }
  net::Socket watch() const noexcept override {
    const auto handle = pair_->watch_handle();
    return handle < 0 ? net::kInvalidSocket : static_cast<net::Socket>(handle);
  }

private:
  std::shared_ptr<ext::experimental::TpBootstrap> pair_;
};

}  // namespace

std::shared_ptr<TpCommunicator> CreatePairCommunicator(
    const ext::experimental::TpPair& pair, std::string* error) {
  const auto fail = [&](std::string message) {
    if (error != nullptr) {
      *error = std::move(message);
    }
    return nullptr;
  };
  if (pair.world_size != 2 || pair.rank > 1 || pair.bootstrap == nullptr) {
    return fail("TP runs two ranks over an RDMA or HIP IPC communicator");
  }
  int device = 0;
  if (hipGetDevice(&device) != hipSuccess) {
    return fail("TP=2: no current HIP device");
  }
  // The communicator watches the bootstrap's connection, which must outlive
  // it: the pointer returned owns both, the communicator going first.
  struct Transport {
    std::shared_ptr<PairBootstrap> bootstrap;
    std::shared_ptr<TpCommunicator> communicator;
    ~Transport() { communicator.reset(); }
  };
  auto transport = std::make_shared<Transport>();
  transport->bootstrap = std::make_shared<PairBootstrap>(pair.bootstrap);
  std::string transport_error;
#if !defined(_WIN32)
  if (pair.use_ipc) {
    transport->communicator =
        CreateIpcCommunicator({.rank = pair.rank, .hip_device = device},
                              *transport->bootstrap, &transport_error);
  } else
#endif
  {
    transport->communicator =
        CreateRdmaCommunicator({.rank = pair.rank,
                                .hip_device = device,
                                .rdma_device = pair.rdma_device,
                                .rdma_port = pair.rdma_port,
                                .gid_index = pair.gid_index},
                               *transport->bootstrap, &transport_error);
  }
  if (transport->communicator == nullptr) {
    return fail("TP=2 communicator: " + transport_error);
  }
  TpCommunicator* communicator = transport->communicator.get();
  return {std::move(transport), communicator};
}

}  // namespace gufo::distributed
