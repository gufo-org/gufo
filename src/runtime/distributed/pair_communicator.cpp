#include "src/runtime/distributed/pair_communicator.hpp"

#include <hip/hip_runtime.h>

#include <cstdlib>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "src/runtime/distributed/rdma_communicator.hpp"
#include "src/runtime/distributed/striped_communicator.hpp"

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
    return fail("TP runs two ranks over an RDMA communicator");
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
  // Multi-rail (env-gated): GUFO_TP_RDMA_RAILS="dev[:gid],dev[:gid],..."
  // stripes exchange n over rail n %% count (the neuhaus/gufo multi-rail
  // experiment adapted to this communicator).
  std::vector<RdmaCommunicatorConfig> rail_configs;
  if (const char* rails_env = std::getenv("GUFO_TP_RDMA_RAILS");
      rails_env != nullptr && *rails_env != '\0') {
    const std::string text(rails_env);
    std::size_t start = 0;
    while (start <= text.size()) {
      const std::size_t comma = text.find(',', start);
      const std::string item =
          text.substr(start, comma == std::string::npos ? std::string::npos
                                                        : comma - start);
      if (!item.empty()) {
        std::string rail_device = item;
        std::optional<std::uint32_t> rail_gid = pair.gid_index;
        const std::size_t colon = item.rfind(':');
        if (colon != std::string::npos) {
          rail_device = item.substr(0, colon);
          rail_gid = static_cast<std::uint32_t>(
              std::strtoul(item.c_str() + colon + 1, nullptr, 10));
        }
        rail_configs.push_back(
            RdmaCommunicatorConfig{.rank = pair.rank,
                                   .hip_device = device,
                                   .rdma_device = rail_device,
                                   .rdma_port = pair.rdma_port,
                                   .gid_index = rail_gid});
      }
      if (comma == std::string::npos)
        break;
      start = comma + 1;
    }
  }
  if (rail_configs.empty()) {
    rail_configs.push_back(
        RdmaCommunicatorConfig{.rank = pair.rank,
                               .hip_device = device,
                               .rdma_device = pair.rdma_device,
                               .rdma_port = pair.rdma_port,
                               .gid_index = pair.gid_index});
  }
  std::vector<std::shared_ptr<TpCommunicator>> rails;
  rails.reserve(rail_configs.size());
  for (std::size_t i = 0; i < rail_configs.size(); ++i) {
    auto rail = CreateRdmaCommunicator(rail_configs[i], *transport->bootstrap,
                                       &transport_error);
    if (rail == nullptr) {
      return fail("TP=2 communicator rail " + std::to_string(i) + ": " +
                  transport_error);
    }
    rails.push_back(std::move(rail));
  }
  transport->communicator = CreateStripedCommunicator(std::move(rails));
  TpCommunicator* communicator = transport->communicator.get();
  return {std::move(transport), communicator};
}

}  // namespace gufo::distributed
