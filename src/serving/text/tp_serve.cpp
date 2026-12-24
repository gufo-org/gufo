#include "src/serving/text/tp_serve.hpp"

#include <gufo/tp_pair.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "src/platform/os/net.hpp"
#include "src/platform/os/rdma.hpp"

namespace gufo::server {
namespace {

/// The longest verbs device name with its terminator (IB_DEVICE_NAME_MAX).
constexpr std::size_t kNameBytes = 64;

GufoTpText Lend(const std::string& text) noexcept {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}
// A temporary would be gone before Rust reads it.
GufoTpText Lend(std::string&& text) = delete;

std::string String(GufoTpText text) {
  return text.len == 0
             ? std::string()
             : std::string(reinterpret_cast<const char*>(text.data), text.len);
}

void Tell(GufoTpSink sink, const std::string& text) noexcept {
  const auto view = Lend(text);
  (void)sink.write(sink.context, view.data, view.len);
}

/// Each runner bootstrap message is one tagged frame on its own connection,
/// so the transport's queue pair and memory key descriptions come only from
/// the rank that proved the token. The connection is also the transport's
/// watch: it closes when the peer's process ends.
class LinkBootstrap final : public ext::experimental::TpBootstrap {
public:
  explicit LinkBootstrap(TpBulkSocket::Handle handle)
      : socket_(std::move(handle)) {
    // Bounds every receive, as the transport asks of Exchange. The peer
    // answers each round as soon as it reaches it; both ranks set their
    // transport up before loading weights.
    socket_.SetReceiveTimeout(std::chrono::minutes(2));
  }
  ~LinkBootstrap() override { socket_.Shutdown(); }

  bool Exchange(std::span<const std::uint8_t> local,
                std::vector<std::uint8_t>* remote,
                std::string* error) override {
    return socket_.SendMessage(local, error) &&
           socket_.ReceiveMessage(remote, error);
  }
  std::intptr_t watch_handle() const noexcept override {
    const auto socket = socket_.watch_socket();
    return socket == net::kInvalidSocket ? -1
                                         : static_cast<std::intptr_t>(socket);
  }

private:
  TpBulkSocket socket_;
};

/// 0: no --tp-transport.
std::uint8_t TransportCode(std::optional<TpTransport> transport) noexcept {
  if (!transport.has_value()) {
    return 0;
  }
  return *transport == TpTransport::kRdma ? GUFO_TP_TRANSPORT_RDMA
                                          : GUFO_TP_TRANSPORT_TCP;
}

/// The devices of an offer from Rust.
std::vector<distributed::RdmaDeviceEntry> Entries(const GufoTpOffer& offer) {
  std::vector<distributed::RdmaDeviceEntry> entries;
  entries.reserve(offer.device_count);
  for (const auto& device : std::span(offer.devices, offer.device_count)) {
    entries.push_back({.name = String(device.name),
                       .node_desc = String(device.node_desc),
                       .active = device.active != 0});
  }
  return entries;
}

/// The C view of an offer, which it borrows.
struct OfferView {
  explicit OfferView(const TpTransportOffer& offer) {
    devices.reserve(offer.devices.size());
    for (const auto& device : offer.devices) {
      devices.push_back(
          {.name = Lend(device.name),
           .node_desc = Lend(device.node_desc),
           .active = device.active ? std::uint8_t{1} : std::uint8_t{0}});
    }
    view = {.rdma_device = Lend(offer.rdma_device),
            .devices_error = Lend(offer.devices_error),
            .devices = devices.data(),
            .device_count = devices.size(),
            .transport = TransportCode(offer.transport)};
  }
  OfferView(const OfferView&) = delete;
  OfferView& operator=(const OfferView&) = delete;

  std::vector<GufoTpDevice> devices;
  GufoTpOffer view{};
};

/// SelectRdmaDevices for Rust. An exception, which only an allocation raises
/// here, means no device pair.
int SelectDevices(const GufoTpOffer* rank0, const GufoTpOffer* rank1,
                  GufoTpSink device0, GufoTpSink device1,
                  std::uint8_t* by_cable, GufoTpSink why) noexcept {
  try {
    std::string reason;
    const auto choice = distributed::SelectRdmaDevices(
        Entries(*rank0), Entries(*rank1),
        {String(rank0->rdma_device), String(rank1->rdma_device)}, &reason);
    if (!choice.has_value()) {
      Tell(why, reason);
      return 0;
    }
    Tell(device0, choice->device[0]);
    Tell(device1, choice->device[1]);
    *by_cable = choice->by_cable ? 1 : 0;
    return 1;
  } catch (...) {
    return 0;
  }
}

/// Copies a decision from Rust into the TpTransportDecision `context`.
int AcceptDecision(void* context, const GufoTpDecision* value) noexcept {
  try {
    auto& decision = *static_cast<TpTransportDecision*>(context);
    decision = {.transport = value->transport == GUFO_TP_TRANSPORT_RDMA
                                 ? TpTransport::kRdma
                                 : TpTransport::kTcp,
                .rdma_device = {String(value->rdma_device0),
                                String(value->rdma_device1)},
                .by_cable = value->by_cable != 0,
                .reason = {},
                .error = {}};
    (value->failed != 0 ? decision.error : decision.reason) =
        String(value->text);
    return 0;
  } catch (...) {
    return 1;
  }
}

/// This rank's verbs devices that have the TP port of the TpLinkOptions
/// `context`.
void ListDevices(void* context, GufoTpOfferSink accept) noexcept {
  try {
    const auto& options = *static_cast<const TpLinkOptions*>(context);
    TpTransportOffer offer;
    std::vector<platform::rdma::DeviceInfo> listed;
    if (platform::rdma::ListDevices(&listed, &offer.devices_error)) {
      for (const auto& device : listed) {
        const auto port =
            std::find_if(device.ports.begin(), device.ports.end(),
                         [&](const platform::rdma::PortInfo& info) {
                           return info.number == options.rdma_port;
                         });
        // A name that its field in the offer would cut names no device.
        if (device.error.empty() && port != device.ports.end() &&
            device.name.size() < kNameBytes) {
          offer.devices.push_back({.name = device.name,
                                   .node_desc = device.node_desc,
                                   .active = port->active});
        }
      }
    }
    const OfferView described(offer);
    (void)accept.accept(accept.context, &described.view);
  } catch (...) {
    // Without memory for the list, this rank offers no devices.
  }
}

}  // namespace

TpTransportDecision DecideTpTransport(const TpTransportOffer& rank0,
                                      const TpTransportOffer& rank1) {
  const OfferView zero(rank0), one(rank1);
  TpTransportDecision decision;
  if (gufo_tp_decide(&zero.view, &one.view, &SelectDevices,
                     {&decision, &AcceptDecision}) == 0) {
    throw std::bad_alloc();
  }
  return decision;
}

bool SplitTpAddress(const std::string& text, std::string* host,
                    std::uint16_t* port) {
  GufoTpText name{};
  if (gufo_tp_split_address(Lend(text), &name, port) == 0) {
    return false;
  }
  *host = String(name);
  return true;
}

std::unique_ptr<TpServePair> PairTpRanks(const TpServeOptions& options,
                                         std::string* error) {
  auto pair = std::make_unique<TpServePair>();
  pair->world_size = options.world_size;
  pair->rank = options.rank;
  TpLinkOptions& link = pair->link;
  link.token = options.token;
  link.rdma_device = options.rdma_device;
  link.rdma_port = options.rdma_port;
  if (options.gid_index.has_value()) {
    link.rdma_gid_index = static_cast<int>(*options.gid_index);
  }
  link.pair_timeout = kTpPairTimeout;
  link.load_timeout = kTpLoadTimeout;
  const GufoTpRankOptions described{
      .bind = Lend(options.bind),
      .peer = Lend(options.peer),
      .token = Lend(options.token),
      .rdma_device = Lend(options.rdma_device),
      .pair_timeout = link.pair_timeout.count(),
      .proof_timeout = link.proof_timeout.count(),
      .send_timeout = link.send_timeout.count(),
      .rank = options.rank,
      .world_size = options.world_size,
      .transport = TransportCode(options.transport),
  };
  const GufoTpDevices devices{.hooks = TpRdmaHooks(&link),
                              .list = &ListDevices,
                              .select = &SelectDevices};
  TpTransportDecision decision;
  GufoTpRanks ranks{};
  if (!TpSucceeds(error, [&](GufoTpSink sink) {
        return gufo_tp_pair_ranks(TpNet(), &described, devices, &ranks,
                                  {&decision, &AcceptDecision}, sink);
      })) {
    return nullptr;
  }
  TpControlChannel::Handle control(ranks.control);
  TpBulkSocket::Handle bulk(ranks.bulk);
  TpBulkSocket::Handle bootstrap(ranks.bootstrap);
  link.transport = decision.transport;
  std::uint16_t port = 0;
  (void)SplitTpAddress(options.rank == 0 ? options.bind : options.peer,
                       options.rank == 0 ? &link.bind_address : &link.host,
                       &port);
  pair->control = std::make_shared<TpControlChannel>(options.rank, ranks.port,
                                                     std::move(control));
  pair->bulk = std::make_shared<TpBulkSocket>(std::move(bulk));
  pair->runner = {
      .rank = options.rank,
      .world_size = options.world_size,
      .use_ipc = options.ipc_tensors,
      .rdma_device = options.rdma_device,
      .rdma_port = options.rdma_port,
      .gid_index = options.gid_index,
      .bootstrap = std::make_shared<LinkBootstrap>(std::move(bootstrap)),
  };
  return pair;
}

}  // namespace gufo::server
