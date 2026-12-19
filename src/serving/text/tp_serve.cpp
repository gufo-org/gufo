#include "src/serving/text/tp_serve.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "src/platform/os/net.hpp"
#include "src/platform/os/rdma.hpp"
#include "src/runtime/logging/logging.hpp"

namespace gufo::server {
namespace {

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

/// Each runner bootstrap message is one tagged bulk frame on its own
/// connection, so the transport's queue pair and memory key descriptions come
/// only from the rank that proved the token. The connection is also the
/// transport's watch: it closes when the peer's process ends.
class LinkBootstrap final : public ext::experimental::TpBootstrap {
public:
  explicit LinkBootstrap(TpPairing pairing) : pairing_(std::move(pairing)) {
    // Bounds every receive, as the transport asks of Exchange. The peer
    // answers each round as soon as it reaches it; both ranks set their
    // transport up before loading weights.
    pairing_.link->SetReceiveTimeout(std::chrono::minutes(2));
  }
  ~LinkBootstrap() override { pairing_.link->Shutdown(); }

  bool Exchange(std::span<const std::uint8_t> local,
                std::vector<std::uint8_t>* remote,
                std::string* error) override {
    return Send(local, error) && Receive(remote, error);
  }
  std::intptr_t watch_handle() const noexcept override {
    const auto socket = pairing_.link->watch_socket();
    return socket == net::kInvalidSocket ? -1
                                         : static_cast<std::intptr_t>(socket);
  }

private:
  /// TpBulkKind::kHello: this connection carries nothing else.
  static constexpr std::uint32_t kMessageKind = 1;

  bool Send(std::span<const std::uint8_t> message, std::string* error) {
    TpFramer framer(*pairing_.link, pairing_.session);
    GufoTpBulkHeader header{};
    header.kind = kMessageKind;
    header.bytes = message.size();
    return framer.Send(
        [&](GufoTpSink frame, GufoTpSink sink) {
          return gufo_tp_seal_bulk(pairing_.session.sealer(), &header,
                                   message.data(), message.size(), frame, sink);
        },
        error);
  }
  bool Receive(std::vector<std::uint8_t>* message, std::string* error) {
    TpFramer framer(*pairing_.link, pairing_.session);
    std::uint64_t sequence = 0;
    std::vector<std::uint8_t> body;
    if (!framer.Receive(GUFO_TP_FRAME_BULK, &sequence, &body, error)) {
      return false;
    }
    message->clear();
    GufoTpBulkHeader header{};
    std::string text;
    const auto status = gufo_tp_open_bulk(
        pairing_.session.opener(), body.data(), body.size(), &header,
        GufoTpSink{message, &Append}, TpErrorSink(&text));
    if (status != GUFO_TP_OK) {
      SetError(error, TpStatusText(status, text));
      return false;
    }
    if (header.kind != kMessageKind) {
      SetError(error, "unexpected TP bootstrap frame");
      return false;
    }
    return true;
  }
  static int Append(void* context, const std::uint8_t* data,
                    std::size_t bytes) {
    auto* out = static_cast<std::vector<std::uint8_t>*>(context);
    out->insert(out->end(), data, data + bytes);
    return 0;
  }

  TpPairing pairing_;
};

/// TpBulkKind::kHello: the transport offer and decision travel as bulk hello
/// frames over the control connection before it moves to its transport.
constexpr std::uint32_t kOfferKind = 1;

// Verbs device names and node descriptions are at most 64 bytes with their
// terminator (IB_DEVICE_NAME_MAX, IB_DEVICE_NODE_DESC_MAX).
constexpr std::size_t kNameBytes = 64;
constexpr std::size_t kMaxDevices = 16;
constexpr std::size_t kMessageBytes = 512;
constexpr std::uint32_t kOfferMagic = 0x4f505447U;     // "GTPO"
constexpr std::uint32_t kDecisionMagic = 0x44505447U;  // "GTPD"

// 0: no --tp-transport; otherwise the TpTransport plus one.
std::uint32_t TransportCode(std::optional<TpTransport> transport) {
  return transport.has_value() ? static_cast<std::uint32_t>(*transport) + 1 : 0;
}
bool ReadTransportCode(std::uint32_t code,
                       std::optional<TpTransport>* transport) {
  if (code > 2) {
    return false;
  }
  *transport = code == 0 ? std::nullopt
                         : std::optional(static_cast<TpTransport>(code - 1));
  return true;
}

const char* TransportName(TpTransport transport) {
  return transport == TpTransport::kRdma ? "rdma" : "tcp";
}

template<std::size_t N>
void CopyName(char (&field)[N], const std::string& text) {
  const std::size_t bytes = std::min(text.size(), N - 1);
  std::memcpy(field, text.data(), bytes);
  field[bytes] = '\0';
}

template<std::size_t N>
std::string ReadName(const char (&field)[N]) {
  return std::string(field, strnlen(field, N));
}

struct OfferDevice {
  char name[kNameBytes]{};
  char node_desc[kNameBytes]{};
  std::uint32_t active{0};
  std::uint32_t reserved{0};
};

/// Rank 1's TpTransportOffer as it crosses the control connection.
struct OfferMessage {
  std::uint32_t magic{kOfferMagic};
  std::uint32_t transport{0};
  std::uint32_t count{0};
  std::uint32_t reserved{0};
  char rdma_device[kNameBytes]{};
  char devices_error[kMessageBytes]{};
  OfferDevice devices[kMaxDevices]{};
};

/// Rank 0's TpTransportDecision as it crosses the control connection.
struct DecisionMessage {
  std::uint32_t magic{kDecisionMagic};
  /// 0: paired; 1: `error` says why the pair cannot start.
  std::uint32_t failed{0};
  std::uint32_t transport{0};
  std::uint32_t by_cable{0};
  char rdma_device[2][kNameBytes]{};
  char text[kMessageBytes]{};
};

bool SendMessage(TpLink& link, TpSession& session,
                 std::span<const std::uint8_t> message, std::string* error) {
  TpFramer framer(link, session);
  GufoTpBulkHeader header{};
  header.kind = kOfferKind;
  header.bytes = message.size();
  return framer.Send(
      [&](GufoTpSink frame, GufoTpSink sink) {
        return gufo_tp_seal_bulk(session.sealer(), &header, message.data(),
                                 message.size(), frame, sink);
      },
      error);
}

int AppendBytes(void* context, const std::uint8_t* data, std::size_t bytes) {
  auto* out = static_cast<std::vector<std::uint8_t>*>(context);
  out->insert(out->end(), data, data + bytes);
  return 0;
}

template<typename Message>
bool ReceiveMessage(TpLink& link, TpSession& session, std::uint32_t magic,
                    Message* message, std::string* error) {
  TpFramer framer(link, session);
  std::uint64_t sequence = 0;
  std::vector<std::uint8_t> body, payload;
  if (!framer.Receive(GUFO_TP_FRAME_BULK, &sequence, &body, error)) {
    return false;
  }
  GufoTpBulkHeader header{};
  std::string text;
  const auto status =
      gufo_tp_open_bulk(session.opener(), body.data(), body.size(), &header,
                        GufoTpSink{&payload, &AppendBytes}, TpErrorSink(&text));
  if (status != GUFO_TP_OK) {
    SetError(error, TpStatusText(status, text));
    return false;
  }
  if (header.kind != kOfferKind || payload.size() != sizeof(Message)) {
    SetError(error, "unexpected TP transport frame");
    return false;
  }
  std::memcpy(message, payload.data(), sizeof(Message));
  if (message->magic != magic) {
    SetError(error, "unexpected TP transport frame");
    return false;
  }
  return true;
}

/// This rank's offer: its options and the verbs devices that have its port.
TpTransportOffer LocalOffer(const TpServeOptions& options) {
  TpTransportOffer offer{.transport = options.transport,
                         .rdma_device = options.rdma_device};
  // --tp-transport tcp needs no device; skip opening every verbs device.
  if (options.transport == TpTransport::kTcp) {
    return offer;
  }
  std::vector<platform::rdma::DeviceInfo> listed;
  if (!platform::rdma::ListDevices(&listed, &offer.devices_error)) {
    return offer;
  }
  for (const auto& device : listed) {
    const auto port = std::find_if(device.ports.begin(), device.ports.end(),
                                   [&](const platform::rdma::PortInfo& info) {
                                     return info.number == options.rdma_port;
                                   });
    if (!device.error.empty() || port == device.ports.end() ||
        device.name.size() >= kNameBytes ||
        offer.devices.size() == kMaxDevices) {
      continue;
    }
    offer.devices.push_back(
        {.name = device.name,
         .node_desc = device.node_desc.substr(
             0, std::min(device.node_desc.size(), kNameBytes - 1)),
         .active = port->active});
  }
  return offer;
}

OfferMessage EncodeOffer(const TpTransportOffer& offer) {
  OfferMessage message{.transport = TransportCode(offer.transport),
                       .count = static_cast<std::uint32_t>(
                           std::min(offer.devices.size(), kMaxDevices))};
  CopyName(message.rdma_device, offer.rdma_device);
  CopyName(message.devices_error, offer.devices_error);
  for (std::uint32_t at = 0; at < message.count; ++at) {
    CopyName(message.devices[at].name, offer.devices[at].name);
    CopyName(message.devices[at].node_desc, offer.devices[at].node_desc);
    message.devices[at].active = offer.devices[at].active ? 1U : 0U;
  }
  return message;
}

bool DecodeOffer(const OfferMessage& message, TpTransportOffer* offer,
                 std::string* error) {
  if (!ReadTransportCode(message.transport, &offer->transport) ||
      message.count > kMaxDevices) {
    SetError(error, "TP rank 1 sent an invalid transport offer");
    return false;
  }
  offer->rdma_device = ReadName(message.rdma_device);
  offer->devices_error = ReadName(message.devices_error);
  for (std::uint32_t at = 0; at < message.count; ++at) {
    offer->devices.push_back(
        {.name = ReadName(message.devices[at].name),
         .node_desc = ReadName(message.devices[at].node_desc),
         .active = message.devices[at].active != 0});
  }
  return true;
}

/// Rank 0 receives rank 1's offer, decides and announces; rank 1 sends its
/// offer and follows. Each sets `link` to the decided transport and its own
/// device.
bool SettleTransport(std::uint32_t rank, const TpServeOptions& options,
                     TpLink& proven, TpSession& session, TpLinkOptions& link,
                     TpTransportDecision* decision, std::string* error) {
  const TpTransportOffer mine = LocalOffer(options);
  if (rank == 0) {
    OfferMessage received;
    TpTransportOffer theirs;
    if (!ReceiveMessage(proven, session, kOfferMagic, &received, error) ||
        !DecodeOffer(received, &theirs, error)) {
      return false;
    }
    *decision = DecideTpTransport(mine, theirs);
    DecisionMessage message{
        .failed = decision->error.empty() ? 0U : 1U,
        .transport = TransportCode(decision->transport),
        .by_cable = decision->by_cable ? 1U : 0U,
    };
    CopyName(message.rdma_device[0], decision->rdma_device[0]);
    CopyName(message.rdma_device[1], decision->rdma_device[1]);
    CopyName(message.text,
             decision->error.empty() ? decision->reason : decision->error);
    if (!SendMessage(
            proven, session,
            {reinterpret_cast<const std::uint8_t*>(&message), sizeof(message)},
            error)) {
      return false;
    }
  } else {
    const OfferMessage offer = EncodeOffer(mine);
    DecisionMessage message;
    if (!SendMessage(
            proven, session,
            {reinterpret_cast<const std::uint8_t*>(&offer), sizeof(offer)},
            error) ||
        !ReceiveMessage(proven, session, kDecisionMagic, &message, error)) {
      return false;
    }
    std::optional<TpTransport> transport;
    if (message.failed > 1 ||
        !ReadTransportCode(message.transport, &transport) ||
        !transport.has_value()) {
      SetError(error, "TP rank 0 sent an invalid transport decision");
      return false;
    }
    decision->transport = *transport;
    decision->rdma_device = {ReadName(message.rdma_device[0]),
                             ReadName(message.rdma_device[1])};
    decision->by_cable = message.by_cable != 0;
    (message.failed != 0 ? decision->error : decision->reason) =
        ReadName(message.text);
    // Rank 0 already refused a conflicting --tp-transport; this rank checks
    // the answer against its own all the same.
    if (decision->error.empty() && options.transport.has_value() &&
        *options.transport != decision->transport) {
      decision->error = std::string("TP rank 0 chose --tp-transport ") +
                        TransportName(decision->transport) +
                        ", this rank was given " +
                        TransportName(*options.transport);
    }
  }
  if (!decision->error.empty()) {
    SetError(error, decision->error);
    return false;
  }
  link.transport = decision->transport;
  if (decision->transport == TpTransport::kRdma) {
    link.rdma_device = decision->rdma_device[rank];
  }
  return true;
}

}  // namespace

TpTransportDecision DecideTpTransport(const TpTransportOffer& rank0,
                                      const TpTransportOffer& rank1) {
  TpTransportDecision decision;
  if (rank0.transport.has_value() && rank1.transport.has_value() &&
      *rank0.transport != *rank1.transport) {
    decision.error = std::string("TP rank 0 was given --tp-transport ") +
                     TransportName(*rank0.transport) + ", rank 1 " +
                     TransportName(*rank1.transport) +
                     ": give both ranks the same one, or leave it out";
    return decision;
  }
  const auto requested =
      rank0.transport.has_value() ? rank0.transport : rank1.transport;
  if (requested == TpTransport::kTcp) {
    decision.reason = "--tp-transport tcp";
    return decision;
  }
  std::string why;
  const auto choice = distributed::SelectRdmaDevices(
      rank0.devices, rank1.devices, {rank0.rdma_device, rank1.rdma_device},
      &why);
  if (choice.has_value()) {
    decision.transport = TpTransport::kRdma;
    decision.rdma_device = choice->device;
    decision.by_cable = choice->by_cable;
    return decision;
  }
  for (const auto* offer : {&rank0, &rank1}) {
    if (!offer->devices_error.empty()) {
      why += std::string(why.empty() ? "" : "; ") + "rank " +
             (offer == &rank0 ? "0" : "1") +
             " lists no RDMA devices: " + offer->devices_error;
    }
  }
  if (requested == TpTransport::kRdma) {
    decision.error = "--tp-transport rdma found no RDMA device pair: " + why;
    return decision;
  }
  decision.reason = "no RDMA device pair: " + why;
  return decision;
}

bool SplitTpAddress(const std::string& text, std::string* host,
                    std::uint16_t* port) {
  const auto colon = text.rfind(':');
  if (colon == std::string::npos || colon + 1 == text.size()) {
    return false;
  }
  std::string name = text.substr(0, colon);
  if (name.size() >= 2 && name.front() == '[' && name.back() == ']') {
    name = name.substr(1, name.size() - 2);
  }
  std::uint32_t value = 0;
  for (std::size_t at = colon + 1; at < text.size(); ++at) {
    const char digit = text[at];
    if (digit < '0' || digit > '9') {
      return false;
    }
    value = value * 10 + static_cast<std::uint32_t>(digit - '0');
    if (value > 65535) {
      return false;
    }
  }
  if (name.empty() || value == 0) {
    return false;
  }
  *host = std::move(name);
  *port = static_cast<std::uint16_t>(value);
  return true;
}

std::unique_ptr<TpServePair> PairTpRanks(const TpServeOptions& options,
                                         std::string* error) {
  if (options.rank >= options.world_size) {
    SetError(error, "--tp-rank must be below --tp-world-size");
    return nullptr;
  }
  auto pair = std::make_unique<TpServePair>();
  pair->world_size = options.world_size;
  pair->rank = options.rank;
  TpLinkOptions& link = pair->link;
  link.token = options.token;
  // TCP until rank 0 decides over the proven control connection.
  link.transport = TpTransport::kTcp;
  link.rdma_device = options.rdma_device;
  link.rdma_port = options.rdma_port;
  if (options.gid_index.has_value()) {
    link.rdma_gid_index = static_cast<int>(*options.gid_index);
  }
  link.pair_timeout = kTpPairTimeout;
  link.load_timeout = kTpLoadTimeout;
  std::uint16_t port = 0;
  const auto& address = options.rank == 0 ? options.bind : options.peer;
  if (!SplitTpAddress(address,
                      options.rank == 0 ? &link.bind_address : &link.host,
                      &port) ||
      port > 65533) {
    SetError(error, options.rank == 0
                        ? "--tp-bind needs ADDR:PORT, with PORT below 65534"
                        : "--tp-peer needs HOST:PORT, with PORT below 65534");
    return nullptr;
  }
  const auto at = [&](std::uint16_t offset) {
    auto channel = link;
    channel.port = static_cast<std::uint16_t>(port + offset);
    return channel;
  };
  // The control connection settles the transport for all three: it takes
  // the decision itself, and `link` carries it to the other two.
  TpTransportDecision decision;
  auto control = at(0);
  control.settle = [&](TpLink& proven, TpSession& session,
                       TpLinkOptions& settled, std::string* settle_error) {
    if (!SettleTransport(options.rank, options, proven, session, settled,
                         &decision, settle_error)) {
      return false;
    }
    link.transport = settled.transport;
    link.rdma_device = settled.rdma_device;
    return true;
  };
  TpPairing bootstrap;
  std::string channel_error;
  if (options.rank == 0) {
    // Listen on all three ports before accepting, so rank 1 never finds one
    // closed and backs off.
    net::Socket listeners[3];
    for (std::uint16_t i = 0; i < 3; ++i) {
      listeners[i] = TpBind(at(i), &channel_error);
      if (listeners[i] == net::kInvalidSocket) {
        for (std::uint16_t j = 0; j < i; ++j) {
          net::CloseSocket(listeners[j]);
        }
        SetError(error, "TP listen on port " + std::to_string(port + i) +
                            " failed: " + channel_error);
        return nullptr;
      }
    }
    Logger::Info("tp", "event=tp_pair_waiting bind=" + options.bind);
    pair->control =
        TpControlChannel::Accept(listeners[0], control, &channel_error);
    if (pair->control == nullptr) {
      net::CloseSocket(listeners[1]);
      net::CloseSocket(listeners[2]);
      SetError(error, "TP control channel: " + channel_error);
      return nullptr;
    }
    pair->bulk = TpBulkSocket::Accept(listeners[1], at(1), &channel_error);
    if (pair->bulk == nullptr) {
      net::CloseSocket(listeners[2]);
      SetError(error, "TP bulk connection: " + channel_error);
      return nullptr;
    }
    if (!TpAccept(GUFO_TP_CHANNEL_BULK, listeners[2], at(2), &bootstrap,
                  &channel_error)) {
      SetError(error, "TP transport bootstrap: " + channel_error);
      return nullptr;
    }
  } else {
    pair->control = TpControlChannel::Connect(control, &channel_error);
    if (pair->control == nullptr) {
      SetError(error, "TP control channel: " + channel_error);
      return nullptr;
    }
    pair->bulk = TpBulkSocket::Connect(at(1), &channel_error);
    if (pair->bulk == nullptr) {
      SetError(error, "TP bulk connection: " + channel_error);
      return nullptr;
    }
    if (!TpConnect(GUFO_TP_CHANNEL_BULK, at(2), &bootstrap, &channel_error)) {
      SetError(error, "TP transport bootstrap: " + channel_error);
      return nullptr;
    }
  }
  pair->runner = {
      .rank = options.rank,
      .world_size = options.world_size,
      .rdma_device = options.rdma_device,
      .rdma_port = options.rdma_port,
      .gid_index = options.gid_index,
      .bootstrap = std::make_shared<LinkBootstrap>(std::move(bootstrap)),
  };
  std::string paired = "event=tp_paired rank=" + std::to_string(options.rank) +
                       " transport=" + TransportName(decision.transport);
  if (decision.transport == TpTransport::kRdma) {
    paired += " device=" + decision.rdma_device[options.rank] +
              " peer_device=" + decision.rdma_device[1 - options.rank] +
              " by_cable=" + (decision.by_cable ? "1" : "0");
  } else {
    paired += " reason=\"" + decision.reason + "\"";
  }
  Logger::Info("tp", paired);
  return pair;
}

}  // namespace gufo::server
