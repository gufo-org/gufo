#include "src/serving/text/tp_serve.hpp"

#include <chrono>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "src/platform/os/net.hpp"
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

}  // namespace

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
  link.transport = options.transport;
  link.rdma_device = options.rdma_device;
  link.rdma_port = options.rdma_port;
  if (options.gid_index.has_value()) {
    link.rdma_gid_index = static_cast<int>(*options.gid_index);
  }
  // The ranks pair before each loads its model, and rank 0 later waits this
  // long for rank 1's cache components: long enough for the slower host to
  // finish loading the same model.
  link.pair_timeout = std::chrono::minutes(10);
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
        TpControlChannel::Accept(listeners[0], at(0), &channel_error);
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
    pair->control = TpControlChannel::Connect(at(0), &channel_error);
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
  Logger::Info("tp",
               "event=tp_paired rank=" + std::to_string(options.rank) +
                   " transport=" +
                   (options.transport == TpTransport::kRdma ? "rdma" : "tcp"));
  return pair;
}

}  // namespace gufo::server
