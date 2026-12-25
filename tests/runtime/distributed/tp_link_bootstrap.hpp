// The bootstrap of the TP=2 test tools over the authenticated TP=2 link of
// the serving layer (#1841; TCP, tagged frames, not encrypted): rank 0
// listens on --bind, rank 1 connects to --peer, and both prove the pair's
// token read from --token-file. Linux only, like the link.

#ifndef GUFO_TESTS_FAMILIES_QWEN_QWEN4EXP_TP_LINK_BOOTSTRAP_HPP_
#define GUFO_TESTS_FAMILIES_QWEN_QWEN4EXP_TP_LINK_BOOTSTRAP_HPP_

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "src/platform/os/net.hpp"
#include "src/runtime/distributed/rdma_communicator.hpp"
#include "src/serving/text/tp_bulk.hpp"

namespace gufo::tests::qwen4exp {

namespace distributed = gufo::distributed;
namespace net = gufo::net;
namespace server = gufo::server;

inline bool SplitHostPort(const std::string& text, std::string* host,
                          std::uint16_t* port) {
  const auto colon = text.rfind(':');
  if (colon == std::string::npos) {
    return false;
  }
  *host = text.substr(0, colon);
  *port = static_cast<std::uint16_t>(std::stoul(text.substr(colon + 1)));
  return !host->empty() && *port != 0;
}

/// The bootstrap over the authenticated TP=2 link: each message is one
/// tagged bulk frame, so the queue pair and memory key descriptions come
/// only from the rank that proved the token. The link's TCP connection is
/// also the communicator's watch.
class LinkBootstrap final : public distributed::TpBootstrap {
public:
  explicit LinkBootstrap(std::shared_ptr<server::TpBulkSocket> socket)
      : socket_(std::move(socket)) {
    // Bounds every receive, as the contract asks of Exchange.
    socket_->SetReceiveTimeout(std::chrono::minutes(2));
  }
  ~LinkBootstrap() override { socket_->Shutdown(); }

  bool Exchange(std::span<const std::uint8_t> local,
                std::vector<std::uint8_t>* remote,
                std::string* error) override {
    return Send(local, error) && Receive(remote, error);
  }
  net::Socket watch() const noexcept override {
    return socket_->watch_socket();
  }

  bool Send(std::span<const std::uint8_t> message, std::string* error) {
    return socket_->SendMessage(message, error);
  }
  bool Receive(std::vector<std::uint8_t>* message, std::string* error) {
    return socket_->ReceiveMessage(message, error);
  }

  /// A barrier, so both ranks time the same window.
  bool Barrier() {
    std::vector<std::uint8_t> ignored;
    std::string error;
    const std::uint8_t byte = 1;
    return Exchange({&byte, 1}, &ignored, &error);
  }

private:
  std::shared_ptr<server::TpBulkSocket> socket_;
};

/// Pairs rank 0 (listening on `bind`, required: there is no every-interface
/// default) with rank 1 (connecting to `peer`). `token_file` holds the
/// pair's shared secret, as tp_link_bench reads it: the whole file, at least
/// GUFO_TP_MIN_TOKEN_BYTES random bytes. Prints why and returns null on
/// failure.
inline std::unique_ptr<LinkBootstrap> Pair(std::uint32_t rank,
                                           const std::string& bind,
                                           const std::string& peer,
                                           const std::string& token_file) {
  std::ifstream token(token_file, std::ios::binary);
  if (!token) {
    std::fprintf(stderr, "cannot read --token-file %s\n", token_file.c_str());
    return nullptr;
  }
  server::TpLinkOptions link;
  link.token.assign(std::istreambuf_iterator<char>(token), {});
  link.pair_timeout = std::chrono::minutes(2);
  std::string error;
  std::shared_ptr<server::TpBulkSocket> socket;
  if (rank == 0) {
    if (!SplitHostPort(bind, &link.bind_address, &link.port)) {
      std::fprintf(stderr, "--bind needs address:port\n");
      return nullptr;
    }
    std::fprintf(stderr, "rank 0 waiting on %s\n", bind.c_str());
    socket = server::TpBulkSocket::Listen(link, &error);
  } else {
    if (!SplitHostPort(peer, &link.host, &link.port)) {
      std::fprintf(stderr, "--peer needs host:port\n");
      return nullptr;
    }
    socket = server::TpBulkSocket::Connect(link, &error);
  }
  if (!socket) {
    std::fprintf(stderr, "pairing failed: %s\n", error.c_str());
    return nullptr;
  }
  return std::make_unique<LinkBootstrap>(std::move(socket));
}

}  // namespace gufo::tests::qwen4exp

#endif  // GUFO_TESTS_FAMILIES_QWEN_QWEN4EXP_TP_LINK_BOOTSTRAP_HPP_
