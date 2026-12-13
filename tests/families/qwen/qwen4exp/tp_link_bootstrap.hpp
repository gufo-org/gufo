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

#include "src/families/qwen/qwen4exp_engine/distributed/rdma_communicator.hpp"
#include "src/platform/os/net.hpp"
#include "src/serving/text/tp_link.hpp"

namespace gufo::tests::qwen4exp {

namespace distributed = gufo::models::qwen4exp::distributed;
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
  explicit LinkBootstrap(server::TpPairing pairing)
      : pairing_(std::move(pairing)) {
    // Bounds every receive, as the contract asks of Exchange.
    pairing_.link->SetReceiveTimeout(std::chrono::minutes(2));
  }
  ~LinkBootstrap() override { pairing_.link->Shutdown(); }

  bool Exchange(std::span<const std::uint8_t> local,
                std::vector<std::uint8_t>* remote,
                std::string* error) override {
    return Send(local, error) && Receive(remote, error);
  }
  net::Socket watch() const noexcept override {
    return pairing_.link->watch_socket();
  }

  bool Send(std::span<const std::uint8_t> message, std::string* error) {
    server::TpFramer framer(*pairing_.link, pairing_.session);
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
    server::TpFramer framer(*pairing_.link, pairing_.session);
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
        GufoTpSink{message, &Append}, server::TpErrorSink(&text));
    if (status != GUFO_TP_OK) {
      *error = server::TpStatusText(status, text);
      return false;
    }
    if (header.kind != kMessageKind) {
      *error = "unexpected bootstrap frame";
      return false;
    }
    return true;
  }

  /// A barrier, so both ranks time the same window.
  bool Barrier() {
    std::vector<std::uint8_t> ignored;
    std::string error;
    const std::uint8_t byte = 1;
    return Exchange({&byte, 1}, &ignored, &error);
  }

private:
  /// TpBulkKind::kHello: the tools' link carries nothing else.
  static constexpr std::uint32_t kMessageKind = 1;

  static int Append(void* context, const std::uint8_t* data,
                    std::size_t bytes) {
    auto* out = static_cast<std::vector<std::uint8_t>*>(context);
    out->insert(out->end(), data, data + bytes);
    return 0;
  }

  server::TpPairing pairing_;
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
  server::TpPairing pairing;
  bool paired = false;
  if (rank == 0) {
    if (!SplitHostPort(bind, &link.bind_address, &link.port)) {
      std::fprintf(stderr, "--bind needs address:port\n");
      return nullptr;
    }
    std::fprintf(stderr, "rank 0 waiting on %s\n", bind.c_str());
    paired = server::TpListen(GUFO_TP_CHANNEL_BULK, link, &pairing, &error);
  } else {
    if (!SplitHostPort(peer, &link.host, &link.port)) {
      std::fprintf(stderr, "--peer needs host:port\n");
      return nullptr;
    }
    paired = server::TpConnect(GUFO_TP_CHANNEL_BULK, link, &pairing, &error);
  }
  if (!paired) {
    std::fprintf(stderr, "pairing failed: %s\n", error.c_str());
    return nullptr;
  }
  return std::make_unique<LinkBootstrap>(std::move(pairing));
}

}  // namespace gufo::tests::qwen4exp

#endif  // GUFO_TESTS_FAMILIES_QWEN_QWEN4EXP_TP_LINK_BOOTSTRAP_HPP_
