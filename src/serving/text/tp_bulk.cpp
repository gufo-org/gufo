#include "src/serving/text/tp_bulk.hpp"

#include <gufo/tp_pair.h>

#include <array>
#include <new>
#include <thread>
#include <utility>

#include "src/platform/os/os_info.hpp"

namespace gufo::server {
namespace {

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

GufoTpBulkHeader Describe(const TpBulkHeader& header) {
  return GufoTpBulkHeader{.kind = static_cast<std::uint32_t>(header.kind),
                          .state = header.state,
                          .component = header.component,
                          .is_private = header.is_private,
                          .transfer = header.transfer,
                          .first = header.first,
                          .end = header.end,
                          .bytes = header.bytes};
}

/// Null for a pairing that failed, whose error is set.
std::shared_ptr<TpBulkSocket> Open(TpPairing pairing) {
  if (!pairing) {
    return nullptr;
  }
  TpBulkSocket::Handle handle(gufo_tp_bulk_new(pairing.release()));
  if (!handle) {
    throw std::bad_alloc();
  }
  return std::make_shared<TpBulkSocket>(std::move(handle));
}

}  // namespace

TpBulkSocket::~TpBulkSocket() {
  gufo_tp_bulk_free(handle_);
}

std::shared_ptr<TpBulkSocket> TpBulkSocket::Listen(const TpLinkOptions& options,
                                                   std::string* error) {
  return Open(TpListen(GUFO_TP_CHANNEL_BULK, options, error));
}

std::shared_ptr<TpBulkSocket> TpBulkSocket::Accept(net::Socket listener,
                                                   const TpLinkOptions& options,
                                                   std::string* error) {
  return Open(TpAccept(GUFO_TP_CHANNEL_BULK, listener, options, error));
}

std::shared_ptr<TpBulkSocket> TpBulkSocket::Connect(
    const TpLinkOptions& options, std::string* error) {
  return Open(TpConnect(GUFO_TP_CHANNEL_BULK, options, error));
}

bool TpBulkSocket::Pair(std::shared_ptr<TpBulkSocket>* rank0,
                        std::shared_ptr<TpBulkSocket>* rank1,
                        std::string* error) {
  std::array<std::uint8_t, GUFO_TP_MIN_TOKEN_BYTES> secret{};
  if (!platform::FillRandomBytes(secret)) {
    SetError(error, "TP bulk test token generation failed");
    return false;
  }
  TpLinkOptions options;
  options.bind_address = "127.0.0.1";
  options.host = "127.0.0.1";
  options.token.assign(reinterpret_cast<const char*>(secret.data()),
                       secret.size());
  const net::Socket listener = TpBind(options, error);
  if (listener == net::kInvalidSocket) {
    return false;
  }
  options.port = net::LocalPort(listener);
  std::string connect_error;
  std::thread connector([&] { *rank1 = Connect(options, &connect_error); });
  *rank0 = Accept(listener, options, error);
  connector.join();
  if (!*rank1) {
    rank0->reset();
    SetError(error, connect_error);
    return false;
  }
  if (!*rank0) {
    rank1->reset();
    return false;
  }
  return true;
}

bool TpBulkSocket::Send(const TpBulkHeader& header,
                        std::span<const std::byte> payload,
                        std::string* error) {
  const auto described = Describe(header);
  return TpSucceeds(error, [&](GufoTpSink sink) {
    return gufo_tp_bulk_send(
        handle_, &described,
        reinterpret_cast<const std::uint8_t*>(payload.data()), payload.size(),
        sink);
  });
}

bool TpBulkSocket::ReceiveHeader(TpBulkHeader* header, std::string* error) {
  GufoTpBulkHeader opened{};
  if (!TpSucceeds(error, [&](GufoTpSink sink) {
        return gufo_tp_bulk_receive_header(handle_, &opened, sink);
      })) {
    return false;
  }
  *header = TpBulkHeader{.kind = static_cast<TpBulkKind>(opened.kind),
                         .state = opened.state,
                         .component = opened.component,
                         .is_private = opened.is_private,
                         .transfer = opened.transfer,
                         .first = opened.first,
                         .end = opened.end,
                         .bytes = opened.bytes};
  return true;
}

bool TpBulkSocket::ReceivePayload(std::span<std::byte> payload,
                                  std::string* error) {
  return TpSucceeds(error, [&](GufoTpSink sink) {
    return gufo_tp_bulk_receive_payload(
        handle_, reinterpret_cast<std::uint8_t*>(payload.data()),
        payload.size(), sink);
  });
}

bool TpBulkSocket::Drain(std::chrono::milliseconds timeout) noexcept {
  return gufo_tp_bulk_drain(handle_, timeout.count()) != 0;
}

bool TpBulkSocket::SendMessage(std::span<const std::uint8_t> message,
                               std::string* error) {
  return Send({.kind = TpBulkKind::kHello, .bytes = message.size()},
              std::as_bytes(message), error);
}

bool TpBulkSocket::ReceiveMessage(std::vector<std::uint8_t>* message,
                                  std::string* error) {
  TpBulkHeader header;
  if (!ReceiveHeader(&header, error)) {
    return false;
  }
  message->resize(header.bytes);
  if (!ReceivePayload(std::as_writable_bytes(std::span(*message)), error)) {
    return false;
  }
  if (header.kind != TpBulkKind::kHello) {
    SetError(error, "unexpected TP bootstrap frame");
    return false;
  }
  return true;
}

void TpBulkSocket::SetReceiveTimeout(
    std::chrono::milliseconds timeout) noexcept {
  gufo_tp_bulk_set_receive_timeout(handle_, timeout.count());
}

net::Socket TpBulkSocket::watch_socket() const noexcept {
  return static_cast<net::Socket>(gufo_tp_bulk_watch_socket(handle_));
}

void TpBulkSocket::Shutdown() noexcept {
  gufo_tp_bulk_shut_down(handle_);
}

}  // namespace gufo::server
