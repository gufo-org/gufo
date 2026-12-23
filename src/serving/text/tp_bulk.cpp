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

/// Runs a gufo_tp_bulk_* call that returns 0 after reporting its error.
template<class F>
bool Succeeds(std::string* error, F&& call) {
  std::string message;
  if (call(TpErrorSink(&message)) != 0) {
    return true;
  }
  SetError(error, message.empty() ? std::string("TP bulk connection failed")
                                  : std::move(message));
  return false;
}

GufoTpBulk* Open(TpPairing pairing) {
  GufoTpPairing handles{.link = pairing.link->Release(),
                        .sealer = nullptr,
                        .opener = nullptr,
                        .port = pairing.port};
  pairing.session.Release(&handles.sealer, &handles.opener);
  GufoTpBulk* const handle = gufo_tp_bulk_new(&handles);
  if (handle == nullptr) {
    throw std::bad_alloc();
  }
  return handle;
}

}  // namespace

TpBulkSocket::TpBulkSocket(TpPairing pairing)
    : handle_(Open(std::move(pairing))) {}

TpBulkSocket::~TpBulkSocket() {
  gufo_tp_bulk_free(handle_);
}

std::shared_ptr<TpBulkSocket> TpBulkSocket::Listen(const TpLinkOptions& options,
                                                   std::string* error) {
  TpPairing pairing;
  if (!TpListen(GUFO_TP_CHANNEL_BULK, options, &pairing, error)) {
    return nullptr;
  }
  return std::shared_ptr<TpBulkSocket>(new TpBulkSocket(std::move(pairing)));
}

std::shared_ptr<TpBulkSocket> TpBulkSocket::Accept(net::Socket listener,
                                                   const TpLinkOptions& options,
                                                   std::string* error) {
  TpPairing pairing;
  if (!TpAccept(GUFO_TP_CHANNEL_BULK, listener, options, &pairing, error)) {
    return nullptr;
  }
  return std::shared_ptr<TpBulkSocket>(new TpBulkSocket(std::move(pairing)));
}

std::shared_ptr<TpBulkSocket> TpBulkSocket::Connect(
    const TpLinkOptions& options, std::string* error) {
  TpPairing pairing;
  if (!TpConnect(GUFO_TP_CHANNEL_BULK, options, &pairing, error)) {
    return nullptr;
  }
  return std::shared_ptr<TpBulkSocket>(new TpBulkSocket(std::move(pairing)));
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
  return Succeeds(error, [&](GufoTpSink sink) {
    return gufo_tp_bulk_send(
        handle_, &described,
        reinterpret_cast<const std::uint8_t*>(payload.data()), payload.size(),
        sink);
  });
}

bool TpBulkSocket::ReceiveHeader(TpBulkHeader* header, std::string* error) {
  GufoTpBulkHeader opened{};
  if (!Succeeds(error, [&](GufoTpSink sink) {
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
  return Succeeds(error, [&](GufoTpSink sink) {
    return gufo_tp_bulk_receive_payload(
        handle_, reinterpret_cast<std::uint8_t*>(payload.data()),
        payload.size(), sink);
  });
}

bool TpBulkSocket::Drain(std::chrono::milliseconds timeout) noexcept {
  return gufo_tp_bulk_drain(handle_, timeout.count()) != 0;
}

void TpBulkSocket::Shutdown() noexcept {
  gufo_tp_bulk_shut_down(handle_);
}

}  // namespace gufo::server
