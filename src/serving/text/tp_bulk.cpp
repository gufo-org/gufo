#include "src/serving/text/tp_bulk.hpp"

#include <gufo/tp_wire.h>

#include <array>
#include <cstring>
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

struct PayloadTarget {
  std::vector<std::uint8_t>* payload;
  std::string* error;
};

int CopyPayload(void* context, const std::uint8_t* data,
                std::size_t len) noexcept {
  auto* target = static_cast<PayloadTarget*>(context);
  try {
    target->payload->assign(data, data + len);
    return 0;
  } catch (const std::bad_alloc&) {
    *target->error = "TP bulk payload does not fit in memory";
    return 1;
  }
}

}  // namespace

TpBulkSocket::TpBulkSocket(TpPairing pairing)
    : link_(std::move(pairing.link)), session_(std::move(pairing.session)) {}

TpBulkSocket::~TpBulkSocket() {
  Shutdown();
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
  if (header.bytes != payload.size()) {
    SetError(error, "TP bulk header size does not match its payload");
    return false;
  }
  const auto described = Describe(header);
  const std::lock_guard<std::mutex> lock(send_mutex_);
  TpFramer framer(*link_, session_);
  const bool sent = framer.Send(
      [&](GufoTpSink frame, GufoTpSink sink) {
        return gufo_tp_seal_bulk(
            session_.sealer(), &described,
            reinterpret_cast<const std::uint8_t*>(payload.data()),
            payload.size(), frame, sink);
      },
      error);
  if (!sent && !link_->intact()) {
    // The peer would read the next frame from inside the cut one.
    link_->Shutdown();
  }
  return sent;
}

bool TpBulkSocket::ReceiveHeader(TpBulkHeader* header, std::string* error) {
  if (payload_offset_ != payload_.size()) {
    SetError(error, "TP bulk payload was not consumed");
    link_->Shutdown();
    return false;
  }
  TpFramer framer(*link_, session_);
  std::uint64_t sequence = 0;
  if (!framer.Receive(GUFO_TP_FRAME_BULK, &sequence, &body_, error)) {
    return false;
  }
  GufoTpBulkHeader opened{};
  std::string message;
  PayloadTarget target{&payload_, &message};
  const auto status = gufo_tp_open_bulk(
      session_.opener(), body_.data(), body_.size(), &opened,
      GufoTpSink{&target, &CopyPayload}, TpErrorSink(&message));
  if (body_.capacity() > (16U << 20)) {
    std::vector<std::uint8_t>().swap(body_);
  }
  if (status != GUFO_TP_OK) {
    payload_.clear();
    SetError(error, "TP bulk frame: " + TpStatusText(status, message));
    link_->Shutdown();
    return false;
  }
  payload_offset_ = 0;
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
  if (payload.size() > payload_.size() - payload_offset_) {
    SetError(error, "TP bulk payload read past the frame");
    return false;
  }
  if (payload.empty()) {
    return true;
  }
  std::memcpy(payload.data(), payload_.data() + payload_offset_,
              payload.size());
  payload_offset_ += payload.size();
  if (payload_offset_ == payload_.size() && payload_.capacity() > (16U << 20)) {
    std::vector<std::uint8_t>().swap(payload_);
    payload_offset_ = 0;
  }
  return true;
}

bool TpBulkSocket::Drain(std::chrono::milliseconds timeout) noexcept {
  return link_->Drain(timeout);
}

void TpBulkSocket::Shutdown() noexcept {
  link_->Shutdown();
}

}  // namespace gufo::server
