#include "src/protocol/websocket/cpp/websocket.hpp"

#include <gufo/http_server.h>
#include <gufo/websocket.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

#include "src/formats/base64/cpp/base64.hpp"

namespace gufo::server {

bool IsWebSocketKey(std::string_view key) {
  constexpr std::size_t kKeyBytes = 16;
  if (key.size() % 4 != 0 || key.size() / 4 > (kKeyBytes + 2) / 3)
    return false;
  std::string decoded;
  return core::DecodeBase64(key, {.max_decoded = kKeyBytes}, decoded) ==
             core::Base64Status::kOk &&
         decoded.size() == kKeyBytes;
}

std::string WebSocketAccept(std::string_view key) {
  std::string accept(GUFO_WS_ACCEPT_LEN, '\0');
  if (gufo_ws_accept_key(reinterpret_cast<const std::uint8_t*>(key.data()),
                         key.size(),
                         reinterpret_cast<std::uint8_t*>(accept.data()),
                         accept.size()) != GUFO_WS_ACCEPT_OK)
    throw std::runtime_error("WebSocket handshake digest failed");
  return accept;
}

WebSocket::WebSocket(GufoWsSession* session) : session_(session) {}

WebSocket::~WebSocket() {
  Close();
}

bool WebSocket::Receive(std::string* text) {
  if (session_ == nullptr || text == nullptr) {
    return false;
  }
  text->clear();
  const auto sink = [](void* context, const std::uint8_t* data,
                       std::size_t len) noexcept {
    auto* out = static_cast<std::string*>(context);
    out->assign(reinterpret_cast<const char*>(data), len);
  };
  return gufo_ws_session_receive(session_, sink, text) != 0;
}

bool WebSocket::SendText(std::string_view text) {
  if (session_ == nullptr) {
    return false;
  }
  return gufo_ws_session_send_text(
             session_, reinterpret_cast<const std::uint8_t*>(text.data()),
             text.size()) != 0;
}

bool WebSocket::SendBinary(std::string_view bytes) {
  if (session_ == nullptr) {
    return false;
  }
  return gufo_ws_session_send_binary(
             session_, reinterpret_cast<const std::uint8_t*>(bytes.data()),
             bytes.size()) != 0;
}

bool WebSocket::SendTextAndClose(std::string_view text, std::uint16_t code) {
  if (session_ == nullptr) {
    return false;
  }
  return gufo_ws_session_send_text_and_close(
             session_, reinterpret_cast<const std::uint8_t*>(text.data()),
             text.size(), code) != 0;
}

void WebSocket::Close(std::uint16_t code) {
  if (session_ != nullptr) {
    gufo_ws_session_close(session_, code);
  }
}

bool WebSocket::cancelled() const {
  return session_ == nullptr || gufo_ws_session_is_closed(session_) != 0;
}

}  // namespace gufo::server
