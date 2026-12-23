#ifndef GUFO_PROTOCOL_WEBSOCKET_HPP_
#define GUFO_PROTOCOL_WEBSOCKET_HPP_

#include <cstdint>
#include <string>
#include <string_view>

struct GufoWsSession;

namespace gufo::server {

// RFC 6455 handshake: a Sec-WebSocket-Key is 16 bytes in canonical base64.
[[nodiscard]] bool IsWebSocketKey(std::string_view key);

// The Sec-WebSocket-Accept value for a valid key. Throws std::runtime_error
// when the digest fails.
[[nodiscard]] std::string WebSocketAccept(std::string_view key);

// Thin C++ wrapper over the Rust `GufoWsSession` driven by hyper's upgraded
// stream and `gufo-websocket`'s RFC 6455 frame reader.
class WebSocket {
public:
  explicit WebSocket(GufoWsSession* session);
  ~WebSocket();
  WebSocket(const WebSocket&) = delete;
  WebSocket& operator=(const WebSocket&) = delete;
  bool Receive(std::string* text);
  bool SendText(std::string_view text);
  bool SendBinary(std::string_view bytes);
  // Sends `text` and closes; no frame of another thread goes out in between or
  // after.
  bool SendTextAndClose(std::string_view text, std::uint16_t code);
  void Close(std::uint16_t code = 1000);
  bool cancelled() const;
  // The Rust session, for a Rust handler; null when there is none.
  GufoWsSession* session() const { return session_; }

private:
  GufoWsSession* session_;
};

}  // namespace gufo::server
#endif  // GUFO_PROTOCOL_WEBSOCKET_HPP_
