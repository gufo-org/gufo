#include "src/serving/api/websocket_upgrade.hpp"

#include <string>
#include <utility>

namespace gufo::server {

bool IsWebSocketUpgrade(const HttpRequest& request) {
  return HasToken(request.header("Upgrade"), "websocket");
}

HttpResponse UpgradeWebSocket(const HttpRequest& request,
                              std::function<void(WebSocket&)> handler) {
  const auto key = request.header("Sec-WebSocket-Key");
  if (request.method != "GET" || !IsWebSocketUpgrade(request) ||
      !HasToken(request.header("Connection"), "upgrade") ||
      request.header("Sec-WebSocket-Version") != "13" ||
      (!request.header("Content-Length").empty() &&
       request.header("Content-Length") != "0") ||
      !IsWebSocketKey(key)) {
    return {
        .status = 400,
        .reason = "Bad Request",
        .body =
            R"({"error":{"message":"invalid WebSocket handshake","code":"invalid_websocket"}})"};
  }
  HttpResponse response;
  response.status = 101;
  response.reason = "Switching Protocols";
  response.headers = {{"Upgrade", "websocket"},
                      {"Connection", "Upgrade"},
                      {"Sec-WebSocket-Accept", WebSocketAccept(key)}};
  // Browser Realtime clients offer "realtime" (and carry their API key as a
  // second protocol); the handshake must select one they offered.
  if (HasToken(request.header("Sec-WebSocket-Protocol"), "realtime"))
    response.headers.emplace_back("Sec-WebSocket-Protocol", "realtime");
  response.websocket = std::move(handler);
  return response;
}

}  // namespace gufo::server
