#ifndef GUFO_SERVER_WEBSOCKET_UPGRADE_HPP_
#define GUFO_SERVER_WEBSOCKET_UPGRADE_HPP_

#include <functional>

#include "src/protocol/websocket/cpp/websocket.hpp"
#include "src/serving/api/api_routes.hpp"

namespace gufo::server {

bool IsWebSocketUpgrade(const HttpRequest& request);
HttpResponse UpgradeWebSocket(const HttpRequest& request,
                              std::function<void(WebSocket&)> handler);

}  // namespace gufo::server
#endif  // GUFO_SERVER_WEBSOCKET_UPGRADE_HPP_
