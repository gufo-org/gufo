#ifndef GUFO_SERVING_API_API_SERVER_HPP_
#define GUFO_SERVING_API_API_SERVER_HPP_

#include <gufo/http_server.h>

#include <atomic>
#include <string>

struct GufoApiHost;

namespace gufo::server {

/// True once SIGINT or SIGTERM asked a running `ApiServer` (with
/// `handle_signals`) to stop: its graceful shutdown has started.
[[nodiscard]] bool ShutdownRequested() noexcept;

/// Runs the Rust HTTP server (router/include/gufo/api.h) in this process.
class ApiServer {
public:
  /// `host` replaces the one of `config`.
  ApiServer(std::string host, const GufoHttpServerConfig& config);
  ~ApiServer();

  ApiServer(const ApiServer&) = delete;
  ApiServer& operator=(const ApiServer&) = delete;
  ApiServer(ApiServer&&) = delete;
  ApiServer& operator=(ApiServer&&) = delete;

  /// Bind + listen. Returns false and sets *error on failure. What `routes`
  /// points to must outlive this server.
  bool start(const GufoApiHost& routes, std::string* error);

  /// Blocking accept loop. The CLI handles SIGINT/SIGTERM; embedded callers
  /// retain their own process signal handlers and call stop() explicitly.
  void run(bool handle_signals = false);

  void stop();

  [[nodiscard]] int port() const noexcept { return config_.port; }

private:
  std::string host_;
  GufoHttpServerConfig config_;
  GufoHttpServer* server_ = nullptr;
  std::atomic<bool> stopped_{false};
};

}  // namespace gufo::server

#endif  // GUFO_SERVING_API_API_SERVER_HPP_
