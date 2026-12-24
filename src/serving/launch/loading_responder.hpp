#ifndef GUFO_SERVING_LAUNCH_LOADING_RESPONDER_HPP_
#define GUFO_SERVING_LAUNCH_LOADING_RESPONDER_HPP_

#include <gufo/http_server.h>

#include <atomic>
#include <string>
#include <string_view>

namespace gufo::server {

/// Holds the listen port while a model loads and answers every request with
/// llama-server's loading reply: 503 `Loading model`, `/health` included. A
/// poller can tell a loading server from a dead one, and a client that treats
/// a 200 health check as readiness (llama-swap, the functional runner) keeps
/// waiting instead of sending work to a server that cannot serve it.
///
/// Best effort: when the address cannot be bound, or for port 0, nothing
/// listens and the caller proceeds exactly as without it. stop() closes the
/// socket so `HttpServer::start` can bind the same address.
///
/// Beside the `error` object the body reports the load stage as top-level
/// `progress` (0 to 1) and `message`, which llama-swap v269 and later show
/// and use to restart `healthCheckTimeout` whenever `progress` changes.
class LoadingResponder {
public:
  LoadingResponder(const std::string& host, int port);
  ~LoadingResponder();

  LoadingResponder(const LoadingResponder&) = delete;
  LoadingResponder& operator=(const LoadingResponder&) = delete;
  LoadingResponder(LoadingResponder&&) = delete;
  LoadingResponder& operator=(LoadingResponder&&) = delete;

  /// True while the responder owns the listen socket.
  [[nodiscard]] bool listening() const noexcept {
    return listening_.load(std::memory_order_acquire);
  }

  /// Stops answering and releases the port. Returns within one poll interval
  /// plus the bounded waits for a request that is still arriving and for the
  /// answered client to close.
  void stop();

  /// Reports a load stage in later replies. `progress` is clamped to [0, 1].
  /// Safe to call from any thread, before or after stop().
  void SetProgress(double progress, std::string_view message);

private:
  GufoLoadingResponder* responder_ = nullptr;
  std::atomic<bool> listening_{false};
};

}  // namespace gufo::server

#endif  // GUFO_SERVING_LAUNCH_LOADING_RESPONDER_HPP_
