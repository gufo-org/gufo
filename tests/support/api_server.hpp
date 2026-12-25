#pragma once

// The Rust HTTP server inside a test's process.
#include <gufo/api.h>
#include <gufo/http_server.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

#include "src/serving/api/server_process.hpp"

namespace gufo::server {

class ApiServer {
public:
  /// `host` replaces the one of `config`.
  ApiServer(std::string host, const GufoHttpServerConfig& config)
      : host_(std::move(host)), config_(config) {}
  ~ApiServer() {
    stop();
    gufo_http_server_free(server_);
  }
  ApiServer(const ApiServer&) = delete;
  ApiServer& operator=(const ApiServer&) = delete;
  ApiServer(ApiServer&&) = delete;
  ApiServer& operator=(ApiServer&&) = delete;

  /// Binds and listens. What `routes` points to must outlive this server.
  bool start(const GufoApiHost& routes, std::string* error) {
    if (server_ != nullptr || stopped_) {
      if (error != nullptr)
        *error = "HTTP server has already been started or stopped";
      return false;
    }
    config_.host = reinterpret_cast<const std::uint8_t*>(host_.data());
    config_.host_len = host_.size();
    std::string message;
    server_ = gufo_api_server_start(
        &config_, &routes,
        [](void* context, const std::uint8_t* data, std::size_t len) noexcept {
          static_cast<std::string*>(context)->assign(
              reinterpret_cast<const char*>(data), len);
        },
        &message);
    if (server_ == nullptr) {
      if (error != nullptr)
        *error = message.empty() ? "failed to start HTTP server" : message;
      return false;
    }
    config_.port = gufo_http_server_port(server_);
    return true;
  }

  /// Serves until `stop`, or with `handle_signals` until a signal, as the
  /// serve command does.
  void run(bool handle_signals = false) {
    auto process = ServerProcess();
    if (!handle_signals)
      process.handle_signals = nullptr;
    if (server_ != nullptr)
      gufo_api_server_run(server_, &config_, &process);
  }

  void stop() {
    if (!stopped_.exchange(true) && server_ != nullptr)
      gufo_http_server_stop(server_);
  }

  [[nodiscard]] int port() const noexcept { return config_.port; }

private:
  std::string host_;
  GufoHttpServerConfig config_;
  GufoHttpServer* server_ = nullptr;
  std::atomic<bool> stopped_{false};
};

}  // namespace gufo::server
