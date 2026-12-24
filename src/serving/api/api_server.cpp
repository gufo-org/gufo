#include "src/serving/api/api_server.hpp"

#include <gufo/api.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stop_token>
#include <thread>
#include <utility>

#include "src/platform/os/shutdown_signal.hpp"
#include "src/runtime/logging/logging.hpp"

namespace gufo::server {
namespace {

std::atomic<int> shutdown_signal{0};
static_assert(std::atomic<int>::is_always_lock_free);

void RequestShutdown(int signal) noexcept {
  // A signal may arrive on any model/HTTP worker. Only a lock-free atomic
  // operation belongs here; socket shutdown and joins run in the accept loop.
  shutdown_signal.store(signal, std::memory_order_relaxed);
}

}  // namespace

bool ShutdownRequested() noexcept {
  return shutdown_signal.load(std::memory_order_relaxed) != 0;
}

namespace {

class ShutdownSignals {
public:
  ShutdownSignals() {
    // Reset before installation: a signal landing between the previous
    // guard's uninstall and this store must not be erased afterwards.
    shutdown_signal.store(0, std::memory_order_relaxed);
    guard_ = platform::ShutdownSignalGuard(&RequestShutdown);
  }

private:
  platform::ShutdownSignalGuard guard_;
};

}  // namespace

ApiServer::ApiServer(std::string host, const GufoHttpServerConfig& config)
    : host_(std::move(host)), config_(config) {}

ApiServer::~ApiServer() {
  stop();
  gufo_http_server_free(server_);
}

bool ApiServer::start(const GufoApiHost& routes, std::string* error) {
  if (server_ != nullptr || stopped_.load(std::memory_order_acquire)) {
    if (error != nullptr) {
      *error = "HTTP server has already been started or stopped";
    }
    return false;
  }
  const auto on_error = [](void* context, const std::uint8_t* data,
                           std::size_t len) noexcept {
    if (context == nullptr)
      return;
    auto* out = static_cast<std::string*>(context);
    out->assign(reinterpret_cast<const char*>(data), len);
  };

  config_.host = reinterpret_cast<const std::uint8_t*>(host_.data());
  config_.host_len = host_.size();
  std::string err_msg;
  server_ = gufo_api_server_start(&config_, &routes, on_error, &err_msg);
  if (server_ == nullptr) {
    if (error != nullptr) {
      *error = err_msg.empty() ? "failed to start HTTP server" : err_msg;
    }
    return false;
  }
  config_.port = gufo_http_server_port(server_);
  return true;
}

void ApiServer::run(bool handle_signals) {
  std::optional<ShutdownSignals> signals;
  std::jthread signal_watcher;
  if (handle_signals) {
    signals.emplace();
    signal_watcher = std::jthread([this](std::stop_token stop_token) {
      while (!stop_token.stop_requested() &&
             !stopped_.load(std::memory_order_acquire)) {
        const int signal = shutdown_signal.load(std::memory_order_relaxed);
        if (signal != 0) {
          Logger::Info("server", "event=shutdown_requested signal=" +
                                     std::to_string(signal));
          stop();
          platform::NotifyShutdownHandled();
          break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      }
    });
  }
  Logger::Info(
      "server",
      "event=listening monotonic_us=" +
          std::to_string(
              std::chrono::duration_cast<std::chrono::microseconds>(
                  std::chrono::steady_clock::now().time_since_epoch())
                  .count()) +
          " address=http://" +
          (host_.find(':') == std::string::npos ? host_ : "[" + host_ + "]") +
          ":" + std::to_string(config_.port) +
          " max_connections=" + std::to_string(config_.max_connections) +
          " max_body_bytes=" + std::to_string(config_.max_request_body_bytes));
  if (server_ != nullptr) {
    (void)gufo_http_server_run(server_);
  }
  if (signal_watcher.joinable()) {
    signal_watcher.request_stop();
    signal_watcher.join();
  }
}

void ApiServer::stop() {
  const bool was_stopped = stopped_.exchange(true, std::memory_order_acq_rel);
  if (!was_stopped && server_ != nullptr) {
    gufo_http_server_stop(server_);
  }
}

}  // namespace gufo::server
