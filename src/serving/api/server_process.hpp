#ifndef GUFO_SERVING_API_SERVER_PROCESS_HPP_
#define GUFO_SERVING_API_SERVER_PROCESS_HPP_

#include <gufo/api.h>

namespace gufo::server {

/// True once SIGINT or SIGTERM asked the running server to stop: its graceful
/// shutdown has started.
[[nodiscard]] bool ShutdownRequested() noexcept;

/// The signals, clock and log of this process for the Rust server.
[[nodiscard]] const GufoServerProcess& ServerProcess() noexcept;

}  // namespace gufo::server

#endif  // GUFO_SERVING_API_SERVER_PROCESS_HPP_
