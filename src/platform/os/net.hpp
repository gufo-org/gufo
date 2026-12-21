#ifndef GUFO_CORE_PLATFORM_NET_HPP_
#define GUFO_CORE_PLATFORM_NET_HPP_

#include <cstddef>
#include <cstdint>
#include <string>

#if defined(_WIN32)
// clang-format off
// winsock2.h must precede windows.h (which would pull in winsock 1), and
// iphlpapi.h needs windows.h first; keep the chain unsorted. The macro
// guards keep windows.h's min/max macros out of std:: calls downstream.
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <iphlpapi.h>
// clang-format on
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <net/if.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>
#endif

namespace gufo::net {

// Blocking TCP client sockets for the in-process HTTP and WebSocket tests.

#if defined(_WIN32)
using Socket = SOCKET;

/// Length type for socket address calls: int on Windows.
using SocklenT = int;
#else
using Socket = int;

/// Length type for socket address calls: socklen_t on POSIX.
using SocklenT = socklen_t;
#endif

/// Returned by CreateStreamSocket on failure.
#if defined(_WIN32)
inline constexpr Socket kInvalidSocket = INVALID_SOCKET;
#else
inline constexpr Socket kInvalidSocket = -1;
#endif

/// Close a socket: closesocket on Windows, close on POSIX.
void CloseSocket(Socket socket) noexcept;

/// Create a blocking TCP stream socket for the address family (AF_INET or
/// AF_INET6). Returns kInvalidSocket on failure.
Socket CreateStreamSocket(int address_family) noexcept;

/// Send that never raises SIGPIPE (MSG_NOSIGNAL on POSIX; default on Winsock).
std::intptr_t SendNoSignal(Socket socket, const void* data, std::size_t bytes);

/// Receive up to `bytes` from the socket into `data`, with optional message
/// flags. Returns the byte count, 0 when the peer closed or the socket is shut
/// for reading, -1 on error. A Receive blocked in another thread returns once
/// ShutdownSocket stops receiving, on every OS.
std::intptr_t Receive(Socket socket, void* data, std::size_t bytes,
                      int flags = 0) noexcept;

/// How ShutdownSocket half-closes a connected socket: stop receiving, stop
/// sending, or stop both directions.
enum class ShutdownHow { kRead, kWrite, kReadWrite };

/// Half-close a connected socket; returns false on failure.
bool ShutdownSocket(Socket socket, ShutdownHow how) noexcept;

/// Set receive/send timeouts in milliseconds; returns false on failure.
bool SetSocketTimeouts(Socket socket, int timeout_ms) noexcept;

/// Set only the receive timeout; 0 waits without a limit.
bool SetReceiveTimeout(Socket socket, int timeout_ms) noexcept;

// Long-lived TCP connections between processes (the TP=2 rank pair).

/// The last socket call's error as text.
std::string SocketErrorText(const char* operation);

/// What the last failed socket call on this thread ran into.
enum class SocketFailure { kInterrupted, kTimedOut, kOther };
SocketFailure LastSocketFailure() noexcept;

/// A listening TCP socket bound to `address` (a numeric IPv4 or IPv6
/// address, or a host name resolving to this host's address) and `port` (0
/// picks a free one), with SO_REUSEADDR (SO_EXCLUSIVEADDRUSE on Windows).
/// The listener does not block: wait with WaitReadable before accepting.
/// kInvalidSocket and `error` on failure.
Socket ListenTcp(const std::string& address, std::uint16_t port, int backlog,
                 std::string* error);

/// The local port of a bound socket, or 0.
std::uint16_t LocalPort(Socket socket) noexcept;

enum class WaitResult { kReady, kTimeout, kError };

/// Waits until `socket` is readable (a listener: has a connection to
/// accept), up to `timeout_ms`; negative waits without a limit.
WaitResult WaitReadable(Socket socket, int timeout_ms) noexcept;

/// Accepts one pending connection as a blocking, close-on-exec socket;
/// kInvalidSocket when none is pending or on failure.
Socket AcceptConnection(Socket listener) noexcept;

/// Connects to `host`:`port` within `timeout_ms`, trying each address it
/// resolves to. kInvalidSocket and `error` on failure.
Socket ConnectTcp(const std::string& host, std::uint16_t port, int timeout_ms,
                  std::string* error);

/// Disables Nagle's algorithm, sets both buffer sizes when `buffer_bytes` is
/// positive, and turns on keepalive probes after `keepalive_idle_seconds` of
/// silence, every `keepalive_interval_seconds`, `keepalive_probes` times.
void ConfigureStream(Socket socket, int buffer_bytes,
                     int keepalive_idle_seconds, int keepalive_interval_seconds,
                     int keepalive_probes) noexcept;

/// Whether the peer closed or reset the connection, polling up to
/// `timeout_ms` without consuming data that is waiting. `reason` names it.
bool PeerClosed(Socket socket, int timeout_ms, std::string* reason) noexcept;

}  // namespace gufo::net

#endif  // GUFO_CORE_PLATFORM_NET_HPP_
