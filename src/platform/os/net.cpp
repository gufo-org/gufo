#include "src/platform/os/net.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <limits>

#if defined(_WIN32)
#include <chrono>
#include <mutex>
#include <unordered_set>
#endif

namespace gufo::net {

namespace {

/// Winsock refuses socket and resolver calls until WSAStartup has run in the
/// process. Called before every call that can be the first one; the
/// reference is never released, so Winsock stays up until the process exits.
void StartSockets() noexcept {
#if defined(_WIN32)
  static const bool started = [] {
    WSADATA data{};
    return WSAStartup(MAKEWORD(2, 2), &data) == 0;
  }();
  (void)started;
#endif
}

#if defined(_WIN32)
// Winsock's shutdown does not wake a recv another thread is blocked in, as
// POSIX's does, and callers stop reader threads that way. So Receive waits in
// short polls and returns end of stream once the socket is shut for reading,
// as recv after SHUT_RD does on POSIX. Sockets leave the set when closed,
// before Winsock can hand their value out again.
std::mutex& ShutMutex() {
  static std::mutex mutex;
  return mutex;
}

std::unordered_set<SOCKET>& ShutForReading() {
  static std::unordered_set<SOCKET> sockets;
  return sockets;
}

bool IsShutForReading(SOCKET socket) {
  const std::lock_guard<std::mutex> lock(ShutMutex());
  return ShutForReading().contains(socket);
}

// How long a blocked Receive sleeps before it looks for a shutdown again.
constexpr int kReceiveSliceMs = 20;

// Wait until `socket` is readable, has failed or hung up (1), is shut for
// reading (0), or its SO_RCVTIMEO passed (-1, WSAETIMEDOUT set).
int WaitToReceive(SOCKET socket) {
  DWORD timeout_ms = 0;
  int size = sizeof(timeout_ms);
  (void)getsockopt(socket, SOL_SOCKET, SO_RCVTIMEO,
                   reinterpret_cast<char*>(&timeout_ms), &size);
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  for (;;) {
    if (IsShutForReading(socket)) {
      return 0;
    }
    int slice = kReceiveSliceMs;
    if (timeout_ms != 0) {
      const auto left = std::chrono::ceil<std::chrono::milliseconds>(
                            deadline - std::chrono::steady_clock::now())
                            .count();
      if (left <= 0) {
        WSASetLastError(WSAETIMEDOUT);
        return -1;
      }
      slice = static_cast<int>(std::min<long long>(left, slice));
    }
    pollfd descriptor{};
    descriptor.fd = socket;
    descriptor.events = POLLIN;
    const int ready = WSAPoll(&descriptor, 1, slice);
    if (ready != 0) {
      // Readable, failed or hung up: recv reports which. A poll error is
      // left for recv to report too.
      return 1;
    }
  }
}
#endif

}  // namespace

void CloseSocket(Socket socket) noexcept {
#if defined(_WIN32)
  {
    const std::lock_guard<std::mutex> lock(ShutMutex());
    ShutForReading().erase(socket);
  }
  closesocket(socket);
#else
  ::close(socket);
#endif
}

Socket CreateStreamSocket(int address_family) noexcept {
  StartSockets();
  return ::socket(address_family, SOCK_STREAM, 0);
}

std::intptr_t SendNoSignal(Socket socket, const void* data, std::size_t bytes) {
#if defined(_WIN32)
  // Winsock's send takes an int length; clamp each call so oversized buffers
  // narrow safely. The send loops handle partial writes.
  const int chunk = static_cast<int>(std::min<std::size_t>(
      bytes, static_cast<std::size_t>(std::numeric_limits<int>::max())));
  return ::send(socket, static_cast<const char*>(data), chunk, 0);
#else
#ifdef MSG_NOSIGNAL
  return ::send(socket, data, bytes, MSG_NOSIGNAL);
#else
  return ::send(socket, data, bytes, 0);
#endif
#endif
}

std::intptr_t Receive(Socket socket, void* data, std::size_t bytes,
                      int flags) noexcept {
#if defined(_WIN32)
  // Winsock's recv takes an int length; clamp each call so oversized reads
  // narrow safely.
  const int chunk = static_cast<int>(std::min<std::size_t>(
      bytes, static_cast<std::size_t>(std::numeric_limits<int>::max())));
  const int waited = WaitToReceive(socket);
  if (waited <= 0) {
    return waited;
  }
  return ::recv(socket, static_cast<char*>(data), chunk, flags);
#else
  return ::recv(socket, data, bytes, flags);
#endif
}

bool ShutdownSocket(Socket socket, ShutdownHow how) noexcept {
#if defined(_WIN32)
  const int mode = how == ShutdownHow::kRead
                       ? SD_RECEIVE
                       : (how == ShutdownHow::kWrite ? SD_SEND : SD_BOTH);
  if (mode != SD_SEND) {
    const std::lock_guard<std::mutex> lock(ShutMutex());
    ShutForReading().insert(socket);
  }
  return ::shutdown(socket, mode) == 0;
#else
  const int mode = how == ShutdownHow::kRead
                       ? SHUT_RD
                       : (how == ShutdownHow::kWrite ? SHUT_WR : SHUT_RDWR);
  return ::shutdown(socket, mode) == 0;
#endif
}

bool SetSocketTimeouts(Socket socket, int timeout_ms) noexcept {
#if defined(_WIN32)
  const DWORD ms = static_cast<DWORD>(timeout_ms);
  const bool received =
      setsockopt(socket, SOL_SOCKET, SO_RCVTIMEO,
                 reinterpret_cast<const char*>(&ms), sizeof(ms)) == 0;
  const bool sent =
      setsockopt(socket, SOL_SOCKET, SO_SNDTIMEO,
                 reinterpret_cast<const char*>(&ms), sizeof(ms)) == 0;
  return received && sent;
#else
  timeval tv{};
  tv.tv_sec = timeout_ms / 1000;
  tv.tv_usec = (timeout_ms % 1000) * 1000;
  const bool received =
      ::setsockopt(socket, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) == 0;
  const bool sent =
      ::setsockopt(socket, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv)) == 0;
  return received && sent;
#endif
}

bool SetReceiveTimeout(Socket socket, int timeout_ms) noexcept {
#if defined(_WIN32)
  const DWORD ms = static_cast<DWORD>(timeout_ms);
  return setsockopt(socket, SOL_SOCKET, SO_RCVTIMEO,
                    reinterpret_cast<const char*>(&ms), sizeof(ms)) == 0;
#else
  timeval tv{};
  tv.tv_sec = timeout_ms / 1000;
  tv.tv_usec = (timeout_ms % 1000) * 1000;
  return ::setsockopt(socket, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) == 0;
#endif
}

namespace {

int LastError() noexcept {
#if defined(_WIN32)
  return WSAGetLastError();
#else
  return errno;
#endif
}

bool Interrupted() noexcept {
#if defined(_WIN32)
  return false;
#else
  return errno == EINTR;
#endif
}

int PollSockets(pollfd* descriptors, unsigned count, int timeout_ms) noexcept {
#if defined(_WIN32)
  return WSAPoll(descriptors, count, timeout_ms);
#else
  return ::poll(descriptors, count, timeout_ms);
#endif
}

bool SetBlocking(Socket socket, bool blocking) noexcept {
#if defined(_WIN32)
  u_long mode = blocking ? 0 : 1;
  return ioctlsocket(socket, FIONBIO, &mode) == 0;
#else
  const int flags = ::fcntl(socket, F_GETFL, 0);
  return flags >= 0 &&
         ::fcntl(socket, F_SETFL,
                 blocking ? flags & ~O_NONBLOCK : flags | O_NONBLOCK) == 0;
#endif
}

bool ConnectInProgress() noexcept {
#if defined(_WIN32)
  return WSAGetLastError() == WSAEWOULDBLOCK;
#else
  return errno == EINPROGRESS;
#endif
}

struct Addresses {
  addrinfo* list{nullptr};
  ~Addresses() {
    if (list != nullptr) {
      ::freeaddrinfo(list);
    }
  }
};

bool Resolve(const std::string& host, std::uint16_t port, bool passive,
             Addresses* addresses, std::string* error) {
  StartSockets();
  addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_flags = passive ? AI_PASSIVE : 0;
  const std::string service = std::to_string(port);
  const int result =
      ::getaddrinfo(host.c_str(), service.c_str(), &hints, &addresses->list);
  if (result != 0) {
    if (error != nullptr) {
      *error = "cannot resolve " + host + ": " + ::gai_strerror(result);
    }
    return false;
  }
  return true;
}

Socket OpenSocket(const addrinfo& address) noexcept {
#if defined(_WIN32)
  return ::socket(address.ai_family, address.ai_socktype, address.ai_protocol);
#else
  return ::socket(address.ai_family, address.ai_socktype | SOCK_CLOEXEC,
                  address.ai_protocol);
#endif
}

template<typename T>
void SetOption(Socket socket, int level, int name, T value) noexcept {
  (void)::setsockopt(socket, level, name, reinterpret_cast<const char*>(&value),
                     sizeof(value));
}

}  // namespace

SocketFailure LastSocketFailure() noexcept {
  const int code = LastError();
#if defined(_WIN32)
  if (code == WSAEINTR) {
    return SocketFailure::kInterrupted;
  }
  if (code == WSAETIMEDOUT || code == WSAEWOULDBLOCK) {
    return SocketFailure::kTimedOut;
  }
#else
  if (code == EINTR) {
    return SocketFailure::kInterrupted;
  }
  if (code == EAGAIN || code == EWOULDBLOCK || code == ETIMEDOUT) {
    return SocketFailure::kTimedOut;
  }
#endif
  return SocketFailure::kOther;
}

std::string SocketErrorText(const char* operation) {
  const int code = LastError();
#if defined(_WIN32)
  return std::string(operation) + ": socket error " + std::to_string(code);
#else
  return std::string(operation) + ": " + std::strerror(code);
#endif
}

Socket ListenTcp(const std::string& address, std::uint16_t port, int backlog,
                 std::string* error) {
  Addresses addresses;
  if (!Resolve(address, port, true, &addresses, error)) {
    return kInvalidSocket;
  }
  std::string failure = "no address to listen on";
  for (auto* entry = addresses.list; entry != nullptr; entry = entry->ai_next) {
    const Socket socket = OpenSocket(*entry);
    if (socket == kInvalidSocket) {
      failure = SocketErrorText("socket");
      continue;
    }
#if defined(_WIN32)
    // SO_REUSEADDR on Windows lets another socket bind the same port.
    SetOption(socket, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, 1);
#else
    SetOption(socket, SOL_SOCKET, SO_REUSEADDR, 1);
#endif
    // Non-blocking, so an accept after a connection that was reset between
    // the wait and the accept returns instead of waiting for the next one.
    if (SetBlocking(socket, false) &&
        ::bind(socket, entry->ai_addr,
               static_cast<SocklenT>(entry->ai_addrlen)) == 0 &&
        ::listen(socket, backlog) == 0) {
      return socket;
    }
    failure = SocketErrorText("bind/listen");
    CloseSocket(socket);
  }
  if (error != nullptr) {
    *error = "cannot listen on " + address + ":" + std::to_string(port) + ": " +
             failure;
  }
  return kInvalidSocket;
}

std::uint16_t LocalPort(Socket socket) noexcept {
  sockaddr_storage address{};
  SocklenT length = sizeof(address);
  if (::getsockname(socket, reinterpret_cast<sockaddr*>(&address), &length) !=
      0) {
    return 0;
  }
  if (address.ss_family == AF_INET) {
    return ntohs(reinterpret_cast<const sockaddr_in*>(&address)->sin_port);
  }
  if (address.ss_family == AF_INET6) {
    return ntohs(reinterpret_cast<const sockaddr_in6*>(&address)->sin6_port);
  }
  return 0;
}

WaitResult WaitReadable(Socket socket, int timeout_ms) noexcept {
  for (;;) {
    pollfd descriptor{};
    descriptor.fd = socket;
    descriptor.events = POLLIN;
    const int result = PollSockets(&descriptor, 1, timeout_ms);
    if (result > 0) {
      return WaitResult::kReady;
    }
    if (result == 0) {
      return WaitResult::kTimeout;
    }
    if (!Interrupted()) {
      return WaitResult::kError;
    }
  }
}

Socket AcceptConnection(Socket listener) noexcept {
  for (;;) {
#if defined(_WIN32)
    const Socket socket = ::accept(listener, nullptr, nullptr);
#else
    const Socket socket = ::accept4(listener, nullptr, nullptr, SOCK_CLOEXEC);
#endif
    if (socket != kInvalidSocket && !SetBlocking(socket, true)) {
      CloseSocket(socket);
      return kInvalidSocket;
    }
    if (socket != kInvalidSocket || !Interrupted()) {
      return socket;
    }
  }
}

Socket ConnectTcp(const std::string& host, std::uint16_t port, int timeout_ms,
                  std::string* error) {
  Addresses addresses;
  if (!Resolve(host, port, false, &addresses, error)) {
    return kInvalidSocket;
  }
  std::string failure = "no address to connect to";
  for (auto* entry = addresses.list; entry != nullptr; entry = entry->ai_next) {
    const Socket socket = OpenSocket(*entry);
    if (socket == kInvalidSocket || !SetBlocking(socket, false)) {
      failure = SocketErrorText("socket");
      if (socket != kInvalidSocket) {
        CloseSocket(socket);
      }
      continue;
    }
    bool connected = ::connect(socket, entry->ai_addr,
                               static_cast<SocklenT>(entry->ai_addrlen)) == 0;
    if (!connected && ConnectInProgress()) {
      pollfd descriptor{};
      descriptor.fd = socket;
      descriptor.events = POLLOUT;
      int socket_error = 0;
      SocklenT size = sizeof(socket_error);
      connected =
          PollSockets(&descriptor, 1, timeout_ms) > 0 &&
          ::getsockopt(socket, SOL_SOCKET, SO_ERROR,
                       reinterpret_cast<char*>(&socket_error), &size) == 0 &&
          socket_error == 0;
      if (!connected) {
        failure = socket_error != 0
                      ? std::string("connect: ") +
#if defined(_WIN32)
                            "socket error " + std::to_string(socket_error)
#else
                            std::strerror(socket_error)
#endif
                      : std::string("connect timed out");
      }
    } else if (!connected) {
      failure = SocketErrorText("connect");
    }
    if (connected && SetBlocking(socket, true)) {
      return socket;
    }
    CloseSocket(socket);
  }
  if (error != nullptr) {
    *error = "cannot connect to " + host + ":" + std::to_string(port) + ": " +
             failure;
  }
  return kInvalidSocket;
}

void ConfigureStream(Socket socket, int buffer_bytes,
                     int keepalive_idle_seconds, int keepalive_interval_seconds,
                     int keepalive_probes) noexcept {
  SetOption(socket, IPPROTO_TCP, TCP_NODELAY, 1);
  SetOption(socket, SOL_SOCKET, SO_KEEPALIVE, 1);
  if (buffer_bytes > 0) {
    SetOption(socket, SOL_SOCKET, SO_SNDBUF, buffer_bytes);
    SetOption(socket, SOL_SOCKET, SO_RCVBUF, buffer_bytes);
  }
#if defined(TCP_KEEPIDLE) && defined(TCP_KEEPINTVL) && defined(TCP_KEEPCNT)
  SetOption(socket, IPPROTO_TCP, TCP_KEEPIDLE, keepalive_idle_seconds);
  SetOption(socket, IPPROTO_TCP, TCP_KEEPINTVL, keepalive_interval_seconds);
  SetOption(socket, IPPROTO_TCP, TCP_KEEPCNT, keepalive_probes);
#else
  (void)keepalive_idle_seconds;
  (void)keepalive_interval_seconds;
  (void)keepalive_probes;
#endif
}

bool PeerClosed(Socket socket, int timeout_ms, std::string* reason) noexcept {
  pollfd descriptor{};
  descriptor.fd = socket;
#if defined(POLLRDHUP)
  descriptor.events = POLLRDHUP;
#else
  descriptor.events = POLLIN;
#endif
  const int result = PollSockets(&descriptor, 1, timeout_ms);
  if (result < 0) {
    if (Interrupted()) {
      return false;
    }
    if (reason != nullptr) {
      *reason = SocketErrorText("poll");
    }
    return true;
  }
  if (result == 0) {
    return false;
  }
  if ((descriptor.revents & POLLERR) != 0) {
    int socket_error = 0;
    SocklenT size = sizeof(socket_error);
    (void)::getsockopt(socket, SOL_SOCKET, SO_ERROR,
                       reinterpret_cast<char*>(&socket_error), &size);
    if (reason != nullptr) {
#if defined(_WIN32)
      *reason =
          "connection failed: socket error " + std::to_string(socket_error);
#else
      *reason =
          std::string("connection failed: ") + std::strerror(socket_error);
#endif
    }
    return true;
  }
#if defined(POLLRDHUP)
  const bool closed = (descriptor.revents & (POLLRDHUP | POLLHUP)) != 0;
#else
  // Readable: closed only if a peek finds the end of the stream.
  char byte = 0;
  const bool closed = (descriptor.revents & POLLHUP) != 0 ||
                      ((descriptor.revents & POLLIN) != 0 &&
                       Receive(socket, &byte, 1, MSG_PEEK) == 0);
#endif
  if (closed && reason != nullptr) {
    *reason = "peer closed the connection";
  }
  return closed;
}

}  // namespace gufo::net
