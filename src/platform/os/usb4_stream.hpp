#ifndef GUFO_PLATFORM_OS_USB4_STREAM_HPP_
#define GUFO_PLATFORM_OS_USB4_STREAM_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "src/platform/os/net.hpp"

namespace gufo::platform::usb4_stream {

// Non-blocking byte-stream transport over Linux's in-tree thunderbolt_stream
// (/dev/tbstream*) character device, with a local stream socket pair helper for
// single-host tests. Linux only; elsewhere every call reports unavailability.

enum class Wait : std::uint8_t {
  kTimeout,
  kInterrupted,
  kPeerClosed,
  kError,
};

/// An open non-blocking USB4STREAM channel (/dev/tbstream*) or local test pair
/// endpoint.
///
/// Linux's thunderbolt_stream device returns POLLERR from poll() regardless of
/// link readiness, while O_NONBLOCK read() and write() return EAGAIN
/// immediately when no data or ring space is ready. Callers drive full-duplex
/// exchanges with TryWrite() and TryRead() and use PollControl() to sleep
/// between polls while still waking at once on Interrupt() or a closed peer
/// watch socket.
class Channel {
public:
  /// Opens a thunderbolt_stream device path (for example /dev/tbstream0) in
  /// non-blocking read/write mode.
  [[nodiscard]] static std::unique_ptr<Channel> Open(
      const std::string& device_path, std::string* error);

  /// Creates a connected pair of non-blocking channels backed by an AF_UNIX
  /// stream socket pair, for single-host tests without USB4 hardware.
  [[nodiscard]] static bool CreateLoopbackPair(std::unique_ptr<Channel>* first,
                                               std::unique_ptr<Channel>* second,
                                               std::string* error);

  ~Channel();
  Channel(const Channel&) = delete;
  Channel& operator=(const Channel&) = delete;

  [[nodiscard]] const std::string& path() const noexcept;

  /// Writes up to `bytes` without blocking. Returns bytes written (> 0), 0
  /// when the channel would block (EAGAIN/EWOULDBLOCK), or -1 on error.
  [[nodiscard]] std::ptrdiff_t TryWrite(const void* data, std::size_t bytes,
                                        std::string* error);

  /// Reads up to `bytes` without blocking. Returns bytes read (> 0), 0 when no
  /// bytes are ready yet (EAGAIN/EWOULDBLOCK), or -1 on EOF or error.
  [[nodiscard]] std::ptrdiff_t TryRead(void* data, std::size_t bytes,
                                       std::string* error);

  /// Waits up to `timeout_ms` milliseconds for Interrupt() or a closed `watch`
  /// socket. Does not poll the stream descriptor itself.
  [[nodiscard]] Wait PollControl(int timeout_ms, net::Socket watch,
                                 std::string* error);

  /// Marks the channel interrupted and wakes any PollControl() wait. Safe from
  /// any thread.
  void Interrupt() noexcept;

  [[nodiscard]] bool interrupted() const noexcept;

private:
  struct Impl;
  explicit Channel(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::platform::usb4_stream

#endif  // GUFO_PLATFORM_OS_USB4_STREAM_HPP_
