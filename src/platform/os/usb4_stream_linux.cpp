#include <fcntl.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstring>
#include <limits>
#include <utility>

#include "src/platform/os/usb4_stream.hpp"

namespace gufo::platform::usb4_stream {
namespace {

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

std::string Errno(const char* what, int code) {
  return std::string(what) + ": " + std::strerror(code);
}

}  // namespace

struct Channel::Impl {
  std::string path;
  int fd{-1};
  int wake{-1};
  bool is_socket{false};
  std::atomic<bool> interrupted{false};

  ~Impl() {
    if (fd >= 0) {
      ::close(fd);
    }
    if (wake >= 0) {
      ::close(wake);
    }
  }
};

Channel::Channel(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Channel::~Channel() = default;

std::unique_ptr<Channel> Channel::Open(const std::string& device_path,
                                       std::string* error) {
  if (device_path.empty()) {
    SetError(error, "USB4STREAM device path is empty");
    return nullptr;
  }
  const int fd = ::open(device_path.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC);
  if (fd < 0) {
    SetError(error, "open " + device_path + ": " + std::strerror(errno));
    return nullptr;
  }
  const int wake = ::eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  if (wake < 0) {
    const int saved = errno;
    ::close(fd);
    SetError(error, Errno("USB4STREAM wake eventfd", saved));
    return nullptr;
  }
  auto impl = std::make_unique<Impl>();
  impl->path = device_path;
  impl->fd = fd;
  impl->wake = wake;
  impl->is_socket = false;
  return std::unique_ptr<Channel>(new Channel(std::move(impl)));
}

bool Channel::CreateLoopbackPair(std::unique_ptr<Channel>* first,
                                 std::unique_ptr<Channel>* second,
                                 std::string* error) {
  if (first == nullptr || second == nullptr) {
    SetError(error, "USB4STREAM loopback output pointers are null");
    return false;
  }
  first->reset();
  second->reset();
  int fds[2] = {-1, -1};
  if (::socketpair(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0,
                   fds) != 0) {
    SetError(error, Errno("USB4STREAM loopback socketpair", errno));
    return false;
  }
  const int wake0 = ::eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  const int wake1 = ::eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  if (wake0 < 0 || wake1 < 0) {
    const int saved = errno;
    ::close(fds[0]);
    ::close(fds[1]);
    if (wake0 >= 0) {
      ::close(wake0);
    }
    if (wake1 >= 0) {
      ::close(wake1);
    }
    SetError(error, Errno("USB4STREAM loopback wake eventfd", saved));
    return false;
  }
  auto impl0 = std::make_unique<Impl>();
  impl0->path = "loopback:0";
  impl0->fd = fds[0];
  impl0->wake = wake0;
  impl0->is_socket = true;

  auto impl1 = std::make_unique<Impl>();
  impl1->path = "loopback:1";
  impl1->fd = fds[1];
  impl1->wake = wake1;
  impl1->is_socket = true;

  *first = std::unique_ptr<Channel>(new Channel(std::move(impl0)));
  *second = std::unique_ptr<Channel>(new Channel(std::move(impl1)));
  return true;
}

const std::string& Channel::path() const noexcept {
  return impl_->path;
}

std::ptrdiff_t Channel::TryWrite(const void* data, std::size_t bytes,
                                 std::string* error) {
  if (bytes == 0) {
    return 0;
  }
  const std::size_t capped =
      bytes > static_cast<std::size_t>(std::numeric_limits<ssize_t>::max())
          ? static_cast<std::size_t>(std::numeric_limits<ssize_t>::max())
          : bytes;
  for (;;) {
    const ssize_t n = impl_->is_socket
                          ? ::send(impl_->fd, data, capped, MSG_NOSIGNAL)
                          : ::write(impl_->fd, data, capped);
    if (n > 0) {
      return n;
    }
    if (n == 0) {
      SetError(error, "USB4STREAM write returned EOF");
      return -1;
    }
    if (errno == EINTR) {
      continue;
    }
    if (errno == EAGAIN || errno == EWOULDBLOCK) {
      return 0;
    }
    SetError(error, Errno("USB4STREAM write", errno));
    return -1;
  }
}

std::ptrdiff_t Channel::TryRead(void* data, std::size_t bytes,
                                std::string* error) {
  if (bytes == 0) {
    return 0;
  }
  const std::size_t capped =
      bytes > static_cast<std::size_t>(std::numeric_limits<ssize_t>::max())
          ? static_cast<std::size_t>(std::numeric_limits<ssize_t>::max())
          : bytes;
  for (;;) {
    const ssize_t n = impl_->is_socket ? ::recv(impl_->fd, data, capped, 0)
                                       : ::read(impl_->fd, data, capped);
    if (n > 0) {
      return n;
    }
    if (n == 0) {
      SetError(error, "USB4STREAM peer closed the stream");
      return -1;
    }
    if (errno == EINTR) {
      continue;
    }
    if (errno == EAGAIN || errno == EWOULDBLOCK) {
      return 0;
    }
    SetError(error, Errno("USB4STREAM read", errno));
    return -1;
  }
}

Wait Channel::PollControl(int timeout_ms, net::Socket watch,
                          std::string* error) {
  if (impl_->interrupted.load(std::memory_order_acquire)) {
    return Wait::kInterrupted;
  }
  pollfd descriptors[2] = {
      {.fd = impl_->wake, .events = POLLIN, .revents = 0},
      {.fd = watch, .events = POLLRDHUP, .revents = 0},
  };
  const nfds_t count = watch == net::kInvalidSocket ? 1 : 2;
  int ready = 0;
  do {
    ready = ::poll(descriptors, count, timeout_ms);
  } while (ready < 0 && errno == EINTR);
  if (ready < 0) {
    SetError(error, Errno("USB4STREAM control wait", errno));
    return Wait::kError;
  }
  if (impl_->interrupted.load(std::memory_order_acquire) ||
      descriptors[0].revents != 0) {
    return Wait::kInterrupted;
  }
  if (count == 2 && descriptors[1].revents != 0) {
    return Wait::kPeerClosed;
  }
  return Wait::kTimeout;
}

void Channel::Interrupt() noexcept {
  impl_->interrupted.store(true, std::memory_order_release);
  const std::uint64_t one = 1;
  (void)!::write(impl_->wake, &one, sizeof(one));
}

bool Channel::interrupted() const noexcept {
  return impl_->interrupted.load(std::memory_order_acquire);
}

}  // namespace gufo::platform::usb4_stream
