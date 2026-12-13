#include "src/platform/os/usb4_stream.hpp"

namespace gufo::platform::usb4_stream {

// thunderbolt_stream is Linux only: every USB4STREAM call reports that it is
// unavailable on Windows.

namespace {

constexpr const char* kUnavailable =
    "USB4STREAM links need Linux and the thunderbolt_stream driver";

bool Unavailable(std::string* error) {
  if (error != nullptr) {
    *error = kUnavailable;
  }
  return false;
}

}  // namespace

struct Channel::Impl {};

Channel::Channel(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Channel::~Channel() = default;

std::unique_ptr<Channel> Channel::Open(const std::string&, std::string* error) {
  (void)Unavailable(error);
  return nullptr;
}

bool Channel::CreateLoopbackPair(std::unique_ptr<Channel>* first,
                                 std::unique_ptr<Channel>* second,
                                 std::string* error) {
  if (first != nullptr) {
    first->reset();
  }
  if (second != nullptr) {
    second->reset();
  }
  return Unavailable(error);
}

const std::string& Channel::path() const noexcept {
  static const std::string none;
  return none;
}

std::ptrdiff_t Channel::TryWrite(const void*, std::size_t, std::string* error) {
  return Unavailable(error) ? 0 : -1;
}

std::ptrdiff_t Channel::TryRead(void*, std::size_t, std::string* error) {
  return Unavailable(error) ? 0 : -1;
}

Wait Channel::PollControl(int, net::Socket, std::string* error) {
  (void)Unavailable(error);
  return Wait::kError;
}

void Channel::Interrupt() noexcept {}

bool Channel::interrupted() const noexcept {
  return false;
}

}  // namespace gufo::platform::usb4_stream
