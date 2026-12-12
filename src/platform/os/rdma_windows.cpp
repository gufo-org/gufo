#include "src/platform/os/rdma.hpp"

namespace gufo::platform::rdma {

// libibverbs is Linux only: every RDMA link reports that it is unavailable.

namespace {
constexpr const char* kUnavailable = "RDMA links need Linux and libibverbs";
}

struct Device::Impl {};
struct QueuePair::Impl {};

Device::Device(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Device::~Device() = default;

const Gid& Device::gid() const noexcept {
  static const Gid none{};
  return none;
}

std::uint32_t Device::mtu() const noexcept {
  return 0;
}

std::unique_ptr<Device> Device::Open(const std::string&, std::uint8_t, int,
                                     std::string* error) {
  if (error != nullptr) {
    *error = kUnavailable;
  }
  return nullptr;
}

Region::Region(std::byte* data, std::size_t bytes, void* registration)
    : data_(data), bytes_(bytes), registration_(registration) {}
Region::~Region() = default;
std::uint32_t Region::local_key() const noexcept {
  return 0;
}
std::uint32_t Region::remote_key() const noexcept {
  return 0;
}
std::unique_ptr<Region> Region::Register(Device&, std::size_t, bool,
                                         std::string* error) {
  if (error != nullptr) {
    *error = kUnavailable;
  }
  return nullptr;
}

QueuePair::QueuePair(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
QueuePair::~QueuePair() = default;
std::unique_ptr<QueuePair> QueuePair::Create(Device&, std::uint32_t,
                                             std::uint32_t,
                                             std::string* error) {
  if (error != nullptr) {
    *error = kUnavailable;
  }
  return nullptr;
}
std::uint32_t QueuePair::number() const noexcept {
  return 0;
}
std::uint32_t QueuePair::packet_sequence() const noexcept {
  return 0;
}
bool QueuePair::Connect(const Peer&, std::string* error) {
  if (error != nullptr) {
    *error = kUnavailable;
  }
  return false;
}
bool QueuePair::PostReceive(std::uint64_t, const Region&, std::size_t,
                            std::uint32_t, std::string* error) {
  return Connect({}, error);
}
bool QueuePair::PostSend(std::uint64_t, const Region&, std::size_t,
                         std::uint32_t, std::string* error) {
  return Connect({}, error);
}
bool QueuePair::PostWrite(std::uint64_t, const Region&, std::size_t,
                          std::uint32_t, std::uint64_t, std::uint32_t,
                          std::string* error) {
  return Connect({}, error);
}
int QueuePair::PollSend(Completion*, int, std::string* error) {
  return Connect({}, error) ? 0 : -1;
}
int QueuePair::PollReceive(Completion*, int, std::string* error) {
  return Connect({}, error) ? 0 : -1;
}
Wait QueuePair::WaitReceive(int, net::Socket, std::string* error) {
  (void)Connect({}, error);
  return Wait::kError;
}
void QueuePair::Interrupt() noexcept {}

}  // namespace gufo::platform::rdma
