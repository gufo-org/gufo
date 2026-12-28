#include "src/platform/os/rdma.hpp"

namespace gufo::platform::rdma {

// libibverbs is Linux only: every RDMA link reports that it is unavailable.

namespace {
constexpr const char* kUnavailable = "RDMA links need Linux and libibverbs";

bool Unavailable(std::string* error) {
  if (error != nullptr) {
    *error = kUnavailable;
  }
  return false;
}
}  // namespace

void CloseDmabuf(int) noexcept {}

std::optional<std::uint64_t> LockedMemoryLimit() noexcept {
  return std::nullopt;
}

bool Available(std::string* error) {
  return Unavailable(error);
}

std::vector<int> InterruptCpus() {
  return {};
}

bool ListDevices(std::vector<DeviceInfo>* devices, std::string* error) {
  devices->clear();
  return Unavailable(error);
}

struct Device::Impl {};
struct CompletionQueue::Impl {};
struct QueuePair::Impl {};

Device::Device(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Device::~Device() = default;

const std::string& Device::name() const noexcept {
  static const std::string none;
  return none;
}

std::uint8_t Device::port() const noexcept {
  return 0;
}

int Device::gid_index() const noexcept {
  return 0;
}

const Gid& Device::gid() const noexcept {
  static const Gid none{};
  return none;
}

std::uint32_t Device::mtu() const noexcept {
  return 0;
}

LinkLayer Device::link_layer() const noexcept {
  return LinkLayer::kUnspecified;
}

bool Device::CheckEvents(std::string* error) {
  return Unavailable(error);
}

bool Device::LinkStopped() const noexcept {
  return false;
}

void Device::Touch() const noexcept {}

std::unique_ptr<Device> Device::Open(const std::string&, std::uint8_t, int,
                                     std::string* error) {
  (void)Unavailable(error);
  return nullptr;
}

Region::Region(std::byte* data, std::size_t bytes, void* registration,
               bool owned)
    : data_(data), bytes_(bytes), registration_(registration), owned_(owned) {}
Region::~Region() = default;
std::uint32_t Region::local_key() const noexcept {
  return 0;
}
std::uint32_t Region::remote_key() const noexcept {
  return 0;
}
std::unique_ptr<Region> Region::Register(Device&, std::size_t, bool,
                                         std::string* error) {
  (void)Unavailable(error);
  return nullptr;
}
std::unique_ptr<Region> Region::RegisterHost(Device&, void*, std::size_t, bool,
                                             std::string* error) {
  (void)Unavailable(error);
  return nullptr;
}
std::unique_ptr<Region> Region::RegisterDmabuf(Device&, int, std::uint64_t,
                                               std::size_t, std::uint64_t, bool,
                                               std::string* error) {
  (void)Unavailable(error);
  return nullptr;
}

CompletionQueue::CompletionQueue(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
CompletionQueue::~CompletionQueue() = default;
std::unique_ptr<CompletionQueue> CompletionQueue::Create(Device&, std::uint32_t,
                                                         std::string* error) {
  (void)Unavailable(error);
  return nullptr;
}
int CompletionQueue::Poll(Completion*, int, std::string* error) {
  return Unavailable(error) ? 0 : -1;
}
Wait CompletionQueue::Await(int, net::Socket, std::string* error) {
  (void)Unavailable(error);
  return Wait::kError;
}
void CompletionQueue::Interrupt() noexcept {}

QueuePair::QueuePair(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
QueuePair::~QueuePair() = default;
std::unique_ptr<QueuePair> QueuePair::Create(Device&, std::uint32_t,
                                             std::uint32_t,
                                             std::string* error) {
  (void)Unavailable(error);
  return nullptr;
}
std::unique_ptr<QueuePair> QueuePair::Create(Device&, CompletionQueue&,
                                             CompletionQueue&, std::uint32_t,
                                             std::uint32_t,
                                             std::string* error) {
  (void)Unavailable(error);
  return nullptr;
}
std::uint32_t QueuePair::number() const noexcept {
  return 0;
}
std::uint32_t QueuePair::packet_sequence() const noexcept {
  return 0;
}
bool QueuePair::Connect(const Peer&, std::string* error) {
  return Unavailable(error);
}
bool QueuePair::PostReceive(std::uint64_t, const Region&, std::size_t,
                            std::uint32_t, std::string* error) {
  return Unavailable(error);
}
bool QueuePair::PostReceive(std::uint64_t, std::string* error) {
  return Unavailable(error);
}
bool QueuePair::PostSend(std::uint64_t, const Region&, std::size_t,
                         std::uint32_t, std::string* error,
                         std::optional<std::uint32_t>) {
  return Unavailable(error);
}
bool QueuePair::PostWrite(std::uint64_t, const Region&, std::size_t,
                          std::uint32_t, std::uint64_t, std::uint32_t,
                          std::string* error, std::optional<std::uint32_t>) {
  return Unavailable(error);
}
int QueuePair::PollSend(Completion*, int, std::string* error) {
  return Unavailable(error) ? 0 : -1;
}
int QueuePair::PollReceive(Completion*, int, std::string* error) {
  return Unavailable(error) ? 0 : -1;
}
Wait QueuePair::WaitReceive(int, net::Socket, std::string* error) {
  (void)Unavailable(error);
  return Wait::kError;
}
void QueuePair::Interrupt() noexcept {}
bool QueuePair::CheckEvents(std::string* error) {
  return Unavailable(error);
}

}  // namespace gufo::platform::rdma
