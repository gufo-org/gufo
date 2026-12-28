#include <arpa/inet.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "src/platform/os/library.hpp"
#include "src/platform/os/os_info.hpp"
#include "src/platform/os/rdma.hpp"
#include "src/platform/os/rdma_abi.hpp"

namespace gufo::platform::rdma {

using namespace abi;  // NOLINT(google-build-using-namespace)

namespace {

/// The libibverbs entry points, loaded once per process.
struct Verbs {
  Library library{"libibverbs.so.1"};
#define GUFO_VERB(name, ...)                             \
  std::add_pointer_t<__VA_ARGS__> name =                 \
      reinterpret_cast<std::add_pointer_t<__VA_ARGS__>>( \
          library.Symbol("ibv_" #name))
  GUFO_VERB(get_device_list, ibv_device**(int*));
  GUFO_VERB(free_device_list, void(ibv_device**));
  GUFO_VERB(get_device_name, const char*(ibv_device*));
  GUFO_VERB(open_device, ibv_context*(ibv_device*));
  GUFO_VERB(close_device, int(ibv_context*));
  GUFO_VERB(query_device, int(ibv_context*, ibv_device_attr*));
  GUFO_VERB(query_port, int(ibv_context*, std::uint8_t, ibv_port_attr*));
  GUFO_VERB(query_gid, int(ibv_context*, std::uint8_t, int, void*));
  GUFO_VERB(get_async_event, int(ibv_context*, ibv_async_event*));
  GUFO_VERB(ack_async_event, void(ibv_async_event*));
  GUFO_VERB(alloc_pd, ibv_pd*(ibv_context*));
  GUFO_VERB(dealloc_pd, int(ibv_pd*));
  GUFO_VERB(reg_mr, ibv_mr*(ibv_pd*, void*, std::size_t, int));
  GUFO_VERB(dereg_mr, int(ibv_mr*));
  GUFO_VERB(create_comp_channel, ibv_comp_channel*(ibv_context*));
  GUFO_VERB(destroy_comp_channel, int(ibv_comp_channel*));
  GUFO_VERB(create_cq,
            ibv_cq*(ibv_context*, int, void*, ibv_comp_channel*, int));
  GUFO_VERB(destroy_cq, int(ibv_cq*));
  GUFO_VERB(get_cq_event, int(ibv_comp_channel*, ibv_cq**, void**));
  GUFO_VERB(ack_cq_events, void(ibv_cq*, unsigned int));
  GUFO_VERB(create_qp, ibv_qp*(ibv_pd*, ibv_qp_init_attr*));
  GUFO_VERB(destroy_qp, int(ibv_qp*));
  GUFO_VERB(modify_qp, int(ibv_qp*, ibv_qp_attr*, int));
#undef GUFO_VERB
  // Newer than the rest: absent before rdma-core 34 (IBVERBS_1.12) and 32
  // (IBVERBS_1.11). Without them DMA-BUF registration fails and GID types
  // read as InfiniBand.
  std::add_pointer_t<ibv_mr*(ibv_pd*, std::uint64_t, std::size_t, std::uint64_t,
                             int, int)>
      reg_dmabuf_mr = Optional<decltype(reg_dmabuf_mr)>("ibv_reg_dmabuf_mr");
  std::add_pointer_t<int(ibv_context*, std::uint32_t, std::uint32_t,
                         ibv_gid_entry*, std::uint32_t, std::size_t)>
      query_gid_ex = Optional<decltype(query_gid_ex)>("_ibv_query_gid_ex");
  // Only names failed work requests in messages.
  std::add_pointer_t<const char*(int)> wc_status_str =
      Optional<decltype(wc_status_str)>("ibv_wc_status_str");

  template<typename Pointer>
  Pointer Optional(const char* name) const {
    try {
      return reinterpret_cast<Pointer>(library.Symbol(name));
    } catch (const LibraryError&) {
      return nullptr;
    }
  }
};

const Verbs* LoadVerbs(std::string* error) {
  static std::once_flag once;
  // Never unloaded: a device or region that outlives static destruction
  // still calls into the library.
  static Verbs* verbs = nullptr;
  static std::string failure;
  std::call_once(once, [] {
    try {
      verbs = new Verbs();
    } catch (const std::exception& exception) {
      failure =
          std::string("RDMA needs libibverbs (rdma-core): ") + exception.what();
    }
  });
  if (verbs == nullptr && error != nullptr) {
    *error = failure;
  }
  return verbs;
}

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

std::string Errno(const char* operation, int code) {
  return std::string(operation) + ": " + std::strerror(code);
}

/// A struct libibverbs fills, with room for fields a newer library adds.
template<typename T>
struct Filled {
  T value{};
  std::uint8_t headroom[256]{};
};

LinkLayer ToLinkLayer(std::uint8_t value) {
  switch (value) {
    case kLinkLayerInfiniBand:
      return LinkLayer::kInfiniBand;
    case kLinkLayerEthernet:
      return LinkLayer::kEthernet;
    default:
      return LinkLayer::kUnspecified;
  }
}

/// Reads `port` of an open device, with its set GID entries when `gids`.
bool QueryPort(const Verbs& verbs, ibv_context* context, std::uint8_t port,
               bool gids, PortInfo* info, std::string* error) {
  Filled<ibv_port_attr> attributes;
  if (const int result = verbs.query_port(context, port, &attributes.value);
      result != 0) {
    SetError(error, Errno("RDMA port query", result));
    return false;
  }
  info->number = port;
  info->active = attributes.value.state == kPortActive;
  info->mtu = static_cast<std::uint32_t>(attributes.value.active_mtu);
  info->link_layer = ToLinkLayer(attributes.value.link_layer);
  info->gids.clear();
  for (int index = 0; gids && index < attributes.value.gid_tbl_len; ++index) {
    GidEntry entry;
    entry.index = static_cast<std::uint32_t>(index);
    if (verbs.query_gid_ex != nullptr) {
      ibv_gid_entry found{};
      // Unset entries fail with ENODATA.
      if (verbs.query_gid_ex(context, port, entry.index, &found, 0,
                             sizeof(found)) != 0) {
        continue;
      }
      std::memcpy(entry.gid.data(), found.gid, entry.gid.size());
      entry.type = found.gid_type == kGidTypeRoceV2   ? GidType::kRoceV2
                   : found.gid_type == kGidTypeRoceV1 ? GidType::kRoceV1
                                                      : GidType::kInfiniBand;
    } else if (verbs.query_gid(context, port, index, entry.gid.data()) != 0) {
      continue;
    }
    if (entry.gid != Gid{}) {
      info->gids.push_back(entry);
    }
  }
  return true;
}

bool SetNonBlocking(int fd) {
  const int flags = ::fcntl(fd, F_GETFL);
  return flags >= 0 && ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
}

const char* EventName(int type) {
  switch (type) {
    case kEventQpFatal:
      return "fatal error";
    case kEventQpRequestError:
      return "invalid request";
    case kEventQpAccessError:
      return "access violation";
    default:
      return "error";
  }
}

}  // namespace

void CloseDmabuf(int fd) noexcept {
  if (fd >= 0) {
    (void)::close(fd);
  }
}

std::optional<std::uint64_t> LockedMemoryLimit() noexcept {
  rlimit limit{};
  if (::getrlimit(RLIMIT_MEMLOCK, &limit) != 0 ||
      limit.rlim_cur == RLIM_INFINITY) {
    return std::nullopt;
  }
  return static_cast<std::uint64_t>(limit.rlim_cur);
}

bool Available(std::string* error) {
  return LoadVerbs(error) != nullptr;
}

namespace {

// The CPUs of a sysfs or procfs CPU list such as "0-7,16-23".
std::vector<int> ReadCpuList(const std::filesystem::path& path) {
  std::vector<int> out;
  std::ifstream in(path);
  std::string text;
  if (!std::getline(in, text))
    return out;
  std::size_t at = 0;
  while (at < text.size()) {
    char* end = nullptr;
    const long first = std::strtol(text.c_str() + at, &end, 10);
    if (end == text.c_str() + at)
      break;
    long last = first;
    at = static_cast<std::size_t>(end - text.c_str());
    if (at < text.size() && text[at] == '-') {
      last = std::strtol(text.c_str() + at + 1, &end, 10);
      at = static_cast<std::size_t>(end - text.c_str());
    }
    for (long c = std::max(first, 0L); c <= last && c < 4096; ++c)
      out.push_back(static_cast<int>(c));
    if (at >= text.size() || text[at] != ',')
      break;
    ++at;
  }
  return out;
}

// The PCI function behind a verbs device, the nearest ancestor of its sysfs
// device with MSI interrupts; empty without one.
std::filesystem::path PciFunction(const std::filesystem::path& device) {
  namespace fs = std::filesystem;
  std::error_code ec;
  fs::path at = fs::canonical(device / "device", ec);
  while (!ec && !at.empty() && at != at.root_path() &&
         !fs::exists(at / "msi_irqs", ec))
    at = at.parent_path();
  return ec || at == at.root_path() ? fs::path() : at;
}

}  // namespace

std::vector<int> InterruptCpus() {
  namespace fs = std::filesystem;
  std::vector<int> cpus;
  std::error_code ec;
  for (const auto& entry :
       fs::directory_iterator("/sys/class/infiniband", ec)) {
    const fs::path at = PciFunction(entry.path());
    if (at.empty())
      continue;
    for (const auto& irq : fs::directory_iterator(at / "msi_irqs", ec)) {
      const auto list =
          ReadCpuList(fs::path("/proc/irq") / irq.path().filename() /
                      "effective_affinity_list");
      // A wide list is no placement.
      if (list.size() <= 2)
        cpus.insert(cpus.end(), list.begin(), list.end());
    }
  }
  std::vector<int> siblings;
  for (const int cpu : cpus) {
    const auto list =
        ReadCpuList("/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                    "/topology/thread_siblings_list");
    siblings.insert(siblings.end(), list.begin(), list.end());
  }
  cpus.insert(cpus.end(), siblings.begin(), siblings.end());
  std::sort(cpus.begin(), cpus.end());
  cpus.erase(std::unique(cpus.begin(), cpus.end()), cpus.end());
  return cpus;
}

namespace {

/// The device's node description from sysfs, without its trailing newline.
std::string ReadNodeDesc(const std::string& name) {
  std::ifstream in("/sys/class/infiniband/" + name + "/node_desc");
  std::string text;
  std::getline(in, text);
  while (!text.empty() &&
         (text.back() == '\n' || text.back() == ' ' || text.back() == '\0')) {
    text.pop_back();
  }
  return text;
}

}  // namespace

bool ListDevices(std::vector<DeviceInfo>* devices, std::string* error) {
  devices->clear();
  const Verbs* verbs = LoadVerbs(error);
  if (verbs == nullptr) {
    return false;
  }
  int count = 0;
  errno = 0;
  ibv_device** list = verbs->get_device_list(&count);
  if (list == nullptr) {
    // ENOSYS: the kernel has no verbs support, so the host has no devices.
    if (errno == ENOSYS || errno == 0) {
      return true;
    }
    SetError(error, Errno("RDMA device list", errno));
    return false;
  }
  // A device that cannot be opened or queried keeps its reason and does not
  // hide the others.
  for (int at = 0; at < count; ++at) {
    const char* name = verbs->get_device_name(list[at]);
    DeviceInfo info;
    info.name = name != nullptr ? name : "?";
    info.node_desc = ReadNodeDesc(info.name);
    ibv_context* context = verbs->open_device(list[at]);
    if (context == nullptr) {
      info.error = Errno(("RDMA device " + info.name).c_str(), errno);
      devices->push_back(std::move(info));
      continue;
    }
    Filled<ibv_device_attr> attributes;
    if (const int result = verbs->query_device(context, &attributes.value);
        result != 0) {
      info.error =
          Errno(("RDMA device " + info.name + " query").c_str(), result);
    }
    for (std::uint8_t port = 1;
         info.error.empty() && port <= attributes.value.phys_port_cnt &&
         port != 0;
         ++port) {
      PortInfo port_info;
      if (QueryPort(*verbs, context, port, true, &port_info, &info.error)) {
        info.ports.push_back(std::move(port_info));
      }
    }
    verbs->close_device(context);
    devices->push_back(std::move(info));
  }
  verbs->free_device_list(list);
  return true;
}

struct Device::Impl {
  const Verbs* verbs{nullptr};
  ibv_context* context{nullptr};
  ibv_pd* pd{nullptr};
  std::string name;
  std::uint8_t port{1};
  int gid_index{0};
  Gid gid{};
  std::uint32_t mtu{0};
  LinkLayer link_layer{LinkLayer::kUnspecified};
  // The PCI function's configuration space, for Touch; -1 without one.
  int pci_config{-1};

  // What the asynchronous events reported, under `events_mutex`.
  std::mutex events_mutex;
  bool port_down{false};
  bool device_lost{false};
  // Entries leave with their queue pair, whose number the device may reuse.
  std::unordered_map<std::uint32_t, const char*> failed_queue_pairs;
  // Completion queues that overran; they deliver nothing more.
  std::unordered_set<const ibv_cq*> failed_cqs;
  // Counts recorded failures, so a wait skips the lock and the event read
  // while nothing failed since its last check.
  std::atomic<std::uint64_t> failures{0};
  // A work request completed flushed or out of retries, or a queue pair could
  // not be created or was not connected (Device::LinkStopped).
  std::atomic<bool> link_stopped{false};

  /// Records a verb's errno: ENOTCONN means the driver stopped the link.
  void NoteErrno(int code) noexcept {
    if (code == ENOTCONN) {
      link_stopped.store(true, std::memory_order_release);
    }
  }

  ~Impl() {
    if (pci_config >= 0) {
      ::close(pci_config);
    }
    if (pd != nullptr) {
      verbs->dealloc_pd(pd);
    }
    if (context != nullptr) {
      verbs->close_device(context);
    }
  }

  [[nodiscard]] int event_fd() const noexcept { return context->async_fd; }

  /// Reads and acknowledges every pending event, under `events_mutex`. Each
  /// one is acknowledged at once: destroying a queue pair waits for its
  /// events' acknowledgements.
  void DrainLocked() {
    for (;;) {
      ibv_async_event event{};
      if (verbs->get_async_event(context, &event) != 0) {
        return;  // none pending: the descriptor is non-blocking
      }
      switch (event.event_type) {
        case kEventPortError:
          if (event.element.port_num == port) {
            port_down = true;
            failures.fetch_add(1, std::memory_order_release);
          }
          break;
        case kEventPortActive:
          port_down = port_down && event.element.port_num != port;
          break;
        case kEventDeviceFatal:
          device_lost = true;
          failures.fetch_add(1, std::memory_order_release);
          break;
        case kEventCqError:
          failed_cqs.insert(event.element.cq);
          failures.fetch_add(1, std::memory_order_release);
          break;
        case kEventQpFatal:
        case kEventQpRequestError:
        case kEventQpAccessError:
          failed_queue_pairs.emplace(event.element.qp->qp_num,
                                     EventName(event.event_type));
          failures.fetch_add(1, std::memory_order_release);
          break;
        default:
          break;
      }
      verbs->ack_async_event(&event);
    }
  }

  /// The failure the events reported, under `events_mutex`: the device's,
  /// or `queue_pair`'s when given.
  bool HealthyLocked(std::optional<std::uint32_t> queue_pair,
                     std::string* error) const {
    if (device_lost) {
      SetError(error, "RDMA device " + name + " reported a fatal error");
      return false;
    }
    if (port_down) {
      SetError(error, "RDMA device " + name + " port " + std::to_string(port) +
                          " went down: the link is lost");
      return false;
    }
    if (queue_pair.has_value()) {
      if (const auto found = failed_queue_pairs.find(*queue_pair);
          found != failed_queue_pairs.end()) {
        SetError(error, "RDMA queue pair " + std::to_string(*queue_pair) +
                            " on " + name + " reported " + found->second);
        return false;
      }
    }
    return true;
  }

  bool Check(std::optional<std::uint32_t> queue_pair, std::string* error) {
    std::lock_guard lock(events_mutex);
    DrainLocked();
    return HealthyLocked(queue_pair, error);
  }

  /// Whether completion queue `cq` and every queue pair attached to it are
  /// healthy, under `events_mutex`.
  bool HealthyForLocked(const ibv_cq* cq,
                        const std::vector<std::uint32_t>& queue_pairs,
                        std::string* error) const {
    if (!HealthyLocked(std::nullopt, error)) {
      return false;
    }
    if (failed_cqs.contains(cq)) {
      SetError(error, "RDMA completion queue on " + name +
                          " overran: completions were lost");
      return false;
    }
    for (const std::uint32_t queue_pair : queue_pairs) {
      if (!HealthyLocked(queue_pair, error)) {
        return false;
      }
    }
    return true;
  }
};

Device::Device(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Device::~Device() = default;

const std::string& Device::name() const noexcept {
  return impl_->name;
}

std::uint8_t Device::port() const noexcept {
  return impl_->port;
}

int Device::gid_index() const noexcept {
  return impl_->gid_index;
}

const Gid& Device::gid() const noexcept {
  return impl_->gid;
}

std::uint32_t Device::mtu() const noexcept {
  return impl_->mtu;
}

LinkLayer Device::link_layer() const noexcept {
  return impl_->link_layer;
}

bool Device::CheckEvents(std::string* error) {
  return impl_->Check(std::nullopt, error);
}

bool Device::LinkStopped() const noexcept {
  return impl_->link_stopped.load(std::memory_order_acquire);
}

void Device::Touch() const noexcept {
  std::uint32_t id = 0;
  if (impl_->pci_config >= 0 &&
      ::pread(impl_->pci_config, &id, sizeof(id), 0) !=
          static_cast<ssize_t>(sizeof(id))) {
    ::close(std::exchange(impl_->pci_config, -1));
  }
}

std::unique_ptr<Device> Device::Open(const std::string& name, std::uint8_t port,
                                     int gid_index, std::string* error) {
  const Verbs* verbs = LoadVerbs(error);
  if (verbs == nullptr) {
    return nullptr;
  }
  if (gid_index < 0 || gid_index > 255) {
    SetError(error, "RDMA GID index " + std::to_string(gid_index) +
                        " is out of range (0-255)");
    return nullptr;
  }
  auto impl = std::make_unique<Impl>();
  impl->verbs = verbs;
  impl->name = name;
  impl->port = port;
  impl->gid_index = gid_index;
  int count = 0;
  errno = 0;
  ibv_device** devices = verbs->get_device_list(&count);
  // ENOSYS: no kernel verbs support, so no device by any name.
  if (devices == nullptr && errno != ENOSYS && errno != 0) {
    SetError(error, Errno("RDMA device list", errno));
    return nullptr;
  }
  std::string names;
  bool listed = false;
  int open_errno = 0;
  for (int at = 0; devices != nullptr && at < count && impl->context == nullptr;
       ++at) {
    const char* found = verbs->get_device_name(devices[at]);
    if (found != nullptr && name == found) {
      listed = true;
      impl->context = verbs->open_device(devices[at]);
      open_errno = errno;
    }
    names += std::string(names.empty() ? "" : ", ") +
             (found != nullptr ? found : "?");
  }
  if (devices != nullptr) {
    verbs->free_device_list(devices);
  }
  if (impl->context == nullptr) {
    SetError(error, !listed
                        ? "RDMA device " + name + " not found (have: " +
                              (names.empty() ? "none" : names) + ")"
                        : Errno(("RDMA device " + name).c_str(), open_errno));
    return nullptr;
  }
  PortInfo info;
  if (!QueryPort(*verbs, impl->context, port, false, &info, error)) {
    return nullptr;
  }
  if (!info.active) {
    SetError(error, "RDMA device " + name + " port " + std::to_string(port) +
                        " is not active");
    return nullptr;
  }
  impl->mtu = info.mtu;
  impl->link_layer = info.link_layer;
  if (verbs->query_gid(impl->context, port, gid_index, impl->gid.data()) != 0) {
    SetError(error, "RDMA device " + name + " has no GID " +
                        std::to_string(gid_index));
    return nullptr;
  }
  if (impl->gid == Gid{}) {
    SetError(error, "RDMA device " + name + " GID " +
                        std::to_string(gid_index) + " is empty");
    return nullptr;
  }
  // Events are read whenever the descriptor is readable, never blocking.
  if (!SetNonBlocking(impl->event_fd())) {
    SetError(error, Errno("RDMA event descriptor", errno));
    return nullptr;
  }
  impl->pd = verbs->alloc_pd(impl->context);
  if (impl->pd == nullptr) {
    SetError(error, Errno("RDMA protection domain", errno));
    return nullptr;
  }
  if (const auto function =
          PciFunction(std::filesystem::path("/sys/class/infiniband") / name);
      !function.empty()) {
    impl->pci_config =
        ::open((function / "config").c_str(), O_RDONLY | O_CLOEXEC);
  }
  return std::unique_ptr<Device>(new Device(std::move(impl)));
}

namespace {

int Access(bool remote_write) {
  return static_cast<int>(kAccessLocalWrite |
                          (remote_write ? kAccessRemoteWrite : 0U));
}

}  // namespace

Region::Region(std::byte* data, std::size_t bytes, void* registration,
               bool owned)
    : data_(data), bytes_(bytes), registration_(registration), owned_(owned) {}

Region::~Region() {
  const Verbs* verbs = LoadVerbs(nullptr);
  if (verbs != nullptr && registration_ != nullptr) {
    verbs->dereg_mr(static_cast<ibv_mr*>(registration_));
  }
  if (owned_) {
    std::free(data_);
  }
}

std::uint32_t Region::local_key() const noexcept {
  return static_cast<const ibv_mr*>(registration_)->lkey;
}

std::uint32_t Region::remote_key() const noexcept {
  return static_cast<const ibv_mr*>(registration_)->rkey;
}

std::unique_ptr<Region> Region::Register(Device& device, std::size_t bytes,
                                         bool remote_write,
                                         std::string* error) {
  constexpr std::size_t kPage = 4096;
  const std::size_t rounded =
      (std::max<std::size_t>(bytes, 1) + kPage - 1) / kPage * kPage;
  auto* data = static_cast<std::byte*>(std::aligned_alloc(kPage, rounded));
  if (data == nullptr) {
    SetError(error, "RDMA buffer allocation failed");
    return nullptr;
  }
  std::memset(data, 0, rounded);
  const auto& impl = device.impl();
  ibv_mr* registration =
      impl.verbs->reg_mr(impl.pd, data, rounded, Access(remote_write));
  if (registration == nullptr) {
    SetError(error, Errno("RDMA memory registration", errno) +
                        " (check the locked-memory limit)");
    std::free(data);
    return nullptr;
  }
  return std::unique_ptr<Region>(new Region(data, bytes, registration, true));
}

std::unique_ptr<Region> Region::RegisterHost(Device& device, void* data,
                                             std::size_t bytes,
                                             bool remote_write,
                                             std::string* error) {
  if (data == nullptr || bytes == 0) {
    SetError(error, "RDMA host registration needs memory");
    return nullptr;
  }
  const auto& impl = device.impl();
  ibv_mr* registration =
      impl.verbs->reg_mr(impl.pd, data, bytes, Access(remote_write));
  if (registration == nullptr) {
    SetError(error, Errno("RDMA memory registration", errno) +
                        " (check the locked-memory limit)");
    return nullptr;
  }
  return std::unique_ptr<Region>(
      new Region(static_cast<std::byte*>(data), bytes, registration, false));
}

std::unique_ptr<Region> Region::RegisterDmabuf(
    Device& device, int fd, std::uint64_t offset, std::size_t bytes,
    std::uint64_t address, bool remote_write, std::string* error) {
  const auto& impl = device.impl();
  if (impl.verbs->reg_dmabuf_mr == nullptr) {
    SetError(error,
             "RDMA DMA-BUF registration needs libibverbs from rdma-core 34 "
             "or newer");
    return nullptr;
  }
  if (fd < 0 || bytes == 0) {
    SetError(error, "RDMA DMA-BUF registration needs a descriptor and bytes");
    return nullptr;
  }
  ibv_mr* registration = impl.verbs->reg_dmabuf_mr(
      impl.pd, offset, bytes, address, fd, Access(remote_write));
  if (registration == nullptr) {
    SetError(error, Errno(("RDMA DMA-BUF registration on " + impl.name).c_str(),
                          errno));
    return nullptr;
  }
  return std::unique_ptr<Region>(new Region(
      reinterpret_cast<std::byte*>(static_cast<std::uintptr_t>(address)), bytes,
      registration, false));
}

struct CompletionQueue::Impl {
  const Verbs* verbs{nullptr};
  Device::Impl* device{nullptr};
  ibv_comp_channel* channel{nullptr};
  ibv_cq* cq{nullptr};
  int wake{-1};
  std::uint32_t unacknowledged_events{0};
  bool armed{false};
  std::atomic<bool> interrupted{false};
  // The queue pairs posting to this queue, under the device's events_mutex.
  std::vector<std::uint32_t> queue_pairs;
  // A failed completion found behind good ones in one poll, reported by the
  // next poll so the good ones are not lost.
  std::optional<std::string> deferred_failure;

  // The device's failure count when this queue was last found healthy.
  std::uint64_t checked_failures{~std::uint64_t{0}};

  /// Reads the device's pending events; false with `error` when the device,
  /// this queue or one of its queue pairs failed.
  bool Check(std::string* error) {
    std::lock_guard lock(device->events_mutex);
    device->DrainLocked();
    const std::uint64_t seen = device->failures.load(std::memory_order_acquire);
    if (!device->HealthyForLocked(cq, queue_pairs, error)) {
      return false;
    }
    checked_failures = seen;
    return true;
  }

  /// Check, skipped while no failure was recorded since the last one: a
  /// pending event leaves the descriptor readable for the wait to see.
  bool CheckIfFailed(std::string* error) {
    return device->failures.load(std::memory_order_acquire) ==
               checked_failures ||
           Check(error);
  }

  ~Impl() {
    if (cq != nullptr) {
      if (unacknowledged_events != 0) {
        verbs->ack_cq_events(cq, unacknowledged_events);
      }
      verbs->destroy_cq(cq);
      // A later queue may reuse the address.
      std::lock_guard lock(device->events_mutex);
      device->failed_cqs.erase(cq);
    }
    if (channel != nullptr) {
      verbs->destroy_comp_channel(channel);
    }
    if (wake >= 0) {
      ::close(wake);
    }
  }

  int Poll(Completion* out, int max, std::string* error) {
    if (deferred_failure.has_value()) {
      SetError(error, *deferred_failure);
      return -1;
    }
    ibv_wc completions[16];
    max = std::clamp(max, 0, 16);
    const int found =
        max == 0 ? 0 : cq->context->ops.poll_cq(cq, max, completions);
    if (found < 0) {
      SetError(error, "RDMA completion queue poll failed");
      return -1;
    }
    for (int at = 0; at < found; ++at) {
      const auto& completion = completions[at];
      if (completion.status != 0) {
        if (completion.status == kStatusWorkRequestFlushed ||
            completion.status == kStatusRetryExceeded) {
          device->link_stopped.store(true, std::memory_order_release);
        }
        const char* status = verbs->wc_status_str != nullptr
                                 ? verbs->wc_status_str(completion.status)
                                 : nullptr;
        std::string message =
            "RDMA work request " + std::to_string(completion.wr_id) +
            " on queue pair " + std::to_string(completion.qp_num) +
            " failed: " + (status != nullptr ? status : "error") + " (status " +
            std::to_string(completion.status) + ", vendor error " +
            std::to_string(completion.vendor_err) + ")";
        std::string reason;
        if (!device->Check(completion.qp_num, &reason)) {
          message += ": " + reason;
        }
        deferred_failure = std::move(message);
        if (at != 0) {
          return at;  // the failure follows on the next poll
        }
        SetError(error, *deferred_failure);
        return -1;
      }
      Completion& result = out[at];
      result = Completion{};
      result.id = completion.wr_id;
      result.bytes = completion.byte_len;
      result.receive = (completion.opcode & kCompletionReceive) != 0;
      result.queue_pair = completion.qp_num;
      switch (completion.opcode) {
        case kCompletionSend:
          result.kind = CompletionKind::kSend;
          break;
        case kCompletionWrite:
          result.kind = CompletionKind::kWrite;
          break;
        case kCompletionReceive:
          result.kind = CompletionKind::kReceive;
          break;
        case kCompletionReceiveWriteWithImmediate:
          result.kind = CompletionKind::kReceiveWrite;
          break;
        default:
          result.kind = CompletionKind::kOther;
          break;
      }
      if ((completion.wc_flags & kCompletionWithImmediate) != 0) {
        result.immediate = ntohl(completion.imm_data);
      }
    }
    return found;
  }

  Wait Await(int timeout_ms, net::Socket watch, std::string* error) {
    if (interrupted.load(std::memory_order_acquire)) {
      return Wait::kInterrupted;
    }
    // An event another waiter read before this wait leaves no readable
    // descriptor behind, but counts a failure.
    if (!CheckIfFailed(error)) {
      return Wait::kError;
    }
    // Arm first, then the caller's next poll sees anything that completed
    // before the notification was armed.
    if (!armed) {
      if (const int result = cq->context->ops.req_notify_cq(cq, 0);
          result != 0) {
        SetError(error, Errno("RDMA completion notification", result));
        return Wait::kError;
      }
      armed = true;
      return Wait::kCompletion;  // poll once more before sleeping
    }
    pollfd descriptors[4] = {
        {.fd = channel->fd, .events = POLLIN, .revents = 0},
        {.fd = wake, .events = POLLIN, .revents = 0},
        {.fd = device->event_fd(), .events = POLLIN, .revents = 0},
        {.fd = watch, .events = POLLRDHUP, .revents = 0},
    };
    const nfds_t count = watch == net::kInvalidSocket ? 3 : 4;
    int ready = 0;
    do {
      ready = ::poll(descriptors, count, timeout_ms);
    } while (ready < 0 && errno == EINTR);
    if (ready < 0) {
      SetError(error, Errno("RDMA wait", errno));
      return Wait::kError;
    }
    if (interrupted.load(std::memory_order_acquire) ||
        descriptors[1].revents != 0) {
      return Wait::kInterrupted;
    }
    if (descriptors[2].revents != 0 && !Check(error)) {
      return Wait::kError;
    }
    if (descriptors[0].revents != 0) {
      ibv_cq* event_cq = nullptr;
      void* context = nullptr;
      if (verbs->get_cq_event(channel, &event_cq, &context) == 0) {
        // Acknowledging takes a lock in libibverbs; batch it.
        if (++unacknowledged_events >= 64) {
          verbs->ack_cq_events(cq, unacknowledged_events);
          unacknowledged_events = 0;
        }
        armed = false;
      }
      return Wait::kCompletion;
    }
    if (count == 4 && descriptors[3].revents != 0) {
      return Wait::kPeerClosed;
    }
    // A harmless device event wakes the caller to poll once more.
    return ready == 0 ? Wait::kTimeout : Wait::kCompletion;
  }

  void Interrupt() noexcept {
    interrupted.store(true, std::memory_order_release);
    const std::uint64_t one = 1;
    (void)!::write(wake, &one, sizeof(one));
  }
};

CompletionQueue::CompletionQueue(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
CompletionQueue::~CompletionQueue() = default;

std::unique_ptr<CompletionQueue> CompletionQueue::Create(Device& device,
                                                         std::uint32_t depth,
                                                         std::string* error) {
  auto impl = std::make_unique<Impl>();
  impl->device = &device.impl();
  impl->verbs = impl->device->verbs;
  const Verbs& verbs = *impl->verbs;
  ibv_context* context = impl->device->context;
  impl->wake = ::eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  impl->channel = verbs.create_comp_channel(context);
  if (impl->wake < 0 || impl->channel == nullptr) {
    SetError(error, Errno("RDMA completion channel", errno));
    return nullptr;
  }
  // get_cq_event must not block once poll said the channel is readable.
  if (!SetNonBlocking(impl->channel->fd)) {
    SetError(error, Errno("RDMA completion channel", errno));
    return nullptr;
  }
  impl->cq = verbs.create_cq(context, static_cast<int>(std::max(depth, 1U)),
                             nullptr, impl->channel, 0);
  if (impl->cq == nullptr) {
    SetError(error, Errno("RDMA completion queue", errno));
    return nullptr;
  }
  return std::unique_ptr<CompletionQueue>(new CompletionQueue(std::move(impl)));
}

int CompletionQueue::Poll(Completion* out, int max, std::string* error) {
  return impl_->Poll(out, max, error);
}

Wait CompletionQueue::Await(int timeout_ms, net::Socket watch,
                            std::string* error) {
  return impl_->Await(timeout_ms, watch, error);
}

void CompletionQueue::Interrupt() noexcept {
  impl_->Interrupt();
}

struct QueuePair::Impl {
  const Verbs* verbs{nullptr};
  Device::Impl* device{nullptr};
  // Completion queues of its own, when it has them; they outlive `qp`, which
  // the destructor body destroys first.
  std::unique_ptr<CompletionQueue> own_send;
  std::unique_ptr<CompletionQueue> own_receive;
  CompletionQueue::Impl* send{nullptr};
  CompletionQueue::Impl* receive{nullptr};
  ibv_qp* qp{nullptr};
  std::uint32_t sequence{0};

  ~Impl() {
    if (qp == nullptr) {
      return;
    }
    const std::uint32_t number = qp->qp_num;
    verbs->destroy_qp(qp);
    std::lock_guard lock(device->events_mutex);
    device->failed_queue_pairs.erase(number);
    // One entry each: a queue pair created meanwhile may reuse the number.
    for (CompletionQueue::Impl* queue : {send, receive}) {
      if (const auto found = std::ranges::find(queue->queue_pairs, number);
          found != queue->queue_pairs.end()) {
        queue->queue_pairs.erase(found);
      }
      if (send == receive) {
        break;
      }
    }
  }
};

QueuePair::QueuePair(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
QueuePair::~QueuePair() = default;

namespace {

/// Creates the queue pair of `impl` on its completion queues and moves it to
/// init.
bool CreateQueuePair(QueuePair::Impl& impl, std::uint32_t send_depth,
                     std::uint32_t receive_depth, std::string* error) {
  const Verbs& verbs = *impl.verbs;
  ibv_qp_init_attr attributes{};
  attributes.send_cq = impl.send->cq;
  attributes.recv_cq = impl.receive->cq;
  attributes.cap.max_send_wr = send_depth;
  attributes.cap.max_recv_wr = receive_depth;
  attributes.cap.max_send_sge = 1;
  attributes.cap.max_recv_sge = 1;
  attributes.qp_type = kQpTypeRc;
  impl.qp = verbs.create_qp(impl.device->pd, &attributes);
  if (impl.qp == nullptr) {
    const int code = errno;
    impl.device->NoteErrno(code);
    SetError(error, Errno("RDMA queue pair", code));
    return false;
  }
  {
    std::lock_guard lock(impl.device->events_mutex);
    // A new queue pair with a reused number starts healthy.
    impl.device->failed_queue_pairs.erase(impl.qp->qp_num);
    impl.send->queue_pairs.push_back(impl.qp->qp_num);
    if (impl.receive != impl.send) {
      impl.receive->queue_pairs.push_back(impl.qp->qp_num);
    }
  }
  ibv_qp_attr init{};
  init.qp_state = kStateInit;
  init.pkey_index = 0;
  init.port_num = impl.device->port;
  init.qp_access_flags = kAccessLocalWrite | kAccessRemoteWrite;
  if (const int result = verbs.modify_qp(
          impl.qp, &init,
          kAttrState | kAttrPkeyIndex | kAttrPort | kAttrAccessFlags);
      result != 0) {
    SetError(error, Errno("RDMA queue pair init", result));
    return false;
  }
  std::array<std::uint8_t, 4> random{};
  if (!FillRandomBytes(random)) {
    SetError(error, "RDMA packet sequence: no random bytes");
    return false;
  }
  std::memcpy(&impl.sequence, random.data(), sizeof(impl.sequence));
  impl.sequence &= 0xffffffU;
  return true;
}

}  // namespace

std::unique_ptr<QueuePair> QueuePair::Create(Device& device,
                                             std::uint32_t send_depth,
                                             std::uint32_t receive_depth,
                                             std::string* error) {
  auto impl = std::make_unique<Impl>();
  impl->device = &device.impl();
  impl->verbs = impl->device->verbs;
  impl->own_send = CompletionQueue::Create(device, send_depth, error);
  impl->own_receive =
      impl->own_send ? CompletionQueue::Create(device, receive_depth, error)
                     : nullptr;
  if (!impl->own_receive) {
    return nullptr;
  }
  impl->send = &impl->own_send->impl();
  impl->receive = &impl->own_receive->impl();
  if (!CreateQueuePair(*impl, send_depth, receive_depth, error)) {
    return nullptr;
  }
  return std::unique_ptr<QueuePair>(new QueuePair(std::move(impl)));
}

std::unique_ptr<QueuePair> QueuePair::Create(
    Device& device, CompletionQueue& send, CompletionQueue& receive,
    std::uint32_t send_depth, std::uint32_t receive_depth, std::string* error) {
  if (send.impl().device != &device.impl() ||
      receive.impl().device != &device.impl()) {
    SetError(error, "RDMA queue pair needs completion queues of its device");
    return nullptr;
  }
  auto impl = std::make_unique<Impl>();
  impl->device = &device.impl();
  impl->verbs = impl->device->verbs;
  impl->send = &send.impl();
  impl->receive = &receive.impl();
  if (!CreateQueuePair(*impl, send_depth, receive_depth, error)) {
    return nullptr;
  }
  return std::unique_ptr<QueuePair>(new QueuePair(std::move(impl)));
}

std::uint32_t QueuePair::number() const noexcept {
  return impl_->qp->qp_num;
}

std::uint32_t QueuePair::packet_sequence() const noexcept {
  return impl_->sequence;
}

bool QueuePair::Connect(const Peer& peer, std::string* error) {
  const Verbs& verbs = *impl_->verbs;
  ibv_qp_attr ready{};
  ready.qp_state = kStateReadyToReceive;
  ready.path_mtu = static_cast<int>(std::min(peer.mtu, impl_->device->mtu));
  ready.dest_qp_num = peer.qp_number;
  ready.rq_psn = peer.packet_sequence;
  ready.max_dest_rd_atomic = 1;
  ready.min_rnr_timer = 12;
  ready.ah_attr.is_global = 1;
  std::memcpy(ready.ah_attr.grh.dgid, peer.gid.data(), peer.gid.size());
  ready.ah_attr.grh.sgid_index =
      static_cast<std::uint8_t>(impl_->device->gid_index);
  // RoCE v2 is routed over UDP/IP; InfiniBand stays within the subnet.
  ready.ah_attr.grh.hop_limit =
      impl_->device->link_layer == LinkLayer::kEthernet ? 64 : 1;
  ready.ah_attr.port_num = impl_->device->port;
  if (const int result = verbs.modify_qp(
          impl_->qp, &ready,
          kAttrState | kAttrAddress | kAttrPathMtu | kAttrDestination |
              kAttrReceiveSequence | kAttrMaxDestReadAtomic | kAttrMinRnrTimer);
      result != 0) {
    impl_->device->NoteErrno(result);
    SetError(error, Errno("RDMA queue pair ready-to-receive", result));
    return false;
  }
  ibv_qp_attr send{};
  send.qp_state = kStateReadyToSend;
  send.timeout = 14;
  send.retry_cnt = 7;
  send.rnr_retry = 7;
  send.sq_psn = impl_->sequence;
  send.max_rd_atomic = 1;
  if (const int result = verbs.modify_qp(
          impl_->qp, &send,
          kAttrState | kAttrTimeout | kAttrRetryCount | kAttrRnrRetry |
              kAttrSendSequence | kAttrMaxReadAtomic);
      result != 0) {
    impl_->device->NoteErrno(result);
    SetError(error, Errno("RDMA queue pair ready-to-send", result));
    return false;
  }
  return true;
}

bool QueuePair::PostReceive(std::uint64_t id, const Region& region,
                            std::size_t offset, std::uint32_t bytes,
                            std::string* error) {
  ibv_sge piece{.addr = region.address() + offset,
                .length = bytes,
                .lkey = region.local_key()};
  ibv_recv_wr request{
      .wr_id = id, .next = nullptr, .sg_list = &piece, .num_sge = 1};
  ibv_recv_wr* bad = nullptr;
  if (const int result =
          impl_->qp->context->ops.post_recv(impl_->qp, &request, &bad);
      result != 0) {
    impl_->device->NoteErrno(result);
    SetError(error, Errno("RDMA post receive", result));
    return false;
  }
  return true;
}

bool QueuePair::PostReceive(std::uint64_t id, std::string* error) {
  ibv_recv_wr request{
      .wr_id = id, .next = nullptr, .sg_list = nullptr, .num_sge = 0};
  ibv_recv_wr* bad = nullptr;
  if (const int result =
          impl_->qp->context->ops.post_recv(impl_->qp, &request, &bad);
      result != 0) {
    impl_->device->NoteErrno(result);
    SetError(error, Errno("RDMA post receive", result));
    return false;
  }
  return true;
}

namespace {

bool PostSendRequest(Device::Impl& device, ibv_qp* qp, int opcode,
                     std::uint64_t id, const Region& region, std::size_t offset,
                     std::uint32_t bytes, std::uint64_t remote_address,
                     std::uint32_t remote_key,
                     std::optional<std::uint32_t> immediate,
                     std::string* error) {
  ibv_sge piece{.addr = region.address() + offset,
                .length = bytes,
                .lkey = region.local_key()};
  ibv_send_wr request{};
  request.wr_id = id;
  request.sg_list = bytes != 0 ? &piece : nullptr;
  request.num_sge = bytes != 0 ? 1 : 0;
  request.opcode = opcode;
  request.send_flags = kSendSignaled;
  request.imm_data = immediate.has_value() ? htonl(*immediate) : 0;
  request.wr.remote_addr = remote_address;
  request.wr.rkey = remote_key;
  ibv_send_wr* bad = nullptr;
  if (const int result = qp->context->ops.post_send(qp, &request, &bad);
      result != 0) {
    device.NoteErrno(result);
    SetError(error, Errno("RDMA post send", result));
    return false;
  }
  return true;
}

}  // namespace

bool QueuePair::PostSend(std::uint64_t id, const Region& region,
                         std::size_t offset, std::uint32_t bytes,
                         std::string* error,
                         std::optional<std::uint32_t> immediate) {
  return PostSendRequest(
      *impl_->device, impl_->qp,
      immediate.has_value() ? kOpcodeSendWithImmediate : kOpcodeSend, id,
      region, offset, bytes, 0, 0, immediate, error);
}

bool QueuePair::PostWrite(std::uint64_t id, const Region& region,
                          std::size_t offset, std::uint32_t bytes,
                          std::uint64_t remote_address,
                          std::uint32_t remote_key, std::string* error,
                          std::optional<std::uint32_t> immediate) {
  return PostSendRequest(
      *impl_->device, impl_->qp,
      immediate.has_value() ? kOpcodeWriteWithImmediate : kOpcodeWrite, id,
      region, offset, bytes, remote_address, remote_key, immediate, error);
}

int QueuePair::PollSend(Completion* out, int max, std::string* error) {
  return impl_->send->Poll(out, max, error);
}

int QueuePair::PollReceive(Completion* out, int max, std::string* error) {
  return impl_->receive->Poll(out, max, error);
}

Wait QueuePair::WaitReceive(int timeout_ms, net::Socket watch,
                            std::string* error) {
  return impl_->receive->Await(timeout_ms, watch, error);
}

void QueuePair::Interrupt() noexcept {
  impl_->receive->Interrupt();
}

bool QueuePair::CheckEvents(std::string* error) {
  return impl_->device->Check(impl_->qp->qp_num, error);
}

}  // namespace gufo::platform::rdma
