#include <fcntl.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <type_traits>

#include "src/platform/os/library.hpp"
#include "src/platform/os/os_info.hpp"
#include "src/platform/os/rdma.hpp"

namespace gufo::platform::rdma {
namespace {

// The libibverbs ABI this file uses, transcribed from rdma-core's
// include/infiniband/verbs.h: Copyright (c) 2004, 2005 Topspin
// Communications, (c) 2004, 2011-2012, 2020 Intel Corporation, (c) 2005-2007
// Cisco Systems, (c) 2005 PathScale; OpenIB.org BSD license, see
// licenses/rdma-core.txt. The library is loaded at run time, so the build
// needs no rdma-core headers. These layouts are part of libibverbs' stable
// ABI (IBVERBS_1.1); the data-path calls (poll, post, notify) are inline in
// verbs.h and dispatch through the context's ops table, as here.

struct ibv_device;
struct ibv_pd;
struct ibv_cq;
struct ibv_qp;
struct ibv_send_wr;
struct ibv_recv_wr;
struct ibv_wc;

struct ibv_context_ops {
  void* compat_before_poll[11];
  int (*poll_cq)(ibv_cq* cq, int num_entries, ibv_wc* wc);
  int (*req_notify_cq)(ibv_cq* cq, int solicited_only);
  void* compat_before_post[12];
  int (*post_send)(ibv_qp* qp, ibv_send_wr* wr, ibv_send_wr** bad_wr);
  int (*post_recv)(ibv_qp* qp, ibv_recv_wr* wr, ibv_recv_wr** bad_wr);
  void* compat_after_post[5];
};

struct ibv_context {
  ibv_device* device;
  ibv_context_ops ops;
  // cmd_fd, async_fd, num_comp_vectors, mutex and abi_compat follow; this
  // file only reads `ops`.
};

struct ibv_comp_channel {
  ibv_context* context;
  int fd;
  int refcnt;
};

struct ibv_mr {
  ibv_context* context;
  ibv_pd* pd;
  void* addr;
  std::size_t length;
  std::uint32_t handle;
  std::uint32_t lkey;
  std::uint32_t rkey;
};

struct ibv_qp {
  ibv_context* context;
  void* qp_context;
  ibv_pd* pd;
  ibv_cq* send_cq;
  ibv_cq* recv_cq;
  void* srq;
  std::uint32_t handle;
  std::uint32_t qp_num;
};

struct ibv_cq {
  ibv_context* context;
};

struct ibv_qp_cap {
  std::uint32_t max_send_wr;
  std::uint32_t max_recv_wr;
  std::uint32_t max_send_sge;
  std::uint32_t max_recv_sge;
  std::uint32_t max_inline_data;
};

struct ibv_qp_init_attr {
  void* qp_context;
  ibv_cq* send_cq;
  ibv_cq* recv_cq;
  void* srq;
  ibv_qp_cap cap;
  int qp_type;
  int sq_sig_all;
};

struct ibv_global_route {
  std::uint8_t dgid[16];
  std::uint32_t flow_label;
  std::uint8_t sgid_index;
  std::uint8_t hop_limit;
  std::uint8_t traffic_class;
};

struct ibv_ah_attr {
  ibv_global_route grh;
  std::uint16_t dlid;
  std::uint8_t sl;
  std::uint8_t src_path_bits;
  std::uint8_t static_rate;
  std::uint8_t is_global;
  std::uint8_t port_num;
};

struct ibv_qp_attr {
  int qp_state;
  int cur_qp_state;
  int path_mtu;
  int path_mig_state;
  std::uint32_t qkey;
  std::uint32_t rq_psn;
  std::uint32_t sq_psn;
  std::uint32_t dest_qp_num;
  unsigned int qp_access_flags;
  ibv_qp_cap cap;
  ibv_ah_attr ah_attr;
  ibv_ah_attr alt_ah_attr;
  std::uint16_t pkey_index;
  std::uint16_t alt_pkey_index;
  std::uint8_t en_sqd_async_notify;
  std::uint8_t sq_draining;
  std::uint8_t max_rd_atomic;
  std::uint8_t max_dest_rd_atomic;
  std::uint8_t min_rnr_timer;
  std::uint8_t port_num;
  std::uint8_t timeout;
  std::uint8_t retry_cnt;
  std::uint8_t rnr_retry;
  std::uint8_t alt_port_num;
  std::uint8_t alt_timeout;
  std::uint32_t rate_limit;
};

struct ibv_sge {
  std::uint64_t addr;
  std::uint32_t length;
  std::uint32_t lkey;
};

struct ibv_send_wr {
  std::uint64_t wr_id;
  ibv_send_wr* next;
  ibv_sge* sg_list;
  int num_sge;
  int opcode;
  unsigned int send_flags;
  std::uint32_t imm_data;
  struct {
    std::uint64_t remote_addr;
    std::uint32_t rkey;
    std::uint8_t rest_of_union[20];
  } wr;
  std::uint32_t qp_type;
  std::uint8_t trailing_union[48];
};

struct ibv_recv_wr {
  std::uint64_t wr_id;
  ibv_recv_wr* next;
  ibv_sge* sg_list;
  int num_sge;
};

struct ibv_wc {
  std::uint64_t wr_id;
  int status;
  int opcode;
  std::uint32_t vendor_err;
  std::uint32_t byte_len;
  std::uint32_t imm_data;
  std::uint32_t qp_num;
  std::uint32_t src_qp;
  unsigned int wc_flags;
  std::uint16_t pkey_index;
  std::uint16_t slid;
  std::uint8_t sl;
  std::uint8_t dlid_path_bits;
};

struct ibv_port_attr {
  int state;
  int max_mtu;
  int active_mtu;
  int gid_tbl_len;
  // The rest of the attributes; the exported ibv_query_port fills at most
  // this many bytes.
  std::uint8_t rest[64];
};

static_assert(sizeof(ibv_send_wr) == 128);
static_assert(sizeof(ibv_wc) == 48);
static_assert(offsetof(ibv_context_ops, poll_cq) == 11 * sizeof(void*));
static_assert(offsetof(ibv_context_ops, post_send) == 25 * sizeof(void*));
static_assert(offsetof(ibv_qp, qp_num) == 52);

constexpr int kPortActive = 4;
constexpr int kQpTypeRc = 2;
constexpr int kStateInit = 1;
constexpr int kStateReadyToReceive = 2;
constexpr int kStateReadyToSend = 3;
constexpr int kOpcodeWrite = 0;
constexpr int kOpcodeSend = 2;
constexpr unsigned kSendSignaled = 1U << 1;
constexpr unsigned kAccessLocalWrite = 1;
constexpr unsigned kAccessRemoteWrite = 1U << 1;
constexpr int kReceiveOpcodeFlag = 1 << 7;
constexpr int kAttrState = 1 << 0;
constexpr int kAttrAccessFlags = 1 << 3;
constexpr int kAttrPkeyIndex = 1 << 4;
constexpr int kAttrPort = 1 << 5;
constexpr int kAttrAddress = 1 << 7;
constexpr int kAttrPathMtu = 1 << 8;
constexpr int kAttrTimeout = 1 << 9;
constexpr int kAttrRetryCount = 1 << 10;
constexpr int kAttrRnrRetry = 1 << 11;
constexpr int kAttrReceiveSequence = 1 << 12;
constexpr int kAttrMaxReadAtomic = 1 << 13;
constexpr int kAttrMinRnrTimer = 1 << 15;
constexpr int kAttrSendSequence = 1 << 16;
constexpr int kAttrMaxDestReadAtomic = 1 << 17;
constexpr int kAttrDestination = 1 << 20;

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
  GUFO_VERB(query_port, int(ibv_context*, std::uint8_t, ibv_port_attr*));
  GUFO_VERB(query_gid, int(ibv_context*, std::uint8_t, int, void*));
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

}  // namespace

struct Device::Impl {
  const Verbs* verbs{nullptr};
  ibv_context* context{nullptr};
  ibv_pd* pd{nullptr};
  std::uint8_t port{1};
  int gid_index{0};
  Gid gid{};
  std::uint32_t mtu{0};

  ~Impl() {
    if (pd != nullptr) {
      verbs->dealloc_pd(pd);
    }
    if (context != nullptr) {
      verbs->close_device(context);
    }
  }
};

Device::Device(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Device::~Device() = default;

const Gid& Device::gid() const noexcept {
  return impl_->gid;
}

std::uint32_t Device::mtu() const noexcept {
  return impl_->mtu;
}

std::unique_ptr<Device> Device::Open(const std::string& name, std::uint8_t port,
                                     int gid_index, std::string* error) {
  const Verbs* verbs = LoadVerbs(error);
  if (verbs == nullptr) {
    return nullptr;
  }
  auto impl = std::make_unique<Impl>();
  impl->verbs = verbs;
  impl->port = port;
  impl->gid_index = gid_index;
  int count = 0;
  ibv_device** devices = verbs->get_device_list(&count);
  if (devices == nullptr) {
    SetError(error, Errno("RDMA device list", errno));
    return nullptr;
  }
  std::string names;
  bool listed = false;
  int open_errno = 0;
  for (int at = 0; at < count && impl->context == nullptr; ++at) {
    const char* found = verbs->get_device_name(devices[at]);
    if (found != nullptr && name == found) {
      listed = true;
      impl->context = verbs->open_device(devices[at]);
      open_errno = errno;
    }
    names += std::string(names.empty() ? "" : ", ") +
             (found != nullptr ? found : "?");
  }
  verbs->free_device_list(devices);
  if (impl->context == nullptr) {
    SetError(error, !listed
                        ? "RDMA device " + name + " not found (have: " +
                              (names.empty() ? "none" : names) + ")"
                        : Errno(("RDMA device " + name).c_str(), open_errno));
    return nullptr;
  }
  ibv_port_attr attributes{};
  if (const int result = verbs->query_port(impl->context, port, &attributes);
      result != 0) {
    SetError(error, Errno("RDMA port query", result));
    return nullptr;
  }
  if (attributes.state != kPortActive) {
    SetError(error, "RDMA device " + name + " port " + std::to_string(port) +
                        " is not active");
    return nullptr;
  }
  impl->mtu = static_cast<std::uint32_t>(attributes.active_mtu);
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
  impl->pd = verbs->alloc_pd(impl->context);
  if (impl->pd == nullptr) {
    SetError(error, Errno("RDMA protection domain", errno));
    return nullptr;
  }
  return std::unique_ptr<Device>(new Device(std::move(impl)));
}

Region::Region(std::byte* data, std::size_t bytes, void* registration)
    : data_(data), bytes_(bytes), registration_(registration) {}

Region::~Region() {
  const Verbs* verbs = LoadVerbs(nullptr);
  if (verbs != nullptr && registration_ != nullptr) {
    verbs->dereg_mr(static_cast<ibv_mr*>(registration_));
  }
  std::free(data_);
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
  const int access = static_cast<int>(kAccessLocalWrite |
                                      (remote_write ? kAccessRemoteWrite : 0U));
  ibv_mr* registration = impl.verbs->reg_mr(impl.pd, data, rounded, access);
  if (registration == nullptr) {
    SetError(error, Errno("RDMA memory registration", errno) +
                        " (check the locked-memory limit)");
    std::free(data);
    return nullptr;
  }
  return std::unique_ptr<Region>(new Region(data, bytes, registration));
}

struct QueuePair::Impl {
  const Verbs* verbs{nullptr};
  Device::Impl* device{nullptr};
  ibv_comp_channel* channel{nullptr};
  ibv_cq* send_cq{nullptr};
  ibv_cq* receive_cq{nullptr};
  ibv_qp* qp{nullptr};
  int wake{-1};
  std::uint32_t sequence{0};
  std::uint32_t unacknowledged_events{0};
  bool armed{false};
  std::atomic<bool> interrupted{false};

  ~Impl() {
    if (qp != nullptr) {
      verbs->destroy_qp(qp);
    }
    if (receive_cq != nullptr) {
      if (unacknowledged_events != 0) {
        verbs->ack_cq_events(receive_cq, unacknowledged_events);
      }
      verbs->destroy_cq(receive_cq);
    }
    if (send_cq != nullptr) {
      verbs->destroy_cq(send_cq);
    }
    if (channel != nullptr) {
      verbs->destroy_comp_channel(channel);
    }
    if (wake >= 0) {
      ::close(wake);
    }
  }

  int Poll(ibv_cq* cq, Completion* out, int max, std::string* error) {
    ibv_wc completions[16];
    max = std::min(max, 16);
    const int found = cq->context->ops.poll_cq(cq, max, completions);
    if (found < 0) {
      SetError(error, "RDMA completion queue poll failed");
      return -1;
    }
    for (int at = 0; at < found; ++at) {
      const auto& completion = completions[at];
      if (completion.status != 0) {
        SetError(error, "RDMA work request failed with status " +
                            std::to_string(completion.status) +
                            " (vendor error " +
                            std::to_string(completion.vendor_err) +
                            "): the link or the peer is gone");
        return -1;
      }
      out[at] =
          Completion{.id = completion.wr_id,
                     .bytes = completion.byte_len,
                     .receive = (completion.opcode & kReceiveOpcodeFlag) != 0};
    }
    return found;
  }
};

QueuePair::QueuePair(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
QueuePair::~QueuePair() = default;

std::unique_ptr<QueuePair> QueuePair::Create(Device& device,
                                             std::uint32_t send_depth,
                                             std::uint32_t receive_depth,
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
  const int flags = ::fcntl(impl->channel->fd, F_GETFL);
  if (flags < 0 ||
      ::fcntl(impl->channel->fd, F_SETFL, flags | O_NONBLOCK) != 0) {
    SetError(error, Errno("RDMA completion channel", errno));
    return nullptr;
  }
  impl->send_cq = verbs.create_cq(context, static_cast<int>(send_depth),
                                  nullptr, nullptr, 0);
  impl->receive_cq = verbs.create_cq(context, static_cast<int>(receive_depth),
                                     nullptr, impl->channel, 0);
  if (impl->send_cq == nullptr || impl->receive_cq == nullptr) {
    SetError(error, Errno("RDMA completion queue", errno));
    return nullptr;
  }
  ibv_qp_init_attr attributes{};
  attributes.send_cq = impl->send_cq;
  attributes.recv_cq = impl->receive_cq;
  attributes.cap.max_send_wr = send_depth;
  attributes.cap.max_recv_wr = receive_depth;
  attributes.cap.max_send_sge = 1;
  attributes.cap.max_recv_sge = 1;
  attributes.qp_type = kQpTypeRc;
  impl->qp = verbs.create_qp(impl->device->pd, &attributes);
  if (impl->qp == nullptr) {
    SetError(error, Errno("RDMA queue pair", errno));
    return nullptr;
  }
  ibv_qp_attr init{};
  init.qp_state = kStateInit;
  init.pkey_index = 0;
  init.port_num = impl->device->port;
  init.qp_access_flags = kAccessLocalWrite | kAccessRemoteWrite;
  if (const int result = verbs.modify_qp(
          impl->qp, &init,
          kAttrState | kAttrPkeyIndex | kAttrPort | kAttrAccessFlags);
      result != 0) {
    SetError(error, Errno("RDMA queue pair init", result));
    return nullptr;
  }
  std::array<std::uint8_t, 4> random{};
  if (!FillRandomBytes(random)) {
    SetError(error, "RDMA packet sequence: no random bytes");
    return nullptr;
  }
  std::memcpy(&impl->sequence, random.data(), sizeof(impl->sequence));
  impl->sequence &= 0xffffffU;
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
  ready.ah_attr.grh.hop_limit = 1;
  ready.ah_attr.port_num = impl_->device->port;
  if (const int result = verbs.modify_qp(
          impl_->qp, &ready,
          kAttrState | kAttrAddress | kAttrPathMtu | kAttrDestination |
              kAttrReceiveSequence | kAttrMaxDestReadAtomic | kAttrMinRnrTimer);
      result != 0) {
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
    SetError(error, Errno("RDMA post receive", result));
    return false;
  }
  return true;
}

namespace {

bool PostSendRequest(ibv_qp* qp, int opcode, std::uint64_t id,
                     const Region& region, std::size_t offset,
                     std::uint32_t bytes, std::uint64_t remote_address,
                     std::uint32_t remote_key, std::string* error) {
  ibv_sge piece{.addr = region.address() + offset,
                .length = bytes,
                .lkey = region.local_key()};
  ibv_send_wr request{};
  request.wr_id = id;
  request.sg_list = &piece;
  request.num_sge = 1;
  request.opcode = opcode;
  request.send_flags = kSendSignaled;
  request.wr.remote_addr = remote_address;
  request.wr.rkey = remote_key;
  ibv_send_wr* bad = nullptr;
  if (const int result = qp->context->ops.post_send(qp, &request, &bad);
      result != 0) {
    SetError(error, Errno("RDMA post send", result));
    return false;
  }
  return true;
}

}  // namespace

bool QueuePair::PostSend(std::uint64_t id, const Region& region,
                         std::size_t offset, std::uint32_t bytes,
                         std::string* error) {
  return PostSendRequest(impl_->qp, kOpcodeSend, id, region, offset, bytes, 0,
                         0, error);
}

bool QueuePair::PostWrite(std::uint64_t id, const Region& region,
                          std::size_t offset, std::uint32_t bytes,
                          std::uint64_t remote_address,
                          std::uint32_t remote_key, std::string* error) {
  return PostSendRequest(impl_->qp, kOpcodeWrite, id, region, offset, bytes,
                         remote_address, remote_key, error);
}

int QueuePair::PollSend(Completion* out, int max, std::string* error) {
  return impl_->Poll(impl_->send_cq, out, max, error);
}

int QueuePair::PollReceive(Completion* out, int max, std::string* error) {
  return impl_->Poll(impl_->receive_cq, out, max, error);
}

Wait QueuePair::WaitReceive(int timeout_ms, net::Socket watch,
                            std::string* error) {
  auto& impl = *impl_;
  if (impl.interrupted.load(std::memory_order_acquire)) {
    return Wait::kInterrupted;
  }
  // Arm first, then the caller's next poll sees anything that completed
  // before the notification was armed.
  if (!impl.armed) {
    if (const int result =
            impl.receive_cq->context->ops.req_notify_cq(impl.receive_cq, 0);
        result != 0) {
      SetError(error, Errno("RDMA completion notification", result));
      return Wait::kError;
    }
    impl.armed = true;
    return Wait::kCompletion;  // poll once more before sleeping
  }
  pollfd descriptors[3] = {
      {.fd = impl.channel->fd, .events = POLLIN, .revents = 0},
      {.fd = impl.wake, .events = POLLIN, .revents = 0},
      {.fd = watch, .events = POLLRDHUP, .revents = 0},
  };
  const nfds_t count = watch == net::kInvalidSocket ? 2 : 3;
  int ready = 0;
  do {
    ready = ::poll(descriptors, count, timeout_ms);
  } while (ready < 0 && errno == EINTR);
  if (ready < 0) {
    SetError(error, Errno("RDMA wait", errno));
    return Wait::kError;
  }
  if (impl.interrupted.load(std::memory_order_acquire) ||
      descriptors[1].revents != 0) {
    return Wait::kInterrupted;
  }
  if (descriptors[0].revents != 0) {
    ibv_cq* cq = nullptr;
    void* context = nullptr;
    if (impl.verbs->get_cq_event(impl.channel, &cq, &context) == 0) {
      // Acknowledging takes a lock in libibverbs; batch it.
      if (++impl.unacknowledged_events >= 64) {
        impl.verbs->ack_cq_events(impl.receive_cq, impl.unacknowledged_events);
        impl.unacknowledged_events = 0;
      }
      impl.armed = false;
    }
    return Wait::kCompletion;
  }
  if (count == 3 && descriptors[2].revents != 0) {
    return Wait::kPeerClosed;
  }
  return ready == 0 ? Wait::kTimeout : Wait::kCompletion;
}

void QueuePair::Interrupt() noexcept {
  impl_->interrupted.store(true, std::memory_order_release);
  const std::uint64_t one = 1;
  (void)!::write(impl_->wake, &one, sizeof(one));
}

}  // namespace gufo::platform::rdma
