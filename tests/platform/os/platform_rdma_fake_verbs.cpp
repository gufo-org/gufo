// A fake libibverbs.so.1 for platform_rdma_events_test. The RDMA leaf's
// asynchronous-event bookkeeping and completion decoding otherwise run only on
// RDMA hardware; this library stands in for rdma-core so a CPU build covers
// them. It implements, through the leaf's transcribed ABI (rdma_abi.hpp), the
// verbs the leaf loads: two devices (fake0 with one active RoCE port and two
// GIDs, fake1 that cannot be opened), completion queues whose channels signal
// an eventfd once armed, queue pairs whose sends complete at once, and an
// asynchronous event pipe. Control hooks (gufo_fake_*) let the test queue
// events, completions and failed creations, posts and state changes, or carry
// sends and writes to the connected queue pair after a delay. Built with
// GUFO_FAKE_VERBS_OLD it lacks the verbs rdma-core added in 32 and 34, as an
// old host's library does.

#include <arpa/inet.h>
#include <fcntl.h>
#include <sys/eventfd.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#include "src/platform/os/rdma_abi.hpp"

namespace abi = gufo::platform::rdma::abi;

// The leaf never looks inside these.
struct gufo::platform::rdma::abi::ibv_device {
  const char* name;
  bool denied;
};
struct gufo::platform::rdma::abi::ibv_pd {
  abi::ibv_context* context;
};

namespace {

// IBV_WC_REM_ACCESS_ERR
constexpr int kStatusRemoteAccess = 10;
// IBV_WC_RETRY_EXC_ERR
constexpr int kStatusRetryExceeded = 12;
// IBV_QPS_RTR, the change that names the peer
constexpr int kStateReadyToReceive = 2;

struct FakeContext {
  abi::ibv_context base;  // first: the leaf sees this
  int async_write{-1};
};

struct FakeChannel {
  abi::ibv_comp_channel base;
  abi::ibv_cq* fired{nullptr};
};

struct FakeCq {
  abi::ibv_cq base;
  int serial{0};
  FakeChannel* channel{nullptr};
  bool armed{false};
  std::deque<abi::ibv_wc> queue;
  // Events read and not yet acknowledged; libibverbs' destroy waits on them.
  int unacked_async{0};
  unsigned int unacked_completion{0};
};

struct FakeReceive {
  std::uint64_t id;
  std::uint64_t address;
};

struct FakeQp {
  abi::ibv_qp base;
  std::deque<FakeReceive> receives;
  std::uint32_t peer{0};
  int unacked_async{0};
};

struct AsyncRecord {
  int type;
  int port;
  abi::ibv_qp* qp;
  abi::ibv_cq* cq;
};

std::mutex g_mutex;
abi::ibv_device g_devices[2] = {{"fake0", false}, {"fake1", true}};
FakeContext* g_context = nullptr;  // the most recently opened device
std::vector<FakeCq*> g_cqs;
std::vector<FakeQp*> g_qps;
int g_cq_serial = 0;
std::uint32_t g_next_qp_num = 100;
int g_fail_next_send = 0;
int g_fail_next_post = 0;
// The queue pair state whose next change fails, and the errno it fails with.
int g_fail_modify_state = -1;
int g_fail_modify_code = 0;
int g_fail_next_create = 0;
abi::ibv_send_wr g_last_send{};
// Queue pairs and completion queues destroyed with events unacknowledged,
// where libibverbs would hang.
int g_unacked_destroys = 0;

/// A send or write on its way to the connected queue pair. Its buffer stays
/// registered while its queue pair lives; destroying that drops it.
struct InFlight {
  std::chrono::steady_clock::time_point due;
  FakeQp* from;
  abi::ibv_wc completion;
  std::uint64_t local;
  std::uint32_t bytes;
  std::uint64_t remote;
};
std::deque<InFlight> g_wire;
int g_wire_delay_us = -1;  // negative: sends complete at once and go nowhere
bool g_wire_wakes = true;
std::thread g_wire_thread;

FakeCq* AsCq(abi::ibv_cq* cq) {
  return reinterpret_cast<FakeCq*>(cq);
}

/// Queues `wc` on `cq`, under g_mutex, and fires an armed notification.
void PushLocked(FakeCq* cq, const abi::ibv_wc& wc, bool wake = true) {
  cq->queue.push_back(wc);
  if (wake && cq->armed && cq->channel != nullptr) {
    cq->armed = false;
    cq->channel->fired = &cq->base;
    const std::uint64_t one = 1;
    (void)!::write(cq->channel->base.fd, &one, sizeof(one));
  }
}

/// Hands `sent` to the peer's memory and completes both sides.
void DeliverLocked(InFlight sent) {
  const auto peer = std::ranges::find_if(g_qps, [&](const FakeQp* qp) {
    return qp->base.qp_num == sent.from->peer;
  });
  const bool write = sent.completion.opcode == abi::kCompletionWrite;
  if (peer == g_qps.end() || (!write && (*peer)->receives.empty())) {
    sent.completion.status = kStatusRetryExceeded;
  } else if (write) {
    // The reader polls this word, as it would one a NIC writes.
    __atomic_store_n(reinterpret_cast<std::uint64_t*>(sent.remote),
                     *reinterpret_cast<const std::uint64_t*>(sent.local),
                     __ATOMIC_RELEASE);
  } else {
    const FakeReceive receive = (*peer)->receives.front();
    (*peer)->receives.pop_front();
    std::memcpy(reinterpret_cast<void*>(receive.address),
                reinterpret_cast<const void*>(sent.local), sent.bytes);
    abi::ibv_wc wc{};
    wc.wr_id = receive.id;
    wc.opcode = abi::kCompletionReceive;
    wc.byte_len = sent.bytes;
    wc.qp_num = (*peer)->base.qp_num;
    PushLocked(AsCq((*peer)->base.recv_cq), wc, g_wire_wakes);
  }
  PushLocked(AsCq(sent.from->base.send_cq), sent.completion);
}

void CarryWire() {
  for (;;) {
    {
      std::lock_guard lock(g_mutex);
      if (g_wire_delay_us < 0) {
        return;
      }
      while (!g_wire.empty() &&
             g_wire.front().due <= std::chrono::steady_clock::now()) {
        const InFlight sent = g_wire.front();
        g_wire.pop_front();
        DeliverLocked(sent);
      }
    }
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
}

int PollCq(abi::ibv_cq* cq, int entries, abi::ibv_wc* wc) {
  std::lock_guard lock(g_mutex);
  FakeCq* fake = AsCq(cq);
  int found = 0;
  for (; found < entries && !fake->queue.empty(); ++found) {
    wc[found] = fake->queue.front();
    fake->queue.pop_front();
  }
  return found;
}

int ReqNotifyCq(abi::ibv_cq* cq, int /*solicited_only*/) {
  std::lock_guard lock(g_mutex);
  AsCq(cq)->armed = true;
  return 0;
}

int PostSend(abi::ibv_qp* qp, abi::ibv_send_wr* wr, abi::ibv_send_wr** bad) {
  std::lock_guard lock(g_mutex);
  if (const int code = std::exchange(g_fail_next_post, 0); code != 0) {
    *bad = wr;
    return code;
  }
  *bad = nullptr;
  g_last_send = *wr;
  abi::ibv_wc wc{};
  wc.wr_id = wr->wr_id;
  wc.status = std::exchange(g_fail_next_send, 0);
  wc.opcode = wr->opcode == abi::kOpcodeSend ||
                      wr->opcode == abi::kOpcodeSendWithImmediate
                  ? abi::kCompletionSend
                  : abi::kCompletionWrite;
  wc.qp_num = qp->qp_num;
  if (g_wire_delay_us >= 0) {
    g_wire.push_back({.due = std::chrono::steady_clock::now() +
                             std::chrono::microseconds(g_wire_delay_us),
                      .from = reinterpret_cast<FakeQp*>(qp),
                      .completion = wc,
                      .local = wr->sg_list->addr,
                      .bytes = wr->sg_list->length,
                      .remote = wr->wr.remote_addr});
    return 0;
  }
  PushLocked(AsCq(qp->send_cq), wc);
  return 0;
}

int PostRecv(abi::ibv_qp* qp, abi::ibv_recv_wr* wr, abi::ibv_recv_wr** bad) {
  std::lock_guard lock(g_mutex);
  *bad = nullptr;
  reinterpret_cast<FakeQp*>(qp)->receives.push_back(
      {wr->wr_id, wr->num_sge == 0 ? 0 : wr->sg_list->addr});
  return 0;
}

void FillGid(std::uint8_t* gid, int index) {
  std::memset(gid, 0, 16);
  gid[0] = 0xfe;
  gid[1] = 0x80;
  gid[15] = static_cast<std::uint8_t>(index + 1);
}

}  // namespace

extern "C" {

// --- Control hooks for the test -------------------------------------------

/// Queues an asynchronous event on the open device: `value` is the queue pair
/// number for queue pair events, the completion queue serial (see
/// gufo_fake_cq_serial) for IBV_EVENT_CQ_ERR, else the port number. -1 when
/// the queue pair or completion queue is unknown.
int gufo_fake_push_async_event(int type, std::uint32_t value) {
  std::lock_guard lock(g_mutex);
  if (g_context == nullptr) {
    return -1;
  }
  AsyncRecord record{type, static_cast<int>(value), nullptr, nullptr};
  if (type == abi::kEventCqError) {
    const auto found = std::find_if(
        g_cqs.begin(), g_cqs.end(),
        [&](FakeCq* cq) { return cq->serial == static_cast<int>(value); });
    if (found == g_cqs.end()) {
      return -1;
    }
    record.cq = &(*found)->base;
  } else if (type == abi::kEventQpFatal || type == abi::kEventQpRequestError ||
             type == abi::kEventQpAccessError) {
    const auto found =
        std::find_if(g_qps.begin(), g_qps.end(),
                     [&](FakeQp* qp) { return qp->base.qp_num == value; });
    if (found == g_qps.end()) {
      return -1;
    }
    record.qp = &(*found)->base;
  }
  return ::write(g_context->async_write, &record, sizeof(record)) ==
                 static_cast<ssize_t>(sizeof(record))
             ? 0
             : -1;
}

/// Completes the oldest posted receive of queue pair `qp_num` on its receive
/// queue with `opcode` and immediate `imm_network_order`; -1 without one.
int gufo_fake_complete_receive(std::uint32_t qp_num, int opcode,
                               std::uint32_t imm_network_order,
                               std::uint32_t bytes) {
  std::lock_guard lock(g_mutex);
  for (FakeQp* qp : g_qps) {
    if (qp->base.qp_num != qp_num || qp->receives.empty()) {
      continue;
    }
    abi::ibv_wc wc{};
    wc.wr_id = qp->receives.front().id;
    qp->receives.pop_front();
    wc.opcode = opcode;
    wc.byte_len = bytes;
    wc.imm_data = imm_network_order;
    wc.wc_flags = abi::kCompletionWithImmediate;
    wc.qp_num = qp_num;
    PushLocked(AsCq(qp->base.recv_cq), wc);
    return 0;
  }
  return -1;
}

/// From now on carries every send and 8-byte write to the connected queue pair
/// and completes it there and here `delay_us` after its post. With `wakes` 0 an
/// arrival is in the peer's queue without waking a waiting peer, as in the
/// moment before its event. A negative delay ends this.
void gufo_fake_carry_sends(int delay_us, int wakes) {
  std::thread ended;
  {
    std::lock_guard lock(g_mutex);
    const bool running = g_wire_delay_us >= 0;
    g_wire_delay_us = delay_us;
    g_wire_wakes = wakes != 0;
    if (delay_us < 0) {
      g_wire.clear();
      ended = std::move(g_wire_thread);
    } else if (!running) {
      g_wire_thread = std::thread(CarryWire);
    }
  }
  if (ended.joinable()) {
    ended.join();
  }
}

/// The next posted send completes with `status`.
void gufo_fake_fail_next_send(int status) {
  std::lock_guard lock(g_mutex);
  g_fail_next_send = status;
}

/// The next post_send fails with errno `code` and posts nothing.
void gufo_fake_fail_next_post(int code) {
  std::lock_guard lock(g_mutex);
  g_fail_next_post = code;
}

/// The next change of a queue pair to `state` (enum ibv_qp_state) fails with
/// errno `code`.
void gufo_fake_fail_next_modify(int state, int code) {
  std::lock_guard lock(g_mutex);
  g_fail_modify_state = state;
  g_fail_modify_code = code;
}

/// The next queue pair creation fails with errno `code`.
void gufo_fake_fail_next_create(int code) {
  std::lock_guard lock(g_mutex);
  g_fail_next_create = code;
}

/// Queue pairs and completion queues destroyed with events unacknowledged.
int gufo_fake_unacked_destroys() {
  std::lock_guard lock(g_mutex);
  return g_unacked_destroys;
}

/// The next queue pair created gets number `number`.
void gufo_fake_set_next_qp_num(std::uint32_t number) {
  std::lock_guard lock(g_mutex);
  g_next_qp_num = number;
}

/// The serial of the most recently created completion queue (from 1).
int gufo_fake_cq_serial() {
  std::lock_guard lock(g_mutex);
  return g_cq_serial;
}

/// The last posted send request.
void gufo_fake_last_send(int* opcode, int* num_sge, std::uint32_t* imm_data) {
  std::lock_guard lock(g_mutex);
  *opcode = g_last_send.opcode;
  *num_sge = g_last_send.num_sge;
  *imm_data = g_last_send.imm_data;
}

// --- Verbs ----------------------------------------------------------------

abi::ibv_device** ibv_get_device_list(int* count) {
  static abi::ibv_device* list[] = {&g_devices[0], &g_devices[1], nullptr};
  *count = 2;
  return list;
}

void ibv_free_device_list(abi::ibv_device** /*list*/) {}

const char* ibv_get_device_name(abi::ibv_device* device) {
  return device->name;
}

abi::ibv_context* ibv_open_device(abi::ibv_device* device) {
  if (device->denied) {
    errno = EACCES;
    return nullptr;
  }
  int fds[2];
  if (::pipe2(fds, O_CLOEXEC) != 0) {
    return nullptr;
  }
  auto* context = new FakeContext{};
  context->base.device = device;
  context->base.ops.poll_cq = PollCq;
  context->base.ops.req_notify_cq = ReqNotifyCq;
  context->base.ops.post_send = PostSend;
  context->base.ops.post_recv = PostRecv;
  context->base.cmd_fd = -1;
  context->base.async_fd = fds[0];
  context->async_write = fds[1];
  std::lock_guard lock(g_mutex);
  g_context = context;
  return &context->base;
}

int ibv_close_device(abi::ibv_context* context) {
  auto* fake = reinterpret_cast<FakeContext*>(context);
  ::close(fake->base.async_fd);
  ::close(fake->async_write);
  std::lock_guard lock(g_mutex);
  if (g_context == fake) {
    g_context = nullptr;
  }
  delete fake;
  return 0;
}

int ibv_query_device(abi::ibv_context* /*context*/,
                     abi::ibv_device_attr* attributes) {
  *attributes = abi::ibv_device_attr{};
  attributes->phys_port_cnt = 1;
  return 0;
}

int ibv_query_port(abi::ibv_context* /*context*/, std::uint8_t port,
                   abi::ibv_port_attr* attributes) {
  if (port != 1) {
    return EINVAL;
  }
  *attributes = abi::ibv_port_attr{};
  attributes->state = abi::kPortActive;
  attributes->max_mtu = 5;
  attributes->active_mtu = 5;
  attributes->gid_tbl_len = 2;
  attributes->link_layer = abi::kLinkLayerEthernet;
  return 0;
}

int ibv_query_gid(abi::ibv_context* /*context*/, std::uint8_t port, int index,
                  void* gid) {
  if (port != 1 || index < 0 || index > 1) {
    return -1;
  }
  FillGid(static_cast<std::uint8_t*>(gid), index);
  return 0;
}

int ibv_get_async_event(abi::ibv_context* context,
                        abi::ibv_async_event* event) {
  AsyncRecord record{};
  if (::read(context->async_fd, &record, sizeof(record)) !=
      static_cast<ssize_t>(sizeof(record))) {
    return -1;
  }
  *event = abi::ibv_async_event{};
  event->event_type = record.type;
  std::lock_guard lock(g_mutex);
  if (record.qp != nullptr) {
    event->element.qp = record.qp;
    ++reinterpret_cast<FakeQp*>(record.qp)->unacked_async;
  } else if (record.cq != nullptr) {
    event->element.cq = record.cq;
    ++AsCq(record.cq)->unacked_async;
  } else {
    event->element.port_num = record.port;
  }
  return 0;
}

void ibv_ack_async_event(abi::ibv_async_event* event) {
  std::lock_guard lock(g_mutex);
  // The element is the one ibv_get_async_event filled for this type.
  const int type = event->event_type;
  if (type == abi::kEventCqError) {
    --AsCq(event->element.cq)->unacked_async;
  } else if (type == abi::kEventQpFatal || type == abi::kEventQpRequestError ||
             type == abi::kEventQpAccessError) {
    --reinterpret_cast<FakeQp*>(event->element.qp)->unacked_async;
  }
}

abi::ibv_pd* ibv_alloc_pd(abi::ibv_context* context) {
  return new abi::ibv_pd{context};
}

int ibv_dealloc_pd(abi::ibv_pd* pd) {
  delete pd;
  return 0;
}

abi::ibv_mr* ibv_reg_mr(abi::ibv_pd* pd, void* addr, std::size_t length,
                        int /*access*/) {
  return new abi::ibv_mr{pd->context, pd, addr, length, 1, 0x11, 0x22};
}

int ibv_dereg_mr(abi::ibv_mr* mr) {
  delete mr;
  return 0;
}

abi::ibv_comp_channel* ibv_create_comp_channel(abi::ibv_context* context) {
  const int fd = ::eventfd(0, EFD_CLOEXEC);
  if (fd < 0) {
    return nullptr;
  }
  return &(new FakeChannel{{context, fd, 0}})->base;
}

int ibv_destroy_comp_channel(abi::ibv_comp_channel* channel) {
  ::close(channel->fd);
  delete reinterpret_cast<FakeChannel*>(channel);
  return 0;
}

abi::ibv_cq* ibv_create_cq(abi::ibv_context* context, int /*entries*/,
                           void* /*cq_context*/, abi::ibv_comp_channel* channel,
                           int /*comp_vector*/) {
  std::lock_guard lock(g_mutex);
  auto* cq = new FakeCq{};
  cq->base.context = context;
  cq->serial = ++g_cq_serial;
  cq->channel = reinterpret_cast<FakeChannel*>(channel);
  g_cqs.push_back(cq);
  return &cq->base;
}

int ibv_destroy_cq(abi::ibv_cq* cq) {
  std::lock_guard lock(g_mutex);
  if (AsCq(cq)->unacked_async != 0 || AsCq(cq)->unacked_completion != 0) {
    ++g_unacked_destroys;
  }
  std::erase(g_cqs, AsCq(cq));
  delete AsCq(cq);
  return 0;
}

int ibv_get_cq_event(abi::ibv_comp_channel* channel, abi::ibv_cq** cq,
                     void** cq_context) {
  std::uint64_t count = 0;
  if (::read(channel->fd, &count, sizeof(count)) != sizeof(count)) {
    return -1;
  }
  std::lock_guard lock(g_mutex);
  *cq = reinterpret_cast<FakeChannel*>(channel)->fired;
  *cq_context = nullptr;
  ++AsCq(*cq)->unacked_completion;
  return 0;
}

void ibv_ack_cq_events(abi::ibv_cq* cq, unsigned int events) {
  std::lock_guard lock(g_mutex);
  AsCq(cq)->unacked_completion -= events;
}

abi::ibv_qp* ibv_create_qp(abi::ibv_pd* pd, abi::ibv_qp_init_attr* attributes) {
  std::lock_guard lock(g_mutex);
  if (const int code = std::exchange(g_fail_next_create, 0); code != 0) {
    errno = code;
    return nullptr;
  }
  auto* qp = new FakeQp{};
  qp->base.context = pd->context;
  qp->base.pd = pd;
  qp->base.send_cq = attributes->send_cq;
  qp->base.recv_cq = attributes->recv_cq;
  qp->base.qp_num = g_next_qp_num++;
  g_qps.push_back(qp);
  return &qp->base;
}

int ibv_destroy_qp(abi::ibv_qp* qp) {
  std::lock_guard lock(g_mutex);
  auto* fake = reinterpret_cast<FakeQp*>(qp);
  if (fake->unacked_async != 0) {
    ++g_unacked_destroys;
  }
  std::erase_if(g_wire,
                [&](const InFlight& sent) { return sent.from == fake; });
  std::erase(g_qps, fake);
  delete fake;
  return 0;
}

int ibv_modify_qp(abi::ibv_qp* qp, abi::ibv_qp_attr* attributes, int /*mask*/) {
  std::lock_guard lock(g_mutex);
  if (attributes->qp_state == kStateReadyToReceive) {
    reinterpret_cast<FakeQp*>(qp)->peer = attributes->dest_qp_num;
  }
  if (attributes->qp_state != g_fail_modify_state) {
    return 0;
  }
  g_fail_modify_state = -1;
  return std::exchange(g_fail_modify_code, 0);
}

#ifndef GUFO_FAKE_VERBS_OLD
abi::ibv_mr* ibv_reg_dmabuf_mr(abi::ibv_pd* pd, std::uint64_t /*offset*/,
                               std::size_t length, std::uint64_t iova,
                               int /*fd*/, int /*access*/) {
  return new abi::ibv_mr{
      pd->context, pd, reinterpret_cast<void*>(iova), length, 2, 0x33, 0x44};
}

int _ibv_query_gid_ex(abi::ibv_context* /*context*/, std::uint32_t port,
                      std::uint32_t index, abi::ibv_gid_entry* entry,
                      std::uint32_t /*flags*/, std::size_t /*size*/) {
  if (port != 1 || index > 1) {
    return ENODATA;
  }
  *entry = abi::ibv_gid_entry{};
  FillGid(entry->gid, static_cast<int>(index));
  entry->gid_index = index;
  entry->port_num = port;
  entry->gid_type = index == 0 ? abi::kGidTypeRoceV1 : abi::kGidTypeRoceV2;
  return 0;
}

const char* ibv_wc_status_str(int status) {
  return status == 0                     ? "success"
         : status == kStatusRemoteAccess ? "remote access error"
                                         : "unknown";
}
#endif

}  // extern "C"
