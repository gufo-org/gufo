// The RDMA leaf's asynchronous-event and completion bookkeeping against a fake
// libibverbs (platform_rdma_fake_verbs.cpp), found through LD_LIBRARY_PATH:
// device listing, completion decoding, the arm-then-poll wait, and how queue
// pair, port, completion queue and device failures reach CheckEvents, Await
// and Poll. The argument names the fake's variant: "current", or "old" for a
// library without the verbs of rdma-core 32 and 34.

#include <arpa/inet.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "src/platform/os/rdma.hpp"

namespace rdma = gufo::platform::rdma;

namespace {

// enum ibv_event_type, enum ibv_wc_opcode, enum ibv_wc_status
constexpr int kEventCqError = 0;
constexpr int kEventQpFatal = 1;
constexpr int kEventDeviceFatal = 8;
constexpr int kEventPortActive = 9;
constexpr int kEventPortError = 10;
constexpr int kReceiveWriteWithImmediate = (1 << 7) + 1;
constexpr int kStatusWorkRequestFlushed = 5;
constexpr int kStatusRemoteAccess = 10;
constexpr int kStatusRetryExceeded = 12;

// A macro, so that `message`, which often reads an error the condition just
// set, is built after the condition.
#define REQUIRE(condition, message)      \
  do {                                   \
    if (!(condition)) {                  \
      throw std::runtime_error(message); \
    }                                    \
  } while (false)

bool Contains(const std::string& text, const std::string& part) {
  return text.find(part) != std::string::npos;
}

struct Hooks {
  int (*push_async_event)(int, std::uint32_t);
  int (*complete_receive)(std::uint32_t, int, std::uint32_t, std::uint32_t);
  void (*fail_next_send)(int);
  void (*fail_next_post)(int);
  void (*fail_next_create)(int);
  void (*set_next_qp_num)(std::uint32_t);
  int (*cq_serial)();
  void (*last_send)(int*, int*, std::uint32_t*);
  int (*unacked_destroys)();
};

/// The fake's hooks, from the library the leaf loaded.
Hooks LoadHooks() {
  void* library = dlopen("libibverbs.so.1", RTLD_NOW | RTLD_NOLOAD);
  REQUIRE(library != nullptr, "the leaf did not load libibverbs.so.1");
  const auto find = [&](const char* name) {
    void* symbol = dlsym(library, name);
    REQUIRE(symbol != nullptr,
            std::string("libibverbs.so.1 is not the fake: no ") + name +
                " (check LD_LIBRARY_PATH)");
    return symbol;
  };
  Hooks hooks{};
  hooks.push_async_event = reinterpret_cast<decltype(hooks.push_async_event)>(
      find("gufo_fake_push_async_event"));
  hooks.complete_receive = reinterpret_cast<decltype(hooks.complete_receive)>(
      find("gufo_fake_complete_receive"));
  hooks.fail_next_send = reinterpret_cast<decltype(hooks.fail_next_send)>(
      find("gufo_fake_fail_next_send"));
  hooks.fail_next_post = reinterpret_cast<decltype(hooks.fail_next_post)>(
      find("gufo_fake_fail_next_post"));
  hooks.fail_next_create = reinterpret_cast<decltype(hooks.fail_next_create)>(
      find("gufo_fake_fail_next_create"));
  hooks.set_next_qp_num = reinterpret_cast<decltype(hooks.set_next_qp_num)>(
      find("gufo_fake_set_next_qp_num"));
  hooks.cq_serial =
      reinterpret_cast<decltype(hooks.cq_serial)>(find("gufo_fake_cq_serial"));
  hooks.last_send =
      reinterpret_cast<decltype(hooks.last_send)>(find("gufo_fake_last_send"));
  hooks.unacked_destroys = reinterpret_cast<decltype(hooks.unacked_destroys)>(
      find("gufo_fake_unacked_destroys"));
  return hooks;
}

void Push(const Hooks& hooks, int type, std::uint32_t value) {
  REQUIRE(hooks.push_async_event(type, value) == 0,
          "the fake could not queue event " + std::to_string(type));
}

const char* WaitName(rdma::Wait wait) {
  switch (wait) {
    case rdma::Wait::kCompletion:
      return "completion";
    case rdma::Wait::kTimeout:
      return "timeout";
    case rdma::Wait::kInterrupted:
      return "interrupted";
    case rdma::Wait::kPeerClosed:
      return "peer closed";
    case rdma::Wait::kError:
      return "error";
  }
  return "?";
}

void RequireWait(rdma::CompletionQueue& cq, int timeout_ms, rdma::Wait expected,
                 const std::string& what) {
  std::string error;
  const rdma::Wait got =
      cq.Await(timeout_ms, gufo::net::kInvalidSocket, &error);
  REQUIRE(got == expected, what + ": Await returned " + WaitName(got) +
                               ", expected " + WaitName(expected) +
                               (error.empty() ? "" : " (" + error + ")"));
}

/// Await is not failed; either it armed (kCompletion) or found nothing.
void RequireWaitHealthy(rdma::CompletionQueue& cq, const std::string& what) {
  std::string error;
  const rdma::Wait got = cq.Await(0, gufo::net::kInvalidSocket, &error);
  REQUIRE(got == rdma::Wait::kCompletion || got == rdma::Wait::kTimeout,
          what + ": Await returned " + WaitName(got) + " (" + error + ")");
}

void RequireHealthy(rdma::Device& device, const std::string& what) {
  std::string error;
  REQUIRE(device.CheckEvents(&error), what + ": " + error);
}

void RequireHealthy(rdma::QueuePair& qp, const std::string& what) {
  std::string error;
  REQUIRE(qp.CheckEvents(&error), what + ": " + error);
}

template<typename T>
T Made(T made, const std::string& what, const std::string& error) {
  REQUIRE(made != nullptr, what + " failed: " + error);
  return made;
}

void Run(bool old) {
  std::string error;
  REQUIRE(rdma::Available(&error), "libibverbs did not load: " + error);
  const Hooks hooks = LoadHooks();

  // 1. Devices: fake1 fails to open without hiding fake0.
  std::vector<rdma::DeviceInfo> devices;
  REQUIRE(rdma::ListDevices(&devices, &error), "ListDevices failed: " + error);
  REQUIRE(devices.size() == 2,
          "expected fake0 and fake1, listed " + std::to_string(devices.size()));
  const rdma::DeviceInfo& listed = devices[0];
  REQUIRE(
      listed.name == "fake0" && listed.error.empty(),
      "fake0 listed as " + listed.name + " with error '" + listed.error + "'");
  REQUIRE(listed.ports.size() == 1 && listed.ports[0].number == 1 &&
              listed.ports[0].active && listed.ports[0].mtu == 5 &&
              listed.ports[0].link_layer == rdma::LinkLayer::kEthernet,
          "fake0 port 1 is not the active Ethernet port of MTU 5");
  const auto& gids = listed.ports[0].gids;
  REQUIRE(gids.size() == 2 && gids[0].index == 0 && gids[1].index == 1 &&
              gids[1].gid[15] == 2,
          "fake0 does not list its two GIDs");
  const auto v1 = old ? rdma::GidType::kInfiniBand : rdma::GidType::kRoceV1;
  const auto v2 = old ? rdma::GidType::kInfiniBand : rdma::GidType::kRoceV2;
  REQUIRE(gids[0].type == v1 && gids[1].type == v2,
          old ? "without _ibv_query_gid_ex GIDs must read as InfiniBand"
              : "GID types are not RoCE v1 and v2");
  REQUIRE(devices[1].name == "fake1" && !devices[1].error.empty() &&
              devices[1].ports.empty(),
          "fake1, which cannot be opened, has no error or lists ports");

  // 2. Opening, and a GID index out of range.
  auto device =
      Made(rdma::Device::Open("fake0", 1, 1, &error), "Open fake0", error);
  REQUIRE(device->gid()[15] == 2 && device->mtu() == 5,
          "fake0 opened with the wrong GID or MTU");
  std::string bad_gid;
  REQUIRE(rdma::Device::Open("fake0", 1, 300, &bad_gid) == nullptr &&
              !bad_gid.empty(),
          "GID index 300 opened or gave no reason");

  // 3. Two queue pairs on one shared completion queue.
  auto shared = Made(rdma::CompletionQueue::Create(*device, 64, &error),
                     "shared completion queue", error);
  auto qp_a =
      Made(rdma::QueuePair::Create(*device, *shared, *shared, 16, 16, &error),
           "queue pair A", error);
  auto qp_b =
      Made(rdma::QueuePair::Create(*device, *shared, *shared, 16, 16, &error),
           "queue pair B", error);
  const rdma::Peer peer{device->gid(), 7, 1, 5};
  REQUIRE(qp_a->Connect(peer, &error) && qp_b->Connect(peer, &error),
          "Connect failed: " + error);
  auto region = Made(rdma::Region::Register(*device, 4096, true, &error),
                     "Register", error);

  // 4. A write with immediate into a buffer-less receive, and a zero-length
  // send with immediate.
  REQUIRE(qp_a->PostReceive(41, &error), "PostReceive failed: " + error);
  REQUIRE(hooks.complete_receive(qp_a->number(), kReceiveWriteWithImmediate,
                                 htonl(0xa1b2c3d4U), 0) == 0,
          "the fake saw no posted receive on queue pair A");
  rdma::Completion completion[16];
  REQUIRE(shared->Poll(completion, 16, &error) == 1,
          "polled no receive completion: " + error);
  REQUIRE(
      completion[0].kind == rdma::CompletionKind::kReceiveWrite &&
          completion[0].receive && completion[0].id == 41 &&
          completion[0].queue_pair == qp_a->number(),
      "the write with immediate decoded with the wrong kind, id or queue pair");
  REQUIRE(completion[0].immediate == 0xa1b2c3d4U,
          "the immediate is not in host byte order");
  REQUIRE(qp_a->PostSend(42, *region, 0, 0, &error, 0x01020304U),
          "PostSend failed: " + error);
  int opcode = -1;
  int num_sge = -1;
  std::uint32_t imm = 0;
  hooks.last_send(&opcode, &num_sge, &imm);
  REQUIRE(opcode == 3 && num_sge == 0 && imm == htonl(0x01020304U),
          "a zero-length send with immediate posted opcode " +
              std::to_string(opcode) + ", " + std::to_string(num_sge) +
              " pieces, immediate " + std::to_string(imm));
  REQUIRE(shared->Poll(completion, 16, &error) == 1 &&
              completion[0].kind == rdma::CompletionKind::kSend &&
              completion[0].id == 42 && !completion[0].receive,
          "the send did not complete as kSend: " + error);

  // 5. Arm, then poll, then sleep.
  const auto start = std::chrono::steady_clock::now();
  RequireWait(*shared, 1000, rdma::Wait::kCompletion, "first Await (arms)");
  REQUIRE(
      std::chrono::steady_clock::now() - start < std::chrono::milliseconds(50),
      "the arming Await slept instead of returning to poll");
  const auto idle = std::chrono::steady_clock::now();
  RequireWait(*shared, 60, rdma::Wait::kTimeout, "idle Await");
  const auto slept = std::chrono::steady_clock::now() - idle;
  REQUIRE(slept >= std::chrono::milliseconds(50) &&
              slept < std::chrono::milliseconds(500),
          "the idle Await did not wait about its timeout");
  REQUIRE(qp_a->PostReceive(43, &error), "PostReceive failed: " + error);
  std::thread completer([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    hooks.complete_receive(qp_a->number(), kReceiveWriteWithImmediate, 0, 0);
  });
  RequireWait(*shared, 2000, rdma::Wait::kCompletion, "Await on a completion");
  completer.join();
  REQUIRE(shared->Poll(completion, 16, &error) == 1 && completion[0].id == 43,
          "the completion that woke Await was not polled");

  // 6. A fatal queue pair B fails B and the shared queue, not A.
  Push(hooks, kEventQpFatal, qp_b->number());
  REQUIRE(!qp_b->CheckEvents(&error) &&
              Contains(error, "queue pair " + std::to_string(qp_b->number())),
          "queue pair B's fatal event was not reported naming it: " + error);
  RequireHealthy(*qp_a, "queue pair A failed with B");
  RequireWait(*shared, 0, rdma::Wait::kError, "shared queue with B fatal");

  // 7. A new queue pair reusing B's number starts healthy.
  const std::uint32_t reused = qp_b->number();
  qp_b.reset();
  RequireWaitHealthy(*shared, "shared queue after B was destroyed");
  hooks.set_next_qp_num(reused);
  auto fresh = Made(rdma::CompletionQueue::Create(*device, 16, &error),
                    "fresh completion queue", error);
  auto qp_c =
      Made(rdma::QueuePair::Create(*device, *fresh, *fresh, 16, 16, &error),
           "queue pair C", error);
  REQUIRE(qp_c->number() == reused, "the fake did not reuse the number");
  RequireHealthy(*qp_c, "a queue pair reusing a failed number");
  RequireWaitHealthy(*fresh, "a fresh queue with a reused queue pair number");

  // 8. The port going down and coming back; another port does not count.
  Push(hooks, kEventPortError, 1);
  REQUIRE(!device->CheckEvents(&error) && Contains(error, "port 1"),
          "a port error was not reported: " + error);
  RequireWait(*fresh, 0, rdma::Wait::kError, "Await with the port down");
  Push(hooks, kEventPortActive, 1);
  RequireHealthy(*device, "the port came back");
  Push(hooks, kEventPortError, 2);
  RequireHealthy(*device, "another port's error");
  RequireWaitHealthy(*fresh, "another port's error");

  // 8b. An event that arrives while a wait sleeps wakes it with the failure.
  {
    auto sleeping = Made(rdma::CompletionQueue::Create(*device, 16, &error),
                         "sleeping completion queue", error);
    RequireWait(*sleeping, 0, rdma::Wait::kCompletion, "arming before sleep");
    std::thread later([&hooks] {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      Push(hooks, kEventPortError, 1);
    });
    const auto start = std::chrono::steady_clock::now();
    std::string slept;
    const rdma::Wait got =
        sleeping->Await(5000, gufo::net::kInvalidSocket, &slept);
    later.join();
    const auto waited = std::chrono::steady_clock::now() - start;
    REQUIRE(got == rdma::Wait::kError && Contains(slept, "port 1") &&
                waited < std::chrono::seconds(2),
            std::string("a sleeping wait missed the port going down: ") +
                WaitName(got) + " " + slept);
    Push(hooks, kEventPortActive, 1);
    RequireHealthy(*device, "the port came back after the sleeping wait");
  }

  // 9. An overrun completion queue fails only itself.
  auto overrun = Made(rdma::CompletionQueue::Create(*device, 16, &error),
                      "overrun completion queue", error);
  Push(hooks, kEventCqError, static_cast<std::uint32_t>(hooks.cq_serial()));
  RequireWait(*overrun, 0, rdma::Wait::kError, "the overrun queue");
  RequireWaitHealthy(*fresh, "another queue than the overrun one");

  // 10. A good completion before a failed one is returned first.
  auto ordered = Made(rdma::CompletionQueue::Create(*device, 16, &error),
                      "ordered completion queue", error);
  auto qp_d =
      Made(rdma::QueuePair::Create(*device, *ordered, *ordered, 16, 16, &error),
           "queue pair D", error);
  REQUIRE(qp_d->PostSend(50, *region, 0, 8, &error),
          "PostSend failed: " + error);
  hooks.fail_next_send(kStatusRemoteAccess);
  REQUIRE(qp_d->PostSend(51, *region, 0, 8, &error),
          "PostSend failed: " + error);
  REQUIRE(ordered->Poll(completion, 16, &error) == 1 && completion[0].id == 50,
          "the good completion before a failed one was not returned alone");
  std::string failed;
  REQUIRE(ordered->Poll(completion, 16, &failed) == -1,
          "the failed completion was not reported by the next poll");
  REQUIRE(Contains(failed, "work request 51") && Contains(failed, "status 10"),
          "the failure does not name the request and status: " + failed);
  REQUIRE(old || Contains(failed, "remote access error"),
          "the failure does not name the status: " + failed);
  REQUIRE(ordered->Poll(completion, 16, &error) == -1,
          "a failed queue polled clean again");
  REQUIRE(!device->LinkStopped(),
          "a remote access error is not a stopped link");

  // 11. DMA-BUF registration needs rdma-core 34.
  const int fd = ::open("/dev/null", O_RDONLY | O_CLOEXEC);
  auto dmabuf =
      rdma::Region::RegisterDmabuf(*device, fd, 0, 4096, 0x10000, true, &error);
  ::close(fd);
  if (old) {
    REQUIRE(dmabuf == nullptr && Contains(error, "rdma-core 34"),
            "DMA-BUF registration without ibv_reg_dmabuf_mr: " + error);
  } else {
    REQUIRE(dmabuf != nullptr && dmabuf->remote_key() == 0x44,
            "DMA-BUF registration failed: " + error);
  }

  // 12. A fatal device error fails everything.
  Push(hooks, kEventDeviceFatal, 0);
  REQUIRE(!device->CheckEvents(&error) && Contains(error, "fatal"),
          "a fatal device error was not reported: " + error);
  RequireWait(*fresh, 0, rdma::Wait::kError,
              "Await after a fatal device error");

  // 13. A flushed or retry-exceeded work request, or a queue pair that is
  // not connected, is a link the driver stopped: each fails and marks its
  // device, and only its device.
  for (const int status : {kStatusWorkRequestFlushed, kStatusRetryExceeded}) {
    auto stopped = Made(rdma::Device::Open("fake0", 1, 1, &error),
                        "Open fake0 again", error);
    auto other = Made(rdma::Device::Open("fake0", 1, 1, &error),
                      "Open fake0 once more", error);
    auto cq = Made(rdma::CompletionQueue::Create(*stopped, 16, &error),
                   "stopped completion queue", error);
    auto qp = Made(rdma::QueuePair::Create(*stopped, *cq, *cq, 16, 16, &error),
                   "stopped queue pair", error);
    auto stopped_region = Made(
        rdma::Region::Register(*stopped, 4096, false, &error), "region", error);
    REQUIRE(!stopped->LinkStopped(), "a fresh device reports a stopped link");
    hooks.fail_next_send(status);
    REQUIRE(qp->PostSend(60, *stopped_region, 0, 8, &error),
            "PostSend failed: " + error);
    std::string flushed;
    REQUIRE(cq->Poll(completion, 16, &flushed) == -1 &&
                Contains(flushed, "work request 60") &&
                Contains(flushed, "status " + std::to_string(status)),
            "the injected completion error was not reported: " + flushed);
    REQUIRE(stopped->LinkStopped(),
            "status " + std::to_string(status) + " did not stop the link");
    REQUIRE(!other->LinkStopped(), "another device reports a stopped link");
  }
  {
    auto stopped = Made(rdma::Device::Open("fake0", 1, 1, &error),
                        "Open fake0 for ENOTCONN", error);
    auto qp = Made(rdma::QueuePair::Create(*stopped, 16, 16, &error),
                   "ENOTCONN queue pair", error);
    auto stopped_region = Made(
        rdma::Region::Register(*stopped, 4096, false, &error), "region", error);
    hooks.fail_next_post(EINVAL);
    std::string posted;
    REQUIRE(!qp->PostSend(70, *stopped_region, 0, 8, &posted) &&
                !stopped->LinkStopped(),
            "EINVAL from post_send stopped the link: " + posted);
    hooks.fail_next_post(ENOTCONN);
    REQUIRE(!qp->PostSend(71, *stopped_region, 0, 8, &posted) &&
                Contains(posted, "RDMA post send") && stopped->LinkStopped(),
            "ENOTCONN from post_send did not stop the link: " + posted);
  }
  {
    // A queue pair the driver cannot create: EINVAL is not a stopped link,
    // ENOTCONN (no live rail) is.
    auto stopped = Made(rdma::Device::Open("fake0", 1, 1, &error),
                        "Open fake0 for create", error);
    std::string created;
    hooks.fail_next_create(EINVAL);
    REQUIRE(rdma::QueuePair::Create(*stopped, 16, 16, &created) == nullptr &&
                !stopped->LinkStopped(),
            "EINVAL from create_qp stopped the link: " + created);
    hooks.fail_next_create(ENOTCONN);
    REQUIRE(rdma::QueuePair::Create(*stopped, 16, 16, &created) == nullptr &&
                Contains(created, "RDMA queue pair") && stopped->LinkStopped(),
            "ENOTCONN from create_qp did not stop the link: " + created);
  }
}

/// After every object is gone: libibverbs waits in destroy for events that
/// were read and not acknowledged, so the leaf must have acknowledged all.
void RequireAcknowledged() {
  const Hooks hooks = LoadHooks();
  REQUIRE(hooks.unacked_destroys() == 0,
          std::to_string(hooks.unacked_destroys()) +
              " queue(s) destroyed with events unacknowledged");
}

}  // namespace

int main(int argc, char** argv) {
  const std::string variant = argc > 1 ? argv[1] : "";
  if (variant != "current" && variant != "old") {
    std::cerr << "usage: platform_rdma_events_test current|old\n";
    return 2;
  }
  try {
    Run(variant == "old");
    RequireAcknowledged();
  } catch (const std::exception& failure) {
    std::cerr << "platform_rdma_events_test (" << variant
              << "): " << failure.what() << '\n';
    return 1;
  }
  return 0;
}
