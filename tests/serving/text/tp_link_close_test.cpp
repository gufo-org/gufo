// The orderly end of a TP=2 connection over RDMA, against a fake libibverbs
// (tests/platform/os/platform_rdma_fake_verbs.cpp) that carries each send to
// the peer after a delay and drops what is under way when the queue pair goes:
// the last frame still reaches the peer, and the wait for it is bounded.

#include <dlfcn.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <exception>
#include <functional>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "src/platform/os/net.hpp"
#include "src/serving/text/tp_bulk.hpp"
#include "src/serving/text/tp_control.hpp"

namespace {

using namespace gufo::server;
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

#define REQUIRE(condition, message)      \
  do {                                   \
    if (!(condition)) {                  \
      throw std::runtime_error(message); \
    }                                    \
  } while (false)

/// A control hook of the fake libibverbs.
template<typename Hook>
Hook* FakeHook(const char* name) {
  void* library = dlopen("libibverbs.so.1", RTLD_NOW | RTLD_NOLOAD);
  REQUIRE(library != nullptr, "libibverbs.so.1 is not loaded");
  auto* hook = reinterpret_cast<Hook*>(dlsym(library, name));
  REQUIRE(hook != nullptr, "libibverbs.so.1 is not the fake");
  return hook;
}

/// Sends arrive `delay` after their post from now on.
void CarrySends(std::chrono::microseconds delay, bool wakes = true) {
  FakeHook<void(int, int)>("gufo_fake_carry_sends")(
      static_cast<int>(delay.count()), wakes ? 1 : 0);
}

TpLinkOptions Options() {
  TpLinkOptions options;
  options.bind_address = "127.0.0.1";
  options.host = "127.0.0.1";
  options.token = "0123456789abcdef0123456789abcdef";
  options.pair_timeout = 10s;
  options.transport = TpTransport::kRdma;
  options.rdma_device = "fake0";
  return options;
}

template<typename Channel>
struct Ranks {
  std::shared_ptr<Channel> rank0, rank1;

  Ranks() {
    auto options = Options();
    std::string error0, error1;
    const auto listener = TpBind(options, &error0);
    REQUIRE(listener != gufo::net::kInvalidSocket, error0);
    options.port = gufo::net::LocalPort(listener);
    std::thread connect([&] { rank1 = Channel::Connect(options, &error1); });
    rank0 = Channel::Accept(listener, options, &error0);
    connect.join();
    REQUIRE(rank0 && rank1, "pairing: " + error0 + " / " + error1);
  }
};

struct ControlRanks : Ranks<TpControlChannel> {
  ControlRanks() {
    std::string error0, error1;
    bool ok1 = false;
    const auto config = [](std::uint32_t rank) {
      return TpControlConfig{.rank = rank,
                             .world_size = 2,
                             .max_context = 4096,
                             .max_draft_tokens = 7,
                             .use_mtp = false,
                             .prefill_chunk_tokens = 512};
    };
    std::thread other([&] { ok1 = rank1->Handshake(config(1), &error1); });
    const bool ok0 = rank0->Handshake(config(0), &error0);
    other.join();
    REQUIRE(ok0 && ok1, "handshake: " + error0 + " / " + error1);
  }
};

/// Rank 0 says goodbye and goes at once; rank 1 must get the goodbye.
void GoodbyeArrives() {
  ControlRanks ranks;
  std::string error0, error1;
  TpControlCommand command;
  bool received = false;
  std::thread worker(
      [&] { received = ranks.rank1->ReceiveCommand(&command, &error1); });
  std::this_thread::sleep_for(5ms);  // rank 1 waits in the receive
  const bool sent = ranks.rank0->SendCommand(
      {.sequence = 0, .kind = TpControlCommandKind::kGoodbye}, &error0);
  ranks.rank0.reset();
  worker.join();
  REQUIRE(sent, "goodbye not sent: " + error0);
  REQUIRE(received, "rank 1 lost the goodbye: " + error1);
  REQUIRE(command.kind == TpControlCommandKind::kGoodbye, "not a goodbye");
}

/// Several buffers of a last frame arrive before the connection ends.
void LastBulkFrameArrives() {
  Ranks<TpBulkSocket> ranks;
  std::string error0, error1;
  const std::vector<std::byte> payload(300000, std::byte{7});
  std::vector<std::byte> got(payload.size());
  bool received = false;
  std::thread reader([&] {
    TpBulkHeader header;
    received = ranks.rank1->ReceiveHeader(&header, &error1) &&
               header.bytes == got.size() &&
               ranks.rank1->ReceivePayload(got, &error1);
  });
  const bool sent = ranks.rank0->Send(
      {.kind = TpBulkKind::kHello, .bytes = payload.size()}, payload, &error0);
  const bool drained = ranks.rank0->Drain(1s);
  ranks.rank0->Shutdown();
  ranks.rank0.reset();
  reader.join();
  REQUIRE(sent && drained, "last frame not sent: " + error0);
  REQUIRE(received && got == payload, "last frame lost: " + error1);
}

/// A frame that arrived without waking the receiver counts, not only the
/// closed connection that wakes it.
void ArrivedFrameBeforeClosedPeer() {
  Ranks<TpBulkSocket> ranks;
  CarrySends(1ms, /*wakes=*/false);
  std::string error;
  bool received = false;
  TpBulkHeader header;
  std::thread reader(
      [&] { received = ranks.rank1->ReceiveHeader(&header, &error); });
  std::this_thread::sleep_for(20ms);  // the reader waits
  const bool sent =
      ranks.rank0->Send({.kind = TpBulkKind::kHello}, {}, nullptr);
  const bool drained = ranks.rank0->Drain(1s);
  ranks.rank0->Shutdown();
  reader.join();
  REQUIRE(sent && drained, "last frame not sent");
  REQUIRE(received, "an arrived frame was dropped: " + error);
  TpBulkHeader none;
  REQUIRE(!ranks.rank1->ReceiveHeader(&none, &error) &&
              error == "TP peer closed the connection",
          "wrong end after the last frame: " + error);
}

/// A frame that never arrives, a shut link and a peer that went away do not
/// hold the closing rank.
void DrainIsBounded() {
  const auto drain = [](const std::function<void(Ranks<TpBulkSocket>&)>& before,
                        std::chrono::milliseconds limit, const char* what) {
    Ranks<TpBulkSocket> ranks;
    CarrySends(10min);
    REQUIRE(ranks.rank0->Send({.kind = TpBulkKind::kHello}, {}, nullptr),
            "send");
    before(ranks);
    const auto started = Clock::now();
    const bool drained = ranks.rank0->Drain(limit);
    const auto took = Clock::now() - started;
    CarrySends(3ms);
    REQUIRE(!drained, std::string("drained: ") + what);
    REQUIRE(took < 5s, std::string("the drain hangs: ") + what);
  };
  drain([](auto&) {}, 100ms, "nothing arrives");
  drain([](auto& ranks) { ranks.rank0->Shutdown(); }, 10s, "shut down");
  drain([](auto& ranks) { ranks.rank1.reset(); }, 10s, "peer gone");
}

/// A send that completes with an error has not arrived.
void FailedSendIsNotDrained() {
  Ranks<TpBulkSocket> ranks;
  FakeHook<void(int)>("gufo_fake_fail_next_send")(12);  // retries exceeded
  REQUIRE(ranks.rank0->Send({.kind = TpBulkKind::kHello}, {}, nullptr), "send");
  REQUIRE(!ranks.rank0->Drain(1s), "a failed send counted as arrived");
}

}  // namespace

int main() {
  int failed = 0;
  const auto run = [&](const char* name, void (*test)()) {
    try {
      CarrySends(3ms);
      test();
      std::cout << "ok " << name << "\n";
    } catch (const std::exception& error) {
      ++failed;
      std::cout << "FAIL " << name << ": " << error.what() << "\n";
    }
  };
  run("goodbye arrives", GoodbyeArrives);
  run("last bulk frame arrives", LastBulkFrameArrives);
  run("arrived frame before closed peer", ArrivedFrameBeforeClosedPeer);
  run("drain is bounded", DrainIsBounded);
  run("failed send is not drained", FailedSendIsNotDrained);
  CarrySends(-1us);
  return failed == 0 ? 0 : 1;
}
