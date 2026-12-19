// The TP RDMA communicator's fatal path when the USB4 driver stops the link,
// against the fake libibverbs (tests/platform/os/platform_rdma_fake_verbs.cpp)
// found through LD_LIBRARY_PATH. One rank pairs with itself: the bootstrap
// answers each setup round with this rank's own message as the peer's. An
// exchange's send then completes with an injected Work Request Flushed
// error, or its post fails with ENOTCONN; the exchange must fail at once
// with a message naming the device and the reload of both hosts' drivers,
// and every later exchange must fail the same way instead of waiting. A
// pairing whose queue pair cannot connect (ENOTCONN on ready-to-receive)
// fails the same way.

#include <dlfcn.h>
#include <hip/hip_runtime.h>

#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/platform/os/rdma.hpp"
#include "src/runtime/distributed/rdma_communicator.hpp"

namespace {

namespace distributed = gufo::distributed;

constexpr int kStatusWorkRequestFlushed = 5;
constexpr int kStateReadyToReceive = 2;  // enum ibv_qp_state

bool Contains(const std::string& text, const std::string& part) {
  return text.find(part) != std::string::npos;
}

bool Check(bool condition, const std::string& message) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", message.c_str());
  }
  return condition;
}

/// Answers each round with the local message as rank 1 - rank's: the rank
/// word follows magic, version and status in every setup message except the
/// 16-byte ready message, which carries no rank.
class EchoBootstrap final : public distributed::TpBootstrap {
public:
  bool Exchange(std::span<const std::uint8_t> local,
                std::vector<std::uint8_t>* remote,
                std::string* /*error*/) override {
    remote->assign(local.begin(), local.end());
    if (remote->size() > 16) {
      std::uint32_t rank = 0;
      std::memcpy(&rank, remote->data() + 12, sizeof(rank));
      rank ^= 1U;
      std::memcpy(remote->data() + 12, &rank, sizeof(rank));
    }
    return true;
  }
  gufo::net::Socket watch() const noexcept override {
    return gufo::net::kInvalidSocket;
  }
};

struct Hooks {
  void (*fail_next_send)(int);
  void (*fail_next_post)(int);
  void (*fail_next_modify)(int, int);
};

bool LoadHooks(Hooks* hooks) {
  void* library = dlopen("libibverbs.so.1", RTLD_NOW | RTLD_NOLOAD);
  if (library == nullptr) {
    return Check(false, "libibverbs.so.1 is not loaded");
  }
  hooks->fail_next_send = reinterpret_cast<void (*)(int)>(
      dlsym(library, "gufo_fake_fail_next_send"));
  hooks->fail_next_post = reinterpret_cast<void (*)(int)>(
      dlsym(library, "gufo_fake_fail_next_post"));
  hooks->fail_next_modify = reinterpret_cast<void (*)(int, int)>(
      dlsym(library, "gufo_fake_fail_next_modify"));
  return Check(hooks->fail_next_send != nullptr &&
                   hooks->fail_next_post != nullptr &&
                   hooks->fail_next_modify != nullptr,
               "libibverbs.so.1 is not the fake (check LD_LIBRARY_PATH)");
}

/// Pairs, injects the failure and checks the exchange and the next one.
bool RunCase(const std::string& what, const std::string& device,
             const std::function<void()>& inject, const std::string& cause,
             const float* data, hipStream_t stream) {
  EchoBootstrap bootstrap;
  std::string error;
  auto communicator = distributed::CreateRdmaCommunicator(
      {.rank = 0,
       .hip_device = 0,
       .rdma_device = device,
       .rdma_port = 1,
       .gid_index = 1,
       .window_bytes = 64U << 10,
       .device_windows = false,
       .exchange_timeout = std::chrono::seconds(20)},
      bootstrap, &error);
  if (!Check(communicator != nullptr, what + ": pairing failed: " + error)) {
    return false;
  }
  const std::string described = communicator->Describe();
  if (!Check(Contains(described, "rdma_device=fake0") &&
                 Contains(described, "peer_rdma_device=fake0"),
             what + ": the pair is not fake0 / fake0: " + described) ||
      !Check(communicator->BeginOperation(1, &error),
             what + ": BeginOperation failed: " + error)) {
    return false;
  }
  inject();
  const auto start = std::chrono::steady_clock::now();
  const float* peer =
      communicator->ExchangePartial(data, 64 * sizeof(float), stream, &error);
  const auto waited = std::chrono::steady_clock::now() - start;
  if (!Check(peer == nullptr, what + ": the exchange succeeded") ||
      !Check(waited < std::chrono::seconds(5),
             what + ": the exchange waited for its timeout") ||
      !Check(Contains(error, "the RDMA link on fake0 stopped") &&
                 Contains(error, cause) &&
                 Contains(error, "reload the RDMA driver on both hosts") &&
                 Contains(error, "docs/two-machines/troubleshooting.md"),
             what + ": the failure does not name the device and remedy: " +
                 error)) {
    return false;
  }
  std::string later;
  const float* again =
      communicator->ExchangePartial(data, 64 * sizeof(float), stream, &later);
  return Check(
      again == nullptr && Contains(later, "the RDMA link on fake0") &&
          Contains(later, "reload the RDMA driver on both hosts"),
      what + ": a later exchange does not fail the same way: " + later);
}

/// A pairing whose queue pair is not connected fails with the remedy.
bool RunSetupCase(const Hooks& hooks) {
  EchoBootstrap bootstrap;
  std::string error;
  hooks.fail_next_modify(kStateReadyToReceive, ENOTCONN);
  auto communicator = distributed::CreateRdmaCommunicator(
      {.rank = 0,
       .hip_device = 0,
       .rdma_device = "fake0",
       .rdma_port = 1,
       .gid_index = 1,
       .window_bytes = 64U << 10,
       .device_windows = false,
       .exchange_timeout = std::chrono::seconds(20)},
      bootstrap, &error);
  return Check(communicator == nullptr,
               "ENOTCONN connect: pairing succeeded") &&
         Check(Contains(error, "the RDMA link on fake0 stopped") &&
                   Contains(error, "RDMA queue pair ready-to-receive") &&
                   Contains(error, "reload the RDMA driver on both hosts"),
               "ENOTCONN connect: the failure does not name the device and "
               "remedy: " +
                   error);
}

}  // namespace

int main() {
  std::string error;
  if (!Check(gufo::platform::rdma::Available(&error),
             "libibverbs did not load: " + error)) {
    return 1;
  }
  Hooks hooks{};
  if (!LoadHooks(&hooks) || !Check(hipSetDevice(0) == hipSuccess, "no GPU")) {
    return 1;
  }
  float* data = nullptr;
  hipStream_t stream = nullptr;
  if (!Check(hipMalloc(&data, 64 * sizeof(float)) == hipSuccess &&
                 hipMemset(data, 0, 64 * sizeof(float)) == hipSuccess &&
                 hipStreamCreate(&stream) == hipSuccess,
             "HIP setup failed")) {
    return 1;
  }
  bool ok = RunCase(
      "flushed send", "fake0",
      [&] { hooks.fail_next_send(kStatusWorkRequestFlushed); }, "status 5",
      data, stream);
  ok = RunCase(
           "ENOTCONN post", "fake0", [&] { hooks.fail_next_post(ENOTCONN); },
           "RDMA post send: " + std::string(std::strerror(ENOTCONN)), data,
           stream) &&
       ok;
  ok = RunSetupCase(hooks) && ok;
  (void)hipStreamDestroy(stream);
  (void)hipFree(data);
  if (ok) {
    std::puts("distributed_rdma_link_stop_test: ok");
  }
  return ok ? 0 : 1;
}
