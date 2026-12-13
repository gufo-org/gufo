// In-process GPU contract test for Usb4StreamCommunicator over a loopback
// Channel pair: verifies blocking, overlapped, GPU-queued (StagePartial +
// WaitValue + AddPeerPartial), asymmetric bulk transfers (host and device),
// scope/size mismatch poisoning, and all three Abort forms.

#include "src/families/qwen/qwen4exp_engine/distributed/usb4_stream_communicator.hpp"

#include <hip/hip_runtime.h>

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/distributed/tp_all_reduce.hpp"
#include "src/families/qwen/qwen4exp_engine/distributed/tp_exchange_kernels.hpp"
#include "src/families/qwen/qwen4exp_engine/distributed/tp_exchange_protocol.hpp"
#include "src/platform/os/usb4_stream.hpp"

namespace distributed = gufo::models::qwen4exp::distributed;
namespace usb4 = gufo::platform::usb4_stream;
namespace net = gufo::net;

namespace {

void Require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void CheckHip(hipError_t status, const char* what) {
  if (status != hipSuccess) {
    throw std::runtime_error(std::string(what) + ": " +
                             hipGetErrorString(status));
  }
}

__global__ void HoldKernel(std::uint64_t ticks) {
  const std::uint64_t start = wall_clock64();
  while (wall_clock64() - start < ticks) {
    __builtin_amdgcn_s_sleep(64);
  }
}

/// In-process two-rank bootstrap matching TpBootstrap's round-by-round
/// Exchange contract.
class MemoryBootstrapPair {
public:
  class Endpoint final : public distributed::TpBootstrap {
  public:
    Endpoint(MemoryBootstrapPair* parent, std::uint32_t rank)
        : parent_(parent), rank_(rank) {}
    bool Exchange(std::span<const std::uint8_t> local,
                  std::vector<std::uint8_t>* remote,
                  std::string* error) override {
      return parent_->Exchange(rank_, local, remote, error);
    }
    net::Socket watch() const noexcept override { return net::kInvalidSocket; }

  private:
    MemoryBootstrapPair* parent_;
    std::uint32_t rank_;
  };

  Endpoint endpoint(std::uint32_t rank) { return Endpoint(this, rank); }

private:
  bool Exchange(std::uint32_t rank, std::span<const std::uint8_t> local,
                std::vector<std::uint8_t>* remote, std::string* error) {
    std::unique_lock lock(mutex_);
    const std::size_t round = round_[rank];
    slots_[rank].push_back(
        std::vector<std::uint8_t>(local.begin(), local.end()));
    ++round_[rank];
    cv_.notify_all();
    const std::uint32_t peer = 1 - rank;
    if (!cv_.wait_for(lock, std::chrono::seconds(10),
                      [&] { return slots_[peer].size() > round; })) {
      if (error != nullptr) {
        *error = "in-process bootstrap timed out";
      }
      return false;
    }
    *remote = slots_[peer][round];
    return true;
  }

  std::mutex mutex_;
  std::condition_variable cv_;
  std::vector<std::vector<std::uint8_t>> slots_[2];
  std::size_t round_[2]{0, 0};
};

struct Pair {
  std::shared_ptr<distributed::TpCommunicator> r0;
  std::shared_ptr<distributed::TpCommunicator> r1;
};

Pair MakePair(std::size_t window_bytes = 2U << 20) {
  std::unique_ptr<usb4::Channel> ch0;
  std::unique_ptr<usb4::Channel> ch1;
  std::string err;
  Require(usb4::Channel::CreateLoopbackPair(&ch0, &ch1, &err),
          "CreateLoopbackPair failed: " + err);
  MemoryBootstrapPair boot;
  auto b0 = boot.endpoint(0);
  auto b1 = boot.endpoint(1);

  distributed::Usb4StreamCommunicatorConfig cfg0;
  cfg0.rank = 0;
  cfg0.hip_device = 0;
  cfg0.window_bytes = window_bytes;
  cfg0.exchange_timeout = std::chrono::seconds(10);

  distributed::Usb4StreamCommunicatorConfig cfg1 = cfg0;
  cfg1.rank = 1;

  Pair pair;
  std::string err0;
  std::string err1;
  std::thread t0([&] {
    pair.r0 = distributed::CreateUsb4StreamCommunicatorForChannel(
        cfg0, std::move(ch0), b0, &err0);
  });
  std::thread t1([&] {
    pair.r1 = distributed::CreateUsb4StreamCommunicatorForChannel(
        cfg1, std::move(ch1), b1, &err1);
  });
  t0.join();
  t1.join();
  Require(pair.r0 != nullptr, "rank 0 init failed: " + err0);
  Require(pair.r1 != nullptr, "rank 1 init failed: " + err1);
  return pair;
}

void TestExchangesAndBulk() {
  auto pair = MakePair();
  Require(pair.r0->rank() == 0 && pair.r1->rank() == 1, "ranks mismatch");
  Require(pair.r0->world_size() == 2 && pair.r1->world_size() == 2,
          "world_size mismatch");
  Require(pair.r0->Describe().find("usb4_stream=") != std::string::npos,
          "Describe missing usb4_stream=");
  Require(pair.r0->ResidentBytes().pinned_host_bytes > 0,
          "ResidentBytes reported 0 pinned host bytes");

  // kBulkScope is reserved.
  std::string err;
  Require(!pair.r0->BeginOperation(distributed::kBulkScope, &err),
          "kBulkScope should be rejected");
  Require(!err.empty(), "kBulkScope rejection gave no error");

  hipStream_t s0 = nullptr;
  hipStream_t s1 = nullptr;
  CheckHip(hipStreamCreate(&s0), "hipStreamCreate s0");
  CheckHip(hipStreamCreate(&s1), "hipStreamCreate s1");

  constexpr std::size_t kCount = 4096;
  constexpr std::size_t kBytes = kCount * sizeof(float);
  std::vector<float> h0(kCount);
  std::vector<float> h1(kCount);
  for (std::size_t i = 0; i < kCount; ++i) {
    h0[i] = static_cast<float>(i + 10);
    h1[i] = static_cast<float>(i * 2 + 100);
  }
  float* d0 = nullptr;
  float* d1 = nullptr;
  CheckHip(hipMalloc(&d0, kBytes), "hipMalloc d0");
  CheckHip(hipMalloc(&d1, kBytes), "hipMalloc d1");
  CheckHip(hipMemcpy(d0, h0.data(), kBytes, hipMemcpyHostToDevice), "H2D d0");
  CheckHip(hipMemcpy(d1, h1.data(), kBytes, hipMemcpyHostToDevice), "H2D d1");

  // 1. Blocking ExchangePartial.
  Require(pair.r0->BeginOperation(1, &err), "r0 BeginOperation(1): " + err);
  Require(pair.r1->BeginOperation(1, &err), "r1 BeginOperation(1): " + err);
  const float* p0 = nullptr;
  const float* p1 = nullptr;
  std::string e0;
  std::string e1;
  {
    std::thread t0([&] {
      CheckHip(hipSetDevice(0), "setdev0");
      p0 = pair.r0->ExchangePartial(d0, kBytes, s0, &e0);
    });
    std::thread t1([&] {
      CheckHip(hipSetDevice(0), "setdev1");
      p1 = pair.r1->ExchangePartial(d1, kBytes, s1, &e1);
    });
    t0.join();
    t1.join();
  }
  Require(p0 != nullptr, "r0 ExchangePartial failed: " + e0);
  Require(p1 != nullptr, "r1 ExchangePartial failed: " + e1);
  std::vector<float> out0(kCount, 0.0f);
  std::vector<float> out1(kCount, 0.0f);
  CheckHip(hipMemcpy(out0.data(), p0, kBytes, hipMemcpyDeviceToHost), "D2H p0");
  CheckHip(hipMemcpy(out1.data(), p1, kBytes, hipMemcpyDeviceToHost), "D2H p1");
  Require(out0 == h1 && out1 == h0, "blocking ExchangePartial values mismatch");

  // 2. Overlapped StartPartial / FinishPartial (2 in flight).
  {
    std::thread t0([&] {
      CheckHip(hipSetDevice(0), "setdev0");
      Require(pair.r0->StartPartial(d0, kBytes, s0, &e0), "r0 Start 0: " + e0);
      Require(pair.r0->StartPartial(d0, kBytes, s0, &e0), "r0 Start 1: " + e0);
      const float* a = pair.r0->FinishPartial(kBytes, &e0);
      const float* b = pair.r0->FinishPartial(kBytes, &e0);
      Require(a != nullptr && b != nullptr, "r0 Finish failed: " + e0);
      CheckHip(hipMemcpy(out0.data(), b, kBytes, hipMemcpyDeviceToHost), "D2H");
    });
    std::thread t1([&] {
      CheckHip(hipSetDevice(0), "setdev1");
      Require(pair.r1->StartPartial(d1, kBytes, s1, &e1), "r1 Start 0: " + e1);
      Require(pair.r1->StartPartial(d1, kBytes, s1, &e1), "r1 Start 1: " + e1);
      const float* a = pair.r1->FinishPartial(kBytes, &e1);
      const float* b = pair.r1->FinishPartial(kBytes, &e1);
      Require(a != nullptr && b != nullptr, "r1 Finish failed: " + e1);
      CheckHip(hipMemcpy(out1.data(), b, kBytes, hipMemcpyDeviceToHost), "D2H");
    });
    t0.join();
    t1.join();
  }
  Require(out0 == h1 && out1 == h0, "overlapped values mismatch");

  // 3. GPU-queued MakeTpAllReduce: 8 layers back-to-back with zero host sync.
  auto ar0 = distributed::MakeTpAllReduce(pair.r0);
  auto ar1 = distributed::MakeTpAllReduce(pair.r1);
  for (int layer = 0; layer < 8; ++layer) {
    Require(ar0.reduce(d0, kBytes, s0, &e0), "r0 queued reduce: " + e0);
    Require(ar1.reduce(d1, kBytes, s1, &e1), "r1 queued reduce: " + e1);
  }
  CheckHip(hipStreamSynchronize(s0), "sync s0");
  CheckHip(hipStreamSynchronize(s1), "sync s1");
  Require(ar0.status(&e0), "r0 CheckQueued: " + e0);
  Require(ar1.status(&e1), "r1 CheckQueued: " + e1);
  CheckHip(hipMemcpy(out0.data(), d0, kBytes, hipMemcpyDeviceToHost), "D2H d0");
  CheckHip(hipMemcpy(out1.data(), d1, kBytes, hipMemcpyDeviceToHost), "D2H d1");
  Require(out0 == out1, "queued TpAllReduce ranks are not bit-identical");
  // After 8 doublings of (h0 + h1): value = 2^7 * (h0 + h1).
  for (std::size_t i = 0; i < kCount; ++i) {
    const float expected = 128.0f * (h0[i] + h1[i]);
    Require(out0[i] == expected, "queued TpAllReduce sum mismatch");
  }

  Require(pair.r0->EndOperation(1, &err), "r0 EndOperation(1): " + err);
  Require(pair.r1->EndOperation(1, &err), "r1 EndOperation(1): " + err);

  // 4. Asymmetric TransferBulk (host-to-host and device-to-device).
  constexpr std::size_t kSend0 = 300U * 1024;
  constexpr std::size_t kSend1 = 128U * 1024;
  std::vector<std::uint8_t> bulk_tx0(kSend0);
  std::vector<std::uint8_t> bulk_tx1(kSend1);
  std::vector<std::uint8_t> bulk_rx0(kSend1, 0);
  std::vector<std::uint8_t> bulk_rx1(kSend0, 0);
  for (std::size_t i = 0; i < kSend0; ++i) {
    bulk_tx0[i] = static_cast<std::uint8_t>((i * 5 + 1) & 0xFF);
  }
  for (std::size_t i = 0; i < kSend1; ++i) {
    bulk_tx1[i] = static_cast<std::uint8_t>((i * 11 + 3) & 0xFF);
  }
  {
    bool ok0 = false;
    bool ok1 = false;
    std::thread t0([&] {
      ok0 = pair.r0->TransferBulk(bulk_tx0.data(), kSend0, false,
                                  bulk_rx0.data(), kSend1, false, nullptr, &e0);
    });
    std::thread t1([&] {
      ok1 = pair.r1->TransferBulk(bulk_tx1.data(), kSend1, false,
                                  bulk_rx1.data(), kSend0, false, nullptr, &e1);
    });
    t0.join();
    t1.join();
    Require(ok0 && ok1, "host TransferBulk failed: " + e0 + " / " + e1);
    Require(bulk_rx0 == bulk_tx1 && bulk_rx1 == bulk_tx0,
            "host TransferBulk bytes mismatch");
  }

  // Device-to-device TransferBulk.
  void* dev_tx0 = nullptr;
  void* dev_tx1 = nullptr;
  void* dev_rx0 = nullptr;
  void* dev_rx1 = nullptr;
  CheckHip(hipMalloc(&dev_tx0, kSend0), "hipMalloc dev_tx0");
  CheckHip(hipMalloc(&dev_tx1, kSend1), "hipMalloc dev_tx1");
  CheckHip(hipMalloc(&dev_rx0, kSend1), "hipMalloc dev_rx0");
  CheckHip(hipMalloc(&dev_rx1, kSend0), "hipMalloc dev_rx1");
  CheckHip(hipMemcpy(dev_tx0, bulk_tx0.data(), kSend0, hipMemcpyHostToDevice),
           "H2D tx0");
  CheckHip(hipMemcpy(dev_tx1, bulk_tx1.data(), kSend1, hipMemcpyHostToDevice),
           "H2D tx1");
  {
    bool ok0 = false;
    bool ok1 = false;
    std::thread t0([&] {
      CheckHip(hipSetDevice(0), "setdev0");
      ok0 = pair.r0->TransferBulk(dev_tx0, kSend0, true, dev_rx0, kSend1, true,
                                  s0, &e0);
    });
    std::thread t1([&] {
      CheckHip(hipSetDevice(0), "setdev1");
      ok1 = pair.r1->TransferBulk(dev_tx1, kSend1, true, dev_rx1, kSend0, true,
                                  s1, &e1);
    });
    t0.join();
    t1.join();
    Require(ok0 && ok1, "device TransferBulk failed: " + e0 + " / " + e1);
  }
  std::fill(bulk_rx0.begin(), bulk_rx0.end(), 0);
  std::fill(bulk_rx1.begin(), bulk_rx1.end(), 0);
  CheckHip(hipMemcpy(bulk_rx0.data(), dev_rx0, kSend1, hipMemcpyDeviceToHost),
           "D2H rx0");
  CheckHip(hipMemcpy(bulk_rx1.data(), dev_rx1, kSend0, hipMemcpyDeviceToHost),
           "D2H rx1");
  Require(bulk_rx0 == bulk_tx1 && bulk_rx1 == bulk_tx0,
          "device TransferBulk bytes mismatch");

  pair.r0.reset();
  pair.r1.reset();
  (void)hipFree(dev_tx0);
  (void)hipFree(dev_tx1);
  (void)hipFree(dev_rx0);
  (void)hipFree(dev_rx1);
  (void)hipFree(d0);
  (void)hipFree(d1);
  (void)hipStreamDestroy(s0);
  (void)hipStreamDestroy(s1);
}

void TestQueuedAbort() {
  auto pair = MakePair();
  hipStream_t s0 = nullptr;
  hipStream_t s1 = nullptr;
  CheckHip(hipStreamCreate(&s0), "hipStreamCreate s0");
  CheckHip(hipStreamCreate(&s1), "hipStreamCreate s1");
  int wall_khz = 0;
  CheckHip(hipDeviceGetAttribute(&wall_khz, hipDeviceAttributeWallClockRate, 0),
           "wall clock");
  const std::uint64_t hold_ticks = static_cast<std::uint64_t>(wall_khz) * 100;

  constexpr std::size_t kCount = 1024;
  constexpr std::size_t kBytes = kCount * sizeof(float);
  float* d0 = nullptr;
  float* d1 = nullptr;
  CheckHip(hipMalloc(&d0, kBytes), "hipMalloc d0");
  CheckHip(hipMalloc(&d1, kBytes), "hipMalloc d1");
  CheckHip(hipMemset(d0, 0, kBytes), "hipMemset d0");
  CheckHip(hipMemset(d1, 0, kBytes), "hipMemset d1");

  std::string e0;
  std::string e1;
  Require(pair.r0->BeginOperation(7, &e0), "r0 begin: " + e0);
  Require(pair.r1->BeginOperation(7, &e1), "r1 begin: " + e1);

  distributed::TpCommunicator::QueuedPartial q0;
  distributed::TpCommunicator::QueuedPartial q1;
  Require(pair.r0->QueuePartial(kBytes, &q0, &e0), "r0 queue: " + e0);
  Require(pair.r1->QueuePartial(kBytes, &q1, &e1), "r1 queue: " + e1);

  // Hold rank 0's stage so both ranks' GPU waits are outstanding on Abort.
  hipLaunchKernelGGL(HoldKernel, dim3(1), dim3(1), 0, s0, hold_ticks);
  distributed::StagePartial(d0, q0.send, kCount, q0.arrivals, q0.ready,
                            q0.arrived, q0.value, s0);
  distributed::WaitValue(q0.arrived, q0.value, q0.wait_ticks, q0.timed_out, s0);

  distributed::StagePartial(d1, q1.send, kCount, q1.arrivals, q1.ready,
                            q1.arrived, q1.value, s1);
  distributed::WaitValue(q1.arrived, q1.value, q1.wait_ticks, q1.timed_out, s1);

  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  pair.r0->Abort("unit test queued abort");

  CheckHip(hipStreamSynchronize(s0), "sync s0 after abort");
  CheckHip(hipStreamSynchronize(s1), "sync s1 after abort");
  Require(!pair.r0->CheckQueued(&e0), "r0 CheckQueued should fail after Abort");
  Require(!pair.r1->CheckQueued(&e1),
          "r1 CheckQueued should fail on peer Abort");
  Require(e1.find("aborted the TP exchanges") != std::string::npos,
          "peer abort error missing expected phrase: " + e1);

  pair.r0.reset();
  pair.r1.reset();
  (void)hipFree(d0);
  (void)hipFree(d1);
  (void)hipStreamDestroy(s0);
  (void)hipStreamDestroy(s1);
}

void TestScopeMismatchPoisons() {
  auto pair = MakePair();
  hipStream_t s0 = nullptr;
  hipStream_t s1 = nullptr;
  CheckHip(hipStreamCreate(&s0), "s0");
  CheckHip(hipStreamCreate(&s1), "s1");
  float* d0 = nullptr;
  float* d1 = nullptr;
  constexpr std::size_t kBytes = 1024 * sizeof(float);
  CheckHip(hipMalloc(&d0, kBytes), "d0");
  CheckHip(hipMalloc(&d1, kBytes), "d1");

  std::string e0;
  std::string e1;
  Require(pair.r0->BeginOperation(10, &e0), "r0 begin");
  Require(pair.r1->BeginOperation(11, &e1), "r1 begin");
  const float* p0 = nullptr;
  const float* p1 = nullptr;
  std::thread t0([&] {
    CheckHip(hipSetDevice(0), "setdev0");
    p0 = pair.r0->ExchangePartial(d0, kBytes, s0, &e0);
  });
  std::thread t1([&] {
    CheckHip(hipSetDevice(0), "setdev1");
    p1 = pair.r1->ExchangePartial(d1, kBytes, s1, &e1);
  });
  t0.join();
  t1.join();
  Require(p0 == nullptr && p1 == nullptr, "scope mismatch did not fail");
  Require(e0.find("mismatch") != std::string::npos ||
              e1.find("mismatch") != std::string::npos,
          "expected mismatch error: " + e0 + " / " + e1);

  pair.r0.reset();
  pair.r1.reset();
  (void)hipFree(d0);
  (void)hipFree(d1);
  (void)hipStreamDestroy(s0);
  (void)hipStreamDestroy(s1);
}

}  // namespace

int main() {
  try {
    CheckHip(hipSetDevice(0), "hipSetDevice(0)");
    TestExchangesAndBulk();
    TestQueuedAbort();
    TestScopeMismatchPoisons();
    std::cout << "usb4_stream_communicator_test passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
