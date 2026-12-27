// A transfer stream must give its hardware queue back once its lease has been
// waited for. HIP does not document when a stream does that, so this runs on
// the real runtime: when a ROCm update changes it, snapshot copies wait behind
// other sessions' decode steps again, and nothing else would show it.
#include <hip/hip_runtime.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

#include "src/runtime/hip/transfer_pool.hpp"

namespace {
void Check(hipError_t status) {
  if (status != hipSuccess)
    throw std::runtime_error(hipGetErrorString(status));
}

void Require(bool ok, const char* message) {
  if (!ok)
    throw std::runtime_error(message);
}

__global__ void Mark(std::uint32_t* value) { *value += 1; }

// Heads a stand-in for a decode step: keeps its hardware queue busy until
// released.
__global__ void Hold(const volatile std::uint32_t* release,
                     volatile std::uint32_t* started) {
  *started = 1;
  while (!*release)
    __builtin_amdgcn_s_sleep(64);
}

using Lease = std::unique_ptr<gufo::hip::TransferStream>;

// Two leases per stream make the pool a shared one, as the snapshot pool is.
constexpr std::size_t kStreams = 4, kLeases = 2 * kStreams;
constexpr std::uint32_t kDecodePackets = 512;

struct HostWords {
  HostWords() {
    Check(hipHostMalloc(&data, 64 * sizeof(std::uint32_t),
                        hipHostMallocCoherent));
    for (int i = 0; i < 64; ++i)
      data[i] = 0;
  }
  ~HostWords() { (void)hipHostFree(data); }
  HostWords(const HostWords&) = delete;
  HostWords& operator=(const HostWords&) = delete;
  std::uint32_t* data{};
};

template<class Done>
bool WaitFor(Done done) {
  const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (!done()) {
    if (std::chrono::steady_clock::now() > end)
      return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return true;
}
}  // namespace

int main() {
  try {
    HostWords words;
    volatile std::uint32_t* release = words.data;
    volatile std::uint32_t* started = words.data + 1;
    std::uint32_t* marks = words.data + 16;
    gufo::hip::TransferPool pool(kLeases, kStreams);

    // Every stream works once and is waited for. Without a release they now
    // hold both hardware queues between them.
    {
      std::vector<Lease> leases;
      for (std::size_t i = 0; i < kStreams; ++i) {
        leases.push_back(pool.TryAcquire());
        Require(leases.back() != nullptr, "no transfer lease");
        Mark<<<1, 1, 0, leases.back()->Native()>>>(marks + i);
        Check(hipGetLastError());
        Require(leases.back()->Complete().Wait() ==
                    gufo::cache::TransferResult::kSucceeded,
                "first copy failed");
      }
    }

    hipStream_t decode{};
    Check(hipStreamCreateWithFlags(&decode, hipStreamNonBlocking));
    Hold<<<1, 1, 0, decode>>>(const_cast<const std::uint32_t*>(release),
                              const_cast<std::uint32_t*>(started));
    Check(hipGetLastError());
    // HIP compares queues by the packets they still have to read, so the
    // stand-in needs a decode step's worth of them, not one long kernel.
    for (std::uint32_t i = 0; i < kDecodePackets; ++i)
      Mark<<<1, 1, 0, decode>>>(marks + kStreams);
    Check(hipGetLastError());
    const bool running = WaitFor([&] { return *started != 0; });

    // One queue is busy. Every stream must take the other one.
    std::size_t late = 0;
    {
      std::vector<Lease> leases;
      std::vector<gufo::cache::Completion> copies;
      for (std::size_t i = 0; running && i < kStreams; ++i) {
        leases.push_back(pool.TryAcquire());
        if (!leases.back())
          break;
        Mark<<<1, 1, 0, leases.back()->Native()>>>(marks + i);
        copies.push_back(leases.back()->Complete());
      }
      (void)WaitFor([&] {
        late = 0;
        for (const auto& copy : copies)
          late += !copy.Ready();
        return late == 0;
      });
      // Release before anything here can wait for the held queue.
      *release = 1;
      Require(running, "the holding kernel did not start");
      Require(copies.size() == kStreams, "no transfer lease");
      for (auto& copy : copies)
        Require(copy.Wait() == gufo::cache::TransferResult::kSucceeded,
                "second copy failed");
    }
    Check(hipStreamSynchronize(decode));
    Check(hipStreamDestroy(decode));
    for (std::size_t i = 0; i < kStreams; ++i)
      Require(marks[i] == 2, "a copy did not run");
    Require(marks[kStreams] == kDecodePackets, "the stand-in did not run");
    if (late) {
      std::cerr << "FAIL: " << late << " of " << kStreams
                << " transfer streams waited behind a busy hardware queue.\n"
                   "This HIP runtime no longer takes the queue of an idle "
                   "stream back on hipStreamQuery;\n"
                   "see TransferLease::Drain in "
                   "src/runtime/hip/transfer_pool.cpp.\n";
      return 1;
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "transfer_pool_queue_test: " << error.what() << '\n';
    return 1;
  }
}
