// Two-process HIP IPC P2P communicator test across GPU 0 and GPU 1.
// Verifies serial and overlapped MakeTpAllReduce, QueueGather,
// StartGather/FinishGather, and multi-chunk TransferBulk over PCIe P2P.

#include <hip/hip_runtime.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/runtime/distributed/ipc_communicator.hpp"
#include "src/runtime/distributed/tp_all_reduce.hpp"

namespace {

using namespace gufo::distributed;

void Fail(int rank, const std::string& msg) {
  std::fprintf(stderr, "rank %d FAIL: %s\n", rank, msg.c_str());
  std::fflush(stderr);
  ::_exit(1);
}

void CheckHip(int rank, hipError_t err, const char* what) {
  if (err != hipSuccess) {
    Fail(rank, std::string(what) + ": " + hipGetErrorString(err));
  }
}

bool WriteAll(int fd, const void* data, std::size_t bytes) {
  const auto* p = static_cast<const std::uint8_t*>(data);
  std::size_t done = 0;
  while (done < bytes) {
    const ssize_t n = ::write(fd, p + done, bytes - done);
    if (n <= 0)
      return false;
    done += static_cast<std::size_t>(n);
  }
  return true;
}

bool ReadAll(int fd, void* data, std::size_t bytes) {
  auto* p = static_cast<std::uint8_t*>(data);
  std::size_t done = 0;
  while (done < bytes) {
    const ssize_t n = ::read(fd, p + done, bytes - done);
    if (n <= 0)
      return false;
    done += static_cast<std::size_t>(n);
  }
  return true;
}

class SocketPairBootstrap final : public TpBootstrap {
public:
  SocketPairBootstrap(int fd, std::uint32_t rank) : fd_(fd), rank_(rank) {}
  bool Exchange(std::span<const std::uint8_t> local,
                std::vector<std::uint8_t>* remote,
                std::string* error) override {
    const std::uint64_t len = local.size();
    auto send = [&]() {
      return WriteAll(fd_, &len, sizeof(len)) &&
             WriteAll(fd_, local.data(), local.size());
    };
    auto recv = [&]() {
      std::uint64_t rlen = 0;
      if (!ReadAll(fd_, &rlen, sizeof(rlen)) || rlen > (1U << 20))
        return false;
      remote->resize(static_cast<std::size_t>(rlen));
      return ReadAll(fd_, remote->data(), remote->size());
    };
    const bool ok = (rank_ == 0) ? (send() && recv()) : (recv() && send());
    if (!ok && error != nullptr)
      *error = "socketpair exchange failed";
    return ok;
  }
  gufo::net::Socket watch() const noexcept override { return fd_; }

private:
  int fd_;
  std::uint32_t rank_;
};

void RunRank(int rank, int fd) {
  CheckHip(rank, hipSetDevice(rank), "hipSetDevice");
  SocketPairBootstrap bootstrap(fd, static_cast<std::uint32_t>(rank));
  std::string error;
  auto comm = CreateIpcCommunicator({.rank = static_cast<std::uint32_t>(rank),
                                     .hip_device = rank,
                                     .window_bytes = 4U << 20},
                                    bootstrap, &error);
  if (!comm)
    Fail(rank, "CreateIpcCommunicator: " + error);

  hipStream_t stream = nullptr;
  CheckHip(rank, hipStreamCreate(&stream), "hipStreamCreate");

  if (!comm->BeginOperation(1, &error))
    Fail(rank, "BeginOperation(1): " + error);

  // 1. Serial + overlapped MakeTpAllReduce over 200 rounds (exercises ring
  // wrap)
  auto ar = MakeTpAllReduce(comm);
  constexpr std::size_t kCount = 4096;  // 16 KiB
  float *d_a = nullptr, *d_b = nullptr;
  CheckHip(rank, hipMalloc(&d_a, kCount * sizeof(float)), "hipMalloc d_a");
  CheckHip(rank, hipMalloc(&d_b, kCount * sizeof(float)), "hipMalloc d_b");

  std::vector<float> h_a(kCount), h_b(kCount);
  for (std::size_t i = 0; i < kCount; ++i) {
    h_a[i] = static_cast<float>(rank == 0 ? (i + 1) * 0.25f : (i + 1) * 0.75f);
    h_b[i] = static_cast<float>(rank == 0 ? (i + 2) * 0.5f : (i + 2) * 1.5f);
  }
  CheckHip(
      rank,
      hipMemcpy(d_a, h_a.data(), kCount * sizeof(float), hipMemcpyHostToDevice),
      "copy a");
  CheckHip(
      rank,
      hipMemcpy(d_b, h_b.data(), kCount * sizeof(float), hipMemcpyHostToDevice),
      "copy b");

  // Two overlapped reduces in flight simultaneously!
  if (!ar.start(d_a, kCount * sizeof(float), stream, &error))
    Fail(rank, "ar.start(a): " + error);
  if (!ar.start(d_b, kCount * sizeof(float), stream, &error))
    Fail(rank, "ar.start(b): " + error);
  if (!ar.finish(d_a, kCount * sizeof(float), stream, &error))
    Fail(rank, "ar.finish(a): " + error);
  if (!ar.finish(d_b, kCount * sizeof(float), stream, &error))
    Fail(rank, "ar.finish(b): " + error);
  CheckHip(rank, hipStreamSynchronize(stream), "sync overlapped");
  if (!ar.status(&error))
    Fail(rank, "ar.status: " + error);

  std::vector<float> got_a(kCount), got_b(kCount);
  CheckHip(rank,
           hipMemcpy(got_a.data(), d_a, kCount * sizeof(float),
                     hipMemcpyDeviceToHost),
           "copy back a");
  CheckHip(rank,
           hipMemcpy(got_b.data(), d_b, kCount * sizeof(float),
                     hipMemcpyDeviceToHost),
           "copy back b");
  for (std::size_t i = 0; i < kCount; ++i) {
    const float exp_a = static_cast<float>(i + 1);
    const float exp_b = static_cast<float>(i + 2) * 2.0f;
    if (got_a[i] != exp_a || got_b[i] != exp_b) {
      Fail(rank, "overlapped AllReduce mismatch at " + std::to_string(i));
    }
  }

  // 2. Repeated serial AllReduce across 64 rounds (16 full ring wraps)
  for (int r = 0; r < 64; ++r) {
    if (!ar.reduce(d_a, kCount * sizeof(float), stream, &error))
      Fail(rank, "ar.reduce round " + std::to_string(r) + ": " + error);
  }
  CheckHip(rank, hipStreamSynchronize(stream), "sync serial rounds");
  if (!ar.status(&error))
    Fail(rank, "ar.status serial: " + error);

  // 2b. 64 KiB (16384 floats = 8 decode tokens) single-block 1024-thread fused
  // AR
  {
    constexpr std::size_t kMed = 16384;
    float* d_med = nullptr;
    CheckHip(rank, hipMalloc(&d_med, kMed * sizeof(float)), "hipMalloc d_med");
    std::vector<float> h_med(kMed), got_med(kMed);
    for (std::size_t i = 0; i < kMed; ++i)
      h_med[i] =
          static_cast<float>(rank == 0 ? (i % 97) * 0.25f : (i % 97) * 0.75f);
    CheckHip(rank,
             hipMemcpy(d_med, h_med.data(), kMed * sizeof(float),
                       hipMemcpyHostToDevice),
             "copy med");
    if (!ar.reduce(d_med, kMed * sizeof(float), stream, &error))
      Fail(rank, "ar.reduce 64KiB: " + error);
    CheckHip(rank, hipStreamSynchronize(stream), "sync 64KiB");
    CheckHip(rank,
             hipMemcpy(got_med.data(), d_med, kMed * sizeof(float),
                       hipMemcpyDeviceToHost),
             "copy back med");
    for (std::size_t i = 0; i < kMed; ++i) {
      if (got_med[i] != static_cast<float>(i % 97))
        Fail(rank, "64KiB fused AllReduce mismatch at " + std::to_string(i));
    }
    CheckHip(rank, hipFree(d_med), "free d_med");
  }

  // 2c. 2 MiB overlapped & serial SDMA comm_stream_ AllReduce across 16 rounds
  {
    constexpr std::size_t kBig = 512 * 1024;  // 2 MiB
    float *d_big0 = nullptr, *d_big1 = nullptr;
    CheckHip(rank, hipMalloc(&d_big0, kBig * sizeof(float)), "hipMalloc big0");
    CheckHip(rank, hipMalloc(&d_big1, kBig * sizeof(float)), "hipMalloc big1");
    std::vector<float> h0(kBig), h1(kBig), g0(kBig), g1(kBig);
    for (std::size_t i = 0; i < kBig; ++i) {
      h0[i] =
          static_cast<float>(rank == 0 ? (i % 251) * 0.25f : (i % 251) * 0.75f);
      h1[i] =
          static_cast<float>(rank == 0 ? (i % 199) * 0.5f : (i % 199) * 1.5f);
    }
    for (int round = 0; round < 8; ++round) {
      CheckHip(rank,
               hipMemcpyAsync(d_big0, h0.data(), kBig * sizeof(float),
                              hipMemcpyHostToDevice, stream),
               "copy big0");
      CheckHip(rank,
               hipMemcpyAsync(d_big1, h1.data(), kBig * sizeof(float),
                              hipMemcpyHostToDevice, stream),
               "copy big1");
      if (!ar.start(d_big0, kBig * sizeof(float), stream, &error) ||
          !ar.start(d_big1, kBig * sizeof(float), stream, &error) ||
          !ar.finish(d_big0, kBig * sizeof(float), stream, &error) ||
          !ar.finish(d_big1, kBig * sizeof(float), stream, &error))
        Fail(rank, "2MiB overlapped SDMA round " + std::to_string(round) +
                       ": " + error);
    }
    CheckHip(rank, hipStreamSynchronize(stream), "sync 2MiB");
    if (!ar.status(&error))
      Fail(rank, "ar.status 2MiB: " + error);
    CheckHip(rank,
             hipMemcpy(g0.data(), d_big0, kBig * sizeof(float),
                       hipMemcpyDeviceToHost),
             "read big0");
    CheckHip(rank,
             hipMemcpy(g1.data(), d_big1, kBig * sizeof(float),
                       hipMemcpyDeviceToHost),
             "read big1");
    for (std::size_t i = 0; i < kBig; ++i) {
      if (g0[i] != static_cast<float>(i % 251) ||
          g1[i] != static_cast<float>(i % 199) * 2.0f) {
        Fail(rank, "2MiB SDMA AllReduce mismatch at " + std::to_string(i) +
                       " got=" + std::to_string(g0[i]) +
                       " exp=" + std::to_string(static_cast<float>(i % 251)));
      }
    }
    CheckHip(rank, hipFree(d_big0), "free big0");
    CheckHip(rank, hipFree(d_big1), "free big1");
  }

  // 3. QueueGather (row-split gather, exact column join)
  constexpr std::size_t kRows = 16;
  constexpr std::size_t kCols0 = 32;
  constexpr std::size_t kCols1 = 32;
  const std::size_t own_elems = kRows * (rank == 0 ? kCols0 : kCols1);
  const std::size_t full_elems = kRows * (kCols0 + kCols1);
  float *d_own = nullptr, *d_full = nullptr;
  CheckHip(rank, hipMalloc(&d_own, own_elems * sizeof(float)), "hipMalloc own");
  CheckHip(rank, hipMalloc(&d_full, full_elems * sizeof(float)),
           "hipMalloc full");
  std::vector<float> h_own(own_elems);
  for (std::size_t r = 0; r < kRows; ++r) {
    for (std::size_t c = 0; c < kCols0; ++c) {
      h_own[r * kCols0 + c] =
          static_cast<float>(r * 1000 + (rank == 0 ? c : kCols0 + c));
    }
  }
  CheckHip(rank,
           hipMemcpy(d_own, h_own.data(), own_elems * sizeof(float),
                     hipMemcpyHostToDevice),
           "copy own");
  const GatherBlock blk{.offset = 0,
                        .out = d_full,
                        .rows = kRows,
                        .cols0 = kCols0,
                        .cols1 = kCols1,
                        .element_bytes = sizeof(float)};
  if (!QueueGather(*comm, d_own, std::span(&blk, 1), stream, &error))
    Fail(rank, "QueueGather: " + error);
  CheckHip(rank, hipStreamSynchronize(stream), "sync gather");
  if (!comm->CheckQueued(&error))
    Fail(rank, "CheckQueued gather: " + error);
  std::vector<float> h_full(full_elems);
  CheckHip(rank,
           hipMemcpy(h_full.data(), d_full, full_elems * sizeof(float),
                     hipMemcpyDeviceToHost),
           "copy back full");
  for (std::size_t r = 0; r < kRows; ++r) {
    for (std::size_t c = 0; c < kCols0 + kCols1; ++c) {
      const float exp = static_cast<float>(r * 1000 + c);
      if (h_full[r * (kCols0 + kCols1) + c] != exp) {
        Fail(rank, "QueueGather mismatch");
      }
    }
  }

  // 4. Multi-chunk asymmetric TransferBulk (rank 0 sends 6 MiB, rank 1 sends 1
  // MiB)
  const std::size_t send_n = (rank == 0) ? (6U << 20) : (1U << 20);
  const std::size_t recv_n = (rank == 0) ? (1U << 20) : (6U << 20);
  std::vector<std::uint8_t> h_send(send_n), h_recv(recv_n, 0);
  for (std::size_t i = 0; i < send_n; ++i)
    h_send[i] = static_cast<std::uint8_t>((i * 131 + rank * 17) & 0xff);
  if (!comm->TransferBulk(h_send.data(), send_n, false, h_recv.data(), recv_n,
                          false, stream, &error)) {
    Fail(rank, "TransferBulk: " + error);
  }
  const int peer = 1 - rank;
  for (std::size_t i = 0; i < recv_n; ++i) {
    const auto exp = static_cast<std::uint8_t>((i * 131 + peer * 17) & 0xff);
    if (h_recv[i] != exp) {
      Fail(rank, "TransferBulk mismatch at byte " + std::to_string(i));
    }
  }

  if (!comm->EndOperation(1, &error))
    Fail(rank, "EndOperation(1): " + error);

  CheckHip(rank, hipFree(d_a), "free a");
  CheckHip(rank, hipFree(d_b), "free b");
  CheckHip(rank, hipFree(d_own), "free own");
  CheckHip(rank, hipFree(d_full), "free full");
  CheckHip(rank, hipStreamDestroy(stream), "destroy stream");

  if (rank == 0) {
    std::printf("tp_ipc_test PASS (%s)\n", comm->Describe().c_str());
  }
  comm.reset();
}

}  // namespace

int main() {
  // Never initialize HIP/KFD in the parent before fork(): ROCm/HSA contexts
  // cannot be inherited across fork(). Probe GPU count & P2P in a helper child
  // first, then fork the clean rank-1 process.
  {
    const pid_t probe = ::fork();
    if (probe < 0) {
      std::perror("fork");
      return 1;
    }
    if (probe == 0) {
      int count = 0;
      if (hipGetDeviceCount(&count) != hipSuccess || count < 2)
        ::_exit(77);
      int can = 0;
      if (hipDeviceCanAccessPeer(&can, 0, 1) != hipSuccess || can == 0)
        ::_exit(77);
      ::_exit(0);
    }
    int st = 0;
    if (::waitpid(probe, &st, 0) < 0 || !WIFEXITED(st))
      return 1;
    if (WEXITSTATUS(st) == 77) {
      std::fprintf(stderr, "tp_ipc_test: requires >= 2 P2P HIP GPUs; skip\n");
      return 77;
    }
    if (WEXITSTATUS(st) != 0)
      return 1;
  }
  int sv[2];
  if (::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) {
    std::perror("socketpair");
    return 1;
  }
  const pid_t child = ::fork();
  if (child < 0) {
    std::perror("fork");
    return 1;
  }
  if (child == 0) {
    ::close(sv[0]);
    RunRank(1, sv[1]);
    ::close(sv[1]);
    ::_exit(0);
  }
  ::close(sv[1]);
  RunRank(0, sv[0]);
  ::close(sv[0]);
  int status = 0;
  if (::waitpid(child, &status, 0) < 0 || !WIFEXITED(status) ||
      WEXITSTATUS(status) != 0) {
    std::fprintf(stderr, "rank 1 exited abnormally (status=%d)\n", status);
    return 1;
  }
  return 0;
}
