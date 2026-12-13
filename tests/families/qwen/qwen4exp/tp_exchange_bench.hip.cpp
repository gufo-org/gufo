// Two-rank bench of the TP=2 RDMA communicator: exchange latency by size,
// for blocking, overlapped and GPU-queued exchanges, and bulk bandwidth.
// Every exchange's peer partial is checked. Start rank 0 first:
//
//   qwen4exp_tp_exchange_bench --rank 0 --bind ADDR:29620 --token-file T \
//       --rdma DEV
//   qwen4exp_tp_exchange_bench --rank 1 --peer ADDR:29620 --token-file T \
//       --rdma DEV
//
// The bootstrap and the bench's barriers run over the authenticated TP=2
// link of the serving layer (TCP, tagged frames, not encrypted); T holds the
// pair's token, at least 32 random bytes, for example from
// `head -c 32 /dev/urandom > T`.
//
// --window-mib sets each exchange window (default 48); sizes above the
// window are skipped. Host windows are registered pinned memory, so on a
// host whose RLIMIT_MEMLOCK is 8 MiB run --host-windows --window-mib 1.
// Record the USB4 link generation with
// the results; a link trained at Gen2 runs at about half the Gen3 rate.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/distributed/rdma_communicator.hpp"
#include "src/families/qwen/qwen4exp_engine/distributed/tp_exchange_kernels.hpp"
#include "src/platform/os/net.hpp"
#include "src/serving/text/tp_link.hpp"

namespace {

namespace distributed = gufo::models::qwen4exp::distributed;
namespace net = gufo::net;
namespace server = gufo::server;
using Clock = std::chrono::steady_clock;

struct Options {
  std::uint32_t rank{0};
  /// Rank 0's listening address; required, there is no every-interface
  /// default.
  std::string bind;
  std::string peer;
  /// The pair's shared secret, as tp_link_bench reads it: the whole file, at
  /// least GUFO_TP_MIN_TOKEN_BYTES random bytes.
  std::string token_file;
  distributed::RdmaCommunicatorConfig config;
  int iterations{2000};
  /// Abort instead of running blocking exchange N, to check that the peer
  /// fails at once with the reason.
  std::optional<std::uint64_t> abort_at;
  std::size_t bulk_bytes{512U << 20};
};

bool SplitHostPort(const std::string& text, std::string* host,
                   std::uint16_t* port) {
  const auto colon = text.rfind(':');
  if (colon == std::string::npos) {
    return false;
  }
  *host = text.substr(0, colon);
  *port = static_cast<std::uint16_t>(std::stoul(text.substr(colon + 1)));
  return !host->empty() && *port != 0;
}

/// The bootstrap over the authenticated TP=2 link (#1841): each message is
/// one tagged bulk frame, so the queue pair and memory key descriptions come
/// only from the rank that proved the token. The link's TCP connection is
/// also the communicator's watch.
class LinkBootstrap final : public distributed::TpBootstrap {
public:
  explicit LinkBootstrap(server::TpPairing pairing)
      : pairing_(std::move(pairing)) {
    // Bounds every receive, as the contract asks of Exchange.
    pairing_.link->SetReceiveTimeout(std::chrono::minutes(2));
  }
  ~LinkBootstrap() override { pairing_.link->Shutdown(); }

  bool Exchange(std::span<const std::uint8_t> local,
                std::vector<std::uint8_t>* remote,
                std::string* error) override {
    return Send(local, error) && Receive(remote, error);
  }
  net::Socket watch() const noexcept override {
    return pairing_.link->watch_socket();
  }

  bool Send(std::span<const std::uint8_t> message, std::string* error) {
    server::TpFramer framer(*pairing_.link, pairing_.session);
    GufoTpBulkHeader header{};
    header.kind = kMessageKind;
    header.bytes = message.size();
    return framer.Send(
        [&](GufoTpSink frame, GufoTpSink sink) {
          return gufo_tp_seal_bulk(pairing_.session.sealer(), &header,
                                   message.data(), message.size(), frame, sink);
        },
        error);
  }
  bool Receive(std::vector<std::uint8_t>* message, std::string* error) {
    server::TpFramer framer(*pairing_.link, pairing_.session);
    std::uint64_t sequence = 0;
    std::vector<std::uint8_t> body;
    if (!framer.Receive(GUFO_TP_FRAME_BULK, &sequence, &body, error)) {
      return false;
    }
    message->clear();
    GufoTpBulkHeader header{};
    std::string text;
    const auto status = gufo_tp_open_bulk(
        pairing_.session.opener(), body.data(), body.size(), &header,
        GufoTpSink{message, &Append}, server::TpErrorSink(&text));
    if (status != GUFO_TP_OK) {
      *error = server::TpStatusText(status, text);
      return false;
    }
    if (header.kind != kMessageKind) {
      *error = "unexpected bootstrap frame";
      return false;
    }
    return true;
  }

  /// A barrier, so both ranks time the same window.
  bool Barrier() {
    std::vector<std::uint8_t> ignored;
    std::string error;
    const std::uint8_t byte = 1;
    return Exchange({&byte, 1}, &ignored, &error);
  }

private:
  /// TpBulkKind::kHello: the bench's link carries nothing else.
  static constexpr std::uint32_t kMessageKind = 1;

  static int Append(void* context, const std::uint8_t* data,
                    std::size_t bytes) {
    auto* out = static_cast<std::vector<std::uint8_t>*>(context);
    out->insert(out->end(), data, data + bytes);
    return 0;
  }

  server::TpPairing pairing_;
};

std::unique_ptr<LinkBootstrap> Pair(const Options& options) {
  std::ifstream token_file(options.token_file, std::ios::binary);
  if (!token_file) {
    std::fprintf(stderr, "cannot read --token-file %s\n",
                 options.token_file.c_str());
    return nullptr;
  }
  server::TpLinkOptions link;
  link.token.assign(std::istreambuf_iterator<char>(token_file), {});
  link.pair_timeout = std::chrono::minutes(2);
  std::string error;
  server::TpPairing pairing;
  bool paired = false;
  if (options.rank == 0) {
    if (!SplitHostPort(options.bind, &link.bind_address, &link.port)) {
      std::fprintf(stderr, "--bind needs address:port\n");
      return nullptr;
    }
    std::fprintf(stderr, "rank 0 waiting on %s\n", options.bind.c_str());
    paired = server::TpListen(GUFO_TP_CHANNEL_BULK, link, &pairing, &error);
  } else {
    if (!SplitHostPort(options.peer, &link.host, &link.port)) {
      std::fprintf(stderr, "--peer needs host:port\n");
      return nullptr;
    }
    paired = server::TpConnect(GUFO_TP_CHANNEL_BULK, link, &pairing, &error);
  }
  if (!paired) {
    std::fprintf(stderr, "pairing failed: %s\n", error.c_str());
    return nullptr;
  }
  return std::make_unique<LinkBootstrap>(std::move(pairing));
}

// Partial element i of rank r in exchange k, exact in float.
__global__ void FillKernel(float* out, std::size_t count, std::uint32_t rank,
                           std::uint64_t exchange) {
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    out[i] =
        static_cast<float>((rank + 1) * 1000 + (exchange % 97) * 3 + (i % 251));
  }
}

// Counts elements of `peer` that differ from the peer rank's values.
__global__ void CheckKernel(const float* peer, std::size_t count,
                            std::uint32_t peer_rank, std::uint64_t exchange,
                            unsigned* mismatches) {
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    const float expected = static_cast<float>((peer_rank + 1) * 1000 +
                                              (exchange % 97) * 3 + (i % 251));
    if (peer[i] != expected) {
      atomicAdd(mismatches, 1u);
    }
  }
}

unsigned Blocks(std::size_t count) {
  return static_cast<unsigned>(
      std::clamp<std::size_t>((count + 255) / 256, 1, 1024));
}

struct Stats {
  double p50_us{0};
  double p99_us{0};
};

Stats Summarize(std::vector<double> samples) {
  std::sort(samples.begin(), samples.end());
  return {.p50_us = samples[samples.size() / 2],
          .p99_us = samples[samples.size() * 99 / 100]};
}

double Micros(Clock::duration elapsed) {
  return std::chrono::duration<double, std::micro>(elapsed).count();
}

int Fail(const char* what, const std::string& error) {
  std::fprintf(stderr, "%s: %s\n", what, error.c_str());
  return 1;
}

int Run(const Options& options) {
  if (hipSetDevice(options.config.hip_device) != hipSuccess) {
    return Fail("hipSetDevice", "failed");
  }
  auto bootstrap = Pair(options);
  if (!bootstrap) {
    return 1;
  }
  std::string error;
  auto communicator =
      distributed::CreateRdmaCommunicator(options.config, *bootstrap, &error);
  if (!communicator) {
    return Fail("communicator", error);
  }
  std::printf("rank %u %s\n", options.rank, communicator->Describe().c_str());
  const std::uint32_t peer_rank = 1 - options.rank;

  // Decode rows (2,560 and 4,096 floats), MTP verify batches and prefill.
  const std::vector<std::size_t> sizes{10240,    16384,    65536,    262144,
                                       1U << 20, 4U << 20, 16U << 20};
  const std::size_t largest =
      std::min<std::size_t>(sizes.back(), communicator->MaxPartialBytes());
  // Two partials, so an overlapped exchange's buffer is not refilled before
  // its staging copy has run.
  float* partials[2] = {nullptr, nullptr};
  unsigned* mismatches = nullptr;
  hipStream_t stream = nullptr;
  if (hipMalloc(&partials[0], largest) != hipSuccess ||
      hipMalloc(&partials[1], largest) != hipSuccess ||
      hipMalloc(&mismatches, sizeof(unsigned)) != hipSuccess ||
      hipMemset(mismatches, 0, sizeof(unsigned)) != hipSuccess ||
      hipStreamCreate(&stream) != hipSuccess) {
    return Fail("HIP", "allocation failed");
  }
  std::uint64_t exchange = 0;
  std::uint64_t scope = 1;
  // Fails with the phase whose exchanges delivered wrong peer values.
  auto check = [&](const char* phase, std::size_t bytes) {
    unsigned wrong = 0;
    if (hipStreamSynchronize(stream) != hipSuccess ||
        hipMemcpy(&wrong, mismatches, sizeof(wrong), hipMemcpyDeviceToHost) !=
            hipSuccess) {
      error = "HIP check failed";
      return false;
    }
    if (wrong != 0) {
      error = std::to_string(wrong) + " wrong peer values in " + phase +
              " exchanges of " + std::to_string(bytes) + " bytes";
      return false;
    }
    return true;
  };
  auto begin = [&]() { return communicator->BeginOperation(scope, &error); };
  auto end = [&]() { return communicator->EndOperation(scope++, &error); };

  // Each sample's clock starts once the stream has drained, so the fill and
  // check kernels stay out of it: every column is communication only.
  // Overlapped samples are a pair's time over two, per exchange; queued
  // samples run until the stream's wait for the peer's partial is released.
  const auto drain = [&]() {
    if (hipStreamSynchronize(stream) != hipSuccess) {
      error = "HIP stream synchronize failed";
      return false;
    }
    return true;
  };
  float* partial = partials[0];
  std::printf("latency per exchange in us; GB/s is bytes over blocking p50\n");
  std::printf("%-10s %10s %10s %10s %10s %10s %10s %10s\n", "bytes",
              "block p50", "block p99", "ovlp p50", "ovlp p99", "queue p50",
              "queue p99", "block GB/s");
  for (const std::size_t bytes : sizes) {
    if (bytes > largest) {
      std::printf(
          "%-10zu skipped: larger than the %zu-byte exchange window "
          "(--window-mib)\n",
          bytes, communicator->MaxPartialBytes());
      continue;
    }
    const std::size_t count = bytes / sizeof(float);
    const int iterations =
        std::max(20, static_cast<int>(options.iterations * 10240 /
                                      static_cast<std::int64_t>(bytes)) +
                         1);
    std::vector<double> blocking;
    std::vector<double> overlapped;
    std::vector<double> queued;
    if (!bootstrap->Barrier() || !begin()) {
      return Fail("begin", error);
    }
    for (int at = 0; at < iterations; ++at, ++exchange) {
      hipLaunchKernelGGL(FillKernel, dim3(Blocks(count)), dim3(256), 0, stream,
                         partial, count, options.rank, exchange);
      if (options.abort_at == exchange) {
        communicator->Abort("bench abort at exchange " +
                            std::to_string(exchange));
        std::printf("rank %u aborted\n", options.rank);
        return 3;
      }
      if (!drain()) {
        return Fail("HIP", error);
      }
      const auto start = Clock::now();
      const float* peer =
          communicator->ExchangePartial(partial, bytes, stream, &error);
      if (peer == nullptr) {
        std::printf("exchange %llu failed after %.1f ms\n",
                    static_cast<unsigned long long>(exchange),
                    Micros(Clock::now() - start) / 1e3);
        return Fail("exchange", error);
      }
      blocking.push_back(Micros(Clock::now() - start));
      hipLaunchKernelGGL(CheckKernel, dim3(Blocks(count)), dim3(256), 0, stream,
                         peer, count, peer_rank, exchange, mismatches);
    }
    if (!check("blocking", bytes)) {
      return Fail("check", error);
    }
    // Overlapped: two in flight at a time, as a layer's two halves.
    for (int at = 0; at < iterations; at += 2, exchange += 2) {
      for (std::uint64_t half = 0; half < 2; ++half) {
        hipLaunchKernelGGL(FillKernel, dim3(Blocks(count)), dim3(256), 0,
                           stream, partials[half], count, options.rank,
                           exchange + half);
      }
      if (!drain()) {
        return Fail("HIP", error);
      }
      const auto start = Clock::now();
      for (std::uint64_t half = 0; half < 2; ++half) {
        if (!communicator->StartPartial(partials[half], bytes, stream,
                                        &error)) {
          return Fail("start", error);
        }
      }
      const float* peers[2] = {nullptr, nullptr};
      for (std::uint64_t half = 0; half < 2; ++half) {
        peers[half] = communicator->FinishPartial(bytes, &error);
        if (peers[half] == nullptr) {
          return Fail("finish", error);
        }
      }
      overlapped.push_back(Micros(Clock::now() - start) / 2);
      for (std::uint64_t half = 0; half < 2; ++half) {
        hipLaunchKernelGGL(CheckKernel, dim3(Blocks(count)), dim3(256), 0,
                           stream, peers[half], count, peer_rank,
                           exchange + half, mismatches);
      }
    }
    if (!check("overlapped", bytes)) {
      return Fail("check", error);
    }
    // Queued: the GPU stages and waits; the host only queues, and here
    // drains the stream to time each exchange.
    for (int at = 0; at < iterations; ++at, ++exchange) {
      distributed::TpCommunicator::QueuedPartial job;
      hipLaunchKernelGGL(FillKernel, dim3(Blocks(count)), dim3(256), 0, stream,
                         partial, count, options.rank, exchange);
      if (!drain()) {
        return Fail("HIP", error);
      }
      const auto start = Clock::now();
      if (!communicator->QueuePartial(bytes, &job, &error)) {
        return Fail("queue", error);
      }
      distributed::StagePartial(partial, job.send, count, job.arrivals,
                                job.ready, job.arrived, job.value, stream);
      distributed::WaitValue(job.arrived, job.value, job.wait_ticks,
                             job.timed_out, stream);
      if (!drain()) {
        return Fail("HIP", error);
      }
      queued.push_back(Micros(Clock::now() - start));
      if (!communicator->CheckQueued(&error)) {
        return Fail("queued", error);
      }
      hipLaunchKernelGGL(CheckKernel, dim3(Blocks(count)), dim3(256), 0, stream,
                         job.peer, count, peer_rank, exchange, mismatches);
    }
    if (!end()) {
      return Fail("end", error);
    }
    if (!check("queued", bytes)) {
      return Fail("check", error);
    }
    const Stats block = Summarize(blocking);
    const Stats overlap = Summarize(overlapped);
    const Stats queue = Summarize(queued);
    std::printf("%-10zu %10.1f %10.1f %10.1f %10.1f %10.1f %10.1f %10.2f\n",
                bytes, block.p50_us, block.p99_us, overlap.p50_us,
                overlap.p99_us, queue.p50_us, queue.p99_us,
                static_cast<double>(bytes) / block.p50_us / 1e3);
  }

  // Bulk: both directions at once, as weight distribution at load.
  std::vector<std::uint8_t> send(options.bulk_bytes);
  std::vector<std::uint8_t> receive(options.bulk_bytes);
  for (std::size_t i = 0; i < send.size(); ++i) {
    send[i] = static_cast<std::uint8_t>(i * 7 + options.rank);
  }
  if (!bootstrap->Barrier()) {
    return Fail("barrier", "failed");
  }
  const auto bulk_start = Clock::now();
  if (!communicator->TransferBulk(send.data(), send.size(), false,
                                  receive.data(), receive.size(), false,
                                  nullptr, &error)) {
    return Fail("bulk", error);
  }
  const double bulk_s =
      std::chrono::duration<double>(Clock::now() - bulk_start).count();
  for (std::size_t i = 0; i < receive.size(); ++i) {
    if (receive[i] != static_cast<std::uint8_t>(i * 7 + peer_rank)) {
      return Fail("bulk", "wrong byte at " + std::to_string(i));
    }
  }
  std::printf("bulk %zu MiB each way: %.2f GB/s per direction\n",
              options.bulk_bytes >> 20,
              static_cast<double>(options.bulk_bytes) / bulk_s / 1e9);
  communicator.reset();
  (void)hipFree(partials[0]);
  (void)hipFree(partials[1]);
  (void)hipFree(mismatches);
  (void)hipStreamDestroy(stream);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Options options;
  for (int at = 1; at < argc; ++at) {
    const std::string arg = argv[at];
    const bool has_value = at + 1 < argc;
    if (arg == "--rank" && has_value) {
      options.rank = static_cast<std::uint32_t>(std::stoul(argv[++at]));
    } else if (arg == "--bind" && has_value) {
      options.bind = argv[++at];
    } else if (arg == "--token-file" && has_value) {
      options.token_file = argv[++at];
    } else if (arg == "--peer" && has_value) {
      options.peer = argv[++at];
    } else if (arg == "--rdma" && has_value) {
      options.config.rdma_device = argv[++at];
    } else if (arg == "--rdma-port" && has_value) {
      options.config.rdma_port =
          static_cast<std::uint8_t>(std::stoul(argv[++at]));
    } else if (arg == "--gid" && has_value) {
      options.config.gid_index =
          static_cast<std::uint32_t>(std::stoul(argv[++at]));
    } else if (arg == "--hip-device" && has_value) {
      options.config.hip_device = std::stoi(argv[++at]);
    } else if (arg == "--host-windows") {
      options.config.device_windows = false;
    } else if (arg == "--window-mib" && has_value) {
      options.config.window_bytes = std::stoull(argv[++at]) << 20;
    } else if (arg == "--iterations" && has_value) {
      options.iterations = std::stoi(argv[++at]);
    } else if (arg == "--abort-at" && has_value) {
      options.abort_at = std::stoull(argv[++at]);
    } else if (arg == "--bulk-mib" && has_value) {
      options.bulk_bytes = std::stoull(argv[++at]) << 20;
    } else {
      std::fprintf(
          stderr,
          "usage: %s --rank 0|1 (--bind ADDR:PORT | --peer HOST:PORT) "
          "--token-file PATH --rdma DEVICE [--rdma-port N] [--gid N] "
          "[--hip-device N] "
          "[--host-windows] [--window-mib N] [--iterations N] [--bulk-mib N] "
          "[--abort-at N]\n",
          argv[0]);
      return 2;
    }
  }
  options.config.rank = options.rank;
  if (options.config.rdma_device.empty() || options.rank > 1 ||
      options.token_file.empty() ||
      (options.rank == 0 && options.bind.empty()) ||
      (options.rank == 1 && options.peer.empty())) {
    std::fprintf(stderr,
                 "--rdma and --token-file are required, with --bind for "
                 "rank 0 and --peer for rank 1\n");
    return 2;
  }
  return Run(options);
}
