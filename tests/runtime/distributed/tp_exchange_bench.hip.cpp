// Two-rank bench of the TP=2 RDMA communicator: exchange latency by size,
// for blocking, overlapped and GPU-queued exchanges, and bulk bandwidth
// (--bulk-mib each way, host to host and device to device). Every
// exchange's peer partial and every bulk byte is checked. Start rank 0
// first:
//
//   distributed_tp_exchange_bench --rank 0 --bind ADDR:29620 --token-file T \
//       [--rdma DEV]
//   distributed_tp_exchange_bench --rank 1 --peer ADDR:29620 --token-file T \
//       [--rdma DEV]
//
// Without --rdma, or with names on different cables, the ranks pick two
// devices on one cable (see RdmaCommunicatorConfig::rdma_device).
//
// The bootstrap and the bench's barriers run over the authenticated TP=2
// link of the serving layer (TCP, tagged frames, not encrypted); T holds the
// pair's token, at least 32 random bytes, for example from
// `head -c 32 /dev/urandom > T`.
//
// --window-mib sets each exchange window (default 48); sizes above the
// window are skipped. Host windows are registered pinned memory, so on a
// host whose RLIMIT_MEMLOCK is 8 MiB run --host-windows --window-mib 1.
// --abort-at N [--abort-form F] makes this rank abort at exchange N of form
// F (blocking by default, overlapped with both exchanges in flight, or queued
// with both ranks' GPU waits outstanding), counted from 0 across sizes. The
// aborting rank checks that its own call fails; the peer checks that its
// call fails with the peer's abort and prints the time from the Abort to its
// failure. Both then exit 0.
//
// Pipelined columns queue exchanges back to back without draining the
// stream, with --pipeline-work-us of device time before each (default 0,150),
// as a decode step does; they report the device stall per exchange, whose
// p99 is the tail a decode token pays.
//
// The bench prints each USB4 link's trained speed and lanes from sysfs next
// to the transport; keep that line with the results, since a link trained at
// Gen2 runs at about half the Gen3 rate.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "src/runtime/distributed/rdma_communicator.hpp"
#include "src/runtime/distributed/tp_exchange_kernels.hpp"
#include "tests/runtime/distributed/tp_link_bootstrap.hpp"

namespace {

namespace distributed = gufo::distributed;
using gufo::tests::qwen4exp::LinkBootstrap;
using gufo::tests::qwen4exp::Pair;
using Clock = std::chrono::steady_clock;

/// The three exchange forms, in the order each size runs them.
enum class Form : std::uint8_t { kBlocking, kOverlapped, kQueued };
constexpr const char* kFormNames[] = {"blocking", "overlapped", "queued"};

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
  /// Abort at exchange N of `abort_form` (counted from 0 across sizes), to
  /// check that this rank's own call fails and the peer's fails at once
  /// with the abort.
  std::optional<std::uint64_t> abort_at;
  Form abort_form{Form::kBlocking};
  std::size_t bulk_bytes{512U << 20};
  /// Device work between two pipelined exchanges, as a decode layer's
  /// kernels between its collectives (microseconds, one column each).
  std::vector<double> pipeline_work_us{0.0, 150.0};
};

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

// Bulk byte i of rank r.
__global__ void FillBytesKernel(std::uint8_t* out, std::size_t count,
                                std::uint32_t rank) {
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    out[i] = static_cast<std::uint8_t>(i * 7 + rank);
  }
}

// Counts bytes of `peer` that differ from the peer rank's bulk bytes.
__global__ void CheckBytesKernel(const std::uint8_t* peer, std::size_t count,
                                 std::uint32_t peer_rank,
                                 unsigned* mismatches) {
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    if (peer[i] != static_cast<std::uint8_t>(i * 7 + peer_rank)) {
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
  double mean_us{0};
};

Stats Summarize(std::vector<double> samples) {
  std::sort(samples.begin(), samples.end());
  double sum = 0;
  for (const double sample : samples) {
    sum += sample;
  }
  return {.p50_us = samples[samples.size() / 2],
          .p99_us = samples[samples.size() * 99 / 100],
          .mean_us = sum / static_cast<double>(samples.size())};
}

/// The first line of a sysfs attribute, or empty.
std::string ReadAttribute(const std::filesystem::path& file) {
  std::ifstream in(file);
  std::string text;
  std::getline(in, text);
  while (!text.empty() && (text.back() == '\n' || text.back() == ' ')) {
    text.pop_back();
  }
  return text;
}

/// The trained speed of every USB4/Thunderbolt link, from sysfs, so the
/// numbers carry the link generation they ran at.
std::string LinkSpeeds() {
  namespace fs = std::filesystem;
  std::vector<std::string> links;
  std::error_code failed;
  fs::directory_iterator entry("/sys/bus/thunderbolt/devices", failed);
  for (; !failed && entry != fs::directory_iterator();
       entry.increment(failed)) {
    const fs::path& dir = entry->path();
    const std::string rx_speed = ReadAttribute(dir / "rx_speed");
    const std::string tx_speed = ReadAttribute(dir / "tx_speed");
    if (rx_speed.empty() && tx_speed.empty()) {
      continue;
    }
    std::string link = dir.filename().string();
    const std::string generation = ReadAttribute(dir / "generation");
    if (!generation.empty()) {
      link += " gen " + generation;
    }
    link += " rx " + rx_speed + " x" + ReadAttribute(dir / "rx_lanes") +
            " tx " + tx_speed + " x" + ReadAttribute(dir / "tx_lanes");
    links.push_back(std::move(link));
  }
  if (links.empty()) {
    return "link speed unknown";
  }
  std::sort(links.begin(), links.end());
  std::string text = "usb4 links:";
  for (std::size_t at = 0; at < links.size(); ++at) {
    text += (at == 0 ? " " : "; ") + links[at];
  }
  return text;
}

std::int64_t NowNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             Clock::now().time_since_epoch())
      .count();
}

/// Estimates the peer's clock minus this rank's from the round trip with the
/// least delay; `uncertainty_ns` is half that round trip. Rank 1 measures
/// and tells rank 0.
bool SyncClocks(LinkBootstrap& link, std::uint32_t rank,
                std::int64_t* offset_ns, std::int64_t* uncertainty_ns,
                std::string* error) {
  constexpr int kRounds = 32;
  std::int64_t best_round_trip = std::numeric_limits<std::int64_t>::max();
  std::int64_t best_offset = 0;
  std::vector<std::uint8_t> message;
  for (int round = 0; round < kRounds; ++round) {
    std::int64_t stamp = 0;
    if (rank == 1) {
      const std::uint8_t ping = 0;
      const std::int64_t sent = NowNs();
      if (!link.Send({&ping, 1}, error) || !link.Receive(&message, error)) {
        return false;
      }
      const std::int64_t received = NowNs();
      if (message.size() != sizeof(stamp)) {
        *error = "bad clock reply";
        return false;
      }
      std::memcpy(&stamp, message.data(), sizeof(stamp));
      if (received - sent < best_round_trip) {
        best_round_trip = received - sent;
        best_offset = stamp - (sent + (received - sent) / 2);
      }
    } else {
      if (!link.Receive(&message, error)) {
        return false;
      }
      stamp = NowNs();
      if (!link.Send(
              {reinterpret_cast<const std::uint8_t*>(&stamp), sizeof(stamp)},
              error)) {
        return false;
      }
    }
  }
  std::int64_t result[2] = {0, 0};
  if (rank == 1) {
    *offset_ns = best_offset;
    *uncertainty_ns = best_round_trip / 2;
    result[0] = -best_offset;
    result[1] = best_round_trip / 2;
    return link.Send(
        {reinterpret_cast<const std::uint8_t*>(result), sizeof(result)}, error);
  }
  if (!link.Receive(&message, error) || message.size() != sizeof(result)) {
    *error = "bad clock result";
    return false;
  }
  std::memcpy(result, message.data(), sizeof(result));
  *offset_ns = result[0];
  *uncertainty_ns = result[1];
  return true;
}

/// Writes the device wall clock to `*stamp`, ordered on the stream.
__global__ void StampKernel(std::uint64_t* stamp) {
  *stamp = wall_clock64();
}

/// Holds the stream for `ticks` of the device wall clock, so the queued
/// exchange behind it still waits when the host aborts.
__global__ void HoldKernel(std::uint64_t ticks) {
  const std::uint64_t start = wall_clock64();
  while (wall_clock64() - start < ticks) {
    __builtin_amdgcn_s_sleep(64);
  }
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
  auto bootstrap =
      Pair(options.rank, options.bind, options.peer, options.token_file);
  if (!bootstrap) {
    return 1;
  }
  std::string error;
  // For the abort check: the time from one rank's Abort to the other's
  // failure spans both clocks. Both ranks sync, since only the aborting one
  // is given --abort-at.
  std::int64_t clock_offset_ns = 0;
  std::int64_t clock_uncertainty_ns = 0;
  if (!SyncClocks(*bootstrap, options.rank, &clock_offset_ns,
                  &clock_uncertainty_ns, &error)) {
    return Fail("clock sync", error);
  }
  auto communicator =
      distributed::CreateRdmaCommunicator(options.config, *bootstrap, &error);
  if (!communicator) {
    return Fail("communicator", error);
  }
  std::printf("rank %u %s; %s\n", options.rank,
              communicator->Describe().c_str(), LinkSpeeds().c_str());
  const distributed::TpCommunicator::Resident resident =
      communicator->ResidentBytes();
  std::printf("rank %u resident: device %.1f MiB, pinned host %.1f MiB\n",
              options.rank,
              static_cast<double>(resident.device_bytes) / (1U << 20),
              static_cast<double>(resident.pinned_host_bytes) / (1U << 20));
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
  std::uint64_t* stamps = nullptr;
  if (hipMalloc(&stamps, sizeof(std::uint64_t) * 2 * 1024) != hipSuccess) {
    return Fail("HIP", "stamp allocation failed");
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
  // 100 ms of the device wall clock, which counts in kHz.
  int wall_khz = 0;
  if (hipDeviceGetAttribute(&wall_khz, hipDeviceAttributeWallClockRate,
                            options.config.hip_device) != hipSuccess ||
      wall_khz <= 0) {
    return Fail("HIP", "no device wall clock rate");
  }
  const std::uint64_t hold_ticks = static_cast<std::uint64_t>(wall_khz) * 100;
  const double wall_ticks_per_us = wall_khz / 1000.0;
  // Exchanges run so far per form, for --abort-at.
  std::uint64_t form_exchanges[3] = {0, 0, 0};
  // True when this rank aborts at one of the next `count` exchanges of
  // `form`.
  const auto abort_due = [&](Form form, std::uint64_t count) {
    const std::uint64_t at = form_exchanges[static_cast<int>(form)];
    return options.abort_at && options.abort_form == form &&
           *options.abort_at >= at && *options.abort_at < at + count;
  };
  // Aborts this rank, checks that its own pending call fails (`own_call`
  // returns false with the error), and gives the peer the abort time once
  // the peer has failed. Nothing goes on the link before that: it is the
  // peer communicator's watch, and a frame arriving early would fail the
  // peer as a lost peer instead of by the abort.
  const auto abort_here = [&](Form form, auto&& own_call) {
    const std::string reason = std::string("bench abort at ") +
                               kFormNames[static_cast<int>(form)] +
                               " exchange " + std::to_string(*options.abort_at);
    const std::int64_t aborted_ns = NowNs();
    communicator->Abort(reason);
    std::string own_error;
    if (own_call(&own_error)) {
      return Fail("abort", std::string("this rank's ") +
                               kFormNames[static_cast<int>(form)] +
                               " exchange passed after Abort");
    }
    std::printf("rank %u: %s; this rank's call failed: %s\n", options.rank,
                reason.c_str(), own_error.c_str());
    std::vector<std::uint8_t> notice;
    if (!bootstrap->Receive(&notice, &error)) {
      return Fail("waiting for the peer's failure", error);
    }
    std::vector<std::uint8_t> record(sizeof(aborted_ns));
    std::memcpy(record.data(), &aborted_ns, sizeof(aborted_ns));
    record.insert(record.end(), reason.begin(), reason.end());
    if (!bootstrap->Send(record, &error)) {
      return Fail("abort record", error);
    }
    std::printf("rank %u: the peer failed: %s\n", options.rank,
                std::string(notice.begin(), notice.end()).c_str());
    return 0;
  };
  // A failed call of `what`: passes when the peer aborted, after telling the
  // peer and printing how long after its Abort this rank failed.
  const auto peer_failed = [&](const char* what) {
    const std::int64_t failed_ns = NowNs();
    if (error.find("aborted the TP exchanges") == std::string::npos) {
      return Fail(what, error);
    }
    std::string link_error;
    std::vector<std::uint8_t> record;
    if (!bootstrap->Send(
            {reinterpret_cast<const std::uint8_t*>(error.data()), error.size()},
            &link_error) ||
        !bootstrap->Receive(&record, &link_error) ||
        record.size() < sizeof(std::int64_t)) {
      return Fail("abort record", link_error);
    }
    std::int64_t aborted_ns = 0;
    std::memcpy(&aborted_ns, record.data(), sizeof(aborted_ns));
    const std::string reason(record.begin() + sizeof(aborted_ns), record.end());
    // The peer's stamp on this rank's clock.
    const std::int64_t aborted_here_ns = aborted_ns - clock_offset_ns;
    std::printf(
        "rank %u: %s failed %.3f ms (clock sync within %.3f ms, drift since "
        "setup not counted) after the peer's "
        "Abort (%s): %s\n",
        options.rank, what,
        static_cast<double>(failed_ns - aborted_here_ns) / 1e6,
        static_cast<double>(clock_uncertainty_ns) / 1e6, reason.c_str(),
        error.c_str());
    return 0;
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
  std::printf("%-10s %10s %10s %10s %10s %10s %10s %10s", "bytes", "block p50",
              "block p99", "ovlp p50", "ovlp p99", "queue p50", "queue p99",
              "block GB/s");
  for (const double work_us : options.pipeline_work_us) {
    std::printf(" %5.0fus p50 %5.0fus p99 %4.0fus mean", work_us, work_us,
                work_us);
  }
  std::printf("\n");
  std::printf(
      "pipelined columns: device stall per queued exchange, back to "
      "back with that much device work before each\n");
  for (const std::size_t bytes : sizes) {
    if (bytes > largest) {
      std::printf(
          "%-10zu skipped: larger than the %zu-byte exchange window "
          "(--window-mib)\n",
          bytes, communicator->MaxPartialBytes());
      continue;
    }
    const std::size_t count = bytes / sizeof(float);
    const int iterations = std::max(
        20, static_cast<int>(static_cast<std::int64_t>(options.iterations) *
                             10240 / static_cast<std::int64_t>(bytes)) +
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
      if (!drain()) {
        return Fail("HIP", error);
      }
      if (abort_due(Form::kBlocking, 1)) {
        return abort_here(Form::kBlocking, [&](std::string* own) {
          return communicator->ExchangePartial(partial, bytes, stream, own) !=
                 nullptr;
        });
      }
      ++form_exchanges[static_cast<int>(Form::kBlocking)];
      const auto start = Clock::now();
      const float* peer =
          communicator->ExchangePartial(partial, bytes, stream, &error);
      if (peer == nullptr) {
        return peer_failed("blocking exchange");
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
          return peer_failed("overlapped start");
        }
      }
      // Aborts with both exchanges in flight.
      if (abort_due(Form::kOverlapped, 2)) {
        return abort_here(Form::kOverlapped, [&](std::string* own) {
          return communicator->FinishPartial(bytes, own) != nullptr;
        });
      }
      form_exchanges[static_cast<int>(Form::kOverlapped)] += 2;
      const float* peers[2] = {nullptr, nullptr};
      for (std::uint64_t half = 0; half < 2; ++half) {
        peers[half] = communicator->FinishPartial(bytes, &error);
        if (peers[half] == nullptr) {
          return peer_failed("overlapped finish");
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
      const bool aborting = abort_due(Form::kQueued, 1);
      const auto start = Clock::now();
      if (!communicator->QueuePartial(bytes, &job, &error)) {
        return peer_failed("queue");
      }
      if (aborting) {
        // Holds the stage, so this rank's wait and the peer's are both
        // outstanding when the host aborts.
        hipLaunchKernelGGL(HoldKernel, dim3(1), dim3(1), 0, stream, hold_ticks);
      }
      distributed::StagePartial(partial, job.send, count, job.arrivals,
                                job.ready, job.arrived, job.value, stream);
      distributed::WaitValue(job.arrived, job.value, job.wait_ticks,
                             job.timed_out, stream);
      if (aborting) {
        return abort_here(Form::kQueued, [&](std::string* own) {
          if (!drain()) {
            *own = error;
            return false;
          }
          return communicator->CheckQueued(own);
        });
      }
      ++form_exchanges[static_cast<int>(Form::kQueued)];
      if (!drain()) {
        return Fail("HIP", error);
      }
      queued.push_back(Micros(Clock::now() - start));
      if (!communicator->CheckQueued(&error)) {
        return peer_failed("queued exchange (CheckQueued)");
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
    // Pipelined: queued exchanges back to back on one stream, the host never
    // draining between them, with `work` of device time before each, as a
    // decode step queues its layers. A sample is the device time from the
    // stage to the release of the wait, the stall the exchange adds.
    std::vector<Stats> pipelined;
    for (const double work_us : options.pipeline_work_us) {
      const int count_pipe = std::min(iterations, 1024);
      const auto work_ticks =
          static_cast<std::uint64_t>(work_us * wall_ticks_per_us);
      if (hipMemsetAsync(stamps, 0, sizeof(std::uint64_t) * 2 * count_pipe,
                         stream) != hipSuccess ||
          !drain() || !bootstrap->Barrier() || !begin()) {
        return Fail("pipelined setup", error);
      }
      for (int at = 0; at < count_pipe; ++at, ++exchange) {
        distributed::TpCommunicator::QueuedPartial job;
        hipLaunchKernelGGL(FillKernel, dim3(Blocks(count)), dim3(256), 0,
                           stream, partial, count, options.rank, exchange);
        if (work_ticks != 0) {
          hipLaunchKernelGGL(HoldKernel, dim3(1), dim3(1), 0, stream,
                             work_ticks);
        }
        if (!communicator->QueuePartial(bytes, &job, &error)) {
          return peer_failed("pipelined queue");
        }
        hipLaunchKernelGGL(StampKernel, dim3(1), dim3(1), 0, stream,
                           stamps + 2 * at);
        distributed::StagePartial(partial, job.send, count, job.arrivals,
                                  job.ready, job.arrived, job.value, stream);
        distributed::WaitValue(job.arrived, job.value, job.wait_ticks,
                               job.timed_out, stream);
        hipLaunchKernelGGL(StampKernel, dim3(1), dim3(1), 0, stream,
                           stamps + 2 * at + 1);
        hipLaunchKernelGGL(CheckKernel, dim3(Blocks(count)), dim3(256), 0,
                           stream, job.peer, count, peer_rank, exchange,
                           mismatches);
      }
      std::vector<std::uint64_t> host_stamps(2 * count_pipe);
      if (!drain() || hipMemcpy(host_stamps.data(), stamps,
                                sizeof(std::uint64_t) * host_stamps.size(),
                                hipMemcpyDeviceToHost) != hipSuccess) {
        return Fail("HIP", error);
      }
      if (!communicator->CheckQueued(&error)) {
        return peer_failed("pipelined exchange (CheckQueued)");
      }
      if (!end()) {
        return Fail("end", error);
      }
      std::vector<double> stalls;
      stalls.reserve(count_pipe);
      for (int at = 0; at < count_pipe; ++at) {
        stalls.push_back(
            static_cast<double>(host_stamps[2 * at + 1] - host_stamps[2 * at]) /
            wall_ticks_per_us);
      }
      pipelined.push_back(Summarize(std::move(stalls)));
    }
    if (!check("pipelined", bytes)) {
      return Fail("check", error);
    }
    const Stats block = Summarize(blocking);
    const Stats overlap = Summarize(overlapped);
    const Stats queue = Summarize(queued);
    std::printf("%-10zu %10.1f %10.1f %10.1f %10.1f %10.1f %10.1f %10.2f",
                bytes, block.p50_us, block.p99_us, overlap.p50_us,
                overlap.p99_us, queue.p50_us, queue.p99_us,
                static_cast<double>(bytes) / block.p50_us / 1e3);
    for (const Stats& pipe : pipelined) {
      std::printf(" %10.1f %10.1f %10.1f", pipe.p50_us, pipe.p99_us,
                  pipe.mean_us);
    }
    std::printf("\n");
  }

  // Bulk: both directions at once, as weight distribution at load: from and
  // to host memory, then device memory. Every received byte is checked.
  const auto bulk = [&](bool device) {
    const std::size_t bytes = options.bulk_bytes;
    std::vector<std::uint8_t> host_send;
    std::vector<std::uint8_t> host_receive;
    std::uint8_t* send = nullptr;
    std::uint8_t* receive = nullptr;
    if (device) {
      if (hipMalloc(&send, bytes) != hipSuccess ||
          hipMalloc(&receive, bytes) != hipSuccess ||
          hipMemset(mismatches, 0, sizeof(unsigned)) != hipSuccess) {
        (void)hipFree(send);
        return Fail("bulk", "device allocation failed");
      }
      hipLaunchKernelGGL(FillBytesKernel, dim3(Blocks(bytes)), dim3(256), 0,
                         stream, send, bytes, options.rank);
    } else {
      host_send.resize(bytes);
      host_receive.resize(bytes);
      for (std::size_t i = 0; i < bytes; ++i) {
        host_send[i] = static_cast<std::uint8_t>(i * 7 + options.rank);
      }
      send = host_send.data();
      receive = host_receive.data();
    }
    const auto release = [&]() {
      if (device) {
        (void)hipFree(send);
        (void)hipFree(receive);
      }
    };
    if (!drain() || !bootstrap->Barrier()) {
      release();
      return Fail("bulk barrier", "failed");
    }
    const auto start = Clock::now();
    if (!communicator->TransferBulk(send, bytes, device, receive, bytes, device,
                                    device ? stream : nullptr, &error) ||
        !drain()) {
      release();
      return Fail("bulk", error);
    }
    const double seconds =
        std::chrono::duration<double>(Clock::now() - start).count();
    std::size_t wrong = 0;
    if (device) {
      unsigned counted = 0;
      hipLaunchKernelGGL(CheckBytesKernel, dim3(Blocks(bytes)), dim3(256), 0,
                         stream, receive, bytes, peer_rank, mismatches);
      if (!drain() || hipMemcpy(&counted, mismatches, sizeof(counted),
                                hipMemcpyDeviceToHost) != hipSuccess) {
        release();
        return Fail("bulk", "HIP check failed");
      }
      wrong = counted;
    } else {
      for (std::size_t i = 0; i < bytes; ++i) {
        wrong += host_receive[i] != static_cast<std::uint8_t>(i * 7 + peer_rank)
                     ? 1
                     : 0;
      }
    }
    release();
    if (wrong != 0) {
      return Fail("bulk", std::to_string(wrong) + " wrong bytes " +
                              (device ? "device to device" : "host to host"));
    }
    std::printf("bulk %zu MiB each way, %s: %.2f GB/s per direction\n",
                bytes >> 20, device ? "device to device" : "host to host",
                static_cast<double>(bytes) / seconds / 1e9);
    return 0;
  };
  // An abort that fired returned above.
  if (options.abort_at) {
    return Fail(
        "abort",
        "--abort-at is past the last " +
            std::string(kFormNames[static_cast<int>(options.abort_form)]) +
            " exchange");
  }
  if (const int failed = bulk(false); failed != 0) {
    return failed;
  }
  if (const int failed = bulk(true); failed != 0) {
    return failed;
  }
  communicator.reset();
  (void)hipFree(partials[0]);
  (void)hipFree(partials[1]);
  (void)hipFree(mismatches);
  (void)hipFree(stamps);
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
    } else if (arg == "--abort-form" && has_value) {
      const std::string form = argv[++at];
      const auto* found =
          std::find(std::begin(kFormNames), std::end(kFormNames), form);
      if (found == std::end(kFormNames)) {
        std::fprintf(stderr,
                     "--abort-form is blocking, overlapped or queued\n");
        return 2;
      }
      options.abort_form = static_cast<Form>(found - std::begin(kFormNames));
    } else if (arg == "--bulk-mib" && has_value) {
      options.bulk_bytes = std::stoull(argv[++at]) << 20;
    } else if (arg == "--pipeline-work-us" && has_value) {
      options.pipeline_work_us.clear();
      std::string list = argv[++at];
      for (std::size_t from = 0; from <= list.size();) {
        const std::size_t comma = std::min(list.find(',', from), list.size());
        options.pipeline_work_us.push_back(
            std::stod(list.substr(from, comma - from)));
        from = comma + 1;
      }
    } else {
      std::fprintf(
          stderr,
          "usage: %s --rank 0|1 (--bind ADDR:PORT | --peer HOST:PORT) "
          "--token-file PATH [--rdma DEVICE] [--rdma-port N] [--gid N] "
          "[--hip-device N] "
          "[--host-windows] [--window-mib N] [--iterations N] [--bulk-mib N] "
          "[--pipeline-work-us US[,US...]] "
          "[--abort-at N [--abort-form blocking|overlapped|queued]]\n",
          argv[0]);
      return 2;
    }
  }
  options.config.rank = options.rank;
  if (options.rank > 1 || options.token_file.empty() ||
      (options.rank == 0 && options.bind.empty()) ||
      (options.rank == 1 && options.peer.empty())) {
    std::fprintf(stderr,
                 "--token-file is required, with --bind for rank 0 and "
                 "--peer for rank 1\n");
    return 2;
  }
  return Run(options);
}
