// Two-host measurement of a TP=2 pair's control and bulk channels over TCP
// or RDMA: pairing time, control round trips, bulk transfers and throughput.
// Asserts no threshold; run rank 0 on one host and rank 1 on the other:
//
//   tp_link_bench --rank 0 --bind 0.0.0.0 --port 29500 --token-file t \
//       [--rdma usb4_rdma0 --gid-index 1]
//   tp_link_bench --rank 1 --host <rank 0> --port 29500 --token-file t \
//       [--rdma usb4_rdma0 --gid-index 1]
//
// Both ranks also run on one host over 127.0.0.1, with builds to compare.
// The control channel uses `port`, the bulk channel `port + 1`.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "src/serving/text/tp_bulk.hpp"
#include "src/serving/text/tp_control.hpp"

namespace {

using gufo::server::TpBulkHeader;
using gufo::server::TpBulkKind;
using gufo::server::TpBulkSocket;
using gufo::server::TpControlChannel;
using gufo::server::TpControlCommand;
using gufo::server::TpControlCommandKind;
using gufo::server::TpControlConfig;
using gufo::server::TpControlResponse;
using gufo::server::TpControlResponseKind;
using gufo::server::TpInstructionOp;
using gufo::server::TpLinkOptions;
using gufo::server::TpTransport;
using Clock = std::chrono::steady_clock;

[[noreturn]] void Fail(const std::string& message) {
  std::fprintf(stderr, "tp_link_bench: %s\n", message.c_str());
  std::exit(1);
}

double Micros(Clock::duration duration) {
  return std::chrono::duration<double, std::micro>(duration).count();
}

/// `name_us_p50=... p99=... p99.9=... max=...` of the samples.
std::string Percentiles(const std::string& name, std::vector<double> micros) {
  std::ranges::sort(micros);
  const auto at = [&](double fraction) {
    return micros[std::min(micros.size() - 1,
                           static_cast<std::size_t>(
                               fraction * static_cast<double>(micros.size())))];
  };
  char text[160];
  std::snprintf(text, sizeof(text),
                "%s_us_p50=%.1f p90=%.1f p99=%.1f p99.9=%.1f max=%.1f n=%zu",
                name.c_str(), at(0.5), at(0.9), at(0.99), at(0.999),
                micros.back(), micros.size());
  return text;
}

}  // namespace

int main(int argc, char** argv) {
  int rank = -1;
  TpLinkOptions options;
  std::string token_file;
  int round_trips = 2000;
  std::size_t frame_bytes = 32U << 20;
  std::size_t total_bytes = std::size_t{8} << 30;
  for (int at = 1; at + 1 < argc; at += 2) {
    const std::string flag = argv[at];
    const std::string value = argv[at + 1];
    if (flag == "--rank") {
      rank = std::stoi(value);
    } else if (flag == "--bind") {
      options.bind_address = value;
    } else if (flag == "--host") {
      options.host = value;
    } else if (flag == "--port") {
      options.port = static_cast<std::uint16_t>(std::stoi(value));
    } else if (flag == "--token-file") {
      token_file = value;
    } else if (flag == "--rdma") {
      options.transport = TpTransport::kRdma;
      options.rdma_device = value;
    } else if (flag == "--gid-index") {
      options.rdma_gid_index = std::stoi(value);
    } else if (flag == "--slots") {
      options.rdma_slots = static_cast<std::uint32_t>(std::stoul(value));
    } else if (flag == "--slot-bytes") {
      options.rdma_slot_bytes = static_cast<std::uint32_t>(std::stoul(value));
    } else if (flag == "--round-trips") {
      round_trips = std::stoi(value);
    } else if (flag == "--frame-bytes") {
      frame_bytes = std::stoull(value);
    } else if (flag == "--total-bytes") {
      total_bytes = std::stoull(value);
    } else {
      Fail("unknown flag " + flag);
    }
  }
  if (rank != 0 && rank != 1) {
    Fail("--rank 0 or 1 is required");
  }
  std::ifstream token(token_file, std::ios::binary);
  options.token.assign(std::istreambuf_iterator<char>(token), {});
  options.pair_timeout = std::chrono::minutes(2);
  std::string error;

  const auto pair_started = Clock::now();
  std::shared_ptr<TpControlChannel> control =
      rank == 0 ? TpControlChannel::Listen(options, &error)
                : TpControlChannel::Connect(options, &error);
  if (!control) {
    Fail("control pairing: " + error);
  }
  const auto control_paired = Clock::now();
  auto bulk_options = options;
  ++bulk_options.port;
  std::shared_ptr<TpBulkSocket> bulk =
      rank == 0 ? TpBulkSocket::Listen(bulk_options, &error)
                : TpBulkSocket::Connect(bulk_options, &error);
  if (!bulk) {
    Fail("bulk pairing: " + error);
  }
  const auto bulk_paired = Clock::now();
  const TpControlConfig config{.rank = static_cast<std::uint32_t>(rank),
                               .world_size = 2,
                               .max_context = 4096,
                               .max_draft_tokens = 7,
                               .use_mtp = false,
                               .prefill_chunk_tokens = 512};
  if (!control->Handshake(config, &error)) {
    Fail("handshake: " + error);
  }

  // Control round trips: one decode instruction and its acknowledgement.
  std::vector<double> micros;
  micros.reserve(static_cast<std::size_t>(round_trips));
  for (int trip = 0; trip < round_trips; ++trip) {
    if (rank == 0) {
      TpControlCommand command;
      command.sequence = static_cast<std::uint64_t>(trip) + 1;
      command.kind = TpControlCommandKind::kInstruction;
      command.instruction.op = TpInstructionOp::kAdvance;
      command.instruction.index = static_cast<std::uint64_t>(trip) + 1;
      command.instruction.token = 42;
      const auto started = Clock::now();
      TpControlResponse response;
      if (!control->SendCommand(command, &error) ||
          !control->ReceiveResponse(&response, &error)) {
        Fail("round trip: " + error);
      }
      micros.push_back(Micros(Clock::now() - started));
    } else {
      TpControlCommand command;
      if (!control->ReceiveCommand(&command, &error)) {
        Fail("receive command: " + error);
      }
      const TpControlResponse response{
          .instruction_index = command.instruction.index,
          .sequence = command.sequence,
          .kind = TpControlResponseKind::kInstruction};
      if (!control->SendResponse(response, &error)) {
        Fail("send response: " + error);
      }
    }
  }

  // Bulk transfers of one frame each, until rank 1 reports that it has the
  // payload: what a stash, a load or a release costs.
  std::vector<std::string> transfers;
  for (const auto& [bytes, count] : {std::pair<std::size_t, int>{0, 4000},
                                     {4U << 10, 4000},
                                     {64U << 10, 2000},
                                     {1U << 20, 400},
                                     {16U << 20, 40},
                                     {64U << 20, 12}}) {
    const std::vector<std::byte> sent(bytes, std::byte{0x5a});
    std::vector<std::byte> received(bytes);
    std::vector<double> samples;
    for (int trip = 0; trip < count; ++trip) {
      TpBulkHeader header;
      if (rank == 0) {
        const auto started = Clock::now();
        if (!bulk->Send({.kind = TpBulkKind::kLive, .bytes = bytes}, sent,
                        &error) ||
            !bulk->ReceiveHeader(&header, &error)) {
          Fail("bulk transfer: " + error);
        }
        samples.push_back(Micros(Clock::now() - started));
      } else if (!bulk->ReceiveHeader(&header, &error) ||
                 !bulk->ReceivePayload(received, &error) ||
                 !bulk->Send({.kind = TpBulkKind::kRelease}, {}, &error)) {
        Fail("bulk transfer: " + error);
      }
    }
    if (rank == 0) {
      transfers.push_back(
          Percentiles("bulk_" + std::to_string(bytes >> 10) + "_kib", samples));
    }
  }

  // Bulk throughput: rank 0 sends, rank 1 receives every byte.
  std::vector<std::byte> payload(frame_bytes);
  for (std::size_t at = 0; at < payload.size(); ++at) {
    payload[at] = static_cast<std::byte>(at * 131);
  }
  const std::size_t frames =
      std::max<std::size_t>(1, total_bytes / frame_bytes);
  const auto bulk_started = Clock::now();
  for (std::size_t frame = 0; frame < frames; ++frame) {
    if (rank == 0) {
      if (!bulk->Send({.kind = TpBulkKind::kLive,
                       .transfer = frame,
                       .bytes = payload.size()},
                      payload, &error)) {
        Fail("bulk send: " + error);
      }
    } else {
      TpBulkHeader header;
      if (!bulk->ReceiveHeader(&header, &error) || header.transfer != frame ||
          header.bytes != payload.size() ||
          !bulk->ReceivePayload(payload, &error)) {
        Fail("bulk receive: " + error);
      }
      if (frame == 0 && payload[12345] != static_cast<std::byte>(12345 * 131)) {
        Fail("bulk payload differs");
      }
    }
  }
  // Rank 1 acknowledges the last frame, so rank 0 times delivery, not
  // buffering.
  if (rank == 0) {
    TpBulkHeader header;
    if (!bulk->ReceiveHeader(&header, &error)) {
      Fail("bulk acknowledgement: " + error);
    }
  } else {
    if (!bulk->Send({.kind = TpBulkKind::kRelease}, {}, &error)) {
      Fail("bulk acknowledgement: " + error);
    }
    // An RDMA send returns before its frame has left, and exiting would drop
    // it. Rank 0 closes the connection once it has the acknowledgement.
    TpBulkHeader header;
    (void)bulk->ReceiveHeader(&header, &error);
  }
  const double seconds =
      std::chrono::duration<double>(Clock::now() - bulk_started).count();

  if (rank == 0) {
    std::printf(
        "transport=%s control_pair_ms=%.1f bulk_pair_ms=%.1f "
        "bulk_frame_mib=%zu bulk_gib=%.2f bulk_gbit_s=%.2f\n%s\n",
        options.transport == TpTransport::kRdma ? "rdma" : "tcp",
        Micros(control_paired - pair_started) / 1000.0,
        Micros(bulk_paired - control_paired) / 1000.0, frame_bytes >> 20,
        static_cast<double>(frames * frame_bytes) / (1U << 30),
        static_cast<double>(frames * frame_bytes) * 8 / seconds / 1e9,
        Percentiles("round_trip", std::move(micros)).c_str());
    for (const auto& transfer : transfers) {
      std::printf("%s\n", transfer.c_str());
    }
  }
  return 0;
}
