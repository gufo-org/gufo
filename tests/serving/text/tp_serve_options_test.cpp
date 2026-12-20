// `gufo serve llm --tp-*` checks: what CheckTpOptions refuses before
// anything pairs or loads, how SplitTpAddress reads an address, and which
// token files ReadTpTokenFile accepts; also which transport rank 0 chooses
// (DecideTpTransport) and announces while the ranks pair over loopback.

#include <unistd.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>

#include "src/serving/text/text_serve_launch.hpp"
#include "src/serving/text/tp_serve.hpp"

namespace {

using gufo::server::CheckTpOptions;
using gufo::server::DecideTpTransport;
using gufo::server::PairTpRanks;
using gufo::server::ReadTpTokenFile;
using gufo::server::SplitTpAddress;
using gufo::server::TextServeConfig;
using gufo::server::TpBind;
using gufo::server::TpLinkOptions;
using gufo::server::TpServeOptions;
using gufo::server::TpServePair;
using gufo::server::TpTransport;
using gufo::server::TpTransportDecision;
using gufo::server::TpTransportOffer;

void Require(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
  }
}

/// A valid rank of a pair.
TextServeConfig Pair(std::uint32_t rank) {
  TextServeConfig config;
  config.tp_world_size = 2;
  config.tp_rank = rank;
  (rank == 0 ? config.tp_bind : config.tp_peer) = "192.0.2.1:29600";
  config.tp_token_file = "tp.token";
  config.tp_rdma_device = "rdma0";
  config.tp_options_given = true;
  return config;
}

void RequireRefused(const TextServeConfig& config, std::string_view expected,
                    std::string_view what) {
  const auto error = CheckTpOptions(config);
  Require(error.find(expected) != std::string::npos,
          std::string(what) + ": got '" + error + "'");
}

void SplitsAddresses() {
  std::string host;
  std::uint16_t port = 0;
  Require(SplitTpAddress("192.0.2.1:29600", &host, &port) &&
              host == "192.0.2.1" && port == 29600,
          "an IPv4 address splits");
  Require(SplitTpAddress("[2001:db8::1]:1", &host, &port) &&
              host == "2001:db8::1" && port == 1,
          "a bracketed IPv6 address splits without its brackets");
  Require(SplitTpAddress("peer.example:65535", &host, &port) &&
              host == "peer.example" && port == 65535,
          "a host name splits, up to the last port");
  for (const char* bad :
       {"", "192.0.2.1", "192.0.2.1:", ":29600", "192.0.2.1:0",
        "192.0.2.1:65536", "192.0.2.1:99999999999", "192.0.2.1:29a",
        "192.0.2.1:-1", "[]:29600"}) {
    host = "unchanged";
    Require(!SplitTpAddress(bad, &host, &port) && host == "unchanged",
            std::string("refuses '") + bad + "'");
  }
}

void ChecksOptions() {
  Require(CheckTpOptions(TextServeConfig{}).empty(), "one host takes none");
  {
    TextServeConfig config;
    config.tp_world_size = 1;
    Require(CheckTpOptions(config).empty(), "--tp-world-size 1 alone is fine");
  }
  // World size 1 refuses any other --tp-* option, even at its default.
  {
    TextServeConfig config;
    config.tp_options_given = true;
    RequireRefused(config, "need --tp-world-size 2",
                   "an explicit default without a pair");
  }
  {
    TextServeConfig config;
    config.tp_rank = 1;
    RequireRefused(config, "need --tp-world-size 2", "a rank without a pair");
  }
  Require(CheckTpOptions(Pair(0)).empty() && CheckTpOptions(Pair(1)).empty(),
          "both ranks of a pair pass");
  // Rank 0's HTTP port may not be one of the pair's three on its address.
  for (const int port : {29600, 29601, 29602}) {
    for (const std::string_view host : {"192.0.2.1", "0.0.0.0"}) {
      Require(CheckTpOptions(Pair(0), host, port).find("pair's ports") !=
                  std::string::npos,
              "an HTTP port the pair uses is refused");
    }
  }
  Require(CheckTpOptions(Pair(0), "192.0.2.1", 29603).empty() &&
              CheckTpOptions(Pair(0), "192.0.2.1", 29599).empty() &&
              CheckTpOptions(Pair(0), "127.0.0.1", 29600).empty() &&
              CheckTpOptions(Pair(1), "192.0.2.1", 29600).empty(),
          "an HTTP port beside the pair's, or on another address, passes");
  {
    auto config = Pair(0);
    config.tp_world_size = 3;
    RequireRefused(config, "must be 1 or 2", "a world of three");
  }
  {
    auto config = Pair(0);
    config.tp_rank = 2;
    RequireRefused(config, "--tp-rank must be 0 or 1", "rank 2");
  }
  {
    auto config = Pair(0);
    config.tp_peer = "192.0.2.2:29600";
    RequireRefused(config, "no --tp-peer", "rank 0 with a peer");
  }
  for (const char* bad : {"192.0.2.1", "192.0.2.1:0", "192.0.2.1:65534",
                          "192.0.2.1:70000", "[2001:db8::1]"}) {
    auto rank0 = Pair(0);
    rank0.tp_bind = bad;
    RequireRefused(rank0, "--tp-bind needs ADDR:PORT",
                   std::string("rank 0 binds '") + bad + "'");
    auto rank1 = Pair(1);
    rank1.tp_peer = bad;
    RequireRefused(rank1, "--tp-peer needs HOST:PORT",
                   std::string("rank 1 connects to '") + bad + "'");
  }
  {
    auto config = Pair(0);
    config.tp_bind = "[2001:db8::1]:65533";
    Require(CheckTpOptions(config).empty(),
            "the highest port with room for PORT+2 passes");
  }
  {
    auto config = Pair(1);
    config.tp_transport = "tcp";
    Require(CheckTpOptions(config).empty(), "a pair may choose TCP frames");
    TextServeConfig single;
    single.tp_transport = "tcp";
    RequireRefused(single, "need --tp-world-size 2",
                   "TCP frames without a pair");
  }
  {
    auto config = Pair(1);
    config.tp_transport = "udp";
    RequireRefused(config, "tcp or rdma", "an unknown transport");
  }
  {
    auto config = Pair(1);
    config.tp_rdma_device.clear();
    Require(CheckTpOptions(config).empty(),
            "a pair without --tp-rdma-device chooses its devices by cable");
    config.tp_transport = "rdma";
    Require(CheckTpOptions(config).empty(),
            "--tp-transport rdma chooses its devices by cable too");
  }
  {
    auto config = Pair(1);
    config.lora.init_without_apply = true;
    RequireRefused(config, "LoRA", "LoRA options with TP");
  }
  {
    auto config = Pair(1);
    config.lora.files.push_back({});
    RequireRefused(config, "LoRA", "a LoRA adapter with TP");
  }
}

// Two hosts on one USB4 cable: each host's device names the other's host
// router. Rank 0 also has a device on a cable to a third host.
TpTransportOffer Host0() {
  return {.devices = {
              {"usb4_rdma0", "tbv l=aaaa r=cccc lane=0", true},
              {"usb4_rdma1", "tbv l=aaaa r=bbbb lane=0", true},
          }};
}
TpTransportOffer Host1() {
  return {.devices = {{"usb4_rdma3", "tbv l=bbbb r=aaaa lane=0", true}}};
}

void RequireRdma(const TpTransportDecision& decision, bool by_cable,
                 std::string_view what) {
  Require(decision.error.empty(), std::string(what) + ": " + decision.error);
  Require(decision.transport == TpTransport::kRdma &&
              decision.rdma_device[0] == "usb4_rdma1" &&
              decision.rdma_device[1] == "usb4_rdma3" &&
              decision.by_cable == by_cable,
          std::string(what) + ": RDMA on the shared cable");
}

void RequireTcp(const TpTransportDecision& decision, std::string_view reason,
                std::string_view what) {
  Require(decision.error.empty(), std::string(what) + ": " + decision.error);
  Require(decision.transport == TpTransport::kTcp &&
              decision.reason.find(reason) != std::string::npos,
          std::string(what) + ": TCP, got reason '" + decision.reason + "'");
}

void RequireFailed(const TpTransportDecision& decision,
                   std::string_view expected, std::string_view what) {
  Require(decision.error.find(expected) != std::string::npos,
          std::string(what) + ": got '" + decision.error + "'");
}

/// Rank 0's transport choice for every combination of the ranks' options.
void DecidesTransport() {
  auto rank0 = Host0();
  auto rank1 = Host1();
  RequireRdma(DecideTpTransport(rank0, rank1), true, "no device named");
  rank0.rdma_device = "usb4_rdma1";
  RequireRdma(DecideTpTransport(rank0, rank1), true, "rank 0 names one");
  rank1.rdma_device = "usb4_rdma3";
  RequireRdma(DecideTpTransport(rank0, rank1), false, "both name one");
  rank0.rdma_device.clear();
  RequireRdma(DecideTpTransport(rank0, rank1), true, "rank 1 names one");
  rank0.rdma_device = "usb4_rdma0";
  RequireRdma(DecideTpTransport(rank0, rank1), true,
              "named devices on different cables");

  for (const std::uint32_t rank : {0U, 1U}) {
    for (const bool named : {false, true}) {
      rank0 = Host0();
      rank1 = Host1();
      if (named) {
        rank0.rdma_device = "usb4_rdma1";
        rank1.rdma_device = "usb4_rdma3";
      }
      (rank == 0 ? rank0 : rank1).transport = TpTransport::kTcp;
      RequireTcp(DecideTpTransport(rank0, rank1), "--tp-transport tcp",
                 "--tp-transport tcp on rank " + std::to_string(rank));
      (rank == 0 ? rank1 : rank0).transport = TpTransport::kTcp;
      RequireTcp(DecideTpTransport(rank0, rank1), "--tp-transport tcp",
                 "--tp-transport tcp on both ranks");
      (rank == 0 ? rank1 : rank0).transport = TpTransport::kRdma;
      RequireFailed(DecideTpTransport(rank0, rank1),
                    "give both ranks the same one",
                    "tcp on one rank, rdma on the other");
    }
  }
  rank0 = Host0();
  rank1 = Host1();
  rank1.transport = TpTransport::kRdma;
  RequireRdma(DecideTpTransport(rank0, rank1), true,
              "--tp-transport rdma without a device");

  // No shared cable: TCP, unless rdma was asked for.
  rank0 = Host0();
  rank1 = TpTransportOffer{.devices_error = "libibverbs is not installed"};
  RequireTcp(DecideTpTransport(rank0, rank1), "libibverbs is not installed",
             "a rank without RDMA");
  rank1 = Host1();
  rank1.devices[0].active = false;
  RequireTcp(DecideTpTransport(rank0, rank1), "no RDMA device pair",
             "the shared cable is down");
  rank0.transport = TpTransport::kRdma;
  RequireFailed(DecideTpTransport(rank0, rank1),
                "--tp-transport rdma found no RDMA device pair",
                "rdma asked for without a pair");
}

/// Three free loopback ports in a row, as rank 0 listens on PORT to PORT+2.
std::uint16_t FreePorts() {
  for (std::uint32_t at = 0;; ++at) {
    const auto port =
        static_cast<std::uint16_t>(20000 + (getpid() * 7 + at * 101) % 40000);
    TpLinkOptions link;
    link.bind_address = "127.0.0.1";
    link.token = std::string(32, 't');
    std::array<gufo::net::Socket, 3> sockets{};
    std::size_t bound = 0;
    std::string error;
    for (; bound < 3; ++bound) {
      link.port = static_cast<std::uint16_t>(port + bound);
      sockets[bound] = TpBind(link, &error);
      if (sockets[bound] == gufo::net::kInvalidSocket) {
        break;
      }
    }
    for (std::size_t close = 0; close < bound; ++close) {
      gufo::net::CloseSocket(sockets[close]);
    }
    if (bound == 3) {
      return port;
    }
    Require(at < 64, "no free loopback ports: " + error);
  }
}

/// Pairs two ranks over loopback with each `--tp-transport`; the error of
/// each rank, empty when it paired, and the transport each paired on.
std::array<std::string, 2> PairOverLoopback(
    std::optional<TpTransport> transport0,
    std::optional<TpTransport> transport1, std::array<TpTransport, 2>* paired) {
  const std::string address = "127.0.0.1:" + std::to_string(FreePorts());
  TpServeOptions options;
  options.token = std::string(32, 't');
  std::array<std::string, 2> errors;
  std::array<std::unique_ptr<TpServePair>, 2> pairs;
  std::thread rank1([&] {
    auto mine = options;
    mine.rank = 1;
    mine.peer = address;
    mine.transport = transport1;
    pairs[1] = PairTpRanks(mine, &errors[1]);
  });
  auto mine = options;
  mine.bind = address;
  mine.transport = transport0;
  pairs[0] = PairTpRanks(mine, &errors[0]);
  rank1.join();
  for (std::size_t rank = 0; rank < 2; ++rank) {
    if (pairs[rank] != nullptr) {
      (*paired)[rank] = pairs[rank]->link.transport;
    }
  }
  return errors;
}

/// The decision crosses the control connection: rank 1 follows rank 0, and a
/// conflict fails both ranks with rank 0's message.
void AnnouncesTransport() {
  std::array<TpTransport, 2> paired{TpTransport::kRdma, TpTransport::kRdma};
  auto errors = PairOverLoopback(std::nullopt, TpTransport::kTcp, &paired);
  Require(errors[0].empty() && errors[1].empty(),
          "rank 1's tcp pairs: " + errors[0] + " / " + errors[1]);
  Require(paired[0] == TpTransport::kTcp && paired[1] == TpTransport::kTcp,
          "rank 0 follows rank 1's --tp-transport tcp");
  errors = PairOverLoopback(TpTransport::kTcp, std::nullopt, &paired);
  Require(errors[0].empty() && errors[1].empty(),
          "rank 0's tcp pairs: " + errors[0] + " / " + errors[1]);
  errors = PairOverLoopback(TpTransport::kRdma, TpTransport::kTcp, &paired);
  for (const auto& error : errors) {
    Require(
        error.find("give both ranks the same one") != std::string::npos,
        "a conflict fails both ranks with rank 0's message: '" + error + "'");
  }
}

void ReadsTokenFiles() {
  namespace fs = std::filesystem;
  const auto root =
      fs::temp_directory_path() / ("tp-token-" + std::to_string(::getpid()));
  fs::remove_all(root);
  fs::create_directories(root);
  const auto write = [&](const std::string& name, std::size_t bytes,
                         fs::perms perms) {
    const auto path = root / name;
    std::ofstream(path, std::ios::binary) << std::string(bytes, 'k');
    fs::permissions(path, perms);
    return path;
  };
  const auto owner = fs::perms::owner_read | fs::perms::owner_write;
  std::string error;
  const auto good = ReadTpTokenFile(write("good", 32, owner), &error);
  Require(good && *good == std::string(32, 'k'), "a private token: " + error);
  Require(ReadTpTokenFile(write("longest", 4096, fs::perms::owner_read), &error)
              .has_value(),
          "a 4096-byte token: " + error);
  // Any group or other bit, not only read.
  for (const auto bit : {fs::perms::group_read, fs::perms::group_write,
                         fs::perms::group_exec, fs::perms::others_read,
                         fs::perms::others_write, fs::perms::others_exec}) {
    error.clear();
    Require(!ReadTpTokenFile(write("shared", 32, owner | bit), &error) &&
                error.find("chmod 600") != std::string::npos,
            "a token file with a group or other bit is refused");
  }
  for (const std::size_t bytes : {0, 31, 4097, 10000}) {
    error.clear();
    Require(!ReadTpTokenFile(write("sized", bytes, owner), &error) &&
                error.find("32 to 4096 bytes") != std::string::npos,
            "a token of " + std::to_string(bytes) + " bytes is refused");
  }
  // A secret mount links the name to the file; the file is what counts.
  fs::create_symlink(root / "good", root / "linked");
  Require(ReadTpTokenFile(root / "linked", &error).has_value(),
          "a link to a private token: " + error);
  Require(!ReadTpTokenFile(root / "missing", &error) &&
              error.find("cannot read") != std::string::npos,
          "a missing token file is refused");
  fs::remove_all(root);
}

}  // namespace

int main() {
  SplitsAddresses();
  ChecksOptions();
  DecidesTransport();
  AnnouncesTransport();
  ReadsTokenFiles();
  std::cout << "PASS: TP serve options are checked before pairing\n";
  return 0;
}
