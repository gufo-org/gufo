// `gufo serve llm --tp-*` usage checks: what CheckTpOptions refuses before
// anything pairs or loads, how SplitTpAddress reads an address, and which
// token files ReadTpTokenFile accepts.

#include <unistd.h>

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>

#include "src/serving/text/text_serve_launch.hpp"
#include "src/serving/text/tp_serve.hpp"

namespace {

using gufo::server::CheckTpOptions;
using gufo::server::ReadTpTokenFile;
using gufo::server::SplitTpAddress;
using gufo::server::TextServeConfig;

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
    // RDMA when a device is given, TCP without one; --tp-transport wins.
    Require(TpTransportName(Pair(0)) == "rdma",
            "a pair with a device defaults to RDMA frames");
    auto bare = Pair(0);
    bare.tp_rdma_device.clear();
    Require(TpTransportName(bare) == "tcp",
            "a pair without a device defaults to TCP frames");
    bare.tp_transport = "rdma";
    Require(TpTransportName(bare) == "rdma", "--tp-transport rdma wins");
    auto config = Pair(1);
    config.tp_transport = "tcp";
    Require(TpTransportName(config) == "tcp", "--tp-transport tcp wins");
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
    RequireRefused(config, "--tp-transport rdma requires --tp-rdma-device",
                   "the RDMA control transport without a device");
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
  ReadsTokenFiles();
  std::cout << "PASS: TP serve options are checked before pairing\n";
  return 0;
}
