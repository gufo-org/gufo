// `gufo serve llm --tp-*` usage checks: what CheckTpOptions refuses before
// anything pairs or loads, and how SplitTpAddress reads an address.

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>

#include "src/serving/text/text_serve_launch.hpp"
#include "src/serving/text/tp_serve.hpp"

namespace {

using gufo::server::CheckTpOptions;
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
    config.tp_transport = "udp";
    RequireRefused(config, "tcp or rdma", "an unknown transport");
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

}  // namespace

int main() {
  SplitsAddresses();
  ChecksOptions();
  std::cout << "PASS: TP serve options are checked before pairing\n";
  return 0;
}
