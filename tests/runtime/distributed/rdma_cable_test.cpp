// Choosing the two ranks' RDMA devices by cable (node_desc "tbv l= r=
// lane="), and the message of a link the driver stopped.

#include "src/runtime/distributed/rdma_cable.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

using gufo::distributed::ParseRdmaCable;
using gufo::distributed::RdmaDeviceChoice;
using gufo::distributed::RdmaDeviceEntry;
using gufo::distributed::RdmaLinkStoppedMessage;
using gufo::distributed::SelectRdmaDevices;

void Require(bool condition, const std::string& message) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", message.c_str());
    std::exit(1);
  }
}

bool Contains(const std::string& text, const std::string& part) {
  return text.find(part) != std::string::npos;
}

// The two hosts of the reference pair after a driver reload: each has two
// USB4 host routers with one cable each and two lane devices per cable, and
// the same cable is usb4_rdma0 on one host and usb4_rdma5 on the other.
std::vector<RdmaDeviceEntry> Mixer() {
  return {
      {"usb4_rdma0", "tbv l=7af33804400bdb9d r=883d380461da5ede lane=0", true},
      {"usb4_rdma1", "tbv l=7af33804400bdb9d r=883d380461da5ede lane=1", true},
      {"usb4_rdma5", "tbv l=7af33804410bdb9d r=883d380460da5ede lane=0", true},
      {"usb4_rdma6", "tbv l=7af33804410bdb9d r=883d380460da5ede lane=1", true},
  };
}

std::vector<RdmaDeviceEntry> Anvil() {
  return {
      {"usb4_rdma0", "tbv l=883d380460da5ede r=7af33804410bdb9d lane=0", true},
      {"usb4_rdma1", "tbv l=883d380460da5ede r=7af33804410bdb9d lane=1", true},
      {"usb4_rdma5", "tbv l=883d380461da5ede r=7af33804400bdb9d lane=0", true},
      {"usb4_rdma6", "tbv l=883d380461da5ede r=7af33804400bdb9d lane=1", true},
  };
}

RdmaDeviceChoice Choose(const std::vector<RdmaDeviceEntry>& rank0,
                        const std::vector<RdmaDeviceEntry>& rank1,
                        const std::array<std::string, 2>& names,
                        const std::string& what) {
  std::string error;
  const auto choice = SelectRdmaDevices(rank0, rank1, names, &error);
  Require(choice.has_value(), what + ": " + error);
  return *choice;
}

void RequireChoice(const RdmaDeviceChoice& choice, const std::string& rank0,
                   const std::string& rank1, bool by_cable,
                   const std::string& what) {
  Require(choice.device[0] == rank0 && choice.device[1] == rank1 &&
              choice.by_cable == by_cable,
          what + ": chose " + choice.device[0] + " / " + choice.device[1] +
              (choice.by_cable ? " by cable" : " by name"));
}

void TestParse() {
  const auto cable =
      ParseRdmaCable("tbv l=7af33804400bdb9d r=883d380461da5ede lane=1\n");
  Require(cable.has_value() && cable->local == "7af33804400bdb9d" &&
              cable->remote == "883d380461da5ede" && cable->lane == 1U,
          "a donnerkeule node_desc parses");
  const auto unlaned = ParseRdmaCable("tbv r=b l=a");
  Require(unlaned.has_value() && unlaned->local == "a" &&
              unlaned->remote == "b" && !unlaned->lane.has_value(),
          "keys in any order, lane optional");
  Require(!ParseRdmaCable("").has_value(), "an empty node_desc is no cable");
  Require(!ParseRdmaCable("mlx5_0 HCA-1").has_value(),
          "another driver's node_desc is no cable");
  Require(!ParseRdmaCable("tbv l=a").has_value(), "a cable needs both ends");
  Require(!ParseRdmaCable("tbv peer=1 rail=0").has_value(),
          "the driver's description before it knows the cable is no cable");
  Require(!ParseRdmaCable("tbv l=a r=b lane=x").has_value(),
          "a malformed lane is refused");
}

void TestSelect() {
  // Rank 0 on anvil, rank 1 on mixer, as the pair runs.
  const auto anvil = Anvil();
  const auto mixer = Mixer();
  RequireChoice(Choose(anvil, mixer, {"usb4_rdma5", "usb4_rdma0"}, "matched"),
                "usb4_rdma5", "usb4_rdma0", false,
                "names on one cable are kept");
  Require(
      Choose(anvil, mixer, {"usb4_rdma5", "usb4_rdma0"}, "named").lanes == 4 &&
          Choose(anvil, mixer, {"", ""}, "unnamed").lanes == 4,
      "two cables of two lanes");
  RequireChoice(Choose(anvil, mixer, {"", ""}, "no names"), "usb4_rdma0",
                "usb4_rdma5", true,
                "without names: rank 0's first device and its cable partner");
  RequireChoice(Choose(anvil, mixer, {"usb4_rdma0", "usb4_rdma0"}, "same"),
                "usb4_rdma0", "usb4_rdma5", true,
                "the same name on both hosts, on different cables");
  RequireChoice(Choose(anvil, mixer, {"usb4_rdma6", "usb4_rdma0"}, "lanes"),
                "usb4_rdma6", "usb4_rdma1", true,
                "rank 0's named device wins, on the same lane");
  RequireChoice(Choose(anvil, mixer, {"", "usb4_rdma6"}, "rank 1 only"),
                "usb4_rdma1", "usb4_rdma6", true,
                "rank 1's named device when rank 0 names none");
  RequireChoice(Choose(anvil, mixer, {"usb4_rdma9", ""}, "missing"),
                "usb4_rdma0", "usb4_rdma5", true,
                "a name the host lacks falls back to the cable");
  RequireChoice(Choose(mixer, anvil, {"", ""}, "swapped"), "usb4_rdma0",
                "usb4_rdma5", true, "the ranks swapped between hosts");

  // A device whose port is down is skipped, also when named.
  auto down = anvil;
  down[0].active = false;
  RequireChoice(Choose(down, mixer, {"usb4_rdma0", ""}, "down"), "usb4_rdma5",
                "usb4_rdma0", true, "a device whose port is down is skipped");
  Require(Choose(down, mixer, {"", ""}, "one lane down").lanes == 3,
          "a lane that is down carries nothing");

  // Devices of another driver: the names are used as given.
  const std::vector<RdmaDeviceEntry> roce0 = {{"mlx5_0", "", true}};
  const std::vector<RdmaDeviceEntry> roce1 = {{"mlx5_1", "host1 HCA-1", true}};
  RequireChoice(Choose(roce0, roce1, {"mlx5_0", "mlx5_1"}, "roce"), "mlx5_0",
                "mlx5_1", false, "names without cable identity");
  Require(Choose(roce0, roce1, {"mlx5_0", "mlx5_1"}, "roce").lanes == 0,
          "no lanes without cable identity");
  std::string error;
  Require(!SelectRdmaDevices(roce0, roce1, {"", ""}, &error).has_value() &&
              Contains(error, "no RDMA device pair shares a cable") &&
              Contains(error, "--tp-rdma-device") &&
              Contains(error, "rank 0: mlx5_0 (no node_desc, active)"),
          "devices without cable identity need names: " + error);

  // No common cable: the error lists both ranks' devices.
  std::vector<RdmaDeviceEntry> stranger = {
      {"usb4_rdma0", "tbv l=1111 r=2222 lane=0", true}};
  Require(
      !SelectRdmaDevices(stranger, mixer, {"usb4_rdma0", "usb4_rdma0"}, &error)
              .has_value() &&
          Contains(error, "different cables") &&
          Contains(error, "rank 1: usb4_rdma0 (\"tbv l=7af33804400bdb9d"),
      "no shared cable: " + error);
  Require(!SelectRdmaDevices(stranger, mixer, {"", "usb4_rdma3"}, &error)
                  .has_value() &&
              Contains(error, "--tp-rdma-device usb4_rdma3 is not on rank 1"),
          "a missing name is reported: " + error);
}

void TestLinkStopped() {
  const std::string message = RdmaLinkStoppedMessage(
      "usb4_rdma0",
      "RDMA work request 7 on queue pair 9 failed: Work Request Flushed Error "
      "(status 5, vendor error 0)");
  Require(
      Contains(message, "usb4_rdma0") &&
          Contains(message, "Work Request Flushed Error") &&
          Contains(message, "reload the RDMA driver on both hosts") &&
          Contains(message, "restart the peer host if it is down") &&
          Contains(message, "docs/two-machines/troubleshooting.md"),
      "the stopped-link message names the device and the remedy: " + message);
}

}  // namespace

int main() {
  TestParse();
  TestSelect();
  TestLinkStopped();
  std::puts("distributed_rdma_cable_test: ok");
  return 0;
}
