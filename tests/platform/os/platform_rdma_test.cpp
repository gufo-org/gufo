// The RDMA leaf without RDMA hardware: whether or not libibverbs loads, every
// entry point fails cleanly with a reason, and a host's device list is
// consistent with opening devices by name. Hardware paths (registration,
// queue pairs, events) are measured by the TP link benches on a pair.

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/platform/os/rdma.hpp"

namespace rdma = gufo::platform::rdma;

namespace {

void Require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

}  // namespace

int main() {
  try {
    std::string unavailable;
    const bool available = rdma::Available(&unavailable);
    std::vector<rdma::DeviceInfo> devices;
    std::string list_error;
    const bool listed = rdma::ListDevices(&devices, &list_error);
    std::string open_error;
    auto missing =
        rdma::Device::Open("gufo-no-such-rdma-device", 1, 0, &open_error);
    Require(missing == nullptr, "a device that does not exist opened");
    Require(!open_error.empty(), "a failed open gave no reason");

    if (!available) {
      // No libibverbs: every call says so, naming what is missing.
      Require(!unavailable.empty(), "an unavailable library gave no reason");
      Require(!listed && devices.empty(),
              "devices were listed without libibverbs");
      Require(list_error == unavailable && open_error == unavailable,
              "calls disagree on why RDMA is unavailable: " + list_error +
                  " / " + open_error);
      std::cout << "libibverbs unavailable: " << unavailable << '\n';
      return 0;
    }
    Require(unavailable.empty(), "an available library reported an error");
    if (!listed) {
      // A device the user may not open (for example /dev/infiniband
      // permissions) is reported, not hidden.
      Require(!list_error.empty(), "a failed device list gave no reason");
      std::cout << "device list failed: " << list_error << '\n';
      return 0;
    }
    Require(
        open_error.find("not found") != std::string::npos,
        "opening an unknown device should say it was not found: " + open_error);
    for (const auto& device : devices) {
      Require(!device.name.empty(), "a listed device has no name");
      if (!device.error.empty()) {
        // One device the user may not open does not hide the others.
        Require(device.ports.empty(), "a device that failed lists ports");
        std::cout << device.name << ": " << device.error << '\n';
        continue;
      }
      for (const auto& port : device.ports) {
        Require(port.number != 0, "a listed port has number 0");
        for (const auto& gid : port.gids) {
          Require(gid.gid != rdma::Gid{}, "an empty GID was listed");
        }
      }
      std::cout << device.name << ": " << device.ports.size() << " port(s)\n";
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
