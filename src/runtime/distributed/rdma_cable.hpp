#ifndef GUFO_RUNTIME_DISTRIBUTED_RDMA_CABLE_HPP_
#define GUFO_RUNTIME_DISTRIBUTED_RDMA_CABLE_HPP_

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace gufo::distributed {

/// The cable a USB4 RDMA device sits on, from the `node_desc` the
/// gufo-org/donnerkeule driver writes: `tbv l=<local host router UUID>
/// r=<remote host router UUID> lane=<n>`. The `local` of a device on one host
/// is the `remote` of the device on the same cable on the other host.
struct RdmaCable {
  std::string local;
  std::string remote;
  std::optional<std::uint32_t> lane;
};

/// The cable named by `node_desc`; unset for any other device description.
[[nodiscard]] std::optional<RdmaCable> ParseRdmaCable(
    std::string_view node_desc);

/// One verbs device of a rank, as the ranks describe them to each other.
struct RdmaDeviceEntry {
  std::string name;
  std::string node_desc;
  /// Whether the device's TP port is active.
  bool active{false};
};

struct RdmaDeviceChoice {
  /// The device of rank 0 and of rank 1.
  std::array<std::string, 2> device;
  /// Chosen by cable, because a rank named no device or the named devices
  /// were not on one cable; false when the names were used as given.
  bool by_cable{false};
  /// The pairs of active devices that share a lane of a cable, which are the
  /// lanes a message can travel over; 0 when the devices do not say.
  std::uint32_t lanes{0};
};

/// Chooses each rank's device from both ranks' devices and the names each
/// rank was given (`--tp-rdma-device`, empty for none). Both ranks call it
/// with the same arguments, ordered by rank, and get the same choice.
///
/// Names given on both ranks are used when both devices exist and are on one
/// cable, or when either does not name its cable (a device of another
/// driver). Otherwise the pair is chosen by cable: two active devices whose
/// `l=`/`r=` match, on the same lane when both name one, preferring the
/// named devices, then the lowest lane, then list order. Unset with `error`
/// when no pair matches.
[[nodiscard]] std::optional<RdmaDeviceChoice> SelectRdmaDevices(
    std::span<const RdmaDeviceEntry> rank0,
    std::span<const RdmaDeviceEntry> rank1,
    const std::array<std::string, 2>& names, std::string* error);

/// The failure message of a TP link that stopped on `device` (a flushed or
/// retry-exceeded work request, or a queue pair that is not connected): the
/// driver stopped it, which only reloading the driver on both hosts undoes,
/// or the peer host stopped answering (retry-exceeded alone).
[[nodiscard]] std::string RdmaLinkStoppedMessage(const std::string& device,
                                                 const std::string& failure);

}  // namespace gufo::distributed

#endif  // GUFO_RUNTIME_DISTRIBUTED_RDMA_CABLE_HPP_
