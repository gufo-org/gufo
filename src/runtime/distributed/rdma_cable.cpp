#include "src/runtime/distributed/rdma_cable.hpp"

#include <charconv>
#include <limits>
#include <tuple>
#include <utility>

namespace gufo::distributed {
namespace {

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

bool Space(char c) {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\0';
}

/// The next space-separated word of `text` from `*at`, empty at the end.
std::string_view NextWord(std::string_view text, std::size_t* at) {
  while (*at < text.size() && Space(text[*at])) {
    ++*at;
  }
  const std::size_t start = *at;
  while (*at < text.size() && !Space(text[*at])) {
    ++*at;
  }
  return text.substr(start, *at - start);
}

bool SameCable(const RdmaCable& rank0, const RdmaCable& rank1) {
  return rank0.local == rank1.remote && rank0.remote == rank1.local &&
         (!rank0.lane.has_value() || !rank1.lane.has_value() ||
          *rank0.lane == *rank1.lane);
}

const RdmaDeviceEntry* Find(std::span<const RdmaDeviceEntry> devices,
                            const std::string& name) {
  if (name.empty()) {
    return nullptr;
  }
  for (const auto& device : devices) {
    if (device.name == name) {
      return &device;
    }
  }
  return nullptr;
}

std::string Describe(std::uint32_t rank,
                     std::span<const RdmaDeviceEntry> devices) {
  std::string text = "rank " + std::to_string(rank) + ":";
  if (devices.empty()) {
    return text + " no devices";
  }
  bool first = true;
  for (const auto& device : devices) {
    text += (first ? " " : ", ") + device.name + " (" +
            (device.node_desc.empty() ? std::string("no node_desc")
                                      : "\"" + device.node_desc + "\"") +
            (device.active ? ", active)" : ", down)");
    first = false;
  }
  return text;
}

}  // namespace

std::optional<RdmaCable> ParseRdmaCable(std::string_view node_desc) {
  std::size_t at = 0;
  if (NextWord(node_desc, &at) != "tbv") {
    return std::nullopt;
  }
  RdmaCable cable;
  for (std::string_view word = NextWord(node_desc, &at); !word.empty();
       word = NextWord(node_desc, &at)) {
    const std::size_t equals = word.find('=');
    if (equals == std::string_view::npos) {
      continue;
    }
    const std::string_view key = word.substr(0, equals);
    const std::string_view value = word.substr(equals + 1);
    if (key == "l") {
      cable.local = value;
    } else if (key == "r") {
      cable.remote = value;
    } else if (key == "lane") {
      std::uint32_t lane = 0;
      const auto [end, failure] =
          std::from_chars(value.data(), value.data() + value.size(), lane);
      if (failure != std::errc() || end != value.data() + value.size()) {
        return std::nullopt;
      }
      cable.lane = lane;
    }
  }
  if (cable.local.empty() || cable.remote.empty()) {
    return std::nullopt;
  }
  return cable;
}

namespace {
std::uint32_t CountLanes(std::span<const RdmaDeviceEntry> rank0,
                         std::span<const RdmaDeviceEntry> rank1) {
  std::uint32_t lanes = 0;
  for (const auto& device0 : rank0) {
    const auto cable0 = ParseRdmaCable(device0.node_desc);
    for (const auto& device1 : rank1) {
      const auto cable1 = ParseRdmaCable(device1.node_desc);
      lanes += device0.active && device1.active && cable0.has_value() &&
               cable1.has_value() && SameCable(*cable0, *cable1);
    }
  }
  return lanes;
}
}  // namespace

std::optional<RdmaDeviceChoice> SelectRdmaDevices(
    std::span<const RdmaDeviceEntry> rank0,
    std::span<const RdmaDeviceEntry> rank1,
    const std::array<std::string, 2>& names, std::string* error) {
  const RdmaDeviceEntry* named0 = Find(rank0, names[0]);
  const RdmaDeviceEntry* named1 = Find(rank1, names[1]);
  std::string named_apart;
  const std::uint32_t lanes = CountLanes(rank0, rank1);
  if (named0 != nullptr && named1 != nullptr) {
    const auto cable0 = ParseRdmaCable(named0->node_desc);
    const auto cable1 = ParseRdmaCable(named1->node_desc);
    if (!cable0.has_value() || !cable1.has_value() ||
        SameCable(*cable0, *cable1)) {
      return RdmaDeviceChoice{
          .device = names, .by_cable = false, .lanes = lanes};
    }
    named_apart = "; the named devices " + names[0] + " and " + names[1] +
                  " are on different cables";
  }
  // Lower is better: the named devices first, then the lowest lane, then
  // list order.
  using Rank = std::tuple<bool, bool, std::uint32_t, std::size_t, std::size_t>;
  std::optional<Rank> best;
  for (std::size_t i = 0; i < rank0.size(); ++i) {
    const auto cable0 = ParseRdmaCable(rank0[i].node_desc);
    if (!rank0[i].active || !cable0.has_value()) {
      continue;
    }
    for (std::size_t j = 0; j < rank1.size(); ++j) {
      const auto cable1 = ParseRdmaCable(rank1[j].node_desc);
      if (!rank1[j].active || !cable1.has_value() ||
          !SameCable(*cable0, *cable1)) {
        continue;
      }
      const Rank rank{rank0[i].name != names[0], rank1[j].name != names[1],
                      cable0->lane.value_or(cable1->lane.value_or(
                          std::numeric_limits<std::uint32_t>::max())),
                      i, j};
      if (!best.has_value() || rank < *best) {
        best = rank;
      }
    }
  }
  if (best.has_value()) {
    return RdmaDeviceChoice{.device = {rank0[std::get<3>(*best)].name,
                                       rank1[std::get<4>(*best)].name},
                            .by_cable = true,
                            .lanes = lanes};
  }
  std::string missing;
  for (std::uint32_t rank = 0; rank < 2; ++rank) {
    const auto devices = rank == 0 ? rank0 : rank1;
    if (!names[rank].empty() && Find(devices, names[rank]) == nullptr) {
      missing += "; --tp-rdma-device " + names[rank] + " is not on rank " +
                 std::to_string(rank);
    }
  }
  SetError(error,
           "no RDMA device pair shares a cable with both ports active "
           "(node_desc \"tbv l=... r=...\")" +
               named_apart + missing +
               "; pass each rank its device with "
               "--tp-rdma-device (" +
               Describe(0, rank0) + "; " + Describe(1, rank1) + ")");
  return std::nullopt;
}

std::string RdmaLinkStoppedMessage(const std::string& device,
                                   const std::string& failure) {
  return "the RDMA link on " + device + " stopped (" + failure +
         "): the driver stopped the link, or the peer host stopped answering; "
         "stop both ranks, restart the peer host if it is down, otherwise "
         "reload the RDMA driver on both hosts (gufo-usb4-reset, or rmmod and "
         "modprobe thunderbolt_ibverbs) before pairing again; see "
         "docs/two-machines/troubleshooting.md";
}

}  // namespace gufo::distributed
