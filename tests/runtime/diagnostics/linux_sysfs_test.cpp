#include "src/runtime/diagnostics/linux_sysfs.hpp"

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>

#include "gufo/cli.h"
#include "src/cli/diagnose/diagnose.h"
#include "src/platform/os/os_info.hpp"
#include "src/runtime/diagnostics/system_inventory.hpp"

namespace {

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
  }
}

void Write(const std::filesystem::path& path, std::string_view content) {
  std::filesystem::create_directories(path.parent_path());
  std::ofstream(path) << content;
}

}  // namespace

int main() {
  const auto root =
      std::filesystem::temp_directory_path() /
      ("gufo-sysfs-" + std::to_string(gufo::platform::ProcessId()));
  std::filesystem::remove_all(root);
  const auto sys = root / "sys";
  const auto nodes = sys / "class" / "kfd" / "kfd" / "topology" / "nodes";

  // Strix Halo layout: a CPU node without SIMDs and the gfx1151 node at
  // 0000:c5:00.0 (location_id 0xc500) with 80 SIMDs, two per CU.
  Write(nodes / "0" / "properties",
        "cpu_cores_count 32\nsimd_count 0\nlocation_id 0\ndomain 0\n");
  Write(nodes / "1" / "properties",
        "cpu_cores_count 0\nsimd_count 80\nsimd_per_cu 2\n"
        "location_id 50432\ndomain 0\n");
  const auto card = sys / "class" / "drm" / "card1" / "device";
  Write(card / "uevent",
        "DRIVER=amdgpu\nPCI_ID=1002:1586\nPCI_SLOT_NAME=0000:c5:00.0\n");

  const gufo::diagnostics::LinuxSysfs sysfs(sys, root / "proc");
  Expect(sysfs.QueryKfdComputeUnits("0000:c5:00.0") == 40u,
         "KFD node at the GPU's PCI slot reports 40 CUs");
  Expect(!sysfs.QueryKfdComputeUnits("0000:c6:00.0"),
         "no KFD node matches another PCI slot");
  Expect(!sysfs.QueryKfdComputeUnits("0001:c5:00.0"),
         "no KFD node matches another PCI domain");
  Expect(!sysfs.QueryKfdComputeUnits("not-a-slot"),
         "a malformed PCI slot matches nothing");

  const auto gpus = sysfs.QueryDrmGpuDevices();
  Expect(gpus.size() == 1 && gpus[0].compute_units == 40,
         "the DRM card carries its KFD compute units");

  Expect(!gpus[0].gtt && !sysfs.QueryGtt(),
         "a card without GTT counters reports no GTT");

  // The amdgpu default GTT on a 128 GB Strix Halo (62.5 GiB), and a card
  // without counters listed first that QueryGtt skips.
  Write(card / "mem_info_gtt_total", "67147419648\n");
  Write(card / "mem_info_gtt_used", "19386368\n");
  Write(sys / "class" / "drm" / "card0" / "device" / "uevent",
        "DRIVER=simpledrm\n");
  const auto gtt = sysfs.QueryGtt();
  Expect(gtt && gtt->total_bytes == 67147419648ull &&
             gtt->used_bytes == 19386368ull,
         "QueryGtt reads the first card with GTT counters");
  bool card_gtt = false;
  for (const auto& gpu : sysfs.QueryDrmGpuDevices())
    card_gtt |= gpu.card_name == "card1" && gpu.gtt &&
                gpu.gtt->total_bytes == 67147419648ull;
  Expect(card_gtt, "the DRM card carries its GTT counters");
  Expect(gtt->vram_total_bytes == 0, "a card without VRAM counters reports 0");
  // The 96 GiB BIOS reserve of #2105.
  Write(card / "mem_info_vram_total", "103079215104\n");
  Expect(sysfs.QueryGtt()->vram_total_bytes == 103079215104ull,
         "QueryGtt reads the VRAM size beside GTT");

  // gufo diagnose on #2105's machine: 30 GiB of RAM left beside the reserve,
  // and the amdgpu default GTT of half of it.
  const auto gtt_facts = [&] {
    GufoCliGtt facts{};
    gufo::cli::CollectMachine(
        sysfs, "gpu", false, &facts,
        [](void* context, const GufoCliMachine* machine) {
          Expect(machine->gtt != nullptr, "the GPU section reports GTT");
          Expect(machine->npu == nullptr && machine->rdma == nullptr,
                 "it leaves the NPU and RDMA out");
          *static_cast<GufoCliGtt*>(context) = *machine->gtt;
        });
    return facts;
  };
  Write(root / "proc" / "meminfo",
        "MemTotal:       31457280 kB\nMemAvailable:   30408704 kB\n");
  Write(card / "mem_info_gtt_total", "16106127360\n");
  auto facts = gtt_facts();
  Expect(facts.bios_reserve && facts.vram_bytes == 103079215104ull,
         "a 96 GiB BIOS reserve is found");
  Expect(facts.total_bytes == 16106127360ull && facts.used_bytes == 19386368ull,
         "the GTT counters are reported");
  // At the 512 MiB minimum only the GTT advice is left.
  Write(card / "mem_info_vram_total", "536870912\n");
  facts = gtt_facts();
  Expect(!facts.bios_reserve && facts.below_recommended &&
             facts.recommended_bytes == 26624ull << 20,
         "the minimum reserve gets the GTT advice");
  // A discrete card's VRAM is not a reserve: its GTT advice is unchanged.
  const auto simpledrm = sys / "class" / "drm" / "card0";
  std::filesystem::remove_all(simpledrm);
  Write(card / "uevent",
        "DRIVER=amdgpu\nPCI_ID=1002:744c\nPCI_SLOT_NAME=0000:c5:00.0\n");
  Write(card / "mem_info_vram_total", "25753026560\n");
  facts = gtt_facts();
  Expect(!facts.bios_reserve && facts.below_recommended &&
             facts.recommended_bytes == 26624ull << 20,
         "a discrete GPU keeps the GTT advice");
  Write(simpledrm / "device" / "uevent", "DRIVER=simpledrm\n");
  Write(card / "uevent",
        "DRIVER=amdgpu\nPCI_ID=1002:1586\nPCI_SLOT_NAME=0000:c5:00.0\n");
  Write(card / "mem_info_gtt_total", "67147419648\n");
  Write(card / "mem_info_gtt_used", "not-a-number\n");
  Expect(!sysfs.QueryGtt(), "unparsable GTT counters report no GTT");

  // MemTotal 128073 MiB: the recommended GTT is 123977 MiB.
  constexpr std::uint64_t kMiB = 1ull << 20;
  constexpr std::uint64_t ram = 128073 * kMiB;
  static_assert(gufo::diagnostics::RecommendedGttBytes(ram) == 123977 * kMiB);
  static_assert(gufo::diagnostics::GttBelowRecommended(67147419648ull, ram));
  static_assert(!gufo::diagnostics::GttBelowRecommended(123977 * kMiB, ram));
  static_assert(!gufo::diagnostics::GttBelowRecommended(126976 * kMiB, ram));
  static_assert(!gufo::diagnostics::GttBelowRecommended(
      123977 * kMiB - 1000 * kMiB, ram));
  static_assert(gufo::diagnostics::RecommendedGttBytes(1ull << 30) == 0);
  static_assert(!gufo::diagnostics::CarveOutAboveMinimum(0));
  static_assert(!gufo::diagnostics::CarveOutAboveMinimum(512 * kMiB));
  static_assert(!gufo::diagnostics::CarveOutAboveMinimum(1536 * kMiB));
  static_assert(gufo::diagnostics::CarveOutAboveMinimum(2048 * kMiB));
  static_assert(gufo::diagnostics::CarveOutAboveMinimum(96ull << 30));

  // A laptop that also carries a discrete AMD GPU (an eGPU dock, or a Strix
  // Point gaming laptop): the discrete card is enumerated first, so the
  // lowest-numbered card is not the iGPU Gufo runs on. SelectRdna35Device must
  // follow the PCI device id, otherwise the inventory reports the discrete
  // card's id, compute units and GTT for an RDNA 3.5 machine.
  {
    const auto multi = root / "multi";
    const auto drm = multi / "sys" / "class" / "drm";
    const auto nodes =
        multi / "sys" / "class" / "kfd" / "kfd" / "topology" / "nodes";
    // location_id = bus << 8 | device << 3 | function, so 03:00.0 -> 768 and
    // c4:00.0 -> 50176.
    Write(nodes / "0" / "properties",
          "cpu_cores_count 0\nsimd_count 128\nsimd_per_cu 2\n"
          "location_id 768\ndomain 0\n");
    Write(nodes / "1" / "properties",
          "cpu_cores_count 0\nsimd_count 32\nsimd_per_cu 2\n"
          "location_id 50176\ndomain 0\n");
    // card0: Radeon 7600M XT (RDNA 3, gfx1102), not a supported part.
    Write(drm / "card0" / "device" / "uevent",
          "DRIVER=amdgpu\nPCI_ID=1002:7480\n"
          "PCI_SLOT_NAME=0000:03:00.0\n");
    Write(drm / "card0" / "device" / "mem_info_gtt_total", "1\n");
    // card1: the Strix Point iGPU. amdgpu reports the ids in upper case, so
    // this also pins the normalisation: an un-normalised "150E" matches none
    // of the RDNA 3.5 device ids and the card would be treated as foreign.
    Write(drm / "card1" / "device" / "uevent",
          "DRIVER=amdgpu\nPCI_ID=1002:150E\n"
          "PCI_SLOT_NAME=0000:c4:00.0\n");
    Write(drm / "card1" / "device" / "mem_info_gtt_total", "51539607552\n");
    Write(drm / "card1" / "device" / "mem_info_gtt_used", "25833472\n");

    const gufo::diagnostics::LinuxSysfs both(multi / "sys", multi / "proc");
    const auto cards = both.QueryDrmGpuDevices();
    Expect(cards.size() == 2, "both DRM cards are enumerated");
    const auto* rdna = gufo::diagnostics::SelectRdna35Device(cards);
    Expect(rdna != nullptr && rdna->card_name == "card1",
           "the RDNA 3.5 card is selected over the discrete GPU listed first");
    Expect(rdna != nullptr && rdna->pci_id == "1002:150e",
           "the PCI id is normalised to lower case as HIP reports it");
    Expect(rdna != nullptr && rdna->compute_units == 16,
           "the selected card carries the Strix Point compute units");
    Expect(rdna != nullptr && rdna->gtt &&
               rdna->gtt->total_bytes == 51539607552ull,
           "the selected card carries the Strix Point GTT counters");
  }

  // An LXC container (#2030): /proc/meminfo is LXCFS's view of the 92 GiB
  // memory.max, the NUMA node file still counts the host's 188 GiB, and the
  // limit sits on the container's cgroup above a service that says "max".
  {
    const auto lxc = root / "lxc";
    constexpr std::uint64_t kGiB = 1ull << 30;
    Write(lxc / "proc" / "meminfo",
          "MemTotal:       96468992 kB\nMemFree:        90000000 kB\n"
          "MemAvailable:   93032328 kB\n");
    Write(lxc / "sys" / "devices" / "system" / "node" / "node0" / "meminfo",
          "Node 0 MemTotal:       197132288 kB\n"
          "Node 0 MemFree:         20000000 kB\n");
    Write(lxc / "proc" / "self" / "cgroup", "0::/system.slice/gufo.service\n");
    const auto cgroup = lxc / "sys" / "fs" / "cgroup";
    Write(cgroup / "memory.max", std::to_string(92 * kGiB) + "\n");
    Write(cgroup / "system.slice" / "gufo.service" / "memory.max", "max\n");
    const gufo::diagnostics::LinuxSysfs container(lxc / "sys", lxc / "proc");
    Expect(container.QueryNodeMemTotal() == 197132288ull * 1024,
           "the node files report the host's memory");
    Expect(container.QueryCgroupMemoryLimit() == 92 * kGiB,
           "the limit of a limited ancestor is found");
    const auto inventory = gufo::diagnostics::CollectSystemInventory(container);
    Expect(inventory.memory.total_bytes == 197132288ull * 1024 &&
               inventory.memory.cgroup_limit_bytes == 92 * kGiB,
           "the inventory reports host memory and the limit separately");
    Expect(inventory.ToHuman().find("Memory Limit        : 92 GiB (cgroup)") !=
               std::string::npos,
           "the human report names the limit");
    std::uint64_t limit = 0;
    gufo::cli::CollectMachine(container, "platform", false, &limit,
                              [](void* context, const GufoCliMachine* machine) {
                                *static_cast<std::uint64_t*>(context) =
                                    machine->cgroup_limit_bytes;
                              });
    Expect(limit == 92 * kGiB, "gufo diagnose gets the limit");
    // This machine's NPU, if any: it opens, or there is a reason why not.
    gufo::cli::CollectMachine(
        container, "npu", false, nullptr,
        [](void*, const GufoCliMachine* machine) {
          Expect(machine->npu != nullptr, "the NPU section reports the NPU");
          const auto& npu = *machine->npu;
          Expect(npu.opens == (npu.device_count != 0 && npu.error.len == 0),
                 "an NPU that does not open is reported so");
        });
    Write(cgroup / "memory.max", "max\n");
    Expect(!container.QueryCgroupMemoryLimit(),
           "unlimited cgroups report no limit");
    Expect(!gufo::diagnostics::LinuxSysfs(lxc / "none", lxc / "none")
                .QueryNodeMemTotal(),
           "without node files there is no node total");
  }

  std::filesystem::remove_all(root);
  std::cout << "linux_sysfs_test: all checks passed\n";
  return 0;
}
