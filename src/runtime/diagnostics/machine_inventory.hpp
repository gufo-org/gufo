#ifndef GUFO_CORE_DIAGNOSTICS_MACHINE_INVENTORY_HPP_
#define GUFO_CORE_DIAGNOSTICS_MACHINE_INVENTORY_HPP_

#include <gufo/machine_inventory.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

namespace gufo::diagnostics {

/// The C++ compiler that built Gufo, such as "GCC 16.2.0".
[[nodiscard]] std::string BuildCompiler();

/// The Gufo source revision this binary was built from (GUFO_REVISION).
[[nodiscard]] std::string BuildRevision();

/// The HIP devices, the OS's own values and the build, which the Rust
/// inventory (`machine_inventory/`) merges with the kernel's files.
class MachineHost {
public:
  MachineHost();
  ~MachineHost();
  /// Valid as long as this object.
  [[nodiscard]] const GufoMachineHost& View() const noexcept;

private:
  struct State;
  std::unique_ptr<State> state_;
};

/// What a benchmark records about the machine.
struct MachineSummary {
  std::string fingerprint_id;
  std::uint32_t compute_units{0};
};

[[nodiscard]] MachineSummary CollectMachineSummary();

/// The amdgpu GTT pool, the system memory the GPU can map.
struct GttUsage {
  std::uint64_t total_bytes{0};
  std::uint64_t used_bytes{0};
  /// On an APU the memory the BIOS reserves for the GPU; 0 when unknown.
  std::uint64_t vram_bytes{0};
};

/// GTT of the card at `index` among those that report it; nullopt past the
/// last and without amdgpu sysfs (Windows, other drivers). Reads only the
/// counters, so a log line can afford it.
[[nodiscard]] std::optional<GttUsage> QueryGtt(std::size_t index = 0);

}  // namespace gufo::diagnostics

#endif  // GUFO_CORE_DIAGNOSTICS_MACHINE_INVENTORY_HPP_
