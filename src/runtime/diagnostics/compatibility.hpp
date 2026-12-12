#ifndef GUFO_CORE_DIAGNOSTICS_COMPATIBILITY_HPP_
#define GUFO_CORE_DIAGNOSTICS_COMPATIBILITY_HPP_

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "src/runtime/diagnostics/system_inventory.hpp"

namespace gufo::diagnostics {

enum class CompatibilityVerdict : std::uint8_t {
  kSupported,
  kUnsupported,
  kUnknown,
};

[[nodiscard]] std::string_view ToString(CompatibilityVerdict verdict);

struct CompatibilityItem {
  std::string component;
  CompatibilityVerdict verdict{CompatibilityVerdict::kSupported};
  std::string detected_value;
  std::string required_value;
  std::string evidence;
  std::string remediation_hint;
};

struct CompatibilityReport {
  CompatibilityVerdict overall_verdict{CompatibilityVerdict::kSupported};
  std::vector<CompatibilityItem> items;

  [[nodiscard]] std::string ToJson() const;
  [[nodiscard]] std::string ToHuman() const;
};

[[nodiscard]] CompatibilityReport EvaluateCompatibility(
    const SystemInventory& inventory, std::string_view section = "all");

}  // namespace gufo::diagnostics

#endif  // GUFO_CORE_DIAGNOSTICS_COMPATIBILITY_HPP_
