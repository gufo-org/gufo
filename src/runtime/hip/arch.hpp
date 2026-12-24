#ifndef GUFO_CORE_HIP_ARCH_HPP_
#define GUFO_CORE_HIP_ARCH_HPP_

#include <cstddef>
#include <string>
#include <string_view>

namespace gufo::hip {

// RDNA 3.5 integrated APUs.
//
//   gfx1151  Strix Halo   Ryzen AI Max 3xx  Radeon 8060S / 8050S  40 CU
//            Gorgon Halo  Ryzen AI Max 4xx  Radeon 8065S          40 CU
//                         LPDDR5X 256-bit
//   gfx1150  Strix Point  Ryzen AI 9 3xx    Radeon 890M / 880M    16 CU
//            Gorgon Point Ryzen AI 9 4xx    Radeon 890M / 880M    16 CU
//                         DDR5 or LPDDR5X
//
// Gorgon Halo and Gorgon Point are refreshes: they share the GPU target and
// the PCI device ID with the part they refresh (Gorgon Halo reports gfx1151
// and 1002:1586 like Strix Halo), so only the CPU model or the GPU marketing
// name tells the product lines apart.
//
// Both expose Wave32 and the same instruction set, so every kernel in this
// repository runs unmodified on either part. What differs is scale: the CU
// count and the memory subsystem. Token generation on a dense 27B model is
// memory-bound, so gfx1150 lands near 5 tok/s against Strix Halo's 13 tok/s
// purely because DDR5-5600 dual-channel delivers 87 GB/s against 240 GB/s.
// That is a hardware ceiling, not a kernel defect.
//
// Keep the architecture string as reported by the driver. Normalizing
// gfx1150 to gfx1151 would make two different machines share a fingerprint
// and a disk-cache identity, which is exactly what the cache keys exist to
// prevent.
inline constexpr std::string_view kGfx1150 = "gfx1150";
inline constexpr std::string_view kGfx1151 = "gfx1151";
inline constexpr std::string_view kGfx1200 = "gfx1200";
inline constexpr std::string_view kGfx1201 = "gfx1201";

// gcnArchName carries feature suffixes ("gfx1150:sramecc+:xnack-"), so match
// on the prefix rather than the whole string.
[[nodiscard]] constexpr bool IsRdna35(std::string_view arch) noexcept {
  return arch.starts_with(kGfx1150) || arch.starts_with(kGfx1151);
}

[[nodiscard]] constexpr bool IsRdna4(std::string_view arch) noexcept {
  return arch.starts_with(kGfx1200) || arch.starts_with(kGfx1201);
}

[[nodiscard]] constexpr bool IsSupportedGpu(std::string_view arch) noexcept {
  return IsRdna35(arch) || IsRdna4(arch);
}

// The GPU target alone: true for the refresh too (Gorgon Point, Gorgon Halo).
// Rdna35ProductOf names the product line.
[[nodiscard]] constexpr bool IsStrixPoint(std::string_view arch) noexcept {
  return arch.starts_with(kGfx1150);
}

[[nodiscard]] constexpr bool IsStrixHalo(std::string_view arch) noexcept {
  return arch.starts_with(kGfx1151);
}

namespace detail {

[[nodiscard]] constexpr char AsciiLower(char c) noexcept {
  return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
}

[[nodiscard]] constexpr bool IsAsciiDigit(char c) noexcept {
  return c >= '0' && c <= '9';
}

[[nodiscard]] constexpr bool IsWordChar(char c) noexcept {
  const char lower = AsciiLower(c);
  return IsAsciiDigit(c) || (lower >= 'a' && lower <= 'z') || c == '_';
}

// The position after `word` when it starts at text[pos], ignoring ASCII case;
// npos otherwise.
[[nodiscard]] constexpr std::size_t MatchAt(std::string_view text,
                                            std::size_t pos,
                                            std::string_view word) noexcept {
  if (pos > text.size() || text.size() - pos < word.size()) {
    return std::string_view::npos;
  }
  for (std::size_t i = 0; i < word.size(); ++i) {
    if (AsciiLower(text[pos + i]) != AsciiLower(word[i])) {
      return std::string_view::npos;
    }
  }
  return pos + word.size();
}

[[nodiscard]] constexpr std::size_t SkipOptional(
    std::string_view text, std::size_t pos, std::string_view word) noexcept {
  const std::size_t after = MatchAt(text, pos, word);
  return after == std::string_view::npos ? pos : after;
}

// Whether `word` occurs in `text` as a whole word, ignoring ASCII case.
[[nodiscard]] constexpr bool ContainsWord(std::string_view text,
                                          std::string_view word) noexcept {
  for (std::size_t start = 0; start < text.size(); ++start) {
    if (start > 0 && IsWordChar(text[start - 1])) {
      continue;
    }
    const std::size_t end = MatchAt(text, start, word);
    if (end != std::string_view::npos &&
        (end == text.size() || !IsWordChar(text[end]))) {
      return true;
    }
  }
  return false;
}

// The three-digit model number of a Ryzen AI CPU of `series` ("Ryzen AI Max",
// "Ryzen AI 9"), matched like
// `\b<series>\+? (?:PRO )?(?:HX )?(?:PRO )?\d{3}\b` ignoring case; 0 when the
// CPU model names none.
[[nodiscard]] constexpr int RyzenAiModelNumber(
    std::string_view cpu_model, std::string_view series) noexcept {
  for (std::size_t start = 0; start < cpu_model.size(); ++start) {
    if (start > 0 && IsWordChar(cpu_model[start - 1])) {
      continue;
    }
    std::size_t pos = MatchAt(cpu_model, start, series);
    if (pos == std::string_view::npos) {
      continue;
    }
    pos = SkipOptional(cpu_model, pos, "+");
    pos = MatchAt(cpu_model, pos, " ");
    if (pos == std::string_view::npos) {
      continue;
    }
    // "PRO HX" and "HX PRO" both ship (Ryzen AI 9 HX PRO 375).
    pos = SkipOptional(cpu_model, pos, "PRO ");
    pos = SkipOptional(cpu_model, pos, "HX ");
    pos = SkipOptional(cpu_model, pos, "PRO ");
    if (cpu_model.size() - pos < 3 || !IsAsciiDigit(cpu_model[pos]) ||
        !IsAsciiDigit(cpu_model[pos + 1]) ||
        !IsAsciiDigit(cpu_model[pos + 2]) ||
        (pos + 3 < cpu_model.size() && IsWordChar(cpu_model[pos + 3]))) {
      continue;
    }
    return (cpu_model[pos] - '0') * 100 + (cpu_model[pos + 1] - '0') * 10 +
           (cpu_model[pos + 2] - '0');
  }
  return 0;
}

}  // namespace detail

// RDNA 3.5 product lines. kUnknown is a supported GPU target whose product
// line neither the CPU model nor the GPU name identifies.
enum class Rdna35Product {
  kUnsupported,
  kUnknown,
  kStrixHalo,
  kGorgonHalo,
  kStrixPoint,
  kGorgonPoint,
};

// The product line of a GPU target, from the CPU model (/proc/cpuinfo's
// "model name", e.g. "AMD Ryzen AI Max+ PRO 495 w/ Radeon 8065S") and the
// GPU marketing name (HIP's device name, e.g. "AMD Radeon 8065S"). The CPU
// model comes first. These are the fingerprint fields and patterns
// PLATFORM_RULES in tools/gufo/benchmarks/core.py matches for gfx1151, so
// diagnostics and benchmark records name a Halo host alike. The benchmark
// platforms group every gfx1150 host as Strix Point; diagnostics still name
// Gorgon Point, which the GPU name cannot tell from Strix Point.
[[nodiscard]] constexpr Rdna35Product Rdna35ProductOf(
    std::string_view arch, std::string_view gpu_name = {},
    std::string_view cpu_model = {}) noexcept {
  if (IsStrixHalo(arch)) {
    const int model = detail::RyzenAiModelNumber(cpu_model, "Ryzen AI Max");
    if (model >= 300 && model < 400) {
      return Rdna35Product::kStrixHalo;
    }
    if (model >= 400 && model < 500) {
      return Rdna35Product::kGorgonHalo;
    }
    if (detail::ContainsWord(gpu_name, "Radeon 8060S") ||
        detail::ContainsWord(gpu_name, "Radeon 8050S")) {
      return Rdna35Product::kStrixHalo;
    }
    if (detail::ContainsWord(gpu_name, "Radeon 8065S")) {
      return Rdna35Product::kGorgonHalo;
    }
    return Rdna35Product::kUnknown;
  }
  if (IsStrixPoint(arch)) {
    // Ryzen AI 9 HX 370/375, 365 and their 400-series refreshes. Radeon
    // 890M/880M ship in both, so the GPU name settles nothing.
    const int model = detail::RyzenAiModelNumber(cpu_model, "Ryzen AI 9");
    const int line = model / 100;
    const int tier = model / 10 % 10;
    if ((line == 3 || line == 4) && (tier == 6 || tier == 7)) {
      return line == 3 ? Rdna35Product::kStrixPoint
                       : Rdna35Product::kGorgonPoint;
    }
    return Rdna35Product::kUnknown;
  }
  return Rdna35Product::kUnsupported;
}

// Human-readable product name for diagnostics and error messages. Without a
// CPU model or GPU name that identifies the product line, it names the GPU
// target alone rather than guess between a part and its refresh.
[[nodiscard]] constexpr std::string_view Rdna35MarketingName(
    std::string_view arch, std::string_view gpu_name = {},
    std::string_view cpu_model = {}) noexcept {
  switch (Rdna35ProductOf(arch, gpu_name, cpu_model)) {
    case Rdna35Product::kStrixHalo:
      return "AMD Strix Halo GPU (gfx1151, Radeon 8060S/8050S)";
    case Rdna35Product::kGorgonHalo:
      return "AMD Gorgon Halo GPU (gfx1151, Radeon 8065S)";
    case Rdna35Product::kStrixPoint:
      return "AMD Strix Point GPU (gfx1150, Radeon 890M/880M)";
    case Rdna35Product::kGorgonPoint:
      return "AMD Gorgon Point GPU (gfx1150, Radeon 890M/880M)";
    case Rdna35Product::kUnknown:
      return IsStrixHalo(arch) ? "AMD RDNA 3.5 GPU (gfx1151)"
                               : "AMD RDNA 3.5 GPU (gfx1150)";
    case Rdna35Product::kUnsupported:
      break;
  }
  return "unsupported AMD GPU";
}

// Unified memory type shipped with each part. Strix Halo always pairs its iGPU
// with LPDDR5X on a 256-bit bus, so the part determines the type. Strix Point
// can ship with either DDR5 or LPDDR5X depending on the laptop, so the part
// alone does not determine it and the fingerprint reports the shared "Unified"
// kind instead of guessing a module type.
[[nodiscard]] constexpr std::string_view Rdna35MemoryType(
    std::string_view arch) noexcept {
  if (IsStrixHalo(arch)) {
    return "LPDDR5X (Unified)";
  }
  return "Unified";
}

// PCI device IDs, used when HIP is unavailable or before the driver reports
// gcnArchName. Strix Halo ships as 1586/1587/1588 (Gorgon Halo shares
// 1586); Strix Point as 150e. The id names the GPU target, not the product.
[[nodiscard]] constexpr bool IsRdna35PciId(std::string_view pci_id) noexcept {
  return pci_id.find("1002:1586") != std::string_view::npos ||
         pci_id.find("1002:1587") != std::string_view::npos ||
         pci_id.find("1002:1588") != std::string_view::npos ||
         pci_id.find("1002:150e") != std::string_view::npos;
}

[[nodiscard]] constexpr std::string_view Rdna35PciArch(
    std::string_view pci_id) noexcept {
  if (pci_id.find("1002:150e") != std::string_view::npos) {
    return kGfx1150;
  }
  if (IsRdna35PciId(pci_id)) {
    return kGfx1151;
  }
  return {};
}

// Discrete RDNA 4 PCI IDs (Navi 48: Radeon AI PRO R9700 / RX 9070 series;
// Navi 44: gfx1200).
[[nodiscard]] constexpr bool IsRdna4PciId(std::string_view pci_id) noexcept {
  return pci_id.find("1002:7550") != std::string_view::npos ||
         pci_id.find("1002:7551") != std::string_view::npos ||
         pci_id.find("1002:7552") != std::string_view::npos ||
         pci_id.find("1002:7590") != std::string_view::npos;
}

[[nodiscard]] constexpr std::string_view Rdna4PciArch(
    std::string_view pci_id) noexcept {
  if (pci_id.find("1002:7590") != std::string_view::npos) {
    return kGfx1200;
  }
  if (IsRdna4PciId(pci_id)) {
    return kGfx1201;
  }
  return {};
}

[[nodiscard]] constexpr std::string_view SupportedGpuPciArch(
    std::string_view pci_id) noexcept {
  if (const auto arch = Rdna35PciArch(pci_id); !arch.empty()) {
    return arch;
  }
  return Rdna4PciArch(pci_id);
}

[[nodiscard]] constexpr std::string_view GpuMarketingName(
    std::string_view arch, std::string_view gpu_name = {},
    std::string_view cpu_model = {}) noexcept {
  if (IsRdna35(arch)) {
    return Rdna35MarketingName(arch, gpu_name, cpu_model);
  }
  if (arch.starts_with(kGfx1201)) {
    if (detail::ContainsWord(gpu_name, "R9700")) {
      return "AMD Radeon AI PRO R9700 (gfx1201)";
    }
    return "AMD RDNA 4 GPU (gfx1201)";
  }
  if (arch.starts_with(kGfx1200)) {
    return "AMD RDNA 4 GPU (gfx1200)";
  }
  return "unsupported AMD GPU";
}

[[nodiscard]] constexpr std::string_view GpuMemoryType(
    std::string_view arch) noexcept {
  if (IsRdna4(arch)) {
    return "GDDR6 (Discrete)";
  }
  return Rdna35MemoryType(arch);
}

}  // namespace gufo::hip

#endif  // GUFO_CORE_HIP_ARCH_HPP_
