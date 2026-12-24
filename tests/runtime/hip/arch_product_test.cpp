#include <cstdlib>
#include <iostream>
#include <string_view>

#include "src/runtime/hip/arch.hpp"

namespace {

using gufo::hip::Rdna35MarketingName;
using gufo::hip::Rdna35Product;
using gufo::hip::Rdna35ProductOf;

void Expect(bool condition, const char* message) {
  if (condition)
    return;
  std::cerr << message << '\n';
  std::abort();
}

// The names below are what /proc/cpuinfo and HIP report on real hosts.
constexpr std::string_view kStrixHaloCpu =
    "AMD RYZEN AI MAX+ 395 w/ Radeon 8060S";
constexpr std::string_view kGorgonHaloCpu =
    "AMD Ryzen AI Max+ PRO 495 w/ Radeon 8065S";

// The product name is a compile-time function of its inputs.
static_assert(Rdna35ProductOf("gfx1151", "AMD Radeon 8065S", kGorgonHaloCpu) ==
              Rdna35Product::kGorgonHalo);

}  // namespace

int main() {
  // Gorgon Halo shares gfx1151 and the PCI id with Strix Halo; the CPU model
  // or the GPU name tells them apart.
  Expect(Rdna35ProductOf("gfx1151", "AMD Radeon 8060S Graphics",
                         kStrixHaloCpu) == Rdna35Product::kStrixHalo,
         "Ryzen AI Max+ 395 is Strix Halo");
  Expect(Rdna35ProductOf("gfx1151:sramecc-:xnack-", "AMD Radeon 8065S",
                         kGorgonHaloCpu) == Rdna35Product::kGorgonHalo,
         "Ryzen AI Max+ PRO 495 is Gorgon Halo");
  Expect(Rdna35ProductOf("gfx1151", "", "AMD Ryzen AI Max 385") ==
             Rdna35Product::kStrixHalo,
         "Ryzen AI Max 385 (no +) is Strix Halo");
  Expect(Rdna35ProductOf("gfx1151", "", "AMD Ryzen AI Max PRO 485") ==
             Rdna35Product::kGorgonHalo,
         "Ryzen AI Max PRO 485 is Gorgon Halo");
  Expect(Rdna35ProductOf("gfx1151", "AMD Radeon 8065S Graphics", "") ==
             Rdna35Product::kGorgonHalo,
         "Radeon 8065S alone is Gorgon Halo");
  Expect(Rdna35ProductOf("gfx1151", "AMD Radeon 8050S", "") ==
             Rdna35Product::kStrixHalo,
         "Radeon 8050S alone is Strix Halo");
  // The CPU model wins over the GPU name, as PLATFORM_RULES orders them.
  Expect(Rdna35ProductOf("gfx1151", "AMD Radeon 8060S", kGorgonHaloCpu) ==
             Rdna35Product::kGorgonHalo,
         "the CPU model comes first");
  // Neither known: the generic gfx1151 name, not a guess.
  Expect(Rdna35ProductOf("gfx1151", "AMD Radeon Graphics", "AMD Eng Sample") ==
             Rdna35Product::kUnknown,
         "unidentified gfx1151 is unknown");
  Expect(Rdna35ProductOf("gfx1151") == Rdna35Product::kUnknown,
         "gfx1151 alone is unknown");
  // Model numbers are whole words: 3950 is not a 395.
  Expect(Rdna35ProductOf("gfx1151", "", "Ryzen AI Max 3950") ==
             Rdna35Product::kUnknown,
         "a four-digit model number matches nothing");

  // gfx1150: Strix Point and its 400-series refresh share the Radeon
  // 890M/880M names, so only the CPU model tells them apart.
  Expect(Rdna35ProductOf("gfx1150", "AMD Radeon 890M Graphics",
                         "AMD Ryzen AI 9 HX 370 w/ Radeon 890M") ==
             Rdna35Product::kStrixPoint,
         "Ryzen AI 9 HX 370 is Strix Point");
  Expect(Rdna35ProductOf("gfx1150", "", "AMD Ryzen AI 9 365 w/ Radeon 880M") ==
             Rdna35Product::kStrixPoint,
         "Ryzen AI 9 365 is Strix Point");
  Expect(Rdna35ProductOf("gfx1150", "", "AMD Ryzen AI 9 HX PRO 375") ==
             Rdna35Product::kStrixPoint,
         "Ryzen AI 9 HX PRO 375 is Strix Point");
  Expect(
      Rdna35ProductOf("gfx1150", "", "AMD Ryzen AI 9 HX 470 w/ Radeon 890M") ==
          Rdna35Product::kGorgonPoint,
      "Ryzen AI 9 HX 470 is Gorgon Point");
  Expect(Rdna35ProductOf("gfx1150", "", "AMD Ryzen AI 9 465") ==
             Rdna35Product::kGorgonPoint,
         "Ryzen AI 9 465 is Gorgon Point");
  Expect(Rdna35ProductOf("gfx1150", "AMD Radeon 890M Graphics", "") ==
             Rdna35Product::kUnknown,
         "Radeon 890M alone is unknown");
  // A Halo CPU never names a gfx1150 part, nor a Point CPU a gfx1151 part.
  Expect(
      Rdna35ProductOf("gfx1150", "", kGorgonHaloCpu) == Rdna35Product::kUnknown,
      "a Halo CPU does not name gfx1150");
  Expect(Rdna35ProductOf("gfx1151", "", "AMD Ryzen AI 9 HX 370") ==
             Rdna35Product::kUnknown,
         "a Point CPU does not name gfx1151");
  Expect(Rdna35ProductOf("gfx1100", "AMD Radeon 8065S", kGorgonHaloCpu) ==
             Rdna35Product::kUnsupported,
         "other targets are unsupported");

  Expect(Rdna35MarketingName("gfx1151", "AMD Radeon 8065S", kGorgonHaloCpu) ==
             "AMD Gorgon Halo GPU (gfx1151, Radeon 8065S)",
         "Gorgon Halo name");
  Expect(Rdna35MarketingName("gfx1151", "", kStrixHaloCpu) ==
             "AMD Strix Halo GPU (gfx1151, Radeon 8060S/8050S)",
         "Strix Halo name");
  Expect(Rdna35MarketingName("gfx1150", "", "AMD Ryzen AI 9 HX 370") ==
             "AMD Strix Point GPU (gfx1150, Radeon 890M/880M)",
         "Strix Point name");
  Expect(Rdna35MarketingName("gfx1150", "", "AMD Ryzen AI 9 HX 470") ==
             "AMD Gorgon Point GPU (gfx1150, Radeon 890M/880M)",
         "Gorgon Point name");
  Expect(Rdna35MarketingName("gfx1151") == "AMD RDNA 3.5 GPU (gfx1151)",
         "generic gfx1151 name");
  Expect(Rdna35MarketingName("gfx1150") == "AMD RDNA 3.5 GPU (gfx1150)",
         "generic gfx1150 name");
  Expect(Rdna35MarketingName("gfx1030") == "unsupported AMD GPU",
         "unsupported name");

  // RDNA 4 discrete GPUs (gfx1201 / gfx1200).
  Expect(gufo::hip::IsRdna4("gfx1201:sramecc-:xnack-"), "gfx1201 is RDNA 4");
  Expect(gufo::hip::IsRdna4("gfx1200"), "gfx1200 is RDNA 4");
  Expect(!gufo::hip::IsRdna4("gfx1151"), "gfx1151 is not RDNA 4");
  Expect(gufo::hip::IsSupportedGpu("gfx1201"), "gfx1201 is supported");
  Expect(gufo::hip::SupportedGpuPciArch("1002:7551") == "gfx1201",
         "R9700 PCI id maps to gfx1201");
  Expect(gufo::hip::SupportedGpuPciArch("1002:7590") == "gfx1200",
         "Navi 44 PCI id maps to gfx1200");
  Expect(gufo::hip::GpuMarketingName("gfx1201", "AMD Radeon AI PRO R9700") ==
             "AMD Radeon AI PRO R9700 (gfx1201)",
         "R9700 marketing name");
  Expect(gufo::hip::GpuMemoryType("gfx1201") == "GDDR6 (Discrete)",
         "RDNA 4 reports discrete GDDR6 memory");
  return 0;
}
