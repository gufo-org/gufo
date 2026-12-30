#include "src/runtime/diagnostics/machine_inventory.hpp"

#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>

#include "src/runtime/hip/arch.hpp"
#include "src/serving/program/model/cpp/diagnose.hpp"

namespace {

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAILED: " << message << "\n";
    std::exit(1);
  }
}

GufoMachineBytes Bytes(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

std::string_view View(GufoMachineBytes bytes) {
  return {reinterpret_cast<const char*>(bytes.data), bytes.len};
}

// The engine and the report name a GPU alike: Rust's rules are those of
// src/runtime/hip/arch.hpp.
void TestSameArchitectureRules() {
  using namespace std::string_view_literals;
  for (const auto id :
       {""sv, "1002:150e"sv, "1002:150E"sv, "1002:1586"sv, "1002:1587"sv,
        "1002:1588"sv, "1002:1589"sv, "1002:744c"sv, "pci:1002:1586:00"sv,
        "1002:1900"sv})
    Expect(View(gufo_machine_pci_target(Bytes(id))) ==
               (gufo::hip::IsRdna3PciId(id) ? gufo::hip::Rdna3PciArch(id)
                                             : gufo::hip::Rdna35PciArch(id)),
           id);
  for (const auto arch :
       {""sv, "gfx1100"sv, "gfx1150"sv, "gfx1151"sv, "gfx1152"sv,
        "gfx1151:sramecc-:xnack-"sv, "gfx1150:xnack-"sv, "GFX1151"sv,
        "gfx1103"sv, "gfx1103:xnack-"sv}) {
    Expect(View(gufo_machine_memory_type(Bytes(arch))) ==
               (gufo::hip::IsRdna3(arch) ? gufo::hip::Rdna3MemoryType(arch)
                                          : gufo::hip::Rdna35MemoryType(arch)),
           arch);
    for (const auto gpu :
         {""sv, "AMD Radeon 8060S Graphics"sv, "radeon 8050s"sv,
          "AMD Radeon 8065S"sv, "Radeon 8060SX"sv, "XRadeon 8060S"sv,
          "Radeon 890M"sv})
      for (const auto cpu :
           {""sv, "AMD RYZEN AI MAX+ 395 w/ Radeon 8060S"sv,
            "AMD Ryzen AI Max+ PRO 495 w/ Radeon 8065S"sv,
            "AMD Ryzen AI Max 385"sv, "AMD Ryzen AI Max+ 3955"sv,
            "AMD Ryzen AI Max+ 39"sv, "AMD Ryzen AI Max+395"sv,
            "AMD Ryzen AI Max+ 595"sv, "MyRyzen AI Max+ 395"sv,
            "AMD Ryzen AI 9 HX 370 w/ Radeon 890M"sv,
            "AMD Ryzen AI 9 HX PRO 375"sv, "AMD Ryzen AI 9 PRO HX 470"sv,
            "AMD Ryzen AI 9 365"sv, "AMD Ryzen AI 9 465"sv,
            "AMD Ryzen AI 9 355"sv, "AMD Ryzen AI 9 380"sv,
            "AMD Ryzen AI 7 350"sv, "Ryzen AI 9 x Ryzen AI 9 370"sv})
        Expect(
            View(gufo_machine_product(Bytes(arch), Bytes(gpu), Bytes(cpu))) ==
                gufo::hip::Rdna35MarketingName(arch, gpu, cpu),
            std::string(arch) + "|" + std::string(gpu) + "|" +
                std::string(cpu));
  }
}

void TestSummary() {
  const auto machine = gufo::diagnostics::CollectMachineSummary();
  Expect(machine.fingerprint_id.size() == 64, "the machine has a fingerprint");
  Expect(!gufo_machine_fingerprint(nullptr, nullptr, nullptr) &&
             !gufo_machine_gtt(0, nullptr),
         "missing arguments are refused");
}

// Reports name the build that wrote them: its revision and the compiler CMake
// detected, never fixed historical values (issue #1617).
void TestBuildProvenance() {
  const std::string_view revision = GUFO_TEST_EXPECTED_REVISION;
  const std::string_view compiler = GUFO_TEST_EXPECTED_CXX_COMPILER;
  Expect(gufo::diagnostics::BuildRevision() == revision, "build revision");
  Expect(gufo::diagnostics::BuildCompiler() == compiler, "build compiler");
  const gufo::diagnostics::MachineHost host;
  Expect(View(host.View().engine_revision) == revision,
         "diagnose engine revision");
  Expect(View(host.View().cxx_compiler) == compiler, "diagnose compiler");
}

void TestSections() {
  struct Seen {
    bool called = false;
    bool npu = false;
    bool rdma = false;
  };
  const auto collect = [](std::string_view section) {
    Seen seen;
    gufo::cli::CollectMachine(
        section, &seen, [](void* context, const GufoCliMachine* machine) {
          Expect(machine->host != nullptr, "a collected machine has a host");
          // This machine's NPU, if any: it opens, or there is a reason why not.
          if (machine->npu != nullptr && machine->npu->device_count != 0)
            Expect(machine->npu->opens != (machine->npu->error.len != 0),
                   "an NPU that does not open is reported so");
          *static_cast<Seen*>(context) = {.called = true,
                                          .npu = machine->npu != nullptr,
                                          .rdma = machine->rdma != nullptr};
        });
    Expect(seen.called, "the result arrives");
    return seen;
  };
  const auto npu = collect("npu");
  Expect(npu.npu && !npu.rdma, "the NPU section has the NPU alone");
  const auto rdma = collect("rdma");
  Expect(!rdma.npu && rdma.rdma, "the RDMA section has RDMA alone");
  const auto gpu = collect("gpu");
  Expect(!gpu.npu && !gpu.rdma, "the GPU section has neither");
}

}  // namespace

int main() {
  TestSameArchitectureRules();
  TestSummary();
  TestBuildProvenance();
  TestSections();
  std::cout << "PASS: machine inventory\n";
  return 0;
}
