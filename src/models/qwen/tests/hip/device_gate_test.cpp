#include <cstdlib>
#include <iostream>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include "src/models/qwen/tests/hip/support/device.hpp"

namespace {

void Check(bool condition, const char* message) {
  if (!condition) {
    std::cerr << "Qwen HIP device gate test failure: " << message << '\n';
    std::abort();
  }
}

void TestHipDeviceGateDecisions() {
  using gufo::test::HipDeviceRequirement;
  using gufo::test::ResolveHipDeviceGate;

  Check(ResolveHipDeviceGate(hipSuccess, 1, HipDeviceRequirement::kOptional) ==
            gufo::test::kHipTestSuccess,
        "visible device must pass");
  Check(ResolveHipDeviceGate(hipSuccess, 0, HipDeviceRequirement::kOptional) ==
            gufo::test::kCtestSkipReturnCode,
        "zero optional devices must skip");
  Check(ResolveHipDeviceGate(hipErrorNoDevice, 0,
                             HipDeviceRequirement::kOptional) ==
            gufo::test::kCtestSkipReturnCode,
        "hipErrorNoDevice must skip an optional test");
  Check(ResolveHipDeviceGate(hipErrorNoDevice, 0,
                             HipDeviceRequirement::kRequired) ==
            gufo::test::kHipTestFailure,
        "hipErrorNoDevice must fail a required test");
  Check(ResolveHipDeviceGate(hipErrorInvalidValue, 0,
                             HipDeviceRequirement::kOptional) ==
            gufo::test::kHipTestFailure,
        "other HIP discovery errors must fail");
}

}  // namespace
#endif  // defined(ENGINE_ENABLE_HIP)

int main() {
#if defined(ENGINE_ENABLE_HIP)
  TestHipDeviceGateDecisions();
  std::cout << "Qwen HIP device gate tests passed.\n";
  return EXIT_SUCCESS;
#else
  std::cerr << "HIP disabled; Qwen HIP device gate contract unavailable.\n";
  return EXIT_FAILURE;
#endif
}
