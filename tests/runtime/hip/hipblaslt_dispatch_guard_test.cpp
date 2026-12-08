// Dispatch-guard test for the hipBLASLt BF16 GEMM path.
//
// HipblasLtGemm::RunBf16 refuses a dispatch whose pointers the kernel would
// dereference are null instead of handing them to hipblasLtMatmul. A bad
// pointer there is not an error return: it is HSA_STATUS_ERROR_MEMORY_FAULT and
// exit_status=75 device_lost_shutdown, which takes the serving process down.
// The refusal is counted process-wide through HipblasGemmRefusals, which is
// what separates the guard's false from the one hipBLASLt would have produced
// anyway - remove the guard and the counter assertions below are the tests that
// fail.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "src/families/qwen/kernels/ops.hpp"
#include "src/runtime/hip/hip_utils.hpp"

namespace {

constexpr std::size_t kMatrixM = 256;
constexpr std::size_t kMatrixK = 256;
constexpr std::size_t kBatch = 4;

using gufo::hip::HipblasGemmRefusal;

std::uint16_t FloatToBf16Bits(float value) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return static_cast<std::uint16_t>(bits >> 16);
}

void Expect(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::abort();
  }
}

/// Real device buffers at a shape hipBLASLt resolves on gfx1151, so the only
/// thing a refusal case changes is the pointer under test.
struct DeviceBuffers {
  void* a_bf16{nullptr};
  void* x_bf16{nullptr};
  float* y{nullptr};

  DeviceBuffers() {
    std::vector<std::uint16_t> host(kMatrixM * kMatrixK, FloatToBf16Bits(1.0F));
    HIP_CHECK(hipMalloc(&a_bf16, host.size() * sizeof(std::uint16_t)));
    HIP_CHECK(hipMemcpy(a_bf16, host.data(),
                        host.size() * sizeof(std::uint16_t),
                        hipMemcpyHostToDevice));
    HIP_CHECK(hipMalloc(&x_bf16, kBatch * kMatrixK * sizeof(std::uint16_t)));
    HIP_CHECK(hipMemset(x_bf16, 0, kBatch * kMatrixK * sizeof(std::uint16_t)));
    HIP_CHECK(hipMalloc(&y, kBatch * kMatrixM * sizeof(float)));
    HIP_CHECK(hipMemset(y, 0, kBatch * kMatrixM * sizeof(float)));
  }

  ~DeviceBuffers() {
    (void)hipFree(y);
    (void)hipFree(x_bf16);
    (void)hipFree(a_bf16);
  }
};

std::uint64_t Refusals(HipblasGemmRefusal reason) {
  return gufo::hip::HipblasGemmRefusals(reason);
}

// The matmul-entry lock cannot be observed from the outside when it is held
// (that is the point of a mutex), so its removal proof reads the dispatch
// source: delete the lock and this is the test that fails. The behavioral
// evidence stays the concurrency gate; this pins the wiring against regression.
std::string ReadKernelSource() {
  std::ifstream file(GUFO_HIPBLASLT_GEMM_SOURCE);
  std::ostringstream buffer;
  buffer << file.rdbuf();
  return buffer.str();
}

}  // namespace

int main() {
  // A machine with no device cannot test this at all, and a skip here would
  // hide the guard's own evidence behind a green suite.
  int device_count = 0;
  if (hipGetDeviceCount(&device_count) != hipSuccess || device_count == 0) {
    std::cerr << "FAIL: no HIP device available for the dispatch guard tier\n";
    return 1;
  }

  gufo::hip::HipblasLtGemm gemm;
  DeviceBuffers buffers;
  gufo::hip::ResetHipblasLtPlanCounters();

  // Everything is good: the same buffers dispatched whole succeed and refuse
  // nothing.
  Expect(gemm.RunBf16(buffers.a_bf16, buffers.x_bf16, buffers.y, kBatch,
                      kMatrixM, kMatrixK),
         "a valid dispatch was refused");
  Expect(Refusals(HipblasGemmRefusal::kNullInput) == 0,
         "a valid dispatch was counted as a null-input refusal");

  // Knock exactly one pointer out at a time: refused, and refused by the guard.
  Expect(!gemm.RunBf16(nullptr, buffers.x_bf16, buffers.y, kBatch, kMatrixM,
                       kMatrixK),
         "a null weight pointer reached hipBLASLt");
  Expect(Refusals(HipblasGemmRefusal::kNullInput) == 1,
         "a null weight pointer was not counted as a refusal");

  Expect(!gemm.RunBf16(buffers.a_bf16, nullptr, buffers.y, kBatch, kMatrixM,
                       kMatrixK),
         "a null activation pointer reached hipBLASLt");
  Expect(Refusals(HipblasGemmRefusal::kNullInput) == 2,
         "a null activation pointer was not counted as a refusal");

  Expect(!gemm.RunBf16(buffers.a_bf16, buffers.x_bf16, nullptr, kBatch,
                       kMatrixM, kMatrixK),
         "a null output pointer reached hipBLASLt");
  Expect(Refusals(HipblasGemmRefusal::kNullInput) == 3,
         "a null output pointer was not counted as a refusal");

  // The scratch reasons are unprovable at these layouts, where every gfx1151
  // algorithm asks for zero workspace bytes; what is assertable is that they
  // stay quiet, so a serve run that trips one is news rather than noise.
  Expect(Refusals(HipblasGemmRefusal::kWorkspaceTooSmall) == 0,
         "a zero-workspace plan was refused for scratch it did not need");
  Expect(Refusals(HipblasGemmRefusal::kNullWorkspace) == 0,
         "a zero-workspace plan was refused for a null scratch pointer");

  // A refusal leaves the instance usable: the next good dispatch still runs.
  Expect(gemm.RunBf16(buffers.a_bf16, buffers.x_bf16, buffers.y, kBatch,
                      kMatrixM, kMatrixK),
         "the instance refused a valid dispatch after refusing a bad one");
  HIP_CHECK(hipDeviceSynchronize());

  // hipblasLtMatmul is entered by the arena instance and the fall-through
  // singleton from many threads on one handle and one workspace per instance;
  // concurrent entry aborts in rocBLASLt's per-call host allocation. RunBf16
  // must hold a process-global mutex across the call, acquired before it.
  const std::string source = ReadKernelSource();
  Expect(!source.empty(), "kernel source is readable for the wiring check");
  const std::size_t entry = source.find("hipblasLtMatmul(impl_->handle");
  Expect(entry != std::string::npos,
         "RunBf16 dispatches through hipblasLtMatmul");
  const std::size_t lock =
      source.find("lock_guard<std::mutex> entering_matmul");
  Expect(lock != std::string::npos,
         "RunBf16 takes no lock around the hipblasLtMatmul entry");
  Expect(lock < entry,
         "the matmul-entry lock is taken after the call it must serialize");
  Expect(source.find("std::mutex g_matmul_mutex") != std::string::npos,
         "the matmul-entry mutex is not process-global");

  std::cout << "hipBLASLt dispatch guard test passed on gfx1151.\n";
  return 0;
}
