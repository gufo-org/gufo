// Policy predicate for the hipBLASLt route of the shared BF16 GEMM helper:
// gufo::models::qwen::ShouldUseHipblasLtBf16Gemm.
//
// The boundary is the prefill arena's own. src/models/qwen/hip/prefill_chunk
// .cpp consults its hipBLASLt instance only for a packed batch (`batch_size
// > 1`, line 173) at `m >= 1024 && k >= 1024` (line 176); below that the
// tuned Tensile plan costs more in selection than it saves and the hipBLAS
// default already wins. This table pins that the predicate answers exactly
// where the arena answers, so an opted-in caller reaches the tuned route on
// the shapes the arena already tunes and the hipBLAS default nowhere else.
#include <cstdint>
#include <iostream>
#include <string_view>

#include "src/families/qwen/hip_common/gemm_route.hpp"

namespace {

int failures{0};

void Check(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
  }
}

using gufo::models::qwen::ShouldUseHipblasLtBf16Gemm;

void TestArenaEligibleShapes() {
  // The arena boundary itself: m and k at the 1024 gate, batch above one.
  Check(ShouldUseHipblasLtBf16Gemm(1024, 1024, 2), "the boundary shape");
  // The rerank pack: M=K=2560 projections over a 1500-row pack.
  Check(ShouldUseHipblasLtBf16Gemm(2560, 2560, 1500), "the rerank projection");
  // Above the boundary in either dimension stays eligible.
  Check(ShouldUseHipblasLtBf16Gemm(4096, 1024, 2), "m above the gate");
  Check(ShouldUseHipblasLtBf16Gemm(1024, 4096, 2), "k above the gate");
}

void TestSubBoundaryShapesStayOnHipblas() {
  Check(!ShouldUseHipblasLtBf16Gemm(1023, 1024, 2), "m one row below the gate");
  Check(!ShouldUseHipblasLtBf16Gemm(1024, 1023, 2), "k one row below the gate");
  Check(!ShouldUseHipblasLtBf16Gemm(256, 256, 4), "a small projection");
}

void TestBatchRegime() {
  // The arena reaches hipBLASLt inside its `batch_size > 1` regime, so a
  // single-row pack and an empty batch are never eligible.
  Check(!ShouldUseHipblasLtBf16Gemm(2560, 2560, 1), "a single-row pack");
  Check(!ShouldUseHipblasLtBf16Gemm(2560, 2560, 0), "an empty batch");
  Check(!ShouldUseHipblasLtBf16Gemm(0, 0, 0), "the zero shape");
}

// The predicate is constexpr so a fixed launch site decides at compile time.
static_assert(ShouldUseHipblasLtBf16Gemm(2560, 2560, 1500));
static_assert(!ShouldUseHipblasLtBf16Gemm(2560, 2560, 1));

}  // namespace

int main() {
  TestArenaEligibleShapes();
  TestSubBoundaryShapesStayOnHipblas();
  TestBatchRegime();
  if (failures != 0) {
    std::cerr << failures << " gemm policy checks failed\n";
    return 1;
  }
  std::cout << "gemm_policy_test passed.\n";
  return 0;
}
