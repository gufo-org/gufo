#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::hip {
/// `count` rows of `width` values, `stride` elements apart. With `experts`
/// set, row r is a routed (token, slot) pair and keeps its values when
/// experts[r] is negative (an inactive slot).
struct SteeringRows {
  std::uint32_t count;
  std::uint32_t width;
  std::size_t stride;
  const int* experts{};
};

/// Ablation: y -= coefficient * (y . v) * v with a unit `v`; addition:
/// y += coefficient * v. Each row is reduced in a fixed order that does not
/// depend on the row count, so a row's result is bit-identical whatever the
/// batch.
void LaunchSteer(float* y, const SteeringRows& rows, const float* v,
                 float coefficient, bool ablate, hipStream_t stream);
/// `LaunchSteer` on IEEE half rows: widened, updated in float32 and rounded
/// back once.
void LaunchSteerFp16(void* y, const SteeringRows& rows, const float* v,
                     float coefficient, bool ablate, hipStream_t stream);
}  // namespace gufo::hip
