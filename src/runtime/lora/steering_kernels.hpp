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

/// One steering term as a fused kernel takes it: a direction of the row's
/// width, its coefficient and its mode.
struct SteeringTerm {
  const float* v{};
  float coefficient{};
  bool ablate{};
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
/// out = residual + steer(update), row by row: `count` rows of `width`, each
/// array `stride` elements apart (`out` may alias `residual`). `update` is
/// left unchanged. Bit-identical to LaunchSteer on `update` followed by an
/// F32 residual add.
void LaunchSteerResidualAdd(const float* residual, const float* update,
                            float* out, const SteeringRows& rows,
                            const SteeringTerm& term, hipStream_t stream);
/// The steering scale of each of `rows` rows (SteerRowScale) into
/// `scales[rows]`, for a kernel that splits rows over blocks and applies
/// y + scales[r] * v[i] itself. Row r is the slot-order sum of its `nsum`
/// (1 or more) consecutive sub-rows of `width` floats. Addition writes the
/// coefficient.
void LaunchSteerRowScales(const float* x, std::uint32_t nsum,
                          std::uint32_t rows, std::uint32_t width,
                          const SteeringTerm& term, float* scales,
                          hipStream_t stream);
/// As LaunchSteerRowScales for routed rows: token t's row is the weighted
/// slot-order sum of its `slots` IEEE half rows (pairs[t * slots + k], weight
/// weights[t * slots + k]), as a MoE tail forms it.
void LaunchSteerPairScales(const void* pairs, const float* weights,
                           std::uint32_t slots, std::uint32_t tokens,
                           std::uint32_t width, const SteeringTerm& term,
                           float* scales, hipStream_t stream);
}  // namespace gufo::hip
