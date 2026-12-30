#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_KERNELS_HC_MIX_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_KERNELS_HC_MIX_HPP_

// Host-visible operands of the qwen4exp fused hyper-connection mixer
// (hc_mix_fused.hip.hpp implements it).

#include <cstddef>
#include <cstdint>
#include <gufo/ext/experimental/steering_kernels.hpp>

#include "src/families/qwen/qwen4exp_kernels/step_mark.hpp"
#include "src/families/qwen/qwen4exp_model/config.hpp"

namespace gufo::models::qwen4exp::rocm {

/// Storage of a fused mixer's projections. kC12: their BF16 weights as stored,
/// losslessly in 12.25 bits each (the engine's EncodeC12): per row, per chunk
/// of min(cols, 2,048) weights, a byte of sign and mantissa per weight, a
/// nibble of exponent per weight (byte i of eight weights: weight i low,
/// i + 4 high) and a base exponent per 32 weights. A zero base escapes its
/// block to 32 BF16 weights in the side rows, at the index its first four code
/// bytes hold. The projections then multiply the F32 rows, not their Q8_1
/// codes, in SmallGemm's order for whole rows.
enum class HcMixWeights : std::uint8_t { kQ8_0, kC12 };

/// Whether HcMixQ8Fused takes geometry `g`'s mixers as kC12 rows: `down` in
/// four chunks of 2,048 weights, `up` in one of 256.
constexpr bool HcMixTakesC12(const Geometry& g) {
  return g.hidden == 2048 && g.hc_rank == 256;
}

/// Operands of HcMixQ8Fused: the decode combine HcCombineQ8_1 would run
/// (res, block_out, inject, gamma, xn, xn_q8), the next mixer's Q8_0
/// projections with its SiluScaleQ8_1 rows (lo, lo_q8 of `lo_q8_cols`), and
/// HcMixEpilogue's outputs; a null `inject_w` writes no inject partials.
struct HcFusedMix {
  const void* down;  ///< Q8_0 [rank][streams * hidden]
  const void* up;    ///< Q8_0 [streams * hidden][rank]
  float* res;
  const float* block_out;
  const float* inject;
  std::uint32_t inject_parts;
  const float* gamma;
  float* xn;
  void* xn_q8;
  float* lo;
  void* lo_q8;
  std::uint32_t lo_q8_cols;
  const float* inject_w;
  float* mixed;
  void* mixed_q8;     ///< optional Q8_1 rows of mixed
  float* inject_out;  ///< HcInjectParts(hidden) partials per logit
  std::uint32_t hidden;
  std::uint32_t streams;
  std::uint32_t rank;
  float eps;
  float scale;  ///< the SiLU input scale, 1 / streams
  /// Optional: the first `next_bytes` (a multiple of 16) of the weights the
  /// next kernel reads, loaded into the cache by blocks left idle.
  const void* next{nullptr};
  std::size_t next_bytes{0};
  /// Optional: MoeEpilogue's operands. With `moe_out`, the launch first runs
  /// MoeEpilogueKernel (at most 16 slots) into `moe_block_out`, which must be
  /// `block_out`, and the combine waits for it.
  const float* moe_out{nullptr};  ///< F32 slot rows [t][k][hidden]
  float* moe_block_out{nullptr};
  const float* moe_weights{nullptr};
  const float* moe_shared{nullptr};
  const float* moe_gate{nullptr};  ///< per token, at moe_gate_stride
  std::uint32_t moe_gate_stride{0};
  std::uint32_t moe_k{0};
  /// Optional: the steering term of block_out's write, applied to the row as
  /// the combine reads it (a null direction leaves it unsteered).
  ::gufo::hip::SteeringTerm steer{};
  /// Format of `down` and `up`, and their escaped blocks (kC12). kC12 writes
  /// neither `xn_q8` nor `lo_q8`.
  HcMixWeights weights{HcMixWeights::kQ8_0};
  const void* down_side{nullptr};
  const void* up_side{nullptr};
  /// Optional: says when the launch starts and when it is over.
  StepMark mark{};
};
/// Device bytes of HcMixQ8Fused's counters and intermediates. Allocate them
/// zeroed once; every launch leaves its counters zero again, so captured
/// graphs replay it. Launches sharing one state must be stream-ordered.

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_KERNELS_HC_MIX_HPP_
