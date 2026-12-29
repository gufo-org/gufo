#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_KERNELS_QWEN4EXP_OPS_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_KERNELS_QWEN4EXP_OPS_HPP_

// The qwen4exp per-launch operator table. Each entry is a host-side launch
// wrapper; the executor calls it through the table, so a model can keep the
// family default (qwen4exp_default_ops.hip.hpp, instantiated at the model's
// Geometry) or replace one entry with a kernel tuned for its own shape:
//
//   const Qwen4expOps& Ops() noexcept {
//     static constexpr Qwen4expOps kOps = [] {
//       auto ops = DefaultOps<kFlashNextGeometry>();
//       ops.hc_mix_q8_fused = &MyHcMixQ8Fused;  // this model only
//       return ops;
//     }();
//     return kOps;
//   }
//
// The table changes which kernel a launch runs, never when it runs: pass
// structure, fusion decisions and graph capture stay in the executor. An
// entry costs one indirect host call per launch.

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/families/qwen/qwen4exp_kernels/hc_mix.hpp"

namespace gufo::models::qwen4exp::rocm {

struct Qwen4expOps {
  /// HcMixQ8Fused (hc_mix_fused.hip.hpp): false, with nothing launched, for
  /// operands it does not take. An override applies `mix.steer` (with optional
  /// per-token `steer_scales`, zero leaving a row unsteered) or returns false
  /// for a steered mix.
  bool (*hc_mix_q8_fused)(void* state, const HcFusedMix& mix,
                          std::uint32_t n_tokens, hipStream_t stream,
                          const float* steer_scales);
  /// Device bytes of hc_mix_q8_fused's state, allocated zeroed once.
  std::size_t (*hc_mix_q8_fused_state_bytes)();
};

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_KERNELS_QWEN4EXP_OPS_HPP_
