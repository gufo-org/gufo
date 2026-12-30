#include <cstddef>
#include <cstdint>
#include <string>

#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor_internal.hpp"

namespace gufo::models::qwen4exp::rocm {

// Executor's shared expert: the one every token uses beside its routed ones.

bool Executor::HasSharedInputLora(const DeviceLayer& l) const noexcept {
  return LoraAt(l, kLoraSharedGate) || LoraAt(l, kLoraSharedUp);
}

bool Executor::SharedExpertOverlaps(const DeviceLayer& l,
                                    std::uint32_t n_tokens) const {
  if (l.shexp_gate.type == GgmlType::kQ8_0 &&
      l.shexp_up.type == GgmlType::kQ8_0 &&
      l.shexp_down.type == GgmlType::kQ8_0)
    return true;
  // Decode rows of 12.25-bit copies take SmallGemmC12 (or its SmallGemm
  // fallback) on stream_, never a BLAS handle, and no adapter.
  if (l.shexp_gate.c12 == nullptr || l.shexp_up.c12 == nullptr ||
      l.shexp_down.c12 == nullptr || LoraAt(l, kLoraSharedDown) ||
      HasSharedInputLora(l))
    return false;
  if (!MatrixRows(n_tokens))
    return true;
  // Wide rows take the F16 route (DenseF16Gemm, SwigluHalf) on stream_ in
  // one piece, reading the F16 rows DefaultMoeFfn leaves in s_.x_half
  // before the fork, so neither stream writes them while the other reads.
  return n_tokens <= scratch_rows_ && n_tokens <= options_.max_batch &&
         DenseF16Route(l.shexp_gate, n_tokens) &&
         DenseF16Route(l.shexp_up, n_tokens) &&
         DenseF16Route(l.shexp_down, n_tokens);
}

bool Executor::SharedExpertRows(const DeviceLayer& l, const float* x,
                                std::uint32_t n_tokens,
                                std::string* error_msg) const {
  shexp_half_ready_ = false;
  // The tiled Q8 SwiGLU keeps no rows an adapted down projection can read.
  const auto lora = LoraAt(l, kLoraSharedDown);
  // Decode rows of a 12.25-bit 512-wide down projection form SwiGLU as they
  // read their input. Adapted shared experts materialize the activation.
  const bool fused_swiglu =
      !lora && !HasSharedInputLora(l) && !MatrixRows(n_tokens) &&
      l.shexp_down.c12 != nullptr && l.shexp_down.cols == kC12NarrowK &&
      l.shexp_gate.f16_projection && l.shexp_up.f16_projection &&
      l.shexp_up.rows == kC12NarrowK;
  // Not on the side stream: that launch may not run beside the routed one.
  if (n_tokens == 1 && stream_ != side_stream_ && !lora &&
      !HasSharedInputLora(l) && StoredQ8(l.shexp_gate) &&
      StoredQ8(l.shexp_up) && StoredQ8(l.shexp_down) &&
      l.shexp_up.rows == l.shexp_gate.rows &&
      l.shexp_up.cols == l.shexp_gate.cols &&
      l.shexp_down.cols == l.shexp_up.rows &&
      l.shexp_down.rows == l.shexp_up.cols &&
      qwen4exp_mmq_shared_one_launch(static_cast<int>(l.shexp_up.rows),
                                     static_cast<int>(l.shexp_up.cols))) {
    Q8Input xq;
    if (!Quantize(x, 1, l.shexp_up.cols, &xq, error_msg))
      return false;
    if (qwen4exp_mmq_shared_expert_vec(
            l.shexp_gate.data, l.shexp_up.data, l.shexp_down.data, xq.data,
            s_.shexp_up, s_.shexp_out, static_cast<int>(l.shexp_up.rows),
            static_cast<int>(l.shexp_up.cols),
            static_cast<std::uint32_t*>(moe_down_q8_state_), stream_) != 0) {
      AssignError(error_msg, "shared expert launch failed");
      return false;
    }
    return ClearPeerSharedExpert(l, s_.shexp_out, n_tokens, error_msg);
  }
  if (!GatedDense(l, x, s_.shexp_up, n_tokens,
                  lora && !DenseF16Route(l.shexp_down, n_tokens)
                      ? nullptr
                      : &l.shexp_down,
                  error_msg, fused_swiglu)) {
    return false;
  }
  if (fused_swiglu) {
    if (SmallGemmC12Swiglu({l.shexp_down.c12, l.shexp_down.c12_side},
                           s_.shexp_up, s_.shexp_gate, s_.shexp_out, n_tokens,
                           l.shexp_down.rows, stream_))
      return true;
    Swiglu(s_.shexp_up, s_.shexp_gate,
           static_cast<std::size_t>(n_tokens) * l.shexp_up.rows, stream_);
  }
  if (shexp_half_ready_) {
    shexp_half_ready_ = false;
    if (!DenseF16Gemm(WeightsOf(l.shexp_down), DenseRowsOf(l.shexp_down),
                      s_.shexp_half, s_.shexp_out, n_tokens, l.shexp_down.rows,
                      l.shexp_down.cols, stream_)) {
      AssignError(error_msg, "shared expert F16 GEMM failed");
      return false;
    }
    if (lora) {
      pass_lora_->AddFp16(*lora, s_.shexp_half, s_.shexp_out, n_tokens,
                          LoraRegime(n_tokens), stream_);
      ++lora_half_adds_;
    }
    return ClearPeerSharedExpert(l, s_.shexp_out, n_tokens, error_msg);
  }
  if (!Dense(l.shexp_down, s_.shexp_up, s_.shexp_out, n_tokens, error_msg))
    return false;
  if (lora)
    AddLoraRows(*lora, s_.shexp_up, s_.shexp_out, n_tokens,
                LoraRegime(n_tokens));
  return ClearPeerSharedExpert(l, s_.shexp_out, n_tokens, error_msg);
}

bool Executor::ClearPeerSharedExpert(const DeviceLayer& l, float* out,
                                     std::uint32_t rows,
                                     std::string* error_msg) const {
  // Rank 1 still runs the whole shared expert: its projections refresh the
  // activation staging the next projections reuse, which must stay in step
  // with rank 0's.
  if (model_->tp_rank() == 0 || l.shexp_split || &l == &model_->mtp())
    return true;
  return Check(
      hipMemsetAsync(out, 0,
                     std::size_t{rows} * config().hidden_size * sizeof(float),
                     stream_),
      "peer shared expert clear", error_msg);
}

}  // namespace gufo::models::qwen4exp::rocm
