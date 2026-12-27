#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor_internal.hpp"

namespace gufo::models::qwen4exp::rocm {

bool Executor::Nvfp4Experts(const DeviceLayer& l, const float* x,
                            std::uint32_t n_tokens, bool wide,
                            std::string* error_msg) const {
  const Config& c = config();
  const auto used = c.num_experts_used;
  const auto slots = n_tokens * used;
  if (!wide) {
    const auto& g = l.ffn_gate_exps;
    const auto& u = l.ffn_up_exps;
    const auto& d = l.ffn_down_exps;
    // up_e has 512 floats per slot. Each temporary Q8_1 row needs
    // 2304 bytes per token (gate/up) or 576 bytes per slot (down).
    if (qwen4exp_nv_short(g.data, u.data, g.expert_scale, u.expert_scale, x,
                          ReadyQ8(x, n_tokens, c.hidden_size), s_.ids,
                          s_.gate_e, s_.up_e, slots, g.experts, stream_) ||
        qwen4exp_nv_short(d.data, nullptr, d.expert_scale, nullptr, s_.gate_e,
                          nullptr, s_.ids, s_.down_e, s_.up_e, slots, d.experts,
                          stream_)) {
      AssignError(error_msg, "NVFP4 short projection failed");
      return false;
    }
  } else {
    RoutedCompact(s_.ids, s_.expert_counts, s_.routed_bounds, s_.routed_cursors,
                  s_.rows_token, s_.rows_slot, n_tokens, used, c.num_experts,
                  stream_);
    PrepareHalfInput(x, n_tokens, c.hidden_size);
    const bool compact =
        RoutedCompactRows(slots, c.num_experts) <= 2ull * slots;
    expert_stride_ = n_tokens >= 512 ? PaddedExpertStride() : c.hidden_size;
    const auto& g = l.ffn_gate_exps;
    const auto& u = l.ffn_up_exps;
    const auto& d = l.ffn_down_exps;
    if (!NvPrefill(
            g.data, u.data, d.data, g.expert_scale, u.expert_scale,
            d.expert_scale, static_cast<const __half*>(s_.x_half),
            s_.routed_tiles, routed_wide_tiles_, s_.routed_bounds,
            s_.rows_token, s_.rows_slot, reinterpret_cast<__half*>(s_.gate_e),
            reinterpret_cast<__half*>(s_.up_e),
            reinterpret_cast<__half*>(s_.down_e), slots,
            HalfStride(c.hidden_size), expert_stride_, compact, stream_)) {
      AssignError(error_msg, "NVFP4 WMMA prefill failed");
      return false;
    }
  }
  return true;
}

}  // namespace gufo::models::qwen4exp::rocm
