#if defined(ENGINE_ENABLE_HIP)
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <gufo/ext/experimental/hip_utils.hpp>
#include <span>
#include <stdexcept>
#include <vector>

#include "src/families/qwen/hip_common/attention_policy.hpp"
#include "src/families/qwen/hip_common/gemm_route.hpp"
#include "src/families/qwen/kernels/ops.hpp"
#include "src/models/qwen/hip/executor.hpp"

namespace gufo::hip {

void QwenGpuExecutor::ForwardSharedPrefixSuffixBatch(
    std::uint32_t pin_len,
    std::span<const std::span<const tokenization::TokenId>> suffixes,
    std::span<const void* const> subset_weights, core::GgmlType weight_type,
    std::span<const std::span<float>> out_logits) {
  CheckReset();
  if (lora_) {
    throw std::invalid_argument(
        "ForwardSharedPrefixSuffixBatch does not support adapted executors");
  }
  // ForwardSharedPrefixSuffixBatch uses the standard BF16/quant prefill route
  // (qualified for dense Qwen3.5 4B models) and does not implement Qwen27B's
  // FP16 prefill path.
  if (weights_.config.hidden_size == 5120 &&
      weights_.config.intermediate_size == 17408 &&
      weights_.config.num_layers == 64 &&
      weights_.config.AttentionSize() == 6144 &&
      weights_.config.ssm_inner_size == 6144) {
    throw std::invalid_argument(
        "ForwardSharedPrefixSuffixBatch does not support Qwen27B FP16 prefill");
  }
  const std::size_t seq_count = suffixes.size();
  if (pin_len == 0 || seq_count < 2 || seq_count != subset_weights.size() ||
      seq_count != out_logits.size()) {
    throw std::invalid_argument(
        "invalid ForwardSharedPrefixSuffixBatch arguments");
  }

  const auto& config = weights_.config;
  const std::size_t hidden_size = config.hidden_size;
  const std::size_t intermediate_size = config.intermediate_size;
  const std::size_t vocab_size = config.vocab_size;
  const std::size_t attention_size = config.AttentionSize();
  const std::size_t kv_size =
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
  const std::size_t q_projection_size = 2 * attention_size;
  const std::size_t ssm_qkv_size = config.SsmQkvSize();
  const std::size_t ssm_inner_size = config.ssm_inner_size;
  const std::size_t time_step_rank = config.ssm_time_step_rank;
  constexpr float eps = 1e-6F;

  std::vector<std::size_t> offsets(seq_count, 0);
  std::vector<std::size_t> lengths(seq_count, 0);
  std::size_t total_rows = 0;
  std::size_t max_suffix_len = 0;
  for (std::size_t s = 0; s < seq_count; ++s) {
    if (suffixes[s].empty() || subset_weights[s] == nullptr ||
        out_logits[s].empty() || out_logits[s].size() > vocab_size) {
      throw std::invalid_argument(
          "invalid sequence entry in ForwardSharedPrefixSuffixBatch");
    }
    offsets[s] = total_rows;
    lengths[s] = suffixes[s].size();
    total_rows += lengths[s];
    max_suffix_len = std::max(max_suffix_len, lengths[s]);
  }
  if (total_rows > arena_.GetMaxBatch()) {
    throw std::length_error(
        "shared-prefix suffix batch exceeds the GPU batch length");
  }
  if (static_cast<std::size_t>(pin_len) + max_suffix_len >
      arena_.GetMaxContext()) {
    throw std::length_error(
        "shared-prefix suffix batch exceeds the GPU context length");
  }

  std::vector<std::uint32_t> host_tokens;
  host_tokens.reserve(total_rows);
  for (const auto& suffix : suffixes) {
    host_tokens.insert(host_tokens.end(), suffix.begin(), suffix.end());
  }

  arena_.EnsureKvRows(pin_len + static_cast<std::uint32_t>(max_suffix_len));
  RestoreState();
  struct RestoreStateGuard {
    QwenGpuExecutor* executor;
    explicit RestoreStateGuard(QwenGpuExecutor* exec) noexcept
        : executor(exec) {}
    ~RestoreStateGuard() {
      if (executor != nullptr) {
        try {
          (void)hipStreamSynchronize(executor->arena_.stream);
          executor->RestoreState();
        } catch (...) {
        }
      }
    }
    RestoreStateGuard(const RestoreStateGuard&) = delete;
    RestoreStateGuard& operator=(const RestoreStateGuard&) = delete;
  } restore_guard{this};
  const auto recurrent_state = arena_.BeginRecurrentWrite();
  if (!recurrent_state.Diverges()) {
    throw std::logic_error(
        "ForwardSharedPrefixSuffixBatch requires a pinned SaveState");
  }

  auto scratch = arena_.GetScratchView(total_rows);
  const auto attention_workspace =
      arena_.GetScratchView(arena_.GetMaxBatch()).ffn;

  HIP_CHECK(hipMemcpyAsync(scratch.decode.prompt_tokens.data(),
                           host_tokens.data(),
                           total_rows * sizeof(std::uint32_t),
                           hipMemcpyHostToDevice, arena_.stream));

  LaunchBatchedEmbeddingLookup(
      weights_.token_embd.data, weights_.token_embd.type,
      scratch.decode.prompt_tokens.data(), scratch.decode.hidden.data(),
      total_rows, hidden_size, arena_.stream);

  const auto reads_q8_act = [&](const models::QwenTensorRef& w) {
    return w.type == core::GgmlType::kQ8_0 || detail::IsNativeWmmaQuant(w.type);
  };

  const auto gemm_weight = [&](const models::QwenTensorRef& w,
                               const void* bf16_input, const float* fp32_input,
                               float* output, std::size_t m, std::size_t k,
                               const void* q8_act = nullptr) {
    const auto resolution = models::qwen::ResolveQwenGemmRoute(
        {.type = w.type,
         .batch_size = total_rows,
         .m = m,
         .k = k,
         .mode = models::qwen::QwenGemmMode::kHipPrefill});
    if (!resolution.accepted()) {
      std::abort();
    }
    switch (resolution.route) {
      case models::qwen::QwenGemmRoute::kHipPrefillBf16Fp32:
        LaunchExactBf16GEMMFp32SmallBatch(w.data, fp32_input, output,
                                          total_rows, m, k, arena_.stream);
        return;
      case models::qwen::QwenGemmRoute::kHipPrefillF32Blas:
        LaunchHipblasGEMM(arena_.hipblas_handle, w.data, false, fp32_input,
                          output, total_rows, m, k, arena_.d_scratch_bf16,
                          arena_.stream);
        return;
      case models::qwen::QwenGemmRoute::kHipPrefillQuantDirect: {
        if (w.type == core::GgmlType::kQ8_0 ||
            detail::IsNativeWmmaQuant(w.type)) {
          if (q8_act != nullptr) {
            LaunchBatchedQuantGEMMPreQuantized(w.type, w.data, q8_act, output,
                                               total_rows, m, k, arena_.stream);
          } else {
            LaunchBatchedQuantGEMM(w.type, w.data, bf16_input, output,
                                   total_rows, m, k, arena_.stream);
          }
        } else if (total_rows > 1) {
          LaunchDequantizeToBf16(w.type, w.data, arena_.d_weights_bf16, m * k,
                                 arena_.stream);
          if (arena_.hipblaslt_gemm != nullptr && m >= 1024 && k >= 1024 &&
              arena_.hipblaslt_gemm->RunBf16(arena_.d_weights_bf16, bf16_input,
                                             output, total_rows, m, k,
                                             arena_.stream)) {
            // hipBLASLt executed successfully
          } else {
            LaunchHipblasGEMMBF16(arena_.hipblas_handle, arena_.d_weights_bf16,
                                  bf16_input, output, total_rows, m, k,
                                  arena_.stream);
          }
        } else {
          LaunchBatchedQuantGEMM(w.type, w.data, bf16_input, output, total_rows,
                                 m, k, arena_.stream);
        }
        return;
      }
      default:
        std::abort();
    }
  };

  for (std::uint32_t l = 0; l < config.num_layers; ++l) {
    PrefillLayerCheckpoint(l);
    const auto& layer = weights_.layers[l];
    const auto route_resolution = ResolveQwenLayerRouteWithReasons(
        policy_, QwenExecutionMode::kPrefill, layer.is_full_attention);
    const auto& route_plan = route_resolution.plan;

    const bool norm_feeds_q8_only =
        IsFusedRMSNormQuantizeQ8_1Supported(hidden_size) &&
        (layer.is_full_attention
             ? (reads_q8_act(layer.attn_q) && reads_q8_act(layer.attn_k) &&
                reads_q8_act(layer.attn_v))
             : (reads_q8_act(layer.attn_qkv) && reads_q8_act(layer.attn_gate) &&
                reads_q8_act(layer.ssm_alpha) && reads_q8_act(layer.ssm_beta)));
    const bool ffn_feeds_q8_only =
        IsFusedRMSNormQuantizeQ8_1Supported(hidden_size) &&
        reads_q8_act(layer.ffn_gate) && reads_q8_act(layer.ffn_up);

    if (norm_feeds_q8_only) {
      LaunchBatchedFusedRMSNormQuantizeQ8_1(
          arena_.d_hidden, /*residual=*/nullptr,
          static_cast<const float*>(layer.attn_norm.data), /*sum_out=*/nullptr,
          arena_.d_scratch_q8_act, total_rows, hidden_size, eps, arena_.stream);
    } else {
      LaunchBatchedRMSNorm(arena_.d_hidden,
                           static_cast<const float*>(layer.attn_norm.data),
                           arena_.d_normed, arena_.d_scratch_bf16, total_rows,
                           hidden_size, eps, arena_.stream);
    }

    if (layer.is_full_attention) {
      if (!norm_feeds_q8_only &&
          (reads_q8_act(layer.attn_q) || reads_q8_act(layer.attn_k) ||
           reads_q8_act(layer.attn_v))) {
        LaunchQuantizeActivationQ8_1(arena_.d_scratch_bf16,
                                     arena_.d_scratch_q8_act, total_rows,
                                     hidden_size, arena_.stream);
      }
      gemm_weight(layer.attn_q, arena_.d_scratch_bf16, arena_.d_normed,
                  arena_.d_ssm_qkv, q_projection_size, hidden_size,
                  arena_.d_scratch_q8_act);
      gemm_weight(layer.attn_k, arena_.d_scratch_bf16, arena_.d_normed,
                  arena_.d_k, kv_size, hidden_size, arena_.d_scratch_q8_act);
      gemm_weight(layer.attn_v, arena_.d_scratch_bf16, arena_.d_normed,
                  arena_.d_v, kv_size, hidden_size, arena_.d_scratch_q8_act);

      LaunchBatchedUnpackQG(arena_.d_ssm_qkv, arena_.d_q, arena_.d_ssm_gate,
                            total_rows, config.num_attention_heads,
                            config.head_dim, arena_.stream);

      const std::size_t total_k = arena_.GetAttentionKvPlaneElements();
      const std::uint32_t attn_layer_idx = l / config.full_attention_interval;
      const bool fused_qknorm_rope_kv =
          route_plan.fuse_qk_norm_rope_kv &&
          detail::IsFusedQkNormSupported(config.head_dim);

      // Each sequence overwrites only [pin_len, pin_len + len_s) and reads
      // [0, pin_len + len_s) sequentially on arena_.stream, leaving [0,
      // pin_len) untouched for subsequent sequences.
      for (std::size_t s = 0; s < seq_count; ++s) {
        const std::size_t off = offsets[s];
        const std::size_t len = lengths[s];
        float* q_s = arena_.d_q + off * attention_size;
        float* k_s = arena_.d_k + off * kv_size;
        float* v_s = arena_.d_v + off * kv_size;
        const float* gate_s = arena_.d_ssm_gate + off * attention_size;
        float* out_s = arena_.d_ssm_out + off * attention_size;

        if (fused_qknorm_rope_kv) {
          LaunchBatchedFusedQKNormRoPEKvWrite(
              q_s, k_s, v_s, static_cast<const float*>(layer.attn_q_norm.data),
              static_cast<const float*>(layer.attn_k_norm.data), q_s, k_s,
              arena_.d_kv_cache, OffsetIfPresent(arena_.d_kv_cache, total_k),
              arena_.d_attention_kv_f16,
              OffsetIfPresent(
                  static_cast<std::uint16_t*>(arena_.d_attention_kv_f16),
                  total_k),
              attn_layer_idx, pin_len, len, arena_.GetMaxContext(),
              config.num_attention_heads, config.num_key_value_heads,
              config.head_dim, config.rotary_dim, config.rope_theta, eps,
              arena_.stream, vision_input_.rope());
        } else {
          if (!layer.attn_q_norm.empty()) {
            LaunchBatchedPerHeadRMSNorm(
                q_s, static_cast<const float*>(layer.attn_q_norm.data), q_s,
                len, config.num_attention_heads, config.head_dim, eps,
                arena_.stream);
          }
          if (!layer.attn_k_norm.empty()) {
            LaunchBatchedPerHeadRMSNorm(
                k_s, static_cast<const float*>(layer.attn_k_norm.data), k_s,
                len, config.num_key_value_heads, config.head_dim, eps,
                arena_.stream);
          }
          LaunchBatchedRoPE(q_s, k_s, len, config.num_attention_heads,
                            config.num_key_value_heads, config.head_dim,
                            config.rotary_dim, pin_len, config.rope_theta,
                            arena_.stream, vision_input_.rope());
        }

        const bool kv_already_written = fused_qknorm_rope_kv;
        const bool wmma_attention = LaunchQwenWmmaAttention(
            q_s, k_s, v_s, gate_s, arena_.d_kv_cache,
            OffsetIfPresent(arena_.d_kv_cache, total_k),
            arena_.d_attention_kv_f16,
            OffsetIfPresent(
                static_cast<std::uint16_t*>(arena_.d_attention_kv_f16),
                total_k),
            out_s, attn_layer_idx, pin_len, len, arena_.GetMaxContext(),
            config.num_attention_heads, config.num_key_value_heads,
            config.head_dim, arena_.stream, /*lse_out=*/nullptr,
            /*key_begin=*/0, /*skip_kv_write=*/kv_already_written,
            attention_workspace.gate, attention_workspace.up,
            /*first_query=*/0);
        if (!wmma_attention) {
          const std::size_t visible_context =
              static_cast<std::size_t>(pin_len) + len;
          detail::DispatchPrefillAttention(
              visible_context,
              [&] {
                return LaunchBatchedAttentionTile(
                    q_s, k_s, v_s, gate_s, arena_.d_kv_cache,
                    OffsetIfPresent(arena_.d_kv_cache, total_k),
                    arena_.d_attention_kv_f16,
                    OffsetIfPresent(
                        static_cast<std::uint16_t*>(arena_.d_attention_kv_f16),
                        total_k),
                    out_s, attn_layer_idx, pin_len, len, arena_.GetMaxContext(),
                    config.num_attention_heads, config.num_key_value_heads,
                    config.head_dim, arena_.stream);
              },
              [&] {
                LaunchBatchedAttention(
                    q_s, k_s, v_s, gate_s, arena_.d_kv_cache,
                    OffsetIfPresent(arena_.d_kv_cache, total_k),
                    arena_.d_attention_kv_f16,
                    OffsetIfPresent(
                        static_cast<std::uint16_t*>(arena_.d_attention_kv_f16),
                        total_k),
                    out_s, attn_layer_idx, pin_len, len, arena_.GetMaxContext(),
                    config.num_attention_heads, config.num_key_value_heads,
                    config.head_dim, arena_.stream, fused_qknorm_rope_kv);
              });
        }
      }

      if (reads_q8_act(layer.attn_output)) {
        LaunchQuantizeActivationQ8_1FromFp32(
            arena_.d_ssm_out, arena_.d_scratch_q8_act, total_rows,
            attention_size, arena_.stream);
      } else {
        LaunchFloatToBfloat16(arena_.d_ssm_out, arena_.d_scratch_bf16,
                              total_rows * attention_size, arena_.stream);
        LaunchQuantizeActivationQ8_1(arena_.d_scratch_bf16,
                                     arena_.d_scratch_q8_act, total_rows,
                                     attention_size, arena_.stream);
      }
      gemm_weight(layer.attn_output, arena_.d_scratch_bf16, arena_.d_ssm_out,
                  arena_.d_attn_out, hidden_size, attention_size,
                  arena_.d_scratch_q8_act);
    } else {
      if (!norm_feeds_q8_only) {
        LaunchQuantizeActivationQ8_1(arena_.d_scratch_bf16,
                                     arena_.d_scratch_q8_act, total_rows,
                                     hidden_size, arena_.stream);
      }
      gemm_weight(layer.attn_qkv, arena_.d_scratch_bf16, arena_.d_normed,
                  arena_.d_ssm_qkv, ssm_qkv_size, hidden_size,
                  arena_.d_scratch_q8_act);
      gemm_weight(layer.attn_gate, arena_.d_scratch_bf16, arena_.d_normed,
                  arena_.d_ssm_gate, ssm_inner_size, hidden_size,
                  arena_.d_scratch_q8_act);
      gemm_weight(layer.ssm_alpha, arena_.d_scratch_bf16, arena_.d_normed,
                  arena_.d_alpha_buf, time_step_rank, hidden_size,
                  arena_.d_scratch_q8_act);
      gemm_weight(layer.ssm_beta, arena_.d_scratch_bf16, arena_.d_normed,
                  arena_.d_beta_buf, time_step_rank, hidden_size,
                  arena_.d_scratch_q8_act);

      const bool ssm_row_split = detail::ShouldUseSsmRowSplitRecurrence(
          IsDeltaNetRowSplitSupported(config.ssm_state_size,
                                      config.SsmValueSize()),
          arena_.d_ssm_kq_scales != nullptr &&
              arena_.d_ssm_alpha_beta != nullptr);

      // Each sequence reads the pinned `recurrent_state.*_in` and writes the
      // scratch `*_out`, never mutating the pinned prefix state. Write FP32
      // contiguously into d_ssm_out and quantize once after the loop because
      // Q8_1 tiles are 16-row padded.
      for (std::size_t s = 0; s < seq_count; ++s) {
        const std::size_t off = offsets[s];
        const std::size_t len = lengths[s];
        const float* qkv_s = arena_.d_ssm_qkv + off * ssm_qkv_size;
        const float* alpha_s = arena_.d_alpha_buf + off * time_step_rank;
        const float* beta_s = arena_.d_beta_buf + off * time_step_rank;
        const float* gate_s = arena_.d_ssm_gate + off * ssm_inner_size;
        float* out_s = arena_.d_ssm_out + off * ssm_inner_size;

        if (ssm_row_split) {
          LaunchBatchedSSMConvRecurrenceRowSplit(
              qkv_s, static_cast<const float*>(layer.ssm_conv1d.data),
              recurrent_state, arena_.d_conv_out, alpha_s, beta_s,
              static_cast<const float*>(layer.ssm_a.data),
              static_cast<const float*>(layer.ssm_dt.data),
              static_cast<const float*>(layer.ssm_norm.data), gate_s, out_s,
              /*q8_out=*/nullptr, arena_.d_ssm_kq_scales,
              arena_.d_ssm_alpha_beta, config.SsmLayerIndex(l), len,
              ssm_qkv_size, config.ssm_group_count, config.ssm_time_step_rank,
              config.ssm_state_size, config.SsmValueSize(), arena_.stream,
              arena_.GetRecurrentStateStorage(), /*fp16_out=*/nullptr);
        } else {
          LaunchBatchedSSMConvRecurrence(
              qkv_s, static_cast<const float*>(layer.ssm_conv1d.data),
              recurrent_state, arena_.d_conv_out, alpha_s, beta_s,
              static_cast<const float*>(layer.ssm_a.data),
              static_cast<const float*>(layer.ssm_dt.data),
              static_cast<const float*>(layer.ssm_norm.data), gate_s, out_s,
              config.SsmLayerIndex(l), len, ssm_qkv_size,
              config.ssm_group_count, config.ssm_time_step_rank,
              config.ssm_state_size, config.SsmValueSize(), arena_.stream,
              arena_.GetRecurrentStateStorage());
        }
      }

      if (reads_q8_act(layer.ssm_out)) {
        LaunchQuantizeActivationQ8_1FromFp32(
            arena_.d_ssm_out, arena_.d_scratch_q8_act, total_rows,
            ssm_inner_size, arena_.stream);
      } else {
        LaunchFloatToBfloat16(arena_.d_ssm_out, arena_.d_scratch_bf16,
                              total_rows * ssm_inner_size, arena_.stream);
        LaunchQuantizeActivationQ8_1(arena_.d_scratch_bf16,
                                     arena_.d_scratch_q8_act, total_rows,
                                     ssm_inner_size, arena_.stream);
      }
      gemm_weight(layer.ssm_out, arena_.d_scratch_bf16, arena_.d_ssm_out,
                  arena_.d_attn_out, hidden_size, ssm_inner_size,
                  arena_.d_scratch_q8_act);
    }

    if (ffn_feeds_q8_only) {
      LaunchBatchedFusedRMSNormQuantizeQ8_1(
          arena_.d_hidden, arena_.d_attn_out,
          static_cast<const float*>(layer.ffn_norm.data), arena_.d_hidden,
          arena_.d_scratch_q8_act, total_rows, hidden_size, eps, arena_.stream);
    } else {
      LaunchBatchedResidualAdd(arena_.d_hidden, arena_.d_attn_out,
                               arena_.d_hidden, total_rows, hidden_size,
                               arena_.stream);
      LaunchBatchedRMSNorm(arena_.d_hidden,
                           static_cast<const float*>(layer.ffn_norm.data),
                           arena_.d_normed, arena_.d_scratch_bf16, total_rows,
                           hidden_size, eps, arena_.stream);
      LaunchQuantizeActivationQ8_1(arena_.d_scratch_bf16,
                                   arena_.d_scratch_q8_act, total_rows,
                                   hidden_size, arena_.stream);
    }

    const void* ffn_down_q8_act = arena_.d_scratch_q8_act;
    const void* ffn_down_input = arena_.d_scratch_bf16;
    const bool fused_dual_swiglu =
        reads_q8_act(layer.ffn_gate) && reads_q8_act(layer.ffn_up) &&
        layer.ffn_gate.type == layer.ffn_up.type &&
        reads_q8_act(layer.ffn_down) &&
        IsFusedSwiGluGemmEpilogueSupported(
            layer.ffn_gate.type, total_rows, intermediate_size,
            total_rows * intermediate_size * sizeof(float));
    if (fused_dual_swiglu) {
      LaunchBatchedDualQuantGEMMSwiGLUQuantizeQ8_1(
          layer.ffn_gate.type, layer.ffn_gate.data, layer.ffn_up.data,
          arena_.d_scratch_q8_act, arena_.d_ffn_gate, arena_.d_ffn_up,
          total_rows, intermediate_size, hidden_size, arena_.stream);
      ffn_down_q8_act = arena_.d_ffn_up;
    } else if (reads_q8_act(layer.ffn_gate) && reads_q8_act(layer.ffn_up) &&
               layer.ffn_gate.type == layer.ffn_up.type) {
      LaunchBatchedDualQuantGEMMPreQuantized(
          layer.ffn_gate.type, layer.ffn_gate.data, layer.ffn_up.data,
          arena_.d_scratch_q8_act, arena_.d_ffn_gate, arena_.d_ffn_up,
          total_rows, intermediate_size, hidden_size, arena_.stream);
    } else {
      gemm_weight(layer.ffn_gate, arena_.d_scratch_bf16, arena_.d_normed,
                  arena_.d_ffn_gate, intermediate_size, hidden_size,
                  arena_.d_scratch_q8_act);
      gemm_weight(layer.ffn_up, arena_.d_scratch_bf16, arena_.d_normed,
                  arena_.d_ffn_up, intermediate_size, hidden_size,
                  arena_.d_scratch_q8_act);
    }

    if (fused_dual_swiglu) {
      // Epilogue already emitted quantized activation.
    } else if (reads_q8_act(layer.ffn_down)) {
      LaunchBatchedFusedSwiGLUQuantizeQ8_1(arena_.d_ffn_gate, arena_.d_ffn_up,
                                           arena_.d_scratch_q8_act, total_rows,
                                           intermediate_size, arena_.stream);
    } else {
      LaunchBatchedSwiGLUActivation(
          arena_.d_ffn_gate, arena_.d_ffn_up, arena_.d_ffn_act,
          arena_.d_scratch_bf16, total_rows * intermediate_size, arena_.stream);
      LaunchQuantizeActivationQ8_1(arena_.d_scratch_bf16,
                                   arena_.d_scratch_q8_act, total_rows,
                                   intermediate_size, arena_.stream);
    }

    gemm_weight(layer.ffn_down, ffn_down_input, arena_.d_ffn_act,
                arena_.d_ffn_out, hidden_size, intermediate_size,
                ffn_down_q8_act);
    LaunchBatchedResidualAdd(arena_.d_hidden, arena_.d_ffn_out, arena_.d_hidden,
                             total_rows, hidden_size, arena_.stream);
  }

  std::size_t logits_offset = 0;
  for (std::size_t s = 0; s < seq_count; ++s) {
    const std::size_t n = out_logits[s].size();
    if (logits_offset + n > vocab_size) {
      HIP_CHECK(hipStreamSynchronize(arena_.stream));
      logits_offset = 0;
    }
    const std::size_t last_row = offsets[s] + lengths[s] - 1;
    const float* final_hidden = arena_.d_hidden + last_row * hidden_size;
    float* d_logits_s = arena_.d_logits + logits_offset;
    LaunchRMSNorm(final_hidden,
                  static_cast<const float*>(weights_.output_norm.data),
                  arena_.d_normed, hidden_size, eps, arena_.stream);
    LaunchGEMV(subset_weights[s], weight_type, arena_.d_normed, d_logits_s, n,
               hidden_size, arena_.stream);
    HIP_CHECK(hipMemcpyAsync(out_logits[s].data(), d_logits_s,
                             n * sizeof(float), hipMemcpyDeviceToHost,
                             arena_.stream));
    logits_offset += ((n + 15U) / 16U) * 16U;
  }
  HIP_CHECK(hipStreamSynchronize(arena_.stream));
  restore_guard.executor = nullptr;
  RestoreState();
}

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
