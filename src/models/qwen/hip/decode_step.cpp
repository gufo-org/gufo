#if defined(ENGINE_ENABLE_HIP)
#include "src/models/qwen/hip/detail/decode_step.hpp"

#include <gufo/ext/experimental/dispatch_telemetry.hpp>
#include <gufo/ext/experimental/hip_utils.hpp>
#include <utility>

#include "src/families/qwen/hip_common/attention_policy.hpp"
#include "src/families/qwen/kernels/ops.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/modules/modules.hpp"

namespace gufo::hip {

void EmitDecodeRouteTelemetry(const models::QwenModelWeights& weights,
                              const QwenExecutionPolicy& policy) {
  if (!detail::DispatchTelemetryEnabled()) {
    return;
  }
  for (std::uint32_t layer_index = 0; layer_index < weights.config.num_layers;
       ++layer_index) {
    const auto& layer = weights.layers[layer_index];
    const auto resolution = ResolveQwenLayerRouteWithReasons(
        policy, QwenExecutionMode::kDecode, layer.is_full_attention);
    detail::EmitQwenRouteResolution(
        "decode", layer_index, layer.is_full_attention ? "attention" : "ssm",
        resolution.plan.Fingerprint(),
        static_cast<std::uint32_t>(resolution.rejected));
  }
}

// Adds the residual plane's projection of `x` to `y` (Mixture of Quants).
void AddResidualProjection(const models::QwenTensorRef& residual,
                           const float* x, float* y, std::size_t rows,
                           std::size_t cols, float* scratch,
                           hipStream_t stream) {
  if (residual.empty())
    return;
  LaunchGEMV(residual.data, residual.type, x, scratch, rows, cols, stream);
  LaunchResidualAdd(y, scratch, y, rows, stream);
}

template<bool Adapted>
void ExecuteDecodeStepImpl(QwenGpuArena& arena,
                           const models::QwenModelWeights& weights,
                           const QwenExecutionPolicy& policy,
                           tokenization::TokenId token_id, std::uint32_t pos,
                           bool compute_logits,
                           QwenRecurrentStateIo recurrent_state,
                           models::qwen::vision::DeviceInput* image_input,
                           const DeviceLoraPlan* lora,
                           const QwenResidualPlane* residual) {
  const auto* rope = image_input != nullptr ? image_input->rope() : nullptr;
  (void)token_id;
  const auto& config = weights.config;
  const std::size_t hidden_size = config.hidden_size;
  const std::size_t vocab_size = config.vocab_size;
  const std::size_t attention_size = config.AttentionSize();
  const std::size_t kv_size =
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
  const std::size_t q_projection_size = 2 * attention_size;
  const std::size_t ssm_qkv_size = config.SsmQkvSize();
  const std::size_t ssm_inner_size = config.ssm_inner_size;
  const std::size_t time_step_rank = config.ssm_time_step_rank;
  auto scratch = arena.GetScratchView();
  auto& decode_scratch = scratch.decode;
  auto& attention_scratch = scratch.attention;
  auto& ssm_scratch = scratch.ssm;
  auto& ffn_scratch = scratch.ffn;
  const std::size_t sequence_length = static_cast<std::size_t>(pos) + 1;
  const bool use_split_k_decode = detail::IsSplitKDecodeAttentionSupported(
      sequence_length, config.num_attention_heads, config.num_key_value_heads,
      config.head_dim);

  // GPU parameter buffers
  const std::uint32_t* d_in_token = decode_scratch.prompt_tokens.data();
  const std::uint32_t* d_in_pos = decode_scratch.prompt_tokens.data() + 1;
  auto* d_out_token = decode_scratch.sampled_token.data();

  // 1. Embedding lookup
  LaunchEmbeddingLookup(weights.token_embd.data, weights.token_embd.type,
                        d_in_token, decode_scratch.hidden.data(), hidden_size,
                        arena.stream);
  if (residual != nullptr && !residual->weights->token_embd.empty()) {
    const auto& embd = residual->weights->token_embd;
    LaunchEmbeddingLookup(embd.data, embd.type, d_in_token, residual->scratch,
                          hidden_size, arena.stream);
    LaunchResidualAdd(decode_scratch.hidden.data(), residual->scratch,
                      decode_scratch.hidden.data(), hidden_size, arena.stream);
  }

  if (image_input != nullptr)
    image_input->Inject(decode_scratch.hidden.data(), pos, 1, hidden_size, 1,
                        arena.stream);

  // 2. Layer stack. A steered write folds the norm that reads it into its
  // residual add: the next layer's input norm (or the output norm) is then
  // already in `normed`.
  bool normed_ready = false;
  for (std::uint32_t l = 0; l < config.num_layers; ++l) {
    const auto& layer = weights.layers[l];
    const auto* res = residual ? &residual->weights->layers[l] : nullptr;
    float* const res_scratch = residual ? residual->scratch : nullptr;
    const auto route_plan = ResolveQwenLayerRoute(
        policy, QwenExecutionMode::kDecode, layer.is_full_attention);
    const gufo::models::qwen::HipModuleContext module_ctx(
        static_cast<void*>(arena.stream), l, pos);

    {
      // Pre-RMSNorm, routed through the norm module (HIP backend). Same
      // kernel, same args, same arena slices (d_hidden in, d_normed out);
      // behavior identical to the former inline `LaunchRMSNorm` call.
      const auto norm_view =
          gufo::models::qwen::MakeAttnNormView(layer, config);
      if (!std::exchange(normed_ready, false))
        gufo::models::qwen::NormForward(module_ctx, norm_view,
                                        decode_scratch.hidden,
                                        decode_scratch.normed);
    }

    if (layer.is_full_attention) {
      // Full attention path
      const std::size_t total_k = arena.GetAttentionKvPlaneElements();
      const std::uint32_t attn_layer_idx = l / config.full_attention_interval;

      LaunchFusedQKVProjections(
          layer.attn_q.data, layer.attn_q.type, layer.attn_k.data,
          layer.attn_k.type, layer.attn_v.data, layer.attn_v.type,
          decode_scratch.normed.data(), ssm_scratch.qkv.data(),
          attention_scratch.k.data(), attention_scratch.v.data(),
          q_projection_size, kv_size, hidden_size, arena.stream);
      if (res) {
        const float* x = decode_scratch.normed.data();
        AddResidualProjection(res->attn_q, x, ssm_scratch.qkv.data(),
                              q_projection_size, hidden_size, res_scratch,
                              arena.stream);
        AddResidualProjection(res->attn_k, x, attention_scratch.k.data(),
                              kv_size, hidden_size, res_scratch, arena.stream);
        AddResidualProjection(res->attn_v, x, attention_scratch.v.data(),
                              kv_size, hidden_size, res_scratch, arena.stream);
      }
      if constexpr (Adapted)
        AddInputs(*lora, l, decode_scratch.normed.data(), 1,
                  {{kLoraAttnQ, ssm_scratch.qkv.data()},
                   {kLoraAttnK, attention_scratch.k.data()},
                   {kLoraAttnV, attention_scratch.v.data()}},
                  arena.stream);
      // De-interleave Q and Gate from attn_q projection
      LaunchUnpackQG(ssm_scratch.qkv.data(), attention_scratch.q.data(),
                     ssm_scratch.gate.data(), config.num_attention_heads,
                     config.head_dim, arena.stream);

      // QK-Norm + RoPE + KV-cache write fused into one kernel
      // (opt-c010-qk-rope-kv). The unfused chain stays wired behind the
      // policy toggle as the independent reference.
      const bool fused_qknorm_rope_kv =
          route_plan.fuse_qk_norm_rope_kv &&
          detail::IsFusedQkNormSupported(config.head_dim);
      if (fused_qknorm_rope_kv) {
        LaunchFusedQKNormRoPEKvWrite(
            attention_scratch.q.data(), attention_scratch.k.data(),
            attention_scratch.v.data(),
            static_cast<const float*>(layer.attn_q_norm.data),
            static_cast<const float*>(layer.attn_k_norm.data),
            attention_scratch.q.data(), attention_scratch.k.data(),
            arena.d_kv_cache, OffsetIfPresent(arena.d_kv_cache, total_k),
            arena.d_attention_kv_f16,
            OffsetIfPresent(
                static_cast<std::uint16_t*>(arena.d_attention_kv_f16), total_k),
            attn_layer_idx, d_in_pos, arena.GetMaxContext(),
            config.num_attention_heads, config.num_key_value_heads,
            config.head_dim, config.rotary_dim, config.rope_theta, 1e-6F,
            arena.stream, rope);
      } else {
        if (!layer.attn_q_norm.empty()) {
          LaunchPerHeadRMSNorm(
              attention_scratch.q.data(),
              static_cast<const float*>(layer.attn_q_norm.data),
              attention_scratch.q.data(), config.num_attention_heads,
              config.head_dim, 1e-6F, arena.stream);
        }
        if (!layer.attn_k_norm.empty()) {
          LaunchPerHeadRMSNorm(
              attention_scratch.k.data(),
              static_cast<const float*>(layer.attn_k_norm.data),
              attention_scratch.k.data(), config.num_key_value_heads,
              config.head_dim, 1e-6F, arena.stream);
        }

        // RoPE (using device pos pointer for graph capture invariance)
        LaunchRoPE(attention_scratch.q.data(), attention_scratch.k.data(),
                   config.num_attention_heads, config.num_key_value_heads,
                   config.head_dim, config.rotary_dim, d_in_pos,
                   config.rope_theta, arena.stream, rope);
      }

      // Softmax Attention + Gating
      if (use_split_k_decode) {
        LaunchAttention(
            attention_scratch.q.data(), attention_scratch.k.data(),
            attention_scratch.v.data(), ssm_scratch.gate.data(),
            arena.d_kv_cache, OffsetIfPresent(arena.d_kv_cache, total_k),
            arena.d_attention_kv_f16,
            OffsetIfPresent(
                static_cast<std::uint16_t*>(arena.d_attention_kv_f16), total_k),
            ssm_scratch.out.data(), attn_layer_idx, pos, arena.GetMaxContext(),
            config.num_attention_heads, config.num_key_value_heads,
            config.head_dim, arena.stream, attention_scratch.split_k.data(),
            fused_qknorm_rope_kv);
      } else {
        LaunchAttention(
            attention_scratch.q.data(), attention_scratch.k.data(),
            attention_scratch.v.data(), ssm_scratch.gate.data(),
            arena.d_kv_cache, OffsetIfPresent(arena.d_kv_cache, total_k),
            arena.d_attention_kv_f16,
            OffsetIfPresent(
                static_cast<std::uint16_t*>(arena.d_attention_kv_f16), total_k),
            ssm_scratch.out.data(), attn_layer_idx, d_in_pos,
            arena.GetMaxContext(), config.num_attention_heads,
            config.num_key_value_heads, config.head_dim, arena.stream,
            fused_qknorm_rope_kv);
      }

      // Output projection, routed through the quant_gemm module (HIP
      // backend). Same kernel, same args, same arena slices (d_ssm_out in,
      // d_attn_out out); behavior-identical to the former inline `LaunchGEMV`.
      gufo::models::qwen::QuantGemm(
          module_ctx, layer.attn_output, ssm_scratch.out.first(attention_size),
          hidden_size, attention_size, attention_scratch.output);
      if (res)
        AddResidualProjection(res->attn_output, ssm_scratch.out.data(),
                              attention_scratch.output.data(), hidden_size,
                              attention_size, res_scratch, arena.stream);
    } else {
      // SSM path

      LaunchFusedSSMInputProjections(
          layer.attn_qkv.data, layer.attn_qkv.type, layer.attn_gate.data,
          layer.attn_gate.type, layer.ssm_alpha.data, layer.ssm_alpha.type,
          layer.ssm_beta.data, layer.ssm_beta.type,
          decode_scratch.normed.data(), ssm_scratch.qkv.data(),
          ssm_scratch.gate.data(), ssm_scratch.alpha.data(),
          ssm_scratch.beta.data(), hidden_size, ssm_qkv_size, ssm_inner_size,
          time_step_rank, arena.stream);
      if (res) {
        const float* x = decode_scratch.normed.data();
        AddResidualProjection(res->attn_qkv, x, ssm_scratch.qkv.data(),
                              ssm_qkv_size, hidden_size, res_scratch,
                              arena.stream);
        AddResidualProjection(res->attn_gate, x, ssm_scratch.gate.data(),
                              ssm_inner_size, hidden_size, res_scratch,
                              arena.stream);
        AddResidualProjection(res->ssm_alpha, x, ssm_scratch.alpha.data(),
                              time_step_rank, hidden_size, res_scratch,
                              arena.stream);
        AddResidualProjection(res->ssm_beta, x, ssm_scratch.beta.data(),
                              time_step_rank, hidden_size, res_scratch,
                              arena.stream);
      }
      // The recurrence captures replay rows, so these add first.
      if constexpr (Adapted)
        AddInputs(*lora, l, decode_scratch.normed.data(), 1,
                  {{kLoraSsmQkv, ssm_scratch.qkv.data()},
                   {kLoraSsmGate, ssm_scratch.gate.data()},
                   {kLoraSsmAlpha, ssm_scratch.alpha.data()},
                   {kLoraSsmBeta, ssm_scratch.beta.data()}},
                  arena.stream);
      LaunchSSMConvRecurrence(
          ssm_scratch.qkv.data(),
          static_cast<const float*>(layer.ssm_conv1d.data), recurrent_state,
          ssm_scratch.conv_out.data(), ssm_scratch.alpha.data(),
          ssm_scratch.beta.data(), static_cast<const float*>(layer.ssm_a.data),
          static_cast<const float*>(layer.ssm_dt.data),
          static_cast<const float*>(layer.ssm_norm.data),
          ssm_scratch.gate.data(), ssm_scratch.out.data(),
          config.SsmLayerIndex(l), ssm_qkv_size, config.ssm_group_count,
          config.ssm_time_step_rank, config.ssm_state_size,
          config.SsmValueSize(), arena.stream, arena.GetSsmReplayCapture(),
          arena.GetRecurrentStateStorage());

      LaunchGEMV(layer.ssm_out.data, layer.ssm_out.type, ssm_scratch.out.data(),
                 attention_scratch.output.data(), hidden_size, ssm_inner_size,
                 arena.stream);
      if (res)
        AddResidualProjection(res->ssm_out, ssm_scratch.out.data(),
                              attention_scratch.output.data(), hidden_size,
                              ssm_inner_size, res_scratch, arena.stream);
    }
    if constexpr (Adapted) {
      lora->Add(LoraSite(l, kLoraMixerOut), ssm_scratch.out.data(),
                attention_scratch.output.data(), 1, LowRankRegime::SmallRows,
                arena.stream);
    }

    if (!SteerResidualNorm(
            lora, LoraSite(l, kLoraMixerOut), decode_scratch.hidden.data(),
            attention_scratch.output.data(),
            static_cast<const float*>(layer.ffn_norm.data),
            decode_scratch.normed.data(), hidden_size, 1e-6F, arena.stream)) {
      gufo::models::qwen::ResidualAdd(module_ctx, decode_scratch.hidden,
                                      attention_scratch.output);

      {
        // FFN Pre-RMSNorm
        LaunchRMSNorm(decode_scratch.hidden.data(),
                      static_cast<const float*>(layer.ffn_norm.data),
                      decode_scratch.normed.data(), hidden_size, 1e-6F,
                      arena.stream);
      }
    }

    // Unfused when an adapter or the residual adds to gate and up before
    // the activation.
    if ((Adapted && HasFfnInputs(*lora, l)) || res) {
      const auto width = config.intermediate_size;
      const auto* x = decode_scratch.normed.data();
      auto* gate = ffn_scratch.gate.data();
      auto* up = ffn_scratch.up.data();
      LaunchGEMV(layer.ffn_gate.data, layer.ffn_gate.type, x, gate, width,
                 hidden_size, arena.stream);
      LaunchGEMV(layer.ffn_up.data, layer.ffn_up.type, x, up, width,
                 hidden_size, arena.stream);
      if (res) {
        AddResidualProjection(res->ffn_gate, x, gate, width, hidden_size,
                              res_scratch, arena.stream);
        AddResidualProjection(res->ffn_up, x, up, width, hidden_size,
                              res_scratch, arena.stream);
      }
      if (Adapted && HasFfnInputs(*lora, l))
        AddInputs(*lora, l, x, 1, {{kLoraFfnGate, gate}, {kLoraFfnUp, up}},
                  arena.stream);
      LaunchBatchedSwiGLUActivation(gate, up, ffn_scratch.activation.data(),
                                    nullptr, width, arena.stream);
      LaunchGEMV(layer.ffn_down.data, layer.ffn_down.type,
                 ffn_scratch.activation.data(), ffn_scratch.out.data(),
                 hidden_size, width, arena.stream);
      if (res)
        AddResidualProjection(res->ffn_down, ffn_scratch.activation.data(),
                              ffn_scratch.out.data(), hidden_size, width,
                              res_scratch, arena.stream);
    } else {
      const auto ffn_view = gufo::models::qwen::MakeFfnView(layer, config);
      gufo::models::qwen::FfnForward(
          module_ctx, ffn_view, decode_scratch.normed, ffn_scratch.activation,
          ffn_scratch.activation, ffn_scratch.activation, ffn_scratch.out);
    }
    if constexpr (Adapted) {
      lora->Add(LoraSite(l, kLoraFfnDown), ffn_scratch.activation.data(),
                ffn_scratch.out.data(), 1, LowRankRegime::SmallRows,
                arena.stream);
    }

    // Residual Add, with the norm that reads it when steered.
    const std::uint32_t ffn_site = LoraSite(l, kLoraFfnDown);
    const bool steered = lora != nullptr && lora->Steers(ffn_site);
    if (steered && l + 1 < config.num_layers) {
      const auto next_norm =
          gufo::models::qwen::MakeAttnNormView(weights.layers[l + 1], config);
      normed_ready = SteerResidualNorm(
          lora, ffn_site, decode_scratch.hidden.data(), ffn_scratch.out.data(),
          static_cast<const float*>(next_norm.weight.data),
          decode_scratch.normed.data(), hidden_size, next_norm.eps,
          arena.stream);
    } else if (steered && compute_logits) {
      normed_ready = SteerResidualNorm(
          lora, ffn_site, decode_scratch.hidden.data(), ffn_scratch.out.data(),
          static_cast<const float*>(weights.output_norm.data),
          decode_scratch.normed.data(), hidden_size, 1e-6F, arena.stream);
    } else if (!SteerResidual(lora, ffn_site, decode_scratch.hidden.data(),
                              ffn_scratch.out.data(), 1, hidden_size,
                              arena.stream)) {
      gufo::models::qwen::ResidualAdd(module_ctx, decode_scratch.hidden,
                                      ffn_scratch.out);
    }

    if (const auto tap_index = arena.GetTargetLayerCaptureIndex(l);
        tap_index.has_value()) {
      HIP_CHECK(hipMemcpyAsync(
          arena.d_target_layer_features + (*tap_index * hidden_size),
          decode_scratch.hidden.data(), hidden_size * sizeof(float),
          hipMemcpyDeviceToDevice, arena.stream));
    }
  }

  if (compute_logits) {
    // 3. Final Output Norm
    if (!normed_ready)
      LaunchRMSNorm(decode_scratch.hidden.data(),
                    static_cast<const float*>(weights.output_norm.data),
                    decode_scratch.normed.data(), hidden_size, 1e-6F,
                    arena.stream);

    // 4. LM Head Logits GEMV on final token
    LaunchGEMV(weights.output.data, weights.output.type,
               decode_scratch.normed.data(), decode_scratch.logits.data(),
               vocab_size, hidden_size, arena.stream);
    if (residual)
      AddResidualProjection(residual->weights->output,
                            decode_scratch.normed.data(),
                            decode_scratch.logits.data(), vocab_size,
                            hidden_size, residual->scratch, arena.stream);

    // 5. Parallel GPU Argmax
    LaunchBatchedGPUArgmax(decode_scratch.logits.data(), d_out_token, 1,
                           vocab_size, ffn_scratch.out, arena.stream);
    if (lora != nullptr)
      lora->check_logits(decode_scratch.logits.data(), d_out_token, 1,
                         vocab_size, arena.stream);
  }
}

void ExecuteDecodeStep(QwenGpuArena& arena,
                       const models::QwenModelWeights& weights,
                       const QwenExecutionPolicy& policy,
                       tokenization::TokenId token_id, std::uint32_t pos,
                       bool compute_logits,
                       QwenRecurrentStateIo recurrent_state,
                       models::qwen::vision::DeviceInput* image_input,
                       const QwenResidualPlane* residual) {
  ExecuteDecodeStepImpl<false>(arena, weights, policy, token_id, pos,
                               compute_logits, recurrent_state, image_input,
                               nullptr, residual);
}
void ExecuteSteeredDecodeStep(QwenGpuArena& arena,
                              const models::QwenModelWeights& weights,
                              const QwenExecutionPolicy& policy,
                              tokenization::TokenId token_id, std::uint32_t pos,
                              bool compute_logits,
                              QwenRecurrentStateIo recurrent_state,
                              models::qwen::vision::DeviceInput* image_input,
                              const DeviceLoraPlan& steering,
                              const QwenResidualPlane* residual) {
  ExecuteDecodeStepImpl<false>(arena, weights, policy, token_id, pos,
                               compute_logits, recurrent_state, image_input,
                               &steering, residual);
}
void ExecuteAdaptedDecodeStep(QwenGpuArena& arena,
                              const models::QwenModelWeights& weights,
                              const QwenExecutionPolicy& policy,
                              tokenization::TokenId token_id, std::uint32_t pos,
                              bool compute_logits,
                              QwenRecurrentStateIo recurrent_state,
                              models::qwen::vision::DeviceInput* image_input,
                              const DeviceLoraPlan& lora,
                              const QwenResidualPlane* residual) {
  ExecuteDecodeStepImpl<true>(arena, weights, policy, token_id, pos,
                              compute_logits, recurrent_state, image_input,
                              &lora, residual);
}

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
