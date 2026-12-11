#if defined(ENGINE_ENABLE_HIP)
#include <gufo/ext/experimental/dispatch_telemetry.hpp>
#include <gufo/ext/experimental/hip_utils.hpp>
#include <stdexcept>

#include "src/families/qwen/hip_common/attention_policy.hpp"
#include "src/models/qwen/hip/detail/decode_step.hpp"
#include "src/models/qwen/hip/executor.hpp"

namespace gufo::hip {

tokenization::TokenId QwenGpuExecutor::ForwardToken(
    tokenization::TokenId token_id, std::uint32_t pos, bool compute_logits) {
  CheckReset();
  if (pos >= arena_.GetMaxContext()) {
    throw std::length_error("token position exceeds the GPU context length");
  }
  arena_.EnsureKvRows(pos + 1);
  models::qwen::ContinuationWrite write(continuation_hooks_, pos, pos + 1);

  if (replaying_ssm_state_ && !compute_logits) {
    if (arena_.CanReplaySsmPosition(pos)) {
      ReplaySsmState(pos);
      write.Commit(pos + 1, false);
      return 0;
    }
    replaying_ssm_state_ = false;
    arena_.DisableSsmReplayCapture();
  } else if (replaying_ssm_state_) {
    replaying_ssm_state_ = false;
    arena_.DisableSsmReplayCapture();
  }

  arena_.MarkSsmReplayPosition(pos);
  // One recurrent pass per step. Its buffer pair is part of the graph key below
  // because the captured launches bake the state pointers.
  const auto recurrent_state = arena_.BeginRecurrentWrite();
  last_hidden_offset_ = 0;
  const auto& config = weights_.config;
  const std::size_t sequence_length = static_cast<std::size_t>(pos) + 1;
  const bool use_split_k_decode = detail::IsSplitKDecodeAttentionSupported(
      sequence_length, config.num_attention_heads, config.num_key_value_heads,
      config.head_dim);

  auto scratch = arena_.GetScratchView();
  auto* d_out_token = scratch.decode.sampled_token.data();

  // Copy token_id and pos to GPU device memory
  const std::uint32_t in_params[2] = {token_id, pos};
  HIP_CHECK(hipMemcpyAsync(scratch.decode.prompt_tokens.data(), in_params,
                           sizeof(in_params), hipMemcpyHostToDevice,
                           arena_.stream));

  EmitDecodeRouteTelemetry(weights_, policy_);
  auto graph_key = graph_key_;
  const auto target_layers = arena_.GetTargetLayerCapture();
  graph_key.workload_identity = ExtendQwenGraphWorkloadIdentity(
      graph_key.workload_identity, target_layers.size());
  for (const auto layer : target_layers) {
    graph_key.workload_identity =
        ExtendQwenGraphWorkloadIdentity(graph_key.workload_identity, layer);
  }
  graph_key.workload_identity = ExtendQwenGraphWorkloadIdentity(
      graph_key.workload_identity, arena_.RecurrentIoIdentity());
  const QwenGraphRejection graph_rejections = ResolveQwenGraphRejections(
      compute_logits, use_split_k_decode,
      graph_executor_.IsEnabled() && !arena_.UsesQ8AttentionKv() &&
          pos >= vision_input_.layout().PrefixLength());
  detail::EmitQwenGraphEligibility(
      graph_key.execution_identity, graph_key.workload_identity,
      static_cast<std::uint32_t>(graph_rejections));

  const auto launch_captured_graph = [&]() {
    if (!graph_executor_.Launch(arena_.stream, graph_key)) {
      graph_executor_.Reset();
      throw std::runtime_error(
          "Qwen HIP graph launch failed; captured graph was invalidated");
    }
  };

  if (graph_rejections == QwenGraphRejection::kNone) {
    if (graph_executor_.IsCapturedFor(graph_key)) {
      launch_captured_graph();
    } else {
      // Target feature taps change the captured copy operations.
      if (graph_executor_.IsCaptured())
        graph_executor_.Reset();
      const bool ok =
          graph_executor_.TryCapture(arena_.stream, graph_key, [&]() {
            ExecuteDecodeStep(arena_, weights_, policy_, token_id, pos,
                              compute_logits, recurrent_state, &vision_input_);
          });
      if (ok) {
        launch_captured_graph();
      } else {
        ExecuteDecodeStep(arena_, weights_, policy_, token_id, pos,
                          compute_logits, recurrent_state, &vision_input_);
      }
    }
  } else {
    ExecuteDecodeStep(arena_, weights_, policy_, token_id, pos, compute_logits,
                      recurrent_state, &vision_input_);
  }

  if (!compute_logits) {
    write.Commit(pos + 1, false);
    return 0;
  }

  std::uint32_t next_token_id = 0;
  HIP_CHECK(hipMemcpyAsync(&next_token_id, d_out_token, sizeof(std::uint32_t),
                           hipMemcpyDeviceToHost, arena_.stream));
  HIP_CHECK(hipStreamSynchronize(arena_.stream));

  const auto result = CheckedSampleToken(next_token_id, config.vocab_size);
  write.Commit(pos + 1, true);
  return result;
}

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
