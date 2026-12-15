#if defined(ENGINE_ENABLE_HIP)
#include <gufo/ext/experimental/dispatch_telemetry.hpp>
#include <gufo/ext/experimental/hip_utils.hpp>
#include <optional>
#include <stdexcept>

#include "src/families/qwen/hip_common/attention_policy.hpp"
#include "src/models/qwen/hip/detail/decode_step.hpp"
#include "src/models/qwen/hip/executor.hpp"

namespace gufo::hip {

tokenization::TokenId QwenGpuExecutor::ForwardToken(
    tokenization::TokenId token_id, std::uint32_t pos, bool compute_logits) {
  return forward_token_(*this, token_id, pos, compute_logits);
}

template<bool Adapted>
tokenization::TokenId QwenGpuExecutor::ForwardTokenImpl(
    QwenGpuExecutor& self, tokenization::TokenId token_id, std::uint32_t pos,
    bool compute_logits) {
  self.CheckReset();
  if (pos >= self.arena_.GetMaxContext()) {
    throw std::length_error("token position exceeds the GPU context length");
  }
  self.arena_.EnsureKvRows(pos + 1);
  models::qwen::ContinuationWrite write(self.continuation_hooks_, pos, pos + 1);

  if (self.replaying_ssm_state_ && !compute_logits) {
    if (self.arena_.CanReplaySsmPosition(pos)) {
      self.ReplaySsmState(pos);
      write.Commit(pos + 1, false);
      return 0;
    }
    self.replaying_ssm_state_ = false;
    self.arena_.DisableSsmReplayCapture();
  } else if (self.replaying_ssm_state_) {
    self.replaying_ssm_state_ = false;
    self.arena_.DisableSsmReplayCapture();
  }

  self.arena_.MarkSsmReplayPosition(pos);
  // One recurrent pass per step. Its buffer pair is part of the graph key below
  // because the captured launches bake the state pointers.
  const auto recurrent_state = self.arena_.BeginRecurrentWrite();
  self.last_hidden_offset_ = 0;
  const auto& config = self.weights_.config;
  const std::size_t sequence_length = static_cast<std::size_t>(pos) + 1;
  const bool use_split_k_decode = detail::IsSplitKDecodeAttentionSupported(
      sequence_length, config.num_attention_heads, config.num_key_value_heads,
      config.head_dim);

  auto scratch = self.arena_.GetScratchView();
  auto* d_out_token = scratch.decode.sampled_token.data();

  // Copy token_id and pos to GPU device memory
  const std::uint32_t in_params[2] = {token_id, pos};
  HIP_CHECK(hipMemcpyAsync(scratch.decode.prompt_tokens.data(), in_params,
                           sizeof(in_params), hipMemcpyHostToDevice,
                           self.arena_.stream));

  EmitDecodeRouteTelemetry(self.weights_, self.policy_);
  // A steering-only plan runs the stock step with steering fused into its
  // residual adds, captured in its own graph.
  const DeviceLoraPlan* steering = Adapted ? nullptr : self.lora_.get();
  auto& graph = steering ? self.steered_graph_executor_ : self.graph_executor_;
  auto graph_key = self.graph_key_;
  if (steering)
    graph_key.workload_identity = ExtendQwenGraphWorkloadIdentity(
        graph_key.workload_identity, steering->SteeringGraphIdentity());
  const auto target_layers = self.arena_.GetTargetLayerCapture();
  graph_key.workload_identity = ExtendQwenGraphWorkloadIdentity(
      graph_key.workload_identity, target_layers.size());
  for (const auto layer : target_layers) {
    graph_key.workload_identity =
        ExtendQwenGraphWorkloadIdentity(graph_key.workload_identity, layer);
  }
  graph_key.workload_identity = ExtendQwenGraphWorkloadIdentity(
      graph_key.workload_identity, self.arena_.RecurrentIoIdentity());
  const QwenGraphRejection graph_rejections = ResolveQwenGraphRejections(
      compute_logits, use_split_k_decode,
      !Adapted && graph.IsEnabled() &&
          pos >= self.vision_input_.layout().PrefixLength());
  detail::EmitQwenGraphEligibility(
      graph_key.execution_identity, graph_key.workload_identity,
      static_cast<std::uint32_t>(graph_rejections));

  const auto launch_captured_graph = [&]() {
    if (!graph.Launch(self.arena_.stream, graph_key)) {
      graph.Reset();
      throw std::runtime_error(
          "Qwen HIP graph launch failed; captured graph was invalidated");
    }
  };

  const auto step = [&]() {
    if (steering)
      ExecuteSteeredDecodeStep(self.arena_, self.weights_, self.policy_,
                               token_id, pos, compute_logits, recurrent_state,
                               &self.vision_input_, *steering);
    else
      ExecuteDecodeStep(self.arena_, self.weights_, self.policy_, token_id, pos,
                        compute_logits, recurrent_state, &self.vision_input_);
  };
  std::optional<DeviceLoraPlan::Submission> submission;
  if (self.lora_)
    submission.emplace(*self.lora_, self.arena_.stream);
  if constexpr (Adapted) {
    ExecuteAdaptedDecodeStep(self.arena_, self.weights_, self.policy_, token_id,
                             pos, compute_logits, recurrent_state,
                             &self.vision_input_, *self.lora_);
  } else if (graph_rejections == QwenGraphRejection::kNone) {
    if (graph.IsCapturedFor(graph_key)) {
      launch_captured_graph();
    } else {
      // Target feature taps (and a new steering selection) change the
      // captured operations.
      if (graph.IsCaptured())
        graph.Reset();
      if (graph.TryCapture(self.arena_.stream, graph_key, step))
        launch_captured_graph();
      else
        step();
    }
  } else {
    step();
  }

  if (!compute_logits) {
    write.Commit(pos + 1, false);
    return 0;
  }

  std::uint32_t next_token_id = 0;
  HIP_CHECK(hipMemcpyAsync(&next_token_id, d_out_token, sizeof(std::uint32_t),
                           hipMemcpyDeviceToHost, self.arena_.stream));
  HIP_CHECK(hipStreamSynchronize(self.arena_.stream));

  if (Adapted || steering)
    if (next_token_id == UINT32_MAX)
      ReportNonfiniteLora(nullptr);
  const auto result = CheckedSampleToken(next_token_id, config.vocab_size);
  write.Commit(pos + 1, true);
  return result;
}

template tokenization::TokenId QwenGpuExecutor::ForwardTokenImpl<false>(
    QwenGpuExecutor&, tokenization::TokenId, std::uint32_t, bool);
template tokenization::TokenId QwenGpuExecutor::ForwardTokenImpl<true>(
    QwenGpuExecutor&, tokenization::TokenId, std::uint32_t, bool);
}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
