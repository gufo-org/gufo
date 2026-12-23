#if defined(ENGINE_ENABLE_HIP)
#include <algorithm>
#include <cmath>
#include <gufo/ext/experimental/dispatch_telemetry.hpp>
#include <gufo/ext/experimental/hip_utils.hpp>
#include <optional>
#include <span>
#include <stdexcept>

#include "src/families/qwen/hip_common/attention_policy.hpp"
#include "src/models/qwen/hip/detail/decode_step.hpp"
#include "src/models/qwen/hip/detail/moq_planes.hpp"
#include "src/models/qwen/hip/executor.hpp"

namespace gufo::hip {

namespace {
// One residual projection's output, for the widest verification chunk.
std::size_t MoqScratchBytes(const core::ModelConfig& c, std::size_t rows) {
  const std::size_t widest =
      std::max({static_cast<std::size_t>(c.vocab_size),
                static_cast<std::size_t>(c.intermediate_size),
                static_cast<std::size_t>(c.hidden_size),
                static_cast<std::size_t>(c.SsmQkvSize()),
                static_cast<std::size_t>(2 * c.AttentionSize())});
  return rows * widest * sizeof(float);
}
}  // namespace

std::size_t QwenGpuExecutor::MixtureOfQuantsBytes(const core::ModelConfig& c,
                                                  QwenExecutionPolicy policy) {
  const std::size_t layers = c.SsmLayerCount();
  const std::size_t conv =
      layers * c.SsmQkvSize() * c.ssm_conv_kernel * sizeof(float);
  const std::size_t deltanet =
      layers * c.ssm_time_step_rank * c.ssm_state_size * c.SsmValueSize() *
      QwenRecurrentStateElementBytes(policy.recurrent_state_storage);
  return conv + deltanet + MoqScratchBytes(c, kMaxWideVerificationRows) +
         kMaxWideVerificationRows * sizeof(float);
}

void QwenGpuExecutor::FreeMixtureOfQuants() noexcept {
  for (void* p : {static_cast<void*>(moq_residual_scratch_),
                  static_cast<void*>(moq_margin_device_),
                  static_cast<void*>(moq_conv_backup_), moq_deltanet_backup_})
    if (p != nullptr)
      (void)hipFree(p);
  if (moq_margin_host_ != nullptr)
    (void)hipHostFree(moq_margin_host_);
  moq_residual_scratch_ = nullptr;
  moq_margin_device_ = nullptr;
  moq_margin_host_ = nullptr;
  moq_conv_backup_ = nullptr;
  moq_deltanet_backup_ = nullptr;
}

void QwenGpuExecutor::BindMixtureOfQuants() {
  const QwenMixtureOfQuants& moq = model_->MixtureOfQuants();
  if (!moq.enabled)
    return;
  moq_residual_ = model_->MoqResidual();
  moq_threshold_ = moq.threshold;
  moq_verify_threshold_ = moq.verify_threshold;
  const auto& c = weights_.config;
  const std::size_t layers = c.SsmLayerCount();
  moq_conv_bytes_ = layers * c.SsmQkvSize() * c.ssm_conv_kernel * sizeof(float);
  moq_deltanet_bytes_ =
      layers * c.ssm_time_step_rank * c.ssm_state_size * c.SsmValueSize() *
      QwenRecurrentStateElementBytes(policy_.recurrent_state_storage);
  HIP_CHECK(hipMalloc(&moq_conv_backup_, moq_conv_bytes_));
  HIP_CHECK(hipMalloc(&moq_deltanet_backup_, moq_deltanet_bytes_));
  HIP_CHECK(hipMalloc(&moq_residual_scratch_,
                      MoqScratchBytes(c, kMaxWideVerificationRows)));
  HIP_CHECK(
      hipMalloc(&moq_margin_device_, kMaxWideVerificationRows * sizeof(float)));
  HIP_CHECK(hipHostMalloc(&moq_margin_host_,
                          kMaxWideVerificationRows * sizeof(float)));
}

// The gate's margins of contiguous rows of device logits: reduced on the
// device, so only one float per row comes back.
const float* QwenGpuExecutor::MoqMargins(const float* device_rows,
                                         std::size_t rows) {
  if (rows > kMaxWideVerificationRows ||
      !LaunchMoqMargins(device_rows, rows, weights_.config.vocab_size,
                        moq_margin_device_, arena_.stream))
    throw std::runtime_error("Mixture of Quants: margin launch failed");
  HIP_CHECK(hipMemcpyAsync(moq_margin_host_, moq_margin_device_,
                           rows * sizeof(float), hipMemcpyDeviceToHost,
                           arena_.stream));
  HIP_CHECK(hipStreamSynchronize(arena_.stream));
  return moq_margin_host_;
}

void QwenGpuExecutor::CopyMoqState(bool restore) {
  // Only for a step over unpinned buffers, which it writes in place: putting
  // the saved contents back gives the recompute the state the step began
  // from.
  float* conv = arena_.d_ssm_conv_state;
  void* deltanet = arena_.d_ssm_deltanet_state;
  const auto kind = hipMemcpyDeviceToDevice;
  if (restore) {
    HIP_CHECK(hipMemcpyAsync(conv, moq_conv_backup_, moq_conv_bytes_, kind,
                             arena_.stream));
    HIP_CHECK(hipMemcpyAsync(deltanet, moq_deltanet_backup_,
                             moq_deltanet_bytes_, kind, arena_.stream));
  } else {
    HIP_CHECK(hipMemcpyAsync(moq_conv_backup_, conv, moq_conv_bytes_, kind,
                             arena_.stream));
    HIP_CHECK(hipMemcpyAsync(moq_deltanet_backup_, deltanet,
                             moq_deltanet_bytes_, kind, arena_.stream));
  }
}

namespace {
/// A step stands when its margin reaches the threshold; a threshold of 1
/// recomputes every step, including those whose margin rounds to 1.
bool MoqConfident(float margin, float threshold) {
  return threshold < 1.0F && margin >= threshold;
}

}  // namespace

// Counts a gated step of `rows` served rows whose lowest margin is `margin`
// (-1 when it was known uncertain and ran on base + residual at once).
void QwenGpuExecutor::RecordMoqGate(float margin, std::size_t rows,
                                    bool recomputed) {
  ++moq_counters_.steps;
  moq_counters_.recomputed += recomputed ? 1 : 0;
  moq_counters_.last_margin = margin;
  moq_counters_.last_recomputed = recomputed;
  detail::EmitDispatchTelemetry("moq_gate", [&](std::ostringstream& output) {
    output << ",\"rows\":" << rows << ",\"margin\":" << margin
           << ",\"recomputed\":" << (recomputed ? "true" : "false");
  });
}

// Whether the last verification chunk left `pos` to this step as uncertain.
bool QwenGpuExecutor::TakeMoqFullAt(std::uint32_t pos) noexcept {
  const bool full = moq_full_at_ == pos;
  moq_full_at_.reset();
  return full;
}

// The step runs on the base plane. A confident step stands; otherwise the
// recurrent state goes back to where the step began and the step runs again
// on base + residual, rewriting the position's KV rows and logits.
tokenization::TokenId QwenGpuExecutor::MoqForwardToken(
    tokenization::TokenId token_id, std::uint32_t pos) {
  const auto full = [&] {
    moq_full_pass_ = true;
    try {
      const auto token = ForwardTokenImpl<false>(*this, token_id, pos, true);
      moq_full_pass_ = false;
      return token;
    } catch (...) {
      moq_full_pass_ = false;
      throw;
    }
  };
  if (TakeMoqFullAt(pos)) {
    RecordMoqGate(-1.0F, 1, true);
    return full();
  }
  // When the live buffers are pinned, the step writes the other pair and the
  // pinned one is the state to recompute from: nothing to copy.
  const bool pinned = arena_.LiveRecurrentPinned();
  if (!pinned)
    CopyMoqState(false);
  const tokenization::TokenId token =
      ForwardTokenImpl<false>(*this, token_id, pos, true);
  const float margin =
      *MoqMargins(arena_.GetScratchView().decode.logits.data(), 1);
  const bool confident = MoqConfident(margin, moq_threshold_);
  RecordMoqGate(margin, 1, !confident);
  if (confident)
    return token;
  if (pinned)
    arena_.RestoreState();
  else
    CopyMoqState(true);
  return full();
}

// A verification chunk runs on the base plane and every row it may serve is
// gated: for a greedy acceptance the rows up to the first disagreement with
// the draft (or a stop token), for a sampled one every row. The confident
// rows before the first uncertain one are served as they are, and the next
// step starts from the uncertain one on base + residual, so neither pass is
// thrown away. Only a chunk uncertain at its first row runs again, over the
// same state, rewriting its KV rows, replay log, hidden states and logits.
std::vector<tokenization::TokenId> QwenGpuExecutor::MoqVerificationChunk(
    std::span<const tokenization::TokenId> candidate_tokens,
    std::uint32_t start_pos, bool capture_logits) {
  const auto full = [&] {
    moq_full_pass_ = true;
    try {
      auto predictions = ForwardDecodeEquivalentVerificationChunk(
          candidate_tokens, start_pos, capture_logits);
      moq_full_pass_ = false;
      return predictions;
    } catch (...) {
      moq_full_pass_ = false;
      throw;
    }
  };
  if (TakeMoqFullAt(start_pos)) {
    RecordMoqGate(-1.0F, candidate_tokens.size(), true);
    return full();
  }
  const bool pinned = arena_.LiveRecurrentPinned();
  if (!pinned)
    CopyMoqState(false);
  auto predictions = ForwardDecodeEquivalentVerificationChunk(
      candidate_tokens, start_pos, capture_logits);
  std::size_t rows = predictions.size();
  if (!moq_gate_all_rows_) {
    std::size_t row = 0;
    while (row + 1 < predictions.size() &&
           predictions[row] == candidate_tokens[row + 1] &&
           !tokenizer_->IsStopToken(predictions[row]))
      ++row;
    rows = row + 1;
  }
  const float* margins = MoqMargins(d_verification_logits_, rows);
  const float* uncertain = std::find_if(margins, margins + rows, [&](float m) {
    return !MoqConfident(m, moq_verify_threshold_);
  });
  const auto confident = static_cast<std::size_t>(uncertain - margins);
  if (confident != 0) {
    RecordMoqGate(*std::min_element(margins, uncertain), confident, false);
    if (confident < rows) {
      moq_served_rows_ = confident;
      moq_full_at_ = start_pos + static_cast<std::uint32_t>(confident);
    }
    return predictions;
  }
  RecordMoqGate(margins[0], rows, true);
  if (pinned)
    arena_.RestoreState();
  else
    CopyMoqState(true);
  return full();
}

tokenization::TokenId QwenGpuExecutor::ForwardToken(
    tokenization::TokenId token_id, std::uint32_t pos, bool compute_logits) {
  // Adapted, steered and batched decoding read base + residual ungated.
  if (moq_residual_ != nullptr && compute_logits && lora_ == nullptr &&
      !moq_force_full_)
    return MoqForwardToken(token_id, pos);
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
  const QwenResidualPlane residual{self.moq_residual_,
                                   self.moq_residual_scratch_};
  // A steering-only plan runs the stock step with steering fused into its
  // residual adds, captured in its own graph.
  const DeviceLoraPlan* steering = Adapted ? nullptr : self.lora_.get();
  // Mixture of Quants: the residual is read on a recompute, and always by
  // adapted, steered and batched decoding.
  const bool full = self.moq_residual_ != nullptr &&
                    (Adapted || steering != nullptr || self.moq_full_pass_ ||
                     self.moq_force_full_);
  const QwenResidualPlane* plane = full ? &residual : nullptr;
  auto& graph = steering ? self.steered_graph_executor_
                : full   ? self.moq_graph_executor_
                         : self.graph_executor_;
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
                               &self.vision_input_, *steering, plane);
    else
      ExecuteDecodeStep(self.arena_, self.weights_, self.policy_, token_id, pos,
                        compute_logits, recurrent_state, &self.vision_input_,
                        plane);
  };
  std::optional<DeviceLoraPlan::Submission> submission;
  if (self.lora_)
    submission.emplace(*self.lora_, self.arena_.stream);
  if constexpr (Adapted) {
    ExecuteAdaptedDecodeStep(self.arena_, self.weights_, self.policy_, token_id,
                             pos, compute_logits, recurrent_state,
                             &self.vision_input_, *self.lora_, plane);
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
