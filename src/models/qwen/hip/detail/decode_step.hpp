#ifndef GUFO_MODELS_QWEN_HIP_DETAIL_DECODE_STEP_HPP_
#define GUFO_MODELS_QWEN_HIP_DETAIL_DECODE_STEP_HPP_

#include <cstdint>

#include "gufo/ext/families/qwen/text/tokenizer.hpp"
#include "gufo/ext/families/qwen/vision/device_input.hpp"
#include "src/families/qwen/kernels/ops/ssm.hpp"

namespace gufo::models {
struct QwenModelWeights;
}

namespace gufo::hip {

class QwenGpuArena;
struct DeviceLoraPlan;
struct QwenExecutionPolicy;

/// Emits pure decode route decisions before entering graph capture. This must
/// never be called from the capture callback.
void EmitDecodeRouteTelemetry(const models::QwenModelWeights& weights,
                              const QwenExecutionPolicy& policy);

/// Mixture of Quants: the residual plane's weights (the model's layout) and
/// device scratch for one residual projection's output. A step given one
/// adds each residual projection (and the embedding's residual) to its base
/// projection's output. A projection without a residual has an empty ref.
struct QwenResidualPlane {
  const models::QwenModelWeights* weights{nullptr};
  float* scratch{nullptr};
};

/// Runs one graph-capture-safe decode layer stack using stable arena storage.
/// `recurrent_state` is the pass's QwenGpuArena::BeginRecurrentWrite result;
/// a captured graph bakes its pointers, so the graph key must carry
/// QwenGpuArena::RecurrentIoIdentity.
void ExecuteDecodeStep(QwenGpuArena& arena,
                       const models::QwenModelWeights& weights,
                       const QwenExecutionPolicy& policy,
                       tokenization::TokenId token_id, std::uint32_t pos,
                       bool compute_logits,
                       QwenRecurrentStateIo recurrent_state,
                       models::qwen::vision::DeviceInput* image_input = nullptr,
                       const QwenResidualPlane* residual = nullptr);
/// ExecuteDecodeStep with a steering-only plan fused into its residual adds;
/// capture-safe like ExecuteDecodeStep (the graph key must name
/// DeviceLoraPlan::SteeringGraphIdentity).
void ExecuteSteeredDecodeStep(QwenGpuArena& arena,
                              const models::QwenModelWeights& weights,
                              const QwenExecutionPolicy& policy,
                              tokenization::TokenId token_id, std::uint32_t pos,
                              bool compute_logits,
                              QwenRecurrentStateIo recurrent_state,
                              models::qwen::vision::DeviceInput* image_input,
                              const DeviceLoraPlan& steering,
                              const QwenResidualPlane* residual = nullptr);
void ExecuteAdaptedDecodeStep(QwenGpuArena& arena,
                              const models::QwenModelWeights& weights,
                              const QwenExecutionPolicy& policy,
                              tokenization::TokenId token_id, std::uint32_t pos,
                              bool compute_logits,
                              QwenRecurrentStateIo recurrent_state,
                              models::qwen::vision::DeviceInput* image_input,
                              const DeviceLoraPlan& lora,
                              const QwenResidualPlane* residual = nullptr);

}  // namespace gufo::hip

#endif  // GUFO_MODELS_QWEN_HIP_DETAIL_DECODE_STEP_HPP_
