// Request adapters on the target: registration, a session's installed
// selection and the draft policies kept apart per selection.
#include <cstdint>
#include <gufo/ext/experimental/device_lora.hpp>
#include <gufo/ext/experimental/text_lora.hpp>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/families/qwen/config/hadamard_metadata.hpp"
#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_model/model_traits.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"

namespace gufo::models::qwen4exp {

bool Model::SupportsTextLora() const noexcept {
  return text_lora_traversal_ && !weights_->hadamard_folded &&
         options_.tp_communicator == nullptr && traits().TextLoraSites().Any();
}

ext::TextLoraRegistration Model::RegisterLora(const std::string& path) {
  // Both ranks would add the update to their partial sums.
  if (options_.tp_communicator != nullptr)
    throw std::invalid_argument(path + ": LoRA is not supported under TP=2");
  const std::string model(traits().display_name());
  const auto enabled = traits().TextLoraSites();
  if (!enabled.Any())
    throw std::invalid_argument(path + ": " + model +
                                " does not support text LoRA");
  if (!text_lora_traversal_)
    throw std::invalid_argument(
        path + ": " + model +
        " text LoRA requires the built-in GGUF weights and stages");
  if (base_metadata_unreadable_)
    throw std::invalid_argument(
        path + ": cannot verify the base GGUF metadata for text LoRA");
  // Names and shapes cannot tell a rotated basis from the ordinary one.
  if (weights_->hadamard_folded)
    throw std::invalid_argument(path + ": Hadamard-folded " + model +
                                " bases are unsupported");
  std::vector<lora::TextSite> sites;
  for (std::uint32_t il = 0; il < weights_->layers.size(); ++il) {
    const auto& layer = weights_->layers[il];
    const auto declare = [&](rocm::Executor::LoraSlot slot,
                             const TensorRef& w) {
      sites.push_back({std::string(w.name), rocm::Executor::LoraSite(il, slot),
                       w.experts > 1 ? lora::TextLayout::ExpertStack
                                     : lora::TextLayout::Dense,
                       w.cols, w.rows, w.experts});
    };
    if (enabled.mixer_in) {
      if (!layer.linear) {
        declare(rocm::Executor::kLoraAttnQ, layer.attn_q);
        declare(rocm::Executor::kLoraAttnK, layer.attn_k);
        declare(rocm::Executor::kLoraAttnV, layer.attn_v);
      } else if (layer.ssm_qkv.name != layer.ssm_gate.name) {
        declare(rocm::Executor::kLoraSsmQkv, layer.ssm_qkv);
        declare(rocm::Executor::kLoraSsmGate, layer.ssm_gate);
      } else if (!device_->layers()[il].ssm_in.empty()) {
        // Both views name the same GGUF tensor. Its one update spans
        // the whole row, which requires a stacked device projection.
        auto fused = layer.ssm_qkv;
        fused.rows += layer.ssm_gate.rows;
        declare(rocm::Executor::kLoraSsmQkv, fused);
      }
    }
    if (enabled.mixer_out)
      declare(rocm::Executor::kLoraMixerOut,
              layer.linear ? layer.ssm_out : layer.attn_out);
    if (enabled.shared_gate_up) {
      declare(rocm::Executor::kLoraSharedGate, layer.shexp_gate);
      declare(rocm::Executor::kLoraSharedUp, layer.shexp_up);
    }
    if (enabled.shared_down)
      declare(rocm::Executor::kLoraSharedDown, layer.shexp_down);
    if (enabled.routed_down && builtin_traversal_)
      declare(rocm::Executor::kLoraRoutedDown, layer.ffn_down_exps);
  }
  // A tied head binds token_embd.weight here. Neither name is a site then.
  const auto& head = weights_->output;
  if (enabled.output && head.name == "output.weight")
    sites.push_back({"output.weight",
                     rocm::Executor::OutputLoraSite(config().num_layers),
                     lora::TextLayout::Dense, head.cols, head.rows});
  auto reg = hip::RegisterDeviceLora(*lora_model_, path, "qwen4exp", sites,
                                     qwen::kHadamardMetadataKeys);
  reg.mixed_decode = executor_->SupportsMixedLora(*reg.handle);
  return reg;
}

ext::TextLoraRegistration Model::RegisterSteering(const std::string& path,
                                                  ext::TextAdapterKind kind) {
  // Both ranks would add the update to their partial sums.
  if (options_.tp_communicator != nullptr)
    throw std::invalid_argument(path +
                                ": steering is not supported under TP=2");
  const std::string model(traits().display_name());
  // Custom stages can replace the writes steering edits; a Hadamard-folded
  // residual basis is rotated away from the file's directions.
  if (!builtin_traversal_)
    throw std::invalid_argument(
        path + ": " + model +
        " steering requires the built-in GGUF weights and stages");
  if (weights_->hadamard_folded)
    throw std::invalid_argument(path + ": Hadamard-folded " + model +
                                " bases are unsupported");
  std::vector<hip::SteeringLayerSites> layers;
  for (std::uint32_t il = 0; il < config().num_layers; ++il)
    layers.push_back({{rocm::Executor::SteerSite(il, false),
                       rocm::Executor::SteerSite(il, true)},
                      rocm::Executor::SteerSite(il, true)});
  auto reg = hip::RegisterDeviceSteering(*lora_model_, path, "qwen4exp",
                                         config().hidden_size, layers, kind);
  reg.mixed_decode = executor_->SupportsMixedSteering(*reg.handle);
  return reg;
}

bool Session::InstallLora(
    std::shared_ptr<const ext::TextLoraSelection> selection) {
  if ((!selection && !session_->lora_) ||
      (session_->lora_ && selection == session_->lora_->selection))
    return false;
  // Install throws before publishing anything, and nothing below throws. An
  // equivalent selection keeps the installed plan, and the frontier stays
  // valid only under its own identity.
  if (!hip::DeviceLoraPlan::Install(
          session_->lora_, session_->retired_lora_, *model_->lora_model_,
          rocm::Executor::LoraSiteCount(model_->config().num_layers),
          std::move(selection), session_->lora_scratch_))
    return false;
  // Sync resets the old frontier before comparing tokens.
  const bool invalidated = !tokens_.empty();
  if (invalidated)
    valid_ = false;
  // A restored snapshot skips Sync: drop what this request learned under the
  // previous selection.
  copy_rows_ = 0;
  copy_streak_ = 0;
  copy_trust_ = 1.0F;
  copied_ = false;
  ResetSampledDraftPolicy();
  return invalidated;
}

std::span<const std::uint8_t> Session::LoraIdentity() const noexcept {
  if (!session_->lora_)
    return {};
  return session_->lora_->identity;
}

MtpBatchController& Session::BatchPolicy() const {
  return session_->lora_ ? *model_->adapted_batch_policy_->For(LoraIdentity())
                         : model_->batch_policy_;
}

Dflash2Calibration& Session::D2Calibration() {
  return session_->lora_ ? d2_adapted_->For(LoraIdentity())->cal : d2_cal_;
}

Dflash2Calibration& Session::D2ChainCalibration() {
  return session_->lora_ ? d2_adapted_->For(LoraIdentity())->chain_cal
                         : d2_chain_cal_;
}

Dflash2Rate& Session::D2Rate() {
  return session_->lora_ ? d2_adapted_->For(LoraIdentity())->rate : d2_rate_;
}

}  // namespace gufo::models::qwen4exp
