#include "src/models/qwen/hip/lora.hpp"

#include <algorithm>
#include <gufo/ext/experimental/text_lora.hpp>
#include <stdexcept>
#include <string>

#include "src/families/qwen/config/hadamard_metadata.hpp"
#include "src/models/qwen/hip/executor.hpp"

namespace gufo::hip {
namespace {
std::vector<lora::TextSite> Sites(const QwenGpuModel& model,
                                  const std::string& path) {
  const auto& c = model.GetConfig();
  const auto& reader = model.Reader();
  if (std::ranges::any_of(models::qwen::kHadamardMetadataKeys, [&](auto key) {
        return reader.FindMetadata(key) != nullptr;
      }))
    throw std::invalid_argument(path +
                                ": Hadamard-folded Qwen base is unsupported");
  std::vector<lora::TextSite> sites;
  const std::uint64_t hidden = c.hidden_size;
  for (std::uint32_t i = 0; i < c.num_layers; ++i) {
    const std::string prefix = "blk." + std::to_string(i) + ".";
    auto declare = [&](LoraSlot slot, std::initializer_list<const char*> names,
                       std::uint64_t inputs, std::uint64_t outputs) {
      for (const auto name : names) {
        auto tensor = reader.FindTensor(prefix + name);
        if (!tensor)
          continue;
        const auto& d = tensor->dimensions;
        if (d.size() != 2 || d[0] != inputs || d[1] != outputs ||
            !std::in_range<std::uint32_t>(inputs) ||
            !std::in_range<std::uint32_t>(outputs) || inputs % 4 || outputs % 4)
          throw std::invalid_argument(
              path + ": " + prefix + name +
              " requires aligned dense projection dimensions");
        sites.push_back({prefix + name, LoraSite(i, slot),
                         lora::TextLayout::Dense, inputs, outputs});
        return;
      }
      throw std::invalid_argument(path + ": " + prefix + *names.begin() +
                                  " projection is missing");
    };
    if (model.GetWeights().layers[i].is_full_attention) {
      const std::uint64_t kv =
          static_cast<std::uint64_t>(c.num_key_value_heads) * c.head_dim;
      // attn_q carries each head's query and output gate, interleaved.
      declare(kLoraAttnQ, {"attn_q.weight", "wq.weight"}, hidden,
              2 * c.AttentionSize());
      declare(kLoraAttnK, {"attn_k.weight", "wk.weight"}, hidden, kv);
      declare(kLoraAttnV, {"attn_v.weight", "wv.weight"}, hidden, kv);
      declare(kLoraMixerOut,
              {"attn_output.weight", "attn_out.weight", "wo.weight"},
              c.AttentionSize(), hidden);
    } else {
      declare(kLoraSsmQkv, {"attn_qkv.weight", "wqkv.weight"}, hidden,
              c.SsmQkvSize());
      declare(kLoraSsmGate, {"attn_gate.weight", "wqkv_gate.weight"}, hidden,
              c.ssm_inner_size);
      declare(kLoraSsmAlpha, {"ssm_alpha.weight"}, hidden,
              c.ssm_time_step_rank);
      declare(kLoraSsmBeta, {"ssm_beta.weight"}, hidden, c.ssm_time_step_rank);
      declare(kLoraMixerOut, {"ssm_out.weight"}, c.ssm_inner_size, hidden);
    }
    declare(kLoraFfnGate, {"ffn_gate.weight"}, hidden, c.intermediate_size);
    declare(kLoraFfnUp, {"ffn_up.weight"}, hidden, c.intermediate_size);
    declare(kLoraFfnDown, {"ffn_down.weight"}, c.intermediate_size, hidden);
  }
  return sites;
}
}  // namespace

ext::TextLoraRegistration RegisterQwenLora(const QwenGpuModel& model,
                                           const std::string& path) {
  const auto sites = Sites(model, path);
  return RegisterDeviceLora(
      model.LoraModel(), path,
      model.Reader().GetMetadataString("general.architecture").value_or(""),
      sites, models::qwen::kHadamardMetadataKeys);
}

ext::TextLoraRegistration RegisterQwenSteering(const QwenGpuModel& model,
                                               const std::string& path,
                                               ext::TextAdapterKind kind) {
  // The site list rejects Hadamard-folded bases, whose residual basis is
  // rotated, and checks every layer's write projections.
  (void)Sites(model, path);
  const auto& c = model.GetConfig();
  std::vector<SteeringLayerSites> layers;
  for (std::uint32_t l = 0; l < c.num_layers; ++l)
    layers.push_back({{LoraSite(l, kLoraMixerOut), LoraSite(l, kLoraFfnDown)},
                      LoraSite(l, kLoraFfnDown)});
  return RegisterDeviceSteering(
      model.LoraModel(), path,
      model.Reader().GetMetadataString("general.architecture").value_or(""),
      c.hidden_size, layers, kind);
}

bool QwenGpuExecutor::InstallLora(
    std::shared_ptr<const ext::TextLoraSelection> selection) {
  if (!lora_ && !selection)
    return false;
  const bool changed = DeviceLoraPlan::Install(
      lora_, retired_lora_, model_->LoraModel(),
      kLoraSlots * model_->GetConfig().num_layers, std::move(selection),
      {arena_.state_->data<float>(QwenGpuArena::LoraScratchId(arena_.config_)),
       kLoraScratchFloats});
  // A steering-only plan takes the stock (capturable) decode step.
  forward_token_ = lora_ && !lora_->SteeringOnly() ? &ForwardTokenImpl<true>
                                                   : &ForwardTokenImpl<false>;
  stock_batch_model_ = lora_ ? nullptr : model_.get();
  return changed;
}
}  // namespace gufo::hip
