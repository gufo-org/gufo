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
  for (std::uint32_t i = 0; i < c.num_layers; ++i) {
    const std::string prefix = "blk." + std::to_string(i) + ".";
    auto declare = [&](std::initializer_list<const char*> names,
                       std::uint64_t inputs) {
      for (const auto name : names) {
        auto tensor = reader.FindTensor(prefix + name);
        if (!tensor)
          continue;
        const auto& d = tensor->dimensions;
        if (d.size() != 2 || d[0] != inputs || d[1] != c.hidden_size ||
            !std::in_range<std::uint32_t>(inputs) || inputs % 4 ||
            c.hidden_size % 4)
          throw std::invalid_argument(
              path + ": " + prefix + name +
              " requires aligned dense projection dimensions");
        sites.push_back({prefix + name,
                         static_cast<std::uint32_t>(sites.size()),
                         lora::TextLayout::Dense, inputs, c.hidden_size});
        return;
      }
      throw std::invalid_argument(path + ": " + prefix + *names.begin() +
                                  " projection is missing");
    };
    if (model.GetWeights().layers[i].is_full_attention)
      declare({"attn_output.weight", "attn_out.weight", "wo.weight"},
              c.AttentionSize());
    else
      declare({"ssm_out.weight"}, c.ssm_inner_size);
    declare({"ffn_down.weight"}, c.intermediate_size);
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
    layers.push_back({{MixerSite(l), DownSite(l)}, DownSite(l)});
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
      2 * model_->GetConfig().num_layers, std::move(selection),
      {arena_.state_->data<float>(QwenGpuArena::kLoraScratch),
       kLoraScratchFloats});
  forward_token_ = lora_ ? &ForwardTokenImpl<true> : &ForwardTokenImpl<false>;
  stock_batch_model_ = lora_ ? nullptr : model_.get();
  return changed;
}
}  // namespace gufo::hip
