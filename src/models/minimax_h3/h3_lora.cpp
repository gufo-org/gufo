#include "src/models/minimax_h3/h3_lora.hpp"

#include <cmath>
#include <exception>
#include <stdexcept>
#include <utility>

namespace gufo::minimax_h3 {
namespace {

constexpr std::size_t kRefinerBlocks = 2;
// An AdaLN projection reads the time embedding and writes the shift, scale and
// gate values of a block for each modality, or the shift and scale of the last
// layer.
constexpr int kTimeWidth = 2688;
constexpr int kBlockModulationWidth = 3 * kDitModulationSlots * kDitHiddenSize;
constexpr int kFinalModulationWidth = 2 * kDitHiddenSize;

using Shapes = std::map<std::string, std::vector<int>, std::less<>>;

// Shape of every weight a LoRA can change, by module name.
Shapes ModuleShapes() {
  constexpr int kHidden = kDitHiddenSize;
  constexpr int kAttention = kDitAttentionWidth;
  constexpr int kFeedForward = kDitFeedForwardSize;
  Shapes shapes;
  const auto add_block = [&](const std::string& block) {
    shapes[block + "attn.qkv_proj"] = {kAttention * 3, kHidden};
    shapes[block + "attn.out_proj"] = {kHidden, kAttention};
    shapes[block + "mlp.fc1"] = {kFeedForward * 2, kHidden};
    shapes[block + "mlp.fc2"] = {kHidden, kFeedForward};
  };
  for (std::size_t index = 0; index < kDitBlocks; ++index) {
    const std::string block = "blocks." + std::to_string(index) + ".";
    add_block(block);
    shapes[block + "adaln_proj.linear"] = {kBlockModulationWidth, kTimeWidth};
  }
  for (std::size_t index = 0; index < kRefinerBlocks; ++index) {
    add_block("token_refiner.blocks." + std::to_string(index) + ".");
  }
  shapes["final_layer.adaln_proj.linear"] = {kFinalModulationWidth, kTimeWidth};
  return shapes;
}

std::string UnknownModule(std::string_view module) {
  for (const std::string_view prefix :
       {"transformer_blocks.", "token_refiner.refiner_blocks.", "norm_out.",
        "lora_unet_transformer_blocks_",
        "lora_unet_token_refiner_refiner_blocks_"}) {
    if (module.starts_with(prefix)) {
      return "diffusers module names are unsupported; use the ComfyUI version "
             "of this LoRA";
    }
  }
  return "MiniMax H3 LoRAs can only change the transformer blocks, the token "
         "refiner and the AdaLN projections";
}

lora::Schema LoraSchema() {
  lora::Schema schema;
  Shapes weights;
  for (const auto& [module, shape] : ModuleShapes()) {
    const std::string weight = module + ".weight";
    schema.modules.emplace(module, std::vector<lora::Slice>{{weight}});
    weights.emplace(weight, shape);
  }
  schema.base = [weights = std::move(weights)](std::string_view name) {
    const auto found = weights.find(name);
    return found == weights.end() ? std::vector<int>{} : found->second;
  };
  schema.prefixes = {"diffusion_model.", "base_model.model.", "transformer."};
  schema.unknown = UnknownModule;
  return schema;
}

}  // namespace

std::optional<LoraSet> LoraSet::Load(std::span<const LoraFile> files,
                                     std::string* error) {
  try {
    const lora::Schema schema = LoraSchema();
    LoraSet set;
    set.adapters_.reserve(files.size());
    for (const LoraFile& file : files) {
      if (!std::isfinite(file.strength)) {
        throw std::runtime_error(file.path.string() +
                                 ": LoRA strength is not finite");
      }
      const lora::Adapter& adapter =
          set.adapters_.emplace_back(file.path, schema);
      for (const lora::Patch& patch : adapter.patches()) {
        if (patch.rank == 0 || patch.magnitude.data != nullptr) {
          throw std::runtime_error(
              file.path.string() + ": " + patch.target +
              (patch.rank == 0 ? ": weight differences" : ": DoRA updates") +
              " are unsupported for MiniMax H3; use a plain LoRA");
        }
        set.terms_[patch.target].push_back({&patch, file.strength});
      }
    }
    return set;
  } catch (const std::exception& failure) {
    if (error != nullptr) {
      *error = failure.what();
    }
    return std::nullopt;
  }
}

std::span<const lora::Term> LoraSet::TermsFor(std::string_view tensor) const {
  const auto found = terms_.find(tensor);
  return found == terms_.end() ? std::span<const lora::Term>{}
                               : std::span<const lora::Term>(found->second);
}

}  // namespace gufo::minimax_h3
