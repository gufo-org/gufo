#include "src/models/minimax_h3/lora.hpp"

#include <cmath>
#include <cstdlib>
#include <exception>
#include <string>
#include <utility>

namespace gufo::minimax_h3 {
namespace {

constexpr std::string_view kPrefixes[] = {
    "diffusion_model.",
    "base_model.model.",
    "transformer.",
};

constexpr std::string_view kDitBlockModules[] = {
    "attn.qkv_proj",
    "attn.out_proj",
    "mlp.fc1",
    "mlp.fc2",
    "adaln_proj.linear",
};

constexpr std::string_view kRefinerBlockModules[] = {
    "attn.qkv_proj",
    "attn.out_proj",
    "mlp.fc1",
    "mlp.fc2",
};

constexpr std::string_view kGlobalModules[] = {
    "final_layer.adaln_proj.linear",
};

lora::Schema BuildMinimaxH3Schema(const ModelInventory& inventory) {
  lora::Schema schema;
  schema.base = [&inventory](std::string_view name) -> std::vector<int> {
    const TensorDescriptor* desc = inventory.FindTensor(name);
    if (desc == nullptr) {
      return {};
    }
    std::vector<int> shape;
    shape.reserve(desc->shape.size());
    for (const std::int64_t dim : desc->shape) {
      shape.push_back(static_cast<int>(dim));
    }
    return shape;
  };
  schema.prefixes.assign(std::begin(kPrefixes), std::end(kPrefixes));

  const auto whole = [](const std::string& module) {
    return std::vector<lora::Slice>{{module + ".weight"}};
  };

  for (int block = 0; block < 50; ++block) {
    const std::string prefix = "blocks." + std::to_string(block) + ".";
    for (const std::string_view mod : kDitBlockModules) {
      const std::string full = prefix + std::string(mod);
      schema.modules.emplace(full, whole(full));
    }
  }
  for (int block = 0; block < 2; ++block) {
    const std::string prefix =
        "token_refiner.blocks." + std::to_string(block) + ".";
    for (const std::string_view mod : kRefinerBlockModules) {
      const std::string full = prefix + std::string(mod);
      schema.modules.emplace(full, whole(full));
    }
  }
  for (const std::string_view mod : kGlobalModules) {
    const std::string full(mod);
    schema.modules.emplace(full, whole(full));
  }

  schema.unknown = [](std::string_view module) -> std::string {
    return "not a supported MiniMax H3 transformer module: " +
           std::string(module);
  };
  return schema;
}

}  // namespace

std::optional<LoraSpec> ParseLoraSpec(std::string_view spec,
                                      std::string* error) {
  if (spec.empty()) {
    if (error != nullptr) {
      *error = "empty --lora specification";
    }
    return std::nullopt;
  }
  std::string_view path_part = spec;
  float strength = 1.0F;
  const std::size_t colon = spec.rfind(':');
  if (colon != std::string_view::npos && colon > 0 &&
      colon + 1 < spec.size()) {
    const std::string tail(spec.substr(colon + 1));
    char* end = nullptr;
    const float parsed = std::strtof(tail.c_str(), &end);
    if (end != tail.c_str() && *end == '\0' && std::isfinite(parsed)) {
      const std::filesystem::path whole_path{std::string(spec)};
      if (!std::filesystem::exists(whole_path)) {
        path_part = spec.substr(0, colon);
        strength = parsed;
      }
    }
  }
  if (path_part.empty()) {
    if (error != nullptr) {
      *error = "missing LoRA file path in --lora specification";
    }
    return std::nullopt;
  }
  return LoraSpec{
      .path = std::filesystem::path(std::string(path_part)),
      .strength = strength,
  };
}

std::optional<LoraSet> LoraSet::Load(const ModelInventory& inventory,
                                     const std::vector<LoraSpec>& specs,
                                     std::string* error) {
  LoraSet set;
  if (specs.empty()) {
    return set;
  }
  const lora::Schema schema = BuildMinimaxH3Schema(inventory);
  try {
    set.adapters_.reserve(specs.size());
    for (const LoraSpec& spec : specs) {
      auto adapter = std::make_unique<lora::Adapter>(spec.path, schema);
      for (const lora::Patch& patch : adapter->patches()) {
        set.by_tensor_[patch.target].push_back(
            lora::Term{.patch = &patch, .strength = spec.strength});
      }
      set.adapters_.push_back(std::move(adapter));
    }
  } catch (const std::exception& exc) {
    if (error != nullptr) {
      *error = std::string("failed to load MiniMax H3 LoRA: ") + exc.what();
    }
    return std::nullopt;
  }
  return set;
}

const std::vector<lora::Term>* LoraSet::TermsFor(
    std::string_view tensor_name) const noexcept {
  const auto it = by_tensor_.find(std::string(tensor_name));
  if (it == by_tensor_.end()) {
    return nullptr;
  }
  return &it->second;
}

}  // namespace gufo::minimax_h3
