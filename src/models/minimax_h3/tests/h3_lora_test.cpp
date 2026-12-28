#include "src/models/minimax_h3/h3_lora.hpp"

#include <cstddef>
#include <filesystem>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/models/minimax_h3/tests/lora_file.hpp"
#include "tests/support/temporary_directory.hpp"

namespace {

using gufo::minimax_h3::kDitAttentionWidth;
using gufo::minimax_h3::kDitFeedForwardSize;
using gufo::minimax_h3::kDitHiddenSize;
using gufo::minimax_h3::LoraFile;
using gufo::minimax_h3::LoraSet;
using gufo::minimax_h3::QkvCheckpointRow;
using gufo::minimax_h3::test::LoraTensor;
using gufo::minimax_h3::test::WriteLora;

int failures = 0;

void Expect(bool condition, std::string_view what) {
  if (!condition) {
    std::cerr << "FAILED: " << what << '\n';
    ++failures;
  }
}

bool Contains(std::string_view text, std::string_view part) {
  return text.find(part) != std::string_view::npos;
}

float One(std::size_t) {
  return 1.0F;
}

// A rank-1 update of `module`, whose weight has `rows` rows of `columns`.
std::vector<LoraTensor> Pair(const std::string& module, int rows, int columns) {
  return {{module + ".lora_down.weight", {1, columns}, One},
          {module + ".lora_up.weight", {rows, 1}, One}};
}

// ComfyUI keeps the query rows of all heads, then the key rows, then the value
// rows. The checkpoint keeps the three together for each head.
void QkvRows() {
  constexpr std::size_t kWidth = kDitAttentionWidth;
  static_assert(QkvCheckpointRow(0) == 0);
  static_assert(QkvCheckpointRow(127) == 127);
  static_assert(QkvCheckpointRow(128) == 384);           // query of head 1
  static_assert(QkvCheckpointRow(kWidth) == 128);        // key of head 0
  static_assert(QkvCheckpointRow(2 * kWidth) == 256);    // value of head 0
  static_assert(QkvCheckpointRow(kWidth + 130) == 514);  // key of head 1
  static_assert(QkvCheckpointRow(3 * kWidth - 1) == 3 * kWidth - 1);
  std::vector<bool> taken(3 * kWidth);
  for (std::size_t row = 0; row < taken.size(); ++row) {
    const std::size_t target = QkvCheckpointRow(row);
    if (target >= taken.size() || taken[target]) {
      Expect(false, "the QKV rows map one to one");
      return;
    }
    taken[target] = true;
  }
}

void AcceptedNames(const std::filesystem::path& directory) {
  const auto path = directory / "names.safetensors";
  struct Case {
    std::string module;
    std::string target;
    int rows;
    int columns;
  };
  const std::vector<Case> cases = {
      {"diffusion_model.blocks.0.attn.qkv_proj",
       "blocks.0.attn.qkv_proj.weight", 3 * kDitAttentionWidth, kDitHiddenSize},
      {"blocks.49.attn.out_proj", "blocks.49.attn.out_proj.weight",
       kDitHiddenSize, kDitAttentionWidth},
      {"base_model.model.blocks.7.mlp.fc1", "blocks.7.mlp.fc1.weight",
       2 * kDitFeedForwardSize, kDitHiddenSize},
      {"lora_unet_blocks_3_mlp_fc2", "blocks.3.mlp.fc2.weight", kDitHiddenSize,
       kDitFeedForwardSize},
      {"diffusion_model.blocks.12.adaln_proj.linear",
       "blocks.12.adaln_proj.linear.weight", 96768, 2688},
      {"diffusion_model.token_refiner.blocks.1.attn.qkv_proj",
       "token_refiner.blocks.1.attn.qkv_proj.weight", 3 * kDitAttentionWidth,
       kDitHiddenSize},
      {"diffusion_model.final_layer.adaln_proj.linear",
       "final_layer.adaln_proj.linear.weight", 10752, 2688},
  };
  for (const Case& name : cases) {
    WriteLora(path, Pair(name.module, name.rows, name.columns));
    std::string error;
    const auto set = LoraSet::Load(std::vector<LoraFile>{{path, 0.5F}}, &error);
    Expect(set.has_value(), name.module + ": " + error);
    if (set) {
      const auto terms = set->TermsFor(name.target);
      Expect(terms.size() == 1 && terms[0].strength == 0.5F &&
                 terms[0].patch->rows == name.rows &&
                 terms[0].patch->cols == name.columns,
             name.module + " changes " + name.target);
      Expect(set->TermsFor("blocks.1.mlp.fc1.weight").empty(),
             "other tensors keep their values");
    }
  }
}

// The updates of one tensor apply in file order.
void FileOrder(const std::filesystem::path& directory) {
  const std::string module = "diffusion_model.blocks.0.mlp.fc2";
  const auto first = directory / "first.safetensors";
  const auto second = directory / "second.safetensors";
  auto tensors = Pair(module, kDitHiddenSize, kDitFeedForwardSize);
  WriteLora(first, tensors);
  tensors.push_back({module + ".alpha", {1}, [](std::size_t) { return 4.0F; }});
  WriteLora(second, tensors);
  std::string error;
  std::optional<LoraSet> set = LoraSet::Load(
      std::vector<LoraFile>{{second, 2.0F}, {first, -1.0F}, {second, 0.0F}},
      &error);
  Expect(set.has_value(), error);
  if (set) {
    // Moving a set keeps its terms.
    const LoraSet moved = std::move(*set);
    const auto terms = moved.TermsFor("blocks.0.mlp.fc2.weight");
    Expect(terms.size() == 3 && terms[0].strength == 2.0F &&
               terms[0].patch->scale == 4.0F && terms[1].strength == -1.0F &&
               terms[1].patch->scale == 1.0F && terms[2].strength == 0.0F,
           "the terms keep the file order");
  }
  const auto none = LoraSet::Load({}, &error);
  Expect(none && none->TermsFor("blocks.0.mlp.fc2.weight").empty(),
         "no files change nothing");
}

void Refusals(const std::filesystem::path& directory) {
  const auto path = directory / "refused.safetensors";
  const auto refuse = [&](const std::vector<LoraTensor>& tensors,
                          std::string_view reason, float strength = 1.0F) {
    WriteLora(path, tensors);
    std::string error;
    const auto set =
        LoraSet::Load(std::vector<LoraFile>{{path, strength}}, &error);
    Expect(!set && Contains(error, reason) &&
               Contains(error, "refused.safetensors"),
           "expected '" + std::string(reason) + "', got '" + error + "'");
  };
  const std::string module = "diffusion_model.blocks.0.attn.out_proj";
  const auto pair = Pair(module, kDitHiddenSize, kDitAttentionWidth);
  refuse(pair, "strength is not finite",
         std::numeric_limits<float>::quiet_NaN());
  for (const char* name :
       {"transformer_blocks.0.attn.to_q",
        "transformer.transformer_blocks.0.attn.to_out.0",
        "token_refiner.refiner_blocks.0.attn.to_k", "norm_out.linear",
        "lora_unet_transformer_blocks_0_attn_to_v"}) {
    refuse(Pair(name, kDitHiddenSize, kDitAttentionWidth),
           "diffusers module names are unsupported");
  }
  for (const char* name :
       {"diffusion_model.blocks.50.attn.out_proj",
        "diffusion_model.condition_proj",
        "diffusion_model.token_refiner.blocks.0.adaln_proj.linear"}) {
    refuse(Pair(name, kDitHiddenSize, kDitAttentionWidth),
           "can only change the transformer blocks");
  }
  refuse(Pair(module, kDitHiddenSize - 1, kDitAttentionWidth),
         "does not match base");
  refuse({{module + ".diff", {kDitHiddenSize, kDitAttentionWidth}, One}},
         "weight differences are unsupported");
  auto dora = pair;
  dora.push_back({module + ".dora_scale", {kDitHiddenSize, 1}, One});
  refuse(dora, "DoRA updates are unsupported");
  auto infinite = pair;
  infinite[0].value = [](std::size_t) {
    return std::numeric_limits<float>::infinity();
  };
  refuse(infinite, "non-finite value");
  std::string error;
  Expect(!LoraSet::Load(
             std::vector<LoraFile>{{directory / "absent.safetensors", 1.0F}},
             &error) &&
             Contains(error, "cannot open"),
         "an absent file is an error: " + error);
}

}  // namespace

int main() {
  const TemporaryDirectory directory("gufo-h3-lora");
  QkvRows();
  AcceptedNames(directory.path());
  FileOrder(directory.path());
  Refusals(directory.path());
  if (failures == 0) {
    std::cout << "MiniMax H3 LoRA files: ok\n";
  }
  return failures == 0 ? 0 : 1;
}
