#include "src/families/qwen/qwen4exp_engine/dflash2_metadata.hpp"

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "tests/fixtures/gguf_builder.hpp"

namespace {
using gufo::models::qwen4exp::Dflash2;
using gufo::models::qwen4exp::Dflash2Metadata;

void Require(bool ok, const char* message) {
  if (!ok)
    throw std::runtime_error(message);
}

struct Fixture {
  bool flash_next = false;
  std::optional<std::string_view> feature = "hc_mixed";
  std::optional<bool> causal = true;
  std::optional<float> theta = 500000.f;
  std::vector<std::int32_t> layers = {20, 24, 28, 32, 36};
  int block = 8;
  std::optional<int> mask = 123;
};

Dflash2Metadata Resolve(const Fixture& f, int width = 2048) {
  gufo::test_fixture::GgufBuilder b;
  b.AddMetadataString("general.architecture", "dflash");
  b.AddTensor("selector_hidden.weight", {1}, gufo::core::GgmlType::kF32, 0);
  b.AddMetadataUint32("dflash.embedding_length", f.flash_next ? 2560 : 2048);
  b.AddMetadataUint32("dflash.attention.head_count", f.flash_next ? 32 : 16);
  b.AddMetadataUint32("dflash.attention.head_count_kv", f.flash_next ? 8 : 2);
  b.AddMetadataUint32("dflash.feed_forward_length", f.flash_next ? 7680 : 6144);
  b.AddMetadataUint32("dflash.block_count", 5);
  b.AddMetadataUint32("dflash.block_size", f.block);
  b.AddMetadataUint32("dflash.conv_kernel_size", 2);
  b.AddMetadataUint32("dflash.conv_group_size", 16);
  b.AddMetadataUint32("dflash.selector_rank", 256);
  b.AddMetadataUint32("dflash.selector_top_k", 16);
  b.AddMetadataUint32("dflash.attention.sliding_window", 2048);
  if (f.flash_next)
    b.AddMetadataArray<std::uint32_t>("dflash.target_layers",
                                      gufo::core::GgufValueType::kUint32,
                                      {6, 16, 26, 36, 46});
  else
    b.AddMetadataInt32Array("dflash.target_layers", f.layers);
  if (f.feature)
    b.AddMetadataString("dflash.target_feature", *f.feature);
  if (f.causal)
    b.AddMetadataBool("dflash.attention.causal", *f.causal);
  if (f.theta)
    b.AddMetadataFloat32("dflash.rope.freq_base", *f.theta);
  if (f.mask)
    b.AddMetadataInt32("tokenizer.ggml.mask_token_id", *f.mask);
  const auto bytes = b.Build(4);
  std::string error;
  const auto reader =
      gufo::core::GgufReader::OpenMemory(bytes.data(), bytes.size(), &error);
  Require(reader != nullptr, error.c_str());
  return ResolveDflash2Metadata(
      *reader, Dflash2::Target{.width = width, .layers = 48, .vocab = 256});
}

void Reject(const Fixture& f, std::string_view expected, int width = 2048) {
  try {
    Resolve(f, width);
  } catch (const std::runtime_error& e) {
    if (e.what() == expected)
      return;
    throw;
  }
  throw std::runtime_error("expected rejection: " + std::string(expected));
}
}  // namespace

int main() {
  const auto mixed = Resolve({});
  Require(mixed.Info() ==
              "event=dflash2_load target_feature=hc_mixed causal=true "
              "rope_theta=500000 target_layers=20,24,28,32,36 width=2048 "
              "block=8 mask_id=123 defaulted=none",
          "mixed config");
  Require(mixed.Warning().empty(), "unexpected mixed warning");

  Fixture flash{.flash_next = true,
                .feature = "stream_mean",
                .causal = false,
                .theta = 10000.f};
  const auto mean = Resolve(flash, 2560);
  Require(mean.feature == Dflash2::Feature::kStreamMean && !mean.causal &&
              mean.target_layers.back() == 46 && mean.Warning().empty(),
          "explicit legacy values");

  Fixture missing{.feature = {}, .causal = {}, .theta = {}};
  const auto defaults = Resolve(missing);
  Require(defaults.Info() ==
              "event=dflash2_load target_feature=stream_mean causal=false "
              "rope_theta=10000 target_layers=20,24,28,32,36 width=2048 "
              "block=8 mask_id=123 defaulted=dflash.target_feature,"
              "dflash.attention.causal,dflash.rope.freq_base",
          "legacy defaults");
  Require(defaults.Warning() ==
              "event=dflash2_defaults defaulted=dflash.target_feature,"
              "dflash.attention.causal,dflash.rope.freq_base "
              "causal=false rope_theta=10000 "
              "dflash.target_feature defaults to stream_mean. Mixed-feature "
              "qwen4-35b-a3b drafters need dflash.target_feature=hc_mixed or "
              "draft acceptance can drop.",
          "mixed feature warning");
  missing.flash_next = true;
  const auto legacy = Resolve(missing, 2560);
  Require(legacy.feature == Dflash2::Feature::kStreamMean && !legacy.causal &&
              legacy.theta == 10000.f &&
              legacy.Warning().find("hc_mixed") == std::string::npos,
          "legacy Flash-Next");
  Require(Resolve({.causal = {}}).Warning() ==
              "event=dflash2_defaults defaulted=dflash.attention.causal "
              "causal=false",
          "only causal defaulted");

  Reject({.feature = "bad"}, "unsupported DFlash2 target feature bad");
  Reject({.block = 4}, "unsupported DFlash2 hyperparameters");
  Reject({}, "DFlash2 width 2048 is not the target's hidden size 2560", 2560);
  for (const auto& ids :
       std::vector<std::vector<std::int32_t>>{{},
                                              {1, 2, 3, 4},
                                              {0, 2, 3, 4, 5},
                                              {1, 2, 2, 4, 5},
                                              {1, 3, 2, 4, 5},
                                              {1, 2, 3, 4, 48}})
    Reject({.layers = ids}, "unsupported DFlash2 target layers");
  Reject({.mask = {}}, "DFlash2 mask token outside the vocabulary");
  Reject({.mask = -1}, "DFlash2 mask token outside the vocabulary");
  Reject({.mask = 256}, "DFlash2 mask token outside the vocabulary");
}
