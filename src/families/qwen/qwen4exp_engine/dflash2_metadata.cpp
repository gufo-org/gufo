#include "src/families/qwen/qwen4exp_engine/dflash2_metadata.hpp"

#include <gufo/ext/gguf_reader.hpp>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace gufo::models::qwen4exp {
namespace {
constexpr std::string_view kFeature = "dflash.target_feature";
constexpr std::string_view kCausal = "dflash.attention.causal";
constexpr std::string_view kTheta = "dflash.rope.freq_base";
}  // namespace

Dflash2Metadata ResolveDflash2Metadata(const core::GgufReader& r,
                                       const Dflash2::Target& target) {
  if (r.GetMetadataString("general.architecture").value_or("") != "dflash")
    throw std::runtime_error("not a DFlash GGUF");
  if (!r.FindTensor("selector_hidden.weight"))
    throw std::runtime_error("not a DFlash2 GGUF (no candidate selector)");

  Dflash2Metadata spec{};
  const auto feature = r.GetMetadataString(kFeature).value_or("");
  if (feature == "hc_mixed")
    spec.feature = Dflash2::Feature::kMixedRead;
  else if (!feature.empty() && feature != "stream_mean")
    throw std::runtime_error("unsupported DFlash2 target feature " +
                             std::string(feature));

  const auto causal = r.GetMetadataBool(kCausal);
  const auto theta = r.GetMetadataFloat32(kTheta);
  spec.causal = causal.value_or(false);
  spec.theta = theta.value_or(1e4f);
  spec.eps = r.GetMetadataFloat32("dflash.attention.layer_norm_rms_epsilon")
                 .value_or(1e-6f);
  spec.softcap =
      r.GetMetadataFloat32("dflash.final_logit_softcapping").value_or(0.f);
  spec.default_feature = feature.empty();
  spec.default_causal = !causal;
  spec.default_theta = !theta;

  auto dim = [&](const char* key) {
    return static_cast<int>(r.GetMetadataUint32(key).value_or(0));
  };
  spec.shape = {.embd = dim("dflash.embedding_length"),
                .heads = dim("dflash.attention.head_count"),
                .kv_heads = dim("dflash.attention.head_count_kv"),
                .ff = dim("dflash.feed_forward_length")};
  if (dim("dflash.block_count") != Dflash2::kLayers ||
      !d2::KnownShape(spec.shape) || dim("dflash.block_size") != d2::kBlock ||
      dim("dflash.conv_kernel_size") != 2 ||
      dim("dflash.conv_group_size") != 16 ||
      dim("dflash.selector_rank") != d2::kRank ||
      dim("dflash.selector_top_k") != d2::kTopK ||
      dim("dflash.attention.sliding_window") !=
          static_cast<int>(Dflash2::kWindow))
    throw std::runtime_error("unsupported DFlash2 hyperparameters");
  const int width = spec.shape.embd;
  if (width != target.width)
    throw std::runtime_error("DFlash2 width " + std::to_string(width) +
                             " is not the target's hidden size " +
                             std::to_string(target.width));

  // llama.cpp stores the layer whose input follows each checkpoint layer.
  auto read_layers = [&](const auto& ids) {
    if (ids.size() != spec.target_layers.size())
      return false;
    for (std::size_t i = 0; i < ids.size(); ++i) {
      if (ids[i] < 1 || std::cmp_greater_equal(ids[i], target.layers) ||
          (i > 0 && ids[i] <= ids[i - 1]))
        return false;
      spec.target_layers[i] = static_cast<std::uint32_t>(ids[i]);
    }
    return true;
  };
  bool ok = false;
  if (const auto* m = r.FindMetadata("dflash.target_layers")) {
    if (const auto* v = std::get_if<std::vector<std::uint64_t>>(&m->value))
      ok = read_layers(*v);
    else if (const auto* vi = std::get_if<std::vector<std::int64_t>>(&m->value))
      ok = read_layers(*vi);
  }
  if (!ok)
    throw std::runtime_error("unsupported DFlash2 target layers");

  const auto mask = r.GetMetadataUint32("tokenizer.ggml.mask_token_id");
  if (!mask || std::cmp_greater_equal(*mask, target.vocab))
    throw std::runtime_error("DFlash2 mask token outside the vocabulary");
  spec.mask_id = static_cast<int>(*mask);
  if (target.vocab % 16 != 0)
    throw std::runtime_error("target vocabulary not a multiple of 16");
  return spec;
}

std::string Dflash2Metadata::Defaulted() const {
  std::string keys;
  auto append = [&](std::string_view key) {
    if (!keys.empty())
      keys += ',';
    keys += key;
  };
  if (default_feature)
    append(kFeature);
  if (default_causal)
    append(kCausal);
  if (default_theta)
    append(kTheta);
  return keys.empty() ? "none" : keys;
}

std::string Dflash2Metadata::Info() const {
  std::ostringstream line;
  line.imbue(std::locale::classic());
  line << "event=dflash2_load target_feature="
       << (feature == Dflash2::Feature::kMixedRead ? "hc_mixed" : "stream_mean")
       << " causal=" << std::boolalpha << causal << " rope_theta=" << theta
       << " target_layers=";
  for (std::size_t i = 0; i < target_layers.size(); ++i)
    line << (i ? "," : "") << target_layers[i];
  line << " width=" << shape.embd << " block=" << d2::kBlock
       << " mask_id=" << mask_id << " defaulted=" << Defaulted();
  return line.str();
}

std::string Dflash2Metadata::Warning() const {
  if (!default_feature && !default_causal && !default_theta)
    return {};
  std::string line = "event=dflash2_defaults defaulted=" + Defaulted();
  if (default_causal)
    line += " causal=false";
  if (default_theta)
    line += " rope_theta=10000";
  if (default_feature) {
    line += " dflash.target_feature defaults to stream_mean.";
    if (shape.embd == d2::kQwen4Shape.embd)
      line +=
          " Mixed-feature qwen4-35b-a3b drafters need "
          "dflash.target_feature=hc_mixed or draft acceptance can drop.";
  }
  return line;
}

}  // namespace gufo::models::qwen4exp
