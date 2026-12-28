// Host-only LoRA site table of the NemoChonk trunk. This file does not depend
// on HIP so the CPU tests can check it without a device.
#include <string>
#include <string_view>

#include "src/models/nemochonk_nano/nemochonk_lora.hpp"

namespace gufo::models::nemochonk {

std::vector<lora::TextSite> LoraSites(const Config& config) {
  std::vector<lora::TextSite> sites;
  sites.reserve(config.n_layers * 12);
  const auto add = [&](std::uint32_t layer, LoraSlot slot,
                       std::string_view leaf, std::uint64_t inputs,
                       std::uint64_t outputs) {
    sites.push_back({"blk." + std::to_string(layer) + "." + std::string(leaf),
                     LoraSite(layer, slot), lora::TextLayout::Dense, inputs,
                     outputs});
  };
  for (std::uint32_t il = 0; il < config.n_layers; ++il) {
    const BlockKind kind = config.blocks.at(il);
    if (kind.mixer == Mixer::kGdp) {
      // GDP projects the hidden state into q, k, v and the output gate in one
      // fused matrix; each trained projection is a slice of its rows.
      add(il, LoraSlot::kAttnQ, "attn_q.weight", Config::kEmbd, Config::kGdpQ);
      add(il, LoraSlot::kAttnK, "attn_k.weight", Config::kEmbd, Config::kGdpK);
      add(il, LoraSlot::kAttnV, "attn_v.weight", Config::kEmbd, Config::kGdpV);
      add(il, LoraSlot::kAttnGate, "attn_gate.weight", Config::kEmbd,
          Config::kGdpInner);
      add(il, LoraSlot::kSsmAlpha, "ssm_alpha.weight", Config::kEmbd,
          Config::kGdpHeads);
      add(il, LoraSlot::kSsmBeta, "ssm_beta.weight", Config::kEmbd,
          Config::kGdpBeta);
      add(il, LoraSlot::kMixerOut, "attn_output.weight", Config::kGdpInner,
          Config::kEmbd);
    } else {
      // Sparse MQA keeps q, k and v in one fused projection as well.
      add(il, LoraSlot::kAttnQ, "attn_q.weight", Config::kEmbd, Config::kQ);
      add(il, LoraSlot::kAttnK, "attn_k.weight", Config::kEmbd,
          Config::kHeadDim);
      add(il, LoraSlot::kAttnV, "attn_v.weight", Config::kEmbd,
          Config::kHeadDim);
      add(il, LoraSlot::kMixerOut, "attn_output.weight", Config::kQ,
          Config::kEmbd);
    }
    if (kind.ffn == Ffn::kDense) {
      add(il, LoraSlot::kFfnUp, "ffn_up.weight", Config::kEmbd,
          Config::kDenseFf);
      add(il, LoraSlot::kFfnDown, "ffn_down.weight", Config::kDenseFf,
          Config::kEmbd);
    } else if (kind.ffn == Ffn::kMoe) {
      add(il, LoraSlot::kFfnUpShexp, "ffn_up_shexp.weight", Config::kEmbd,
          Config::kExpertFf);
      add(il, LoraSlot::kFfnDownShexp, "ffn_down_shexp.weight",
          Config::kExpertFf, Config::kEmbd);
      add(il, LoraSlot::kLatentDown, "ffn_latent_down.weight", Config::kEmbd,
          Config::kLatent);
      add(il, LoraSlot::kLatentUp, "ffn_latent_up.weight", Config::kLatent,
          Config::kEmbd);
      sites.push_back({"blk." + std::to_string(il) + ".ffn_up_exps.weight",
                       LoraSite(il, LoraSlot::kFfnUpExps),
                       lora::TextLayout::ExpertStack, Config::kLatent,
                       Config::kExpertFf, Config::kExperts});
      sites.push_back({"blk." + std::to_string(il) + ".ffn_down_exps.weight",
                       LoraSite(il, LoraSlot::kFfnDownExps),
                       lora::TextLayout::ExpertStack, Config::kExpertFf,
                       Config::kLatent, Config::kExperts});
    }
  }
  // The target head and input embedding. The MTP sidecar has its own stock
  // head and stock embedding; only the trunk applies these updates.
  sites.push_back({"output.weight", LoraOutputSite(config.n_layers),
                   lora::TextLayout::Dense, Config::kEmbd, Config::kVocab});
  sites.push_back({"token_embd.weight", LoraEmbeddingSite(config.n_layers),
                   lora::TextLayout::Embedding, Config::kVocab, Config::kEmbd});
  return sites;
}

}  // namespace gufo::models::nemochonk
