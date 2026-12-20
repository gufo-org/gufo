#include "src/models/nemochonk_nano/nemochonk_config.hpp"

#include <cmath>
#include <gufo/ext/gguf_reader.hpp>
#include <optional>
#include <string_view>
#include <variant>

namespace gufo::models::nemochonk {

namespace {

/// An integer array (or a scalar broadcast) of `n` entries.
bool ReadArray(const core::GgufReader& r, std::string_view key, std::size_t n,
               std::vector<std::int64_t>* out) {
  const auto* meta = r.FindMetadata(key);
  if (meta == nullptr)
    return false;
  out->clear();
  if (const auto* s = std::get_if<std::vector<std::int64_t>>(&meta->value)) {
    out->assign(s->begin(), s->end());
  } else if (const auto* u =
                 std::get_if<std::vector<std::uint64_t>>(&meta->value)) {
    for (const auto v : *u)
      out->push_back(static_cast<std::int64_t>(v));
  } else if (const auto* x = std::get_if<std::uint64_t>(&meta->value)) {
    out->assign(n, static_cast<std::int64_t>(*x));
  } else if (const auto* y = std::get_if<std::int64_t>(&meta->value)) {
    out->assign(n, *y);
  } else {
    return false;
  }
  return out->size() == n;
}

bool Fail(std::string* error, std::string m) {
  if (error != nullptr)
    *error = std::move(m);
  return false;
}

bool Expect(const core::GgufReader& r, std::string_view key,
            std::uint64_t value, std::string* error) {
  const auto v = r.GetMetadataUint64(key);
  if (!v || *v != value)
    return Fail(error, "nemochonk: " + std::string(key) + " must be " +
                           std::to_string(value));
  return true;
}

/// The per-block arrays and fixed keys shared by the trunk and the sidecar.
bool ReadCommon(const core::GgufReader& r, std::uint32_t blocks_total,
                std::vector<BlockKind>* kinds, std::string* error) {
  const auto arch = r.GetMetadataString("general.architecture");
  if (!arch || *arch != "nemochonk")
    return Fail(error, "not a nemochonk GGUF");
  struct Key {
    std::string_view name;
    std::uint64_t value;
  };
  static constexpr Key kKeys[] = {
      {"nemochonk.embedding_length", Config::kEmbd},
      {"nemochonk.vocab_size", Config::kVocab},
      {"nemochonk.attention.head_count", Config::kHeads},
      {"nemochonk.attention.key_length", Config::kHeadDim},
      {"nemochonk.attention.value_length", Config::kHeadDim},
      {"nemochonk.expert_count", Config::kExperts},
      {"nemochonk.expert_used_count", Config::kExpertsUsed},
      {"nemochonk.expert_shared_count", 1},
      {"nemochonk.expert_gating_func", 2},  // sigmoid
      {"nemochonk.moe_latent_size", Config::kLatent},
      {"nemochonk.attention.indexer.head_count", Config::kIdxHeads},
      {"nemochonk.attention.indexer.key_length", Config::kIdxDim},
      {"nemochonk.attention.indexer.top_k", Config::kIdxTopK},
      {"nemochonk.ssm.conv_kernel", Config::kGdpConv},
      {"nemochonk.ssm.group_count", Config::kGdpHeads},
      {"nemochonk.ssm.state_size", Config::kGdpKey},
      {"nemochonk.ssm.time_step_rank", Config::kGdpHeads},
      {"nemochonk.ssm.inner_size", Config::kGdpInner},
      {"nemochonk.hyper_connection.count", Config::kStreams},
  };
  for (const auto& k : kKeys)
    if (!Expect(r, k.name, k.value, error))
      return false;
  if (r.FindMetadata("nemochonk.ssm.decay_min") != nullptr)
    return Fail(error, "nemochonk: ssm.decay_min is not supported");
  const auto bias = r.GetMetadataString("nemochonk.router_bias_space");
  if (!bias || *bias != "score")
    return Fail(error, "nemochonk: router_bias_space must be score");
  if (r.GetMetadataBool("nemochonk.expert_weights_norm").value_or(false) !=
      true)
    return Fail(error, "nemochonk: expert_weights_norm must be true");

  std::vector<std::int64_t> kv, ff, ffe;
  if (!ReadArray(r, "nemochonk.attention.head_count_kv", blocks_total, &kv) ||
      !ReadArray(r, "nemochonk.feed_forward_length", blocks_total, &ff) ||
      !ReadArray(r, "nemochonk.expert_feed_forward_length", blocks_total, &ffe))
    return Fail(error, "nemochonk: per-block arrays missing or misshapen");
  kinds->resize(blocks_total);
  for (std::uint32_t i = 0; i < blocks_total; ++i) {
    auto& b = (*kinds)[i];
    if (kv[i] == 0)
      b.mixer = Mixer::kGdp;
    else if (kv[i] == 1)
      b.mixer = Mixer::kMqa;
    else
      return Fail(error, "nemochonk: block " + std::to_string(i) +
                             " has an unsupported KV head count");
    if (ff[i] != 0 && ffe[i] != 0)
      return Fail(error, "nemochonk: block " + std::to_string(i) +
                             " has both a dense FFN and experts");
    if (ff[i] == 0 && ffe[i] == 0)
      b.ffn = Ffn::kNone;
    else if (ff[i] == Config::kDenseFf)
      b.ffn = Ffn::kDense;
    else if (ffe[i] == Config::kExpertFf)
      b.ffn = Ffn::kMoe;
    else
      return Fail(error, "nemochonk: block " + std::to_string(i) +
                             " has an unsupported FFN size");
  }
  return true;
}

}  // namespace

std::uint32_t Config::CountMixer(Mixer m) const {
  std::uint32_t n = 0;
  for (const auto& b : blocks)
    n += b.mixer == m ? 1 : 0;
  return n;
}

bool ReadConfig(const core::GgufReader& r, Config* out, std::string* error) {
  const auto blocks = r.GetMetadataUint32("nemochonk.block_count");
  if (!blocks || *blocks == 0 || *blocks > 256)
    return Fail(error, "nemochonk: bad block_count");
  if (r.GetMetadataUint32("nemochonk.nextn_predict_layers").value_or(0) != 0)
    return Fail(error,
                "nemochonk: this GGUF carries MTP layers; pass it as "
                "--mtp-model");
  Config c;
  c.n_layers = *blocks;
  if (!ReadCommon(r, c.n_layers, &c.blocks, error))
    return false;
  c.context_length =
      r.GetMetadataUint32("nemochonk.context_length").value_or(0);
  c.rms_eps = r.GetMetadataFloat32("nemochonk.attention.layer_norm_rms_epsilon")
                  .value_or(1e-5f);
  c.ln_eps = r.GetMetadataFloat32("nemochonk.attention.layer_norm_epsilon")
                 .value_or(1e-6f);
  c.expert_weights_scale =
      r.GetMetadataFloat32("nemochonk.expert_weights_scale").value_or(0.0f);
  if (!(c.expert_weights_scale > 0.0f) ||
      !std::isfinite(c.expert_weights_scale))
    return Fail(error, "nemochonk: bad expert_weights_scale");
  if (c.context_length == 0)
    return Fail(error, "nemochonk: bad context_length");
  *out = std::move(c);
  return true;
}

bool CheckMtpConfig(const core::GgufReader& r, const Config& trunk,
                    std::string* error) {
  const auto blocks = r.GetMetadataUint32("nemochonk.block_count");
  if (!blocks || *blocks != trunk.n_layers + 1)
    return Fail(error, "nemochonk MTP: block_count must be the trunk's + 1");
  if (r.GetMetadataUint32("nemochonk.nextn_predict_layers").value_or(0) != 1)
    return Fail(error, "nemochonk MTP: nextn_predict_layers must be 1");
  std::vector<BlockKind> kinds;
  if (!ReadCommon(r, *blocks, &kinds, error))
    return false;
  for (std::uint32_t i = 0; i < trunk.n_layers; ++i)
    if (kinds[i].mixer != trunk.blocks[i].mixer ||
        kinds[i].ffn != trunk.blocks[i].ffn)
      return Fail(error, "nemochonk MTP: block pattern differs from the trunk");
  const auto& last = kinds.back();
  if (last.mixer != Mixer::kMqa || last.ffn != Ffn::kMoe)
    return Fail(error, "nemochonk MTP: the MTP block must be MQA + MoE");
  return true;
}

}  // namespace gufo::models::nemochonk
