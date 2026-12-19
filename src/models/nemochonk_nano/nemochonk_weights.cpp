#include "src/models/nemochonk_nano/nemochonk_weights.hpp"

#include <algorithm>
#include <gufo/ext/gguf_reader.hpp>
#include <initializer_list>
#include <string_view>

namespace gufo::models::nemochonk {

namespace {

using core::GgmlType;

class Binder {
public:
  Binder(const core::GgufReader& r, std::string* reason)
      : r_(r), reason_(reason) {}

  [[nodiscard]] bool ok() const { return ok_; }

  /// Binds `name` with type `type` and logical dims `dims` (GGUF order,
  /// innermost first; trailing 1s in the file are ignored).
  Tensor Get(const std::string& name, GgmlType type,
             std::initializer_list<std::uint64_t> dims, bool optional = false) {
    if (!ok_)
      return nullptr;
    const auto* t = r_.FindTensor(name);
    if (t == nullptr) {
      if (!optional)
        Fail("missing tensor " + name);
      return nullptr;
    }
    if (t->type != type)
      return Fail(name + " is " + std::string(core::ToString(t->type)) +
                  ", expected " + std::string(core::ToString(type)));
    std::vector<std::uint64_t> d(t->dimensions);
    while (d.size() > dims.size() && d.back() == 1)
      d.pop_back();
    if (!std::equal(d.begin(), d.end(), dims.begin(), dims.end()))
      return Fail(name + " has an unexpected shape");
    if (!t->sized || t->data == nullptr)
      return Fail(name + " has no data");
    return t;
  }

private:
  Tensor Fail(std::string m) {
    if (ok_ && reason_ != nullptr)
      *reason_ = "nemochonk: " + std::move(m);
    ok_ = false;
    return nullptr;
  }

  const core::GgufReader& r_;
  std::string* reason_;
  bool ok_{true};
};

constexpr auto kQ8 = GgmlType::kQ8_0;
constexpr auto kF32 = GgmlType::kF32;
constexpr auto kMx = GgmlType::kMXFP4;
using C = Config;

std::string N(std::uint32_t il, std::string_view leaf) {
  return "blk." + std::to_string(il) + "." + std::string(leaf);
}

void BindHc(Binder& b, std::uint32_t il, std::string_view stem, HcWeights* hc) {
  const std::string s(stem);
  hc->read = b.Get(N(il, "hc_" + s + "_read.weight"), kF32, {C::kStreams});
  hc->write = b.Get(N(il, "hc_" + s + "_write.weight"), kF32, {C::kStreams});
  hc->mix =
      b.Get(N(il, "hc_" + s + "_mix.weight"), kF32, {C::kStreams, C::kStreams});
}

void BindMqa(Binder& b, std::uint32_t il, MqaWeights* m) {
  m->q = b.Get(N(il, "attn_q.weight"), kQ8, {C::kEmbd, C::kQ});
  m->k = b.Get(N(il, "attn_k.weight"), kQ8, {C::kEmbd, C::kHeadDim});
  m->v = b.Get(N(il, "attn_v.weight"), kQ8, {C::kEmbd, C::kHeadDim});
  m->out = b.Get(N(il, "attn_output.weight"), kQ8, {C::kQ, C::kEmbd});
  m->idx_k = b.Get(N(il, "indexer.attn_k.weight"), kQ8, {C::kEmbd, C::kIdxDim});
  m->idx_q_b = b.Get(N(il, "indexer.attn_q_b.weight"), kQ8,
                     {C::kEmbd, C::kIdxDim * C::kIdxHeads});
  m->idx_k_norm = b.Get(N(il, "indexer.k_norm.weight"), kF32, {C::kIdxDim});
  m->idx_k_norm_b = b.Get(N(il, "indexer.k_norm.bias"), kF32, {C::kIdxDim});
  m->idx_q_norm = b.Get(N(il, "indexer.q_norm.weight"), kF32, {C::kEmbd});
  m->idx_q_norm_b = b.Get(N(il, "indexer.q_norm.bias"), kF32, {C::kEmbd});
  m->idx_proj =
      b.Get(N(il, "indexer.proj.weight"), kF32, {C::kEmbd, C::kIdxHeads});
}

void BindGdp(Binder& b, std::uint32_t il, GdpWeights* g) {
  g->q = b.Get(N(il, "attn_q.weight"), kQ8, {C::kEmbd, C::kGdpQ});
  g->k = b.Get(N(il, "attn_k.weight"), kQ8, {C::kEmbd, C::kGdpK});
  g->v = b.Get(N(il, "attn_v.weight"), kQ8, {C::kEmbd, C::kGdpV});
  g->gate = b.Get(N(il, "attn_gate.weight"), kQ8, {C::kEmbd, C::kGdpInner});
  g->out = b.Get(N(il, "attn_output.weight"), kQ8, {C::kGdpInner, C::kEmbd});
  g->alpha = b.Get(N(il, "ssm_alpha.weight"), kQ8, {C::kEmbd, C::kGdpHeads});
  g->beta = b.Get(N(il, "ssm_beta.weight"), kQ8, {C::kEmbd, C::kGdpBeta});
  g->conv =
      b.Get(N(il, "ssm_conv1d.weight"), kF32, {C::kGdpConv, C::kGdpChannels});
  g->a = b.Get(N(il, "ssm_a.weight"), kF32, {C::kGdpHeads});
  g->dt_bias = b.Get(N(il, "ssm_dt.bias"), kF32, {C::kGdpHeads});
  g->norm = b.Get(N(il, "ssm_norm.weight"), kF32, {C::kGdpInner});
}

void BindMoe(Binder& b, std::uint32_t il, bool /*mtp*/, MoeWeights* m) {
  m->router =
      b.Get(N(il, "ffn_gate_inp.weight"), kF32, {C::kEmbd, C::kExperts});
  m->router_bias = b.Get(N(il, "exp_probs_b.bias"), kF32, {C::kExperts});
  m->latent_down =
      b.Get(N(il, "ffn_latent_down.weight"), kQ8, {C::kEmbd, C::kLatent});
  m->latent_up =
      b.Get(N(il, "ffn_latent_up.weight"), kQ8, {C::kLatent, C::kEmbd});
  m->routed_norm = b.Get(N(il, "ffn_routed_norm.weight"), kF32, {C::kLatent});
  // The MTP head's routed experts read it too (Engine::MtpRows): required
  // in the sidecar as in the trunk.
  m->pre_exp_norm = b.Get(N(il, "ffn_pre_exp_norm.weight"), kF32, {C::kEmbd});
  m->up_exps = b.Get(N(il, "ffn_up_exps.weight"), kMx,
                     {C::kLatent, C::kExpertFf, C::kExperts});
  m->down_exps = b.Get(N(il, "ffn_down_exps.weight"), kMx,
                       {C::kExpertFf, C::kLatent, C::kExperts});
  m->up_shexp =
      b.Get(N(il, "ffn_up_shexp.weight"), kQ8, {C::kEmbd, C::kExpertFf});
  m->down_shexp =
      b.Get(N(il, "ffn_down_shexp.weight"), kQ8, {C::kExpertFf, C::kEmbd});
}

}  // namespace

std::optional<TrunkWeights> TrunkWeights::Bind(const core::GgufReader& reader,
                                               std::string* reason) {
  TrunkWeights w;
  if (!ReadConfig(reader, &w.config, reason))
    return std::nullopt;
  Binder b(reader, reason);
  w.token_embd = b.Get("token_embd.weight", kQ8, {C::kEmbd, C::kVocab});
  w.output = b.Get("output.weight", kQ8, {C::kEmbd, C::kVocab});
  w.output_norm = b.Get("output_norm.weight", kF32, {C::kEmbd});
  w.hc_head_read = b.Get("hc_head_read.weight", kF32, {C::kStreams});
  w.blocks.resize(w.config.n_layers);
  for (std::uint32_t il = 0; il < w.config.n_layers; ++il) {
    auto& bw = w.blocks[il];
    bw.kind = w.config.blocks[il];
    bw.attn_norm = b.Get(N(il, "attn_norm.weight"), kF32, {C::kEmbd});
    BindHc(b, il, "attn", &bw.hc_attn);
    if (bw.kind.mixer == Mixer::kGdp)
      BindGdp(b, il, &bw.gdp);
    else
      BindMqa(b, il, &bw.mqa);
    if (bw.kind.ffn == Ffn::kNone)
      continue;
    bw.ffn_norm = b.Get(N(il, "ffn_norm.weight"), kF32, {C::kEmbd});
    BindHc(b, il, "ffn", &bw.hc_ffn);
    if (bw.kind.ffn == Ffn::kDense) {
      bw.dense.up = b.Get(N(il, "ffn_up.weight"), kQ8, {C::kEmbd, C::kDenseFf});
      bw.dense.down =
          b.Get(N(il, "ffn_down.weight"), kQ8, {C::kDenseFf, C::kEmbd});
    } else {
      bw.hc_moe_read = b.Get(N(il, "hc_moe_read.weight"), kF32, {C::kStreams});
      BindMoe(b, il, false, &bw.moe);
    }
  }
  if (!b.ok())
    return std::nullopt;
  return w;
}

std::optional<MtpWeights> MtpWeights::Bind(const core::GgufReader& reader,
                                           const Config& trunk,
                                           std::string* reason) {
  if (!CheckMtpConfig(reader, trunk, reason))
    return std::nullopt;
  const std::uint32_t il = trunk.n_layers;
  MtpWeights w;
  Binder b(reader, reason);
  w.eh_proj =
      b.Get(N(il, "nextn.eh_proj.weight"), kQ8, {2 * C::kEmbd, C::kEmbd});
  w.enorm = b.Get(N(il, "nextn.enorm.weight"), kF32, {C::kEmbd});
  w.hnorm = b.Get(N(il, "nextn.hnorm.weight"), kF32, {C::kEmbd});
  w.shared_head_norm =
      b.Get(N(il, "nextn.shared_head_norm.weight"), kF32, {C::kEmbd});
  w.block.kind = {Mixer::kMqa, Ffn::kMoe};
  w.block.attn_norm = b.Get(N(il, "attn_norm.weight"), kF32, {C::kEmbd});
  BindMqa(b, il, &w.block.mqa);
  w.block.ffn_norm = b.Get(N(il, "ffn_norm.weight"), kF32, {C::kEmbd});
  BindMoe(b, il, true, &w.block.moe);
  if (!b.ok())
    return std::nullopt;
  return w;
}

}  // namespace gufo::models::nemochonk
