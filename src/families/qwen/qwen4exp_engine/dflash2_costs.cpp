// The model's quantities for DFlash2 costs (dflash2_policy.hpp), computed
// from its bound weights and configuration at load.
#include <initializer_list>

#include "src/families/qwen/qwen4exp_engine/dflash2_policy.hpp"

namespace gufo::models::qwen4exp {

namespace {

/// Adds a dense tensor: its bytes, and its weights when a row multiplies it
/// (a matrix, not a norm or bias).
void AddDense(const TensorRef& t, Dflash2ModelCosts& c) {
  c.dense_bytes += static_cast<double>(t.SizeBytes());
  if (t.rows > 1)
    c.weights += static_cast<double>(t.ElementCount());
}

void AddMixer(const HcMixer& m, Dflash2ModelCosts& c) {
  for (const TensorRef* t : {&m.norm, &m.down, &m.up, &m.inject})
    AddDense(*t, c);
}

}  // namespace

Dflash2ModelCosts Dflash2ModelCostsOf(const ModelWeights& weights) {
  const Config& config = weights.config;
  Dflash2ModelCosts c;
  c.experts = config.num_experts;
  c.top_k = config.num_experts_used;
  AddDense(weights.output, c);
  AddMixer(weights.hc_head, c);
  double expert_weights = 0;
  for (std::uint32_t il = 0;
       il < config.num_layers && il < weights.layers.size(); ++il) {
    const LayerWeights& l = weights.layers[il];
    AddMixer(l.hc_attn, c);
    AddMixer(l.hc_ffn, c);
    for (const TensorRef* t :
         {&l.ssm_qkv,    &l.ssm_gate,       &l.ssm_conv1d,     &l.ssm_alpha,
          &l.ssm_beta,   &l.ssm_dt,         &l.ssm_a,          &l.ssm_norm,
          &l.ssm_out,    &l.attn_q,         &l.attn_k,         &l.attn_v,
          &l.attn_out,   &l.attn_q_norm,    &l.attn_k_norm,    &l.indexer_q,
          &l.indexer_k,  &l.indexer_q_norm, &l.indexer_k_norm, &l.ple_key,
          &l.ple_value,  &l.ple_norm_key,   &l.ple_norm_query, &l.ple_norm_conv,
          &l.ple_conv1d, &l.router,         &l.shexp_gate_inp, &l.shexp_gate,
          &l.shexp_up,   &l.shexp_down})
      AddDense(*t, c);
    for (const TensorRef* t :
         {&l.ffn_gate_exps, &l.ffn_up_exps, &l.ffn_down_exps}) {
      if (t->experts == 0)
        continue;
      c.expert_bytes +=
          static_cast<double>(t->SizeBytes()) / static_cast<double>(t->experts);
      expert_weights += static_cast<double>(t->cols * t->rows);
    }
    if (config.IsLinearLayer(il))
      c.state_bytes += 4.0 * config.ssm_num_v_heads * config.ssm_head_dim *
                       config.ssm_head_dim;
  }
  c.weights += c.top_k * expert_weights;
  return c;
}

}  // namespace gufo::models::qwen4exp
