#ifndef GUFO_MODELS_DEEPSEEK_V4_FLASH_ROCM_RESIDENT_API_H_
#define GUFO_MODELS_DEEPSEEK_V4_FLASH_ROCM_RESIDENT_API_H_

#include <cstdint>

#ifdef __cplusplus
#include <gufo/ext/platform/mapped_file.hpp>

extern "C" {
#endif

struct ds4_gpu_tensor;

/* Publish an F16 mirror of an activation buffer so the projections that consume
 * it in this layer share one conversion. Cleared by ds4_gpu_clear_f16_input,
 * which the caller must issue at every layer boundary. */
int ds4_gpu_publish_f16_input_tensor(const ds4_gpu_tensor *x, uint64_t count);
void ds4_gpu_clear_f16_input(void);
int ds4_gpu_attention_decode_heads_tensor(ds4_gpu_tensor *heads, const void *model_map, uint64_t model_size, uint64_t sinks_offset, const ds4_gpu_tensor *q, const ds4_gpu_tensor *raw_kv, uint32_t n_raw, uint32_t raw_cap, uint32_t raw_start, const ds4_gpu_tensor *comp_kv, uint32_t comp_kv_f16, uint32_t n_comp, const ds4_gpu_tensor *comp_mask, uint32_t use_mask, uint32_t n_head, uint32_t head_dim);
int ds4_gpu_attention_decode_mixed_batch_heads_tensor(ds4_gpu_tensor *heads, const void *model_map, uint64_t model_size, uint64_t sinks_offset, const ds4_gpu_tensor *q, const ds4_gpu_tensor *raw_kv, const ds4_gpu_tensor *comp_kv, uint32_t comp_kv_f16, const ds4_gpu_tensor *comp_mask, uint32_t use_comp_mask, uint32_t n_tokens, uint32_t pos0, uint32_t n_raw, uint32_t raw_cap, uint32_t raw_start, uint32_t n_comp, uint32_t window, uint32_t ratio, uint32_t n_head, uint32_t head_dim);
int ds4_gpu_attention_decode_raw_batch_heads_tensor(ds4_gpu_tensor *heads, const void *model_map, uint64_t model_size, uint64_t sinks_offset, const ds4_gpu_tensor *q, const ds4_gpu_tensor *raw_kv, uint32_t n_tokens, uint32_t pos0, uint32_t n_raw, uint32_t raw_cap, uint32_t raw_start, uint32_t window, uint32_t n_head, uint32_t head_dim);
int ds4_gpu_attention_indexed_mixed_batch_heads_tensor(ds4_gpu_tensor *heads, const void *model_map, uint64_t model_size, uint64_t sinks_offset, const ds4_gpu_tensor *q, const ds4_gpu_tensor *raw_kv, const ds4_gpu_tensor *comp_kv, uint32_t comp_kv_f16, const ds4_gpu_tensor *topk, uint32_t n_tokens, uint32_t pos0, uint32_t n_raw, uint32_t raw_cap, uint32_t raw_start, uint32_t n_comp, uint32_t top_k, uint32_t window, uint32_t ratio, uint32_t n_head, uint32_t head_dim);
/* heads_q8, when set, is heads' Q8_0 form (from ds4_gpu_rope_tail_quantize_q8_0_tensor);
 * low_q8, when set, also receives low's Q8_0 form. */
int ds4_gpu_attention_output_low_q8_tensor(ds4_gpu_tensor *low, const void *model_map, uint64_t model_size, uint64_t out_a_offset, uint64_t group_dim, uint64_t rank, uint32_t n_groups, const ds4_gpu_tensor *heads, const ds4_gpu_tensor *heads_q8, ds4_gpu_tensor *low_q8);
int ds4_gpu_attention_output_q8_batch_tensor(ds4_gpu_tensor *out, ds4_gpu_tensor *low, ds4_gpu_tensor *group_tmp, ds4_gpu_tensor *low_tmp, const void *model_map, uint64_t model_size, uint64_t out_a_offset, uint64_t out_b_offset, uint64_t group_dim, uint64_t rank, uint32_t n_groups, uint64_t out_dim, const ds4_gpu_tensor *heads, uint32_t n_tokens);
int ds4_gpu_attention_output_q8_exact_batch_tensor(ds4_gpu_tensor *out, ds4_gpu_tensor *low, const void *model_map, uint64_t model_size, uint64_t out_a_offset, uint64_t out_b_offset, uint64_t group_dim, uint64_t rank, uint32_t n_groups, uint64_t out_dim, const ds4_gpu_tensor *heads, uint32_t n_tokens);
/* Same projection with the inverse rotated tail folded into the F16 group pack,
 * which removes a read-modify-write pass over the whole heads tensor. Returns 0
 * when the shape, width, or output route cannot absorb it, so the caller keeps
 * its separate ds4_gpu_rope_tail_tensor launch. */
int ds4_gpu_attention_output_q8_batch_inv_rope_tensor(ds4_gpu_tensor *out, ds4_gpu_tensor *low, ds4_gpu_tensor *group_tmp, ds4_gpu_tensor *low_tmp, const void *model_map, uint64_t model_size, uint64_t out_a_offset, uint64_t out_b_offset, uint64_t group_dim, uint64_t rank, uint32_t n_groups, uint64_t out_dim, const ds4_gpu_tensor *heads, uint32_t n_tokens, uint32_t head_dim, uint32_t n_rot, uint32_t pos0, uint32_t n_ctx_orig, float freq_base, float freq_scale, float ext_factor, float attn_factor, float beta_fast, float beta_slow);
int ds4_gpu_attention_prefill_raw_heads_tensor(ds4_gpu_tensor *heads, const void *model_map, uint64_t model_size, uint64_t sinks_offset, const ds4_gpu_tensor *q, const ds4_gpu_tensor *raw_kv, uint32_t n_tokens, uint32_t window, uint32_t n_head, uint32_t head_dim);
int ds4_gpu_attention_prefill_static_mixed_heads_tensor(ds4_gpu_tensor *heads, const void *model_map, uint64_t model_size, uint64_t sinks_offset, const ds4_gpu_tensor *q, const ds4_gpu_tensor *raw_kv, const ds4_gpu_tensor *comp_kv, uint32_t comp_kv_f16, uint32_t n_tokens, uint32_t n_comp, uint32_t window, uint32_t ratio, uint32_t n_head, uint32_t head_dim);
int ds4_gpu_begin_commands(void);
int ds4_gpu_cache_model_range(const void *model_map, uint64_t model_size, uint64_t offset, uint64_t bytes, const char *label);
int ds4_gpu_cache_model_f16_rows(const void *model_map, uint64_t model_size, uint64_t offset, uint64_t in_dim, uint64_t out_dim, const char *label);
int ds4_gpu_release_model_staging(void);
/* A Q8_0 weight that the hipBLAS prefill routes read as an F16 copy.
 * `transposed` selects the out_dim-major layout of attention output B. */
struct ds4_gpu_q8_f16_weight {
  uint64_t offset;
  uint64_t in_dim;
  uint64_t out_dim;
  uint32_t transposed;
};
/* Registers a model's F16 weight copies. The next lookup builds every
 * registered copy in one pass, so they exist for all layers or for none. */
int ds4_gpu_register_q8_f16_weights(const void *model_map, uint64_t model_size, const struct ds4_gpu_q8_f16_weight *weights, uint32_t count);
/* Builds the registered copies now instead of at the first lookup: call it
 * once the sessions exist, so they claim memory first and no request pays
 * for the allocation. */
void ds4_gpu_build_q8_f16_weights(void);
int ds4_gpu_reserve_support_map(const void *support_map, uint64_t support_size, uint64_t arena_bytes);
int ds4_gpu_cache_support_range(const void *support_map, uint64_t support_size, uint64_t offset, uint64_t bytes, const char *label);
void ds4_gpu_release_support_map(void);
/* Enables verification-block kernel selection. Off for prefill and decode so
 * their kernel choice, output, and throughput stay exactly as baselined. */
void ds4_gpu_set_small_batch_mode(int enabled);
int ds4_gpu_dspark_capture_features_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *hc, uint32_t out_row_stride, uint32_t slot_offset, uint32_t n_embd, uint32_t n_hc, uint32_t n_rows);
void ds4_gpu_cleanup(void);
// Store disjoint rows up to one compression boundary. Pooling and the
// ratio-four shift must finish before another span reuses these state slots.
int ds4_gpu_compressor_store_batch_tensor(
    const ds4_gpu_tensor* kv, const ds4_gpu_tensor* sc,
    ds4_gpu_tensor* state_kv, ds4_gpu_tensor* state_score,
    const void* model_map, uint64_t model_size, uint64_t ape_offset,
    uint32_t ape_type, uint32_t head_dim, uint32_t ratio, uint32_t pos0,
    uint32_t n_tokens);
// Pools the whole windows that start at pos0 in kv and sc, continuing from the
// state's previous window, and leaves the state as per-window updates would.
int ds4_gpu_compressor_prefill_replay_tensor(ds4_gpu_tensor *comp_cache, ds4_gpu_tensor *state_kv, ds4_gpu_tensor *state_score, const ds4_gpu_tensor *kv, const ds4_gpu_tensor *sc, const void *model_map, uint64_t model_size, uint64_t ape_offset, uint32_t ape_type, uint64_t norm_offset, uint32_t norm_type, uint32_t head_dim, uint32_t ratio, uint32_t pos0, uint32_t n_tokens, uint32_t n_rot, uint32_t n_ctx_orig, bool quantize_fp8, float freq_base, float freq_scale, float ext_factor, float attn_factor, float beta_fast, float beta_slow, float rms_eps, ds4_gpu_tensor *comp_mirror_f16);
int ds4_gpu_compressor_prefill_state_ratio4_tensor(ds4_gpu_tensor *state_kv, ds4_gpu_tensor *state_score, const ds4_gpu_tensor *kv_tail, const ds4_gpu_tensor *sc_tail, const void *model_map, uint64_t model_size, uint64_t ape_offset, uint32_t ape_type, uint32_t head_dim, uint32_t pos0);
int ds4_gpu_compressor_prefill_tensor(ds4_gpu_tensor *comp_cache, ds4_gpu_tensor *state_kv, ds4_gpu_tensor *state_score, const ds4_gpu_tensor *kv, const ds4_gpu_tensor *sc, const void *model_map, uint64_t model_size, uint64_t ape_offset, uint32_t ape_type, uint64_t norm_offset, uint32_t norm_type, uint32_t head_dim, uint32_t ratio, uint32_t pos0, uint32_t n_tokens, uint32_t n_rot, uint32_t n_ctx_orig, bool quantize_fp8, float freq_base, float freq_scale, float ext_factor, float attn_factor, float beta_fast, float beta_slow, float rms_eps, ds4_gpu_tensor *comp_mirror_f16);
/* One compressor of a single-token decode step. */
struct ds4_gpu_compressor_step {
    const ds4_gpu_tensor *kv;      /* this token's coff * head_dim values */
    const ds4_gpu_tensor *sc;
    ds4_gpu_tensor *state_kv;
    ds4_gpu_tensor *state_score;
    ds4_gpu_tensor *comp_cache;    /* rows of head_dim floats */
    ds4_gpu_tensor *comp_mirror;   /* optional F16 copy of the rounded rows */
    uint32_t comp_row;
    uint64_t ape_offset;
    uint32_t ape_type;
    uint64_t norm_offset;          /* F32 norm weights */
    uint32_t head_dim;
    bool qat;                      /* indexer rows: Hadamard FP4, not FP8 */
};
/* One launch for up to two compressors of a layer: the state store, and on the
 * window's last token the pooled, normalized, rotated and rounded row plus the
 * ratio-4 state shift. Bit-identical to ds4_gpu_compressor_update_tensor
 * followed by the row's FP8 (with mirror) or indexer QAT pass. */
int ds4_gpu_compressor_decode_tensor(const ds4_gpu_compressor_step *steps, uint32_t n_steps, const void *model_map, uint64_t model_size, uint32_t ratio, uint32_t pos, uint32_t n_rot, uint32_t n_ctx_orig, float freq_base, float freq_scale, float ext_factor, float attn_factor, float beta_fast, float beta_slow, float rms_eps);
int ds4_gpu_compressor_update_tensor(const ds4_gpu_tensor *kv_cur, const ds4_gpu_tensor *sc_cur, ds4_gpu_tensor *state_kv, ds4_gpu_tensor *state_score, ds4_gpu_tensor *comp_cache, const void *model_map, uint64_t model_size, uint64_t ape_offset, uint32_t ape_type, uint64_t norm_offset, uint32_t norm_type, uint32_t head_dim, uint32_t ratio, uint32_t pos, uint32_t comp_row, uint32_t n_rot, uint32_t n_ctx_orig, float freq_base, float freq_scale, float ext_factor, float attn_factor, float beta_fast, float beta_slow, float rms_eps, bool state_already_stored, bool decode_one_token, bool defer_finalize);
int ds4_gpu_dsv4_fp8_kv_quantize_tensor(ds4_gpu_tensor *x, uint32_t n_tok, uint32_t head_dim, uint32_t n_rot);
int ds4_gpu_dsv4_fp8_kv_quantize_mirror_f16_tensor(ds4_gpu_tensor *x, ds4_gpu_tensor *mirror_f16, uint32_t n_tok, uint32_t head_dim, uint32_t n_rot);
int ds4_gpu_dsv4_indexer_qat_tensor(ds4_gpu_tensor *x, uint32_t n_rows, uint32_t head_dim);
/* RoPE tail of every row at one position, then the indexer QAT; bit-identical
 * to ds4_gpu_rope_tail_tensor followed by ds4_gpu_dsv4_indexer_qat_tensor. */
int ds4_gpu_dsv4_indexer_rope_qat_tensor(ds4_gpu_tensor *x, uint32_t n_rows, uint32_t head_dim, uint32_t n_rot, uint32_t pos, uint32_t n_ctx_orig, float freq_base, float freq_scale, float ext_factor, float attn_factor, float beta_fast, float beta_slow);
/* Single-token form of ds4_gpu_dsv4_qkv_rms_norm_rows_tensor that also writes
 * q's Q8_0 row and finishes the KV row in place (RoPE tail, FP8 rounding) and
 * stores its F16-rounded copy at raw_row of raw_cache. */
int ds4_gpu_dsv4_qkv_rms_norm_decode_tensor(ds4_gpu_tensor *q_out, ds4_gpu_tensor *q_q8, const ds4_gpu_tensor *q, const void *model_map, uint64_t model_size, uint64_t q_weight_offset, uint32_t q_n, ds4_gpu_tensor *kv_out, const ds4_gpu_tensor *kv, uint64_t kv_weight_offset, uint32_t kv_n, ds4_gpu_tensor *raw_cache, uint32_t raw_cap, uint32_t raw_row, uint32_t n_rot, uint32_t pos, uint32_t n_ctx_orig, float freq_base, float freq_scale, float ext_factor, float attn_factor, float beta_fast, float beta_slow, float eps);
int ds4_gpu_dsv4_qkv_rms_norm_rows_tensor(
    ds4_gpu_tensor* q_out, const ds4_gpu_tensor* q, const void* model_map,
    uint64_t model_size, uint64_t q_weight_offset, uint32_t q_n,
    ds4_gpu_tensor* kv_out, const ds4_gpu_tensor* kv, uint64_t kv_weight_offset,
    uint32_t kv_n, uint32_t rows, float eps);
int ds4_gpu_embed_token_hc_tensor(ds4_gpu_tensor *out_hc, const void *model_map, uint64_t model_size, uint64_t weight_offset, uint32_t n_vocab, uint32_t token, uint32_t n_embd, uint32_t n_hc);
int ds4_gpu_embed_tokens_hc_tensor(ds4_gpu_tensor *out_hc, const ds4_gpu_tensor *tokens, const void *model_map, uint64_t model_size, uint64_t weight_offset, uint32_t n_vocab, uint32_t n_tokens, uint32_t n_embd, uint32_t n_hc);
int ds4_gpu_end_commands(void);
int ds4_gpu_hc_expand_add_split_tensor(ds4_gpu_tensor *out_hc, const ds4_gpu_tensor *block_out, const ds4_gpu_tensor *block_add, const ds4_gpu_tensor *residual_hc, const ds4_gpu_tensor *split, uint32_t n_embd, uint32_t n_hc);
/* Same expansion with the routed per-expert F16 rows summed in place of a
 * materialized block_out. Pair with ds4_gpu_set_routed_defer_sum and only use it
 * when ds4_gpu_routed_sum_deferred() reports the routed MoE skipped its sum. */
int ds4_gpu_hc_expand_add_split_moesum_tensor(ds4_gpu_tensor *out_hc, const ds4_gpu_tensor *down_h, const ds4_gpu_tensor *block_add, const ds4_gpu_tensor *residual_hc, const ds4_gpu_tensor *split, uint32_t n_embd, uint32_t n_hc, uint32_t n_expert, uint32_t n_tokens);
void ds4_gpu_set_routed_defer_sum(int enabled);
int ds4_gpu_routed_sum_deferred(void);
int ds4_gpu_hc_expand_split_tensor(ds4_gpu_tensor* out_hc,
                                   const ds4_gpu_tensor* block_out,
                                   const ds4_gpu_tensor* residual_hc,
                                   const ds4_gpu_tensor* split, uint32_t n_embd,
                                   uint32_t n_hc);
/* Plain RMS norm of one 4 x 4096 HC row, then its F16 mix projection, without
 * writing the normalized row; bit-identical to ds4_gpu_rms_norm_plain_rows_tensor
 * followed by ds4_gpu_matmul_f16_tensor. */
int ds4_gpu_hc_mix_decode_tensor(ds4_gpu_tensor *mix, const ds4_gpu_tensor *residual_hc, const void *model_map, uint64_t model_size, uint64_t weight_offset, uint32_t n_embd, uint32_t n_hc, uint32_t mix_rows, float norm_eps);
/* norm_q8 may be NULL; when set it also receives norm_out's Q8_0 form
 * (ds4_gpu_q8_0_act_bytes per row), and norm_q8k, if also set, its Q8_K form
 * (ds4_gpu_q8_K_act_bytes per row). Every form needs n_embd == 4096. */
int ds4_gpu_hc_split_weighted_sum_norm_tensor(ds4_gpu_tensor *out, ds4_gpu_tensor *norm_out, ds4_gpu_tensor *norm_q8, ds4_gpu_tensor *norm_q8k, ds4_gpu_tensor *split, const ds4_gpu_tensor *mix, const ds4_gpu_tensor *residual_hc, const void *model_map, uint64_t model_size, uint64_t scale_offset, uint64_t base_offset, uint64_t norm_weight_offset, uint32_t n_embd, uint32_t n_hc, uint32_t sinkhorn_iters, float eps, float norm_eps);
int ds4_gpu_hc_split_weighted_sum_tensor(ds4_gpu_tensor *out, ds4_gpu_tensor *split, const ds4_gpu_tensor *mix, const ds4_gpu_tensor *residual_hc, const void *model_map, uint64_t model_size, uint64_t scale_offset, uint64_t base_offset, uint32_t n_embd, uint32_t n_hc, uint32_t sinkhorn_iters, float eps);
/* The whole pre-block chain -- norm, mix projection, split, weighted sum -- in
 * one pass over the hyper-connection row. Returns 0 when the shape does not fit
 * the register tiling, so the caller keeps the separate chain. */
int ds4_gpu_hc_norm_mix_split_weighted_sum_tensor(
    ds4_gpu_tensor* out, ds4_gpu_tensor* mix, ds4_gpu_tensor* split,
    const ds4_gpu_tensor* residual_hc, const void* model_map,
    uint64_t model_size, uint64_t mix_weight_offset, uint64_t scale_offset,
    uint64_t base_offset, uint32_t n_embd, uint32_t n_hc, uint32_t n_rows,
    uint32_t sinkhorn_iters, float eps, float norm_eps);
int ds4_gpu_hc_weighted_sum_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *residual_hc, const ds4_gpu_tensor *weights, uint32_t n_embd, uint32_t n_hc);
int ds4_gpu_head_rms_norm_tensor(ds4_gpu_tensor *x, uint32_t n_tok, uint32_t n_head, uint32_t head_dim, float eps);
/* Head RMS norm followed by the RoPE tail at pos0 + token, bit-identical to
 * ds4_gpu_head_rms_norm_tensor then ds4_gpu_rope_tail_tensor. */
int ds4_gpu_head_rms_norm_rope_tensor(ds4_gpu_tensor *x, uint32_t n_tok, uint32_t n_head, uint32_t head_dim, uint32_t n_rot, uint32_t pos0, uint32_t n_ctx_orig, bool inverse, float freq_base, float freq_scale, float ext_factor, float attn_factor, float beta_fast, float beta_slow, float eps);
/* Fused head RMS norm plus rotated tail. Returns 0 when the shape is not
 * supported so the caller keeps the separate norm and rope launches. */
int ds4_gpu_head_rms_norm_rope_tail_tensor(ds4_gpu_tensor *x, uint32_t n_tok, uint32_t n_head, uint32_t head_dim, uint32_t n_rot, uint32_t pos0, uint32_t n_ctx_orig, bool inverse, float freq_base, float freq_scale, float ext_factor, float attn_factor, float beta_fast, float beta_slow, float eps);
int ds4_gpu_indexer_score_one_tensor(ds4_gpu_tensor *scores, const ds4_gpu_tensor *q, const ds4_gpu_tensor *weights, const ds4_gpu_tensor *index_comp, uint32_t n_comp, uint32_t n_head, uint32_t head_dim, float scale);
int ds4_gpu_indexer_scores_decode_batch_tensor(ds4_gpu_tensor *scores, const ds4_gpu_tensor *q, const ds4_gpu_tensor *weights, const ds4_gpu_tensor *index_comp, uint32_t n_comp, uint32_t n_tokens, uint32_t pos0, uint32_t n_head, uint32_t head_dim, uint32_t ratio, float scale, ds4_gpu_tensor *score_scratch);
int ds4_gpu_indexer_scores_prefill_tensor(ds4_gpu_tensor *scores, const ds4_gpu_tensor *q, const ds4_gpu_tensor *weights, const ds4_gpu_tensor *index_comp, uint32_t n_comp, uint32_t n_tokens, uint32_t n_head, uint32_t head_dim, uint32_t ratio, float scale, ds4_gpu_tensor *score_scratch);
int ds4_gpu_indexer_topk_tensor(ds4_gpu_tensor *selected, const ds4_gpu_tensor *scores, uint32_t n_comp, uint32_t n_tokens, uint32_t top_k);
int ds4_gpu_init(void);
int ds4_gpu_kv_fp8_store_raw_tensor(ds4_gpu_tensor *kv, ds4_gpu_tensor *raw_cache, uint32_t raw_cap, uint32_t row, uint32_t head_dim, uint32_t n_rot);
int ds4_gpu_matmul_f16_pair_tensor(ds4_gpu_tensor *out_a, ds4_gpu_tensor *out_b, const void *model_map, uint64_t model_size, uint64_t weight_a_offset, uint64_t weight_b_offset, uint64_t in_dim, uint64_t out_dim, const ds4_gpu_tensor *x, uint64_t n_tok);
int ds4_gpu_matmul_f16_pair_narrow_tensor(ds4_gpu_tensor *out_a, ds4_gpu_tensor *out_b, const void *model_map, uint64_t model_size, uint64_t weight_a_offset, uint64_t weight_b_offset, uint64_t in_dim, uint64_t out_dim, const ds4_gpu_tensor *x, uint64_t n_tok);
int ds4_gpu_matmul_f16_group_pairs_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size, uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim, const ds4_gpu_tensor *x, uint64_t n_tok, const uint32_t *group_offsets, uint32_t group_count);
int ds4_gpu_matmul_f16_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size, uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim, const ds4_gpu_tensor *x, uint64_t n_tok);
int ds4_gpu_matmul_f32_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size, uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim, const ds4_gpu_tensor *x, uint64_t n_tok);
/* x_q8, when set, is x's Q8_0 form and replaces the quantize pass. */
int ds4_gpu_matmul_q8_0_hc_expand_tensor(ds4_gpu_tensor *out_hc, ds4_gpu_tensor *block_out, const void *model_map, uint64_t model_size, uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim, const ds4_gpu_tensor *x, const ds4_gpu_tensor *x_q8, const ds4_gpu_tensor *residual_hc, const ds4_gpu_tensor *split, uint32_t n_embd, uint32_t n_hc);
int ds4_gpu_matmul_q8_0_group_pairs_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size, uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim, const ds4_gpu_tensor *x, uint64_t n_tok, const uint32_t *group_offsets, uint32_t group_count);
int ds4_gpu_matmul_q8_0_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size, uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim, const ds4_gpu_tensor *x, uint64_t n_tok);
/* Bytes of one Q8_0 / Q8_K activation row of in_dim values, the form a
 * producer writes for the narrow projections that consume it. */
uint64_t ds4_gpu_q8_0_act_bytes(uint64_t in_dim);
uint64_t ds4_gpu_q8_K_act_bytes(uint64_t in_dim);
/* Single-token projection of a Q8_0 activation row; launches exactly what
 * ds4_gpu_matmul_q8_0_tensor would after its quantize pass. */
int ds4_gpu_matmul_q8_0_preq_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size, uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim, const ds4_gpu_tensor *xq8);
/* Two such projections of one row. */
int ds4_gpu_matmul_q8_0_shared_input_tensor(ds4_gpu_tensor *out0, uint64_t weight0_offset, uint64_t out0_dim, ds4_gpu_tensor *out1, uint64_t weight1_offset, uint64_t out1_dim, const void *model_map, uint64_t model_size, uint64_t in_dim, const ds4_gpu_tensor *xq8);
int ds4_gpu_output_hc_weights_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *pre, const void *model_map, uint64_t model_size, uint64_t scale_offset, uint64_t base_offset, uint32_t n_hc, float eps);
int ds4_gpu_rms_norm_plain_rows_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, uint32_t n, uint32_t rows, float eps);
/* F16-result form of the hyper-connection row norm, paired with
 * ds4_gpu_matmul_f16_f16_input_tensor so the separate conversion pass over the
 * 16,384-wide row disappears. Returns 0 when the shape is unsupported. */
int ds4_gpu_matmul_f16_f16_input_tensor(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size, uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim, const ds4_gpu_tensor *x_h, uint64_t n_tok);
int ds4_gpu_rms_norm_weight_rows_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, const void *model_map, uint64_t model_size, uint64_t weight_offset, uint32_t n, uint32_t rows, float eps);
int ds4_gpu_rms_norm_weight_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x, const void *model_map, uint64_t model_size, uint64_t weight_offset, uint32_t n, float eps);
/* One row of n_head heads: RoPE tail, then the row's Q8_0 form into xq8
 * (ds4_gpu_q8_0_act_bytes(n_head * head_dim)), bit-identical to
 * ds4_gpu_rope_tail_tensor followed by the projection's own quantize pass. */
int ds4_gpu_rope_tail_quantize_q8_0_tensor(ds4_gpu_tensor *x, ds4_gpu_tensor *xq8, uint32_t n_head, uint32_t head_dim, uint32_t n_rot, uint32_t pos, uint32_t n_ctx_orig, bool inverse, float freq_base, float freq_scale, float ext_factor, float attn_factor, float beta_fast, float beta_slow);
int ds4_gpu_rope_tail_tensor(ds4_gpu_tensor *x, uint32_t n_tok, uint32_t n_head, uint32_t head_dim, uint32_t n_rot, uint32_t pos0, uint32_t n_ctx_orig, bool inverse, float freq_base, float freq_scale, float ext_factor, float attn_factor, float beta_fast, float beta_slow);
int ds4_gpu_routed_moe_batch_tensor(
    ds4_gpu_tensor* out, ds4_gpu_tensor* gate, ds4_gpu_tensor* up,
    ds4_gpu_tensor* mid, ds4_gpu_tensor* experts, const void* model_map,
    uint64_t model_size, uint64_t gate_offset, uint64_t up_offset,
    uint64_t down_offset, uint32_t gate_type, uint32_t down_type,
    uint64_t gate_expert_bytes, uint64_t gate_row_bytes,
    uint64_t down_expert_bytes, uint64_t down_row_bytes, uint32_t expert_in_dim,
    uint32_t expert_mid_dim, uint32_t out_dim, const ds4_gpu_tensor* selected,
    const ds4_gpu_tensor* weights, uint32_t n_total_expert, uint32_t n_expert,
    float clamp, const ds4_gpu_tensor* x, uint32_t n_tokens);
int ds4_gpu_routed_moe_one_tensor(
    ds4_gpu_tensor* out, ds4_gpu_tensor* gate, ds4_gpu_tensor* up,
    ds4_gpu_tensor* mid, ds4_gpu_tensor* experts, const void* model_map,
    uint64_t model_size, uint64_t gate_offset, uint64_t up_offset,
    uint64_t down_offset, uint32_t gate_type, uint32_t down_type,
    uint64_t gate_expert_bytes, uint64_t gate_row_bytes,
    uint64_t down_expert_bytes, uint64_t down_row_bytes, uint32_t expert_in_dim,
    uint32_t expert_mid_dim, uint32_t out_dim, const ds4_gpu_tensor* selected,
    const ds4_gpu_tensor* weights, uint32_t n_total_expert, uint32_t n_expert,
    float clamp, const ds4_gpu_tensor* x, const ds4_gpu_tensor* xq8k);
int ds4_gpu_router_select_batch_tensor(ds4_gpu_tensor *selected, ds4_gpu_tensor *weights, ds4_gpu_tensor *probs, const void *model_map, uint64_t model_size, uint64_t bias_offset, uint64_t hash_offset, uint32_t hash_rows, uint32_t n_expert_groups, uint32_t n_group_used, bool has_bias, bool hash_mode, const ds4_gpu_tensor *logits, const ds4_gpu_tensor *tokens, uint32_t n_expert, uint32_t n_expert_used, float expert_weight_scale, uint32_t n_tokens);
int ds4_gpu_router_select_tensor(ds4_gpu_tensor *selected, ds4_gpu_tensor *weights, ds4_gpu_tensor *probs, const void *model_map, uint64_t model_size, uint64_t bias_offset, uint64_t hash_offset, uint32_t hash_rows, uint32_t token, uint32_t n_expert, uint32_t n_expert_used, float expert_weight_scale, uint32_t n_expert_groups, uint32_t n_group_used, bool has_bias, bool hash_mode, const ds4_gpu_tensor *logits);
int ds4_gpu_set_model_fd(gufo::platform::PlatformFile fd);
int ds4_gpu_set_model_map_range(const void *model_map, uint64_t model_size, uint64_t map_offset, uint64_t map_size, uint64_t max_tensor_bytes);
int ds4_gpu_shared_down_hc_expand_q8_0_tensor(ds4_gpu_tensor *out_hc, ds4_gpu_tensor *shared_out, const void *model_map, uint64_t model_size, uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim, const ds4_gpu_tensor *shared_mid, const ds4_gpu_tensor *shared_mid_q8, const ds4_gpu_tensor *routed_out, const ds4_gpu_tensor *residual_hc, const ds4_gpu_tensor *split, uint32_t n_embd, uint32_t n_hc);
/* xq8, when set, is x's Q8_0 form; mid_q8, when set, also receives mid's
 * Q8_0 form. Both are single-token only. */
int ds4_gpu_shared_gate_up_swiglu_q8_0_tensor(
    ds4_gpu_tensor* gate, ds4_gpu_tensor* up, ds4_gpu_tensor* mid,
    ds4_gpu_tensor* mid_q8,
    const void* model_map, uint64_t model_size, uint64_t gate_offset,
    uint64_t up_offset, uint64_t in_dim, uint64_t out_dim,
    const ds4_gpu_tensor* x, const ds4_gpu_tensor* xq8, float clamp,
    uint32_t n_tok);
/* With `regions` (demand-mapped rows charged to the session), never; else the
 * managed-memory policy for very large caches. */
int ds4_gpu_should_use_managed_kv_cache(uint64_t kv_cache_bytes, uint64_t context_bytes, int regions);
int ds4_gpu_spec_row_argmax_tensor(ds4_gpu_tensor *out_index, const ds4_gpu_tensor *logits, uint32_t vocab, uint32_t n_rows);
int ds4_gpu_attention_noncausal_raw_batch_heads_tensor(
    ds4_gpu_tensor* heads, const void* model_map, uint64_t model_size,
    uint64_t sinks_offset, const ds4_gpu_tensor* q,
    const ds4_gpu_tensor* raw_kv, uint32_t n_tokens, uint32_t n_raw,
    uint32_t raw_cap, uint32_t raw_start, uint32_t n_head, uint32_t head_dim);
// Sequential Markov choices stay device-side until the complete chain is read.
int ds4_gpu_dspark_markov_chain_tensor(
    ds4_gpu_tensor* out_index, ds4_gpu_tensor* scratch_key,
    const ds4_gpu_tensor* logits_rows, const void* model_map,
    uint64_t model_size, uint64_t w1_offset, uint64_t w2_offset, uint32_t vocab,
    uint32_t markov_rank, uint32_t previous_token, uint32_t rows);
int ds4_gpu_dspark_candidates_tensor(
    ds4_gpu_tensor* out, ds4_gpu_tensor* scratch, const ds4_gpu_tensor* logits,
    uint64_t logits_stride, const ds4_gpu_tensor* hidden,
    uint64_t hidden_stride, const ds4_gpu_tensor* previous,
    const void* model_map, uint64_t model_size, uint64_t w1_offset,
    uint64_t w2_offset, uint64_t confidence_offset, uint32_t vocab,
    uint32_t rank, uint32_t hidden_width, uint32_t requests);
int ds4_gpu_dspark_markov_argmax_batch_tensor(ds4_gpu_tensor *out_index, ds4_gpu_tensor *scratch_key, const ds4_gpu_tensor *logits_rows, const ds4_gpu_tensor *previous_tokens, const void *model_map, uint64_t model_size, uint64_t w1_offset, uint64_t w2_offset, uint32_t vocab, uint32_t markov_rank, uint32_t n_rows, uint64_t logits_row_stride);
int ds4_gpu_store_raw_kv_batch_tensor(ds4_gpu_tensor *raw_cache, const ds4_gpu_tensor *kv, uint32_t raw_cap, uint32_t pos0, uint32_t n_tokens, uint32_t head_dim);
int ds4_gpu_store_raw_kv_tensor(ds4_gpu_tensor *raw_cache, const ds4_gpu_tensor *kv, uint32_t raw_cap, uint32_t row, uint32_t head_dim);
int ds4_gpu_swiglu_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *gate, const ds4_gpu_tensor *up, uint32_t n, float clamp, float weight);
int ds4_gpu_synchronize(void);
ds4_gpu_tensor *ds4_gpu_tensor_alloc(uint64_t bytes);
ds4_gpu_tensor *ds4_gpu_tensor_alloc_managed(uint64_t bytes);
uint64_t ds4_gpu_tensor_bytes(const ds4_gpu_tensor *tensor);
/// Whether state rows map pages on demand on this device.
int ds4_gpu_demand_mapped(void);
/// Whether `tensor` comes from ds4_gpu_tensor_from_state.
int ds4_gpu_tensor_demand_mapped(const ds4_gpu_tensor *tensor);
/// Backs rows [0, rows) of a tensor from ds4_gpu_tensor_from_state and widens
/// its byte size to the backed rows. 0 when it is not such a tensor or no
/// memory is left; rows past its maximum fail.
int ds4_gpu_tensor_ensure_rows(ds4_gpu_tensor *tensor, uint64_t rows);
/// Device address for transfers on an independent stream; changes if the owner reallocates.
void* ds4_gpu_tensor_device_pointer(const ds4_gpu_tensor* tensor);
int ds4_gpu_tensor_copy(ds4_gpu_tensor *dst, uint64_t dst_offset, const ds4_gpu_tensor *src, uint64_t src_offset, uint64_t bytes);
int ds4_gpu_tensor_convert_f32_to_f16(ds4_gpu_tensor *dst, const ds4_gpu_tensor *src, uint64_t count);
int ds4_gpu_tensor_fill_f32(ds4_gpu_tensor *tensor, float value, uint64_t count);
void ds4_gpu_tensor_free(ds4_gpu_tensor *tensor);
int ds4_gpu_tensor_read(const ds4_gpu_tensor *tensor, uint64_t offset, void *data, uint64_t bytes);
/// Reads a completed, frozen session without joining unrelated execution.
int ds4_gpu_tensor_snapshot_read(const ds4_gpu_tensor* tensor, uint64_t offset,
                                 void* data, uint64_t bytes);
ds4_gpu_tensor *ds4_gpu_tensor_view(const ds4_gpu_tensor *base, uint64_t offset, uint64_t bytes);
int ds4_gpu_tensor_write(ds4_gpu_tensor *tensor, uint64_t offset, const void *data, uint64_t bytes);

#ifdef __cplusplus
}  // extern "C"

#include <memory>

#include "src/runtime/mem/state_declaration.hpp"

namespace gufo::mem {
class SessionState;
class StateAccount;
}  // namespace gufo::mem

/// The memory of a session's declared state (gufo::mem::SessionState): its
/// regions keep one address each for their whole size and take pages as
/// rows are reserved, charged to the state's account when `charged`. Null
/// when the device cannot map memory on demand or a region cannot reserve
/// its range; callers then allocate rows whole.
std::shared_ptr<gufo::mem::SessionState> ds4_gpu_session_state_create(
    const gufo::mem::StateDeclaration &declaration, bool charged);
/// The account charging `state`'s pages to its session; null when uncharged.
std::shared_ptr<gufo::mem::StateAccount> ds4_gpu_session_state_account(
    const std::shared_ptr<gufo::mem::SessionState> &state);
/// Buffer `buffer` of `state` as a tensor of its rows, starting with
/// `initial_rows` backed. Growth maps pages in place
/// (ds4_gpu_tensor_ensure_rows): nothing is copied or freed, so no device
/// drain, and a reclaim may unmap rows past the session's need. Null on
/// failure.
ds4_gpu_tensor *ds4_gpu_tensor_from_state(
    const std::shared_ptr<gufo::mem::SessionState> &state,
    gufo::mem::StateBufferId buffer, uint64_t initial_rows);
/// While `bytes` is set, ds4_gpu_tensor_alloc adds each allocation's size to
/// it on this thread; null stops. Measures a session's fixed state.
void ds4_gpu_tally_allocations(uint64_t *bytes);
#endif

#endif  // GUFO_MODELS_DEEPSEEK_V4_FLASH_ROCM_RESIDENT_API_H_
