// SPDX-License-Identifier: MIT
#pragma once
#include <hip/hip_runtime.h>
#include <stddef.h>
#include <stdint.h>
extern "C" {
int qwen4exp_mmq_init(int device);

// Frees the scratch arena of a stream about to be destroyed (waits for its queued work).
void qwen4exp_mmq_release_stream(hipStream_t stream);

void qwen4exp_mmq_set_routed_max_expert_rows(int rows);

void qwen4exp_mmq_set_routed_tile_cols(int cols);

int qwen4exp_mmq_routed_tile_cols_for_counts(const unsigned int *counts,
                                        int n_experts);

int qwen4exp_mmq_q8_0_dense(
    const void  * W_q8_0,
    const float * X_f32,
    float       * out_f32,
    int           M,
    int           N,
    int           K,
    hipStream_t  stream);

int qwen4exp_mmq_q4_K_moe_pair_unique(
    const void* W_a, const void* W_b, const float* X_f32, const int32_t* ids,
    float* out_a, float* out_b, int M, int K, int n_tokens, int n_experts,
    int n_expert_used, hipStream_t stream,
    const void* const* W_a_table = nullptr,
    const void* const* W_b_table = nullptr);

// Routed vector projection for GGML Q4_K/Q5_K/Q5_1/Q8_0. Optional paired
// weights use the same shape, routing and quantized input; both outputs are
// [n_tokens][n_expert_used][M]. W_b and out_b must be supplied together.
// When W_table is non-null, expert e's weights are read from W_table[e]
// instead of W + e * expert_bytes. When zero_dropped is 0, negative expert
// ids leave their output rows untouched (for split hit/miss streaming passes).
int qwen4exp_mmq_moe_vec(int weight_type, const void* W, const float* X_f32,
                         const int32_t* ids, float* out, int M, int K,
                         int n_tokens, int n_experts, int n_expert_used,
                         hipStream_t stream, const void* W_b = nullptr,
                         float* out_b = nullptr,
                         const void* const* W_table = nullptr,
                         const void* const* W_b_table = nullptr,
                         int zero_dropped = 1);

// Q4_K dense projection (the MTP draft head) of 1-8 caller-quantized rows.
int qwen4exp_mmq_q4_K_dense_vec_preq(const void* W, const void* X_q8, float* out,
                                int M, int N, int K, hipStream_t stream);

// A Q6_K output head kept in its GGUF format, 1–8 caller-quantized rows.
int qwen4exp_mmq_q6_K_dense_vec_preq(const void* W, const void* X_q8, float* out,
                                int M, int N, int K, hipStream_t stream);

// One caller-quantized row of the Q4_K draft head through its two-bit
// sketch (mul_mat_vec_q4k_sketch_dispatch): rows within `margin` of the
// largest sketch logit get the exact qwen4exp_mmq_q4_K_dense_vec_preq logit.
int qwen4exp_mmq_q4_K_sketch_vec_preq(const void* codes, const void* scales,
                                 const float* row_scales, const void* W,
                                 const void* X_q8, float* out,
                                 uint32_t* counters, int M, int K, float margin,
                                 hipStream_t stream);

// Q4_K/Q5_K/Q8_0 gate/up for 1–8 tokens, with the SwiGLU result in out.
// Q4_K also accepts up to 64 independent rows, grouped by expert.
int qwen4exp_mmq_moe_gated_vec(int weight_type, const void* gate,
                               const void* up, const float* x,
                               const int32_t* ids, float* out, int m, int k,
                               int tokens, int experts, int experts_used,
                               hipStream_t stream,
                               const void* const* gate_table = nullptr,
                               const void* const* up_table = nullptr,
                               int zero_dropped = 1);

// qwen4exp_mmq_moe_gated_vec over x already in qwen4exp_mmq_quantize_q8_1's layout.
int qwen4exp_mmq_moe_gated_vec_preq(int weight_type, const void* gate,
                                    const void* up, const void* x_q8,
                                    const int32_t* ids, float* out, int m,
                                    int k, int tokens, int experts,
                                    int experts_used, hipStream_t stream,
                                    const void* const* gate_table = nullptr,
                                    const void* const* up_table = nullptr,
                                    int zero_dropped = 1);

// One token's routed gate/up (qwen4exp_mmq_moe_gated_vec_preq, SwiGLU rows in
// gate_out) and down projection (qwen4exp_mmq_moe_vec's expert-ordered route
// over those rows, into down_out) in two launches: the gated launch also
// quantizes the down input. m must be a multiple of 512; counters holds
// experts_used * m / 32 zeroed words and is left zero.
int qwen4exp_mmq_moe_gated_down_vec(
    int gate_type, const void* gate, const void* up, const void* x_q8,
    const int32_t* ids, float* gate_out, int down_type, const void* down,
    float* down_out, int m, int k, int experts, int experts_used,
    uint32_t* counters, hipStream_t stream,
    const void* const* gate_table = nullptr,
    const void* const* up_table = nullptr,
    const void* const* down_table = nullptr, int zero_dropped = 1);

size_t qwen4exp_mmq_q8_1_bytes(int N, int K);

int qwen4exp_mmq_quantize_q8_1(const float* X_f32, void* X_q8, int N, int K,
                          hipStream_t stream);

// Exact decode arithmetic for 1–8 rows, or up to 32 ungated rows.
// Wide projections (M >= 8192, K = 2560) accept up to 48 ungated rows.
// The 320×10240 HC projection also accepts larger multiples of eight.
// Only N output rows are written.
int qwen4exp_mmq_q8_0_dense_vec_preq(const void* W_q8_0, const void* W_gate,
                                const void* X_q8, float* out_f32, int M, int N,
                                int K, hipStream_t stream);

int qwen4exp_mmq_build_ids_maps(
        const int32_t * ids, int32_t * ids_src1, int32_t * ids_dst, int32_t * expert_bounds,
        int n_experts, int n_tokens, int n_expert_used, int nchannels_y, int si1, int sis1, hipStream_t stream);

int qwen4exp_mmq_q8_0_moe_raw(
    const void * W, const float * X_f32, const int32_t * ids, float * out,
    int M, int K, int n_tokens, int n_experts, int n_expert_used,
    hipStream_t stream, const void * const * W_table = nullptr);

int qwen4exp_mmq_q4_K_moe_raw(
    const void * W, const float * X_f32, const int32_t * ids, float * out,
    int M, int K, int n_tokens, int n_experts, int n_expert_used,
    hipStream_t stream, const void * const * W_table = nullptr);

int qwen4exp_mmq_q5_1_moe_raw(
    const void * W, const float * X_f32, const int32_t * ids, float * out,
    int M, int K, int n_tokens, int n_experts, int n_expert_used,
    hipStream_t stream, const void * const * W_table = nullptr);

int qwen4exp_mmq_q6_K_moe_raw(
    const void * W, const float * X_f32, const int32_t * ids, float * out,
    int M, int K, int n_tokens, int n_experts, int n_expert_used,
    hipStream_t stream, const void * const * W_table = nullptr);

int qwen4exp_mmq_q5_K_moe_raw(
    const void * W, const float * X_f32, const int32_t * ids, float * out,
    int M, int K, int n_tokens, int n_experts, int n_expert_used,
    hipStream_t stream, const void * const * W_table = nullptr);

}
