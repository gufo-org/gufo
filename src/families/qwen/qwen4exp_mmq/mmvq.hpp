#pragma once
#include "common.hpp"
#include "moe_route.hpp"
#include "qwen4exp_mmq.h"

constexpr int MMVQ_MAX_BATCH_SIZE = 8;
// Q4_K/Q5_K verification: 16 sessions of up to 8 rows each.
constexpr int MMVQ_MAX_ROUTED_BATCH = 128;
// Rows of one grouped Q8_0 gate/up launch (mul_mat_vec_moe_gated).
constexpr int MMVQ_MAX_Q8_0_GATED_BATCH = 16;

// Resolve the first dense decode function before serving; launches no work.
int prepare_q8_decode();

static_assert(MMVQ_MAX_BATCH_SIZE == kMoeGroupTokens,
              "gate/up expert groups hold one batch of tokens");

// Tuned routed-vector batch limits for gfx1151.
constexpr __host__ __device__ int mmvq_moe_max_batch(ggml_type type) {
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ? 4 : 8;
}

void mul_mat_vec_q8_dispatch(const void* weights, const void* gate,
                            const block_q8_1* input, float* output,
                            int k, int rows, int tokens, int input_stride,
                            hipStream_t stream,
                            qwen4exp_mmq_progress* progress = nullptr);
// mul_mat_vec_q8_dispatch's ungated matrix-shape routes over a planar Q8_0
// head (q8_planar.hpp): the same logits bit for bit.
void mul_mat_vec_q8p_dispatch(const void* weights, const block_q8_1* input,
                              float* output, int k, int rows, int tokens,
                              int input_stride, hipStream_t stream);
// Q4_K dense rows for 1..8 tokens (the MTP draft head).
// The Q4_K draft head through its two-bit sketch: sketch logits for every
// row, then mul_mat_vec_q4k_dense<1>'s logit for each row within `margin`
// of the largest sketch logit. max_word and exited: zeroed words, zero again
// after, but `keep_max` leaves the largest logit for a launch over more rows
// of the same head, which then measures `margin` from the larger of the two.
// Rows mul_mat_vec_q4k_sketch_rows_dispatch takes per launch; its counters
// hold 2 + this many words.
constexpr int kMmvqSketchMaxRows = 8;

// mul_mat_vec_q4k_sketch_dispatch for 1..kMmvqSketchMaxRows rows: each row's logits equal its one-row launch's. counters[2 + t] holds row t's
// largest sketch logit during the launch, and after it for the rows t set in
// keep_max; counters[1] the exit count.
void mul_mat_vec_q4k_sketch_rows_dispatch(
    const void* codes, const void* scales, const float* row_scales,
    const void* weights, const block_q8_1* input, float* output,
    uint32_t* counters, int k, int rows, int tokens, int input_stride,
    int output_stride, float margin, hipStream_t stream, uint32_t keep_max);

void mul_mat_vec_q4k_sketch_dispatch(const void* codes, const void* scales,
                                     const float* row_scales,
                                     const void* weights,
                                     const block_q8_1* input, float* output,
                                     uint32_t* max_word, uint32_t* exited,
                                     int k, int rows, float margin,
                                     bool keep_max, hipStream_t stream);

void mul_mat_vec_q4k_dense_dispatch(const void* weights,
                                    const block_q8_1* input, float* output,
                                    int k, int rows, int tokens,
                                    int input_stride, hipStream_t stream);
void mul_mat_vec_q6k_dense_dispatch(const void* weights,
                                    const block_q8_1* input, float* output,
                                    int k, int rows, int tokens,
                                    int input_stride, hipStream_t stream);
// The down projection of moe_vector_projection's by_expert route over runs of
// slots sharing an expert, each expert row decoded once per run. Returns
// false when the shape keeps mul_mat_vec_moe_dispatch's per-slot kernel.
// runs: 1 + slots ints of scratch.
bool mul_mat_vec_moe_down_runs_dispatch(
    const void* weights, ggml_type type, const block_q8_1* input,
    const int32_t* sorted_ids, const int32_t* slot_of_rank, int32_t* runs,
    float* output, int k, int rows, int slots, int input_stride,
    hipStream_t stream, bool runs_ready = false);
extern int g_moe_down_route;

/// Inputs per launch of mul_mat_q6k_head_wmma_dispatch.
constexpr int kQ6KHeadWmmaTokens = 32;
void mul_mat_q6k_head_wmma_dispatch(const void* weights,
                                    const block_q8_1* input, float* output,
                                    int k, int rows, int tokens,
                                    int input_stride, hipStream_t stream);
void mul_mat_vec_moe_dispatch(const void* weights, ggml_type type,
                             const block_q8_1* input, const int32_t* ids, float* output,
                             int k, int rows, int tokens, int experts_used,
                             int input_stride, hipStream_t stream,
                             const int32_t* dst_slots = nullptr,
                             qwen4exp_mmq_progress* progress = nullptr);
// Scratch ints mul_mat_vec_moe_gated needs for 2..MMVQ_MAX_BATCH_SIZE tokens:
// a group per slot and two anchor lists.
constexpr int mmvq_moe_group_ints(int tokens, int experts_used) {
  return tokens * experts_used * (tokens + 1) + 2 * (tokens * experts_used + 1);
}

// A one-token gated launch can also write the down projection's input: the
// SwiGLU rows quantized in expert order, as quantize_row_q8_1_by_expert_hip
// writes them (sorted ids and slot of each rank included). The last block to
// finish a 32-row group quantizes it; counters (rows / 32 per slot, zeroed)
// are left zero again.
struct MoeDownQ8 {
  block_q8_1* y{nullptr};
  int32_t* sorted_ids{nullptr};
  int32_t* slot_of_rank{nullptr};
  uint32_t* counters{nullptr};
  int y_stride{0};  ///< blocks per quantized row
};

void mul_mat_vec_moe_gated(const void* gate, const void* up, ggml_type type,
                           const block_q8_1* input, const int32_t* ids,
                           int32_t* groups, float* output, int k, int rows,
                           int tokens, int experts_used, int input_stride,
                           hipStream_t stream, MoeDownQ8 down_q8 = {},
                           bool groups_ready = false,
                           qwen4exp_mmq_progress* progress = nullptr);

bool is_gfx1151_wave32();

// The eight routed Q8_0 experts of each of one to eight Qwen4-35B-A3B token
// rows in one launch (gfx1151): mul_mat_vec_moe_gated's SwiGLU rows and
// mul_mat_vec_moe_dispatch's down rows by slot, bit for bit. y holds the
// quantized down input, 16 blocks per slot; the kMoeFusedQ8State zeroed bytes
// of counters are left zero again.
constexpr int kMoeFusedQ8Slots = 8;
constexpr int kMoeFusedQ8Hidden = 2048;
constexpr int kMoeFusedQ8Ff = 512;
constexpr int kMoeFusedQ8Rows = 8;
constexpr int kMoeFusedQ8State = 512;
void mul_mat_vec_moe_fused_q8_dispatch(const void* gate, const void* up,
                                      const void* down,
                                      const block_q8_1* input,
                                      const int32_t* ids, float* gate_out,
                                      float* down_out, block_q8_1* y,
                                      uint32_t* counters, int tokens,
                                      hipStream_t stream);
// The word of `counters` that counts the launch's weights up to `total`, which
// covers eight different experts per token.
const uint32_t* moe_fused_q8_taken(const uint32_t* counters, int tokens,
                                  uint32_t* total);

// Rows over MMVQ_MAX_BATCH_SIZE: experts shared by 2..8 rows read their
// weights once; experts a single row uses take one wave32 per four rows. Both
// keep each slot's 32-lane dot reduction, so a row's result does not depend on
// the batch it shares.
void mul_mat_vec_moe_batch_wave32_split(const void* gate, const void* up,
                                       const block_q8_1* input,
                                       const int32_t* storage, float* output,
                                       int k, int rows, int tokens,
                                       int experts_used, int input_stride,
                                       hipStream_t stream, bool q5k = false);
