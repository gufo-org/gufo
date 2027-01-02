// SPDX-License-Identifier: MIT
#pragma once
#include <hip/hip_runtime.h>
#include <stddef.h>
#include <stdint.h>

// Whether slot rows of k values have a down view, the kernels that read them
// in expert order: Flash-Next (640) and Qwen4-35B-A3B (512). The 320 rows of a
// Flash-Next TP rank have none.
constexpr bool qwen4exp_mmq_moe_down_view(int k) {
  return k == 640 || k == 512;
}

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

int qwen4exp_mmq_q4_K_moe_pair_unique(const void* W_a, const void* W_b,
                                 const float* X_f32, const int32_t* ids,
                                 float* out_a, float* out_b, int M, int K,
                                 int n_tokens, int n_experts, int n_expert_used,
                                 hipStream_t stream);

// Where a launch says how far it is, for a reader that loads weights ahead of
// it (the engine's StepReader): `value` in *stage as it starts, then in *done
// (zero before) how many of its blocks have started. The call sets `blocks` to
// how many it launched, or to zero for a route that says nothing.
typedef struct {
  uint32_t* stage;
  uint32_t value;
  uint32_t* done;
  uint32_t blocks;
} qwen4exp_mmq_progress;

// Routed vector projection for GGML Q4_K/Q5_K/Q5_1/Q8_0. Optional paired
// weights use the same shape, routing and quantized input; both outputs are
// [n_tokens][n_expert_used][M]. W_b and out_b must be supplied together.
int qwen4exp_mmq_moe_vec(int weight_type, const void* W, const float* X_f32,
                    const int32_t* ids, float* out, int M, int K, int n_tokens,
                    int n_experts, int n_expert_used, hipStream_t stream,
                    const void* W_b = nullptr, float* out_b = nullptr,
                    qwen4exp_mmq_progress* progress = nullptr);

// The routed down projection (one expert per slot row) through a fixed
// route, for operator tests and benchmarks: -1 as qwen4exp_mmq_moe_vec
// chooses, 0 the per-slot kernel, otherwise an expert-run configuration
// (mul_mat_vec_moe_down_runs_dispatch).
int qwen4exp_mmq_moe_down_vec_route(int weight_type, const void* W,
                                    const float* X_f32, const int32_t* ids,
                                    float* out, int M, int K, int n_tokens,
                                    int n_experts, int route,
                                    hipStream_t stream);

// Q4_K dense projection (the MTP draft head) of 1-8 caller-quantized rows.
int qwen4exp_mmq_q4_K_dense_vec_preq(const void* W, const void* X_q8, float* out,
                                int M, int N, int K, hipStream_t stream);

// A Q6_K output head kept in its GGUF format, 1–8 caller-quantized rows.
int qwen4exp_mmq_q6_K_dense_vec_preq(const void* W, const void* X_q8, float* out,
                                int M, int N, int K, hipStream_t stream);

// The Q6_K output head on int8 WMMA, 1–32 caller-quantized rows in one
// weight pass; every row gets its one-row logits at any width.
int qwen4exp_mmq_q6_K_head_wmma_preq(const void* W, const void* X_q8, float* out,
                                     int M, int N, int K, hipStream_t stream);
// Rows per qwen4exp_mmq_q6_K_head_wmma_preq launch (32).
int qwen4exp_mmq_q6_K_head_rows(void);

// One caller-quantized row of the Q4_K draft head through its two-bit
// sketch (mul_mat_vec_q4k_sketch_dispatch): rows within `margin` of the
// largest sketch logit get the exact qwen4exp_mmq_q4_K_dense_vec_preq logit.
// With keep_max the largest logit stays in max_word (counters' first word by
// default), and the next launch on that word, over other rows of the head,
// measures `margin` from the largest of both.
int qwen4exp_mmq_q4_K_sketch_vec_preq(const void* codes, const void* scales,
                                 const float* row_scales, const void* W,
                                 const void* X_q8, float* out,
                                 uint32_t* counters, int M, int K, float margin,
                                 hipStream_t stream,
                                 uint32_t* max_word = nullptr,
                                 bool keep_max = false);

// qwen4exp_mmq_q4_K_sketch_vec_preq for N (1-8) caller-quantized rows, row
// t's logits at out + t * out_stride: each row gets its one-row launch's
// logits. counters holds qwen4exp_mmq_q4_K_sketch_counters() words, zero
// between launches; word 2 + t is row t's max_word, kept if bit t of keep_max
// is set.
int qwen4exp_mmq_q4_K_sketch_rows_preq(const void* codes, const void* scales,
                                       const float* row_scales, const void* W,
                                       const void* X_q8, float* out,
                                       uint32_t* counters, int M, int N, int K,
                                       int out_stride, float margin,
                                       hipStream_t stream,
                                       uint32_t keep_max = 0);
// Device counter words of the Q4_K draft head sketch.
int qwen4exp_mmq_q4_K_sketch_counters(void);

// The planar Q8_0 output head (q8_planar.hpp, head_screen.hip.cpp): an M x K
// Q8_0 head (M >= 256 a multiple of its group rows, at most 8; K a multiple
// of 256 up to 4096; 128-byte aligned) in its own bytes, laid out so that
// its screen reads half of them.
// 0 when qwen4exp_mmq_q8_0p_convert takes the Q8_0 head W; 1 when a scale
// leaves no room for the layout's codes (negative, non-finite or at least
// 2^-7) or the shape does not fit; < 0 on a HIP failure. Synchronizes
// `stream`.
int qwen4exp_mmq_q8_0p_convertible(const void* W, int M, int K,
                                   hipStream_t stream);
// Rewrites W in place as a planar head and returns 0, or returns
// qwen4exp_mmq_q8_0p_convertible's nonzero status, leaving it unchanged.
// Synchronizes `stream`.
int qwen4exp_mmq_q8_0p_convert(void* W, int M, int K, hipStream_t stream);
// qwen4exp_mmq_q8_0_dense_vec_preq (ungated) over a planar head: the same
// logits bit for bit, for N of 1 to 48 or a multiple of 32.
int qwen4exp_mmq_q8_0p_dense_vec_preq(const void* W, const void* X_q8,
                                      float* out, int M, int N, int K,
                                      hipStream_t stream);
// Head row `row` as K / 32 Q8_0 blocks at dst.
int qwen4exp_mmq_q8_0p_row_to_q8_0(const void* W, int M, int K, int row,
                                   void* dst, hipStream_t stream);
// The sketch of a planar head (head_sketch.hpp), which its screen
// scans instead of the head's upper bits. Returns 0, 1 when the head has none
// (values that are not finite, or only tiny ones), or < 0; its size is 0 for a
// shape without one (K other than 2048 and 2560). Synchronizes
// `stream`.
size_t qwen4exp_mmq_head_sketch_bytes(int M, int K);
int qwen4exp_mmq_q8_0p_head_sketch(const void* W, int M, int K, void* sketch,
                                   hipStream_t stream);
int qwen4exp_mmq_q6_Kp_head_sketch(const void* W, int M, int K, void* sketch,
                                   hipStream_t stream);

// Estimated logits of head rows 0 to `rows` - 1 from the sketch alone, for N
// (1 to QWEN4EXP_MMQ_SKETCH_INPUTS) rows of K half floats: a drafter's
// shortlist, whose rows the caller scores exactly. estimates[t * stride + r]
// has input t's; peaks[t * ceil(rows / 32) + g] orders its groups of 32 rows
// by their largest estimate (an unsigned word that grows with the float), 0
// for a group whose rows are all outside about the best third's range. Only
// the other groups' estimates are final: from both codes, -inf for a row out
// of that range. An input's results do not depend on the others'.
enum { QWEN4EXP_MMQ_SKETCH_INPUTS = 64 };
size_t qwen4exp_mmq_head_sketch_estimate_scratch_bytes(void);
int qwen4exp_mmq_head_sketch_estimate(const void* sketch, int M, int K,
                                      const void* X_f16, int N, int rows,
                                      float* estimates, int stride,
                                      uint32_t* peaks, void* scratch,
                                      hipStream_t stream);

// The screened head: for each of N (1-8) caller-quantized rows, the head rows
// that can be among its selection's `top` largest logits, with their exact
// qwen4exp_mmq_q8_0p_dense_vec_preq logits.
//
// One input row's selection. `quiet` and `allowed` number row masks (M bits
// each, whole words) of `masks`, or are -1. The rows whose bit is set in
// `quiet` (penalized tokens: a penalty lowers a logit by at most `penalty`,
// INFINITY for any amount) count towards `top` with their logit less
// `penalty`; those whose bit is clear in `allowed` (tokens a grammar
// excludes) are left out altogether. `top` is clamped to 1 to
// qwen4exp_mmq_q8_0p_screen_max_top().
typedef struct {
  uint32_t top;
  int32_t quiet;
  int32_t allowed;
  float span;
  float penalty;
} qwen4exp_mmq_screen_selection;
// A kept row and its logit.
typedef struct {
  uint32_t row;
  float value;
} qwen4exp_mmq_screen_entry;
// Entries of one input row in `kept`: a header whose value is the threshold,
// then, in no particular order, every row that is not left out and whose
// logit is finite and at least the threshold. When the last entry is written
// some may be missing. The threshold is at most the larger of the `top`-th
// largest logit that counts and the largest one less `span`, and -inf when
// neither is there.
enum { QWEN4EXP_MMQ_SCREEN_KEPT = 2048 };
// Device bytes of the scratch, zeroed once before the first launch.
size_t qwen4exp_mmq_q8_0p_screen_scratch_bytes(void);
// The largest `top` a screened head serves.
int qwen4exp_mmq_q8_0p_screen_max_top(void);
// kept[t * QWEN4EXP_MMQ_SCREEN_KEPT]: input row t's entries, in device or
// mapped host memory; the launch leaves unused entries as they are. `bounds`
// is scratch of N * M floats. `selections` (N of them) and `masks` are device
// memory read when the launch runs: one captured graph serves every
// selection. `sketch` is the head's sketch, or null to scan the head itself.
// `progress` counts the blocks that scan the sketch as they start.
int qwen4exp_mmq_q8_0p_screen_head_preq(
    const void* W, const void* sketch, const void* X_q8, float* bounds,
    void* scratch, int M,
    int N, int K, const qwen4exp_mmq_screen_selection* selections,
    const unsigned* masks, qwen4exp_mmq_screen_entry* kept,
    hipStream_t stream,
    qwen4exp_mmq_progress* progress = nullptr);

// logits[i]: head row rows[i]'s qwen4exp_mmq_q8_0p_dense_vec_preq logit for
// one caller-quantized row, for i < count; `rows` and `logits` may be mapped
// host memory.
int qwen4exp_mmq_q8_0p_head_rows_preq(const void* W, const void* X_q8, int M,
                                      int K, const int32_t* rows, int count,
                                      float* logits, hipStream_t stream);

// The screen of a BF16 output head (bf16_head_screen.hip.cpp): an M x 2048
// head (M >= 256, 16-byte aligned) in the GGUF's rows, scanned through its
// sketch (required), with exact logits for float inputs: those of the
// engine's decode GEMV (SmallGemm, SmallGemmC12) bit for bit. Otherwise as
// qwen4exp_mmq_q8_0p_head_sketch, _screen_head_preq (same scratch and limits)
// and _head_rows_preq.
int qwen4exp_mmq_bf16_head_sketch(const void* W, int M, int K, void* sketch,
                                  hipStream_t stream);
int qwen4exp_mmq_bf16_screen_head(
    const void* W, const void* sketch, const float* X, float* bounds,
    void* scratch, int M, int N, int K,
    const qwen4exp_mmq_screen_selection* selections, const unsigned* masks,
    qwen4exp_mmq_screen_entry* kept, hipStream_t stream,
    qwen4exp_mmq_progress* progress = nullptr);
int qwen4exp_mmq_bf16_head_rows(const void* W, const float* X, int M, int K,
                                const int32_t* rows, int count, float* logits,
                                hipStream_t stream);

// The planar Q6_K output head (q6k_planar.hpp, q6k_head_screen.hip.cpp): an
// M x 2048 Q6_K head (M >= 256 a multiple of 8, 128-byte aligned, gfx1151)
// in its own bytes, laid out so that its screen skips the codes' lower bits.
// 1 when this GPU takes an aligned M x K head, else 0: what a load can plan
// with before it has the rows.
int qwen4exp_mmq_q6_Kp_supported(int M, int K);
// 1 when qwen4exp_mmq_q6_Kp_convert takes such a head, else 0.
int qwen4exp_mmq_q6_Kp_convertible(const void* W, int M, int K);
// Rewrites W in place as a planar head; synchronizes `stream`.
int qwen4exp_mmq_q6_Kp_convert(void* W, int M, int K, hipStream_t stream);
// qwen4exp_mmq_q6_K_head_wmma_preq over a planar head: the same logits bit
// for bit, for N of 1 to qwen4exp_mmq_q6_K_head_rows().
int qwen4exp_mmq_q6_Kp_head_preq(const void* W, const void* X_q8, float* out,
                                 int M, int N, int K, hipStream_t stream);
// qwen4exp_mmq_q8_0p_screen_head_preq over a planar Q6_K head, with the same
// scratch and limits.
int qwen4exp_mmq_q6_Kp_screen_head_preq(
    const void* W, const void* sketch, const void* X_q8, float* bounds,
    void* scratch, int M,
    int N, int K, const qwen4exp_mmq_screen_selection* selections,
    const unsigned* masks, qwen4exp_mmq_screen_entry* kept,
    hipStream_t stream,
    qwen4exp_mmq_progress* progress = nullptr);

// qwen4exp_mmq_q8_0p_head_rows_preq over a planar Q6_K head.
int qwen4exp_mmq_q6_Kp_head_rows_preq(const void* W, const void* X_q8, int M,
                                      int K, const int32_t* rows, int count,
                                      float* logits, hipStream_t stream);

// Gate/up of 9-128 tokens over expert groups the caller already wrote from
// ids (RouterBatch; moe_route.hpp's layout, counters included). x_q8, when
// set, is x quantized as quantize_row_q8_1 does it. Same results as
// qwen4exp_mmq_moe_gated_vec. For gfx1151 Q4_K/Q5_K 512 x 2048 with eight
// slots, 4-8 tokens take RouterFused's narrow layout instead: one record
// per slot (expert, mask per token), then a count and its anchor indices.
int qwen4exp_mmq_moe_gated_vec_routed(int weight_type, const void* gate,
                                      const void* up, const float* x,
                                      const void* x_q8, const int32_t* ids,
                                      int32_t* groups, float* out, int m,
                                      int k, int tokens, int experts,
                                      int experts_used, hipStream_t stream);
// gfx1151 Wave32, 4..8 tokens with 8 slots each, Q5_K/Q6_K 512 -> 2048.
// scratch: 576 bytes per slot. groups: aligned int4 array, count in x of
// record zero, then (expert, first slot, low slot mask, high slot mask).
int qwen4exp_mmq_moe_down_vec_masks(int weight_type, const void* W,
                                    const float* x, void* scratch,
                                    const int32_t* groups, float* out,
                                    int slots, hipStream_t stream);

// The down projection of `slots` one-expert rows (qwen4exp_mmq_moe_vec with
// one expert per row) with the slot order and runs the caller already wrote
// from ids: order holds sorted_ids[slots], slot_of_rank[slots], runs.
int qwen4exp_mmq_moe_down_vec_routed(int weight_type, const void* W,
                                     const float* x, const int32_t* ids,
                                     int32_t* order, float* out, int m, int k,
                                     int slots, int experts,
                                     hipStream_t stream);

// Q4_K/Q5_K/Q8_0 gate/up for 1–8 tokens, with the SwiGLU result in out.
// Q4_K/Q5_K accept up to 128 independent rows, grouped by expert.
int qwen4exp_mmq_moe_gated_vec(int weight_type, const void* gate, const void* up,
                          const float* x, const int32_t* ids, float* out, int m,
                          int k, int tokens, int experts, int experts_used,
                          hipStream_t stream,
                          qwen4exp_mmq_progress* progress = nullptr);

// qwen4exp_mmq_moe_gated_vec over x already in qwen4exp_mmq_quantize_q8_1's layout.
int qwen4exp_mmq_moe_gated_vec_preq(int weight_type, const void* gate,
                               const void* up, const void* x_q8,
                               const int32_t* ids, float* out, int m, int k,
                               int tokens, int experts, int experts_used,
                               hipStream_t stream,
                               qwen4exp_mmq_progress* progress = nullptr);

// Whether qwen4exp_mmq_moe_gated_down_vec computes these rows in one launch:
// one to eight tokens' experts in the shapes and formats of Qwen4-35B-A3B and
// Qwen3.8-Flash-Next on gfx1151.
bool qwen4exp_mmq_moe_one_launch(int gate_type, int down_type, int m, int k,
                                 int experts_used, int tokens);
// The word of that launch's counters that rises as it takes its weights, zero
// before and after: bytes, up to those of experts_used experts per token. The
// ones that tokens have in common count from the start.
const uint32_t* qwen4exp_mmq_moe_one_launch_taken(const uint32_t* counters);
// One token's Q8_0 shared expert in one launch, where
// qwen4exp_mmq_shared_one_launch: the rows of the gated and the down
// qwen4exp_mmq_q8_0_dense_vec_preq with the quantization between them, bit for
// bit. counters as in qwen4exp_mmq_moe_gated_down_vec, which may not run beside
// it: the blocks of either wait for each other.
bool qwen4exp_mmq_shared_one_launch(int ff, int hidden);
int qwen4exp_mmq_shared_expert_vec(const void* gate, const void* up,
                              const void* down, const void* x_q8,
                              float* gate_out, float* down_out, int ff,
                              int hidden, uint32_t* counters,
                              hipStream_t stream);
// Routed gate/up (qwen4exp_mmq_moe_gated_vec_preq, SwiGLU rows in gate_out)
// and down projection (qwen4exp_mmq_moe_vec's expert-ordered route over those
// rows, into down_out) in one launch, or for one token of the other formats in
// two, of which the gated one also quantizes the down input. m must have a
// down view (qwen4exp_mmq_moe_down_view); counters holds
// experts_used * m / 32 zeroed words and is left zero.
int qwen4exp_mmq_moe_gated_down_vec(int gate_type, const void* gate,
                               const void* up, const void* x_q8,
                               const int32_t* ids, float* gate_out,
                               int down_type, const void* down,
                               float* down_out, int m, int k, int experts,
                               int experts_used, int tokens,
                               uint32_t* counters,
                               hipStream_t stream);

size_t qwen4exp_mmq_q8_1_bytes(int N, int K);

int qwen4exp_mmq_quantize_q8_1(const float* X_f32, void* X_q8, int N, int K,
                          hipStream_t stream);

// Exact decode arithmetic for 1–8 rows, or up to 32 ungated rows.
// Wide projections (M >= 8192, K = 2560) accept up to 48 ungated rows.
// The 320×10240 HC projection also accepts larger multiples of eight.
// Only N output rows are written.
int qwen4exp_mmq_q8_0_dense_vec_preq(const void* W_q8_0, const void* W_gate,
                                const void* X_q8, float* out_f32, int M, int N,
                                int K, hipStream_t stream,
                                qwen4exp_mmq_progress* progress = nullptr);

int qwen4exp_mmq_build_ids_maps(
        const int32_t * ids, int32_t * ids_src1, int32_t * ids_dst, int32_t * expert_bounds,
        int n_experts, int n_tokens, int n_expert_used, int nchannels_y, int si1, int sis1, hipStream_t stream);

int qwen4exp_mmq_q8_0_moe_raw(
    const void * W, const float * X_f32, const int32_t * ids, float * out,
    int M, int K, int n_tokens, int n_experts, int n_expert_used,
    hipStream_t stream);

// The activations of the routed launches, one row after another: per 128 of K
// values a 144-byte block of four FP16 pairs (step, step * sum) and 128 codes.
int qwen4exp_mmq_quantize_rows(const float* X, void* out, int K, int rows,
                               hipStream_t stream);

// The rows of the routed launches in their order: the picks of expert e are
// [bounds[e], bounds[e + 1]), by token, then slot. rows_token holds a pick's
// token, rows_slot its token * n_expert_used + slot.
int qwen4exp_mmq_routed_rows(const int* ids, int* bounds, int* rows_token,
                             int* rows_slot, int n_tokens, int n_experts,
                             int n_expert_used, hipStream_t stream);

int qwen4exp_mmq_q4_K_moe_raw(
    const void * W, const float * X_f32, const int32_t * ids, float * out,
    int M, int K, int n_tokens, int n_experts, int n_expert_used,
    hipStream_t stream);

int qwen4exp_mmq_q5_1_moe_raw(
    const void * W, const float * X_f32, const int32_t * ids, float * out,
    int M, int K, int n_tokens, int n_experts, int n_expert_used,
    hipStream_t stream);

int qwen4exp_mmq_q6_K_moe_raw(
    const void * W, const float * X_f32, const int32_t * ids, float * out,
    int M, int K, int n_tokens, int n_experts, int n_expert_used,
    hipStream_t stream);

int qwen4exp_mmq_q5_K_moe_raw(
    const void * W, const float * X_f32, const int32_t * ids, float * out,
    int M, int K, int n_tokens, int n_experts, int n_expert_used,
    hipStream_t stream);

// Two-stage MALL-resident MTP draft-head shortlist over a sketched output head
// (mtp_shortlist.hip.cpp): builds a 1-bit prefix split into a contiguous
// 1,024-dim lead and a row-major remainder from head_sketch_, shortlists top
// candidates, rescores them plus each session's draft table directly from the
// target head (planar Q6_K, planar Q8_0, or BF16), and emits greedy token +
// calibrated softmax confidence and/or top-64 candidates for up to 8 sessions.
enum {
  QWEN4EXP_MMQ_MTP_MAX_TOKENS = 8,
  QWEN4EXP_MMQ_MTP_BUCKETS = 128,
  QWEN4EXP_MMQ_MTP_PER_BUCKET = 4,
  QWEN4EXP_MMQ_MTP_SHORTLIST =
      QWEN4EXP_MMQ_MTP_BUCKETS * QWEN4EXP_MMQ_MTP_PER_BUCKET,
  QWEN4EXP_MMQ_MTP_CANDIDATES = 64,
};

enum {
  QWEN4EXP_MMQ_MTP_HEAD_Q8_0P = 0,
  QWEN4EXP_MMQ_MTP_HEAD_Q6_KP = 1,
  QWEN4EXP_MMQ_MTP_HEAD_BF16 = 2,
};

typedef struct {
  const int32_t* table_ids;
  int table_rows;
  const float* ext_logits;
  const int32_t* ext_ids;
  int ext_rows;
  int32_t* token_out;
  uint32_t* cand_ids_out;
  float* cand_logits_out;
  size_t* cand_size_out;
} qwen4exp_mmq_mtp_session;

typedef struct {
  qwen4exp_mmq_mtp_session seq[QWEN4EXP_MMQ_MTP_MAX_TOKENS];
  int count;
} qwen4exp_mmq_mtp_batch;

size_t qwen4exp_mmq_mtp_draft_table_bytes(int prefix, int K);
size_t qwen4exp_mmq_mtp_draft_lead_bytes(int prefix, int K);
int qwen4exp_mmq_mtp_draft_table_build(const void* head_sketch, int head_rows,
                                       int prefix, int K, void* table,
                                       hipStream_t stream);
size_t qwen4exp_mmq_mtp_shortlist_scratch_bytes(int table_cap);
int qwen4exp_mmq_mtp_shortlist_score(
    const void* head_sketch, const void* draft_table, const void* head,
    int head_fmt, int head_rows, int prefix, int K, const float* X_f32,
    const void* X_q8, int N, const qwen4exp_mmq_mtp_batch* batch, void* scratch,
    int table_cap, uint32_t* ext_max_words, uint32_t ext_max_mask,
    hipStream_t stream);
int qwen4exp_mmq_mtp_shortlist_finish(int N, int prefix,
                                      const qwen4exp_mmq_mtp_batch* batch,
                                      void* scratch, int table_cap,
                                      hipStream_t stream);

}
