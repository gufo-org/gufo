/* DeepSeek V4.1 Flash decode and prefill kernels.
 *
 * Each entry mirrors one operation of the official inference/model.py (and
 * the tools/models/deepseek41flash oracle) on fp32 device buffers, for `n`
 * consecutive tokens at positions pos0 .. pos0 + n - 1 (row-major, one row per
 * token). All launches use the legacy stream, like the rest of the backend.
 * Functions return 0 on success.
 *
 * Compressed-attention lengths follow the official causal rule: at position
 * p a ratio-r layer sees (p + 1) / r compressed rows. */
#pragma once

#include <hip/hip_runtime_api.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* After a launch that streams at least DS41_V41_BRIDGE_BYTES (about 60 us
 * of DRAM reads), an empty kernel launched on the null stream without its
 * barrier: the next ordered kernel then starts about 4 us sooner after the
 * long one ends (the command processor resolves the barrier of the packet
 * right behind a long kernel late). Smaller launches skip it, where the
 * extra packet costs more than it saves. Changes no ordering or results. */
#define DS41_V41_BRIDGE_BYTES (14ull << 20)
void ds41_v41_bridge(uint64_t bytes);

/* Orders launches on the null stream among themselves without its barrier.
 * A launch given a ticket is unordered: it may start before the launches ahead
 * of it end. The last ordinary launch ahead of it must have started with its
 * inputs complete, but for what the ticket's launches write, and the next
 * ordinary launch waits for it. The matvecs only add their steps to the
 * device counter `done` (zero at first) and to `count`; the route, plan and
 * expert launches first wait on the device until `done` reaches `count`.
 * `after` is a copy of a ticket: the launch is unordered and waits for the
 * steps counted when the copy was made. */
typedef struct {
  uint32_t* done;
  uint32_t count;
} ds41_v41_ticket;

/* Weights the next launches read, in the order they need them. */
typedef struct {
  const void* w[4];
  uint64_t bytes[4];
  uint32_t count;
} ds41_v41_read_list;
/* Reads the heads of the listed weights into the last level cache, a piece of
 * each in turn, until the ticket's steps are counted: for the time the GPU
 * would wait for them, as on a TP2 pair's exchange. Launched unordered after
 * the launch it fills in for; it writes nothing. */
int ds41_v41_read_ahead(const ds41_v41_read_list* list,
                        const ds41_v41_ticket* until);

/* One matrix, or routed experts' matrices, that a coming matvec of a few tokens
 * reads: `bytes` at w and, for a gate and up pair, as many at `up` beside
 * them. With ids, that many for each of `slots` experts: at w + id * bytes, or
 * at table[id] (and up_table[id]). A null w (and table) is not worth reading
 * ahead: it only keeps the place of what follows. */
typedef struct {
  const void* w;
  const void* up;
  const void* const* table;
  const void* const* up_table;
  const int32_t* ids;
  uint64_t bytes;
  uint32_t slots;
} ds41_v41_weights;
#define DS41_V41_READ_ON_MAX 24
typedef struct ds41_v41_read_on_list {
  ds41_v41_weights next[DS41_V41_READ_ON_MAX];
  uint32_t count;
} ds41_v41_read_on_list;
/* Reads the weights of the matvecs launched after this call, listed
 * in launch order, into the last level cache a few megabytes ahead of them, so
 * that DRAM stays busy while small kernels run and an exchange crosses the
 * link. It runs on a stream of its own beside the null stream and paces itself
 * by the bytes the matvecs have started to read. It writes nothing, ends
 * instead of waiting when its hardware queue holds other work behind it, and
 * otherwise waits for launches that do not come for a few milliseconds at most;
 * a list that differs from the launches costs time, not results. Without HSA
 * queues (Windows) it does nothing. The ids must hold the listed experts by the
 * time the matvec before them starts. */
int ds41_v41_read_on(const ds41_v41_read_on_list* list);
/* Waits until every ds41_v41_read_on has ended: before weights are freed. */
void ds41_v41_read_on_finish(void);

/* Guesses a layer's experts from the input of its attention, so that
 * ds41_v41_read_on can fetch the likeliest before the router has run on the
 * input of the experts. The sketch is the router w in four bits a weight, each
 * column times to / from: the weights of the norms ahead of the router and of
 * the attention, whose output is x. Of the first, second and third guess 96,
 * 89 and 79% are among the six routed experts. */
#define DS41_V41_ROUTE_GUESSES 6       // at most, of a layer
#define DS41_V41_ROUTE_GUESS_TOKENS 8  // at most
/* The sketch's bytes, 0 for a shape without one. */
uint64_t ds41_v41_route_sketch_bytes(uint32_t n_experts, uint32_t dim);
int ds41_v41_route_sketch(const uint16_t* w, const float* from, const float* to,
                          uint32_t n_experts, uint32_t dim, void* sketch);
/* Writes the `guesses` likeliest experts of n tokens, each once, the likeliest
 * first, and -1 for those that no token still names. Launched unordered: x must
 * be complete before the last ordinary launch, or once `after` is counted. */
int ds41_v41_guess_routes(const void* sketch, const float* x, uint32_t n,
                          const float* bias, int32_t* ids, uint32_t guesses,
                          uint32_t n_experts, uint32_t dim,
                          const ds41_v41_ticket* after = nullptr);

/* F16 weights, the same per-row sums as F32 weights (the conversion is exact).
 */
int ds41_v41_matmul_f16(const uint16_t* w, const float* x, float* out,
                        uint32_t rows, uint32_t k, uint32_t n);
/* out[t, r] = sum_k W[r, k] * x[t, k]; W is row-major BF16 or F32. A BF16
 * product of a few tokens may wait for the ticket `after` and count its steps
 * in `post` (ds41_v41_gemv); others return 1 when given one. */
int ds41_v41_matmul_bf16(const uint16_t* w, const float* x, float* out,
                         uint32_t rows, uint32_t k, uint32_t n,
                         const ds41_v41_ticket* after = nullptr,
                         ds41_v41_ticket* post = nullptr);
int ds41_v41_matmul_f32(const float* w, const float* x, float* out,
                        uint32_t rows, uint32_t k, uint32_t n,
                        ds41_v41_ticket* ticket = nullptr);

/* A type of ours beside the GGUF's: Q8_0 values that came from FP8 weights, in
 * 28 bytes per block of 32 instead of 34 (ds41_q8_levels.hpp). The matvecs and
 * ds41_v41_dense_f16 take it wherever they take Q8_0, with the same results. */
#define DS41_V41_Q8_LEVELS 108
#define DS41_V41_Q8_LEVELS_BLOCK_BYTES 28
/* Turns the m x k Q8_0 matrix at w into that type, in place and in
 * *packed_bytes bytes, rows evenly apart. Returns 1, or 0 with the matrix as it
 * was if any of its values is not of that kind, or -1. */
int ds41_v41_pack_q8_0(void* w, uint32_t m, uint32_t k, uint64_t* packed_bytes);
/* Another: MXFP4 rows of up to DS41_V41_MXFP4_ROWS_K values with their blocks'
 * exponents in three bits (ds41_mxfp4_rows.hpp), DS41_V41_MXFP4_ROW_BYTES(k)
 * instead of k / 32 * 17 bytes a row. The routed experts' kernels take it
 * wherever they take MXFP4, with the same results. */
#define DS41_V41_MXFP4_ROWS 139
#define DS41_V41_MXFP4_ROWS_K 5120
#define DS41_V41_MXFP4_ROW_BYTES(k) ((k) / 2 + ((k) > 2304 ? 64 : 32))
/* It holds a row whose exponent bytes lie between these two. */
constexpr bool ds41_v41_mxfp4_row_fits(uint32_t lowest, uint32_t highest) {
  return lowest >= 112 && lowest < 128 && highest - lowest < 8;
}
/* Queues the packing of `rows` MXFP4 rows of k values from w to `out` in that
 * type, adding to *misfits (device memory) the number of rows that it does not
 * hold; their packed ones are of no use. */
int ds41_v41_pack_mxfp4(const void* w, void* out, uint64_t rows, uint32_t k,
                        uint32_t* misfits, hipStream_t stream);
/* A checksum of up to 4 GiB, whole 16 bytes, that tells any one changed or two
 * exchanged 32-bit words. *device_sum is scratch in device memory. Waits for
 * the stream. */
int ds41_v41_checksum(const void* data, uint64_t bytes, uint64_t* device_sum,
                      uint64_t* sum, hipStream_t stream);

/* Decode projections y[c, r] = W[r] . x_c for Q5_K (13) or Q8_0 (8) W
 * ([m][k] in GGUF blocks, k % 256 == 0) and FP32 activations, for n tokens
 * (1 to DS41_V41_GEMV_MAX_TOKENS) read once per weight: row r of token c
 * reads x + c * x_stride + (r / rows_per_x) * k (rows_per_x 0: every row
 * reads x + c * x_stride) and writes y + c * y_stride + r. `slices` (1, 2, 4,
 * 8; <= 0 picks the default) waves share a row group. Every token sees the
 * arithmetic of a single-token launch. The launch counts its steps on `post`,
 * if set, and is unordered behind `after`, if set. Launches for several tokens
 * that may run beside each other each need another `area` (below
 * DS41_V41_GEMV_AREAS) of the scratch they sum in. Returns 1 for other types.
 */
#define DS41_V41_GEMV_MAX_TOKENS 16
#define DS41_V41_GEMV_AREAS 8
int ds41_v41_gemv(int type, const void* w, const float* x, float* y, uint32_t m,
                  uint32_t k, uint32_t rows_per_x, int slices, uint32_t n,
                  uint64_t x_stride, uint32_t y_stride,
                  const ds41_v41_ticket* after = nullptr,
                  ds41_v41_ticket* post = nullptr, uint32_t area = 0);
/* One token's y1 = A x (ma x ka, read as ds41_v41_gemv reads it with
 * rows_per_x; with wa_up, ds41_v41_gemv_swiglu's rows of wa and wa_up under
 * `limit`) followed by y2 = B y1 (mb x ma) in one launch on the null stream.
 * Covers two Q8_0 or two Q6_K matrices of 8 slices each, and their SwiGLU
 * pair of 8 slices before a matrix of 4 (Q8_0) or 2 (Q6_K) slices; every row
 * sums as in the separate launches. Returns 0, 1 when the launch failed, or
 * -1 without launching for other types, slices or shapes: the caller then
 * takes the two launches. */
/* With a ticket, each finished tile of y2 counts one step. An ordinary launch
 * must separate a chain from the second one after it. */
int ds41_v41_gemv_chain(int type, const void* wa, const void* wa_up,
                        float limit, const float* x, float* y1, uint32_t ma,
                        uint32_t ka, uint32_t rows_per_x, int slices_a,
                        const void* wb, float* y2, uint32_t mb, int slices_b,
                        ds41_v41_ticket* ticket = nullptr,
                        const ds41_v41_ticket* after = nullptr);
/* Two matrices of one type and width k over the same x in one launch:
 * y1 = W1 x (m1 rows), y2 = W2 x (m2 rows), for n tokens of k floats (y1, y2
 * rows m1, m2 floats). `after` and `post` as in ds41_v41_gemv. */
int ds41_v41_gemv_pair(int type, const void* w1, float* y1, uint32_t m1,
                       const void* w2, float* y2, uint32_t m2, const float* x,
                       uint32_t k, int slices, uint32_t n,
                       const ds41_v41_ticket* after = nullptr,
                       ds41_v41_ticket* post = nullptr);
/* Gate and up matrices of the same type and shape over one x, fused with the
 * SwiGLU of ds41_v41_swiglu (no weight): y = silu(min(gate x, limit)) *
 * clamp(up x, +-limit), for n tokens of k floats (y rows m floats). */
int ds41_v41_gemv_swiglu(int type, const void* gate, const void* up,
                         const float* x, float* y, uint32_t m, uint32_t k,
                         float limit, int slices, uint32_t n,
                         const ds41_v41_ticket* after = nullptr);
/* The drafter's output head: one bit a weight and an FP16 scale for each 256 of
 * a row, for `m` rows (a multiple of 32) of k columns (a multiple of 256, at
 * most 8,192). ds41_v41_draft_head stores y[c * m + r], the sketch's score of
 * row r for input x + c * k; an input's scores do not depend on n. */
#define DS41_V41_DRAFT_HEAD_INPUTS 20u
uint64_t ds41_v41_draft_head_bytes(uint32_t m, uint32_t k);
int ds41_v41_draft_head_encode(int type, const void* w, void* sketch,
                               uint32_t m, uint32_t k);
int ds41_v41_draft_head(const void* sketch, const float* x, float* y,
                        uint32_t m, uint32_t k, uint32_t n);
#define DS41_V41_MARKOV_RERANK_SCRATCH_BYTES 4096u
#define DS41_V41_MARKOV_MAX_BATCH 8u
struct ds41_v41_proposal;
/* What a draft row selects from its candidates' scores: the largest, a
 * ds41_v41_proposal draw (*draw a uniform in units of 2^-24), or, with *draw
 * the key of the target row it predicts (ds41_v41_draws), the largest score
 * plus DS41_V41_DRAFT_NOISE times that row's noise. The proposal of a keyed
 * row holds the largest candidate's softmax (masses[0], in 2^-24) and the
 * float the selected score leads the next by (masses[1]). */
enum {
  DS41_V41_SELECT_ARGMAX,
  DS41_V41_SELECT_PROPOSAL,
  DS41_V41_SELECT_KEYED
};
struct ds41_v41_markov_screen_batch {
  uint32_t count;
  uint32_t logit_row[DS41_V41_MARKOV_MAX_BATCH];
};
/* The Markov output table W2 (rank 256) in 4 bits, 128 bytes of codes and 16 of
 * scales a row: small enough to stay in the MALL between draft rows. */
int ds41_v41_quantize_markov_q4(const uint16_t* w2_f16, uint32_t* dst_qs,
                                uint16_t* dst_scales, uint32_t vocab);
/* Screens the vocabulary for desc.count draft rows: 256 candidates each by
 * approx_logits[logit_row[q]] + W2 markov_x[q], into scratch + q *
 * DS41_V41_MARKOV_RERANK_SCRATCH_BYTES. */
int ds41_v41_markov_q4_screen(const uint32_t* w2_qs, const uint16_t* w2_scales,
                              const float* markov_x, const float* approx_logits,
                              uint32_t vocab,
                              struct ds41_v41_markov_screen_batch desc,
                              void* scratch);
/* Scores one row's candidates exactly (exact_w head_x + w2 markov_x; without
 * exact_w the screen's scores stand) and stores the selected token. next_x, if
 * set, receives that token's row of `w1` (ds41_v41_gather_row). */
int ds41_v41_markov_q4_finish(int exact_type, const void* exact_w,
                              const float* head_x, uint32_t k,
                              const uint16_t* w2, const float* markov_x,
                              int selection, const uint64_t* draw,
                              float temperature, void* scratch,
                              struct ds41_v41_proposal* proposal,
                              int32_t* token, const void* w1, int w1_format,
                              float* next_x);
/* Decode routed experts in IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS,
 * IQ3_S, MXFP4, Q2_K or Q4_K with FP32 activations: y[s, 0:m] = W[ids[s]] x_s
 * for s < slots, x_s = x + (s / slots_per_x) * x_slot (x_slot 0 shares one
 * input); expert e's blocks start at w + e * expert_bytes, or at w_table[e]
 * when w_table holds the expert's base pointers (the streamed store's resident
 * slots and stage rows), and a negative id writes zeros unless zero_dropped is
 * 0, which leaves y[s] untouched for a later launch to fill. Every slot sees
 * the same arithmetic. Returns 1 for other types. */
int ds41_v41_gemv_experts(int type, const void* w, uint64_t expert_bytes,
                          const int32_t* ids, uint32_t slots, const float* x,
                          uint32_t x_slot, uint32_t slots_per_x, float* y,
                          uint32_t m, uint32_t k,
                          const void* const* w_table = nullptr,
                          int zero_dropped = 1);
/* Gate and up of the same experts (one type, same layout) over the inputs of
 * ds41_v41_gemv_experts, fused with the SwiGLU of ds41_v41_swiglu: y[s, r] =
 * route_w[s] * silu(min(gate, limit)) * clamp(up, +-limit); route_w may be
 * NULL. A ticket (resident weights only, may be NULL) launches it unordered,
 * after the launches that ticket counts: its workgroups take the wave slots the
 * launches ahead of it leave. */
int ds41_v41_gemv_experts_swiglu(
    int type, const void* gate, const void* up, uint64_t expert_bytes,
    const int32_t* ids, uint32_t slots, const float* x, uint32_t x_slot,
    uint32_t slots_per_x, const float* route_w, float limit, float* y,
    uint32_t m, uint32_t k, const void* const* w_table = nullptr,
    const void* const* w_up_table = nullptr, int zero_dropped = 1,
    const ds41_v41_ticket* ticket = nullptr);

/* Small batches of routed experts, each expert's weights decoded once for
 * all slots routed to it. ds41_v41_expert_plan groups the `slots` (<=
 * DS41_V41_EXPERT_PLAN_SLOTS) ids by expert into `plan`
 * (DS41_V41_EXPERT_PLAN_INTS(slots) device ints). The grouped GEMV then
 * computes ds41_v41_gemv_experts (w_up NULL) or, for the IQ1 and IQ2_XXS
 * types, ds41_v41_gemv_experts_swiglu over the planned slots; no expert may
 * occur more than `cols` (<= DS41_V41_EXPERT_PLAN_COLS) times, which top-k
 * routing of `cols` tokens guarantees. Each slot's result equals the
 * ungrouped launch bit for bit. `unordered` (up to 8 cols) launches the GEMV
 * beside the launch ahead of it, before which the plan and x must be complete.
 * With `after` those are ready at that ticket: the kernels that can wait for it
 * are launched unordered, the others as ever. */
#define DS41_V41_EXPERT_PLAN_SLOTS 128
#define DS41_V41_EXPERT_PLAN_COLS 16
#define DS41_V41_EXPERT_PLAN_INTS(slots) \
  (1 + (slots) * (4 + DS41_V41_EXPERT_PLAN_COLS))
/* The plan's experts in the order the grouped GEMV takes them, each once, then
 * -1 up to `slots` ints. */
static inline const int32_t* ds41_v41_plan_experts(const int32_t* plan,
                                                   uint32_t slots) {
  return plan + 1 + (uint64_t)slots * (3 + DS41_V41_EXPERT_PLAN_COLS);
}
int ds41_v41_expert_plan(const int32_t* ids, uint32_t slots, int32_t* plan,
                         ds41_v41_ticket* ticket = nullptr);
int ds41_v41_gemv_experts_grouped(
    int type, const void* w, const void* w_up, const float* route_w,
    float limit, uint64_t expert_bytes, const int32_t* plan, uint32_t slots,
    uint32_t cols, const float* x, uint32_t x_slot, uint32_t slots_per_x,
    float* y, uint32_t m, uint32_t k, const void* const* w_table = nullptr,
    const void* const* w_up_table = nullptr, int zero_dropped = 1,
    int unordered = 0, const ds41_v41_ticket* after = nullptr);

/* Batched dense projections (Q5_K, Q6_K, Q8_0) on the FP16 matrix cores: for
 * each group z < groups, out[t, z m + r] = W_z[r] . x[t, z k : z k + k] over n
 * tokens, W_z the z-th [m][k] matrix stored back to back; x rows hold groups *
 * k floats, rounded to FP16 as they are staged, and out rows groups * m floats;
 * non-finite outputs read as 0. With DS41_V41_DENSE_X_HALF in io the x rows are
 * already FP16 (the same results), with DS41_V41_DENSE_OUT_HALF out rows are
 * FP16 (rounded from the floats). With DS41_V41_DENSE_OUT_QROPE (one group,
 * m a multiple of 512) each 512-row head of a token is stored in
 * DS41_V41_QROPE_HEAD_BYTES: its first 448 rows as FP16 (rounded from the
 * floats), then its 64 rope rows as the floats, for ds41_v41_attention_qrope.
 * Rows of out lie out_stride values apart (0: packed), except with
 * DS41_V41_DENSE_OUT_QROPE, and rows of x x_stride values (0: packed; a
 * multiple of 8). Packed rows of a multiple of 2 KiB are slower to read: 11-22%
 * for o_a's against rows with DS41_V41_ROW_GAP values between them. Returns 1
 * for other types, m not a multiple of 256 or k not a multiple of 256. */
#define DS41_V41_DENSE_X_HALF 1u
#define DS41_V41_DENSE_OUT_HALF 2u
#define DS41_V41_DENSE_OUT_QROPE 4u
#define DS41_V41_QROPE_HEAD_BYTES (448u * 2u + 64u * 4u)
int ds41_v41_dense_f16(int type, const void* w, const void* x, void* out,
                       uint32_t m, uint32_t n, uint32_t k, uint32_t groups,
                       uint32_t io, uint32_t out_stride = 0,
                       uint32_t x_stride = 0);
#define DS41_V41_ROW_GAP 64u
/* out1 = W1 x and out2 = W2 x in one launch, as two ds41_v41_dense_f16
 * calls of one group (the same results): W1 [m1][k] and W2 [m2][k] of one
 * type share the x rows. m2 must be a multiple of 256 as well. */
int ds41_v41_dense_f16_pair(int type, const void* w1, void* out1, uint32_t m1,
                            const void* w2, void* out2, uint32_t m2,
                            const void* x, uint32_t n, uint32_t k, uint32_t io);
/* Slots per routed_f16 tile for `slots` routed slots over `n_experts`
 * experts: 128 once the experts average at least 64 slots each, where the
 * wider tile decodes each weight fragment for twice the products (IQ2_XS at
 * 384 experts: 7% faster at 64 per expert, 14% at 96; 3% slower at 44), else
 * 64. The width changes which workgroup computes an output, not its sum
 * order. */
inline uint32_t ds41_v41_routed_tile_slots(uint32_t slots, uint32_t n_experts) {
  return (uint64_t)slots >= 64ull * n_experts ? 128u : 64u;
}
/* Batched routed experts (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS; down
 * projections also IQ3_S, MXFP4 and Q2_K) on the FP16 matrix cores, with FP16
 * activations x. rows lists the slots grouped by expert, expert e owning
 * rows[bounds[e] .. bounds[e + 1]), and tiles[0:n_tiles] names tile_slots (64
 * or 128) of them each
 * as expert | index << 16 (see ds41_v41_routed_plan). A slot s reads x row s /
 * x_div. With w_up, y[s, r] = route_w[s] * silu(min(gate, limit)) * clamp(up,
 * +-limit), FP16 if y_half, else FP32; without it, y (FP32) [s, r] = (W x)[r].
 * Non-finite products read as 0. Returns 1 for other types or k not a multiple
 * of 256. */
int ds41_v41_routed_f16(int type, const void* w, const void* w_up,
                        uint64_t expert_bytes, const uint16_t* x,
                        uint32_t x_div, const int32_t* rows,
                        const int32_t* bounds, const int32_t* tiles,
                        uint32_t n_tiles, uint32_t tile_slots,
                        const float* route_w, float limit, void* y, int y_half,
                        uint32_t m, uint32_t k,
                        const void* const* w_table = nullptr,
                        const void* const* w_up_table = nullptr);
/* ds41_v41_routed_f16 for the slots at positions [lo, hi) of `rows` (the
 * tiles holding them run; only those rows are stored). With `sorted`, a
 * gate/up pair stores the row of position p at y row p, and a single
 * projection reads position p's activations from x row p (the sorted pair's
 * output); results are the unranged call's. A gate/up pair needs FP16
 * output (y_half) for a ranged or sorted call, whose rows may lie y_stride
 * values apart (0: packed). */
int ds41_v41_routed_f16_range(int type, const void* w, const void* w_up,
                              uint64_t expert_bytes, const uint16_t* x,
                              uint32_t x_div, const int32_t* rows,
                              const int32_t* bounds, const int32_t* tiles,
                              uint32_t n_tiles, uint32_t tile_slots,
                              const float* route_w, float limit, void* y,
                              int y_half, uint32_t m, uint32_t k,
                              const void* const* w_table,
                              const void* const* w_up_table, int32_t lo,
                              int32_t hi, int sorted, uint32_t y_stride = 0);
/* y[0:n] = x[0:n] rounded to FP16 (bits). */
int ds41_v41_to_half(const float* x, uint16_t* y, uint64_t n);
/* Host side: rows[slots], bounds[n_experts + 1] and tiles (at most
 * slots / tile_slots + n_experts entries) from the slot experts ids[slots],
 * tile_slots per tile; negative
 * ids are skipped. Returns the tile count. */
uint32_t ds41_v41_routed_plan(const int32_t* ids, uint32_t slots,
                              uint32_t n_experts, int32_t* rows,
                              int32_t* bounds, int32_t* tiles,
                              uint32_t tile_slots);

/* Device-side stable plan with the same layout. Supports 1..512 experts;
 * tiles has slots / tile_slots + n_experts entries, unused entries set to
 * -1. Launch
 * routed_f16 with that upper bound; unused tiles return before reading weights.
 */
int ds41_v41_routed_plan_device(const int32_t* ids, uint32_t slots,
                                uint32_t n_experts, int32_t* rows,
                                int32_t* bounds, int32_t* tiles,
                                uint32_t tile_slots);

/* dst[r, 0:cols] = src[r, 0:cols] for `rows` rows with the given strides
 * (floats). */
int ds41_v41_copy_rows(float* dst, uint64_t dst_stride, const float* src,
                       uint64_t src_stride, uint32_t rows, uint32_t cols);
/* Replicate each row of src[rows, dim] into h[rows, hc, dim] and write the
 * layer-0 one-hot pre-mix [1, 0, ...] into pre[rows, hc] (if non-NULL). */
int ds41_v41_init_hc(const float* src, float* h, float* pre, uint32_t hc,
                     uint32_t dim, uint32_t rows);

/* Independent device copies of count floats each, in one launch: the list
 * travels as the kernel argument, so it needs no staging buffer. */
#define DS41_V41_COPY_LIST 96
typedef struct ds41_v41_copy {
  float* dst;
  const float* src;
  uint32_t count;
} ds41_v41_copy;
typedef struct ds41_v41_copy_list {
  ds41_v41_copy copy[DS41_V41_COPY_LIST];
  uint32_t count;
} ds41_v41_copy_list;
/* With `after`, the sources are ready at that ticket (an unordered launch). */
int ds41_v41_copy_many(const ds41_v41_copy_list* list,
                       const ds41_v41_ticket* after = nullptr);

/* out[r] = weight * x[r] * rsqrt(mean(x[r]^2) + eps) for `rows` rows of n;
 * weight may be NULL. */
int ds41_v41_rms_norm(const float* x, const float* weight, float* out,
                      uint32_t rows, uint32_t n, float eps);

/* Rotate adjacent pairs of the last `rope_dim` values of each of `rows` rows
 * of `row_dim`. Row r sits at position pos0 + (r / rows_per_pos) * pos_step;
 * inv_freq has rope_dim/2 entries. */
int ds41_v41_rope_tail(float* x, uint32_t rows, uint32_t row_dim,
                       uint32_t rope_dim, const float* inv_freq, uint32_t pos0,
                       uint32_t rows_per_pos, uint32_t pos_step, int inverse);

/* In-place fake quantization (quantize then dequantize). rope_fp8 applies
 * ds41_v41_rope_tail (same arguments) and then FP8 E4M3 with a power-of-two
 * scale per 32 values (act_quant, ue8m0); row_dim and rope_dim are multiples
 * of 32. fp4 quantizes n values as FP4 E2M1 per `block` values with an E4M3
 * scale (e4m3_scale) or a power-of-two scale. */
int ds41_v41_rope_fp8(float* x, uint32_t rows, uint32_t row_dim,
                      uint32_t rope_dim, const float* inv_freq, uint32_t pos0,
                      uint32_t rows_per_pos, uint32_t pos_step, int inverse);
int ds41_v41_fp4_fake_quant(float* x, uint32_t n, uint32_t block,
                            int e4m3_scale);
/* ds41_v41_rope_tail (step 1) and then ds41_v41_fp4_fake_quant with a
 * power-of-two scale per 32 values, in one launch. Here and in the functions
 * with the same two parameters: `after`, when set, makes the launch unordered
 * behind that ticket's steps, and `post`, when set, counts the launch's own. */
int ds41_v41_rope_fp4(float* x, uint32_t rows, uint32_t row_dim,
                      uint32_t rope_dim, const float* inv_freq, uint32_t pos0,
                      uint32_t rows_per_pos, const ds41_v41_ticket* after,
                      ds41_v41_ticket* post);
/* FP4 rows: E2M1 codes two per byte (even value in the low nibble), dim / 2
 * bytes per row, and one scale byte per `block` values: the E4M3FN encoding
 * (e4m3_scale) or the float exponent field of a power-of-two scale. The
 * compressed KV rows use block 16 with E4M3 scales, the index-K rows block 32
 * with power-of-two scales. */
typedef struct ds41_fp4_rows {
  const uint8_t* codes;
  const uint8_t* scales;
} ds41_fp4_rows;
/* The same quantization of x packed into codes/scales (exact: decoding
 * returns the quantized floats); x is kept. */
int ds41_v41_fp4_store(const float* x, uint8_t* codes, uint8_t* scales,
                       uint32_t n, uint32_t block, int e4m3_scale);
/* qr = RMSNorm(qa) * q_weight, and kvn = RMSNorm(kv) * kv_weight followed by
 * ds41_v41_rope_fp8 (token t at pos0 + t), for n tokens in one launch. With
 * qr_half set, qr is also stored there rounded to FP16 (q_dim per token). With
 * a ticket, the launch is unordered behind its steps and adds its own. */
int ds41_v41_q_kv_norm(const float* qa, const float* q_weight, float* qr,
                       uint16_t* qr_half, uint32_t q_dim, const float* kv,
                       const float* kv_weight, float* kvn, uint32_t kv_dim,
                       uint32_t rope_dim, const float* inv_freq, uint32_t pos0,
                       uint32_t n, float eps,
                       ds41_v41_ticket* ticket = nullptr);
/* Batched q_kv_norm over n_jobs contiguous chunks of rows_per_job tokens each,
 * where job j uses inv_freqs[j] and pos0s[j]. */
int ds41_v41_q_kv_norm_batch(const float* qa, const float* q_weight, float* qr,
                             uint16_t* qr_half, uint32_t q_dim, const float* kv,
                             const float* kv_weight, float* kvn,
                             uint32_t kv_dim, uint32_t rope_dim,
                             const float* const* inv_freqs,
                             const uint32_t* pos0s, uint32_t n_jobs,
                             uint32_t rows_per_job, float eps);

/* `parts` projections of the same tokens, each with a norm weight and a ring of
 * its own: token t's row of part p, x[p * part_rows + t], goes through
 * ds41_v41_q_kv_norm's KV norm, rotation (at pos0 + t) and rounding into row
 * p * window + (pos0 + t) % window of `ring`. */
#define DS41_V41_RING_PARTS 3
typedef struct ds41_v41_ring_rows_desc {
  const float* x;
  const float* weight[DS41_V41_RING_PARTS];
  float* ring;
  const float* inv_freq;
  uint32_t parts, part_rows, window, dim, rope_dim;
} ds41_v41_ring_rows_desc;
int ds41_v41_ring_rows(const ds41_v41_ring_rows_desc* desc, uint32_t pos0,
                       uint32_t n, float eps);

/* mHC per token. mixes[t, 24] = (fn . flatten(h[t])) * rsqrt(mean(h[t]^2) +
 * eps). */
int ds41_v41_hc_mixes(const float* fn, const float* h, float* mixes,
                      uint32_t hc, uint32_t dim, float eps, uint32_t n);
/* Split mixes into pre[t, hc], post[t, hc] and Sinkhorn-normalized comb[t,
 * hc*hc]. */
int ds41_v41_hc_sinkhorn(const float* mixes, const float* scale,
                         const float* base, float* pre, float* post,
                         float* comb, uint32_t hc, uint32_t iters, float eps,
                         uint32_t n);
/* The most tokens an `unordered` hc_mix takes. */
#define DS41_V41_MIX_UNORDERED_ROWS 40u
/* hc_mixes followed by hc_sinkhorn (iters, hc_eps); up to 16 tokens run as one
 * kernel, the only form that takes a stream (larger batches need a null one).
 * `unordered` runs up to DS41_V41_MIX_UNORDERED_ROWS tokens as that kernel, in
 * a launch on the null stream that may start before the launches ahead of it
 * end. Its inputs must be complete when the launch right before it starts; the
 * next ordinary launch waits for both. The kernel keeps its partial sums in
 * memory that all launches on the null stream share: put an ordinary launch
 * between two unordered ones. Mixes on a stream have their own: they may
 * overlap the null stream's mixes, but not another stream's. */
int ds41_v41_hc_mix(const float* fn, const float* h, const float* scale,
                    const float* base, float* mixes, float* pre, float* post,
                    float* comb, uint32_t hc, uint32_t dim, float eps,
                    uint32_t iters, float hc_eps, uint32_t n,
                    hipStream_t stream, int unordered,
                    const ds41_v41_ticket* after = nullptr);
/* An unordered hc_mix of up to 16 tokens in two halves, for ranks that divide
 * the rows of `fn` ([rows, width]): each writes its rows' mixes, packed per
 * token, and once all of a token's mixes are together the finish makes `pre`,
 * `post` and `comb` of them, bit for bit those of hc_mix. The rows share the
 * null stream's partial sums, as above. The finish is an ordinary launch, or
 * behind `after` an unordered one. */
int ds41_v41_hc_mix_rows(const float* fn, const float* h, float* out,
                         uint32_t rows, uint32_t width, float eps, uint32_t n,
                         const ds41_v41_ticket* after);
int ds41_v41_hc_mix_finish(const float* mixes, const float* scale,
                           const float* base, float* pre, float* post,
                           float* comb, uint32_t hc, uint32_t iters,
                           float hc_eps, uint32_t n,
                           const ds41_v41_ticket* after);
/* x[t, i] = sum_c pre[t, c] * h[t, c, i]; out[t] = weight * RMSNorm(x[t]). */
int ds41_v41_hc_collapse_norm(const float* h, const float* pre,
                              const float* weight, float* out, uint32_t hc,
                              uint32_t dim, float eps, uint32_t n,
                              hipStream_t stream = nullptr);
/* Batched hc_mixes and hc_collapse_norm over one read of the state: with y,
 * the state is first ds41_v41_hc_expand_sum(x, y, rows, h, post, comb) and
 * stored to h_out, otherwise it is h. mixes come from fn, xn from pre and
 * norm_w; xn_half gets xn's rows as ds41_v41_to_half rounds them. xn or
 * xn_half may be NULL. Without rows h_out may be NULL as well: the expanded
 * state is then left to ds41_v41_hc_state_pass_deferred. Returns 1 for hc !=
 * 4, dim not a multiple of 256 up to 8192, or rows without y or h_out. */
int ds41_v41_hc_state_pass(const float* y, const float* x, uint32_t rows,
                           const float* post, const float* comb, const float* h,
                           float* h_out, const float* pre, const float* norm_w,
                           float* xn, uint16_t* xn_half, const float* fn,
                           float* mixes, uint32_t hc, uint32_t dim, float eps,
                           uint32_t n);
/* The FFN close after an attention close (y0, post0, comb0) that stored no
 * state: h holds the state both start from and is left as
 * ds41_v41_hc_state_pass(y, x, rows, ...) would leave it after that close had
 * stored its own, bit for bit, without writing and reading that state (4 dim
 * floats a token each way). dim up to 5120. A TP2 rank, whose y holds the
 * gathered sums of its routed rows, passes rows = 0 and a NULL x. */
int ds41_v41_hc_state_pass_deferred(
    const float* y0, const float* post0, const float* comb0, const float* y,
    const float* x, uint32_t rows, const float* post, const float* comb,
    float* h, const float* pre, const float* norm_w, float* xn,
    uint16_t* xn_half, const float* fn, float* mixes, uint32_t hc, uint32_t dim,
    float eps, uint32_t n);
/* out[t, b, i] = post[t, b] * y[t, i] + sum_a comb[t, a, b] * residual[t, a,
 * i]. */
int ds41_v41_hc_expand(const float* y, const float* residual, const float* post,
                       const float* comb, float* out, uint32_t hc, uint32_t dim,
                       uint32_t n);
/* ds41_v41_hc_expand with y[t] = extra[t] + sum_r x[t, r, :]; extra may be
 * NULL. */
int ds41_v41_hc_expand_sum(const float* x, const float* extra, uint32_t rows,
                           const float* residual, const float* post,
                           const float* comb, float* out, uint32_t hc,
                           uint32_t dim, uint32_t n);
/* out[t, i] = extra[t, i] + sum_r x[t, r, i], summed in the order the hc
 * expand kernels sum their y; extra may be NULL. A TP2 rank sums its columns
 * of the routed and shared rows, and the hc kernels take the gathered y as
 * their extra with no rows. */
int ds41_v41_slot_sum(const float* x, const float* extra, uint32_t rows,
                      float* out, uint32_t dim, uint32_t n);
/* Fused decode hc_expand + hc_collapse_norm (hc == 4): writes expanded state
 * `out` and immediately collapses+RMSNorms it with `pre` and `norm_w` into
 * `xn`. */
/* With a ticket, the launch is unordered, waits on the device for the ticket's
 * steps and counts one for each token once `out` and `xn` are stored: every
 * other input must be ready behind an ordinary launch. */
int ds41_v41_hc_expand_collapse_norm(
    const float* y, const float* residual, const float* post, const float* comb,
    float* out, const float* pre, const float* norm_w, float* xn, uint32_t hc,
    uint32_t dim, float eps, uint32_t n, ds41_v41_ticket* ticket = nullptr);
int ds41_v41_hc_expand_sum_collapse_norm(const float* x, const float* extra,
                                         uint32_t rows, const float* residual,
                                         const float* post, const float* comb,
                                         float* out, const float* pre,
                                         const float* norm_w, float* xn,
                                         uint32_t hc, uint32_t dim, float eps,
                                         uint32_t n);

/* Ratio-r compressor over n tokens: token t stores (kv[t], score[t]) in
 * frontier slot (pos0 + t) % r; each token that completes a group appends
 * the softmax(score)-weighted sum over the r slots to out, in order. */
int ds41_v41_compress_pool(const float* kv, const float* score, float* state_kv,
                           float* state_score, uint32_t pos0, uint32_t n,
                           uint32_t ratio, float* out, uint32_t dim);
/* For a few tokens, in one launch each and with the same results as the
 * separate ones. compress_rows: the rows that the n tokens complete
 * (ds41_v41_compress_pool; with ratio 1 each token's kv, and no state), their
 * ds41_v41_rms_norm in `latent`, and that rotated (ds41_v41_rope_tail at the
 * first position of each row) in codes and scales (ds41_v41_fp4_store, block 16
 * with E4M3 scales). index_keys: `rows` rows normed, rotated and stored
 * likewise with block 32 and power-of-two scales. The codes start at the first
 * row written. */
int ds41_v41_compress_rows(const float* kv, const float* score, float* state_kv,
                           float* state_score, uint32_t pos0, uint32_t n,
                           uint32_t ratio, const float* weight, float eps,
                           float* latent, uint32_t dim, uint32_t rope_dim,
                           const float* inv_freq, uint8_t* codes,
                           uint8_t* scales, const ds41_v41_ticket* after,
                           ds41_v41_ticket* post);
int ds41_v41_index_keys(const float* x, const float* weight, uint32_t rows,
                        uint32_t n, float eps, uint32_t rope_dim,
                        const float* inv_freq, uint32_t pos0, uint32_t pos_step,
                        uint8_t* codes, uint8_t* scales,
                        const ds41_v41_ticket* after, ds41_v41_ticket* post);

/* score[t, j] = sum_h relu(q[t, h] . k_j) * w[t, h] * w_scale for the
 * j < (pos0 + t + 1) / ratio compressed rows (FP4 index-K rows); rows have
 * score_stride floats. With a ticket, here and in the mask and top-k below,
 * the launches are unordered and run one behind the other after the ticket's
 * steps; returns 1 for a batch whose kernels cannot. `wide`: up to four rows
 * also take the matrix cores' kernel for more, as rows of a longer batch. */
int ds41_v41_indexer_score(const float* q, ds41_fp4_rows keys, const float* w,
                           float w_scale, float* score, uint64_t score_stride,
                           uint32_t pos0, uint32_t n, uint32_t ratio,
                           uint32_t heads, uint32_t head_dim,
                           ds41_v41_ticket* ticket = nullptr,
                           bool wide = false);
/* Masked WMMA indexer scoring for candidate-filtered layers (block size 8):
 * skips zero-mask tiles/waves and writes -inf for masked-out positions. */
int ds41_v41_indexer_score_masked(const float* q, ds41_fp4_rows keys,
                                  const float* w, float w_scale, float* score,
                                  uint64_t score_stride, const uint32_t* mask,
                                  uint64_t mask_stride, uint32_t pos0,
                                  uint32_t n, uint32_t ratio, uint32_t heads,
                                  uint32_t head_dim,
                                  ds41_v41_ticket* ticket = nullptr,
                                  bool wide = false);
/* Small-batch (1-4 rows), 32-head, D128 scores restricted to 8-row
 * candidate blocks. The mask must select min(candidate_stride, visible
 * blocks) blocks. Scratch holds n * candidate_stride uint32 block ids.
 * Unselected scores become -inf; selected scores keep dense FP32 numerics. */
int ds41_v41_indexer_score_candidates(
    const float* q, ds41_fp4_rows keys, const float* w, float w_scale,
    float* score, uint64_t score_stride, const uint32_t* mask,
    uint64_t mask_stride, uint32_t* candidates, uint32_t candidate_stride,
    uint32_t pos0, uint32_t n, uint32_t ratio,
    ds41_v41_ticket* ticket = nullptr);
/* Candidate blocks per token: max over `block`-row blocks, newest block
 * forced in, keep the top `topk_blocks`; writes the keep bit of block b as
 * bit b % 32 of mask[t, b / 32], mask_stride words per token. block_scratch
 * holds n * block_stride floats (at least one per block), select_scratch
 * n * topk_blocks. */
int ds41_v41_candidate_mask(const float* score, uint64_t score_stride,
                            uint32_t* mask, uint64_t mask_stride,
                            float* block_scratch, uint64_t block_stride,
                            uint32_t* select_scratch, uint32_t pos0, uint32_t n,
                            uint32_t ratio, uint32_t block,
                            uint32_t topk_blocks,
                            ds41_v41_ticket* ticket = nullptr);
/* score[t, j] = -inf where the keep bit of block j / block is clear. */
int ds41_v41_apply_mask(float* score, uint64_t score_stride,
                        const uint32_t* mask, uint64_t mask_stride,
                        uint32_t pos0, uint32_t n, uint32_t ratio,
                        uint32_t block, ds41_v41_ticket* ticket = nullptr);
/* out[t, 0:k_t] = indices of the k_t = min(k, len_t) largest scores of token
 * t, len_t = ceil(((pos0 + t + 1) / ratio) / div); rows of out hold k. */
int ds41_v41_topk(const float* score, uint64_t score_stride, uint32_t* out,
                  uint32_t k, uint32_t pos0, uint32_t n, uint32_t ratio,
                  uint32_t div, ds41_v41_ticket* ticket = nullptr);
/* ds41_v41_topk with div 1: the same picks in the same order, faster for a few
 * tokens over long rows. With `candidates` (the scratch of
 * ds41_v41_indexer_score_candidates, still as that call left it) the scores
 * outside these blocks are -INFINITY. `scratch`, scratch_stride floats per
 * token, is overwritten; ds41_v41_candidate_mask's block_scratch serves. */
int ds41_v41_topk_few(const float* score, uint64_t score_stride,
                      const uint32_t* candidates, uint32_t candidate_stride,
                      float* scratch, uint64_t scratch_stride, uint32_t* out,
                      uint32_t k, uint32_t pos0, uint32_t n, uint32_t ratio,
                      ds41_v41_ticket* ticket = nullptr);

/* Sparse attention for n queries. Token t at p = pos0 + t attends the window
 * positions max(0, p - window + 1, min(floor, p)) .. p, read from `ring`
 * (slot pos % window, positions before pos0) and from `chunk` (row
 * pos - pos0), plus
 * min(k, (p + 1) / ratio) compressed rows comp[idx[t, j]] (FP4 KV rows; none
 * when ratio is 0). Keys equal values; sinks join the softmax denominator.
 * q/out are [n, heads, head_dim]. With inv_freq, q is first rotated as by
 * ds41_v41_rope_tail (rows_per_pos heads, step 1; q may be rotated in place)
 * and out gets ds41_v41_rope_fp8's inverse rotation and FP8 rounding
 * (rope_scratch: n * rope_dim floats).
 * With `partial` (n * heads * DS41_V41_ATTN_PARTIAL_PER_HEAD floats),
 * batches of up to DS41_V41_ATTN_SPLIT_MAX_TOKENS rows split each row across
 * its own blocks, with the arithmetic of a single-row launch. Without it,
 * batches from DS41_V41_ATTN_SPLIT_TOKENS rows take the matrix cores; only
 * that form takes out_half, which then receives the output rows as FP16 in
 * place of out, half_stride values apart (0: packed), and returns 1 for
 * out_half on a batch of another form.
 * With ring_store (ring, writable; n <= window, head_dim 512), chunk's rows
 * then go to their slots, as the window ring's newest rows. The launches of the
 * `partial` form, and only they, count their steps on `ticket`, if there is
 * one; with `after`, q and chunk are ready at that ticket. */
#define DS41_V41_ATTN_SPLIT_TOKENS 8u
#define DS41_V41_ATTN_SPLIT_MAX_TOKENS 16u
#define DS41_V41_ATTN_PARTIAL_PER_HEAD (10u * 516u)
int ds41_v41_attention(
    float* q, const float* ring, const float* chunk, uint32_t window,
    uint32_t floor, ds41_fp4_rows comp, const uint32_t* idx, uint32_t k,
    uint32_t ratio, const float* sinks, float* out, uint16_t* out_half,
    float* partial, uint32_t pos0, uint32_t n, uint32_t heads,
    uint32_t head_dim, float scale, const float* inv_freq, uint32_t rope_dim,
    float* rope_scratch, float* ring_store, ds41_v41_ticket* ticket = nullptr,
    const ds41_v41_ticket* after = nullptr, uint32_t half_stride = 0);
/* ds41_v41_attention's matrix-core form (n >= DS41_V41_ATTN_SPLIT_TOKENS,
 * D512, 64 rope dimensions) taking q as DS41_V41_DENSE_OUT_QROPE heads: the
 * same results as the FP32 rows, with 44% fewer Q bytes. */
int ds41_v41_attention_qrope(const void* q, const float* ring,
                             const float* chunk, uint32_t window,
                             uint32_t floor, ds41_fp4_rows comp,
                             const uint32_t* idx, uint32_t k, uint32_t ratio,
                             const float* sinks, float* out, uint16_t* out_half,
                             uint32_t pos0, uint32_t n, uint32_t heads,
                             uint32_t head_dim, float scale,
                             const float* inv_freq, uint32_t rope_dim,
                             float* rope_scratch, uint32_t half_stride = 0);

/* Routing per token: scores = sqrt(softplus(logits)); top-k of scores + bias;
 * weights normalized and multiplied by route_scale. ids/weights are [n, k].
 * ranked (may be NULL): [n, ranks] rows (k < ranks <= 16) of the top `ranks`
 * picks in order, -1 for none: the ids, then the next ranks; ids and weights
 * are the same as without it. */
int ds41_v41_route(const float* logits, const float* bias, int32_t* ids,
                   float* weights, uint32_t n_experts, uint32_t k,
                   float route_scale, uint32_t n, int32_t* ranked,
                   uint32_t ranks, ds41_v41_ticket* ticket = nullptr);
/* Decode BF16 router matvec + top-k route for n <= 32 tokens and
 * n_experts <= 512. Writes logits as matmul_bf16_vec8 and selects ids/weights
 * (and ranked) bit-identically to ds41_v41_route. Runs on `stream`;
 * a ticket (null stream only, may be NULL) launches it unordered, waiting on
 * the device for `after`, if set. With `landed`, `ranked` and it are host
 * memory the device writes coherently: each token adds one to it once its
 * ranked row is there, so the host reads the routes without waiting for the
 * kernel to retire.
 *
 * With `sketch`, for n <= DS41_V41_ROUTER_SKETCH_TOKENS, only the rows of the
 * experts that can still be routed are read: ids, weights and ranked are the
 * same, and the other experts' logits -INFINITY. The meter then counts the
 * sketch's bytes. With `plan` (not on a stream), ds41_v41_expert_plan's groups
 * of the n * k routes are left there too. */
#define DS41_V41_ROUTER_FUSED_MAX_TOKENS 32
#define DS41_V41_ROUTER_SKETCH_TOKENS 8
int ds41_v41_router_bf16_route(
    const uint16_t* w, const float* x, float* logits, const float* bias,
    int32_t* ids, float* weights, uint32_t n_experts, uint32_t dim, uint32_t k,
    float route_scale, uint32_t n, hipStream_t stream, int32_t* ranked,
    uint32_t ranks, ds41_v41_ticket* ticket = nullptr,
    const ds41_v41_ticket* after = nullptr, uint32_t* landed = nullptr,
    void* sketch = nullptr, int32_t* plan = nullptr);
/* One layer's router in four bits a weight, with room for the launches that
 * use it. Its bytes, 0 for a shape without one; its first bytes, which a launch
 * reads whole; and the sketch of the BF16 rows w. */
uint64_t ds41_v41_router_sketch_bytes(uint32_t n_experts, uint32_t dim);
uint64_t ds41_v41_router_sketch_read(uint32_t n_experts);
int ds41_v41_router_sketch(const uint16_t* w, uint32_t n_experts, uint32_t dim,
                           void* sketch);

/* out[s, i] = weight[s] * silu(min(gate, limit)) * clamp(up, -limit, limit);
 * weight may be NULL. */
int ds41_v41_swiglu(const float* gate, const float* up, const float* weight,
                    float* out, uint32_t rows, uint32_t n, float limit);
/* ds41_v41_swiglu without weights, its values rounded to FP16 (bits) as the
 * FP16 matrix kernels round FP32 activations; rows of out lie `stride` values
 * apart. */
int ds41_v41_swiglu_half(const float* gate, const float* up, uint16_t* out,
                         uint32_t rows, uint32_t n, uint32_t stride,
                         float limit);

/* Engram: kv[t] holds hc keys then one value of `dim` each. Per copy c,
 * h[t, c] += sigmoid(signed_sqrt(dot)) * value. weight is F32 [hc, dim], the
 * checkpoint's q * k. */
int ds41_v41_engram_gate(float* h, const float* kv, const float* weight,
                         uint32_t hc, uint32_t dim, float eps, uint32_t n);

/* DSpark block attention: each of the n_block queries attends the ring rows
 * of positions first .. first + n_ring - 1 (slot pos % window) and all
 * n_block rows of block_kv, with sinks; keys equal values. No rotation. */
int ds41_v41_dspark_attention(const float* q, const float* ring, uint32_t first,
                              uint32_t n_ring, uint32_t window,
                              const float* block_kv, uint32_t n_block,
                              const float* sinks, float* out, uint32_t heads,
                              uint32_t head_dim, float scale);
/* Fused and batched DSpark block attention: applies forward rope_tail(q) on
 * load and inverse rope_fp8(out) on store (when job.inv_freq is non-NULL) for
 * n_jobs independent sessions in one launch. */
typedef struct ds41_dspark_attn_job {
  const float* q;
  const float* ring;
  const float* block_kv;
  float* out;
  const float* inv_freq;
  uint32_t first;
  uint32_t n_ring;
  uint32_t pos0;
} ds41_dspark_attn_job;
int ds41_v41_dspark_attention_rope_batch(const ds41_dspark_attn_job* jobs,
                                         uint32_t n_jobs, uint32_t window,
                                         uint32_t n_block, const float* sinks,
                                         uint32_t heads, uint32_t head_dim,
                                         uint32_t rope_dim, float scale);
/* out[t * out_stride + i] = mean over the hc streams of h[t, :, i]. */
int ds41_v41_hc_mean(const float* h, float* out, uint64_t out_stride,
                     uint32_t hc, uint32_t dim, uint32_t n);
enum { DS41_V41_ROW_F32, DS41_V41_ROW_BF16, DS41_V41_ROW_F16 };
/* out[0:rank] = row tokens[index] of an F32, BF16 or F16 table
 * (DS41_V41_ROW_*). */
int ds41_v41_gather_row(const void* table, int format, const int32_t* tokens,
                        uint32_t index, float* out, uint32_t rank);
/* Eight largest finite biased logits, descending; lowest token id on ties.
 * Missing finite candidates have id -1 and logit -inf. */
int ds41_v41_top8_bias(const float* x, const float* bias, uint32_t n,
                       int32_t* ids, float* logits);
/* A proposal drawn from the biased top eight: q in units of 2^-24 over
 * ids[0, size), and the drawn token (-1 with fewer than eight finite). */
struct ds41_v41_proposal {
  int32_t ids[8];
  uint32_t masses[8];
  uint32_t size;
  int32_t token;
};
/* Top eight plus a q draw, `*draw` in [0, 2^24); writes the token to
 * `*token` (the next Markov row's input) and q to `*proposal`. */
/* Markov selection fused with its rank-256 FP16 projection: the argmax
 * (or top-eight proposal, as ds41_v41_propose_top8) of logits + W2 x over n
 * tokens, lowest token on ties. Scratch: DS41_V41_MARKOV_CANDIDATES each. */
#define DS41_V41_MARKOV_CANDIDATES (256 * 8)
/* Exact target draw from one row of n logits, as the host sampler draws it
 * for plain softmax sampling at `temperature` (no filters or penalties).
 * Without a proposal of two or more tokens: a draw with uniform u. With one:
 * p/q acceptance of q->token with u, else a draw from the residual
 * max(p - q, 0) with u2. Uses the host's FP64 softmax arithmetic and draw
 * order; a row the host would draw without a uniform (fewer than two nonzero
 * probabilities) is marked degenerate. `uniforms` counts u (1) or u and u2
 * (2); argmax is the lowest finite maximum. A non-null `mask` (device,
 * 32 tokens per word: bit t % 32 of word t / 32 admits token t) draws from
 * the row with every other token at -inf, as the host draws under a grammar;
 * argmax stays the unmasked row's. Scratch: DS41_V41_SAMPLE_SCRATCH_BYTES;
 * the result is copied to *out. */
struct ds41_v41_sample_result {
  int32_t token, accepted, uniforms, degenerate, argmax;
};
#define DS41_V41_SAMPLE_SCRATCH_BYTES 4096
int ds41_v41_sample_row(const float* logits, uint32_t n,
                        const struct ds41_v41_proposal* q, const uint32_t* mask,
                        float temperature, double u, double u2, void* scratch,
                        struct ds41_v41_sample_result* out);
/* The row's largest finite logit and FP64 softmax sum at `temperature`, as
 * ds41_v41_sample_row computes them (per-span sums added in span order), for
 * a host sampler that filters the row. *maximum is -inf without a finite
 * logit. Scratch: DS41_V41_SAMPLE_SCRATCH_BYTES. */
int ds41_v41_softmax_totals(const float* logits, uint32_t n, float temperature,
                            void* scratch, double* maximum, double* sum);
/* DSpark acceptance probability of draft row `row` into out[row]: the head
 * collapse of h (4 streams, mix `pre`) before RMSNorm and that row's Markov
 * W1 input of `rank`, against F32 weights w[dim + rank] and optional bias. It
 * may run beside the launch ahead of it, which waited for the same inputs. */
int ds41_v41_dspark_confidence(const float* h, const float* pre,
                               const float* markov_x, const float* w,
                               const float* bias, uint32_t dim, uint32_t rank,
                               uint32_t row, float* out);
int ds41_v41_markov_argmax(const uint16_t* w2, const float* x,
                           const float* logits, uint32_t n, float* cand_v,
                           int32_t* cand_i, int32_t* tokens, uint32_t index);
int ds41_v41_markov_propose(const uint16_t* w2, const float* x,
                            const float* logits, uint32_t n, float* cand_v,
                            int32_t* cand_i, int32_t* ids, float* top_logits,
                            const uint32_t* draw, float temperature,
                            ds41_v41_proposal* proposal, int32_t* token);
int ds41_v41_propose_top8(const float* x, const float* bias, uint32_t n,
                          int32_t* ids, float* logits, const uint32_t* draw,
                          float temperature, ds41_v41_proposal* proposal,
                          int32_t* token);
/* tokens[r] = the first index of the largest finite value of row r of x
 * (rows of n), -1 for a row without one: ds41_sample_argmax per row. */
int ds41_v41_argmax_rows(const float* x, uint32_t n, uint32_t rows,
                         int32_t* tokens);
/* The selection of each decode row: temperature 0 takes its largest logit, a
 * positive one a draw from softmax(logits / temperature) that depends on the
 * logits and `key` alone: the largest logit + temperature * g, g the seeded
 * Gumbel value of the token (ds41_draw.hpp). Lowest token on ties, -1 for a
 * row without a finite logit. */
#define DS41_V41_MAX_DRAWS 64u
struct ds41_v41_draws {
  uint64_t key[DS41_V41_MAX_DRAWS];
  float temperature[DS41_V41_MAX_DRAWS];
};
/* The selections from rows of n logits. */
int ds41_v41_draw_rows(const float* logits, uint32_t n, uint32_t rows,
                       const struct ds41_v41_draws* draws, int32_t* tokens);
/* The same selections from the head's inputs x (n rows of 5120), computing
 * only the logits that can be selected: a two-bit sketch of the head, built
 * once, bounds the others. bounds holds n rows of floats; scratch is zeroed
 * before its first use. Every selected logit equals ds41_v41_gemv's (eight
 * slices). sketch_bytes is 0 for a head without a sketch.
 * The head's rows are the tokens from `first` on. With `keys` in place of
 * `tokens` each selection keeps its score, so the larger key of two halves of
 * a head is the whole head's selection (ds41_v41_key_token). */
#define DS41_V41_HEAD_SCREEN_SCRATCH_BYTES (128u * 1024u)
uint64_t ds41_v41_head_sketch_bytes(int type, uint32_t rows, uint32_t k);
int ds41_v41_head_sketch(int type, const void* w, uint32_t rows, uint32_t k,
                         void* sketch);
/* The sketch's codes, which one selection's screen reads as a matvec reads its
 * weights (ds41_v41_read_on): their address, and *bytes of them. */
const void* ds41_v41_head_sketch_codes(const void* sketch, uint32_t rows,
                                       uint64_t* bytes);
int ds41_v41_head_select(int type, const void* w, const void* sketch,
                         const float* x, uint32_t rows, uint32_t n,
                         const struct ds41_v41_draws* draws, float* bounds,
                         void* scratch, int32_t* tokens, uint32_t first,
                         uint64_t* keys);
static inline int32_t ds41_v41_key_token(uint64_t key) {
  return key != 0 ? (int32_t)(0xFFFFFFFFu - (uint32_t)key) : -1;
}
/* tokens[index] = the first index of the largest finite x[v] + bias[v]
 * (bias may be NULL), or -1 when none is finite. */
int ds41_v41_argmax_bias(const float* x, const float* bias, uint32_t n,
                         int32_t* tokens, uint32_t index);

#ifdef __cplusplus
}
#endif
