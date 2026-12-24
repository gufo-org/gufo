// NemoChonk device kernels. Activations are F32; weights are the GGUF's own
// values in lossless structure-of-arrays repacks:
//   Q8_0  -> int8 rows [n][k] + F16 block scales [n][k/32]
//   MXFP4 -> nibble rows [e][n][k/2] (each 32-value block: 16 bytes, element
//            i < 16 in the low nibble of byte i, i >= 16 in the high nibble of
//            byte i - 16, as ggml) + E8M0 exponents [e][n][k/32]
//
// Every kernel's arithmetic for one row of tokens is independent of how many
// rows share its launch, so batched decode, verification rows and any split of
// a prompt into prefill passes produce the same bytes.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::models::nemochonk::hipk {

struct Q8Matrix {
  const std::int8_t* qs{nullptr};
  const __half* d{nullptr};  // [n][k/32]; null where only dc is read
  int n{0};                  // rows (outputs)
  int k{0};                  // columns (inputs), a multiple of 32
  int ldq{0};  // bytes between rows of qs (>= k; padded off DRAM channel
               // strides, see Q8RowStride)
  /// The rows' padding holds their scales too (PackQ8Tails).
  bool tail{false};
  /// The scales for the GEMMs, [k/64][n][2] (ChunkQ8Scales): those a wave
  /// needs at once share a cache line. In d each sits in a line of its own,
  /// which is gone from the cache by its next use.
  const __half* dc{nullptr};
  int dc_rows{0};  // rows between two chunks of dc: n of the whole matrix
};

/// Rows [row0, row0 + n) of `w`.
[[nodiscard]] inline Q8Matrix Q8Rows(Q8Matrix w, int row0, int n) {
  w.qs += static_cast<std::size_t>(row0) * w.ldq;
  if (w.d != nullptr)
    w.d += static_cast<std::size_t>(row0) * (w.k / 32);
  if (w.dc != nullptr)
    w.dc += static_cast<std::size_t>(row0) * 2;
  w.n = n;
  return w;
}

/// Row stride of a repacked Q8 matrix with `k` columns: k, plus 256 bytes
/// when k is a multiple of 1024, so that consecutive rows do not start on
/// the same DRAM channel.
[[nodiscard]] constexpr int Q8RowStride(int k) {
  return k % 1024 == 0 ? k + 256 : k;
}

/// Row strides of repacked Q6_K planes with `k` columns (k % 256 == 0):
/// +64 bytes whenever the packed row size is a multiple of 256 to avoid
/// DRAM channel and L2 set aliasing across adjacent rows.
[[nodiscard]] __host__ __device__ constexpr int Q6RowStride(int k) {
  const int half = k / 2;
  return half % 256 == 0 ? half + 64 : half;
}
[[nodiscard]] __host__ __device__ constexpr int Q6QhStride(int k) {
  const int quarter = k / 4;
  return quarter % 512 == 0 ? quarter + 64 : quarter;
}
[[nodiscard]] __host__ __device__ constexpr int Q6ScStride(int k) {
  const int sc = k / 16;
  return sc % 256 == 0 ? sc + 64 : sc;
}

/// Repacked Q6_K matrix (256-value superblocks, 16-value sub-scales): lossless
/// structure-of-arrays repack of GGML block_q6_K with aligned per-row planes.
struct Q6Matrix {
  const std::uint8_t* ql{nullptr};     // [n][ld_ql], Q6RowStride(k) bytes/row
  const std::uint8_t* qh{nullptr};     // [n][Q6QhStride(k)]
  const std::int8_t* scales{nullptr};  // [n][Q6ScStride(k)]
  const __half* d{nullptr};            // [n][k / 256]
  int n{0};                            // rows (outputs)
  int k{0};                            // columns (inputs), a multiple of 256
  int ld_ql{0};                        // bytes between rows of ql (>= k / 2)
  // Every nonzero sub-block |d * scale| lies in [kQ6FoldMinScale,
  // kQ6FoldMaxScale] so prefill WMMA can fold (d * scale * 256) into normal
  // F16 without overflow or subnormal precision loss (verified at load time).
  bool fold_ok{false};
  [[nodiscard]] Q6Matrix SliceRows(int row0, int rows) const {
    const auto r = static_cast<std::size_t>(row0);
    return {ql + r * ld_ql,
            qh + r * Q6QhStride(k),
            scales + r * Q6ScStride(k),
            d + r * (k / 256),
            rows,
            k,
            ld_ql,
            fold_ok};
  }
};

/// Tagged quantized dense weight matrix (Q8_0 or Q6_K).
struct QuantMatrix {
  Q8Matrix q8{};
  Q6Matrix q6{};
  bool is_q6{false};
  [[nodiscard]] int n() const { return is_q6 ? q6.n : q8.n; }
  [[nodiscard]] int k() const { return is_q6 ? q6.k : q8.k; }
  [[nodiscard]] bool empty() const {
    return is_q6 ? (q6.ql == nullptr || q6.qh == nullptr ||
                    q6.scales == nullptr || q6.d == nullptr)
                 : (q8.qs == nullptr || q8.d == nullptr);
  }
  [[nodiscard]] QuantMatrix SliceRows(int row0, int rows) const {
    if (is_q6)
      return {{}, q6.SliceRows(row0, rows), true};
    return {Q8Rows(q8, row0, rows), {}, false};
  }
};

/// Repacked MXFP4 experts are stored chunk-major: block b (32 values) of
/// row `row` of expert e sits at Mxfp4Index(e, row, b, n, kb), so each
/// 128-value chunk of all an expert's rows is one contiguous plane (a GEMM
/// streams it instead of touching every 2 KiB row at once). Planes are
/// kMxfp4PlanePad blocks longer than their rows, so that one row's chunks
/// do not all start on the same DRAM channel. qs holds 16 bytes per block,
/// e one exponent. No nibble is -0 (8): the repack writes +0, its value.
inline constexpr std::size_t kMxfp4PlanePad = 16;
[[nodiscard]] __host__ __device__ constexpr std::size_t Mxfp4Index(
    std::size_t e, std::size_t row, std::size_t b, std::size_t n,
    std::size_t kb) {
  return (e * (kb / 4) + b / 4) * (n * 4 + kMxfp4PlanePad) + row * 4 + b % 4;
}
/// Blocks a repack of `experts` x n x kb blocks occupies.
[[nodiscard]] __host__ __device__ constexpr std::size_t Mxfp4Blocks(
    std::size_t experts, std::size_t n, std::size_t kb) {
  return experts * (kb / 4) * (n * 4 + kMxfp4PlanePad);
}

/// Paired MXFP4 experts (the down projections) are stored by nibble pair:
/// byte j of block b (values j and j + 16) of every row of an expert is one
/// plane of n contiguous bytes, Mxfp4PairIndex(e, row, b, j, n, kb); the
/// exponents of a row's 128-value chunk are one word, Mxfp4PairScale (as
/// in Mxfp4Index, without the plane padding). A decode GEMV
/// then reads only the pairs whose inputs are not both zero (ReLU^2 leaves
/// about three quarters of the pairs of an input zero).
[[nodiscard]] __host__ __device__ constexpr std::size_t Mxfp4PairIndex(
    std::size_t e, std::size_t row, std::size_t b, std::size_t j, std::size_t n,
    std::size_t kb) {
  return ((e * kb + b) * 16 + j) * n + row;
}
[[nodiscard]] __host__ __device__ constexpr std::size_t Mxfp4PairScale(
    std::size_t e, std::size_t row, std::size_t b, std::size_t n,
    std::size_t kb) {
  return ((e * (kb / 4) + b / 4) * n + row) * 4 + b % 4;
}

struct Mxfp4Experts {
  const std::uint8_t* qs{nullptr};
  const std::uint8_t* e{nullptr};
  const uint2* e2{nullptr};  // optional lossless 2-bit delta-packed E8M0 [e][n]
                             // (k == 768, in-place in `e`)
  int n{0};                  // rows per expert
  int k{0};                  // columns, a multiple of 32
  bool pairs{false};         // Mxfp4PairIndex order (else Mxfp4Index)
  /// Streamed experts: device [experts] addresses of each expert in its GGUF
  /// layout (nemochonk_mxfp4_raw.hpp), from expert_stream::Store::Prepare;
  /// qs, e and e2 are then unused. Null for resident (repacked) experts.
  const void* const* table{nullptr};
};

/// A dense float matrix (F32 or BF16 storage) of n rows of k.
struct DenseMatrix {
  const void* data{nullptr};
  bool bf16{false};
  int n{0};
  int k{0};
};

enum class Epilogue : int {
  kStore = 0,  // y = W x
  kAdd = 1,    // y = y + W x
  kRelu2 = 2,  // y = relu(16 tanh(Wx / 16))^2
};

/// y[t*ldy + r] = epilogue(sum_k W[r][k] x[t*ldx + k]) for r < w.n, t < rows.
void GemvQ8(hipStream_t s, const Q8Matrix& w, const float* x, int ldx, float* y,
            int ldy, int rows, Epilogue ep);
void GemvQ6(hipStream_t s, const Q6Matrix& w, const float* x, int ldx, float* y,
            int ldy, int rows, Epilogue ep);

/// Same for a dense (F32 or BF16) matrix.
/// Copies of float4-aligned regions, all in one launch.
struct CopyList {
  static constexpr int kMax = 128;
  const float* src[kMax];
  float* dst[kMax];
  unsigned floats[kMax];  // multiples of 4
  int n{0};
};
void CopyRegions(hipStream_t s, const CopyList& list);

/// What a verification keeps of each row of a GDP block, in place of the
/// state after it: the projection (the conv history is its last inputs),
/// the conv outputs (the recurrence's keys), the recurrence's update
/// coefficients and its decay exponents. Row strides kGdpLog*.
inline constexpr std::size_t kGdpLogProj = 18528;
inline constexpr std::size_t kGdpLogConv = 16896;
inline constexpr std::size_t kGdpLogDelta = 4608;  // [step][head][value]
inline constexpr std::size_t kGdpLogG = 24;
struct GdpRowLog {
  float* proj{};
  float* conv{};
  float* delta{};
  float* g{};
};

/// The bound of a launch's waits. A wait that runs out stores 1 to *gave_up
/// (pinned host memory, sticky) and its block goes on, so the launch ends, but
/// with wrong outputs: whoever waits for the stream must read the word before
/// using them. The counters may be left raised, so they must be zeroed, with
/// the stream idle, before the next launch (ResetAttentionCounters and the
/// `sync` words of the GDP launches).
struct WaitBound {
  unsigned* gave_up{nullptr};
  unsigned rounds{1u << 24};  // one to two seconds; 0: gives up at once
};

/// The kept rows of the last verification, not yet in the session's state
/// and history (which are those before it): log rows path(0) .. path(n - 1),
/// applied in that order with the products and sums the verification used.
struct GdpReplay {
  GdpRowLog log{};
  int n{0};
  std::uint64_t path{0};  // four bits a row
  [[nodiscard]] __host__ __device__ int Row(int i) const {
    return static_cast<int>((path >> (4 * i)) & 15u);
  }
};

/// Applies a verification's kept rows to every GDP block's state and
/// history in one launch. Block i's log is replay.log advanced by
/// i * log_stride floats.
struct GdpSettleList {
  static constexpr int kMax = 64;
  float* state[kMax];
  float* hist[kMax];
  int n{0};
  GdpReplay replay{};
  std::size_t log_stride{0};
};
void GdpSettle(hipStream_t s, const GdpSettleList& list);

void GemvDense(hipStream_t s, const DenseMatrix& w, const float* x, int ldx,
               float* y, int ldy, int rows);

/// y = W x for a BF16 W (k a multiple of 16) on the matrix cores, for prompt
/// passes: x splits exactly into three BF16 parts, whose products with W are
/// exact in the F32 accumulators, so y has F32 accuracy (it differs from
/// GemvDense only in summation order). A row's result does not depend on
/// `rows`.
void GemmBf16Split(hipStream_t s, const DenseMatrix& w, const float* x, int ldx,
                   float* y, int ldy, int rows);

/// out[t][0..k) = dequantized row ids[t] of a Q8_0 or Q6_K matrix with k
/// columns; the three hyper-connection streams start equal:
/// streams[t][s][i] = out[t][i].
void EmbedQ8(hipStream_t s, const Q8Matrix& w, const std::int32_t* ids,
             int rows, float* streams, int copies = 3);
void EmbedQ6(hipStream_t s, const Q6Matrix& w, const std::int32_t* ids,
             int rows, float* streams, int copies = 3);

/// Hyper-connection read: out[t] = rmsnorm(sum_s r[s] S[t][s]) * norm. A
/// second (r2, norm2, out2) read of the same streams is optional. Output rows
/// have stride ldo. With out_f16 (here and in the HcWrite*Read calls) `out`
/// holds _Float16 values, each the F32 one rounded once, rows of ldo halves.
void HcRead(hipStream_t s, const float* streams, int rows, const float* r,
            const float* norm, float* out, const float* r2, const float* norm2,
            float* out2, float eps, int ldo = 3072, bool out_f16 = false);

/// Hyper-connection write: S'[m] = sum_k mix[m][k] S[k] + w[m] u.
void HcWrite(hipStream_t s, float* streams, int rows, const float* mix,
             const float* w, const float* update, int ldu = 3072);

/// HcWrite then HcRead of the written streams in one pass over them, with
/// the same arithmetic as the two calls.
void HcWriteRead(hipStream_t s, float* streams, int rows, const float* mix,
                 const float* w, const float* update, const float* r,
                 const float* norm, float* out, const float* r2,
                 const float* norm2, float* out2, float eps, int ldo = 3072,
                 int ldu = 3072, bool out_f16 = false);

/// HcWriteRead without storing the written streams: the read of the FFN
/// input, whose write HcWrite2Read applies again.
void HcWriteReadDeferred(hipStream_t s, float* streams, int rows,
                         const float* mix, const float* w, const float* update,
                         const float* r, const float* norm, float* out,
                         float eps, int ldo = 3072, int ldu = 3072,
                         bool out_f16 = false);

/// HcWriteRead after first applying the write (mix0, w0, update0) that
/// HcWriteReadDeferred did not store, with the same arithmetic as the two
/// stored writes: the streams are read and written once for both.
/// With `update_add` the second write's update is update + update_add.
void HcWrite2Read(hipStream_t s, float* streams, int rows, const float* mix0,
                  const float* w0, const float* update0, const float* mix,
                  const float* w, const float* update, const float* r,
                  const float* norm, float* out, const float* r2,
                  const float* norm2, float* out2, float eps, int ldo = 3072,
                  int ldu = 3072, bool out_f16 = false,
                  const float* update_add = nullptr);

/// The one read HcWrite2Read makes of the streams it writes, without storing
/// them: what a next block would read after these updates.
void HcPeek2Read(hipStream_t s, const float* streams, int rows,
                 const float* mix0, const float* w0, const float* update0,
                 const float* mix, const float* w, const float* update,
                 const float* update_add, const float* r, const float* norm,
                 float* out, float eps, int ldo, int ldu);

/// rmsnorm over rows of `dim` (in place allowed): out = x / sqrt(mean x^2 +
/// eps) * w.
void RmsNorm(hipStream_t s, const float* x, int ldx, const float* w, float* out,
             int ldo, int dim, int rows, float eps, bool out_f16 = false);

/// LayerNorm with weight and bias over rows of `dim`.
void LayerNorm(hipStream_t s, const float* x, int ldx, const float* w,
               const float* b, float* out, int ldo, int dim, int rows,
               float eps);

/// Causal depthwise conv (width 4) over `rows` tokens with the rolling
/// history `hist` [3][channels] (oldest first), SiLU applied, then the L2
/// norms of q and k (the channels below the values, rows of 128). Updates
/// hist.
/// x rows have stride ldx; out is [rows][channels].
void GdpConv(hipStream_t s, const float* x, int ldx, float* hist,
             const float* w, float* out, int channels, int rows);

/// Per-row captures of a prompt pass (in-pass checkpoints): after row
/// rows[i] (pass-relative, ascending), the value goes to dst[i].
struct RowCaptures {
  static constexpr int kMax = 8;
  int n{0};
  int rows[kMax]{};
  float* dst[kMax]{};
};

/// The conv history GdpConv would leave after each capture row r: the raw
/// inputs of rows r - 2, r - 1, r (x rows of stride ldx, rows before the pass
/// from `hist`) to cap.dst[i] [3][channels]. Run before GdpConv, which moves
/// `hist` on.
void GdpConvCapture(hipStream_t s, const float* x, int ldx, const float* hist,
                    int channels, const RowCaptures& cap);

/// beta = sigmoid(raw), the decay g = softplus(alpha + dt_bias) * a. `proj`
/// rows hold [gate 1536 | alpha 24 | beta 72] at offsets given; writes
/// beta[rows][72], g[rows][24].
void GdpPrep(hipStream_t s, const float* proj, int ld_proj, int alpha_off,
             int beta_off, const float* a, const float* dt_bias, float* beta,
             float* g, int rows);

/// The delta-product recurrence over `rows` tokens, one token after another:
/// state [24][64][128] F32 (value row j holds S[:, j]). out [rows][24*64].
/// A non-null `cap` receives the state after each of its rows.
void GdpRecur(hipStream_t s, float* state, const float* conv_out,
              const float* beta, const float* g, float* out, int rows,
              int ldo = 1536, const RowCaptures* cap = nullptr);

/// GdpRecur for prompt passes, the same values bit for bit
/// (nemochonk_gdp_prefill.hip).
void GdpRecurPrefill(hipStream_t s, float* state, const float* conv_out,
                     const float* beta, const float* g, float* out, int rows,
                     int ldo = 1536, const RowCaptures* cap = nullptr);

/// out = a + b over n floats.
void Add(hipStream_t s, const float* a, const float* b, float* out,
         std::size_t n);

/// out = rmsnorm_per_head64(o * silu(gate)) * norm, in place on o; or, with
/// out16, into out16 as F16 (rounded once, rows of ldo halves; o is only read).
/// GdpConv (one chunk: rows <= 64), GdpPrep, GdpRecur and GdpGateNorm (F32
/// output) of decode or verification rows in one launch, with the same
/// values. `sync` is GdpDecodeSyncBytes() of zeroed device memory, which the
/// launch leaves zeroed; launches sharing it must not overlap. False (and
/// nothing queued) when the rows do not fit. The rows of `replay` are applied
/// to hist and state first; with `delta` (GdpRowLog's) both then stay as they
/// are before this launch's rows, else they move past them.
bool GdpDecodeFused(hipStream_t s, const float* proj, int ld_proj, float* hist,
                    const float* w, float* conv, int channels, int rows,
                    int tree_mode, int alpha_off, int beta_off, const float* a,
                    const float* dt_bias, float* beta, float* g, float* state,
                    float* out, int ldo, const float* gate, int ld_gate,
                    const float* norm, float eps, unsigned* sync,
                    const GdpReplay& replay, float* delta,
                    const WaitBound& waits);
std::size_t GdpDecodeSyncBytes();

void GdpGateNorm(hipStream_t s, float* o, const float* gate, int ld_gate,
                 const float* norm, int rows, float eps, int ldo = 1536,
                 _Float16* out16 = nullptr);

/// Stores one F32 row per token as F16 at cache rows [pos0, pos0 + rows).
void StoreF16Rows(hipStream_t s, const float* x, int ldx, __half* cache,
                  int dim, int pos0, int rows);

/// Indexer scores: score[t][j] = sum_h (w[t][h] * w_scale) relu(q[t][h] .
/// key[j]) for j <= pos0 + t (causal), -inf after. q [rows][4][128], w
/// [rows][4], keys F16 [n_kv][128]. score row stride ld.
void IndexerScores(hipStream_t s, const float* q, const float* w, float w_scale,
                   const __half* keys, int n_kv, int pos0, int rows,
                   float* score, int ld, int tree_mode = 0);

/// One lane of IndexerScoresLanes: IndexerScores' operands (rows <= 8).
struct IdxScoreLane {
  const float* q{};
  const float* w{};
  const __half* keys{};
  int n_kv{0};
  int pos0{0};
  int rows{0};
  float* score{};
  int ld{0};
};
struct IdxScoreLanes {
  static constexpr int kMax = 16;
  int n{0};
  IdxScoreLane lane[kMax]{};
};
/// IndexerScores (tree mode 0) of every lane in one launch: the same values.
void IndexerScoresLanes(hipStream_t s, const IdxScoreLanes& lanes,
                        float w_scale);

/// IndexerScores on the matrix cores, for prompt passes: keys are exact in
/// F16 and q splits into F16 hi + lo, so the dots keep F32 accuracy (they
/// differ from IndexerScores in rounding). A score does not depend on `rows`.
void IndexerScoresMma(hipStream_t s, const float* q, const float* w,
                      float w_scale, const __half* keys, int n_kv, int pos0,
                      int rows, float* score, int ld);

/// Exact top-k of each score row (k = 2048): writes the selected key indices
/// in ascending order to sel[t][0..k) (rows with fewer causal keys than k
/// take all of them, count[t] receives the count).
void TopK(hipStream_t s, const float* score, int ld, int pos0, int rows, int k,
          std::int32_t* sel, std::int32_t* count, void* scratch);

/// Bytes of TopK scratch for `rows` rows of up to `n_kv` keys.
std::size_t TopKScratchBytes(int rows, int n_kv);

/// Exact sampled-threshold filtered IndexerScoresMma + TopK for long-context
/// prefill (pos0 >= 32768, k = 2048). Returns true if every row succeeded
/// within `scratch_floats` without overflowing the candidate buffer; returns
/// false on overflow so the caller can fall back to dense IndexerScoresMma +
/// TopK. Output `sel` and `count` are bit-identical to the dense path.
bool IndexerTopKFiltered(hipStream_t s, const float* q, const float* w,
                         float w_scale, const __half* keys, int n_kv, int pos0,
                         int rows, int k, float* scratch,
                         std::size_t scratch_floats, std::int32_t* sel,
                         std::int32_t* count);

/// Exact sampled-threshold filtered IndexerScores + TopK for long-context
/// decode/verify (rows <= 8, pos0 >= 32768, k = 2048). Eliminates FP32 score
/// DRAM writes and reads; runs asynchronously with zero host sync when the
/// per-split candidate capacity exceeds the maximum keys per split.
bool IndexerTopKDecodeFiltered(hipStream_t s, const float* q, const float* w,
                               float w_scale, const __half* keys, int n_kv,
                               int pos0, int rows, int k, float* scratch,
                               std::size_t scratch_floats, std::int32_t* sel,
                               std::int32_t* count, int tree_mode = 0);

/// MQA attention of `rows` query tokens at positions pos0 + t over the F16
/// cache (one KV head, 16 query heads of 256, scale 1/16). With `sel`
/// non-null, token t attends to keys sel[t][0..count[t]); otherwise to keys
/// 0..pos0 + t. q rows have stride ldq; out [rows][16*256]. With `scratch` and
/// `waits`, up to 16 rows run AttentionSplitCombine.
void Attention(hipStream_t s, const float* q, int ldq, const __half* k_cache,
               const __half* v_cache, int pos0, int rows,
               const std::int32_t* sel, const std::int32_t* count, int sel_ld,
               float* out, int ldo = 4096, float* scratch = nullptr,
               int tree_mode = 0, const WaitBound& waits = {});

/// Router: p = sigmoid(logits); the top 10 of p + bias (ties: lower id);
/// weights = p / max(sum p, 6.1035e-5) * scale. ids/weights [rows][10].
void RouterSelect(hipStream_t s, const float* logits, const float* bias,
                  float scale, std::int32_t* ids, float* weights, int rows);

/// Maximum number of (row, slot) pairs in one MoeUp or MoeDownSlots
/// launch. MoeGroupEntries scans only this many entries, even in prefill.
inline constexpr int kMoeEntries = 160;

/// h[t][j][n] = relu2(W_up[ids[t][j]] latent[t]) for the 10 slots. Streamed
/// experts (Mxfp4Experts::table) skip the slots whose id is -1, here and in
/// MoeDownSlots: launches over disjoint slots fill the rows one launch over
/// all of them does. With relu=false, leave the projection unactivated so
/// LoRA can add to it before the squared ReLU.
void MoeUp(hipStream_t s, const Mxfp4Experts& up, const float* latent,
           const std::int32_t* ids, float* h, int rows, bool relu = true);

/// yslot[t][j][m] = W_down[ids[t][j]] h[t][j].
void MoeDownSlots(hipStream_t s, const Mxfp4Experts& down, const float* h,
                  const std::int32_t* ids, float* yslot, int rows);

/// RmsNorm of sum_j w[t][j] yslot[t][j] (slot order) into `latn` (ld ldo): the
/// combine and the norm in one kernel, each with its separate arithmetic.
/// With `some_ids`, of the slots whose id there is not -1 only.
void MoeCombineNorm(hipStream_t s, const float* yslot, const float* weights,
                    const float* norm_w, float* latn, int ldo, float eps,
                    int rows, const std::int32_t* some_ids = nullptr);

/// MoeDownSlots, then MoeCombineNorm of every slot.
void MoeDown(hipStream_t s, const Mxfp4Experts& down, const float* h,
             const std::int32_t* ids, const float* weights, float* yslot,
             const float* norm_w, float* latn, int ldo, float eps, int rows);

/// Index of the largest value of each row (lowest index on ties).
/// With non-null `prob`, also the softmax probability of each argmax over
/// the row's n values.
void ArgmaxRows(hipStream_t s, const float* x, int ld, int n, int rows,
                std::int32_t* out, float* prob = nullptr);

/// The `k` (at most 64) largest of the row's `n` values, best first: larger
/// value, then lower index on ties (std::partial_sort with that comparator;
/// -0 equals +0). NaN is never picked; with fewer than `k` non-NaN values the
/// rest are -inf at index 0x7FFFFFFF. One block, radix select.
void TopRow(hipStream_t s, const float* x, int n, int k, std::int32_t* ids,
            float* vals);

/// Repacks raw Q8_0 blocks (34 bytes: F16 scale, 32 int8) into a Q8Matrix's
/// arrays (lossless).
/// Repacks `blocks` Q8_0 blocks (whole rows of k columns) into qs (row
/// stride ldq) and d.
void RepackQ8(hipStream_t s, const void* raw, std::int8_t* qs, __half* d,
              std::size_t blocks, int k, int ldq);
/// Columns of the matrices that PackQ8Tails takes, and the bytes behind a
/// row's codes that its packed scales fill.
inline constexpr int kQ8TailCols = 3072, kQ8TailBytes = 128;
[[nodiscard]] inline bool HasQ8TailRoom(const Q8Matrix& w) {
  return w.qs != nullptr && w.k == kQ8TailCols && w.ldq - w.k >= kQ8TailBytes;
}
/// Writes every row's scales into its padding too, in ten bits each: a GEMV
/// reads them with the row, 128 bytes for 192. False, and the matrix must
/// keep to `d`, when it has other columns or a scale without a code (scales
/// of BF16 weights have one). Synchronizes `s`.
[[nodiscard]] bool PackQ8Tails(hipStream_t s, const Q8Matrix& w);

/// Repacks `blocks` raw Q6_K superblocks (210 bytes each, whole rows of k
/// columns, k % 256 == 0) into SoA (ql, qh, scales, d).
void RepackQ6(hipStream_t s, const void* raw, std::uint8_t* ql,
              std::uint8_t* qh, std::int8_t* scales, __half* d,
              std::size_t blocks, int k, int ld_ql);
/// Repacks raw MXFP4 blocks (17 bytes: E8M0, 16 nibble bytes) into SoA.
void RepackMxfp4(hipStream_t s, const void* raw, std::uint8_t* qs,
                 std::uint8_t* e, std::size_t blocks, int n, int k);
/// Repacks raw MXFP4 blocks into the paired order (Mxfp4PairIndex):
/// qs holds blocks * 16 bytes, e blocks bytes.
void RepackMxfp4Pairs(hipStream_t s, const void* raw, std::uint8_t* qs,
                      std::uint8_t* e, std::size_t blocks, int n, int k);

/// Lossless in-place 2-bit delta packing of E8M0 scales for k == 768
/// chunk-major MXFP4 experts (up_exps): when every (expert, row) has all
/// nonzero blocks (and blocks 0..1 for FoldRowBias) within a span of 3
/// exponents, packs base (8b) + 24 x 2-bit deltas into one uint2 per row at
/// the front of w.e and sets w.e2. Returns true if packed.
bool TryPackMxfp4E2(hipStream_t s, Mxfp4Experts& w, int experts);
/// F32 -> BF16 (round to nearest even); sets *inexact when any value changes.
void ToBf16(hipStream_t s, const float* x, std::uint16_t* y, std::size_t n,
            int* inexact);
}  // namespace gufo::models::nemochonk::hipk
