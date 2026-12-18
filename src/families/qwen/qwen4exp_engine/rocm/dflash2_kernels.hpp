// Kernels of the qwen4exp DFlash2 drafters (see ../dflash2.hpp), ported from
// the Inkling 2 Mini drafter's (PR #1527) and compiled for each drafter's
// widths (kShapes): incoai's Qwen3.8 Flash-Next drafter (hidden 2560, 32
// query and 8 KV heads, FFN 7680) and RadixArk's Qwen4-35B-A3B drafter
// (hidden 2048, 16 query and 2 KV heads, FFN 6144). Each reads five
// hidden-wide target features.
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::models::qwen4exp::d2 {

inline constexpr int kHead = 128, kBlock = 8, kTopK = 16, kRank = 256,
                     kFeatures = 5,  // target layers
    kShortlist = 64;                 // head rows rescored exactly per draft row

/// A drafter's widths. The kernels are compiled for each of kShapes, and a
/// launch takes its drafter's Shape.
struct Shape {
  int embd;      ///< Hidden size: the target's.
  int heads;     ///< Query heads of kHead.
  int kv_heads;  ///< KV heads of kHead.
  int ff;        ///< FFN width.
  [[nodiscard]] constexpr int q() const { return heads * kHead; }
  [[nodiscard]] constexpr int kv() const { return kv_heads * kHead; }
  /// Dynamic-convolution groups (16 channels each).
  [[nodiscard]] constexpr int groups() const { return embd / 16; }
  /// Per-row dynamic-convolution coefficients: [side][tap][group].
  [[nodiscard]] constexpr int conv_coef() const { return 2 * 2 * groups(); }
  /// The fc input: kFeatures target features.
  [[nodiscard]] constexpr int feat() const { return kFeatures * embd; }
  constexpr bool operator==(const Shape&) const = default;
};
/// incoai's Qwen3.8 Flash-Next drafter.
inline constexpr Shape kFlashNextShape{2560, 32, 8, 7680};
/// RadixArk's Qwen4-35B-A3B drafter.
inline constexpr Shape kQwen4Shape{2048, 16, 2, 6144};
inline constexpr Shape kShapes[] = {kFlashNextShape, kQwen4Shape};
/// Whether the kernels are compiled for `s`.
[[nodiscard]] constexpr bool KnownShape(const Shape& s) {
  for (const Shape& k : kShapes)
    if (k == s)
      return true;
  return false;
}
// Rows of 256-thread blocks and 32-value int8 blocks, 512-channel feature
// blocks, and the attention's tiles of 4 query heads that share a KV head.
static_assert([] {
  for (const Shape& s : kShapes)
    if (s.embd % 512 != 0 || s.ff % 256 != 0 || s.q() % 256 != 0 ||
        s.heads % 4 != 0 || s.heads / 4 % s.kv_heads != 0)
      return false;
  return true;
}());

/// A producer's int8 copy of its output for the next K-quant GemvK (the
/// tiles, scales and block sums k_quant_act writes from the same F16 values;
/// the GemvK then runs with `quantized`). qa == nullptr: none.
struct KqOut {
  void* qa = nullptr;
  float* qs = nullptr;
  float* xs = nullptr;
};

/// out = rms_norm(x) * w for rows [0, n) of [n][embd] (F32, F16 and/or q).
void RmsNorm(hipStream_t s, const Shape& sh, const float* x, const float* w,
             float* out, _Float16* out16, int n, float eps,
             const KqOut& q = {});

/// The block rows of `sessions` sessions in one launch: session g's row 0 =
/// token_embd[anchor[g]] (Q8_0 rows, the target's embedding), rows 1..7 =
/// mask, at rows 8g..8g+7 of x; h = rms_norm(x) * w (F32, F16 and/or q).
void Embed(hipStream_t s, const Shape& sh, const void* token_embd,
           const int* anchor, const float* mask, const float* w, float* x,
           float* h, _Float16* h16, int sessions, float eps,
           const KqOut& q = {});
/// x[0..embd) = token_embd[*id] (Q8_0 rows), F32.
void EmbedRow(hipStream_t s, const Shape& sh, const void* token_embd,
              const int* id, float* x);

/// q rows [row0, row0 + n) = the int8 copy of F16(x), x [n][k] (k % 256 ==
/// 0).
void QuantF32(hipStream_t s, const float* x, int n, int k, const KqOut& q,
              int row0 = 0);

/// The context K/V rows of all five layers, in one launch: per layer l, K
/// (per-head RMS norm, NeoX RoPE at pos0 + r) and V of rows [0, n) into the
/// F16 rings (row (pos0 + r) % cap).
struct KvStore5Args {
  const float* k[5];
  const float* v[5];
  const float* knorm[5];
  _Float16* kc[5];
  _Float16* vc[5];
  int cap[5];
  int ld, pos0, n;
  float theta, eps;
  int layers = 5;  // entries [0, layers) of the arrays
};
void KvStore5(hipStream_t s, const Shape& sh, const KvStore5Args& a);

/// The two-tap grouped dynamic convolution of one side over block rows:
/// out[t][c] = sum_tap (base[side][tap][c] + coef[t][side][tap][c / 16]) *
/// x[t - tap][c], where x[t - 1] is zero at each block's first row (rows
/// [0, n), blocks of 8). Writes F32 and/or F16.
void DynConv(hipStream_t s, const Shape& sh, const float* x, const float* coef,
             const float* base, int side, float* out, _Float16* out16, int n,
             const KqOut& q = {});

/// The residual step after a convolution-wrapped sublayer, one kernel:
/// x += DynConv(y, side 1); h = rms_norm(x) * w (F32, F16 and q).
void ConvAddNorm(hipStream_t s, const Shape& sh, const float* y,
                 const float* coef, const float* base, float* x, const float* w,
                 float* h, _Float16* h16, int n, float eps,
                 const KqOut& q = {});

/// out16 = F16(silu(g) * u) over n values of rows of ff (and q).
void Swiglu(hipStream_t s, const Shape& sh, const float* g, const float* u,
            _Float16* out16, int n, const KqOut& q = {});

/// Per-head RMS norm and NeoX RoPE of the 8 block rows of each session's Q
/// [8][q] and K [8][kv] (sessions after one another) at positions pos[g] +
/// r, in place.
void QkNormRope(hipStream_t s, const Shape& sh, float* q, float* k,
                const float* qnorm, const float* knorm, const int* pos,
                float theta, float eps, int sessions);
struct QkBatch {
  float* q;
  float* k;
  const float* qn;
  const float* kn;
  const int* pos;
  float theta, eps;
};

/// Block attention: every block row attends to the context rows
/// [max(first, pos - window), pos) of the ring and to all 8 block rows, or
/// with `causal` (the drafter's dflash.attention.causal) to block rows 0..r.
struct AttnArgs {
  const float* q;  // [8][q] (normed, rotated)
  const float* k;  // [8][kv]
  const float* v;  // [8][kv]
  const _Float16* kc;
  const _Float16* vc;
  int cap;
  const int* pos;  // device: anchor position
  int window;
  int first;
  float* ws;        // split workspace: heads * kAttnSplits * 8 * (128 + 2)
  _Float16* out16;  // [8][q]
  int nsplits = 16;
  KqOut kq;             // optional int8 copy of out16, as rows row0..row0 + 7
  int row0 = 0;         // of a batch
  bool causal = false;  // block row r sees block rows 0..r
};
inline constexpr int kAttnSplits = 32;
/// The split count Attn takes for `nkeys` keys (context rows + 8).
inline int AttnSplits(int nkeys) {
  const int n = (nkeys + 127) / 128;
  return n < 2 ? 2 : n > kAttnSplits ? kAttnSplits : n;
}
/// The block attention of up to kMaxSelect sessions in one launch (each
/// with its own split workspace).
struct AttnBatch {
  AttnArgs a[8];
  int count;
};
void Attn(hipStream_t s, const Shape& sh, const AttnBatch& b);

/// Top `kout` (16 or kShortlist) (value, id) of each of `rows` rows of
/// `ld`-strided logits over columns [0, n), largest first (ties: lower id).
/// ws: TopKWorkspace(rows, n) floats.
void TopK(hipStream_t s, const float* logits, int ld, int n, int rows,
          float* ws, float* vals, int* ids, int kout = kTopK);
inline std::size_t TopKWorkspace(int rows, int n) {
  return static_cast<std::size_t>(rows) * ((n + 31) / 32);
}
/// out[r][c] = Q8_0 head row ids[r][c] . h[r] (F16 [rows][embd]), c <
/// kShortlist.
void Rescore(hipStream_t s, const Shape& sh, const void* head,
             const _Float16* h, const int* ids, int rows, float* out);
/// The 16 best (value, id) of each row's kShortlist pairs.
void Top16OfList(hipStream_t s, const float* v, const int* id, int rows,
                 float* vals, int* ids);

/// The candidate path walk of one block per session: for proposal j (0..n-1),
/// score[c] = vals[j][c] + <P[pred] * hid[j], S[ids[j][c]]> (cap > 0: cap *
/// tanh(score / cap)) over the 16 candidates, pred the previous choice (the
/// anchor at j = 0). Greedy (temperature 0): the argmax (first among ties in
/// candidate order), conf = its softmax probability. Sampled: p =
/// softmax(score / T) restricted to the smallest prefix (score order) whose
/// mass reaches top_p and to p >= min_p * max p, as 2^24-unit masses
/// (floor, the remainder to the best candidate; `mass` [n][16]); the
/// candidate where the running mass (candidate order) passes u[j] * 2^24;
/// conf = its mass / 2^24. The codebook rows come gathered as F32: the
/// successor rows of every candidate, the predecessor rows of every
/// candidate (a proposal's choice is the next one's predecessor) and of the
/// anchor.
struct SelectSeq {
  const float* vals;  // [7][16]
  const int* ids;     // [7][16]
  const float* hid;   // [7][256] (rows 1..7 of the block)
  const float* sf;    // [7][16][256] S[ids]
  const float* pf;    // [7][16][256] P[ids]
  const float* pa;    // [256] P[anchor]
  int* tokens;        // [7]
  float* conf;        // [7]
  unsigned* mass;     // [7][16] (greedy: the softmax masses)
  int n;
  float temperature;  // 0: greedy
  float top_p;
  float min_p;
  float u[7];
};
inline constexpr int kMaxSelect = 8;
struct SelectBatch {
  SelectSeq seq[kMaxSelect];
  int count;
};
void Select(hipStream_t s, float cap, const SelectBatch& b);

/// The draft vocabulary's table (draft_vocab.hpp) of each session: head
/// rows its draft rows [row0, row0 + rows) score beside the head's prefix.
inline constexpr int kTableRows = 1024;
struct TableSeq {
  const int* ids;  // device [count]
  int count, row0, rows;
};
struct TableBatch {
  TableSeq seq[kMaxSelect];
  int count;
};
/// out[r][c] = Q8_0 head row ids[c] of row r's table . h[r] (F16
/// [rows][embd]), c < the table's count; out is [rows][kTableRows].
void RescoreTable(hipStream_t s, const Shape& sh, const void* head,
                  const _Float16* h, const TableBatch& b, float* out);
/// Top16OfList over each row's kShortlist pairs and, for the batch's rows,
/// its table's scores (`tab` [rows][kTableRows]).
void Top16OfListTable(hipStream_t s, const float* v, const int* id,
                      const float* tab, const TableBatch& b, int rows,
                      float* vals, int* ids);

inline constexpr int kMaxGemvMats = 12;
/// Rows of a row-invariant Q4_K or Q6_K GemvK (context encoding).
inline constexpr int kMaxGemvRows = 512;
/// y[i][r][m] = W_i[m] . x[r] for n (<= kMaxGemvMats) matrices of one K-quant
/// type (ggml 10: Q2_K in Q8ToQ2K's tiled layout, 12: Q4_K, 13: Q5_K, 14:
/// Q6_K; Q5_K is row-invariant at every width) and one
/// input: x F16 [nrows (1..64, or kMaxGemvRows when row-invariant)][k] (k % 256
/// == 0, m % 16 == 0) quantized to int8 per 32 values (qa: nrows padded to 16 x
/// k bytes, qs and xs: as many floats / 32, xs16 twice that), int8 WMMA
/// products. `quantized`: qa, qs and xs already hold x (a GemvK of the same
/// input just before, or a producer's KqOut; Q2_K also needs its xs16).
/// `row_invariant`: every row rounds as in a launch of at most eight rows.
void GemvK(hipStream_t s, int type, int n, const void* const* w, const int* m,
           int k, const _Float16* x, float* const* y, int nrows, void* qa,
           float* qs, float* xs, float* xs16, bool quantized = false,
           bool row_invariant = false);
/// GemvK's `quantized` input (qa, qs, xs) from nrows (1..kMaxGemvRows) rows
/// already quantized as block_q8_1 (36 bytes per 32 values: F16 scale, F16
/// scale times the sum of the codes, int8 codes), one every `stride` bytes: the
/// rows the target's decode projections read. Not Q2_K's (no xs16).
void QuantizedRows(hipStream_t s, const void* q8_1, std::size_t stride,
                   int nrows, int k, void* qa, float* qs, float* xs);

/// Requantizes Q8_0 rows [rows][k] to Q2_K (k % 256 == 0, rows % 16 == 0; 84
/// bytes per 256), plain rounding: a draft-only copy that only ranks
/// candidates. Tiled per 16 rows and superblock (1344 bytes): the 2-bit bytes
/// [half][row][32], the scale bytes [half][row][8], then d, dmin [row].
void Q8ToQ2K(hipStream_t s, const void* src, int rows, int k, void* dst);

/// A drafter's target features (Dflash2::Feature) of a target `hidden`
/// wide (hidden % 512 == 0), r < n: out[r * ld + slot * hidden + c] = F16 of
/// HcMean: the mean over the four hyper-connection streams of
///   res[row0 + r][s][c] (F32 [rows][4][hidden]);
/// MixedFeature: mixed[row0 + r][c] (F32 [rows][hidden]), a target layer's
///   mixed read (the hyper-connection mix its attention consumes).
void HcMean(hipStream_t s, int hidden, const float* res, int row0, int n,
            _Float16* out, int ld, int slot);
void MixedFeature(hipStream_t s, int hidden, const float* mixed, int row0,
                  int n, _Float16* out, int ld, int slot);

/// out[i][0..256) = row ids[i] of a [rows][256] K-quant matrix (ggml 12:
/// Q4_K, 14: Q6_K; one superblock per row), F32.
void DequantRows256(hipStream_t s, int type, const void* w, const int* ids,
                    int n, float* out);

/// ring[(pos0 + r) % cap] = src[r] for rows r < n of embd F16 values.
void StoreRing(hipStream_t s, const Shape& sh, const _Float16* src,
               _Float16* ring, int cap, int pos0, int n);

/// dst[i] = float(src[i]), i < n.
void ToFloat(hipStream_t s, const _Float16* src, std::size_t n, float* dst);

}  // namespace gufo::models::qwen4exp::d2
