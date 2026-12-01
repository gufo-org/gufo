// Kernels of the Inkling 2 Mini DFlash2 drafter (see ../dflash2.hpp). The
// weight GEMVs, embedding, residual norms, SwiGLU and context K/V stores are
// the DSpark drafter's (dspark.hpp).
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::models::inkling2::d2 {

inline constexpr int kEmbd = 2304, kQ = 4096, kKV = 1024, kHead = 128,
                     kHeads = 32, kKvHeads = 8, kFf = 6912, kBlock = 8,
                     kGroups = 144,              // 16 channels each
    kConvCoef = 2 * 2 * kGroups,                 // [side][tap][group]
    kTopK = 16, kRank = 256, kFeat = 4 * kEmbd,  // fc input
    kShortlist = 64;  // head rows rescored exactly per draft row

/// A producer's int8 copy of its output for the next K-quant GemvK (the
/// tiles, scales and block sums k_quant_act writes from the same F16 values;
/// the GemvK then runs with `quantized`). qa == nullptr: none.
struct KqOut {
  void* qa = nullptr;
  float* qs = nullptr;
  float* xs = nullptr;
};

/// out = rms_norm(x) * w for rows [0, n) of [n][2304] (F32, F16 and/or q).
void RmsNorm(hipStream_t s, const float* x, const float* w, float* out,
             _Float16* out16, int n, float eps, const KqOut& q = {});

/// The block rows of `sessions` sessions in one launch: session g's row 0 =
/// rms_norm(token_embd[anchor[g]]) * tok_norm (Q8_0 rows), rows 1..7 = mask,
/// at rows 8g..8g+7 of x; h = rms_norm(x) * w (F32, F16 and/or q). The
/// arithmetic of dsp::Embed.
void Embed(hipStream_t s, const void* token_embd, const float* tok_norm,
           const int* anchor, const float* mask, const float* w, float* x,
           float* h, _Float16* h16, int sessions, float eps,
           const KqOut& q = {});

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
void KvStore5(hipStream_t s, const KvStore5Args& a);

/// The two-tap grouped dynamic convolution of one side over block rows:
/// out[t][c] = sum_tap (base[side][tap][c] + coef[t][side][tap][c / 16]) *
/// x[t - tap][c], where x[t - 1] is zero at each block's first row (rows
/// [0, n), blocks of 8). Writes F32 and/or F16.
void DynConv(hipStream_t s, const float* x, const float* coef,
             const float* base, int side, float* out, _Float16* out16, int n,
             const KqOut& q = {});

/// The residual step after a convolution-wrapped sublayer, one kernel:
/// x += DynConv(y, side 1); h = rms_norm(x) * w (F32, F16 and q).
void ConvAddNorm(hipStream_t s, const float* y, const float* coef,
                 const float* base, float* x, const float* w, float* h,
                 _Float16* h16, int n, float eps, const KqOut& q = {});

/// out16 = F16(silu(g) * u) over n values of rows of kFf (and q).
void Swiglu(hipStream_t s, const float* g, const float* u, _Float16* out16,
            int n, const KqOut& q = {});

/// Per-head RMS norm and NeoX RoPE of the 8 block rows of Q [8][4096] and K
/// [8][1024] at positions pos[0] + r, in place.
void QkNormRope(hipStream_t s, float* q, float* k, const float* qnorm,
                const float* knorm, const int* pos, float theta, float eps);

/// Block attention: every block row attends to the context rows
/// [max(first, pos - window), pos) of the ring and to all 8 block rows.
struct AttnArgs {
  const float* q;  // [8][4096] (normed, rotated)
  const float* k;  // [8][1024]
  const float* v;  // [8][1024]
  const _Float16* kc;
  const _Float16* vc;
  int cap;
  const int* pos;  // device: anchor position
  int window;
  int first;
  float* ws;        // split workspace: kHeads * kAttnSplits * 8 * (128 + 2)
  _Float16* out16;  // [8][4096]
  int nsplits = 16;
  KqOut kq;      // optional int8 copy of out16, as rows row0..row0 + 7
  int row0 = 0;  // of a batch
};
inline constexpr int kAttnSplits = 32;
/// The split count Attn takes for `nkeys` keys (context rows + 8).
inline int AttnSplits(int nkeys) {
  const int n = (nkeys + 127) / 128;
  return n < 2 ? 2 : n > kAttnSplits ? kAttnSplits : n;
}
void Attn(hipStream_t s, const AttnArgs& a);

/// Top `kout` (16 or kShortlist) (value, id) of each of `rows` rows of
/// `ld`-strided logits over columns [0, n), largest first (ties: lower id).
/// ws: TopKWorkspace(rows, n) floats.
void TopK(hipStream_t s, const float* logits, int ld, int n, int rows,
          float* ws, float* vals, int* ids, int kout = kTopK);
inline std::size_t TopKWorkspace(int rows, int n) {
  return static_cast<std::size_t>(rows) * ((n + 31) / 32);
}
/// out[r][c] = Q8_0 head row ids[r][c] . h[r] (F16 [rows][2304]), c <
/// kShortlist.
void Rescore(hipStream_t s, const void* head, const _Float16* h, const int* ids,
             int rows, float* out);
/// The 16 best (value, id) of each row's kShortlist pairs.
void Top16OfList(hipStream_t s, const float* v, const int* id, int rows,
                 float* vals, int* ids);

/// The candidate path walk of one block per session: for proposal j (0..n-1),
/// score[c] = cap * tanh((vals[j][c] + <P[pred] * hid[j], S[ids[j][c]]>) /
/// cap) over the 16 candidates, pred the previous choice (the anchor at j =
/// 0). Greedy: the argmax (first among ties in candidate order), conf = its
/// softmax probability. Coupled (temperature > 0): candidates in token order,
/// p = softmax(score / T) above the min-p floor, the one where the running sum
/// passes u[j]; conf = its p. The codebook rows come gathered as F32: the
/// successor rows of every candidate, the predecessor rows of every candidate
/// (a proposal's choice is the next one's predecessor) and of the anchor.
struct SelectSeq {
  const float* vals;  // [7][16]
  const int* ids;     // [7][16]
  const float* hid;   // [7][256] (rows 1..7 of the block)
  const float* sf;    // [7][16][256] S[ids]
  const float* pf;    // [7][16][256] P[ids]
  const float* pa;    // [256] P[anchor]
  int* tokens;        // [7]
  float* conf;        // [7]
  int n;
  float temperature;  // 0: greedy
  float min_p;
  float u[7];
};
inline constexpr int kMaxSelect = 8;
struct SelectBatch {
  SelectSeq seq[kMaxSelect];
  int count;
};
void Select(hipStream_t s, float cap, const SelectBatch& b);

inline constexpr int kMaxGemvMats = 12;
/// y[i][r][m] = W_i[m] . x[r] for n (<= kMaxGemvMats) matrices of one K-quant
/// type (ggml 10: Q2_K in Q8ToQ2K's tiled layout, 12: Q4_K, 14: Q6_K) and one
/// input: x F16 [nrows (1..64)][k] (k % 256 == 0, m % 16 == 0) quantized to
/// int8 per 32 values (qa: nrows padded to 16 x k bytes, qs and xs: as many
/// floats / 32, xs16 twice that), int8 WMMA products. `quantized`: qa, qs and
/// xs already hold x (a GemvK of the same input just before, or a producer's
/// KqOut; Q2_K also needs its xs16).
void GemvK(hipStream_t s, int type, int n, const void* const* w, const int* m,
           int k, const _Float16* x, float* const* y, int nrows, void* qa,
           float* qs, float* xs, float* xs16, bool quantized = false);

/// Requantizes Q8_0 rows [rows][k] to Q2_K (k % 256 == 0, rows % 16 == 0; 84
/// bytes per 256), plain rounding: a draft-only copy that only ranks
/// candidates. Tiled per 16 rows and superblock (1344 bytes): the 2-bit bytes
/// [half][row][32], the scale bytes [half][row][8], then d, dmin [row].
void Q8ToQ2K(hipStream_t s, const void* src, int rows, int k, void* dst);
void Q8ToQ2K(hipStream_t s, const void* src, int rows, int k, void* dst);

/// dst[i] = float(src[i]), i < n.
void ToFloat(hipStream_t s, const _Float16* src, std::size_t n, float* dst);

}  // namespace gufo::models::inkling2::d2
