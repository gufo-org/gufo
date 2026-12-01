// incoai's DFlash2 drafter of Inkling 2 Mini (Drafter with a DFlash2 GGUF,
// tools/models/inkling2/convert_dflash2.py): the implementation behind
// Drafter's d2_.
//
// Context: each committed token's four features [f5; f23; f41; f48] (the same
// rows the DSpark drafter reads) become c = rms_norm(fc . f), and every layer
// keeps K = rope(k_norm(W_k c)), V = W_v c in a ring of the last 2048
// positions. A block [anchor, mask x 7] at positions pos..pos+7 runs five
// layers (non-causal attention over the context window and the block, each
// sublayer wrapped in a two-tap grouped dynamic convolution over the block
// rows), and the candidate selector walks the target head's top 16 of each
// row with the predecessor/successor codebooks' transition scores.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "src/models/inkling2/dspark.hpp"

namespace gufo::core {
class GgufReader;
}
namespace gufo::hip {
class WeightUpload;
}

namespace gufo::models::inkling2 {

struct Drafter::D2 {
  std::unique_ptr<core::GgufReader> reader;
  Target target{};
  std::vector<void*> allocs;
  std::unique_ptr<::gufo::hip::WeightUpload> upload;
  float theta = 1e4f, eps = 1e-6f, softcap = 30.f;
  int mask_id = 0;
  // The target head's rows the drafter scores: the text vocabulary rounded up
  // to 16. A draft-only Q2_K copy of them (head2, made at load) shortlists
  // d2::kShortlist rows per draft row; their exact logits come from the
  // target's Q8_0 rows.
  int head_rows = 0;
  void* head2 = nullptr;
  static constexpr int kShortlistRows = 32;  // head rows of the Q2_K path
  _Float16* hc16 = nullptr;  // the head's rows, compacted: [S * 7][2304]
  float *cand_v = nullptr, *cand_x = nullptr;
  int* cand_i = nullptr;

  /// A weight matrix: Q8_0 (the DSpark drafter's int8 WMMA GEMV) or a K-quant
  /// of the Q4_K_M recipe (Q4_K, Q6_K: d2::GemvK). Activations are F16,
  /// quantized to int8 per 32 values by the GEMVs.
  struct Mat {
    const void* w = nullptr;
    int type = 0;  // ggml type
  };
  struct Layer {
    const float *attn_norm, *ffn_norm, *q_norm, *k_norm, *aconv_base,
        *fconv_base;
    Mat wq, wk, wv, wo, wg, wu, wd, aconv, fconv;
  };
  std::array<Layer, 5> layer{};
  Mat fc, sel_hidden, pcb, scb;
  const float *enc_norm = nullptr, *out_norm = nullptr;

  // block scratch: kMaxSessions blocks of 8 rows
  float *x, *h, *q, *k, *v, *y, *g, *u, *coef, *hid, *logits, *wsa, *tk_ws,
      *tk_vals, *mask, *d_conf;
  int *tk_ids, *d_anchor, *d_pos, *d_tok;
  _Float16 *h16, *a16, *o16;
  float* xs;    // per-32 activation sums of the Q4_K GEMV
  float* xs16;  // per-16 activation sums of the Q2_K GEMV
  // the selector's codebook rows of every block row's candidates and of the
  // anchors, F32
  float *succ_f, *pred_f, *panc_f;
  void* qa = nullptr;
  float* qs = nullptr;
  void* qa8 = nullptr;  // the Q8_0 GEMVs' quantized input
  float* qs8 = nullptr;
  int* h_in = nullptr;
  float* h_out = nullptr;
  // injection scratch of the decode steps' GEMVs: kInjectRows rows (prefill
  // rows take the dense GEMMs and the pf_ scratch)
  static constexpr int kInjectRows = 64;
  _Float16 *f16, *c16;
  float *c, *kraw, *vraw;
  // prefill injection (Drafter::SetPrefillScratch): up to pf_rows rows of
  // the encoded context (F32, F16), one layer's K and V, the dense GEMMs'
  // work items
  // (chunks of kPrefillChunk rows: their GEMM operands and outputs stay in
  // the 32 MB last-level cache; 4096-row K/V projections took 3.5x as long
  // as 2048 rows, and 1024-row chunks measured fastest)
  static constexpr int kPrefillChunk = 1024;
  int pf_rows = 0;
  float *pf_c = nullptr, *pf_k = nullptr, *pf_v = nullptr;
  _Float16* pf_c16 = nullptr;
  int* pf_items = nullptr;

  ~D2();
};

}  // namespace gufo::models::inkling2
