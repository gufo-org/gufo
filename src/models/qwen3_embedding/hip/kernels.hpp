// Launch wrappers for the embedding kernels (kernels.hip). Host code only sees
// this header.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>
#include <vector>

namespace gufo::models::qwen3_embedding::k {

constexpr int kHidden = 1024;
constexpr int kHeads = 16;
constexpr int kKvHeads = 8;
constexpr int kHeadDim = 128;
constexpr int kInter = 3072;
constexpr int kQWidth = kHeads * kHeadDim;     // 2048
constexpr int kKvWidth = kKvHeads * kHeadDim;  // 1024
// Row pitch of the fp32 residual stream (floats). A pitch that is a multiple of
// 4 KB aliases in the memory system (like the GEMM operands).
constexpr int kLdR = kHidden + 32;

// y[tok][n] = sum_k x[tok][k] * w[n][k], fp32 accumulate, bf16 inputs (raw
// uint16 bits), fp32 output (row pitch ldy). Batch-invariant: strictly
// increasing 16-wide WMMA steps over k, no split-K, one tile configuration for
// every `tokens`. n % 128 == 0, k % 32 == 0; ldw and ldx are row pitches in
// elements (multiples of 8). Pitches of k + 64 avoid a 2 KB aliasing penalty in
// the memory system (see docs/internal/models/qwen3-reranker-0.6b/FORWARD.md).
void Gemm(const std::uint16_t* w, const std::uint16_t* x, float* y, int tokens,
          int n, int k, int ldw, int ldx, int ldy, hipStream_t stream);

// Q8_0-packed weights (see src/q8.hpp): the same GEMMs as above, but `w`
// points at packed block_q8_0 rows with row stride `row_bytes` = (k / 32) * 34
// instead of a bf16 pitch. Activations stay bf16; the decode
// (fp32(d) * qs, the same formula as gufo::quant::DequantizeQ8_0) happens
// in-kernel, so packed weights stay resident on the device.

// resid[t][:] += x w^T, bit-identical to Gemm followed by an fp32 add of the
// result into resid (O and down projections).
void GemmResid(const std::uint16_t* w, const std::uint16_t* x, float* resid,
               int tokens, int n, int k, int ldw, int ldx, int ldr,
               hipStream_t stream);

// GemmResid followed by the row norm: xn_out[t] = bf16(rmsnorm(resid[t]) *
// norm_w) for every row; bit-identical to GemmResid then AddNorm(delta =
// nullptr). n = 1024, k % 64 == 0. counters: ceil(tokens / 256) ints, zero on
// entry, left zero.
void GemmResidNorm(const std::uint16_t* w, const std::uint16_t* x, float* resid,
                   int tokens, int n, int k, int ldw, int ldx, int ldr,
                   int* counters, const std::uint16_t* norm_w,
                   std::uint16_t* xn_out, int ldn, float eps,
                   hipStream_t stream);

// out[t][f] = bf16(silu(gate) * up) with w = [gate (inter rows); up (inter
// rows)]; bit-identical to Gemm + a separate SiLU * mul kernel. out has row
// pitch ldo.
void GemmGateUpSilu(const std::uint16_t* w, const std::uint16_t* x,
                    std::uint16_t* out, int tokens, int inter, int k, int ldw,
                    int ldx, int ldo, hipStream_t stream);
void GemmQ8(const std::uint8_t* w, const std::uint16_t* x, float* y, int tokens,
            int n, int k, std::size_t row_bytes, int ldx, int ldy,
            hipStream_t stream);
void GemmResidQ8(const std::uint8_t* w, const std::uint16_t* x, float* resid,
                 int tokens, int n, int k, std::size_t row_bytes, int ldx,
                 int ldr, hipStream_t stream);
void GemmResidNormQ8(const std::uint8_t* w, const std::uint16_t* x,
                     float* resid, int tokens, int n, int k,
                     std::size_t row_bytes, int ldx, int ldr, int* counters,
                     const std::uint16_t* norm_w, std::uint16_t* xn_out,
                     int ldn, float eps, hipStream_t stream);
void GemmGateUpSiluQ8(const std::uint8_t* w, const std::uint16_t* x,
                      std::uint16_t* out, int tokens, int inter, int k,
                      std::size_t row_bytes, int ldx, int ldo,
                      hipStream_t stream);
void GemmQkvPrepQ8(const std::uint8_t* w, const std::uint16_t* x, int tokens,
                   std::size_t row_bytes, int ldx, const std::int32_t* pos,
                   const std::uint16_t* q_norm, const std::uint16_t* k_norm,
                   const float* inv_freq, float eps,
                   const std::int32_t* row_slot_off,
                   const std::int32_t* row_slots, std::uint16_t* kf,
                   std::uint16_t* vf, std::uint32_t nkt, std::uint16_t* qf,
                   const std::int32_t* q_row_slot, hipStream_t stream);

// One packed varlen attention batch (see rr_attn.hpp). Sequences own key slots
// (32-aligned); query work is a table of 16-query tiles. Row r of the packed
// K/V rows feeds the slots row_slots[row_slot_off[r] .. row_slot_off[r+1]).
struct SeqSpec {
  int q_row0;     // first query row (index into the Q rows / context rows)
  int q_count;    // queries of this sequence
  int first_pos;  // sequence position of the first query
  int pre_len;  // keys 0..pre_len-1 come from packed rows 0..pre_len-1 (shared
                // prefix)
  int own_row;  // key pre_len + i comes from packed row own_row + i
  int pre_row0 = 0;  // key p < pre_len comes from packed row pre_row0 + p
};
struct AttnPlan {
  std::vector<std::uint32_t>
      tiles;  // 4 words per tile: q_begin, q_count, slot_base, pos0
  std::vector<std::int32_t>
      q_row_slot;  // query row -> tile * 16 + i (Q fragment layout), -1 if none
  std::vector<std::int32_t> row_slot_off;  // rows + 1 entries
  std::vector<std::int32_t> row_slots;
  std::uint32_t ntiles{0};
  std::uint32_t nkt{0};  // key tiles of 16 slots over all sequences
};
// rows = number of packed K/V rows.
AttnPlan BuildAttnPlan(const std::vector<SeqSpec>& seqs, int rows);

// qkv projection (n = 4096) with qk-norm + RoPE fused in the epilogue: Q goes
// to qf (f16 x 1/sqrt(128), attention tile fragment layout, indexed by
// q_row_slot), K (norm + RoPE, f16) and V (f16) to the key fragment layouts kf,
// vf. kf, vf and qf must be zeroed once per batch.
void GemmQkvPrep(const std::uint16_t* w, const std::uint16_t* x, int tokens,
                 int ldw, int ldx, const std::int32_t* pos,
                 const std::uint16_t* q_norm, const std::uint16_t* k_norm,
                 const float* inv_freq, float eps,
                 const std::int32_t* row_slot_off,
                 const std::int32_t* row_slots, std::uint16_t* kf,
                 std::uint16_t* vf, std::uint32_t nkt, std::uint16_t* qf,
                 const std::int32_t* q_row_slot, hipStream_t stream);

// K (qk-norm + RoPE, f16) and V (f16) from fp32 projections ksrc (K at +0, V at
// +1024, row pitch ld_kv) into kf, vf.
void KvPrepFrag(const float* ksrc, int ld_kv, const std::int32_t* pos,
                const std::uint16_t* k_norm, const float* inv_freq,
                const std::int32_t* row_slot_off, const std::int32_t* row_slots,
                std::uint16_t* kf, std::uint16_t* vf, std::uint32_t nkt,
                int rows, float eps, hipStream_t stream);

// Causal attention over the plan: Q either as fp32 rows (q_f32) or in the tile
// fragment layout (q_frag), bf16 context into out with row pitch ldo (= 2112
// feeds the O GEMM directly). Bit-identical for the two Q forms.
void AttentionPacked(const float* q_f32, const std::uint16_t* q_frag,
                     const std::uint16_t* kf, const std::uint16_t* vf,
                     std::uint16_t* out, const std::uint32_t* tiles,
                     std::uint32_t ntiles, std::uint32_t nkt, int ldo,
                     hipStream_t stream);

// resid[t] = float(embed[ids[t]])  (bf16 -> fp32 is exact)
void EmbedGather(float* resid, const std::uint16_t* embed,
                 const std::int32_t* ids, int tokens, hipStream_t stream);
void EmbedGatherQ8(float* resid, const std::uint8_t* embed,
                   std::size_t row_bytes, const std::int32_t* ids, int tokens,
                   hipStream_t stream);

// For each row r < rows: row = rows_map ? rows_map[r] : r; if (delta)
// resid[row] += delta[r]; out[r] = bf16(resid[row] * rsqrt(mean(resid[row]^2) +
// eps) * w).
void AddNorm(float* resid, const std::int32_t* rows_map, const float* delta,
             const std::uint16_t* w, std::uint16_t* out, int ld_out, int rows,
             float eps, hipStream_t stream);

// Gathers bf16 rows: out[r] = in[rows_map[r]] (kHidden wide; row pitches ld_in,
// ld_out).
void GatherRowsBf16(const std::uint16_t* in, const std::int32_t* rows_map,
                    std::uint16_t* out, int ld_in, int ld_out, int rows,
                    hipStream_t stream);

// Final: for pair p: row = rows_map[p]; resid[row] += delta[p] (when delta);
// fp32 final norm; two-row head dots in fp32. margin = l_yes - l_no. hidden_out
// (optional) receives the fp32 normed row.
void Head(float* resid, const std::int32_t* rows_map, const float* delta,
          const std::uint16_t* norm_w, const std::uint16_t* head_yes,
          const std::uint16_t* head_no, float* l_yes, float* l_no,
          float* margin, float* hidden_out, int pairs, float eps,
          hipStream_t stream);

// Q8 variant of Head for a packed embedding table: the two head rows are
// decoded in-kernel (fp32(d) * qs) from `embed_q8` instead of read as bf16.
// `yes_row`/`no_row` are vocabulary rows (Impl::kYes/kNo).
void HeadQ8(float* resid, const std::int32_t* rows_map, const float* delta,
            const std::uint16_t* norm_w, const std::uint8_t* embed_q8,
            std::size_t embed_row_bytes, std::int32_t yes_row,
            std::int32_t no_row, float* l_yes, float* l_no, float* margin,
            float* hidden_out, int pairs, float eps, hipStream_t stream);

}  // namespace gufo::models::qwen3_embedding::k
