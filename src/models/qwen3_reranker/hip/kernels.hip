// Qwen3-Reranker kernels (gfx1151, wave32).
//
// Numerical contract (docs/internal/models/qwen3-reranker-0.6b/FORWARD.md):
// fp32 residual, norms, RoPE, softmax and head; bf16 GEMM inputs with exact
// BF16 weights; K/V and P in f16. Every kernel's result for a token depends
// only on that token's own sequence, never on the batch it is packed with:
// reductions walk a fixed order, there is no split-K and there are no float
// atomics.
//
// The GEMM family lives in rr_gemm.hpp (batch-invariant bf16 WMMA, derived from
// Gufo's blocked BF16 WMMA GEMM in tools/bench/bf16_gemm_bench.hip).
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/models/qwen3_reranker/hip/kernels.hpp"
#include "src/models/qwen3_reranker/hip/rr_attn.hpp"
#include "src/models/qwen3_reranker/hip/rr_gemm.hpp"
#include "src/models/qwen3_reranker/hip/rr_kvprep.hpp"

namespace gufo::models::qwen3_reranker::k {
namespace {

// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ std::uint16_t F2Bf(float f) {
  const std::uint32_t b = __float_as_uint(f);
  if ((b & 0x7fffffffU) > 0x7f800000U)
    return static_cast<std::uint16_t>((b >> 16) | 0x40U);
  return static_cast<std::uint16_t>((b + 0x7fffU + ((b >> 16) & 1U)) >> 16);
}
__device__ __forceinline__ float Bf2F(std::uint16_t b) {
  return __uint_as_float(static_cast<std::uint32_t>(b) << 16);
}

// Fixed-order sum over a 256-thread block (8 waves): xor butterfly in each
// wave, then waves added in index order by every thread.
__device__ __forceinline__ float BlockSum256(float v, float* sh) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v += __shfl_xor(v, o);
  const int w = threadIdx.x >> 5;
  if ((threadIdx.x & 31) == 0)
    sh[w] = v;
  __syncthreads();
  float t = sh[0];
#pragma unroll
  for (int i = 1; i < 8; ++i)
    t += sh[i];
  __syncthreads();
  return t;
}

__global__ __launch_bounds__(256) void EmbedGatherK(float* resid,
                                                    const std::uint16_t* embed,
                                                    const std::int32_t* ids) {
  const std::size_t t = blockIdx.x;
  const std::uint16_t* src = embed + static_cast<std::size_t>(ids[t]) * kHidden;
  for (int i = threadIdx.x; i < kHidden; i += 256)
    resid[t * kLdR + i] = Bf2F(src[i]);
}

__global__ __launch_bounds__(256) void AddNormK(
    float* resid, const std::int32_t* rows_map, const float* delta,
    const std::uint16_t* w, std::uint16_t* out, int ld_out, float eps) {
  __shared__ float sh[8];
  const std::size_t r = blockIdx.x;
  const std::size_t row = rows_map ? static_cast<std::size_t>(rows_map[r]) : r;
  float* x = resid + row * kLdR;
  float v[4];
  float s = 0.0F;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = threadIdx.x + i * 256;
    float a = x[idx];
    if (delta != nullptr) {
      a += delta[r * kHidden + idx];
      x[idx] = a;
    }
    v[i] = a;
    s = fmaf(a, a, s);
  }
  s = BlockSum256(s, sh);
  // fmaf, not a*b+c: the same rounding in every kernel that normalizes,
  // whatever the compiler would contract (the bit-exactness guarantees depend
  // on it).
  const float inv = 1.0F / sqrtf(fmaf(s, 1.0F / kHidden, eps));
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = threadIdx.x + i * 256;
    out[r * ld_out + idx] = F2Bf((v[i] * inv) * Bf2F(w[idx]));
  }
}

__global__ __launch_bounds__(128) void GatherRowsBf16K(
    const std::uint16_t* in, const std::int32_t* rows_map, std::uint16_t* out,
    int ld_in, int ld_out) {
  const std::size_t r = blockIdx.x;
  const uint4* src = reinterpret_cast<const uint4*>(
      in + static_cast<std::size_t>(rows_map[r]) * ld_in);
  reinterpret_cast<uint4*>(out + r * ld_out)[threadIdx.x] = src[threadIdx.x];
}

__global__ __launch_bounds__(256) void HeadK(
    float* resid, const std::int32_t* rows_map, const float* delta,
    const std::uint16_t* nw, const std::uint16_t* head_yes,
    const std::uint16_t* head_no, float* l_yes, float* l_no, float* margin,
    float* hidden_out, float eps) {
  __shared__ float sh[8];
  const std::size_t p = blockIdx.x;
  float* x = resid + static_cast<std::size_t>(rows_map[p]) * kLdR;
  float v[4];
  float s = 0.0F;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = threadIdx.x + i * 256;
    float a = x[idx];
    if (delta != nullptr) {
      a += delta[p * kHidden + idx];
      x[idx] = a;
    }
    v[i] = a;
    s = fmaf(a, a, s);
  }
  s = BlockSum256(s, sh);
  // fmaf, not a*b+c: the same rounding in every kernel that normalizes,
  // whatever the compiler would contract (the bit-exactness guarantees depend
  // on it).
  const float inv = 1.0F / sqrtf(fmaf(s, 1.0F / kHidden, eps));
  float dy = 0.0F;
  float dn = 0.0F;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = threadIdx.x + i * 256;
    const float h = (v[i] * inv) * Bf2F(nw[idx]);
    if (hidden_out != nullptr)
      hidden_out[p * kHidden + idx] = h;
    dy = fmaf(h, Bf2F(head_yes[idx]), dy);
    dn = fmaf(h, Bf2F(head_no[idx]), dn);
  }
  dy = BlockSum256(dy, sh);
  dn = BlockSum256(dn, sh);
  if (threadIdx.x == 0) {
    l_yes[p] = dy;
    l_no[p] = dn;
    margin[p] = dy - dn;
  }
}

}  // namespace

namespace {
// Up to this many tokens every block of an O or down GEMM runs at once: 8
// blocks of 128 features x 256 tokens per token tile, two per WGP (1,280 tokens
// on 20 WGPs).
int ShortBatchTokens() {
  static const int tokens = [] {
    int device = 0, wgps = 0;
    if (hipGetDevice(&device) != hipSuccess ||
        hipDeviceGetAttribute(&wgps, hipDeviceAttributeMultiprocessorCount,
                              device) != hipSuccess)
      return 0;
    return wgps * 2 / 8 * 256;
  }();
  return tokens;
}
// A short batch that ends in the first half of a 256-token tile. Its last tile
// takes as long as a full one, with half of the waves idle, so blocks of 128
// tokens finish earlier (257 to 384 tokens: gate/up 27%, qkv up to 25% less).
bool HalfTiles(int tokens) {
  return tokens <= ShortBatchTokens() && (tokens - 1) / 128 % 2 == 0;
}
}  // namespace

void Gemm(const std::uint16_t* w, const std::uint16_t* x, float* y, int tokens,
          int n, int k, int ldw, int ldx, int ldy, hipStream_t stream) {
  rr::Gemm(w, x, y, tokens, n, k, ldw, ldx, ldy, stream);
}

void GemmResid(const std::uint16_t* w, const std::uint16_t* x, float* resid,
               int tokens, int n, int k, int ldw, int ldx, int ldr,
               hipStream_t stream) {
  rr::GemmResid(w, x, resid, tokens, n, k, ldw, ldx, ldr, stream);
}

void GemmResidNorm(const std::uint16_t* w, const std::uint16_t* x, float* resid,
                   int tokens, int n, int k, int ldw, int ldx, int ldr,
                   int* counters, const std::uint16_t* norm_w,
                   std::uint16_t* xn_out, int ldn, float eps,
                   hipStream_t stream) {
  // The fused norm of a token tile runs in the one block that finishes last. In
  // a short batch no other block is left to run beside it, so a norm kernel
  // over the whole GPU is faster, and so are smaller GEMM blocks. Same bits.
  if (tokens <= ShortBatchTokens()) {
    // Up to 512 tokens every 256-token block has a compute unit of its own,
    // above 1,024 the half tiles queue.
    if (tokens > 512 && tokens <= 1024 && HalfTiles(tokens))
      rr::GemmResidShort<1, 2>(w, x, resid, tokens, n, k, ldw, ldx, ldr,
                               stream);
    else
      rr::GemmResidShort<1, 4>(w, x, resid, tokens, n, k, ldw, ldx, ldr,
                               stream);
    AddNorm(resid, nullptr, nullptr, norm_w, xn_out, ldn, tokens, eps, stream);
    return;
  }
  rr::GemmResidNorm(w, x, resid, tokens, n, k, ldw, ldx, ldr, counters, norm_w,
                    xn_out, ldn, eps, stream);
}

void GemmGateUpSilu(const std::uint16_t* w, const std::uint16_t* x,
                    std::uint16_t* out, int tokens, int inter, int k, int ldw,
                    int ldx, int ldo, hipStream_t stream) {
  if (k % 64 == 0 && HalfTiles(tokens)) {
    rr::GemmGateUpSiluShort<2, 2>(w, x, out, tokens, inter, k, ldw, ldx, ldo,
                                  stream);
    return;
  }
  // One token tile (256 rows) is 48 blocks for 20 WGPs: twice as many of half
  // the size share the work better. Same bits.
  if (tokens <= 256 && k % 64 == 0) {
    rr::GemmGateUpSiluShort<1, 4>(w, x, out, tokens, inter, k, ldw, ldx, ldo,
                                  stream);
    return;
  }
  rr::GemmGateUpSilu(w, x, out, tokens, inter, k, ldw, ldx, ldo, stream);
}

AttnPlan BuildAttnPlan(const std::vector<SeqSpec>& seqs, int rows) {
  std::vector<rra::SeqSpec> sp;
  sp.reserve(seqs.size());
  for (const SeqSpec& s : seqs)
    sp.push_back(
        {s.q_row0, s.q_count, s.first_pos, s.pre_len, s.own_row, s.pre_row0});
  rra::Plan pl = rra::BuildPlan(sp);
  rra::RowSlots rs = rra::BuildRowSlots(pl.slot_row, rows);
  AttnPlan out;
  out.tiles.reserve(pl.tiles.size() * 4);
  for (const rra::Tile& t : pl.tiles) {
    out.tiles.push_back(t.q_begin);
    out.tiles.push_back(t.q_count);
    out.tiles.push_back(t.slot_base);
    out.tiles.push_back(t.pos0);
  }
  out.ntiles = static_cast<std::uint32_t>(pl.tiles.size());
  out.nkt = pl.nkt;
  out.q_row_slot = std::move(pl.q_row_slot);
  out.row_slot_off = std::move(rs.off);
  out.row_slots = std::move(rs.slots);
  return out;
}

void GemmQkvPrep(const std::uint16_t* w, const std::uint16_t* x, int tokens,
                 int ldw, int ldx, const std::int32_t* pos,
                 const std::uint16_t* q_norm, const std::uint16_t* k_norm,
                 const float* inv_freq, float eps,
                 const std::int32_t* row_slot_off,
                 const std::int32_t* row_slots, std::uint16_t* kf,
                 std::uint16_t* vf, std::uint32_t nkt, std::uint16_t* qf,
                 const std::int32_t* q_row_slot, hipStream_t stream) {
  rr::gemm_detail::EpiQkvPrep epi{
      pos,     q_norm,       k_norm,    inv_freq, eps, nullptr, 0,
      nullptr, row_slot_off, row_slots, kf,       vf,  nkt};
  epi.qf_out = qf;
  epi.q_row_slot = q_row_slot;
  if (HalfTiles(tokens)) {
    rr::GemmQkvPrepShort<2>(w, x, tokens, kHidden, ldw, ldx, epi, stream);
    return;
  }
  rr::GemmQkvPrep(w, x, tokens, kHidden, ldw, ldx, epi, stream);
}

void KvPrepFrag(const float* ksrc, int ld_kv, const std::int32_t* pos,
                const std::uint16_t* k_norm, const float* inv_freq,
                const std::int32_t* row_slot_off, const std::int32_t* row_slots,
                std::uint16_t* kf, std::uint16_t* vf, std::uint32_t nkt,
                int rows, float eps, hipStream_t stream) {
  rra::KvPrepFrag(ksrc, ld_kv, pos, k_norm, inv_freq, row_slot_off, row_slots,
                  kf, vf, nkt, rows, eps, stream);
}

void AttentionPacked(const float* q_f32, const std::uint16_t* q_frag,
                     const std::uint16_t* kf, const std::uint16_t* vf,
                     std::uint16_t* out, const std::uint32_t* tiles,
                     std::uint32_t ntiles, std::uint32_t nkt, int ldo,
                     hipStream_t stream) {
  if (ntiles == 0)
    return;
  rra::LaunchAttnL(
      q_f32, kf, vf, out, reinterpret_cast<const rra::Tile*>(tiles), ntiles,
      nkt, stream, q_frag, q_frag != nullptr, static_cast<std::uint32_t>(ldo));
}

void EmbedGather(float* resid, const std::uint16_t* embed,
                 const std::int32_t* ids, int tokens, hipStream_t stream) {
  if (tokens > 0)
    EmbedGatherK<<<tokens, 256, 0, stream>>>(resid, embed, ids);
}

void AddNorm(float* resid, const std::int32_t* rows_map, const float* delta,
             const std::uint16_t* w, std::uint16_t* out, int ld_out, int rows,
             float eps, hipStream_t stream) {
  if (rows > 0)
    AddNormK<<<rows, 256, 0, stream>>>(resid, rows_map, delta, w, out, ld_out,
                                       eps);
}

void GatherRowsBf16(const std::uint16_t* in, const std::int32_t* rows_map,
                    std::uint16_t* out, int ld_in, int ld_out, int rows,
                    hipStream_t stream) {
  if (rows > 0)
    GatherRowsBf16K<<<rows, 128, 0, stream>>>(in, rows_map, out, ld_in, ld_out);
}

void Head(float* resid, const std::int32_t* rows_map, const float* delta,
          const std::uint16_t* norm_w, const std::uint16_t* head_yes,
          const std::uint16_t* head_no, float* l_yes, float* l_no,
          float* margin, float* hidden_out, int pairs, float eps,
          hipStream_t stream) {
  if (pairs > 0) {
    HeadK<<<pairs, 256, 0, stream>>>(resid, rows_map, delta, norm_w, head_yes,
                                     head_no, l_yes, l_no, margin, hidden_out,
                                     eps);
  }
}

}  // namespace gufo::models::qwen3_reranker::k
