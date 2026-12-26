// Kernels of the Qwen3 prefill (qwen3pre.py): the matrix product of mlir-aie,
// and the phases between the products (see plan.py for the data layouts).

//===- mm_bfp_mixed.cc ------------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// ATB microkernel, bf16 A / bfp16ebs8 B / bf16 C variant. A is converted to
// bfp16ebs8 in a stack staging buffer first (sizeof(bfp16ebs8) == 1 on Peano,
// so all bfp16ebs8* arithmetic below is byte arithmetic), then the MAC loop
// streams A and B as 576-bit blocks while C is plain bf16 load/store.
// Register placement uses DM-bank annotations: A -> bank A, B -> bank B,
// C -> bank C, raw A input -> bank D.
//
// Compute structure: per call, 2 block rows x 8 blocks of 16x16; each block
// runs 8 expanded k-steps (2 A pops + 2 B pops + 4 8x8x8 MACs, B-first at
// fill steps 0 and 4) in a post-RA-pipelined blk loop with next-block C
// prefetch. Measured II=42, NS=2.

#include <aie_api/aie.hpp>

#include "aie_kernel_utils.h"

template <typename T, unsigned N, aie_dm_resource R>
using InBufStream = aie::block_vector_restrict_input_buffer_stream<T, N, R>;
template <typename T, unsigned N, aie_dm_resource R>
using OutBufStream = aie::block_vector_output_buffer_stream<T, N, R>;

// Per-core L1 C tile is (m, n); the L1 A sub-tile is (m/rho, k). The kernel
// is invoked rho times per (A-sub-tile, B-tile) pair and rotates over the
// rho C stripes (m/rho rows each) via g_counter.
constexpr int rho = 4;
constexpr int m = 128;
constexpr int k = 64;
constexpr int n = 128;
constexpr int m_a = m / rho;

// aie::mmul sub-tile shape (the only shape supported for bfp16ebs8 on
// AIE2P): per MAC, an r x s A panel times an s x t B panel accumulates
// into r x t of C.
constexpr int r = 8; // MAC rows (A/C)
constexpr int s = 8; // MAC reduction step (k-columns per MAC)
constexpr int t = 8; // MAC columns (B/C)

static_assert(m * rho == 512 && k == 64 && n == 128 && rho == 4);

extern "C" {

static int g_counter = 0;

void matmul_vectorized_different_datatypes(const bfp16ebs8 *__restrict pA_in,
                                           bfp16ebs8 *__restrict pB_in,
                                           bfloat16 *__restrict pC_curtile) {
  event0();
  // Round-to-nearest-even (Peano defaults to floor on converts).
  aie::set_rounding(aie::rounding_mode::conv_even);
  bfloat16 *__restrict pC_tile = pC_curtile + g_counter * (m_a * n);
  g_counter = (g_counter == rho - 1) ? 0 : g_counter + 1;

  using AStream = InBufStream<bfp16ebs8, r * s, aie_dm_resource::a>;
  using BStream = InBufStream<bfp16ebs8, s * t, aie_dm_resource::b>;
  using CPtr = bfloat16 __aie_dm_resource_c *__restrict;
  using MMUL = aie::mmul<r, s, t, bfp16ebs8>;

  const bfp16ebs8 *pA_base = pA_in;
  CPtr const pC_base = (CPtr)pC_tile;

  for (int br = 0; br < m_a / (2 * r); br++) {
    // Persistent sliding B stream per block row.
    BStream b_stream(pB_in);
    {
      // C layout: r x t row-major sub-blocks over the (m, n) tile; the
      // +r*n offsets below step to the second r-row half (rows r..2r-1)
      // of the 2r-row block.
      CPtr pC = pC_base + br * (2 * r * n);

      aie::vector<bfloat16, r * t> c0 = aie::load_v<r * t>(pC);
      aie::vector<bfloat16, r * t> c1 = aie::load_v<r * t>(pC + r * t);
      for (int blk = 0; blk < n / (2 * t); blk++) {
        CPtr pCb = pC + blk * (2 * r * t);
        CPtr pNext = (blk < n / (2 * t) - 1) ? pCb + 2 * r * t : pCb;

        MMUL acc0((aie::accum<accfloat, r * t>(c0)));
        MMUL acc1((aie::accum<accfloat, r * t>(c1)));
        MMUL acc2(
            (aie::accum<accfloat, r * t>(aie::load_v<r * t>(pCb + r * n))));
        MMUL acc3((aie::accum<accfloat, r * t>(
            aie::load_v<r * t>(pCb + r * t + r * n))));

        // Prefetch next block's first C pair while this block computes.
        c0 = aie::load_v<r * t>(pNext);
        c1 = aie::load_v<r * t>(pNext + r * t);

        // Fresh A stream per block: re-reads this block row's band (fills
        // constant-fold before pops 0 and 8).
        AStream a_stream(pA_base);
        a_stream.seek(br * (2 * k / s));

        // One k-step: 2 A pops + 2 B pops + 4 8x8x8 MACs. On fill steps
        // (B pops 0 and 8 of each 16-pop stream buffer) the B pops come
        // first so the fifo_ld_fill emits ahead of the A-stream ops.
        auto kstep = [&]<bool BFILL>() __attribute__((always_inline)) {
          aie::block_vector<bfp16ebs8, r * s> A0, A1; // r x s A panels
          aie::block_vector<bfp16ebs8, s * t> B0, B1; // s x t B panels
          if constexpr (BFILL) {
            B0 = b_stream.pop();
            B1 = b_stream.pop();
            A0 = a_stream.pop();
            A1 = a_stream.pop();
          } else {
            A0 = a_stream.pop();
            A1 = a_stream.pop();
            B0 = b_stream.pop();
            B1 = b_stream.pop();
          }
          acc0.mac(A0, aie::op_transpose(B0));
          acc1.mac(A0, aie::op_transpose(B1));
          acc2.mac(A1, aie::op_transpose(B0));
          acc3.mac(A1, aie::op_transpose(B1));
        };
        kstep.operator()<true>();
        kstep.operator()<false>();
        kstep.operator()<false>();
        kstep.operator()<false>();
        kstep.operator()<true>();
        kstep.operator()<false>();
        kstep.operator()<false>();
        kstep.operator()<false>();

        aie::store_v(pCb, acc0.template to_vector<bfloat16>());
        aie::store_v(pCb + r * t, acc1.template to_vector<bfloat16>());
        aie::store_v(pCb + r * n, acc2.template to_vector<bfloat16>());
        aie::store_v(pCb + r * t + r * n, acc3.template to_vector<bfloat16>());
      }
    }
  }

  event1();
}
}

// ---- The other phases. Program memory is 16 KB a core: what runs rarely is
// compiled for size.
#define SMALL __attribute__((noinline, minsize))
#define FAST __attribute__((noinline))

namespace {

using Acc = aie::accum<accfloat, 64>;
using Bf = aie::vector<bfloat16, 64>;
using Block = aie::block_vector<bfp16ebs8, 64>;
using Bank = aie_dm_resource;
using InA = InBufStream<bfp16ebs8, 64, Bank::a>;
using InB = InBufStream<bfp16ebs8, 64, Bank::b>;
using Out = OutBufStream<bfp16ebs8, 64, Bank::a>;
using Mm = aie::mmul<8, 8, 8, bfp16ebs8, bfp16ebs8>;
constexpr int kH = 2048, kD = 128;
constexpr float kEps = 1e-6f;
constexpr int kChunk = 576;     // elements of 16 rows x 64 columns in bfp16

int row_slot;  // of the 16 rows of a C object
int phase_at, activate, busy;
int attn_part, attn_round, attn_b, attn_object;
// Per 32 rows the first K/V object (32 positions) of their sequence.
int16 sequence_start[PREFILL_ROWS / 32];
alignas(64) bfloat16 qk_norm[2 * kD];  // the q norm times log2(e) / sqrt(128), the k norm
alignas(64) bfloat16 chunk[kChunk];

inline Acc Wide(Bf v) {
  Acc a;
  a.from_vector(v);
  return a;
}
inline Acc Wide(const float* p) {
  Acc a;
  a.from_vector(aie::load_v<64>(p));
  return a;
}
inline Bf ToBf(Acc a) { return a.template to_vector<bfloat16>(); }
inline Block ToBlock(Acc a) { return a.template to_vector<bfp16ebs8>(); }
inline Bf Splat(float v) { return aie::broadcast<bfloat16, 64>(v); }

// Powers of two in two steps, as the processor's own exp2 is off by up to 8%
// (its tanh as well). Fixed: a number with 7 bits for the fraction, which are
// then a bf16's exponent and mantissa.
using Fixed = aie::vector<int16, 64>;
inline Fixed Every(int v) { return aie::broadcast<int16, 64>(int16(v)); }
inline Acc Every(float v) {
  Acc a;
  a.from_vector(aie::broadcast<float, 64>(v));
  return a;
}
// Of v + Magic<Bits>(), v with `Bits` bits for the fraction, or the end of the range.
template<int Bits>
constexpr float Magic() { return float(3 << (22 - Bits)); }
template<int Bits>
inline __attribute__((always_inline)) Fixed ToFixed(Acc v) {
  aie::accum<acc32, 64> zero;
  zero.from_vector(aie::broadcast<int32, 64>(std::bit_cast<int32>(Magic<Bits>())));
  return aie::sub(v.template cast_to<acc32>(), zero).template to_vector<int16>(0);
}
// 3 * 2^e to about 0.3% of it: 2^(m - 1) = (m * m + 2) / 3 for m from 1 to 2.
inline __attribute__((always_inline)) Bf Exp2(Fixed e) {
  const Fixed fraction = aie::bit_and(e, Every(0x7F));
  const Bf m = aie::add(fraction, Every(0x3F80)).template cast_to<bfloat16>();
  const Bf p = ToBf(aie::mac(Wide(Splat(2.0f)), m, m));
  return aie::add(p.template cast_to<int16>(), aie::sub(e, fraction)).template cast_to<bfloat16>();
}

// 64 values to linear elements p on, within a row: where the C object's
// untiling to rows of 128 in DDR reads them from.
FAST void Put(bfloat16* __restrict tile, int p, const bfloat16* __restrict v) {
  tile += ((p >> 10) << 10) + ((p & 64) << 3) + ((p >> 4) & 56);
#pragma clang loop min_iteration_count(8)
  for (int i = 0; i < 8; ++i, tile += 64, v += 8)
    aie::store_v(tile, aie::load_v<8>(v));
}
// The chunk to linear elements p on.
SMALL void PutChunk(bfloat16* tile, int p) {
  for (int i = 0; i < kChunk; i += 64)
    Put(tile, p + i, chunk + i);
}

// chunk: 16 rows x 64 columns in bfp16, as the products read it: its blocks
// [8 blocks of columns][2 halves of the rows][8][8], from 8 x 8 blocks
// `column` and `half` elements apart.
FAST void Pack(const bfloat16* __restrict v, int column, int half) {
  Out out(reinterpret_cast<bfp16ebs8*>(chunk));
#pragma clang loop min_iteration_count(8)
  for (int i = 0; i < 8; ++i, v += column) {
    out.push(ToBlock(Wide(aie::load_v<64>(v))));
    out.push(ToBlock(Wide(aie::load_v<64>(v + half))));
  }
}
// The same from 16 rows of 64; or each block transposed.
FAST void PackRows(const bfloat16* __restrict rows, bool transpose) {
  alignas(64) bfloat16 blocks[1024];
  for (int i = 0; i < 8; ++i) {  // [4 times 4 rows][2 halves of the columns]
    const bfloat16* __restrict v = rows + (i >> 1) * 256 + (i & 1) * 32;
    const auto [ac0, ac1] = aie::interleave_zip(aie::load_v<32>(v), aie::load_v<32>(v + 128), 8);
    const auto [bd0, bd1] = aie::interleave_zip(aie::load_v<32>(v + 64), aie::load_v<32>(v + 192), 8);
    const auto [b0, b1] = aie::interleave_zip(ac0, bd0, 8);
    const auto [b2, b3] = aie::interleave_zip(ac1, bd1, 8);
    bfloat16* __restrict out = blocks + (i >> 2) * 512 + (i & 1) * 256 + (i & 2) * 16;
    aie::store_v(out, b0);
    aie::store_v(out + 64, b1);
    aie::store_v(out + 128, b2);
    aie::store_v(out + 192, b3);
  }
  if (transpose)
    for (int i = 0; i < 1024; i += 64)
      aie::store_v(blocks + i, aie::transpose(aie::load_v<64>(blocks + i), 8, 8));
  Pack(blocks, 64, 512);
}

// 1 / sqrt(squares + eps), as a sum of two bf16.
struct Factor {
  Bf hi, lo;
};
inline __attribute__((always_inline)) Factor InvRms(Acc squares, float mean) {
  const Acc v = Every(aie::invsqrt(aie::reduce_add(squares.template to_vector<float>()) * mean + kEps));
  const Bf hi = ToBf(v);
  return {hi, ToBf(aie::sub(v, Wide(hi)))};
}
inline __attribute__((always_inline)) Bf Times(Bf x, const Factor& f) {
  return ToBf(aie::mac(aie::mul(x, f.lo), x, f.hi));
}

// ---- Residual and RMS norm.

// 64 columns of a residual and its block's output.
inline __attribute__((always_inline)) Bf Sum(const bfloat16* x) {
  return ToBf(aie::add(Wide(aie::load_v<64>(x)), Wide(aie::load_v<64>(x + kH))));
}
// Half the columns of a row's RMS norm, the half that `x` is at and not `other`.
// `out`: [16 blocks of 64 columns][16 rows][64], here one row of it.
FAST void NormRow(const bfloat16* __restrict x, const bfloat16* __restrict other, bfloat16* __restrict out) {
  Acc squares = aie::zeros<accfloat, 64>(), more = aie::zeros<accfloat, 64>();
  bfloat16* __restrict o = out;
#pragma clang loop min_iteration_count(16)
  for (int i = 0; i < 16; ++i, x += 64, other += 64, o += 1024) {
    const Bf v = Sum(x), w = Sum(other);
    aie::store_v(o, v);
    squares = aie::mac(squares, v, v);
    more = aie::mac(more, w, w);
  }
  const Factor scale = InvRms(aie::add(squares, more), 1.0f / kH);
#pragma clang loop min_iteration_count(16)
  for (int i = 0; i < 16; ++i, out += 1024)
    aie::store_v(out, Times(aie::load_v<64>(out), scale));
}
// Its next 64 columns to linear elements p on.
FAST void PutResidual(const bfloat16* __restrict x, bfloat16* __restrict tile, int p) {
  alignas(64) bfloat16 line[64];
  aie::store_v(line, Sum(x));
  Put(tile, p, line);
}

// out: a head's RMS norm times w, rotated by its position: rope [cos | sin];
// its halves 1024 elements apart.
FAST void NormRotate(const bfloat16* __restrict x, const bfloat16* __restrict w, const bfloat16* __restrict rope,
                     bfloat16* __restrict out) {
  const Bf x0 = aie::load_v<64>(x), x1 = aie::load_v<64>(x + 64);
  const Factor scale = InvRms(aie::mac(aie::mul(x0, x0), x1, x1), 1.0f / kD);
  const Bf a = ToBf(aie::mul(Times(x0, scale), aie::load_v<64>(w)));
  const Bf b = ToBf(aie::mul(Times(x1, scale), aie::load_v<64>(w + 64)));
  const Bf c = aie::load_v<64>(rope), s = aie::load_v<64>(rope + 64);
  aie::store_v(out, ToBf(aie::msc(aie::mul(a, c), b, s)));
  aie::store_v(out + 1024, ToBf(aie::mac(aie::mul(b, c), a, s)));
}

// A core without rows left skips the weights of a C object.
SMALL void Idle(int32_t* cnt) {
  if (cnt[0] > 0 && busy-- == 0)
    cnt[6] = 1, cnt[7] = 0;
}

// ---- Attention. The C object holds, in bf16 elements: the sums Y in f32
// [4 groups of 8 queries][16 blocks of 8 columns, then the sums of the weights]
// [8][8], the queries [2 pairs of groups] in chunks, per group the offset of
// the scores (over its row's eight lanes), the scores of 16 keys [2 pairs][2
// groups][2 halves][8][8], both with 6 bits for the fraction, and the weights
// of twice 16 keys in bfp16 [4 groups][2 halves][8][8]. The output takes the
// last quarter.
constexpr int kQ = 8704, kTop = 11008, kScores = 11264, kWeights = 11776, kOut = 12288;
constexpr int kKeys = 288;      // elements of the weights of 16 keys

struct Lanes {  // of an 8 x 8 block: column - row
  alignas(64) int16 v[64];
  constexpr Lanes() : v() {
    for (int l = 0; l < 64; ++l) v[l] = (l & 7) - (l >> 3);
  }
};
alignas(64) constexpr Lanes kLanes{};

// The scores of 32 queries for 16 keys.
FAST void Scores(const bfloat16* __restrict queries, const bfloat16* __restrict keys, int16* __restrict scores) {
  for (int pair = 0; pair < 2; ++pair) {
    InA q(reinterpret_cast<const bfp16ebs8*>(queries + pair * 2 * kChunk));
    InB k(reinterpret_cast<const bfp16ebs8*>(keys));
    Mm s00, s01, s10, s11;
#pragma clang loop min_iteration_count(16)
    for (int d = 0; d < 16; ++d) {
      const Block q0 = q.pop(), q1 = q.pop(), k0 = k.pop(), k1 = k.pop();
      s00.mac(q0, aie::op_transpose(k0));
      s01.mac(q0, aie::op_transpose(k1));
      s10.mac(q1, aie::op_transpose(k0));
      s11.mac(q1, aie::op_transpose(k1));
    }
    const auto store = [&](int i, const Mm& sum) __attribute__((always_inline)) {
      aie::store_v(scores + 64 * i, ToFixed<6>(aie::add(sum.to_accum(), Every(Magic<6>()))));
    };
    store(0, s00), store(1, s01), store(2, s10), store(3, s11);
    scores += 256;
  }
}

// No weight for keys after the query: the 16 keys begin `ahead` positions
// after the 32 queries.
SMALL void Mask(int16* scores, int ahead) {
  for (int i = 0; i < 8; ++i, scores += 64)  // [4 groups of queries][2 halves of the keys]
    aie::store_v(scores, aie::select(aie::load_v<64>(scores), Every(-32768),
                                     aie::gt(aie::load_v<64>(kLanes.v), Every(((i >> 1) - (i & 1)) * 8 - ahead))));
}

// The largest score of each query for its sequence's first 16 keys, which every
// query sees some of, or what Weigh can take: larger scores to come only take the weights
// above 1.
SMALL void Tops(const int16* scores, int16* top) {
  alignas(64) int16 v[64];
  for (int i = 0; i < 32; ++i) {
    if ((i & 7) == 0) {
      aie::store_v(v, aie::max(aie::load_v<64>(scores), aie::load_v<64>(scores + 64)));
      scores += 128;
    }
    const int16 most = aie::reduce_max(aie::load_v<8>(v + 8 * (i & 7)));
    aie::store_v(top + 8 * i, aie::broadcast<int16, 8>(std::min<int16>(std::max<int16>(most, -384 << 6), 400 << 6)));
  }
}

// The weights 2^(scores - top), all times 3: 0 below 2^-126.
FAST void Weigh(const int16* __restrict scores, const int16* __restrict top, bfloat16* weights) {
  Out out(reinterpret_cast<bfp16ebs8*>(weights));
#pragma clang loop min_iteration_count(8)
  for (int i = 0; i < 8; ++i, scores += 64) {
    const Fixed base = aie::load_v<64>(top + (i >> 1) * 64);
    const Fixed s = aie::min(aie::load_v<64>(scores), aie::add(base, Every(100 << 6)));
    const Fixed e = aie::sub(aie::max(s, aie::sub(base, Every(127 << 6))), base);
    out.push(ToBlock(Wide(Exp2(aie::add(e, e)))));
  }
}

// Y += weights * values of twice 16 positions, kKeys and 4 * kChunk apart.
FAST void AddValues(const bfloat16* __restrict weights, const bfloat16* __restrict values, float* __restrict y) {
  InA wa(reinterpret_cast<const bfp16ebs8*>(weights)), wb(reinterpret_cast<const bfp16ebs8*>(weights + kKeys));
  const Block ones = ToBlock(Wide(Splat(1.0f)));
#pragma clang loop min_iteration_count(4)
  for (int g = 0; g < 4; ++g) {
    const Block p0 = wa.pop(), p1 = wa.pop(), p2 = wb.pop(), p3 = wb.pop();
    InB va(reinterpret_cast<const bfp16ebs8*>(values)), vb(reinterpret_cast<const bfp16ebs8*>(values + 4 * kChunk));
#pragma clang loop min_iteration_count(8)
    for (int d = 0; d < 8; ++d, y += 128) {  // two blocks of columns at a time
      const Block a0 = va.pop(), a1 = va.pop(), b0 = vb.pop(), b1 = vb.pop();
      Mm first(aie::load_v<64>(y)), second(aie::load_v<64>(y + 64));
      first.mac(p0, aie::op_transpose(a0));
      second.mac(p0, aie::op_transpose(va.pop()));
      first.mac(p1, aie::op_transpose(a1));
      second.mac(p1, aie::op_transpose(va.pop()));
      first.mac(p2, aie::op_transpose(b0));
      second.mac(p2, aie::op_transpose(vb.pop()));
      first.mac(p3, aie::op_transpose(b1));
      second.mac(p3, aie::op_transpose(vb.pop()));
      aie::store_v(y, first.template to_vector<float>());
      aie::store_v(y + 64, second.template to_vector<float>());
    }
    Mm sum(aie::load_v<64>(y));
    sum.mac(p0, aie::op_transpose(ones));
    sum.mac(p1, aie::op_transpose(ones));
    sum.mac(p2, aie::op_transpose(ones));
    sum.mac(p3, aie::op_transpose(ones));
    aie::store_v(y, sum.template to_vector<float>());
    y += 64;
  }
}

// Y over the sums of its weights, to bf16 in place [4 groups][16 blocks][8][8].
FAST void Divide(bfloat16* tile) {
  alignas(64) bfloat16 inverse[64];
  const float* y = reinterpret_cast<const float*>(tile);
  bfloat16* out = tile;
  for (int g = 0; g < 4; ++g) {
    for (int r = 0; r < 8; ++r)
      aie::store_v(inverse + 8 * r, aie::broadcast<bfloat16, 8>(bfloat16(::inv(y[1024 + 8 * r]))));
#pragma clang loop min_iteration_count(16)
    for (int d = 0; d < 16; ++d, y += 64, out += 64)
      aie::store_v(out, ToBf(aie::mul(ToBf(Wide(y)), aie::load_v<64>(inverse))));
    y += 64;
  }
}

// ---- SwiGLU of 8 rows [16 blocks of columns][8][8]: the first 8 blocks are the
// gate g, the others the same channels' up projection u. SiLU(g) = max(g, 0) -
// |g| 2^p(|g|), p a polynomial for -log2(1 + e^t), here less log2(3).
FAST void SwiGlu(bfloat16* __restrict c) {
  alignas(64) int16 power[8 * 64];
#pragma clang loop min_iteration_count(8)
  for (int i = 0; i < 8; ++i) {
    const Bf t = aie::min(aie::abs(aie::load_v<64>(c + i * 64)), Splat(12.0f));
    Bf p = ToBf(aie::mac(Wide(Splat(0.02807427f)), t, Splat(-0.00137774f)));
    p = ToBf(aie::mac(Wide(Splat(-0.21290055f)), t, p));
    p = ToBf(aie::mac(Wide(Splat(-0.70962541f)), t, p));
    aie::store_v(power + i * 64, ToFixed<7>(aie::mac(Every(Magic<7>() - 2.5844588f), t, p)));
  }
#pragma clang loop min_iteration_count(8)
  for (int i = 0; i < 8; ++i) {
    const Bf g = aie::load_v<64>(c + i * 64);
    const Bf s = ToBf(aie::msc(Wide(aie::max(g, aie::zeros<bfloat16, 64>())), aie::abs(g),
                               Exp2(aie::load_v<64>(power + i * 64))));
    aie::store_v(c + i * 64, ToBf(aie::mul(s, aie::load_v<64>(c + i * 64 + 512))));
  }
}

}  // namespace

#pragma clang attribute push(__attribute__((minsize)), apply_to = function)
extern "C" {

// PREFILL_PLAN lists one code per phase, first the initial one, then a
// layer's: kind | activate << 3 | tiles << 5 | k steps << 12, with kind 0 a
// matrix product, 1 the norm, 2 the queries, keys and values, 3 the attention.
// cnt: [C objects of a product, its k steps, C objects of a norm, 1 for the
// queries, keys and values, their C objects, rounds of attention, B objects of
// a k step: before this core's, this core's, after; K/V objects of a round].
void prefill_next(int32_t* __restrict cnt, int32_t part) {
  aie::set_rounding(aie::rounding_mode::conv_even);  // the default is floor
  aie::set_saturation(aie::saturation_mode::saturate);  // for Exp2
  static const int32_t kPlan[] = {PREFILL_PLAN};
  constexpr int kLayer = sizeof(kPlan) / sizeof(kPlan[0]) - 1;
  const int32_t code = kPlan[phase_at == 0 ? 0 : 1 + (phase_at - 1) % kLayer];
  phase_at = phase_at + 1 == PREFILL_PHASES ? 0 : phase_at + 1;  // the core loops over dispatches
  const int kind = code & 7;
  activate = (code >> 3) & 1;
  attn_part = part, attn_round = -1;
  cnt[0] = kind == 0 ? (code >> 5) & 127 : 0;
  cnt[1] = (code >> 12) & 255;
  cnt[2] = kind == 1 ? PREFILL_ROWS / 128 : 0;
  cnt[3] = kind == 2;
  cnt[4] = kind == 2 ? PREFILL_ROWS / 128 : 0;
  cnt[5] = kind == 3 ? PREFILL_ROWS / 64 : 0;
  // A k step streams `tiles` column tiles: all this core's when 0, else core
  // row r takes tile r (of two, pairs of core rows take one each).
  const int tiles = (code >> 20) & 7, mine = code >> 23 ? part & 1 : part;
  cnt[6] = tiles == 0 ? 0 : mine < tiles ? mine : tiles;
  cnt[7] = tiles == 0 || mine < tiles;
  cnt[8] = tiles == 0 || mine >= tiles ? 0 : tiles - 1 - mine;
  // From which C object of the phase on this core idles: of 128 rows a core
  // row, the last sweep may have fewer than four.
  constexpr int kSweeps = (PREFILL_ROWS + 511) / 512, kLast = (PREFILL_ROWS + 127) / 128 % 4;
  busy = kLast != 0 && tiles == 0 && part >= kLast ? cnt[0] / kSweeps * (kSweeps - 1) : cnt[0];
  Idle(cnt);
}

// Columns 0..63 of the C tile are the gate, 64..127 the same channels' up
// projection: leaves SiLU(gate) * up, as chunks, at the start of the object.
void prefill_epilogue(int32_t* __restrict cnt, bfloat16* __restrict tile) {
  Idle(cnt);
  if (!activate) return;
  for (int j = 0; j < 8; ++j) {
    bfloat16* const c = tile + j * 2048;
    SwiGlu(c);
    SwiGlu(c + 1024);
    Pack(c, 64, 1024);
    PutChunk(tile, j * kChunk);  // no further than the rows read
  }
}

// row: [x | o], and x1 = x + o. For 16 rows cores 2 and 3 write their half of
// x1 into a C object, cores 0 and 1 theirs of its RMS norm as 16 chunks.
void prefill_norm_row(const bfloat16* __restrict row, bfloat16* __restrict tile, int32_t part) {
  const int slot = row_slot;
  row_slot = (slot + 1) & 15;
  const bfloat16* x = row + (part & 1) * 1024;
  if (part >= 2) {
    for (int i = 0; i < 1024; i += 64)
      PutResidual(x + i, tile, slot * 1024 + i);
    return;
  }
  NormRow(x, row + (part ^ 1) * 1024, tile + slot * 64);
  if (slot == 15)
    for (int i = 0; i < 16 * 1024; i += 1024) {
      PackRows(tile + i, false);
      PutChunk(tile, i);
    }
}

// The layer's q and k norm weights, the first object of a qkv phase, and after
// them where the sequences start.
void prefill_qk_norm(const bfloat16* __restrict w) {
  const int16* const starts = reinterpret_cast<const int16*>(w + 2 * kD);
  for (int i = 0; i < PREFILL_ROWS / 32; ++i) sequence_start[i] = starts[i];
  for (int i = 0; i < 2 * kD; i += 64)
    aie::store_v(qk_norm + i, aie::load_v<64>(w + i));
}

// row: [q 2048 | k 1024 | v 1024 | cos 64 | sin 64]. Core `part` has query
// heads 4 part + j and K/V heads 2 part + j. For 16 rows it writes a piece of
// 16 chunks (see plan.py).
void prefill_qkv_row(const bfloat16* __restrict row, bfloat16* __restrict tile, int32_t part) {
  const int slot = row_slot;
  row_slot = (slot + 1) & 15;
  bfloat16* out = tile + slot * 64;  // [q 4 heads, k 2, v 2][2 halves of the columns][16 rows][64]
  for (int j = 0; j < 8; ++j, out += 2048) {
    const bfloat16* x = j < 4 ? row + (4 * part + j) * kD : row + (j < 6 ? kH : kH + 1024) + (2 * part + (j & 1)) * kD;
    if (j < 6) {
      NormRotate(x, j < 4 ? qk_norm : qk_norm + kD, row + 4096, out);
    } else {
      aie::store_v(out, aie::load_v<64>(x));
      aie::store_v(out + 1024, aie::load_v<64>(x + 64));
    }
  }
  if (slot != 15) return;
  // From where a chunk goes, no chunk is still to be read: k and v change
  // places last.
  for (int i = 0; i < 16; ++i) {
    PackRows(tile + i * 1024, i >= 12);
    const int j = i - 8;  // [k, v][2 heads][2 halves] to [2 heads][k, v][2 halves]
    PutChunk(tile, (i < 8 ? i : 8 + (j >> 1 & 1) * 4 + (j >> 2) * 2 + (j & 1)) * kChunk);
  }
}

// A round: column c takes K/V head c for 64 queries, core `part` 32 of them of
// one of its two query heads. It gets the queries [2 objects][2 pieces][2
// heads][2 chunks], then the keys and values up to the queries' last, 32
// positions an object: [2 pieces][keys, values][2 chunks]. Those before the
// queries' sequence pass by.
void prefill_attn_round(int32_t* __restrict cnt, bfloat16* __restrict tile) {
  ++attn_round;
  attn_object = 0;
  cnt[9] = 2 * attn_round + 2;
  attn_b = 2 * attn_round + (attn_part >> 1);
  for (int i = 0; i < kQ; i += 64)
    aie::store_v(tile + i, aie::zeros<bfloat16, 64>());
}

void prefill_attn_q(const bfloat16* __restrict object, bfloat16* __restrict tile) {
  const int at = attn_object++;
  if (at == attn_part >> 1)
    for (int i = 0; i < 4 * kChunk; i += 64)
      aie::store_v(tile + kQ + i, aie::load_v<64>(object + (attn_part & 1) * 2 * kChunk + i + (i / (2 * kChunk)) * 2 * kChunk));
  if (at == 1) attn_object = 0;
}

void prefill_attn_kv(const bfloat16* __restrict kv, bfloat16* __restrict tile) {
  const int kb = attn_object++;
  const int first = sequence_start[attn_b];
  if (kb < first || kb > attn_b) return;
  int16* const scores = reinterpret_cast<int16*>(tile + kScores);
  int16* const top = reinterpret_cast<int16*>(tile + kTop);
  for (int i = 0; i < 2; ++i) {
    Scores(tile + kQ, kv + i * 4 * kChunk, scores);
    if (kb == attn_b) Mask(scores, 16 * i);
    if (kb == first && i == 0) Tops(scores, top);
    Weigh(scores, top, tile + kWeights + i * kKeys);
  }
  AddValues(tile + kWeights, kv + 2 * kChunk, reinterpret_cast<float*>(tile));
}

// The output, Y over the sum of its weights, as chunks.
void prefill_attn_out(bfloat16* __restrict tile) {
  Divide(tile);
  for (int i = 0; i < 4; ++i) {  // [2 x 16 rows][2 x 64 columns]
    Pack(tile + (i >> 1) * 2048 + (i & 1) * 512, 64, 1024);
    PutChunk(tile, kOut + i * 1024);
  }
}

}  // extern "C"
#pragma clang attribute pop
