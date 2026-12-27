// Kernels of the Qwen3-ASR audio encoder (qwen3aud.py): the matrix product of mlir-aie,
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
constexpr int kH = 1024;
constexpr float kEps = 1e-5f;
constexpr int kBlock = 36;      // elements of an 8 x 8 block in bfp16
constexpr int kChunk = 576;     // of 16 rows x 64 columns

int phase_at, activate, biased, steps, busy;
int slot, part;  // of the rows of a C object; this core's row
int attn_at;     // of the keys and values, positions
// Of a product: the column tiles that its weights alternate between, the one of
// this core (3 of 3: none, but the activations come), the quarters of the rows
// that it takes, and the next object's column tile and K step.
int tiles, mine, quarter, quarters, tile_at, step_at;
// The plan: a code per phase, then the rows of the variant and the used ones.
int32_t plan[16];
constexpr int kLayerPhases = 8, kLast = 1 + 24 * kLayerPhases;
// The weights of a norm; or the biases of the core's queries, keys and values
// [3][4 heads][64], or of a tile's 128 columns, each block's 8 repeated.
alignas(64) bfloat16 vectors[1024];
alignas(64) bfloat16 chunks[2][kChunk];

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
SMALL void PutChunk(bfloat16* tile, int p, const bfloat16* chunk = chunks[0]) {
  for (int i = 0; i < kChunk; i += 64)
    Put(tile, p + i, chunk + i);
}

// A chunk of 16 rows x 64 columns in bfp16, as the products read it: its
// blocks [8 blocks of columns][2 halves of the rows][8][8], from 8 x 8 blocks
// `column` and `half` elements apart.
FAST void Pack(const bfloat16* __restrict v, int column, int half, bfloat16* chunk) {
  Out out(reinterpret_cast<bfp16ebs8*>(chunk));
#pragma clang loop min_iteration_count(8)
  for (int i = 0; i < 8; ++i, v += column) {
    out.push(ToBlock(Wide(aie::load_v<64>(v))));
    out.push(ToBlock(Wide(aie::load_v<64>(v + half))));
  }
}
// The same from 16 rows of 64; or each block transposed.
FAST void PackRows(const bfloat16* __restrict rows, bfloat16* chunk, bool transpose) {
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
  Pack(blocks, 64, 512, chunk);
}

// ---- Residual and layer norm.

// 64 columns of a residual and its block's output.
inline __attribute__((always_inline)) Bf Sum(const bfloat16* x) {
  return ToBf(aie::add(Wide(aie::load_v<64>(x)), Wide(aie::load_v<64>(x + kH))));
}
// Layer norm but for its biases. `out`:
// [16 blocks of 64 columns][16 rows][64], here one row of it.
FAST void NormRow(const bfloat16* __restrict x, bfloat16* __restrict out) {
  Acc total = aie::zeros<accfloat, 64>(), squares = aie::zeros<accfloat, 64>();
  const bfloat16* __restrict w = vectors;
  bfloat16* __restrict o = out;
#pragma clang loop min_iteration_count(16)
  for (int i = 0; i < kH; i += 64, x += 64, o += 1024) {
    const Bf v = Sum(x);
    aie::store_v(o, v);
    total = aie::add(total, Wide(v));
    squares = aie::mac(squares, v, v);
  }
  const float mean = aie::reduce_add(total.template to_vector<float>()) * (1.0f / kH);
  const float var = aie::reduce_add(squares.template to_vector<float>()) * (1.0f / kH) - mean * mean;
  Acc inverse, center;
  inverse.from_vector(aie::broadcast<float, 64>(aie::invsqrt(var + kEps)));
  center.from_vector(aie::broadcast<float, 64>(mean));
  // As a sum of two bf16.
  const Bf hi = ToBf(inverse), lo = ToBf(aie::sub(inverse, Wide(hi)));
#pragma clang loop min_iteration_count(16)
  for (int i = 0; i < 16; ++i, out += 1024, w += 64) {
    const Bf v = ToBf(aie::mul(ToBf(aie::sub(Wide(aie::load_v<64>(out)), center)), aie::load_v<64>(w)));
    aie::store_v(out, ToBf(aie::mac(aie::mul(v, lo), v, hi)));
  }
}
// Its next 64 columns to linear elements p on.
FAST void PutResidual(const bfloat16* __restrict x, bfloat16* __restrict tile, int p) {
  alignas(64) bfloat16 line[64];
  aie::store_v(line, Sum(x));
  Put(tile, p, line);
}

// ---- Attention. The C object holds, in bf16 elements: the sums Y in f32
// [8 groups of 8 queries][8 blocks of 8 columns, then the sums of the weights]
// [8][8], the queries [4 pairs of groups] in chunks, per group the offset of
// the scores (over its row's eight lanes), the scores of 16 keys [4 pairs][2
// groups][2 halves][8][8], both with 6 bits for the fraction, and the weights of twice 16 keys in bfp16 [8
// groups][2 halves][8][8]. The output takes the last quarter.
constexpr int kQ = 9216, kTop = 11520, kScores = 12032, kWeights = 13056, kOut = 12288;
constexpr int kGroupY = 576;    // floats of a group of queries

struct Lanes {  // the column of an 8 x 8 block
  alignas(64) int16 v[64];
  constexpr Lanes() : v() {
    for (int l = 0; l < 64; ++l) v[l] = l & 7;
  }
};
alignas(64) constexpr Lanes kLanes{};

// The scores of 64 queries for 16 keys.
FAST void Scores(const bfloat16* __restrict queries, const bfloat16* __restrict keys, int16* __restrict scores) {
  for (int pair = 0; pair < 4; ++pair) {
    InA q(reinterpret_cast<const bfp16ebs8*>(queries + pair * kChunk));
    InB k(reinterpret_cast<const bfp16ebs8*>(keys));
    Mm s00, s01, s10, s11;
#pragma clang loop min_iteration_count(8)
    for (int d = 0; d < 8; ++d) {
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

// The largest score of each query for the first 16 keys, or what Weigh can take
// 127 from: larger scores to come only take the weights above 1.
SMALL void Tops(const int16* scores, int16* top) {
  alignas(64) int16 v[64];
  for (int i = 0; i < 64; ++i) {
    if ((i & 7) == 0) {
      aie::store_v(v, aie::max(aie::load_v<64>(scores), aie::load_v<64>(scores + 64)));
      scores += 128;
    }
    aie::store_v(top + 8 * i, aie::broadcast<int16, 8>(std::max<int16>(aie::reduce_max(aie::load_v<8>(v + 8 * (i & 7))), -384 << 6)));
  }
}

// No weight for the keys from the `used`th of the 16 on.
SMALL void Mask(int16* scores, int used) {
  for (int i = 0; i < 16; ++i, scores += 64)
    aie::store_v(scores, aie::select(aie::load_v<64>(scores), Every(-32768),
                                     aie::ge(aie::load_v<64>(kLanes.v), Every(used - 8 * (i & 1)))));
}

// The weights 2^(scores - top), all times 3: 0 below 2^-126.
FAST void Weigh(const int16* __restrict scores, const int16* __restrict top, bfloat16* weights) {
  Out out(reinterpret_cast<bfp16ebs8*>(weights));
#pragma clang loop min_iteration_count(16)
  for (int i = 0; i < 16; ++i, scores += 64) {
    const Fixed base = aie::load_v<64>(top + (i >> 1) * 64);
    const Fixed e = aie::sub(aie::max(aie::load_v<64>(scores), aie::sub(base, Every(127 << 6))), base);
    out.push(ToBlock(Wide(Exp2(aie::add(e, e)))));
  }
}

// Y += weights * values of twice 16 positions, kChunk and 4 * kChunk apart.
FAST void AddValues(const bfloat16* __restrict weights, const bfloat16* __restrict values, float* __restrict y) {
  InA wa(reinterpret_cast<const bfp16ebs8*>(weights)), wb(reinterpret_cast<const bfp16ebs8*>(weights + kChunk));
  const Block ones = ToBlock(Wide(Splat(1.0f)));
#pragma clang loop min_iteration_count(8)
  for (int g = 0; g < 8; ++g) {
    const Block p0 = wa.pop(), p1 = wa.pop(), p2 = wb.pop(), p3 = wb.pop();
    InB va(reinterpret_cast<const bfp16ebs8*>(values)), vb(reinterpret_cast<const bfp16ebs8*>(values + 4 * kChunk));
#pragma clang loop min_iteration_count(4)
    for (int d = 0; d < 4; ++d, y += 128) {  // two blocks of columns at a time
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

// Y over the sums of its weights, to bf16 in place [8 groups][8 blocks][8][8].
FAST void Divide(bfloat16* tile) {
  alignas(64) bfloat16 inverse[64];
  const float* y = reinterpret_cast<const float*>(tile);
  bfloat16* out = tile;
  for (int g = 0; g < 8; ++g) {
    for (int r = 0; r < 8; ++r)
      aie::store_v(inverse + 8 * r, aie::broadcast<bfloat16, 8>(bfloat16(::inv(y[512 + 8 * r]))));
#pragma clang loop min_iteration_count(8)
    for (int d = 0; d < 8; ++d, y += 64, out += 64)
      aie::store_v(out, ToBf(aie::mul(ToBf(Wide(y)), aie::load_v<64>(inverse))));
    y += 64;
  }
}

// GELU(tile + bias) of 8 rows [16 blocks of columns][8][8]: max(x, 0) -
// |x| 2^p(|x|), p a polynomial for log2(erfc(t / sqrt(2)) / 2), here less log2(3).
FAST void Gelu(bfloat16* __restrict c) {
  alignas(64) int16 power[16 * 64];
#pragma clang loop min_iteration_count(16)
  for (int i = 0; i < 16; ++i) {
    const Bf x = ToBf(aie::add(Wide(aie::load_v<64>(c + i * 64)), Wide(aie::load_v<64>(vectors + i * 64))));
    const Bf t = aie::min(aie::abs(x), Splat(11.0f));
    Bf p = ToBf(aie::mac(Wide(Splat(-0.49882324f)), t, Splat(-0.02488479f)));
    p = ToBf(aie::mac(Wide(Splat(-1.12924254f)), t, p));
    aie::store_v(c + i * 64, x);
    aie::store_v(power + i * 64, ToFixed<7>(aie::mac(Every(Magic<7>() - 2.58849522f), t, p)));
  }
#pragma clang loop min_iteration_count(16)
  for (int i = 0; i < 16; ++i) {
    const Bf x = aie::load_v<64>(c + i * 64), t = aie::abs(x);
    aie::store_v(c + i * 64, ToBf(aie::msc(Wide(aie::max(x, aie::zeros<bfloat16, 64>())), t,
                                           Exp2(aie::load_v<64>(power + i * 64)))));
  }
}

}  // namespace

#pragma clang attribute push(__attribute__((minsize)), apply_to = function)
extern "C" {

// The first object of a dispatch: its plan.
void aud_plan(const bfloat16* __restrict object, int32_t row) {
  aie::set_rounding(aie::rounding_mode::conv_even);  // the default is floor
  aie::set_saturation(aie::saturation_mode::saturate);  // for Exp2
  for (int i = 0; i < 16; ++i)
    plan[i] = reinterpret_cast<const int32_t*>(object)[i];
  phase_at = 0, part = row;
}

// A code: kind | activate << 3 | vectors << 4 | column tiles of a sweep
// << 5 | k steps << 12 | tiles a k step << 20 | who takes what (see plan.py),
// with kind 0 a matrix product, 1 the norm, 2 the queries, keys and values, 3
// the attention.
// cnt: [C objects of a product, B objects of each, C objects of a norm, 1 for
// vectors first, C objects of the queries, keys and values, rounds of attention,
// K/V objects of a round; of a B object the A objects to multiply, those to
// skip before and after].
void aud_next(int32_t* __restrict cnt) {
  const int at = phase_at++;
  const int32_t code = plan[at == 0 ? 0 : at >= kLast ? at - kLast + 1 + kLayerPhases : 1 + ((at - 1) & (kLayerPhases - 1))];
  const int kind = code & 7, rows = plan[14], sweep = (code >> 5) & 127, share = (code >> 20) & 7;
  slot = tile_at = step_at = 0;
  activate = (code >> 3) & 1;
  steps = (code >> 12) & 255;
  // A k step streams `share` column tiles, or all this core's.
  tiles = share == 0 ? 1 : share;
  mine = part & (code >> 23) & 3;
  quarters = 4 >> ((code >> 27) & 3);
  quarter = ((part >> ((code >> 25) & 3)) * quarters) & 3;
  cnt[0] = kind != 0 ? 0 : share == 0 ? sweep * ((rows + 511) >> 9) : sweep;
  biased = kind == 0 && (code >> 4) & 1;
  cnt[1] = (steps + biased) * tiles;
  cnt[2] = kind == 1 ? (rows + 255) >> 8 : 0;
  cnt[3] = kind == 1 || kind == 2;
  cnt[4] = kind == 2 ? rows >> 7 : 0;
  cnt[5] = kind == 3 ? rows >> 7 : 0;
  cnt[6] = rows >> 5;
  // After which C objects of the phase this core idles: of 128 rows a core
  // row, the last sweep may have fewer than four.
  const int last = (rows >> 7) & 3;
  busy = last != 0 && share == 0 && part >= last ? cnt[0] - sweep : 1 << 20;
}

// Before a B object of a product.
void aud_pick(int32_t* __restrict cnt, const bfloat16* __restrict object) {
  const int tile = tile_at, step = step_at;
  tile_at = tile + 1 == tiles ? 0 : tile + 1;
  step_at += tile_at == 0;
  const bool ours = tile == mine && busy > 0, product = step < steps;
  g_counter = 0;
  cnt[7] = ours && product ? quarters : 0;
  // A core without a tile goes with its neighbour, which needs the next
  // objects of both FIFOs.
  cnt[8] = !product ? 0 : ours ? quarter : mine >= tiles && tile == tiles - 1 ? 4 : 0;
  cnt[9] = ours && product ? 4 - quarter - quarters : 0;
  if (ours && step == steps)  // the biases of the tile's 128 columns
    for (int i = 0; i < 1024; i += 8)
      aie::store_v(vectors + i, aie::load_v<8>(object + (i >> 6) * 8));
}

// The weights of a norm, or the biases of the core's heads.
void aud_vectors(const bfloat16* __restrict object) {
  const bool heads = (plan[1 + ((phase_at - 2) & (kLayerPhases - 1))] & 7) == 2;
  for (int i = 0; i < 1024; i += 64)
    aie::store_v(vectors + i, aie::load_v<64>(heads ? object + (i & 768) * 4 + part * 256 + (i & 255) : object + i));
}

// The biases, and GELU with the result as chunks.
void aud_epilogue(bfloat16* __restrict tile) {
  step_at = 0, --busy;
  if (!biased) return;
  if (!activate) {
    for (int i = 0; i < 128 * 128; i += 64)
      aie::store_v(tile + i, ToBf(aie::add(Wide(aie::load_v<64>(tile + i)), Wide(aie::load_v<64>(vectors + (i & 1023))))));
    return;
  }
  for (int j = 0; j < 8; ++j) {
    bfloat16* const c = tile + j * 2048;
    Gelu(c);
    Gelu(c + 1024);
    // The chunks go no further than the rows read.
    Pack(c, 64, 1024, chunks[0]);
    Pack(c + 512, 64, 1024, chunks[1]);
    PutChunk(tile, j * 2 * kChunk, chunks[0]);
    PutChunk(tile, j * 2 * kChunk + kChunk, chunks[1]);
  }
}

// object: two rows [x | o], of 32; x1 = x + o. Of each 16 rows one core
// writes x1 into a C object, another its layer norm as 16 chunks.
void aud_norm(const bfloat16* __restrict object, bfloat16* __restrict tile) {
  const int at = slot;
  slot = (at + 1) & 15;
  if (at >> 3 != (part & 1)) return;
  for (int row = 2 * (at & 7);; ++row, object += 2 * kH) {
    if (part < 2)
      NormRow(object, tile + row * 64);
    else
      for (int i = 0; i < kH; i += 64)
        PutResidual(object + i, tile, row * kH + i);
    if (row & 1) break;
  }
  if (part < 2 && (at & 7) == 7)
    for (int i = 0; i < 16 * 1024; i += 1024) {
      PackRows(tile + i, chunks[0], false);
      PutChunk(tile, i);
    }
}

// 16 rows of [q | k | v], each two halves of 512 columns, and three halves
// more, nine an object: the core's piece, twelve chunks of a head's rows.
void aud_qkv(const bfloat16* __restrict object, bfloat16* __restrict tile) {
  for (int u = 0; u < 9; ++u, object += 512) {
    const int at = slot;  // row << 3 | half
    slot = at == (16 << 3 | 2) ? 0 : (at & 7) == 5 ? at + 3 : at + 1;
    const int row = at >> 3, kind = (at & 7) >> 1;
    if (row == 16 || (at & 1) != part >> 1) continue;
    for (int h = 0; h < 4; ++h) {
      const int i = kind * 4 + h;
      aie::store_v(tile + i * 1024 + row * 64,
                   ToBf(aie::add(Wide(aie::load_v<64>(object + (part & 1) * 256 + h * 64)),
                                 Wide(aie::load_v<64>(vectors + i * 64)))));
    }
  }
  if (slot != 0) return;
  for (int i = 0; i < 12; ++i) {
    PackRows(tile + i * 1024, chunks[0], i >= 8);
    PutChunk(tile, i * 1024);
  }
}

// A round: column c takes heads 2 c + 0..1 for 128 queries, core `part` 64 of
// them of head part % 2. It gets the queries [2 objects][4 pieces][2 heads], then
// all keys and values, 32 positions an object: [2 pieces][keys, values][2 heads],
// all chunks.
void aud_attn_round() { slot = 0; }

void aud_attn_q(const bfloat16* __restrict object, bfloat16* __restrict tile) {
  const int at = slot++;
  if (at == part >> 1)
    for (int i = 0; i < 4 * kChunk; i += 32)
      aie::store_v(tile + kQ + i, aie::load_v<32>(object + (part & 1) * kChunk + i + (i / kChunk) * kChunk));
  for (int i = 0; i < kQ; i += 64)
    aie::store_v(tile + i, aie::zeros<bfloat16, 64>());
  attn_at = 0;
}

void aud_attn_kv(const bfloat16* __restrict kv, bfloat16* __restrict tile) {
  kv += (part & 1) * kChunk;
  int16* const scores = reinterpret_cast<int16*>(tile + kScores);
  int16* const top = reinterpret_cast<int16*>(tile + kTop);
  if (attn_at < plan[15]) {
    for (int i = 0; i < 2; ++i) {
      const int used = plan[15] - attn_at - 16 * i;
      Scores(tile + kQ, kv + i * 4 * kChunk, scores);
      if (used < 16) Mask(scores, used);
      if (attn_at + i == 0) Tops(scores, top);
      Weigh(scores, top, tile + kWeights + i * kChunk);
    }
    AddValues(tile + kWeights, kv + 2 * kChunk, reinterpret_cast<float*>(tile));
  }
  attn_at += 32;
}

// The output, Y over the sum of its weights, as chunks.
void aud_attn_out(bfloat16* __restrict tile) {
  Divide(tile);
  for (int i = 0; i < 4; ++i) {
    Pack(tile + i * 1024, 64, 512, chunks[0]);
    PutChunk(tile, kOut + i * 1024);
  }
}

}  // extern "C"
#pragma clang attribute pop
