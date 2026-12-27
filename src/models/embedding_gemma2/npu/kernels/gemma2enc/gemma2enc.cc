// Kernels of EmbeddingGemma 2's encoder (gemma2enc.py): matrix products, after
// mlir-aie's, and the phases between them (see plan.py for the data layouts).

//===- mm_bfp_mixed.cc ------------------------------------------*- C++ -*-===//
//
// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>
#include <bit>

// Program memory is 16 KB a core: what runs rarely is compiled for size.
#define SMALL __attribute__((noinline, minsize))
#define FAST __attribute__((noinline))
#define INLINE inline __attribute__((always_inline))

namespace {

template<typename T, unsigned N, aie_dm_resource R>
using InBufStream = aie::block_vector_restrict_input_buffer_stream<T, N, R>;
template<typename T, unsigned N, aie_dm_resource R>
using OutBufStream = aie::block_vector_output_buffer_stream<T, N, R>;

using Acc = aie::accum<accfloat, 64>;
using Bf = aie::vector<bfloat16, 64>;
using Block = aie::block_vector<bfp16ebs8, 64>;
using Bank = aie_dm_resource;
using InA = InBufStream<bfp16ebs8, 64, Bank::a>;
using InB = InBufStream<bfp16ebs8, 64, Bank::b>;
using Out = OutBufStream<bfp16ebs8, 64, Bank::a>;
using Mm = aie::mmul<8, 8, 8, bfp16ebs8, bfp16ebs8>;
constexpr int kH = 512, kTile = 128 * 128;
constexpr float kEps = 1e-6f;
constexpr int kChunk = 576;  // elements of 16 rows x 64 columns in bfp16
constexpr int kHalf = 288;   // of 16 columns of 32 values

enum Kind { kProduct, kNorm, kHeads, kNothing };
enum Ends { kPlain, kGated, kScores, kContext, kOwnInputs };

// The plan: a code per phase, first the initial one, then the layer's of each
// kind; the first key of the narrow heads' for each 8 tiles of queries; and per
// 32 rows the first one of their text and the one after its last.
constexpr int kShort = 12, kLong = 19, kGroups = 256, kStarts = 8;
int32_t codes[1 + kShort + kLong + kStarts];
int32_t* const starts = codes + 1 + kShort + kLong;
int16 text[kGroups][2];
int part, column;            // this core's row and column
int layer_at, phase_at;      // phase_at: -1 for the initial one
int kind, ends, full, normed;
// Of a product: the set of columns that this core is in and its place there;
// how many A objects a K step has, for the sets by turns, and the next one; how
// many C objects follow each other in rows, and the next one; the K step that
// leaves its sums fixed, and the next one.
int set, column_at, last_turn, turn_at, row_sweeps, row_sweep, fixed_step, step_at;
int quarters;                // of a tile's 128 rows, those that have texts
int column_sweeps, sweep_at; // over columns, 1024 each, that a head's scores take; and the next
int slot;                    // the next of a C object's B objects for enc_rows
// Of the heads' rows: units of 256 columns of a row before the rotation, this
// core's first; and what comes next: the unit in the object, the row, and in
// turn_at its columns or which unit of the rotation.
int data_units, my_unit, unit_at, row_at;
const bfloat16* norm_weights;
int apart;                   // from 64 of its columns to the next
bool values;
// The weights of the norm after a block [512] and of the one before the next, or
// of the queries' and the keys' norms; or the sums of a tile's 128 rows of
// attention weights.
alignas(64) bfloat16 vectors[1024];
alignas(64) bfloat16 chunk[kChunk];

INLINE Acc Wide(Bf v) {
  Acc a;
  a.from_vector(v);
  return a;
}
INLINE Bf ToBf(Acc a) { return a.template to_vector<bfloat16>(); }
INLINE Block ToBlock(Acc a) { return a.template to_vector<bfp16ebs8>(); }
INLINE Bf Splat(float v) { return aie::broadcast<bfloat16, 64>(v); }

// Fixed: a number with 7 bits for the fraction, below 256 in size. Adding 1.5 *
// 2^16 leaves it in the low half of the float's bits.
using Fixed = aie::vector<int16, 64>;
constexpr float kMagic = float(3 << 15);
INLINE Fixed Every(int v) { return aie::broadcast<int16, 64>(int16(v)); }
INLINE Acc Every(float v) {
  Acc a;
  a.from_vector(aie::broadcast<float, 64>(v));
  return a;
}
// Of v + kMagic.
INLINE Fixed ToFixed(Acc v) {
  return aie::filter_even(v.template to_vector<float>().template cast_to<int16>());
}
// 2^e to 0.2% of it, as the processor's own is off by up to 8% (its tanh as
// well): the fraction's bits are a bf16's mantissa m, the others its exponent,
// and 2^(m - 1) is a polynomial for m from 1 to 2.
INLINE Bf Exp2(Fixed e) {
  const Fixed fraction = aie::bit_and(e, Every(0x7F));
  const Bf m = aie::add(fraction, Every(0x3F80)).template cast_to<bfloat16>();
  const Bf p = ToBf(aie::mac(Every(0.679582448f), m, ToBf(aie::mac(Wide(Splat(-0.0142761064f)), m, Splat(0.336343003f)))));
  return aie::add(p.template cast_to<int16>(), aie::sub(e, fraction)).template cast_to<bfloat16>();
}

// ---- Matrix products of 32 rows x 64 columns by 64 x 128, added to the tile's
// next 32 rows [16 blocks of rows][16 of columns][8][8] in bf16. The last step of
// the scores leaves them fixed instead: bf16 would round them by up to 1/16, 4%
// of a weight.
template<bool kFixed>
INLINE Bf StoreBlock(const Mm& sum) {
  if constexpr (kFixed)
    return ToFixed(aie::add(sum.to_accum(), Every(kMagic))).template cast_to<bfloat16>();
  else
    return sum.template to_vector<bfloat16>();
}
template<bool kFixed>
INLINE void Multiply(const bfloat16* __restrict a, const bfloat16* __restrict b, bfloat16* __restrict c) {
  using CPtr = bfloat16 __aie_dm_resource_c* __restrict;
  const bfp16ebs8* const a_base = reinterpret_cast<const bfp16ebs8*>(a);
  for (int br = 0; br < 2; ++br) {
    InB weights(reinterpret_cast<const bfp16ebs8*>(b));
    CPtr const out = (CPtr)(c + br * 2048);
    Bf c0 = aie::load_v<64>(out), c1 = aie::load_v<64>(out + 64);
    for (int blk = 0; blk < 8; ++blk) {
      CPtr to = out + blk * 128;
      CPtr next = blk < 7 ? to + 128 : to;
      Mm c00(Wide(c0)), c01(Wide(c1));
      Mm c10(Wide(aie::load_v<64>(to + 1024))), c11(Wide(aie::load_v<64>(to + 1088)));
      c0 = aie::load_v<64>(next);
      c1 = aie::load_v<64>(next + 64);
      InA activations(a_base);
      activations.seek(br * 16);
      // Steps 0 and 4 fill the streams' registers, the weights' first.
      const auto step = [&]<bool kFill>() __attribute__((always_inline)) {
        Block a0, a1, b0, b1;
        if constexpr (kFill) {
          b0 = weights.pop(), b1 = weights.pop();
          a0 = activations.pop(), a1 = activations.pop();
        } else {
          a0 = activations.pop(), a1 = activations.pop();
          b0 = weights.pop(), b1 = weights.pop();
        }
        c00.mac(a0, aie::op_transpose(b0));
        c01.mac(a0, aie::op_transpose(b1));
        c10.mac(a1, aie::op_transpose(b0));
        c11.mac(a1, aie::op_transpose(b1));
      };
      step.template operator()<true>(), step.template operator()<false>();
      step.template operator()<false>(), step.template operator()<false>();
      step.template operator()<true>(), step.template operator()<false>();
      step.template operator()<false>(), step.template operator()<false>();
      aie::store_v(to, StoreBlock<kFixed>(c00));
      aie::store_v(to + 64, StoreBlock<kFixed>(c01));
      aie::store_v(to + 1024, StoreBlock<kFixed>(c10));
      aie::store_v(to + 1088, StoreBlock<kFixed>(c11));
    }
  }
}

FAST void MatMul(const bfloat16* a, const bfloat16* b, bfloat16* c) { Multiply<false>(a, b, c); }
SMALL void MatMulFixed(const bfloat16* a, const bfloat16* b, bfloat16* c) { Multiply<true>(a, b, c); }

// ---- Layouts.

FAST void Copy(bfloat16* __restrict to, const bfloat16* __restrict v, int count) {
#pragma clang loop min_iteration_count(5)
  for (int i = 0; i < count; i += 64, to += 64, v += 64)
    aie::store_v(to, aie::load_v<64>(v));
}

// A chunk: 16 rows x 64 columns in bfp16, as the products read it: its blocks [8
// blocks of columns][2 halves of the rows][8][8], from 8 x 8 blocks 64 and
// `half` elements apart.
FAST void Pack(const bfloat16* __restrict v, int half, bfloat16* to) {
  Out out(reinterpret_cast<bfp16ebs8*>(to));
#pragma clang loop min_iteration_count(8)
  for (int i = 0; i < 8; ++i, v += 64) {
    out.push(ToBlock(Wide(aie::load_v<64>(v))));
    out.push(ToBlock(Wide(aie::load_v<64>(v + half))));
  }
}
// [2 halves of the rows][8 blocks of columns][8][8] from 16 rows of 64.
FAST void Blocks(const bfloat16* __restrict from, bfloat16* __restrict blocks) {
#pragma clang loop min_iteration_count(8)
  for (int i = 0; i < 8; ++i) {  // [4 times 4 rows][2 halves of the columns]
    const bfloat16* __restrict v = from + (i >> 1) * 256 + (i & 1) * 32;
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
}
FAST void Rows(bfloat16* __restrict tile, const bfloat16* __restrict halves) {
#pragma clang loop min_iteration_count(8)
  for (int i = 0; i < 512; i += 64, tile += 128) {
    aie::store_v(tile, aie::load_v<64>(halves + i));
    aie::store_v(tile + 64, aie::load_v<64>(halves + 512 + i));
  }
}
// 16 rows of 64 at 1024 i, for each i, to their chunk there or only their blocks;
// or [16 blocks][8 rows][8] to rows of 128, which takes the same shuffle.
enum Form { kChunks, kBlocks, kRows };
SMALL void InPlace(bfloat16* tile, Form form) {
  alignas(64) bfloat16 blocks[1024];
  for (int i = 0; i < kTile; i += 1024, tile += 1024) {
    Blocks(tile, blocks);
    if (form == kChunks)
      Pack(blocks, 512, tile);
    else if (form == kBlocks)
      Copy(tile, blocks, 1024);
    else
      Rows(tile, blocks);
  }
}
// The same of values: half chunks [4 blocks of rows][2 of columns] of 16
// columns of the 32 rows at 2048 k and 2048 k + 1024, blocks transposed, every
// 512 elements.
FAST void HalfChunk(const bfloat16* __restrict blocks, bfloat16* to) {
  Out out(reinterpret_cast<bfp16ebs8*>(to));
#pragma clang loop min_iteration_count(4)
  for (int i = 0; i < 4; ++i, blocks += 512) {
    out.push(ToBlock(Wide(aie::transpose(aie::load_v<64>(blocks), 8, 8))));
    out.push(ToBlock(Wide(aie::transpose(aie::load_v<64>(blocks + 64), 8, 8))));
  }
}

// 1 / sqrt(sum of the squares / 2^bits + eps), as a sum of two bf16.
struct Factor {
  Bf hi, lo;
};
SMALL Factor InvRms(Acc squares, int bits) {
  // The division as the exponent's, without the library's product.
  const int32_t sum = std::bit_cast<int32_t>(aie::reduce_add(squares.template to_vector<float>())) - (bits << 23);
  const Acc v = Every(aie::invsqrt(std::bit_cast<float>(sum < 0 ? 0 : sum) + kEps));
  const Bf hi = ToBf(v);
  return {hi, ToBf(aie::sub(v, Wide(hi)))};
}
INLINE Bf Times(Bf x, const Factor& f) {
  return ToBf(aie::mac(aie::mul(x, f.lo), x, f.hi));
}

// ---- Norms.

INLINE Acc Squares(const bfloat16* __restrict x, int stride, int vectors_of_64) {
  Acc squares = aie::zeros<accfloat, 64>();
#pragma clang loop min_iteration_count(4)
  for (int i = 0; i < vectors_of_64; ++i, x += stride) {
    const Bf v = aie::load_v<64>(x);
    squares = aie::mac(squares, v, v);
  }
  return squares;
}
// The columns of a row (or of a head) over their root mean square, times
// norm_weights: 64 every `apart` elements.
FAST void Norm(bfloat16* __restrict line, int vectors_of_64) {
  const bfloat16* __restrict w = norm_weights;
  const Factor f = InvRms(Squares(line, apart, vectors_of_64), vectors_of_64 == 8 ? 9 : 8);
#pragma clang loop min_iteration_count(2)
  for (int i = 0; i < vectors_of_64; i += 2, w += 128) {  // two vectors side by side
    bfloat16* const next = line + apart;
    const Bf x0 = Times(aie::load_v<64>(line), f), x1 = Times(aie::load_v<64>(next), f);
    aie::store_v(line, values ? x0 : ToBf(aie::mul(x0, aie::load_v<64>(w))));
    aie::store_v(next, values ? x1 : ToBf(aie::mul(x1, aie::load_v<64>(w + 64))));
    line = next + apart;
  }
}
// line = x + norm(o) w, 64 columns `stride` apart.
FAST void AddNormed(const bfloat16* __restrict x, bfloat16* __restrict line, int stride) {
  const Factor f = InvRms(Squares(x + kH, 64, 8), 9);
  const bfloat16* __restrict w = vectors;
#pragma clang loop min_iteration_count(8)
  for (int i = 0; i < 8; ++i, x += 64, w += 64, line += stride) {
    const Bf o = ToBf(aie::mul(aie::load_v<64>(x + kH), aie::load_v<64>(w)));
    aie::store_v(line, ToBf(aie::mac(aie::mac(Wide(aie::load_v<64>(x)), o, f.lo), o, f.hi)));
  }
}

// ---- The heads' rows.

// 128 pairs of columns, `half` elements from one half to the other, by rope
// [cos | sin].
FAST void Rotate(bfloat16* __restrict lo, int half, const bfloat16* __restrict rope) {
  for (int i = 0; i < 2; ++i, lo += 1024, rope += 64) {
    const Bf a = aie::load_v<64>(lo), b = aie::load_v<64>(lo + half);
    const Bf c = aie::load_v<64>(rope), s = aie::load_v<64>(rope + 128);
    aie::store_v(lo, ToBf(aie::msc(aie::mul(a, c), b, s)));
    aie::store_v(lo + half, ToBf(aie::mac(aie::mul(b, c), a, s)));
  }
}

// ---- What ends a product.

// GELU (its tanh form) of 512 gates, times u: max(x, 0) - |x| 2^p(|x|), p a
// polynomial for -log2(1 + e^(2 z)).
FAST void GeluTimes(bfloat16* __restrict gate, const bfloat16* __restrict u) {
  alignas(64) int16 power[512];
  const Bf c2 = Splat(-0.4051467f), c3 = Splat(-0.054614f), c1 = Splat(-1.2116251f), far = Splat(8.0f);
  const bfloat16* __restrict x = gate;
  int16* __restrict p = power;
#pragma clang loop min_iteration_count(4)
  for (int i = 0; i < 4; ++i, x += 128, p += 128) {  // two vectors side by side
    const Bf t0 = aie::min(aie::abs(aie::load_v<64>(x)), far), t1 = aie::min(aie::abs(aie::load_v<64>(x + 64)), far);
    Bf p0 = ToBf(aie::mac(Wide(c2), t0, c3)), p1 = ToBf(aie::mac(Wide(c2), t1, c3));
    p0 = ToBf(aie::mac(Wide(c1), t0, p0)), p1 = ToBf(aie::mac(Wide(c1), t1, p1));
    aie::store_v(p, ToFixed(aie::mac(Every(kMagic - 0.9836995f), t0, p0)));
    aie::store_v(p + 64, ToFixed(aie::mac(Every(kMagic - 0.9836995f), t1, p1)));
  }
  const int16* __restrict e = power;
#pragma clang loop min_iteration_count(4)
  for (int i = 0; i < 4; ++i, gate += 128, u += 128, e += 128) {
    const Bf x0 = aie::load_v<64>(gate), x1 = aie::load_v<64>(gate + 64);
    const Bf y0 = Exp2(aie::load_v<64>(e)), y1 = Exp2(aie::load_v<64>(e + 64));
    const Bf g0 = ToBf(aie::msc(Wide(aie::max(x0, aie::zeros<bfloat16, 64>())), aie::abs(x0), y0));
    const Bf g1 = ToBf(aie::msc(Wide(aie::max(x1, aie::zeros<bfloat16, 64>())), aie::abs(x1), y1));
    aie::store_v(gate, ToBf(aie::mul(g0, aie::load_v<64>(u))));
    aie::store_v(gate + 64, ToBf(aie::mul(g1, aie::load_v<64>(u + 64))));
  }
}

struct Lanes {  // of an 8 x 8 block: the column, and the column - the row
  alignas(64) int16 column[64], ahead[64];
  constexpr Lanes() : column(), ahead() {
    for (int l = 0; l < 64; ++l)
      column[l] = l & 7, ahead[l] = (l & 7) - (l >> 3);
  }
};
alignas(64) constexpr Lanes kLanes{};

// No weight for keys of other texts or, with the narrow heads, more than 512 rows
// away: of 8 queries from `q` on for the tile's 128 keys from `k` on.
SMALL void Mask(int16* block, int first, int last, int window, int ahead) {
  const Fixed at = aie::load_v<64>(kLanes.column), diagonal = aie::load_v<64>(kLanes.ahead);
  for (int i = 0; i < 128; i += 8, block += 64) {
    const auto none = aie::lt(at, Every(first - i)) | aie::ge(at, Every(last - i)) |
                      aie::gt(diagonal, Every(window - ahead - i)) | aie::lt(diagonal, Every(-window - ahead - i));
    aie::store_v(block, aie::select(aie::load_v<64>(block), Every(-126 << 7), none));
  }
}
// Their scores to weights. Two blocks at a time: with one, Peano
// 22.0.0.2026111101 computes the first 32 lanes from a register it never sets.
FAST void Weigh(bfloat16* __restrict block) {
#pragma clang loop min_iteration_count(8)
  for (int i = 0; i < 8; ++i, block += 128) {
    const Bf a = Exp2(aie::load_v<64>(reinterpret_cast<const int16*>(block)));
    const Bf b = Exp2(aie::load_v<64>(reinterpret_cast<const int16*>(block + 64)));
    aie::store_v(block, a);
    aie::store_v(block + 64, b);
  }
}

// The weights' sums of 32 rows, as the product sees them.
FAST void AddSums(const bfloat16* __restrict a, float* __restrict sums) {
  InA in(reinterpret_cast<const bfp16ebs8*>(a));
  const Block ones = ToBlock(Wide(Splat(1.0f)));
  for (int g = 0; g < 2; ++g, sums += 16) {
    Mm s0(aie::zeros<accfloat, 64>()), s1(aie::zeros<accfloat, 64>());
#pragma clang loop min_iteration_count(8)
    for (int k = 0; k < 8; ++k) {
      s0.mac(ones, aie::op_transpose(in.pop()));
      s1.mac(ones, aie::op_transpose(in.pop()));
    }
    const auto more = aie::concat(s0.template to_vector<float>().template extract<8>(0),
                                  s1.template to_vector<float>().template extract<8>(0));
    aie::accum<accfloat, 16> sum;
    sum.from_vector(aie::load_v<16>(sums));
    aie::store_v(sums, aie::add(sum, more).template to_vector<float>());
  }
}
// 8 rows of the tile over their sums.
FAST void Divide(bfloat16* __restrict block, const float* sums) {
  alignas(64) bfloat16 inverse[64];
  for (int r = 0; r < 8; ++r)
    aie::store_v(inverse + 8 * r, aie::broadcast<bfloat16, 8>(bfloat16(::inv(sums[r]))));
  const Bf by = aie::load_v<64>(inverse);
#pragma clang loop min_iteration_count(16)
  for (int i = 0; i < 16; ++i, block += 64)
    aie::store_v(block, ToBf(aie::mul(aie::load_v<64>(block), by)));
}

SMALL void Weights(bfloat16* block, int q, int k) {
  const int first = text[q >> 5][0] - k, last = text[q >> 5][1] - k, window = full ? 1 << 14 : 512, ahead = k - q;
  if (first > 0 || last < 128 || ahead + 127 > window || ahead - 7 < -window)
    Mask(reinterpret_cast<int16*>(block), first, last, window, ahead);
  Weigh(block);
}

// The transpose of the tile, in place.
FAST void Transpose(bfloat16* tile) {
  for (int r = 0; r < 16; ++r) {
    bfloat16 *row = tile + r * 1088, *line = row;
    for (int c = r; c < 16; ++c, row += 64, line += 1024) {
      const Bf x = aie::load_v<64>(row), y = aie::load_v<64>(line);
      aie::store_v(row, aie::transpose(y, 8, 8));
      aie::store_v(line, aie::transpose(x, 8, 8));
    }
  }
}

}  // namespace

#pragma clang attribute push(__attribute__((minsize)), apply_to = function)
extern "C" {

// The first object of a dispatch: its plan.
void enc_plan(const bfloat16* __restrict object, int32_t row, int32_t col, int32_t* __restrict cnt) {
  aie::set_rounding(aie::rounding_mode::conv_even);  // the default is floor
  aie::set_saturation(aie::saturation_mode::saturate);
  part = row, column = col;
  const int32_t* in = reinterpret_cast<const int32_t*>(object);
  cnt[0] = *in++;  // the phases of this dispatch
  const int32_t first_layer = *in++;
  phase_at = first_layer ? 0 : -1, layer_at = first_layer;  // within the first period
  for (int32_t& code : codes)
    code = *in++;
  for (int i = 0; i < kGroups * 2; ++i)
    text[0][i] = int16(*in++);
}

// A code (plan.py): kind | of a product what ends it << 2 | half its K steps - 1
// << 5 | the columns of a set - 1 << 18 | sets - 1 << 21 | the C objects that
// follow each other in rows - 1 << 22 | those that then do in columns - 1 << 26; of
// a norm, whether the rows for the next product are normed << 2; of heads' rows,
// the pass << 2; and C objects - 1 << 11 | the wide heads << 29 | the quarters of
// a tile's rows that have texts - 1 << 30.
// cnt: [B objects of vectors, A objects to pass on; C objects, the K steps of
// each, their A objects, the B objects after them; the B objects of the other
// head before a K step's and after it].
void enc_next(int32_t* __restrict cnt) {
  const bool wide = layer_at == 5;
  const int32_t code = phase_at < 0 ? codes[0] : codes[(wide ? 1 + kShort : 1) + phase_at];
  if (++phase_at == (wide ? kLong : kShort))
    phase_at = 0, layer_at = wide ? 0 : layer_at + 1;
  const int objects = ((code >> 11) & 127) + 1;
  kind = code & 3, full = (code >> 29) & 1, quarters = ((code >> 30) & 3) + 1;
  for (int i = 0; i < 8; ++i)
    cnt[i] = 0;
  if (kind == kNothing) return;
  turn_at = 0;
  if (kind == kProduct) {
    ends = (code >> 2) & 7;
    const int steps = ((code >> 5) & 63) * 2 + 2, width = ((code >> 18) & 7) + 1, sets = ((code >> 21) & 1) + 1;
    row_sweeps = ((code >> 22) & 15) + 1, column_sweeps = ((code >> 26) & 7) + 1, sweep_at = 0;
    set = column >= width, column_at = column - set * width;
    row_sweep = step_at = 0;
    const int turns = ends == kContext ? 1 : sets;
    last_turn = 4 * turns, fixed_step = ends == kScores ? steps - 1 : -1;
    if (set >= sets || column_at >= width) {
      cnt[1] = objects * steps * turns * quarters;  // the activations pass by
      return;
    }
    if (turns == 1) set = 0;
    cnt[2] = objects, cnt[3] = steps, cnt[4] = turns * quarters;
    cnt[5] = ends == kOwnInputs ? 16 : 0;
    if (ends == kContext && !full) cnt[6] = part >> 1, cnt[7] = 1 - cnt[6];  // two heads by turns
    return;
  }
  cnt[0] = 1, cnt[2] = objects;
  normed = (code >> 2) & 1;
  if (kind == kNorm) {
    cnt[5] = 16, norm_weights = vectors + kH, apart = 1024, values = false;
  } else {
    // [queries | keys | values | rotation], or [queries | rotation], then
    // [keys | values | rotation]; without columns, my_unit is out of reach.
    const int second = normed;
    data_units = second ? 4 : 8;
    my_unit = second ? 2 * (part - 2) : 2 * part;
    cnt[5] = second ? 11 : full ? 20 : 16;
    values = part == 3 && (second || !full);
    apart = values ? 2048 : 1024;
    norm_weights = vectors + (second || (!full && part == 2) ? kH : 0);
  }
}

// The weights of two norms (see `vectors`).
void enc_vectors(const bfloat16* __restrict object) {
  for (int i = 0; i < 1024; i += 64)
    aie::store_v(vectors + i, aie::load_v<64>(object + i));
}

// Before a C object. A core may have none of the heads' columns.
void enc_start(bfloat16* __restrict tile) {
  slot = 0, row_at = my_unit < 0 ? 32 : 0, unit_at = my_unit;
  if (kind != kProduct) return;
  for (int i = 0; i < kTile; i += 64)
    aie::store_v(tile + i, aie::zeros<bfloat16, 64>());
  for (int i = 0; i < 256; i += 64)  // the sums of the attention's weights
    aie::store_v(vectors + i, aie::zeros<bfloat16, 64>());
}

// Leaves what the next product reads as its chunks at the start of the object:
// no further than the rows read.
void enc_epilogue(bfloat16* __restrict tile) {
  if (kind != kProduct) {
    if (kind == kNorm && part >= 2) return;
    InPlace(tile, values ? kBlocks : kChunks);
    for (int k = 0; values && k < kTile; k += 2048, tile += 2048) {
      // Values have no weights: the room for them takes three half chunks.
      const auto half = [](int j) { return j < 3 ? vectors + j * 320 : chunk; };
      for (int j = 0; j < 4; ++j)
        HalfChunk(tile + j * 128, half(j));
      for (int j = 0; j < 4; ++j)
        Copy(tile + j * 512, half(j), 320);
    }
    return;
  }
  const int q = (row_sweep * 4 + part) * quarters * 32;
  const int k = column_at * 128 + sweep_at * 1024 + (full ? 0 : starts[row_sweep >> 1]);
  step_at = 0;
  if (++row_sweep == row_sweeps) {
    row_sweep = 0;
    if (++sweep_at == column_sweeps) sweep_at = 0;
  }
  if (ends == kContext) Transpose(tile);
  if (ends == kPlain) return InPlace(tile, kRows);
  const int halves = ends == kGated ? 1 : 2;
  for (int j = 0; j < quarters * 2; ++j) {
    bfloat16* const c = tile + j * 2048;
    for (int i = 0; i < 2; ++i) {
      bfloat16* const block = c + i * 1024;
      if (ends == kGated)
        GeluTimes(block, block + 512);
      else if (ends == kScores)
        Weights(block, q + (2 * j + i) * 8, k);
      else if (ends == kContext)
        Divide(block, reinterpret_cast<const float*>(vectors) + (2 * j + i) * 8);
    }
    // Both before the first goes where the second is read, beside the sums.
    bfloat16* const both[] = {chunk, vectors + 256};
    for (int i = 0; i < halves; ++i)
      Pack(c + i * 512, 1024, both[i]);
    for (int i = 0; i < halves; ++i)
      Copy(tile + (halves == 1 ? j * kChunk : (j * 2 + i) * 1024), both[i], kChunk);
  }
}

// A norm: four rows [x | o] of 64; two cores write 32 of them each as x + norm(o)
// w, two as its norm (or itself) in chunks. Or the heads' rows (see plan.py). Or
// 32 rows of the layer's own inputs, of each core of the column in turn.
void enc_rows(const bfloat16* __restrict object, bfloat16* __restrict tile) {
  const int at = slot++;
  if (kind == kProduct) {
    if (at >> 2 != part) return;
    for (int i = 0; i < 4096; i += 512)
      GeluTimes(tile + (at & 3) * 4096 + i, object + i);
    return;
  }
  if (kind == kNorm) {
    if (at >> 3 != (part & 1)) return;
    for (int row = (at & 7) * 4, i = 0; i < 4; ++i, ++row, object += 1024) {
      bfloat16* const line = part < 2 ? tile + (row >> 4) * 8192 + (row & 15) * 64 : tile + row * kH;
      AddNormed(object, line, part < 2 ? 1024 : 64);
      if (part < 2 && normed) Norm(line, 8);
    }
    return;
  }
  // What this core needs of a row: its 512 columns, then the rotation's units.
  while (row_at < 32 && unit_at < 18) {
    const bfloat16* const from = object + unit_at * 256;
    bfloat16* const line = tile + (row_at >> 4) * (values ? 1024 : 8192) + (row_at & 15) * 64;
    if (turn_at == 0) {
      for (int i = 0; i < 8; ++i)
        aie::store_v(line + i * apart, aie::load_v<64>(from + i * 64));
      unit_at += data_units - my_unit, turn_at = 1;
      continue;
    }
    if (full) {
      if (turn_at == 1) Norm(line, 8);
      if (!values) Rotate(line + (turn_at - 1) * 2048, 4096, from);
    } else {
      for (int h = 0; h < 2; ++h) {
        Norm(line + h * 4 * apart, 4);
        if (!values) Rotate(line + h * 4096, 2048, from);
      }
    }
    ++unit_at;
    if (++turn_at > 1 + full) turn_at = 0, ++row_at, unit_at += my_unit;
  }
  unit_at -= 18;
}

}  // extern "C"
#pragma clang attribute pop

// 32 of the rows, or another set's turn.
extern "C" void enc_product(const bfloat16* __restrict a, const bfloat16* __restrict b, bfloat16* __restrict tile) {
  const int at = turn_at, quarter = at & 3, next = quarter + 1 < quarters ? at + 1 : (at | 3) + 1;
  turn_at = next == last_turn ? 0 : next;
  const int step = step_at;
  if (next == last_turn) step_at = step + 1;
  if (at >> 2 == set) {
    bfloat16* const c = tile + quarter * 4096;
    if (step != fixed_step) [[likely]]
      MatMul(a, b, c);
    else
      MatMulFixed(a, b, c);
  }
  if (ends == kContext) AddSums(b + quarter * 2 * kChunk, reinterpret_cast<float*>(vectors) + quarter * 32);
}
