// Kernels of the Qwen3 decoder (one core's part of a pass; see qwen3dec.py and
// layout.py for the data layouts).
//
// A pass runs one or two sets of up to eight rows. All vectors keep eight rows
// per group of columns, so one arithmetic path serves any number of rows and a
// row's result does not depend on the others.
#include <stdint.h>

#include <bit>

#include <aie_api/aie.hpp>

#define SMALL __attribute__((noinline, minsize))

namespace {

constexpr int kSets = 2, kRows = 8 * kSets;  // rows of a pass
constexpr int kUnit = 4608;         // a column's four cores: 256 columns
constexpr int kObject = 2 * kUnit;  // of activations, or 18 K/V entries
constexpr int kEntries = 18;
constexpr int kGroups = 48;     // of eight outputs, most of a product
constexpr int kRecord = 2048;   // a buffer of the weight stream
constexpr int kD = 128;
constexpr float kEps = 1e-6f;

using Acc = aie::accum<accfloat, 64>;
using Bf = aie::vector<bfloat16, 64>;

// ---- State. Groups of eight columns: [8 rows][8 columns].
alignas(64) float hidden[kSets][512];  // this core's 64 residual columns
alignas(64) float piece[512];          // 64 columns to emit
// Multipliers as sums of two bf16: [hi 64 | lo 64].
alignas(64) bfloat16 rms[kSets][128];  // per row, over its eight lanes
alignas(64) bfloat16 factor[128];
alignas(64) float work[64], other[64];
// What a phase computes: a product's outputs [group][set][64], or attention's.
union alignas(64) {
  float sums[kGroups * kSets * 64];
  struct {
    bfloat16 entry[kRows][2 * kD];  // the pass's K/V: [k 128 | v 128]
    bfloat16 query[kRows][kD];
    float att[kRows][64];
    bfloat16 rope[kSets][2048];
  };
};
alignas(64) float score[32];  // per entry of an object, and a last one
alignas(64) float att_max[16], att_sum[16];
constexpr float kLowest = -0x1p100f;
// Per row: the largest logit's key, its index, the second's key and index. A
// key orders like its float.
alignas(64) int32_t best[4 * kRows];

int core, slot;  // of the core's column
alignas(64) int32_t params[32];
// Per sequence: its cached positions, and its first row (then the row count).
const int32_t *const position = params + 8, *const first_row = params + 16;
int row_count, sets;
int sequence, object;  // whose K/V object comes next, and which

// The weight stream: the rest of its current buffer, which goes back when it
// runs out, and what lay across two buffers.
const uint8_t* weights;
int weights_left;
int bits;  // 8, or 3
alignas(64) uint8_t joined[1920 + 512];
alignas(64) int8_t codes[2048];
alignas(64) float products[512];

// ---- The rings of two buffers that the DMAs fill and drain, and their locks
// (objects free, objects filled), as qwen3dec.py numbers them.
constexpr unsigned kLocks = 48;  // a core's own locks
enum Ring { kA, kW, kY };
int8_t* buffers[3][2];
unsigned moved[3];

inline void Take(Ring r, int full, unsigned n) {
  acquire_greater_equal(kLocks + 2 * r + full, n);
}
inline void Give(Ring r, int full, unsigned n) {
  release(kLocks + 2 * r + full, n);
}
SMALL const int8_t* Next(Ring r) {
  Take(r, 1, 1);
  return buffers[r][moved[r]++ & 1];
}
// At least 512 bytes, for the compiler to overlap the loop.
__attribute__((noinline)) void Copy(uint8_t* __restrict to,
                                    const uint8_t* __restrict from, int n) {
#pragma clang loop min_iteration_count(8)
  for (int i = n < 512 ? 8 : n >> 6; i > 0; --i) {
    aie::store_v(to, aie::load_v<64>(from));
    to += 64, from += 64;
  }
}
// The next `n` bytes of the weight stream; valid until the next call.
SMALL const uint8_t* Fetch(int n) {
  const int have = weights_left;
  if (have < n) {
    Copy(joined, weights, have);
    if (weights)
      Give(kW, 0, 1);
    weights = reinterpret_cast<const uint8_t*>(Next(kW));
    weights_left = kRecord;
    if (have > 0) {
      Copy(joined + have, weights, n - have);
      weights += n - have, weights_left -= n - have;
      return joined;
    }
  }
  weights += n, weights_left -= n;
  return weights - n;
}
// The next `n` activation objects, in their order; the last ones go back.
const int8_t* input[2];
int held;
SMALL void NextInput(int n) {
  Give(kA, 0, held);
  held = n;
  Take(kA, 1, n);
  for (int i = 0; i < 2; ++i)
    input[i] = buffers[kA][(moved[kA] + i) & 1];
  moved[kA] += n;
}

// ---- Primitives.

// 1.5 * 2^23: added to a float below 2^22 it leaves the nearest integer in the
// low bits, and adding an integer to its bits makes that a float.
constexpr int32_t kMagicBits = 0x4B400000;

inline Acc FromFloat(const float* p) {
  Acc a;
  a.from_vector(aie::load_v<64>(p));
  return a;
}
inline void ToFloat(float* p, Acc a) {
  aie::store_v(p, a.to_vector<float>());
}
struct Split {
  Bf hi, lo;
};
// a = hi + lo to 2^-17.
inline Split SplitAcc(Acc a) {
  const Bf hi = a.to_vector<bfloat16>();
  Acc h;
  h.from_vector(hi);
  return {hi, aie::sub(a, h).template to_vector<bfloat16>()};
}
// x as a multiplier.
SMALL void ToFactor(bfloat16* m, const float* x) {
  const Split s = SplitAcc(FromFloat(x));
  aie::store_v(m, s.hi);
  aie::store_v(m + 64, s.lo);
}
// out = x * m
SMALL void Times(float* out, const float* x, const bfloat16* m) {
  const Split s = SplitAcc(FromFloat(x));
  const Bf hi = aie::load_v<64>(m), lo = aie::load_v<64>(m + 64);
  Acc r = aie::mul(s.lo, lo);
  r = aie::mac(r, s.lo, hi);
  r = aie::mac(r, s.hi, lo);
  ToFloat(out, aie::mac(r, s.hi, hi));
}

// The multiplier of one value.
SMALL void SetFactor(float value) {
  alignas(64) float v[64];
  aie::store_v(v, aie::broadcast<float, 64>(value));
  ToFactor(factor, v);
}

// x = 2^x for `count` values, to about 1e-3 of it, for |x| clamped to 100. The processor's own
// exp2 is off by up to 8%, its tanh as well.
__attribute__((noinline)) void Exp2(float* x, int count) {
  using A = aie::accum<accfloat, 16>;
  using V = aie::vector<bfloat16, 16>;
  for (int i = 0; i < count; i += 16) {
    A v, a, magic;
    v.from_vector(aie::load_v<16>(x + i));
    const V hi = v.template to_vector<bfloat16>();
    a.from_vector(hi);
    const V lo = aie::sub(v, a).template to_vector<bfloat16>();
    const V at = aie::max(aie::min(hi, aie::broadcast<bfloat16, 16>(100.0f)),
                          aie::broadcast<bfloat16, 16>(-100.0f));
    v.from_vector(at);
    v = aie::add(v, aie::select(aie::zeros<bfloat16, 16>(), lo, aie::eq(at, hi)));
    aie::accum<acc32, 16> bits;
    bits.from_vector(aie::broadcast<int32, 16>(kMagicBits));
    magic = bits.template cast_to<accfloat>();
    // The nearest integer, the bits of its power of two, and the rest.
    const A n = aie::add(v, magic);
    const V f = aie::sub(v, aie::sub(n, magic)).template to_vector<bfloat16>();
    const aie::vector<int32, 16> e =
        aie::sub(n.template cast_to<acc32>(), bits).template to_vector<int32>(0);
    a.from_vector(aie::broadcast<bfloat16, 16>(0.2402f));
    a = aie::mac(a, f, aie::broadcast<bfloat16, 16>(0.0559f));
    const V p2 = a.template to_vector<bfloat16>();
    a.from_vector(aie::broadcast<float, 16>(0.69314718f));
    const V p1 = aie::mac(a, f, p2).template to_vector<bfloat16>();
    a.from_vector(aie::broadcast<bfloat16, 16>(1.0f));
    // Times the power: added to the exponent.
    const aie::vector<int32, 16> r =
        aie::mac(a, f, p1).template to_vector<float>().template cast_to<int32>();
    aie::store_v(x + i, aie::add(r, aie::upshift(e, 23))
                            .template cast_to<float>());
  }
}

using Words = aie::vector<int16, 64>;
inline v32int16 Load8(const int16* p) {
  return aie::load_v<8>(p).template grow<32>();
}
// Eight values, each over eight lanes.
inline Words Repeat(v32int16 v) {
  const v32int16 z = ::shuffle(v, v, T16_2x32_lo);
  const v32int16 y = ::shuffle(z, z, T32_2x16_lo);
  return aie::concat(aie::vector<int16, 32>(::shuffle(y, y, T64_2x8_lo)),
                     aie::vector<int16, 32>(::shuffle(y, y, T64_2x8_hi)));
}
// Eight values, eight times.
inline Words Tile(v32int16 v) {
  const v32int16 z = ::shuffle(v, v, T128_2x4_lo);
  const v32int16 y = ::shuffle(z, z, T256_2x2_lo);
  return aie::concat(aie::vector<int16, 32>(y), aie::vector<int16, 32>(y));
}
inline Bf Tile(const bfloat16* p) {
  return Tile(Load8(reinterpret_cast<const int16*>(p)))
      .template cast_to<bfloat16>();
}
inline Bf Repeat(aie::vector<bfloat16, 16> v) {
  return Repeat(v32int16(v.template cast_to<int16>().template grow<32>()))
      .template cast_to<bfloat16>();
}
// The multiplier of eight columns' weights.
SMALL void SetFactor(const bfloat16* w) {
  aie::store_v(factor, Tile(w));
  aie::store_v(factor + 64, aie::zeros<bfloat16, 64>());
}

// out: the sums of 2 n vectors' lanes, which it overwrites: of 16 each for
// n = 4, of 8 in a row for n = 2.
__attribute__((noinline)) void SumLanes(float* lanes, int n, float* out) {
  // Each round adds neighbouring lanes and joins two vectors.
  const auto halve = [](const float* a, const float* b) {
    const auto [even, odd] =
        aie::interleave_unzip(aie::load_v<16>(a), aie::load_v<16>(b), 1);
    return aie::add(even, odd);
  };
  for (; n > 0; n >>= 1)
    for (int i = 0; i < n; ++i)
      aie::store_v(lanes + 16 * i, halve(lanes + 32 * i, lanes + 32 * i + 16));
  aie::store_v(out, halve(lanes, lanes).template extract<8>(0));
}
// sum += x * x
SMALL void AddSquares(float* sum, const float* x) {
  const Split v = SplitAcc(FromFloat(x));
  const Bf twice = aie::mul(v.lo, aie::broadcast<bfloat16, 64>(2.0f))
                       .template to_vector<bfloat16>();
  ToFloat(sum, aie::mac(aie::mac(FromFloat(sum), v.hi, twice), v.hi, v.hi));
}
SMALL void Fill(float* p, int n, float value) {
  for (; n > 0; n -= 16, p += 16)
    aie::store_v(p, aie::broadcast<float, 16>(value));
}
inline void Clear(float* p, int n) {
  Fill(p, n, 0.0f);
}

// ---- Matrix products.

// codes: the int8 weights [256 columns][8 rows] of the stream's next chunk, of
// which 3-bit codes c are 32 c - 112. Its scales, which account for that, are
// next.
__attribute__((noinline)) void FetchCodes() {
  using V = aie::vector<uint8, 64>;
  using A = aie::accum<acc32, 64>;
  const auto all = [](int v) { return aie::broadcast<uint8, 64>(uint8_t(v)); };
  const uint8_t* __restrict p = Fetch(256 * bits);
  int8_t* __restrict out = codes;
  if (bits == 8) {
    Copy(reinterpret_cast<uint8_t*>(out), p, 2048);
  } else {
    // Three vectors hold two codes a byte; their low two bits hold two more.
    A offset;
    offset.from_vector(aie::broadcast<int32, 64>(-112));
#pragma clang loop min_iteration_count(4)
    for (int n = 0; n < 4; ++n) {
      A last[2] = {offset, offset};
#pragma clang loop unroll(full)
      for (int i = 0; i < 3; ++i) {
        const V v = aie::load_v<64>(p);
        aie::store_v(out, aie::sub(aie::bit_and(v, all(0xE0)), all(112))
                              .template cast_to<int8>());
        aie::store_v(out + 64, aie::mac(offset, aie::bit_and(v, all(0x1C)), all(8))
                                   .template to_vector<int8>(0));
        if (i < 2)
          last[0] = aie::mac(last[0], aie::bit_and(v, all(i ? 1 : 3)), all(i ? 32 : 64));
        if (i > 0)
          last[1] = aie::mac(last[1], aie::bit_and(v, all(i == 1 ? 2 : 3)), all(i == 1 ? 64 : 32));
        p += 64, out += 128;
      }
      aie::store_v(out, last[0].template to_vector<int8>(0));
      aie::store_v(out + 64, last[1].template to_vector<int8>(0));
      out += 128;
    }
  }
}

// sum += products times the scales of their rows, as offsets to a bf16's
// exponent, and of their weights.
__attribute__((noinline)) void AddProducts(const int16* __restrict xs,
                                           const int16* __restrict ws,
                                           float* sum) {
  aie::accum<acc32, 64> magic;
  magic.from_vector(aie::broadcast<int32, 64>(kMagicBits));
  const Acc magic_f = magic.template cast_to<accfloat>();
  const float* __restrict p = products;
  Acc total = FromFloat(sum);
#pragma clang loop min_iteration_count(8)
  for (int n = 0; n < 8; ++n) {
    const Split v = SplitAcc(aie::sub(FromFloat(p), magic_f));
    p += 64;
    const Bf scale = aie::add(Repeat(Load8(xs)), Tile(Load8(ws)))
                         .template cast_to<bfloat16>();
    total = aie::mac(total, v.lo, scale);
    total = aie::mac(total, v.hi, scale);
    ws += 8;
    xs = n & 1 ? xs + 56 : xs + 8;
  }
  ToFloat(sum, total);
}

// products: 32 columns of x [8 rows] times weights [8], for eight blocks: the
// 256 columns of `codes`, [piece][block]. They stay below 2^22: with the magic
// number their bits are 1.5 * 2^23 + product.
__attribute__((noinline)) void MultiplyCodes(const int8_t* __restrict x) {
  const int8_t* __restrict w = codes;
  float* __restrict out = products;
  aie::accum<acc32, 64> magic;
  magic.from_vector(aie::broadcast<int32, 64>(kMagicBits));
  // Two blocks side by side, as a sum's next term waits for the last.
#pragma clang loop min_iteration_count(4)
  for (int piece = 0; piece < 4; ++piece) {
    aie::mmul<8, 4, 8, int16, int8, acc32> m[2] = {magic, magic};
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i)
#pragma clang loop unroll(full)
      for (int b = 0; b < 2; ++b) {
        const auto t = aie::load_v<64>(w + 256 * b + 64 * i);
        const auto* c = reinterpret_cast<const int16*>(x + 2048 * b + 512 * i);
        m[b].mac(aie::load_v<32>(c), t.template extract<32>(0));
        m[b].mac(aie::load_v<32>(c + 32), t.template extract<32>(1));
      }
    ToFloat(out, m[0].to_accum().template cast_to<accfloat>());
    ToFloat(out + 64, m[1].to_accum().template cast_to<accfloat>());
    x += 128, w += 512, out += 128;
  }
}

// out: 1 / sqrt(sum / n + eps) of eight sums as a multiplier, for n =
// 2^log2_n, which an exponent takes.
SMALL void SetRms(const float* sums, int log2_n, float n_eps, bfloat16* out) {
  alignas(64) float v[64];
  for (int r = 0; r < 8; ++r) {
    const int32_t x = std::bit_cast<int32_t>(sums[r] + n_eps) - (log2_n << 23);
    aie::store_v(v + 8 * r, aie::broadcast<float, 8>(::invsqrt(std::bit_cast<float>(x))));
  }
  ToFactor(out, v);
}

// sums = x w for the next `units` units of 256 columns of the input and the
// weight stream, whose chunks are [unit][group]: codes, then bf16 scales [8
// blocks of 32 columns][8 rows]. An object holds two units of a set, or one of
// both. And rms, of the units' sums of squares.
SMALL void Products(int units, int groups) {
  alignas(64) float squares[kSets][16];
  Clear(squares[0], kSets * 16);
  Clear(sums, groups * sets * 64);
  for (int u = 0; u < units; u += 3 - sets) {
    NextInput(1);
    const int8_t* x = input[0];
    for (int i = 0; i < 8; ++i) {
      float* s = squares[(i >> 2) & (sets - 1)];
      const auto* tail = reinterpret_cast<const float*>(
          x + (i >> 2) * kUnit + 4096 + (i & 3) * 128 + 64);
      aie::accum<accfloat, 16> t;
      t.from_vector(aie::load_v<16>(s));
      aie::store_v(s, aie::add(t, aie::load_v<16>(tail)).template to_vector<float>());
    }
    for (int b = sets; b < 3; ++b, x += kUnit) {
      float* to = sums;
      for (int g = 0; g < groups; ++g) {
        FetchCodes();
        const auto* scales = reinterpret_cast<const int16*>(Fetch(128));
        const int8_t* from = x;
        for (int s = 0; s < sets; ++s, from += kUnit, to += 64) {
          MultiplyCodes(from);
          AddProducts(reinterpret_cast<const int16*>(from + 4096), scales, to);
        }
      }
    }
  }
  for (int s = 0; s < sets; ++s)
    SetRms(squares[s], 11, 2048 * kEps, rms[s]);
}
// Group g of set s of a product, times the rows' rms.
SMALL float* Normed(int g, int s) {
  float* v = sums + (g * sets + s) * 64;
  Times(v, v, rms[s]);
  return v;
}

// `n` pieces of 128 bytes to the output stream.
SMALL void Send(const void* from, int n) {
  const auto* p = static_cast<const int8_t*>(from);
  for (int i = 0; i < n; ++i, p += 128) {
    Take(kY, 0, 1);
    int8_t* out = buffers[kY][moved[kY]++ & 1];
    aie::store_v(out, aie::load_v<64>(p));
    aie::store_v(out + 64, aie::load_v<64>(p + 64));
    Give(kY, 1, 1);
  }
}

// ---- Activations: 64 columns as [8 groups][8 rows][8 columns] floats to
// block-scaled codes [16][8 rows][4 columns] (|code| <= 1024, two blocks of 32
// columns), then the blocks' scales (powers of two) and `squares`; and sends
// them.
SMALL void Encode(const float* squares) {
  alignas(64) float keep[16];
  aie::store_v(keep, squares ? aie::load_v<16>(squares) : aie::zeros<float, 16>());
  alignas(64) bfloat16 scales[32];
  aie::accum<acc32, 64> bits;
  bits.from_vector(aie::broadcast<int32, 64>(kMagicBits));
  const Acc magic = bits.template cast_to<accfloat>();
  auto* out = reinterpret_cast<int16*>(piece);
  for (int b = 0; b < 2; ++b) {
    alignas(64) int16 e[32];
    for (int r = 0; r < 8; ++r) {
      aie::accum<accfloat, 32> v;
      const float* p = piece + 256 * b + 8 * r;
      v.from_vector(aie::concat(aie::load_v<8>(p), aie::load_v<8>(p + 64),
                                aie::load_v<8>(p + 128), aie::load_v<8>(p + 192)));
      // The exponent of the largest: its float's bits order like it.
      const int m = aie::reduce_max(aie::abs(v.template to_vector<bfloat16>())
                                        .template cast_to<int16>()) & 0x7F80;
      const int x = m < (64 << 7) ? (64 << 7) : m;
      e[r] = int16(x - (136 << 7));       // 2^(E + 1 - 10), less a one's bits
      e[16 + r] = int16((263 << 7) - x);  // its inverse
    }
    const aie::vector<bfloat16, 32> es =
        aie::load_v<32>(e).template cast_to<bfloat16>();
    aie::store_v(scales + 8 * b, es.template extract<8>(0));
    const Bf inverse = Repeat(es.template extract<16>(1));
    for (int g = 0; g < 4; ++g) {
      const Split x = SplitAcc(FromFloat(piece + (4 * b + g) * 64));
      const Acc v = aie::mac(aie::mac(magic, x.lo, inverse), x.hi, inverse);
      const aie::accum<acc32, 64> c =
          aie::sub(v.template cast_to<acc32>(), bits);
      const aie::vector<int16, 64> i = c.template to_vector<int16>(0);
      const auto [lo, hi] = aie::interleave_unzip(
          i.template extract<32>(0), i.template extract<32>(1), 4);
      aie::store_v(out, lo);
      aie::store_v(out + 32, hi);
      out += 64;
    }
  }
  auto* tail = reinterpret_cast<int8_t*>(piece) + 1024;
  aie::store_v(reinterpret_cast<bfloat16*>(tail), aie::load_v<32>(scales));
  aie::store_v(reinterpret_cast<float*>(tail + 64), aie::load_v<16>(keep));
  Send(piece, 9);
}

// The residual's next activations: hidden times the next norm, with its sums of squares.
SMALL void SendHidden() {
  const auto* norm = reinterpret_cast<const bfloat16*>(Fetch(128));
  for (int s = 0; s < sets; ++s) {
    Clear(work, 64);
    for (int g = 0; g < 8; ++g) {
      const float* h = hidden[s] + 64 * g;
      AddSquares(work, h);
      SetFactor(norm + 8 * g);
      Times(piece + 64 * g, h, factor);
    }
    SumLanes(work, 2, work);
    Encode(work);
  }
}

// ---- Phases.

// out = SiLU(gate) * up, groups g and g + 1 of set s, with sigmoid(x) =
// 1 / (1 + 2^(-x log2 e)).
SMALL void Activate(float* out, int g, int s) {
  const float* gate = Normed(g, s);
  const float* up = Normed(g + 1, s);
  SetFactor(-1.4426950409f);
  Times(work, gate, factor);
  Exp2(work, 64);
  for (int i = 0; i < 64; ++i)
    work[i] = ::inv(work[i] + 1.0f);
  ToFactor(factor, gate);
  Times(work, work, factor);
  ToFactor(factor, up);
  Times(out, work, factor);
}

// The largest two logits of each row of set s, whose group g has eight more.
SMALL void Track(int g, int s, int first) {
  const auto* bits = reinterpret_cast<const int32_t*>(Normed(g, s));
  int32_t* row = best + 32 * s;
  const int left = 8 * (row_count - 8 * s);
  for (int i = 0; i < 64 && i < left; ++i) {
    const int32_t x = bits[i] ^ (bits[i] >> 31 & 0x7FFFFFFF);
    int32_t* b = row + 4 * (i >> 3);
    if (x <= b[2])
      continue;
    if (x > b[0])
      b[2] = b[0], b[3] = b[1], b += -2;
    b[2] = x, b[3] = first + (i & 7);
  }
}

// ---- Attention. Core (c, j) computes columns [64 (j & 1), 64 (j & 1) + 64)
// of query head 2 c + (j >> 1); its K/V head is c.

// out: a set's group g of a 128-column q/k/v head (cores' part `s`). Its two
// objects hold nine groups, and seven and the norms' weights.
SMALL void QkvGroup(float* out, int g, int s) {
  const auto* a = reinterpret_cast<const float*>(
      (g < 9 ? input[0] : input[1] - kObject) + g * 1024 + s * 128);
  aie::store_v(out, aie::load_v<32>(a));
  aie::store_v(out + 32, aie::load_v<32>(a + 128));
}

// Rows of 128 columns, `stride` apart: their eight from column 8 g on.
SMALL void PutGroup(bfloat16* rows, int stride, int g, const float* v) {
  const Bf x = FromFloat(v).template to_vector<bfloat16>();
  aie::store_v(work, x.template cast_to<float>());
  for (int r = 0; r < 8; ++r)
    aie::store_v(rows + r * stride + 8 * g,
                 aie::load_v<8>(reinterpret_cast<const bfloat16*>(work) + 8 * r));
}

// Head `s` in bf16 after its RMS norm by `w` and its rotation. The rope holds
// per group of eight columns [cos hi, cos lo, sin hi, sin lo].
SMALL void NormRotate(int s, const bfloat16* w,
                      const bfloat16* rope, bfloat16* rows, int stride) {
  Clear(work, 64);
  for (int g = 0; g < 16; ++g) {
    QkvGroup(other, g, s);
    AddSquares(work, other);
  }
  float* squares = work;
  SumLanes(work, 2, squares);
  SetRms(squares, 7, kD * kEps, rms[0]);
  for (int g = 0; g < 8; ++g) {
    for (int k = 0; k < 2; ++k) {
      float* v = piece + 64 * k;
      QkvGroup(v, g + 8 * k, s);
      Times(v, v, rms[0]);
      SetFactor(w + 64 * k + 8 * g);
      Times(v, v, factor);
    }
    const bfloat16* p = rope + g * 256;
    for (int k = 0; k < 2; ++k) {
      Times(work, piece + 64 * k, p);
      Times(other, piece + 64 * (1 - k), p + 128);
      const Acc a = FromFloat(work), b = FromFloat(other);
      ToFloat(work, k ? aie::add(a, b) : aie::sub(a, b));
      PutGroup(rows, stride, g + 8 * k, work);
    }
  }
}

// The queries' norm weights are times log2(e) / sqrt(D): scores are exponents
// of two.
SMALL void AttentionBegin() {
  NextInput(1);
  Copy(reinterpret_cast<uint8_t*>(rope),
       reinterpret_cast<const uint8_t*>(input[0]), sizeof(rope));
  for (int s = 0; s < sets; ++s) {
    NextInput(2);
    const auto* norms =
        reinterpret_cast<const bfloat16*>(input[1] + 16384 - kObject);
    NormRotate(2, norms + kD, rope[s], entry[8 * s], 2 * kD);
    for (int g = 0; g < 16; ++g) {
      QkvGroup(work, g, 3);
      PutGroup(entry[8 * s] + kD, 2 * kD, g, work);
    }
    NormRotate(slot >> 1, norms, rope[s], query[8 * s], kD);
  }
  Clear(att[0], kRows * 64);
  Clear(att_sum, 16);
  Fill(att_max, 16, kLowest);
  sequence = object = 0;
}

// out: eight entries' keys times a row's query.
__attribute__((noinline)) void Score(const bfloat16* __restrict k,
                                     const bfloat16* __restrict x, float* out) {
  float* __restrict lanes = piece;
  const Bf x0 = aie::load_v<64>(x), x1 = aie::load_v<64>(x + kD / 2);
#pragma clang loop min_iteration_count(8)
  for (int i = 0; i < 8; ++i) {
    const Acc a = aie::mac(aie::mul(aie::load_v<64>(k), x0),
                           aie::load_v<64>(k + kD / 2), x1);
    const auto half = aie::add(a.template extract<32>(0), a.template extract<32>(1));
    aie::store_v(lanes, aie::add(half.template extract<16>(0), half.template extract<16>(1))
                            .template to_vector<float>());
    lanes += 16, k += 2 * kD;
  }
  SumLanes(piece, 4, out);
}

// sum += p[i] * v[i], 64 columns of the first `n` entries' values.
__attribute__((noinline)) void AddValues(float* sum, const bfloat16* entries,
                                         const bfloat16* __restrict p, int n) {
  const bfloat16* __restrict v = entries + kD + 64 * (slot & 1);
  Acc a = FromFloat(sum);
  // At least six, for the compiler to overlap them: the rest have no weight.
#pragma clang loop min_iteration_count(6)
  for (int i = n < 6 ? 6 : n; i > 0; --i) {
    a = aie::mac(a, aie::load_v<64>(v), aie::broadcast<bfloat16, 64>(*p++));
    v += 2 * kD;
  }
  ToFloat(sum, a);
}

// Adds the first `n` entries to row r's softmax.
SMALL void Fold(int r, const bfloat16* entries, int n) {
  float* const s = score;
  for (int i = 0; i < n; i += 8)
    Score(entries + i * 2 * kD, query[r], s + i);
  for (int i = n; i < 31; ++i)
    s[i] = kLowest;
  s[31] = att_max[r];
  // Rounded: any value near the largest will do.
  using A = aie::accum<accfloat, 32>;
  A a;
  a.from_vector(aie::load_v<32>(s));
  const float m = float(aie::reduce_max(a.template to_vector<bfloat16>()));
  A top;
  top.from_vector(aie::broadcast<float, 32>(m));
  aie::store_v(s, aie::sub(a, top).template to_vector<float>());
  Exp2(s, 32);
  if (std::bit_cast<int32_t>(m) != std::bit_cast<int32_t>(att_max[r])) {
    // A larger maximum: what the row holds decays, and so does its weights'
    // sum.
    att_max[r] = m;
    SetFactor(s[31]);
    Times(att[r], att[r], factor);
    Fill(other, 64, att_sum[r]);
    Times(other, other, factor);
    att_sum[r] = other[0];
  }
  s[31] = 0;
  alignas(64) bfloat16 p[32];
  a.from_vector(aie::load_v<32>(s));
  const aie::vector<bfloat16, 32> v = a.template to_vector<bfloat16>();
  aie::store_v(p, v);
  a.from_vector(v);
  att_sum[r] = att_sum[r] + aie::reduce_add(a.template to_vector<float>());
  AddValues(att[r], entries, p, n);
}

// One object of a sequence's K/V entries; the pass's own follow its last.
// Entries fold by the object from position 0 whatever the rows of a pass, so a
// row's sums do not depend on them. Every sequence sends as many objects as the
// longest: the others' last ones hold nothing.
SMALL void AttentionObject() {
  NextInput(1);
  auto* kv = reinterpret_cast<bfloat16*>(const_cast<int8_t*>(input[0]));
  const int first = first_row[sequence], last = first_row[sequence + 1];
  int old = position[sequence] - kEntries * object;
  const bool own = old <= kEntries,
             empty = first == last || (old <= 0 && object > 0);
  if (++object == params[5])
    object = 0, ++sequence;
  if (empty)
    return;
  if (!own)
    old = kEntries;
  int total = own ? old + last - first : kEntries;
  for (; total > 0; old -= kEntries, total -= kEntries) {
    const int n = total < kEntries ? total : kEntries;
    for (int i = old < 0 ? 0 : old; i < n; ++i)
      Copy(reinterpret_cast<uint8_t*>(kv + i * 2 * kD),
           reinterpret_cast<const uint8_t*>(entry[first + i - old]), 4 * kD);
    for (int r = first; r < last; ++r) {
      // The row's entries end with its own.
      int count = own ? old + r - first + 1 : n;
      count = count < n ? count : n;
      if (count > 0)
        Fold(r, kv, count);
    }
  }
}

SMALL void AttentionEnd() {
  for (int s = 0; s < sets; ++s) {
    for (int r = 0; r < 8; ++r) {
      const int row = 8 * s + r;
      SetFactor(row < row_count ? ::inv(att_sum[row]) : 0.0f);
      Times(work, att[row], factor);
      for (int d = 0; d < 64; d += 8)
        aie::store_v(piece + 8 * d + 8 * r, aie::load_v<8>(work + d));
    }
    Encode(nullptr);
  }
}

// hidden += eight groups' products with `units` units; and sends it.
SMALL void Residual(int units) {
  Products(units, 8);
  const float* v = sums;
  for (int g = 0; g < 512; g += 64)
    for (int s = 0; s < sets; ++s, v += 64)
      ToFloat(hidden[s] + g, aie::add(FromFloat(hidden[s] + g), aie::load_v<64>(v)));
  SendHidden();
}

}  // namespace

// One pass. The input has the column's residuals [core][64 columns] of each set
// and closes with parameters: [layers, rows, sequences,
// head groups, bits of the layers' weights, K/V objects of a sequence, sets, -,
// positions 8, first rows 9].
extern "C" SMALL void dec_run(int8_t* a0, int8_t* a1, int8_t* w0, int8_t* w1,
                              int8_t* y0, int8_t* y1, int32_t c, int32_t j) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  aie::set_saturation(aie::saturation_mode::saturate);
  buffers[kA][0] = a0, buffers[kA][1] = a1;
  buffers[kW][0] = w0, buffers[kW][1] = w1;
  buffers[kY][0] = y0, buffers[kY][1] = y1;
  slot = j, core = 4 * c + j;

  held = 0, weights = nullptr, weights_left = 0;
  sets = 1;
  for (int i = 0; i < sets; ++i) {
    NextInput(1);
    aie::store_v(params, aie::load_v<32>(reinterpret_cast<const int32_t*>(input[0] + 8192)));
    sets = params[6];
    Copy(reinterpret_cast<uint8_t*>(hidden[i]),
         reinterpret_cast<const uint8_t*>(input[0]) + slot * 2048, 2048);
  }
  row_count = params[1];
  bits = params[4];
  SendHidden();

  for (int layer = 0; layer < params[0]; ++layer) {
    Products(8, 16);
    for (int i = 0; i < 16 * sets; ++i)
      Send(Normed(i & 15, i >> 4), 2);

    AttentionBegin();
    while (sequence < params[2])
      AttentionObject();
    AttentionEnd();
    for (int r = slot; r < 8 * sets; r += 4)
      Send(entry[r], 4);

    Residual(8);

    Products(8, 48);
    for (int i = 0; i < 3 * sets; ++i) {
      const int s = i & (sets - 1), t = i >> (sets - 1);
      for (int g = 0; g < 8; ++g)
        Activate(piece + 64 * g, 16 * t + 2 * g, s);
      Encode(nullptr);
    }

    Residual(24);
  }

  // The head's stream begins with the final norm, which the layers' also ends
  // with: something to transfer without a head.
  weights_left = 0;
  Fetch(128);
  bits = 3;
  Fill(reinterpret_cast<float*>(best), 4 * kRows, -0.0f);  // INT32_MIN
  int g = 0;
  do {
    const int n = params[3] - g < kGroups ? params[3] - g : kGroups;
    Products(8, n);
    for (int k = 0; k < n; ++k)
      for (int s = 0; s < sets; ++s)
        Track(k, s, ((g + k) * 32 + core) * 8);
    g += kGroups;
  } while (g < params[3]);
  Give(kA, 0, held);
  Send(best, sets);
  Send(hidden, 16 * sets);
  Give(kW, 0, 1);
}
