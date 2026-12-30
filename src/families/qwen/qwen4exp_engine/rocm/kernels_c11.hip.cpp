// Token rows times a projection's entropy-coded copy (c11_weights.hpp).

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>

#include "src/families/qwen/qwen4exp_engine/rocm/c11_weights.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp"

namespace gufo::models::qwen4exp::rocm {
namespace {

/// Threads of a block: eight waves, each decoding whole units.
constexpr unsigned kC11Threads = 256;
constexpr unsigned kC11Waves = kC11Threads / 32;
constexpr unsigned kC11Steps = kC11ChunkK / 128;
/// Blocks of a launch. Two units of 5.6 KB per wave keep DRAM busy; more only
/// lengthen every load's wait (measured for 12,288 x 2,048 and 2,048 x 4,096).
constexpr std::uint32_t kC11Blocks = 40;
/// Several token rows: a unit takes longer, and each block loads all of them.
constexpr std::uint32_t kC11RowsBlocks = 32;
/// Steps per pass of the decode loops. Unrolled whole, the kernel takes 29 KB
/// instead of 5.6 and spends its first microseconds fetching instructions.
constexpr unsigned kC11Unroll = 2;
/// Input steps (512 bytes) a block's LDS holds beside the table.
constexpr unsigned kC11LdsSteps = 120;
/// Input steps a lane can hold in registers instead, four values each.
constexpr unsigned kC11HeldSteps = 8;

using C11Words4 = std::uint32_t __attribute__((ext_vector_type(4)));
using C11Floats4 = float __attribute__((ext_vector_type(4)));
/// Input steps held in registers, indexed like the words below.
using C11HeldValues = float __attribute__((ext_vector_type(4 * kC11HeldSteps)));
/// A step's word each, in registers the loops index by their uniform step.
using C11StepWords = std::uint32_t __attribute__((ext_vector_type(kC11Steps)));

template<typename F, int... I>
__device__ __forceinline__ void C11ForEach(F&& f,
                                           std::integer_sequence<int, I...>) {
  (f(std::integral_constant<int, I>{}), ...);
}
/// f(0) ... f(N - 1) with constant indices: every register array below is
/// addressed at compile time.
template<int N, typename F>
__device__ __forceinline__ void C11For(F&& f) {
  C11ForEach(f, std::make_integer_sequence<int, N>{});
}

/// Four weights as F16 halves (two per word).
struct C11Quad {
  std::uint32_t lo;
  std::uint32_t hi;
};

/// Two table entries' exponent fields beside four code bytes, as F16 bits.
__device__ __forceinline__ C11Quad C11Join(std::uint32_t e0, std::uint32_t e1,
                                           std::uint32_t codes) {
  // (field << 8 | code) per half, then C12Decode8's move of the sign bit.
  const std::uint32_t lo = __builtin_amdgcn_perm(e0, codes, 0x07010600U);
  const std::uint32_t hi = __builtin_amdgcn_perm(e1, codes, 0x07030602U);
  return {(lo << 2) + ((lo & 0x10001U) * 0x7ffcU),
          (hi << 2) + ((hi & 0x10001U) * 0x7ffcU)};
}

/// Four weights, widened once for every token row.
struct C11Values {
  float2 lo;
  float2 hi;

  __device__ __forceinline__ explicit C11Values(C11Quad w)
      : lo(__half22float2(__builtin_bit_cast(__half2, w.lo))),
        hi(__half22float2(__builtin_bit_cast(__half2, w.hi))) {}
};

__device__ __forceinline__ float C11Fma4(float a, const C11Values& w,
                                         C11Floats4 x) {
  a = __builtin_fmaf(w.lo.x, x.x, a);
  a = __builtin_fmaf(w.lo.y, x.y, a);
  a = __builtin_fmaf(w.hi.x, x.z, a);
  a = __builtin_fmaf(w.hi.y, x.w, a);
  return Materialize(a);
}

/// A lane's place in one chunk's exponent stream: the words from its first
/// bit's on and the position in them, below 32.
struct C11Stream {
  std::uint32_t words[kC11StreamWords];
  std::uint32_t at;
  float scale;

  __device__ __forceinline__ std::uint32_t Window() const {
    return __builtin_amdgcn_alignbit(words[1], words[0], at);
  }
  __device__ __forceinline__ void Advance(std::uint32_t bits) {
    at += bits;
    const bool next = at > 31U;
    C11For<kC11StreamWords - 1>(
        [&](auto i) { words[i] = next ? words[i + 1] : words[i]; });
    at &= 31U;
  }
};

/// Bits 2-11 of a window select the entry.
__device__ __forceinline__ std::uint32_t C11Entry(const std::uint32_t* table,
                                                  std::uint32_t window) {
  return *reinterpret_cast<const std::uint32_t*>(
      reinterpret_cast<const char*>(table) + (window & 0xffcU));
}

/// One exponent pair, escaped or not.
__device__ __forceinline__ std::uint32_t C11AnyPair(
    C11Stream& s, const std::uint32_t* table) {
  std::uint32_t e = C11Entry(table, s.Window());
  s.Advance(e & 31U);
  if (e >> 31) {
    const std::uint32_t raw = s.Window() >> 2;
    s.Advance(10);
    e = (raw & 31U) << 16 | (raw >> 5 & 31U) << 24;
  }
  return e & 0x1f1f0000U;
}

/// The next four weights of both chunks, their lookups side by side.
__device__ __forceinline__ void C11Next(C11Stream& a, C11Stream& b,
                                        const std::uint32_t* table,
                                        std::uint32_t codes_a,
                                        std::uint32_t codes_b, C11Quad& wa,
                                        C11Quad& wb) {
  const std::uint32_t window_a = a.Window();
  const std::uint32_t window_b = b.Window();
  std::uint32_t a0 = C11Entry(table, window_a);
  std::uint32_t b0 = C11Entry(table, window_b);
  std::uint32_t a1 = C11Entry(table, window_a >> (a0 & 31U));
  std::uint32_t b1 = C11Entry(table, window_b >> (b0 & 31U));
  if (static_cast<std::int32_t>(a0 | b0 | a1 | b1) < 0) [[unlikely]] {
    a0 = C11AnyPair(a, table);
    a1 = C11AnyPair(a, table);
    b0 = C11AnyPair(b, table);
    b1 = C11AnyPair(b, table);
  } else {
    // Only the lengths reach the low six bits of a sum.
    a.Advance((a0 + a1) & 63U);
    b.Advance((b0 + b1) & 63U);
  }
  wa = C11Join(a0, a1, codes_a);
  wb = C11Join(b0, b1, codes_b);
}

/// Sum of `v` over the lanes below, for two 16-bit counts side by side.
__device__ __forceinline__ std::uint32_t C11SumBelow(std::uint32_t v,
                                                     std::uint32_t lane) {
  std::uint32_t s = v;
  s += __builtin_amdgcn_update_dpp(0U, s, 0x111, 0xF, 0xF, true);
  s += __builtin_amdgcn_update_dpp(0U, s, 0x112, 0xF, 0xF, true);
  s += __builtin_amdgcn_update_dpp(0U, s, 0x114, 0xF, 0xF, true);
  s += __builtin_amdgcn_update_dpp(0U, s, 0x118, 0xF, 0xF, true);
  const std::uint32_t half = __builtin_amdgcn_permlanex16(
      0U, s, 0xffffffffU, 0xffffffffU, true, false);
  if (lane >= 16)
    s += half;
  return s - v;
}

/// `units` units of `w` times x. kChunks: the row's chunks, 1 (a unit is two
/// rows) or 2 (one row). A wave owns two units from the start and claims each
/// further one, so that the launch ends with every wave busy; it loads a
/// unit's bytes while it still holds the results of the one before. Every
/// lane multiplies its weights in SmallGemmRow<kWhole>'s order, so each
/// output is the F16 rows' bit for bit.
///
/// `tokens` rows of x share each decoded weight. What LDS cannot hold of them,
/// the last token's last steps, stays in registers (kHeldSteps per lane).
template<unsigned kChunks, unsigned tokens>
__launch_bounds__(kC11Threads) __global__
    void SmallGemmC11Kernel(C11Weights w, const float* x, float* out,
                            std::uint32_t* claims, std::uint32_t units,
                            StepMark mark) {
  MarkStart(mark);
  __shared__ std::uint32_t table[1U << kC11TableBits];
  constexpr unsigned kXSteps = kChunks * kC11Steps;
  constexpr unsigned kLdsSteps = std::min(tokens * kXSteps, kC11LdsSteps);
  constexpr unsigned kHeldSteps = tokens * kXSteps - kLdsSteps;
  static_assert(kHeldSteps <= kC11HeldSteps);
  // Step s of token t, 32 lanes each: xl[(t * kXSteps + s) * 32 + lane].
  __shared__ C11Floats4 xl[kLdsSteps * 32];
  // Two units per output row pair or one per row: rows of the projection.
  const std::uint32_t m = 2 * units / kChunks;
  const std::uint32_t waves = gridDim.x * kC11Waves;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  std::uint32_t unit = blockIdx.x * kC11Waves + (tid >> 5);
  std::uint32_t after = unit + waves;
  std::uint32_t later = 0;
  // The counter wraps to zero with the launch's last claim.
  const auto claim = [&] {
    std::uint32_t v = 0;
    if (lane == 0)
      v = atomicInc(claims, units - waves - 1);
    return 2 * waves + __builtin_amdgcn_readfirstlane(v);
  };
  struct Header {
    std::uint32_t a;
    std::uint32_t b;
    std::uint32_t lengths;
  } header{}, next{};
  const auto load_header = [&](std::uint32_t u) {
    const std::uint8_t* h = w.headers + std::size_t{u} * kC11HeaderBytes;
    const auto* at = reinterpret_cast<const std::uint32_t*>(h);
    return Header{at[0], at[1],
                  reinterpret_cast<const std::uint16_t*>(h + 8)[lane]};
  };
  constexpr std::uint32_t kPosition = 0x3ffffffU;
  C11StepWords codes_a, codes_b;
  C11Stream a, b;
  const auto load_codes = [&](const Header& h) {
    const std::uint32_t* q =
        w.data + ((h.a & kPosition) - kC11CodeWords + lane);
    C11For<kC11Steps>([&](auto s) { codes_a[s.value] = LoadOnce(q + s * 32); });
    C11For<kC11Steps>([&](auto s) {
      codes_b[s.value] = LoadOnce(q + s * 32 + kC11CodeWords / 2);
    });
  };
  const auto load_streams = [&](const Header& h) {
    const std::uint32_t begin =
        C11SumBelow((h.lengths & 255U) | (h.lengths >> 8) << 16, lane) +
        w.min_length * 0x10001U * lane;
    a.at = begin & 31U;
    b.at = begin >> 16 & 31U;
    const std::uint32_t* qa =
        w.data + ((h.a & kPosition) + ((begin & 0xffffU) >> 5));
    const std::uint32_t* qb = w.data + ((h.b & kPosition) + (begin >> 21));
    const C11Words4 a0 =
        __builtin_nontemporal_load(reinterpret_cast<const C11Words4*>(qa));
    const C11Words4 a1 =
        __builtin_nontemporal_load(reinterpret_cast<const C11Words4*>(qa + 4));
    const C11Words4 b0 =
        __builtin_nontemporal_load(reinterpret_cast<const C11Words4*>(qb));
    const C11Words4 b1 =
        __builtin_nontemporal_load(reinterpret_cast<const C11Words4*>(qb + 4));
    const uint2 a2 = LoadOnce(reinterpret_cast<const uint2*>(qa + 8));
    const uint2 b2 = LoadOnce(reinterpret_cast<const uint2*>(qb + 8));
    static_assert(kC11StreamWords == 10);
    C11For<4>([&](auto i) {
      a.words[i] = a0[i.value];
      a.words[i + 4] = a1[i.value];
      b.words[i] = b0[i.value];
      b.words[i + 4] = b1[i.value];
    });
    a.words[8] = a2.x;
    a.words[9] = a2.y;
    b.words[8] = b2.x;
    b.words[9] = b2.y;
    // 2^-(10 + shift), from shift + 16.
    a.scale = __builtin_bit_cast(float, (127U - 10U + 16U - (h.a >> 26)) << 23);
    b.scale = __builtin_bit_cast(float, (127U - 10U + 16U - (h.b >> 26)) << 23);
  };
  if (unit < units) {
    header = load_header(unit);
    load_codes(header);
    if (after < units)
      next = load_header(after);
  }
  C11HeldValues held;
  {
    const C11Words4 t = reinterpret_cast<const C11Words4*>(w.table)[tid & 255U];
    constexpr int kParts = kLdsSteps / kC11Waves;
    C11Floats4 xv[kParts];
    C11For<kParts>([&](auto i) {
      xv[i] = reinterpret_cast<const C11Floats4*>(x)[i * 256 + tid];
    });
    C11For<kHeldSteps>([&](auto i) {
      const C11Floats4 v =
          reinterpret_cast<const C11Floats4*>(x)[(kLdsSteps + i) * 32 + lane];
      C11For<4>([&](auto j) { held[4 * i + j] = v[j.value]; });
    });
    reinterpret_cast<C11Words4*>(table)[tid] = t;
    C11For<kParts>([&](auto i) { xl[i * 256 + tid] = xv[i]; });
  }
  __syncthreads();
  if (unit >= units)
    return;
  load_streams(header);
  if (after < units)
    later = claim();
#pragma unroll 1
  while (true) {
    float sum_a[tokens];
    float sum_b[tokens];
    C11For<tokens>([&](auto t) { sum_a[t] = sum_b[t] = 0.0f; });
    // f(t, the four inputs of token t's step s).
    const auto inputs = [&](unsigned s, auto&& f) {
      C11For<tokens>([&](auto t) {
        const unsigned at = t.value * kXSteps + s;
        if constexpr (kHeldSteps != 0 && t.value == tokens - 1) {
          if (at >= kLdsSteps) {
            const unsigned h = 4 * (at - kLdsSteps);
            f(t, C11Floats4{held[h], held[h + 1], held[h + 2], held[h + 3]});
            return;
          }
        }
        f(t, xl[at * 32 + lane]);
      });
    };
    // Two steps' inputs are requested together, ahead of the products: the
    // first ones arrive while the exponents are looked up.
    C11StepWords hi;
#pragma unroll 1
    for (unsigned s0 = 0; s0 < kC11Steps; s0 += kC11Unroll) {
      C11Floats4 xv[kC11Unroll][tokens];
      C11For<kC11Unroll>([&](auto i) {
        inputs(s0 + i, [&](auto t, C11Floats4 v) { xv[i][t] = v; });
      });
      C11For<kC11Unroll>([&](auto i) {
        C11Quad qa, qb;
        C11Next(a, b, table, codes_a[s0 + i], codes_b[s0 + i], qa, qb);
        const C11Values wa(qa);
        if constexpr (kChunks == 1) {
          const C11Values wb(qb);
          C11For<tokens>([&](auto t) {
            sum_a[t] = C11Fma4(sum_a[t], wa, xv[i][t]);
            sum_b[t] = C11Fma4(sum_b[t], wb, xv[i][t]);
          });
        } else {
          C11For<tokens>(
              [&](auto t) { sum_a[t] = C11Fma4(sum_a[t], wa, xv[i][t]); });
          // One sum over both chunks: the second one's weights wait for it.
          codes_b[s0 + i] = qb.lo;
          hi[s0 + i] = qb.hi;
        }
      });
    }
    if constexpr (kChunks == 2) {
#pragma unroll 1
      for (unsigned s0 = 0; s0 < kC11Steps; s0 += kC11Unroll) {
        C11Floats4 xv[kC11Unroll][tokens];
        C11For<kC11Unroll>([&](auto i) {
          inputs(s0 + i + kC11Steps,
                 [&](auto t, C11Floats4 v) { xv[i][t] = v; });
        });
        C11For<kC11Unroll>([&](auto i) {
          const C11Values wb(C11Quad{codes_b[s0 + i], hi[s0 + i]});
          C11For<tokens>(
              [&](auto t) { sum_a[t] = C11Fma4(sum_a[t], wb, xv[i][t]); });
        });
      }
    }
    const float scale_a = a.scale;
    const float scale_b = b.scale;
    const std::uint32_t done = unit;
    const bool more = after < units;
    if (more) {
      load_codes(next);
      load_streams(next);
      if (later < units)
        next = load_header(later);
    }
    C11For<tokens>([&](auto t) {
      float* const row = out + std::size_t{t.value} * m;
      const float total_a = WaveSum(sum_a[t]) * scale_a;
      if constexpr (kChunks == 1) {
        const float total_b = WaveSum(sum_b[t]) * scale_b;
        if (lane == 0) {
          row[2 * done] = total_a;
          row[2 * done + 1] = total_b;
        }
      } else if (lane == 0) {
        row[done] = total_a;
      }
    });
    if (!more)
      break;
    unit = after;
    after = later;
    if (after < units)
      later = claim();
  }
}

template<unsigned kChunks, unsigned tokens>
void LaunchC11(const C11Weights& w, const float* x, float* out,
               std::uint32_t* claims, std::uint32_t units, StepMark mark,
               hipStream_t stream) {
  static_assert(tokens <= C11MaxRows(kChunks * kC11ChunkK));
  const std::uint32_t blocks =
      std::min(tokens == 1 ? kC11Blocks : kC11RowsBlocks,
               (units + kC11Waves - 1) / kC11Waves);
  hipLaunchKernelGGL((SmallGemmC11Kernel<kChunks, tokens>), dim3(blocks),
                     dim3(kC11Threads), 0, stream, w, x, out, claims, units,
                     mark);
}

}  // namespace

bool SmallGemmC11(const C11Weights& w, const float* x, float* out,
                  std::uint32_t n_tokens, std::uint32_t m, std::uint32_t k,
                  std::uint32_t* claims, hipStream_t stream, StepMark mark) {
  const std::uint32_t chunks = k / kC11ChunkK;
  if (w.data == nullptr || claims == nullptr || n_tokens == 0 ||
      n_tokens > C11MaxRows(k) || m * chunks % 2 != 0 ||
      reinterpret_cast<std::uintptr_t>(x) % 16 != 0)
    return false;
  const std::uint32_t units = C11Units(m, k);
  switch (chunks * 16 + n_tokens) {
#define GUFO_C11(C, T)                                       \
  case C * 16 + T:                                           \
    LaunchC11<C, T>(w, x, out, claims, units, mark, stream); \
    return true;
    GUFO_C11(1, 1)
    GUFO_C11(1, 2)
    GUFO_C11(1, 3)
    GUFO_C11(1, 4)
    GUFO_C11(1, 5)
    GUFO_C11(1, 6)
    GUFO_C11(1, 7)
    GUFO_C11(1, 8)
    GUFO_C11(2, 1)
    GUFO_C11(2, 2)
    GUFO_C11(2, 3)
    GUFO_C11(2, 4)
#undef GUFO_C11
    default:
      return false;
  }
}

}  // namespace gufo::models::qwen4exp::rocm
