#include "src/families/qwen/npu/qwen3_cpu_draft.hpp"

// Built with AVX-512 only where CMake enables it; the stub below elsewhere.
#if defined(__AVX512VNNI__) && defined(__AVX512VBMI__) && \
    defined(__AVX512BF16__) && defined(__GFNI__)

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

#include "src/families/qwen/npu/cpu_avx512.hpp"
#include "src/families/qwen/npu/cpu_team.hpp"
#include "src/families/qwen/npu/qwen3_weights.hpp"

namespace gufo::npu {
namespace {

using S = Qwen3WeightStreams;
constexpr Qwen3WeightFormat kFormat{3};
constexpr int kLayers = 28, kHidden = 2048, kFfn = 6144, kD = 128;
constexpr int kColumns = S::kColumns, kSlots = S::kSlots;
constexpr int kRows = Qwen3CpuDraft::kRows, kTail = Qwen3CpuDraft::kAhead;
constexpr int kBlock = 32;           // columns of a scale
constexpr std::size_t kEntry = 512;  // one position's k and v
constexpr float kEps = 1e-6f;
constexpr std::size_t kUnit = kFormat.Unit();

// Eight bits of a byte from others: `from[i]` for bit i, -1 for 0.
constexpr long long Bits(std::array<int, 8> from) {
  std::uint64_t m = 0;
  for (int i = 0; i < 8; ++i)
    if (from[std::size_t(i)] >= 0)
      m |= std::uint64_t(1) << (8 * (7 - i) + from[std::size_t(i)]);
  return static_cast<long long>(m);
}

// Values as int8, a scale per 32 and -7 times the sum of those.
struct alignas(64) Input {
  std::int8_t codes[kFfn];
  float scales[kFfn / kBlock];
  std::int32_t offsets[kFfn / kBlock];
  // The sum of squares of each column's part, for a norm.
  alignas(64) float squares[kColumns * 16];

  void Set(int at, const float* x, int n) {
    for (int b = at / kBlock; b < (at + n) / kBlock; ++b, x += kBlock) {
      const __m512 lo = _mm512_loadu_ps(x), hi = _mm512_loadu_ps(x + 16);
      const float top = _mm512_reduce_max_ps(
          _mm512_max_ps(_mm512_abs_ps(lo), _mm512_abs_ps(hi)));
      const __m512 inverse = _mm512_set1_ps(top > 0 ? 127.f / top : 0.f);
      const __m512i a = _mm512_cvtps_epi32(_mm512_mul_ps(lo, inverse)),
                    c = _mm512_cvtps_epi32(_mm512_mul_ps(hi, inverse));
      _mm256_store_si256(
          reinterpret_cast<__m256i*>(codes + b * kBlock),
          _mm256_set_m128i(_mm512_cvtsepi32_epi8(c), _mm512_cvtsepi32_epi8(a)));
      scales[b] = top / 127.f;
      offsets[b] = -7 * _mm512_reduce_add_epi32(_mm512_add_epi32(a, c));
    }
  }
  float Rms(int n) const {
    float sum = 0;
    for (int c = 0; c < kColumns; ++c)
      sum += squares[c * 16];
    return 1.f / std::sqrt(sum / float(n) + kEps);
  }
};

// The sums of eight output rows: lanes 2 r and 2 r + 1 are of row r.
struct alignas(64) Sums {
  float v[kRows][16];
};

void Reduce(const float* lanes, float* out, float by) {
  const __m512 v = _mm512_load_ps(lanes);
  const __m512 s = _mm512_add_ps(v, _mm512_movehdup_ps(v));
  const __m256 r = _mm512_castps512_ps256(_mm512_maskz_compress_ps(0x5555, s));
  _mm256_storeu_ps(out, _mm256_mul_ps(r, _mm256_set1_ps(by)));
}

// sums += the chunk's eight rows times columns [column, column + 256) of the
// inputs. Of a weight 16 s (2 c - 7), c a code and s its scale, it leaves the
// 16 out.
template<int kCount>
void AddChunk(const std::byte* chunk, const Input* const* x, int column,
              Sums* sums) {
  // Bytes [8 columns][8 rows] to [8 rows][2][4 columns].
  alignas(64) static constexpr auto kOrder = [] {
    std::array<std::uint8_t, 64> v{};
    for (int i = 0; i < 64; ++i)
      v[std::size_t(i)] = std::uint8_t((i & 7) * 8 + (i >> 3));
    return v;
  }();
  // A bf16 scale of row lane / 2 to the upper half of each lane.
  alignas(64) static constexpr auto kSpread = [] {
    std::array<std::array<std::uint16_t, 32>, 4> v{};
    for (int b = 0; b < 4; ++b)
      for (int i = 0; i < 32; ++i)
        v[std::size_t(b)][std::size_t(i)] = std::uint16_t(b * 8 + i / 4);
    return v;
  }();
  const __m512i order = _mm512_load_si512(kOrder.data());
  // Twice a code each. The first two of a byte's three fields are whole; the
  // last two vectors' bits share the third.
  const __m512i first = _mm512_set1_epi64(Bits({-1, 5, 6, 7, -1, -1, -1, -1})),
                second = _mm512_set1_epi64(Bits({-1, 2, 3, 4, -1, -1, -1, -1})),
                upper = _mm512_set1_epi64(Bits({-1, -1, 0, 1, -1, -1, -1, -1})),
                lower =
                    _mm512_set1_epi64(Bits({-1, 0, -1, -1, -1, -1, -1, -1})),
                top = _mm512_set1_epi64(Bits({-1, -1, -1, 1, -1, -1, -1, -1})),
                rest = _mm512_set1_epi64(Bits({-1, 0, 1, -1, -1, -1, -1, -1}));
  const std::byte* scales = chunk + 768;
  __m512 sum[kCount];
  for (int r = 0; r < kCount; ++r)
    sum[r] = _mm512_load_ps(sums->v[r]);
  for (int part = 0; part < 4; ++part, chunk += 192, column += 64) {
    const auto load = [&](int i) {
      return _mm512_permutexvar_epi8(order, _mm512_loadu_si512(chunk + 64 * i));
    };
    const auto bits = [](__m512i v, __m512i m) {
      return _mm512_gf2p8affine_epi64_epi8(v, m, 0);
    };
    const __m512i z0 = load(0), z1 = load(1), z2 = load(2);
    const __m512i w[8] = {bits(z0, first),
                          bits(z0, second),
                          bits(z1, first),
                          bits(z1, second),
                          bits(z2, first),
                          bits(z2, second),
                          _mm512_or_si512(bits(z0, upper), bits(z1, lower)),
                          _mm512_or_si512(bits(z1, top), bits(z2, rest))};
    for (int half = 0; half < 2; ++half) {
      const int b = column / kBlock + half;
      const __m512 scale = _mm512_castsi512_ps(_mm512_maskz_permutexvar_epi16(
          0xAAAAAAAA,
          _mm512_load_si512(kSpread[std::size_t(part * 2 + half) % 4].data()),
          _mm512_loadu_si512(scales + (part * 2 + half) / 4 * 64)));
      for (int r = 0; r < kCount; ++r) {
        const Input& in = *x[r];
        __m512i dot = _mm512_maskz_set1_epi32(0x5555, in.offsets[b]);
        for (int i = 0; i < 4; ++i)
          dot = _mm512_dpbusd_epi32(dot, w[half * 4 + i],
                                    _mm512_broadcastq_epi64(_mm_loadl_epi64(
                                        reinterpret_cast<const __m128i*>(
                                            in.codes + b * kBlock + 8 * i))));
        sum[r] = _mm512_fmadd_ps(
            _mm512_cvtepi32_ps(dot),
            _mm512_mul_ps(scale, _mm512_set1_ps(in.scales[b])), sum[r]);
      }
    }
  }
  for (int r = 0; r < kCount; ++r)
    _mm512_store_ps(sums->v[r], sum[r]);
}

constexpr auto kAdd =
    []<int... kCounts>(std::integer_sequence<int, kCounts...>) {
      return std::array{&AddChunk<kCounts + 1>...};
    }(std::make_integer_sequence<int, kRows>());

// One column's streams.
struct Stream {
  const std::byte* column;
  std::size_t bytes;

  // sums[slot][g] += a product's group g of every slot times the inputs, for
  // its `groups` groups of `across` units, after `units` units and `norms`
  // norms.
  void Add(int units, int norms, int across, int groups, const Input* const* x,
           int rows, Sums (*sums)[S::kHeadGroups]) const {
    const auto add = kAdd[rows - 1];
    std::size_t in = S::At(kFormat, units, norms);
    for (int u = 0; u < across * groups; ++u, in += kFormat.Unit()) {
      if (rows <= 2)
        Touch(in / S::kRecord, (in + kFormat.Unit()) / S::kRecord);
      for (int slot = 0; slot < kSlots; ++slot) {
        const std::size_t left = S::kRecord - in % S::kRecord;
        const std::byte* p = column + S::InColumn(slot, in);
        alignas(64) std::byte joined[kUnit];
        if (rows > 2)
          for (std::size_t i = 0; i < kUnit; i += 64)
            Fetch(column + S::InColumn(slot, in + i + 8192));
        if (left < kUnit) {  // it goes on in the slot's next record
          std::memcpy(joined, p, left);
          std::memcpy(joined + left, column + S::InColumn(slot, in + left),
                      kUnit - left);
          p = joined;
        }
        add(p, x, u / groups * kFormat.kColumns, &sums[slot][u % groups]);
      }
    }
  }
  // Memory is most of the time of a pass, and what limits it is how many lines
  // a core waits for at once. With few rows to multiply, most at once are loads
  // of the slots' next records in the order of their addresses, and prefetches
  // of later ones; with more, prefetches between the products (7.1 instead of
  // 8.7 ms for one row, 7.7 instead of 9.2 ms for four).
  void Touch(std::size_t record, std::size_t end) const {
    const std::size_t until = std::min(bytes, (end + 1) * kSlots * S::kRecord);
    for (std::size_t i = (record + 1) * kSlots * S::kRecord; i < until;
         i += 64) {
      asm volatile("" : : "x"(_mm512_load_si512(column + i)));
      Fetch(column + i + 12288);
    }
  }
  static void Fetch(const std::byte* p) {
    _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_NTA);
  }
  // out = x * (a norm's 64 weights of `slot`).
  void Weigh(int slot, int units, int norms, const float* x, float* out) const {
    const std::byte* p =
        column + S::InColumn(slot, S::At(kFormat, units, norms));
    for (int i = 0; i < 64; i += 16) {
      const __m512 w = _mm512_castsi512_ps(_mm512_slli_epi32(
          _mm512_cvtepu16_epi32(
              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 2 * i))),
          16));
      _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_loadu_ps(x + i), w));
    }
  }
};

// v = rope(v / rms(v) * weight): dimensions i and i + 64 turn together.
void Rotate(float* v, const float* weight, const std::uint16_t* rope) {
  Norm(v, weight, kD, kEps, v);
  const auto angle = [&](int part, int i) {  // [cos, sin][hi, lo][64]
    const auto load = [&](int at) {
      return _mm512_castsi512_ps(_mm512_slli_epi32(
          _mm512_cvtepu16_epi32(
              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rope + at))),
          16));
    };
    return _mm512_add_ps(load(part * 128 + i), load(part * 128 + 64 + i));
  };
  for (int i = 0; i < 64; i += 16) {
    const __m512 a = _mm512_loadu_ps(v + i), b = _mm512_loadu_ps(v + 64 + i);
    const __m512 c = angle(0, i), s = angle(1, i);
    _mm512_storeu_ps(v + i, _mm512_fnmadd_ps(b, s, _mm512_mul_ps(a, c)));
    _mm512_storeu_ps(v + 64 + i, _mm512_fmadd_ps(a, s, _mm512_mul_ps(b, c)));
  }
}

void ToBf16(const float* x, int n, std::byte* out) {
  for (int i = 0; i < n; i += 32)
    _mm512_storeu_si512(
        out + 2 * i, reinterpret_cast<__m512i>(_mm512_cvtne2ps_pbh(
                         _mm512_loadu_ps(x + i + 16), _mm512_loadu_ps(x + i))));
}

__m512bh LoadBf16(const std::byte* p) {
  return reinterpret_cast<__m512bh>(_mm512_loadu_si512(p));
}

}  // namespace

struct Qwen3CpuDraft::Impl {
  View view;
  int threads;
  CpuTeam team;
  std::function<void()> body;
  // Drafted positions' k and v: [layer][column][sequence][position % kTail].
  AlignedArray<std::byte> tail;

  std::span<const Row> rows;
  Input x[kRows], mixed[kRows], act[kRows];
  alignas(64) float residual[kRows][kHidden], hidden[kRows][kHidden];
  Result results[kRows];

  Impl(const View& v, int count)
      : view(v),
        threads(count),
        team(count),
        tail(std::size_t(kLayers) * kColumns * std::size_t(v.sequences) *
             kTail * kEntry) {}

  std::byte* Tail(int layer, int column, int sequence, int pos) {
    return tail.data +
           (std::size_t((layer * kColumns + column) * view.sequences +
                        sequence) *
                kTail +
            std::size_t(pos % kTail)) *
               kEntry;
  }

  // x = the column's part of the residuals times a norm's weights; with the
  // parts' squares every thread can then divide by the row's RMS.
  void Enter(const Stream& s, int c, int units, int norms) {
    for (std::size_t r = 0; r < rows.size(); ++r) {
      const float* from = residual[r] + c * 256;
      __m512 sum = _mm512_setzero_ps();
      for (int i = 0; i < 256; i += 16) {
        const __m512 v = _mm512_load_ps(from + i);
        sum = _mm512_fmadd_ps(v, v, sum);
      }
      x[r].squares[c * 16] = _mm512_reduce_add_ps(sum);
      alignas(64) float out[256];
      for (int j = 0; j < kSlots; ++j)
        s.Weigh(j, units, norms, from + j * 64, out + j * 64);
      x[r].Set(c * 256, out, 256);
    }
  }

  // Both query heads of KV head c over a row's positions.
  void Attend(int layer, int c, const Row& row, const float* queries,
              float* out) {
    const int n = row.pos + 1, held = std::min(row.held, n);
    const std::byte* cache = view.kv +
                             std::size_t(layer * kColumns + c) * view.kv_head +
                             std::size_t(row.sequence) * view.kv_sequence;
    const auto entry = [&](int p) {
      return p < held ? cache + std::size_t(p) * kEntry
                      : Tail(layer, c, row.sequence, p);
    };
    alignas(64) std::byte q[2][256];
    ToBf16(queries, kD, q[0]);
    ToBf16(queries + kD, kD, q[1]);
    static thread_local std::vector<float> scores[2];
    for (auto& s : scores)
      s.assign(std::size_t(n + 31) / 32 * 32,
               -std::numeric_limits<float>::infinity());
    float top[2] = {scores[0][0], scores[1][0]};
    for (int p = 0; p < n; ++p) {
      const std::byte* k = entry(p);
      _mm_prefetch(reinterpret_cast<const char*>(k + 4 * kEntry), _MM_HINT_T0);
      __m512 a = _mm512_setzero_ps(), b = a;
      for (int i = 0; i < 256; i += 64) {
        a = _mm512_dpbf16_ps(a, LoadBf16(q[0] + i), LoadBf16(k + i));
        b = _mm512_dpbf16_ps(b, LoadBf16(q[1] + i), LoadBf16(k + i));
      }
      scores[0][std::size_t(p)] = _mm512_reduce_add_ps(a);
      scores[1][std::size_t(p)] = _mm512_reduce_add_ps(b);
    }
    for (int h = 0; h < 2; ++h)
      for (int p = 0; p < n; ++p)
        top[h] = std::max(top[h], scores[h][std::size_t(p)]);
    const __m512 scale = _mm512_set1_ps(0.08838834764831845f);  // 1 / sqrt(D)
    float total[2] = {};
    for (int h = 0; h < 2; ++h) {
      __m512 sum = _mm512_setzero_ps();
      for (int p = 0; p < n; p += 16) {
        float* s = scores[h].data() + p;
        const __m512 e = Exp(_mm512_mul_ps(
            _mm512_sub_ps(_mm512_loadu_ps(s), _mm512_set1_ps(top[h])), scale));
        const __mmask16 live =
            n - p >= 16 ? __mmask16(0xFFFF) : __mmask16((1u << (n - p)) - 1);
        const __m512 v = _mm512_maskz_mov_ps(live, e);
        sum = _mm512_add_ps(sum, v);
        _mm512_storeu_ps(s, v);
      }
      total[h] = _mm512_reduce_add_ps(sum);
    }
    // Two positions at a time: their values side by side.
    alignas(64) static constexpr std::byte kZero[256] = {};
    __m512 acc[2][8] = {};
    for (int p = 0; p < n; p += 2) {
      const std::byte* v0 = entry(p) + 256;
      const std::byte* v1 = p + 1 < n ? entry(p + 1) + 256 : kZero;
      const auto pair = [&](int h) {
        const __m512 w =
            _mm512_castpd_ps(_mm512_set1_pd(_mm_cvtsd_f64(_mm_loadu_pd(
                reinterpret_cast<const double*>(scores[h].data() + p)))));
        const __m512bh both = _mm512_cvtne2ps_pbh(w, w);
        return _mm512_broadcastd_epi32(
            _mm512_castsi512_si128(reinterpret_cast<__m512i>(both)));
      };
      const __m512bh w0 = reinterpret_cast<__m512bh>(pair(0)),
                     w1 = reinterpret_cast<__m512bh>(pair(1));
      for (int i = 0; i < 4; ++i) {
        const __m512i a = _mm512_loadu_si512(v0 + 64 * i),
                      b = _mm512_loadu_si512(v1 + 64 * i);
        const auto lo = reinterpret_cast<__m512bh>(_mm512_unpacklo_epi16(a, b)),
                   hi = reinterpret_cast<__m512bh>(_mm512_unpackhi_epi16(a, b));
        acc[0][2 * i] = _mm512_dpbf16_ps(acc[0][2 * i], lo, w0);
        acc[0][2 * i + 1] = _mm512_dpbf16_ps(acc[0][2 * i + 1], hi, w0);
        acc[1][2 * i] = _mm512_dpbf16_ps(acc[1][2 * i], lo, w1);
        acc[1][2 * i + 1] = _mm512_dpbf16_ps(acc[1][2 * i + 1], hi, w1);
      }
    }
    // Unpacking took fours of each half in turn.
    const __m512i even = _mm512_setr_epi32(0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6,
                                           7, 20, 21, 22, 23),
                  odd = _mm512_setr_epi32(8, 9, 10, 11, 24, 25, 26, 27, 12, 13,
                                          14, 15, 28, 29, 30, 31);
    for (int h = 0; h < 2; ++h) {
      const __m512 by = _mm512_set1_ps(1.f / total[h]);
      for (int i = 0; i < 4; ++i) {
        const __m512 lo = acc[h][2 * i], hi = acc[h][2 * i + 1];
        _mm512_storeu_ps(
            out + h * kD + 32 * i,
            _mm512_mul_ps(_mm512_permutex2var_ps(lo, even, hi), by));
        _mm512_storeu_ps(
            out + h * kD + 32 * i + 16,
            _mm512_mul_ps(_mm512_permutex2var_ps(lo, odd, hi), by));
      }
    }
  }

  [[nodiscard]] Stream Head(int c) const {
    return {view.head + std::size_t(c) * view.head_column, view.head_column};
  }

  // A thread's part of ranking the head for given residuals.
  void Rank(int t) {
    int c0, c1;
    team.Part(t, kColumns, 1, &c0, &c1);
    for (int c = c0; c < c1; ++c) {
      for (std::size_t r = 0; r < rows.size(); ++r)
        std::memcpy(residual[r] + c * 256, rows[r].x + c * 256,
                    256 * sizeof(float));
      Enter(Head(c), c, 0, 0);
    }
    team.Barrier();
    Choose(c0, c1);
  }

  // A thread's columns [c0, c1) of every phase.
  void Step(int t) {
    const int n = int(rows.size());
    int c0, c1;
    team.Part(t, kColumns, 1, &c0, &c1);
    const Input *in[kRows], *mix[kRows], *ffn[kRows];
    float by[kRows];
    for (int r = 0; r < n; ++r)
      in[r] = &x[r], mix[r] = &mixed[r], ffn[r] = &act[r];
    const auto rms = [&] {
      for (int r = 0; r < n; ++r)
        by[r] = 16.f * x[r].Rms(kHidden);
    };
    const auto stream = [&](int c) {
      return Stream{view.layers + std::size_t(c) * view.layers_column,
                    view.layers_column};
    };
    alignas(64) Sums sums[kSlots][S::kHeadGroups];
    const auto clear = [&](int groups) {
      for (auto& slot : sums)
        for (int g = 0; g < groups; ++g)
          std::memset(slot[g].v, 0, std::size_t(n) * 64);
    };
    // The residuals plus a product of 64 rows per core.
    const auto add = [&](int c, float scale) {
      for (int r = 0; r < n; ++r)
        for (int j = 0; j < kSlots; ++j)
          for (int g = 0; g < 8; ++g) {
            float out[8];
            Reduce(sums[j][g].v[r], out, scale);
            float* to = residual[r] + c * 256 + j * 64 + g * 8;
            _mm256_storeu_ps(
                to, _mm256_add_ps(_mm256_loadu_ps(to), _mm256_loadu_ps(out)));
          }
    };
    for (int c = c0; c < c1; ++c) {
      for (int r = 0; r < n; ++r)
        std::memcpy(residual[r] + c * 256, rows[std::size_t(r)].x + c * 256,
                    256 * sizeof(float));
      Enter(stream(c), c, 0, 0);
    }
    team.Barrier();
    for (int l = 0; l < kLayers; ++l) {
      int units = l * S::kLayer, norms = 2 * l + 1;
      rms();
      for (int c = c0; c < c1; ++c) {
        const Stream s = stream(c);
        clear(16);
        s.Add(units, norms, 8, 16, in, n, sums);
        alignas(64) float parts[kRows][kSlots][kD];  // two queries, k, v
        for (int r = 0; r < n; ++r) {
          const Row& row = rows[std::size_t(r)];
          auto& v = parts[r];
          for (int j = 0; j < kSlots; ++j)
            for (int g = 0; g < 16; ++g)
              Reduce(sums[j][g].v[r], v[j] + g * 8, by[r]);
          const std::uint16_t* rope = view.rope + std::size_t(row.pos) * 256;
          Rotate(v[0], view.q_norm + l * kD, rope);
          Rotate(v[1], view.q_norm + l * kD, rope);
          Rotate(v[2], view.k_norm + l * kD, rope);
          ToBf16(v[2], 2 * kD, Tail(l, c, row.sequence, row.pos));
        }
        for (int r = 0; r < n; ++r) {
          alignas(64) float out[256];
          Attend(l, c, rows[std::size_t(r)], parts[r][0], out);
          mixed[r].Set(c * 256, out, 256);
        }
      }
      team.Barrier();
      units += S::kQkv;
      for (int c = c0; c < c1; ++c) {
        const Stream s = stream(c);
        clear(8);
        s.Add(units, norms, 8, 8, mix, n, sums);
        add(c, 16.f);
        Enter(s, c, units + S::kOut, norms);
      }
      team.Barrier();
      units += S::kOut;
      ++norms;
      rms();
      for (int c = c0; c < c1; ++c) {
        const Stream s = stream(c);
        clear(48);
        s.Add(units, norms, 8, 48, in, n, sums);
        for (int r = 0; r < n; ++r)
          for (int j = 0; j < kSlots; ++j)
            for (int piece = 0; piece < 3; ++piece) {
              alignas(64) float gate[64], up[64];
              for (int g = 0; g < 8; ++g) {
                Reduce(sums[j][piece * 16 + 2 * g].v[r], gate + g * 8, by[r]);
                Reduce(sums[j][piece * 16 + 2 * g + 1].v[r], up + g * 8, by[r]);
              }
              for (int i = 0; i < 64; i += 16)
                _mm512_store_ps(gate + i,
                                _mm512_mul_ps(Silu(_mm512_load_ps(gate + i)),
                                              _mm512_load_ps(up + i)));
              act[r].Set((piece * S::kCores + c * kSlots + j) * 64, gate, 64);
            }
      }
      team.Barrier();
      units += S::kGateUp;
      for (int c = c0; c < c1; ++c) {
        const Stream s = stream(c);
        clear(8);
        s.Add(units, norms, 24, 8, ffn, n, sums);
        add(c, 16.f);
        if (l + 1 < kLayers)
          Enter(s, c, units + S::kDown, norms);
        else
          Enter(Head(c), c, 0, 0);
      }
      team.Barrier();
    }
    Choose(c0, c1);
  }

  std::span<const Result> Found() {
    for (std::size_t r = 0; r < rows.size(); ++r)
      results[r].hidden = hidden[r];
    return std::span(results).first(rows.size());
  }

  // The head's best rows for the residuals, which `Enter` took.
  void Choose(int c0, int c1) {
    const int n = int(rows.size());
    const Input* in[kRows];
    float by[kRows];
    for (int r = 0; r < n; ++r)
      in[r] = &x[r], by[r] = 16.f * x[r].Rms(kHidden);
    alignas(64) Sums sums[kSlots][S::kHeadGroups];
    const auto clear = [&](int groups) {
      for (auto& slot : sums)
        for (int g = 0; g < groups; ++g)
          std::memset(slot[g].v, 0, std::size_t(n) * 64);
    };
    for (int c = c0; c < c1; ++c) {
      const Stream s = Head(c);
      for (int r = 0; r < n; ++r) {
        for (int j = 0; j < kSlots; ++j)
          s.Weigh(j, 0, 0, residual[r] + c * 256 + j * 64,
                  hidden[r] + c * 256 + j * 64);
        for (int i = c * 256; i < (c + 1) * 256; ++i)
          hidden[r][i] *= by[r] / 16.f;
      }
      Candidate best[kRows][2];
      for (auto& b : best)
        b[0] = b[1] = {-1, -std::numeric_limits<float>::infinity()};
      constexpr int kGroups = S::kHeadGroups;
      for (int first = 0; first < view.head_groups; first += kGroups) {
        const int groups = std::min(kGroups, view.head_groups - first);
        clear(groups);
        s.Add(8 * first, 1, 8, groups, in, n, sums);
        for (int r = 0; r < n; ++r)
          for (int g = 0; g < groups; ++g)
            for (int j = 0; j < kSlots; ++j) {
              float out[8];
              Reduce(sums[j][g].v[r], out, by[r]);
              for (int o = 0; o < 8; ++o) {
                if (out[o] <= best[r][1].logit)
                  continue;
                const Candidate found{
                    ((first + g) * S::kCores + c * kSlots + j) * 8 + o, out[o]};
                if (out[o] > best[r][0].logit)
                  best[r][1] = best[r][0], best[r][0] = found;
                else
                  best[r][1] = found;
              }
            }
      }
      for (int r = 0; r < n; ++r)
        std::copy(best[r], best[r] + 2, results[r].best + 2 * c);
    }
  }
};

bool Qwen3CpuDraft::Supported() {
  return __builtin_cpu_supports("avx512f") &&
         __builtin_cpu_supports("avx512bw") &&
         __builtin_cpu_supports("avx512dq") &&
         __builtin_cpu_supports("avx512vl") &&
         __builtin_cpu_supports("avx512vbmi") &&
         __builtin_cpu_supports("avx512vnni") &&
         __builtin_cpu_supports("avx512bf16") &&
         __builtin_cpu_supports("gfni") && CpuTeam::Allowed() >= kColumns;
}

Qwen3CpuDraft::Qwen3CpuDraft(const View& view)
    : impl_(std::make_unique<Impl>(view, kColumns)) {}
Qwen3CpuDraft::~Qwen3CpuDraft() = default;

void Qwen3CpuDraft::Begin(std::function<void()> body) {
  impl_->body = std::move(body);
  impl_->team.Begin(impl_->body);
}
void Qwen3CpuDraft::Finish() {
  impl_->team.Finish();
}

std::span<const Qwen3CpuDraft::Result> Qwen3CpuDraft::Run(
    std::span<const Row> rows) {
  auto& m = *impl_;
  if (rows.empty() || rows.size() > std::size_t(kRows))
    throw std::invalid_argument("Qwen3CpuDraft: unsupported number of rows");
  for (const Row& r : rows)
    if (r.sequence < 0 || r.sequence >= m.view.sequences || r.held < 0 ||
        r.pos < r.held || r.pos - r.held >= kAhead)
      throw std::invalid_argument("Qwen3CpuDraft: positions out of range");
  m.rows = rows;
  m.team.Run([&m](int t) { m.Step(t); });
  return m.Found();
}

std::span<const Qwen3CpuDraft::Result> Qwen3CpuDraft::Rank(const float* states,
                                                           std::size_t count) {
  auto& m = *impl_;
  if (count == 0 || count > std::size_t(kRows))
    throw std::invalid_argument("Qwen3CpuDraft: unsupported number of rows");
  Row rows[kRows]{};
  for (std::size_t r = 0; r < count; ++r)
    rows[r].x = states + r * kHidden;
  m.rows = std::span(rows).first(count);
  m.team.Run([&m](int t) { m.Rank(t); });
  return m.Found();
}

}  // namespace gufo::npu

#else

#include <stdexcept>

namespace gufo::npu {

struct Qwen3CpuDraft::Impl {};
bool Qwen3CpuDraft::Supported() {
  return false;
}
Qwen3CpuDraft::Qwen3CpuDraft(const View&) {
  throw std::logic_error("no CPU drafts on this platform");
}
Qwen3CpuDraft::~Qwen3CpuDraft() = default;
void Qwen3CpuDraft::Begin(std::function<void()>) {}
void Qwen3CpuDraft::Finish() {}
std::span<const Qwen3CpuDraft::Result> Qwen3CpuDraft::Run(
    std::span<const Row>) {
  return {};
}
std::span<const Qwen3CpuDraft::Result> Qwen3CpuDraft::Rank(const float*,
                                                           std::size_t) {
  return {};
}

}  // namespace gufo::npu

#endif
