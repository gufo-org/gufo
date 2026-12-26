#include "src/models/embedding_gemma2/npu/patch_attention.hpp"

#include <stdexcept>

#if defined(__AVX512BF16__)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <functional>
#include <vector>

#include "gufo/ext/families/qwen/npu/cpu_product.hpp"

namespace gufo::models::embedding_gemma2::npu {
namespace {

using gufo::npu::AlignedArray;
using gufo::npu::Bf16;
using gufo::npu::CpuTeam;
using gufo::npu::kPanel;
using gufo::npu::kVector;

constexpr int kThreads = 16;  // at most one a core
constexpr int kQueries = 8;   // of the micro-kernel
constexpr int kD = int(PatchAttention::kDim);
constexpr int kH = int(PatchAttention::kHeads);
constexpr int kW = int(PatchAttention::kWidth);
constexpr int kTurned = kVector;  // pairs of channels a position rotates

inline __m512i Wide(const Bf16* x) {
  return _mm512_cvtepu16_epi32(
      _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x)));
}

// kRows rows of `x`, `stride` apart, times one panel of a matrix [pair of
// inputs][output][2], 16 kVectors outputs wide.
template<int kRows, int kVectors, typename Done>
inline void Panel(const Bf16* w, int in, const Bf16* x, std::ptrdiff_t stride,
                  const Done& done) {
  __m512 sum[kRows][kVectors];
  for (auto& row : sum)
    for (__m512& v : row)
      v = _mm512_setzero_ps();
  for (int i = 0; i < in; i += 2, w += 2 * kVector * kVectors) {
    __m512bh c[kVectors];
    for (int v = 0; v < kVectors; ++v)
      c[v] = __m512bh(_mm512_load_si512(w + 2 * kVector * v));
    for (int r = 0; r < kRows; ++r) {
      int pair;
      std::memcpy(&pair, x + r * stride + i, sizeof(pair));
      const __m512bh a = __m512bh(_mm512_set1_epi32(pair));
      for (int v = 0; v < kVectors; ++v)
        sum[r][v] = _mm512_dpbf16_ps(sum[r][v], c[v], a);
    }
  }
  for (int r = 0; r < kRows; ++r)
    for (int v = 0; v < kVectors; ++v)
      done(r, v * kVector, sum[r][v]);
}

}  // namespace

struct PatchAttention::Impl {
  CpuTeam team{std::min(CpuTeam::Allowed() / 2, kThreads)};
  int patches{}, keys_n{};  // and rounded up to a register
  int columns{};
  std::vector<float> turns[2];  // by column and by row: [position][cos | sin]
  std::size_t capacity{};
  std::vector<AlignedArray<Bf16>> held;    // queries, keys, values
  std::vector<AlignedArray<float>> rooms;  // a thread's scores and weights

  // [head][patch][kD]; [head][panel of keys][pair of channels][key][2];
  // [head][panel of channels][pair of keys][channel][2].
  [[nodiscard]] Bf16* Queries(int h) { return held[0].data + At(h); }
  [[nodiscard]] Bf16* Keys(int h) { return held[1].data + At(h); }
  [[nodiscard]] Bf16* Values(int h) { return held[2].data + At(h); }
  [[nodiscard]] std::size_t At(int h) const {
    return std::size_t(h) * std::size_t(keys_n) * kD;
  }

  // The first half of a head's channels turns by the patch's column, the other
  // by its row: 16 pairs (i, i + 16) each.
  void Rotate(float* head, int patch) const {
    for (int half = 0; half < 2; ++half, head += 2 * kTurned) {
      const float* turn =
          turns[half].data() +
          std::ptrdiff_t(half ? patch / columns : patch % columns) * 2 *
              kTurned;
      const __m512 c = _mm512_loadu_ps(turn), s = _mm512_loadu_ps(turn + 16);
      const __m512 a = _mm512_loadu_ps(head), b = _mm512_loadu_ps(head + 16);
      _mm512_storeu_ps(head, _mm512_fmsub_ps(a, c, _mm512_mul_ps(b, s)));
      _mm512_storeu_ps(head + 16, _mm512_fmadd_ps(b, c, _mm512_mul_ps(a, s)));
    }
  }

  // 16 patches from `first` on: their queries, and their keys and values as
  // the products read them.
  void Place(const Bf16* qkv, const float* q_norm, const float* k_norm,
             float eps, int first) {
    alignas(64) static constexpr auto kOnes = [] {
      std::array<float, std::size_t(kD)> ones{};
      ones.fill(1.f);
      return ones;
    }();
    alignas(64) float x[kD];
    alignas(64) Bf16 key[kVector][kD], value[kVector][kD];
    const int count = std::min(kVector, patches - first);
    for (int h = 0; h < kH; ++h) {
      for (int r = 0; r < kVector; ++r) {
        if (r >= count) {
          std::fill_n(key[r], kD, Bf16{});
          std::fill_n(value[r], kD, Bf16{});
          continue;
        }
        const Bf16* from =
            qkv + std::ptrdiff_t(first + r) * 3 * kW + std::ptrdiff_t(h) * kD;
        const auto normed = [&](int kind, const float* weights, Bf16* to) {
          for (int i = 0; i < kD; i += kVector)
            _mm512_store_ps(x + i, _mm512_castsi512_ps(_mm512_slli_epi32(
                                       Wide(from + kind * kW + i), 16)));
          gufo::npu::Norm(x, weights, kD, eps, x);
          if (kind < 2)
            Rotate(x, first + r);
          gufo::npu::ToBf16(x, to, kD);
        };
        normed(0, q_norm, Queries(h) + std::ptrdiff_t(first + r) * kD);
        normed(1, k_norm, key[r]);
        normed(2, kOnes.data(), value[r]);
      }
      const int panel = first / kPanel * kPanel;
      const int width = std::min(kPanel, keys_n - panel);
      Bf16* to = Keys(h) + std::ptrdiff_t(panel) * kD + 2 * (first - panel);
      const __m512i rows =
          _mm512_mullo_epi32(_mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7,
                                              6, 5, 4, 3, 2, 1, 0),
                             _mm512_set1_epi32(kD / 2));
      for (int i = 0; i < kD; i += 2, to += 2 * width)
        _mm512_store_si512(to, _mm512_i32gather_epi32(rows, &key[0][i], 4));
      for (int c = 0; c < kD; c += kVector) {
        const int at = c / kPanel * kPanel, wide = std::min(kPanel, kD - at);
        Bf16* out = Values(h) + std::ptrdiff_t(at) * keys_n +
                    std::ptrdiff_t(first) * wide + 2 * (c - at);
        for (int r = 0; r < kVector; r += 2, out += 2 * wide)
          _mm512_store_si512(
              out,
              _mm512_or_si512(Wide(value[r] + c),
                              _mm512_slli_epi32(Wide(value[r + 1] + c), 16)));
      }
    }
  }

  // kRows patches from `first` on attend with one head.
  template<int kRows>
  void Attend(int h, int first, float* scores, Bf16* weights, Bf16* context) {
    const Bf16* q = Queries(h) + std::ptrdiff_t(first) * kD;
    for (int o = 0; o < keys_n; o += kPanel) {
      const Bf16* k = Keys(h) + std::ptrdiff_t(o) * kD;
      const auto store = [&](int r, int i, __m512 v) {
        _mm512_store_ps(scores + std::ptrdiff_t(r) * keys_n + o + i, v);
      };
      switch (std::min(kPanel, keys_n - o) / kVector) {
        case 1:
          Panel<kRows, 1>(k, kD, q, kD, store);
          break;
        case 2:
          Panel<kRows, 2>(k, kD, q, kD, store);
          break;
        default:
          Panel<kRows, 3>(k, kD, q, kD, store);
      }
    }
    const __m512 none = _mm512_set1_ps(-1e30f);
    const __mmask16 past = __mmask16(0xFFFFu << (kVector - keys_n + patches));
    for (int r = 0; r < kRows; ++r) {
      float* row = scores + std::ptrdiff_t(r) * keys_n;
      float* last = row + keys_n - kVector;
      _mm512_store_ps(last,
                      _mm512_mask_mov_ps(_mm512_load_ps(last), past, none));
      __m512 top = none, sum = _mm512_setzero_ps();
      for (int i = 0; i < keys_n; i += kVector)
        top = _mm512_max_ps(top, _mm512_load_ps(row + i));
      top = _mm512_set1_ps(_mm512_reduce_max_ps(top));
      for (int i = 0; i < keys_n; i += kVector) {
        const __m512 e =
            gufo::npu::Exp(_mm512_sub_ps(_mm512_load_ps(row + i), top));
        _mm512_store_ps(row + i, e);
        sum = _mm512_add_ps(sum, e);
      }
      const __m512 inverse = _mm512_set1_ps(1.f / _mm512_reduce_add_ps(sum));
      for (int i = 0; i < keys_n; i += kVector)
        gufo::npu::StoreBf16(weights + std::ptrdiff_t(r) * keys_n + i,
                             _mm512_mul_ps(_mm512_load_ps(row + i), inverse));
    }
    const auto gather = [&]<int kVectors>(int at) {
      Panel<kRows, kVectors>(
          Values(h) + std::ptrdiff_t(at) * keys_n, keys_n, weights, keys_n,
          [&](int r, int i, __m512 v) {
            gufo::npu::StoreBf16(
                context + std::ptrdiff_t(first + r) * kW + h * kD + at + i, v);
          });
    };
    gather.template operator()<3>(0);
    gather.template operator()<1>(kPanel);
  }
};

bool PatchAttention::Supported() {
  return __builtin_cpu_supports("avx512f") &&
         __builtin_cpu_supports("avx512bw") &&
         __builtin_cpu_supports("avx512dq") &&
         __builtin_cpu_supports("avx512vl") &&
         __builtin_cpu_supports("avx512bf16") && CpuTeam::Allowed() >= kThreads;
}

PatchAttention::PatchAttention() : impl_(std::make_unique<Impl>()) {}
PatchAttention::~PatchAttention() = default;

void PatchAttention::Begin(std::size_t rows, std::size_t columns, float theta) {
  Impl& m = *impl_;
  m.columns = int(columns);
  m.patches = int(rows * columns);
  m.keys_n = (m.patches + kVector - 1) / kVector * kVector;
  if (m.capacity < std::size_t(m.keys_n)) {
    m.capacity = std::size_t(m.keys_n);
    m.held.clear();
    for (int i = 0; i < 3; ++i)
      m.held.emplace_back(m.capacity * std::size_t(kW));
    m.rooms.clear();
    for (int t = 0; t < m.team.size(); ++t)
      m.rooms.emplace_back(m.capacity * std::size_t(kQueries) * 3 / 2);
  }
  for (int half = 0; half < 2; ++half) {
    const std::size_t positions = half ? rows : columns;
    std::vector<float>& turns = m.turns[half];
    turns.resize(positions * 2 * std::size_t(kTurned));
    for (std::size_t p = 0; p < positions; ++p)
      for (std::size_t i = 0; i < std::size_t(kTurned); ++i) {
        const float a = float(p) * std::pow(theta, -float(i) / float(kTurned));
        turns[p * 2 * kTurned + i] = std::cos(a);
        turns[p * 2 * kTurned + kTurned + i] = std::sin(a);
      }
  }
}

void PatchAttention::Run(const std::uint16_t* qkv,
                         std::span<const float> q_norm,
                         std::span<const float> k_norm, float eps,
                         std::uint16_t* context) {
  Impl& m = *impl_;
  const int blocks = (m.patches + kQueries - 1) / kQueries;
  const std::function<void(int)> step = [&](int t) {
    int at, end;
    m.team.Part(t, m.keys_n / kVector, 1, &at, &end);
    for (; at < end; ++at)
      m.Place(qkv, q_norm.data(), k_norm.data(), eps, at * kVector);
    m.team.Barrier();
    float* scores = m.rooms[std::size_t(t)].data;
    Bf16* weights =
        reinterpret_cast<Bf16*>(scores + std::ptrdiff_t(kQueries) * m.keys_n);
    // One head after another, so that its keys and values stay in the cache.
    m.team.Part(t, kH * blocks, 1, &at, &end);
    for (; at < end; ++at) {
      const int h = at / blocks, first = at % blocks * kQueries;
      if (m.patches - first >= kQueries) {
        m.Attend<kQueries>(h, first, scores, weights, context);
      } else {
        for (int r = first; r < m.patches; ++r)
          m.Attend<1>(h, r, scores, weights, context);
      }
    }
  };
  m.team.Session([&] { m.team.Run(step); });
}

}  // namespace gufo::models::embedding_gemma2::npu

#else  // no AVX-512 with BF16

namespace gufo::models::embedding_gemma2::npu {

struct PatchAttention::Impl {};
bool PatchAttention::Supported() {
  return false;
}
PatchAttention::PatchAttention() {
  throw std::logic_error("no attention over patches on this CPU");
}
PatchAttention::~PatchAttention() = default;
void PatchAttention::Begin(std::size_t, std::size_t, float) {}
void PatchAttention::Run(const std::uint16_t*, std::span<const float>,
                         std::span<const float>, float, std::uint16_t*) {}

}  // namespace gufo::models::embedding_gemma2::npu

#endif
