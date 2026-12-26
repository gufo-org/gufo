#include "src/models/qwen3_tts/npu/predictor_cpu.hpp"

// Built with AVX-512 only where CMake enables it; the stub below elsewhere.
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

#include "gufo/ext/families/qwen/npu/cpu_avx512.hpp"
#include "gufo/ext/families/qwen/npu/cpu_team.hpp"

namespace gufo::models::qwen3_tts::npu {
using namespace gufo::npu;
namespace {

constexpr int kBlock = 64;  // weights and inputs per scale
// How far ahead to fetch weights: a core then waits on many lines at once.
constexpr int kAhead = 8192;

float FromBf16(std::uint16_t h) {
  const std::uint32_t bits = std::uint32_t(h) << 16;
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

// int8 rows, one scale per 64 weights.
struct Matrix {
  int n, k;
  AlignedArray<std::int8_t> codes;
  std::vector<float> scales;
  Matrix(int outputs, int inputs)
      : n(outputs),
        k(inputs),
        codes(std::size_t(outputs) * inputs),
        scales(std::size_t(outputs) * inputs / kBlock) {}

  void SetRow(int row, const std::uint16_t* w) {
    for (int b = 0; b < k / kBlock; ++b) {
      const std::size_t at = std::size_t(row) * (k / kBlock) + b;
      float top = 0;
      for (int i = 0; i < kBlock; ++i)
        top = std::max(top, std::fabs(FromBf16(w[b * kBlock + i])));
      const float inverse = top > 0 ? 127.f / top : 0.f;
      for (int i = 0; i < kBlock; ++i)
        codes.data[at * kBlock + i] =
            std::int8_t(std::lrintf(FromBf16(w[b * kBlock + i]) * inverse));
      scales[at] = top / 127.f;
    }
  }
};

// Inputs as int16, one scale per 64 values.
struct alignas(64) Input {
  std::int16_t codes[3072];
  float scales[3072 / kBlock];
};

void Quantize(const float* x, int begin, int end, Input* out) {
  for (int b = begin / kBlock; b < end / kBlock; ++b) {
    const float* v = x + b * kBlock;
    __m512 top = _mm512_setzero_ps();
    for (int i = 0; i < kBlock; i += 16)
      top = _mm512_max_ps(top, _mm512_abs_ps(_mm512_loadu_ps(v + i)));
    const float t = _mm512_reduce_max_ps(top);
    const __m512 inverse = _mm512_set1_ps(t > 0 ? 32767.f / t : 0.f);
    out->scales[b] = t / 32767.f;
    for (int i = 0; i < kBlock; i += 16)
      _mm256_store_si256(
          reinterpret_cast<__m256i*>(out->codes + b * kBlock + i),
          _mm512_cvtepi32_epi16(_mm512_cvtps_epi32(
              _mm512_mul_ps(_mm512_loadu_ps(v + i), inverse))));
  }
}

// y[j][r] = row r times x[j] for rows [begin, end) and kRows inputs.
template<int kRows>
void Multiply(const Matrix& m, const Input* x, float* const* y, int begin,
              int end) {
  const int blocks = m.k / kBlock;
  for (int r = begin; r < end; ++r) {
    const std::int8_t* w = m.codes.data + std::size_t(r) * m.k;
    const float* s = m.scales.data() + std::size_t(r) * blocks;
    __m512 sum[kRows];
    for (auto& v : sum)
      v = _mm512_setzero_ps();
    for (int b = 0; b < blocks; ++b, w += kBlock) {
      _mm_prefetch(reinterpret_cast<const char*>(w + kAhead), _MM_HINT_T0);
      const __m512i lo = _mm512_cvtepi8_epi16(
          _mm256_load_si256(reinterpret_cast<const __m256i*>(w)));
      const __m512i hi = _mm512_cvtepi8_epi16(
          _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 32)));
      for (int j = 0; j < kRows; ++j) {
        const std::int16_t* c = x[j].codes + b * kBlock;
        __m512i dot = _mm512_dpwssd_epi32(_mm512_setzero_si512(), lo,
                                          _mm512_load_si512(c));
        dot = _mm512_dpwssd_epi32(dot, hi, _mm512_load_si512(c + 32));
        sum[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot),
                                 _mm512_set1_ps(s[b] * x[j].scales[b]), sum[j]);
      }
    }
    for (int j = 0; j < kRows; ++j)
      y[j][r] = _mm512_reduce_add_ps(sum[j]);
  }
}

}  // namespace

struct CpuPredictor::Impl {
  // One __m512 and one __mmask16 hold a row's attention scores.
  static_assert(kCapacity <= 16);
  static constexpr int kQ = kHeads * kHeadDim, kKv = kKvHeads * kHeadDim;

  struct Weights {
    Matrix qkv{kQ + 2 * kKv, kHidden}, o{kHidden, kQ}, gate{kInner, kHidden},
        up{kInner, kHidden}, down{kHidden, kInner};
    std::vector<float> input_norm, post_norm, q_norm, k_norm;
    std::vector<float> keys, values;  // [kv head][sequence][position][dim]
  };

  std::vector<std::unique_ptr<Weights>> layers;
  std::vector<std::unique_ptr<Matrix>> heads;
  std::vector<float> final_norm, cos_sin;  // [position][cos, sin]
  float eps;
  int vocabulary;
  CpuTeam few, many;
  CpuTeam* team{&few};  // of the current frame

  Impl(int threads, int batch_threads) : few(threads), many(batch_threads) {}

  static constexpr int kMaxRows = 2 * kSequences;
  // Shared scratch.
  alignas(64) float qkv[kMaxRows][kQ + 2 * kKv], mixed[kMaxRows][kQ],
      product[kMaxRows][kHidden], act[kMaxRows][kInner];
  Input mixed_in[kMaxRows], act_in[kMaxRows];

  // One Run, read by every thread: `rows` in all, `each` of a sequence.
  const float* x{};
  int rows{}, each{}, position{}, head{};
  float* logits{};

  // Reads a part of the weights once for all inputs, which come from a cache.
  static void Product(const Matrix& m, const Input* in, float* const* y,
                      int count, int begin, int end) {
    static constexpr auto kMultiply = [] {
      return []<int... kI>(std::integer_sequence<int, kI...>) {
        return std::array{&Multiply<kI + 1>...};
      }(std::make_integer_sequence<int, 8>());
    }();
    // As many rows as the second-level cache holds beside the inputs.
    const int part = count > 8 ? std::max(1, (256 << 10) / m.k) : end - begin;
    for (int b = begin; b < end; b += part)
      for (int j = 0; j < count; j += 8)
        kMultiply[std::size_t(std::min(count - j, 8) - 1)](
            m, in + j, y + j, b, std::min(end, b + part));
  }

  // Normalizes one head and rotates it by its position.
  void Rotate(float* v, const float* weight, int at) const {
    Norm(v, weight, kHeadDim, eps, v);
    constexpr int kHalf = kHeadDim / 2;
    const float* c = cos_sin.data() + std::size_t(at) * kHeadDim;
    for (int i = 0; i < kHalf; i += 16) {
      const __m512 a = _mm512_loadu_ps(v + i),
                   b = _mm512_loadu_ps(v + kHalf + i);
      const __m512 cs = _mm512_loadu_ps(c + i),
                   sn = _mm512_loadu_ps(c + kHalf + i);
      _mm512_storeu_ps(v + i, _mm512_fnmadd_ps(b, sn, _mm512_mul_ps(a, cs)));
      _mm512_storeu_ps(v + kHalf + i,
                       _mm512_fmadd_ps(a, sn, _mm512_mul_ps(b, cs)));
    }
  }

  // Where a sequence's entries of a kv head begin.
  static std::size_t CacheAt(int kv, int sequence) {
    return std::size_t(kv * kSequences + sequence) * kCapacity * kHeadDim;
  }

  // The kv head's two query heads of one row over its sequence's cache.
  void Attend(Weights& w, int row, int kv) {
    const int visible = position + row % each + 1;
    const float* keys = w.keys.data() + CacheAt(kv, row / each);
    const float* values = w.values.data() + CacheAt(kv, row / each);
    for (int h = 2 * kv; h < 2 * kv + 2; ++h) {
      const float* q = qkv[row] + h * kHeadDim;
      alignas(64) float s[16] = {};
      for (int p = 0; p < visible; ++p) {
        __m512 sum = _mm512_setzero_ps();
        for (int i = 0; i < kHeadDim; i += 16)
          sum = _mm512_fmadd_ps(_mm512_loadu_ps(q + i),
                                _mm512_loadu_ps(keys + p * kHeadDim + i), sum);
        s[p] = _mm512_reduce_add_ps(sum) * 0.08838834764831845f;
      }
      const __mmask16 live = __mmask16((1u << visible) - 1);
      const __m512 v = _mm512_load_ps(s);
      const __m512 e = _mm512_maskz_mov_ps(
          live, Exp(_mm512_sub_ps(
                    v, _mm512_set1_ps(_mm512_mask_reduce_max_ps(live, v)))));
      _mm512_store_ps(
          s, _mm512_mul_ps(e, _mm512_set1_ps(1.f / _mm512_reduce_add_ps(e))));
      for (int i = 0; i < kHeadDim; i += 16) {
        __m512 sum = _mm512_setzero_ps();
        for (int p = 0; p < visible; ++p)
          sum =
              _mm512_fmadd_ps(_mm512_set1_ps(s[p]),
                              _mm512_loadu_ps(values + p * kHeadDim + i), sum);
        _mm512_store_ps(mixed[row] + h * kHeadDim + i, sum);
      }
    }
  }

  // Every thread runs the same layers on its own copy of the residual rows
  // and its own part of each product.
  void Step(int t) {
    alignas(64) float residual[kMaxRows][kHidden], normed[kHidden],
        up[kMaxRows][kInner];
    alignas(64) Input in[kMaxRows];
    float *y[kMaxRows], *z[kMaxRows], *g[kMaxRows], *u[kMaxRows];
    for (int r = 0; r < rows; ++r)
      y[r] = qkv[r], z[r] = product[r], g[r] = act[r], u[r] = up[r];
    const int n = rows;
    for (int r = 0; r < n; ++r)
      std::memcpy(residual[r], x + r * kHidden, sizeof(residual[r]));
    const auto enter = [&](const std::vector<float>& weight) {
      for (int r = 0; r < n; ++r) {
        Norm(residual[r], weight.data(), kHidden, eps, normed);
        Quantize(normed, 0, kHidden, &in[r]);
      }
    };
    const auto add = [&] {
      for (int r = 0; r < n; ++r)
        for (int i = 0; i < kHidden; i += 16)
          _mm512_store_ps(residual[r] + i,
                          _mm512_add_ps(_mm512_load_ps(residual[r] + i),
                                        _mm512_load_ps(product[r] + i)));
    };
    int b, e;
    for (auto& layer : layers) {
      Weights& w = *layer;
      enter(w.input_norm);
      team->Part(t, w.qkv.n, 16, &b, &e);
      Product(w.qkv, in, y, n, b, e);
      team->Barrier();
      // A head of a sequence is the unit of work.
      team->Part(t, kKvHeads * (n / each), 1, &b, &e);
      for (int unit = b; unit < e; ++unit)
        for (int kv = unit % kKvHeads, r = unit / kKvHeads * each,
                 end = r + each;
             r < end; ++r) {
          const int at = position + r % each;
          for (int h = 2 * kv; h < 2 * kv + 2; ++h)
            Rotate(qkv[r] + h * kHeadDim, w.q_norm.data(), at);
          float* key = qkv[r] + kQ + kv * kHeadDim;
          Rotate(key, w.k_norm.data(), at);
          const std::size_t slot =
              CacheAt(kv, r / each) + std::size_t(at) * kHeadDim;
          std::memcpy(w.keys.data() + slot, key, kHeadDim * 4);
          std::memcpy(w.values.data() + slot, key + kKv, kHeadDim * 4);
          Attend(w, r, kv);
          Quantize(mixed[r], 2 * kv * kHeadDim, (2 * kv + 2) * kHeadDim,
                   &mixed_in[r]);
        }
      team->Barrier();
      team->Part(t, kHidden, 16, &b, &e);
      Product(w.o, mixed_in, z, n, b, e);
      team->Barrier();
      add();
      enter(w.post_norm);
      team->Part(t, kInner, kBlock, &b, &e);
      Product(w.gate, in, g, n, b, e);
      Product(w.up, in, u, n, b, e);
      for (int r = 0; r < n; ++r) {
        for (int i = b; i < e; i += 16)
          _mm512_store_ps(act[r] + i,
                          _mm512_mul_ps(Silu(_mm512_load_ps(act[r] + i)),
                                        _mm512_loadu_ps(up[r] + i)));
        Quantize(act[r], b, e, &act_in[r]);
      }
      team->Barrier();
      team->Part(t, kHidden, 16, &b, &e);
      Product(w.down, act_in, z, n, b, e);
      team->Barrier();
      add();
    }
    if (logits) {
      const int last = n / each;
      for (int q = 0; q < last; ++q) {
        Norm(residual[(q + 1) * each - 1], final_norm.data(), kHidden, eps,
             normed);
        Quantize(normed, 0, kHidden, &in[q]);
        y[q] = logits + std::size_t(q) * std::size_t(vocabulary);
      }
      team->Part(t, vocabulary, 16, &b, &e);
      Product(*heads[std::size_t(head)], in, y, last, b, e);
    }
  }
};

bool CpuPredictor::Supported() {
  return __builtin_cpu_supports("avx512f") &&
         __builtin_cpu_supports("avx512bw") &&
         __builtin_cpu_supports("avx512dq") &&
         __builtin_cpu_supports("avx512vl") &&
         __builtin_cpu_supports("avx512vnni") &&
         CpuTeam::Allowed() >= kMinThreads;
}

CpuPredictor::CpuPredictor(int layers, int heads, int vocabulary, float eps,
                           float theta, int threads)
    // Heads are the unit of work.
    : impl_(std::make_unique<Impl>(
          std::clamp(threads, 1, std::min(kKvHeads, CpuTeam::Allowed())),
          std::clamp(kBatchThreads, 1, std::max(1, CpuTeam::Allowed() / 2)))) {
  // Products split their rows in blocks of 16.
  if (layers < 1 || heads < 1 || vocabulary < 16 || vocabulary % 16 != 0)
    throw std::invalid_argument(
        "CpuPredictor: needs layers, heads and a vocabulary in blocks of 16");
  Impl& m = *impl_;
  m.eps = eps;
  m.vocabulary = vocabulary;
  for (int l = 0; l < layers; ++l)
    m.layers.push_back(std::make_unique<Impl::Weights>());
  for (int h = 0; h < heads; ++h)
    m.heads.push_back(std::make_unique<Matrix>(vocabulary, kHidden));
  for (int p = 0; p < kCapacity; ++p)
    for (const bool sine : {false, true})
      for (int i = 0; i < kHeadDim; i += 2) {
        const double a = p * std::pow(double(theta), -double(i) / kHeadDim);
        m.cos_sin.push_back(float(sine ? std::sin(a) : std::cos(a)));
      }
}

CpuPredictor::~CpuPredictor() = default;

void CpuPredictor::SetLayer(int layer, const Layer& s) {
  Impl::Weights& w = *impl_->layers.at(std::size_t(layer));
  const auto fill = [](Matrix& m, int first, int rows, const std::uint16_t* x) {
    for (int r = 0; r < rows; ++r)
      m.SetRow(first + r, x + std::size_t(r) * m.k);
  };
  fill(w.qkv, 0, Impl::kQ, s.q);
  fill(w.qkv, Impl::kQ, Impl::kKv, s.k);
  fill(w.qkv, Impl::kQ + Impl::kKv, Impl::kKv, s.v);
  fill(w.o, 0, kHidden, s.o);
  fill(w.gate, 0, kInner, s.gate);
  fill(w.up, 0, kInner, s.up);
  fill(w.down, 0, kHidden, s.down);
  w.input_norm.assign(s.input_norm, s.input_norm + kHidden);
  w.post_norm.assign(s.post_norm, s.post_norm + kHidden);
  w.q_norm.assign(s.q_norm, s.q_norm + kHeadDim);
  w.k_norm.assign(s.k_norm, s.k_norm + kHeadDim);
  w.keys.resize(Impl::CacheAt(kKvHeads, 0));
  w.values.resize(w.keys.size());
}

void CpuPredictor::SetHead(int head, const std::uint16_t* weights) {
  Matrix& m = *impl_->heads.at(std::size_t(head));
  for (int r = 0; r < m.n; ++r)
    m.SetRow(r, weights + std::size_t(r) * m.k);
}

void CpuPredictor::SetFinalNorm(const float* weights) {
  impl_->final_norm.assign(weights, weights + kHidden);
}

void CpuPredictor::Frame(int sequences, const std::function<void()>& body) {
  impl_->team = sequences < kMany ? &impl_->few : &impl_->many;
  impl_->team->Session(body);
}

void CpuPredictor::Run(const float* x, int sequences, int rows, int position,
                       int head, float* logits) {
  Impl& m = *impl_;
  // Checked before the other threads see the job, so a throw leaves them
  // waiting for the next one.
  if (sequences < 1 || sequences > kSequences || (rows != 1 && rows != 2) ||
      position < 0 || position + rows > kCapacity || head < 0 ||
      head >= int(m.heads.size()))
    throw std::out_of_range("CpuPredictor::Run: rows, position or head");
  m.x = x;
  m.rows = sequences * rows;
  m.each = rows;
  m.position = position;
  m.head = head;
  m.logits = logits;
  m.team->Run([&m](int t) { m.Step(t); });
}

}  // namespace gufo::models::qwen3_tts::npu

#else

#include <stdexcept>

namespace gufo::models::qwen3_tts::npu {

struct CpuPredictor::Impl {};
bool CpuPredictor::Supported() {
  return false;
}
CpuPredictor::CpuPredictor(int, int, int, float, float, int) {
  throw std::logic_error("no CPU code predictor on this platform");
}
CpuPredictor::~CpuPredictor() = default;
void CpuPredictor::SetLayer(int, const Layer&) {}
void CpuPredictor::SetHead(int, const std::uint16_t*) {}
void CpuPredictor::SetFinalNorm(const float*) {}
void CpuPredictor::Frame(int, const std::function<void()>&) {}
void CpuPredictor::Run(const float*, int, int, int, int, float*) {}

}  // namespace gufo::models::qwen3_tts::npu

#endif
