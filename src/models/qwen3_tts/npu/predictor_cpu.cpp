#include "src/models/qwen3_tts/npu/predictor_cpu.hpp"

#if defined(__linux__) && defined(__x86_64__)

#include <immintrin.h>
#include <sched.h>
#include <sys/mman.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace gufo::models::qwen3_tts::npu {
namespace {

constexpr int kBlock = 64;  // weights and inputs per scale

float FromBf16(std::uint16_t h) {
  const std::uint32_t bits = std::uint32_t(h) << 16;
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

// 2 MiB pages where the kernel allows them: a step touches every weight.
template<typename T>
struct HugeArray {
  T* data{};
  explicit HugeArray(std::size_t n) {
    constexpr std::size_t kPage = std::size_t(2) << 20;
    const std::size_t bytes = (n * sizeof(T) + kPage - 1) / kPage * kPage;
    data = static_cast<T*>(std::aligned_alloc(kPage, bytes));
    if (!data)
      throw std::bad_alloc();
    madvise(data, bytes, MADV_HUGEPAGE);
  }
  ~HugeArray() { std::free(data); }
  HugeArray(const HugeArray&) = delete;
  HugeArray& operator=(const HugeArray&) = delete;
};

// int8 rows, one scale per 64 weights.
struct Matrix {
  int n, k;
  HugeArray<std::int8_t> codes;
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

// y[j][r] = row r times x[j] for rows [begin, end) and 1 or 2 inputs.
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
      _mm_prefetch(reinterpret_cast<const char*>(w + 2048), _MM_HINT_T0);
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

__m512 Exp(__m512 x) {
  x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.f)),
                    _mm512_set1_ps(87.f));
  const __m512 n =
      _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504f)),
                           _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m512 r =
      _mm512_fnmadd_ps(n, _mm512_set1_ps(1.42860677e-6f),
                       _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693145752f), x));
  __m512 p = _mm512_set1_ps(1.98756912e-4f);
  for (const float c : {1.39304355e-3f, 8.33345205e-3f, 4.16664124e-2f,
                        1.66666672e-1f, 0.5f, 1.f, 1.f})
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(c));
  return _mm512_scalef_ps(p, n);
}

// out = x / rms(x) * weight over n values (a multiple of 16).
void Norm(const float* x, const float* weight, int n, float eps, float* out) {
  __m512 sum = _mm512_setzero_ps();
  for (int i = 0; i < n; i += 16) {
    const __m512 v = _mm512_loadu_ps(x + i);
    sum = _mm512_fmadd_ps(v, v, sum);
  }
  const __m512 inverse = _mm512_set1_ps(
      1.f / std::sqrt(_mm512_reduce_add_ps(sum) / float(n) + eps));
  for (int i = 0; i < n; i += 16)
    _mm512_storeu_ps(
        out + i, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + i), inverse),
                               _mm512_loadu_ps(weight + i)));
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
    std::vector<float> keys, values;  // [kv head][position][dim]
  };

  std::vector<std::unique_ptr<Weights>> layers;
  std::vector<std::unique_ptr<Matrix>> heads;
  std::vector<float> final_norm, cos_sin;  // [position][cos, sin]
  float eps;
  int vocabulary, threads;

  // Shared scratch, two rows each.
  alignas(64) float qkv[2][kQ + 2 * kKv], mixed[2][kQ], product[2][kHidden],
      act[2][kInner];
  Input mixed_in[2], act_in[2];

  // One Run, read by every thread.
  const float* x{};
  int rows{}, position{}, head{};
  float* logits{};

  std::vector<std::thread> team;
  std::mutex mutex;
  std::condition_variable wake, ended;
  const std::function<void()>* body{};
  std::exception_ptr error;
  bool stop{};
  std::uint64_t frame{}, finished{};
  alignas(64) std::atomic<std::uint64_t> job{0};
  alignas(64) std::atomic<bool> asleep{true};
  alignas(64) std::atomic<int> waiting{0};
  alignas(64) std::atomic<std::uint64_t> phase{0};

  void Barrier() {
    const std::uint64_t now = phase.load(std::memory_order_relaxed);
    if (waiting.fetch_add(1, std::memory_order_acq_rel) + 1 == threads) {
      waiting.store(0, std::memory_order_relaxed);
      phase.store(now + 1, std::memory_order_release);
      return;
    }
    while (phase.load(std::memory_order_acquire) == now)
      _mm_pause();
  }

  // This thread's part of n items, in steps of `unit`.
  void Part(int t, int n, int unit, int* begin, int* end) const {
    const int units = n / unit;
    *begin = units * t / threads * unit;
    *end = units * (t + 1) / threads * unit;
  }

  void Product(const Matrix& m, const Input* in, float* const* y, int begin,
               int end) const {
    if (rows == 2)
      Multiply<2>(m, in, y, begin, end);
    else
      Multiply<1>(m, in, y, begin, end);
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

  // The kv head's two query heads of one row over the cache.
  void Attend(Weights& w, int row, int kv) {
    const int visible = position + row + 1;
    const float* keys = w.keys.data() + kv * kCapacity * kHeadDim;
    const float* values = w.values.data() + kv * kCapacity * kHeadDim;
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
    alignas(64) float residual[2][kHidden], normed[kHidden];
    alignas(64) Input in[2];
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
      Part(t, w.qkv.n, 16, &b, &e);
      float* y[2] = {qkv[0], qkv[1]};
      Product(w.qkv, in, y, b, e);
      Barrier();
      Part(t, kKvHeads, 1, &b, &e);
      for (int kv = b; kv < e; ++kv)
        for (int r = 0; r < n; ++r) {
          const int at = position + r;
          for (int h = 2 * kv; h < 2 * kv + 2; ++h)
            Rotate(qkv[r] + h * kHeadDim, w.q_norm.data(), at);
          float* key = qkv[r] + kQ + kv * kHeadDim;
          Rotate(key, w.k_norm.data(), at);
          const std::size_t slot = std::size_t(kv * kCapacity + at) * kHeadDim;
          std::memcpy(w.keys.data() + slot, key, kHeadDim * 4);
          std::memcpy(w.values.data() + slot, key + kKv, kHeadDim * 4);
          Attend(w, r, kv);
          Quantize(mixed[r], 2 * kv * kHeadDim, (2 * kv + 2) * kHeadDim,
                   &mixed_in[r]);
        }
      Barrier();
      Part(t, kHidden, 16, &b, &e);
      float* z[2] = {product[0], product[1]};
      Product(w.o, mixed_in, z, b, e);
      Barrier();
      add();
      enter(w.post_norm);
      Part(t, kInner, kBlock, &b, &e);
      float up[2][kInner];
      float *g[2] = {act[0], act[1]}, *u[2] = {up[0], up[1]};
      Product(w.gate, in, g, b, e);
      Product(w.up, in, u, b, e);
      for (int r = 0; r < n; ++r) {
        for (int i = b; i < e; i += 16) {
          const __m512 v = _mm512_load_ps(act[r] + i);
          const __m512 d = _mm512_add_ps(
              _mm512_set1_ps(1.f), Exp(_mm512_sub_ps(_mm512_setzero_ps(), v)));
          _mm512_store_ps(
              act[r] + i,
              _mm512_div_ps(_mm512_mul_ps(v, _mm512_loadu_ps(up[r] + i)), d));
        }
        Quantize(act[r], b, e, &act_in[r]);
      }
      Barrier();
      Part(t, kHidden, 16, &b, &e);
      Product(w.down, act_in, z, b, e);
      Barrier();
      add();
    }
    if (logits) {
      Norm(residual[n - 1], final_norm.data(), kHidden, eps, normed);
      Quantize(normed, 0, kHidden, &in[0]);
      Part(t, vocabulary, 16, &b, &e);
      Multiply<1>(*heads[std::size_t(head)], in, &logits, b, e);
    }
    Barrier();
  }

  // The CPUs that share a last-level cache with CPU `cpu`, of those allowed.
  static cpu_set_t CacheGroup(int cpu, const cpu_set_t& allowed) {
    cpu_set_t out;
    CPU_ZERO(&out);
    const std::string path = "/sys/devices/system/cpu/cpu" +
                             std::to_string(cpu) +
                             "/cache/index3/shared_cpu_list";
    if (std::FILE* f = std::fopen(path.c_str(), "r")) {
      int a, b;
      while (std::fscanf(f, "%d", &a) == 1) {
        b = a;
        int c = std::fgetc(f);
        if (c == '-' && std::fscanf(f, "%d", &b) == 1)
          c = std::fgetc(f);
        for (int i = a; i <= b && i < CPU_SETSIZE; ++i)
          if (CPU_ISSET(i, &allowed))
            CPU_SET(i, &out);
        if (c != ',')
          break;
      }
      std::fclose(f);
    }
    return out;
  }

  // Joins the threads started so far.
  void Stop() noexcept {
    {
      std::lock_guard lock(mutex);
      stop = true;
    }
    asleep.store(true);
    wake.notify_all();
    for (auto& t : team)
      t.join();
    team.clear();
  }

  void Start() {
    cpu_set_t allowed;
    std::vector<cpu_set_t> groups;
    if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0)
      for (int c = 0; c < CPU_SETSIZE; ++c)
        if (CPU_ISSET(c, &allowed) &&
            std::none_of(groups.begin(), groups.end(),
                         [&](const cpu_set_t& g) { return CPU_ISSET(c, &g); }))
          groups.push_back(CacheGroup(c, allowed));
    for (int t = 0; t < threads; ++t)
      team.emplace_back([this, t, groups] {
        // Half of the threads on each CCD: each has its own path to memory.
        if (!groups.empty()) {
          const cpu_set_t& g = groups[std::size_t(t) * groups.size() / threads];
          if (CPU_COUNT(&g) > 0)
            sched_setaffinity(0, sizeof(g), &g);
        }
        std::uint64_t seen = 0, done = 0;
        for (;;) {
          {
            std::unique_lock lock(mutex);
            wake.wait(lock, [&] { return stop || frame != seen; });
            if (stop)
              return;
            seen = frame;
          }
          if (t == 0) {
            std::exception_ptr failure;
            try {
              (*body)();
            } catch (...) {
              failure = std::current_exception();
            }
            asleep.store(true, std::memory_order_release);
            std::lock_guard lock(mutex);
            error = failure;
            finished = seen;
            ended.notify_all();
            continue;
          }
          while (!asleep.load(std::memory_order_acquire)) {
            const std::uint64_t now = job.load(std::memory_order_acquire);
            if (now == done) {
              _mm_pause();
              continue;
            }
            done = now;
            Step(t);
          }
        }
      });
  }
};

bool CpuPredictor::Supported() {
  cpu_set_t allowed;
  return __builtin_cpu_supports("avx512vnni") &&
         __builtin_cpu_supports("avx512bw") &&
         sched_getaffinity(0, sizeof(allowed), &allowed) == 0 &&
         CPU_COUNT(&allowed) >= kThreads;
}

CpuPredictor::CpuPredictor(int layers, int heads, int vocabulary, float eps,
                           float theta, int threads)
    : impl_(std::make_unique<Impl>()) {
  // Products split their rows in blocks of 16.
  if (layers < 1 || heads < 1 || vocabulary < 16 || vocabulary % 16 != 0)
    throw std::invalid_argument(
        "CpuPredictor: needs layers, heads and a vocabulary in blocks of 16");
  Impl& m = *impl_;
  m.eps = eps;
  m.vocabulary = vocabulary;
  m.threads = std::clamp(threads, 1, kKvHeads);  // heads are the unit of work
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
  try {
    m.Start();
  } catch (...) {
    m.Stop();  // a thread failed to start: joinable threads must not leak
    throw;
  }
}

CpuPredictor::~CpuPredictor() {
  impl_->Stop();
}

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
  w.keys.resize(std::size_t(kKvHeads) * kCapacity * kHeadDim);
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

void CpuPredictor::Frame(const std::function<void()>& body) {
  Impl& m = *impl_;
  std::unique_lock lock(m.mutex);
  m.body = &body;
  m.asleep.store(false, std::memory_order_release);
  const std::uint64_t id = ++m.frame;
  m.wake.notify_all();
  m.ended.wait(lock, [&] { return m.finished == id; });
  if (m.error)
    std::rethrow_exception(std::exchange(m.error, nullptr));
}

void CpuPredictor::Run(const float* x, int rows, int position, int head,
                       float* logits) {
  Impl& m = *impl_;
  // Checked before the other threads see the job, so a throw leaves them
  // waiting for the next one.
  if ((rows != 1 && rows != 2) || position < 0 ||
      position + rows > kCapacity || head < 0 ||
      head >= int(m.heads.size()))
    throw std::out_of_range("CpuPredictor::Run: rows, position or head");
  m.x = x;
  m.rows = rows;
  m.position = position;
  m.head = head;
  m.logits = logits;
  m.job.fetch_add(1, std::memory_order_release);
  m.Step(0);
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
void CpuPredictor::Frame(const std::function<void()>&) {}
void CpuPredictor::Run(const float*, int, int, int, float*) {}

}  // namespace gufo::models::qwen3_tts::npu

#endif
