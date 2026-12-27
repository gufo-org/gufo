#include "src/models/embedding_gemma2/npu/encoder_cpu.hpp"

#include <stdexcept>

#if defined(__AVX512BF16__)

#include <algorithm>
#include <bit>
#include <cmath>
#include <deque>
#include <iterator>
#include <string>

#include "gufo/ext/families/qwen/npu/cpu_product.hpp"
#include "src/models/embedding_gemma2/loader.hpp"

namespace gufo::models::embedding_gemma2::npu {
namespace {

using gufo::npu::AlignedArray;
using gufo::npu::Bf16;
using gufo::npu::CpuTeam;
using gufo::npu::kBlockRows;
using gufo::npu::kPanel;
using gufo::npu::kVector;
using gufo::npu::Product;

// Threads for up to kFewRows rows, where more would save little and take more
// CPU time, and for more rows: at most one a core.
constexpr int kFewThreads = 8, kManyThreads = 16, kFewRows = 64;
// Blocks of rows per thread from which on each keeps its rows.
constexpr int kKeptBlocks = 2;

inline __m512 Load(const Bf16* x) {
  return _mm512_castsi512_ps(_mm512_slli_epi32(
      _mm512_cvtepu16_epi32(
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x))),
      16));
}

// `kRows` rows of a panel's product, as Product::Run. A function of its own:
// inlined, its loop is short of registers and takes half as many instructions
// again.
template<int kRows, int kVectors>
[[gnu::noinline]] void PanelKernel(const Bf16* w, const Bf16* x,
                                   std::ptrdiff_t in, float* y,
                                   std::ptrdiff_t stride) {
  __m512 sum[kRows][kVectors];
  for (auto& row : sum)
    for (auto& v : row)
      v = _mm512_setzero_ps();
  for (std::ptrdiff_t i = 0; i < in; i += 2) {
    __m512bh c[kVectors];
    for (int v = 0; v < kVectors; ++v)
      c[v] = __m512bh(_mm512_load_si512(w + 32 * v));
    w += 32 * kVectors;
    const Bf16* from = x + i;
    for (int r = 0; r < kRows; ++r) {
      int pair;
      std::memcpy(&pair, from, sizeof(pair));
      from += in;
      const __m512bh a = __m512bh(_mm512_set1_epi32(pair));
      for (int v = 0; v < kVectors; ++v)
        sum[r][v] = _mm512_dpbf16_ps(sum[r][v], c[v], a);
    }
  }
  for (int r = 0; r < kRows; ++r)
    for (int v = 0; v < kVectors; ++v)
      _mm512_storeu_ps(y + r * stride + v * kVector, sum[r][v]);
}

template<int kVectors>
void PanelRows(const Bf16* w, const Bf16* x, std::ptrdiff_t in, int rows,
               float* y, std::ptrdiff_t stride) {
  const auto step = [&]<int kRows>() {
    for (; rows >= kRows; rows -= kRows) {
      PanelKernel<kRows, kVectors>(w, x, in, y, stride);
      x += kRows * in;
      y += kRows * stride;
    }
  };
  step.template operator()<kBlockRows>();
  step.template operator()<4>();
  step.template operator()<2>();
  step.template operator()<1>();
}

// The outputs of panel `panel` for the rows from `x` on, at y[row * stride].
void PanelRows(const Product& p, int panel, const Bf16* x, int rows, float* y,
               std::ptrdiff_t stride) {
  const Bf16* w = p.weights.data + std::ptrdiff_t(panel) * kPanel * p.in;
  switch (std::min(kPanel, p.out - panel * kPanel) / kVector) {
    case 1:
      return PanelRows<1>(w, x, p.in, rows, y, stride);
    case 2:
      return PanelRows<2>(w, x, p.in, rows, y, stride);
    default:
      return PanelRows<3>(w, x, p.in, rows, y, stride);
  }
}

// gelu_pytorch_tanh: x (1 + tanh z) / 2 = x / (1 + e^-2z).
inline __m512 GeluTanh(__m512 x) {
  const __m512 cube = _mm512_mul_ps(_mm512_mul_ps(x, x), x);
  const __m512 z =
      _mm512_mul_ps(_mm512_fmadd_ps(cube, _mm512_set1_ps(0.044715f), x),
                    _mm512_set1_ps(-2.f * 0.7978845608028654f));
  return _mm512_div_ps(x,
                       _mm512_add_ps(_mm512_set1_ps(1.f), gufo::npu::Exp(z)));
}

// Rotary cos and sin, [position][head size / 2].
struct Rope {
  float theta;
  std::size_t half;
  AlignedArray<float> cos, sin;
  Rope(float t, std::size_t dim)
      : theta(t),
        half(dim / 2),
        cos(CpuEncoder::kMaxSequence * half),
        sin(CpuEncoder::kMaxSequence * half) {
    for (std::size_t i = 0; i < half; ++i) {
      const double inverse =
          std::pow(double(theta), -double(2 * i) / double(dim));
      for (std::size_t p = 0; p < CpuEncoder::kMaxSequence; ++p) {
        cos.data[p * half + i] = float(std::cos(double(p) * inverse));
        sin.data[p * half + i] = float(std::sin(double(p) * inverse));
      }
    }
  }
  void Rotate(float* head, std::size_t position) const {
    const float *c = cos.data + position * half,
                *s = sin.data + position * half;
    for (std::size_t i = 0; i < half; i += kVector) {
      const __m512 a = _mm512_loadu_ps(head + i),
                   b = _mm512_loadu_ps(head + half + i);
      const __m512 vc = _mm512_loadu_ps(c + i), vs = _mm512_loadu_ps(s + i);
      _mm512_storeu_ps(head + i, _mm512_fmsub_ps(a, vc, _mm512_mul_ps(b, vs)));
      _mm512_storeu_ps(head + half + i,
                       _mm512_fmadd_ps(b, vc, _mm512_mul_ps(a, vs)));
    }
  }
};

// The weights of the values' norm. Constant-initialized: code that runs when
// the program loads would need AVX-512 on every CPU, before Supported() is
// asked.
struct Ones {
  alignas(64) float data[1024]{};
  constexpr Ones() { std::ranges::fill(data, 1.f); }
};
constexpr Ones kOnes;

struct Layer {
  Product qkv, o, gate, up, down, ple_in, ple_gate, ple_proj;
  std::vector<float> input_norm, post_attn_norm, pre_ffn_norm, post_ffn_norm,
      q_norm, k_norm, ple_norm;
  float scalar;
  int heads, kv, dim;
  const Rope* rope;
};

struct Weights {
  const TensorStore& store;
  const Tensor& Find(const std::string& name) const {
    const Tensor* t = store.Find(std::string(kTextTensorPrefix) + name);
    if (!t || t->dtype != DType::kBF16)
      throw std::runtime_error("missing BF16 tensor " + name);
    return *t;
  }
  static float At(const Tensor& t, std::size_t i) {
    Bf16 v;
    std::memcpy(&v, t.data + i * 2, 2);
    return std::bit_cast<float>(std::uint32_t(v) << 16);
  }
  std::vector<float> Vector(const std::string& name) const {
    const Tensor& t = Find(name);
    std::vector<float> v(std::size_t(*t.NumElements()));
    for (std::size_t i = 0; i < v.size(); ++i)
      v[i] = At(t, i);
    return v;
  }
  // The outputs of one matrix after another's; `rows` from `first` on.
  Product Join(std::initializer_list<std::string> names, int first = 0,
               int rows = 0) const {
    std::vector<const Tensor*> parts;
    int out = 0;
    for (const std::string& name : names) {
      parts.push_back(&Find(name));
      out += int(parts.back()->shape[0]);
    }
    const int in = int(parts[0]->shape[1]);
    return Product(
        in, rows ? rows : out, 1,
        [&](int o, int i, int) {
          o += first;
          std::size_t part = 0;
          while (o >= int(parts[part]->shape[0]))
            o -= int(parts[part++]->shape[0]);
          return At(*parts[part],
                    std::size_t(o) * std::size_t(in) + std::size_t(i));
        },
        nullptr);
  }
};

}  // namespace

struct CpuEncoder::Impl {
  const TextConfig& config;
  const Bf16* embed;
  std::deque<Rope> ropes;
  std::vector<Layer> layers;
  std::vector<float> ple_norm, final_norm;
  Product projection;
  CpuTeam few{kFewThreads},
      many{std::clamp(CpuTeam::Allowed() / 2, kFewThreads, kManyThreads)};
  // Per row, kept across calls.
  std::size_t capacity{};
  std::vector<float> state, wide, own, side, out;
  std::vector<float> keys, values;  // [head][row][dim]
  std::vector<Bf16> first16, in16, wide16;
  // Of the texts whose layers are on the NPU, which run beside the others.
  struct Beside {
    CpuTeam team{std::clamp(CpuTeam::Allowed() / 2, kFewThreads, kManyThreads)};
    std::vector<Bf16> first16;
    std::vector<float> out;
  } beside;

  Impl(const TextConfig& c, const TensorStore& store)
      : config(c),
        embed(reinterpret_cast<const Bf16*>(
            Weights{store}.Find("embed_tokens.weight").data)),
        ple_norm(Weights{store}.Vector("ple.per_layer_projection_norm.weight")),
        final_norm(Weights{store}.Vector("norm.weight")),
        projection(Weights{store}.Join({"embedding_projection.weight"})) {
    const Weights w{store};
    for (std::uint32_t l = 0; l < c.num_hidden_layers; ++l) {
      const LayerGeometry& g = c.layers[l];
      const auto same = [&](const Rope& r) {
        return r.theta == g.rope_theta && r.half * 2 == g.head_dim;
      };
      auto rope = std::ranges::find_if(ropes, same);
      if (rope == ropes.end()) {
        ropes.emplace_back(g.rope_theta, g.head_dim);
        rope = std::prev(ropes.end());
      }
      const std::string p = "layers." + std::to_string(l) + ".";
      const int width = int(c.hidden_size_per_layer_input);
      layers.push_back(
          {w.Join({p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight",
                   p + "self_attn.v_proj.weight"}),
           w.Join({p + "self_attn.o_proj.weight"}),
           w.Join({p + "mlp.gate_proj.weight"}),
           w.Join({p + "mlp.up_proj.weight"}),
           w.Join({p + "mlp.down_proj.weight"}),
           w.Join({"ple.per_layer_model_projection.weight"}, int(l) * width,
                  width),
           w.Join({p + "ple_block.per_layer_input_gate.weight"}),
           w.Join({p + "ple_block.per_layer_projection.weight"}),
           w.Vector(p + "input_layernorm.weight"),
           w.Vector(p + "post_attention_layernorm.weight"),
           w.Vector(p + "pre_feedforward_layernorm.weight"),
           w.Vector(p + "post_feedforward_layernorm.weight"),
           w.Vector(p + "self_attn.q_norm.weight"),
           w.Vector(p + "self_attn.k_norm.weight"),
           w.Vector(p + "ple_block.post_per_layer_input_norm.weight"),
           w.Vector(p + "layer_scalar")[0],
           int(c.num_attention_heads),
           int(g.num_key_value_heads),
           int(g.head_dim),
           &*rope});
    }
  }

  // Thread t's rows. With many of them it keeps the same ones through every
  // step, products included, and so in its own cache.
  [[nodiscard]] static bool Keeps(const CpuTeam& team, int rows) {
    return rows >= kKeptBlocks * kBlockRows * team.size();
  }
  static void Rows(const CpuTeam& team, int t, int rows, int* begin, int* end) {
    if (!Keeps(team, rows)) {
      team.Part(t, rows, 1, begin, end);
      return;
    }
    constexpr int kUnit = kBlockRows / 2;
    team.Part(t, (rows + kUnit - 1) / kUnit, 1, begin, end);
    *begin *= kUnit;
    *end = std::min(rows, *end * kUnit);
  }

  // Thread t's part of a product, as calls of work(panel, first row, last
  // row): its rows, or blocks of rows by panels of outputs. Its rows' panels
  // begin at one of its own: threads that all took the same one next would
  // all wait for its weights.
  template<typename Work>
  static void Divide(const CpuTeam& team, int t, int panels, int rows,
                     const Work& work) {
    if (Keeps(team, rows)) {
      int first, last;
      Rows(team, t, rows, &first, &last);
      const int start = panels * t / team.size();
      for (int i = 0; i < panels; ++i)
        work((start + i) % panels, first, last);
      return;
    }
    const int blocks = (rows + kBlockRows - 1) / kBlockRows;
    int at, end;
    team.Part(t, blocks * panels, 1, &at, &end);
    while (at < end) {
      const int panel = at / blocks, block = at % blocks;
      const int last = std::min(blocks, block + end - at);
      work(panel, block * kBlockRows, std::min(rows, last * kBlockRows));
      at += last - block;
    }
  }
  static void Multiply(const CpuTeam& team, int t, const Product& p,
                       const Bf16* x, int rows, float* y) {
    const std::ptrdiff_t in = p.in, out = p.out;
    Divide(team, t, p.panels(), rows, [&](int panel, int first, int last) {
      PanelRows(p, panel, x + first * in, last - first,
                y + first * out + panel * kPanel, out);
    });
  }
  // y = gelu(x gate) (x up), whose factors stay in the cache.
  static void Feed(const CpuTeam& team, int t, const Layer& l, const Bf16* x,
                   int rows, Bf16* y) {
    const std::ptrdiff_t in = l.gate.in, out = l.gate.out;
    Divide(team, t, l.gate.panels(), rows, [&](int panel, int first, int last) {
      alignas(64) float gate[kBlockRows * kPanel], up[kBlockRows * kPanel];
      const int width = std::min(kPanel, int(out) - panel * kPanel);
      for (int r = first; r < last; r += kBlockRows) {
        const int count = std::min(kBlockRows, last - r);
        PanelRows(l.gate, panel, x + r * in, count, gate, kPanel);
        PanelRows(l.up, panel, x + r * in, count, up, kPanel);
        for (int i = 0; i < count; ++i)
          for (int o = 0; o < width; o += kVector) {
            const int at = i * kPanel + o;
            gufo::npu::StoreBf16(
                y + (r + i) * out + panel * kPanel + o,
                _mm512_mul_ps(GeluTanh(_mm512_load_ps(gate + at)),
                              _mm512_load_ps(up + at)));
          }
      }
    });
  }

  // Rows [r, r + kRows) of one sequence [first, last) attend to it: their
  // queries in `wide`, the keys and values of a head next to each other in
  // `keys` and `values`.
  template<std::size_t kRows>
  void Attend(const Layer& l, std::size_t r, std::size_t first,
              std::size_t last, float* context) const {
    const std::size_t dim = std::size_t(l.dim), heads = std::size_t(l.heads),
                      kv = std::size_t(l.kv), n = last - first;
    const std::size_t stride = std::size_t(l.qkv.out);
    alignas(64) float weights[kRows][kMaxSequence + 3];
    for (std::size_t h = 0; h < heads; ++h) {
      const std::size_t group = h / (heads / kv);
      const float* const q = &wide[r * stride + h * dim];
      const float* const k = &keys[(group * capacity + first) * dim];
      const float* const v = &values[(group * capacity + first) * dim];
      // Four keys at a time; past the last one, whatever lies there.
      for (std::size_t i = 0; i < n; i += 4) {
        const float* at[4];
        for (std::size_t c = 0; c < 4; ++c)
          at[c] = k + std::min(i + c, n - 1) * dim;
        __m512 sum[kRows][4];
        for (auto& row : sum)
          for (auto& x : row)
            x = _mm512_setzero_ps();
        for (std::size_t j = 0; j < dim; j += kVector) {
          __m512 key[4];
          for (std::size_t c = 0; c < 4; ++c)
            key[c] = _mm512_loadu_ps(at[c] + j);
          for (std::size_t a = 0; a < kRows; ++a) {
            const __m512 x = _mm512_loadu_ps(q + a * stride + j);
            for (std::size_t c = 0; c < 4; ++c)
              sum[a][c] = _mm512_fmadd_ps(x, key[c], sum[a][c]);
          }
        }
        for (std::size_t a = 0; a < kRows; ++a)
          for (std::size_t c = 0; c < 4; ++c)
            weights[a][i + c] = _mm512_reduce_add_ps(sum[a][c]);
      }
      for (auto& row : weights) {
        const __m512 top = _mm512_set1_ps(*std::max_element(row, row + n));
        __m512 sum = _mm512_setzero_ps();
        for (std::size_t i = 0; i < n; i += kVector) {
          const __mmask16 used = n - i >= kVector
                                     ? __mmask16(0xFFFF)
                                     : __mmask16((1u << (n - i)) - 1);
          const __m512 e = _mm512_maskz_mov_ps(
              used, gufo::npu::Exp(_mm512_sub_ps(
                        _mm512_maskz_loadu_ps(used, row + i), top)));
          _mm512_mask_storeu_ps(row + i, used, e);
          sum = _mm512_add_ps(sum, e);
        }
        const __m512 inverse = _mm512_set1_ps(1.f / _mm512_reduce_add_ps(sum));
        for (std::size_t i = 0; i < n; i += kVector) {
          const __mmask16 used = n - i >= kVector
                                     ? __mmask16(0xFFFF)
                                     : __mmask16((1u << (n - i)) - 1);
          _mm512_mask_storeu_ps(
              row + i, used,
              _mm512_mul_ps(_mm512_maskz_loadu_ps(used, row + i), inverse));
        }
      }
      for (std::size_t j = 0; j < dim; j += 4 * kVector) {
        __m512 sum[kRows][4];
        for (auto& row : sum)
          for (auto& x : row)
            x = _mm512_setzero_ps();
        for (std::size_t i = 0; i < n; ++i) {
          __m512 value[4];
          for (std::size_t c = 0; c < 4; ++c)
            value[c] = _mm512_loadu_ps(v + i * dim + j + c * kVector);
          for (std::size_t a = 0; a < kRows; ++a) {
            const __m512 p = _mm512_set1_ps(weights[a][i]);
            for (std::size_t c = 0; c < 4; ++c)
              sum[a][c] = _mm512_fmadd_ps(p, value[c], sum[a][c]);
          }
        }
        for (std::size_t a = 0; a < kRows; ++a)
          for (std::size_t c = 0; c < 4; ++c)
            _mm512_storeu_ps(context + (a * heads + h) * dim + j + c * kVector,
                             sum[a][c]);
      }
    }
  }

  void Reserve(std::size_t rows) {
    if (rows <= capacity)
      return;
    capacity = rows;
    const std::size_t hidden = config.hidden_size,
                      inner = config.intermediate_size;
    state.resize(rows * hidden);
    side.resize(rows * hidden);
    own.resize(rows * hidden);
    std::size_t kept = 0, widest = 0;
    for (const LayerGeometry& g : config.layers)
      kept = std::max<std::size_t>(kept, g.num_key_value_heads * g.head_dim);
    for (const Layer& l : layers)
      widest = std::max(widest, std::size_t(l.qkv.out));
    wide.resize(rows * widest);
    keys.resize(rows * kept);
    values.resize(rows * kept);
    out.resize(rows * std::size_t(projection.out));
    first16.resize(rows * hidden);
    in16.resize(rows * hidden);
    wide16.resize(rows * inner);
  }

  // A token's scaled embedding.
  void Embed(std::uint32_t token, Bf16* x) const {
    const std::size_t hidden = config.hidden_size;
    const Bf16* from = embed + std::size_t(token) * hidden;
    const __m512 scale = _mm512_set1_ps(kEmbedScale);
    for (std::size_t i = 0; i < hidden; i += kVector)
      gufo::npu::StoreBf16(x + i, _mm512_mul_ps(Load(from + i), scale));
  }
  // A layer's own input: rmsnorm(x / sqrt(hidden)) folds the scale into eps.
  void OwnNorm(const float* x, float* line) const {
    gufo::npu::Norm(x, ple_norm.data(), int(config.hidden_size),
                    config.rms_norm_eps * float(config.hidden_size), line);
  }
  // The L2-normalized mean of rows of `out`.
  [[nodiscard]] std::vector<float> Pooled(const std::vector<float>& rows,
                                          std::size_t first,
                                          std::size_t last) const {
    const std::size_t dim = config.embedding_dim;
    std::vector<double> sum(dim);
    for (std::size_t r = first; r < last; ++r)
      for (std::size_t i = 0; i < dim; ++i)
        sum[i] += double(rows[r * std::size_t(projection.out) + i]);
    double power = 0;
    for (const double v : sum)
      power += v * v;
    const double inverse = power > 0 ? 1.0 / std::sqrt(power) : 0.0;
    std::vector<float> result(dim);
    for (std::size_t i = 0; i < dim; ++i)
      result[i] = float(sum[i] * inverse);
    return result;
  }

  void Encode(CpuTeam& team, std::span<const std::uint32_t> tokens,
              std::span<const std::size_t> starts,
              std::span<const std::size_t> sequence) {
    const std::size_t hidden = config.hidden_size,
                      inner = config.intermediate_size;
    const int n = int(hidden), rows = int(tokens.size());
    const float eps = config.rms_norm_eps;
    team.Run([&](int t) {
      int b, e;
      Rows(team, t, rows, &b, &e);
      alignas(64) float line[4096];
      const auto each = [&](auto&& body) {
        for (int r = b; r < e; ++r)
          body(std::size_t(r));
        team.Barrier();
      };
      const auto product = [&](const Product& p, const Bf16* x, float* y) {
        Multiply(team, t, p, x, rows, y);
      };
      // state = (state + norm(side)) scale
      const auto add = [&](std::size_t r, const std::vector<float>& norm,
                           float scale) {
        gufo::npu::Norm(&side[r * hidden], norm.data(), n, eps, line);
        float* x = &state[r * hidden];
        const __m512 s = _mm512_set1_ps(scale);
        for (int i = 0; i < n; i += kVector)
          _mm512_storeu_ps(
              x + i, _mm512_mul_ps(s, _mm512_add_ps(_mm512_loadu_ps(x + i),
                                                    _mm512_load_ps(line + i))));
      };
      const auto normed = [&](std::size_t r, const std::vector<float>& norm) {
        gufo::npu::Norm(&state[r * hidden], norm.data(), n, eps, line);
        gufo::npu::ToBf16(line, &in16[r * hidden], n);
      };

      each([&](std::size_t r) {
        Embed(tokens[r], &first16[r * hidden]);
        for (std::size_t i = 0; i < hidden; i += kVector)
          _mm512_storeu_ps(&state[r * hidden + i],
                           Load(&first16[r * hidden + i]));
        normed(r, layers[0].input_norm);
      });
      for (std::size_t at = 0; at < layers.size(); ++at) {
        const Layer& l = layers[at];
        const std::size_t dim = std::size_t(l.dim),
                          heads = std::size_t(l.heads), kv = std::size_t(l.kv);
        product(l.qkv, in16.data(), wide.data());
        team.Barrier();
        each([&](std::size_t r) {
          float* q = &wide[r * std::size_t(l.qkv.out)];
          const std::size_t position = r - starts[sequence[r]];
          for (std::size_t h = 0; h < heads + kv; ++h) {
            gufo::npu::Norm(q + h * dim,
                            h < heads ? l.q_norm.data() : l.k_norm.data(),
                            l.dim, eps, q + h * dim);
            l.rope->Rotate(q + h * dim, position);
          }
          for (std::size_t h = heads + kv; h < heads + 2 * kv; ++h)
            gufo::npu::Norm(q + h * dim, kOnes.data, l.dim, eps, q + h * dim);
          for (std::size_t h = 0; h < kv; ++h) {
            const std::size_t to = (h * capacity + r) * dim;
            std::copy_n(q + (heads + h) * dim, dim, &keys[to]);
            std::copy_n(q + (heads + kv + h) * dim, dim, &values[to]);
          }
        });
        alignas(64) float context[4 * 2048];
        const std::size_t width = heads * dim;
        for (std::size_t r = std::size_t(b); r < std::size_t(e);) {
          const std::size_t first = starts[sequence[r]],
                            last = starts[sequence[r] + 1];
          const std::size_t count =
              std::min(last, std::size_t(e)) - r >= 4 ? 4 : 1;
          if (count == 4)
            Attend<4>(l, r, first, last, context);
          else
            Attend<1>(l, r, first, last, context);
          for (std::size_t i = 0; i < count; ++i)
            gufo::npu::ToBf16(context + i * width, &wide16[(r + i) * width],
                              int(width));
          r += count;
        }
        team.Barrier();
        product(l.o, wide16.data(), side.data());
        team.Barrier();
        each([&](std::size_t r) {
          add(r, l.post_attn_norm, 1.f);
          normed(r, l.pre_ffn_norm);
        });
        Feed(team, t, l, in16.data(), rows, wide16.data());
        team.Barrier();
        product(l.down, wide16.data(), side.data());
        team.Barrier();
        each([&](std::size_t r) {
          add(r, l.post_ffn_norm, 1.f);
          gufo::npu::ToBf16(&state[r * hidden], &in16[r * hidden], n);
        });
        product(l.ple_gate, in16.data(), side.data());
        product(l.ple_in, first16.data(), own.data());
        team.Barrier();
        each([&](std::size_t r) {
          OwnNorm(&own[r * hidden], line);
          const float* g = &side[r * hidden];
          for (std::size_t i = 0; i < hidden; i += kVector)
            gufo::npu::StoreBf16(&in16[r * hidden + i],
                                 _mm512_mul_ps(GeluTanh(_mm512_loadu_ps(g + i)),
                                               _mm512_load_ps(line + i)));
        });
        product(l.ple_proj, in16.data(), side.data());
        team.Barrier();
        each([&](std::size_t r) {
          add(r, l.ple_norm, l.scalar);
          normed(r, at + 1 < layers.size() ? layers[at + 1].input_norm
                                           : final_norm);
        });
      }
      product(projection, in16.data(), out.data());
    });
  }
};

bool CpuEncoder::Supported() {
  return __builtin_cpu_supports("avx512f") &&
         __builtin_cpu_supports("avx512bw") &&
         __builtin_cpu_supports("avx512dq") &&
         __builtin_cpu_supports("avx512vl") &&
         __builtin_cpu_supports("avx512bf16") &&
         CpuTeam::Allowed() >= kFewThreads;
}

CpuEncoder::CpuEncoder(const TextConfig& config, const TensorStore& store)
    : impl_(std::make_unique<Impl>(config, store)) {}
CpuEncoder::~CpuEncoder() = default;

std::vector<std::vector<float>> CpuEncoder::Run(
    std::span<const std::uint32_t> tokens,
    std::span<const std::size_t> starts) {
  Impl& m = *impl_;
  std::vector<std::size_t> sequence(tokens.size());
  for (std::size_t q = 0; q + 1 < starts.size(); ++q) {
    if (starts[q + 1] - starts[q] > kMaxSequence)
      throw std::invalid_argument("the text is too long for the CPU encoder");
    std::fill(sequence.begin() + std::ptrdiff_t(starts[q]),
              sequence.begin() + std::ptrdiff_t(starts[q + 1]), q);
  }
  m.Reserve(tokens.size());
  CpuTeam& team = tokens.size() <= std::size_t(kFewRows) ? m.few : m.many;
  team.Session([&] { m.Encode(team, tokens, starts, sequence); });
  std::vector<std::vector<float>> result;
  for (std::size_t q = 0; q + 1 < starts.size(); ++q)
    result.push_back(m.Pooled(m.out, starts[q], starts[q + 1]));
  return result;
}

void CpuEncoder::Prepare(std::span<const std::int64_t> tokens,
                         std::span<const float* const> soft,
                         EncoderLayers& layers, int set, int first_layers,
                         const std::function<void()>& start) {
  Impl& m = *impl_;
  const std::size_t hidden = m.config.hidden_size;
  const int n = int(hidden);
  CpuTeam& team = m.beside.team;
  if (m.beside.first16.size() < tokens.size() * hidden)
    m.beside.first16.resize(tokens.size() * hidden);
  const auto embed = [&](int first, int last) {
    for (int b = first; b < last; b += kBlockRows) {
      Bf16* x = &m.beside.first16[std::size_t(b) * hidden];
      for (std::size_t r = 0; r < std::size_t(kBlockRows); ++r) {
        const std::int64_t token = tokens[std::size_t(b) + r];
        if (const float* given = soft[std::size_t(b) + r])
          gufo::npu::ToBf16(given, x + r * hidden, n);
        else if (token < 0)
          std::fill_n(x + r * hidden, hidden, Bf16{});
        else
          m.Embed(std::uint32_t(token), x + r * hidden);
      }
      layers.SetInput(set, b, reinterpret_cast<const std::uint16_t*>(x));
    }
  };
  const auto own = [&](int t, int layer, int end) {
    int first, last;
    team.Part(t, int(tokens.size()), kBlockRows, &first, &last);
    alignas(64) Bf16 rows[kBlockRows * 1024];
    alignas(64) float wide[kBlockRows * 1024], line[1024];
    if (layer == 0)
      embed(first, last);
    for (int l = layer; l < end; ++l)
      for (int b = first; b < last; b += kBlockRows) {
        const Product& p = m.layers[std::size_t(l)].ple_in;
        const std::ptrdiff_t offset = 0;
        p.Run(m.beside.first16.data(), &offset, b, b + kBlockRows, 0,
              p.panels(), [&](int row, int o, __m512 v) {
                _mm512_store_ps(wide + (row - b) * n + o, v);
              });
        for (int r = 0; r < kBlockRows; ++r) {
          m.OwnNorm(wide + r * n, line);
          gufo::npu::ToBf16(line, rows + r * n, n);
        }
        layers.SetOwnInput(set, l, b,
                           reinterpret_cast<const std::uint16_t*>(rows));
      }
  };
  const std::function<void(int)> before = [&](int t) {
    own(t, 0, first_layers);
  };
  const std::function<void(int)> rest = [&](int t) {
    own(t, first_layers, EncoderLayers::kLayers);
  };
  team.Session([&] {
    team.Run(before);
    if (start)
      start();
    if (first_layers < EncoderLayers::kLayers)
      team.Run(rest);
  });
}

std::vector<std::vector<float>> CpuEncoder::Collect(
    std::span<const EncoderLayers::Text> texts, const EncoderLayers& layers,
    int set) {
  Impl& m = *impl_;
  const int n = int(m.config.hidden_size),
            count =
                (texts.back().last + kBlockRows - 1) / kBlockRows * kBlockRows;
  CpuTeam& team = m.beside.team;
  if (const std::size_t size = std::size_t(count * m.projection.out);
      m.beside.out.size() < size)
    m.beside.out.resize(size);
  const std::function<void(int)> step = [&](int t) {
    int first, last;
    team.Part(t, count, kBlockRows, &first, &last);
    alignas(64) Bf16 rows[kBlockRows * 1024];
    alignas(64) float x[1024], line[1024];
    for (int b = first; b < last; b += kBlockRows) {
      layers.Output(set, b, reinterpret_cast<std::uint16_t*>(rows));
      for (int r = 0; r < kBlockRows; ++r) {
        for (int i = 0; i < n; i += kVector)
          _mm512_store_ps(x + i, Load(rows + r * n + i));
        gufo::npu::Norm(x, m.final_norm.data(), n, m.config.rms_norm_eps, line);
        gufo::npu::ToBf16(line, rows + r * n, n);
      }
      const std::ptrdiff_t offset = -std::ptrdiff_t(b) * n;
      const Product& p = m.projection;
      p.Run(rows, &offset, b, b + kBlockRows, 0, p.panels(),
            [&](int row, int o, __m512 v) {
              _mm512_storeu_ps(
                  &m.beside.out[std::size_t(row) * std::size_t(p.out)] + o, v);
            });
    }
  };
  team.Session([&] { team.Run(step); });
  std::vector<std::vector<float>> result;
  for (const EncoderLayers::Text& text : texts)
    result.push_back(m.Pooled(m.beside.out, std::size_t(text.first),
                              std::size_t(text.last)));
  return result;
}

}  // namespace gufo::models::embedding_gemma2::npu

#else  // no AVX-512 with BF16

namespace gufo::models::embedding_gemma2::npu {

struct CpuEncoder::Impl {};
bool CpuEncoder::Supported() {
  return false;
}
CpuEncoder::CpuEncoder(const TextConfig&, const TensorStore&) {
  throw std::logic_error("no CPU encoder on this platform");
}
CpuEncoder::~CpuEncoder() = default;
std::vector<std::vector<float>> CpuEncoder::Run(std::span<const std::uint32_t>,
                                                std::span<const std::size_t>) {
  return {};
}
void CpuEncoder::Prepare(std::span<const std::int64_t>,
                         std::span<const float* const>, EncoderLayers&, int,
                         int, const std::function<void()>&) {}
std::vector<std::vector<float>> CpuEncoder::Collect(
    std::span<const EncoderLayers::Text>, const EncoderLayers&, int) {
  return {};
}

}  // namespace gufo::models::embedding_gemma2::npu

#endif
