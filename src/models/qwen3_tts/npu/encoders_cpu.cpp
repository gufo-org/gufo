#include "src/models/qwen3_tts/npu/encoders_cpu.hpp"

#include <stdexcept>
#include <utility>

// Built with AVX-512 only where CMake enables it; the stub below elsewhere.
#if defined(__AVX512BF16__) && defined(__AVX512BW__)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

#include "gufo/ext/families/qwen/npu/cpu_product.hpp"
#include "gufo/ext/families/qwen/npu/cpu_team.hpp"

namespace gufo::models::qwen3_tts::npu {
using namespace gufo::npu;
namespace {

__m512 LoadBf16(const Bf16* x) {
  return _mm512_castsi512_ps(_mm512_slli_epi32(
      _mm512_cvtepu16_epi32(
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x))),
      16));
}
__m512 Round(__m512 v) {
  return _mm512_cvtpbh_ps(_mm512_cvtneps_pbh(v));
}
__m512 Relu(__m512 v) {
  return _mm512_max_ps(v, _mm512_setzero_ps());
}
// x above 0, e^x - 1 below.
__m512 Elu(__m512 x) {
  __m512 series = _mm512_set1_ps(1.f / 120);
  for (const float c : {1.f / 24, 1.f / 6, 0.5f, 1.f})
    series = _mm512_fmadd_ps(series, x, _mm512_set1_ps(c));
  // Near 0 the difference would lose the digits of x.
  const __mmask16 far =
      _mm512_cmp_ps_mask(x, _mm512_set1_ps(-0.1f), _CMP_LT_OQ);
  const __m512 below = _mm512_mask_sub_ps(_mm512_mul_ps(series, x), far, Exp(x),
                                          _mm512_set1_ps(1.f));
  return _mm512_mask_mov_ps(
      x, _mm512_cmp_ps_mask(x, _mm512_setzero_ps(), _CMP_LT_OQ), below);
}

int Threads() {
  return std::clamp(CpuTeam::Allowed() / 2, 1, 16);
}

std::vector<float> Get(const EncoderTensors& tensor, const std::string& name,
                       std::size_t values) {
  std::vector<float> v = tensor(name);
  if (v.size() != values)
    throw std::runtime_error("unexpected Qwen3-TTS encoder tensor " + name);
  return v;
}

// From a PyTorch Conv1d weight [out][in][taps].
Product Conv(const EncoderTensors& tensor, const std::string& name, int in,
             int out, int taps, bool bias = true) {
  const std::vector<float> w =
      Get(tensor, name + ".weight",
          std::size_t(in) * std::size_t(out) * std::size_t(taps));
  std::vector<float> b;
  if (bias)
    b = Get(tensor, name + ".bias", std::size_t(out));
  return Product(
      in, out, taps,
      [&](int o, int i, int j) {
        return w[(std::size_t(o) * std::size_t(in) + std::size_t(i)) *
                     std::size_t(taps) +
                 std::size_t(j)];
      },
      bias ? b.data() : nullptr);
}

// `past` rows, then the current ones.
struct Rows {
  int width, past, rows;
  AlignedArray<Bf16> data;
  Rows(int columns, int before, int now)
      : width(columns),
        past(before),
        rows(now),
        data(std::size_t(columns) * std::size_t(before + now)) {}
  [[nodiscard]] Bf16* Row(int r) const {
    return data.data + std::ptrdiff_t(past + r) * width;
  }
  void Clear(int from, int to) const { std::fill(Row(from), Row(to), Bf16(0)); }
  // The current rows become the past.
  void Advance() const {
    std::memmove(Row(-past), Row(rows - past),
                 std::size_t(past) * std::size_t(width) * sizeof(Bf16));
  }
};

}  // namespace

bool CpuEncodersSupported() {
  return __builtin_cpu_supports("avx512f") &&
         __builtin_cpu_supports("avx512bw") &&
         __builtin_cpu_supports("avx512dq") &&
         __builtin_cpu_supports("avx512vl") &&
         __builtin_cpu_supports("avx512bf16");
}

struct CpuSpeechEncoder::Impl {
  // Four levels of a residual unit and a strided convolution, a transformer at
  // 25 Hz and a convolution that halves its rows.
  static constexpr int kLevels = 4,
                       kChannels[kLevels + 1] = {64, 128, 256, 512, 1024},
                       kStrides[kLevels] = {4, 5, 6, 8};
  static constexpr int kFirstTaps = 7, kLayers = 8, kHidden = 512,
                       kInner = 2048, kCode = 256, kCodebook = 2048;
  // The convolutions run over this many of their output rows at a time.
  static constexpr int kChunk = 8;

  struct Level {
    Product enter, narrow, widen;
    // The inputs of `narrow` and of the next level.
    Rows unit, next;
  };
  struct Layer {
    std::vector<float> norm1, bias1, norm2, bias2, attention_scale, mlp_scale;
    Product qkv, o, up, down;
  };

  Transformer shape;
  std::vector<std::vector<float>> codebooks;
  std::vector<Level> levels;
  Product enter_last, last, downsample, semantic, acoustic;
  Rows last_rows{kChannels[kLevels], 2, kChunk};
  std::vector<Layer> layers;
  std::array<double, kHeadDim / 2> frequencies;
  AlignedArray<Bf16> current, middle;
  CpuTeam team{Threads()};

  // One Encode, read by every thread.
  const Bf16* samples{};
  std::array<int, kLevels + 1> total{};  // rows per level
  int chunk{};
  int tokens{};
  std::vector<float> hidden, qkv, semantic_rows, acoustic_rows;
  std::vector<Bf16> narrow, wide;
  std::vector<std::uint32_t> codes;

  static int ChunkRows(int level) {
    int rows = kChunk;
    for (int l = level; l < kLevels; ++l)
      rows *= kStrides[l];
    return rows;
  }
  static Product Strided(const EncoderTensors& t, const std::string& name,
                         int in, int out, int stride, bool bias = true) {
    Product p = Conv(t, name, in, out, 2 * stride, bias);
    p.stride = stride * in;
    return p;
  }
  static Level MakeLevel(const EncoderTensors& t, int l) {
    const std::string at = "encoder.layers.";
    const int n = kChannels[l], rows = ChunkRows(l);
    const std::string unit = at + std::to_string(3 * l + 1) + ".block.";
    auto enter = [&] {
      if (l != 0)
        return Strided(t, at + std::to_string(3 * l) + ".conv",
                       kChannels[l - 1], n, kStrides[l - 1]);
      // The samples have one channel: a row is a sample and those before it.
      const std::vector<float> w =
          Get(t, at + "0.conv.weight", std::size_t(n) * kFirstTaps);
      Product p(
          kFirstTaps + 1, n, 1,
          [&](int o, int i, int) {
            return i < kFirstTaps ? w[std::size_t(o * kFirstTaps + i)] : 0.f;
          },
          Get(t, at + "0.conv.bias", std::size_t(n)).data());
      p.stride = 1;
      return p;
    };
    return {enter(),
            Conv(t, unit + "1.conv", n, n / 2, 3),
            Conv(t, unit + "3.conv", n / 2, n, 1),
            {n, 2, rows},
            {n, kStrides[l], rows}};
  }

  Impl(const EncoderTensors& t, const Transformer& transformer,
       std::vector<std::vector<float>> books)
      : shape(transformer),
        codebooks(std::move(books)),
        enter_last(Strided(t, "encoder.layers.12.conv", kChannels[kLevels - 1],
                           kChannels[kLevels], kStrides[kLevels - 1])),
        last(Conv(t, "encoder.layers.14.conv", kChannels[kLevels], kHidden, 3)),
        downsample(Strided(t, "downsample.conv", kHidden, kHidden, 2, false)),
        semantic(Conv(t,
                      "quantizer.semantic_residual_vector_quantizer.input_proj",
                      kHidden, kCode, 1, false)),
        acoustic(Conv(t,
                      "quantizer.acoustic_residual_vector_quantizer.input_proj",
                      kHidden, kCode, 1, false)),
        current(std::size_t(ChunkRows(0)) * kChannels[0]),
        middle(std::size_t(ChunkRows(0)) * kChannels[0]) {
    for (int l = 0; l < kLevels; ++l)
      levels.push_back(MakeLevel(t, l));
    for (std::size_t i = 0; i < frequencies.size(); ++i)
      frequencies[i] =
          std::pow(double(shape.rope_theta), -double(2 * i) / kHeadDim);
    constexpr std::size_t kSquare = std::size_t(kHidden) * kHidden;
    for (int l = 0; l < kLayers; ++l) {
      const std::string p =
          "encoder_transformer.layers." + std::to_string(l) + ".";
      const std::vector<float> parts[3] = {
          Get(t, p + "self_attn.q_proj.weight", kSquare),
          Get(t, p + "self_attn.k_proj.weight", kSquare),
          Get(t, p + "self_attn.v_proj.weight", kSquare)};
      layers.push_back(
          {Get(t, p + "input_layernorm.weight", kHidden),
           Get(t, p + "input_layernorm.bias", kHidden),
           Get(t, p + "post_attention_layernorm.weight", kHidden),
           Get(t, p + "post_attention_layernorm.bias", kHidden),
           Get(t, p + "self_attn_layer_scale.scale", kHidden),
           Get(t, p + "mlp_layer_scale.scale", kHidden),
           Product(
               kHidden, 3 * kHidden, 1,
               [&](int o, int i, int) {
                 return parts[o / kHidden]
                             [std::size_t(o % kHidden * kHidden + i)];
               },
               nullptr),
           Conv(t, p + "self_attn.o_proj", kHidden, kHidden, 1, false),
           Conv(t, p + "mlp.fc1", kHidden, kInner, 1, false),
           Conv(t, p + "mlp.fc2", kInner, kHidden, 1, false)});
    }
  }

  // Row r reads the rows [r - before, ...] of x.
  template<typename Done>
  void Convolve(int t, const Product& p, const Bf16* x, int before, int rows,
                const Done& done) const {
    std::ptrdiff_t offsets[2 * 8];
    for (int j = 0; j < p.taps; ++j)
      offsets[j] = std::ptrdiff_t(j - before) * p.in;
    Multiply(team, t, p, x, offsets, rows, done);
  }

  // One chunk of the samples to rows of `hidden`.
  void Convolutions(int t) {
    int rows[kLevels + 1];
    for (int l = 0; l <= kLevels; ++l)
      rows[l] = std::clamp(total[std::size_t(l)] - chunk * ChunkRows(l), 0,
                           ChunkRows(l));
    // Past the end come zeros.
    if (t == 0)
      for (int l = 0; l < kLevels; ++l)
        levels[std::size_t(l)].next.Clear(rows[l], ChunkRows(l));
    team.Barrier();
    for (int l = 0; l <= kLevels; ++l) {
      const int n = kChannels[l];
      const bool end = l == kLevels;
      Bf16* const activated =
          (end ? last_rows : levels[std::size_t(l)].unit).Row(0);
      const auto enter = [&](int row, int o, __m512 v) {
        const std::ptrdiff_t at = std::ptrdiff_t(row) * n + o;
        v = Round(v);
        StoreBf16(current.data + at, v);
        StoreBf16(activated + at, Elu(v));
      };
      if (l == 0) {
        const std::ptrdiff_t none = 0;
        Multiply(team, t, levels[0].enter,
                 samples + std::ptrdiff_t(chunk) * ChunkRows(0), &none, rows[0],
                 enter);
      } else {
        Convolve(t, end ? enter_last : levels[std::size_t(l)].enter,
                 levels[std::size_t(l - 1)].next.Row(0), kStrides[l - 1],
                 rows[l], enter);
      }
      team.Barrier();
      if (end)
        break;
      const Level& level = levels[std::size_t(l)];
      Convolve(t, level.narrow, activated, 2, rows[l],
               [&](int row, int o, __m512 v) {
                 StoreBf16(middle.data + std::ptrdiff_t(row) * (n / 2) + o,
                           Elu(Round(v)));
               });
      team.Barrier();
      Convolve(
          t, level.widen, middle.data, 0, rows[l],
          [&](int row, int o, __m512 v) {
            const std::ptrdiff_t at = std::ptrdiff_t(row) * n + o;
            v = Round(_mm512_add_ps(LoadBf16(current.data + at), Round(v)));
            StoreBf16(level.next.Row(0) + at, Elu(v));
          });
      team.Barrier();
    }
    float* const to = hidden.data() + std::ptrdiff_t(chunk) * kChunk * kHidden;
    Convolve(t, last, last_rows.Row(0), 2, rows[kLevels],
             [&](int row, int o, __m512 v) {
               _mm512_storeu_ps(to + row * kHidden + o, Round(v));
             });
    team.Barrier();
    if (t == 0) {
      for (const Level& level : levels)
        level.unit.Advance(), level.next.Advance();
      last_rows.Advance();
    }
  }

  // hidden, normalized, in `narrow`.
  void Normalize(int t, const std::vector<float>& weight,
                 const std::vector<float>& bias) {
    int first, end;
    team.Part(t, tokens, 1, &first, &end);
    for (int r = first; r < end; ++r) {
      const float* x = hidden.data() + std::ptrdiff_t(r) * kHidden;
      __m512 sum = _mm512_setzero_ps(), squares = sum;
      for (int c = 0; c < kHidden; c += kVector)
        sum = _mm512_add_ps(sum, _mm512_loadu_ps(x + c));
      const __m512 mean = _mm512_set1_ps(_mm512_reduce_add_ps(sum) / kHidden);
      for (int c = 0; c < kHidden; c += kVector) {
        const __m512 v = _mm512_sub_ps(_mm512_loadu_ps(x + c), mean);
        squares = _mm512_fmadd_ps(v, v, squares);
      }
      const __m512 inverse = _mm512_set1_ps(
          1.f /
          std::sqrt(_mm512_reduce_add_ps(squares) / kHidden + shape.norm_eps));
      for (int c = 0; c < kHidden; c += kVector)
        StoreBf16(narrow.data() + std::ptrdiff_t(r) * kHidden + c,
                  _mm512_fmadd_ps(
                      _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(x + c), mean),
                                    inverse),
                      _mm512_loadu_ps(weight.data() + c),
                      _mm512_loadu_ps(bias.data() + c)));
    }
    team.Barrier();
  }

  void Rotate(int t) {
    int first, end;
    team.Part(t, tokens, 1, &first, &end);
    constexpr int kHalf = kHeadDim / 2;
    alignas(64) float c[kHalf], s[kHalf];
    for (int r = first; r < end; ++r) {
      for (int i = 0; i < kHalf; ++i) {
        const double angle = double(r) * frequencies[std::size_t(i)];
        c[i] = float(std::cos(angle)), s[i] = float(std::sin(angle));
      }
      float* row = qkv.data() + std::ptrdiff_t(r) * 3 * kHidden;
      for (int h = 0; h < 2 * kHeads; ++h, row += kHeadDim)
        for (int i = 0; i < kHalf; i += kVector) {
          const __m512 a = _mm512_loadu_ps(row + i),
                       b = _mm512_loadu_ps(row + kHalf + i);
          const __m512 cs = _mm512_load_ps(c + i), sn = _mm512_load_ps(s + i);
          _mm512_storeu_ps(
              row + i, Round(_mm512_fnmadd_ps(b, sn, _mm512_mul_ps(a, cs))));
          _mm512_storeu_ps(row + kHalf + i,
                           Round(_mm512_fmadd_ps(a, sn, _mm512_mul_ps(b, cs))));
        }
    }
    team.Barrier();
  }

  // Each token over the window before it, in `narrow`.
  void Attend(int t) {
    constexpr int kRows = 16, kStep = 3 * kHidden;
    std::vector<float> score(std::size_t(shape.window) + kVector);
    const int blocks = (tokens + kRows - 1) / kRows;
    // The first rows have fewer keys: the threads take turns.
    for (int item = t; item < blocks * kHeads; item += team.size()) {
      const int head = item % kHeads, begin = item / kHeads * kRows;
      const float* q = qkv.data() + head * kHeadDim;
      for (int r = begin; r < std::min(tokens, begin + kRows); ++r) {
        const int from = std::max(0, r + 1 - shape.window),
                  count = r + 1 - from;
        const float* query = q + std::ptrdiff_t(r) * kStep;
        const float* key = q + kHidden + std::ptrdiff_t(from) * kStep;
        float top = -INFINITY;
        for (int p = 0; p < count; ++p, key += kStep) {
          __m512 sum = _mm512_setzero_ps();
          for (int i = 0; i < kHeadDim; i += kVector)
            sum = _mm512_fmadd_ps(_mm512_loadu_ps(query + i),
                                  _mm512_loadu_ps(key + i), sum);
          score[std::size_t(p)] = _mm512_reduce_add_ps(sum) * 0.125f;
          top = std::max(top, score[std::size_t(p)]);
        }
        __m512 total_weight = _mm512_setzero_ps();
        for (int p = 0; p < count; p += kVector) {
          const __mmask16 live =
              count - p >= kVector ? 0xFFFF : __mmask16((1 << (count - p)) - 1);
          const __m512 e = _mm512_maskz_mov_ps(
              live,
              Exp(_mm512_sub_ps(_mm512_maskz_loadu_ps(live, score.data() + p),
                                _mm512_set1_ps(top))));
          _mm512_storeu_ps(score.data() + p, e);
          total_weight = _mm512_add_ps(total_weight, e);
        }
        const __m512 inverse =
            _mm512_set1_ps(1.f / _mm512_reduce_add_ps(total_weight));
        __m512 mixed[kHeadDim / kVector] = {};
        const float* value = q + 2 * kHidden + std::ptrdiff_t(from) * kStep;
        for (int p = 0; p < count; ++p, value += kStep)
          for (int i = 0; i < kHeadDim / kVector; ++i)
            mixed[i] =
                _mm512_fmadd_ps(_mm512_set1_ps(score[std::size_t(p)]),
                                _mm512_loadu_ps(value + i * kVector), mixed[i]);
        for (int i = 0; i < kHeadDim / kVector; ++i)
          StoreBf16(narrow.data() + std::ptrdiff_t(r) * kHidden +
                        head * kHeadDim + i * kVector,
                    _mm512_mul_ps(mixed[i], inverse));
      }
    }
    team.Barrier();
  }

  void Transform(int t) {
    const auto add = [&](const std::vector<float>& scale) {
      return [&](int row, int o, __m512 v) {
        float* at = hidden.data() + std::ptrdiff_t(row) * kHidden + o;
        _mm512_storeu_ps(at, Round(_mm512_fmadd_ps(
                                 Round(v), _mm512_loadu_ps(scale.data() + o),
                                 _mm512_loadu_ps(at))));
      };
    };
    for (const Layer& w : layers) {
      Normalize(t, w.norm1, w.bias1);
      Convolve(
          t, w.qkv, narrow.data(), 0, tokens, [&](int row, int o, __m512 v) {
            _mm512_storeu_ps(qkv.data() + std::ptrdiff_t(row) * 3 * kHidden + o,
                             Round(v));
          });
      team.Barrier();
      Rotate(t);
      Attend(t);
      Convolve(t, w.o, narrow.data(), 0, tokens, add(w.attention_scale));
      team.Barrier();
      Normalize(t, w.norm2, w.bias2);
      Convolve(t, w.up, narrow.data(), 0, tokens,
               [&](int row, int o, __m512 v) {
                 StoreBf16(wide.data() + std::ptrdiff_t(row) * kInner + o,
                           Gelu(Round(v)));
               });
      team.Barrier();
      Convolve(t, w.down, wide.data(), 0, tokens, add(w.mlp_scale));
      team.Barrier();
    }
    // The rows before the first and after the last repeat them.
    if (t == 0)
      for (int r = -2; r < tokens + 1; ++r)
        ToBf16(hidden.data() +
                   std::ptrdiff_t(std::clamp(r, 0, tokens - 1)) * kHidden,
               wide.data() + std::ptrdiff_t(r + 2) * kHidden, kHidden);
    team.Barrier();
    const int frames = (tokens + 1) / 2;
    Convolve(t, downsample, wide.data(), 0, frames,
             [&](int row, int o, __m512 v) {
               StoreBf16(narrow.data() + std::ptrdiff_t(row) * kHidden + o, v);
             });
    team.Barrier();
    const auto store = [&](std::vector<float>& to) {
      return [&](int row, int o, __m512 v) {
        _mm512_storeu_ps(to.data() + std::ptrdiff_t(row) * kCode + o, Round(v));
      };
    };
    Convolve(t, semantic, narrow.data(), 0, frames, store(semantic_rows));
    Convolve(t, acoustic, narrow.data(), 0, frames, store(acoustic_rows));
    team.Barrier();
    int first, end;
    team.Part(t, frames, 1, &first, &end);
    for (int f = first; f < end; ++f) {
      std::uint32_t* to = codes.data() + std::ptrdiff_t(f) * kGroups;
      float* residual = acoustic_rows.data() + std::ptrdiff_t(f) * kCode;
      to[0] = Nearest(semantic_rows.data() + std::ptrdiff_t(f) * kCode,
                      codebooks[0]);
      for (std::size_t g = 1; g < kGroups; ++g) {
        to[g] = Nearest(residual, codebooks[g]);
        for (int d = 0; d < kCode; d += kVector) {
          alignas(64) float entry[kVector];
          for (int i = 0; i < kVector; ++i)
            entry[i] = codebooks[g][std::size_t(d + i) * kCodebook + to[g]];
          _mm512_storeu_ps(residual + d,
                           Round(_mm512_sub_ps(_mm512_loadu_ps(residual + d),
                                               _mm512_load_ps(entry))));
        }
      }
    }
  }

  // The codebook entry [kCode][kCodebook] at the least distance, the first of
  // several.
  static std::uint32_t Nearest(const float* x, const std::vector<float>& book) {
    constexpr int kWide = 8 * kVector;
    alignas(64) float distance[kCodebook];
    for (int c = 0; c < kCodebook; c += kWide) {
      __m512 sum[8] = {};
      for (int d = 0; d < kCode; ++d) {
        const float* entry = book.data() + std::ptrdiff_t(d) * kCodebook + c;
        const __m512 v = _mm512_set1_ps(x[d]);
        for (int i = 0; i < 8; ++i) {
          const __m512 off =
              _mm512_sub_ps(v, _mm512_loadu_ps(entry + i * kVector));
          sum[i] = _mm512_fmadd_ps(off, off, sum[i]);
        }
      }
      for (int i = 0; i < 8; ++i)
        _mm512_store_ps(distance + c + i * kVector, sum[i]);
    }
    return std::uint32_t(std::min_element(distance, distance + kCodebook) -
                         distance);
  }

  std::vector<std::uint32_t> Encode(std::span<const float> x) {
    total[0] = int(x.size());
    for (std::size_t l = 0; l < kLevels; ++l)
      total[l + 1] = (total[l] + kStrides[l] - 1) / kStrides[l];
    tokens = total[kLevels];
    const std::size_t chunks = std::size_t((tokens + kChunk - 1) / kChunk);
    // The first row reads the samples before it.
    std::vector<Bf16> padded(chunks * std::size_t(ChunkRows(0)) +
                             2 * kFirstTaps);
    std::size_t i = 0;
    for (; i + kVector <= x.size(); i += kVector)
      StoreBf16(&padded[i + kFirstTaps - 1], _mm512_loadu_ps(&x[i]));
    if (i < x.size())
      _mm256_mask_storeu_epi16(
          &padded[i + kFirstTaps - 1], __mmask16((1 << (x.size() - i)) - 1),
          __m256i(_mm512_cvtneps_pbh(_mm512_maskz_loadu_ps(
              __mmask16((1 << (x.size() - i)) - 1), &x[i]))));
    samples = padded.data();
    for (const Level& level : levels)
      level.unit.Clear(-2, 0), level.next.Clear(-level.next.past, 0);
    last_rows.Clear(-2, 0);
    const std::size_t rows = chunks * kChunk;
    const std::size_t frames = std::size_t((tokens + 1) / 2);
    hidden.resize(rows * kHidden);
    qkv.resize(rows * 3 * kHidden);
    narrow.resize(rows * kHidden);
    wide.resize((rows + 3) * kInner);
    semantic_rows.resize(frames * kCode);
    acoustic_rows.resize(frames * kCode);
    codes.assign(frames * kGroups, 0);
    team.Session([&] {
      for (chunk = 0; chunk < int(chunks); ++chunk)
        team.Run([&](int t) { Convolutions(t); });
      team.Run([&](int t) { Transform(t); });
    });
    return std::move(codes);
  }
};

CpuSpeechEncoder::CpuSpeechEncoder(const EncoderTensors& tensor,
                                   const Transformer& transformer,
                                   std::vector<std::vector<float>> codebooks)
    : impl_(std::make_unique<Impl>(tensor, transformer, std::move(codebooks))) {
}
CpuSpeechEncoder::~CpuSpeechEncoder() = default;
std::vector<std::uint32_t> CpuSpeechEncoder::Encode(
    std::span<const float> samples) {
  return impl_->Encode(samples);
}

struct CpuSpeakerEncoder::Impl {
  static constexpr int kChannels = 512, kScale = 8, kWidth = kChannels / kScale,
                       kSqueeze = 128, kBlocks = 3,
                       kPooled = kBlocks * kChannels, kEmbedding = 2048;
  static constexpr float kEps = 1e-12f;
  struct Block {
    Product enter, leave, squeeze, excite;
    std::vector<Product> parts;
  };
  Product first, merge, attend_rows, attend_stats, attend, embed;
  std::vector<Block> blocks;
  CpuTeam team{Threads()};

  int rows{};
  std::vector<Bf16> padded, entered, split, joined, merged, tanh, one;
  std::vector<std::vector<Bf16>> outputs;  // of the first layer and the blocks
  std::vector<float> stats, constant, weights, pooled;

  static Block MakeBlock(const EncoderTensors& t, int b) {
    const std::string p = "blocks." + std::to_string(b + 1) + ".";
    Block block{Conv(t, p + "tdnn1.conv", kChannels, kChannels, 1),
                Conv(t, p + "tdnn2.conv", kChannels, kChannels, 1),
                Conv(t, p + "se_block.conv1", kChannels, kSqueeze, 1),
                Conv(t, p + "se_block.conv2", kSqueeze, kChannels, 1),
                {}};
    for (int i = 0; i + 1 < kScale; ++i)
      block.parts.push_back(
          Conv(t, p + "res2net_block.blocks." + std::to_string(i) + ".conv",
               kWidth, kWidth, 3));
    return block;
  }
  // The attention's first layer reads a row and the statistics of all rows,
  // whose part is the same for every row.
  static Product Attention(const EncoderTensors& t, bool of_stats) {
    const std::vector<float> w =
        Get(t, "asp.tdnn.conv.weight", std::size_t(kSqueeze) * 3 * kPooled);
    const std::vector<float> b = Get(t, "asp.tdnn.conv.bias", kSqueeze);
    return Product(
        of_stats ? 2 * kPooled : kPooled, kSqueeze, 1,
        [&](int o, int i, int) {
          return w[std::size_t(o * 3 * kPooled + (of_stats ? kPooled : 0) + i)];
        },
        of_stats ? b.data() : nullptr);
  }

  explicit Impl(const EncoderTensors& t)
      : first(Conv(t, "blocks.0.conv", kMels, kChannels, 5)),
        merge(Conv(t, "mfa.conv", kPooled, kPooled, 1)),
        attend_rows(Attention(t, false)),
        attend_stats(Attention(t, true)),
        attend(Conv(t, "asp.conv", kSqueeze, kPooled, 1)),
        embed(Conv(t, "fc", 2 * kPooled, kEmbedding, 1)),
        outputs(kBlocks + 1) {
    for (int b = 0; b < kBlocks; ++b)
      blocks.push_back(MakeBlock(t, b));
  }

  template<typename Done>
  void Multiply(int t, const Product& p, const Bf16* x, int n,
                const Done& done) {
    const std::ptrdiff_t none = 0;
    gufo::npu::Multiply(team, t, p, x, &none, n, done);
    team.Barrier();
  }
  // A convolution over `padded`, which has pad rows on both sides.
  template<typename Done>
  void Convolve(int t, const Product& p, int dilation, const Done& done) {
    std::ptrdiff_t offsets[5];
    for (int j = 0; j < p.taps; ++j)
      offsets[j] = std::ptrdiff_t(j) * dilation * p.in;
    gufo::npu::Multiply(team, t, p, padded.data(), offsets, rows, done);
    team.Barrier();
  }
  // Mirrors the rows at both ends of `padded`.
  void Reflect(int pad, int width) {
    const auto source = [&](int r) {
      while (rows > 1 && (r < 0 || r >= rows))
        r = r < 0 ? -r : 2 * rows - r - 2;
      return rows > 1 ? r : 0;
    };
    Bf16* const row = padded.data() + pad * width;
    for (int r = 1; r <= pad; ++r) {
      std::copy_n(row + std::ptrdiff_t(source(-r)) * width, width,
                  row - r * width);
      std::copy_n(row + std::ptrdiff_t(source(rows - 1 + r)) * width, width,
                  row + std::ptrdiff_t(rows - 1 + r) * width);
    }
  }
  // fn(first column, its 16) for this thread's columns.
  template<typename Fn>
  void Columns(int t, int n, const Fn& fn) {
    int from, to;
    team.Part(t, n, kVector, &from, &to);
    for (int c = from; c < to; c += kVector)
      fn(c);
    team.Barrier();
  }

  void RunBlock(int t, int b) {
    const Block& w = blocks[std::size_t(b)];
    const Bf16* input = outputs[std::size_t(b)].data();
    Bf16* output = outputs[std::size_t(b + 1)].data();
    const auto relu = [](Bf16* to, int width) {
      return [=](int row, int o, __m512 v) {
        StoreBf16(to + std::ptrdiff_t(row) * width + o, Relu(Round(v)));
      };
    };
    Multiply(t, w.enter, input, rows, relu(entered.data(), kChannels));
    const int dilation = b + 2;
    int from, to;
    team.Part(t, rows, 1, &from, &to);
    for (int s = 0; s < kScale; ++s) {
      Bf16* const in = padded.data() + dilation * kWidth;
      for (int r = from; r < to; ++r) {
        const Bf16* x =
            entered.data() + std::ptrdiff_t(r) * kChannels + s * kWidth;
        Bf16* done = split.data() + std::ptrdiff_t(r) * kChannels + s * kWidth;
        for (int c = 0; c < kWidth; c += kVector) {
          if (s == 0)
            StoreBf16(done + c, LoadBf16(x + c));
          else
            StoreBf16(in + std::ptrdiff_t(r) * kWidth + c,
                      s == 1 ? LoadBf16(x + c)
                             : _mm512_add_ps(LoadBf16(x + c),
                                             LoadBf16(done + c - kWidth)));
        }
      }
      team.Barrier();
      if (s == 0)
        continue;
      if (t == 0)
        Reflect(dilation, kWidth);
      team.Barrier();
      Convolve(t, w.parts[std::size_t(s - 1)], dilation,
               relu(split.data() + s * kWidth, kChannels));
    }
    Multiply(t, w.leave, split.data(), rows, relu(output, kChannels));
    Columns(t, kChannels, [&](int c) {
      __m512 sum = _mm512_setzero_ps();
      for (int r = 0; r < rows; ++r)
        sum = _mm512_add_ps(
            sum, LoadBf16(output + std::ptrdiff_t(r) * kChannels + c));
      StoreBf16(one.data() + c,
                _mm512_div_ps(sum, _mm512_set1_ps(float(rows))));
    });
    Multiply(t, w.squeeze, one.data(), 1, relu(tanh.data(), kSqueeze));
    Multiply(t, w.excite, tanh.data(), 1, [&](int, int o, __m512 v) {
      const __m512 unit = _mm512_set1_ps(1.f);
      _mm512_storeu_ps(
          constant.data() + o,
          _mm512_div_ps(
              unit, _mm512_add_ps(unit, Exp(_mm512_sub_ps(_mm512_setzero_ps(),
                                                          Round(v))))));
    });
    for (int r = from; r < to; ++r)
      for (int c = 0; c < kChannels; c += kVector) {
        Bf16* v = output + std::ptrdiff_t(r) * kChannels + c;
        const __m512 x = Round(_mm512_fmadd_ps(
            LoadBf16(v), _mm512_loadu_ps(&constant[std::size_t(c)]),
            LoadBf16(input + (v - output))));
        StoreBf16(v, x);
        // Beside those of the other blocks, for the layer that merges them.
        StoreBf16(
            joined.data() + std::ptrdiff_t(r) * kPooled + b * kChannels + c, x);
      }
    team.Barrier();
  }

  void Run(int t, const float* mel, float* embedding) {
    if (t == 0) {
      for (int r = 0; r < rows; ++r)
        ToBf16(mel + std::ptrdiff_t(r) * kMels,
               padded.data() + std::ptrdiff_t(r + 2) * kMels, kMels);
      Reflect(2, kMels);
    }
    team.Barrier();
    Convolve(t, first, 1, [&](int row, int o, __m512 v) {
      StoreBf16(outputs[0].data() + std::ptrdiff_t(row) * kChannels + o,
                Relu(Round(v)));
    });
    for (int b = 0; b < kBlocks; ++b)
      RunBlock(t, b);
    Multiply(t, merge, joined.data(), rows, [&](int row, int o, __m512 v) {
      StoreBf16(merged.data() + std::ptrdiff_t(row) * kPooled + o,
                Relu(Round(v)));
    });
    const __m512 count = _mm512_set1_ps(float(rows)),
                 eps = _mm512_set1_ps(kEps);
    const auto deviation = [&](__m512 variance) {
      return _mm512_sqrt_ps(_mm512_add_ps(Relu(variance), eps));
    };
    Columns(t, kPooled, [&](int c) {
      __m512 sum = _mm512_setzero_ps(), squares = sum;
      for (int r = 0; r < rows; ++r) {
        const __m512 v =
            LoadBf16(merged.data() + std::ptrdiff_t(r) * kPooled + c);
        sum = _mm512_add_ps(sum, v);
        squares = _mm512_fmadd_ps(v, v, squares);
      }
      const __m512 mean = _mm512_div_ps(sum, count);
      StoreBf16(one.data() + c, mean);
      StoreBf16(one.data() + kPooled + c,
                deviation(_mm512_fnmadd_ps(mean, mean,
                                           _mm512_div_ps(squares, count))));
    });
    Multiply(t, attend_stats, one.data(), 1, [&](int, int o, __m512 v) {
      _mm512_storeu_ps(constant.data() + o, v);
    });
    Multiply(
        t, attend_rows, merged.data(), rows, [&](int row, int o, __m512 v) {
          v = Relu(Round(
              _mm512_add_ps(v, _mm512_loadu_ps(&constant[std::size_t(o)]))));
          // tanh of what is not negative
          const __m512 unit = _mm512_set1_ps(1.f);
          const __m512 e = _mm512_add_ps(Exp(_mm512_add_ps(v, v)), unit);
          StoreBf16(tanh.data() + std::ptrdiff_t(row) * kSqueeze + o,
                    _mm512_sub_ps(unit, _mm512_div_ps(_mm512_set1_ps(2.f), e)));
        });
    Multiply(t, attend, tanh.data(), rows, [&](int row, int o, __m512 v) {
      _mm512_storeu_ps(weights.data() + std::ptrdiff_t(row) * kPooled + o,
                       Round(v));
    });
    // The weights of a channel's rows add up to 1.
    Columns(t, kPooled, [&](int c) {
      const auto at = [&](int r) {
        return weights.data() + std::ptrdiff_t(r) * kPooled + c;
      };
      __m512 top = _mm512_set1_ps(-INFINITY), sum = _mm512_setzero_ps();
      for (int r = 0; r < rows; ++r)
        top = _mm512_max_ps(top, _mm512_loadu_ps(at(r)));
      for (int r = 0; r < rows; ++r) {
        const __m512 e = Exp(_mm512_sub_ps(_mm512_loadu_ps(at(r)), top));
        _mm512_storeu_ps(at(r), e);
        sum = _mm512_add_ps(sum, e);
      }
      __m512 mean = _mm512_setzero_ps(), second = mean;
      for (int r = 0; r < rows; ++r) {
        const __m512 w = Round(_mm512_div_ps(_mm512_loadu_ps(at(r)), sum)),
                     v = LoadBf16(merged.data() + std::ptrdiff_t(r) * kPooled +
                                  c);
        const __m512 share = _mm512_mul_ps(w, v);
        mean = _mm512_add_ps(mean, share);
        second = _mm512_fmadd_ps(share, v, second);
      }
      StoreBf16(one.data() + c, mean);
      StoreBf16(one.data() + kPooled + c,
                deviation(_mm512_fnmadd_ps(mean, mean, second)));
    });
    Multiply(t, embed, one.data(), 1, [&](int, int o, __m512 v) {
      _mm512_storeu_ps(embedding + o, Round(v));
    });
  }

  std::vector<float> Encode(std::span<const float> mel) {
    rows = int(mel.size() / kMels);
    const std::size_t n = std::size_t(rows);
    padded.resize((n + 8) * std::max(kMels, kWidth));
    for (auto& out : outputs)
      out.resize(n * kChannels);
    entered.resize(n * kChannels);
    split.resize(n * kChannels);
    joined.resize(n * kPooled);
    merged.resize(n * kPooled);
    weights.resize(n * kPooled);
    tanh.resize(std::max<std::size_t>(n, 1) * kSqueeze);
    one.resize(2 * kPooled);
    constant.resize(kChannels);
    std::vector<float> embedding(kEmbedding);
    team.Session([&] {
      team.Run([&](int t) { Run(t, mel.data(), embedding.data()); });
    });
    return embedding;
  }
};

CpuSpeakerEncoder::CpuSpeakerEncoder(const EncoderTensors& tensor)
    : impl_(std::make_unique<Impl>(tensor)) {}
CpuSpeakerEncoder::~CpuSpeakerEncoder() = default;
std::vector<float> CpuSpeakerEncoder::Encode(std::span<const float> mel) {
  return impl_->Encode(mel);
}

}  // namespace gufo::models::qwen3_tts::npu

#else

namespace gufo::models::qwen3_tts::npu {

struct CpuSpeechEncoder::Impl {};
struct CpuSpeakerEncoder::Impl {};
bool CpuEncodersSupported() {
  return false;
}
CpuSpeechEncoder::CpuSpeechEncoder(const EncoderTensors&, const Transformer&,
                                   std::vector<std::vector<float>>) {
  throw std::logic_error("no CPU encoders on this platform");
}
CpuSpeechEncoder::~CpuSpeechEncoder() = default;
std::vector<std::uint32_t> CpuSpeechEncoder::Encode(std::span<const float>) {
  return {};
}
CpuSpeakerEncoder::CpuSpeakerEncoder(const EncoderTensors&) {
  throw std::logic_error("no CPU encoders on this platform");
}
CpuSpeakerEncoder::~CpuSpeakerEncoder() = default;
std::vector<float> CpuSpeakerEncoder::Encode(std::span<const float>) {
  return {};
}

}  // namespace gufo::models::qwen3_tts::npu

#endif
