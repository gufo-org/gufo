#include "src/models/qwen3_tts/npu/codec_cpu.hpp"

#include <stdexcept>
#include <utility>

// Built with AVX-512 only where CMake enables it; the stub below elsewhere.
#if defined(__AVX512BF16__) && defined(__AVX512BW__)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>

#include "gufo/ext/families/qwen/npu/cpu_product.hpp"
#include "gufo/ext/families/qwen/npu/cpu_team.hpp"

namespace gufo::models::qwen3_tts::npu {
using namespace gufo::npu;
namespace {

constexpr int kFrames = CpuCodec::kFrames, kGroups = CpuCodec::kGroups;
constexpr int kCodebook = 2048, kCode = 256;  // entries and their width
constexpr float kUsageEpsilon = 1e-5f;
// The transformer.
constexpr int kLayers = 8, kHidden = 512, kInner = 1024, kHeads = 16,
              kHeadDim = 64, kWidth = kHeads * kHeadDim, kWindow = 72;
constexpr float kEps = 1e-5f, kTheta = 10000.f;
// The keys and values a frame can see, and those of the frames beside it.
constexpr int kSlots = kWindow + kFrames;
// The upsampling stages and the decoder's blocks.
constexpr int kLatent = 1024, kWide = 4096, kStages = 2, kStageStride = 2,
              kDepthTaps = 7, kBlocks = 4, kUnits = 3, kUnitTaps = 7;
constexpr int kChannels[kBlocks + 1] = {1536, 768, 384, 192, 96},
                                  kRates[kBlocks] = {8, 5, 4, 3},
                                  kDilations[kUnits] = {1, 3, 9};

// sin of 16 lanes: reduction by pi (Cody-Waite) and an odd minimax polynomial
// on [-pi/2, pi/2] (absolute error ~1e-7 for |x| < 1e5).
__m512 Sin(__m512 x) {
  const __m512 k =
      _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(0.318309886f)),
                           _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m512 r = _mm512_fnmadd_ps(k, _mm512_set1_ps(3.140625f), x);
  r = _mm512_fnmadd_ps(k, _mm512_set1_ps(9.67502593994140625e-4f), r);
  r = _mm512_fnmadd_ps(k, _mm512_set1_ps(1.50995799e-7f), r);
  const __m512 r2 = _mm512_mul_ps(r, r);
  __m512 p = _mm512_set1_ps(2.7183114939898219e-6f);
  for (const float c : {-1.9839334836096632e-4f, 8.3333337680149173e-3f,
                        -1.6666666664721728e-1f})
    p = _mm512_fmadd_ps(p, r2, _mm512_set1_ps(c));
  p = _mm512_fmadd_ps(_mm512_mul_ps(p, r2), r, r);
  // sin(x) = (-1)^k sin(r)
  const __m512i odd = _mm512_slli_epi32(_mm512_cvtps_epi32(k), 31);
  return _mm512_xor_ps(p, _mm512_castsi512_ps(odd));
}

// x + sin^2(alpha x) / beta, per channel.
struct Snake {
  AlignedArray<float> alpha, inverse_beta;
  Snake(const float* log_alpha, const float* log_beta, int n)
      : alpha(std::size_t(n)), inverse_beta(std::size_t(n)) {
    for (int i = 0; i < n; ++i) {
      alpha.data[i] = std::exp(log_alpha[i]);
      inverse_beta.data[i] = 1.f / (std::exp(log_beta[i]) + 1e-9f);
    }
  }
  [[nodiscard]] __m512 operator()(__m512 x, int channel) const {
    const __m512 s =
        Sin(_mm512_mul_ps(x, _mm512_load_ps(alpha.data + channel)));
    return _mm512_fmadd_ps(_mm512_mul_ps(s, s),
                           _mm512_load_ps(inverse_beta.data + channel), x);
  }
};

struct Layer {
  std::vector<float> input_norm, post_norm, attention_scale, mlp_scale;
  Product qkv, o, gate, up, down;
};

struct Stage {
  std::vector<Product> upsample;          // per output phase
  AlignedArray<float> depth, depth_bias;  // [tap][channel]
  std::vector<float> norm_weight, norm_bias;
  Product wide, back;
  AlignedArray<float> gamma;
};

struct Unit {
  Snake first, second;
  Product conv, mix;
};

struct Block {
  Snake activation;
  std::vector<Product> upsample;  // per output phase
  std::vector<Unit> units;
};

template<typename T>
AlignedArray<T> Aligned(const T* from, int n) {
  AlignedArray<T> a{std::size_t(n)};
  std::copy_n(from, n, a.data);
  return a;
}
std::vector<float> Vector(const float* from, int n) {
  return {from, from + n};
}

// The rows a causal convolution reads: `keep` of the past, then the new ones.
template<typename T>
struct Rows {
  int width, keep, per_frame;
  AlignedArray<T> data;
  Rows(int columns, int history, int rows)
      : width(columns),
        keep(history),
        per_frame(rows),
        data(Size(history + rows * kFrames)) {}
  [[nodiscard]] std::size_t Size(int rows) const {
    return std::size_t(rows) * std::size_t(width);
  }
  // The new rows.
  [[nodiscard]] T* now() const { return data.data + Size(keep); }
  [[nodiscard]] std::size_t bytes() const { return Size(keep) * sizeof(T); }
  void Load(const std::byte* past) { std::memcpy(data.data, past, bytes()); }
  void Store(std::byte* past, int frames) const {
    std::memcpy(past, data.data + Size(per_frame * frames), bytes());
  }
};

// Every causal convolution's rows.
struct Inputs {
  Rows<Bf16> pre{kHidden, 2, 1};
  std::vector<Rows<float>> depth;  // per stage
  Rows<Bf16> input{kLatent, kUnitTaps - 1, 4};
  std::vector<Rows<Bf16>> upsample;  // per block
  std::vector<Rows<Bf16>> units;     // per block and unit
  Rows<Bf16> output{kChannels[kBlocks], kUnitTaps - 1, CpuCodec::kSamples};

  Inputs() {
    int rows = 1;
    for (int s = 0; s < kStages; ++s)
      depth.emplace_back(kLatent, kDepthTaps - 1, rows *= kStageStride);
    for (int b = 0; b < kBlocks; ++b) {
      upsample.emplace_back(kChannels[b], 1, rows);
      rows *= kRates[b];
      for (const int d : kDilations)
        units.emplace_back(kChannels[b + 1], (kUnitTaps - 1) * d, rows);
    }
  }
  // fn(rows, where their past is in a stream's) for each.
  template<typename Fn>
  std::size_t Each(const Fn& fn) {
    std::size_t at = 0;
    const auto visit = [&](auto& r) {
      fn(r, at);
      at += r.bytes();
    };
    visit(pre), visit(input), visit(output);
    for (auto& r : depth)
      visit(r);
    for (auto& r : upsample)
      visit(r);
    for (auto& r : units)
      visit(r);
    return at;
  }
};

// The rows of the past that a path from the transformer's output to a sample
// reads, in frames.
constexpr double Memory() {
  double frames = 0;
  int rows = 1;
  for (int s = 0; s < kStages; ++s)
    frames += double(kDepthTaps - 1) / (rows *= kStageStride);
  frames += double(kUnitTaps - 1) / rows;
  for (int b = 0; b < kBlocks; ++b) {
    frames += 1.0 / rows;
    rows *= kRates[b];
    for (const int d : kDilations)
      frames += double((kUnitTaps - 1) * d) / rows;
  }
  return frames + double(kUnitTaps - 1) / rows;
}
static_assert(Memory() <= CpuCodec::kMemory);

}  // namespace

struct CpuCodec::State::Data {
  std::vector<std::byte> past;  // the convolutions'
  // Per layer and head a ring of kSlots.
  static constexpr std::size_t kRing = std::size_t(kLayers) * kWidth * kSlots;
  AlignedArray<float> keys{kRing}, values{kRing};
  int position{};
};

CpuCodec::State::State() : data_(std::make_unique<Data>()) {}
CpuCodec::State::~State() = default;
CpuCodec::State::State(const State& state) : State() {
  *this = state;
}
CpuCodec::State& CpuCodec::State::operator=(const State& state) {
  if (this == &state)
    return *this;
  data_->past = state.data_->past;
  data_->position = state.data_->position;
  std::copy_n(state.data_->keys.data, Data::kRing, data_->keys.data);
  std::copy_n(state.data_->values.data, Data::kRing, data_->values.data);
  return *this;
}
void CpuCodec::State::Reset() {
  data_->position = 0;
  data_->past.clear();
}

struct CpuCodec::Impl {
  std::vector<std::vector<float>> codebooks;  // [group]: [code][kCode]
  Product semantic, acoustic, pre, transformer_input, transformer_output, input,
      output;
  std::vector<Layer> layers;
  std::vector<float> transformer_norm;
  std::vector<Stage> stages;
  std::vector<Block> blocks;
  Snake output_activation;
  std::array<double, kHeadDim / 2> frequencies;
  CpuTeam few, many;
  CpuTeam* team{&few};  // of the current call

  // One Decode, read by every thread, and its work rows.
  State::Data* state{};
  Inputs inputs;
  const std::uint32_t* codes{};
  int frames{};
  float* samples{};
  static constexpr int kWork = kSamples * kChannels[kBlocks] * kFrames;
  AlignedArray<float> hidden{kWidth * 3 * kFrames},
      residual{std::size_t(kHidden) * kFrames}, work{kWork}, gates{kWork};
  AlignedArray<Bf16> narrow{kWork}, narrow2{kWork};

  static Product Linear(const Tensors& tensor, const std::string& name, int in,
                        int out, bool bias) {
    const float* w = tensor(name + ".weight");
    return Product(
        in, out, 1,
        [&](int o, int i, int) {
          return w[std::size_t(o) * std::size_t(in) + std::size_t(i)];
        },
        bias ? tensor(name + ".bias") : nullptr);
  }
  // From a PyTorch Conv1d weight [out][in][taps].
  static Product Conv(const Tensors& tensor, const std::string& name, int in,
                      int out, int taps) {
    const float* w = tensor(name + ".weight");
    return Product(
        in, out, taps,
        [&](int o, int i, int j) {
          return w[(std::size_t(o) * std::size_t(in) + std::size_t(i)) *
                       std::size_t(taps) +
                   std::size_t(j)];
        },
        tensor(name + ".bias"));
  }
  // From a PyTorch ConvTranspose1d weight [in][out][taps]: per phase of the
  // stride a product of the current input row and those before it.
  static std::vector<Product> Transpose(const Tensors& tensor,
                                        const std::string& name, int in,
                                        int out, int taps, int stride) {
    const float* w = tensor(name + ".weight");
    std::vector<Product> phases;
    for (int phase = 0; phase < stride; ++phase)
      phases.emplace_back(
          in, out, taps / stride,
          [&](int o, int i, int j) {
            return w[(std::size_t(i) * std::size_t(out) + std::size_t(o)) *
                         std::size_t(taps) +
                     std::size_t(j * stride + phase)];
          },
          tensor(name + ".bias"));
    return phases;
  }
  static Snake Activation(const Tensors& tensor, const std::string& name,
                          int channels) {
    return {tensor(name + ".alpha"), tensor(name + ".beta"), channels};
  }

  Impl(const Tensors& t, int threads)
      : semantic(Linear(t, "quantizer.rvq_first.output_proj", kCode, kHidden,
                        false)),
        acoustic(
            Linear(t, "quantizer.rvq_rest.output_proj", kCode, kHidden, false)),
        pre(Conv(t, "pre_conv.conv", kHidden, kLatent, 3)),
        transformer_input(
            Linear(t, "pre_transformer.input_proj", kLatent, kHidden, true)),
        transformer_output(
            Linear(t, "pre_transformer.output_proj", kHidden, kLatent, true)),
        input(Conv(t, "decoder.0.conv", kLatent, kChannels[0], kUnitTaps)),
        output(Conv(t, "decoder.6.conv", kChannels[kBlocks], 1, kUnitTaps)),
        transformer_norm(Vector(t("pre_transformer.norm.weight"), kHidden)),
        output_activation(Activation(t, "decoder.5", kChannels[kBlocks])),
        few(threads),
        many(std::clamp(2 * threads, 1, std::max(1, CpuTeam::Allowed() / 2))) {
    for (int g = 0; g < kGroups; ++g) {
      const std::string p = g == 0
                                ? "quantizer.rvq_first.vq.layers.0._codebook."
                                : "quantizer.rvq_rest.vq.layers." +
                                      std::to_string(g - 1) + "._codebook.";
      const float *sum = t(p + "embedding_sum"),
                  *usage = t(p + "cluster_usage");
      std::vector<float> table(std::size_t(kCodebook) * kCode);
      for (std::size_t c = 0; c < kCodebook; ++c)
        for (std::size_t i = 0; i < kCode; ++i)
          table[c * kCode + i] =
              sum[c * kCode + i] / std::max(usage[c], kUsageEpsilon);
      codebooks.push_back(std::move(table));
    }
    for (std::size_t i = 0; i < frequencies.size(); ++i)
      frequencies[i] = std::pow(double(kTheta), -double(2 * i) / kHeadDim);
    for (int l = 0; l < kLayers; ++l) {
      const std::string p = "pre_transformer.layers." + std::to_string(l) + ".";
      const float* parts[3] = {t(p + "self_attn.q_proj.weight"),
                               t(p + "self_attn.k_proj.weight"),
                               t(p + "self_attn.v_proj.weight")};
      layers.push_back(
          {Vector(t(p + "input_layernorm.weight"), kHidden),
           Vector(t(p + "post_attention_layernorm.weight"), kHidden),
           Vector(t(p + "self_attn_layer_scale.scale"), kHidden),
           Vector(t(p + "mlp_layer_scale.scale"), kHidden),
           Product(
               kHidden, 3 * kWidth, 1,
               [&](int o, int i, int) {
                 return parts[o / kWidth][o % kWidth * kHidden + i];
               },
               nullptr),
           Linear(t, p + "self_attn.o_proj", kWidth, kHidden, false),
           Linear(t, p + "mlp.gate_proj", kHidden, kInner, false),
           Linear(t, p + "mlp.up_proj", kHidden, kInner, false),
           Linear(t, p + "mlp.down_proj", kInner, kHidden, false)});
    }
    for (int s = 0; s < kStages; ++s) {
      const std::string p = "upsample." + std::to_string(s) + ".";
      const float* depth = t(p + "1.dwconv.conv.weight");  // [channel][tap]
      AlignedArray<float> taps{std::size_t(kDepthTaps) * kLatent};
      for (int c = 0; c < kLatent; ++c)
        for (int j = 0; j < kDepthTaps; ++j)
          taps.data[j * kLatent + c] = depth[c * kDepthTaps + j];
      stages.push_back({Transpose(t, p + "0.conv", kLatent, kLatent,
                                  kStageStride, kStageStride),
                        std::move(taps),
                        Aligned(t(p + "1.dwconv.conv.bias"), kLatent),
                        Vector(t(p + "1.norm.weight"), kLatent),
                        Vector(t(p + "1.norm.bias"), kLatent),
                        Linear(t, p + "1.pwconv1", kLatent, kWide, true),
                        Linear(t, p + "1.pwconv2", kWide, kLatent, true),
                        Aligned(t(p + "1.gamma"), kLatent)});
    }
    for (int b = 0; b < kBlocks; ++b) {
      const std::string p = "decoder." + std::to_string(b + 1) + ".block.";
      const int in = kChannels[b], out = kChannels[b + 1];
      Block block{Activation(t, p + "0", in),
                  Transpose(t, p + "1.conv", in, out, 2 * kRates[b], kRates[b]),
                  {}};
      for (int u = 0; u < kUnits; ++u) {
        const std::string up = p + std::to_string(u + 2) + ".";
        block.units.push_back({Activation(t, up + "act1", out),
                               Activation(t, up + "act2", out),
                               Conv(t, up + "conv1.conv", out, out, kUnitTaps),
                               Conv(t, up + "conv2.conv", out, out, 1)});
      }
      blocks.push_back(std::move(block));
    }
  }

  template<typename Done>
  void Multiply(int t, const Product& p, const Bf16* x,
                const std::ptrdiff_t* offsets, int rows,
                const Done& done) const {
    gufo::npu::Multiply(*team, t, p, x, offsets, rows, done);
  }
  template<typename Done>
  void Multiply(int t, const Product& p, const Bf16* x, int rows,
                const Done& done) const {
    const std::ptrdiff_t none = 0;
    Multiply(t, p, x, &none, rows, done);
  }
  // A causal convolution over the new rows of `x`.
  template<typename Done>
  void Convolve(int t, const Product& p, const Rows<Bf16>& x, int dilation,
                const Done& done) const {
    std::ptrdiff_t offsets[kUnitTaps];
    for (int j = 0; j < p.taps; ++j)
      offsets[j] = -std::ptrdiff_t((p.taps - 1 - j) * dilation) * p.in;
    Multiply(t, p, x.now(), offsets, x.per_frame * frames, done);
  }
  // A transposed one: input row r gives the output rows r * phases + phase.
  template<typename Done>
  void Upsample(int t, const std::vector<Product>& phases, const Bf16* x,
                int rows, const Done& done) const {
    const std::ptrdiff_t offsets[2] = {0, -std::ptrdiff_t(phases[0].in)};
    const int n = int(phases.size());
    for (int phase = 0; phase < n; ++phase)
      Multiply(t, phases[std::size_t(phase)], x, offsets, rows,
               [&](int row, int o, __m512 v) { done(row * n + phase, o, v); });
  }

  void Attend(int t, int l) {
    float* keys = state->keys.data + std::size_t(l) * kWidth * kSlots;
    float* values = state->values.data + std::size_t(l) * kWidth * kSlots;
    int first, last;
    team->Part(t, kHeads, 1, &first, &last);
    for (int f = 0; f < frames; ++f) {
      const int at = state->position + f;
      alignas(64) float c[kHeadDim / 2], s[kHeadDim / 2];
      for (std::size_t i = 0; i < frequencies.size(); ++i) {
        const double angle = double(at) * frequencies[i];
        c[i] = float(std::cos(angle)), s[i] = float(std::sin(angle));
      }
      const auto rotate = [&](float* v) {
        constexpr int kHalf = kHeadDim / 2;
        for (int i = 0; i < kHalf; i += kVector) {
          const __m512 a = _mm512_load_ps(v + i),
                       b = _mm512_load_ps(v + kHalf + i);
          const __m512 cs = _mm512_load_ps(c + i), sn = _mm512_load_ps(s + i);
          _mm512_store_ps(v + i, _mm512_fnmadd_ps(b, sn, _mm512_mul_ps(a, cs)));
          _mm512_store_ps(v + kHalf + i,
                          _mm512_fmadd_ps(a, sn, _mm512_mul_ps(b, cs)));
        }
      };
      float* row = hidden.data + f * 3 * kWidth;
      const int begin = std::max(0, at + 1 - kWindow), count = at + 1 - begin;
      for (int h = first; h < last; ++h) {
        float *q = row + h * kHeadDim, *k = q + kWidth, *v = k + kWidth;
        rotate(q), rotate(k);
        float* key = keys + h * kSlots * kHeadDim;
        float* value = values + h * kSlots * kHeadDim;
        std::memcpy(key + at % kSlots * kHeadDim, k, kHeadDim * 4);
        std::memcpy(value + at % kSlots * kHeadDim, v, kHeadDim * 4);
        alignas(64) float score[(kWindow + kVector - 1) / kVector * kVector];
        float top = -INFINITY;
        for (int p = 0; p < count; ++p) {
          const float* from = key + (begin + p) % kSlots * kHeadDim;
          __m512 sum = _mm512_setzero_ps();
          for (int i = 0; i < kHeadDim; i += kVector)
            sum = _mm512_fmadd_ps(_mm512_load_ps(q + i),
                                  _mm512_load_ps(from + i), sum);
          score[p] = _mm512_reduce_add_ps(sum) * 0.125f;
          top = std::max(top, score[p]);
        }
        __m512 total = _mm512_setzero_ps();
        for (int p = 0; p < count; p += kVector) {
          const __mmask16 live =
              count - p >= kVector ? 0xFFFF : __mmask16((1 << (count - p)) - 1);
          const __m512 e = _mm512_maskz_mov_ps(
              live, Exp(_mm512_sub_ps(_mm512_maskz_load_ps(live, score + p),
                                      _mm512_set1_ps(top))));
          _mm512_store_ps(score + p, e);
          total = _mm512_add_ps(total, e);
        }
        const __m512 inverse =
            _mm512_set1_ps(1.f / _mm512_reduce_add_ps(total));
        __m512 mixed[kHeadDim / kVector] = {};
        for (int p = 0; p < count; ++p) {
          const float* from = value + (begin + p) % kSlots * kHeadDim;
          const __m512 weight = _mm512_set1_ps(score[p]);
          for (int i = 0; i < kHeadDim / kVector; ++i)
            mixed[i] = _mm512_fmadd_ps(
                weight, _mm512_load_ps(from + i * kVector), mixed[i]);
        }
        for (int i = 0; i < kHeadDim / kVector; ++i)
          StoreBf16(narrow.data + f * kWidth + h * kHeadDim + i * kVector,
                    _mm512_mul_ps(mixed[i], inverse));
      }
    }
  }

  // The codes' embeddings to the transformer's output, BF16 in `narrow`.
  void Transform(int t) {
    if (t == 0) {
      alignas(64) float sum[kCode];
      for (int f = 0; f < frames; ++f) {
        const std::uint32_t* c = codes + f * kGroups;
        ToBf16(codebooks[0].data() + std::size_t(c[0]) * kCode,
               narrow.data + f * kCode, kCode);
        std::fill_n(sum, kCode, 0.f);
        for (std::size_t g = 1; g < kGroups; ++g)
          for (std::size_t i = 0; i < kCode; ++i)
            sum[i] += codebooks[g][std::size_t(c[g]) * kCode + i];
        ToBf16(sum, narrow2.data + f * kCode, kCode);
      }
    }
    team->Barrier();
    const auto store = [&](float* to, int width) {
      return [=](int row, int o, __m512 v) {
        _mm512_store_ps(to + row * width + o, v);
      };
    };
    const auto add = [&](float* to, const float* scale) {
      return [=](int row, int o, __m512 v) {
        float* at = to + row * kHidden + o;
        if (scale)
          v = _mm512_mul_ps(v, _mm512_loadu_ps(scale + o));
        _mm512_store_ps(at, _mm512_add_ps(_mm512_load_ps(at), v));
      };
    };
    // Both products split alike: each thread adds to its own results.
    Multiply(t, semantic, narrow.data, frames, store(residual.data, kHidden));
    Multiply(t, acoustic, narrow2.data, frames, add(residual.data, nullptr));
    team->Barrier();
    if (t == 0)
      ToBf16(residual.data, inputs.pre.now(), frames * kHidden);
    team->Barrier();
    Convolve(t, pre, inputs.pre, 1, [&](int row, int o, __m512 v) {
      StoreBf16(narrow.data + row * kLatent + o, v);
    });
    team->Barrier();
    Multiply(t, transformer_input, narrow.data, frames,
             store(residual.data, kHidden));
    team->Barrier();
    const auto enter = [&](const std::vector<float>& weight) {
      if (t == 0) {
        alignas(64) float normed[kHidden];
        for (int f = 0; f < frames; ++f) {
          Norm(residual.data + f * kHidden, weight.data(), kHidden, kEps,
               normed);
          ToBf16(normed, narrow.data + f * kHidden, kHidden);
        }
      }
      team->Barrier();
    };
    for (int l = 0; l < kLayers; ++l) {
      const Layer& w = layers[std::size_t(l)];
      enter(w.input_norm);
      Multiply(t, w.qkv, narrow.data, frames, store(hidden.data, 3 * kWidth));
      team->Barrier();
      Attend(t, l);
      team->Barrier();
      Multiply(t, w.o, narrow.data, frames,
               add(residual.data, w.attention_scale.data()));
      team->Barrier();
      enter(w.post_norm);
      Multiply(t, w.gate, narrow.data, frames, [&](int row, int o, __m512 v) {
        _mm512_store_ps(gates.data + row * kInner + o, Silu(v));
      });
      Multiply(t, w.up, narrow.data, frames, [&](int row, int o, __m512 v) {
        const int at = row * kInner + o;
        StoreBf16(narrow2.data + at,
                  _mm512_mul_ps(v, _mm512_load_ps(gates.data + at)));
      });
      team->Barrier();
      Multiply(t, w.down, narrow2.data, frames,
               add(residual.data, w.mlp_scale.data()));
      team->Barrier();
    }
    if (t == 0)
      for (int f = 0; f < frames; ++f) {
        float* row = residual.data + f * kHidden;
        Norm(row, transformer_norm.data(), kHidden, kEps, row);
        ToBf16(row, narrow2.data + f * kHidden, kHidden);
      }
    team->Barrier();
    Multiply(t, transformer_output, narrow2.data, frames,
             [&](int row, int o, __m512 v) {
               StoreBf16(narrow.data + row * kLatent + o, v);
             });
    team->Barrier();
  }

  // A stage's upsampling and ConvNeXt block over the rows in `narrow`, which
  // `to` gets twice as many of.
  void Widen(int t, const Stage& s, const Rows<float>& x, Bf16* to) {
    const int rows = x.per_frame * frames;
    float* up = x.now();
    Upsample(t, s.upsample, narrow.data, rows / kStageStride,
             [&](int row, int o, __m512 v) {
               _mm512_store_ps(up + row * kLatent + o, v);
             });
    team->Barrier();
    int first, last;
    team->Part(t, rows, 1, &first, &last);
    for (int r = first; r < last; ++r) {
      alignas(64) float y[kLatent];
      __m512 sum = _mm512_setzero_ps(), squares = sum;
      for (int c = 0; c < kLatent; c += kVector) {
        __m512 v = _mm512_load_ps(s.depth_bias.data + c);
        for (int j = 0; j < kDepthTaps; ++j)
          v = _mm512_fmadd_ps(
              _mm512_load_ps(up + (r - (kDepthTaps - 1) + j) * kLatent + c),
              _mm512_load_ps(s.depth.data + j * kLatent + c), v);
        _mm512_store_ps(y + c, v);
        sum = _mm512_add_ps(sum, v);
      }
      const __m512 mean = _mm512_set1_ps(_mm512_reduce_add_ps(sum) / kLatent);
      for (int c = 0; c < kLatent; c += kVector) {
        const __m512 v = _mm512_sub_ps(_mm512_load_ps(y + c), mean);
        _mm512_store_ps(y + c, v);
        squares = _mm512_fmadd_ps(v, v, squares);
      }
      const __m512 inverse = _mm512_set1_ps(
          1.f / std::sqrt(_mm512_reduce_add_ps(squares) / kLatent + 1e-6f));
      for (int c = 0; c < kLatent; c += kVector)
        StoreBf16(narrow.data + r * kLatent + c,
                  _mm512_fmadd_ps(_mm512_mul_ps(_mm512_load_ps(y + c), inverse),
                                  _mm512_loadu_ps(s.norm_weight.data() + c),
                                  _mm512_loadu_ps(s.norm_bias.data() + c)));
    }
    team->Barrier();
    Multiply(t, s.wide, narrow.data, rows, [&](int row, int o, __m512 v) {
      StoreBf16(narrow2.data + row * kWide + o, Gelu(v));
    });
    team->Barrier();
    // Added beside the input, which the next frames' depthwise taps read.
    Multiply(t, s.back, narrow2.data, rows, [&](int row, int o, __m512 v) {
      const int at = row * kLatent + o;
      StoreBf16(to + at, _mm512_fmadd_ps(v, _mm512_load_ps(s.gamma.data + o),
                                         _mm512_load_ps(up + at)));
    });
    team->Barrier();
  }

  // The transformer's output in `narrow` to samples.
  void Synthesize(int t) {
    for (int s = 0; s < kStages; ++s)
      Widen(t, stages[std::size_t(s)], inputs.depth[std::size_t(s)],
            s + 1 < kStages ? narrow.data : inputs.input.now());
    // Every activation is part of the convolution before it: its results leave
    // the registers as the next one's input.
    Convolve(t, input, inputs.input, 1, [&](int row, int o, __m512 v) {
      StoreBf16(inputs.upsample[0].now() + row * kChannels[0] + o,
                blocks[0].activation(v, o));
    });
    team->Barrier();
    float* sum = work.data;
    for (std::size_t b = 0; b < kBlocks; ++b) {
      const Block& block = blocks[b];
      const int n = kChannels[b + 1];
      const Rows<Bf16>* unit = &inputs.units[b * kUnits];
      Upsample(t, block.upsample, inputs.upsample[b].now(),
               inputs.upsample[b].per_frame * frames,
               [&](int row, int o, __m512 v) {
                 const int at = row * n + o;
                 _mm512_store_ps(sum + at, v);
                 StoreBf16(unit[0].now() + at, block.units[0].first(v, o));
               });
      team->Barrier();
      for (std::size_t u = 0; u < kUnits; ++u) {
        const Unit& w = block.units[u];
        Convolve(t, w.conv, unit[u], kDilations[u],
                 [&](int row, int o, __m512 v) {
                   StoreBf16(narrow.data + row * n + o, w.second(v, o));
                 });
        team->Barrier();
        // Where the sum goes next: a unit, a block or the output.
        const Snake& next = u + 1 < kUnits    ? block.units[u + 1].first
                            : b + 1 < kBlocks ? blocks[b + 1].activation
                                              : output_activation;
        Bf16* to = u + 1 < kUnits    ? unit[u + 1].now()
                   : b + 1 < kBlocks ? inputs.upsample[b + 1].now()
                                     : inputs.output.now();
        Multiply(t, w.mix, narrow.data, unit[u].per_frame * frames,
                 [&](int row, int o, __m512 v) {
                   const int at = row * n + o;
                   v = _mm512_add_ps(_mm512_load_ps(sum + at), v);
                   _mm512_store_ps(sum + at, v);
                   StoreBf16(to + at, next(v, o));
                 });
        team->Barrier();
      }
    }
    Convolve(t, output, inputs.output, 1, [&](int row, int, __m512 v) {
      samples[row] = std::clamp(_mm512_cvtss_f32(v), -1.f, 1.f);
    });
  }
};

bool CpuCodec::Supported() {
  return __builtin_cpu_supports("avx512f") &&
         __builtin_cpu_supports("avx512bw") &&
         __builtin_cpu_supports("avx512dq") &&
         __builtin_cpu_supports("avx512vl") &&
         __builtin_cpu_supports("avx512bf16") && CpuTeam::Allowed() >= kThreads;
}

CpuCodec::CpuCodec(const Tensors& tensor, int threads)
    : impl_(std::make_unique<Impl>(tensor, threads)) {}
CpuCodec::~CpuCodec() = default;

void CpuCodec::Decode(State& state, const std::uint32_t* codes,
                      std::size_t frames, float* samples, bool busy,
                      std::size_t skip) {
  Impl& m = *impl_;
  m.team = busy ? &m.many : &m.few;
  m.state = state.data_.get();
  std::vector<std::byte>& past = m.state->past;
  // Before the first frame come zeros.
  past.resize(m.inputs.Each([](auto&, std::size_t) {}));
  m.team->Session([&] {
    for (std::size_t f = 0; f < frames; f += std::size_t(m.frames)) {
      const bool silent = f < skip;
      m.codes = codes + f * kGroups;
      m.frames = int(std::min((silent ? std::min(skip, frames) : frames) - f,
                              std::size_t(kFrames)));
      m.samples = samples + f * kSamples;
      // The first input is that of the transformer.
      m.inputs.Each([&](auto& r, std::size_t at) {
        if (!silent || at == 0)
          r.Load(past.data() + at);
      });
      m.team->Run([&](int t) {
        m.Transform(t);
        if (!silent)
          m.Synthesize(t);
      });
      m.inputs.Each([&](auto& r, std::size_t at) {
        if (!silent || at == 0)
          r.Store(past.data() + at, m.frames);
      });
      m.state->position += m.frames;
    }
  });
}

}  // namespace gufo::models::qwen3_tts::npu

#else

namespace gufo::models::qwen3_tts::npu {

struct CpuCodec::Impl {};
struct CpuCodec::State::Data {};
CpuCodec::State::State() = default;
CpuCodec::State::~State() = default;
CpuCodec::State::State(const State&) {}
CpuCodec::State& CpuCodec::State::operator=(const State&) {
  return *this;
}
void CpuCodec::State::Reset() {}
bool CpuCodec::Supported() {
  return false;
}
CpuCodec::CpuCodec(const Tensors&, int) {
  throw std::logic_error("no CPU codec on this platform");
}
CpuCodec::~CpuCodec() = default;
void CpuCodec::Decode(State&, const std::uint32_t*, std::size_t, float*, bool,
                      std::size_t) {}

}  // namespace gufo::models::qwen3_tts::npu

#endif
