#include "src/models/embedding_gemma2/npu/audio_npu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <utility>

#include "src/models/embedding_gemma2/loader.hpp"
#include "src/models/embedding_gemma2/tensor.hpp"

namespace gufo::models::embedding_gemma2::npu {
namespace host = gufo::npu::host;

namespace {

constexpr std::size_t kWidth = 1024, kHeads = 8, kHeadDim = 128, kFfn = 4096;
constexpr std::size_t kLayers = 12, kOut = 1536, kText = 512, kBins = 128;
constexpr std::size_t kChunk = 12, kRelative = 13;
constexpr std::size_t kMaxFrames = 2999, kTaps = 5;
constexpr std::size_t kGates = 64;  // of a tile of outputs, then what they gate
constexpr std::size_t kGrain = 16;  // rows
constexpr float kEps = 1e-6f;

std::vector<float> ToFloat(const Tensor& t) {
  const std::size_t n = std::size_t(*t.NumElements());
  std::vector<float> out(n);
  host::Bf16ToFloat(reinterpret_cast<const std::uint16_t*>(t.data), out.data(),
                    n);
  return out;
}

// One clipped linear: y = clip(clip(x) W^T).
struct Linear {
  int id;
  float in_min, in_max, out_min, out_max;
};

struct FeedForward {
  Linear up, down;
  std::vector<float> pre_norm, post_norm;
};

struct Layer {
  FeedForward ffn1, ffn2;
  Linear q, k, v, post, start, end;
  std::vector<float> relative;   // [13][1024]: positions x relative_k_proj^T
  std::vector<float> dim_scale;  // softplus(per_dim_scale) x query scale
  std::vector<float> depthwise;  // [5][1024]
  std::vector<float> lconv_pre, conv_norm, norm_pre_attn, norm_post_attn,
      norm_out;
};

void Clip(const float* __restrict x, float* __restrict y, std::size_t n,
          float lo, float hi) {
  for (std::size_t i = 0; i < n; ++i)
    y[i] = std::min(std::max(x[i], lo), hi);
}
void Clip(float* x, std::size_t n, float lo, float hi) {
  for (std::size_t i = 0; i < n; ++i)
    x[i] = std::min(std::max(x[i], lo), hi);
}

}  // namespace

struct AudioTower::Impl {
  gufo::npu::BfpGemm& gemm;
  std::vector<float> conv0_w, conv0_norm, conv1_w, conv1_norm, out_bias;
  int input_proj, output_proj, projection;
  std::vector<float> gate;  // 1 + e^-x of every bf16 number x
  std::vector<Layer> layers;
  // Request buffers, kept across requests.
  std::vector<float> conv0, conv1, state, update, input[3], temp, q, k, v,
      context, projected;

  explicit Impl(gufo::npu::BfpGemm& g) : gemm(g) {}

  void Load(const std::string& model_dir) {
    auto loaded = LoadModelDirectory(model_dir, false, true);
    if (!loaded.ok)
      throw std::runtime_error(loaded.error);
    const TensorStore& store = *loaded.store;
    auto find = [&](const std::string& name) -> const Tensor& {
      const Tensor* t = store.Find(name);
      if (!t || t->dtype != DType::kBF16)
        throw std::runtime_error("missing BF16 tensor " + name);
      return *t;
    };
    auto vec = [&](const std::string& name) { return ToFloat(find(name)); };
    auto scalar = [&](const std::string& name) { return vec(name).at(0); };
    auto upload = [&](const std::string& name) {
      const Tensor& t = find(name);
      const auto* p = reinterpret_cast<const std::uint16_t*>(t.data);
      return gemm.UploadBf16(
          int(t.shape[0]), int(t.shape[1]),
          std::span<const std::uint16_t>(p, t.shape[0] * t.shape[1]));
    };
    // Outputs [64 of the first half | 64 of the second] and so on: a tile then
    // holds both sides of the gated linear unit.
    auto upload_gated = [&](const std::string& name) {
      const Tensor& t = find(name);
      const auto* p = reinterpret_cast<const std::uint16_t*>(t.data);
      const std::size_t outputs = t.shape[0], in = t.shape[1];
      std::vector<std::uint16_t> weights(outputs * in);
      for (std::size_t o = 0; o < outputs; ++o)
        std::memcpy(&weights[o * in],
                    p + (o / kGates % 2 * (outputs / 2) +
                         o / (2 * kGates) * kGates + o % kGates) *
                            in,
                    in * 2);
      return gemm.UploadBf16(int(outputs), int(in), weights);
    };
    auto linear = [&](const std::string& p, bool gated = false) {
      return Linear{gated ? upload_gated(p + ".linear.weight")
                          : upload(p + ".linear.weight"),
                    scalar(p + ".input_min"), scalar(p + ".input_max"),
                    scalar(p + ".output_min"), scalar(p + ".output_max")};
    };
    gate.resize(std::size_t(1) << 16);
    for (std::size_t x = 0; x < gate.size(); ++x)
      gate[x] = 1.0f + std::exp(-host::Bf16ToFloat(std::uint16_t(x)));
    const std::string s = "audio_tower.subsample_conv_projection.";
    conv0_w = vec(s + "layer0.conv.weight");
    conv0_norm = vec(s + "layer0.norm.weight");
    conv1_w = vec(s + "layer1.conv.weight");
    conv1_norm = vec(s + "layer1.norm.weight");
    input_proj = upload(s + "input_proj_linear.weight");
    output_proj = upload("audio_tower.output_proj.weight");
    out_bias = vec("audio_tower.output_proj.bias");
    projection = upload("embed_audio.embedding_projection.weight");

    // Sinusoidal relative positions [13][1024], as the official float32
    // inv_timescales (sin half, then cos half; relative distance 12 - t).
    std::vector<float> positions(kRelative * kWidth);
    for (std::size_t t = 0; t < kRelative; ++t)
      for (std::size_t d = 0; d < 512; ++d) {
        const float inv = std::exp(-float(d) * float(std::log(10000.0) / 511));
        const float angle = float(12 - int(t)) * inv;
        positions[t * kWidth + d] = std::sin(angle);
        positions[t * kWidth + d + 512] = std::cos(angle);
      }
    const float qscale = (1.0f / std::sqrt(128.0f)) / std::log(2.0f);
    for (std::size_t i = 0; i < kLayers; ++i) {
      const std::string p = "audio_tower.layers." + std::to_string(i) + ".";
      Layer l;
      for (auto [ff, name] : {std::pair{&l.ffn1, "feed_forward1."},
                              std::pair{&l.ffn2, "feed_forward2."}}) {
        ff->up = linear(p + name + "ffw_layer_1");
        ff->down = linear(p + name + "ffw_layer_2");
        ff->pre_norm = vec(p + name + "pre_layer_norm.weight");
        ff->post_norm = vec(p + name + "post_layer_norm.weight");
      }
      l.q = linear(p + "self_attn.q_proj");
      l.k = linear(p + "self_attn.k_proj");
      l.v = linear(p + "self_attn.v_proj");
      l.post = linear(p + "self_attn.post");
      l.start = linear(p + "lconv1d.linear_start", /*gated=*/true);
      l.end = linear(p + "lconv1d.linear_end");
      // relative = positions x relative_k_proj^T, exactly (f32, once).
      const std::vector<float> rk = vec(p + "self_attn.relative_k_proj.weight");
      l.relative.assign(kRelative * kWidth, 0.0f);
      host::ParallelFor(
          kRelative * kWidth, 64, [&](std::size_t b, std::size_t e) {
            for (std::size_t i2 = b; i2 < e; ++i2) {
              const std::size_t t = i2 / kWidth, o = i2 % kWidth;
              l.relative[i2] =
                  host::Dot(&positions[t * kWidth], &rk[o * kWidth], kWidth);
            }
          });
      const std::vector<float> pds = vec(p + "self_attn.per_dim_scale");
      l.dim_scale.resize(kHeadDim);
      for (std::size_t d = 0; d < kHeadDim; ++d)
        l.dim_scale[d] = qscale * std::log1p(std::exp(pds[d]));
      const std::vector<float> taps =
          vec(p + "lconv1d.depthwise_conv1d.weight");
      l.depthwise.resize(taps.size());
      for (std::size_t c = 0; c < kWidth; ++c)
        for (std::size_t tap = 0; tap < kTaps; ++tap)
          l.depthwise[tap * kWidth + c] = taps[c * kTaps + tap];
      l.lconv_pre = vec(p + "lconv1d.pre_layer_norm.weight");
      l.conv_norm = vec(p + "lconv1d.conv_norm.weight");
      l.norm_pre_attn = vec(p + "norm_pre_attn.weight");
      l.norm_post_attn = vec(p + "norm_post_attn.weight");
      l.norm_out = vec(p + "norm_out.weight");
      layers.push_back(std::move(l));
    }
  }

  static void Grow(std::vector<float>& v, std::size_t n) {
    if (v.size() < n)
      v.resize(n);
  }

  using Epilogue = gufo::npu::BfpGemm::Epilogue;

  // The outputs of a product, clipped to its range, in rows `width` apart; then
  // `more(row, count)` for each piece of a row.
  template<typename More>
  static Epilogue ClipTo(const Linear& lin, float* out, std::size_t width,
                         const More& more) {
    return [=, lo = lin.out_min, hi = lin.out_max](
               int r0, int rows, int n0, int w, const std::uint16_t* tile) {
      for (int i = 0; i < rows; ++i) {
        float* y = out + std::size_t(r0 + i) * width + std::size_t(n0);
        host::Bf16ToFloat(tile + std::size_t(i) * 128, y, std::size_t(w));
        Clip(y, std::size_t(w), lo, hi);
        more(y, std::size_t(w));
      }
    };
  }
  static Epilogue ClipTo(const Linear& lin, float* out, std::size_t width) {
    return ClipTo(lin, out, width, [](float*, std::size_t) {});
  }
  // The gated linear unit of clipped outputs, from tiles of both sides.
  Epilogue Gated(const Linear& lin, float* out) const {
    return [out, table = gate.data(), lo = lin.out_min, hi = lin.out_max](
               int r0, int rows, int n0, int w, const std::uint16_t* tile) {
      float both[2 * kGates], divisor[kGates];
      for (int i = 0; i < rows; ++i) {
        host::Bf16ToFloat(tile + std::size_t(i) * 128, both, std::size_t(w));
        Clip(both, 2 * kGates, lo, hi);
        // The range is of bf16 numbers too, so the table has every gate.
        for (std::size_t c = 0; c < kGates; ++c)
          divisor[c] = table[host::FloatToBf16(both[kGates + c])];
        float* y = out + std::size_t(r0 + i) * kWidth + std::size_t(n0) / 2;
        for (std::size_t c = 0; c < kGates; ++c)
          y[c] = both[c] / divisor[c];
      }
    };
  }
  void Product(const Linear& lin, const float* x, std::size_t n,
               const Epilogue& epilogue) {
    gemm.Run(gufo::npu::BfpGemm::Call{lin.id, x, int(n), nullptr, nullptr,
                                      &epilogue});
  }

  // norm(row of the state), clipped to what `lin` takes.
  void Prepare(std::size_t row, const std::vector<float>& norm,
               const Linear& lin) {
    float* x = &input[0][row * kWidth];
    host::RmsNormRows(&state[row * kWidth], x, 1, kWidth, norm.data(), kEps);
    Clip(x, kWidth, lin.in_min, lin.in_max);
  }
  // From the prepared input to the update before its norm.
  void Feed(const FeedForward& ff, std::size_t n) {
    Product(ff.up, input[0].data(), n,
            ClipTo(ff.up, temp.data(), kFfn,
                   [lo = ff.down.in_min, hi = ff.down.in_max](
                       float* y, std::size_t count) {
                     host::ActivateRows(y, 1, count, nullptr,
                                        host::Activation::kSilu);
                     Clip(y, count, lo, hi);
                   }));
    Product(ff.down, temp.data(), n, ClipTo(ff.down, update.data(), kWidth));
  }
  // Both conformer feed-forwards add half their update.
  void AddHalf(const FeedForward& ff, std::size_t row) {
    float* __restrict s = &state[row * kWidth];
    float* __restrict u = &update[row * kWidth];
    host::RmsNormRows(u, u, 1, kWidth, ff.post_norm.data(), kEps);
    for (std::size_t c = 0; c < kWidth; ++c)
      s[c] += 0.5f * u[c];
  }

  // Subsampling convolution, 3x3 stride 2 pad 1, channels last: rows of
  // `frames` x `bins` x `in` to (frames + 1) / 2 x bins / 2 x `out`, for an
  // even `bins`; input times at or past `valid` count as zero. Then LayerNorm
  // (no bias) over the output channels and ReLU.
  static void Conv(const float* x, const float* w, const float* norm, float* y,
                   int frames, int bins, int in, int out, int valid) {
    const int ob = bins / 2, of = (frames + 1) / 2;
    // Weights as [dt][df][in][out] so each tap updates `out` outputs.
    std::vector<float> wt(std::size_t(9) * in * out);
    for (int oc = 0; oc < out; ++oc)
      for (int ic = 0; ic < in; ++ic)
        for (int t = 0; t < 9; ++t)
          wt[(std::size_t(t) * in + ic) * out + oc] =
              w[(std::size_t(oc) * in + ic) * 9 + t];
    // Rows of outputs next to each other: a bin's inputs, and its weights, lie
    // behind those of the bin before.
    host::ParallelFor(std::size_t(of), 2, [&](std::size_t b, std::size_t e) {
      for (std::size_t t = b; t < e; ++t) {
        float* row = y + t * ob * out;
        std::fill_n(row, std::size_t(ob) * out, 0.0f);
        for (int dt = 0; dt < 3; ++dt) {
          const int time = int(t) * 2 + dt - 1;
          if (time < 0 || time >= frames || time >= valid)
            continue;
          const float* xs = x + std::size_t(time) * bins * in;
          const float* ws = wt.data() + std::size_t(dt) * 3 * in * out;
          const auto taps = [&](int f, int points, int first, int last) {
            host::AxpyRows(xs + std::size_t(f * 2 + first - 1) * in,
                           std::size_t(2) * in,
                           ws + std::size_t(first) * in * out,
                           std::size_t(last - first) * in,
                           row + std::size_t(f) * out, out, points);
          };
          // The first output lacks the bin before it. `bins` is even.
          taps(0, 1, 1, 3);
          taps(1, ob - 1, 0, 3);
        }
        // LayerNorm (mean-centred, no bias) and ReLU, eight rows at a time: a
        // sum of doubles waits for the one before.
        for (int f = 0; f < ob; f += kNormRows)
          NormRelu(row + std::size_t(f) * out, std::min(kNormRows, ob - f), out,
                   norm);
      }
    });
  }

  static constexpr int kNormRows = 8;
  static void NormRelu(float* x, int rows, int width, const float* norm) {
    double mean[kNormRows] = {}, var[kNormRows] = {};
    float m[kNormRows];
    for (int c = 0; c < width; ++c)
      for (int r = 0; r < rows; ++r)
        mean[r] += x[r * width + c];
    for (int r = 0; r < rows; ++r)
      m[r] = float(mean[r] / width);
    for (int c = 0; c < width; ++c)
      for (int r = 0; r < rows; ++r)
        var[r] += double(x[r * width + c] - m[r]) * (x[r * width + c] - m[r]);
    for (int r = 0; r < rows; ++r) {
      const float s = 1.0f / std::sqrt(float(var[r] / width) + kEps);
      float* o = x + r * width;
      for (int c = 0; c < width; ++c)
        o[c] = std::max(0.0f, (o[c] - m[r]) * s * norm[c]);
    }
  }

  // Local attention to the 12 frames up to a frame's own, with the relative
  // position term and a 50 tanh logit cap, as audio_runtime. What it gathers,
  // clipped, is the input of `post`.
  void Attention(const Layer& l, std::size_t n, std::size_t valid) {
    const float kscale = std::log(1.0f + std::exp(1.0f)) / std::log(2.0f);
    host::ParallelFor(
        n * kHeads, 8 * kHeads, [&](std::size_t b, std::size_t e) {
          float query[kHeadDim], scores[kChunk], acc[kHeadDim];
          for (std::size_t item = b; item < e; ++item) {
            const std::size_t t = item / kHeads, h = item % kHeads;
            const std::size_t first = t + 1 - std::min(t + 1, kChunk),
                              end = std::min(t + 1, valid);
            std::fill_n(acc, kHeadDim, 0.0f);
            // A frame past the audio that sees none of it gathers zeros: no
            // valid frame reads it.
            if (first < end) {
              for (std::size_t d = 0; d < kHeadDim; ++d)
                query[d] = q[t * kWidth + h * kHeadDim + d] * l.dim_scale[d];
              float top = -1e9f;
              for (std::size_t key = first; key < end; ++key) {
                float dot = 0;
                dot += host::Dot(query, &k[key * kWidth + h * kHeadDim],
                                 kHeadDim) *
                       kscale;
                const std::size_t rel = key + kChunk - t;
                dot += host::Dot(
                    query, &l.relative[rel * kWidth + h * kHeadDim], kHeadDim);
                scores[key - first] = 50.0f * std::tanh(dot / 50.0f);
                top = std::max(top, scores[key - first]);
              }
              float denom = 0;
              for (std::size_t c = 0; c < end - first; ++c) {
                scores[c] = std::exp(scores[c] - top);
                denom += scores[c];
              }
              for (std::size_t key = first; key < end; ++key)
                host::Axpy(scores[key - first] / denom,
                           &v[key * kWidth + h * kHeadDim], acc, kHeadDim);
            }
            Clip(acc, &input[0][t * kWidth + h * kHeadDim], kHeadDim,
                 l.post.in_min, l.post.in_max);
          }
        });
  }

  std::vector<float> Run(const AudioFeatures& features,
                         const std::function<bool()>& cancelled) {
    // Half the host threads: a clip has few rows, and waking more takes longer
    // than their work.
    const host::SharePool share(0, 2);
    const int frames = int(features.mask.size());
    const int valid_frames =
        int(std::count(features.mask.begin(), features.mask.end(), 1));
    const int n0 = (frames + 1) / 2, n = (n0 + 1) / 2;
    const std::size_t valid = features.soft_tokens();
    if (frames <= 0 || frames > int(kMaxFrames) || valid == 0 ||
        features.values.size() != std::size_t(frames) * kBins)
      throw std::invalid_argument(
          "embedding_gemma2: invalid audio feature shape");
    const std::size_t rows = std::size_t(n);
    Grow(conv0, std::size_t(n0) * 64 * 128);
    Grow(conv1, rows * 32 * 32);
    for (auto* b : {&state, &update, &q, &k, &v, &context})
      Grow(*b, rows * kWidth);
    for (auto& x : input)
      Grow(x, rows * kWidth);
    Grow(temp, rows * kFfn);
    Grow(projected, rows * kOut);

    gemm.Enter(n);
    Conv(features.values.data(), conv0_w.data(), conv0_norm.data(),
         conv0.data(), frames, int(kBins), 1, 128, valid_frames);
    Conv(conv0.data(), conv1_w.data(), conv1_norm.data(), conv1.data(), n0, 64,
         128, 32, (valid_frames + 1) / 2);
    gemm.Run(input_proj, conv1.data(), n, state.data());

    // Work on whole rows between two products, in one pass over them.
    const auto each_row = [&](const auto& work) {
      host::ParallelFor(rows, kGrain, [&](std::size_t b, std::size_t e) {
        for (std::size_t row = b; row < e; ++row)
          work(row);
      });
    };
    each_row([&](std::size_t row) {
      Prepare(row, layers[0].ffn1.pre_norm, layers[0].ffn1.up);
    });
    for (std::size_t i = 0; i < kLayers; ++i) {
      const Layer& l = layers[i];
      if (cancelled && cancelled())
        throw std::runtime_error("audio encoding cancelled");
      Feed(l.ffn1, rows);
      each_row([&](std::size_t row) {
        AddHalf(l.ffn1, row);
        float* x = &update[row * kWidth];
        host::RmsNormRows(&state[row * kWidth], x, 1, kWidth,
                          l.norm_pre_attn.data(), kEps);
        std::size_t to = 0;
        for (const Linear* lin : {&l.q, &l.k, &l.v})
          Clip(x, &input[to++][row * kWidth], kWidth, lin->in_min, lin->in_max);
      });
      {
        const Epilogue epilogues[] = {ClipTo(l.q, q.data(), kWidth),
                                      ClipTo(l.k, k.data(), kWidth),
                                      ClipTo(l.v, v.data(), kWidth)};
        const gufo::npu::BfpGemm::Call calls[] = {
            {l.q.id, input[0].data(), n, nullptr, nullptr, &epilogues[0]},
            {l.k.id, input[1].data(), n, nullptr, nullptr, &epilogues[1]},
            {l.v.id, input[2].data(), n, nullptr, nullptr, &epilogues[2]}};
        gemm.Run(calls);
      }
      Attention(l, rows, valid);
      Product(l.post, input[0].data(), rows,
              ClipTo(l.post, update.data(), kWidth));
      each_row([&](std::size_t row) {
        host::AddNormRows(&state[row * kWidth], &update[row * kWidth], 1,
                          kWidth, l.norm_post_attn.data(), kEps, 1.0f);
        Prepare(row, l.lconv_pre, l.start);
      });
      // Light convolution: GLU, causal depthwise k = 5, norm, SiLU.
      Product(l.start, input[0].data(), rows, Gated(l.start, context.data()));
      each_row([&](std::size_t row) {
        float* __restrict x = &input[0][row * kWidth];
        std::fill_n(x, kWidth, 0.0f);
        for (std::size_t tap = row < 4 ? 4 - row : 0; tap < kTaps; ++tap) {
          const float* __restrict from = &context[(row + tap - 4) * kWidth];
          const float* __restrict w = &l.depthwise[tap * kWidth];
          for (std::size_t c = 0; c < kWidth; ++c)
            x[c] += from[c] * w[c];
        }
        host::RmsNormRows(x, x, 1, kWidth, l.conv_norm.data(), kEps);
        host::ActivateRows(x, 1, kWidth, nullptr, host::Activation::kSilu);
        Clip(x, kWidth, l.end.in_min, l.end.in_max);
      });
      Product(l.end, input[0].data(), rows, ClipTo(l.end, temp.data(), kWidth));
      each_row([&](std::size_t row) {
        float* __restrict s = &state[row * kWidth];
        const float* __restrict x = &temp[row * kWidth];
        for (std::size_t c = 0; c < kWidth; ++c)
          s[c] += x[c];
        Prepare(row, l.ffn2.pre_norm, l.ffn2.up);
      });
      Feed(l.ffn2, rows);
      each_row([&](std::size_t row) {
        AddHalf(l.ffn2, row);
        float* s = &state[row * kWidth];
        host::RmsNormRows(s, s, 1, kWidth, l.norm_out.data(), kEps);
        if (i + 1 < kLayers)
          Prepare(row, layers[i + 1].ffn1.pre_norm, layers[i + 1].ffn1.up);
      });
    }
    gemm.Run(output_proj, state.data(), n, projected.data());
    host::ParallelFor(rows, 16, [&](std::size_t b, std::size_t e) {
      for (std::size_t t = b; t < e; ++t)
        for (std::size_t c = 0; c < kOut; ++c)
          projected[t * kOut + c] += out_bias[c];
    });
    host::RmsNormRows(projected.data(), projected.data(), valid, kOut, nullptr,
                      kEps);
    std::vector<float> out(valid * kText);
    gemm.Run(projection, projected.data(), int(valid), out.data());
    host::RoundBf16(out.data(), out.size());
    return out;
  }
};

AudioTower::AudioTower(gufo::npu::BfpGemm& gemm, const std::string& model_dir)
    : impl_(std::make_unique<Impl>(gemm)) {
  impl_->Load(model_dir);
}

AudioTower::~AudioTower() = default;

std::vector<float> AudioTower::Run(const AudioFeatures& features,
                                   const std::function<bool()>& cancelled) {
  return impl_->Run(features, cancelled);
}

}  // namespace gufo::models::embedding_gemma2::npu
