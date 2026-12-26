// What `--npu` runs on the CPU: the text encoder (npu/encoder_cpu.hpp) against
// the float32 reference on two layers of random weights, and the vision tower's
// attention (npu/patch_attention.hpp) against a plain loop. A text must also
// have the same embedding alone and among others. Skips (77) without AVX-512
// with BF16.

#include "src/models/embedding_gemma2/npu/encoder_cpu.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <random>
#include <string>
#include <vector>

#include "src/models/embedding_gemma2/config.hpp"
#include "src/models/embedding_gemma2/loader.hpp"
#include "src/models/embedding_gemma2/npu/patch_attention.hpp"
#include "src/models/embedding_gemma2/reference/cpu_encoder.hpp"
#include "src/models/embedding_gemma2/tensor.hpp"

namespace gemma = gufo::models::embedding_gemma2;
using gemma::npu::PatchAttention;

namespace {

std::mt19937 rng(7);

// Truncated, so that the bits are exact BF16 values.
std::uint16_t Bits(float x) {
  return std::uint16_t(std::bit_cast<std::uint32_t>(x) >> 16);
}
float Value(std::uint16_t x) {
  return std::bit_cast<float>(std::uint32_t(x) << 16);
}

double Off(const std::vector<float>& a, const std::vector<float>& b) {
  double off = 0, power = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    off += std::pow(double(a[i]) - b[i], 2);
    power += std::pow(double(b[i]), 2);
  }
  return std::sqrt(off / power);
}

// The checkpoint's geometry, with a small vocabulary.
struct Model {
  gemma::TextConfig config;
  std::deque<std::vector<std::uint16_t>> data;
  gemma::TensorStore store;

  template<typename Next>
  void Add(const std::string& name, std::vector<std::uint64_t> shape,
           const Next& next) {
    std::size_t count = 1;
    for (const std::uint64_t n : shape)
      count *= n;
    std::vector<std::uint16_t>& bits = data.emplace_back(count);
    std::ranges::generate(bits, [&] { return Bits(next()); });
    (void)store.Add({.name = gemma::kTextTensorPrefix + name,
                     .dtype = gemma::DType::kBF16,
                     .shape = std::move(shape),
                     .data = reinterpret_cast<const std::byte*>(bits.data()),
                     .byte_count = count * 2});
  }
  void Matrix(const std::string& name, std::uint32_t out, std::uint32_t in) {
    std::normal_distribution<float> normal(0.F, 1.F / std::sqrt(float(in)));
    Add(name + ".weight", {out, in}, [&] { return normal(rng); });
  }
  // Near 1, so that a swapped or ignored weight changes the result.
  void Norm(const std::string& name, std::uint32_t n) {
    std::uniform_real_distribution<float> uniform(0.5F, 1.5F);
    Add(name + ".weight", {n}, [&] { return uniform(rng); });
  }

  Model() {
    config.vocab_size = 64;
    config.num_hidden_layers = 2;
    config.layers = {{},
                     {.type = gemma::LayerType::kFullAttention,
                      .head_dim = 512,
                      .num_key_value_heads = 1,
                      .rope_theta = 1e6F}};
    const std::uint32_t h = config.hidden_size,
                        side = config.hidden_size_per_layer_input;
    Matrix("embed_tokens", config.vocab_size, h);
    Matrix("ple.per_layer_model_projection", 2 * side, h);
    Norm("ple.per_layer_projection_norm", side);
    Norm("norm", h);
    Matrix("embedding_projection", config.embedding_dim, h);
    for (std::uint32_t l = 0; l < 2; ++l) {
      const std::string p = "layers." + std::to_string(l) + ".";
      const std::uint32_t d = config.layers[l].head_dim,
                          q = config.num_attention_heads * d,
                          k = config.layers[l].num_key_value_heads * d;
      Matrix(p + "self_attn.q_proj", q, h);
      Matrix(p + "self_attn.k_proj", k, h);
      Matrix(p + "self_attn.v_proj", k, h);
      Matrix(p + "self_attn.o_proj", h, q);
      Matrix(p + "mlp.gate_proj", config.intermediate_size, h);
      Matrix(p + "mlp.up_proj", config.intermediate_size, h);
      Matrix(p + "mlp.down_proj", h, config.intermediate_size);
      Matrix(p + "ple_block.per_layer_input_gate", side, h);
      Matrix(p + "ple_block.per_layer_projection", h, side);
      for (const char* name :
           {"input_layernorm", "post_attention_layernorm",
            "pre_feedforward_layernorm", "post_feedforward_layernorm",
            "ple_block.post_per_layer_input_norm"})
        Norm(p + name, h);
      // Small: the scores have no other scale.
      std::uniform_real_distribution<float> uniform(0.1F, 0.3F);
      Add(p + "self_attn.q_norm.weight", {d}, [&] { return uniform(rng); });
      Add(p + "self_attn.k_norm.weight", {d}, [&] { return uniform(rng); });
      Add(p + "layer_scalar", {1}, [&] { return 0.75F + 0.125F * float(l); });
    }
  }
};

bool TestEncoder() {
  const Model model;
  const gemma::reference::CpuEncoder reference(model.config, model.store);
  gemma::npu::CpuEncoder encoder(model.config, model.store);
  // One row, odd ones, and together so many that each thread keeps its rows,
  // a number that is no multiple of theirs.
  std::vector<std::uint32_t> tokens;
  std::vector<std::size_t> starts{0};
  std::uniform_int_distribution<std::uint32_t> any(0,
                                                   model.config.vocab_size - 1);
  for (const std::size_t length : {1, 2, 13, 40, 100, 128, 31, 120}) {
    for (std::size_t i = 0; i < length; ++i)
      tokens.push_back(any(rng));
    starts.push_back(tokens.size());
  }
  const auto together = encoder.Run(tokens, starts);
  bool ok = together.size() + 1 == starts.size();
  for (std::size_t i = 0; ok && i < together.size(); ++i) {
    const std::span<const std::uint32_t> text(
        tokens.begin() + std::ptrdiff_t(starts[i]),
        tokens.begin() + std::ptrdiff_t(starts[i + 1]));
    const std::vector<std::size_t> whole{0, text.size()};
    const bool same = encoder.Run(text, whole)[0] == together[i];
    const double off = Off(together[i], reference.Embed(text));
    std::printf("%3zu tokens: relative error %.5f%s\n", text.size(), off,
                same ? "" : ", another embedding alone");
    ok = same && off < 0.01;
  }
  return ok;
}

bool TestPatchAttention() {
  constexpr std::size_t kH = PatchAttention::kHeads, kD = PatchAttention::kDim,
                        kW = PatchAttention::kWidth, kAxis = kD / 2;
  constexpr double kTheta = 100, kEps = 1e-6;
  PatchAttention attention;
  std::vector<float> norms[2];
  std::uniform_real_distribution<float> uniform(0.2F, 0.6F);
  for (auto& norm : norms) {
    norm.resize(kD);
    std::ranges::generate(norm, [&] { return uniform(rng); });
  }
  std::normal_distribution<float> normal;
  bool ok = true;
  // None is a whole number of vectors; the last panel of keys has 4, 1, 3 and 2
  // of them. The smaller ones reuse the buffers.
  for (const auto& [rows, columns] :
       {std::pair{9, 21}, std::pair{9, 15}, std::pair{9, 12}, std::pair{6, 9},
        std::pair{6, 3}}) {
    const std::size_t patches = std::size_t(rows) * std::size_t(columns);
    std::vector<std::uint16_t> qkv(patches * 3 * kW), context(patches * kW);
    std::ranges::generate(qkv, [&] { return Bits(normal(rng)); });
    attention.Begin(std::size_t(rows), std::size_t(columns), float(kTheta));
    attention.Run(qkv.data(), norms[0], norms[1], float(kEps), context.data());

    // [patch][queries | keys | values][head][dim], normed and rotated.
    std::vector<double> x(qkv.size());
    std::ranges::transform(qkv, x.begin(), Value);
    for (std::size_t at = 0; at < x.size(); at += kD) {
      const std::size_t which = at / kW % 3, patch = at / kW / 3;
      double sum = 0;
      for (std::size_t i = 0; i < kD; ++i)
        sum += x[at + i] * x[at + i];
      const double scale = 1 / std::sqrt(sum / double(kD) + kEps);
      for (std::size_t i = 0; i < kD; ++i)
        x[at + i] *= scale * (which < 2 ? double(norms[which][i]) : 1.0);
      for (std::size_t axis = 0; which < 2 && axis < 2; ++axis) {
        const std::size_t position =
            axis ? patch / std::size_t(columns) : patch % std::size_t(columns);
        double* const part = x.data() + at + axis * kAxis;
        for (std::size_t i = 0; i < kAxis / 2; ++i) {
          const double a = double(position) *
                           std::pow(kTheta, -2.0 * double(i) / double(kAxis));
          const double u = part[i], v = part[i + kAxis / 2];
          part[i] = u * std::cos(a) - v * std::sin(a);
          part[i + kAxis / 2] = v * std::cos(a) + u * std::sin(a);
        }
      }
    }
    std::vector<float> expected(context.size()), got(context.size());
    std::ranges::transform(context, got.begin(), Value);
    std::vector<double> weights(patches);
    for (std::size_t p = 0; p < patches; ++p)
      for (std::size_t h = 0; h < kH; ++h) {
        const auto row = [&](std::size_t patch, std::size_t which) {
          return x.data() + (patch * 3 + which) * kW + h * kD;
        };
        double total = 0;
        for (std::size_t k = 0; k < patches; ++k) {
          double dot = 0;
          for (std::size_t i = 0; i < kD; ++i)
            dot += row(p, 0)[i] * row(k, 1)[i];
          total += weights[k] = std::exp(dot);
        }
        for (std::size_t i = 0; i < kD; ++i) {
          double sum = 0;
          for (std::size_t k = 0; k < patches; ++k)
            sum += weights[k] / total * row(k, 2)[i];
          expected[p * kW + h * kD + i] = float(sum);
        }
      }
    const double off = Off(got, expected);
    std::printf("%d x %d patches: relative error %.5f\n", rows, columns, off);
    ok = ok && off < 0.02;
  }
  return ok;
}

}  // namespace

int main() {
  bool ran = false, ok = true;
  if (gemma::npu::CpuEncoder::Supported()) {
    ran = true;
    ok = TestEncoder();
  }
  if (PatchAttention::Supported()) {
    ran = true;
    ok = TestPatchAttention() && ok;
  }
  if (!ran) {
    std::printf("SKIP: no AVX-512 with BF16\n");
    return 77;
  }
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return !ok;
}
