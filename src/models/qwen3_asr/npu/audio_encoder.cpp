#include "src/models/qwen3_asr/npu/audio_encoder.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "src/families/qwen/npu/dense_weights.hpp"
#include "src/families/qwen/npu/instruction_file.hpp"

namespace gufo::models::qwen3_asr::npu {
namespace host = gufo::npu::host;
using gufo::npu::Error;
using gufo::npu::kDenseBlockBytes;
using gufo::npu::kDenseTileBlocks;

namespace {

constexpr unsigned kArgA = 3, kArgB = 4, kArgC = 5;
constexpr int kRowStride = 2 * AudioEncoderLayers::kHidden;
constexpr int kInputs = 64, kOutputs = 128;  // of a tile of weights
constexpr std::size_t kPlanWords = 16;

struct Product {
  int layer, K, N;
  bool biased;  // with its biases as a last K step
  std::string name;
  std::size_t b;  // offset in bfp16 blocks
};

// qwen3aud.py's layout (kernels/qwen3aud/plan.py): offsets in bf16 elements.
struct Variant {
  int M{}, runs_on{};  // rows; the variant whose program it is for
  std::size_t a_size{}, b_size{}, c_size{}, out{}, plan{};
  std::vector<std::int32_t> codes;
  std::vector<Product> products;
  // Where the weights of the first norm go; and per layer the biases of its
  // queries, keys and values, the weights of its second norm and of the next.
  std::size_t first_norm{};
  std::vector<std::array<std::size_t, 3>> vectors;
  gufo::npu::Instructions ins;
};

Variant ReadPlan(const std::filesystem::path& file) {
  std::ifstream in(file);
  if (!in)
    throw Error("AudioEncoderLayers: no plan " + file.string());
  Variant v;
  std::string line;
  while (std::getline(in, line)) {
    std::istringstream s(line);
    std::string key;
    s >> key;
    if (key == "M") {
      s >> v.M;
    } else if (key == "program") {
      s >> v.runs_on;
    } else if (key == "a_size") {
      s >> v.a_size;
    } else if (key == "b_size") {
      s >> v.b_size;
    } else if (key == "c_size") {
      s >> v.c_size;
    } else if (key == "out") {
      s >> v.out;
    } else if (key == "plan") {
      s >> v.plan;
      for (std::int32_t code; s >> code;)
        v.codes.push_back(code);
    } else if (key == "gemm") {
      Product p;
      s >> p.layer >> p.name >> p.K >> p.N >> p.biased >> p.b;
      v.products.push_back(p);
    } else if (key == "first_norm") {
      s >> v.first_norm;
    } else if (key == "vectors") {
      int layer;
      auto& at = v.vectors.emplace_back();
      s >> layer >> at[0] >> at[1] >> at[2];
    }
  }
  if (v.M <= 0 || v.codes.size() > kPlanWords - 2 || v.codes.empty() ||
      v.vectors.size() != AudioEncoderLayers::kLayers)
    throw Error("AudioEncoderLayers: bad plan " + file.string());
  return v;
}

}  // namespace

struct AudioEncoderLayers::Impl {
  std::map<int, gufo::npu::Program> programs;
  std::vector<Variant> variants;  // by increasing M
  // Shared by the variants, which agree on where the host writes.
  gufo::npu::Buffer a, b, c;

  // A product whose output n is row n of rows(n)'s matrix times the input, all
  // times scale(n). The input lacks the biases of `norm`: they fold into the
  // product's own, which it returns.
  template<typename Rows, typename Scale>
  std::vector<float> Pack(const Product& p, const Norm* norm, Rows rows,
                          Scale scale) {
    std::vector<float> biases(std::size_t(p.N)), shift;
    if (norm) {
      shift.resize(std::size_t(p.K));
      host::Bf16ToFloat(norm->bias, shift.data(), shift.size());
    }
    const std::size_t at = p.b * kDenseBlockBytes;
    auto* base = reinterpret_cast<std::uint8_t*>(b.data()) + at;
    gufo::npu::PackDenseWeights(
        p.K, p.N, p.biased, base, [&](int n, float* out) {
          const auto [linear, row] = rows(n);
          const float by = scale(n);
          host::Bf16ToFloat(linear.weight + std::size_t(row) * std::size_t(p.K),
                            out, std::size_t(p.K));
          double bias = host::Bf16ToFloat(linear.bias[row]);
          for (std::size_t i = 0; i < shift.size(); ++i)
            bias += double(out[i]) * double(shift[i]);
          for (int i = 0; i < p.K; ++i)
            out[i] *= by;
          biases[std::size_t(n)] = float(bias) * by;
        });
    const int steps = p.K / kInputs + p.biased;
    const std::size_t tile = kDenseTileBlocks * kDenseBlockBytes;
    if (p.biased)
      for (int t = 0; t < p.N / kOutputs; ++t) {
        auto* to = base + std::size_t(t * steps + steps - 1) * tile;
        std::memset(to, 0, tile);
        host::FloatToBf16(biases.data() + t * kOutputs,
                          reinterpret_cast<std::uint16_t*>(to), kOutputs);
      }
    b.ToDevice(at, std::size_t(p.N / kOutputs * steps) * tile);
    return biases;
  }
  void WriteNorm(std::size_t at, const Norm& norm) {
    std::memcpy(c.data() + at * 2, norm.weight, kHidden * 2);
    c.ToDevice(at * 2, kHidden * 2);
  }
};

AudioEncoderLayers::AudioEncoderLayers() = default;
AudioEncoderLayers::~AudioEncoderLayers() = default;
AudioEncoderLayers::AudioEncoderLayers(AudioEncoderLayers&&) noexcept = default;
AudioEncoderLayers& AudioEncoderLayers::operator=(
    AudioEncoderLayers&&) noexcept = default;

AudioEncoderLayers AudioEncoderLayers::Open(gufo::npu::Device& device,
                                            const std::filesystem::path& dir) {
  AudioEncoderLayers e;
  e.impl_ = std::make_unique<Impl>();
  auto& m = *e.impl_;
  std::error_code ec;
  for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
    const std::string name = entry.path().filename().string();
    if (!name.starts_with("qwen3aud_") || !name.ends_with("_plan.txt"))
      continue;
    Variant v = ReadPlan(entry.path());
    const auto stem = [&](int rows) {
      return (dir / ("qwen3aud_" + std::to_string(rows))).string();
    };
    if (!m.programs.contains(v.runs_on))
      m.programs[v.runs_on] =
          gufo::npu::Program::Load(device, stem(v.runs_on) + ".xclbin");
    const auto words =
        gufo::npu::ReadCompressedInstructions(stem(v.M) + ".bin.gz");
    v.ins = m.programs[v.runs_on].AllocateInstructions(words.size());
    v.ins.Assign(words);
    m.variants.push_back(std::move(v));
  }
  if (m.variants.empty())
    throw Error("AudioEncoderLayers: no qwen3aud program in " + dir.string());
  std::ranges::sort(m.variants, {}, &Variant::M);
  Variant& most = m.variants.back();
  for (const Variant& v : m.variants)
    if (v.a_size != most.a_size || v.b_size != most.b_size ||
        v.c_size > most.c_size || v.plan != most.plan ||
        v.vectors != most.vectors)
      throw Error("AudioEncoderLayers: variants disagree on the layout");
  const auto& program = m.programs[most.runs_on];
  m.a = program.Allocate(most.a_size * 2, kArgA);
  m.b = program.Allocate(most.b_size * kDenseBlockBytes, kArgB);
  m.c = program.Allocate(most.c_size * 2, kArgC);
  return e;
}

int AudioEncoderLayers::max_rows() const noexcept {
  return impl_->variants.back().M;
}

void AudioEncoderLayers::SetLayer(int layer, const Layer& w) {
  auto& m = *impl_;
  const Variant& v = m.variants.back();
  const auto at = v.vectors[std::size_t(layer)];
  m.WriteNorm(layer == 0 ? v.first_norm : v.vectors[std::size_t(layer) - 1][2],
              w.attention_norm);
  m.WriteNorm(at[1], w.ffn_norm);
  const auto one = [](int) { return 1.0f; };
  const auto all = [](const Linear& linear) {
    return [&linear](int n) { return std::pair(linear, n); };
  };
  for (const Product& p : v.products) {
    if (p.layer != layer)
      continue;
    if (p.name == "qkv") {
      // The queries carry the scale of the scores: log2(e) / sqrt(64).
      const auto biases = m.Pack(
          p, &w.attention_norm,
          [&](int n) {
            const Linear* parts[] = {&w.q, &w.k, &w.v};
            return std::pair(*parts[n / kHidden], n % kHidden);
          },
          [](int n) {
            return n < kHidden ? float(1.4426950408889634 / 8) : 1.0f;
          });
      host::FloatToBf16(biases.data(),
                        reinterpret_cast<std::uint16_t*>(m.c.data()) + at[0],
                        biases.size());
      m.c.ToDevice(at[0] * 2, biases.size() * 2);
    } else if (p.name == "out") {
      m.Pack(p, nullptr, all(w.out), one);
    } else if (p.name == "fc1") {
      m.Pack(p, &w.ffn_norm, all(w.fc1), one);
    } else if (p.name == "fc2") {
      m.Pack(p, nullptr, all(w.fc2), one);
    } else {
      throw Error("AudioEncoderLayers: unknown product " + p.name);
    }
  }
}

void AudioEncoderLayers::SetProjections(const Norm& norm, const Linear& first,
                                        const Linear& second) {
  auto& m = *impl_;
  const Variant& v = m.variants.back();
  m.WriteNorm(v.vectors.back()[2], norm);
  for (const Product& p : v.products) {
    if (p.layer != kLayers)
      continue;
    const Linear& linear = p.name == "proj1" ? first : second;
    m.Pack(
        p, p.name == "proj1" ? &norm : nullptr,
        [&](int n) { return std::pair(linear, n); }, [](int) { return 1.0f; });
  }
}

std::uint16_t* AudioEncoderLayers::Addend(int row, int which) {
  return reinterpret_cast<std::uint16_t*>(impl_->a.data()) +
         std::size_t(row) * kRowStride + std::size_t(which) * kHidden;
}

void AudioEncoderLayers::Run(int rows, float* out) {
  auto& m = *impl_;
  const auto v = std::ranges::find_if(
      m.variants, [&](const Variant& v) { return v.M >= rows; });
  if (rows <= 0 || v == m.variants.end())
    throw Error("AudioEncoderLayers: " + std::to_string(rows) +
                " rows exceed " + std::to_string(max_rows()));
  std::memset(Addend(rows, 0), 0, std::size_t(v->M - rows) * kRowStride * 2);
  m.a.ToDevice(0, std::size_t(v->M) * kRowStride * 2);
  std::array<std::int32_t, kPlanWords> plan{};
  std::ranges::copy(v->codes, plan.begin());
  plan[kPlanWords - 2] = v->M;
  plan[kPlanWords - 1] = rows;
  std::memcpy(m.c.data() + v->plan * 2, plan.data(), sizeof(plan));
  m.c.ToDevice(v->plan * 2, sizeof(plan));
  m.programs[v->runs_on].Start(v->ins, {&m.a, &m.b, &m.c}).Wait();
  m.a.FromDevice(v->out * 2, std::size_t(rows) * kOutput * 2);
  const auto* y = reinterpret_cast<const std::uint16_t*>(m.a.data()) + v->out;
  host::ParallelFor(std::size_t(rows), 32, [&](std::size_t lo, std::size_t hi) {
    host::Bf16ToFloat(y + lo * kOutput, out + lo * kOutput,
                      (hi - lo) * kOutput);
  });
}

}  // namespace gufo::models::qwen3_asr::npu
