#pragma once

#include <hip/hip_fp16.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>

#include "gufo/ext/experimental/device_lora.hpp"
#include "src/formats/gguf/cpp/gguf_reader.hpp"
#include "tests/fixtures/text_lora.hpp"
#include "tests/support/hip_device_buffer.hpp"

namespace gufo::test::dense_lora {
inline void Require(bool ok, const std::string& message) {
  if (!ok)
    throw std::runtime_error(message);
}

// Same asymmetric input generator as the original fixed-order row oracle.
class Generator {
public:
  explicit Generator(std::uint32_t seed) : state_(seed) {}
  float Next() {
    state_ = state_ * 1664525U + 1013904223U;
    return static_cast<float>(state_ >> 8) / 8388608.0F - 1.0F;
  }

private:
  std::uint32_t state_;
};

struct Site {
  std::string name;
  std::uint32_t layer, inputs, outputs;
  bool recurrent, down;
  std::size_t id;
};

struct Adapter {
  std::unique_ptr<core::GgufReader> reference;
  ext::TextLoraRegistration registration;
  float scale;
};
inline std::shared_ptr<const ext::TextLoraSelection> Select(
    std::span<const Adapter> adapters) {
  auto terms = std::make_shared<ext::TextLoraSelection>();
  for (const auto& a : adapters) {
    auto& term = terms->emplace_back(
        ext::TextLoraTerm{a.registration.handle, a.scale, {}});
    for (auto rank : a.registration.ranks)
      term.multipliers.push_back(a.scale * a.registration.alpha / rank);
  }
  return terms;
}

// Only the storage types come from the device. Read the original factors
// by name from the file, independently of registration.
inline const hip::DeviceLoraFactor& DeviceFactor(const Adapter& adapter,
                                                 std::size_t site) {
  const auto& pairs =
      static_cast<const hip::DeviceLoraAdapter&>(*adapter.registration.handle)
          .pairs;
  const auto it = std::ranges::find(pairs, site, &hip::DeviceLoraFactor::site);
  Require(it != pairs.end(), "missing registered LoRA site");
  return *it;
}

inline std::vector<double> OriginalFactor(const core::GgufTensorInfo& tensor) {
  // GGUF data may be unaligned. Widen float32 subnormals from bits even
  // under x86 denormals-are-zero.
  std::vector<double> values(tensor.ElementCount());
  if (tensor.type == core::GgmlType::kF16) {
    std::vector<__half> raw(values.size());
    std::memcpy(raw.data(), tensor.data, raw.size() * sizeof(__half));
    std::ranges::transform(raw, values.begin(),
                           [](__half v) { return __half2float(v); });
  } else {
    Require(tensor.type == core::GgmlType::kF32, "unsupported oracle factor");
    std::vector<float> raw(values.size());
    std::memcpy(raw.data(), tensor.data, raw.size() * sizeof(float));
    std::ranges::transform(raw, values.begin(), [](float value) {
      const auto v = std::bit_cast<std::uint32_t>(value);
      if (v & 0x7F800000U)
        return static_cast<double>(value);
      const double magnitude = std::ldexp(double(v & 0x7FFFFFU), -149);
      return v >> 31 ? -magnitude : magnitude;
    });
  }
  return values;
}

// Half an ulp for normal values, or half a subnormal step. The latter
// includes the 2^-25 tie that rounds to zero. F16 files are already exact.
inline double StorageError(double value, bool rounded) {
  return rounded && value != 0 ? std::max(0x1p-11 * std::abs(value), 0x1p-25)
                               : 0;
}

// |m| (|b| sum |da x| + |db| sum |a x| + |db| sum |da x|).
inline double StorageSlack(double m, double b, bool round_b, double magnitude,
                           double a_error) {
  return std::abs(m) * (std::abs(b) * a_error +
                        StorageError(b, round_b) * (magnitude + a_error));
}

inline bool BitEqual(std::span<const float> a, std::span<const float> b) {
  return a.size() == b.size() && !a.empty() &&
         std::memcmp(a.data(), b.data(), a.size_bytes()) == 0;
}

// FP64 dot products against the original file, with separate allowances
// for float32 arithmetic and storage.
inline double ErrorRatio(const Site& site, std::span<const Adapter> adapters,
                         std::span<const float> x, std::span<const float> base,
                         std::span<const float> actual) {
  std::vector<double> expected(base.begin(), base.end()), bound(base.size()),
      slack(base.size());
  for (const auto& adapter : adapters) {
    const auto* ta = adapter.reference->FindTensor(site.name + ".lora_a");
    const auto* tb = adapter.reference->FindTensor(site.name + ".lora_b");
    const auto& pair = DeviceFactor(adapter, site.id);
    const auto a = OriginalFactor(*ta), b = OriginalFactor(*tb);
    const bool round_a = pair.a.half && ta->type == core::GgmlType::kF32;
    const bool round_b = pair.b.half && tb->type == core::GgmlType::kF32;
    const auto rank = ta->dimensions.at(1);
    const double m =
        adapter.scale *
        adapter.reference->GetMetadataFloat32("adapter.lora.alpha").value() /
        static_cast<float>(rank);
    for (std::size_t row = 0; row < x.size() / site.inputs; ++row) {
      std::vector<double> t(rank), magnitude(rank), a_error(rank);
      for (std::size_t k = 0; k < rank; ++k)
        for (std::size_t i = 0; i < site.inputs; ++i) {
          const double xi = x[row * site.inputs + i];
          const double ai = a[k * site.inputs + i];
          const double v = xi * ai;
          a_error[k] += StorageError(ai, round_a) * std::abs(xi);
          t[k] += v;
          magnitude[k] += std::abs(v);
        }
      for (std::size_t o = 0; o < site.outputs; ++o) {
        auto out = row * site.outputs + o;
        for (std::size_t k = 0; k < rank; ++k) {
          const double w = m * b[o * rank + k];
          expected[out] += w * t[k];
          bound[out] += std::abs(w) * magnitude[k];
          slack[out] += StorageSlack(m, b[o * rank + k], round_b, magnitude[k],
                                     a_error[k]);
        }
      }
    }
  }
  double worst = 0;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    const double tolerance = 2 * std::numeric_limits<float>::epsilon() *
                                 (std::abs(base[i]) + std::abs(expected[i])) +
                             1e-6 * bound[i] + slack[i];
    const double ratio =
        std::abs(actual[i] - expected[i]) / std::max(1e-30, tolerance);
    Require(std::isfinite(ratio), site.name + " nonfinite oracle error");
    worst = std::max(worst, ratio);
  }
  return worst;
}

inline void CheckSites(const hip::DeviceLoraPlan& plan,
                       std::span<const Site> sites,
                       std::span<const Adapter> adapters) {
  double worst = 0, half_worst = 0;
  constexpr unsigned rows = 5;
  for (std::size_t i = 0; i < sites.size(); ++i) {
    const auto& site = sites[i];
    Generator gen(0x9E3779B9U ^ static_cast<unsigned>(i));
    std::vector<float> x(rows * site.inputs), y(rows * site.outputs);
    for (auto& v : x)
      v = gen.Next();
    for (auto& v : y)
      v = gen.Next();
    DeviceBuffer<float> input(x), output(y), single(y);
    plan.Add(i, input.data(), output.data(), rows,
             hip::LowRankRegime::SmallRows, nullptr);
    for (unsigned row = 0; row < rows; ++row)
      plan.Add(i, input.data() + row * site.inputs,
               single.data() + row * site.outputs, 1,
               hip::LowRankRegime::SmallRows, nullptr);
    const auto result = output.CopyToHost();
    Require(BitEqual(result, single.CopyToHost()),
            site.name + " single and batched rows differ");
    worst = std::max(worst, ErrorRatio(site, adapters, x, y, result));
    std::vector<__half> half(x.size());
    for (std::size_t j = 0; j < x.size(); ++j) {
      half[j] = __float2half(x[j]);
      x[j] = __half2float(half[j]);
    }
    DeviceBuffer<__half> fp16(half);
    output.CopyFrom(y);
    plan.AddFp16(i, fp16.data(), output.data(), rows,
                 hip::LowRankRegime::SmallRows, nullptr);
    half_worst = std::max(
        half_worst, ErrorRatio(site, adapters, x, y, output.CopyToHost()));
  }
  std::cout << "sites=" << sites.size() << " rows/site=" << rows
            << " FP32 worst=" << worst << " FP16 worst=" << half_worst
            << " limit=1\n";
  Require(worst <= 1 && half_worst <= 1, "per-site FP64 delta mismatch");
}

inline void WriteDenseFixture(std::string_view arch,
                              std::span<const Site> sites,
                              const std::filesystem::path& path,
                              unsigned seed) {
  std::vector<test_fixture::FactorFixture> factors;
  auto metadata = test_fixture::TextLoraMetadata(arch);
  metadata.AddMetadataFloat32("adapter.lora.alpha", 0.0625F);
  for (const auto& s : sites) {
    constexpr std::array ranks{1U, 3U, 7U};
    auto rank = ranks[(s.layer + seed + s.down) % ranks.size()];
    factors.push_back({s.name + ".lora_a", {s.inputs, rank}});
    factors.push_back({s.name + ".lora_b", {rank, s.outputs}});
  }
  test_fixture::WriteTextLora(path, std::move(metadata), factors, seed);
}
// One row from zero recurrent history has a closed form. The reference walks
// grouped PEFT value heads. The HIP recurrence consumes converter-tiled V and
// gate projections and feeds the real bound ssm_out update.
struct GdnOracleRow {
  std::vector<float> qkv, gate, tiled, grouped;
};
template<class OutputGate>
GdnOracleRow MakeGdnOracleRow(unsigned keys, unsigned heads, unsigned dim,
                              OutputGate output_gate) {
  const auto copies = heads / keys, inner = heads * dim, qk = keys * dim;
  auto silu = [](double x) { return x / (1 + std::exp(-x)); };
  Generator gen(1323);
  std::vector<float> qkv(2 * qk + inner), gate(inner), values(inner),
      gates(inner), reference(inner), grouped(inner);
  for (auto& v : qkv)
    v = gen.Next();
  for (auto& v : values)
    v = gen.Next();
  for (auto& v : gates)
    v = gen.Next();
  for (unsigned g = 0; g < keys; ++g) {
    double kk = 0, qq = 0, kq = 0;
    for (unsigned j = 0; j < dim; ++j) {
      const double q = silu(qkv[g * dim + j]), k = silu(qkv[qk + g * dim + j]);
      kk += k * k;
      qq += q * q;
      kq += k * q;
    }
    const double beta_kq =
        0.5 * kq / std::sqrt((kk + 1e-6) * (qq + 1e-6) * dim);
    for (unsigned rep = 0; rep < copies; ++rep) {
      const unsigned logical = (g * copies + rep) * dim,
                     tiled = (rep * keys + g) * dim;
      double norm = 0;
      for (unsigned j = 0; j < dim; ++j) {
        auto raw = silu(values[logical + j]) * beta_kq;
        norm += raw * raw;
        qkv[2 * qk + tiled + j] = values[logical + j];
        gate[tiled + j] = gates[logical + j];
      }
      for (unsigned j = 0; j < dim; ++j)
        grouped[logical + j] = reference[tiled + j] = static_cast<float>(
            silu(values[logical + j]) * beta_kq / std::sqrt(norm / dim + 1e-6) *
            output_gate(gates[logical + j]));
    }
  }
  return {std::move(qkv), std::move(gate), std::move(reference),
          std::move(grouped)};
}
inline void CheckGdnUpdate(const hip::DeviceLoraPlan& plan, const Site& site,
                           std::span<const Adapter> adapters,
                           const GdnOracleRow& row, const float* primal) {
  std::vector<float> zeros(site.outputs);
  DeviceBuffer<float> out(zeros);
  plan.Add(2 * site.layer, primal, out.data(), 1, hip::LowRankRegime::SmallRows,
           nullptr);
  const auto result = out.CopyToHost();
  const auto correct = ErrorRatio(site, adapters, row.tiled, zeros, result);
  const auto control = ErrorRatio(site, adapters, row.grouped, zeros, result);
  std::cout << "GDN independently constructed primal error/tolerance="
            << correct << " omitted permutation control=" << control << "\n";
  Require(correct <= 1 && control > 1,
          "GDN basis mismatch or insensitive fixture");
}
}  // namespace gufo::test::dense_lora
