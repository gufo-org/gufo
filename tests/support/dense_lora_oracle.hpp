#pragma once

#include <hip/hip_fp16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>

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

inline bool BitEqual(std::span<const float> a, std::span<const float> b) {
  return a.size() == b.size() && !a.empty() &&
         std::memcmp(a.data(), b.data(), a.size_bytes()) == 0;
}

// FP64 dot products and magnitude-weighted error bound from the side-path
// oracle. Read the original factors by name, independently of the device
// binder.
inline double ErrorRatio(const Site& site, std::span<const Adapter> adapters,
                         std::span<const float> x, std::span<const float> base,
                         std::span<const float> actual) {
  std::vector<double> expected(base.begin(), base.end()), bound(base.size());
  for (const auto& adapter : adapters) {
    const auto* ta = adapter.reference->FindTensor(site.name + ".lora_a");
    const auto* tb = adapter.reference->FindTensor(site.name + ".lora_b");
    const auto* a = static_cast<const float*>(ta->data);
    const auto* b = static_cast<const float*>(tb->data);
    const auto rank = ta->dimensions.at(1);
    const double m =
        adapter.scale *
        adapter.reference->GetMetadataFloat32("adapter.lora.alpha").value() /
        static_cast<float>(rank);
    for (std::size_t row = 0; row < x.size() / site.inputs; ++row) {
      std::vector<double> t(rank), magnitude(rank);
      for (std::size_t k = 0; k < rank; ++k)
        for (std::size_t i = 0; i < site.inputs; ++i) {
          const double v = static_cast<double>(x[row * site.inputs + i]) *
                           a[k * site.inputs + i];
          t[k] += v;
          magnitude[k] += std::abs(v);
        }
      for (std::size_t o = 0; o < site.outputs; ++o) {
        auto out = row * site.outputs + o;
        for (std::size_t k = 0; k < rank; ++k) {
          const double w = m * b[o * rank + k];
          expected[out] += w * t[k];
          bound[out] += std::abs(w) * magnitude[k];
        }
      }
    }
  }
  double worst = 0;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    const double tolerance = 2 * std::numeric_limits<float>::epsilon() *
                                 (std::abs(base[i]) + std::abs(expected[i])) +
                             1e-6 * bound[i];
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
    plan.Add(i, input.data(), output.data(), rows, nullptr);
    for (unsigned row = 0; row < rows; ++row)
      plan.Add(i, input.data() + row * site.inputs,
               single.data() + row * site.outputs, 1, nullptr);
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
    plan.AddFp16(i, fp16.data(), output.data(), rows, nullptr);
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
  plan.Add(2 * site.layer, primal, out.data(), 1, nullptr);
  const auto result = out.CopyToHost();
  const auto correct = ErrorRatio(site, adapters, row.tiled, zeros, result);
  const auto control = ErrorRatio(site, adapters, row.grouped, zeros, result);
  std::cout << "GDN independently constructed primal error/tolerance="
            << correct << " omitted permutation control=" << control << "\n";
  Require(correct <= 1 && control > 1,
          "GDN basis mismatch or insensitive fixture");
}
}  // namespace gufo::test::dense_lora
