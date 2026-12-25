#pragma once

#include <hip/hip_fp16.h>

#include <algorithm>
#include <array>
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

struct RowLayout {
  std::size_t rows, width, stride{0};  // values; stride 0: width
};

// Device rows of F16 (`half`) or F32 values, packed and as F32.
inline std::vector<float> DownloadRows(const void* device, RowLayout layout,
                                       bool half) {
  const auto [rows, width, stride] = layout;
  const std::size_t bytes = half ? sizeof(__half) : sizeof(float);
  std::vector<__half> halves(half ? rows * width : 0);
  std::vector<float> values(rows * width);
  void* host = half ? static_cast<void*>(halves.data()) : values.data();
  HIP_CHECK(hipMemcpy2D(host, width * bytes, device,
                        (stride ? stride : width) * bytes, width * bytes, rows,
                        hipMemcpyDeviceToHost));
  std::ranges::transform(halves, values.begin(),
                         [](__half v) { return __half2float(v); });
  return values;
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
  if (tensor.type != core::GgmlType::kF16)
    return test_fixture::ReadFloatFactor(tensor);
  std::vector<double> values(tensor.ElementCount());
  std::vector<__half> raw(values.size());
  std::memcpy(raw.data(), tensor.data, raw.size() * sizeof(__half));
  std::ranges::transform(raw, values.begin(),
                         [](__half v) { return __half2float(v); });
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

// One row of a pair's update in FP64: t_k, sum_i |a_ki x_i|, and the input
// error the matrix-regime F16 tile may add to t_k. FP32 input enters the tile
// as halves scaled per class (eight contiguous runs of the 16-wide steps) by
// a power of two, so an element rounds within 2^-11 |x_i|, or 2^-39 of its
// class's largest |x| below the half normal range.
struct RankVector {
  std::vector<double> t, magnitude, input_error, a_error;
  // max_k (sum_i |a_ki x_i| + input_error_k): float32 accumulation can leave
  // a cancelled t_k as large as its absolute sum, and the largest t of each
  // pass of 64 ranks sets that pass's half scale; the whole vector's largest
  // bounds every pass's.
  double largest = 0;
};
inline RankVector Shrink(std::span<const double> a, std::span<const float> x,
                         std::size_t rank, bool half_input,
                         bool round_a = false) {
  RankVector r{std::vector<double>(rank), std::vector<double>(rank),
               std::vector<double>(rank), std::vector<double>(rank)};
  const std::size_t steps = x.size() / 16;
  std::vector<double> top(x.size());
  for (std::size_t c = 0; c < 8; ++c) {
    const std::size_t first = c * steps / 8 * 16,
                      end = c == 7 ? x.size() : (c + 1) * steps / 8 * 16;
    double largest = 0;
    for (std::size_t i = first; i < end; ++i)
      largest = std::max(largest, std::abs(static_cast<double>(x[i])));
    std::fill(top.begin() + first, top.begin() + end, largest);
  }
  for (std::size_t k = 0; k < rank; ++k) {
    for (std::size_t i = 0; i < x.size(); ++i) {
      const double v = a[k * x.size() + i] * static_cast<double>(x[i]);
      r.t[k] += v;
      r.magnitude[k] += std::abs(v);
      r.a_error[k] +=
          StorageError(a[k * x.size() + i], round_a) * std::abs(double(x[i]));
      if (!half_input)
        r.input_error[k] +=
            std::abs(a[k * x.size() + i]) *
            (0x1p-11 * std::abs(double(x[i])) + 0x1p-39 * top[i]);
    }
    r.largest = std::max(r.largest, r.magnitude[k] + r.input_error[k]);
  }
  return r;
}

// The tile is lossy. Relative L2 vs FP64 on gfx1151 with F16 factors,
// original mean -> tile mean / worst (128 rows unless noted):
// Pi attn_output r48 1.8e-7 -> 2.3e-4 / 3.2e-4, trial-217 r50
// 5.2e-8 -> 7.1e-5 / 2.6e-4, AtomicChat r16 (32 rows) 1.1e-7 ->
// 2.9e-4 / 3.9e-4. Our 140 synthetic cells had median 2.2e-4, max 3.3e-4.
// This is a per-output bound. A rank sum of 1 + 2^-11 rounded to 1
// used 97.6% of the extra allowance after the float32 bound.
//
// The F16 tile's error beyond the float32 oracle's, for one output with
// weights w_k = multiplier * b_ok and float32 bound sum_k |w_k| magnitude_k:
// the input error above; the rank vector rounded to half after a scale per
// row and pass of 64 ranks set by the pass's largest computed |t_k|, within
// (2^-11 + 2^-39) of the largest absolute sum (RankVector::largest); and
// float32 accumulation over 64 ranks per pass in the expand, one rounding
// per pass's term, and over 16-wide steps, class chains of in / 128 steps and
// eight classes in the shrink. Up to eight passes add to y in order; the
// caller's 2 eps (|y0| + |expected|) and 1e-6 bound terms cover those adds.
inline double TileSlack(const RankVector& r, std::span<const double> w,
                        double bound, std::size_t in) {
  constexpr double eps = std::numeric_limits<float>::epsilon();
  double weights = 0, input = 0;
  for (std::size_t k = 0; k < w.size(); ++k) {
    weights += std::abs(w[k]);
    input += std::abs(w[k]) * r.input_error[k];
  }
  const double passes = static_cast<double>((w.size() + 63) / 64);
  return input + (0x1p-11 + 0x1p-39 + 64 * eps) * r.largest * weights +
         (static_cast<double>(in) / 128 + 23 + passes) * eps * bound;
}

// FP64 dot products against the original file, with separate allowances
// for float32 arithmetic, factor storage and (where used) the F16 tile.
inline double ErrorRatio(
    const Site& site, std::span<const Adapter> adapters,
    std::span<const float> x, std::span<const float> base,
    std::span<const float> actual,
    hip::LowRankRegime regime = hip::LowRankRegime::SmallRows,
    bool half_input = false) {
  std::vector<double> expected(base.begin(), base.end()), bound(base.size()),
      slack(base.size());
  for (const auto& adapter : adapters) {
    const auto* ta = adapter.reference->FindTensor(site.name + ".lora_a");
    const auto* tb = adapter.reference->FindTensor(site.name + ".lora_b");
    const auto& pair = DeviceFactor(adapter, site.id);
    const auto a = OriginalFactor(*ta), b = OriginalFactor(*tb);
    const bool round_a = pair.a.half && ta->type != core::GgmlType::kF16;
    const bool round_b = pair.b.half && tb->type != core::GgmlType::kF16;
    const auto rank = ta->dimensions.at(1);
    const double m =
        adapter.scale *
        adapter.reference->GetMetadataFloat32("adapter.lora.alpha").value() /
        static_cast<float>(rank);
    // As LaunchLowRankAdd routes: FP32 input wider than 2,048 takes the tile
    // only from rank 16, and multipliers outside [2^-80, 2^24] never.
    const bool tile = regime == hip::LowRankRegime::Matrix &&
                      rank > hip::kLowRankChunk && pair.a.half && pair.b.half &&
                      site.inputs != 0 && site.inputs % 16 == 0 &&
                      (half_input || site.inputs <= 2048 || rank >= 16) &&
                      std::abs(m) >= 0x1p-80 && std::abs(m) <= 0x1p24;
    std::vector<double> w(rank);
    for (std::size_t row = 0; row < x.size() / site.inputs; ++row) {
      const auto r = Shrink(a, x.subspan(row * site.inputs, site.inputs), rank,
                            half_input, round_a);
      for (std::size_t o = 0; o < site.outputs; ++o) {
        auto out = row * site.outputs + o;
        double pair_bound = 0;
        for (std::size_t k = 0; k < rank; ++k) {
          w[k] = m * b[o * rank + k];
          expected[out] += w[k] * r.t[k];
          pair_bound += std::abs(w[k]) * r.magnitude[k];
          slack[out] += StorageSlack(m, b[o * rank + k], round_b,
                                     r.magnitude[k], r.a_error[k]);
        }
        bound[out] += pair_bound;
        if (tile)
          slack[out] += TileSlack(r, w, pair_bound, site.inputs);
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

// Each regime with both input types: batched rows equal rows alone, bit for
// bit, and every row is within its regime's FP64 bound.
inline void CheckSites(const hip::DeviceLoraPlan& plan,
                       std::span<const Site> sites,
                       std::span<const Adapter> adapters) {
  constexpr unsigned rows = 5;
  for (const auto regime :
       {hip::LowRankRegime::SmallRows, hip::LowRankRegime::Matrix}) {
    double worst = 0, half_worst = 0;
    for (std::size_t i = 0; i < sites.size(); ++i) {
      const auto& site = sites[i];
      Generator gen(0x9E3779B9U ^ static_cast<unsigned>(i));
      std::vector<float> x(rows * site.inputs), y(rows * site.outputs);
      for (auto& v : x)
        v = gen.Next();
      for (auto& v : y)
        v = gen.Next();
      std::vector<__half> half(x.size());
      std::vector<float> rounded(x.size());
      for (std::size_t j = 0; j < x.size(); ++j) {
        half[j] = __float2half(x[j]);
        rounded[j] = __half2float(half[j]);
      }
      DeviceBuffer<float> input(x), output(y), single(y);
      DeviceBuffer<__half> fp16(half);
      for (const bool is_half : {false, true}) {
        const auto add = [&](unsigned first, unsigned count, float* out) {
          if (is_half)
            plan.AddFp16(i, fp16.data() + first * site.inputs, out, count,
                         regime, nullptr);
          else
            plan.Add(i, input.data() + first * site.inputs, out, count, regime,
                     nullptr);
        };
        output.CopyFrom(y);
        single.CopyFrom(y);
        add(0, rows, output.data());
        for (unsigned row = 0; row < rows; ++row)
          add(row, 1, single.data() + row * site.outputs);
        const auto result = output.CopyToHost();
        Require(BitEqual(result, single.CopyToHost()),
                site.name + " single and batched rows differ");
        const double ratio = ErrorRatio(site, adapters, is_half ? rounded : x,
                                        y, result, regime, is_half);
        (is_half ? half_worst : worst) =
            std::max(is_half ? half_worst : worst, ratio);
      }
    }
    std::cout << "sites=" << sites.size() << " rows/site=" << rows
              << (regime == hip::LowRankRegime::Matrix ? " matrix"
                                                       : " small rows")
              << " FP32 worst=" << worst << " FP16 worst=" << half_worst
              << " limit=1\n";
    Require(worst <= 1 && half_worst <= 1, "per-site FP64 delta mismatch");
  }
}

inline void WriteDenseFixture(std::string_view arch,
                              std::span<const Site> sites,
                              const std::filesystem::path& path, unsigned seed,
                              unsigned fixed_rank = 0) {
  std::vector<test_fixture::FactorFixture> factors;
  auto metadata = test_fixture::TextLoraMetadata(arch);
  metadata.AddMetadataFloat32("adapter.lora.alpha", 0.0625F);
  for (const auto& s : sites) {
    // Around the 4-wide chunk; 7 and 16 take the F16 tile in prefill.
    constexpr std::array ranks{1U, 3U, 7U, 16U};
    const auto rank = fixed_rank
                          ? fixed_rank
                          : ranks[(s.layer + seed + s.down) % ranks.size()];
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
