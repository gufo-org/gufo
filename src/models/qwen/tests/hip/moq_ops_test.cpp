// Mixture of Quants kernels (src/models/qwen/hip/moq_planes.hip): the
// IQ4_NL residual plane of an 8-bit (or 16-bit) reference over a 4-bit base,
// the prefill GEMM that sums the two planes, and the gate's top-1 minus top-2
// softmax margin.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <utility>
#include <vector>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include "src/families/qwen/kernels/ops/prefill_fp16.hpp"
#include "src/models/qwen/hip/detail/moq_planes.hpp"
#include "src/models/qwen/tests/hip/support/device.hpp"
#include "src/runtime/quant/ggml_dequant.hpp"

namespace {

constexpr std::size_t kBlock = 32;
constexpr std::size_t kBlockBytes = 18;
constexpr float kGrid[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                             1,    13,   25,  38,  53,  69,  89,  113};

void Check(bool ok, const char* what) {
  if (!ok) {
    std::cerr << "Mixture of Quants ops: " << what << "\n";
    std::exit(1);
  }
}

void HipCheck(hipError_t status, const char* what) {
  if (status != hipSuccess) {
    std::cerr << what << ": " << hipGetErrorString(status) << "\n";
    std::exit(1);
  }
}

struct Lcg {
  std::uint32_t state;
  float Uniform() {
    state = state * 1664525U + 1013904223U;
    return static_cast<float>(state >> 8) / 16777216.0F;
  }
  // Roughly normal (Irwin-Hall), mean 0, deviation `sigma`.
  float Normal(float sigma) {
    float sum = 0.0F;
    for (int i = 0; i < 12; ++i)
      sum += Uniform();
    return (sum - 6.0F) * sigma;
  }
};

float HalfToFloat(const std::uint8_t* p) {
  std::uint16_t bits = static_cast<std::uint16_t>(p[0] | (p[1] << 8));
  _Float16 h;
  std::memcpy(&h, &bits, sizeof(h));
  return static_cast<float>(h);
}

void FloatToHalf(float v, std::uint8_t* p) {
  const auto h = static_cast<_Float16>(v);
  std::uint16_t bits;
  std::memcpy(&bits, &h, sizeof(bits));
  p[0] = static_cast<std::uint8_t>(bits & 0xFFU);
  p[1] = static_cast<std::uint8_t>(bits >> 8);
}

// One IQ4_NL block's 32 values.
void DequantizeIq4Nl(const std::uint8_t* block, float* out) {
  const float d = HalfToFloat(block);
  for (std::size_t j = 0; j < kBlock / 2; ++j) {
    out[j] = d * kGrid[block[2 + j] & 0x0FU];
    out[j + kBlock / 2] = d * kGrid[block[2 + j] >> 4];
  }
}

// Encodes `values` (a whole number of blocks) as `type`, and returns the
// values the encoding holds, which are what the split must reproduce.
std::vector<std::uint8_t> Encode(gufo::core::GgmlType type,
                                 const std::vector<float>& values,
                                 std::vector<float>& held) {
  using gufo::core::GgmlType;
  const std::size_t n = values.size();
  held.assign(n, 0.0F);
  std::vector<std::uint8_t> bytes;
  if (type == GgmlType::kQ8_0) {
    bytes.resize(n / kBlock * 34);
    for (std::size_t b = 0; b < n / kBlock; ++b) {
      float peak = 0.0F;
      for (std::size_t i = 0; i < kBlock; ++i)
        peak = std::max(peak, std::fabs(values[b * kBlock + i]));
      std::uint8_t* p = bytes.data() + b * 34;
      FloatToHalf(peak / 127.0F, p);
      const float d = HalfToFloat(p);
      for (std::size_t i = 0; i < kBlock; ++i) {
        const float q =
            d > 0.0F ? std::nearbyint(values[b * kBlock + i] / d) : 0.0F;
        const auto v = static_cast<std::int8_t>(std::clamp(q, -127.0F, 127.0F));
        p[2 + i] = static_cast<std::uint8_t>(v);
        held[b * kBlock + i] = d * static_cast<float>(v);
      }
    }
  } else if (type == GgmlType::kBF16) {
    bytes.resize(n * 2);
    for (std::size_t i = 0; i < n; ++i) {
      std::uint32_t bits;
      std::memcpy(&bits, &values[i], sizeof(bits));
      bits &= 0xFFFF0000U;  // truncation is a valid BF16 value
      std::memcpy(&held[i], &bits, sizeof(bits));
      bytes[2 * i] = static_cast<std::uint8_t>((bits >> 16) & 0xFFU);
      bytes[2 * i + 1] = static_cast<std::uint8_t>(bits >> 24);
    }
  } else if (type == GgmlType::kF16) {
    bytes.resize(n * 2);
    for (std::size_t i = 0; i < n; ++i) {
      FloatToHalf(values[i], bytes.data() + 2 * i);
      held[i] = HalfToFloat(bytes.data() + 2 * i);
    }
  } else {
    bytes.resize(n * 4);
    std::memcpy(bytes.data(), values.data(), n * 4);
    held = values;
  }
  return bytes;
}

// A random tensor of `blocks` blocks of `type`: any bytes are a valid K-quant
// or IQ block once its scales are finite and small, set here. Returns the
// bytes and, through `values`, what the CPU oracle decodes them to.
std::vector<std::uint8_t> RandomBase(gufo::core::GgmlType type,
                                     std::size_t elements,
                                     std::vector<float>& values, Lcg& rng) {
  using gufo::core::GgmlType;
  struct Layout {
    std::size_t qk, bytes;
    std::vector<std::size_t> halves;  // offsets of F16 scales
  };
  const Layout layout = [&]() -> Layout {
    switch (type) {
      case GgmlType::kQ4_K:
        return {256, 144, {0, 2}};
      case GgmlType::kQ5_K:
        return {256, 176, {0, 2}};
      case GgmlType::kQ6_K:
        return {256, 210, {208}};
      case GgmlType::kQ3_K:
        return {256, 110, {108}};
      case GgmlType::kIQ3_S:
        return {256, 110, {0}};
      case GgmlType::kIQ4_XS:
        return {256, 136, {0}};
      case GgmlType::kIQ4_NL:
        return {32, 18, {0}};
      default:  // Q8_0
        return {32, 34, {0}};
    }
  }();
  const std::size_t blocks = elements / layout.qk;
  std::vector<std::uint8_t> bytes(blocks * layout.bytes);
  for (auto& byte : bytes)
    byte = static_cast<std::uint8_t>(rng.Uniform() * 256.0F);
  for (std::size_t b = 0; b < blocks; ++b)
    for (const std::size_t offset : layout.halves)
      FloatToHalf(0.0005F + 0.002F * rng.Uniform(),
                  bytes.data() + b * layout.bytes + offset);
  values.assign(elements, 0.0F);
  switch (type) {
    case GgmlType::kQ4_K:
      gufo::quant::DequantizeQ4_K(bytes.data(), values.data(), elements);
      break;
    case GgmlType::kQ5_K:
      gufo::quant::DequantizeQ5_K(bytes.data(), values.data(), elements);
      break;
    case GgmlType::kQ6_K:
      gufo::quant::DequantizeQ6_K(bytes.data(), values.data(), elements);
      break;
    case GgmlType::kQ3_K:
      gufo::quant::DequantizeQ3_K(bytes.data(), values.data(), elements);
      break;
    case GgmlType::kIQ3_S:
      gufo::quant::DequantizeIQ3_S(bytes.data(), values.data(), elements);
      break;
    case GgmlType::kIQ4_XS:
      gufo::quant::DequantizeIQ4_XS(bytes.data(), values.data(), elements);
      break;
    case GgmlType::kIQ4_NL:
      gufo::quant::DequantizeIQ4_NL(bytes.data(), values.data(), elements);
      break;
    default:
      gufo::quant::DequantizeQ8_0(bytes.data(), values.data(), elements);
      break;
  }
  return bytes;
}

std::vector<std::uint8_t> RunResidual(
    gufo::core::GgmlType reference_type,
    const std::vector<std::uint8_t>& reference, gufo::core::GgmlType base_type,
    const std::vector<std::uint8_t>& base, std::size_t blocks) {
  void* d_reference = nullptr;
  void* d_base = nullptr;
  void* d_residual = nullptr;
  HipCheck(hipMalloc(&d_reference, reference.size()), "hipMalloc reference");
  HipCheck(hipMalloc(&d_base, base.size()), "hipMalloc base");
  HipCheck(hipMalloc(&d_residual, blocks * kBlockBytes), "hipMalloc residual");
  HipCheck(hipMemcpy(d_reference, reference.data(), reference.size(),
                     hipMemcpyHostToDevice),
           "upload reference");
  HipCheck(hipMemcpy(d_base, base.data(), base.size(), hipMemcpyHostToDevice),
           "upload base");
  Check(gufo::hip::LaunchMoqResidual(reference_type, d_reference, base_type,
                                     d_base, blocks, d_residual, nullptr),
        "residual launch failed");
  HipCheck(hipDeviceSynchronize(), "residual");
  std::vector<std::uint8_t> residual(blocks * kBlockBytes);
  HipCheck(hipMemcpy(residual.data(), d_residual, residual.size(),
                     hipMemcpyDeviceToHost),
           "download residual");
  (void)hipFree(d_reference);
  (void)hipFree(d_base);
  (void)hipFree(d_residual);
  return residual;
}

// The residual of a reference over a base: the kernel decodes the base as
// the CPU oracle does (a reference equal to the base leaves a zero residual),
// and base + residual recovers the reference to 4-bit precision of the
// difference.
void TestResidual(gufo::core::GgmlType base_type, const char* base_name,
                  gufo::core::GgmlType reference_type,
                  const char* reference_name) {
  constexpr std::size_t n = 256 * 256;
  constexpr std::size_t blocks = n / kBlock;
  Lcg rng{static_cast<std::uint32_t>(7 + 31 * static_cast<int>(base_type) +
                                     static_cast<int>(reference_type))};
  std::vector<float> base_values;
  const auto base = RandomBase(base_type, n, base_values, rng);

  if (reference_type == gufo::core::GgmlType::kF32) {
    std::vector<float> held;
    const auto same = Encode(reference_type, base_values, held);
    const auto zero =
        RunResidual(reference_type, same, base_type, base, blocks);
    for (std::size_t b = 0; b < blocks; ++b) {
      float r[kBlock];
      DequantizeIq4Nl(zero.data() + b * kBlockBytes, r);
      for (const float v : r)
        Check(v == 0.0F, "the kernel decodes the base unlike the CPU oracle");
    }
  }

  // The reference: the base plus what a 4-bit rounding misses, a few percent
  // of each block's range.
  double base_power = 0.0;
  for (const float v : base_values)
    base_power += static_cast<double>(v) * v;
  const float sigma = 0.05F * static_cast<float>(std::sqrt(base_power / n));
  std::vector<float> values(n);
  for (std::size_t i = 0; i < n; ++i)
    values[i] = base_values[i] + rng.Normal(sigma);
  std::vector<float> held;
  const auto reference = Encode(reference_type, values, held);
  const auto residual =
      RunResidual(reference_type, reference, base_type, base, blocks);
  double missed = 0.0;
  double after = 0.0;
  for (std::size_t b = 0; b < blocks; ++b) {
    float r[kBlock];
    DequantizeIq4Nl(residual.data() + b * kBlockBytes, r);
    for (std::size_t i = 0; i < kBlock; ++i) {
      const std::size_t k = b * kBlock + i;
      Check(std::isfinite(r[i]), "the residual holds a non-finite value");
      const double gap = static_cast<double>(held[k]) - base_values[k];
      missed += gap * gap;
      after += (gap - r[i]) * (gap - r[i]);
    }
  }
  const double rel = std::sqrt(after / missed);
  // A 4-bit IQ4_NL rounding of the difference leaves about 6-10% of it.
  Check(rel < 0.15, "base + residual misses the reference");
  std::cout << "  residual " << reference_name << " over " << base_name << ": "
            << rel << " of the base's error left\n";
}

// The two-plane prefill GEMM against a dot product over the CPU-decoded sum
// of both planes, for each of its outputs, over every tile shape it picks.
void TestTwoPlaneGemm(gufo::core::GgmlType type, const char* name) {
  constexpr std::size_t k = 512;
  Lcg rng{static_cast<std::uint32_t>(101 + static_cast<int>(type))};
  for (const auto [batch, m] : {std::pair<std::size_t, std::size_t>{17, 1040},
                                {60, 1024},
                                {100, 1040},
                                {300, 1040},
                                {40, 96},
                                {256, 4096},
                                {260, 4112}}) {
    std::vector<float> base_values;
    const auto base = RandomBase(type, m * k, base_values, rng);
    float peak = 0.0F;
    for (const float v : base_values)
      peak = std::max(peak, std::abs(v));
    std::vector<float> plane_values;
    const auto plane =
        RandomBase(gufo::core::GgmlType::kIQ4_NL, m * k, plane_values, rng);
    std::vector<float> x(batch * k);
    std::vector<_Float16> half(batch * k);
    for (std::size_t i = 0; i < x.size(); ++i) {
      half[i] = static_cast<_Float16>(rng.Normal(0.1F / peak));
      x[i] = static_cast<float>(half[i]);
    }
    std::vector<float> gate(batch * m);
    for (float& g : gate)
      g = rng.Normal(1.0F);
    void *d_w = nullptr, *d_p = nullptr, *d_x = nullptr, *d_y = nullptr,
         *d_g = nullptr;
    const auto upload = [](void** d, const void* h, std::size_t bytes) {
      HipCheck(hipMalloc(d, bytes), "hipMalloc");
      HipCheck(hipMemcpy(*d, h, bytes, hipMemcpyHostToDevice), "upload");
    };
    upload(&d_w, base.data(), base.size());
    upload(&d_p, plane.data(), plane.size());
    upload(&d_x, half.data(), half.size() * sizeof(_Float16));
    upload(&d_g, gate.data(), gate.size() * sizeof(float));
    upload(&d_y, gate.data(), gate.size() * sizeof(float));
    const auto run = [&](gufo::hip::TwoPlaneOutput mode, void* host,
                         std::size_t bytes) {
      gufo::hip::LaunchBatchedTwoPlaneGEMMFp16(
          type, d_w, d_p, d_x, static_cast<float*>(d_y), batch, m, k, mode,
          static_cast<const float*>(d_g), nullptr);
      HipCheck(hipDeviceSynchronize(), "two-plane GEMM");
      HipCheck(hipMemcpy(host, d_y, bytes, hipMemcpyDeviceToHost), "download");
    };
    // d_y starts as a copy of the gate, so kAdd's result is gate + product.
    std::vector<float> added(batch * m);
    std::vector<float> stored(batch * m);
    std::vector<_Float16> activated(batch * m);
    run(gufo::hip::TwoPlaneOutput::kAdd, added.data(),
        added.size() * sizeof(float));
    run(gufo::hip::TwoPlaneOutput::kStore, stored.data(),
        stored.size() * sizeof(float));
    run(gufo::hip::TwoPlaneOutput::kSwiGLU, activated.data(),
        activated.size() * sizeof(_Float16));
    for (void* d : {d_w, d_p, d_x, d_y, d_g})
      (void)hipFree(d);
    for (std::size_t t = 0; t < batch; ++t)
      for (std::size_t r = 0; r < m; ++r) {
        const std::size_t i = t * m + r;
        const float silu = gate[i] / (1.0F + std::exp(-gate[i]));
        Check(added[i] == gate[i] + stored[i], "kAdd is not output + product");
        const float expected_half =
            static_cast<float>(static_cast<_Float16>(silu * stored[i]));
        Check(std::abs(static_cast<float>(activated[i]) - expected_half) <=
                  1e-6F + 2e-3F * std::abs(expected_half),
              "kSwiGLU is not SwiGLU of the product");
        if ((t * 31 + r) % 61 != 0 && r + 1 != m)
          continue;
        double sum = 0.0;
        double size = 0.0;
        for (std::size_t j = 0; j < k; ++j) {
          const double p = (static_cast<double>(base_values[r * k + j]) +
                            plane_values[r * k + j]) *
                           x[t * k + j];
          sum += p;
          size += (std::abs(static_cast<double>(base_values[r * k + j])) +
                   std::abs(plane_values[r * k + j])) *
                  std::abs(x[t * k + j]);
        }
        // FP16 rounds each decoded weight and their sum.
        Check(std::abs(stored[i] - sum) <= 2e-3 * size + 1e-6,
              "the two-plane GEMM misses the sum of its planes");
      }
  }
  std::cout << "  two-plane GEMM over " << name << " matches\n";
}

void TestResidualRejectsOtherReferences() {
  Check(!gufo::hip::LaunchMoqResidual(gufo::core::GgmlType::kQ4_0, nullptr,
                                      gufo::core::GgmlType::kQ4_K, nullptr, 0,
                                      nullptr, nullptr),
        "the residual accepted a 4-bit reference");
}

double ReferenceMargin(const std::vector<float>& logits) {
  float l1 = -std::numeric_limits<float>::infinity();
  float l2 = l1;
  for (const float v : logits) {
    if (v > l1) {
      l2 = l1;
      l1 = v;
    } else if (v > l2) {
      l2 = v;
    }
  }
  double z = 0.0;
  for (const float v : logits)
    z += std::exp(static_cast<double>(v) - l1);
  return (1.0 - std::exp(static_cast<double>(l2) - l1)) / z;
}

// Every row's margin from one launch over contiguous rows.
std::vector<float> DeviceMargins(const std::vector<std::vector<float>>& rows) {
  const std::size_t vocab = rows.front().size();
  std::vector<float> flat;
  for (const auto& row : rows)
    flat.insert(flat.end(), row.begin(), row.end());
  float* d_logits = nullptr;
  float* d_margins = nullptr;
  HipCheck(hipMalloc(&d_logits, flat.size() * sizeof(float)), "hipMalloc");
  HipCheck(hipMalloc(&d_margins, rows.size() * sizeof(float)), "hipMalloc");
  HipCheck(hipMemcpy(d_logits, flat.data(), flat.size() * sizeof(float),
                     hipMemcpyHostToDevice),
           "upload logits");
  Check(gufo::hip::LaunchMoqMargins(d_logits, rows.size(), vocab, d_margins,
                                    nullptr),
        "margin launch failed");
  std::vector<float> margins(rows.size());
  HipCheck(hipMemcpy(margins.data(), d_margins, rows.size() * sizeof(float),
                     hipMemcpyDeviceToHost),
           "download margins");
  (void)hipFree(d_logits);
  (void)hipFree(d_margins);
  return margins;
}

// The device margin matches a double-precision softmax over the whole row.
void TestMargin() {
  constexpr std::size_t kVocab = 248320;  // Qwen3.8-27B
  Lcg rng{2026};
  struct Case {
    const char* name;
    std::vector<float> logits;
  };
  std::vector<Case> cases;
  for (const float spread : {0.5F, 3.0F, 8.0F}) {
    std::vector<float> row(kVocab);
    for (float& v : row)
      v = rng.Normal(spread);
    cases.push_back({"random", row});
  }
  {
    std::vector<float> row(kVocab, 0.0F);
    row[123] = 4.0F;
    row[98765] = 4.0F;  // tie for the top
    cases.push_back({"tie", row});
  }
  {
    std::vector<float> row(kVocab);
    for (float& v : row)
      v = rng.Normal(1.0F);
    row[kVocab - 1] = 60.0F;  // one certain token, the row's last
    cases.push_back({"certain", row});
  }
  {
    std::vector<float> row(kVocab, -std::numeric_limits<float>::infinity());
    row[7] = 2.0F;
    row[8] = 1.0F;
    row[9] = 0.5F;
    cases.push_back({"masked", row});
  }
  {
    std::vector<float> row(kVocab);
    for (float& v : row)
      v = rng.Normal(2.0F);
    row[5] = 10.0F;
    row[6] = 9.0F;  // a close runner-up
    cases.push_back({"close", row});
  }
  std::vector<std::vector<float>> rows;
  for (const Case& c : cases)
    rows.push_back(c.logits);
  const auto margins = DeviceMargins(rows);
  for (std::size_t i = 0; i < cases.size(); ++i) {
    const double want = ReferenceMargin(cases[i].logits);
    const float have = margins[i];
    if (!(std::fabs(have - want) <= 1e-5 + 1e-4 * std::fabs(want))) {
      std::cerr << "margin " << cases[i].name << ": device " << have
                << ", reference " << want << "\n";
      std::exit(1);
    }
  }
  std::cout << "  margin: " << cases.size() << " rows in one launch match\n";
}

}  // namespace

#endif  // defined(ENGINE_ENABLE_HIP)

int main() {
#if defined(ENGINE_ENABLE_HIP)
  const int device_status =
      gufo::test::GateHipDevice(gufo::test::HipDeviceRequirement::kOptional,
                                "Qwen Mixture of Quants ops test");
  if (device_status != gufo::test::kHipTestSuccess)
    return device_status;
  using gufo::core::GgmlType;
  const std::pair<GgmlType, const char*> bases[] = {
      {GgmlType::kQ4_K, "Q4_K"},     {GgmlType::kQ5_K, "Q5_K"},
      {GgmlType::kQ6_K, "Q6_K"},     {GgmlType::kQ3_K, "Q3_K"},
      {GgmlType::kIQ3_S, "IQ3_S"},   {GgmlType::kIQ4_XS, "IQ4_XS"},
      {GgmlType::kIQ4_NL, "IQ4_NL"}, {GgmlType::kQ8_0, "Q8_0"}};
  const std::pair<GgmlType, const char*> references[] = {
      {GgmlType::kQ8_0, "Q8_0"},
      {GgmlType::kBF16, "BF16"},
      {GgmlType::kF16, "F16"},
      {GgmlType::kF32, "F32"}};
  for (const auto& [base, base_name] : bases)
    for (const auto& [reference, reference_name] : references)
      if (base != reference)
        TestResidual(base, base_name, reference, reference_name);
  for (const auto& [base, base_name] : bases)
    TestTwoPlaneGemm(base, base_name);
  TestResidualRejectsOtherReferences();
  TestMargin();
  std::cout << "Qwen Mixture of Quants ops test passed.\n";
  return 0;
#else
  std::cout << "HIP disabled, skipping Qwen Mixture of Quants ops test.\n";
  return 77;
#endif
}
