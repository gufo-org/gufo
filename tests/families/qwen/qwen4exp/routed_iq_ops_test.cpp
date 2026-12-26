// Routed expert projections in the IQ formats of low-bit Qwen4-35B-A3B
// files (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS; IQ3_S and IQ4_XS down projections
// of the Q2_K_XL mixes) against a CPU
// reference: each expert row dequantized with ggml's reference decoder and
// dotted with the input in double precision. The GPU quantizes the input to
// Q8_1, so results match to a tolerance, not bit for bit.
#include <gufo/ext/families/qwen/qwen4exp_mmq/qwen4exp_mmq.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/runtime/quant/ggml_dequant.hpp"

namespace {

constexpr int kQ4K = 12;
constexpr int kIQ2XXS = 16;
constexpr int kIQ2XS = 17;
constexpr int kIQ3XXS = 18;
constexpr int kIQ2S = 22;
constexpr int kIQ3S = 21;
constexpr int kIQ4XS = 23;

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
}

std::uint32_t NextRandom(std::uint32_t* state) noexcept {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

float Uniform(std::uint32_t* state, float lo, float hi) {
  return lo + (hi - lo) * static_cast<float>(NextRandom(state) & 0xFFFFFFU) /
                  static_cast<float>(0xFFFFFF);
}

const char* Name(int type) {
  switch (type) {
    case kIQ2XXS:
      return "IQ2_XXS";
    case kIQ2XS:
      return "IQ2_XS";
    case kIQ2S:
      return "IQ2_S";
    case kIQ3XXS:
      return "IQ3_XXS";
    case kIQ3S:
      return "IQ3_S";
    case kIQ4XS:
      return "IQ4_XS";
    case kQ4K:
      return "Q4_K";
    default:
      return "?";
  }
}

std::size_t BlockBytes(int type) {
  switch (type) {
    case kIQ2XXS:
      return 66;
    case kIQ2XS:
      return 74;
    case kIQ2S:
      return 82;
    case kIQ3XXS:
      return 98;
    case kIQ3S:
      return 110;
    case kIQ4XS:
      return 136;
    case kQ4K:
      return 144;
    default:
      throw std::runtime_error("unknown type");
  }
}

void PutHalf(std::uint8_t* dst, float value) {
  const __half h = __float2half(value);
  std::memcpy(dst, &h, sizeof(h));
}

/// Random blocks: every bit pattern is a valid grid/sign index in these
/// formats; only the fp16 scale(s) must be finite and modest.
std::vector<std::uint8_t> MakeExperts(int type, int experts, int rows, int k,
                                      std::uint32_t seed) {
  const std::size_t blocks =
      static_cast<std::size_t>(experts) * rows * (k / 256);
  const std::size_t bytes = BlockBytes(type);
  std::vector<std::uint8_t> data(blocks * bytes);
  std::uint32_t state = seed;
  for (auto& b : data)
    b = static_cast<std::uint8_t>(NextRandom(&state));
  for (std::size_t i = 0; i < blocks; ++i) {
    std::uint8_t* block = data.data() + i * bytes;
    PutHalf(block, Uniform(&state, 0.001F, 0.01F));
    if (type == kQ4K)
      PutHalf(block + 2, Uniform(&state, 0.0F, 0.002F));
  }
  return data;
}

void DequantRow(int type, const std::uint8_t* row, float* out, int k) {
  switch (type) {
    case kIQ2XXS:
      gufo::quant::DequantizeIQ2_XXS(row, out, k);
      break;
    case kIQ2XS:
      gufo::quant::DequantizeIQ2_XS(row, out, k);
      break;
    case kIQ2S:
      gufo::quant::DequantizeIQ2_S(row, out, k);
      break;
    case kIQ3XXS:
      gufo::quant::DequantizeIQ3_XXS(row, out, k);
      break;
    case kIQ3S:
      gufo::quant::DequantizeIQ3_S(row, out, k);
      break;
    case kIQ4XS:
      gufo::quant::DequantizeIQ4_XS(row, out, k);
      break;
    case kQ4K:
      gufo::quant::DequantizeQ4_K(row, out, k);
      break;
    default:
      throw std::runtime_error("unknown type");
  }
}

/// out[t][j][r] = dot(W[ids[t][j]][r], x[t]).
std::vector<double> Reference(int type, const std::vector<std::uint8_t>& w,
                              const std::vector<float>& x,
                              const std::vector<std::int32_t>& ids, int m,
                              int k, int tokens, int used) {
  const std::size_t row_bytes =
      static_cast<std::size_t>(k / 256) * BlockBytes(type);
  std::vector<double> out(static_cast<std::size_t>(tokens) * used * m);
  std::vector<float> row(k);
  for (int t = 0; t < tokens; ++t)
    for (int j = 0; j < used; ++j) {
      const int e = ids[t * used + j];
      for (int r = 0; r < m; ++r) {
        DequantRow(type,
                   w.data() + (static_cast<std::size_t>(e) * m + r) * row_bytes,
                   row.data(), k);
        double acc = 0;
        for (int c = 0; c < k; ++c)
          acc += double(row[c]) * x[t * k + c];
        out[(static_cast<std::size_t>(t) * used + j) * m + r] = acc;
      }
    }
  return out;
}

template<typename T>
T* Upload(const std::vector<T>& host) {
  T* device = nullptr;
  CheckHip(hipMalloc(&device, host.size() * sizeof(T)), "hipMalloc");
  CheckHip(hipMemcpy(device, host.data(), host.size() * sizeof(T),
                     hipMemcpyHostToDevice),
           "hipMemcpy");
  return device;
}

bool Close(const char* what, const std::vector<float>& got,
           const std::vector<double>& want) {
  double peak = 0, worst = 0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    peak = std::max(peak, std::fabs(want[i]));
    if (!std::isfinite(got[i]))
      worst = INFINITY;
    else
      worst = std::max(worst, std::fabs(double(got[i]) - want[i]));
  }
  const bool ok = worst <= 0.02 * peak + 1e-3;
  std::printf("%-44s max|err| %.3g of peak %.3g %s\n", what, worst, peak,
              ok ? "ok" : "FAIL");
  return ok;
}

struct Case {
  int m, k, experts, used;
};

/// qwen4exp_mmq_moe_vec for one type; tokens x used slots.
bool TestVec(int type, int tokens, Case c, std::uint32_t seed) {
  const auto w = MakeExperts(type, c.experts, c.m, c.k, seed);
  std::uint32_t state = seed * 7 + 1;
  std::vector<float> x(static_cast<std::size_t>(tokens) * c.k);
  for (auto& v : x)
    v = Uniform(&state, -1.0F, 1.0F);
  std::vector<std::int32_t> ids(static_cast<std::size_t>(tokens) * c.used);
  for (auto& id : ids)
    id = static_cast<std::int32_t>(NextRandom(&state) % c.experts);
  const auto want = Reference(type, w, x, ids, c.m, c.k, tokens, c.used);

  auto* dw = Upload(w);
  auto* dx = Upload(x);
  auto* dids = Upload(ids);
  float* dout = nullptr;
  CheckHip(hipMalloc(&dout, want.size() * sizeof(float)), "hipMalloc");
  const int rc = qwen4exp_mmq_moe_vec(type, dw, dx, dids, dout, c.m, c.k,
                                      tokens, c.experts, c.used, nullptr);
  std::vector<float> got(want.size(), NAN);
  if (rc == 0) {
    CheckHip(hipDeviceSynchronize(), "sync");
    CheckHip(hipMemcpy(got.data(), dout, got.size() * sizeof(float),
                       hipMemcpyDeviceToHost),
             "hipMemcpy");
  }
  hipFree(dw);
  hipFree(dx);
  hipFree(dids);
  hipFree(dout);
  char what[96];
  std::snprintf(what, sizeof(what), "moe_vec %s m%d k%d tokens %d used %d",
                Name(type), c.m, c.k, tokens, c.used);
  if (rc != 0) {
    std::printf("%-44s rc %d FAIL\n", what, rc);
    return false;
  }
  return Close(what, got, want);
}

/// qwen4exp_mmq_moe_gated_vec: silu(gate) * up. With `preq`, the input is
/// quantized first and goes through qwen4exp_mmq_moe_gated_vec_preq, as when
/// the shared expert already quantized the same rows.
bool TestGated(int type, int tokens, Case c, std::uint32_t seed,
               bool preq = false) {
  const auto gate = MakeExperts(type, c.experts, c.m, c.k, seed);
  const auto up = MakeExperts(type, c.experts, c.m, c.k, seed + 101);
  std::uint32_t state = seed * 13 + 5;
  std::vector<float> x(static_cast<std::size_t>(tokens) * c.k);
  for (auto& v : x)
    v = Uniform(&state, -1.0F, 1.0F);
  std::vector<std::int32_t> ids(static_cast<std::size_t>(tokens) * c.used);
  for (auto& id : ids)
    id = static_cast<std::int32_t>(NextRandom(&state) % c.experts);
  const auto g = Reference(type, gate, x, ids, c.m, c.k, tokens, c.used);
  const auto u = Reference(type, up, x, ids, c.m, c.k, tokens, c.used);
  std::vector<double> want(g.size());
  for (std::size_t i = 0; i < g.size(); ++i)
    want[i] = g[i] / (1.0 + std::exp(-g[i])) * u[i];

  auto* dg = Upload(gate);
  auto* du = Upload(up);
  auto* dx = Upload(x);
  auto* dids = Upload(ids);
  float* dout = nullptr;
  CheckHip(hipMalloc(&dout, want.size() * sizeof(float)), "hipMalloc");
  void* dq = nullptr;
  int rc = 0;
  if (preq) {
    CheckHip(hipMalloc(&dq, qwen4exp_mmq_q8_1_bytes(tokens, c.k)), "hipMalloc");
    rc = qwen4exp_mmq_quantize_q8_1(dx, dq, tokens, c.k, nullptr);
    if (rc == 0)
      rc = qwen4exp_mmq_moe_gated_vec_preq(type, dg, du, dq, dids, dout, c.m,
                                           c.k, tokens, c.experts, c.used,
                                           nullptr);
  } else {
    rc = qwen4exp_mmq_moe_gated_vec(type, dg, du, dx, dids, dout, c.m, c.k,
                                    tokens, c.experts, c.used, nullptr);
  }
  std::vector<float> got(want.size(), NAN);
  if (rc == 0) {
    CheckHip(hipDeviceSynchronize(), "sync");
    CheckHip(hipMemcpy(got.data(), dout, got.size() * sizeof(float),
                       hipMemcpyDeviceToHost),
             "hipMemcpy");
  }
  hipFree(dg);
  hipFree(du);
  hipFree(dx);
  hipFree(dids);
  hipFree(dout);
  if (dq != nullptr)
    hipFree(dq);
  char what[96];
  std::snprintf(what, sizeof(what), "gated_vec%s %s m%d k%d tokens %d used %d",
                preq ? "_preq" : "", Name(type), c.m, c.k, tokens, c.used);
  if (rc != 0) {
    std::printf("%-44s rc %d FAIL\n", what, rc);
    return false;
  }
  return Close(what, got, want);
}

/// Every expert row dequantized once, for the wide prefill cases.
std::vector<float> DequantAll(int type, const std::vector<std::uint8_t>& w,
                              int experts, int m, int k) {
  const std::size_t row_bytes =
      static_cast<std::size_t>(k / 256) * BlockBytes(type);
  std::vector<float> out(static_cast<std::size_t>(experts) * m * k);
  for (std::size_t r = 0; r < static_cast<std::size_t>(experts) * m; ++r)
    DequantRow(type, w.data() + r * row_bytes, out.data() + r * k, k);
  return out;
}

/// qwen4exp_mmq_iq_moe_raw (the tiled prefill route): tokens x used slots
/// routed over all experts, some experts left unused. With `hinted`, the
/// grid is bounded as the executor bounds it (RoutedHints): the largest
/// expert bucket and the tile width fitted to the bucket counts.
bool TestRaw(int type, int tokens, Case c, std::uint32_t seed,
             bool hinted = false) {
  const auto w = MakeExperts(type, c.experts, c.m, c.k, seed);
  const auto dense = DequantAll(type, w, c.experts, c.m, c.k);
  std::uint32_t state = seed * 17 + 3;
  std::vector<float> x(static_cast<std::size_t>(tokens) * c.k);
  for (auto& v : x)
    v = Uniform(&state, -1.0F, 1.0F);
  // Distinct experts per token, drawn from the first 3/4 of them, so the
  // rest get no rows.
  std::vector<std::int32_t> ids(static_cast<std::size_t>(tokens) * c.used);
  const int pool = std::max(c.used, c.experts * 3 / 4);
  for (int t = 0; t < tokens; ++t)
    for (int j = 0; j < c.used; ++j) {
      std::int32_t id = 0;
      bool unique = false;
      while (!unique) {
        id = static_cast<std::int32_t>(NextRandom(&state) % pool);
        unique =
            std::find(ids.begin() + t * c.used, ids.begin() + t * c.used + j,
                      id) == ids.begin() + t * c.used + j;
      }
      ids[t * c.used + j] = id;
    }
  std::vector<double> want(static_cast<std::size_t>(tokens) * c.used * c.m);
  for (int t = 0; t < tokens; ++t)
    for (int j = 0; j < c.used; ++j)
      for (int r = 0; r < c.m; ++r) {
        const float* row =
            dense.data() +
            (static_cast<std::size_t>(ids[t * c.used + j]) * c.m + r) * c.k;
        double acc = 0;
        for (int i = 0; i < c.k; ++i)
          acc += double(row[i]) * x[t * c.k + i];
        want[(static_cast<std::size_t>(t) * c.used + j) * c.m + r] = acc;
      }

  if (hinted) {
    std::vector<unsigned int> counts(c.experts, 0);
    for (const std::int32_t id : ids)
      ++counts[id];
    qwen4exp_mmq_set_routed_max_expert_rows(
        static_cast<int>(*std::max_element(counts.begin(), counts.end())));
    qwen4exp_mmq_set_routed_tile_cols(
        qwen4exp_mmq_routed_tile_cols_for_counts(counts.data(), c.experts));
  }
  auto* dw = Upload(w);
  auto* dx = Upload(x);
  auto* dids = Upload(ids);
  float* dout = nullptr;
  CheckHip(hipMalloc(&dout, want.size() * sizeof(float)), "hipMalloc");
  const int rc = qwen4exp_mmq_iq_moe_raw(type, dw, dx, dids, dout, c.m, c.k,
                                         tokens, c.experts, c.used, nullptr);
  qwen4exp_mmq_set_routed_max_expert_rows(0);
  qwen4exp_mmq_set_routed_tile_cols(0);
  std::vector<float> got(want.size(), NAN);
  if (rc == 0) {
    CheckHip(hipDeviceSynchronize(), "sync");
    CheckHip(hipMemcpy(got.data(), dout, got.size() * sizeof(float),
                       hipMemcpyDeviceToHost),
             "hipMemcpy");
  }
  hipFree(dw);
  hipFree(dx);
  hipFree(dids);
  hipFree(dout);
  char what[96];
  std::snprintf(what, sizeof(what), "iq_moe_raw%s %s m%d k%d tokens %d used %d",
                hinted ? "_hinted" : "", Name(type), c.m, c.k, tokens, c.used);
  if (rc != 0) {
    std::printf("%-44s rc %d FAIL\n", what, rc);
    return false;
  }
  return Close(what, got, want);
}

}  // namespace

int main() {
  bool ok = true;
  // Qwen4-35B-A3B geometry: hidden 2048, expert FF 512, 8 of 256 experts
  // (16 experts keep the reference fast; routing is what matters).
  const Case gate_up{512, 2048, 16, 8};
  const Case down{2048, 512, 16, 1};
  std::uint32_t seed = 1;
  for (const int type : {kIQ2XXS, kIQ2XS, kIQ2S, kIQ3XXS, kIQ3S, kIQ4XS}) {
    for (const int tokens : {1, 2, 4, 8}) {
      ok &= TestVec(type, tokens, gate_up, ++seed);
    }
    // The down projection: one expert per slot row, slot rows as tokens.
    for (const int slots : {1, 8, 16}) {
      ok &= TestVec(type, slots, down, ++seed);
    }
  }
  for (const int type : {kIQ2XXS, kIQ2XS, kIQ2S, kIQ3XXS, kIQ3S, kIQ4XS}) {
    for (const int tokens : {1, 2, 3, 4, 5, 6, 7, 8}) {
      ok &= TestGated(type, tokens, gate_up, ++seed);
    }
    for (const int tokens : {1, 8}) {
      ok &= TestGated(type, tokens, gate_up, ++seed, /*preq=*/true);
    }
  }
  // The tiled prefill route: wide token counts over 32 experts.
  const Case wide_gate_up{512, 2048, 32, 8};
  const Case wide_down{2048, 512, 32, 1};
  for (const int type : {kIQ2XXS, kIQ2XS, kIQ2S, kIQ3XXS, kIQ3S, kIQ4XS}) {
    for (const int tokens : {64, 160, 300}) {
      ok &= TestRaw(type, tokens, wide_gate_up, ++seed);
      ok &= TestRaw(type, tokens, wide_gate_up, ++seed, /*hinted=*/true);
    }
    ok &= TestRaw(type, 512, wide_down, ++seed);
    ok &= TestRaw(type, 512, wide_down, ++seed, /*hinted=*/true);
    // Rows past the last full tile (M not a multiple of the tile height).
    ok &= TestRaw(type, 96, Case{200, 512, 32, 8}, ++seed);
  }
  // Q4_K keeps its existing paths.
  ok &= TestVec(kQ4K, 1, gate_up, ++seed);
  ok &= TestVec(kQ4K, 8, down, ++seed);
  std::printf(ok ? "routed IQ ops: PASS\n" : "routed IQ ops: FAIL\n");
  return ok ? 0 : 1;
}
