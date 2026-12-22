// Routed expert projections in the IQ formats of low-bit Qwen4-35B-A3B
// files (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS; IQ3_S and IQ4_XS down projections
// of the Q2_K_XL mixes) against a CPU
// reference: each expert row dequantized with ggml's reference decoder and
// dotted with the input in double precision. The vector and tiled int8
// routes quantize the input to Q8_1, and the prefill route on the F16 matrix
// cores (RoutedIqGatedGemm, RoutedIqGemm) rounds each weight to F16, so
// results match to a tolerance, not bit for bit.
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

#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/runtime/quant/ggml_dequant.hpp"

namespace {

namespace q = gufo::models::qwen4exp::rocm;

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

/// The range of a block's fp16 scale.
struct Scale {
  float lo, hi;
  bool both_signs;
};

/// Scales that keep the int8 routes' sums large.
constexpr Scale kTestScale{0.001F, 0.01F, false};

/// Scales as the low-bit Qwen4-35B-A3B files hold them: near the bottom of
/// fp16's normal range, below it for IQ4_XS, whose blocks also carry either
/// sign.
Scale ModelScale(int type) {
  switch (type) {
    case kIQ3XXS:
    case kIQ3S:
      return {6e-5F, 4e-4F, false};
    case kIQ4XS:
      return {7e-6F, 4e-5F, true};
    default:
      return {1.7e-4F, 1e-3F, false};
  }
}

/// Random blocks: every bit pattern is a valid grid/sign index in these
/// formats; only the fp16 scale(s) must be finite and modest.
std::vector<std::uint8_t> MakeExperts(int type, int experts, int rows, int k,
                                      std::uint32_t seed,
                                      Scale scale = kTestScale) {
  const std::size_t blocks =
      static_cast<std::size_t>(experts) * rows * (k / 256);
  const std::size_t bytes = BlockBytes(type);
  std::vector<std::uint8_t> data(blocks * bytes);
  std::uint32_t state = seed;
  for (auto& b : data)
    b = static_cast<std::uint8_t>(NextRandom(&state));
  for (std::size_t i = 0; i < blocks; ++i) {
    std::uint8_t* block = data.data() + i * bytes;
    const float d = Uniform(&state, scale.lo, scale.hi);
    PutHalf(block, scale.both_signs && (NextRandom(&state) & 1U) ? -d : d);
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
           const std::vector<double>& want, double relative = 0.02,
           double absolute = 1e-3) {
  double peak = 0, worst = 0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    peak = std::max(peak, std::fabs(want[i]));
    if (!std::isfinite(got[i]))
      worst = INFINITY;
    else
      worst = std::max(worst, std::fabs(double(got[i]) - want[i]));
  }
  const bool ok = worst <= relative * peak + absolute;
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

/// The executor's prefill routing of tokens x used assignments: the (token,
/// slot) rows sorted by expert into padded buckets, and its map of 128-token
/// tiles.
struct Routing {
  std::int32_t* bounds = nullptr;
  std::int32_t* rows_token = nullptr;
  std::int32_t* rows_slot = nullptr;
  std::int32_t* tiles = nullptr;
  std::uint32_t n_tiles = 0;

  Routing(const std::vector<std::int32_t>& ids, int tokens, int used,
          int experts) {
    std::vector<std::uint32_t> counts(experts, 0);
    for (const std::int32_t id : ids)
      ++counts[id];
    std::vector<std::int32_t> map;
    for (int e = 0; e < experts; ++e)
      for (std::uint32_t j = 0; j < (counts[e] + 127) / 128; ++j)
        map.push_back(static_cast<std::int32_t>(e | (j << 16)));
    n_tiles = static_cast<std::uint32_t>(map.size());
    const std::size_t compact = q::RoutedCompactRows(ids.size(), experts);
    auto* d_ids = Upload(ids);
    auto* d_counts = Upload(counts);
    auto* d_cursors = Upload(std::vector<std::int32_t>(experts, 0));
    bounds = Upload(std::vector<std::int32_t>(experts + 1, 0));
    rows_token = Upload(std::vector<std::int32_t>(compact, 0));
    rows_slot = Upload(std::vector<std::int32_t>(compact, 0));
    tiles = Upload(map);
    q::RoutedCompact(d_ids, d_counts, bounds, d_cursors, rows_token, rows_slot,
                     static_cast<std::uint32_t>(tokens),
                     static_cast<std::uint32_t>(used),
                     static_cast<std::uint32_t>(experts), nullptr);
    CheckHip(hipDeviceSynchronize(), "routing");
    hipFree(d_ids);
    hipFree(d_counts);
    hipFree(d_cursors);
  }
  Routing(const Routing&) = delete;
  Routing& operator=(const Routing&) = delete;
  ~Routing() {
    hipFree(bounds);
    hipFree(rows_token);
    hipFree(rows_slot);
    hipFree(tiles);
  }
};

/// `used` distinct experts per token, drawn from the first 3/4 of them, so
/// the rest get no rows.
std::vector<std::int32_t> DistinctIds(int tokens, Case c,
                                      std::uint32_t* state) {
  std::vector<std::int32_t> ids(static_cast<std::size_t>(tokens) * c.used);
  const int pool = std::max(c.used, c.experts * 3 / 4);
  for (int t = 0; t < tokens; ++t)
    for (int j = 0; j < c.used; ++j) {
      const auto first = ids.begin() + t * c.used;
      std::int32_t id = 0;
      do {
        id = static_cast<std::int32_t>(NextRandom(state) % pool);
      } while (std::find(first, first + j, id) != first + j);
      ids[t * c.used + j] = id;
    }
  return ids;
}

/// Random rows in [-1, 1] as F16, with `x` holding the rounded values.
std::vector<__half> HalfRows(std::vector<float>* x, std::uint32_t* state) {
  std::vector<__half> half(x->size());
  for (std::size_t i = 0; i < x->size(); ++i) {
    half[i] = __float2half(Uniform(state, -1.0F, 1.0F));
    (*x)[i] = __half2float(half[i]);
  }
  return half;
}

/// out[slot][r] = dot(W[ids[slot]][r], x[row]), where a slot's input row is
/// its token (gate and up) or the slot itself (down).
std::vector<double> RoutedDots(const std::vector<float>& dense,
                               const std::vector<float>& x,
                               const std::vector<std::int32_t>& ids, Case c,
                               bool slot_rows) {
  std::vector<double> out(ids.size() * c.m);
  for (std::size_t slot = 0; slot < ids.size(); ++slot) {
    const float* in = x.data() + (slot_rows ? slot : slot / c.used) * c.k;
    for (int r = 0; r < c.m; ++r) {
      const float* row =
          dense.data() + (static_cast<std::size_t>(ids[slot]) * c.m + r) * c.k;
      double acc = 0;
      for (int i = 0; i < c.k; ++i)
        acc += double(row[i]) * in[i];
      out[slot * c.m + r] = acc;
    }
  }
  return out;
}

/// Downloads slots x m F16 rows and checks the guard row after them.
std::vector<float> SlotRows(const __half* device, std::size_t slots, int m,
                            float guard, bool* guard_kept) {
  std::vector<__half> half((slots + 1) * m);
  CheckHip(hipDeviceSynchronize(), "sync");
  CheckHip(hipMemcpy(half.data(), device, half.size() * sizeof(__half),
                     hipMemcpyDeviceToHost),
           "hipMemcpy");
  std::vector<float> rows(slots * m);
  for (std::size_t i = 0; i < rows.size(); ++i)
    rows[i] = __half2float(half[i]);
  *guard_kept = true;
  for (int r = 0; r < m; ++r)
    *guard_kept &= __half2float(half[slots * m + r]) == guard;
  return rows;
}

constexpr float kGuard = -7.0F;

/// q::RoutedIqGatedGemm (the prefill route on the F16 matrix cores):
/// silu(gate) * up for tokens x used slots over 128-token tiles. The input
/// is F16 already, so the weights' and the output's F16 rounding alone
/// separate the result from the reference.
bool TestMatrixGated(int type, int tokens, Case c, std::uint32_t seed) {
  const auto gate =
      MakeExperts(type, c.experts, c.m, c.k, seed, ModelScale(type));
  const auto up =
      MakeExperts(type, c.experts, c.m, c.k, seed + 101, ModelScale(type));
  std::uint32_t state = seed * 19 + 7;
  std::vector<float> x(static_cast<std::size_t>(tokens) * c.k);
  const auto half = HalfRows(&x, &state);
  const auto ids = DistinctIds(tokens, c, &state);
  const auto g = RoutedDots(DequantAll(type, gate, c.experts, c.m, c.k), x, ids,
                            c, /*slot_rows=*/false);
  const auto u = RoutedDots(DequantAll(type, up, c.experts, c.m, c.k), x, ids,
                            c, /*slot_rows=*/false);
  std::vector<double> want(g.size());
  for (std::size_t i = 0; i < g.size(); ++i)
    want[i] = g[i] / (1.0 + std::exp(-g[i])) * u[i];

  const Routing routing(ids, tokens, c.used, c.experts);
  auto* dg = Upload(gate);
  auto* du = Upload(up);
  auto* dx = Upload(half);
  auto* dout =
      Upload(std::vector<__half>((ids.size() + 1) * c.m, __float2half(kGuard)));
  const bool launched = q::RoutedIqGatedGemm(
      dg, du, static_cast<q::WeightType>(type), dx, routing.tiles,
      routing.n_tiles, routing.bounds, routing.rows_token, routing.rows_slot,
      dout, c.m, c.k, nullptr);
  bool guard_kept = false;
  const auto got = SlotRows(dout, ids.size(), c.m, kGuard, &guard_kept);
  hipFree(dg);
  hipFree(du);
  hipFree(dx);
  hipFree(dout);
  char what[96];
  std::snprintf(what, sizeof(what), "matrix gated %s m%d k%d tokens %d used %d",
                Name(type), c.m, c.k, tokens, c.used);
  if (!launched || !guard_kept) {
    std::printf("%-44s %s FAIL\n", what,
                launched ? "wrote past its rows" : "rejected");
    return false;
  }
  return Close(what, got, want, 2e-3, 1e-4);
}

/// q::RoutedIqGemm: the down projection of the same route, one F16 input
/// row per slot.
bool TestMatrixDown(int type, int tokens, Case c, std::uint32_t seed) {
  const auto w = MakeExperts(type, c.experts, c.m, c.k, seed, ModelScale(type));
  std::uint32_t state = seed * 23 + 11;
  const auto ids = DistinctIds(tokens, c, &state);
  std::vector<float> x(ids.size() * c.k);
  const auto half = HalfRows(&x, &state);
  const auto want = RoutedDots(DequantAll(type, w, c.experts, c.m, c.k), x, ids,
                               c, /*slot_rows=*/true);

  const Routing routing(ids, tokens, c.used, c.experts);
  auto* dw = Upload(w);
  auto* dx = Upload(half);
  auto* dout =
      Upload(std::vector<__half>((ids.size() + 1) * c.m, __float2half(kGuard)));
  const bool launched =
      q::RoutedIqGemm(dw, static_cast<q::WeightType>(type), dx, routing.tiles,
                      routing.n_tiles, routing.bounds, routing.rows_slot,
                      routing.rows_slot, dout, c.m, c.k, nullptr);
  bool guard_kept = false;
  const auto got = SlotRows(dout, ids.size(), c.m, kGuard, &guard_kept);
  hipFree(dw);
  hipFree(dx);
  hipFree(dout);
  char what[96];
  std::snprintf(what, sizeof(what), "matrix down %s m%d k%d tokens %d used %d",
                Name(type), c.m, c.k, tokens, c.used);
  if (!launched || !guard_kept) {
    std::printf("%-44s %s FAIL\n", what,
                launched ? "wrote past its rows" : "rejected");
    return false;
  }
  return Close(what, got, want, 2e-3, 1e-4);
}

/// The F16 bits q::RoutedIqGatedGemm (gated) or q::RoutedIqGemm writes for
/// tokens x used slots; empty when the launch is refused. With `padded` the
/// rows of x (and a down projection's output rows) lie further apart, as
/// prefill keeps them; empty too when a launch writes between them.
std::vector<std::uint16_t> MatrixBits(int type, bool gated,
                                      const std::uint8_t* w0,
                                      const std::uint8_t* w1,
                                      const std::vector<__half>& x,
                                      const std::vector<std::int32_t>& ids,
                                      int tokens, Case c, bool padded = false) {
  const Routing routing(ids, tokens, c.used, c.experts);
  const std::size_t k = c.k;
  const std::size_t m = c.m;
  const std::size_t x_stride = padded ? k + 64 : k;
  const std::size_t out_stride = padded && !gated ? m + 128 : m;
  std::vector<__half> rows(x.size() / k * x_stride, __float2half(kGuard));
  for (std::size_t r = 0; r < x.size() / k; ++r)
    std::copy_n(x.begin() + r * k, k, rows.begin() + r * x_stride);
  auto* dx = Upload(rows);
  auto* dout = Upload(
      std::vector<__half>(ids.size() * out_stride, __float2half(kGuard)));
  const auto weight_type = static_cast<q::WeightType>(type);
  const bool launched =
      gated
          ? q::RoutedIqGatedGemm(w0, w1, weight_type, dx, routing.tiles,
                                 routing.n_tiles, routing.bounds,
                                 routing.rows_token, routing.rows_slot, dout,
                                 c.m, c.k, nullptr, padded ? x_stride : 0)
          : q::RoutedIqGemm(w0, weight_type, dx, routing.tiles, routing.n_tiles,
                            routing.bounds, routing.rows_slot,
                            routing.rows_slot, dout, c.m, c.k, nullptr,
                            padded ? x_stride : 0, padded ? out_stride : 0);
  std::vector<std::uint16_t> bits(ids.size() * out_stride);
  CheckHip(hipDeviceSynchronize(), "sync");
  CheckHip(hipMemcpy(bits.data(), dout, bits.size() * sizeof(std::uint16_t),
                     hipMemcpyDeviceToHost),
           "hipMemcpy");
  hipFree(dx);
  hipFree(dout);
  const auto guard = __float2half(kGuard);
  std::uint16_t guard_bits = 0;
  std::memcpy(&guard_bits, &guard, sizeof(guard_bits));
  bool kept = true;
  for (std::size_t r = 0; r < ids.size(); ++r) {
    const auto row = bits.begin() + r * out_stride;
    kept &= std::all_of(row + m, row + out_stride,
                        [&](std::uint16_t b) { return b == guard_bits; });
    std::copy_n(row, m, bits.begin() + r * m);
  }
  bits.resize(launched && kept ? ids.size() * m : 0);
  return bits;
}

/// A row of the matrix route does not depend on the rows launched with it:
/// a pass split at any token gives the bits of the whole pass, as a prompt
/// resumed from a cached prefix must. Nor does it depend on the space between
/// the rows.
bool TestMatrixSplit(int type, bool gated, Case c, std::uint32_t seed) {
  constexpr int kTokens = 300;
  constexpr int kSplit = 137;
  const auto w0 =
      MakeExperts(type, c.experts, c.m, c.k, seed, ModelScale(type));
  const auto w1 =
      MakeExperts(type, c.experts, c.m, c.k, seed + 101, ModelScale(type));
  std::uint32_t state = seed * 29 + 5;
  const auto ids = DistinctIds(kTokens, c, &state);
  // Gate and up read a row per token, down a row per slot.
  const std::size_t per_token = gated ? 1 : c.used;
  std::vector<float> x(kTokens * per_token * c.k);
  const auto half = HalfRows(&x, &state);
  auto* d0 = Upload(w0);
  auto* d1 = Upload(w1);
  const auto ids_cut = ids.begin() + kSplit * c.used;
  const auto x_cut = half.begin() + kSplit * per_token * c.k;
  const auto whole = MatrixBits(type, gated, d0, d1, half, ids, kTokens, c);
  const auto first = MatrixBits(type, gated, d0, d1, {half.begin(), x_cut},
                                {ids.begin(), ids_cut}, kSplit, c);
  const auto rest = MatrixBits(type, gated, d0, d1, {x_cut, half.end()},
                               {ids_cut, ids.end()}, kTokens - kSplit, c);
  const auto apart = MatrixBits(type, gated, d0, d1, half, ids, kTokens, c,
                                /*padded=*/true);
  hipFree(d0);
  hipFree(d1);
  const bool ok =
      !whole.empty() && apart == whole &&
      first.size() + rest.size() == whole.size() &&
      std::equal(first.begin(), first.end(), whole.begin()) &&
      std::equal(rest.begin(), rest.end(), whole.begin() + first.size());
  char what[96];
  std::snprintf(what, sizeof(what), "matrix %s %s split at %d of %d",
                gated ? "gated" : "down", Name(type), kSplit, kTokens);
  std::printf("%-44s %s\n", what, ok ? "ok" : "FAIL");
  return ok;
}

/// The matrix route refuses what it has no kernel for: pairs of the two
/// down-only formats, other formats and a K that is not whole blocks.
bool TestMatrixRefusals() {
  const std::vector<std::int32_t> ids{0, 1};
  const Routing routing(ids, 1, 2, 2);
  auto* w = Upload(std::vector<std::uint8_t>(4096, 0));
  auto* x = Upload(std::vector<__half>(4096, __float2half(0.0F)));
  auto* out = Upload(std::vector<__half>(4096, __float2half(0.0F)));
  const auto gated = [&](int type, int k) {
    return q::RoutedIqGatedGemm(w, w, static_cast<q::WeightType>(type), x,
                                routing.tiles, routing.n_tiles, routing.bounds,
                                routing.rows_token, routing.rows_slot, out, 2,
                                k, nullptr);
  };
  const auto down = [&](int type, int k) {
    return q::RoutedIqGemm(w, static_cast<q::WeightType>(type), x,
                           routing.tiles, routing.n_tiles, routing.bounds,
                           routing.rows_slot, routing.rows_slot, out, 2, k,
                           nullptr);
  };
  const bool refused = !gated(kIQ3S, 256) && !gated(kIQ4XS, 256) &&
                       !gated(kQ4K, 256) && !gated(kIQ2XXS, 128) &&
                       !down(kQ4K, 256) && !down(kIQ2XS, 128);
  CheckHip(hipDeviceSynchronize(), "sync");
  hipFree(w);
  hipFree(x);
  hipFree(out);
  std::printf("%-44s %s\n", "matrix route refusals", refused ? "ok" : "FAIL");
  return refused;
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
  // The prefill route on the F16 matrix cores: the model's geometry with
  // short ragged buckets, then rows past the last full tile (M not a multiple
  // of 16) with buckets of several 128-token tiles, and a single token.
  const Case ragged_gate_up{200, 512, 12, 4};
  for (const int type : {kIQ2XXS, kIQ2XS, kIQ2S, kIQ3XXS}) {
    ok &= TestMatrixGated(type, 24, wide_gate_up, ++seed);
    for (const int tokens : {1, 400})
      ok &= TestMatrixGated(type, tokens, ragged_gate_up, ++seed);
    ok &= TestMatrixSplit(type, /*gated=*/true, ragged_gate_up, ++seed);
  }
  const Case matrix_down{2048, 512, 32, 8};
  const Case ragged_down{300, 256, 12, 4};
  for (const int type : {kIQ2XXS, kIQ2XS, kIQ2S, kIQ3XXS, kIQ3S, kIQ4XS}) {
    ok &= TestMatrixDown(type, 24, matrix_down, ++seed);
    for (const int tokens : {1, 400})
      ok &= TestMatrixDown(type, tokens, ragged_down, ++seed);
    ok &= TestMatrixSplit(type, /*gated=*/false, ragged_down, ++seed);
  }
  ok &= TestMatrixRefusals();
  // Q4_K keeps its existing paths.
  ok &= TestVec(kQ4K, 1, gate_up, ++seed);
  ok &= TestVec(kQ4K, 8, down, ++seed);
  // A down projection whose last 32 rows are 16 whole rows and 7 more, at an
  // odd M: every other output row starts on two bytes.
  const Case odd_down{311, 256, 12, 4};
  for (const int type : {kIQ2XXS, kIQ2XS, kIQ2S, kIQ3XXS, kIQ3S, kIQ4XS})
    ok &= TestMatrixDown(type, 400, odd_down, ++seed);
  std::printf(ok ? "routed IQ ops: PASS\n" : "routed IQ ops: FAIL\n");
  return ok ? 0 : 1;
}
