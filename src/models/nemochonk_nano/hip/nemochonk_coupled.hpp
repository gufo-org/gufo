// Coupled (Gumbel-max) sampling of NemoChonk's logits rows. The token at
// absolute position `pos` is the argmax over the sampler's allowed set S of
// (logit_i - max) / T + G(key, pos, i), G a standard Gumbel variate from a
// counter-based hash of (request key, position, token id). That is an exact
// draw from softmax(logit / T) restricted to S, and a deterministic function
// of the key and the logits: one-token decoding, MTP chains and verification
// trees emit the same tokens.
#pragma once

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace gufo::models::nemochonk::hipk {

/// MurmurHash3's 64-bit finalizer (a bijection).
__host__ __device__ inline std::uint64_t CoupledMix(std::uint64_t x) {
  x ^= x >> 33;
  x *= 0xFF51AFD7ED558CCDULL;
  x ^= x >> 33;
  x *= 0xC4CEB9FE1A85EC53ULL;
  x ^= x >> 33;
  return x;
}

/// The two words a request key expands to (CoupledBits' inputs).
struct CoupledKey {
  std::uint64_t a{0}, b{0};
};
__host__ __device__ inline CoupledKey CoupledExpand(std::uint64_t key) {
  const std::uint64_t a = CoupledMix(key ^ 0x9E3779B97F4A7C15ULL);
  return {a, CoupledMix(a ^ 0xD1B54A32D192ED03ULL)};
}

/// 64 random bits of (key, pos, id): injective in (pos, id) for one key
/// before the last mix (an odd multiplier and a bijective mix).
__host__ __device__ inline std::uint64_t CoupledBits(CoupledKey k,
                                                     std::uint32_t pos,
                                                     std::uint32_t id) {
  const std::uint64_t c = (static_cast<std::uint64_t>(pos) << 32) | id;
  return CoupledMix(CoupledMix(k.a + c * 0x9E3779B97F4A7C15ULL) ^ k.b);
}

/// u in (0, 1) strictly from the top 23 bits: (j + 1/2) 2^-23, exact in
/// float, then G = -log(-log u) (|G| < 17).
__host__ __device__ inline float CoupledGumbel(CoupledKey k, std::uint32_t pos,
                                               std::uint32_t id) {
  const auto j = static_cast<std::uint32_t>(CoupledBits(k, pos, id) >> 41);
  const float u = (static_cast<float>(j) + 0.5f) * (1.0f / 8388608.0f);
  return -logf(-logf(u));
}

/// Rows of one CoupledArgmax launch, each by its own request's rule: the
/// token at `pos` of the logits row `row`.
inline constexpr int kCoupledMaxRows = 16;
struct CoupledRow {
  CoupledKey key;
  std::uint32_t row{0}, pos{0};
  float inv_t{1.0f}, delta{-INFINITY};
};
struct CoupledRows {
  CoupledRow r[kCoupledMaxRows]{};
};

/// Device scratch of CoupledArgmax (zeroed once at allocation; every launch
/// leaves its counters at zero).
struct CoupledScratch;
[[nodiscard]] std::size_t CoupledScratchBytes();

/// For each r of `rows` rows, with x its row at.r[r].row (ld floats apart,
/// 262,144 values a row, ids below n) and its rule at.r[r]: m = the row's
/// maximum over [0, n), S = {i < n : x_i - m >= delta} (delta = T ln(min_p),
/// or -inf), and ids[r] = the argmax over S of (x_i - m) inv_t +
/// CoupledGumbel(key, pos, i) (lower id on ties; -1 when the row has no
/// finite maximum), values[r] = x[ids[r]].
/// `ids` and `values` may be mapped host memory. False (launching nothing)
/// outside that shape.
bool CoupledArgmax(hipStream_t s, const float* x, int ld, int n, int rows,
                   const CoupledRows& at, CoupledScratch* scratch,
                   std::int32_t* ids, float* values);

/// Rows CollectNear lists at most, per logits row.
inline constexpr int kNearCap = 1024;
inline constexpr double kNearMassError = 1e-4;
/// What CollectNear lists of the logits row `row`; inv_t > 0: its mass too.
struct NearRule {
  std::uint32_t row{0};
  float window{0.0f}, inv_t{0.0f};
  /// Below 0: values further than this from the maximum are upper bounds
  /// (ScreenHead's), so that `mass` is one too, and `least` leaves them out.
  float exact{0.0f};
};
struct NearRules {
  NearRule r[kCoupledMaxRows]{};
};
/// A logits row's values near its maximum: every i with x_i - max >= window,
/// in no particular order (`count` past kNearCap: only some of them), and
/// the row's softmax mass, sum exp((x_i - max) inv_t) (0 unless asked for),
/// within a relative kNearMassError; `least` is the mass of the values known
/// exactly.
struct NearRow {
  float max{0.0f};
  float mass{0.0f};
  float least{0.0f};
  std::int32_t count{0};
  std::int32_t ids[kNearCap];
  float values[kNearCap];
};

/// out[r] (mapped host memory) for each of `rows` rules, within
/// CoupledArgmax's shape (false, launching nothing, outside it).
bool CollectNear(hipStream_t s, const float* x, int ld, int n, int rows,
                 const NearRules& at, CoupledScratch* scratch, NearRow* out);

}  // namespace gufo::models::nemochonk::hipk
