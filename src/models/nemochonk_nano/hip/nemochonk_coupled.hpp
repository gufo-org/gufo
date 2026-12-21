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

/// Rows of one CoupledArgmax launch.
inline constexpr int kCoupledMaxRows = 16;
struct CoupledRows {
  std::uint32_t pos[kCoupledMaxRows]{};
};

/// Device scratch of CoupledArgmax (zeroed once at allocation; every launch
/// leaves its counters at zero).
struct CoupledScratch;
[[nodiscard]] std::size_t CoupledScratchBytes();

/// For each of `rows` rows of x (ld floats apart, 262,144 values a row, ids
/// below n): m = the row's maximum over [0, n), S = {i < n : x_i - m >=
/// delta} (delta = T ln(min_p), or -inf), and ids[row] = the argmax over S
/// of (x_i - m) inv_t + CoupledGumbel(key, rows.pos[row], i) (lower id on
/// ties; -1 when the row has no finite maximum), values[row] = x[ids[row]].
/// `ids` and `values` may be mapped host memory. False (launching nothing)
/// outside that shape.
bool CoupledArgmax(hipStream_t s, const float* x, int ld, int n, int rows,
                   const CoupledRows& pos, CoupledKey key, float inv_t,
                   float delta, CoupledScratch* scratch, std::int32_t* ids,
                   float* values);

/// Rows CollectNear lists at most, per logits row.
inline constexpr int kNearCap = 1024;
/// A logits row's values near its maximum: every i with x_i - max >= window,
/// in no particular order (`count` past kNearCap: only some of them).
struct NearRow {
  float max{0.0f};
  std::int32_t count{0};
  std::int32_t ids[kNearCap];
  float values[kNearCap];
};

/// out[row] (mapped host memory) for each of `rows` rows of x, within
/// CoupledArgmax's shape (false, launching nothing, outside it).
bool CollectNear(hipStream_t s, const float* x, int ld, int n, int rows,
                 float window, CoupledScratch* scratch, NearRow* out);

}  // namespace gufo::models::nemochonk::hipk
