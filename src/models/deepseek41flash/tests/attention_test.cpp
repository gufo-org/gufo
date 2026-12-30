// Batched (matrix-core) and split decode attention against a double
// precision reference of the plain softmax-with-sink over window and
// compressed rows; the indexer scores against the same kind of reference.
// The compressed rows are packed FP4, checked bit for bit against the
// fake-quantized floats through a host decoding of the documented format.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "ds41_v41.h"
#include "tests/support/parallel_for.hpp"

namespace {

constexpr uint32_t kHeads = 64;
constexpr uint32_t kDim = 512;
constexpr uint32_t kWindow = 128;
constexpr uint32_t kTopK = 512;
constexpr uint32_t kRope = 64;

template<typename T>
T* Device(const std::vector<T>& host) {
  void* p = nullptr;
  if (hipMalloc(&p, std::max<std::size_t>(host.size(), 1) * sizeof(T)) !=
      hipSuccess)
    return nullptr;
  (void)hipMemcpy(p, host.data(), host.size() * sizeof(T),
                  hipMemcpyHostToDevice);
  return static_cast<T*>(p);
}

int g_format_errors = 0;

/* The stored FP4 row format decoded on the host, as documented with
 * ds41_fp4_rows. */
float HostFp4(const std::vector<uint8_t>& codes,
              const std::vector<uint8_t>& scales, std::size_t i, uint32_t block,
              bool e4m3) {
  static const float kE2m1[8] = {0.0f, 0.5f, 1.0f, 1.5f,
                                 2.0f, 3.0f, 4.0f, 6.0f};
  const uint32_t c = (codes[i / 2] >> (4 * (i & 1))) & 15u;
  const uint32_t b = scales[i / block];
  float scale;
  if (e4m3) {
    const uint32_t e = b >> 3, m = b & 7u;
    scale =
        e ? std::ldexp(1.0f + m / 8.0f, (int)e - 7) : std::ldexp((float)m, -9);
  } else {
    scale = std::ldexp(1.0f, (int)b - 127);
  }
  return (c & 8u ? -kE2m1[c & 7u] : kE2m1[c & 7u]) * scale;
}

/* Packs v as FP4 rows with ds41_v41_fp4_store, replaces v by the values of
 * ds41_v41_fp4_fake_quant (the reference), and counts in g_format_errors
 * the values whose host decoding of the packed bytes differs from them. */
ds41_fp4_rows Fp4(std::vector<float>& v, uint32_t block, bool e4m3,
                  uint8_t** codes_out, uint8_t** scales_out) {
  std::vector<uint8_t> codes(v.size() / 2), scales(v.size() / block);
  float* x = Device(v);
  uint8_t* dcodes = Device(codes);
  uint8_t* dscales = Device(scales);
  if (!x || !dcodes || !dscales ||
      ds41_v41_fp4_store(x, dcodes, dscales, (uint32_t)v.size(), block, e4m3) ||
      ds41_v41_fp4_fake_quant(x, (uint32_t)v.size(), block, e4m3) ||
      hipDeviceSynchronize() != hipSuccess) {
    g_format_errors++;
  }
  (void)hipMemcpy(v.data(), x, v.size() * sizeof(float), hipMemcpyDeviceToHost);
  (void)hipMemcpy(codes.data(), dcodes, codes.size(), hipMemcpyDeviceToHost);
  (void)hipMemcpy(scales.data(), dscales, scales.size(), hipMemcpyDeviceToHost);
  (void)hipFree(x);
  for (std::size_t i = 0; i < v.size(); i++) {
    const float got = HostFp4(codes, scales, i, block, e4m3);
    if (std::memcmp(&got, &v[i], sizeof(float)) != 0)
      g_format_errors++;
  }
  *codes_out = dcodes;
  *scales_out = dscales;
  return {dcodes, dscales};
}

/* The FP8 rounding of ds41_v41_rope_fp8 on 32-value blocks. */
void HostFp8(float* v) {
  float amax = 0.0f;
  for (int i = 0; i < 32; i++)
    amax = std::max(amax, std::fabs(v[i]));
  int e = 0;
  const float m = std::frexp(std::max(amax, 1.0e-4f) / 448.0f, &e);
  const float scale = std::ldexp(1.0f, m == 0.5f ? e - 1 : e);
  for (int i = 0; i < 32; i++) {
    const float x = std::min(std::max(v[i] / scale, -448.0f), 448.0f);
    const float a = std::fabs(x);
    float step = 0.001953125f;
    if (a >= 0.015625f) {
      std::frexp(a, &e);
      step = std::ldexp(1.0f, e - 4);
    }
    v[i] =
        std::copysign(std::min(std::rint(a / step) * step, 448.0f), x) * scale;
  }
}

/* Rotates the tail kRope values of a row at position pos as
 * ds41_v41_rope_tail does (inverse: the opposite angle). */
void HostRope(float* row, const std::vector<float>& freq, uint32_t pos,
              bool inverse) {
  for (uint32_t i = 0; i < kRope / 2; i++) {
    const float angle = (float)pos * freq[i];
    const float c = std::cos(angle);
    const float s = inverse ? -std::sin(angle) : std::sin(angle);
    float* x = row + (kDim - kRope) + 2 * i;
    const float re = x[0], im = x[1];
    x[0] = re * c - im * s;
    x[1] = re * s + im * c;
  }
}

/* n tokens at pos0 with `comp_rows` compressed rows at the given ratio and
 * no window rows below `floor`; returns the worst relative RMS error over
 * tokens. With `rope`, q is
 * rotated first and the output gets the inverse rotation and the FP8
 * rounding. */
double Case(uint32_t pos0, uint32_t n, uint32_t ratio, uint32_t comp_rows,
            bool rope, uint32_t floor, bool split, std::mt19937& rng) {
  std::normal_distribution<float> normal;
  auto fill = [&](std::size_t count, float scale) {
    std::vector<float> v(count);
    for (auto& x : v)
      x = normal(rng) * scale;
    return v;
  };
  const auto q = fill((std::size_t)n * kHeads * kDim, 0.08f);
  const auto ring = fill((std::size_t)kWindow * kDim, 1.0f);
  const auto chunk = fill((std::size_t)n * kDim, 1.0f);
  auto comp = fill((std::size_t)std::max(comp_rows, 1u) * kDim, 1.0f);
  /* Rows of several magnitudes, down to subnormal E4M3 block scales. */
  for (std::size_t i = 0; i < comp.size(); i++)
    comp[i] *=
        (i / kDim) % 3 == 0 ? 1.0f : ((i / kDim) % 3 == 1 ? 1e-3f : 30.0f);
  uint8_t *dcodes = nullptr, *dscales = nullptr;
  const ds41_fp4_rows dcomp = Fp4(comp, 16, true, &dcodes, &dscales);
  const auto sinks = fill(kHeads, 1.0f);
  std::vector<uint32_t> idx((std::size_t)n * kTopK, 0);
  for (uint32_t t = 0; t < n; t++) {
    const uint32_t len =
        ratio ? std::min(comp_rows, (pos0 + t + 1) / ratio) : 0;
    std::vector<uint32_t> rows(len);
    for (uint32_t j = 0; j < len; j++)
      rows[j] = j;
    std::shuffle(rows.begin(), rows.end(), rng);
    for (uint32_t j = 0; j < std::min(len, kTopK); j++)
      idx[(std::size_t)t * kTopK + j] = rows[j];
  }
  auto* dq = Device(q);
  auto* dring = Device(ring);
  auto* dchunk = Device(chunk);
  auto* dsinks = Device(sinks);
  auto* didx = Device(idx);
  std::vector<float> partial_host((std::size_t)n * kHeads *
                                  DS41_V41_ATTN_PARTIAL_PER_HEAD);
  auto* dpartial = Device(partial_host);
  std::vector<float> freq(kRope / 2);
  for (uint32_t i = 0; i < kRope / 2; i++)
    freq[i] = std::pow(160000.0f, -(float)(2 * i) / kRope);
  auto* dfreq = Device(freq);
  float *dout = nullptr, *dtable = nullptr;
  (void)hipMalloc(&dout, sizeof(float) * n * kHeads * kDim);
  (void)hipMalloc(&dtable, sizeof(float) * n * kRope);
  const float scale = 1.0f / std::sqrt((float)kDim);
  const bool matrix = !(n < DS41_V41_ATTN_SPLIT_TOKENS || split);
  int rc = ds41_v41_attention(
      dq, dring, dchunk, kWindow, floor, dcomp, didx, kTopK, ratio, dsinks,
      dout, nullptr, matrix ? nullptr : dpartial, pos0, n, kHeads, kDim, scale,
      rope ? dfreq : nullptr, kRope, dtable, nullptr);
  std::vector<float> out((std::size_t)n * kHeads * kDim);
  (void)hipDeviceSynchronize();
  (void)hipMemcpy(out.data(), dout, out.size() * sizeof(float),
                  hipMemcpyDeviceToHost);
  /* The split form's in-kernel output rotation and FP8 rounding give the
   * bits of the separate rope_tail, unrotated attention and rope_fp8
   * launches. */
  if (rc == 0 && !matrix && rope) {
    float* dq_rot = Device(q);
    float* dsep = nullptr;
    (void)hipMalloc(&dsep, sizeof(float) * out.size());
    rc = ds41_v41_rope_tail(dq_rot, n * kHeads, kDim, kRope, dfreq, pos0,
                            kHeads, 1, 0) ||
         ds41_v41_attention(dq_rot, dring, dchunk, kWindow, floor, dcomp, didx,
                            kTopK, ratio, dsinks, dsep, nullptr, dpartial, pos0,
                            n, kHeads, kDim, scale, nullptr, kRope, dtable,
                            nullptr) ||
         ds41_v41_rope_fp8(dsep, n * kHeads, kDim, kRope, dfreq, pos0, kHeads,
                           1, 1);
    std::vector<float> sep(out.size());
    (void)hipDeviceSynchronize();
    (void)hipMemcpy(sep.data(), dsep, sep.size() * sizeof(float),
                    hipMemcpyDeviceToHost);
    if (rc == 0 &&
        std::memcmp(sep.data(), out.data(), out.size() * sizeof(float)) != 0) {
      std::printf("attention n=%u: fused rotation differs\n", n);
      rc = 1;
    }
    (void)hipFree(dq_rot);
    (void)hipFree(dsep);
  }
  /* Storing the chunk's rows in the ring (ring_store) leaves the output's
   * bits and puts row t at slot (pos0 + t) % window. */
  if (rc == 0 && n <= kWindow && kDim == 512) {
    float* dq2 = Device(q);
    float* dring2 = Device(ring);
    float* dout2 = nullptr;
    (void)hipMalloc(&dout2, sizeof(float) * out.size());
    rc = ds41_v41_attention(
        dq2, dring2, dchunk, kWindow, floor, dcomp, didx, kTopK, ratio, dsinks,
        dout2, nullptr, matrix ? nullptr : dpartial, pos0, n, kHeads, kDim,
        scale, rope ? dfreq : nullptr, kRope, dtable, dring2);
    std::vector<float> got(out.size()), got_ring(ring.size());
    (void)hipDeviceSynchronize();
    (void)hipMemcpy(got.data(), dout2, got.size() * sizeof(float),
                    hipMemcpyDeviceToHost);
    (void)hipMemcpy(got_ring.data(), dring2, got_ring.size() * sizeof(float),
                    hipMemcpyDeviceToHost);
    std::vector<float> want_ring = ring;
    for (uint32_t t = 0; t < n; t++)
      std::memcpy(&want_ring[(std::size_t)((pos0 + t) % kWindow) * kDim],
                  &chunk[(std::size_t)t * kDim], kDim * sizeof(float));
    if (rc == 0 &&
        (std::memcmp(got.data(), out.data(), out.size() * sizeof(float)) != 0 ||
         got_ring != want_ring)) {
      std::printf("attention n=%u: ring store differs\n", n);
      rc = 1;
    }
    for (float* p : {dq2, dring2, dout2})
      (void)hipFree(p);
  }
  /* The matrix-core form's FP16 output is its FP32 output rounded, with its
   * rows packed or apart; what lies between them stays as it was. */
  constexpr uint32_t kRow = kHeads * kDim;
  const auto half_rows = [&](uint32_t stride, const auto& attend) {
    const uint32_t line = stride ? stride : kRow;
    std::vector<uint16_t> half((std::size_t)n * line, 0x7B7B), want = half;
    for (std::size_t i = 0; i < out.size(); i++)
      want[i / kRow * line + i % kRow] =
          std::bit_cast<uint16_t>(static_cast<_Float16>(out[i]));
    auto* dhalf = Device(half);
    const int failed = attend(dhalf, stride);
    (void)hipDeviceSynchronize();
    (void)hipMemcpy(half.data(), dhalf, half.size() * sizeof(uint16_t),
                    hipMemcpyDeviceToHost);
    (void)hipFree(dhalf);
    if (!failed && half == want)
      return 0;
    std::printf("attention n=%u: FP16 output differs, stride %u\n", n, line);
    return 1;
  };
  for (const uint32_t stride : {0u, kRow + DS41_V41_ROW_GAP})
    if (rc == 0 && matrix)
      rc = half_rows(stride, [&](uint16_t* dhalf, uint32_t apart) {
        return ds41_v41_attention(dq, dring, dchunk, kWindow, floor, dcomp,
                                  didx, kTopK, ratio, dsinks, nullptr, dhalf,
                                  nullptr, pos0, n, kHeads, kDim, scale,
                                  rope ? dfreq : nullptr, kRope, dtable,
                                  nullptr, nullptr, nullptr, apart);
      });
  /* Q as DS41_V41_DENSE_OUT_QROPE heads (FP16 except the rope floats) gives
   * the FP32 rows' output bit for bit. */
  if (rc == 0 && matrix && kDim == 512 && kRope == 64) {
    constexpr uint32_t kHalfDims = kDim - kRope;
    std::vector<uint8_t> mixed((std::size_t)n * kHeads *
                               DS41_V41_QROPE_HEAD_BYTES);
    for (std::size_t head = 0; head < (std::size_t)n * kHeads; head++) {
      uint8_t* dst = mixed.data() + head * DS41_V41_QROPE_HEAD_BYTES;
      const float* src = q.data() + head * kDim;
      for (uint32_t d = 0; d < kHalfDims; d++) {
        const uint16_t bits =
            std::bit_cast<uint16_t>(static_cast<_Float16>(src[d]));
        std::memcpy(dst + d * 2, &bits, 2);
      }
      std::memcpy(dst + kHalfDims * 2, src + kHalfDims, kRope * sizeof(float));
    }
    auto* dmixed = Device(mixed);
    float* dqr = nullptr;
    (void)hipMalloc(&dqr, sizeof(float) * out.size());
    rc = ds41_v41_attention_qrope(dmixed, dring, dchunk, kWindow, floor, dcomp,
                                  didx, kTopK, ratio, dsinks, dqr, nullptr,
                                  pos0, n, kHeads, kDim, scale,
                                  rope ? dfreq : nullptr, kRope, dtable);
    std::vector<float> got(out.size());
    (void)hipDeviceSynchronize();
    (void)hipMemcpy(got.data(), dqr, got.size() * sizeof(float),
                    hipMemcpyDeviceToHost);
    if (rc == 0 &&
        std::memcmp(got.data(), out.data(), out.size() * sizeof(float)) != 0) {
      std::printf("attention n=%u: QROPE input differs\n", n);
      rc = 1;
    }
    for (const uint32_t stride : {0u, kRow + DS41_V41_ROW_GAP})
      if (rc == 0)
        rc = half_rows(stride, [&](uint16_t* dhalf, uint32_t apart) {
          return ds41_v41_attention_qrope(
              dmixed, dring, dchunk, kWindow, floor, dcomp, didx, kTopK, ratio,
              dsinks, nullptr, dhalf, pos0, n, kHeads, kDim, scale,
              rope ? dfreq : nullptr, kRope, dtable, apart);
        });
    (void)hipFree(dmixed);
    (void)hipFree(dqr);
  }
  for (void* p : {(void*)dq, (void*)dring, (void*)dchunk, (void*)dcodes,
                  (void*)dscales, (void*)dsinks, (void*)didx, (void*)dpartial,
                  (void*)dout, (void*)dfreq, (void*)dtable})
    (void)hipFree(p);
  if (rc != 0)
    return INFINITY;

  /* The reference rows run on worker threads, one (token, head) each; the
   * error sums then fold them in the serial order. */
  std::vector<float> want_rows(out.size());
  gufo::test::ParallelFor((std::size_t)n * kHeads, [&](std::size_t item) {
    const uint32_t t = (uint32_t)(item / kHeads);
    const uint32_t h = (uint32_t)(item % kHeads);
    const uint32_t p = pos0 + t;
    const uint32_t lo =
        std::max(p + 1 > kWindow ? p + 1 - kWindow : 0, std::min(floor, p));
    std::vector<const float*> keys;
    for (uint32_t pos = lo; pos <= p; pos++)
      keys.push_back(pos < pos0 ? &ring[(std::size_t)(pos % kWindow) * kDim]
                                : &chunk[(std::size_t)(pos - pos0) * kDim]);
    const uint32_t len =
        ratio ? std::min({comp_rows, (p + 1) / ratio, kTopK}) : 0;
    for (uint32_t j = 0; j < len; j++)
      keys.push_back(
          &comp[(std::size_t)idx[(std::size_t)t * kTopK + j] * kDim]);
    std::vector<float> qrot(&q[((std::size_t)t * kHeads + h) * kDim],
                            &q[((std::size_t)t * kHeads + h + 1) * kDim]);
    if (rope)
      HostRope(qrot.data(), freq, p, false);
    const float* qh = qrot.data();
    std::vector<double> s(keys.size());
    double m = sinks[h];
    for (std::size_t j = 0; j < keys.size(); j++) {
      double dot = 0.0;
      for (uint32_t d = 0; d < kDim; d++)
        dot += (double)qh[d] * keys[j][d];
      s[j] = dot * scale;
      m = std::max(m, s[j]);
    }
    double den = std::exp(sinks[h] - m);
    for (auto& v : s)
      den += (v = std::exp(v - m));
    /* Keys outer, one sum per dimension: each sum keeps its key order. */
    std::vector<double> want(kDim, 0.0);
    for (std::size_t j = 0; j < keys.size(); j++)
      for (uint32_t d = 0; d < kDim; d++)
        want[d] += s[j] * keys[j][d];
    float* o = &want_rows[((std::size_t)t * kHeads + h) * kDim];
    for (uint32_t d = 0; d < kDim; d++)
      o[d] = (float)(want[d] / den);
    if (rope) {
      HostRope(o, freq, p, true);
      for (uint32_t d = 0; d < kDim; d += 32)
        HostFp8(&o[d]);
    }
  });
  double worst = 0.0;
  for (uint32_t t = 0; t < n; t++) {
    double err = 0.0, ref = 0.0;
    for (uint32_t h = 0; h < kHeads; h++) {
      for (uint32_t d = 0; d < kDim; d++) {
        const std::size_t at = ((std::size_t)t * kHeads + h) * kDim + d;
        const double want = want_rows[at];
        const double got = out[at];
        if (!std::isfinite(got))
          return INFINITY;
        err += (got - want) * (got - want);
        ref += want * want;
      }
    }
    worst = std::max(worst, std::sqrt(err / std::max(ref, 1e-30)));
  }
  return worst;
}

/* Indexer scores sum_h w[h] * scale * relu(q[h] . key[j]) for n tokens at
 * pos0 against double precision; returns the worst relative RMS error. */
double IndexerCase(uint32_t pos0, uint32_t n, uint32_t ratio,
                   std::mt19937& rng) {
  constexpr uint32_t heads = 32, dim = 128;
  const uint32_t len = (pos0 + n) / ratio;
  const uint64_t stride = len + 16;
  std::normal_distribution<float> normal;
  std::vector<float> q((std::size_t)n * heads * dim),
      keys((std::size_t)len * dim), w((std::size_t)n * heads);
  for (auto* v : {&q, &keys, &w})
    for (float& x : *v)
      x = normal(rng);
  const float scale = 0.0625f;
  float* d_q = Device(q);
  uint8_t *d_codes = nullptr, *d_scales = nullptr;
  const ds41_fp4_rows d_keys = Fp4(keys, 32, false, &d_codes, &d_scales);
  float* d_w = Device(w);
  float* d_score = nullptr;
  (void)hipMalloc(&d_score, (std::size_t)n * stride * sizeof(float));
  if (!d_q || !d_codes || !d_w || !d_score ||
      ds41_v41_indexer_score(d_q, d_keys, d_w, scale, d_score, stride, pos0, n,
                             ratio, heads, dim) ||
      hipDeviceSynchronize() != hipSuccess) {
    std::fprintf(stderr, "indexer launch failed\n");
    return INFINITY;
  }
  std::vector<float> score((std::size_t)n * stride);
  (void)hipMemcpy(score.data(), d_score, score.size() * sizeof(float),
                  hipMemcpyDeviceToHost);
  (void)hipFree(d_codes);
  (void)hipFree(d_scales);
  for (float* p : {d_q, d_w, d_score})
    (void)hipFree(p);
  double worst = 0.0;
  for (uint32_t t = 0; t < n; t++) {
    const uint32_t visible = (pos0 + t + 1) / ratio;
    double err = 0.0, ref = 0.0;
    for (uint32_t j = 0; j < visible; j++) {
      double acc = 0.0;
      for (uint32_t h = 0; h < heads; h++) {
        double dot = 0.0;
        for (uint32_t d = 0; d < dim; d++)
          dot += (double)q[((std::size_t)t * heads + h) * dim + d] *
                 keys[(std::size_t)j * dim + d];
        acc += std::max(dot, 0.0) * w[(std::size_t)t * heads + h] * scale;
      }
      const double diff = score[t * stride + j] - acc;
      err += diff * diff;
      ref += acc * acc;
    }
    worst = std::max(worst, std::sqrt(err / std::max(ref, 1e-30)));
  }
  return worst;
}

/* ds41_v41_q_kv_norm against ds41_v41_rms_norm and ds41_v41_rope_fp8 (the
 * same loops, so identical values; the tolerance only admits reassociation
 * under fast-math, well below an FP8 step); returns the largest absolute
 * difference, or infinity if the FP16 copy of qr is not exactly the rounded
 * FP32 qr. */
double QkvNormCase(uint32_t pos0, uint32_t n, std::mt19937& rng) {
  constexpr uint32_t q_dim = 1280, kv_dim = 512, rope = 64;
  std::normal_distribution<float> normal;
  std::vector<float> qa((std::size_t)n * q_dim), kv((std::size_t)n * kv_dim),
      qw(q_dim), kw(kv_dim), freq(rope / 2);
  for (auto* v : {&qa, &kv, &qw, &kw})
    for (float& x : *v)
      x = normal(rng);
  for (uint32_t i = 0; i < rope / 2; i++)
    freq[i] = std::pow(10000.0f, -2.0f * i / rope);
  float *d_qa = Device(qa), *d_kv = Device(kv), *d_qw = Device(qw),
        *d_kw = Device(kw), *d_freq = Device(freq);
  float *qr[2] = {}, *kvn[2] = {};
  uint16_t* qr_half = nullptr;
  (void)hipMalloc(&qr_half, qa.size() * sizeof(uint16_t));
  for (int i = 0; i < 2; i++) {
    (void)hipMalloc(&qr[i], qa.size() * sizeof(float));
    (void)hipMalloc(&kvn[i], kv.size() * sizeof(float));
  }
  const float eps = 1e-6f;
  if (ds41_v41_rms_norm(d_qa, d_qw, qr[0], n, q_dim, eps) ||
      ds41_v41_rms_norm(d_kv, d_kw, kvn[0], n, kv_dim, eps) ||
      ds41_v41_rope_fp8(kvn[0], n, kv_dim, rope, d_freq, pos0, 1, 1, 0) ||
      ds41_v41_q_kv_norm(d_qa, d_qw, qr[1], qr_half, q_dim, d_kv, d_kw, kvn[1],
                         kv_dim, rope, d_freq, pos0, n, eps) ||
      hipDeviceSynchronize() != hipSuccess) {
    std::fprintf(stderr, "q kv norm launch failed\n");
    return INFINITY;
  }
  double worst = 0.0;
  for (int which = 0; which < 2; which++) {
    const std::size_t count = which ? kv.size() : qa.size();
    std::vector<float> a(count), b(count);
    (void)hipMemcpy(a.data(), which ? kvn[0] : qr[0], count * sizeof(float),
                    hipMemcpyDeviceToHost);
    (void)hipMemcpy(b.data(), which ? kvn[1] : qr[1], count * sizeof(float),
                    hipMemcpyDeviceToHost);
    for (std::size_t i = 0; i < count; i++)
      worst = std::max(worst, (double)std::fabs(a[i] - b[i]));
  }
  std::vector<float> full(qa.size());
  std::vector<uint16_t> half(qa.size());
  (void)hipMemcpy(full.data(), qr[1], full.size() * sizeof(float),
                  hipMemcpyDeviceToHost);
  (void)hipMemcpy(half.data(), qr_half, half.size() * sizeof(uint16_t),
                  hipMemcpyDeviceToHost);
  for (std::size_t i = 0; i < full.size(); i++)
    if (std::bit_cast<uint16_t>(static_cast<_Float16>(full[i])) != half[i])
      worst = INFINITY;
  for (float* p :
       {d_qa, d_kv, d_qw, d_kw, d_freq, qr[0], qr[1], kvn[0], kvn[1]})
    (void)hipFree(p);
  (void)hipFree(qr_half);
  return worst;
}

/* The narrow BF16 kernels (up to 64 tokens, and below 512 for few weight rows)
 * against the wide one: each token's outputs do not depend on the batch, so the
 * first n tokens of a 640-token batch must match an n-token batch bit for bit.
 * A TP2 rank's share of a pass can be on the other side of 512 tokens. */
bool Bf16NarrowCase(uint32_t rows, uint32_t k, uint32_t n, std::mt19937& rng) {
  constexpr uint32_t kWide = 640;
  std::normal_distribution<float> normal;
  std::vector<uint16_t> w((std::size_t)rows * k);
  std::vector<float> x((std::size_t)kWide * k);
  for (auto& v : w) {
    const float f = normal(rng) * 0.05f;
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    v = (uint16_t)(u >> 16);
  }
  for (std::size_t i = 0; i < x.size(); i++)
    x[i] = normal(rng) * (i % 7 == 0 ? 30.0f : 1.0f);
  uint16_t* dw = Device(w);
  float* dx = Device(x);
  float *wide = nullptr, *narrow = nullptr;
  (void)hipMalloc(&wide, (std::size_t)kWide * rows * sizeof(float));
  (void)hipMalloc(&narrow, (std::size_t)n * rows * sizeof(float));
  bool ok = dw && dx && wide && narrow &&
            ds41_v41_matmul_bf16(dw, dx, wide, rows, k, kWide) == 0 &&
            ds41_v41_matmul_bf16(dw, dx, narrow, rows, k, n) == 0 &&
            hipDeviceSynchronize() == hipSuccess;
  std::vector<float> a((std::size_t)n * rows), b(a.size());
  if (ok)
    ok = hipMemcpy(a.data(), wide, a.size() * sizeof(float),
                   hipMemcpyDeviceToHost) == hipSuccess &&
         hipMemcpy(b.data(), narrow, b.size() * sizeof(float),
                   hipMemcpyDeviceToHost) == hipSuccess &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
  (void)hipFree(dw);
  (void)hipFree(dx);
  (void)hipFree(wide);
  (void)hipFree(narrow);
  return ok;
}

/* Two BF16 products of a few tokens, the second reading the first one's output,
 * as a chain on a ticket: the same bits as ordinary launches in order, and
 * every workgroup counted. The first product takes long, so that a second one
 * that does not wait reads what was there before it. */
bool Bf16ChainCase(uint32_t n, std::mt19937& rng) {
  constexpr uint32_t kIn = 5120, kMid = 4096, kOut = 130;
  std::normal_distribution<float> normal;
  const auto weights = [&](std::size_t count) {
    std::vector<uint16_t> w(count);
    for (auto& v : w)
      v = (uint16_t)(std::bit_cast<uint32_t>(normal(rng) * 0.05f) >> 16);
    return w;
  };
  std::vector<float> x((std::size_t)n * kIn);
  for (auto& v : x)
    v = normal(rng);
  uint16_t* w1 = Device(weights((std::size_t)kMid * kIn));
  uint16_t* w2 = Device(weights((std::size_t)kOut * kMid));
  float* dx = Device(x);
  ds41_v41_ticket ticket{Device(std::vector<uint32_t>{0}), 0};
  std::vector<float> got[2];
  bool ok = w1 && w2 && dx && ticket.done;
  for (int chained = 0; chained < 2 && ok; chained++) {
    float* mid = Device(std::vector<float>((std::size_t)n * kMid, NAN));
    float* out = Device(std::vector<float>((std::size_t)n * kOut, NAN));
    ds41_v41_ticket* const post = chained ? &ticket : nullptr;
    ok = mid && out &&
         ds41_v41_matmul_bf16(w1, dx, mid, kMid, kIn, n, nullptr, post) == 0;
    const ds41_v41_ticket after = ticket;
    ok = ok &&
         ds41_v41_matmul_bf16(w2, mid, out, kOut, kMid, n,
                              chained ? &after : nullptr, post) == 0 &&
         hipDeviceSynchronize() == hipSuccess;
    got[chained].resize((std::size_t)n * kOut);
    ok = ok && hipMemcpy(got[chained].data(), out,
                         got[chained].size() * sizeof(float),
                         hipMemcpyDeviceToHost) == hipSuccess;
    (void)hipFree(mid);
    (void)hipFree(out);
  }
  uint32_t done = 0;
  ok = ok &&
       hipMemcpy(&done, ticket.done, sizeof(done), hipMemcpyDeviceToHost) ==
           hipSuccess &&
       done == ticket.count && ticket.count != 0 && std::isfinite(got[0][0]) &&
       std::memcmp(got[0].data(), got[1].data(),
                   got[0].size() * sizeof(float)) == 0;
  (void)hipFree(w1);
  (void)hipFree(w2);
  (void)hipFree(dx);
  (void)hipFree(ticket.done);
  return ok;
}

/* ds41_v41_matmul_bf16 (rows x k BF16 weights, n FP32 tokens) against
 * double precision; returns the worst error relative to the largest output
 * magnitude of a token. The batched form splits the activations into three
 * exact bfloat16 terms, so it stays at FP32 accumulation error. */
double Bf16MatmulCase(uint32_t rows, uint32_t k, uint32_t n,
                      std::mt19937& rng) {
  std::normal_distribution<float> normal;
  std::vector<uint16_t> w((std::size_t)rows * k);
  std::vector<float> wf(w.size()), x((std::size_t)n * k);
  for (std::size_t i = 0; i < w.size(); i++) {
    const float v = normal(rng) * 0.05f;
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    w[i] = (uint16_t)(u >> 16);
    u &= 0xffff0000u;
    std::memcpy(&wf[i], &u, sizeof(u));
  }
  for (std::size_t i = 0; i < x.size(); i++)
    x[i] = normal(rng) * (i % 7 == 0 ? 30.0f : 1.0f);
  uint16_t* dw = Device(w);
  float* dx = Device(x);
  float* dout = nullptr;
  (void)hipMalloc(&dout, (std::size_t)n * rows * sizeof(float));
  if (!dw || !dx || !dout || ds41_v41_matmul_bf16(dw, dx, dout, rows, k, n) ||
      hipDeviceSynchronize() != hipSuccess) {
    std::fprintf(stderr, "bf16 matmul launch failed\n");
    return INFINITY;
  }
  std::vector<float> out((std::size_t)n * rows);
  (void)hipMemcpy(out.data(), dout, out.size() * sizeof(float),
                  hipMemcpyDeviceToHost);
  (void)hipFree(dw);
  (void)hipFree(dx);
  (void)hipFree(dout);
  double worst = 0.0;
  for (uint32_t t = 0; t < n; t++) {
    std::vector<double> want(rows);
    double scale = 1e-30;
    for (uint32_t r = 0; r < rows; r++) {
      double acc = 0.0;
      for (uint32_t i = 0; i < k; i++)
        acc += (double)wf[(std::size_t)r * k + i] * x[(std::size_t)t * k + i];
      want[r] = acc;
      scale = std::max(scale, std::fabs(acc));
    }
    for (uint32_t r = 0; r < rows; r++) {
      const double got = out[(std::size_t)t * rows + r];
      if (!std::isfinite(got))
        return INFINITY;
      worst = std::max(worst, std::fabs(got - want[r]) / scale);
    }
  }
  return worst;
}

}  // namespace

/* Times a prompt pass's attention of n tokens at pos0 as the decoder runs it
 * (ratio 0, 1 or 2; DS41_V41_DENSE_OUT_QROPE heads, both rotations, FP16
 * output) on random rows, each token's top-k rows in ascending order; returns
 * the mean milliseconds per call and the FNV-1a hash of the output, for
 * comparing kernel builds. */
double Bench(uint32_t pos0, uint32_t n, uint32_t ratio, uint32_t heads,
             std::mt19937& rng, uint64_t* hash) {
  constexpr std::size_t kPattern = 1u << 20;  // random floats, repeated
  std::normal_distribution<float> normal;
  std::vector<float> pattern(kPattern);
  for (auto& v : pattern)
    v = normal(rng);
  const auto floats = [&](std::size_t count, float scale) {
    std::vector<float> v(count);
    for (std::size_t i = 0; i < count; i++)
      v[i] = pattern[(i + i / kPattern * 7919) % kPattern] * scale;
    return v;
  };
  const uint32_t comp_rows = ratio ? (pos0 + n) / ratio : 0;
  constexpr uint32_t kHalfDims = kDim - kRope;
  std::vector<uint8_t> q((std::size_t)n * heads * DS41_V41_QROPE_HEAD_BYTES);
  for (std::size_t head = 0; head < (std::size_t)n * heads; head++) {
    uint8_t* dst = q.data() + head * DS41_V41_QROPE_HEAD_BYTES;
    const float* src = &pattern[head * 977 % (kPattern - kDim)];
    for (uint32_t d = 0; d < kHalfDims; d++) {
      const uint16_t bits =
          std::bit_cast<uint16_t>(static_cast<_Float16>(src[d] * 0.08f));
      std::memcpy(dst + d * 2, &bits, 2);
    }
    for (uint32_t d = 0; d < kRope; d++) {
      const float v = src[kHalfDims + d] * 0.08f;
      std::memcpy(dst + kHalfDims * 2 + d * 4, &v, 4);
    }
  }
  const auto ring = floats((std::size_t)kWindow * kDim, 1.0f);
  const auto chunk = floats((std::size_t)n * kDim, 1.0f);
  std::vector<uint8_t> codes((std::size_t)std::max(comp_rows, 1u) * kDim / 2);
  std::vector<uint8_t> scales((std::size_t)std::max(comp_rows, 1u) * kDim / 16);
  for (auto& c : codes)
    c = static_cast<uint8_t>(rng());
  for (auto& c : scales)
    c = static_cast<uint8_t>(0x28 + rng() % 16);  // 2^-2 .. 2^-1
  std::vector<uint32_t> idx((std::size_t)n * kTopK, 0);
  std::vector<uint32_t> rows(comp_rows);
  for (uint32_t t = 0; t < n; t++) {
    const uint32_t len = ratio ? (pos0 + t + 1) / ratio : 0;
    for (uint32_t j = 0; j < len; j++)
      rows[j] = j;
    const uint32_t take = std::min(len, kTopK);
    for (uint32_t j = 0; j < take; j++)
      std::swap(rows[j], rows[j + rng() % (len - j)]);
    std::sort(rows.begin(), rows.begin() + take);
    std::copy_n(rows.begin(), take, idx.begin() + (std::ptrdiff_t)t * kTopK);
  }
  const auto sinks = floats(heads, 1.0f);
  std::vector<float> freq(kRope / 2);
  for (uint32_t i = 0; i < kRope / 2; i++)
    freq[i] = std::pow(10000.0f, -(float)i / (float)(kRope / 2));
  auto* dq = Device(q);
  auto* dring = Device(ring);
  auto* dchunk = Device(chunk);
  auto* dcodes = Device(codes);
  auto* dscales = Device(scales);
  auto* didx = Device(idx);
  auto* dsinks = Device(sinks);
  auto* dfreq = Device(freq);
  const std::size_t values = (std::size_t)n * heads * kDim;
  uint16_t* dout = nullptr;
  float* dtable = nullptr;
  (void)hipMalloc(&dout, sizeof(uint16_t) * values);
  (void)hipMalloc(&dtable, sizeof(float) * n * kRope);
  const auto run = [&] {
    return ds41_v41_attention_qrope(
        dq, dring, dchunk, kWindow, 0, {dcodes, dscales}, didx, kTopK, ratio,
        dsinks, nullptr, dout, pos0, n, heads, kDim,
        1.0f / std::sqrt((float)kDim), dfreq, kRope, dtable);
  };
  double ms = INFINITY;
  if (run() == 0 && hipDeviceSynchronize() == hipSuccess) {
    hipEvent_t start, stop;
    (void)hipEventCreate(&start);
    (void)hipEventCreate(&stop);
    constexpr int kReps = 20;
    (void)hipEventRecord(start);
    for (int i = 0; i < kReps; i++)
      (void)run();
    (void)hipEventRecord(stop);
    (void)hipEventSynchronize(stop);
    float total = 0.0f;
    (void)hipEventElapsedTime(&total, start, stop);
    ms = total / kReps;
    std::vector<uint16_t> out(values);
    (void)hipMemcpy(out.data(), dout, values * sizeof(uint16_t),
                    hipMemcpyDeviceToHost);
    *hash = 1469598103934665603ull;
    for (const uint16_t v : out)
      *hash = (*hash ^ v) * 1099511628211ull;
  }
  for (void* p :
       {(void*)dq, (void*)dring, (void*)dchunk, (void*)dcodes, (void*)dscales,
        (void*)didx, (void*)dsinks, (void*)dfreq, (void*)dout, (void*)dtable})
    (void)hipFree(p);
  return ms;
}

/* DSpark block attention: every query attends n_ring ring rows from
 * position `first` (slot pos % window) and all block rows, with sinks. */
double DsparkCase(uint32_t first, uint32_t n_ring, uint32_t n_block,
                  std::mt19937& rng) {
  std::normal_distribution<float> dist(0.0f, 1.0f);
  auto fill = [&](std::size_t n, float scale) {
    std::vector<float> v(n);
    for (float& x : v)
      x = scale * dist(rng);
    return v;
  };
  const std::vector<float> q =
      fill((std::size_t)n_block * kHeads * kDim, 0.05f);
  const std::vector<float> ring = fill((std::size_t)kWindow * kDim, 1.0f);
  const std::vector<float> block = fill((std::size_t)n_block * kDim, 1.0f);
  const std::vector<float> sinks = fill(kHeads, 1.0f);
  std::vector<float> out(q.size());
  float* dq = Device(q);
  float* dring = Device(ring);
  float* dblock = Device(block);
  float* dsinks = Device(sinks);
  float* dout = Device(out);
  const float scale = 1.0f / std::sqrt((float)kDim);
  if (ds41_v41_dspark_attention(dq, dring, first, n_ring, kWindow, dblock,
                                n_block, dsinks, dout, kHeads, kDim, scale) ||
      hipMemcpy(out.data(), dout, out.size() * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess)
    return 1.0;
  for (float* p : {dq, dring, dblock, dsinks, dout})
    (void)hipFree(p);
  double err = 0.0, norm = 0.0;
  for (uint32_t t = 0; t < n_block; t++) {
    for (uint32_t h = 0; h < kHeads; h++) {
      const float* qh = &q[((std::size_t)t * kHeads + h) * kDim];
      std::vector<const float*> keys;
      for (uint32_t j = 0; j < n_ring; j++)
        keys.push_back(&ring[(std::size_t)((first + j) % kWindow) * kDim]);
      for (uint32_t j = 0; j < n_block; j++)
        keys.push_back(&block[(std::size_t)j * kDim]);
      std::vector<double> score(keys.size());
      double m = sinks[h];
      for (std::size_t j = 0; j < keys.size(); j++) {
        double dot = 0.0;
        for (uint32_t d = 0; d < kDim; d++)
          dot += (double)qh[d] * keys[j][d];
        score[j] = dot * scale;
        m = std::max(m, score[j]);
      }
      double sum = std::exp(sinks[h] - m);
      for (double& v : score)
        sum += v = std::exp(v - m);
      for (uint32_t d = 0; d < kDim; d++) {
        double ref = 0.0;
        for (std::size_t j = 0; j < keys.size(); j++)
          ref += score[j] * keys[j][d];
        ref /= sum;
        const double got = out[((std::size_t)t * kHeads + h) * kDim + d];
        err = std::max(err, std::abs(got - ref));
        norm = std::max(norm, std::abs(ref));
      }
    }
  }
  return err / norm;
}

double DsparkRopeBatchCase(std::mt19937& rng) {
  constexpr uint32_t kHeads = 32;
  constexpr uint32_t kDim = 512;
  constexpr uint32_t kRope = 64;
  constexpr uint32_t kWindow = 128;
  constexpr uint32_t kRows = 5;
  constexpr uint32_t kJobs = 3;
  const uint32_t firsts[kJobs] = {1743, 0, 60};
  const uint32_t n_rings[kJobs] = {128, 3, 61};
  const uint32_t pos0s[kJobs] = {1871, 3, 121};
  std::normal_distribution<float> dist(0.0f, 1.0f);
  auto fill = [&](std::size_t n, float scale) {
    std::vector<float> v(n);
    for (float& x : v)
      x = scale * dist(rng);
    return v;
  };
  const std::vector<float> q =
      fill((std::size_t)kJobs * kRows * kHeads * kDim, 0.05f);
  const std::vector<float> ring =
      fill((std::size_t)kJobs * kWindow * kDim, 1.0f);
  const std::vector<float> block =
      fill((std::size_t)kJobs * kRows * kDim, 1.0f);
  const std::vector<float> sinks = fill(kHeads, 1.0f);
  std::vector<float> freq(kRope / 2);
  for (uint32_t i = 0; i < kRope / 2; i++)
    freq[i] = std::pow(10000.0f, -2.0f * (float)i / (float)kRope);

  float* dq_ref = Device(q);
  float* dq_bat = Device(q);
  float* dring = Device(ring);
  float* dblock = Device(block);
  float* dsinks = Device(sinks);
  float* dfreq = Device(freq);
  std::vector<float> out_ref(q.size(), 0.0f);
  std::vector<float> out_bat(q.size(), 0.0f);
  float* dout_ref = Device(out_ref);
  float* dout_bat = Device(out_bat);
  const float scale = 1.0f / std::sqrt((float)kDim);
  const std::size_t q_stride = (std::size_t)kRows * kHeads * kDim;
  ds41_dspark_attn_job jobs[kJobs];
  for (uint32_t j = 0; j < kJobs; j++) {
    float* qj = dq_ref + j * q_stride;
    float* oj = dout_ref + j * q_stride;
    const float* rj = dring + (std::size_t)j * kWindow * kDim;
    const float* bj = dblock + (std::size_t)j * kRows * kDim;
    if (ds41_v41_rope_tail(qj, kRows * kHeads, kDim, kRope, dfreq, pos0s[j],
                           kHeads, 1, 0) ||
        ds41_v41_dspark_attention(qj, rj, firsts[j], n_rings[j], kWindow, bj,
                                  kRows, dsinks, oj, kHeads, kDim, scale) ||
        ds41_v41_rope_fp8(oj, kRows * kHeads, kDim, kRope, dfreq, pos0s[j],
                          kHeads, 1, 1))
      return 1.0;
    jobs[j] = {dq_bat + j * q_stride,
               rj,
               bj,
               dout_bat + j * q_stride,
               dfreq,
               firsts[j],
               n_rings[j],
               pos0s[j]};
  }
  if (ds41_v41_dspark_attention_rope_batch(jobs, kJobs, kWindow, kRows, dsinks,
                                           kHeads, kDim, kRope, scale) ||
      hipMemcpy(out_ref.data(), dout_ref, out_ref.size() * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess ||
      hipMemcpy(out_bat.data(), dout_bat, out_bat.size() * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess)
    return 1.0;
  for (float* p :
       {dq_ref, dq_bat, dring, dblock, dsinks, dfreq, dout_ref, dout_bat})
    (void)hipFree(p);
  double max_diff = 0.0;
  for (std::size_t i = 0; i < out_ref.size(); i++)
    max_diff = std::max(max_diff, std::abs((double)out_bat[i] - out_ref[i]));
  return max_diff;
}

/* hc mean into a strided row, and the biased argmax: first index of the
 * largest finite sum, non-finite values skipped, -1 when none is finite. */
bool DsparkHelpers(std::mt19937& rng) {
  std::normal_distribution<float> dist(0.0f, 1.0f);
  constexpr uint32_t kHc = 4, kRowDim = 300, kRows = 3, kStride = 1000;
  std::vector<float> h(kRows * kHc * kRowDim);
  for (float& v : h)
    v = dist(rng);
  std::vector<float> out(kRows * kStride, 0.0f);
  float* dh = Device(h);
  float* dout = Device(out);
  bool ok = ds41_v41_hc_mean(dh, dout + 7, kStride, kHc, kRowDim, kRows) == 0 &&
            hipMemcpy(out.data(), dout, out.size() * sizeof(float),
                      hipMemcpyDeviceToHost) == hipSuccess;
  for (uint32_t t = 0; t < kRows && ok; t++)
    for (uint32_t i = 0; i < kRowDim; i++) {
      float sum = 0.0f;
      for (uint32_t c = 0; c < kHc; c++)
        sum += h[((std::size_t)t * kHc + c) * kRowDim + i];
      ok = ok && out[(std::size_t)t * kStride + 7 + i] == sum / kHc;
    }
  (void)hipFree(dh);
  (void)hipFree(dout);
  const uint32_t n = 129280;
  std::vector<float> x(n), bias(n);
  for (uint32_t i = 0; i < n; i++) {
    x[i] = dist(rng);
    bias[i] = dist(rng);
  }
  x[5000] = 40.0f;
  x[90000] =
      40.0f + bias[5000] - bias[90000];  // equal sum: the first index wins
  x[100] = INFINITY;
  x[200] = NAN;
  std::vector<int32_t> tokens(3, -2);
  float* dx = Device(x);
  float* dbias = Device(bias);
  int32_t* dtokens = Device(tokens);
  std::vector<float> none(16, NAN);
  float* dnone = Device(none);
  ok = ok && ds41_v41_argmax_bias(dx, dbias, n, dtokens, 1) == 0 &&
       ds41_v41_argmax_bias(dnone, nullptr, 16, dtokens, 2) == 0 &&
       hipMemcpy(tokens.data(), dtokens, tokens.size() * sizeof(int32_t),
                 hipMemcpyDeviceToHost) == hipSuccess;
  for (void* p : {(void*)dx, (void*)dbias, (void*)dtokens, (void*)dnone})
    (void)hipFree(p);
  std::printf(
      "dspark hc mean %s, argmax %d (expect 5000), none %d (expect -1)\n",
      ok ? "exact" : "MISMATCH", tokens[1], tokens[2]);
  return ok && tokens[1] == 5000 && tokens[2] == -1 && tokens[0] == -2;
}

/* Device argmax rows against the host's first finite maximum
 * (ds41_sample_argmax): ties at both ends of a row, non-finite values, a row
 * with none finite, and enough rows to share one launch. */
bool ArgmaxRows(std::mt19937& rng) {
  constexpr uint32_t kN = 129280, kRows = 9;
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<float> x((std::size_t)kRows * kN);
  for (float& v : x)
    v = dist(rng);
  const auto row = [&](uint32_t r) { return x.data() + (std::size_t)r * kN; };
  row(0)[3] = 9.0f;
  row(0)[kN - 1] = 9.0f;
  row(1)[kN - 1] = 50.0f;
  row(1)[7] = INFINITY;
  row(2)[0] = 30.0f;
  row(2)[1] = NAN;
  std::fill_n(row(3), kN, NAN);
  row(4)[64 * 256] = 12.0f;
  row(4)[64 * 256 - 1] = 12.0f;
  for (uint32_t i = 0; i < kN; i++)
    row(5)[i] = -1.0f - (float)(i % 1000) * 1e-3f;
  row(6)[100] = -0.0f;
  std::fill_n(row(6), kN, -INFINITY);
  row(6)[100] = -0.0f;
  row(6)[90] = 0.0f;
  float* dx = Device(x);
  int32_t* dt = Device(std::vector<int32_t>(kRows, -2));
  std::vector<int32_t> got(kRows, -2);
  bool ok = true;
  for (uint32_t rows : {1u, kRows})
    ok = ok && ds41_v41_argmax_rows(dx, kN, rows, dt) == 0 &&
         hipMemcpy(got.data(), dt, rows * sizeof(int32_t),
                   hipMemcpyDeviceToHost) == hipSuccess;
  bool same = ok;
  for (uint32_t r = 0; r < kRows; r++) {
    int want = -1;
    float best = -INFINITY;
    for (uint32_t i = 0; i < kN; i++)
      if (std::isfinite(row(r)[i]) && row(r)[i] > best) {
        best = row(r)[i];
        want = (int)i;
      }
    same = same && got[r] == want;
    if (got[r] != want)
      std::printf("argmax row %u: %d, host %d\n", r, got[r], want);
  }
  (void)hipFree(dx);
  (void)hipFree(dt);
  std::printf("argmax rows: %s\n", same ? "identical" : "MISMATCH");
  return same;
}

/* F16 weights (the Markov tables) give the same sums as their exact F32
 * widening, and the F16 gather the same row. */
bool F16Matmul(std::mt19937& rng) {
  std::normal_distribution<float> dist(0.0f, 1.0f);
  constexpr uint32_t kRows = 1000, kK = 256, kN = 3;
  std::vector<_Float16> w16(kRows * kK);
  std::vector<float> w32(w16.size()), x(kN * kK);
  for (std::size_t i = 0; i < w16.size(); i++) {
    w16[i] = (_Float16)(0.1f * dist(rng));
    w32[i] = (float)w16[i];
  }
  for (float& v : x)
    v = dist(rng);
  std::vector<float> a(kN * kRows), b(a.size()), row(kK), row_ref(kK);
  std::vector<int32_t> token = {417};
  _Float16* dw16 = Device(w16);
  float* dw32 = Device(w32);
  float* dx = Device(x);
  float* da = Device(a);
  float* db = Device(b);
  float* drow = Device(row);
  float* drow_ref = Device(row_ref);
  int32_t* dtoken = Device(token);
  bool ok =
      ds41_v41_matmul_f16((const uint16_t*)dw16, dx, da, kRows, kK, kN) == 0 &&
      ds41_v41_matmul_f32(dw32, dx, db, kRows, kK, kN) == 0 &&
      ds41_v41_gather_row(dw16, DS41_V41_ROW_F16, dtoken, 0, drow, kK) == 0 &&
      ds41_v41_gather_row(dw32, DS41_V41_ROW_F32, dtoken, 0, drow_ref, kK) ==
          0 &&
      hipMemcpy(a.data(), da, a.size() * sizeof(float),
                hipMemcpyDeviceToHost) == hipSuccess &&
      hipMemcpy(b.data(), db, b.size() * sizeof(float),
                hipMemcpyDeviceToHost) == hipSuccess &&
      hipMemcpy(row.data(), drow, kK * sizeof(float), hipMemcpyDeviceToHost) ==
          hipSuccess &&
      hipMemcpy(row_ref.data(), drow_ref, kK * sizeof(float),
                hipMemcpyDeviceToHost) == hipSuccess;
  for (void* p : {(void*)dw16, (void*)dw32, (void*)dx, (void*)da, (void*)db,
                  (void*)drow, (void*)drow_ref, (void*)dtoken})
    (void)hipFree(p);
  ok = ok && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0 &&
       std::memcmp(row.data(), row_ref.data(), kK * sizeof(float)) == 0;
  std::printf("f16 matmul and gather %s\n",
              ok ? "bit-identical to f32" : "MISMATCH");
  return ok;
}

int main(int argc, char** argv) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::printf("no HIP device\n");
    return 77;
  }
  /* --bench POS0 N RATIO [HEADS]: timing and output hash only. */
  if (argc >= 5 && !std::strcmp(argv[1], "--bench")) {
    std::mt19937 rng(7);
    const auto arg = [&](int i) { return (uint32_t)std::atoi(argv[i]); };
    const uint32_t heads = argc >= 6 ? arg(5) : 64;
    uint64_t hash = 0;
    const double ms = Bench(arg(2), arg(3), arg(4), heads, rng, &hash);
    std::printf(
        "attention pos0=%u n=%u ratio=%u heads=%u %.3f ms hash %016llx\n",
        arg(2), arg(3), arg(4), heads, ms, (unsigned long long)hash);
    return 0;
  }
  struct Shape {
    uint32_t pos0, n, ratio, comp_rows;
    bool rope;
    double tolerance;  // split decode is fp32; the batched form stages half
                       // operands; the FP8 rounding flips a few steps
    uint32_t floor = 0;
    bool split = false;  // up to 16 rows in the split decode form
  };
  const Shape shapes[] = {
      {12, 1, 0, 0, false, 1e-5},
      {12, 1, 2, 6, false, 1e-5},
      {700, 1, 2, 350, false, 1e-5},
      {2047, 1, 1, 2048, false, 1e-5},
      {3000, 3, 1, 3003, false, 1e-5},
      {0, 37, 2, 18, false, 2e-3},
      {200, 64, 1, 264, false, 2e-3},
      {2048, 40, 1, 2088, false, 2e-3},
      {300, 9, 0, 0, false, 2e-3},
      {700, 1, 2, 350, true, 2e-2},
      {3000, 3, 1, 3003, true, 2e-2},
      {0, 37, 2, 18, true, 2e-2},
      {2048, 40, 1, 2088, true, 2e-2},
      /* Window floors: below the batch (ring rows above it remain), inside
       * it (earlier rows see only themselves) and in split decode. */
      {2000, 40, 1, 2040, true, 2e-2, 1990},
      {1000, 20, 1, 1020, false, 2e-3, 1010},
      {3000, 3, 1, 3003, false, 1e-5, 2950},
      /* Speculative verification: 12 and 16 rows in the split decode form. */
      {3000, 12, 1, 3012, false, 1e-5, 0, true},
      {700, 16, 2, 358, false, 1e-5, 0, true},
      {3000, 16, 1, 3016, true, 2e-2, 0, true},
  };
  std::mt19937 rng(41);
  bool ok = true;
  for (const Shape& s : shapes) {
    const double e =
        Case(s.pos0, s.n, s.ratio, s.comp_rows, s.rope, s.floor, s.split, rng);
    std::printf("pos0=%u n=%u ratio=%u comp=%u rope=%d floor=%u rel_err=%.2e\n",
                s.pos0, s.n, s.ratio, s.comp_rows, s.rope ? 1 : 0, s.floor, e);
    ok = e < s.tolerance && ok;
  }
  /* Indexer scores: fp32 below five tokens, half operands on the matrix
   * cores above. */
  const Shape indexer[] = {
      {2047, 1, 1, 0, false, 1e-5},
      {101, 3, 2, 0, false, 1e-5},
      {3000, 4, 1, 0, false, 1e-5},
      {500, 20, 1, 0, false, 2e-3},
  };
  for (const Shape& s : indexer) {
    const double e = IndexerCase(s.pos0, s.n, s.ratio, rng);
    std::printf("indexer pos0=%u n=%u ratio=%u rel_err=%.2e\n", s.pos0, s.n,
                s.ratio, e);
    ok = e < s.tolerance && ok;
  }
  for (const uint32_t n : {1u, 37u}) {
    const double e = QkvNormCase(5000, n, rng);
    std::printf("q kv norm n=%u max_abs_diff=%.2e\n", n, e);
    ok = e < 1e-5 && ok;
  }
  /* Router, compressor and indexer shapes: FP32 kernel below 16 tokens, the
   * matrix cores above (tile edges at 37 and 200 tokens). */
  const uint32_t matmuls[][3] = {{384, 5120, 1},   {384, 5120, 37},
                                 {384, 5120, 65},  {384, 5120, 140},
                                 {512, 5120, 200}, {4096, 1280, 64}};
  for (const auto& m : matmuls) {
    const double e = Bf16MatmulCase(m[0], m[1], m[2], rng);
    std::printf("bf16 matmul rows=%u k=%u n=%u rel_err=%.2e\n", m[0], m[1],
                m[2], e);
    ok = e < 2e-6 && ok;
  }
  const uint32_t narrow_shapes[][2] = {{384, 5120}, {512, 5120}, {4096, 1280}};
  for (const auto& shape : narrow_shapes)
    for (const uint32_t n :
         {16u, 17u, 20u, 31u, 32u, 33u, 48u, 64u, 65u, 129u, 256u, 511u}) {
      const bool same = Bf16NarrowCase(shape[0], shape[1], n, rng);
      if (!same)
        std::printf(
            "bf16 narrow rows=%u k=%u n=%u differs from the wide kernel\n",
            shape[0], shape[1], n);
      ok = same && ok;
    }
  std::printf("bf16 narrow kernel checked against the wide kernel\n");
  for (const uint32_t n : {1u, 6u, 8u}) {
    const bool same = Bf16ChainCase(n, rng);
    std::printf("bf16 chain n=%u: %s\n", n, same ? "same bits" : "DIFFERS");
    ok = same && ok;
  }
  const uint32_t dspark[][3] = {{1743, 128, 5}, {0, 3, 5}, {60, 61, 2}};
  for (const auto& c : dspark) {
    const double e = DsparkCase(c[0], c[1], c[2], rng);
    std::printf("dspark attention first=%u ring=%u block=%u rel_err=%.2e\n",
                c[0], c[1], c[2], e);
    ok = e < 1e-5 && ok;
  }
  {
    const double e = DsparkRopeBatchCase(rng);
    std::printf("dspark attention rope batch max_abs_diff=%.2e\n", e);
    ok = e == 0.0 && ok;
  }
  ok = DsparkHelpers(rng) && ok;
  ok = ArgmaxRows(rng) && ok;
  ok = F16Matmul(rng) && ok;
  std::printf("fp4 row format mismatches %d\n", g_format_errors);
  ok = g_format_errors == 0 && ok;
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
