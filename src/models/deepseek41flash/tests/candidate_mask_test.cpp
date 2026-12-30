// Candidate-block mask and its application against a host port of the
// reference: per token, max over `block`-row blocks of the source layer's
// indexer scores, newest block forced in, top `topk` blocks kept; masked rows
// score -inf in the later layers. Also the indexer top-k with tied scores.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <vector>

#include "ds41_v41.h"
#include "runtime/tp_plan.h"

namespace {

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

/* n tokens at pos0; returns the number of mismatched mask or score entries. */
std::size_t Case(uint32_t pos0, uint32_t n, uint32_t ratio, uint32_t block,
                 uint32_t topk, std::mt19937& rng) {
  const uint32_t max_len = (pos0 + n) / ratio;
  const uint64_t stride = max_len + 16;
  const uint64_t block_stride = max_len / block + 2;
  std::normal_distribution<float> normal;
  std::vector<float> score((std::size_t)n * stride);
  for (auto& v : score)
    v = normal(rng);

  float* d_score = Device(score);
  uint32_t* d_mask = nullptr;
  float* d_blocks = nullptr;
  uint32_t* d_select = nullptr;
  const uint64_t mask_words = (block_stride + 31) / 32;
  const std::size_t mask_bytes = (std::size_t)n * mask_words * sizeof(uint32_t);
  (void)hipMalloc(&d_mask, mask_bytes);
  (void)hipMalloc(&d_blocks, (std::size_t)n * block_stride * sizeof(float));
  (void)hipMalloc(&d_select, (std::size_t)n * topk * sizeof(uint32_t));
  (void)hipMemset(d_mask, 0xff, mask_bytes);
  if (!d_score || !d_mask || !d_blocks || !d_select ||
      ds41_v41_candidate_mask(d_score, stride, d_mask, mask_words, d_blocks,
                              block_stride, d_select, pos0, n, ratio, block,
                              topk) ||
      ds41_v41_apply_mask(d_score, stride, d_mask, mask_words, pos0, n, ratio,
                          block) ||
      hipDeviceSynchronize() != hipSuccess) {
    std::fprintf(stderr, "launch failed\n");
    return SIZE_MAX;
  }
  std::vector<uint32_t> mask((std::size_t)n * mask_words);
  std::vector<float> masked(score.size());
  (void)hipMemcpy(mask.data(), d_mask, mask_bytes, hipMemcpyDeviceToHost);
  (void)hipMemcpy(masked.data(), d_score, masked.size() * sizeof(float),
                  hipMemcpyDeviceToHost);
  (void)hipFree(d_score);
  (void)hipFree(d_mask);
  (void)hipFree(d_blocks);
  (void)hipFree(d_select);

  std::size_t bad = 0;
  uint32_t dropped = 0;
  for (uint32_t t = 0; t < n; t++) {
    const uint32_t len = (pos0 + t + 1) / ratio;
    const uint32_t nb = (len + block - 1) / block;
    const float* s = score.data() + t * stride;
    std::vector<float> best(nb, -INFINITY);
    for (uint32_t j = 0; j < len; j++)
      best[j / block] = std::max(best[j / block], s[j]);
    if (nb)
      best[nb - 1] = INFINITY;
    std::vector<uint32_t> order(nb);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(),
              [&](uint32_t a, uint32_t b) { return best[a] > best[b]; });
    std::vector<uint8_t> keep(nb, 0);
    for (uint32_t i = 0; i < std::min(topk, nb); i++)
      keep[order[i]] = 1;
    for (uint32_t b = 0; b < nb; b++)
      bad += ((mask[(std::size_t)t * mask_words + b / 32] >> (b % 32)) & 1u) !=
             keep[b];
    for (uint32_t j = 0; j < len; j++) {
      const uint8_t want = keep[j / block];
      dropped += !want;
      const float want_score = want ? s[j] : -INFINITY;
      bad += masked[(std::size_t)t * stride + j] != want_score;
    }
  }
  std::printf(
      "pos0 %6u n %4u ratio %u block %u topk %4u: %u rows dropped, "
      "%zu mismatches\n",
      pos0, n, ratio, block, topk, dropped, bad);
  return bad;
}

/* ds41_v41_topk alone, with keys drawn from `levels` values so the threshold
 * is tied: keys above it in index order, then the first tied keys. */
std::size_t Topk(uint32_t pos0, uint32_t n, uint32_t k, uint32_t levels,
                 std::mt19937& rng) {
  const uint32_t max_len = pos0 + n;
  const uint64_t stride = max_len + 16;
  std::uniform_int_distribution<uint32_t> level(0, levels - 1);
  std::vector<float> score((std::size_t)n * stride);
  for (auto& v : score)
    v = (float)level(rng) * 0.25f - 1.0f;
  float* d_score = Device(score);
  uint32_t* d_out = nullptr;
  (void)hipMalloc(&d_out, (std::size_t)n * k * sizeof(uint32_t));
  if (!d_score || !d_out ||
      ds41_v41_topk(d_score, stride, d_out, k, pos0, n, 1, 1) ||
      hipDeviceSynchronize() != hipSuccess) {
    std::fprintf(stderr, "topk launch failed\n");
    return SIZE_MAX;
  }
  std::vector<uint32_t> out((std::size_t)n * k);
  (void)hipMemcpy(out.data(), d_out, out.size() * sizeof(uint32_t),
                  hipMemcpyDeviceToHost);
  (void)hipFree(d_score);
  (void)hipFree(d_out);
  std::size_t bad = 0;
  for (uint32_t t = 0; t < n; t++) {
    const uint32_t len = pos0 + t + 1;
    const uint32_t kk = std::min(k, len);
    const float* s = score.data() + t * stride;
    std::vector<float> sorted(s, s + len);
    std::nth_element(sorted.begin(), sorted.begin() + (kk - 1), sorted.end(),
                     std::greater<float>());
    const float thr = sorted[kk - 1];
    std::vector<uint32_t> want;
    for (uint32_t j = 0; j < len; j++)
      if (s[j] > thr)
        want.push_back(j);
    for (uint32_t j = 0; j < len && want.size() < kk; j++)
      if (s[j] == thr)
        want.push_back(j);
    std::vector<uint32_t> got(out.begin() + (std::size_t)t * k,
                              out.begin() + (std::size_t)t * k + kk);
    std::vector<uint32_t> want_sorted = want;
    std::sort(want_sorted.begin(), want_sorted.end());
    std::sort(got.begin(), got.end());
    bad += got != want_sorted;
  }
  std::printf("topk pos0 %6u n %3u k %4u levels %u: %zu mismatched tokens\n",
              pos0, n, k, levels, bad);
  return bad;
}

/* ds41_v41_topk_few against ds41_v41_topk, order included. `levels` distinct
 * scores (0: normal ones) tie the k-th; `floor` of 8 scores are -INFINITY.
 * With `kept` candidate blocks, every other row is -INFINITY and the newest,
 * maybe partial, block is among them. Guards show a write past the output. */
std::size_t TopkFew(uint32_t len, uint32_t n, uint32_t ratio, uint32_t k,
                    uint32_t levels, uint32_t floor, uint32_t kept,
                    std::mt19937& rng) {
  constexpr uint32_t block = 8, unset = 0xabababab;
  const uint32_t pos0 = len * ratio - 1;  // the first token sees len rows
  const uint32_t most = (pos0 + n) / ratio;
  const uint64_t stride = most + 16, room = 2ull * 16 * k;
  std::normal_distribution<float> normal;
  std::vector<float> score(n * stride, INFINITY);  // unseen rows must not win
  std::vector<uint32_t> blocks((size_t)n * kept);
  for (uint32_t t = 0; t < n; ++t) {
    float* row = &score[t * stride];
    const uint32_t rows = (pos0 + t + 1) / ratio;
    for (uint32_t j = 0; j < rows; ++j)
      row[j] = rng() % 8 < floor ? -INFINITY
               : levels          ? (float)(rng() % levels) * 0.25f - 1.0f
                                 : normal(rng);
    if (!kept)
      continue;
    const uint32_t count = (rows + block - 1) / block;
    std::vector<uint32_t> order(count - 1);
    std::iota(order.begin(), order.end(), 0u);
    std::shuffle(order.begin(), order.end(), rng);
    order.resize(kept - 1);
    order.push_back(count - 1);
    std::sort(order.begin(), order.end());
    std::copy(order.begin(), order.end(), &blocks[(size_t)t * kept]);
    std::vector<uint8_t> keep(count, 0);
    for (const uint32_t b : order)
      keep[b] = 1;
    for (uint32_t j = 0; j < rows; ++j)
      if (!keep[j / block])
        row[j] = -INFINITY;
  }
  float* const d_score = Device(score);
  uint32_t* const d_blocks = Device(blocks);
  // Leftovers that would win, should the pick read what it did not write.
  float* const scratch = Device(std::vector<float>(n * room, INFINITY));
  std::vector<uint32_t> got[2];
  bool ok = d_score && d_blocks && scratch;
  for (int few = 0; ok && few < 2; ++few) {
    got[few].assign((size_t)n * k + k, unset);
    uint32_t* const out = Device(got[few]);
    ok = out &&
         (few ? ds41_v41_topk_few(d_score, stride, kept ? d_blocks : nullptr,
                                  kept, scratch, room, out, k, pos0, n, ratio)
              : ds41_v41_topk(d_score, stride, out, k, pos0, n, ratio, 1)) ==
             0 &&
         hipDeviceSynchronize() == hipSuccess &&
         hipMemcpy(got[few].data(), out, got[few].size() * sizeof(uint32_t),
                   hipMemcpyDeviceToHost) == hipSuccess;
    (void)hipFree(out);
  }
  (void)hipFree(d_score);
  (void)hipFree(d_blocks);
  (void)hipFree(scratch);
  size_t bad = 0;
  for (size_t i = 0; ok && i < got[0].size(); ++i)
    bad += got[0][i] != got[1][i];
  if (!ok || bad)
    std::printf(
        "few picks len %u n %u ratio %u k %u levels %u floor %u kept "
        "%u: %zu differ\n",
        len, n, ratio, k, levels, floor, kept, bad);
  return ok ? bad : 1;
}

/* Compact scoring against both the original dense/masked kernel and an
 * independent FP64 dot over the packed E2M1 bytes. Allocations end at the
 * actual row boundary; different query rows have different candidate masks. */
std::size_t CandidateScores(uint32_t pos0, uint32_t n, uint32_t kept,
                            bool bench, std::mt19937& rng) {
  constexpr uint32_t heads = 32, dim = 128, block = 8;
  const uint32_t len = pos0 + n, words = ((len + block - 1) / block + 31) / 32;
  std::vector<float> q((size_t)n * heads * dim), w((size_t)n * heads);
  std::normal_distribution<float> normal;
  for (auto* values : {&q, &w})
    for (auto& v : *values)
      v = normal(rng);
  // Tied scores exercise absolute-position ordering after compaction.
  if (!bench && n >= 3)
    std::fill_n(q.begin(), heads * dim, 0.0f);
  std::vector<uint8_t> codes((size_t)len * dim / 2),
      scales((size_t)len * dim / 32, 127);
  for (auto& c : codes)
    c = (uint8_t)rng();
  for (auto& scale : scales)
    scale = (uint8_t)(120 + rng() % (bench ? 5 : 12));
  std::vector<uint32_t> mask((size_t)n * words, 0);
  for (uint32_t t = 0; t < n; ++t) {
    const uint32_t blocks = (pos0 + t + block) / block;
    std::vector<uint32_t> order(blocks - 1);
    std::iota(order.begin(), order.end(), 0u);
    std::shuffle(order.begin(), order.end(), rng);
    order.insert(order.begin(), blocks - 1);  // newest partial block is pinned
    for (uint32_t i = 0; i < std::min(kept, blocks); ++i)
      mask[(size_t)t * words + order[i] / 32] |= 1u << (order[i] % 32);
  }
  float *dq = Device(q), *dw = Device(w);
  uint8_t *dc = Device(codes), *ds = Device(scales);
  uint32_t* dm = Device(mask);
  if (bench) {  // the model's queries are rounded; others take the slow path
    (void)ds41_v41_fp4_fake_quant(dq, n * heads * dim, 32, 0);
    (void)hipMemcpy(q.data(), dq, q.size() * sizeof(float),
                    hipMemcpyDeviceToHost);
  }
  float *dense = nullptr, *compact = nullptr;
  uint32_t *scratch = nullptr, *ids = nullptr;
  (void)hipMalloc(&dense, (size_t)n * len * sizeof(float));
  (void)hipMalloc(&compact, (size_t)n * len * sizeof(float));
  (void)hipMalloc(&scratch, (size_t)n * kept * sizeof(uint32_t));
  const uint32_t k = std::min(512u, pos0 + 1);
  (void)hipMalloc(&ids, (size_t)2 * n * k * sizeof(uint32_t));
  const auto run = [&](bool candidate) -> int {
    if (candidate)
      return ds41_v41_indexer_score_candidates(dq, {dc, ds}, dw, 0.0625f,
                                               compact, len, dm, words, scratch,
                                               kept, pos0, n, 1);
    return ds41_v41_indexer_score(dq, {dc, ds}, dw, 0.0625f, dense, len, pos0,
                                  n, 1, heads, dim) ||
           ds41_v41_apply_mask(dense, len, dm, words, pos0, n, 1, block);
  };
  if (!dq || !dw || !dc || !ds || !dm || !dense || !compact || !scratch ||
      !ids || run(false) || run(true) ||
      ds41_v41_topk(dense, len, ids, k, pos0, n, 1, 1) ||
      ds41_v41_topk(compact, len, ids + (size_t)n * k, k, pos0, n, 1, 1) ||
      hipDeviceSynchronize() != hipSuccess) {
    std::fprintf(stderr, "candidate score launch failed\n");
    return SIZE_MAX;
  }
  std::vector<float> a((size_t)n * len), b(a.size());
  std::vector<uint32_t> selected((size_t)2 * n * k);
  (void)hipMemcpy(a.data(), dense, a.size() * sizeof(float),
                  hipMemcpyDeviceToHost);
  (void)hipMemcpy(b.data(), compact, b.size() * sizeof(float),
                  hipMemcpyDeviceToHost);
  (void)hipMemcpy(selected.data(), ids, selected.size() * sizeof(uint32_t),
                  hipMemcpyDeviceToHost);
  std::size_t bad = 0;
  double error = 0, reference = 0;
  constexpr double table[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
  for (uint32_t t = 0; t < n; ++t)
    for (uint32_t j = 0; j <= pos0 + t; ++j) {
      const size_t at = (size_t)t * len + j;
      bad += std::memcmp(&a[at], &b[at], sizeof(float)) != 0;
      if (!((mask[(size_t)t * words + j / block / 32] >> (j / block % 32)) &
            1u)) {
        bad += b[at] != -INFINITY;
        continue;
      }
      double want = 0;
      for (uint32_t h = 0; h < heads; ++h) {
        double dot = 0;
        for (uint32_t d = 0; d < dim; ++d) {
          const size_t index = (size_t)j * dim + d;
          const uint32_t code = (codes[index / 2] >> (4 * (index % 2))) & 15;
          const double scale = std::ldexp(1.0, (int)scales[index / 32] - 127);
          dot += q[((size_t)t * heads + h) * dim + d] * scale *
                 ((code & 8) ? -table[code & 7] : table[code & 7]);
        }
        want += std::max(dot, 0.0) * w[(size_t)t * heads + h] * 0.0625;
      }
      error += (b[at] - want) * (b[at] - want);
      reference += want * want;
      bad += !std::isfinite(b[at]);
    }
  bad += std::memcmp(selected.data(), selected.data() + (size_t)n * k,
                     (size_t)n * k * sizeof(uint32_t)) != 0;
  const double relative = std::sqrt(error / std::max(reference, 1e-30));
  bad += relative > 1e-5;
  std::printf(
      "candidate scores pos0=%u n=%u kept=%u: %zu mismatches, FP64 relative "
      "%.2e\n",
      pos0, n, kept, bad, relative);
  if (bench && bad == 0) {
    hipEvent_t start, stop;
    (void)hipEventCreate(&start);
    (void)hipEventCreate(&stop);
    for (int repeat = 0; repeat < 3; ++repeat)
      for (const bool candidate : {false, true}) {
        for (int warm = 0; warm < 3; ++warm)
          bad += run(candidate) != 0;
        (void)hipEventRecord(start);
        for (int i = 0; i < 20; ++i)
          bad += run(candidate) != 0;
        (void)hipEventRecord(stop);
        (void)hipEventSynchronize(stop);
        float ms = 0;
        (void)hipEventElapsedTime(&ms, start, stop);
        std::printf(
            "candidate scores bench pos0=%u n=%u repeat=%d %s %.4f ms\n", pos0,
            n, repeat, candidate ? "compact" : "dense", ms / 20);
      }
    (void)hipEventDestroy(start);
    (void)hipEventDestroy(stop);
  }
  for (void* p :
       {static_cast<void*>(dq), static_cast<void*>(dw), static_cast<void*>(dc),
        static_cast<void*>(ds), static_cast<void*>(dm),
        static_cast<void*>(dense), static_cast<void*>(compact),
        static_cast<void*>(scratch), static_cast<void*>(ids)})
    (void)hipFree(p);
  return bad;
}

/* The scores of a few tokens against the kernels' written order on the host:
 * a head's dot takes four products at a time, eight heads are weighted into a
 * group, and the groups are added 0, 3, 2, 1. `span` spreads the block scales
 * over 2^span, up to widths where fp32 sums depend on that order; `split`
 * scores the keys in pieces short enough for the small kernel. */
std::size_t FewScores(uint32_t keys, uint32_t n, uint32_t span, bool split,
                      bool compact, std::mt19937& rng) {
  constexpr uint32_t heads = 32, dim = 128, block = 8;
  constexpr float table[8] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
  constexpr float scale = 0.0625f;
  const uint32_t pos = keys - n;  // the last token sees every key
  const auto value = [&](uint32_t code, uint32_t exponent) {
    const float v = std::ldexp(table[code & 7], (int)exponent - 127);
    return (code & 8) ? -v : v;
  };
  const auto exponent = [&] { return 127 - span / 2 + rng() % (span + 1); };
  std::vector<float> q((size_t)n * heads * dim), w((size_t)n * heads);
  for (size_t i = 0; i < q.size(); i += 32) {
    const uint32_t e = exponent();
    const bool zero = rng() % 64 == 0;
    for (size_t d = 0; d < 32; ++d)
      q[i + d] = zero ? 0.0f : value(rng() % 16, e);
    if (!zero)  // a rounded block holds 3, 4 or 6 times its scale
      q[i + rng() % 32] = value(5 + rng() % 3, e);
  }
  std::normal_distribution<float> normal;
  for (auto& v : w)
    v = normal(rng);
  std::vector<uint8_t> codes((size_t)keys * dim / 2), scales(keys * dim / 32);
  for (auto& c : codes)
    c = (uint8_t)rng();
  for (size_t b = 0; b < scales.size(); ++b) {
    scales[b] = (uint8_t)exponent();
    if (rng() % 64 == 0) {
      std::fill_n(codes.begin() + b * 16, 16, (uint8_t)0x80);
      scales[b] = 1;
    }
  }
  for (uint32_t j = 1; j < keys; j += 5)  // equal keys tie
    std::copy_n(codes.begin(), dim / 2, codes.begin() + (size_t)j * dim / 2);
  const uint32_t words = ((keys + block - 1) / block + 31) / 32;
  const std::vector<uint32_t> mask((size_t)n * words, ~0u);
  float *dq = Device(q), *dw = Device(w);
  const ds41_fp4_rows rows{Device(codes), Device(scales)};
  uint32_t* const dm = Device(mask);
  uint32_t* const select =
      Device(std::vector<uint32_t>((size_t)n * (keys / block + 1)));
  float* const score = Device(std::vector<float>((size_t)n * keys, 7.0f));
  bool ok = dq && dw && rows.codes && rows.scales && dm && select && score;
  if (ok && compact) {
    ok = ds41_v41_indexer_score_candidates(dq, rows, dw, scale, score, keys, dm,
                                           words, select, keys / block + 1, pos,
                                           n, 1) == 0;
  } else if (ok && split) {
    for (uint32_t t = 0; ok && t < n; ++t)
      for (uint32_t at = 0; ok && at < pos + t + 1; at += 4000)
        ok = ds41_v41_indexer_score(dq + (size_t)t * heads * dim,
                                    {rows.codes + (size_t)at * dim / 2,
                                     rows.scales + (size_t)at * dim / 32},
                                    dw + (size_t)t * heads, scale,
                                    score + (size_t)t * keys + at, keys,
                                    std::min(4000u, pos + t + 1 - at) - 1, 1, 1,
                                    heads, dim) == 0;
  } else if (ok) {
    ok = ds41_v41_indexer_score(dq, rows, dw, scale, score, keys, pos, n, 1,
                                heads, dim) == 0;
  }
  std::vector<float> got((size_t)n * keys);
  ok = ok && hipDeviceSynchronize() == hipSuccess &&
       hipMemcpy(got.data(), score, got.size() * sizeof(float),
                 hipMemcpyDeviceToHost) == hipSuccess;
  size_t bad = 0, checked = 0;
  std::vector<float> k(dim);
  // Every 7th key, and the last partial tile.
  for (uint32_t j = 0; ok && j < keys; j += j + 40 < keys ? 7 : 1) {
    for (uint32_t d = 0; d < dim; ++d)
      k[d] = value(codes[((size_t)j * dim + d) / 2] >> (4 * (d % 2)) & 15,
                   scales[((size_t)j * dim + d) / 32]);
    for (uint32_t t = 0; t < n; ++t) {
      float want = 7.0f;
      if (j <= pos + t) {
        float part[4];
        for (uint32_t g = 0; g < 4; ++g)
          for (uint32_t e = 0; e < 8; ++e) {
            const size_t h = (size_t)t * heads + g * 8 + e;
            const float* v = &q[h * dim];
            volatile float dot = 0.0f;
            for (uint32_t d = 0; d < dim; d += 4)
              for (uint32_t i = d; i < d + 4; ++i)
                dot = std::fma(v[i], k[i], dot);
            const volatile float weight = w[h] * scale;
            part[g] =
                e == 0 ? std::fmax((float)dot, 0.0f) * weight
                       : std::fma(std::fmax((float)dot, 0.0f), weight, part[g]);
          }
        volatile float sum = part[0] + part[3];
        sum = sum + part[2];
        want = sum + part[1];
      }
      ++checked;
      bad += std::memcmp(&want, &got[(size_t)t * keys + j], sizeof(want)) != 0;
    }
  }
  for (const void* p :
       {(const void*)dq, (const void*)dw, (const void*)rows.codes,
        (const void*)rows.scales, (const void*)dm, (const void*)select,
        (const void*)score})
    (void)hipFree(const_cast<void*>(p));
  std::printf("few scores keys %6u n %u span %2u%s%s: %zu of %zu differ\n",
              keys, n, span, split ? " small" : "", compact ? " compact" : "",
              bad, checked);
  return ok ? bad : SIZE_MAX;
}

/* The query rounding, scores, mask and top-k of `n` decoded tokens, and the
 * scores of the `kept` best blocks, as ordinary launches and as the chain on a
 * ticket: every output bit for bit. */
std::size_t Chain(uint32_t pos, uint32_t n, uint32_t ratio, bool masked,
                  uint32_t kept, std::mt19937& rng) {
  constexpr uint32_t heads = 32, dim = 128, rope = 64, k = 512, block = 8;
  const uint32_t len = (pos + n) / ratio;
  const uint32_t blocks = (len + block - 1) / block, words = (blocks + 31) / 32;
  std::normal_distribution<float> normal;
  std::vector<float> q(n * heads * dim), w(n * heads), freq(rope / 2);
  for (auto* values : {&q, &w})
    for (auto& v : *values)
      v = normal(rng);
  for (uint32_t i = 0; i < rope / 2; ++i)
    freq[i] = std::pow(10000.0f, -2.0f * static_cast<float>(i) / rope);
  std::vector<uint8_t> codes((size_t)len * dim / 2), scales(len * dim / 32);
  for (auto& c : codes)
    c = (uint8_t)rng();
  for (auto& scale : scales)
    scale = (uint8_t)(120 + rng() % 12);
  std::vector<uint32_t> mask(n * words);
  for (auto& bits : mask)
    bits = rng() | rng();
  float *dw = Device(w), *df = Device(freq);
  const ds41_fp4_rows keys{Device(codes), Device(scales)};
  uint32_t* const dm = Device(mask);
  ds41_v41_ticket ticket{Device(std::vector<uint32_t>{0}), 0};
  struct Outputs {
    std::vector<float> q, score, best;
    std::vector<uint32_t> ids, mask;
  } got[2];
  bool ok = dw && df && keys.codes && keys.scales && dm && ticket.done;
  for (int chained = 0; ok && chained < 2; ++chained) {
    ds41_v41_ticket* const on = chained ? &ticket : nullptr;
    const std::vector<float> unset(n * len, 7.0f);
    float *dq = Device(q), *score = Device(unset), *best = Device(unset);
    float* const block_score = Device(std::vector<float>(n * blocks));
    uint32_t* const ids = Device(std::vector<uint32_t>(n * k));
    uint32_t* const keep = Device(std::vector<uint32_t>(n * words));
    uint32_t* const select = Device(std::vector<uint32_t>(n * kept));
    ok = dq && score && best && block_score && ids && keep && select &&
         (chained
              ? ds41_v41_rope_fp4(dq, n * heads, dim, rope, df, pos, heads,
                                  nullptr, on) == 0
              : ds41_v41_rope_tail(dq, n * heads, dim, rope, df, pos, heads, 1,
                                   0) == 0 &&
                    ds41_v41_fp4_fake_quant(dq, n * heads * dim, 32, 0) == 0) &&
         ds41_v41_indexer_score(dq, keys, dw, 0.125f, score, len, pos, n, ratio,
                                heads, dim, on) == 0 &&
         ds41_v41_candidate_mask(score, len, keep, words, block_score, blocks,
                                 select, pos, n, ratio, block, kept, on) == 0 &&
         ds41_v41_indexer_score_candidates(dq, keys, dw, 0.125f, best, len,
                                           keep, words, select, kept, pos, n,
                                           ratio, on) == 0 &&
         (!masked || ds41_v41_apply_mask(score, len, dm, words, pos, n, ratio,
                                         block, on) == 0) &&
         ds41_v41_topk(score, len, ids, k, pos, n, ratio, 1, on) == 0 &&
         hipDeviceSynchronize() == hipSuccess;
    const auto read = [&](auto& to, const auto* from, std::size_t count) {
      to.resize(count);
      ok = ok && hipMemcpy(to.data(), from, count * sizeof(to[0]),
                           hipMemcpyDeviceToHost) == hipSuccess;
    };
    if (ok) {
      read(got[chained].q, dq, q.size());
      read(got[chained].score, score, unset.size());
      read(got[chained].best, best, unset.size());
      read(got[chained].ids, ids, n * k);
      read(got[chained].mask, keep, n * words);
    }
    for (void* p : {static_cast<void*>(dq), static_cast<void*>(score),
                    static_cast<void*>(best), static_cast<void*>(block_score),
                    static_cast<void*>(ids), static_cast<void*>(keep),
                    static_cast<void*>(select)})
      (void)hipFree(p);
  }
  uint32_t counted = 0;
  if (ok)
    (void)hipMemcpy(&counted, ticket.done, sizeof(counted),
                    hipMemcpyDeviceToHost);
  for (const void* p :
       {static_cast<const void*>(dw), (const void*)df, (const void*)keys.codes,
        (const void*)keys.scales, (const void*)dm, (const void*)ticket.done})
    (void)hipFree(const_cast<void*>(p));
  const auto same = [](const auto& a, const auto& b) {
    return a.size() == b.size() &&
           std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0;
  };
  ok = ok && same(got[0].q, got[1].q) && !same(got[0].q, q) &&
       same(got[0].score, got[1].score) && same(got[0].best, got[1].best) &&
       same(got[0].ids, got[1].ids) && same(got[0].mask, got[1].mask) &&
       counted == ticket.count;
  std::printf("chain pos %6u n %u ratio %u, %u of %u blocks%s: %s\n", pos, n,
              ratio, std::min(kept, blocks), blocks, masked ? ", masked" : "",
              ok ? "same bits" : "MISMATCH");
  return ok ? 0 : 1;
}

/* The last `few` of n tokens, scored as rows of a longer batch (`wide`): the
 * bits that they have in one group of all n, dense and masked. The kernels for
 * a few rows must differ somewhere, or this shows nothing. A ticket takes a
 * few rows and no more. */
std::size_t WideScores(uint32_t pos, uint32_t n, uint32_t few,
                       std::mt19937& rng) {
  constexpr uint32_t heads = 32, dim = 128, block = 8;
  const uint32_t len = pos + n, words = ((len + 7) / block + 31) / 32;
  std::normal_distribution<float> normal;
  std::vector<float> q(n * heads * dim), w(n * heads);
  for (auto* values : {&q, &w})
    for (auto& v : *values)
      v = normal(rng);
  std::vector<uint8_t> codes((size_t)len * dim / 2), scales(len * dim / 32);
  for (auto& c : codes)
    c = (uint8_t)rng();
  for (auto& scale : scales)
    scale = (uint8_t)(120 + rng() % 12);
  std::vector<uint32_t> mask(n * words);
  for (auto& bits : mask)
    bits = rng() | rng();
  float *dq = Device(q), *dw = Device(w);
  const ds41_fp4_rows keys{Device(codes), Device(scales)};
  uint32_t* const dm = Device(mask);
  const std::vector<float> unset((size_t)n * len, 7.0f);
  float* score = Device(unset);
  ds41_v41_ticket ticket{Device(std::vector<uint32_t>{0}), 0};
  bool ok = dq && dw && keys.codes && keys.scales && dm && score && ticket.done;
  const uint32_t t0 = n - few;
  const auto run = [&](bool masked, uint32_t from, bool wide) {
    std::vector<float> got((size_t)few * len);
    const float* const fq = dq + (size_t)from * heads * dim;
    const float* const fw = dw + (size_t)from * heads;
    float* const out = score + (size_t)from * len;
    ok = ok &&
         (masked ? ds41_v41_indexer_score_masked(
                       fq, keys, fw, 0.125f, out, len, dm + from * words, words,
                       pos + from, n - from, 1, heads, dim, nullptr, wide)
                 : ds41_v41_indexer_score(fq, keys, fw, 0.125f, out, len,
                                          pos + from, n - from, 1, heads, dim,
                                          nullptr, wide)) == 0 &&
         hipDeviceSynchronize() == hipSuccess &&
         hipMemcpy(got.data(), score + (size_t)t0 * len,
                   got.size() * sizeof(float),
                   hipMemcpyDeviceToHost) == hipSuccess;
    return got;
  };
  std::size_t bad = 0;
  for (const bool masked : {false, true}) {
    const auto all = run(masked, 0, false), wide = run(masked, t0, true),
               narrow = run(masked, t0, false);
    std::size_t differ = 0, other = 0, seen = 0;
    double most = 0.0, gap = 0.0;
    for (uint32_t t = 0; ok && t < few; ++t)
      for (uint32_t j = 0; j < pos + t0 + t + 1; ++j) {
        const std::size_t i = (size_t)t * len + j;
        ++seen;
        differ += std::memcmp(&all[i], &wide[i], sizeof(float)) != 0;
        other += std::memcmp(&all[i], &narrow[i], sizeof(float)) != 0;
        if (std::isfinite(all[i]) && std::isfinite(narrow[i])) {
          most = std::max(most, std::fabs((double)narrow[i]));
          gap = std::max(gap, std::fabs((double)all[i] - narrow[i]));
        }
      }
    std::printf(
        "wide scores pos %6u, last %u of %u%s: %zu of %zu differ, "
        "%zu with the kernels for a few rows (by up to %.1e of the largest)\n",
        pos, few, n, masked ? ", masked" : "", differ, seen, other, gap / most);
    bad += differ != 0 || other == 0;
  }
  for (uint32_t rows = 1; ok && rows <= 9; ++rows) {
    const bool takes =
        ds41_v41_indexer_score(dq, keys, dw, 0.125f, score, len, pos, rows, 1,
                               heads, dim, &ticket) == 0;
    bad += takes != ds41_scores_beside(rows, false, 8);
  }
  ok = ok && hipDeviceSynchronize() == hipSuccess;
  for (const void* p : {(const void*)dq, (const void*)dw, (const void*)dm,
                        (const void*)keys.codes, (const void*)keys.scales,
                        (const void*)score, (const void*)ticket.done})
    (void)hipFree(const_cast<void*>(p));
  return ok ? bad : 1;
}

}  // namespace

int main(int argc, char** argv) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::fprintf(stderr, "no HIP device\n");
    return 77;
  }
  std::mt19937 rng(41);
  std::size_t bad = 0;
  if (argc > 1 && !std::strcmp(argv[1], "--score-bench")) {
    for (const uint32_t depth : {32768u, 131072u})
      for (const uint32_t rows : {1u, 4u})
        bad += CandidateScores(depth - 3, rows, 2048, true, rng);
    return bad ? 1 : 0;
  }
  bad += CandidateScores(22, 3, 2, false, rng);
  bad += CandidateScores(16382, 4, 2048, false, rng);
  bad += CandidateScores(32765, 1, 2048, false, rng);
  bad += CandidateScores(32765, 4, 2048, false, rng);
  /* Small shapes: prefill tokens below, at and past the block budget, with
   * partial newest blocks. */
  bad += Case(0, 64, 1, 8, 4, rng);
  bad += Case(100, 37, 2, 8, 3, rng);
  /* Production shape (8-row blocks, 2048 kept) crossing 16,384 rows in one
   * prefill batch, and single decode tokens well past it. */
  bad += Case(16370, 40, 1, 8, 2048, rng);
  bad += Case(18431, 1, 1, 8, 2048, rng);
  bad += Case(40000, 3, 1, 8, 2048, rng);
  /* The indexer's top-512 over tied and untied scores, below and above k. */
  bad += Topk(0, 600, 512, 7, rng);
  bad += Topk(2047, 2, 512, 5, rng);
  bad += Topk(70000, 2, 512, 1000000, rng);
  /* The pick for a few tokens: around its first length and whole chunks of
   * 32,768 keys, with a last chunk shorter than k, untied, tied and nearly all
   * -INFINITY rows, then with candidate blocks, down to too few of them. */
  std::size_t picks = 0;
  for (const uint32_t len : {65535u, 65536u, 65537u, 98304u, 98600u, 200003u})
    for (const uint32_t levels : {0u, 1u, 3u, 1000u})
      for (const uint32_t n : {1u, 4u})
        picks += TopkFew(len, n, 1, 512, levels, levels == 3 ? 7 : 0, 0, rng);
  for (const uint32_t len : {16896u, 16901u, 70003u, 200006u})
    for (const uint32_t levels : {0u, 1u, 3u, 1000u})
      for (const uint32_t floor : {0u, 7u, 8u})
        picks += TopkFew(len, 1 + rng() % 4, 1, 512, levels, floor, 2048, rng);
  picks += TopkFew(70001, 4, 2, 512, 5, 0, 0, rng);
  picks += TopkFew(70001, 4, 2, 512, 5, 0, 64, rng);
  picks += TopkFew(70001, 3, 1, 1, 0, 0, 0, rng);
  picks += TopkFew(70001, 3, 1, 77, 9, 0, 100, rng);
  std::printf("few picks: %zu differ\n", picks);
  bad += picks;
  /* Scale spreads where the dots are exact, where some are, and none. */
  for (const uint32_t span : {0u, 3u, 6u, 12u, 60u})
    for (const uint32_t n : {1u, 2u, 3u, 4u}) {
      bad += FewScores(4096 + 1000 * n + n, n, span, false, false, rng);
      bad += FewScores(4096 + 1000 * n + n, n, span, true, false, rng);
      bad += FewScores(4096 + 1000 * n + n, n, span, false, true, rng);
    }
  for (const uint32_t n : {1u, 2u, 3u, 4u}) {
    bad += Chain(40, n, 1, false, 4, rng);
    bad += Chain(3000, n, 1, true, 2048, rng);
    bad += Chain(20000, n, 1, true, 2048, rng);
    bad += Chain(12001, n, 2, false, 300, rng);
  }
  /* Few keys, enough for the tile kernels, and past the kept blocks. */
  for (const uint32_t few : {1u, 2u, 3u, 4u}) {
    bad += WideScores(700, 40, few, rng);
    bad += WideScores(6000, 16 + few, few, rng);
    bad += WideScores(20000, 33, few, rng);
  }
  std::printf("%s\n", bad ? "FAIL" : "PASS");
  return bad ? 1 : 0;
}
