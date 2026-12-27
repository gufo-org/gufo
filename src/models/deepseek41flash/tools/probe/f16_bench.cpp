/* Routed-expert FP16 matrix-core timing at the model's shapes: 384 experts of
 * one weight type (gate/up 2304 x 5120, down 5120 x 2304), 2048 tokens with
 * six slots each. The expert row counts come
 * from a "COUNTS <tokens> <count per expert>..." line (as recorded from a
 * prefill), or are drawn at random. Weights are random blocks, larger than
 * the caches, so the reads stay DRAM-cold.
 *
 * Gate/up types: IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, MXFP4, and
 * the same MXFP4 weights packed (139, DS41_V41_MXFP4_ROWS). The output is
 * checked against the FP32-activation expert GEMV on the first slots. --tokens
 * sets the batch (2048 by default). --down-type gives the down projection its
 * own type, as the Unsloth Dynamic builds do (also IQ3_S 21 and Q2_K 10).
 *
 *   ds41_f16_bench [--type 19|29|16|17|22|18|39|139] [--counts FILE] [--line N]
 *                  [--reps N] [--tokens N] [--down-type 18|10|...]
 *                  [--tile-slots 64|128]
 *   ds41_f16_bench --type 13|14|8 --dense M,K[,GROUPS] [--tokens N] [--reps N]
 *                  [--x-half 1]
 *
 * --x-half 1 gives the FP16 kernel FP16 activations (as most model calls
 * do) instead of FP32 ones.
 */
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "ds41_v41.h"

namespace {

constexpr int kExperts = 384, kUsed = 6, kFf = 2304, kDim = 5120;

int BlockBytes(int type) {
  switch (type) {
    case 19:
      return 50;
    case 29:
      return 56;
    case 16:
      return 66;
    case 17:
      return 74;
    case 22:
      return 82;
    case 18:
      return 98;
    case 21:
      return 110;
    case 39:
    case DS41_V41_MXFP4_ROWS:
      return 136;  // in the file
    case 10:
      return 84;
    default:
      return 0;
  }
}

/* Random weight blocks with small finite f16 scales: a 64 MiB random pattern
 * repeated over the allocation. */
void* RandomWeights(int type, std::size_t bytes, std::mt19937& rng) {
  const int block = BlockBytes(type);
  if (block == 0)
    return nullptr;
  std::vector<uint8_t> pattern((64u << 20) / block * block);
  for (auto& b : pattern)
    b = static_cast<uint8_t>(rng());
  for (std::size_t at = 0; at < pattern.size(); at += block) {
    const uint16_t d = 0x2000 | (rng() & 0x03ff);  // ~2^-7
    if (type == 29) {
      for (int i = 0; i < 4; ++i) {
        uint16_t word;
        std::memcpy(&word, &pattern[at + 48 + 2 * i], 2);
        word = static_cast<uint16_t>((word & 0x0fff) | ((d >> (4 * i)) & 0xf)
                                                           << 12);
        std::memcpy(&pattern[at + 48 + 2 * i], &word, 2);
      }
    } else if (type == 10) {
      std::memcpy(&pattern[at + 80], &d, 2);  // Q2_K d and dmin
      std::memcpy(&pattern[at + 82], &d, 2);
    } else if (type == 39) {
      for (int i = 0; i < 8; ++i)  // the eight blocks' exponents: 2^-10 .. 2^-3
        pattern[at + 17 * i] = static_cast<uint8_t>(118 + (rng() & 7));
    } else {
      std::memcpy(&pattern[at], &d, 2);
    }
  }
  void* p = nullptr;
  if (hipMalloc(&p, bytes) != hipSuccess)
    return nullptr;
  for (std::size_t at = 0; at < bytes; at += pattern.size())
    (void)hipMemcpy(static_cast<char*>(p) + at, pattern.data(),
                    std::min(pattern.size(), bytes - at),
                    hipMemcpyHostToDevice);
  return p;
}

std::size_t ExpertBytes(int type, std::size_t m, std::size_t k) {
  return type == DS41_V41_MXFP4_ROWS ? m * DS41_V41_MXFP4_ROW_BYTES(k)
                                     : m * k / 256 * BlockBytes(type);
}

/* Every expert's [m, k] matrix. */
void* RandomExperts(int type, std::size_t m, std::size_t k, std::mt19937& rng) {
  if (type != DS41_V41_MXFP4_ROWS)
    return RandomWeights(type, ExpertBytes(type, m, k) * kExperts, rng);
  void* const file = RandomWeights(39, ExpertBytes(39, m, k) * kExperts, rng);
  void* packed = nullptr;
  uint32_t* misfits = nullptr;
  const bool ok =
      file && !hipMalloc(&packed, ExpertBytes(type, m, k) * kExperts) &&
      !hipMalloc(&misfits, sizeof(*misfits)) &&
      !ds41_v41_pack_mxfp4(file, packed, m * kExperts, static_cast<uint32_t>(k),
                           misfits, nullptr) &&
      !hipDeviceSynchronize();
  (void)hipFree(misfits);
  (void)hipFree(file);
  return ok ? packed : nullptr;
}

std::vector<unsigned int> Counts(const char* path, int line, int tokens,
                                 std::mt19937& rng) {
  std::vector<unsigned int> counts(kExperts, 0u);
  if (path) {
    std::ifstream in(path);
    std::string text;
    for (int i = 0; i <= line && std::getline(in, text); ++i) {
    }
    std::istringstream fields(text);
    std::string tag;
    int n = 0;
    fields >> tag >> n;
    for (auto& c : counts)
      fields >> c;
    uint64_t total = 0;
    for (const auto c : counts)
      total += c;
    if (fields && tag == "COUNTS" && n == tokens &&
        total == static_cast<uint64_t>(tokens) * kUsed)
      return counts;
    std::fprintf(stderr, "bad counts line %d in %s\n", line, path);
    std::exit(1);
  }
  std::uniform_int_distribution<int> pick(0, kExperts - 1);
  for (int i = 0; i < tokens * kUsed; ++i)
    counts[pick(rng)]++;
  return counts;
}

/* Dense projection of `kTokens` tokens (2048 by default), MMQ against the FP16
 * kernel, over `groups` [m, k] matrices with their own input columns (Q5_K,
 * Q6_K or Q8_0). */
int DenseBench(int type, int m, int k, int groups, int reps, int kTokens,
               bool x_half) {
  const int block = type == 13 ? 176 : type == 14 ? 210 : 34;
  const int values = type == 8 ? 32 : 256;
  std::mt19937 rng(7);
  std::vector<uint8_t> w(static_cast<std::size_t>(groups) * m * k / values *
                         block);
  for (std::size_t at = 0; at < w.size(); ++at)
    w[at] = static_cast<uint8_t>(rng());
  for (std::size_t at = 0; at < w.size(); at += block) {
    const uint16_t d = 0x2000 | (rng() & 0x03ff);
    std::memcpy(&w[at + (type == 14 ? 208 : 0)], &d, 2);
    if (type == 13)
      std::memcpy(&w[at + 2], &d, 2);
  }
  std::vector<float> x(static_cast<std::size_t>(kTokens) * groups * k);
  std::normal_distribution<float> normal;
  for (auto& v : x)
    v = normal(rng);
  void *dw = nullptr, *dx = nullptr, *out = nullptr;
  (void)hipMalloc(&dw, w.size());
  (void)hipMalloc(&dx, x.size() * 4);
  (void)hipMalloc(&out, static_cast<std::size_t>(kTokens) * groups * m * 4);
  (void)hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice);
  (void)hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice);
  void* dx16 = nullptr;
  if (x_half)
    (void)(hipMalloc(&dx16, x.size() * 2) ||
           ds41_v41_to_half(static_cast<float*>(dx),
                            static_cast<uint16_t*>(dx16), x.size()));
  hipEvent_t e0, e1;
  (void)hipEventCreate(&e0);
  (void)hipEventCreate(&e1);
  std::vector<float> ms;
  for (int r = 0; r < reps + 1; ++r) {
    (void)hipEventRecord(e0, 0);
    const int rc = ds41_v41_dense_f16(
        type, dw, x_half ? dx16 : dx, static_cast<float*>(out), m, kTokens, k,
        groups, x_half ? DS41_V41_DENSE_X_HALF : 0);
    (void)hipEventRecord(e1, 0);
    (void)hipEventSynchronize(e1);
    if (rc) {
      std::printf("f16: launch failed\n");
      return 1;
    }
    float t = 0.0f;
    (void)hipEventElapsedTime(&t, e0, e1);
    if (r > 0)
      ms.push_back(t);
  }
  std::sort(ms.begin(), ms.end());
  const float t = ms[ms.size() / 2];
  std::printf("dense type %d m %d k %d groups %d f16: %.3f ms (%.1f TOPS)\n",
              type, m, k, groups, t, 2.0 * kTokens * m * k * groups / t / 1e9);
  {
    std::vector<uint8_t> h(static_cast<std::size_t>(kTokens) * groups * m * 4);
    (void)hipMemcpy(h.data(), out, h.size(), hipMemcpyDeviceToHost);
    uint64_t f = 1469598103934665603ull;
    for (uint8_t c : h)
      f = (f ^ c) * 1099511628211ull;
    std::printf("hash dense %016llx\n", (unsigned long long)f);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  int type = 19, line = 0, reps = 5, down_type = 0;
  uint32_t tile_arg = 0;
  int dense_m = 0, dense_k = 0, dense_groups = 1, dense_tokens = 2048;
  bool x_half = false;
  const char* counts_path = nullptr;
  for (int i = 1; i + 1 < argc; i += 2) {
    if (!std::strcmp(argv[i], "--type"))
      type = std::atoi(argv[i + 1]);
    else if (!std::strcmp(argv[i], "--counts"))
      counts_path = argv[i + 1];
    else if (!std::strcmp(argv[i], "--line"))
      line = std::atoi(argv[i + 1]);
    else if (!std::strcmp(argv[i], "--tile-slots"))
      tile_arg = static_cast<uint32_t>(std::atoi(argv[i + 1]));
    else if (!std::strcmp(argv[i], "--reps"))
      reps = std::atoi(argv[i + 1]);
    else if (!std::strcmp(argv[i], "--x-half"))
      x_half = std::atoi(argv[i + 1]) != 0;
    else if (!std::strcmp(argv[i], "--tokens"))
      dense_tokens = std::atoi(argv[i + 1]);
    else if (!std::strcmp(argv[i], "--down-type"))
      down_type = std::atoi(argv[i + 1]);
    else if (!std::strcmp(argv[i], "--dense"))
      std::sscanf(argv[i + 1], "%d,%d,%d", &dense_m, &dense_k, &dense_groups);
  }
  if (dense_m > 0)
    return DenseBench(type, dense_m, dense_k, dense_groups, reps, dense_tokens,
                      x_half);
  if (!down_type)
    down_type = type;
  if (!BlockBytes(type) || !BlockBytes(down_type)) {
    std::fprintf(stderr, "unsupported type %d/%d\n", type, down_type);
    return 1;
  }
  /* With --counts, --tokens N scales the recorded 2048-token line by
   * N / 2048. */
  const int tokens = dense_tokens;
  std::mt19937 rng(41);
  auto counts = Counts(counts_path, line, counts_path ? 2048 : tokens, rng);
  if (counts_path) {
    // Keep a whole number of top-k rows after scaling a recorded histogram.
    // Give the largest fractional remainders the omitted slots.
    std::vector<std::pair<unsigned, int>> remainders;
    unsigned assigned = 0;
    for (int e = 0; e < kExperts; ++e) {
      const unsigned scaled = counts[e] * static_cast<unsigned>(tokens);
      counts[e] = scaled / 2048u;
      assigned += counts[e];
      remainders.emplace_back(scaled % 2048u, e);
    }
    std::sort(remainders.begin(), remainders.end(), std::greater<>());
    for (unsigned i = 0; i < static_cast<unsigned>(tokens * kUsed) - assigned;
         ++i)
      ++counts[remainders[i].second];
  }
  /* Slot ids with exactly these counts, spread over the tokens. */
  std::vector<int32_t> ids;
  for (int e = 0; e < kExperts; ++e)
    ids.insert(ids.end(), counts[e], e);
  std::shuffle(ids.begin(), ids.end(), rng);
  /* A token's experts are distinct, as top-k routing makes them: swap
   * repeats with slots of other tokens until none is left. */
  const auto repeats = [&](std::size_t slot, int32_t e) {
    const std::size_t t = slot / kUsed;
    for (std::size_t s = t * kUsed; s < t * kUsed + kUsed; ++s)
      if (s != slot && ids[s] == e)
        return true;
    return false;
  };
  std::uniform_int_distribution<std::size_t> any(0, ids.size() - 1);
  for (std::size_t s = 0; s < ids.size(); ++s)
    while (repeats(s, ids[s])) {
      const std::size_t o = any(rng);
      if (o / kUsed == s / kUsed || repeats(o, ids[s]) || repeats(s, ids[o]))
        continue;
      std::swap(ids[s], ids[o]);
    }
  const unsigned int most = *std::max_element(counts.begin(), counts.end());

  uint16_t *x16 = nullptr, *mid16 = nullptr;
  (void)hipMalloc(&x16, static_cast<std::size_t>(tokens) * kDim * 2);
  (void)hipMalloc(&mid16, static_cast<std::size_t>(tokens) * kUsed * kFf * 2);
  const std::size_t expert_bytes = ExpertBytes(type, kFf, kDim);
  void* gate = RandomExperts(type, kFf, kDim, rng);
  void* up = RandomExperts(type, kFf, kDim, rng);
  const std::size_t down_bytes = ExpertBytes(down_type, kDim, kFf);
  void* down = RandomExperts(down_type, kDim, kFf, rng);
  std::normal_distribution<float> normal;
  std::vector<float> x(static_cast<std::size_t>(tokens) * kDim),
      w(static_cast<std::size_t>(tokens) * kUsed, 0.25f);
  for (auto& v : x)
    v = normal(rng);
  float *dx = nullptr, *dw = nullptr, *mid = nullptr, *out = nullptr;
  int32_t* dids = nullptr;
  const std::size_t rows = ids.size();
  (void)hipMalloc(&dx, x.size() * sizeof(float));
  (void)hipMalloc(&dw, w.size() * sizeof(float));
  (void)hipMalloc(&dids, rows * sizeof(int32_t));
  (void)hipMalloc(&mid, rows * kFf * sizeof(float));
  (void)hipMalloc(&out, rows * kDim * sizeof(float));
  if (!gate || !up || !down || !dx || !dw || !dids || !mid || !out) {
    std::fprintf(stderr, "allocation failed\n");
    return 1;
  }
  (void)hipMemcpy(dx, x.data(), x.size() * sizeof(float),
                  hipMemcpyHostToDevice);
  (void)hipMemcpy(dw, w.data(), w.size() * sizeof(float),
                  hipMemcpyHostToDevice);
  (void)hipMemcpy(dids, ids.data(), rows * sizeof(int32_t),
                  hipMemcpyHostToDevice);

  std::vector<int32_t> plan_rows(rows), bounds(kExperts + 1),
      tiles(rows / 64 + kExperts);
  const uint32_t tile_slots =
      tile_arg
          ? tile_arg
          : ds41_v41_routed_tile_slots(static_cast<uint32_t>(rows), kExperts);
  const uint32_t n_tiles = ds41_v41_routed_plan(
      ids.data(), static_cast<uint32_t>(rows), kExperts, plan_rows.data(),
      bounds.data(), tiles.data(), tile_slots);
  int32_t *drows = nullptr, *dbounds = nullptr, *dtiles = nullptr;
  (void)hipMalloc(&drows, rows * sizeof(int32_t));
  (void)hipMalloc(&dbounds, bounds.size() * sizeof(int32_t));
  (void)hipMalloc(&dtiles, tiles.size() * sizeof(int32_t));
  (void)hipMemcpy(drows, plan_rows.data(), rows * sizeof(int32_t),
                  hipMemcpyHostToDevice);
  (void)hipMemcpy(dbounds, bounds.data(), bounds.size() * sizeof(int32_t),
                  hipMemcpyHostToDevice);
  (void)hipMemcpy(dtiles, tiles.data(), tiles.size() * sizeof(int32_t),
                  hipMemcpyHostToDevice);

  hipEvent_t e0, e1, e2;
  (void)hipEventCreate(&e0);
  (void)hipEventCreate(&e1);
  (void)hipEventCreate(&e2);
  std::vector<float> gu_ms, down_ms;
  for (int r = 0; r < reps + 1; ++r) {
    (void)hipEventRecord(e0, 0);
    int rc = ds41_v41_to_half(dx, x16, static_cast<uint64_t>(tokens) * kDim) |
             ds41_v41_routed_f16(type, gate, up, expert_bytes, x16, kUsed,
                                 drows, dbounds, dtiles, n_tiles, tile_slots,
                                 dw, 10.0f, mid16, 1, kFf, kDim);
    (void)hipEventRecord(e1, 0);
    rc |= ds41_v41_routed_f16(down_type, down, nullptr, down_bytes, mid16, 1,
                              drows, dbounds, dtiles, n_tiles, tile_slots,
                              nullptr, 0.0f, out, 0, kDim, kFf);
    (void)hipEventRecord(e2, 0);
    (void)hipEventSynchronize(e2);
    if (rc) {
      std::fprintf(stderr, "launch failed\n");
      return 1;
    }
    float a = 0.0f, b = 0.0f;
    (void)hipEventElapsedTime(&a, e0, e1);
    (void)hipEventElapsedTime(&b, e1, e2);
    if (r > 0) {
      gu_ms.push_back(a);
      down_ms.push_back(b);
    }
  }
  std::sort(gu_ms.begin(), gu_ms.end());
  std::sort(down_ms.begin(), down_ms.end());
  const double flops = 2.0 * rows * kFf * kDim;
  const float gu = gu_ms[gu_ms.size() / 2], dn = down_ms[down_ms.size() / 2];
  std::printf(
      "type %d/%d tokens %d rows %zu max %u: gate+up %.2f ms (%.1f TOPS) "
      "down %.2f ms (%.1f TOPS)\n",
      type, down_type, tokens, rows, most, gu, 2 * flops / gu / 1e9, dn,
      flops / dn / 1e9);
  {
    /* Output bytes, for comparing kernel builds. */
    std::vector<uint8_t> hm16(rows * kFf * 2), hout(rows * kDim * 4);
    (void)hipMemcpy(hm16.data(), mid16, hm16.size(), hipMemcpyDeviceToHost);
    (void)hipMemcpy(hout.data(), out, hout.size(), hipMemcpyDeviceToHost);
    const auto fnv = [](const std::vector<uint8_t>& v) {
      uint64_t h = 1469598103934665603ull;
      for (uint8_t c : v)
        h = (h ^ c) * 1099511628211ull;
      return h;
    };
    std::printf("hash mid %016llx down %016llx\n",
                (unsigned long long)fnv(hm16), (unsigned long long)fnv(hout));
  }
  {
    /* Reference on the first slots: FP32-activation GEMV of each slot. */
    constexpr uint32_t kCheck = 384;
    std::vector<float> xr(static_cast<std::size_t>(kCheck) * kDim);
    for (uint32_t s = 0; s < kCheck; ++s)
      std::memcpy(&xr[static_cast<std::size_t>(s) * kDim],
                  &x[static_cast<std::size_t>(s / kUsed) * kDim],
                  kDim * sizeof(float));
    {
      std::vector<_Float16> h(rows * kFf);
      std::vector<float> f(rows * kFf);
      (void)hipMemcpy(h.data(), mid16, h.size() * 2, hipMemcpyDeviceToHost);
      for (std::size_t i = 0; i < h.size(); ++i)
        f[i] = static_cast<float>(h[i]);
      (void)hipMemcpy(mid, f.data(), f.size() * 4, hipMemcpyHostToDevice);
    }
    float *dxr = nullptr, *rg = nullptr, *ru = nullptr, *rd = nullptr;
    (void)hipMalloc(&dxr, xr.size() * sizeof(float));
    (void)hipMalloc(&rg, kCheck * kFf * sizeof(float));
    (void)hipMalloc(&ru, kCheck * kFf * sizeof(float));
    (void)hipMalloc(&rd, kCheck * kDim * sizeof(float));
    (void)hipMemcpy(dxr, xr.data(), xr.size() * sizeof(float),
                    hipMemcpyHostToDevice);
    int rc = ds41_v41_gemv_experts(type, gate, expert_bytes, dids, kCheck, dxr,
                                   kDim, 1, rg, kFf, kDim);
    rc |= ds41_v41_gemv_experts(type, up, expert_bytes, dids, kCheck, dxr, kDim,
                                1, ru, kFf, kDim);
    rc |= ds41_v41_gemv_experts(down_type, down, down_bytes, dids, kCheck, mid,
                                kFf, 1, rd, kDim, kFf);
    std::vector<float> hg(kCheck * kFf), hu(kCheck * kFf), hd(kCheck * kDim),
        hm(kCheck * kFf), ho(kCheck * kDim);
    (void)hipMemcpy(hg.data(), rg, hg.size() * 4, hipMemcpyDeviceToHost);
    (void)hipMemcpy(hu.data(), ru, hu.size() * 4, hipMemcpyDeviceToHost);
    (void)hipMemcpy(hd.data(), rd, hd.size() * 4, hipMemcpyDeviceToHost);
    (void)hipMemcpy(hm.data(), mid, hm.size() * 4, hipMemcpyDeviceToHost);
    (void)hipMemcpy(ho.data(), out, ho.size() * 4, hipMemcpyDeviceToHost);
    double em = 0, mm = 0, ed = 0, md = 0;
    for (std::size_t i = 0; i < hm.size(); ++i) {
      float ga = std::min(hg[i], 10.0f);
      const float ua = std::min(std::max(hu[i], -10.0f), 10.0f);
      const float ref = ga / (1.0f + std::exp(-ga)) * ua * 0.25f;
      em = std::max(em, static_cast<double>(std::fabs(ref - hm[i])));
      mm = std::max(mm, static_cast<double>(std::fabs(ref)));
    }
    for (std::size_t i = 0; i < hd.size(); ++i) {
      ed = std::max(ed, static_cast<double>(std::fabs(hd[i] - ho[i])));
      md = std::max(md, static_cast<double>(std::fabs(hd[i])));
    }
    std::printf(
        "check %u slots: mid max err %.3g of %.3g (%.2g), down %.3g of "
        "%.3g (%.2g)%s\n",
        kCheck, em, mm, em / mm, ed, md, ed / md,
        rc ? " (reference failed)" : "");
  }
  return 0;
}
