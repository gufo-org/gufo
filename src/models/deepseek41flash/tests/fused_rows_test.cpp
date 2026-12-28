// The launches that take the rows of a few tokens through several steps at
// once, against those steps on their own: every output bit for bit.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "ds41_v41.h"

namespace {

constexpr float kEps = 1e-6f;
constexpr uint32_t kDim = 512, kIndexDim = 128, kRope = 64;

/* Device memory with a host's values, freed with the test case. */
struct Memory {
  std::vector<void*> all;
  bool ok = true;

  template<typename T>
  T* put(const std::vector<T>& host) {
    void* p = nullptr;
    ok = ok && hipMalloc(&p, host.size() * sizeof(T)) == hipSuccess &&
         hipMemcpy(p, host.data(), host.size() * sizeof(T),
                   hipMemcpyHostToDevice) == hipSuccess;
    if (p)
      all.push_back(p);
    return static_cast<T*>(p);
  }
  Memory() = default;
  Memory(const Memory&) = delete;
  Memory& operator=(const Memory&) = delete;
  ~Memory() {
    for (void* p : all)
      (void)hipFree(p);
  }
};

template<typename T>
std::vector<T> Host(const T* p, std::size_t n) {
  std::vector<T> out(n);
  if (hipDeviceSynchronize() != hipSuccess ||
      hipMemcpy(out.data(), p, n * sizeof(T), hipMemcpyDeviceToHost) !=
          hipSuccess)
    out.clear();
  return out;
}

template<typename T>
bool Same(const T* a, const T* b, std::size_t n) {
  const auto x = Host(a, n), y = Host(b, n);
  return x.size() == n && y.size() == n &&
         std::memcmp(x.data(), y.data(), n * sizeof(T)) == 0;
}

std::vector<float> Normal(std::size_t n, std::mt19937& rng) {
  std::normal_distribution<float> normal;
  std::vector<float> out(n);
  for (auto& v : out)
    v = normal(rng);
  return out;
}

std::vector<float> Frequencies() {
  std::vector<float> out(kRope / 2);
  for (uint32_t i = 0; i < out.size(); i++)
    out[i] = std::pow(10000.0f, -2.0f * static_cast<float>(i) / kRope);
  return out;
}

/* Whether the launches of a ticket all counted themselves. */
bool Counted(const ds41_v41_ticket& ticket) {
  const auto done = Host(ticket.done, 1);
  return !done.empty() && done[0] == ticket.count;
}

/* The compressor's rows of n tokens at pos0, and the index keys of the rows
 * that they complete. */
bool CompressCase(uint32_t pos0, uint32_t n, uint32_t ratio, bool ticketed,
                  std::mt19937& rng) {
  Memory m;
  const uint32_t rows = (pos0 + n) / ratio - pos0 / ratio;
  const uint32_t room = std::max(rows, 1u);
  const auto state = Normal(std::size_t{ratio} * kDim, rng);
  const float* kv = m.put(Normal(std::size_t{n} * kDim, rng));
  const float* score = m.put(Normal(std::size_t{n} * kDim, rng));
  const float* weight = m.put(Normal(kDim, rng));
  const float* key_weight = m.put(Normal(kIndexDim, rng));
  const float* freq = m.put(Frequencies());
  const auto x = Normal(std::size_t{room} * kIndexDim, rng);
  const float* keys = m.put(x);
  ds41_v41_ticket ticket{m.put(std::vector<uint32_t>{0}), 0};
  struct {
    float *kv, *score, *pooled, *latent, *key;
    uint8_t *codes, *scales, *key_codes, *key_scales;
  } out[2];
  const std::vector<float> none(std::size_t{room} * kDim);
  const std::vector<uint8_t> bytes(std::size_t{room} * kDim);
  for (auto& o : out)
    o = {m.put(state), m.put(state), m.put(none),  m.put(none), m.put(none),
         m.put(bytes), m.put(bytes), m.put(bytes), m.put(bytes)};
  const auto& a = out[0];
  const auto& b = out[1];
  const uint32_t first = pos0 / ratio * ratio;
  bool ok =
      m.ok &&
      (ratio == 1 ? hipMemcpy(a.pooled, kv, std::size_t{n} * kDim * 4,
                              hipMemcpyDeviceToDevice) == hipSuccess
                  : ds41_v41_compress_pool(kv, score, a.kv, a.score, pos0, n,
                                           ratio, a.pooled, kDim) == 0);
  if (rows)
    ok = ok &&
         ds41_v41_rms_norm(a.pooled, weight, a.latent, rows, kDim, kEps) == 0 &&
         hipMemcpy(a.pooled, a.latent, std::size_t{rows} * kDim * 4,
                   hipMemcpyDeviceToDevice) == hipSuccess &&
         ds41_v41_rope_tail(a.pooled, rows, kDim, kRope, freq, first, 1, ratio,
                            0) == 0 &&
         ds41_v41_fp4_store(a.pooled, a.codes, a.scales, rows * kDim, 16, 1) ==
             0 &&
         ds41_v41_rms_norm(keys, key_weight, a.key, rows, kIndexDim, kEps) ==
             0 &&
         ds41_v41_rope_tail(a.key, rows, kIndexDim, kRope, freq, first, 1,
                            ratio, 0) == 0 &&
         ds41_v41_fp4_store(a.key, a.key_codes, a.key_scales, rows * kIndexDim,
                            32, 0) == 0;
  // Behind the compressor's step, as in a chain, or as ordinary launches.
  ds41_v41_ticket* const post = ticketed ? &ticket : nullptr;
  ok = ok && ds41_v41_compress_rows(kv, score, b.kv, b.score, pos0, n, ratio,
                                    weight, kEps, b.latent, kDim, kRope, freq,
                                    b.codes, b.scales, nullptr, post) == 0;
  const ds41_v41_ticket after = ticket;
  if (rows)
    ok = ok &&
         ds41_v41_index_keys(keys, key_weight, rows, kIndexDim, kEps, kRope,
                             freq, first, ratio, b.key_codes, b.key_scales,
                             ticketed ? &after : nullptr, post) == 0;
  ok = ok && Same(a.latent, b.latent, none.size()) &&
       Same(a.codes, b.codes, bytes.size()) &&
       Same(a.scales, b.scales, bytes.size()) &&
       Same(a.key_codes, b.key_codes, bytes.size()) &&
       Same(a.key_scales, b.key_scales, bytes.size()) && Counted(ticket) &&
       (ratio == 1 || (Same(a.kv, b.kv, state.size()) &&
                       Same(a.score, b.score, state.size())));
  std::printf("compressor pos %5u n %2u ratio %u%s: %u rows, %s\n", pos0, n,
              ratio, ticketed ? " ticketed" : "", rows,
              ok ? "same bits" : "MISMATCH");
  return ok;
}

/* The window rows of the drafter's stages against q_kv_norm's KV half. */
bool RingCase(uint32_t pos0, uint32_t n, uint32_t window, std::mt19937& rng) {
  constexpr uint32_t kParts = DS41_V41_RING_PARTS, kRoom = 40;
  Memory m;
  ds41_v41_ring_rows_desc d{};
  const auto before = Normal(std::size_t{kParts} * window * kDim, rng);
  d.x = m.put(Normal(std::size_t{kParts} * kRoom * kDim, rng));
  for (uint32_t p = 0; p < kParts; p++)
    d.weight[p] = m.put(Normal(kDim, rng));
  d.ring = m.put(before);
  d.inv_freq = m.put(Frequencies());
  d.parts = kParts;
  d.part_rows = kRoom;
  d.window = window;
  d.dim = kDim;
  d.rope_dim = kRope;
  const float* q = m.put(Normal(std::size_t{n} * 32, rng));
  const float* q_weight = m.put(Normal(32, rng));
  float* qr = m.put(std::vector<float>(std::size_t{n} * 32));
  float* row = m.put(std::vector<float>(std::size_t{n} * kDim));
  bool ok = m.ok && ds41_v41_ring_rows(&d, pos0, n, kEps) == 0;
  auto want = before;
  for (uint32_t p = 0; ok && p < kParts; p++) {
    ok = ds41_v41_q_kv_norm(q, q_weight, qr, nullptr, 32,
                            d.x + std::size_t{p} * kRoom * kDim, d.weight[p],
                            row, kDim, kRope, d.inv_freq, pos0, n, kEps) == 0;
    const auto rows = Host(row, std::size_t{n} * kDim);
    ok = ok && !rows.empty();
    for (uint32_t t = 0; ok && t < n; t++)
      std::copy_n(rows.begin() + std::size_t{t} * kDim, kDim,
                  want.begin() +
                      (std::size_t{p} * window + (pos0 + t) % window) * kDim);
  }
  const auto got = Host(d.ring, want.size());
  ok = ok && got.size() == want.size() &&
       std::memcmp(got.data(), want.data(), want.size() * sizeof(float)) == 0;
  std::printf("window rows pos %5u n %2u of %3u: %s\n", pos0, n, window,
              ok ? "same bits" : "MISMATCH");
  return ok;
}

}  // namespace

int main() {
  std::mt19937 rng(41);
  bool ok = true;
  for (const bool ticketed : {false, true})
    for (const uint32_t ratio : {1u, 2u, 4u, 8u})
      for (const uint32_t n : {1u, 2u, 3u, 6u, 16u})
        for (const uint32_t pos0 : {0u, 7u, 8190u})
          ok = CompressCase(pos0, n, ratio, ticketed, rng) && ok;
  for (const uint32_t n : {1u, 2u, 6u, 33u})
    for (const uint32_t pos0 : {0u, 126u, 5000u})
      for (const uint32_t window : {24u, 128u})
        ok = RingCase(pos0, n, window, rng) && ok;
  return ok ? 0 : 1;
}
