// The output head's selections (ds41_v41_head_select): every token equals the
// one drawn from the whole head's logits, and a draw follows the softmax.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "ds41_v41.h"

namespace {

constexpr uint32_t kDim = 5120, kSuper = kDim / 256;

void Check(bool condition, const char* message) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", message);
    std::abort();
  }
}

template<class T>
T* Device(std::size_t count) {
  T* p = nullptr;
  Check(hipMalloc(&p, count * sizeof(T)) == hipSuccess &&
            hipMemset(p, 0, count * sizeof(T)) == hipSuccess,
        "device allocation");
  return p;
}
template<class T>
void Upload(T* to, const std::vector<T>& from) {
  Check(hipMemcpy(to, from.data(), from.size() * sizeof(T),
                  hipMemcpyHostToDevice) == hipSuccess,
        "upload");
}

uint16_t Half(float v) {
  const auto h = static_cast<_Float16>(v);
  uint16_t bits;
  std::memcpy(&bits, &h, 2);
  return bits;
}

struct Head {
  int type;
  std::size_t row_bytes;
  std::vector<uint8_t> bytes;
};

// Codes near normal, with a scale per 16 (Q6_K) or 32 (Q8_0) weights.
Head RandomHead(int type, uint32_t rows, std::mt19937& rng) {
  std::normal_distribution<float> normal;
  Head head{type, kSuper * (type == 14 ? 210u : 272u), {}};
  head.bytes.resize(rows * head.row_bytes);
  // Drawing every weight takes long; blocks are picked from a pool instead.
  const std::size_t block = type == 14 ? 210 : 272;
  std::vector<uint8_t> pool(4096 * block);
  for (std::size_t b = 0; b < 4096; ++b) {
    uint8_t* p = pool.data() + b * block;
    if (type == 14) {
      for (int i = 0; i < 256; ++i) {
        const int q =
            std::clamp(static_cast<int>(std::lround(normal(rng) * 12)), -32,
                       31) +
            32;
        const int half = i / 128, j = i % 128;
        p[64 * half + 32 * (j / 32 % 2) + j % 32] |=
            static_cast<uint8_t>((q & 15) << (4 * (j / 64)));
        p[128 + 32 * half + j % 32] |=
            static_cast<uint8_t>((q >> 4) << (2 * (j / 32)));
      }
      for (int s = 0; s < 16; ++s)
        p[192 + s] = static_cast<uint8_t>(static_cast<int8_t>(
            std::clamp(static_cast<int>(90 + 15 * normal(rng)), 20, 127)));
      const uint16_t d = Half(2e-5f);
      std::memcpy(p + 208, &d, 2);
    } else {
      for (int s = 0; s < 8; ++s) {
        const uint16_t d = Half(4e-4f * (1 + 0.2f * std::abs(normal(rng))));
        std::memcpy(p + 34 * s, &d, 2);
        for (int i = 0; i < 32; ++i)
          p[34 * s + 2 + i] = static_cast<uint8_t>(static_cast<int8_t>(
              std::clamp(static_cast<int>(normal(rng) * 45), -127, 127)));
      }
    }
  }
  for (std::size_t at = 0; at < head.bytes.size(); at += block)
    std::memcpy(head.bytes.data() + at, pool.data() + rng() % 4096 * block,
                block);
  return head;
}

void Selections(int type, uint32_t rows, bool timings) {
  std::mt19937 rng(41 + static_cast<unsigned>(type));
  std::normal_distribution<float> normal;
  Head head = RandomHead(type, rows, rng);
  const auto copy_row = [&](uint32_t to, uint32_t from) {
    std::memcpy(head.bytes.data() + to * head.row_bytes,
                head.bytes.data() + from * head.row_bytes, head.row_bytes);
  };
  // Equal rows: the lower token wins a tie.
  copy_row(rows - 1, 77);
  copy_row(rows / 2, 77);
  copy_row(3, 1000);
  constexpr uint32_t kTokens = 20;
  auto* w = Device<uint8_t>(head.bytes.size());
  Upload(w, head.bytes);
  auto* sketch = Device<uint8_t>(ds41_v41_head_sketch_bytes(type, rows, kDim));
  Check(ds41_v41_head_sketch(type, w, rows, kDim, sketch) == 0, "sketch");
  // Two uneven parts of the head, as the ranks of a TP2 pair hold them.
  const uint32_t upper = rows / 2 + 128;
  const std::array<uint32_t, 2> firsts{0, upper}, counts{upper, rows - upper};
  std::array<uint8_t*, 2> parts{};
  for (int i = 0; i < 2; ++i) {
    parts[i] =
        Device<uint8_t>(ds41_v41_head_sketch_bytes(type, counts[i], kDim));
    Check(ds41_v41_head_sketch(type, w + firsts[i] * head.row_bytes, counts[i],
                               kDim, parts[i]) == 0,
          "part sketch");
  }
  auto* keys = Device<uint64_t>(2 * kTokens);
  auto* x = Device<float>(kTokens * kDim);
  auto* logits = Device<float>(kTokens * rows);
  auto* bounds = Device<float>(kTokens * rows);
  auto* scratch = Device<uint8_t>(DS41_V41_HEAD_SCREEN_SCRATCH_BYTES);
  auto* screened = Device<int32_t>(kTokens);
  auto* whole = Device<int32_t>(kTokens);

  // Row `r`'s weights through the head's own logits of unit inputs would take
  // kDim passes; a planted winner is found by ascent instead: the input is
  // noise plus the gradient of one token's logit, read from its codes.
  const auto weights = [&](uint32_t r) {
    std::vector<float> v(kDim);
    const uint8_t* row = head.bytes.data() + r * head.row_bytes;
    for (uint32_t i = 0; i < kDim; ++i) {
      if (type == 14) {
        const uint8_t* p = row + i / 256 * 210;
        const int k = static_cast<int>(i % 256), half = k / 128, j = k % 128;
        const int lo =
            p[64 * half + 32 * (j / 32 % 2) + j % 32] >> (4 * (j / 64)) & 15;
        const int hi = p[128 + 32 * half + j % 32] >> (2 * (j / 32)) & 3;
        v[i] = static_cast<float>(static_cast<int8_t>(p[192 + k / 16]) *
                                  ((hi << 4 | lo) - 32));
      } else {
        const uint8_t* p = row + i / 256 * 272 + i % 256 / 32 * 34;
        v[i] = static_cast<float>(static_cast<int8_t>(p[2 + i % 32]));
      }
    }
    return v;
  };
  std::vector<float> host(kTokens * kDim);
  const std::array<uint32_t, 6> winners{77, 1000, rows - 2, 5, rows / 3, 4097};
  for (uint32_t t = 0; t < kTokens; ++t) {
    const auto v = weights(winners[t % winners.size()]);
    float norm = 0;
    for (const float a : v)
      norm += a * a;
    // From unmistakable (0.3 of the input's norm) to lost in the noise (0).
    const float pull =
        0.3f * static_cast<float>(t % 7) / 6.0f * std::sqrt(kDim / norm);
    for (uint32_t i = 0; i < kDim; ++i)
      host[t * kDim + i] = 3.0f * (normal(rng) + pull * v[i]);
  }
  Upload(x, host);
  for (uint32_t t = 0; t < kTokens; ++t)
    Check(ds41_v41_gemv(type, w, x + t * kDim, logits + t * rows, rows, kDim, 0,
                        8, 1, kDim, rows) == 0,
          "head");
  uint32_t distinct = 0;
  for (uint32_t n = 1; n <= kTokens; n += n < 9 ? 1 : 11) {
    for (int round = 0; round < 6; ++round) {
      ds41_v41_draws draws{};
      for (uint32_t t = 0; t < n; ++t) {
        draws.key[t] = rng() * 0x100000001ull + t;
        draws.temperature[t] = std::array{0.0f, 1.0f, 0.6f}[(t + round) % 3];
      }
      std::vector<int32_t> a(n, -2), b(n, -3);
      Check(ds41_v41_head_select(type, w, sketch, x, rows, n, &draws, bounds,
                                 scratch, screened, 0, nullptr) == 0 &&
                ds41_v41_draw_rows(logits, rows, n, &draws, whole) == 0 &&
                hipMemcpy(a.data(), screened, n * 4, hipMemcpyDeviceToHost) ==
                    hipSuccess &&
                hipMemcpy(b.data(), whole, n * 4, hipMemcpyDeviceToHost) ==
                    hipSuccess,
            "selection launches");
      std::vector<uint64_t> k(2 * kTokens);
      for (int i = 0; i < 2; ++i)
        Check(
            ds41_v41_head_select(type, w + firsts[i] * head.row_bytes, parts[i],
                                 x, counts[i], n, &draws, bounds, scratch,
                                 nullptr, firsts[i], keys + i * kTokens) == 0,
            "part selection");
      Check(hipMemcpy(k.data(), keys, k.size() * 8, hipMemcpyDeviceToHost) ==
                hipSuccess,
            "part keys");
      for (uint32_t t = 0; t < n; ++t) {
        Check(ds41_v41_key_token(std::max(k[t], k[kTokens + t])) == b[t],
              "the parts' selection");
        if (a[t] != b[t])
          std::fprintf(stderr, "type %d n %u row %u: %d, whole head %d\n", type,
                       n, t, a[t], b[t]);
        Check(a[t] == b[t] && a[t] >= 0, "screened selection");
        distinct += a[t] != static_cast<int32_t>(winners[t % winners.size()]);
      }
    }
  }
  Check(distinct > 0, "some selections are not the planted ones");
  // Every bound covers its logit, by a margin of the size it is meant to have:
  // the errors' spread is an eighth of the allowance.
  {
    ds41_v41_draws greedy{};
    std::vector<float> bound(8 * rows), logit(8 * rows);
    Check(ds41_v41_head_select(type, w, sketch, x, rows, 8, &greedy, bounds,
                               scratch, screened, 0, nullptr) == 0 &&
              hipMemcpy(bound.data(), bounds, bound.size() * 4,
                        hipMemcpyDeviceToHost) == hipSuccess &&
              hipMemcpy(logit.data(), logits, logit.size() * 4,
                        hipMemcpyDeviceToHost) == hipSuccess,
          "bound launches");
    for (uint32_t t = 0; t < 8; ++t) {
      double sum = 0, square = 0;
      float least = INFINITY;
      for (uint32_t r = 0; r < rows; ++r) {
        const float slack = bound[t * rows + r] - logit[t * rows + r];
        least = std::min(least, slack);
        sum += slack;
        square += static_cast<double>(slack) * slack;
      }
      const double mean = sum / rows,
                   spread = std::sqrt(square / rows - mean * mean);
      Check(least > 0.25 * mean, "a bound covers its logit");
      Check(mean > 5 * spread && mean < 20 * spread, "the bounds' width");
    }
  }
  // The greedy tokens of the first rows are the planted ones, ties lowest.
  {
    ds41_v41_draws greedy{};
    std::vector<int32_t> a(7);
    Check(ds41_v41_head_select(type, w, sketch, x, rows, 7, &greedy, bounds,
                               scratch, screened, 0, nullptr) == 0 &&
              hipMemcpy(a.data(), screened, 28, hipMemcpyDeviceToHost) ==
                  hipSuccess,
          "greedy launches");
    Check(a[6] == 77, "an equal row further down loses the tie");
  }
  // Inputs that are not finite select as the whole head does.
  {
    auto bad = host;
    bad[17] = NAN;
    bad[kDim + 300] = INFINITY;
    Upload(x, bad);
    ds41_v41_draws greedy{};
    std::array<int32_t, 3> a{}, b{};
    Check(
        ds41_v41_gemv(type, w, x, logits, rows, kDim, 0, 8, 1, kDim, rows) ==
                0 &&
            ds41_v41_gemv(type, w, x + kDim, logits + rows, rows, kDim, 0, 8, 1,
                          kDim, rows) == 0 &&
            ds41_v41_draw_rows(logits, rows, 3, &greedy, whole) == 0 &&
            ds41_v41_head_select(type, w, sketch, x, rows, 3, &greedy, bounds,
                                 scratch, screened, 0, nullptr) == 0 &&
            hipMemcpy(a.data(), screened, 12, hipMemcpyDeviceToHost) ==
                hipSuccess &&
            hipMemcpy(b.data(), whole, 12, hipMemcpyDeviceToHost) == hipSuccess,
        "nonfinite launches");
    Check(a == b && a[0] == -1 && a[2] >= 0, "nonfinite inputs");
  }
  if (timings) {
    // Rows with a clear winner, as most decode rows are.
    for (uint32_t t = 0; t < kTokens; ++t)
      if (t != 6)
        std::copy_n(host.begin() + 6 * kDim, kDim, host.begin() + t * kDim);
    Upload(x, host);
    hipEvent_t begin, end;
    (void)hipEventCreate(&begin);
    (void)hipEventCreate(&end);
    const auto time = [&](const char* name, uint32_t n, auto&& launch) {
      launch();
      (void)hipEventRecord(begin, nullptr);
      for (int i = 0; i < 40; ++i)
        launch();
      (void)hipEventRecord(end, nullptr);
      (void)hipEventSynchronize(end);
      float ms = 0;
      (void)hipEventElapsedTime(&ms, begin, end);
      std::printf("type %d %-9s n=%-2u %8.1f us\n", type, name, n, ms * 25);
    };
    ds41_v41_draws draws{};
    for (const uint32_t n : {1u, 2u, 3u, 4u, 5u, 6u, 8u, 16u}) {
      time("whole", n, [&] {
        ds41_v41_gemv(type, w, x, logits, rows, kDim, 0, 8, n, kDim, rows);
        ds41_v41_argmax_rows(logits, rows, n, whole);
      });
      time("screened", n, [&] {
        ds41_v41_head_select(type, w, sketch, x, rows, n, &draws, bounds,
                             scratch, screened, 0, nullptr);
      });
    }
  }
  for (void* p : {static_cast<void*>(w), static_cast<void*>(sketch),
                  static_cast<void*>(parts[0]), static_cast<void*>(parts[1]),
                  static_cast<void*>(keys), static_cast<void*>(x),
                  static_cast<void*>(logits), static_cast<void*>(bounds),
                  static_cast<void*>(scratch), static_cast<void*>(screened),
                  static_cast<void*>(whole)})
    (void)hipFree(p);
}

// Draws over many keys follow softmax(logits / temperature).
void Distribution() {
  constexpr uint32_t size = 40, batch = DS41_V41_MAX_DRAWS, batches = 1500;
  std::vector<float> row(size);
  for (uint32_t i = 0; i < size; ++i)
    row[i] = -0.35f * static_cast<float>(i * 7 % size) + 12.0f;
  row[11] = -INFINITY;
  row[12] = NAN;
  std::vector<float> rows;
  for (uint32_t t = 0; t < batch; ++t)
    rows.insert(rows.end(), row.begin(), row.end());
  auto* logits = Device<float>(rows.size());
  auto* tokens = Device<int32_t>(batch);
  Upload(logits, rows);
  for (const float temperature : {1.0f, 0.5f, 1.7f}) {
    std::array<double, size> p{};
    double total = 0;
    for (uint32_t i = 0; i < size; ++i)
      if (std::isfinite(row[i]))
        total += p[i] = std::exp((row[i] - 12.0) / temperature);
    std::array<uint32_t, size> counts{};
    for (uint32_t b = 0; b < batches; ++b) {
      ds41_v41_draws draws{};
      for (uint32_t t = 0; t < batch; ++t) {
        draws.key[t] = b * batch + t;  // neighbouring keys
        draws.temperature[t] = temperature;
      }
      std::array<int32_t, batch> out{};
      Check(ds41_v41_draw_rows(logits, size, batch, &draws, tokens) == 0 &&
                hipMemcpy(out.data(), tokens, sizeof(out),
                          hipMemcpyDeviceToHost) == hipSuccess,
            "draws");
      for (const int32_t token : out) {
        Check(token >= 0 && token < static_cast<int32_t>(size), "draw range");
        ++counts[token];
      }
    }
    constexpr double n = double{batch} * batches;
    double chi = 0;
    int cells = 0;
    for (uint32_t i = 0; i < size; ++i) {
      const double mean = n * p[i] / total;
      if (mean == 0)
        Check(counts[i] == 0, "a token without a finite logit is never drawn");
      if (mean < 5)
        continue;
      chi += (counts[i] - mean) * (counts[i] - mean) / mean;
      ++cells;
    }
    std::printf("temperature %.1f: chi2 %.1f over %d tokens\n", temperature,
                chi, cells);
    Check(chi < cells + 5 * std::sqrt(2.0 * cells), "draws follow softmax");
  }
  (void)hipFree(logits);
  (void)hipFree(tokens);
}

}  // namespace

int main(int argc, char** argv) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::puts("SKIP: no ROCm device");
    return 77;
  }
  const bool timings = argc > 1 && std::strcmp(argv[1], "--time") == 0;
  Distribution();
  Selections(14, timings ? 129280 : 16384, timings);
  Selections(8, 16384, false);
  std::puts("ds41 head screen: PASS");
  return 0;
}
