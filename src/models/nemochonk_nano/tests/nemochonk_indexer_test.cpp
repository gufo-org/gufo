// The indexer's filtered long-context selections (decode and prompt pass)
// against the dense IndexerScores + TopK, and TopK against a sort on the host:
// same keys, same order, also when thousands of keys tie at the pivot. Keys
// whose heads all clamp score exactly 0, so a pivot at 0 ties most of the
// context (issue #2302). Decode also runs as the 4-row verification trees.
// Synthetic keys; never loads the model.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

#include "src/models/nemochonk_nano/hip/nemochonk_kernels.hpp"

namespace hipk = gufo::models::nemochonk::hipk;

namespace {

constexpr int kDim = 128, kHeads = 4, kTopK = 2048;
constexpr int kKeys = 140001, kRows = 4;  // more than one 131,072-key bitmap
constexpr std::int32_t kUnwritten = 0x5EADBEEF;
constexpr std::size_t kScoreFloats = (std::size_t{256} << 20) / sizeof(float);

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "HIP %s: %s\n", what, hipGetErrorString(e));
    std::exit(2);
  }
}
#define HIPC(x) Check((x), #x)

template<typename T>
T* DevAlloc(std::size_t n) {
  T* p = nullptr;
  HIPC(hipMalloc(&p, n * sizeof(T)));
  return p;
}

template<typename T>
void Up(T* d, const std::vector<T>& h) {
  HIPC(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
}

template<typename T>
std::vector<T> Down(const T* d, std::size_t n) {
  std::vector<T> h(n);
  HIPC(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost));
  return h;
}

struct Case {
  const char* name;
  int positive;       // keys with distinct scores above 0
  int zero;           // keys scoring exactly 0; the rest score below 0
  bool runs = false;  // neighbouring keys score alike
};

/// The k highest scores' indices (lower index first among equals), ascending.
std::vector<std::int32_t> HostTopK(const float* score, int n) {
  std::vector<std::int32_t> ids(n);
  std::iota(ids.begin(), ids.end(), 0);
  if (n > kTopK) {
    std::partial_sort(ids.begin(), ids.begin() + kTopK, ids.end(),
                      [&](std::int32_t a, std::int32_t b) {
                        return score[a] != score[b] ? score[a] > score[b]
                                                    : a < b;
                      });
    ids.resize(kTopK);
    std::sort(ids.begin(), ids.end());
  }
  return ids;
}

/// TopK of one to nine rows from position pos0, with and without the scratch
/// that lets decode split a row, against HostTopK.
int CheckTopK(hipStream_t stream, float* score, std::int32_t* sel,
              std::int32_t* count) {
  int failures = 0;
  std::uint32_t state = 1;
  const auto next = [&] {
    state = state * 1664525u + 1013904223u;
    return state >> 8;
  };
  for (const int pos0 : {2047, 2048, 4090, 4095, 4096, 6143, 9000, 16384, 33001,
                         131070, 131072, 139000}) {
    for (const int rows : {1, 4, 9}) {
      for (const int levels : {1 << 20, 3000, 7, 1}) {  // distinct scores
        const int ld = (pos0 + rows + 3) & ~3;
        std::vector<float> h(static_cast<std::size_t>(ld) * rows);
        for (int t = 0; t < rows; ++t)
          for (int i = 0; i < ld; ++i)
            h[static_cast<std::size_t>(t) * ld + i] =
                i > pos0 + t
                    ? -INFINITY
                    : static_cast<float>(static_cast<int>(next() % levels) -
                                         levels / 2) *
                          (i / 700 % 5 == 0 ? 8.0f : 1.0f);
        Up(score, h);
        const std::size_t used = (h.size() + 3) & ~std::size_t{3};
        for (void* scratch :
             {static_cast<void*>(nullptr), static_cast<void*>(score + used)}) {
          if (scratch != nullptr && rows > 8)
            continue;
          Up(sel,
             std::vector<std::int32_t>(std::size_t(rows) * kTopK, kUnwritten));
          hipk::TopK(stream, score, ld, pos0, rows, kTopK, sel, count, scratch);
          HIPC(hipStreamSynchronize(stream));
          const auto got = Down(sel, std::size_t(rows) * kTopK);
          const auto got_count = Down(count, rows);
          bool ok = true;
          for (int t = 0; t < rows; ++t) {
            const auto want =
                HostTopK(&h[static_cast<std::size_t>(t) * ld], pos0 + t + 1);
            ok = ok && got_count[t] == static_cast<int>(want.size()) &&
                 std::equal(want.begin(), want.end(), &got[t * kTopK]);
          }
          if (!ok)
            std::printf("TopK pos0 %d, %d rows, %d levels, scratch %d: FAIL\n",
                        pos0, rows, levels, scratch != nullptr);
          failures += !ok;
        }
      }
    }
  }
  std::printf("TopK against a host sort: %d failures\n", failures);
  return failures;
}

}  // namespace

int main() {
  hipStream_t stream = nullptr;
  HIPC(hipStreamCreate(&stream));
  auto* q = DevAlloc<float>(kRows * kHeads * kDim);
  auto* w = DevAlloc<float>(kRows * kHeads);
  auto* keys = DevAlloc<__half>(std::size_t{kKeys} * kDim);
  auto* score = DevAlloc<float>(kScoreFloats);
  auto* sel = DevAlloc<std::int32_t>(9 * kTopK);
  auto* count = DevAlloc<std::int32_t>(9);

  // Head 0 adds max(key[0], 0), head 1 subtracts max(key[1], 0).
  std::vector<float> hq(kRows * kHeads * kDim, 0.0f), hw(kRows * kHeads, 0.0f);
  for (int t = 0; t < kRows; ++t) {
    hq[(t * kHeads + 0) * kDim + 0] = 1.0f;
    hq[(t * kHeads + 1) * kDim + 1] = 1.0f;
    hw[t * kHeads + 0] = 1.0f;
    hw[t * kHeads + 1] = -1.0f;
  }
  Up(q, hq);
  Up(w, hw);
  // Key i's place in a fixed permutation decides its class.
  std::vector<int> place(kKeys);
  for (int i = 0; i < kKeys; ++i)
    place[i] = static_cast<int>(std::int64_t{i} * 7919 % kKeys);

  int failures = CheckTopK(stream, score, sel, count);
  const int pos0 = kKeys - kRows;
  // The selection keeps up to 16,384 candidates in registers and reads them
  // again for every pass beyond that.
  const Case cases[] = {
      {"no ties at the pivot", 20000, 30000},
      {"one tie taken", 2047, kKeys - 2047},
      {"most of the context tied", 1500, kKeys - 1500},
      {"every key tied", 0, kKeys},
      {"4000 ties", 1000, 4000},
      {"5000 ties", 1000, 5000},
      {"5000 ties, 100 above", 100, 5000},
      {"pivot below 0", 500, 1000},
      {"runs of keys", 20000, 30000, true},
      {"runs, 5000 ties", 1000, 5000, true},
  };
  for (const Case& c : cases) {
    std::vector<_Float16> hk(std::size_t{kKeys} * kDim, 0);
    std::vector<float> host(kKeys);
    for (int i = 0; i < kKeys; ++i) {
      const int p = c.runs ? (i + 9000) % kKeys : place[i];
      // 1..2048 * 2^k: F16-exact, distinct within each octave.
      const float v = std::ldexp(1.0f + (p % 1024) / 1024.0f, p / 1024 % 12);
      if (p < c.positive)
        hk[std::size_t(i) * kDim] = static_cast<_Float16>(v);
      else if (p >= c.positive + c.zero)
        hk[std::size_t(i) * kDim + 1] = static_cast<_Float16>(v);
      host[i] = p < c.positive ? v : p >= c.positive + c.zero ? -v : 0.0f;
    }
    HIPC(hipMemcpy(keys, hk.data(), hk.size() * sizeof(_Float16),
                   hipMemcpyHostToDevice));
    const int ld = (kKeys + 3) & ~3;
    const auto reset = [&] {
      Up(sel, std::vector<std::int32_t>(kRows * kTopK, kUnwritten));
      Up(count, std::vector<std::int32_t>(kRows, kUnwritten));
    };
    // Mode 0: rows in sequence, also as a prompt pass; 1 and 2: the trees.
    for (const int mode : {0, 1, 2}) {
      reset();
      hipk::IndexerScores(stream, q, w, 1.0f, keys, kKeys, pos0, kRows, score,
                          ld, mode);
      hipk::TopK(stream, score, ld, pos0, kRows, kTopK, sel, count, nullptr);
      HIPC(hipStreamSynchronize(stream));
      const auto want_sel = Down(sel, kRows * kTopK);
      const auto want_count = Down(count, kRows);
      if (mode == 0)
        for (int t = 0; t < kRows; ++t) {
          const auto want = HostTopK(host.data(), pos0 + t + 1);
          if (!std::equal(want.begin(), want.end(), &want_sel[t * kTopK])) {
            std::printf("%-26s dense row %d differs from the host  FAIL\n",
                        c.name, t);
            ++failures;
          }
        }
      for (const bool prompt : {false, true}) {
        if (prompt && mode != 0)
          continue;
        reset();
        const bool done =
            prompt ? hipk::IndexerTopKFiltered(stream, q, w, 1.0f, keys, kKeys,
                                               pos0, kRows, kTopK, score,
                                               kScoreFloats, sel, count)
                   : hipk::IndexerTopKDecodeFiltered(
                         stream, q, w, 1.0f, keys, kKeys, pos0, kRows, kTopK,
                         score, kScoreFloats, sel, count, mode);
        HIPC(hipStreamSynchronize(stream));
        const auto got_sel = Down(sel, kRows * kTopK);
        const auto got_count = Down(count, kRows);
        std::size_t diff = 0;
        for (std::size_t i = 0; i < got_sel.size(); ++i)
          diff += got_sel[i] != want_sel[i];
        bool ok = done && diff == 0 && got_count == want_count;
        for (int n : want_count)
          ok = ok && n == kTopK;
        std::printf("%-26s %-6s: done %d, %zu ids differ, count %d%s\n", c.name,
                    prompt      ? "prompt"
                    : mode == 0 ? "decode"
                    : mode == 1 ? "tree 1"
                                : "tree 2",
                    done, diff, got_count[0], ok ? "" : "  FAIL");
        failures += !ok;
      }
    }
  }
  for (void* p : {static_cast<void*>(q), static_cast<void*>(w),
                  static_cast<void*>(keys), static_cast<void*>(score),
                  static_cast<void*>(sel), static_cast<void*>(count)})
    HIPC(hipFree(p));
  HIPC(hipStreamDestroy(stream));
  std::printf(failures != 0 ? "FAIL: %d cases\n" : "PASS\n", failures);
  return failures != 0;
}
