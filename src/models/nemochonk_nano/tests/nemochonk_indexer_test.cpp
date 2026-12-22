// The indexer's filtered long-context selections (decode and prompt pass)
// against the dense IndexerScores + TopK: same keys, same order, also when
// thousands of keys tie at the pivot. Keys whose heads all clamp score exactly
// 0, so a pivot at 0 ties most of the context (issue #2302). Decode also runs
// as the 4-row verification trees. Synthetic keys; never loads the model.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "src/models/nemochonk_nano/hip/nemochonk_kernels.hpp"

namespace hipk = gufo::models::nemochonk::hipk;

namespace {

constexpr int kDim = 128, kHeads = 4, kTopK = 2048;
constexpr int kKeys = 70001, kRows = 4;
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
  int positive;  // keys with distinct scores above 0
  int zero;      // keys scoring exactly 0; the rest score below 0
};

}  // namespace

int main() {
  hipStream_t stream = nullptr;
  HIPC(hipStreamCreate(&stream));
  auto* q = DevAlloc<float>(kRows * kHeads * kDim);
  auto* w = DevAlloc<float>(kRows * kHeads);
  auto* keys = DevAlloc<__half>(std::size_t{kKeys} * kDim);
  auto* score = DevAlloc<float>(kScoreFloats);
  auto* sel = DevAlloc<std::int32_t>(kRows * kTopK);
  auto* count = DevAlloc<std::int32_t>(kRows);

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

  int failures = 0;
  const int pos0 = kKeys - kRows;
  // The filters leave one list of up to 6144 keys in LDS and scan the
  // candidates in memory beyond it; ties up to 4096 are sorted.
  const Case cases[] = {
      {"no ties at the pivot", 20000, 30000},
      {"one tie taken", 2047, kKeys - 2047},
      {"most of the context tied", 1500, kKeys - 1500},
      {"every key tied", 0, kKeys},
      {"4000 ties", 1000, 4000},
      {"5000 ties", 1000, 5000},
      {"5000 ties, 100 above", 100, 5000},
      {"pivot below 0", 500, 1000},
  };
  for (const Case& c : cases) {
    std::vector<_Float16> hk(std::size_t{kKeys} * kDim, 0);
    for (int i = 0; i < kKeys; ++i) {
      const int p = place[i];
      // 1..2048 * 2^k: F16-exact, distinct within each octave.
      const float v = std::ldexp(1.0f + (p % 1024) / 1024.0f, p / 1024 % 12);
      if (p < c.positive)
        hk[std::size_t(i) * kDim] = static_cast<_Float16>(v);
      else if (p >= c.positive + c.zero)
        hk[std::size_t(i) * kDim + 1] = static_cast<_Float16>(v);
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
