// Q8_0 matrices packed as FP8 levels (ds41_q8_levels.hpp) against the Q8_0
// matrices themselves: every kernel that takes both must return the same bits,
// and the decoder must have one for every row count.
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "ds41_v41.h"
#include "v41_dspark.h"

namespace {

constexpr int kQ8 = 8, kLevels = DS41_V41_Q8_LEVELS;
constexpr uint32_t kMaxTokens = 140;

void Check(bool ok, const std::string& what) {
  if (!ok)
    throw std::runtime_error(what);
}

void Hip(hipError_t error) {
  Check(error == hipSuccess, hipGetErrorString(error));
}

class Buffer {
public:
  explicit Buffer(uint64_t bytes) : bytes_(bytes) {
    Hip(hipMalloc(&data_, bytes));
    Hip(hipMemset(data_, 0, bytes));
  }
  template<typename T>
  explicit Buffer(const std::vector<T>& host)
      : Buffer(host.size() * sizeof(T)) {
    Hip(hipMemcpy(data_, host.data(), bytes_, hipMemcpyHostToDevice));
  }
  ~Buffer() { (void)hipFree(data_); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;

  void* data() const { return data_; }
  float* floats() const { return static_cast<float*>(data_); }
  template<typename T>
  std::vector<T> Read(uint64_t count) const {
    std::vector<T> host(count);
    Hip(hipMemcpy(host.data(), data_, count * sizeof(T),
                  hipMemcpyDeviceToHost));
    return host;
  }

private:
  void* data_ = nullptr;
  uint64_t bytes_;
};

// round(127 v / max) for v = a / 8 * 2^-octave and max = b / 8, in integers.
// The one tie, 63.5, went down for the maxima 11 / 8 and 15 / 8: the Q8_0
// quantizer multiplies by the reciprocal of max / 127, both rounded.
int Quantize(int a, int octave, int b) {
  const int64_t twice = 254 * a, unit = static_cast<int64_t>(b) << octave;
  const int64_t q = (twice + unit) / (2 * unit);
  const bool tie = (twice + unit) % (2 * unit) == 0;
  return static_cast<int>(tie && (b == 11 || b == 15) ? q - 1 : q);
}

// Q8_0 blocks of FP8 weights; every 97th is zero.
std::vector<uint8_t> Fp8Matrix(std::mt19937& rng, uint32_t m, uint32_t k) {
  std::vector<uint8_t> blocks(static_cast<uint64_t>(m) * k / 32 * 34);
  for (uint64_t i = 0; i < blocks.size() / 34; ++i) {
    if (i % 97 == 0)
      continue;
    uint8_t* block = &blocks[i * 34];
    const int b = 8 + static_cast<int>(rng() % 8);
    const float max = std::ldexp(static_cast<float>(b) / 8,
                                 static_cast<int>(rng() % 15) - 12);
    const auto scale = static_cast<_Float16>(max / 127.0f);
    std::memcpy(block, &scale, sizeof(scale));
    const uint32_t largest = rng() % 32;
    for (uint32_t v = 0; v < 32; ++v) {
      const int octave = v == largest ? 0 : static_cast<int>(rng() % 9);
      const int a = v == largest  ? b
                    : octave == 0 ? 8 + static_cast<int>(rng() % (b - 7))
                                  : 8 + static_cast<int>(rng() % 8);
      const int q = Quantize(a, octave, b);
      block[2 + v] = static_cast<uint8_t>(rng() & 1 ? -q : q);
    }
  }
  return blocks;
}

struct Pair {
  Buffer q8, levels;
  explicit Pair(const std::vector<uint8_t>& blocks, uint32_t m, uint32_t k)
      : q8(blocks), levels(blocks) {
    uint64_t bytes = 0;
    Check(ds41_v41_pack_q8_0(levels.data(), m, k, &bytes) == 1,
          "an FP8 matrix did not pack");
    Check(bytes % m == 0 && bytes * 34 <= blocks.size() * 29,
          "the packed matrix has another size");
  }
};

// launch(type, output) must return 0 and the same `count` floats for both.
template<typename Launch>
void Same(const std::string& what, uint64_t count, Launch&& launch) {
  std::vector<uint32_t> results[2];
  for (const int type : {kQ8, kLevels}) {
    Buffer out(count * sizeof(float));
    Check(launch(type, out.floats()) == 0, what + ": launch failed");
    results[type == kLevels] = out.Read<uint32_t>(count);
  }
  Check(results[0] == results[1], what + ": results differ");
  uint64_t zeros = 0;
  for (const uint32_t bits : results[0])
    zeros += bits == 0;
  Check(zeros < count / 4, what + ": no results");
}

void TestShape(std::mt19937& rng, const Buffer& x, uint32_t m, uint32_t k,
               int slices) {
  const Pair w(Fp8Matrix(rng, m, k), m, k), up(Fp8Matrix(rng, m, k), m, k);
  const auto of = [](const Pair& pair, int type) {
    return type == kQ8 ? pair.q8.data() : pair.levels.data();
  };
  const std::string shape = std::to_string(m) + " x " + std::to_string(k);
  for (const uint32_t n : {1u, 2u, 3u, 4u, 6u, 7u, 8u, 16u}) {
    const std::string at = shape + ", " + std::to_string(n) + " tokens, ";
    Same(at + "gemv", static_cast<uint64_t>(n) * m, [&](int type, float* y) {
      return ds41_v41_gemv(type, of(w, type), x.floats(), y, m, k, 0, slices, n,
                           k, m);
    });
    Same(at + "swiglu", static_cast<uint64_t>(n) * m, [&](int type, float* y) {
      return ds41_v41_gemv_swiglu(type, of(w, type), of(up, type), x.floats(),
                                  y, m, k, 10.0f, slices, n);
    });
    Same(at + "pair", 2ull * n * m, [&](int type, float* y) {
      return ds41_v41_gemv_pair(type, of(w, type), y, m, of(up, type),
                                y + static_cast<uint64_t>(n) * m, m, x.floats(),
                                k, slices, n);
    });
  }
  for (const uint32_t n : {9u, 16u, 64u, kMaxTokens})
    Same(shape + ", " + std::to_string(n) + " tokens, dense",
         static_cast<uint64_t>(n) * m, [&](int type, float* y) {
           return ds41_v41_dense_f16(type, of(w, type), x.floats(), y, m, n, k,
                                     1, 0);
         });
}

// The two matvecs of one launch: attn_output_a's groups, then attn_output_b.
void TestChain(std::mt19937& rng, const Buffer& x) {
  constexpr uint32_t kA = 1024, kIn = 512, kB = 256;
  const Pair a(Fp8Matrix(rng, kA, kIn), kA, kIn),
      b(Fp8Matrix(rng, kB, kA), kB, kA);
  Same("chain", kA + kB, [&](int type, float* y) {
    const bool q8 = type == kQ8;
    return ds41_v41_gemv_chain(
        type, q8 ? a.q8.data() : a.levels.data(), nullptr, 0.0f, x.floats(), y,
        kA, kIn, 256, 8, q8 ? b.q8.data() : b.levels.data(), y + kA, kB, 8);
  });
}

// The decoder's choice of kernel, in decode batches and in prompt passes of
// every width around the limits between its kernels. A prompt pass of 7-8 rows
// runs Q8_0 on a Q8_1 kernel that packed matrices do not have: they keep the
// arithmetic of a decode batch.
void TestDecoderRows(std::mt19937& rng, const Buffer& x, uint32_t m,
                     uint32_t k) {
  const Pair w(Fp8Matrix(rng, m, k), m, k);
  const std::string shape = std::to_string(m) + " x " + std::to_string(k);
  const auto run = [&](int type, uint32_t n, bool prompt) {
    const uint64_t count = static_cast<uint64_t>(n) * m;
    const Buffer out(count * sizeof(float));
    Check(ds41_v41_linear(type, type == kQ8 ? w.q8.data() : w.levels.data(), m,
                          k, x.floats(), out.floats(), n, prompt),
          shape + ", " + std::to_string(n) + " rows of type " +
              std::to_string(type) + (prompt ? ", prompt" : ", decode") +
              ": no kernel");
    return out.Read<uint32_t>(count);
  };
  for (uint32_t n = 1; n <= 20; ++n) {
    const std::string at = shape + ", " + std::to_string(n) + " rows, ";
    const auto decode = run(kLevels, n, false), prompt = run(kLevels, n, true);
    Check(decode == run(kQ8, n, false), at + "decode: results differ");
    Check(prompt == (n == 7 || n == 8 ? decode : run(kQ8, n, true)),
          at + "prompt: results differ");
  }
}

// One value that no FP8 weight gives keeps the whole matrix as it was.
void TestOtherValues(std::mt19937& rng) {
  constexpr uint32_t m = 128, k = 1024;
  std::vector<uint8_t> blocks = Fp8Matrix(rng, m, k);
  uint8_t* last = &blocks[blocks.size() - 34];
  const auto scale = static_cast<_Float16>(1.0f / 127.0f);
  std::memcpy(last, &scale, sizeof(scale));
  last[2] = 127;
  last[3] = 126;
  const Buffer w(blocks);
  uint64_t bytes = 0;
  Check(ds41_v41_pack_q8_0(w.data(), m, k, &bytes) == 0,
        "a matrix with another value packed");
  Check(w.Read<uint8_t>(blocks.size()) == blocks,
        "a matrix that does not pack changed");
}

}  // namespace

int main() {
  try {
    std::mt19937 rng(20261227);
    std::normal_distribution<float> normal;
    std::vector<float> activations(static_cast<uint64_t>(kMaxTokens) * 4096);
    for (float& value : activations)
      value = normal(rng);
    const Buffer x(activations);
    // Rows evenly packed, and rows with a gap (4096 values: 3584 bytes).
    TestShape(rng, x, 256, 1280, 4);
    TestShape(rng, x, 384, 2304, 4);
    TestShape(rng, x, 128, 4096, 8);
    TestShape(rng, x, 128, 768, 2);
    TestShape(rng, x, 128, 512, 1);
    TestChain(rng, x);
    TestDecoderRows(rng, x, 256, 1280);
    TestDecoderRows(rng, x, 512, 4096);
    TestOtherValues(rng);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return 1;
  }
  std::puts("PASS: packed Q8_0 matrices");
  return 0;
}
