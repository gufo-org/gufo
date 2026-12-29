// Check the narrow Q8 projection against the existing wide-index kernel.
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/families/qwen/kernels/small_batch_gemm.hpp"
#include "tests/support/doctest.hpp"

namespace {
using gufo::hip::Q8_0Block;
using gufo::hip::SmallBatchQ8_0ExactFp32VecGEMMKernel;

void Hip(hipError_t error) {
  if (error != hipSuccess)
    throw std::runtime_error(hipGetErrorString(error));
}

template<typename T>
class Device {
public:
  explicit Device(std::size_t count) {
    Hip(hipMalloc(&data_, count * sizeof(T)));
  }
  ~Device() { (void)hipFree(data_); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  T* Get() const { return data_; }

private:
  T* data_{};
};

__global__ void Initialize(Q8_0Block* weights, float* input, std::size_t blocks,
                           std::size_t inputs, int seed) {
  const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < blocks) {
    weights[i].d = __float2half(0.001F + float((i + seed) % 100) * 0.0001F);
    for (int j = 0; j < 32; ++j)
      weights[i].qs[j] =
          static_cast<std::int8_t>((i * 17 + j * 31 + seed * 13) % 255 - 127);
  }
  if (i < inputs)
    input[i] = float(int((i * 13 + seed * 7) % 201) - 100) * 0.013F;
}

void CheckShape(std::size_t m) {
  constexpr std::size_t k = 5120;
  constexpr std::size_t batch = 8;
  const std::size_t blocks = m * (k / 32);
  const std::size_t outputs = batch * m;
  const std::size_t inputs = batch * k;
  Device<Q8_0Block> weights(blocks);
  Device<float> input(inputs), wide(outputs), narrow(outputs);
  std::vector<float> expected(outputs), actual(outputs);
  for (int seed = 0; seed < 3; ++seed) {
    Initialize<<<(blocks + 255) / 256, 256>>>(weights.Get(), input.Get(),
                                              blocks, inputs, seed);
    Hip(hipGetLastError());
    const unsigned grid = static_cast<unsigned>((m + 31) / 32);
    SmallBatchQ8_0ExactFp32VecGEMMKernel<16, 8, 2, false>
        <<<grid, 512>>>(weights.Get(), input.Get(), wide.Get(), m, k);
    Hip(hipGetLastError());
    SmallBatchQ8_0ExactFp32VecGEMMKernel<16, 8, 2, true>
        <<<grid, 512>>>(weights.Get(), input.Get(), narrow.Get(), m, k);
    Hip(hipGetLastError());
    Hip(hipMemcpy(expected.data(), wide.Get(), outputs * sizeof(float),
                  hipMemcpyDeviceToHost));
    Hip(hipMemcpy(actual.data(), narrow.Get(), outputs * sizeof(float),
                  hipMemcpyDeviceToHost));
    for (std::size_t i = 0; i < outputs; ++i) {
      if (std::memcmp(&expected[i], &actual[i], sizeof(float)) != 0)
        throw std::runtime_error(
            "Q8 narrow indexing changed an output for m=" + std::to_string(m) +
            ", seed=" + std::to_string(seed));
    }
  }
}
}  // namespace

TEST_CASE("narrow Q8 indexing matches wide indexing") {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0)
    std::exit(77);
  for (std::size_t m : {1024, 5120, 6144, 10240, 12288})
    CheckShape(m);
}
