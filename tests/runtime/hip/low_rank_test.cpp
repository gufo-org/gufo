#include "src/runtime/lora/low_rank.hpp"

#include <hip/hip_fp16.h>

#include <stdexcept>
#include <vector>

#include "tests/support/hip_device_buffer.hpp"

namespace {
using gufo::test::DeviceBuffer;

void CheckIndexed() {
  const std::vector<float> input{1, 2, 3, 4, 4, 3, 2, 1, 1, 1, 1, 1};
  const std::vector<float> initial{10, 11, 12, 13, 14, 15};
  DeviceBuffer<float> a({1, 0, 0, 0, 0, 1, 0, 0}), b({2, -1, -2, 4});
  DeviceBuffer<int> experts({1, -1, 0}), compact_to_pair({2, 0, 1});
  DeviceBuffer<float> weights({0.5F, 1, 2});
  const gufo::hip::LowRankRoutes routes{experts.data(), weights.data(),
                                        compact_to_pair.data()};

  // Expert 1 takes input[1][1] = 3, expert 0 takes input[0][0] = 1.
  // The inactive middle pair keeps both of its original outputs.
  const std::vector<float> expected{4, 23, 12, 13, 22, 11};
  DeviceBuffer<float> x(input), y(initial);
  gufo::hip::LaunchIndexedLowRankAdd(x.data(), a.data(), b.data(), 2, y.data(),
                                     3, 4, 2, 1, routes, nullptr);
  if (y.CopyToHost() != expected)
    throw std::runtime_error("incorrect indexed F32 update");

  DeviceBuffer<__half> x16(std::vector<__half>(input.begin(), input.end()));
  DeviceBuffer<__half> y16(std::vector<__half>(initial.begin(), initial.end()));
  gufo::hip::LaunchIndexedLowRankAddFp16(x16.data(), a.data(), b.data(), 2,
                                         y16.data(), 3, 4, 2, 1, routes,
                                         nullptr);
  const auto half = y16.CopyToHost();
  if (std::vector<float>(half.begin(), half.end()) != expected)
    throw std::runtime_error("incorrect indexed F16 update");
}

void CheckEmbedding() {
  DeviceBuffer<int> tokens({2, 0});
  DeviceBuffer<float> a({1, 2, 8, 8, -2, 3}), b({1, 2, -1, 3});
  DeviceBuffer<float> y({10, 11, 12, 13});
  gufo::hip::LaunchEmbeddingLowRankAdd(tokens.data(), a.data(), b.data(), 0.5F,
                                       y.data(), 2, 2, 2, nullptr);
  if (y.CopyToHost() != std::vector<float>{12, 16.5F, 14.5F, 15.5F})
    throw std::runtime_error("incorrect embedding update");
}
}  // namespace

int main() {
  CheckIndexed();
  CheckEmbedding();
}
