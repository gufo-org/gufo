// The head's matrix product against the same chain of fused F32 products
// on the host, bit for bit, and against F64 sums, for few and for many rows.
// With the argument `time` it reports the speed instead. Needs a GPU.
#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/clef_2/hip/kernels.hpp"

namespace {

namespace hip = gufo::models::clef_2::hip;

constexpr int kSkipped = 77;
constexpr std::size_t kGuard = 64;
constexpr float kGuardValue = 12345.0F;
/// Rows of a launch that takes the kernel for few rows.
constexpr int kFewRows = 8;

void Check(hipError_t error, const char* what) {
  if (error != hipSuccess)
    throw std::runtime_error(std::string(what) + ": " +
                             hipGetErrorString(error));
}

std::uint32_t Mix(std::uint32_t value) {
  value *= 2654435761U;
  value ^= value >> 16;
  value *= 2246822519U;
  return value ^ (value >> 13);
}

float Uniform(std::uint32_t index) {
  return static_cast<float>(Mix(index) / 4294967296.0 * 2 - 1);
}

template<typename T>
struct Device {
  T* data{nullptr};
  explicit Device(const std::vector<T>& host) {
    Check(hipMalloc(reinterpret_cast<void**>(&data), host.size() * sizeof(T)),
          "allocation");
    Set(host);
  }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  ~Device() { (void)hipFree(data); }
  void Set(const std::vector<T>& host) {
    Check(hipMemcpy(data, host.data(), host.size() * sizeof(T),
                    hipMemcpyHostToDevice),
          "upload");
  }
  std::vector<T> Get(std::size_t count) {
    std::vector<T> host(count);
    Check(
        hipMemcpy(host.data(), data, count * sizeof(T), hipMemcpyDeviceToHost),
        "download");
    return host;
  }
};

bool Compare(int outputs, int columns, int rows, bool biased, bool time,
             hip::Output output = hip::Output::kStore) {
  const auto count = static_cast<std::size_t>(outputs) * columns;
  std::vector<std::int8_t> values(count);
  for (std::uint32_t i = 0; i < count; ++i)
    values[i] = static_cast<std::int8_t>(Mix(i + 17));
  std::vector<float> scales(count / hip::kQ8Block), bias(outputs),
      in(static_cast<std::size_t>(rows) * columns);
  for (std::uint32_t i = 0; i < scales.size(); ++i)
    scales[i] = 0.001F * (1.5F + Uniform(i + 5));
  for (std::uint32_t i = 0; i < bias.size(); ++i)
    bias[i] = Uniform(i + 9);
  for (std::uint32_t i = 0; i < in.size(); ++i)
    in[i] = Uniform(i) * static_cast<float>(1 + i / columns % 7);
  Device values_d(values);
  Device scales_d(scales), bias_d(bias), in_d(in);
  const auto size = static_cast<std::size_t>(rows) * outputs;
  const std::vector<float> guard(size + kGuard, kGuardValue);
  Device whole(guard), sliced(guard);
  const hip::Matrix matrix{values_d.data, scales_d.data,
                           biased ? bias_d.data : nullptr, outputs, columns};
  const auto run = [&](float* out, int slice) {
    for (int at = 0; at < rows; at += slice)
      Check(hip::Multiply(matrix,
                          in_d.data + static_cast<std::size_t>(at) * columns,
                          out + static_cast<std::size_t>(at) * outputs,
                          std::min(slice, rows - at), output, nullptr),
            "launch");
    Check(hipDeviceSynchronize(), "run");
  };
  const auto name = std::to_string(outputs) + " x " + std::to_string(columns) +
                    ", " + std::to_string(rows) + " rows";
  if (time) {
    double best = 1e9;
    for (int i = 0; i < 9; ++i) {
      const auto start = std::chrono::steady_clock::now();
      run(whole.data, rows);
      best = std::min(best, std::chrono::duration<double>(
                                std::chrono::steady_clock::now() - start)
                                .count());
    }
    std::cout << name << ": " << best * 1e3 << " ms, "
              << 2e-12 * static_cast<double>(count) * rows / best
              << " TFLOPS\n";
    return true;
  }
  run(whole.data, rows);
  run(sliced.data, kFewRows);
  const auto a = whole.Get(guard.size()), b = sliced.Get(guard.size());
  if (std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0) {
    std::cerr << "FAIL: " << name << ": the bits depend on the row count\n";
    return false;
  }
  if (!std::equal(a.begin() + static_cast<std::ptrdiff_t>(size), a.end(),
                  guard.begin())) {
    std::cerr << "FAIL: " << name << ": wrote past the last row\n";
    return false;
  }
  // The defined order: one chain of fused F32 products over the columns, then
  // the bias. Beside it the exact sum, within a rounding of every partial sum.
  double worst = 0;
  for (int row = 0; row < rows; row += std::max(1, rows / 37)) {
    for (int o = 0; o < outputs; o += 5) {
      double sum = biased ? bias[o] : 0, magnitude = std::abs(sum);
      float chain = 0;
      for (int k = 0; k < columns; ++k) {
        const auto i = static_cast<std::size_t>(o) * columns + k;
        const float x = in[static_cast<std::size_t>(row) * columns + k];
        const float scale = scales[i / hip::kQ8Block];
        const float weight = scale * static_cast<float>(values[i]);
        chain = std::fma(x, weight, chain);
        const double product = static_cast<double>(scale) * values[i] * x;
        sum += product;
        magnitude += std::abs(product);
      }
      if (biased)
        chain += bias[o];
      if (output == hip::Output::kAdd) {
        chain += kGuardValue;
        sum += kGuardValue;
        magnitude += kGuardValue;
      }
      const float got = a[static_cast<std::size_t>(row) * outputs + o];
      if (got != chain) {
        std::cerr << "FAIL: " << name << ": row " << row << " output " << o
                  << " is " << got << ", the host's chain " << chain << '\n';
        return false;
      }
      worst = std::max(
          worst, std::abs(sum - got) / (magnitude * (columns + 3) * 0x1p-24));
    }
  }
  std::cout << name << ": same bits; error " << worst << " of its bound\n";
  if (!(worst <= 1)) {
    std::cerr << "FAIL: " << name << ": differs from the F64 sum\n";
    return false;
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::cout << "skipped: needs a GPU\n";
    return kSkipped;
  }
  const bool time = argc > 1 && std::string(argv[1]) == "time";
  try {
    bool ok = true;
    // Hidden rows, memory rows, and the feed-forward and scorer matrices.
    for (const int rows : {1, 7, 9, 33, 64, 128, 257, 579, 2048})
      ok = Compare(1024, 2048, rows, false, time) && ok;
    for (const int rows : {1, 32, 48, 49, 579, 2047, 7525})
      ok = Compare(1024, 1024, rows, true, time) && ok;
    for (const int rows : {1, 40, 300})
      ok = Compare(4096, 1024, rows, true, time) && ok;
    for (const int rows : {2, 300})
      ok = Compare(1024, 4096, rows, true, time) && ok;
    for (const int rows : {3, 300})
      ok = Compare(1024, 1024, rows, true, time, hip::Output::kAdd) && ok;
    return ok ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
}
