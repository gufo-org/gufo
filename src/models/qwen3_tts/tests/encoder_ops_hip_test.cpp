// Checks the speech encoder's layer norm row by row against the host, in eight
// processes at once. No model is needed. Sharing the GPU is the point: a
// missing barrier in the kernel shows only when a workgroup's waves drift
// apart, and a process that has the GPU for itself passed without it. On a
// Strix Halo with nothing else running, eight processes find it in every run,
// three with 512 columns almost never.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <future>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/qwen3_tts/hip/encoder_support.hpp"
#include "src/models/qwen3_tts/hip/speech_decoder_ops.hpp"
#include "src/platform/os/os_info.hpp"
#include "src/platform/os/process.hpp"
#include "tests/support/self_command.hpp"

namespace qwen3_tts_hip = gufo::models::qwen3_tts::hip;

namespace {

void Check(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAIL qwen3_tts_encoder_ops_hip_test: " << message << '\n';
    std::exit(1);
  }
}

void RequireHip(hipError_t status, std::string_view operation) {
  Check(status == hipSuccess, operation);
}

/// Rows whose mean is far from zero: a workgroup that takes another value for
/// the mean misses the expected row by far more than rounding.
void TestLayerNorm() {
  constexpr std::size_t kRows = 65536;
  constexpr std::size_t kColumns = 256;
  constexpr std::size_t kElements = kRows * kColumns;
  constexpr float kEpsilon = 1.0e-5F;
  constexpr int kRounds = 40;

  std::vector<float> input(kElements);
  std::vector<float> expected(kElements);
  for (std::size_t row = 0; row < kRows; ++row) {
    double sum = 0.0;
    double squares = 0.0;
    for (std::size_t column = 0; column < kColumns; ++column) {
      const float value =
          3.0F + static_cast<float>((row * 31 + column * 17) % 257) / 128.0F;
      input[row * kColumns + column] = value;
      sum += value;
    }
    const double mean = sum / kColumns;
    for (std::size_t column = 0; column < kColumns; ++column) {
      const double centered = input[row * kColumns + column] - mean;
      squares += centered * centered;
    }
    const double inverse = 1.0 / std::sqrt(squares / kColumns + kEpsilon);
    for (std::size_t column = 0; column < kColumns; ++column) {
      const std::size_t index = row * kColumns + column;
      expected[index] = static_cast<float>((input[index] - mean) * inverse);
    }
  }
  const std::vector<float> ones(kColumns, 1.0F);
  const std::vector<float> zeros(kColumns, 0.0F);

  qwen3_tts_hip::EncoderDeviceBuffer<float> source(kElements);
  qwen3_tts_hip::EncoderDeviceBuffer<float> output(kElements);
  qwen3_tts_hip::EncoderDeviceBuffer<float> weight(kColumns);
  qwen3_tts_hip::EncoderDeviceBuffer<float> bias(kColumns);
  const auto upload = [](float* target, const std::vector<float>& values) {
    RequireHip(hipMemcpy(target, values.data(), values.size() * sizeof(float),
                         hipMemcpyHostToDevice),
               "upload");
  };
  upload(source.get(), input);
  upload(weight.get(), ones);
  upload(bias.get(), zeros);

  hipStream_t stream = nullptr;
  RequireHip(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "stream");
  std::vector<float> actual(kElements);
  std::size_t wrong_rows = 0;
  float maximum_error = 0.0F;
  for (int round = 0; round < kRounds; ++round) {
    qwen3_tts_hip::LaunchLayerNorm(source.get(), weight.get(), bias.get(),
                                   output.get(), kRows, kColumns, kEpsilon,
                                   stream);
    RequireHip(
        hipMemcpyAsync(actual.data(), output.get(), kElements * sizeof(float),
                       hipMemcpyDeviceToHost, stream),
        "download");
    RequireHip(hipStreamSynchronize(stream), "synchronize");
    for (std::size_t row = 0; row < kRows; ++row) {
      float error = 0.0F;
      for (std::size_t column = 0; column < kColumns; ++column) {
        const std::size_t index = row * kColumns + column;
        error = std::max(error, std::abs(actual[index] - expected[index]));
      }
      wrong_rows += error > 1.0e-3F ? 1 : 0;
      maximum_error = std::max(maximum_error, error);
    }
  }
  RequireHip(hipStreamDestroy(stream), "stream");
  std::cout << "layer_norm rows=" << kRows * kRounds << " wrong=" << wrong_rows
            << " maximum_error=" << maximum_error << '\n';
  Check(wrong_rows == 0, "layer norm rows differ from the host's");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string_view(argv[1]) == "layer-norm") {
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
      return 77;
    }
    TestLayerNorm();
    return 0;
  }
  Check(argc == 1, "usage: encoder_ops_hip_test");
  std::vector<std::string> self = gufo::testing::SelfCommand(argc);
  if (self.empty()) {  // No /proc, so no bundle loader either.
    self.push_back(gufo::platform::ExecutablePath().string());
  }
  constexpr std::size_t kProcesses = 8;
  std::vector<std::future<int>> processes;
  for (std::size_t index = 0; index < kProcesses; ++index) {
    processes.push_back(std::async(std::launch::async, [&self] {
      std::vector<std::string> arguments(self.begin() + 1, self.end());
      arguments.emplace_back("layer-norm");
      std::string error;
      const int status =
          gufo::platform::RunInherited(self.front().c_str(), arguments, &error);
      if (!error.empty()) {
        std::cerr << error + '\n';
      }
      return status;
    }));
  }
  bool skipped = false;
  bool passed = true;
  for (std::future<int>& process : processes) {
    const int status = process.get();
    skipped = skipped || status == 77;
    passed = passed && status == 0;
  }
  if (skipped) {
    std::cerr << "SKIP qwen3_tts_encoder_ops_hip_test: no HIP device\n";
    return 77;
  }
  Check(passed, "the layer norm check failed in a process");
  std::cout << "PASS qwen3_tts_encoder_ops_hip_test\n";
  return 0;
}
