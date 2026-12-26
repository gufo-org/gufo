// Checks three kernels that put a maximum and then a sum into the same shared
// slot, in several processes at once. No model is needed. Sharing the GPU is the
// point: a missing barrier between reading the maximum and storing the sum
// shows only when a workgroup's waves drift apart.
// On a Strix Halo with nothing else running, 10 of 10 runs found each of the
// three without its barrier.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <future>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include "src/families/qwen/kernels/ops.hpp"
// Two of the kernels are private to their files.
#include "src/families/qwen/kernels/attention_batched.hip"
#include "src/families/qwen/kernels/sample.hip"
#include "src/platform/os/os_info.hpp"
#include "src/platform/os/process.hpp"
#include "src/runtime/hip/hip_utils.hpp"
#include "tests/support/self_command.hpp"

namespace {

template<typename T>
class Device {
public:
  explicit Device(std::size_t count) : count_(count) {
    HIP_CHECK(hipMalloc(&data_, count * sizeof(T)));
    HIP_CHECK(hipMemset(data_, 0, count * sizeof(T)));
  }
  explicit Device(const std::vector<T>& values) : Device(values.size()) {
    HIP_CHECK(hipMemcpy(data_, values.data(), count_ * sizeof(T),
                        hipMemcpyHostToDevice));
  }
  ~Device() { gufo::hip::LogCleanupError(hipFree(data_)); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;

  T* get() const { return data_; }
  std::vector<T> Read() const {
    std::vector<T> values(count_);
    HIP_CHECK(hipMemcpy(values.data(), data_, count_ * sizeof(T),
                        hipMemcpyDeviceToHost));
    return values;
  }

private:
  T* data_{};
  std::size_t count_;
};

/// CausalSoftmaxKernel. Equal scores that add up to one stay as they are, so
/// every launch has the same right answer; a workgroup with waves that took
/// another maximum gives unequal ones.
std::size_t WrongSoftmaxRows() {
  constexpr std::size_t kVisible = 256;
  constexpr unsigned kRows = 32;
  constexpr std::size_t kLaunches = 1000;
  constexpr int kRounds = 80;
  constexpr float kWeight = 1.0F / kVisible;
  const std::vector<float> weights(kLaunches * kRows * kVisible, kWeight);
  const Device<float> scores(weights);
  std::size_t wrong = 0;
  for (int round = 0; round < kRounds; ++round) {
    for (std::size_t launch = 0; launch < kLaunches; ++launch) {
      gufo::hip::CausalSoftmaxKernel<<<dim3(1, kRows), 256>>>(
          scores.get() + launch * kRows * kVisible, kVisible - 1, 1, kVisible,
          kVisible);
    }
    const auto got = scores.Read();
    for (std::size_t row = 0; row < kLaunches * kRows; ++row) {
      const auto* first = got.data() + row * kVisible;
      wrong += std::all_of(first, first + kVisible, [](float weight) {
        return std::abs(weight - kWeight) <= 1.0e-3F * kWeight;
      }) ? 0 : 1;
    }
  }
  return wrong;
}

/// AttentionHalfKernel. Every key gives the same score, so the answer is the
/// mean of the values: zero, as the first wave's positions weigh against the
/// others. A wave that took another maximum tips the balance.
std::size_t WrongDecodeHeads() {
  constexpr std::uint32_t kPositions = 64;
  constexpr std::uint32_t kHeadDim = 32;
  constexpr std::uint32_t kHeads = 32;
  constexpr std::size_t kLaunches = 1000;
  constexpr int kRounds = 80;
  std::vector<__half> values(kPositions * kHeadDim);
  for (std::size_t i = 0; i < values.size(); ++i)
    values[i] = __float2half(i / kHeadDim < kPositions / 2 ? 1.0F : -1.0F);
  const Device<float> query(std::vector<float>(kHeads * kHeadDim, 1.0F));
  const Device<__half> keys(
      std::vector<__half>(values.size(), __float2half(1.0F)));
  const Device<__half> value_cache(values);
  const Device<float> output(kLaunches * kHeads * kHeadDim);
  std::size_t wrong = 0;
  for (int round = 0; round < kRounds; ++round) {
    for (std::size_t launch = 0; launch < kLaunches; ++launch) {
      gufo::hip::LaunchAttention(
          query.get(), nullptr, nullptr, nullptr, nullptr, nullptr, keys.get(),
          value_cache.get(), output.get() + launch * kHeads * kHeadDim, 0,
          kPositions - 1, kPositions, kHeads, 1, kHeadDim, nullptr, nullptr,
          true);
    }
    const auto got = output.Read();
    for (std::size_t head = 0; head < kLaunches * kHeads; ++head)
      wrong += std::abs(got[head * kHeadDim]) <= 1.0e-3F ? 0 : 1;
  }
  return wrong;
}

/// LinearSpeculativeSamplingKernel. The sampler launches one workgroup, which
/// has the GPU's caches for itself; here many at once make the same draw. The
/// draft has half of the target's mass and is accepted. A workgroup with waves
/// that took another maximum rejects it, and writes its token after the others
/// are done. With four tokens the first wave has none to weigh, and reaches the
/// slot as early as it can.
std::size_t WrongDraws() {
  constexpr std::size_t kVocabulary = 4;
  constexpr std::size_t kLaunches = 40000;
  constexpr unsigned kGroups = 32;
  constexpr std::uint32_t kDraft = kVocabulary - 1;
  std::vector<float> logits(kVocabulary, 8.0F);
  logits[kDraft] += std::log(static_cast<float>(kVocabulary - 1));
  std::vector<float> draft(kVocabulary);
  draft[kDraft] = 1.0F;
  const Device<float> target(logits), draft_probabilities(draft);
  const Device<std::uint32_t> tokens(kLaunches), accepted(kLaunches);
  for (std::size_t launch = 0; launch < kLaunches; ++launch) {
    gufo::hip::LinearSpeculativeSamplingKernel<<<kGroups, 256>>>(
        target.get(), tokens.get() + launch, accepted.get() + launch,
        kVocabulary, 1.0F, 0.0F, kDraft, 1.0F, draft_probabilities.get(), 0.49, 0.5);
  }
  std::size_t wrong = 0;
  const auto got = tokens.Read();
  const auto answers = accepted.Read();
  for (std::size_t launch = 0; launch < kLaunches; ++launch)
    wrong += got[launch] == kDraft && answers[launch] == 1 ? 0 : 1;
  return wrong;
}

struct Case {
  std::string_view name;
  std::size_t (*wrong)();
  /// More find the fault more often, until the GPU has too much to do.
  std::size_t processes;
};
constexpr std::array kCases{Case{"batched-softmax", WrongSoftmaxRows, 8},
                            Case{"decode-attention", WrongDecodeHeads, 5},
                            Case{"speculative-draw", WrongDraws, 8}};

int RunCase(const Case& test) {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0)
    return 77;
  const std::size_t wrong = test.wrong();
  std::cout << std::string(test.name) + " wrong=" + std::to_string(wrong) +
                   '\n';
  return wrong == 0 ? 0 : 1;
}

/// Runs the case in its processes at once; returns 0, 1 or 77 as they do.
int RunTogether(const std::vector<std::string>& self, const Case& test) {
  std::vector<std::future<int>> processes;
  for (std::size_t index = 0; index < test.processes; ++index) {
    processes.push_back(std::async(std::launch::async, [&] {
      std::vector<std::string> arguments(self.begin() + 1, self.end());
      arguments.emplace_back(test.name);
      std::string error;
      const int status =
          gufo::platform::RunInherited(self.front().c_str(), arguments, &error);
      if (!error.empty())
        std::cerr << error + '\n';
      return status;
    }));
  }
  int result = 0;
  for (auto& process : processes) {
    const int status = process.get();
    if (status != 0 && result != 1)
      result = status == 77 ? 77 : 1;
  }
  return result;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2) {
    for (const auto& test : kCases) {
      if (test.name == argv[1])
        return RunCase(test);
    }
    std::cerr << "usage: qwen_reduction_barrier_ops_test [case]\n";
    return 2;
  }
  std::vector<std::string> self = gufo::testing::SelfCommand(argc);
  if (self.empty())  // No /proc, so no bundle loader either.
    self.push_back(gufo::platform::ExecutablePath().string());
  int result = 0;
  for (const auto& test : kCases) {
    const int status = RunTogether(self, test);
    if (status == 77) {
      std::cerr << "SKIP qwen_reduction_barrier_ops_test: no HIP device\n";
      return 77;
    }
    if (status != 0) {
      std::cerr << "FAIL " << test.name << ": results differ from the host's\n";
      result = 1;
    }
  }
  return result;
}
