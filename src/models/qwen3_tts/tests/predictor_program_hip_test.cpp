// The code predictor's program with random weights, no model needed. A launch
// whose workgroups wait too long stops and the next one continues; wherever
// that happens, the codes and the residuals of the last pass are those of one
// undisturbed launch.

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "src/families/qwen/eager/eager_ops.hpp"
#include "src/families/qwen/eager/packed_rows.hpp"
#include "src/families/qwen/eager/program_run.hpp"
#include "src/models/qwen3_tts/hip/predictor_program.hpp"

namespace {

namespace tts = gufo::models::qwen3_tts::hip;
namespace eager = gufo::qwen::eager;

constexpr std::size_t kHidden = 1024;
constexpr std::size_t kWide = 3072;
constexpr std::size_t kQueryRows = 2048;
constexpr std::size_t kVocabulary = 2048;
constexpr std::size_t kPasses = 4;
constexpr std::size_t kFrames = tts::kPredictorProgramMaxFrames;

void Check(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << "\n";
    std::exit(1);
  }
}

template<typename Value>
class DeviceArray {
public:
  explicit DeviceArray(const std::vector<Value>& values)
      : size_(values.size()) {
    Check(hipMalloc(&data_, size_ * sizeof(Value)) == hipSuccess, "allocate");
    Write(values);
  }
  ~DeviceArray() { (void)hipFree(data_); }
  DeviceArray(const DeviceArray&) = delete;
  DeviceArray& operator=(const DeviceArray&) = delete;

  void Write(const std::vector<Value>& values) {
    Check(hipMemcpy(data_, values.data(), size_ * sizeof(Value),
                    hipMemcpyHostToDevice) == hipSuccess,
          "upload");
  }
  [[nodiscard]] Value* get() const { return data_; }

private:
  Value* data_{nullptr};
  std::size_t size_;
};

/// The bits of `count` values on the device.
template<typename Bits>
std::vector<Bits> Read(const void* data, std::size_t count) {
  std::vector<Bits> values(count);
  Check(hipMemcpy(values.data(), data, count * sizeof(Bits),
                  hipMemcpyDeviceToHost) == hipSuccess,
        "download");
  return values;
}

std::vector<std::uint16_t> RandomWeights(std::size_t count, unsigned seed) {
  std::minstd_rand random(seed);
  std::vector<std::uint16_t> weights(count);
  for (std::uint16_t& weight : weights) {
    const float value =
        (static_cast<float>(random() % 2001U) - 1000.0F) * 3.0e-5F;
    weight =
        static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(value) >> 16U);
  }
  return weights;
}

std::vector<float> RandomValues(std::size_t count, unsigned seed) {
  std::minstd_rand random(seed);
  std::vector<float> values(count);
  for (float& value : values)
    value = (static_cast<float>(random() % 2001U) - 1000.0F) * 1.0e-3F;
  return values;
}

struct Result {
  std::vector<std::uint32_t> codes;
  /// The bits of the residual rows that the passes leave in the input's place.
  std::vector<std::uint32_t> hidden;

  bool operator==(const Result&) const = default;
};

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::cerr << "SKIP qwen3_tts_predictor_program_hip_test: no HIP device\n";
    return 77;
  }
  const DeviceArray query(RandomWeights(kQueryRows * kHidden, 1));
  const DeviceArray key(RandomWeights(kHidden * kHidden, 2));
  const DeviceArray value(RandomWeights(kHidden * kHidden, 3));
  const DeviceArray output(RandomWeights(kHidden * kQueryRows, 4));
  const DeviceArray gate(RandomWeights(kWide * kHidden, 5));
  const DeviceArray up(RandomWeights(kWide * kHidden, 6));
  const DeviceArray down(RandomWeights(kHidden * kWide, 7));
  const DeviceArray head(RandomWeights(kVocabulary * kHidden, 8));
  const DeviceArray embedding(RandomWeights(kVocabulary * kHidden, 9));
  const DeviceArray ones(std::vector<float>(kHidden, 1.0F));
  const std::array<eager::PackedSource, 8> sources{
      eager::PackedSource{query.get(), kQueryRows, kHidden},
      eager::PackedSource{key.get(), kHidden, kHidden},
      eager::PackedSource{value.get(), kHidden, kHidden},
      eager::PackedSource{output.get(), kHidden, kQueryRows},
      eager::PackedSource{gate.get(), kWide, kHidden},
      eager::PackedSource{up.get(), kWide, kHidden},
      eager::PackedSource{down.get(), kHidden, kWide},
      eager::PackedSource{head.get(), kVocabulary, kHidden}};
  eager::PackedWeights packed;
  Check(packed.Pack(sources, nullptr), "pack the weights");
  const auto matrix = [&](const DeviceArray<std::uint16_t>& weights) {
    const eager::PackedMatrix* found = packed.Find(weights.get());
    Check(found != nullptr, "find a packed matrix");
    return *found;
  };
  const std::vector<eager::DecodeProgramLayer> layers(2,
                                                      {.query = matrix(query),
                                                       .key = matrix(key),
                                                       .value = matrix(value),
                                                       .output = matrix(output),
                                                       .gate = matrix(gate),
                                                       .up = matrix(up),
                                                       .down = matrix(down),
                                                       .input_norm = ones.get(),
                                                       .post_norm = ones.get(),
                                                       .query_norm = ones.get(),
                                                       .key_norm = ones.get()});
  const std::vector<eager::PackedMatrix> heads(kPasses, matrix(head));
  const std::vector<const void*> embeddings(kPasses - 1, embedding.get());
  // Sampling with a wide choice: a code shows any change of the logits.
  const DeviceArray params(std::vector<eager::PredictorSampleParams>(
      kFrames, {.top_k = 0, .top_p = 1.0F, .temperature = 1.0F, .sample = 1}));
  std::vector<double> draws(kFrames * kPasses);
  std::minstd_rand random(10);
  for (double& draw : draws)
    draw = static_cast<double>(random() % 100000U) / 100000.0;
  const DeviceArray uniforms(draws);
  const std::vector<std::uint32_t> no_codes(kFrames * (kPasses + 1));
  DeviceArray codes(no_codes);
  DeviceArray nonfinite(std::vector<std::uint32_t>(1));

  tts::PredictorProgram program;
  Check(program.Create({.layers = layers,
                        .heads = heads,
                        .embeddings = embeddings,
                        .final_norm = ones.get(),
                        .vocab_size = kVocabulary,
                        .hidden_size = kHidden,
                        .intermediate_size = kWide,
                        .num_attention_heads = 16,
                        .num_key_value_heads = 8,
                        .head_dim = 128,
                        .rope_theta = 1.0e6F,
                        .epsilon = 1.0e-6F,
                        .params = params.get(),
                        .uniforms = uniforms.get(),
                        .codes = codes.get(),
                        .nonfinite = nonfinite.get()},
                       nullptr),
        "create the program");
  std::uint32_t most = 0;
  for (const std::uint32_t frames : {1U, 2U, 3U, 4U, 6U, 8U}) {
    const std::string at = std::to_string(frames) + " frames: ";
    const auto run = [&](const eager::ProgramLimits& limits) {
      codes.Write(no_codes);
      const std::vector<float> inputs = RandomValues(2 * frames * kHidden, 11);
      Check(hipMemcpy(program.input(), inputs.data(),
                      inputs.size() * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            "upload the inputs");
      program.set_limits(limits);
      program.Launch(frames, nullptr);
      do {
        Check(hipStreamSynchronize(nullptr) == hipSuccess, "run");
      } while (program.Continue(nullptr));
      Check(Read<std::uint32_t>(nonfinite.get(), 1).front() == 0,
            at + "finite logits");
      most = std::max(most, program.launches());
      return Result{
          .codes = Read<std::uint32_t>(codes.get(), no_codes.size()),
          .hidden = Read<std::uint32_t>(program.input(), inputs.size())};
    };
    const Result whole = run({.polls = ~0U});
    Check(program.launches() == 1, at + "without a limit one launch is enough");
    Check(whole.codes != no_codes, at + "codes must be selected");
    const auto check = [&](const eager::ProgramLimits& limits) {
      Check(run(limits) == whole,
            at + "polls " + std::to_string(limits.polls) + ", delay " +
                std::to_string(limits.delay) + ": other bits");
      return program.launches();
    };
    Check(check({.polls = 0, .max_launches = ~0U}) > 1,
          at + "without polls a launch must have stopped");
    check({.polls = 1, .max_launches = ~0U});
    const std::uint32_t usual = check({});
    // The first workgroup returns late: 0.6 ms before and after its waits.
    check({.polls = 0, .delay = 200, .max_launches = ~0U});
    check({.polls = 64, .delay = 200, .max_launches = ~0U});
    std::cout << at << usual << " launch(es) with the usual limit\n";
  }
  std::cout << "PASS qwen3_tts_predictor_program_hip_test, up to " << most
            << " launches\n";
  return 0;
}
