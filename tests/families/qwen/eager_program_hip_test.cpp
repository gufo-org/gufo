// The decode and the prompt program with random weights, no model needed. A
// launch whose workgroups wait too long stops and the next one continues;
// wherever that happens, the results are those of one undisturbed launch.

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "src/families/qwen/eager/decode_program.hpp"
#include "src/families/qwen/eager/packed_rows.hpp"
#include "src/families/qwen/eager/program_run.hpp"
#include "src/families/qwen/eager/prompt_program.hpp"

namespace {

namespace eager = gufo::qwen::eager;

constexpr std::size_t kHidden = 2048;
constexpr std::size_t kWide = 6144;
constexpr std::size_t kLayers = 2;
constexpr std::size_t kKeyHeads = 8;
constexpr std::size_t kHeadDim = 128;
constexpr std::uint32_t kCapacity = 64;
constexpr std::uint32_t kPosition = 20;
constexpr std::size_t kCacheValues = kLayers * kKeyHeads * kCapacity * kHeadDim;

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

/// FP32 values that BF16 holds exactly.
std::vector<float> RandomValues(std::size_t count, unsigned seed) {
  std::minstd_rand random(seed);
  std::vector<float> values(count);
  for (float& value : values)
    value = std::bit_cast<float>(
        std::bit_cast<std::uint32_t>(
            (static_cast<float>(random() % 2001U) - 1000.0F) * 1.0e-3F) &
        0xFFFF0000U);
  return values;
}

struct Result {
  std::vector<std::uint32_t> hidden;
  std::vector<std::uint16_t> normalized;
  std::vector<std::uint32_t> keys;
  std::vector<std::uint32_t> values;
  std::uint32_t launches{0};

  [[nodiscard]] bool Same(const Result& other) const {
    return hidden == other.hidden && normalized == other.normalized &&
           keys == other.keys && values == other.values;
  }
};

/// Two sequences' caches and the rows of a pass.
struct Buffers {
  DeviceArray<float> hidden{std::vector<float>(24 * kHidden)};
  DeviceArray<float> keys{std::vector<float>(2 * kCacheValues)};
  DeviceArray<float> values{std::vector<float>(2 * kCacheValues)};
};

template<typename Program>
bool Start(Program& program, const Buffers& buffers, std::uint32_t rows) {
  // The first sequence has the odd row.
  const std::array<std::uint32_t, 2> tokens{(rows + 1) / 2, rows / 2};
  if constexpr (std::is_same_v<Program, eager::DecodeProgram>) {
    std::vector<eager::DecodeRow> list;
    for (std::size_t s = 0; s < tokens.size(); ++s)
      for (std::uint32_t t = 0; t < tokens[s]; ++t)
        list.push_back({.keys = buffers.keys.get() + (s * kCacheValues),
                        .values = buffers.values.get() + (s * kCacheValues),
                        .capacity = kCapacity,
                        .position = kPosition + t});
    return program.Launch(buffers.hidden.get(), list, nullptr);
  } else {
    std::vector<eager::PromptSpan> list;
    for (std::size_t s = 0; s < tokens.size(); ++s)
      if (tokens[s] != 0)
        list.push_back({.keys = buffers.keys.get() + (s * kCacheValues),
                        .values = buffers.values.get() + (s * kCacheValues),
                        .capacity = kCapacity,
                        .position = kPosition,
                        .tokens = tokens[s]});
    return program.Launch(buffers.hidden.get(), list, nullptr);
  }
}

template<typename Program>
Result Run(Program& program, Buffers& buffers, std::uint32_t rows,
           const eager::ProgramLimits& limits) {
  buffers.hidden.Write(RandomValues(24 * kHidden, 11));
  buffers.keys.Write(RandomValues(2 * kCacheValues, 12));
  buffers.values.Write(RandomValues(2 * kCacheValues, 13));
  program.set_limits(limits);
  Check(Start(program, buffers, rows), "the program must cover the rows");
  do {
    Check(hipStreamSynchronize(nullptr) == hipSuccess, "run");
  } while (program.Continue(nullptr));
  return {
      .hidden = Read<std::uint32_t>(buffers.hidden.get(), rows * kHidden),
      .normalized = Read<std::uint16_t>(program.normalized(), rows * kHidden),
      .keys = Read<std::uint32_t>(buffers.keys.get(), 2 * kCacheValues),
      .values = Read<std::uint32_t>(buffers.values.get(), 2 * kCacheValues),
      .launches = program.launches()};
}

template<typename Program>
void CheckProgram(const eager::DecodeProgramSource& source,
                  std::span<const std::uint32_t> row_counts,
                  std::string_view name) {
  Program program;
  Check(program.Create(source, nullptr), "create the program");
  Buffers buffers;
  std::uint32_t most = 0;
  for (const std::uint32_t rows : row_counts) {
    const std::string at =
        std::string(name) + ", " + std::to_string(rows) + " rows: ";
    const Result whole = Run(program, buffers, rows, {.polls = ~0U});
    Check(whole.launches == 1, at + "without a limit one launch is enough");
    const auto check = [&](const eager::ProgramLimits& limits) {
      const Result result = Run(program, buffers, rows, limits);
      Check(result.Same(whole), at + "polls " + std::to_string(limits.polls) +
                                    ", delay " + std::to_string(limits.delay) +
                                    ": other bits");
      most = std::max(most, result.launches);
      return result.launches;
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
  // Too many launches are an error, and the next run is undisturbed.
  const std::uint32_t rows = row_counts.back();
  bool threw = false;
  try {
    (void)Run(program, buffers, rows, {.polls = 0, .max_launches = 1});
  } catch (const std::runtime_error&) {
    threw = true;
  }
  Check(threw, std::string(name) + ": launches must have a limit");
  Check(Run(program, buffers, rows, {})
            .Same(Run(program, buffers, rows, {.polls = ~0U})),
        std::string(name) + ": a failed run must leave nothing behind");
  std::cout << name << ": up to " << most << " launches, same bits\n";
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::cerr << "SKIP qwen_eager_program_hip_test: no HIP device\n";
    return 77;
  }
  const DeviceArray query(RandomWeights(kHidden * kHidden, 1));
  const DeviceArray key(RandomWeights(kHidden * kHidden / 2, 2));
  const DeviceArray value(RandomWeights(kHidden * kHidden / 2, 3));
  const DeviceArray output(RandomWeights(kHidden * kHidden, 4));
  const DeviceArray gate(RandomWeights(kWide * kHidden, 5));
  const DeviceArray up(RandomWeights(kWide * kHidden, 6));
  const DeviceArray down(RandomWeights(kHidden * kWide, 7));
  const DeviceArray ones(std::vector<float>(kHidden, 1.0F));
  const std::array<eager::PackedSource, 7> sources{
      eager::PackedSource{query.get(), kHidden, kHidden},
      eager::PackedSource{key.get(), kHidden / 2, kHidden},
      eager::PackedSource{value.get(), kHidden / 2, kHidden},
      eager::PackedSource{output.get(), kHidden, kHidden},
      eager::PackedSource{gate.get(), kWide, kHidden},
      eager::PackedSource{up.get(), kWide, kHidden},
      eager::PackedSource{down.get(), kHidden, kWide}};
  eager::PackedWeights packed;
  Check(packed.Pack(sources, nullptr), "pack the weights");
  const auto matrix = [&](const DeviceArray<std::uint16_t>& weights) {
    const eager::PackedMatrix* found = packed.Find(weights.get());
    Check(found != nullptr, "find a packed matrix");
    return *found;
  };
  const std::vector<eager::DecodeProgramLayer> layers(kLayers,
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
  const eager::DecodeProgramSource source{.layers = layers,
                                          .final_norm = ones.get(),
                                          .hidden_size = kHidden,
                                          .intermediate_size = kWide,
                                          .num_attention_heads = 2 * kKeyHeads,
                                          .num_key_value_heads = kKeyHeads,
                                          .head_dim = kHeadDim,
                                          .positions = kCapacity,
                                          .rope_theta = 1.0e6F,
                                          .epsilon = 1.0e-6F};
  // One of each kernel.
  CheckProgram<eager::DecodeProgram>(
      source, std::array<std::uint32_t, 6>{1, 2, 3, 4, 5, 8}, "decode program");
  CheckProgram<eager::PromptProgram>(
      source, std::array<std::uint32_t, 5>{7, 12, 16, 20, 24},
      "prompt program");
  std::cout << "PASS qwen_eager_program_hip_test\n";
  return 0;
}
