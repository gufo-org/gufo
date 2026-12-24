// The shared BF16 kernels against the arithmetic they promise, bit for bit: the
// tiled GEMMs against one sum per lane, the packed GEMVs and the attention
// against the kernels for one matrix or token, and the decoder programs against
// the dispatches of each layer.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <iostream>
#include <iterator>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/families/qwen/eager/causal_attention.hpp"
#include "src/families/qwen/eager/decode_program.hpp"
#include "src/families/qwen/eager/eager_ops.hpp"
#include "src/families/qwen/eager/packed_rows.hpp"
#include "src/families/qwen/eager/prompt_program.hpp"
#include "src/families/qwen/eager/tiled_gemm.hpp"

namespace {

using namespace gufo::qwen::eager;

void Check(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

void Hip(hipError_t error) {
  if (error != hipSuccess)
    throw std::runtime_error(hipGetErrorString(error));
}

template<typename T>
class Device {
public:
  explicit Device(std::size_t count) : count_(count) {
    Hip(hipMalloc(&data_, count * sizeof(T)));
    Hip(hipMemset(data_, 0, count * sizeof(T)));
  }
  explicit Device(const std::vector<T>& values) : Device(values.size()) {
    Write(values);
  }
  Device(Device&& other) noexcept
      : data_(std::exchange(other.data_, nullptr)), count_(other.count_) {}
  Device(const Device&) = delete;
  ~Device() { (void)hipFree(data_); }

  void Write(const std::vector<T>& values) {
    Hip(hipMemcpy(data_, values.data(), values.size() * sizeof(T),
                  hipMemcpyHostToDevice));
  }
  [[nodiscard]] std::vector<T> Read(std::size_t count) const {
    Check(count <= count_, "read past a device buffer");
    std::vector<T> values(count);
    Hip(hipMemcpy(values.data(), data_, count * sizeof(T),
                  hipMemcpyDeviceToHost));
    return values;
  }
  [[nodiscard]] T* get() const { return data_; }

private:
  T* data_{nullptr};
  std::size_t count_;
};

float Widen(std::uint16_t value) {
  return std::bit_cast<float>(static_cast<std::uint32_t>(value) << 16U);
}

std::uint16_t Round(float value) {
  const auto bits = std::bit_cast<std::uint32_t>(value);
  return static_cast<std::uint16_t>((bits + 0x7FFFU + ((bits >> 16U) & 1U)) >>
                                    16U);
}

float Rounded(float value) {
  return Widen(Round(value));
}

std::mt19937 generator(7);

std::vector<std::uint16_t> Random(std::size_t count, float scale) {
  std::normal_distribution<float> normal(0.0F, scale);
  std::vector<std::uint16_t> values(count);
  for (auto& value : values)
    value = Round(normal(generator));
  return values;
}

std::vector<float> RandomFloats(std::size_t count, float mean, float scale) {
  std::vector<float> values(count);
  std::ranges::transform(Random(count, scale), values.begin(), [=](auto value) {
    return Rounded(mean + Widen(value));
  });
  return values;
}

template<typename T>
void CheckEqual(const std::vector<T>& left, const std::vector<T>& right,
                const std::string& what) {
  Check(
      left.size() == right.size() &&
          std::memcmp(left.data(), right.data(), left.size() * sizeof(T)) == 0,
      what);
}

struct Sample {
  std::uint32_t token;
  std::uint32_t row;
};

/// The products of `samples` as `TiledGemmOrder::kPairs` sums them. The
/// instruction rounds in a way of its own, so there is no formula for the CPU.
__global__ void SumPairsKernel(const std::uint32_t* inputs,
                               const std::uint32_t* weights,
                               const Sample* samples, float* output,
                               std::uint32_t pairs, std::uint32_t starts) {
  const std::uint32_t at = (blockIdx.x * blockDim.x) + threadIdx.x;
  const Sample sample = samples[at];
  const std::uint32_t start = sample.token / 16 % starts * 64;
  float sum = 0.0F;
  for (std::uint32_t i = 0; i < pairs; ++i) {
    const std::uint32_t pair = (start + i) % pairs;
    asm("v_dot2_f32_bf16 %0, %1, %2, %0"
        : "+v"(sum)
        : "v"(inputs[(sample.token * pairs) + pair]),
          "v"(weights[(sample.row * pairs) + pair]));
  }
  output[at] = sum;
}

/// The columns a sum can start at, in steps of 128 columns of each part.
std::size_t Starts(std::size_t columns, std::size_t parts) {
  return std::min<std::size_t>(std::bit_floor(columns / (128 * parts)), 32);
}

/// The product of one token and row as an order of single columns sums it.
float SumSingles(const std::uint16_t* input, const std::uint16_t* weights,
                 std::size_t columns, std::size_t row, TiledGemmOrder order) {
  const std::size_t parts = order == TiledGemmOrder::kSinglesOfThree ? 3 : 1;
  const std::size_t start =
      row / (parts == 3 ? 128 : 64) % Starts(columns, parts) * 128 * parts;
  std::array<float, 3> sums{};
  for (std::size_t i = 0; i < columns; ++i) {
    const std::size_t column = (start + i) % columns;
    float& sum = sums.at(column / 16 % parts);
    sum = std::fma(Widen(input[column]), Widen(weights[column]), sum);
  }
  return parts == 3 ? (sums[0] + sums[1]) + sums[2] : sums[0];
}

void CheckTiledGemms(hipStream_t stream) {
  constexpr std::size_t kSamples = 512;
  struct Shape {
    std::vector<std::size_t> rows;
    std::size_t columns;
  };
  const std::vector<Shape> shapes{{{2048, 1024, 1024}, 2048},
                                  {{6144, 6144}, 2048},
                                  {{2048}, 6144},
                                  {{1024, 1024, 1024}, 1024},
                                  {{4096}, 1024}};
  for (const Shape& shape : shapes) {
    std::vector<std::vector<std::uint16_t>> weights;
    std::deque<Device<std::uint16_t>> device;
    std::deque<Device<std::uint16_t>> row_major;
    std::vector<PackedSource> sources;
    std::size_t total = 0;
    for (const std::size_t rows : shape.rows) {
      weights.push_back(Random(rows * shape.columns, 0.02F));
      device.emplace_back(weights.back());
      row_major.emplace_back(weights.back());
      sources.push_back({device.back().get(), rows, shape.columns});
      total += rows;
    }
    TiledWeights tiled;
    Check(tiled.Tile(sources, stream), "tile the weights");
    for (const std::size_t tokens : {1, 17, 40, 64, 100, 208, 534}) {
      const std::vector<std::uint16_t> inputs =
          Random(TiledGemmTokenCapacity(tokens) * shape.columns, 1.0F);
      const Device<std::uint16_t> input(inputs);
      std::vector<TiledGemmOrder> orders{TiledGemmOrder::kPairs};
      if (shape.columns > 1024 && tokens <= 208)
        orders.push_back(TiledGemmSingles(tokens));
      for (const TiledGemmOrder order : orders) {
        const std::string what =
            std::to_string(total) + "x" + std::to_string(shape.columns) +
            " tiled GEMM of " + std::to_string(tokens) + " tokens in order " +
            std::to_string(static_cast<int>(order));
        const Device<float> output(tokens * total);
        std::vector<TiledProduct> products;
        std::size_t offset = 0;
        for (std::size_t i = 0; i < sources.size(); ++i) {
          products.push_back(
              {device[i].get(), output.get() + offset, shape.rows[i]});
          offset += tokens * shape.rows[i];
        }
        Check(LaunchTiledGemm(products, input.get(), tokens, shape.columns,
                              order, stream),
              what + " is not covered");
        Hip(hipStreamSynchronize(stream));
        const std::vector<float> values = output.Read(tokens * total);
        offset = 0;
        for (std::size_t i = 0; i < sources.size(); ++i) {
          const std::size_t rows = shape.rows[i];
          std::vector<Sample> samples(kSamples);
          for (Sample& sample : samples)
            sample = {static_cast<std::uint32_t>(generator() % tokens),
                      static_cast<std::uint32_t>(generator() % rows)};
          std::vector<float> expected(kSamples);
          if (order == TiledGemmOrder::kPairs) {
            const Device<Sample> chosen(samples);
            const Device<float> sums(kSamples);
            SumPairsKernel<<<kSamples / 32, 32, 0, stream>>>(
                reinterpret_cast<const std::uint32_t*>(input.get()),
                reinterpret_cast<const std::uint32_t*>(row_major[i].get()),
                chosen.get(), sums.get(),
                static_cast<std::uint32_t>(shape.columns / 2),
                static_cast<std::uint32_t>(Starts(shape.columns, 1)));
            Hip(hipStreamSynchronize(stream));
            expected = sums.Read(kSamples);
          } else {
            std::ranges::transform(
                samples, expected.begin(), [&](const Sample& sample) {
                  return SumSingles(
                      inputs.data() + sample.token * shape.columns,
                      weights[i].data() + sample.row * shape.columns,
                      shape.columns, sample.row, order);
                });
          }
          std::vector<float> actual(kSamples);
          std::ranges::transform(
              samples, actual.begin(), [&](const Sample& sample) {
                return values[offset + sample.token * rows + sample.row];
              });
          CheckEqual(actual, expected, what + " differs");
          offset += tokens * rows;
        }
        if (order != TiledGemmOrder::kPairs || shape.rows.size() != 2)
          continue;
        const Device<std::uint16_t> gated(tokens * shape.rows[0]);
        if (!LaunchTiledSwiGLU(device[0].get(), device[1].get(), input.get(),
                               gated.get(), tokens, shape.rows[0],
                               shape.columns, stream)) {
          Check(tokens < 192, "SwiGLU of a long prompt is not covered");
          continue;
        }
        const Device<std::uint16_t> separate(tokens * shape.rows[0]);
        LaunchBfloat16SwiGlu(products[0].output, products[1].output, nullptr,
                             separate.get(), tokens * shape.rows[0], stream);
        Hip(hipStreamSynchronize(stream));
        CheckEqual(gated.Read(tokens * shape.rows[0]),
                   separate.Read(tokens * shape.rows[0]),
                   what + " differs with SwiGLU");
      }
    }
  }
}

/// The rows of a packed matrix, and that it matches no matrix but its own.
void CheckPackedRows(const PackedWeights& packed, const PackedSource& source,
                     hipStream_t stream) {
  const PackedMatrix& matrix = *packed.Find(source.weights_bfloat16);
  const std::size_t count = source.rows * source.columns;
  std::vector<std::uint16_t> weights(count);
  Hip(hipMemcpy(weights.data(), source.weights_bfloat16, count * 2,
                hipMemcpyDeviceToHost));

  const std::vector<std::uint32_t> ids{
      0, static_cast<std::uint32_t>(source.rows - 1), 17, 17, 300};
  std::vector<float> expected;
  for (const std::uint32_t id : ids) {
    const auto row =
        weights.begin() + static_cast<std::ptrdiff_t>(id * source.columns);
    std::transform(row, row + static_cast<std::ptrdiff_t>(source.columns),
                   std::back_inserter(expected), Widen);
  }
  const Device<std::uint32_t> device_ids(ids);
  const Device<float> output(expected.size());
  LaunchPackedRowLookup(matrix, device_ids.get(), output.get(), ids.size(),
                        source.columns, stream);
  Hip(hipStreamSynchronize(stream));
  CheckEqual(output.Read(expected.size()), expected, "packed rows differ");

  Check(packed.Matches(matrix, source, stream), "a copy matches its matrix");
  // One bit of a weight, in the last row and among the escapes.
  for (const std::size_t at : {count - 1, std::size_t{997}}) {
    std::vector<std::uint16_t> changed = weights;
    changed[at] ^= 1U;
    const Device<std::uint16_t> other(changed);
    Check(!packed.Matches(matrix, {other.get(), source.rows, source.columns},
                          stream),
          "a copy matches a different matrix");
  }
}

void CheckPackedGemvs(hipStream_t stream) {
  for (const std::size_t columns : {1024, 2048, 3072, 6144}) {
    const std::array<std::size_t, 3> rows{1024, 512, 512};
    std::vector<Device<std::uint16_t>> device;
    std::vector<PackedSource> sources;
    for (const std::size_t count : rows) {
      std::vector<std::uint16_t> weights = Random(count * columns, 0.02F);
      // Zeros and weights far below the largest of their row are escapes.
      for (std::size_t i = 0; i < weights.size(); i += 997)
        weights[i] = i % 2 == 0 ? 0U : Round(Widen(weights[i]) * 0x1p-20F);
      device.emplace_back(weights);
      sources.push_back({device.back().get(), count, columns});
    }
    PackedWeights packed;
    Check(packed.Pack(sources, stream), "pack the weights");
    CheckPackedRows(packed, sources[1], stream);
    for (const std::size_t batch : {1, 2, 3, 5, 8}) {
      const std::string what = std::to_string(columns) + " column GEMV of " +
                               std::to_string(batch) + " vectors";
      const Device<std::uint16_t> input(Random(batch * columns, 1.0F));
      const Device<float> output(batch * 2048);
      const Device<float> expected(batch * 2048);
      std::array<PackedGemvGroup, 3> groups;
      std::size_t offset = 0;
      for (std::size_t i = 0; i < rows.size(); ++i) {
        const PackedMatrix* const matrix = packed.Find(device[i].get());
        Check(matrix != nullptr, "find a packed matrix");
        groups.at(i) = {*matrix, output.get() + offset, rows.at(i)};
        Check(LaunchBfloat16Gemv(device[i].get(), input.get(),
                                 expected.get() + offset, batch, rows.at(i),
                                 columns, stream),
              what + " has no reference");
        offset += batch * rows.at(i);
      }
      Check(LaunchPackedGemv(groups, input.get(), batch, columns,
                             PackedOrder::kEightWaves, stream),
            what + " is not covered");
      Hip(hipStreamSynchronize(stream));
      CheckEqual(output.Read(batch * 2048), expected.Read(batch * 2048),
                 what + " differs");
    }
  }
}

void CheckCausalAttention(hipStream_t stream) {
  constexpr std::size_t kCapacity = 1200;
  constexpr std::size_t kValues = 8 * kCapacity * 128;
  const Device<float> keys(RandomFloats(kValues, 0.0F, 0.2F));
  const Device<float> values(RandomFloats(kValues, 0.0F, 1.0F));
  const std::vector<std::vector<CausalSpan>> cases{
      {{keys.get(), values.get(), kCapacity, 0, 1}},
      {{keys.get(), values.get(), kCapacity, 61, 5}},
      {{keys.get(), values.get(), kCapacity, 0, 70}},
      {{keys.get(), values.get(), kCapacity, 1100, 3}},
      {{keys.get(), values.get(), kCapacity, 0, 534}},
      {{keys.get(), values.get(), kCapacity, 40, 9},
       {keys.get(), values.get(), kCapacity, 0, 33},
       {keys.get(), values.get(), kCapacity, 700, 1}}};
  for (const auto& spans : cases) {
    std::size_t tokens = 0;
    for (const CausalSpan& span : spans)
      tokens += span.tokens;
    const std::string what =
        "attention of " + std::to_string(tokens) + " tokens";
    const std::size_t count = tokens * 2048;
    const Device<float> query(RandomFloats(count, 0.0F, 1.0F));
    const Device<std::uint16_t> output(count);
    const Device<std::uint16_t> expected(count);
    std::size_t offset = 0;
    for (const CausalSpan& span : spans) {
      LaunchBfloat16Attention(query.get() + offset, nullptr, nullptr,
                              keys.get(), values.get(), expected.get() + offset,
                              0, span.position, span.tokens, kCapacity, 16, 8,
                              128, stream, true);
      offset += span.tokens * std::size_t{2048};
    }
    Check(LaunchCausalAttention(query.get(), nullptr, output.get(), spans, 16,
                                8, 128, stream),
          what + " is not covered");
    Hip(hipStreamSynchronize(stream));
    CheckEqual(output.Read(count), expected.Read(count), what + " differs");
  }
}

/// A decoder of the speech models' shape and the dispatches of its layers.
class Decoder {
public:
  static constexpr std::size_t kLayers = 3;
  static constexpr std::size_t kHidden = 2048;
  static constexpr std::size_t kFfn = 6144;
  static constexpr std::size_t kKeyValue = 1024;
  static constexpr std::uint32_t kCapacity = 512;
  static constexpr std::size_t kCache = kLayers * 8 * kCapacity * 128;
  static constexpr std::size_t kSequences = 4;
  static constexpr float kEpsilon = 1e-6F;
  static constexpr float kTheta = 1e6F;

  struct Tokens {
    std::size_t sequence;
    std::uint32_t position;
    std::uint32_t count;
  };

  struct Caches {
    Device<float> keys;
    Device<float> values;
  };

  explicit Decoder(hipStream_t stream) : stream_(stream) {
    const std::array<std::pair<std::size_t, std::size_t>, 7> shapes{
        {{kHidden, kHidden},
         {kKeyValue, kHidden},
         {kKeyValue, kHidden},
         {kHidden, kHidden},
         {kFfn, kHidden},
         {kFfn, kHidden},
         {kHidden, kFfn}}};
    for (std::size_t layer = 0; layer < kLayers; ++layer) {
      for (const auto& [rows, columns] : shapes) {
        weights_.emplace_back(Random(rows * columns, 0.03F));
        sources_.push_back({weights_.back().get(), rows, columns});
      }
      for (const std::size_t count :
           {kHidden, kHidden, std::size_t{128}, std::size_t{128}})
        norms_.emplace_back(RandomFloats(count, 1.0F, 0.1F));
    }
    norms_.emplace_back(RandomFloats(kHidden, 1.0F, 0.1F));
    Check(packed_.Pack(sources_, stream), "pack the decoder");
    Check(tiled_.Tile(sources_, stream), "tile the decoder");
    for (std::size_t layer = 0; layer < kLayers; ++layer) {
      const auto matrix = [&](std::size_t index) {
        return *packed_.Find(Weights(layer, index));
      };
      layers_.push_back({matrix(0), matrix(1), matrix(2), matrix(3), matrix(4),
                         matrix(5), matrix(6), Norm(layer, 0), Norm(layer, 1),
                         Norm(layer, 2), Norm(layer, 3)});
    }
  }

  [[nodiscard]] DecodeProgramSource Source(PackedOrder order) const {
    return {.layers = layers_,
            .final_norm = norms_.back().get(),
            .order = order,
            .hidden_size = kHidden,
            .intermediate_size = kFfn,
            .num_attention_heads = 16,
            .num_key_value_heads = 8,
            .head_dim = 128,
            .positions = kCapacity,
            .rope_theta = kTheta,
            .epsilon = kEpsilon};
  }

  /// Runs the layers as dispatches, with the prompt GEMMs if `prompt`.
  void Run(float* hidden, const std::vector<Tokens>& spans, bool prompt,
           PackedOrder order, const Caches& caches) {
    std::size_t tokens = 0;
    for (const Tokens& span : spans)
      tokens += span.count;
    const auto multiply = [&](std::size_t layer, std::size_t index,
                              const std::uint16_t* input, float* output) {
      const PackedSource& source = sources_[layer * 7 + index];
      if (prompt) {
        const TiledProduct product{source.weights_bfloat16, output,
                                   source.rows};
        Check(LaunchTiledGemm(std::span(&product, 1), input, tokens,
                              source.columns, TiledGemmOrder::kSinglesOfThree,
                              stream_),
              "launch a reference GEMM");
        return;
      }
      const PackedGemvGroup group{*packed_.Find(source.weights_bfloat16),
                                  output, source.rows};
      Check(LaunchPackedGemv(std::span(&group, 1), input, tokens,
                             source.columns, order, stream_),
            "launch a reference GEMV");
    };
    LaunchBfloat16ResidualAddRMSNorm(hidden, nullptr, Norm(0, 0),
                                     scratch_.get(), tokens, kHidden, kEpsilon,
                                     stream_);
    for (std::size_t layer = 0; layer < kLayers; ++layer) {
      multiply(layer, 0, scratch_.get(), query_.get());
      multiply(layer, 1, scratch_.get(), key_.get());
      multiply(layer, 2, scratch_.get(), value_.get());
      std::vector<CausalSpan> attention;
      std::size_t first = 0;
      for (const Tokens& span : spans) {
        float* const keys = caches.keys.get() + span.sequence * kCache;
        float* const values = caches.values.get() + span.sequence * kCache;
        Check(
            LaunchBfloat16QkNormRoPE(
                query_.get() + first * kHidden, key_.get() + first * kKeyValue,
                value_.get() + first * kKeyValue, Norm(layer, 2),
                Norm(layer, 3), span.count, 16, 8, 128, span.position, kTheta,
                kEpsilon, keys, values, static_cast<std::uint32_t>(layer),
                kCapacity, stream_),
            "launch the reference rotation");
        const std::size_t offset = layer * 8 * kCapacity * 128;
        attention.push_back({keys + offset, values + offset, kCapacity,
                             span.position, span.count});
        first += span.count;
      }
      Check(LaunchCausalAttention(query_.get(), nullptr, scratch_.get(),
                                  attention, 16, 8, 128, stream_),
            "launch the reference attention");
      multiply(layer, 3, scratch_.get(), update_.get());
      LaunchBfloat16ResidualAddRMSNorm(hidden, update_.get(), Norm(layer, 1),
                                       scratch_.get(), tokens, kHidden,
                                       kEpsilon, stream_);
      multiply(layer, 4, scratch_.get(), gate_.get());
      multiply(layer, 5, scratch_.get(), up_.get());
      LaunchBfloat16SwiGlu(gate_.get(), up_.get(), nullptr, activated_.get(),
                           tokens * kFfn, stream_);
      multiply(layer, 6, activated_.get(), update_.get());
      LaunchBfloat16ResidualAddRMSNorm(
          hidden, update_.get(),
          layer + 1 < kLayers ? Norm(layer + 1, 0) : norms_.back().get(),
          scratch_.get(), tokens, kHidden, kEpsilon, stream_);
    }
  }

  [[nodiscard]] const std::uint16_t* normalized() const {
    return scratch_.get();
  }

private:
  static constexpr std::size_t kMaxTokens = 64;

  [[nodiscard]] const std::uint16_t* Weights(std::size_t layer,
                                             std::size_t index) const {
    return weights_[layer * 7 + index].get();
  }
  [[nodiscard]] const float* Norm(std::size_t layer, std::size_t index) const {
    return norms_[layer * 4 + index].get();
  }

  hipStream_t stream_;
  std::deque<Device<std::uint16_t>> weights_;
  std::deque<Device<float>> norms_;
  std::vector<PackedSource> sources_;
  std::vector<DecodeProgramLayer> layers_;
  PackedWeights packed_;
  TiledWeights tiled_;
  Device<std::uint16_t> scratch_{kMaxTokens * kHidden};
  Device<std::uint16_t> activated_{kMaxTokens * kFfn};
  Device<float> query_{kMaxTokens * kHidden};
  Device<float> key_{kMaxTokens * kKeyValue};
  Device<float> value_{kMaxTokens * kKeyValue};
  Device<float> update_{kMaxTokens * kHidden};
  Device<float> gate_{kMaxTokens * kFfn};
  Device<float> up_{kMaxTokens * kFfn};
};

/// Runs `launch(hidden, caches, spans)`, which returns the final norm, and the
/// decoder's dispatches from the same state.
template<typename Launch>
void CheckProgram(Decoder& decoder, const std::vector<Decoder::Tokens>& spans,
                  bool prompt, PackedOrder order, hipStream_t stream,
                  const std::string& name, const Launch& launch) {
  constexpr std::size_t kCaches = Decoder::kSequences * Decoder::kCache;
  std::size_t tokens = 0;
  std::string what = name + " of";
  for (const auto& span : spans) {
    tokens += span.count;
    what +=
        " " + std::to_string(span.count) + "@" + std::to_string(span.position);
  }
  const std::vector<float> keys = RandomFloats(kCaches, 0.0F, 0.2F);
  const std::vector<float> values = RandomFloats(kCaches, 0.0F, 1.0F);
  const Decoder::Caches caches{Device<float>(keys), Device<float>(values)};
  const Decoder::Caches expected_caches{Device<float>(keys),
                                        Device<float>(values)};
  const std::size_t count = tokens * Decoder::kHidden;
  const std::vector<float> input = RandomFloats(count, 0.0F, 1.0F);
  const Device<float> hidden(input);
  const Device<float> expected(input);
  decoder.Run(expected.get(), spans, prompt, order, expected_caches);
  const void* const normalized = launch(hidden.get(), caches, spans);
  Hip(hipStreamSynchronize(stream));
  CheckEqual(hidden.Read(count), expected.Read(count), what + " differs");
  std::vector<std::uint16_t> norm(count);
  std::vector<std::uint16_t> expected_norm(count);
  Hip(hipMemcpy(norm.data(), normalized, count * 2, hipMemcpyDeviceToHost));
  Hip(hipMemcpy(expected_norm.data(), decoder.normalized(), count * 2,
                hipMemcpyDeviceToHost));
  CheckEqual(norm, expected_norm, what + " has another final norm");
  CheckEqual(caches.keys.Read(kCaches), expected_caches.keys.Read(kCaches),
             what + " stores other keys");
  CheckEqual(caches.values.Read(kCaches), expected_caches.values.Read(kCaches),
             what + " stores other values");
}

void CheckPrograms(hipStream_t stream) {
  Decoder decoder(stream);
  for (const PackedOrder order :
       {PackedOrder::kEightWaves, PackedOrder::kOneWave}) {
    DecodeProgram program;
    Check(program.Create(decoder.Source(order), stream), "create a decoder");
    const std::vector<std::vector<Decoder::Tokens>> cases{
        {{0, 0, 1}},
        {{1, 300, 1}},
        {{0, 62, 4}},
        {{0, 100, 8}},
        {{0, 7, 1}, {1, 64, 1}, {2, 200, 1}, {3, 0, 1}},
        {{0, 80, 3}, {3, 511, 1}, {2, 5, 4}}};
    for (const auto& spans : cases) {
      CheckProgram(
          decoder, spans, false, order, stream, "decode program",
          [&](float* hidden, const Decoder::Caches& caches,
              const std::vector<Decoder::Tokens>& tokens) {
            std::vector<DecodeRow> rows;
            for (const auto& span : tokens)
              for (std::uint32_t i = 0; i < span.count; ++i)
                rows.push_back(
                    {caches.keys.get() + span.sequence * Decoder::kCache,
                     caches.values.get() + span.sequence * Decoder::kCache,
                     Decoder::kCapacity, span.position + i});
            Check(program.Launch(hidden, rows, stream),
                  "launch a decode program");
            return program.normalized();
          });
    }
  }
  PromptProgram program;
  Check(program.Create(decoder.Source(PackedOrder::kEightWaves), stream),
        "create a prompt program");
  const std::vector<std::vector<Decoder::Tokens>> cases{
      {{0, 0, 1}},
      {{0, 0, 17}},
      {{1, 39, 24}},
      {{0, 30, 9}, {1, 0, 13}},
      {{0, 30, 5}, {1, 31, 6}, {2, 29, 7}, {3, 30, 5}},
      {{0, 62, 1}, {3, 0, 21}}};
  for (const auto& spans : cases) {
    CheckProgram(decoder, spans, true, PackedOrder::kEightWaves, stream,
                 "prompt program",
                 [&](float* hidden, const Decoder::Caches& caches,
                     const std::vector<Decoder::Tokens>& tokens) {
                   std::vector<PromptSpan> prompt;
                   for (const auto& span : tokens)
                     prompt.push_back(
                         {caches.keys.get() + span.sequence * Decoder::kCache,
                          caches.values.get() + span.sequence * Decoder::kCache,
                          Decoder::kCapacity, span.position, span.count});
                   Check(program.Launch(hidden, prompt, stream),
                         "launch a prompt program");
                   return program.normalized();
                 });
  }
  const Device<float> hidden(25 * Decoder::kHidden);
  const Device<float> cache(Decoder::kCache);
  const PromptSpan late{cache.get(), cache.get(), Decoder::kCapacity, 60, 4};
  const PromptSpan wide{cache.get(), cache.get(), Decoder::kCapacity, 0, 25};
  Check(!program.Launch(hidden.get(), std::span(&late, 1), stream) &&
            !program.Launch(hidden.get(), std::span(&wide, 1), stream),
        "the prompt program covers too much");
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::cout << "skipped: no HIP device\n";
    return 77;
  }
  try {
    hipStream_t stream = nullptr;
    Hip(hipStreamCreate(&stream));
    CheckTiledGemms(stream);
    std::cout << "tiled GEMMs match\n";
    CheckPackedGemvs(stream);
    std::cout << "packed GEMVs match\n";
    CheckCausalAttention(stream);
    std::cout << "causal attention matches\n";
    CheckPrograms(stream);
    std::cout << "decoder programs match\n";
    Hip(hipStreamDestroy(stream));
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
