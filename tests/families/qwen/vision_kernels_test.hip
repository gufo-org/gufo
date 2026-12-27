// The vision encoder's kernels against plain FP64 loops over the tensors of
// the reference implementation, for images that end inside a tile of rows.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/families/qwen/vision/kernels.hip.hpp"

namespace {
using namespace gufo::models::qwen::vision::ops;
using Matrix = std::vector<double>;

hipStream_t stream;
std::mt19937 random_bits(2582);

void Check(hipError_t error) {
  if (error != hipSuccess)
    throw std::runtime_error(hipGetErrorString(error));
}

template<class T>
class Device {
public:
  explicit Device(std::size_t size) : size_(size) {
    Check(hipMalloc(&data_, std::max<std::size_t>(size, 1) * sizeof(T)));
    // What a kernel must not read shows up as NaN.
    Check(hipMemset(data_, 0xff, size * sizeof(T)));
  }
  explicit Device(const std::vector<T>& host) : Device(host.size()) {
    Check(hipMemcpy(data_, host.data(), size_ * sizeof(T),
                    hipMemcpyHostToDevice));
  }
  ~Device() { (void)hipFree(data_); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  [[nodiscard]] T* data() const { return static_cast<T*>(data_); }
  [[nodiscard]] std::vector<T> Read() const {
    Check(hipGetLastError());
    Check(hipStreamSynchronize(stream));
    std::vector<T> host(size_);
    Check(hipMemcpy(host.data(), data_, size_ * sizeof(T),
                    hipMemcpyDeviceToHost));
    return host;
  }

private:
  std::size_t size_;
  void* data_{nullptr};
};

std::uint16_t Bits(double x) {
  const auto half = static_cast<_Float16>(x);
  std::uint16_t bits;
  std::memcpy(&bits, &half, sizeof(bits));
  return bits;
}
double Half(std::uint16_t bits) {
  _Float16 half;
  std::memcpy(&half, &bits, sizeof(bits));
  return static_cast<double>(half);
}

// Values that FP16 represents exactly.
Matrix Normal(std::size_t size, double deviation) {
  std::normal_distribution<float> normal(0, static_cast<float>(deviation));
  Matrix values(size);
  for (auto& value : values)
    value = Half(Bits(normal(random_bits)));
  return values;
}
std::vector<float> Floats(const Matrix& values) {
  return {values.begin(), values.end()};
}
// Rounds a weight to BF16, and `values` with it.
std::vector<std::uint16_t> Bf16(Matrix& values) {
  std::vector<std::uint16_t> bits(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    const auto word =
        std::bit_cast<std::uint32_t>(static_cast<float>(values[i]));
    bits[i] = static_cast<std::uint16_t>(word >> 16);
    values[i] = std::bit_cast<float>(word & 0xffff0000U);
  }
  return bits;
}

// Where [row][column] is in packed activations.
std::size_t At(std::uint32_t rows, std::size_t row, std::size_t column) {
  return (column / 16 * PaddedRows(rows) + row / 16 * 16) * 16 +
         column % 16 / 8 * 128 + row % 16 * 8 + column % 8;
}
std::vector<std::uint16_t> Packed(const Matrix& values, std::size_t columns) {
  const auto rows = values.size() / columns;
  // Unused rows are infinite, so that reading them back shows.
  std::vector<std::uint16_t> packed(
      std::size_t{PaddedRows(rows)} * ((columns + 15) / 16 * 16), 0x7c00);
  for (std::size_t r = 0; r < rows; ++r)
    for (std::size_t c = 0; c < columns; ++c)
      packed[At(rows, r, c)] = Bits(values[r * columns + c]);
  return packed;
}
// The rows of the residual, whose padding stays finite.
std::vector<float> Tiled(const Matrix& rows) {
  std::vector<float> tiled(std::size_t{PaddedRows(rows.size() / kHidden)} *
                           kHidden);
  for (std::size_t i = 0; i < rows.size(); ++i)
    tiled[HiddenIndex(i / kHidden, i % kHidden)] = static_cast<float>(rows[i]);
  return tiled;
}
Matrix Untiled(const std::vector<float>& tiled, std::size_t rows) {
  Matrix values(rows * kHidden);
  for (std::size_t i = 0; i < values.size(); ++i)
    values[i] = tiled[HiddenIndex(i / kHidden, i % kHidden)];
  return values;
}
Matrix Unpacked(const std::vector<std::uint16_t>& packed, std::size_t rows,
                std::size_t columns) {
  Matrix values(rows * columns);
  for (std::size_t r = 0; r < rows; ++r)
    for (std::size_t c = 0; c < columns; ++c)
      values[r * columns + c] = Half(packed[At(rows, r, c)]);
  return values;
}

void Expect(const std::string& name, const Matrix& actual,
            const Matrix& expected, double limit) {
  if (actual.size() != expected.size())
    throw std::runtime_error(name + ": wrong size");
  double error = 0, norm = 0, worst = 0;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    const double d = actual[i] - expected[i];
    if (!std::isfinite(d))
      throw std::runtime_error(name + ": not finite at " + std::to_string(i));
    error += d * d;
    norm += expected[i] * expected[i];
    worst = std::max(worst, std::abs(d));
  }
  const double relative = std::sqrt(error / norm);
  const double root = std::sqrt(norm / static_cast<double>(actual.size()));
  std::printf("%-34s relative L2 %.2e, worst %.2e of the RMS\n", name.c_str(),
              relative, worst / root);
  if (relative > limit || worst > 60 * limit * root)
    throw std::runtime_error(name + ": too far from the reference");
}

// output = input * weight^T + bias.
Matrix Linear(const Matrix& input, const Matrix& weight, const Matrix& bias,
              std::size_t inner) {
  const auto rows = input.size() / inner, channels = bias.size();
  Matrix output(rows * channels);
#pragma omp parallel for
  for (std::size_t r = 0; r < rows; ++r)
    for (std::size_t c = 0; c < channels; ++c) {
      double sum = bias[c];
      for (std::size_t k = 0; k < inner; ++k)
        sum += input[r * inner + k] * weight[c * inner + k];
      output[r * channels + c] = sum;
    }
  return output;
}

std::vector<PatchPosition> Positions(std::uint32_t height,
                                     std::uint32_t width) {
  std::vector<PatchPosition> positions;
  for (std::uint32_t i = 0; i < height * width; ++i)
    positions.push_back(
        {static_cast<std::uint16_t>(i / 4 / (width / 2) * 2 + i % 4 / 2),
         static_cast<std::uint16_t>(i / 4 % (width / 2) * 2 + i % 2)});
  positions.resize(PaddedRows(height * width), positions.back());
  return positions;
}

struct Layer {
  Matrix weight, bias;
  Device<std::uint16_t> packed_weight;
  Device<float> packed_bias;
  Layer(std::uint32_t channels, std::uint32_t inner, Weights kind)
      : weight(Normal(std::size_t{channels} * inner, 1 / std::sqrt(inner))),
        bias(Normal(channels, 0.5)),
        packed_weight(std::size_t{PaddedChannels(channels)} * inner),
        packed_bias(PaddedChannels(channels)) {
    const Device<std::uint16_t> source(Bf16(weight));
    const Device<float> source_bias(Floats(bias));
    LaunchPackWeights(source.data(), packed_weight.data(), channels, inner,
                      kind, stream);
    LaunchPackBias(source_bias.data(), packed_bias.data(), channels, kind,
                   stream);
    Check(hipStreamSynchronize(stream));
  }
};

void TestNorm(std::uint32_t rows, bool merge) {
  const auto input = Normal(std::size_t{rows} * kHidden, 3.0);
  const auto weight = Normal(kHidden, 1.0), bias = Normal(kHidden, 1.0);
  Matrix expected(input.size());
  for (std::size_t r = 0; r < rows; ++r) {
    double mean = 0, variance = 0;
    for (std::size_t c = 0; c < kHidden; ++c)
      mean += input[r * kHidden + c] / kHidden;
    for (std::size_t c = 0; c < kHidden; ++c)
      variance += std::pow(input[r * kHidden + c] - mean, 2) / kHidden;
    for (std::size_t c = 0; c < kHidden; ++c)
      expected[r * kHidden + c] = (input[r * kHidden + c] - mean) /
                                      std::sqrt(variance + 1e-6) * weight[c] +
                                  bias[c];
  }
  const std::size_t columns = merge ? kMergeHidden : kHidden;
  const std::uint32_t total = PaddedRows(rows);
  const Device<float> x(Tiled(input)), w(Floats(weight)), b(Floats(bias));
  const Device<std::uint16_t> y(
      std::size_t{merge ? PaddedRows(total / 4) : total} * columns);
  // Two launches, as for the parts of an image.
  const std::uint32_t split = std::min(rows, 64U);
  const Norm norm{w.data(), b.data(), merge};
  LaunchNorm(x.data(), norm, y.data(), {0, split, total}, stream);
  if (split < rows)
    LaunchNorm(x.data(), norm, y.data(), {split, rows - split, total}, stream);
  const auto actual = y.Read();
  Matrix unpacked(expected.size());
  const std::size_t stride = merge ? total / 4 : total;
  for (std::size_t i = 0; i < unpacked.size(); ++i)
    unpacked[i] = Half(actual[At(stride, i / columns, i % columns)]);
  Expect((merge ? "merging norm " : "norm ") + std::to_string(rows), unpacked,
         expected, 5e-4);
}

void TestProjections(std::uint32_t rows, std::uint32_t channels,
                     std::uint32_t inner) {
  const Layer layer(channels, inner, Weights::kPlain);
  const auto input = Normal(std::size_t{rows} * inner, 1.0);
  const auto expected = Linear(input, layer.weight, layer.bias, inner);
  const Device<std::uint16_t> x(Packed(input, inner));
  const auto shape = std::to_string(rows) + " x " + std::to_string(channels) +
                     " x " + std::to_string(inner);
  const Rows all{0, rows, PaddedRows(rows)};
  {
    const Device<float> y(expected.size());
    LaunchProjection(layer.packed_weight.data(), layer.packed_bias.data(),
                     x.data(), all, y.data(), channels, inner, stream);
    const auto actual = y.Read();
    Expect("projection " + shape, {actual.begin(), actual.end()}, expected,
           2e-5);
  }
  if (channels == kHidden) {
    // From part of the input to other rows of the residual.
    const std::uint32_t skipped = rows > 64 ? 64 : 0;
    const auto before = Normal(std::size_t{rows} * kHidden, 1.0);
    const Device<float> y(Tiled(before));
    LaunchResidual(layer.packed_weight.data(), layer.packed_bias.data(),
                   x.data(), {skipped, rows - skipped, PaddedRows(rows)},
                   y.data(), 0, inner, stream);
    auto sum = before;
    for (std::size_t i = 0; i < std::size_t{rows - skipped} * kHidden; ++i)
      sum[i] += expected[i + std::size_t{skipped} * kHidden];
    const auto computed = std::size_t{rows - skipped} * kHidden;
    auto actual = Untiled(y.Read(), rows);
    actual.resize(computed);
    sum.resize(computed);
    Expect("residual " + shape, actual, sum, 2e-5);
  }
  for (const auto gelu : {Gelu::kTanh, Gelu::kErf}) {
    const Device<std::uint16_t> y(std::size_t{PaddedRows(rows)} *
                                  PaddedChannels(channels));
    LaunchActivated(layer.packed_weight.data(), layer.packed_bias.data(),
                    x.data(), all, y.data(), channels, inner, gelu, stream);
    auto activated = expected;
    for (auto& v : activated)
      v *= gelu == Gelu::kErf ? (1 + std::erf(v / std::numbers::sqrt2)) / 2
                              : (1 + std::tanh(std::sqrt(2 / std::numbers::pi) *
                                               (v + 0.044715 * v * v * v))) /
                                    2;
    Expect((gelu == Gelu::kErf ? "erf GELU " : "tanh GELU ") + shape,
           Unpacked(y.Read(), rows, channels), activated, 5e-4);
  }
}

constexpr double kScale = std::numbers::log2e / 8.48528137423857;
// Where a value is in the packed queries, keys and values of `rows` rows.
std::size_t HeadAt(std::uint32_t rows, int part, std::size_t head,
                   std::size_t row, std::size_t channel) {
  std::size_t fragment_row = row % 16, column = channel;
  if (part == 2) {
    // Transposed, with the halves of the rows of channels 8 to 15 swapped.
    column = channel / 16 * 16 + row % 16;
    if (channel % 16 >= 8)
      column ^= 8;
    fragment_row = channel % 16;
  } else {
    // Units of the first halves of four rotary pairs, then the second ones.
    column = channel % 36 / 4 * 8 + channel / 36 * 4 + channel % 4;
  }
  return (part * kHeads + head) * HeadBytes(PaddedRows(rows)) / 2 +
         row / 16 * 16 * kHeadColumns + column / 16 * 256 +
         column % 16 / 8 * 128 + fragment_row * 8 + column % 8;
}

// Where the spare channels of a key start.
std::size_t SpareKeyAt(std::uint32_t rows, std::size_t head, std::size_t row) {
  return (kHeads + head) * HeadBytes(PaddedRows(rows)) / 2 +
         row / 16 * 16 * kHeadColumns + 4 * 256 + 128 + row % 16 * 8;
}

void TestQkv(std::uint32_t height, std::uint32_t width) {
  const auto rows = height * width, longest = std::max(height, width);
  const Layer layer(3 * kHidden, kHidden, Weights::kQkv);
  const auto input = Normal(std::size_t{rows} * kHidden, 1.0);
  // The first and the last rows of a large image tell whether its passes over
  // the rows meet.
  const std::uint32_t skipped = rows > 1024 ? rows - 512 : 0;
  const auto row_of = [&](std::size_t i) { return i < 256 ? i : i + skipped; };
  Matrix checked;
  for (std::size_t i = 0; i < rows - skipped; ++i)
    checked.insert(checked.end(), &input[row_of(i) * kHidden],
                   &input[row_of(i) * kHidden] + kHidden);
  const auto projected = Linear(checked, layer.weight, layer.bias, kHidden);
  const Device<std::uint16_t> x(Packed(input, kHidden));
  const Device<float> rotary(RotaryFloats(longest));
  LaunchRotary(rotary.data(), longest, stream);
  const Device<PatchPosition> patches(Positions(height, width));
  const Device<std::uint16_t> qkv(3 * kHeads * HeadBytes(PaddedRows(rows)) / 2);
  LaunchQkv(layer.packed_weight.data(), layer.packed_bias.data(), x.data(),
            patches.data(), rotary.data(), longest, qkv.data(),
            PaddedRows(rows), stream);
  const auto actual = qkv.Read();
  Matrix expected[3], got[3];
  for (int part = 0; part < 3; ++part)
    for (std::size_t head = 0; head < kHeads; ++head)
      for (std::size_t i = 0; i < rows - skipped; ++i) {
        const auto row = row_of(i);
        const double y = row / 4 / (width / 2) * 2 + row % 4 / 2;
        const double x = row / 4 % (width / 2) * 2 + row % 2;
        const auto* source =
            &projected[(i * 3 + part) * kHidden + head * kHeadDim];
        for (std::size_t c = 0; c < kHeadDim; ++c) {
          const auto pair = c % 36;
          const double angle =
              (pair < 18 ? y : x) / std::pow(10000.0, pair % 18 / 18.0);
          double value = source[c];
          if (part < 2)
            value = c < 36 ? value * std::cos(angle) -
                                 source[c + 36] * std::sin(angle)
                           : value * std::cos(angle) +
                                 source[c - 36] * std::sin(angle);
          expected[part].push_back(part == 1 ? value * kScale : value);
          got[part].push_back(Half(actual[HeadAt(rows, part, head, row, c)]));
        }
      }
  const auto shape = std::to_string(height) + " x " + std::to_string(width);
  Expect("queries " + shape, got[0], expected[0], 5e-4);
  Expect("keys " + shape, got[1], expected[1], 5e-4);
  Expect("values " + shape, got[2], expected[2], 5e-4);
  // What the attention needs in the spare channels.
  for (std::size_t head = 0; head < kHeads; ++head)
    for (std::size_t row = 0; row < rows; ++row)
      for (std::size_t c = 0; c < 8; ++c)
        if (actual[SpareKeyAt(rows, head, row) + c] != Bits(c == 0) ||
            actual[HeadAt(rows, 2, head, row, kHeadDim + c)] != Bits(c == 0))
          throw std::runtime_error("wrong spare channels of the heads");
}

enum class Scores {
  kEqual,
  kNormal,
  // Later keys score higher, so that the softmax base must follow.
  kGrowing,
  // The first keys score about -400, below the smallest FP32 weight.
  kLowFirst,
};
// Two images share a batch, the second one of `rows` rows.
void TestAttention(std::uint32_t rows, Scores scores, std::uint32_t split) {
  constexpr std::uint32_t kFirst = 64;
  const std::uint32_t total = kFirst + PaddedRows(rows);
  const std::size_t size = std::size_t{kHeads} * rows * kHeadDim;
  auto q = Normal(size, scores == Scores::kGrowing ? 8.0 : 1.0);
  auto k = Normal(size, 1.0);
  const auto v = Normal(size, 1.0);
  std::vector<std::uint16_t> qkv(3 * kHeads * HeadBytes(total) / 2);
  for (std::size_t head = 0; head < kHeads; ++head)
    for (std::size_t row = 0; row < rows; ++row) {
      for (std::size_t c = 0; c < kHeadDim; ++c) {
        const auto at = (head * rows + row) * kHeadDim + c;
        if (scores == Scores::kEqual)
          q[at] = 0;
        if (scores == Scores::kGrowing)
          k[at] *= 0.25 + 1.75 * static_cast<double>(row) / rows;
        if (scores == Scores::kLowFirst) {
          q[at] += 2;
          if (row < 16)
            k[at] = -24;
        }
        q[at] = Half(Bits(q[at]));
        const auto key = Bits(k[at] * kScale);
        k[at] = Half(key) / kScale;
        qkv[HeadAt(total, 0, head, kFirst + row, c)] = Bits(q[at]);
        qkv[HeadAt(total, 1, head, kFirst + row, c)] = key;
        qkv[HeadAt(total, 2, head, kFirst + row, c)] = Bits(v[at]);
      }
      qkv[SpareKeyAt(total, head, kFirst + row)] = Bits(1);
      qkv[HeadAt(total, 2, head, kFirst + row, kHeadDim)] = Bits(1);
    }
  Matrix expected(std::size_t{rows} * kHidden);
#pragma omp parallel for
  for (std::size_t head = 0; head < kHeads; ++head)
    for (std::size_t row = 0; row < rows; ++row) {
      Matrix score(rows);
      const auto* query = &q[(head * rows + row) * kHeadDim];
      for (std::size_t key = 0; key < rows; ++key)
        for (std::size_t c = 0; c < kHeadDim; ++c)
          score[key] += query[c] * k[(head * rows + key) * kHeadDim + c] /
                        std::sqrt(double{kHeadDim});
      const double maximum = *std::ranges::max_element(score);
      double sum = 0;
      auto* output = &expected[row * kHidden + head * kHeadDim];
      for (std::size_t key = 0; key < rows; ++key) {
        const double weight = std::exp(score[key] - maximum);
        sum += weight;
        for (std::size_t c = 0; c < kHeadDim; ++c)
          output[c] += weight * v[(head * rows + key) * kHeadDim + c];
      }
      for (std::size_t c = 0; c < kHeadDim; ++c)
        output[c] /= sum;
    }
  const Device<std::uint16_t> x(qkv);
  const Device<std::uint16_t> y(std::size_t{total} * kHidden);
  for (std::uint32_t first = 0; first < rows; first += split)
    LaunchAttention(x.data(), y.data(), {kFirst, rows, total}, first, split,
                    stream);
  const auto packed = y.Read();
  Matrix actual(expected.size());
  for (std::size_t i = 0; i < actual.size(); ++i)
    actual[i] = Half(packed[At(total, kFirst + i / kHidden, i % kHidden)]);
  constexpr const char* kNames[] = {"equal", "normal", "growing", "low first"};
  Expect("attention " + std::to_string(rows) + ", " +
             kNames[static_cast<int>(scores)] + " scores",
         actual, expected, 1e-3);
}

void TestPatches(std::uint32_t height, std::uint32_t width) {
  const std::size_t rows = height * width;
  std::vector<std::uint8_t> pixels(rows * kPatchPixels);
  for (auto& pixel : pixels)
    pixel = static_cast<std::uint8_t>(random_bits());
  auto weight = Normal(std::size_t{kHidden} * kPatchPixels, 0.001);
  const auto bias = Normal(kHidden, 0.5);
  const auto positions =
      Normal(std::size_t{kPositionGrid} * kPositionGrid * kHidden, 1.0);
  Matrix input(rows * kPatchPixels);
  for (std::size_t row = 0; row < rows; ++row) {
    const auto y = row / 4 / (width / 2) * 2 + row % 4 / 2;
    const auto x = row / 4 % (width / 2) * 2 + row % 2;
    for (std::size_t i = 0; i < kPatchPixels; ++i)
      input[row * kPatchPixels + i] =
          pixels[((y * 16 + i / 48) * width * 16 + x * 16) * 3 + i % 48] -
          128.0;
  }
  auto expected = Linear(input, weight, bias, kPatchPixels);
  for (std::size_t row = 0; row < rows; ++row) {
    const double y =
        static_cast<double>(row / 4 / (width / 2) * 2 + row % 4 / 2) * 47 /
        (height - 1);
    const double x = static_cast<double>(row / 4 % (width / 2) * 2 + row % 2) *
                     47 / (width - 1);
    const auto y0 = static_cast<std::size_t>(y);
    const auto x0 = static_cast<std::size_t>(x);
    for (std::size_t c = 0; c < kHidden; ++c)
      for (const std::size_t dy : {0, 1})
        for (const std::size_t dx : {0, 1})
          expected[row * kHidden + c] +=
              (dy ? y - y0 : 1 - (y - y0)) * (dx ? x - x0 : 1 - (x - x0)) *
              positions[(std::min<std::size_t>(y0 + dy, 47) * 48 +
                         std::min<std::size_t>(x0 + dx, 47)) *
                            kHidden +
                        c];
  }
  const Device<float> source(Floats(weight)), b(Floats(bias)),
      p(Floats(positions));
  const Device<std::uint16_t> packed(weight.size());
  LaunchPackWeights(source.data(), packed.data(), kHidden, kPatchPixels,
                    stream);
  const Device<std::uint8_t> image(pixels);
  const Device<PatchPosition> patches(Positions(height, width));
  const Device<float> y(std::size_t{PaddedRows(rows)} * kHidden);
  LaunchPatches(image.data(), packed.data(), b.data(), p.data(), patches.data(),
                y.data(), height, width, stream);
  Expect("patches " + std::to_string(height) + " x " + std::to_string(width),
         Untiled(y.Read(), rows), expected, 5e-6);
}
}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::puts("no HIP device");
    return 77;
  }
  try {
    Check(hipStreamCreate(&stream));
    TestPatches(2, 2);
    TestPatches(6, 14);
    for (const std::uint32_t rows : {4U, 60U, 132U}) {
      TestNorm(rows, false);
      TestNorm(rows, true);
    }
    TestProjections(1, 256, 16);
    TestProjections(65, 4304, 64);
    TestProjections(130, 2048, 144);
    TestProjections(300, 1152, 4304);
    TestProjections(700, 1152, 1152);
    TestQkv(2, 2);
    TestQkv(6, 14);
    TestQkv(20, 34);
    TestQkv(96, 114);
    TestAttention(4, Scores::kNormal, 256);
    TestAttention(84, Scores::kNormal, 256);
    TestAttention(1100, Scores::kEqual, 1024);
    TestAttention(1100, Scores::kNormal, 256);
    TestAttention(1100, Scores::kGrowing, 1280);
    TestAttention(1100, Scores::kLowFirst, 1280);
    // Large images have other work groups.
    TestAttention(12300, Scores::kNormal, 12544);
    Check(hipStreamDestroy(stream));
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
  return 0;
}
