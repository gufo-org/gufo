// The vision encoder's kernels against plain FP64 loops over the tensors of
// the official graph, for images that end inside a tile of rows. No model.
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

#include "src/models/nemochonk_nano/vision/nemochonk_vision_kernels.hpp"

namespace {
using namespace gufo::models::nemochonk::vision;
using namespace gufo::models::nemochonk::vision::ops;
using Matrix = std::vector<double>;

hipStream_t stream;
std::mt19937 random_bits(27);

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

template<class F>
void Parallel(std::size_t count, const F& f) {
  ParallelRanges(count, 1, 16, [&](std::size_t begin, std::size_t end) {
    for (std::size_t i = begin; i < end; ++i)
      f(i);
  });
}

// output = input * weight^T.
Matrix Linear(const Matrix& input, const Matrix& weight, std::size_t inner) {
  const auto rows = input.size() / inner, channels = weight.size() / inner;
  Matrix output(rows * channels);
  Parallel(rows, [&](std::size_t r) {
    for (std::size_t c = 0; c < channels; ++c) {
      double sum = 0;
      for (std::size_t k = 0; k < inner; ++k)
        sum += input[r * inner + k] * weight[c * inner + k];
      output[r * channels + c] = sum;
    }
  });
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
  Matrix weight;
  Device<std::uint16_t> packed;
  Layer(std::uint32_t channels, std::uint32_t inner,
        Weights kind = Weights::kPlain)
      : weight(Normal(std::size_t{channels} * inner, 1 / std::sqrt(inner))),
        packed(weight.size()) {
    const Device<std::uint16_t> source(Bf16(weight));
    LaunchPackWeights(source.data(), packed.data(), channels, inner, kind,
                      stream);
    Check(hipStreamSynchronize(stream));
  }
};

void TestPatches(std::uint32_t height, std::uint32_t width) {
  const std::size_t rows = height * width, plane = rows * 14 * 14;
  const auto pixels = Normal(plane * 3, 1.0);
  Matrix input(rows * kPatchDim), padded(rows * kPatchInner);
  for (std::size_t row = 0; row < rows; ++row) {
    const auto y = row / 4 / (width / 2) * 2 + row % 4 / 2;
    const auto x = row / 4 % (width / 2) * 2 + row % 2;
    for (std::size_t i = 0; i < kPatchDim; ++i)
      input[row * kPatchDim + i] = padded[row * kPatchInner + i] =
          pixels[i / 196 * plane + (y * 14 + i % 196 / 14) * width * 14 +
                 x * 14 + i % 14];
  }
  const auto shape = std::to_string(height) + " x " + std::to_string(width);
  const Device<float> image(Floats(pixels));
  const Device<PatchPosition> patches(Positions(height, width));
  const Rows all{0, PaddedRows(rows), PaddedRows(rows)};
  const Device<std::uint16_t> x(std::size_t{all.total} * kPatchInner);
  LaunchPatches(image.data(), patches.data(), x.data(), all, height * 14,
                width * 14, stream);
  Expect("patches " + shape, Unpacked(x.Read(), rows, kPatchInner), padded,
         1e-12);
  // The FP32 weights of the patch embedding leave the padding out.
  const auto weight = Normal(std::size_t{kHidden} * kPatchDim, 0.04);
  const Device<float> source(Floats(weight));
  const Device<std::uint16_t> packed(std::size_t{kHidden} * kPatchInner);
  LaunchPackWeights(source.data(), packed.data(), kHidden, kPatchInner,
                    kPatchDim, Weights::kPlain, stream);
  const Device<float> h(std::size_t{all.total} * kHidden);
  LaunchResidual(packed.data(), x.data(), all, h.data(), 0, kPatchInner, false,
                 stream);
  Expect("patch embedding " + shape, Untiled(h.Read(), rows),
         Linear(input, weight, kPatchDim), 2e-5);
}

void TestNorm(std::uint32_t rows) {
  const auto input = Normal(std::size_t{rows} * kHidden, 3.0);
  const auto weight = Normal(kHidden, 1.0);
  Matrix expected(input.size());
  for (std::size_t r = 0; r < rows; ++r) {
    double mean = 0;
    for (std::size_t c = 0; c < kHidden; ++c)
      mean += std::pow(input[r * kHidden + c], 2) / kHidden;
    for (std::size_t c = 0; c < kHidden; ++c)
      expected[r * kHidden + c] =
          input[r * kHidden + c] / std::sqrt(mean + 1e-5) * weight[c];
  }
  const std::uint32_t total = PaddedRows(rows);
  const Device<float> x(Tiled(input)), w(Floats(weight));
  // Two launches, as for the parts of an image.
  const std::uint32_t split = std::min(rows, 64U);
  for (const bool merge : {false, true}) {
    const std::size_t columns = merge ? kMergeDim : kHidden;
    const Device<std::uint16_t> y(
        std::size_t{merge ? PaddedRows(total / 4) : total} * columns);
    LaunchNorm(x.data(), w.data(), y.data(), {0, split, total}, merge, stream);
    if (split < rows)
      LaunchNorm(x.data(), w.data(), y.data(), {split, rows - split, total},
                 merge, stream);
    const auto actual = y.Read();
    Matrix unpacked(expected.size());
    const std::size_t stride = merge ? total / 4 : total;
    for (std::size_t i = 0; i < unpacked.size(); ++i)
      unpacked[i] = Half(actual[At(stride, i / columns, i % columns)]);
    Expect((merge ? "merging norm " : "norm ") + std::to_string(rows), unpacked,
           expected, 5e-4);
  }
  LaunchNorm(x.data(), w.data(), {0, rows, total}, stream);
  Expect("norm in place " + std::to_string(rows), Untiled(x.Read(), rows),
         expected, 1e-6);
}

void TestProjections(std::uint32_t rows, std::uint32_t channels,
                     std::uint32_t inner) {
  const Layer layer(channels, inner);
  const auto input = Normal(std::size_t{rows} * inner, 1.0);
  const auto expected = Linear(input, layer.weight, inner);
  const Device<std::uint16_t> x(Packed(input, inner));
  const auto shape = std::to_string(rows) + " x " + std::to_string(channels) +
                     " x " + std::to_string(inner);
  const Rows all{0, rows, PaddedRows(rows)};
  {
    const Device<float> y(expected.size());
    LaunchProjection(layer.packed.data(), x.data(), all, y.data(), channels,
                     inner, stream);
    const auto actual = y.Read();
    Expect("projection " + shape, {actual.begin(), actual.end()}, expected,
           2e-5);
  }
  if (channels == kHidden) {
    // From part of the input to other rows of the residual.
    const std::uint32_t skipped = rows > 64 ? 64 : 0;
    const auto before = Normal(std::size_t{rows} * kHidden, 1.0);
    const Device<float> y(Tiled(before));
    LaunchResidual(layer.packed.data(), x.data(),
                   {skipped, rows - skipped, PaddedRows(rows)}, y.data(), 0,
                   inner, true, stream);
    const auto computed = std::size_t{rows - skipped} * kHidden;
    Matrix sum(before.begin(), before.begin() + computed);
    for (std::size_t i = 0; i < computed; ++i)
      sum[i] += expected[i + std::size_t{skipped} * kHidden];
    auto actual = Untiled(y.Read(), rows);
    actual.resize(computed);
    Expect("residual " + shape, actual, sum, 2e-5);
  }
  for (const auto kind : {Activation::kNone, Activation::kGeluTanh}) {
    const Device<std::uint16_t> y(std::size_t{PaddedRows(rows)} * channels);
    LaunchActivated(layer.packed.data(), x.data(), all, y.data(), channels,
                    inner, kind, stream);
    auto activated = expected;
    if (kind == Activation::kGeluTanh)
      for (auto& v : activated)
        v *= (1 + std::tanh(std::sqrt(2 / std::numbers::pi) *
                            (v + 0.044715 * v * v * v))) /
             2;
    Expect((kind == Activation::kNone ? "linear " : "GELU ") + shape,
           Unpacked(y.Read(), rows, channels), activated, 5e-4);
  }
}

// The gated layer and the one after it. With `large` inputs, the activations
// pass FP16's range, as they do in the last layer of the model.
void TestFeedForward(std::uint32_t rows, double large) {
  const Layer gated(2 * kFfn, kHidden, Weights::kGated);
  const Layer down(kHidden, kFfn, Weights::kDown);
  const auto input = Normal(std::size_t{rows} * kHidden, large);
  const auto projected = Linear(input, gated.weight, kHidden);
  Matrix activated(std::size_t{rows} * kFfn);
  double largest = 0;
  for (std::size_t i = 0; i < activated.size(); ++i) {
    const auto at = i / kFfn * 2 * kFfn + i % kFfn;
    activated[i] =
        projected[at] / (1 + std::exp(-projected[at])) * projected[at + kFfn];
    largest = std::max(largest, std::abs(activated[i]));
  }
  if ((large > 1) != (largest > 65504))
    throw std::runtime_error("the feed-forward test misses its range");
  const auto name = std::to_string(rows) + ", up to " +
                    std::to_string(static_cast<int>(largest));
  const Device<std::uint16_t> x(Packed(input, kHidden));
  const Rows all{0, rows, PaddedRows(rows)};
  const Device<std::uint16_t> y(std::size_t{all.total} * kFfn);
  LaunchGated(gated.packed.data(), x.data(), all, y.data(), stream);
  auto stored = Unpacked(y.Read(), rows, kFfn);
  for (auto& value : stored)
    value /= kGatedScale;
  Expect("gated " + name, stored, activated, 5e-4);
  const Device<float> h(Tiled(Matrix(input.size())));
  LaunchResidual(down.packed.data(), y.data(), all, h.data(), 0, kFfn, true,
                 stream);
  Expect("feed-forward " + name, Untiled(h.Read(), rows),
         Linear(activated, down.weight, kFfn), 5e-4);
}

// The merger's input holds one patch of a cell after the other, its weights
// expect the four patches' values of a channel together.
void TestMerger(std::uint32_t rows) {
  const Layer layer(kHidden, kMergeDim, Weights::kMerger);
  const auto input = Normal(std::size_t{rows} * kMergeDim, 1.0);
  Matrix unfolded(input.size());
  for (std::size_t i = 0; i < input.size(); ++i) {
    const auto column = i % kMergeDim;
    unfolded[i / kMergeDim * kMergeDim + column % kHidden * 4 +
             column / kHidden] = input[i];
  }
  const Device<std::uint16_t> x(Packed(input, kMergeDim));
  const Device<std::uint16_t> y(std::size_t{PaddedRows(rows)} * kHidden);
  LaunchActivated(layer.packed.data(), x.data(), {0, rows, PaddedRows(rows)},
                  y.data(), kHidden, kMergeDim, Activation::kNone, stream);
  Expect("merger " + std::to_string(rows), Unpacked(y.Read(), rows, kHidden),
         Linear(unfolded, layer.weight, kMergeDim), 5e-4);
}

const double kScale = std::numbers::log2e / std::sqrt(double{kHeadDim});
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
    column = channel / 8 * 8 + channel % 2 * 4 + channel % 8 / 2;
  }
  return (part * kHeads + head) * HeadBytes(PaddedRows(rows)) / 2 +
         row / 16 * 16 * kHeadDim + column / 16 * 256 + column % 16 / 8 * 128 +
         fragment_row * 8 + column % 8;
}

void TestQkv(std::uint32_t height, std::uint32_t width) {
  const auto rows = height * width;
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
  const auto projected = Linear(checked, layer.weight, kHidden);
  const Device<std::uint16_t> x(Packed(input, kHidden));
  std::vector<float> factors(kRotaryFloats);
  FillRotary(factors.data());
  const Device<float> rotary(factors);
  const Device<PatchPosition> patches(Positions(height, width));
  const Device<std::uint16_t> qkv(3 * kHeads * HeadBytes(PaddedRows(rows)) / 2);
  LaunchQkv(layer.packed.data(), x.data(), patches.data(), rotary.data(),
            qkv.data(), PaddedRows(rows), stream);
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
          // Pairs of adjacent channels: 32 turn by the row, 32 by the column.
          const auto pair = c / 2;
          const double angle =
              (pair < 32 ? y : x) /
              std::pow(10000.0, (pair % 32 * 4 + pair / 32 * 2) / 128.0);
          double value = source[c];
          if (part < 2)
            value =
                c % 2 == 0
                    ? value * std::cos(angle) - source[c + 1] * std::sin(angle)
                    : value * std::cos(angle) + source[c - 1] * std::sin(angle);
          expected[part].push_back(part == 1 ? value * kScale : value);
          got[part].push_back(Half(actual[HeadAt(rows, part, head, row, c)]));
        }
      }
  const auto shape = std::to_string(height) + " x " + std::to_string(width);
  Expect("queries " + shape, got[0], expected[0], 5e-4);
  Expect("keys " + shape, got[1], expected[1], 5e-4);
  Expect("values " + shape, got[2], expected[2], 5e-4);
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
void TestAttention(std::uint32_t rows, Scores scores) {
  constexpr std::uint32_t kFirst = 64;
  const std::uint32_t total = kFirst + PaddedRows(rows);
  const std::size_t size = std::size_t{kHeads} * rows * kHeadDim;
  auto q = Normal(size, scores == Scores::kGrowing ? 8.0 : 1.0);
  auto k = Normal(size, 1.0);
  const auto v = Normal(size, 1.0);
  // Keys that nothing may read are NaN.
  std::vector<std::uint16_t> qkv(3 * kHeads * HeadBytes(total) / 2, 0x7e00);
  for (std::size_t head = 0; head < kHeads; ++head)
    for (std::size_t row = 0; row < PaddedRows(rows); ++row)
      for (std::size_t c = 0; c < kHeadDim; ++c) {
        const auto at = [&](int part) {
          return HeadAt(total, part, head, kFirst + row, c);
        };
        if (row >= rows) {
          qkv[at(0)] = qkv[at(1)] = qkv[at(2)] = Bits(1);
          continue;
        }
        const auto i = (head * rows + row) * kHeadDim + c;
        if (scores == Scores::kEqual)
          q[i] = 0;
        if (scores == Scores::kGrowing)
          k[i] *= 0.25 + 1.75 * static_cast<double>(row) / rows;
        if (scores == Scores::kLowFirst) {
          q[i] += 2;
          if (row < 16)
            k[i] = -18;
        }
        q[i] = Half(Bits(q[i]));
        const auto key = Bits(k[i] * kScale);
        k[i] = Half(key) / kScale;
        qkv[at(0)] = Bits(q[i]);
        qkv[at(1)] = key;
        qkv[at(2)] = Bits(v[i]);
      }
  Matrix expected(std::size_t{rows} * kHidden);
  Parallel(std::size_t{kHeads} * rows, [&](std::size_t i) {
    const auto head = i / rows, row = i % rows;
    Matrix score(rows);
    const auto* query = &q[i * kHeadDim];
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
  });
  const Device<std::uint16_t> x(qkv);
  const Device<std::uint16_t> y(std::size_t{total} * kHidden);
  LaunchAttention(x.data(), y.data(), {kFirst, rows, total}, stream);
  const auto packed = y.Read();
  Matrix actual(expected.size());
  for (std::size_t i = 0; i < actual.size(); ++i)
    actual[i] = Half(packed[At(total, kFirst + i / kHidden, i % kHidden)]);
  constexpr const char* kNames[] = {"equal", "normal", "growing", "low first"};
  Expect("attention " + std::to_string(rows) + ", " +
             kNames[static_cast<int>(scores)] + " scores",
         actual, expected, 1e-3);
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
    for (const std::uint32_t rows : {4U, 60U, 132U})
      TestNorm(rows);
    TestProjections(1, 256, 16);
    TestProjections(65, 3072, 2048);
    TestProjections(130, 2048, 144);
    TestProjections(300, 2048, 2048);
    TestFeedForward(68, 1);
    TestFeedForward(68, 90);
    TestMerger(33);
    TestQkv(2, 2);
    TestQkv(6, 14);
    // Two passes over an odd number of groups.
    TestQkv(110, 82);
    TestAttention(4, Scores::kNormal);
    TestAttention(84, Scores::kNormal);
    for (const auto scores :
         {Scores::kEqual, Scores::kNormal, Scores::kGrowing, Scores::kLowFirst})
      TestAttention(1100, scores);
    Check(hipStreamDestroy(stream));
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
  return 0;
}
