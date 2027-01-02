#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "src/models/qwen_image_21/hip/attention.hpp"
#include "src/models/qwen_image_21/hip/bf16.hpp"
#include "src/models/qwen_image_21/hip/runtime.hpp"

namespace {
namespace image = gufo::models::qwen_image_21::hip;

template<typename T>
struct Device {
  T* data{};
  explicit Device(std::size_t count) {
    image::Check(hipMalloc(&data, count * sizeof(T)));
  }
  explicit Device(const std::vector<T>& host) : Device(host.size()) {
    image::Check(hipMemcpy(data, host.data(), host.size() * sizeof(T),
                           hipMemcpyHostToDevice));
  }
  ~Device() { (void)hipFree(data); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  std::vector<T> Read(std::size_t count) const {
    std::vector<T> host(count);
    image::Check(hipGetLastError());
    image::Check(
        hipMemcpy(host.data(), data, count * sizeof(T), hipMemcpyDeviceToHost));
    return host;
  }
};

std::uint16_t Bf16(float value) {
  auto bits = std::bit_cast<std::uint32_t>(value);
  return (bits + 32767 + ((bits >> 16) & 1)) >> 16;
}

float Float(std::uint16_t value) {
  return std::bit_cast<float>(std::uint32_t(value) << 16);
}

// The FP16 form of a value that it represents as zero or a normal number.
std::uint16_t Fp16(float value) {
  if (value == 0)
    return 0;
  const auto bits = std::bit_cast<std::uint32_t>(value);
  return (bits >> 31 << 15) | (((bits >> 23 & 255) - 112) << 10) |
         (bits >> 13 & 1023);
}

// Random multiples of limit / 10000 up to `limit`.
std::vector<std::uint16_t> Random(std::mt19937& rng, std::size_t count,
                                  float limit = 1) {
  std::vector<std::uint16_t> values(count);
  for (auto& value : values)
    value = Bf16(float(int(rng() % 20001) - 10000) / 10000 * limit);
  return values;
}

// Values around an output that kernels must keep.
constexpr std::uint16_t kGuard = 0x4321;
constexpr std::size_t kGuards = 4096;

// Position in the PackDense16 layout.
std::size_t Packed(int rows, int row, int column) {
  return (column / 16 * image::PaddedRows(rows) + row / 16 * 16) * 16 +
         column % 16 / 8 * 128 + row % 16 * 8 + column % 8;
}

__global__ void Convert(const std::uint32_t* input, std::uint16_t* actual,
                        std::uint16_t* expected, std::size_t count) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) {
    const float value = __uint_as_float(input[i]);
    actual[i] = image::Bf16(value).data;
    expected[i] = hip_bfloat16(value).data;
  }
}

__global__ void Activation(std::uint16_t* actual, std::uint16_t* expected) {
  const unsigned bits = blockIdx.x * 256 + threadIdx.x;
  hip_bfloat16 input;
  input.data = bits;
  const float value = float(input);
  actual[bits] = image::SiluBf16(input).data;
  expected[bits] = hip_bfloat16(value / (1.0F + expf(-value))).data;
}

void Conversion() {
  // Every BF16 exponent/sign/mantissa, at either side of ties and across
  // underflow/overflow. Include NaNs whose payload lies below the retained
  // bits.
  std::vector<std::uint32_t> input;
  for (unsigned upper = 0; upper < 65536; ++upper)
    for (unsigned lower : {0U, 1U, 0x7fffU, 0x8000U, 0x8001U, 0xffffU})
      input.push_back((upper << 16) | lower);
  std::mt19937 rng(79);
  for (int i = 0; i < 1000000; ++i)
    input.push_back(rng());
  Device<std::uint32_t> x(input.size());
  Device<std::uint16_t> y(input.size()), reference(input.size());
  image::Check(hipMemcpy(x.data, input.data(), input.size() * sizeof(input[0]),
                         hipMemcpyHostToDevice));
  Convert<<<(input.size() + 255) / 256, 256>>>(x.data, y.data, reference.data,
                                               input.size());
  std::vector<std::uint16_t> actual(input.size()), expected(input.size());
  image::Check(hipMemcpy(actual.data(), y.data, actual.size() * 2,
                         hipMemcpyDeviceToHost));
  image::Check(hipMemcpy(expected.data(), reference.data, expected.size() * 2,
                         hipMemcpyDeviceToHost));
  assert(actual == expected);
  // Exhaust the activation's complete input domain, including subnormals,
  // infinities, signed zero and every NaN payload.
  Activation<<<256, 256>>>(y.data, reference.data);
  actual.resize(65536);
  expected.resize(65536);
  image::Check(hipMemcpy(actual.data(), y.data, actual.size() * 2,
                         hipMemcpyDeviceToHost));
  image::Check(hipMemcpy(expected.data(), reference.data, expected.size() * 2,
                         hipMemcpyDeviceToHost));
  assert(actual == expected);
}

void Normalization() {
  constexpr int rows = 9;
  for (int cols :
       {3, 31, 96, 128, 144, 192, 288, 384, 576, 768, 1024, 1152, 4096}) {
    std::vector<std::uint16_t> input(rows * cols), weight(cols), bias(cols),
        actual(input.size());
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < cols; ++c)
        input[r * cols + c] =
            Bf16(r == 0 ? 0.0F : float((c * 17 + r * 13) % 97 - 48) / 19);
    for (int c = 0; c < cols; ++c) {
      weight[c] = Bf16(float(c % 11 + 1) / 13);
      bias[c] = Bf16(float(c % 7 - 3) / 11);
    }
    Device<std::uint16_t> x(input.size()), y(input.size()), w(cols), b(cols);
    image::Check(hipMemcpy(x.data, input.data(), input.size() * 2,
                           hipMemcpyHostToDevice));
    image::Check(
        hipMemcpy(w.data, weight.data(), cols * 2, hipMemcpyHostToDevice));
    image::Check(
        hipMemcpy(b.data, bias.data(), cols * 2, hipMemcpyHostToDevice));
    for (auto kind : {image::Norm::kLayer, image::Norm::kRms,
                      image::Norm::kZeroRms, image::Norm::kVae}) {
      image::NormalizeRows(x.data, y.data, w.data, b.data, rows, cols, kind,
                           1e-6F, nullptr);
      image::Check(hipMemcpy(actual.data(), y.data, actual.size() * 2,
                             hipMemcpyDeviceToHost));
      double error = 0, magnitude = 0;
      for (int r = 0; r < rows; ++r) {
        double mean = 0;
        if (kind == image::Norm::kLayer) {
          for (int c = 0; c < cols; ++c)
            mean += Float(input[r * cols + c]);
          mean /= cols;
        }
        double square = 0;
        for (int c = 0; c < cols; ++c) {
          const double v = Float(input[r * cols + c]) - mean;
          square += v * v;
        }
        const double inv = kind == image::Norm::kVae
                               ? 1 / std::max(std::sqrt(square), 1e-12)
                               : 1 / std::sqrt(square / cols + 1e-6);
        for (int c = 0; c < cols; ++c) {
          double v = (Float(input[r * cols + c]) - mean) * inv;
          if (kind == image::Norm::kRms)
            v = Float(Bf16(v)) * double(Float(weight[c]));
          else if (kind == image::Norm::kZeroRms)
            v *= 1 + double(Float(weight[c]));
          else if (kind == image::Norm::kVae) {
            v = Float(Bf16(Float(Bf16(v)) * std::sqrt(double(cols))));
            v = Float(Bf16(v * Float(weight[c])));
          } else
            v = v * Float(weight[c]) + Float(bias[c]);
          const double output = Float(actual[r * cols + c]);
          assert(std::isfinite(output));
          error += (output - v) * (output - v);
          magnitude += v * v;
        }
      }
      assert(std::sqrt(error / magnitude) < 0.005);
      if (kind == image::Norm::kVae) {
        const auto normalized = actual;
        image::NormalizeRows(x.data, y.data, w.data, b.data, rows, cols, kind,
                             1e-6F, nullptr, true);
        image::Check(hipMemcpy(actual.data(), y.data, actual.size() * 2,
                               hipMemcpyDeviceToHost));
        for (std::size_t i = 0; i < actual.size(); ++i) {
          const double v = Float(normalized[i]);
          const double expected = v / (1 + std::exp(-v));
          assert(std::abs(Float(actual[i]) - expected) <=
                 0.00391 * std::abs(expected) + 1e-7);
        }
      }
    }
  }
}

// Normalized and rotated rows in the query and key blocks of Attention128.
void Rotary() {
  std::mt19937 rng(41);
  constexpr int rows = 35, heads = 3, stride = 4, dim = 128;
  const auto input = Random(rng, rows * heads * dim), weight = Random(rng, dim);
  std::vector<float> frequencies(rows * dim);
  for (std::size_t i = 0; i < frequencies.size(); i += 2) {
    frequencies[i] = std::cos(float(i) / 73);
    frequencies[i + 1] = std::sin(float(i) / 73);
  }
  const Device<std::uint16_t> x(input), w(weight), y(input.size());
  const Device<float> rotary(frequencies);
  image::NormalizeRows(x.data, y.data, w.data, nullptr, rows * heads, dim,
                       image::Norm::kRms, 1e-6F, nullptr);
  const auto normalized = y.Read(input.size());
  for (const int pitch : {image::HeadBlock(dim), 2 * image::HeadBlock(dim)})
    for (const auto pairs :
         {image::RotaryPairs::kAdjacent, image::RotaryPairs::kSplit}) {
      const std::size_t count = std::size_t(heads) * stride * pitch;
      const Device<std::uint16_t> blocks(count);
      image::NormalizeRotary128(x.data, blocks.data, w.data, rotary.data, rows,
                                heads, stride, pitch, 1e-6F, pairs, nullptr);
      const auto actual = blocks.Read(count);
      const bool split = pairs == image::RotaryPairs::kSplit;
      for (int row = 0; row < rows; ++row)
        for (int head = 0; head < heads; ++head)
          for (int d = 0; d < dim; ++d) {
            const auto* values = &normalized[(row * heads + head) * dim];
            const auto* rotation =
                &frequencies[row * dim + (split ? d % 64 * 2 : d / 2 * 2)];
            // Keep the production operator's separate FP32 products.
            volatile float a = Float(values[d]), b = Float(values[d ^ 1]);
            if (split) {
              a = Float(Bf16(a * Float(Bf16(rotation[0]))));
              b = Float(Bf16(Float(values[d ^ 64]) * Float(Bf16(rotation[1]))));
            } else {
              a = a * rotation[0];
              b = b * rotation[1];
            }
            const bool second = split ? d >= 64 : d % 2;
            assert(actual[std::size_t(head * stride + row / 16) * pitch +
                          d / 8 * 128 + row % 16 * 8 + d % 8] ==
                   Bf16(second ? a + b : a - b));
          }
    }
}

// Fused QKV rows in the blocks of Attention72.
void VisionHeads() {
  std::mt19937 rng(42);
  constexpr int rows = 37, heads = 16, dim = 72, blocks = 3;
  constexpr int pitch = image::HeadBlock(dim), count = heads * blocks * pitch;
  const auto input = Random(rng, rows * 3 * heads * dim);
  std::vector<float> frequencies(rows * dim);
  for (std::size_t i = 0; i < frequencies.size(); i += 2) {
    frequencies[i] = std::cos(float(i) / 31);
    frequencies[i + 1] = std::sin(float(i) / 31);
  }
  const Device<std::uint16_t> x(input), q(count), k(2 * count);
  const Device<float> rotary(frequencies);
  image::RotaryHeads72(x.data, q.data, k.data, rotary.data, rows, nullptr);
  const auto queries = q.Read(count), keys = k.Read(2 * count);
  for (int row = 0; row < blocks * 16; ++row)
    for (int head = 0; head < heads; ++head)
      for (int d = 0; d < 80; ++d) {
        const bool used = row < rows && d < dim;
        const int block = (head * blocks + row / 16) * pitch;
        const int at = d / 8 * 128 + row % 16 * 8 + d % 8;
        const auto source = [&](int part, int channel) {
          return Float(
              input[((row * 3 + part) * heads + head) * dim + channel]);
        };
        for (int part = 0; part < 2; ++part) {
          double expected = 0;
          if (used) {
            const auto* rotation = &frequencies[row * dim + d % 36 * 2];
            const double other = source(part, (d + 36) % 72);
            expected = double(source(part, d)) * rotation[0] +
                       (d < 36 ? -other : other) * rotation[1];
          }
          const double actual =
              Float(part ? keys[2 * block + at] : queries[block + at]);
          assert(std::abs(actual - expected) <=
                 0.00391 * std::abs(expected) + 1e-7);
        }
        assert(keys[2 * block + pitch + d / 16 * 256 + row % 2 * 128 +
                    d % 16 * 8 + row % 16 / 2] ==
               (used ? Fp16(source(2, d)) : 0));
      }
}

template<int Channels>
void Attention(bool masked) {
  constexpr int kBlock = image::HeadBlock(Channels);
  constexpr int kPadded = (Channels + 15) / 16 * 16;
  constexpr std::uint16_t kNan = 0x7fc1, kLargest = 0x7bff;
  std::mt19937 rng(43);
  for (int keys : {1, 40, 513, 4132, 8230}) {
    const int rows = keys == 513 ? 253 : 384;
    const int repeat = Channels == 128 && keys % 2 ? 2 : 1;
    const int key_heads = 2, heads = key_heads * repeat;
    // Alternate ordinary and sharp attention; exercise moving online maxima.
    const auto queries = Random(rng, std::size_t(heads) * rows * Channels,
                                keys == 513 ? 100 : 1);
    auto key_rows = Random(rng, std::size_t(key_heads) * keys * Channels),
         values = Random(rng, key_rows.size());
    std::vector<int> limits(rows);
    for (int q = 0; q < rows; ++q)
      limits[q] = q % 4 == 0   ? 1
                  : q % 4 == 1 ? (keys + 1) / 2
                  : q % 4 == 2 ? std::min(q + 1, keys)
                               : keys;
    std::sort(limits.begin(), limits.end());
    const int query_stride = (rows + 15) / 16 + 1;
    std::vector<std::uint16_t> packed(
        std::size_t(heads) * query_stride * kBlock, kNan);
    for (int head = 0; head < heads; ++head)
      for (int row = 0; row < rows; ++row)
        for (int d = 0; d < kPadded; ++d)
          packed[std::size_t(head * query_stride + row / 16) * kBlock +
                 d / 8 * 128 + row % 16 * 8 + d % 8] =
              d < Channels
                  ? queries[(std::size_t(head) * rows + row) * Channels + d]
                  : 0;
    const Device<std::uint16_t> q(packed);
    const Device<int> device_limits(limits);
    // The keys in up to three spans with spare blocks, for `count` queries
    // from `start`. Rows past a span, and those from `hidden` on, hold NaN
    // keys and the largest finite values.
    const auto run = [&](std::array<int, 3> sizes, const int* mask,
                         int start = 0, int count = 0, int hidden = 8230) {
      if (!count)
        count = rows;
      std::vector<std::unique_ptr<Device<std::uint16_t>>> parts;
      image::KeySpans spans;
      spans.repeat = repeat;
      for (int s = 0, first = 0; s < 3; first += sizes[s], ++s) {
        const int stride = (sizes[s] + 15) / 16 + s;
        std::vector<std::uint16_t> part(
            std::size_t(key_heads) * stride * 2 * kBlock + 2048, kLargest);
        for (int head = 0; head < key_heads; ++head)
          for (int row = 0; row < stride * 16; ++row)
            for (int d = 0; d < kPadded; ++d) {
              auto* block =
                  &part[std::size_t(head * stride + row / 16) * 2 * kBlock];
              const auto from =
                  (std::size_t(head) * keys + first + row) * Channels + d;
              const bool used = row < std::min(sizes[s], hidden - first);
              auto& key = block[d / 8 * 128 + row % 16 * 8 + d % 8];
              if (!used) {
                key = kNan;
                continue;
              }
              key = d < Channels ? key_rows[from] : 0;
              block[kBlock + d / 16 * 256 + row % 2 * 128 + d % 16 * 8 +
                    row % 16 / 2] =
                  d < Channels ? Fp16(Float(values[from])) : 0;
            }
        parts.push_back(std::make_unique<Device<std::uint16_t>>(part));
        spans.data[s] = parts.back()->data;
        spans.stride[s] = stride;
        spans.rows[s] = sizes[s];
      }
      const std::size_t size =
          (Channels == 128 ? image::PaddedRows(count) : std::size_t(count)) *
          heads * Channels;
      const Device<std::uint16_t> guarded(
          std::vector<std::uint16_t>(size + 2 * kGuards, kGuard));
      auto* output = guarded.data + kGuards;
      const auto* first = q.data + std::size_t(start) / 16 * kBlock;
      if constexpr (Channels == 128)
        image::Attention128(first, query_stride, spans, output, heads, count,
                            nullptr, mask ? mask + start : nullptr);
      else
        image::Attention72(first, query_stride, spans, output, heads, count,
                           nullptr);
      auto values = guarded.Read(size + 2 * kGuards);
      for (std::size_t i = 0; i < kGuards; ++i)
        assert(values[i] == kGuard && values[kGuards + size + i] == kGuard);
      values.erase(values.begin(), values.begin() + kGuards);
      values.resize(size);
      return values;
    };
    const auto at = [&](int count, int query, int column) {
      return Channels == 128 ? Packed(count, query, column)
                             : std::size_t(query) * heads * Channels + column;
    };
    const auto check = [&](const std::vector<std::uint16_t>& output) {
      double error = 0, total = 0;
      for (int sample = 0; sample < 256; ++sample) {
        const int head = sample % heads, query = sample * 17 % rows;
        const int channel = sample * 23 % Channels;
        const int visible = masked ? limits[query] : keys;
        const auto* x = &queries[(std::size_t(head) * rows + query) * Channels];
        const auto first = std::size_t(head / repeat) * keys * Channels;
        std::vector<double> logits(visible);
        for (int i = 0; i < visible; ++i) {
          for (int d = 0; d < Channels; ++d)
            logits[i] += double(Float(x[d])) *
                         Float(key_rows[first + std::size_t(i) * Channels + d]);
          logits[i] /= std::sqrt(double(Channels));
        }
        const double maximum = *std::max_element(logits.begin(), logits.end());
        double sum = 0, expected = 0, magnitude = 0;
        for (int i = 0; i < visible; ++i) {
          const double p = std::exp(logits[i] - maximum);
          const double v =
              Float(values[first + std::size_t(i) * Channels + channel]);
          sum += p;
          expected += p * v;
          magnitude += p * std::abs(v);
        }
        expected /= sum;
        magnitude /= sum;
        const double delta =
            Float(output[at(rows, query, head * Channels + channel)]) -
            expected;
        // Half a BF16 step, and half an FP16 step of every probability.
        assert(std::abs(delta) <=
               0.00391 * std::abs(expected) + 0.0005 * magnitude);
        error += delta * delta;
        total += magnitude * magnitude;
      }
      assert(std::sqrt(error / total) < 0.0025);
    };
    const int* mask = masked ? device_limits.data : nullptr;
    const auto output = run({keys, 0, 0}, mask);
    check(output);
    assert(run({keys, 0, 0}, mask) == output);
    // Any range of queries keeps every operation.
    for (auto [start, count] :
         {std::pair{0, 16}, {16, rows - 16}, {rows / 32 * 16, 7}}) {
      const auto part = run({keys, 0, 0}, mask, start, count);
      for (int query = 0; query < count; ++query)
        for (int k = 0; k < heads * Channels; ++k) {
          const auto value = part[at(count, query, k)];
          assert(std::isfinite(Float(value)));
          assert(value == output[at(rows, start + query, k)]);
        }
    }
    if (keys >= 40) {
      // Spans of whole blocks keep every operation.
      const int whole = keys / 48 * 16;
      assert(run({whole, 16, keys - whole - 16}, mask) == output);
      check(run({keys / 3, keys / 2 - keys / 3, keys - keys / 2}, mask));
      check(run({keys - 40, 9, 31}, mask));
    }
    if (masked) {
      const Device<int> all(std::vector<int>(rows, keys));
      assert(run({keys, 0, 0}, all.data) == run({keys, 0, 0}, nullptr));
      // Keys that no query sees do not change a bit. Pairs of visible keys
      // cancel, which leaves only the rounding of the sums.
      const int visible = (keys + 1) / 2;
      for (int head = 0; head < key_heads; ++head)
        for (int i = 0; i < visible / 2 * Channels; ++i) {
          const auto from = std::size_t(head) * keys * Channels + i;
          const auto to = from + visible / 2 * Channels;
          key_rows[to] = key_rows[from];
          values[to] = values[from] ^ 0x8000;
        }
      const Device<int> some(std::vector<int>(rows, visible));
      assert(run({keys, 0, 0}, some.data, 0, 0, visible) ==
             run({keys, 0, 0}, some.data));
      // Neither do keys that only other queries of a block of 16 see.
      std::vector<int> mixed(16, keys);
      std::fill_n(mixed.begin(), 11, visible);
      std::fill_n(mixed.begin(), 3, std::max(visible - 2, 1));
      const Device<int> few(mixed);
      const auto every = run({keys, 0, 0}, few.data, 0, 16);
      const auto own = run({keys, 0, 0}, few.data, 0, 16, visible);
      for (int query = 0; query < 11; ++query)
        for (int k = 0; k < heads * Channels; ++k)
          assert(own[at(16, query, k)] == every[at(16, query, k)]);
    }
  }
}

void PackedLayout() {
  for (int rows : {1, 15, 16, 17, 129})
    for (int cols : {16, 48, 64, 128, 1296, 4096}) {
      std::vector<std::uint16_t> input(std::size_t(rows) * cols);
      for (std::size_t i = 0; i < input.size(); ++i)
        input[i] = (i * 17) % 65535;
      const int padded = image::PaddedRows(rows);
      const Device<std::uint16_t> x(input), y(std::size_t(padded) * cols);
      image::PackDense16(x.data, y.data, rows, cols, nullptr);
      const auto output = y.Read(std::size_t(padded) * cols);
      for (int row = 0; row < padded; ++row)
        for (int k = 0; k < cols; ++k)
          assert(output[Packed(rows, row, k)] ==
                 (row < rows ? input[std::size_t(row) * cols + k] : 0));
    }
}

void Dense() {
  // Rejected shapes must leave their output untouched (and need no allocation).
  assert(!image::DenseBf16(nullptr, nullptr, nullptr, 0, 4096, 4096, nullptr));
  assert(
      !image::DenseBf16(nullptr, nullptr, nullptr, 4096, 1152, 4096, nullptr));
  assert(
      !image::DenseBf16(nullptr, nullptr, nullptr, 4096, 4096, 4095, nullptr));
  assert(!image::DenseSwiGlu(nullptr, nullptr, nullptr, nullptr, 1, 4096, 4096,
                             nullptr));
  std::mt19937 rng(47);
  for (auto [rows, channels, inner] : {std::tuple{1, 4096, 4096},
                                       {36, 12288, 4096},
                                       {36, 1024, 4096},
                                       {300, 1024, 4096},
                                       {256, 4096, 12288},
                                       {2500, 12288, 4096},
                                       {4096, 4096, 4096},
                                       {4097, 12288, 4096},
                                       {4372, 4096, 12288},
                                       {8230, 4096, 4096},
                                       {1, 4096, 64},
                                       {4097, 4096, 64},
                                       {1, 64, 4096},
                                       {31, 64, 4096},
                                       {32, 64, 4096},
                                       {33, 64, 4096},
                                       {256, 64, 4096},
                                       {4096, 64, 4096}}) {
    const float limit = channels == 12288 ? 0.25F : 1;
    const std::size_t count = std::size_t(rows) * channels;
    const auto weights = Random(rng, std::size_t(channels) * inner, limit),
               input = Random(rng, std::size_t(rows) * inner, limit);
    const Device<std::uint16_t> w(weights), x(input), packed_w(weights.size()),
        packed_x(image::PaddedRows(rows) * inner + 2048), y(count);
    image::PackDense16(w.data, packed_w.data, channels, inner, nullptr);
    image::PackDense16(x.data, packed_x.data, rows, inner, nullptr);
    const auto project = [&](const Device<std::uint16_t>& weight) {
      assert(image::DenseBf16(weight.data, packed_x.data, y.data, rows,
                              channels, inner, nullptr));
      return y.Read(count);
    };
    const auto output = project(packed_w);
    assert(output == project(packed_w));
    assert(std::all_of(output.begin(), output.end(),
                       [](auto value) { return std::isfinite(Float(value)); }));
    double error = 0, magnitude = 0;
    for (int sample = 0; sample < 256; ++sample) {
      const int row =
          sample % 2 ? rows - 1 - (sample / 2 % rows) : sample * 73 % rows;
      const int channel = sample % 2 ? channels - 1 - sample / 2 % channels
                                     : sample * 199 % channels;
      double expected = 0, absolute_sum = 0;
      for (int k = 0; k < inner; ++k) {
        const double product =
            double(Float(weights[std::size_t(channel) * inner + k])) *
            Float(input[std::size_t(row) * inner + k]);
        expected += product;
        absolute_sum += std::abs(product);
      }
      const double delta =
          Float(output[std::size_t(row) * channels + channel]) - expected;
      assert(std::abs(delta) <=
             0.00391 * std::abs(expected) + 1e-5 * absolute_sum);
      error += delta * delta;
      magnitude += expected * expected;
    }
    assert(std::sqrt(error / magnitude) < 0.004);
    if (inner == 4096 && (channels == 1024 || channels == 4096)) {
      // The same projection in the value blocks of Attention128.
      constexpr int pitch = 2 * image::HeadBlock(128);
      const int heads = channels / 128, stride = (rows + 15) / 16 + 1;
      const std::size_t size = std::size_t(heads) * stride * pitch;
      const Device<std::uint16_t> blocks(size);
      image::DenseValues(packed_w.data, packed_x.data, blocks.data, stride,
                         rows, channels, nullptr);
      const auto values = blocks.Read(size);
      for (int row = 0; row < (rows + 15) / 16 * 16; ++row)
        for (int channel = 0; channel < channels; ++channel) {
          const int d = channel % 128;
          const auto actual =
              values[std::size_t(channel / 128 * stride + row / 16) * pitch +
                     pitch / 2 + d / 16 * 256 + row % 2 * 128 + d % 16 * 8 +
                     row % 16 / 2];
          const float expected =
              row < rows ? Float(output[std::size_t(row) * channels + channel])
                         : 0;
          // Smaller values are subnormal in FP16.
          if (expected == 0 || std::abs(expected) >= 1e-4F)
            assert((actual & (expected == 0 ? 0x7fff : 0xffff)) ==
                   Fp16(expected));
        }
    }
    if (channels == 12288) {
      // Independent gate/up weights, including unsaturated SiLU values. Check
      // fusion and packed output against separately qualified projections.
      const Device<std::uint16_t> up_weights(
          Random(rng, weights.size(), limit)),
          packed_up(weights.size());
      image::PackDense16(up_weights.data, packed_up.data, channels, inner,
                         nullptr);
      const auto up = project(packed_up);
      const std::size_t size = image::PaddedRows(rows) * channels;
      const Device<std::uint16_t> activated(size);
      assert(image::DenseSwiGlu(packed_w.data, packed_up.data, packed_x.data,
                                activated.data, rows, channels, inner,
                                nullptr));
      const auto fused = activated.Read(size);
      for (int row = 0; row < rows; ++row)
        for (int channel = 0; channel < channels; ++channel) {
          const auto index = std::size_t(row) * channels + channel;
          const double gate = Float(output[index]);
          const float silu = Float(Bf16(gate / (1 + std::exp(-gate))));
          const float expected = Float(Bf16(silu * Float(up[index])));
          const float actual = Float(fused[Packed(rows, row, channel)]);
          assert(std::isfinite(actual));
          assert(std::abs(actual - expected) <=
                 0.00782 * std::abs(expected) + 1e-7);
        }
    }
  }
}

// Weights ordered by tap, and pixels in blocks with a zero border.
void ConvolutionLayout() {
  std::mt19937 rng(67);
  for (int kernel : {1, 3})
    for (int channels : {4, 16, 96, 1152}) {
      constexpr int outputs = 5;
      const int taps = kernel * kernel;
      const int columns = image::ConvolutionColumns(channels, kernel);
      assert(columns == (channels + 15) / 16 * 16 * taps);
      const auto weights = Random(rng, std::size_t(outputs) * channels * taps);
      const Device<std::uint16_t> w(weights), y(std::size_t(outputs) * columns);
      image::OrderConvolution(w.data, y.data, outputs, channels, kernel,
                              nullptr);
      const auto ordered = y.Read(std::size_t(outputs) * columns);
      for (int output = 0; output < outputs; ++output)
        for (int c = 0; c < columns / taps; ++c)
          for (int tap = 0; tap < taps; ++tap)
            assert(ordered[std::size_t(output) * columns +
                           (c / 16 * taps + tap) * 16 + c % 16] ==
                   (c < channels
                        ? weights[(std::size_t(output) * channels + c) * taps +
                                  tap]
                        : 0));
    }
  for (int channels : {4, 64, 96, 144, 1152})
    for (auto [height, width] : {std::pair{5, 7}, {3, 300}}) {
      const int pixels = height * width, padded = (channels + 15) / 16 * 16;
      const auto input = Random(rng, std::size_t(pixels) * channels),
                 gamma = Random(rng, padded);
      const std::size_t count =
          image::ImageBlockValues(height, width, channels);
      const Device<std::uint16_t> x(input), g(gamma), plain(input.size()),
          y(count);
      for (bool normalize : {false, true}) {
        // Only the channel counts of the VAE have a norm.
        if (normalize && channels < 96) {
          assert(!image::PackImage(x.data, g.data, y.data, height, width,
                                   channels, nullptr));
          continue;
        }
        auto expected = input;
        if (normalize) {
          image::NormalizeRows(x.data, plain.data, g.data, nullptr, pixels,
                               channels, image::Norm::kVae, 1e-6F, nullptr,
                               true);
          expected = plain.Read(input.size());
        }
        assert(image::PackImage(x.data, normalize ? g.data : nullptr, y.data,
                                height, width, channels, nullptr));
        const auto actual = y.Read(count);
        std::size_t different = 0;
        for (int row = -1; row <= height; ++row)
          for (int column = -1; column <= width; ++column)
            for (int c = 0; c < padded; ++c) {
              const auto block = std::size_t(row + 1) * padded / 8 + c / 8;
              const bool inside = row >= 0 && row < height && column >= 0 &&
                                  column < width && c < channels;
              const auto value =
                  actual[(block * (width + 2) + column + 1) * 8 + c % 8];
              const auto from = (std::size_t(row) * width + column) * channels;
              // Norms leave signed zeros around the image.
              const float wanted = inside ? Float(expected[from + c]) : 0;
              different += Float(value) != wanted;
              assert(std::abs(Float(value) - wanted) <=
                     0.0157 * std::abs(wanted));
            }
        // Squares add up in another order, which can move a norm by an FP32
        // step.
        assert(different <= (normalize ? count / 10000 : 0));
      }
    }
}

void Convolution() {
  using enum image::Sampling;
  // Five channels, and an odd size to halve.
  for (auto [channels, kernel, sampling] :
       {std::tuple{5, 3, kSame}, {96, 3, kHalf}})
    assert(!image::Convolve(nullptr, nullptr, nullptr, nullptr, nullptr, 5, 7,
                            channels, 96, kernel, sampling, nullptr));
  std::mt19937 rng(71);
  for (auto [channels, outputs, kernel, sampling] :
       {std::tuple{4, 96, 3, kSame},
        {64, 1152, 3, kSame},
        {96, 4, 3, kSame},
        {96, 96, 3, kHalf},
        {144, 144, 3, kSame},
        {288, 288, 3, kSame},
        {384, 192, 3, kDouble},
        {576, 288, 3, kDouble},
        {1152, 128, 3, kSame},
        {1152, 1152, 3, kSame},
        {64, 64, 1, kSame},
        {128, 128, 1, kSame},
        {96, 192, 1, kSame},
        {288, 144, 1, kSame},
        {1152, 1152, 1, kSame}})
    for (auto [height, width] :
         {std::pair{2, 2}, {2, 30}, {3, 34}, {6, 14}, {4, 64}, {2, 130}}) {
      if (sampling == kHalf && height % 2)
        continue;
      const int taps = kernel * kernel;
      const int down = sampling == kHalf ? 2 : 1;
      const int up = sampling == kDouble ? 2 : 1;
      const int out_width = width * up / down;
      const int rows = height * up / down * out_width;
      const int before = kernel == 3 && down == 1;
      const int columns = image::ConvolutionColumns(channels, kernel);
      const std::size_t count = std::size_t(rows) * outputs;
      const auto weights = Random(rng, std::size_t(outputs) * channels * taps),
                 bias = Random(rng, outputs), residual = Random(rng, count);
      auto input = Random(rng, std::size_t(height) * width * channels);
      // 1x1 kernels read whole tiles.
      input.resize(
          std::max(input.size(), std::size_t(image::kConvolveRows) * channels),
          0x7fc1);
      const Device<std::uint16_t> x(input), w(weights), b(bias), r(residual),
          ordered(std::size_t(outputs) * columns),
          packed(image::PaddedRows(outputs) * columns),
          blocks(image::ImageBlockValues(height, width, channels) + 2048),
          y(std::vector<std::uint16_t>(count + kGuards, kGuard));
      image::OrderConvolution(w.data, ordered.data, outputs, channels, kernel,
                              nullptr);
      image::PackDense16(ordered.data, packed.data, outputs, columns, nullptr);
      if (kernel == 3)
        assert(image::PackImage(x.data, nullptr, blocks.data, height, width,
                                channels, nullptr));
      for (int terms = 0; terms < 3; ++terms) {
        const auto run = [&] {
          assert(image::Convolve(kernel == 3 ? blocks.data : x.data,
                                 packed.data, terms > 0 ? b.data : nullptr,
                                 terms > 1 ? r.data : nullptr, y.data, height,
                                 width, channels, outputs, kernel, sampling,
                                 nullptr));
          auto values = y.Read(count + kGuards);
          for (std::size_t i = 0; i < kGuards; ++i)
            assert(values[count + i] == kGuard);
          values.resize(count);
          return values;
        };
        const auto output = run();
        assert(output == run());
        double error = 0, magnitude = 0;
        for (int sample = 0; sample < 256; ++sample) {
          const int pixel =
              sample % 2 ? rows - 1 - sample / 2 % rows : sample * 13 % rows;
          const int channel = sample * 23 % outputs;
          double sum = 0, absolute_sum = 0;
          for (int tap = 0; tap < taps; ++tap) {
            const int row = pixel / out_width * down - before + tap / kernel;
            const int column = pixel % out_width * down - before + tap % kernel;
            if (row < 0 || column < 0 || row >= height * up ||
                column >= width * up)
              continue;
            for (int c = 0; c < channels; ++c) {
              const double product =
                  double(Float(
                      input[(std::size_t(row / up) * width + column / up) *
                                channels +
                            c])) *
                  Float(weights[(std::size_t(channel) * channels + c) * taps +
                                tap]);
              sum += product;
              absolute_sum += std::abs(product);
            }
          }
          const std::size_t at = std::size_t(pixel) * outputs + channel;
          // The product rounds before the bias, and before the residual.
          double bound = 0.00391 * std::abs(sum) + 1e-5 * absolute_sum;
          double expected = sum;
          if (terms > 0) {
            expected += Float(bias[channel]);
            bound += 0.00391 * std::abs(expected);
          }
          if (terms > 1) {
            expected += Float(residual[at]);
            bound += 0.00391 * std::abs(expected);
          }
          const double delta = Float(output[at]) - expected;
          assert(std::abs(delta) <= 1.01 * bound);
          error += delta * delta;
          magnitude += sum * sum;
        }
        assert(std::sqrt(error / magnitude) < 0.004);
      }
    }
}

void LoraMerge() {
  hipblasHandle_t blas{};
  if (hipblasCreate(&blas) != HIPBLAS_STATUS_SUCCESS)
    throw std::runtime_error("hipblasCreate failed");
  std::mt19937 rng(97);
  std::uniform_real_distribution<float> uniform(-1, 1), spread(0.8F, 1.2F);
  for (auto [rows, cols, rank] :
       {std::tuple{96, 80, 5}, {96, 80, 1}, {1, 80, 5}}) {
    const auto random = [&](std::size_t count) {
      std::vector<float> values(count);
      for (float& value : values)
        value = uniform(rng);
      return values;
    };
    const std::size_t count = std::size_t(rows) * cols;
    const auto weight = random(count), up = random(std::size_t(rows) * rank),
               down = random(std::size_t(rank) * cols);
    float max_weight = 0;
    for (float value : weight)
      max_weight = std::max(max_weight, std::abs(value));
    std::vector<double> norms(rows);
    std::vector<float> magnitude(rows);
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < cols; ++c)
        norms[r] += double(weight[r * cols + c]) * weight[r * cols + c];
      norms[r] = std::sqrt(norms[r]);
      magnitude[r] = static_cast<float>(norms[r] * spread(rng));
    }
    Device<float> w(count), delta(count), u(up.size()), d(down.size()),
        m(magnitude.size());
    image::Check(
        hipMemcpy(u.data, up.data(), up.size() * 4, hipMemcpyHostToDevice));
    image::Check(
        hipMemcpy(d.data, down.data(), down.size() * 4, hipMemcpyHostToDevice));
    image::Check(hipMemcpy(m.data, magnitude.data(), magnitude.size() * 4,
                           hipMemcpyHostToDevice));
    constexpr float kScale = 0.37F;
    image::Check(
        hipMemcpy(w.data, weight.data(), count * 4, hipMemcpyHostToDevice));
    image::LoraDiff(w.data, w.data, count, kScale, nullptr);
    image::Check(hipGetLastError());
    image::Check(hipDeviceSynchronize());
    std::vector<float> sums(count);
    image::Check(
        hipMemcpy(sums.data(), w.data, count * 4, hipMemcpyDeviceToHost));
    for (std::size_t i = 0; i < count; ++i)
      assert(sums[i] == std::fma(kScale, weight[i], weight[i]));
    const auto run = [&](float strength, bool dora) {
      image::Check(
          hipMemcpy(w.data, weight.data(), count * 4, hipMemcpyHostToDevice));
      if (dora) {
        image::Check(hipMemset(delta.data, 0, count * 4));
        image::LoraLowRank(blas, delta.data, u.data, d.data, rows, cols, rank,
                           kScale);
        image::LoraDora(w.data, delta.data, m.data, rows, cols, strength,
                        nullptr);
      } else {
        image::LoraLowRank(blas, w.data, u.data, d.data, rows, cols, rank,
                           kScale * strength);
      }
      image::Check(hipGetLastError());
      image::Check(hipDeviceSynchronize());
      std::vector<float> result(count);
      image::Check(
          hipMemcpy(result.data(), w.data, count * 4, hipMemcpyDeviceToHost));
      return result;
    };
    for (auto [strength, dora] :
         {std::pair{1.0F, false}, {0.6F, false}, {1.0F, true}, {0.6F, true}}) {
      const auto actual = run(strength, dora);
      assert(run(strength, dora) == actual);
      double max_error = 0;
      for (int r = 0; r < rows; ++r) {
        // ComfyUI DoRA divides by the pre-update row norm plus FP32 epsilon.
        const double scale = magnitude[r] / (norms[r] + FLT_EPSILON);
        for (int c = 0; c < cols; ++c) {
          double product = 0;
          for (int k = 0; k < rank; ++k)
            product += double(up[r * rank + k]) * down[k * cols + c];
          const double base = weight[r * cols + c];
          double expected = base + kScale * strength * product;
          if (dora) {
            const double calc = (base + kScale * product) * scale;
            expected = base + strength * (calc - base);
          }
          max_error =
              std::max(max_error, std::abs(actual[r * cols + c] - expected));
        }
      }
      assert(max_error <= 1e-5 * max_weight);
    }
  }
  (void)hipblasDestroy(blas);
}

void RelativeL1() {
  std::mt19937 rng(103);
  for (const std::size_t count : {std::size_t{1}, std::size_t{257},
                                  std::size_t{65536}, std::size_t{262144}}) {
    const auto a = Random(rng, count);
    const auto b = Random(rng, count);
    double expected_diff = 0.0, expected_ref = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
      expected_diff += std::abs(double(Float(a[i])) - double(Float(b[i])));
      expected_ref += std::abs(double(Float(b[i])));
    }
    const int blocks =
        static_cast<int>(std::min<std::size_t>(256, (count + 255) / 256));
    const Device<std::uint16_t> da(a), db(b);
    const Device<double> partials(static_cast<std::size_t>(blocks) * 2);
    image::RelativeL1Partials(da.data, db.data, partials.data, count, blocks,
                              nullptr);
    image::Check(hipGetLastError());
    const auto host = partials.Read(static_cast<std::size_t>(blocks) * 2);
    double diff = 0.0, ref = 0.0;
    for (int i = 0; i < blocks; ++i) {
      diff += host[static_cast<std::size_t>(i) * 2];
      ref += host[static_cast<std::size_t>(i) * 2 + 1];
    }
    assert(std::abs(diff - expected_diff) <= 1e-11 * (expected_diff + 1.0));
    assert(std::abs(ref - expected_ref) <= 1e-11 * (expected_ref + 1.0));
    // Identical tensors produce exact zero diff.
    image::RelativeL1Partials(da.data, da.data, partials.data, count, blocks,
                              nullptr);
    const auto same = partials.Read(static_cast<std::size_t>(blocks) * 2);
    double same_diff = 0.0;
    for (int i = 0; i < blocks; ++i)
      same_diff += same[static_cast<std::size_t>(i) * 2];
    assert(same_diff == 0.0);
  }
}
}  // namespace

int main() {
  int devices = 0;
  image::Check(hipGetDeviceCount(&devices));
  if (!devices)
    return 77;
  Conversion();
  Normalization();
  Rotary();
  VisionHeads();
  Attention<128>(false);
  Attention<128>(true);
  Attention<72>(false);
  PackedLayout();
  Dense();
  ConvolutionLayout();
  Convolution();
  LoraMerge();
  RelativeL1();
  std::cout << "Qwen-Image exact layouts and attention/projection FP64 oracles "
               "passed\n";
}
