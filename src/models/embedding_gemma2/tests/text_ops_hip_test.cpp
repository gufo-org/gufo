// The text encoder's kernels against FP64 oracles that read plain row-major
// operands. Batches hold sequences of many lengths with rows between them.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

#include "src/models/embedding_gemma2/hip/text_ops.hpp"
#include "src/models/embedding_gemma2/tests/hip_oracle.hpp"

namespace hip = gufo::models::embedding_gemma2::hip;
using namespace gufo::models::embedding_gemma2::oracle;

namespace {

constexpr float kEpsilon = 1e-6F;

struct Batch {
  std::vector<hip::RowBounds> bounds;
  std::vector<std::uint32_t> first, length;
  std::uint32_t rows() const {
    return static_cast<std::uint32_t>(bounds.size());
  }
};
Batch Place(const std::vector<std::uint32_t>& lengths) {
  Batch b;
  for (const std::uint32_t n : lengths) {
    const std::uint32_t first = b.rows();
    b.first.push_back(first);
    b.length.push_back(n);
    for (std::uint32_t t = 0; t < n; ++t)
      b.bounds.push_back({first, first + n, t});
    b.bounds.resize((b.bounds.size() + 15) / 16 * 16, hip::RowBounds{});
  }
  return b;
}

// Batches run in chunks of so many rows here.
constexpr std::uint32_t kChunk = 192;

Matrix Rows(const Matrix& m, std::uint32_t first, std::uint32_t count) {
  const auto begin = m.data.begin() + std::size_t{first} * m.columns;
  return {count, m.columns, {begin, begin + std::size_t{count} * m.columns}};
}

// Where the packed queries and keys have a channel of a head.
std::uint32_t Paired(std::uint32_t channel, std::uint32_t head_dim) {
  const std::uint32_t pair = channel % (head_dim / 2);
  return pair / 32 * 64 + pair % 32 + (channel < head_dim / 2 ? 0 : 32);
}

void TestQkv(std::uint32_t head_dim, const std::vector<std::uint32_t>& lengths,
             hipStream_t stream) {
  constexpr std::uint32_t kInner = 512;
  const hip::QkvLayout layout{4, 2, head_dim};
  const Batch batch = Place(lengths);
  const std::uint32_t rows = batch.rows();
  std::mt19937 rng(head_dim + rows);
  const Matrix weight = Random(8 * head_dim, kInner, 0.08F, &rng);
  const Matrix input = Random(rows, kInner, 1.0F, &rng);
  const Matrix query_norm = Random(1, head_dim, 1.0F, &rng);
  const Matrix key_norm = Random(1, head_dim, 1.0F, &rng);
  const std::uint32_t positions =
      *std::max_element(lengths.begin(), lengths.end());
  std::vector<float> rotary(std::size_t{positions} * head_dim);
  for (std::uint32_t p = 0; p < positions; ++p) {
    for (std::uint32_t i = 0; i < head_dim / 2; ++i) {
      const double angle = p * std::pow(10000.0, -2.0 * i / head_dim);
      rotary[p * head_dim + i] = static_cast<float>(std::cos(angle));
      rotary[p * head_dim + head_dim / 2 + i] =
          static_cast<float>(std::sin(angle));
    }
  }
  std::vector<Bf16> packed(weight.data.size());
  hip::PackQkvWeights(weight.data.data(), layout, kInner, packed.data());
  const Device<Bf16> w(packed), qn(query_norm.data), kn(key_norm.data);
  const Device<float> turn(rotary);
  const Device<hip::RowBounds> bounds(batch.bounds);
  const std::size_t head_size = std::size_t{rows} * head_dim;
  const Device<Bf16> q(std::vector<Bf16>(head_size * 4)),
      k(std::vector<Bf16>(head_size * 2)), v(std::vector<Bf16>(head_size * 2));
  for (std::uint32_t first = 0; first < rows; first += kChunk) {
    const std::uint32_t count = std::min(rows - first, kChunk);
    const Device<Bf16> x(Packed(Rows(input, first, count)));
    Check(
        hip::LaunchQkv(w.get(), x.get(), qn.get(), kn.get(), turn.get(),
                       bounds.get(), q.get(), k.get(), v.get(),
                       {rows, first, count}, layout, kInner, kEpsilon, stream),
        "supported geometry");
    Ok(hipStreamSynchronize(stream));
  }
  const std::vector<Bf16> query = q.Read(stream), key = k.Read(stream),
                          value = v.Read(stream);
  double worst = 0.0;
  for (std::uint32_t r = 0; r < rows; r += Step(rows)) {
    for (std::uint32_t head = 0; head < 8; ++head) {
      std::vector<Exact> x64(head_dim);
      double squares = 0.0;
      for (std::uint32_t c = 0; c < head_dim; ++c) {
        x64[c] = Dot(input, r, weight, head * head_dim + c);
        squares += x64[c].sum * x64[c].sum;
      }
      const double scale = 1.0 / std::sqrt(squares / head_dim + kEpsilon);
      const auto compare = [&](Bf16 actual, double expected, double magnitude) {
        const double error =
            std::abs(Load(actual) - expected) - HalfUnit(expected);
        Check(std::isfinite(error), "projection is not finite");
        worst = std::max(worst, error / (kFloatError * magnitude));
      };
      if (head >= 6) {
        for (std::uint32_t c = 0; c < head_dim; ++c)
          compare(value[(head - 6) * head_size +
                        hip::PackedValueIndex(head_dim, r, c)],
                  x64[c].sum * scale, x64[c].magnitude * scale);
        continue;
      }
      const bool is_query = head < 4;
      const Matrix& norm = is_query ? query_norm : key_norm;
      const Bf16* target = is_query ? query.data() + head * head_size
                                    : key.data() + (head - 4) * head_size;
      const std::uint32_t half = head_dim / 2;
      const float* t = rotary.data() + batch.bounds[r].position * head_dim;
      for (std::uint32_t i = 0; i < half; ++i) {
        const double na = norm.at(0, i) * scale,
                     nb = norm.at(0, half + i) * scale;
        const double a = x64[i].sum * na, b = x64[half + i].sum * nb;
        const double magnitude = x64[i].magnitude * std::abs(na) +
                                 x64[half + i].magnitude * std::abs(nb);
        compare(target[hip::PackedHeadIndex(head_dim, r, Paired(i, head_dim))],
                a * t[i] - b * t[half + i], magnitude);
        compare(target[hip::PackedHeadIndex(head_dim, r,
                                            Paired(half + i, head_dim))],
                b * t[i] + a * t[half + i], magnitude);
      }
    }
  }
  std::cout << "qkv " << head_dim << " rows " << rows << ": error " << worst
            << '\n';
  Check(worst < 8.0, "query, key or value differs from the oracle");
}

// Queries and keys of [row][head][channel], values of the same shape.
struct Operands {
  Matrix query, key, value;
};

std::vector<Bf16> RunAttention(const Operands& o, const Batch& batch,
                               std::uint32_t head_dim, std::uint32_t window,
                               hipStream_t stream) {
  const std::uint32_t rows = batch.rows();
  const std::size_t head_size = std::size_t{rows} * head_dim;
  std::vector<Bf16> q(head_size * 4), k(head_size * 2), v(head_size * 2);
  for (std::uint32_t r = 0; r < rows; ++r) {
    for (std::uint32_t c = 0; c < 4 * head_dim; ++c) {
      const std::uint32_t head = c / head_dim, channel = c % head_dim;
      q[head * head_size + hip::PackedHeadIndex(head_dim, r, channel)] =
          o.query.data[std::size_t{r} * o.query.columns + c];
      if (head >= 2)
        continue;
      k[head * head_size + hip::PackedHeadIndex(head_dim, r, channel)] =
          o.key.data[std::size_t{r} * o.key.columns + c];
      v[head * head_size + hip::PackedValueIndex(head_dim, r, channel)] =
          o.value.data[std::size_t{r} * o.value.columns + c];
    }
  }
  const Device<Bf16> dq(q), dk(k), dv(v);
  const Device<hip::RowBounds> bounds(batch.bounds);
  std::vector<Bf16> plain(std::size_t{rows} * 4 * head_dim);
  const std::size_t width = std::size_t{4} * head_dim;
  const Device<Bf16> out(
      std::vector<Bf16>(hip::PaddedRows(rows) * width, Bf16{0x7fc0}));
  Check(hip::LaunchAttention(dq.get(), dk.get(), dv.get(), out.get(),
                             bounds.get(), rows, kChunk, {4, 2, head_dim},
                             window, stream),
        "supported geometry");
  const std::vector<Bf16> packed = out.Read(stream);
  for (std::uint32_t r = 0; r < rows; ++r) {
    const std::uint32_t first = r / kChunk * kChunk;
    const std::uint32_t padded =
        hip::PaddedRows(std::min(rows - first, kChunk));
    for (std::uint32_t c = 0; c < width; ++c)
      plain[r * width + c] =
          packed[first * width + hip::PackedIndex(padded, r - first, c)];
  }
  return plain;
}

void TestAttention(std::uint32_t head_dim, std::uint32_t window, float scale,
                   const std::vector<std::uint32_t>& lengths,
                   hipStream_t stream) {
  const Batch batch = Place(lengths);
  const std::uint32_t rows = batch.rows();
  std::mt19937 rng(head_dim + window + rows);
  Operands o{Random(rows, 4 * head_dim, scale, &rng),
             Random(rows, 2 * head_dim, 1.0F, &rng),
             Random(rows, 2 * head_dim, 1.0F, &rng)};
  // Rows between sequences would dominate every result.
  for (std::uint32_t r = 0; r < rows; ++r) {
    if (batch.bounds[r].end != 0)
      continue;
    for (std::uint32_t c = 0; c < 2 * head_dim; ++c) {
      o.key.data[std::size_t{r} * 2 * head_dim + c] = Round(100.0F);
      o.value.data[std::size_t{r} * 2 * head_dim + c] = Round(1e6F);
    }
  }
  const std::vector<Bf16> actual =
      RunAttention(o, batch, head_dim, window, stream);
  double worst = 0.0, squared = 0.0, power = 0.0;
  for (std::uint32_t r = 0; r < rows; r += Step(rows)) {
    const hip::RowBounds b = batch.bounds[r];
    if (b.end == 0)
      continue;
    std::uint32_t low = b.begin, high = b.end;
    if (window != 0) {
      low = std::max<std::int64_t>(low, std::int64_t{r} - window);
      high = std::min(high, r + window + 1);
    }
    for (std::uint32_t head = 0; head < 4; ++head) {
      const std::uint32_t kv = head / 2 * head_dim;
      std::vector<double> p(high - low);
      for (std::uint32_t t = low; t < high; ++t)
        for (std::uint32_t c = 0; c < head_dim; ++c)
          p[t - low] +=
              o.query.at(r, head * head_dim + c) * o.key.at(t, kv + c);
      const double top = *std::max_element(p.begin(), p.end());
      double total = 0.0;
      for (double& x : p)
        total += x = std::exp(x - top);
      for (std::uint32_t c = 0; c < head_dim; c += 3) {
        double expected = 0.0, magnitude = 0.0;
        for (std::uint32_t t = low; t < high; ++t) {
          const double x = p[t - low] / total * o.value.at(t, kv + c);
          expected += x;
          magnitude += std::abs(x);
        }
        const double difference =
            Load(actual[(std::size_t{r} * 4 + head) * head_dim + c]) - expected;
        squared += difference * difference;
        power += expected * expected;
        const double error = std::abs(difference) - HalfUnit(expected);
        Check(std::isfinite(error), "attention is not finite");
        // The weights are BF16, with a relative error of up to 2^-9 each, and
        // so is their sum.
        worst = std::max(worst, error / (std::ldexp(magnitude, -8) + 1e-30));
      }
    }
  }
  std::cout << "attention " << head_dim << " window " << window << " rows "
            << rows << " scale " << scale << ": worst " << worst
            << " of the bound, relative L2 " << std::sqrt(squared / power)
            << '\n';
  Check(worst < 1.0, "attention differs from the oracle");
  // The largest weight of a query must be exactly 1. If it is rounded as well,
  // the cases with 2,032 rows have 2.1e-3 to 2.3e-3 instead of at most 2.0e-3.
  Check(std::sqrt(squared / power) < 2.05e-3,
        "attention is less exact than one rounding of the weights allows");

  // Every sequence alone gives the same bits.
  for (std::size_t s = 0; s < lengths.size(); ++s) {
    const Batch single = Place({lengths[s]});
    const auto part = [&](const Matrix& m) {
      return Rows(m, batch.first[s], single.rows());
    };
    const std::vector<Bf16> alone =
        RunAttention({part(o.query), part(o.key), part(o.value)}, single,
                     head_dim, window, stream);
    const std::size_t width = std::size_t{4} * head_dim;
    Check(std::equal(alone.begin(), alone.begin() + lengths[s] * width,
                     actual.begin() + batch.first[s] * width),
          "a sequence alone differs from the same one in a batch");
  }
}

void TestScaledNorm(std::uint32_t rows, hipStream_t stream) {
  constexpr std::uint32_t kWidth = 512;
  std::mt19937 rng(rows);
  const Matrix weight = Random(1, kWidth, 1.0F, &rng);
  const Matrix input = Random(rows, kWidth, 3.0F, &rng);
  std::vector<float> values(std::size_t{rows + 1} * kWidth, 7.0F);
  for (std::size_t i = 0; i < input.data.size(); ++i)
    values[i] = static_cast<float>(Load(input.data[i]));
  const Device<float> x(values);
  const Device<Bf16> w(weight.data);
  constexpr float kScale = 0.044194173F;
  hip::LaunchScaledNorm(x.get(), w.get(), rows, kWidth, kScale, kEpsilon,
                        stream);
  const std::vector<float> actual = x.Read(stream);
  for (std::uint32_t r = 0; r < rows; ++r) {
    std::vector<double> row(kWidth);
    for (std::uint32_t c = 0; c < kWidth; ++c)
      row[c] = input.at(r, c) * kScale;
    const std::vector<double> expected = Normalized(row, weight, kEpsilon);
    for (std::uint32_t c = 0; c < kWidth; ++c)
      Check(std::abs(actual[r * kWidth + c] - expected[c]) <=
                1e-6 * std::abs(expected[c]),
            "scaled norm differs from the oracle");
  }
  for (std::uint32_t c = 0; c < kWidth; ++c)
    Check(actual[rows * kWidth + c] == 7.0F,
          "scaled norm writes behind the last row");
}

void TestSumRows(hipStream_t stream) {
  constexpr std::uint32_t kWidth = 768;
  const std::vector<std::uint32_t> lengths{1, 7, 16, 33, 1000, 40};
  const Batch batch = Place(lengths);
  std::mt19937 rng(5);
  const Matrix input = Random(batch.rows(), kWidth, 1.0F, &rng);
  std::vector<float> values(input.data.size());
  std::vector<std::uint32_t> ranges;
  for (std::size_t i = 0; i < values.size(); ++i)
    values[i] = static_cast<float>(Load(input.data[i]));
  for (std::size_t s = 0; s < lengths.size(); ++s) {
    ranges.push_back(batch.first[s]);
    ranges.push_back(batch.first[s] + lengths[s]);
  }
  const Device<float> x(values),
      y(std::vector<float>(lengths.size() * kWidth, kNan));
  const Device<std::uint32_t> bounds(ranges);
  hip::LaunchSumRows(x.get(), bounds.get(), y.get(), lengths.size(), kWidth,
                     stream);
  const std::vector<float> actual = y.Read(stream);
  for (std::size_t s = 0; s < lengths.size(); ++s) {
    for (std::uint32_t c = 0; c < kWidth; ++c) {
      double sum = 0.0, magnitude = 0.0;
      for (std::uint32_t r = ranges[2 * s]; r < ranges[2 * s + 1]; ++r) {
        sum += input.at(r, c);
        magnitude += std::abs(input.at(r, c));
      }
      Check(std::abs(actual[s * kWidth + c] - sum) <=
                8.0 * kFloatError * magnitude,
            "row sums differ from the oracle");
    }
  }
}

void TestGate(std::uint32_t rows, hipStream_t stream) {
  constexpr std::uint32_t kWidth = 512, kInner = 512;
  std::mt19937 rng(rows);
  const Matrix weight = Random(kWidth, kInner, 0.08F, &rng);
  const Matrix input = Random(rows, kInner, 1.0F, &rng);
  const Matrix factor = Random(rows, kWidth, 1.0F, &rng);
  std::vector<float> factors(factor.data.size());
  for (std::size_t i = 0; i < factors.size(); ++i)
    factors[i] = static_cast<float>(Load(factor.data[i]));
  const Device<Bf16> w(PackedWeights(weight)), x(Packed(input));
  const Device<float> f(factors);
  const std::uint32_t padded = hip::PaddedRows(rows);
  const Device<Bf16> y(std::vector<Bf16>(std::size_t{padded} * kWidth));
  hip::LaunchGate(w.get(), x.get(), f.get(), rows, y.get(), kWidth, kInner,
                  stream);
  const std::vector<Bf16> actual = y.Read(stream);
  double worst = 0.0;
  for (std::uint32_t r = 0; r < rows; r += Step(rows)) {
    for (std::uint32_t c = 0; c < kWidth; ++c) {
      const Exact gate = Dot(input, r, weight, c);
      const double expected = Gelu(gate.sum) * factor.at(r, c);
      const double error =
          std::abs(Load(actual[hip::PackedIndex(padded, r, c)]) - expected) -
          HalfUnit(expected);
      Check(std::isfinite(error), "gate is not finite");
      worst =
          std::max(worst, error / (kFloatError * (1.2 * gate.magnitude + 1) *
                                   std::abs(factor.at(r, c))));
    }
  }
  std::cout << "gate " << rows << ": error " << worst << '\n';
  Check(worst < 8.0, "gate differs from the oracle");
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::cerr << "SKIP: no HIP device\n";
    return 77;
  }
  try {
    hipStream_t stream = nullptr;
    Ok(hipStreamCreate(&stream));
    const std::vector<std::uint32_t> mixed{1, 16, 17, 40, 3, 100, 31, 33};
    for (const std::uint32_t head_dim : {256U, 512U}) {
      TestQkv(head_dim, {1}, stream);
      TestQkv(head_dim, mixed, stream);
      for (const float scale : {0.02F, 0.3F, 4.0F}) {
        TestAttention(head_dim, 0, scale, mixed, stream);
        TestAttention(head_dim, 20, scale, mixed, stream);
      }
      TestAttention(head_dim, 512, 0.1F, {700, 5, 1300}, stream);
      TestAttention(head_dim, 0, 0.1F, {700, 5, 1300}, stream);
    }
    for (const std::uint32_t rows : {16U, 48U, 80U}) {
      TestScaledNorm(rows, stream);
      TestGate(rows, stream);
    }
    TestSumRows(stream);
    Ok(hipStreamDestroy(stream));
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
  std::cout << "PASS\n";
  return 0;
}
