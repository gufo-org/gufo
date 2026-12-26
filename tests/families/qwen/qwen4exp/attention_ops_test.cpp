#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_model/config.hpp"
#include "src/families/qwen/qwen4exp_model/cpu_ops.hpp"
#include "src/families/qwen/qwen4exp_model/model_traits.hpp"
#include "src/families/qwen/qwen4exp_model/ngram.hpp"
#include "src/families/qwen/qwen4exp_model/rope_scaling.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"
#include "tests/families/qwen/qwen4exp/qwen4exp_test_ops.hpp"
#include "tests/support/parallel_for.hpp"

namespace q = gufo::models::qwen4exp::rocm;
namespace qfn = gufo::models::qwen4exp;
namespace {

// The model's full-attention geometry: 24 query heads (Flash-Next; the WMMA
// cases also run Qwen4-35B-A3B's 16) over 2 KV heads, head_dim 256, 4-token
// selection blocks.
std::uint32_t kHeads = 24;
constexpr std::uint32_t kKvHeads = 2;
constexpr std::uint32_t kDim = 256;
constexpr std::uint32_t kRatio = 4;
std::uint32_t kQWidth = kHeads * kDim;
constexpr std::uint32_t kKvWidth = kKvHeads * kDim;
// The per-token kernel accumulates in FP32 over FP16 keys/values; its gated
// output (order one) stays within this of an FP64 evaluation.
constexpr double kFp64Limit = 1e-6;

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
  }
}

template<typename T>
class HipBuffer {
public:
  explicit HipBuffer(std::size_t count) : count_(count) {
    void* allocation = nullptr;
    CheckHip(hipMalloc(&allocation, bytes()), "hipMalloc");
    CheckHip(hipMemset(allocation, 0, bytes()), "hipMemset");
    data_ = static_cast<T*>(allocation);
  }
  ~HipBuffer() {
    if (data_ != nullptr) {
      (void)hipFree(data_);
    }
  }

  HipBuffer(const HipBuffer&) = delete;
  HipBuffer& operator=(const HipBuffer&) = delete;
  HipBuffer(HipBuffer&&) = delete;
  HipBuffer& operator=(HipBuffer&&) = delete;

  [[nodiscard]] T* get() noexcept { return data_; }
  [[nodiscard]] std::size_t bytes() const noexcept {
    return count_ * sizeof(T);
  }

private:
  T* data_{nullptr};
  std::size_t count_{0};
};

std::uint32_t NextRandom(std::uint32_t* state) noexcept {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

std::vector<float> MakeValues(std::size_t count, std::uint32_t seed,
                              float scale) {
  std::vector<float> values(count);
  // Chunks of the serial stream fill on worker threads, each from the state
  // the serial fill reaches at its start: the same values, in less time for
  // the deep caches.
  constexpr std::size_t kChunk = std::size_t{1} << 18;
  gufo::test::ParallelFor((count + kChunk - 1) / kChunk, [&](std::size_t c) {
    std::uint32_t state = gufo::test::XorShift32Jump(seed, c * kChunk);
    const std::size_t end = std::min(count, (c + 1) * kChunk);
    for (std::size_t i = c * kChunk; i < end; ++i) {
      values[i] = scale *
                  static_cast<float>(
                      static_cast<int>(NextRandom(&state) & 0xFFFFU) - 32768) /
                  32768.0F;
    }
  });
  return values;
}

template<typename T>
void Upload(HipBuffer<T>* destination, const std::vector<T>& source) {
  CheckHip(hipMemcpy(destination->get(), source.data(), destination->bytes(),
                     hipMemcpyHostToDevice),
           "upload");
}

template<typename T>
std::vector<T> Download(HipBuffer<T>* source, std::size_t count) {
  std::vector<T> values(count);
  CheckHip(hipMemcpy(values.data(), source->get(), source->bytes(),
                     hipMemcpyDeviceToHost),
           "download");
  return values;
}

void CheckPreparation(std::uint32_t n, std::uint32_t start,
                      std::uint32_t rotary, const qfn::YarnRope& yarn = {}) {
  const std::uint32_t stride = 2 * (kQWidth + kKvWidth);
  const std::size_t count = static_cast<std::size_t>(n) * kQWidth;
  const std::size_t cache_rows = start + n + 2;
  HipBuffer<float> packed(static_cast<std::size_t>(n) * stride);
  HipBuffer<float> q_gamma(kDim), k_gamma(kDim);
  HipBuffer<float> q_ref(count), gate_ref(count), q_out(count), gate_out(count);
  HipBuffer<float> k(static_cast<std::size_t>(n) * kKvWidth);
  HipBuffer<float> v(static_cast<std::size_t>(n) * kKvWidth);
  HipBuffer<__half> k_ref(cache_rows * kKvWidth), v_ref(cache_rows * kKvWidth);
  HipBuffer<__half> k_out(cache_rows * kKvWidth), v_out(cache_rows * kKvWidth);
  HipBuffer<std::uint32_t> pos(1);
  Upload(&packed, MakeValues(static_cast<std::size_t>(n) * stride, 17, 4.0F));
  auto qg = MakeValues(kDim, 37, 0.5F);
  auto kg = MakeValues(kDim, 91, 0.5F);
  for (auto& x : qg)
    x += 1.0F;
  for (auto& x : kg)
    x += 1.0F;
  Upload(&q_gamma, qg);
  Upload(&k_gamma, kg);

  // The decode cases also project raw indexer keys. Compare every ring slot,
  // including untouched rows and both sides of a wrap on replay.
  constexpr unsigned width = 128, capacity = 16;
  const unsigned hidden = kHeads == 16 ? 2048 : 2560;
  struct Indexer {
    explicit Indexer(unsigned hidden) : weights(width * hidden) {}
    HipBuffer<std::uint16_t> weights;
    HipBuffer<float> rows{8 * width};
    HipBuffer<float> expected{capacity * width};
    HipBuffer<float> actual{capacity * width};
  };
  std::optional<Indexer> index;
  q::RawIndexerKeys keys{};
  if (n <= 8) {
    index.emplace(hidden);
    const auto values = MakeValues(width * hidden, 71, 0.125F);
    std::vector<std::uint16_t> weights(values.size());
    for (std::size_t i = 0; i < values.size(); ++i)
      weights[i] = std::bit_cast<std::uint32_t>(values[i]) >> 16;
    Upload(&index->weights, weights);
    keys = {index->weights.get(), packed.get(), index->actual.get(), capacity,
            hidden};
  }

  struct Capture {
    hipStream_t stream{nullptr};
    hipGraph_t graph{nullptr};
    hipGraphExec_t exec{nullptr};
    Capture() {
      CheckHip(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking),
               "preparation stream");
    }
    ~Capture() {
      if (exec)
        (void)hipGraphExecDestroy(exec);
      if (graph)
        (void)hipGraphDestroy(graph);
      (void)hipStreamDestroy(stream);
    }
  } capture;
  const auto same = [&](auto* expected, auto* actual, std::size_t size,
                        const char* name, std::uint32_t replay) {
    using T = std::remove_pointer_t<decltype(expected)>;
    std::vector<T> a(size), b(size);
    CheckHip(
        hipMemcpy(a.data(), expected, size * sizeof(T), hipMemcpyDeviceToHost),
        "preparation reference");
    CheckHip(
        hipMemcpy(b.data(), actual, size * sizeof(T), hipMemcpyDeviceToHost),
        "preparation result");
    for (std::size_t i = 0; i < size; ++i) {
      if (std::memcmp(&a[i], &b[i], sizeof(T)) == 0)
        continue;
      std::cerr << "preparation n=" << n << " start=" << start
                << " rotary=" << rotary << " replay=" << replay
                << " index=" << i << " expected=" << std::hexfloat
                << static_cast<float>(a[i])
                << " actual=" << static_cast<float>(b[i]) << std::defaultfloat
                << '\n';
      throw std::runtime_error(std::string("attention preparation changed ") +
                               name);
    }
  };
  for (std::uint32_t replay = 0; replay < 2; ++replay) {
    const std::vector<std::uint32_t> position{start + replay};
    Upload(&pos, position);
    q::UnpackQGate(packed.get(), stride, q_ref.get(), gate_ref.get(), k.get(),
                   v.get(), n, kHeads, kDim, kKvWidth, nullptr);
    q::RmsNormRows(q_ref.get(), q_gamma.get(), q_ref.get(), n * kHeads, kDim, 1,
                   1e-6F, nullptr);
    q::RmsNormRows(k.get(), k_gamma.get(), k.get(), n * kKvHeads, kDim, 1,
                   1e-6F, nullptr);
    q::Rope(q_ref.get(), n, kHeads, kDim, rotary, pos.get(), 1e7F, nullptr,
            nullptr, yarn);
    q::Rope(k.get(), n, kKvHeads, kDim, rotary, pos.get(), 1e7F, nullptr,
            nullptr, yarn);
    q::StoreKv(k.get(), k_ref.get(), n, kKvWidth, pos.get(), nullptr);
    q::StoreKv(v.get(), v_ref.get(), n, kKvWidth, pos.get(), nullptr);
    if (index) {
      q::SmallGemm(keys.weights, q::WeightType::kBF16, keys.input,
                   index->rows.get(), n, width, hidden, nullptr);
      q::StoreRows(index->rows.get(), index->expected.get(), n, width,
                   pos.get(), capacity, nullptr);
    }
    CheckHip(hipDeviceSynchronize(), "preparation reference ready");
    if (replay == 0) {
      CheckHip(
          hipStreamBeginCapture(capture.stream, hipStreamCaptureModeGlobal),
          "preparation capture");
      const bool supported = q::PrepareAttention(
          packed.get(), stride, q_gamma.get(), k_gamma.get(), q_out.get(),
          gate_out.get(), k_out.get(), v_out.get(), n, kHeads, kKvHeads, kDim,
          rotary, pos.get(), 1e7F, 1e-6F, capture.stream, nullptr, false, yarn,
          keys);
      CheckHip(hipStreamEndCapture(capture.stream, &capture.graph),
               "preparation capture end");
      if (!supported)
        throw std::runtime_error("attention preparation rejected geometry");
      CheckHip(hipGraphInstantiate(&capture.exec, capture.graph, nullptr,
                                   nullptr, 0),
               "preparation instantiate");
    }
    CheckHip(hipGraphLaunch(capture.exec, capture.stream),
             "preparation replay");
    CheckHip(hipStreamSynchronize(capture.stream), "preparation ready");
    same(q_ref.get(), q_out.get(), count, "queries", replay);
    same(gate_ref.get(), gate_out.get(), count, "gates", replay);
    if (index)
      same(index->expected.get(), keys.ring, capacity * width, "raw keys",
           replay);
    // Include the neighboring cache rows and replay at a new device position.
    const std::size_t first = start == 0 ? 0 : start - 1;
    const std::size_t window = (cache_rows - first) * kKvWidth;
    same(k_ref.get() + first * kKvWidth, k_out.get() + first * kKvWidth, window,
         "key cache", replay);
    same(v_ref.get() + first * kKvWidth, v_out.get() + first * kKvWidth, window,
         "value cache", replay);
  }
  if (n >= 32) {
    // Each small prefill piece must match the full preparation, including
    // normalization rounding and absolute rotary positions.
    for (const std::uint32_t chunk : {1U, 8U, 9U, 16U, 32U}) {
      for (std::uint32_t off = 0; off < n; off += chunk) {
        Upload(&pos, std::vector<std::uint32_t>{start + 1 + off});
        if (!q::PrepareAttention(
                packed.get() + std::size_t(off) * stride, stride, q_gamma.get(),
                k_gamma.get(), q_out.get() + std::size_t(off) * kQWidth,
                gate_out.get() + std::size_t(off) * kQWidth, k_out.get(),
                v_out.get(), std::min(chunk, n - off), kHeads, kKvHeads, kDim,
                rotary, pos.get(), 1e7F, 1e-6F, nullptr, nullptr, true, yarn))
          throw std::runtime_error("prefill preparation rejected a short tail");
      }
      CheckHip(hipDeviceSynchronize(), "short prefill preparation");
      same(q_ref.get(), q_out.get(), count, "prefill queries", chunk);
      same(gate_ref.get(), gate_out.get(), count, "prefill gates", chunk);
      same(k_ref.get(), k_out.get(), cache_rows * kKvWidth, "prefill keys",
           chunk);
      same(v_ref.get(), v_out.get(), cache_rows * kKvWidth, "prefill values",
           chunk);
    }
  }
  std::cout << "attention preparation n=" << n << " start=" << start
            << " rotary=" << rotary << " yarn=" << yarn.enabled
            << ": exact, including graph positions\n";
}

qfn::YarnRope Yarn(float factor) {
  return qfn::MakeYarnRope({.factor = factor, .original_context = 262144}, 64,
                           1e7F);
}

// HF frequency of pair i in double (same ramp, 1/factor blend).
double HfFrequency(float factor, std::uint32_t i) {
  const double extrapolation = std::pow(1e7, -2.0 * i / 64.0);
  if (factor == 1.0F)
    return extrapolation;
  const double ramp = std::clamp((double(i) - 14.0) / 8.0, 0.0, 1.0);
  return extrapolation * (1.0 - ramp + ramp / factor);
}

// Unit input per pair: the Rope kernel's output is mscale * (cos, sin) of
// the angle, so angle and scale are checked directly against HF.
void CheckPhase(const std::vector<float>& out, const std::vector<double>& pos,
                float factor, const char* label) {
  const double mscale = factor == 1.0F ? 1.0 : 0.1 * std::log(factor) + 1.0;
  for (std::uint32_t i = 0; i < 32; ++i) {
    const double angle = pos[i] * HfFrequency(factor, i);
    const double got = std::atan2(out[i + 32], out[i]);
    const double diff = std::remainder(got - angle, 2.0 * std::numbers::pi);
    const double magnitude = std::hypot(out[i], out[i + 32]);
    if (std::abs(diff) > 1e-6 * angle + 1e-4 ||
        std::abs(magnitude - mscale) > 1e-5 * mscale) {
      throw std::runtime_error(
          std::string(label) + ": pair " + std::to_string(i) + " angle error " +
          std::to_string(diff) + " magnitude " + std::to_string(magnitude));
    }
  }
  for (std::uint32_t i = 64; i < kDim; ++i)
    if (out[i] != 0.25F)
      throw std::runtime_error(std::string(label) + ": tail changed");
}

std::vector<float> UnitPairs() {
  std::vector<float> host(kDim, 0.0F);
  std::fill_n(host.begin(), 32, 1.0F);
  std::fill(host.begin() + 64, host.end(), 0.25F);
  return host;
}

// RopeSinCos replaces sincosf in every rope kernel and must not change one
// bit of what they wrote before: cached keys, reference fixtures and
// rerotation all assume the library's values (#1756).
void CheckRopeSinCos() {
  std::vector<float> values;
  // Integer positions (pair 0) across the library's 2^17 reduction bound,
  // then strides up to the largest rope position.
  for (std::uint32_t p = 0; p < (1U << 19); ++p)
    values.push_back(static_cast<float>(p));
  for (std::uint32_t p = 1U << 19; p <= qfn::kMaxRopePositions; p += 61)
    values.push_back(static_cast<float>(p));
  // The other pairs' frequencies, plain and YaRN-scaled.
  for (std::uint32_t pair = 1; pair < 32; ++pair) {
    const float freq = std::pow(1e7F, -2.0F * static_cast<float>(pair) / 64.0F);
    for (std::uint32_t p = 0; p <= qfn::kMaxRopePositions; p += 257) {
      values.push_back(static_cast<float>(p) * freq);
      values.push_back(static_cast<float>(p) * freq * 0.4F);
    }
  }
  // Every float beside the bound, both signs, and arbitrary bit patterns
  // including zeros, subnormals and the largest exponents.
  for (std::uint32_t bits = 0x47FFFF00U; bits < 0x48000100U; ++bits) {
    const float value = std::bit_cast<float>(bits);
    values.push_back(value);
    values.push_back(-value);
  }
  std::uint32_t seed = 0x1756U;
  for (int i = 0; i < 1 << 20; ++i) {
    seed = seed * 1664525U + 1013904223U;
    const float value = std::bit_cast<float>(seed);
    if (std::isfinite(value))
      values.push_back(value);
  }
  values.insert(values.end(), {0.0F, -0.0F, 0x1.0p-149F, 0x1.fffffep+127F});
  const std::size_t mismatches =
      q::testing::RopeSinCosMismatches(values.data(), values.size());
  if (mismatches != 0)
    throw std::runtime_error("RopeSinCos differs from sincosf on " +
                             std::to_string(mismatches) + " arguments");
  std::cout << "RopeSinCos: " << values.size()
            << " arguments identical to sincosf\n";
}

void CheckYarnPhase(float factor, std::uint32_t position) {
  HipBuffer<float> x(kDim);
  HipBuffer<std::uint32_t> pos(1);
  Upload(&x, UnitPairs());
  Upload(&pos, std::vector<std::uint32_t>{position});
  q::Rope(x.get(), 1, 1, kDim, 64, pos.get(), 1e7F, nullptr, nullptr,
          factor == 1.0F ? qfn::YarnRope{} : Yarn(factor));
  CheckHip(hipDeviceSynchronize(), "phase rope");
  CheckPhase(Download(&x, kDim), std::vector<double>(32, position), factor,
             "rope phase");
  std::cout << "rope phase factor=" << factor << " pos=" << position
            << ": HF angle and mscale\n";
}

// Dynamic YaRN: keys written under one factor and re-rotated to another must
// match the keys written under the target factor at every position, past the
// native context too. The cache holds F16 keys, so a re-rotation rounds once
// more than a direct write: each value may differ by one F16 ulp of its
// pair's magnitude. Dimensions past the rotary ones keep their bits.
// Writes keys at path.front(), re-rotates through every later factor, and
// compares with keys written directly at path.back(). From `first` on, the last
// hop runs out of place, as a cache capture does.
void CheckRerotation(const std::vector<float>& path, std::uint32_t rows,
                     std::uint32_t first = 0) {
  const auto rope_for = [](float factor) {
    return factor == 1.0F ? qfn::YarnRope{} : Yarn(factor);
  };
  const std::size_t count = std::size_t{rows} * kKvWidth;
  HipBuffer<float> source(count), work(count);
  HipBuffer<__half> rotated(count), expected(count);
  HipBuffer<std::uint32_t> pos(1);
  Upload(&source, MakeValues(count, 0xC0FFEE, 1.0F));
  Upload(&pos, std::vector<std::uint32_t>{0});
  const auto write = [&](float factor, HipBuffer<__half>* cache) {
    CheckHip(hipMemcpy(work.get(), source.get(), source.bytes(),
                       hipMemcpyDeviceToDevice),
             "re-rotation input");
    q::Rope(work.get(), rows, kKvHeads, kDim, 64, pos.get(), 1e7F, nullptr,
            nullptr, rope_for(factor));
    q::StoreKv(work.get(), cache->get(), rows, kKvWidth, pos.get(), nullptr);
  };
  write(path.front(), &rotated);
  write(path.back(), &expected);
  for (std::size_t hop = 1; hop + 1 < path.size(); ++hop)
    q::RerotateKeys(rotated.get(), rotated.get(), 0, rows, kKvHeads, kDim, 64,
                    1, 1e7F, nullptr, rope_for(path[hop - 1]),
                    rope_for(path[hop]), nullptr);
  const std::size_t skipped = std::size_t{first} * kKvWidth;
  HipBuffer<__half> last(count);
  q::RerotateKeys(rotated.get() + skipped, last.get(), first, rows - first,
                  kKvHeads, kDim, 64, 1, 1e7F, nullptr,
                  rope_for(path[path.size() - 2]), rope_for(path.back()),
                  nullptr);
  CheckHip(hipDeviceSynchronize(), "re-rotation");
  std::vector<__half> got(count - skipped), want(count);
  CheckHip(hipMemcpy(got.data(), last.get(), got.size() * sizeof(__half),
                     hipMemcpyDeviceToHost),
           "re-rotated keys");
  CheckHip(hipMemcpy(want.data(), expected.get(), expected.bytes(),
                     hipMemcpyDeviceToHost),
           "directly written keys");
  double worst = 0.0;
  const double bound = static_cast<double>(path.size() - 1);
  for (std::size_t i = skipped; i < count; ++i) {
    const std::uint32_t dim = i % kDim;
    if (dim >= 64) {
      if (std::memcmp(&got[i - skipped], &want[i], sizeof(__half)) != 0)
        throw std::runtime_error("re-rotation changed a non-rotary dimension");
      continue;
    }
    const std::size_t lo = dim < 32 ? i : i - 32;
    const float magnitude = std::hypot(static_cast<float>(want[lo]),
                                       static_cast<float>(want[lo + 32]));
    const float ulp = std::ldexp(
        1.0F,
        std::max(std::ilogb(std::max(magnitude, 6.1035156e-5F)) - 10, -24));
    const double error = std::fabs(static_cast<float>(got[i - skipped]) -
                                   static_cast<float>(want[i])) /
                         ulp;
    worst = std::max(worst, error);
    if (error > bound) {
      throw std::runtime_error(
          "re-rotated key differs from a direct write: position " +
          std::to_string(i / kKvWidth) + " dim " + std::to_string(dim) + ", " +
          std::to_string(error) + " ulp");
    }
  }
  std::cout << "dynamic YaRN re-rotation " << path.front() << " -> "
            << path.back() << " in " << path.size() - 1 << " hops over " << rows
            << " positions: within " << worst << " F16 ulp of each pair\n";
}

// mRoPE: pair i reads T, H or W exactly as qwen::vision::RopePosition does.
void CheckYarnVisionPhase(float factor) {
  const std::vector<std::int32_t> thw{300000, 200000, 250000};
  HipBuffer<std::int32_t> positions(3);
  CheckHip(hipMemcpy(positions.get(), thw.data(), 12, hipMemcpyHostToDevice),
           "vision positions");
  const gufo::models::qwen::vision::DeviceRope host_rope{positions.get(), 1, 0};
  HipBuffer<gufo::models::qwen::vision::DeviceRope> rope(1);
  CheckHip(hipMemcpy(rope.get(), &host_rope, sizeof(host_rope),
                     hipMemcpyHostToDevice),
           "vision rope");
  HipBuffer<float> x(kDim);
  HipBuffer<std::uint32_t> pos(1);
  Upload(&x, UnitPairs());
  Upload(&pos, std::vector<std::uint32_t>{0});
  q::Rope(x.get(), 1, 1, kDim, 64, pos.get(), 1e7F, nullptr, rope.get(),
          Yarn(factor));
  CheckHip(hipDeviceSynchronize(), "vision phase rope");
  std::vector<double> coordinate(32);
  for (std::uint32_t i = 0; i < 32; ++i) {
    const int axis = i % 3 == 1 && i < 33 ? 1 : i % 3 == 2 && i < 30 ? 2 : 0;
    coordinate[i] = thw[axis];
  }
  CheckPhase(Download(&x, kDim), coordinate, factor, "vision rope phase");
  std::cout << "vision rope phase factor=" << factor << ": per-axis YaRN\n";
}

// Relative RMS of the rotated dims, GPU Rope kernel versus cpu::Rope.
double OracleRms(float factor, std::uint32_t position) {
  const auto yarn = factor == 1.0F ? qfn::YarnRope{} : Yarn(factor);
  const auto input = MakeValues(std::size_t(kHeads) * kDim, 0x5EED, 1.0F);
  HipBuffer<float> x(input.size());
  HipBuffer<std::uint32_t> pos(1);
  Upload(&x, input);
  Upload(&pos, std::vector<std::uint32_t>{position});
  q::Rope(x.get(), 1, kHeads, kDim, 64, pos.get(), 1e7F, nullptr, nullptr,
          yarn);
  const auto gpu = Download(&x, input.size());
  auto cpu = input;
  qfn::cpu::Rope(cpu.data(), kHeads, kDim, 64, position, 1e7F, yarn);
  double num = 0.0, den = 0.0;
  for (std::uint32_t h = 0; h < kHeads; ++h)
    for (std::uint32_t i = 0; i < 64; ++i) {
      const auto k = std::size_t(h) * kDim + i;
      num += (double(gpu[k]) - cpu[k]) * (double(gpu[k]) - cpu[k]);
      den += double(cpu[k]) * cpu[k];
    }
  return std::sqrt(num / den);
}

void CheckOracleRms() {
  for (const std::uint32_t position : {1000U, 300000U, 650000U}) {
    const double off = OracleRms(1.0F, position);
    const double on = OracleRms(2.5F, position);
    std::cout << "rope vs CPU oracle pos=" << position << ": relative RMS off "
              << off << " on " << on << '\n';
    if ((position == 1000 && on > 1e-4) || on > 2.0 * off + 1e-5)
      throw std::runtime_error("YaRN rope drifts from the CPU oracle");
  }
}

/// FP64 gated attention over the keys each row can see: every key below
/// pos + 1, or with a mask the selected complete blocks plus the incomplete
/// tail block. An independent formula for the per-token kernel.
std::vector<double> Fp64Attention(
    const std::vector<float>& qv, const std::vector<float>& gate,
    const std::vector<__half>& kh, const std::vector<__half>& vh,
    const std::uint32_t* mask, std::uint32_t mask_words, std::uint32_t n_tokens,
    std::uint32_t start_pos, std::uint32_t ratio = kRatio,
    std::uint32_t heads = kHeads, std::uint32_t kv_heads = kKvHeads) {
  const std::size_t kv_width = kv_heads * kDim;
  std::vector<double> out(static_cast<std::size_t>(n_tokens) * heads * kDim);
  const double scale = 1.0 / std::sqrt(static_cast<double>(kDim));
  // The caches widen once, not per product. Each output row is written by one
  // thread and every sum keeps its serial order (keys ascending for each
  // output lane), so the reference bits do not depend on the threads.
  std::vector<float> kf(kh.size());
  std::vector<float> vf(vh.size());
  gufo::test::ParallelFor(kh.size(), [&](std::size_t i) {
    kf[i] = __half2float(kh[i]);
    vf[i] = __half2float(vh[i]);
  });
  // One work item per (token, head): shallow batches of deep tokens still
  // spread over the threads.
  gufo::test::ParallelFor(std::size_t{n_tokens} * heads, [&](std::size_t item) {
    const auto t = static_cast<std::uint32_t>(item / heads);
    const auto h = static_cast<std::uint32_t>(item % heads);
    const std::uint32_t n_kv = start_pos + t + 1;
    const std::uint32_t tail_start = n_kv / ratio * ratio;
    std::vector<std::uint32_t> keys;
    for (std::uint32_t j = 0; j < n_kv; ++j) {
      const std::uint32_t b = j / ratio;
      if (mask == nullptr || j >= tail_start ||
          ((mask[static_cast<std::size_t>(t) * mask_words + b / 32] >>
            (b % 32)) &
           1U) != 0) {
        keys.push_back(j);
      }
    }
    std::vector<double> scores;
    std::vector<double> acc(kDim);
    const std::size_t row = (static_cast<std::size_t>(t) * heads + h) * kDim;
    const std::size_t kv_head = (h / (heads / kv_heads)) * kDim;
    scores.assign(keys.size(), 0.0);
    double maximum = -INFINITY;
    for (std::size_t k = 0; k < keys.size(); ++k) {
      const std::size_t base = keys[k] * kv_width + kv_head;
      double dot = 0.0;
      for (std::uint32_t d = 0; d < kDim; ++d) {
        dot += static_cast<double>(qv[row + d]) *
               static_cast<double>(kf[base + d]);
      }
      scores[k] = dot * scale;
      maximum = std::max(maximum, scores[k]);
    }
    double sum = 0.0;
    for (double& score : scores) {
      score = std::exp(score - maximum);
      sum += score;
    }
    std::fill(acc.begin(), acc.end(), 0.0);
    for (std::size_t k = 0; k < keys.size(); ++k) {
      const float* v = &vf[keys[k] * kv_width + kv_head];
      for (std::uint32_t d = 0; d < kDim; ++d) {
        acc[d] += scores[k] * static_cast<double>(v[d]);
      }
    }
    for (std::uint32_t d = 0; d < kDim; ++d) {
      const double g = static_cast<double>(gate[row + d]);
      out[row + d] = acc[d] / sum / (1.0 + std::exp(-g));
    }
  });
  return out;
}

/// Runs the per-token reference and the fused WMMA route over the same
/// cache and reports the worst absolute error of the gated context.
double Compare(std::uint32_t n_tokens, std::uint32_t start_pos, bool masked,
               std::uint32_t seed, bool sparse = false, bool bounded = false,
               std::uint32_t mask_words_override = 0,
               std::uint32_t union_blocks = 0) {
  const std::uint32_t n_kv = start_pos + n_tokens;
  const std::uint32_t max_blocks = (n_kv + kRatio - 1) / kRatio;
  const std::uint32_t mask_words =
      mask_words_override != 0 ? mask_words_override : (max_blocks + 31) / 32;
  const std::size_t q_count = static_cast<std::size_t>(n_tokens) * kQWidth;
  const std::size_t kv_count = static_cast<std::size_t>(n_kv) * kKvWidth;

  const auto qv = MakeValues(q_count, seed, 4.0F);
  const auto gate = MakeValues(q_count, seed ^ 0x5555U, 3.0F);
  const auto kf = MakeValues(kv_count, seed ^ 0xAAAAU, 1.0F);
  auto vf = MakeValues(kv_count, seed ^ 0x3333U, 1.0F);
  if (union_blocks != 0) {
    // The last list entries carry the output: a lost one shows.
    for (std::size_t i = kv_count - std::size_t{8} * kKvWidth; i < kv_count;
         ++i)
      vf[i] *= 20.0F;
  }
  std::vector<__half> kh(kv_count);
  std::vector<__half> vh(kv_count);
  gufo::test::ParallelFor(kv_count, [&](std::size_t i) {
    kh[i] = __float2half(kf[i]);
    vh[i] = __float2half(vf[i]);
  });
  std::vector<std::uint32_t> mask(static_cast<std::size_t>(n_tokens) *
                                  mask_words);
  std::uint32_t state = seed ^ 0x77777777U;
  for (std::uint32_t& word : mask) {
    word = NextRandom(&state) & NextRandom(&state);
    if (sparse) {
      // About one block in sixteen: most 16-key tiles are unselected for a
      // whole query block, which is what the tile skipping is for.
      word &= NextRandom(&state) & NextRandom(&state);
    }
  }
  if (bounded) {
    std::fill(mask.begin(), mask.end(), 0);
    for (std::uint32_t t = 0; t < n_tokens; ++t) {
      const auto complete = (start_pos + t + 1) / kRatio;
      std::uint32_t selected = 0;
      while (selected < std::min(512U, complete)) {
        const auto block = NextRandom(&state) % complete;
        auto& word =
            mask[static_cast<std::size_t>(t) * mask_words + block / 32];
        const auto bit = 1U << (block % 32);
        if ((word & bit) == 0) {
          word |= bit;
          ++selected;
        }
      }
    }
  }
  if (union_blocks != 0) {
    // Disjoint selections of one four-query group whose union with the
    // always-visible tail has exactly this many blocks. The first half of the
    // extent stays empty, whole pages of the list included.
    std::fill(mask.begin(), mask.end(), 0);
    const std::uint32_t tail = (start_pos + 1) / kRatio;
    const std::uint32_t picked = union_blocks - (max_blocks - tail);
    for (std::uint32_t i = 0; i < picked; ++i) {
      const auto block =
          tail / 2 + static_cast<std::uint32_t>(std::uint64_t{i} *
                                                (tail - tail / 2) / picked);
      mask[static_cast<std::size_t>(i % n_tokens) * mask_words + block / 32] |=
          1U << (block % 32);
    }
  }

  HipBuffer<float> d_q(q_count);
  HipBuffer<float> d_gate(q_count);
  HipBuffer<__half> d_k(kv_count);
  HipBuffer<__half> d_v(kv_count);
  HipBuffer<std::uint32_t> d_mask(mask.size());
  HipBuffer<std::uint32_t> d_pos(1);
  HipBuffer<float> d_ref(q_count);
  HipBuffer<float> d_wmma(q_count);
  Upload(&d_q, qv);
  Upload(&d_gate, gate);
  Upload(&d_k, kh);
  Upload(&d_v, vh);
  Upload(&d_mask, mask);
  Upload(&d_pos, std::vector<std::uint32_t>{start_pos});
  const std::uint32_t* mask_ptr = masked ? d_mask.get() : nullptr;

  q::Attention(d_q.get(), d_k.get(), d_v.get(), mask_ptr, mask_words,
               d_ref.get(), nullptr, 1, n_tokens, d_pos.get(), kHeads, kKvHeads,
               kDim, kRatio, nullptr);
  q::SigmoidMul(d_ref.get(), d_gate.get(), q_count, nullptr);
  // The split-key form of the reference must match its single-block form
  // (log-sum-exp merge), the way decode runs it.
  {
    constexpr std::uint32_t kSplits = 8;
    HipBuffer<float> d_split(q_count);
    HipBuffer<float> d_partials(static_cast<std::size_t>(n_tokens) * kHeads *
                                kSplits * (kDim + 2));
    q::Attention(d_q.get(), d_k.get(), d_v.get(), mask_ptr, mask_words,
                 d_split.get(), d_partials.get(), kSplits, n_tokens,
                 d_pos.get(), kHeads, kKvHeads, kDim, kRatio, nullptr);
    if (!masked && n_tokens <= 8) {
      // A chain can contain both a single-tile row and a split merge.
      // Compare both outputs against the separate gate on the same queries.
      const auto bytes = q_count / 32 * 36;
      HipBuffer<std::uint8_t> expected(bytes);
      HipBuffer<std::uint8_t> actual(bytes);
      if (!q::SigmoidMulQ8_1(d_split.get(), d_gate.get(), q_count,
                             expected.get(), nullptr))
        throw std::runtime_error("dense attention gate rejected aligned rows");
      q::Attention(d_q.get(), d_k.get(), d_v.get(), nullptr, mask_words,
                   d_wmma.get(), d_partials.get(), kSplits, n_tokens,
                   d_pos.get(), kHeads, kKvHeads, kDim, kRatio, nullptr,
                   nullptr, nullptr, 0, 0, false, d_gate.get(), actual.get());
      const auto fused = Download(&d_wmma, q_count);
      const auto separate = Download(&d_split, q_count);
      if (std::memcmp(fused.data(), separate.data(), q_count * sizeof(float)) ||
          Download(&actual, bytes) != Download(&expected, bytes))
        throw std::runtime_error("dense gate changed context or Q8_1");
    } else {
      q::SigmoidMul(d_split.get(), d_gate.get(), q_count, nullptr);
    }
    CheckHip(hipDeviceSynchronize(), "split attention");
    const auto a = Download(&d_ref, q_count);
    const auto b = Download(&d_split, q_count);
    double worst = 0.0;
    for (std::size_t i = 0; i < q_count; ++i) {
      worst = std::max(worst, std::abs(static_cast<double>(a[i] - b[i])));
    }
    std::cout << "  split-key reference worst absolute error " << worst << '\n';
    const auto exact =
        Fp64Attention(qv, gate, kh, vh, masked ? mask.data() : nullptr,
                      mask_words, n_tokens, start_pos);
    double single_error = 0.0;
    double split_error = 0.0;
    for (std::size_t i = 0; i < q_count; ++i) {
      single_error = std::max(single_error, std::abs(a[i] - exact[i]));
      split_error = std::max(split_error, std::abs(b[i] - exact[i]));
    }
    std::cout << "  FP64 worst absolute error single " << single_error
              << " split " << split_error << '\n';
    if (std::max(single_error, split_error) > kFp64Limit) {
      throw std::runtime_error("per-token attention exceeds its FP64 limit");
    }
    if (worst > 1e-4) {
      throw std::runtime_error("split-key attention disagrees");
    }
  }
  if (!q::WmmaCausalAttention(d_q.get(), d_gate.get(), d_k.get(), d_v.get(),
                              mask_ptr, mask_words, d_wmma.get(), n_tokens,
                              start_pos, kHeads, kKvHeads, kDim, kRatio,
                              nullptr)) {
    throw std::runtime_error("WMMA attention rejected the model geometry");
  }
  CheckHip(hipDeviceSynchronize(), "attention synchronization");

  const auto ref = Download(&d_ref, q_count);
  const auto out = Download(&d_wmma, q_count);
  if (!q::WmmaCausalAttention(d_q.get(), d_gate.get(), d_k.get(), d_v.get(),
                              mask_ptr, mask_words, d_wmma.get(), n_tokens,
                              start_pos, kHeads, kKvHeads, kDim, kRatio,
                              nullptr)) {
    throw std::runtime_error("WMMA attention replay rejected the geometry");
  }
  const auto replay = Download(&d_wmma, q_count);
  if (std::memcmp(out.data(), replay.data(), q_count * sizeof(float)) != 0) {
    throw std::runtime_error("WMMA attention replay changed the output");
  }
  {
    constexpr float poison = -12345.0F;
    Upload(&d_wmma, std::vector<float>(q_count, poison));
    if (!q::WmmaCausalAttention(d_q.get(), d_gate.get(), d_k.get(), d_v.get(),
                                mask_ptr, mask_words, d_wmma.get(), n_tokens,
                                start_pos, kHeads, kKvHeads, kDim, kRatio,
                                nullptr, true)) {
      throw std::runtime_error("last-tile attention rejected the geometry");
    }
    const auto tail = Download(&d_wmma, q_count);
    const std::uint32_t tile_rows = mask_ptr ? 4 : 16;
    const std::size_t begin =
        static_cast<std::size_t>((n_tokens - 1) / tile_rows * tile_rows) *
        kQWidth;
    for (std::size_t i = 0; i < q_count; ++i) {
      if (i < begin ? tail[i] != poison
                    : std::memcmp(&out[i], &tail[i], sizeof(float)) != 0) {
        throw std::runtime_error("last-tile attention changed a row or guard");
      }
    }
  }
  double worst = 0.0;
  for (std::size_t i = 0; i < q_count; ++i) {
    if (!std::isfinite(out[i])) {
      throw std::runtime_error("WMMA attention output is not finite");
    }
    worst = std::max(worst, std::abs(static_cast<double>(ref[i] - out[i])));
  }
  if (worst > 1e-2) {
    for (std::uint32_t t = 0; t < n_tokens; ++t) {
      for (std::uint32_t h = 0; h < kHeads; ++h) {
        double w = 0.0;
        for (std::uint32_t d = 0; d < kDim; ++d) {
          const std::size_t i =
              (static_cast<std::size_t>(t) * kHeads + h) * kDim + d;
          w = std::max(w, std::abs(static_cast<double>(ref[i] - out[i])));
        }
        if (w > 1e-2) {
          std::cout << "  query " << t << " head " << h << " err " << w << '\n';
        }
      }
    }
  }
  return worst;
}

/// Selected blocks for one query row, given its complete-block count.
using BlockPattern =
    std::function<void(std::uint32_t, std::vector<std::uint32_t>*)>;

/// The per-token kernel against FP64 on a structured selection, in its
/// single-block form and split 1, 3 and 8 ways. The masks are built so the
/// sparse path's 1024-block compaction windows and 64-block key tiles meet
/// their edge cases: tiles that straddle windows, a carried partial tile of
/// every size, a single partial tile, and a ninth tile that wraps a split.
void CheckStructured(const char* name, std::uint32_t n_tokens,
                     std::uint32_t start_pos, const BlockPattern& pattern,
                     std::uint32_t seed, std::uint32_t ratio = kRatio) {
  const std::uint32_t n_kv = start_pos + n_tokens;
  const std::uint32_t max_blocks = (n_kv + ratio - 1) / ratio;
  const std::uint32_t mask_words = (max_blocks + 31) / 32;
  const std::size_t q_count = static_cast<std::size_t>(n_tokens) * kQWidth;
  const std::size_t kv_count = static_cast<std::size_t>(n_kv) * kKvWidth;
  const auto qv = MakeValues(q_count, seed, 4.0F);
  const auto gate = MakeValues(q_count, seed ^ 0x5555U, 3.0F);
  std::vector<__half> kh(kv_count);
  std::vector<__half> vh(kv_count);
  {
    const auto kf = MakeValues(kv_count, seed ^ 0xAAAAU, 1.0F);
    const auto vf = MakeValues(kv_count, seed ^ 0x3333U, 1.0F);
    gufo::test::ParallelFor(kv_count, [&](std::size_t i) {
      kh[i] = __float2half(kf[i]);
      vh[i] = __float2half(vf[i]);
    });
  }
  std::vector<std::uint32_t> mask(static_cast<std::size_t>(n_tokens) *
                                  mask_words);
  std::vector<std::uint32_t> blocks;
  std::size_t selected = 0;
  std::size_t most = 1;
  for (std::uint32_t t = 0; t < n_tokens; ++t) {
    const std::uint32_t complete = (start_pos + t + 1) / ratio;
    blocks.clear();
    pattern(complete, &blocks);
    for (const std::uint32_t b : blocks) {
      if (b >= complete) {
        throw std::runtime_error("structured mask selects past the context");
      }
      mask[static_cast<std::size_t>(t) * mask_words + b / 32] |= 1U << (b % 32);
    }
    selected += blocks.size();
    most = std::max(most, blocks.size());
  }
  const auto exact = Fp64Attention(qv, gate, kh, vh, mask.data(), mask_words,
                                   n_tokens, start_pos, ratio);
  // The list path (ratio 4 only) is compared bitwise with the mask walk. The
  // adversarial patterns select more than the indexer's 512-block budget, so
  // the lists get room for the largest row: that keeps every carry and window
  // edge in play, and the capacity guard is not what is being tested here.
  const std::uint32_t list_capacity = static_cast<std::uint32_t>(most);
  HipBuffer<std::uint32_t> d_lists(static_cast<std::size_t>(n_tokens) *
                                   list_capacity);
  HipBuffer<std::uint32_t> d_counts(n_tokens);

  HipBuffer<float> d_q(q_count);
  HipBuffer<float> d_gate(q_count);
  HipBuffer<__half> d_k(kv_count);
  HipBuffer<__half> d_v(kv_count);
  HipBuffer<std::uint32_t> d_mask(mask.size());
  HipBuffer<std::uint32_t> d_pos(1);
  HipBuffer<float> d_out(q_count);
  Upload(&d_q, qv);
  Upload(&d_gate, gate);
  Upload(&d_k, kh);
  Upload(&d_v, vh);
  Upload(&d_mask, mask);
  Upload(&d_pos, std::vector<std::uint32_t>{start_pos});
  std::cout << "structured " << name << " ratio=" << ratio << " n=" << n_tokens
            << " start=" << start_pos << " blocks/row=" << selected / n_tokens
            << " FP64 worst absolute error";
  double worst = 0.0;
  for (const std::uint32_t splits : {0U, 1U, 3U, 8U}) {
    HipBuffer<float> d_partials(static_cast<std::size_t>(n_tokens) * kHeads *
                                std::max(splits, 1U) * (kDim + 2));
    q::Attention(d_q.get(), d_k.get(), d_v.get(), d_mask.get(), mask_words,
                 d_out.get(), splits == 0 ? nullptr : d_partials.get(), splits,
                 n_tokens, d_pos.get(), kHeads, kKvHeads, kDim, ratio, nullptr);
    q::SigmoidMul(d_out.get(), d_gate.get(), q_count, nullptr);
    CheckHip(hipDeviceSynchronize(), "structured attention");
    const auto out = Download(&d_out, q_count);
    if (ratio == kRatio) {
      HipBuffer<float> d_list(q_count);
      q::Attention(d_q.get(), d_k.get(), d_v.get(), d_mask.get(), mask_words,
                   d_list.get(), splits == 0 ? nullptr : d_partials.get(),
                   splits, n_tokens, d_pos.get(), kHeads, kKvHeads, kDim, ratio,
                   nullptr, d_lists.get(), d_counts.get(), list_capacity);
      q::SigmoidMul(d_list.get(), d_gate.get(), q_count, nullptr);
      CheckHip(hipDeviceSynchronize(), "structured list attention");
      const auto list = Download(&d_list, q_count);
      if (std::memcmp(out.data(), list.data(), q_count * sizeof(float)) != 0) {
        throw std::runtime_error("structured list attention differs from walk");
      }
    }
    double error = 0.0;
    for (std::size_t i = 0; i < q_count; ++i) {
      if (!std::isfinite(out[i])) {
        throw std::runtime_error("structured attention output is not finite");
      }
      error = std::max(error, std::abs(out[i] - exact[i]));
    }
    std::cout << (splits == 0 ? " single "
                              : " split" + std::to_string(splits) + " ")
              << error;
    worst = std::max(worst, error);
  }
  std::cout << '\n';
  if (worst > kFp64Limit) {
    throw std::runtime_error("structured attention exceeds its FP64 limit");
  }
}

/// A TP rank holds one KV head and its twelve query heads. From the rank's
/// slice of the queries, gates and caches, the one-KV-head kernel must give
/// exactly the full kernel's output for those heads, on either rank.
void CheckRankSlices(std::uint32_t n_tokens, std::uint32_t start_pos,
                     bool masked, bool sparse, std::uint32_t seed) {
  const std::uint32_t kRankQ = kQWidth / kKvHeads;
  const std::uint32_t n_kv = start_pos + n_tokens;
  const std::uint32_t mask_words = ((n_kv + kRatio - 1) / kRatio + 31) / 32;
  const std::size_t q_count = std::size_t(n_tokens) * kQWidth;
  const std::size_t kv_count = std::size_t(n_kv) * kKvWidth;
  const auto qv = MakeValues(q_count, seed, 4.0F);
  const auto gate = MakeValues(q_count, seed ^ 0x5555U, 3.0F);
  std::vector<__half> kh(kv_count), vh(kv_count);
  {
    const auto kf = MakeValues(kv_count, seed ^ 0xAAAAU, 1.0F);
    const auto vf = MakeValues(kv_count, seed ^ 0x3333U, 1.0F);
    gufo::test::ParallelFor(kv_count, [&](std::size_t i) {
      kh[i] = __float2half(kf[i]);
      vh[i] = __float2half(vf[i]);
    });
  }
  std::vector<std::uint32_t> mask(std::size_t(n_tokens) * mask_words);
  std::uint32_t state = seed ^ 0x77777777U;
  for (std::uint32_t& word : mask) {
    word = NextRandom(&state) & NextRandom(&state);
    if (sparse) {
      word &= NextRandom(&state) & NextRandom(&state);
    }
  }
  HipBuffer<float> d_q(q_count), d_gate(q_count), d_full(q_count);
  HipBuffer<__half> d_k(kv_count), d_v(kv_count);
  HipBuffer<std::uint32_t> d_mask(mask.size());
  Upload(&d_q, qv);
  Upload(&d_gate, gate);
  Upload(&d_k, kh);
  Upload(&d_v, vh);
  Upload(&d_mask, mask);
  const std::uint32_t* mask_ptr = masked ? d_mask.get() : nullptr;
  if (!q::WmmaCausalAttention(d_q.get(), d_gate.get(), d_k.get(), d_v.get(),
                              mask_ptr, mask_words, d_full.get(), n_tokens,
                              start_pos, kHeads, kKvHeads, kDim, kRatio,
                              nullptr)) {
    throw std::runtime_error("WMMA attention rejected the model geometry");
  }
  const auto full = Download(&d_full, q_count);
  for (std::uint32_t rank = 0; rank < kKvHeads; ++rank) {
    std::vector<float> rq(std::size_t(n_tokens) * kRankQ);
    std::vector<float> rgate(rq.size());
    for (std::size_t t = 0; t < n_tokens; ++t) {
      std::copy_n(qv.begin() + t * kQWidth + rank * kRankQ, kRankQ,
                  rq.begin() + t * kRankQ);
      std::copy_n(gate.begin() + t * kQWidth + rank * kRankQ, kRankQ,
                  rgate.begin() + t * kRankQ);
    }
    std::vector<__half> rk(std::size_t(n_kv) * kDim), rv(rk.size());
    for (std::size_t t = 0; t < n_kv; ++t) {
      std::copy_n(kh.begin() + t * kKvWidth + rank * kDim, kDim,
                  rk.begin() + t * kDim);
      std::copy_n(vh.begin() + t * kKvWidth + rank * kDim, kDim,
                  rv.begin() + t * kDim);
    }
    HipBuffer<float> d_rq(rq.size()), d_rgate(rq.size()), d_out(rq.size());
    HipBuffer<__half> d_rk(rk.size()), d_rv(rv.size());
    Upload(&d_rq, rq);
    Upload(&d_rgate, rgate);
    Upload(&d_rk, rk);
    Upload(&d_rv, rv);
    if (!q::WmmaCausalAttention(d_rq.get(), d_rgate.get(), d_rk.get(),
                                d_rv.get(), mask_ptr, mask_words, d_out.get(),
                                n_tokens, start_pos, kHeads / kKvHeads, 1, kDim,
                                kRatio, nullptr)) {
      throw std::runtime_error("WMMA attention rejected a rank's heads");
    }
    const auto out = Download(&d_out, rq.size());
    for (std::size_t t = 0; t < n_tokens; ++t) {
      if (std::memcmp(out.data() + t * kRankQ,
                      full.data() + t * kQWidth + rank * kRankQ,
                      kRankQ * sizeof(float)) != 0) {
        throw std::runtime_error(
            "a rank's attention heads differ from the "
            "full kernel's");
      }
    }
  }
  std::cout << "rank attention n=" << n_tokens << " start=" << start_pos
            << (masked ? (sparse ? " sparse" : " masked") : " dense")
            << ": both ranks exact\n";
}

/// The compacted-selection route against the mask walk. Random masks of at
/// most the 512-block budget per row (a short context selects every block):
/// the outputs must match bit for bit, single-block and split eight ways, and
/// stay within the FP64 limit.
void CheckLists(std::uint32_t n_tokens, std::uint32_t start_pos,
                std::uint32_t seed, std::uint32_t heads = kHeads,
                std::uint32_t kv_heads = kKvHeads) {
  constexpr std::uint32_t kBudget = 512;
  const std::uint32_t n_kv = start_pos + n_tokens;
  const std::uint32_t max_blocks = (n_kv + kRatio - 1) / kRatio;
  const std::uint32_t mask_words = (max_blocks + 31) / 32;
  const std::size_t q_count = static_cast<std::size_t>(n_tokens) * heads * kDim;
  const std::size_t kv_count = static_cast<std::size_t>(n_kv) * kv_heads * kDim;
  const auto qv = MakeValues(q_count, seed, 4.0F);
  const auto gate = MakeValues(q_count, seed ^ 0x5555U, 3.0F);
  std::vector<__half> kh(kv_count);
  std::vector<__half> vh(kv_count);
  {
    const auto kf = MakeValues(kv_count, seed ^ 0xAAAAU, 1.0F);
    const auto vf = MakeValues(kv_count, seed ^ 0x3333U, 1.0F);
    gufo::test::ParallelFor(kv_count, [&](std::size_t i) {
      kh[i] = __float2half(kf[i]);
      vh[i] = __float2half(vf[i]);
    });
  }
  std::vector<std::uint32_t> mask(static_cast<std::size_t>(n_tokens) *
                                  mask_words);
  std::uint32_t state = seed ^ 0x77777777U;
  for (std::uint32_t t = 0; t < n_tokens; ++t) {
    const std::uint32_t complete = (start_pos + t + 1) / kRatio;
    std::uint32_t* row = mask.data() + static_cast<std::size_t>(t) * mask_words;
    if (complete <= kBudget) {
      // The selector marks every word of a row that fits its budget.
      std::fill(row, row + mask_words, 0xFFFFFFFFU);
      continue;
    }
    // Rows alternate between the full budget and a random smaller count.
    const std::uint32_t want =
        t % 2 == 0 ? kBudget : 1 + NextRandom(&state) % kBudget;
    for (std::uint32_t selected = 0; selected < want;) {
      const auto block = NextRandom(&state) % complete;
      if ((row[block / 32] & (1U << (block % 32))) == 0) {
        row[block / 32] |= 1U << (block % 32);
        ++selected;
      }
    }
  }
  const auto exact =
      Fp64Attention(qv, gate, kh, vh, mask.data(), mask_words, n_tokens,
                    start_pos, kRatio, heads, kv_heads);

  HipBuffer<float> d_q(q_count);
  HipBuffer<float> d_gate(q_count);
  HipBuffer<__half> d_k(kv_count);
  HipBuffer<__half> d_v(kv_count);
  HipBuffer<std::uint32_t> d_mask(mask.size());
  HipBuffer<std::uint32_t> d_pos(1);
  HipBuffer<std::uint32_t> d_lists(static_cast<std::size_t>(n_tokens) *
                                   kBudget);
  HipBuffer<std::uint32_t> d_counts(n_tokens);
  Upload(&d_q, qv);
  Upload(&d_gate, gate);
  Upload(&d_k, kh);
  Upload(&d_v, vh);
  Upload(&d_mask, mask);
  Upload(&d_pos, std::vector<std::uint32_t>{start_pos});
  std::cout << "lists " << heads << "/" << kv_heads << " n=" << n_tokens
            << " start=" << start_pos;
  for (const std::uint32_t splits : {0U, 8U}) {
    const std::uint32_t z = std::max(splits, 1U);
    HipBuffer<float> d_partials(static_cast<std::size_t>(n_tokens) * heads * z *
                                (kDim + 2));
    HipBuffer<float> d_walk(q_count);
    HipBuffer<float> d_list(q_count);
    float* partials = splits == 0 ? nullptr : d_partials.get();
    q::Attention(d_q.get(), d_k.get(), d_v.get(), d_mask.get(), mask_words,
                 d_walk.get(), partials, splits, n_tokens, d_pos.get(), heads,
                 kv_heads, kDim, kRatio, nullptr);
    q::Attention(d_q.get(), d_k.get(), d_v.get(), d_mask.get(), mask_words,
                 d_list.get(), partials, splits, n_tokens, d_pos.get(), heads,
                 kv_heads, kDim, kRatio, nullptr, d_lists.get(), d_counts.get(),
                 kBudget);
    q::SigmoidMul(d_walk.get(), d_gate.get(), q_count, nullptr);
    q::SigmoidMul(d_list.get(), d_gate.get(), q_count, nullptr);
    CheckHip(hipDeviceSynchronize(), "list attention");
    const auto walk = Download(&d_walk, q_count);
    const auto list = Download(&d_list, q_count);
    if (std::memcmp(walk.data(), list.data(), q_count * sizeof(float)) != 0) {
      throw std::runtime_error("list attention differs from the mask walk");
    }
    if (splits == 8) {
      // Reuse the same lists. Both the gated row and every Q8_1 byte
      // (two half scales and 32 codes per block) must survive the fusion.
      const auto bytes = q_count / 32 * 36;
      HipBuffer<std::uint8_t> d_expected(bytes);
      HipBuffer<std::uint8_t> d_actual(bytes);
      q::Attention(d_q.get(), d_k.get(), d_v.get(), d_mask.get(), mask_words,
                   d_walk.get(), partials, splits, n_tokens, d_pos.get(), heads,
                   kv_heads, kDim, kRatio, nullptr, d_lists.get(),
                   d_counts.get(), kBudget, 0, true);
      if (!q::SigmoidMulQ8_1(d_walk.get(), d_gate.get(), q_count,
                             d_expected.get(), nullptr))
        throw std::runtime_error("attention gate rejected aligned rows");
      q::Attention(d_q.get(), d_k.get(), d_v.get(), d_mask.get(), mask_words,
                   d_list.get(), partials, splits, n_tokens, d_pos.get(), heads,
                   kv_heads, kDim, kRatio, nullptr, d_lists.get(),
                   d_counts.get(), kBudget, 0, true, d_gate.get(),
                   d_actual.get());
      const auto fused = Download(&d_list, q_count);
      if (std::memcmp(fused.data(), list.data(), q_count * sizeof(float)) ||
          Download(&d_expected, bytes) != Download(&d_actual, bytes))
        throw std::runtime_error("split merge changed gated rows or Q8_1");
    }
    double error = 0.0;
    for (std::size_t i = 0; i < q_count; ++i) {
      if (!std::isfinite(list[i])) {
        throw std::runtime_error("list attention output is not finite");
      }
      error = std::max(error, std::abs(list[i] - exact[i]));
    }
    std::cout << (splits == 0 ? " single " : " split8 ") << error;
    if (error > kFp64Limit) {
      throw std::runtime_error("list attention exceeds its FP64 limit");
    }
  }
  std::cout << " bitwise-equal\n";
}

// The position is a device value while the host sizes the mask rows. A
// position past a row must attend as if the blocks after it were not
// selected, without reading the words that follow the row.
void CheckPositionPastMask() {
  constexpr std::uint32_t kBudget = 512;
  constexpr std::uint32_t mask_words = 20, start_pos = 4 * 32 * 26 + 2;
  constexpr std::uint32_t wide_words = 32, guard = 64;
  constexpr std::uint32_t n_kv = start_pos + 1;
  const std::size_t kv_count = static_cast<std::size_t>(n_kv) * kKvWidth;
  const auto qv = MakeValues(kQWidth, 0x9A5C0DE5U, 4.0F);
  std::vector<__half> kh(kv_count);
  std::vector<__half> vh(kv_count);
  {
    const auto kf = MakeValues(kv_count, 0x6B1D7A11U, 1.0F);
    const auto vf = MakeValues(kv_count, 0x1F00D5EDU, 1.0F);
    gufo::test::ParallelFor(kv_count, [&](std::size_t i) {
      kh[i] = __float2half(kf[i]);
      vh[i] = __float2half(vf[i]);
    });
  }
  // Every fourth block of the row is selected. Past the row, the narrow
  // mask is followed by guard words that would select every block; the
  // wide mask selects none of them.
  std::vector<std::uint32_t> narrow(mask_words + guard, 0xFFFFFFFFU);
  std::vector<std::uint32_t> wide(wide_words, 0U);
  for (std::uint32_t w = 0; w < mask_words; ++w)
    narrow[w] = wide[w] = 0x11111111U;
  HipBuffer<float> d_q(kQWidth);
  HipBuffer<__half> d_k(kv_count);
  HipBuffer<__half> d_v(kv_count);
  HipBuffer<std::uint32_t> d_narrow(narrow.size());
  HipBuffer<std::uint32_t> d_wide(wide.size());
  HipBuffer<std::uint32_t> d_pos(1);
  HipBuffer<std::uint32_t> d_lists(kBudget);
  HipBuffer<std::uint32_t> d_counts(1);
  Upload(&d_q, qv);
  Upload(&d_k, kh);
  Upload(&d_v, vh);
  Upload(&d_narrow, narrow);
  Upload(&d_wide, wide);
  Upload(&d_pos, std::vector<std::uint32_t>{start_pos});
  for (const std::uint32_t splits : {0U, 8U}) {
    HipBuffer<float> d_partials(static_cast<std::size_t>(kHeads) *
                                std::max(splits, 1U) * (kDim + 2));
    float* partials = splits == 0 ? nullptr : d_partials.get();
    const auto attend = [&](HipBuffer<std::uint32_t>& mask, std::uint32_t words,
                            bool lists) {
      HipBuffer<float> d_out(kQWidth);
      q::Attention(d_q.get(), d_k.get(), d_v.get(), mask.get(), words,
                   d_out.get(), partials, splits, 1, d_pos.get(), kHeads,
                   kKvHeads, kDim, kRatio, nullptr,
                   lists ? d_lists.get() : nullptr,
                   lists ? d_counts.get() : nullptr, lists ? kBudget : 0);
      CheckHip(hipDeviceSynchronize(), "attention past the mask row");
      return Download(&d_out, kQWidth);
    };
    const auto reference = attend(d_wide, wide_words, false);
    for (const bool lists : {false, true}) {
      const auto out = attend(d_narrow, mask_words, lists);
      if (std::memcmp(out.data(), reference.data(), kQWidth * sizeof(float)) !=
          0)
        throw std::runtime_error(std::string("attention read past its mask "
                                             "row: ") +
                                 (lists ? "lists" : "walk") +
                                 " splits=" + std::to_string(splits));
    }
  }
  std::cout << "attention past " << mask_words * 32
            << " mask bits: walk and lists ignore the following words\n";
}

/// A decode or verification row's context must not depend on the chain it
/// is computed in. A query before the 2048-token budget sweeps its keys
/// densely when decoded alone (no mask); a chain that crosses the budget
/// passes the selector's mask, which marks every block of such rows. The
/// mask walk attends the incomplete tail block in a tile of its own, so the
/// launcher must keep those rows on the dense sweep. Compares every row of
/// chains starting at 2040..2047 (one launch, eight splits, compact lists)
/// bit for bit against the same row launched alone, and checks that the
/// mask walk would have differed.
void CheckBudgetRows(std::uint32_t seed) {
  constexpr std::uint32_t kBudget = 512;
  constexpr std::uint32_t kTopK = kBudget * kRatio;
  constexpr std::uint32_t kSplits = 8;
  constexpr std::uint32_t kChain = 8;
  constexpr std::uint32_t kFirst = kTopK - 8;
  const std::uint32_t n_kv = kFirst + 7 + kChain;
  const std::uint32_t mask_words = ((n_kv + kRatio - 1) / kRatio + 31) / 32;
  const std::size_t kv_count = static_cast<std::size_t>(n_kv) * kKvWidth;
  std::vector<__half> kh(kv_count);
  std::vector<__half> vh(kv_count);
  {
    const auto kf = MakeValues(kv_count, seed ^ 0xAAAAU, 1.0F);
    const auto vf = MakeValues(kv_count, seed ^ 0x3333U, 1.0F);
    gufo::test::ParallelFor(kv_count, [&](std::size_t i) {
      kh[i] = __float2half(kf[i]);
      vh[i] = __float2half(vf[i]);
    });
  }
  HipBuffer<__half> d_k(kv_count);
  HipBuffer<__half> d_v(kv_count);
  Upload(&d_k, kh);
  Upload(&d_v, vh);
  const std::size_t q_count = std::size_t{kChain} * kQWidth;
  HipBuffer<float> d_q(q_count);
  HipBuffer<std::uint32_t> d_mask(std::size_t{kChain} * mask_words);
  HipBuffer<std::uint32_t> d_pos(1);
  HipBuffer<std::uint32_t> d_lists(std::size_t{kChain} * kBudget);
  HipBuffer<std::uint32_t> d_counts(kChain);
  HipBuffer<float> d_partials(std::size_t{kChain} * kHeads * kSplits *
                              (kDim + 2));
  HipBuffer<float> d_out(q_count);
  std::uint32_t state = seed ^ 0x77777777U;
  std::uint32_t walk_differs = 0;
  for (std::uint32_t first = kFirst; first < kTopK; ++first) {
    const auto qv = MakeValues(q_count, seed + first, 4.0F);
    // The selector's mask: every word of a row within the budget, else a
    // random full budget of complete blocks.
    std::vector<std::uint32_t> mask(std::size_t{kChain} * mask_words);
    for (std::uint32_t t = 0; t < kChain; ++t) {
      const std::uint32_t complete = (first + t + 1) / kRatio;
      std::uint32_t* row = mask.data() + std::size_t{t} * mask_words;
      if (complete <= kBudget) {
        std::fill(row, row + mask_words, 0xFFFFFFFFU);
        continue;
      }
      for (std::uint32_t selected = 0; selected < kBudget;) {
        const auto block = NextRandom(&state) % complete;
        if ((row[block / 32] & (1U << (block % 32))) == 0) {
          row[block / 32] |= 1U << (block % 32);
          ++selected;
        }
      }
    }
    Upload(&d_q, qv);
    Upload(&d_mask, mask);
    const auto launch = [&](std::uint32_t row, std::uint32_t rows, bool masked,
                            std::uint32_t dense_extent) {
      Upload(&d_pos, std::vector<std::uint32_t>{first + row});
      q::Attention(
          d_q.get() + std::size_t{row} * kQWidth, d_k.get(), d_v.get(),
          masked ? d_mask.get() + std::size_t{row} * mask_words : nullptr,
          mask_words, d_out.get() + std::size_t{row} * kQWidth,
          d_partials.get(), kSplits, rows, d_pos.get(), kHeads, kKvHeads, kDim,
          kRatio, nullptr, d_lists.get(), d_counts.get(), kBudget,
          dense_extent);
      CheckHip(hipDeviceSynchronize(), "budget attention");
    };
    for (std::uint32_t t = 0; t < kChain; ++t)
      launch(t, 1, first + t >= kTopK, kTopK);
    const auto alone = Download(&d_out, q_count);
    launch(0, kChain, true, kTopK);
    const auto chained = Download(&d_out, q_count);
    launch(0, kChain, true, 0);
    const auto walk = Download(&d_out, q_count);
    for (std::uint32_t t = 0; t < kChain; ++t) {
      const auto at = std::size_t{t} * kQWidth;
      if (std::memcmp(alone.data() + at, chained.data() + at,
                      kQWidth * sizeof(float)) != 0)
        throw std::runtime_error(
            "attention row " + std::to_string(first + t) +
            " differs between a budget-crossing chain and decoding alone");
      walk_differs += std::memcmp(alone.data() + at, walk.data() + at,
                                  kQWidth * sizeof(float)) != 0;
    }
  }
  // Rows with an incomplete tail block before the budget take another tile
  // partition on the mask walk; the check must be able to see that.
  if (walk_differs == 0)
    throw std::runtime_error("the budget check cannot tell the routes apart");
  std::cout << "budget-crossing chains from " << kFirst << " to " << kTopK - 1
            << ": rows bitwise-equal to decoding alone (" << walk_differs
            << " rows differ on the mask walk)\n";
}

void CheckChunks(std::uint32_t n, std::uint32_t split) {
  const std::size_t count = std::size_t(n) * kQWidth;
  HipBuffer<float> queries(count), gates(count), full(count), chunked(count);
  HipBuffer<__half> keys(std::size_t(n) * kKvWidth),
      values(std::size_t(n) * kKvWidth);
  Upload(&queries, MakeValues(count, 412, 4.0F));
  Upload(&gates, MakeValues(count, 721, 3.0F));
  for (auto* destination : {&keys, &values}) {
    const auto f = MakeValues(std::size_t(n) * kKvWidth,
                              destination == &keys ? 891 : 347, 1.0F);
    std::vector<__half> half(f.size());
    std::transform(f.begin(), f.end(), half.begin(),
                   [](float x) { return __float2half(x); });
    Upload(destination, half);
  }
  const auto run = [&](std::uint32_t start, std::uint32_t rows, float* out) {
    const auto offset = std::size_t(start) * kQWidth;
    if (!q::WmmaCausalAttention(queries.get() + offset, gates.get() + offset,
                                keys.get(), values.get(), nullptr, 0,
                                out + offset, rows, start, kHeads, kKvHeads,
                                kDim, kRatio, nullptr)) {
      throw std::runtime_error("chunk attention rejected geometry");
    }
  };
  run(0, n, full.get());
  run(0, split, chunked.get());
  run(split, n - split, chunked.get());
  const auto a = Download(&full, count);
  const auto b = Download(&chunked, count);
  std::size_t differences = 0, first = count;
  float max_error = 0;
  for (std::size_t i = 0; i < count; ++i) {
    if (a[i] != b[i]) {
      ++differences;
      first = std::min(first, i);
      max_error = std::max(max_error, std::abs(a[i] - b[i]));
    }
  }
  std::cout << "chunk attention n=" << n << " split=" << split
            << " differing=" << differences << " max=" << max_error
            << " first_row=" << first / kQWidth << '\n';
  if (differences != 0)
    throw std::runtime_error("attention depends on prefill chunk boundary");
}

void CheckWmmaLiveExtent() {
  HipBuffer<float> qv(kQWidth), gate(kQWidth), out(kQWidth);
  HipBuffer<__half> k(kKvWidth), v(kKvWidth);
  HipBuffer<std::uint32_t> mask(3200);
  // Both cases are refused before any launch, so the small buffers are safe.
  const auto accepts = [&](std::uint32_t n, std::uint32_t start,
                           std::uint32_t words) {
    return q::WmmaCausalAttention(qv.get(), gate.get(), k.get(), v.get(),
                                  mask.get(), words, out.get(), n, start,
                                  kHeads, kKvHeads, kDim, kRatio, nullptr);
  };
  // A row stride narrower than the live extent is a caller error.
  if (accepts(4, 131069, 1024))
    throw std::runtime_error("WMMA accepted a stride below the live extent");
  // Block indices stay in 28 bits: 2^30 visible tokens at most.
  const std::uint32_t limit =
      q::WmmaCausalAttentionContextLimit(kHeads, kKvHeads, kDim, kRatio);
  if (limit != (1U << 30))
    throw std::runtime_error("WMMA context limit is not 2^30 tokens");
  if (accepts(4, limit - 3, (1U << 23) + 1))
    throw std::runtime_error("WMMA accepted an extent past 2^28 blocks");
  std::cout << "WMMA live extent: limit " << limit
            << " tokens, narrow stride refused\n";
}

}  // namespace

int main() {
  try {
    CheckChunks(136, 94);
    CheckChunks(2048, 1025);
    CheckRankSlices(100, 0, false, false, 0x51C3U);
    CheckRankSlices(77, 51, true, false, 0x51C4U);
    CheckRankSlices(96, 4096, true, true, 0x51C5U);
    CheckRankSlices(7, 65533, true, true, 0x51C6U);
    CheckRankSlices(5, 131069, true, true, 0x51C7U);
    CheckBudgetRows(0xB0D6E7U);
    CheckWmmaLiveExtent();
    CheckPositionPastMask();
    CheckPreparation(1, 0, 64);
    CheckPreparation(8, 4096, 64);
    CheckPreparation(65, 131069, 64);
    CheckPreparation(7, 131069, 256);
    CheckPreparation(8, 4096, 64, Yarn(1.5625F));
    CheckPreparation(65, 300000, 64, Yarn(2.5F));
    CheckRopeSinCos();
    CheckYarnPhase(1.0F, 262143);  // off: sincosf accuracy at native depth
    for (const float factor : {1.5625F, 2.5F, 4.0F})
      for (const std::uint32_t position : {1000U, 300000U, 650000U})
        CheckYarnPhase(factor, position);
    CheckYarnVisionPhase(2.5F);
    CheckRerotation({1.0F, 2.0F}, 300000);
    CheckRerotation({2.0F, 4.0F}, 300000);
    CheckRerotation({2.0F, 1.0F}, 300000);
    CheckRerotation({1.0F, 2.0F, 3.0F, 3.875F}, 300000);
    CheckRerotation({1.5625F, 1.0F}, 300000, 262144);
    CheckRerotation({1.0F, 1.5625F, 1.0F, 1.5625F}, 300000);
    CheckOracleRms();
    // Structured selections against the sparse path's 1024-block compaction
    // windows and 64-block key tiles. At 131069 the last 512 blocks sit in
    // the final window; 262141 spans all 64 windows of the native context,
    // so 63 blocks per window carry every partial-tile size once.
    constexpr std::uint32_t kWindow = 1024;
    const auto spread = [](std::uint32_t count) {
      return [count](std::uint32_t complete, std::vector<std::uint32_t>* out) {
        for (std::uint32_t j = 0; j < count && j < complete; ++j) {
          out->push_back(static_cast<std::uint32_t>(
              static_cast<std::uint64_t>(j) * complete / count));
        }
      };
    };
    const auto per_window = [](std::uint32_t count) {
      return [count](std::uint32_t complete, std::vector<std::uint32_t>* out) {
        for (std::uint32_t w0 = 0; w0 < complete; w0 += kWindow) {
          for (std::uint32_t j = 0; j < count; ++j) {
            const std::uint32_t b = w0 + j * 16 + (w0 / kWindow) % 16;
            if (b < complete) {
              out->push_back(b);
            }
          }
        }
      };
    };
    const BlockPattern last_budget = [](std::uint32_t complete,
                                        std::vector<std::uint32_t>* out) {
      for (std::uint32_t b = complete - std::min(512U, complete); b < complete;
           ++b) {
        out->push_back(b);
      }
    };
    const BlockPattern one_window = [](std::uint32_t complete,
                                       std::vector<std::uint32_t>* out) {
      for (std::uint32_t j = 0; j < 64 && 7 * kWindow + j * 16 < complete;
           ++j) {
        out->push_back(7 * kWindow + j * 16);
      }
    };
    struct Structured {
      const char* name;
      std::uint32_t start_pos;
      BlockPattern pattern;
    };
    const Structured structured[] = {
        {"last-512", 131069, last_budget},
        {"63-per-window", 262141, per_window(63)},
        {"1-per-window", 262141, per_window(1)},
        {"40-total", 131069, spread(40)},
        {"64-in-one-window", 131069, one_window},
        {"513-total", 131069, spread(513)},
        {"576-total", 131069, spread(576)},
        // A YaRN-scaled capacity (409600 at factor 1.5625, 3200 mask words):
        // chunks past the native 262144 tokens take this same kernel.
        {"63-per-window-past-native", 409597, per_window(63)},
    };
    // Compacted selections: a short context that selects every block, then
    // the budgeted rows at increasing depth, up to the 160K decode target.
    std::uint32_t list_seed = 0x115700U;
    for (const std::uint32_t depth : {1500U, 8192U, 32768U, 163840U}) {
      for (const std::uint32_t n : {1U, 3U, 8U}) {
        CheckLists(n, depth, list_seed++);
      }
    }
    // A single AR row uses the same gated merge for Qwen4 and each
    // Flash-Next rank. Exercise a mask past the 512-block budget.
    CheckLists(1, 4096, list_seed++, 16, 2);
    CheckLists(1, 4096, list_seed++, 12, 1);
    std::uint32_t structured_seed = 0x5EED0000U;
    for (const Structured& c : structured) {
      for (const std::uint32_t n : {1U, 3U}) {
        CheckStructured(c.name, n, c.start_pos, c.pattern, structured_seed++);
      }
    }
    // At ratio 1 a tile is 256 blocks, so partial tiles reach 231 blocks,
    // more than the room kept for a ratio-4 carry. Alternating 999 and 100
    // selected blocks per window attends some partial tiles in their window
    // and carries others.
    const BlockPattern alternating = [](std::uint32_t complete,
                                        std::vector<std::uint32_t>* out) {
      for (std::uint32_t b = 0; b < complete; ++b) {
        if (b % kWindow < ((b / kWindow) % 2 == 0 ? 999U : 100U)) {
          out->push_back(b);
        }
      }
    };
    for (const std::uint32_t n : {1U, 3U}) {
      CheckStructured("ratio-1-alternating", n, 8189, alternating,
                      structured_seed++, 1);
    }
    struct Case {
      std::uint32_t n_tokens;
      std::uint32_t start_pos;
      bool masked;
      bool sparse;
      bool bounded{false};
    };
    const Case cases[] = {
        {1, 255, false, false},       {1, 256, false, false},
        {2, 255, false, false},       {4, 254, false, false},
        {4, 4096, false, false},      {3, 9000, true, true},
        {100, 0, false, false},       {64, 37, false, false},
        {100, 0, true, false},        {77, 51, true, false},
        {96, 4096, true, true},       {70, 8000, true, true},
        {5, 32765, true, true, true}, {7, 65533, true, true, true},
        {5, 131069, true, true},      {7, 131069, true, true, true},
        {17, 2047, true, true, true}};
    bool ok = true;
    std::uint32_t seed = 0x1234ABCDU;
    for (const std::uint32_t heads : {24U, 16U}) {
      kHeads = heads;
      kQWidth = heads * kDim;
      if (heads == 16) {
        for (unsigned n = 1; n <= 8; ++n)
          CheckPreparation(n, 2046, 64);
        CheckPreparation(8, 2047, 64, Yarn(1.5625F));
      }
      for (const Case& c : cases) {
        const double worst = Compare(c.n_tokens, c.start_pos, c.masked, seed++,
                                     c.sparse, c.bounded);
        std::cout << "WMMA attention heads=" << heads << " n=" << c.n_tokens
                  << " start=" << c.start_pos
                  << (c.masked ? (c.sparse ? " sparse" : " masked") : " dense")
                  << " worst absolute error " << worst << '\n';
        // The reference accumulates FP32 probabilities; the WMMA route rounds
        // Q and P to FP16, so the contract is a small absolute envelope on
        // values of order one.
        ok = ok && worst < 2e-2;
      }
    }
    kHeads = 24;
    kQWidth = kHeads * kDim;
    // A capacity wider than 262,144 (3,200 words at 409,600). Up to 2,048
    // live words the union mask is built in one pass; past it (2,049 words
    // at 262,141 + 4, then up to 3,200 at 409,600) in several. Budgeted rows
    // compact their union; one-in-sixteen random rows overflow the list and
    // walk the union words, in LDS up to 1,026 words and recomputed from
    // the rows' masks beyond (1,563 words at 200,000, still one pass).
    struct Wide {
      std::uint32_t n_tokens;
      std::uint32_t start_pos;
      bool bounded;
    };
    for (const Wide& c :
         {Wide{5, 131069, true}, Wide{4, 200000, false}, Wide{4, 262140, true},
          Wide{4, 262141, true}, Wide{4, 262141, false}, Wide{7, 262141, true},
          Wide{4, 397688, true}, Wide{7, 397688, true}, Wide{5, 409595, true},
          Wide{5, 409595, false}}) {
      const double worst =
          Compare(c.n_tokens, c.start_pos, true, seed++, true, c.bounded, 3200);
      std::cout << "WMMA attention n=" << c.n_tokens << " start=" << c.start_pos
                << " stride=3200 " << (c.bounded ? "budgeted" : "sparse")
                << " worst absolute error " << worst << '\n';
      ok = ok && worst < 2e-2;
    }
    // Union sizes around the list's capacity, past the extent whose words fit
    // LDS: 2,050 blocks is the most a model's four queries reach, 2,052 fill
    // the list, 2,053 overflow it.
    for (const std::uint32_t heads : {24U, 16U}) {
      kHeads = heads;
      kQWidth = heads * kDim;
      for (const std::uint32_t blocks : {2050U, 2052U, 2053U}) {
        const double worst =
            Compare(4, 200001, true, seed++, true, false, 0, blocks);
        std::cout << "WMMA attention heads=" << heads << " union=" << blocks
                  << " worst absolute error " << worst << '\n';
        ok = ok && worst < 1e-3;
      }
    }
    return ok ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
