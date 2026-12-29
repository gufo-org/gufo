#include <gufo/ext/families/qwen/qwen4exp_mmq/qwen4exp_mmq.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/families/qwen/kernels/ops/token.hpp"
#include "src/families/qwen/qwen4exp_engine/mtp_sampling.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/runtime/sampling/sampling.hpp"

namespace q = gufo::models::qwen4exp::rocm;
namespace {

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
  }
}

struct DeviceDelete {
  void operator()(void* pointer) const { (void)hipFree(pointer); }
};

template<typename T>
auto Allocate(std::size_t count) {
  T* pointer = nullptr;
  CheckHip(hipMalloc(&pointer, count * sizeof(T)), "allocate");
  return std::unique_ptr<T, DeviceDelete>(pointer);
}

void CheckSelectedHiddenNorm() {
  constexpr auto dim = q::kMtpHiddenNormDim;
  std::vector<float> rows(10 * dim);
  std::uint32_t state = 17;
  for (auto& v : rows) {
    state = state * 1664525U + 1013904223U;
    v = static_cast<float>(static_cast<int>(state >> 16) - 32768) / 8192.0F;
  }
  auto src = Allocate<float>(rows.size());
  auto dst = Allocate<float>(8 * dim);
  auto index = Allocate<std::int32_t>(1);
  CheckHip(hipMemcpy(src.get(), rows.data(), rows.size() * sizeof(float),
                     hipMemcpyHostToDevice),
           "hidden rows");
  const auto* carry = src.get() + 8 * dim;
  const auto* gamma = carry + dim;
  for (int n = 1; n <= 8; ++n) {
    std::vector<float> expected(n * dim), actual(n * dim);
    const auto bytes = expected.size() * sizeof(float);
    for (int start = n == 1 ? -1 : 0; start + n <= 8; ++start) {
      CheckHip(
          hipMemcpy(index.get(), &start, sizeof(start), hipMemcpyHostToDevice),
          "hidden index");
      q::MtpHidden(src.get(), carry, index.get(), dst.get(), n, dim, nullptr);
      q::RmsNormRows(dst.get(), gamma, dst.get(), n, dim, 1, 1e-6F, nullptr);
      CheckHip(
          hipMemcpy(expected.data(), dst.get(), bytes, hipMemcpyDeviceToHost),
          "separate hidden norm");
      CheckHip(hipMemset(dst.get(), 0xff, bytes), "clear hidden norm");
      q::MtpHiddenNorm(src.get(), carry, index.get(), gamma, dst.get(), n,
                       1e-6F, nullptr);
      CheckHip(
          hipMemcpy(actual.data(), dst.get(), bytes, hipMemcpyDeviceToHost),
          "selected hidden norm");
      if (std::memcmp(expected.data(), actual.data(), bytes) != 0)
        throw std::runtime_error("MTP hidden norm differs at " +
                                 std::to_string(start) + " width " +
                                 std::to_string(n));
    }
  }
}

void CheckPenaltyArgmax(std::uint32_t vocab) {
  namespace sampling = gufo::sampling;
  // Ragged vocabularies end at the allocation boundary, with every MTP width.
  for (unsigned rows = 1; rows <= 7; ++rows) {
    for (unsigned mode = 0; mode < 5; ++mode) {
      sampling::SamplingConfig config{
          .seed = 73,
          .repeat_penalty = mode == 1 ? 0.7F : 1.3F,
          .repeat_last_n = mode == 2 ? 0U : 3U,
          .frequency_penalty = mode == 1 ? -0.4F : 0.2F,
          .presence_penalty = mode == 1 ? -1.5F : 1.5F};
      if (mode >= 3) {
        config.repeat_penalty = 1;
        config.frequency_penalty = 0;
        config.presence_penalty = 1.0e-8F;
      }
      sampling::SamplerState sampler(config,
                                     std::vector<sampling::TokenId>{0, 1, 0});
      sampler.Accept(0);
      sampler.Accept(vocab - 1);
      std::vector<float> logits(std::size_t(rows) * vocab);
      std::vector<sampling::TokenPenalty> counts;
      q::GreedyPenaltyRows batch{};
      std::vector<int> expected(rows, -1);
      for (unsigned row = 0; row < rows; ++row) {
        auto values =
            std::span(logits).subspan(std::size_t(row) * vocab, vocab);
        for (unsigned i = 0; i < vocab; ++i)
          values[i] =
              float(int((i * 7919U + row * 31U) % 65521U) - 32768) / 32768;
        values[0] = values[vocab - 1] = mode == 2 ? -1.e35F : 1.0F;
        if (mode == 2)
          std::fill(values.begin(), values.end(), -1.e35F);
        if (mode >= 3) {
          std::fill(values.begin(), values.end(), -100.0F);
          // FP32 penalty arithmetic incorrectly picks token zero here.
          values[0] = values[1] = 1.0F;
          values[vocab - 1] = std::numeric_limits<float>::infinity();
        }
        if (mode == 4)
          std::fill(values.begin(), values.end(),
                    std::numeric_limits<float>::quiet_NaN());
        const auto penalties = sampler.penalties();
        counts.insert(counts.end(), penalties.begin(), penalties.end());
        batch.offsets[row + 1] = counts.size();
        try {
          expected[row] = sampler.Sample(values);
        } catch (const std::runtime_error&) {
          if (mode != 4)
            throw;
        }
        sampler.Accept((row + 2) % vocab);
      }
      auto device_logits = Allocate<float>(logits.size());
      auto device_counts = Allocate<sampling::TokenPenalty>(counts.size());
      auto partial =
          Allocate<q::PenaltyArgmaxCandidate>(rows * q::kArgmaxParts);
      auto output = Allocate<q::ArgmaxCandidate>(rows);
      CheckHip(hipMemcpy(device_logits.get(), logits.data(),
                         logits.size() * sizeof(float), hipMemcpyHostToDevice),
               "penalty logits");
      CheckHip(
          hipMemcpy(device_counts.get(), counts.data(),
                    counts.size() * sizeof(counts[0]), hipMemcpyHostToDevice),
          "penalty histories");
      batch.penalties = device_counts.get();
      q::PenalizedArgmax(device_logits.get(), batch, config.repeat_penalty,
                         config.frequency_penalty, config.presence_penalty,
                         partial.get(), output.get(), rows, vocab, nullptr);
      std::vector<q::ArgmaxCandidate> actual(rows);
      CheckHip(hipMemcpy(actual.data(), output.get(), rows * sizeof(actual[0]),
                         hipMemcpyDeviceToHost),
               "penalty predictions");
      for (unsigned row = 0; row < rows; ++row) {
        if (actual[row].index != expected[row] ||
            (expected[row] < 0 && std::isfinite(actual[row].value)))
          throw std::runtime_error("penalty argmax differs from CPU: vocab=" +
                                   std::to_string(vocab) +
                                   " row=" + std::to_string(row) +
                                   " mode=" + std::to_string(mode));
      }
      std::vector<float> retained(logits.size());
      CheckHip(
          hipMemcpy(retained.data(), device_logits.get(),
                    retained.size() * sizeof(float), hipMemcpyDeviceToHost),
          "retained logits");
      if (std::memcmp(retained.data(), logits.data(),
                      logits.size() * sizeof(float)))
        throw std::runtime_error("penalty selection modified frontier logits");
    }
  }
  std::cout << "penalty argmax CPU exact: vocab=" << vocab << " widths=1..7\n";
}

void CheckArgmax(std::uint32_t vocab) {
  constexpr std::uint32_t rows = 10;
  constexpr std::int32_t guard = -1234567;
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  std::vector<float> logits(static_cast<std::size_t>(rows) * vocab);
  for (std::uint32_t t = 0; t < rows; ++t) {
    float* row = logits.data() + static_cast<std::size_t>(t) * vocab;
    for (std::uint32_t i = 0; i < vocab; ++i) {
      row[i] = -static_cast<float>((i * 7919U + t * 31U) % 65521U);
    }
    switch (t) {
      case 0:
        row[vocab - 1] = 10.0F;
        break;
      case 1:
        row[0] = row[vocab - 1] = 10.0F;
        break;
      case 2:
        row[vocab / 3] = row[vocab - 1] = inf;
        break;
      case 3:
        std::fill_n(row, vocab, -inf);
        break;
      case 4:
        row[0] = nan;
        break;
      case 5:
        row[vocab - 1] = nan;
        row[vocab / 2] = 10.0F;
        break;
      case 6:
        std::fill_n(row, vocab, nan);
        break;
      case 7:
        for (std::uint32_t i = 0; i < vocab; ++i)
          row[i] = i % 2 ? 0.0F : -0.0F;
        break;
      case 8:
        row[vocab / 2] = row[vocab - 1] = 10.0F;
        break;
      default:
        break;
    }
  }
  auto device_logits = Allocate<float>(logits.size());
  auto scratch = Allocate<q::ArgmaxCandidate>(q::kArgmaxParts);
  // The draft head's token and confidence per row, in mapped host memory as
  // the executor reads them.
  void* mapped = nullptr;
  CheckHip(hipHostMalloc(&mapped, (2 * rows + 2) * sizeof(std::int32_t)),
           "mapped output");
  const auto actual =
      std::span(static_cast<std::int32_t*>(mapped), 2 * rows + 2);
  const auto greedy_scratch_size = 2 * rows * ((vocab - 1) / 4096 + 1);
  auto greedy_scratch = Allocate<float>(greedy_scratch_size);
  auto greedy_ids = Allocate<std::uint32_t>(rows);
  auto greedy_output = Allocate<q::ArgmaxCandidate>(rows + 2);
  std::vector<q::ArgmaxCandidate> predictions(rows + 2, {-1234567.0F, guard});
  std::ranges::fill(actual, guard);
  CheckHip(hipMemcpy(greedy_output.get(), predictions.data(),
                     predictions.size() * sizeof(predictions[0]),
                     hipMemcpyHostToDevice),
           "initialize greedy output");
  // Reuse the captured selection with changed logits, as the draft executor
  // does.
  hipStream_t stream = nullptr;
  hipGraph_t graph = nullptr;
  hipGraphExec_t executable = nullptr;
  CheckHip(hipStreamCreate(&stream), "create stream");
  CheckHip(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal),
           "capture");
  for (std::uint32_t t = 0; t < rows; ++t)
    q::SelectDraftToken(
        device_logits.get() + static_cast<std::size_t>(t) * vocab,
        scratch.get(), actual.data() + 1 + 2 * t, vocab, {}, stream);
  gufo::hip::LaunchBatchedGPUArgmax(
      device_logits.get(), greedy_ids.get(), rows, vocab,
      {greedy_scratch.get(), greedy_scratch_size}, stream);
  q::GatherArgmaxCandidates(device_logits.get(), greedy_ids.get(),
                            greedy_output.get() + 1, rows, vocab, stream);
  CheckHip(hipStreamEndCapture(stream, &graph), "finish capture");
  CheckHip(hipGraphInstantiate(&executable, graph, nullptr, nullptr, 0),
           "instantiate");
  for (int replay = 0; replay < 2; ++replay) {
    CheckHip(hipMemcpyAsync(device_logits.get(), logits.data(),
                            logits.size() * sizeof(float),
                            hipMemcpyHostToDevice, stream),
             "upload logits");
    CheckHip(hipGraphLaunch(executable, stream), "select");
    CheckHip(hipMemcpyAsync(predictions.data(), greedy_output.get(),
                            predictions.size() * sizeof(predictions[0]),
                            hipMemcpyDeviceToHost, stream),
             "download greedy predictions");
    CheckHip(hipStreamSynchronize(stream), "synchronize");
    if (actual.front() != guard || actual.back() != guard) {
      throw std::runtime_error("argmax overwrote output guard");
    }
    if (predictions.front().index != guard ||
        predictions.back().index != guard ||
        predictions.front().value != -1234567.0F ||
        predictions.back().value != -1234567.0F)
      throw std::runtime_error("greedy argmax overwrote output guard");
    for (std::uint32_t t = 0; t < rows; ++t) {
      const float* row = logits.data() + static_cast<std::size_t>(t) * vocab;
      const auto expected =
          static_cast<std::int32_t>(std::max_element(row, row + vocab) - row);
      if (actual[1 + 2 * t] != expected) {
        throw std::runtime_error(
            "argmax mismatch: vocab=" + std::to_string(vocab) + " row=" +
            std::to_string(t) + " expected=" + std::to_string(expected) +
            " actual=" + std::to_string(actual[1 + 2 * t]));
      }
      double sum = 0;
      for (std::uint32_t i = 0; i < vocab; ++i)
        if (std::isfinite(row[i]))
          sum += std::exp(static_cast<double>(row[i]) - row[expected]);
      const double want = std::isfinite(row[expected]) && sum > 0 ? 1 / sum : 0;
      const double confidence = std::bit_cast<float>(actual[2 + 2 * t]);
      if (!(std::abs(confidence - want) <= 1e-4 * want))
        throw std::runtime_error(
            "draft confidence: vocab=" + std::to_string(vocab) +
            " row=" + std::to_string(t) + " expected=" + std::to_string(want) +
            " actual=" + std::to_string(confidence));
      const auto& prediction = predictions[t + 1];
      gufo::sampling::SamplerState sampler;
      std::uint32_t greedy = 0;
      bool finite = true;
      try {
        greedy = sampler.Sample({row, vocab});
      } catch (const std::runtime_error&) {
        finite = false;
      }
      if (!finite) {
        if (std::isfinite(prediction.value))
          throw std::runtime_error("greedy argmax accepted nonfinite row");
      } else if (prediction.index != static_cast<std::int32_t>(greedy) ||
                 std::bit_cast<std::uint32_t>(prediction.value) !=
                     std::bit_cast<std::uint32_t>(row[greedy])) {
        throw std::runtime_error(
            "greedy argmax disagrees with sampler: vocab=" +
            std::to_string(vocab) + " row=" + std::to_string(t));
      }
    }
    std::reverse(logits.begin(), logits.end());
  }
  CheckHip(hipHostFree(mapped), "mapped output free");
  CheckHip(hipGraphExecDestroy(executable), "destroy executable");
  CheckHip(hipGraphDestroy(graph), "destroy graph");
  CheckHip(hipStreamDestroy(stream), "destroy stream");
  std::cout << "MTP argmax vocab=" << vocab
            << ": CPU oracle and graph replay passed\n";
}

/// SelectDraftCandidates over `rows` draft head rows, the last quarter of them
/// a table with empty slots, against a CPU sort: ties of any size (which
/// overflow its list), signed zeros, nonfinite logits and rows with fewer
/// finite logits than candidates.
void CheckCandidates(std::uint32_t rows) {
  using Output = gufo::models::qwen4exp::MtpCandidateLogits;
  constexpr auto kCandidates = gufo::models::qwen4exp::kMtpCandidates;
  constexpr std::uint32_t kGuard = 0xDEADBEEF;
  const std::uint32_t prefix = rows - rows / 4;
  std::vector<std::int32_t> table(rows - prefix + 1, 0x7EADBEEF);
  for (std::uint32_t i = 0; i + prefix < rows; ++i)
    table[i] = i % 5 == 3 ? -1 : static_cast<std::int32_t>(1000000 + i);
  // One entry short: its last row reads as an empty slot.
  const std::uint32_t table_rows = rows - prefix > 1 ? rows - prefix - 1 : 0;
  const auto token = [&](std::uint32_t row) {
    return row < prefix ? row
           : row - prefix < table_rows
               ? static_cast<std::uint32_t>(table[row - prefix])
               : UINT32_MAX;
  };
  auto device_table = Allocate<std::int32_t>(table.size());
  CheckHip(hipMemcpy(device_table.get(), table.data(), table.size() * 4,
                     hipMemcpyHostToDevice),
           "draft table upload");
  const std::size_t parts = (rows + 255) / 256;
  auto scratch = Allocate<std::uint32_t>(parts + 1);
  CheckHip(hipMemcpy(scratch.get() + parts, &kGuard, 4, hipMemcpyHostToDevice),
           "candidate scratch guard");
  auto device_logits = Allocate<float>(rows);
  void* mapped = nullptr;
  CheckHip(hipHostMalloc(&mapped, 3 * sizeof(Output)), "mapped candidates");
  auto* outputs = static_cast<Output*>(mapped);
  std::memset(mapped, 0x5A, 3 * sizeof(Output));
  const auto untouched = [](const Output& output) {
    const auto* bytes = reinterpret_cast<const unsigned char*>(&output);
    return std::all_of(bytes, bytes + sizeof(Output),
                       [](unsigned char b) { return b == 0x5A; });
  };
  hipStream_t stream = nullptr;
  hipGraph_t graph = nullptr;
  hipGraphExec_t executable = nullptr;
  CheckHip(hipStreamCreate(&stream), "candidate stream");
  CheckHip(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal),
           "candidate capture");
  q::SelectDraftCandidates(device_logits.get(), scratch.get(), outputs + 1,
                           rows, {prefix, device_table.get(), table_rows},
                           stream);
  CheckHip(hipStreamEndCapture(stream, &graph), "candidate capture end");
  CheckHip(hipGraphInstantiate(&executable, graph, nullptr, nullptr, 0),
           "candidate graph");
  std::uint32_t state = 0x9E3779B9U;
  const auto next = [&] {
    state = state * 1664525U + 1013904223U;
    return state >> 8;
  };
  std::vector<float> logits(rows);
  for (unsigned mode = 0; mode < 8; ++mode) {
    for (std::uint32_t i = 0; i < rows; ++i) {
      const float spread = static_cast<float>(next() % 1000003) / 50000.0F;
      logits[i] = mode == 0   ? static_cast<float>((i * 7919U) % 257)
                  : mode == 1 ? (i % 2 ? 0.0F : -0.0F)
                  : mode == 2 ? std::numeric_limits<float>::quiet_NaN()
                  : mode == 3 ? (i + kCandidates >= rows ? 10.0F : -100.0F)
                  : mode == 4 ? (i % 1021 == 5 && i < 40 * 1021
                                     ? static_cast<float>(i % 7)
                                     : -std::numeric_limits<float>::infinity())
                  : mode == 5 ? -1.5F
                              : spread - 30.0F;
    }
    if (mode == 0) {
      logits[0] = std::numeric_limits<float>::infinity();
      logits[rows - 1] = std::numeric_limits<float>::quiet_NaN();
    }
    // Empty slots, as MaskDraftLogits leaves them.
    if (mode == 7)
      for (std::uint32_t i = prefix; i < rows; ++i)
        if (token(i) == UINT32_MAX)
          logits[i] = -std::numeric_limits<float>::infinity();
    std::vector<std::uint32_t> expected;
    for (std::uint32_t i = 0; i < rows; ++i)
      if (std::isfinite(logits[i]))
        expected.push_back(i);
    std::ranges::stable_sort(
        expected, [&](auto a, auto b) { return logits[a] > logits[b]; });
    expected.resize(std::min<std::size_t>(expected.size(), kCandidates));
    CheckHip(
        hipMemcpyAsync(device_logits.get(), logits.data(), rows * sizeof(float),
                       hipMemcpyHostToDevice, stream),
        "candidate upload");
    CheckHip(hipGraphLaunch(executable, stream), "candidate replay");
    CheckHip(hipStreamSynchronize(stream), "candidate synchronization");
    const auto& actual = outputs[1];
    const auto where = " (" + std::to_string(rows) + " rows, mode " +
                       std::to_string(mode) + ")";
    if (actual.size != expected.size())
      throw std::runtime_error("draft candidate count " +
                               std::to_string(actual.size) + ", expected " +
                               std::to_string(expected.size()) + where);
    for (std::size_t i = 0; i < expected.size(); ++i)
      if (actual.ids[i] != token(expected[i]) ||
          std::bit_cast<std::uint32_t>(actual.logits[i]) !=
              std::bit_cast<std::uint32_t>(logits[expected[i]]))
        throw std::runtime_error("draft candidate " + std::to_string(i) +
                                 " disagrees with the CPU" + where);
    std::uint32_t guard = 0;
    CheckHip(hipMemcpy(&guard, scratch.get() + parts, 4, hipMemcpyDeviceToHost),
             "candidate scratch guard");
    if (guard != kGuard || !untouched(outputs[0]) || !untouched(outputs[2]))
      throw std::runtime_error("draft candidate guard changed" + where);
  }
  CheckHip(hipGraphExecDestroy(executable), "candidate graph destroy");
  CheckHip(hipGraphDestroy(graph), "candidate source graph destroy");
  CheckHip(hipStreamDestroy(stream), "candidate stream destroy");
  CheckHip(hipHostFree(mapped), "mapped candidates free");
  std::cout << "draft candidates, " << rows
            << " rows: order, ties, tokens, guards and graph replay passed\n";
}

}  // namespace

// ggml quantize_row_q4_K_ref on dequantized Q8_0 values, in plain IEEE
// single precision (no contraction): the order QuantizeQ8_0ToQ4K keeps on
// the device.
int HostNearest(float value) {
  return static_cast<int>(std::nearbyint(value));
}

float HostQkx2(const float* x, const float* w, float* the_min,
               std::uint8_t* codes) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  float min = x[0], max = x[0], sum_w = w[0], sum_x = sum_w * x[0];
  for (int i = 1; i < 32; ++i) {
    min = std::min(min, x[i]);
    max = std::max(max, x[i]);
    sum_w += w[i];
    sum_x += w[i] * x[i];
  }
  if (min > 0)
    min = 0;
  if (max == min) {
    std::fill_n(codes, 32, 0);
    *the_min = -min;
    return 0;
  }
  float iscale = 15.0F / (max - min);
  float scale = 1 / iscale;
  float best = 0;
  for (int i = 0; i < 32; ++i) {
    const int l = std::clamp(HostNearest(iscale * (x[i] - min)), 0, 15);
    codes[i] = static_cast<std::uint8_t>(l);
    const float diff = scale * static_cast<float>(l) + min - x[i];
    best += w[i] * (diff * diff);
  }
  for (int step = 0; step <= 20; ++step) {
    iscale = (-1.0F + 0.1F * static_cast<float>(step) + 15.0F) / (max - min);
    float sum_l = 0, sum_l2 = 0, sum_xl = 0;
    for (int i = 0; i < 32; ++i) {
      const float l = static_cast<float>(
          std::clamp(HostNearest(iscale * (x[i] - min)), 0, 15));
      sum_l += w[i] * l;
      sum_l2 += w[i] * l * l;
      sum_xl += w[i] * l * x[i];
    }
    const float det = sum_w * sum_l2 - sum_l * sum_l;
    if (det <= 0)
      continue;
    float this_scale = (sum_w * sum_xl - sum_x * sum_l) / det;
    float this_min = (sum_l2 * sum_x - sum_l * sum_xl) / det;
    if (this_min > 0) {
      this_min = 0;
      this_scale = sum_xl / sum_l2;
    }
    float error = 0;
    for (int i = 0; i < 32; ++i) {
      const float l = static_cast<float>(
          std::clamp(HostNearest(iscale * (x[i] - min)), 0, 15));
      const float diff = this_scale * l + this_min - x[i];
      error += w[i] * (diff * diff);
    }
    if (error < best) {
      for (int i = 0; i < 32; ++i)
        codes[i] = static_cast<std::uint8_t>(
            std::clamp(HostNearest(iscale * (x[i] - min)), 0, 15));
      best = error;
      scale = this_scale;
      min = this_min;
    }
  }
  *the_min = -min;
  return scale;
}

void HostQ4K(const float* x, std::uint8_t* out) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  float scales[8], mins[8], max_scale = 0, max_min = 0;
  std::uint8_t codes[256]{};
  for (int j = 0; j < 8; ++j) {
    const float* v = x + 32 * j;
    float sum_x2 = 0;
    for (int i = 0; i < 32; ++i)
      sum_x2 += v[i] * v[i];
    const float av_x = std::sqrt(sum_x2 / 32);
    float w[32];
    for (int i = 0; i < 32; ++i)
      w[i] = av_x + std::fabs(v[i]);
    scales[j] = HostQkx2(v, w, &mins[j], codes + 32 * j);
    max_scale = std::max(max_scale, scales[j]);
    max_min = std::max(max_min, mins[j]);
  }
  const float inv_scale = max_scale > 0 ? 63.0F / max_scale : 0.0F;
  const float inv_min = max_min > 0 ? 63.0F / max_min : 0.0F;
  std::uint8_t* packed = out + 4;
  std::fill_n(packed, 12, 0);
  std::uint8_t sc[8], m[8];
  for (int j = 0; j < 8; ++j) {
    sc[j] = std::min<std::uint8_t>(
        63, static_cast<std::uint8_t>(HostNearest(inv_scale * scales[j])));
    m[j] = std::min<std::uint8_t>(
        63, static_cast<std::uint8_t>(HostNearest(inv_min * mins[j])));
    if (j < 4) {
      packed[j] = sc[j];
      packed[j + 4] = m[j];
    } else {
      packed[j + 4] = (sc[j] & 0xF) | ((m[j] & 0xF) << 4);
      packed[j - 4] |= (sc[j] >> 4) << 6;
      packed[j] |= (m[j] >> 4) << 6;
    }
  }
  const auto d = static_cast<_Float16>(max_scale / 63.0F);
  const auto dmin = static_cast<_Float16>(max_min / 63.0F);
  std::memcpy(out, &d, 2);
  std::memcpy(out + 2, &dmin, 2);
  // A zero 6-bit scale keeps the search's codes, as ggml does.
  for (int j = 0; j < 8; ++j) {
    const float scale = static_cast<float>(d) * static_cast<float>(sc[j]);
    const float shift = static_cast<float>(dmin) * static_cast<float>(m[j]);
    for (int i = 0; scale != 0 && i < 32; ++i)
      codes[32 * j + i] = static_cast<std::uint8_t>(
          std::clamp(HostNearest((x[32 * j + i] + shift) / scale), 0, 15));
  }
  for (int byte = 0; byte < 128; ++byte)
    out[16 + byte] = codes[64 * (byte / 32) + byte % 32] |
                     (codes[64 * (byte / 32) + 32 + byte % 32] << 4);
}
// The draft head's Q4_K copy: device bytes equal the host reference, rows
// are close to their Q8_0 values, and a row's projection is the same at
// every batch width.
void CheckQ4KDraftHead() {
  constexpr std::uint32_t kRows = 96, kCols = 2560, kBlocks = kCols / 32;
  std::vector<std::uint8_t> q8(std::size_t{kRows} * kBlocks * 34);
  std::vector<float> values(std::size_t{kRows} * kCols);
  std::uint32_t state = 0x1234567U;
  const auto next = [&] {
    state = state * 1664525U + 1013904223U;
    return state >> 8;
  };
  for (std::size_t b = 0; b < std::size_t{kRows} * kBlocks; ++b) {
    // Mixed scales, so some sub-blocks round to a zero 6-bit scale; a few
    // constant, positive-only, negative-only and zero blocks.
    const float scale = (b % 7 == 3 ? 1.0e-5F : 1.0e-3F) *
                        static_cast<float>(1 + next() % 1000);
    const auto d = static_cast<_Float16>(scale);
    std::memcpy(&q8[b * 34], &d, 2);
    for (int i = 0; i < 32; ++i) {
      int code = static_cast<int>(next() % 255) - 127;
      if (b % 29 == 5)
        code = 17;
      else if (b % 31 == 7)
        code = std::abs(code);
      else if (b % 37 == 11)
        code = -std::abs(code);
      else if (b % 41 == 13)
        code = 0;
      q8[b * 34 + 2 + i] =
          static_cast<std::uint8_t>(static_cast<std::int8_t>(code));
      values[b * 32 + i] = static_cast<float>(static_cast<std::int8_t>(code)) *
                           static_cast<float>(d);
    }
  }
  const std::size_t bytes = std::size_t{kRows} * (kCols / 256) * 144;
  auto device_q8 = Allocate<std::uint8_t>(q8.size());
  auto device_q4 = Allocate<std::uint8_t>(bytes);
  CheckHip(
      hipMemcpy(device_q8.get(), q8.data(), q8.size(), hipMemcpyHostToDevice),
      "Q8_0 rows");
  q::QuantizeQ8_0ToQ4K(device_q8.get(), device_q4.get(), kRows, kCols, nullptr);
  std::vector<std::uint8_t> actual(bytes);
  CheckHip(
      hipMemcpy(actual.data(), device_q4.get(), bytes, hipMemcpyDeviceToHost),
      "Q4_K rows");
  std::vector<std::uint8_t> expected(bytes);
  for (std::size_t sb = 0; sb < bytes / 144; ++sb)
    HostQ4K(values.data() + sb * 256, expected.data() + sb * 144);
  for (std::size_t sb = 0; sb < bytes / 144; ++sb) {
    if (std::memcmp(&actual[sb * 144], &expected[sb * 144], 144) == 0)
      continue;
    std::string detail;
    for (int i = 0; i < 144; ++i)
      if (actual[sb * 144 + i] != expected[sb * 144 + i])
        detail += " [" + std::to_string(i) + "] " +
                  std::to_string(actual[sb * 144 + i]) + "/" +
                  std::to_string(expected[sb * 144 + i]);
    throw std::runtime_error(
        "Q4_K superblock " + std::to_string(sb) +
        " differs from the reference (device/host):" + detail.substr(0, 400));
  }
  // Reconstruction error relative to the Q8_0 values.
  double error = 0, norm = 0;
  for (std::size_t sb = 0; sb < bytes / 144; ++sb) {
    const std::uint8_t* block = actual.data() + sb * 144;
    _Float16 d, dmin;
    std::memcpy(&d, block, 2);
    std::memcpy(&dmin, block + 2, 2);
    const std::uint8_t* packed = block + 4;
    for (int j = 0; j < 8; ++j) {
      const int sc = j < 4
                         ? packed[j] & 63
                         : (packed[j + 4] & 0xF) | ((packed[j - 4] >> 6) << 4);
      const int m = j < 4 ? packed[j + 4] & 63
                          : (packed[j + 4] >> 4) | ((packed[j] >> 6) << 4);
      for (int i = 0; i < 32; ++i) {
        const int byte = 32 * (j / 2) + i;
        const int code = (block[16 + byte] >> (4 * (j % 2))) & 0xF;
        const double value = double(d) * sc * code - double(dmin) * m;
        const double reference = values[sb * 256 + 32 * j + i];
        error += (value - reference) * (value - reference);
        norm += reference * reference;
      }
    }
  }
  if (!(std::sqrt(error / norm) < 0.1))
    throw std::runtime_error("Q4_K draft head reconstruction error");
  // One projection of eight rows against eight projections of one row.
  constexpr int kTokens = 8;
  std::vector<float> x(std::size_t{kTokens} * kCols);
  for (auto& v : x)
    v = static_cast<float>(static_cast<int>(next() % 2001) - 1000) / 997.0F;
  auto device_x = Allocate<float>(x.size());
  auto ids = Allocate<std::int32_t>(kTokens);
  auto batch = Allocate<float>(std::size_t{kTokens} * kRows);
  auto single = Allocate<float>(std::size_t{kTokens} * kRows);
  CheckHip(hipMemcpy(device_x.get(), x.data(), x.size() * sizeof(float),
                     hipMemcpyHostToDevice),
           "draft head input");
  CheckHip(hipMemset(ids.get(), 0, kTokens * sizeof(std::int32_t)),
           "draft head ids");
  if (qwen4exp_mmq_moe_vec(12, device_q4.get(), device_x.get(), ids.get(),
                           batch.get(), kRows, kCols, kTokens, 1, 1,
                           nullptr) != 0)
    throw std::runtime_error("batched Q4_K draft head projection");
  for (int t = 0; t < kTokens; ++t)
    if (qwen4exp_mmq_moe_vec(12, device_q4.get(), device_x.get() + t * kCols,
                             ids.get(), single.get() + t * kRows, kRows, kCols,
                             1, 1, 1, nullptr) != 0)
      throw std::runtime_error("single-row Q4_K draft head projection");
  std::vector<float> batched(std::size_t{kTokens} * kRows);
  std::vector<float> rows(batched.size());
  CheckHip(hipMemcpy(batched.data(), batch.get(),
                     batched.size() * sizeof(float), hipMemcpyDeviceToHost),
           "batched draft logits");
  CheckHip(hipMemcpy(rows.data(), single.get(), rows.size() * sizeof(float),
                     hipMemcpyDeviceToHost),
           "single-row draft logits");
  if (std::memcmp(batched.data(), rows.data(), rows.size() * sizeof(float)))
    throw std::runtime_error("Q4_K draft logits depend on the batch width");
  // Executor::Dense projects the draft head with the dense kernel at 1..8
  // rows; every width must round each row like the routed single-row
  // projection, or a seeded sampled draft depends on concurrent sessions.
  const std::size_t q8_row = qwen4exp_mmq_q8_1_bytes(kTokens, kCols) / kTokens;
  auto device_q8_1 = Allocate<std::uint8_t>(q8_row * kTokens);
  auto dense = Allocate<float>(std::size_t{kTokens} * kRows);
  if (qwen4exp_mmq_quantize_q8_1(device_x.get(), device_q8_1.get(), kTokens,
                                 kCols, nullptr) != 0)
    throw std::runtime_error("draft head input quantization");
  std::vector<float> got(std::size_t{kTokens} * kRows);
  for (int width = 1; width <= kTokens; ++width)
    for (int start = 0; start + width <= kTokens; start += width) {
      if (qwen4exp_mmq_q4_K_dense_vec_preq(
              device_q4.get(), device_q8_1.get() + start * q8_row, dense.get(),
              kRows, width, kCols, nullptr) != 0)
        throw std::runtime_error("dense Q4_K draft head projection");
      const std::size_t count = std::size_t(width) * kRows;
      CheckHip(hipMemcpy(got.data(), dense.get(), count * sizeof(float),
                         hipMemcpyDeviceToHost),
               "dense draft logits");
      if (std::memcmp(got.data(), rows.data() + start * kRows,
                      count * sizeof(float)) != 0)
        throw std::runtime_error("dense Q4_K draft logits of width " +
                                 std::to_string(width) +
                                 " differ from the single-row projection");
    }
  std::cout << "Q4_K draft head: reference bytes, reconstruction and "
               "batch-width invariance passed\n";
}

// The batched draft head's sketch route: each row of a 1..8-row
// launch equals its one-row launch bit for bit (candidates, rescored logits
// and sketch logits alike), and every counter returns to zero.
void CheckQ4KSketchRows(std::uint32_t kCols) {
  constexpr std::uint32_t kRows = 4133;
  const std::uint32_t kBlocks = kCols / 32;
  constexpr std::uint32_t kInputs = 8, kStride = kRows + 7;
  std::uint32_t state = 0x2545F491U;
  const auto next = [&] {
    state = state * 1664525U + 1013904223U;
    return state >> 8;
  };
  std::vector<std::uint8_t> q8(std::size_t{kRows} * kBlocks * 34);
  for (std::size_t b = 0; b < std::size_t{kRows} * kBlocks; ++b) {
    const auto d =
        static_cast<_Float16>(1.0e-4F * static_cast<float>(1 + next() % 100));
    std::memcpy(&q8[b * 34], &d, 2);
    for (int i = 0; i < 32; ++i)
      q8[b * 34 + 2 + i] = static_cast<std::uint8_t>(
          static_cast<std::int8_t>(static_cast<int>(next() % 255) - 127));
  }
  const std::size_t q4_bytes = std::size_t{kRows} * (kCols / 256) * 144;
  const std::size_t groups = std::size_t{kRows} * kBlocks;
  const auto words =
      static_cast<std::size_t>(qwen4exp_mmq_q4_K_sketch_counters());
  auto device_q8 = Allocate<std::uint8_t>(q8.size());
  auto device_q4 = Allocate<std::uint8_t>(q4_bytes);
  auto codes = Allocate<q::DraftSketchGroup>(groups);
  auto scales = Allocate<std::uint8_t>(groups);
  auto row_scales = Allocate<float>(kRows);
  auto counters = Allocate<std::uint32_t>(words);
  CheckHip(
      hipMemcpy(device_q8.get(), q8.data(), q8.size(), hipMemcpyHostToDevice),
      "sketch Q8_0 rows");
  CheckHip(hipMemset(counters.get(), 0, words * sizeof(std::uint32_t)),
           "sketch counters");
  q::QuantizeQ8_0ToQ4K(device_q8.get(), device_q4.get(), kRows, kCols, nullptr);
  q::SketchQ4K(device_q4.get(), codes.get(), scales.get(), row_scales.get(),
               kRows, kCols, nullptr);
  const std::size_t q8_row = qwen4exp_mmq_q8_1_bytes(1, kCols);
  std::vector<float> x(std::size_t{kInputs} * kCols);
  for (std::uint32_t t = 0; t < kInputs; ++t) {
    const int spike = static_cast<int>(next() % kRows);
    for (std::uint32_t i = 0; i < kCols; ++i) {
      float v =
          static_cast<float>(static_cast<int>(next() % 2001) - 1000) / 400.0F;
      if (t % 2 == 0)
        v += 0.05F *
             static_cast<float>(static_cast<std::int8_t>(
                 q8[(std::size_t{static_cast<std::uint32_t>(spike)} * kBlocks +
                     i / 32) *
                        34 +
                    2 + i % 32]));
      x[std::size_t{t} * kCols + i] = v;
    }
  }
  auto device_x = Allocate<float>(x.size());
  auto x_q8 = Allocate<std::uint8_t>(qwen4exp_mmq_q8_1_bytes(kInputs, kCols));
  CheckHip(hipMemcpy(device_x.get(), x.data(), x.size() * sizeof(float),
                     hipMemcpyHostToDevice),
           "sketch inputs");
  if (qwen4exp_mmq_quantize_q8_1(device_x.get(), x_q8.get(), kInputs, kCols,
                                 nullptr) != 0)
    throw std::runtime_error("sketch input quantization");
  constexpr float kMargin = 10.0F;
  auto single = Allocate<float>(kRows);
  std::vector<float> want(std::size_t{kInputs} * kRows);
  for (std::uint32_t t = 0; t < kInputs; ++t) {
    if (qwen4exp_mmq_q4_K_sketch_vec_preq(
            codes.get(), scales.get(), row_scales.get(), device_q4.get(),
            x_q8.get() + t * q8_row, single.get(), counters.get(), kRows, kCols,
            kMargin, nullptr) != 0)
      throw std::runtime_error("one-row sketch");
    CheckHip(hipMemcpy(want.data() + std::size_t{t} * kRows, single.get(),
                       kRows * sizeof(float), hipMemcpyDeviceToHost),
             "one-row sketch logits");
  }
  auto batch = Allocate<float>(std::size_t{kInputs} * kStride);
  std::vector<float> got(std::size_t{kInputs} * kStride);
  for (std::uint32_t n = 1; n <= kInputs; ++n) {
    if (qwen4exp_mmq_q4_K_sketch_rows_preq(
            codes.get(), scales.get(), row_scales.get(), device_q4.get(),
            x_q8.get(), batch.get(), counters.get(), kRows, static_cast<int>(n),
            kCols, kStride, kMargin, nullptr) != 0)
      throw std::runtime_error("batched sketch, " + std::to_string(n) +
                               " rows");
    CheckHip(hipMemcpy(got.data(), batch.get(),
                       std::size_t{n} * kStride * sizeof(float),
                       hipMemcpyDeviceToHost),
             "batched sketch logits");
    for (std::uint32_t t = 0; t < n; ++t)
      if (std::memcmp(got.data() + std::size_t{t} * kStride,
                      want.data() + std::size_t{t} * kRows,
                      kRows * sizeof(float)) != 0)
        throw std::runtime_error("batched sketch row " + std::to_string(t) +
                                 " of " + std::to_string(n) +
                                 " differs from its one-row launch");
    std::vector<std::uint32_t> left(words);
    CheckHip(hipMemcpy(left.data(), counters.get(),
                       words * sizeof(std::uint32_t), hipMemcpyDeviceToHost),
             "batched sketch counters");
    for (const auto w : left)
      if (w != 0)
        throw std::runtime_error("batched sketch counters not cleared");
  }
  // The head in two launches, as a prefix and an extension of its rows: the
  // second measures its margin from the largest logit of both, so its rows get
  // what one launch over the whole head gives them.
  constexpr std::uint32_t kSplit = 1801;
  constexpr std::uint32_t kKept = 0xA5;
  if (qwen4exp_mmq_q4_K_sketch_rows_preq(
          codes.get(), scales.get(), row_scales.get(), device_q4.get(),
          x_q8.get(), batch.get(), counters.get(), kSplit, kInputs, kCols,
          kStride, kMargin, nullptr, kKept) != 0)
    throw std::runtime_error("sketch prefix rows");
  for (std::uint32_t t = 0; t < kInputs; ++t) {
    float* out = batch.get() + std::size_t{t} * kStride;
    std::uint32_t* max_word = counters.get() + 2 + t;
    if ((kKept >> t & 1U) == 0) {
      max_word = nullptr;
      if (qwen4exp_mmq_q4_K_sketch_vec_preq(
              codes.get(), scales.get(), row_scales.get(), device_q4.get(),
              x_q8.get() + t * q8_row, out, counters.get(), kSplit, kCols,
              kMargin, nullptr, nullptr, true) != 0)
        throw std::runtime_error("sketch prefix row");
    }
    if (qwen4exp_mmq_q4_K_sketch_vec_preq(
            codes.get() + std::size_t{kSplit} * kBlocks,
            scales.get() + std::size_t{kSplit} * kBlocks,
            row_scales.get() + kSplit,
            device_q4.get() + std::size_t{kSplit} * (kCols / 256) * 144,
            x_q8.get() + t * q8_row, out + kSplit, counters.get(),
            kRows - kSplit, kCols, kMargin, nullptr, max_word) != 0)
      throw std::runtime_error("sketch extension rows");
  }
  CheckHip(hipMemcpy(got.data(), batch.get(), got.size() * sizeof(float),
                     hipMemcpyDeviceToHost),
           "split sketch logits");
  for (std::uint32_t t = 0; t < kInputs; ++t)
    if (std::memcmp(got.data() + std::size_t{t} * kStride + kSplit,
                    want.data() + std::size_t{t} * kRows + kSplit,
                    (kRows - kSplit) * sizeof(float)) != 0)
      throw std::runtime_error("sketch extension of row " + std::to_string(t) +
                               " differs from the whole head's");
  std::vector<std::uint32_t> left(words);
  CheckHip(hipMemcpy(left.data(), counters.get(), words * sizeof(std::uint32_t),
                     hipMemcpyDeviceToHost),
           "split sketch counters");
  if (std::ranges::any_of(left, [](auto w) { return w != 0; }))
    throw std::runtime_error("split sketch counters not cleared");
  std::cout << "Q4_K draft head sketch, K = " << kCols
            << ": 1..8-row launches equal one-row launches, split heads equal "
               "whole ones, counters cleared\n";
}

// The greedy draft head's sketch route: every row within the margin of the
// largest sketch logit gets the dense kernel's logit bit for bit, every other
// row its sketch logit, the counters return to zero, and the argmax matches.
void CheckQ4KSketch(std::uint32_t kCols) {
  // Not a multiple of either sketch kernel's rows per block.
  constexpr std::uint32_t kRows = 4133;
  const std::uint32_t kBlocks = kCols / 32;
  std::uint32_t state = 0x9E3779B9U;
  const auto next = [&] {
    state = state * 1664525U + 1013904223U;
    return state >> 8;
  };
  std::vector<std::uint8_t> q8(std::size_t{kRows} * kBlocks * 34);
  for (std::size_t b = 0; b < std::size_t{kRows} * kBlocks; ++b) {
    const auto d =
        static_cast<_Float16>(1.0e-4F * static_cast<float>(1 + next() % 100) *
                              (b % 53 == 3 ? 0.0F : 1.0F));
    std::memcpy(&q8[b * 34], &d, 2);
    for (int i = 0; i < 32; ++i)
      q8[b * 34 + 2 + i] = static_cast<std::uint8_t>(
          static_cast<std::int8_t>(static_cast<int>(next() % 255) - 127));
  }
  const std::size_t q4_bytes = std::size_t{kRows} * (kCols / 256) * 144;
  const std::size_t groups = std::size_t{kRows} * kBlocks;
  auto device_q8 = Allocate<std::uint8_t>(q8.size());
  auto device_q4 = Allocate<std::uint8_t>(q4_bytes);
  auto codes = Allocate<q::DraftSketchGroup>(groups);
  auto scales = Allocate<std::uint8_t>(groups);
  auto row_scales = Allocate<float>(kRows);
  auto counters = Allocate<std::uint32_t>(2);
  CheckHip(
      hipMemcpy(device_q8.get(), q8.data(), q8.size(), hipMemcpyHostToDevice),
      "sketch Q8_0 rows");
  CheckHip(hipMemset(counters.get(), 0, 2 * sizeof(std::uint32_t)),
           "sketch counters");
  q::QuantizeQ8_0ToQ4K(device_q8.get(), device_q4.get(), kRows, kCols, nullptr);
  q::SketchQ4K(device_q4.get(), codes.get(), scales.get(), row_scales.get(),
               kRows, kCols, nullptr);
  const std::size_t q8_row = qwen4exp_mmq_q8_1_bytes(1, kCols);
  auto device_x = Allocate<float>(kCols);
  auto x_q8 = Allocate<std::uint8_t>(q8_row);
  auto exact = Allocate<float>(kRows);
  auto approx = Allocate<float>(kRows);
  auto mixed = Allocate<float>(kRows);
  std::vector<float> x(kCols), e(kRows), a(kRows), m(kRows), again(kRows);
  constexpr float kMargin = 10.0F;
  std::size_t total_candidates = 0;
  double error = 0, norm = 0;
  for (int input = 0; input < 8; ++input) {
    // Inputs with one dominant direction give the head a clear argmax, as a
    // confident draft has; the others leave many close logits.
    const int spike = static_cast<int>(next() % kRows);
    for (std::uint32_t i = 0; i < kCols; ++i)
      x[i] =
          static_cast<float>(static_cast<int>(next() % 2001) - 1000) / 400.0F;
    if (input % 2 == 0) {
      for (std::uint32_t i = 0; i < kCols; ++i) {
        const std::size_t b =
            (std::size_t{static_cast<std::uint32_t>(spike)} * kBlocks +
             i / 32) *
                34 +
            2 + i % 32;
        x[i] += 0.05F * static_cast<float>(static_cast<std::int8_t>(q8[b]));
      }
    }
    CheckHip(hipMemcpy(device_x.get(), x.data(), kCols * sizeof(float),
                       hipMemcpyHostToDevice),
             "sketch input");
    if (qwen4exp_mmq_quantize_q8_1(device_x.get(), x_q8.get(), 1, kCols,
                                   nullptr) != 0 ||
        qwen4exp_mmq_q4_K_dense_vec_preq(device_q4.get(), x_q8.get(),
                                         exact.get(), kRows, 1, kCols,
                                         nullptr) != 0 ||
        qwen4exp_mmq_q4_K_sketch_vec_preq(
            codes.get(), scales.get(), row_scales.get(), device_q4.get(),
            x_q8.get(), approx.get(), counters.get(), kRows, kCols, -INFINITY,
            nullptr) != 0)
      throw std::runtime_error("sketch reference projections");
    for (int pass = 0; pass < 2; ++pass) {
      if (qwen4exp_mmq_q4_K_sketch_vec_preq(
              codes.get(), scales.get(), row_scales.get(), device_q4.get(),
              x_q8.get(), mixed.get(), counters.get(), kRows, kCols, kMargin,
              nullptr) != 0)
        throw std::runtime_error("sketch projection");
      CheckHip(hipMemcpy(pass == 0 ? m.data() : again.data(), mixed.get(),
                         kRows * sizeof(float), hipMemcpyDeviceToHost),
               "sketch logits");
    }
    std::uint32_t words[2];
    CheckHip(
        hipMemcpy(words, counters.get(), sizeof(words), hipMemcpyDeviceToHost),
        "sketch counters");
    if (words[0] != 0 || words[1] != 0)
      throw std::runtime_error("sketch counters not cleared");
    if (std::memcmp(m.data(), again.data(), kRows * sizeof(float)) != 0)
      throw std::runtime_error("sketch logits differ between passes");
    CheckHip(hipMemcpy(e.data(), exact.get(), kRows * sizeof(float),
                       hipMemcpyDeviceToHost),
             "exact logits");
    CheckHip(hipMemcpy(a.data(), approx.get(), kRows * sizeof(float),
                       hipMemcpyDeviceToHost),
             "approximate logits");
    const float top = *std::max_element(a.begin(), a.end());
    for (std::uint32_t r = 0; r < kRows; ++r) {
      const bool candidate = a[r] >= top - kMargin;
      total_candidates += candidate;
      const float want = candidate ? e[r] : a[r];
      if (std::memcmp(&m[r], &want, sizeof(float)) != 0)
        throw std::runtime_error("sketch row " + std::to_string(r) +
                                 (candidate ? " (candidate)" : "") + ": " +
                                 std::to_string(m[r]) + " vs " +
                                 std::to_string(want));
      error += double(a[r] - e[r]) * (a[r] - e[r]);
      norm += double(e[r]) * e[r];
    }
    // An unbounded margin rescores every row, 32 per wave.
    if (qwen4exp_mmq_q4_K_sketch_vec_preq(
            codes.get(), scales.get(), row_scales.get(), device_q4.get(),
            x_q8.get(), mixed.get(), counters.get(), kRows, kCols, INFINITY,
            nullptr) != 0)
      throw std::runtime_error("sketch projection, every row");
    CheckHip(hipMemcpy(again.data(), mixed.get(), kRows * sizeof(float),
                       hipMemcpyDeviceToHost),
             "rescored logits");
    if (std::memcmp(again.data(), e.data(), kRows * sizeof(float)) != 0)
      throw std::runtime_error("rescoring every row differs from the head");
    const auto first_max = [](const std::vector<float>& v) {
      return std::max_element(v.begin(), v.end()) - v.begin();
    };
    if (first_max(m) != first_max(e))
      throw std::runtime_error("sketch argmax differs from the exact head");
  }
  if (!(std::sqrt(error / norm) < 0.5))
    throw std::runtime_error("sketch logit error " +
                             std::to_string(std::sqrt(error / norm)));
  std::cout << "Q4_K draft head sketch: exact candidate rows, argmax and "
               "counters passed (relative error "
            << std::sqrt(error / norm) << ", " << total_candidates / 8.0
            << " candidates per input)\n";
}

int main() {
  try {
    CheckSelectedHiddenNorm();
    CheckQ4KDraftHead();
    CheckQ4KSketch(2048);
    CheckQ4KSketch(2560);
    CheckQ4KSketchRows(2048);
    CheckQ4KSketchRows(2560);
    CheckPenaltyArgmax(257);
    CheckPenaltyArgmax(248320);
    CheckArgmax(1);
    CheckArgmax(257);
    CheckArgmax(248320);
    CheckHip(gufo::hip::PrepareBatchedGPUArgmax(), "prepare MTP argmax");
    CheckArgmax(248320);
    for (const unsigned vocab :
         {1, 63, 64, 65, 255, 256, 257, 1024, 1025, 16385, 248320}) {
      CheckCandidates(vocab);
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
