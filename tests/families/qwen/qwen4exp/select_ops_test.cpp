#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_model/config.hpp"
#include "src/families/qwen/qwen4exp_model/model_traits.hpp"
#include "src/families/qwen/qwen4exp_model/ngram.hpp"
#include "src/families/qwen/qwen4exp_model/rope_scaling.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"

namespace q = gufo::models::qwen4exp::rocm;
namespace {

// The model's indexer: 4 heads of 128, 4-token blocks, a 2048-token budget.
constexpr std::uint32_t kHeads = 4;
constexpr std::uint32_t kDim = 128;
constexpr std::uint32_t kRatio = 4;
constexpr std::uint32_t kBudget = 2048 / kRatio;

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
  }
}

std::uint32_t NextRandom(std::uint32_t* state) noexcept {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

std::vector<float> MakeValues(std::size_t count, std::uint32_t seed,
                              float scale) {
  std::vector<float> values(count);
  for (float& value : values) {
    value = scale *
            static_cast<float>(static_cast<int>(NextRandom(&seed) & 0xFFFFU) -
                               32768) /
            32768.0F;
  }
  return values;
}

template<typename T>
T* Upload(const std::vector<T>& host) {
  T* device = nullptr;
  CheckHip(hipMalloc(&device, host.size() * sizeof(T) + 4096), "hipMalloc");
  CheckHip(hipMemcpy(device, host.data(), host.size() * sizeof(T),
                     hipMemcpyHostToDevice),
           "upload");
  return device;
}

template<typename T>
std::vector<T> Download(const T* device, std::size_t count) {
  std::vector<T> host(count);
  CheckHip(
      hipMemcpy(host.data(), device, count * sizeof(T), hipMemcpyDeviceToHost),
      "download");
  return host;
}

enum class ScoreLayout { kTight, kAligned };
enum class TiedBlocks { kPrefix, kSuffix };

bool Run(std::uint32_t n_tokens, std::uint32_t start_pos, std::uint32_t seed,
         bool zero_queries = false, std::uint32_t tied_high_blocks = 0,
         bool sample_scores = false, ScoreLayout layout = ScoreLayout::kTight,
         TiedBlocks tied_blocks = TiedBlocks::kPrefix,
         bool narrow_error = false) {
  // Prompt passes (more than 8 rows) score on the matrix cores from one f16
  // query product, within about 5e-3 of the F32 sums, so their scores are held
  // to a looser F64 tolerance. Blocks near the top-k boundary are rescored
  // exactly, so every width selects the blocks SelectScoreKernel's F32 scores
  // select, and a split prompt keeps the whole-prompt mask.
  const bool wmma = n_tokens > 8;
  const std::uint32_t max_context = start_pos + n_tokens + 64;
  const std::uint32_t blocks_needed = (max_context + kRatio - 1) / kRatio;
  const std::uint32_t mask_words = (blocks_needed + 31) / 32;
  const std::uint32_t max_blocks =
      layout == ScoreLayout::kAligned ? mask_words * 32 : blocks_needed;
  const std::size_t q_count =
      static_cast<std::size_t>(n_tokens) * kHeads * kDim;
  // Zero queries make every score tie at zero: the budget must then fill
  // in index order.
  auto qv = zero_queries ? std::vector<float>(q_count, 0.0F)
                         : MakeValues(q_count, seed, 1.0F);
  auto blocks = MakeValues(static_cast<std::size_t>(max_blocks) * kDim,
                           seed ^ 0x9999U, 1.0F);
  if (tied_high_blocks != 0) {
    std::fill(qv.begin(), qv.end(), 0.0F);
    std::fill(blocks.begin(), blocks.end(), 0.0F);
    for (std::size_t i = 0; i < qv.size(); i += kDim)
      qv[i] = 1.0F;
    for (std::uint32_t b = 0; b < tied_high_blocks; ++b) {
      const auto row =
          tied_blocks == TiedBlocks::kPrefix ? b : max_blocks - 1 - b;
      blocks[static_cast<std::size_t>(row) * kDim] = 1.0F;
    }
  }
  // Few query dimensions, all exact in F16: the matrix cores' error bound is
  // then far below the width of a threshold histogram bin.
  if (narrow_error) {
    for (std::size_t i = 0; i < qv.size(); ++i)
      qv[i] = i % 32 == 0 ? __half2float(__float2half_rn(qv[i])) : 0.0F;
  }
  std::vector<__half> blocks_half(blocks.size());
  const auto half = [](float value) { return __float2half_rn(value); };
  std::transform(blocks.begin(), blocks.end(), blocks_half.begin(), half);
  float* d_q = Upload(qv);
  __half* d_blocks = Upload(blocks_half);
  std::uint32_t* d_pos = Upload(std::vector<std::uint32_t>{start_pos});
  std::uint32_t* d_mask = Upload(std::vector<std::uint32_t>(
      static_cast<std::size_t>(n_tokens) * mask_words, 0xA5A5A5A5U));
  float* d_scores = Upload(std::vector<float>(
      static_cast<std::size_t>(n_tokens) * max_blocks, -1.0F));
  q::SelectBlocks(d_q, d_blocks, d_mask, d_scores, n_tokens, d_pos, 0, kHeads,
                  kDim, kRatio, kBudget, mask_words, max_blocks, nullptr);
  CheckHip(hipDeviceSynchronize(), "selection");
  const auto mask =
      Download(d_mask, static_cast<std::size_t>(n_tokens) * mask_words);
  const auto scores =
      Download(d_scores, static_cast<std::size_t>(n_tokens) * max_blocks);
  const auto list_size = std::size_t{n_tokens} * kBudget;
  auto* lists = wmma ? nullptr : Upload(std::vector<unsigned>(list_size, ~0U));
  auto* counts = wmma ? nullptr : Upload(std::vector<unsigned>(n_tokens, ~0U));
  q::SelectBlocks(d_q, d_blocks, d_mask, d_scores, n_tokens, d_pos, 0, kHeads,
                  kDim, kRatio, kBudget, mask_words, max_blocks, nullptr, 0,
                  nullptr, nullptr, lists, counts);
  if (!wmma) {
    const auto ids = Download(lists, list_size);
    const auto lengths = Download(counts, n_tokens);
    for (unsigned t = 0; t < n_tokens; ++t) {
      const auto complete = (start_pos + t + 1) / kRatio;
      unsigned count = 0;
      for (unsigned b = 0; b < complete; ++b) {
        if ((mask[t * mask_words + b / 32] & (1U << (b % 32))) != 0) {
          if (count >= kBudget || ids[t * kBudget + count] != b)
            throw std::runtime_error("compacted block order differs from mask");
          ++count;
        }
      }
      if (count != lengths[t])
        throw std::runtime_error("compacted block count differs from mask");
    }
    CheckHip(hipFree(lists), "free lists");
    CheckHip(hipFree(counts), "free counts");
  }
  if (Download(d_mask, mask.size()) != mask) {
    throw std::runtime_error("selection replay changed the mask");
  }
  // Reusing bounded score scratch must retain absolute query positions and
  // causal masks, including a ragged chunk and a different padded stride.
  constexpr std::uint32_t chunk = 31;
  const auto compact_stride = ((start_pos + n_tokens) / kRatio + 31) / 32 * 32;
  float* d_chunk_scores = nullptr;
  CheckHip(hipMalloc(&d_chunk_scores, ((std::size_t{std::min(chunk, n_tokens)} *
                                        compact_stride) +
                                       q::kSelectScoreExtraFloats) *
                                          sizeof(float)),
           "chunk score allocation");
  for (std::uint32_t first = 0; first < n_tokens; first += chunk) {
    const auto count = std::min(chunk, n_tokens - first);
    q::SelectBlocks(d_q + std::size_t{first} * kHeads * kDim, d_blocks,
                    d_mask + std::size_t{first} * mask_words, d_chunk_scores,
                    count, d_pos, first, kHeads, kDim, kRatio, kBudget,
                    mask_words, compact_stride, nullptr,
                    (start_pos + first + count) / kRatio);
  }
  const auto chunked = Download(d_mask, mask.size());
  if (chunked != mask) {
    throw std::runtime_error("chunked selection changed the mask");
  }
  CheckHip(hipFree(d_chunk_scores), "free chunk scores");

  double worst_score = 0.0;
  std::size_t mismatches = 0;
  for (std::uint32_t t = 0; t < n_tokens; ++t) {
    const std::uint32_t complete = (start_pos + t + 1) / kRatio;
    const std::uint32_t* words =
        mask.data() + static_cast<std::size_t>(t) * mask_words;
    std::vector<bool> expect(max_blocks, false);
    if (complete <= kBudget) {
      // Below the budget every block is visible.
      for (std::uint32_t w = 0; w < mask_words; ++w) {
        mismatches += words[w] == 0xFFFFFFFFU ? 0 : 1;
      }
      continue;
    }
    // Reference scores in double; the GPU value must agree closely.
    std::vector<float> f32_scores(complete, 0.0F);
    for (std::uint32_t b = 0; b < complete; ++b) {
      // The large selection case checks every mask bit and samples score
      // arithmetic already covered exhaustively by the smaller cases.
      if (sample_scores && b % 1024 != 0 && b + 1 != complete)
        continue;
      double total = 0.0;
      float rounded_total = 0.0F;
      for (std::uint32_t h = 0; h < kHeads; ++h) {
        double dot = 0.0;
        std::array<float, 32> partial{};
        for (std::uint32_t i = 0; i < kDim; ++i) {
          const auto query =
              qv[(static_cast<std::size_t>(t) * kHeads + h) * kDim + i];
          const auto key =
              __half2float(blocks_half[static_cast<std::size_t>(b) * kDim + i]);
          dot += static_cast<double>(query) * key;
          partial[i % 32] = std::fma(query, key, partial[i % 32]);
        }
        total += std::max(dot, 0.0);
        for (unsigned delta = 16; delta; delta >>= 1)
          for (unsigned lane = 0; lane < delta; ++lane)
            partial[lane] += partial[lane + delta];
        rounded_total += std::max(partial[0], 0.0F);
      }
      f32_scores[b] = rounded_total;
      const float got = scores[static_cast<std::size_t>(t) * max_blocks + b];
      // A loose numerical tolerance cannot detect exchanges at the top-k
      // boundary. Keep the established F32 reduction as well as the FP64
      // formula check below when changing kernel layout.
      if (!wmma && got != rounded_total)
        throw std::runtime_error("selector changed the F32 reduction");
      const double err = std::abs(total - got) / std::max(1.0, total);
      worst_score = std::max(worst_score, err);
    }
    // Selection contract: the budget highest, blocks strictly above the
    // threshold first, ties by lowest index. Fully checked rows rank the F32
    // reference scores (every width must select what SelectScoreKernel's
    // would); sampled rows rank the GPU's own stored scores.
    const float* ranked =
        sample_scores ? scores.data() + static_cast<std::size_t>(t) * max_blocks
                      : f32_scores.data();
    std::vector<float> sorted(ranked, ranked + complete);
    std::sort(sorted.begin(), sorted.end(), std::greater<float>());
    const float threshold = sorted[kBudget - 1];
    std::uint32_t remaining = kBudget;
    for (std::uint32_t b = 0; b < complete; ++b) {
      if (ranked[b] > threshold) {
        expect[b] = true;
        --remaining;
      }
    }
    for (std::uint32_t b = 0; b < complete && remaining > 0; ++b) {
      if (ranked[b] == threshold) {
        expect[b] = true;
        --remaining;
      }
    }
    for (std::uint32_t b = 0; b < max_blocks; ++b) {
      const bool got = ((words[b / 32] >> (b % 32)) & 1U) != 0;
      mismatches += got == expect[b] ? 0 : 1;
    }
  }
  std::cout << "block selection n=" << n_tokens << " start=" << start_pos
            << ": worst score error " << worst_score << ", mask mismatches "
            << mismatches << '\n';
  (void)hipFree(d_q);
  (void)hipFree(d_blocks);
  (void)hipFree(d_pos);
  (void)hipFree(d_mask);
  (void)hipFree(d_scores);
  // F32 queries against the stored F16 keys, independently scored in F64.
  return worst_score < (wmma ? 5e-3 : 1e-5) && mismatches == 0;
}

void CheckQueryPrecisionBoundary() {
  constexpr unsigned blocks = kBudget + 1, words = (blocks + 31) / 32;
  std::vector<float> queries(kHeads * kDim, 0);
  queries[0] = 1.0F;
  queries[1] = 1.0001F;  // Both become 1.0 in F16.
  std::vector<__half> keys(blocks * kDim, __float2half(0));
  for (unsigned b = 0; b < kBudget - 1; ++b)
    keys[b * kDim] = __float2half(2);
  keys[(kBudget - 1) * kDim] = __float2half(1);
  keys[kBudget * kDim + 1] = __float2half(1);
  auto* dq = Upload(queries);
  auto* dk = Upload(keys);
  auto* dp = Upload(std::vector<unsigned>{blocks * kRatio - 1});
  auto* dm = Upload(std::vector<unsigned>(words, 0));
  auto* ds = Upload(std::vector<float>(blocks, 0));
  q::SelectBlocks(dq, dk, dm, ds, 1, dp, 0, kHeads, kDim, kRatio, kBudget,
                  words, blocks, nullptr);
  const auto mask = Download(dm, words);
  if ((mask[(kBudget - 1) / 32] & (1U << ((kBudget - 1) % 32))) != 0 ||
      (mask[kBudget / 32] & (1U << (kBudget % 32))) == 0)
    throw std::runtime_error("F16 narrowing changed the top-k boundary");
  for (void* p :
       {static_cast<void*>(dq), static_cast<void*>(dk), static_cast<void*>(dp),
        static_cast<void*>(dm), static_cast<void*>(ds)})
    CheckHip(hipFree(p), "free precision probe");
}

// The position is a device value while the host sizes the score and mask
// rows. A position past those rows must select as if its row ended there,
// without touching the memory that follows either row.
void CheckPositionPastRows() {
  constexpr unsigned max_blocks = kBudget + 32, words = max_blocks / 32;
  constexpr unsigned past = max_blocks + 96, guard = 256;
  // Negative floats rank above every score as the selector compares bits.
  constexpr float score_guard = -2.0F;
  constexpr std::uint32_t word_guard = 0x5A5A5A5AU;
  const auto queries = MakeValues(kHeads * kDim, 0x51E5E1ECU, 1.0F);
  const auto keys = MakeValues(std::size_t{past} * kDim, 0x0B10C5U, 1.0F);
  std::vector<__half> keys_half(keys.size());
  std::transform(keys.begin(), keys.end(), keys_half.begin(),
                 [](float value) { return __float2half_rn(value); });
  auto* dq = Upload(queries);
  auto* dk = Upload(keys_half);
  std::vector<float> reference_scores;
  std::vector<std::uint32_t> reference_mask;
  // The first launch fills its rows exactly and becomes the reference.
  for (const unsigned complete : {max_blocks, past}) {
    for (const unsigned live : {0U, complete}) {
      auto* dp = Upload(std::vector<unsigned>{complete * kRatio - 1});
      auto* ds = Upload(std::vector<float>(max_blocks + guard, score_guard));
      auto* dm = Upload(std::vector<std::uint32_t>(words + guard, word_guard));
      q::SelectBlocks(dq, dk, dm, ds, 1, dp, 0, kHeads, kDim, kRatio, kBudget,
                      words, max_blocks, nullptr, live);
      CheckHip(hipDeviceSynchronize(), "selection past the rows");
      auto scores = Download(ds, max_blocks + guard);
      auto mask = Download(dm, words + guard);
      if (std::any_of(scores.begin() + max_blocks, scores.end(),
                      [](float value) { return value != score_guard; }))
        throw std::runtime_error("selection wrote past its score row");
      if (std::any_of(mask.begin() + words, mask.end(),
                      [](std::uint32_t word) { return word != word_guard; }))
        throw std::runtime_error("selection wrote past its mask row");
      scores.resize(max_blocks);
      mask.resize(words);
      if (reference_mask.empty()) {
        reference_scores = scores;
        reference_mask = mask;
      } else if (scores != reference_scores || mask != reference_mask) {
        throw std::runtime_error(
            "a position past the rows changed the selection: complete=" +
            std::to_string(complete) + " live=" + std::to_string(live));
      }
      for (void* p : {static_cast<void*>(dp), static_cast<void*>(ds),
                      static_cast<void*>(dm)})
        CheckHip(hipFree(p), "free position probe");
    }
  }
  CheckHip(hipFree(dq), "free position queries");
  CheckHip(hipFree(dk), "free position keys");
  std::cout << "block selection past " << max_blocks
            << " score slots: rows and guards kept\n";
}

void CheckPooling(unsigned start, unsigned capacity, float factor = 1.0F) {
  constexpr unsigned tokens = 7;
  const unsigned first = start / kRatio;
  const unsigned blocks = (start + tokens) / kRatio + 3;
  constexpr unsigned rotary = 64;
  constexpr float theta = 1000000.0F, eps = 1e-6F;
  const auto yarn =
      factor == 1.0F
          ? gufo::models::qwen4exp::YarnRope{}
          : gufo::models::qwen4exp::MakeYarnRope(
                {.factor = factor, .original_context = 262144}, rotary, theta);
  const auto raw = MakeValues((start + tokens) * kDim, 0x31415926U, 1.0F);
  const auto gamma = MakeValues(kDim, 0x27182818U, 1.0F);
  const std::vector<__half> initial(blocks * kDim, __float2half(3.0F));
  // Keep only the newest raw rows. Store the next batch through the same
  // ring operation used by the executor, including a wrap within a block
  // of speculative tokens.
  std::vector<float> ring(capacity * kDim, -123.0F);
  for (unsigned t = start > capacity ? start - capacity : 0; t < start; ++t)
    std::copy_n(raw.data() + std::size_t{t} * kDim, kDim,
                ring.data() + std::size_t{t & (capacity - 1)} * kDim);
  auto* d_raw = Upload(ring);
  auto* d_input =
      Upload(std::vector<float>(raw.begin() + start * kDim, raw.end()));
  auto* d_gamma = Upload(gamma);
  auto* d_blocks = Upload(initial);
  auto* d_first = Upload(std::vector<unsigned>{first});
  auto* d_start = Upload(std::vector<unsigned>{start});
  const auto run = [&] {
    q::StoreRows(d_input, d_raw, tokens, kDim, d_start, capacity, nullptr);
    q::PoolIndexerBlocks(d_raw, d_gamma, d_blocks, d_first, d_start, tokens, 4,
                         kRatio, kDim, rotary, theta, eps, capacity, nullptr,
                         nullptr, yarn);
  };
  run();
  const auto actual = Download(d_blocks, initial.size());
  run();
  const auto replay = Download(d_blocks, initial.size());
  if (std::memcmp(actual.data(), replay.data(),
                  actual.size() * sizeof(__half)) != 0) {
    throw std::runtime_error("pooling replay changed the block keys");
  }
  double worst = 0.0;
  for (unsigned block = 0; block < blocks; ++block) {
    if (block < first || block >= (start + tokens) / kRatio) {
      for (unsigned i = 0; i < kDim; ++i) {
        if (__half2float(actual[block * kDim + i]) != 3.0F) {
          throw std::runtime_error("pooling wrote an incomplete or old block");
        }
      }
      continue;
    }
    std::vector<double> values(kDim);
    double squares = 0.0;
    for (unsigned i = 0; i < kDim; ++i) {
      for (unsigned r = 0; r < kRatio; ++r)
        values[i] += raw[(block * kRatio + r) * kDim + i] / double(kRatio);
      squares += values[i] * values[i];
    }
    const double scale = 1.0 / std::sqrt(squares / kDim + eps);
    for (unsigned i = 0; i < kDim; ++i)
      values[i] *= scale * gamma[i];
    const double mscale = factor == 1.0F ? 1.0 : 0.1 * std::log(factor) + 1.0;
    for (unsigned i = 0; i < rotary / 2; ++i) {
      double freq = std::pow(double(theta), -2.0 * i / rotary);
      if (factor != 1.0F) {
        const double ramp = std::clamp(
            (double(i) - yarn.low) / (double(yarn.high) - yarn.low), 0.0, 1.0);
        freq *= 1.0 - ramp + ramp / factor;
      }
      const double angle = block * kRatio * freq;
      const auto a = values[i], b = values[i + rotary / 2];
      values[i] = (a * std::cos(angle) - b * std::sin(angle)) * mscale;
      values[i + rotary / 2] =
          (a * std::sin(angle) + b * std::cos(angle)) * mscale;
    }
    for (unsigned i = 0; i < kDim; ++i) {
      const double value = __half2float(actual[block * kDim + i]);
      const double error =
          std::abs(value - values[i]) / std::max(1.0, std::abs(values[i]));
      if (!std::isfinite(value) || error > 1e-3) {
        throw std::runtime_error("pooled F16 key disagrees with FP64 formula");
      }
      worst = std::max(worst, error);
    }
  }
  for (void* pointer :
       {static_cast<void*>(d_raw), static_cast<void*>(d_input),
        static_cast<void*>(d_gamma), static_cast<void*>(d_blocks),
        static_cast<void*>(d_first), static_cast<void*>(d_start)})
    CheckHip(hipFree(pointer), "free pooling input");
  std::cout << "pooled F16 keys factor=" << factor << ": FP64 error " << worst
            << ", boundaries and replay exact\n";
}

// The decode pass's one-launch indexer must store the raw keys, queries and
// pooled block keys of the separate launches bit for bit: a session mixes both
// routes, so a reduction the compiler orders differently in one of them makes
// the same context score differently.
void CheckFusedIndexer(q::WeightType type, unsigned tokens, unsigned start,
                       float factor = 1.0F) {
  constexpr unsigned k = 2560, capacity = 64, rotary = 64, rounds = 8;
  // Rounding to F16 hides most one-ulp differences of a block key, so pool
  // every whole block the ring still holds, not only the one or two a pass
  // completes.
  constexpr unsigned backlog = 12, grid = backlog + 3;
  constexpr float theta = 1e7F, eps = 1e-6F;
  const auto yarn =
      factor == 1.0F
          ? gufo::models::qwen4exp::YarnRope{}
          : gufo::models::qwen4exp::MakeYarnRope(
                {.factor = factor, .original_context = 262144}, rotary, theta);
  const auto weights = [&](std::size_t count, std::uint32_t seed) -> void* {
    const auto values = MakeValues(count, seed, 0.05F);
    if (type == q::WeightType::kF32)
      return Upload(values);
    std::vector<std::uint16_t> narrow(count);
    for (std::size_t i = 0; i < count; ++i) {
      if (type == q::WeightType::kF16) {
        const __half half = __float2half_rn(values[i]);
        std::memcpy(&narrow[i], &half, sizeof(half));
      } else {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &values[i], sizeof(bits));
        narrow[i] = static_cast<std::uint16_t>(bits >> 16);
      }
    }
    return Upload(narrow);
  };
  const std::size_t q_count = std::size_t{tokens} * kHeads * kDim;
  const unsigned blocks = (start + tokens) / kRatio + 1;
  void* wk = weights(std::size_t{kDim} * k, 0x1357U);
  void* wq = weights(std::size_t{kHeads} * kDim * k, 0x2468U);
  auto* q_gamma = Upload(MakeValues(kDim, 0x27182818U, 1.0F));
  auto* k_gamma = Upload(MakeValues(kDim, 0x31415926U, 1.0F));
  auto* first = Upload(std::vector<unsigned>{start / kRatio - backlog});
  auto* pos = Upload(std::vector<unsigned>{start});
  auto* state = Upload(std::vector<std::uint8_t>(q::IndexerFusedStateBytes()));
  auto* ik = Upload(std::vector<float>(std::size_t{tokens} * kDim));
  auto* iq = Upload(std::vector<float>(q_count));
  for (unsigned round = 0; round < rounds; ++round) {
    const std::uint32_t seed = (round + 1) * 0x9E3779B9U + tokens;
    auto* x = Upload(MakeValues(std::size_t{tokens} * k, seed, 1.0F));
    const auto stored =
        MakeValues(std::size_t{capacity} * kDim, seed ^ 0x5555U, 1.0F);
    const std::vector<__half> empty(std::size_t{blocks} * kDim,
                                    __float2half(3.0F));
    auto* ring = Upload(stored);
    auto* pooled = Upload(empty);
    q::SmallGemm(wk, type, x, ik, tokens, kDim, k, nullptr);
    q::SmallGemm(wq, type, x, iq, tokens, kHeads * kDim, k, nullptr);
    q::StoreRows(ik, ring, tokens, kDim, pos, capacity, nullptr);
    q::RmsNormRows(iq, q_gamma, iq, tokens * kHeads, kDim, 1, eps, nullptr);
    q::Rope(iq, tokens, kHeads, kDim, rotary, pos, theta, nullptr, nullptr,
            yarn);
    q::PoolIndexerBlocks(ring, k_gamma, pooled, first, pos, tokens, grid,
                         kRatio, kDim, rotary, theta, eps, capacity, nullptr,
                         nullptr, yarn);
    const auto want_ring = Download(ring, stored.size());
    const auto want_query = Download(iq, q_count);
    const auto want_blocks = Download(pooled, empty.size());
    auto* fused_ring = Upload(stored);
    auto* fused_pooled = Upload(empty);
    CheckHip(hipMemset(iq, 0, q_count * sizeof(float)), "clear queries");
    if (!q::IndexerDecodeFused({.wk = wk,
                                .wq = wq,
                                .type = type,
                                .x = x,
                                .k = k,
                                .ik = ik,
                                .iq = iq,
                                .ring = fused_ring,
                                .q_gamma = q_gamma,
                                .k_gamma = k_gamma,
                                .blocks = fused_pooled,
                                .first_block = first,
                                .start_pos = pos,
                                .n_tokens = tokens,
                                .heads = kHeads,
                                .dim = kDim,
                                .ratio = kRatio,
                                .rotary_dim = rotary,
                                .theta = theta,
                                .eps = eps,
                                .capacity = capacity,
                                .pool_blocks = grid,
                                .rope = nullptr,
                                .yarn = yarn,
                                .state = state},
                               nullptr))
      throw std::runtime_error("fused indexer refused its production shape");
    const auto differing = [](const auto& want, const auto& got) {
      std::size_t count = 0;
      for (std::size_t i = 0; i < want.size(); ++i)
        count += std::memcmp(&want[i], &got[i], sizeof(want[i])) != 0 ? 1 : 0;
      return count;
    };
    const auto keys = differing(want_ring, Download(fused_ring, stored.size()));
    const auto queries = differing(want_query, Download(iq, q_count));
    const auto pools =
        differing(want_blocks, Download(fused_pooled, empty.size()));
    if (keys + queries + pools != 0)
      throw std::runtime_error(
          "fused indexer differs from the separate launches: tokens=" +
          std::to_string(tokens) + " start=" + std::to_string(start) +
          " raw keys=" + std::to_string(keys) + " queries=" +
          std::to_string(queries) + " block keys=" + std::to_string(pools));
    for (void* pointer :
         {static_cast<void*>(x), static_cast<void*>(ring),
          static_cast<void*>(pooled), static_cast<void*>(fused_ring),
          static_cast<void*>(fused_pooled)})
      CheckHip(hipFree(pointer), "free fused indexer round");
  }
  for (void* pointer : {wk, wq, static_cast<void*>(q_gamma),
                        static_cast<void*>(k_gamma), static_cast<void*>(first),
                        static_cast<void*>(pos), static_cast<void*>(state),
                        static_cast<void*>(ik), static_cast<void*>(iq)})
    CheckHip(hipFree(pointer), "free fused indexer input");
}

}  // namespace

// SelectBlocksDeep, with SelectBlocks finishing the rows it hands back, must
// give SelectBlocks' own mask bit for bit. `mode` 1: every query ties at zero
// (all rows handed back); 2: kBudget + 7 tied high blocks (a tie group that
// needs the lowest-index prefix); 3: a few rows with a doubled query (wider
// sweep bound); 0: random.
void CheckDeep(std::uint32_t n_tokens, std::uint32_t start_pos,
               std::uint32_t seed, int mode = 0) {
  const std::uint32_t max_context = start_pos + n_tokens + 64;
  const std::uint32_t max_blocks =
      ((max_context + kRatio - 1) / kRatio + 31) / 32 * 32;
  const std::uint32_t mask_words = max_blocks / 32;
  const std::size_t q_count =
      static_cast<std::size_t>(n_tokens) * kHeads * kDim;
  auto qv = mode == 1 ? std::vector<float>(q_count, 0.0F)
                      : MakeValues(q_count, seed, 1.0F);
  auto blocks = MakeValues(static_cast<std::size_t>(max_blocks) * kDim,
                           seed ^ 0x7777U, 1.0F);
  if (mode == 2) {
    // Every head scores 4 relu(k0): a dense low background, 500 blocks at 8
    // and 30 at 4, so the budget takes the lowest-index 12 of the 30 ties.
    std::fill(qv.begin(), qv.end(), 0.0F);
    for (std::size_t i = 0; i < qv.size(); i += kDim)
      qv[i] = 1.0F;
    for (std::size_t b = 0; b < max_blocks; ++b)
      blocks[b * kDim] /= 64.0F;
    std::uint32_t state = seed;
    for (std::uint32_t i = 0; i < 530; ++i) {
      const std::size_t b = NextRandom(&state) % (start_pos / kRatio);
      if (blocks[b * kDim] >= 1.0F) {
        --i;
        continue;
      }
      blocks[b * kDim] = i < 500 ? 2.0F : 1.0F;
    }
  }
  if (mode == 3) {
    for (std::size_t i = 0; i < q_count; i += 5 * kHeads * kDim)
      for (std::size_t j = 0; j < kHeads * kDim; ++j)
        qv[i + j] *= 2.0F;
  }
  std::vector<__half> blocks_half(blocks.size());
  std::transform(blocks.begin(), blocks.end(), blocks_half.begin(),
                 [](float value) { return __float2half_rn(value); });
  float* d_q = Upload(qv);
  __half* d_blocks = Upload(blocks_half);
  std::uint32_t* d_pos = Upload(std::vector<std::uint32_t>{start_pos});
  const std::size_t mask_count =
      static_cast<std::size_t>(n_tokens) * mask_words;
  std::uint32_t* d_want =
      Upload(std::vector<std::uint32_t>(mask_count, 0xA5A5A5A5U));
  std::uint32_t* d_got =
      Upload(std::vector<std::uint32_t>(mask_count, 0x5A5A5A5AU));
  float* d_scores = Upload(
      std::vector<float>(static_cast<std::size_t>(n_tokens) * max_blocks +
                             q::kSelectScoreExtraFloats,
                         -1.0F));
  const std::uint32_t live = (start_pos + n_tokens) / kRatio;
  q::SelectBlocks(d_q, d_blocks, d_want, d_scores, n_tokens, d_pos, 0, kHeads,
                  kDim, kRatio, kBudget, mask_words, max_blocks, nullptr, live);
  void* d_deep = nullptr;
  CheckHip(hipMalloc(&d_deep, q::SelectDeepScratchBytes(n_tokens)),
           "deep scratch");
  const auto deep = q::SelectDeepLayout(d_deep, n_tokens);
  q::SelectBlocksDeep(d_q, d_blocks, d_got, deep, n_tokens, d_pos, 0, kRatio,
                      kBudget, mask_words, max_blocks, live, nullptr);
  // The ordinary path finishes handed-back rows in score-scratch chunks.
  constexpr std::uint32_t chunk = 23;
  for (std::uint32_t first = 0; first < n_tokens; first += chunk) {
    const auto count = std::min(chunk, n_tokens - first);
    q::SelectBlocks(d_q + std::size_t{first} * kHeads * kDim, d_blocks,
                    d_got + std::size_t{first} * mask_words, d_scores, count,
                    d_pos, first, kHeads, kDim, kRatio, kBudget, mask_words,
                    max_blocks, nullptr, (start_pos + first + count) / kRatio,
                    deep.rows + first, deep.key_max);
  }
  CheckHip(hipDeviceSynchronize(), "deep selection");
  const auto want = Download(d_want, mask_count);
  const auto got = Download(d_got, mask_count);
  const auto rows = Download(deep.rows, n_tokens);
  std::size_t handed = 0, kept = 0;
  for (const auto& row : rows) {
    handed += row.handed != 0 ? 1 : 0;
    kept += row.handed == 0 ? row.count : 0;
  }
  std::size_t mismatches = 0;
  for (std::size_t i = 0; i < mask_count; ++i)
    mismatches += want[i] == got[i] ? 0 : 1;
  std::cout << "deep selection n=" << n_tokens << " start=" << start_pos
            << " mode=" << mode << ": " << handed << " rows handed back, "
            << (n_tokens > handed ? kept / (n_tokens - handed) : 0)
            << " kept blocks per row, mask mismatches " << mismatches << '\n';
  for (void* p :
       {static_cast<void*>(d_q), static_cast<void*>(d_blocks),
        static_cast<void*>(d_pos), static_cast<void*>(d_want),
        static_cast<void*>(d_got), static_cast<void*>(d_scores), d_deep})
    CheckHip(hipFree(p), "free deep selection");
  if (mismatches != 0)
    throw std::runtime_error("deep selection changed the mask");
  if (mode == 1 && handed != n_tokens)
    throw std::runtime_error("tied rows were not handed back");
  if (mode == 2 && handed != 0)
    throw std::runtime_error("the tie-group rows were handed back");
  if (mode == 0 && handed != 0 && start_pos >= 4 * q::kSelectDeepMinBlocks)
    throw std::runtime_error("random deep rows were handed back");
}

int main() {
  try {
    CheckQueryPrecisionBoundary();
    CheckPositionPastRows();
    CheckPooling(29, 64);
    CheckPooling(29, 16);     // batch wraps the raw-key ring
    CheckPooling(65533, 16);  // many wraps; absolute rotary position retained
    CheckPooling(65533, 16, 2.5F);
    for (unsigned tokens = 1; tokens <= 8; ++tokens) {
      CheckFusedIndexer(q::WeightType::kBF16, tokens, 65535);
      CheckFusedIndexer(q::WeightType::kBF16, tokens, 300003, 2.5F);
    }
    CheckFusedIndexer(q::WeightType::kF16, 3, 4094);
    CheckFusedIndexer(q::WeightType::kF32, 3, 4094);
    std::cout << "fused indexer matches the separate launches\n";
    bool ok = true;
    ok = Run(100, 20000, 0x1234ABCDU) && ok;  // deep, ragged group
    ok = Run(7, 131069, 0x2468ACE0U) && ok;
    ok = Run(257, 131069, 0xC0FFEE01U, false, 0, true, ScoreLayout::kAligned) &&
         ok;
    ok = Run(81, 260013, 0xC0FFEE02U, false, 0, true, ScoreLayout::kAligned) &&
         ok;
    ok = Run(129, 131069, 0, true, 0, true) && ok;  // deep, partial word
    ok = Run(1, 9001, 0x0BADF00DU) && ok;           // decode
    ok = Run(40, 2040, 0xDEADBEEFU) && ok;          // straddles the budget
    ok = Run(8, 2045, 0xC0FFEE03U) && ok;           // lists across the budget
    ok = Run(3, 6000, 0x5EED5EEDU, true) && ok;     // all scores tie at zero
    // A threshold tie group that fits exactly, then one that needs the
    // lowest-index prefix. Both must produce the same CPU-sorted mask.
    ok = Run(1, 9001, 0, false, kBudget) && ok;
    ok = Run(1, 9001, 0, false, kBudget + 7) && ok;
    // Prompt widths: the band overflows (every score ties at zero) or holds
    // the threshold tie group, and both must keep the exact mask.
    ok = Run(64, 6000, 0x5EED5EEDU, true) && ok;
    ok = Run(40, 9001, 0, false, kBudget + 7) && ok;
    // Unrepresentative samples put the threshold below or above the
    // histogram window. Both tails must retain the exact sorted result.
    ok = Run(1, 20000, 0, false, 256) && ok;
    ok = Run(1, 20000, 0, false, kBudget + 128, false, ScoreLayout::kAligned,
             TiedBlocks::kSuffix) &&
         ok;
    // Prompt rows whose threshold bin is wider than their score error: the
    // blocks of the bin must be ranked, not only those near its edge.
    ok = Run(64, 20000, 0xB19B1A5EU, false, 0, false, ScoreLayout::kAligned,
             TiedBlocks::kPrefix, true) &&
         ok;
    CheckDeep(100, 70000, 0x0DEE0001U);
    CheckDeep(97, 65480, 0x0DEE0002U);  // the shallow rows are handed back
    CheckDeep(64, 260013, 0x0DEE0003U, 3);
    CheckDeep(33, 200000, 0x0DEE0004U, 1);
    CheckDeep(40, 300000, 0x0DEE0005U, 2);
    CheckDeep(48, 1046000, 0x0DEE0006U);
    // 409,600-token capacity: 3,200 mask words per row (YaRN 1.5625).
    ok = Run(3, 409533, 0x40960000U, false, 0, true, ScoreLayout::kAligned) &&
         ok;
    return ok ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
