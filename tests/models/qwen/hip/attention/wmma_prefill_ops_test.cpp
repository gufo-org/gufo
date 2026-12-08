// Oracle test for the masked WMMA prefill attention (opt-c177-attn-wmma).
//
// The WMMA kernel replaces the tiled `v_dot2_f32_f16` kernel over the same
// visible key range, with the same FP16 K/V cache, the same causal rule and the
// same gate epilogue. Both carry FP16 operands, so they agree to FP16 output
// precision rather than exactly; a CPU reference in tools/bench puts each of
// them at 2.1e-4 against double precision, so the two agreeing to the same
// order is the correct expectation here.
//
// Covered: a depth-0 chunk, a batch that is not a multiple of the 32-query
// block, a chunk at depth, a depth that is not a multiple of the 16-key tile,
// and the log-sum-exp output path.
//
// `opt-c178-attn-prefetch` reads tile i+1's K and V into a second register set
// while tile i computes, so the cases below also cover the loop lengths where
// that can come apart -- a visible range of exactly one key tile, where the
// prefetch never fires, and of exactly two, where it fires once and the tail
// guard has to suppress it. Every case additionally runs the kernel twice and
// requires the two outputs to be byte-identical, which is what would fail if a
// prefetched register were consumed for the wrong tile or read before it was
// written: stale register contents differ between dispatches, an arithmetic
// mistake would not.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <utility>
#include <vector>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "src/families/qwen/hip_common/attention_policy.hpp"
#include "src/families/qwen/kernels/ops.hpp"
#include "src/runtime/hip/hip_utils.hpp"
#include "tests/models/qwen/hip/support/device.hpp"

namespace {

constexpr std::uint32_t kNumHeads = 24;
constexpr std::uint32_t kNumKvHeads = 4;
constexpr std::uint32_t kHeadDim = 256;

class Rng {
public:
  explicit Rng(std::uint32_t seed) : state_(seed) {}
  float Uniform(float lo, float hi) {
    state_ = (state_ * 1664525U) + 1013904223U;
    const float u = static_cast<float>((state_ >> 8) & 0xFFFFU) / 65535.0F;
    return lo + (u * (hi - lo));
  }

private:
  std::uint32_t state_;
};

void Compare(const char* label, const std::vector<float>& got,
             const std::vector<float>& want, double tolerance) {
  double max_abs = 0.0;
  double magnitude = 0.0;
  std::size_t non_finite = 0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    if (!std::isfinite(got[i])) {
      ++non_finite;
      continue;
    }
    max_abs = std::fmax(max_abs, std::fabs(static_cast<double>(got[i]) -
                                           static_cast<double>(want[i])));
    magnitude = std::fmax(magnitude, std::fabs(static_cast<double>(want[i])));
  }
  const double rel = (magnitude > 0.0) ? (max_abs / magnitude) : max_abs;
  std::cout << "  " << label << ": max_abs=" << max_abs
            << " magnitude=" << magnitude << " rel=" << rel
            << " non_finite=" << non_finite << "\n";
  if (non_finite != 0 || rel > tolerance) {
    std::cerr << label
              << ": WMMA prefill attention disagrees with the tiled kernel\n";
    std::abort();
  }
}

void RunCase(std::uint32_t start_pos, std::size_t batch_size, bool want_lse,
             std::uint32_t key_begin = 0) {
  std::cout << "wmma prefill attention: start_pos=" << start_pos
            << " batch=" << batch_size << " lse=" << (want_lse ? "yes" : "no")
            << "\n";

  const auto kMaxContext = std::max<std::uint32_t>(
      1024, start_pos + static_cast<std::uint32_t>(batch_size) + 64);
  const std::size_t attention_size =
      static_cast<std::size_t>(kNumHeads) * kHeadDim;
  const std::size_t kv_size = static_cast<std::size_t>(kNumKvHeads) * kHeadDim;
  const std::size_t total_kv =
      static_cast<std::size_t>(kNumKvHeads) * kMaxContext * kHeadDim;
  const std::size_t q_elements = batch_size * attention_size;
  const std::size_t lse_elements = batch_size * kNumHeads;

  Rng rng(0xA11CEU ^ (start_pos * 131U) ^
          static_cast<std::uint32_t>(batch_size));
  std::vector<float> h_q(q_elements);
  std::vector<float> h_gate(q_elements);
  std::vector<float> h_k(batch_size * kv_size);
  std::vector<float> h_v(batch_size * kv_size);
  std::vector<float> h_cache(total_kv * 2);
  for (auto& x : h_q) {
    x = rng.Uniform(-1.0F, 1.0F);
  }
  for (auto& x : h_gate) {
    x = rng.Uniform(-2.0F, 2.0F);
  }
  for (auto& x : h_k) {
    x = rng.Uniform(-1.0F, 1.0F);
  }
  for (auto& x : h_v) {
    x = rng.Uniform(-1.0F, 1.0F);
  }
  for (auto& x : h_cache) {
    x = rng.Uniform(-1.0F, 1.0F);
  }

  float* d_q = nullptr;
  float* d_gate = nullptr;
  float* d_k = nullptr;
  float* d_v = nullptr;
  float* d_cache = nullptr;
  void* d_cache_f16 = nullptr;
  float* d_out_ref = nullptr;
  float* d_out_new = nullptr;
  float* d_lse_ref = nullptr;
  float* d_lse_new = nullptr;
  HIP_CHECK(hipMalloc(&d_q, q_elements * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_gate, q_elements * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_k, batch_size * kv_size * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_v, batch_size * kv_size * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_cache, total_kv * 2 * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_cache_f16, total_kv * 2 * sizeof(std::uint16_t)));
  HIP_CHECK(hipMalloc(&d_out_ref, q_elements * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_out_new, q_elements * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_lse_ref, lse_elements * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_lse_new, lse_elements * sizeof(float)));

  const auto upload = [](float* dst, const std::vector<float>& src) {
    HIP_CHECK(hipMemcpy(dst, src.data(), src.size() * sizeof(float),
                        hipMemcpyHostToDevice));
  };
  upload(d_q, h_q);
  upload(d_gate, h_gate);
  upload(d_k, h_k);
  upload(d_v, h_v);
  upload(d_cache, h_cache);
  HIP_CHECK(hipMemset(d_cache_f16, 0, total_kv * 2 * sizeof(std::uint16_t)));

  auto* v_cache = d_cache + total_kv;
  auto* cache_f16_v = static_cast<std::uint16_t*>(d_cache_f16) + total_kv;
  float* lse_ref = want_lse ? d_lse_ref : nullptr;
  float* lse_new = want_lse ? d_lse_new : nullptr;

  // Reference: the tiled kernel, which also packs the FP16 cache.
  HIP_CHECK(hipMemset(d_out_ref, 0, q_elements * sizeof(float)));
  if (!gufo::hip::LaunchBatchedAttentionTile(
          d_q, d_k, d_v, d_gate, d_cache, v_cache, d_cache_f16, cache_f16_v,
          d_out_ref, /*layer_idx=*/0, start_pos, batch_size, kMaxContext,
          kNumHeads, kNumKvHeads, kHeadDim, nullptr, lse_ref, key_begin,
          false)) {
    std::cerr << "tiled attention rejected the production shape\n";
    std::abort();
  }

  // Candidate: the WMMA kernel over the same range. The cache is already
  // packed, so suppress the write and prove it reads the same bytes.
  HIP_CHECK(hipMemset(d_out_new, 0, q_elements * sizeof(float)));
  if (!gufo::hip::LaunchQwenWmmaAttention(
          d_q, d_k, d_v, d_gate, d_cache, v_cache, d_cache_f16, cache_f16_v,
          d_out_new, /*layer_idx=*/0, start_pos, batch_size, kMaxContext,
          kNumHeads, kNumKvHeads, kHeadDim, nullptr, lse_new, key_begin,
          /*skip_kv_write=*/true)) {
    std::cerr << "WMMA attention rejected the production shape\n";
    std::abort();
  }
  HIP_CHECK(hipDeviceSynchronize());

  std::vector<float> ref(q_elements);
  std::vector<float> got(q_elements);
  HIP_CHECK(hipMemcpy(ref.data(), d_out_ref, q_elements * sizeof(float),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(got.data(), d_out_new, q_elements * sizeof(float),
                      hipMemcpyDeviceToHost));
  Compare("context", got, ref, 2e-3);

  // Independent FP64 attention over the original FP32 inputs, before the
  // kernel rounds Q/K/V and probabilities. Include the first and last query
  // of head zero so partial causal tiles cannot hide behind kernel agreement.
  std::vector<float> oracle, selected;
  for (const auto row : {std::size_t{0}, batch_size - 1}) {
    const auto end = start_pos + row + 1;
    std::vector<double> scores(end, -INFINITY);
    double maximum = -INFINITY;
    for (std::size_t key = key_begin; key < end; ++key) {
      double dot = 0;
      for (std::size_t dim = 0; dim < kHeadDim; ++dim) {
        const float value = key < start_pos
                                ? h_cache[key * kHeadDim + dim]
                                : h_k[(key - start_pos) * kv_size + dim];
        dot += double(h_q[row * attention_size + dim]) * value;
      }
      scores[key] = dot / std::sqrt(double(kHeadDim));
      maximum = std::max(maximum, scores[key]);
    }
    double sum = 0;
    for (std::size_t key = key_begin; key < end; ++key) {
      scores[key] = std::exp(scores[key] - maximum);
      sum += scores[key];
    }
    for (std::size_t dim = 0; dim < kHeadDim; ++dim) {
      double value = 0;
      for (std::size_t key = key_begin; key < end; ++key) {
        const float v = key < start_pos
                            ? h_cache[total_kv + key * kHeadDim + dim]
                            : h_v[(key - start_pos) * kv_size + dim];
        value += scores[key] * v;
      }
      value = sum > 0 ? value / sum : 0;
      if (!want_lse)
        value /= 1 + std::exp(-double(h_gate[row * attention_size + dim]));
      oracle.push_back(static_cast<float>(value));
      selected.push_back(got[row * attention_size + dim]);
    }
  }
  Compare("FP64 original-input oracle", selected, oracle, 2e-3);

  // Same launch again: the prefetch must not let a register from one tile reach
  // another, which would show up here as run-to-run drift.
  HIP_CHECK(hipMemset(d_out_new, 0, q_elements * sizeof(float)));
  if (!gufo::hip::LaunchQwenWmmaAttention(
          d_q, d_k, d_v, d_gate, d_cache, v_cache, d_cache_f16, cache_f16_v,
          d_out_new, /*layer_idx=*/0, start_pos, batch_size, kMaxContext,
          kNumHeads, kNumKvHeads, kHeadDim, nullptr, lse_new, key_begin,
          /*skip_kv_write=*/true)) {
    std::cerr << "WMMA attention rejected the production shape on replay\n";
    std::abort();
  }
  HIP_CHECK(hipDeviceSynchronize());
  std::vector<float> again(q_elements);
  HIP_CHECK(hipMemcpy(again.data(), d_out_new, q_elements * sizeof(float),
                      hipMemcpyDeviceToHost));
  if (std::memcmp(again.data(), got.data(), q_elements * sizeof(float)) != 0) {
    std::size_t differing = 0;
    for (std::size_t i = 0; i < q_elements; ++i) {
      differing += (again[i] != got[i]) ? 1 : 0;
    }
    std::cerr << "WMMA prefill attention is not deterministic: " << differing
              << " of " << q_elements << " elements differ between two runs\n";
    std::abort();
  }
  std::cout << "  replay: byte-identical over " << q_elements << " elements\n";

  if (!want_lse && batch_size > 1) {
    // Populate future KV once, then vary only the chunk boundaries. A masked
    // future value must have exactly the same effect as absent padding.
    for (const std::size_t budget : {std::size_t{31}, std::size_t{512}}) {
      for (std::size_t offset = 0; offset < batch_size; offset += budget) {
        const auto count = std::min(budget, batch_size - offset);
        if (!gufo::hip::LaunchQwenWmmaAttention(
                d_q + offset * attention_size, d_k, d_v,
                d_gate + offset * attention_size, d_cache, v_cache, d_cache_f16,
                cache_f16_v, d_out_new + offset * attention_size, 0,
                start_pos + offset, count, kMaxContext, kNumHeads, kNumKvHeads,
                kHeadDim, nullptr, nullptr, key_begin, true))
          std::abort();
      }
      HIP_CHECK(hipMemcpy(again.data(), d_out_new, q_elements * sizeof(float),
                          hipMemcpyDeviceToHost));
      if (std::memcmp(again.data(), got.data(), q_elements * sizeof(float)) !=
          0) {
        std::cerr << "WMMA attention changed across chunk boundaries: budget="
                  << budget << '\n';
        for (std::size_t i = 0; i < got.size(); ++i)
          if (again[i] != got[i]) {
            std::cerr << "first row=" << i / attention_size
                      << " dim=" << i % attention_size
                      << " got=" << std::hexfloat << again[i]
                      << " expected=" << got[i] << std::defaultfloat << '\n';
            break;
          }
        std::abort();
      }
    }
    std::cout << "  chunk boundaries: byte-identical\n";
  }

  if (start_pos >= 8192 || batch_size >= 1024) {
    const std::size_t length = start_pos + batch_size;
    const std::array<std::size_t, 2> words{
        length * kv_size / 2,
        ((length + 15u) & ~std::size_t{15}) * kv_size / 2};
    std::array<float*, 2> storage{};
    std::array<std::span<float>, 2> work{};
    for (std::size_t i = 0; i < storage.size(); ++i) {
      HIP_CHECK(hipMalloc(&storage[i], (words[i] + 32) * sizeof(float)));
      HIP_CHECK(hipMemset(storage[i], 0xA5, (words[i] + 32) * sizeof(float)));
      work[i] = {storage[i] + 16, words[i]};
    }
    std::vector<float> lse_expected(lse_elements);
    if (want_lse)
      HIP_CHECK(hipMemcpy(lse_expected.data(), d_lse_new,
                          lse_elements * sizeof(float), hipMemcpyDeviceToHost));
    for (const auto [key_heads, value_heads] :
         {std::pair{4u, 4u}, std::pair{3u, 4u}, std::pair{1u, 4u},
          std::pair{4u, 1u}, std::pair{2u, 3u}, std::pair{3u, 2u},
          std::pair{0u, 4u}, std::pair{4u, 0u}}) {
      for (std::size_t i = 0; i < storage.size(); ++i)
        HIP_CHECK(hipMemset(storage[i], 0xA5, (words[i] + 32) * sizeof(float)));
      const std::array<std::size_t, 2> sizes{
          key_heads ? words[0] / kNumKvHeads * key_heads
                    : words[0] / kNumKvHeads - 1,
          value_heads ? words[1] / kNumKvHeads * value_heads
                      : words[1] / kNumKvHeads - 1};
      const auto k_work = work[0].first(sizes[0]);
      const auto v_work = work[1].first(sizes[1]);
      if (!gufo::hip::LaunchQwenWmmaAttention(
              d_q, d_k, d_v, d_gate, d_cache, v_cache, d_cache_f16, cache_f16_v,
              d_out_new, 0, start_pos, batch_size, kMaxContext, kNumHeads,
              kNumKvHeads, kHeadDim, nullptr, lse_new, key_begin, true, k_work,
              v_work))
        std::abort();
      HIP_CHECK(hipDeviceSynchronize());
      HIP_CHECK(hipMemcpy(again.data(), d_out_new, q_elements * sizeof(float),
                          hipMemcpyDeviceToHost));
      if (std::memcmp(again.data(), got.data(), q_elements * sizeof(float)) !=
          0)
        std::abort();
      if (want_lse) {
        std::vector<float> actual(lse_elements);
        HIP_CHECK(hipMemcpy(actual.data(), d_lse_new,
                            lse_elements * sizeof(float),
                            hipMemcpyDeviceToHost));
        if (std::memcmp(actual.data(), lse_expected.data(),
                        lse_elements * sizeof(float)) != 0)
          std::abort();
      }
      // Final-layer prefill keeps only the tile containing its last token.
      // Check the same query positions with packed and canonical KV, ragged
      // depths/tails, LSE, and every bounded head-group workspace above.
      if (batch_size > 32) {
        const std::size_t first_query = (batch_size - 1) / 32 * 32;
        HIP_CHECK(hipMemset(d_out_new, 0xA5, q_elements * sizeof(float)));
        HIP_CHECK(hipMemset(d_lse_new, 0xA5, lse_elements * sizeof(float)));
        if (!gufo::hip::LaunchQwenWmmaAttention(
                d_q, d_k, d_v, d_gate, d_cache, v_cache, d_cache_f16,
                cache_f16_v, d_out_new, 0, start_pos, batch_size, kMaxContext,
                kNumHeads, kNumKvHeads, kHeadDim, nullptr, lse_new, key_begin,
                true, k_work, v_work, first_query))
          std::abort();
        HIP_CHECK(hipMemcpy(again.data(), d_out_new, q_elements * sizeof(float),
                            hipMemcpyDeviceToHost));
        const auto first = first_query * attention_size;
        if (std::memcmp(again.data() + first, got.data() + first,
                        (q_elements - first) * sizeof(float)) != 0)
          std::abort();
        const auto* bytes =
            reinterpret_cast<const unsigned char*>(again.data());
        if (!std::all_of(bytes, bytes + first * sizeof(float),
                         [](auto byte) { return byte == 0xA5; }))
          std::abort();
        if (want_lse) {
          std::vector<float> actual(lse_elements);
          HIP_CHECK(hipMemcpy(actual.data(), d_lse_new,
                              lse_elements * sizeof(float),
                              hipMemcpyDeviceToHost));
          for (std::size_t head = 0; head < kNumHeads; ++head) {
            const auto offset = head * batch_size + first_query;
            if (std::memcmp(actual.data() + offset,
                            lse_expected.data() + offset,
                            (batch_size - first_query) * sizeof(float)) != 0)
              std::abort();
            const auto* prefix = reinterpret_cast<const unsigned char*>(
                actual.data() + head * batch_size);
            if (!std::all_of(prefix, prefix + first_query * sizeof(float),
                             [](auto byte) { return byte == 0xA5; }))
              std::abort();
          }
        }
        // Keep the original complete output for the later oracle comparison.
        upload(d_out_new, got);
        if (want_lse)
          upload(d_lse_new, lse_expected);
      }
      for (std::size_t i = 0; i < storage.size(); ++i) {
        float* data = storage[i];
        std::array<std::uint8_t, 64> first{};
        HIP_CHECK(hipMemcpy(first.data(), data + 16, first.size(),
                            hipMemcpyDeviceToHost));
        const bool untouched = std::all_of(
            first.begin(), first.end(), [](auto byte) { return byte == 0xA5; });
        if (untouched ==
            (key_heads != 0 && value_heads != 0 && batch_size >= 1024 &&
             key_begin < length && key_begin % 16 == 0))
          std::abort();
        for (std::size_t off : {std::size_t{0}, sizes[i] + 16}) {
          std::array<std::uint8_t, 64> guard{};
          HIP_CHECK(hipMemcpy(guard.data(), data + off, guard.size(),
                              hipMemcpyDeviceToHost));
          if (!std::all_of(guard.begin(), guard.end(),
                           [](auto byte) { return byte == 0xA5; }))
            std::abort();
        }
      }
    }
    for (float* data : storage)
      HIP_CHECK(hipFree(data));
    std::cout << "  contiguous heads: exact output/LSE, bounded scratch and "
                 "fallback\n";
  }

  if (want_lse) {
    std::vector<float> lref(lse_elements);
    std::vector<float> lgot(lse_elements);
    HIP_CHECK(hipMemcpy(lref.data(), d_lse_ref, lse_elements * sizeof(float),
                        hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(lgot.data(), d_lse_new, lse_elements * sizeof(float),
                        hipMemcpyDeviceToHost));
    Compare("log-sum-exp", lgot, lref, 2e-3);
  }

  for (float* p : {d_q, d_gate, d_k, d_v, d_cache, d_out_ref, d_out_new,
                   d_lse_ref, d_lse_new}) {
    HIP_CHECK(hipFree(p));
  }
  HIP_CHECK(hipFree(d_cache_f16));
}

// The reranker geometry -- 32 query heads, 8 KV heads, 128 dimensions -- scored
// as one document-packed batch: every row's window starts at the row its own
// document starts at, so documents sharing a forward cannot see each other's
// keys. The oracle is the scalar packed kernel the rerank forward falls back to
// when the WMMA launcher returns false, reading the same FP16 cache through the
// same stride, so this is the parity contract the serving path depends on.
//
// Q is drawn wide (plus or minus 3 across 128 dimensions) so the softmax is
// peaked. The scale a 256-wide head wants (1/16) against the 1/sqrt(128) these
// heads need compresses the logits by 0.707, which moves a peaked mixture far
// outside the tolerance below -- where a flat softmax would hide it entirely.
void RunPackedCase(const char* label,
                   const std::vector<std::uint32_t>& documents) {
  constexpr std::uint32_t kHeads = 32;
  constexpr std::uint32_t kKvHeads = 8;
  constexpr std::uint32_t kDim = 128;
  constexpr std::uint32_t kLayer = 0;

  std::vector<std::uint32_t> row_begin;
  std::size_t max_window = 0;
  for (const std::uint32_t length : documents) {
    for (std::uint32_t row = 0; row < length; ++row) {
      row_begin.push_back(static_cast<std::uint32_t>(row_begin.size()));
    }
    max_window = std::max(max_window, static_cast<std::size_t>(length));
  }
  const std::size_t batch = row_begin.size();
  const std::uint32_t max_context = static_cast<std::uint32_t>(batch + 64);
  const std::size_t kv_width = static_cast<std::size_t>(kKvHeads) * kDim;
  const std::size_t kv_elements =
      static_cast<std::size_t>(max_context) * kv_width;
  const std::size_t q_elements = batch * kHeads * kDim;

  std::cout << "wmma packed attention (32/8/128): " << label
            << " docs=" << documents.size() << " rows=" << batch << "\n";

  Rng rng(0x9E3779B9U ^ static_cast<std::uint32_t>(batch));
  std::vector<float> h_q(q_elements);
  std::vector<float> h_k(kv_elements);
  std::vector<float> h_v(kv_elements);
  for (float& value : h_q)
    value = rng.Uniform(-3.0F, 3.0F);
  for (float& value : h_k)
    value = rng.Uniform(-1.0F, 1.0F);
  for (float& value : h_v)
    value = rng.Uniform(-1.0F, 1.0F);
  // The FP16 KV cache the reranker's fused QK-norm/RoPE kernel would have
  // written, laid out (layer * max_context + key) * kv_width + head * head_dim.
  std::vector<__half> h_cache(2 * kv_elements);
  for (std::size_t i = 0; i < kv_elements; ++i) {
    h_cache[i] = __float2half_rn(h_k[i]);
    h_cache[kv_elements + i] = __float2half_rn(h_v[i]);
  }

  float* d_q = nullptr;
  float* d_k = nullptr;
  float* d_v = nullptr;
  __half* d_cache = nullptr;
  float* d_reference = nullptr;
  float* d_got = nullptr;
  std::uint32_t* d_row_begin = nullptr;
  HIP_CHECK(hipMalloc(&d_q, q_elements * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_k, kv_elements * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_v, kv_elements * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_cache, 2 * kv_elements * sizeof(__half)));
  HIP_CHECK(hipMalloc(&d_reference, q_elements * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_got, q_elements * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_row_begin, batch * sizeof(std::uint32_t)));
  HIP_CHECK(hipMemcpy(d_q, h_q.data(), q_elements * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_k, h_k.data(), kv_elements * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_v, h_v.data(), kv_elements * sizeof(float),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_cache, h_cache.data(), 2 * kv_elements * sizeof(__half),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_row_begin, row_begin.data(),
                      batch * sizeof(std::uint32_t), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemset(d_reference, 0, q_elements * sizeof(float)));
  HIP_CHECK(hipMemset(d_got, 0, q_elements * sizeof(float)));
  __half* d_cache_v = d_cache + kv_elements;

  const std::uint64_t launches_before = gufo::hip::WmmaAttentionLaunchCount();
  if (!gufo::hip::LaunchQwenWmmaAttention(
          d_q, d_k, d_v, nullptr, nullptr, nullptr, d_cache, d_cache_v, d_got,
          kLayer, 0, batch, max_context, kHeads, kKvHeads, kDim, nullptr,
          nullptr, 0, /*skip_kv_write=*/true, {}, {}, 0, d_row_begin)) {
    std::cerr << "WMMA attention rejected the reranker shape\n";
    std::abort();
  }
  const std::uint64_t launches =
      gufo::hip::WmmaAttentionLaunchCount() - launches_before;
  gufo::hip::LaunchBatchedAttention(
      d_q, d_k, d_v, nullptr, nullptr, nullptr, d_cache, d_cache_v, d_reference,
      kLayer, 0, batch, max_context, kHeads, kKvHeads, kDim, nullptr,
      /*skip_kv_write=*/true, nullptr, d_row_begin, max_window);
  HIP_CHECK(hipDeviceSynchronize());

  std::vector<float> reference(q_elements);
  std::vector<float> got(q_elements);
  HIP_CHECK(hipMemcpy(reference.data(), d_reference, q_elements * sizeof(float),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(got.data(), d_got, q_elements * sizeof(float),
                      hipMemcpyDeviceToHost));
  if (launches != 1) {
    std::cerr << "packed case launched " << launches
              << " WMMA kernels, expected exactly 1\n";
    std::abort();
  }
  // A zeroed output is the silent-empty-kernel signature: the launch returned
  // clean, the body never ran, and every row reads as an all-masked softmax.
  double written = 0.0;
  for (const float value : got) {
    written = std::max(written, std::fabs(static_cast<double>(value)));
  }
  if (written == 0.0) {
    std::cerr << "WMMA kernel wrote nothing -- compiled-out body\n";
    std::abort();
  }
  Compare("packed context", got, reference, 2e-3);

  for (float* p : {d_q, d_k, d_v, d_reference, d_got}) {
    HIP_CHECK(hipFree(p));
  }
  HIP_CHECK(hipFree(d_cache));
  HIP_CHECK(hipFree(d_row_begin));
}

}  // namespace

#endif  // defined(ENGINE_ENABLE_HIP)

int main() {
#if defined(ENGINE_ENABLE_HIP)
  const int device_status =
      gufo::test::GateHipDevice(gufo::test::HipDeviceRequirement::kOptional,
                                "Qwen WMMA prefill attention ops test");
  if (device_status != gufo::test::kHipTestSuccess) {
    return device_status;
  }

  RunCase(0, 256, false);
  // Not a multiple of the 32-query block, so the last block is partly out of
  // range.
  RunCase(0, 100, false);
  // Exactly one key tile visible, so the prefetch never fires.
  RunCase(0, 16, false);
  // Exactly two, so it fires once and then has to be suppressed.
  RunCase(0, 32, false);
  // Large shallow chunks use packed heads too, including a ragged final tile.
  RunCase(0, 1025, false);
  RunCase(0, 2048, true);
  // At depth: the whole visible range, prefix and diagonal, in one pass.
  RunCase(1024, 512, false);
  // A depth that is not a multiple of the 16-key tile.
  RunCase(1500, 128, false);
  // The log-sum-exp path, which also suppresses the gate.
  RunCase(1024, 256, true);
  RunCase(8192, 100, false);
  RunCase(8192, 1023, false);
  RunCase(8192, 1024, false);
  RunCase(32781, 1025, true);
  RunCase(8192, 1024, true, 16);
  RunCase(8192, 1024, true, 17);
  RunCase(8192, 1024, false, 9216);

  // The reranker geometry, packed. Each case is WMMA against the scalar packed
  // kernel over the same FP16 cache and the same per-document windows.
  RunPackedCase("one document", {100});
  RunPackedCase("ragged neighbours", {37, 90, 12});
  RunPackedCase("tile-aligned neighbours", {16, 16});
  RunPackedCase("one-token documents", {1, 1, 1});
  RunPackedCase("a document across key tiles", {500});
  RunPackedCase("long first document", {400, 5, 33});

  std::cout << "Qwen WMMA prefill attention ops test passed on gfx1151.\n";
  return 0;
#else
  std::cout << "HIP disabled, skipping Qwen WMMA prefill attention ops test.\n";
  return 77;
#endif
}
