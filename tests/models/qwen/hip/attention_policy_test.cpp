#include "src/families/qwen/hip_common/attention_policy.hpp"

// A header's local qualifier macro belongs to the header. Includers that get it
// in scope can redefine, or be redefined by, anything compiled after them.
#ifdef GUFO_QWEN_HIP_HOST_DEVICE
#error "attention_policy.hpp leaks GUFO_QWEN_HIP_HOST_DEVICE to its includers"
#endif

#include <cmath>
#include <cstdint>
#include <iostream>
#include <string_view>
#include <vector>

namespace {

enum class Attempt {
  kTiled,
  kBaseline,
};

int failures{0};

void Check(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
  }
}

void TestDispatchThresholdAndFallbackOrder() {
  using gufo::hip::detail::DispatchPrefillAttention;
  for (const std::size_t length : {1023U, 1024U}) {
    for (const bool supported : {false, true}) {
      std::vector<Attempt> attempts;
      DispatchPrefillAttention(
          length,
          [&] {
            attempts.push_back(Attempt::kTiled);
            return supported;
          },
          [&] { attempts.push_back(Attempt::kBaseline); });
      const auto expected =
          length < 1024 ? std::vector{Attempt::kBaseline}
          : supported   ? std::vector{Attempt::kTiled}
                        : std::vector{Attempt::kTiled, Attempt::kBaseline};
      Check(attempts == expected, "threshold and unsupported-shape fallback");
    }
  }
}

void TestAttentionScaleFollowsHeadDim() {
  using gufo::hip::detail::AttentionScale;

  // The accelerated shape has head_dim 256, so the scale equals the 1/16
  // the tiled kernels carried. The value is derived, not written down.
  Check(AttentionScale(256) == 0.0625F, "head_dim 256 scales by 1/16");
  Check(AttentionScale(64) == 0.125F, "head_dim 64 scales by 1/8");
  Check(AttentionScale(16) == 0.25F, "head_dim 16 scales by 1/4");

  float previous{0.0F};
  for (const std::uint32_t head_dim : {16U, 32U, 64U, 128U, 256U, 512U}) {
    const float scale = AttentionScale(head_dim);
    const double reference = 1.0 / std::sqrt(static_cast<double>(head_dim));
    const double tolerance = reference * 1e-7;
    Check(std::abs(static_cast<double>(scale) - reference) <= tolerance,
          "scale matches 1/sqrt(head_dim)");
    Check(previous == 0.0F || scale < previous,
          "scale shrinks as head_dim grows");
    previous = scale;
  }
}

void TestBackendSupportPredicates() {
  using gufo::hip::detail::AttentionSupportParams;
  using gufo::hip::detail::IsTiledAttentionSupported;
  const AttentionSupportParams valid{.batch_size = 1024,
                                     .start_pos = 0,
                                     .max_context = 4096,
                                     .num_heads = 24,
                                     .num_kv_heads = 4,
                                     .head_dim = 256,
                                     .has_k_cache_f16 = true,
                                     .has_v_cache_f16 = true};
  Check(IsTiledAttentionSupported(valid),
        "supported native attention geometry");
  auto params = valid;
  params.start_pos = 3072;
  Check(IsTiledAttentionSupported(params),
        "cached prefix reaches exact capacity");
  params.start_pos = 3073;
  Check(!IsTiledAttentionSupported(params), "cached prefix exceeds capacity");
  params = valid;
  params.num_heads = 16;
  Check(!IsTiledAttentionSupported(params), "unsupported query-head count");
  params = valid;
  params.num_kv_heads = 8;
  Check(!IsTiledAttentionSupported(params), "unsupported KV-head count");
  params = valid;
  params.head_dim = 128;
  Check(!IsTiledAttentionSupported(params), "unsupported head dimension");
  params = valid;
  params.batch_size = 0;
  Check(!IsTiledAttentionSupported(params), "empty batch is rejected");
  params = valid;
  params.batch_size = 4096;
  Check(IsTiledAttentionSupported(params), "full capacity is accepted");
  params.batch_size = 4097;
  Check(!IsTiledAttentionSupported(params), "overflowing batch is rejected");
  params = valid;
  params.has_k_cache_f16 = false;
  Check(!IsTiledAttentionSupported(params), "missing K cache is rejected");
  params = valid;
  params.has_v_cache_f16 = false;
  Check(!IsTiledAttentionSupported(params), "missing V cache is rejected");
}

void TestDecodeSplitPolicy() {
  using gufo::hip::detail::DecodeAttentionScratchElements;
  using gufo::hip::detail::IsFusedQkNormSupported;
  using gufo::hip::detail::IsSplitKDecodeAttentionSupported;
  using gufo::hip::detail::SelectDecodeAttentionSplitCount;

  Check(SelectDecodeAttentionSplitCount(1) == 1,
        "the first decode token uses one online-softmax partition");
  Check(SelectDecodeAttentionSplitCount(127) == 1,
        "decode stays on one partition below 128 tokens");
  Check(SelectDecodeAttentionSplitCount(128) == 32,
        "128-token decode uses parallel attention partitions");
  Check(SelectDecodeAttentionSplitCount(2048) == 32,
        "2K decode uses parallel attention partitions");
  Check(SelectDecodeAttentionSplitCount(8192) == 32,
        "8K decode uses the measured split ceiling");
  Check(SelectDecodeAttentionSplitCount(16384) == 32,
        "16K decode uses the measured split ceiling");
  Check(SelectDecodeAttentionSplitCount(32768) == 32,
        "32K decode caps the partition count");

  Check(IsSplitKDecodeAttentionSupported(4096, 24, 4, 256),
        "Qwen3.8 long-context decode shape supports split-K");
  Check(IsSplitKDecodeAttentionSupported(2048, 24, 4, 256),
        "Qwen3.8 shallow-context decode shape supports split-K");
  Check(!IsSplitKDecodeAttentionSupported(127, 24, 4, 256),
        "very short decode does not use split-K");
  Check(!IsSplitKDecodeAttentionSupported(4096, 24, 0, 256),
        "split-K rejects zero KV heads");
  Check(!IsSplitKDecodeAttentionSupported(4096, 22, 4, 256),
        "split-K rejects non-divisible GQA heads");
  Check(!IsSplitKDecodeAttentionSupported(4096, 24, 4, 128),
        "split-K rejects unsupported head dimensions");
  Check(DecodeAttentionScratchElements(24, 256) ==
            static_cast<std::size_t>(24 * 32 * 258),
        "split-K scratch layout covers stats and partial values");
  Check(IsFusedQkNormSupported(256),
        "fused Q/K norm accepts its shared-memory capacity");
  Check(!IsFusedQkNormSupported(257),
        "fused Q/K norm rejects larger head dimensions");
}

}  // namespace

int main() {
  TestDispatchThresholdAndFallbackOrder();
  TestAttentionScaleFollowsHeadDim();
  TestBackendSupportPredicates();
  TestDecodeSplitPolicy();
  Check(gufo::hip::detail::BatchedAttentionScoresFitLds(16128),
        "last score row fits alongside the reduction scratch");
  Check(!gufo::hip::detail::BatchedAttentionScoresFitLds(16129),
        "score rows cannot consume the reduction scratch reserve");
  Check(!gufo::hip::detail::BatchedAttentionScoresFitLds(100000),
        "long prefill needs bounded-memory attention");
  if (failures != 0) {
    std::cerr << failures << " Qwen attention policy test(s) failed.\n";
    return 1;
  }
  std::cout << "Qwen attention policy tests passed.\n";
  return 0;
}
