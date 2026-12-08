#include "src/families/qwen/hip_common/attention_policy.hpp"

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

// The WMMA kernel is instantiated for a set of shapes, not one. Qwen3-Next
// prefill is 24/4/256; Qwen3-Reranker-4B is 32/8/128. The tiled `v_dot2` kernel
// stays locked to the Qwen3-Next geometry, so the two predicates must not agree
// about the reranker shape.
void TestWmmaAttentionShapeSet() {
  using gufo::hip::detail::AttentionSupportParams;
  using gufo::hip::detail::IsTiledAttentionSupported;
  using gufo::hip::detail::IsWmmaAttentionShape;
  using gufo::hip::detail::IsWmmaAttentionSupported;

  Check(IsWmmaAttentionShape(24, 4, 256),
        "Qwen3-Next prefill geometry is instantiated for WMMA");
  Check(IsWmmaAttentionShape(32, 8, 128),
        "Qwen3-Reranker geometry is instantiated for WMMA");
  Check(!IsWmmaAttentionShape(32, 8, 96),
        "a head dimension with no whole WMMA dimension tile is rejected");
  Check(!IsWmmaAttentionShape(30, 8, 128),
        "a query-head count that does not divide GQA is rejected");

  const AttentionSupportParams reranker{.batch_size = 900,
                                        .start_pos = 0,
                                        .max_context = 8192,
                                        .num_heads = 32,
                                        .num_kv_heads = 8,
                                        .head_dim = 128,
                                        .has_k_cache_f16 = true,
                                        .has_v_cache_f16 = true};
  Check(IsWmmaAttentionSupported(reranker),
        "the WMMA route accepts the reranker shape");

  auto params = reranker;
  params.batch_size = 8193;
  Check(!IsWmmaAttentionSupported(params),
        "the WMMA route rejects rows beyond the cache capacity");
  params = reranker;
  params.has_v_cache_f16 = false;
  Check(!IsWmmaAttentionSupported(params),
        "the WMMA route needs both FP16 caches");
  params = reranker;
  params.num_heads = 40;
  Check(!IsWmmaAttentionSupported(params),
        "the WMMA route rejects a shape it has no instantiation for");

  const AttentionSupportParams qwen3_next{.batch_size = 1024,
                                          .start_pos = 0,
                                          .max_context = 4096,
                                          .num_heads = 24,
                                          .num_kv_heads = 4,
                                          .head_dim = 256,
                                          .has_k_cache_f16 = true,
                                          .has_v_cache_f16 = true};
  Check(IsWmmaAttentionSupported(qwen3_next),
        "the WMMA route keeps the Qwen3-Next shape");
  Check(!IsTiledAttentionSupported(reranker),
        "the tiled v_dot2 kernel keeps its own geometry and does not claim the "
        "reranker shape");
}

// The WMMA tile's own constants, and the divisibility each table geometry has
// to satisfy for the kernel to instantiate: GQA splits across the heads a block
// owns, and the K/V staging fills the block exactly.
void TestWmmaInstantiationTable() {
  using gufo::hip::detail::kWmmaAttentionHeadsPerBlock;
  using gufo::hip::detail::kWmmaAttentionKeys;
  using gufo::hip::detail::kWmmaAttentionShapeCount;
  using gufo::hip::detail::kWmmaAttentionShapes;
  using gufo::hip::detail::WmmaShapeIsInstantiable;

  Check(kWmmaAttentionShapeCount ==
            sizeof(kWmmaAttentionShapes) / sizeof(kWmmaAttentionShapes[0]),
        "the shape count names the whole table the launcher dispatches over");
  Check(kWmmaAttentionHeadsPerBlock == 2 && kWmmaAttentionKeys == 16,
        "the tile is two query heads over sixteen keys");
  for (const auto& shape : kWmmaAttentionShapes) {
    Check(WmmaShapeIsInstantiable(shape),
          "every geometry on the shape table satisfies the kernel's tiling");
  }
  Check(!WmmaShapeIsInstantiable({32, 5, 128}),
        "a GQA ratio the block's heads cannot share is rejected");
  Check(!WmmaShapeIsInstantiable({32, 8, 96}),
        "a head dimension that leaves the K/V staging a partial wave is "
        "rejected");
  // gqa = 3 passes the divisibility, head-dim and staging clauses, so this is
  // the only case the "a block's two heads share one KV head" clause owns: an
  // odd GQA ratio cannot split across the two heads a block covers.
  Check(!WmmaShapeIsInstantiable({12, 4, 128}),
        "an odd GQA ratio is rejected even when every other clause passes");
  Check(!WmmaShapeIsInstantiable({0, 8, 128}),
        "an empty head count is rejected");
  Check(!WmmaShapeIsInstantiable({8, 0, 128}),
        "an empty KV head count is rejected");
}

// The per-query-row key window: causal order plus the first key row of the
// document a packed row belongs to.
void TestWmmaKeyWindow() {
  using gufo::hip::detail::WmmaKeyVisible;

  Check(WmmaKeyVisible(3, 5, 16, 0), "a causal key is visible");
  Check(WmmaKeyVisible(5, 5, 16, 0), "a query attends to itself");
  Check(!WmmaKeyVisible(6, 5, 16, 0), "a future key is hidden");
  Check(!WmmaKeyVisible(16, 20, 16, 0), "a key past the cache end is hidden");
  Check(!WmmaKeyVisible(1, 5, 16, 2),
        "a key before the row's document is hidden");
  Check(WmmaKeyVisible(2, 5, 16, 2),
        "a row attends to its document's first key");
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
  TestBackendSupportPredicates();
  TestWmmaAttentionShapeSet();
  TestWmmaInstantiationTable();
  TestWmmaKeyWindow();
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
