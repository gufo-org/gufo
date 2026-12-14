#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_CONTINUATION_LAYOUT_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_CONTINUATION_LAYOUT_HPP_

#include <cstdint>
#include <gufo/ext/adapter.hpp>
#include <gufo/ext/types.hpp>
#include <span>
#include <vector>

#include "src/families/qwen/qwen4exp_model/config.hpp"
#include "src/families/qwen/qwen4exp_model/model_traits.hpp"
#include "src/families/qwen/qwen4exp_model/ngram.hpp"
#include "src/families/qwen/qwen4exp_model/rope_scaling.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"

namespace gufo::models::qwen4exp {

// State inventory shared by the adapter and its model-local capacity checks.
// IDs refer to this representation, never to an allocation or serving slot.
enum class ContinuationPart {
  kTokens,
  kLogits,
  kMetadata,
  kConvolution,
  kRecurrent,
  kPleHistory,
  kKey,
  kValue,
  kPooledKeys,
  kRawKeys,
  kDraftKey,
  kDraftValue,
  kDraftPooledKeys,
  kDraftRawKeys,
  kDraftResidual,
  kKeptHidden,
  /// The DFlash2 drafter's context window (Dflash2::WindowHeader and rows).
  kDraftWindow,
};

struct ContinuationComponent {
  cache::ComponentDescriptor descriptor;
  ContinuationPart part;
  std::uint32_t layer{0};
};

// Host metadata has an explicit fixed-size representation. It includes the
// model-owned length policy, PLE n-gram tail, hidden frontier and input
// identity. Vision layout is rebuilt from the matching request attachment on
// restoration.
inline constexpr std::size_t kContinuationMetadataBytes = 160;

// Backing classes are the cache's neutral contract (RFC step 6); the layout
// owns the arithmetic that fills them.
using ContinuationBackingClass = cache::BackingClass;

class ContinuationLayout {
public:
  /// `draft_window_bytes`: a DFlash2 session's cached drafter window
  /// (Dflash2::WindowBytes()), zero for none. `trunk_shards`: the ranks that
  /// split every trunk GDN and attention block's heads (TP); each keeps and
  /// caches its share, while the MTP block stays whole.
  ContinuationLayout(const Config&, bool mtp, std::uint32_t context,
                     std::uint32_t kept_rows,
                     std::size_t draft_window_bytes = 0,
                     std::uint32_t trunk_shards = 1);
  [[nodiscard]] std::span<const ContinuationComponent> Components() const {
    return components_;
  }
  [[nodiscard]] std::vector<cache::ComponentPosition> Positions(
      std::uint32_t target, std::uint32_t draft, std::uint32_t blocks,
      std::uint32_t draft_blocks) const;
  [[nodiscard]] std::size_t PrivateBytes() const noexcept;
  // Precommitted classes include allocator headroom. Preserve row capacity
  // for independent execution slots and budget checkpoint tails explicitly;
  // remaining capacity extends private-state retention.
  [[nodiscard]] std::vector<ContinuationBackingClass> BackingPlan(
      std::size_t ram_bytes, std::uint32_t concurrency) const;
  // Completed pools contribute indexer_head_dim * sizeof(f16) per block,
  // rather than per token. Returns the exact total at the supplied frontiers.
  [[nodiscard]] std::size_t RowBytes(std::uint32_t target, std::uint32_t draft,
                                     std::uint32_t blocks,
                                     std::uint32_t draft_blocks) const;
  [[nodiscard]] std::uint32_t RawCapacity() const noexcept {
    return raw_capacity_;
  }

private:
  std::uint32_t context_, ratio_, raw_capacity_;
  bool mtp_;
  std::vector<ContinuationComponent> components_;
};

}  // namespace gufo::models::qwen4exp
#endif
