#include "src/families/qwen/qwen4exp_engine/continuation_layout.hpp"

#include <algorithm>
#include <map>
#include <stdexcept>

namespace gufo::models::qwen4exp {
namespace {
bool IsDraft(ContinuationPart part) {
  return part == ContinuationPart::kDraftKey ||
         part == ContinuationPart::kDraftValue ||
         part == ContinuationPart::kDraftPooledKeys ||
         part == ContinuationPart::kDraftRawKeys ||
         part == ContinuationPart::kDraftResidual;
}
bool IsPool(ContinuationPart part) {
  return part == ContinuationPart::kPooledKeys ||
         part == ContinuationPart::kDraftPooledKeys;
}
// One append-row chunk holds about 1 MiB. The disk catalog charges about 120
// bytes of RAM per chunk of every checkpoint, so chunk rows, not the rows
// themselves, decide what a checkpoint costs to keep indexed: with 256-row
// chunks a 200k-token checkpoint publishes ~23,000 of them and pays ~2.8 MB of
// the disk-metadata allowance, which then retires its deep rungs while the
// disk tier is still two thirds empty. A byte target rather than a fixed row
// count because this geometry's rows span 4 B to 1 KiB: it makes every chunk
// exactly 1 MiB, which is also cache::kDiskStagingPieceBytes, so a chunk is one
// staging piece and one read-ahead unit. DeepSeek V4.1 Flash uses 2048-row
// chunks for its 4-256 B rows for the same kind of reason
// (models/deepseek41flash/continuation_adapter.cpp:27).
constexpr std::size_t kChunkTargetBytes = std::size_t{1} << 20;

// Rows that carry the target chunk of data, at least one.
[[nodiscard]] cache::Rows ChunkRows(std::size_t row_bytes) noexcept {
  return row_bytes ? std::max<cache::Rows>(kChunkTargetBytes / row_bytes, 1)
                   : 0;
}
}  // namespace

ContinuationLayout::ContinuationLayout(const Config& c, bool mtp,
                                       std::uint32_t context,
                                       std::uint32_t kept_rows,
                                       std::size_t draft_window_bytes)
    : context_(context), ratio_(c.compress_ratio), mtp_(mtp) {
  if (!context || context > c.MaxContextLength() || !ratio_ ||
      !c.full_attention_interval || !c.num_layers || !c.AttentionKvDim() ||
      !c.indexer_head_dim || !c.indexer_top_k || !c.ssm_conv_kernel ||
      !c.ssm_head_dim || !c.ssm_num_v_heads || !c.HcDim() || !c.vocab_size ||
      (mtp && !kept_rows))
    throw std::invalid_argument("invalid qwen4exp continuation geometry");
  raw_capacity_ = std::min(context, std::max(c.indexer_top_k, ratio_ - 1));
  const auto add = [&](ContinuationPart part, std::size_t row,
                       std::size_t state, std::uint32_t layer = 0) {
    const auto id = static_cast<std::uint32_t>(components_.size() + 1);
    components_.push_back({{{id},
                            1,
                            row ? cache::ComponentKind::kAppendRows
                                : cache::ComponentKind::kPrivateState,
                            row,
                            row ? ChunkRows(row) : 0,
                            state},
                           part,
                           layer});
  };
  add(ContinuationPart::kTokens, sizeof(std::int32_t), 0);
  add(ContinuationPart::kLogits, 0, std::size_t{c.vocab_size} * sizeof(float));
  add(ContinuationPart::kMetadata, 0, kContinuationMetadataBytes);
  for (std::uint32_t layer = 0; layer < c.num_layers; ++layer) {
    if (c.IsLinearLayer(layer)) {
      add(ContinuationPart::kConvolution, 0,
          std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels() *
              sizeof(float),
          layer);
      add(ContinuationPart::kRecurrent, 0,
          std::size_t{c.ssm_num_v_heads} * c.ssm_head_dim * c.ssm_head_dim *
              sizeof(float),
          layer);
    } else {
      add(ContinuationPart::kKey, std::size_t{c.AttentionKvDim()} * 2, 0,
          layer);
      add(ContinuationPart::kValue, std::size_t{c.AttentionKvDim()} * 2, 0,
          layer);
      add(ContinuationPart::kPooledKeys, std::size_t{c.indexer_head_dim} * 2, 0,
          layer);
      add(ContinuationPart::kRawKeys, 0,
          std::size_t{raw_capacity_} * c.indexer_head_dim * sizeof(float),
          layer);
    }
  }
  if (c.ple_layer >= 0)
    add(ContinuationPart::kPleHistory, 0,
        std::size_t{c.PleConvHistory()} * c.HcDim() * sizeof(float));
  if (mtp) {
    add(ContinuationPart::kDraftKey, std::size_t{c.AttentionKvDim()} * 2, 0);
    add(ContinuationPart::kDraftValue, std::size_t{c.AttentionKvDim()} * 2, 0);
    add(ContinuationPart::kDraftPooledKeys, std::size_t{c.indexer_head_dim} * 2,
        0);
    add(ContinuationPart::kDraftRawKeys, 0,
        std::size_t{raw_capacity_} * c.indexer_head_dim * sizeof(float));
    add(ContinuationPart::kDraftResidual, 0,
        std::size_t{c.HcDim()} * sizeof(float));
    add(ContinuationPart::kKeptHidden, 0,
        std::size_t{kept_rows} * c.HcDim() * sizeof(float));
  }
  if (draft_window_bytes)
    add(ContinuationPart::kDraftWindow, 0, draft_window_bytes);
}

std::vector<cache::ComponentPosition> ContinuationLayout::Positions(
    std::uint32_t target, std::uint32_t draft, std::uint32_t blocks,
    std::uint32_t draft_blocks) const {
  if (target > context_ || draft > target || blocks > target / ratio_ ||
      draft_blocks > draft / ratio_ ||
      target - blocks * ratio_ > raw_capacity_ ||
      draft - draft_blocks * ratio_ > raw_capacity_ ||
      (!mtp_ && (draft || draft_blocks)))
    throw std::invalid_argument("invalid qwen4exp continuation frontier");
  std::vector<cache::ComponentPosition> positions;
  positions.reserve(components_.size());
  for (const auto& component : components_) {
    const bool draft_part = IsDraft(component.part);
    // Private state belongs to this target checkpoint, including the lagging
    // predictor's residual and raw ring. Its execution frontier is recorded
    // by the draft row components and private metadata.
    positions.push_back(
        {component.descriptor.id,
         component.descriptor.kind == cache::ComponentKind::kPrivateState
             ? target
         : IsPool(component.part) ? (draft_part ? draft_blocks : blocks)
                                  : (draft_part ? draft : target)});
  }
  return positions;
}

std::size_t ContinuationLayout::PrivateBytes() const noexcept {
  std::size_t bytes = 0;
  for (const auto& component : components_)
    bytes += component.descriptor.state_bytes;
  return bytes;
}
std::vector<ContinuationBackingClass> ContinuationLayout::BackingPlan(
    std::size_t ram, std::uint32_t concurrency) const {
  if (!concurrency || concurrency > 8)
    throw std::invalid_argument("invalid continuation backing concurrency");
  // Private frontiers, rows and tails share the same committed pages. Fixed
  // per-component classes can exhaust private backing while rows remain free.
  // Contiguous page groups retain one payload owner and charge all slack.
  constexpr std::size_t page = 65536, per_block = 1024, header = 4096;
  const auto budget = ram > (4ULL << 20) ? (ram - (4ULL << 20)) / 10 * 9 : 0;
  if (budget <= header)
    return {};
  const auto blocks = (budget - header) / (page + per_block);
  if (!blocks)
    return {};
  return {{page, blocks, header + blocks * per_block}};
}

std::size_t ContinuationLayout::RowBytes(std::uint32_t target,
                                         std::uint32_t draft,
                                         std::uint32_t blocks,
                                         std::uint32_t draft_blocks) const {
  const auto positions = Positions(target, draft, blocks, draft_blocks);
  std::size_t bytes = 0;
  for (std::size_t i = 0; i < components_.size(); ++i)
    bytes += components_[i].descriptor.row_bytes * positions[i].valid_rows;
  return bytes;
}
}  // namespace gufo::models::qwen4exp
