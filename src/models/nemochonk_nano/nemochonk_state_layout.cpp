#include "src/models/nemochonk_nano/nemochonk_state_layout.hpp"

#include <hip/hip_runtime.h>

#include <gufo/ext/experimental/device_error.hpp>
#include <gufo/ext/snapshot_copy.hpp>
#include <gufo/ext/transfer_pool.hpp>
#include <stdexcept>
#include <string>

#include "src/models/nemochonk_nano/nemochonk_engine.hpp"

namespace gufo::models::nemochonk {

StateLayout::StateLayout(const Config& config, bool mtp) : mtp_(mtp) {
  const auto add = [&](Part part, cache::ComponentKind kind, std::size_t row,
                       std::size_t state, std::uint32_t block,
                       std::uint32_t mqa) {
    cache::ComponentDescriptor d;
    d.id = {static_cast<std::uint32_t>(components_.size() + 1)};
    d.layout_version = kStateLayoutVersion;
    d.kind = kind;
    d.row_bytes = row;
    d.rows_per_chunk = row ? kRowsPerChunk : 0;
    d.state_bytes = state;
    components_.push_back({d, part, block, mqa});
  };
  using K = cache::ComponentKind;
  add(Part::kMeta, K::kPrivateState, 0, kMetaBytes, 0, 0);
  add(Part::kLogits, K::kPrivateState, 0, kLogitsBytes, 0, 0);
  for (std::uint32_t b = 0; b < config.blocks.size(); ++b) {
    if (config.blocks[b].mixer == Mixer::kGdp) {
      add(Part::kGdpState, K::kPrivateState, 0, kGdpStateBytes, b, 0);
      add(Part::kGdpConv, K::kPrivateState, 0, kGdpConvBytes, b, 0);
      ++gdp_blocks_;
    } else {
      add(Part::kKey, K::kAppendRows, kKvRowBytes, 0, b, mqa_blocks_);
      add(Part::kValue, K::kAppendRows, kKvRowBytes, 0, b, mqa_blocks_);
      add(Part::kIndexKey, K::kAppendRows, kIdxRowBytes, 0, b, mqa_blocks_);
      ++mqa_blocks_;
    }
  }
  if (mtp) {
    add(Part::kMtpKey, K::kAppendRows, kKvRowBytes, 0, 0, 0);
    add(Part::kMtpValue, K::kAppendRows, kKvRowBytes, 0, 0, 0);
    add(Part::kMtpIndexKey, K::kAppendRows, kIdxRowBytes, 0, 0, 0);
    add(Part::kMtpHidden, K::kPrivateState, 0, kHiddenBytes, 0, 0);
  }
}

const StateComponent& StateLayout::Component(cache::ComponentId id) const {
  if (id.value == 0 || id.value > components_.size())
    throw std::invalid_argument("invalid NemoChonk component id");
  return components_[id.value - 1];
}

std::vector<cache::ComponentPosition> StateLayout::Positions(
    std::size_t position) const {
  std::vector<cache::ComponentPosition> p;
  p.reserve(components_.size());
  for (const auto& c : components_) {
    const bool mtp_rows = c.part == Part::kMtpKey ||
                          c.part == Part::kMtpValue ||
                          c.part == Part::kMtpIndexKey;
    p.push_back(
        {c.descriptor.id, mtp_rows && position > 0 ? position - 1 : position});
  }
  return p;
}

std::pair<cache::Rows, cache::Rows> StateLayout::RestoreRange(
    const cache::ComponentDescriptor& d, cache::Rows position) {
  if (d.kind == cache::ComponentKind::kPrivateState)
    return {0, d.state_bytes};
  return {cache::FirstChunkRow(d, position), position};
}

std::vector<cache::BackingClass> StateLayout::BackingPlan(
    std::size_t ram) const {
  // Rows, private frontiers and tails share the same committed pages, as in
  // the in-tree continuation layouts: one class of 64 KiB pages, 90% of the
  // RAM budget.
  constexpr std::size_t page = 65536, per_block = 1024, header = 4096;
  const auto budget = ram > (4ULL << 20) ? (ram - (4ULL << 20)) / 10 * 9 : 0;
  if (budget <= header)
    return {};
  const auto blocks = (budget - header) / (page + per_block);
  if (!blocks)
    return {};
  return {{page, blocks, header + blocks * per_block}};
}

std::size_t StateLayout::PrivateBytes() const {
  std::size_t b = 0;
  for (const auto& c : components_)
    b += c.descriptor.state_bytes;
  return b;
}

std::size_t StateLayout::RowBytesPerToken() const {
  std::size_t b = 0;
  for (const auto& c : components_)
    b += c.descriptor.row_bytes;
  return b;
}

// ---------------------------------------------------------------------------
// SessionStateAccess: the one place that knows the Session buffer layout.
namespace {

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    // Clear it: the next launch check on this thread would report it.
    (void)hipGetLastError();
    throw hip::DeviceError(std::string("nemochonk state copy: ") + what + ": " +
                               hipGetErrorString(e),
                           hip::IsDeviceLoss(e));
  }
}
// Copies on the null stream are waited for (after a failed submission too:
// callers reuse the buffers once a copy returns). With a transfer lease they
// settle with its completion, which the cache waits for.
void Settle(hipError_t submitted, hip::TransferStream* transfer,
            const char* what) {
  if (transfer != nullptr) {
    Check(submitted, what);
    return;
  }
  const hipError_t settled = hipStreamSynchronize(nullptr);
  Check(submitted != hipSuccess ? submitted : settled, what);
}
hipError_t CopyOut(std::byte* dst, const void* src, std::size_t n,
                   hip::TransferStream* transfer) {
  return hip::CopySnapshotToHost(
      dst, src, n, transfer != nullptr ? transfer->Native() : nullptr);
}
hipError_t CopyIn(void* dst, const std::byte* src, std::size_t n,
                  hip::TransferStream* transfer) {
  return transfer != nullptr ? hip::CopySnapshotToDevice(dst, src, n, *transfer)
                             : hip::CopySnapshotToDevice(dst, src, n, nullptr);
}

struct RowStream {
  std::byte* base;
  std::size_t row_bytes;
  mem::Region* region;
};

}  // namespace

namespace {
RowStream Rows(const Session& s, const std::vector<Session::Mqa>& mqa,
               const std::vector<std::shared_ptr<mem::Region>>& regions,
               const StateComponent& c) {
  if (c.block >= mqa.size())
    throw std::invalid_argument("nemochonk: no MQA block for the component");
  switch (c.part) {
    case Part::kMtpKey:
      return {reinterpret_cast<std::byte*>(s.mtp.k), kKvRowBytes,
              s.mtp_regions().empty() ? nullptr : s.mtp_regions()[0].get()};
    case Part::kMtpValue:
      return {reinterpret_cast<std::byte*>(s.mtp.v), kKvRowBytes,
              s.mtp_regions().size() < 2 ? nullptr : s.mtp_regions()[1].get()};
    case Part::kMtpIndexKey:
      return {reinterpret_cast<std::byte*>(s.mtp.idx), kIdxRowBytes,
              s.mtp_regions().size() < 3 ? nullptr : s.mtp_regions()[2].get()};
    default:
      break;
  }
  const auto& m = mqa[c.block];
  const std::size_t r = std::size_t{c.mqa} * 3;
  switch (c.part) {
    case Part::kKey:
      return {reinterpret_cast<std::byte*>(m.k), kKvRowBytes,
              r < regions.size() ? regions[r].get() : nullptr};
    case Part::kValue:
      return {reinterpret_cast<std::byte*>(m.v), kKvRowBytes,
              r + 1 < regions.size() ? regions[r + 1].get() : nullptr};
    case Part::kIndexKey:
      return {reinterpret_cast<std::byte*>(m.idx), kIdxRowBytes,
              r + 2 < regions.size() ? regions[r + 2].get() : nullptr};
    default:
      break;
  }
  throw std::invalid_argument("nemochonk: component has no rows");
}

std::byte* PrivateBase(const Session& s, const StateComponent& c,
                       std::size_t* total) {
  switch (c.part) {
    case Part::kLogits:
      *total = kLogitsBytes;
      return reinterpret_cast<std::byte*>(s.logits());
    case Part::kGdpState:
      *total = kGdpStateBytes;
      return reinterpret_cast<std::byte*>(s.gdp.at(c.block).state);
    case Part::kGdpConv:
      *total = kGdpConvBytes;
      return reinterpret_cast<std::byte*>(s.gdp.at(c.block).conv);
    case Part::kMtpHidden:
      *total = kHiddenBytes;
      return reinterpret_cast<std::byte*>(s.h_last());
    default:
      break;
  }
  throw std::invalid_argument("nemochonk: component is not device state");
}
}  // namespace

std::size_t SessionStateAccess::Position(const Session& s) {
  return s.position();
}

void SessionStateAccess::SetPosition(Session& s, std::size_t position) {
  s.set_position(position);
  // The MTP rows a session at `position` holds (restored with it).
  s.set_mtp_rows(position > 0 ? position - 1 : 0);
}

void SessionStateAccess::RowsOut(const Session& s, const StateComponent& c,
                                 cache::Rows first, cache::Rows end,
                                 std::byte* dst,
                                 hip::TransferStream* transfer) {
  const auto rs = Rows(s, s.mqa, s.regions_, c);
  if (first >= end)
    return;
  Settle(CopyOut(dst, rs.base + first * rs.row_bytes,
                 (end - first) * rs.row_bytes, transfer),
         transfer, "rows out");
}

void SessionStateAccess::RowsIn(Session& s, const StateComponent& c,
                                cache::Rows first, cache::Rows end,
                                const std::byte* src,
                                hip::TransferStream* transfer) {
  const auto rs = Rows(s, s.mqa, s.regions_, c);
  if (first >= end)
    return;
  std::string error;
  // PrepareRestore backed the rows; Ensure is then lock-free.
  if (rs.region != nullptr && !rs.region->Ensure(end, &error))
    throw std::runtime_error("nemochonk: cannot back restored rows: " + error);
  Settle(CopyIn(rs.base + first * rs.row_bytes, src,
                (end - first) * rs.row_bytes, transfer),
         transfer, "rows in");
}

std::span<const std::byte> SessionStateAccess::RowsView(const Session& s,
                                                        const StateComponent& c,
                                                        cache::Rows first,
                                                        cache::Rows end) {
  const auto rs = Rows(s, s.mqa, s.regions_, c);
  if (first > end)
    return {};
  return {rs.base + first * rs.row_bytes, (end - first) * rs.row_bytes};
}

void SessionStateAccess::PrivateOut(const Session& s, const StateComponent& c,
                                    std::size_t inner, std::size_t n,
                                    std::byte* dst,
                                    hip::TransferStream* transfer) {
  // GDP state read or written outside a pass: an Accept's pending rollback
  // first (Session::PendingRollback).
  s.SettleRollback(true);
  std::size_t total = 0;
  const std::byte* base = PrivateBase(s, c, &total);
  if (inner > total || n > total - inner)
    throw std::invalid_argument("nemochonk: private range beyond the state");
  if (n == 0)
    return;
  Settle(CopyOut(dst, base + inner, n, transfer), transfer, "state out");
}

void SessionStateAccess::DeviceOut(const std::byte* src, std::size_t n,
                                   std::byte* dst,
                                   hip::TransferStream* transfer) {
  if (n == 0)
    return;
  Settle(CopyOut(dst, src, n, transfer), transfer, "checkpoint out");
}

void SessionStateAccess::PrivateIn(Session& s, const StateComponent& c,
                                   std::size_t inner, std::size_t n,
                                   const std::byte* src,
                                   hip::TransferStream* transfer) {
  s.SettleRollback(true);
  std::size_t total = 0;
  std::byte* base = PrivateBase(s, c, &total);
  if (inner > total || n > total - inner)
    throw std::invalid_argument("nemochonk: private range beyond the state");
  if (n == 0)
    return;
  Settle(CopyIn(base + inner, src, n, transfer), transfer, "state in");
}

void SessionStateAccess::PrepareRestore(Session& s, std::size_t rows) {
  s.SettleRollback(true);
  std::string error;
  // Checkpoints do not contain the draft lookup history. Even a restore
  // to the same position can replace the entire prefix.
  s.history_.clear();
  s.logits_screened_ = false;  // a restore writes whole logits
  s.logits_margin_ = 0.0F;
  for (const auto& region : s.regions_)
    (void)region->Restore({}, rows);
  if (!s.regions_.empty() && !s.regions_.front()->SettleRemaps(&error))
    throw std::runtime_error("nemochonk: cannot settle K/V pages: " + error);
  for (const auto& region : s.regions_)
    if (!region->Ensure(rows, &error))
      throw std::runtime_error("nemochonk: cannot back K/V rows: " + error);
  const std::size_t mtp_rows = rows > 0 ? rows - 1 : 0;
  for (const auto& region : s.mtp_regions_)
    (void)region->Restore({}, mtp_rows);
  if (!s.mtp_regions().empty() && !s.mtp_regions_.front()->SettleRemaps(&error))
    throw std::runtime_error("nemochonk: cannot settle MTP pages: " + error);
  for (const auto& region : s.mtp_regions_)
    if (!region->Ensure(mtp_rows, &error))
      throw std::runtime_error("nemochonk: cannot back MTP rows: " + error);
}

void SessionStateAccess::ResetRecurrent(Session& s, void* stream) {
  const auto st = static_cast<hipStream_t>(stream);
  s.SettleRollback(true);
  for (const auto& g : s.gdp) {
    if (g.state != nullptr)
      Check(hipMemsetAsync(g.state, 0, kGdpStateBytes, st), "state reset");
    if (g.conv != nullptr)
      Check(hipMemsetAsync(g.conv, 0, kGdpConvBytes, st), "conv reset");
  }
  Check(hipStreamSynchronize(st), "state reset");
  s.set_position(0);
  s.set_mtp_rows(0);
  s.history_.clear();
  s.logits_screened_ = false;
  s.logits_margin_ = 0.0F;
}

}  // namespace gufo::models::nemochonk
