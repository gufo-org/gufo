#include "src/models/inkling2/state_layout.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstring>
#include <gufo/ext/snapshot_copy.hpp>
#include <gufo/ext/transfer_pool.hpp>
#include <shared_mutex>
#include <stdexcept>
#include <string>

#include "src/models/inkling2/engine.hpp"

namespace gufo::models::inkling2 {

DraftShape DraftShape::Of(const Drafter* drafter) {
  DraftShape d;
  if (drafter == nullptr)
    return d;
  d.layers = static_cast<std::uint32_t>(Drafter::kLayers);
  d.window = Drafter::kWindow;  // every layer keeps a window
  return d;
}

StateLayout::StateLayout(const Inkling2Config& c, std::uint32_t ring_rows,
                         DraftShape drafter, KvDtype kv_dtype)
    : ring_rows_(ring_rows),
      logits_bytes_(std::size_t{c.n_vocab_text} * 4),
      vocab_(c.n_vocab_text),
      drafter_(drafter.layers > 0) {
  if (ring_rows < std::max(kWindowRows, drafter.window) + kRowsPerChunk - 1 ||
      drafter.layers > kMaxDraftLayers)
    throw std::invalid_argument(
        "inkling2: sliding-window ring smaller than a checkpoint keeps");
  cache::Rows window = kWindowRows;
  // A component's `layout_version` names its row format, so a cache payload
  // written as f16 never pairs with a Q8_0 session (the row bytes differ too).
  const std::size_t kv_row = KvRowBytes(kv_dtype);
  const std::uint32_t kv_version = kv_dtype == KvDtype::kQ8_0 ? 2 : 1;
  const auto add = [&](Part part, cache::ComponentKind kind, std::size_t row,
                       std::size_t state, std::uint32_t visit, bool global,
                       std::uint32_t version = 1) {
    const auto id = static_cast<std::uint32_t>(components_.size() + 1);
    cache::ComponentDescriptor d;
    d.id = {id};
    d.layout_version = version;
    d.kind = kind;
    d.row_bytes = row;
    d.rows_per_chunk = row ? kRowsPerChunk : 0;
    d.state_bytes = state;
    d.window_rows = kind == cache::ComponentKind::kWindowRows ? window : 0;
    components_.push_back({d, part, visit, global});
  };
  add(Part::kMeta, cache::ComponentKind::kPrivateState, 0, kMetaBytes, 0,
      false);
  add(Part::kLogits, cache::ComponentKind::kPrivateState, 0, logits_bytes_, 0,
      false);
  add(Part::kConv, cache::ComponentKind::kPrivateState, 0, kConvBytes, 0,
      false);
  for (std::uint32_t v = 0; v < kVisits; ++v) {
    const bool global = c.global_layer[c.PhysOfVisit(v)];
    const auto kind = global ? cache::ComponentKind::kAppendRows
                             : cache::ComponentKind::kWindowRows;
    add(Part::kKey, kind, kv_row, 0, v, global, kv_version);
    add(Part::kValue, kind, kv_row, 0, v, global, kv_version);
  }
  if (drafter_) {
    add(Part::kDraftF, cache::ComponentKind::kPrivateState, 0, kDraftFBytes, 0,
        false);
    window = drafter.window;
    for (std::uint32_t l = 0; l < drafter.layers; ++l) {
      const bool global = drafter.global[l];
      const auto kind = global ? cache::ComponentKind::kAppendRows
                               : cache::ComponentKind::kWindowRows;
      add(Part::kKey, kind, kDraftKvRowBytes, 0, kVisits + l, global);
      add(Part::kValue, kind, kDraftKvRowBytes, 0, kVisits + l, global);
    }
  }
}

const StateComponent& StateLayout::Component(cache::ComponentId id) const {
  if (id.value == 0 || id.value > components_.size())
    throw std::invalid_argument("invalid Inkling 2 component id");
  return components_[id.value - 1];
}

std::vector<cache::ComponentPosition> StateLayout::Positions(
    std::size_t position) const {
  std::vector<cache::ComponentPosition> p;
  p.reserve(components_.size());
  for (const auto& c : components_)
    p.push_back({c.descriptor.id, position});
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
  // Rows, private frontiers and tails share the same committed pages (as the
  // in-tree continuation layouts): one class of 64 KiB pages, 90% of the RAM
  // budget.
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

std::size_t StateLayout::SessionBytes(std::uint32_t context) const {
  std::size_t b = kConvBytes + (drafter_ ? kDraftFBytes : 0);
  for (const auto& c : components_)
    if (HasRows(c.descriptor.kind))
      b += c.descriptor.row_bytes * (c.global ? context : ring_rows_);
  return b;
}

// ---------------------------------------------------------------------------------------------
// SessionStateAccess: the one place that knows the Session buffer layout.
namespace {
void Check(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    // Clear it: the next launch check on this thread would report it.
    (void)hipGetLastError();
    throw std::runtime_error(std::string("inkling2 state copy: ") + what +
                             ": " + hipGetErrorString(e));
  }
}
// The cache's host buffers can be adjacent registrations, and HIP rejects a
// copy whose host range spans two; the core snapshot copies split there. They
// queue on the engine's default stream, so wait for them (after a failed
// submission too: callers reuse the buffers once a copy returns).
void Settle(hipError_t submitted, const char* what) {
  const hipError_t settled = hipStreamSynchronize(nullptr);
  Check(submitted != hipSuccess ? submitted : settled, what);
}
// With a transfer lease the copies settle with its completion, which the
// cache waits for before it reuses the buffers. The default stream shares a
// hardware queue with other sessions' decode, so each wait there lasted a
// whole decode step of theirs (0.7 s for a prompt capture beside 3 decoders).
void Settle(hipError_t submitted, hip::TransferStream* transfer,
            const char* what) {
  if (transfer != nullptr)
    Check(submitted, what);
  else
    Settle(submitted, what);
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
}  // namespace

SessionStateAccess::Stream SessionStateAccess::RowStream(const Session& s,
                                                         std::uint32_t visit,
                                                         bool value) {
  if (visit >= kVisits) {
    const std::uint32_t l = visit - kVisits;
    if (l >= kMaxDraftLayers || s.draft_.k[l] == nullptr)
      throw std::invalid_argument("inkling2: no drafter layer for the visit");
    return {value ? s.draft_.v[l] : s.draft_.k[l], s.draft_.cap[l],
            !s.draft_.window[l], kDraftKvRowBytes};
  }
  const auto& sl = s.slots_.at(visit);
  return {value ? sl.v : sl.k, sl.rows, sl.global, sl.row_bytes};
}

std::size_t SessionStateAccess::Position(const Session& s) {
  return s.pos_;
}
bool SessionStateAccess::Global(const Session& s, std::uint32_t v) {
  return RowStream(s, v, false).global;
}
bool SessionStateAccess::HasLogits(const Session& s) {
  return s.logits_stale_ || !s.logits_.empty();
}
void SessionStateAccess::LogitsOut(const Session& s, std::byte* dst,
                                   std::size_t bytes) {
  (void)s.logits();  // copies device-held logits
  if (s.logits_.size() * 4 != bytes) {
    std::memset(dst, 0, bytes);
    return;
  }
  std::memcpy(dst, s.logits_.data(), bytes);
}

void SessionStateAccess::RowsOut(const Session& s, std::uint32_t visit,
                                 bool value, cache::Rows first, cache::Rows end,
                                 std::byte* dst,
                                 hip::TransferStream* transfer) {
  const auto sl = RowStream(s, visit, value);
  const auto* base = static_cast<const std::byte*>(sl.base);
  const bool ring = !sl.global;
  if (!ring && end > sl.rows)
    throw std::invalid_argument("inkling2: row range beyond capacity");
  hipError_t copied = hipSuccess;
  const std::shared_lock<std::shared_mutex> gate(CaptureGate());
  while (first < end && copied == hipSuccess) {
    const std::size_t slot_row = ring ? first % sl.rows : first;
    const std::size_t n =
        ring ? std::min<std::size_t>(end - first, sl.rows - slot_row)
             : end - first;
    copied = CopyOut(dst, base + slot_row * sl.row_bytes, n * sl.row_bytes,
                     transfer);
    dst += n * sl.row_bytes;
    first += n;
  }
  Settle(copied, transfer, "rows out");
}

void SessionStateAccess::RowsIn(Session& s, std::uint32_t visit, bool value,
                                cache::Rows first, cache::Rows end,
                                const std::byte* src,
                                hip::TransferStream* transfer) {
  // The drafter context is dropped until the restore validates (DraftIn).
  s.draft_.valid = 0;
  s.draft_.first = 0;
  const auto sl = RowStream(s, visit, value);
  auto* base = static_cast<std::byte*>(sl.base);
  const bool ring = !sl.global;
  if (!ring) {
    if (end > sl.rows)
      throw std::invalid_argument("inkling2: row range beyond capacity");
    s.EnsureRows(end);  // BeginRestore made the pages private
  }
  hipError_t copied = hipSuccess;
  const std::shared_lock<std::shared_mutex> gate(CaptureGate());
  while (first < end && copied == hipSuccess) {
    const std::size_t slot_row = ring ? first % sl.rows : first;
    const std::size_t n =
        ring ? std::min<std::size_t>(end - first, sl.rows - slot_row)
             : end - first;
    copied =
        CopyIn(base + slot_row * sl.row_bytes, src, n * sl.row_bytes, transfer);
    src += n * sl.row_bytes;
    first += n;
  }
  Settle(copied, transfer, "rows in");
}

std::span<const std::byte> SessionStateAccess::RowsView(const Session& s,
                                                        std::uint32_t visit,
                                                        bool value,
                                                        cache::Rows first,
                                                        cache::Rows end) {
  const auto sl = RowStream(s, visit, value);
  if (!sl.global || first > end || end > sl.rows)
    return {};
  const auto* base = static_cast<const std::byte*>(sl.base);
  return {base + first * sl.row_bytes, (end - first) * sl.row_bytes};
}

void SessionStateAccess::PrepareRestore(Session& s, std::size_t rows) {
  s.PrepareRestore(rows);
}

void SessionStateAccess::DeviceBytesOut(const void* src, std::size_t n,
                                        std::byte* dst,
                                        hip::TransferStream* transfer) {
  const std::shared_lock<std::shared_mutex> gate(CaptureGate());
  Settle(CopyOut(dst, src, n, transfer), transfer, "checkpoint out");
}

void SessionStateAccess::ConvVisitOut(const Session& s, std::uint32_t visit,
                                      std::size_t inner, std::size_t n,
                                      std::byte* dst,
                                      hip::TransferStream* transfer) {
  const std::shared_lock<std::shared_mutex> gate(CaptureGate());
  Settle(CopyOut(dst,
                 reinterpret_cast<const std::byte*>(s.slots_.at(visit).conv) +
                     inner,
                 n, transfer),
         transfer, "conv out");
}
void SessionStateAccess::ConvVisitIn(Session& s, std::uint32_t visit,
                                     std::size_t inner, std::size_t n,
                                     const std::byte* src,
                                     hip::TransferStream* transfer) {
  // The drafter context is dropped until the restore validates (DraftIn).
  s.draft_.valid = 0;
  s.draft_.first = 0;
  const std::shared_lock<std::shared_mutex> gate(CaptureGate());
  Settle(CopyIn(reinterpret_cast<std::byte*>(s.slots_.at(visit).conv) + inner,
                src, n, transfer),
         transfer, "conv in");
}
void SessionStateAccess::SetFrontier(Session& s, std::size_t position,
                                     const float* logits, std::size_t n) {
  s.pos_ = position;
  // The drafter context of a shorter prefix stays valid; a restore (RowsIn /
  // ConvVisitIn) already dropped it.
  s.draft_.valid = std::min(s.draft_.valid, position);
  if (s.draft_.first > s.draft_.valid)
    s.draft_.first = s.draft_.valid = 0;
  if (logits != nullptr)
    s.logits_.assign(logits, logits + n);
  else
    s.logits_.clear();
  s.logits_stale_ = false;
}
void SessionStateAccess::SetHooks(Session& s, SessionHooks* h) {
  s.hooks_ = h;
}

void SessionStateAccess::DraftOut(const Session& s, StateMeta& m) {
  if (s.draft_.f == nullptr)
    return;
  m.draft_first = s.draft_.first;
  m.draft_valid = s.draft_.valid;
  m.draft_f_pos = s.draft_.f_pos;
}
void SessionStateAccess::DraftFOut(const Session& s, std::size_t inner,
                                   std::size_t n, std::byte* dst,
                                   hip::TransferStream* transfer) {
  if (s.draft_.f == nullptr || inner + n > kDraftFBytes)
    throw std::invalid_argument("inkling2: no drafter state to capture");
  const std::shared_lock<std::shared_mutex> gate(CaptureGate());
  Settle(CopyOut(dst, reinterpret_cast<const std::byte*>(s.draft_.f) + inner, n,
                 transfer),
         transfer, "draft out");
}
void SessionStateAccess::DraftFIn(Session& s, std::size_t inner, std::size_t n,
                                  const std::byte* src,
                                  hip::TransferStream* transfer) {
  if (s.draft_.f == nullptr || inner + n > kDraftFBytes)
    throw std::invalid_argument("inkling2: no drafter state to restore");
  s.draft_.valid = 0;
  s.draft_.first = 0;
  const std::shared_lock<std::shared_mutex> gate(CaptureGate());
  Settle(CopyIn(reinterpret_cast<std::byte*>(s.draft_.f) + inner, src, n,
                transfer),
         transfer, "draft in");
}
void SessionStateAccess::DraftIn(Session& s, const StateMeta& m) {
  // Only a context that reaches the frontier: rows a window still holds up
  // to the last token. Anything else restarts at the
  // frontier, as before.
  s.draft_.first = s.draft_.valid = 0;
  s.draft_.f_pos = static_cast<std::size_t>(-1);
  if (s.draft_.f == nullptr || m.draft_valid != s.pos_ ||
      m.draft_first > m.draft_valid || s.pos_ == 0 ||
      m.draft_f_pos != s.pos_ - 1)
    return;
  s.draft_.first = static_cast<std::size_t>(m.draft_first);
  s.draft_.valid = static_cast<std::size_t>(m.draft_valid);
  s.draft_.f_pos = static_cast<std::size_t>(m.draft_f_pos);
}

}  // namespace gufo::models::inkling2
