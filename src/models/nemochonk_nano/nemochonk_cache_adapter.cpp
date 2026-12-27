#include "src/models/nemochonk_nano/nemochonk_cache_adapter.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstring>
#include <gufo/ext/experimental/hip_utils.hpp>
#include <gufo/ext/transfer_pool.hpp>
#include <stdexcept>
#include <string>
#include <utility>

namespace gufo::models::nemochonk {
namespace {

using cache::Rows;
using cache::TransferResult;

/// Copies without a transfer lease are waited for, so their completion is
/// born settled.
class DoneSignal final : public cache::CompletionSignal {
public:
  explicit DoneSignal(TransferResult r) : result_(r) {}
  [[nodiscard]] bool Ready() const noexcept override { return true; }
  [[nodiscard]] TransferResult Wait() noexcept override { return result_; }

private:
  TransferResult result_;
};
cache::Completion Done(TransferResult r = TransferResult::kSucceeded) {
  return cache::Completion(std::make_unique<DoneSignal>(r));
}

// Runs `submit` with the cache's transfer lease (null for any other stream)
// and returns its copies' completion: the lease's, which the cache waits for
// before reusing the buffers, or Done() once null-stream copies were waited
// for. A failed submission waits for what it queued before rethrowing.
template<class F>
cache::Completion Submit(cache::Stream& stream, F&& submit) {
  auto* transfer = dynamic_cast<hip::TransferStream*>(&stream);
  try {
    submit(transfer);
  } catch (...) {
    if (transfer != nullptr)
      (void)transfer->Synchronize();
    throw;
  }
  return transfer != nullptr ? transfer->Complete() : Done();
}

// Adapted from Gufo's in-tree continuation adapters: whether a set of ranges
// covers [first, end) without a gap.
bool Covered(std::vector<std::pair<std::size_t, std::size_t>> ranges,
             std::size_t first, std::size_t end) {
  std::ranges::sort(ranges);
  std::size_t frontier = first;
  for (const auto& [a, b] : ranges) {
    if (a > frontier)
      return false;
    frontier = std::max(frontier, b);
  }
  return frontier >= end;
}

bool IsMtpRows(Part p) {
  return p == Part::kMtpKey || p == Part::kMtpValue || p == Part::kMtpIndexKey;
}

}  // namespace

// ---- slot ----

NemoChonkSlot::NemoChonkSlot(NemoChonkCacheAdapter& adapter,
                             cache::MutationGuard& guard,
                             std::unique_ptr<Session> session)
    : adapter_(adapter), guard_(guard), session_(std::move(session)) {}

NemoChonkSlot::~NemoChonkSlot() {
  ReleaseAll();
  auto& access = adapter_.access();
  const std::lock_guard lock(access.mutex);
  // No work that uses the buffers may be in flight when they are freed.
  (void)hipStreamSynchronize(access.engine->stream());
  session_.reset();
}

void NemoChonkSlot::BeforeWrite(std::size_t first, std::size_t end) {
  // A slot in the middle of a restore must not execute; a failed one neither.
  if (restoring || failed)
    throw std::logic_error("nemochonk slot is not ready for execution");
  if (first >= end)
    return;
  for (const auto& c : adapter_.layout_.components())
    if (HasRows(c.descriptor.kind))
      guard_.BeforeOverwrite(c.descriptor.id, first, end);
}

void NemoChonkSlot::GuardAll() {
  const Rows rows = adapter_.access().engine->max_context();
  for (const auto& c : adapter_.layout_.components())
    if (HasRows(c.descriptor.kind))
      guard_.BeforeOverwrite(c.descriptor.id, 0, rows);
}

void NemoChonkSlot::ReleaseAll() noexcept {
  const Rows rows = adapter_.access().engine->max_context();
  for (const auto& c : adapter_.layout_.components())
    if (HasRows(c.descriptor.kind))
      guard_.BeforeRelease(c.descriptor.id, 0, rows);
}

// ---- adapter ----

NemoChonkCacheAdapter::NemoChonkCacheAdapter(
    std::shared_ptr<EngineAccess> access, cache::Identity identity,
    bool durable)
    : access_(std::move(access)),
      layout_(access_->engine->config(), access_->engine->has_mtp()),
      identity_(std::move(identity)),
      durable_(durable) {
  if (identity_.empty())
    throw std::invalid_argument("nemochonk cache identity must not be empty");
  for (const auto& c : layout_.components())
    descriptors_.push_back(c.descriptor);
}

NemoChonkSlot& NemoChonkCacheAdapter::AsSlot(cache::Slot& slot) const {
  auto* s = dynamic_cast<NemoChonkSlot*>(&slot);
  if (s == nullptr || &s->adapter_ != this)
    throw std::invalid_argument("slot belongs to another NemoChonk adapter");
  return *s;
}

void NemoChonkCacheAdapter::SettleEngine() const {
  HIP_CHECK(hipStreamSynchronize(access_->engine->stream()));
}

std::unique_ptr<cache::Slot> NemoChonkCacheAdapter::CreateSlot(
    cache::MutationGuard& guard) {
  std::unique_ptr<Session> session;
  {
    const std::lock_guard lock(access_->mutex);
    session = access_->engine->NewSession();
  }
  return std::make_unique<NemoChonkSlot>(*this, guard, std::move(session));
}

std::vector<cache::ComponentPosition> NemoChonkCacheAdapter::Positions(
    const cache::Slot& slot) const {
  auto& s = AsSlot(const_cast<cache::Slot&>(slot));
  if (!s.IsValid())
    throw std::logic_error("cannot query an invalid NemoChonk slot");
  return layout_.Positions(s.boundary != nullptr
                               ? s.boundary->position
                               : SessionStateAccess::Position(s.session()));
}

std::vector<cache::ComponentPosition>
NemoChonkCacheAdapter::PrefillCheckpointPositions(const cache::Slot& slot,
                                                  Rows boundary) const {
  auto& s = AsSlot(const_cast<cache::Slot&>(slot));
  if (!s.IsValid() || s.boundary != nullptr)
    throw std::logic_error("NemoChonk slot is not ready for a checkpoint plan");
  if (boundary <= SessionStateAccess::Position(s.session()) ||
      boundary > access_->engine->max_context())
    throw std::invalid_argument("unsupported NemoChonk in-pass boundary");
  return layout_.Positions(boundary);
}

void NemoChonkCacheAdapter::PrefillThrough(
    cache::Slot& slot, std::span<const std::int32_t> tokens, bool logits,
    std::span<const std::size_t> boundaries,
    const std::function<void(std::size_t)>& consume,
    const PrefillYield* yield) const {
  auto& s = AsSlot(slot);
  if (!s.IsValid() || s.boundary != nullptr || !consume)
    throw std::logic_error("NemoChonk slot is not ready for PrefillThrough");
  access_->engine->PrefillThrough(
      s.session(), tokens, logits, boundaries,
      [&](std::size_t index, const Engine::PrefillCheckpoint& cp) {
        struct Scope {
          NemoChonkSlot& slot;
          ~Scope() { slot.boundary = nullptr; }
        } scope{s};
        s.boundary = &cp;
        consume(index);
      },
      yield);
}

std::vector<Rows> NemoChonkCacheAdapter::PlanPrefill(const cache::Slot& slot,
                                                     Rows first,
                                                     Rows end) const {
  auto& s = AsSlot(const_cast<cache::Slot&>(slot));
  if (!s.IsValid() || first > end || end > access_->engine->max_context())
    throw std::invalid_argument("invalid NemoChonk prefill plan");
  // The runner prefills in engine passes from the session's position.
  std::vector<Rows> plan;
  while (first < end) {
    first += access_->engine->PromptPassRows(end - first);
    plan.push_back(first);
  }
  return plan;
}

// ---- capture ----

void NemoChonkCacheAdapter::CapturePrivateInto(
    const NemoChonkSlot& slot, const StateComponent& c, std::size_t offset,
    std::span<std::byte> out, hip::TransferStream* transfer) const {
  const auto total = c.descriptor.state_bytes;
  if (offset > total || out.size() > total - offset)
    throw std::invalid_argument("invalid NemoChonk private capture range");
  if (out.empty())
    return;
  const auto& session = slot.session();
  const auto* bv = slot.boundary;
  if (bv != nullptr && c.part != Part::kMeta) {
    // An in-pass checkpoint: its own copies of the private state.
    const float* src = nullptr;
    switch (c.part) {
      case Part::kLogits:
        src = bv->logits;
        break;
      case Part::kGdpState:
        src = bv->gdp_state +
              static_cast<std::size_t>(access_->engine->gdp_ordinal(c.block)) *
                  (kGdpStateBytes / sizeof(float));
        break;
      case Part::kGdpConv:
        src = bv->gdp_conv +
              static_cast<std::size_t>(access_->engine->gdp_ordinal(c.block)) *
                  (kGdpConvBytes / sizeof(float));
        break;
      case Part::kMtpHidden:
        src = bv->h_last;
        break;
      default:
        throw std::invalid_argument("component is not private state");
    }
    if (src == nullptr)
      throw std::logic_error("NemoChonk checkpoint lacks a component");
    SessionStateAccess::DeviceOut(
        reinterpret_cast<const std::byte*>(src) + offset, out.size(),
        out.data(), transfer);
    return;
  }
  switch (c.part) {
    case Part::kMeta: {
      StateMeta m;
      m.position =
          bv != nullptr ? bv->position : SessionStateAccess::Position(session);
      m.logits_valid = bv != nullptr || slot.has_logits ? 1U : 0U;
      m.mqa_blocks = layout_.mqa_blocks();
      m.gdp_blocks = layout_.gdp_blocks();
      m.mtp = layout_.mtp() ? 1U : 0U;
      std::memcpy(out.data(), reinterpret_cast<const std::byte*>(&m) + offset,
                  out.size());
      return;
    }
    case Part::kLogits:
      if (!slot.has_logits) {
        std::memset(out.data(), 0, out.size());
        return;
      }
      [[fallthrough]];
    case Part::kGdpState:
    case Part::kGdpConv:
    case Part::kMtpHidden:
      SessionStateAccess::PrivateOut(session, c, offset, out.size(), out.data(),
                                     transfer);
      return;
    default:
      throw std::invalid_argument("component is not private state");
  }
}

cache::Completion NemoChonkCacheAdapter::CapturePrivate(
    const cache::Slot& slot, cache::ComponentId id, std::span<std::byte> bytes,
    cache::Stream& stream) {
  const auto& c = layout_.Component(id);
  if (c.descriptor.kind != cache::ComponentKind::kPrivateState ||
      bytes.size() != c.descriptor.state_bytes)
    throw std::invalid_argument("incorrect NemoChonk private buffer");
  return CapturePrivatePiece(slot, id, 0, bytes, stream);
}

cache::Completion NemoChonkCacheAdapter::CapturePrivatePiece(
    const cache::Slot& slot, cache::ComponentId id, std::size_t offset,
    std::span<std::byte> bytes, cache::Stream& stream) {
  auto& s = AsSlot(const_cast<cache::Slot&>(slot));
  if (!s.IsValid())
    throw std::logic_error("cannot read an invalid NemoChonk slot");
  const auto& c = layout_.Component(id);
  if (c.descriptor.kind != cache::ComponentKind::kPrivateState)
    throw std::invalid_argument("component is not private state");
  if (c.part == Part::kLogits && s.boundary == nullptr && s.has_logits &&
      s.session().logits_screened()) {
    // Greedy verification left screened logits: the cache keeps whole ones.
    const std::lock_guard lock(access_->mutex);
    access_->engine->FullLogits(s.session());
  }
  SettleEngine();
  return Submit(stream, [&](hip::TransferStream* transfer) {
    CapturePrivateInto(s, c, offset, bytes, transfer);
  });
}

cache::Completion NemoChonkCacheAdapter::CopyRowsOut(const cache::Slot& slot,
                                                     cache::ComponentId id,
                                                     Rows first, Rows end,
                                                     std::span<std::byte> bytes,
                                                     cache::Stream& stream) {
  auto& s = AsSlot(const_cast<cache::Slot&>(slot));
  if (!s.IsValid())
    throw std::logic_error("cannot read an invalid NemoChonk slot");
  const auto& c = layout_.Component(id);
  if (!HasRows(c.descriptor.kind))
    throw std::invalid_argument("component has no rows");
  const Rows pos = s.boundary != nullptr
                       ? s.boundary->position
                       : SessionStateAccess::Position(s.session());
  // At an in-pass boundary, the MTP rows stand one behind the trunk (the
  // pass wrote row position - 1 too).
  const Rows have =
      s.boundary != nullptr && IsMtpRows(c.part) && pos > 0 ? pos - 1 : pos;
  if (first > end || end > have ||
      bytes.size() != (end - first) * c.descriptor.row_bytes)
    throw std::invalid_argument("invalid NemoChonk row capture");
  if (first == end)
    return Done();
  SettleEngine();
  return Submit(stream, [&](hip::TransferStream* transfer) {
    SessionStateAccess::RowsOut(s.session(), c, first, end, bytes.data(),
                                transfer);
  });
}

std::span<const std::byte> NemoChonkCacheAdapter::BorrowRowsView(
    const cache::Slot& slot, cache::ComponentId id, Rows first,
    Rows end) const {
  // Append rows live at fixed addresses in demand-mapped regions: a
  // checkpoint may keep their pages.
  auto& s = AsSlot(const_cast<cache::Slot&>(slot));
  if (!s.IsValid())
    throw std::logic_error("cannot borrow rows of an invalid NemoChonk slot");
  const auto& c = layout_.Component(id);
  if (!HasRows(c.descriptor.kind))
    return {};
  const Rows pos = s.boundary != nullptr
                       ? s.boundary->position
                       : SessionStateAccess::Position(s.session());
  const Rows have =
      s.boundary != nullptr && IsMtpRows(c.part) && pos > 0 ? pos - 1 : pos;
  if (first >= end || end > have)
    throw std::invalid_argument("invalid NemoChonk borrowed range");
  SettleEngine();
  return SessionStateAccess::RowsView(s.session(), c, first, end);
}

// ---- restore ----

void NemoChonkCacheAdapter::BeginRestore(
    cache::Slot& slot, std::span<const cache::ComponentPosition> positions) {
  auto& s = AsSlot(slot);
  if (s.restoring || s.failed)
    throw std::logic_error("NemoChonk slot is not ready for a restore");
  if (positions.size() != descriptors_.size())
    throw std::invalid_argument("incomplete NemoChonk restore positions");
  std::vector<cache::ComponentPosition> ordered;
  ordered.reserve(descriptors_.size());
  for (const auto& d : descriptors_) {
    if (std::ranges::count(positions, d.id, &cache::ComponentPosition::id) != 1)
      throw std::invalid_argument("missing or duplicate NemoChonk frontier");
    ordered.push_back(
        *std::ranges::find(positions, d.id, &cache::ComponentPosition::id));
  }
  const auto target = ordered.front().valid_rows;
  if (target > access_->engine->max_context())
    throw std::invalid_argument("NemoChonk frontier exceeds the context");
  if (ordered != layout_.Positions(target))
    throw std::invalid_argument("inconsistent NemoChonk component frontiers");
  // Guard every range that will be replaced while the old state is still
  // readable.
  s.GuardAll();
  // The guard can still capture the old frontier. Once page replacement
  // starts, only a successful Validate or a reset can make it usable again.
  s.has_logits = false;
  s.restoring = true;
  try {
    s.expected = std::move(ordered);
    s.coverage.assign(descriptors_.size(), {});
    s.meta = StateMeta{};
    s.meta.version = 0;  // unset until the metadata component is loaded
    const std::lock_guard lock(access_->mutex);
    SettleEngine();
    SessionStateAccess::PrepareRestore(s.session(), target);
  } catch (...) {
    s.failed = true;
    throw;
  }
}

cache::Completion NemoChonkCacheAdapter::CopyRowsIn(
    cache::Slot& slot, cache::ComponentId id, Rows first, Rows end,
    std::span<const std::byte> bytes, cache::Stream& stream) {
  auto& s = AsSlot(slot);
  if (!s.restoring || s.failed)
    throw std::logic_error("NemoChonk load requires an unfailed restore");
  try {
    const auto& c = layout_.Component(id);
    if (!HasRows(c.descriptor.kind))
      throw std::invalid_argument("component has no rows");
    const auto valid = s.expected[id.value - 1].valid_rows;
    const auto [lo, hi] = StateLayout::RestoreRange(c.descriptor, valid);
    if (first > end || end > hi || (first < end && first < lo) ||
        bytes.size() != (end - first) * c.descriptor.row_bytes)
      throw std::invalid_argument("invalid NemoChonk row restore");
    if (first == end)
      return Done();
    auto done = Submit(stream, [&](hip::TransferStream* transfer) {
      SessionStateAccess::RowsIn(s.session(), c, first, end, bytes.data(),
                                 transfer);
    });
    {
      const std::lock_guard lock(s.restore_mutex);
      s.coverage[id.value - 1].emplace_back(first, end);
    }
    return done;
  } catch (...) {
    s.failed = true;
    throw;
  }
}

cache::Completion NemoChonkCacheAdapter::LoadPrivate(
    cache::Slot& slot, cache::ComponentId id, std::span<const std::byte> bytes,
    cache::Stream& stream) {
  auto& s = AsSlot(slot);
  if (!s.restoring || s.failed)
    throw std::logic_error("NemoChonk load requires an unfailed restore");
  if (bytes.size() != layout_.Component(id).descriptor.state_bytes) {
    s.failed = true;
    throw std::invalid_argument("incorrect NemoChonk private buffer size");
  }
  return LoadPrivatePiece(slot, id, 0, bytes, stream);
}

cache::Completion NemoChonkCacheAdapter::LoadPrivatePiece(
    cache::Slot& slot, cache::ComponentId id, std::size_t offset,
    std::span<const std::byte> bytes, cache::Stream& stream) {
  auto& s = AsSlot(slot);
  if (!s.restoring || s.failed)
    throw std::logic_error("NemoChonk load requires an unfailed restore");
  try {
    const auto& c = layout_.Component(id);
    const auto total = c.descriptor.state_bytes;
    if (c.descriptor.kind != cache::ComponentKind::kPrivateState ||
        offset > total || bytes.size() > total - offset)
      throw std::invalid_argument("invalid NemoChonk private piece");
    auto done = Submit(stream, [&](hip::TransferStream* transfer) {
      if (c.part == Part::kMeta)
        std::memcpy(reinterpret_cast<std::byte*>(&s.meta) + offset,
                    bytes.data(), bytes.size());
      else
        SessionStateAccess::PrivateIn(s.session(), c, offset, bytes.size(),
                                      bytes.data(), transfer);
    });
    if (!bytes.empty()) {
      const std::lock_guard lock(s.restore_mutex);
      s.coverage[id.value - 1].emplace_back(offset, offset + bytes.size());
    }
    return done;
  } catch (...) {
    s.failed = true;
    throw;
  }
}

bool NemoChonkCacheAdapter::Validate(
    cache::Slot& slot, std::span<const cache::ComponentPosition> positions) {
  auto& s = AsSlot(slot);
  if (!s.restoring)
    throw std::logic_error("NemoChonk validation requires an active restore");
  const auto refuse = [&] {
    s.failed = true;
    return false;
  };
  if (s.failed || positions.size() != s.expected.size())
    return refuse();
  for (std::size_t i = 0; i < s.expected.size(); ++i) {
    if (std::ranges::count(positions, s.expected[i]) != 1)
      return refuse();
    const auto [lo, hi] =
        StateLayout::RestoreRange(descriptors_[i], s.expected[i].valid_rows);
    if (lo < hi && !Covered(s.coverage[i], lo, hi))
      return refuse();
  }
  const std::size_t target = s.expected.front().valid_rows;
  const auto& m = s.meta;
  if (m.version != StateMeta::kVersion ||
      m.layout_version != kStateLayoutVersion || m.position != target ||
      m.mqa_blocks != layout_.mqa_blocks() ||
      m.gdp_blocks != layout_.gdp_blocks() || m.logits_valid > 1 ||
      m.mtp != (layout_.mtp() ? 1U : 0U))
    return refuse();
  try {
    SettleEngine();
  } catch (...) {
    return refuse();
  }
  SessionStateAccess::SetPosition(s.session(), target);
  s.has_logits = m.logits_valid != 0;
  s.restoring = false;
  s.coverage.clear();
  s.expected.clear();
  return true;
}

void NemoChonkCacheAdapter::ResetSlot(cache::Slot& slot) {
  auto& s = AsSlot(slot);
  s.ReleaseAll();
  // Keep the slot unusable on every exceptional exit, including a failed
  // stream drain. Never expose the previous selection's logits.
  s.failed = true;
  s.has_logits = false;
  {
    const std::lock_guard lock(access_->mutex);
    SettleEngine();
    SessionStateAccess::ResetRecurrent(s.session(), access_->engine->stream());
  }
  s.restoring = false;
  s.expected.clear();
  s.coverage.clear();
  s.guard_.AfterReset();
  s.failed = false;
}

bool NemoChonkCacheAdapter::Invalidate(cache::Slot& slot) noexcept {
  try {
    ResetSlot(slot);
    return true;
  } catch (...) {
    return false;
  }
}

}  // namespace gufo::models::nemochonk
