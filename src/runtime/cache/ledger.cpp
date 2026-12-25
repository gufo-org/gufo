#include "src/runtime/cache/ledger.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>
#include <vector>

#include "gufo/prompt_cache.h"
#include "src/runtime/cache/ledger_handle.hpp"

// The handles of ledger.hpp over the Rust ledger, which holds every rule and
// total. A shared_ptr here owns one Rust reference.
namespace gufo::cache {
namespace {
constexpr auto Spill = ResourceCategory::kBackingAssigned;
constexpr auto Chunk = ResourceCategory::kBackingMaterialized;
static_assert(sizeof(ResourceSnapshot) == sizeof(GufoLedgerSnapshot) &&
              kResourceCategoryCount == 7 && kLedgerStepCount == 4);

const GufoCharge* Handle(const std::shared_ptr<detail::ChargeToken>& token) {
  return reinterpret_cast<const GufoCharge*>(token.get());
}
std::shared_ptr<detail::ChargeToken> Own(const GufoCharge* charge) {
  return {
      reinterpret_cast<detail::ChargeToken*>(const_cast<GufoCharge*>(charge)),
      [](detail::ChargeToken* token) {
        gufo_charge_free(reinterpret_cast<const GufoCharge*>(token));
      }};
}
GufoLedgerLimits Limited(const ResourceLimits& limits) {
  return {limits.total_bytes, limits.ram_bytes, limits.staging_bytes,
          limits.persistence_pinned_bytes};
}
}  // namespace
namespace detail {
const GufoLedger* LedgerHandle(const ResourceLedger& ledger) {
  return reinterpret_cast<const GufoLedger*>(ledger.state_.get());
}
void CheckLedger(GufoLedgerStatus status) {
  switch (status) {
    case GUFO_LEDGER_OK:
      return;
    case GUFO_LEDGER_EXHAUSTED:
      throw ResourceExhausted();
    case GUFO_LEDGER_NO_MEMORY:
      throw std::bad_alloc();
    case GUFO_LEDGER_LIMIT_INCREASE:
      throw std::invalid_argument("ledger limits may only decrease");
    case GUFO_LEDGER_ZERO_RESIZE:
      throw std::invalid_argument("ledger resize requires nonzero bytes");
    case GUFO_LEDGER_NOT_HOST_CHARGE:
      throw std::logic_error("resize requires a host charge");
    case GUFO_LEDGER_RESIZE_PINNED:
      throw std::logic_error("resize requires an unpinned converted charge");
    case GUFO_LEDGER_NOT_POOL_BACKING:
      throw std::logic_error("ledger requires original pool backing handles");
    case GUFO_LEDGER_SPANS_LEDGERS:
      throw std::invalid_argument("backing blocks span ledgers");
    case GUFO_LEDGER_DUPLICATE_BLOCK:
      throw std::invalid_argument("duplicate backing block");
    case GUFO_LEDGER_NOT_PINNABLE:
      throw std::logic_error("persistence pin requires owned payload");
    case GUFO_LEDGER_INTERNAL:
      break;
  }
  throw std::logic_error("resource ledger failed");
}
}  // namespace detail
using detail::CheckLedger;

ResourceLedger::ResourceLedger(ResourceLimits limits, bool timing) {
  const auto values = Limited(limits);
  const auto* ledger = gufo_ledger_new(&values, timing);
  if (!ledger)
    throw std::bad_alloc();
  state_ = {
      reinterpret_cast<detail::LedgerState*>(const_cast<GufoLedger*>(ledger)),
      [](detail::LedgerState* state) {
        gufo_ledger_free(reinterpret_cast<const GufoLedger*>(state));
      }};
}
void ResourceLedger::ConstrainLimits(ResourceLimits limits) {
  const auto values = Limited(limits);
  CheckLedger(gufo_ledger_constrain(detail::LedgerHandle(*this), &values));
}
ResourceReservation::ResourceReservation(
    std::shared_ptr<detail::ChargeToken> token)
    : token_(std::move(token)) {}
ResourceCharge::ResourceCharge(std::shared_ptr<detail::ChargeToken> token)
    : token_(std::move(token)) {}
PersistencePin::PersistencePin(std::shared_ptr<detail::PinToken> token)
    : token_(std::move(token)) {}

ResourceReservation ResourceLedger::Reserve(ResourceCategory category,
                                            std::size_t bytes) {
  if (category >= ResourceCategory::kCount || category == Spill ||
      category == Chunk || bytes == 0)
    throw std::invalid_argument(
        "ledger reserve requires a nonzero allocation category");
  return Admit(category, bytes);
}
ResourceReservation ResourceLedger::ReserveShared(std::size_t bytes) {
  if (bytes == 0)
    throw std::invalid_argument("shared payload has no bytes");
  return Admit(Chunk, bytes);
}
ResourceReservation ResourceLedger::Admit(ResourceCategory category,
                                          std::size_t bytes) {
  const GufoCharge* charge{};
  CheckLedger(gufo_ledger_reserve(detail::LedgerHandle(*this),
                                  static_cast<std::uint8_t>(category), bytes,
                                  &charge));
  return ResourceReservation(Own(charge));
}
namespace {
ResourceAllocationInfo Info(const std::shared_ptr<detail::ChargeToken>& token) {
  if (!token)
    throw std::logic_error("empty ledger handle");
  GufoChargeInfo info{};
  CheckLedger(gufo_charge_info(Handle(token), &info));
  return {static_cast<ResourceCategory>(info.category),
          info.bytes,
          info.reserved != 0,
          info.pool_backing != 0,
          info.assigned_backing != 0,
          info.persistence_pinned != 0};
}
}  // namespace
ResourceAllocationInfo ResourceReservation::Info() const {
  return cache::Info(token_);
}
ResourceAllocationInfo ResourceCharge::Info() const {
  return cache::Info(token_);
}
std::size_t ResourceCharge::FindFreeBacking(
    std::span<const ResourceCharge> blocks, std::size_t count, bool from_end) {
  if (!count)
    throw std::invalid_argument("empty backing run");
  // Handles cross in batches, so a run found early costs no more than before.
  std::array<const GufoCharge*, 256> batch;
  std::size_t run = 0;
  for (std::size_t done = 0; done < blocks.size();) {
    const auto size = std::min(batch.size(), blocks.size() - done);
    for (std::size_t i = 0; i < size; ++i) {
      const auto at = done + i;
      batch[i] = Handle(blocks[from_end ? blocks.size() - 1 - at : at].token_);
    }
    std::size_t visited = 0;
    CheckLedger(
        gufo_charge_find_free(batch.data(), size, count, &run, &visited));
    if (visited)
      return from_end ? blocks.size() - done - visited : done + visited - count;
    done += size;
  }
  return blocks.size();
}
void ResourceCharge::Resize(std::size_t bytes) {
  if (!token_)
    throw std::logic_error("empty ledger charge");
  CheckLedger(gufo_charge_resize(Handle(token_), bytes));
}
ResourceCharge ResourceReservation::Convert() {
  if (!token_)
    throw std::logic_error("empty ledger reservation");
  CheckLedger(gufo_charge_convert(Handle(token_)));
  return ResourceCharge(std::move(token_));
}
ResourceReservation ResourceCharge::ReserveBacking(
    ResourceCategory category) const {
  return ReserveBacking(std::span(this, 1), category);
}
ResourceReservation ResourceCharge::ReserveBacking(
    std::span<const ResourceCharge> blocks, ResourceCategory category) {
  if (category != Spill && category != ResourceCategory::kPrivateState &&
      category != ResourceCategory::kPrivateTail)
    throw std::invalid_argument(
        "backing assignment requires spill, private state or tail");
  if (blocks.empty())
    throw std::invalid_argument("empty backing assignment");
  const auto* single = Handle(blocks.front().token_);
  std::vector<const GufoCharge*> several;
  if (blocks.size() > 1) {
    several.reserve(blocks.size());
    for (const auto& block : blocks)
      several.push_back(Handle(block.token_));
  }
  const GufoCharge* charge{};
  CheckLedger(gufo_charge_assign(several.empty() ? &single : several.data(),
                                 blocks.size(),
                                 static_cast<std::uint8_t>(category), &charge));
  return ResourceReservation(Own(charge));
}
namespace {
std::shared_ptr<detail::PinToken> Pin(
    const std::shared_ptr<detail::ChargeToken>& token) {
  if (!token)
    throw std::logic_error("empty ledger charge");
  GufoChargePin* pin{};
  CheckLedger(gufo_charge_pin(Handle(token), &pin));
  return {reinterpret_cast<detail::PinToken*>(pin),
          [](detail::PinToken* owned) {
            gufo_charge_pin_free(reinterpret_cast<GufoChargePin*>(owned));
          }};
}
}  // namespace
PersistencePin ResourceCharge::PinPersistence() const {
  return PersistencePin(Pin(token_));
}
PersistencePin ResourceReservation::PinPersistence() const {
  return PersistencePin(Pin(token_));
}
ResourceLimits ResourceLedger::Limits() const {
  GufoLedgerLimits limits{};
  CheckLedger(gufo_ledger_limits(detail::LedgerHandle(*this), &limits));
  return {limits.total_bytes, limits.ram_bytes, limits.staging_bytes,
          limits.persistence_pinned_bytes};
}
namespace {
ResourceSnapshot Totals(const ResourceLedger& ledger, bool reset_peaks) {
  GufoLedgerSnapshot from{};
  CheckLedger(
      gufo_ledger_snapshot(detail::LedgerHandle(ledger), reset_peaks, &from));
  ResourceSnapshot to;
  std::ranges::copy(from.bytes, to.bytes.begin());
  std::ranges::copy(from.reserved_bytes, to.reserved_bytes.begin());
  std::ranges::copy(from.peak_bytes, to.peak_bytes.begin());
  to.total_bytes = from.total_bytes;
  to.ram_bytes = from.ram_bytes;
  to.persistence_pinned_bytes = from.persistence_pinned_bytes;
  to.peak_total_bytes = from.peak_total_bytes;
  to.peak_ram_bytes = from.peak_ram_bytes;
  to.peak_persistence_pinned_bytes = from.peak_persistence_pinned_bytes;
  return to;
}
}  // namespace
ResourceSnapshot ResourceLedger::Snapshot() const {
  return Totals(*this, false);
}
ResourceSnapshot ResourceLedger::SnapshotAndResetPeaks() {
  return Totals(*this, true);
}
std::array<LedgerLockCost, kLedgerStepCount> ResourceLedger::LockCosts() const {
  std::array<GufoLedgerLockCost, kLedgerStepCount> from{};
  CheckLedger(gufo_ledger_lock_costs(detail::LedgerHandle(*this), from.data()));
  std::array<LedgerLockCost, kLedgerStepCount> to;
  std::ranges::transform(from, to.begin(), [](const auto& cost) {
    return LedgerLockCost{cost.calls, cost.wait_ns, cost.hold_ns,
                          cost.max_hold_ns};
  });
  return to;
}
void ResourceLedger::FailAfter(LedgerStep step, std::size_t count) {
  if (step >= LedgerStep::kRelease)
    throw std::invalid_argument("ledger release cannot fail");
  CheckLedger(gufo_ledger_fail_after(detail::LedgerHandle(*this),
                                     static_cast<int>(step), count));
}
void ResourceLedger::ClearFaults() {
  CheckLedger(gufo_ledger_fail_after(detail::LedgerHandle(*this), -1, 0));
}
}  // namespace gufo::cache
