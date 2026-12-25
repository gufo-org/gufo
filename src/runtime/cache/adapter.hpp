#ifndef GUFO_CACHE_ADAPTER_HPP_
#define GUFO_CACHE_ADAPTER_HPP_

#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/runtime/cache/cost.hpp"
#include "src/runtime/cache/identity.hpp"
#include "src/runtime/cache/stream.hpp"
#include "src/runtime/cache/types.hpp"

namespace gufo::cache {

class MutationGuard {
public:
  MutationGuard() = default;
  virtual ~MutationGuard() = default;
  MutationGuard(const MutationGuard&) = delete;
  MutationGuard& operator=(const MutationGuard&) = delete;
  MutationGuard(MutationGuard&&) = delete;
  MutationGuard& operator=(MutationGuard&&) = delete;
  // Called synchronously on the host, before invalidating execution or queuing
  // any overwrite of [first, end). Preservation copies and reader waits, across
  // every stream, must finish before return; no device-stream ordering is
  // assumed. May throw to refuse. Guard all ranges before changing components.
  virtual void BeforeOverwrite(ComponentId, Rows first, Rows end) = 0;
  // Invalidation/destruction cannot refuse release. Preserve or retire every
  // borrower and finish all preservation transfers/readers before returning.
  virtual void BeforeRelease(ComponentId, Rows first, Rows end) noexcept = 0;
  // Called exactly once after a successful Invalidate, even on an empty slot.
  // All borrowers have been preserved/retired and all readers drained first.
  virtual void AfterReset() noexcept {}
};

// Model-owned execution storage, held by the runner. The guard outlives the
// slot. No execution/capture is permitted between BeginRestore and successful
// Validate.
class Slot {
public:
  Slot() = default;
  virtual ~Slot() = default;
  Slot(const Slot&) = delete;
  Slot& operator=(const Slot&) = delete;
  Slot(Slot&&) = delete;
  Slot& operator=(Slot&&) = delete;
  [[nodiscard]] virtual bool IsValid() const noexcept = 0;
  // Nonblocking hint for cold slot selection. A cancelled request may have
  // restored its logical frontier while already-submitted device work drains.
  [[nodiscard]] virtual bool ExecutionComplete() const noexcept { return true; }
};

// Rows [first, end) of an append component as a resident checkpoint keeps
// them: immutable bytes the caller pins for the whole restore.
struct RestoreSource {
  ComponentId component;
  Rows first{}, end{};
  std::span<const std::byte> bytes;
};
// Rows a restore took without a load.
struct RestoredRows {
  ComponentId component;
  Rows first{}, end{};
};

// One pinned-host backing class: block size, block count and per-block host
// metadata. Models own the arithmetic that fills it; the backing provider
// commits what the plan asks for.
struct BackingClass {
  std::size_t block_bytes{}, blocks{}, metadata_bytes{};
};

class Adapter {
public:
  Adapter() = default;
  virtual ~Adapter() = default;
  Adapter(const Adapter&) = delete;
  Adapter& operator=(const Adapter&) = delete;
  Adapter(Adapter&&) = delete;
  Adapter& operator=(Adapter&&) = delete;
  // Host backing classes this adapter needs for `ram_bytes`. Adapters with
  // pinned backing override it; the default reports none, so a resource
  // provider rejects the adapter instead of downcasting it to a model type.
  [[nodiscard]] virtual std::vector<BackingClass> BackingPlan(
      std::size_t) const {
    return {};
  }
  // Optional fixed model/mode estimate. Unknown adapters retain the existing
  // token-based behavior. Retention and capture thresholds stay
  // token-based; the component cache uses the estimate only to bound how
  // long a cold acquire waits for in-place disk writes (CostEstimate), and
  // without one it does not wait.
  [[nodiscard]] virtual std::optional<CostEstimate> Cost() const { return {}; }
  [[nodiscard]] virtual Capabilities GetCapabilities() const = 0;
  // Descriptors are stable for the adapter lifetime; each ID is unique.
  //
  // A kWindowRows component may keep its rows in a ring. Row numbers stay
  // absolute: positions and transfers count every row since the start, never a
  // ring offset. The ring holds at least window_rows + rows_per_chunk - 1 rows,
  // the most a checkpoint retains. Call MutationGuard::BeforeOverwrite before
  // evicting a row, as for any overwrite, because checkpoints may borrow it.
  // BorrowRowsView returns empty for a range that wraps the ring.
  [[nodiscard]] virtual std::span<const ComponentDescriptor> Components()
      const = 0;
  [[nodiscard]] virtual Identity CompatibilityIdentity() const = 0;
  // The GPU architecture the state was computed on, such as "gfx1151", from an
  // adapter whose runner drives the GPU through a runtime other than HIP; empty
  // when that runtime does not say. Missing (the default): the cache asks HIP.
  [[nodiscard]] virtual std::optional<std::string> DeviceArch() const {
    return std::nullopt;
  }
  [[nodiscard]] virtual std::unique_ptr<Slot> CreateSlot(MutationGuard&) = 0;
  [[nodiscard]] virtual std::vector<ComponentPosition> Positions(
      const Slot&) const = 0;
  // Pure host query: strictly increasing token boundaries of the planned
  // prefill passes, ending at end. No execution or state mutation. The caller
  // may insert exact required captures; optional captures can reuse this plan.
  [[nodiscard]] virtual std::vector<Rows> PlanPrefill(const Slot&, Rows first,
                                                      Rows end) const = 0;
  // Optional pure host query: where an optional capture planned at
  // `position`, inside a prefill pass of a prompt of `prompt` rows, goes. An
  // adapter whose passes cost about as much split as whole (a streamed pass
  // reads every uncached weight its rows use, however few they are) returns
  // the nearest boundary at or before it that its runner captures in place,
  // or 0 for none.
  [[nodiscard]] virtual Rows OptionalCaptureBoundary(const Slot&, Rows position,
                                                     Rows prompt) const {
    (void)prompt;
    return position;
  }
  // Optional pure host prediction for a supported in-pass checkpoint. The
  // actual capture must expose these exact coherent component positions.
  [[nodiscard]] virtual std::vector<ComponentPosition>
  PrefillCheckpointPositions(const Slot&, Rows) const {
    return {};
  }

  // Prepare one complete restore, including an exact shorter frontier. On the
  // host, allocate/check capacity and guard every range that will be replaced
  // while the old slot is still readable. Only then disable execution and
  // allow loads. Refuse if any slot transfer is pending or failure is latched.
  // After success, CopyRowsIn/LoadPrivate need no further preservation waits.
  virtual void BeginRestore(Slot&, std::span<const ComponentPosition>) = 0;

  // BeginRestore for a resident checkpoint, with where it keeps its complete
  // chunks. An adapter whose storage can be shared takes rows from `sources`
  // without a load (for example by mapping the pages that hold them) and
  // returns them, in ascending order per component; the caller loads every
  // other row as after BeginRestore. Rows it returns are in place when this
  // returns and count as loaded for Validate. The default takes none.
  [[nodiscard]] virtual std::vector<RestoredRows> BeginSharedRestore(
      Slot& slot, std::span<const ComponentPosition> positions,
      std::span<const RestoreSource>) {
    BeginRestore(slot, positions);
    return {};
  }

  // Transfers touch exactly the supplied range/buffer. Private state is copied
  // whole; append rows use component-specific positions, never prompt length.
  // Bad arguments/allocation/submission can throw before work is queued. Once
  // queued, transfer errors surface through Completion::Wait. The caller must
  // settle all loads before Validate and invalidate on any restore failure.
  // BeginRestore must precede loads. Non-overlapping row pieces may arrive in
  // any order on independent streams. Overlapping writes require caller order.
  // The adapter MUST latch any failed load (including submission failure), even
  // when a completion's error is discarded by destruction or move assignment.
  [[nodiscard]] virtual Completion CapturePrivate(const Slot&, ComponentId,
                                                  std::span<std::byte>,
                                                  Stream&) = 0;
  [[nodiscard]] virtual Completion CopyRowsOut(const Slot&, ComponentId,
                                               Rows first, Rows end,
                                               std::span<std::byte>,
                                               Stream&) = 0;
  // Optional immutable view of a completed append range. Obtain it only
  // during exclusive execution; retain a RowPin for every later transfer.
  // The address must remain stable until the mutation/release guard drains
  // its readers. CopyRowsIn must accept these backend-native source bytes as
  // well as host buffers. Empty means this component cannot be borrowed.
  [[nodiscard]] virtual std::span<const std::byte> BorrowRowsView(const Slot&,
                                                                  ComponentId,
                                                                  Rows,
                                                                  Rows) const {
    return {};
  }
  [[nodiscard]] virtual Completion CopyRowsIn(Slot&, ComponentId, Rows first,
                                              Rows end,
                                              std::span<const std::byte>,
                                              Stream&) = 0;
  [[nodiscard]] virtual Completion LoadPrivate(Slot&, ComponentId,
                                               std::span<const std::byte>,
                                               Stream&) = 0;
  // Bounded private-state serialization. Offsets address the descriptor's
  // private_bytes representation; loads may arrive in non-overlapping pieces.
  // Defaults support a whole buffer only. Continuation adapters must override
  // these for arbitrary pieces and validate complete coverage, including when
  // one device tensor crosses a piece boundary.
  [[nodiscard]] virtual Completion CapturePrivatePiece(
      const Slot& slot, ComponentId id, std::size_t offset,
      std::span<std::byte> bytes, Stream& stream) {
    if (offset != 0)
      throw std::invalid_argument("private capture requires piece support");
    return CapturePrivate(slot, id, bytes, stream);
  }
  [[nodiscard]] virtual Completion LoadPrivatePiece(
      Slot& slot, ComponentId id, std::size_t offset,
      std::span<const std::byte> bytes, Stream& stream) {
    if (offset != 0)
      throw std::invalid_argument("private restore requires piece support");
    return LoadPrivate(slot, id, bytes, stream);
  }
  // Requires an active BeginRestore. Outside a restore (including after a
  // successful Validate), throw std::logic_error without changing the slot.
  // Check complete loads and exactly one position per component, not
  // row-content integrity (the store/test oracle owns that). During a restore,
  // any failed load or false Validate since the last Invalidate MUST keep this
  // returning false. A false result latches failure, forbidding execution or
  // another restore.
  [[nodiscard]] virtual bool Validate(Slot&,
                                      std::span<const ComponentPosition>) = 0;
  // Return false without changing the slot while any read/load is pending.
  // Otherwise release/retire borrowers, clear failure and restore metadata,
  // and leave a valid empty slot ready for cold prefill. Destruction instead
  // drains all outstanding slot transfers before the nonthrowing release path.
  [[nodiscard]] virtual bool Invalidate(Slot&) noexcept = 0;
};

}  // namespace gufo::cache

#endif
