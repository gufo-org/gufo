#ifndef GUFO_CACHE_TESTING_FAKE_ADAPTER_HPP_
#define GUFO_CACHE_TESTING_FAKE_ADAPTER_HPP_

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "src/runtime/cache/adapter.hpp"

namespace gufo::cache::testing {

struct FakeTransfer;
struct FakeStreamState;

inline constexpr ComponentId kTarget{1}, kDraft{2}, kRecurrent{3}, kWindow{4};

// Deterministic single-threaded FIFO stream. A delayed stream advances only
// through Advance, Wait, Synchronize or completion destruction; no wall clock.
// Submit runs on the host. Waiting/synchronizing from a running callback on
// the same stream is a programming error and terminates instead of deadlocking.
class FakeStream final : public Stream {
public:
  explicit FakeStream(bool delayed = false,
                      std::shared_ptr<void> lease_owner = {},
                      std::function<void()> before_transfer = {});
  ~FakeStream() override;
  [[nodiscard]] TransferResult Synchronize() noexcept override;
  [[nodiscard]] TransferResult Advance() noexcept;
  [[nodiscard]] Completion Submit(std::function<TransferResult()>);
  void FailNextSubmission() noexcept;

private:
  friend class FakeAdapter;
  class Signal;
  [[nodiscard]] Completion SubmitTracked(
      std::function<TransferResult()>,
      std::vector<std::shared_ptr<FakeTransfer>>*);
  std::shared_ptr<FakeStreamState> state_;
  bool delayed_;
  bool fail_submission_{false};
};

class FakeAdapter : public Adapter {
public:
  // Wider chunks need less capture metadata for the same row bytes.
  explicit FakeAdapter(Rows rows_per_chunk = 4);
  // Wide rows: target and draft rows take row_bytes each (the token, then
  // filler derived from it), so payload outweighs token metadata as on a
  // real model. Their rows live in fixed buffers of max_rows rows, so
  // appending guards only the rows it writes, as a device cache does, and a
  // borrowed or observed view survives decode until a restore or reset.
  FakeAdapter(Rows rows_per_chunk, std::size_t row_bytes, Rows max_rows);
  // Opt in to a fourth, windowed component (kWindow) that mirrors the target
  // tokens in a ring of ring_rows slots, like sliding-window attention: a
  // continuation reads the last window_rows, and appending past the ring
  // evicts the oldest rows. Requires ring_rows % 4 == 0 and room for a whole
  // window plus a partial leading chunk. Without private state the recurrent
  // component is dropped, the shape of a model that has only attention, and
  // the hash chains are rebuilt from the restored rows.
  FakeAdapter(Rows window_rows, Rows ring_rows, bool private_state = true);
  [[nodiscard]] Capabilities GetCapabilities() const override;
  [[nodiscard]] std::span<const ComponentDescriptor> Components()
      const override;
  [[nodiscard]] Identity CompatibilityIdentity() const override;
  [[nodiscard]] std::unique_ptr<Slot> CreateSlot(MutationGuard&) override;
  [[nodiscard]] std::vector<ComponentPosition> Positions(
      const Slot&) const override;
  [[nodiscard]] std::vector<Rows> PlanPrefill(const Slot&, Rows first,
                                              Rows end) const override;
  void SetPrefillPassRows(Rows rows);
  void SetGridOnPassEnds(bool on) { grid_on_pass_ends_ = on; }
  [[nodiscard]] Rows OptionalCaptureBoundary(const Slot&, Rows position,
                                             Rows prompt) const override {
    return capture_margin_ == 0 ? position
           : prompt < capture_margin_
               ? 0
               : std::min(position, prompt - capture_margin_);
  }
  // Optional captures stay this many rows before the prompt's end (0: any).
  void SetCaptureMargin(Rows margin) { capture_margin_ = margin; }
  void SetExecutionComplete(Slot&, bool);
  [[nodiscard]] std::vector<ComponentPosition> PrefillCheckpointPositions(
      const Slot&, Rows boundary) const override;
  void BeginRestore(Slot&, std::span<const ComponentPosition>) override;
  [[nodiscard]] Completion CapturePrivate(const Slot&, ComponentId,
                                          std::span<std::byte>,
                                          Stream&) override;
  [[nodiscard]] Completion CopyRowsOut(const Slot&, ComponentId, Rows, Rows,
                                       std::span<std::byte>, Stream&) override;
  [[nodiscard]] std::span<const std::byte> BorrowRowsView(const Slot&,
                                                          ComponentId, Rows,
                                                          Rows) const override;
  [[nodiscard]] Completion CopyRowsIn(Slot&, ComponentId, Rows, Rows,
                                      std::span<const std::byte>,
                                      Stream&) override;
  [[nodiscard]] Completion LoadPrivate(Slot&, ComponentId,
                                       std::span<const std::byte>,
                                       Stream&) override;
  [[nodiscard]] Completion CapturePrivatePiece(const Slot&, ComponentId,
                                               std::size_t,
                                               std::span<std::byte>,
                                               Stream&) override;
  [[nodiscard]] Completion LoadPrivatePiece(Slot&, ComponentId, std::size_t,
                                            std::span<const std::byte>,
                                            Stream&) override;
  [[nodiscard]] bool Validate(Slot&,
                              std::span<const ComponentPosition>) override;
  [[nodiscard]] bool Invalidate(Slot&) noexcept override;

  // Execution fixture: target and draft advance independently. Recurrent state
  // is a token hash chain. Continued execution detects mismatched checkpoint
  // bytes; Validate checks metadata and load completeness, not row contents.
  void Append(Slot&, std::span<const Token> target,
              std::span<const Token> draft);
  [[nodiscard]] std::uint64_t RecurrentHash(const Slot&) const;
  // Isolate host guard overhead and row-range tests without fixture mutation.
  void GuardRows(Slot&, ComponentId, Rows first, Rows end);
  void FailNextAllocation() noexcept;
  void FailNextTransfer() noexcept;
  // Window rows a continuation reads, from the ring; throws if any of them
  // were evicted or never loaded.
  [[nodiscard]] std::vector<Token> WindowTokens(const Slot&) const;
  [[nodiscard]] std::size_t Invalidations() const noexcept {
    return invalidations_.load(std::memory_order_relaxed);
  }
  // Prefill and restore costs the cache may plan with; none by default.
  std::optional<CostEstimate> cost;
  [[nodiscard]] std::optional<CostEstimate> Cost() const override {
    return cost;
  }

private:
  [[nodiscard]] Completion SubmitRead(const Slot&, Stream&,
                                      std::function<TransferResult()>);
  [[nodiscard]] Completion SubmitLoad(Slot&, Stream&,
                                      std::function<TransferResult()>);
  std::vector<ComponentDescriptor> components_;
  Rows ring_rows_{0};
  // Wide rows (row_bytes_ > sizeof(Token)) and their buffers' row capacity.
  std::size_t row_bytes_{sizeof(Token)};
  Rows max_rows_{0};
  bool private_state_{true};
  std::atomic<bool> fail_allocation_{false};
  std::atomic<bool> fail_transfer_{false};
  std::atomic<std::size_t> invalidations_{};
  Rows prefill_pass_rows_{2048};
  bool grid_on_pass_ends_{false};
  Rows capture_margin_{0};
};

}  // namespace gufo::cache::testing

#endif
