// Gufo component-cache adapter for NemoChonk: checkpoint capture and restore
// of a session's state (see nemochonk_state_layout.hpp for the components).
#pragma once

#include <atomic>
#include <functional>
#include <gufo/ext/adapter.hpp>
#include <memory>
#include <mutex>
#include <span>
#include <vector>

#include "src/models/nemochonk_nano/nemochonk_engine.hpp"
#include "src/models/nemochonk_nano/nemochonk_state_layout.hpp"
#include "src/models/nemochonk_nano/text/nemochonk_copy_views.hpp"

namespace gufo::models::nemochonk {

/// The engine and the lock that serializes its calls. Engine calls are not
/// thread-safe: the runner takes `mutex` around every one (releasing it
/// during a prefill yield), and the adapter around the region work of
/// restores, resets and session creation. Nothing calls into the cache
/// (MutationGuard) while holding it.
struct EngineAccess {
  std::unique_ptr<Engine> engine;
  std::mutex mutex;
};

class NemoChonkCacheAdapter;

/// One execution slot: owns a Session and the state of an in-progress
/// restore.
class NemoChonkSlot final : public cache::Slot {
public:
  NemoChonkSlot(NemoChonkCacheAdapter& adapter, cache::MutationGuard& guard,
                std::unique_ptr<Session> session);
  ~NemoChonkSlot() override;
  [[nodiscard]] bool IsValid() const noexcept override {
    return !restoring && !failed;
  }
  [[nodiscard]] Session& session() { return *session_; }
  [[nodiscard]] const Session& session() const { return *session_; }
  /// Announces a write of rows [first, end) to the cache (every row
  /// component). Call before the engine call that writes them, without the
  /// engine lock.
  void BeforeWrite(std::size_t first, std::size_t end);

  /// The session's logits buffer holds the logits of its last token.
  bool has_logits{false};

  /// The prompt views of the slot's request (context copies; null: none).
  void SetCopyViews(std::shared_ptr<const ::nemochonk::text::CopyViews> v) {
    const std::lock_guard lock(views_mutex_);
    views_ = std::move(v);
  }
  [[nodiscard]] std::shared_ptr<const ::nemochonk::text::CopyViews> copy_views()
      const {
    const std::lock_guard lock(views_mutex_);
    return views_;
  }

private:
  friend class NemoChonkCacheAdapter;
  void GuardAll();             // BeforeOverwrite for every row, whole context
  void ReleaseAll() noexcept;  // BeforeRelease likewise

  NemoChonkCacheAdapter& adapter_;
  cache::MutationGuard& guard_;
  std::unique_ptr<Session> session_;
  /// During PrefillThrough's consumer: the in-pass checkpoint the cache reads
  /// as this slot's state (rows below its position are the session's).
  const Engine::PrefillCheckpoint* boundary{nullptr};
  bool restoring{false};
  std::atomic<bool> failed{false};
  std::mutex restore_mutex;
  std::vector<cache::ComponentPosition> expected;
  std::vector<std::vector<std::pair<std::size_t, std::size_t>>> coverage;
  StateMeta meta{};
  mutable std::mutex views_mutex_;
  std::shared_ptr<const ::nemochonk::text::CopyViews> views_;
};

class NemoChonkCacheAdapter final : public cache::Adapter {
public:
  /// `identity`: canonical bytes covering weights, tokenizer and template,
  /// state ABI and layout (runner.cpp builds it). `durable`: the identity is
  /// stable across processes, so checkpoints may be persisted.
  NemoChonkCacheAdapter(std::shared_ptr<EngineAccess> access,
                        cache::Identity identity, bool durable);

  [[nodiscard]] NemoChonkSlot& AsSlot(cache::Slot&) const;
  [[nodiscard]] const StateLayout& layout() const { return layout_; }
  [[nodiscard]] EngineAccess& access() const { return *access_; }

  [[nodiscard]] std::vector<cache::BackingClass> BackingPlan(
      std::size_t ram) const override {
    return layout_.BackingPlan(ram);
  }
  [[nodiscard]] cache::Capabilities GetCapabilities() const override {
    return {.continuation = true, .persistent_encoding = durable_};
  }
  [[nodiscard]] std::span<const cache::ComponentDescriptor> Components()
      const override {
    return descriptors_;
  }
  [[nodiscard]] cache::Identity CompatibilityIdentity() const override {
    return identity_;
  }
  [[nodiscard]] std::unique_ptr<cache::Slot> CreateSlot(
      cache::MutationGuard&) override;
  [[nodiscard]] std::vector<cache::ComponentPosition> Positions(
      const cache::Slot&) const override;
  [[nodiscard]] std::vector<cache::Rows> PlanPrefill(
      const cache::Slot&, cache::Rows first, cache::Rows end) const override;
  [[nodiscard]] std::vector<cache::ComponentPosition>
  PrefillCheckpointPositions(const cache::Slot&,
                             cache::Rows boundary) const override;
  /// Engine::PrefillThrough on the slot's session, exposing each boundary
  /// as the slot's state while `consume(index)` reads it. Engine lock held
  /// by the caller.
  void PrefillThrough(cache::Slot&, std::span<const std::int32_t> tokens,
                      bool logits, std::span<const std::size_t> boundaries,
                      const std::function<void(std::size_t)>& consume,
                      const PrefillYield* yield = nullptr) const;
  void BeginRestore(cache::Slot&,
                    std::span<const cache::ComponentPosition>) override;
  [[nodiscard]] cache::Completion CapturePrivate(const cache::Slot&,
                                                 cache::ComponentId,
                                                 std::span<std::byte>,
                                                 cache::Stream&) override;
  [[nodiscard]] cache::Completion CapturePrivatePiece(const cache::Slot&,
                                                      cache::ComponentId,
                                                      std::size_t,
                                                      std::span<std::byte>,
                                                      cache::Stream&) override;
  [[nodiscard]] cache::Completion CopyRowsOut(const cache::Slot&,
                                              cache::ComponentId, cache::Rows,
                                              cache::Rows, std::span<std::byte>,
                                              cache::Stream&) override;
  [[nodiscard]] std::span<const std::byte> BorrowRowsView(
      const cache::Slot&, cache::ComponentId, cache::Rows,
      cache::Rows) const override;
  [[nodiscard]] cache::Completion CopyRowsIn(cache::Slot&, cache::ComponentId,
                                             cache::Rows, cache::Rows,
                                             std::span<const std::byte>,
                                             cache::Stream&) override;
  [[nodiscard]] cache::Completion LoadPrivate(cache::Slot&, cache::ComponentId,
                                              std::span<const std::byte>,
                                              cache::Stream&) override;
  [[nodiscard]] cache::Completion LoadPrivatePiece(cache::Slot&,
                                                   cache::ComponentId,
                                                   std::size_t,
                                                   std::span<const std::byte>,
                                                   cache::Stream&) override;
  [[nodiscard]] bool Validate(
      cache::Slot&, std::span<const cache::ComponentPosition>) override;
  /// Checked reset for selection changes. Propagates device failures.
  void ResetSlot(cache::Slot&);
  [[nodiscard]] bool Invalidate(cache::Slot&) noexcept override;

private:
  friend class NemoChonkSlot;
  void CapturePrivateInto(const NemoChonkSlot&, const StateComponent&,
                          std::size_t offset, std::span<std::byte>,
                          hip::TransferStream* transfer) const;
  /// Waits for the engine's queued work (captures read what it wrote).
  void SettleEngine() const;
  std::shared_ptr<EngineAccess> access_;
  StateLayout layout_;
  std::vector<cache::ComponentDescriptor> descriptors_;
  cache::Identity identity_;
  bool durable_;
};

}  // namespace gufo::models::nemochonk
