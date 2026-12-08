#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_CONTINUATION_ADAPTER_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_CONTINUATION_ADAPTER_HPP_

#include <gufo/ext/adapter.hpp>
#include <gufo/ext/transfer_pool.hpp>

#include "src/families/qwen/qwen4exp_engine/continuation_layout.hpp"
#include "src/families/qwen/qwen4exp_engine/engine.hpp"

namespace gufo::mem {
class PagePark;
class Region;
}  // namespace gufo::mem

namespace gufo::models::qwen4exp {

// The caller supplies the complete artifact/tokenizer/template identity. The
// adapter adds its state ABI, context and execution policy. Slots own public
// model sessions, so the runner uses the same Sync/Decode API as legacy
// serving.
class ContinuationAdapter final : public cache::Adapter {
public:
  ContinuationAdapter(std::shared_ptr<Model>, core::SessionMode,
                      std::uint32_t context, cache::Identity);
  ~ContinuationAdapter() override;
  /// Bytes of one full-context checkpoint for `model` under `mode` and
  /// `context`, used to budget the automatic prompt cache beside a streamed
  /// expert cache.
  [[nodiscard]] static std::size_t FullContextBackingBytes(
      const Model& model, core::SessionMode mode, std::uint32_t context);
  [[nodiscard]] Session& GetSession(cache::Slot&);
  // Capture synchronously while the coherent boundary is exposed; settle
  // all transfers before the callback returns and the shared arena is reused.
  // The callback receives the index of each ascending boundary in turn.
  void PrefillThrough(cache::Slot&, std::span<const std::int32_t>,
                      std::span<const std::uint32_t> boundaries,
                      const std::function<void(std::size_t)>&,
                      std::span<const std::int32_t> next = {});
  [[nodiscard]] std::vector<ContinuationBackingClass> BackingPlan(
      std::size_t ram_bytes) const override {
    return layout_.BackingPlan(ram_bytes, model_->DecodeConcurrency());
  }
  [[nodiscard]] std::optional<cache::CostEstimate> Cost() const override;
  [[nodiscard]] cache::Capabilities GetCapabilities() const override;
  [[nodiscard]] std::span<const cache::ComponentDescriptor> Components()
      const override;
  [[nodiscard]] cache::Identity CompatibilityIdentity() const override;
  [[nodiscard]] std::unique_ptr<cache::Slot> CreateSlot(
      cache::MutationGuard&) override;
  [[nodiscard]] std::vector<cache::ComponentPosition> Positions(
      const cache::Slot&) const override;
  [[nodiscard]] std::vector<cache::Rows> PlanPrefill(
      const cache::Slot&, cache::Rows first, cache::Rows end) const override;
  [[nodiscard]] std::vector<cache::ComponentPosition>
  PrefillCheckpointPositions(const cache::Slot&, cache::Rows) const override;
  void BeginRestore(cache::Slot&,
                    std::span<const cache::ComponentPosition>) override;
  // K/V rows whose pages the cache shares are restored by mapping those
  // pages into the session: whole pages only, the rest is loaded.
  [[nodiscard]] std::vector<cache::RestoredRows> BeginSharedRestore(
      cache::Slot&, std::span<const cache::ComponentPosition>,
      std::span<const cache::RestoreSource>) override;
  [[nodiscard]] cache::Completion CapturePrivate(const cache::Slot&,
                                                 cache::ComponentId,
                                                 std::span<std::byte>,
                                                 cache::Stream&) override;
  [[nodiscard]] cache::Completion CapturePrivatePiece(const cache::Slot&,
                                                      cache::ComponentId,
                                                      std::size_t,
                                                      std::span<std::byte>,
                                                      cache::Stream&) override;
  [[nodiscard]] cache::Completion LoadPrivate(cache::Slot&, cache::ComponentId,
                                              std::span<const std::byte>,
                                              cache::Stream&) override;
  [[nodiscard]] cache::Completion LoadPrivatePiece(cache::Slot&,
                                                   cache::ComponentId,
                                                   std::size_t,
                                                   std::span<const std::byte>,
                                                   cache::Stream&) override;
  [[nodiscard]] cache::Completion CopyRowsOut(
      const cache::Slot&, cache::ComponentId, cache::Rows first,
      cache::Rows end, std::span<std::byte>, cache::Stream&) override;
  [[nodiscard]] std::span<const std::byte> BorrowRowsView(
      const cache::Slot&, cache::ComponentId, cache::Rows,
      cache::Rows) const override;
  [[nodiscard]] cache::Completion CopyRowsIn(cache::Slot&, cache::ComponentId,
                                             cache::Rows first, cache::Rows end,
                                             std::span<const std::byte>,
                                             cache::Stream&) override;
  [[nodiscard]] bool Validate(
      cache::Slot&, std::span<const cache::ComponentPosition>) override;
  [[nodiscard]] bool Invalidate(cache::Slot&) noexcept override;

private:
  class State;
  struct Region;
  [[nodiscard]] State& As(cache::Slot&) const;
  [[nodiscard]] const State& As(const cache::Slot&) const;
  [[nodiscard]] const ContinuationComponent& Component(
      cache::ComponentId) const;
  [[nodiscard]] Region PrivateRegion(State&, const ContinuationComponent&,
                                     bool loading) const;
  [[nodiscard]] void* RowData(State&, const ContinuationComponent&) const;
  // The demand-mapped region that holds a K/V component's rows, or null.
  [[nodiscard]] gufo::mem::Region* KvRegion(State&,
                                            const ContinuationComponent&) const;
  void CopyNativeKeys(const rocm::Session&, const ContinuationComponent&,
                      cache::Rows first, cache::Rows end, std::span<std::byte>,
                      gufo::hip::TransferStream&) const;
  [[nodiscard]] cache::Completion Transfer(
      State&, bool load, cache::Stream&,
      const std::function<void(gufo::hip::TransferStream&)>&);
  std::shared_ptr<Model> model_;
  core::SessionMode mode_;
  std::uint32_t context_;
  ContinuationLayout layout_;
  std::vector<cache::ComponentDescriptor> descriptors_;
  cache::Identity identity_;
  // Where the cache keeps the session pages it shares; null where it copies.
  std::shared_ptr<gufo::mem::PagePark> park_;
};
}  // namespace gufo::models::qwen4exp
#endif
