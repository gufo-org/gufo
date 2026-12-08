#ifndef GUFO_STORAGE_EXPERT_CACHE_MANAGER_HPP_
#define GUFO_STORAGE_EXPERT_CACHE_MANAGER_HPP_

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/runtime/hip/moe_cache/cache_policy.hpp"

namespace gufo::storage {
class SsdStats;

/// Model-agnostic file range for one routed expert tensor (gate, up, or down).
struct StreamedExpertSource {
  std::filesystem::path file_path;
  std::uint64_t file_offset{0};
  std::size_t expert_bytes{0};
};

/// Model-agnostic description of one transformer layer's streamed MoE weights.
struct StreamedLayerSpec {
  std::uint32_t layer_index{0};
  std::uint32_t num_experts{0};
  bool experts_streamed{false};
  std::array<StreamedExpertSource, 3> expert_sources{};
};

/// Allocated device-mapped arenas and slot capacity for one streamed layer.
struct StreamedLayerView {
  std::uint32_t layer_index{0};
  std::uint32_t expert_cache_slots{0};
  bool experts_streamed{false};
  std::array<StreamedExpertSource, 3> expert_sources{};
  std::array<void*, 3> device_arenas{};
};

/// Per-layer packed GTT slots for the three routed expert matrices. An
/// expert's slot is exactly expert_bytes long; SsdBatchReader handles file and
/// destination sub-page alignment without changing the HIP weight layout.
class ExpertCacheManager {
public:
  static constexpr std::size_t kSharedScratchBufferCount = 32;
  // A bounded prefetch horizon needs more than two outstanding layers; the
  // three-tier reader still prioritizes demand and Room reads.
  static constexpr std::size_t kSpeculativeTransactionCap = 8;

  using VictimPolicy = ExpertCacheVictimPolicy;

  /// Canonical CLI spelling: lru, hotness, or decayed.
  [[nodiscard]] static constexpr std::optional<VictimPolicy> ParseVictimPolicy(
      std::string_view name) noexcept {
    return ParseExpertCacheVictimPolicy(name);
  }

  struct WarmupResult {
    std::uint64_t bytes_read{0};
    std::chrono::nanoseconds elapsed{0};
  };

  /// Optional demand-resolve telemetry. Each cold demand read's count and
  /// bytes are attributed to the expert's first routed occurrence within the
  /// window; each late prefetch join charges its observed join wall time to
  /// the same row; this call's demand-batch wall time is distributed across
  /// rows proportional to this call's cold bytes only. The row spans are
  /// accumulators: callers pass spans shared across layers.
  struct ExpertResolveTelemetry {
    std::uint32_t rows{0};
    std::span<std::uint64_t> row_cold_experts{};
    std::span<std::uint64_t> row_cold_bytes{};
    std::span<std::uint64_t> row_late_join_nanoseconds{};
    std::span<std::uint64_t> row_demand_read_nanoseconds{};
    std::uint64_t demand_read_nanoseconds{0};
  };

  ~ExpertCacheManager();
  ExpertCacheManager(const ExpertCacheManager&) = delete;
  ExpertCacheManager& operator=(const ExpertCacheManager&) = delete;

  /// When `scale_slot_profile` is set, `slot_profile` is rescaled to the
  /// budget-derived total slot count; if the requested floor cannot fit, the
  /// cache falls back to the uniform allocation.
  [[nodiscard]] static std::unique_ptr<ExpertCacheManager> Create(
      std::span<const StreamedLayerSpec> layers, std::size_t budget_bytes,
      std::uint32_t experts_used, std::uint32_t num_experts,
      std::span<std::int32_t> expert_id_to_slot,
      std::string* error_msg = nullptr, SsdStats* stats = nullptr,
      float cache_prior_bias = 0.0F,
      VictimPolicy victim_policy = VictimPolicy::kLru,
      std::uint32_t hotness_decay_tokens = 1024,
      std::span<const std::uint32_t> slot_profile = {},
      bool scale_slot_profile = false,
      std::span<const SlotMarginalCurve> demand_curves = {});

  /// Scales a non-uniform slot profile to exactly `total_slots` while keeping
  /// the floor and `cap`. With a per-layer `demand_curves` table the allocation
  /// is a deterministic greedy marginal water-filling: each extra slot goes to
  /// the layer with the largest measured cold-miss reduction, tie-broken by
  /// layer index. Slots below a curve's first measured point are filled first,
  /// keeping the allocation monotone in the budget and inside the calibrated
  /// range; residual slots spill round-robin toward `cap` once every curve
  /// saturates. Without curves the historical linear scaling above
  /// `floor` is retained. A zero entry is a dense layer and stays zero.
  /// Returns an empty vector when the profile is invalid or `total_slots`
  /// cannot fit the requested floor/cap; callers then fall back to the uniform
  /// allocation.
  [[nodiscard]] static std::vector<std::uint32_t> ScaleSlotProfile(
      std::span<const std::uint32_t> slot_profile, std::uint32_t total_slots,
      std::uint32_t floor, std::uint32_t cap,
      std::span<const SlotMarginalCurve> demand_curves = {});

  /// Resolves a slot profile name (`""` or `"uniform"`, `"skewed"`, or a JSON
  /// profile path containing a `"slots"` array) for `layers` streamed layers.
  [[nodiscard]] static bool ResolveSlotProfile(
      std::string_view name, std::size_t layers,
      std::span<const std::uint32_t> default_skewed_profile,
      std::vector<std::uint32_t>* profile, std::string* error_msg = nullptr);

  /// One token-prior entry considered by eviction (newest has the largest
  /// `last_used`). Exposed so the deterministic unit test can verify that the
  /// manager retains the newest partition rather than erasing it.
  struct TokenPriorEvictionEntry {
    std::int32_t token{0};
    std::uint64_t last_used{0};
  };
  /// Returns the `target` newest tokens from `entries`.
  [[nodiscard]] static std::vector<std::int32_t> RetainedTokenPriors(
      std::span<const TokenPriorEvictionEntry> entries, std::size_t target);

  [[nodiscard]] const std::vector<StreamedLayerView>& layer_views()
      const noexcept;
  [[nodiscard]] std::uint32_t slots_per_layer() const noexcept;
  [[nodiscard]] std::uint32_t slots_for_layer(
      std::uint32_t layer) const noexcept;
  [[nodiscard]] std::size_t layer_count() const noexcept;
  [[nodiscard]] std::uint32_t demand_slots_available(
      std::uint32_t layer) const noexcept;
  [[nodiscard]] std::uint32_t room_slots_available(
      std::uint32_t layer) const noexcept;
  [[nodiscard]] std::size_t allocated_bytes() const noexcept;
  [[nodiscard]] static std::size_t SharedScratchBytes(
      std::span<const StreamedLayerSpec> layers);
  [[nodiscard]] bool Prewarm(WarmupResult* result,
                             std::string* error_msg = nullptr);
  void FinishAllPrefetch() noexcept;

  /// Starts a bounded asynchronous prefetch without evicting any slot it
  /// reserves. A second prefetch for the same layer is ignored while its
  /// current prediction batch still owns slots. Speculative transactions are
  /// globally capped; non-speculative Room reads use their higher-priority
  /// background lane and are not counted against that cap.
  [[nodiscard]] bool Prefetch(std::uint32_t layer,
                              std::span<const std::int32_t> expert_ids,
                              std::size_t max_slots,
                              std::string* error_msg = nullptr,
                              bool prefill = false, bool speculative = false);
  [[nodiscard]] bool PrefetchTokenPriors(std::uint32_t layer,
                                         std::span<const std::int32_t> tokens,
                                         std::size_t max_slots,
                                         std::string* error_msg = nullptr,
                                         bool prefill = false,
                                         bool speculative = true);
  void RecordTokenRouting(std::uint32_t layer,
                          std::span<const std::int32_t> tokens,
                          std::span<const std::int32_t> expert_ids);
  [[nodiscard]] bool PinDesk(std::uint32_t layer,
                             std::span<const std::int32_t> expert_ids,
                             std::span<std::int32_t> slot_ids,
                             std::string* error_msg = nullptr,
                             bool prefill = false);
  void ReleaseDesk(std::uint32_t layer,
                   std::span<const std::int32_t> expert_ids) noexcept;
  void FinishPrefetch(std::uint32_t layer) noexcept;

  /// Ensures the selected experts are resident and pinned, then writes their
  /// slot IDs to `slot_ids`. Release after the layer's HIP MoE work completes.
  [[nodiscard]] bool Resolve(
      std::uint32_t layer, std::span<const std::int32_t> expert_ids,
      std::span<std::int32_t> slot_ids, std::string* error_msg = nullptr,
      std::span<const std::int32_t> future_expert_ids = {},
      std::uint64_t* bytes_read = nullptr, bool record_stats = true,
      bool prefill = false, bool record_demand_stats = true,
      std::uint32_t routed_tokens = 0, bool count_route_hotness = true,
      ExpertResolveTelemetry* telemetry = nullptr);
  void Release(std::uint32_t layer) noexcept;

private:
  struct Impl;
  ExpertCacheManager();
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::storage

#endif  // GUFO_STORAGE_EXPERT_CACHE_MANAGER_HPP_
