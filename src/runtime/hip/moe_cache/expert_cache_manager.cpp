#include "src/runtime/hip/moe_cache/expert_cache_manager.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <future>
#include <gufo/ext/json.hpp>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "src/runtime/hip/moe_cache/ssd_batch_reader.hpp"
#include "src/runtime/hip/moe_cache/ssd_stats.hpp"

namespace gufo::storage {
namespace {

constexpr std::size_t kTailMargin = 4096;
constexpr std::uint32_t kAdaptiveSlotFloor = 128;
// Three GGUF shards leave ~11 workers per shard, enough to saturate the
// shared 32-buffer scratch pool without oversubscribing the CPU.
constexpr std::size_t kReaderThreads = 32;
constexpr std::size_t kReaderInflight = 32;

enum class SlotState : std::uint8_t {
  kFree,
  kInFlightPinned,
  kReadyPinned,
  kCachedUnpinned,
};

struct Slot {
  std::atomic<SlotState> state{SlotState::kFree};
  std::atomic<std::uint32_t> pin_refcount{0};
  std::atomic<std::uint32_t> pending_reads{0};
  std::atomic<bool> read_failed{false};
  std::int32_t expert_id{-1};
  std::uint64_t last_used{0};
  std::uint64_t generation{0};
  std::uint32_t future_uses{0};
  bool prefetch_pinned{false};
  bool prefetch_origin{false};
  bool desk_reserved{false};
};

struct SpeculativeTransaction {
  std::size_t pending_jobs{0};
  bool submission_finished{false};
  bool credit_held{false};
  bool released{false};
};

struct PrefetchJob {
  std::shared_future<SsdReadBatchResult> result;
  SsdBatchReader* reader{nullptr};
  SsdBatchReader::BatchId batch_id{0};
  std::vector<std::uint32_t> slots;
  std::vector<std::uint64_t> generations;
  bool prefill{false};
  bool promoted{false};
  bool finalized{false};
  std::shared_ptr<SpeculativeTransaction> transaction;
};

struct TokenPrior {
  std::vector<std::int32_t> experts;
  std::uint64_t last_used{0};
};

struct CacheLayer {
  StreamedLayerView view;
  std::uint32_t num_experts{0};
  std::uint32_t slots{0};
  std::unique_ptr<Slot[]> slot_state;
  std::array<void*, 3> host_arenas{};
  std::array<void*, 3> device_arenas{};
  std::array<std::size_t, 3> expert_bytes{};
  std::vector<std::uint64_t> route_hotness;
  std::vector<float> prior_score;
  std::vector<std::uint32_t> pinned_slots;
  std::vector<std::uint32_t> prefetch_slots;
  std::vector<std::shared_ptr<PrefetchJob>> prefetch_jobs;
  std::shared_ptr<SpeculativeTransaction> speculative_transaction;
  std::unordered_map<std::int32_t, TokenPrior> token_priors;
  std::uint64_t prior_clock{0};
  std::uint64_t use_counter{0};
  std::uint64_t route_tokens_since_decay{0};
  bool has_route_phase{false};
  bool last_route_was_prefill{false};

  ~CacheLayer() {
    for (void* arena : host_arenas) {
      if (arena != nullptr) {
        const hipError_t status = hipHostFree(arena);
        if (status != hipSuccess)
          std::fprintf(stderr, "expert cache hipHostFree failed: %s\n",
                       hipGetErrorString(status));
      }
    }
  }
};

void SetError(std::string* error_msg, std::string message) {
  if (error_msg != nullptr)
    *error_msg = std::move(message);
}

}  // namespace

struct ExpertCacheManager::Impl {
  std::vector<StreamedLayerView> views;
  std::vector<std::unique_ptr<CacheLayer>> caches;
  std::span<std::int32_t> expert_id_to_slot;
  std::uint32_t num_experts{0};
  std::uint32_t experts_used{0};
  std::uint32_t slots_per_layer{0};
  std::vector<std::uint32_t> layer_slots;
  std::size_t allocated_bytes{0};
  std::size_t max_expert_bytes{0};
  std::size_t reader_count{1};
  std::size_t pending_speculative_transactions{0};
  std::shared_ptr<SsdScratchPool> scratch_pool;
  std::map<std::filesystem::path, std::unique_ptr<SsdBatchReader>> readers;
  std::mutex mutex;
  SsdStats* stats{nullptr};
  float cache_prior_bias{0.0F};
  ExpertCacheManager::VictimPolicy victim_policy{
      ExpertCacheManager::VictimPolicy::kLru};
  std::uint32_t hotness_decay_tokens{1024};

  void MaybeReleaseSpeculativeTransaction(
      CacheLayer& cache,
      const std::shared_ptr<SpeculativeTransaction>& transaction) noexcept {
    if (transaction == nullptr || transaction->released ||
        !transaction->submission_finished || transaction->pending_jobs != 0)
      return;
    if (transaction->credit_held) {
      if (pending_speculative_transactions != 0)
        --pending_speculative_transactions;
      transaction->credit_held = false;
    }
    transaction->released = true;
    if (cache.speculative_transaction == transaction)
      cache.speculative_transaction.reset();
  }

  void RetireSpeculativeTransaction(CacheLayer& cache) noexcept {
    const auto transaction = cache.speculative_transaction;
    if (transaction == nullptr || transaction->released)
      return;
    if (transaction->credit_held) {
      if (pending_speculative_transactions != 0)
        --pending_speculative_transactions;
      transaction->credit_held = false;
    }
    transaction->released = true;
    cache.speculative_transaction.reset();
  }

  [[nodiscard]] std::int32_t& Mapping(std::uint32_t layer,
                                      std::uint32_t expert) {
    return expert_id_to_slot[static_cast<std::size_t>(layer) * num_experts +
                             expert];
  }

  [[nodiscard]] std::int32_t ChooseVictim(CacheLayer& cache) const {
    std::int32_t victim = -1;
    std::int32_t protected_victim = -1;
    for (std::uint32_t slot = 0; slot < cache.slots; ++slot) {
      Slot& candidate = cache.slot_state[slot];
      const auto state = candidate.state.load(std::memory_order_acquire);
      if (state == SlotState::kFree)
        return static_cast<std::int32_t>(slot);
      if (state != SlotState::kCachedUnpinned ||
          candidate.pin_refcount.load(std::memory_order_acquire) != 0 ||
          candidate.desk_reserved)
        continue;
      auto less_valuable = [&](std::int32_t previous) {
        const Slot& current =
            cache.slot_state[static_cast<std::size_t>(previous)];
        if (candidate.future_uses != current.future_uses)
          return candidate.future_uses < current.future_uses;
        const double candidate_hotness =
            victim_policy == ExpertCacheManager::VictimPolicy::kLru
                ? 0.0
                : static_cast<double>(cache.route_hotness[candidate.expert_id]);
        const double current_hotness =
            victim_policy == ExpertCacheManager::VictimPolicy::kLru
                ? 0.0
                : static_cast<double>(cache.route_hotness[current.expert_id]);
        const double hot =
            candidate_hotness +
            cache_prior_bias * cache.prior_score[candidate.expert_id];
        const double current_hot =
            current_hotness +
            cache_prior_bias * cache.prior_score[current.expert_id];
        return hot < current_hot ||
               (hot == current_hot && candidate.last_used < current.last_used);
      };
      if (candidate.future_uses != 0) {
        if (protected_victim < 0 || less_valuable(protected_victim))
          protected_victim = static_cast<std::int32_t>(slot);
        continue;
      }
      if (victim < 0) {
        victim = static_cast<std::int32_t>(slot);
        continue;
      }
      if (less_valuable(victim))
        victim = static_cast<std::int32_t>(slot);
    }
    return victim >= 0 ? victim : protected_victim;
  }

  void ReleaseLocked(CacheLayer& cache) noexcept {
    for (std::uint32_t slot_id : cache.pinned_slots) {
      Slot& slot = cache.slot_state[slot_id];
      const auto previous =
          slot.pin_refcount.fetch_sub(1, std::memory_order_acq_rel);
      if (previous == 1)
        slot.state.store(SlotState::kCachedUnpinned, std::memory_order_release);
    }
    cache.pinned_slots.clear();
  }

  void Rollback(CacheLayer& cache,
                std::span<const std::uint32_t> newly_reserved) noexcept {
    ReleaseLocked(cache);
    for (std::uint32_t slot_id : newly_reserved) {
      Slot& slot = cache.slot_state[slot_id];
      if (slot.expert_id >= 0 &&
          Mapping(cache.view.layer_index,
                  static_cast<std::uint32_t>(slot.expert_id)) ==
              static_cast<std::int32_t>(slot_id)) {
        Mapping(cache.view.layer_index,
                static_cast<std::uint32_t>(slot.expert_id)) = -1;
      }
      slot.expert_id = -1;
      slot.pin_refcount.store(0, std::memory_order_release);
      slot.state.store(SlotState::kFree, std::memory_order_release);
    }
  }

  SsdBatchReader* Reader(const std::filesystem::path& path,
                         std::string* error_msg) {
    auto found = readers.find(path);
    if (found != readers.end())
      return found->second.get();
    try {
      SsdBatchReader::Options options;
      options.io_threads = std::max<std::size_t>(
          1, (kReaderThreads + reader_count - 1) / reader_count);
      options.max_inflight_reads = std::max<std::size_t>(1, kReaderInflight);
      if (max_expert_bytes > (std::numeric_limits<std::size_t>::max() -
                              2 * SsdBatchReader::Alignment()) /
                                 2) {
        throw std::overflow_error("coalesced expert scratch size overflows");
      }
      options.max_scratch_bytes = std::max<std::size_t>(
          2 * max_expert_bytes + 2 * SsdBatchReader::Alignment(), 4096);
      options.scratch_pool = scratch_pool;
      auto reader = std::make_unique<SsdBatchReader>(path, options);
      auto* raw = reader.get();
      readers.emplace(path, std::move(reader));
      return raw;
    } catch (const std::exception& error) {
      SetError(error_msg, "opening expert shard reader failed: " +
                              std::string(error.what()));
      return nullptr;
    }
  }

  bool FinishPrefetchJob(CacheLayer& cache,
                         const std::shared_ptr<PrefetchJob>& job, bool wait) {
    if (job->finalized)
      return true;
    if (!wait && job->result.wait_for(std::chrono::nanoseconds{0}) !=
                     std::future_status::ready) {
      return false;
    }
    if (wait)
      job->result.wait();

    SsdReadBatchResult result;
    bool got_result = true;
    try {
      result = job->result.get();
    } catch (...) {
      got_result = false;
    }
    std::uint64_t transferred = 0;
    if (got_result) {
      transferred = result.bytes_read;
      if (stats != nullptr)
        stats->RecordStorageRead(transferred, result.elapsed, job->prefill,
                                 !job->promoted);
    }

    for (std::size_t i = 0; i < job->slots.size(); ++i) {
      const std::uint32_t slot_id = job->slots[i];
      Slot& slot = cache.slot_state[slot_id];
      if (slot.generation != job->generations[i])
        continue;
      if (!got_result || i >= result.requests.size() ||
          !result.requests[i].completed) {
        slot.read_failed.store(true, std::memory_order_release);
      }
      const std::uint32_t pending =
          slot.pending_reads.fetch_sub(1, std::memory_order_acq_rel);
      if (pending != 1)
        continue;
      if (slot.read_failed.load(std::memory_order_acquire)) {
        if (slot.expert_id >= 0 &&
            Mapping(cache.view.layer_index,
                    static_cast<std::uint32_t>(slot.expert_id)) ==
                static_cast<std::int32_t>(slot_id)) {
          Mapping(cache.view.layer_index,
                  static_cast<std::uint32_t>(slot.expert_id)) = -1;
        }
        slot.expert_id = -1;
        slot.prefetch_pinned = false;
        slot.prefetch_origin = false;
        slot.pin_refcount.store(0, std::memory_order_release);
        slot.state.store(SlotState::kFree, std::memory_order_release);
      } else if (slot.prefetch_pinned) {
        slot.state.store(SlotState::kReadyPinned, std::memory_order_release);
      } else {
        slot.prefetch_origin = false;
        slot.pin_refcount.store(0, std::memory_order_release);
        slot.state.store(SlotState::kCachedUnpinned, std::memory_order_release);
      }
    }
    job->finalized = true;
    if (job->transaction != nullptr) {
      if (job->transaction->pending_jobs != 0)
        --job->transaction->pending_jobs;
      MaybeReleaseSpeculativeTransaction(cache, job->transaction);
    }
    return true;
  }

  void ReapPrefetchJobs(CacheLayer& cache) {
    for (const auto& job : cache.prefetch_jobs)
      (void)FinishPrefetchJob(cache, job, false);
    std::erase_if(cache.prefetch_jobs,
                  [](const auto& job) { return job->finalized; });
    std::erase_if(cache.prefetch_slots, [&](std::uint32_t slot_id) {
      const Slot& slot = cache.slot_state[slot_id];
      return !slot.prefetch_pinned &&
             slot.state.load(std::memory_order_acquire) !=
                 SlotState::kInFlightPinned;
    });
  }

  void DrainPrefetch() {
    const std::lock_guard<std::mutex> lock(mutex);
    for (auto& cache_ptr : caches) {
      if (cache_ptr == nullptr)
        continue;
      CacheLayer& cache = *cache_ptr;
      for (const auto& job : cache.prefetch_jobs)
        (void)FinishPrefetchJob(cache, job, true);
      cache.prefetch_jobs.clear();
    }
  }
};

ExpertCacheManager::ExpertCacheManager() : impl_(std::make_unique<Impl>()) {}
ExpertCacheManager::~ExpertCacheManager() {
  if (impl_ != nullptr)
    impl_->DrainPrefetch();
}

namespace {

/// Exact rational miss rate in milli-percent, clamped at zero.
struct SlotRateRatio {
  std::int64_t numerator;
  std::int64_t denominator;
};

SlotRateRatio SlotRateAt(const SlotMarginalCurve& curve, std::uint32_t slots) {
  const SlotMarginalPoint* lo = &curve.first;
  const SlotMarginalPoint* hi = &curve.second;
  if (slots >= curve.second.slots) {
    lo = &curve.second;
    hi = &curve.third;
  }
  const std::int64_t span = static_cast<std::int64_t>(hi->slots) - lo->slots;
  if (span <= 0)
    return {0, 1};
  const std::int64_t numerator =
      static_cast<std::int64_t>(lo->rate_milli_percent) * span +
      (static_cast<std::int64_t>(hi->rate_milli_percent) -
       static_cast<std::int64_t>(lo->rate_milli_percent)) *
          (static_cast<std::int64_t>(slots) - lo->slots);
  if (numerator <= 0)
    return {0, 1};
  return {numerator, span};
}

/// Cold-miss reduction from adding one slot, as an exact ratio. Slots below a
/// curve's first measured point carry a priority tier so that no layer is left
/// under-calibrated while another layer is given slots inside its measured
/// range; this keeps allocations monotone in the budget and avoids
/// extrapolating a shallow segment into a region the data never covered.
struct SlotGain {
  bool below_first;
  std::int64_t numerator;
  std::int64_t denominator;
};

SlotGain SlotMarginalGain(const SlotMarginalCurve& curve, std::uint32_t slots) {
  const bool below_first = slots < curve.first.slots;
  const SlotRateRatio before = SlotRateAt(curve, slots);
  const SlotRateRatio after = SlotRateAt(curve, slots + 1);
  const std::int64_t numerator = before.numerator * after.denominator -
                                 after.numerator * before.denominator;
  if (numerator <= 0)
    return {below_first, below_first ? 1 : 0, 1};
  return {below_first, numerator, before.denominator * after.denominator};
}

bool SlotCurveValid(const SlotMarginalCurve& curve) {
  return curve.first.slots > 0 && curve.first.slots < curve.second.slots &&
         curve.second.slots < curve.third.slots &&
         curve.first.rate_milli_percent >= curve.second.rate_milli_percent &&
         curve.second.rate_milli_percent >= curve.third.rate_milli_percent;
}

}  // namespace

std::vector<std::uint32_t> ExpertCacheManager::ScaleSlotProfile(
    std::span<const std::uint32_t> slot_profile, std::uint32_t total_slots,
    std::uint32_t floor, std::uint32_t cap,
    std::span<const SlotMarginalCurve> demand_curves) {
  if (slot_profile.empty() || floor == 0 || cap < floor || total_slots == 0)
    return {};
  std::vector<std::uint32_t> scaled(slot_profile.size(), 0);
  std::size_t active = 0;
  std::uint64_t base_sum = 0;
  for (std::size_t layer = 0; layer < slot_profile.size(); ++layer) {
    const std::uint32_t slots = slot_profile[layer];
    if (slots == 0)
      continue;
    if (slots < floor || slots > cap)
      return {};
    scaled[layer] = slots;
    ++active;
    base_sum += slots;
  }
  if (active == 0)
    return {};
  if (base_sum == total_slots && demand_curves.empty())
    return scaled;

  const std::uint64_t floor_total = static_cast<std::uint64_t>(floor) * active;
  if (total_slots < floor_total ||
      total_slots > static_cast<std::uint64_t>(cap) * active) {
    return {};
  }
  const std::uint64_t target = total_slots;
  bool use_curves = demand_curves.size() == slot_profile.size();
  if (use_curves) {
    for (std::size_t layer = 0; layer < slot_profile.size(); ++layer) {
      if (scaled[layer] != 0 && !SlotCurveValid(demand_curves[layer])) {
        use_curves = false;
        break;
      }
    }
  }
  if (use_curves) {
    for (std::size_t layer = 0; layer < slot_profile.size(); ++layer) {
      if (scaled[layer] != 0)
        scaled[layer] = floor;
    }
    std::uint64_t assigned = floor_total;
    while (assigned < target) {
      std::size_t best = slot_profile.size();
      SlotGain best_gain{false, 0, 1};
      for (std::size_t layer = 0; layer < slot_profile.size(); ++layer) {
        if (scaled[layer] == 0 || scaled[layer] >= cap)
          continue;
        const SlotGain gain =
            SlotMarginalGain(demand_curves[layer], scaled[layer]);
        const bool better = best == slot_profile.size() ||
                            (gain.below_first != best_gain.below_first
                                 ? gain.below_first
                                 : gain.numerator * best_gain.denominator >
                                       best_gain.numerator * gain.denominator);
        if (better) {
          best = layer;
          best_gain = gain;
        }
      }
      if (best != slot_profile.size() &&
          (best_gain.below_first || best_gain.numerator > 0)) {
        ++scaled[best];
        ++assigned;
        continue;
      }
      // Every remaining layer is saturated or has no measured gain left:
      // spill the residual round-robin by layer index up to `cap`.
      bool progressed = false;
      for (std::size_t layer = 0;
           layer < slot_profile.size() && assigned < target; ++layer) {
        if (scaled[layer] == 0 || scaled[layer] >= cap)
          continue;
        ++scaled[layer];
        ++assigned;
        progressed = true;
      }
      if (!progressed)
        return {};
    }
    return scaled;
  }

  const std::uint64_t weight_sum = base_sum - floor_total;
  std::vector<std::uint64_t> remainders(slot_profile.size(), 0);
  std::uint64_t assigned = floor_total;
  for (std::size_t layer = 0; layer < slot_profile.size(); ++layer) {
    if (scaled[layer] == 0)
      continue;
    const std::uint64_t weight = weight_sum == 0 ? 1 : scaled[layer] - floor;
    const std::uint64_t numerator = (target - floor_total) * weight;
    const std::uint64_t denominator = weight_sum == 0 ? active : weight_sum;
    std::uint64_t extra = numerator / denominator;
    remainders[layer] = numerator % denominator;
    const std::uint64_t room = cap - floor;
    if (extra > room)
      extra = room;
    scaled[layer] = floor + static_cast<std::uint32_t>(extra);
    assigned += extra;
  }
  while (assigned < target) {
    std::size_t best = slot_profile.size();
    for (std::size_t layer = 0; layer < slot_profile.size(); ++layer) {
      if (scaled[layer] == 0 || scaled[layer] >= cap)
        continue;
      if (best == slot_profile.size() || remainders[layer] > remainders[best] ||
          (remainders[layer] == remainders[best] &&
           slot_profile[layer] > slot_profile[best])) {
        best = layer;
      }
    }
    if (best == slot_profile.size())
      return {};
    ++scaled[best];
    ++assigned;
    remainders[best] = 0;
  }
  return scaled;
}

std::vector<std::int32_t> ExpertCacheManager::RetainedTokenPriors(
    std::span<const TokenPriorEvictionEntry> entries, std::size_t target) {
  std::vector<std::int32_t> retained;
  if (target == 0 || entries.empty())
    return retained;
  target = std::min(target, entries.size());
  std::vector<std::size_t> order(entries.size());
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::nth_element(order.begin(), order.begin() + (order.size() - target),
                   order.end(), [&](std::size_t a, std::size_t b) {
                     return entries[a].last_used < entries[b].last_used;
                   });
  retained.reserve(target);
  for (auto it = order.end() - target; it != order.end(); ++it)
    retained.push_back(entries[*it].token);
  return retained;
}

bool ExpertCacheManager::ResolveSlotProfile(
    std::string_view name, std::size_t layers,
    std::span<const std::uint32_t> default_skewed_profile,
    std::vector<std::uint32_t>* profile, std::string* error_msg) {
  if (profile == nullptr) {
    SetError(error_msg, "cache slot profile output is null");
    return false;
  }
  profile->clear();
  if (name.empty() || name == "uniform")
    return true;
  if (name == "skewed") {
    if (layers != default_skewed_profile.size()) {
      SetError(error_msg, "skewed cache profile expects " +
                              std::to_string(default_skewed_profile.size()) +
                              " streamed layers");
      return false;
    }
    profile->assign(default_skewed_profile.begin(),
                    default_skewed_profile.end());
    return true;
  }
  const std::string path(name);
  std::ifstream input(path);
  if (!input) {
    SetError(error_msg, "cannot open cache slot profile: " + path);
    return false;
  }
  const std::string text((std::istreambuf_iterator<char>(input)),
                         std::istreambuf_iterator<char>());
  gufo::json::Value document;
  try {
    document = gufo::json::parse(text);
  } catch (const std::exception& error) {
    SetError(error_msg,
             "cannot parse cache slot profile " + path + ": " + error.what());
    return false;
  }
  const auto* slots = document.find("slots");
  if (slots == nullptr || !slots->is_array()) {
    SetError(error_msg, "cache slot profile has no slots array: " + path);
    return false;
  }
  for (const auto& item : slots->items()) {
    if (!item.is_number() || !std::isfinite(item.as_double()) ||
        item.as_double() < 0.0 ||
        item.as_double() != std::floor(item.as_double()) ||
        item.as_double() >
            static_cast<double>(std::numeric_limits<std::uint32_t>::max())) {
      SetError(
          error_msg,
          "cache slot profile slots must be non-negative integers: " + path);
      return false;
    }
    profile->push_back(static_cast<std::uint32_t>(item.as_double()));
  }
  if (profile->size() != layers) {
    SetError(error_msg, "cache slot profile must list exactly " +
                            std::to_string(layers) + " layers");
    return false;
  }
  return true;
}

std::unique_ptr<ExpertCacheManager> ExpertCacheManager::Create(
    std::span<const StreamedLayerSpec> layers, std::size_t budget_bytes,
    std::uint32_t experts_used, std::uint32_t num_experts,
    std::span<std::int32_t> expert_id_to_slot, std::string* error_msg,
    SsdStats* stats, float cache_prior_bias, VictimPolicy victim_policy,
    std::uint32_t hotness_decay_tokens,
    std::span<const std::uint32_t> slot_profile, bool scale_slot_profile,
    std::span<const SlotMarginalCurve> demand_curves) {
  auto manager = std::unique_ptr<ExpertCacheManager>(new ExpertCacheManager());
  auto& impl = *manager->impl_;
  impl.views.resize(layers.size());
  for (std::size_t i = 0; i < layers.size(); ++i) {
    impl.views[i] = StreamedLayerView{
        .layer_index = layers[i].layer_index,
        .expert_cache_slots = 0,
        .experts_streamed = layers[i].experts_streamed,
        .expert_sources = layers[i].expert_sources,
        .device_arenas = {},
    };
  }
  impl.caches.resize(layers.size());
  impl.num_experts = num_experts;
  impl.experts_used = experts_used;
  impl.expert_id_to_slot = expert_id_to_slot;
  impl.stats = stats;
  impl.cache_prior_bias = cache_prior_bias;
  impl.victim_policy = victim_policy;
  impl.hotness_decay_tokens = std::max(1U, hotness_decay_tokens);
  if (num_experts == 0 || experts_used == 0 || experts_used > num_experts ||
      layers.size() > std::numeric_limits<std::size_t>::max() / num_experts ||
      expert_id_to_slot.size() < layers.size() * num_experts) {
    SetError(error_msg, "expert cache mapping table has invalid dimensions");
    return nullptr;
  }
  std::fill_n(expert_id_to_slot.begin(), layers.size() * num_experts, -1);

  std::size_t bytes_per_all_layer_slot = 0;
  std::size_t tail_bytes = 0;
  std::size_t streamed_layers = 0;
  std::vector<std::size_t> layer_slot_bytes(layers.size(), 0);
  std::set<std::filesystem::path> source_paths;
  for (std::size_t layer_id = 0; layer_id < layers.size(); ++layer_id) {
    const auto& layer = layers[layer_id];
    if (!layer.experts_streamed)
      continue;
    if (layer.layer_index != layer_id) {
      SetError(error_msg, "streamed expert layer IDs are not contiguous");
      return nullptr;
    }
    ++streamed_layers;
    std::uint32_t layer_experts = layer.num_experts;
    for (std::size_t weight = 0; weight < layer.expert_sources.size();
         ++weight) {
      const auto& source = layer.expert_sources[weight];
      if (source.file_path.empty() || source.expert_bytes == 0 ||
          layer_experts != num_experts ||
          source.expert_bytes > std::numeric_limits<std::size_t>::max() -
                                    bytes_per_all_layer_slot ||
          layer_slot_bytes[layer_id] >
              std::numeric_limits<std::size_t>::max() - source.expert_bytes ||
          tail_bytes > std::numeric_limits<std::size_t>::max() - kTailMargin) {
        SetError(error_msg, "streamed expert source has invalid geometry");
        return nullptr;
      }
      bytes_per_all_layer_slot += source.expert_bytes;
      layer_slot_bytes[layer_id] += source.expert_bytes;
      tail_bytes += kTailMargin;
      impl.max_expert_bytes =
          std::max(impl.max_expert_bytes, source.expert_bytes);
      source_paths.insert(source.file_path);
    }
  }
  if (streamed_layers == 0 || bytes_per_all_layer_slot == 0) {
    SetError(error_msg, "model has no routed experts to stream");
    return nullptr;
  }
  impl.reader_count = std::max<std::size_t>(source_paths.size(), 1);
  if (budget_bytes <= tail_bytes) {
    SetError(error_msg, "expert cache budget cannot hold one slot per tensor");
    return nullptr;
  }
  impl.layer_slots.resize(layers.size(), 0);
  const std::size_t possible_slots =
      (budget_bytes - tail_bytes) / bytes_per_all_layer_slot;
  const std::uint32_t uniform_slots = static_cast<std::uint32_t>(
      std::min<std::size_t>(num_experts, possible_slots));
  if (uniform_slots < experts_used) {
    SetError(error_msg,
             "expert cache budget cannot hold the active layer's top-k set");
    return nullptr;
  }
  std::vector<std::uint32_t> scaled_profile;
  if (scale_slot_profile && !slot_profile.empty()) {
    const std::uint64_t target_slots =
        static_cast<std::uint64_t>(uniform_slots) * streamed_layers;
    scaled_profile =
        ScaleSlotProfile(slot_profile, target_slots, kAdaptiveSlotFloor,
                         num_experts, demand_curves);
    if (scaled_profile.empty()) {
      std::clog << "expert_cache_profile_fallback reason=floor_exceeds_budget"
                << " target_slots=" << target_slots << " floor_slots="
                << static_cast<std::uint64_t>(kAdaptiveSlotFloor) *
                       streamed_layers
                << '\n';
      slot_profile = {};
    } else {
      slot_profile = scaled_profile;
    }
  }
  if (!slot_profile.empty()) {
    if (slot_profile.size() != layers.size()) {
      SetError(error_msg,
               "expert cache slot profile has the wrong layer count");
      return nullptr;
    }
    std::size_t total_bytes = tail_bytes;
    std::uint32_t max_slots = 0;
    for (std::size_t layer_id = 0; layer_id < layers.size(); ++layer_id) {
      const std::uint32_t slots = slot_profile[layer_id];
      if (!layers[layer_id].experts_streamed) {
        if (slots != 0) {
          SetError(error_msg, "slot profile assigns slots to a dense layer");
          return nullptr;
        }
        continue;
      }
      if (slots < experts_used || slots > num_experts) {
        SetError(error_msg,
                 "slot profile violates the per-layer expert-cache bounds");
        return nullptr;
      }
      if (layer_slot_bytes[layer_id] >
              std::numeric_limits<std::size_t>::max() / slots ||
          total_bytes > std::numeric_limits<std::size_t>::max() -
                            layer_slot_bytes[layer_id] * slots) {
        SetError(error_msg, "expert cache slot profile size overflows");
        return nullptr;
      }
      total_bytes += layer_slot_bytes[layer_id] * slots;
      max_slots = std::max(max_slots, slots);
      impl.layer_slots[layer_id] = slots;
    }
    if (total_bytes > budget_bytes) {
      SetError(error_msg, "expert cache slot profile exceeds the budget");
      return nullptr;
    }
    impl.slots_per_layer = max_slots;
  } else {
    impl.slots_per_layer = uniform_slots;
    for (std::size_t layer_id = 0; layer_id < layers.size(); ++layer_id)
      if (layers[layer_id].experts_streamed)
        impl.layer_slots[layer_id] = uniform_slots;
  }

  try {
    const std::size_t shared_scratch_bytes = SharedScratchBytes(layers);
    const std::size_t scratch_buffer_bytes =
        shared_scratch_bytes / kSharedScratchBufferCount;
    impl.scratch_pool =
        SsdScratchPool::Create(kSharedScratchBufferCount, scratch_buffer_bytes);
    for (std::size_t layer_id = 0; layer_id < layers.size(); ++layer_id) {
      if (!layers[layer_id].experts_streamed)
        continue;
      const std::uint32_t slots = impl.layer_slots[layer_id];
      auto cache = std::make_unique<CacheLayer>();
      cache->view = impl.views[layer_id];
      cache->num_experts = num_experts;
      cache->slots = slots;
      cache->view.expert_cache_slots = slots;
      cache->slot_state = std::make_unique<Slot[]>(slots);
      cache->route_hotness.resize(num_experts);
      cache->prior_score.resize(num_experts);
      cache->pinned_slots.reserve(experts_used);
      for (std::size_t weight = 0; weight < cache->expert_bytes.size();
           ++weight) {
        const auto& source = cache->view.expert_sources[weight];
        cache->expert_bytes[weight] = source.expert_bytes;
        if (slots > (std::numeric_limits<std::size_t>::max() - kTailMargin) /
                        source.expert_bytes) {
          SetError(error_msg,
                   "expert arena size overflows the host size range");
          return nullptr;
        }
        const std::size_t arena_bytes =
            static_cast<std::size_t>(slots) * source.expert_bytes + kTailMargin;
        if (hipHostMalloc(&cache->host_arenas[weight], arena_bytes,
                          hipHostMallocMapped) != hipSuccess) {
          SetError(error_msg, "hipHostMalloc failed for expert slot arena");
          return nullptr;
        }
        if (reinterpret_cast<std::uintptr_t>(cache->host_arenas[weight]) %
                SsdBatchReader::Alignment() !=
            0) {
          SetError(error_msg, "HIP expert arena is not 4096-byte aligned");
          return nullptr;
        }
        if (hipHostGetDevicePointer(&cache->device_arenas[weight],
                                    cache->host_arenas[weight],
                                    0) != hipSuccess) {
          SetError(error_msg,
                   "hipHostGetDevicePointer failed for expert slot arena");
          return nullptr;
        }
        cache->view.device_arenas[weight] = cache->device_arenas[weight];
        if (arena_bytes >
            std::numeric_limits<std::size_t>::max() - impl.allocated_bytes) {
          SetError(error_msg, "expert cache allocation total overflows");
          return nullptr;
        }
        impl.allocated_bytes += arena_bytes;
      }
      impl.caches[layer_id] = std::move(cache);
      impl.views[layer_id] = impl.caches[layer_id]->view;
    }
  } catch (const std::exception& error) {
    SetError(error_msg,
             "initializing expert cache failed: " + std::string(error.what()));
    return nullptr;
  }
  return manager;
}

const std::vector<StreamedLayerView>& ExpertCacheManager::layer_views()
    const noexcept {
  return impl_->views;
}

std::uint32_t ExpertCacheManager::slots_per_layer() const noexcept {
  return impl_->slots_per_layer;
}

std::uint32_t ExpertCacheManager::slots_for_layer(
    std::uint32_t layer_id) const noexcept {
  if (layer_id < impl_->layer_slots.size())
    return impl_->layer_slots[layer_id];
  return impl_->slots_per_layer;
}

std::size_t ExpertCacheManager::layer_count() const noexcept {
  return impl_->caches.size();
}

std::uint32_t ExpertCacheManager::demand_slots_available(
    std::uint32_t layer_id) const noexcept {
  if (layer_id >= impl_->caches.size() || impl_->caches[layer_id] == nullptr)
    return impl_->slots_per_layer;
  const std::lock_guard<std::mutex> lock(impl_->mutex);
  const CacheLayer& cache = *impl_->caches[layer_id];
  std::uint32_t unavailable = 0;
  for (std::uint32_t slot_id = 0; slot_id < cache.slots; ++slot_id) {
    const Slot& slot = cache.slot_state[slot_id];
    if (slot.prefetch_pinned || slot.state.load(std::memory_order_acquire) ==
                                    SlotState::kInFlightPinned) {
      ++unavailable;
    }
  }
  return cache.slots - unavailable;
}

std::uint32_t ExpertCacheManager::room_slots_available(
    std::uint32_t layer_id) const noexcept {
  if (layer_id >= impl_->caches.size() || impl_->caches[layer_id] == nullptr)
    return impl_->slots_per_layer;
  const std::lock_guard<std::mutex> lock(impl_->mutex);
  const CacheLayer& cache = *impl_->caches[layer_id];
  std::uint32_t unavailable = 0;
  for (std::uint32_t slot_id = 0; slot_id < cache.slots; ++slot_id) {
    const Slot& slot = cache.slot_state[slot_id];
    if (slot.desk_reserved || slot.prefetch_pinned ||
        slot.state.load(std::memory_order_acquire) ==
            SlotState::kInFlightPinned)
      ++unavailable;
  }
  return cache.slots - unavailable;
}

std::size_t ExpertCacheManager::allocated_bytes() const noexcept {
  return impl_->allocated_bytes;
}

std::size_t ExpertCacheManager::SharedScratchBytes(
    std::span<const StreamedLayerSpec> layers) {
  std::size_t max_expert_bytes = 0;
  for (const auto& layer : layers) {
    if (!layer.experts_streamed)
      continue;
    for (const auto& source : layer.expert_sources)
      max_expert_bytes = std::max(max_expert_bytes, source.expert_bytes);
  }
  if (max_expert_bytes == 0 ||
      max_expert_bytes > (std::numeric_limits<std::size_t>::max() -
                          2 * SsdBatchReader::Alignment()) /
                             2) {
    throw std::invalid_argument("streamed expert scratch geometry is invalid");
  }
  const std::size_t max_group_bytes =
      2 * max_expert_bytes + 2 * SsdBatchReader::Alignment();
  const std::size_t buffer_bytes =
      SsdScratchPool::EstimateBufferBytes(max_group_bytes);
  if (buffer_bytes >
      std::numeric_limits<std::size_t>::max() / kSharedScratchBufferCount) {
    throw std::overflow_error("shared expert scratch pool size overflows");
  }
  return buffer_bytes * kSharedScratchBufferCount;
}

bool ExpertCacheManager::Prewarm(WarmupResult* result, std::string* error_msg) {
  if (result != nullptr)
    *result = {};
  if (error_msg != nullptr)
    error_msg->clear();
  const auto start = std::chrono::steady_clock::now();
  std::uint64_t bytes_read = 0;
  for (std::uint32_t layer_id = 0; layer_id < impl_->caches.size();
       ++layer_id) {
    if (impl_->caches[layer_id] == nullptr)
      continue;
    const std::uint32_t slots = impl_->caches[layer_id]->slots;
    std::vector<std::int32_t> experts(slots);
    std::vector<std::int32_t> slot_ids(slots);
    for (std::uint32_t slot = 0; slot < slots; ++slot)
      experts[slot] = static_cast<std::int32_t>(slot);
    std::uint64_t layer_bytes = 0;
    if (!Resolve(layer_id, experts, slot_ids, error_msg, {}, &layer_bytes,
                 false)) {
      Release(layer_id);
      if (result != nullptr) {
        result->bytes_read = bytes_read + layer_bytes;
        result->elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start);
      }
      return false;
    }
    Release(layer_id);
    if (layer_bytes > std::numeric_limits<std::uint64_t>::max() - bytes_read) {
      SetError(error_msg, "expert cache prewarm byte count overflows");
      return false;
    }
    bytes_read += layer_bytes;
  }
  {
    const std::lock_guard<std::mutex> lock(impl_->mutex);
    for (auto& cache : impl_->caches) {
      if (cache != nullptr)
        std::fill(cache->route_hotness.begin(), cache->route_hotness.end(), 0);
    }
  }
  if (result != nullptr) {
    result->bytes_read = bytes_read;
    result->elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - start);
  }
  return true;
}

void ExpertCacheManager::FinishAllPrefetch() noexcept {
  for (std::uint32_t layer_id = 0; layer_id < impl_->caches.size(); ++layer_id)
    FinishPrefetch(layer_id);
}

bool ExpertCacheManager::Prefetch(std::uint32_t layer_id,
                                  std::span<const std::int32_t> expert_ids,
                                  std::size_t max_slots, std::string* error_msg,
                                  bool prefill, bool speculative) {
  if (error_msg != nullptr)
    error_msg->clear();
  if (layer_id >= impl_->caches.size() || impl_->caches[layer_id] == nullptr) {
    SetError(error_msg, "expert cache prefetch has an invalid layer");
    return false;
  }
  const std::lock_guard<std::mutex> lock(impl_->mutex);
  CacheLayer& cache = *impl_->caches[layer_id];
  impl_->ReapPrefetchJobs(cache);
  // Stage A and Stage B may predict the same future layer. Keep the first
  // batch intact; never mutate its slot vector or submit a duplicate flight.
  if (!cache.prefetch_slots.empty() ||
      std::any_of(cache.slot_state.get(), cache.slot_state.get() + cache.slots,
                  [](const Slot& slot) {
                    return slot.state.load(std::memory_order_acquire) ==
                           SlotState::kInFlightPinned;
                  })) {
    return true;
  }
  if (speculative &&
      impl_->pending_speculative_transactions >= kSpeculativeTransactionCap) {
    if (impl_->stats != nullptr)
      impl_->stats->RecordPrefetchSkipped(prefill);
#ifndef NDEBUG
    std::clog << "expert_speculative_prefetch_skipped layer=" << layer_id
              << " reason=transaction_cap\n";
#endif
    return true;
  }

  struct Candidate {
    std::int32_t expert;
    std::uint32_t frequency;
  };
  std::unordered_map<std::int32_t, std::uint32_t> frequency;
  for (const auto expert : expert_ids) {
    if (expert >= 0 && static_cast<std::uint32_t>(expert) < cache.num_experts)
      ++frequency[expert];
  }
  std::vector<Candidate> candidates;
  candidates.reserve(frequency.size());
  for (const auto& [expert, count] : frequency)
    candidates.push_back({expert, count});
  std::sort(candidates.begin(), candidates.end(),
            [&](const Candidate& a, const Candidate& b) {
              if (a.frequency != b.frequency)
                return a.frequency > b.frequency;
              const float a_prior = cache.prior_score[a.expert];
              const float b_prior = cache.prior_score[b.expert];
              const double a_score =
                  static_cast<double>(cache.route_hotness[a.expert]) +
                  impl_->cache_prior_bias * a_prior;
              const double b_score =
                  static_cast<double>(cache.route_hotness[b.expert]) +
                  impl_->cache_prior_bias * b_prior;
              return a_score != b_score ? a_score > b_score
                                        : a.expert < b.expert;
            });
  const std::size_t slot_limit = std::min(
      {max_slots, std::size_t{16}, static_cast<std::size_t>(cache.slots / 3),
       cache.slots > impl_->experts_used
           ? static_cast<std::size_t>(cache.slots - impl_->experts_used)
           : std::size_t{0}});
  const std::size_t selected = std::min(slot_limit, candidates.size());
  if (selected == 0)
    return true;
  try {
    cache.prefetch_jobs.reserve(cache.prefetch_jobs.size() + selected * 3);
  } catch (const std::exception& error) {
    SetError(error_msg, "reserving expert prefetch queue failed: " +
                            std::string(error.what()));
    return false;
  }

  const auto fail_prefetch_read = [&](std::uint32_t slot_id,
                                      std::uint64_t generation) {
    Slot& slot = cache.slot_state[slot_id];
    if (slot.generation != generation)
      return;
    slot.read_failed.store(true, std::memory_order_release);
    const std::uint32_t pending =
        slot.pending_reads.fetch_sub(1, std::memory_order_acq_rel);
    if (pending == 1) {
      if (slot.expert_id >= 0 &&
          impl_->Mapping(layer_id,
                         static_cast<std::uint32_t>(slot.expert_id)) ==
              static_cast<std::int32_t>(slot_id)) {
        impl_->Mapping(layer_id, static_cast<std::uint32_t>(slot.expert_id)) =
            -1;
      }
      slot.expert_id = -1;
      slot.prefetch_pinned = false;
      slot.prefetch_origin = false;
      slot.pin_refcount.store(0, std::memory_order_release);
      slot.state.store(SlotState::kFree, std::memory_order_release);
    }
  };

  struct GroupRead {
    std::vector<SsdReadRequest> requests;
    std::vector<std::uint32_t> slots;
    std::vector<std::uint64_t> generations;
  };
  std::map<std::filesystem::path, GroupRead> groups;
  for (std::size_t i = 0; i < selected; ++i) {
    const std::int32_t expert = candidates[i].expert;
    const std::int32_t mapped = impl_->Mapping(layer_id, expert);
    if (mapped >= 0) {
      Slot& slot = cache.slot_state[static_cast<std::uint32_t>(mapped)];
      if (slot.state.load(std::memory_order_acquire) ==
              SlotState::kCachedUnpinned &&
          slot.pin_refcount.load(std::memory_order_acquire) == 0) {
        slot.pin_refcount.store(1, std::memory_order_release);
        slot.prefetch_pinned = true;
        slot.prefetch_origin = false;
        slot.state.store(SlotState::kReadyPinned, std::memory_order_release);
        slot.last_used = ++cache.use_counter;
        cache.prefetch_slots.push_back(static_cast<std::uint32_t>(mapped));
      }
      continue;
    }

    const std::int32_t victim = impl_->ChooseVictim(cache);
    if (victim < 0)
      continue;
    Slot& slot = cache.slot_state[static_cast<std::uint32_t>(victim)];
    if (slot.expert_id >= 0)
      impl_->Mapping(layer_id, static_cast<std::uint32_t>(slot.expert_id)) = -1;
    slot.expert_id = expert;
    slot.future_uses = 0;
    slot.generation += 1;
    slot.pending_reads.store(0, std::memory_order_release);
    slot.read_failed.store(false, std::memory_order_release);
    slot.last_used = ++cache.use_counter;
    slot.pin_refcount.store(1, std::memory_order_release);
    slot.prefetch_pinned = true;
    slot.prefetch_origin = true;
    slot.state.store(SlotState::kInFlightPinned, std::memory_order_release);
    impl_->Mapping(layer_id, static_cast<std::uint32_t>(expert)) = victim;
    cache.prefetch_slots.push_back(static_cast<std::uint32_t>(victim));
    cache.route_hotness[static_cast<std::uint32_t>(expert)] +=
        candidates[i].frequency;
    cache.prior_score[static_cast<std::uint32_t>(expert)] = std::min(
        1000.0F, cache.prior_score[static_cast<std::uint32_t>(expert)] + 1.0F);

    for (std::size_t weight = 0; weight < cache.expert_bytes.size(); ++weight) {
      const auto& source = cache.view.expert_sources[weight];
      if (static_cast<std::uint64_t>(expert) >
          (std::numeric_limits<std::uint64_t>::max() - source.file_offset) /
              source.expert_bytes) {
        SetError(error_msg, "prefetch source file offset overflows");
        slot.read_failed.store(true, std::memory_order_release);
        continue;
      }
      auto* destination =
          static_cast<std::uint8_t*>(cache.host_arenas[weight]) +
          static_cast<std::size_t>(victim) * cache.expert_bytes[weight];
      auto& group = groups[source.file_path];
      group.requests.push_back(
          {.file_offset =
               source.file_offset +
               static_cast<std::uint64_t>(expert) * source.expert_bytes,
           .bytes = source.expert_bytes,
           .destination = destination,
           .destination_capacity = source.expert_bytes});
      group.slots.push_back(static_cast<std::uint32_t>(victim));
      group.generations.push_back(slot.generation);
      slot.pending_reads.fetch_add(1, std::memory_order_acq_rel);
    }
  }

  // An all-resident prefetch is already complete. No future or completion
  // signal is required; Resolve will consume these pinned READY slots.
  std::shared_ptr<SpeculativeTransaction> transaction;
  if (speculative && !groups.empty()) {
    try {
      transaction = std::make_shared<SpeculativeTransaction>();
      cache.speculative_transaction = transaction;
    } catch (const std::exception& error) {
      SetError(error_msg, "allocating speculative transaction failed: " +
                              std::string(error.what()));
      for (auto& [path, group] : groups) {
        (void)path;
        for (std::size_t i = 0; i < group.slots.size(); ++i)
          fail_prefetch_read(group.slots[i], group.generations[i]);
      }
      return false;
    }
  }
  for (auto& [path, group] : groups) {
    auto* reader = impl_->Reader(path, error_msg);
    if (reader == nullptr) {
      for (auto& [remaining_path, remaining] : groups) {
        (void)remaining_path;
        for (std::size_t i = 0; i < remaining.slots.size(); ++i)
          fail_prefetch_read(remaining.slots[i], remaining.generations[i]);
      }
      if (transaction != nullptr) {
        transaction->submission_finished = true;
        impl_->MaybeReleaseSpeculativeTransaction(cache, transaction);
      }
      return false;
    }
    auto job = std::make_shared<PrefetchJob>();
    job->reader = reader;
    job->prefill = prefill;
    job->slots = std::move(group.slots);
    job->generations = std::move(group.generations);
    try {
      job->result = reader
                        ->SubmitBatchAsync(std::move(group.requests),
                                           &job->batch_id, speculative)
                        .share();
      if (transaction != nullptr && job->batch_id != 0) {
        job->transaction = transaction;
        ++transaction->pending_jobs;
        if (!transaction->credit_held) {
          ++impl_->pending_speculative_transactions;
          transaction->credit_held = true;
        }
      }
      cache.prefetch_jobs.push_back(job);
    } catch (const std::exception& error) {
      SetError(error_msg, "submitting expert prefetch failed: " +
                              std::string(error.what()));
      if (job->result.valid()) {
        job->result.wait();
        (void)job->result.get();
      }
      for (std::size_t i = 0; i < job->slots.size(); ++i)
        fail_prefetch_read(job->slots[i], job->generations[i]);
      for (auto& [remaining_path, remaining] : groups) {
        (void)remaining_path;
        for (std::size_t i = 0; i < remaining.slots.size(); ++i)
          fail_prefetch_read(remaining.slots[i], remaining.generations[i]);
      }
      if (transaction != nullptr) {
        transaction->submission_finished = true;
        impl_->MaybeReleaseSpeculativeTransaction(cache, transaction);
      }
      return false;
    }
  }
  if (transaction != nullptr) {
    transaction->submission_finished = true;
    impl_->MaybeReleaseSpeculativeTransaction(cache, transaction);
  }
  for (const std::uint32_t slot_id : cache.prefetch_slots) {
    Slot& slot = cache.slot_state[slot_id];
    if (slot.state.load(std::memory_order_acquire) !=
            SlotState::kInFlightPinned ||
        slot.pending_reads.load(std::memory_order_acquire) != 0)
      continue;
    if (slot.read_failed.load(std::memory_order_acquire)) {
      if (slot.expert_id >= 0 &&
          impl_->Mapping(layer_id,
                         static_cast<std::uint32_t>(slot.expert_id)) ==
              static_cast<std::int32_t>(slot_id)) {
        impl_->Mapping(layer_id, static_cast<std::uint32_t>(slot.expert_id)) =
            -1;
      }
      slot.expert_id = -1;
      slot.prefetch_pinned = false;
      slot.prefetch_origin = false;
      slot.pin_refcount.store(0, std::memory_order_release);
      slot.state.store(SlotState::kFree, std::memory_order_release);
    } else {
      slot.state.store(SlotState::kReadyPinned, std::memory_order_release);
    }
  }
  if (impl_->stats != nullptr) {
    std::uint64_t submitted = 0;
    for (const std::uint32_t slot_id : cache.prefetch_slots) {
      const Slot& slot = cache.slot_state[slot_id];
      submitted += slot.prefetch_origin &&
                   slot.pending_reads.load(std::memory_order_acquire) != 0 &&
                   !slot.read_failed.load(std::memory_order_acquire);
    }
    impl_->stats->RecordPrefetchRequests(submitted, prefill);
  }
  return true;
}

bool ExpertCacheManager::PrefetchTokenPriors(
    std::uint32_t layer_id, std::span<const std::int32_t> tokens,
    std::size_t max_slots, std::string* error_msg, bool prefill,
    bool speculative) {
  std::vector<std::int32_t> predictions;
  {
    if (layer_id >= impl_->caches.size() || impl_->caches[layer_id] == nullptr)
      return true;
    const std::lock_guard<std::mutex> lock(impl_->mutex);
    CacheLayer& cache = *impl_->caches[layer_id];
    for (const auto token : tokens) {
      const auto found = cache.token_priors.find(token);
      if (found == cache.token_priors.end())
        continue;
      found->second.last_used = ++cache.prior_clock;
      predictions.insert(predictions.end(), found->second.experts.begin(),
                         found->second.experts.end());
    }
  }
  return Prefetch(layer_id, predictions, max_slots, error_msg, prefill,
                  speculative);
}

void ExpertCacheManager::RecordTokenRouting(
    std::uint32_t layer_id, std::span<const std::int32_t> tokens,
    std::span<const std::int32_t> expert_ids) {
  if (layer_id >= impl_->caches.size() || impl_->caches[layer_id] == nullptr ||
      expert_ids.size() < tokens.size() * impl_->experts_used)
    return;
  // A prefill chunk can insert thousands of rows per layer. Keep eviction
  // amortized: prune to half the cap only when the cap is exceeded instead of
  // scanning the whole table for every insert.
  constexpr std::size_t kPriorCap = 8192;
  constexpr std::size_t kPriorTarget = 4096;
  const std::lock_guard<std::mutex> lock(impl_->mutex);
  CacheLayer& cache = *impl_->caches[layer_id];
  for (std::size_t row = 0; row < tokens.size(); ++row) {
    auto& prior = cache.token_priors[tokens[row]];
    prior.experts.clear();
    prior.last_used = ++cache.prior_clock;
    for (std::uint32_t i = 0; i < impl_->experts_used; ++i) {
      const std::int32_t expert = expert_ids[row * impl_->experts_used + i];
      if (expert >= 0 &&
          expert < static_cast<std::int32_t>(cache.num_experts) &&
          std::find(prior.experts.begin(), prior.experts.end(), expert) ==
              prior.experts.end()) {
        prior.experts.push_back(expert);
        float& score = cache.prior_score[static_cast<std::uint32_t>(expert)];
        score = std::min(1000.0F, score + 1.0F);
      }
    }
    if (cache.token_priors.size() > kPriorCap) {
      std::vector<ExpertCacheManager::TokenPriorEvictionEntry> entries;
      entries.reserve(cache.token_priors.size());
      for (const auto& [token, prior] : cache.token_priors)
        entries.push_back({token, prior.last_used});
      const auto keep = RetainedTokenPriors(entries, kPriorTarget);
      std::unordered_set<std::int32_t> retained(keep.begin(), keep.end());
      for (const auto& entry : entries) {
        if (!retained.contains(entry.token))
          cache.token_priors.erase(entry.token);
      }
    }
  }
}

bool ExpertCacheManager::PinDesk(std::uint32_t layer_id,
                                 std::span<const std::int32_t> expert_ids,
                                 std::span<std::int32_t> slot_ids,
                                 std::string* error_msg, bool prefill) {
  if (expert_ids.size() != slot_ids.size()) {
    SetError(error_msg, "desk expert and slot arrays have different sizes");
    return false;
  }
  if (expert_ids.empty())
    return true;
  if (!Resolve(layer_id, expert_ids, slot_ids, error_msg, {}, nullptr, true,
               prefill, false, 0, false)) {
    return false;
  }
  bool valid_slots = true;
  bool layer_available = true;
  {
    const std::lock_guard<std::mutex> lock(impl_->mutex);
    if (layer_id >= impl_->caches.size() ||
        impl_->caches[layer_id] == nullptr) {
      SetError(error_msg, "desk layer is no longer available");
      layer_available = false;
    } else {
      CacheLayer& cache = *impl_->caches[layer_id];
      for (const std::int32_t slot_id : slot_ids) {
        if (slot_id < 0 || static_cast<std::uint32_t>(slot_id) >= cache.slots) {
          SetError(error_msg, "desk resolve returned an invalid slot");
          valid_slots = false;
          break;
        }
      }
      if (valid_slots) {
        for (const std::int32_t slot_id : slot_ids)
          cache.slot_state[static_cast<std::uint32_t>(slot_id)].desk_reserved =
              true;
      }
    }
  }
  Release(layer_id);
  return valid_slots && layer_available;
}

void ExpertCacheManager::ReleaseDesk(
    std::uint32_t layer_id, std::span<const std::int32_t> expert_ids) noexcept {
  if (layer_id >= impl_->caches.size() || impl_->caches[layer_id] == nullptr)
    return;
  const std::lock_guard<std::mutex> lock(impl_->mutex);
  CacheLayer& cache = *impl_->caches[layer_id];
  for (const std::int32_t expert : expert_ids) {
    if (expert < 0 || static_cast<std::uint32_t>(expert) >= impl_->num_experts)
      continue;
    const std::int32_t slot_id =
        impl_->Mapping(layer_id, static_cast<std::uint32_t>(expert));
    if (slot_id >= 0 && static_cast<std::uint32_t>(slot_id) < cache.slots)
      cache.slot_state[static_cast<std::uint32_t>(slot_id)].desk_reserved =
          false;
  }
}

bool ExpertCacheManager::Resolve(
    std::uint32_t layer_id, std::span<const std::int32_t> expert_ids,
    std::span<std::int32_t> slot_ids, std::string* error_msg,
    std::span<const std::int32_t> future_expert_ids, std::uint64_t* bytes_read,
    bool record_stats, bool prefill, bool record_demand_stats,
    std::uint32_t routed_tokens, bool count_route_hotness,
    ExpertResolveTelemetry* telemetry) {
  if (error_msg != nullptr)
    error_msg->clear();
  if (bytes_read != nullptr)
    *bytes_read = 0;
  if (layer_id >= impl_->caches.size() || impl_->caches[layer_id] == nullptr ||
      expert_ids.size() != slot_ids.size()) {
    SetError(error_msg, "expert cache resolve has invalid dimensions");
    return false;
  }
  const std::lock_guard<std::mutex> lock(impl_->mutex);
  CacheLayer& cache = *impl_->caches[layer_id];
  if (impl_->victim_policy == VictimPolicy::kDecayedHotness &&
      count_route_hotness) {
    if (cache.has_route_phase && cache.last_route_was_prefill && !prefill) {
      std::fill(cache.route_hotness.begin(), cache.route_hotness.end(), 0);
      cache.route_tokens_since_decay = 0;
    }
    cache.has_route_phase = true;
    cache.last_route_was_prefill = prefill;
  }
  if (telemetry != nullptr) {
    const std::size_t used = std::max<std::size_t>(impl_->experts_used, 1);
    if (telemetry->rows == 0 || expert_ids.size() % used != 0 ||
        telemetry->rows != expert_ids.size() / used ||
        telemetry->row_cold_experts.size() < telemetry->rows ||
        telemetry->row_cold_bytes.size() < telemetry->rows ||
        telemetry->row_late_join_nanoseconds.size() < telemetry->rows ||
        telemetry->row_demand_read_nanoseconds.size() < telemetry->rows) {
      SetError(error_msg, "resolve telemetry does not match the window");
      return false;
    }
  }
  impl_->ReapPrefetchJobs(cache);
  if (!cache.pinned_slots.empty()) {
    SetError(error_msg, "expert cache layer still has pinned slots");
    return false;
  }

  std::vector<std::int32_t> unique;
  unique.reserve(expert_ids.size());
  std::vector<std::uint8_t> seen(cache.num_experts, 0);
  std::vector<std::int32_t> first_row(cache.num_experts, -1);
  std::vector<std::uint32_t> route_hits(cache.num_experts, 0);
  std::vector<std::uint32_t> future_hits(cache.num_experts, 0);
  for (const auto id : future_expert_ids) {
    if (id < 0 || static_cast<std::uint32_t>(id) >= cache.num_experts) {
      SetError(error_msg, "future expert hint is out of range");
      return false;
    }
    auto& hits = future_hits[static_cast<std::uint32_t>(id)];
    if (hits != std::numeric_limits<std::uint32_t>::max())
      ++hits;
  }
  for (std::size_t i = 0; i < expert_ids.size(); ++i) {
    const auto id = expert_ids[i];
    if (id < 0 || static_cast<std::uint32_t>(id) >= cache.num_experts) {
      SetError(error_msg, "router selected an out-of-range expert ID");
      return false;
    }
    auto& hits = route_hits[static_cast<std::uint32_t>(id)];
    if (hits != std::numeric_limits<std::uint32_t>::max())
      ++hits;
    if (!seen[static_cast<std::uint32_t>(id)]) {
      seen[static_cast<std::uint32_t>(id)] = 1;
      if (telemetry != nullptr)
        first_row[static_cast<std::uint32_t>(id)] =
            static_cast<std::int32_t>(i / impl_->experts_used);
      unique.push_back(id);
    }
  }
  if (unique.size() > cache.slots) {
    SetError(error_msg, "active expert set exceeds the layer slot capacity");
    return false;
  }
  for (std::uint32_t slot_id = 0; slot_id < cache.slots; ++slot_id) {
    Slot& slot = cache.slot_state[slot_id];
    slot.future_uses =
        slot.expert_id >= 0
            ? future_hits[static_cast<std::uint32_t>(slot.expert_id)]
            : 0;
  }

  std::vector<std::pair<std::int32_t, std::uint32_t>> misses;
  std::vector<std::int32_t> miss_rows;
  std::vector<std::int32_t> missing_experts;
  std::vector<std::uint32_t> newly_reserved;
  misses.reserve(unique.size());
  miss_rows.reserve(unique.size());
  missing_experts.reserve(unique.size());
  newly_reserved.reserve(unique.size());
  cache.pinned_slots.reserve(unique.size());
  std::uint64_t resident_hits = 0;
  std::uint64_t prefetched_in_time = 0;
  std::uint64_t late_prefetch_requests = 0;
  std::chrono::nanoseconds prefetch_wait{0};
  for (const auto expert : unique) {
    auto mapped = impl_->expert_id_to_slot[static_cast<std::size_t>(layer_id) *
                                               impl_->num_experts +
                                           expert];
    if (mapped >= 0) {
      Slot& slot = cache.slot_state[static_cast<std::uint32_t>(mapped)];
      auto state = slot.state.load(std::memory_order_acquire);
      bool was_prefetched_ready = state == SlotState::kReadyPinned &&
                                  slot.prefetch_pinned && slot.prefetch_origin;
      bool waited_for_prefetch = false;
      if (state == SlotState::kInFlightPinned) {
        ++late_prefetch_requests;
        const auto wait_start = std::chrono::steady_clock::now();
        const auto generation = slot.generation;
        bool found_job = false;
        for (const auto& job : cache.prefetch_jobs) {
          const bool owns_slot = [&] {
            for (std::size_t i = 0; i < job->slots.size(); ++i) {
              if (job->slots[i] == static_cast<std::uint32_t>(mapped) &&
                  job->generations[i] == generation)
                return true;
            }
            return false;
          }();
          if (owns_slot) {
            found_job = true;
            if (job->reader != nullptr &&
                job->reader->PromotePrefetch(job->batch_id)) {
              job->promoted = true;
            }
            (void)impl_->FinishPrefetchJob(cache, job, true);
          }
        }
        const auto waited =
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - wait_start);
        state = slot.state.load(std::memory_order_acquire);
        if (state == SlotState::kInFlightPinned) {
          SetError(error_msg, found_job
                                  ? "prefetched expert read is incomplete"
                                  : "in-flight expert has no completion batch");
          impl_->Rollback(cache, newly_reserved);
          return false;
        }
        waited_for_prefetch = waited.count() != 0;
        if (waited_for_prefetch) {
          prefetch_wait += waited;
          if (telemetry != nullptr)
            telemetry->row_late_join_nanoseconds[static_cast<std::size_t>(
                first_row[static_cast<std::uint32_t>(expert)])] +=
                static_cast<std::uint64_t>(waited.count());
        }
      }
      if (state == SlotState::kFree) {
        impl_->Mapping(layer_id, static_cast<std::uint32_t>(expert)) = -1;
        mapped = -1;
      } else if (state == SlotState::kReadyPinned && slot.prefetch_pinned) {
        // Convert the prefetch pin into the demand pin; this never exposes the
        // slot to victim selection between prediction and consumption.
        if (slot.prefetch_origin) {
          if (was_prefetched_ready)
            ++prefetched_in_time;
        } else {
          ++resident_hits;
        }
        slot.prefetch_pinned = false;
        slot.prefetch_origin = false;
        slot.last_used = ++cache.use_counter;
        cache.pinned_slots.push_back(static_cast<std::uint32_t>(mapped));
        if (count_route_hotness)
          cache.route_hotness[static_cast<std::uint32_t>(expert)] +=
              route_hits[static_cast<std::uint32_t>(expert)];
        continue;
      } else if (state == SlotState::kCachedUnpinned &&
                 slot.pin_refcount.load(std::memory_order_acquire) == 0) {
        slot.pin_refcount.store(1, std::memory_order_release);
        slot.state.store(SlotState::kReadyPinned, std::memory_order_release);
        slot.last_used = ++cache.use_counter;
        cache.pinned_slots.push_back(static_cast<std::uint32_t>(mapped));
        if (count_route_hotness)
          cache.route_hotness[static_cast<std::uint32_t>(expert)] +=
              route_hits[static_cast<std::uint32_t>(expert)];
        if (!waited_for_prefetch)
          ++resident_hits;
        continue;
      } else if (mapped >= 0) {
        SetError(error_msg, "expert cache slot is already pinned or in flight");
        impl_->Rollback(cache, newly_reserved);
        return false;
      }
    }
    if (mapped < 0)
      missing_experts.push_back(expert);
  }

  // Pin every resident/prefetched member of the window before choosing any
  // victims. Otherwise an early miss can evict a hot resident expert that is
  // routed by a later row in this same batched window.
  for (const std::int32_t expert : missing_experts) {
    const std::int32_t victim = impl_->ChooseVictim(cache);
    if (victim < 0) {
      SetError(error_msg, "no unpinned expert slot is available");
      impl_->Rollback(cache, newly_reserved);
      return false;
    }
    Slot& slot = cache.slot_state[static_cast<std::uint32_t>(victim)];
    if (slot.expert_id >= 0) {
      impl_->expert_id_to_slot[static_cast<std::size_t>(layer_id) *
                                   impl_->num_experts +
                               static_cast<std::uint32_t>(slot.expert_id)] = -1;
    }
    slot.expert_id = expert;
    slot.future_uses = future_hits[static_cast<std::uint32_t>(expert)];
    slot.last_used = ++cache.use_counter;
    slot.pin_refcount.store(1, std::memory_order_release);
    slot.pending_reads.store(0, std::memory_order_release);
    slot.read_failed.store(false, std::memory_order_release);
    slot.prefetch_pinned = false;
    slot.prefetch_origin = false;
    slot.state.store(SlotState::kInFlightPinned, std::memory_order_release);
    impl_->expert_id_to_slot[static_cast<std::size_t>(layer_id) *
                                 impl_->num_experts +
                             static_cast<std::uint32_t>(expert)] = victim;
    cache.pinned_slots.push_back(static_cast<std::uint32_t>(victim));
    misses.emplace_back(expert, static_cast<std::uint32_t>(victim));
    if (telemetry != nullptr)
      miss_rows.push_back(first_row[static_cast<std::uint32_t>(expert)]);
    newly_reserved.push_back(static_cast<std::uint32_t>(victim));
    if (count_route_hotness)
      cache.route_hotness[static_cast<std::uint32_t>(expert)] +=
          route_hits[static_cast<std::uint32_t>(expert)];
  }

  struct PendingRead {
    std::size_t weight;
    std::uint32_t slot;
    SsdReadRequest request;
  };
  std::map<std::filesystem::path, std::vector<PendingRead>> grouped;
  std::vector<std::uint64_t> layer_cold_bytes;
  if (telemetry != nullptr)
    layer_cold_bytes.assign(telemetry->rows, 0);
  for (std::size_t m = 0; m < misses.size(); ++m) {
    const auto [expert, slot] = misses[m];
    if (telemetry != nullptr)
      ++telemetry->row_cold_experts[static_cast<std::size_t>(miss_rows[m])];
    for (std::size_t weight = 0; weight < cache.expert_bytes.size(); ++weight) {
      const auto& source = cache.view.expert_sources[weight];
      if (telemetry != nullptr)
        layer_cold_bytes[static_cast<std::size_t>(miss_rows[m])] +=
            source.expert_bytes;
      if (static_cast<std::uint64_t>(expert) >
          (std::numeric_limits<std::uint64_t>::max() - source.file_offset) /
              source.expert_bytes) {
        SetError(error_msg, "expert source file offset overflows");
        impl_->Rollback(cache, newly_reserved);
        return false;
      }
      auto* destination =
          static_cast<std::uint8_t*>(cache.host_arenas[weight]) +
          static_cast<std::size_t>(slot) * cache.expert_bytes[weight];
      grouped[source.file_path].push_back(
          {weight,
           slot,
           {.file_offset =
                source.file_offset +
                static_cast<std::uint64_t>(expert) * source.expert_bytes,
            .bytes = source.expert_bytes,
            .destination = destination,
            .destination_capacity = source.expert_bytes}});
    }
  }

  const auto stall_start = std::chrono::steady_clock::now();
  struct DemandBatch {
    std::future<SsdReadBatchResult> result;
  };
  std::vector<DemandBatch> demand_batches;
  demand_batches.reserve(grouped.size());
  bool demand_submission_ok = true;
  bool demand_reads_ok = true;
  std::uint64_t total_bytes_read = 0;
  std::size_t next_batch = 0;
  try {
    for (auto& [path, reads] : grouped) {
      auto reader = impl_->Reader(path, error_msg);
      if (reader == nullptr) {
        demand_submission_ok = false;
        break;
      }
      std::vector<SsdReadRequest> requests;
      requests.reserve(reads.size());
      for (auto& read : reads)
        requests.push_back(read.request);
      demand_batches.push_back(
          {reader->SubmitBatchDemand(std::move(requests))});
    }
    demand_reads_ok = demand_submission_ok;
    for (; next_batch < demand_batches.size(); ++next_batch) {
      SsdReadBatchResult result = demand_batches[next_batch].result.get();
      total_bytes_read =
          result.bytes_read >
                  std::numeric_limits<std::uint64_t>::max() - total_bytes_read
              ? std::numeric_limits<std::uint64_t>::max()
              : total_bytes_read + result.bytes_read;
      if (record_stats && impl_->stats != nullptr)
        impl_->stats->RecordStorageRead(result.bytes_read, result.elapsed,
                                        prefill, false);
      if (!result.success) {
        if (demand_reads_ok)
          SetError(error_msg, result.error.empty() ? "expert demand read failed"
                                                   : result.error);
        demand_reads_ok = false;
      }
    }
  } catch (const std::exception& error) {
    // Drain every submitted shard before releasing this layer's reservations.
    for (; next_batch < demand_batches.size(); ++next_batch) {
      try {
        (void)demand_batches[next_batch].result.get();
      } catch (...) {
      }
    }
    impl_->Rollback(cache, newly_reserved);
    SetError(error_msg,
             std::string("expert demand read failed: ") + error.what());
    return false;
  } catch (...) {
    for (; next_batch < demand_batches.size(); ++next_batch) {
      try {
        (void)demand_batches[next_batch].result.get();
      } catch (...) {
      }
    }
    impl_->Rollback(cache, newly_reserved);
    SetError(error_msg, "expert demand read failed with an unknown exception");
    return false;
  }
  if (!demand_reads_ok) {
    if (bytes_read != nullptr)
      *bytes_read = total_bytes_read;
    impl_->Rollback(cache, newly_reserved);
    return false;
  }

  for (const auto [expert, slot_id] : misses) {
    (void)expert;
    cache.slot_state[slot_id].state.store(SlotState::kReadyPinned,
                                          std::memory_order_release);
  }
  for (std::size_t i = 0; i < expert_ids.size(); ++i) {
    slot_ids[i] =
        impl_->expert_id_to_slot[static_cast<std::size_t>(layer_id) *
                                     impl_->num_experts +
                                 static_cast<std::uint32_t>(expert_ids[i])];
    if (slot_ids[i] < 0) {
      SetError(error_msg, "expert indirection entry is missing");
      impl_->Rollback(cache, newly_reserved);
      return false;
    }
  }
  if (bytes_read != nullptr)
    *bytes_read = total_bytes_read;
  std::chrono::nanoseconds demand_elapsed{0};
  if (!misses.empty())
    demand_elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - stall_start);
  if (telemetry != nullptr && !misses.empty()) {
    telemetry->demand_read_nanoseconds =
        static_cast<std::uint64_t>(demand_elapsed.count());
    std::uint64_t window_cold_bytes = 0;
    std::uint32_t widest_row = 0;
    for (std::uint32_t row = 0; row < telemetry->rows; ++row) {
      window_cold_bytes += layer_cold_bytes[row];
      if (layer_cold_bytes[row] > layer_cold_bytes[widest_row])
        widest_row = row;
    }
    if (window_cold_bytes != 0) {
      const std::uint64_t demand_ns =
          static_cast<std::uint64_t>(demand_elapsed.count());
      std::uint64_t assigned = 0;
      for (std::uint32_t row = 0; row < telemetry->rows; ++row) {
        const std::uint64_t share =
            demand_ns * layer_cold_bytes[row] / window_cold_bytes;
        telemetry->row_demand_read_nanoseconds[row] += share;
        assigned += share;
      }
      telemetry->row_demand_read_nanoseconds[widest_row] +=
          demand_ns - assigned;
    }
    for (std::uint32_t row = 0; row < telemetry->rows; ++row)
      telemetry->row_cold_bytes[row] += layer_cold_bytes[row];
  }
  if (record_stats && record_demand_stats && impl_->stats != nullptr) {
    impl_->stats->RecordExpertDemand(
        unique.size(), resident_hits, prefetched_in_time, misses.size(),
        late_prefetch_requests, prefetch_wait + demand_elapsed, prefill);
    impl_->stats->RecordLayerDemand(static_cast<std::uint32_t>(layer_id),
                                    resident_hits, misses.size(), prefill);
  }
  if (impl_->victim_policy == VictimPolicy::kDecayedHotness &&
      count_route_hotness) {
    const auto rows = routed_tokens == 0
                          ? expert_ids.size() / impl_->experts_used
                          : routed_tokens;
    cache.route_tokens_since_decay += rows;
    while (cache.route_tokens_since_decay >= impl_->hotness_decay_tokens) {
      for (auto& hotness : cache.route_hotness)
        hotness >>= 1;
      cache.route_tokens_since_decay -= impl_->hotness_decay_tokens;
    }
  }
  return true;
}

void ExpertCacheManager::Release(std::uint32_t layer_id) noexcept {
  if (layer_id >= impl_->caches.size() || impl_->caches[layer_id] == nullptr)
    return;
  const std::lock_guard<std::mutex> lock(impl_->mutex);
  CacheLayer& cache = *impl_->caches[layer_id];
  impl_->ReleaseLocked(cache);
}

void ExpertCacheManager::FinishPrefetch(std::uint32_t layer_id) noexcept {
  if (layer_id >= impl_->caches.size() || impl_->caches[layer_id] == nullptr)
    return;
  const std::lock_guard<std::mutex> lock(impl_->mutex);
  CacheLayer& cache = *impl_->caches[layer_id];
  std::uint64_t unused = 0;
  for (const auto& job : cache.prefetch_jobs) {
    if (!job->finalized && job->reader != nullptr)
      (void)job->reader->CancelPrefetch(job->batch_id);
  }
  for (const std::uint32_t slot_id : cache.prefetch_slots) {
    Slot& slot = cache.slot_state[slot_id];
    if (!slot.prefetch_pinned)
      continue;
    if (slot.prefetch_origin)
      ++unused;
    slot.prefetch_pinned = false;
    slot.prefetch_origin = false;
    const std::uint32_t previous =
        slot.pin_refcount.fetch_sub(1, std::memory_order_acq_rel);
    if (previous == 1 &&
        slot.state.load(std::memory_order_acquire) == SlotState::kReadyPinned) {
      slot.state.store(SlotState::kCachedUnpinned, std::memory_order_release);
    }
  }
  if (unused != 0 && impl_->stats != nullptr)
    impl_->stats->RecordPrefetchUnused(unused, cache.last_route_was_prefill);
  cache.prefetch_slots.clear();
  impl_->RetireSpeculativeTransaction(cache);
  impl_->ReapPrefetchJobs(cache);
}

}  // namespace gufo::storage
