#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor_internal.hpp"

namespace gufo::models::qwen4exp::rocm {

bool Executor::EnableExpertCache(
    std::size_t budget_bytes, gufo::storage::SsdStats* stats,
    float cache_prior_bias,
    gufo::storage::ExpertCacheManager::VictimPolicy victim_policy,
    std::string* error_msg, std::span<const std::uint32_t> slot_profile,
    bool scale_slot_profile,
    std::span<const gufo::storage::SlotMarginalCurve> demand_curves) {
  if (expert_cache_ != nullptr || budget_bytes == 0) {
    AssignError(error_msg, "expert cache is already enabled or has no budget");
    return false;
  }
  const auto& layers = model_->layers();
  const std::size_t num_experts = config().num_experts;
  if (num_experts == 0 || config().num_experts_used == 0 ||
      layers.size() > std::numeric_limits<std::size_t>::max() / num_experts ||
      options_.max_batch >
          std::numeric_limits<std::size_t>::max() / config().num_experts_used) {
    AssignError(error_msg, "expert cache staging dimensions overflow");
    return false;
  }
  expert_ids_capacity_ =
      static_cast<std::size_t>(options_.max_batch) * config().num_experts_used;
  const std::size_t map_count = layers.size() * num_experts;
  const std::size_t staging_factor = shadow_raw_ids_enabled_ ? 2 : 1;
  if (expert_ids_capacity_ > std::numeric_limits<std::size_t>::max() /
                                 (staging_factor * sizeof(std::int32_t)) ||
      map_count >
          std::numeric_limits<std::size_t>::max() / sizeof(std::int32_t)) {
    AssignError(error_msg, "expert cache pinned buffer size overflows");
    return false;
  }
  if (!Check(host_allocations_.Allocate(
                 &expert_ids_host_,
                 staging_factor * expert_ids_capacity_ * sizeof(std::int32_t)),
             "pinned router IDs", error_msg) ||
      !Check(host_allocations_.Allocate(
                 &expert_slot_ids_host_,
                 expert_ids_capacity_ * sizeof(std::int32_t)),
             "pinned expert slot IDs", error_msg) ||
      !Check(host_allocations_.Allocate(&expert_id_to_slot_host_,
                                        map_count * sizeof(std::int32_t),
                                        hipHostMallocMapped),
             "mapped expert indirection table", error_msg) ||
      !Check(hipHostGetDevicePointer(
                 reinterpret_cast<void**>(&expert_id_to_slot_device_),
                 expert_id_to_slot_host_, 0),
             "mapped expert indirection device pointer", error_msg) ||
      !Check(hipEventCreateWithFlags(&expert_ids_ready_, hipEventDisableTiming),
             "expert IDs ready event", error_msg)) {
    return false;
  }
  const auto specs = model_->StreamedLayerSpecs();
  expert_cache_ = gufo::storage::ExpertCacheManager::Create(
      specs, budget_bytes, config().num_experts_used, config().num_experts,
      std::span<std::int32_t>(expert_id_to_slot_host_, map_count), error_msg,
      stats, cache_prior_bias, victim_policy, 1024, slot_profile,
      scale_slot_profile, demand_curves);
  if (expert_cache_ == nullptr)
    return false;
  streamed_layers_ = layers;
  const auto& views = expert_cache_->layer_views();
  for (std::size_t i = 0; i < streamed_layers_.size() && i < views.size();
       ++i) {
    if (!views[i].experts_streamed)
      continue;
    streamed_layers_[i].expert_cache_slots = views[i].expert_cache_slots;
    streamed_layers_[i].ffn_gate_exps.data = views[i].device_arenas[0];
    streamed_layers_[i].ffn_gate_exps.experts = views[i].expert_cache_slots;
    streamed_layers_[i].ffn_up_exps.data = views[i].device_arenas[1];
    streamed_layers_[i].ffn_up_exps.experts = views[i].expert_cache_slots;
    streamed_layers_[i].ffn_down_exps.data = views[i].device_arenas[2];
    streamed_layers_[i].ffn_down_exps.experts = views[i].expert_cache_slots;
  }
  if (!prompt_layers_.empty())
    prompt_layers_ = streamed_layers_;
  if (!CreateLayerReleaseEvents(layers.size(), error_msg))
    return false;
  if (shadow_probe_enabled_)
    shadow_probe_layers_.resize(layers.size());
  if (options_.shadow_prefetch_streak > 0) {
    shadow_candidates_.resize(layers.size());
    shadow_last_pass_.resize(layers.size());
    shadow_evidence_.resize(layers.size());
  }
  gufo::storage::ExpertCacheManager::WarmupResult warmup;
  if (!expert_cache_->Prewarm(&warmup, error_msg))
    return false;
  if (route_trace_.is_open()) {
    const std::lock_guard<std::mutex> lock(route_trace_mutex_);
    route_trace_ << "{\"format\":\"gufo-expert-route-v1\","
                 << "\"num_experts\":" << config().num_experts << ','
                 << "\"experts_used\":" << config().num_experts_used << ','
                 << "\"slots_per_layer\":" << expert_cache_->slots_per_layer()
                 << "}\n";
    if (!route_trace_) {
      AssignError(error_msg, "failed to write expert route trace header");
      return false;
    }
  }
  if (route_trace_binary_.is_open()) {
    const std::lock_guard<std::mutex> lock(route_trace_mutex_);
    const std::uint16_t version = 1;
    const std::uint16_t header_bytes = 32;
    const std::uint32_t num_experts_u32 = config().num_experts;
    const std::uint32_t experts_used = config().num_experts_used;
    const std::uint32_t num_layers = static_cast<std::uint32_t>(layers.size());
    const std::uint32_t flags = 0x3;
    const std::uint64_t record_count = 0;
    route_trace_binary_.write("GURT", 4);
    route_trace_binary_.write(reinterpret_cast<const char*>(&version),
                              sizeof(version));
    route_trace_binary_.write(reinterpret_cast<const char*>(&header_bytes),
                              sizeof(header_bytes));
    route_trace_binary_.write(reinterpret_cast<const char*>(&num_experts_u32),
                              sizeof(num_experts_u32));
    route_trace_binary_.write(reinterpret_cast<const char*>(&experts_used),
                              sizeof(experts_used));
    route_trace_binary_.write(reinterpret_cast<const char*>(&num_layers),
                              sizeof(num_layers));
    route_trace_binary_.write(reinterpret_cast<const char*>(&flags),
                              sizeof(flags));
    route_trace_binary_.write(reinterpret_cast<const char*>(&record_count),
                              sizeof(record_count));
    route_trace_binary_.flush();
    if (!route_trace_binary_) {
      AssignError(error_msg, "failed to write binary routing trace header");
      return false;
    }
  }
  std::clog << "expert_cache_prewarm slots_per_layer="
            << expert_cache_->slots_per_layer()
            << " bytes=" << warmup.bytes_read << " elapsed_ms="
            << std::chrono::duration<double, std::milli>(warmup.elapsed).count()
            << '\n';
  return true;
}

void Executor::FinishAllExpertPrefetch() const noexcept {
  if (expert_cache_ != nullptr)
    expert_cache_->FinishAllPrefetch();
}

std::size_t Executor::ExpertCacheBytes() const noexcept {
  return expert_cache_ != nullptr ? expert_cache_->allocated_bytes() : 0;
}

std::uint32_t Executor::ExpertCacheSlots() const noexcept {
  return expert_cache_ != nullptr ? expert_cache_->slots_per_layer() : 0;
}

const DeviceLayer& Executor::Layer(std::uint32_t index) const noexcept {
  if (!streamed_layers_.empty() && index < streamed_layers_.size())
    return streamed_layers_[index];
  return model_->layers()[index];
}

bool Executor::CaptureExpertIds(const std::int32_t* ids, std::size_t count,
                                std::string* error_msg) const {
  const std::size_t staging_capacity =
      (shadow_raw_ids_enabled_ ? 2 : 1) * expert_ids_capacity_;
  if (ids == nullptr || count == 0 || count > staging_capacity ||
      expert_ids_host_ == nullptr || expert_ids_ready_ == nullptr) {
    AssignError(error_msg, "router ID capture exceeds pinned staging capacity");
    return false;
  }
  return Check(
             hipMemcpyAsync(expert_ids_host_, ids, count * sizeof(std::int32_t),
                            hipMemcpyDeviceToHost, stream_),
             "router IDs download", error_msg) &&
         Check(hipEventRecord(expert_ids_ready_, stream_),
               "router IDs ready event", error_msg) &&
         Check(hipEventSynchronize(expert_ids_ready_), "router IDs ready",
               error_msg);
}

bool Executor::CreateLayerReleaseEvents(std::size_t layers,
                                        std::string* error_msg) {
  DestroyLayerReleaseEvents();
  layer_release_events_.assign(layers, nullptr);
  layer_release_pending_.assign(layers, 0);
  pending_layer_releases_.clear();
  for (std::size_t layer = 0; layer < layers; ++layer) {
    if (!Check(hipEventCreateWithFlags(&layer_release_events_[layer],
                                       hipEventDisableTiming),
               "layer release event", error_msg)) {
      DestroyLayerReleaseEvents();
      return false;
    }
  }
  return true;
}

void Executor::DestroyLayerReleaseEvents() {
  for (hipEvent_t event : layer_release_events_) {
    if (event != nullptr)
      (void)hipEventDestroy(event);
  }
  layer_release_events_.clear();
  layer_release_pending_.clear();
  pending_layer_releases_.clear();
}

bool Executor::RecordLayerRelease(std::uint32_t layer,
                                  std::string* error_msg) const {
  if (expert_cache_ == nullptr || layer >= layer_release_events_.size() ||
      layer_release_events_[layer] == nullptr) {
    AssignError(error_msg, "layer release event is unavailable");
    if (expert_cache_ != nullptr)
      expert_cache_->Release(layer);
    return false;
  }
  if (layer_release_pending_[layer] &&
      !RetireLayerRelease(layer, true, error_msg)) {
    return false;
  }
  if (!Check(hipEventRecord(layer_release_events_[layer], stream_),
             "layer completion event", error_msg)) {
    // The stream is already unhealthy; still release the pins so a failed
    // forward cannot retain them across turns.
    (void)hipStreamSynchronize(stream_);
    expert_cache_->Release(layer);
    return false;
  }
  layer_release_pending_[layer] = 1;
  pending_layer_releases_.push_back(layer);
  RetireCompletedLayerReleases();
  while (pending_layer_releases_.size() > kMaxPendingLayerReleases) {
    const std::uint32_t oldest = pending_layer_releases_.front();
    if (!RetireLayerRelease(oldest, true, error_msg))
      return false;
    if (!pending_layer_releases_.empty() &&
        pending_layer_releases_.front() == oldest) {
      // The event was already retired; remove the stale queue entry.
      pending_layer_releases_.erase(pending_layer_releases_.begin());
    }
  }
  return true;
}

bool Executor::RetireLayerRelease(std::uint32_t layer, bool wait,
                                  std::string* error_msg) const {
  if (expert_cache_ == nullptr || layer >= layer_release_events_.size() ||
      !layer_release_pending_[layer] ||
      layer_release_events_[layer] == nullptr) {
    return true;
  }
  if (wait) {
    if (!Check(hipEventSynchronize(layer_release_events_[layer]),
               "layer pin retirement", error_msg)) {
      // A failed stream must not leave cache pins behind.
      expert_cache_->Release(layer);
      layer_release_pending_[layer] = 0;
      const auto found = std::find(pending_layer_releases_.begin(),
                                   pending_layer_releases_.end(), layer);
      if (found != pending_layer_releases_.end())
        pending_layer_releases_.erase(found);
      return false;
    }
  } else if (hipEventQuery(layer_release_events_[layer]) != hipSuccess) {
    return true;
  }
  expert_cache_->Release(layer);
  layer_release_pending_[layer] = 0;
  const auto found = std::find(pending_layer_releases_.begin(),
                               pending_layer_releases_.end(), layer);
  if (found != pending_layer_releases_.end())
    pending_layer_releases_.erase(found);
  return true;
}

void Executor::RetireCompletedLayerReleases() const {
  if (expert_cache_ == nullptr || pending_layer_releases_.empty())
    return;
  std::size_t kept = 0;
  for (std::size_t index = 0; index < pending_layer_releases_.size(); ++index) {
    const std::uint32_t layer = pending_layer_releases_[index];
    if (layer < layer_release_events_.size() && layer_release_pending_[layer] &&
        hipEventQuery(layer_release_events_[layer]) == hipSuccess) {
      expert_cache_->Release(layer);
      layer_release_pending_[layer] = 0;
      continue;
    }
    pending_layer_releases_[kept++] = layer;
  }
  pending_layer_releases_.resize(kept);
}

void Executor::DrainPendingLayerReleases() const {
  if (expert_cache_ == nullptr)
    return;
  const bool any_pending =
      std::any_of(layer_release_pending_.begin(), layer_release_pending_.end(),
                  [](std::uint8_t pending) { return pending != 0; });
  if (!any_pending) {
    pending_layer_releases_.clear();
    return;
  }
  // A forward always ends after the stream drains (success) or must be
  // quiesced before returning a failure. One stream barrier is enough to make
  // every recorded completion event safe to release, and avoids trusting an
  // event after a stream error.
  (void)hipStreamSynchronize(stream_);
  // Scan every layer rather than only the queue so an exception or an earlier
  // failure cannot leave a pending flag that outlives the forward pass.
  for (std::size_t layer = 0; layer < layer_release_pending_.size(); ++layer) {
    if (!layer_release_pending_[layer])
      continue;
    expert_cache_->Release(static_cast<std::uint32_t>(layer));
    layer_release_pending_[layer] = 0;
  }
  pending_layer_releases_.clear();
}

void Executor::BeginSpeculativeDemandTelemetry(std::uint32_t rows) const {
  verify_telemetry_rows_ = std::min(rows, kVerifyTelemetryRows);
  for (std::uint32_t row = 0; row < kVerifyTelemetryRows; ++row) {
    verify_row_cold_experts_[row] = 0;
    verify_row_cold_bytes_[row] = 0;
    verify_row_late_join_ns_[row] = 0;
    verify_row_demand_read_ns_[row] = 0;
  }
}

Executor::SpeculativeDemandTotals Executor::TakeSpeculativeDemandTotals(
    std::uint32_t keep) const {
  SpeculativeDemandTotals totals;
  for (std::uint32_t row = 0; row < verify_telemetry_rows_; ++row) {
    const std::uint64_t stall =
        verify_row_late_join_ns_[row] + verify_row_demand_read_ns_[row];
    if (row >= keep) {
      totals.tail_cold_experts += verify_row_cold_experts_[row];
      totals.tail_cold_bytes += verify_row_cold_bytes_[row];
      totals.tail_stall_nanoseconds += stall;
    } else {
      totals.prefix_cold_experts += verify_row_cold_experts_[row];
      totals.prefix_cold_bytes += verify_row_cold_bytes_[row];
      totals.prefix_stall_nanoseconds += stall;
    }
  }
  verify_telemetry_rows_ = 0;
  return totals;
}

bool Executor::PrefetchCandidates(
    std::span<const std::int32_t> candidate_tokens,
    std::string* error_msg) const {
  if (expert_cache_ == nullptr || candidate_tokens.empty())
    return true;
  const std::size_t slots = expert_cache_->slots_for_layer(0);
  const std::size_t max_prefetch = std::min<std::size_t>(16, slots / 3);
  if (max_prefetch == 0)
    return true;
  // Keep the historical layer-0 token-prior prefetch for baselines.
  if (!expert_cache_->PrefetchTokenPriors(0, candidate_tokens, max_prefetch,
                                          error_msg)) {
    expert_cache_->FinishPrefetch(0);
    return false;
  }
  // Lookahead already warms the next two layers. Fan token priors out to the
  // remaining horizon with a small per-layer cap so speculative bytes stay
  // bounded and demand slots retain their top-k headroom.
  const std::uint32_t layer_count =
      static_cast<std::uint32_t>(std::min<std::size_t>(
          options_.prefetch_layers_ahead, expert_cache_->layer_count()));
  const std::size_t fanout_slots =
      std::min<std::size_t>({4, max_prefetch, slots / 4});
  if (fanout_slots == 0)
    return true;
  for (std::uint32_t layer = 3; layer < layer_count; ++layer) {
    if (!expert_cache_->PrefetchTokenPriors(layer, candidate_tokens,
                                            fanout_slots, error_msg)) {
      expert_cache_->FinishPrefetch(layer);
      return false;
    }
  }
  return true;
}

}  // namespace gufo::models::qwen4exp::rocm
