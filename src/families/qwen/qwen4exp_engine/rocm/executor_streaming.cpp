#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor_internal.hpp"

namespace gufo::models::qwen4exp::rocm {

bool Executor::WriteRouteTrace(std::uint32_t layer, bool prefill,
                               std::uint32_t rows, std::uint32_t experts_used,
                               std::span<const std::int32_t> expert_ids,
                               std::span<const std::uint32_t> windows,
                               std::span<const RouteTracePass> passes,
                               std::span<const std::int32_t> desk_experts,
                               std::span<const std::int32_t> resident_experts,
                               std::string* error_msg) const {
  if (!route_trace_.is_open() && !route_trace_binary_.is_open())
    return true;
  if (experts_used == 0 ||
      static_cast<std::size_t>(rows) >
          std::numeric_limits<std::size_t>::max() / experts_used ||
      expert_ids.size() != static_cast<std::size_t>(rows) * experts_used) {
    AssignError(error_msg, "expert route trace record has invalid dimensions");
    return false;
  }
  std::uint64_t window_rows = 0;
  for (const std::uint32_t count : windows)
    window_rows += count;
  if (window_rows != rows) {
    AssignError(error_msg, "expert route trace window sizes do not match rows");
    return false;
  }

  const std::lock_guard<std::mutex> lock(route_trace_mutex_);
  if (route_trace_.is_open()) {
    route_trace_ << "{\"layer\":" << layer << ",\"phase\":\""
                 << (prefill ? "prefill" : "decode") << "\",\"rows\":" << rows
                 << ",\"used\":" << experts_used << ",\"windows\":[";
    for (std::size_t i = 0; i < windows.size(); ++i) {
      if (i != 0)
        route_trace_ << ',';
      route_trace_ << windows[i];
    }
    route_trace_ << "],\"ids\":[";
    for (std::size_t i = 0; i < expert_ids.size(); ++i) {
      if (i != 0)
        route_trace_ << ',';
      route_trace_ << expert_ids[i];
    }
    route_trace_ << "],\"passes\":[";
    for (std::size_t i = 0; i < passes.size(); ++i) {
      if (i != 0)
        route_trace_ << ',';
      route_trace_ << "{\"first\":" << passes[i].first_row
                   << ",\"rows\":" << passes[i].rows << ",\"ids\":[";
      for (std::size_t j = 0; j < passes[i].experts.size(); ++j) {
        if (j != 0)
          route_trace_ << ',';
        route_trace_ << passes[i].experts[j];
      }
      route_trace_ << "]}";
    }
    route_trace_ << "],\"desk\":[";
    for (std::size_t i = 0; i < desk_experts.size(); ++i) {
      if (i != 0)
        route_trace_ << ',';
      route_trace_ << desk_experts[i];
    }
    route_trace_ << "],\"resident\":[";
    for (std::size_t i = 0; i < resident_experts.size(); ++i) {
      if (i != 0)
        route_trace_ << ',';
      route_trace_ << resident_experts[i];
    }
    route_trace_ << "]}\n";
    route_trace_.flush();
    if (!route_trace_) {
      AssignError(error_msg, "failed while writing expert route trace");
      return false;
    }
  }

  if (route_trace_binary_.is_open()) {
    const auto write_pod = [&](const auto& value) {
      route_trace_binary_.write(reinterpret_cast<const char*>(&value),
                                sizeof(value));
    };
    std::uint64_t payload_bytes =
        static_cast<std::uint64_t>(windows.size()) * 4 +
        static_cast<std::uint64_t>(expert_ids.size()) * 4 +
        static_cast<std::uint64_t>(desk_experts.size()) * 4 +
        static_cast<std::uint64_t>(resident_experts.size()) * 4;
    for (const auto& pass : passes)
      payload_bytes += 16 + static_cast<std::uint64_t>(pass.experts.size()) * 4;
    const std::uint32_t record_seq = route_record_seq_++;
    const std::uint32_t forward_seq = route_forward_seq_;
    const std::uint16_t record_kind = passes.empty() ? 0 : 1;
    const std::uint16_t layer16 = static_cast<std::uint16_t>(layer);
    const std::uint32_t phase = prefill ? 1 : 0;
    const std::uint32_t slots =
        expert_cache_ != nullptr ? expert_cache_->slots_for_layer(layer) : 0;
    const std::uint32_t reserved = 0;
    write_pod(record_seq);
    write_pod(forward_seq);
    write_pod(record_kind);
    write_pod(layer16);
    write_pod(phase);
    write_pod(rows);
    write_pod(experts_used);
    write_pod(slots);
    write_pod(static_cast<std::uint32_t>(windows.size()));
    write_pod(static_cast<std::uint32_t>(expert_ids.size()));
    write_pod(static_cast<std::uint32_t>(passes.size()));
    write_pod(static_cast<std::uint32_t>(desk_experts.size()));
    write_pod(static_cast<std::uint32_t>(resident_experts.size()));
    write_pod(static_cast<std::uint32_t>(payload_bytes));
    write_pod(reserved);
    for (const std::uint32_t count : windows)
      write_pod(count);
    for (const std::int32_t expert : expert_ids)
      write_pod(expert);
    for (const auto& pass : passes) {
      write_pod(pass.first_row);
      write_pod(pass.rows);
      write_pod(static_cast<std::uint32_t>(pass.experts.size()));
      write_pod(reserved);
      for (const std::int32_t expert : pass.experts)
        write_pod(expert);
    }
    for (const std::int32_t expert : desk_experts)
      write_pod(expert);
    for (const std::int32_t expert : resident_experts)
      write_pod(expert);
    route_trace_binary_.flush();
    if (!route_trace_binary_) {
      AssignError(error_msg, "failed while writing binary routing trace");
      return false;
    }
  }
  return true;
}

bool Executor::StreamedMoeRows(const DeviceLayer& layer, const float* x,
                               float* out, std::uint32_t rows,
                               std::string* error_msg,
                               std::uint32_t compute_group_rows,
                               std::span<const LookaheadPrediction> lookahead,
                               bool defer_epilogue) const {
  if (expert_cache_ == nullptr) {
    AssignError(error_msg, "streamed experts have no enabled cache");
    return false;
  }
  // Keep the current layer's in-flight prefetch alive so Resolve can promote
  // and wait on it. Retire it only after the layer's demand resolves (and
  // before this path submits its own L+2 prediction), or on early errors.
  struct PrefetchRetirement {
    gufo::storage::ExpertCacheManager* cache;
    std::uint32_t layer;
    bool retired{false};

    ~PrefetchRetirement() { Retire(); }

    void Retire() noexcept {
      if (!retired && cache != nullptr) {
        cache->FinishPrefetch(layer);
        retired = true;
      }
    }
  } prefetch_retirement{expert_cache_.get(), layer.layer_index};
  const auto& c = config();
  const std::uint32_t used = c.num_experts_used;
  std::uint32_t available_slots =
      expert_cache_->demand_slots_available(layer.layer_index);
  if (available_slots < used) {
    // A tiny budget may leave too few slots once prefetch pins are counted.
    // Fall back to the old ordering rather than failing the layer.
    prefetch_retirement.Retire();
    available_slots = expert_cache_->demand_slots_available(layer.layer_index);
  }
  const std::uint32_t default_group_rows = available_slots / std::max(used, 1u);
  const std::uint32_t rows_per_compute_group =
      compute_group_rows == 0 ? default_group_rows : compute_group_rows;
  if (rows_per_compute_group == 0) {
    AssignError(error_msg, "expert cache cannot hold one routed token");
    return false;
  }
  const std::size_t id_count = static_cast<std::size_t>(rows) * used;
  const bool capture_shadow_raw =
      shadow_raw_ids_enabled_ && !prefill_phase &&
      options_.cache_router_bonus != 0.0F &&
      expert_id_to_slot_device_ != nullptr &&
      layer.layer_index >= options_.cache_router_bonus_skip_layers;
  const std::size_t capture_count =
      capture_shadow_raw ? (2 * id_count) : id_count;
  if (used == 0 || id_count > expert_ids_capacity_ ||
      !CaptureExpertIds(s_.ids, capture_count, error_msg)) {
    if (error_msg != nullptr && error_msg->empty())
      AssignError(error_msg,
                  "router ID window exceeds pinned staging capacity");
    return false;
  }
  if (capture_shadow_raw) {
    if (shadow_probe_enabled_)
      RecordShadowProbe(layer.layer_index, rows, used);
    if (options_.shadow_prefetch_streak > 0)
      RecordShadowCandidates(layer.layer_index, rows, used);
  }

  const Scratch base = s_;
  DeviceLayer resident_layer = Layer(layer.layer_index);
  resident_layer.experts_streamed = false;
  if (pass_tokens_base_ != nullptr && tokens_host_ != nullptr) {
    const auto token_offset =
        static_cast<std::size_t>(base.tokens - pass_tokens_base_);
    expert_cache_->RecordTokenRouting(
        layer.layer_index,
        std::span<const std::int32_t>(tokens_host_ + token_offset, rows),
        std::span<const std::int32_t>(expert_ids_host_, id_count));
  }
  if (prefill_phase && rows > 64 &&
      DeskRoomHasSlotHeadroom(expert_cache_->slots_for_layer(layer.layer_index),
                              used)) {
    return StreamedMoeRowsDeskRoom(layer, x, out, rows, rows_per_compute_group,
                                   error_msg, lookahead);
  }

  std::vector<std::uint32_t> route_windows;
  for (std::uint32_t first = 0; first < rows;) {
    const std::uint32_t available =
        expert_cache_->demand_slots_available(layer.layer_index);
    if (available < used) {
      AssignError(error_msg, "expert cache cannot hold one routed token");
      UseScratch(base);
      return false;
    }

    // Grow by the original compute group (eight rows for MoeBatch, or the
    // cache-bounded group for ForwardBody). Stop before the first group whose
    // actual unique routed-expert union would consume a protected lookahead
    // slot. This lets wide prefill windows batch more experts than the
    // conservative slots/used estimate without changing arithmetic groups.
    std::vector<std::uint8_t> seen(c.num_experts, 0);
    std::size_t unique = 0;
    std::uint32_t fitting_rows = 0;
    while (first + fitting_rows < rows) {
      const std::uint32_t group_rows = std::min<std::uint32_t>(
          rows_per_compute_group, rows - first - fitting_rows);
      bool fits = true;
      for (std::uint32_t row = 0; row < group_rows && fits; ++row) {
        const std::size_t id_base =
            (static_cast<std::size_t>(first + fitting_rows + row)) * used;
        for (std::uint32_t route = 0; route < used; ++route) {
          const auto expert = expert_ids_host_[id_base + route];
          if (expert < 0 ||
              static_cast<std::uint32_t>(expert) >= c.num_experts) {
            AssignError(error_msg, "router selected an out-of-range expert ID");
            UseScratch(base);
            return false;
          }
          if (!seen[static_cast<std::uint32_t>(expert)]) {
            seen[static_cast<std::uint32_t>(expert)] = 1;
            if (++unique > available) {
              fits = false;
              break;
            }
          }
        }
      }
      if (!fits)
        break;
      fitting_rows += group_rows;
    }

    // Very small budgets may not fit a complete eight-row union. Fall back to
    // the old conservative bound in that case; each row chunk is still
    // resolved once and the existing short-batch arithmetic is retained.
    const std::uint32_t fallback_rows =
        std::min(available / used, rows - first);
    const std::uint32_t bounded_fallback =
        fallback_rows >= rows_per_compute_group
            ? fallback_rows / rows_per_compute_group * rows_per_compute_group
            : fallback_rows;
    const std::uint32_t rows_per_window =
        fitting_rows != 0 ? fitting_rows : bounded_fallback;
    route_windows.push_back(rows_per_window);
    const std::size_t window_ids =
        static_cast<std::size_t>(rows_per_window) * used;
    const std::size_t future_id_count =
        static_cast<std::size_t>(rows - first - rows_per_window) * used;
    const auto* window_experts =
        expert_ids_host_ + static_cast<std::size_t>(first) * used;
    const auto* future_experts = window_experts + window_ids;
    auto* window_slots =
        expert_slot_ids_host_ + static_cast<std::size_t>(first) * used;
    gufo::storage::ExpertCacheManager::ExpertResolveTelemetry demand_telemetry;
    const bool track_demand = verify_telemetry_rows_ != 0 && !prefill_phase &&
                              first + rows_per_window <= verify_telemetry_rows_;
    if (track_demand) {
      demand_telemetry.rows = rows_per_window;
      demand_telemetry.row_cold_experts =
          std::span(verify_row_cold_experts_).subspan(first, rows_per_window);
      demand_telemetry.row_cold_bytes =
          std::span(verify_row_cold_bytes_).subspan(first, rows_per_window);
      demand_telemetry.row_late_join_nanoseconds =
          std::span(verify_row_late_join_ns_).subspan(first, rows_per_window);
      demand_telemetry.row_demand_read_nanoseconds =
          std::span(verify_row_demand_read_ns_).subspan(first, rows_per_window);
    }
    // The same cache layer may have a previous window (prefill) or a previous
    // forward (decode) whose demand pins are waiting on a completion event.
    // Retire it before Resolve, which requires an empty pin set.
    if (!RetireLayerRelease(layer.layer_index, true, error_msg)) {
      UseScratch(base);
      return false;
    }
    if (!expert_cache_->Resolve(
            layer.layer_index,
            std::span<const std::int32_t>(window_experts, window_ids),
            std::span<std::int32_t>(window_slots, window_ids), error_msg,
            std::span<const std::int32_t>(future_experts, future_id_count),
            nullptr, true, prefill_phase, true, rows_per_window, true,
            track_demand ? &demand_telemetry : nullptr)) {
      UseScratch(base);
      return false;
    }
    // A failure between Resolve and the completion event must not strand the
    // window's demand pins.
    struct WindowPinGuard {
      const Executor* executor;
      std::uint32_t layer;
      bool armed{true};
      ~WindowPinGuard() {
        if (!armed || executor->expert_cache_ == nullptr)
          return;
        (void)hipStreamSynchronize(executor->stream_);
        executor->expert_cache_->Release(layer);
      }
    } window_pins{this, layer.layer_index};

    bool ok = true;
    for (std::uint32_t offset = 0; offset < rows_per_window;) {
      const auto absolute_row = first + offset;
      const auto group_remainder = absolute_row % rows_per_compute_group;
      const auto rows_to_group_end =
          group_remainder == 0 ? rows_per_compute_group
                               : rows_per_compute_group - group_remainder;
      const std::uint32_t count =
          std::min({rows_per_compute_group, rows_to_group_end,
                    rows_per_window - offset});
      const std::size_t chunk_id_count = static_cast<std::size_t>(count) * used;
      UseScratch(RowScratch(base, first + offset));
      ok = Check(hipMemcpyAsync(
                     s_.ids,
                     window_slots + static_cast<std::size_t>(offset) * used,
                     chunk_id_count * sizeof(std::int32_t),
                     hipMemcpyHostToDevice, stream_),
                 "expert slot IDs upload", error_msg) &&
           MoeExperts(
               resident_layer,
               x + static_cast<std::size_t>(first + offset) * c.hidden_size,
               out + static_cast<std::size_t>(first + offset) * c.hidden_size,
               count, error_msg, true, true);
      if (!ok)
        break;
      offset += count;
    }
    UseScratch(base);
    if (first + rows_per_window == rows) {
      prefetch_retirement.Retire();
      SubmitLookaheadPrefetch(lookahead, prefill_phase);
    }

    // Defer the pin release until the GEMV completion event is observed.
    // The stream-ordered slot upload above stays alive because every later
    // streamed layer captures its router IDs before reusing the host staging
    // buffer, and multi-window prefill retires the previous window before its
    // next Resolve.
    if (!RecordLayerRelease(layer.layer_index, error_msg))
      return false;
    window_pins.armed = false;
    if (!ok)
      return false;
    first += rows_per_window;
  }
  UseScratch(base);
  MoeEpilogueRows(out, rows, WmmaExperts(resident_layer, rows), defer_epilogue);
  if (!WriteRouteTrace(
          layer.layer_index, prefill_phase, rows, used,
          std::span<const std::int32_t>(expert_ids_host_, id_count),
          route_windows, {}, {}, {}, error_msg)) {
    UseScratch(base);
    return false;
  }
  return true;
}

bool Executor::StreamedMoeRowsDeskRoom(
    const DeviceLayer& layer, const float* x, float* out, std::uint32_t rows,
    std::uint32_t compute_group_rows, std::string* error_msg,
    std::span<const LookaheadPrediction> lookahead) const {
  const Config& c = config();
  const std::uint32_t used = c.num_experts_used;
  const std::uint32_t slots = expert_cache_->slots_for_layer(layer.layer_index);
  DeviceLayer resident_layer = Layer(layer.layer_index);
  resident_layer.experts_streamed = false;
  if (used == 0 || !DeskRoomHasSlotHeadroom(slots, used) || rows <= 64 ||
      expert_ids_host_ == nullptr || expert_slot_ids_host_ == nullptr ||
      expert_id_to_slot_host_ == nullptr) {
    moe_pending_ = false;
    AssignError(error_msg, "Desk/Room execution has invalid dimensions");
    return false;
  }
  assert(slots >= 2 * used + 1);
  const Scratch base = s_;
  const std::uint32_t group_rows =
      std::max<std::uint32_t>(1, compute_group_rows);
  const std::size_t groups = (rows + group_rows - 1) / group_rows;
  std::vector<std::uint8_t> seen(c.num_experts, 0);
  std::vector<std::uint32_t> frequencies(c.num_experts, 0);
  std::uint64_t unique_sum = 0;
  std::uint32_t max_unique = 0;
  for (std::uint32_t first = 0; first < rows; first += group_rows) {
    std::fill(seen.begin(), seen.end(), 0);
    const std::uint32_t count = std::min(group_rows, rows - first);
    std::uint32_t unique = 0;
    for (std::uint32_t row = 0; row < count; ++row) {
      for (std::uint32_t route = 0; route < used; ++route) {
        const auto expert =
            expert_ids_host_[static_cast<std::size_t>(first + row) * used +
                             route];
        if (expert < 0 || static_cast<std::uint32_t>(expert) >= c.num_experts) {
          UseScratch(base);
          AssignError(error_msg, "router selected an out-of-range expert ID");
          return false;
        }
        auto& frequency = frequencies[static_cast<std::uint32_t>(expert)];
        if (frequency != std::numeric_limits<std::uint32_t>::max())
          ++frequency;
        if (!seen[static_cast<std::uint32_t>(expert)]) {
          seen[static_cast<std::uint32_t>(expert)] = 1;
          ++unique;
        }
      }
    }
    unique_sum += unique;
    max_unique = std::max(max_unique, unique);
  }

  const double mean_unique = static_cast<double>(unique_sum) / groups;
  const auto estimated_room =
      static_cast<std::uint32_t>(std::ceil(std::max<double>(
          used, mean_unique - static_cast<double>(max_unique) * 0.5)));
  const std::uint32_t room_target =
      std::clamp(std::max(estimated_room, (slots + 1) / 2), used, slots - 1);
  const std::uint32_t desk_capacity = slots - room_target;
  std::vector<std::pair<std::uint32_t, std::int32_t>> ranked;
  ranked.reserve(c.num_experts);
  for (std::uint32_t expert = 0; expert < c.num_experts; ++expert) {
    if (frequencies[expert] != 0)
      ranked.emplace_back(frequencies[expert],
                          static_cast<std::int32_t>(expert));
  }
  std::sort(ranked.begin(), ranked.end(),
            [](const auto& left, const auto& right) {
              return left.first != right.first ? left.first > right.first
                                               : left.second < right.second;
            });
  std::vector<std::int32_t> resident_experts;
  std::vector<std::int32_t> room_group;
  std::vector<std::uint8_t> is_resident(c.num_experts, 0);
  resident_experts.reserve(std::min<std::size_t>(ranked.size(), slots));
  room_group.reserve(ranked.size());
  for (const auto& [frequency, expert] : ranked) {
    (void)frequency;
    // Desk/Room reads this pinned host map directly. The executor's streamed
    // path is driven by one scheduler thread, so it cannot race cache updates.
    if (expert_id_to_slot_host_[static_cast<std::size_t>(layer.layer_index) *
                                    c.num_experts +
                                static_cast<std::uint32_t>(expert)] >= 0) {
      resident_experts.push_back(expert);
      is_resident[static_cast<std::uint32_t>(expert)] = 1;
    } else {
      room_group.push_back(expert);
    }
  }
  const std::size_t desk_keep_count =
      std::min<std::size_t>(desk_capacity, resident_experts.size());
  const std::vector<std::int32_t> desk_keep(
      resident_experts.begin(), resident_experts.begin() + desk_keep_count);
  const std::vector<std::int32_t> desk_release(
      resident_experts.begin() + desk_keep_count, resident_experts.end());
  std::vector<std::int32_t> desk_slots(resident_experts.size());
  if (!RetireLayerRelease(layer.layer_index, true, error_msg)) {
    UseScratch(base);
    return false;
  }
  if (!expert_cache_->PinDesk(layer.layer_index, resident_experts, desk_slots,
                              error_msg, true)) {
    UseScratch(base);
    return false;
  }
  struct DeskLease {
    gufo::storage::ExpertCacheManager* manager;
    std::uint32_t layer;
    const std::vector<std::int32_t>& experts;
    ~DeskLease() { manager->ReleaseDesk(layer, experts); }
  } desk_lease{expert_cache_.get(), layer.layer_index, resident_experts};

  const std::uint32_t room_slots =
      static_cast<std::uint32_t>(slots - desk_keep_count);
  if (room_slots < used) {
    AssignError(error_msg, "Desk/Room leaves too few slots for one token");
    UseScratch(base);
    return false;
  }
  const auto room_plan = PlanDeskRoomPrefetch(
      room_slots, static_cast<std::uint32_t>(room_group.size()), used);
  if (room_plan.compute_slots < used) {
    AssignError(error_msg,
                "Desk/Room prefetch leaves too few slots for one token");
    UseScratch(base);
    return false;
  }
  const std::size_t prefetch_slots = room_plan.prefetch_slots;
  const std::size_t room_compute_slots = room_plan.compute_slots;
  std::vector<std::uint8_t> selected(c.num_experts, 0);
  std::vector<RouteTracePass> route_passes;
  const std::size_t pair_count = static_cast<std::size_t>(rows) * used;
  const auto* group_ids = expert_ids_host_;
  auto* pair_slots = expert_slot_ids_host_;
  UseScratch(base);
  const auto run_pass = [&](std::span<const std::int32_t> pass_experts,
                            std::span<const std::int32_t> pass_routes,
                            std::span<const std::int32_t> prefetch_routes,
                            bool final_pass) {
    if (pass_routes.empty())
      return true;
    std::vector<std::int32_t> resolved_slots(pass_routes.size());
    if (!expert_cache_->Resolve(layer.layer_index, pass_routes, resolved_slots,
                                error_msg, {}, nullptr, true, true, true, rows,
                                true)) {
      std::fill(selected.begin(), selected.end(), 0);
      expert_cache_->Release(layer.layer_index);
      return false;
    }
    route_passes.push_back(
        {0, rows,
         std::vector<std::int32_t>(pass_routes.begin(), pass_routes.end())});
    for (const auto expert : pass_experts)
      selected[static_cast<std::uint32_t>(expert)] = 1;
    // Rows owned by another pass stay -1: RoutedCompact, ExpertCounts and the
    // MMQ id map all skip a negative slot, so every pair is computed by
    // exactly one pass and a later pass cannot overwrite an earlier pass's
    // down rows with another expert's weights.
    std::fill_n(pair_slots, pair_count, -1);
    std::size_t route_index = 0;
    for (std::size_t pair = 0; pair < pair_count; ++pair) {
      const auto expert = group_ids[pair];
      if (!selected[static_cast<std::uint32_t>(expert)])
        continue;
      if (route_index >= resolved_slots.size()) {
        AssignError(error_msg, "Desk/Room route ownership is inconsistent");
        std::fill(selected.begin(), selected.end(), 0);
        (void)hipStreamSynchronize(stream_);
        expert_cache_->Release(layer.layer_index);
        return false;
      }
      const auto slot = resolved_slots[route_index++];
      if (slot < 0 || static_cast<std::uint32_t>(slot) >= slots) {
        AssignError(error_msg, "Desk/Room resolve returned an invalid slot");
        std::fill(selected.begin(), selected.end(), 0);
        (void)hipStreamSynchronize(stream_);
        expert_cache_->Release(layer.layer_index);
        return false;
      }
      pair_slots[pair] = slot;
    }
    std::fill(selected.begin(), selected.end(), 0);
    if (route_index != resolved_slots.size()) {
      AssignError(error_msg, "Desk/Room route ownership is inconsistent");
      expert_cache_->Release(layer.layer_index);
      return false;
    }
    bool ok = Check(hipMemcpyAsync(s_.ids, pair_slots,
                                   pair_count * sizeof(std::int32_t),
                                   hipMemcpyHostToDevice, stream_),
                    "Desk/Room slot IDs upload", error_msg) &&
              MoeExperts(resident_layer, x, out, rows, error_msg, true, true,
                         {}, /*partial_routes=*/true);
    if (ok && prefetch_slots != 0 && !prefetch_routes.empty()) {
      std::string prefetch_error;
      if (!expert_cache_->Prefetch(layer.layer_index, prefetch_routes,
                                   prefetch_slots, &prefetch_error, true,
                                   false)) {
        expert_cache_->FinishPrefetch(layer.layer_index);
      }
    }
    if (ok && final_pass)
      SubmitLookaheadPrefetch(lookahead, true);
    const hipError_t record = hipEventRecord(expert_ids_ready_, stream_);
    const bool drained =
        record == hipSuccess
            ? hipEventSynchronize(expert_ids_ready_) == hipSuccess
            : hipStreamSynchronize(stream_) == hipSuccess;
    expert_cache_->Release(layer.layer_index);
    if (!ok)
      return false;
    if (!drained) {
      AssignError(error_msg, "waiting for whole-chunk expert pass failed");
      return false;
    }
    return true;
  };

  std::vector<std::vector<std::int32_t>> room_passes;
  for (std::size_t room_first = 0; room_first < room_group.size();
       room_first += room_compute_slots) {
    const std::size_t room_count = std::min<std::size_t>(
        room_compute_slots, room_group.size() - room_first);
    room_passes.emplace_back(
        room_group.begin() + static_cast<std::ptrdiff_t>(room_first),
        room_group.begin() +
            static_cast<std::ptrdiff_t>(room_first + room_count));
  }
  std::vector<std::int32_t> room_batch_of(c.num_experts, -1);
  for (std::size_t batch = 0; batch < room_passes.size(); ++batch) {
    for (const auto expert : room_passes[batch])
      room_batch_of[static_cast<std::uint32_t>(expert)] =
          static_cast<std::int32_t>(batch);
  }
  std::vector<std::int32_t> resident_routes;
  resident_routes.reserve(pair_count);
  std::vector<std::vector<std::int32_t>> room_routes(room_passes.size());
  std::vector<std::uint8_t> pair_owners(pair_count, 0);
  for (std::size_t pair = 0; pair < pair_count; ++pair) {
    const auto expert = group_ids[pair];
    const auto expert_index = static_cast<std::uint32_t>(expert);
    if (is_resident[expert_index]) {
      resident_routes.push_back(expert);
    } else {
      const auto batch = room_batch_of[expert_index];
      if (batch < 0) {
        AssignError(error_msg, "routed expert is absent from Desk and Room");
        UseScratch(base);
        return false;
      }
      room_routes[static_cast<std::size_t>(batch)].push_back(expert);
    }
    if (++pair_owners[pair] != 1) {
      AssignError(error_msg, "routed pair has multiple Desk/Room owners");
      UseScratch(base);
      return false;
    }
  }
  std::size_t routed_pairs = resident_routes.size();
  for (const auto& routes : room_routes)
    routed_pairs += routes.size();
  if (routed_pairs != pair_count) {
    AssignError(error_msg, "Desk/Room does not cover every routed pair");
    UseScratch(base);
    return false;
  }

  if (!resident_experts.empty()) {
    const std::span<const std::int32_t> prefetch_first_room =
        room_routes.empty()
            ? std::span<const std::int32_t>{}
            : std::span<const std::int32_t>(room_routes.front());
    if (!run_pass(resident_experts, resident_routes, prefetch_first_room,
                  room_passes.empty())) {
      UseScratch(base);
      return false;
    }
  }
  // The non-kept resident experts have already written all of their routed
  // down_e rows in Pass 0, so their slots become Room capacity now.
  expert_cache_->ReleaseDesk(layer.layer_index, desk_release);
  if (resident_experts.empty() && prefetch_slots != 0 && !room_routes.empty()) {
    std::string prefetch_error;
    if (!expert_cache_->Prefetch(layer.layer_index, room_routes.front(),
                                 prefetch_slots, &prefetch_error, true,
                                 false)) {
      expert_cache_->FinishPrefetch(layer.layer_index);
    }
  }
  for (std::size_t room_index = 0; room_index < room_passes.size();
       ++room_index) {
    const std::span<const std::int32_t> prefetch_next =
        room_index + 1 == room_passes.size()
            ? std::span<const std::int32_t>{}
            : std::span<const std::int32_t>(room_routes[room_index + 1]);
    if (!run_pass(room_passes[room_index], room_routes[room_index],
                  prefetch_next, room_index + 1 == room_passes.size())) {
      UseScratch(base);
      return false;
    }
  }
  UseScratch(base);
  MoeEpilogueRows(out, rows, WmmaExperts(resident_layer, rows));
  const std::array<std::uint32_t, 1> route_windows{rows};
  if (!WriteRouteTrace(
          layer.layer_index, true, rows, used,
          std::span<const std::int32_t>(expert_ids_host_,
                                        static_cast<std::size_t>(rows) * used),
          route_windows, route_passes, desk_keep, resident_experts,
          error_msg)) {
    UseScratch(base);
    return false;
  }
  return true;
}

}  // namespace gufo::models::qwen4exp::rocm
