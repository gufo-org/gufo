#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"

#include "src/families/qwen/qwen4exp_engine/rocm/executor_internal.hpp"
#include "src/platform/os/module.hpp"
#include "src/runtime/hip/arch.hpp"
#include "src/runtime/hip/buffer_sink.hpp"

namespace gufo::models::qwen4exp::rocm {

std::shared_ptr<SnapshotAllocator> Executor::GetSnapshotAllocator() const {
  std::call_once(snapshot_allocator_once_, [&] {
    // Admission reserved the lazy scratch; snapshots must not consume it.
    snapshot_allocator_ = std::make_shared<SnapshotAllocator>(
        DeferredScratchBytes() + kSnapshotDeviceSlackBytes);
  });
  return snapshot_allocator_;
}

void SnapshotState::Preserve(std::uint32_t position, std::uint32_t mtp_position,
                             std::uint32_t blocks, std::uint32_t mtp_blocks,
                             bool detach) const {
  std::unique_ptr<gufo::hip::SnapshotTransfer> transfer;
  for (auto& region : regions_) {
    auto rows = region.draft ? mtp_position : position;
    if (region.pooled)
      rows = region.draft ? mtp_blocks : blocks;
    const auto keep = std::uint64_t{rows} * region.row_bytes;
    if (keep < region.pending_bytes) {
      if (!transfer)
        transfer = registry_->allocator->Transfer();
      transfer->Copy(region.host + keep,
                     static_cast<const std::uint8_t*>(region.device) + keep,
                     region.pending_bytes - keep);
      region.pending_bytes = keep;
    }
    if (detach)
      region.live_bytes = std::min(region.live_bytes, keep);
  }
}

void SnapshotState::Materialize() const {
  std::lock_guard lock(registry_->mutex);
  if (registry_->failure)
    std::rethrow_exception(registry_->failure);
  MaterializeLocked();
}

void SnapshotState::MaterializeLocked() const {
  const auto transfer = registry_->allocator->Transfer();
  for (const auto& region : regions_) {
    PopulateSnapshotPrefix(region.host, region.bytes);
    for (const auto& saved : region.saved)
      transfer->Enqueue(region.host + saved.offset, saved.chunk->device,
                        saved.bytes);
  }
  transfer->Finish();
  Preserve(0, 0, 0, 0, false);
  if (mutable_storage_) {
    PopulateSnapshotPrefix(payload_ + mutable_offset_, mutable_bytes_);
    transfer->Copy(payload_ + mutable_offset_, mutable_device_, mutable_bytes_);
    mutable_storage_.reset();
  }
  if (extra_storage_) {
    for (const auto& extra : extras_)
      transfer->Enqueue(payload_ + extra.offset, extra.device, extra.bytes);
    transfer->Finish();
    extras_.clear();
    extra_storage_.reset();
  }
  for (auto& region : regions_)
    region.saved.clear();
}

std::uint64_t SnapshotState::DeviceBytes() const {
  std::lock_guard lock(registry_->mutex);
  std::uint64_t bytes = (mutable_storage_ ? mutable_bytes_ : 0) +
                        (extra_storage_ ? extra_bytes_ : 0);
  std::vector<const SnapshotBlock*> blocks;
  for (const auto& region : regions_)
    for (const auto& saved : region.saved) {
      const auto* block = saved.chunk->block.get();
      if (std::find(blocks.begin(), blocks.end(), block) == blocks.end()) {
        blocks.push_back(block);
        bytes += block->capacity;
      }
    }
  return bytes;
}

void SnapshotRegistry::Preserve(std::uint32_t position,
                                std::uint32_t mtp_position,
                                std::uint32_t blocks,
                                std::uint32_t mtp_blocks) {
  struct Group {
    void* device;
    std::uint64_t keep;
    std::uint64_t end;
    std::vector<std::pair<SnapshotState::Region*, std::size_t>> regions;
  };
  std::vector<std::shared_ptr<SnapshotState>> snapshots;
  std::vector<Group> groups;
  std::vector<std::shared_ptr<SnapshotBlock>> available;
  // Only overwritten rows need backing storage. Appending borrows K/V in
  // place and does not allocate another context's worth of device pages.
  for (auto it = reserve.begin(); it != reserve.end();) {
    if (auto block = it->lock()) {
      if (block->chunks == 0)
        block->used = 0;
      if (block->used < block->capacity &&
          block->capacity - block->used <= kSnapshotReuseBytes)
        available.push_back(std::move(block));
      ++it;
    } else {
      it = reserve.erase(it);
    }
  }
  for (auto it = pending.begin(); it != pending.end();) {
    if (auto snapshot = it->lock()) {
      for (auto& region : snapshot->regions_) {
        auto rows = region.draft ? mtp_position : position;
        if (region.pooled)
          rows = region.draft ? mtp_blocks : blocks;
        const auto keep = std::uint64_t{rows} * region.row_bytes;
        if (keep < region.pending_bytes) {
          auto group = std::find_if(
              groups.begin(), groups.end(),
              [&](const auto& entry) { return entry.device == region.device; });
          if (group == groups.end()) {
            groups.push_back({region.device,
                              keep,
                              region.pending_bytes,
                              {{&region, snapshots.size()}}});
          } else {
            group->end = std::max(group->end, region.pending_bytes);
            group->regions.emplace_back(&region, snapshots.size());
          }
        }
      }
      snapshots.push_back(std::move(snapshot));
      ++it;
    } else {
      it = pending.erase(it);
    }
  }
  struct Copy {
    void* device;
    std::uint64_t begin;
    std::uint64_t end;
    std::vector<SnapshotState::Region*> regions;
    std::vector<std::size_t> owners;
  };
  std::vector<Copy> copies;
  for (const auto& group : groups) {
    std::vector<std::uint64_t> ends{group.keep};
    for (const auto& [region, owner] : group.regions) {
      (void)owner;
      ends.push_back(region->pending_bytes);
    }
    std::sort(ends.begin(), ends.end());
    ends.erase(std::unique(ends.begin(), ends.end()), ends.end());
    for (std::size_t index = 1; index < ends.size(); ++index) {
      Copy copy{group.device, ends[index - 1], ends[index], {}, {}};
      for (const auto& [region, owner] : group.regions)
        if (region->pending_bytes >= copy.end) {
          copy.regions.push_back(region);
          copy.owners.push_back(owner);
        }
      copies.push_back(std::move(copy));
    }
  }
  // Pack rows with the same consumers together across layers. Each consumer
  // set gets one allocation, so protecting a deep prefix avoids dozens of
  // small allocations. A short checkpoint retains only its own rows and at
  // most bounded slack from a reused block belonging to other consumers.
  std::stable_sort(copies.begin(), copies.end(),
                   [](const auto& left, const auto& right) {
                     return left.owners < right.owners;
                   });
  std::uint64_t capacity = 0;
  for (const auto& block : available)
    capacity += block->capacity - block->used;
  // Allocate before enqueuing any copy or changing a checkpoint. Allocation
  // failure then leaves the source and every retained checkpoint intact.
  std::vector<std::uint64_t> commits;
  std::uint64_t needed = 0;
  for (std::size_t first = 0; first < copies.size();) {
    auto last = first;
    std::uint64_t bytes = 0;
    while (last < copies.size() &&
           copies[last].owners == copies[first].owners) {
      bytes += copies[last].end - copies[last].begin;
      ++last;
    }
    const auto reused = std::min(capacity, bytes);
    capacity -= reused;
    bytes -= reused;
    if (bytes != 0) {
      commits.push_back(bytes);
      needed += bytes;
    }
    first = last;
  }
  bool device = needed == 0 || allocator->Fits(needed);
  if (device) {
    try {
      for (const auto bytes : commits) {
        auto block = std::make_shared<SnapshotBlock>(allocator, bytes);
        reserve.push_back(block);
        available.push_back(std::move(block));
      }
    } catch (const SnapshotDeviceExhausted&) {
      device = false;
    }
  }
  if (!device) {
    // No device room for the overwritten rows: move each affected checkpoint
    // into its host payload, which the snapshot budget already charges. This
    // also releases the device copies it held from earlier rewinds.
    std::vector<bool> affected(snapshots.size());
    for (const auto& copy : copies)
      for (const auto owner : copy.owners)
        affected[owner] = true;
    for (std::size_t index = 0; index < snapshots.size(); ++index)
      if (affected[index])
        snapshots[index]->MaterializeLocked();
    copies.clear();
    available.clear();
  }
  std::size_t block_index = 0;
  std::unique_ptr<gufo::hip::SnapshotTransfer> transfer;
  for (auto& copy : copies) {
    for (auto begin = copy.begin; begin < copy.end;) {
      if (block_index < available.size() &&
          available[block_index]->used == available[block_index]->capacity)
        ++block_index;
      if (block_index >= available.size())
        throw std::logic_error(
            "snapshot protection exceeded allocated storage");
      auto& used = available[block_index]->used;
      const auto bytes =
          std::min(available[block_index]->capacity - used, copy.end - begin);
      auto chunk = std::make_shared<SnapshotChunk>();
      chunk->block = available[block_index];
      ++chunk->block->chunks;
      chunk->device =
          static_cast<std::uint8_t*>(chunk->block->storage.get()) + used;
      if (!transfer)
        transfer = allocator->Transfer();
      transfer->Enqueue(chunk->device,
                        static_cast<const std::uint8_t*>(copy.device) + begin,
                        bytes, hipMemcpyDeviceToDevice);
      for (auto* region : copy.regions)
        region->saved.push_back({begin, bytes, chunk});
      used += bytes;
      begin += bytes;
    }
  }
  if (transfer)
    transfer->Finish();
  for (const auto& snapshot : snapshots) {
    for (auto& region : snapshot->regions_) {
      auto rows = region.draft ? mtp_position : position;
      if (region.pooled)
        rows = region.draft ? mtp_blocks : blocks;
      const auto keep = std::uint64_t{rows} * region.row_bytes;
      region.pending_bytes = std::min(region.pending_bytes, keep);
      region.live_bytes = std::min(region.live_bytes, keep);
    }
  }
}

void Session::PreserveSnapshots(std::uint32_t position,
                                std::uint32_t mtp_position) const {
  if (!snapshots_ || (position >= snapshot_position_ &&
                      mtp_position >= snapshot_mtp_position_))
    return;
  std::lock_guard lock(snapshots_->mutex);
  if (snapshots_->failure)
    std::rethrow_exception(snapshots_->failure);
  const auto ratio = owner_->config().compress_ratio;
  snapshots_->Preserve(position, mtp_position,
                       ratio ? std::min(blocks_, position / ratio) : 0,
                       ratio ? std::min(mtp_.blocks, mtp_position / ratio) : 0);
  snapshot_position_ = std::min(snapshot_position_, position);
  snapshot_mtp_position_ = std::min(snapshot_mtp_position_, mtp_position);
}

Session::~Session() {
  try {
    PreserveSnapshots(0, 0);
  } catch (...) {
    // The backing device may be lost. Leave retained checkpoints readable as
    // failures instead of allowing a later reader to touch freed allocations.
    std::lock_guard lock(snapshots_->mutex);
    snapshots_->failure = std::current_exception();
  }
  TrimRollback(0);
  (void)hipFree(rollback_table_);
  (void)hipFree(ring_allocation_);
  (void)hipFree(screen_inputs_);
  for (auto& [key, exec] : graphs_) {
    (void)hipGraphExecDestroy(exec);
  }
  lora_.reset();
  retired_lora_.reset();
  state_.reset();
}

void Session::RestoreVisionLayout(const qwen::vision::RopeLayout& layout,
                                  hipStream_t stream) {
  layout.Validate(max_context_);
  const auto* previous = vision_input_.rope();
  vision_input_.RestoreLayout(layout, stream);
  for (auto& attention : attention_)
    attention.rope = vision_input_.rope();
  if (previous != vision_input_.rope()) {
    for (const auto& [key, graph] : graphs_)
      (void)hipGraphExecDestroy(graph);
    graphs_.clear();
    warmed_.clear();
  }
}

void Session::PrepareVision(hipStream_t stream) {
  vision_input_.PrepareRope(stream);
  for (auto& attention : attention_)
    attention.rope = vision_input_.rope();
}

void Session::ConfigureVision(
    std::shared_ptr<const qwen::vision::Prompt> prompt,
    std::shared_ptr<qwen::vision::Encoder> encoder, hipStream_t stream) {
  if (prompt)
    prompt->rope.Validate(max_context_);
  const auto* previous = vision_input_.rope();
  vision_input_.Configure(std::move(prompt), std::move(encoder), stream);
  for (auto& attention : attention_)
    attention.rope = vision_input_.rope();
  if (previous != vision_input_.rope()) {
    for (const auto& [key, graph] : graphs_)
      (void)hipGraphExecDestroy(graph);
    graphs_.clear();
    warmed_.clear();
  }
}

void Session::SetCancellationCheck(std::function<bool()> check) {
  cancelled_ = false;
  is_cancelled_ = std::move(check);
  vision_input_.SetCancellationCheck(is_cancelled_);
}

bool Session::CheckCancellation(std::string* error) const {
  try {
    cancelled_ = cancelled_ || (is_cancelled_ && is_cancelled_());
  } catch (...) {
    cancelled_ = true;
  }
  if (cancelled_) {
    AssignError(error, "generation cancelled");
    return false;
  }
  return true;
}

std::size_t Session::AllocatedBytes() const noexcept {
  return allocated_bytes_ + rollback_bytes_ + vision_input_.Bytes();
}

PrefillCheckpoint::~PrefillCheckpoint() {
  if (!state)
    return;
  source->snapshot_position_ =
      std::max(source->snapshot_position_, state->snapshot_position_);
  source->snapshot_mtp_position_ =
      std::max(source->snapshot_mtp_position_, state->snapshot_mtp_position_);
  // The view owns no cache allocations. Its borrowed rows belong to source.
  state->snapshots_.reset();
}

std::size_t Executor::CheckpointSlotBytes(const Session& session) const {
  const auto& c = config();
  const MixerHeads& heads = model_->trunk_heads();
  std::size_t floats =
      has_mtp() ? std::size_t{options_.max_speculative} * c.HcDim() : 0;
  for (const auto& linear : session.linear_)
    if (linear.state)
      floats += std::size_t{c.ssm_conv_kernel - 1} * heads.SsmConvChannels() +
                std::size_t{heads.ssm_v} * heads.ssm_dim * heads.ssm_dim;
  if (c.ple_layer >= 0)
    floats += std::size_t{c.PleConvHistory()} * c.HcDim();
  if (dflash2())  // the drafter's window (PrefillCheckpoint::dflash_window)
    floats += std::size_t{kDflashPrefillRows} * c.hidden_size / 2;
  return floats * sizeof(float);
}

bool Executor::ReservePrefillCheckpoint(const Session& session) const {
  if (checkpoint_storage_[0])
    return true;
  try {
    // Forward scratch is shared by the executor. The checkpoint is frozen
    // into private snapshot storage before another session can reuse it.
    // DeferredScratchBytes reserved it, so it may take its own reservation.
    checkpoint_storage_[0] =
        GetSnapshotAllocator()->AllocateReserved(CheckpointSlotBytes(session));
  } catch (const SnapshotDeviceExhausted&) {
    return false;
  }
  return true;
}

void Executor::ReleasePassCheckpointStorage() const noexcept {
  for (std::uint32_t slot = 1; slot < kMaxPassCheckpoints; ++slot)
    checkpoint_storage_[slot].reset();
}

std::unique_ptr<PrefillCheckpoint> Executor::MakePrefillCheckpoint(
    Session& source, std::span<const std::int32_t> tokens, std::uint32_t prefix,
    std::string* error_msg, std::uint32_t slot, std::uint32_t previous) const {
  if (!MaterializeGdn(source, error_msg))
    return nullptr;
  // Any prefix of a text pass: the recurrences store their state when they
  // reach its last row, convolution and PLE histories copy the rows before
  // it, attention splits its query groups there (as a pass ending there
  // would), and the K/V rows and raw indexer keys before it stay in place
  // because the ring holds top_k + max_batch rows.
  if (source.owner_ != this || prefix == 0 || prefix > tokens.size() ||
      slot >= kMaxPassCheckpoints || previous >= prefix ||
      !source.VisionLayout().images.empty()) {
    AssignError(error_msg, "prefill checkpoint must be in a text pass");
    return nullptr;
  }
  const auto& c = config();
  auto checkpoint = std::make_unique<PrefillCheckpoint>();
  checkpoint->source = &source;
  checkpoint->tokens = prefix;
  checkpoint->hidden_rows =
      source.mtp_enabled_
          ? std::min(prefix - previous, options_.max_speculative)
          : 0;
  checkpoint->logits.resize(c.vocab_size);
  checkpoint->state.reset(new Session);
  auto& view = *checkpoint->state;
  view.owner_ = this;
  view.max_context_ = source.max_context_;
  view.index_capacity_ = source.index_capacity_;
  view.position_ = source.position_ + prefix;
  view.mtp_enabled_ = source.mtp_enabled_;
  view.attention_ = source.attention_;
  view.linear_.resize(source.linear_.size());
  view.blocks_ =
      c.compress_ratio > 0 ? view.position_ / c.compress_ratio : source.blocks_;
  view.mtp_ = source.mtp_;
  if (source.mtp_enabled_) {
    view.mtp_.position = view.position_ - 1;
    view.mtp_.blocks = c.compress_ratio > 0
                           ? view.mtp_.position / c.compress_ratio
                           : source.mtp_.blocks;
    if (prefix > 1)
      view.mtp_.residual_valid = false;
  }
  view.ngram_ = source.ngram_;
  std::vector<std::uint32_t> rows(std::size_t{prefix} * c.ple_heads);
  if (c.ple_layer >= 0)
    HashNgramRows(c, view.ngram_, tokens.first(prefix), rows);
  if (!source.snapshots_)
    source.snapshots_ =
        std::make_shared<SnapshotRegistry>(GetSnapshotAllocator());
  if (!source.snapshot_lineage_)
    source.snapshot_lineage_ = std::make_shared<SnapshotLineage>();
  view.snapshots_ = source.snapshots_;
  view.snapshot_lineage_ = source.snapshot_lineage_;
  const MixerHeads& heads = trunk_heads();
  const auto conv =
      std::size_t{c.ssm_conv_kernel - 1} * heads.SsmConvChannels();
  const auto recurrent =
      std::size_t{heads.ssm_v} * heads.ssm_dim * heads.ssm_dim;
  if (slot == 0 && !checkpoint_storage_[0]) {
    AssignError(error_msg, "prefill checkpoint arena is not reserved");
    return nullptr;
  }
  if (!checkpoint_storage_[slot]) {
    // Slots above 0 are not reserved: without device headroom the pass ends
    // at the previous checkpoint instead.
    try {
      checkpoint_storage_[slot] =
          GetSnapshotAllocator()->Allocate(CheckpointSlotBytes(source));
    } catch (const std::exception& error) {
      AssignError(error_msg, error.what());
      return nullptr;
    }
  }
  auto* storage = static_cast<float*>(checkpoint_storage_[slot].get());
  for (std::size_t il = 0; il < source.linear_.size(); ++il) {
    if (!source.linear_[il].state)
      continue;
    view.linear_[il].conv_state = storage;
    storage += conv;
    view.linear_[il].state = storage;
    storage += recurrent;
  }
  if (c.ple_layer >= 0) {
    view.ple_history_ = storage;
    storage += std::size_t{c.PleConvHistory()} * c.HcDim();
  }
  if (source.mtp_enabled_) {
    view.mtp_.target_hidden = storage;
    storage += std::size_t{options_.max_speculative} * c.HcDim();
  }
  if (dflash2())
    checkpoint->dflash_window = storage;
  return checkpoint;
}

void Session::TrimRollback(std::uint32_t depth) noexcept {
  // Every caller discards or overwrites the recurrent state.
  gdn_pending_ = 0;
  chain_rows_ = 0;
  gdn_conv_pending_ = 0;
  chain_spec_ = false;
  if (depth >= rollback_depth_)
    return;
  // Keep graphs whose rows still exist. Deeper verifier graphs capture
  // discarded pointers; ordinary decode and MTP graphs do not.
  for (auto it = graphs_.begin(); it != graphs_.end();) {
    if ((it->first & (std::uint64_t{1} << 32)) != 0 &&
        (it->first & (std::uint64_t{1} << 40)) == 0 &&
        (it->first & 0xFFFFU) > depth + 1) {
      (void)hipGraphExecDestroy(it->second);
      it = graphs_.erase(it);
    } else {
      ++it;
    }
  }
  for (auto row = depth; row < rollback_depth_; ++row) {
    (void)hipFree(rollback_allocations_[row]);
    for (auto& layer : linear_) {
      layer.conv_snapshots.rows[row] = nullptr;
      layer.state_snapshots.rows[row] = nullptr;
    }
    ple_snapshots_.rows[row] = nullptr;
  }
  rollback_allocations_.resize(depth);
  rollback_depth_ = depth;
  rollback_bytes_ = owner_->RollbackBytes(depth);
  ngram_snapshots_.resize(depth);
}

void Session::Reset(bool reuse_scratch) {
  // Reset leaves append-only rows intact. Preserve them at the first write
  // that would overwrite them, allowing cancellation to resume by rewind.
  // Scratch is overwritten by the next verification. Retaining its stable
  // addresses also retains the graphs; freeing it at every cache reassignment
  // makes later MTP or DFlash2 requests allocate and record those shapes
  // again (two verifier graphs and their rollback rows per request). Its full
  // bound is already included in speculative SessionBytes and AllocatedBytes.
  gdn_pending_ = 0;
  chain_rows_ = 0;
  gdn_conv_pending_ = 0;
  chain_spec_ = false;
  if (!reuse_scratch)
    TrimRollback(0);
  snapshot_lineage_.reset();
  position_ = 0;
  spec_tokens_ = 0;
  ngram_.Reset();
  mtp_.position = 0;
  mtp_.residual_valid = false;
  mtp_.blocks = 0;
  projection_epoch_ = 0;
  const Config& c = owner_->config();
  const auto zero = [&](void* pointer, std::size_t bytes) {
    const auto result = hipMemsetAsync(pointer, 0, bytes, owner_->stream());
    // Adapter invalidation may report success only after every zero fill was
    // submitted and completed. Keep legacy cleanup's error policy unchanged.
    if (result != hipSuccess && continuation_hooks_)
      throw std::runtime_error(hipGetErrorString(result));
  };
  const MixerHeads& heads = owner_->trunk_heads();
  for (auto& l : linear_) {
    if (l.state != nullptr) {
      zero(l.conv_state, static_cast<std::size_t>(c.ssm_conv_kernel - 1) *
                             heads.SsmConvChannels() * sizeof(float));
      zero(l.state, static_cast<std::size_t>(heads.ssm_v) * heads.ssm_dim *
                        heads.ssm_dim * sizeof(float));
    }
  }
  blocks_ = 0;
  if (ple_history_ != nullptr) {
    zero(ple_history_, static_cast<std::size_t>(c.PleConvHistory()) *
                           c.HcDim() * sizeof(float));
  }
}

Executor::~Executor() {
  if (counting_)
    return;  // it never owned anything
  // Readers write pinned staging memory; drain them before freeing it,
  // including when a forward failed before reaching PLE.
  if (ple_pending_ || prefetch_.pending) {
    (void)ngram_->WaitRead();
  }
  (void)hipFree(batch_logits_);
  (void)hipFree(batch_steer_scales_);
  (void)hipFree(attn_batch_table_);
  (void)hipFree(attn_batch_partials_);
  (void)hipFree(attn_batch_lists_);
  (void)hipFree(attn_batch_counts_);
  (void)hipFree(hook_park_);
  (void)hipFree(wide_controls_);
  for (float* p : wide_allocations_)
    (void)hipFree(p);
  (void)hipFree(verification_penalties_);
  (void)hipFree(dflash_small_);
  (void)hipFree(dflash_wide_);
  for (void* p : allocations_) {
    (void)hipFree(p);
  }
  for (const auto& [key, plan] : step_plans_)
    (void)hipFree(plan.device);
  host_allocations_.Reset();
  if (blas_ != nullptr) {
    (void)hipblasDestroy(blas_);
  }
  if (counts_ready_ != nullptr) {
    (void)hipEventDestroy(counts_ready_);
  }
  for (hipEvent_t event :
       {side_start_, side_done_, prefetch_fork_, prefetch_done_, step_fork_}) {
    if (event != nullptr)
      (void)hipEventDestroy(event);
  }
  if (side_stream_ != nullptr)
    (void)hipStreamDestroy(side_stream_);
  if (beside_stream_ != nullptr)
    (void)hipStreamDestroy(beside_stream_);
  if (stream_ != nullptr) {
    qwen4exp_mmq_release_stream(stream_);
    (void)hipStreamDestroy(stream_);
  }
}

void Executor::SetWidths(const Options& options, std::string* error_msg) {
  options_.max_batch = std::max<std::uint32_t>(1, options.max_batch);
  narrow_batch_ = options.narrow_batch == 0
                      ? options_.max_batch
                      : std::min(options.narrow_batch, options_.max_batch);
  if (model_->tp_world_size() > 1) {
    options_.max_batch = std::min(options_.max_batch, 2 * narrow_batch_);
  } else if (narrow_batch_ < options_.max_batch) {
    // Wide passes run on their own scratch, mapped only while they run
    // (#952), at the narrowest of several widths that fits. Without demand
    // mapping, every pass is narrow.
    std::size_t rows = 0;
    for (std::uint32_t width =
             (narrow_batch_ / kWideSetStep + 1) * kWideSetStep;
         width < options_.max_batch; width += kWideSetStep)
      wide_set_rows_.push_back(width);
    wide_set_rows_.push_back(options_.max_batch);
    for (const auto width : wide_set_rows_)
      rows += width;
    if (!counting_)
      scratch_arena_ = gufo::mem::ScratchArena::Reserve(
          rows * kArenaRowBytesBound, error_msg);
    if (counting_ ? !gufo::mem::DemandMapped() : !scratch_arena_) {
      options_.max_batch = narrow_batch_;
      wide_set_rows_.clear();
    }
  }
  options_.max_logit_rows =
      std::clamp<std::uint32_t>(options.max_logit_rows, 1, options_.max_batch);
  options_.max_speculative = std::clamp<std::uint32_t>(
      options.max_speculative, 1, options_.max_logit_rows);
  options_.max_verify = std::clamp<std::uint32_t>(
      options.max_verify == 0 ? options_.max_speculative : options.max_verify,
      options_.max_speculative, options_.max_logit_rows);
  context_capacity_ = std::max(config().context_length, options.max_context);
}

void Executor::SetRoutes(const Options& options) {
  int device;
  hipDeviceProp_t properties;
  halo_wave32_ = hipGetDevice(&device) == hipSuccess &&
                 hipGetDeviceProperties(&properties, device) == hipSuccess &&
                 properties.warpSize == 32 &&
                 gufo::hip::IsStrixHalo(properties.gcnArchName);
  halo_mtp_ = halo_wave32_ && speculative();
  // An extension's stages may read the recurrent state themselves.
  default_stages_ =
      options.stages == nullptr ||
      typeid(*options.stages) == typeid(ext::qwen::qwen4exp::Stages);
}

bool Executor::TakeBuffers(hip::BufferSink& sink) {
  if (dflash2()) {
    const std::size_t row = DflashFeatureValues() * sizeof(_Float16);
    if (!sink.Loose(&dflash_small_, kWideRows * row, "DFlash2 features",
                    /*heap=*/true) ||
        !sink.Loose(&dflash_wide_,
                    (kMaxPassCheckpoints + 1) * kDflashPrefillRows * row,
                    "DFlash2 features", /*heap=*/true))
      return false;
  }
  const Config& c = config();
  // Pinned host staging serves both scratch sets: T is the widest pass.
  const std::size_t T = options_.max_batch;
  const std::size_t Tn = narrow_batch_;
  const std::size_t hc_dim = c.HcDim();
  const std::size_t hidden = c.hidden_size;
  const std::size_t slots = T * c.num_experts_used;
  Scratch& s = s_;
  const auto f32 = [&](std::size_t n) { return sink.Take<float>(n); };
  for (void*& slot : s.x_q8) {
    slot = sink.Take<std::uint8_t>(qwen4exp_mmq_q8_1_bytes(
        static_cast<int>(kVecBatch), static_cast<int>(model_->max_q8_cols())));
  }
  s.head_q8 = sink.Take<std::uint8_t>(qwen4exp_mmq_q8_1_bytes(
      qwen4exp_mmq_q6_K_head_rows(), static_cast<int>(model_->max_q8_cols())));
  const auto q8_1 = [&](std::size_t k) {
    return sink.Take<std::uint8_t>(qwen4exp_mmq_q8_1_bytes(
        static_cast<int>(kVecBatch), static_cast<int>(k)));
  };
  // The fused mixer's rows (kFusedMixerRows).
  const auto mixer_q8_1 = [&](std::size_t k) {
    return sink.Take<std::uint8_t>(qwen4exp_mmq_q8_1_bytes(
        static_cast<int>(kFusedMixerRows), static_cast<int>(k)));
  };
  s.xn_q8_1 = mixer_q8_1(hc_dim);
  s.lo_q8_1 = mixer_q8_1(c.hc_low_rank);
  s.mixed_q8_1 = q8_1(hidden);
  s.gdn_q8_1 = q8_1(c.SsmValueDim());
  s.ctx_q8_1 = q8_1(c.AttentionQDim());
  hc_fused_state_ =
      sink.Take<std::uint8_t>(options_.ops->hc_mix_q8_fused_state_bytes());
  mix_zeros_ = sink.Take<float>(std::size_t{kFusedMixerRows} * hidden);
  gdn_fused_state_ = sink.Take<std::uint8_t>(GdnFusedStateBytes());
  c11_claims_ = sink.Take<std::uint32_t>(1);
  step_progress_ = sink.Take<StepProgress>(1);
  // One independent counter block per active GDN request.
  gdn_batch_fused_state_ =
      sink.Take<std::uint8_t>(kDecodeSessions * GdnFusedStateBytes());
  router_fused_state_ = sink.Take<std::uint8_t>(RouterFusedStateBytes());
  router_batch_state_ = sink.Take<std::uint8_t>(RouterBatchStateBytes());
  {
    // moe_route.hpp: two counters and two lists of MoeBatchGroup (18 ints)
    // per slot; the order is sorted ids, slot of rank, and the runs.
    const std::size_t slots = std::size_t{kRouteRows} * c.num_experts_used;
    route_groups_ = sink.Take<std::int32_t>(2 + 2 * slots * 18);
    route_order_ = sink.Take<std::int32_t>(3 * slots + 1);
    moe_side_q8_bytes_ =
        qwen4exp_mmq_q8_1_bytes(static_cast<int>(kRouteRows + kVecBatch),
                                static_cast<int>(model_->max_q8_cols()));
    moe_side_q8_ = sink.Take<std::uint8_t>(moe_side_q8_bytes_);
  }
  if (c.ple_layer >= 0)
    ple_emb_dev_ =
        sink.Take<float>(std::size_t{kRouteRows} * c.PleEmbeddingDim());
  moe_down_q8_state_ =
      sink.Take<std::uint32_t>(std::size_t{32} * (kMoeDownQ8Rows / 32));
  indexer_fused_state_ = sink.Take<std::uint8_t>(IndexerFusedStateBytes());
  mask_words_ = c.SparseMaskWords(context_capacity_);
  // Keep score/selection traffic near the device cache size. Captured
  // verification still needs all its rows at the maximum context.
  const std::size_t score_stride = std::size_t{mask_words_} * 32;
  select_score_floats_ =
      std::max(kVecBatch * score_stride,
               std::min(std::size_t{5 * 1024 * 1024}, 512 * score_stride));
  s.scores = f32(select_score_floats_ + kSelectScoreExtraFloats);
  s.select_deep = nullptr;
  if (c.compress_ratio != 0 &&
      context_capacity_ / c.compress_ratio >= kSelectDeepMinBlocks)
    s.select_deep =
        sink.Take<std::uint8_t>(SelectDeepScratchBytes(kSelectDeepRows));
  s.attn_partials = f32(static_cast<std::size_t>(kVecBatch) * c.num_heads *
                        kAttnSplits * (c.head_dim + 2));
  s.attn_lists = sink.Take<std::uint32_t>(std::size_t{kVecBatch} *
                                          (c.indexer_top_k / c.compress_ratio));
  s.attn_counts = sink.Take<std::uint32_t>(kVecBatch);
  if (c.ple_layer >= 0) {
    s.ple_history_scratch =
        f32(static_cast<std::size_t>(c.PleConvHistory()) * hc_dim);
    // The quantizer reads each n-gram row once. On this UMA target it can
    // consume the coherent reader buffer directly, without another device
    // allocation or upload. Its address stays fixed for graph replay; the
    // next-chunk prefetch uses separate storage until this forward finishes.
    // Both scratch sets share it, so it holds the widest pass.
    void* pinned = nullptr;
    if (!sink.Pinned(&pinned, T * c.PleEmbeddingDim() * sizeof(float),
                     "pinned n-gram buffer",
                     hipHostMallocMapped | hipHostMallocCoherent)) {
      return false;
    }
    host_emb_ = static_cast<float*>(pinned);
    if (!sink.Mapped(&s.ple_emb, pinned, "mapped n-gram buffer")) {
      return false;
    }
    host_rows_.resize(T * c.ple_heads);
  }
  s.expert_counts = sink.Take<std::uint32_t>(c.num_experts);
  s.routed_bounds = sink.Take<std::int32_t>(c.num_experts + 1);
  s.routed_cursors = sink.Take<std::int32_t>(c.num_experts);
  // Buffers with a row per pass token, whole at the narrow width.
  if (!CarveRowScratch(s, Tn, [&](std::size_t bytes) -> void* {
        return sink.Take<std::uint8_t>(bytes);
      }))
    return false;
  // Hooks and DFlash2 captures read every layer of one batch: such a model
  // keeps passes of one narrow batch.
  namespace qwen4exp_ext = ext::qwen::qwen4exp;
  const bool whole_passes =
      dflash2() || (options_.stage_hooks & (qwen4exp_ext::kPromptLayers |
                                            qwen4exp_ext::kReduceOutputs)) != 0;
  if (model_->tp_world_size() > 1 && !whole_passes) {
    Scratch& pair = pair_.scratch;
    pair.tokens = sink.Take<std::int32_t>(Tn);
    pair.res = f32(Tn * hc_dim);
    if (s.res16 != nullptr)
      pair.res16 = sink.Take<std::uint16_t>(Tn * hc_dim);
    pair.inject = f32(Tn * c.hc_count * HcInjectParts(hidden));
    pair.block_out = f32(Tn * hidden);
    pair_.control = sink.Take<Session::Control>(1);
  }
  // A prefill pass's head also takes its checkpoints' last rows.
  s.logits = f32(static_cast<std::size_t>(HeadRowCapacity()) * c.vocab_size);
  {
    void* control = nullptr;
    void* tokens = nullptr;
    void* logits = nullptr;
    // The second control buffer is for the second batch of ForwardPair.
    if (!sink.Pinned(&control, 2 * sizeof(Session::Control),
                     "pinned control buffer") ||
        !sink.Pinned(&tokens, T * sizeof(std::int32_t),
                     "pinned token buffer") ||
        !sink.Pinned(&logits,
                     static_cast<std::size_t>(options_.max_logit_rows) *
                         c.vocab_size * sizeof(float),
                     "pinned logits buffer")) {
      return false;
    }
    void* counts = nullptr;
    if (!sink.Pinned(&counts, c.num_experts * sizeof(std::uint32_t),
                     "pinned expert counts")) {
      return false;
    }
    counts_host_ = static_cast<std::uint32_t*>(counts);
    void* tiles = nullptr;
    if (!sink.Pinned(&tiles,
                     3 * RoutedTileCapacity(slots, c) * sizeof(std::int32_t),
                     "pinned routed tile map")) {
      return false;
    }
    tiles_host_ = static_cast<std::int32_t*>(tiles);
    tiles_host_capacity_ = 3 * RoutedTileCapacity(slots, c);
    control_host_ = static_cast<Session::Control*>(control);
    tokens_host_ = static_cast<std::int32_t*>(tokens);
    logits_host_ = static_cast<float*>(logits);
  }
  if (model_->has_mtp() || dflash2()) {
    // Proposal reduction partials and packed verification winners reuse it.
    s.mtp_argmax =
        sink.Take<ArgmaxCandidate>(std::max(kArgmaxParts, kDecodeBatchRows));
    s.draft_head_ids = sink.Take<std::int32_t>(kDraftHeadRows);
    const auto candidate_ids = std::max<std::size_t>(
        MtpCandidateWorkspaceSize(c.vocab_size),
        options_.max_speculative * kArgmaxParts *
            sizeof(PenaltyArgmaxCandidate) / sizeof(std::uint32_t));
    s.mtp_ids = sink.Take<std::uint32_t>(candidate_ids);
    s.mtp_scratch_ids = sink.Take<std::uint32_t>(candidate_ids);
    // The draft head's selection writes these from the device
    // (SelectDraftToken, SelectDraftCandidates).
    if (!sink.Pinned(&mtp_token_host_, 2 * sizeof(std::int32_t),
                     "pinned draft token") ||
        !sink.Pinned(&mtp_candidates_host_, sizeof(MtpCandidateLogits),
                     "pinned draft candidates")) {
      return false;
    }
    const auto rows = std::min<std::size_t>(7, options_.max_speculative - 1);
    if (rows != 0) {
      verification_ids_ = sink.Take<std::uint32_t>(
          rows * MtpCandidateWorkspaceSize(c.vocab_size));
      verification_scratch_ids_ = sink.Take<std::uint32_t>(
          rows * MtpCandidateWorkspaceSize(c.vocab_size));
      const auto mask_words = (c.vocab_size + 31U) / 32U;
      verification_allowed_masks_ = sink.Take<std::uint32_t>(rows * mask_words);
      const auto candidates = rows * (kMtpCandidates + kCompactPenaltyLimit);
      verification_candidates_ =
          sink.Take<sampling::LogitCandidate>(candidates);
      if (!sink.Pinned(&verification_allowed_masks_host_,
                       rows * mask_words * sizeof(std::uint32_t),
                       "pinned verification constraint masks") ||
          !sink.Pinned(&verification_candidates_host_,
                       candidates * sizeof(sampling::LogitCandidate),
                       "pinned verification candidates") ||
          !sink.Loose(
              &verification_penalties_,
              rows * kCompactPenaltyLimit * sizeof(sampling::TokenPenalty),
              "verification penalties"))
        return false;
      verification_penalty_capacity_ = rows * kCompactPenaltyLimit;
      verification_penalty_host_.reserve(verification_penalty_capacity_);
    }
    if (model_->has_mtp() && model_->has_head_sketch() &&
        !model_->draft_output().empty()) {
      mtp_shortlist_scratch_ =
          sink.Take<std::byte>(qwen4exp_mmq_mtp_shortlist_scratch_bytes(
              static_cast<int>(model_->draft_table_rows())));
    }
  }
  if (model_->head_screens() && !AllocateScreen(sink))
    return false;
  return sink.ok();
}

Executor::Need Executor::Count(const DeviceModel& planned,
                               const Options& options, core::SessionMode mode) {
  Executor counter;
  counter.counting_ = true;
  counter.model_ = &planned;
  counter.options_ = options;
  counter.SetWidths(options, nullptr);
  counter.SetRoutes(options);
  hip::CountingSink sink;
  (void)counter.TakeBuffers(sink);
  const auto layout =
      counter.DeclareSessionState(mode, counter.options_.max_context);
  const auto pages = gufo::mem::DemandMapped() ? gufo::mem::StateBytes::kPages
                                               : gufo::mem::StateBytes::kSize;
  const std::size_t growth =
      gufo::mem::DemandMapped() ? layout.state.ContextBytes(pages) : 0;
  return {.buffer_bytes = sink.bytes(),
          .host_bytes = sink.host_bytes(),
          .session_bytes = layout.state.Bytes(pages) - growth,
          .session_host_bytes = layout.frontier_bytes,
          .session_growth_bytes =
              growth + counter.RollbackBytes(counter.options_.max_verify - 1)};
}

std::unique_ptr<Executor> Executor::Create(const DeviceModel& model,
                                           NgramTable* ngram, Options options,
                                           std::string* error_msg) {
  if (options.ops == nullptr) {
    AssignError(error_msg, "executor needs an operator table");
    return nullptr;
  }
  if (model.tp_world_size() > 1 &&
      (!options.all_reduce || !options.start_reduce || !options.finish_reduce ||
       !options.reduce_status)) {
    AssignError(error_msg, "a split model needs a TP all-reduce");
    return nullptr;
  }
  if (model.tp_world_size() > 1 && options.dflash2_layers[0] != 0) {
    AssignError(error_msg, "TP=2 runs without a DFlash2 drafter");
    return nullptr;
  }
  std::unique_ptr<Executor> e(new Executor());
  e->model_ = &model;
  e->ngram_ = ngram;
  e->options_ = options;
  e->SetWidths(options, error_msg);
  if (qwen4exp_mmq_init(0) != 0) {
    AssignError(error_msg, "quantized GEMM tier initialization failed");
    return nullptr;
  }
  e->SetRoutes(options);
  if (!Check(PrepareW8A8GemmWave64(), "wide Q8 GEMM preparation", error_msg))
    return nullptr;
  // The first greedy verification otherwise resolves the shared argmax
  // module on the decode path. Preparation launches no trial kernels.
  if (e->speculative() && !Check(gufo::hip::PrepareBatchedGPUArgmax(),
                                 "MTP argmax preparation", error_msg))
    return nullptr;
  if (!Check(hipStreamCreate(&e->stream_), "hipStreamCreate", error_msg)) {
    return nullptr;
  }
  if (!Check(hipEventCreateWithFlags(&e->counts_ready_, hipEventDisableTiming),
             "expert counts event", error_msg) ||
      !Check(hipStreamCreate(&e->side_stream_), "side stream", error_msg) ||
      !Check(hipEventCreateWithFlags(&e->side_start_, hipEventDisableTiming),
             "side stream fork event", error_msg) ||
      !Check(hipEventCreateWithFlags(&e->side_done_, hipEventDisableTiming),
             "side stream join event", error_msg) ||
      !Check(hipEventCreateWithFlags(&e->prefetch_fork_, hipEventDisableTiming),
             "prefetch fork event", error_msg) ||
      !Check(hipEventCreateWithFlags(&e->prefetch_done_, hipEventDisableTiming),
             "prefetch join event", error_msg) ||
      !Check(hipEventCreateWithFlags(&e->step_fork_, hipEventDisableTiming),
             "step prefetch event", error_msg) ||
      !Check(hipStreamCreateWithFlags(&e->beside_stream_, hipStreamNonBlocking),
             "parked session stream", error_msg)) {
    return nullptr;
  }
  if (hipblasCreate(&e->blas_) != HIPBLAS_STATUS_SUCCESS ||
      hipblasSetStream(e->blas_, e->stream_) != HIPBLAS_STATUS_SUCCESS) {
    AssignError(error_msg, "hipblasCreate failed");
    return nullptr;
  }
  const Config& c = model.config();
  if (options.max_context > c.MaxContextLength()) {
    AssignError(error_msg, "executor context exceeds the model context");
    return nullptr;
  }
  e->yarn_ = MakeYarnRope(c.rope_scaling, c.rotary_dim, c.rope_theta);
  // With YaRN configured, a session runs unscaled while it fits the native
  // context and takes the smallest whole factor covering its positions past
  // it, up to the configured one (SetYarnFactor re-rotates its cached keys).
  if (c.rope_scaling.Enabled()) {
    e->dynamic_yarn_ = true;
    e->yarn_max_ = c.rope_scaling;
    e->yarn_ = YarnRope{};  // every session starts unscaled
  }
  const std::size_t Tn = e->narrow_batch_;
  e->blaslt_ = BlasLt::Create(e->stream_, error_msg);
  if (e->blaslt_ == nullptr) {
    return nullptr;
  }
  if (MatrixRows(Tn)) {
    // The first indexer heuristic query also loads the library's code object.
    // Do that before readiness instead of leaving a ~100 ms GPU idle gap in
    // the first prefill. Exact geometry still determines every plan; no trial
    // GEMM runs and no model activations or session state are touched.
    for (const auto& layer : model.layers()) {
      for (const auto* tensor : {&layer.indexer_k, &layer.indexer_q}) {
        if (!tensor->empty() &&
            (tensor->type == GgmlType::kBF16 ||
             tensor->type == GgmlType::kF16) &&
            !e->blaslt_->Prepare(
                tensor->type == GgmlType::kBF16 ? HIP_R_16BF : HIP_R_16F,
                tensor->rows, Tn, tensor->cols, error_msg)) {
          return nullptr;
        }
      }
    }
  }
  const std::size_t hidden = c.hidden_size;
  hip::AllocatingSink sink(e->allocations_, e->host_allocations_, error_msg);
  if (!e->TakeBuffers(sink))
    return nullptr;
  e->buffer_bytes_ = sink.bytes();
  e->host_bytes_ = sink.host_bytes();
  if (ngram && c.ple_layer >= 0)
    ngram->ReserveGather(std::size_t{e->options_.max_batch} * c.ple_heads);
  if (e->mtp_candidates_host_ != nullptr)
    std::construct_at(e->mtp_candidates_host_);
  Scratch& s = e->s_;
  // The wide mixer route (F16 norm for the epilogue, tiled Q8 norm for the
  // W8A8 down projection) needs the four-stream geometry, 32-wide blocks and
  // a Q8_0 down projection, or packed BF16 ones, which read the F16 norm.
  e->wide_mixer_ = c.hc_count == 4 && c.hidden_size % 32 == 0 &&
                   !model.layers().empty() &&
                   (model.layers()[0].hc_ffn.down.type == GgmlType::kQ8_0 ||
                    model.layers()[0].hc_ffn.down.packed());
  e->narrow_s_ = s;
  e->scratch_rows_ = e->narrow_batch_;
  if (e->scratch_arena_) {
    // Wide passes run on further sets of the row buffers, one per width,
    // whose pages are mapped only while such passes run; every other
    // buffer is shared.
    for (const auto width : e->wide_set_rows_) {
      (void)e->scratch_arena_->StartSet();
      Scratch& wide = e->wide_sets_.emplace_back(s);
      if (!e->CarveRowScratch(wide, width, [&](std::size_t bytes) {
            return e->scratch_arena_->Take(bytes, 0, error_msg);
          }))
        return nullptr;
    }
  }
  // Stages attach once the executor's scratch exists, before the first
  // pass (CalibrateDecodeOverlap runs MoE layers).
  {
    namespace fn = ext::qwen::qwen4exp;
    static fn::Stages gguf_stages;
    e->stages_ = options.stages != nullptr ? options.stages : &gguf_stages;
    e->lazy_rollback_ = e->default_stages_;
    if (e->halo_mtp_ && e->default_stages_ && model.has_mtp() &&
        c.vocab_size == 248320) {
      // GreedyMtpPredictions handles at most seven drafts per call.
      void* mapped = nullptr;
      if (!Check(e->host_allocations_.Allocate(
                     &e->greedy_host_, 7 * sizeof(ArgmaxCandidate),
                     hipHostMallocMapped | hipHostMallocCoherent),
                 "pinned greedy predictions", error_msg) ||
          !Check(hipHostGetDevicePointer(&mapped, e->greedy_host_, 0),
                 "mapped greedy predictions", error_msg))
        return nullptr;
      e->greedy_mapped_ = static_cast<ArgmaxCandidate*>(mapped);
    }
    if (e->halo_mtp_ && e->default_stages_ && model.has_mtp() &&
        model.tp_world_size() == 1 && c.hc_count == 4 &&
        model.token_embd().type == GgmlType::kQ8_0 &&
        !model.token_embd().format_state) {
      const auto& fc = model.mtp().nextn_fc_embedding;
      if (fc.type == GgmlType::kQ8_0 && !fc.format_state && fc.rows == hidden &&
          fc.cols == hidden) {
        e->mtp_embeddings_ = Alloc<float>(
            e->allocations_, e->mtp_embedding_ids_.size() * hidden, error_msg);
        if (!e->mtp_embeddings_)
          return nullptr;
      }
    }
    e->stage_impl_.executor = e.get();
    const auto& layers = model.layers();
    e->stage_layers_.reserve(layers.size());
    for (std::size_t il = 0; il < layers.size(); ++il)
      e->stage_layers_.push_back(
          fn::LayerAccess::Make(&layers[il], static_cast<std::uint32_t>(il)));
    const fn::Limits limits{
        e->options_.max_batch,
        e->narrow_batch_,
        e->options_.max_context,
        e->stage_layers_,
        ToTensor(model.output()),
        model.has_mtp() ? fn::LayerAccess::Make(&model.mtp(), fn::Layer::kMtp)
                        : fn::Layer{}};
    const std::size_t bytes = e->stages_->ScratchBytes(limits);
    if (bytes != 0) {
      if (!Check(hipMalloc(&e->stage_scratch_, bytes), "stage scratch",
                 error_msg))
        return nullptr;
      e->allocations_.push_back(e->stage_scratch_);
    }
    if (!e->stages_->Attach({e->stage_scratch_, bytes, e->stream_, limits},
                            error_msg))
      return nullptr;
    const std::uint32_t hooks = options.stage_hooks;
    e->prompt_layer_hook_ = (hooks & fn::kPromptLayers) != 0;
    e->allow_decode_graphs_ = (hooks & fn::kNoDecodeGraphs) == 0;
    e->allow_decode_overlap_ = (hooks & fn::kNoDecodeOverlap) == 0;
    e->reduce_output_hook_ = (hooks & fn::kReduceOutputs) != 0;
    if (e->prompt_layer_hook_)
      e->prompt_layers_ = layers;
  }
  // A TP pass queues host work for every exchange (QueuePartial), which a
  // replayed graph would skip, and the two ranks would time their own
  // decode layouts; TP=2 keeps the serial, eager dispatch.
  if (model.tp_world_size() > 1) {
    e->allow_decode_graphs_ = false;
    e->allow_decode_overlap_ = false;
  }
  if (!e->CalibrateDecodeOverlap(error_msg))
    return nullptr;
  // The weight prefetch adds cross-stream dependencies of the same kind as
  // the shared-expert overlap; where those cost more than the overlap saves
  // (issue #1107), the prefetch would too.
  e->decode_prefetch_ = e->decode_overlap_;
  // Strix Point has no cache behind L2 to read a step's weights into.
  e->reads_steps_ =
      e->decode_prefetch_ && e->halo_wave32_ && StepReaderCovers(model);
  return e;
}

ext::qwen::qwen4exp::Layer Executor::LayerHandle(
    const DeviceLayer& l) const noexcept {
  namespace fn = ext::qwen::qwen4exp;
  const auto& layers = model_->layers();
  if (&l >= layers.data() && &l < layers.data() + layers.size())
    return fn::LayerAccess::Make(
        &l, static_cast<std::uint32_t>(&l - layers.data()));
  if (!prompt_layers_.empty() && &l >= prompt_layers_.data() &&
      &l < prompt_layers_.data() + prompt_layers_.size())
    return fn::LayerAccess::Make(
        &l, static_cast<std::uint32_t>(&l - prompt_layers_.data()));
  return fn::LayerAccess::Make(&l, fn::Layer::kMtp);
}

std::optional<std::uint32_t> Executor::LoraAt(const DeviceLayer& l,
                                              LoraSlot slot) const noexcept {
  if (pass_lora_ == nullptr)
    return std::nullopt;
  const auto layer = LayerHandle(l).index();
  if (layer == ext::qwen::qwen4exp::Layer::kMtp)
    return std::nullopt;
  const auto site = LoraSite(layer, slot);
  if (pass_lora_->sites[site].empty())
    return std::nullopt;
  return site;
}

void Executor::SteerOutput(const DeviceLayer& l, float* out, std::uint32_t rows,
                           bool moe) const {
  if (pass_lora_ == nullptr || !pass_lora_->Steering())
    return;
  const auto layer = LayerHandle(l).index();
  const bool draft = layer == ext::qwen::qwen4exp::Layer::kMtp;
  if (fuse_steer_ && out == s_.block_out) {
    // The combine that reads this write applies its term.
    steer_ = draft ? hip::SteeringTerm{}
                   : pass_lora_->SoleSteer(SteerSite(layer, moe));
    return;
  }
  if (draft)
    return;
  pass_lora_->Steer(SteerSite(layer, moe), out, {rows, 0, config().hidden_size},
                    stream_);
}

ext::qwen::qwen4exp::StageContext Executor::StageCtx(
    const DeviceLayer* l, std::uint32_t n_tokens,
    std::string* error_msg) const noexcept {
  namespace fn = ext::qwen::qwen4exp;
  return {
      stream_,         prefill_phase ? fn::Phase::kPrompt : fn::Phase::kDecode,
      n_tokens,        l != nullptr ? LayerHandle(*l) : fn::Layer{},
      stage_defaults_, stage_scratch_,
      error_msg};
}

bool Executor::StageLinear(const DeviceTensor& w,
                           const ext::qwen::qwen4exp::LinearInput& in,
                           float* out, std::uint32_t n_tokens,
                           std::string* error_msg) const {
  return stages_->Linear(StageCtx(nullptr, n_tokens, error_msg), ToTensor(w),
                         in, out);
}

bool Executor::StageGroup(std::span<const ext::qwen::qwen4exp::LinearJob> jobs,
                          const ext::qwen::qwen4exp::LinearInput& in,
                          std::uint32_t n_tokens,
                          std::string* error_msg) const {
  return stages_->LinearGroup(StageCtx(nullptr, n_tokens, error_msg), jobs, in);
}

bool Executor::PromptLayer(std::uint32_t il, std::uint32_t n_tokens,
                           const DeviceLayer** layer,
                           std::string* error_msg) const {
  namespace fn = ext::qwen::qwen4exp;
  fn::LayerEdit edit = fn::LayerAccess::MakeEdit(&prompt_layers_[il], il);
  fn::StageContext ctx = StageCtx(&prompt_layers_[il], n_tokens, error_msg);
  bool use = false;
  if (!stages_->PromptLayer(ctx, edit, &use))
    return false;
  if (use)
    *layer = &prompt_layers_[il];
  return true;
}

bool Executor::CarveRowScratch(
    Scratch& s, std::size_t T,
    const std::function<void*(std::size_t)>& allocate) const {
  const Config& c = config();
  const DeviceModel& model = *model_;
  const std::size_t hc_dim = c.HcDim();
  const std::size_t hidden = c.hidden_size;
  const std::size_t slots = T * c.num_experts_used;
  bool ok = true;
  const auto bytes = [&](std::size_t count) {
    void* p = allocate(count);
    ok = ok && p != nullptr;
    return p;
  };
  const auto f32 = [&](std::size_t n) {
    return static_cast<float*>(bytes(n * sizeof(float)));
  };
  const auto i32 = [&](std::size_t n) {
    return static_cast<std::int32_t*>(bytes(n * sizeof(std::int32_t)));
  };
  s.tokens = i32(T);
  // Room for rows padded by kHalfRowPad.
  s.x_half =
      bytes(T * (model.max_half_cols() + kHalfRowPad) * sizeof(std::uint16_t));
  s.x_q8t = bytes(Q8TiledBytes(T, model.max_q8_cols()));
  s.res = f32(T * hc_dim);
  s.res16 = options_.bf16_prefill_residual
                ? static_cast<std::uint16_t*>(
                      bytes(T * hc_dim * sizeof(std::uint16_t)))
                : nullptr;
  s.xn = f32(T * hc_dim);
  s.xn_half = static_cast<__half*>(bytes(T * XnHalfStride() * sizeof(__half)));
  s.xn_q8t = bytes(Q8TiledBytes(T, hc_dim));
  s.lo = f32(T * c.hc_low_rank);
  s.mixed = f32(T * hidden);
  s.inject = f32(T * c.hc_count * HcInjectParts(hidden));
  s.block_out = f32(T * hidden);
  s.hc_defer_w = f32(T * c.hc_count);
  const std::size_t linear_projection = std::max<std::size_t>(
      c.SsmConvChannels() + c.SsmValueDim(), c.ple_layer >= 0 ? hc_dim : 0);
  const std::size_t linear_floats =
      T * (linear_projection + 2 * c.ssm_num_v_heads + 2 * c.SsmKeyDim() +
           2 * c.SsmValueDim()) +
      (T + c.ssm_conv_kernel) * c.SsmConvChannels();
  const std::size_t attention_floats =
      T *
      (5 * c.AttentionQDim() + 4 * c.AttentionKvDim() +
       c.indexer_heads * c.indexer_head_dim + c.indexer_head_dim + mask_words_);
  const std::size_t expert_floats = slots * (2 * c.expert_ff + hidden);
  // Linear/full attention and routed experts run sequentially on stream_.
  // Their intermediates die before the next stage, including batched rows,
  // MTP catch-up and the deferred MoE epilogue consumed by Combine. Keep
  // stable addresses for graph replay without reserving all three stages.
  float* const stage =
      f32(std::max({linear_floats, attention_floats, expert_floats,
                    T * (linear_projection + hc_dim)}));
  if (stage == nullptr) {
    return false;
  }
  // Mixer gates die before attention/experts start. PLE also uses this
  // buffer as its key, so keep it beyond PLE's gated output at stage.
  s.hc_gate = stage + T * linear_projection;
  float* cursor = stage;
  const auto take = [&](std::size_t count) {
    float* result = cursor;
    cursor += count;
    return result;
  };
  // Stacked and separate SSM projections are mutually exclusive. MTP's
  // projected embedding is consumed before attention and reuses this space.
  s.qkvz = take(T * linear_projection);
  s.qkv = s.qkvz;
  s.z = s.qkvz + T * c.SsmConvChannels();
  s.alpha_beta = take(T * 2 * c.ssm_num_v_heads);
  s.conv_scratch = take((T + c.ssm_conv_kernel) * c.SsmConvChannels());
  s.qn = take(T * c.SsmKeyDim());
  s.kn = take(T * c.SsmKeyDim());
  s.gdn_raw = take(T * c.SsmValueDim());
  s.gdn_out = take(T * c.SsmValueDim());
  cursor = stage;
  s.qg = take(T * (2 * c.AttentionQDim() + 2 * c.AttentionKvDim()));
  s.q = take(T * c.AttentionQDim());
  s.attn_gate = take(T * c.AttentionQDim());
  s.k = take(T * c.AttentionKvDim());
  s.v = take(T * c.AttentionKvDim());
  s.iq = take(T * c.indexer_heads * c.indexer_head_dim);
  s.ik = take(T * c.indexer_head_dim);
  s.mask = reinterpret_cast<std::uint32_t*>(take(T * mask_words_));
  s.ctx = take(T * c.AttentionQDim());
  if (c.ple_layer >= 0) {
    // PLE finishes before this layer's mixer/SSM. Its gate consumes key
    // and query before normalization/convolution reuse those two buffers.
    // The gated input stays separate until PleInject consumes both outputs.
    s.ple_key = s.hc_gate;
    s.ple_value = s.block_out;
    s.ple_query = s.xn;
    s.ple_gated = s.qkvz;
    s.ple_norm = s.hc_gate;
    s.ple_conv = s.xn;
  }
  s.router = f32(T * (c.num_experts + 1));
  s.ids = i32(slots);
  const std::size_t compact = RoutedCompactRows(slots, c.num_experts);
  s.rows_token = i32(compact);
  s.rows_slot = i32(compact);
  s.routed_tiles = i32(3 * RoutedTileCapacity(slots, c));
  s.weights = f32(slots);
  cursor = stage;
  s.gate_e = take(slots * c.expert_ff);
  s.up_e = take(slots * c.expert_ff);
  s.down_e = take(slots * hidden);
  s.shexp_gate = f32(T * c.shared_expert_ff);
  s.shexp_up = f32(T * c.shared_expert_ff);
  s.shexp_out = f32(T * hidden);
  s.shexp_half =
      static_cast<__half*>(bytes(T * c.shared_expert_ff * sizeof(__half)));
  if (model.has_mtp()) {
    // The trunk's kept rows are session-owned. Its transient residual and
    // mixer buffers are free while MTP constructs its input. The split
    // projections consume h/embd before the first mixer rewrites xn/mixed.
    s.mtp_h = s.xn;
    s.mtp_embd = s.mixed;
    s.mtp_eproj = s.qkvz;
    s.mtp_res = s.res;
  }
  return ok;
}

bool Executor::AcquireWidePasses(std::size_t rows) const {
  if (!scratch_arena_)
    return pair_.scratch.res != nullptr;
  const auto fits =
      std::lower_bound(wide_set_rows_.begin(), wide_set_rows_.end(),
                       std::min<std::size_t>(rows, options_.max_batch));
  const auto set = static_cast<std::size_t>(fits - wide_set_rows_.begin());
  if (scratch_arena_->transient_mapped()) {
    // A narrower set gives way between passes; during one, it stays.
    if (scratch_arena_->mapped_set() >= set || wide_pass_running_)
      return true;
    scratch_arena_->ReleaseTransient();
  }
  // The wide set plus room for what the pass maps itself (its K/V and
  // checkpoint pages) must fit the device heap after the state promised to
  // sessions, and leave the host its free floor. Mapping may reclaim clean
  // page cache: 55-91 ms for the 4.6 GiB set with no compaction stalls,
  // while only prefills run. The RAM cache's pages are pinned and stay.
  const std::size_t bytes =
      scratch_arena_->transient_bytes(set) + kWidePassSpare;
  // Count the last wide set's pages as free only once they are.
  scratch_arena_->FinishRelease();
  std::size_t free_bytes = 0;
  std::size_t total_bytes = 0;
  if (gufo::mem::MemGetInfo(&free_bytes, &total_bytes) != hipSuccess) {
    (void)hipGetLastError();
    return false;
  }
  if (free_bytes < bytes ||
      gufo::mem::HostAvailableBytes() < gufo::mem::HostFreeFloorBytes() + bytes)
    return false;
  return scratch_arena_->MapTransient(nullptr, set);
}

void Executor::ReleaseWidePasses() const {
  // Nothing reads the wide set once the pass that used it returned: only
  // the shared pinned n-gram buffer outlives it, for the next prefetch.
  // Unmapping waits for in-flight GPU work (10-15 ms measured).
  if (!scratch_arena_ || !scratch_arena_->transient_mapped() ||
      wide_pass_running_)
    return;
  scratch_arena_->ReleaseTransient();
}

bool Executor::CalibrateDecodeOverlap(std::string* error_msg) {
  decode_overlap_ = false;
  // rocprofiler-sdk (rocprofv3) deadlocks on a decode graph whose shared
  // expert runs on the side stream: its queue interception threads wait on
  // the cross-queue dependency before writing the packet that satisfies it.
  // Profiled runs keep the serial layout, whose outputs are the same.
  if (!allow_decode_overlap_ ||
      platform::ModuleLoaded("librocprofiler-sdk.so.1"))
    return true;
  const auto& layers = model_->layers();
  // Only some shared experts overlap (SharedExpertOverlaps).
  if (std::none_of(layers.begin(), layers.end(), [this](const DeviceLayer& l) {
        return SharedExpertOverlaps(l, 1);
      }))
    return true;
  // One decode row through every layer: the weights stream from memory as
  // they do in decode instead of being reread from cache.
  std::vector<float> row(config().hidden_size);
  for (std::size_t i = 0; i < row.size(); ++i)
    row[i] = 0.1F * std::sin(static_cast<float>(i) * 0.13F);
  if (!Check(hipMemcpy(s_.mixed, row.data(), row.size() * sizeof(float),
                       hipMemcpyHostToDevice),
             "overlap calibration input", error_msg))
    return false;
  // Time eager passes, not graph replays. The fork/join cost shows up in eager
  // passes too, so they rank the layouts the same way (Windows/TheRock 10.0:
  // eager 9.8 ms serial vs 12.7 ms overlapped, replays 8.9 vs 12.9 ms).
  // Capturing a graph this early instead left that process's decode about
  // 0.7% slower. Alternate the layouts and keep each one's fastest pass; the
  // first round grows the GEMM tier's arena and is not timed.
  const auto dispatch = SavedDispatch();
  double best[2] = {std::numeric_limits<double>::infinity(),
                    std::numeric_limits<double>::infinity()};
  for (int round = 0; round < 4; ++round) {
    for (int layout = 0; layout < 2; ++layout) {
      decode_overlap_ = layout == 1;
      const auto start = std::chrono::steady_clock::now();
      for (const auto& l : layers) {
        // In decode the HC mixer rewrites each layer's MoE input, which
        // invalidates the converted-input caches. Clear them here too, so
        // every layer converts its input instead of reusing the previous
        // layer's copy of the same s_.mixed.
        DropReadyQ8();
        if (!Moe(l, s_.mixed, s_.block_out, 1, error_msg))
          return false;
      }
      if (!Check(hipStreamSynchronize(stream_), "overlap calibration",
                 error_msg))
        return false;
      const std::chrono::duration<double> elapsed =
          std::chrono::steady_clock::now() - start;
      if (round > 0)
        best[layout] = std::min(best[layout], elapsed.count());
    }
  }
  DispatchState() = dispatch;
  // A tie keeps the serial layout. The layouts' outputs are identical, so
  // either choice changes only speed.
  decode_overlap_ = best[1] < best[0];
  return true;
}

std::unique_ptr<Session> Executor::CreateSession(core::SessionMode mode,
                                                 std::uint32_t max_context,
                                                 std::string* error_msg) const {
  std::unique_ptr<Session> s(new Session());
  s->owner_ = this;
  s->mtp_enabled_ = mode == core::SessionMode::kSpeculative && has_mtp();
  if (mode == core::SessionMode::kSpeculative && !speculative()) {
    AssignError(error_msg,
                "speculative session requires a loaded MTP or DFlash2 drafter");
    return nullptr;
  }
  const Config& c = config();
  if (max_context == 0 || max_context > context_capacity_) {
    AssignError(error_msg, "session context exceeds the model context");
    return nullptr;
  }
  s->max_context_ = max_context;
  // Every pass pools the blocks it completes, so only an incomplete block
  // precedes the current batch. The ring keeps room for the pre-budget
  // backlog of snapshots written before that, which restoring pools at once.
  // Completed block keys remain in block_k; their raw rows are dead.
  s->index_capacity_ = IndexerCapacity(c, options_.max_batch, max_context);
  s->linear_.resize(c.num_layers);
  s->attention_.resize(c.num_layers);
  // K/V keeps a fixed address for the whole context, backed by pages as
  // positions are written (EnsureKv); the account charges them to the
  // shared state budget (#715), and its margin covers the tile EnsureKv
  // backs past the frontier. Pooled keys are regions backed whole, so
  // checkpoints share their pages like the K/V's.
  const SessionStateLayout layout = DeclareSessionState(mode, max_context);
  if (layout.frontier_bytes) {
    if (!Check(s->frontier_storage_.Allocate(
                   &s->pinned_frontier_, layout.frontier_bytes,
                   hipHostMallocMapped | hipHostMallocCoherent),
               "pinned session logits", error_msg))
      return nullptr;
    if (layout.frontier_bytes > c.vocab_size * sizeof(float)) {
      void* mapped = nullptr;
      if (!Check(hipHostGetDevicePointer(&mapped, s->pinned_frontier_, 0),
                 "mapped session logits", error_msg))
        return nullptr;
      s->mapped_frontier_ = static_cast<float*>(mapped);
    }
  }
  s->state_ = gufo::mem::SessionState::Create(layout.state, error_msg);
  if (!s->state_)
    return nullptr;
  const auto& state = *s->state_;
  s->account_ = state.account();
  s->allocated_bytes_ = state.allocated_bytes() + layout.frontier_bytes;
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    const auto& ids = layout.layers[il];
    if (c.IsLinearLayer(il)) {
      auto& l = s->linear_[il];
      l.conv_state = state.data<float>(ids.conv);
      l.state = state.data<float>(ids.state);
    } else {
      auto& at = s->attention_[il];
      at.k_cache = state.data<__half>(ids.k);
      at.v_cache = state.data<__half>(ids.v);
      at.index_k = state.data<float>(ids.index_k);
      at.block_k = state.data<__half>(ids.block_k);
      s->kv_regions_.push_back(state.region(ids.k));
      s->kv_regions_.push_back(state.region(ids.v));
      s->pooled_regions_.push_back(state.region(ids.block_k));
    }
  }
  if (layout.ple_history)
    s->ple_history_ = state.data<float>(*layout.ple_history);
  s->control_ = state.data<Session::Control>(layout.control);
  if (layout.lora_scratch)
    s->lora_scratch_ = {state.data<float>(*layout.lora_scratch),
                        kPackedLoraFloats};
  if (layout.mtp) {
    const auto& ids = *layout.mtp;
    s->mtp_.target_hidden = state.data<float>(layout.mtp_target_hidden);
    s->mtp_.k_cache = state.data<__half>(ids.k);
    s->mtp_.v_cache = state.data<__half>(ids.v);
    s->mtp_.index_k = state.data<float>(ids.index_k);
    s->mtp_.block_k = state.data<__half>(ids.block_k);
    s->mtp_.h = state.data<float>(layout.mtp_h);
    s->mtp_kv_regions_.push_back(state.region(ids.k));
    s->mtp_kv_regions_.push_back(state.region(ids.v));
    s->mtp_pooled_regions_.push_back(state.region(ids.block_k));
    if (layout.mtp_draft_rows) {
      s->mtp_.draft_rows = state.data<std::uint8_t>(*layout.mtp_draft_rows);
      s->mtp_.draft_ids = state.data<std::int32_t>(layout.mtp_draft_ids);
    }
  }
  // The zero fills above run on the null stream; nothing may read the new
  // buffers until they have landed.
  if (!Check(hipDeviceSynchronize(), "session init", error_msg)) {
    return nullptr;
  }
  // The table starts with the special tokens; every other slot is empty.
  if (s->mtp_.draft_rows != nullptr &&
      (!ClearDraftRows(*s, 0, error_msg) ||
       !AppendDraftRows(*s, 0, model_->draft_specials(), error_msg) ||
       !Check(hipStreamSynchronize(stream_), "draft table init", error_msg))) {
    return nullptr;
  }
  return s;
}

bool Executor::AppendDraftRows(Session& session, std::uint32_t first,
                               std::span<const std::int32_t> ids,
                               std::string* error_msg) const {
  if (ids.empty())
    return true;
  if (session.owner_ != this || session.mtp_.draft_rows == nullptr ||
      first > model_->draft_table_rows() ||
      ids.size() > model_->draft_table_rows() - first) {
    AssignError(error_msg, "invalid draft table append");
    return false;
  }
  const auto& output = model_->draft_source();
  const std::size_t row_bytes = model_->output_row_bytes();
  // The tables hold Q8_0 rows: a planar head's rows convert back.
  const bool planar = PlanarHead(output);
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (ids[i] < 0 || static_cast<std::uint32_t>(ids[i]) >= output.rows) {
      AssignError(error_msg, "draft table token out of range");
      return false;
    }
    auto* row = session.mtp_.draft_rows + (first + i) * row_bytes;
    if (planar) {
      if (qwen4exp_mmq_q8_0p_row_to_q8_0(
              output.data, static_cast<int>(output.rows),
              static_cast<int>(output.cols), ids[i], row, stream_) != 0) {
        AssignError(error_msg, "draft table row failed");
        return false;
      }
    } else if (!Check(hipMemcpyAsync(
                          row,
                          static_cast<const std::uint8_t*>(output.data) +
                              static_cast<std::size_t>(ids[i]) * row_bytes,
                          row_bytes, hipMemcpyDeviceToDevice, stream_),
                      "draft table row", error_msg)) {
      return false;
    }
    // The ID goes by value, so no host buffer has to outlive the call.
    if (!Check(hipMemsetD32Async(reinterpret_cast<hipDeviceptr_t>(
                                     session.mtp_.draft_ids + first + i),
                                 ids[i], 1, stream_),
               "draft table id", error_msg))
      return false;
  }
  return true;
}

bool Executor::ClearDraftRows(Session& session, std::uint32_t first,
                              std::string* error_msg) const {
  if (session.owner_ != this || session.mtp_.draft_ids == nullptr ||
      first > model_->draft_table_rows()) {
    AssignError(error_msg, "invalid draft table clear");
    return false;
  }
  // Stale rows stay; an ID of -1 masks the slot.
  session.mtp_.draft_table_rows = model_->draft_table_rows();
  session.mtp_.draft_extension = 0;
  return Check(hipMemsetAsync(session.mtp_.draft_ids + first, 0xFF,
                              (model_->draft_table_capacity() - first) *
                                  sizeof(std::int32_t),
                              stream_),
               "draft table clear", error_msg);
}

namespace {

/// Calls `run(first, count)` for each maximal run of consecutive extension
/// groups set in `groups`, in DeviceModel::draft_extension() entries, and
/// stops at the first that fails.
template<typename Run>
bool ForEachExtensionRun(const std::vector<std::uint32_t>& offsets,
                         std::uint32_t groups, Run run) {
  const std::size_t count = offsets.size() - 1;
  for (std::size_t g = 0; g < count;) {
    if ((groups >> g & 1U) == 0) {
      ++g;
      continue;
    }
    std::size_t end = g + 1;
    while (end < count && (groups >> end & 1U) != 0)
      ++end;
    if (offsets[end] > offsets[g] &&
        !run(offsets[g], offsets[end] - offsets[g]))
      return false;
    g = end;
  }
  return true;
}

}  // namespace

std::uint32_t Executor::DraftTableExtension(
    const Session& session) const noexcept {
  return session.mtp_.draft_extension;
}

bool Executor::ExtendDraftTable(Session& session, std::uint32_t groups,
                                std::span<const std::uint32_t> covered,
                                std::string* error_msg) const {
  const auto& extension = model_->draft_extension();
  if (session.owner_ != this || session.mtp_.draft_rows == nullptr) {
    AssignError(error_msg, "invalid draft table extension");
    return false;
  }
  if (groups == session.mtp_.draft_extension)
    return true;
  for (const auto slot : covered) {
    if (slot >= model_->draft_table_rows()) {
      AssignError(error_msg, "invalid draft table slot");
      return false;
    }
    // An ID of -1 masks the slot (MaskDraftLogits).
    if (!Check(hipMemsetD32Async(reinterpret_cast<hipDeviceptr_t>(
                                     session.mtp_.draft_ids + slot),
                                 -1, 1, stream_),
               "draft table slot", error_msg))
      return false;
  }
  // The rows stay shared (DraftTableLogits); the IDs remap the argmax.
  std::uint32_t rows = model_->draft_table_rows();
  if (!ForEachExtensionRun(
          extension.offsets, groups,
          [&](std::uint32_t first, std::uint32_t count) {
            if (!Check(hipMemcpyAsync(session.mtp_.draft_ids + rows,
                                      extension.ids + first,
                                      count * sizeof(std::int32_t),
                                      hipMemcpyDeviceToDevice, stream_),
                       "draft table extension ids", error_msg))
              return false;
            rows += count;
            return true;
          }))
    return false;
  session.mtp_.draft_table_rows = rows;
  session.mtp_.draft_extension = groups;
  return true;
}

DeviceTensor Executor::DraftTable(const Session& session) const noexcept {
  DeviceTensor table = model_->draft_source();
  table.data = session.mtp_.draft_rows;
  table.rows = model_->draft_table_rows();
  // Other rows than the source's: never its 12.25-bit copy.
  table.c12 = nullptr;
  table.c12_side = nullptr;
  table.c11 = {};
  return table;
}

bool Executor::SketchedExtension(const Session& session) const noexcept {
  return model_->draft_extension().sketch.codes != nullptr &&
         session.mtp_.draft_table_rows > model_->draft_table_rows();
}

bool Executor::DraftExtensionLogits(const Session& session, const float* x,
                                    float* logits, std::uint32_t* sketch_max,
                                    std::string* error_msg) const {
  const auto& extension = model_->draft_extension();
  const bool sketched = SketchedExtension(session);
  std::uint32_t done = model_->draft_table_rows();
  return ForEachExtensionRun(
      extension.offsets, session.mtp_.draft_extension,
      [&](std::uint32_t first, std::uint32_t count) {
        float* out = logits + (done - model_->draft_table_rows());
        done += count;
        auto* q4k = extension.rows + std::size_t{first} * extension.row_bytes;
        if (sketched) {
          const auto& sketch = extension.sketch;
          const std::uint32_t cols = model_->draft_output().cols;
          const std::size_t group = std::size_t{first} * (cols / 32);
          Q8Input q;
          if (!Quantize(x, 1, cols, &q, error_msg))
            return false;
          if (qwen4exp_mmq_q4_K_sketch_vec_preq(
                  static_cast<const DraftSketchGroup*>(sketch.codes) + group,
                  static_cast<const std::uint8_t*>(sketch.scales) + group,
                  sketch.row_scales + first, q4k, q.data, out,
                  model_->draft_sketch().counters, static_cast<int>(count),
                  static_cast<int>(cols), kDraftSketchMargin, stream_,
                  sketch_max, done < session.mtp_.draft_table_rows) != 0) {
            AssignError(error_msg, "draft extension sketch failed");
            return false;
          }
          return true;
        }
        DeviceTensor rows = model_->draft_source();
        rows.data = q4k;
        rows.type = extension.type;
        rows.rows = count;
        rows.c12 = nullptr;
        rows.c12_side = nullptr;
        rows.c11 = {};
        return Dense(rows, x, out, 1, error_msg);
      });
}

std::pair<int, const void*> Executor::MtpShortlistHead() const noexcept {
  if (!model_->output_q6k().empty() && model_->head_planar())
    return {QWEN4EXP_MMQ_MTP_HEAD_Q6_KP, model_->output_q6k().data};
  if (!model_->output_bf16().empty())
    return {QWEN4EXP_MMQ_MTP_HEAD_BF16, model_->output_bf16().data};
  if (model_->head_planar())
    return {QWEN4EXP_MMQ_MTP_HEAD_Q8_0P, model_->output().data};
  return {-1, nullptr};
}

bool Executor::MtpShortlistReady() const noexcept {
  return mtp_shortlist_scratch_ != nullptr &&
         model_->head_sketch() != nullptr &&
         model_->mtp_draft_table() != nullptr &&
         !model_->draft_output().empty() && MtpShortlistHead().first >= 0;
}

bool Executor::MtpShortlistBatch(const float* x,
                                 std::span<const MtpShortlistItem> items,
                                 float* ext_scratch, std::size_t ext_stride,
                                 std::string* error_msg) const {
  const int n = static_cast<int>(items.size());
  if (n < 1 || n > QWEN4EXP_MMQ_MTP_MAX_TOKENS) {
    AssignError(error_msg, "invalid MTP shortlist batch size");
    return false;
  }
  const auto [head_fmt, head_data] = MtpShortlistHead();
  const auto& target = model_->target_head();
  const int head_rows = static_cast<int>(target.rows);
  const int cols = static_cast<int>(target.cols);
  const int prefix = static_cast<int>(model_->draft_output().rows);
  const int table_cap = static_cast<int>(model_->draft_table_rows());

  Q8Input q{};
  if (head_fmt != QWEN4EXP_MMQ_MTP_HEAD_BF16 &&
      !Quantize(x, static_cast<std::uint32_t>(n),
                static_cast<std::uint32_t>(cols), &q, error_msg))
    return false;

  qwen4exp_mmq_mtp_batch batch{};
  batch.count = n;
  std::uint32_t ext_mask = 0;
  std::uint32_t any_ext_mask = 0;
  for (int t = 0; t < n; ++t) {
    const auto& item = items[static_cast<std::size_t>(t)];
    auto& seq = batch.seq[t];
    seq.table_ids = item.session->mtp_.draft_ids;
    seq.table_rows = table_cap;
    seq.token_out = item.token_out;
    if (item.cand_out != nullptr) {
      seq.cand_ids_out = item.cand_out->ids.data();
      seq.cand_logits_out = item.cand_out->logits.data();
      seq.cand_size_out = &item.cand_out->size;
    }
    if (item.session->mtp_.draft_table_rows > model_->draft_table_rows()) {
      any_ext_mask |= 1U << t;
      if (SketchedExtension(*item.session))
        ext_mask |= 1U << t;
    }
  }

  std::uint32_t* ext_max_words =
      ext_mask != 0 && model_->draft_sketch().counters != nullptr
          ? model_->draft_sketch().counters + 2
          : nullptr;

  if (qwen4exp_mmq_mtp_shortlist_score(
          model_->head_sketch(), model_->mtp_draft_table(), head_data, head_fmt,
          head_rows, prefix, cols, x, q.data, n, &batch, mtp_shortlist_scratch_,
          table_cap, ext_max_words, ext_mask, stream_) != 0) {
    AssignError(error_msg, "MTP shortlist score failed");
    return false;
  }

  if (any_ext_mask != 0) {
    for (int t = 0; t < n; ++t) {
      if ((any_ext_mask >> t & 1U) == 0U)
        continue;
      const auto& item = items[static_cast<std::size_t>(t)];
      float* ext_out = ext_scratch + static_cast<std::size_t>(t) * ext_stride;
      std::uint32_t* max_word =
          ext_max_words != nullptr && (ext_mask >> t & 1U) != 0U
              ? ext_max_words + t
              : nullptr;
      if (!DraftExtensionLogits(*item.session,
                                x + static_cast<std::size_t>(t) * cols, ext_out,
                                max_word, error_msg))
        return false;
      batch.seq[t].ext_logits = ext_out;
      batch.seq[t].ext_ids = item.session->mtp_.draft_ids + table_cap;
      batch.seq[t].ext_rows =
          static_cast<int>(item.session->mtp_.draft_table_rows) - table_cap;
    }
  }

  if (qwen4exp_mmq_mtp_shortlist_finish(
          n, prefix, &batch, mtp_shortlist_scratch_, table_cap, stream_) != 0) {
    AssignError(error_msg, "MTP shortlist finish failed");
    return false;
  }
  return true;
}

bool Executor::DraftTableLogits(const Session& session, const float* x,
                                float* logits, std::uint32_t* sketch_max,
                                std::string* error_msg) const {
  if (!Dense(DraftTable(session), x, logits, 1, error_msg))
    return false;
  MaskDraftLogits(logits, session.mtp_.draft_ids, model_->draft_table_rows(),
                  stream_);
  const auto& extension = model_->draft_extension();
  const bool sketched = SketchedExtension(session);
  std::uint32_t done = model_->draft_table_rows();
  return ForEachExtensionRun(
      extension.offsets, session.mtp_.draft_extension,
      [&](std::uint32_t first, std::uint32_t count) {
        float* out = logits + done;
        done += count;
        auto* q4k = extension.rows + std::size_t{first} * extension.row_bytes;
        if (sketched) {
          // As the prefix (DraftLogits), with the largest sketch logit of
          // both: most of these rows lie far below it.
          const auto& sketch = extension.sketch;
          const std::uint32_t cols = model_->draft_output().cols;
          const std::size_t group = std::size_t{first} * (cols / 32);
          Q8Input q;
          if (!Quantize(x, 1, cols, &q, error_msg))
            return false;
          if (qwen4exp_mmq_q4_K_sketch_vec_preq(
                  static_cast<const DraftSketchGroup*>(sketch.codes) + group,
                  static_cast<const std::uint8_t*>(sketch.scales) + group,
                  sketch.row_scales + first, q4k, q.data, out,
                  model_->draft_sketch().counters, static_cast<int>(count),
                  static_cast<int>(cols), kDraftSketchMargin, stream_,
                  sketch_max, done < session.mtp_.draft_table_rows) != 0) {
            AssignError(error_msg, "draft extension sketch failed");
            return false;
          }
          return true;
        }
        DeviceTensor rows = model_->draft_source();
        rows.data = q4k;
        rows.type = extension.type;
        rows.rows = count;
        rows.c12 = nullptr;
        rows.c12_side = nullptr;
        rows.c11 = {};
        return Dense(rows, x, out, 1, error_msg);
      });
}

bool Executor::DraftLogits(const Session& session, const float* x,
                           float* logits, std::string* error_msg) const {
  const auto& prefix = model_->draft_output();
  const auto& sketch = model_->draft_sketch();
  if (sketch.codes != nullptr && prefix.type == GgmlType::kQ4_K &&
      prefix.format_state == nullptr) {
    // Exact logits for the rows that can hold the argmax, sketch logits for
    // the rest (DeviceModel::SetDraftVocab): the argmax is the dense head's,
    // and the confidence gate sums sketch terms for the tail (0.2% of
    // measured gate decisions differed from the dense head's). A sampled
    // proposal is drawn from these logits: verification corrects for any
    // distribution it came from.
    Q8Input q;
    if (!Quantize(x, 1, prefix.cols, &q, error_msg))
      return false;
    if (qwen4exp_mmq_q4_K_sketch_vec_preq(
            sketch.codes, sketch.scales, sketch.row_scales, prefix.data, q.data,
            logits, sketch.counters, static_cast<int>(prefix.rows),
            static_cast<int>(prefix.cols), kDraftSketchMargin, stream_,
            sketch.counters, SketchedExtension(session)) != 0) {
      AssignError(error_msg, "Q4_K draft head sketch failed");
      return false;
    }
  } else if (!Dense(prefix, x, logits, 1, error_msg)) {
    return false;
  }
  return DraftTableLogits(session, x, logits + prefix.rows, sketch.counters,
                          error_msg);
}

bool Executor::DraftSketchLogits(const float* x, std::uint32_t rows,
                                 float* logits, std::uint32_t keep_max,
                                 bool* sketched, std::string* error_msg) const {
  *sketched = false;
  const auto& prefix = model_->draft_output();
  const auto& sketch = model_->draft_sketch();
  if (sketch.codes == nullptr || prefix.type != GgmlType::kQ4_K ||
      prefix.format_state != nullptr || rows == 0 ||
      rows + 2 >
          static_cast<std::uint32_t>(qwen4exp_mmq_q4_K_sketch_counters()))
    return true;
  Q8Input q;
  if (!Quantize(x, rows, prefix.cols, &q, error_msg))
    return false;
  if (qwen4exp_mmq_q4_K_sketch_rows_preq(
          sketch.codes, sketch.scales, sketch.row_scales, prefix.data, q.data,
          logits, sketch.counters, static_cast<int>(prefix.rows),
          static_cast<int>(rows), static_cast<int>(prefix.cols),
          static_cast<int>(prefix.rows), kDraftSketchMargin, stream_,
          keep_max) != 0) {
    AssignError(error_msg, "Q4_K draft head sketch failed");
    return false;
  }
  *sketched = true;
  return true;
}

bool Executor::EnsureRollback(Session& session, std::uint32_t depth,
                              std::string* error_msg) const {
  if (depth <= session.rollback_depth_)
    return true;
  if (depth >= options_.max_verify ||
      depth > std::size(session.ple_snapshots_.rows) ||
      session.spec_tokens_ != 0) {
    AssignError(error_msg, "invalid rollback allocation depth");
    return false;
  }
  const auto& c = config();
  const MixerHeads& heads = model_->trunk_heads();
  const std::size_t conv =
      std::size_t{c.ssm_conv_kernel - 1} * heads.SsmConvChannels();
  const std::size_t linear =
      c.num_layers - c.num_layers / c.full_attention_interval;
  const std::size_t ple =
      c.ple_layer >= 0 ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  session.rollback_allocations_.reserve(depth);
  session.ngram_snapshots_.resize(depth);
  for (auto row = session.rollback_depth_; row < depth; ++row) {
    const auto state =
        GdnRollbackRowFloats(row, heads.ssm_k, heads.ssm_v, heads.ssm_dim);
    const auto bytes = (linear * (conv + state) + ple) * sizeof(float);
    float* allocation = nullptr;
    if (!Check(hip::AllocateDevice(&allocation, bytes), "rollback allocation",
               error_msg))
      return false;
    session.rollback_allocations_.push_back(allocation);
    session.rollback_bytes_ += bytes;
    auto* next = allocation;
    for (std::uint32_t il = 0; il < c.num_layers; ++il) {
      if (!c.IsLinearLayer(il))
        continue;
      session.linear_[il].conv_snapshots.rows[row] = next;
      next += conv;
      session.linear_[il].state_snapshots.rows[row] = next;
      next += state;
    }
    if (ple != 0) {
      session.ple_snapshots_.rows[row] = next;
    }
    session.rollback_depth_ = row + 1;
  }
  return UploadRollbackTable(session, error_msg);
}

bool Executor::AllocateGdnRing(Session& session, std::string* error_msg) const {
  const MixerHeads& heads = model_->trunk_heads();
  const std::size_t ring =
      kGdnChainSlots *
      GdnRollbackRowFloats(1, heads.ssm_k, heads.ssm_v, heads.ssm_dim);
  std::size_t layers = 0;
  for (const auto& l : session.linear_)
    layers += l.state != nullptr ? 1 : 0;
  float* allocation = nullptr;
  if (!Check(hip::AllocateDevice(&allocation, layers * ring * sizeof(float)),
             "recurrent chain allocation", error_msg))
    return false;
  session.ring_allocation_ = allocation;
  for (auto& l : session.linear_) {
    if (l.state == nullptr)
      continue;
    l.ring = allocation;
    allocation += ring;
  }
  return true;
}

bool Executor::UploadRollbackTable(Session& session,
                                   std::string* error_msg) const {
  // The rows' addresses for GdnPending, which captured graphs read at run
  // time: a graph recorded before these rows existed still finds them.
  const auto& c = config();
  if (session.rollback_table_ == nullptr &&
      !Check(hip::AllocateDevice(
                 &session.rollback_table_,
                 2 * std::size_t{c.num_layers} * sizeof(RollbackRows)),
             "rollback table", error_msg))
    return false;
  std::vector<RollbackRows> table(2 * std::size_t{c.num_layers});
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    table[il] = session.linear_[il].state_snapshots;
    table[c.num_layers + il] = session.linear_[il].conv_snapshots;
  }
  return Check(hipMemcpyAsync(session.rollback_table_, table.data(),
                              table.size() * sizeof(RollbackRows),
                              hipMemcpyHostToDevice, stream_),
               "rollback table", error_msg) &&
         Check(Synchronize(stream_), "rollback table", error_msg);
}

std::size_t Executor::WideSegmentFloats() const {
  const auto& c = config();
  const MixerHeads& heads = model_->trunk_heads();
  const std::size_t conv =
      std::size_t{c.ssm_conv_kernel - 1} * heads.SsmConvChannels();
  const std::size_t full =
      GdnRollbackRowFloats(0, heads.ssm_k, heads.ssm_v, heads.ssm_dim);
  const std::size_t ple =
      c.ple_layer >= 0 ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  constexpr std::uint32_t kRows =
      static_cast<std::uint32_t>(sizeof(RollbackRows::rows) / sizeof(float*));
  std::size_t floats = ple * (kRows + 1);
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    if (!c.IsLinearLayer(il))
      continue;
    floats += conv * (kRows + 1) + full;
    for (std::uint32_t row = 0; row < kRows; ++row)
      floats +=
          GdnRollbackRowFloats(row, heads.ssm_k, heads.ssm_v, heads.ssm_dim);
  }
  return floats;
}

bool Executor::EnsureWideSegments(std::uint32_t segments,
                                  std::string* error_msg) const {
  if (wide_controls_ == nullptr &&
      !Check(hip::AllocateDevice(&wide_controls_, std::size_t{kWideRows / 8} *
                                                      sizeof(Session::Control)),
             "wide verification controls", error_msg))
    return false;
  const auto& c = config();
  const MixerHeads& heads = model_->trunk_heads();
  const std::size_t conv =
      std::size_t{c.ssm_conv_kernel - 1} * heads.SsmConvChannels();
  const std::size_t full =
      GdnRollbackRowFloats(0, heads.ssm_k, heads.ssm_v, heads.ssm_dim);
  const std::size_t ple =
      c.ple_layer >= 0 ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  constexpr std::uint32_t kRows =
      static_cast<std::uint32_t>(sizeof(RollbackRows::rows) / sizeof(float*));
  while (wide_segments_.size() < segments) {
    const std::size_t floats = WideSegmentFloats();
    float* allocation = nullptr;
    if (!Check(hip::AllocateDevice(&allocation, floats * sizeof(float)),
               "wide rollback allocation", error_msg))
      return false;
    wide_allocations_.push_back(allocation);
    WideSegment seg;
    seg.conv.resize(c.num_layers);
    seg.state.resize(c.num_layers);
    seg.conv_start.resize(c.num_layers, nullptr);
    seg.state_start.resize(c.num_layers, nullptr);
    auto* next = allocation;
    for (std::uint32_t il = 0; il < c.num_layers; ++il) {
      if (!c.IsLinearLayer(il))
        continue;
      seg.conv_start[il] = next;
      next += conv;
      seg.state_start[il] = next;
      next += full;
      for (std::uint32_t row = 0; row < kRows; ++row) {
        seg.conv[il].rows[row] = next;
        next += conv;
        seg.state[il].rows[row] = next;
        next +=
            GdnRollbackRowFloats(row, heads.ssm_k, heads.ssm_v, heads.ssm_dim);
      }
    }
    if (ple != 0) {
      seg.ple_start = next;
      next += ple;
      for (std::uint32_t row = 0; row < kRows; ++row) {
        seg.ple.rows[row] = next;
        next += ple;
      }
    }
    wide_segments_.push_back(std::move(seg));
  }
  return true;
}

bool Executor::EnsureKv(Session& session, std::uint32_t trunk_end,
                        std::uint32_t mtp_end, std::string* error) const {
  const auto ensure = [&](const auto& regions, std::size_t end) {
    for (const auto& region : regions) {
      if (!region->Ensure(end + kKvTileRows, error))
        return false;
      region->MapAhead(end + kKvAheadRows);
    }
    return true;
  };
  // Pooled keys stay backed whole; a restore can leave pages to map again.
  const auto whole = [&](const auto& regions) {
    return std::ranges::all_of(regions, [&](const auto& region) {
      return region->Ensure(region->shape().rows, error);
    });
  };
  return ensure(session.kv_regions_, trunk_end) &&
         ensure(session.mtp_kv_regions_, mtp_end) &&
         whole(session.pooled_regions_) && whole(session.mtp_pooled_regions_);
}

void Executor::MapKvAhead(Session& session, std::uint32_t trunk_end,
                          std::uint32_t mtp_end) const {
  for (const auto& region : session.kv_regions_)
    region->MapAhead(trunk_end + kKvAheadRows);
  for (const auto& region : session.mtp_kv_regions_)
    region->MapAhead(mtp_end + kKvAheadRows);
}

bool Executor::UnshareKv(Session& session, bool draft, std::uint32_t first,
                         std::uint32_t end, std::uint32_t kept,
                         std::uint32_t first_block, std::uint32_t end_block,
                         std::uint32_t kept_block, std::string* error) const {
  for (const auto& region :
       draft ? session.mtp_kv_regions_ : session.kv_regions_)
    if (!region->PrepareWrite(first, end, kept, error))
      return false;
  for (const auto& region :
       draft ? session.mtp_pooled_regions_ : session.pooled_regions_)
    if (!region->PrepareWrite(first_block, end_block, kept_block, error))
      return false;
  // Replaced pages reach the device, and get their copies, only now: one
  // barrier for every buffer. Two atomic reads when nothing was replaced.
  const auto& regions = draft ? session.mtp_kv_regions_ : session.kv_regions_;
  return regions.empty() || regions.front()->SettleRemaps(error);
}

Executor::SessionStateLayout Executor::DeclareSessionState(
    core::SessionMode mode, std::uint32_t max_context) const {
  const Config& c = config();
  const MixerHeads& heads = model_->trunk_heads();
  SessionStateLayout layout(kKvTileRows);
  auto& state = layout.state;
  const std::size_t kv_row = heads.AttentionKvDim() * sizeof(__half);
  const std::size_t index_bytes =
      std::size_t{IndexerCapacity(c, options_.max_batch, max_context)} *
      c.indexer_head_dim * sizeof(float);
  // Every pass pools the blocks it completes, so only an incomplete block
  // precedes the current batch in the raw ring (index_k); completed block
  // keys stay in block_k, one row per compressed block. The ring keeps room
  // for an older snapshot's pre-budget backlog (Executor::PoolBacklog).
  const gufo::mem::RegionShape pooled{
      .row_bytes = c.indexer_head_dim * sizeof(__half),
      .rows = std::size_t{max_context} / c.compress_ratio + 1};
  const auto attention = [&](std::size_t row_bytes) {
    SessionStateLayout::Layer ids;
    ids.k = state.Context({.row_bytes = row_bytes, .rows = max_context});
    ids.v = state.Context({.row_bytes = row_bytes, .rows = max_context});
    ids.index_k = state.Fixed(index_bytes);
    ids.block_k = state.Whole(pooled);
    return ids;
  };
  layout.layers.resize(c.num_layers);
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    auto& ids = layout.layers[il];
    if (c.IsLinearLayer(il)) {
      ids.conv = state.Fixed(std::size_t{c.ssm_conv_kernel - 1} *
                             heads.SsmConvChannels() * sizeof(float));
      ids.state = state.Fixed(std::size_t{heads.ssm_v} * heads.ssm_dim *
                              heads.ssm_dim * sizeof(float));
    } else {
      ids = attention(kv_row);
    }
  }
  if (c.ple_layer >= 0)
    layout.ple_history = state.Fixed(std::size_t{c.PleConvHistory()} *
                                     c.HcDim() * sizeof(float));
  layout.control = state.Fixed(sizeof(Session::Control));
  if (options_.text_lora)
    layout.lora_scratch = state.Fixed(kPackedLoraFloats * sizeof(float));
  if (mode == core::SessionMode::kSpeculative) {
    if (halo_mtp_ && default_stages_ && has_mtp() &&
        model_->tp_world_size() == 1 && c.vocab_size == 248320) {
      const auto& head = model_->output_q6k();
      const bool direct = !head.empty() && head.cols == c.hidden_size &&
                          head.rows == c.vocab_size &&
                          !model_->output().format_state;
      static_assert(kMaxFrontierRows == kVecBatch);
      const auto rows =
          std::min(direct ? std::min(kVecBatch, max_speculative()) : 1u,
                   frontier_rows_cap_);
      layout.frontier_bytes = rows * c.vocab_size * sizeof(float);
    }
    // Wide copy verification keeps every verified trunk hidden row for the
    // draft catch-up (target_hidden); h is the draft block's own row.
    layout.mtp_target_hidden = state.Fixed(
        std::size_t{std::max(options_.max_speculative, max_copy_rows())} *
        c.HcDim() * sizeof(float));
    layout.mtp =
        attention(model_->draft_heads().AttentionKvDim() * sizeof(__half));
    layout.mtp_h = state.Fixed(std::size_t{c.HcDim()} * sizeof(float));
    if (!model_->draft_output().empty()) {
      layout.mtp_draft_rows = state.Fixed(
          std::size_t{model_->draft_table_rows()} * model_->output_row_bytes() +
          4096);
      layout.mtp_draft_ids = state.Fixed(
          std::size_t{model_->draft_table_capacity()} * sizeof(std::int32_t));
    }
  }
  return layout;
}

std::size_t Executor::RollbackBytes(std::uint32_t depth) const noexcept {
  if (depth == 0)
    return 0;
  const auto& c = config();
  const MixerHeads& heads = model_->trunk_heads();
  const std::size_t attention = c.num_layers / c.full_attention_interval;
  const std::size_t linear = c.num_layers - attention;
  const std::size_t conv =
      std::size_t{c.ssm_conv_kernel - 1} * heads.SsmConvChannels();
  const std::size_t state =
      std::size_t{heads.ssm_v} * heads.ssm_dim * heads.ssm_dim;
  const std::size_t ple =
      c.ple_layer >= 0 ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  const std::size_t rollback_state =
      state + (depth - 1) * GdnRollbackRowFloats(1, heads.ssm_k, heads.ssm_v,
                                                 heads.ssm_dim);
  return ((linear * conv + ple) * depth + linear * rollback_state) *
         sizeof(float);
}

std::size_t Executor::DemandMappedBytes(core::SessionMode mode,
                                        std::uint32_t max_context) const {
  if (!gufo::mem::DemandMapped())
    return 0;
  return DeclareSessionState(mode, max_context)
      .state.ContextBytes(gufo::mem::StateBytes::kPages);
}

std::size_t Executor::SessionBytes(core::SessionMode mode,
                                   std::uint32_t max_context,
                                   std::uint32_t rollback_depth) const {
  const auto count = gufo::mem::DemandMapped() ? gufo::mem::StateBytes::kPages
                                               : gufo::mem::StateBytes::kSize;
  const auto layout = DeclareSessionState(mode, max_context);
  return layout.state.Bytes(count) + layout.frontier_bytes +
         RollbackBytes(rollback_depth);
}

std::size_t Executor::DeferredScratchBytes() const {
  const auto& c = config();
  const auto& heads = model_->trunk_heads();
  std::size_t bytes = batch_logits_ == nullptr
                          ? BatchLogitRows() * c.vocab_size * sizeof(float)
                          : 0;
  // These lazy batch allocations share the admission budget on the APU.
  if (!hook_park_)
    bytes += HookParkBytes();
  if (!batch_controls_)
    bytes += kDecodeSessions * sizeof(Session::Control);
  if (!batch_steer_scales_host_)
    bytes += kDecodeBatchRows * sizeof(float);
  if (!batch_steer_scales_)
    bytes += kDecodeBatchRows * sizeof(float);
  if (has_mtp() && !batch_candidates_host_)
    bytes += kDecodeSessions * sizeof(MtpCandidateLogits);
  if (!batch_gdn_host_ && c.ssm_head_dim == 128 && c.ssm_conv_kernel == 4)
    bytes += std::size_t{c.num_layers} * kDecodeSessions * sizeof(GdnBatchItem);
  if (!attn_batch_table_ && default_stages_ && c.compress_ratio != 0) {
    const auto size = BatchAttentionSize();
    bytes += 2 * size.table + size.partials + size.lists + size.counts;
  }
  const auto linear = c.num_layers - c.num_layers / c.full_attention_interval;
  const auto conv =
      std::size_t{c.ssm_conv_kernel - 1} * heads.SsmConvChannels();
  const auto state = std::size_t{heads.ssm_v} * heads.ssm_dim * heads.ssm_dim;
  const auto ple =
      c.ple_layer >= 0 ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  const auto mutable_bytes = (linear * (conv + state) + ple) * sizeof(float);
  // Slot 0 holds a pass's first in-pass checkpoint. A pass with more takes
  // the others only while it runs (ReleasePassCheckpointStorage).
  if (!checkpoint_storage_[0]) {
    bytes +=
        mutable_bytes + (has_mtp() ? std::size_t{options_.max_speculative} *
                                         c.HcDim() * sizeof(float)
                                   : 0);
  }
  // Rollback rows of a wide copy verification's later segments.
  const std::size_t wide_segments = max_copy_rows() / 8;
  if (wide_segments > 1 + wide_segments_.size())
    bytes += (wide_segments - 1 - wide_segments_.size()) * WideSegmentFloats() *
             sizeof(float);
  // Committed spare blocks for captures, whether or not they exist yet.
  return bytes + SnapshotAllocator::SpareBytes(mutable_bytes);
}

const void* Executor::ReadyQ8(const float* x, std::uint32_t n_tokens,
                              std::uint32_t k) const {
  for (const ReadyRows* r : {&xn_q8_ready_, &mixed_q8_ready_}) {
    if (r->src != nullptr && r->src == x && r->n == n_tokens && r->k == k) {
      return r->data;
    }
  }
  return nullptr;
}

void Executor::DropReadyQ8() const {
  xn_q8_ready_ = {};
  mixed_q8_ready_ = {};
  pending_combine_ = {};  // a cancelled pass may have left one
  // Scratch rows are reused: the draft embeddings share the mixed row's buffer,
  // so a wide pass would otherwise read the previous pass's activations.
  q8t_src_ = nullptr;
  half_src_ = nullptr;
}

bool Executor::Quantize(const float* x, std::uint32_t n_tokens, std::uint32_t k,
                        Q8Input* q, std::string* error_msg) const {
  q->x = x;
  q->data = nullptr;
  q->n = n_tokens;
  q->k = k;
  if (MatrixRows(n_tokens)) {
    return true;  // the tiled path quantizes per call
  }
  if (const void* ready = ReadyQ8(x, n_tokens, k)) {
    q->data = ready;
    return true;
  }
  // Two slots alternate, so an input stays valid across one other
  // quantization; captured graphs replay the same alternation.
  void* slot = s_.x_q8[q8_slot_];
  q8_slot_ ^= 1u;
  if (qwen4exp_mmq_quantize_q8_1(x, slot, static_cast<int>(n_tokens),
                                 static_cast<int>(k), stream_) != 0) {
    AssignError(error_msg, "activation quantization failed");
    return false;
  }
  q->data = slot;
  return true;
}

float Executor::YarnLevelFor(std::size_t end_position) const noexcept {
  return dynamic_yarn_
             ? DynamicYarnLevel(end_position, yarn_max_.original_context,
                                yarn_max_.factor)
             : 1.0F;
}

std::size_t Executor::YarnLevelRows(std::size_t end,
                                    std::size_t cap) const noexcept {
  return dynamic_yarn_
             ? DynamicYarnLevelRows(end, cap, yarn_max_.original_context,
                                    yarn_max_.factor)
             : cap;
}

bool Executor::SetYarnFactor(Session& s, float factor, std::string* error_msg) {
  if (!dynamic_yarn_ || factor == s.yarn_factor_) {
    return true;
  }
  const Config& c = config();
  YarnRope to{};
  if (factor != 1.0F) {
    RopeScaling scaling = yarn_max_;
    scaling.factor = factor;
    to = MakeYarnRope(scaling, c.rotary_dim, c.rope_theta);
  }
  const YarnRope from = s.yarn_rope_;
  // Re-rotation rewrites rows that readers may still hold: retained snapshots
  // and the rows the cache borrowed or is copying out.
  s.PreserveSnapshots(0, 0);
  if (s.continuation_hooks_) {
    s.continuation_hooks_->BeforeRewrite(false, 0, s.position_, 0, s.blocks_);
    s.continuation_hooks_->BeforeRewrite(true, 0, s.mtp_.position, 0,
                                         s.mtp_.blocks);
  }
  // A prefill checkpoint over these rows is consumed before the next
  // forward, which this precedes.
  for (auto& a : s.attention_) {
    if (a.k_cache != nullptr && s.position_ != 0)
      RerotateKeys(a.k_cache, a.k_cache, 0, s.position_,
                   model_->trunk_heads().attn_kv, c.head_dim, c.rotary_dim, 1,
                   c.rope_theta, a.rope, from, to, stream_);
    if (a.block_k != nullptr && s.blocks_ != 0 && c.compress_ratio != 0)
      RerotateKeys(a.block_k, a.block_k, 0, s.blocks_, 1, c.indexer_head_dim,
                   c.rotary_dim, c.compress_ratio, c.rope_theta, a.rope, from,
                   to, stream_);
  }
  const auto* mtp_rope = s.vision_input_.rope();
  if (s.mtp_.k_cache != nullptr && s.mtp_.position != 0)
    RerotateKeys(s.mtp_.k_cache, s.mtp_.k_cache, 0, s.mtp_.position,
                 model_->draft_heads().attn_kv, c.head_dim, c.rotary_dim, 1,
                 c.rope_theta, mtp_rope, from, to, stream_);
  if (s.mtp_.block_k != nullptr && s.mtp_.blocks != 0 && c.compress_ratio != 0)
    RerotateKeys(s.mtp_.block_k, s.mtp_.block_k, 0, s.mtp_.blocks, 1,
                 c.indexer_head_dim, c.rotary_dim, c.compress_ratio,
                 c.rope_theta, mtp_rope, from, to, stream_);
  if (Synchronize(stream_) != hipSuccess || hipGetLastError() != hipSuccess) {
    AssignError(error_msg, "dynamic YaRN re-rotation failed");
    return false;
  }
  // Captured decode graphs carry the old constants by value.
  for (auto& [key, exec] : s.graphs_)
    (void)hipGraphExecDestroy(exec);
  s.graphs_.clear();
  s.yarn_factor_ = factor;
  s.yarn_rope_ = to;
  UseYarn(s);
  return true;
}

void Executor::CopyNativeKeys(const Session& s, const __half* rows,
                              std::uint32_t first, std::uint32_t count,
                              bool pooled, const qwen::vision::DeviceRope* rope,
                              __half* destination, hipStream_t stream,
                              bool draft) const {
  const Config& c = config();
  const auto heads = pooled  ? 1U
                     : draft ? model_->draft_heads().attn_kv
                             : model_->trunk_heads().attn_kv;
  const auto dim = pooled ? c.indexer_head_dim : c.head_dim;
  RerotateKeys(rows + std::size_t{first} * heads * dim, destination, first,
               count, heads, dim, c.rotary_dim, pooled ? c.compress_ratio : 1,
               c.rope_theta, rope, s.yarn_rope_, YarnRope{}, stream);
}

void Executor::AdoptYarnFactor(Session& s, float factor) {
  if (!dynamic_yarn_)
    return;
  const Config& c = config();
  YarnRope rope{};
  if (factor != 1.0F) {
    RopeScaling scaling = yarn_max_;
    scaling.factor = factor;
    rope = MakeYarnRope(scaling, c.rotary_dim, c.rope_theta);
  }
  if (factor != s.yarn_factor_) {
    for (auto& [key, exec] : s.graphs_)
      (void)hipGraphExecDestroy(exec);
    s.graphs_.clear();
  }
  s.yarn_factor_ = factor;
  s.yarn_rope_ = rope;
  UseYarn(s);
}

}  // namespace gufo::models::qwen4exp::rocm
