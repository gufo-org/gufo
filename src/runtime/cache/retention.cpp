#include "src/runtime/cache/retention.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

#include "gufo/prompt_cache.h"
#include "src/platform/ffi/cpp/rust_callback.hpp"
#include "src/runtime/cache/ledger_handle.hpp"

namespace gufo::cache {
namespace {
bool Continuation(RetentionPurpose p) {
  return p == RetentionPurpose::kContinuation ||
         p == RetentionPurpose::kBranchPoint;
}
std::uint32_t MaxRank(RetentionPurpose p) {
  return p == RetentionPurpose::kRetry     ? 0
         : p == RetentionPurpose::kHistory ? 1
                                           : 3;
}
// The policy's ledger charge: a constant of the cache, not today's size.
constexpr std::size_t kPolicyBytes = 11392;
// Chunk index of a component's first retained row. Window components start
// past row 0, so peers align chunks by row, never by vector position.
std::size_t FirstChunk(const CheckpointComponent& c) {
  return HasRows(c.descriptor.kind)
             ? static_cast<std::size_t>(
                   FirstChunkRow(c.descriptor, c.position.valid_rows) /
                   c.descriptor.rows_per_chunk)
             : 0;
}
GufoCacheSequence Sequence(std::span<const Token> tokens,
                           const Identity& compatibility,
                           const Identity& input) {
  return {tokens.data(),        tokens.size(), compatibility.data(),
          compatibility.size(), input.data(),  input.size()};
}
GufoRetentionRequest Borrow(const RetentionRequest& r) {
  static_assert(sizeof(CheckpointId) == sizeof(std::uint64_t));
  return {
      Sequence(r.tokens, r.compatibility, r.input),
      static_cast<std::uint8_t>(r.purpose),
      r.source.value,
      reinterpret_cast<const std::uint64_t*>(r.protected_checkpoints.data()),
      r.protected_checkpoints.size(),
      r.preserve_source,
      r.reused,
      r.reused_tokens,
      r.optional_frontier,
      r.supersedes_prefixes};
}
// A checkpoint's payload as the policy compares it.
struct PayloadList {
  std::vector<GufoRetentionComponent> components;
  std::vector<GufoRetentionChunk> chunks;
  // A short prompt's rows against its private state and windows, which are a
  // fixed cost per checkpoint.
  std::size_t rows{}, state{};
  // Tails and private state, which no other checkpoint shares.
  std::size_t own{};
  explicit PayloadList(const Checkpoint& checkpoint) {
    for (const auto& c : checkpoint.Components()) {
      const auto valid = c.position.valid_rows;
      if (c.descriptor.kind == ComponentKind::kPrivateState)
        state += c.descriptor.state_bytes;
      else if (c.descriptor.kind == ComponentKind::kWindowRows)
        state += (valid - FirstChunkRow(c.descriptor, valid)) *
                 c.descriptor.row_bytes;
      else
        rows += valid * c.descriptor.row_bytes;
      if (c.private_state)
        own += c.private_state->Bytes();
      if (c.tail)
        own += c.tail->Bytes();
      components.push_back(
          {c.descriptor.id.value, FirstChunk(c), c.chunks.size()});
      // A live chunk's payload identifies it, as SameChunk compares owners.
      for (const auto& chunk : c.chunks)
        chunks.push_back({reinterpret_cast<std::uintptr_t>(&chunk.Storage()),
                          chunk.Storage().Bytes()});
    }
  }
};
}  // namespace
std::size_t GridLimit(std::size_t ram_bytes, std::size_t private_bytes) {
  return private_bytes
             ? std::min<std::size_t>(4, ram_bytes / 12 / private_bytes)
             : 4;
}
std::vector<CaptureCandidate> PlanCaptures(const Adapter& adapter,
                                           const Slot& slot,
                                           const CapturePlanRequest& r) {
  if (r.reused > r.prompt || r.stable > r.prompt || r.common > r.prompt ||
      std::ranges::any_of(r.branch_points,
                          [&](Rows position) { return position > r.prompt; }))
    throw std::invalid_argument("capture boundary outside prompt");
  const auto passes = adapter.PlanPrefill(slot, r.reused, r.prompt);
  Rows previous = r.reused;
  for (const auto end : passes) {
    if (end <= previous || end > r.prompt)
      throw std::invalid_argument("invalid adapter prefill plan");
    previous = end;
  }
  if (previous != r.prompt)
    throw std::invalid_argument("incomplete adapter prefill plan");
  std::vector<CaptureCandidate> result;
  const auto add = [&](Rows boundary, CheckpointPurpose purpose,
                       bool required) {
    if (!boundary || boundary < r.reused ||
        std::ranges::find(r.already_retained, boundary) !=
            r.already_retained.end())
      return;
    auto found =
        std::ranges::find(result, boundary, &CaptureCandidate::boundary);
    if (found != result.end()) {
      found->required |= required;
      if (purpose == CheckpointPurpose::kLearned && !found->required)
        found->purpose = purpose;
      return;
    }
    result.push_back(
        {boundary, purpose, required,
         boundary > r.reused && !std::ranges::binary_search(passes, boundary)});
  };
  add(r.reused, CheckpointPurpose::kPrompt, true);
  add(r.stable, CheckpointPurpose::kPrompt, true);
  add(r.prompt, CheckpointPurpose::kPrompt, true);
  if (r.grid && r.prompt) {
    const bool on_passes = adapter.GetCapabilities().grid_on_pass_ends;
    // Where an on-pass grid capture may end: each pass end, and halfway
    // through a long pass, where one extra epoch keeps re-prefill after an
    // edit short.
    std::vector<Rows> stops;
    if (on_passes) {
      Rows start = r.reused;
      for (const auto end : passes) {
        const Rows half = (start + (end - start) / 2) / 2048 * 2048;
        if (half > start && half - start >= 4096 && end - half >= 4096)
          stops.push_back(half);
        stops.push_back(end);
        start = end;
      }
    }
    const auto& ends = on_passes ? stops : passes;
    const Rows grid = (r.prompt - 1) / 2048;
    const Rows count = std::min<Rows>(grid, 4);
    std::vector<Rows> points;
    Rows snapped = 0;
    for (Rows i = 1; i <= count; ++i) {
      Rows position = (grid / count * i + grid % count * i / count) * 2048;
      auto pass = std::ranges::upper_bound(ends, position);
      if (pass != ends.begin() &&
          (on_passes || position - *std::prev(pass) <= 128) &&
          *std::prev(pass) > r.reused && *std::prev(pass) - r.reused >= 2048)
        position = *std::prev(pass);
      else if (on_passes)
        continue;
      else if (!std::ranges::binary_search(passes, position))
        position = adapter.OptionalCaptureBoundary(slot, position, r.prompt);
      // Grid points that snap to one stop plan it once.
      if (on_passes && position == snapped)
        continue;
      snapped = position;
      if (position > r.reused && position - r.reused >= 2048 &&
          r.prompt - position > 128)
        points.push_back(position);
    }
    // Under a limit, spread the kept points up to the deepest: another
    // question about the same long document resumes there, an edit at one
    // before it. A single point, or those of a prompt whose deepest one RAM
    // cannot hold, stay the shallowest.
    if (points.size() > r.grid_limit) {
      if (r.grid_limit >= 2 && points.back() <= r.grid_reach)
        for (std::size_t i = 0; i < r.grid_limit; ++i)
          points[i] = points[(i + 1) * points.size() / r.grid_limit - 1];
      points.resize(r.grid_limit);
    }
    for (const auto position : points)
      add(position, CheckpointPurpose::kGrid, false);
  }
  const auto learned = [&](Rows position) {
    if (!std::ranges::binary_search(passes, position))
      position = adapter.OptionalCaptureBoundary(slot, position, r.prompt);
    if (position < r.reused || position - r.reused < 512)
      return;
    Rows planned = 0;
    for (const auto& c : result)
      if (c.boundary > r.reused && c.boundary <= position)
        planned = std::max(planned, c.boundary);
    if (planned && position - planned <= 64)
      position = planned;
    add(position, CheckpointPurpose::kLearned, false);
  };
  for (const auto position : r.branch_points)
    if (position < r.prompt)
      learned(position);
  if (r.learn && r.common >= r.reused && r.prompt - r.common > 64)
    learned(r.common);
  std::ranges::sort(result, {}, &CaptureCandidate::boundary);
  return result;
}
void RetentionPolicy::PolicyFree::operator()(
    GufoRetention* policy) const noexcept {
  gufo_retention_free(policy);
}
// What each record restores, by slot.
struct RetentionSequences {
  std::array<GufoCacheSequence, RetentionPolicy::kRecordLimit> values{};
  explicit RetentionSequences(const auto& records) {
    for (std::size_t i = 0; i < records.size(); ++i)
      if (const auto* checkpoint = records[i].checkpoint.get())
        values[i] = Sequence(checkpoint->Tokens(), checkpoint->Compatibility(),
                             checkpoint->Input());
  }
};
RetentionPolicy::RetentionPolicy(ResourceLedger& ledger, PrefixIndex& index,
                                 RetentionEventSink* sink, std::size_t limit)
    : ledger_(ledger), index_(index), sink_(sink), limit_(limit) {
  if (!limit || limit > kRecordLimit)
    throw std::invalid_argument("invalid retention record limit");
  metadata_ =
      ledger.Reserve(ResourceCategory::kMetadata, kPolicyBytes).Convert();
  policy_.reset(gufo_retention_new(detail::LedgerHandle(ledger), limit));
  if (!policy_)
    throw std::bad_alloc();
}
RetentionPolicy::~RetentionPolicy() {
  for (std::size_t i = 0; i < limit_; ++i)
    if (records_[i].checkpoint)
      Erase(i, RetentionReason::kShutdown, Priority(i));
}
std::size_t RetentionPolicy::Known(CheckpointId id) const {
  const auto i = gufo_retention_find(policy_.get(), id.value);
  if (i == limit_)
    throw std::invalid_argument("unknown retained checkpoint");
  return i;
}
std::uint32_t RetentionPolicy::Priority(
    std::size_t i, const RetentionRequest* incoming) const {
  if (!incoming)
    return gufo_retention_rank(policy_.get(), i, nullptr, nullptr);
  const RetentionSequences sequences(records_);
  const auto request = Borrow(*incoming);
  return gufo_retention_rank(policy_.get(), i, sequences.values.data(),
                             &request);
}
// Answers what the policy asks about a record while it chooses a victim.
struct RetentionPolicy::Selection {
  const RetentionPolicy& policy;
  const RetentionRequest& request;
  core::ffi::CallbackFailure failure;
  [[nodiscard]] bool Answer(std::uint8_t question, std::size_t slot) const {
    const auto& record = policy.records_[slot];
    switch (question) {
      case GUFO_RETENTION_PERSISTING:
        // A disk job pins every payload of the checkpoint it writes,
        // including the private state.
        for (const auto& c : record.checkpoint->Components())
          if (c.private_state)
            return c.private_state->PersistencePinned();
        return false;
      case GUFO_RETENTION_RETURNS_MEMORY:
        return !request.returns_memory ||
               request.returns_memory(*record.checkpoint);
      case GUFO_RETENTION_DURABLE:
        return policy.index_.IsDurable(record.entry);
      case GUFO_RETENTION_DURABLE_COPY:
        return policy.index_.HasDurableCopy(*record.checkpoint);
      default:
        throw std::logic_error("unknown retention question");
    }
  }
  static int Ask(void* context, std::uint8_t question,
                 std::size_t slot) noexcept {
    auto& self = *static_cast<Selection*>(context);
    return self.failure.Guard(false,
                              [&] { return self.Answer(question, slot); });
  }
};
std::size_t RetentionPolicy::Victim(const RetentionRequest& r,
                                    bool record_pressure) const {
  const RetentionSequences sequences(records_);
  const auto request = Borrow(r);
  Selection selection{*this, r, {}};
  const auto victim =
      gufo_retention_victim(policy_.get(), sequences.values.data(), &request,
                            record_pressure, &Selection::Ask, &selection);
  selection.failure.Rethrow();
  return victim;
}
void RetentionPolicy::Emit(RetentionAction action, RetentionReason reason,
                           CheckpointId id, Rows boundary,
                           RetentionPurpose purpose, std::uint32_t rank,
                           std::uint64_t used, std::size_t freed,
                           const Checkpoint* admitted) noexcept {
  const RetentionEvent event{++sequence_,
                             action,
                             reason,
                             id,
                             boundary,
                             purpose,
                             rank,
                             used,
                             freed,
                             size_,
                             ledger_.Snapshot().total_bytes,
                             RetainedPayloadBytes(),
                             admitted};
  if (sink_)
    sink_->Emit(event);
}
void RetentionPolicy::Erase(std::size_t i, RetentionReason reason,
                            std::uint32_t rank) {
  const auto before = ledger_.Snapshot().total_bytes;
  auto& e = records_[i];
  GufoRetentionRecord record{};
  (void)gufo_retention_record(policy_.get(), i, &record);
  if (demote_ && record.persistable &&
      !gufo_retention_is_unused_frontier(policy_.get(), i) &&
      (reason == RetentionReason::kByteCapacity ||
       reason == RetentionReason::kRecordCapacity) &&
      !index_.IsDurable(e.entry)) {
    try {
      demote_(e.checkpoint);
    } catch (...) {
      // Demotion is optional; pressure still releases the resident record.
    }
  }
  index_.DropResident(e.entry);
  gufo_retention_erase(policy_.get(), i);
  e = {};
  --size_;
  const auto after = ledger_.Snapshot().total_bytes;
  Emit(RetentionAction::kRemoved, reason, {record.id}, record.boundary,
       static_cast<RetentionPurpose>(record.purpose), rank, record.last_used,
       before > after ? before - after : 0);
}
bool RetentionPolicy::Reclaim(const RetentionRequest& r) {
  if (r.new_payload_bytes > ledger_.Limits().ram_bytes)
    return false;
  const auto victim = Victim(r, false);
  if (victim == limit_)
    return false;
  Erase(victim, RetentionReason::kByteCapacity, Priority(victim, &r));
  return true;
}

bool RetentionPolicy::Admit(const RetentionRequest& r, const Capture& capture) {
  auto purpose = r.purpose;
  const auto refuse = [&](RetentionReason reason) {
    Emit(RetentionAction::kRefused, reason, {}, r.tokens.size(), purpose,
         MaxRank(purpose), 0);
    return false;
  };
  if (r.stop.stop_requested())
    return refuse(RetentionReason::kCancelled);
  if (r.tokens.empty() || r.stable > r.tokens.size() || !capture)
    return refuse(RetentionReason::kInvalid);
  const auto limits = ledger_.Limits();
  if (r.new_payload_bytes > limits.total_bytes ||
      r.new_payload_bytes > limits.ram_bytes)
    return refuse(RetentionReason::kByteCapacity);
  // ReserveSnapshot's optional-role record guard precedes its exact-match
  // search. Republishing an exact boundary still needs an eligible victim.
  if (size_ == limit_ && !Continuation(r.purpose) && Victim(r, true) == limit_)
    return refuse(RetentionReason::kRecordCapacity);
  // Exact replacement keeps explicit and inferred branch status even if
  // capture later needs space. A stale unrelated victim can permit optional
  // admission without making the exact match safe to downgrade.
  int branch{};
  const auto exact = [&] {
    const RetentionSequences sequences(records_);
    const auto wanted = Sequence(r.tokens, r.compatibility, r.input);
    return gufo_retention_exact(policy_.get(), sequences.values.data(), &wanted,
                                &branch);
  }();
  if (branch)
    purpose = RetentionPurpose::kBranchPoint;
  if (exact == limit_ && size_ == limit_ && Victim(r, true) == limit_)
    return refuse(RetentionReason::kRecordCapacity);
  // An exact replacement keeps its conversation's reuse.
  GufoRetentionRecord replaced{};
  if (exact != limit_)
    (void)gufo_retention_record(policy_.get(), exact, &replaced);
  while (true) {
    if (r.stop.stop_requested())
      return refuse(RetentionReason::kCancelled);
    try {
      auto checkpoint = capture();
      if (!checkpoint || !index_.IsResidentCoherent(*checkpoint) ||
          checkpoint->Compatibility() != r.compatibility ||
          checkpoint->Input() != r.input ||
          !std::ranges::equal(checkpoint->Tokens(), r.tokens)) {
        checkpoint.reset();
        return refuse(RetentionReason::kInvalid);
      }
      if (r.stop.stop_requested()) {
        checkpoint.reset();
        return refuse(RetentionReason::kCancelled);
      }
      std::vector<ComponentAvailability> available;
      for (const auto& c : checkpoint->Components())
        available.push_back({c.descriptor.id, true, false});
      const PayloadList payload(*checkpoint);
      const auto entry =
          index_.Insert(checkpoint, std::move(available), r.stable);
      if (exact != limit_ && records_[exact].checkpoint) {
        (void)gufo_retention_record(policy_.get(), exact, &replaced);
        Erase(exact, RetentionReason::kExactReplacement, Priority(exact, &r));
      } else if (size_ == limit_) {
        const auto victim = Victim(r, true);
        const RetentionSequences sequences(records_);
        const auto request = Borrow(r);
        const bool edited = gufo_retention_edited(
            policy_.get(), sequences.values.data(), &request, victim);
        Erase(victim,
              edited ? RetentionReason::kEditedTail
                     : RetentionReason::kRecordCapacity,
              Priority(victim, &r));
      }
      const auto target = gufo_retention_free_slot(policy_.get());
      auto& e = records_[target];
      e = {std::move(checkpoint), entry};
      const GufoRetentionAdmission admission{
          e.checkpoint->Id().value,
          e.checkpoint->Purpose() == CheckpointPurpose::kGenerated,
          r.persistable,
          static_cast<std::uint8_t>(purpose),
          r.stable,
          r.turn,
          r.reused,
          r.reused_tokens,
          replaced.was_reused,
          replaced.reused_at,
          replaced.frontier_used,
          replaced.turn_reused,
          payload.rows,
          payload.state,
          payload.own,
          payload.components.data(),
          payload.components.size(),
          payload.chunks.data(),
          payload.chunks.size()};
      std::uint32_t rank{};
      const RetentionSequences sequences(records_);
      if (gufo_retention_admit(policy_.get(), &admission,
                               sequences.values.data(),
                               &rank) != GUFO_LEDGER_OK) {
        e = {};
        index_.Erase(entry);
        return refuse(RetentionReason::kCaptureFailure);
      }
      ++size_;
      GufoRetentionRecord record{};
      (void)gufo_retention_record(policy_.get(), target, &record);
      Emit(RetentionAction::kAdmitted, RetentionReason::kCaptured, {record.id},
           record.boundary, purpose, rank, record.last_used, 0,
           e.checkpoint.get());
      return true;
    } catch (const ResourceExhausted&) {
      auto target = limit_;
      if (exact != limit_ && records_[exact].checkpoint &&
          (records_[exact].checkpoint->Id() != r.source ||
           !r.preserve_source) &&
          std::ranges::find(r.protected_checkpoints,
                            records_[exact].checkpoint->Id()) ==
              r.protected_checkpoints.end())
        target = exact;
      else
        target = Victim(r, false);
      if (target == limit_)
        return refuse(RetentionReason::kByteCapacity);
      Erase(target,
            target == exact ? RetentionReason::kExactReplacement
                            : RetentionReason::kByteCapacity,
            Priority(target, &r));
    } catch (const std::exception&) {
      return refuse(RetentionReason::kCaptureFailure);
    }
  }
}
std::size_t RetentionPolicy::RetainedPayloadBytes() const noexcept {
  return gufo_retention_payload_bytes(policy_.get());
}
void RetentionPolicy::SetDemotion(
    std::function<void(std::shared_ptr<const Checkpoint>)> demote) {
  demote_ = std::move(demote);
}
bool RetentionPolicy::IsUnusedFrontier(CheckpointId id) const {
  return gufo_retention_is_unused_frontier(
      policy_.get(), gufo_retention_find(policy_.get(), id.value));
}
void RetentionPolicy::Touch(CheckpointId id) {
  const auto i = Known(id);
  gufo_retention_touch(policy_.get(), i);
  GufoRetentionRecord record{};
  (void)gufo_retention_record(policy_.get(), i, &record);
  Emit(RetentionAction::kTouched, RetentionReason::kExplicit, id,
       record.boundary, static_cast<RetentionPurpose>(record.purpose),
       Priority(i), record.last_used);
}
void RetentionPolicy::Remove(CheckpointId id) {
  const auto i = Known(id);
  Erase(i, RetentionReason::kExplicit, Priority(i));
}
std::uint32_t RetentionPolicy::Rank(CheckpointId id) const {
  return Priority(Known(id));
}
}  // namespace gufo::cache
