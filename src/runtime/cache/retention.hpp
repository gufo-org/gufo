#ifndef GUFO_CACHE_RETENTION_HPP_
#define GUFO_CACHE_RETENTION_HPP_

#include <array>
#include <functional>
#include <limits>
#include <optional>
#include <stop_token>
#include <vector>

#include "src/runtime/cache/adapter.hpp"
#include "src/runtime/cache/prefix_index.hpp"

namespace gufo::cache {
// Retention roles differ from execution provenance (prompt/grid/generated).
enum class RetentionPurpose : std::uint8_t {
  kRetry,
  kHistory,
  kContinuation,
  kBranchPoint
};
struct CaptureCandidate {
  Rows boundary{};
  CheckpointPurpose purpose{CheckpointPurpose::kPrompt};
  bool required{false};
  bool splits_pass{false};
};
struct CapturePlanRequest {
  Rows prompt{}, reused{}, stable{}, common{};
  bool grid{true}, learn{true};
  std::span<const Rows> already_retained;
  // Keeps this many eligible grid points, including retained ones: spread up
  // to the deepest from two on when `grid_reach` holds it, else the shallowest.
  std::size_t grid_limit{4};
  // Boundaries other prompts are expected to share, such as the end of a
  // leading system message, planned like learned points. Unlike `common`,
  // one may lie close to the prompt's end: a short question still diverges
  // there.
  std::span<const Rows> branch_points;
  // The deepest boundary whose checkpoint fits the RAM budget.
  Rows grid_reach{std::numeric_limits<Rows>::max()};
};
// One optional grid point per twelve private states the RAM budget holds,
// up to four. Speculative edit boundaries then cannot crowd out the
// conversations a small budget is meant to keep.
[[nodiscard]] std::size_t GridLimit(std::size_t ram_bytes,
                                    std::size_t private_bytes);
// Queries the adapter once. Required stable/prompt/reused boundaries remain
// exact. Optional grids reuse a preceding pass end within 128 tokens; other
// optional captures inside a pass go where the adapter places them
// (OptionalCaptureBoundary). Learned points and branch points coalesce with
// a planned capture within the existing 64-token slack.
[[nodiscard]] std::vector<CaptureCandidate> PlanCaptures(
    const Adapter&, const Slot&, const CapturePlanRequest&);

enum class RetentionAction : std::uint8_t {
  kAdmitted,
  kRefused,
  kRemoved,
  kTouched
};
enum class RetentionReason : std::uint8_t {
  kCaptured,
  kByteCapacity,
  kRecordCapacity,
  kExactReplacement,
  kEditedTail,
  kCaptureFailure,
  kCancelled,
  kInvalid,
  kExplicit,
  kShutdown
};
struct RetentionEvent {
  std::uint64_t sequence{};
  RetentionAction action{};
  RetentionReason reason{};
  CheckpointId checkpoint;
  Rows boundary{};
  RetentionPurpose purpose{};
  std::uint32_t rank{};
  std::uint64_t last_used{};
  std::size_t unique_bytes_freed{};
  std::size_t retained_records{};
  // Actual ledger totals, including shared storage, reservations, free backing,
  // other owners and metadata. A removal with external pins can free zero.
  std::size_t ledger_bytes{};
  std::size_t retained_payload_bytes{};
  // The admitted checkpoint, during Emit only; null for other actions.
  const Checkpoint* admitted{};
};
class RetentionEventSink {
public:
  RetentionEventSink() = default;
  virtual ~RetentionEventSink() = default;
  RetentionEventSink(const RetentionEventSink&) = delete;
  RetentionEventSink& operator=(const RetentionEventSink&) = delete;
  RetentionEventSink(RetentionEventSink&&) = delete;
  RetentionEventSink& operator=(RetentionEventSink&&) = delete;
  virtual void Emit(const RetentionEvent&) noexcept = 0;
};
struct RetentionRequest {
  std::span<const Token> tokens;
  Identity compatibility, input;
  RetentionPurpose purpose{RetentionPurpose::kContinuation};
  Rows stable{};
  CheckpointId source{};
  // Protects incomplete byte admission. Full-record publication can advance
  // a redundant source (or replace the sole record), matching today's cache.
  bool preserve_source{true};
  std::stop_token stop{};
  // Preflight with ExecutionHistory::NewPayloadBytes, or a conservative lower
  // bound on newly owned payload capacity. An impossible payload refuses
  // without evicting. Shared complete chunks contribute zero.
  std::size_t new_payload_bytes{};
  // Keep edit boundaries captured by this turn available until it commits.
  // This protects them from the turn's later captures, without changing ranks.
  std::span<const CheckpointId> protected_checkpoints{};
  // The turn restored or continued a cached prefix. Its admitted checkpoint
  // marks the conversation as reused (see RetentionPolicy byte pressure).
  bool reused{false};
  // Frontier actually reused by this turn, before its new prefill. This
  // distinguishes a short retry tail from a larger continuation/compaction.
  Rows reused_tokens{};
  // Captures from the same serving turn share this nonzero sequence.
  std::uint64_t turn{};
  // A request that opted out of disk must also stay off disk on demotion.
  bool persistable{true};
  // A speculative generated copy may replace only another unused frontier.
  bool optional_frontier{false};
  // A disk-only capture (over budget, or refused RAM after eviction): the
  // RAM records its tokens extend that have a disk copy are superseded by
  // it, so byte pressure reclaims those before any other conversation's
  // (see RetentionPolicy::Victim).
  bool supersedes_prefixes{false};
  // Byte pressure only: evict no record this refuses, because removing it
  // would not return the memory the caller needs. Null accepts every record.
  // Asked at most once per record and selection, under caller serialization.
  std::function<bool(const Checkpoint&)> returns_memory{};
};
// Caller serializes policy, index and history operations. Ledger and index
// outlive this object; sink, if present, does too. Callbacks/sinks cannot
// reenter. Policy owns resident retention; durable entries stay index-owned
// after RAM removal. Returned lookup/reader pins
// remain valid after removal and their ledger charges cannot be spent again
// prematurely.
//
// Record-capacity removal keeps the ported rank-then-LRU order. When no
// record is rank-eligible, an optional retry/history copy takes the least
// recently used conversation that it and its retained descendants have not
// used within one record-table turnover (the record limit in uses). Byte
// pressure removes, in order: unused generated copies; retry copies; cheap
// checkpoints, whose private state exceeds eight times the rows they restore,
// once a sixteenth of the RAM budget was admitted after their conversation's
// last use (a newer one keeps its recency, except against a deep
// conversation a turn continued from cache, which outlives it); conversations
// not reused within one RAM-budget turnover, least recently used first; then
// reused ones. A conversation's recency includes its retained descendants. An
// unreused conversation gives up covered near-duplicates, then its leaf,
// then its shallowest history boundary, which other prompts may share. A
// reused conversation gives up covered records, then leaves. In both, a
// fork that two continuations extended directly outlives those leaves.
class RetentionPolicy {
public:
  static constexpr std::size_t kDefaultRecordLimit = 128;
  static constexpr std::size_t kRecordLimit = 512;
  using Capture = std::function<std::shared_ptr<const Checkpoint>()>;
  RetentionPolicy(ResourceLedger&, PrefixIndex&, RetentionEventSink* = nullptr,
                  std::size_t record_limit = kDefaultRecordLimit);
  ~RetentionPolicy();
  RetentionPolicy(const RetentionPolicy&) = delete;
  RetentionPolicy& operator=(const RetentionPolicy&) = delete;
  RetentionPolicy(RetentionPolicy&&) = delete;
  RetentionPolicy& operator=(RetentionPolicy&&) = delete;
  [[nodiscard]] std::size_t RecordLimit() const noexcept { return limit_; }
  // Capture uses ledger reservations BEFORE allocating/copying and completes
  // every transfer before return. ResourceExhausted permits rank-eligible
  // eviction and a retry; factory must be safe to retry at this SAME execution
  // boundary. Other exceptions (including ordinary bad_alloc) refuse retention.
  // No overwrite/next prefill pass occurs during this synchronous call. There
  // is no per-checkpoint payload charge.
  [[nodiscard]] bool Admit(const RetentionRequest&, const Capture&);
  // Reclaim one eligible record for a caller that captures outside its index
  // lock. The caller retries the same frozen frontier before publication.
  [[nodiscard]] bool Reclaim(const RetentionRequest&);
  // Called under caller serialization, before pressure removes a RAM-only
  // record. The callback may pin one bounded demotion; it must not reenter.
  void SetDemotion(std::function<void(std::shared_ptr<const Checkpoint>)>);
  [[nodiscard]] bool IsUnusedFrontier(CheckpointId) const;
  void Touch(CheckpointId);
  void Remove(CheckpointId);
  [[nodiscard]] std::uint32_t Rank(CheckpointId) const;
  [[nodiscard]] std::size_t Size() const { return size_; }
  [[nodiscard]] std::size_t RetainedPayloadBytes() const noexcept;

private:
  struct Record {
    std::shared_ptr<const Checkpoint> checkpoint;
    IndexEntryId entry;
    RetentionPurpose purpose{};
    Rows stable{};
    std::uint64_t last_used{};
    // admitted_bytes_ at the last reuse of this record's conversation, valid
    // when `reused` is set, and after its admission or last use. Two plain
    // words keep the record table's metadata charge unchanged.
    std::uint64_t reused_bytes{}, used_bytes{};
    // Two continuations once extended this record directly.
    std::uint64_t forked : 1 {false};
    std::uint64_t persistable : 1 {true};
    std::uint64_t frontier_used : 1 {false};
    std::uint64_t reused : 1 {false};
    // Admitted by a turn that reused a cached prefix. Unlike `reused`, a
    // restore of this record by another request (Touch) does not set it.
    std::uint64_t turn_reused : 1 {false};
    std::uint64_t turn : 59 {};
    [[nodiscard]] std::optional<std::uint64_t> ReusedAt() const {
      return reused ? std::optional(reused_bytes) : std::nullopt;
    }
    void SetReusedAt(std::uint64_t bytes) {
      reused = true;
      reused_bytes = bytes;
    }
  };
  bool Below(std::size_t row, std::size_t col) const noexcept {
    return (below_[row * below_words_ + (col >> 6)] &
            (std::uint64_t{1} << (col & 63))) != 0;
  }
  bool BelowAny(std::size_t row) const noexcept {
    const std::size_t base = row * below_words_;
    for (std::size_t w = 0; w < below_words_; ++w)
      if (below_[base + w] != 0)
        return true;
    return false;
  }
  void BelowSet(std::size_t row, std::size_t col) noexcept {
    below_[row * below_words_ + (col >> 6)] |= std::uint64_t{1} << (col & 63);
  }
  void BelowReset(std::size_t row, std::size_t col) noexcept {
    below_[row * below_words_ + (col >> 6)] &=
        ~(std::uint64_t{1} << (col & 63));
  }
  void BelowClearRow(std::size_t row) noexcept {
    const std::size_t base = row * below_words_;
    for (std::size_t w = 0; w < below_words_; ++w)
      below_[base + w] = 0;
  }
  std::size_t Find(CheckpointId) const;
  bool Branch(std::size_t) const;
  bool ConversationStem(std::size_t) const;
  std::uint32_t Priority(std::size_t, const RetentionRequest* = nullptr) const;
  bool Related(std::size_t, std::size_t) const;
  void Relate(std::size_t);
  std::array<std::uint64_t, 6> PressureOrder(std::size_t,
                                             const RetentionRequest&,
                                             std::uint32_t priority) const;
  std::size_t UniqueBytes(std::size_t) const;
  std::size_t UniquePayloadBytes(std::size_t) const noexcept;
  bool Persisting(std::size_t) const;
  std::size_t Victim(const RetentionRequest&, bool records) const;
  void Erase(std::size_t, RetentionReason, std::uint32_t rank);
  void Emit(RetentionAction, RetentionReason, CheckpointId, Rows,
            RetentionPurpose, std::uint32_t, std::uint64_t,
            std::size_t freed = 0,
            const Checkpoint* admitted = nullptr) noexcept;
  ResourceLedger& ledger_;
  PrefixIndex& index_;
  RetentionEventSink* sink_;
  std::function<void(std::shared_ptr<const Checkpoint>)> demote_;
  ResourceCharge metadata_;
  std::vector<Record> records_;
  std::size_t below_words_{};
  std::vector<std::uint64_t> below_;
  std::size_t limit_, size_{};
  std::uint64_t clock_{}, sequence_{};
  // Unique payload bytes admitted so far; measures budget turnover.
  std::uint64_t admitted_bytes_{};
  // Payload capacities are immutable. Only record membership changes this
  // total; access recency and borrowed-row preservation do not.
  mutable std::optional<std::size_t> retained_payload_bytes_;
};
}  // namespace gufo::cache
#endif
