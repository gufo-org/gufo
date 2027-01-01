#ifndef GUFO_SERVING_TEXT_COMPONENT_CACHE_SUPPORT_HPP_
#define GUFO_SERVING_TEXT_COMPONENT_CACHE_SUPPORT_HPP_

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/ext/host_budget.hpp"
#include "src/platform/os/pages.hpp"
#include "src/runtime/cache/checkpoint_events.hpp"
#include "src/runtime/cache/component_resources.hpp"
#include "src/runtime/cache/disk_catalog.hpp"
#include "src/runtime/cache/prefix_index.hpp"
#include "src/runtime/cache/retention.hpp"
#include "src/runtime/logging/logging.hpp"
#include "src/runtime/mem/account.hpp"
#include "src/runtime/mem/ledger.hpp"
#include "src/serving/text/component_text_cache.hpp"
#include "src/serving/text/selection_partitions.hpp"

namespace gufo::server::component_cache_detail {

using Clock = std::chrono::steady_clock;

inline long long MillisecondsSince(Clock::time_point start) {
  return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() -
                                                               start)
      .count();
}

inline std::size_t SaturatingAdd(std::size_t a, std::size_t b) {
  return a + std::min(b, std::numeric_limits<std::size_t>::max() - a);
}

class SettledSignal final : public cache::CompletionSignal {
public:
  bool Ready() const noexcept override { return true; }
  cache::TransferResult Wait() noexcept override {
    return cache::TransferResult::kSucceeded;
  }
};

inline cache::InputIdentity Inputs(std::size_t count,
                                   const TextPromptContext* context) {
  std::vector<cache::InputPrefix> prefixes;
  if (context)
    for (const auto& p : context->cache_prefixes)
      prefixes.push_back({p.token_count, p.identity});
  return cache::InputIdentity(
      count, context ? context->cache_identity : cache::Identity{},
      std::move(prefixes));
}

inline cache::Identity At(const cache::InputIdentity& input,
                          std::size_t boundary) {
  const auto bytes = input.At(boundary);
  return {bytes.begin(), bytes.end()};
}

// Shared prefix query policy across Acquire, AwaitedWrites, WarmDisk,
// ReserveState, and ReclaimState so all sites agree on live-frontier reuse.
// Only zero `stable` when neither RAM nor disk checkpoints can ever exist
// (!can_persist_checkpoints); read-only queries keep `stable` gating for
// non-live checkpoints while `allow_live_without_fallback` preserves exact
// live frontiers for both capturing and read-only callers.
inline cache::PrefixQuery MakePrefixQuery(
    const cache::Identity& compatibility,
    std::span<const ContinuationToken> prompt,
    const cache::InputIdentity& input, std::size_t stable, bool reuse,
    bool can_persist_checkpoints) {
  if (!can_persist_checkpoints)
    stable = 0;
  return {compatibility,
          prompt,
          input,
          stable,
          reuse,
          /*allow_live_without_fallback=*/reuse};
}

// How long a restore of `bytes` stops the thread that runs it: RAM restores
// copy ~55 GB/s, disk restores read ~13 GB/s from the page cache (Flash-Next
// and Qwen 27B, November 2026).
inline std::chrono::microseconds RestoreEstimate(std::size_t bytes, bool disk) {
  return std::chrono::microseconds(bytes / (disk ? 13'000 : 55'000));
}

inline std::size_t PayloadBytes(const cache::DiskManifest& manifest) {
  std::size_t bytes = 0;
  for (const auto& component : manifest.components) {
    for (const auto& chunk : component.chunks)
      bytes += chunk.bytes;
    if (component.tail)
      bytes += component.tail->bytes;
    if (component.private_state)
      bytes += component.private_state->bytes;
  }
  return bytes;
}

// Disk eviction for admission or for the metadata allowance decides which
// conversations survive a restart; name every retired entry so retention
// losses can be traced.
inline bool LogDiskEviction(const cache::DiskEviction& eviction,
                            std::string_view reason) {
  if (!eviction)
    return false;
  const auto& manifest = eviction.description->Manifest();
  Logger::Info(
      "cache",
      "schema=component-cache-v1 event=disk_entry_evicted reason=" +
          std::string(reason) +
          " tokens=" + std::to_string(eviction.description->TokenCount()) +
          " checkpoint_id=" + std::to_string(manifest.checkpoint.value) +
          " purpose=" +
          std::to_string(static_cast<unsigned>(manifest.purpose)) +
          " superseded=" + std::to_string(eviction.superseded) +
          " reused=" + std::to_string(eviction.reused) +
          " payload_bytes=" + std::to_string(PayloadBytes(manifest)));
  return true;
}

class FrontierHeadroomRefused final : public std::runtime_error {
public:
  FrontierHeadroomRefused() : std::runtime_error("frontier capture headroom") {}
};

// Where the disk-only capture stopped for lack of room, with the bytes that
// step asked for (zero when it asked for none). what() is the logged site.
class DurableCaptureRefused final : public cache::ResourceExhausted {
public:
  DurableCaptureRefused(const char* site, std::size_t requested) noexcept
      : site_(site), requested_(requested) {}
  [[nodiscard]] const char* what() const noexcept override { return site_; }
  [[nodiscard]] std::size_t Requested() const noexcept { return requested_; }

private:
  const char* site_;
  std::size_t requested_;
};

// A capture the cache refused for lack of room, as `capture_refused` logged
// it. what() is the reason; Site() names where the capture stopped.
class CaptureRefused final : public cache::ResourceExhausted {
public:
  CaptureRefused(const char* reason, const char* site) noexcept
      : reason_(reason), site_(site) {}
  [[nodiscard]] const char* what() const noexcept override { return reason_; }
  [[nodiscard]] const char* Site() const noexcept { return site_; }

private:
  const char* reason_;
  const char* site_;
};

// The reason and site of a refused frontier capture, appended to its event.
inline std::string FrontierRefusal(const std::exception& error) {
  auto text = std::string("reason=") + error.what();
  if (const auto* refused = dynamic_cast<const CaptureRefused*>(&error))
    text += std::string(" site=") + refused->Site();
  return text;
}

// RAM a checkpoint holds at any depth: each private state, plus at most a
// window and the partial chunk before it for each window component.
inline std::size_t FixedCheckpointBytes(
    std::span<const cache::ComponentDescriptor> components) {
  std::size_t bytes = 0;
  for (const auto& d : components)
    if (d.kind == cache::ComponentKind::kPrivateState)
      bytes += d.state_bytes;
    else if (d.kind == cache::ComponentKind::kWindowRows)
      bytes += (d.window_rows + d.rows_per_chunk - 1) * d.row_bytes;
  return bytes;
}

// The most tokens a checkpoint can hold within `budget`. An upper bound: it
// ignores the metadata the ledger already charges and other conversations.
inline std::size_t CoveredTokens(
    std::span<const cache::ComponentDescriptor> components,
    std::size_t budget) {
  const auto fixed = FixedCheckpointBytes(components);
  std::size_t per_token = 0;
  for (const auto& d : components)
    if (d.kind == cache::ComponentKind::kAppendRows)
      per_token += d.row_bytes;
  if (budget <= fixed)
    return 0;
  return per_token ? (budget - fixed) / per_token
                   : std::numeric_limits<std::size_t>::max();
}

// A checkpoint larger than the RAM budget is captured for disk only, so an
// explicit budget that cannot hold one of the whole context stops holding
// a long conversation's checkpoints in RAM past `covered_tokens`. Rows grow
// with the conversation; private states and windows are a fixed charge.
// `covered_tokens` is an upper bound: it ignores the metadata the ledger
// already charges and assumes one conversation, whatever `--sessions` is.
inline void WarnBudgetBelowContext(
    std::span<const cache::ComponentDescriptor> components, std::size_t budget,
    std::size_t context) {
  const auto fixed = FixedCheckpointBytes(components);
  std::size_t per_token = 0;
  for (const auto& d : components)
    if (d.kind == cache::ComponentKind::kAppendRows)
      per_token += d.row_bytes;
  if (!per_token || !context)
    return;
  const auto covered = CoveredTokens(components, budget);
  if (covered >= context)
    return;
  Logger::Warn(
      "cache",
      "schema=component-cache-v1 event=ram_budget_below_context "
      "option=--cache-ram-bytes budget_bytes=" +
          std::to_string(budget) +
          " covered_tokens=" + std::to_string(covered) +
          " context_tokens=" + std::to_string(context) +
          " bytes_per_token=" + std::to_string(per_token) +
          " needed_bytes=" + std::to_string(fixed + context * per_token));
}

// Whether evicting `checkpoint` can give sessions a page back
// (ComponentCacheResources::returns_page).
inline bool ReturnsPage(const cache::Checkpoint& checkpoint,
                        const std::function<bool(const void*)>& returns_page) {
  const auto returned = [&](const cache::Payload& payload) {
    // Rows not copied out of their slot yet hold backing for the copy.
    if (payload.BorrowedFrom())
      return true;
    const auto owner = payload.Owner();
    return owner && returns_page(owner.get());
  };
  return std::ranges::any_of(checkpoint.Components(), [&](const auto& c) {
    return (c.private_state && returned(*c.private_state)) ||
           (c.tail && returned(*c.tail)) ||
           std::ranges::any_of(c.chunks, [&](const auto& chunk) {
             return returned(chunk.Storage());
           });
  });
}

// Idle sessions' accounts, each with the tokens whose pages it keeps.
using SessionTails =
    std::vector<std::pair<std::shared_ptr<mem::StateAccount>, std::size_t>>;

// Tokens past its live frontier whose pages an idle session keeps; null when
// it keeps every page. A starved pool needs them all. While the cache's pages
// are lent, the rows sessions map ahead stay (the models' 8192): each turn
// would only map them again.
inline std::optional<std::size_t> IdleSpareTokens(
    const cache::ComponentCacheResources& resources) {
  if (resources.state_starved && resources.state_starved())
    return 0;
  if (resources.lent_backing_bytes && resources.lent_backing_bytes())
    return 8192;
  return std::nullopt;
}

// Returns the pages past those tokens to the state page pool, or to the cache
// when it lent them.
inline void TrimTails(const SessionTails& tails) {
  const auto start = Clock::now();
  std::size_t bytes = 0, sessions = 0;
  for (const auto& [account, tokens] : tails) {
    if (account->mapped_bytes() <= account->BytesFor(tokens))
      continue;
    const auto released = account->TrimTo(tokens);
    bytes += released;
    sessions += released != 0;
  }
  if (bytes)
    Logger::Info("memory",
                 "event=session_tails_released bytes=" + std::to_string(bytes) +
                     " sessions=" + std::to_string(sessions) + " ms=" +
                     std::to_string(std::chrono::duration<double, std::milli>(
                                        Clock::now() - start)
                                        .count()));
}

// Backing bytes that captures hold, without the blocks that are reserved
// because their pages are surrendered, lent or retired. The ledger and the
// counters are read one after the other, so a unit that moves between them
// meanwhile can count too little or too much for that one read: a waiting
// capture then gives up early or polls once more.
inline std::size_t StagedBytes(
    const cache::ResourceLedger& ledger,
    const cache::ComponentCacheResources* resources = nullptr) {
  const auto snapshot = ledger.Snapshot();
  std::size_t held = 0;
  for (const auto category : {cache::ResourceCategory::kBackingAssigned,
                              cache::ResourceCategory::kBackingMaterialized,
                              cache::ResourceCategory::kPrivateState,
                              cache::ResourceCategory::kPrivateTail})
    held += snapshot.bytes[static_cast<std::size_t>(category)];
  std::size_t non_staged = 0;
  if (resources) {
    if (resources->surrendered_backing_bytes)
      non_staged =
          SaturatingAdd(non_staged, resources->surrendered_backing_bytes());
    if (resources->lent_backing_bytes)
      non_staged = SaturatingAdd(non_staged, resources->lent_backing_bytes());
  }
  return held > non_staged ? held - non_staged : 0;
}

// Whether the backing may hold a capture a conversation needs. can_capture
// leaves out backing given back to the host, so that an optional frontier never
// takes it back. A needed capture may, so that backing counts here. True can be
// optimistic: the pool still decides every allocation.
inline bool NeededCaptureMayFit(
    const cache::ComponentCacheResources& resources,
    const cache::ResourceLedger& ledger,
    std::span<const cache::PayloadRequest> payloads) {
  if (!resources.can_capture || resources.can_capture(payloads))
    return true;
  const auto bytes = [](const std::function<std::size_t()>& field) {
    return field ? field() : std::size_t{0};
  };
  const auto surrendered = bytes(resources.surrendered_backing_bytes);
  if (!surrendered)
    return false;
  std::size_t needed = 0;
  for (const auto& payload : payloads)
    needed = SaturatingAdd(needed, payload.bytes);
  const auto capacity = bytes(resources.backing_capacity_bytes);
  const auto committed = bytes(resources.committed_backing_bytes);
  const auto free = ledger.Snapshot().bytes[static_cast<std::size_t>(
      cache::ResourceCategory::kBackingFree)];
  return needed <=
         SaturatingAdd(SaturatingAdd(surrendered, free),
                       capacity > committed ? capacity - committed : 0);
}

inline void LogStagingExhausted(std::size_t tokens, std::size_t staged,
                                std::size_t held, std::size_t backing,
                                Clock::time_point wait_start,
                                bool generated_frontier, bool ram_enabled,
                                std::size_t ancestor_tokens) noexcept {
  try {
    Logger::Info(
        "cache",
        "schema=component-cache-v1 event=staging_exhausted tokens=" +
            std::to_string(tokens) + " staged_bytes=" + std::to_string(staged) +
            " held_bytes=" + std::to_string(held) +
            " backing_bytes=" + std::to_string(backing) +
            " waited_ms=" + std::to_string(MillisecondsSince(wait_start)) +
            " frontier=" + (generated_frontier ? "1" : "0") +
            " ram=" + (ram_enabled ? "1" : "0") +
            " ancestor_tokens=" + std::to_string(ancestor_tokens));
  } catch (...) {
  }
}

// Keeps published chunks on disk for the captures that inherit them: pins on
// published checkpoints, and the coverage of a still-queued capture they
// inherit from. Under the serving mutex.
struct ChunkCoverage {
  std::vector<cache::DiskReadPin> pins;
  std::shared_ptr<ChunkCoverage> pending;
  std::vector<cache::PersistenceDependency> provides;
};

struct DurableCapture {
  cache::ResourceCharge metadata;
  std::shared_ptr<const void> branch;
  std::shared_ptr<ChunkCoverage> inherits, coverage;
  std::vector<cache::PersistenceDependency> dependencies;
  bool discarding{};
  cache::DiskManifest manifest;
  std::vector<cache::PersistenceSource> sources;
  std::uint64_t queued{};
};

class ComponentSnapshot final : public ContinuationSnapshot {
public:
  std::shared_ptr<const cache::Checkpoint> checkpoint;
  std::shared_ptr<DurableCapture> durable;
  std::size_t bytes{};
  std::size_t PayloadBytes() const noexcept override { return bytes; }
};

inline cache::RetentionPurpose Purpose(SnapshotPurpose purpose) {
  switch (purpose) {
    case SnapshotPurpose::kRetry:
      return cache::RetentionPurpose::kRetry;
    case SnapshotPurpose::kHistory:
      return cache::RetentionPurpose::kHistory;
    case SnapshotPurpose::kBranchPoint:
      return cache::RetentionPurpose::kBranchPoint;
    case SnapshotPurpose::kContinuation:
      return cache::RetentionPurpose::kContinuation;
  }
  throw std::logic_error("unknown retention purpose");
}

inline void Check(cache::Completion completion) {
  if (completion.Wait() != cache::TransferResult::kSucceeded)
    throw std::runtime_error("component cache transfer failed");
}

// A published checkpoint that is still resident restores from RAM, so its
// candidate carries no disk description; its availability still marks every
// component durable.
inline bool Published(const cache::PrefixCandidate& candidate) {
  if (candidate.durable)
    return true;
  return candidate.availability &&
         !candidate.availability->components.empty() &&
         std::ranges::all_of(candidate.availability->components,
                             &cache::ComponentAvailability::durable);
}

// Only prompt checkpoints space later disk writes on the same prefix.
inline bool Spaced(cache::CheckpointPurpose purpose) {
  return purpose == cache::CheckpointPurpose::kPrompt;
}

inline bool SpacedCheckpoint(const cache::PrefixCandidate& candidate) {
  if (candidate.checkpoint && !Spaced(candidate.checkpoint->Purpose()))
    return false;
  if (candidate.durable && !Spaced(candidate.durable->Manifest().purpose))
    return false;
  return true;
}

inline bool SameOwner(const std::shared_ptr<const void>& a,
                      const std::shared_ptr<const void>& b) {
  return !a.owner_before(b) && !b.owner_before(a);
}

class TransferBatch {
public:
  explicit TransferBatch(std::size_t capacity) : capacity_(capacity) {
    if (!capacity || capacity > jobs_.size())
      throw std::invalid_argument("invalid cache transfer batch size");
  }
  template<class Acquire, class Submit>
  void Add(Acquire acquire, Submit submit) {
    if (size_ == capacity_)
      Finish();
    auto stream = acquire();
    if (!stream && size_) {
      Finish();
      stream = acquire();
    }
    if (!stream)
      throw std::runtime_error("component cache transfer pool exhausted");
    auto completion = submit(*stream);
    jobs_[size_++].emplace(Job{std::move(stream), std::move(completion)});
  }
  void Finish() {
    for (std::size_t i = 0; i < size_; ++i) {
      Check(std::move(jobs_[i]->completion));
      jobs_[i].reset();
    }
    size_ = 0;
  }

private:
  struct Job {
    std::unique_ptr<cache::Stream> stream;
    cache::Completion completion;
  };
  std::array<std::optional<Job>, 16> jobs_;
  std::size_t capacity_, size_{};
};

// No default case, so -Wswitch names a reason added without a string.
inline const char* RemovalReason(cache::RetentionReason reason) noexcept {
  switch (reason) {
    case cache::RetentionReason::kByteCapacity:
      return "byte_capacity";
    case cache::RetentionReason::kRecordCapacity:
      return "record_capacity";
    case cache::RetentionReason::kExactReplacement:
      return "replaced";
    case cache::RetentionReason::kEditedTail:
      return "edited_tail";
    case cache::RetentionReason::kInvalid:
      return "invalid";
    case cache::RetentionReason::kShutdown:
      return "shutdown";
    case cache::RetentionReason::kExplicit:
      return "explicit";
    // Reasons of admissions and refusals, which remove nothing.
    case cache::RetentionReason::kCaptured:
      return "captured";
    case cache::RetentionReason::kCaptureFailure:
      return "capture_failure";
    case cache::RetentionReason::kCancelled:
      return "cancelled";
  }
  return "unknown";
}

inline const char* RemovalReason(cache::DiskRemoval reason) noexcept {
  switch (reason) {
    case cache::DiskRemoval::kExpired:
      return "expired";
    case cache::DiskRemoval::kInvalid:
      return "invalid";
    case cache::DiskRemoval::kReplaced:
      return "replaced";
    case cache::DiskRemoval::kEvicted:
      return "evicted";
  }
  return "unknown";
}

inline std::uint64_t PayloadBytes(const cache::Checkpoint& checkpoint) {
  std::uint64_t bytes = 0;
  for (const auto& component : checkpoint.Components()) {
    for (const auto& chunk : component.chunks)
      bytes += chunk.Storage().Bytes();
    if (component.tail)
      bytes += component.tail->Bytes();
    if (component.private_state)
      bytes += component.private_state->Bytes();
  }
  return bytes;
}

// A checkpoint that was not queued for writing to disk.
inline void LogPersistenceSkipped(const char* reason, std::size_t tokens,
                                  const char* source,
                                  cache::CheckpointId id = {},
                                  cache::CheckpointId pending = {}) noexcept {
  try {
    auto line = std::string(
                    "schema=component-cache-v1 event=persistence_skipped "
                    "reason=") +
                reason + " tokens=" + std::to_string(tokens) +
                " source=" + source;
    if (id.value)
      line += " checkpoint_id=" + std::to_string(id.value);
    if (pending.value)
      line += " pending_checkpoint_id=" + std::to_string(pending.value);
    Logger::Info("cache", line);
  } catch (...) {
  }
}

inline const char* PersistenceError(const std::exception& error) noexcept {
  return dynamic_cast<const std::bad_alloc*>(&error) ? "allocation" : "error";
}

// Reports both tiers' checkpoints to the --cache-events log
// (cache::CheckpointEventLog::Active). `model` and `digest` are the cache's
// stock identity and digest, read once checkpoints exist.
class CheckpointReporter final : public cache::DiskCatalogObserver {
public:
  CheckpointReporter(std::shared_ptr<cache::CheckpointEventLog> log,
                     const cache::Identity& model,
                     const cache::CompatibilityDigest& digest)
      : model_(model),
        digest_(digest),
        source_(std::move(log), cache::RandomContentKey()) {}
  void SetKey(const cache::ContentKey& key) { source_.SetKey(key); }
  void Describe(cache::CheckpointId id, const cache::InputIdentity& input) {
    const std::lock_guard lock(inputs_mutex_);
    if (inputs_.size() == kDescribed)
      inputs_.pop_front();
    inputs_.emplace_back(id.value,
                         std::make_shared<const cache::InputIdentity>(input));
  }
  void Emit(const cache::RetentionEvent& e) noexcept {
    const auto ram = cache::CheckpointTier::kRam;
    switch (e.action) {
      case cache::RetentionAction::kAdmitted:
        if (e.admitted)
          if (const auto partition = SelectionPartitions::DigestOf(
                  model_, digest_, e.admitted->Compatibility()))
            source_.Stored(
                ram, e.admitted->Id().value,
                {*partition, e.admitted->Tokens(), e.admitted->Input(),
                 e.admitted->Purpose(), PayloadBytes(*e.admitted), 0,
                 InputAt(e.admitted->Id())});
        break;
      case cache::RetentionAction::kRemoved:
        source_.Removed(ram, e.checkpoint.value, RemovalReason(e.reason));
        break;
      case cache::RetentionAction::kTouched:
        source_.Touched(ram, e.checkpoint.value);
        break;
      case cache::RetentionAction::kRefused:
        break;
    }
  }
  void Tracked(const cache::DiskDescription& description,
               std::span<const cache::Token> tokens,
               std::int64_t used_at) noexcept override {
    const auto& manifest = description.Manifest();
    source_.Stored(
        cache::CheckpointTier::kDisk, manifest.checkpoint.value,
        {manifest.compatibility, tokens, manifest.input, manifest.purpose,
         PayloadBytes(manifest), used_at, InputAt(manifest.checkpoint)});
  }
  void Removed(const cache::DiskDescription& description,
               cache::DiskRemoval reason) noexcept override {
    source_.Removed(cache::CheckpointTier::kDisk,
                    description.Manifest().checkpoint.value,
                    RemovalReason(reason));
  }
  void Touched(cache::CheckpointId id, std::int64_t used_at) noexcept override {
    source_.Touched(cache::CheckpointTier::kDisk, id.value, used_at);
  }

private:
  // The identities Describe() told for checkpoint `id`; empty when none.
  [[nodiscard]] std::function<std::span<const std::uint8_t>(cache::Rows)>
  InputAt(cache::CheckpointId id) noexcept {
    const std::lock_guard lock(inputs_mutex_);
    const auto it = std::ranges::find(
        inputs_, id.value, [](const auto& entry) { return entry.first; });
    if (it == inputs_.end())
      return {};
    try {
      return [input = it->second](cache::Rows count) {
        // Generated tokens keep the prompt's identity.
        return input->At(std::min(count, input->TokenCount()));
      };
    } catch (const std::bad_alloc&) {
      return {};
    }
  }
  const cache::Identity& model_;
  const cache::CompatibilityDigest& digest_;
  cache::CheckpointEventSource source_;
  // Checkpoints and manifests keep only the identity at their own boundary,
  // so the latest captures with inputs are remembered here until they are
  // stored. Captures run outside the cache's lock.
  static constexpr std::size_t kDescribed = 64;
  std::mutex inputs_mutex_;
  std::deque<
      std::pair<std::uint64_t, std::shared_ptr<const cache::InputIdentity>>>
      inputs_;
};

// Logs retention and, with --cache-events, reports checkpoints. One pointer
// beside the vtable: the cache's own charged size barely changes when off.
class Events final : public cache::RetentionEventSink {
public:
  static constexpr const char* kKeyFile = "cache-events.key";
  Events(const cache::Identity& model,
         const cache::CompatibilityDigest& digest) {
    if (auto log = cache::CheckpointEventLog::Active())
      reporter_ =
          std::make_unique<CheckpointReporter>(std::move(log), model, digest);
  }
  // Keys content ids with the disk cache's persistent key, so they survive a
  // restart, and reports the disk tier's checkpoints from now on.
  void Observe(cache::DiskCatalog& catalog,
               const std::filesystem::path& directory) {
    if (!reporter_)
      return;
    reporter_->SetKey(cache::LoadContentKey(directory / kKeyFile));
    catalog.SetObserver(reporter_.get());
  }
  // Tells the input identities along checkpoint `id`, captured just now, so
  // its parent can be found before an input it added. Best effort.
  void Describe(cache::CheckpointId id,
                const cache::InputIdentity& input) noexcept {
    if (!reporter_ || input.Complete().empty())
      return;
    try {
      reporter_->Describe(id, input);
    } catch (...) {
    }
  }
  void Emit(const cache::RetentionEvent& e) noexcept override {
    try {
      Logger::Info(
          "cache",
          "schema=component-cache-v1 event=retention action=" +
              std::to_string(static_cast<unsigned>(e.action)) +
              " reason=" + std::to_string(static_cast<unsigned>(e.reason)) +
              " tokens=" + std::to_string(e.boundary) +
              " purpose=" + std::to_string(static_cast<unsigned>(e.purpose)) +
              " rank=" + std::to_string(e.rank) +
              " unique_bytes_freed=" + std::to_string(e.unique_bytes_freed) +
              " ledger_bytes=" + std::to_string(e.ledger_bytes));
    } catch (...) {
    }
    if (reporter_)
      reporter_->Emit(e);
  }

private:
  std::unique_ptr<CheckpointReporter> reporter_;
};

// The terms behind a claimed host ceiling (the last ceiling sample), with the
// sample's own ceiling when the claim differs: a runner clamped or raised it,
// or a later call sampled again (docs/internal/cache.md).
inline std::string CeilingTermsText(std::optional<std::size_t> claimed) {
  const auto sample = ext::LastSnapshotCeilingSample();
  if (!claimed || !sample)
    return {};
  std::string text = " " + ext::DescribeHostCeilingTerms(*sample);
  if (const auto own = ext::SnapshotCeilingBytes(*sample); own != *claimed)
    text += " sample_ceiling_bytes=" + std::to_string(own);
  return text;
}

// The backing a refused capture had and what stopped it growing: a refusal
// far below the budget is the host's reserve, not the budget (#1898). The
// committed bytes include those given back under host pressure, and the
// payload capacity sits below the budget by the metadata share.
inline std::string BackingFields(
    const cache::ComponentCacheResources& resources) {
  if (!resources.committed_backing_bytes)
    return {};
  const char* limit =
      resources.backing_limit ? resources.backing_limit() : nullptr;
  const auto bytes = [](const std::function<std::size_t()>& field) {
    return std::to_string(field ? field() : 0);
  };
  return " backing_committed_bytes=" +
         std::to_string(resources.committed_backing_bytes()) +
         " backing_surrendered_bytes=" +
         bytes(resources.surrendered_backing_bytes) +
         " backing_lent_bytes=" + bytes(resources.lent_backing_bytes) +
         " backing_capacity_bytes=" + bytes(resources.backing_capacity_bytes) +
         " backing_limited=" + (limit ? limit : "none");
}

inline std::string HostReserveMessage(std::size_t sessions,
                                      std::size_t requested,
                                      std::size_t available) {
  constexpr std::size_t kMiB = std::size_t{1} << 20;
  return std::to_string(sessions) +
         (sessions == 1 ? " session leaves " : " sessions leave ") +
         std::to_string(available / kMiB) +
         " MiB for the RAM cache above the " +
         std::to_string(mem::HostReserveBytes() / kMiB) + " MiB host reserve" +
         (requested
              ? " (" + std::to_string(requested / kMiB) + " MiB requested)"
              : std::string()) +
         ". Use fewer --sessions, a smaller --context, a smaller "
         "--cache-ram-reserve-bytes, or --cache-ram-bytes off to serve "
         "without RAM checkpoints";
}

inline std::string BorrowFields(std::size_t borrowable,
                                const mem::UsableBorrow& usable) {
  return " borrowable_bytes=" + std::to_string(borrowable) +
         " usable_borrow_bytes=" + std::to_string(usable.bytes) +
         " host_free_floor_bytes=" +
         std::to_string(usable.host_free_floor_bytes);
}

// Adds the cache's lender grant and removes it if construction unwinds before
// the cache takes ownership of it.
class LenderGrantGuard {
public:
  ~LenderGrantGuard() {
    if (owned_ && bytes_)
      mem::StateLedger::Process().RemoveLenderGrant(bytes_);
  }
  void Add(std::size_t grant) {
    bytes_ = grant;
    if (grant) {
      mem::StateLedger::Process().AddLenderGrant(grant);
      owned_ = true;
    }
  }
  void Disarm() noexcept { owned_ = false; }

private:
  std::size_t bytes_{};
  bool owned_{};
};

[[noreturn]] inline void RefuseRamAdmission(std::size_t sessions,
                                            std::size_t requested,
                                            std::size_t available,
                                            const mem::UsableBorrow& usable) {
  Logger::Warn("cache",
               "schema=component-cache-v1 event=ram_cache_refused sessions=" +
                   std::to_string(sessions) + " usable_borrow_bytes=" +
                   std::to_string(usable.bytes) + " host_free_floor_bytes=" +
                   std::to_string(usable.host_free_floor_bytes) + " " +
                   ext::DescribeHostMemory(ext::SampleHostMemory()));
  throw std::runtime_error(HostReserveMessage(sessions, requested, available));
}

// A positive budget whose backing committed less than its prepared reserve at
// load still serves; captures grow it once host memory frees. Name why it came
// up short, leaving only refusals freed memory cannot cure.
inline void LogDeferredBacking(const cache::ComponentCacheResources& resources,
                               std::size_t budget, std::size_t borrowable,
                               const mem::UsableBorrow& usable) {
  if (!budget || !resources.committed_backing_bytes)
    return;
  const auto capacity = resources.backing_capacity_bytes
                            ? resources.backing_capacity_bytes()
                            : budget;
  const auto prepared = std::min(cache::kPreparedBackingBytes, capacity);
  const auto committed = resources.committed_backing_bytes();
  if (committed >= prepared)
    return;
  const char* reason = resources.backing_load_limit
                           ? resources.backing_load_limit()
                       : resources.backing_limit ? resources.backing_limit()
                                                 : nullptr;
  Logger::Warn(
      "cache",
      "schema=component-cache-v1 event=backing_deferred budget_bytes=" +
          std::to_string(budget) +
          " committed_bytes=" + std::to_string(committed) + " prepared_bytes=" +
          std::to_string(prepared) + BorrowFields(borrowable, usable) +
          " reason=" + (reason ? reason : "none") + " " +
          ext::DescribeHostMemory(ext::SampleHostMemory()) +
          ", the cache grows once the host frees memory; use "
          "--cache-ram-bytes off to disable it");
}

inline void LogHostPressureRelease(std::uint64_t shortfall, std::size_t want,
                                   std::size_t trimmed, std::size_t released,
                                   std::size_t evicted, Clock::time_point start,
                                   const ext::HostMemorySample& sample) {
  Logger::Warn(
      "cache",
      "schema=component-cache-v1 event=host_pressure_release "
      "shortfall_bytes=" +
          std::to_string(shortfall) + " wanted_bytes=" + std::to_string(want) +
          " trimmed_bytes=" + std::to_string(trimmed) +
          " released_bytes=" + std::to_string(released) +
          " evicted=" + std::to_string(evicted) + " ms=" +
          std::to_string(
              std::chrono::duration<double, std::milli>(Clock::now() - start)
                  .count()) +
          " " + ext::DescribeHostMemory(sample));
}

inline void LogStateReclaimed(std::size_t bytes, std::size_t tail_bytes,
                              std::size_t frontier_bytes, std::size_t frontiers,
                              std::size_t deferred, std::size_t dropped_writes,
                              double reassign_ms, double unmap_ms,
                              std::size_t chargeable_bytes, bool enough,
                              Clock::time_point start) {
  // Dropping a frontier with its disk write loses that checkpoint.
  (dropped_writes != 0 ? Logger::Warn : Logger::Info)(
      "memory", "event=state_reclaimed needed_bytes=" + std::to_string(bytes) +
                    " tail_bytes=" + std::to_string(tail_bytes) +
                    " frontier_bytes=" + std::to_string(frontier_bytes) +
                    " frontiers=" + std::to_string(frontiers) +
                    " deferred_writes=" + std::to_string(deferred) +
                    " dropped_writes=" + std::to_string(dropped_writes) +
                    " reassign_ms=" + std::to_string(reassign_ms) +
                    " unmap_ms=" + std::to_string(unmap_ms) +
                    " chargeable_bytes=" + std::to_string(chargeable_bytes) +
                    " enough=" + (enough ? "true" : "false") + " ms=" +
                    std::to_string(std::chrono::duration<double, std::milli>(
                                       Clock::now() - start)
                                       .count()));
}

// Called once the expert cache was filled up to `grant` bytes. After a failed
// fill the model still serves, reading its misses as they come, but not without
// the GPU, which a fill can cost on Windows. Losing it before the first
// allocation leaves an empty cache and no failure, so this always asks.
inline void CheckExpertFit(const TextModelRunner& runner, std::uint64_t grant,
                           bool fitted) {
  if (!fitted)
    Logger::Warn(
        "cache",
        "schema=component-cache-v1 event=expert_cache_fit_failed grant_bytes=" +
            std::to_string(grant));
  if (runner.DeviceUsable())
    return;
  const std::string_view more =
      platform::DevicePagesUseHostMemory()
          ? ""
          : ", or raise Variable Graphics Memory in AMD Software";
  throw std::runtime_error(
      "the GPU was lost while the expert cache was filled (granted " +
      std::to_string(grant) + " bytes): use a smaller --expert-cache-bytes" +
      std::string(more));
}

inline void LogRestoreFailure(std::size_t tokens,
                              std::exception_ptr error) noexcept {
  try {
    std::string reason = "unknown";
    try {
      std::rethrow_exception(error);
    } catch (const std::exception& e) {
      reason = e.what();
    } catch (...) {
    }
    Logger::Info("cache",
                 "schema=component-cache-v1 event=restore_failed tokens=" +
                     std::to_string(tokens) + " reason=" + reason);
  } catch (...) {
  }
}

inline void LogAcquireResult(
    bool live, bool disk_hit, std::size_t cached, std::size_t restored,
    std::size_t remapped, std::size_t prompt_size,
    const std::optional<cache::CostEstimate>& estimate) {
  Logger::Info("cache", "schema=component-cache-v1 event=acquire reuse=" +
                            std::string(live       ? "live"
                                        : disk_hit ? "disk"
                                        : cached   ? "ram"
                                                   : "none") +
                            " selected_tokens=" + std::to_string(cached) +
                            " restored_bytes=" + std::to_string(restored) +
                            " remapped_bytes=" + std::to_string(remapped));
  if (estimate)
    Logger::Info("cache",
                 "schema=component-cache-v1 event=cost_estimate from=" +
                     std::to_string(cached) +
                     " to=" + std::to_string(prompt_size) + " prefill_ms=" +
                     std::to_string(
                         1000 * estimate->PrefillSeconds(cached, prompt_size)) +
                     " restore_ms=" +
                     std::to_string(
                         1000 * estimate->RestoreSeconds(restored, disk_hit)));
}

}  // namespace gufo::server::component_cache_detail

#endif  // GUFO_SERVING_TEXT_COMPONENT_CACHE_SUPPORT_HPP_
