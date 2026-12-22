#ifndef GUFO_CACHE_CHECKPOINT_EVENTS_HPP_
#define GUFO_CACHE_CHECKPOINT_EVENTS_HPP_

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "src/runtime/cache/checkpoint.hpp"
#include "src/runtime/cache/disk.hpp"

namespace gufo::cache {

// What external observers see of the checkpoints a cache retains (the
// experimental --cache-events listing and event stream): content ids,
// depths, tiers, sizes and partitions, never tokens or prompt text.
//
// A content id names a checkpoint by what it restores: its partition
// (compatibility digest), its tokens, its boundary, its input identity and
// its purpose, hashed with a secret key. The same content has the same id
// in RAM and on disk, and across restarts while the key persists, though
// internal CheckpointIds differ. The key keeps a client that can read the
// ids from testing whether a prompt it guesses is cached.
using ContentId = std::array<std::uint8_t, 16>;
using ContentKey = std::array<std::uint8_t, 32>;

enum class CheckpointTier : std::uint8_t { kRam, kDisk };
enum class CheckpointEventKind : std::uint8_t { kStored, kRemoved, kCleared };

[[nodiscard]] const char* TierName(CheckpointTier) noexcept;
[[nodiscard]] const char* PurposeName(CheckpointPurpose) noexcept;
[[nodiscard]] std::string HexId(std::span<const std::uint8_t>);

// A new random key.
[[nodiscard]] ContentKey RandomContentKey();
// The key kept in `path`, created there (owner-only) when missing or
// unreadable; a random key, unsaved, when it cannot be written.
[[nodiscard]] ContentKey LoadContentKey(const std::filesystem::path& path);

struct CheckpointEvent {
  std::uint64_t sequence{};
  CheckpointEventKind kind{CheckpointEventKind::kStored};
  ContentId id{};
  std::optional<ContentId> parent;
  // For kStored: the retained contents whose parent this one becomes, because
  // it was retained before and came back; null when there are none.
  std::shared_ptr<const std::vector<ContentId>> children;
  Rows depth{};
  CheckpointTier tier{CheckpointTier::kRam};
  std::uint64_t bytes{};
  CheckpointPurpose purpose{CheckpointPurpose::kPrompt};
  CompatibilityDigest partition{};
  // Static text, for removals and clears.
  const char* reason{""};
};

// One stored checkpoint, as a producer reports it. Spans are read during the
// call only.
struct CheckpointFacts {
  CompatibilityDigest partition{};
  std::span<const Token> tokens;
  std::span<const std::uint8_t> input;
  CheckpointPurpose purpose{CheckpointPurpose::kPrompt};
  std::uint64_t bytes{};
  // Unix seconds of the last store or restore; 0 for now.
  std::int64_t used_at{};
  // The input identity at every boundary of the request that captured the
  // checkpoint, when known: a parent then needs the identity at its own
  // boundary, so inputs that came later do not matter. Without it a parent
  // needs `input` or none.
  std::function<std::span<const std::uint8_t>(Rows)> input_at{};
};

// The listing and the bounded event ring. Producers (cache sources) append
// under one short lock and never wait for subscribers; subscribers copy
// events out and encode them on their own threads. The listing is the fold
// of every event up to its sequence, plus last-use stamps.
//
// A content's parent is the nearest ancestor retained when it was stored. The
// log remembers contents that recently left every tier, so one that comes
// back (an exact replacement, a RAM checkpoint demoted to disk) gets its
// children back. A shorter prefix first stored after its extensions does not
// become their parent: the log keeps no tokens to compare it with.
class CheckpointEventLog {
public:
  static constexpr std::size_t kRingEvents = 4096;
  static constexpr std::size_t kMaxSubscribers = 4;
  // Contents that left every tier and are remembered for their links: at
  // least this many, at most twice as many.
  static constexpr std::size_t kFormerContents = 256;
  explicit CheckpointEventLog(std::size_t ring_events = kRingEvents,
                              std::size_t max_subscribers = kMaxSubscribers);
  ~CheckpointEventLog();
  CheckpointEventLog(const CheckpointEventLog&) = delete;
  CheckpointEventLog& operator=(const CheckpointEventLog&) = delete;

  // The process's log, set by `gufo serve --cache-events` before models
  // load; null when off.
  [[nodiscard]] static std::shared_ptr<CheckpointEventLog> Active();
  static void SetActive(std::shared_ptr<CheckpointEventLog>);

  struct Entry {
    ContentId id{};
    std::optional<ContentId> parent;
    Rows depth{};
    CheckpointTier tier{CheckpointTier::kRam};
    std::uint64_t bytes{};
    CheckpointPurpose purpose{CheckpointPurpose::kPrompt};
    CompatibilityDigest partition{};
    std::int64_t last_used_at{};
  };
  struct Listing {
    std::uint64_t sequence{};
    std::vector<Entry> entries;
  };
  // One entry per content and tier, deepest first.
  [[nodiscard]] Listing List() const;

  struct Batch {
    // `after` is older than the ring keeps, or newer than the log: the
    // subscriber missed events and must list again from `sequence`.
    bool lagged{false};
    std::vector<CheckpointEvent> events;
    // The last sequence this batch covers.
    std::uint64_t sequence{};
  };
  [[nodiscard]] Batch Since(std::uint64_t after, std::size_t max_events) const;
  // Waits until an event past `after` exists, the log closes, or `timeout`.
  void Wait(std::uint64_t after, std::chrono::milliseconds timeout) const;
  [[nodiscard]] std::uint64_t Sequence() const;
  // Random per log, so a client that reconnects can tell a restart.
  [[nodiscard]] const std::string& Instance() const noexcept {
    return instance_;
  }
  // Wakes every waiter; Closed() stays true.
  void Close();
  [[nodiscard]] bool Closed() const;

  // A subscriber slot; at most max_subscribers exist at once.
  class Subscription {
  public:
    Subscription(Subscription&&) noexcept;
    Subscription& operator=(Subscription&&) = delete;
    Subscription(const Subscription&) = delete;
    ~Subscription();

  private:
    friend class CheckpointEventLog;
    explicit Subscription(const CheckpointEventLog*);
    const CheckpointEventLog* log_;
  };
  // None when max_subscribers or `limit` slots are taken.
  [[nodiscard]] std::optional<Subscription> Subscribe(
      std::size_t limit = kMaxSubscribers) const;

private:
  friend class CheckpointEventSource;
  struct ContentHash {
    std::size_t operator()(const ContentId&) const noexcept;
  };
  struct Tier {
    std::size_t holders{};
    std::uint64_t bytes{};
    std::int64_t last_used_at{};
  };
  struct Content {
    // The nearest known ancestor, retained or former; see Retained().
    std::optional<ContentId> link;
    Rows depth{};
    CompatibilityDigest partition{};
    ContentKey prefix{};
    ContentKey input{};
    bool has_input{};
    CheckpointPurpose purpose{CheckpointPurpose::kPrompt};
    std::array<Tier, 2> tiers{};
    [[nodiscard]] bool Held() const noexcept {
      return tiers[0].holders || tiers[1].holders;
    }
  };
  using Contents = std::unordered_map<ContentId, Content, ContentHash>;
  struct Handle {
    const void* source;
    CheckpointTier tier;
    std::uint64_t internal;
    auto operator<=>(const Handle&) const = default;
  };
  void Append(CheckpointEvent) noexcept;
  // The first retained content at or above `link`.
  [[nodiscard]] std::optional<ContentId> Retained(
      std::optional<ContentId> link) const;
  // Former contents by increasing depth, so ancestors come first.
  [[nodiscard]] std::vector<ContentId> FormerByDepth() const;
  // Links `id`, a content no tier holds yet, to its nearest ancestor: `link`
  // or a deeper one known from before it left. Returns the retained contents
  // whose nearest ancestor it becomes.
  [[nodiscard]] std::vector<ContentId> Adopt(const ContentId& id,
                                             std::optional<ContentId> link,
                                             bool known);
  // Records that `id` left every tier, and forgets the oldest former
  // contents past the bound.
  void Leave(const ContentId& id) noexcept;
  void Forget(std::size_t keep);
  const std::size_t ring_capacity_, max_subscribers_;
  const std::string instance_;
  mutable std::mutex mutex_;
  mutable std::condition_variable changed_;
  std::deque<CheckpointEvent> ring_;
  std::uint64_t sequence_{};
  bool closed_{};
  mutable std::size_t subscribers_{};
  // Retained contents and the former ones listed in former_, oldest first.
  Contents contents_;
  std::deque<ContentId> former_;
  std::map<Handle, ContentId> handles_;
  // Parent search: contents by partition and depth.
  std::map<CompatibilityDigest, std::multimap<Rows, ContentId>> depths_;
};

// One cache's producer side, with that cache's key. Every call is noexcept
// and cheap when nothing changes; Stored hashes the tokens once.
class CheckpointEventSource {
public:
  CheckpointEventSource(std::shared_ptr<CheckpointEventLog>, ContentKey);
  // Forgets this source's checkpoints and announces CacheCleared when it
  // had any.
  ~CheckpointEventSource();
  CheckpointEventSource(const CheckpointEventSource&) = delete;
  CheckpointEventSource& operator=(const CheckpointEventSource&) = delete;
  // Replaces the key; ignored once anything is stored.
  void SetKey(const ContentKey&) noexcept;
  // `internal` names the checkpoint within its tier, for Removed/Touched.
  void Stored(CheckpointTier, std::uint64_t internal,
              const CheckpointFacts&) noexcept;
  void Removed(CheckpointTier, std::uint64_t internal,
               const char* reason) noexcept;
  void Touched(CheckpointTier, std::uint64_t internal,
               std::int64_t used_at = 0) noexcept;
  // The content id `facts` would have, for tests.
  [[nodiscard]] ContentId IdOf(const CheckpointFacts&) const;

private:
  std::shared_ptr<CheckpointEventLog> log_;
  ContentKey key_;
  bool stored_{};
};

}  // namespace gufo::cache

#endif
