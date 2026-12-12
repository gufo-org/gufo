#ifndef GUFO_CORE_JSON_SCHEMA_GRAMMAR_CACHE_HPP_
#define GUFO_CORE_JSON_SCHEMA_GRAMMAR_CACHE_HPP_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <tuple>
#include <utility>

namespace gufo::sampling {

class JsonConstraint;

// Protect schemas used twice within one cache-sized window. Preserve key
// order among one-offs so that rotating through 17 tools does not evict
// the tool needed next on every request.
template<typename Key>
class JsonSchemaGrammarCache {
  using Grammar = std::shared_ptr<const JsonConstraint>;
  static constexpr std::size_t kCapacity = 16;
  struct Entry {
    Grammar grammar;
    std::uint64_t last;
    bool reused;
  };

public:
  Grammar Lookup(const Key& key) {
    {
      const std::shared_lock lock(mutex_);
      const auto item = entries_.find(key);
      if (item == entries_.end())
        return nullptr;
      if (Counted(item->second))
        return item->second.grammar;
    }
    // The entry can disappear while switching to the write lock.
    const std::lock_guard lock(mutex_);
    const auto found = entries_.find(key);
    return found == entries_.end() ? nullptr : Hit(found->second);
  }

  Grammar Insert(Key&& key, Grammar grammar) {
    // Compilation and hashing happen outside the lock. A concurrent insert
    // of the same key must not evict an unrelated entry.
    auto fingerprint = Fingerprint(key);
    const std::lock_guard lock(mutex_);
    const auto [slot, inserted] = entries_.try_emplace(
        std::move(key), std::move(grammar), clock_ + 1, false);
    if (!inserted)
      return Hit(slot->second);
    slot->second.reused =
        std::find(misses_.begin(), misses_.end(), fingerprint) != misses_.end();
    misses_[clock_++ % kCapacity] = std::move(fingerprint);
    last_insert_ = clock_;
    if (entries_.size() > kCapacity) {
      // Only 15 older entries can have been touched in the last 16
      // recorded accesses, so there is always an eligible victim.
      const auto victim =
          std::find_if(entries_.begin(), entries_.end(), [&](const auto& item) {
            const auto& entry = item.second;
            return entry.last != clock_ &&
                   (!entry.reused || clock_ - entry.last >= kCapacity);
          });
      entries_.erase(victim);
    }
    return slot->second.grammar;
  }

private:
  // Keep the options distinct without retaining another copy of a schema.
  static auto Fingerprint(const Key& key) {
    return std::apply(
        [](const std::string& schema, const auto&... options) {
          return std::tuple{std::hash<std::string>{}(schema), options...};
        },
        key);
  }

  // Once a schema has proved reusable since the last insertion, repeated
  // hits need only the read lock. A stable working set stops updating the
  // eviction history altogether.
  bool Counted(const Entry& entry) const {
    return entry.reused && entry.last >= last_insert_;
  }

  Grammar Hit(Entry& entry) {
    if (Counted(entry))
      return entry.grammar;
    misses_[clock_ % kCapacity].reset();
    entry.reused = ++clock_ - entry.last <= kCapacity;
    entry.last = clock_;
    return entry.grammar;
  }

  std::shared_mutex mutex_;
  std::map<Key, Entry> entries_;
  std::uint64_t clock_{}, last_insert_{};
  // A low-sorting schema may be evicted before its second lookup. Remember
  // only fingerprints of recent misses. A collision can affect eviction
  // priority, but lookup always compares the full schema and options.
  using Miss = decltype(Fingerprint(std::declval<const Key&>()));
  std::array<std::optional<Miss>, kCapacity> misses_{};
};

}  // namespace gufo::sampling
#endif
