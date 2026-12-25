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

#include "src/runtime/constraint/json_constraint_limits.hpp"

namespace gufo::sampling {

class JsonConstraint;

// A compiled schema and the work it took: a request is charged the same
// whether or not the grammar was cached.
struct CompiledJsonSchema {
  std::shared_ptr<const JsonConstraint> grammar;
  std::uint64_t work{0};
};

// Protect schemas used twice within one cache-sized window. Preserve key
// order among one-offs so that rotating through 17 tools does not evict
// the tool needed next on every request.
template<typename Key>
class JsonSchemaGrammarCache {
  using Grammar = CompiledJsonSchema;
  static constexpr std::size_t kCapacity = 16;
  struct Entry {
    Grammar grammar;
    std::uint64_t last;
    bool reused;
  };

public:
  std::optional<Grammar> Lookup(const Key& key) {
    {
      const std::shared_lock lock(mutex_);
      const auto item = entries_.find(key);
      if (item == entries_.end())
        return std::nullopt;
      if (Counted(item->second))
        return item->second.grammar;
    }
    // The entry can disappear while switching to the write lock.
    const std::lock_guard lock(mutex_);
    const auto found = entries_.find(key);
    return found == entries_.end() ? std::nullopt
                                   : std::optional(Hit(found->second));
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
    work_ += slot->second.grammar.work;
    // Large grammars leave before the cache is full: their work bounds the
    // memory it holds.
    while (entries_.size() > 1 &&
           (entries_.size() > kCapacity || work_ > detail::kMaxCachedWork)) {
      // Of more than kCapacity entries one is always eligible: only 15 older
      // ones can have been touched in the last 16 recorded accesses.
      auto victim =
          std::find_if(entries_.begin(), entries_.end(), [&](const auto& item) {
            const auto& entry = item.second;
            return entry.last != clock_ &&
                   (!entry.reused || clock_ - entry.last >= kCapacity);
          });
      if (victim == entries_.end())
        victim = std::min_element(entries_.begin(), entries_.end(),
                                  [](const auto& a, const auto& b) {
                                    return a.second.last < b.second.last;
                                  });
      work_ -= victim->second.grammar.work;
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
  std::uint64_t clock_{}, last_insert_{}, work_{};
  // A low-sorting schema may be evicted before its second lookup. Remember
  // only fingerprints of recent misses. A collision can affect eviction
  // priority, but lookup always compares the full schema and options.
  using Miss = decltype(Fingerprint(std::declval<const Key&>()));
  std::array<std::optional<Miss>, kCapacity> misses_{};
};

}  // namespace gufo::sampling
#endif
