#include "src/runtime/cache/disk_catalog.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <functional>
#include <limits>
#include <map>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "src/runtime/cache/token_trie.hpp"

namespace gufo::cache {
namespace {
// Per-node state of a catalog trie: the tracked records whose tokens end at
// the node, and the depth-first interval Rank numbers it with.
struct TrieRecords {
  std::size_t count{};
  std::uint64_t enter{}, exit{};
  [[nodiscard]] bool empty() const { return !count; }
};
using Trie = TokenTrie<TrieRecords>;
using TrieNode = Trie::Node;
// One token trie per compatibility digest. Node bytes and tree headers are
// counted in `bytes`, where the trie charges and releases them.
struct CatalogTries {
  struct Tree {
    ResourceCharge metadata;
    std::unique_ptr<TrieNode> root;
  };
  using Trees = std::map<CompatibilityDigest, Tree>;
  static constexpr std::size_t kTreeBytes = sizeof(Trees::value_type) + 64;
  ResourceLedger* ledger;
  Trees trees;
  std::size_t bytes{};
  explicit CatalogTries(ResourceLedger& resources) : ledger(&resources) {}
  CatalogTries(CatalogTries&& other) noexcept
      : ledger(other.ledger),
        trees(std::move(other.trees)),
        bytes(std::exchange(other.bytes, 0)) {
    other.trees.clear();
  }
  CatalogTries& operator=(CatalogTries&& other) noexcept {
    Clear();
    ledger = other.ledger;
    trees = std::move(other.trees);
    other.trees.clear();
    bytes = std::exchange(other.bytes, 0);
    return *this;
  }
  CatalogTries(const CatalogTries&) = delete;
  CatalogTries& operator=(const CatalogTries&) = delete;
  ~CatalogTries() { Clear(); }
  void Clear() noexcept {
    for (auto& [digest, tree] : trees) {
      (void)digest;
      Trie::Clear(*tree.root);
    }
    trees.clear();
    bytes = 0;
  }
  // Counts one more record ending at the returned node.
  TrieNode* Place(const CompatibilityDigest& digest,
                  std::span<const Token> tokens) {
    auto tree = trees.find(digest);
    if (tree == trees.end()) {
      auto admission = ledger->Reserve(ResourceCategory::kMetadata, kTreeBytes);
      auto root = Trie::MakeNode(*ledger, {}, nullptr);
      const auto root_bytes = root->bytes;
      auto charge = admission.Convert();
      tree =
          trees.emplace(digest, Tree{std::move(charge), std::move(root)}).first;
      bytes += kTreeBytes + root_bytes;
    }
    TrieNode* node{};
    try {
      node = Trie::Place(*ledger, *tree->second.root, tokens, &bytes);
    } catch (...) {
      DropIfEmpty(tree);
      throw;
    }
    ++node->records.count;
    return node;
  }
  // Drops one record ending at `node`, and what no record needs any more.
  void Release(const CompatibilityDigest& digest, TrieNode* node) noexcept {
    --node->records.count;
    Trie::Prune(*ledger, node, &bytes);
    DropIfEmpty(trees.find(digest));
  }
  void DropIfEmpty(Trees::iterator tree) noexcept {
    if (tree == trees.end() || !tree->second.root->children.empty() ||
        !tree->second.root->records.empty())
      return;
    bytes -= kTreeBytes + tree->second.root->bytes;
    // The root frees before the tree's charge.
    auto node = trees.extract(tree);
    node.mapped().root.reset();
  }
  // What Place(digest, tokens) would add to `bytes`, changing nothing.
  std::size_t Preview(const CompatibilityDigest& digest,
                      std::span<const Token> tokens) const {
    const auto tree = trees.find(digest);
    if (tree == trees.end())
      return kTreeBytes + Trie::NodeBytes(0) +
             (tokens.empty() ? 0 : Trie::NodeBytes(tokens.size()));
    return Trie::Preview(*tree->second.root, tokens);
  }
  // Numbers every node of every tree depth first, with one clock, so a node
  // is an ancestor of another exactly when its interval contains the
  // other's, and nodes of different digests never are. No allocation.
  void Number() {
    std::uint64_t clock{};
    for (auto& [digest, tree] : trees) {
      (void)digest;
      auto* node = tree.root.get();
      node->records.enter = ++clock;
      bool descend = true;
      while (true) {
        if (descend && !node->children.empty()) {
          node = node->children.begin()->second.get();
          node->records.enter = ++clock;
          continue;
        }
        node->records.exit = clock;
        if (node == tree.root.get())
          break;
        auto* parent = node->parent;
        const auto next = parent->children.upper_bound(node->edge.front());
        if (next != parent->children.end()) {
          node = next->second.get();
          node->records.enter = ++clock;
          descend = true;
        } else {
          node = parent;
          descend = false;
        }
      }
    }
  }
  // Initialized edge storage, walked without allocating.
  std::size_t TokenBytes() const {
    std::size_t tokens{};
    for (const auto& [digest, tree] : trees) {
      (void)digest;
      const TrieNode* node = tree.root.get();
      bool descend = true;
      while (true) {
        if (descend && !node->children.empty()) {
          node = node->children.begin()->second.get();
          tokens += node->edge.size();
          continue;
        }
        if (node == tree.root.get())
          break;
        const auto* parent = node->parent;
        const auto next = parent->children.upper_bound(node->edge.front());
        if (next != parent->children.end()) {
          node = next->second.get();
          tokens += node->edge.size();
          descend = true;
        } else {
          node = parent;
          descend = false;
        }
      }
    }
    return tokens * sizeof(Token);
  }
};
// Valid after CatalogTries::Number.
bool Ancestor(const TrieNode& a, const TrieNode& b) {
  return a.records.enter <= b.records.enter && b.records.exit <= a.records.exit;
}
// The child of `record` on the path to its descendant `peer`: the one whose
// interval contains it. Children are in key order, which is numbering order.
const TrieNode& ChildToward(const TrieNode& record, const TrieNode& peer) {
  for (const auto& [token, child] : record.children) {
    (void)token;
    if (child->records.enter > peer.records.enter)
      break;
    if (peer.records.enter <= child->records.exit)
      return *child;
  }
  throw std::logic_error("disk catalog peer is not a descendant");
}
// A recovered entry's place in the tries before its catalog record exists.
// The entry's checkpoint, token count and digest let Track refuse tokens
// recovered from another store whose epoch happens to match.
struct PendingTokens {
  ResourceCharge metadata;
  TrieNode* node{};
  CompatibilityDigest digest{};
  std::uint64_t checkpoint{};
  std::size_t tokens{};
};
using Pending = std::map<std::uint64_t, PendingTokens>;
constexpr std::size_t kPendingBytes = sizeof(Pending::value_type) + 64;
template<class Visit>
void Dependencies(const DiskManifest& manifest, Visit visit) {
  for (const auto& component : manifest.components) {
    for (const auto& payload : component.chunks)
      visit(false, payload.file, payload.bytes);
    for (const auto& payload : {component.tail, component.private_state})
      if (payload)
        visit(true, payload->file, payload->bytes);
  }
}
// The store's availability record is private; this bounds its charge.
constexpr std::size_t kAvailabilityBytes = 128;
// RAM the store holds per durable entry: the decoded manifest PlanMetadata
// charges, its pin and availability, and one description. A kSeparate
// store's manifests have no tokens; theirs are counted in the tries.
std::size_t StoreBytes(const DiskManifest& manifest) {
  std::size_t bytes = manifest.input.size() +
                      manifest.tokens.size() * sizeof(Token) +
                      manifest.components.size() * sizeof(DiskComponent) +
                      sizeof(ResourceCharge) + kAvailabilityBytes +
                      sizeof(DiskDescription) + 64;
  for (const auto& component : manifest.components)
    bytes += component.chunks.size() * sizeof(DiskPayload);
  return bytes;
}
}  // namespace
std::size_t DiskMetadataAllowance(std::size_t ram_budget) {
  if (!ram_budget)
    return SIZE_MAX;
  return std::max(ram_budget / 32, std::size_t{16} << 20);
}
struct DiskCatalog::Impl {
  using Key = std::pair<bool, DiskFileId>;
  // Rank asks the reverse index whether one payload is still referenced by
  // any record, once per payload of every record. The index is looked up by
  // exact key only and never iterated, so a hash map answers those lookups
  // without the ordered tree's key comparisons.
  struct KeyHash {
    [[nodiscard]] std::size_t operator()(const Key& key) const noexcept {
      // The flag keeps a private payload and a chunk with the same id in
      // different buckets; equality still compares it, so this only spreads
      // the two namespaces apart in the table.
      return DiskFileHash(key.second) ^ (key.first ? 0x9e3779b97f4a7c15ULL : 0);
    }
  };
  struct Record {
    ResourceCharge metadata;
    std::shared_ptr<const DiskDescription> description;
    std::uint64_t used{};
    std::optional<std::uint64_t> reused_at;
    bool invalid{};
    bool use_dirty{};
    // Prepaid with the catalog record so eviction can reclaim under a full
    // ledger without admitting a temporary candidate table.
    std::array<std::uint64_t, 5> eviction_order{};
    // Valid peers on this record's branch: its prefixes, its descendants and
    // checkpoints of the same tokens. EvictOne counts them before ranking.
    std::size_t branch{};
    // Admission tick; startup discovery uses the persisted last use.
    std::uint64_t published{};
    // MetadataBytes share: store terms and this record's admission.
    std::size_t footprint{};
    // Payload bytes of the files this record references alone. Maintained
    // by the bucket reference transitions in AddDependency and
    // RemoveDependency; equal to UniqueBytes(manifest) for every record.
    std::uint64_t unique_bytes{};
    // Where the checkpoint's tokens end in its digest's trie, and how many.
    TrieNode* node{};
    std::uint64_t tokens{};
    // reused_at came from the restore this publication continued (LendReuse),
    // not from reading this checkpoint.
    bool lent{};
    // Wall-clock seconds of the last store or restore, for RetireUnusedFor.
    std::int64_t used_at{};
  };
  struct Bucket {
    // One charge for the bucket and its array: BucketBytes(capacity). It
    // follows the array's capacity, so the array grows only after its charge
    // does and the charge shrinks only after the array frees.
    ResourceCharge metadata;
    // The referencing checkpoints, sorted. A flat array instead of a tree:
    // the bucket is probed and changed once per reference during recovery,
    // publication and every retirement, and a node per reference made each
    // of those an allocation and a cache miss.
    std::vector<std::uint64_t> checkpoints;
    // Payload bytes of the file, recorded with the first reference. The
    // store's shared-geometry rule pins every reference's declared bytes
    // across manifests, and recovery compares a declared size against the
    // file, so the first value is true for every later sole owner.
    std::uint64_t bytes{};
  };
  ResourceLedger* ledger;
  DiskStore* store;
  PrefixIndex* index;
  ResourceCharge metadata;
  std::unordered_map<Key, Bucket, KeyHash> reverse;
  // Declared before the records, which release their trie nodes.
  CatalogTries tries;
  // Recovered tokens awaiting their records while the catalog loads.
  Pending pending;
  std::map<std::uint64_t, Record> records;
  std::map<std::pair<std::uint64_t, std::uint64_t>, std::uint64_t> lru;
  std::uint64_t clock{}, admitted_bytes{}, turnover_bytes;
  DiskWallClock wall_clock;
  // Records count their fixed terms; a bucket counts its charge,
  // BucketBytes(capacity), wherever AddDependency, RemoveDependency, Grow
  // and Shrink change it, and the tries count their own.
  std::size_t metadata_bytes{}, metadata_allowance;
  bool loading{true};
  DiskCatalogObserver* observer{};
  // Reports a valid record's removal; an invalid one was reported when it
  // became invalid.
  void Report(const Record& record, DiskRemoval why) const noexcept {
    if (observer && !record.invalid)
      observer->Removed(*record.description, why);
  }
  static constexpr std::size_t kRecordBytes =
      sizeof(decltype(records)::value_type) +
      sizeof(decltype(lru)::value_type) + 128;
  static constexpr std::size_t kBucketBytes =
      sizeof(decltype(reverse)::value_type) + 64;
  // One slot of a bucket's array. The bucket's own charge holds every slot,
  // so a reference costs no allocation or charge of its own (#1578).
  static constexpr std::size_t kReferenceBytes = sizeof(std::uint64_t);
  static_assert(
      std::is_same_v<decltype(Bucket::checkpoints)::value_type, std::uint64_t>);
  static constexpr std::size_t BucketBytes(std::size_t capacity) {
    return kBucketBytes + capacity * kReferenceBytes;
  }
  // The capacity a full array of `capacity` slots grows to.
  static constexpr std::size_t Grown(std::size_t capacity) {
    return capacity ? capacity * 2 : 1;
  }
  Impl(ResourceLedger& resources, DiskStore& disk, PrefixIndex& prefixes,
       ResourceReservation reservation, std::uint64_t turnover,
       std::size_t allowance, DiskWallClock wall)
      : ledger(&resources),
        store(&disk),
        index(&prefixes),
        metadata(reservation.Convert()),
        tries(resources),
        turnover_bytes(turnover),
        wall_clock(std::move(wall)),
        metadata_allowance(allowance) {}
  ~Impl() {
    FlushUses();
    while (!records.empty())
      Erase(records.begin());
    ReleasePending();
  }
  // Recovered tokens no record took: entries recovery rejected.
  void ReleasePending() noexcept {
    while (!pending.empty()) {
      auto node = pending.extract(pending.begin());
      tries.Release(node.mapped().digest, node.mapped().node);
    }
  }
  std::size_t Metadata() const { return metadata_bytes + tries.bytes; }
  std::size_t FlushUses() noexcept {
    try {
      store->WaitForReclamation();
    } catch (...) {
      // Advisory use history must not fail serving or teardown if startup
      // orphan reclamation failed.
    }
    std::size_t skipped{};
    for (auto& [id, record] : records) {
      if (!record.use_dirty)
        continue;
      try {
        if (record.description->TryRecordUse(DiskUseHistory{
                record.used, admitted_bytes, record.reused_at, record.used_at}))
          record.use_dirty = false;
        else
          ++skipped;
      } catch (...) {
        // Advisory use history must not fail serving or teardown when a
        // path allocation or host I/O setup fails before the store's write.
        ++skipped;
      }
    }
    return skipped;
  }
  std::int64_t Now() const {
    const auto now =
        wall_clock ? wall_clock() : std::chrono::system_clock::now();
    return std::chrono::duration_cast<std::chrono::seconds>(
               now.time_since_epoch())
        .count();
  }
  std::uint64_t Tick() {
    if (clock == UINT64_MAX)
      throw std::overflow_error("disk LRU clock exhausted");
    return ++clock;
  }
  // A new reference moves the file's unique bytes with the bucket's
  // ownership: alone, the referencing record gains them; joining a sole
  // owner takes them from it. The score feeds the eviction order, which
  // otherwise re-derives UniqueBytes for every record on every ranking.
  void AddDependency(Key key, std::uint64_t id, std::uint64_t payload_bytes) {
    auto bucket = reverse.find(key);
    if (bucket == reverse.end()) {
      // A new bucket is admitted with the slot of its first reference.
      auto admission =
          ledger->Reserve(ResourceCategory::kMetadata, BucketBytes(1));
      bucket = reverse.emplace(key, Bucket{}).first;
      try {
        bucket->second.checkpoints.reserve(1);
        bucket->second.metadata = admission.Convert();
      } catch (...) {
        reverse.erase(bucket);
        throw;
      }
      assert(bucket->second.checkpoints.capacity() == 1);
      metadata_bytes += BucketBytes(1);
    }
    auto& references = bucket->second.checkpoints;
    const auto position = std::ranges::lower_bound(references, id);
    if (position != references.end() && *position == id)
      return;
    // Admission stays per reference: a reference that finds its bucket full
    // grows it, and a failure leaves the references before it admitted for
    // the caller's Erase to release. Within the capacity the insertion
    // neither allocates nor throws.
    const auto at = position - references.begin();
    if (references.size() == references.capacity())
      Grow(bucket->second);
    references.insert(references.begin() + at, id);
    auto& sole = bucket->second;
    if (sole.checkpoints.size() == 1) {
      sole.bytes = payload_bytes;
      records.at(id).unique_bytes += payload_bytes;
    } else if (sole.checkpoints.size() == 2) {
      const auto first = sole.checkpoints.front();
      const auto other = first == id ? sole.checkpoints.back() : first;
      records.at(other).unique_bytes -= sole.bytes;
    }
  }
  void RemoveDependency(Key key, std::uint64_t id) {
    auto bucket = reverse.find(key);
    if (bucket == reverse.end())
      return;
    auto& references = bucket->second.checkpoints;
    if (auto it = std::ranges::lower_bound(references, id);
        it != references.end() && *it == id) {
      const auto was = references.size();
      references.erase(it);
      if (was == 1)
        records.at(id).unique_bytes -= bucket->second.bytes;
      else if (was == 2)
        records.at(references.front()).unique_bytes += bucket->second.bytes;
    }
    if (references.empty()) {
      metadata_bytes -= BucketBytes(references.capacity());
      // The extracted bucket frees its array before the charge releases.
      auto charge = std::move(bucket->second.metadata);
      auto node = reverse.extract(bucket);
    } else {
      Shrink(bucket->second);
    }
  }
  // Admits a full bucket's doubled array, then allocates it. A failed
  // allocation returns the charge to the array the bucket keeps.
  void Grow(Bucket& bucket) {
    auto& references = bucket.checkpoints;
    const auto capacity = references.capacity();
    const auto grown = Grown(capacity);
    bucket.metadata.Resize(BucketBytes(grown));
    try {
      references.reserve(grown);
    } catch (...) {
      bucket.metadata.Resize(BucketBytes(capacity));
      throw;
    }
    assert(references.capacity() == grown);
    metadata_bytes += (grown - capacity) * kReferenceBytes;
  }
  // Moves the references of a bucket that fills less than half its array
  // into one of their own size, then releases the slots it freed. Removal
  // must not fail: a bucket whose smaller array cannot be allocated keeps
  // its array and its charge.
  void Shrink(Bucket& bucket) {
    auto& references = bucket.checkpoints;
    const auto capacity = references.capacity();
    if (references.size() * 2 >= capacity)
      return;
    try {
      std::vector<std::uint64_t> fitted;
      fitted.reserve(references.size());
      fitted.assign(references.begin(), references.end());
      references.swap(fitted);
    } catch (...) {
      return;
    }
    bucket.metadata.Resize(BucketBytes(references.capacity()));
    metadata_bytes -= (capacity - references.capacity()) * kReferenceBytes;
  }
  // `a`'s tokens are a strict prefix of `b`'s in the same digest, and they
  // share their input or their lineage. A record's tokens end exactly at its
  // node, so the prefix is the node's ancestry; separate digests are
  // separate trees, whose numbering never nests. Valid after Number.
  static bool Below(const Record& a, const Record& b) {
    if (a.tokens >= b.tokens || !Ancestor(*a.node, *b.node))
      return false;
    const auto& x = a.description->Manifest();
    const auto& y = b.description->Manifest();
    return x.input == y.input || x.lineage == y.lineage;
  }
  // Full recomputation of a manifest's sole-owner bytes. Ranking reads the
  // cached Record::unique_bytes; RecordsForTesting asserts the two agree.
  std::uint64_t UniqueBytes(const DiskManifest& manifest) const {
    std::uint64_t bytes = 0;
    const auto add = [&](bool priv, const DiskPayload& payload) {
      const auto found = reverse.find({priv, payload.file});
      if (found != reverse.end() && found->second.checkpoints.size() == 1)
        bytes += payload.bytes;
    };
    for (const auto& component : manifest.components) {
      for (const auto& chunk : component.chunks)
        add(false, chunk);
      for (const auto& payload : {component.tail, component.private_state})
        if (payload)
          add(true, *payload);
    }
    return bytes;
  }
  // A publication extending a restored checkpoint continues the conversation
  // that restore resumed (#1599): a disk restore starts a new execution, so
  // its frontier is never read before the conversation's next turn, while
  // the restore point is. Without this, the conversation's newest checkpoint
  // ranks as an unreused conversation and leaves before the covered restore
  // point, and the next turn falls back to it. The record takes the reuse of
  // its nearest tracked prefix, which expires when that restore's does. A
  // record published before the restore takes nothing: Touch does not reach
  // descendants, so a client that resumed at a prefix keeps no leaf it did
  // not match. A prefix another conversation continues lends nothing: its
  // restore may have resumed any branch, and a shared system prompt would
  // otherwise lend every one-shot request the reuse of resumed
  // conversations. Generated frontiers leaving the record's path are turns
  // the client dropped, not other conversations.
  void LendReuse(Record& record) const {
    const auto& manifest = record.description->Manifest();
    for (const auto* node = record.node->parent; node; node = node->parent) {
      if (node->records.empty())
        continue;
      for (const auto& [id, other] : records) {
        (void)id;
        if (&other == &record || other.invalid ||
            other.description->Manifest().purpose ==
                CheckpointPurpose::kGenerated)
          continue;
        if (other.node == node)
          continue;
        // Walk up from the other record. Reaching the record's node first
        // means it extends the record; reaching the prefix, or a node
        // between the two, below its own node means it left the record's
        // path there. Never reaching the prefix means it is not below it.
        const auto on_path = [&](const TrieNode* at) {
          for (const auto* path = record.node->parent; path != node;
               path = path->parent)
            if (path == at)
              return true;
          return false;
        };
        for (const auto* up = other.node; up; up = up->parent) {
          if (up == record.node)
            break;
          if (up == node || on_path(up)) {
            if (up != other.node)
              return;
            break;
          }
        }
      }
      for (const auto& [id, peer] : records) {
        (void)id;
        if (peer.node != node || peer.invalid || !peer.reused_at)
          continue;
        const auto& prefix = peer.description->Manifest();
        if ((prefix.input == manifest.input ||
             prefix.lineage == manifest.lineage) &&
            (!record.reused_at || *record.reused_at < *peer.reused_at)) {
          record.reused_at = peer.reused_at;
          record.lent = true;
        }
      }
      return;
    }
  }
  // What the other records say about one record's place in the eviction order.
  struct Standing {
    Record* record{};
    // Recency including descendants and, for an unshared branch, prefixes.
    std::uint64_t recency{};
    std::size_t newer{};
    // The numbering interval of the child its first descendant is in; a
    // descendant outside it continues with another token.
    std::uint64_t child_enter{}, child_exit{};
    bool reused{}, covered{}, rooted{}, fork{};
  };
  static std::array<std::uint64_t, 5> Order(const Standing& standing) {
    const auto& manifest = standing.record->description->Manifest();
    const bool superseded = manifest.purpose == CheckpointPurpose::kGenerated &&
                            !standing.fork && standing.newer >= 3;
    const bool shared = standing.fork || (standing.covered && !standing.rooted);
    // Superseded intermediates leave before any conversation's last frontier.
    // Within each conversation keep its leaves, then learned/shared forks.
    // Prefer a retirement that actually releases more unique payload when
    // recency and role tie; shared chunks are never credited twice.
    return {superseded        ? 0U
            : standing.reused ? 2U
                              : 1U,
            superseded ? 0 : standing.recency,
            shared             ? 2U
            : standing.covered ? 0U
                               : 1U,
            std::numeric_limits<std::uint64_t>::max() -
                standing.record->unique_bytes,
            manifest.checkpoint.value};
  }
  void Erase(decltype(records)::iterator it) {
    const auto id = it->first;
    Dependencies(it->second.description->Manifest(),
                 [&](bool priv, auto file, std::uint64_t) {
                   RemoveDependency({priv, file}, id);
                 });
    lru.erase({it->second.used, id});
    metadata_bytes -= it->second.footprint;
    if (it->second.node)
      tries.Release(it->second.description->Manifest().compatibility,
                    it->second.node);
    auto charge = std::move(it->second.metadata);
    auto node = records.extract(it);
  }
  // What tracking this publication with these tokens adds to Metadata().
  // Retirements in the same pass can prune trie nodes counted as shared, so
  // the record can add up to its own token bytes more; the pass's slack
  // absorbs that.
  std::size_t Incoming(const DiskDescription& description,
                       std::span<const Token> tokens) const {
    const auto& manifest = description.Manifest();
    auto bytes = StoreBytes(manifest) + kRecordBytes;
    Dependencies(manifest, [&](bool priv, auto file, std::uint64_t) {
      const auto bucket = reverse.find({priv, file});
      if (bucket == reverse.end()) {
        bytes += BucketBytes(1);
        return;
      }
      const auto capacity = bucket->second.checkpoints.capacity();
      if (bucket->second.checkpoints.size() == capacity)
        bytes += (Grown(capacity) - capacity) * kReferenceBytes;
    });
    return bytes + tries.Preview(manifest.compatibility, tokens);
  }
  void Reconcile() {
    for (auto& [id, record] : records) {
      (void)id;
      if (!record.invalid && record.description->Quarantined()) {
        Report(record, DiskRemoval::kInvalid);
        record.invalid = true;
        index->RemoveDurable(*record.description, true);
      }
    }
  }
  // Visits every pair of records of which one's tokens extend, or equal, the
  // other's: `visit(prefix, record)`, the prefix's place in `standings`
  // first. `standings` is in numbering order, so the records of a node's
  // subtree follow it directly, and the open prefixes of each record form a
  // stack. The cost is the pairs on common paths, not all pairs.
  template<class Visit>
  static void ForEachNested(std::vector<Standing>& standings,
                            std::vector<std::size_t>& open, Visit visit) {
    open.clear();
    for (std::size_t i = 0; i < standings.size(); ++i) {
      const auto& node = *standings[i].record->node;
      while (!open.empty() &&
             !Ancestor(*standings[open.back()].record->node, node))
        open.pop_back();
      for (const auto prefix : open)
        visit(standings[prefix], standings[i]);
      open.push_back(i);
    }
  }
  [[nodiscard]] bool Fresh(const Record& record) const {
    return record.reused_at &&
           admitted_bytes - *record.reused_at < turnover_bytes;
  }
  // Rank every record into its prepaid eviction_order. The working vectors
  // are transient and outside the ledger, which may be full here.
  void Rank() {
    Reconcile();
    tries.Number();
    std::vector<Standing> standings;
    std::vector<std::size_t> open;
    standings.reserve(records.size());
    for (auto& [id, record] : records) {
      (void)id;
      record.branch = 0;
      standings.push_back({.record = &record,
                           .recency = record.used,
                           .reused = Fresh(record),
                           .fork = record.description->Manifest().purpose ==
                                   CheckpointPurpose::kLearned});
    }
    std::ranges::sort(standings, {}, [](const Standing& standing) {
      return std::pair{
          standing.record->node->records.enter,
          standing.record->description->Manifest().checkpoint.value};
    });
    // Count each valid pair once: prefix and descendant, or the same tokens
    // in the same digest, which end at the same node.
    ForEachNested(standings, open, [](Standing& a, Standing& b) {
      if (a.record->invalid || b.record->invalid ||
          (a.record->node != b.record->node && !Below(*a.record, *b.record)))
        return;
      ++a.record->branch;
      ++b.record->branch;
    });
    ForEachNested(standings, open, [&](Standing& a, Standing& b) {
      const auto &prefix = *a.record, &record = *b.record;
      if (!Below(prefix, record))
        return;
      const auto& prefix_manifest = prefix.description->Manifest();
      if (!prefix.invalid) {
        b.rooted = true;
        // Every checkpoint on this record's branch is also on its prefix's
        // branch. Equal counts mean no other branch shares the prefix, so it
        // belongs to this conversation, and the record takes its admission:
        // a prefix published after its leaf (spacing and write order decide
        // that) then cannot outlive the leaf, and the role order retires the
        // covered prefix first. A restore lends nothing: a client that
        // resumed at the prefix did not match the leaf. Shared prefixes and
        // learned branch points lend nothing either, so one conversation
        // never keeps another's leaves.
        if (prefix_manifest.purpose != CheckpointPurpose::kLearned &&
            prefix.branch == record.branch)
          b.recency = std::max(b.recency, prefix.published);
      }
      if (record.invalid)
        return;
      const auto& manifest = record.description->Manifest();
      const auto enter = record.node->records.enter;
      if (!a.covered) {
        const auto& child = ChildToward(*prefix.node, *record.node);
        a.child_enter = child.records.enter;
        a.child_exit = child.records.exit;
      }
      a.covered = true;
      a.fork |= enter < a.child_enter || a.child_exit < enter;
      a.recency = std::max(a.recency, record.used);
      a.reused |= Fresh(record);
      a.newer += manifest.lineage == prefix_manifest.lineage &&
                 manifest.purpose == CheckpointPurpose::kGenerated;
    });
    for (const auto& standing : standings)
      standing.record->eviction_order = Order(standing);
  }
  // Retire the best ranked untried record. Later calls continue along the
  // same ranking, which retirements leave slightly stale.
  DiskEviction RetireRanked(const DiskManifest* incoming = nullptr) {
    while (true) {
      auto record = records.end();
      for (auto it = records.begin(); it != records.end(); ++it) {
        if (it->second.eviction_order[0] == UINT64_MAX)
          continue;
        if (record == records.end() ||
            it->second.eviction_order < record->second.eviction_order)
          record = it;
      }
      if (record == records.end())
        return {};
      const auto tier = record->second.eviction_order[0];
      // Mark reader-pinned or protected candidates as tried without allocating
      // a side table.
      record->second.eviction_order.fill(UINT64_MAX);
      auto description = record->second.description;
      if (incoming && !record->second.invalid &&
          (!record->second.reused_at.has_value() || record->second.lent) &&
          tier != 0 && clock - record->second.published <= 1 &&
          description->Manifest().compatibility == incoming->compatibility &&
          record->second.tokens <= incoming->tokens.size() &&
          record->second.node &&
          Trie::PathIsPrefix(*record->second.node, record->second.tokens,
                             incoming->tokens))
        continue;
      auto result = store->TryRetire(description->Manifest().checkpoint,
                                     description->Epoch());
      if (result == DiskRetireResult::kBusy) {
        try {
          store->WaitForReclamation();
        } catch (...) {
        }
        result = store->TryRetire(description->Manifest().checkpoint,
                                  description->Epoch());
      }
      if (result == DiskRetireResult::kBusy)
        return {};
      if (result == DiskRetireResult::kPinned)
        continue;
      index->RemoveDurable(*description);
      Report(record->second, DiskRemoval::kEvicted);
      Erase(record);
      if (result == DiskRetireResult::kRetired)
        return {std::move(description), tier == 0, tier == 2};
    }
  }
  bool Fits(std::size_t incoming) const {
    const auto used = Metadata();
    return used <= metadata_allowance && incoming <= metadata_allowance - used;
  }
  // A pass starts when `incoming` does not fit. It ranks once and retires
  // along that order until `incoming` fits an eighth of the allowance below
  // it, so one ranking serves several later publications.
  std::size_t Fit(std::size_t incoming, std::size_t limit,
                  const DiskEvictionVisitor& retired) {
    if (!limit || Fits(incoming))
      return 0;
    const auto slack = metadata_allowance / 8;
    const auto target =
        incoming > SIZE_MAX - slack ? SIZE_MAX : incoming + slack;
    Rank();
    std::size_t count{};
    while (count < limit && !Fits(target)) {
      auto eviction = RetireRanked();
      if (!eviction)
        break;
      ++count;
      if (retired)
        retired(eviction);
    }
    return count;
  }
};
struct DiskCatalogTokens::Impl {
  CatalogTries tries;
  // Keyed by store epoch, which no other entry of the store shares.
  Pending pending;
  explicit Impl(ResourceLedger& ledger) : tries(ledger) {}
  ~Impl() {
    while (!pending.empty()) {
      auto node = pending.extract(pending.begin());
      tries.Release(node.mapped().digest, node.mapped().node);
    }
  }
  Impl(const Impl&) = delete;
  Impl& operator=(const Impl&) = delete;
  void Add(const DurableEntry& entry, std::span<const Token> tokens) {
    if (tokens.size() != entry.TokenCount())
      throw std::logic_error("recovered disk tokens incomplete");
    const auto& digest = entry.Manifest().compatibility;
    auto admission =
        tries.ledger->Reserve(ResourceCategory::kMetadata, kPendingBytes);
    auto* node = tries.Place(digest, tokens);
    try {
      pending.emplace(
          entry.Epoch(),
          PendingTokens{admission.Convert(), node, digest,
                        entry.Manifest().checkpoint.value, tokens.size()});
    } catch (...) {
      tries.Release(digest, node);
      throw;
    }
  }
};
DiskCatalogTokens::DiskCatalogTokens(ResourceLedger& ledger)
    : impl_(std::make_unique<Impl>(ledger)) {}
DiskCatalogTokens::~DiskCatalogTokens() = default;
DiskCatalogTokens::DiskCatalogTokens(DiskCatalogTokens&&) noexcept = default;
DiskCatalogTokens& DiskCatalogTokens::operator=(DiskCatalogTokens&&) noexcept =
    default;
DiskRecoveredTokens DiskCatalogTokens::Sink() {
  return [impl = impl_.get()](const DurableEntry& entry,
                              std::span<const Token> tokens) {
    impl->Add(entry, tokens);
  };
}
std::size_t DiskCatalogTokens::TokenBytes() const {
  return impl_ ? impl_->tries.TokenBytes() : 0;
}
DiskCatalog::DiskCatalog(ResourceLedger& ledger, DiskStore& store,
                         PrefixIndex& index, std::uint64_t turnover_bytes,
                         std::size_t metadata_allowance_bytes,
                         DiskCatalogTokens* recovered, DiskWallClock wall_clock)
    : impl_(std::make_unique<Impl>(
          ledger, store, index,
          ledger.Reserve(ResourceCategory::kMetadata, sizeof(Impl)),
          turnover_bytes, metadata_allowance_bytes, std::move(wall_clock))) {
  if (recovered && recovered->impl_) {
    impl_->tries = std::move(recovered->impl_->tries);
    impl_->pending = std::move(recovered->impl_->pending);
    recovered->impl_->pending.clear();
  }
  for (const auto& entry : store.Entries())
    if (entry.Durable())
      Track(entry.Manifest().checkpoint);
  impl_->ReleasePending();
  impl_->loading = false;
}
DiskCatalog::~DiskCatalog() = default;
void DiskCatalog::Track(CheckpointId id, const DiskEvictionVisitor& retired) {
  auto description = impl_->store->Describe(id);
  if (!description)
    throw std::invalid_argument("cannot track missing disk checkpoint");
  auto existing = impl_->records.find(id.value);
  if (existing != impl_->records.end()) {
    if (existing->second.description->Epoch() == description->Epoch())
      return;
    impl_->index->RemoveDurable(
        *existing->second.description,
        existing->second.invalid ||
            existing->second.description->Quarantined());
    impl_->Report(existing->second, DiskRemoval::kReplaced);
    impl_->Erase(existing);
  }
  // The tokens come from the store, or from recovery's hand-off into the
  // tries. Check before the pass retires anything: released tokens must
  // fail loudly, never track an empty path.
  const auto& digest = description->Manifest().compatibility;
  auto recovered = impl_->loading ? impl_->pending.find(description->Epoch())
                                  : impl_->pending.end();
  if (recovered != impl_->pending.end() &&
      (recovered->second.digest != digest ||
       recovered->second.checkpoint != id.value ||
       recovered->second.tokens != description->TokenCount()))
    throw std::logic_error("recovered disk tokens of another checkpoint");
  std::span<const Token> tokens;
  if (recovered == impl_->pending.end()) {
    tokens = description->Tokens();
    if (tokens.size() != description->TokenCount())
      throw std::logic_error("disk checkpoint tokens released before tracking");
  }
  // Make room before admitting: the new record is not yet a candidate, and
  // its own reservations below then meet a ledger with the room freed.
  if (!impl_->loading) {
    try {
      (void)impl_->Fit(impl_->Incoming(*description, tokens),
                       kMetadataEvictions, retired);
    } catch (...) {
      // The allowance is advisory; tracking the publication is not.
    }
  }
  const auto history =
      impl_->loading ? impl_->store->UseHistory(id) : DiskUseHistory{};
  const auto used = impl_->loading ? history.last_used : impl_->Tick();
  impl_->admitted_bytes =
      std::max(impl_->admitted_bytes, history.admitted_bytes);
  impl_->clock = std::max(impl_->clock, used);
  auto admission =
      impl_->ledger->Reserve(ResourceCategory::kMetadata, Impl::kRecordBytes);
  auto record =
      impl_->records
          .emplace(
              id.value,
              Impl::Record{
                  {}, std::move(description), used, history.reused_at, false})
          .first;
  record->second.published = used;
  // A record without a readable stamp counts from now: never older than it
  // can show.
  record->second.used_at = impl_->loading && history.used_at_seconds
                               ? history.used_at_seconds
                               : impl_->Now();
  record->second.tokens = record->second.description->TokenCount();
  record->second.footprint =
      StoreBytes(record->second.description->Manifest()) + Impl::kRecordBytes;
  impl_->metadata_bytes += record->second.footprint;
  try {
    if (recovered != impl_->pending.end()) {
      // The record takes over the count recovery placed.
      record->second.node = recovered->second.node;
      impl_->pending.erase(recovered);
    } else {
      record->second.node = impl_->tries.Place(digest, tokens);
    }
    impl_->lru.emplace(std::make_pair(used, id.value), id.value);
    Dependencies(record->second.description->Manifest(),
                 [&](bool priv, auto file, std::uint64_t payload_bytes) {
                   impl_->AddDependency({priv, file}, id.value, payload_bytes);
                 });
    record->second.metadata = admission.Convert();
    if (!impl_->loading) {
      const auto bytes = record->second.unique_bytes;
      if (bytes > UINT64_MAX - impl_->admitted_bytes)
        throw std::overflow_error("disk admission clock exhausted");
      impl_->admitted_bytes += bytes;
      impl_->LendReuse(record->second);
      // Every surviving record must carry the newest byte clock at flush;
      // otherwise retiring the newest admission could revive old reuse on
      // a clean restart.
      for (auto& [peer_id, peer] : impl_->records) {
        (void)peer_id;
        peer.use_dirty = true;
      }
    }
  } catch (...) {
    impl_->Erase(record);
    throw;
  }
  if (impl_->observer && !impl_->loading)
    impl_->observer->Tracked(*record->second.description, tokens,
                             record->second.used_at);
}
void DiskCatalog::SetObserver(DiskCatalogObserver* observer) {
  impl_->observer = observer;
  if (!observer)
    return;
  // Shortest first, so a checkpoint follows every prefix it extends.
  std::vector<std::pair<std::uint64_t, std::uint64_t>> order;
  order.reserve(impl_->records.size());
  for (const auto& [id, record] : impl_->records)
    if (!record.invalid)
      order.emplace_back(record.description->TokenCount(), id);
  std::ranges::sort(order);
  for (const auto& [count, id] : order) {
    (void)count;
    const auto& record = impl_->records.at(id);
    (void)VisitTokens(CheckpointId{id}, [&](std::span<const Token> tokens) {
      observer->Tracked(*record.description, tokens, record.used_at);
    });
  }
}
std::shared_ptr<const DiskDescription> DiskCatalog::Find(
    CheckpointId id) const {
  auto it = impl_->records.find(id.value);
  if (it == impl_->records.end() || it->second.invalid ||
      !it->second.description->Pin())
    return {};
  return it->second.description;
}
bool DiskCatalog::IsPrefixOf(CheckpointId id, std::uint64_t epoch,
                             std::span<const Token> tokens) const {
  const auto it = impl_->records.find(id.value);
  if (it == impl_->records.end() || it->second.description->Epoch() != epoch)
    return false;
  return Trie::PathIsPrefix(*it->second.node, it->second.tokens, tokens);
}
bool DiskCatalog::VisitTokens(
    CheckpointId id,
    const std::function<void(std::span<const Token>)>& visit) const {
  const auto it = impl_->records.find(id.value);
  if (it == impl_->records.end())
    return false;
  const auto count = static_cast<std::size_t>(it->second.tokens);
  // The buffer frees before its charge.
  ResourceCharge charge;
  std::vector<Token> tokens;
  if (count) {
    auto admission = impl_->ledger->Reserve(ResourceCategory::kMetadata,
                                            count * sizeof(Token));
    tokens.resize(count);
    charge = admission.Convert();
  }
  Trie::CopyPath(*it->second.node, tokens);
  visit(tokens);
  return true;
}
void DiskCatalog::Touch(CheckpointId id) {
  auto it = impl_->records.find(id.value);
  if (it == impl_->records.end() || it->second.invalid)
    return;
  const auto used = impl_->Tick();
  auto node = impl_->lru.extract({it->second.used, id.value});
  node.key() = {used, id.value};
  it->second.used = used;
  it->second.used_at = impl_->Now();
  if (impl_->observer)
    impl_->observer->Touched(id, it->second.used_at);
  it->second.reused_at = impl_->admitted_bytes;
  it->second.lent = false;
  impl_->lru.insert(std::move(node));
  it->second.use_dirty = true;
}
std::size_t DiskCatalog::FlushUses() {
  return impl_->FlushUses();
}
DiskEviction DiskCatalog::EvictOne(const DiskManifest* incoming) {
  impl_->Rank();
  return impl_->RetireRanked(incoming);
}
void DiskCatalog::Invalidate(bool private_file, DiskFileId file) {
  impl_->store->InvalidateDependency(private_file, file);
  auto it = impl_->reverse.find({private_file, file});
  if (it == impl_->reverse.end())
    return;
  for (const auto checkpoint : it->second.checkpoints) {
    auto& record = impl_->records.at(checkpoint);
    impl_->Report(record, DiskRemoval::kInvalid);
    record.invalid = true;
    const auto& description = *record.description;
    impl_->store->Invalidate(description.Manifest().checkpoint,
                             description.Epoch());
    impl_->index->RemoveDurable(description, true);
  }
}
void DiskCatalog::Reconcile() {
  impl_->Reconcile();
}
std::size_t DiskCatalog::ReclaimInvalid() {
  Reconcile();
  std::size_t retired{};
  for (auto it = impl_->records.begin(); it != impl_->records.end();) {
    auto current = it++;
    if (!current->second.invalid)
      continue;
    const auto& description = *current->second.description;
    auto result = impl_->store->TryRetire(description.Manifest().checkpoint,
                                          description.Epoch());
    if (result == DiskRetireResult::kBusy) {
      try {
        impl_->store->WaitForReclamation();
      } catch (...) {
      }
      result = impl_->store->TryRetire(description.Manifest().checkpoint,
                                       description.Epoch());
    }
    if (result == DiskRetireResult::kBusy)
      break;
    if (result == DiskRetireResult::kPinned)
      continue;
    retired += result == DiskRetireResult::kRetired;
    impl_->Erase(current);
  }
  return retired;
}
std::size_t DiskCatalog::RetireUnusedFor(std::chrono::seconds max_age,
                                         const DiskEvictionVisitor& retired) {
  const auto now = impl_->Now();
  if (max_age.count() <= 0 || now < max_age.count())
    return 0;
  const auto cutoff = now - max_age.count();
  // Quarantined records leave through ReclaimInvalid.
  impl_->Reconcile();
  std::size_t count{};
  bool waited{};
  for (auto it = impl_->records.begin(); it != impl_->records.end();) {
    auto current = it++;
    if (current->second.invalid || current->second.used_at >= cutoff)
      continue;
    auto description = current->second.description;
    const auto id = description->Manifest().checkpoint;
    auto result = impl_->store->TryRetire(id, description->Epoch());
    if (result == DiskRetireResult::kBusy && !waited) {
      waited = true;
      try {
        impl_->store->WaitForReclamation();
      } catch (...) {
      }
      result = impl_->store->TryRetire(id, description->Epoch());
    }
    if (result == DiskRetireResult::kBusy)
      break;
    if (result == DiskRetireResult::kPinned)
      continue;
    const bool reused = current->second.reused_at.has_value();
    impl_->index->RemoveDurable(*description);
    impl_->Report(current->second, DiskRemoval::kExpired);
    impl_->Erase(current);
    if (result == DiskRetireResult::kRetired) {
      ++count;
      if (retired)
        retired({std::move(description), false, reused});
    }
  }
  return count;
}
std::size_t DiskCatalog::FitMetadata(const DiskEvictionVisitor& retired) {
  std::size_t count{};
  // Each pass ranks once; a later pass reranks what pins and stale ranks
  // left until nothing more retires.
  while (const auto pass = impl_->Fit(0, SIZE_MAX, retired))
    count += pass;
  return count;
}
std::size_t DiskCatalog::MetadataBytes() const {
  return impl_->Metadata();
}
std::size_t DiskCatalog::MetadataAllowance() const {
  return impl_->metadata_allowance;
}
std::size_t DiskCatalog::Size() const {
  return impl_->records.size();
}
#ifdef GUFO_CACHE_TESTING
std::vector<DiskCatalogRankForTesting> DiskCatalog::RankForTesting() {
  impl_->Rank();
  return RecordsForTesting();
}
std::vector<DiskCatalogRankForTesting> DiskCatalog::RecordsForTesting() const {
  // Each bucket's charge holds its array's capacity, and the ids are sorted
  // for the binary search. The catalog counts exactly what its buckets and
  // records charge.
  std::size_t counted = impl_->tries.bytes;
  for (const auto& [key, bucket] : impl_->reverse) {
    (void)key;
    const auto& references = bucket.checkpoints;
    const auto charged = bucket.metadata.Info();
    assert(!references.empty() &&
           charged.category == ResourceCategory::kMetadata &&
           !charged.reserved &&
           charged.bytes == Impl::BucketBytes(references.capacity()) &&
           std::ranges::adjacent_find(references, std::greater_equal{}) ==
               references.end() &&
           "catalog bucket diverged from its references");
    counted += charged.bytes;
  }
  for (const auto& [id, record] : impl_->records) {
    (void)id;
    counted += record.footprint;
  }
  assert(counted == impl_->Metadata() &&
         "catalog metadata diverged from its charges");
  std::vector<DiskCatalogRankForTesting> ranks;
  for (const auto& [id, record] : impl_->records) {
    // Prototype invariant: the cached score equals the full recomputation.
    const auto recomputed = impl_->UniqueBytes(record.description->Manifest());
    assert(record.unique_bytes == recomputed &&
           "cached unique bytes diverged from recomputation");
    ranks.push_back({id, record.used, record.published, record.reused_at,
                     record.invalid, record.branch, record.eviction_order,
                     recomputed});
  }
  return ranks;
}
std::uint64_t DiskCatalog::AdmittedBytesForTesting() const {
  return impl_->admitted_bytes;
}
#endif
}  // namespace gufo::cache
