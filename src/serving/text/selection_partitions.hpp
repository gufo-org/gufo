#pragma once
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "src/runtime/cache/disk.hpp"
#include "src/runtime/cache/ledger.hpp"
#include "src/runtime/cache/prefix_index.hpp"

namespace gufo::server {

// The prompt-cache partitions of adapter selections (RequestLora::Selection).
// A selection's compatibility digest is the first half of the model's
// followed by half a hash of the model's digest and the selection; its
// compatibility identity is the model's followed by that digest. So the
// prefix index, retention and the disk catalog keep its entries apart from
// stock and from other selections, memory and sessions stay shared, as
// between conversations, and a recovered record's digest names its
// partition. Stock keeps the model's identity and digest and needs no
// object of this class. Caller serialized.
class SelectionPartitions {
public:
  struct Partition {
    cache::Identity identity;
    cache::CompatibilityDigest digest;
    cache::ResourceCharge metadata;
  };
  // Charged to `ledger`; the model's identity must outlive this object.
  SelectionPartitions(cache::ResourceLedger& ledger,
                      const cache::Identity& model);
  // A selection's digest; the model's for stock (no selection).
  static cache::CompatibilityDigest DigestFor(
      const cache::CompatibilityDigest& model,
      std::span<const std::uint8_t> selection);
  // Whether `digest` is one of the model's selections' (DigestFor).
  static bool Adapted(const cache::CompatibilityDigest& model,
                      const cache::CompatibilityDigest& digest);
  // The digest of the model's identity or a selection partition's, from
  // the identity alone; none for any other identity.
  static std::optional<cache::CompatibilityDigest> DigestOf(
      const cache::Identity& model, const cache::CompatibilityDigest& digest,
      const cache::Identity& identity);
  // The tree identity of a registered selection digest, if any.
  const cache::Identity* Find(const cache::CompatibilityDigest&) const;
  // The partition of a selection digest, registered with `index` if new. A
  // new one first forgets the partitions that nothing else holds and whose
  // trees are empty, so per-request scales cannot grow the registry without
  // bound.
  std::shared_ptr<const Partition> Register(
      const cache::CompatibilityDigest&, cache::PrefixIndex& index,
      std::span<const cache::ComponentDescriptor> components);

private:
  cache::ResourceLedger& ledger_;
  const cache::Identity& model_;
  cache::ResourceCharge metadata_;
  std::vector<std::shared_ptr<const Partition>> registered_;
};
}  // namespace gufo::server
