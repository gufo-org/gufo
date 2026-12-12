#include "src/serving/text/selection_partitions.hpp"

#include <algorithm>

#include "src/platform/crypto/sha256.hpp"

namespace gufo::server {
namespace {
constexpr std::size_t kHalf = sizeof(cache::CompatibilityDigest) / 2;
}  // namespace

SelectionPartitions::SelectionPartitions(cache::ResourceLedger& ledger,
                                         const cache::Identity& model)
    : ledger_(ledger),
      model_(model),
      metadata_(ledger
                    .Reserve(cache::ResourceCategory::kMetadata,
                             sizeof(SelectionPartitions))
                    .Convert()) {}

cache::CompatibilityDigest SelectionPartitions::DigestFor(
    const cache::CompatibilityDigest& model,
    std::span<const std::uint8_t> selection) {
  if (selection.empty())
    return model;
  crypto::Sha256Hasher hash;
  hash.Update(model);
  hash.Update(selection);
  const auto mixed = hash.Finish();
  cache::CompatibilityDigest digest;
  std::copy_n(model.begin(), kHalf, digest.begin());
  std::copy_n(mixed.begin(), kHalf, digest.begin() + kHalf);
  return digest;
}

bool SelectionPartitions::Adapted(const cache::CompatibilityDigest& model,
                                  const cache::CompatibilityDigest& digest) {
  return digest != model &&
         std::equal(model.begin(), model.begin() + kHalf, digest.begin());
}

std::optional<cache::CompatibilityDigest> SelectionPartitions::DigestOf(
    const cache::Identity& model, const cache::CompatibilityDigest& digest,
    const cache::Identity& identity) {
  if (identity == model)
    return digest;
  cache::CompatibilityDigest selection;
  if (identity.size() != model.size() + selection.size() ||
      !std::equal(model.begin(), model.end(), identity.begin()))
    return std::nullopt;
  std::copy(identity.end() - selection.size(), identity.end(),
            selection.begin());
  return selection;
}

const cache::Identity* SelectionPartitions::Find(
    const cache::CompatibilityDigest& digest) const {
  for (const auto& registered : registered_)
    if (registered->digest == digest)
      return &registered->identity;
  return nullptr;
}

std::shared_ptr<const SelectionPartitions::Partition>
SelectionPartitions::Register(
    const cache::CompatibilityDigest& digest, cache::PrefixIndex& index,
    std::span<const cache::ComponentDescriptor> components) {
  for (const auto& registered : registered_)
    if (registered->digest == digest)
      return registered;
  std::erase_if(registered_, [&](const auto& registered) {
    return registered.use_count() == 1 &&
           index.Unregister(registered->identity);
  });
  // The partition with its control block, its registry slot and identity.
  auto reservation = ledger_.Reserve(
      cache::ResourceCategory::kMetadata,
      sizeof(Partition) + 2 * sizeof(std::shared_ptr<const Partition>) +
          model_.size() + digest.size());
  auto partition = std::make_shared<Partition>();
  partition->identity.reserve(model_.size() + digest.size());
  partition->identity.assign(model_.begin(), model_.end());
  partition->identity.insert(partition->identity.end(), digest.begin(),
                             digest.end());
  partition->digest = digest;
  partition->metadata = reservation.Convert();
  registered_.reserve(registered_.size() + 1);
  index.Register(partition->identity, components, digest);
  registered_.push_back(partition);
  // Only charged slots: after a prune, compact once the new one is in.
  if (registered_.capacity() > registered_.size())
    registered_.shrink_to_fit();
  return partition;
}
}  // namespace gufo::server
