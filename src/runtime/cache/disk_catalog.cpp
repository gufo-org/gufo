#include "src/runtime/cache/disk_catalog.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

#include "gufo/prompt_cache.h"
#include "src/runtime/cache/ledger_handle.hpp"

// The records, their tokens and shared files, and the eviction order are in
// Rust (prompt_cache/src/catalog.rs). This side holds the store's
// descriptions, retires in the store and tells the index and the observer.
namespace gufo::cache {
namespace {
struct CatalogFree {
  void operator()(GufoCatalog* catalog) const noexcept {
    gufo_catalog_free(catalog);
  }
};
using CatalogHandle = std::unique_ptr<GufoCatalog, CatalogFree>;
CatalogHandle MakeCatalog(const ResourceLedger& ledger) {
  CatalogHandle catalog(gufo_catalog_new(detail::LedgerHandle(ledger)));
  if (!catalog)
    throw std::bad_alloc();
  return catalog;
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
// The files a checkpoint needs.
std::vector<GufoCatalogPayload> Payloads(const DiskManifest& manifest) {
  std::vector<GufoCatalogPayload> payloads;
  const auto add = [&](bool private_file, const DiskPayload& payload) {
    auto& to = payloads.emplace_back();
    std::ranges::copy(payload.file, to.file);
    to.bytes = payload.bytes;
    to.private_file = private_file;
  };
  for (const auto& component : manifest.components) {
    for (const auto& chunk : component.chunks)
      add(false, chunk);
    for (const auto& payload : {component.tail, component.private_state})
      if (payload)
        add(true, *payload);
  }
  return payloads;
}
std::uint8_t Purpose(CheckpointPurpose purpose) {
  return purpose == CheckpointPurpose::kGenerated ? GUFO_CATALOG_GENERATED
         : purpose == CheckpointPurpose::kLearned ? GUFO_CATALOG_LEARNED
                                                  : GUFO_CATALOG_PROMPT;
}
// The catalog's own ledger charge: a constant of the cache.
constexpr std::size_t kCatalogBytes = 392;
}  // namespace
std::size_t DiskMetadataAllowance(std::size_t ram_budget) {
  if (!ram_budget)
    return SIZE_MAX;
  return std::max(ram_budget / 32, std::size_t{16} << 20);
}
struct DiskCatalog::Impl {
  using Record = std::shared_ptr<const DiskDescription>;
  using Records = std::map<std::uint64_t, Record>;
  ResourceLedger* ledger;
  DiskStore* store;
  PrefixIndex* index;
  ResourceCharge metadata;
  CatalogHandle catalog;
  // The tracked checkpoints, the same as the catalog's.
  Records records;
  DiskWallClock wall_clock;
  std::size_t metadata_allowance;
  bool loading{true};
  DiskCatalogObserver* observer{};
  Impl(ResourceLedger& resources, DiskStore& disk, PrefixIndex& prefixes,
       ResourceReservation reservation, CatalogHandle tracked,
       std::uint64_t turnover, std::size_t allowance, DiskWallClock wall)
      : ledger(&resources),
        store(&disk),
        index(&prefixes),
        metadata(reservation.Convert()),
        catalog(std::move(tracked)),
        wall_clock(std::move(wall)),
        metadata_allowance(allowance) {
    gufo_catalog_set_turnover(catalog.get(), turnover);
  }
  ~Impl() { FlushUses(); }
  Impl(const Impl&) = delete;
  Impl& operator=(const Impl&) = delete;
  [[nodiscard]] GufoCatalogRecord Get(std::uint64_t id) const {
    GufoCatalogRecord record{};
    if (!gufo_catalog_record(catalog.get(), id, &record))
      throw std::logic_error("disk catalog record missing");
    return record;
  }
  // Reports a valid record's removal; an invalid one was reported when it
  // became invalid.
  void Report(const GufoCatalogRecord& record,
              const DiskDescription& description,
              DiskRemoval why) const noexcept {
    if (observer && !record.invalid)
      observer->Removed(description, why);
  }
  [[nodiscard]] std::size_t Metadata() const {
    return gufo_catalog_metadata_bytes(catalog.get());
  }
  std::size_t FlushUses() noexcept {
    try {
      store->WaitForReclamation();
    } catch (...) {
      // Advisory use history must not fail serving or teardown if startup
      // orphan reclamation failed.
    }
    std::size_t skipped{};
    const auto admitted = gufo_catalog_admitted_bytes(catalog.get());
    for (const auto& [id, description] : records) {
      GufoCatalogRecord record{};
      if (!gufo_catalog_record(catalog.get(), id, &record) || !record.use_dirty)
        continue;
      try {
        if (description->TryRecordUse(DiskUseHistory{
                record.used, admitted,
                record.has_reuse ? std::optional(record.reused_at)
                                 : std::nullopt,
                record.used_at}))
          gufo_catalog_use_flushed(catalog.get(), id);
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
  void Erase(Records::iterator it) {
    gufo_catalog_erase(catalog.get(), it->first);
    records.erase(it);
  }
  void Invalidate(std::uint64_t id, const DiskDescription& description) {
    Report(Get(id), description, DiskRemoval::kInvalid);
    gufo_catalog_invalidate(catalog.get(), id);
  }
  void Reconcile() {
    for (const auto& [id, description] : records) {
      if (!description->Quarantined() || Get(id).invalid)
        continue;
      Invalidate(id, *description);
      index->RemoveDurable(*description, true);
    }
  }
  void Rank() {
    Reconcile();
    detail::CheckLedger(gufo_catalog_rank(catalog.get()));
  }
  // Retires an entry, once waiting for running reclamation when `wait`.
  DiskRetireResult Retire(const DiskDescription& description, bool wait) {
    const auto id = description.Manifest().checkpoint;
    const auto result = store->TryRetire(id, description.Epoch());
    if (result != DiskRetireResult::kBusy || !wait)
      return result;
    try {
      store->WaitForReclamation();
    } catch (...) {
    }
    return store->TryRetire(id, description.Epoch());
  }
  // Retire the best ranked untried record. Later calls continue along the
  // same ranking, which retirements leave slightly stale. Reader-pinned and
  // protected candidates count as tried.
  DiskEviction RetireRanked(const DiskManifest* incoming = nullptr) {
    const std::span<const Token> tokens =
        incoming ? std::span<const Token>(incoming->tokens)
                 : std::span<const Token>();
    std::uint64_t id{}, tier{};
    while (gufo_catalog_next_victim(
        catalog.get(), incoming ? incoming->compatibility.data() : nullptr,
        tokens.data(), tokens.size(), &id, &tier)) {
      const auto it = records.find(id);
      auto description = it->second;
      const auto result = Retire(*description, true);
      if (result == DiskRetireResult::kBusy)
        return {};
      if (result == DiskRetireResult::kPinned)
        continue;
      index->RemoveDurable(*description);
      Report(Get(id), *description, DiskRemoval::kEvicted);
      Erase(it);
      if (result == DiskRetireResult::kRetired)
        return {std::move(description), tier == 0, tier == 2};
    }
    return {};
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
  CatalogHandle catalog;
};
DiskCatalogTokens::DiskCatalogTokens(ResourceLedger& ledger)
    : impl_(std::make_unique<Impl>(MakeCatalog(ledger))) {}
DiskCatalogTokens::~DiskCatalogTokens() = default;
DiskCatalogTokens::DiskCatalogTokens(DiskCatalogTokens&&) noexcept = default;
DiskCatalogTokens& DiskCatalogTokens::operator=(DiskCatalogTokens&&) noexcept =
    default;
DiskRecoveredTokens DiskCatalogTokens::Sink() {
  return [impl = impl_.get()](const DurableEntry& entry,
                              std::span<const Token> tokens) {
    if (tokens.size() != entry.TokenCount())
      throw std::logic_error("recovered disk tokens incomplete");
    const auto& manifest = entry.Manifest();
    detail::CheckLedger(gufo_catalog_add_pending(
        impl->catalog.get(), entry.Epoch(), manifest.compatibility.data(),
        manifest.checkpoint.value, tokens.data(), tokens.size()));
  };
}
std::size_t DiskCatalogTokens::TokenBytes() const {
  return impl_ ? gufo_catalog_token_bytes(impl_->catalog.get()) : 0;
}
DiskCatalog::DiskCatalog(ResourceLedger& ledger, DiskStore& store,
                         PrefixIndex& index, std::uint64_t turnover_bytes,
                         std::size_t metadata_allowance_bytes,
                         DiskCatalogTokens* recovered, DiskWallClock wall_clock)
    : impl_(std::make_unique<Impl>(
          ledger, store, index,
          ledger.Reserve(ResourceCategory::kMetadata, kCatalogBytes),
          recovered && recovered->impl_ && recovered->impl_->catalog
              ? std::move(recovered->impl_->catalog)
              : MakeCatalog(ledger),
          turnover_bytes, metadata_allowance_bytes, std::move(wall_clock))) {
  for (const auto& entry : store.Entries())
    if (entry.Durable())
      Track(entry.Manifest().checkpoint);
  gufo_catalog_release_pending(impl_->catalog.get());
  impl_->loading = false;
}
DiskCatalog::~DiskCatalog() = default;
void DiskCatalog::Track(CheckpointId id, const DiskEvictionVisitor& retired) {
  auto description = impl_->store->Describe(id);
  if (!description)
    throw std::invalid_argument("cannot track missing disk checkpoint");
  auto* catalog = impl_->catalog.get();
  if (const auto existing = impl_->records.find(id.value);
      existing != impl_->records.end()) {
    const auto& old = *existing->second;
    if (old.Epoch() == description->Epoch())
      return;
    const auto record = impl_->Get(id.value);
    impl_->index->RemoveDurable(old, record.invalid || old.Quarantined());
    impl_->Report(record, old, DiskRemoval::kReplaced);
    impl_->Erase(existing);
  }
  // The tokens come from the store, or from recovery's hand-off into the
  // catalog. Check before the pass retires anything: released tokens must
  // fail loudly, never track an empty path.
  const auto& manifest = description->Manifest();
  const auto pending =
      impl_->loading ? gufo_catalog_pending(catalog, description->Epoch(),
                                            manifest.compatibility.data(),
                                            id.value, description->TokenCount())
                     : 0;
  if (pending < 0)
    throw std::logic_error("recovered disk tokens of another checkpoint");
  std::span<const Token> tokens;
  if (!pending) {
    tokens = description->Tokens();
    if (tokens.size() != description->TokenCount())
      throw std::logic_error("disk checkpoint tokens released before tracking");
  }
  const auto payloads = Payloads(manifest);
  GufoCatalogPublication publication{};
  publication.id = id.value;
  publication.epoch = description->Epoch();
  std::ranges::copy(manifest.compatibility, publication.digest);
  publication.lineage = manifest.lineage.value;
  publication.purpose = Purpose(manifest.purpose);
  publication.input = manifest.input.data();
  publication.input_len = manifest.input.size();
  publication.tokens = tokens.data();
  publication.token_count = tokens.size();
  publication.take_pending = pending;
  publication.payloads = payloads.data();
  publication.payload_count = payloads.size();
  publication.store_bytes = StoreBytes(manifest);
  publication.recovered = impl_->loading;
  if (impl_->loading) {
    const auto history = impl_->store->UseHistory(id);
    gufo_catalog_restore_admitted_bytes(catalog, history.admitted_bytes);
    publication.used = history.last_used;
    publication.has_reuse = history.reused_at.has_value();
    publication.reused_at = history.reused_at.value_or(0);
    publication.used_at = history.used_at_seconds;
  } else {
    // Make room before admitting: the new record is not yet a candidate, and
    // its own reservations below then meet a ledger with the room freed.
    try {
      (void)impl_->Fit(gufo_catalog_preview(catalog, &publication),
                       kMetadataEvictions, retired);
    } catch (...) {
      // The allowance is advisory; tracking the publication is not.
    }
    publication.used = gufo_catalog_tick(catalog);
    if (!publication.used)
      throw std::overflow_error("disk LRU clock exhausted");
  }
  // A record without a readable stamp counts from now: never older than it
  // can show.
  if (!publication.used_at)
    publication.used_at = impl_->Now();
  const auto record =
      impl_->records.emplace(id.value, std::move(description)).first;
  try {
    detail::CheckLedger(gufo_catalog_add(catalog, &publication));
  } catch (...) {
    impl_->records.erase(record);
    throw;
  }
  if (impl_->observer && !impl_->loading)
    impl_->observer->Tracked(*record->second, tokens, publication.used_at);
}
void DiskCatalog::SetObserver(DiskCatalogObserver* observer) {
  impl_->observer = observer;
  if (!observer)
    return;
  // Shortest first, so a checkpoint follows every prefix it extends.
  std::vector<std::pair<std::uint64_t, std::uint64_t>> order;
  order.reserve(impl_->records.size());
  for (const auto& [id, description] : impl_->records)
    if (!impl_->Get(id).invalid)
      order.emplace_back(description->TokenCount(), id);
  std::ranges::sort(order);
  for (const auto& [count, id] : order) {
    (void)count;
    const auto& description = *impl_->records.at(id);
    const auto used_at = impl_->Get(id).used_at;
    (void)VisitTokens(CheckpointId{id}, [&](std::span<const Token> tokens) {
      observer->Tracked(description, tokens, used_at);
    });
  }
}
std::shared_ptr<const DiskDescription> DiskCatalog::Find(
    CheckpointId id) const {
  const auto it = impl_->records.find(id.value);
  if (it == impl_->records.end() || impl_->Get(id.value).invalid ||
      !it->second->Pin())
    return {};
  return it->second;
}
bool DiskCatalog::IsPrefixOf(CheckpointId id, std::uint64_t epoch,
                             std::span<const Token> tokens) const {
  return gufo_catalog_is_prefix(impl_->catalog.get(), id.value, epoch,
                                tokens.data(), tokens.size());
}
bool DiskCatalog::VisitTokens(
    CheckpointId id,
    const std::function<void(std::span<const Token>)>& visit) const {
  GufoCatalogRecord record{};
  if (!gufo_catalog_record(impl_->catalog.get(), id.value, &record))
    return false;
  // The buffer frees before its charge.
  ResourceCharge charge;
  std::vector<Token> tokens;
  if (record.tokens) {
    auto admission = impl_->ledger->Reserve(ResourceCategory::kMetadata,
                                            record.tokens * sizeof(Token));
    tokens.resize(record.tokens);
    charge = admission.Convert();
  }
  if (!gufo_catalog_tokens(impl_->catalog.get(), id.value, tokens.data(),
                           tokens.size()))
    throw std::logic_error("disk catalog tokens missing");
  visit(tokens);
  return true;
}
void DiskCatalog::Touch(CheckpointId id) {
  const auto now = impl_->Now();
  const auto touched = gufo_catalog_touch(impl_->catalog.get(), id.value, now);
  if (touched < 0)
    throw std::overflow_error("disk LRU clock exhausted");
  if (touched && impl_->observer)
    impl_->observer->Touched(id, now);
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
  const auto* catalog = impl_->catalog.get();
  std::vector<std::uint64_t> ids(
      gufo_catalog_references(catalog, private_file, file.data(), nullptr, 0));
  (void)gufo_catalog_references(catalog, private_file, file.data(), ids.data(),
                                ids.size());
  for (const auto id : ids) {
    const auto& description = *impl_->records.at(id);
    impl_->Invalidate(id, description);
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
    const auto current = it++;
    if (!impl_->Get(current->first).invalid)
      continue;
    const auto result = impl_->Retire(*current->second, true);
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
    const auto current = it++;
    const auto record = impl_->Get(current->first);
    if (record.invalid || record.used_at >= cutoff)
      continue;
    auto description = current->second;
    auto result = impl_->Retire(*description, false);
    if (result == DiskRetireResult::kBusy && !waited) {
      waited = true;
      result = impl_->Retire(*description, true);
    }
    if (result == DiskRetireResult::kBusy)
      break;
    if (result == DiskRetireResult::kPinned)
      continue;
    impl_->index->RemoveDurable(*description);
    impl_->Report(record, *description, DiskRemoval::kExpired);
    impl_->Erase(current);
    if (result == DiskRetireResult::kRetired) {
      ++count;
      if (retired)
        retired({std::move(description), false, record.has_reuse != 0});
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
  // Metadata, references and unique bytes equal their recomputation.
  assert(gufo_catalog_is_consistent(impl_->catalog.get()) &&
         "catalog totals diverged from their records");
  std::vector<DiskCatalogRankForTesting> ranks;
  for (const auto& [id, description] : impl_->records) {
    (void)description;
    const auto record = impl_->Get(id);
    auto& rank = ranks.emplace_back();
    rank.id = id;
    rank.used = record.used;
    rank.published = record.published;
    if (record.has_reuse)
      rank.reused_at = record.reused_at;
    rank.invalid = record.invalid;
    rank.branch = record.branch;
    std::ranges::copy(record.order, rank.order.begin());
    rank.unique_bytes = record.unique_bytes;
  }
  return ranks;
}
std::uint64_t DiskCatalog::AdmittedBytesForTesting() const {
  return gufo_catalog_admitted_bytes(impl_->catalog.get());
}
#endif
}  // namespace gufo::cache
