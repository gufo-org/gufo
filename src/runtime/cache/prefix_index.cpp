#include "src/runtime/cache/prefix_index.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <map>
#include <stdexcept>
#include <tuple>
#include <utility>

#include "gufo/prompt_cache.h"
#include "src/platform/ffi/cpp/rust_callback.hpp"
#include "src/runtime/cache/ledger_handle.hpp"

namespace gufo::cache {
namespace {
std::size_t Add(std::size_t a, std::size_t b) {
  if (b > std::numeric_limits<std::size_t>::max() - a)
    throw std::overflow_error("prefix index size overflow");
  return a + b;
}
std::size_t Bytes(Rows rows, std::size_t bytes) {
  if (bytes && rows > std::numeric_limits<std::size_t>::max() / bytes)
    throw std::overflow_error("prefix index transfer size overflow");
  return static_cast<std::size_t>(rows) * bytes;
}
bool Same(const ComponentDescriptor& a, const ComponentDescriptor& b) {
  return a.id == b.id && a.kind == b.kind &&
         a.layout_version == b.layout_version && a.row_bytes == b.row_bytes &&
         a.rows_per_chunk == b.rows_per_chunk &&
         a.state_bytes == b.state_bytes && a.window_rows == b.window_rows;
}
void ValidateAvailability(std::span<const ComponentAvailability> list,
                          std::span<const ComponentDescriptor> descriptors) {
  for (std::size_t i = 0; i < list.size(); ++i) {
    if (std::ranges::none_of(descriptors,
                             [&](const auto& d) { return d.id == list[i].id; }))
      throw std::invalid_argument("unknown availability component");
    for (std::size_t j = 0; j < i; ++j)
      if (list[i].id == list[j].id)
        throw std::invalid_argument("duplicate availability component");
  }
}
// Ledger charges of the index, one of its trees, a record and a trie node
// before its tokens. They decide how much a budget holds, so they are
// constants of the cache rather than the sizes of today's structures.
constexpr std::size_t kIndexBytes = 128;
constexpr std::size_t kTreeBytes = 144;
constexpr std::size_t kRecordBytes = 248;
constexpr std::size_t kNodeBytes = 168;
}  // namespace
PrefixLookup& PrefixLookup::operator=(PrefixLookup&& other) noexcept {
  if (this != &other) {
    auto previous = std::move(metadata);
    selected = std::move(other.selected);
    candidates = std::move(other.candidates);
    reason = other.reason;
    metadata = std::move(other.metadata);
  }
  return *this;
}
struct PrefixIndex::Impl {
  struct Tree;
  struct Record {
    IndexEntryId id;
    std::shared_ptr<const Checkpoint> checkpoint;
    std::optional<LiveFrontier> live;
    std::shared_ptr<const CandidateAvailability> availability;
    std::shared_ptr<const DiskDescription> durable;
    Tree* tree{};
    Rows stable{};
    [[nodiscard]] Rows Boundary() const {
      if (checkpoint)
        return checkpoint->Boundary();
      if (live)
        return live->tokens.size();
      if (durable)
        return durable->TokenCount();
      throw std::logic_error("empty prefix index record");
    }
    [[nodiscard]] const Identity& Input() const {
      if (checkpoint)
        return checkpoint->Input();
      if (live)
        return live->input;
      if (durable)
        return durable->Manifest().input;
      throw std::logic_error("empty prefix index record");
    }
  };
  struct Tree {
    ResourceCharge metadata;
    std::vector<ComponentDescriptor> descriptors;
    std::optional<CompatibilityDigest> digest;
    std::shared_ptr<const CandidateAvailability> disk_availability;
    std::uint32_t root{};
    std::size_t durable_records{};
    std::size_t bytes{};
  };
  ResourceLedger* ledger;
  ResourceCharge metadata;
  std::map<Identity, Tree> trees;
  // Entries, their tokens and their ledger bytes. It returns each record's
  // address, which this owns until the entry is erased.
  GufoCacheIndex* index;
  Impl(ResourceLedger& l, ResourceReservation reservation)
      : ledger(&l),
        metadata(reservation.Convert()),
        index(gufo_cache_index_new(detail::LedgerHandle(l), kNodeBytes)) {
    if (!index)
      throw std::bad_alloc();
  }
  ~Impl() {
    ForEach([](Record& record) { delete &record; });
    gufo_cache_index_free(index);
  }
  // Visits every record in entry order.
  template<class Visit>
  void ForEach(Visit visit) const {
    std::uint64_t id{};
    while (auto* record = gufo_cache_index_next(index, &id))
      visit(*static_cast<Record*>(record));
  }
  Record* Find(IndexEntryId id) const {
    return static_cast<Record*>(gufo_cache_index_find(index, id.value));
  }
  Impl(const Impl&) = delete;
  Impl& operator=(const Impl&) = delete;
  Impl(Impl&&) = delete;
  Impl& operator=(Impl&&) = delete;
  static void ForgetDurable(Tree& tree) {
    if (--tree.durable_records == 0)
      tree.disk_availability.reset();
  }
  Tree& Get(const Identity& identity) {
    auto it = trees.find(identity);
    if (it == trees.end())
      throw std::invalid_argument("unregistered compatibility identity");
    return it->second;
  }
  Record& Get(IndexEntryId id) const {
    if (auto* record = Find(id))
      return *record;
    throw std::invalid_argument("unknown prefix index entry");
  }
  IndexEntryId Publish(Tree& tree, std::span<const Token> tokens,
                       std::unique_ptr<Record> record) {
    auto bytes = kRecordBytes;
    if (const auto& live = record->live) {
      bytes = Add(bytes, Bytes(live->tokens.capacity(), sizeof(Token)));
      bytes = Add(bytes, live->compatibility.capacity());
      bytes = Add(bytes, live->input.capacity());
      bytes = Add(bytes,
                  Bytes(live->positions.capacity(), sizeof(ComponentPosition)));
    }
    IndexEntryId id;
    detail::CheckLedger(gufo_cache_index_insert(index, tree.root, tokens.data(),
                                                tokens.size(), record.get(),
                                                bytes, &id.value));
    record->id = id;
    (void)record.release();
    return id;
  }
  bool CheckpointCoherent(const Tree& tree,
                          const Checkpoint& checkpoint) const {
    if (checkpoint.Components().size() != tree.descriptors.size())
      return false;
    for (const auto& d : tree.descriptors) {
      auto c = std::ranges::find_if(
          checkpoint.Components(),
          [&](const auto& c) { return Same(d, c.descriptor); });
      if (c == checkpoint.Components().end() ||
          (d.kind == ComponentKind::kPrivateState &&
           c->position.valid_rows != checkpoint.Boundary()))
        return false;
    }
    return true;
  }
  bool CheckpointResident(const Tree& tree,
                          const Checkpoint& checkpoint) const {
    return checkpoint.IsValid() && CheckpointCoherent(tree, checkpoint);
  }
  std::shared_ptr<const CandidateAvailability> Availability(
      std::vector<ComponentAvailability> components) {
    auto reservation = ledger->Reserve(
        ResourceCategory::kMetadata,
        Add(sizeof(CandidateAvailability) + 64,
            Bytes(components.capacity(), sizeof(ComponentAvailability))));
    auto result = std::make_shared<CandidateAvailability>();
    result->components = std::move(components);
    result->metadata = reservation.Convert();
    return result;
  }
  std::shared_ptr<const CandidateAvailability> DurableAvailability(
      const Tree& tree, const CandidateAvailability* existing = nullptr) {
    auto reservation = ledger->Reserve(
        ResourceCategory::kMetadata,
        Add(sizeof(CandidateAvailability) + 64,
            Bytes(tree.descriptors.size(), sizeof(ComponentAvailability))));
    auto result = std::make_shared<CandidateAvailability>();
    result->components.reserve(tree.descriptors.size());
    if (result->components.capacity() != tree.descriptors.size())
      throw std::logic_error("unexpected availability capacity");
    for (const auto& descriptor : tree.descriptors) {
      bool resident{};
      if (existing) {
        const auto component = std::ranges::find(
            existing->components, descriptor.id, &ComponentAvailability::id);
        resident =
            component != existing->components.end() && component->resident;
      }
      result->components.push_back({descriptor.id, resident, true});
    }
    result->metadata = reservation.Convert();
    return result;
  }
  bool DurableCoherent(const Tree& tree,
                       const DiskDescription& description) const {
    const auto& manifest = description.Manifest();
    if (!tree.digest || *tree.digest != manifest.compatibility ||
        tree.descriptors.size() != manifest.components.size())
      return false;
    for (const auto& descriptor : tree.descriptors)
      if (std::ranges::none_of(manifest.components, [&](const auto& component) {
            return Same(descriptor, component.descriptor) &&
                   (descriptor.kind != ComponentKind::kPrivateState ||
                    component.position.valid_rows == description.TokenCount());
          }))
        return false;
    return true;
  }
  bool Resident(const Tree& tree, const Record& r) const {
    if (r.live) {
      if (!r.live->available ||
          r.live->positions.size() != tree.descriptors.size())
        return false;
      for (const auto& d : tree.descriptors) {
        auto p =
            std::ranges::find(r.live->positions, d.id, &ComponentPosition::id);
        if (p == r.live->positions.end() ||
            (d.kind == ComponentKind::kPrivateState &&
             p->valid_rows != r.Boundary()))
          return false;
      }
      return true;
    }
    if (!r.checkpoint || !CheckpointResident(tree, *r.checkpoint))
      return false;
    for (const auto& d : tree.descriptors) {
      auto a = std::ranges::find(r.availability->components, d.id,
                                 &ComponentAvailability::id);
      if (a == r.availability->components.end() || !a->resident)
        return false;
    }
    return true;
  }
  std::optional<PrefixCandidate> Candidate(const Tree& tree,
                                           const Record& r) const {
    PrefixCandidate result;
    result.entry = r.id;
    result.boundary = r.Boundary();
    if (r.live) {
      if (!Resident(tree, r))
        return {};
      result.live = r.live->location;
      return result;
    }
    if (r.durable && r.durable->Quarantined())
      return {};
    const bool ram = r.checkpoint && CheckpointCoherent(tree, *r.checkpoint);
    bool need_disk{}, use_ram{}, resolve_plan{};
    for (const auto& descriptor : tree.descriptors) {
      auto availability =
          std::ranges::find(r.availability->components, descriptor.id,
                            &ComponentAvailability::id);
      if (availability == r.availability->components.end())
        return {};
      const auto component =
          ram ? std::ranges::find(r.checkpoint->Components(), descriptor.id,
                                  [](const auto& c) { return c.descriptor.id; })
              : std::span<const CheckpointComponent>::iterator{};
      if (ram && availability->resident && component->IsValid())
        use_ram = true;
      else if (r.durable && availability->durable) {
        need_disk = true;
        resolve_plan |= availability->resident;
      } else
        return {};
    }
    if (need_disk) {
      result.disk_pin = r.durable->Pin();
      if (!result.disk_pin)
        return {};
      result.durable = r.durable;
    }
    if (use_ram)
      result.checkpoint = r.checkpoint;
    result.availability =
        need_disk && !use_ram ? tree.disk_availability : r.availability;
    if (resolve_plan && use_ram) {
      auto admission =
          ledger->Reserve(ResourceCategory::kMetadata,
                          Add(sizeof(CandidateAvailability) + 64,
                              Bytes(r.availability->components.size(),
                                    sizeof(ComponentAvailability))));
      auto plan = std::make_shared<CandidateAvailability>();
      plan->metadata = admission.Convert();
      plan->components.reserve(r.availability->components.size());
      for (auto component : r.availability->components) {
        const auto payload =
            std::ranges::find(r.checkpoint->Components(), component.id,
                              [](const auto& c) { return c.descriptor.id; });
        component.resident = component.resident && payload->IsValid();
        plan->components.push_back(component);
      }
      result.availability = std::move(plan);
    }
    for (const auto& descriptor : tree.descriptors) {
      const auto rows =
          r.checkpoint
              ? std::ranges::find_if(r.checkpoint->Components(),
                                     [&](const auto& c) {
                                       return c.descriptor.id == descriptor.id;
                                     })
                    ->position.valid_rows
              : std::ranges::find_if(r.durable->Manifest().components,
                                     [&](const auto& c) {
                                       return c.descriptor.id == descriptor.id;
                                     })
                    ->position.valid_rows;
      result.transfer_bytes =
          Add(result.transfer_bytes,
              descriptor.kind == ComponentKind::kPrivateState
                  ? descriptor.state_bytes
                  : Bytes(rows - FirstChunkRow(descriptor, rows),
                          descriptor.row_bytes));
    }
    return result;
  }
  // A complete published copy that can still be pinned.
  [[nodiscard]] static bool Durable(const Record& record) {
    if (!record.durable || !record.availability ||
        record.durable->Quarantined() || !record.durable->Pin())
      return false;
    for (const auto& descriptor : record.tree->descriptors) {
      const auto found =
          std::ranges::find(record.availability->components, descriptor.id,
                            &ComponentAvailability::id);
      if (found == record.availability->components.end() || !found->durable)
        return false;
    }
    return true;
  }
  // The records whose tokens are a prefix of `tokens`, shortest first, then
  // in entry order.
  class Matches {
  public:
    Matches(const Impl& impl, const Tree& tree, std::span<const Token> tokens) {
      const auto find = [&](std::span<void*> owners) {
        return gufo_cache_index_prefixes(impl.index, tree.root, tokens.data(),
                                         tokens.size(), owners.data(),
                                         owners.size());
      };
      const auto count = find(few_);
      if (count > few_.size()) {
        many_.resize(count);
        (void)find(many_);
      }
      records_ = count > few_.size()
                     ? std::span<void* const>(many_)
                     : std::span<void* const>(few_).first(count);
    }
    Matches(const Matches&) = delete;
    Matches& operator=(const Matches&) = delete;
    Matches(Matches&&) = delete;
    Matches& operator=(Matches&&) = delete;
    ~Matches() = default;
    [[nodiscard]] std::size_t Size() const { return records_.size(); }
    [[nodiscard]] const Record& operator[](std::size_t i) const {
      return *static_cast<const Record*>(records_[i]);
    }

  private:
    std::array<void*, 32> few_{};
    std::vector<void*> many_;
    std::span<void* const> records_;
  };
};
PrefixIndex::PrefixIndex(ResourceLedger& ledger) {
  auto reservation = ledger.Reserve(ResourceCategory::kMetadata, kIndexBytes);
  impl_ = std::make_unique<Impl>(ledger, std::move(reservation));
}
PrefixIndex::~PrefixIndex() = default;
void PrefixIndex::Register(Identity identity,
                           std::span<const ComponentDescriptor> descriptors,
                           std::optional<CompatibilityDigest> digest) {
  if (descriptors.empty())
    throw std::invalid_argument("prefix index has no required components");
  for (std::size_t i = 0; i < descriptors.size(); ++i) {
    const auto& d = descriptors[i];
    if ((HasRows(d.kind) &&
         (!d.row_bytes || !d.rows_per_chunk || d.state_bytes ||
          (d.kind == ComponentKind::kWindowRows) != (d.window_rows != 0))) ||
        (d.kind == ComponentKind::kPrivateState &&
         (!d.state_bytes || d.row_bytes || d.rows_per_chunk ||
          d.window_rows)) ||
        (!HasRows(d.kind) && d.kind != ComponentKind::kPrivateState))
      throw std::invalid_argument("invalid prefix index component geometry");
    for (std::size_t j = 0; j < i; ++j)
      if (d.id == descriptors[j].id)
        throw std::invalid_argument("duplicate prefix index component");
  }
  auto it = impl_->trees.find(identity);
  if (it != impl_->trees.end()) {
    if (descriptors.size() != it->second.descriptors.size() ||
        std::ranges::any_of(descriptors, [&](const auto& d) {
          return std::ranges::none_of(
              it->second.descriptors,
              [&](const auto& other) { return Same(d, other); });
        }))
      throw std::invalid_argument("compatibility inventory changed");
    if (it->second.digest && digest && it->second.digest != digest)
      throw std::invalid_argument("persistent compatibility digest changed");
    if (digest)
      it->second.digest = digest;
    return;
  }
  const auto bytes = Add(
      kTreeBytes, Add(identity.capacity(),
                      Bytes(descriptors.size(), sizeof(ComponentDescriptor))));
  auto reservation = impl_->ledger->Reserve(ResourceCategory::kMetadata, bytes);
  Impl::Tree tree;
  tree.digest = digest;
  tree.descriptors =
      std::vector<ComponentDescriptor>(descriptors.begin(), descriptors.end());
  if (tree.descriptors.capacity() != descriptors.size())
    throw std::logic_error("unexpected prefix inventory capacity");
  tree.bytes = bytes;
  detail::CheckLedger(gufo_cache_index_add_tree(impl_->index, &tree.root));
  try {
    tree.metadata = reservation.Convert();
    impl_->trees.emplace(std::move(identity), std::move(tree));
  } catch (...) {
    (void)gufo_cache_index_remove_tree(impl_->index, tree.root);
    throw;
  }
}
bool PrefixIndex::Unregister(const Identity& identity) {
  const auto it = impl_->trees.find(identity);
  if (it == impl_->trees.end() ||
      !gufo_cache_index_remove_tree(impl_->index, it->second.root))
    return false;
  impl_->trees.erase(it);
  return true;
}
IndexEntryId PrefixIndex::Insert(
    std::shared_ptr<const Checkpoint> checkpoint,
    std::vector<ComponentAvailability> availability, Rows stable) {
  if (!checkpoint || stable > checkpoint->Boundary())
    throw std::invalid_argument("invalid indexed checkpoint");
  auto& tree = impl_->Get(checkpoint->Compatibility());
  ValidateAvailability(availability, tree.descriptors);
  auto r = std::make_unique<Impl::Record>();
  r->checkpoint = std::move(checkpoint);
  r->availability = impl_->Availability(std::move(availability));
  r->tree = &tree;
  r->stable = stable;
  auto tokens = r->checkpoint->Tokens();
  return impl_->Publish(tree, tokens, std::move(r));
}
IndexEntryId PrefixIndex::Insert(LiveFrontier frontier) {
  auto& tree = impl_->Get(frontier.compatibility);
  auto r = std::make_unique<Impl::Record>();
  r->live = std::move(frontier);
  r->tree = &tree;
  auto tokens = std::span<const Token>(r->live->tokens);
  return impl_->Publish(tree, tokens, std::move(r));
}
IndexEntryId PrefixIndex::Insert(Identity compatibility,
                                 std::shared_ptr<const DiskDescription> durable,
                                 Rows stable) {
  const auto tokens = durable ? durable->Tokens() : std::span<const Token>{};
  if (durable && tokens.size() != durable->TokenCount())
    throw std::invalid_argument("durable checkpoint tokens released");
  return Insert(std::move(compatibility), std::move(durable), tokens, stable);
}
IndexEntryId PrefixIndex::Insert(Identity compatibility,
                                 std::shared_ptr<const DiskDescription> durable,
                                 std::span<const Token> tokens, Rows stable) {
  auto& tree = impl_->Get(compatibility);
  if (!durable || tokens.size() != durable->TokenCount() ||
      stable > durable->TokenCount() ||
      !impl_->DurableCoherent(tree, *durable) || !durable->Pin())
    throw std::invalid_argument("invalid durable checkpoint description");
  auto disk_availability = tree.disk_availability
                               ? tree.disk_availability
                               : impl_->DurableAvailability(tree);
  auto record = std::make_unique<Impl::Record>();
  record->availability = disk_availability;
  record->durable = std::move(durable);
  record->tree = &tree;
  record->stable = stable;
  auto id = impl_->Publish(tree, tokens, std::move(record));
  tree.disk_availability = std::move(disk_availability);
  ++tree.durable_records;
  return id;
}
void PrefixIndex::AttachDurable(
    IndexEntryId id, std::shared_ptr<const DiskDescription> durable) {
  auto& record = impl_->Get(id);
  if (record.live || !durable ||
      !impl_->DurableCoherent(*record.tree, *durable) || !durable->Pin())
    throw std::invalid_argument("invalid durable checkpoint attachment");
  const auto& manifest = durable->Manifest();
  if (record.checkpoint) {
    const auto& checkpoint = *record.checkpoint;
    // A RAM checkpoint attaches before the store releases the tokens.
    const auto tokens = durable->Tokens();
    if (tokens.size() != durable->TokenCount())
      throw std::invalid_argument("durable checkpoint tokens released");
    if (checkpoint.Id() != manifest.checkpoint ||
        checkpoint.Lineage() != manifest.lineage ||
        checkpoint.Input() != manifest.input ||
        !std::ranges::equal(checkpoint.Tokens(), tokens) ||
        checkpoint.Components().size() != manifest.components.size())
      throw std::invalid_argument("durable checkpoint identity mismatch");
    for (const auto& component : checkpoint.Components()) {
      auto other =
          std::ranges::find_if(manifest.components, [&](const auto& c) {
            return Same(component.descriptor, c.descriptor);
          });
      if (other == manifest.components.end() ||
          other->position != component.position)
        throw std::invalid_argument("durable component position mismatch");
    }
  } else if (!record.durable || record.durable->Epoch() != durable->Epoch() ||
             &record.durable->Store() != &durable->Store() ||
             record.durable->Manifest().checkpoint != manifest.checkpoint) {
    throw std::invalid_argument("durable publication identity mismatch");
  }
  auto& tree = *record.tree;
  auto disk_availability = tree.disk_availability
                               ? tree.disk_availability
                               : impl_->DurableAvailability(tree);
  auto admitted = record.checkpoint ? impl_->DurableAvailability(
                                          tree, record.availability.get())
                                    : disk_availability;
  if (!record.durable)
    ++tree.durable_records;
  tree.disk_availability = std::move(disk_availability);
  record.availability = std::move(admitted);
  record.durable = std::move(durable);
}
void PrefixIndex::VisitGenerated(
    Identity compatibility,
    const std::function<void(std::span<const Token>,
                             std::span<const std::uint8_t>)>& visit) const {
  const auto tree = impl_->trees.find(compatibility);
  if (tree == impl_->trees.end())
    return;
  const auto resident = [&](const Impl::Record& record) {
    return record.checkpoint && record.checkpoint->IsValid() &&
           record.checkpoint->Purpose() == CheckpointPurpose::kGenerated;
  };
  const auto durable_only = [&](const Impl::Record& record) {
    return !resident(record) && record.durable &&
           record.durable->Manifest().purpose ==
               CheckpointPurpose::kGenerated &&
           record.durable->Pin();
  };
  // Durable-only records keep their tokens only in this tree: rebuild each
  // path into one local buffer (the visitor may reenter const lookups),
  // charged for the deepest one. Alignment is best effort, so a full ledger
  // skips them.
  std::size_t deepest{};
  bool any{};
  impl_->ForEach([&](const Impl::Record& record) {
    if (record.tree == &tree->second && durable_only(record)) {
      any = true;
      deepest = std::max(deepest, static_cast<std::size_t>(record.Boundary()));
    }
  });
  ResourceCharge charge;
  std::vector<Token> scratch;
  if (any && deepest) {
    try {
      auto admission = impl_->ledger->Reserve(ResourceCategory::kMetadata,
                                              Bytes(deepest, sizeof(Token)));
      scratch.reserve(deepest);
      charge = admission.Convert();
    } catch (const std::bad_alloc&) {
      any = false;
    }
  }
  // RAM validity and pins can change on other threads between the passes, so
  // a record can turn durable-only here without having been measured: skip
  // any path deeper than the charged buffer rather than grow it.
  impl_->ForEach([&](const Impl::Record& record) {
    if (record.tree != &tree->second)
      return;
    if (resident(record)) {
      visit(record.checkpoint->Tokens(), record.Input());
    } else if (any && record.Boundary() <= deepest && durable_only(record)) {
      scratch.resize(static_cast<std::size_t>(record.Boundary()));
      if (!gufo_cache_index_tokens(impl_->index, record.id.value,
                                   scratch.data(), scratch.size()))
        throw std::logic_error("prefix index tokens of another length");
      visit(scratch, record.Input());
    }
  });
}
bool PrefixIndex::IsDurable(IndexEntryId id) const {
  const auto* record = impl_->Find(id);
  return record && impl_->Durable(*record);
}
bool PrefixIndex::HasDurableCopy(const Checkpoint& checkpoint) const {
  const auto it = impl_->trees.find(checkpoint.Compatibility());
  if (it == impl_->trees.end())
    return false;
  const Impl::Matches records(*impl_, it->second, checkpoint.Tokens());
  for (std::size_t i = 0; i < records.Size(); ++i) {
    const auto& record = records[i];
    if (!record.live && record.durable &&
        record.Boundary() == checkpoint.Boundary() &&
        record.Input() == checkpoint.Input() &&
        record.durable->Manifest().purpose == checkpoint.Purpose() &&
        impl_->Durable(record))
      return true;
  }
  return false;
}
void PrefixIndex::DropResident(IndexEntryId id) {
  auto* const found = impl_->Find(id);
  if (!found)
    return;
  auto& record = *found;
  if (!record.durable || !record.availability) {
    Erase(id);
    return;
  }
  bool complete = bool(record.durable->Pin());
  for (const auto& descriptor : record.tree->descriptors) {
    const auto availability =
        std::ranges::find(record.availability->components, descriptor.id,
                          &ComponentAvailability::id);
    complete = complete &&
               availability != record.availability->components.end() &&
               availability->durable;
  }
  if (!complete) {
    Erase(id);
    return;
  }
  // Demotion runs under memory pressure. Reuse the immutable disk plan
  // retained at attachment so lookups can keep their old plans.
  record.availability = record.tree->disk_availability;
  record.checkpoint.reset();
}
void PrefixIndex::RemoveDurable(const DiskDescription& description,
                                bool corrupt) {
  corrupt = corrupt || description.Quarantined();
  impl_->ForEach([&](Impl::Record& record) {
    if (!record.durable || &record.durable->Store() != &description.Store() ||
        record.durable->Epoch() != description.Epoch() ||
        record.durable->Manifest().checkpoint !=
            description.Manifest().checkpoint)
      return;
    if (corrupt || !record.checkpoint)
      Erase(record.id);
    else {
      record.durable.reset();
      Impl::ForgetDurable(*record.tree);
    }
  });
}
void PrefixIndex::SetAvailability(
    IndexEntryId id, std::vector<ComponentAvailability> availability) {
  auto& r = impl_->Get(id);
  if (r.live)
    throw std::invalid_argument("live frontier has no checkpoint availability");
  ValidateAvailability(availability, r.tree->descriptors);
  r.availability = impl_->Availability(std::move(availability));
}
void PrefixIndex::SetLiveAvailable(IndexEntryId id, bool available) {
  auto& r = impl_->Get(id);
  if (!r.live)
    throw std::invalid_argument("entry is not a live frontier");
  r.live->available = available;
}
void PrefixIndex::Erase(IndexEntryId id) {
  const auto* record = impl_->Find(id);
  if (!record)
    return;
  if (record->durable)
    Impl::ForgetDurable(*record->tree);
  // What the record releases leaves the ledger room to compact its path.
  delete record;
  gufo_cache_index_erase(impl_->index, id.value);
}
PrefixLookup PrefixIndex::Lookup(const PrefixQuery& query) const {
  if (query.stable_prefix_tokens > query.tokens.size() ||
      query.input.TokenCount() != query.tokens.size())
    throw std::invalid_argument("invalid prefix query boundaries");
  PrefixLookup result;
  if (!query.reuse) {
    result.reason = SelectionReason::kDisabled;
    return result;
  }
  auto it = impl_->trees.find(query.compatibility);
  if (it == impl_->trees.end()) {
    result.reason = SelectionReason::kUnknownCompatibility;
    return result;
  }
  const auto& tree = it->second;
  const Impl::Matches records(*impl_, tree, query.tokens);
  if (const auto count = records.Size()) {
    auto reservation = impl_->ledger->Reserve(
        ResourceCategory::kMetadata, Bytes(count, sizeof(PrefixCandidate)));
    std::vector<PrefixCandidate> candidates;
    candidates.reserve(count);
    if (candidates.capacity() != count)
      throw std::logic_error("unexpected prefix candidate capacity");
    auto charge = reservation.Convert();
    result.candidates = std::move(candidates);
    result.metadata = std::move(charge);
  }
  bool fallback = query.stable_prefix_tokens == 0;
  bool input_rejected = false, missing = false, stable_rejected = false;
  for (std::size_t i = 0; i < records.Size(); ++i) {
    const auto& r = records[i];
    if (!std::ranges::equal(r.Input(), query.input.At(r.Boundary()))) {
      input_rejected = true;
      continue;
    }
    auto candidate = impl_->Candidate(tree, r);
    if (!candidate) {
      missing = true;
      continue;
    }
    if (!r.live && (r.Boundary() <= query.stable_prefix_tokens ||
                    (r.stable != 0 && r.stable <= query.stable_prefix_tokens)))
      fallback = true;
    result.candidates.push_back(std::move(*candidate));
  }
  std::erase_if(result.candidates, [&](const auto& c) {
    const bool rejected = !fallback && c.boundary > query.stable_prefix_tokens;
    stable_rejected |= rejected;
    return rejected;
  });
  std::ranges::sort(result.candidates, [](const auto& a, const auto& b) {
    const auto key = [](const auto& c) {
      return std::tuple{std::numeric_limits<Rows>::max() - c.boundary,
                        c.live      ? 0
                        : c.durable ? (c.checkpoint ? 2 : 3)
                                    : 1,
                        c.live         ? c.live->slot.value
                        : c.checkpoint ? c.checkpoint->Id().value
                                       : c.durable->Manifest().checkpoint.value,
                        c.live ? c.live->generation : 0, c.entry.value};
    };
    return key(a) < key(b);
  });
  if (result.candidates.empty()) {
    result.reason = stable_rejected  ? SelectionReason::kStablePrefixBoundary
                    : missing        ? SelectionReason::kMissingComponent
                    : input_rejected ? SelectionReason::kInputIdentity
                                     : SelectionReason::kNoCompatibleBoundary;
    return result;
  }
  result.selected = result.candidates.front();
  result.reason = result.selected->live
                      ? SelectionReason::kExactLiveContinuation
                  : result.selected->durable
                      ? (result.selected->checkpoint
                             ? SelectionReason::kDeepestMixedCheckpoint
                             : SelectionReason::kDeepestDurableCheckpoint)
                      : SelectionReason::kDeepestCheckpoint;
  return result;
}
bool PrefixIndex::HasCheckpoint(const PrefixQuery& query,
                                Rows minimum_boundary) const {
  if (query.input.TokenCount() != query.tokens.size())
    throw std::invalid_argument("invalid checkpoint presence input");
  if (minimum_boundary > query.tokens.size())
    return false;
  const auto it = impl_->trees.find(query.compatibility);
  if (it == impl_->trees.end())
    return false;
  const auto& tree = it->second;
  const Impl::Matches records(*impl_, tree, query.tokens);
  for (std::size_t i = 0; i < records.Size(); ++i) {
    const auto& record = records[i];
    if (!record.live && record.Boundary() >= minimum_boundary &&
        std::ranges::equal(record.Input(), query.input.At(record.Boundary())) &&
        impl_->Candidate(tree, record))
      return true;
  }
  return false;
}
bool PrefixIndex::IsResidentCoherent(const Checkpoint& checkpoint) const {
  const auto it = impl_->trees.find(checkpoint.Compatibility());
  return it != impl_->trees.end() &&
         impl_->CheckpointResident(it->second, checkpoint);
}
Rows PrefixIndex::CachedPrefixTokens(const PrefixQuery& query) const {
  auto copy = query;
  copy.stable_prefix_tokens = 0;
  copy.reuse = true;
  const auto result = Lookup(copy);
  return result.selected ? result.selected->boundary : 0;
}
Rows PrefixIndex::CommonPrefixTokens(const PrefixQuery& query) const {
  if (query.input.TokenCount() != query.tokens.size())
    throw std::invalid_argument("invalid prefix query boundaries");
  auto it = impl_->trees.find(query.compatibility);
  if (it == impl_->trees.end())
    return 0;
  // A stored record's complete identity gates learning, even if its state is
  // unavailable or its boundary is longer than the incoming prompt.
  struct Call {
    const PrefixQuery& query;
    core::ffi::CallbackFailure failure;
  } call{query, {}};
  std::size_t shared{};
  const auto status = gufo_cache_index_agreement(
      impl_->index, it->second.root, query.tokens.data(), query.tokens.size(),
      [](void* context, void* owner) noexcept -> int {
        auto& [query, failure] = *static_cast<Call*>(context);
        return failure.Guard(false, [&] {
          const auto& r = *static_cast<const Impl::Record*>(owner);
          return std::ranges::equal(r.Boundary() <= query.tokens.size()
                                        ? query.input.At(r.Boundary())
                                        : query.input.Complete(),
                                    r.Input());
        });
      },
      &call, &shared);
  call.failure.Rethrow();
  detail::CheckLedger(status);
  return shared;
}
std::size_t PrefixIndex::MetadataBytes() const {
  auto bytes = Add(kIndexBytes, gufo_cache_index_bytes(impl_->index));
  for (const auto& [identity, tree] : impl_->trees) {
    (void)identity;
    bytes = Add(bytes, tree.bytes);
    if (tree.disk_availability)
      bytes = Add(bytes, tree.disk_availability->metadata.Info().bytes);
  }
  impl_->ForEach([&](const Impl::Record& r) {
    if (r.availability && r.availability != r.tree->disk_availability)
      bytes = Add(bytes, r.availability->metadata.Info().bytes);
  });
  return bytes;
}
}  // namespace gufo::cache
