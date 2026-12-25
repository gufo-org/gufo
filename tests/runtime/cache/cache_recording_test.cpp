// Replays a scripted history of the prompt cache and compares every decision,
// ledger total and disk byte with a recording. The recording holds a checksum
// per block of lines, so a difference names its section and block; run with
// `--full FILE` on both builds to compare the lines themselves.
//
//   cache_recording_test GOLDEN            compare
//   cache_recording_test GOLDEN --write    record
//   cache_recording_test GOLDEN --full F   also write every line to F
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "src/runtime/cache/disk_catalog.hpp"
#include "src/runtime/cache/retention.hpp"
#include "tests/support/temporary_directory.hpp"

using namespace gufo::cache;
namespace fs = std::filesystem;
namespace {
constexpr std::size_t kBlock = 100;

struct Recording {
  struct Section {
    std::string name;
    std::vector<std::string> lines;
  };
  std::vector<Section> sections;
  void Begin(std::string name) { sections.push_back({std::move(name), {}}); }
  void Line(std::string line) {
    sections.back().lines.push_back(std::move(line));
  }
  [[nodiscard]] std::string Golden() const {
    std::ostringstream out;
    for (const auto& section : sections) {
      out << section.name << " lines=" << section.lines.size() << '\n';
      for (std::size_t i = 0; i < section.lines.size(); i += kBlock) {
        std::uint64_t crc = 0;
        for (std::size_t j = i; j < std::min(i + kBlock, section.lines.size());
             ++j) {
          const auto line = section.lines[j] + '\n';
          crc = DiskChecksum(
              {reinterpret_cast<const std::uint8_t*>(line.data()), line.size()},
              crc);
        }
        out << section.name << ' ' << i / kBlock << ' ' << std::hex << crc
            << std::dec << '\n';
      }
    }
    return out.str();
  }
};
Recording recording;
class Text {
public:
  Text() = default;
  Text(const Text&) = delete;
  Text& operator=(const Text&) = delete;
  ~Text() { recording.Line(out_.str()); }
  template<class T>
  Text& operator<<(const T& value) {
    out_ << value << ' ';
    return *this;
  }

private:
  std::ostringstream out_;
};

struct Random {
  std::uint64_t state;
  std::uint64_t Next() {
    auto z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  std::uint64_t Below(std::uint64_t n) { return Next() % n; }
  bool One(std::uint64_t in) { return Below(in) == 0; }
};

template<class F>
std::string Outcome(F&& run) {
  try {
    run();
    return "ok";
  } catch (const DiskCapacityExhausted&) {
    return "disk_capacity";
  } catch (const ResourceExhausted&) {
    return "exhausted";
  } catch (const std::bad_alloc&) {
    return "bad_alloc";
  } catch (const DiskDependencyError&) {
    return "dependency";
  } catch (const std::invalid_argument&) {
    return "invalid_argument";
  } catch (const std::logic_error&) {
    return "logic_error";
  } catch (const std::runtime_error&) {
    return "runtime_error";
  }
}

const std::array<ComponentDescriptor, 3> kComponents{{
    {{1}, 1, ComponentKind::kAppendRows, 4, 64, 0},
    {{2}, 1, ComponentKind::kWindowRows, 8, 32, 0, 100},
    {{3}, 2, ComponentKind::kPrivateState, 0, 0, 2048},
}};
std::vector<ComponentPosition> Positions(Rows rows) {
  return {{{1}, rows}, {{2}, rows}, {{3}, rows}};
}
using Bytes = std::vector<std::uint8_t>;

DiskFileId File(unsigned tag, std::uint64_t id, unsigned component = 0) {
  DiskFileId file{};
  // Spreads ids over the byte order, which directory and index order follow.
  std::uint64_t mixed = id * 0x9e3779b97f4a7c15ULL;
  for (unsigned i = 0; i < 8; ++i)
    file[i] = mixed >> (i * 8);
  file[8] = tag;
  file[9] = component;
  return file;
}

struct Events final : RetentionEventSink, DiskCatalogObserver {
  void Emit(const RetentionEvent& e) noexcept override {
    Text() << "event" << e.sequence << int(e.action) << int(e.reason)
           << e.checkpoint.value << e.boundary << int(e.purpose) << e.rank
           << e.last_used << e.unique_bytes_freed << e.retained_records
           << e.ledger_bytes << e.retained_payload_bytes
           << (e.admitted != nullptr);
  }
  void Tracked(const DiskDescription& d, std::span<const Token> tokens,
               std::int64_t used_at) noexcept override {
    std::uint64_t sum = 0;
    for (const auto token : tokens)
      sum = sum * 31 + token;
    Text() << "tracked" << d.Manifest().checkpoint.value << tokens.size() << sum
           << used_at;
  }
  void Removed(const DiskDescription& d, DiskRemoval why) noexcept override {
    Text() << "removed" << d.Manifest().checkpoint.value << int(why);
  }
  void Touched(CheckpointId id, std::int64_t used_at) noexcept override {
    Text() << "touched" << id.value << used_at;
  }
};

// One cache as the server composes it, driven by a seeded script. Without a
// directory it has no disk tier.
class Script {
public:
  Script(std::uint64_t seed, std::size_t ram, std::size_t records,
         std::optional<fs::path> directory = {},
         DiskTokenStorage storage = DiskTokenStorage::kManifest)
      : random_{seed},
        ram_(ram),
        records_(records),
        directory_(std::move(directory)),
        storage_(storage) {
    Open();
  }
  ~Script() { Close(); }
  Script(const Script&) = delete;
  Script& operator=(const Script&) = delete;

  void Run(unsigned steps) {
    for (unsigned i = 0; i < steps; ++i) {
      step_ = i;
      // A full ledger refuses metadata too: the step fails, the cache stays.
      const auto result = Outcome([&] { Step(); });
      if (result != "ok")
        Text() << "failed" << result;
      State();
    }
  }

private:
  void Step() {
    const auto op = random_.Below(directory_ ? 24 : 16);
    if (op < 9)
      Turn();
    else if (op == 9)
      Query();
    else if (op == 10)
      Live();
    else if (op == 11)
      Pin();
    else if (op == 12)
      Remove();
    else if (op == 13)
      Reclaim();
    else if (op == 14)
      Availability();
    else if (op == 15)
      Generated();
    else if (op < 20)
      Publish();
    else if (op == 20)
      Maintain();
    else if (op == 21)
      Evict();
    else if (op == 22)
      Restore();
    else if (random_.One(4))
      Restart();
  }
  void Open() {
    ledger_ = std::make_unique<ResourceLedger>(
        ResourceLimits{ram_ + (1 << 22), ram_, 1 << 22, ram_});
    index_ = std::make_unique<PrefixIndex>(*ledger_);
    for (std::uint8_t model = 1; model <= 2; ++model) {
      CompatibilityDigest digest{};
      digest[0] = model;
      index_->Register({model, 9}, kComponents, digest);
    }
    if (directory_) {
      const auto budget = (std::uint64_t{1} << 18) << random_.Below(3);
      const auto allowance =
          random_.One(2) ? SIZE_MAX : 40000 + random_.Below(80000);
      const bool sink =
          storage_ == DiskTokenStorage::kSeparate && random_.One(2);
      std::optional<DiskCatalogTokens> recovered;
      if (sink)
        recovered.emplace(*ledger_);
      store_ = std::make_unique<DiskStore>(
          *ledger_, *directory_, budget, storage_,
          sink ? recovered->Sink() : DiskRecoveredTokens{});
      store_->ReclaimOrphans();
      store_->WaitForReclamation();
      catalog_ = std::make_unique<DiskCatalog>(
          *ledger_, *store_, *index_, budget, allowance,
          sink ? &*recovered : nullptr, [this] {
            return std::chrono::system_clock::time_point(
                std::chrono::seconds(now_));
          });
      const auto stats = store_->Stats();
      Text() << "open" << budget << allowance << catalog_->Size()
             << stats.managed_bytes << stats.rejected_manifests
             << stats.dependency_references << stats.distinct_dependency_files
             << catalog_->MetadataBytes();
      catalog_->SetObserver(&events_);
      const auto fitted = catalog_->FitMetadata(Evicted("fit"));
      Text() << "fitted" << fitted;
      while (store_->Stats().managed_bytes > budget)
        if (!EvictOne(nullptr))
          break;
      for (const auto& entry : store_->Entries()) {
        const auto id = entry.Manifest().checkpoint;
        if (!entry.Durable())
          continue;
        (void)catalog_->VisitTokens(id, [&](std::span<const Token> tokens) {
          (void)index_->Insert({entry.Manifest().compatibility[0], 9},
                               catalog_->Find(id), tokens);
        });
      }
      store_->ReleaseTokens();
    }
    policy_ = std::make_unique<RetentionPolicy>(*ledger_, *index_, &events_,
                                                records_);
    policy_->SetDemotion([](std::shared_ptr<const Checkpoint> checkpoint) {
      Text() << "demote" << checkpoint->Id().value;
    });
  }
  void Close() {
    pins_.clear();
    candidates_.clear();
    policy_.reset();
    for (const auto live : lives_)
      index_->Erase(live);
    lives_.clear();
    if (catalog_)
      Text() << "flush" << catalog_->FlushUses();
    catalog_.reset();
    index_.reset();
    store_.reset();
    Text() << "closed" << ledger_->Snapshot().total_bytes;
    ledger_.reset();
  }
  void Restart() {
    Text() << "restart";
    Close();
    Tree();
    // A checkpoint without a use record counts from its manifest's file time.
    for (const auto& entry :
         fs::directory_iterator(*directory_ / "v2" / "manifests"))
      fs::last_write_time(
          entry.path(),
          std::chrono::file_clock::from_sys(
              std::chrono::sys_seconds(std::chrono::seconds(1'000'000'000))));
    Open();
  }
  // Names, sizes and contents of every managed file.
  void Tree() {
    std::map<std::string, std::uint64_t> files;
    for (const auto& entry : fs::recursive_directory_iterator(*directory_)) {
      if (!entry.is_regular_file())
        continue;
      std::ifstream in(entry.path(), std::ios::binary);
      const Bytes bytes(std::istreambuf_iterator<char>(in), {});
      files[fs::relative(entry.path(), *directory_).generic_string()] =
          DiskChecksum(bytes, bytes.size());
    }
    for (const auto& [name, checksum] : files)
      Text() << "file" << name << checksum;
  }
  DiskEvictionVisitor Evicted(const char* why) {
    return [why](const DiskEviction& e) {
      Text() << "evicted" << why << e.description->Manifest().checkpoint.value
             << e.superseded << e.reused;
    };
  }
  bool EvictOne(const DiskManifest* incoming) {
    const auto eviction = catalog_->EvictOne(incoming);
    if (eviction)
      Evicted("budget")(eviction);
    return bool(eviction);
  }
  void State() {
    const auto s = ledger_->Snapshot();
    Text() << "state" << step_ << s.total_bytes << s.ram_bytes
           << s.bytes[std::size_t(ResourceCategory::kMetadata)]
           << s.bytes[std::size_t(ResourceCategory::kPrivateState)]
           << s.bytes[std::size_t(ResourceCategory::kBackingMaterialized)]
           << s.persistence_pinned_bytes << index_->MetadataBytes()
           << policy_->Size() << policy_->RetainedPayloadBytes();
    if (!catalog_)
      return;
    Text() << "disk" << catalog_->Size() << catalog_->MetadataBytes()
           << catalog_->AdmittedBytesForTesting()
           << store_->Stats().managed_bytes;
    if (step_ % 8 == 0) {
      for (const auto& r : catalog_->RankForTesting())
        Text() << "rank" << r.id << r.used << r.published
               << r.reused_at.value_or(~0ULL) << r.invalid << r.branch
               << r.order[0] << r.order[1] << r.order[2] << r.order[3]
               << r.order[4] << r.unique_bytes;
      store_->CheckClaimsForTesting();
    }
  }
  // Token histories branch at random points of earlier ones, over a small
  // vocabulary, so prompts share prefixes by descent and by accident.
  std::vector<Token> Prompt() {
    std::vector<Token> tokens;
    if (!prompts_.empty() && !random_.One(6)) {
      const auto recent = std::min<std::size_t>(prompts_.size(), 24);
      tokens = prompts_[prompts_.size() - 1 - random_.Below(recent)];
      if (random_.One(3))
        tokens.resize(1 + random_.Below(tokens.size()));
      if (random_.One(7))
        return tokens;
    } else {
      // Every cold conversation starts with one of two system prompts.
      const auto system = random_.Below(3);
      for (unsigned i = 0; system && i < 150 * system; ++i)
        tokens.push_back(1000 * system + i);
    }
    const auto more = 1 + random_.Below(random_.One(8) ? 900 : 160);
    for (std::uint64_t i = 0; i < more; ++i)
      tokens.push_back(random_.Below(3));
    if (tokens.size() > 3000)
      tokens.resize(3000);
    return tokens;
  }
  // The input identity changes at a fixed boundary, as an image span's does.
  InputIdentity Input(Rows rows) {
    if (variant_ == 0 || rows < 200)
      return InputIdentity(rows);
    return InputIdentity(rows, {std::uint8_t(variant_)}, {{200, {}}});
  }
  void Print(const char* what, const PrefixLookup& found) {
    Text line;
    line << what << int(found.reason) << found.candidates.size();
    for (const auto& c : found.candidates)
      line << c.entry.value << c.boundary
           << (c.checkpoint ? c.checkpoint->Id().value : 0)
           << (c.durable ? c.durable->Manifest().checkpoint.value : 0)
           << c.live.has_value() << c.transfer_bytes;
  }
  void Turn() {
    model_ = random_.One(5) ? 2 : 1;
    variant_ = random_.One(4) ? 1 + random_.Below(2) : 0;
    ++now_;
    const auto tokens = Prompt();
    const Rows stable =
        random_.One(3) ? random_.Below(tokens.size() + 1) : Rows{0};
    if (catalog_)
      catalog_->Reconcile();
    auto found = index_->Lookup(
        {{model_, 9}, tokens, Input(tokens.size()), stable, !random_.One(12)});
    Print("lookup", found);
    const auto common =
        index_->CommonPrefixTokens({{model_, 9}, tokens, Input(tokens.size())});
    Text() << "common" << common;
    Rows reused = 0;
    CheckpointId source;
    auto history = [&] {
      if (!found.selected || found.selected->live)
        return ExecutionHistory::Cold(*ledger_, kComponents, {model_, 9});
      reused = found.selected->boundary;
      if (found.selected->durable) {
        if (catalog_)
          catalog_->Touch(found.selected->durable->Manifest().checkpoint);
        return ExecutionHistory::RestoredUnshared(*ledger_, kComponents,
                                                  {model_, 9});
      }
      const auto& checkpoint = *found.selected->checkpoint;
      source = checkpoint.Id();
      policy_->Touch(source);
      return ExecutionHistory::Restored(*ledger_, checkpoint);
    }();
    found = {};
    // One to three captures, ascending, the last at the prompt's end.
    std::vector<Rows> boundaries{tokens.size()};
    for (int i = 0; i < 2; ++i)
      if (random_.One(2))
        boundaries.push_back(1 + random_.Below(tokens.size()));
    if (stable)
      boundaries.push_back(stable);
    std::ranges::sort(boundaries);
    const auto duplicates = std::ranges::unique(boundaries);
    boundaries.erase(duplicates.begin(), duplicates.end());
    std::vector<CheckpointId> mine;
    for (const auto boundary : boundaries)
      if (boundary >= reused)
        Admit(history, std::span(tokens).first(boundary), stable, source,
              reused, common, mine);
    prompts_.push_back(tokens);
  }
  void Admit(ExecutionHistory& history, std::span<const Token> tokens,
             Rows stable, CheckpointId source, Rows reused, Rows common,
             std::vector<CheckpointId>& mine) {
    RetentionRequest request;
    const auto input = Input(tokens.size());
    request.tokens = tokens;
    request.compatibility = {model_, 9};
    const auto identity = input.At(tokens.size());
    request.input.assign(identity.begin(), identity.end());
    request.purpose = tokens.size() == common && random_.One(2)
                          ? RetentionPurpose::kBranchPoint
                          : RetentionPurpose(random_.Below(3));
    request.stable = std::min<Rows>(stable, tokens.size());
    request.source = source;
    request.preserve_source = !random_.One(3);
    request.new_payload_bytes =
        history.NewPayloadBytes(Positions(tokens.size()));
    if (random_.One(2))
      request.protected_checkpoints = mine;
    request.reused = reused != 0;
    request.reused_tokens = reused;
    request.turn = random_.One(9) ? 0 : ++turn_;
    request.persistable = !random_.One(8);
    request.supersedes_prefixes = catalog_ && random_.One(5);
    const auto purpose = random_.One(3) ? CheckpointPurpose::kGenerated
                                        : CheckpointPurpose(random_.Below(4));
    request.optional_frontier =
        purpose == CheckpointPurpose::kGenerated && random_.One(3);
    if (random_.One(8))
      request.returns_memory = [](const Checkpoint& checkpoint) {
        return checkpoint.Id().value % 3 != 0;
      };
    std::shared_ptr<const Checkpoint> captured;
    const bool admitted = policy_->Admit(request, [&] {
      captured =
          history.Capture({tokens, input, Positions(tokens.size()), purpose, 3},
                          [&](const PayloadRequest& r) { return Copy(r); });
      return captured;
    });
    Text() << "admit" << tokens.size() << int(request.purpose) << admitted;
    if (!admitted)
      return;
    mine.push_back(captured->Id());
    Text() << "admitted" << captured->Id().value
           << policy_->Rank(captured->Id())
           << policy_->IsUnusedFrontier(captured->Id());
    candidates_.push_back(captured);
    if (candidates_.size() > 12)
      candidates_.erase(candidates_.begin());
    weak_.push_back(captured);
  }
  Payload Copy(const PayloadRequest& r) {
    auto pool =
        ledger_->Reserve(ResourceCategory::kBackingFree, r.bytes).Convert();
    auto charge = pool.ReserveBacking(r.category).Convert();
    auto bytes = std::make_shared<Bytes>(r.bytes);
    Random content{r.component.value * 1000003ULL + r.first * 31 + r.end};
    for (auto& byte : *bytes)
      byte = std::uint8_t(content.Next());
    return Payload::Committed(std::move(charge), bytes);
  }
  void Query() {
    const auto tokens = Prompt();
    const PrefixQuery query{{model_, 9}, tokens, Input(tokens.size())};
    Text() << "query" << index_->CachedPrefixTokens(query)
           << index_->CommonPrefixTokens(query)
           << index_->HasCheckpoint(query, random_.Below(tokens.size() + 1));
    const auto unknown = index_->Lookup({{7}, tokens, Input(tokens.size())});
    Text() << "unknown" << int(unknown.reason);
  }
  void Live() {
    if (lives_.size() > 3 || (!lives_.empty() && random_.One(3))) {
      const auto at = random_.Below(lives_.size());
      if (random_.One(2)) {
        index_->SetLiveAvailable(lives_[at], false);
        Text() << "live_unavailable" << lives_[at].value;
        return;
      }
      index_->Erase(lives_[at]);
      lives_.erase(lives_.begin() + std::ptrdiff_t(at));
      return;
    }
    auto tokens = Prompt();
    const auto rows = tokens.size();
    lives_.push_back(index_->Insert(LiveFrontier{{{random_.Below(4)}, turn_},
                                                 std::move(tokens),
                                                 {model_, 9},
                                                 {},
                                                 Positions(rows)}));
    Text() << "live" << lives_.back().value << rows;
  }
  std::shared_ptr<const Checkpoint> Any() {
    std::erase_if(weak_, [](const auto& w) { return w.expired(); });
    return weak_.empty() ? nullptr : weak_[random_.Below(weak_.size())].lock();
  }
  void Pin() {
    if (!pins_.empty() && random_.One(2)) {
      pins_.erase(pins_.begin());
      return;
    }
    if (const auto checkpoint = Any()) {
      pins_.push_back(checkpoint->Components()[2]
                          .private_state->CommittedCharge()
                          .PinPersistence());
      Text() << "pin" << checkpoint->Id().value;
    }
  }
  void Remove() {
    // Readers of evicted checkpoints go first, so removal frees memory.
    candidates_.clear();
    if (const auto checkpoint = Any())
      Text() << "remove" << checkpoint->Id().value
             << Outcome([&] { policy_->Remove(checkpoint->Id()); });
  }
  void Reclaim() {
    const auto tokens = Prompt();
    RetentionRequest request;
    request.tokens = tokens;
    request.compatibility = {model_, 9};
    request.purpose = RetentionPurpose(random_.Below(4));
    request.preserve_source = false;
    request.supersedes_prefixes = random_.One(2);
    Text() << "reclaim" << policy_->Reclaim(request);
  }
  void Availability() {
    const auto tokens =
        prompts_.empty() ? std::vector<Token>{} : prompts_.back();
    const auto found =
        index_->Lookup({{model_, 9}, tokens, Input(tokens.size())});
    for (const auto& c : found.candidates)
      if (c.checkpoint && !c.durable) {
        index_->SetAvailability(
            c.entry, {{{1}, true, false}, {{3}, random_.One(2), false}});
        Text() << "availability" << c.entry.value;
        break;
      }
  }
  void Generated() {
    index_->VisitGenerated({model_, 9}, [](auto tokens, auto input) {
      std::uint64_t sum = 0;
      for (const auto token : tokens)
        sum = sum * 31 + token;
      Text() << "generated" << tokens.size() << sum << input.size();
    });
  }
  void Publish() {
    const auto checkpoint = Any();
    if (!checkpoint || catalog_->Find(checkpoint->Id()))
      return;
    ++now_;
    DiskManifest manifest;
    manifest.checkpoint = checkpoint->Id();
    manifest.lineage = checkpoint->Lineage();
    manifest.purpose = checkpoint->Purpose();
    manifest.rank = checkpoint->Rank();
    manifest.compatibility[0] = checkpoint->Compatibility()[0];
    manifest.input = checkpoint->Input();
    manifest.tokens.assign(checkpoint->Tokens().begin(),
                           checkpoint->Tokens().end());
    std::vector<DiskWriteBuffer> buffers;
    const auto add = [&](const Payload& payload, bool is_private,
                         DiskFileId id) {
      const auto owner = std::static_pointer_cast<const Bytes>(payload.Owner());
      buffers.push_back({is_private, id, *owner});
      return DiskPayload{id, owner->size(), DiskChecksum(*owner)};
    };
    for (const auto& c : checkpoint->Components()) {
      DiskComponent component{c.descriptor, c.position, {}, {}, {}};
      for (const auto& chunk : c.chunks)
        component.chunks.push_back(
            add(chunk.Storage(), false, File(1, chunk.Id().value)));
      if (c.tail)
        component.tail =
            add(*c.tail, true,
                File(2, checkpoint->Id().value, c.descriptor.id.value));
      if (c.private_state)
        component.private_state =
            add(*c.private_state, true,
                File(3, checkpoint->Id().value, c.descriptor.id.value));
      manifest.components.push_back(std::move(component));
    }
    const auto id = checkpoint->Id();
    std::string result;
    while (true) {
      result = Outcome([&] {
        if (random_.One(2)) {
          store_->Publish(File(4, id.value), manifest, buffers);
          return;
        }
        std::vector<DiskWriteSource> sources;
        for (const auto& buffer : buffers)
          sources.push_back(
              {buffer.private_file, buffer.file, buffer.bytes.size(),
               [bytes = buffer.bytes](std::uint64_t at,
                                      std::span<std::uint8_t> out) {
                 std::ranges::copy(bytes.subspan(at, out.size()), out.begin());
               }});
        Bytes staging(1000);
        (void)store_->PublishStream(File(4, id.value), manifest, sources,
                                    staging);
      });
      if (result != "disk_capacity" || !EvictOne(&manifest))
        break;
    }
    Text() << "publish" << id.value << result;
    if (result != "ok")
      return;
    catalog_->Track(id, Evicted("track"));
    const auto description = catalog_->Find(id);
    if (!description)
      return;
    bool attached = false;
    const auto found = index_->Lookup(
        {checkpoint->Compatibility(), checkpoint->Tokens(),
         InputIdentity(checkpoint->Boundary(), checkpoint->Input())});
    for (const auto& c : found.candidates)
      if (c.checkpoint == checkpoint) {
        index_->AttachDurable(c.entry, description);
        attached = true;
      }
    if (!attached)
      (void)index_->Insert(checkpoint->Compatibility(), description);
    Text() << "tracked_index" << attached
           << index_->HasDurableCopy(*checkpoint);
    store_->ReleaseTokens(id);
  }
  std::optional<DiskManifest> AnyManifest() {
    const auto entries = store_->Entries();
    if (entries.empty())
      return {};
    // Publication order differs from the recovered one: choose by id.
    std::vector<const DurableEntry*> sorted;
    for (const auto& entry : entries)
      sorted.push_back(&entry);
    std::ranges::sort(sorted, {}, [](const auto* entry) {
      return entry->Manifest().checkpoint.value;
    });
    return sorted[random_.Below(sorted.size())]->Manifest();
  }
  void Maintain() {
    const auto kind = random_.Below(4);
    if (kind == 0) {
      if (const auto manifest = AnyManifest()) {
        const auto& c = manifest->components[random_.One(2) ? 0 : 2];
        const bool is_private = c.chunks.empty();
        if (is_private && !c.private_state)
          return;
        Text() << "invalidate" << manifest->checkpoint.value << is_private;
        catalog_->Invalidate(is_private, is_private ? c.private_state->file
                                                    : c.chunks.back().file);
      }
    } else if (kind == 1) {
      Text() << "reclaim_invalid" << catalog_->ReclaimInvalid();
    } else if (kind == 2) {
      Text() << "expired"
             << catalog_->RetireUnusedFor(
                    std::chrono::seconds(20 + random_.Below(60)),
                    Evicted("age"));
    } else {
      Text() << "flush" << catalog_->FlushUses();
    }
  }
  void Evict() {
    // A reader pins one checkpoint against the retirement.
    const auto manifest = AnyManifest();
    DiskReadPin pin;
    if (manifest)
      pin = store_->Pin(manifest->checkpoint);
    Text() << "evict" << EvictOne(nullptr);
  }
  void Restore() {
    const auto manifest = AnyManifest();
    if (!manifest)
      return;
    auto snapshot = store_->Open(manifest->checkpoint);
    if (!snapshot) {
      Text() << "restore_missing" << manifest->checkpoint.value;
      return;
    }
    Bytes staging(777);
    std::uint64_t sum = 0;
    const auto result = Outcome([&] {
      const auto read = [&](bool is_private, const DiskPayload& payload) {
        (void)store_->ReadPayload(
            *snapshot, is_private, payload, staging,
            [&](std::uint64_t, std::span<const std::uint8_t> piece) {
              sum = DiskChecksum(piece, sum);
            });
      };
      for (const auto& c : manifest->components) {
        for (const auto& chunk : c.chunks)
          read(false, chunk);
        for (const auto& payload : {c.tail, c.private_state})
          if (payload)
            read(true, *payload);
      }
    });
    Text() << "restore" << manifest->checkpoint.value << result << sum;
    catalog_->Touch(manifest->checkpoint);
  }

  Random random_;
  std::size_t ram_, records_;
  std::optional<fs::path> directory_;
  DiskTokenStorage storage_;
  Events events_;
  // 2100-01-01: file times are older than the script's clock on any machine.
  std::int64_t now_{4102444800};
  std::uint8_t model_{1};
  unsigned variant_{}, step_{};
  std::uint64_t turn_{};
  std::unique_ptr<ResourceLedger> ledger_;
  std::unique_ptr<PrefixIndex> index_;
  std::unique_ptr<DiskStore> store_;
  std::unique_ptr<DiskCatalog> catalog_;
  std::unique_ptr<RetentionPolicy> policy_;
  std::vector<std::vector<Token>> prompts_;
  std::vector<std::shared_ptr<const Checkpoint>> candidates_;
  std::vector<std::weak_ptr<const Checkpoint>> weak_;
  std::vector<PersistencePin> pins_;
  std::vector<IndexEntryId> lives_;
};

// The managed files of a small cache: relative path to contents.
using Files = std::map<std::string, Bytes>;
Files ReadFiles(const fs::path& root) {
  Files files;
  for (const auto& entry : fs::recursive_directory_iterator(root)) {
    if (!entry.is_regular_file())
      continue;
    std::ifstream in(entry.path(), std::ios::binary);
    files[fs::relative(entry.path(), root).generic_string()] =
        Bytes(std::istreambuf_iterator<char>(in), {});
  }
  return files;
}
void WriteFiles(const fs::path& root, const Files& files) {
  for (const auto& [name, bytes] : files) {
    fs::create_directories((root / name).parent_path());
    std::ofstream out(root / name, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()),
              std::streamsize(bytes.size()));
  }
}
constexpr ResourceLimits kDiskLimits{1 << 26, 1 << 26, 1 << 26, 1 << 26};
// Checkpoint n of two conversations: 1, 2 and 3 share chunks, 4 stands alone.
DiskManifest SmallManifest(std::uint64_t n, std::vector<DiskWriteBuffer>& out,
                           std::vector<Bytes>& storage) {
  const bool alone = n == 4;
  const Rows rows = alone ? 40 : 64 * n;
  DiskManifest manifest;
  manifest.checkpoint = {n};
  manifest.lineage = {alone ? 2U : 1U};
  manifest.compatibility[0] = 1;
  manifest.input = alone ? Identity{5, 6} : Identity{};
  for (Rows i = 0; i < rows; ++i)
    manifest.tokens.push_back(Token(alone ? 9000 + i : i));
  const auto add = [&](bool is_private, DiskFileId file, std::size_t size) {
    Random content{file[0] * 7919ULL + size};
    Bytes bytes(size);
    for (auto& byte : bytes)
      byte = std::uint8_t(content.Next());
    storage.push_back(std::move(bytes));
    out.push_back({is_private, file, storage.back()});
    return DiskPayload{file, size, DiskChecksum(storage.back())};
  };
  DiskComponent append{kComponents[0], {{1}, rows}, {}, {}, {}};
  for (Rows first = 0; first + 64 <= rows; first += 64)
    append.chunks.push_back(add(false, File(1, first + 1), 64 * 4));
  if (rows % 64)
    append.tail = add(true, File(2, n), rows % 64 * 4);
  manifest.components.push_back(std::move(append));
  manifest.components.push_back(
      {kComponents[2], {{3}, rows}, {}, {}, add(true, File(3, n), 2048)});
  return manifest;
}
void PublishSmall(DiskStore& store, std::uint64_t n) {
  std::vector<DiskWriteBuffer> buffers;
  std::vector<Bytes> storage;
  storage.reserve(16);
  const auto manifest = SmallManifest(n, buffers, storage);
  store.Publish(File(4, n), manifest, buffers);
}
// Opens a directory in any condition and records everything a server sees.
void Inspect(const std::string& name, const fs::path& root) {
  std::map<std::string, std::string> lines;
  const auto opened = Outcome([&] {
    ResourceLedger ledger(kDiskLimits);
    DiskStore store(ledger, root, 1 << 20);
    const auto stats = store.Stats();
    Text() << name << "stats" << stats.managed_bytes << stats.rejected_manifests
           << stats.dependency_references << stats.distinct_dependency_files;
    std::vector<std::uint64_t> ids;
    for (const auto& entry : store.Entries())
      ids.push_back(entry.Manifest().checkpoint.value);
    std::ranges::sort(ids);
    for (const auto id : ids) {
      const auto history = store.UseHistory({id});
      Text() << name << "use" << id << history.last_used
             << history.admitted_bytes << history.reused_at.value_or(~0ULL);
      auto snapshot = store.Open({id});
      if (!snapshot) {
        Text() << name << "unavailable" << id;
        continue;
      }
      Bytes staging(300);
      std::uint64_t sum = 0;
      const auto result = Outcome([&] {
        const auto read = [&](bool is_private, const DiskPayload& payload) {
          (void)store.ReadPayload(
              *snapshot, is_private, payload, staging,
              [&](std::uint64_t, std::span<const std::uint8_t> piece) {
                sum = DiskChecksum(piece, sum);
              });
        };
        for (const auto& c : snapshot->Manifest().components) {
          for (const auto& chunk : c.chunks)
            read(false, chunk);
          for (const auto& payload : {c.tail, c.private_state})
            if (payload)
              read(true, *payload);
        }
      });
      // Bytes delivered before a failure are never executed.
      Text() << name << "read" << id << result << (result == "ok" ? sum : 0);
    }
    Text() << name << "early_publish"
           << Outcome([&] { PublishSmall(store, 7); });
    store.ReclaimOrphans();
    Text() << name << "reclaim" << Outcome([&] { store.WaitForReclamation(); });
    Text() << name << "publish" << Outcome([&] { PublishSmall(store, 5); })
           << store.Stats().managed_bytes;
  });
  Text() << name << "open" << opened;
  for (const auto& [file, bytes] : ReadFiles(root))
    Text() << name << "file" << file << DiskChecksum(bytes, bytes.size());
}
Files SmallCache(const fs::path& root) {
  {
    ResourceLedger ledger(kDiskLimits);
    DiskStore store(ledger, root, 1 << 20);
    for (std::uint64_t n = 1; n <= 4; ++n)
      PublishSmall(store, n);
    for (std::uint64_t n = 1; n <= 3; ++n)
      (void)store.TryRecordUse(
          {n}, DiskUseHistory{n * 10, 5000,
                              n == 2 ? std::optional(4000ULL) : std::nullopt,
                              4102444800});
  }
  return ReadFiles(root);
}
void BrokenFiles() {
  recording.Begin("broken");
  const TemporaryDirectory directory("gufo-cache-recording");
  const auto files = SmallCache(directory.path() / "source");
  for (const auto& [name, bytes] : files)
    Text() << "source" << name << DiskChecksum(bytes, bytes.size());
  std::size_t count = 0;
  const auto inspect =
      [&](const std::string& what, const Files& broken,
          const std::function<void(const fs::path&)>& more = {}) {
        const auto root = directory.path() / std::to_string(count++);
        WriteFiles(root, broken);
        if (more)
          more(root);
        Inspect(what, root);
        fs::remove_all(root);
      };
  inspect("intact", files);
  std::vector<std::string> targets;
  std::map<std::string, unsigned> seen;
  for (const auto& [name, bytes] : files)
    if (!bytes.empty() && ++seen[fs::path(name).parent_path().string()] <= 2)
      targets.push_back(name);
  for (const auto& target : targets) {
    const auto size = files.at(target).size();
    const auto change = [&](const std::string& what, auto edit) {
      auto broken = files;
      edit(broken.at(target));
      inspect(target + ":" + what, broken);
    };
    for (const auto cut : {std::size_t{0}, std::size_t{1}, size / 2, size - 1})
      change("cut" + std::to_string(cut), [&](Bytes& b) { b.resize(cut); });
    change("longer", [](Bytes& b) { b.push_back(0); });
    Random random{size};
    for (unsigned i = 0; i < 12; ++i) {
      const auto bit = random.Below(size * 8);
      change("flip" + std::to_string(bit),
             [&](Bytes& b) { b[bit / 8] ^= 1U << (bit % 8); });
    }
    {
      auto missing = files;
      missing.erase(target);
      inspect(target + ":missing", missing);
    }
    inspect(target + ":directory", files, [&](const fs::path& root) {
      fs::remove(root / target);
      fs::create_directory(root / target);
    });
    inspect(target + ":linked", files, [&](const fs::path& root) {
      fs::create_hard_link(root / target, root / "other-link");
    });
    if (target.find("manifests/") == std::string::npos)
      continue;
    // Every early field changed under a valid checksum: magic, version,
    // identifiers and counts.
    for (std::size_t at = 0; at < std::min<std::size_t>(size - 8, 96); ++at)
      for (const int value : {0, 1, 3, 4, 255})
        change("field" + std::to_string(at) + "=" + std::to_string(value),
               [&](Bytes& b) {
                 b[at] = std::uint8_t(value);
                 const auto crc =
                     DiskChecksum(std::span(b).first(b.size() - 8));
                 for (unsigned i = 0; i < 8; ++i)
                   b[b.size() - 8 + i] = std::uint8_t(crc >> (8 * i));
               });
  }
  auto noise = files;
  noise["v2/tmp/" + DiskFileName(File(1, 999))] = {1, 2, 3};
  noise["v2/chunks/" + DiskFileName(File(1, 998))] = {1, 2, 3};
  noise["v2/chunks/readme.txt"] = {1};
  noise["v2/uses/" + DiskFileName(File(4, 997))] = {1};
  inspect("strangers", noise);
}
// The directory as it stands after each publication step, as a killed process
// leaves it, opened again.
void Interrupted() {
  recording.Begin("interrupted");
  const TemporaryDirectory directory("gufo-cache-recording");
  std::vector<std::pair<int, Files>> states;
  {
    const auto root = directory.path() / "source";
    (void)SmallCache(root);
    ResourceLedger ledger(kDiskLimits);
    DiskStore store(ledger, root, 1 << 20);
    store.SetCrashHook([&](DiskPublicationStep step) {
      states.emplace_back(int(step), ReadFiles(root));
    });
    PublishSmall(store, 6);
  }
  for (std::size_t i = 0; i < states.size(); ++i) {
    const auto root = directory.path() / std::to_string(i);
    WriteFiles(root, states[i].second);
    // Checkpoint 6 may be there or not; 1 to 4 always are.
    Inspect("step" + std::to_string(states[i].first), root);
  }
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2)
    return 2;
  try {
    recording.Begin("memory");
    Script(1, 700000, 128).Run(900);
    recording.Begin("records");
    Script(2, 4 << 20, 12).Run(500);
    recording.Begin("large");
    Script(3, 3 << 20, 128).Run(700);
    for (const auto storage :
         {DiskTokenStorage::kManifest, DiskTokenStorage::kSeparate}) {
      const auto name = storage == DiskTokenStorage::kManifest
                            ? std::string("disk")
                            : std::string("disk_separate");
      for (std::uint64_t seed = 1; seed <= 3; ++seed) {
        recording.Begin(name + std::to_string(seed));
        const TemporaryDirectory directory("gufo-cache-recording");
        Script(10 * seed + unsigned(storage), std::size_t{1500000} * seed,
               seed == 1 ? 20 : 128, directory.path(), storage)
            .Run(500);
      }
    }
    BrokenFiles();
    Interrupted();
  } catch (const std::exception& error) {
    std::cerr << "recording failed in " << recording.sections.back().name
              << ": " << error.what() << '\n';
    return 1;
  }
  const auto golden = recording.Golden();
  for (int i = 2; i < argc; ++i)
    if (std::string(argv[i]) == "--full" && i + 1 < argc) {
      std::ofstream out(argv[i + 1]);
      for (const auto& section : recording.sections) {
        out << "== " << section.name << '\n';
        for (const auto& line : section.lines)
          out << line << '\n';
      }
    } else if (std::string(argv[i]) == "--write") {
      std::ofstream(argv[1]) << golden;
      return 0;
    }
  std::ifstream in(argv[1]);
  const std::string expected(std::istreambuf_iterator<char>(in), {});
  if (golden == expected)
    return 0;
  std::istringstream a(expected), b(golden);
  std::string x, y;
  while (std::getline(a, x) && std::getline(b, y) && x == y) {
  }
  std::cerr << "cache decisions differ from the recording, first at: " << y
            << "\nrecorded: " << x << '\n';
  return 1;
}
