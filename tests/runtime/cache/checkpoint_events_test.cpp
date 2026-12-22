// The --cache-events log: keyed content ids, the per-tier listing, parents,
// the bounded ring with replay and lag, subscriber slots and the key file.
#include "src/runtime/cache/checkpoint_events.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "src/platform/os/fs.hpp"

namespace {
using namespace gufo::cache;

constexpr auto kRam = CheckpointTier::kRam;
constexpr auto kDisk = CheckpointTier::kDisk;

ContentKey Key(std::uint8_t seed) {
  ContentKey key{};
  key.fill(seed);
  return key;
}

CompatibilityDigest Partition(std::uint8_t seed) {
  CompatibilityDigest digest{};
  digest.fill(seed);
  return digest;
}

struct Prompt {
  std::vector<Token> tokens;
  std::vector<std::uint8_t> input;
  CheckpointPurpose purpose{CheckpointPurpose::kPrompt};
  CompatibilityDigest partition{Partition(1)};
  CheckpointFacts Facts(std::uint64_t bytes = 100) const {
    return {partition, tokens, input, purpose, bytes, 0};
  }
};

std::vector<Token> Tokens(std::size_t count, Token first = 1) {
  std::vector<Token> tokens(count);
  for (std::size_t i = 0; i < count; ++i)
    tokens[i] = first + static_cast<Token>(i);
  return tokens;
}

const CheckpointEventLog::Entry* Find(
    const CheckpointEventLog::Listing& listing, const ContentId& id,
    CheckpointTier tier) {
  for (const auto& entry : listing.entries)
    if (entry.id == id && entry.tier == tier)
      return &entry;
  return nullptr;
}

void IdsAreContentDerivedAndKeyed() {
  auto log = std::make_shared<CheckpointEventLog>();
  CheckpointEventSource source(log, Key(7));
  Prompt prompt{Tokens(64)};
  const auto id = source.IdOf(prompt.Facts());
  // Not the internal id, not the tier, not the bytes.
  assert(source.IdOf(prompt.Facts(5)) == id);
  CheckpointEventSource same_key(log, Key(7));
  assert(same_key.IdOf(prompt.Facts()) == id);
  CheckpointEventSource other_key(log, Key(8));
  assert(other_key.IdOf(prompt.Facts()) != id);
  // Every term of the content changes it.
  auto changed = prompt;
  changed.tokens.back() += 1;
  assert(source.IdOf(changed.Facts()) != id);
  changed = prompt;
  changed.tokens.pop_back();
  assert(source.IdOf(changed.Facts()) != id);
  changed = prompt;
  changed.input = {1, 2, 3};
  assert(source.IdOf(changed.Facts()) != id);
  changed = prompt;
  changed.purpose = CheckpointPurpose::kGenerated;
  assert(source.IdOf(changed.Facts()) != id);
  changed = prompt;
  changed.partition = Partition(2);
  assert(source.IdOf(changed.Facts()) != id);
}

void OneContentInBothTiers() {
  auto log = std::make_shared<CheckpointEventLog>();
  CheckpointEventSource source(log, Key(1));
  Prompt prompt{Tokens(32)};
  const auto id = source.IdOf(prompt.Facts());
  // RAM capture 10, its write-through publication 10 on disk, and a later
  // RAM recapture 11 of the same content: one id, a RAM and a disk entry.
  source.Stored(kRam, 10, prompt.Facts(300));
  source.Stored(kDisk, 10, prompt.Facts(200));
  source.Stored(kRam, 11, prompt.Facts(300));
  source.Stored(kRam, 11, prompt.Facts(300));  // repeated report: ignored
  auto listing = log->List();
  assert(listing.sequence == 2 && listing.entries.size() == 2);
  assert(Find(listing, id, kRam)->bytes == 300);
  assert(Find(listing, id, kDisk)->bytes == 200);
  assert(Find(listing, id, kRam)->depth == 32);
  assert(Find(listing, id, kRam)->last_used_at > 0);
  // RAM loses one holder: no event until the other goes.
  source.Removed(kRam, 10, "byte_capacity");
  assert(log->Sequence() == 2);
  source.Removed(kRam, 11, "byte_capacity");
  source.Removed(kRam, 11, "byte_capacity");  // unknown now: ignored
  listing = log->List();
  assert(listing.sequence == 3 && listing.entries.size() == 1);
  assert(!Find(listing, id, kRam) && Find(listing, id, kDisk));
  const auto batch = log->Since(0, 10);
  assert(!batch.lagged && batch.events.size() == 3 && batch.sequence == 3);
  assert(batch.events[0].kind == CheckpointEventKind::kStored &&
         batch.events[0].tier == kRam && batch.events[0].sequence == 1);
  assert(batch.events[1].tier == kDisk && batch.events[1].bytes == 200);
  assert(batch.events[2].kind == CheckpointEventKind::kRemoved &&
         batch.events[2].tier == kRam &&
         std::string(batch.events[2].reason) == "byte_capacity");
  // Touch stamps last use without an event.
  source.Touched(kDisk, 10, 4'000'000'000);
  assert(log->Sequence() == 3);
  assert(log->List().entries[0].last_used_at == 4'000'000'000);
}

void ParentIsNearestRetainedAncestor() {
  auto log = std::make_shared<CheckpointEventLog>();
  CheckpointEventSource source(log, Key(1));
  const auto all = Tokens(300);
  const auto prefix = [&](std::size_t n) {
    return Prompt{{all.begin(), all.begin() + static_cast<long>(n)}};
  };
  const auto a = prefix(100), b = prefix(200), c = prefix(300);
  source.Stored(kDisk, 1, a.Facts());
  source.Stored(kRam, 2, b.Facts());
  // Not an ancestor: same depth range, other tokens.
  Prompt other{Tokens(150, 1000)};
  source.Stored(kRam, 3, other.Facts());
  // Not in its partition.
  auto foreign = prefix(250);
  foreign.partition = Partition(9);
  source.Stored(kRam, 4, foreign.Facts());
  source.Stored(kRam, 5, c.Facts());
  const auto ida = source.IdOf(a.Facts()), idb = source.IdOf(b.Facts()),
             idc = source.IdOf(c.Facts());
  auto listing = log->List();
  assert(!Find(listing, ida, kDisk)->parent);
  assert(Find(listing, idb, kRam)->parent == ida);
  assert(Find(listing, idc, kRam)->parent == idb);
  assert(!Find(listing, source.IdOf(other.Facts()), kRam)->parent);
  assert(!Find(listing, source.IdOf(foreign.Facts()), kRam)->parent);
  // Deepest first.
  assert(listing.entries.front().depth == 300);
  // The middle content leaves every tier: its child links to its parent.
  source.Removed(kRam, 2, "record_capacity");
  listing = log->List();
  assert(Find(listing, idc, kRam)->parent == ida);
  // A checkpoint with an input identity links only to an ancestor with none
  // or with the same one.
  auto image = prefix(280);
  image.input = {4, 2};
  source.Stored(kRam, 6, image.Facts());
  const auto idi = source.IdOf(image.Facts());
  assert(Find(log->List(), idi, kRam)->parent == ida);
  auto deeper = c;
  deeper.tokens.push_back(7);
  deeper.input = {4, 3};
  source.Stored(kRam, 7, deeper.Facts());
  // c has no input identity, so it may precede the image; idi has another.
  assert(Find(log->List(), source.IdOf(deeper.Facts()), kRam)->parent == idc);
}

// What a subscriber keeps: the documented rules applied to each event.
class Copy {
public:
  void Follow(const CheckpointEventLog& log) {
    const auto batch = log.Since(sequence_, SIZE_MAX);
    assert(!batch.lagged);
    for (const auto& event : batch.events) {
      auto& entry = entries_[event.id];
      const auto tier = static_cast<std::size_t>(event.tier);
      if (event.kind == CheckpointEventKind::kStored) {
        entry.tiers.at(tier) = true;
        entry.parent = event.parent;
        if (event.children)
          for (const auto& child : *event.children)
            entries_.at(child).parent = event.id;
        continue;
      }
      assert(event.kind == CheckpointEventKind::kRemoved);
      entry.tiers.at(tier) = false;
      if (entry.tiers[0] || entry.tiers[1])
        continue;
      const auto parent = entry.parent;
      entries_.erase(event.id);
      for (auto& [id, other] : entries_)
        if (other.parent == event.id)
          other.parent = parent;
    }
    sequence_ = batch.sequence;
    // The same content, tiers and parents as the listing.
    const auto listing = log.List();
    std::size_t listed = 0;
    for (const auto& [id, entry] : entries_)
      for (const auto tier : {kRam, kDisk})
        if (entry.tiers.at(static_cast<std::size_t>(tier))) {
          const auto* match = Find(listing, id, tier);
          assert(match && match->parent == entry.parent);
          ++listed;
        }
    assert(listed == listing.entries.size());
  }

private:
  struct Entry {
    std::array<bool, 2> tiers{};
    std::optional<ContentId> parent;
  };
  std::map<ContentId, Entry> entries_;
  std::uint64_t sequence_{};
};

Prompt Prefix(const std::vector<Token>& all, std::size_t count) {
  return {{all.begin(), all.begin() + static_cast<std::ptrdiff_t>(count)}};
}

void ReturningContentTakesItsChildrenBack() {
  auto log = std::make_shared<CheckpointEventLog>();
  CheckpointEventSource source(log, Key(1));
  Copy copy;
  const auto all = Tokens(400);
  const auto a = Prefix(all, 100), b = Prefix(all, 200), c = Prefix(all, 300),
             d = Prefix(all, 400);
  const auto ida = source.IdOf(a.Facts()), idb = source.IdOf(b.Facts()),
             idc = source.IdOf(c.Facts()), idd = source.IdOf(d.Facts());
  const auto parent = [&](const ContentId& id, CheckpointTier tier = kRam) {
    const auto listing = log->List();
    return Find(listing, id, tier)->parent;
  };
  source.Stored(kRam, 1, a.Facts());
  source.Stored(kRam, 2, b.Facts());
  source.Stored(kRam, 3, c.Facts());
  copy.Follow(*log);
  // An exact replacement: the record goes, then its successor arrives.
  source.Removed(kRam, 2, "replaced");
  copy.Follow(*log);
  assert(parent(idc) == ida);
  source.Stored(kRam, 4, b.Facts());
  copy.Follow(*log);
  assert(parent(idb) == ida && parent(idc) == idb);
  const auto last = log->Since(log->Sequence() - 1, 1).events.at(0);
  assert(last.parent == ida && last.children &&
         *last.children == std::vector<ContentId>{idc});
  // A demotion reaches the disk after leaving RAM, here with the middle two
  // in the other order.
  source.Removed(kRam, 4, "byte_capacity");
  source.Removed(kRam, 3, "byte_capacity");
  source.Stored(kDisk, 3, c.Facts());
  copy.Follow(*log);
  assert(parent(idc, kDisk) == ida);
  source.Stored(kDisk, 4, b.Facts());
  copy.Follow(*log);
  assert(parent(idc, kDisk) == idb);
  // A content stored while its nearest ancestor is away finds it later.
  source.Removed(kDisk, 3, "evicted");
  source.Stored(kRam, 5, d.Facts());
  copy.Follow(*log);
  assert(parent(idd) == idb);
  source.Stored(kRam, 6, c.Facts());
  copy.Follow(*log);
  assert(parent(idd) == idc);
  // A second tier for a content changes no link.
  source.Stored(kDisk, 6, c.Facts());
  assert(!log->Since(log->Sequence() - 1, 1).events.at(0).children);
  source.Removed(kRam, 6, "byte_capacity");
  copy.Follow(*log);
  assert(parent(idd) == idc);
  // A replacement under another purpose takes the children over.
  source.Removed(kDisk, 6, "replaced");
  auto learned = c;
  learned.purpose = CheckpointPurpose::kLearned;
  source.Stored(kDisk, 7, learned.Facts());
  copy.Follow(*log);
  assert(parent(idd) == source.IdOf(learned.Facts()));
}

// A checkpoint stored with its request's input identities finds the parent
// before an image it added; a different earlier image is no ancestor.
void ParentsMatchInputsAtTheirBoundary() {
  auto log = std::make_shared<CheckpointEventLog>();
  CheckpointEventSource source(log, Key(1));
  const auto all = Tokens(500);
  const auto parent = [&](const Prompt& prompt) {
    const auto listing = log->List();
    return Find(listing, source.IdOf(prompt.Facts()), kRam)->parent;
  };
  std::uint64_t next = 0;
  // Images start at 150 and 350: the text before the first, the first, both.
  const auto store = [&](const Prompt& prompt, std::uint8_t first) {
    const std::vector<std::uint8_t> one{first};
    auto facts = prompt.Facts();
    facts.input_at = [&](Rows count) -> std::span<const std::uint8_t> {
      if (count <= 150)
        return {};
      return count <= 350 ? std::span(one) : std::span(prompt.input);
    };
    source.Stored(kRam, ++next, facts);
  };
  const auto a = Prefix(all, 100);
  auto b = Prefix(all, 200), c = Prefix(all, 300), d = Prefix(all, 400);
  b.input = c.input = {1};
  d.input = {1, 2};
  source.Stored(kRam, ++next, a.Facts());
  store(b, 1);
  // The image after the parent's boundary.
  assert(parent(b) == source.IdOf(a.Facts()));
  store(c, 1);
  assert(parent(c) == source.IdOf(b.Facts()));
  store(d, 1);
  assert(parent(d) == source.IdOf(c.Facts()));
  // Another first image under the same tokens: only the text is shared.
  auto e = Prefix(all, 450);
  e.input = {9, 2};
  store(e, 9);
  assert(parent(e) == source.IdOf(a.Facts()));
  // The same two images again.
  auto f = Prefix(all, 500);
  f.input = d.input;
  store(f, 1);
  assert(parent(f) == source.IdOf(d.Facts()));
  // Leaving for the disk, whose records carry no other boundary, keeps it.
  source.Removed(kRam, 4, "byte_capacity");
  source.Stored(kDisk, 4, d.Facts());
  const auto listing = log->List();
  assert(Find(listing, source.IdOf(d.Facts()), kDisk)->parent ==
         source.IdOf(c.Facts()));
}

void LateShorterPrefixIsNotAParent() {
  auto log = std::make_shared<CheckpointEventLog>();
  CheckpointEventSource source(log, Key(1));
  Copy copy;
  const auto all = Tokens(300);
  const auto a = Prefix(all, 100), b = Prefix(all, 200), c = Prefix(all, 300);
  source.Stored(kRam, 1, a.Facts());
  source.Stored(kRam, 3, c.Facts());
  source.Stored(kRam, 2, b.Facts());
  copy.Follow(*log);
  const auto ida = source.IdOf(a.Facts()), idb = source.IdOf(b.Facts()),
             idc = source.IdOf(c.Facts());
  // The documented contract: c keeps the nearest ancestor of when it came.
  auto listing = log->List();
  assert(Find(listing, idb, kRam)->parent == ida);
  assert(Find(listing, idc, kRam)->parent == ida);
  // Storing c again looks again.
  source.Removed(kRam, 3, "replaced");
  source.Stored(kRam, 4, c.Facts());
  copy.Follow(*log);
  listing = log->List();
  assert(Find(listing, idc, kRam)->parent == idb);
}

// Random stores and removals over a few branching conversations, more than
// the remembered contents: a subscriber's copy equals the listing at every
// step, and every parent is a strict prefix.
void CopiesFollowRandomHistories() {
  std::mt19937 random(2292);
  const auto pick = [&](std::size_t n) { return random() % n; };
  auto log = std::make_shared<CheckpointEventLog>(1 << 16);
  CheckpointEventSource source(log, Key(1));
  Copy copy;
  std::vector<Prompt> prompts;
  std::map<ContentId, std::size_t> index;
  for (Token branch = 0; branch < 4; ++branch)
    for (std::size_t depth = 1; depth <= 200; ++depth) {
      Prompt prompt{Tokens(depth)};
      for (std::size_t i = 60 + 10 * branch; i < depth; ++i)
        prompt.tokens[i] += 1000 * (branch + 1);
      if (depth % 7 == 0)
        prompt.purpose = CheckpointPurpose::kLearned;
      index.emplace(source.IdOf(prompt.Facts()), prompts.size());
      prompts.push_back(std::move(prompt));
    }
  std::map<std::uint64_t, std::pair<CheckpointTier, std::size_t>> held;
  std::uint64_t next = 0;
  for (int step = 0; step < 6000; ++step) {
    // Phases of filling and draining.
    if (held.empty() || pick(100) < ((step / 1000) % 2 ? 30U : 70U)) {
      const auto tier = pick(2) ? kRam : kDisk;
      const auto which = pick(prompts.size());
      held.emplace(++next, std::pair{tier, which});
      source.Stored(tier, next, prompts[which].Facts());
    } else {
      const auto it = std::next(held.begin(),
                                static_cast<std::ptrdiff_t>(pick(held.size())));
      source.Removed(it->second.first, it->first, "byte_capacity");
      held.erase(it);
    }
    if (step % 10 == 0)
      copy.Follow(*log);
  }
  copy.Follow(*log);
  for (const auto& entry : log->List().entries)
    if (entry.parent) {
      const auto& child = prompts.at(index.at(entry.id)).tokens;
      const auto& parent = prompts.at(index.at(*entry.parent)).tokens;
      assert(parent.size() < child.size() &&
             std::equal(parent.begin(), parent.end(), child.begin()));
    }
}

void FormerContentsAreBounded() {
  auto log = std::make_shared<CheckpointEventLog>(1 << 16);
  CheckpointEventSource source(log, Key(1));
  Copy copy;
  const auto all = Tokens(300);
  const auto a = Prefix(all, 100), b = Prefix(all, 200), c = Prefix(all, 300);
  source.Stored(kRam, 1, a.Facts());
  source.Stored(kRam, 2, b.Facts());
  source.Stored(kRam, 3, c.Facts());
  source.Removed(kRam, 2, "byte_capacity");
  // Enough others leave for b to be forgotten; c keeps a as its parent.
  for (std::uint64_t i = 0; i < 2 * CheckpointEventLog::kFormerContents; ++i) {
    source.Stored(kRam, 10 + i,
                  Prompt{Tokens(4, static_cast<Token>(1000 + 4 * i))}.Facts());
    source.Removed(kRam, 10 + i, "byte_capacity");
  }
  source.Stored(kRam, 4, b.Facts());
  copy.Follow(*log);
  const auto listing = log->List();
  assert(listing.entries.size() == 3);
  assert(Find(listing, source.IdOf(c.Facts()), kRam)->parent ==
         source.IdOf(a.Facts()));
}

void RingReplaysAndLags() {
  auto log = std::make_shared<CheckpointEventLog>(4, 2);
  CheckpointEventSource source(log, Key(1));
  for (std::uint64_t i = 0; i < 6; ++i)
    source.Stored(kRam, i, Prompt{Tokens(8 + i)}.Facts());
  assert(log->Sequence() == 6);
  // The ring keeps 3..6.
  auto batch = log->Since(2, 10);
  assert(!batch.lagged && batch.events.size() == 4 &&
         batch.events.front().sequence == 3 && batch.sequence == 6);
  batch = log->Since(4, 1);
  assert(batch.events.size() == 1 && batch.events[0].sequence == 5 &&
         batch.sequence == 5);
  batch = log->Since(6, 10);
  assert(!batch.lagged && batch.events.empty() && batch.sequence == 6);
  // Older than the ring keeps: lagged, list again from the current sequence.
  batch = log->Since(1, 10);
  assert(batch.lagged && batch.events.empty() && batch.sequence == 6);
  // Newer than the log (another server's id): lagged as well.
  batch = log->Since(99, 10);
  assert(batch.lagged && batch.sequence == 6);
  // The listing still holds all six.
  assert(log->List().entries.size() == 6);
}

void WaitWakesOnEventAndClose() {
  auto log = std::make_shared<CheckpointEventLog>();
  CheckpointEventSource source(log, Key(1));
  const auto start = std::chrono::steady_clock::now();
  std::thread producer([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    source.Stored(kRam, 1, Prompt{Tokens(4)}.Facts());
  });
  log->Wait(0, std::chrono::seconds(10));
  producer.join();
  assert(log->Sequence() == 1);
  assert(std::chrono::steady_clock::now() - start < std::chrono::seconds(5));
  // Timeout without an event.
  log->Wait(1, std::chrono::milliseconds(5));
  log->Close();
  assert(log->Closed());
  log->Wait(1, std::chrono::seconds(10));
}

void SubscriberSlotsAreBounded() {
  CheckpointEventLog log(16, 2);
  auto first = log.Subscribe();
  auto second = log.Subscribe();
  assert(first && second && !log.Subscribe());
  {
    auto moved = std::move(*first);
    first.reset();
    assert(!log.Subscribe());
  }
  assert(log.Subscribe());
}

void SourceShutdownClearsItsCheckpoints() {
  auto log = std::make_shared<CheckpointEventLog>();
  CheckpointEventSource keeps(log, Key(2));
  keeps.Stored(kRam, 1, Prompt{Tokens(10, 50)}.Facts());
  {
    CheckpointEventSource source(log, Key(1));
    source.Stored(kRam, 1, Prompt{Tokens(10)}.Facts());
    source.Stored(kDisk, 1, Prompt{Tokens(20)}.Facts());
    assert(log->List().entries.size() == 3);
  }
  const auto listing = log->List();
  assert(listing.sequence == 4 && listing.entries.size() == 1);
  const auto batch = log->Since(3, 10);
  assert(batch.events.size() == 1 &&
         batch.events[0].kind == CheckpointEventKind::kCleared &&
         std::string(batch.events[0].reason) == "shutdown");
  // A source with nothing stored announces nothing.
  {
    CheckpointEventSource idle(log, Key(3));
  }
  assert(log->Sequence() == 4);
}

void KeyChangesOnlyBeforeAnythingIsStored() {
  auto log = std::make_shared<CheckpointEventLog>();
  CheckpointEventSource source(log, Key(1));
  const Prompt prompt{Tokens(16)};
  source.SetKey(Key(2));
  assert(source.IdOf(prompt.Facts()) ==
         CheckpointEventSource(log, Key(2)).IdOf(prompt.Facts()));
  source.Stored(kRam, 1, prompt.Facts());
  source.SetKey(Key(3));
  assert(source.IdOf(prompt.Facts()) ==
         CheckpointEventSource(log, Key(2)).IdOf(prompt.Facts()));
}

void KeyFilePersists() {
  const auto root =
      std::filesystem::temp_directory_path() /
      ("gufo-checkpoint-events-" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()));
  std::filesystem::create_directories(root);
  const auto path = root / "cache-events.key";
  const auto first = LoadContentKey(path);
  assert(std::filesystem::file_size(path) == first.size());
  assert(LoadContentKey(path) == first);
  // Owner-only (POSIX; Windows leaves access to the directory's ACLs).
  {
    std::error_code error;
    gufo::platform::Directory directory;
    gufo::platform::FileInfo info{};
    assert(directory.Open(root, error));
    assert(gufo::platform::StatAt(directory, "cache-events.key", false, &info,
                                  error));
    assert(gufo::platform::OwnerOnly(info, 0077));
  }
  // A truncated file is replaced.
  {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << "short";
  }
  const auto replaced = LoadContentKey(path);
  assert(replaced != first && LoadContentKey(path) == replaced);
  // An unwritable location still gives a key.
  (void)LoadContentKey(root / "missing" / "cache-events.key");
  std::error_code ec;
  std::filesystem::remove_all(root, ec);
  assert(RandomContentKey() != RandomContentKey());
}

void NamesAndHex() {
  assert(std::string(TierName(kRam)) == "ram");
  assert(std::string(TierName(kDisk)) == "disk");
  assert(std::string(PurposeName(CheckpointPurpose::kGrid)) == "grid");
  const std::array<std::uint8_t, 3> bytes{0x00, 0xab, 0x0f};
  assert(HexId(bytes) == "00ab0f");
}

}  // namespace

int main() {
  IdsAreContentDerivedAndKeyed();
  OneContentInBothTiers();
  ParentIsNearestRetainedAncestor();
  ReturningContentTakesItsChildrenBack();
  ParentsMatchInputsAtTheirBoundary();
  LateShorterPrefixIsNotAParent();
  CopiesFollowRandomHistories();
  FormerContentsAreBounded();
  RingReplaysAndLags();
  WaitWakesOnEventAndClose();
  SubscriberSlotsAreBounded();
  SourceShutdownClearsItsCheckpoints();
  KeyChangesOnlyBeforeAnythingIsStored();
  KeyFilePersists();
  NamesAndHex();
  std::cout << "cache_checkpoint_events_test passed\n";
  return 0;
}
