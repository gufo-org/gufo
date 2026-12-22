#include "src/runtime/cache/checkpoint_events.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>
#include <string_view>
#include <system_error>
#include <tuple>
#include <unordered_set>
#include <utility>

#include "src/platform/crypto/sha256.hpp"

namespace gufo::cache {
namespace {

static_assert(std::endian::native == std::endian::little,
              "content ids hash tokens in little-endian byte order");

std::span<const std::uint8_t> Bytes(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

std::span<const std::uint8_t> Bytes(std::span<const Token> tokens) {
  return {reinterpret_cast<const std::uint8_t*>(tokens.data()),
          tokens.size_bytes()};
}

template<class T>
void Word(crypto::Sha256Hasher& hash, T value) {
  std::array<std::uint8_t, sizeof(T)> bytes{};
  for (std::size_t i = 0; i < sizeof(T); ++i)
    bytes[i] = static_cast<std::uint8_t>(value >> (8 * i));
  hash.Update(bytes);
}

crypto::Sha256Hasher PrefixHasher(const ContentKey& key,
                                  const CompatibilityDigest& partition) {
  crypto::Sha256Hasher hash;
  hash.Update(Bytes("gufo-cache-prefix-v1"));
  hash.Update(key);
  hash.Update(partition);
  return hash;
}

ContentId IdFrom(const ContentKey& prefix, const CheckpointFacts& facts) {
  crypto::Sha256Hasher hash;
  hash.Update(Bytes("gufo-cache-id-v1"));
  hash.Update(prefix);
  Word<std::uint64_t>(hash, facts.tokens.size());
  Word<std::uint64_t>(hash, facts.input.size());
  hash.Update(facts.input);
  Word<std::uint8_t>(hash, static_cast<std::uint8_t>(facts.purpose));
  const auto digest = hash.Finish();
  ContentId id{};
  std::copy_n(digest.begin(), id.size(), id.begin());
  return id;
}

ContentKey InputDigest(std::span<const std::uint8_t> input) {
  if (input.empty())
    return {};
  crypto::Sha256Hasher hash;
  hash.Update(input);
  return hash.Finish();
}

std::int64_t Now() {
  return std::chrono::duration_cast<std::chrono::seconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

std::mutex active_mutex;
std::shared_ptr<CheckpointEventLog>& ActiveLog() {
  static std::shared_ptr<CheckpointEventLog> log;
  return log;
}

std::string RandomInstance() {
  const auto key = RandomContentKey();
  return HexId(std::span(key).first(8));
}

}  // namespace

const char* TierName(CheckpointTier tier) noexcept {
  return tier == CheckpointTier::kRam ? "ram" : "disk";
}

const char* PurposeName(CheckpointPurpose purpose) noexcept {
  switch (purpose) {
    case CheckpointPurpose::kPrompt:
      return "prompt";
    case CheckpointPurpose::kGenerated:
      return "generated";
    case CheckpointPurpose::kGrid:
      return "grid";
    case CheckpointPurpose::kLearned:
      return "learned";
  }
  return "unknown";
}

std::string HexId(std::span<const std::uint8_t> bytes) {
  static constexpr char kDigits[] = "0123456789abcdef";
  std::string text;
  text.reserve(bytes.size() * 2);
  for (const auto byte : bytes) {
    text.push_back(kDigits[byte >> 4]);
    text.push_back(kDigits[byte & 15]);
  }
  return text;
}

ContentKey RandomContentKey() {
  std::random_device random;
  ContentKey key{};
  for (std::size_t i = 0; i < key.size(); i += 4) {
    const auto word = random();
    for (std::size_t b = 0; b < 4; ++b)
      key[i + b] = static_cast<std::uint8_t>(word >> (8 * b));
  }
  return key;
}

ContentKey LoadContentKey(const std::filesystem::path& path) {
  {
    std::ifstream in(path, std::ios::binary);
    ContentKey key{};
    if (in.read(reinterpret_cast<char*>(key.data()), key.size()) &&
        in.peek() == std::ifstream::traits_type::eof())
      return key;
  }
  const auto key = RandomContentKey();
  auto temporary = path;
  temporary += ".tmp";
  std::error_code ec;
  {
    std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
    if (!out)
      return key;
    std::filesystem::permissions(temporary,
                                 std::filesystem::perms::owner_read |
                                     std::filesystem::perms::owner_write,
                                 ec);
    out.write(reinterpret_cast<const char*>(key.data()), key.size());
    if (!out.flush())
      return key;
  }
  std::filesystem::rename(temporary, path, ec);
  if (ec)
    std::filesystem::remove(temporary, ec);
  return key;
}

std::size_t CheckpointEventLog::ContentHash::operator()(
    const ContentId& id) const noexcept {
  std::size_t value;
  std::memcpy(&value, id.data(), sizeof value);
  return value;
}

CheckpointEventLog::CheckpointEventLog(std::size_t ring_events,
                                       std::size_t max_subscribers)
    : ring_capacity_(std::max<std::size_t>(ring_events, 1)),
      max_subscribers_(max_subscribers),
      instance_(RandomInstance()) {}

CheckpointEventLog::~CheckpointEventLog() = default;

std::shared_ptr<CheckpointEventLog> CheckpointEventLog::Active() {
  const std::lock_guard lock(active_mutex);
  return ActiveLog();
}

void CheckpointEventLog::SetActive(std::shared_ptr<CheckpointEventLog> log) {
  const std::lock_guard lock(active_mutex);
  ActiveLog() = std::move(log);
}

void CheckpointEventLog::Append(CheckpointEvent event) noexcept {
  event.sequence = ++sequence_;
  if (ring_.size() == ring_capacity_)
    ring_.pop_front();
  try {
    ring_.push_back(std::move(event));
  } catch (...) {
    // Subscribers past the dropped event see a gap and list again.
    ring_.clear();
  }
  changed_.notify_all();
}

std::optional<ContentId> CheckpointEventLog::Retained(
    std::optional<ContentId> link) const {
  while (link) {
    const auto& content = contents_.at(*link);
    if (content.Held())
      break;
    link = content.link;
  }
  return link;
}

std::vector<ContentId> CheckpointEventLog::FormerByDepth() const {
  std::vector<ContentId> former(former_.begin(), former_.end());
  std::ranges::sort(
      former, {}, [&](const ContentId& id) { return contents_.at(id).depth; });
  return former;
}

std::vector<ContentId> CheckpointEventLog::Adopt(const ContentId& id,
                                                 std::optional<ContentId> link,
                                                 bool known) {
  auto& content = contents_.at(id);
  // The former contents this one takes the place of: itself, and the same
  // tokens and inputs under another purpose, which an exact replacement may
  // change.
  std::vector<ContentId> replaced;
  if (known)
    replaced.push_back(id);
  for (const auto& other : former_) {
    const auto& twin = contents_.at(other);
    if (other != id && twin.depth == content.depth &&
        twin.partition == content.partition && twin.prefix == content.prefix &&
        twin.has_input == content.has_input && twin.input == content.input)
      replaced.push_back(other);
  }
  // Rows are at least 1, so 0 stands for no ancestor.
  const auto depth = [&](const std::optional<ContentId>& ancestor) {
    const auto retained = Retained(ancestor);
    return retained ? contents_.at(*retained).depth : Rows{0};
  };
  for (const auto& other : replaced)
    if (const auto& previous = contents_.at(other).link;
        previous && depth(previous) >= depth(link))
      link = previous;
  std::vector<ContentId> children;
  if (!replaced.empty()) {
    // Everything that leads to this content through former ones only.
    std::unordered_set<ContentId, ContentHash> through(replaced.begin(),
                                                       replaced.end());
    for (const auto& other : FormerByDepth())
      if (const auto& next = contents_.at(other).link;
          next && through.contains(*next))
        through.insert(other);
    for (const auto& [other, peer] : contents_)
      if (peer.link && through.contains(*peer.link) && peer.Held())
        children.push_back(other);
    if (known)
      std::erase(former_, id);
    for (auto& [other, peer] : contents_)
      if (peer.link && other != id &&
          std::ranges::find(replaced, *peer.link) != replaced.end())
        peer.link = id;
  }
  content.link = link;
  return children;
}

void CheckpointEventLog::Leave(const ContentId& id) noexcept {
  try {
    former_.push_back(id);
    if (former_.size() > 2 * kFormerContents)
      Forget(kFormerContents);
  } catch (...) {
    // Unlisted, the content stays a link between its neighbours.
  }
}

void CheckpointEventLog::Forget(std::size_t keep) {
  if (former_.size() <= keep)
    return;
  const auto end =
      former_.begin() + static_cast<std::ptrdiff_t>(former_.size() - keep);
  const std::unordered_set<ContentId, ContentHash> leaving(former_.begin(),
                                                           end);
  const auto skip = [&](std::optional<ContentId>& link) {
    if (link && leaving.contains(*link))
      link = contents_.at(*link).link;
  };
  // Ancestors first, so every link then skips the leaving in one step.
  for (const auto& id : FormerByDepth())
    skip(contents_.at(id).link);
  for (auto& [id, content] : contents_) {
    (void)id;
    skip(content.link);
  }
  for (const auto& id : leaving) {
    const auto it = contents_.find(id);
    if (const auto by = depths_.find(it->second.partition);
        by != depths_.end()) {
      auto [first, last] = by->second.equal_range(it->second.depth);
      for (; first != last; ++first)
        if (first->second == id) {
          by->second.erase(first);
          break;
        }
      if (by->second.empty())
        depths_.erase(by);
    }
    contents_.erase(it);
  }
  former_.erase(former_.begin(), end);
}

CheckpointEventLog::Listing CheckpointEventLog::List() const {
  const std::lock_guard lock(mutex_);
  Listing listing{sequence_, {}};
  listing.entries.reserve(contents_.size());
  // Each former content's own answer first, so no entry walks a chain.
  std::unordered_map<ContentId, std::optional<ContentId>, ContentHash> former;
  const auto parent = [&](const std::optional<ContentId>& link) {
    if (!link)
      return link;
    const auto it = former.find(*link);
    return it == former.end() ? link : it->second;
  };
  for (const auto& id : FormerByDepth())
    former.emplace(id, parent(contents_.at(id).link));
  for (const auto& [id, content] : contents_)
    for (std::size_t t = 0; t < content.tiers.size(); ++t)
      if (content.tiers[t].holders)
        listing.entries.push_back({id, parent(content.link), content.depth,
                                   static_cast<CheckpointTier>(t),
                                   content.tiers[t].bytes, content.purpose,
                                   content.partition,
                                   content.tiers[t].last_used_at});
  std::ranges::sort(listing.entries, [](const Entry& a, const Entry& b) {
    return std::tie(b.depth, a.id, a.tier) < std::tie(a.depth, b.id, b.tier);
  });
  return listing;
}

CheckpointEventLog::Batch CheckpointEventLog::Since(
    std::uint64_t after, std::size_t max_events) const {
  const std::lock_guard lock(mutex_);
  Batch batch;
  const auto oldest = ring_.empty() ? sequence_ + 1 : ring_.front().sequence;
  if (after > sequence_ || after + 1 < oldest) {
    batch.lagged = true;
    batch.sequence = sequence_;
    return batch;
  }
  const auto first = static_cast<std::size_t>(after + 1 - oldest);
  const auto count = std::min(max_events, ring_.size() - first);
  batch.events.assign(
      ring_.begin() + static_cast<std::ptrdiff_t>(first),
      ring_.begin() + static_cast<std::ptrdiff_t>(first + count));
  batch.sequence = after + count;
  return batch;
}

void CheckpointEventLog::Wait(std::uint64_t after,
                              std::chrono::milliseconds timeout) const {
  std::unique_lock lock(mutex_);
  changed_.wait_for(lock, timeout,
                    [&] { return closed_ || sequence_ > after; });
}

std::uint64_t CheckpointEventLog::Sequence() const {
  const std::lock_guard lock(mutex_);
  return sequence_;
}

void CheckpointEventLog::Close() {
  const std::lock_guard lock(mutex_);
  closed_ = true;
  changed_.notify_all();
}

bool CheckpointEventLog::Closed() const {
  const std::lock_guard lock(mutex_);
  return closed_;
}

CheckpointEventLog::Subscription::Subscription(const CheckpointEventLog* log)
    : log_(log) {}

CheckpointEventLog::Subscription::Subscription(Subscription&& other) noexcept
    : log_(std::exchange(other.log_, nullptr)) {}

CheckpointEventLog::Subscription::~Subscription() {
  if (!log_)
    return;
  const std::lock_guard lock(log_->mutex_);
  --log_->subscribers_;
}

std::optional<CheckpointEventLog::Subscription> CheckpointEventLog::Subscribe(
    std::size_t limit) const {
  const std::lock_guard lock(mutex_);
  if (subscribers_ >= std::min(max_subscribers_, limit))
    return std::nullopt;
  ++subscribers_;
  return Subscription(this);
}

CheckpointEventSource::CheckpointEventSource(
    std::shared_ptr<CheckpointEventLog> log, ContentKey key)
    : log_(std::move(log)), key_(key) {}

CheckpointEventSource::~CheckpointEventSource() {
  if (!log_)
    return;
  auto& log = *log_;
  const std::lock_guard lock(log.mutex_);
  bool any = false;
  for (auto it = log.handles_.begin(); it != log.handles_.end();) {
    if (it->first.source != this) {
      ++it;
      continue;
    }
    any = true;
    const auto id = it->second;
    const auto tier = static_cast<std::size_t>(it->first.tier);
    it = log.handles_.erase(it);
    auto content = log.contents_.find(id);
    if (content == log.contents_.end())
      continue;
    auto& held = content->second.tiers[tier];
    if (held.holders && !--held.holders)
      held = {};
    if (!content->second.Held())
      log.Leave(id);
  }
  if (any) {
    CheckpointEvent event;
    event.kind = CheckpointEventKind::kCleared;
    event.reason = "shutdown";
    log.Append(event);
  }
}

void CheckpointEventSource::SetKey(const ContentKey& key) noexcept {
  if (!stored_)
    key_ = key;
}

ContentId CheckpointEventSource::IdOf(const CheckpointFacts& facts) const {
  auto hash = PrefixHasher(key_, facts.partition);
  hash.Update(Bytes(facts.tokens));
  return IdFrom(hash.Finish(), facts);
}

void CheckpointEventSource::Stored(CheckpointTier tier, std::uint64_t internal,
                                   const CheckpointFacts& facts) noexcept {
  if (!log_)
    return;
  auto& log = *log_;
  const CheckpointEventLog::Handle handle{this, tier, internal};
  try {
    std::vector<Rows> depths;
    {
      const std::lock_guard lock(log.mutex_);
      stored_ = true;
      if (log.handles_.contains(handle))
        return;
      if (const auto by = log.depths_.find(facts.partition);
          by != log.depths_.end())
        for (auto it = by->second.begin();
             it != by->second.end() && it->first < facts.tokens.size(); ++it)
          if (depths.empty() || depths.back() != it->first)
            depths.push_back(it->first);
    }
    // Hash outside the lock: one pass over the tokens, with the prefix
    // digest at every depth a parent may end.
    auto hash = PrefixHasher(key_, facts.partition);
    std::vector<ContentKey> prefixes;
    prefixes.reserve(depths.size());
    Rows hashed = 0;
    for (const auto depth : depths) {
      hash.Update(Bytes(facts.tokens.subspan(hashed, depth - hashed)));
      hashed = depth;
      prefixes.push_back(hash.Digest());
    }
    hash.Update(Bytes(facts.tokens.subspan(hashed)));
    const auto prefix = hash.Finish();
    const auto id = IdFrom(prefix, facts);
    const auto input = InputDigest(facts.input);
    struct InputAt {
      bool has_input{};
      ContentKey digest{};
    };
    std::vector<InputAt> inputs;
    if (facts.input_at) {
      inputs.reserve(depths.size());
      std::span<const std::uint8_t> last;
      for (const auto depth : depths) {
        const auto at = facts.input_at(depth);
        // Depths between two inputs share one identity.
        inputs.push_back(!inputs.empty() && at.data() == last.data() &&
                                 at.size() == last.size()
                             ? inputs.back()
                             : InputAt{!at.empty(), InputDigest(at)});
        last = at;
      }
    }
    const auto used_at = facts.used_at ? facts.used_at : Now();

    const std::lock_guard lock(log.mutex_);
    if (!log.handles_.emplace(handle, id).second)
      return;
    auto content = log.contents_.find(id);
    std::vector<ContentId> children;
    if (content == log.contents_.end() || !content->second.Held()) {
      // The deepest known content this one extends: a prefix of its tokens,
      // with the input identity it had there. A former content stands in
      // only when it leads to the deepest retained one.
      const auto accepts = [&](const CheckpointEventLog::Content& peer,
                               std::size_t i) {
        if (facts.input_at)
          return peer.has_input == inputs[i].has_input &&
                 peer.input == inputs[i].digest;
        return !peer.has_input || (!facts.input.empty() && peer.input == input);
      };
      std::optional<ContentId> link, retained;
      if (const auto by = log.depths_.find(facts.partition);
          by != log.depths_.end())
        for (std::size_t i = depths.size(); i-- > 0 && !retained;) {
          auto [first, last] = by->second.equal_range(depths[i]);
          for (; first != last && !retained; ++first) {
            const auto& peer = log.contents_.at(first->second);
            if (peer.prefix != prefixes[i] || !accepts(peer, i))
              continue;
            if (peer.Held())
              retained = first->second;
            else if (!link)
              link = first->second;
          }
        }
      if (!link || log.Retained(link) != retained)
        link = retained;
      const bool known = content != log.contents_.end();
      if (!known) {
        CheckpointEventLog::Content added;
        added.depth = facts.tokens.size();
        added.partition = facts.partition;
        added.prefix = prefix;
        added.input = input;
        added.has_input = !facts.input.empty();
        added.purpose = facts.purpose;
        content = log.contents_.emplace(id, added).first;
        log.depths_[facts.partition].emplace(added.depth, id);
      }
      children = log.Adopt(id, link, known);
    }
    auto& held = content->second.tiers[static_cast<std::size_t>(tier)];
    CheckpointEvent event;
    // Allocated before the content is held, so a failure leaves no holder.
    if (!children.empty())
      event.children =
          std::make_shared<const std::vector<ContentId>>(std::move(children));
    held.last_used_at = std::max(held.last_used_at, used_at);
    if (held.holders++)
      return;
    held.bytes = facts.bytes;
    event.kind = CheckpointEventKind::kStored;
    event.id = id;
    event.parent = log.Retained(content->second.link);
    event.depth = content->second.depth;
    event.tier = tier;
    event.bytes = facts.bytes;
    event.purpose = content->second.purpose;
    event.partition = content->second.partition;
    log.Append(event);
  } catch (...) {
    // Observation is best effort: a failed report never fails the cache.
    // Subscribers cannot tell, so lag them into listing again.
    const std::lock_guard lock(log.mutex_);
    log.handles_.erase(handle);
    log.ring_.clear();
    ++log.sequence_;
    log.changed_.notify_all();
  }
}

void CheckpointEventSource::Removed(CheckpointTier tier, std::uint64_t internal,
                                    const char* reason) noexcept {
  if (!log_)
    return;
  auto& log = *log_;
  const std::lock_guard lock(log.mutex_);
  const auto handle = log.handles_.find({this, tier, internal});
  if (handle == log.handles_.end())
    return;
  const auto id = handle->second;
  log.handles_.erase(handle);
  auto content = log.contents_.find(id);
  if (content == log.contents_.end())
    return;
  auto& held = content->second.tiers[static_cast<std::size_t>(tier)];
  if (!held.holders || --held.holders)
    return;
  held = {};
  CheckpointEvent event;
  event.kind = CheckpointEventKind::kRemoved;
  event.id = id;
  event.depth = content->second.depth;
  event.tier = tier;
  event.purpose = content->second.purpose;
  event.partition = content->second.partition;
  event.reason = reason;
  if (!content->second.Held())
    log.Leave(id);
  log.Append(event);
}

void CheckpointEventSource::Touched(CheckpointTier tier, std::uint64_t internal,
                                    std::int64_t used_at) noexcept {
  if (!log_)
    return;
  auto& log = *log_;
  const auto stamp = used_at ? used_at : Now();
  const std::lock_guard lock(log.mutex_);
  const auto handle = log.handles_.find({this, tier, internal});
  if (handle == log.handles_.end())
    return;
  if (auto content = log.contents_.find(handle->second);
      content != log.contents_.end()) {
    auto& held = content->second.tiers[static_cast<std::size_t>(tier)];
    held.last_used_at = std::max(held.last_used_at, stamp);
  }
}

}  // namespace gufo::cache
