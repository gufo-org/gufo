#include "src/runtime/cache/retention.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace gufo::cache {
namespace {
bool Prefix(std::span<const Token> a, std::span<const Token> b) {
  return a.size() <= b.size() && std::equal(a.begin(), a.end(), b.begin());
}
bool Continuation(RetentionPurpose p) {
  return p == RetentionPurpose::kContinuation ||
         p == RetentionPurpose::kBranchPoint;
}
// Fraction of the RAM budget a cheap conversation keeps its recency for.
constexpr std::uint64_t kCheapGrace = 16;
std::uint32_t MaxRank(RetentionPurpose p) {
  return p == RetentionPurpose::kRetry     ? 0
         : p == RetentionPurpose::kHistory ? 1
                                           : 3;
}
// Chunk index of a component's first retained row. Window components start
// past row 0, so peers align chunks by row, never by vector position.
std::size_t FirstChunk(const CheckpointComponent& c) {
  return HasRows(c.descriptor.kind)
             ? static_cast<std::size_t>(
                   FirstChunkRow(c.descriptor, c.position.valid_rows) /
                   c.descriptor.rows_per_chunk)
             : 0;
}
}  // namespace
std::size_t GridLimit(std::size_t ram_bytes, std::size_t private_bytes) {
  return private_bytes
             ? std::min<std::size_t>(4, ram_bytes / 12 / private_bytes)
             : 4;
}
std::vector<CaptureCandidate> PlanCaptures(const Adapter& adapter,
                                           const Slot& slot,
                                           const CapturePlanRequest& r) {
  if (r.reused > r.prompt || r.stable > r.prompt || r.common > r.prompt ||
      std::ranges::any_of(r.branch_points,
                          [&](Rows position) { return position > r.prompt; }))
    throw std::invalid_argument("capture boundary outside prompt");
  const auto passes = adapter.PlanPrefill(slot, r.reused, r.prompt);
  Rows previous = r.reused;
  for (const auto end : passes) {
    if (end <= previous || end > r.prompt)
      throw std::invalid_argument("invalid adapter prefill plan");
    previous = end;
  }
  if (previous != r.prompt)
    throw std::invalid_argument("incomplete adapter prefill plan");
  std::vector<CaptureCandidate> result;
  const auto add = [&](Rows boundary, CheckpointPurpose purpose,
                       bool required) {
    if (!boundary || boundary < r.reused ||
        std::ranges::find(r.already_retained, boundary) !=
            r.already_retained.end())
      return;
    auto found =
        std::ranges::find(result, boundary, &CaptureCandidate::boundary);
    if (found != result.end()) {
      found->required |= required;
      if (purpose == CheckpointPurpose::kLearned && !found->required)
        found->purpose = purpose;
      return;
    }
    result.push_back(
        {boundary, purpose, required,
         boundary > r.reused && !std::ranges::binary_search(passes, boundary)});
  };
  add(r.reused, CheckpointPurpose::kPrompt, true);
  add(r.stable, CheckpointPurpose::kPrompt, true);
  add(r.prompt, CheckpointPurpose::kPrompt, true);
  if (r.grid && r.prompt) {
    const bool on_passes = adapter.GetCapabilities().grid_on_pass_ends;
    // Where an on-pass grid capture may end: each pass end, and halfway
    // through a long pass, where one extra epoch keeps re-prefill after an
    // edit short.
    std::vector<Rows> stops;
    if (on_passes) {
      Rows start = r.reused;
      for (const auto end : passes) {
        const Rows half = (start + (end - start) / 2) / 2048 * 2048;
        if (half > start && half - start >= 4096 && end - half >= 4096)
          stops.push_back(half);
        stops.push_back(end);
        start = end;
      }
    }
    const auto& ends = on_passes ? stops : passes;
    const Rows grid = (r.prompt - 1) / 2048;
    const Rows count = std::min<Rows>(grid, 4);
    std::vector<Rows> points;
    Rows snapped = 0;
    for (Rows i = 1; i <= count; ++i) {
      Rows position = (grid / count * i + grid % count * i / count) * 2048;
      auto pass = std::ranges::upper_bound(ends, position);
      if (pass != ends.begin() &&
          (on_passes || position - *std::prev(pass) <= 128) &&
          *std::prev(pass) > r.reused && *std::prev(pass) - r.reused >= 2048)
        position = *std::prev(pass);
      else if (on_passes)
        continue;
      else if (!std::ranges::binary_search(passes, position))
        position = adapter.OptionalCaptureBoundary(slot, position, r.prompt);
      // Grid points that snap to one stop plan it once.
      if (on_passes && position == snapped)
        continue;
      snapped = position;
      if (position > r.reused && position - r.reused >= 2048 &&
          r.prompt - position > 128)
        points.push_back(position);
    }
    // Under a limit, spread the kept points up to the deepest: another
    // question about the same long document resumes there, an edit at one
    // before it. A single point, or those of a prompt whose deepest one RAM
    // cannot hold, stay the shallowest.
    if (points.size() > r.grid_limit) {
      if (r.grid_limit >= 2 && points.back() <= r.grid_reach)
        for (std::size_t i = 0; i < r.grid_limit; ++i)
          points[i] = points[(i + 1) * points.size() / r.grid_limit - 1];
      points.resize(r.grid_limit);
    }
    for (const auto position : points)
      add(position, CheckpointPurpose::kGrid, false);
  }
  const auto learned = [&](Rows position) {
    if (!std::ranges::binary_search(passes, position))
      position = adapter.OptionalCaptureBoundary(slot, position, r.prompt);
    if (position < r.reused || position - r.reused < 512)
      return;
    Rows planned = 0;
    for (const auto& c : result)
      if (c.boundary > r.reused && c.boundary <= position)
        planned = std::max(planned, c.boundary);
    if (planned && position - planned <= 64)
      position = planned;
    add(position, CheckpointPurpose::kLearned, false);
  };
  for (const auto position : r.branch_points)
    if (position < r.prompt)
      learned(position);
  if (r.learn && r.common >= r.reused && r.prompt - r.common > 64)
    learned(r.common);
  std::ranges::sort(result, {}, &CaptureCandidate::boundary);
  return result;
}
RetentionPolicy::RetentionPolicy(ResourceLedger& ledger, PrefixIndex& index,
                                 RetentionEventSink* sink, std::size_t limit)
    : ledger_(ledger), index_(index), sink_(sink), limit_(limit) {
  if (!limit || limit > kRecordLimit)
    throw std::invalid_argument("invalid retention record limit");
  metadata_ =
      ledger.Reserve(ResourceCategory::kMetadata, sizeof(*this)).Convert();
}
RetentionPolicy::~RetentionPolicy() {
  for (std::size_t i = 0; i < limit_; ++i)
    if (records_[i].checkpoint)
      Erase(i, RetentionReason::kShutdown, Priority(i));
}
std::size_t RetentionPolicy::Find(CheckpointId id) const {
  for (std::size_t i = 0; i < limit_; ++i)
    if (records_[i].checkpoint && records_[i].checkpoint->Id() == id)
      return i;
  return limit_;
}
bool RetentionPolicy::Branch(std::size_t candidate) const {
  const auto& e = records_[candidate];
  if (e.forked) {
    // A shared fallback can precede the actual divergence by hundreds of
    // tokens. Its immediate next token then agrees on both branches. Use
    // the recorded prefix relation to protect it while both branches live.
    auto deepest = limit_;
    for (std::size_t i = 0; i < limit_; ++i) {
      if (!e.below[i] || !records_[i].checkpoint ||
          !Continuation(records_[i].purpose))
        continue;
      if (deepest == limit_ || records_[deepest].below[i])
        deepest = i;
      else if (!records_[i].below[deepest])
        return true;
    }
  }
  if (!Continuation(e.purpose))
    return false;
  bool learned = e.purpose == RetentionPurpose::kBranchPoint;
  std::optional<Token> next;
  for (std::size_t i = 0; i < limit_; ++i) {
    const auto& peer = records_[i];
    // Relate records the same immutable compatibility/input/strict-prefix
    // relation. Rechecking long token arrays for every priority query adds no
    // information; Erase removes the corresponding relation bits.
    if (!e.below[i] || !peer.checkpoint || !Continuation(peer.purpose))
      continue;
    if (peer.purpose == RetentionPurpose::kBranchPoint)
      learned = false;
    const auto token = peer.checkpoint->Tokens()[e.checkpoint->Boundary()];
    if (next && *next != token)
      return true;
    next = token;
  }
  return learned;
}
std::uint32_t RetentionPolicy::Priority(
    std::size_t candidate, const RetentionRequest* incoming) const {
  const auto& e = records_[candidate];
  if (Branch(candidate))
    return 3;
  // Before its first restore a generated copy is speculative extra state.
  // Let prompt captures reclaim it before losing an exact retry checkpoint.
  if (e.checkpoint->Purpose() == CheckpointPurpose::kGenerated &&
      !e.frontier_used && !e.forked)
    return 0;
  if (incoming && Continuation(incoming->purpose) &&
      e.checkpoint->Compatibility() == incoming->compatibility &&
      e.checkpoint->Input() == incoming->input &&
      e.checkpoint->Boundary() < incoming->tokens.size() &&
      Prefix(e.checkpoint->Tokens(), incoming->tokens))
    return e.purpose == RetentionPurpose::kRetry     ? 0
           : e.purpose == RetentionPurpose::kHistory ? 1
                                                     : 2;
  // An exact prompt that was actually restored is no longer a disposable
  // retry copy. Unrelated cold retries must not evict it immediately merely
  // because its earlier stable prefix is also retained. Advancing the same
  // history above still permits replacement; reuse protection ages by bytes.
  // A warm turn marks its new copy reused too, but only a restore (Touch)
  // sets frontier_used: an unrestored copy still yields to its stable
  // boundary, which the conversation's next turn resumes from (#1932).
  if (e.purpose == RetentionPurpose::kRetry && e.reused && e.frontier_used &&
      admitted_bytes_ - e.reused_bytes < ledger_.Limits().ram_bytes)
    return 3;
  for (std::size_t i = 0; i < limit_; ++i) {
    const auto& peer = records_[i];
    if (i == candidate || !peer.checkpoint || !Continuation(peer.purpose))
      continue;
    if (Continuation(e.purpose)) {
      if (e.below[i])
        return 2;
      continue;
    }
    if (peer.checkpoint->Compatibility() != e.checkpoint->Compatibility() ||
        peer.checkpoint->Input() != e.checkpoint->Input())
      continue;
    if (e.purpose == RetentionPurpose::kRetry &&
        peer.checkpoint->Boundary() <= e.stable &&
        Prefix(peer.checkpoint->Tokens(), e.checkpoint->Tokens()))
      return 0;
    if (e.purpose == RetentionPurpose::kHistory &&
        Prefix(e.checkpoint->Tokens(), peer.checkpoint->Tokens()))
      return 1;
  }
  return 3;
}
bool RetentionPolicy::Related(std::size_t root, std::size_t peer) const {
  const auto& a = *records_[root].checkpoint;
  const auto& b = *records_[peer].checkpoint;
  return root != peer && a.Compatibility() == b.Compatibility() &&
         a.Input() == b.Input() && a.Boundary() < b.Boundary() &&
         Prefix(a.Tokens(), b.Tokens());
}
void RetentionPolicy::Relate(std::size_t added) {
  auto& e = records_[added];
  std::size_t parent = limit_;
  for (std::size_t j = 0; j < limit_; ++j) {
    if (j == added || !records_[j].checkpoint)
      continue;
    if (Related(added, j)) {
      e.below.set(j);
    } else if (Related(j, added)) {
      records_[j].below.set(added);
      if (parent == limit_ || records_[j].checkpoint->Boundary() >
                                  records_[parent].checkpoint->Boundary())
        parent = j;
    }
  }
  // The deepest retained prefix forks when another record extends it apart
  // from this one; no deeper record can be prefix to both.
  if (parent != limit_)
    for (std::size_t j = 0; j < limit_; ++j)
      if (j != added && records_[parent].below[j] && !e.below[j] &&
          !records_[j].below[added])
        records_[parent].forked = true;
}
std::array<std::uint64_t, 6> RetentionPolicy::PressureOrder(
    std::size_t i, const RetentionRequest& r, std::uint32_t priority) const {
  const auto& e = records_[i];
  if (!priority)
    return {0,
            e.checkpoint->Purpose() == CheckpointPurpose::kGenerated &&
                    !e.frontier_used
                ? 0U
                : 1U,
            e.last_used,
            0,
            0,
            0};
  const auto turnover = ledger_.Limits().ram_bytes;
  const auto fresh = [&](const Record& x) {
    return x.reused && admitted_bytes_ - x.reused_bytes < turnover;
  };
  // A short prompt is cheap to prefill again. Once reused it competes by
  // recency with unreused conversations instead: evicting the checkpoint a
  // retry restored one request ago turns its next turn into a full miss.
  // A shared system/tools prefix of the incoming prompt is also not cheap:
  // removing it to admit the new conversation leaves the next one with no
  // checkpoint at the prefix they share (tool-agent peers).
  const auto small = [&](const Record& x) {
    std::size_t rows = 0, state = 0;
    for (const auto& c : x.checkpoint->Components())
      if (c.descriptor.kind == ComponentKind::kPrivateState)
        state += c.descriptor.state_bytes;
      else if (c.descriptor.kind == ComponentKind::kWindowRows)
        // A window is a fixed cost per checkpoint, like private state.
        state += (c.position.valid_rows -
                  FirstChunkRow(c.descriptor, c.position.valid_rows)) *
                 c.descriptor.row_bytes;
      else
        rows += c.position.valid_rows * c.descriptor.row_bytes;
    return rows * 8 < state;
  };
  // Compares tokens: callers test it last.
  const auto shared_prefix = [&](const Record& x) {
    return x.checkpoint->Compatibility() == r.compatibility &&
           x.checkpoint->Input() == r.input &&
           x.checkpoint->Boundary() < r.tokens.size() &&
           Prefix(x.checkpoint->Tokens(), r.tokens);
  };
  // A new short conversation keeps its recency for a sixteenth of the budget:
  // otherwise the next unrelated request evicts it ahead of stale ones, and
  // its follow-up misses. Older ones still give way before deep idle ones.
  const auto young = [&](const Record& x) {
    return admitted_bytes_ - x.used_bytes < turnover / kCheapGrace;
  };
  const auto recency_of = [&](const Record& x) {
    auto recency = x.last_used;
    for (std::size_t j = 0; j < limit_; ++j)
      if (x.below[j])
        recency = std::max(recency, records_[j].last_used);
    return recency;
  };
  // Whether a cheap, unreused checkpoint is still within its grace window.
  const auto graced = [&](const Record& x) {
    bool recent = young(x);
    for (std::size_t j = 0; j < limit_ && !recent; ++j)
      recent = x.below[j] && young(records_[j]);
    return recent;
  };
  const bool is_cheap = small(e) && !shared_prefix(e);
  if (is_cheap && !fresh(e) && !graced(e))
    return {1, 0, e.last_used, 0, 0, 0};
  bool rooted = false, reused = fresh(e), ever_reused = e.turn_reused;
  const auto recency = recency_of(e);
  const bool covered = e.below.any();
  for (std::size_t j = 0; j < limit_; ++j) {
    if (e.below[j]) {
      reused |= fresh(records_[j]);
      ever_reused |= records_[j].turn_reused;
    }
    rooted |= records_[j].below[i];
  }
  const bool fork = e.forked || Branch(i);
  // Shared boundaries outlive the leaves that extend them: forks, and the
  // shallowest history boundary, which other prompts may also reach.
  const bool shared = fork || (covered && !rooted &&
                               (e.purpose == RetentionPurpose::kHistory ||
                                e.purpose == RetentionPurpose::kBranchPoint));
  const auto depth =
      std::numeric_limits<std::uint64_t>::max() - e.checkpoint->Boundary();
  const std::uint64_t durable = index_.IsDurable(e.entry) ? 0 : 1;
  if (reused && !is_cheap) {
    // Count turns, not captures: prompt, stable and generated checkpoints of
    // one request must not age its predecessor several times. Retain the two
    // newest covered turns ahead of older covered history under pressure.
    std::array<std::uint64_t, kRecordLimit> turns{};
    std::size_t count = 0;
    for (std::size_t j = 0; j < limit_ && count < 3; ++j) {
      const auto& peer = records_[j];
      if (!e.below[j] || !Continuation(peer.purpose) || peer.turn <= e.turn ||
          std::find(turns.begin(), turns.begin() + count, peer.turn) !=
              turns.begin() + count)
        continue;
      turns[count++] = peer.turn;
    }
    return {3,       durable, fork ? 3U : covered ? (count < 3 ? 1U : 0U) : 2U,
            recency, depth,   0};
  }
  // The grace protects a short checkpoint against other short checkpoints
  // and deep conversations no turn continued from cache, never against a
  // deep one a turn did: its next turn would prefill the whole history again
  // (#1932). A restore alone (Touch), such as of a shared system prompt that
  // another conversation starts from, does not count. Such a conversation keeps
  // at least the recency of the newest graced short checkpoint, and outlives it
  // on equal recency. Its own recency still orders it against other lifted
  // ones, so they leave least recently used first, not deepest first.
  auto order = 2 * recency;
  if (!is_cheap && ever_reused)
    for (std::size_t j = 0; j < limit_; ++j) {
      const auto& peer = records_[j];
      if (j != i && peer.checkpoint && small(peer) && !fresh(peer) &&
          graced(peer) && !shared_prefix(peer))
        order = std::max(order, 2 * recency_of(peer) + 1);
    }
  return {2, durable, order, recency, shared ? 2U : covered ? 0U : 1U, depth};
}
std::size_t RetentionPolicy::UniqueBytes(std::size_t i) const {
  const auto components = records_[i].checkpoint->Components();
  std::size_t bytes = 0;
  for (std::size_t k = 0; k < components.size(); ++k) {
    const auto& c = components[k];
    if (c.private_state)
      bytes += c.private_state->Bytes();
    if (c.tail)
      bytes += c.tail->Bytes();
    // Admission age uses the longest shared-run estimate, from the first row
    // both retain (row 0 unless windowed). Exact retained payload accounting
    // below also handles sharing after a recreated hole.
    const auto first = FirstChunk(c);
    std::size_t shared_begin = 0, shared_end = 0;
    for (std::size_t j = 0; j < limit_; ++j) {
      if (j == i || !records_[j].checkpoint)
        continue;
      const auto peers = records_[j].checkpoint->Components();
      if (k >= peers.size() || peers[k].descriptor.id != c.descriptor.id)
        continue;
      const auto& peer = peers[k];
      const auto peer_first = FirstChunk(peer);
      const auto start = std::max(first, peer_first);
      const auto own = start - first, other = start - peer_first;
      std::size_t n = 0;
      while (own + n < c.chunks.size() && other + n < peer.chunks.size() &&
             c.chunks[own + n].SameChunk(peer.chunks[other + n]))
        ++n;
      if (n > shared_end - shared_begin) {
        shared_begin = own;
        shared_end = own + n;
      }
    }
    for (std::size_t n = 0; n < c.chunks.size(); ++n)
      if (n < shared_begin || n >= shared_end)
        bytes += c.chunks[n].Storage().Bytes();
  }
  return bytes;
}
std::size_t RetentionPolicy::UniquePayloadBytes(std::size_t i) const noexcept {
  std::size_t bytes = 0;
  const auto components = records_[i].checkpoint->Components();
  for (std::size_t k = 0; k < components.size(); ++k) {
    const auto& c = components[k];
    if (c.private_state)
      bytes += c.private_state->Bytes();
    if (c.tail)
      bytes += c.tail->Bytes();
    if (c.chunks.empty())
      continue;
    // Peers align by row: window components start past row 0.
    struct Peer {
      const CheckpointComponent* component;
      std::size_t first, end;
    };
    std::array<Peer, kRecordLimit> peers;
    std::size_t count = 0;
    for (std::size_t j = 0; j < limit_; ++j) {
      if (j == i || !records_[j].checkpoint)
        continue;
      // One adapter lists components in the same order everywhere.
      const auto others = records_[j].checkpoint->Components();
      const CheckpointComponent* peer =
          k < others.size() && others[k].descriptor.id == c.descriptor.id
              ? &others[k]
              : nullptr;
      if (!peer)
        for (const auto& other : others)
          if (other.descriptor.id == c.descriptor.id) {
            peer = &other;
            break;
          }
      if (peer && !peer->chunks.empty()) {
        const auto peer_first = FirstChunk(*peer);
        peers[count++] = {peer, peer_first, peer_first + peer->chunks.size()};
      }
    }
    // Try the deepest peers first; a peer ending at or before a row cannot
    // own it. Shared rows come in runs, so the peer that held the previous
    // chunk is tried before the rest.
    std::sort(peers.begin(), peers.begin() + count,
              [](const Peer& a, const Peer& b) { return a.end > b.end; });
    const auto holds = [&](const Peer& peer, const CheckpointChunk& chunk,
                           std::size_t row) {
      return row >= peer.first && row < peer.end &&
             chunk.SameChunk(peer.component->chunks[row - peer.first]);
    };
    const auto first = FirstChunk(c);
    std::size_t previous = count;
    for (std::size_t n = 0; n < c.chunks.size(); ++n) {
      const auto& chunk = c.chunks[n];
      const auto row = first + n;
      bool shared = previous < count && holds(peers[previous], chunk, row);
      for (std::size_t j = 0; !shared && j < count && peers[j].end > row; ++j)
        if (holds(peers[j], chunk, row)) {
          shared = true;
          previous = j;
        }
      if (!shared)
        bytes += chunk.Storage().Bytes();
    }
  }
  return bytes;
}
bool RetentionPolicy::Persisting(std::size_t i) const {
  // A disk job pins every payload of the checkpoint it writes, including the
  // private state. Removing the record then frees nothing until the write
  // ends, and would only drop a restorable boundary from the index.
  for (const auto& c : records_[i].checkpoint->Components())
    if (c.private_state)
      return c.private_state->PersistencePinned();
  return false;
}
std::size_t RetentionPolicy::Victim(const RetentionRequest& r,
                                    bool record_pressure) const {
  const auto source = Find(r.source);
  // Records and the incoming request do not change during selection. Reuse
  // each rank across eligibility, ordering and source-fallback decisions.
  std::array<std::optional<std::uint32_t>, kRecordLimit> priorities{};
  const auto priority = [&](std::size_t i) {
    auto& value = priorities[i];
    if (!value)
      value = Priority(i, &r);
    return *value;
  };
  std::array<std::optional<bool>, kRecordLimit> returning{};
  const auto returns_memory = [&](std::size_t i) {
    if (!r.returns_memory)
      return true;
    auto& value = returning[i];
    if (!value)
      value = r.returns_memory(*records_[i].checkpoint);
    return *value;
  };
  const auto record_order = [&](std::size_t i) {
    const auto level = priority(i);
    return std::array<std::uint64_t, 3>{
        level,
        level == 0 && records_[i].checkpoint->Purpose() ==
                          CheckpointPurpose::kGenerated
            ? 0U
            : 1U,
        records_[i].last_used};
  };
  // An unchanged retry's full-prompt copy may replace the checkpoint it was
  // restored from when only the assistant framing separates them: the copy
  // covers every prompt the source did except an edit inside those few
  // tokens, and no other conversation loses a checkpoint.
  constexpr Rows kRetryFraming = 64;
  const bool resumed_tail = r.reused && r.reused_tokens &&
                            r.reused_tokens <= r.tokens.size() &&
                            r.tokens.size() - r.reused_tokens <= kRetryFraming;
  const bool reused_source =
      !record_pressure && r.purpose == RetentionPurpose::kRetry && r.reused &&
      !resumed_tail && source != limit_ &&
      records_[source].checkpoint->Boundary() <= r.reused_tokens &&
      Prefix(records_[source].checkpoint->Tokens(), r.tokens);
  const bool replaces_source =
      !record_pressure && r.purpose == RetentionPurpose::kRetry &&
      source != limit_ && !Branch(source) && !Persisting(source) &&
      std::ranges::find(r.protected_checkpoints,
                        records_[source].checkpoint->Id()) ==
          r.protected_checkpoints.end() &&
      records_[source].checkpoint->Compatibility() == r.compatibility &&
      records_[source].checkpoint->Input() == r.input &&
      records_[source].checkpoint->Boundary() < r.tokens.size() &&
      r.tokens.size() - records_[source].checkpoint->Boundary() <=
          kRetryFraming &&
      Prefix(records_[source].checkpoint->Tokens(), r.tokens);
  const auto eligible = [&](std::size_t i) {
    // Byte admission for an edit boundary must not starve behind last copies
    // of older families. A short resumed tail may also replace other
    // conversations' covered history to retain its complete retry state;
    // faster captures can otherwise fill the pool with older ancestors before
    // this final boundary is reached.
    // Retry admission still protects last copies, forks and current edit
    // boundaries. A larger resumed turn can reclaim its own covered prefix
    // history, without taking another conversation's history for compaction.
    // Cold retries and record pressure keep their existing limits.
    const auto maximum =
        !record_pressure && r.purpose == RetentionPurpose::kHistory ? 3
        : !record_pressure && r.purpose == RetentionPurpose::kRetry &&
                resumed_tail
            ? 2
            : MaxRank(r.purpose);
    if (!records_[i].checkpoint || Persisting(i) ||
        std::ranges::find(r.protected_checkpoints,
                          records_[i].checkpoint->Id()) !=
            r.protected_checkpoints.end())
      return false;
    const auto level = priority(i);
    if (r.optional_frontier &&
        (records_[i].checkpoint->Purpose() != CheckpointPurpose::kGenerated ||
         records_[i].frontier_used || records_[i].forked || Branch(i)))
      return false;
    const auto& checkpoint = *records_[i].checkpoint;
    // A short resumed tail's copy saves at most the retry framing, which the
    // stable boundary it resumed from already restores. Its own conversation's
    // history below that boundary is what an edit of the last turn resumes
    // from, so the copy never displaces it; only last-resort rank-0 copies.
    if (resumed_tail && r.purpose == RetentionPurpose::kRetry && level > 0 &&
        checkpoint.Compatibility() == r.compatibility &&
        checkpoint.Input() == r.input &&
        checkpoint.Boundary() <= r.reused_tokens &&
        Prefix(checkpoint.Tokens(), r.tokens))
      return false;
    if (level <= maximum)
      return returns_memory(i);
    return !record_pressure && r.purpose == RetentionPurpose::kRetry &&
           r.reused && r.reused_tokens && r.reused_tokens <= r.tokens.size() &&
           level <= 2 && checkpoint.Boundary() <= r.reused_tokens &&
           checkpoint.Compatibility() == r.compatibility &&
           checkpoint.Input() == r.input &&
           (reused_source ? i == source || records_[i].below[source]
                          : Prefix(checkpoint.Tokens(), r.tokens)) &&
           returns_memory(i);
  };
  // Full-record publication first replaces an incompatible edited tail of the
  // leased source's family, as the current cache does.
  if (record_pressure && source != limit_ &&
      Prefix(records_[source].checkpoint->Tokens(), r.tokens)) {
    std::size_t tail = limit_;
    for (std::size_t i = 0; i < limit_; ++i) {
      if (i == source || !eligible(i))
        continue;
      const auto& e = *records_[i].checkpoint;
      if (e.Compatibility() == r.compatibility && e.Input() == r.input &&
          e.Boundary() > records_[source].checkpoint->Boundary() &&
          !Prefix(e.Tokens(), r.tokens) &&
          Prefix(records_[source].checkpoint->Tokens(), e.Tokens()) &&
          (tail == limit_ || records_[i].last_used < records_[tail].last_used))
        tail = i;
    }
    if (tail != limit_)
      return tail;
  }
  // Record capacity is not byte capacity: a model with small checkpoints can
  // fill every record long before byte pressure applies its turnover rule.
  // An optional copy may then displace a conversation that it and its
  // retained descendants have not used within one turnover of the record
  // table, after every rank-eligible record. Otherwise the table freezes and
  // refuses every later retry copy and grid point.
  const auto stale = [&](std::size_t i) {
    if (!record_pressure || Continuation(r.purpose) || eligible(i) ||
        !records_[i].checkpoint || Persisting(i) ||
        std::ranges::find(r.protected_checkpoints,
                          records_[i].checkpoint->Id()) !=
            r.protected_checkpoints.end())
      return false;
    auto recency = records_[i].last_used;
    for (std::size_t j = 0; j < limit_; ++j)
      if (records_[i].below[j])
        recency = std::max(recency, records_[j].last_used);
    return clock_ - recency >= limit_;
  };
  std::size_t target = limit_;
  std::array<std::uint64_t, 6> order{};
  // Byte pressure may select a last copy while covered records remain. The
  // redundant source still advances only when every candidate is a last copy.
  std::uint32_t lowest = 3;
  for (std::size_t i = 0; i < limit_; ++i) {
    if ((!eligible(i) && !stale(i)) || i == source)
      continue;
    if (!record_pressure) {
      lowest = std::min(lowest, priority(i));
      const auto candidate = PressureOrder(i, r, priority(i));
      if (target == limit_ || candidate < order) {
        target = i;
        order = candidate;
      }
    } else if (target == limit_ || record_order(i) < record_order(target)) {
      target = i;
    }
  }
  // An optional copy saves one turn's tail, a stale last copy its
  // conversation's whole prefill (#2788). Unless the last copy is also on disk,
  // take the least recently used covered turn instead, if its conversation
  // keeps a shallower boundary and its two newest covered turns, as under byte
  // pressure.
  if (record_pressure && target != limit_ && !eligible(target) &&
      priority(target) == 3 && !index_.IsDurable(records_[target].entry)) {
    std::size_t spare = limit_;
    for (std::size_t i = 0; i < limit_; ++i) {
      const auto& e = records_[i];
      // Rank 2 already excludes live forks. `forked` also outlives a retry
      // copy the next prompt diverged from; skipping those records would take
      // the newest turns and keep the oldest.
      if (i == source || !e.checkpoint ||
          e.purpose != RetentionPurpose::kContinuation || priority(i) != 2 ||
          (spare != limit_ && e.last_used >= records_[spare].last_used) ||
          Persisting(i) ||
          std::ranges::find(r.protected_checkpoints, e.checkpoint->Id()) !=
              r.protected_checkpoints.end())
        continue;
      bool rooted = false;
      std::array<std::uint64_t, 3> turns{};
      std::size_t count = 0;
      for (std::size_t j = 0; j < limit_; ++j) {
        const auto& peer = records_[j];
        rooted |= peer.below[i];
        if (count < turns.size() && e.below[j] && Continuation(peer.purpose) &&
            peer.turn > e.turn &&
            std::find(turns.begin(), turns.begin() + count, peer.turn) ==
                turns.begin() + count)
          turns[count++] = peer.turn;
      }
      if (rooted && count == turns.size())
        spare = i;
    }
    if (spare != limit_)
      return spare;
  }
  // A disk-only capture supersedes the RAM records its tokens extend that
  // already have a disk copy: the next turn restores the deeper disk
  // checkpoint, and any other prompt that reaches one of them still
  // restores it from disk. Take the shallowest of those, which saves the
  // least prefill, before another conversation's last copy, but after
  // disposable rank-0 copies. A record with no disk copy keeps the plain
  // order: it may be a shared system/tools root that the next conversation
  // needs, or another conversation's leaf that this one extends, and
  // evicting it would demote it, pinning its backing until the write ends.
  // Forks and branch points serve other continuations and are not taken;
  // the caller protects the source and this turn's edit boundaries.
  if (r.supersedes_prefixes && !record_pressure &&
      (target == limit_ || priority(target) != 0)) {
    std::size_t superseded = limit_;
    for (std::size_t i = 0; i < limit_; ++i) {
      if (i == source || !eligible(i) || records_[i].forked || Branch(i) ||
          records_[i].purpose == RetentionPurpose::kBranchPoint)
        continue;
      const auto& checkpoint = *records_[i].checkpoint;
      if (checkpoint.Compatibility() != r.compatibility ||
          checkpoint.Input() != r.input ||
          checkpoint.Boundary() >= r.tokens.size() ||
          !Prefix(checkpoint.Tokens(), r.tokens) ||
          !index_.HasDurableCopy(checkpoint))
        continue;
      if (superseded == limit_ ||
          checkpoint.Boundary() < records_[superseded].checkpoint->Boundary() ||
          (checkpoint.Boundary() ==
               records_[superseded].checkpoint->Boundary() &&
           records_[i].last_used < records_[superseded].last_used))
        superseded = i;
    }
    if (superseded != limit_)
      return superseded;
  }
  if (target == limit_ && replaces_source)
    return source;
  // preserve_source protects byte admission while capture is incomplete. At
  // full-record publication, advance a redundant source before another
  // family's last copy regardless of that flag.
  if ((record_pressure || !r.preserve_source) && source != limit_ &&
      eligible(source) && Continuation(r.purpose) && priority(source) < 3 &&
      records_[source].checkpoint->Compatibility() == r.compatibility &&
      records_[source].checkpoint->Input() == r.input &&
      records_[source].checkpoint->Boundary() < r.tokens.size() &&
      Prefix(records_[source].checkpoint->Tokens(), r.tokens) &&
      (target == limit_ || (record_pressure ? priority(target) : lowest) == 3))
    return source;
  if (target == limit_ && source != limit_ && eligible(source) &&
      ((!record_pressure && !r.preserve_source) ||
       (record_pressure && limit_ == 1 && Continuation(r.purpose))))
    return source;
  return target;
}
void RetentionPolicy::Emit(RetentionAction action, RetentionReason reason,
                           CheckpointId id, Rows boundary,
                           RetentionPurpose purpose, std::uint32_t rank,
                           std::uint64_t used, std::size_t freed,
                           const Checkpoint* admitted) noexcept {
  const RetentionEvent event{++sequence_,
                             action,
                             reason,
                             id,
                             boundary,
                             purpose,
                             rank,
                             used,
                             freed,
                             size_,
                             ledger_.Snapshot().total_bytes,
                             RetainedPayloadBytes(),
                             admitted};
  if (sink_)
    sink_->Emit(event);
}
void RetentionPolicy::Erase(std::size_t i, RetentionReason reason,
                            std::uint32_t rank) {
  const auto unique = retained_payload_bytes_ ? UniquePayloadBytes(i) : 0;
  const auto before = ledger_.Snapshot().total_bytes;
  auto& e = records_[i];
  const auto id = e.checkpoint->Id();
  const auto boundary = e.checkpoint->Boundary();
  const auto purpose = e.purpose;
  const auto used = e.last_used;
  if (demote_ && e.persistable && !IsUnusedFrontier(e.checkpoint->Id()) &&
      (reason == RetentionReason::kByteCapacity ||
       reason == RetentionReason::kRecordCapacity) &&
      !index_.IsDurable(e.entry)) {
    try {
      demote_(e.checkpoint);
    } catch (...) {
      // Demotion is optional; pressure still releases the resident record.
    }
  }
  index_.DropResident(e.entry);
  e = {};
  for (auto& peer : records_)
    peer.below.reset(i);
  --size_;
  if (retained_payload_bytes_)
    *retained_payload_bytes_ -= unique;
  const auto after = ledger_.Snapshot().total_bytes;
  Emit(RetentionAction::kRemoved, reason, id, boundary, purpose, rank, used,
       before > after ? before - after : 0);
}
bool RetentionPolicy::Reclaim(const RetentionRequest& r) {
  if (r.new_payload_bytes > ledger_.Limits().ram_bytes)
    return false;
  const auto victim = Victim(r, false);
  if (victim == limit_)
    return false;
  Erase(victim, RetentionReason::kByteCapacity, Priority(victim, &r));
  return true;
}

bool RetentionPolicy::Admit(const RetentionRequest& r, const Capture& capture) {
  auto purpose = r.purpose;
  const auto refuse = [&](RetentionReason reason) {
    Emit(RetentionAction::kRefused, reason, {}, r.tokens.size(), purpose,
         MaxRank(purpose), 0);
    return false;
  };
  if (r.stop.stop_requested())
    return refuse(RetentionReason::kCancelled);
  if (r.tokens.empty() || r.stable > r.tokens.size() || !capture)
    return refuse(RetentionReason::kInvalid);
  const auto limits = ledger_.Limits();
  if (r.new_payload_bytes > limits.total_bytes ||
      r.new_payload_bytes > limits.ram_bytes)
    return refuse(RetentionReason::kByteCapacity);
  // ReserveSnapshot's optional-role record guard precedes its exact-match
  // search. Republishing an exact boundary still needs an eligible victim.
  if (size_ == limit_ && !Continuation(r.purpose) && Victim(r, true) == limit_)
    return refuse(RetentionReason::kRecordCapacity);
  // Exact replacement keeps explicit and inferred branch status even if
  // capture later needs space. A stale unrelated victim can permit optional
  // admission without making the exact match safe to downgrade.
  std::size_t exact = limit_;
  for (std::size_t i = 0; i < limit_; ++i) {
    const auto& e = records_[i];
    if (e.checkpoint && e.checkpoint->Compatibility() == r.compatibility &&
        e.checkpoint->Input() == r.input &&
        std::ranges::equal(e.checkpoint->Tokens(), r.tokens)) {
      exact = i;
      if (e.purpose == RetentionPurpose::kBranchPoint || Branch(i))
        purpose = RetentionPurpose::kBranchPoint;
      break;
    }
  }
  if (exact == limit_ && size_ == limit_ && Victim(r, true) == limit_)
    return refuse(RetentionReason::kRecordCapacity);
  // An exact replacement keeps its conversation's reuse.
  std::optional<std::uint64_t> reused_at;
  bool frontier_used = false, turn_reused = false;
  if (exact != limit_) {
    reused_at = records_[exact].ReusedAt();
    frontier_used = records_[exact].frontier_used;
    turn_reused = records_[exact].turn_reused;
  }
  while (true) {
    if (r.stop.stop_requested())
      return refuse(RetentionReason::kCancelled);
    try {
      auto checkpoint = capture();
      if (!checkpoint || !index_.IsResidentCoherent(*checkpoint) ||
          checkpoint->Compatibility() != r.compatibility ||
          checkpoint->Input() != r.input ||
          !std::ranges::equal(checkpoint->Tokens(), r.tokens)) {
        checkpoint.reset();
        return refuse(RetentionReason::kInvalid);
      }
      if (r.stop.stop_requested()) {
        checkpoint.reset();
        return refuse(RetentionReason::kCancelled);
      }
      std::vector<ComponentAvailability> available;
      for (const auto& c : checkpoint->Components())
        available.push_back({c.descriptor.id, true, false});
      const auto entry =
          index_.Insert(checkpoint, std::move(available), r.stable);
      if (exact != limit_ && records_[exact].checkpoint) {
        reused_at = records_[exact].ReusedAt();
        frontier_used = records_[exact].frontier_used;
        turn_reused = records_[exact].turn_reused;
        Erase(exact, RetentionReason::kExactReplacement, Priority(exact, &r));
      } else if (size_ == limit_) {
        const auto victim = Victim(r, true);
        if (victim == limit_) {
          // A disk write can pin the last eligible record during the capture.
          index_.DropResident(entry);
          checkpoint.reset();
          return refuse(RetentionReason::kRecordCapacity);
        }
        const auto source = Find(r.source);
        const bool edited =
            source != limit_ &&
            !Prefix(records_[victim].checkpoint->Tokens(), r.tokens) &&
            Prefix(records_[source].checkpoint->Tokens(),
                   records_[victim].checkpoint->Tokens());
        Erase(victim,
              edited ? RetentionReason::kEditedTail
                     : RetentionReason::kRecordCapacity,
              Priority(victim, &r));
      }
      std::size_t target = 0;
      while (records_[target].checkpoint)
        ++target;
      auto& e = records_[target];
      e = {std::move(checkpoint), entry, purpose, r.stable, ++clock_};
      e.turn = r.turn ? r.turn : clock_;
      e.persistable = r.persistable;
      // A checkpoint at the frontier this turn restored was used by that
      // restore, also when it came from disk, which no RAM Touch records.
      e.frontier_used =
          frontier_used || (r.reused && r.reused_tokens == r.tokens.size());
      e.turn_reused = turn_reused || r.reused;
      ++size_;
      // Keep each event's exact total without recounting every retained
      // checkpoint after each individual eviction or insertion.
      if (retained_payload_bytes_)
        *retained_payload_bytes_ += UniquePayloadBytes(target);
      admitted_bytes_ += UniqueBytes(target);
      e.used_bytes = admitted_bytes_;
      Relate(target);
      if (r.reused || reused_at)
        e.SetReusedAt(r.reused ? admitted_bytes_ : *reused_at);
      Emit(RetentionAction::kAdmitted, RetentionReason::kCaptured,
           e.checkpoint->Id(), e.checkpoint->Boundary(), purpose,
           Priority(target), e.last_used, 0, e.checkpoint.get());
      return true;
    } catch (const ResourceExhausted&) {
      auto target = limit_;
      if (exact != limit_ && records_[exact].checkpoint &&
          (records_[exact].checkpoint->Id() != r.source ||
           !r.preserve_source) &&
          std::ranges::find(r.protected_checkpoints,
                            records_[exact].checkpoint->Id()) ==
              r.protected_checkpoints.end())
        target = exact;
      else
        target = Victim(r, false);
      if (target == limit_)
        return refuse(RetentionReason::kByteCapacity);
      Erase(target,
            target == exact ? RetentionReason::kExactReplacement
                            : RetentionReason::kByteCapacity,
            Priority(target, &r));
    } catch (const std::exception&) {
      return refuse(RetentionReason::kCaptureFailure);
    }
  }
}
std::size_t RetentionPolicy::RetainedPayloadBytes() const noexcept {
  if (retained_payload_bytes_)
    return *retained_payload_bytes_;
  std::size_t bytes = 0;
  for (std::size_t i = 0; i < limit_; ++i) {
    if (!records_[i].checkpoint)
      continue;
    for (const auto& c : records_[i].checkpoint->Components()) {
      if (c.private_state)
        bytes += c.private_state->Bytes();
      if (c.tail)
        bytes += c.tail->Bytes();
      if (c.chunks.empty())
        continue;
      // Count a component across all retained checkpoints once. Compare live
      // references directly instead of reading IDs from cold chunk objects.
      // Sharing need not be a prefix: a reader can keep a later chunk alive
      // while earlier chunks are recreated.
      bool counted = false;
      for (std::size_t earlier = 0; earlier < i && !counted; ++earlier) {
        if (!records_[earlier].checkpoint)
          continue;
        for (const auto& peer : records_[earlier].checkpoint->Components())
          if (peer.descriptor.id == c.descriptor.id && !peer.chunks.empty()) {
            counted = true;
            break;
          }
      }
      if (counted)
        continue;
      std::array<const CheckpointComponent*, kRecordLimit> peers;
      std::size_t peer_count = 0;
      // Chunk index range across peers; windows start past row 0.
      std::size_t first = std::numeric_limits<std::size_t>::max(), rows = 0;
      for (std::size_t j = i; j < limit_; ++j) {
        if (!records_[j].checkpoint)
          continue;
        for (const auto& peer : records_[j].checkpoint->Components())
          if (peer.descriptor.id == c.descriptor.id) {
            peers[peer_count++] = &peer;
            first = std::min(first, FirstChunk(peer));
            rows = std::max(rows, FirstChunk(peer) + peer.chunks.size());
            break;
          }
      }
      for (std::size_t n = first; n < rows; ++n) {
        std::array<const CheckpointChunk*, kRecordLimit> seen;
        std::size_t seen_count = 0;
        for (std::size_t peer = 0; peer < peer_count; ++peer) {
          const auto peer_first = FirstChunk(*peers[peer]);
          if (n < peer_first || peers[peer]->chunks.size() <= n - peer_first)
            continue;
          const auto& chunk = peers[peer]->chunks[n - peer_first];
          const auto end = seen.begin() + seen_count;
          if (std::find_if(seen.begin(), end, [&](const auto* previous) {
                return chunk.SameChunk(*previous);
              }) == end) {
            seen[seen_count++] = &chunk;
            bytes += chunk.Storage().Bytes();
          }
        }
      }
    }
  }
  retained_payload_bytes_ = bytes;
  return bytes;
}
void RetentionPolicy::SetDemotion(
    std::function<void(std::shared_ptr<const Checkpoint>)> demote) {
  demote_ = std::move(demote);
}
bool RetentionPolicy::IsUnusedFrontier(CheckpointId id) const {
  const auto i = Find(id);
  return i != limit_ &&
         records_[i].checkpoint->Purpose() == CheckpointPurpose::kGenerated &&
         !records_[i].frontier_used && !records_[i].forked && !Branch(i);
}
void RetentionPolicy::Touch(CheckpointId id) {
  const auto i = Find(id);
  if (i == limit_)
    throw std::invalid_argument("unknown retained checkpoint");
  auto& e = records_[i];
  e.last_used = ++clock_;
  e.frontier_used = true;
  e.SetReusedAt(admitted_bytes_);
  e.used_bytes = admitted_bytes_;
  Emit(RetentionAction::kTouched, RetentionReason::kExplicit, id,
       e.checkpoint->Boundary(), e.purpose, Priority(i), e.last_used);
}
void RetentionPolicy::Remove(CheckpointId id) {
  const auto i = Find(id);
  if (i == limit_)
    throw std::invalid_argument("unknown retained checkpoint");
  Erase(i, RetentionReason::kExplicit, Priority(i));
}
std::uint32_t RetentionPolicy::Rank(CheckpointId id) const {
  const auto i = Find(id);
  if (i == limit_)
    throw std::invalid_argument("unknown retained checkpoint");
  return Priority(i);
}
}  // namespace gufo::cache
