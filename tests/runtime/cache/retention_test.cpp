#include "src/runtime/cache/retention.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>

#include "tests/runtime/cache/fake_adapter.hpp"
#include "tests/runtime/cache/prefix_index_fixture.hpp"
using namespace gufo::cache;
using namespace gufo::cache::testing;
namespace {
struct Log final : RetentionEventSink {
  std::vector<RetentionEvent> events;
  void Emit(const RetentionEvent& e) noexcept override { events.push_back(e); }
};
struct Fixture {
  ResourceLedger ledger{kIndexLimits};
  PrefixIndex index{ledger};
  Log log;
  RetentionPolicy policy;
  explicit Fixture(std::size_t limit = 128)
      : policy(ledger, index, &log, limit) {
    index.Register({1}, kIndexComponents);
  }
  CheckpointId Add(std::vector<Token> tokens,
                   RetentionPurpose purpose = RetentionPurpose::kContinuation,
                   Rows stable = 0, CheckpointId source = {},
                   bool preserve = true, Identity input = {}) {
    assert(policy.Admit(
        {tokens, {1}, input, purpose, stable, source, preserve, {}},
        [&] { return IndexCheckpoint(ledger, tokens, {1}, input); }));
    return log.events.back().checkpoint;
  }
  Rows Cached(std::vector<Token> tokens, Identity input = {}) {
    return index.CachedPrefixTokens(
        {{1}, tokens, InputIdentity(tokens.size(), input), 0, true});
  }
};
void Planning() {
  FakeAdapter adapter;
  struct Empty final : MutationGuard {
    void BeforeOverwrite(ComponentId, Rows, Rows) override {}
    void BeforeRelease(ComponentId, Rows, Rows) noexcept override {}
  } guard;
  auto slot = adapter.CreateSlot(guard);
  auto plan = PlanCaptures(adapter, *slot, {10000, 0, 1500, 0, true, true, {}});
  std::vector<Rows> expected{1500, 2048, 4096, 6144, 8192, 10000};
  assert(plan.size() == expected.size());
  for (std::size_t i = 0; i < plan.size(); ++i) {
    assert(plan[i].boundary == expected[i]);
    assert(plan[i].splits_pass == (plan[i].boundary == 1500));
  }
  plan = PlanCaptures(adapter, *slot, {2176, 0, 0, 0, true, true, {}});
  assert(plan.size() == 1 && plan[0].boundary == 2176);
  plan = PlanCaptures(adapter, *slot, {2177, 0, 0, 0, true, true, {}});
  assert(plan.size() == 2 && plan[0].boundary == 2048);
  plan = PlanCaptures(adapter, *slot, {5000, 4000, 4500, 4511, true, true, {}});
  assert(plan.size() == 3);  // less than 512 improvement: no learned point/grid
  plan = PlanCaptures(adapter, *slot, {6000, 4000, 4500, 4512, true, true, {}});
  assert(plan.size() == 3 && plan[1].boundary == 4500 && plan[1].required);
  plan = PlanCaptures(adapter, *slot, {6000, 4000, 4500, 4600, true, true, {}});
  assert(plan.size() == 4 && plan[2].purpose == CheckpointPurpose::kLearned);
  // A branch point may lie close to the prompt's end, unlike a learned one.
  std::array<Rows, 1> branch{5980};
  plan = PlanCaptures(adapter, *slot,
                      {6000, 4000, 4500, 0, true, false, {}, 4, branch});
  assert(plan.size() == 4 && plan[2].boundary == 5980 && !plan[2].required &&
         plan[2].purpose == CheckpointPurpose::kLearned);
  branch[0] = 4400;  // less than 512 improvement over the reused prefix
  plan = PlanCaptures(adapter, *slot,
                      {6000, 4000, 4500, 0, true, false, {}, 4, branch});
  assert(plan.size() == 3);
  branch[0] = 4100;  // coalesces with the grid point 4 tokens before it
  plan = PlanCaptures(adapter, *slot,
                      {10000, 0, 1500, 0, true, false, {}, 4, branch});
  assert(plan.size() == 6 && plan[2].boundary == 4096 &&
         plan[2].purpose == CheckpointPurpose::kLearned);
  adapter.SetPrefillPassRows(2000);
  plan = PlanCaptures(adapter, *slot, {10000, 0, 1501, 0, true, true, {}});
  assert(plan[0].boundary == 1501 && plan[0].required && plan[0].splits_pass);
  assert(plan[1].boundary == 2048 && plan[1].splits_pass);
  assert(plan[2].boundary == 4000 && !plan[2].splits_pass);
  assert(PlanCaptures(adapter, *slot, {}).empty());
  std::array<Rows, 1> retained{2048};
  plan = PlanCaptures(adapter, *slot, {4096, 0, 0, 0, true, false, retained});
  assert(plan.size() == 1 && plan[0].boundary == 4096);
  // Wide passes alone still take grid points inside them.
  adapter.SetPrefillPassRows(16384);
  plan = PlanCaptures(adapter, *slot, {10000, 0, 1500, 0, true, false, {}});
  assert(plan.size() == 6 && plan[1].boundary == 2048 && plan[1].splits_pass);
  // The adapter places optional captures inside a pass.
  adapter.SetCaptureMargin(140);
  plan = PlanCaptures(adapter, *slot, {8330, 0, 0, 0, true, false, {}});
  assert(plan.size() == 5 && plan[0].boundary == 2048 &&
         plan[2].boundary == 6144 && plan[3].boundary == 8190 &&
         plan[3].purpose == CheckpointPurpose::kGrid && plan[3].splits_pass &&
         plan[4].boundary == 8330);
  adapter.SetCaptureMargin(0);
  // A small budget keeps only the shallowest grid; a retained one still counts.
  adapter.SetPrefillPassRows(2048);
  plan = PlanCaptures(adapter, *slot,
                      {10000, 0, 1500, 0, true, false, {}, std::size_t{1}});
  assert(plan.size() == 3 && plan[1].boundary == 2048 &&
         plan[1].purpose == CheckpointPurpose::kGrid);
  plan = PlanCaptures(adapter, *slot,
                      {10000, 0, 1500, 0, true, false, retained, 1});
  assert(plan.size() == 2 && plan[1].boundary == 10000);
  assert(PlanCaptures(adapter, *slot, {10000, 0, 1500, 0, true, false, {}, 0})
             .size() == 2);
  // Room for two or more spreads them up to the deepest, where another
  // question about the same document resumes.
  plan = PlanCaptures(adapter, *slot, {10000, 0, 1500, 0, true, false, {}, 2});
  assert(plan.size() == 4 && plan[1].boundary == 4096 &&
         plan[2].boundary == 8192);
  plan = PlanCaptures(adapter, *slot, {10000, 0, 1500, 0, true, false, {}, 3});
  assert(plan.size() == 5 && plan[1].boundary == 2048 &&
         plan[2].boundary == 4096 && plan[3].boundary == 8192);
  // A budget too small for the deepest one keeps the shallowest instead, not
  // a slot for a capture it would refuse.
  plan = PlanCaptures(adapter, *slot,
                      {10000, 0, 1500, 0, true, false, {}, 2, {}, 8191});
  assert(plan.size() == 4 && plan[1].boundary == 2048 &&
         plan[2].boundary == 4096);
  // Grid points on pass ends, or halfway through a pass of 8192 rows or
  // more: each snaps to the stop before it, once, and one with none past the
  // reused prefix is dropped. Required and branch points still split passes.
  adapter.SetGridOnPassEnds(true);
  adapter.SetPrefillPassRows(16384);
  plan = PlanCaptures(adapter, *slot, {17287, 0, 0, 0, true, false, {}});
  assert(plan.size() == 3 && plan[0].boundary == 8192 &&
         plan[0].purpose == CheckpointPurpose::kGrid && plan[0].splits_pass &&
         plan[1].boundary == 16384 &&
         plan[1].purpose == CheckpointPurpose::kGrid && !plan[1].splits_pass &&
         plan[2].boundary == 17287);
  // After a reused prefix, the half is that of the pass that follows it.
  plan = PlanCaptures(adapter, *slot, {17287, 8192, 0, 0, true, false, {}});
  assert(plan.size() == 3 && plan[0].boundary == 8192 &&
         plan[1].boundary == 12288 && plan[1].splits_pass &&
         plan[2].boundary == 17287);
  adapter.SetPrefillPassRows(12000);
  plan = PlanCaptures(adapter, *slot, {17287, 0, 0, 0, true, false, {}});
  assert(plan.size() == 3 && plan[0].boundary == 4096 &&
         plan[1].boundary == 12000);
  adapter.SetPrefillPassRows(4096);
  plan = PlanCaptures(adapter, *slot, {17287, 0, 0, 0, true, false, {}});
  assert(plan.size() == 5 && plan[0].boundary == 4096 &&
         plan[3].boundary == 16384);
  adapter.SetPrefillPassRows(6000);
  plan = PlanCaptures(adapter, *slot, {17287, 0, 0, 0, true, false, {}});
  assert(plan.size() == 3 && plan[0].boundary == 6000 &&
         plan[1].boundary == 12000);
  plan = PlanCaptures(adapter, *slot, {9000, 0, 0, 0, true, false, {}});
  assert(plan.size() == 2 && plan[0].boundary == 6000);
  adapter.SetPrefillPassRows(16384);
  plan = PlanCaptures(adapter, *slot,
                      {17287, 0, 1500, 0, true, false, {}, 4, branch});
  assert(plan.size() == 5 && plan[0].boundary == 1500 && plan[0].required &&
         plan[1].boundary == 4100 && plan[2].boundary == 8192 &&
         plan[3].boundary == 16384);
  adapter.SetGridOnPassEnds(false);
  adapter.SetPrefillPassRows(2048);
  // Flash-Next keeps about 133 MB of private state per checkpoint.
  assert(GridLimit(2ULL << 30, 133'100'000) == 1);
  assert(GridLimit(8ULL << 30, 133'100'000) == 4);
  assert(GridLimit(1ULL << 30, 133'100'000) == 0);
  assert(GridLimit(1ULL << 30, 0) == 4);
  // NemoChonk's 1 GiB share beside streamed experts, about 33 MB each.
  assert(GridLimit(1ULL << 30, 33'000'000) == 2);
}
void Branches() {
  for (bool branched : {false, true}) {
    Fixture f(4);
    f.Add({9, 9, 9});
    const auto root = f.Add({1, 2, 3});
    f.Add({1, 2, 3, 4, 4});
    if (branched)
      f.Add({1, 2, 3, 5, 5});
    else
      f.Add({7, 7});
    assert(f.policy.Rank(root) == (branched ? 3 : 2));
    f.Add({8, 8, 8, 8});
    assert(f.Cached({1, 2, 3, 6}) == (branched ? 3 : 0));
    assert(f.Cached({9, 9, 9, 1}) == (branched ? 0 : 3));
  }
  {
    Fixture f(8);
    f.Add({9, 9, 9});
    f.Add({7, 7, 7});
    const auto learned = f.Add({1, 2, 3}, RetentionPurpose::kBranchPoint);
    f.Add({1, 2, 3, 4, 4});
    std::vector<Token> incoming{1, 2, 3, 5, 5};
    int attempt = 0;
    assert(f.policy.Admit(
        {incoming, {1}, {}, RetentionPurpose::kContinuation, 0, learned, false},
        [&] {
          if (!attempt++)
            throw ResourceExhausted();
          return IndexCheckpoint(f.ledger, incoming);
        }));
    assert(f.Cached({1, 2, 3, 6}) == 3 && f.Cached({9, 9, 9, 1}) == 0);
  }
  {
    Fixture f(4);
    f.Add({9, 9, 9});
    const auto shallow = f.Add({1, 2, 3}, RetentionPurpose::kBranchPoint);
    const auto deep = f.Add({1, 2, 3, 4, 5}, RetentionPurpose::kBranchPoint);
    f.Add({1, 2, 3, 4, 5, 6});
    assert(f.policy.Rank(shallow) == 2 && f.policy.Rank(deep) == 3);
    f.Add({8, 8, 8});
    assert(f.Cached({1, 2, 3, 7}) == 0 && f.Cached({1, 2, 3, 4, 5, 7}) == 5);
  }
  {
    Fixture f(2);
    f.Add({1, 2, 3}, RetentionPurpose::kBranchPoint);
    f.Add({1, 2, 3});  // exact replacement retains learned status
    const auto id = f.log.events.back().checkpoint;
    f.Add({1, 2, 3, 4});
    assert(f.policy.Rank(id) == 3);
  }
}
void RanksAndSources() {
  Fixture f(4);
  auto root = f.Add({1, 2});
  auto retry = f.Add({1, 2, 3}, RetentionPurpose::kRetry, 2);
  auto history = f.Add({1, 2, 3, 4}, RetentionPurpose::kHistory);
  auto tail = f.Add({1, 2, 3, 4, 5});
  assert(f.policy.Rank(retry) == 0 && f.policy.Rank(history) == 1 &&
         f.policy.Rank(root) == 2 && f.policy.Rank(tail) == 3);
  f.Add({7, 7});
  assert(f.log.events[f.log.events.size() - 2].checkpoint == retry);
  f.Add({8, 8});
  assert(f.log.events[f.log.events.size() - 2].checkpoint == history);
  for (const bool preserve : {true, false}) {
    Fixture g(2);
    const auto other = g.Add({9, 9});
    const auto source = g.Add({1, 2});
    g.Add({1, 2, 3}, RetentionPurpose::kContinuation, 0, source, preserve);
    assert(g.Cached({9, 9, 1}) == 2 &&
           g.log.events[g.log.events.size() - 2].checkpoint == source);
    g.policy.Touch(other);
    g.Add({7, 7});
    assert(g.Cached({9, 9, 1}) == 2);  // touch advances LRU
  }
  {
    Fixture g(3);
    const auto root_id = g.Add({1, 2});
    g.Add({9, 9});
    const auto old_tail = g.Add({1, 2, 3, 4});
    g.Add({1, 2, 5}, RetentionPurpose::kContinuation, 0, root_id);
    assert(g.log.events[g.log.events.size() - 2].checkpoint == old_tail);
    assert(g.log.events[g.log.events.size() - 2].reason ==
           RetentionReason::kEditedTail);
  }
  {
    Fixture g(1);
    g.Add({1, 2});
    std::vector<Token> t{9};
    bool called = false;
    assert(!g.policy.Admit({t, {1}, {}, RetentionPurpose::kHistory}, [&] {
      called = true;
      return IndexCheckpoint(g.ledger, t);
    }));
    assert(!called && g.policy.Size() == 1);
  }
  {
    Fixture g(2);
    auto a = g.Add({1, 2}, RetentionPurpose::kContinuation, 0, {}, true, {1});
    g.Add({1, 2, 3}, RetentionPurpose::kContinuation, 0, {}, true, {2});
    assert(g.policy.Rank(a) == 3);  // image identities never cover each other
  }
}
void ReusedExactRetryOutlivesAnUnrelatedColdRetry() {
  Fixture f;
  f.Add({1, 2, 3});
  const auto retry = f.Add({1, 2, 3, 4}, RetentionPurpose::kRetry, 3);
  assert(f.policy.Rank(retry) == 0);
  f.policy.Touch(retry);
  assert(f.policy.Rank(retry) == 3);
  const std::vector<Token> other{9, 10, 11};
  RetentionRequest request{other, {1}, {}, RetentionPurpose::kRetry};
  assert(!f.policy.Reclaim(request));
  assert(f.Cached({1, 2, 3, 4}) == 4);
}
void ReusedExactRetryYieldsToItsOwnContinuation() {
  // Reuse protection does not pin a retry against the history it started:
  // a continuation extending the exact prompt still replaces it first.
  Fixture f;
  f.Add({1, 2, 3});
  const auto retry = f.Add({1, 2, 3, 4}, RetentionPurpose::kRetry, 3);
  f.policy.Touch(retry);
  assert(f.policy.Rank(retry) == 3);
  const std::vector<Token> longer{1, 2, 3, 4, 5};
  RetentionRequest request{longer, {1}, {}, RetentionPurpose::kContinuation};
  assert(f.policy.Reclaim(request));
  assert(f.log.events.back().action == RetentionAction::kRemoved);
  assert(f.log.events.back().checkpoint == retry);
  assert(f.Cached({1, 2, 3, 4}) == 3);
}
void WarmTurnRetryCopyYieldsToItsStableBoundary() {
  // A resumed turn admits its stable boundary and a full-prompt retry copy,
  // both marked reused. Only a restore protects the retry: otherwise the
  // next pressure evicts the boundary the conversation's next turn resumes
  // from and keeps the copy only an unchanged retry can use (#1932).
  Fixture f(3);
  const std::vector<Token> stable{1, 2, 3, 4}, prompt{1, 2, 3, 4, 5, 6};
  for (const auto& [tokens, purpose] :
       {std::pair{stable, RetentionPurpose::kContinuation},
        std::pair{prompt, RetentionPurpose::kRetry}}) {
    RetentionRequest request{tokens, {1}, {}, purpose, 4};
    request.reused = true;
    request.reused_tokens = 3;
    assert(f.policy.Admit(request,
                          [&] { return IndexCheckpoint(f.ledger, tokens); }));
  }
  const auto retry = f.log.events.back().checkpoint;
  assert(f.policy.Rank(retry) == 0);
  f.Add({9, 9});
  f.Add({8, 8});
  assert(f.log.events[f.log.events.size() - 2].checkpoint == retry);
  assert(f.Cached({1, 2, 3, 4, 7}) == 4);
  // Restoring the copy still protects it, as for an unrelated cold retry.
  Fixture g;
  g.Add(stable);
  RetentionRequest request{prompt, {1}, {}, RetentionPurpose::kRetry, 4};
  request.reused = true;
  assert(g.policy.Admit(request,
                        [&] { return IndexCheckpoint(g.ledger, prompt); }));
  const auto restored = g.log.events.back().checkpoint;
  assert(g.policy.Rank(restored) == 0);
  g.policy.Touch(restored);
  assert(g.policy.Rank(restored) == 3);
}
void RestoredRetryKeepsItsProtection() {
  // A later capture of the same prompt keeps the protection a restore gave
  // it: exact replacement carries the restore over.
  const std::vector<Token> prompt{1, 2, 3, 4};
  Fixture f;
  f.Add({1, 2, 3});
  const auto retry = f.Add(prompt, RetentionPurpose::kRetry, 3);
  f.policy.Touch(retry);
  RetentionRequest request{prompt, {1}, {}, RetentionPurpose::kRetry, 3};
  request.reused = true;
  request.reused_tokens = 3;
  assert(f.policy.Admit(request,
                        [&] { return IndexCheckpoint(f.ledger, prompt); }));
  assert(f.log.events.back().checkpoint != retry);
  assert(f.policy.Rank(f.log.events.back().checkpoint) == 3);
  // A retry restored from disk has no RAM record to Touch. Its new RAM copy
  // at the restored frontier is protected like one restored from RAM.
  Fixture g;
  g.Add({1, 2, 3});
  request.reused_tokens = prompt.size();
  assert(g.policy.Admit(request,
                        [&] { return IndexCheckpoint(g.ledger, prompt); }));
  assert(g.policy.Rank(g.log.events.back().checkpoint) == 3);
}
void SharedGridBeforeTheActualDivergenceIsAFork() {
  Fixture f;
  const std::vector<Token> root(8, 7);
  const auto grid = f.Add(root, RetentionPurpose::kHistory);
  auto left = root;
  left.insert(left.end(), 8, 8);
  auto right = left;
  left.push_back(9);
  right.push_back(10);
  const auto a = f.Add(left);
  const auto b = f.Add(right);
  assert(f.policy.Rank(grid) == 3);
  // A normal retry cannot remove the only common fallback for compaction.
  RetentionRequest retry{left, {1}, {}, RetentionPurpose::kRetry};
  retry.reused = true;
  retry.reused_tokens = root.size();
  retry.source = grid;
  assert(!f.policy.Reclaim(retry));
  f.policy.Remove(a);
  assert(f.policy.Rank(grid) == 1);
  f.policy.Remove(b);
}
void LongPrefixRelationsAfterReplacement() {
  Fixture f(4);
  const std::vector<Token> prefix(131072, 7);
  auto left = prefix, right = prefix;
  left.push_back(8);
  right.push_back(9);
  const auto root = f.Add(prefix);
  const auto a = f.Add(left);
  const auto b = f.Add(right);
  assert(f.policy.Rank(root) == 3);  // both continuations need their fork
  f.policy.Remove(a);
  assert(f.policy.Rank(root) == 2);
  // Reuse the removed record's slot with a shorter, unrelated conversation.
  // Its tokens cannot be indexed at the old parent's boundary.
  const auto unrelated = f.Add({1, 2});
  assert(f.policy.Rank(root) == 2);
  f.policy.Remove(b);
  assert(f.policy.Rank(root) == 3);
  (void)f.Add(right, RetentionPurpose::kContinuation, 0, {}, true, {42});
  assert(f.policy.Rank(root) == 3);  // another input cannot cover the prefix
  f.policy.Remove(unrelated);
  f.Add(right);
  assert(f.policy.Rank(root) == 2);
  f.Add(right, RetentionPurpose::kBranchPoint);  // replace the same boundary
  assert(f.policy.Rank(root) == 2);
  f.Add({10, 11});
  f.Add({12, 13});
  assert(f.Cached(prefix) == 0);  // covered root still loses at record pressure
  assert(f.Cached(right) == right.size());
  assert(f.Cached(right, {42}) == right.size());
}
void ShortPeersDoNotCoverHistory() {
  for (const auto purpose :
       {RetentionPurpose::kContinuation, RetentionPurpose::kBranchPoint}) {
    Fixture f(3);
    const auto root = f.Add({1, 2}, purpose);
    const auto short_tail = f.Add({1, 2, 7});
    const auto history = f.Add({1, 2, 3, 4}, RetentionPurpose::kHistory);
    // A shared system prefix cannot restore the deeper history's rows.
    assert(f.policy.Rank(history) == 3);
    f.Add({1, 2, 8}, RetentionPurpose::kContinuation, 0, root);
    assert(f.log.events[f.log.events.size() - 2].checkpoint == short_tail);
    assert(f.Cached({1, 2, 3, 4, 5}) == 4);
    assert(f.Cached({1, 2, 8, 9}) == 3);
    assert(f.Cached({1, 2, 7, 9}) == 2);
  }
  {
    Fixture f(3);
    const auto history = f.Add({1, 2, 3, 4}, RetentionPurpose::kHistory);
    f.Add({1, 2, 3, 4, 5});
    assert(f.policy.Rank(history) == 1);  // a deeper peer really covers it
  }
  {
    Fixture f(3);
    const auto history =
        f.Add({1, 2, 3, 4}, RetentionPurpose::kHistory, 0, {}, true, {1});
    f.Add({1, 2, 3, 4, 5}, RetentionPurpose::kContinuation, 0, {}, true, {2});
    assert(f.policy.Rank(history) == 3);  // different inputs cannot cover it
  }
}
void HistoryBytePressureCanReplaceOldFamilies() {
  Fixture f(4);
  const auto old = f.Add({9, 9});
  f.Add({8, 8});
  std::vector<Token> history{1, 2};
  unsigned attempts = 0;
  assert(f.policy.Admit({history, {1}, {}, RetentionPurpose::kHistory}, [&] {
    if (!attempts++)
      throw ResourceExhausted();
    return IndexCheckpoint(f.ledger, history);
  }));
  assert(attempts == 2 && f.Cached({1, 2, 3}) == 2);
  assert(f.Cached({9, 9, 1}) == 0 && f.Cached({8, 8, 1}) == 2);
  assert(f.log.events[f.log.events.size() - 2].checkpoint == old);
  assert(f.log.events[f.log.events.size() - 2].reason ==
         RetentionReason::kByteCapacity);
}
void CurrentTurnKeepsItsEditBoundaries() {
  Fixture f(4);
  const auto old = f.Add({9, 9});
  const auto early = f.Add({1, 2}, RetentionPurpose::kHistory);
  const auto later = f.Add({1, 2, 3, 4}, RetentionPurpose::kHistory);
  const auto source = f.Add({1, 2, 3, 4, 5});
  std::array protected_ids{early, later};
  std::vector<Token> incoming{1, 2, 3, 4, 5, 6};
  RetentionRequest request{
      incoming, {1}, {}, RetentionPurpose::kContinuation, 0, source, true};
  request.protected_checkpoints = protected_ids;
  assert(f.policy.Reclaim(request));
  assert(f.log.events.back().checkpoint == old);
  assert(f.Cached({1, 2, 7}) == 2 && f.Cached({1, 2, 3, 4, 7}) == 4);
  // Protection lasts for the current turn only; a later independent turn may
  // reclaim these covered histories under the same finite capacity. The
  // deeper one goes first: the shallow boundary may serve other prompts.
  request.protected_checkpoints = {};
  assert(f.policy.Reclaim(request));
  assert(f.log.events.back().checkpoint == later);
  assert(f.Cached({1, 2, 7}) == 2 && f.Cached({1, 2, 3, 4, 7}) == 2);
}
std::vector<Token> Conversation(Token first, std::size_t size) {
  std::vector<Token> tokens(size, first);
  for (std::size_t i = 0; i < size; ++i)
    tokens[i] += static_cast<Token>(i * 1000);
  return tokens;
}
// Eight tokens of rows cost as much as one private state: shorter checkpoints
// are cheap to recompute relative to the budget they hold.
constexpr std::array<ComponentDescriptor, 2> kPressureComponents{
    {{{1}, 1, ComponentKind::kAppendRows, 64, 4, 0},
     {{2}, 1, ComponentKind::kPrivateState, 0, 0, 4096}}};
struct PressureFixture {
  ResourceLedger ledger;
  PrefixIndex index{ledger};
  Log log;
  RetentionPolicy policy;
  explicit PressureFixture(std::size_t ram = 1ULL << 30)
      : ledger({ram, ram, 0, ram}), policy(ledger, index, &log) {
    index.Register({1}, kPressureComponents);
  }
  // Each conversation executes separately, so no two share chunks. Admission
  // reclaims through the byte-pressure order when the ledger is full.
  CheckpointId Add(std::vector<Token> tokens,
                   RetentionPurpose purpose = RetentionPurpose::kContinuation,
                   bool reused = false, std::uint64_t turn = 0,
                   Rows reused_tokens = 0) {
    RetentionRequest request{tokens, {1}, {}, purpose};
    request.reused = reused;
    request.reused_tokens = reused_tokens;
    request.turn = turn;
    assert(policy.Admit(request, [&] {
      return IndexCheckpoint(ledger, tokens, {1}, {}, kPressureComponents);
    }));
    return log.events.back().checkpoint;
  }
  CheckpointId Reclaim(std::vector<CheckpointId> keep = {}) {
    std::vector<Token> incoming{99, 99, 99, 99, 99, 99, 99, 99, 99};
    RetentionRequest request{incoming, {1}, {}};
    request.protected_checkpoints = keep;
    assert(policy.Reclaim(request));
    return log.events.back().checkpoint;
  }
  // Admits and retires more than one RAM-budget turnover of deep
  // conversations: earlier reuse ages out, nothing retained is evicted.
  void Turnover(Token first) {
    for (std::size_t admitted = 0; admitted <= ledger.Limits().ram_bytes;
         admitted += 4096 + 16 * 64)
      policy.Remove(Add(Conversation(first++, 16)));
  }
  Rows Cached(std::vector<Token> tokens) {
    return index.CachedPrefixTokens(
        {{1}, tokens, InputIdentity(tokens.size()), 0, true});
  }
};
void CheapCheckpointsGiveWayFirst() {
  // An idle deep conversation outlives newer short requests (cache-pressure
  // idle resume) once a sixteenth of the budget was admitted after them: here
  // under one checkpoint. Retry copies still go before any cheap checkpoint.
  PressureFixture f(16 * 4096);
  const auto idle = f.Add(Conversation(1, 16));
  const auto first = f.Add(Conversation(2, 7));
  const auto second = f.Add(Conversation(3, 7));
  auto retry_tokens = Conversation(3, 7);
  retry_tokens.push_back(5);
  RetentionRequest retry{retry_tokens, {1}, {}, RetentionPurpose::kRetry, 7};
  assert(f.policy.Admit(retry, [&] {
    return IndexCheckpoint(f.ledger, retry_tokens, {1}, {},
                           kPressureComponents);
  }));
  const auto copy = f.log.events.back().checkpoint;
  assert(f.Reclaim() == copy);
  assert(f.Reclaim() == first && f.Reclaim() == second);
  assert(f.Reclaim() == idle);
}
// A new short conversation keeps its recency until a sixteenth of the budget
// is admitted after it. The next unrelated request then evicts a stale deep
// conversation instead, and the short one's follow-up still reuses its
// checkpoint (tool-mixed after the cache suites filled RAM).
void NewShortConversationKeepsRecency() {
  PressureFixture f;
  const auto idle = f.Add(Conversation(1, 16));
  const auto other = f.Add(Conversation(2, 16));
  const auto fresh = f.Add(Conversation(3, 7));
  assert(f.Reclaim() == idle);
  assert(f.Cached(Conversation(3, 7)) == 7);
  assert(f.Reclaim() == other);
  assert(f.Reclaim() == fresh);
}
// The grace protects a new short conversation against other short ones and
// against deep conversations no request reused, never against a deep one a
// request reused once its reuse aged out: that conversation's next turn would
// prefill its whole history again (cache-pressure ALPHA with DFlash2, #1932).
void NewShortConversationYieldsToAReusedDeepOne() {
  // A sixteenth of this budget is under one short checkpoint, and the short
  // conversations below admit more than the budget after the resumed one.
  PressureFixture f(16 * 4096);
  const auto resumed =
      f.Add(Conversation(1, 16), RetentionPurpose::kContinuation, true);
  const auto idle = f.Add(Conversation(2, 16));
  CheckpointId newest{};
  for (Token first = 10; first < 26; ++first)
    newest = f.Add(Conversation(first, 7));
  for (auto victim = f.Reclaim(); victim != idle; victim = f.Reclaim())
    assert(victim != resumed && victim != newest);
  assert(f.Cached(Conversation(10, 7)) == 0);
  assert(f.Cached(Conversation(25, 7)) == 7);
  assert(f.Reclaim() == newest);
  assert(f.Reclaim() == resumed);
}
// The lift above keeps each conversation's own recency as a tiebreak: two
// reused conversations both kept above a protected short checkpoint still
// leave least recently used first, not deepest first.
void LiftedConversationsKeepTheirOrder() {
  PressureFixture f(16 * 4096);
  const auto older =
      f.Add(Conversation(1, 16), RetentionPurpose::kContinuation, true);
  const auto deeper =
      f.Add(Conversation(2, 24), RetentionPurpose::kContinuation, true);
  f.Turnover(100);
  const auto shorter = f.Add(Conversation(3, 7));
  assert(f.Reclaim({shorter}) == older);
  assert(f.Reclaim({shorter}) == deeper);
}
// Only a short checkpoint within its grace window, which no request reused,
// lifts a reused conversation; an unreused deep one newer than it then
// leaves first. A cheap reused conversation is not lifted itself.
void OnlyAGracedUnreusedShortPeerLifts() {
  enum class Peer { kGraced, kAged, kRestored };
  for (const auto peer : {Peer::kGraced, Peer::kAged, Peer::kRestored}) {
    PressureFixture f(16 * 4096);
    const auto resumed =
        f.Add(Conversation(1, 16), RetentionPurpose::kContinuation, true);
    f.Turnover(100);
    const auto idle = f.Add(Conversation(2, 16));
    const auto shorter = f.Add(Conversation(3, 7));
    if (peer == Peer::kAged)
      f.policy.Remove(f.Add(Conversation(4, 16)));
    if (peer == Peer::kRestored)
      f.policy.Touch(shorter);
    const auto first = f.Reclaim({shorter});
    assert(first == (peer == Peer::kGraced ? idle : resumed));
    assert(f.Reclaim({shorter}) == (peer == Peer::kGraced ? resumed : idle));
  }
  PressureFixture f(16 * 4096);
  const auto resumed =
      f.Add(Conversation(1, 7), RetentionPurpose::kContinuation, true);
  const auto idle = f.Add(Conversation(2, 16));
  const auto shorter = f.Add(Conversation(3, 7));
  assert(f.Reclaim({shorter}) == resumed);
  assert(f.Reclaim({shorter}) == idle);
}
// Only a turn that continued from the cache lifts a conversation. A restore
// alone, such as of a shared system prompt by another conversation, keeps
// the restored checkpoint's own recency.
void RestoreAloneDoesNotLift() {
  PressureFixture f(16 * 4096);
  const auto restored = f.Add(Conversation(1, 16));
  f.policy.Touch(restored);
  f.Turnover(100);
  const auto idle = f.Add(Conversation(2, 16));
  const auto shorter = f.Add(Conversation(3, 7));
  assert(f.Reclaim({shorter}) == restored);
  assert(f.Reclaim({shorter}) == idle);
  // Exact replacement keeps the flag of the turn that continued from cache.
  PressureFixture g(16 * 4096);
  g.Add(Conversation(1, 16), RetentionPurpose::kContinuation, true);
  const auto replaced = g.Add(Conversation(1, 16));
  g.Turnover(100);
  const auto other = g.Add(Conversation(2, 16));
  const auto newest = g.Add(Conversation(3, 7));
  assert(g.Reclaim({newest}) == other);
  assert(g.Reclaim({newest}) == replaced);
}
// Reuse counts for the conversation's whole chain: a reused turn that extends
// an earlier checkpoint lifts that checkpoint too.
void ReusedTurnLiftsItsCoveredHistory() {
  PressureFixture f(16 * 4096);
  const auto stem = f.Add(Conversation(1, 16));
  const auto turn =
      f.Add(Conversation(1, 24), RetentionPurpose::kContinuation, true, 0, 16);
  f.Turnover(100);
  const auto idle = f.Add(Conversation(2, 16));
  const auto shorter = f.Add(Conversation(3, 7));
  assert(f.Reclaim({shorter, turn}) == idle);
  assert(f.Reclaim({shorter, turn}) == stem);
}
// A window is a fixed cost per checkpoint, like private state: conversations
// whose window outweighs eight times their rows give way first. Rows of 64
// bytes and a 32-row window of 1,024-byte rows: cheap below 64 tokens.
void ShortWindowCheckpointsAreCheap() {
  static constexpr std::array<ComponentDescriptor, 3> kWindowed{{
      {{1}, 1, ComponentKind::kAppendRows, 64, 4, 0},
      {{2}, 1, ComponentKind::kWindowRows, 1024, 4, 0, 32},
      {{3}, 1, ComponentKind::kPrivateState, 0, 0, 4},
  }};
  // A sixteenth of this budget is under one short checkpoint, so each one
  // ages out of its grace window when the next is admitted.
  constexpr std::size_t kRam = 16 * 16384;
  ResourceLedger ledger({kRam, kRam, 0, kRam});
  {
    PrefixIndex index{ledger};
    index.Register({1}, kWindowed);
    Log log;
    RetentionPolicy policy(ledger, index, &log);
    const auto add = [&](const std::vector<Token>& tokens) {
      const Rows n = tokens.size();
      auto history = ExecutionHistory::Cold(ledger, kWindowed, {1});
      assert(
          policy.Admit({tokens, {1}, {}, RetentionPurpose::kContinuation}, [&] {
            return history.Capture(
                {tokens,
                 InputIdentity(n),
                 {{{1}, n}, {{2}, n}, {{3}, n}},
                 CheckpointPurpose::kPrompt,
                 1},
                [&](const PayloadRequest& request) {
                  auto pool = ledger
                                  .Reserve(ResourceCategory::kBackingFree,
                                           request.bytes)
                                  .Convert();
                  auto charge = pool.ReserveBacking(request.category).Convert();
                  return Payload::Committed(std::move(charge),
                                            std::make_shared<int>(0));
                });
          }));
      return log.events.back().checkpoint;
    };
    const auto reclaim = [&] {
      const std::vector<Token> incoming(9, 99);
      assert(policy.Reclaim({incoming, {1}, {}}));
      return log.events.back().checkpoint;
    };
    const auto idle = add(Conversation(1, 80));
    const auto first = add(Conversation(2, 16));
    const auto second = add(Conversation(3, 16));
    const auto newest = add(Conversation(4, 16));
    assert(reclaim() == first && reclaim() == second);
    assert(reclaim() == idle);
    assert(reclaim() == newest);
  }
  assert(ledger.Snapshot().total_bytes == 0);
}
void ReusedCheapCheckpointKeepsRecency() {
  // A short checkpoint restored one request ago is not cheap any more: its
  // next turn would be a full miss (state-edges). It competes by recency.
  // The other short conversation is older than its grace window.
  PressureFixture f(16 * 4096);
  const auto idle = f.Add(Conversation(1, 16));
  const auto other = f.Add(Conversation(3, 7));
  const auto restored = f.Add(Conversation(2, 7));
  f.policy.Touch(restored);
  assert(f.Reclaim() == other);
  assert(f.Reclaim() == idle);
  assert(f.Reclaim() == restored);
}
void PersistingCheckpointIsNotAVictim() {
  // While a disk job writes a checkpoint, removing it frees none of its
  // storage and only drops a restorable boundary from the index.
  PressureFixture f;
  const auto older = f.Add(Conversation(1, 16));
  auto tokens = Conversation(2, 16);
  std::vector<ResourceCharge> charges;
  RetentionRequest request{tokens, {1}, {}, RetentionPurpose::kContinuation};
  assert(f.policy.Admit(request, [&] {
    auto history = ExecutionHistory::Cold(f.ledger, kPressureComponents, {1});
    std::vector<ComponentPosition> positions;
    for (const auto& d : kPressureComponents)
      positions.push_back({d.id, tokens.size()});
    return history.Capture(
        {tokens, InputIdentity(tokens.size()), positions,
         CheckpointPurpose::kPrompt, 1},
        [&](const PayloadRequest& payload) {
          auto pool =
              f.ledger.Reserve(ResourceCategory::kBackingFree, payload.bytes)
                  .Convert();
          auto charge = pool.ReserveBacking(payload.category).Convert();
          charges.push_back(charge);
          return Payload::Committed(std::move(charge),
                                    std::make_shared<int>(0));
        });
  }));
  const auto written = f.log.events.back().checkpoint;
  std::vector<PersistencePin> pins;
  for (const auto& charge : charges)
    pins.push_back(charge.PinPersistence());
  // The written checkpoint is newer, so it would otherwise go second.
  f.policy.Touch(older);
  assert(f.Reclaim() == older);
  assert(!f.policy.Reclaim({std::vector<Token>(9, 99), {1}, {}}));
  pins.clear();
  assert(f.Reclaim() == written);
}
void RetryCopyReplacesItsNearbySource() {
  // An unchanged retry restored from its stable boundary may replace that
  // boundary with the full-prompt copy (state-edges), never another
  // conversation's checkpoint, and not when the gap exceeds the framing.
  PressureFixture f;
  const auto other = f.Add(Conversation(1, 16));
  const auto stable = Conversation(2, 7);
  const auto source = f.Add(stable);
  auto retry = stable;
  retry.push_back(5);
  RetentionRequest request{retry, {1}, {}, RetentionPurpose::kRetry, 7};
  request.source = source;
  // Disk-only staging must explicitly protect its source: unlike an in-RAM
  // retry copy, it does not replace that checkpoint. The nearby-source
  // shortcut must honor this protection, too.
  const std::array protected_ids{source};
  request.protected_checkpoints = protected_ids;
  assert(!f.policy.Reclaim(request));
  assert(f.Cached(stable) == stable.size());
  assert(f.Cached(Conversation(1, 16)) == 16);
  request.protected_checkpoints = {};
  assert(f.policy.Reclaim(request));
  assert(f.log.events.back().checkpoint == source);
  assert(!f.policy.Reclaim(request));
  auto far = Conversation(1, 16);
  far.resize(16 + 65, 3);
  RetentionRequest distant{far, {1}, {}, RetentionPurpose::kRetry, 16};
  distant.source = other;
  assert(!f.policy.Reclaim(distant));
}
// The session page pool sheds checkpoints to get pages back. One whose pages
// would not come back stays, whatever its rank, and with none left that helps
// nothing is evicted (#2351).
void ReclaimKeepsRecordsThatReturnNoMemory() {
  PressureFixture f;
  std::vector<CheckpointId> added;
  for (Token first = 1; first <= 4; ++first)
    added.push_back(f.Add(Conversation(first, 16)));
  std::vector<Token> incoming{99, 99, 99, 99, 99, 99, 99, 99, 99};
  RetentionRequest request{incoming, {1}, {}};
  std::map<Token, std::size_t> asked;
  std::set<Token> returning{2, 4};
  request.returns_memory = [&](const Checkpoint& checkpoint) {
    const auto first = checkpoint.Tokens().front();
    ++asked[first];
    return returning.contains(first);
  };
  const auto evicts = [&](std::size_t conversation) {
    asked.clear();
    assert(f.policy.Reclaim(request));
    assert(f.log.events.back().checkpoint == added[conversation - 1]);
    for (const auto& [first, count] : asked)
      assert(count == 1);
  };
  // The oldest goes first; here the oldest that returns memory.
  evicts(2);
  evicts(4);
  asked.clear();
  const auto events = f.log.events.size();
  assert(!f.policy.Reclaim(request));
  assert(f.log.events.size() == events);
  assert(asked == (std::map<Token, std::size_t>{{1, 1}, {3, 1}}));
  assert(f.Cached(Conversation(1, 16)) == 16);
  assert(f.Cached(Conversation(3, 16)) == 16);
  // A protected record is not asked about.
  returning = {1, 3};
  const std::array keep{added[0]};
  request.protected_checkpoints = keep;
  evicts(3);
  assert(!asked.contains(1));
  // Without the check every record is a candidate, as before.
  request.protected_checkpoints = {};
  request.returns_memory = {};
  evicts(1);
  assert(!f.policy.Reclaim(request));
}
void ResumedRetryReclaimsCoveredHistory() {
  PressureFixture f;
  const auto old = Conversation(1, 16);
  const auto ancestor = f.Add({old.begin(), old.begin() + 8});
  f.Add(old);
  const auto unrelated = Conversation(2, 16);
  f.Add(unrelated);
  const auto fork = Conversation(3, 8);
  f.Add(fork);
  auto left = fork, right = fork;
  left.push_back(10);
  right.push_back(20);
  f.Add(left);
  f.Add(right);
  const auto current = Conversation(4, 7);
  const auto source = f.Add({current.begin(), current.begin() + 4});
  const auto stable = f.Add(current);
  const std::array protected_ids{source, stable};
  auto prompt = current;
  prompt.push_back(5);
  RetentionRequest request{prompt, {1}, {}, RetentionPurpose::kRetry, 7};
  request.protected_checkpoints = protected_ids;
  // An optional cold retry cannot evict another conversation's history.
  assert(!f.policy.Reclaim(request));
  auto longer = prompt;
  longer.resize(prompt.size() + 65, 77);
  RetentionRequest distant{longer, {1}, {}, RetentionPurpose::kRetry, 7};
  distant.reused = true;
  distant.reused_tokens = 4;
  distant.protected_checkpoints = protected_ids;
  assert(!f.policy.Reclaim(distant) &&
         "large resumed prompt displaced covered history for a retry");
  request.reused = true;
  request.reused_tokens = current.size();
  assert(f.policy.Reclaim(request) &&
         "resumed retry starved behind covered history");
  assert(f.log.events.back().checkpoint == ancestor);
  assert(f.Cached(old) == old.size());
  assert(f.Cached(unrelated) == unrelated.size());
  assert(f.Cached(fork) == fork.size());
  assert(f.Cached({current.begin(), current.begin() + 4}) == 4);
  assert(f.Cached(current) == current.size());
  // Last copies, branching prefixes and the current turn's edit boundaries
  // remain protected even if a full-prompt retry would still need more space.
  assert(!f.policy.Reclaim(request));
}
// An unchanged retry resumed from its stable boundary would save only the
// framing with a full-prompt copy. It must not evict the conversation's own
// grid below that boundary: an edit of the last turn resumes there
// (cache-edits after cache-filling suites). Its source may still advance.
void ShortRetryKeepsItsOwnEditHistory() {
  for (const bool source_protected : {true, false}) {
    PressureFixture f;
    const auto other = Conversation(1, 16);
    f.Add(other);
    const auto current = Conversation(2, 16);
    const auto grid = f.Add({current.begin(), current.begin() + 8},
                            RetentionPurpose::kHistory);
    const auto stable = f.Add(current);
    auto prompt = current;
    prompt.push_back(5);
    RetentionRequest request{prompt, {1}, {}, RetentionPurpose::kRetry, 16};
    request.reused = true;
    request.reused_tokens = current.size();
    request.source = stable;
    const std::array protected_ids{stable};
    if (source_protected)
      request.protected_checkpoints = protected_ids;
    assert(f.policy.Reclaim(request) != source_protected);
    if (!source_protected)
      assert(f.log.events.back().checkpoint == stable);
    auto edited = current;
    edited.back() = 999;
    assert(f.Cached(edited) == 8);
    assert(f.Cached(other) == other.size());
    (void)grid;
  }
}
void LongResumedRetryReclaimsOnlyOwnAncestors() {
  for (const bool named_source : {false, true}) {
    PressureFixture f;
    const auto unrelated = Conversation(1, 16);
    f.Add({unrelated.begin(), unrelated.begin() + 8});
    f.Add(unrelated);
    const auto current = Conversation(2, 16);
    const auto ancestor = f.Add({current.begin(), current.begin() + 8});
    const auto source = f.Add(current);
    auto prompt = current;
    prompt.resize(216, 77);
    const auto stable = f.Add({prompt.begin(), prompt.end() - 5});
    const std::array protected_ids{source, stable};
    RetentionRequest request{prompt, {1}, {}, RetentionPurpose::kRetry, 211};
    request.reused = true;
    request.reused_tokens = current.size();
    request.source = named_source ? source : CheckpointId{};
    request.protected_checkpoints = protected_ids;
    assert(f.policy.Reclaim(request) &&
           "long resumed retry starved behind its own covered ancestor");
    assert(f.log.events.back().checkpoint == ancestor);
    assert(f.Cached(current) == current.size());
    assert(f.Cached(unrelated) == unrelated.size());
    // The older, unrelated ancestor remains ineligible for this larger turn.
    assert(!f.policy.Reclaim(request));
  }
}
void SharedShortPrefixIsNotCheap() {
  // A new conversation sharing a short system/tools prefix must not evict
  // that prefix to admit itself (tool-agent peers).
  PressureFixture f;
  const auto idle = f.Add(Conversation(1, 16));
  const auto prefix = Conversation(2, 7);
  const auto shared = f.Add(prefix);
  auto incoming = prefix;
  incoming.insert(incoming.end(), {4, 4, 4});
  assert(f.policy.Reclaim({incoming, {1}, {}}));
  assert(f.log.events.back().checkpoint == idle);
  assert(f.Cached(incoming) == 7);
  (void)shared;
}
void UnreusedConversationKeepsItsStem() {
  // Compaction keeps a stale conversation's system prompt (cache-pressure
  // compacted): its leaf goes before its shallow history boundary. Once a
  // conversation is reused, its covered records go before any leaf.
  PressureFixture f;
  auto old_conversation = Conversation(1, 16);
  const auto old_stem =
      f.Add({old_conversation.begin(), old_conversation.begin() + 8},
            RetentionPurpose::kHistory);
  const auto old_leaf = f.Add(old_conversation);
  auto live = Conversation(2, 16);
  const auto live_stem =
      f.Add({live.begin(), live.begin() + 8}, RetentionPurpose::kHistory);
  const auto live_old = f.Add({live.begin(), live.begin() + 12});
  const auto live_leaf = f.Add(live, RetentionPurpose::kContinuation, true);
  assert(f.Reclaim() == old_leaf);
  auto compacted = old_conversation;
  compacted.resize(9);
  compacted[8] = 7;
  assert(f.Cached(compacted) == 8);
  assert(f.Reclaim() == old_stem);
  // The reused conversation drops its prior turn, then its stem, deepest
  // covered record first, before its own continuation.
  assert(f.Reclaim() == live_old && f.Reclaim() == live_stem);
  assert(f.Reclaim() == live_leaf);
}
void ForkedParentOutlivesItsChildren() {
  // Concurrent subagents share the parent turn but diverge a few tokens later
  // (cache-pressure fan-out), so the parent is no exact branch point. The
  // parent must still outlive the children for its own next turn.
  PressureFixture f;
  auto parent = Conversation(1, 12);
  const auto prior = f.Add({parent.begin(), parent.begin() + 8},
                           RetentionPurpose::kContinuation, true);
  const auto fork = f.Add(parent, RetentionPurpose::kContinuation, true);
  std::array<CheckpointId, 2> children;
  for (Token child = 0; child < 2; ++child) {
    auto tokens = parent;
    tokens.insert(tokens.end(), {500, 501, Token(600 + child), 502});
    children[child] = f.Add(tokens, RetentionPurpose::kContinuation, true);
  }
  assert(f.Reclaim() == prior);
  assert(f.Reclaim() == children[0] && f.Reclaim() == children[1]);
  parent.push_back(7);
  assert(f.Cached(parent) == 12);
  assert(f.Reclaim() == fork);
}
void ReusedRetryProtectionExpiresAfterOneTurnover() {
  // A restored exact retry stays protected for one RAM-budget turnover of
  // newly admitted bytes, then becomes a disposable retry copy again.
  constexpr std::size_t kRam = 64 * 1024;
  PressureFixture f(kRam);
  f.Add({1, 2, 3});
  const std::vector<Token> exact{1, 2, 3, 4};
  RetentionRequest request{exact, {1}, {}, RetentionPurpose::kRetry, 3};
  assert(f.policy.Admit(request, [&] {
    return IndexCheckpoint(f.ledger, exact, {1}, {}, kPressureComponents);
  }));
  const auto retry = f.log.events.back().checkpoint;
  assert(f.policy.Rank(retry) == 0);
  f.policy.Touch(retry);
  Token next = 100;
  std::size_t admitted = 0;
  constexpr std::size_t kRequest = 4096 + 16 * 64;
  // Retiring each newer conversation keeps the ledger below its limit, so
  // only the byte clock, not pressure eviction, ages the protection.
  while (admitted + kRequest < kRam) {
    assert(f.policy.Rank(retry) == 3);
    f.policy.Remove(f.Add(Conversation(next++, 16)));
    admitted += kRequest;
  }
  while (admitted < 2 * kRam) {
    f.policy.Remove(f.Add(Conversation(next++, 16)));
    admitted += kRequest;
  }
  assert(f.policy.Rank(retry) == 0);
  assert(f.Cached(exact) == 4);
}
void ReuseProtectionLastsOneTurnover() {
  // A reused conversation outlives newer one-use requests (cache-pressure UI
  // tasks) for one turnover of the RAM budget, then ages out like any other.
  constexpr std::size_t kRam = 64 * 1024;
  PressureFixture f(kRam);
  auto conversation = Conversation(1, 16);
  f.Add(conversation);
  f.policy.Touch(f.log.events.back().checkpoint);
  Token next = 100;
  std::size_t admitted = 0;
  // Unique admitted bytes per one-use request: private state plus rows.
  constexpr std::size_t kRequest = 4096 + 16 * 64;
  while (admitted + kRequest < kRam) {
    f.Add(Conversation(next++, 16));
    admitted += kRequest;
  }
  // The budget filled; least recently used order alone would have removed
  // the conversation before any of these newer requests.
  assert(std::ranges::any_of(f.log.events, [](const auto& e) {
    return e.action == RetentionAction::kRemoved;
  }));
  assert(f.Cached(conversation) == 16);
  while (admitted < 2 * kRam) {
    f.Add(Conversation(next++, 16));
    admitted += kRequest;
    assert(f.ledger.Snapshot().total_bytes <= kRam);
  }
  assert(f.Cached(conversation) == 0);
  assert(std::ranges::any_of(f.log.events, [](const auto& e) {
    return e.action == RetentionAction::kRemoved &&
           e.reason == RetentionReason::kByteCapacity;
  }));
}
void RecordSourceReplacement() {
  for (const bool preserve : {true, false}) {
    Fixture f(1);
    const auto source = f.Add({1, 2});
    f.Add({1, 2, 3}, RetentionPurpose::kContinuation, 0, source, preserve);
    assert(f.Cached({1, 2, 3, 4}) == 3);
    assert(f.log.events[f.log.events.size() - 2].checkpoint == source);
  }
  // The byte-pressure flag remains effective while capture is incomplete.
  Fixture f(4);
  const auto other = f.Add({9, 9});
  const auto source = f.Add({1, 2});
  std::vector<Token> incoming{1, 2, 3};
  int attempt = 0;
  assert(f.policy.Admit(
      {incoming, {1}, {}, RetentionPurpose::kContinuation, 0, source, true},
      [&] {
        if (!attempt++)
          throw ResourceExhausted();
        return IndexCheckpoint(f.ledger, incoming);
      }));
  assert(f.log.events[f.log.events.size() - 2].checkpoint == other);
  assert(f.policy.Rank(source) == 2);
}
void FullOptionalExactReplacement() {
  for (const auto purpose :
       {RetentionPurpose::kRetry, RetentionPurpose::kHistory}) {
    Fixture f(4);
    const std::vector<Token> root{1, 2};
    const auto id = f.Add(root);
    f.Add({1, 2, 3});
    f.Add({1, 2, 4});
    f.Add({9, 9});
    for (int i = 0; i < 4; ++i)
      f.policy.Touch(id);
    assert(f.policy.Rank(id) == 3);
    // The stale unrelated conversation permits optional admission, but an
    // exact replacement must preserve this freshly used inferred fork.
    assert(f.policy.Admit({root, {1}, {}, purpose, 0, id},
                          [&] { return IndexCheckpoint(f.ledger, root); }));
    const auto replacement = f.log.events.back().checkpoint;
    assert(f.log.events.back().purpose == RetentionPurpose::kBranchPoint);
    assert(f.policy.Rank(replacement) == 3);
    assert(f.policy.Size() == 4 && f.Cached({9, 9, 1}) == 2);
    f.Add({8, 8});
    assert(f.Cached({1, 2, 5}) == 2);
  }
  for (const auto purpose :
       {RetentionPurpose::kRetry, RetentionPurpose::kHistory}) {
    for (const std::size_t limit : {1U, 2U}) {
      Fixture f(limit);
      const std::vector<Token> root{1, 2};
      const auto id = f.Add(root);
      if (limit == 2)
        f.Add({9, 9});
      bool called = false;
      assert(!f.policy.Admit({root, {1}, {}, purpose, 0, id}, [&] {
        called = true;
        return IndexCheckpoint(f.ledger, root);
      }));
      assert(!called && f.policy.Size() == limit && f.Cached({1, 2, 5}) == 2);
      assert(f.log.events.back().reason == RetentionReason::kRecordCapacity);
    }
  }
  {
    Fixture f(3);
    const std::vector<Token> root{1, 2};
    const auto id = f.Add(root);
    f.Add({1, 2, 3});
    f.Add({1, 2, 4});
    f.policy.Touch(
        id);  // mirrors Acquire's use before its optional reservation
    assert(f.policy.Rank(id) == 3);
    assert(!f.policy.Admit({root, {1}, {}, RetentionPurpose::kHistory, 0, id},
                           [&] { return IndexCheckpoint(f.ledger, root); }));
    assert(f.policy.Rank(id) == 3);
    f.Add({9, 9});
    assert(f.Cached({1, 2, 5}) == 2);
  }
  {
    Fixture f(1);
    const std::vector<Token> root{1, 2};
    const auto id = f.Add(root, RetentionPurpose::kBranchPoint);
    assert(!f.policy.Admit({root, {1}, {}, RetentionPurpose::kRetry, 0, id},
                           [&] { return IndexCheckpoint(f.ledger, root); }));
    assert(f.log.events.back().purpose == RetentionPurpose::kRetry &&
           f.log.events.back().rank == 0);
  }
  {
    // The original guard permits an optional exact replacement if another
    // eligible record exists; an exact learned point must stay learned.
    Fixture f(3);
    const auto id = f.Add({1, 2}, RetentionPurpose::kBranchPoint);
    f.Add({7}, RetentionPurpose::kHistory);
    f.Add({7, 8});
    const std::vector<Token> root{1, 2};
    assert(f.policy.Admit({root, {1}, {}, RetentionPurpose::kHistory, 0, id},
                          [&] { return IndexCheckpoint(f.ledger, root); }));
    assert(f.policy.Rank(f.log.events.back().checkpoint) == 3);
    assert(f.policy.Size() == 3);
  }
}
void FailureAndReplay() {
  ResourceLedger ledger{kIndexLimits};
  {
    PrefixIndex index{ledger};
    index.Register({1}, kIndexComponents);
    Log log;
    {
      RetentionPolicy policy(ledger, index, &log, 2);
      std::vector<Token> t{1, 2, 3};
      std::stop_source stop;
      stop.request_stop();
      bool called = false;
      assert(!policy.Admit({t,
                            {1},
                            {},
                            RetentionPurpose::kContinuation,
                            0,
                            {},
                            true,
                            stop.get_token()},
                           [&] {
                             called = true;
                             return IndexCheckpoint(ledger, t);
                           }));
      assert(!called);
      assert(!policy.Admit({t, {1}, {}},
                           [&]() -> std::shared_ptr<const Checkpoint> {
                             throw std::runtime_error("transfer");
                           }));
      assert(policy.Size() == 0);
      assert(policy.Admit({t, {1}, {}},
                          [&] { return IndexCheckpoint(ledger, t); }));
      const auto id = log.events.back().checkpoint;
      auto pin = index.Lookup({{1}, t, InputIdentity(t.size())});
      const auto before = ledger.Snapshot().total_bytes;
      assert(policy.RetainedPayloadBytes() > 0);
      policy.Remove(id);
      assert(policy.RetainedPayloadBytes() == 0);
      assert(log.events.back().retained_payload_bytes == 0);
      assert(pin.selected && pin.selected->checkpoint->IsValid());
      assert(log.events.back().unique_bytes_freed ==
             before - ledger.Snapshot().total_bytes);
      assert(log.events.back().unique_bytes_freed <
             pin.selected->checkpoint->MetadataBytes());
      pin = {};
      assert(policy.Admit({t, {1}, {}},
                          [&] { return IndexCheckpoint(ledger, t); }));
      policy.Touch(log.events.back().checkpoint);
    }
    std::map<std::uint64_t, std::uint64_t> retained;
    std::uint64_t sequence = 0;
    for (const auto& e : log.events) {
      assert(e.sequence == ++sequence);
      if (e.action == RetentionAction::kAdmitted)
        assert(retained.emplace(e.checkpoint.value, e.last_used).second);
      if (e.action == RetentionAction::kTouched) {
        assert(retained.contains(e.checkpoint.value));
        retained[e.checkpoint.value] = e.last_used;
      }
      if (e.action == RetentionAction::kRemoved)
        assert(retained.erase(e.checkpoint.value) == 1);
      assert(retained.size() == e.retained_records);
    }
    assert(retained.empty());
  }
  assert(ledger.Snapshot().total_bytes == 0);
}
void ImpossibleAndAllocationFailure() {
  Fixture f(1);
  const auto id = f.Add({1, 2});
  std::vector<Token> incoming{9};
  RetentionRequest r{incoming, {1}, {}};
  r.new_payload_bytes = kIndexLimits.total_bytes + 1;
  bool called = false;
  assert(!f.policy.Admit(r, [&] {
    called = true;
    return IndexCheckpoint(f.ledger, incoming);
  }));
  assert(!called && f.policy.Size() == 1 && f.Cached({1, 2, 3}) == 2);
  r.new_payload_bytes = 32;
  assert(!f.policy.Admit(r, []() -> std::shared_ptr<const Checkpoint> {
    throw std::bad_alloc();
  }));
  assert(f.policy.Size() == 1 && f.policy.Rank(id) == 3);
  assert(f.log.events.back().reason == RetentionReason::kCaptureFailure);
}
void CapacityAndSharing() {
  // Exact runtime payloads through the fake adapter; shared full chunks remain
  // identical and state/tails are fresh copies. Delayed copies finish before
  // the next Append changes recurrent state.
  ResourceLedger ledger{kIndexLimits};
  {
    FakeAdapter adapter;
    FakeStream stream{true};
    LeasedSlot slot(ledger, adapter, stream, {1});
    auto lease = slot.Acquire();
    PrefixIndex index{ledger};
    index.Register(adapter.CompatibilityIdentity(), adapter.Components());
    Log log;
    RetentionPolicy policy(ledger, index, &log);
    auto history = ExecutionHistory::Cold(ledger, adapter.Components(),
                                          adapter.CompatibilityIdentity());
    std::vector<Token> tokens;
    std::size_t copies = 0;
    auto capture = [&] {
      return history.Capture(
          {tokens, InputIdentity(tokens.size()),
           adapter.Positions(lease.Execution()), CheckpointPurpose::kPrompt, 3},
          [&](const PayloadRequest& r) {
            auto pool = ledger.Reserve(ResourceCategory::kBackingFree, r.bytes)
                            .Convert();
            auto reservation = pool.ReserveBacking(r.category);
            auto bytes = std::make_shared<std::vector<std::byte>>(r.bytes);
            auto copy =
                r.category == ResourceCategory::kPrivateState
                    ? adapter.CapturePrivate(lease.Execution(), r.component,
                                             *bytes, stream)
                    : adapter.CopyRowsOut(lease.Execution(), r.component,
                                          r.first, r.end, *bytes, stream);
            assert(copy.Wait() == TransferResult::kSucceeded);
            ++copies;
            return Payload::Committed(reservation.Convert(), bytes);
          });
    };
    for (int turn = 0; turn < 2; ++turn) {
      std::vector<Token> more{1, 2, 3, 4};
      adapter.Append(lease.Execution(), more, more);
      tokens.insert(tokens.end(), more.begin(), more.end());
      assert(
          policy.Admit({tokens, adapter.CompatibilityIdentity(), {}}, capture));
    }
    assert(copies == 6);  // target+draft chunks and recurrent state each turn
    auto hits = index.Lookup({adapter.CompatibilityIdentity(), tokens,
                              InputIdentity(tokens.size())});
    assert(hits.candidates.size() == 2);
    assert(hits.candidates[0].checkpoint->Components()[0].chunks[0].Id() ==
           hits.candidates[1].checkpoint->Components()[0].chunks[0].Id());
  }
  assert(ledger.Snapshot().total_bytes == 0);
  // A simulated byte-admission failure chooses the same rank/LRU victim and
  // retries only at the same boundary. Pinned storage frees no payload bytes.
  Fixture f(4);
  const auto first = f.Add({1, 2});
  f.Add({9, 9});
  std::vector<Token> t{7, 7};
  int attempts = 0;
  assert(f.policy.Admit({t, {1}, {}}, [&] {
    if (!attempts++)
      throw ResourceExhausted();
    return IndexCheckpoint(f.ledger, t);
  }));
  assert(attempts == 2 &&
         f.log.events[f.log.events.size() - 2].checkpoint == first);
  assert(f.log.events[f.log.events.size() - 2].reason ==
         RetentionReason::kByteCapacity);
}
void InvalidInventoriesPreserveReplacement() {
  for (int fault = 0; fault < 5; ++fault) {
    Fixture f(1);
    const std::vector<Token> tokens{1, 2, 3, 4};
    const auto original = f.Add(tokens);
    auto components = std::vector<ComponentDescriptor>(kIndexComponents.begin(),
                                                       kIndexComponents.end());
    if (fault == 0)
      components.resize(1);
    if (fault == 1)
      ++components[0].layout_version;
    if (fault == 2)
      ++components[0].row_bytes;
    if (fault == 3)
      ++components[0].rows_per_chunk;
    const auto before = f.ledger.Snapshot().total_bytes;
    assert(!f.policy.Admit({tokens, {1}, {}}, [&] {
      return IndexCheckpoint(
          f.ledger, tokens, {1}, {}, components,
          fault == 4 ? std::optional<Rows>{3} : std::nullopt);
    }));
    assert(f.policy.Size() == 1 && f.Cached(tokens) == tokens.size());
    assert(f.policy.Rank(original) == 3);
    assert(f.ledger.Snapshot().total_bytes == before);
    assert(f.log.events.back().action == RetentionAction::kRefused &&
           f.log.events.back().reason == RetentionReason::kInvalid);
    assert(f.log.events.back().ledger_bytes == before);
  }
}
void SharedChunkAccounting() {
  for (const std::size_t chunks : {0, 1, 7, 64, 2048}) {
    constexpr std::size_t capacity = 64ULL << 20;
    ResourceLedger ledger({capacity, capacity, 0, capacity});
    constexpr std::array<ComponentDescriptor, 3> components{
        {{{1}, 1, ComponentKind::kAppendRows, 8, 4, 0},
         {{2}, 1, ComponentKind::kAppendRows, 16, 8, 0},
         {{3}, 1, ComponentKind::kPrivateState, 0, 0, 32}}};
    PrefixIndex index(ledger);
    index.Register({1}, components);
    Log log;
    RetentionPolicy policy(ledger, index, &log);
    const auto capture = [&](ExecutionHistory& history,
                             const std::vector<Token>& tokens) {
      const auto end = tokens.size();
      return history.Capture(
          {tokens,
           InputIdentity(end),
           {{{1}, end}, {{2}, end}, {{3}, end}},
           CheckpointPurpose::kPrompt,
           3},
          [&](const PayloadRequest& r) {
            auto pool = ledger.Reserve(ResourceCategory::kBackingFree, r.bytes)
                            .Convert();
            return Payload::Committed(pool.ReserveBacking(r.category).Convert(),
                                      std::make_shared<int>(0));
          });
    };
    std::vector<std::shared_ptr<const Checkpoint>> retained;
    const auto check = [&] {
      // Independent exhaustive oracle: count each actual chunk identity once,
      // without relying on lineage, prefix length or record insertion order.
      std::set<std::uint64_t> seen;
      std::size_t expected = 0;
      for (const auto& checkpoint : retained)
        for (const auto& c : checkpoint->Components()) {
          if (c.private_state)
            expected += c.private_state->Bytes();
          if (c.tail)
            expected += c.tail->Bytes();
          for (const auto& chunk : c.chunks)
            if (seen.insert(chunk.Id().value).second)
              expected += chunk.Storage().Bytes();
        }
      assert(policy.RetainedPayloadBytes() == expected);
      assert(log.events.back().retained_payload_bytes == expected);
    };
    const auto admit = [&](std::shared_ptr<const Checkpoint> checkpoint) {
      assert(policy.Admit({checkpoint->Tokens(), {1}, {}},
                          [&] { return checkpoint; }));
      retained.push_back(std::move(checkpoint));
      check();
    };
    auto history = ExecutionHistory::Cold(ledger, components, {1});
    std::vector<Token> tokens(chunks * 4 + 1, 1);
    const auto root = capture(history, tokens);
    tokens.resize(tokens.size() + chunks * 4 + 3, 2);
    const auto branch = capture(history, tokens);
    admit(branch);  // Deepest first; shorter shared prefixes arrive later.
    admit(root);
    auto sibling = ExecutionHistory::Restored(ledger, *root);
    tokens.assign(root->Tokens().begin(), root->Tokens().end());
    tokens.resize(tokens.size() + chunks * 8 + 5, 3);
    admit(capture(sibling, tokens));
    auto child = ExecutionHistory::Restored(ledger, *branch);
    tokens.assign(branch->Tokens().begin(), branch->Tokens().end());
    tokens.resize(tokens.size() + chunks * 4 + 7, 4);
    admit(capture(child, tokens));
    auto unrelated = ExecutionHistory::Cold(ledger, components, {1});
    tokens.assign(chunks * 4 + 11, 9);
    admit(capture(unrelated, tokens));
    // Removing records changes which owner accounts for shared bytes. External
    // checkpoint handles keep storage alive, but no longer count as retained.
    for (const std::size_t remove : {1, 0, 1, 0, 0}) {
      const auto id = retained[remove]->Id();
      retained.erase(retained.begin() + remove);
      policy.Remove(id);
      check();
      if (!retained.empty()) {
        policy.Touch(retained.back()->Id());
        check();
      }
    }
    assert(policy.Size() == 0);
    if (chunks == 7) {
      // Exercise repeated incremental additions/removals across many shared
      // checkpoints. Keep external owners alive so ledger release cannot
      // stand in for the logical retained-byte total.
      auto growing = ExecutionHistory::Cold(ledger, components, {1});
      std::vector<std::shared_ptr<const Checkpoint>> saved;
      tokens.clear();
      for (std::size_t n = 0; n < 40; ++n) {
        tokens.resize((n + 1) * 4 + 1, 71);
        saved.push_back(capture(growing, tokens));
        admit(saved.back());
      }
      for (std::size_t n = 0; n < saved.size(); ++n) {
        const auto& checkpoint = saved[n * 17 % saved.size()];
        const auto found =
            std::find(retained.begin(), retained.end(), checkpoint);
        assert(found != retained.end());
        retained.erase(found);
        policy.Remove(checkpoint->Id());
        check();
      }
      for (auto it = saved.rbegin(); it != saved.rend(); ++it)
        admit(*it);
      while (!retained.empty()) {
        const auto id = retained.back()->Id();
        retained.pop_back();
        policy.Remove(id);
        check();
      }
      assert(policy.Size() == 0);
    }
    if (chunks == 0) {
      // A reader may retain only a late chunk after the source checkpoint
      // disappears. Two restored histories then recreate earlier chunks
      // independently while still sharing that late chunk.
      auto source = ExecutionHistory::Cold(ledger, components, {1});
      tokens.assign(8, 41);
      auto original = capture(source, tokens);
      auto left = ExecutionHistory::Restored(ledger, *original);
      auto right = ExecutionHistory::Restored(ledger, *original);
      auto late = original->Components()[0].chunks.back().PinReader();
      original.reset();
      tokens.push_back(42);
      admit(capture(left, tokens));
      tokens.back() = 43;
      admit(capture(right, tokens));
      assert(retained[0]->Components()[0].chunks[0].Id() !=
             retained[1]->Components()[0].chunks[0].Id());
      assert(retained[0]->Components()[0].chunks[1].Id() ==
             retained[1]->Components()[0].chunks[1].Id());
    }
  }
}
void RealCapacityAndUniqueAdmission() {
  ResourceLedger ledger({32768, 32768, 0, 0});
  {
    constexpr std::array<ComponentDescriptor, 2> components{
        {{{1}, 1, ComponentKind::kAppendRows, 1024, 4, 0},
         {{2}, 1, ComponentKind::kPrivateState, 0, 0, 32}}};
    PrefixIndex index(ledger);
    index.Register({1}, components);
    Log log;
    RetentionPolicy policy(ledger, index, &log);
    auto history = ExecutionHistory::Cold(ledger, components, {1});
    std::vector<Token> tokens;
    for (std::size_t end = 4; end <= 12; end += 4) {
      tokens.resize(end, 1);
      std::vector<ComponentPosition> positions{{{1}, end}, {{2}, end}};
      auto bytes = history.NewPayloadBytes(positions);
      assert(bytes == 4096 + 32);
      RetentionRequest request{tokens, {1}, {}};
      request.new_payload_bytes = bytes;
      assert(policy.Admit(request, [&] {
        return history.Capture(
            {tokens, InputIdentity(end), positions, CheckpointPurpose::kPrompt,
             3},
            [&](const PayloadRequest& r) {
              auto pool =
                  ledger.Reserve(ResourceCategory::kBackingFree, r.bytes)
                      .Convert();
              return Payload::Committed(
                  pool.ReserveBacking(r.category).Convert(),
                  std::make_shared<int>(0));
            });
      }));
      assert(policy.RetainedPayloadBytes() == end * 1024 + end / 4 * 32);
      assert(log.events.back().retained_payload_bytes ==
             policy.RetainedPayloadBytes());
    }
    assert(policy.Size() == 3);
    assert(policy.RetainedPayloadBytes() == 12 * 1024 + 3 * 32);
    const auto latest = log.events.back().checkpoint;
    policy.Touch(latest);
    assert(log.events.back().retained_payload_bytes == 12 * 1024 + 3 * 32);
    assert(ledger.Snapshot().total_bytes <= 32768);
    // An independent large branch needs real reclamation, with no simulated
    // pressure exception. Full payload exceeds the old available capacity.
    tokens.assign(16, 9);
    auto cold = ExecutionHistory::Cold(ledger, components, {1});
    std::vector<ComponentPosition> positions{{{1}, 16}, {{2}, 16}};
    RetentionRequest request{tokens, {1}, {}};
    request.new_payload_bytes = cold.NewPayloadBytes(positions);
    assert(policy.Admit(request, [&] {
      return cold.Capture(
          {tokens, InputIdentity(tokens.size()), positions,
           CheckpointPurpose::kPrompt, 3},
          [&](const PayloadRequest& r) {
            auto pool = ledger.Reserve(ResourceCategory::kBackingFree, r.bytes)
                            .Convert();
            return Payload::Committed(pool.ReserveBacking(r.category).Convert(),
                                      std::make_shared<int>(0));
          });
    }));
    assert(std::ranges::any_of(log.events, [](const auto& e) {
      return e.action == RetentionAction::kRemoved &&
             e.reason == RetentionReason::kByteCapacity;
    }));
    assert(ledger.Snapshot().total_bytes <= 32768);
  }
  assert(ledger.Snapshot().total_bytes == 0);
  {
    Fixture f;
    for (Token token = 1; token <= 129; ++token)
      f.Add({token});
    assert(f.policy.Size() == 128 && f.Cached({1}) == 0 &&
           f.Cached({129}) == 1);
  }
}
}  // namespace
// Window chunks shared at different vector positions count once, both when
// the retained total is computed and when admission and removal update it.
std::size_t DistinctPayloadBytes(
    std::initializer_list<const Checkpoint*> checkpoints) {
  std::vector<const CheckpointChunk*> seen;
  std::size_t bytes = 0;
  for (const auto* checkpoint : checkpoints)
    for (const auto& c : checkpoint->Components()) {
      for (const auto& chunk : c.chunks)
        if (std::ranges::none_of(seen, [&](const auto* other) {
              return chunk.SameChunk(*other);
            })) {
          seen.push_back(&chunk);
          bytes += chunk.Storage().Bytes();
        }
      if (c.tail)
        bytes += c.tail->Bytes();
      if (c.private_state)
        bytes += c.private_state->Bytes();
    }
  return bytes;
}
void WindowPeersAlignByRow() {
  static constexpr std::array<ComponentDescriptor, 3> kWindowed{{
      {{1}, 1, ComponentKind::kAppendRows, 4, 4, 0},
      {{2}, 1, ComponentKind::kWindowRows, 8, 4, 0, 6},
      {{3}, 1, ComponentKind::kPrivateState, 0, 0, 32},
  }};
  ResourceLedger ledger{kIndexLimits};
  {
    PrefixIndex index{ledger};
    index.Register({2}, kWindowed);
    Log log;
    RetentionPolicy policy(ledger, index, &log);
    auto history = ExecutionHistory::Cold(ledger, kWindowed, {2});
    const std::vector<Token> tokens(14, 1);
    std::shared_ptr<const Checkpoint> early, late;
    const auto capture = [&](Rows n) {
      return history.Capture(
          {std::span(tokens).first(n),
           InputIdentity(n),
           {{{1}, n}, {{2}, n}, {{3}, n}},
           CheckpointPurpose::kPrompt,
           1},
          [&](const PayloadRequest& request) {
            auto pool =
                ledger.Reserve(ResourceCategory::kBackingFree, request.bytes)
                    .Convert();
            auto charge = pool.ReserveBacking(request.category).Convert();
            return Payload::Committed(std::move(charge),
                                      std::make_shared<int>(0));
          });
    };
    // Window chunks [4, 8) and [8, 12), then only [8, 12): one shared chunk
    // at index 1 of the first checkpoint and index 0 of the second.
    assert(policy.Admit(
        {std::span(tokens).first(13), {2}, {}, RetentionPurpose::kHistory},
        [&] { return early = capture(13); }));
    assert(policy.RetainedPayloadBytes() == DistinctPayloadBytes({&*early}));
    assert(policy.Admit(
        {std::span(tokens).first(14), {2}, {}, RetentionPurpose::kHistory},
        [&] { return late = capture(14); }));
    assert(policy.Size() == 2);
    assert(early->Components()[1].chunks[1].SameChunk(
        late->Components()[1].chunks[0]));
    assert(policy.RetainedPayloadBytes() ==
           DistinctPayloadBytes({&*early, &*late}));
    policy.Remove(early->Id());
    assert(policy.RetainedPayloadBytes() == DistinctPayloadBytes({&*late}));
    policy.Remove(late->Id());
    assert(policy.RetainedPayloadBytes() == 0);
  }
  assert(ledger.Snapshot().total_bytes == 0);
}
void PinDuringCaptureRefusesRecord() {
  // A disk write may pin the last record a capture could replace after its
  // admission was checked. The table is full then, and nothing is lost.
  Fixture f(1);
  const std::vector<Token> held{1, 2}, incoming{7, 7};
  std::shared_ptr<const Checkpoint> record;
  assert(f.policy.Admit({held, {1}, {}, RetentionPurpose::kContinuation}, [&] {
    return record = IndexCheckpoint(f.ledger, held);
  }));
  std::optional<PersistencePin> write;
  const auto admit = [&](bool pin) {
    return f.policy.Admit(
        {incoming, {1}, {}, RetentionPurpose::kContinuation}, [&] {
          if (pin)
            for (const auto& c : record->Components())
              if (c.private_state)
                write.emplace(
                    c.private_state->CommittedCharge().PinPersistence());
          return IndexCheckpoint(f.ledger, incoming);
        });
  };
  assert(!admit(true) && write);
  assert(f.log.events.back().action == RetentionAction::kRefused &&
         f.log.events.back().reason == RetentionReason::kRecordCapacity);
  assert(f.policy.Size() == 1 && f.Cached({1, 2, 5}) == 2 &&
         f.Cached({7, 7, 5}) == 0);
  write.reset();
  assert(admit(false));
  assert(f.policy.Size() == 1 && f.Cached({1, 2, 5}) == 0 &&
         f.Cached({7, 7, 5}) == 2);
}
void RecordTurnoverAdmitsOptionalCopies() {
  // Small checkpoints fill every record before byte pressure. A conversation
  // unused for one record-table turnover then gives way to an optional copy;
  // a retained descendant's use keeps its ancestors.
  for (const auto purpose :
       {RetentionPurpose::kRetry, RetentionPurpose::kHistory}) {
    Fixture f(4);
    f.Add({1, 2});
    const auto child = f.Add({1, 2, 3});
    f.Add({7, 7});
    const auto last = f.Add({8, 8});
    const auto admit = [&](std::vector<Token> tokens,
                           RetentionPurpose purpose) {
      return f.policy.Admit({tokens, {1}, {}, purpose},
                            [&] { return IndexCheckpoint(f.ledger, tokens); });
    };
    assert(!admit({9, 9, 9}, purpose));
    assert(f.log.events.back().reason == RetentionReason::kRecordCapacity);
    for (int i = 0; i < 2; ++i) {
      f.policy.Touch(child);
      f.policy.Touch(last);
    }
    assert(admit({9, 9, 9}, purpose));
    assert(f.Cached({7, 7, 1}) == 0 && f.Cached({1, 2, 5}) == 2);
    assert(f.Cached({1, 2, 3, 4}) == 3 && f.Cached({8, 8, 1}) == 2);
    const auto removed = f.log.events[f.log.events.size() - 2];
    assert(removed.action == RetentionAction::kRemoved &&
           removed.reason == RetentionReason::kRecordCapacity);
    // Every remaining conversation was used within the last turnover.
    assert(!admit({6, 6, 6}, RetentionPurpose::kHistory));
    assert(f.policy.Size() == 4);
  }
}
void RecentCoveredTurnsSurviveOlderHistory() {
  PressureFixture f;
  const auto whole = Conversation(1, 32);
  const auto add = [&](std::size_t n, std::uint64_t turn) {
    return f.Add({whole.begin(), whole.begin() + n},
                 RetentionPurpose::kContinuation, true, turn);
  };
  const auto old = add(8, 1);
  // Three captures within one turn do not expire the preceding edit fallback.
  const auto previous = add(12, 2);
  add(16, 3);
  add(20, 3);
  add(24, 3);
  assert(f.Reclaim() != previous);
  // Another completed turn supersedes turn 1, before the two recent turns.
  add(28, 4);
  assert(f.Reclaim() == old);
  auto edit = whole;
  edit[13] += 1;
  assert(f.Cached(edit) == 12);
}
void PressureDemotionRespectsDiskOptOut() {
  PressureFixture f;
  const auto tokens = Conversation(1, 16);
  RetentionRequest request{tokens, {1}, {}};
  request.persistable = false;
  assert(f.policy.Admit(request, [&] {
    return IndexCheckpoint(f.ledger, tokens, {1}, {}, kPressureComponents);
  }));
  const auto opted_out = f.log.events.back().checkpoint;
  const auto allowed = f.Add(Conversation(2, 16));
  std::shared_ptr<const Checkpoint> demoted;
  f.policy.SetDemotion(
      [&](auto checkpoint) { demoted = std::move(checkpoint); });
  assert(f.Reclaim() == opted_out && !demoted);
  assert(f.Reclaim() == allowed && demoted && demoted->Id() == allowed);
  assert(f.Cached(Conversation(2, 16)) == 0);
  demoted.reset();
}
void CostIntervals() {
  const CostEstimate cost{0.001, 0.002, 96e9, 3.3e9};
  const auto first = cost.PrefillSeconds(0, 50000);
  const auto second = cost.PrefillSeconds(50000, 100000);
  assert(std::abs(first - 75) < 1e-12);
  assert(std::abs(second - 125) < 1e-12);
  assert(cost.PrefillSeconds(0, 100000) == first + second);
  assert(cost.PrefillSeconds(100000, 100000) == 0);
  assert(cost.RestoreSeconds(3300000000ULL, true) == 1);
  assert(cost.RestoreSeconds(96000000000ULL, false) == 1);
  bool rejected = false;
  try {
    (void)cost.PrefillSeconds(9, 8);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  assert(rejected);
}
// A disk-only capture takes ahead of other conversations only the RAM
// records its tokens extend that have a disk copy (tiered_test covers
// those). Without one, a record keeps the plain pressure order: a shared
// tools root that no other branch extends yet outlives another
// conversation's stale leaf, since the next conversation needs it and
// evicting it would demote it.
void DiskCaptureKeepsPrefixesWithoutDiskCopy() {
  const std::vector<Token> capture{1, 2, 3, 4, 5, 6, 7, 8};
  // Each run's removals, as positions in the order the records were added.
  std::vector<std::size_t> orders[2];
  for (const bool supersedes : {false, true}) {
    // The fixture has no disk, so no record has a disk copy.
    Fixture f(8);
    const auto other = f.Add({9, 9, 9, 9});
    const auto root = f.Add({1, 2}, RetentionPurpose::kHistory);
    const auto deeper = f.Add({1, 2, 3, 4});
    const auto source = f.Add({1, 2, 3, 4, 5, 6});
    RetentionRequest r{capture, {1},    {},  RetentionPurpose::kContinuation,
                       0,       source, true};
    r.new_payload_bytes = 1;
    const std::array protect{source};
    r.protected_checkpoints = protect;
    r.supersedes_prefixes = supersedes;
    const std::array added{other, root, deeper};
    auto& order = orders[supersedes];
    while (f.policy.Reclaim(r)) {
      assert(f.log.events.back().action == RetentionAction::kRemoved);
      const auto at = std::ranges::find(added, f.log.events.back().checkpoint);
      assert(at != added.end());
      order.push_back(at - added.begin());
    }
    assert(order.size() == 3 && order.front() == 0);
  }
  assert(orders[0] == orders[1]);
}
// Under both record pressure and byte pressure across concurrent sessions
// sharing a system prefix, each session's shallowest post-fork continuation
// (its compaction anchor, e.g. system + task spec) outlives deeper covered
// intermediate turns of both sessions, while staying behind forks, leaves,
// and the two newest covered turns.
void MultiSessionCompactionAnchorSurvivesRecordAndBytePressure() {
  const auto make_turn = [](Token session_tag, std::size_t extra_tokens) {
    std::vector<Token> t{1, 2, 3, 4};  // shared system prompt (fork root)
    t.push_back(session_tag);          // divergence right after system prompt
    for (std::size_t k = 0; k < extra_tokens; ++k)
      t.push_back(session_tag * 1000 + static_cast<Token>(k + 1));
    return t;
  };

  // Part A: Record pressure (12-record table shared by 2 active sessions).
  {
    Fixture f(12);
    const auto sys = f.Add({1, 2, 3, 4}, RetentionPurpose::kContinuation);
    const auto anchor_a =
        f.Add(make_turn(10, 4), RetentionPurpose::kContinuation, 0, sys);
    const auto anchor_b =
        f.Add(make_turn(20, 4), RetentionPurpose::kContinuation, 0, sys);
    CheckpointId prev_a = anchor_a, prev_b = anchor_b;
    for (std::size_t turn = 1; turn <= 6; ++turn) {
      prev_a = f.Add(make_turn(10, 4 + turn * 4),
                     RetentionPurpose::kContinuation, 0, prev_a);
      prev_b = f.Add(make_turn(20, 4 + turn * 4),
                     RetentionPurpose::kContinuation, 0, prev_b);
    }
    assert(f.Cached({1, 2, 3, 4}) == 4);
    assert(f.Cached(make_turn(10, 4)) == make_turn(10, 4).size());
    assert(f.Cached(make_turn(20, 4)) == make_turn(20, 4).size());
    assert(f.policy.Rank(sys) == 3);
  }

  // Part B: Byte pressure across 2 active sessions (turn_reused = true).
  {
    Fixture f(RetentionPolicy::kRecordLimit);
    assert(RetentionPolicy::kRecordLimit >= 512);
    auto add_turn = [&](const std::vector<Token>& tokens, CheckpointId src,
                        std::uint64_t turn_no) {
      RetentionRequest req{tokens, {1}, {},  RetentionPurpose::kContinuation,
                           0,      src, true};
      req.reused = src.value != 0;
      req.reused_tokens = src.value != 0 ? 4 : 0;
      req.turn = turn_no;
      assert(f.policy.Admit(
          req, [&] { return IndexCheckpoint(f.ledger, tokens, {1}); }));
      return f.log.events.back().checkpoint;
    };
    const auto sys = add_turn({1, 2, 3, 4}, {}, 1);
    const auto anchor_a = add_turn(make_turn(10, 4), sys, 2);
    const auto anchor_b = add_turn(make_turn(20, 4), sys, 3);
    auto a3 = add_turn(make_turn(10, 8), anchor_a, 4);
    auto a4 = add_turn(make_turn(10, 12), a3, 5);
    auto a5 = add_turn(make_turn(10, 16), a4, 6);
    auto a6 = add_turn(make_turn(10, 20), a5, 7);
    auto b3 = add_turn(make_turn(20, 8), anchor_b, 8);
    auto b4 = add_turn(make_turn(20, 12), b3, 9);
    auto b5 = add_turn(make_turn(20, 16), b4, 10);
    auto b6 = add_turn(make_turn(20, 20), b5, 11);

    RetentionRequest pressure{make_turn(30, 8),
                              {1},
                              {},
                              RetentionPurpose::kContinuation,
                              0,
                              {},
                              true};
    pressure.new_payload_bytes = 1;
    std::set<std::uint64_t> evicted;
    for (int step = 0; step < 2; ++step) {
      assert(f.policy.Reclaim(pressure));
      evicted.insert(f.log.events.back().checkpoint.value);
    }
    assert(evicted.count(a3.value) == 1 && evicted.count(b3.value) == 1);
    assert(evicted.count(anchor_a.value) == 0 &&
           evicted.count(anchor_b.value) == 0);
    std::set<std::uint64_t> next_evicted;
    for (int step = 0; step < 2; ++step) {
      assert(f.policy.Reclaim(pressure));
      next_evicted.insert(f.log.events.back().checkpoint.value);
    }
    assert(next_evicted.count(anchor_a.value) == 1 &&
           next_evicted.count(anchor_b.value) == 1);
    assert(f.Cached(make_turn(10, 20)) == make_turn(10, 20).size());
    assert(f.Cached(make_turn(20, 20)) == make_turn(20, 20).size());
    (void)a6;
    (void)b6;
  }
}
int main() {
  CostIntervals();
  PressureDemotionRespectsDiskOptOut();
  RecentCoveredTurnsSurviveOlderHistory();
  Planning();
  Branches();
  RanksAndSources();
  ReusedExactRetryOutlivesAnUnrelatedColdRetry();
  ReusedExactRetryYieldsToItsOwnContinuation();
  WarmTurnRetryCopyYieldsToItsStableBoundary();
  RestoredRetryKeepsItsProtection();
  SharedGridBeforeTheActualDivergenceIsAFork();
  LongPrefixRelationsAfterReplacement();
  ShortPeersDoNotCoverHistory();
  HistoryBytePressureCanReplaceOldFamilies();
  CurrentTurnKeepsItsEditBoundaries();
  CheapCheckpointsGiveWayFirst();
  NewShortConversationKeepsRecency();
  NewShortConversationYieldsToAReusedDeepOne();
  LiftedConversationsKeepTheirOrder();
  OnlyAGracedUnreusedShortPeerLifts();
  ReusedTurnLiftsItsCoveredHistory();
  RestoreAloneDoesNotLift();
  ReusedCheapCheckpointKeepsRecency();
  PersistingCheckpointIsNotAVictim();
  RetryCopyReplacesItsNearbySource();
  ReclaimKeepsRecordsThatReturnNoMemory();
  ResumedRetryReclaimsCoveredHistory();
  ShortRetryKeepsItsOwnEditHistory();
  LongResumedRetryReclaimsOnlyOwnAncestors();
  SharedShortPrefixIsNotCheap();
  UnreusedConversationKeepsItsStem();
  ForkedParentOutlivesItsChildren();
  ReusedRetryProtectionExpiresAfterOneTurnover();
  ReuseProtectionLastsOneTurnover();
  RecordSourceReplacement();
  FullOptionalExactReplacement();
  FailureAndReplay();
  CapacityAndSharing();
  ImpossibleAndAllocationFailure();
  RealCapacityAndUniqueAdmission();
  SharedChunkAccounting();
  InvalidInventoriesPreserveReplacement();
  WindowPeersAlignByRow();
  ShortWindowCheckpointsAreCheap();
  PinDuringCaptureRefusesRecord();
  RecordTurnoverAdmitsOptionalCopies();
  DiskCaptureKeepsPrefixesWithoutDiskCopy();
  MultiSessionCompactionAnchorSurvivesRecordAndBytePressure();
}
