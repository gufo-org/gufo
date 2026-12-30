#include "tests/serving/text/fake_expert_cache.hpp"
#include "tests/serving/text/tp_executor_test_support.hpp"
#include "tests/support/doctest.hpp"

namespace {

// AR: greedy, sampled, stopped and cancelled requests on one pair.
TEST_CASE("GreedySampledStoppedCancelled") {
  Pair pair({}, {});
  const auto greedy = pair.Run(prompt, 6);
  Require(greedy.worker_error.empty(), "greedy: " + greedy.worker_error);
  Require(greedy.result.tokens.size() == 6 &&
              greedy.result.finish_reason == FinishReason::kLength,
          "greedy request produces its budget");
  pair.RequireSameCalls("greedy");
  const auto calls = pair.rank0().Log();
  Require(Count(calls, "prefill") == 3,
          "a 7-token prompt prefills in three chunks of three");
  // The last token is published without advancing it.
  Require(Count(calls, "advance") == 5, "greedy advances all but the last");
  Require(pair.rank0().cancellation_checks() == 0,
          "the model session never receives a cancellation check");

  const auto again = pair.Run(prompt, 6);
  Require(
      again.worker_error.empty() && again.result.tokens == greedy.result.tokens,
      "a repeated request is reproducible: " + again.worker_error);
  pair.RequireSameCalls("repeated");

  const auto sampled = pair.Run(prompt, 8, Sampled());
  Require(sampled.worker_error.empty(), "sampled: " + sampled.worker_error);
  Require(sampled.result.tokens.size() == 8, "sampled request completes");
  pair.RequireSameCalls("sampled");

  // Stop at a generated piece that does not occur earlier in the output.
  std::optional<std::size_t> stop_at;
  std::string text;
  for (std::size_t i = 0; i < greedy.result.tokens.size(); ++i) {
    const auto piece = ToyRunner::Piece(greedy.result.tokens[i]);
    if (i >= 2 && text.find(piece) == std::string::npos) {
      stop_at = i;
      break;
    }
    text += piece;
  }
  Require(stop_at.has_value(), "the greedy output has a usable stop piece");
  const auto stop_piece = ToyRunner::Piece(greedy.result.tokens[*stop_at]);
  const auto stopped = pair.Run(prompt, 6, {}, {stop_piece});
  Require(stopped.worker_error.empty(), "stop: " + stopped.worker_error);
  Require(stopped.result.finish_reason == FinishReason::kStopSequence &&
              stopped.result.stop_sequence == stop_piece,
          "the request ends at its stop sequence");
  pair.RequireSameCalls("stop sequence");

  // Cancel after the second prefill chunk of a long prompt.
  const auto before = pair.rank0().prefill_calls();
  const std::vector<TextRunnerToken> long_prompt{1, 2,  3,  4,  5,  6,  7, 8,
                                                 9, 10, 11, 12, 13, 14, 15};
  const auto cancelled = pair.Run(long_prompt, 6, {}, {}, [&pair, before] {
    return pair.rank0().prefill_calls() >= before + 2;
  });
  Require(cancelled.worker_error.empty(), "cancel: " + cancelled.worker_error);
  Require(cancelled.result.cancelled ||
              cancelled.result.finish_reason == FinishReason::kCancelled,
          "the request is cancelled");
  Require(pair.rank0().prefill_calls() < before + 5,
          "cancellation stops prefill at a chunk boundary");
  pair.RequireSameCalls("cancelled during prefill");

  // A reset between requests reaches rank 1 too.
  pair.ResetBetweenRequests();
  const auto after_reset = pair.Run(prompt, 3);
  Require(after_reset.worker_error.empty(),
          "after an idle reset: " + after_reset.worker_error);
  Require(Count(pair.rank1().Log(), "reset") ==
              Count(pair.rank0().Log(), "reset") + 1,
          "rank 1 executed the reset sent between requests");
}

// Multi-token decoding is one instruction per cycle, greedy or sampled; a
// sampled cycle carries rank 0's draw state.
TEST_CASE("MultiTokenCyclesAreOneInstruction") {
  Pair pair({.mtp = true}, {.mtp = true});
  const auto greedy = pair.Run(prompt, 7);
  Require(greedy.worker_error.empty(), "MTP greedy: " + greedy.worker_error);
  Require(greedy.result.tokens.size() == 7, "MTP greedy completes");
  Require(Count(pair.rank0().Log(), "decode") > 0,
          "greedy MTP decodes in multi-token cycles");
  pair.RequireSameCalls("MTP greedy");

  const auto decodes = Count(pair.rank0().Log(), "decode");
  const auto sampled = pair.Run(prompt, 9, Sampled());
  Require(sampled.worker_error.empty(), "MTP sampled: " + sampled.worker_error);
  Require(sampled.result.tokens.size() == 9, "MTP sampled completes");
  Require(Count(pair.rank0().Log(), "decode") > decodes,
          "sampled MTP decodes in multi-token cycles too");
  pair.RequireSameCalls("MTP sampled");
  const auto again = pair.Run(prompt, 9, Sampled());
  Require(
      again.worker_error.empty() &&
          again.result.tokens == sampled.result.tokens,
      "a seeded sampled MTP request is reproducible: " + again.worker_error);
  pair.RequireSameCalls("MTP sampled again");

  // Without a seed each rank's sampler starts from its own random state, so
  // only rank 0's draw state, carried by each decode, keeps them together.
  auto unseeded = Sampled();
  unseeded.seed = -1;
  const auto random_draws = pair.Run(prompt, 9, unseeded);
  Require(random_draws.worker_error.empty(),
          "unseeded sampled MTP: " + random_draws.worker_error);
  pair.RequireSameCalls("MTP sampled without a seed");
}

// Ranks with different free memory would choose different prefill pass
// widths: rank 0's plan gives rank 1 its widths, so both run the same
// passes and their digests agree.
TEST_CASE("RankZeroPlansPrefillWidths") {
  const std::vector<TextRunnerToken> long_prompt{5, 9, 13, 17, 21, 3,
                                                 8, 4, 11, 6,  2,  14};
  Pair pair({.prefill_chunk = 3, .plan_prefill = true},
            {.prefill_chunk = 5, .plan_prefill = true});
  const auto planned = pair.Run(long_prompt, 4);
  Require(planned.worker_error.empty(),
          "planned prefill: " + planned.worker_error);
  pair.RequireSameCalls("planned prefill widths");
}

// Rank 1's own greedy choice catches a numerical divergence.
TEST_CASE("RankOneCatchesDivergence") {
  Pair pair({}, {.diverge_at = prompt.size() + 2});
  const auto diverged = pair.Run(prompt, 6);
  Require(diverged.worker_error.find("selected token") != std::string::npos,
          "a rank-1 divergence fails the request: " + diverged.worker_error);
  // Rank 1 still advanced rank 0's tokens, so the pair stays usable.
  pair.RequireSameCalls("after divergence");
  const auto next = pair.Run(prompt, 6);
  Require(next.worker_error.empty(),
          "the next request succeeds: " + next.worker_error);
}

// What a rejected request computed is never reused: the next request
// recomputes it, and that agreed result is reusable again.
TEST_CASE("RejectedResultIsNeverReused") {
  Pair pair({.cache = true}, {.cache = true, .diverge_at = prompt.size() + 2});
  const auto diverged = pair.Run(prompt, 6, {}, {}, {}, true);
  Require(diverged.worker_error.find("selected token") != std::string::npos,
          "a rank-1 divergence fails the request: " + diverged.worker_error);
  const auto recomputed = pair.Run(prompt, 6, {}, {}, {}, true);
  Require(recomputed.worker_error.empty() &&
              recomputed.result.cached_prompt_tokens == 0,
          "a rejected request's checkpoint is not reused: " +
              recomputed.worker_error);
  const auto reused = pair.Run(prompt, 6, {}, {}, {}, true);
  Require(reused.worker_error.empty() &&
              reused.result.cached_prompt_tokens == prompt.size() &&
              reused.result.tokens == recomputed.result.tokens,
          "an agreed recomputation is reused: " + reused.worker_error);
  pair.RequireSameCalls("rejected continuation");
}

// A request reuses what the previous one left before rank 1's verdict on
// it arrives, as on one host, and stands or falls with that verdict.
TEST_CASE("ReuseStandsOrFallsWithVerdict") {
  for (const bool reject : {false, true}) {
    const std::string what =
        reject ? "reuse before a rejection" : "reuse before a verdict";
    ToyOptions rank1{.cache = true};
    if (reject) {
      rank1.diverge_at = prompt.size() + 2;
    }
    Pair pair({.cache = true}, rank1);
    auto first = pair.RunOpen(prompt, 6, {}, {}, {}, true);
    auto second = pair.RunOpen(prompt, 6, {}, {}, {}, true);
    Require(second.outcome.result.cached_prompt_tokens == prompt.size(),
            what + ": the second request reuses the first one's prompt");
    const auto first_end = pair.Close(std::move(first));
    const auto second_end = pair.Close(std::move(second));
    Require(first_end.worker_error.empty() != reject,
            what + ": the first request's verdict: " + first_end.worker_error);
    Require(
        second_end.worker_error.empty() != reject,
        what + ": the second request follows it: " + second_end.worker_error);
  }
}

// A producer still open may outlast any grace: only one that ended and has
// no verdict is overdue (a long-running request must not fail its reuser).
TEST_CASE("OpenProducerIsNotOverdue") {
  Pair pair({.cache = true}, {.cache = true});
  // No signal says the waiter went through its grace, so wait ten of them.
  pair.SetDependencyGrace(std::chrono::milliseconds(5));
  auto first = pair.RunOpen(prompt, 6, {}, {}, {}, true);
  auto second = pair.RunOpen(prompt, 6, {}, {}, {}, true);
  Require(second.outcome.result.cached_prompt_tokens == prompt.size(),
          "the reuse the wait is about");
  auto second_end = std::async(std::launch::async,
                               [&] { return pair.Close(std::move(second)); });
  Require(second_end.wait_for(std::chrono::milliseconds(50)) ==
              std::future_status::timeout,
          "a reuser outlasts the grace while its producer stays open");
  // From the producer's end on, the grace bounds the verdict's round trip,
  // which a loaded host can stretch past 5 ms.
  pair.SetDependencyGrace(std::chrono::seconds(60));
  const auto first_end = pair.Close(std::move(first));
  const auto closed = second_end.get();
  Require(first_end.worker_error.empty() && closed.worker_error.empty(),
          "the reuser stands with its producer: " + first_end.worker_error +
              closed.worker_error);
}

// A producer that ended and never gets a verdict is overdue.
TEST_CASE("EndedProducerWithoutVerdictIsOverdue") {
  Pair pair({.cache = true}, {.cache = true});
  pair.SetDependencyGrace(std::chrono::milliseconds(20));
  auto first = pair.RunOpen(prompt, 6, {}, {}, {}, true);
  auto second = pair.RunOpen(prompt, 6, {}, {}, {}, true);
  pair.EndWithoutVerdict(first);
  const auto closed = pair.Close(std::move(second));
  Require(closed.worker_error == "reused a rejected state",
          "an overdue verdict fails the reuser: " + closed.worker_error);
}

TEST_CASE("ConcurrentRequestsBatchPerRequest") {
  for (const auto& [what, mtp, sampled] :
       {std::tuple{"concurrent AR", false, false},
        std::tuple{"concurrent sampled MTP", true, true},
        std::tuple{"concurrent greedy MTP", true, false}}) {
    const auto sampling =
        sampled ? Sampled() : gufo::sampling::SamplingConfig{};
    std::vector<TextRunnerToken> alone[2];
    {
      Pair solo({.mtp = mtp}, {.mtp = mtp});
      alone[0] = solo.Run(prompt, 12, sampling).result.tokens;
      alone[1] = solo.Run(other, 12, sampling).result.tokens;
    }
    SubmissionGate gate(2);
    Pair pair(
        {.mtp = mtp, .prefill_hook = gate.Hook(), .width = 4, .batch_plan = 1},
        {.mtp = mtp, .width = 4, .batch_plan = 2}, 2);
    const auto submitted = [&gate] { gate.Submitted(); };
    auto first = std::async(std::launch::async, [&] {
      return pair.Run(prompt, 12, sampling, {}, {}, false, 0, submitted);
    });
    auto second = std::async(std::launch::async, [&] {
      return pair.Run(other, 12, sampling, {}, {}, false, 0, submitted);
    });
    const auto a = first.get();
    const auto b = second.get();
    Require(a.worker_error.empty() && b.worker_error.empty(),
            std::string(what) + ": " + a.worker_error + b.worker_error);
    Require(a.result.tokens == alone[0] && b.result.tokens == alone[1],
            std::string(what) + ": requests produce what they produce alone");
    const auto log = pair.rank0().Log();
    Require(Count(log, mtp ? "decode batch 2" : "batch 2") > 0,
            std::string(what) + ": decoders run in batches");
    Require(!mtp || Count(log, std::string("decode batch 2 plan ") +
                                   (sampled ? "own" : "1")) ==
                        Count(log, "decode batch"),
            std::string(what) +
                ": a greedy batch drafts by rank 0's plan, a sampled one by "
                "each member's history");
    pair.RequireSameCalls(what);
    Require(pair.open_requests() == 0,
            std::string(what) + ": rank 1 closed both requests");
  }
}

// The execution digest catches a result the ranks disagree on.
TEST_CASE("DigestCatchesDisagreement") {
  Pair pair({.mtp = true}, {.mtp = true, .extra_draft_once = true});
  const auto mismatch = pair.Run(prompt, 7);
  Require(
      mismatch.worker_error.find("different model calls") != std::string::npos,
      "a result difference fails the request: " + mismatch.worker_error);
  const auto next = pair.Run(prompt, 7);
  Require(next.worker_error.empty(),
          "the next request succeeds: " + next.worker_error);
}

// A request with images: rank 1 rebuilds its prompt context and binds it
// wherever rank 0 does, and the cache keeps image and text states apart.
TEST_CASE("ImageRequestsBindOnBothRanks") {
  for (const bool mtp : {false, true}) {
    const std::string what = mtp ? "MTP images" : "AR images";
    Pair pair({.mtp = mtp, .cache = true}, {.mtp = mtp, .cache = true});
    const auto image = std::make_shared<ToyContext>(7);
    const auto text = pair.Run(prompt, 6, {}, {}, {}, true);
    const auto seen = pair.Run(prompt, 6, {}, {}, {}, true, 0, {}, image);
    const auto again = pair.Run(prompt, 6, {}, {}, {}, true, 0, {}, image);
    const auto text_again = pair.Run(prompt, 6, {}, {}, {}, true);
    Require(text.worker_error.empty() && seen.worker_error.empty() &&
                again.worker_error.empty() && text_again.worker_error.empty(),
            what + ": " + text.worker_error + seen.worker_error +
                again.worker_error + text_again.worker_error);
    Require(seen.result.tokens != text.result.tokens,
            what + ": the image changes the output");
    Require(seen.result.cached_prompt_tokens == 0,
            what + ": an image request does not reuse a text state");
    Require(again.result.tokens == seen.result.tokens &&
                again.result.cached_prompt_tokens == prompt.size(),
            what + ": the same image reuses its prompt");
    Require(text_again.result.tokens == text.result.tokens,
            what + ": text after an image matches text alone");
    Require(Count(pair.rank0().Log(), "context") > 0,
            what + ": the image context reaches the model");
    pair.RequireSameCalls(what);
  }
}

// The disk cache: rank 0 persists both ranks' state in one entry, and a
// restart of the pair restores both from it.
TEST_CASE("DiskCacheRestoresBothRanks") {
  for (const bool mtp : {false, true}) {
    const std::string what = mtp ? "MTP disk cache" : "AR disk cache";
    const auto root = std::filesystem::temp_directory_path() /
                      ("tp2-disk-test-" + std::to_string(::getpid()) +
                       (mtp ? "-mtp" : "-ar"));
    std::filesystem::remove_all(root);
    const ToyOptions options{.mtp = mtp, .cache = true};
    std::vector<TextRunnerToken> first;
    {
      Pair pair(options, options, 1, root);
      const auto run = pair.Run(prompt, 6, {}, {}, {}, true);
      Require(run.worker_error.empty(), what + ": " + run.worker_error);
      first = run.result.tokens;
      // Rank 0 published the entry and rank 1 wrote its half.
      pair.WaitForPeerStore(
          [](const auto& stats) {
            return stats.files > 0 && stats.disk_entries > 0;
          },
          what + " save");
      pair.RequireSameCalls(what + " save");
    }
    {
      Pair pair(options, options, 1, root);
      const auto run = pair.Run(prompt, 6, {}, {}, {}, true);
      Require(run.worker_error.empty(), what + ": " + run.worker_error);
      Require(run.result.tokens == first && run.result.cache_disk_hit &&
                  run.result.cached_prompt_tokens > 0,
              what + ": a restart restores both ranks from disk");
      pair.RequireSameCalls(what + " restore");
    }
    std::filesystem::remove_all(root);
  }
}

// Serving's order: rank 1 waits for rank 0's cache budget after its hello,
// and keeps the disk listing rank 0's restarted cache sends before it, so a
// restart still restores both ranks.
TEST_CASE("RankOneWaitsForCacheBudget") {
  const std::string what = "peer budget";
  const auto root = std::filesystem::temp_directory_path() /
                    ("tp2-disk-budget-" + std::to_string(::getpid()));
  std::filesystem::remove_all(root);
  const ToyOptions options{.cache = true, .commit_backing = true};
  std::vector<TextRunnerToken> first;
  {
    Pair pair(options, options, 1, root, 1U << 22, true);
    // Rank 1's store holds as much RAM as rank 0's cache committed.
    Require(
        pair.Rank0Backing() > 0 && pair.Rank1Backing() == pair.Rank0Backing(),
        what + ": rank 1 commits rank 0's " +
            std::to_string(pair.Rank0Backing()) + " bytes, not " +
            std::to_string(pair.Rank1Backing()));
    const auto run = pair.Run(prompt, 6, {}, {}, {}, true);
    Require(run.worker_error.empty(), what + ": " + run.worker_error);
    first = run.result.tokens;
    pair.WaitForPeerStore(
        [](const auto& stats) {
          return stats.files > 0 && stats.disk_entries > 0;
        },
        what + " save");
  }
  {
    Pair pair(options, options, 1, root, 1U << 22, true);
    const auto run = pair.Run(prompt, 6, {}, {}, {}, true);
    Require(run.worker_error.empty(), what + ": " + run.worker_error);
    Require(run.result.tokens == first && run.result.cache_disk_hit &&
                run.result.cached_prompt_tokens > 0,
            what + ": a restart restores both ranks from disk");
    pair.RequireSameCalls(what + " restore");
  }
  std::filesystem::remove_all(root);
}

// Rank 1 on a host with less free memory: rank 0's automatic cache sizes
// within rank 1's ceiling, so the pair starts without a hand-set size, and
// rank 1's store holds what rank 0 committed.
TEST_CASE("RankZeroSizesCacheWithinRankOne") {
  const std::string what = "smaller rank 1";
  const ToyOptions rank0{.cache = true, .commit_backing = true};
  ToyOptions rank1 = rank0;
  // Above the 16 MiB the toy's sessions and metadata already charge.
  rank1.retained_bytes = std::size_t{3} << 23;
  Pair pair(rank0, rank1, 1, {}, 1U << 22, true);
  Require(pair.Rank0Backing() > 0 &&
              pair.Rank0Backing() <= rank1.retained_bytes &&
              pair.Rank1Backing() == pair.Rank0Backing(),
          what + ": rank 0 commits " + std::to_string(pair.Rank0Backing()) +
              " bytes within rank 1's " + std::to_string(rank1.retained_bytes) +
              ", rank 1 " + std::to_string(pair.Rank1Backing()));
  const auto run = pair.Run(prompt, 6, {}, {}, {}, true);
  Require(run.worker_error.empty(), what + ": " + run.worker_error);
  pair.RequireSameCalls(what);
}

// Rank 0 serves only once rank 1 says it has loaded: rank 1 may still be
// reading the experts it streams long after its cache ceiling arrived.
TEST_CASE("RankZeroWaitsForRankOneToLoad") {
  using namespace std::chrono_literals;
  const auto inner = std::make_shared<ToyRunner>(ToyOptions{});
  constexpr std::size_t kAmple = std::size_t{1} << 40;
  gufo::cache::ResourceLedger ledger{{kAmple, kAmple, kAmple, kAmple}};
  const auto hello = gufo::server::tp_detail::EncodeDescriptors(
      inner->CreateComponentCacheResources(ledger, 0)->adapter->Components());
  const auto wait = [&](bool ready) {
    std::shared_ptr<TpBulkSocket> bulk0, bulk1;
    std::string error, failure;
    Require(TpBulkSocket::Pair(&bulk0, &bulk1, &error), error);
    Require(bulk1->Send({.kind = TpBulkKind::kHello, .bytes = hello.size()},
                        hello, &error) &&
                bulk1->Send({.kind = TpBulkKind::kCeiling, .first = 1U << 20},
                            {}, &error),
            error);
    gufo::server::TpMirroredRunner runner(
        inner, std::make_shared<CaptureSink>(), bulk0, LinkOptions());
    Require(runner.PeerCacheCeiling(10s) == 1U << 20, "the ceiling arrives");
    if (ready) {
      Require(bulk1->Send({.kind = TpBulkKind::kReady}, {}, &error), error);
    }
    try {
      runner.AwaitPeer(ready ? 10s : 50ms);
    } catch (const std::exception& exception) {
      failure = exception.what();
    }
    runner.EndBulk();
    bulk1->Shutdown();
    return failure;
  };
  const auto missing = wait(false);
  Require(
      missing.find("did not finish loading within 50 ms") != std::string::npos,
      "rank 0 waits only so long: " + missing);
  const auto ready = wait(true);
  Require(ready.empty(), "the ready notice ends the wait: " + ready);
}

// A rank 1 that streams experts offers rank 0's automatic cache what its own
// automatic cache would take, not all its host can hold.
TEST_CASE("StreamingRankOffersItsAutomaticCache") {
  gufo::ext::TextRunnerResourceClaim claim{};
  claim.retained_snapshot_capacity_bytes = 10U << 20;
  Require(gufo::server::PeerCacheOffer(claim, 2) == 10U << 20,
          "the measured size stands in for a missing ceiling");
  claim.retained_snapshot_ceiling_bytes = 20U << 20;
  claim.expert_cache.prompt_cache_share_per_session_bytes = 1U << 20;
  Require(gufo::server::PeerCacheOffer(claim, 2) == 20U << 20,
          "a rank with resident experts offers its whole ceiling");
  FakeExpertCache experts;
  claim.expert_cache.store = &experts;
  Require(gufo::server::PeerCacheOffer(claim, 2) == 2U << 20,
          "a streaming rank offers its share per session");
  claim.retained_snapshot_ceiling_bytes = 1U << 20;
  Require(gufo::server::PeerCacheOffer(claim, 2) == 1U << 20,
          "its host's ceiling bounds the offer");
}

// Rank 0's disk tier may drop a file it already announced while it opens,
// before it sends its cache budget: rank 1 keeps the removal, in order
// behind the listing, for its store instead of failing its load.
TEST_CASE("AnnouncedFileDropBeforeBudget") {
  std::shared_ptr<TpBulkSocket> bulk0, bulk1;
  std::string error;
  Require(TpBulkSocket::Pair(&bulk0, &bulk1, &error), error);
  std::unique_ptr<TpExecutor> executor;
  std::string load_error;
  std::thread load([&] {
    try {
      executor = std::make_unique<TpExecutor>(
          std::make_shared<ToyRunner>(ToyOptions{}), 1, bulk1, nullptr,
          gufo::cache::TpPeerStoreOptions{}, std::nullopt,
          /*peer_budget=*/true);
    } catch (const std::exception& exception) {
      load_error = exception.what();
    }
  });
  // One public file, then its removal.
  std::vector<std::byte> listing(17, std::byte{0});
  listing[0] = std::byte{7};
  const std::span<const std::byte> file(listing.data(), 16);
  Require(bulk0->Send({.kind = TpBulkKind::kLive, .bytes = listing.size()},
                      listing, &error) &&
              bulk0->Send({.kind = TpBulkKind::kRemoved, .bytes = file.size()},
                          file, &error) &&
              bulk0->Send({.kind = TpBulkKind::kBudget, .first = 1U << 20}, {},
                          &error),
          error);
  load.join();
  Require(executor != nullptr && load_error.empty(),
          "a removal before the budget is kept for the store: " + load_error);
  Require(executor->PeerStoreStats().files == 0,
          "the store holds no file rank 0 removed");
  executor.reset();
  bulk0->Shutdown();
}

// Rank 0 loads before it sends its cache budget; one that never comes
// fails rank 1's load once the load bound passed.
TEST_CASE("MissingCacheBudgetFailsLoad") {
  std::shared_ptr<TpBulkSocket> bulk0, bulk1;
  std::string error;
  Require(TpBulkSocket::Pair(&bulk0, &bulk1, &error), error);
  std::string load_error;
  try {
    (void)std::make_unique<TpExecutor>(
        std::make_shared<ToyRunner>(ToyOptions{}), 1, bulk1, nullptr,
        gufo::cache::TpPeerStoreOptions{}, std::nullopt,
        /*peer_budget=*/true, std::chrono::milliseconds(50));
  } catch (const std::exception& exception) {
    load_error = exception.what();
  }
  Require(load_error.find("did not arrive within 50 ms") != std::string::npos,
          "rank 1 waits for rank 0's cache budget only so long: " + load_error);
  bulk0->Shutdown();
}

// Rank 1 refuses a cache budget larger than it can hold, naming both,
// instead of dropping halves rank 0 still holds once it is under load.
TEST_CASE("OversizedCacheBudgetIsRefused") {
  std::shared_ptr<TpBulkSocket> bulk0, bulk1;
  std::string error;
  Require(TpBulkSocket::Pair(&bulk0, &bulk1, &error), error);
  std::string load_error;
  std::thread load([&] {
    try {
      (void)std::make_unique<TpExecutor>(
          std::make_shared<ToyRunner>(ToyOptions{}), 1, bulk1, nullptr,
          gufo::cache::TpPeerStoreOptions{}, std::nullopt,
          /*peer_budget=*/true);
    } catch (const std::exception& exception) {
      load_error = exception.what();
    }
  });
  // Twice the toy's 32 MiB ceiling.
  Require(
      bulk0->Send({.kind = TpBulkKind::kBudget, .first = 1U << 26}, {}, &error),
      error);
  load.join();
  Require(load_error.find("33554432") != std::string::npos &&
              load_error.find("67108864") != std::string::npos,
          "rank 1 refuses a budget above its ceiling: " + load_error);
  bulk0->Shutdown();
}

// A prompt context rank 1 cannot rebuild fails that request only.
TEST_CASE("UnrebuildablePromptContextFailsRequest") {
  Pair pair({}, {.fail_context_decode = true});
  const auto image = std::make_shared<ToyContext>(3);
  const auto refused = pair.Run(prompt, 4, {}, {}, {}, false, 0, {}, image);
  Require(refused.worker_error.find("prompt context") != std::string::npos,
          "an unreadable prompt context fails the request: " +
              refused.worker_error);
  const auto next = pair.Run(prompt, 4);
  Require(next.worker_error.empty(),
          "the next request succeeds: " + next.worker_error);
}

// Rank 0's disk tier evicts an entry to make room: rank 1 unlinks its half
// of it too (the removal notice).
TEST_CASE("DiskEvictionUnlinksRankOneHalf") {
  const auto root = std::filesystem::temp_directory_path() /
                    ("tp2-disk-evict-" + std::to_string(::getpid()));
  std::filesystem::remove_all(root);
  const auto halves = [&] {
    std::set<std::string> names;
    std::error_code error;
    for (const auto& entry :
         std::filesystem::recursive_directory_iterator(root / "rank1", error)) {
      // Halves only: not the file index or the store's lock.
      if (entry.is_regular_file(error) && entry.path().extension() == ".tps") {
        names.insert(entry.path().filename().string());
      }
    }
    return names;
  };
  // The pair stops, and rank 1's store finishes its writes, before the
  // directory goes.
  {
    // Room for one entry on either rank.
    Pair pair({.cache = true}, {.cache = true}, 1, root, 3000);
    const auto first = pair.Run(prompt, 6, {}, {}, {}, true);
    Require(first.worker_error.empty(), "evict: " + first.worker_error);
    pair.WaitForPeerStore(
        [](const auto& stats) {
          return stats.files > 0 && stats.disk_entries > 0;
        },
        "evict first");
    const auto evicted = halves();
    Require(!evicted.empty(), "rank 1 wrote its half of the first entry");
    auto other_prompt = prompt;
    other_prompt[0] += 1;
    const auto second = pair.Run(other_prompt, 6, {}, {}, {}, true);
    Require(second.worker_error.empty(), "evict: " + second.worker_error);
    pair.WaitForPeerStore(
        [&](const auto&) {
          const auto now = halves();
          return std::ranges::none_of(evicted, [&](const std::string& name) {
            return now.contains(name);
          });
        },
        "evict second");
    pair.RequireSameCalls("disk eviction");
  }
  std::filesystem::remove_all(root);
}

// A graceful stop: rank 0's cache goes first and evicts the first entry
// from its disk tier as it writes the second, and that removal notice,
// still queued then, reaches rank 1 before its store is finished, since
// rank 1 reads the bulk connection to its end.
TEST_CASE("GracefulStopAppliesLastRemoval") {
  const auto root = std::filesystem::temp_directory_path() /
                    ("tp2-disk-stop-" + std::to_string(::getpid()));
  std::filesystem::remove_all(root);
  const auto halves = [&] {
    std::set<std::string> names;
    std::error_code error;
    for (const auto& entry :
         std::filesystem::recursive_directory_iterator(root / "rank1", error)) {
      if (entry.is_regular_file(error) && entry.path().extension() == ".tps") {
        names.insert(entry.path().filename().string());
      }
    }
    return names;
  };
  {
    Pair pair({.cache = true}, {.cache = true}, 1, root, 3000);
    const auto first = pair.Run(prompt, 6, {}, {}, {}, true);
    Require(first.worker_error.empty(), "stop: " + first.worker_error);
    pair.WaitForPeerStore(
        [](const auto& stats) {
          return stats.files > 0 && stats.disk_entries > 0;
        },
        "stop first");
    const auto evicted = halves();
    Require(!evicted.empty(), "rank 1 wrote its half of the first entry");
    auto other_prompt = prompt;
    other_prompt[0] += 1;
    const auto second = pair.Run(other_prompt, 6, {}, {}, {}, true);
    Require(second.worker_error.empty(), "stop: " + second.worker_error);
    Require(pair.StopGracefully(std::chrono::seconds(20)),
            "rank 1 finishes its store after a graceful stop");
    const auto left = halves();
    Require(std::ranges::none_of(
                evicted,
                [&](const std::string& name) { return left.contains(name); }),
            "rank 1 applied rank 0's last removal before it finished");
  }
  // No time to flush: the store reports it and stays open.
  {
    std::filesystem::remove_all(root);
    Pair pair({.cache = true}, {.cache = true}, 1, root, 3000);
    const auto run = pair.Run(prompt, 6, {}, {}, {}, true);
    Require(run.worker_error.empty(), "stop: " + run.worker_error);
    Require(!pair.StopGracefully(std::chrono::milliseconds(0)),
            "a flush with no time left is incomplete");
    (void)pair.PeerStore();
  }
  std::filesystem::remove_all(root);
}

// Per-request adapter selections (including stock and multiple scales) and
// dynamic default updates on rank 0 mirror identically to rank 1, even when
// the two ranks load the same adapter files from different host paths.
TEST_CASE("LoRaAdaptersMirrorPerRequestAndDynamicDefaults") {
  const gufo::ext::TextLoraOptions rank0_lora{
      .files = {{.path = "/host0/a.gguf", .scale = 1.0F},
                {.path = "/host0/b.gguf", .scale = 0.0F}},
      .init_without_apply = false};
  const gufo::ext::TextLoraOptions rank1_lora{
      .files = {{.path = "/host1/a.gguf", .scale = 1.0F},
                {.path = "/host1/b.gguf", .scale = 0.0F}},
      .init_without_apply = false};
  Pair pair({.lora = true}, {.lora = true}, 1, {}, 1U << 22, false, rank0_lora,
            rank1_lora);

  const auto def_a = pair.Run(prompt, 5);
  Require(def_a.worker_error.empty(), "default a: " + def_a.worker_error);
  pair.RequireSameCalls("default a");

  const gufo::ext::TextLoraScale stock_override[] = {{.id = 0, .scale = 0.0F}};
  const auto stock =
      pair.Run(prompt, 5, {}, {}, {}, false, 0, {}, nullptr, stock_override);
  Require(stock.worker_error.empty(), "stock: " + stock.worker_error);
  Require(stock.result.tokens != def_a.result.tokens,
          "adapted reply differs from stock reply");
  pair.RequireSameCalls("explicit stock");

  const gufo::ext::TextLoraScale combo[] = {{.id = 0, .scale = 0.5F},
                                            {.id = 1, .scale = -0.25F}};
  const auto mixed =
      pair.Run(prompt, 5, {}, {}, {}, false, 0, {}, nullptr, combo);
  Require(mixed.worker_error.empty(), "combo: " + mixed.worker_error);
  Require(mixed.result.tokens != stock.result.tokens &&
              mixed.result.tokens != def_a.result.tokens,
          "multi-adapter reply differs from stock and single-adapter replies");
  pair.RequireSameCalls("multi-adapter");

  // Update defaults on rank 0 only (as POST /lora-adapters does): rank 1 must
  // follow rank 0's per-request selection rather than its own startup default.
  pair.registry0()->Replace({});
  const auto now_stock = pair.Run(prompt, 5);
  Require(now_stock.worker_error.empty(),
          "replaced stock: " + now_stock.worker_error);
  Require(now_stock.result.tokens == stock.result.tokens,
          "default cleared to stock mirrors to rank 1");
  pair.RequireSameCalls("replaced stock");

  const gufo::ext::TextLoraScale default_b[] = {{.id = 1, .scale = 1.5F}};
  pair.registry0()->Replace(default_b);
  const auto now_b = pair.Run(prompt, 5);
  Require(now_b.worker_error.empty(), "replaced b: " + now_b.worker_error);
  Require(now_b.result.tokens != stock.result.tokens &&
              now_b.result.tokens != def_a.result.tokens,
          "replaced default adapter mirrors to rank 1");
  pair.RequireSameCalls("replaced b");
}

// Without an adapter no request sends rank 1 a selection; after an adapted
// request one stock request clears it, and the next sends nothing again.
TEST_CASE("LoRaStockRequestsSendNoInstall") {
  const gufo::ext::TextLoraOptions lora{
      .files = {{.path = "/models/a.gguf", .scale = 1.0F}},
      .init_without_apply = true};
  Pair pair({.lora = true}, {.lora = true}, 1, {}, 1U << 22, false, lora, lora);
  const auto installs = [&] {
    return std::ranges::count_if(pair.rank1().Log(), [](const auto& line) {
      return line.starts_with("lora ");
    });
  };
  const auto stock = pair.Run(prompt, 5);
  Require(stock.worker_error.empty() && installs() == 0,
          "a stock request sends no selection");
  const gufo::ext::TextLoraScale scale[] = {{.id = 0, .scale = 1.0F}};
  const auto adapted =
      pair.Run(prompt, 5, {}, {}, {}, false, 0, {}, nullptr, scale);
  Require(adapted.worker_error.empty() &&
              adapted.result.tokens != stock.result.tokens,
          "adapted: " + adapted.worker_error);
  const auto cleared = pair.Run(prompt, 5);
  Require(cleared.worker_error.empty() &&
              cleared.result.tokens == stock.result.tokens,
          "stock after adapted: " + cleared.worker_error);
  const auto sent = installs();
  const auto again = pair.Run(prompt, 5);
  Require(again.worker_error.empty() &&
              again.result.tokens == stock.result.tokens && installs() == sent,
          "a second stock request sends no selection");
  pair.RequireSameCalls("stock around an adapted request");
}

// Prompt caching partitions checkpoints by LoRA selection on both RAM and disk
// tiers across both ranks.
TEST_CASE("LoRaAdaptersPartitionRamAndDiskCacheOnBothRanks") {
  const auto root = std::filesystem::temp_directory_path() /
                    ("tp2-lora-cache-" + std::to_string(::getpid()));
  std::filesystem::remove_all(root);
  const gufo::ext::TextLoraOptions lora_opts{
      .files = {{.path = "/models/a.gguf", .scale = 1.0F}},
      .init_without_apply = true};
  const gufo::ext::TextLoraScale scale1[] = {{.id = 0, .scale = 1.0F}};
  const gufo::ext::TextLoraScale scale_half[] = {{.id = 0, .scale = 0.5F}};
  std::vector<TextRunnerToken> stock_tokens;
  std::vector<TextRunnerToken> scale1_tokens;
  {
    Pair pair({.cache = true, .lora = true}, {.cache = true, .lora = true}, 1,
              root, 1U << 22, false, lora_opts, lora_opts);
    const auto warm_stock = pair.Run(prompt, 4, {}, {}, {}, true);
    Require(warm_stock.worker_error.empty(),
            "warm stock: " + warm_stock.worker_error);
    stock_tokens = warm_stock.result.tokens;
    const auto prefills_after_stock = pair.rank0().prefill_calls();

    const auto hit_stock = pair.Run(prompt, 4, {}, {}, {}, true);
    Require(hit_stock.worker_error.empty() &&
                hit_stock.result.tokens == stock_tokens &&
                pair.rank0().prefill_calls() == prefills_after_stock,
            "repeated stock request hits RAM cache");
    pair.RequireSameCalls("stock cache hit");

    const auto warm_a =
        pair.Run(prompt, 4, {}, {}, {}, true, 0, {}, nullptr, scale1);
    Require(warm_a.worker_error.empty(), "warm a: " + warm_a.worker_error);
    scale1_tokens = warm_a.result.tokens;
    Require(scale1_tokens != stock_tokens,
            "adapted request does not reuse stock cache");
    Require(pair.rank0().prefill_calls() > prefills_after_stock,
            "adapted request prefills its own partition");
    const auto prefills_after_a = pair.rank0().prefill_calls();
    pair.RequireSameCalls("adapted cache miss");

    const auto warm_half =
        pair.Run(prompt, 4, {}, {}, {}, true, 0, {}, nullptr, scale_half);
    Require(warm_half.worker_error.empty() &&
                pair.rank0().prefill_calls() > prefills_after_a,
            "different scale misses adapted partition");
    const auto prefills_after_half = pair.rank0().prefill_calls();
    pair.RequireSameCalls("different scale cache miss");

    const auto hit_a =
        pair.Run(prompt, 4, {}, {}, {}, true, 0, {}, nullptr, scale1);
    Require(hit_a.worker_error.empty() &&
                hit_a.result.tokens == scale1_tokens &&
                pair.rank0().prefill_calls() == prefills_after_half,
            "repeated adapted request hits its RAM cache partition");
    pair.RequireSameCalls("adapted cache hit");

    pair.WaitForPeerStore(
        [](const auto& stats) { return stats.disk_entries >= 2; },
        "lora disk spill");
    Require(pair.StopGracefully(std::chrono::seconds(20)),
            "graceful stop flushes lora disk halves");
  }
  // Restart against the same disk tier: stock and adapted partitions restore
  // independently without crossing.
  {
    Pair pair({.cache = true, .lora = true}, {.cache = true, .lora = true}, 1,
              root, 1U << 22, false, lora_opts, lora_opts);
    const auto restored_a =
        pair.Run(prompt, 4, {}, {}, {}, true, 0, {}, nullptr, scale1);
    Require(restored_a.worker_error.empty() &&
                restored_a.result.tokens == scale1_tokens &&
                pair.rank0().prefill_calls() == 0,
            "adapted request restores from disk cache");
    const auto restored_stock = pair.Run(prompt, 4, {}, {}, {}, true);
    Require(restored_stock.worker_error.empty() &&
                restored_stock.result.tokens == stock_tokens &&
                pair.rank0().prefill_calls() == 0,
            "stock request restores from its own disk cache partition");
    pair.RequireSameCalls("lora disk restore");
  }
  std::filesystem::remove_all(root);
}

// Nonfinite logits produced under an active LoRA selection fail only that
// request, end collective scopes cleanly, and leave the pair healthy.
TEST_CASE("LoRaNonfiniteLogitsIsolatesRequestWithoutBreakingPair") {
  auto scope0 = std::make_shared<RecordingScope>();
  auto scope1 = std::make_shared<RecordingScope>();
  const gufo::ext::TextLoraOptions lora_opts{
      .files = {{.path = "/models/a.gguf", .scale = 1.0F}},
      .init_without_apply = true};
  Pair pair({.lora = true, .nonfinite_lora_scale = 50.0F},
            {.lora = true, .nonfinite_lora_scale = 50.0F}, 1, {}, 1U << 22,
            false, lora_opts, lora_opts, scope0, scope1);

  const gufo::ext::TextLoraScale huge[] = {{.id = 0, .scale = 100.0F}};
  const auto failed =
      pair.Run(prompt, 4, {}, {}, {}, false, 0, {}, nullptr, huge);
  Require(!failed.worker_error.empty(),
          "nonfinite adapted request reports failure");
  Require(scope0->aborted.empty() && scope1->aborted.empty(),
          "nonfinite adapted request does not abort collective scopes");
  Require(!scope0->began.empty() && scope0->ended == scope0->began.size() &&
              scope1->ended == scope1->began.size(),
          "collective scopes ended cleanly on both ranks");

  const gufo::ext::TextLoraScale normal[] = {{.id = 0, .scale = 1.0F}};
  const auto recovered =
      pair.Run(prompt, 5, {}, {}, {}, false, 0, {}, nullptr, normal);
  Require(recovered.worker_error.empty() && recovered.result.tokens.size() == 5,
          "subsequent adapted request succeeds after nonfinite failure: " +
              recovered.worker_error);
  pair.RequireSameCalls("after nonfinite lora recovery");
}

// TextLoraRegistry::StartupIdentity matches identical adapters at different
// host paths and changes on content, order, kind, scale, or init_without_apply.
TEST_CASE("LoRaStartupIdentityDetectsMismatches") {
  ToyRunner runner({.lora = true});
  const auto id_of = [&](const gufo::ext::TextLoraOptions& options) {
    gufo::server::TextLoraRegistry registry(runner, options);
    return registry.StartupIdentity();
  };
  const std::array<std::uint8_t, 32> zero{};
  Require(id_of({}) == zero, "empty registry has zero startup identity");

  const auto base = id_of({{{.path = "/r0/a.gguf", .scale = 1.0F},
                            {.path = "/r0/b.gguf", .scale = 0.5F}},
                           false});
  Require(base != zero, "non-empty registry has non-zero startup identity");
  Require(id_of({{{.path = "/r1/other/a.gguf", .scale = 1.0F},
                  {.path = "/r1/other/b.gguf", .scale = 0.5F}},
                 false}) == base,
          "startup identity ignores host file paths");
  Require(id_of({{{.path = "/r0/b.gguf", .scale = 0.5F},
                  {.path = "/r0/a.gguf", .scale = 1.0F}},
                 false}) != base,
          "startup identity detects adapter order changes");
  Require(id_of({{{.path = "/r0/a.gguf", .scale = 1.0F},
                  {.path = "/r0/c.gguf", .scale = 0.5F}},
                 false}) != base,
          "startup identity detects adapter content changes");
  Require(id_of({{{.path = "/r0/a.gguf", .scale = 1.0F},
                  {.path = "/r0/b.gguf", .scale = 0.25F}},
                 false}) != base,
          "startup identity detects initial scale changes");
  Require(id_of({{{.path = "/r0/a.gguf", .scale = 1.0F},
                  {.path = "/r0/b.gguf", .scale = 0.5F}},
                 true}) != base,
          "startup identity detects init_without_apply differences");
  Require(id_of({{{.path = "/r0/a.gguf",
                   .scale = 1.0F,
                   .kind = gufo::ext::TextAdapterKind::kSteeringAddition},
                  {.path = "/r0/b.gguf", .scale = 0.5F}},
                 false}) != base,
          "startup identity detects adapter kind differences");
  Require(id_of({{{.path = "/r0/a.gguf", .scale = -0.0F}}, false}) ==
              id_of({{{.path = "/r0/a.gguf", .scale = 0.0F}}, false}),
          "startup identity canonicalizes negative zero scale");
}

}  // namespace
