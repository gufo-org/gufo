#include "tests/serving/text/tp_executor_test_support.hpp"
#include "tests/support/doctest.hpp"

namespace {

TEST_CASE("RunnerForwardsPromptsAndProbes") {
  auto toy = std::make_shared<ToyRunner>(ToyOptions{});
  Direct direct(toy);
  const auto& runner = *direct.runner;
  Require(runner.RenderPrompt(ChatRequest{}) == "toy rendered prompt",
          "TP runner forwards rendered prompts");
  Require(direct.runner->TextLora() == nullptr,
          "TP runner exposes no LoRA capability when the wrapped runner has "
          "none");
  {
    auto adaptable = std::make_shared<ToyRunner>(ToyOptions{.lora = true});
    Direct adapted(adaptable);
    Require(adapted.runner->TextLora() != nullptr,
            "TP runner forwards LoRA capability when the wrapped runner "
            "supports it");
    const auto reg = adapted.runner->TextLora()->Register("/a/adapter.gguf");
    Require(reg.handle != nullptr && reg.fingerprint.size() == 64,
            "TP runner forwards LoRA registration to wrapped runner");
  }
  using Status = TextModelRunner::DeviceProbeStatus;
  for (const auto status : {Status::kUsable, Status::kPending, Status::kLost}) {
    toy->probe_status = status;
    Require(runner.PollDevice() == status &&
                runner.DeviceUsable() == (status != Status::kLost),
            "TP scheduler observes the underlying GPU probe result");
  }
}

// A disk file removed while its publication still reads it is never
// announced to rank 1, which would keep a dead file's halves; an announced
// one is removed on rank 1 too.
TEST_CASE("RemovedDiskFileIsNotAnnounced") {
  gufo::server::tp_detail::TpDiskAnnouncements files;
  const gufo::cache::TpDiskFile racing{false, {1}};
  const gufo::cache::TpDiskFile kept{true, {2}};
  files.BeginPublish();
  Require(files.Announce(kept), "a new file is announced");
  Require(!files.Remove(racing),
          "a file not yet announced needs no removal notice");
  Require(!files.Announce(racing),
          "a file removed during its publication is not announced");
  files.EndPublish();
  Require(files.Remove(kept) && !files.Announced(kept),
          "an announced file's removal reaches rank 1");
  Require(!files.Remove(racing) && files.Announce(racing),
          "tombstones last only while a publication reads");
  // A shared chunk: announced earlier, removed while another publication
  // that holds it reads.
  files.BeginPublish();
  Require(files.Remove(racing), "an announced file's removal is sent");
  Require(!files.Announce(racing),
          "the reading publication does not announce it again");
  files.EndPublish();
}

// TP2 keeps up with one host: the wrapper reports every capability of the
// runner it wraps, apart from the listed gaps.
TEST_CASE("WrapperReportsRunnerCapabilities") {
  const TextRunnerCapabilities every{
      .supports_vision = true,
      .incremental_prefill = true,
      .final_token_advance_required = false,
      .incremental_text_is_exact = true,
      .multi_token_decode = true,
      .batched_multi_token_decode = true,
      .batched_multi_token_decode_max_width = 8,
      .prefix_reuse = true,
      .in_pass_checkpoint = true,
      .partial_prefill_retention = true,
      .prefill_rollback = true,
      .prefill_alignment = 4,
      .max_in_pass_checkpoints = 3,
      .constrained_multi_token_decode = true,
  };
  auto toy = std::make_shared<ToyRunner>(ToyOptions{.capabilities = every});
  Direct direct(toy);
  const auto& runner = *direct.runner;
  const auto inner = CapabilityFields(toy->Descriptor().capabilities);
  const auto wrapped = CapabilityFields(runner.Descriptor().capabilities);
  for (std::size_t i = 0; i < inner.size(); ++i) {
    const std::string name(inner[i].first);
    if (std::ranges::find(kTp2CapabilityGaps, inner[i].first) !=
        kTp2CapabilityGaps.end()) {
      Require(
          wrapped[i].second != inner[i].second,
          "TP2 now carries " + name + ": remove it from kTp2CapabilityGaps");
    } else {
      Require(wrapped[i].second == inner[i].second,
              "TP2 drops " + name +
                  ": mirror it on rank 1 or list it in kTp2CapabilityGaps");
    }
  }
  gufo::ext::ChatRequest request;
  Require(runner.EnforcesToolArguments(request), "TP2 asks the runner");
  request.tools.emplace_back();
  Require(!runner.EnforcesToolArguments(request),
          "TP2 drops EnforcesToolArguments");
}

TEST_CASE("CheckpointReuseRestoresBothRanks") {
  for (const bool mtp : {false, true}) {
    Pair pair({.mtp = mtp, .cache = true}, {.mtp = mtp, .cache = true});
    const auto sampling = mtp ? Sampled() : gufo::sampling::SamplingConfig{};
    const auto first = pair.Run(prompt, 6, sampling, {}, {}, true);
    Require(first.worker_error.empty(), "cached first: " + first.worker_error);
    Require(pair.PeerStore().ram_entries > 0,
            "rank 1 keeps its half of rank 0's checkpoints in its own store");
    const auto again = pair.Run(prompt, 6, sampling, {}, {}, true);
    Require(again.worker_error.empty(),
            "cached restore: " + again.worker_error);
    Require(first.result.tokens == again.result.tokens,
            "restore preserves outputs");
    Require(again.result.cached_prompt_tokens == prompt.size(),
            "identical replay restores the whole prompt, as on one host");
    pair.RequireSameCalls("checkpoint reuse");
    auto branch = prompt;
    branch.push_back(11);
    const auto fork = pair.Run(branch, 4, sampling, {}, {}, true);
    Require(fork.worker_error.empty(), "branch: " + fork.worker_error);
    Require(fork.result.cached_prompt_tokens == prompt.size(),
            "older boundary restored");
    pair.RequireSameCalls("branch reuse");
    (void)pair.Run(prompt, 6, sampling, {}, {}, true);
    auto continuation = prompt;
    continuation.insert(continuation.end(), again.result.tokens.begin(),
                        again.result.tokens.end());
    continuation.push_back(7);
    const auto live = pair.Run(continuation, 4, sampling, {}, {}, true);
    Require(live.worker_error.empty(), "live: " + live.worker_error);
    Require(live.result.cached_prompt_tokens > prompt.size(),
            "live frontier reused");
    pair.RequireSameCalls("live reuse");
  }
}

// A prompt not on the model's alignment captures the aligned boundary before
// it: the pool sizes that capture before prefilling up to it.
TEST_CASE("UnalignedPromptCapturesAlignedBoundary") {
  ToyOptions aligned{.cache = true, .prefill_chunk = 4, .prefill_alignment = 4};
  Pair pair(aligned, aligned);
  const auto first = pair.Run(prompt, 6, {}, {}, {}, true);
  Require(first.worker_error.empty(), "aligned: " + first.worker_error);
  auto longer = prompt;
  longer.push_back(11);
  const auto reused = pair.Run(longer, 3, {}, {}, {}, true);
  Require(
      reused.worker_error.empty() && reused.result.cached_prompt_tokens == 4,
      "a longer prompt reuses the aligned boundary: " + reused.worker_error);
  pair.RequireSameCalls("aligned reuse");
}

// A checkpoint captured inside a pass holds what a pass ending there leaves,
// on both ranks: the same position is kept, a branch from it restores and
// answers alike, and only the number of passes differs. A cancellation during
// the pass keeps it, too.
TEST_CASE("InPassCheckpointRestoresBothRanks") {
  const std::vector<TextRunnerToken> whole{4, 5, 6, 7, 8, 9, 10, 11, 12, 13};
  constexpr std::size_t kStable = 5;
  auto branch = whole;
  branch[kStable] = 21;
  std::vector<std::vector<TextRunnerToken>> outputs[2];
  std::size_t passes[2]{};
  for (const bool in_pass : {false, true}) {
    ToyOptions options{.cache = true, .prefill_chunk = 64, .in_pass = in_pass};
    Pair pair(options, options);
    const auto first = pair.Run(whole, 6, {}, {}, {}, true, kStable);
    Require(first.worker_error.empty(), "in pass: " + first.worker_error);
    passes[in_pass] = pair.rank0().prefill_calls();
    Require(Count(pair.rank1().Log(), "keep 5") == (in_pass ? 1U : 0U),
            "rank 1 keeps rank 0's boundary");
    const auto fork = pair.Run(branch, 6, {}, {}, {}, true, kStable);
    Require(fork.worker_error.empty() &&
                fork.result.cached_prompt_tokens == kStable,
            "a branch restores the boundary: " + fork.worker_error);
    outputs[in_pass] = {first.result.tokens, fork.result.tokens};
    pair.RequireSameCalls("in-pass checkpoint");
  }
  Require(outputs[0] == outputs[1], "in-pass checkpoints keep outputs");
  Require(passes[1] + 1 == passes[0], "the boundary ends no pass");

  std::atomic<bool> cancelled{false};
  ToyOptions options{.cache = true, .prefill_chunk = 64, .in_pass = true};
  auto cancelling = options;
  cancelling.prefill_hook = [&] { cancelled = true; };
  Pair pair(cancelling, options);
  const auto stopped = pair.Run(
      whole, 6, {}, {}, [&] { return cancelled.load(); }, true, kStable);
  Require(stopped.worker_error.empty(), "cancelled: " + stopped.worker_error);
  const auto fork = pair.Run(branch, 6, {}, {}, {}, true, kStable);
  Require(fork.worker_error.empty() &&
              fork.result.cached_prompt_tokens == kStable &&
              fork.result.tokens == outputs[0][1],
          "a checkpoint of a cancelled pass restores: " + fork.worker_error);
  pair.RequireSameCalls("cancelled in-pass checkpoint");
}

// A capture that fails on either rank only skips the checkpoint, as on one
// host: the request succeeds, and outputs do not change.
TEST_CASE("FailedCaptureSkipsCheckpoint") {
  for (const bool rank0_fails : {false, true}) {
    Pair pair({.cache = true, .fail_capture_once = rank0_fails},
              {.cache = true, .fail_capture_once = !rank0_fails});
    const auto first = pair.Run(prompt, 6, {}, {}, {}, true);
    Require(first.worker_error.empty(),
            "failed capture is not a failed request: " + first.worker_error);
    const auto next = pair.Run(prompt, 6, {}, {}, {}, true);
    Require(next.worker_error.empty(),
            "request after failed capture: " + next.worker_error);
    Require(next.result.tokens == first.result.tokens,
            "a skipped checkpoint keeps outputs");
    const auto reused = pair.Run(prompt, 6, {}, {}, {}, true);
    Require(reused.worker_error.empty() &&
                reused.result.cached_prompt_tokens == prompt.size() &&
                reused.result.tokens == first.result.tokens,
            "the next capture succeeds on both ranks");
  }
}

// A restore that fails on either rank is a miss: the request recomputes and
// the checkpoint an agreed request captured stays reusable.
TEST_CASE("FailedRestoreIsAMiss") {
  for (const bool rank0_fails : {false, true}) {
    Pair pair({.cache = true}, {.cache = true});
    const auto first = pair.Run(prompt, 6, {}, {}, {}, true);
    Require(first.worker_error.empty(), first.worker_error);
    pair.FailNextRestore(rank0_fails);
    const auto failed = pair.Run(prompt, 6, {}, {}, {}, true);
    Require(failed.worker_error.empty() &&
                failed.result.tokens == first.result.tokens,
            "a failed restore recomputes: " + failed.worker_error);
    const auto recovered = pair.Run(prompt, 6, {}, {}, {}, true);
    Require(recovered.worker_error.empty() &&
                recovered.result.cached_prompt_tokens == prompt.size() &&
                recovered.result.tokens == first.result.tokens,
            "the next request reuses again: " + recovered.worker_error);
  }
}

// Eviction involves only rank 0's table; what is left still restores.
TEST_CASE("EvictionUsesRankZeroTable") {
  Pair pair({.cache = true, .cache_row_bytes = 8192},
            {.cache = true, .cache_row_bytes = 8192});
  std::vector<std::vector<TextRunnerToken>> outputs;
  for (int i = 0; i < 4; ++i) {
    auto distinct = prompt;
    distinct[0] += i;
    const auto run = pair.Run(distinct, 3, {}, {}, {}, true);
    Require(run.worker_error.empty(), "eviction: " + run.worker_error);
    outputs.push_back(run.result.tokens);
  }
  for (int i = 0; i < 4; ++i) {
    auto distinct = prompt;
    distinct[0] += i;
    const auto run = pair.Run(distinct, 3, {}, {}, {}, true);
    Require(run.worker_error.empty() && run.result.tokens == outputs[i],
            "a request after eviction keeps its output: " + run.worker_error);
  }
  pair.RequireSameCalls("eviction");
}

TEST_CASE("CaptureSurvivesCancellation") {
  std::promise<void> entered, release;
  auto released = release.get_future().share();
  std::atomic<bool> cancelled{false};
  ToyOptions held{.cache = true};
  std::once_flag held_once;
  held.capture_hook = [&] {
    std::call_once(held_once, [&] { entered.set_value(); });
    released.wait();
  };
  Pair pair(held, {.cache = true});
  auto pending = std::async(std::launch::async, [&] {
    return pair.Run(prompt, 6, {}, {}, [&] { return cancelled.load(); }, true);
  });
  Require(entered.get_future().wait_for(std::chrono::seconds(5)) ==
              std::future_status::ready,
          "asynchronous capture starts");
  Require(Count(pair.rank0().Log(), "advance") == 0,
          "capture freezes the state before advance");
  cancelled = true;
  release.set_value();
  const auto stopped = pending.get();
  Require(stopped.worker_error.empty(),
          "cancel during capture: " + stopped.worker_error);
  const auto next = pair.Run(prompt, 3, {}, {}, {}, true);
  Require(next.worker_error.empty() && next.result.cached_prompt_tokens > 0,
          "joined capture survives cancellation");
  pair.RequireSameCalls("capture cancellation reuse");
}

// Mutating the instruction stream must fail even though every surviving
// frame is valid on its own and has a freshly contiguous transport index.
TEST_CASE("MutatedInstructionStreamFails") {
  for (int mutation = 0; mutation < 4; ++mutation) {
    auto runner = std::make_shared<ToyRunner>(ToyOptions{.cache = true});
    const auto executor_owner = HandExecutor(runner, 1);
    auto& executor = *executor_owner;
    const TpControlCommand begin{
        .sequence = 1, .max_tokens = 1, .prompt_tokens = {5, 9}};
    std::vector<gufo::server::TpInstruction> calls{
        {.op = TpInstructionOp::kPrefill, .count = 2, .prompt_size = 2},
        {.op = TpInstructionOp::kReuse, .prompt_size = 2},
        {.op = TpInstructionOp::kCancelPrepare}};
    gufo::server::TpExecutionDigest digest;
    for (const auto& call : calls) {
      const std::vector<TextRunnerToken> prefix{5, 9};
      gufo::server::DigestTpCall(digest, call, prefix);
      if (call.op == TpInstructionOp::kPrefill)
        gufo::server::DigestTpPrefill(
            digest, {.consumed_tokens = 2, .decode_ready = true}, 2);
      if (call.op == TpInstructionOp::kReuse)
        digest.Add(2);
    }
    if (mutation == 1)
      calls.pop_back();  // missing call
    if (mutation == 2)
      calls.erase(calls.begin() + 1);  // missing reuse
    if (mutation == 3)
      std::swap(calls[1], calls[2]);  // reordered calls
    calls.push_back(
        {.op = TpInstructionOp::kEnd, .count = 3, .digest = digest.value()});
    std::optional<std::string> outcome;
    const auto respond = [&](const TpControlResponse& response, std::string*) {
      if (response.kind == gufo::server::TpControlResponseKind::kSingle) {
        outcome = response.error;
      }
      return true;
    };
    std::string error;
    Require(executor.Execute(begin, respond, &error), error);
    for (std::size_t next = 0; next < calls.size(); ++next) {
      calls[next].index = next;
      Require(executor.Execute({.sequence = 1,
                                .kind = TpControlCommandKind::kInstruction,
                                .instruction = calls[next]},
                               respond, &error),
              error);
    }
    Require(outcome.has_value() && outcome->empty() == (mutation == 0),
            "instruction mutation is detected: " + outcome.value_or("none"));
    Require(executor.open_requests() == 0, "the verdict closes the request");
  }
}

// Rank 1 checks rank 0's greedy choice only where rank 0 selects: a reuse
// that leaves no logits (a mid-prompt checkpoint) is no selection point.
TEST_CASE("RankOneChecksOnlySelectionPoints") {
  auto runner =
      std::make_shared<ToyRunner>(ToyOptions{.select_needs_logits = true});
  const auto executor_owner = HandExecutor(runner, 1);
  auto& executor = *executor_owner;
  const std::vector<TextRunnerToken> whole{5, 9, 13, 17};
  std::vector<TpInstruction> calls{
      {.op = TpInstructionOp::kPrefill, .count = 2, .prompt_size = 2},
      {.op = TpInstructionOp::kReuse, .prompt_size = 2},
      {.op = TpInstructionOp::kPrefill,
       .offset = 2,
       .count = 2,
       .prompt_size = 4}};
  gufo::server::TpExecutionDigest digest;
  gufo::server::DigestTpCall(digest, calls[0], std::span(whole).first(2));
  gufo::server::DigestTpPrefill(
      digest, {.consumed_tokens = 2, .decode_ready = true}, 2);
  gufo::server::DigestTpCall(digest, calls[1]);
  digest.Add(2);
  gufo::server::DigestTpCall(digest, calls[2], whole);
  gufo::server::DigestTpPrefill(
      digest, {.consumed_tokens = 2, .decode_ready = true}, 4);
  calls.push_back(
      {.op = TpInstructionOp::kEnd, .count = 3, .digest = digest.value()});
  std::optional<std::string> verdict;
  const auto respond = [&](const TpControlResponse& response, std::string*) {
    if (response.kind == gufo::server::TpControlResponseKind::kSingle)
      verdict = response.error;
    return true;
  };
  std::string error;
  Require(executor.Execute(
              {.sequence = 1, .max_tokens = 1, .prompt_tokens = {5, 9, 13, 17}},
              respond, &error),
          error);
  for (std::size_t next = 0; next < calls.size(); ++next) {
    calls[next].index = next;
    Require(executor.Execute({.sequence = 1,
                              .kind = TpControlCommandKind::kInstruction,
                              .instruction = calls[next]},
                             respond, &error),
            error);
  }
  Require(verdict.has_value() && verdict->empty(),
          "a reuse without logits does not fail a greedy request: " +
              verdict.value_or("none"));
}

// Rank 1 chooses right after the forward that left logits, while rank 0
// selects, and checks rank 0's advance against that stored choice; a call
// in between outdates it, and the advance then selects on the spot.
TEST_CASE("RankOneChoosesAfterLogitForward") {
  auto runner = std::make_shared<ToyRunner>(ToyOptions{});
  const ToyRunner oracle(ToyOptions{});
  const auto executor_owner = HandExecutor(runner, 1);
  auto& executor = *executor_owner;
  std::optional<std::string> verdict;
  const auto respond = [&](const TpControlResponse& response, std::string*) {
    if (response.kind == gufo::server::TpControlResponseKind::kSingle)
      verdict = response.error;
    return true;
  };
  std::string error;
  std::uint64_t index = 0;
  const auto run = [&](TpInstruction instruction) {
    instruction.index = index++;
    Require(executor.Execute({.sequence = 1,
                              .kind = TpControlCommandKind::kInstruction,
                              .instruction = instruction},
                             respond, &error),
            error);
  };
  Require(executor.Execute(
              {.sequence = 1, .max_tokens = 8, .prompt_tokens = {5, 9}},
              respond, &error),
          error);
  std::vector<TextRunnerToken> tokens{5, 9};
  run({.op = TpInstructionOp::kPrefill, .count = 2, .prompt_size = 2});
  Require(runner->select_calls() == 1,
          "rank 1 chooses once the prefill left logits");
  const auto advance = [&](TextRunnerToken token) {
    run({.op = TpInstructionOp::kAdvance, .token = token});
    tokens.push_back(token);
  };
  advance(oracle.GreedyAfter(tokens));
  Require(runner->select_calls() == 2,
          "the advance is checked against the stored choice, and the next "
          "choice follows it");
  run({.op = TpInstructionOp::kCancelPrepare});
  advance(oracle.GreedyAfter(tokens));
  Require(runner->select_calls() == 4,
          "a call in between outdates the choice: the advance selects again");
  const auto wrong = oracle.GreedyAfter(tokens) % (kVocab - 1) + 1;
  advance(static_cast<TextRunnerToken>(wrong));
  Require(runner->select_calls() == 5,
          "a mismatch is caught through the stored choice");
  run({.op = TpInstructionOp::kEnd, .count = 5});
  Require(verdict.has_value() &&
              verdict->find("selected token") != std::string::npos,
          "the stored choice catches rank 0's different token: " +
              verdict.value_or("none"));
}

// A failed call on a lost device breaks the pair: every later call would
// fail too. On a usable device it fails only its request.
TEST_CASE("FailedCallOnLostDeviceBreaksPair") {
  for (const bool lost : {false, true}) {
    auto runner = std::make_shared<ToyRunner>(ToyOptions{});
    const auto executor_owner = HandExecutor(runner, 1);
    auto& executor = *executor_owner;
    const auto respond = [](const TpControlResponse&, std::string*) {
      return true;
    };
    std::string error;
    Require(executor.Execute(
                {.sequence = 1, .max_tokens = 1, .prompt_tokens = {5, 9}},
                respond, &error),
            error);
    if (lost) {
      runner->probe_status = TextModelRunner::DeviceProbeStatus::kLost;
    }
    // The toy refuses a prefill that does not continue its state.
    const bool ok =
        executor.Execute({.sequence = 1,
                          .kind = TpControlCommandKind::kInstruction,
                          .instruction = {.op = TpInstructionOp::kPrefill,
                                          .offset = 1,
                                          .count = 1,
                                          .prompt_size = 2}},
                         respond, &error);
    Require(ok != lost &&
                (!lost || error.find("device is lost") != std::string::npos),
            "a failed call breaks the pair exactly when the device is lost: " +
                error);
  }
}

// Rank 0 waits a bounded time for rank 1's hello.
TEST_CASE("RankZeroWaitsBoundedForHello") {
  std::shared_ptr<TpBulkSocket> bulk0, bulk1;
  std::string error;
  Require(TpBulkSocket::Pair(&bulk0, &bulk1, &error), error);
  // The pair's bound on rank 1's load.
  auto link = LinkOptions();
  link.load_timeout = std::chrono::milliseconds(50);
  const auto started = std::chrono::steady_clock::now();
  bool refused = false;
  try {
    (void)std::make_shared<TpMirroredRunner>(
        std::make_shared<ToyRunner>(ToyOptions{}),
        std::make_shared<CaptureSink>(), bulk0, link);
  } catch (const std::runtime_error& exception) {
    refused = std::string_view(exception.what()).find("did not arrive") !=
              std::string_view::npos;
  }
  Require(refused && std::chrono::steady_clock::now() - started <
                         std::chrono::seconds(5),
          "a missing hello fails the mirrored runner in time");
}

// A malformed bulk frame breaks the pair on rank 1.
TEST_CASE("MalformedBulkFrameBreaksPair") {
  std::shared_ptr<TpBulkSocket> bulk0, bulk1;
  std::string error;
  Require(TpBulkSocket::Pair(&bulk0, &bulk1, &error), error);
  TpExecutor executor(std::make_shared<ToyRunner>(ToyOptions{}), 1, bulk1);
  const std::array<std::byte, 5> junk{};
  Require(bulk0->Send({.kind = TpBulkKind::kRelease, .bytes = junk.size()},
                      junk, &error),
          error);
  const auto respond = [](const TpControlResponse&, std::string*) {
    return true;
  };
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  bool broken = false;
  for (std::uint64_t sequence = 1;
       !broken && std::chrono::steady_clock::now() < deadline; ++sequence) {
    broken = !executor.Execute(
        {.sequence = sequence, .max_tokens = 1, .prompt_tokens = {5}}, respond,
        &error);
    if (!broken) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
  Require(broken && error.find("malformed") != std::string::npos,
          "a malformed bulk frame fails rank 1: " + error);
}

// A multi-token decode without rank 0's draft counts is a protocol
// failure: each rank would choose its own cycle width.
TEST_CASE("MultiTokenDecodeNeedsDraftCounts") {
  for (const bool batch : {false, true}) {
    auto runner = std::make_shared<ToyRunner>(ToyOptions{.mtp = true});
    const auto executor_owner = HandExecutor(runner, 2);
    auto& executor = *executor_owner;
    const auto respond = [](const TpControlResponse&, std::string*) {
      return true;
    };
    std::string error;
    Require(
        executor.Execute({.sequence = 1, .max_tokens = 4, .prompt_tokens = {5}},
                         respond, &error),
        error);
    Require(
        executor.Execute({.sequence = 2, .max_tokens = 4, .prompt_tokens = {5}},
                         respond, &error),
        error);
    const TpControlCommand unplanned =
        batch ? TpControlCommand{.sequence = 0,
                                 .kind = TpControlCommandKind::kInstruction,
                                 .instruction =
                                     {.op = TpInstructionOp::kDecodeBatch,
                                      .batch = {{.sequence = 1,
                                                 .state = 0,
                                                 .count = 4,
                                                 .drafts = 3},
                                                {.sequence = 2,
                                                 .state = 1,
                                                 .count = 4}}}}
              : TpControlCommand{.sequence = 1,
                                 .kind = TpControlCommandKind::kInstruction,
                                 .instruction = {.op = TpInstructionOp::kDecode,
                                                 .count = 4}};
    Require(!executor.Execute(unplanned, respond, &error) &&
                error.find("draft count") != std::string::npos,
            "an unplanned multi-token decode is refused: " + error);
  }
}

// Rank 1 refuses a stream that names requests it does not know.
TEST_CASE("RankOneRefusesUnknownRequests") {
  auto runner = std::make_shared<ToyRunner>(ToyOptions{});
  const auto executor_owner = HandExecutor(runner, 2);
  auto& executor = *executor_owner;
  const auto respond = [](const TpControlResponse&, std::string*) {
    return true;
  };
  std::string error;
  Require(
      !executor.Execute({.sequence = 3,
                         .kind = TpControlCommandKind::kInstruction,
                         .instruction = {.op = TpInstructionOp::kPrefill,
                                         .count = 1,
                                         .prompt_size = 1}},
                        respond, &error) &&
          error.find("not open") != std::string::npos,
      "an instruction for an unknown request is a protocol failure: " + error);
  const auto batch_executor_owner = HandExecutor(runner, 2);
  auto& batch_executor = *batch_executor_owner;
  Require(batch_executor.Execute(
              {.sequence = 1, .max_tokens = 1, .prompt_tokens = {5}}, respond,
              &error),
          error);
  Require(
      !batch_executor.Execute(
          {.sequence = 0,
           .kind = TpControlCommandKind::kInstruction,
           .instruction = {.op = TpInstructionOp::kAdvanceBatch,
                           .batch = {{.sequence = 1, .state = 0},
                                     {.sequence = 2, .state = 1}}}},
          respond, &error) &&
          error.find("not open") != std::string::npos,
      "a batch member of an unknown request is a protocol failure: " + error);
}

// A batch member whose rebuilt constraint refuses rank 0's token fails its
// request; the batch and rank 1 go on.
TEST_CASE("RefusedBatchMemberFailsAlone") {
  auto runner =
      std::make_shared<ToyRunner>(ToyOptions{.width = 2, .constraint = true});
  const auto executor_owner = HandExecutor(runner, 2);
  auto& executor = *executor_owner;
  std::optional<std::string> verdict;
  const auto respond = [&](const TpControlResponse& response, std::string*) {
    if (response.kind == gufo::server::TpControlResponseKind::kSingle)
      verdict = response.error;
    return true;
  };
  std::string error;
  Require(executor.Execute(
              {.sequence = 1,
               .max_tokens = 4,
               .prompt_tokens = {5},
               .constrained = true,
               .constraint_source =
                   gufo::server::TpConstraintSource{
                       .response_format_json = R"({"type":"json_object"})"}},
              respond, &error),
          error);
  Require(
      executor.Execute({.sequence = 2, .max_tokens = 4, .prompt_tokens = {5}},
                       respond, &error),
      error);
  Require(
      executor.Execute(
          {.sequence = 0,
           .kind = TpControlCommandKind::kInstruction,
           .instruction = {.op = TpInstructionOp::kAdvanceBatch,
                           .batch = {{.sequence = 1, .state = 0, .token = 7},
                                     {.sequence = 2, .state = 1, .token = 7}}}},
          respond, &error),
      "a refused batch token is not a protocol failure: " + error);
  Require(executor.Execute({.sequence = 1,
                            .kind = TpControlCommandKind::kInstruction,
                            .instruction = {.op = TpInstructionOp::kEnd,
                                            .index = 1,
                                            .count = 1}},
                           respond, &error),
          error);
  Require(verdict.has_value() &&
              verdict->find("batched advance failed") != std::string::npos,
          "the refused member's verdict names the failure: " +
              verdict.value_or("none"));
  Require(executor.open_requests() == 1, "the other member stays open");
}

// Rank 1 rebuilds a kAuto constraint as rank 0 built it, with room for the
// reasoning opener: rank 0's grammar accepts the opener first, and so must
// rank 1's.
TEST_CASE("RankOneRebuildsAutoConstraint") {
  auto runner = std::make_shared<ToyRunner>(
      ToyOptions{.constraint = true, .think_pieces = true});
  const auto* json_object = R"({"type":"json_object"})";
  ChatRequest chat;
  const auto format = gufo::json::parse(json_object);
  chat.response_format = gufo::server::ParseResponseFormat(&format, false);
  gufo::sampling::SamplingConfig rank0_config;
  Require(
      runner->InitialOutputState(chat) == gufo::ext::InitialOutputState::kAuto,
      "the toy's initial output state is kAuto");
  (void)gufo::server::ConstrainChatRequest(chat, *runner, &rank0_config);
  gufo::sampling::SamplerState rank0_sampler{rank0_config};
  rank0_sampler.Accept(kThinkOpen);  // throws if rank 0 refused it
  const auto executor_owner = HandExecutor(runner, 1);
  auto& executor = *executor_owner;
  std::optional<std::string> verdict;
  const auto respond = [&](const TpControlResponse& response, std::string*) {
    if (response.kind == gufo::server::TpControlResponseKind::kSingle)
      verdict = response.error;
    return true;
  };
  std::string error;
  Require(executor.Execute({.sequence = 1,
                            .max_tokens = 4,
                            .prompt_tokens = {5},
                            .constrained = true,
                            .constraint_source =
                                gufo::server::TpConstraintSource{
                                    .response_format_json = json_object,
                                    .initial_output_state =
                                        gufo::ext::InitialOutputState::kAuto}},
                           respond, &error),
          error);
  const TpInstruction advance{.op = TpInstructionOp::kAdvance,
                              .token = kThinkOpen};
  gufo::server::TpExecutionDigest digest;
  gufo::server::DigestTpCall(digest, advance);
  gufo::server::DigestTpAdvance(digest, 1);
  Require(executor.Execute({.sequence = 1,
                            .kind = TpControlCommandKind::kInstruction,
                            .instruction = advance},
                           respond, &error),
          error);
  Require(executor.Execute({.sequence = 1,
                            .kind = TpControlCommandKind::kInstruction,
                            .instruction = {.op = TpInstructionOp::kEnd,
                                            .index = 1,
                                            .count = 1,
                                            .digest = digest.value()}},
                           respond, &error),
          error);
  Require(verdict.has_value() && verdict->empty(),
          "rank 1's kAuto constraint accepts the opener rank 0's does: " +
              verdict.value_or("none"));
}

// Rank 1 prefills with rank 0's prompt end, which may lie past the
// lookahead: the pool's lookahead stops at the next checkpoint.
TEST_CASE("RankOnePrefillsToRankZeroPromptEnd") {
  auto toy = std::make_shared<ToyRunner>(ToyOptions{});
  auto sink = std::make_shared<CaptureSink>();
  Direct direct(toy, sink);
  auto state = direct.NewState();
  direct.runner->BeginRequest(3);
  direct.runner->SetPromptContext(*state,
                                  std::make_shared<TpRequestContext>(3));
  const std::vector<TextRunnerToken> whole{4, 5, 6, 7, 8, 9, 10};
  const std::span<const TextRunnerToken> frontier(whole.data(), 3);
  state->SetPrefillLookahead(std::span(whole).subspan(3, 1));
  state->SetPrefillPromptEnd(whole.size());
  (void)direct.runner->Prefill(*state, frontier, 0, 3);
  const auto& sent = sink->sent.back().instruction;
  Require(sent.op == TpInstructionOp::kPrefill && sent.lookahead == 1 &&
              sent.prompt_end == whole.size(),
          "rank 0 sends its prompt end beside a shorter lookahead");
  Require(Count(toy->Log(), "prefill s0 @0 +3/3 end 7") == 1,
          "rank 0's runner sees the prompt end");

  auto runner1 = std::make_shared<ToyRunner>(ToyOptions{});
  const auto executor_owner = HandExecutor(runner1, 1);
  auto& executor = *executor_owner;
  const auto respond = [](const TpControlResponse&, std::string*) {
    return true;
  };
  std::string error;
  TpControlCommand begin{.sequence = 1, .max_tokens = 1};
  for (const auto token : whole)
    begin.prompt_tokens.push_back(static_cast<std::int32_t>(token));
  Require(executor.Execute(begin, respond, &error), error);
  auto prefill = sent;
  prefill.index = 0;
  Require(executor.Execute({.sequence = 1,
                            .kind = TpControlCommandKind::kInstruction,
                            .instruction = prefill},
                           respond, &error),
          error);
  Require(Count(runner1->Log(), "prefill s0 @0 +3/3 end 7") == 1,
          "rank 1 prefills with rank 0's prompt end, not its lookahead");
  std::string end_error;
  Require(direct.runner->EndRequest(3, &end_error), end_error);
}

// A forward that throws on one rank aborts the pair's collectives instead
// of ending its scope cleanly: the peer may wait in an exchange this rank
// never makes, and would otherwise wait until its exchange timeout.
TEST_CASE("ThrowingForwardAbortsCollectives") {
  const auto failing = [] {
    throw std::runtime_error("injected forward failure");
  };
  auto toy = std::make_shared<ToyRunner>(ToyOptions{.prefill_hook = failing});
  auto sink = std::make_shared<CaptureSink>();
  auto scope = std::make_shared<RecordingScope>();
  Direct direct(toy, sink, scope);
  auto state = direct.NewState();
  direct.runner->BeginRequest(3);
  direct.runner->SetPromptContext(*state,
                                  std::make_shared<TpRequestContext>(3));
  const std::vector<TextRunnerToken> prompt{4, 5, 6};
  bool threw = false;
  try {
    (void)direct.runner->Prefill(*state, prompt, 0, 3);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  Require(threw && scope->began.size() == 1 && scope->ended == 0 &&
              scope->aborted.size() == 1 &&
              scope->aborted.front().find("injected forward failure") !=
                  std::string::npos,
          "rank 0's failed forward aborts its scope instead of ending it");
  Require(direct.runner->Failure().find("injected forward failure") !=
              std::string::npos,
          "an abort fails the pair at once, not at the next call");

  auto runner1 =
      std::make_shared<ToyRunner>(ToyOptions{.prefill_hook = failing});
  auto scope1 = std::make_shared<RecordingScope>();
  const auto executor_owner = HandExecutor(runner1, 1, scope1);
  auto& executor = *executor_owner;
  const auto respond = [](const TpControlResponse&, std::string*) {
    return true;
  };
  std::string error;
  TpControlCommand begin{.sequence = 1, .max_tokens = 1};
  for (const auto token : prompt)
    begin.prompt_tokens.push_back(static_cast<std::int32_t>(token));
  Require(executor.Execute(begin, respond, &error), error);
  auto prefill = sink->sent.back().instruction;
  prefill.index = 0;
  Require(prefill.op == TpInstructionOp::kPrefill,
          "rank 0 sent the failed prefill");
  Require(!executor.Execute({.sequence = 1,
                             .kind = TpControlCommandKind::kInstruction,
                             .instruction = prefill},
                            respond, &error) &&
              error.find("injected forward failure") != std::string::npos,
          "rank 1 stops serving the pair after an abort: " + error);
  Require(scope1->began.size() == 1 && scope1->ended == 0 &&
              scope1->aborted.size() == 1 &&
              scope1->aborted.front().find("injected forward failure") !=
                  std::string::npos,
          "rank 1's failed forward aborts its scope instead of ending it");
}

// A request rank 1 was never told about is withdrawn on rank 0 alone: it
// sends nothing and leaves nothing behind, not even a rejection, so its
// name could open again.
TEST_CASE("UnannouncedRequestWithdrawsOnRankZero") {
  auto toy = std::make_shared<ToyRunner>(ToyOptions{});
  auto sink = std::make_shared<CaptureSink>();
  Direct direct(toy, sink, nullptr);
  direct.runner->BeginRequest(5);
  direct.runner->CancelRequest(5);
  std::string end_error;
  Require(sink->sent.empty() && !direct.runner->EndRequest(5, &end_error) &&
              direct.runner->AwaitDependencies(5),
          "a withdrawn request sends nothing and is closed");
  bool reopened = true;
  try {
    direct.runner->BeginRequest(5);
  } catch (const std::logic_error&) {
    reopened = false;
  }
  Require(reopened, "a withdrawn request is neither unsettled nor rejected");
  direct.runner->CancelRequest(5);
}

// A constraint's runtime failure inside a decode under a constraint rank 1
// holds too (a grammar work limit, no valid token) follows from the request
// alone, so both ranks meet it at the same point: each ends its scope
// cleanly, only that request fails, and the pair serves the next one.
TEST_CASE("SharedConstraintFailureFailsRequest") {
  const auto failing_once = [] {
    return [failures = std::make_shared<int>(1)] {
      if ((*failures)-- > 0)
        throw gufo::sampling::ConstraintRuntimeError(
            "JSON token mask work limit exceeded");
    };
  };
  const gufo::server::TpConstraintSource source{
      .response_format_json = R"({"type":"json_object"})"};
  auto toy = std::make_shared<ToyRunner>(ToyOptions{
      .mtp = true, .decode_hook = failing_once(), .constraint = true});
  auto sink = std::make_shared<CaptureSink>();
  auto scope = std::make_shared<RecordingScope>();
  Direct direct(toy, sink, scope);
  auto state = direct.NewState();
  direct.runner->BeginRequest(3, true);
  direct.runner->SetPromptContext(*state,
                                  std::make_shared<TpRequestContext>(3));
  gufo::sampling::SamplingConfig constrained;
  constrained.constraint =
      gufo::server::tp_detail::RebuildConstraint(source, *toy);
  gufo::sampling::SamplerState sampler(constrained);
  bool threw = false;
  try {
    (void)direct.runner->DecodeStep(*state, 4, sampler);
  } catch (const gufo::sampling::ConstraintRuntimeError&) {
    threw = true;
  }
  Require(threw && scope->ended == 1 && scope->aborted.empty() &&
              direct.runner->Failure().empty(),
          "rank 0 ends its scope after a shared constraint's failure and "
          "stays paired");
  std::string end_error;
  (void)direct.runner->EndRequest(3, &end_error);
  direct.runner->BeginRequest(4);
  direct.runner->SetPromptContext(*state,
                                  std::make_shared<TpRequestContext>(4));
  const std::vector<TextRunnerToken> prompt{4, 5, 6};
  (void)direct.runner->Prefill(*state, prompt, 0, 3);
  Require(direct.runner->EndRequest(4, &end_error) && scope->ended == 2 &&
              scope->aborted.empty() && direct.runner->Failure().empty(),
          "rank 0 serves the next request: " + end_error);

  // Rank 1 executes what rank 0 sent, in order.
  auto runner1 = std::make_shared<ToyRunner>(ToyOptions{
      .mtp = true, .decode_hook = failing_once(), .constraint = true});
  auto scope1 = std::make_shared<RecordingScope>();
  const auto executor_owner = HandExecutor(runner1, 1, scope1);
  auto& executor = *executor_owner;
  std::map<std::uint64_t, std::string> verdicts;
  const auto respond = [&](const TpControlResponse& response, std::string*) {
    if (response.kind == gufo::server::TpControlResponseKind::kSingle)
      verdicts[response.sequence] = response.error;
    return true;
  };
  std::string error;
  std::set<std::uint64_t> begun;
  for (const auto& sent : sink->sent) {
    if (sent.sequence != 0 && begun.insert(sent.sequence).second) {
      TpControlCommand begin{.sequence = sent.sequence, .max_tokens = 4};
      for (const auto token : prompt)
        begin.prompt_tokens.push_back(static_cast<std::int32_t>(token));
      if (sent.sequence == 3) {
        begin.constrained = true;
        begin.constraint_source = source;
      }
      Require(executor.Execute(begin, respond, &error), error);
    }
    Require(executor.Execute({.sequence = sent.sequence,
                              .kind = TpControlCommandKind::kInstruction,
                              .instruction = sent.instruction},
                             respond, &error),
            "rank 1 stays paired after a constraint failure: " + error);
  }
  Require(scope1->ended == 2 && scope1->aborted.empty(),
          "rank 1 ends both scopes cleanly");
  Require(
      verdicts.size() == 2 &&
          verdicts[3].find("JSON token mask work limit") != std::string::npos &&
          verdicts[4].empty(),
      "only the request whose constraint failed fails on rank 1: " +
          verdicts[3] + " / " + verdicts[4]);
}

/// A channel with no free slot while a decode is in flight, as when rank 1
/// waits in the decode's forward and reads nothing: a cache instruction then
/// waits until rank 0's scope ends. `stuck` reports one that waited too long.
class FullChannel final : public TpInstructionSink, public TpCallScope {
public:
  void Synchronize(std::uint64_t, TpInstruction,
                   const std::function<void()>& local) override {
    local();
  }
  bool Send(std::uint64_t, TpInstruction instruction, std::uint64_t* index,
            std::string*) override {
    std::unique_lock<std::mutex> lock(mutex_);
    if (index != nullptr)
      *index = next_;
    ++next_;
    if (instruction.op == TpInstructionOp::kDecode) {
      in_flight_ = true;
    } else if (instruction.op == TpInstructionOp::kReconcile &&
               !free_.wait_for(lock, std::chrono::seconds(5),
                               [this] { return !in_flight_ || stuck; })) {
      stuck = true;
    }
    return true;
  }
  bool Begin(std::uint64_t, std::string*) override { return true; }
  bool End(std::uint64_t, std::string*) override {
    Release();
    return true;
  }
  void Abort(std::string) noexcept override { Release(); }
  std::atomic<bool> stuck{false};

private:
  void Release() noexcept {
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      in_flight_ = false;
    }
    free_.notify_all();
  }
  std::mutex mutex_;
  std::condition_variable free_;
  std::uint64_t next_{0};
  bool in_flight_{false};
};

// Cache instructions hold the runner's lock while they wait for a channel
// slot, and rank 1 frees none until rank 0 joins the decode it was sent. Rank
// 0 must therefore not take that lock between sending a constrained decode
// and joining it. The window is short, so many decodes race the cache threads.
TEST_CASE("CacheOpsDuringConstrainedDecodeDoNotDeadlock") {
  auto toy = std::make_shared<ToyRunner>(
      ToyOptions{.mtp = true,
                 .decode_hook =
                     [] {
                       throw gufo::sampling::ConstraintRuntimeError(
                           "ends the decode, leaving the state as it was");
                     },
                 .constraint = true});
  auto channel = std::make_shared<FullChannel>();
  Direct direct(toy, channel, channel);
  auto state = direct.NewState();
  std::vector<std::unique_ptr<TextRunnerState>> cached;
  for (int i = 0; i < 4; ++i)
    cached.push_back(direct.NewState());
  direct.runner->BeginRequest(3, true);
  direct.runner->SetPromptContext(*state,
                                  std::make_shared<TpRequestContext>(3));
  gufo::sampling::SamplingConfig constrained;
  constrained.constraint = gufo::server::tp_detail::RebuildConstraint(
      {.response_format_json = R"({"type":"json_object"})"}, *toy);
  gufo::sampling::SamplerState sampler(constrained);

  std::atomic<bool> done{false};
  std::vector<std::thread> captures;
  for (auto& slot : cached) {
    captures.emplace_back([&, slot = slot.get()] {
      while (!done.load())
        direct.runner->ReconcileComponentState(*slot, 0);
    });
  }
  int decodes = 0;
  for (int i = 0; i < 2000 && !channel->stuck.load(); ++i) {
    try {
      (void)direct.runner->DecodeStep(*state, 4, sampler);
    } catch (const gufo::sampling::ConstraintRuntimeError&) {
      ++decodes;
    }
  }
  done = true;
  for (auto& capture : captures)
    capture.join();
  Require(!channel->stuck.load(),
          "rank 0 joins decode " + std::to_string(decodes) +
              " while a cache instruction waits for a channel slot");
  Require(decodes == 2000 && direct.runner->Failure().empty(),
          "every decode ran and the pair stays up");
  std::string error;
  Require(direct.runner->EndRequest(3, &error), error);
}

// A constraint's runtime failure where no constraint is shared (here a
// prefill, which samples nothing) may be one rank's alone: each rank aborts
// its scope and breaks the pair.
TEST_CASE("UnsharedConstraintFailureBreaksPair") {
  const auto failing = [] {
    throw gufo::sampling::ConstraintRuntimeError(
        "JSON token mask work limit exceeded");
  };
  auto toy = std::make_shared<ToyRunner>(ToyOptions{.prefill_hook = failing});
  auto sink = std::make_shared<CaptureSink>();
  auto scope = std::make_shared<RecordingScope>();
  Direct direct(toy, sink, scope);
  auto state = direct.NewState();
  direct.runner->BeginRequest(3);
  direct.runner->SetPromptContext(*state,
                                  std::make_shared<TpRequestContext>(3));
  const std::vector<TextRunnerToken> prompt{4, 5, 6};
  bool threw = false;
  try {
    (void)direct.runner->Prefill(*state, prompt, 0, 3);
  } catch (const gufo::sampling::ConstraintRuntimeError&) {
    threw = true;
  }
  Require(threw && scope->ended == 0 && scope->aborted.size() == 1 &&
              !direct.runner->Failure().empty(),
          "rank 0 aborts after an unshared constraint failure");

  auto runner1 =
      std::make_shared<ToyRunner>(ToyOptions{.prefill_hook = failing});
  auto scope1 = std::make_shared<RecordingScope>();
  const auto executor_owner = HandExecutor(runner1, 1, scope1);
  auto& executor = *executor_owner;
  const auto respond = [](const TpControlResponse&, std::string*) {
    return true;
  };
  std::string error;
  TpControlCommand begin{.sequence = 3, .max_tokens = 1};
  for (const auto token : prompt)
    begin.prompt_tokens.push_back(static_cast<std::int32_t>(token));
  Require(executor.Execute(begin, respond, &error), error);
  bool served = true;
  for (const auto& sent : sink->sent) {
    served = executor.Execute({.sequence = sent.sequence,
                               .kind = TpControlCommandKind::kInstruction,
                               .instruction = sent.instruction},
                              respond, &error);
    if (!served)
      break;
  }
  Require(!served && scope1->ended == 0 && scope1->aborted.size() == 1,
          "rank 1 aborts after an unshared constraint failure: " + error);
}

// A constraint source rank 1 cannot rebuild breaks the pair before the
// request's first call: rank 0 would treat its failures as shared.
TEST_CASE("UnrebuildableConstraintBreaksPair") {
  auto runner1 = std::make_shared<ToyRunner>(ToyOptions{});
  auto scope1 = std::make_shared<RecordingScope>();
  const auto executor_owner = HandExecutor(runner1, 1, scope1);
  const auto respond = [](const TpControlResponse&, std::string*) {
    return true;
  };
  std::string error;
  const bool opened = executor_owner->Execute(
      {.sequence = 3,
       .max_tokens = 4,
       .prompt_tokens = {5},
       .constrained = true,
       .constraint_source =
           gufo::server::TpConstraintSource{.response_format_json =
                                                R"({"type":"json_object"})"}},
      respond, &error);
  Require(!opened && scope1->aborted.size() == 1 &&
              error.find("could not rebuild") != std::string::npos,
          "rank 1 breaks the pair on a constraint it cannot rebuild: " + error);
}

// A batched decode member's constraint failure under a shared constraint
// fails that member alone on both ranks; the batch's other members and the
// pair go on.
TEST_CASE("SharedConstraintBatchMemberFailsAlone") {
  const auto failing_once = [] {
    return [failures = std::make_shared<int>(1)] {
      if ((*failures)-- > 0)
        throw gufo::sampling::ConstraintRuntimeError(
            "JSON token mask work limit exceeded");
    };
  };
  const gufo::server::TpConstraintSource source{
      .response_format_json = R"({"type":"json_object"})"};
  const ToyOptions options{.mtp = true,
                           .decode_hook = failing_once(),
                           .width = 2,
                           .constraint = true};
  auto toy = std::make_shared<ToyRunner>(options);
  auto sink = std::make_shared<CaptureSink>();
  auto scope = std::make_shared<RecordingScope>();
  Direct direct(toy, sink, scope);
  auto first = direct.NewState();
  auto second = direct.NewState();
  direct.runner->BeginRequest(1, true);
  direct.runner->BeginRequest(2);
  direct.runner->SetPromptContext(*first,
                                  std::make_shared<TpRequestContext>(1));
  direct.runner->SetPromptContext(*second,
                                  std::make_shared<TpRequestContext>(2));
  gufo::sampling::SamplingConfig constrained;
  constrained.constraint =
      gufo::server::tp_detail::RebuildConstraint(source, *toy);
  std::array samplers{gufo::sampling::SamplerState{constrained},
                      gufo::sampling::SamplerState{{}}};
  const std::array decodes{
      gufo::server::TextRunnerDecode{
          .state = *first, .max_tokens = 4, .sampler = samplers[0]},
      gufo::server::TextRunnerDecode{
          .state = *second, .max_tokens = 4, .sampler = samplers[1]}};
  const auto steps = direct.runner->DecodeBatch(decodes);
  bool constraint_failed = false;
  try {
    if (steps[0].failure)
      std::rethrow_exception(steps[0].failure);
  } catch (const gufo::sampling::ConstraintRuntimeError&) {
    constraint_failed = true;
  } catch (...) {
  }
  Require(constraint_failed && !steps[1].failure && scope->ended == 1 &&
              scope->aborted.empty() && direct.runner->Failure().empty() &&
              std::ranges::any_of(sink->sent,
                                  [](const auto& sent) {
                                    return sent.instruction.op ==
                                           TpInstructionOp::kDecodeBatch;
                                  }),
          "rank 0 fails only the batch member whose shared constraint "
          "failed");

  auto runner1 =
      std::make_shared<ToyRunner>(ToyOptions{.mtp = true,
                                             .decode_hook = failing_once(),
                                             .width = 2,
                                             .constraint = true});
  auto scope1 = std::make_shared<RecordingScope>();
  const auto executor_owner = HandExecutor(runner1, 2, scope1);
  auto& executor = *executor_owner;
  const auto respond = [](const TpControlResponse&, std::string*) {
    return true;
  };
  std::string error;
  std::set<std::uint64_t> begun;
  for (const auto& sent : sink->sent) {
    if (sent.sequence != 0 && begun.insert(sent.sequence).second) {
      TpControlCommand begin{
          .sequence = sent.sequence, .max_tokens = 4, .prompt_tokens = {5}};
      if (sent.sequence == 1) {
        begin.constrained = true;
        begin.constraint_source = source;
      }
      Require(executor.Execute(begin, respond, &error), error);
    }
    Require(
        executor.Execute({.sequence = sent.sequence,
                          .kind = TpControlCommandKind::kInstruction,
                          .instruction = sent.instruction},
                         respond, &error),
        "rank 1 stays paired after a member's constraint failure: " + error);
  }
  Require(scope1->ended == 1 && scope1->aborted.empty(),
          "rank 1 ends the batch's scope cleanly");
}

// Any other member failure may be one rank's alone: the batch fails as a
// whole and each rank aborts its scope.
TEST_CASE("OtherBatchMemberFailureFailsBatch") {
  const auto failing_once = [] {
    return [failures = std::make_shared<int>(1)] {
      if ((*failures)-- > 0)
        throw std::runtime_error("injected advance failure");
    };
  };
  auto toy =
      std::make_shared<ToyRunner>(ToyOptions{.advance_hook = failing_once()});
  auto sink = std::make_shared<CaptureSink>();
  auto scope = std::make_shared<RecordingScope>();
  Direct direct(toy, sink, scope);
  auto first = direct.NewState();
  auto second = direct.NewState();
  direct.runner->BeginRequest(1);
  direct.runner->BeginRequest(2);
  direct.runner->SetPromptContext(*first,
                                  std::make_shared<TpRequestContext>(1));
  direct.runner->SetPromptContext(*second,
                                  std::make_shared<TpRequestContext>(2));
  std::array<std::exception_ptr, 2> failures;
  const std::array advances{
      gufo::server::TextRunnerAdvance{
          .state = *first, .token = 7, .failure = &failures[0]},
      gufo::server::TextRunnerAdvance{
          .state = *second, .token = 7, .failure = &failures[1]}};
  direct.runner->AdvanceBatch(advances);
  Require(failures[0] && failures[1] && scope->ended == 0 &&
              scope->aborted.size() == 1 && !direct.runner->Failure().empty(),
          "rank 0 aborts after a batch member's own failure");

  auto runner1 =
      std::make_shared<ToyRunner>(ToyOptions{.advance_hook = failing_once()});
  auto scope1 = std::make_shared<RecordingScope>();
  const auto executor_owner = HandExecutor(runner1, 2, scope1);
  auto& executor = *executor_owner;
  const auto respond = [](const TpControlResponse&, std::string*) {
    return true;
  };
  std::string error;
  std::set<std::uint64_t> begun;
  bool served = true;
  for (const auto& sent : sink->sent) {
    if (sent.sequence != 0 && begun.insert(sent.sequence).second) {
      Require(executor.Execute({.sequence = sent.sequence,
                                .max_tokens = 4,
                                .prompt_tokens = {5}},
                               respond, &error),
              error);
    }
    served = executor.Execute({.sequence = sent.sequence,
                               .kind = TpControlCommandKind::kInstruction,
                               .instruction = sent.instruction},
                              respond, &error);
    if (!served)
      break;
  }
  Require(!served && scope1->ended == 0 && scope1->aborted.size() == 1 &&
              error.find("injected advance failure") != std::string::npos,
          "rank 1 aborts after a batch member's own failure: " + error);
}

// The mirrored runner alone: every call belongs to the request its state is
// leased to, forwards bind their instruction's collective scope, a batch is
// one instruction, and a request that reuses what another computed depends
// on rank 1's verdict on it.
TEST_CASE("MirroredRunnerCallsFollowLeases") {
  auto toy = std::make_shared<ToyRunner>(ToyOptions{.cache = true});
  auto sink = std::make_shared<CaptureSink>();
  auto scope = std::make_shared<RecordingScope>();
  Direct direct(toy, sink, scope);
  auto runner = direct.runner;
  auto first = direct.NewState();
  auto second = direct.NewState();
  const std::vector<TextRunnerToken> short_prompt{4, 5, 6};
  bool refused = false;
  try {
    (void)runner->Prefill(*first, short_prompt, 0, 3);
  } catch (const std::logic_error&) {
    refused = true;
  }
  Require(refused && sink->sent.empty(),
          "a call on a state no request leases is refused unsent");

  runner->BeginRequest(7);
  runner->BeginRequest(8);
  runner->SetPromptContext(*first, std::make_shared<TpRequestContext>(7));
  runner->SetPromptContext(*second, std::make_shared<TpRequestContext>(8));
  (void)runner->Prefill(*first, short_prompt, 0, 3);
  (void)runner->Prefill(*second, short_prompt, 0, 3);
  // Leasing a state binds it on rank 1 too, before the request's calls.
  Require(sink->sent.size() == 4 &&
              sink->sent[0].instruction.op == TpInstructionOp::kPromptContext &&
              sink->sent[0].sequence == 7 &&
              sink->sent[1].instruction.op == TpInstructionOp::kPromptContext &&
              sink->sent[1].sequence == 8 && sink->sent[2].sequence == 7 &&
              sink->sent[3].sequence == 8,
          "each call names the request its state is leased to");

  std::exception_ptr failures[2];
  const gufo::server::TextRunnerAdvance advances[] = {
      {.state = *first, .token = 9, .failure = &failures[0]},
      {.state = *second, .token = 10, .failure = &failures[1]}};
  runner->AdvanceBatch(advances);
  const auto& batch = sink->sent.back();
  Require(batch.sequence == 0 &&
              batch.instruction.op == TpInstructionOp::kAdvanceBatch &&
              batch.instruction.batch.size() == 2 &&
              batch.instruction.batch[0].sequence == 7 &&
              batch.instruction.batch[0].state == 0 &&
              batch.instruction.batch[0].token == 9 &&
              batch.instruction.batch[1].sequence == 8 &&
              batch.instruction.batch[1].state == 1 && !failures[0] &&
              !failures[1],
          "a batched advance is one instruction naming each member");
  Require(Count(toy->Log(), "batch 2") == 1,
          "rank 0 runs the batch as one call");
  std::vector<std::uint64_t> forwards;
  for (const auto& sent : sink->sent) {
    if (sent.instruction.op == TpInstructionOp::kPrefill ||
        sent.instruction.op == TpInstructionOp::kAdvanceBatch) {
      forwards.push_back(sent.instruction.index);
    }
  }
  Require(scope->began == forwards,
          "every forward binds its instruction's collective scope");

  std::string error;
  Require(runner->EndRequest(7, &error) && runner->EndRequest(8, &error),
          error);
  Require(!runner->EndRequest(7, &error), "a request ends once");
  Require(runner->CanContinue(*first, 3) && runner->CanContinue(*second, 3),
          "an ended request's state is reusable before its verdict");
  // Requests that reuse those states depend on the verdicts.
  runner->BeginRequest(9);
  runner->BeginRequest(10);
  runner->SetPromptContext(*first, std::make_shared<TpRequestContext>(9));
  runner->SetPromptContext(*second, std::make_shared<TpRequestContext>(10));
  runner->Settle(7, true);
  runner->Settle(8, false);
  Require(runner->AwaitDependencies(9),
          "a request that reused an agreed state stands");
  Require(!runner->AwaitDependencies(10),
          "a request that reused a rejected state fails too");
  Require(runner->CanContinue(*first, 3),
          "an agreed request's state is reusable");
  Require(!runner->CanContinue(*second, 3),
          "a rejected request's state is not reused");
  second->Invalidate();
  Require(runner->CanContinue(*second, 3), "a reset state is clean");
  Require(runner->EndRequest(9, &error) && runner->EndRequest(10, &error),
          error);
  bool unleased = false;
  try {
    runner->Advance(*first, 5);
  } catch (const std::logic_error&) {
    unleased = true;
  }
  Require(unleased, "an ended request releases its state");
}

// A failed send fails the pair at once: the sink stops its channel, and a
// request waiting for a verdict wakes instead of waiting out its grace.
TEST_CASE("FailedSendFailsPair") {
  auto toy = std::make_shared<ToyRunner>(ToyOptions{.cache = true});
  auto sink = std::make_shared<RefusingSink>();
  Direct direct(toy, sink);
  auto runner = direct.runner;
  auto state = direct.NewState();
  const std::vector<TextRunnerToken> short_prompt{4, 5, 6};
  runner->BeginRequest(7);
  runner->SetPromptContext(*state, std::make_shared<TpRequestContext>(7));
  (void)runner->Prefill(*state, short_prompt, 0, 3);
  // Request 9 reuses what the still-open request 7 left.
  runner->BeginRequest(9);
  runner->SetPromptContext(*state, std::make_shared<TpRequestContext>(9));
  auto waiting = std::async(std::launch::async,
                            [&] { return runner->AwaitDependencies(9); });
  sink->refuse = true;
  bool threw = false;
  try {
    runner->Advance(*state, 5);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  Require(threw, "a failed send fails the call");
  Require(
      waiting.wait_for(std::chrono::seconds(5)) == std::future_status::ready &&
          !waiting.get(),
      "a request waiting for a verdict fails with the pair");
  {
    const std::lock_guard<std::mutex> lock(sink->mutex);
    Require(sink->failed.find("injected send failure") != std::string::npos,
            "the runner stops the sink's channel: " + sink->failed);
  }
  Require(!runner->Failure().empty(), "the runner reports the failure");
}

// A batched multi-token decode is one instruction carrying each member's
// budget and draw state and rank 0's draft plan.
TEST_CASE("BatchedMultiTokenDecodeIsOneInstruction") {
  auto toy = std::make_shared<ToyRunner>(
      ToyOptions{.mtp = true, .width = 2, .batch_plan = 1});
  auto sink = std::make_shared<CaptureSink>();
  auto scope = std::make_shared<RecordingScope>();
  Direct direct(toy, sink, scope);
  auto runner = direct.runner;
  Require(runner->Descriptor().capabilities.batched_multi_token_decode,
          "TP2 offers batched multi-token decoding");
  auto first = direct.NewState();
  auto second = direct.NewState();
  const std::vector<TextRunnerToken> short_prompt{4, 5, 6};
  runner->BeginRequest(7);
  runner->BeginRequest(8);
  runner->SetPromptContext(*first, std::make_shared<TpRequestContext>(7));
  runner->SetPromptContext(*second, std::make_shared<TpRequestContext>(8));
  (void)runner->Prefill(*first, short_prompt, 0, 3);
  (void)runner->Prefill(*second, short_prompt, 0, 3);
  gufo::sampling::SamplerState samplers[] = {
      gufo::sampling::SamplerState{gufo::sampling::SamplingConfig{}},
      gufo::sampling::SamplerState{gufo::sampling::SamplingConfig{}}};
  const gufo::server::TextRunnerDecode decodes[] = {
      {.state = *first, .max_tokens = 5, .sampler = samplers[0]},
      {.state = *second, .max_tokens = 1, .sampler = samplers[1]}};
  const auto steps = runner->DecodeBatch(decodes);
  const auto& batch = sink->sent.back();
  Require(batch.sequence == 0 &&
              batch.instruction.op == TpInstructionOp::kDecodeBatch &&
              batch.instruction.batch_drafts == 2 &&
              batch.instruction.batch.size() == 2 &&
              batch.instruction.batch[0].sequence == 7 &&
              batch.instruction.batch[0].count == 5 &&
              batch.instruction.batch[0].pending == -1 &&
              batch.instruction.batch[1].sequence == 8 &&
              batch.instruction.batch[1].state == 1 &&
              batch.instruction.batch[1].count == 1,
          "a batched decode is one instruction naming each member");
  Require(steps.size() == 2 && steps[0].selections.size() == 2 &&
              steps[1].selections.size() == 1 && !steps[0].failure &&
              !steps[1].failure,
          "each member decodes within the plan and its budget");
  Require(Count(toy->Log(), "decode batch 2 plan 1") == 1,
          "rank 0 runs the batch as one call with its plan");
  Require(
      !scope->began.empty() && scope->began.back() == batch.instruction.index,
      "the batch binds its instruction's collective scope");
  std::string error;
  Require(runner->EndRequest(7, &error) && runner->EndRequest(8, &error),
          error);
}

// A runner that plans no draft count would let each rank choose its own
// cycle width, so its steps run one token at a time: rank 0 selects and
// advances, and rank 1 never sees a multi-token decode.
TEST_CASE("OneTokenBatchNamesTheStop") {
  auto toy = std::make_shared<ToyRunner>(
      ToyOptions{.mtp = true, .width = 2, .step_plan = std::nullopt});
  Direct direct(toy, std::make_shared<CaptureSink>());
  auto runner = direct.runner;
  auto first = direct.NewState();
  auto second = direct.NewState();
  runner->BeginRequest(7);
  runner->BeginRequest(8);
  runner->SetPromptContext(*first, std::make_shared<TpRequestContext>(7));
  runner->SetPromptContext(*second, std::make_shared<TpRequestContext>(8));
  // The toy ends every sequence of 40 tokens.
  const std::vector<TextRunnerToken> prompt(40, 4);
  for (auto* state : {first.get(), second.get()})
    for (std::size_t at = 0; at < prompt.size();)
      at += runner->Prefill(*state, prompt, at, prompt.size() - at)
                .consumed_tokens;
  gufo::sampling::SamplingConfig greedy;
  greedy.temperature = 0.0F;
  gufo::sampling::SamplerState samplers[] = {
      gufo::sampling::SamplerState{greedy},
      gufo::sampling::SamplerState{greedy}};
  const gufo::server::TextRunnerDecode decodes[] = {
      {.state = *first, .max_tokens = 5, .sampler = samplers[0]},
      {.state = *second, .max_tokens = 5, .sampler = samplers[1]}};
  const auto single = runner->DecodeStep(*first, 5, samplers[0]);
  Require(single.stop && single.stop_token == kEos,
          "the default step names the token that ended the response");
  for (const auto& step : runner->DecodeBatch(decodes))
    Require(!step.failure && step.stop && step.stop_token == kEos,
            "a mirrored batch names the token, as a single step does");
  std::string error;
  Require(runner->EndRequest(7, &error) && runner->EndRequest(8, &error),
          error);
}

TEST_CASE("RunnerWithoutDraftPlanDecodesSingly") {
  auto toy = std::make_shared<ToyRunner>(
      ToyOptions{.mtp = true, .width = 2, .step_plan = std::nullopt});
  auto sink = std::make_shared<CaptureSink>();
  Direct direct(toy, sink);
  auto runner = direct.runner;
  auto first = direct.NewState();
  auto second = direct.NewState();
  const std::vector<TextRunnerToken> short_prompt{4, 5, 6};
  runner->BeginRequest(7);
  runner->BeginRequest(8);
  runner->SetPromptContext(*first, std::make_shared<TpRequestContext>(7));
  runner->SetPromptContext(*second, std::make_shared<TpRequestContext>(8));
  (void)runner->Prefill(*first, short_prompt, 0, 3);
  (void)runner->Prefill(*second, short_prompt, 0, 3);
  gufo::sampling::SamplerState samplers[] = {
      gufo::sampling::SamplerState{Sampled()},
      gufo::sampling::SamplerState{Sampled()}};
  const auto step = runner->DecodeStep(*first, 5, samplers[0]);
  Require(step.selections.size() == 1 && !step.failure &&
              sink->sent.back().instruction.op == TpInstructionOp::kAdvance,
          "an unplanned step decodes one token and mirrors its advance");
  const gufo::server::TextRunnerDecode decodes[] = {
      {.state = *first, .max_tokens = 5, .sampler = samplers[0]},
      {.state = *second, .max_tokens = 5, .sampler = samplers[1]}};
  const auto steps = runner->DecodeBatch(decodes);
  Require(
      steps.size() == 2 && steps[0].selections.size() == 1 &&
          steps[1].selections.size() == 1 && !steps[0].failure &&
          !steps[1].failure &&
          sink->sent.back().instruction.op == TpInstructionOp::kAdvanceBatch,
      "an unplanned batch decodes one token each in a mirrored batch");
  Require(std::ranges::none_of(
              sink->sent,
              [](const CaptureSink::Sent& sent) {
                return sent.instruction.op == TpInstructionOp::kDecode ||
                       sent.instruction.op == TpInstructionOp::kDecodeBatch;
              }) &&
              Count(toy->Log(), "decode") == 0,
          "rank 1 sees no multi-token decode without rank 0's plan");
  std::string error;
  Require(runner->EndRequest(7, &error) && runner->EndRequest(8, &error),
          error);
}

// The pair's cache keys checkpoints by the GPU the model's own adapter names.
TEST_CASE("PairAdapterNamesItsRunnersDevice") {
  for (const std::optional<std::string> arch :
       {std::optional<std::string>{}, std::optional<std::string>{"gfx1150"}}) {
    Direct direct(std::make_shared<ToyRunner>(
        ToyOptions{.cache = true, .device_arch = arch}));
    gufo::cache::ResourceLedger ledger{gufo::cache::ResourceLimits{
        std::size_t{1} << 40, std::size_t{1} << 40, std::size_t{1} << 40,
        std::size_t{1} << 40}};
    const auto resources =
        direct.runner->CreateComponentCacheResources(ledger, 0);
    Require(resources->adapter->DeviceArch() == arch,
            "the pair adapter hides the runner's architecture");
  }
}

}  // namespace
