#include "src/runtime/sched/policy.hpp"

#include <cassert>
#include <cmath>
#include <stdexcept>
#include <variant>
#include <vector>

#include "src/runtime/sched/prefill_rate.hpp"

using namespace gufo::sched;

namespace {

// An unsplit profile one unit wide, like a runner whose pass is short.
constexpr TextSchedulingProfile kUnit{.pass_tokens = kPrefillUnitTokens};
const Policy kIncremental({.profile = kUnit, .incremental_prefill = true});

template<class Exception, class F>
bool Throws(F&& function) {
  try {
    function();
  } catch (const Exception&) {
    return true;
  }
  return false;
}

PrefillWork Prefill(const Work& work) {
  assert(std::holds_alternative<PrefillWork>(work));
  return std::get<PrefillWork>(work);
}

DecodeWork Decode(const Work& work) {
  assert(std::holds_alternative<DecodeWork>(work));
  return std::get<DecodeWork>(work);
}

void Preconditions() {
  assert(Throws<std::invalid_argument>([] {
    Policy({.profile = kUnit, .incremental_prefill = true, .unit_tokens = 0});
  }));
  assert(Throws<std::invalid_argument>([] { (void)kIncremental.Next({}); }));
}

void LonePromptKeepsFullPasses() {
  const std::vector<PrefillingRequest> prefilling{{.remaining_tokens = 9000}};
  const auto work = Prefill(kIncremental.Next({.prefilling = prefilling}));
  assert(!work.beside_decoders && !work.peer_waiting && !work.max_tokens);
}

void LikelyArrivalBoundsLonePasses() {
  // While an arrival is likely, a lone prompt keeps the profile's pass width,
  // so the arrival waits for one such pass (#470).
  const Policy policy({.profile = TextSchedulingProfile{.pass_tokens = 4096,
                                                        .max_layer_groups = 8},
                       .incremental_prefill = true});
  const std::vector<PrefillingRequest> prefilling{{.remaining_tokens = 12000}};
  auto work =
      Prefill(policy.Next({.prefilling = prefilling, .arrival_likely = true}));
  assert(!work.beside_decoders && !work.peer_waiting &&
         work.max_tokens == 4096u && work.layer_groups == 1);
  // Nobody can join, or nobody did recently: the runner's widest pass.
  work = Prefill(policy.Next({.prefilling = prefilling}));
  assert(!work.max_tokens);
  // A short prompt goes first; another one waiting bounds it to one unit.
  const std::vector<PrefillingRequest> short_peers{{.remaining_tokens = 12000},
                                                   {.remaining_tokens = 25},
                                                   {.remaining_tokens = 30}};
  work =
      Prefill(policy.Next({.prefilling = short_peers, .arrival_likely = true}));
  assert(work.request == 1 && work.peer_waiting &&
         work.max_tokens == kPrefillUnitTokens);
  // A runner that prefills whole prompts is not bounded.
  const Policy whole({.profile = TextSchedulingProfile{.pass_tokens = 4096}});
  work =
      Prefill(whole.Next({.prefilling = prefilling, .arrival_likely = true}));
  assert(!work.max_tokens);
}

void SharedPassesAreShorter() {
  // A runner that cannot split a pass gives decoders shorter passes, and only
  // them: a prompt with nobody to stall keeps the full width.
  TextSchedulingProfile profile{.pass_tokens = 16384,
                                .shared_pass_tokens = 4096};
  const std::vector<PrefillingRequest> prefilling{{.remaining_tokens = 40000}};
  const std::vector<DecodingRequest> waiting{{.due = false, .started = true}};
  const auto beside = [&](const TextSchedulingProfile& chosen) {
    const Policy policy({.profile = chosen, .incremental_prefill = true});
    return Prefill(
        policy.Next({.prefilling = prefilling, .decoding = waiting}));
  };
  auto work = beside(profile);
  assert(work.beside_decoders && work.max_tokens == 4096u &&
         work.layer_groups == 1);
  const Policy policy({.profile = profile, .incremental_prefill = true});
  work =
      Prefill(policy.Next({.prefilling = prefilling, .arrival_likely = true}));
  assert(!work.beside_decoders && work.max_tokens == 16384u);
  // Unset, or wider than a full pass: the full width.
  for (const std::size_t shared : {0, 20000}) {
    profile.shared_pass_tokens = shared;
    assert(beside(profile).max_tokens == 16384u);
  }
}

void WaitingPeersBoundPrefill() {
  // A short prompt goes before a long one, which does not bound its unit.
  const std::vector<PrefillingRequest> short_peer{{.remaining_tokens = 9000},
                                                  {.remaining_tokens = 512}};
  auto work = Prefill(kIncremental.Next({.prefilling = short_peer}));
  assert(work.request == 1 && !work.peer_waiting && !work.max_tokens);
  // A second short prompt waiting for it does.
  const std::vector<PrefillingRequest> short_peers{{.remaining_tokens = 9000},
                                                   {.remaining_tokens = 512},
                                                   {.remaining_tokens = 400}};
  work = Prefill(kIncremental.Next({.prefilling = short_peers}));
  assert(work.request == 2 && work.peer_waiting && work.max_tokens == 512u);

  // A long peer does not; the front request is not its own peer.
  const std::vector<PrefillingRequest> long_peer{{.remaining_tokens = 100},
                                                 {.remaining_tokens = 513}};
  work = Prefill(kIncremental.Next({.prefilling = long_peer}));
  assert(!work.peer_waiting && !work.max_tokens);

  // A pending capture is a waiting peer.
  work =
      Prefill(kIncremental.Next({.prefilling = long_peer, .capturing = true}));
  assert(work.peer_waiting && work.max_tokens == 512u);
}

void DecodersBoundPrefillUntilDue() {
  const std::vector<PrefillingRequest> prefilling{{.remaining_tokens = 9000}};
  std::vector<DecodingRequest> decoding{{.started = true}, {.started = true}};
  auto work = Prefill(
      kIncremental.Next({.prefilling = prefilling, .decoding = decoding}));
  assert(work.beside_decoders && !work.peer_waiting && work.max_tokens == 512u);

  // A due decoder runs before more prefill; only due ones are candidates.
  decoding[1].due = true;
  const auto decode = Decode(
      kIncremental.Next({.prefilling = prefilling, .decoding = decoding}));
  assert(decode.due_only && decode.candidates == 1);
}

void DecodersWithoutPrefill() {
  const std::vector<DecodingRequest> idle{{.started = true}, {.started = true}};
  auto decode = Decode(kIncremental.Next({.decoding = idle}));
  assert(!decode.due_only && decode.candidates == 2);

  const std::vector<DecodingRequest> due{
      {.due = true, .started = true}, {.started = true}, {.due = true}};
  decode = Decode(kIncremental.Next({.decoding = due}));
  assert(decode.due_only && decode.candidates == 2);
}

void FirstBatchAssembles() {
  // New requests forming a batch get one short chunk before due decoders,
  // but only before any of them has produced a token, right after a decode.
  const std::vector<PrefillingRequest> prefilling{{.remaining_tokens = 300}};
  std::vector<DecodingRequest> decoding{{.due = true}};
  const WorkQueues forming{
      .prefilling = prefilling, .decoding = decoding, .forming_batch = true};
  assert(Prefill(kIncremental.Next(forming)).beside_decoders);

  auto queues = forming;
  queues.after_decode = false;
  assert(std::holds_alternative<DecodeWork>(kIncremental.Next(queues)));

  queues = forming;
  queues.forming_batch = false;
  assert(std::holds_alternative<DecodeWork>(kIncremental.Next(queues)));

  const std::vector<PrefillingRequest> long_prompt{{.remaining_tokens = 513}};
  queues = forming;
  queues.prefilling = long_prompt;
  assert(std::holds_alternative<DecodeWork>(kIncremental.Next(queues)));

  decoding[0].started = true;
  assert(std::holds_alternative<DecodeWork>(kIncremental.Next(forming)));
}

void WholePromptRunners() {
  // A runner that cannot resume a prompt mid-way always gets all of it, in
  // one unsplit pass, whatever its profile.
  const Policy whole({.profile = TextSchedulingProfile{.pass_tokens = 4096,
                                                       .max_layer_groups = 8},
                      .unit_tokens = 64});
  const std::vector<PrefillingRequest> prefilling{{.remaining_tokens = 9000},
                                                  {.remaining_tokens = 1}};
  const std::vector<DecodingRequest> decoding{{.started = true}};
  const auto beside =
      Prefill(whole.Next({.prefilling = prefilling, .decoding = decoding}));
  assert(beside.request == 1 && beside.beside_decoders && !beside.max_tokens &&
         beside.layer_groups == 1);
  const auto work = Prefill(whole.Next({.prefilling = prefilling}));
  assert(work.request == 1 && !work.max_tokens);
}

void CustomUnit() {
  const Policy policy(
      {.profile = kUnit, .incremental_prefill = true, .unit_tokens = 2048});
  const std::vector<PrefillingRequest> prefilling{{.remaining_tokens = 9000},
                                                  {.remaining_tokens = 2048},
                                                  {.remaining_tokens = 2000}};
  const auto work = Prefill(policy.Next({.prefilling = prefilling}));
  assert(work.request == 2 && work.max_tokens == 2048u);
}

void PrefillRateTracksRecentWork() {
  PrefillRate rate;
  assert(!rate.Estimate(4096));
  rate.Observe(255, 100);
  rate.Observe(4096, 0.5);
  assert(!rate.Estimate(4096));
  rate.Observe(4096, 2000);
  assert(rate.Estimate(2048)->count() == 1000);
  for (int i = 0; i < 8; ++i)
    rate.Observe(1000, 100);
  assert(rate.Estimate(2048)->count() == 204.8);
}

void ShortPassesFollowTheirContext() {
  PrefillRate rate;
  assert(!rate.EstimateContext(76000));
  // Not samples: nothing consumed, no time, or enough tokens to cost time
  // of their own.
  rate.ObserveContext(0, 76000, 300);
  rate.ObserveContext(7, 76000, 0);
  rate.ObserveContext(17, 76000, 900);
  assert(!rate.EstimateContext(76000));

  // One depth gives no slope: the measurement holds there and deeper, and
  // shrinks with the depth below it.
  rate.ObserveContext(7, 76000, 350);
  assert(rate.EstimateContext(76000)->count() == 350);
  assert(rate.EstimateContext(200000)->count() == 350);
  assert(rate.EstimateContext(38000)->count() == 175);
  assert(rate.EstimateContext(0)->count() == 0);
  // Nor do passes closer than 4,096 tokens.
  rate.ObserveContext(16, 78000, 354);
  assert(rate.EstimateContext(200000)->count() == 354);

  // A shallow pass gives the line: 130 ms fixed, 220 ms per 76K of depth.
  PrefillRate line;
  line.ObserveContext(7, 0, 130);
  line.ObserveContext(7, 76000, 350);
  assert(line.EstimateContext(0)->count() == 130);
  assert(std::abs(line.EstimateContext(152000)->count() - 570) < 1e-6);
  // One stalled pass does not tilt it.
  line.ObserveContext(7, 38000, 240);
  line.ObserveContext(7, 114000, 460);
  line.ObserveContext(7, 60000, 5000);
  assert(std::abs(line.EstimateContext(152000)->count() - 570) < 1);
  // A falling line is no slope.
  PrefillRate falling;
  falling.ObserveContext(7, 0, 300);
  falling.ObserveContext(7, 76000, 100);
  assert(falling.EstimateContext(152000)->count() <= 300);
  // Only the 16 most recent passes count.
  for (int i = 0; i < 16; ++i)
    line.ObserveContext(7, 50000, 90);
  assert(line.EstimateContext(50000)->count() == 90);

  const Policy policy(
      {.profile = TextSchedulingProfile{.pass_tokens = 4096,
                                        .max_layer_groups = 4,
                                        .max_yield_decode_width = 2},
       .incremental_prefill = true});
  const std::vector<DecodingRequest> decoding{{.started = true}};
  const auto groups = [&](std::size_t remaining, std::size_t position,
                          const PrefillRate& measured) {
    const std::vector<PrefillingRequest> prefilling{
        {.remaining_tokens = remaining, .position = position}};
    return Prefill(policy.Next({.prefilling = prefilling, .decoding = decoding},
                               measured))
        .layer_groups;
  };
  PrefillRate deep;
  deep.ObserveContext(7, 0, 130);
  deep.ObserveContext(7, 76000, 350);
  // 350 ms of context: two groups, so decoders wait 175 ms, not 350.
  assert(groups(7, 76000, deep) == 2);
  // Within the wait it runs unsplit, as does every shallow pass.
  assert(groups(7, 40000, deep) == 1);
  assert(groups(512, 0, deep) == 1);
  // 251K deep: 857 ms, four groups, the profile's maximum past that.
  assert(groups(7, 251000, deep) == 4);
  assert(groups(7, 1000000, deep) == 4);
  // A unit of tokens still rides in one group, however slow: only the
  // context splits a short pass.
  deep.Observe(4096, 8192);
  assert(groups(512, 0, deep) == 1);
  assert(groups(512, 76000, deep) == 2);
  // Past a unit the token rule applies, as before.
  assert(groups(513, 76000, deep) == 2);
}

void ProfiledPassesSplitByLayers() {
  const Policy policy(
      {.profile = TextSchedulingProfile{.pass_tokens = 4096,
                                        .max_layer_groups = 8,
                                        .max_yield_decode_width = 2},
       .incremental_prefill = true});
  const std::vector<PrefillingRequest> prefilling{{.remaining_tokens = 9000}};
  const std::vector<DecodingRequest> decoding{{.started = true}};
  const WorkQueues queues{.prefilling = prefilling, .decoding = decoding};

  // Uncalibrated: the most groups.
  auto work = Prefill(policy.Next(queues));
  assert(work.beside_decoders && work.max_tokens == 4096u &&
         work.layer_groups == 8);

  // 2.1 s per pass: ceil(2100 / 250) = 9 groups, capped at 8.
  PrefillRate rate;
  rate.Observe(4096, 2100);
  assert(Prefill(policy.Next(queues, rate)).layer_groups == 8);
  // 0.6 s: three groups of at most 250 ms.
  PrefillRate fast;
  fast.Observe(4096, 600);
  assert(Prefill(policy.Next(queues, fast)).layer_groups == 3);
  // Shorter than one target wait: unsplit.
  PrefillRate tiny;
  tiny.Observe(4096, 100);
  assert(Prefill(policy.Next(queues, tiny)).layer_groups == 1);

  // A shorter remainder is a shorter pass, with fewer groups: 1,000 tokens
  // at 2.1 s per 4,096 take about 513 ms, three groups of 250 ms, but get
  // no more than one per 512-token unit: two.
  const std::vector<PrefillingRequest> tail{{.remaining_tokens = 1000}};
  const WorkQueues tail_queues{.prefilling = tail, .decoding = decoding};
  work = Prefill(policy.Next(tail_queues, rate));
  assert(work.max_tokens == 4096u && work.layer_groups == 2);
  // 1,600 tokens take about 820 ms: four groups, the unit count.
  const std::vector<PrefillingRequest> mid{{.remaining_tokens = 1600}};
  assert(Prefill(policy.Next({.prefilling = mid, .decoding = decoding}, rate))
             .layer_groups == 4);
  // A cached continuation's few tokens run unsplit.
  const std::vector<PrefillingRequest> continuation{{.remaining_tokens = 300}};
  assert(Prefill(policy.Next({.prefilling = continuation, .decoding = decoding},
                             rate))
             .layer_groups == 1);
  // Up to one 512-token unit, even a slow pass runs unsplit: 512 tokens at
  // 2 ms each would be five groups.
  PrefillRate slow;
  slow.Observe(4096, 8192);
  const std::vector<PrefillingRequest> budget{{.remaining_tokens = 512}};
  assert(
      Prefill(policy.Next({.prefilling = budget, .decoding = decoding}, slow))
          .layer_groups == 1);
  // Past it, a slow pass gets at most one group per unit: 513 tokens take
  // about 1 s, four target waits, but two units.
  const std::vector<PrefillingRequest> past_budget{{.remaining_tokens = 513}};
  assert(Prefill(policy.Next({.prefilling = past_budget, .decoding = decoding},
                             slow))
             .layer_groups == 2);
  // A slow full pass (8 s) reaches the profile's maximum.
  assert(Prefill(policy.Next(queues, slow)).layer_groups == 8);
  // Uncalibrated, the most groups scale with the remainder: ceil(8 * 1000 /
  // 4096) = 2, and a continuation still runs unsplit.
  assert(Prefill(policy.Next(tail_queues)).layer_groups == 2);
  assert(
      Prefill(policy.Next({.prefilling = continuation, .decoding = decoding}))
          .layer_groups == 1);

  // Without decoders the profile does not apply: passes run unsplit, and a
  // short peer goes first.
  work = Prefill(policy.Next({.prefilling = prefilling}, fast));
  assert(!work.max_tokens && work.layer_groups == 1);
  const std::vector<PrefillingRequest> short_peer{{.remaining_tokens = 9000},
                                                  {.remaining_tokens = 100}};
  work = Prefill(policy.Next({.prefilling = short_peer}, fast));
  assert(work.request == 1 && !work.max_tokens && work.layer_groups == 1);
}

void NestedPrefillGroups() {
  const TextSchedulingProfile profile{
      .pass_tokens = 4096, .max_layer_groups = 8, .nested_prefill_groups = 48};
  const Policy policy({.profile = profile, .incremental_prefill = true});
  PrefillRate rate;
  rate.Observe(4096, 2100);
  // Whole passes, alone or beside decoders: arrivals may run between any two
  // of their groups. A prompt alone has no decoders yet, but an arrival that
  // ran inside the pass then is one.
  const std::vector<PrefillingRequest> prefilling{{.remaining_tokens = 9000}};
  const std::vector<DecodingRequest> decoding{{.started = true}};
  auto work = Prefill(
      policy.Next({.prefilling = prefilling, .decoding = decoding}, rate));
  assert(work.arrival_groups == 48 && work.layer_groups == 8);
  work = Prefill(policy.Next({.prefilling = prefilling}, rate));
  assert(!work.max_tokens && work.arrival_groups == 48 &&
         work.layer_groups == 8);
  // Over within a unit, whether the prompt or its bound is that short: an
  // arrival waits for the pass.
  const std::vector<PrefillingRequest> rest{
      {.remaining_tokens = kPrefillUnitTokens}};
  assert(Prefill(policy.Next({.prefilling = rest}, rate)).arrival_groups == 1);
  assert(
      Prefill(policy.Next({.prefilling = prefilling, .capturing = true}, rate))
          .arrival_groups == 1);
  // A runner whose sessions share scratch, or that prefills whole prompts.
  auto shared = profile;
  shared.nested_prefill_groups = 0;
  work = Prefill(Policy({.profile = shared, .incremental_prefill = true})
                     .Next({.prefilling = prefilling}, rate));
  assert(work.arrival_groups == 1 && work.layer_groups == 1);
  assert(Prefill(Policy({.profile = profile}).Next({.prefilling = prefilling}))
             .arrival_groups == 1);
}

void ShortestRemainingGoesFirst() {
  const Policy policy({.profile = TextSchedulingProfile{.pass_tokens = 4096,
                                                        .max_layer_groups = 8},
                       .incremental_prefill = true});
  const std::vector<DecodingRequest> decoding{{.started = true}};
  PrefillRate rate;
  rate.Observe(4096, 2100);
  // The shortest remaining prompt goes, beside decoders with groups sized
  // for its own 800 tokens (about 410 ms, two), and without them.
  const std::vector<PrefillingRequest> burst{
      {.remaining_tokens = 12000, .arrival = 1},
      {.remaining_tokens = 3000, .arrival = 2},
      {.remaining_tokens = 800, .arrival = 3}};
  auto work =
      Prefill(policy.Next({.prefilling = burst, .decoding = decoding}, rate));
  assert(work.request == 2 && work.beside_decoders &&
         work.max_tokens == 4096u && work.layer_groups == 2);
  assert(Prefill(policy.Next({.prefilling = burst}, rate)).request == 2);
  assert(policy.NextPrefill(burst) == 2);
  // Longer than a pass, too: equal prompts go in arrival order, whatever
  // their queue order, so the first finishes first.
  const std::vector<PrefillingRequest> equal{
      {.remaining_tokens = 9000, .arrival = 5},
      {.remaining_tokens = 9000, .arrival = 4},
      {.remaining_tokens = 9001, .arrival = 3}};
  assert(policy.NextPrefill(equal) == 1);
  assert(Prefill(policy.Next({.prefilling = equal, .decoding = decoding}, rate))
             .request == 1);
}

void WaitingPromptsAge() {
  const Policy policy({.profile = TextSchedulingProfile{.pass_tokens = 4096,
                                                        .max_layer_groups = 8},
                       .incremental_prefill = true});
  // A long prompt goes before a shorter one once others prefilled twice its
  // remaining tokens while it waited.
  std::vector<PrefillingRequest> queue{
      {.remaining_tokens = 9000, .waited_tokens = 17999, .arrival = 1},
      {.remaining_tokens = 3000, .arrival = 2}};
  assert(policy.NextPrefill(queue) == 1);
  queue[0].waited_tokens = 18000;
  assert(policy.NextPrefill(queue) == 0);
  // Aged, it keeps its turn as it progresses and runs whole passes.
  queue[0].remaining_tokens = 4904;
  auto work = Prefill(policy.Next({.prefilling = queue}));
  assert(work.request == 0 && !work.peer_waiting && !work.max_tokens);
  // A prompt one unit finishes still goes first, and two aged prompts go in
  // arrival order, not by length.
  queue.push_back({.remaining_tokens = 300, .arrival = 3});
  assert(policy.NextPrefill(queue) == 2);
  queue.pop_back();
  queue.push_back(
      {.remaining_tokens = 600, .waited_tokens = 1200, .arrival = 0});
  assert(policy.NextPrefill(queue) == 2);
}

void RoundsBetweenGroups() {
  const Policy batched(
      {.profile = TextSchedulingProfile{.pass_tokens = 4096,
                                        .max_layer_groups = 4,
                                        .max_yield_decode_width = 2},
       .incremental_prefill = true});
  assert(!batched.BetweenGroups({}));
  const std::vector<DecodingRequest> three(3);
  const auto round = batched.BetweenGroups(three);
  assert(round && round->candidates == 2 && !round->due_only);
  assert(kIncremental.BetweenGroups(three)->candidates == 1);
  const std::vector<DecodingRequest> one(1);
  assert(batched.BetweenGroups(one)->candidates == 1);
}

void InvalidProfiles() {
  // Every runner declares a profile; the default one is empty.
  assert(Throws<std::invalid_argument>(
      [] { Policy({.incremental_prefill = true}); }));
  const TextSchedulingProfile valid{.pass_tokens = 4096, .max_layer_groups = 4};
  // One that cannot resume a prompt mid-way may declare any valid profile.
  Policy({.profile = valid});
  auto zero_pass = valid;
  zero_pass.pass_tokens = 0;
  auto zero_groups = valid;
  zero_groups.max_layer_groups = 0;
  auto zero_width = valid;
  zero_width.max_yield_decode_width = 0;
  for (const auto& profile : {zero_pass, zero_groups, zero_width})
    assert(Throws<std::invalid_argument>(
        [&] { Policy({.profile = profile, .incremental_prefill = true}); }));
}

}  // namespace

int main() {
  Preconditions();
  LonePromptKeepsFullPasses();
  LikelyArrivalBoundsLonePasses();
  SharedPassesAreShorter();
  WaitingPeersBoundPrefill();
  DecodersBoundPrefillUntilDue();
  DecodersWithoutPrefill();
  FirstBatchAssembles();
  WholePromptRunners();
  CustomUnit();
  PrefillRateTracksRecentWork();
  ShortPassesFollowTheirContext();
  ProfiledPassesSplitByLayers();
  NestedPrefillGroups();
  ShortestRemainingGoesFirst();
  WaitingPromptsAge();
  RoundsBetweenGroups();
  InvalidProfiles();
}
