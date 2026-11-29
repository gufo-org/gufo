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

void FreeSessionBoundsLonePasses() {
  // While another session could admit an arrival, a lone prompt keeps the
  // profile's pass width, so the arrival waits for one such pass (#470).
  const Policy policy({.profile = TextSchedulingProfile{.pass_tokens = 4096,
                                                        .max_layer_groups = 8},
                       .incremental_prefill = true});
  const std::vector<PrefillingRequest> prefilling{{.remaining_tokens = 12000}};
  auto work =
      Prefill(policy.Next({.prefilling = prefilling, .admission_open = true}));
  assert(!work.beside_decoders && !work.peer_waiting &&
         work.max_tokens == 4096u && work.layer_groups == 1);
  // Every session taken: nobody can join, so the runner's widest pass.
  work = Prefill(policy.Next({.prefilling = prefilling}));
  assert(!work.max_tokens);
  // A waiting short peer still bounds it to one unit.
  const std::vector<PrefillingRequest> short_peer{{.remaining_tokens = 12000},
                                                  {.remaining_tokens = 25}};
  work =
      Prefill(policy.Next({.prefilling = short_peer, .admission_open = true}));
  assert(work.peer_waiting && work.max_tokens == kPrefillUnitTokens);
  // A runner that prefills whole prompts is not bounded.
  const Policy whole({.profile = TextSchedulingProfile{.pass_tokens = 4096}});
  work =
      Prefill(whole.Next({.prefilling = prefilling, .admission_open = true}));
  assert(!work.max_tokens);
}

void WaitingPeersBoundPrefill() {
  // A short prompt behind a long one bounds the long one's unit.
  const std::vector<PrefillingRequest> short_peer{{.remaining_tokens = 9000},
                                                  {.remaining_tokens = 512}};
  auto work = Prefill(kIncremental.Next({.prefilling = short_peer}));
  assert(work.peer_waiting && work.max_tokens == 512u);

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
  assert(beside.beside_decoders && !beside.max_tokens &&
         beside.layer_groups == 1);
  const auto work = Prefill(whole.Next({.prefilling = prefilling}));
  assert(work.peer_waiting && !work.max_tokens);
}

void CustomUnit() {
  const Policy policy(
      {.profile = kUnit, .incremental_prefill = true, .unit_tokens = 2048});
  const std::vector<PrefillingRequest> prefilling{{.remaining_tokens = 9000},
                                                  {.remaining_tokens = 2048}};
  assert(Prefill(policy.Next({.prefilling = prefilling})).max_tokens == 2048u);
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
  assert(!rate.EstimateContext(76000, 7));
  // Not samples: nothing consumed, no time, or enough tokens to cost time
  // of their own.
  rate.ObserveContext(0, 76000, 300);
  rate.ObserveContext(7, 76000, 0);
  rate.ObserveContext(17, 76000, 900);
  assert(!rate.EstimateContext(76000, 7));

  // One depth gives no slope: the measurement holds there and deeper, and
  // shrinks with the depth below it.
  rate.ObserveContext(7, 76000, 350);
  assert(rate.EstimateContext(76000, 7)->count() == 350);
  assert(rate.EstimateContext(200000, 7)->count() == 350);
  assert(rate.EstimateContext(38000, 7)->count() == 175);
  assert(rate.EstimateContext(0, 7)->count() == 0);
  // Nor do passes closer than 4,096 tokens.
  rate.ObserveContext(16, 78000, 354);
  assert(rate.EstimateContext(200000, 7)->count() == 354);

  // A shallow pass gives the line: 130 ms fixed, 220 ms per 76K of depth.
  PrefillRate line;
  line.ObserveContext(7, 0, 130);
  line.ObserveContext(7, 76000, 350);
  assert(line.EstimateContext(0, 7)->count() == 130);
  assert(std::abs(line.EstimateContext(152000, 7)->count() - 570) < 1e-6);
  // One stalled pass does not tilt it.
  line.ObserveContext(7, 38000, 240);
  line.ObserveContext(7, 114000, 460);
  line.ObserveContext(7, 60000, 5000);
  assert(std::abs(line.EstimateContext(152000, 7)->count() - 570) < 1);
  // A falling line is no slope.
  PrefillRate falling;
  falling.ObserveContext(7, 0, 300);
  falling.ObserveContext(7, 76000, 100);
  assert(falling.EstimateContext(152000, 7)->count() <= 300);
  // Only the 16 most recent passes count.
  for (int i = 0; i < 16; ++i)
    line.ObserveContext(7, 50000, 90);
  assert(line.EstimateContext(50000, 7)->count() == 90);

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

  const auto startup = [](std::size_t tokens, std::size_t slow_tokens) {
    PrefillRate rate;
    rate.ObserveContext(tokens, 0, 120);
    rate.ObserveContext(tokens, 16000, 166.4);
    rate.ObserveContext(slow_tokens, 48000, 570.24);
    rate.ObserveContext(tokens, 32000, 212.8);
    return rate;
  };
  // Only observations of the requested width can justify discounting a
  // stall. A differently sized pass keeps the ordinary split.
  const auto five_tokens = startup(5, 5);
  assert(groups(5, 24000, five_tokens) == 1);
  assert(groups(16, 24000, five_tokens) == 2);
  const auto sixteen_tokens = startup(16, 16);
  assert(groups(16, 24000, sixteen_tokens) == 1);
  // At 32K the 212.8 ms fit needs its full 25% timing allowance.
  assert(groups(16, 32000, sixteen_tokens) == 2);
  assert(groups(5, 24000, sixteen_tokens) == 2);
  assert(groups(128, 24000, sixteen_tokens) == 2);
  const auto mixed_widths = startup(5, 16);
  assert(groups(5, 24000, mixed_widths) == 2);
}

void FourContextSamplesCanResistOneClearStall() {
  const auto estimate = [](const PrefillRate& rate) {
    return rate.EstimateContext(20000, 7)->count();
  };
  const auto near = [](double measured, double expected) {
    return std::abs(measured - expected) < 1e-6;
  };
  for (std::size_t stalled = 0; stalled < 3; ++stalled) {
    PrefillRate startup;
    for (std::size_t i = 0; i < 4; ++i)
      startup.ObserveContext(7, i * 10000, i == stalled ? 5000 : 100 + 20 * i);
    const std::size_t ordinary = stalled == 1 ? 2 : 1;
    assert(near(startup.EstimateContext(ordinary * 10000, 7)->count(),
                100 + 20 * ordinary));
  }

  // The newest slow measurement keeps the ordinary fit even at 24K.
  PrefillRate latest;
  latest.ObserveContext(7, 0, 120);
  latest.ObserveContext(7, 16000, 166.4);
  latest.ObserveContext(7, 32000, 212.8);
  latest.ObserveContext(7, 48000, 570.24);
  assert(near(latest.EstimateContext(24000, 7)->count(), 345.12));

  // A later ordinary pass supports interpolation at 24K. At 55K it could
  // be a shallower conversation unrelated to the slow sample at 48K.
  PrefillRate recovered;
  recovered.ObserveContext(7, 0, 120);
  recovered.ObserveContext(7, 16000, 166.4);
  recovered.ObserveContext(7, 48000, 570.24);
  recovered.ObserveContext(7, 32000, 212.8);
  assert(near(recovered.EstimateContext(24000, 7)->count(), 237));
  assert(near(recovered.EstimateContext(55000, 7)->count(), 635.9));

  // Keep the usual fit across a slow sample. In the other interval, the
  // padded estimate is higher and must leave the usual estimate in use.
  PrefillRate interior;
  interior.ObserveContext(7, 0, 90);
  interior.ObserveContext(7, 16000, 500);
  interior.ObserveContext(7, 48000, 186);
  interior.ObserveContext(7, 32000, 164);
  assert(near(interior.EstimateContext(17000, 7)->count(), 134));
  assert(near(interior.EstimateContext(40000, 7)->count(), 180));

  // A normal amount of scatter is not evidence of a stall.
  PrefillRate noisy;
  noisy.ObserveContext(7, 0, 105);
  noisy.ObserveContext(7, 10000, 111);
  noisy.ObserveContext(7, 20000, 154);
  noisy.ObserveContext(7, 30000, 153);
  assert(near(estimate(noisy), 147));

  // One depth pair is too close. Keep the median of the eligible pairs.
  PrefillRate clustered;
  clustered.ObserveContext(7, 0, 100);
  clustered.ObserveContext(7, 1000, 102);
  clustered.ObserveContext(7, 10000, 5000);
  clustered.ObserveContext(7, 20000, 140);
  assert(near(estimate(clustered), 140));

  // Five samples with two stalls also keep the ordinary fit.
  PrefillRate five;
  five.ObserveContext(7, 0, 100);
  five.ObserveContext(7, 10000, 120);
  five.ObserveContext(7, 20000, 5140);
  five.ObserveContext(7, 30000, 5160);
  five.ObserveContext(7, 40000, 180);
  assert(near(estimate(five), 140));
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

  // Alone, or beside a waiting short peer, the profile does not apply: a
  // short peer bounds the long prompt to one unit.
  work = Prefill(policy.Next({.prefilling = prefilling}, fast));
  assert(!work.max_tokens && work.layer_groups == 1);
  const std::vector<PrefillingRequest> short_peer{{.remaining_tokens = 9000},
                                                  {.remaining_tokens = 100}};
  work = Prefill(policy.Next({.prefilling = short_peer}, fast));
  assert(work.max_tokens == 512u && work.layer_groups == 1);
}

void OnePassPeersGoFirst() {
  const Policy policy({.profile = TextSchedulingProfile{.pass_tokens = 4096,
                                                        .max_layer_groups = 8},
                       .incremental_prefill = true});
  const std::vector<DecodingRequest> decoding{{.started = true}};
  PrefillRate rate;
  rate.Observe(4096, 2100);
  // A 12K prompt ahead of two that one pass finishes: the first of those
  // goes, with groups sized for its own 800 tokens (about 410 ms, two).
  const std::vector<PrefillingRequest> burst{{.remaining_tokens = 12000},
                                             {.remaining_tokens = 800},
                                             {.remaining_tokens = 3000}};
  auto work =
      Prefill(policy.Next({.prefilling = burst, .decoding = decoding}, rate));
  assert(work.request == 1 && work.beside_decoders &&
         work.max_tokens == 4096u && work.layer_groups == 2);
  // Exactly one pass still fits; only longer peers keep queue order.
  const std::vector<PrefillingRequest> full{{.remaining_tokens = 9000},
                                            {.remaining_tokens = 4097},
                                            {.remaining_tokens = 4096}};
  assert(Prefill(policy.Next({.prefilling = full, .decoding = decoding}, rate))
             .request == 2);
  const std::vector<PrefillingRequest> longer{{.remaining_tokens = 9000},
                                              {.remaining_tokens = 5000}};
  assert(
      Prefill(policy.Next({.prefilling = longer, .decoding = decoding}, rate))
          .request == 0);
  // Without decoders, or when no peer fits one pass, the front runs.
  assert(Prefill(policy.Next({.prefilling = burst}, rate)).request == 0);
  assert(Prefill(kIncremental.Next({.prefilling = burst, .decoding = decoding}))
             .request == 0);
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
  FreeSessionBoundsLonePasses();
  WaitingPeersBoundPrefill();
  DecodersBoundPrefillUntilDue();
  DecodersWithoutPrefill();
  FirstBatchAssembles();
  WholePromptRunners();
  CustomUnit();
  PrefillRateTracksRecentWork();
  ShortPassesFollowTheirContext();
  FourContextSamplesCanResistOneClearStall();
  ProfiledPassesSplitByLayers();
  OnePassPeersGoFirst();
  RoundsBetweenGroups();
  InvalidProfiles();
}
