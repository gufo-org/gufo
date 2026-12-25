use std::time::{Duration, Instant};

use crate::abi::{GufoSchedulerProfile, GufoSchedulerPublication};
use crate::policy::{DecodeWork, Decoder, Policy, PrefillWork, Prompt, Work, WorkQueues};
use crate::prefill_rate::{MAXIMUM_WAIT_MS, PrefillRate};
use crate::request::PublicationWait;

/// `sched::kPrefillUnitTokens`.
const UNIT: usize = 512;

const FORMED: Decoder = Decoder { due: false, started: true };
const DUE: Decoder = Decoder { due: true, started: true };

/// A profile that splits `pass_tokens` into up to `max_layer_groups`.
fn profile(pass_tokens: usize, max_layer_groups: usize) -> GufoSchedulerProfile {
    GufoSchedulerProfile {
        unit_tokens: UNIT,
        pass_tokens,
        max_layer_groups,
        max_yield_decode_width: 1,
        shared_pass_tokens: 0,
    }
}

fn policy(profile: GufoSchedulerProfile) -> Policy {
    Policy::new(profile, true).unwrap()
}

/// An unsplit profile one unit wide, like a runner whose pass is short.
fn one_unit() -> Policy {
    policy(profile(UNIT, 1))
}

fn prompt(remaining_tokens: usize) -> Prompt {
    Prompt { remaining_tokens, ..Prompt::default() }
}

fn prompts<const N: usize>(remaining: [usize; N]) -> [Prompt; N] {
    remaining.map(prompt)
}

fn queues<'a>(prefilling: &'a [Prompt], decoding: &'a [Decoder]) -> WorkQueues<'a> {
    WorkQueues {
        prefilling,
        decoding,
        capturing: false,
        forming_batch: false,
        after_decode: true,
        admission_open: false,
    }
}

fn next(policy: &Policy, queues: &WorkQueues) -> Work {
    policy.next(queues, &PrefillRate::default()).unwrap()
}

fn prefill(work: Work) -> PrefillWork {
    let Work::Prefill(work) = work else { panic!("{work:?}") };
    work
}

/// A pass nobody waits for.
fn alone(request: usize, max_tokens: Option<usize>) -> Work {
    Work::Prefill(PrefillWork {
        request,
        beside_decoders: false,
        peer_waiting: false,
        max_tokens,
        layer_groups: 1,
    })
}

/// A pass that a short prompt or a capture waits for.
fn before_peer(request: usize, max_tokens: usize) -> Work {
    Work::Prefill(PrefillWork {
        request,
        beside_decoders: false,
        peer_waiting: true,
        max_tokens: Some(max_tokens),
        layer_groups: 1,
    })
}

fn beside(request: usize, max_tokens: Option<usize>, layer_groups: usize) -> Work {
    Work::Prefill(PrefillWork {
        request,
        beside_decoders: true,
        peer_waiting: false,
        max_tokens,
        layer_groups,
    })
}

fn decode(candidates: usize, due_only: bool) -> Work {
    Work::Decode(DecodeWork { candidates, due_only })
}

fn rate_of(tokens: usize, milliseconds: f64) -> PrefillRate {
    let mut rate = PrefillRate::default();
    rate.observe(tokens, milliseconds);
    rate
}

#[test]
fn no_resident_request_is_no_work() {
    assert_eq!(one_unit().next(&queues(&[], &[]), &PrefillRate::default()), None);
    assert_eq!(one_unit().next_prefill(&[]), None);
}

#[test]
fn an_incomplete_profile_is_refused() {
    let valid = profile(4096, 4);
    for incremental in [true, false] {
        assert!(Policy::new(valid, incremental).is_some());
        for incomplete in [
            GufoSchedulerProfile { unit_tokens: 0, ..valid },
            GufoSchedulerProfile { pass_tokens: 0, ..valid },
            GufoSchedulerProfile { max_layer_groups: 0, ..valid },
            GufoSchedulerProfile { max_yield_decode_width: 0, ..valid },
        ] {
            assert!(Policy::new(incomplete, incremental).is_none());
        }
    }
}

#[test]
fn a_free_session_bounds_the_passes_of_a_lone_prompt() {
    let split = policy(profile(4096, 8));
    let long = prompts([12000]);
    // While another session could admit an arrival, a lone prompt keeps the
    // profile's pass width, so the arrival waits for one such pass (#470).
    let open = WorkQueues { admission_open: true, ..queues(&long, &[]) };
    assert_eq!(next(&split, &open), alone(0, Some(4096)));
    // Every session taken: nobody can join, so the runner's widest pass.
    assert_eq!(next(&split, &queues(&long, &[])), alone(0, None));
    // A short prompt goes first; another one waiting bounds it to one unit.
    let short_peers = prompts([12000, 25, 30]);
    let peers = WorkQueues { admission_open: true, ..queues(&short_peers, &[]) };
    assert_eq!(next(&split, &peers), before_peer(1, UNIT));
    // A runner that prefills whole prompts is not bounded.
    let whole = Policy::new(profile(4096, 1), false).unwrap();
    assert_eq!(next(&whole, &open), alone(0, None));
}

#[test]
fn a_runner_that_cannot_split_a_pass_runs_shorter_ones_beside_decoders() {
    let long = prompts([40000]);
    let shared = |shared_pass_tokens| {
        policy(GufoSchedulerProfile { shared_pass_tokens, ..profile(16384, 1) })
    };
    let beside_decoders = queues(&long, &[FORMED]);
    assert_eq!(next(&shared(4096), &beside_decoders), beside(0, Some(4096), 1));
    // A prompt with nobody to stall keeps the full width.
    let open = WorkQueues { admission_open: true, ..queues(&long, &[]) };
    assert_eq!(next(&shared(4096), &open), alone(0, Some(16384)));
    // Unset, or wider than a full pass: the full width.
    for tokens in [0, 20000] {
        assert_eq!(next(&shared(tokens), &beside_decoders), beside(0, Some(16384), 1));
    }
}

#[test]
fn waiting_peers_bound_a_prompt() {
    let policy = one_unit();
    // A short prompt goes before a long one, which does not bound its unit.
    assert_eq!(next(&policy, &queues(&prompts([9000, 512]), &[])), alone(1, None));
    // A second short prompt waiting for it does.
    assert_eq!(next(&policy, &queues(&prompts([9000, 512, 400]), &[])), before_peer(2, UNIT));
    // A long peer does not; the chosen prompt is not its own peer.
    let long_peer = prompts([100, 513]);
    assert_eq!(next(&policy, &queues(&long_peer, &[])), alone(0, None));
    // A pending capture is a waiting peer.
    let capturing = WorkQueues { capturing: true, ..queues(&long_peer, &[]) };
    assert_eq!(next(&policy, &capturing), before_peer(0, UNIT));
}

#[test]
fn due_decoders_run_before_more_prefill() {
    let policy = one_unit();
    let long = prompts([9000]);
    assert_eq!(next(&policy, &queues(&long, &[FORMED, FORMED])), beside(0, Some(UNIT), 1));
    assert_eq!(next(&policy, &queues(&long, &[FORMED, DUE])), decode(1, true));
    // Without a prompt, only due ones are candidates when there are any.
    assert_eq!(next(&policy, &queues(&[], &[FORMED, FORMED])), decode(2, false));
    assert_eq!(next(&policy, &queues(&[], &[DUE, FORMED, DUE])), decode(2, true));
}

#[test]
fn a_first_batch_gets_one_short_chunk_before_due_decoders() {
    let policy = one_unit();
    let short = prompts([300]);
    let new = [Decoder { due: true, started: false }];
    let forming = WorkQueues { forming_batch: true, ..queues(&short, &new) };
    assert_eq!(next(&policy, &forming), beside(0, Some(UNIT), 1));
    // Not after another prefill, without a batch, for a long prompt, or once
    // a decoder has produced a token.
    let long = prompts([513]);
    for other in [
        WorkQueues { after_decode: false, ..forming },
        WorkQueues { forming_batch: false, ..forming },
        WorkQueues { prefilling: &long, ..forming },
        WorkQueues { decoding: &[DUE], ..forming },
    ] {
        assert_eq!(next(&policy, &other), decode(1, true));
    }
}

#[test]
fn a_runner_that_cannot_resume_a_prompt_gets_all_of_it() {
    let profile = GufoSchedulerProfile { unit_tokens: 64, ..profile(4096, 8) };
    let whole = Policy::new(profile, false).unwrap();
    let waiting = prompts([9000, 1]);
    assert_eq!(next(&whole, &queues(&waiting, &[FORMED])), beside(1, None, 1));
    assert_eq!(next(&whole, &queues(&prompts([9000]), &[FORMED])), beside(0, None, 1));
    assert_eq!(next(&whole, &queues(&waiting, &[])), alone(1, None));
    // Not even a peer that waits bounds it.
    let peers = prompts([9000, 1, 2]);
    assert_eq!(prefill(next(&whole, &queues(&peers, &[]))).max_tokens, None);
}

#[test]
fn the_unit_is_the_profiles() {
    let policy = policy(GufoSchedulerProfile { unit_tokens: 2048, ..profile(UNIT, 1) });
    let waiting = prompts([9000, 2048, 2000]);
    assert_eq!(next(&policy, &queues(&waiting, &[])), before_peer(2, 2048));
}

#[test]
fn the_prefill_rate_follows_recent_work() {
    let mut rate = PrefillRate::default();
    assert_eq!(rate.estimate(4096), None);
    // Tiny passes and useless times are not samples.
    rate.observe(255, 100.0);
    for milliseconds in [0.5, 0.0, -1.0, f64::INFINITY, f64::NAN] {
        rate.observe(4096, milliseconds);
    }
    assert_eq!(rate.estimate(4096), None);
    rate.observe(4096, 2000.0);
    assert_eq!(rate.estimate(2048), Some(1000.0));
    for _ in 0..8 {
        rate.observe(1000, 100.0);
    }
    assert_eq!(rate.estimate(2048), Some(204.8));
}

#[test]
fn the_prefill_rate_averages_its_samples() {
    let mut rate = rate_of(512, 100.0);
    rate.observe(512, 300.0);
    assert_eq!(rate.estimate(512), Some(200.0));
}

#[test]
fn a_context_never_gets_cheaper_with_its_depth_nor_costs_less_than_nothing() {
    let of = |samples: [(usize, f64); 2]| {
        let mut rate = PrefillRate::default();
        for (depth, milliseconds) in samples {
            rate.observe_context(7, depth, milliseconds);
        }
        rate
    };
    // The deeper pass was the faster one: no slope, not a falling one.
    let falling = of([(10_000, 200.0), (20_000, 100.0)]);
    assert_eq!(falling.estimate_context(30_000), Some(200.0));
    // The line through these crosses zero at depth 9,000: its fixed part is
    // zero, not negative.
    let steep = of([(10_000, 10.0), (20_000, 110.0)]);
    assert_eq!(steep.estimate_context(20_000), Some(200.0));
}

#[test]
fn a_wait_for_a_disk_job_costs_at_most_its_gain() {
    assert_eq!(PrefillRate::default().wait_limit(55000), None);
    let mut rate = rate_of(55022, 32643.778743);
    // The gain of a reproduced prefix costs about 32.64 s, not 120 s.
    let limit = rate.wait_limit(55017).unwrap();
    assert!((32640.0..32644.0).contains(&limit), "{limit}");
    assert_eq!(rate.wait_limit(0), Some(0.0));
    assert_eq!(rate.wait_limit(10_000_000), Some(MAXIMUM_WAIT_MS));
    // Recent fast prefill replaces slow startup work.
    for _ in 0..16 {
        rate.observe(4096, 100.0);
    }
    assert_eq!(rate.wait_limit(8192), Some(200.0));
}

#[test]
fn a_wait_for_a_disk_job_only_gets_shorter() {
    let pending = |pending_tokens, available_tokens| GufoSchedulerPublication {
        pending_tokens,
        available_tokens,
        worthwhile: true,
        ..GufoSchedulerPublication::default()
    };
    let started = |ms_ago| Some(Instant::now() - Duration::from_millis(ms_ago));
    let mut wait = PublicationWait::default();
    assert!(!wait.begin(pending(5000, 0), &PrefillRate::default()));
    assert!(!wait.waiting && wait.start.is_none());
    assert_eq!(wait.publication.pending_tokens, 5000);

    // 1 ms a token. Only what the job adds to the usable cache counts.
    let rate = rate_of(1000, 1000.0);
    assert!(wait.begin(pending(50_000, 10_000), &rate));
    assert!(wait.waiting && wait.start.is_some() && !wait.exhausted);
    assert_eq!(wait.limit_ms, 40_000.0);
    assert_eq!(wait.publication.pending_tokens, 50_000);
    // More usable cache shortens it, a slower rate does not extend it.
    assert_eq!(wait.update(pending(50_000, 20_000), &rate), None);
    assert_eq!(wait.limit_ms, 30_000.0);
    assert_eq!(wait.update(pending(50_000, 20_000), &rate_of(1000, 2000.0)), None);
    assert_eq!(wait.limit_ms, 30_000.0);
    // It ends at the limit, or when the job is not worth it any more.
    wait.start = started(31_000);
    assert_eq!(wait.update(pending(50_000, 0), &rate), Some("cost_bound"));
    assert!(wait.exhausted);
    let useless = GufoSchedulerPublication { worthwhile: false, ..pending(50_000, 0) };
    assert_eq!(wait.update(useless, &rate), Some("available"));
    assert_eq!(wait.update(pending(50_000, 0), &PrefillRate::default()), Some("no_estimate"));

    // The longest wait allowed is its own reason.
    let mut longest = PublicationWait::default();
    assert!(longest.begin(pending(500_000, 0), &rate));
    longest.start = started(119_000);
    assert_eq!(longest.update(pending(500_000, 0), &rate), None);
    longest.start = started(121_000);
    assert_eq!(longest.update(pending(500_000, 0), &rate), Some("cap"));
}

#[test]
fn a_short_pass_costs_what_its_context_does() {
    let mut rate = PrefillRate::default();
    // Not samples: nothing consumed, no time, or enough tokens to cost time
    // of their own.
    rate.observe_context(0, 76000, 300.0);
    rate.observe_context(7, 76000, 0.0);
    rate.observe_context(17, 76000, 900.0);
    assert_eq!(rate.estimate_context(76000), None);

    // One depth gives no slope: the measurement holds there and deeper, and
    // shrinks with the depth below it.
    rate.observe_context(7, 76000, 350.0);
    for (depth, expected) in [(76000, 350.0), (200_000, 350.0), (38000, 175.0), (0, 0.0)] {
        assert_eq!(rate.estimate_context(depth), Some(expected));
    }
    // Nor do passes closer than 4,096 tokens.
    rate.observe_context(16, 78000, 354.0);
    assert_eq!(rate.estimate_context(200_000), Some(354.0));

    // Exactly 4,096 tokens apart are enough.
    let mut near = PrefillRate::default();
    near.observe_context(7, 0, 100.0);
    near.observe_context(7, 4096, 200.0);
    assert_eq!(near.estimate_context(8192), Some(300.0));

    // A shallow pass gives the line: 130 ms fixed, 220 ms per 76K of depth.
    let mut line = PrefillRate::default();
    line.observe_context(7, 0, 130.0);
    line.observe_context(7, 76000, 350.0);
    assert_eq!(line.estimate_context(0), Some(130.0));
    let deep = |line: &PrefillRate| line.estimate_context(152_000).unwrap();
    assert!((deep(&line) - 570.0).abs() < 1e-6);
    // One stalled pass does not tilt it.
    line.observe_context(7, 38000, 240.0);
    line.observe_context(7, 114_000, 460.0);
    line.observe_context(7, 60000, 5000.0);
    assert!((deep(&line) - 570.0).abs() < 1.0);
    // A falling line is no slope.
    let mut falling = PrefillRate::default();
    falling.observe_context(7, 0, 300.0);
    falling.observe_context(7, 76000, 100.0);
    assert!(deep(&falling) <= 300.0);
    // Only the 16 most recent passes count.
    for _ in 0..16 {
        line.observe_context(7, 50000, 90.0);
    }
    assert_eq!(line.estimate_context(50000), Some(90.0));
    // And all of them: nine of 90 ms outweigh the seven after them.
    for _ in 0..7 {
        line.observe_context(7, 50000, 200.0);
    }
    assert_eq!(line.estimate_context(50000), Some(90.0));
}

/// The layer groups of a pass beside one decoder.
fn groups(policy: &Policy, prompt: Prompt, rate: &PrefillRate) -> usize {
    prefill(policy.next(&queues(&[prompt], &[FORMED]), rate).unwrap()).layer_groups
}

#[test]
fn only_its_context_splits_a_short_pass() {
    let policy = policy(profile(4096, 4));
    let at = |remaining_tokens, position| Prompt { position, ..prompt(remaining_tokens) };
    let mut deep = PrefillRate::default();
    deep.observe_context(7, 0, 130.0);
    deep.observe_context(7, 76000, 350.0);
    // 350 ms of context: two groups, so decoders wait 175 ms, not 350.
    assert_eq!(groups(&policy, at(7, 76000), &deep), 2);
    // Within the wait it runs unsplit, as does every shallow pass.
    assert_eq!(groups(&policy, at(7, 40000), &deep), 1);
    assert_eq!(groups(&policy, at(512, 0), &deep), 1);
    // 251K deep: 857 ms, four groups, the profile's maximum past that.
    assert_eq!(groups(&policy, at(7, 251_000), &deep), 4);
    assert_eq!(groups(&policy, at(7, 1_000_000), &deep), 4);
    // A unit of tokens still rides in one group, however slow.
    deep.observe(4096, 8192.0);
    assert_eq!(groups(&policy, at(512, 0), &deep), 1);
    assert_eq!(groups(&policy, at(512, 76000), &deep), 2);
    // Past a unit the token rule applies.
    assert_eq!(groups(&policy, at(513, 76000), &deep), 2);
}

#[test]
fn passes_split_by_layers_for_the_decoders_wait() {
    let policy = policy(profile(4096, 8));
    let unmeasured = PrefillRate::default();
    assert_eq!(next(&policy, &queues(&prompts([9000]), &[FORMED])), beside(0, Some(4096), 8));
    for (remaining, rate, expected) in [
        // 2.1 s per pass: ceil(2100 / 250) = 9 groups, capped at 8.
        (9000, rate_of(4096, 2100.0), 8),
        // 0.6 s: three groups of at most 250 ms.
        (9000, rate_of(4096, 600.0), 3),
        // Shorter than one target wait: unsplit.
        (9000, rate_of(4096, 100.0), 1),
        // A shorter remainder is a shorter pass: 1,000 tokens at 2.1 s per
        // 4,096 take about 513 ms, three groups of 250 ms, but get no more
        // than one per 512-token unit: two.
        (1000, rate_of(4096, 2100.0), 2),
        // 1,600 tokens take about 820 ms: four groups, the unit count.
        (1600, rate_of(4096, 2100.0), 4),
        // A cached continuation's few tokens run unsplit.
        (300, rate_of(4096, 2100.0), 1),
        // Up to one unit, even a slow pass runs unsplit: 512 tokens at 2 ms
        // each would be five groups. Past it, one group per unit.
        (512, rate_of(4096, 8192.0), 1),
        (513, rate_of(4096, 8192.0), 2),
        (9000, rate_of(4096, 8192.0), 8),
        // Uncalibrated, the most groups scale with the remainder:
        // ceil(8 * 1000 / 4096) = 2.
        (1000, unmeasured.clone(), 2),
        (300, unmeasured, 1),
    ] {
        assert_eq!(groups(&policy, prompt(remaining), &rate), expected, "{remaining} tokens");
    }
    // Also with fewer groups than units: ceil(4 * 2048 / 4096) = 2.
    let coarse = self::policy(profile(4096, 4));
    assert_eq!(groups(&coarse, prompt(2048), &PrefillRate::default()), 2);
    // A pass of half the width takes half its time: ceil(300 / 250) = 2.
    assert_eq!(groups(&coarse, prompt(2048), &rate_of(4096, 600.0)), 2);
    // Uncalibrated, a pass kept short beside decoders is still a part of a
    // full one.
    let shared = GufoSchedulerProfile { shared_pass_tokens: 2048, ..profile(4096, 4) };
    assert_eq!(groups(&self::policy(shared), prompt(9000), &PrefillRate::default()), 2);
    // Without decoders passes run unsplit.
    let fast = rate_of(4096, 600.0);
    assert_eq!(policy.next(&queues(&prompts([9000]), &[]), &fast), Some(alone(0, None)));
}

#[test]
fn the_shortest_remaining_prompt_goes_first() {
    let policy = policy(profile(4096, 8));
    let rate = rate_of(4096, 2100.0);
    let arriving = |remaining_tokens, arrival| Prompt { arrival, ..prompt(remaining_tokens) };
    // Beside decoders with groups sized for its own 800 tokens (about 410 ms,
    // two), and without them.
    let burst = [arriving(12000, 1), arriving(3000, 2), arriving(800, 3)];
    assert_eq!(policy.next(&queues(&burst, &[FORMED]), &rate), Some(beside(2, Some(4096), 2)));
    assert_eq!(policy.next(&queues(&burst, &[]), &rate), Some(alone(2, None)));
    assert_eq!(policy.next_prefill(&burst), Some(2));
    // Equal prompts go in arrival order, whatever their queue order, so the
    // first finishes first.
    let equal = [arriving(9000, 5), arriving(9000, 4), arriving(9001, 3)];
    assert_eq!(policy.next_prefill(&equal), Some(1));
}

#[test]
fn a_waiting_prompt_ages() {
    let policy = policy(profile(4096, 8));
    let aged = |remaining_tokens, waited_tokens, arrival| Prompt {
        remaining_tokens,
        position: 0,
        waited_tokens,
        arrival,
    };
    // A long prompt goes before a shorter one once others prefilled twice its
    // remaining tokens while it waited.
    let shorter = aged(3000, 0, 2);
    assert_eq!(policy.next_prefill(&[aged(9000, 17999, 1), shorter]), Some(1));
    assert_eq!(policy.next_prefill(&[aged(9000, 18000, 1), shorter]), Some(0));
    // It keeps its turn as it progresses and runs whole passes.
    let progressed = aged(4904, 18000, 1);
    assert_eq!(next(&policy, &queues(&[progressed, shorter], &[])), alone(0, None));
    // A prompt one unit finishes still goes first, and two aged prompts go in
    // arrival order, not by length.
    assert_eq!(policy.next_prefill(&[progressed, shorter, aged(300, 0, 3)]), Some(2));
    assert_eq!(policy.next_prefill(&[progressed, shorter, aged(600, 1200, 0)]), Some(2));
    assert_eq!(policy.next_prefill(&[progressed, shorter, aged(600, 1200, 3)]), Some(0));
}

#[test]
fn a_round_between_groups_batches_what_the_profile_allows() {
    let pairs = policy(GufoSchedulerProfile { max_yield_decode_width: 2, ..profile(4096, 4) });
    let step = |candidates| Some(DecodeWork { candidates, due_only: false });
    assert_eq!(pairs.between_groups(0), None);
    assert_eq!(pairs.between_groups(1), step(1));
    assert_eq!(pairs.between_groups(3), step(2));
    assert_eq!(one_unit().between_groups(3), step(1));
}
