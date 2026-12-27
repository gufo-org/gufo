//! `/metrics` against the text the server's own test reads over HTTP
//! (tests/serving/metrics/metrics_golden_test.cpp).

use crate::abi::{FINISH_LENGTH, GufoSchedulerNumbers};
use crate::metrics::{Gauges, PromptStateGauges, SharedStateGauges, TextMetrics};

const GOLDEN: &str = include_str!("../../../../../tests/fixtures/metrics/text_server.golden");

fn ended(
    [prompt, cached, prefill, completion]: [usize; 4],
    [prefill_ms, decode_ms]: [f64; 2],
) -> GufoSchedulerNumbers {
    GufoSchedulerNumbers {
        prompt_tokens: prompt,
        cached_prompt_tokens: cached,
        prefill_tokens: prefill,
        completion_tokens: completion,
        prefill_ms,
        decode_ms,
        ..GufoSchedulerNumbers::default()
    }
}

/// The value of one series in the text of `/metrics`.
fn sample<'a>(text: &'a str, name: &str) -> Option<&'a str> {
    text.lines().find_map(|line| line.strip_prefix(name)?.strip_prefix(' '))
}

#[test]
fn the_text_matches_the_golden() {
    let metrics = TextMetrics::new();
    let mut actual = String::new();
    let mut scrape = |name: &str, gauges: Gauges| {
        actual += &format!("=== {name} ===\n{}", metrics.render(&gauges));
    };
    let idle = Gauges { capacity_tokens: 65536, ..Gauges::default() };
    scrape("fresh process, nothing recorded", idle);
    metrics.record_generated(&ended([1000, 400, 600, 50], [100.0, 2000.0]));
    scrape("one request, 0.1 s of prefill", idle);
    metrics.record_generated(&GufoSchedulerNumbers {
        draft_rounds: 3,
        draft_tokens: 12,
        draft_accepted_tokens: 9,
        lookup_tokens: 5,
        lookup_accepted_tokens: 2,
        ..ended([20, 0, 20, 8], [4.0, 4.0])
    });
    scrape("speculative and lookup counters", idle);
    for (name, tokens, ms) in [
        ("speeds of 1e-9 tokens per second", 1, 1e12),
        ("speeds of 1234.5678 tokens per second", 12_345_678, 1e7),
        ("speeds of 0.1 tokens per second", 1, 1e4),
        ("speeds of 1.23456789012e14 tokens per second", 123_456_789_012, 1.0),
        ("speeds of 1e17 tokens per second", 100_000_000_000_000, 1.0),
        ("speeds of 1e20 tokens per second", 100_000_000_000_000_000, 1.0),
        ("an empty request keeps the last speeds", 0, 0.0),
    ] {
        metrics.record_generated(&ended([tokens, 0, tokens, tokens], [ms, ms]));
        scrape(name, idle);
    }

    let seed = |device_lost, processing, deferred| {
        metrics.device_lost.set_u64(device_lost);
        metrics.requests_processing.set_i64(processing);
        metrics.requests_deferred.set_i64(deferred);
    };
    seed(7, 3, 2);
    scrape("scheduler counters", idle);
    seed(0, -3, 0);
    scrape("a negative request gauge", idle);
    seed(0, 0, 0);

    let used = |used_tokens, sessions: usize| Gauges {
        used_tokens,
        capacity_tokens: sessions * 65536,
        ..Gauges::default()
    };
    scrape("kv ratio 13 over two sessions of 65536", used(13, 2));
    scrape("kv ratio 1 over three sessions of 65536", used(1, 3));
    let full = used(65536, 1);
    scrape("kv ratio exactly 1", full);
    let shared = Some(SharedStateGauges {
        shared_bytes: 8_589_934_592,
        charged_bytes: 4_294_967_296,
        reclaimable_bytes: 1_048_576,
        max_prompt_tokens: 131_072,
        waits: 4,
        pauses: 2,
        preemptions: 1,
    });
    let budget =
        Some(PromptStateGauges { budget_bytes: 4096, used_bytes: 1024, available_bytes: 3072 });
    scrape("shared state only", Gauges { shared, ..full });
    scrape("shared state and prompt budget", Gauges { shared, budget, ..full });
    scrape("prompt budget only", Gauges { budget, ..full });
    scrape("both absent again", full);

    let slots = metrics.slots(2);
    slots[1].prompt_tokens.add_u64(12);
    slots[1].prefill_seconds.add_f64(0.5);
    slots[1].generated_tokens.add_u64(3);
    slots[1].decode_seconds.add_f64(0.25);
    slots[1].draft_tokens.add_u64(8);
    slots[1].draft_accepted_tokens.add_u64(6);
    scrape("two session slots, the second used", full);
    assert_eq!(metrics.slots(1).len(), 1);

    let differs = actual.lines().zip(GOLDEN.lines()).find(|(actual, golden)| actual != golden);
    assert_eq!(differs, None);
    assert!(actual == GOLDEN);
}

#[test]
fn an_ended_request_is_counted_once_in_each_series() {
    let metrics = TextMetrics::new();
    let numbers = GufoSchedulerNumbers {
        finish_reason: FINISH_LENGTH,
        mean_inter_token_ms: 20.0,
        ..ended([100, 40, 60, 5], [500.0, 80.0])
    };
    metrics.record_ended(&numbers, 7, Some(2.0));
    metrics.record_ended(&numbers, 7, None);
    let text = metrics.render(&Gauges::default());
    for (name, value) in [
        ("llamacpp:prompt_tokens_cached_total", "80"),
        ("llamacpp:prompt_seconds_total", "1"),
        ("llamacpp:n_tokens_max", "105"),
        // The scheduler counts these while the request runs.
        ("llamacpp:prompt_tokens_total", "0"),
        ("llamacpp:tokens_predicted_total", "0"),
        // A cancelled request has no latency and no finish reason.
        ("gufo_e2e_request_latency_seconds_sum", "2"),
        ("gufo_request_prefill_time_seconds_sum", "0.5"),
        ("gufo_request_decode_time_seconds_count", "1"),
        ("gufo_request_prompt_tokens_sum", "100"),
        ("gufo_request_generation_tokens_sum", "5"),
        ("gufo_request_params_n_sum", "1"),
        ("gufo_request_params_max_tokens_sum", "7"),
        ("gufo_time_per_output_token_seconds_count", "1"),
        ("gufo_request_success_total{finished_reason=\"length\"}", "1"),
        ("gufo_request_success_total{finished_reason=\"stop\"}", "0"),
    ] {
        assert_eq!(sample(&text, name), Some(value), "{name}");
    }
}

#[test]
fn a_request_without_a_limit_or_a_second_token_has_no_such_sample() {
    let metrics = TextMetrics::new();
    metrics.record_ended(&ended([1, 0, 1, 1], [1.0, 1.0]), 0, Some(1.0));
    let text = metrics.render(&Gauges::default());
    assert_eq!(sample(&text, "gufo_request_params_max_tokens_count"), Some("0"));
    assert_eq!(sample(&text, "gufo_time_per_output_token_seconds_count"), Some("0"));
    assert_eq!(sample(&text, "gufo_request_success_total{finished_reason=\"stop\"}"), Some("1"));
}
