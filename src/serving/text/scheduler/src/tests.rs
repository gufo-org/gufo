use crate::budget::{OutputBudget, PromptBudget};
use crate::groups::{retire_stopped, take_compatible};
use crate::log::General;
use crate::stops::StopFilter;
use std::collections::VecDeque;

fn filter(stops: &[&str], pieces: &[&[u8]]) -> (Vec<u8>, Option<Vec<u8>>) {
    let mut filter = StopFilter::new(stops.iter().map(|stop| stop.as_bytes().to_vec()).collect());
    let mut output: Vec<u8> = pieces.iter().flat_map(|piece| filter.push(piece)).collect();
    output.extend(filter.finish());
    (output, filter.matched().map(<[u8]>::to_vec))
}

#[test]
fn stop_matching_is_independent_of_token_boundaries() {
    for (stops, text, expected, matched) in [
        (&["<STOP>"][..], "before<STOP>after", "before", "<STOP>"),
        (&["END", "STOP"], "stENDlaterSTOP", "st", "END"),
        (&["abc", "b"], "abc", "a", "b"),
        (&["aba", "ba"], "aba", "", "aba"),
        (&["abab"], "aaababtail", "aa", "abab"),
        (&["┌終"], "hi┌終later", "hi", "┌終"),
        (&["STOP"], "SSTOSTxST", "SSTOSTxST", ""),
        (&["STOP"], "STOP", "", "STOP"),
    ] {
        let expected =
            (expected.into(), (!matched.is_empty()).then(|| matched.as_bytes().to_vec()));
        let text = text.as_bytes();
        // Single bytes, and every boundary between two pieces.
        let bytes: Vec<&[u8]> = text.chunks(1).collect();
        assert_eq!(filter(stops, &bytes), expected);
        for split in 0..=text.len() {
            let (first, second) = text.split_at(split);
            assert_eq!(filter(stops, &[first, second]), expected);
        }
    }
}

/// Odd rows run one adapter, even rows another; two rows share a pass.
fn take(
    rows: &mut VecDeque<i32>,
    remaining: &mut usize,
    eligible: impl Fn(&i32) -> bool,
) -> Vec<i32> {
    let limit = rows.len();
    let batch = take_compatible(rows, remaining, limit, eligible, |a, b| a % 2 == b % 2, |_| 2);
    // Survivors remain runnable in turn order.
    rows.extend(&batch);
    batch
}

#[test]
fn every_row_has_a_turn_before_any_repeats() {
    let (mut rows, mut remaining) = (VecDeque::from([1, 2, 3, 4, 5, 6]), 0);
    let mut turns = Vec::new();
    while turns.len() < 6 {
        turns.extend(take(&mut rows, &mut remaining, |_| true));
    }
    assert_eq!(turns, [1, 3, 2, 4, 5, 6]);
}

#[test]
fn arrivals_and_stops_keep_the_round() {
    let (mut rows, mut remaining) = (VecDeque::from([1, 2, 3, 4, 5, 6]), 0);
    // A due group skips peers that are not due.
    assert_eq!(take(&mut rows, &mut remaining, |row| [2, 6].contains(row)), [2, 6]);
    // A new due arrival does not take an outstanding turn.
    rows.push_back(7);
    assert_eq!(take(&mut rows, &mut remaining, |&row| row == 7), [7]);
    assert_eq!(remaining, 4);
    // A stop on either side of the boundary.
    let scan = rows.len();
    retire_stopped(&mut rows, &mut remaining, scan, |row| [3, 6].contains(row));
    assert_eq!(take(&mut rows, &mut remaining, |_| true), [1, 5]);
    assert_eq!(take(&mut rows, &mut remaining, |_| true), [4]);
    assert_eq!(remaining, 0);
}

#[test]
fn budgets_refuse_what_does_not_fit() {
    let output = OutputBudget::new(10);
    assert!(output.try_reserve(10));
    assert!(!output.try_reserve(1));
    output.release(4);
    assert!(output.try_reserve(4));

    let prompts = PromptBudget::default();
    assert_eq!(prompts.try_reserve(20, 32, 0), Ok(()));
    assert_eq!(prompts.try_reserve(20, 32, 0), Err(12));
    // Bytes promised before the budget was sampled count even when returned.
    prompts.release(20);
    assert_eq!(prompts.try_reserve(20, 32, 20), Err(12));
    assert_eq!(prompts.try_reserve(32, 32, 0), Ok(()));
}

#[test]
fn numbers_print_as_cpp_streams_write_them() {
    for (value, text) in [
        (0.0, "0"),
        (1.0, "1"),
        (0.1, "0.1"),
        (1234.5678, "1234.57"),
        (123_456.0, "123456"),
        (1_234_567.0, "1.23457e+06"),
        (999_999.5, "1e+06"),
        (0.000_123_456_78, "0.000123457"),
        (0.000_012_345, "1.2345e-05"),
    ] {
        assert_eq!(General(value).to_string(), text);
    }
}
