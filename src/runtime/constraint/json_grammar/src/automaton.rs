//! Text that is free until a marker completes, as rules over its prefixes.

use crate::grammar::{Bytes, Grammar, Rule};

/// For the text that ends in the first `prefix` bytes of `marker`: the bytes
/// that lead to each longer or shorter match, by its length.
fn transitions(marker: &[u8], prefix: usize) -> Vec<Bytes> {
    let mut transitions = vec![Bytes::default(); marker.len() + 1];
    for byte in 0..=u8::MAX {
        let text = [&marker[..prefix], &[byte]].concat();
        let matched = (0..=text.len().min(marker.len())).rev();
        let matched = matched.into_iter().find(|&length| text.ends_with(&marker[..length]));
        transitions[matched.unwrap_or(0)].insert(byte);
    }
    transitions
}

/// Appends one rule for each proper prefix of `marker` and returns the first.
/// The text may end anywhere if `may_end`; a complete marker leads to
/// `target`, or is refused without one. `admits` can refuse a match of one
/// length to follow another.
pub fn until_marker(
    grammar: &mut Grammar,
    marker: &[u8],
    target: Option<u32>,
    may_end: bool,
    admits: impl Fn(usize, usize) -> bool,
) -> u32 {
    let base = grammar.rules.len() as u32;
    for prefix in 0..marker.len() {
        let mut rule: Rule = if may_end { vec![vec![]] } else { vec![] };
        for (matched, bytes) in transitions(marker, prefix).into_iter().enumerate() {
            let next = if matched == marker.len() { target } else { Some(base + matched as u32) };
            if let Some(next) = next
                && !bytes.is_empty()
                && admits(prefix, matched)
            {
                rule.push(vec![grammar.push_class(bytes), next]);
            }
        }
        grammar.push_rule(rule);
    }
    base
}
