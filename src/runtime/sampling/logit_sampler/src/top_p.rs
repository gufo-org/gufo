//! Top-p over a full row: the shortest prefix of the best candidates whose
//! softmax mass reaches top_p times the full-vocabulary sum.

use crate::row::LogitRow;
use crate::types::{Error, GufoSamplingConfig, GufoSamplingProbability, Result, better};

/// Leading candidates whose softmax mass first reaches `target`, at least
/// `minimum`; all of them when it never does.
pub fn top_p_keep(
    sorted: &[GufoSamplingProbability],
    temperature: f64,
    minimum: usize,
    target: f64,
) -> usize {
    let maximum = sorted[0].value;
    let mut cumulative = 0.0;
    let mut keep = 0;
    while keep < sorted.len() {
        cumulative += ((sorted[keep].value - maximum) / temperature).exp();
        keep += 1;
        if keep >= minimum && cumulative >= target {
            break;
        }
    }
    keep
}

/// Returns how many leading candidates the top-p filter keeps. On return the
/// first `keep` entries of `scratch` are those candidates in order. The
/// full-vocabulary sum is first bracketed by a cheap approximation; the
/// exact sequential sum is computed only when the bracket cannot decide.
pub fn select_top_p(
    row: &LogitRow<'_>,
    config: &GufoSamplingConfig,
    scratch: &mut Vec<GufoSamplingProbability>,
) -> Result<usize> {
    if let Some(approximate) = row.approx_softmax_sum()? {
        if let Some(keep) = keep_for(row, config, scratch, approximate.low, approximate.high)? {
            return Ok(keep);
        }
    }
    let sum = row.exact_softmax_sum()?;
    // With low == high both counts are set by the same candidate.
    keep_for(row, config, scratch, sum, sum)?.ok_or(Error::Internal)
}

/// The keep count if a sum anywhere in [low, high] gives the same one.
fn keep_for(
    row: &LogitRow<'_>,
    config: &GufoSamplingConfig,
    candidates: &mut Vec<GufoSamplingProbability>,
    low: f64,
    high: f64,
) -> Result<Option<usize>> {
    const INITIAL_CANDIDATES: usize = 64;
    let top_p = f64::from(config.top_p);
    let temperature = f64::from(config.temperature);
    let vocabulary = row.len();
    let mut limit = vocabulary.min(INITIAL_CANDIDATES.max(config.min_keep.max(1)));
    loop {
        row.collect(limit, candidates, false)?;
        if candidates.len() <= 1 {
            return Ok(Some(candidates.len()));
        }
        let minimum = config.minimum_kept(candidates.len());
        let mut maximum = 0.0;
        let mut cumulative = 0.0;
        let mut last = 1.0;
        let mut keep_low = 0;
        let mut keep_high = 0;
        // Sort only as far as the scan needs, in chunks that double: the keep
        // count is usually far below the candidate count.
        let mut sorted = 0;
        while sorted < candidates.len() && keep_high == 0 {
            let chunk_end = candidates.len().min((sorted * 2).max(64));
            if chunk_end < candidates.len() {
                candidates[sorted..].select_nth_unstable_by(chunk_end - sorted, better);
            }
            candidates[sorted..chunk_end].sort_unstable_by(better);
            if sorted == 0 {
                maximum = candidates[0].value;
            }
            for (i, candidate) in candidates[..chunk_end].iter().enumerate().skip(sorted) {
                if keep_high != 0 {
                    break;
                }
                last = ((candidate.value - maximum) / temperature).exp();
                cumulative += last;
                if i + 1 < minimum {
                    continue;
                }
                if keep_low == 0 && cumulative >= top_p * low {
                    keep_low = i + 1;
                }
                if cumulative >= top_p * high {
                    keep_high = i + 1;
                }
            }
            sorted = chunk_end;
        }
        if keep_high != 0 {
            return Ok((keep_low == keep_high).then_some(keep_high));
        }
        if candidates.len() < limit || limit >= vocabulary {
            return Ok((keep_low == 0).then_some(candidates.len()));
        }
        // Every further candidate adds at most `last`, which bounds how many
        // more are needed.
        let more = (top_p * high - cumulative) / last;
        let more = if (vocabulary as f64) < more { vocabulary as f64 } else { more };
        limit = vocabulary.min((limit * 8).max(limit + more as usize));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keep_reaches_the_target_or_the_minimum() {
        let sorted = [
            GufoSamplingProbability { token: 0, value: 2.0 },
            GufoSamplingProbability { token: 1, value: 1.0 },
            GufoSamplingProbability { token: 2, value: 0.0 },
        ];
        assert_eq!(top_p_keep(&sorted, 1.0, 1, 1.0), 1);
        assert_eq!(top_p_keep(&sorted, 1.0, 2, 1.0), 2);
        assert_eq!(top_p_keep(&sorted, 1.0, 1, 1.2), 2);
        assert_eq!(top_p_keep(&sorted, 1.0, 1, 100.0), 3);
    }

    #[test]
    fn row_keep_matches_the_definition() {
        let mut state = 5u64;
        let mut logits: Vec<f32> =
            (0..20_000).map(|_| ((crate::rng::uniform(&mut state) - 0.5) * 6.0) as f32).collect();
        for i in 0..40 {
            logits[i * 487] += 9.0 + i as f32 * 0.1;
        }
        for top_p in [0.1f32, 0.5, 0.9, 0.95, 0.999] {
            let config = GufoSamplingConfig { temperature: 0.8, top_p, ..Default::default() };
            let row = LogitRow::new(&logits, &config, &[]).unwrap();
            let mut scratch = Vec::new();
            let keep = select_top_p(&row, &config, &mut scratch).unwrap();
            let mut all = Vec::new();
            row.collect(logits.len(), &mut all, true).unwrap();
            let sum = row.exact_softmax_sum().unwrap();
            let expected = top_p_keep(&all, 0.8f32.into(), 1, f64::from(top_p) * sum);
            assert_eq!(keep, expected, "top_p {top_p}");
            assert_eq!(&scratch[..keep], &all[..keep]);
        }
    }
}
