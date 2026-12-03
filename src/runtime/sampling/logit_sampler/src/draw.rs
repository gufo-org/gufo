//! Normalized distributions and draws from them.

use crate::rng::Draws;
use crate::types::{Error, GufoSamplingProbability, Result, better, std_max, with_capacity};

/// Divides every value by `total` and moves the non-zero entries to the
/// front, in order; returns how many there are.
pub fn normalize_total(entries: &mut [GufoSamplingProbability], total: f64) -> Result<usize> {
    if !(total > 0.0) || !total.is_finite() {
        return Err(Error::SoftmaxFailed);
    }
    let mut kept = 0;
    for i in 0..entries.len() {
        let value = entries[i].value / total;
        if value != 0.0 {
            entries[kept] = GufoSamplingProbability { token: entries[i].token, value };
            kept += 1;
        }
    }
    Ok(kept)
}

/// Validates caller-supplied weights (unique tokens, finite and nonnegative,
/// a positive sum), normalizes them, drops zeros and sorts the rest by
/// probability, then token. Returns how many entries remain at the front.
pub fn normalize(entries: &mut [GufoSamplingProbability]) -> Result<usize> {
    if entries.is_empty() {
        return Err(Error::EmptyInput);
    }
    let mut tokens = with_capacity(entries.len())?;
    let mut sum = 0.0;
    for entry in entries.iter() {
        if !entry.value.is_finite() || entry.value < 0.0 {
            return Err(Error::Malformed);
        }
        tokens.push(entry.token);
        sum += entry.value;
    }
    tokens.sort_unstable();
    if tokens.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(Error::Malformed);
    }
    if !(sum > 0.0) || !sum.is_finite() {
        return Err(Error::NoProbability);
    }
    // The sum was checked above, so this division cannot fail.
    let kept = normalize_total(entries, sum)?;
    entries[..kept].sort_unstable_by(better);
    Ok(kept)
}

/// A draw: the first entry at which the uniform falls below zero after
/// subtracting each probability in order. A single entry needs no draw.
pub fn sample(entries: &[GufoSamplingProbability], rng: &mut Draws<'_>) -> Result<u32> {
    let (last, rest) = match entries {
        [] => return Err(Error::EmptyDistribution),
        [only] => return Ok(only.token),
        [.., last] => (last, entries),
    };
    let mut sample = rng.uniform()?;
    for entry in rest {
        sample -= entry.value;
        if sample < 0.0 {
            return Ok(entry.token);
        }
    }
    Ok(last.token)
}

/// A draw from max(p - q, 0), renormalized, where q sums the draft
/// probabilities per token; from p itself when nothing remains.
pub fn sample_residual(
    entries: &[GufoSamplingProbability],
    candidate_ids: &[u32],
    candidate_probabilities: &[f32],
    rng: &mut Draws<'_>,
) -> Result<u32> {
    if candidate_ids.len() != candidate_probabilities.len() {
        return Err(Error::SparseMalformed);
    }
    let mut draft = with_capacity(candidate_ids.len())?;
    for (index, (&token, &probability)) in
        candidate_ids.iter().zip(candidate_probabilities).enumerate()
    {
        if !probability.is_finite() || probability < 0.0 {
            return Err(Error::SparseInvalid);
        }
        draft.push((token, index, f64::from(probability)));
    }
    // Ordered by token, then position, so each token's probabilities add in
    // input order, as into a running map.
    draft.sort_unstable_by_key(|&(token, index, _)| (token, index));
    let mut merged: Vec<(u32, f64)> = with_capacity(draft.len())?;
    for (token, _, probability) in draft {
        match merged.last_mut() {
            Some((last, sum)) if *last == token => *sum += probability,
            _ => merged.push((token, 0.0 + probability)),
        }
    }
    let mut residual = with_capacity(entries.len())?;
    let mut sum = 0.0;
    for entry in entries {
        let q = merged
            .binary_search_by_key(&entry.token, |&(token, _)| token)
            .map_or(0.0, |found| merged[found].1);
        let value = std_max(entry.value - q, 0.0);
        if value > 0.0 {
            residual.push(GufoSamplingProbability { token: entry.token, value });
            sum += value;
        }
    }
    if !(sum > 0.0) || !sum.is_finite() {
        return sample(entries, rng);
    }
    let kept = normalize_total(&mut residual, sum)?;
    sample(&residual[..kept], rng)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(token: u32, value: f64) -> GufoSamplingProbability {
        GufoSamplingProbability { token, value }
    }

    #[test]
    fn normalize_validates_and_sorts() {
        let mut entries = [entry(3, 1.0), entry(1, 3.0), entry(2, 0.0), entry(0, 1.0)];
        assert_eq!(normalize(&mut entries), Ok(3));
        assert_eq!(entries[..3], [entry(1, 0.6), entry(0, 0.2), entry(3, 0.2)]);
        assert_eq!(normalize(&mut []), Err(Error::EmptyInput));
        assert_eq!(normalize(&mut [entry(1, 1.0), entry(1, 1.0)]), Err(Error::Malformed));
        assert_eq!(normalize(&mut [entry(1, -1.0)]), Err(Error::Malformed));
        assert_eq!(normalize(&mut [entry(1, f64::NAN)]), Err(Error::Malformed));
        assert_eq!(normalize(&mut [entry(1, 0.0)]), Err(Error::NoProbability));
        let mut huge = [entry(1, f64::MAX), entry(2, f64::MAX)];
        assert_eq!(normalize(&mut huge), Err(Error::NoProbability));
    }

    #[test]
    fn residual_removes_draft_mass() {
        let entries = [entry(5, 0.5), entry(6, 0.3), entry(7, 0.2)];
        // q(5) = 0.25 + 0.25 leaves only tokens 6 and 7.
        let ids = [5, 6, 5];
        let probabilities = [0.25, 0.3, 0.25];
        for seed in 1..100 {
            let mut state = seed;
            let mut rng = Draws(Some(&mut state));
            let token = sample_residual(&entries, &ids, &probabilities, &mut rng).unwrap();
            assert!(token == 7 || token == 6);
        }
        let mut state = 1;
        let mut rng = Draws(Some(&mut state));
        assert_eq!(sample_residual(&entries, &[5], &[], &mut rng), Err(Error::SparseMalformed));
        assert_eq!(sample_residual(&entries, &[5], &[-1.0], &mut rng), Err(Error::SparseInvalid));
        assert_eq!(sample(&[], &mut rng), Err(Error::EmptyDistribution));
        assert_eq!(sample(&[entry(4, 1.0)], &mut rng), Ok(4));
        assert_eq!(state, 1);
        let mut missing = Draws(None);
        assert_eq!(sample(&[entry(4, 1.0)], &mut missing), Ok(4));
        assert_eq!(sample(&entries, &mut missing), Err(Error::MissingRng));
    }
}
