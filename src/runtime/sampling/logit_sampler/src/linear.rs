//! Temperature and min-p over the whole row: no top-k or top-p selection.

use std::cell::RefCell;

use crate::penalty::Cursor;
use crate::rng::Draws;
use crate::types::Sink;
use crate::types::{
    Error, GufoSamplingConfig, GufoSamplingPenalty, GufoSamplingProbability, Result, std_max,
};
use crate::workers::RowWorkers;

/// `maximum + T * ln(min_p)`, or -inf without min-p.
#[inline]
fn min_p_threshold(config: &GufoSamplingConfig, maximum: f64) -> f64 {
    if config.min_p > 0.0 {
        maximum + f64::from(config.temperature) * f64::from(config.min_p).ln()
    } else {
        f64::NEG_INFINITY
    }
}

/// A shared row of weights whose chunks the workers write.
struct Weights {
    data: *mut f64,
    len: usize,
}

#[allow(unsafe_code)]
// SAFETY: `RowWorkers::run` hands every index to exactly one chunk, so
// threads write disjoint elements, and it waits until no worker runs the
// pass (its active count is zero) before returning.
unsafe impl Sync for Weights {}

impl Weights {
    /// The weights in `[first, end)`.
    ///
    /// # Safety
    /// No other live slice overlaps the range.
    #[allow(unsafe_code)]
    #[allow(clippy::mut_from_ref)]
    unsafe fn chunk(&self, first: usize, end: usize) -> &mut [f64] {
        assert!(first <= end && end <= self.len);
        // SAFETY: the range lies in the buffer, and the caller guarantees
        // that it is not aliased.
        unsafe { std::slice::from_raw_parts_mut(self.data.add(first), end - first) }
    }
}

thread_local! {
    static BUFFER: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

/// A draw from the `linear_weights` distribution without the list of
/// candidates: the same weights (each exp from the same operands), their sum
/// taken in token order, the same quotients subtracted from the same uniform
/// in token order, and no draw when a single token keeps a non-zero
/// probability, which needs no RNG state. The
/// exps are spread over a few threads; the buffer belongs to this thread.
pub fn sample_linear_row(
    logits: &[f32],
    config: &GufoSamplingConfig,
    penalties: &[GufoSamplingPenalty],
    rng: &mut Draws<'_>,
) -> Result<u32> {
    BUFFER.with(|buffer| {
        let mut buffer = buffer.try_borrow_mut().map_err(|_| Error::Internal)?;
        let size = logits.len();
        let missing = size.saturating_sub(buffer.len());
        buffer.try_reserve(missing).map_err(|_| Error::OutOfMemory)?;
        buffer.resize(size, 0.0);
        sample_weights(logits, config, penalties, &mut buffer[..size], rng)
    })
}

fn sample_weights(
    logits: &[f32],
    config: &GufoSamplingConfig,
    penalties: &[GufoSamplingPenalty],
    weight: &mut [f64],
    rng: &mut Draws<'_>,
) -> Result<u32> {
    const SKIPPED: f64 = f64::NEG_INFINITY;
    let size = logits.len();
    let penalized = !penalties.is_empty();
    let mut maximum = f64::NEG_INFINITY;
    let mut finite_count = 0usize;
    if penalized {
        let mut cursor = Cursor::new(penalties);
        for (i, (&logit, weight)) in logits.iter().zip(weight.iter_mut()).enumerate() {
            if !logit.is_finite() {
                *weight = SKIPPED; // not a candidate: its weight below is zero
                continue;
            }
            let value = cursor.adjust_finite(config, i, logit)?;
            maximum = std_max(maximum, value);
            *weight = value;
            finite_count += 1;
        }
    } else {
        // The maximum of the finite entries does not depend on the order they
        // are compared in (nor on taking it before widening), so eight
        // independent chains take it.
        const CHAINS: usize = 8;
        let mut best = [f32::NEG_INFINITY; CHAINS];
        let mut count = [0usize; CHAINS];
        let mut entry = |logit: f32, chain: usize| {
            let ok = logit.abs() <= f32::MAX;
            let value = if ok { logit } else { f32::NEG_INFINITY };
            best[chain] = if value > best[chain] { value } else { best[chain] };
            count[chain] += usize::from(ok);
        };
        let (chunks, rest) = logits.as_chunks::<CHAINS>();
        for chunk in chunks {
            for (chain, &logit) in chunk.iter().enumerate() {
                entry(logit, chain);
            }
        }
        for &logit in rest {
            entry(logit, 0);
        }
        for chain in 0..CHAINS {
            maximum = std_max(maximum, f64::from(best[chain]));
            finite_count += count[chain];
        }
    }
    if finite_count == 0 {
        return Err(Error::NoFiniteLogits);
    }
    let threshold = min_p_threshold(config, maximum);
    let temperature = f64::from(config.temperature);
    let weights = Weights { data: weight.as_mut_ptr(), len: size };
    RowWorkers::get().run(size, &|first, end| {
        // SAFETY: `run` gives each chunk to one caller.
        #[allow(unsafe_code)]
        let chunk = unsafe { weights.chunk(first, end) };
        for (weight, &logit) in chunk.iter_mut().zip(&logits[first..end]) {
            // a skipped entry (-inf) is below every threshold or has exp(-inf) = 0
            let value = if penalized {
                *weight
            } else if logit.abs() <= f32::MAX {
                f64::from(logit)
            } else {
                SKIPPED
            };
            *weight =
                if value >= threshold { ((value - maximum) / temperature).exp() } else { 0.0 };
        }
    });
    let mut total = 0.0;
    for &value in weight.iter() {
        total += value;
    }
    if !(total > 0.0) || !total.is_finite() {
        return Err(Error::SoftmaxFailed);
    }
    // The distribution keeps the tokens whose quotient is not zero.
    let mut nonzero =
        weight.iter().enumerate().filter(|&(_, &value)| value / total != 0.0).map(|(i, _)| i);
    let first = nonzero.next().ok_or(Error::EmptyDistribution)?;
    if nonzero.next().is_none() {
        return Ok(first as u32);
    }
    let mut sample = rng.uniform()?;
    let mut last = first;
    for (i, &value) in weight.iter().enumerate().skip(first) {
        let value = value / total;
        if value == 0.0 {
            continue;
        }
        sample -= value;
        if sample < 0.0 {
            return Ok(i as u32);
        }
        last = i;
    }
    Ok(last as u32)
}

/// Appends the nonzero whole-row softmax weights of the finite logits, in
/// token order, to `out` and returns their sum, which normalizes them. The
/// first pass finds the maximum; the second forms each weight from the same
/// operands as one pass over stored logits would, and hands them over in
/// batches, so no row-sized buffer is filled twice. A zero weight (below the
/// min-p threshold, or an exp that underflows) is not appended: it adds
/// nothing to the sum, and `normalize_total` drops it anyway, so the
/// normalized distribution is the same while large vocabularies under min-p
/// hand over a few entries instead of one per token.
pub fn linear_weights(
    logits: &[f32],
    config: &GufoSamplingConfig,
    penalties: &[GufoSamplingPenalty],
    out: &mut impl Sink,
) -> Result<f64> {
    const BATCH: usize = 512;
    let mut maximum = f64::NEG_INFINITY;
    let mut count = 0usize;
    if penalties.is_empty() {
        // Without penalties every finite value is its logit widened, so the
        // maximum is that of the f32 logits; it does not depend on the order
        // the entries are compared in, so eight independent chains take it
        // (as in `sample_weights`).
        const CHAINS: usize = 8;
        let mut best = [f32::NEG_INFINITY; CHAINS];
        let mut finite = [0usize; CHAINS];
        let mut entry = |logit: f32, chain: usize| {
            let ok = logit.abs() <= f32::MAX;
            let value = if ok { logit } else { f32::NEG_INFINITY };
            best[chain] = if value > best[chain] { value } else { best[chain] };
            finite[chain] += usize::from(ok);
        };
        let (chunks, rest) = logits.as_chunks::<CHAINS>();
        for chunk in chunks {
            for (chain, &logit) in chunk.iter().enumerate() {
                entry(logit, chain);
            }
        }
        for &logit in rest {
            entry(logit, 0);
        }
        for chain in 0..CHAINS {
            maximum = std_max(maximum, f64::from(best[chain]));
            count += finite[chain];
        }
    } else {
        let mut cursor = Cursor::new(penalties);
        for (i, &logit) in logits.iter().enumerate() {
            if logit.is_finite() {
                maximum = std_max(maximum, cursor.adjust_finite(config, i, logit)?);
                count += 1;
            }
        }
    }
    if count == 0 {
        return Err(Error::NoFiniteLogits);
    }
    let threshold = min_p_threshold(config, maximum);
    let temperature = f64::from(config.temperature);
    let mut batch = [GufoSamplingProbability::default(); BATCH];
    let mut filled = 0;
    let mut total = 0.0;
    let mut cursor = Cursor::new(penalties);
    for (i, &logit) in logits.iter().enumerate() {
        if !logit.is_finite() {
            continue;
        }
        let value = cursor.adjust_finite(config, i, logit)?;
        let weight = if value >= threshold { ((value - maximum) / temperature).exp() } else { 0.0 };
        if weight == 0.0 {
            continue;
        }
        total += weight;
        batch[filled] = GufoSamplingProbability { token: i as u32, value: weight };
        filled += 1;
        if filled == BATCH {
            out.append(&batch)?;
            filled = 0;
        }
    }
    out.append(&batch[..filled])?;
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_sample_matches_the_distribution_draw() {
        let mut state = 3u64;
        let logits: Vec<f32> =
            (0..40_000).map(|_| ((crate::rng::uniform(&mut state) - 0.5) * 8.0) as f32).collect();
        let penalties = [GufoSamplingPenalty { token: 9, generated_count: 2, repeated: 1 }];
        for (min_p, penalties) in [(0.0f32, &penalties[..0]), (0.05, &penalties[..])] {
            let config = GufoSamplingConfig {
                temperature: 0.9,
                min_p,
                repeat_penalty: 1.1,
                frequency_penalty: 0.3,
                ..Default::default()
            };
            let mut out = Vec::new();
            let total = linear_weights(&logits, &config, penalties, &mut out).unwrap();
            let kept = crate::draw::normalize_total(&mut out, total).unwrap();
            for seed in 1..50u64 {
                let mut row_rng = seed;
                let mut draw_rng = seed;
                let token =
                    sample_linear_row(&logits, &config, penalties, &mut Draws(Some(&mut row_rng)))
                        .unwrap();
                let mut draws = crate::rng::Draws(Some(&mut draw_rng));
                let expected = crate::draw::sample(&out[..kept], &mut draws).unwrap();
                assert_eq!(token, expected);
                assert_eq!(row_rng, draw_rng);
            }
        }
    }
}
