//! Raw log probabilities over full rows.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::types::{
    Error, GufoSamplingLogprob, GufoSamplingProbability, Result, Worst, better, std_max,
    with_capacity,
};

/// The most log probabilities a request may ask for.
pub const MAX_LOGPROBS: usize = 20;

/// Full-vocabulary log-softmax of the selected token and of the
/// `min(top.len(), vocabulary)` best tokens (larger logit, then smaller ID),
/// written to the front of `top`; returns the selected entry and that count.
pub fn collect_logprobs(
    logits: &[f32],
    selected: u32,
    top: &mut [GufoSamplingLogprob],
) -> Result<(GufoSamplingLogprob, usize)> {
    if top.len() > MAX_LOGPROBS || selected as usize >= logits.len() {
        return Err(Error::LogprobSelection);
    }
    let mut maximum = f64::NEG_INFINITY;
    for &value in logits {
        if value.is_nan() || value == f32::INFINITY {
            return Err(Error::TargetNonFinite);
        }
        maximum = std_max(maximum, f64::from(value));
    }
    if !maximum.is_finite() {
        return Err(Error::TargetNoFinite);
    }
    // Four exps per step, added as ((((sum + a) + b) + c) + d): the same
    // left-to-right order as one exp per step, so the sum is bit-identical.
    // Without it, LLVM keeps the running sum in memory across every libm
    // call (a store and reload per token on the add chain); with it, the sum
    // stays in a register across the four independent calls.
    let term = |value: f32| (f64::from(value) - maximum).exp();
    let mut sum = 0.0;
    let mut chunks = logits.chunks_exact(4);
    for chunk in &mut chunks {
        let (a, b, c, d) = (term(chunk[0]), term(chunk[1]), term(chunk[2]), term(chunk[3]));
        sum = sum + a + b + c + d;
    }
    for &value in chunks.remainder() {
        sum += term(value);
    }
    let log_sum = sum.ln();
    let entry = |token: u32| GufoSamplingLogprob {
        token,
        logprob: (f64::from(logits[token as usize]) - maximum) - log_sum,
    };
    let mut size = 0;
    if !top.is_empty() {
        size = top.len().min(logits.len());
        // A bounded heap of the best `size` tokens (larger logit, then
        // smaller ID; widening to f64 keeps that order); its maximum is the
        // worst kept token.
        let mut heap = BinaryHeap::from(with_capacity::<Worst>(size)?);
        for (token, &logit) in logits.iter().enumerate() {
            let candidate =
                GufoSamplingProbability { token: token as u32, value: f64::from(logit) };
            if heap.len() < size {
                heap.push(Worst(candidate));
            } else if heap
                .peek()
                .is_some_and(|worst| better(&candidate, &worst.0) == Ordering::Less)
            {
                // Only a better token takes the mutable path that sifts down.
                if let Some(mut worst) = heap.peek_mut() {
                    *worst = Worst(candidate);
                }
            }
        }
        for (out, kept) in top.iter_mut().zip(heap.into_sorted_vec()) {
            *out = entry(kept.0.token);
        }
    }
    Ok((entry(selected), size))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logprobs_are_log_softmax_with_ordered_ties() {
        let logits = [1.0f32, 3.0, 3.0, f32::NEG_INFINITY, 0.0];
        let mut top = [GufoSamplingLogprob::default(); 3];
        let (selected, size) = collect_logprobs(&logits, 4, &mut top).unwrap();
        assert_eq!(size, 3);
        let log_sum = (2.0f64 + (-2.0f64).exp() + (-3.0f64).exp()).ln();
        assert_eq!(selected.token, 4);
        assert!((selected.logprob - (-3.0 - log_sum)).abs() < 1e-12);
        assert_eq!(top.map(|entry| entry.token), [1, 2, 0]);
        assert_eq!(collect_logprobs(&[f32::NAN], 0, &mut []).err(), Some(Error::TargetNonFinite));
        assert_eq!(
            collect_logprobs(&[f32::NEG_INFINITY], 0, &mut []).err(),
            Some(Error::TargetNoFinite)
        );
        assert_eq!(collect_logprobs(&[0.0], 1, &mut []).err(), Some(Error::LogprobSelection));
    }
}
