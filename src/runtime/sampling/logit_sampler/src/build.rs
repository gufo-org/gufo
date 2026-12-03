//! The reference distribution: every finite token through penalties, top-k,
//! top-p and min-p in turn (`BuildDistribution`).

use crate::penalty::{Cursor, penalize};
use crate::types::{
    Error, GufoSamplingConfig, GufoSamplingPenalty, GufoSamplingProbability, Result,
    partial_sort_truncate, with_capacity,
};

/// Softmax weights of candidates sorted best first, normalized by their sum.
fn softmax_weights(candidates: &[GufoSamplingProbability], temperature: f64) -> Result<Vec<f64>> {
    let maximum = candidates.first().ok_or(Error::FiltersRemovedEvery)?.value;
    let mut weights = with_capacity(candidates.len())?;
    let mut sum = 0.0;
    for candidate in candidates {
        let weight = ((candidate.value - maximum) / temperature).exp();
        weights.push(weight);
        sum += weight;
    }
    if !(sum > 0.0) || !sum.is_finite() {
        return Err(Error::SoftmaxFailed);
    }
    for weight in &mut weights {
        *weight /= sum;
    }
    Ok(weights)
}

fn apply_top_k(
    candidates: &mut Vec<GufoSamplingProbability>,
    config: &GufoSamplingConfig,
) -> Result<()> {
    let keep = if config.top_k <= 0 {
        candidates.len()
    } else {
        let configured = config.top_k as usize;
        candidates.len().min(configured.max(config.minimum_kept(candidates.len())))
    };
    partial_sort_truncate(candidates, keep)
}

fn apply_top_p(
    candidates: &mut Vec<GufoSamplingProbability>,
    config: &GufoSamplingConfig,
) -> Result<()> {
    if config.top_p >= 1.0 || candidates.len() <= 1 {
        return Ok(());
    }
    let probabilities = softmax_weights(candidates, f64::from(config.temperature))?;
    let minimum = config.minimum_kept(candidates.len());
    let mut cumulative = 0.0;
    let mut keep = 0;
    while keep < candidates.len() {
        cumulative += probabilities[keep];
        keep += 1;
        if keep >= minimum && cumulative >= f64::from(config.top_p) {
            break;
        }
    }
    candidates.truncate(keep);
    Ok(())
}

fn apply_min_p(candidates: &mut Vec<GufoSamplingProbability>, config: &GufoSamplingConfig) {
    if config.min_p <= 0.0 || candidates.len() <= 1 {
        return;
    }
    let threshold = f64::from(config.temperature) * f64::from(config.min_p).ln();
    let maximum = candidates[0].value;
    let keep =
        candidates.iter().take_while(|candidate| candidate.value - maximum >= threshold).count();
    let keep = keep.max(config.minimum_kept(candidates.len()));
    candidates.truncate(keep);
}

/// Writes every finite logit, in token order, into the spare capacity of
/// `candidates` (at least `logits.len()`) and returns how many it wrote.
/// Writing slots directly keeps the count in a register; a `push` per logit
/// reloads the vector's length around its never-taken growth call.
fn finite_candidates(logits: &[f32], candidates: &mut Vec<GufoSamplingProbability>) -> usize {
    let spare = &mut candidates.spare_capacity_mut()[..logits.len()];
    let mut count = 0;
    for (index, &logit) in logits.iter().enumerate() {
        if logit.is_finite() {
            spare[count]
                .write(GufoSamplingProbability { token: index as u32, value: f64::from(logit) });
            count += 1;
        }
    }
    count
}

/// The filtered softmax weights, best first; `SamplingDistribution`'s
/// public constructor (`draw::normalize`) normalizes them again.
pub fn build_distribution(
    logits: &[f32],
    config: &GufoSamplingConfig,
    penalties: &[GufoSamplingPenalty],
) -> Result<Vec<GufoSamplingProbability>> {
    let mut candidates = with_capacity(logits.len())?;
    let count = finite_candidates(logits, &mut candidates);
    // SAFETY: `finite_candidates` initialized the first `count` spare slots,
    // and `count <= logits.len()`, the capacity reserved above.
    #[allow(unsafe_code)]
    unsafe {
        candidates.set_len(count)
    };
    if candidates.is_empty() {
        return Err(Error::NoFiniteLogits);
    }
    if !penalties.is_empty() {
        // Candidates are still in token order, so the penalties walk along.
        let mut cursor = Cursor::new(penalties);
        for candidate in &mut candidates {
            if let Some(penalty) = cursor.at(candidate.token as usize) {
                candidate.value = penalize(candidate.value, config, penalty);
            }
        }
    }
    apply_top_k(&mut candidates, config)?;
    if config.temperature == 0.0 {
        candidates.truncate(1);
        candidates[0].value = 1.0;
        return Ok(candidates);
    }
    apply_top_p(&mut candidates, config)?;
    apply_min_p(&mut candidates, config);
    let probabilities = softmax_weights(&candidates, f64::from(config.temperature))?;
    for (candidate, probability) in candidates.iter_mut().zip(probabilities) {
        candidate.value = probability;
    }
    Ok(candidates)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_run_in_order() {
        let logits = [1.0f32, 3.0, f32::NAN, 2.0, 0.0, -50.0];
        let config = GufoSamplingConfig { temperature: 1.0, ..Default::default() };
        let all = build_distribution(&logits, &config, &[]).unwrap();
        assert_eq!(all.iter().map(|e| e.token).collect::<Vec<_>>(), [1, 3, 0, 4, 5]);
        let config = GufoSamplingConfig { temperature: 1.0, top_k: 2, ..Default::default() };
        assert_eq!(build_distribution(&logits, &config, &[]).unwrap().len(), 2);
        let config = GufoSamplingConfig { temperature: 1.0, min_p: 0.2, ..Default::default() };
        assert_eq!(build_distribution(&logits, &config, &[]).unwrap().len(), 2);
        let config = GufoSamplingConfig { temperature: 1.0, top_p: 0.6, ..Default::default() };
        assert_eq!(build_distribution(&logits, &config, &[]).unwrap().len(), 1);
        let greedy = GufoSamplingConfig::default();
        let penalties = [GufoSamplingPenalty { token: 1, generated_count: 0, repeated: 1 }];
        let config = GufoSamplingConfig { repeat_penalty: 2.0, ..greedy };
        assert_eq!(
            build_distribution(&logits, &config, &penalties).unwrap(),
            [GufoSamplingProbability { token: 3, value: 1.0 }]
        );
    }
}
