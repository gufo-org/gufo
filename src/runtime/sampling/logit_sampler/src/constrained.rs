//! Rows under a grammar: top-k with the grammar queried token by token, and
//! logits masked by a grammar mask.

use std::collections::BinaryHeap;

use crate::block::{BlockMax, SKIP_BLOCK};
use crate::penalty::{Cursor, finite, penalize};
use crate::selected::{Allowed, filter, normalize_selected};
use crate::types::{
    Error, GufoSamplingConfig, GufoSamplingPenalty, GufoSamplingProbability, Result, Worst, better,
    with_capacity,
};

/// The best `top_k` allowed candidates of a full row, filtered and
/// normalized. Only tokens that could enter the heap are queried.
pub fn constrained_top_k(
    logits: &[f32],
    config: &GufoSamplingConfig,
    penalties: &[GufoSamplingPenalty],
    allowed: &mut impl Allowed,
) -> Result<Vec<GufoSamplingProbability>> {
    if config.top_k <= 0 {
        return Err(Error::Internal);
    }
    let limit = logits.len().min((config.top_k as usize).max(config.min_keep.max(1)));
    let mut heap = BinaryHeap::from(with_capacity::<Worst>(limit)?);
    let mut cursor = Cursor::new(penalties);
    let block_max = BlockMax::detect();
    // The heap's worst value once it holds `limit` entries, kept in a local.
    // Indices rise through the scan, so a candidate that ties it has the
    // larger token and is worse: only a strictly larger value enters.
    let mut worst: Option<f64> = None;
    for begin in (0..logits.len()).step_by(SKIP_BLOCK) {
        let end = (begin + SKIP_BLOCK).min(logits.len());
        let block = &logits[begin..end];
        if !cursor.any_in(begin, end) {
            if worst.is_some_and(|worst| f64::from(block_max.of(block)) <= worst) {
                continue;
            }
            // No penalties: each value is its logit, finite when kept.
            for (index, &logit) in (begin..end).zip(block) {
                let value = f64::from(logit);
                if !logit.is_finite() || worst.is_some_and(|worst| value <= worst) {
                    continue;
                }
                if allowed.allows(index as u32) {
                    offer(&mut heap, limit, &mut worst, index, value);
                }
            }
            continue;
        }
        for (index, &logit) in (begin..end).zip(block) {
            if !logit.is_finite() {
                continue;
            }
            let adjusted = match cursor.at(index) {
                Some(penalty) => penalize(f64::from(logit), config, penalty),
                None => f64::from(logit),
            };
            if adjusted.is_finite() && worst.is_some_and(|worst| adjusted <= worst) {
                continue;
            }
            if !allowed.allows(index as u32) {
                continue;
            }
            finite(adjusted)?;
            offer(&mut heap, limit, &mut worst, index, adjusted);
        }
    }
    if heap.is_empty() {
        return Err(Error::NoFiniteLogits);
    }
    // Collected in place: `Worst` wraps the entry it holds.
    let mut candidates: Vec<_> = heap.into_vec().into_iter().map(|worst| worst.0).collect();
    candidates.sort_unstable_by(better);
    filter(&mut candidates, config, None);
    normalize_selected(&mut candidates, config)?;
    Ok(candidates)
}

/// Adds an allowed candidate that beats the heap's worst, or fills the heap,
/// and keeps `worst` current once the heap is full.
#[inline]
fn offer(
    heap: &mut BinaryHeap<Worst>,
    limit: usize,
    worst: &mut Option<f64>,
    index: usize,
    value: f64,
) {
    let entry = Worst(GufoSamplingProbability { token: index as u32, value });
    if heap.len() < limit {
        heap.push(entry);
    } else if let Some(mut slot) = heap.peek_mut() {
        *slot = entry;
    }
    if heap.len() == limit {
        *worst = heap.peek().map(|worst| worst.0.value);
    }
}

/// Sets the logits of tokens the mask rejects to -inf, in place. Compact
/// rows name their vocabulary IDs in `ids`; full rows pass no IDs.
pub fn mask_logits(logits: &mut [f32], ids: &[u32], mask: &[u8]) -> Result<()> {
    for (i, logit) in logits.iter_mut().enumerate() {
        let token = if ids.is_empty() { i } else { ids[i] as usize };
        match mask.get(token) {
            None => return Err(Error::CompactToken),
            Some(0) => *logit = f32::NEG_INFINITY,
            Some(_) => {}
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Mask<'a>(&'a [u8]);

    impl Allowed for Mask<'_> {
        fn allows(&mut self, token: u32) -> bool {
            self.0[token as usize] != 0
        }
    }

    #[test]
    fn matches_selection_over_the_masked_row() {
        let mut state = 77u64;
        let logits: Vec<f32> =
            (0..3000).map(|_| ((crate::rng::uniform(&mut state) - 0.5) * 10.0) as f32).collect();
        let mask: Vec<u8> = (0..3000).map(|i| u8::from(i % 3 != 0)).collect();
        let masked: Vec<f32> = logits
            .iter()
            .zip(&mask)
            .map(|(&logit, &allowed)| if allowed != 0 { logit } else { f32::NEG_INFINITY })
            .collect();
        let penalties = [
            GufoSamplingPenalty { token: 2, generated_count: 1, repeated: 1 },
            GufoSamplingPenalty { token: 1000, generated_count: 0, repeated: 1 },
        ];
        for top_k in [1, 5, 40] {
            let config = GufoSamplingConfig {
                temperature: 0.7,
                top_k,
                top_p: 0.9,
                repeat_penalty: 1.2,
                ..Default::default()
            };
            let got = constrained_top_k(&logits, &config, &penalties, &mut Mask(&mask)).unwrap();
            let mut want = crate::selected::select_row(&masked, &config, &penalties).unwrap();
            normalize_selected(&mut want, &config).unwrap();
            assert_eq!(got, want, "top_k {top_k}");
        }
    }

    #[test]
    fn mask_rejects_tokens_and_bad_ids() {
        let mut full = [1.0f32, 2.0, 3.0];
        mask_logits(&mut full, &[], &[1, 0, 1]).unwrap();
        assert_eq!(full, [1.0, f32::NEG_INFINITY, 3.0]);
        let mut compact = [1.0f32, 2.0];
        mask_logits(&mut compact, &[2, 1], &[1, 0, 1]).unwrap();
        assert_eq!(compact, [1.0, f32::NEG_INFINITY]);
        assert_eq!(mask_logits(&mut [1.0], &[3], &[1, 0, 1]), Err(Error::CompactToken));
    }
}
