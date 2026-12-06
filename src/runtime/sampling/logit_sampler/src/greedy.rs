//! Greedy selection over a full row, optionally under a byte mask.

use crate::block::{BlockMax, SKIP_BLOCK};
use crate::penalty::Cursor;
use crate::types::{Error, GufoSamplingConfig, GufoSamplingPenalty, Result};

/// The first token with the largest penalized logit. A `mask` (as long as
/// the row) removes tokens whose byte is zero. An unpenalized block that
/// cannot exceed the best value is skipped; an equal later value never
/// replaces the earlier token.
pub fn greedy(
    logits: &[f32],
    config: &GufoSamplingConfig,
    penalties: &[GufoSamplingPenalty],
    mask: Option<&[u8]>,
) -> Result<u32> {
    let mut best_logit = f64::NEG_INFINITY;
    let mut best_token = 0u32;
    let mut found = false;
    let mut cursor = Cursor::new(penalties);
    let block_max = BlockMax::detect();
    for begin in (0..logits.len()).step_by(SKIP_BLOCK) {
        let end = (begin + SKIP_BLOCK).min(logits.len());
        let values = &logits[begin..end];
        if !cursor.any_in(begin, end) && found && f64::from(block_max.of(values)) <= best_logit {
            continue;
        }
        // Separate loops, so the unmasked scan carries no mask test.
        match mask {
            Some(mask) => {
                for ((index, &logit), &allowed) in (begin..).zip(values).zip(&mask[begin..end]) {
                    if allowed == 0 || !logit.is_finite() {
                        continue;
                    }
                    let value = cursor.adjust_finite(config, index, logit)?;
                    if !found || value > best_logit {
                        (best_logit, best_token, found) = (value, index as u32, true);
                    }
                }
            }
            None => {
                for (index, &logit) in (begin..).zip(values) {
                    if !logit.is_finite() {
                        continue;
                    }
                    let value = cursor.adjust_finite(config, index, logit)?;
                    if !found || value > best_logit {
                        (best_logit, best_token, found) = (value, index as u32, true);
                    }
                }
            }
        }
    }
    if !found {
        return Err(Error::NoFiniteLogits);
    }
    Ok(best_token)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::GufoSamplingPenalty as Penalty;

    #[test]
    fn keeps_the_first_of_equal_maxima_and_applies_penalties() {
        let mut logits = vec![0.0f32; 200];
        logits[70] = 5.0;
        logits[150] = 5.0;
        let config = GufoSamplingConfig::default();
        assert_eq!(greedy(&logits, &config, &[], None), Ok(70));
        let config = GufoSamplingConfig { presence_penalty: 1.0, ..Default::default() };
        let penalties = [Penalty { token: 70, generated_count: 1, repeated: 0 }];
        assert_eq!(greedy(&logits, &config, &penalties, None), Ok(150));
        let mut mask = vec![1u8; 200];
        mask[70] = 0;
        mask[150] = 0;
        assert_eq!(greedy(&logits, &GufoSamplingConfig::default(), &[], Some(&mask)), Ok(0));
        let empty = [f32::NAN; 3];
        assert_eq!(greedy(&empty, &config, &[], None), Err(Error::NoFiniteLogits));
    }
}
