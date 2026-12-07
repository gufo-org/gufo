//! Greedy selection over a full row, optionally under a byte mask.

use crate::block::{SKIP_BLOCK, portable_block_maximum};
use crate::penalty::{Cursor, finite, penalize};
use crate::types::{Error, GufoSamplingConfig, GufoSamplingPenalty, Result};

/// The first token with the largest penalized logit. A `mask` (as long as
/// the row) removes tokens whose byte is zero. A block that cannot exceed
/// the best value is skipped; an equal later value never replaces the
/// earlier token.
pub fn greedy(
    logits: &[f32],
    config: &GufoSamplingConfig,
    penalties: &[GufoSamplingPenalty],
    mask: Option<&[u8]>,
) -> Result<u32> {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx") {
        // SAFETY: AVX was detected.
        #[allow(unsafe_code)]
        return unsafe { greedy_avx(logits, config, penalties, mask) };
    }
    scan(logits, config, penalties, mask, portable_block_maximum)
}

/// `scan` compiled with AVX, so the block maximum inlines into the skip
/// loop: no call, `vzeroupper` or spill per block.
///
/// # Safety
/// The CPU supports AVX.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
fn greedy_avx(
    logits: &[f32],
    config: &GufoSamplingConfig,
    penalties: &[GufoSamplingPenalty],
    mask: Option<&[u8]>,
) -> Result<u32> {
    use crate::block::avx::full_block_maximum;
    scan(logits, config, penalties, mask, |block: &[f32]| {
        match <&[f32; SKIP_BLOCK]>::try_from(block) {
            Ok(full) => full_block_maximum(full),
            Err(_) => portable_block_maximum(block),
        }
    })
}

/// The selection, with `block_max` returning a block's largest value,
/// ignoring NaN.
///
/// A block is skipped when nothing in it can exceed the best value. Its
/// bound is the larger of the maximum of its unpenalized logits and of its
/// penalized values, each checked as the scan would check it, so a skipped
/// block fails exactly as a scanned one.
#[inline(always)]
fn scan(
    logits: &[f32],
    config: &GufoSamplingConfig,
    penalties: &[GufoSamplingPenalty],
    mask: Option<&[u8]>,
    block_max: impl Fn(&[f32]) -> f32,
) -> Result<u32> {
    let mut best_logit = f64::NEG_INFINITY;
    let mut best_token = 0u32;
    let mut found = false;
    let mut cursor = Cursor::new(penalties);
    for begin in (0..logits.len()).step_by(SKIP_BLOCK) {
        let end = (begin + SKIP_BLOCK).min(logits.len());
        let values = &logits[begin..end];
        let penalized = cursor.within(begin, end);
        if penalized.is_empty() {
            if found && f64::from(block_max(values)) <= best_logit {
                continue;
            }
        } else {
            let mut unpenalized = [f32::NEG_INFINITY; SKIP_BLOCK];
            unpenalized[..values.len()].copy_from_slice(values);
            let mut bound = f64::NEG_INFINITY;
            for penalty in penalized {
                let at = penalty.token as usize - begin;
                unpenalized[at] = f32::NEG_INFINITY;
                let logit = values[at];
                if !logit.is_finite() || mask.is_some_and(|mask| mask[begin + at] == 0) {
                    continue;
                }
                let value = finite(penalize(f64::from(logit), config, penalty))?;
                bound = if value > bound { value } else { bound };
            }
            let maximum = f64::from(block_max(&unpenalized));
            if found && (if maximum > bound { maximum } else { bound }) <= best_logit {
                continue;
            }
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
    use crate::penalty::adjusted_logit;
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

    /// The unskipped scan: every token in order, as before block skipping.
    fn reference(
        logits: &[f32],
        config: &GufoSamplingConfig,
        penalties: &[Penalty],
        mask: Option<&[u8]>,
    ) -> Result<u32> {
        let mut best: Option<(f64, u32)> = None;
        for (index, &logit) in logits.iter().enumerate() {
            if mask.is_some_and(|mask| mask[index] == 0) || !logit.is_finite() {
                continue;
            }
            let value = finite(adjusted_logit(config, penalties, index as u32, logit))?;
            if best.is_none_or(|(best, _)| value > best) {
                best = Some((value, index as u32));
            }
        }
        best.map(|(_, token)| token).ok_or(Error::NoFiniteLogits)
    }

    /// Every selection path, with the CPU's own first.
    fn variants(
        logits: &[f32],
        config: &GufoSamplingConfig,
        penalties: &[Penalty],
        mask: Option<&[u8]>,
    ) -> Vec<Result<u32>> {
        let mut results = vec![
            greedy(logits, config, penalties, mask),
            scan(logits, config, penalties, mask, portable_block_maximum),
        ];
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx") {
            // SAFETY: AVX was detected.
            #[allow(unsafe_code)]
            results.push(unsafe { greedy_avx(logits, config, penalties, mask) });
        }
        results
    }

    #[test]
    fn matches_the_unskipped_scan() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let configs = [
            GufoSamplingConfig::default(),
            GufoSamplingConfig {
                repeat_penalty: 1.1,
                presence_penalty: 0.5,
                frequency_penalty: 0.5,
                ..Default::default()
            },
            // A large penalty that lifts negative logits above the rest.
            GufoSamplingConfig { repeat_penalty: 1e30, ..Default::default() },
            // Divides a positive repeated logit by zero: `NonFinitePenalty`.
            GufoSamplingConfig { repeat_penalty: 0.0, ..Default::default() },
            // Scales a repeated zero logit by infinity: NaN, also refused.
            GufoSamplingConfig { repeat_penalty: f32::INFINITY, ..Default::default() },
        ];
        for round in 0..3000 {
            let n = 1 + (next() % 400) as usize;
            let mut logits: Vec<f32> =
                (0..n).map(|_| ((next() % 2001) as f32 - 1000.0) / 64.0).collect();
            for _ in 0..next() % 4 {
                let at = (next() as usize) % n;
                logits[at] = match next() % 6 {
                    0 => f32::NAN,
                    1 => f32::INFINITY,
                    2 => f32::NEG_INFINITY,
                    3 => -0.0,
                    // Ties with an existing value.
                    _ => logits[(next() as usize) % n],
                };
            }
            let mut penalties: Vec<Penalty> = (0..next() % 12)
                .map(|_| Penalty {
                    token: (next() % n as u64) as u32,
                    generated_count: (next() % 3) as u32,
                    repeated: (next() % 2) as u32,
                })
                .collect();
            penalties.sort_by_key(|penalty| penalty.token);
            penalties.dedup_by_key(|penalty| penalty.token);
            let mask: Vec<u8> = (0..n).map(|_| u8::from(next() % 4 != 0)).collect();
            let config = &configs[round % configs.len()];
            for mask in [None, Some(&mask[..])] {
                let expected = reference(&logits, config, &penalties, mask);
                for (variant, got) in
                    variants(&logits, config, &penalties, mask).into_iter().enumerate()
                {
                    assert_eq!(
                        got,
                        expected,
                        "round={round} variant={variant} masked={}",
                        mask.is_some()
                    );
                }
            }
        }
    }
}
