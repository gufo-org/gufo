//! The softmax mass of a `LogitRow`: exact, or bracketed from vectorized
//! float approximations.
//!
//! The approximate sum is an interval guaranteed to contain the exact
//! sequential sum, so the top-p keep count it decides equals the exact one;
//! when the interval cannot decide, the caller takes the exact sum. Its
//! error bounds assume each float operation is rounded on its own: no FMA
//! contraction or fast-math (Rust never contracts; keep it free of
//! `mul_add`).

use crate::block::SKIP_BLOCK;
use crate::penalty::Cursor;
use crate::row::{LogitRow, block_range};
use crate::types::{Error, Result};

const APPROX_FLOOR: f32 = -40.0;
/// Blocks whose every term is below exp(SKIP_EXPONENT) are not summed; the
/// interval widens by their bound instead.
const SKIP_EXPONENT: f64 = -28.0;

/// A range containing the exact softmax sum.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Interval {
    pub low: f64,
    pub high: f64,
}

/// (logit - maximum) * inverse, raised to APPROX_FLOOR when below it or NaN.
#[inline(always)]
fn clamped_exponent(logit: f32, maximum: f32, inverse: f32) -> f32 {
    let x = (logit - maximum) * inverse;
    if x > APPROX_FLOOR { x } else { APPROX_FLOOR }
}

/// Cephes expf for x in [APPROX_FLOOR, 0]; relative error below 1e-7.
#[inline(always)]
#[allow(clippy::excessive_precision, clippy::approx_constant)]
fn accurate_exp(x: f32) -> f32 {
    let n = (x * 1.44269504 - 0.5) as i32;
    let nf = n as f32;
    let mut r = x - nf * 0.693359375;
    r -= nf * -2.12194440e-4;
    let mut p = 1.9875691500e-4f32;
    p = p * r + 1.3981999507e-3;
    p = p * r + 8.3334519073e-3;
    p = p * r + 4.1665795894e-2;
    p = p * r + 1.6666665459e-1;
    p = p * r + 5.0000001201e-1;
    p = p * (r * r) + r + 1.0;
    p * f32::from_bits(((n + 127) << 23) as u32)
}

/// exp(x) with 2^f replaced by 1 + f: the exponent field of the float built
/// from x * log2(e) is 2^n * (1 + f). For x in [APPROX_FLOOR, 0] it is at
/// most 6.2% above and 1e-5 below exp(x).
#[inline(always)]
#[allow(clippy::excessive_precision, clippy::approx_constant)]
fn coarse_exp(x: f32) -> f32 {
    f32::from_bits(((x * 1.44269504 + 127.0) * 8388608.0) as i32 as u32)
}

#[inline(always)]
fn lane_sum(terms: &[f32; SKIP_BLOCK]) -> f64 {
    const LANES: usize = 8;
    let mut lanes = [0.0f32; LANES];
    for chunk in terms.chunks_exact(LANES) {
        for (lane, &term) in lanes.iter_mut().zip(chunk) {
            *lane += term;
        }
    }
    let mut sum = 0.0;
    for lane in lanes {
        sum += f64::from(lane);
    }
    sum
}

/// Sum of `term((logit - maximum) * inverse)` over one full block, with plain
/// loops over a fixed block size so the compiler vectorizes them.
#[inline(always)]
fn block_sum(
    logits: &[f32; SKIP_BLOCK],
    maximum: f32,
    inverse: f32,
    term: impl Fn(f32) -> f32,
) -> f64 {
    let mut terms = [0.0f32; SKIP_BLOCK];
    for (out, &logit) in terms.iter_mut().zip(logits) {
        *out = term(clamped_exponent(logit, maximum, inverse));
    }
    lane_sum(&terms)
}

impl LogitRow<'_> {
    /// Sum of exp((logit - maximum) / T) over finite logits in index order.
    pub fn exact_softmax_sum(&self) -> Result<f64> {
        let temperature = f64::from(self.config.temperature);
        let mut sum = 0.0;
        let mut cursor = Cursor::new(self.penalties);
        for (index, &logit) in self.logits.iter().enumerate() {
            if logit.is_finite() {
                let adjusted = cursor.adjust_finite(self.config, index, logit)?;
                sum += ((adjusted - self.maximum) / temperature).exp();
            }
        }
        if !(sum > 0.0) || !sum.is_finite() {
            return Err(Error::SoftmaxFailed);
        }
        Ok(sum)
    }

    /// A range containing `exact_softmax_sum()`, from vectorized float
    /// approximations. None when the row or temperature is outside the range
    /// the error bounds cover.
    pub fn approx_softmax_sum(&self) -> Result<Option<Interval>> {
        let temperature = self.config.temperature;
        // The bounds assume x = (logit - maximum) / T stays within float range.
        if !((1e-4..=1e4).contains(&temperature)) {
            return Ok(None);
        }
        // Unpenalized terms are formed against a float no smaller than the
        // maximum, so x <= 0, and rescaled by exp((maximum - self.maximum) / T).
        // The clamp and skip bounds below assume that shift is negligible.
        let mut maximum = self.maximum as f32;
        if f64::from(maximum) < self.maximum {
            maximum = maximum.next_up();
        }
        let shift = (f64::from(maximum) - self.maximum) / f64::from(temperature);
        if !(shift <= 1e-3) {
            return Ok(None);
        }
        let rescale = shift.exp();
        let inverse = (1.0 / f64::from(temperature)) as f32;
        // Blocks whose coarse sum is small are kept as the coarse sum; the
        // rest are recomputed accurately. Together with the head those are
        // the only terms that matter for a peaked row.
        const COARSE_BLOCK_LIMIT: f64 = 1e-6;
        let mut accurate = 0.0;
        let mut coarse = 0.0;
        let mut exact = 0.0;
        let mut skipped = 0usize;
        let mut cursor = Cursor::new(self.penalties);
        for (block, &block_max) in self.block_max.iter().enumerate() {
            if block_max == f64::NEG_INFINITY {
                continue;
            }
            let (begin, end) = block_range(block, self.logits.len());
            if !self.scalar_block[block] {
                if let Ok(values) = <&[f32; SKIP_BLOCK]>::try_from(&self.logits[begin..end]) {
                    if (block_max - self.maximum) / f64::from(temperature) < SKIP_EXPONENT {
                        skipped += 1;
                        continue;
                    }
                    let estimate = block_sum(values, maximum, inverse, coarse_exp);
                    if estimate <= COARSE_BLOCK_LIMIT {
                        coarse += estimate;
                    } else {
                        accurate += block_sum(values, maximum, inverse, accurate_exp);
                    }
                    continue;
                }
            }
            for (index, &logit) in (begin..end).zip(&self.logits[begin..end]) {
                if logit.is_finite() {
                    let adjusted = cursor.adjust_finite(self.config, index, logit)?;
                    exact += ((adjusted - self.maximum) / f64::from(temperature)).exp();
                }
            }
        }
        // Relative error of the accurate terms, each bounded by u = 2^-24:
        // accurate_exp is within 1e-7 of exp (over every float in
        // [APPROX_FLOOR, 0]); x = (logit - maximum) * inverse
        // carries three roundings, 3u * |x|; and the |x|-weighted terms sum to
        // at most ln(N) * S, because they are probabilities of N tokens
        // (Jensen, S >= 1). Float lane sums of eight terms add 7u. The slack
        // factor is 1.5. Coarse terms lie within 6.2% of exp(x) before the
        // same rounding. Clamped terms add under 1e-12.
        const UNIT: f64 = 1.0 / (1u64 << 24) as f64;
        let accurate_error =
            1.5 * (1e-7 + 7.0 * UNIT + 3.0 * UNIT * (self.logits.len() as f64).ln());
        const COARSE_ERROR: f64 = 0.065;
        accurate *= rescale;
        coarse *= rescale;
        let sum = accurate + coarse + exact;
        let error = accurate_error * sum + COARSE_ERROR * coarse;
        let dropped = (skipped * SKIP_BLOCK) as f64 * SKIP_EXPONENT.exp();
        Ok(Some(Interval { low: sum - error, high: sum + error + dropped }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{GufoSamplingConfig, GufoSamplingPenalty};

    #[test]
    fn approximations_stay_within_their_bounds() {
        for x in [-40.0f32, -20.0, -3.5, -1.0, -0.25, -1e-3, -0.0, 0.0] {
            let exact = f64::from(x).exp();
            let accurate = f64::from(accurate_exp(x));
            assert!((accurate - exact).abs() <= 1.01e-7 * exact, "accurate {x}");
            let coarse = f64::from(coarse_exp(x));
            assert!(coarse <= exact * 1.062 && coarse >= exact * (1.0 - 1e-5), "coarse {x}");
        }
    }

    #[test]
    fn interval_contains_exact_sum() {
        let mut state = 99u64;
        let mut logits: Vec<f32> =
            (0..10_000).map(|_| ((crate::rng::uniform(&mut state) - 0.5) * 12.0) as f32).collect();
        logits[10] = 25.0;
        logits[11] = f32::NAN;
        logits[9_999] = f32::NEG_INFINITY;
        let penalties = [GufoSamplingPenalty { token: 10, generated_count: 1, repeated: 1 }];
        for temperature in [0.3f32, 0.7, 1.0, 2.0] {
            let config = GufoSamplingConfig {
                temperature,
                repeat_penalty: 1.1,
                frequency_penalty: 0.2,
                ..Default::default()
            };
            let row = LogitRow::new(&logits, &config, &penalties).unwrap();
            let exact = row.exact_softmax_sum().unwrap();
            let interval = row.approx_softmax_sum().unwrap().unwrap();
            assert!(interval.low <= exact && exact <= interval.high, "T={temperature}");
        }
        let config = GufoSamplingConfig { temperature: 1e-5, ..Default::default() };
        let row = LogitRow::new(&logits, &config, &[]).unwrap();
        assert_eq!(row.approx_softmax_sum().unwrap(), None);
    }
}
