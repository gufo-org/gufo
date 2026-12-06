//! A full-vocabulary logit row with lazily added penalties. It answers the
//! three questions the top-p/top-k samplers ask: its maximum, its best
//! candidates, and its softmax mass (in `softmax.rs`). Per-block maxima let
//! each query skip the blocks that cannot affect the answer.

use crate::block::{BlockMax, SKIP_BLOCK};
use crate::penalty::Cursor;
use crate::scratch;
use crate::types::{
    Error, GufoSamplingConfig, GufoSamplingPenalty, GufoSamplingProbability, Result, better,
    filled, std_max,
};

pub struct LogitRow<'a> {
    pub(crate) logits: &'a [f32],
    pub(crate) config: &'a GufoSamplingConfig,
    pub(crate) penalties: &'a [GufoSamplingPenalty],
    pub(crate) block_max: Vec<f64>,
    /// Blocks with a penalty or +inf, whose maximum was taken token by token.
    pub(crate) scalar_block: Vec<bool>,
    finite_blocks: usize,
    pub(crate) maximum: f64,
}

/// The `[begin, end)` logit indices of `block`.
#[inline]
pub fn block_range(block: usize, size: usize) -> (usize, usize) {
    let begin = block * SKIP_BLOCK;
    (begin, (begin + SKIP_BLOCK).min(size))
}

/// `buffer` holding `len` copies of `value`, reusing its capacity.
fn refill<T: Clone>(mut buffer: Vec<T>, len: usize, value: T) -> Result<Vec<T>> {
    buffer.clear();
    buffer.try_reserve(len).map_err(|_| Error::OutOfMemory)?;
    buffer.resize(len, value);
    Ok(buffer)
}

impl Drop for LogitRow<'_> {
    fn drop(&mut self) {
        scratch::give_block_max(std::mem::take(&mut self.block_max));
        scratch::give_scalar_block(std::mem::take(&mut self.scalar_block));
    }
}

impl<'a> LogitRow<'a> {
    /// Scans the row; fails when no logit is finite or a penalty is not.
    pub fn new(
        logits: &'a [f32],
        config: &'a GufoSamplingConfig,
        penalties: &'a [GufoSamplingPenalty],
    ) -> Result<Self> {
        let blocks = logits.len().div_ceil(SKIP_BLOCK);
        let mut row = Self {
            logits,
            config,
            penalties,
            block_max: refill(scratch::take_block_max(), blocks, f64::NEG_INFINITY)?,
            scalar_block: refill(scratch::take_scalar_block(), blocks, false)?,
            finite_blocks: 0,
            maximum: f64::NEG_INFINITY,
        };
        row.scan()?;
        Ok(row)
    }

    pub fn len(&self) -> usize {
        self.logits.len()
    }

    fn scan(&mut self) -> Result<()> {
        let mut cursor = Cursor::new(self.penalties);
        let block_maximum = BlockMax::detect();
        for block in 0..self.block_max.len() {
            let (begin, end) = block_range(block, self.logits.len());
            let values = &self.logits[begin..end];
            if !cursor.any_in(begin, end) {
                let maximum = block_maximum.of(values);
                // +inf is not a finite logit; any other maximum is exact.
                if maximum != f32::INFINITY {
                    self.block_max[block] = f64::from(maximum);
                    continue;
                }
            }
            self.scalar_block[block] = true;
            let mut block_max = f64::NEG_INFINITY;
            for (index, &logit) in (begin..end).zip(values) {
                if logit.is_finite() {
                    block_max =
                        std_max(block_max, cursor.adjust_finite(self.config, index, logit)?);
                }
            }
            self.block_max[block] = block_max;
        }
        for &block_max in &self.block_max {
            if block_max != f64::NEG_INFINITY {
                self.finite_blocks += 1;
                self.maximum = std_max(self.maximum, block_max);
            }
        }
        if self.finite_blocks == 0 {
            return Err(Error::NoFiniteLogits);
        }
        Ok(())
    }

    /// The best `min(limit, finite count)` candidates into `out`, in `better`
    /// order when `sorted` and in no particular order otherwise.
    pub fn collect(
        &self,
        limit: usize,
        out: &mut Vec<GufoSamplingProbability>,
        sorted: bool,
    ) -> Result<()> {
        out.clear();
        let mut threshold = f64::NEG_INFINITY;
        if limit < self.finite_blocks {
            // Each of the `limit` strongest blocks holds a distinct element at
            // least as large as its maximum, so the limit-th best element is
            // >= the limit-th best block maximum. The scan below needs
            // block_max in index order, so the selection reorders a copy.
            let mut maxima = scratch::take_maxima();
            maxima.try_reserve(self.block_max.len()).map_err(|_| Error::OutOfMemory)?;
            maxima.extend_from_slice(&self.block_max);
            let (_, nth, _) = maxima.select_nth_unstable_by(limit - 1, |a, b| b.total_cmp(a));
            threshold = *nth;
            scratch::give_maxima(maxima);
        } else if limit < self.logits.len() / 2 {
            threshold = self.histogram_threshold(limit)?;
        }
        let kept = |block_max: f64| block_max >= threshold && block_max != f64::NEG_INFINITY;
        // Only the kept blocks' logits can enter: reserve for all of them.
        let bound =
            self.block_max.iter().filter(|&&block_max| kept(block_max)).count() * SKIP_BLOCK;
        out.try_reserve(bound.min(self.logits.len())).map_err(|_| Error::OutOfMemory)?;
        let mut cursor = Cursor::new(self.penalties);
        for (block, &block_max) in self.block_max.iter().enumerate() {
            if !kept(block_max) {
                continue;
            }
            let (begin, end) = block_range(block, self.logits.len());
            for (index, &logit) in (begin..end).zip(&self.logits[begin..end]) {
                if !logit.is_finite() {
                    continue;
                }
                let value = cursor.adjust_finite(self.config, index, logit)?;
                if value >= threshold {
                    out.push(GufoSamplingProbability { token: index as u32, value });
                }
            }
        }
        if out.len() > limit {
            out.select_nth_unstable_by(limit, better);
            out.truncate(limit);
        }
        if sorted {
            out.sort_unstable_by(better);
        }
        Ok(())
    }

    /// A value no larger than the limit-th best adjusted logit, found from a
    /// histogram of the unpenalized logits' leading 16 bits. Penalized tokens
    /// are left out of the count, which only lowers the bound.
    fn histogram_threshold(&self, limit: usize) -> Result<f64> {
        const BINS: usize = scratch::HISTOGRAM_BINS;
        // A fixed-size array: `key >> 16` indexes it without bounds checks.
        let mut counts: scratch::Histogram = match scratch::take_histogram() {
            Some(mut counts) => {
                counts.fill(0);
                counts
            }
            None => {
                filled(BINS, 0u32)?.into_boxed_slice().try_into().map_err(|_| Error::Internal)?
            }
        };
        let mut cursor = Cursor::new(self.penalties);
        for (block, &block_max) in self.block_max.iter().enumerate() {
            if block_max == f64::NEG_INFINITY {
                continue;
            }
            let (begin, end) = block_range(block, self.logits.len());
            for (index, &value) in (begin..end).zip(&self.logits[begin..end]) {
                if !value.is_finite() || cursor.at(index).is_some() {
                    continue;
                }
                // -0.0 and +0.0 compare equal, so they must share a bin.
                let bits = (value + 0.0).to_bits();
                let key = if bits & 0x8000_0000 != 0 { !bits } else { bits | 0x8000_0000 };
                counts[(key >> 16) as usize] += 1;
            }
        }
        let mut seen = 0usize;
        for bin in (0..BINS).rev() {
            seen += counts[bin] as usize;
            if seen >= limit {
                // Bin 0 holds only negative NaNs, which the counting loop skips.
                let key = (bin as u32) << 16;
                let bits = if key & 0x8000_0000 != 0 { key & 0x7fff_ffff } else { !key };
                scratch::give_histogram(counts);
                return Ok(f64::from(f32::from_bits(bits)));
            }
        }
        scratch::give_histogram(counts);
        Ok(f64::NEG_INFINITY)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn logits(size: usize) -> Vec<f32> {
        let mut state = 12345u64;
        (0..size)
            .map(|_| {
                let value = crate::rng::uniform(&mut state);
                ((value - 0.5) * 20.0) as f32
            })
            .collect()
    }

    fn brute_force(
        logits: &[f32],
        config: &GufoSamplingConfig,
        penalties: &[GufoSamplingPenalty],
        limit: usize,
    ) -> Vec<GufoSamplingProbability> {
        let mut all: Vec<_> = logits
            .iter()
            .enumerate()
            .filter(|(_, logit)| logit.is_finite())
            .map(|(index, &logit)| GufoSamplingProbability {
                token: index as u32,
                value: crate::penalty::adjusted_logit(config, penalties, index as u32, logit),
            })
            .collect();
        all.sort_by(better);
        all.truncate(limit);
        all
    }

    #[test]
    fn collect_matches_a_full_sort() {
        let mut logits = logits(5000);
        logits[17] = f32::NAN;
        logits[300] = f32::INFINITY;
        logits[301] = f32::NEG_INFINITY;
        logits[4000] = -0.0;
        let config =
            GufoSamplingConfig { repeat_penalty: 1.3, presence_penalty: 0.5, ..Default::default() };
        let penalties = [
            GufoSamplingPenalty { token: 5, generated_count: 1, repeated: 1 },
            GufoSamplingPenalty { token: 700, generated_count: 0, repeated: 1 },
            GufoSamplingPenalty { token: 4999, generated_count: 2, repeated: 0 },
        ];
        let row = LogitRow::new(&logits, &config, &penalties).unwrap();
        let mut out = Vec::new();
        for limit in [1, 2, 20, 70, 79, 80, 1000, 2499, 2500, 4998, 5000] {
            row.collect(limit, &mut out, true).unwrap();
            assert_eq!(out, brute_force(&logits, &config, &penalties, limit), "limit {limit}");
        }
    }

    #[test]
    fn rows_without_finite_values_fail() {
        let config = GufoSamplingConfig::default();
        let logits = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
        assert_eq!(LogitRow::new(&logits, &config, &[]).err(), Some(Error::NoFiniteLogits));
    }
}
