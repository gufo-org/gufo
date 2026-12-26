//! What prefill work costs now.

/// The longest wait for a disk job that writes a prefix.
pub const MAXIMUM_WAIT_MS: f64 = 120_000.0;

const SAMPLES: usize = 8;
const CONTEXT_SAMPLES: usize = 16;
/// The most tokens of a pass that samples its context.
const CONTEXT_TOKENS: usize = 16;
/// Two passes this far apart in depth give a slope.
const SLOPE_DEPTH: f64 = 4096.0;

#[derive(Clone, Copy, Default)]
struct Sample {
    tokens: f64,
    milliseconds: f64,
}

#[derive(Clone, Copy, Default)]
struct ContextSample {
    depth: f64,
    milliseconds: f64,
}

/// One estimator per scheduler, used only by its worker. Scheduling needs the
/// cost of prefill work now, not a lifetime average dominated by an old warmup
/// or by tiny cached continuations. Times are in milliseconds.
#[derive(Clone, Default)]
pub struct PrefillRate {
    samples: [Sample; SAMPLES],
    next: usize,
    context: [ContextSample; CONTEXT_SAMPLES],
    context_next: usize,
    context_count: usize,
}

/// The upper median, which reorders `values` (not empty).
fn median(values: &mut [f64]) -> f64 {
    let middle = values.len() / 2;
    *values.select_nth_unstable_by(middle, f64::total_cmp).1
}

impl PrefillRate {
    /// Records a pass that ran alone.
    pub fn observe(&mut self, tokens: usize, milliseconds: f64) {
        if tokens < 256 || !milliseconds.is_finite() || milliseconds < 1.0 {
            return;
        }
        self.samples[self.next] = Sample { tokens: tokens as f64, milliseconds };
        self.next = (self.next + 1) % SAMPLES;
    }

    /// Time to prefill `tokens` at the recent rate; `None` until calibrated.
    pub fn estimate(&self, tokens: usize) -> Option<f64> {
        let (mut observed, mut milliseconds) = (0.0, 0.0);
        for sample in &self.samples {
            observed += sample.tokens;
            milliseconds += sample.milliseconds;
        }
        (observed != 0.0).then(|| tokens as f64 * (milliseconds / observed))
    }

    /// The longest worthwhile wait for `gain` tokens of saved prefill: as long
    /// as recomputing them would take, up to `MAXIMUM_WAIT_MS`.
    pub fn wait_limit(&self, gain: usize) -> Option<f64> {
        self.estimate(gain).map(|cost| cost.min(MAXIMUM_WAIT_MS))
    }

    /// Records a pass of a few tokens that started `depth` tokens into its
    /// context. Its tokens cost little; it reads the context's attention rows
    /// for them, so its time follows the depth, which the per-token rate above
    /// does not see: seven tokens at 76K took a dense model 351 ms. Longer
    /// passes are not samples: their tokens' cost grows with the depth too.
    pub fn observe_context(&mut self, tokens: usize, depth: usize, milliseconds: f64) {
        if tokens == 0
            || tokens > CONTEXT_TOKENS
            || !milliseconds.is_finite()
            || milliseconds <= 0.0
        {
            return;
        }
        self.context[self.context_next] = ContextSample { depth: depth as f64, milliseconds };
        self.context_next = (self.context_next + 1) % CONTEXT_SAMPLES;
        self.context_count = (self.context_count + 1).min(CONTEXT_SAMPLES);
    }

    /// Time any pass spends on a context `depth` tokens deep before its own
    /// tokens count: a fixed part plus a part per token of depth. `None` until
    /// a few-token pass was measured. It is the median line through the recent
    /// ones (Theil-Sen), which a stalled pass cannot tilt. Passes at one depth
    /// give no slope: their median then holds at that depth and deeper and
    /// shrinks with the depth below it, so no estimate exceeds what was
    /// measured without a slope to support it.
    pub fn estimate_context(&self, depth: usize) -> Option<f64> {
        let samples = &self.context[..self.context_count];
        if samples.is_empty() {
            return None;
        }
        let mut rest = self.context.map(|sample| sample.milliseconds);
        let rest = &mut rest[..samples.len()];
        let mut slopes = [0.0; CONTEXT_SAMPLES * (CONTEXT_SAMPLES - 1) / 2];
        let mut pairs = 0;
        for (i, a) in samples.iter().enumerate() {
            for b in &samples[i + 1..] {
                let apart = a.depth - b.depth;
                if apart.abs() >= SLOPE_DEPTH {
                    slopes[pairs] = (a.milliseconds - b.milliseconds) / apart;
                    pairs += 1;
                }
            }
        }
        let at = depth as f64;
        if pairs == 0 {
            let deepest = samples.iter().map(|sample| sample.depth).fold(0.0, f64::max);
            let measured = median(rest);
            return Some(if at < deepest { measured * at / deepest } else { measured });
        }
        let slope = median(&mut slopes[..pairs]).max(0.0);
        for (rest, sample) in rest.iter_mut().zip(samples) {
            *rest = (*rest - slope * sample.depth).max(0.0);
        }
        Some(median(rest) + slope * at)
    }
}
