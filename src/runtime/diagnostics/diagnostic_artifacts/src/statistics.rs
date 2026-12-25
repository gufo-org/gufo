//! The numbers both benchmarks give for their samples.

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Statistics {
    pub(crate) median: f64,
    pub(crate) p95: f64,
    pub(crate) minimum: f64,
    pub(crate) maximum: f64,
}

impl Statistics {
    /// Zeros without samples.
    pub(crate) fn of(samples: &[f64]) -> Self {
        let mut sorted = samples.to_vec();
        sorted.sort_by(f64::total_cmp);
        let (Some(&minimum), Some(&maximum)) = (sorted.first(), sorted.last()) else {
            return Self::default();
        };
        let count = sorted.len();
        let median = if count.is_multiple_of(2) {
            f64::midpoint(sorted[count / 2 - 1], sorted[count / 2])
        } else {
            sorted[count / 2]
        };
        // The smallest sample that 95 percent do not exceed.
        let p95 = sorted[(count * 95).div_ceil(100) - 1];
        Self { median, p95, minimum, maximum }
    }
}
