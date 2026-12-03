//! Row-sized buffers reused across rows on each thread: the block maxima,
//! their sorted copy, `select_row`'s candidates and the top-k histogram.
//! Smaller per-call vectors still allocate. Each sampling thread keeps at
//! most one of each, sized by the largest row it saw (about 2.4 MB of
//! candidates and a 256 KiB histogram for a 152k vocabulary). A buffer is
//! taken for one use and given back; a nested use (none exists) would get a
//! fresh one.

use std::cell::RefCell;

use crate::types::GufoSamplingProbability;

/// Bins of the top-k threshold histogram: the leading 16 bits of a float.
pub const HISTOGRAM_BINS: usize = 1 << 16;

pub type Histogram = Box<[u32; HISTOGRAM_BINS]>;

#[derive(Default)]
struct Spare {
    block_max: Vec<f64>,
    scalar_block: Vec<bool>,
    maxima: Vec<f64>,
    candidates: Vec<GufoSamplingProbability>,
    histogram: Option<Histogram>,
}

thread_local! {
    static SPARE: RefCell<Spare> = RefCell::new(Spare::default());
}

fn with<T>(use_spare: impl FnOnce(&mut Spare) -> T) -> Option<T> {
    SPARE
        .try_with(|spare| spare.try_borrow_mut().ok().map(|mut spare| use_spare(&mut spare)))
        .ok()?
}

macro_rules! buffer {
    ($take:ident, $give:ident, $field:ident, $type:ty) => {
        /// An empty buffer that keeps its capacity from earlier rows.
        pub fn $take() -> $type {
            let mut buffer = with(|spare| std::mem::take(&mut spare.$field)).unwrap_or_default();
            buffer.clear();
            buffer
        }

        /// Returns a buffer for the next row.
        pub fn $give(buffer: $type) {
            with(|spare| spare.$field = buffer);
        }
    };
}

buffer!(take_block_max, give_block_max, block_max, Vec<f64>);
buffer!(take_scalar_block, give_scalar_block, scalar_block, Vec<bool>);
buffer!(take_maxima, give_maxima, maxima, Vec<f64>);
buffer!(take_candidates, give_candidates, candidates, Vec<GufoSamplingProbability>);

/// The histogram of an earlier row, not cleared, if there is one.
pub fn take_histogram() -> Option<Histogram> {
    with(|spare| spare.histogram.take()).flatten()
}

pub fn give_histogram(histogram: Histogram) {
    with(|spare| spare.histogram = Some(histogram));
}
