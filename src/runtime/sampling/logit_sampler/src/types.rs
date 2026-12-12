//! The `#[repr(C)]` values shared with `include/gufo/logit_sampler.h`.

use std::cmp::Ordering;

/// The numeric controls of `gufo::sampling::SamplingConfig`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GufoSamplingConfig {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub min_keep: usize,
    pub repeat_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
}

impl Default for GufoSamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            min_keep: 0,
            repeat_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
        }
    }
}

impl GufoSamplingConfig {
    /// `min(size, max(min_keep, 1))`: the fewest candidates a filter keeps.
    #[inline]
    pub fn minimum_kept(&self, size: usize) -> usize {
        size.min(self.min_keep.max(1))
    }
}

/// Unique token counts: repetition window and full generated response.
/// Penalty spans are sorted by token, with unique tokens.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GufoSamplingPenalty {
    pub token: u32,
    pub generated_count: u32,
    pub repeated: u32,
}

/// A token and its logit or probability.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GufoSamplingProbability {
    pub token: u32,
    pub value: f64,
}

/// A compact-target candidate: vocabulary ID and raw logit.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GufoSamplingCandidate {
    pub token: u32,
    pub value: f32,
}

/// A token and its log probability.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GufoSamplingLogprob {
    pub token: u32,
    pub logprob: f64,
}

/// Every outcome of a sampler call. `sampling.cpp` maps each failure to the
/// exception type and message of the public sampling API.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GufoSamplingStatus {
    Ok = 0,
    NoFiniteLogits = 1,
    NonFinitePenalty = 2,
    SoftmaxFailed = 3,
    EmptyDistribution = 4,
    FiltersRemovedEvery = 5,
    EmptyInput = 6,
    Malformed = 7,
    NoProbability = 8,
    SparseMalformed = 9,
    SparseInvalid = 10,
    TargetNonFinite = 11,
    TargetNoFinite = 12,
    LogprobSelection = 13,
    CompactToken = 14,
    OutOfMemory = 15,
    Internal = 16,
    MissingRng = 17,
}

/// A failed sampler call; never `GufoSamplingStatus::Ok`.
pub type Error = GufoSamplingStatus;
pub type Result<T> = std::result::Result<T, Error>;

/// The order of `IsBetterProbability`: larger value first, then smaller token.
/// Values are never NaN where it is used.
#[inline]
pub fn better(left: &GufoSamplingProbability, right: &GufoSamplingProbability) -> Ordering {
    if left.value == right.value {
        left.token.cmp(&right.token)
    } else if left.value > right.value {
        Ordering::Less
    } else {
        Ordering::Greater
    }
}

/// `std::max(a, b)`: `a` unless `a < b`.
#[inline]
pub fn std_max(a: f64, b: f64) -> f64 {
    if a < b { b } else { a }
}

/// `std::min(a, b)`: `a` unless `b < a`.
#[inline]
pub fn std_min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// A vector of `len` copies of `value`, or `OutOfMemory`.
pub fn filled<T: Clone>(len: usize, value: T) -> Result<Vec<T>> {
    let mut values = Vec::new();
    values.try_reserve_exact(len).map_err(|_| Error::OutOfMemory)?;
    values.resize(len, value);
    Ok(values)
}

/// An empty vector with room for `len` elements, or `OutOfMemory`.
pub fn with_capacity<T>(len: usize) -> Result<Vec<T>> {
    let mut values = Vec::new();
    values.try_reserve(len).map_err(|_| Error::OutOfMemory)?;
    Ok(values)
}

/// Receives entries in batches.
pub trait Sink {
    fn append(&mut self, entries: &[GufoSamplingProbability]) -> Result<()>;
}

#[cfg(test)]
impl Sink for Vec<GufoSamplingProbability> {
    fn append(&mut self, entries: &[GufoSamplingProbability]) -> Result<()> {
        self.extend_from_slice(entries);
        Ok(())
    }
}

/// A heap entry whose maximum is the worst candidate.
pub struct Worst(pub GufoSamplingProbability);

impl PartialEq for Worst {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Worst {}

impl PartialOrd for Worst {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Worst {
    fn cmp(&self, other: &Self) -> Ordering {
        better(&self.0, &other.0)
    }
}

/// Keeps the best `keep` entries, sorted by `better`, like `std::partial_sort`
/// followed by a resize. `better` is a total order, so the kept entries do
/// not depend on the selection algorithm. A few entries out of many go
/// through a bounded heap, as `std::partial_sort` does; most of them through
/// a selection.
pub fn partial_sort_truncate(
    entries: &mut Vec<GufoSamplingProbability>,
    keep: usize,
) -> Result<()> {
    if keep == 0 {
        entries.clear();
        return Ok(());
    }
    if keep < entries.len() {
        if keep <= entries.len() / 8 {
            let mut heap = std::collections::BinaryHeap::from(with_capacity::<Worst>(keep)?);
            heap.extend(entries[..keep].iter().map(|&entry| Worst(entry)));
            for &entry in &entries[keep..] {
                // Compare with the worst kept entry first; only a better
                // entry takes the mutable path that sifts it down.
                let worst = heap.peek().ok_or(Error::Internal)?;
                if better(&entry, &worst.0) == Ordering::Less {
                    *heap.peek_mut().ok_or(Error::Internal)? = Worst(entry);
                }
            }
            entries.clear();
            entries.extend(heap.into_vec().into_iter().map(|worst| worst.0));
        } else {
            entries.select_nth_unstable_by(keep, better);
            entries.truncate(keep);
        }
    }
    entries.sort_unstable_by(better);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oversized_reservations_fail_cleanly() {
        assert_eq!(with_capacity::<u64>(usize::MAX).err(), Some(Error::OutOfMemory));
        assert_eq!(filled(usize::MAX, 0u8).err(), Some(Error::OutOfMemory));
    }

    #[test]
    fn partial_sort_matches_a_full_sort() {
        let mut state = 11u64;
        let entries: Vec<_> = (0..2000)
            .map(|token| GufoSamplingProbability {
                token,
                value: (crate::rng::uniform(&mut state) * 16.0).floor(),
            })
            .collect();
        let mut sorted = entries.clone();
        sorted.sort_by(better);
        for keep in [0, 1, 20, 249, 250, 251, 1999, 2000, 3000] {
            let mut kept = entries.clone();
            partial_sort_truncate(&mut kept, keep).unwrap();
            assert_eq!(kept, sorted[..keep.min(sorted.len())], "keep {keep}");
        }
    }
}
