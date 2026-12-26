//! Byte budgets shared by all requests.

use std::sync::atomic::{AtomicUsize, Ordering};

/// Adds `bytes` to `value` while `fits` allows it; the value before.
fn reserve(
    value: &AtomicUsize,
    bytes: usize,
    fits: impl Fn(usize) -> bool,
) -> Result<usize, usize> {
    let mut now = value.load(Ordering::Relaxed);
    while fits(now) {
        match value.compare_exchange_weak(now, now + bytes, Ordering::AcqRel, Ordering::Relaxed) {
            Ok(before) => return Ok(before),
            Err(seen) => now = seen,
        }
    }
    Err(now)
}

/// Output that clients have not read yet.
pub struct OutputBudget {
    limit: usize,
    buffered: AtomicUsize,
    high_water: AtomicUsize,
}

impl OutputBudget {
    pub fn new(limit: usize) -> Self {
        Self { limit, buffered: AtomicUsize::new(0), high_water: AtomicUsize::new(0) }
    }

    pub fn try_reserve(&self, bytes: usize) -> bool {
        let reserved =
            reserve(&self.buffered, bytes, |now| bytes <= self.limit.saturating_sub(now));
        if let Ok(before) = reserved {
            self.high_water.fetch_max(before + bytes, Ordering::Relaxed);
        }
        reserved.is_ok()
    }

    pub fn release(&self, bytes: usize) {
        if bytes > 0 {
            self.buffered.fetch_sub(bytes, Ordering::AcqRel);
        }
    }

    pub fn limit(&self) -> usize {
        self.limit
    }

    pub fn buffered(&self) -> usize {
        self.buffered.load(Ordering::Relaxed)
    }

    pub fn high_water(&self) -> usize {
        self.high_water.load(Ordering::Relaxed)
    }
}

/// Prompt state bytes promised to requests that have not finished, so queued
/// work cannot overcommit the host before the prefill that commits the pages.
#[derive(Default)]
pub struct PromptBudget {
    reserved: AtomicUsize,
}

impl PromptBudget {
    /// Reserves `bytes` of `budget`, or returns what remains of it. At least
    /// `outstanding` counts as reserved: a request can commit its rows and
    /// return its promise after the caller sampled the host's free memory.
    pub fn try_reserve(
        &self,
        bytes: usize,
        budget: usize,
        outstanding: usize,
    ) -> Result<(), usize> {
        let remaining = |now: usize| budget.saturating_sub(now.max(outstanding));
        reserve(&self.reserved, bytes, |now| bytes <= remaining(now)).map(drop).map_err(remaining)
    }

    pub fn release(&self, bytes: usize) {
        if bytes > 0 {
            self.reserved.fetch_sub(bytes, Ordering::AcqRel);
        }
    }

    pub fn reserved(&self) -> usize {
        self.reserved.load(Ordering::Acquire)
    }
}
