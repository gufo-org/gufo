//! Which decoders share a pass, and in what turn.

use crate::host::Host;
use crate::request::Job;
use std::collections::VecDeque;

/// Which rows may share a decode pass. While every resident runs the first
/// one's adapters no pass is mixed, so image and text rows share one, as
/// without a mixed pass.
pub struct Groups<'a> {
    host: &'a Host,
    one_selection: bool,
}

impl<'a> Groups<'a> {
    pub fn new<'j>(
        host: &'a Host,
        first: &Job,
        mut residents: impl Iterator<Item = &'j Box<Job>>,
    ) -> Self {
        let one_selection = residents.all(|job| host.same_adapters(first.lane(), job.lane()));
        Self { host, one_selection }
    }

    pub fn compatible(&self, a: &Job, b: &Job) -> bool {
        self.one_selection || self.host.same_decode_group(a.lane(), b.lane())
    }

    pub fn same_selection(&self, a: &Job, b: &Job) -> bool {
        self.compatible(a, b) && self.host.same_adapters(a.lane(), b.lane())
    }
}

/// Removes stopped rows among the first `scan` without moving the boundary
/// between the `remaining` unserved rows and their successors. A round between
/// layer groups polls only its unserved rows.
pub fn retire_stopped<T>(
    rows: &mut VecDeque<T>,
    remaining: &mut usize,
    scan: usize,
    mut stopped: impl FnMut(&mut T) -> bool,
) {
    let unserved = *remaining;
    let mut index = 0;
    rows.retain_mut(|row| {
        let at = index;
        index += 1;
        if at >= scan || !stopped(row) {
            return true;
        }
        if at < unserved {
            *remaining = remaining.saturating_sub(1);
        }
        false
    });
}

/// Takes the next batch: the first eligible row and up to `limit` rows that
/// may share its pass, as many as `width` allows for their number. Surviving
/// decoders rejoin at the back; each round stays within its `remaining`
/// unserved rows, even when a compatible row that had its turn is next to
/// them.
pub fn take_compatible<T>(
    rows: &mut VecDeque<T>,
    remaining: &mut usize,
    limit: usize,
    eligible: impl Fn(&T) -> bool,
    compatible: impl Fn(&T, &T) -> bool,
    width: impl Fn(usize) -> usize,
) -> Vec<T> {
    if *remaining == 0 {
        *remaining = rows.len();
    }
    let boundary = (*remaining).min(rows.len());
    let unserved = rows.iter().take(boundary).position(&eligible);
    // A newly due arrival may run before a previously eligible row. Its turn
    // does not take one of the unserved.
    let (first, end) = match unserved {
        Some(first) => (first, boundary),
        None => {
            let late = rows.iter().skip(boundary).position(&eligible);
            (late.map_or(0, |at| boundary + at), rows.len())
        }
    };
    let Some(anchor) = rows.get(first) else { return Vec::new() };
    let mut chosen: Vec<usize> = (first..end)
        .filter(|&at| at == first || (eligible(&rows[at]) && compatible(anchor, &rows[at])))
        .collect();
    chosen.truncate(limit.min(width(chosen.len())).max(1));
    let mut batch = Vec::with_capacity(chosen.len());
    // Each removal shifts the rows behind it by one.
    for (taken, at) in chosen.into_iter().enumerate() {
        batch.extend(rows.remove(at - taken));
    }
    if unserved.is_some() {
        *remaining = remaining.saturating_sub(batch.len());
    }
    batch
}
