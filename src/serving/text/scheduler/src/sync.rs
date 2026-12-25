//! Locks and timed waits.

use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// Locks `mutex`, also after a panic: a panic ends the scheduler, and what the
/// lock protects only has to let the requests end.
pub fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

pub fn wait<'a, T>(condition: &Condvar, guard: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
    condition.wait(guard).unwrap_or_else(PoisonError::into_inner)
}

/// Waits until `ready` or the deadline; whether it is ready.
pub fn wait_until<'a, T>(
    condition: &Condvar,
    mut guard: MutexGuard<'a, T>,
    deadline: Instant,
    mut ready: impl FnMut(&T) -> bool,
) -> (MutexGuard<'a, T>, bool) {
    loop {
        if ready(&guard) {
            return (guard, true);
        }
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return (guard, false);
        }
        let (woken, timeout) =
            condition.wait_timeout(guard, left).unwrap_or_else(PoisonError::into_inner);
        guard = woken;
        if timeout.timed_out() {
            let ready = ready(&guard);
            return (guard, ready);
        }
    }
}

#[allow(clippy::cast_possible_truncation)]
pub fn milliseconds(duration: Duration) -> f64 {
    // 64 bits hold 584 years, and convert in one instruction.
    duration.as_nanos() as u64 as f64 / 1e6
}

/// Milliseconds since `start`.
pub fn elapsed_ms(start: Instant) -> f64 {
    milliseconds(Instant::now().saturating_duration_since(start))
}
