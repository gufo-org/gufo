//! The stall monitor. A device call that never returns blocks its thread, so
//! nothing on that thread can report it. This one only reads atomics; it never
//! touches the device or the scheduler's queues.

use crate::scheduler::Shared;
use crate::sync::{lock, wait_until};
use std::sync::atomic::Ordering;
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

/// Ends the monitor's wait.
#[derive(Default)]
pub struct Stop {
    stopped: Mutex<bool>,
    changed: Condvar,
}

impl Stop {
    pub fn stop(&self) {
        *lock(&self.stopped) = true;
        self.changed.notify_all();
    }

    /// Whether it stopped within `interval`.
    fn wait(&self, interval: Duration) -> bool {
        let deadline = Instant::now() + interval;
        wait_until(&self.changed, lock(&self.stopped), deadline, |stopped| *stopped).1
    }
}

pub fn monitor(shared: &Shared, timeout: Duration, stop: &Stop) {
    let millis = u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX);
    let interval = Duration::from_millis((millis / 4).clamp(1, 60_000));
    let mut seen = shared.common.progress.load(Ordering::Relaxed);
    // Stalled time is counted in wake-ups, not read from the clock, so a
    // process paused as a whole (SIGSTOP, a cgroup freeze) is credited one
    // interval for the pause however long it lasted.
    let mut stalled = Duration::ZERO;
    while !stop.wait(interval) {
        if shared.device_lost() {
            return;
        }
        let now = shared.common.progress.load(Ordering::Relaxed);
        if now != seen || !shared.loop_working.load(Ordering::Relaxed) {
            seen = now;
            stalled = Duration::ZERO;
            continue;
        }
        stalled += interval;
        if stalled >= timeout {
            shared.mark_device_lost(&format!("scheduler made no progress for {millis} ms"));
            return;
        }
    }
}
