//! A few threads that share one element-wise pass over a logit row with the
//! caller. Every element is computed by the same code as in a serial pass,
//! so the values do not depend on who computes them. The caller starts at
//! once and the workers take chunks as they wake (they sleep between rows);
//! one row at a time, a second caller runs its pass alone.

use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, TryLockError};

const CHUNK: usize = 8192;

/// The job of the open row, with its borrow erased; see `RowWorkers::run`.
#[derive(Clone, Copy)]
struct Job(&'static (dyn Fn() + Sync));

#[derive(Default)]
struct State {
    job: Option<Job>,
    active: usize,
    generation: u64,
    open: bool,
}

#[derive(Default)]
struct Shared {
    state: Mutex<State>,
    wake: Condvar,
    done: Condvar,
    panicked: AtomicBool,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        // Jobs run outside the lock, so it is never poisoned by them.
        self.state.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn work(&self) {
        let mut seen = 0;
        let mut state = self.lock();
        loop {
            while state.generation == seen {
                state = self.wake.wait(state).unwrap_or_else(|poisoned| poisoned.into_inner());
            }
            seen = state.generation;
            let job = match state.job {
                Some(job) if state.open => job,
                _ => continue,
            };
            state.active += 1;
            drop(state);
            if catch_unwind(AssertUnwindSafe(job.0)).is_err() {
                self.panicked.store(true, Ordering::Relaxed);
            }
            state = self.lock();
            state.active -= 1;
            if state.active == 0 {
                self.done.notify_one();
            }
        }
    }
}

pub struct RowWorkers {
    owner: Mutex<()>,
    shared: Arc<Shared>,
    threads: usize,
}

/// The chunk cursor, on its own cache lines: every chunk taken writes it.
#[repr(align(128))]
struct Cursor(AtomicUsize);

impl RowWorkers {
    pub fn get() -> &'static RowWorkers {
        static WORKERS: OnceLock<RowWorkers> = OnceLock::new();
        WORKERS.get_or_init(RowWorkers::new)
    }

    fn new() -> Self {
        let cores = std::thread::available_parallelism().map_or(1, |cores| cores.get());
        let count = match cores {
            16.. => 7,
            8.. => 3,
            4.. => 1,
            _ => 0,
        };
        let shared = Arc::new(Shared::default());
        let mut threads = 0;
        for _ in 0..count {
            let worker = Arc::clone(&shared);
            let spawned = std::thread::Builder::new()
                .name("gufo-sampling".into())
                .spawn(move || worker.work());
            threads += usize::from(spawned.is_ok());
        }
        Self { owner: Mutex::new(()), shared, threads }
    }

    /// `body(first, end)` over `[0, size)` in disjoint chunks.
    pub fn run(&self, size: usize, body: &(dyn Fn(usize, usize) + Sync)) {
        let owner = match self.owner.try_lock() {
            Ok(owner) => Some(owner),
            Err(TryLockError::Poisoned(poisoned)) => Some(poisoned.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        };
        if owner.is_none() || self.threads == 0 || size < 2 * CHUNK {
            body(0, size);
            return;
        }
        let next = Cursor(AtomicUsize::new(0));
        let share = || {
            loop {
                let first = next.0.fetch_add(CHUNK, Ordering::Relaxed);
                if first >= size {
                    return;
                }
                body(first, size.min(first + CHUNK));
            }
        };
        let job: &(dyn Fn() + Sync) = &share;
        self.shared.panicked.store(false, Ordering::Relaxed);
        {
            let mut state = self.shared.lock();
            state.job = Some(Job(erase(job)));
            state.open = true;
            state.generation += 1;
        }
        self.shared.wake.notify_all();
        let caller = catch_unwind(AssertUnwindSafe(share));
        // Workers that wake from here on find the row closed; the job may
        // not outlive this call, so wait for every worker that took it.
        let mut state = self.shared.lock();
        state.open = false;
        while state.active != 0 {
            state = self.shared.done.wait(state).unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        state.job = None;
        drop(state);
        if let Err(panic) = caller {
            resume_unwind(panic);
        }
        assert!(!self.shared.panicked.load(Ordering::Relaxed), "a row worker panicked");
    }
}

/// Erases the job's borrow so the worker threads can hold it.
#[allow(unsafe_code)]
fn erase<'a>(job: &'a (dyn Fn() + Sync + 'a)) -> &'static (dyn Fn() + Sync) {
    // SAFETY: `run` is the only caller. It clears the job and waits, with the
    // row closed, until no worker runs it before returning or unwinding, so
    // the reference is never used after the borrow ends.
    unsafe { std::mem::transmute::<&'a (dyn Fn() + Sync + 'a), &'static (dyn Fn() + Sync)>(job) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    #[test]
    fn every_element_runs_once() {
        for size in [0, 1, CHUNK, 2 * CHUNK, 5 * CHUNK + 17] {
            let counts: Vec<AtomicU64> = (0..size).map(|_| AtomicU64::new(0)).collect();
            RowWorkers::get().run(size, &|first, end| {
                for count in &counts[first..end] {
                    count.fetch_add(1, Ordering::Relaxed);
                }
            });
            assert!(counts.iter().all(|count| count.load(Ordering::Relaxed) == 1));
        }
    }
}
