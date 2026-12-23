//! One generation at a time.

use crate::generate::Raised;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

/// How often a waiting request asks whether its client left.
const POLL: Duration = Duration::from_millis(20);

/// Admits one request to the model; the others wait.
#[derive(Default)]
pub struct Gate {
    busy: Mutex<bool>,
    free: Condvar,
    pending: AtomicUsize,
}

/// The model, until dropped.
pub struct Turn<'a>(&'a Gate);

/// A request that counts as pending until dropped.
pub struct Waiter<'a>(&'a Gate);

impl Gate {
    /// Requests that wait for the model or hold it.
    pub fn pending(&self) -> usize {
        self.pending.load(Ordering::Relaxed)
    }

    pub fn arrive(&self) -> Waiter<'_> {
        self.pending.fetch_add(1, Ordering::Relaxed);
        Waiter(self)
    }

    fn busy(&self) -> MutexGuard<'_, bool> {
        self.busy.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl<'a> Waiter<'a> {
    /// Waits for the model; `None` once `cancelled`, which runs without a
    /// lock.
    pub fn enter(
        &self,
        cancelled: impl Fn() -> Result<bool, Raised>,
    ) -> Result<Option<Turn<'a>>, Raised> {
        let gate = self.0;
        loop {
            let (mut busy, _) = gate
                .free
                .wait_timeout_while(gate.busy(), POLL, |busy| *busy)
                .unwrap_or_else(PoisonError::into_inner);
            if !std::mem::replace(&mut *busy, true) {
                break;
            }
            drop(busy);
            if cancelled()? {
                return Ok(None);
            }
        }
        let turn = Turn(gate);
        Ok(if cancelled()? { None } else { Some(turn) })
    }
}

impl Drop for Waiter<'_> {
    fn drop(&mut self) {
        self.0.pending.fetch_sub(1, Ordering::Relaxed);
    }
}

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        *self.0.busy() = false;
        self.0.free.notify_one();
    }
}
