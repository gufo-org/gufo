//! Turns at one end of a connection: callers use it one at a time, in the
//! order they came, without a lock held while they wait on the network.

use std::collections::VecDeque;
use std::ops::{Deref, DerefMut};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

struct State<T> {
    /// Away while a caller has its turn.
    value: Option<T>,
    /// Who waits, first come first. Each has its own condition, so a turn
    /// that ends wakes only the next caller.
    waiting: VecDeque<Arc<Condvar>>,
    closed: bool,
}

pub struct Turns<T> {
    state: Mutex<State<T>>,
}

/// The turns were closed, before or while the caller waited.
#[derive(Debug, PartialEq, Eq)]
pub struct Closed;

impl<T> Turns<T> {
    pub fn new(value: T) -> Self {
        let state = State { value: Some(value), waiting: VecDeque::new(), closed: false };
        Self { state: Mutex::new(state) }
    }

    /// Never held over anything that waits, so a poisoned state is whole.
    fn state(&self) -> MutexGuard<'_, State<T>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Waits for the caller's turn; `close` ends every wait at once.
    pub fn take(&self) -> std::result::Result<Turn<'_, T>, Closed> {
        let mut state = self.state();
        if state.closed {
            return Err(Closed);
        }
        if state.waiting.is_empty()
            && let Some(value) = state.value.take()
        {
            return Ok(Turn { turns: self, value: Some(value) });
        }
        let ready = Arc::new(Condvar::new());
        state.waiting.push_back(Arc::clone(&ready));
        loop {
            state = ready.wait(state).unwrap_or_else(PoisonError::into_inner);
            if state.closed {
                return Err(Closed);
            }
            if state.waiting.front().is_some_and(|first| Arc::ptr_eq(first, &ready))
                && let Some(value) = state.value.take()
            {
                state.waiting.pop_front();
                return Ok(Turn { turns: self, value: Some(value) });
            }
        }
    }

    /// Refuses every later turn and ends every wait. The caller whose turn it
    /// is keeps it: what it waits on must be ended separately.
    pub fn close(&self) {
        let mut state = self.state();
        state.closed = true;
        for waiting in state.waiting.drain(..) {
            waiting.notify_one();
        }
    }

    /// The caller whose turn it is and those waiting.
    #[cfg(test)]
    pub fn callers(&self) -> usize {
        let state = self.state();
        state.waiting.len() + usize::from(state.value.is_none())
    }
}

/// One caller's turn; it ends when dropped.
pub struct Turn<'a, T> {
    turns: &'a Turns<T>,
    /// Always there until the turn ends.
    value: Option<T>,
}

impl<T> std::fmt::Debug for Turn<'_, T> {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        out.write_str("Turn")
    }
}

impl<T> Deref for Turn<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        self.value.as_ref().expect("a turn holds its value")
    }
}

impl<T> DerefMut for Turn<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        self.value.as_mut().expect("a turn holds its value")
    }
}

impl<T> Drop for Turn<'_, T> {
    fn drop(&mut self) {
        let mut state = self.turns.state();
        state.value = self.value.take();
        if let Some(next) = state.waiting.front() {
            next.notify_one();
        }
    }
}
