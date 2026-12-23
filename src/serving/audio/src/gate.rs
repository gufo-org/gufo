//! One request at a time, in the order they came.

use crate::request::Raised;
use std::collections::VecDeque;
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

/// Requests that may wait behind the running one.
const WAITING: usize = 16;
/// How often a waiting request asks whether its client left.
const POLL: Duration = Duration::from_millis(10);

/// Admits one request to the model; a bounded number of others wait.
#[derive(Default)]
pub struct Gate {
    line: Mutex<Line>,
    moved: Condvar,
}

#[derive(Default)]
struct Line {
    busy: bool,
    waiting: VecDeque<u64>,
    last_ticket: u64,
}

/// Why a request did not get its turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    Full,
    Cancelled,
}

impl Refusal {
    pub fn reason(self) -> &'static str {
        match self {
            Self::Full => "audio request queue is full",
            Self::Cancelled => "audio request cancelled while queued",
        }
    }
}

/// The model, until dropped.
pub struct Turn<'a>(&'a Gate);

/// A place in the line, given up when dropped.
struct Place<'a> {
    gate: &'a Gate,
    ticket: u64,
}

impl Gate {
    fn line(&self) -> MutexGuard<'_, Line> {
        self.line.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Wakes the waiting requests after a change to `line`. Nobody waiting
    /// saves the system call.
    fn moved(&self, line: MutexGuard<'_, Line>) {
        let waiting = !line.waiting.is_empty();
        drop(line);
        if waiting {
            self.moved.notify_all();
        }
    }

    /// Waits for the model. `cancelled` runs without a lock, while the request
    /// waits and once it has the turn: what ended the request before it may
    /// have cancelled this one too.
    pub fn enter(
        &self,
        cancelled: impl Fn() -> Result<bool, Raised>,
    ) -> Result<Result<Turn<'_>, Refusal>, Raised> {
        let place = {
            let mut line = self.line();
            if line.waiting.len() >= WAITING {
                return Ok(Err(Refusal::Full));
            }
            line.last_ticket += 1;
            let ticket = line.last_ticket;
            line.waiting.push_back(ticket);
            Place { gate: self, ticket }
        };
        loop {
            let turn = self.take(place.ticket);
            if cancelled()? {
                return Ok(Err(Refusal::Cancelled));
            }
            if let Some(turn) = turn {
                return Ok(Ok(turn));
            }
            let line = self.line();
            // A place that moved up since the attempt above is taken at once:
            // only a change after this lock was taken has to wake the wait.
            if !line.is_next(place.ticket) {
                drop(self.moved.wait_timeout(line, POLL).unwrap_or_else(PoisonError::into_inner));
            }
        }
    }

    fn take(&self, ticket: u64) -> Option<Turn<'_>> {
        let mut line = self.line();
        line.is_next(ticket).then(|| {
            line.busy = true;
            line.waiting.pop_front();
            Turn(self)
        })
    }
}

impl Line {
    fn is_next(&self, ticket: u64) -> bool {
        !self.busy && self.waiting.front() == Some(&ticket)
    }
}

impl Drop for Place<'_> {
    fn drop(&mut self) {
        let mut line = self.gate.line();
        line.waiting.retain(|&ticket| ticket != self.ticket);
        self.gate.moved(line);
    }
}

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        let mut line = self.0.line();
        line.busy = false;
        self.0.moved(line);
    }
}
