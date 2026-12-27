//! The service around one loaded model.

use crate::batches::Batches;
use gufo_serve_host::ServedNames;
use std::ffi::c_void;
use std::sync::{Mutex, PoisonError};

/// A parsed request of the runner. Its owner keeps it alive until the queue
/// gives the request back.
#[derive(Clone, Copy)]
pub struct RequestHandle(pub *const c_void);

// SAFETY: the runner may read a request from any thread, and only the thread
// that leads its batch does.
#[allow(unsafe_code)]
unsafe impl Send for RequestHandle {}
// SAFETY: as for `Send`; nothing changes through the handle.
#[allow(unsafe_code)]
unsafe impl Sync for RequestHandle {}

/// The outcome of a request and its text.
pub type Reply = (i32, Vec<u8>);

pub struct Service {
    names: ServedNames,
    /// Held by the request that runs: a runner takes one at a time.
    turn: Mutex<()>,
    /// The requests of a runner that takes several, instead of `turn`.
    batches: Batches<RequestHandle, Reply>,
}

impl Service {
    /// `runner_name` is the primary name of a server that was given none.
    pub fn new(mut names: ServedNames, runner_name: Vec<u8>) -> Self {
        if names.primary.is_empty() {
            names.primary = runner_name;
        }
        Self { names, turn: Mutex::new(()), batches: Batches::default() }
    }

    pub fn names(&self) -> &ServedNames {
        &self.names
    }

    /// The queue of a runner that answers several requests in one call.
    pub fn batches(&self) -> &Batches<RequestHandle, Reply> {
        &self.batches
    }

    /// Calls `decide` once no other request runs.
    pub fn run<T>(&self, decide: impl FnOnce() -> T) -> T {
        // The lock guards no data that a panic could leave broken.
        let _turn = self.turn.lock().unwrap_or_else(PoisonError::into_inner);
        decide()
    }

    /// As `run`, but skips a request that is `cancelled` when its turn comes.
    pub fn run_unless<T>(
        &self,
        cancelled: impl FnOnce() -> bool,
        decide: impl FnOnce() -> T,
    ) -> Option<T> {
        self.run(|| (!cancelled()).then(decide))
    }
}
