//! The service around one loaded model.

use gufo_serve_host::ServedNames;
use std::sync::{Mutex, PoisonError};

pub struct Service {
    names: ServedNames,
    /// Held by the request that runs: a runner takes one at a time.
    turn: Mutex<()>,
}

impl Service {
    /// `runner_name` is the primary name of a server that was given none.
    pub fn new(mut names: ServedNames, runner_name: Vec<u8>) -> Self {
        if names.primary.is_empty() {
            names.primary = runner_name;
        }
        Self { names, turn: Mutex::new(()) }
    }

    pub fn names(&self) -> &ServedNames {
        &self.names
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
