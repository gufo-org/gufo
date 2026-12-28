//! The decision service of `gufo serve decision` and `gufo decide`: the
//! names a server answers to, one request (or one batch) at a time over the
//! one loaded model, and the launch.
//!
//! The model runner, the JSON requests and the answers stay in C++.
//! `include/gufo/decision.h` is the C interface, for tests, and `cpp/` opens
//! the runner. The command that runs it owns the service.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod batches;
mod ffi;
mod launch;
mod service;

pub use batches::{Batches, Outcome};
pub use ffi::{GufoDecisionService, loaded_context};
pub use launch::{LaunchConfig, launch};
pub use service::{Reply, RequestHandle, Service};

#[cfg(test)]
mod tests;
