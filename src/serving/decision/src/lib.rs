//! The decision service of `gufo serve decision` and `gufo decide`: the
//! names a server answers to, one request at a time over the one loaded
//! model, and the launch.
//!
//! The model runner, the JSON requests and the answers stay in C++.
//! `include/gufo/decision.h` is the C interface, for tests, and `cpp/` opens
//! the runner. The command that runs it owns the service.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod ffi;
mod launch;
mod service;

pub use ffi::{GufoDecisionService, loaded_context};
pub use launch::{LaunchConfig, launch};
pub use service::Service;

#[cfg(test)]
mod tests;
