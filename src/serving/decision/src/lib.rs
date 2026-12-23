//! The decision service of `gufo serve decision` and `gufo decide`: the
//! names a server answers to, one request at a time over the one loaded
//! model, and the launch.
//!
//! The model runner, the JSON requests and the answers stay in C++.
//! `include/gufo/decision.h` is the C interface and `cpp/` the C++ side.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod ffi;
mod launch;
mod service;

pub use ffi::GufoDecisionService;
pub use launch::{LaunchConfig, launch};
pub use service::Service;

#[cfg(test)]
mod tests;
