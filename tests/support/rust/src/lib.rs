//! What the tests of several crates share. Only `[dev-dependencies]` name this
//! crate, which `tools/ci/check-rust-workspace.py` checks, so none of it
//! ships. Every helper panics when it fails, which fails the test.
//!
//! - `TempDir`: a directory of its own, removed when dropped.
//! - `Server`: a loopback HTTP or HTTPS origin or proxy that keeps the requests
//!   it got.
//! - `Client`: a connection to a server under test, reply by reply.
//! - `golden`: comparison with a recorded file, and its explicit update.

#![forbid(unsafe_code)]

mod client;
mod golden;
mod message;
mod server;
mod temp;
#[cfg(test)]
mod tests;

pub use client::{Client, events};
pub use golden::golden;
pub use message::{Headers, Reply, Request, reply};
pub use server::{CA, Server};
pub use temp::TempDir;

use std::time::Duration;

/// Longer than any step of a test takes. Reaching it is a failure, so no test
/// may expect it.
pub const LONG: Duration = Duration::from_secs(20);
