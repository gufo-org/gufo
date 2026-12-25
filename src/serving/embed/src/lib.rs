//! The embedding and rerank services of `gufo serve`: readiness, the names a
//! server answers to, the flow of one request with its result checks, the
//! device-loss latch, metrics, checkpoint prompts and the launch.
//!
//! The model runner stays in C++, and so do a request's inputs and vectors:
//! the service asks a [`Request`] to run and reads the [`Report`] in place.
//! Queueing and batching across requests happen inside the runner, so the
//! service has no thread, queue or lock of its own. `include/gufo/embed.h`
//! is the C interface, for tests, and `cpp/` opens the runners. The serve
//! command owns the service it starts.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod capability;
mod check;
mod ffi;
mod launch;
mod metrics;
mod prompts;
mod request;
mod service;

pub use capability::Capability;
pub use ffi::GufoEmbedService;
pub use launch::{LaunchConfig, launch};
pub use prompts::Prompts;
pub use request::{Outcome, Parts, Raised, Report, Request, RunnerOutcome};
pub use service::Service;

#[cfg(test)]
mod tests;
