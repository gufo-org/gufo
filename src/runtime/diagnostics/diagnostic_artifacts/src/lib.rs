//! What `gufo diagnose` writes to files and reads back: the reports of the
//! bandwidth and the allocation benchmark, and the validator of artifacts.
//! The CPU paths are measured here; HIP's come from the host.
#![forbid(unsafe_code)]

pub mod allocation;
pub mod bandwidth;
mod format;
mod statistics;
pub mod validator;

pub const SCHEMA: &str = "1.0.0";

#[cfg(test)]
mod tests;
