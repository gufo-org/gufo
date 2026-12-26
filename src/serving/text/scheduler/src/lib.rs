//! The text scheduler: which request runs next, and what its client sees.
//!
//! Requests wait in per-client queues (`queue`), are admitted to a session
//! (`admit`) and then run on one worker thread (`worker`), one work unit at a
//! time: a prompt pass (`prefill`) or a decode step (`decode`). Their text
//! reaches the client through an output channel (`output`). Everything that
//! touches a model or the cache is C++ behind `host`.

#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod abi;
mod admit;
mod budget;
mod decode;
#[cfg(test)]
mod fault_tests;
mod ffi;
mod finish;
mod groups;
mod host;
mod log;
mod metrics;
mod output;
mod policy;
#[cfg(test)]
mod policy_tests;
mod prefill;
mod prefill_rate;
mod queue;
mod request;
mod scheduler;
mod stall;
mod state;
mod stops;
mod sync;
#[cfg(test)]
mod tests;
mod worker;
