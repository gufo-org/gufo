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
#[cfg(test)]
mod metrics_tests;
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
#[cfg(feature = "test-interface")]
mod testing;
#[cfg(test)]
mod tests;
mod worker;

pub use abi::*;
pub use host::{Host, Lane, Logprobs, Settings};
pub use metrics::{Gauges, PromptStateGauges, SharedStateGauges, TextMetrics};
pub use output::{Consumer, End, Event, Piece, Progress};
pub use request::{Phase, Request, RequestOptions};
pub use scheduler::{PromptMemory, Scheduler, Submission};
pub use stops::StopFilter;
