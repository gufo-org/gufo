//! The MiniMax H3 video job service of `gufo serve video`: admission against
//! the requested output, a bounded queue with one worker, job statuses,
//! cancellation and deletion, expiry after the artifact TTL, recovery of
//! completed jobs at startup, and the job directories with their path checks.
//! Also the launch.
//! The host keeps the model ([`Host`]): it runs the generation and owns each
//! job's prompt and parameters. `include/gufo/video_jobs.h` is the C
//! interface; `cpp/video_jobs.hpp` is the C++ service on top of it.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod ffi;
mod host;
mod launch;
mod model;
mod os;
mod service;
mod snapshot;
mod storage;
mod worker;

pub use ffi::{
    GufoVideoJobDuration, GufoVideoJobGeneration, GufoVideoJobLogLevel, GufoVideoJobs,
    GufoVideoJobsBytesFn, GufoVideoJobsHost, GufoVideoJobsOptions, Job, gufo_video_jobs_free,
    gufo_video_jobs_new,
};
pub use host::{Generation, Host, HostFailed, LogLevel, Signals, Telemetry};
pub use launch::{LaunchConfig, launch};
pub use model::{Output, Parameters, is_h3_model};
pub use service::{Content, Options, Refusal, Refused, Request, Service};
pub use snapshot::{Snapshot, Status};

#[cfg(test)]
mod tests;
