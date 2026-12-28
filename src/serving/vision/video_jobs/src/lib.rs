//! The MiniMax H3 video job service of `gufo serve video`: admission against
//! the requested output, a bounded queue with one worker, job statuses,
//! cancellation and deletion, expiry after the artifact TTL, recovery of
//! completed jobs at startup, and the job directories with their path checks.
//! Also the launch.
//! The host keeps the model ([`Host`]): it runs the generation, answers for
//! the provider and owns each job's prompt and parameters.
//! `include/gufo/video_jobs.h` is the C interface; `cpp/` has the C++ model.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

mod ffi;
mod host;
mod launch;
mod model;
mod os;
mod provider;
mod service;
mod snapshot;
mod storage;
mod worker;

pub use ffi::{
    GufoVideoJobGeneration, GufoVideoJobLogLevel, GufoVideoJobs, GufoVideoJobsBytes,
    GufoVideoJobsBytesFn, GufoVideoJobsHost, GufoVideoJobsOptions, GufoVideoParametersFn,
    GufoVideoProvider, Job, gufo_video_jobs_free, gufo_video_jobs_new, serve,
};
pub use host::{Generation, Host, HostFailed, LogLevel, Signals, Telemetry};
pub use launch::LaunchConfig;
pub use model::{MODELS, Output, Parameters, TURBO_MODELS, is_h3_model, is_turbo_preset};
pub use provider::{Provider, Raised};
pub use service::{Content, Options, Refusal, Refused, Request, Service};
pub use snapshot::{Snapshot, Status};

#[cfg(test)]
mod tests;
