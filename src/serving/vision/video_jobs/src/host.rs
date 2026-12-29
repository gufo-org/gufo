//! What the service asks of its host, which keeps the model: the clock, job
//! IDs, the provider's answers, the generation itself and logging. Each
//! job's prompt and parameters stay with the host as its payload.

use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogLevel {
    Info,
    Error,
}

/// Where a generation writes.
#[derive(Debug, Clone, Copy)]
pub struct Generation<'a> {
    pub output_path: &'a Path,
    /// The frames a development job selects go here; `None` for a video.
    pub frames_directory: Option<&'a Path>,
    pub first_frame_path: Option<&'a Path>,
    pub last_frame_path: Option<&'a Path>,
    /// The request's references, in its order.
    pub reference_paths: &'a [PathBuf],
}

/// What a running generation reports, from any thread.
pub trait Signals: Sync {
    fn progress(&self, phase: &str, completed: i32, total: i32);
    fn cancelled(&self) -> bool;
}

/// The host could not answer: its callback failed (a C++ exception, or
/// memory ran out handing the answer over). Nothing that depends on the
/// answer may change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostFailed;

/// What a generation that succeeded hands back.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Telemetry {
    Report(Vec<u8>),
    /// The host could not hand its telemetry over.
    Unavailable,
}

pub trait Host: Send + Sync + 'static {
    /// A job's prompt and parameters. Dropping it wipes the prompt.
    type Payload: Send;

    /// Seconds since the Unix epoch.
    fn now(&self) -> Result<i64, HostFailed>;
    /// A new job ID; the service checks its form.
    fn new_id(&self) -> Result<Vec<u8>, HostFailed>;
    /// The frames a requested duration generates, or `None` when the
    /// provider does not support the duration.
    fn duration_frames(&self, seconds: &str) -> Result<Option<i32>, HostFailed>;
    /// The job's parameters report, `parameters.json`.
    fn parameters_json(&self, payload: &Self::Payload) -> Result<Vec<u8>, HostFailed>;
    /// Why the model cannot follow the references at `paths`; `None` when it
    /// can. Empty `seconds` become the length of their sound, whose frames the
    /// payload's parameters then have.
    fn check_references(
        &self,
        payload: &mut Self::Payload,
        paths: &[PathBuf],
        seconds: &mut String,
    ) -> Result<Option<String>, HostFailed>;
    /// Generates the job's output, or fails with an error. The prompt is
    /// not needed afterwards.
    fn generate(
        &self,
        payload: &mut Self::Payload,
        generation: &Generation<'_>,
        signals: &dyn Signals,
    ) -> Result<Telemetry, String>;
    /// `memory`: append the process memory status.
    fn log(&self, level: LogLevel, text: &str, memory: bool);
}
