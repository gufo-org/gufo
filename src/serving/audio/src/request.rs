//! One request as the service sees it: the caller's cancellation and the
//! model runner behind one call.

/// A callback of the request failed. The caller knows why and says so once
/// the service returns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Raised;

/// What the runner answered.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Report {
    pub ok: bool,
    /// A failed transcription rejected its audio or its options.
    pub invalid: bool,
    /// The caller keeps a result; the fields below describe it.
    pub has_result: bool,
    /// Time blocked behind other requests; negative when not reported.
    pub queue_ms: f64,
    /// The runner's own time, its queue wait included; 0 when not reported.
    pub total_ms: f64,
    pub audio_samples: u64,
    pub sample_rate: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    Ok,
    /// The runner failed; the caller keeps its reason.
    Failed,
    /// The service cannot run requests.
    NotReady,
    /// The request did not get its turn.
    Refused,
    /// The runner's audio is not at the rate the service announced.
    InvalidResult,
    /// A callback of the request failed.
    Raised,
}

pub trait Request {
    /// Whether the caller gave up.
    fn cancelled(&self) -> Result<bool, Raised>;
    /// Calls the model runner, on this thread.
    fn run(&self) -> Result<Report, Raised>;
    /// The reason of an outcome the service, not the runner, decided.
    fn set_error(&self, message: &[u8]);
}
