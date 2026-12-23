//! One request as the service sees it.

/// The C++ side raised an exception, which it rethrows after the call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Raised;

/// How a runner ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunnerOutcome {
    Ok,
    Cancelled,
    /// The runner refused the input; the caller keeps the exact reason.
    Invalid,
    Failed,
    DeviceLost,
}

/// How a call ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    Ok,
    Cancelled,
    /// As `RunnerOutcome::Invalid`.
    Invalid,
    Failed,
    DeviceLost,
    /// The request raised; nothing was answered.
    Raised,
}

impl From<RunnerOutcome> for Outcome {
    fn from(outcome: RunnerOutcome) -> Self {
        match outcome {
            RunnerOutcome::Ok => Self::Ok,
            RunnerOutcome::Cancelled => Self::Cancelled,
            RunnerOutcome::Invalid => Self::Invalid,
            RunnerOutcome::Failed => Self::Failed,
            RunnerOutcome::DeviceLost => Self::DeviceLost,
        }
    }
}

/// What a runner answered, borrowed from the request.
#[derive(Debug, Clone)]
pub struct Report<'a> {
    pub outcome: RunnerOutcome,
    /// The runner lost its device, whatever the outcome says.
    pub device_lost: bool,
    /// Time blocked behind other requests; negative when not reported.
    pub queue_ms: f64,
    /// Tokens per input.
    pub token_counts: &'a [usize],
    /// One embedding per input, or one vector with a score per document.
    pub vectors: Vec<&'a [f32]>,
}

/// Input parts by modality.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Parts {
    pub text: usize,
    pub image: usize,
    pub audio: usize,
    pub video: usize,
}

/// One call. Its inputs, its runner and its results stay with the caller.
pub trait Request {
    /// Embedding inputs, or documents to score.
    fn inputs(&self) -> usize;
    /// The parts of every input; unused for reranking.
    fn parts(&self) -> Parts;
    /// The embedding width the caller keeps; 0 keeps every value.
    fn truncate_to(&self) -> usize;
    /// Whether the caller gave up on the request.
    fn cancelled(&self) -> Result<bool, Raised>;
    /// Runs the whole request, blocking until its result is ready.
    fn run(&self) -> Result<Report<'_>, Raised>;
    /// The reason of an outcome the service, not the runner, decided.
    fn set_error(&self, message: &[u8]);
}
