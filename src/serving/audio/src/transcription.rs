//! The transcription service.

use crate::core::Core;
use crate::gate::Gate;
use crate::metrics::{Metrics, RequestScope, Session, SessionKind};
use crate::request::{Outcome, Raised, Request};
use gufo_serve_host::ServedNames;
use std::sync::Arc;

const DEFAULT_NAME: &str = "qwen3-asr-1.7b";
const BUILTIN: &[&str] = &["qwen3-asr", DEFAULT_NAME];

/// What a provider's runner says it takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    pub maximum_audio_seconds: u64,
    pub default_new_tokens: usize,
    pub maximum_new_tokens: usize,
    pub input_sample_rate: u32,
}

impl Limits {
    fn check(&self) -> Result<(), String> {
        if self.maximum_audio_seconds == 0 {
            return Err("ASR provider maximum audio duration must be positive".into());
        }
        if !(1..=self.maximum_new_tokens).contains(&self.default_new_tokens) {
            return Err(format!(
                "ASR provider default new tokens must be between 1 and its maximum of {}",
                self.maximum_new_tokens
            ));
        }
        if !(8_000..=192_000).contains(&self.input_sample_rate) {
            return Err("ASR provider input sample rate must be between 8000 and 192000 Hz".into());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Default)]
pub struct TranscriptionRunner {
    /// The runner's own model name.
    pub name: Vec<u8>,
    /// Those of a provider's runner, which admits requests itself, chunk by
    /// chunk, so that one can prepare its audio while another has the GPU.
    /// Without them requests run one at a time.
    pub limits: Option<Limits>,
}

/// Requests run on their callers' threads and may overlap.
pub struct Transcription {
    pub(crate) core: Core,
    metrics: Arc<Metrics>,
}

impl Transcription {
    /// `opened` says why there is no model runner.
    pub fn new(
        mut names: ServedNames,
        runner: TranscriptionRunner,
        opened: Result<(), Vec<u8>>,
    ) -> Self {
        let ready = opened.and_then(|()| {
            if names.primary.is_empty() {
                names.primary = runner.name;
            }
            if names.primary.is_empty() {
                names.primary = DEFAULT_NAME.into();
            }
            runner.limits.map_or(Ok(()), |limits| limits.check().map_err(String::into_bytes))
        });
        let gate = runner.limits.is_none().then(Gate::default);
        Self {
            core: Core { names, builtin: BUILTIN, ready, gate },
            metrics: Arc::new(Metrics::new()),
        }
    }

    pub fn render_metrics(&self) -> String {
        self.metrics.render()
    }

    /// Counts a live stream or a conversation until dropped, also beyond the
    /// service.
    pub fn open_session(&self, kind: SessionKind) -> Session {
        Session::new(&self.metrics, kind)
    }

    /// Runs one request and counts it.
    pub fn run(&self, request: &impl Request) -> Outcome {
        let mut scope = self.metrics.admit();
        self.answer(request, &mut scope).unwrap_or(Outcome::Raised)
    }

    fn answer(
        &self,
        request: &impl Request,
        scope: &mut RequestScope<'_>,
    ) -> Result<Outcome, Raised> {
        let (outcome, report) = self.core.run(request)?;
        if let Some(report) = &report {
            scope.reported(report);
        }
        if outcome == Outcome::Ok {
            scope.succeeded(report.as_ref());
        } else if request.cancelled()? {
            scope.cancelled();
        } else if report.is_some_and(|report| report.has_result && report.invalid) {
            scope.invalid();
        }
        Ok(outcome)
    }
}
