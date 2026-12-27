//! The transcription service.

use crate::core::Core;
use crate::gate::Gate;
use crate::metrics::{Metrics, RequestScope, Session, SessionKind};
use crate::request::{Outcome, Raised, Request};
use gufo_audio_model::{AsrModel, GufoAsrModel};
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
    /// Those of a service whose model has none of its own.
    const DEFAULT: Self = Self {
        maximum_audio_seconds: 1800,
        default_new_tokens: 256,
        maximum_new_tokens: 512,
        input_sample_rate: 16_000,
    };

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
    /// Absent when a caller brings its own requests.
    pub model: Option<Arc<AsrModel>>,
}

impl TranscriptionRunner {
    /// What `model` says of itself; `None` when it breaks its contract.
    #[allow(unsafe_code)]
    pub fn new(model: AsrModel) -> Option<Self> {
        // SAFETY: the name is valid as long as the model.
        let name = unsafe { model.name.get() }?.to_vec();
        let limits = model.native.then(|| limits(&model));
        Some(Self { name, limits, model: Some(Arc::new(model)) })
    }
}

fn limits(model: &GufoAsrModel) -> Limits {
    Limits {
        maximum_audio_seconds: model.maximum_audio_seconds,
        default_new_tokens: model.default_new_tokens,
        maximum_new_tokens: model.maximum_new_tokens,
        input_sample_rate: model.input_sample_rate,
    }
}

/// Requests run on their callers' threads and may overlap.
pub struct Transcription {
    pub(crate) core: Core,
    metrics: Arc<Metrics>,
    model: Option<Arc<AsrModel>>,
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
            model: runner.model,
        }
    }

    pub(crate) fn model(&self) -> Option<&GufoAsrModel> {
        self.model.as_ref().map(|model| &***model)
    }

    pub(crate) fn limits(&self) -> Limits {
        self.model().map_or(Limits::DEFAULT, limits)
    }

    #[allow(unsafe_code)]
    pub(crate) fn backend(&self) -> &[u8] {
        // SAFETY: the name is valid as long as the model, which this holds.
        self.model().and_then(|model| unsafe { model.backend.get() }).unwrap_or(b"native-hip")
    }

    /// Whether it transcribes audio while that arrives.
    pub(crate) fn supports_live(&self) -> bool {
        self.core.ready().is_ok() && self.model().is_some_and(|model| model.supports_live)
    }

    /// Whether the model holds spoken conversations.
    pub(crate) fn supports_voice(&self) -> bool {
        self.core.ready().is_ok() && self.model().is_some_and(|model| model.supports_voice)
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
