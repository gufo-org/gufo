//! One service: what it serves, whether it can, and the flow of a request.

use crate::capability::Capability;
use crate::check;
use crate::metrics::Metrics;
use crate::prompts::Prompts;
use crate::request::{Outcome, Raised, Request};
use gufo_serve_host::ServedNames;
use std::sync::atomic::{AtomicBool, Ordering};

/// Requests run on their callers' threads and may overlap.
pub struct Service {
    capability: Capability,
    names: ServedNames,
    prompts: Prompts,
    /// Or why no request can run.
    ready: Result<(), Vec<u8>>,
    device_lost: AtomicBool,
    metrics: Metrics,
}

/// What `finish` counts of a request that did not raise.
struct Answer {
    outcome: Outcome,
    input_tokens: u64,
    queue_ms: f64,
}

impl Answer {
    /// An answer without a finished run.
    fn early(outcome: Outcome) -> Self {
        Self { outcome, input_tokens: 0, queue_ms: -1.0 }
    }
}

impl Service {
    /// `runner` says why there is no model runner. An embedding service
    /// needs its default prompt as well.
    pub fn new(
        capability: Capability,
        mut names: ServedNames,
        prompts: Prompts,
        runner: Result<(), Vec<u8>>,
    ) -> Self {
        if capability == Capability::Embedding && names.primary.is_empty() {
            names.primary = b"embeddinggemma-2".to_vec();
        }
        let ready = runner.and_then(|()| prompts.check_default());
        let device_lost = AtomicBool::new(false);
        Self { capability, names, prompts, ready, device_lost, metrics: Metrics::new(capability) }
    }

    /// Whether requests can run, or why not.
    pub fn ready(&self) -> Result<(), &[u8]> {
        self.ready.as_ref().copied().map_err(Vec::as_slice)
    }

    /// True once a runner reported its device lost; it stays lost.
    pub fn device_lost(&self) -> bool {
        self.device_lost.load(Ordering::SeqCst)
    }

    pub fn names(&self) -> &ServedNames {
        &self.names
    }

    pub fn prompts(&self) -> &Prompts {
        &self.prompts
    }

    pub fn render_metrics(&self) -> String {
        self.metrics.render()
    }

    /// Runs one request and counts it.
    pub fn run(&self, request: &impl Request) -> Outcome {
        let scope = self.metrics.admit();
        match self.answer(request) {
            Ok(Answer { outcome, input_tokens, queue_ms }) => {
                scope.finish(outcome, input_tokens, queue_ms);
                outcome
            }
            Err(Raised) => Outcome::Raised,
        }
    }

    fn answer(&self, request: &impl Request) -> Result<Answer, Raised> {
        if let Err(reason) = self.ready() {
            request.set_error(reason);
            return Ok(Answer::early(Outcome::Failed));
        }
        if self.device_lost() {
            request.set_error(self.capability.device_lost().as_bytes());
            return Ok(Answer::early(Outcome::DeviceLost));
        }
        let inputs = request.inputs();
        if inputs == 0 {
            return Ok(Answer::early(Outcome::Ok));
        }
        self.metrics.received(inputs, request.parts());
        if self.cancelled(request)? {
            return Ok(Answer::early(Outcome::Cancelled));
        }
        let report = request.run()?;
        let mut outcome = Outcome::from(report.outcome);
        if report.device_lost || outcome == Outcome::DeviceLost {
            self.lose_device();
        }
        if outcome == Outcome::Ok {
            if self.cancelled(request)? {
                outcome = Outcome::Cancelled;
            } else if let Err(problem) = match self.capability {
                Capability::Embedding => check::embeddings(&report, inputs, request.truncate_to()),
                Capability::Rerank => check::scores(&report, inputs),
            } {
                request.set_error(problem.as_bytes());
                outcome = Outcome::Failed;
            }
        }
        let input_tokens =
            report.token_counts.iter().fold(0u64, |sum, &count| sum.wrapping_add(count as u64));
        Ok(Answer { outcome, input_tokens, queue_ms: report.queue_ms })
    }

    fn cancelled(&self, request: &impl Request) -> Result<bool, Raised> {
        let cancelled = request.cancelled()?;
        if cancelled {
            request.set_error(self.capability.cancelled().as_bytes());
        }
        Ok(cancelled)
    }

    /// Only the first loss counts.
    fn lose_device(&self) {
        if !self.device_lost.swap(true, Ordering::SeqCst) {
            self.metrics.device_lost();
        }
    }
}
