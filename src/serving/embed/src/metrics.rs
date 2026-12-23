//! Each service's own metrics registry. Families render in the order they
//! are registered here.

use crate::capability::Capability;
use crate::request::{Outcome, Parts};
use gufo_metrics::{Family, Kind, Registry, Series};
use std::sync::Arc;
use std::time::Instant;

const REQUEST_SECONDS: [f64; 12] =
    [0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0];
/// As gufo_request_queue_seconds: a request can wait behind long batches.
const QUEUE_SECONDS: [f64; 16] = [
    0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0, 1200.0,
];

type Cell = Arc<Series>;

/// What a request brings, counted before it runs.
enum Received {
    Parts { text: Cell, image: Cell, audio: Cell, video: Cell },
    Documents(Cell),
}

struct Requests {
    ok: Cell,
    error: Cell,
    cancelled: Cell,
    invalid: Cell,
    device_lost: Cell,
}

pub(crate) struct Metrics {
    registry: Registry,
    device_lost: Cell,
    requests: Requests,
    received: Received,
    input_tokens: Cell,
    request_seconds: Cell,
    queue_seconds: Option<Cell>,
    in_flight: Cell,
}

/// Registers families whose names and labels are constants, so that a
/// refusal is a bug.
struct Builder(Registry);

impl Builder {
    fn family(&self, kind: Kind, name: &str, help: &str, bounds: &[f64]) -> Arc<Family> {
        self.0.add_family(kind, name, help, bounds).expect("a valid, unregistered family")
    }

    fn single(&self, kind: Kind, name: &str, help: &str, bounds: &[f64]) -> Cell {
        series(&self.family(kind, name, help, bounds), &[])
    }

    fn device_lost(&self) -> Cell {
        self.single(Kind::CounterU64, "gufo_device_lost_total", "Confirmed GPU context losses", &[])
    }

    fn requests(&self, name: &str, help: &str) -> Requests {
        let family = self.family(Kind::CounterU64, name, help, &[]);
        let status = |value| series(&family, &[("status", value)]);
        Requests {
            ok: status("ok"),
            error: status("error"),
            cancelled: status("cancelled"),
            invalid: status("invalid"),
            device_lost: status("device_lost"),
        }
    }
}

fn series(family: &Family, labels: &[(&str, &str)]) -> Cell {
    family.add_series(labels).expect("valid, unregistered labels")
}

impl Metrics {
    pub(crate) fn new(capability: Capability) -> Self {
        match capability {
            Capability::Embedding => Self::embedding(),
            Capability::Rerank => Self::rerank(),
        }
    }

    fn embedding() -> Self {
        let add = Builder(Registry::new());
        let device_lost = add.device_lost();
        let requests = add.requests(
            "gufo_embedding_requests_total",
            "Embedding requests by outcome, where invalid means the service \
             rejected the request as malformed or too long",
        );
        let parts = add.family(
            Kind::CounterU64,
            "gufo_embedding_inputs_total",
            "Embedding input parts received, by modality, including parts the \
             service later rejects",
            &[],
        );
        let modality = |value| series(&parts, &[("modality", value)]);
        let received = Received::Parts {
            text: modality("text"),
            image: modality("image"),
            audio: modality("audio"),
            video: modality("video"),
        };
        let input_tokens = add.single(
            Kind::CounterU64,
            "gufo_embedding_input_tokens_total",
            "Tokens embedded by successful requests, after truncation",
            &[],
        );
        let request_seconds = add.single(
            Kind::Histogram,
            "gufo_embedding_request_seconds",
            "Time from admission to the end of an embedding request",
            &REQUEST_SECONDS,
        );
        let queue_seconds = add.single(
            Kind::Histogram,
            "gufo_embedding_queue_seconds",
            "Seconds an embedding request spent blocked behind other requests \
             inside the runner, summed over every wait including those between its \
             batches; observed only when the runner reports it",
            &QUEUE_SECONDS,
        );
        let in_flight = add.single(
            Kind::GaugeI64,
            "gufo_embedding_requests_in_flight",
            "Embedding requests admitted and not finished",
            &[],
        );
        Self {
            registry: add.0,
            device_lost,
            requests,
            received,
            input_tokens,
            request_seconds,
            queue_seconds: Some(queue_seconds),
            in_flight,
        }
    }

    fn rerank() -> Self {
        let add = Builder(Registry::new());
        let device_lost = add.device_lost();
        let requests = add.requests(
            "gufo_rerank_requests_total",
            "Rerank requests by outcome, where invalid means the runner rejected \
             the request as malformed or too long",
        );
        let documents = add.single(
            Kind::CounterU64,
            "gufo_rerank_documents_total",
            "Documents received by the service, including those later rejected",
            &[],
        );
        let input_tokens = add.single(
            Kind::CounterU64,
            "gufo_rerank_input_tokens_total",
            "Tokens evaluated by successful requests, after truncation",
            &[],
        );
        let request_seconds = add.single(
            Kind::Histogram,
            "gufo_rerank_request_seconds",
            "Time from admission to the end of a rerank request",
            &REQUEST_SECONDS,
        );
        let in_flight = add.single(
            Kind::GaugeI64,
            "gufo_rerank_requests_in_flight",
            "Rerank requests admitted and not finished",
            &[],
        );
        Self {
            registry: add.0,
            device_lost,
            requests,
            received: Received::Documents(documents),
            input_tokens,
            request_seconds,
            queue_seconds: None,
            in_flight,
        }
    }

    pub(crate) fn render(&self) -> String {
        self.registry.render()
    }

    pub(crate) fn device_lost(&self) {
        self.device_lost.value.add_u64(1);
    }

    /// Counts what an admitted request brings.
    pub(crate) fn received(&self, inputs: usize, parts: Parts) {
        match &self.received {
            Received::Parts { text, image, audio, video } => {
                for (cell, count) in [
                    (text, parts.text),
                    (image, parts.image),
                    (audio, parts.audio),
                    (video, parts.video),
                ] {
                    // Overlapping requests share the counters: write only
                    // those that move.
                    if count != 0 {
                        cell.value.add_u64(count as u64);
                    }
                }
            }
            Received::Documents(cell) => cell.value.add_u64(inputs as u64),
        }
    }

    /// Starts one request's clock.
    pub(crate) fn admit(&self) -> RequestScope<'_> {
        self.in_flight.value.add_i64(1);
        RequestScope { metrics: self, start: Instant::now(), outcome: Outcome::Raised }
    }
}

/// One admitted request. Dropping it counts the request, as an error unless
/// it finished: also after a panic.
pub(crate) struct RequestScope<'a> {
    metrics: &'a Metrics,
    start: Instant,
    outcome: Outcome,
}

impl RequestScope<'_> {
    /// `queue_ms` is negative when the runner reported no wait.
    pub(crate) fn finish(mut self, outcome: Outcome, input_tokens: u64, queue_ms: f64) {
        self.outcome = outcome;
        if let Some(queue_seconds) = &self.metrics.queue_seconds
            && queue_ms >= 0.0
        {
            queue_seconds.value.observe(queue_ms / 1000.0);
        }
        if outcome == Outcome::Ok {
            self.metrics.input_tokens.value.add_u64(input_tokens);
        }
    }
}

impl Drop for RequestScope<'_> {
    fn drop(&mut self) {
        let metrics = self.metrics;
        metrics.in_flight.value.add_i64(-1);
        let requests = &metrics.requests;
        let counter = match self.outcome {
            Outcome::Ok => &requests.ok,
            Outcome::Cancelled => &requests.cancelled,
            Outcome::Invalid => &requests.invalid,
            Outcome::DeviceLost => &requests.device_lost,
            Outcome::Failed | Outcome::Raised => &requests.error,
        };
        counter.value.add_u64(1);
        metrics.request_seconds.value.observe(self.start.elapsed().as_secs_f64());
    }
}
