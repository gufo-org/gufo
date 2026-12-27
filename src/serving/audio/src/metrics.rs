//! The transcription service's own metrics registry. Families render in the
//! order they are registered here.

use crate::request::Report;
use gufo_metrics::{Family, Kind, Registry, Series};
use std::sync::Arc;
use std::time::Instant;

pub(crate) const REQUEST_SECONDS: [f64; 12] =
    [0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0];
/// As gufo_request_queue_seconds: a request can wait behind long uploads.
pub(crate) const QUEUE_SECONDS: [f64; 16] = [
    0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0, 1200.0,
];
const REAL_TIME_FACTOR: [f64; 8] = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0];

pub(crate) type Cell = Arc<Series>;

struct Sessions {
    open: Cell,
    opened: Cell,
}

pub(crate) struct Metrics {
    registry: Registry,
    ok: Cell,
    error: Cell,
    cancelled: Cell,
    invalid: Cell,
    batch_audio_seconds: Cell,
    live_audio_seconds: Cell,
    request_seconds: Cell,
    queue_seconds: Cell,
    real_time_factor: Cell,
    in_flight: Cell,
    live: Sessions,
    voice: Sessions,
}

/// A family whose name and help are constants, so that a refusal is a bug.
pub(crate) fn family(
    registry: &Registry,
    kind: Kind,
    name: &str,
    help: &str,
    bounds: &[f64],
) -> Arc<Family> {
    registry.add_family(kind, name, help, bounds).expect("a valid, unregistered family")
}

pub(crate) fn series(family: &Family, labels: &[(&str, &str)]) -> Cell {
    family.add_series(labels).expect("valid, unregistered labels")
}

impl Metrics {
    pub(crate) fn new() -> Self {
        let registry = Registry::new();
        let family = |kind, name, help, bounds: &[f64]| family(&registry, kind, name, help, bounds);
        let single =
            |kind, name, help, bounds: &[f64]| series(&family(kind, name, help, bounds), &[]);
        let requests = family(
            Kind::CounterU64,
            "gufo_asr_requests_total",
            "Transcription requests by outcome",
            &[],
        );
        let status = |value| series(&requests, &[("status", value)]);
        let (ok, error, cancelled, invalid) =
            (status("ok"), status("error"), status("cancelled"), status("invalid"));
        let audio = family(
            Kind::CounterF64,
            "gufo_asr_audio_seconds_total",
            "Seconds of audio transcribed, by request kind",
            &[],
        );
        let batch_audio_seconds = series(&audio, &[("kind", "batch")]);
        let live_audio_seconds = series(&audio, &[("kind", "live")]);
        let request_seconds = single(
            Kind::Histogram,
            "gufo_asr_request_seconds",
            "Wall seconds from admission to the end of a transcription request, \
             including time queued behind other requests",
            &REQUEST_SECONDS,
        );
        let queue_seconds = single(
            Kind::Histogram,
            "gufo_asr_queue_seconds",
            "Seconds a transcription request spent blocked behind other requests \
             inside the runner, summed over every wait including those between its \
             chunks; observed only when the runner reports it",
            &QUEUE_SECONDS,
        );
        let real_time_factor = single(
            Kind::Histogram,
            "gufo_asr_real_time_factor",
            "Processing seconds per second of audio in successful requests, from \
             the runner's own timing less its queue wait, or wall time when it \
             reports none",
            &REAL_TIME_FACTOR,
        );
        let gauge = |name, help| single(Kind::GaugeI64, name, help, &[]);
        let in_flight = gauge(
            "gufo_asr_requests_in_flight",
            "Transcription requests admitted and not finished",
        );
        let live_open = gauge("gufo_asr_live_sessions", "Open live transcription sessions");
        let voice_open = gauge("gufo_asr_voice_sessions", "Open voice conversation sessions");
        let opened = family(
            Kind::CounterU64,
            "gufo_asr_sessions_total",
            "Realtime sessions opened, by kind",
            &[],
        );
        let live = Sessions { open: live_open, opened: series(&opened, &[("kind", "live")]) };
        let voice = Sessions { open: voice_open, opened: series(&opened, &[("kind", "voice")]) };
        Self {
            ok,
            error,
            cancelled,
            invalid,
            batch_audio_seconds,
            live_audio_seconds,
            request_seconds,
            queue_seconds,
            real_time_factor,
            in_flight,
            live,
            voice,
            registry,
        }
    }

    pub(crate) fn render(&self) -> String {
        self.registry.render()
    }

    /// Starts one request's clock.
    pub(crate) fn admit(&self) -> RequestScope<'_> {
        self.in_flight.value.add_i64(1);
        RequestScope {
            metrics: self,
            start: Instant::now(),
            outcome: &self.error,
            queue_seconds: None,
            audio_seconds: 0.0,
            processing_seconds: None,
        }
    }

    fn sessions(&self, kind: SessionKind) -> &Sessions {
        match kind {
            SessionKind::Live => &self.live,
            SessionKind::Voice => &self.voice,
        }
    }
}

/// One admitted request. Dropping it counts the request, as an error unless
/// it says otherwise: also after a panic.
pub(crate) struct RequestScope<'a> {
    metrics: &'a Metrics,
    start: Instant,
    outcome: &'a Cell,
    queue_seconds: Option<f64>,
    audio_seconds: f64,
    processing_seconds: Option<f64>,
}

impl RequestScope<'_> {
    /// Keeps the wait the runner reported, whatever the outcome.
    pub(crate) fn reported(&mut self, report: &Report) {
        if report.has_result && report.queue_ms >= 0.0 {
            self.queue_seconds = Some(report.queue_ms / 1000.0);
        }
    }

    pub(crate) fn succeeded(&mut self, report: Option<&Report>) {
        self.outcome = &self.metrics.ok;
        let Some(report) = report.filter(|report| report.has_result) else {
            return;
        };
        // The runner's total includes its queue wait, which is not processing.
        if report.total_ms > 0.0 {
            let processing = report.total_ms - report.queue_ms.max(0.0);
            self.processing_seconds = Some(processing.max(0.0) / 1000.0);
        }
        if report.sample_rate != 0 {
            self.audio_seconds = report.audio_samples as f64 / f64::from(report.sample_rate);
        }
    }

    pub(crate) fn cancelled(&mut self) {
        self.outcome = &self.metrics.cancelled;
    }

    pub(crate) fn invalid(&mut self) {
        self.outcome = &self.metrics.invalid;
    }
}

impl Drop for RequestScope<'_> {
    fn drop(&mut self) {
        let seconds = self.start.elapsed().as_secs_f64();
        let metrics = self.metrics;
        metrics.in_flight.value.add_i64(-1);
        self.outcome.value.add_u64(1);
        metrics.request_seconds.value.observe(seconds);
        if let Some(queue_seconds) = self.queue_seconds {
            metrics.queue_seconds.value.observe(queue_seconds);
        }
        if self.audio_seconds > 0.0 {
            metrics.batch_audio_seconds.value.add_f64(self.audio_seconds);
            let processing = self.processing_seconds.unwrap_or(seconds);
            metrics.real_time_factor.value.observe(processing / self.audio_seconds);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionKind {
    Live,
    Voice,
}

/// An open live stream or conversation, counted until dropped.
pub struct Session {
    metrics: Arc<Metrics>,
    kind: SessionKind,
}

impl Session {
    pub(crate) fn new(metrics: &Arc<Metrics>, kind: SessionKind) -> Self {
        let sessions = metrics.sessions(kind);
        sessions.opened.value.add_u64(1);
        sessions.open.value.add_i64(1);
        Self { metrics: Arc::clone(metrics), kind }
    }

    /// Counts audio a live stream took.
    pub fn heard(&self, samples: usize, rate: u32) {
        if rate != 0 {
            self.metrics.live_audio_seconds.value.add_f64(samples as f64 / f64::from(rate));
        }
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        self.metrics.sessions(self.kind).open.value.add_i64(-1);
    }
}
