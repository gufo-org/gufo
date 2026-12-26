use crate::metrics::{Cell, QUEUE_SECONDS, REQUEST_SECONDS, family, series};
use gufo_metrics::{Kind, Registry};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

/// Speech takes seconds per second of audio on a slow device, so the factors
/// go beyond real time.
const REAL_TIME_FACTOR: [f64; 10] = [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 5.0];

#[derive(Clone)]
struct Cells {
    ok: Cell,
    error: Cell,
    cancelled: Cell,
    characters: Cell,
    audio_seconds: Cell,
    request_seconds: Cell,
    queue_seconds: Cell,
    first_audio_seconds: Cell,
    real_time_factor: Cell,
    in_flight: Cell,
}

pub(crate) struct SpeechMetrics {
    registry: Registry,
    cells: Cells,
}

impl SpeechMetrics {
    pub(crate) fn new() -> Self {
        let registry = Registry::new();
        let family = |kind, name, help, bounds: &[f64]| family(&registry, kind, name, help, bounds);
        let single =
            |kind, name, help, bounds: &[f64]| series(&family(kind, name, help, bounds), &[]);
        let requests =
            family(Kind::CounterU64, "gufo_tts_requests_total", "Speech requests by outcome", &[]);
        let status = |value| series(&requests, &[("status", value)]);
        let (ok, error, cancelled) = (status("ok"), status("error"), status("cancelled"));
        let characters = single(
            Kind::CounterU64,
            "gufo_tts_input_characters_total",
            "Characters of text in successful speech requests, including text that \
             arrives while the speech plays",
            &[],
        );
        let audio_seconds = single(
            Kind::CounterF64,
            "gufo_tts_audio_seconds_total",
            "Seconds of audio produced by successful speech requests",
            &[],
        );
        let request_seconds = single(
            Kind::Histogram,
            "gufo_tts_request_seconds",
            "Wall seconds from admission to the last byte of a speech reply, including \
             time queued behind other requests and, for a request whose text arrives \
             while it plays, time spent waiting for that text",
            &REQUEST_SECONDS,
        );
        let queue_seconds = single(
            Kind::Histogram,
            "gufo_tts_queue_seconds",
            "Seconds a speech request waited for the model before it ran; observed \
             only when the runner takes one request at a time",
            &QUEUE_SECONDS,
        );
        let first_audio_seconds = single(
            Kind::Histogram,
            "gufo_tts_time_to_first_audio_seconds",
            "Seconds from admission to the first audio the runner produced, including \
             time queued and, for a request whose text arrives while it plays, time \
             waiting for that text; observed only for streamed requests that produced \
             audio",
            &REQUEST_SECONDS,
        );
        let real_time_factor = single(
            Kind::Histogram,
            "gufo_tts_real_time_factor",
            "Wall seconds per second of audio in successful requests, queue wait \
             excluded and time to deliver the audio included; not observed for a \
             request whose text arrives while it plays",
            &REAL_TIME_FACTOR,
        );
        let in_flight = single(
            Kind::GaugeI64,
            "gufo_tts_requests_in_flight",
            "Speech requests admitted and not yet delivered to their clients",
            &[],
        );
        Self {
            cells: Cells {
                ok,
                error,
                cancelled,
                characters,
                audio_seconds,
                request_seconds,
                queue_seconds,
                first_audio_seconds,
                real_time_factor,
                in_flight,
            },
            registry,
        }
    }

    pub(crate) fn render(&self) -> String {
        self.registry.render()
    }

    pub(crate) fn admit(&self) -> Flight {
        self.cells.in_flight.value.add_i64(1);
        Flight(Arc::new(Inner {
            cells: self.cells.clone(),
            start: Instant::now(),
            state: Mutex::default(),
        }))
    }
}

pub(crate) struct Spoke {
    pub(crate) audio_seconds: f64,
    pub(crate) characters: u64,
    /// The text came while the speech played, so wall time includes waits
    /// for it.
    pub(crate) live: bool,
}

#[derive(Default)]
pub(crate) enum Ran {
    #[default]
    Failed,
    Cancelled,
    Spoke(Spoke),
}

pub(crate) struct Timing {
    pub(crate) queue_ended: Option<Instant>,
    pub(crate) first_audio: Option<Instant>,
}

#[derive(Default, Clone, Copy, PartialEq)]
enum Delivery {
    #[default]
    Pending,
    Whole,
    Left,
    Failed,
}

#[derive(Default)]
struct State {
    ran: Ran,
    delivery: Delivery,
    timing: Option<Timing>,
}

struct Inner {
    cells: Cells,
    start: Instant,
    state: Mutex<State>,
}

/// One admitted request. Whoever holds a clone keeps it in flight, from its
/// admission to the last byte its client got. The last holder to drop it counts
/// the request: an error unless the speech ran well and the client got all of
/// it, also after a panic.
#[derive(Clone)]
pub struct Flight(Arc<Inner>);

impl Flight {
    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.0.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn ran(&self, ran: Ran, timing: Timing) {
        let mut state = self.state();
        state.ran = ran;
        state.timing = Some(timing);
    }

    /// The client got all of what the request made, or left before that. The
    /// first word on the delivery stands.
    pub fn delivered(&self, whole: bool) {
        self.deliver(if whole { Delivery::Whole } else { Delivery::Left });
    }

    pub(crate) fn left(&self) {
        self.deliver(Delivery::Left);
    }

    pub(crate) fn failed(&self) {
        self.deliver(Delivery::Failed);
    }

    fn deliver(&self, delivery: Delivery) {
        let mut state = self.state();
        if state.delivery == Delivery::Pending {
            state.delivery = delivery;
        }
    }
}

impl Drop for Inner {
    fn drop(&mut self) {
        let cells = &self.cells;
        let seconds = self.start.elapsed().as_secs_f64();
        let state = std::mem::take(self.state.get_mut().unwrap_or_else(PoisonError::into_inner));
        let until = |moment: Instant| moment.saturating_duration_since(self.start).as_secs_f64();
        cells.in_flight.value.add_i64(-1);
        cells.request_seconds.value.observe(seconds);
        let timing = state.timing.as_ref();
        let queue = timing.and_then(|timing| timing.queue_ended).map(until);
        if let Some(queue) = queue {
            cells.queue_seconds.value.observe(queue);
        }
        if let Some(first) = timing.and_then(|timing| timing.first_audio) {
            cells.first_audio_seconds.value.observe(until(first));
        }
        let spoke = match (state.ran, state.delivery) {
            (Ran::Spoke(spoke), Delivery::Whole) => spoke,
            (Ran::Spoke(_), Delivery::Left) | (Ran::Cancelled, _) => {
                cells.cancelled.value.add_u64(1);
                return;
            }
            _ => {
                cells.error.value.add_u64(1);
                return;
            }
        };
        cells.ok.value.add_u64(1);
        cells.characters.value.add_u64(spoke.characters);
        if spoke.audio_seconds > 0.0 {
            cells.audio_seconds.value.add_f64(spoke.audio_seconds);
            if !spoke.live {
                let processing = seconds - queue.unwrap_or_default();
                cells.real_time_factor.value.observe(processing.max(0.0) / spoke.audio_seconds);
            }
        }
    }
}
