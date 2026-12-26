//! One request: what its client, `/slots` and the worker share (`Request`),
//! and what only the worker holds (`Job`).

use crate::abi::*;
use crate::host::{Failure, Lane};
use crate::metrics::SlotMetrics;
use crate::output::{End, Output};
use crate::prefill_rate::{MAXIMUM_WAIT_MS, PrefillRate};
use crate::scheduler::Common;
use crate::stops::StopFilter;
use crate::sync::{elapsed_ms, lock};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::time::Instant;

/// Mirrors `TextRequestPhase`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Phase {
    Queued = 0,
    Admitted = 1,
    Prefilling = 2,
    DecodeReady = 3,
    Decoding = 4,
    Terminal = 5,
}

pub struct RequestOptions {
    pub client_id: String,
    /// The client's limit before any other, 0 without one.
    pub requested_max_tokens: usize,
    pub start: Instant,
    /// A request still queued then starts its stream all the same.
    pub stream_start: Option<Instant>,
    pub deadline: Option<Instant>,
    pub cache_prompt: bool,
    pub cache_capture: bool,
    pub align_prompt: bool,
    /// Runs LoRA adapters.
    pub adapted: bool,
    pub external_cancellation: bool,
    pub publish_pieces: bool,
    pub publish_progress: bool,
}

/// Milliseconds that another thread reads while the worker adds to them.
#[derive(Default)]
pub struct LiveMs(AtomicU64);

impl LiveMs {
    pub fn get(&self) -> f64 {
        f64::from_bits(self.0.load(Ordering::Relaxed))
    }

    fn set(&self, value: f64) {
        self.0.store(value.to_bits(), Ordering::Relaxed);
    }
}

/// What `/slots` reads while the request runs. The prompt size and the token
/// limit change together, under the lock of the session table.
#[derive(Default)]
pub struct Live {
    pub prompt_tokens: AtomicUsize,
    pub token_limit: AtomicUsize,
    pub cached_prompt_tokens: AtomicUsize,
    pub prefill_tokens: AtomicUsize,
    pub generated_tokens: AtomicUsize,
    pub draft_rounds: AtomicUsize,
    pub draft_tokens: AtomicUsize,
    pub draft_accepted_tokens: AtomicUsize,
    pub prefill_ms: LiveMs,
    pub decode_ms: LiveMs,
}

pub struct Request {
    pub id: u64,
    pub options: RequestOptions,
    pub live: Live,
    pub output: Mutex<Output>,
    pub changed: Condvar,
    pub lane: Lane,
    pub common: Arc<Common>,
    cancelled: AtomicBool,
    phase: AtomicU32,
    /// Prompt state bytes this request holds of the shared budget.
    charge: AtomicUsize,
}

impl Request {
    pub fn new(common: Arc<Common>, lane: Lane, id: u64, options: RequestOptions) -> Self {
        Self {
            id,
            options,
            live: Live::default(),
            output: Mutex::default(),
            changed: Condvar::new(),
            lane,
            common,
            cancelled: AtomicBool::new(false),
            phase: AtomicU32::new(Phase::Queued as u32),
            charge: AtomicUsize::new(0),
        }
    }

    pub fn phase(&self) -> u32 {
        self.phase.load(Ordering::Acquire)
    }

    pub fn set_phase(&self, phase: Phase) {
        self.phase.store(phase as u32, Ordering::Release);
    }

    pub fn cancel(&self) {
        if self.phase() != Phase::Terminal as u32 {
            self.cancelled.store(true, Ordering::Release);
        }
    }

    /// Whether the client gave up, by itself or through its own check.
    pub fn cancelled(&self, watching: bool) -> Result<bool, Failure> {
        if self.cancelled.load(Ordering::Acquire) {
            return Ok(true);
        }
        Ok(self.options.external_cancellation
            && self.common.host.cancelled(&self.lane, watching)?)
    }

    pub fn expired(&self) -> bool {
        self.options.deadline.is_some_and(|deadline| Instant::now() >= deadline)
    }

    /// Takes over a reservation of the prompt budget.
    pub fn charge(&self, bytes: usize) {
        self.charge.store(bytes, Ordering::Relaxed);
    }

    /// Returns the promise once, also when a client keeps its handle.
    fn release_charge(&self) {
        self.common.prompt_budget.release(self.charge.swap(0, Ordering::Relaxed));
    }
}

impl Drop for Request {
    fn drop(&mut self) {
        // A stream may be discarded without consuming its output, and a
        // request before it ran.
        let output = self.output.get_mut().unwrap_or_else(std::sync::PoisonError::into_inner);
        self.common.output_budget.release(output.buffered);
        self.release_charge();
    }
}

/// `GufoSchedulerWatch`: the runner's view of a request, to stop work nobody
/// waits for.
pub struct Watch {
    pub request: Weak<Request>,
    pub common: Arc<Common>,
}

impl Watch {
    pub fn stopped(&self) -> Result<bool, Failure> {
        self.common.advance();
        let Some(request) = self.request.upgrade() else { return Ok(true) };
        Ok(self.common.stopping() || request.cancelled(true)? || request.expired())
    }
}

/// A wait for a resident request to publish the prefix both share.
pub struct PrefixWait {
    pub leader: u64,
    pub position: usize,
    pub start: Instant,
}

/// A wait, once and bounded, for a disk job that writes a much deeper prefix.
#[derive(Default)]
pub struct PublicationWait {
    pub publication: GufoSchedulerPublication,
    pub start: Option<Instant>,
    pub limit_ms: f64,
    pub waiting: bool,
    /// The wait ran out: its write is not worth waiting for longer, so
    /// admission does not wait for it again.
    pub exhausted: bool,
}

impl PublicationWait {
    /// The longest worthwhile wait for `pending`, in milliseconds; `None`
    /// without a measured prefill rate.
    fn limit(pending: &GufoSchedulerPublication, rate: &PrefillRate) -> Option<f64> {
        rate.wait_limit(pending.pending_tokens.saturating_sub(pending.available_tokens))
    }

    /// Whether a wait for `pending` starts: not without a measured rate.
    pub fn begin(&mut self, pending: GufoSchedulerPublication, rate: &PrefillRate) -> bool {
        let limit = Self::limit(&pending, rate);
        self.publication = pending;
        if let Some(limit_ms) = limit {
            self.limit_ms = limit_ms;
            self.start = Some(Instant::now());
            self.waiting = true;
        }
        limit.is_some()
    }

    /// Why the wait ends now, if it does, while the job is still `pending`.
    pub fn update(
        &mut self,
        pending: GufoSchedulerPublication,
        rate: &PrefillRate,
    ) -> Option<&'static str> {
        let limit = Self::limit(&pending, rate);
        self.publication = pending;
        if !self.publication.worthwhile {
            return Some("available");
        }
        let Some(limit_ms) = limit else { return Some("no_estimate") };
        // Better usable cache or faster recent prefill may shorten the original
        // deadline. Neither slower samples nor a new disk job may extend it or
        // restart this request's one publication wait.
        self.limit_ms = self.limit_ms.min(limit_ms);
        self.exhausted = self.start.is_some_and(|start| elapsed_ms(start) >= self.limit_ms);
        let capped = self.limit_ms >= MAXIMUM_WAIT_MS;
        self.exhausted.then_some(if capped { "cap" } else { "cost_bound" })
    }
}

/// A request as the worker sees it. It is in one queue at a time, or held by
/// the work unit that runs it.
pub struct Job {
    pub request: Arc<Request>,
    pub numbers: GufoSchedulerNumbers,
    pub tokens: Vec<u32>,
    pub text: Vec<u8>,
    pub piece_ends: Vec<usize>,
    pub stops: StopFilter,
    pub token_limit: usize,
    pub generated_bytes: usize,
    pub previous_token: Option<Instant>,
    pub inter_token_ms: f64,
    pub inter_token_samples: usize,
    pub logged_tokens: usize,
    pub logged_ms: f64,
    pub prefill_start: Option<Instant>,

    /// Holds a session and a runner lease.
    pub admitted: bool,
    /// Its admission began, so that its lane may hold a lease already.
    pub admitting: bool,
    pub constrained: bool,
    pub position: usize,
    pub prefill_complete: bool,
    /// The scheduler's prefilled token count when it was admitted (aging).
    pub prefill_mark: usize,
    pub decode_due: bool,
    pub waits_for_capture: bool,
    /// Counted among the runnable requests with adapters.
    pub counted_adapted: bool,
    pub preview: Option<u32>,
    pub preview_stops: bool,
    pub advance_pending: bool,

    pub align_prompt: bool,
    pub prefix_considered: bool,
    pub prefix: Option<PrefixWait>,
    pub publication: PublicationWait,
    /// While others run, a request whose checkpoint is only on disk waits,
    /// once, until a worker has read it into the page cache.
    pub disk_start: Option<Instant>,
    pub disk_waiting: bool,
    pub state_reserved: bool,
    pub memory_waiting: bool,
    pub memory_start: Option<Instant>,

    session: Option<usize>,
    pub slot: Option<&'static SlotMetrics>,
    processing: bool,
    pub done: bool,
}

impl Job {
    pub fn new(
        request: Arc<Request>,
        stops: StopFilter,
        prompt_tokens: usize,
        token_limit: usize,
    ) -> Self {
        request.live.prompt_tokens.store(prompt_tokens, Ordering::Relaxed);
        request.live.token_limit.store(token_limit, Ordering::Relaxed);
        Self {
            numbers: GufoSchedulerNumbers {
                prompt_tokens,
                physical_execution_width: 1,
                max_prefill_layer_groups: 1,
                ..Default::default()
            },
            tokens: Vec::new(),
            text: Vec::new(),
            piece_ends: Vec::new(),
            stops,
            token_limit,
            generated_bytes: 0,
            previous_token: None,
            inter_token_ms: 0.0,
            inter_token_samples: 0,
            logged_tokens: 0,
            logged_ms: 0.0,
            prefill_start: None,
            admitted: false,
            admitting: false,
            constrained: false,
            position: 0,
            prefill_complete: false,
            prefill_mark: 0,
            decode_due: false,
            waits_for_capture: false,
            counted_adapted: false,
            preview: None,
            preview_stops: false,
            advance_pending: false,
            align_prompt: request.options.align_prompt,
            prefix_considered: false,
            prefix: None,
            publication: PublicationWait::default(),
            disk_start: None,
            disk_waiting: false,
            state_reserved: false,
            memory_waiting: false,
            memory_start: None,
            session: None,
            slot: None,
            processing: false,
            done: false,
            request,
        }
    }

    pub fn id(&self) -> u64 {
        self.request.id
    }

    pub fn lane(&self) -> &Lane {
        &self.request.lane
    }

    /// Nothing keeps it from being admitted.
    pub fn released(&self) -> bool {
        self.prefix.is_none()
            && !self.publication.waiting
            && !self.memory_waiting
            && !self.disk_waiting
    }

    /// Reserves a session, visible in `/slots` before a potentially slow
    /// admission. The worker holds fewer requests than sessions here.
    pub fn take_session(&mut self, slots: &[&'static SlotMetrics]) {
        let common = &self.request.common;
        let mut sessions = lock(&common.sessions);
        if let Some(index) = sessions.iter().position(Option::is_none) {
            self.session = Some(index);
            self.slot = slots.get(index).copied();
            sessions[index] = Some(Arc::clone(&self.request));
        }
        drop(sessions);
        self.processing = true;
        common.metrics.requests_processing.add_i64(1);
    }

    /// Adds the timed work since the last call to the session's series and to
    /// the copies `/slots` reads. By the end of a successful or cancelled
    /// request the series hold what its record then adds to the totals; a
    /// failed one keeps the time it already recorded, as its tokens stay in
    /// both token counters.
    pub fn record_time(&self) {
        let live = &self.request.live;
        for (recorded, total, series) in [
            (
                &live.prefill_ms,
                self.numbers.prefill_ms,
                self.slot.map(|slot| &slot.prefill_seconds),
            ),
            (&live.decode_ms, self.numbers.decode_ms, self.slot.map(|slot| &slot.decode_seconds)),
        ] {
            let delta = total - recorded.get();
            if delta > 0.0 {
                if let Some(series) = series {
                    series.add_f64(delta / 1e3);
                }
                recorded.set(total);
            }
        }
    }

    /// Adds the ended request to `/metrics`; `seconds` since it arrived when it
    /// succeeded.
    pub fn record(&self, seconds: Option<f64>) {
        let request = &self.request;
        let requested = request.options.requested_max_tokens;
        request.common.metrics.record_ended(&self.numbers, requested, seconds);
    }

    /// Hands the result to the client and gives the session back. `failed`:
    /// the lane keeps the exception.
    pub fn publish_end(&mut self, failed: bool, discard_pending_output: bool) {
        self.done = true;
        let request = &self.request;
        let common = &request.common;
        {
            let mut output = lock(&request.output);
            if discard_pending_output {
                output.pieces.clear();
                common.output_budget.release(std::mem::take(&mut output.buffered));
            }
            self.numbers.max_buffered_output_bytes = output.high_water;
            output.end = Some(Box::new(End {
                failed,
                numbers: self.numbers,
                text: std::mem::take(&mut self.text),
                tokens: std::mem::take(&mut self.tokens),
                piece_ends: std::mem::take(&mut self.piece_ends),
                stop_sequence: self.stops.matched().unwrap_or_default().to_vec(),
            }));
            request.release_charge();
            if std::mem::take(&mut self.processing) {
                if let Some(session) = self.session.take() {
                    lock(&common.sessions)[session] = None;
                }
                common.metrics.requests_processing.add_i64(-1);
            }
            request.set_phase(Phase::Terminal);
        }
        request.changed.notify_all();
    }
}

impl Drop for Job {
    /// Only a panic drops an unfinished job; its client must not wait forever.
    fn drop(&mut self) {
        if !self.done {
            let common = &self.request.common;
            common.host.fail(&self.request.lane, REASON_INTERNAL);
            if self.admitting {
                lock(&common.retained).push(Arc::clone(&self.request));
            }
            self.publish_end(true, true);
        }
    }
}
