//! Panics, failures and wake-ups, with a scripted model side. A panic comes
//! from a draft count that overflows, as test builds check arithmetic.

use crate::abi::*;
use crate::host::{Host, Settings};
use crate::log::Level;
use crate::metrics::{Metrics, SlotMetrics};
use crate::output::Consumer;
use crate::request::RequestOptions;
use crate::scheduler::{PromptMemory, Scheduler, Submission};
use crate::stops::StopFilter;
use gufo_metrics::{Kind, Registry, Value};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    None,
    Decode,
    Prefill,
    RoundInPrefill,
    RoundInAdmission,
    /// The step fails, and by then the client has gone.
    FailedStepOfCancelled,
    /// The step fails after the deadline.
    FailedStepPastDeadline,
    /// The model needs more stack than a Rust thread has by default.
    DeepStack,
    /// No fault: prompts share their first six tokens, the first request
    /// continues a state of two, and its first pass is held.
    SharedPrefix,
    /// No fault: a pass in several groups runs one round.
    RoundInEachPass,
    /// Each request has a token left to prefill, after `CACHED` ones, and the
    /// pass takes longer than decoders should wait.
    SlowShortPass,
}

/// What the requests of `SlowShortPass` restored from the cache.
const CACHED: [usize; 3] = [1000, 1, 1000];

pub struct Model {
    fault: Fault,
    /// Steps return a draft count of which two overflow.
    overflow: AtomicBool,
    /// The first prompt pass waits for this.
    released: AtomicBool,
    /// What a round returned after one had panicked.
    after_panic: Mutex<Vec<bool>>,
    decoded: AtomicUsize,
    /// The names of the requests in each decode step.
    pub batches: Mutex<Vec<Vec<char>>>,
    admissions: AtomicUsize,
    pub prefills: AtomicUsize,
    /// Prompt tokens a pass reports.
    pub pass_tokens: AtomicUsize,
    /// Passes take this long, without the round they run between their groups.
    pub pass_ms: AtomicU64,
    /// Decode steps take this long.
    pub step_ms: AtomicU64,
    /// The layer groups of each pass.
    layer_groups: Mutex<Vec<usize>>,
    pub live: Arc<AtomicUsize>,
}

const NO_REASON: u32 = u32::MAX;

pub struct FakeLane {
    live: Arc<AtomicUsize>,
    model: *const Model,
    reason: AtomicU32,
    cancelled: AtomicBool,
    token: GufoSchedulerToken,
    pub name: char,
    /// Requests with the same ones may share a step.
    pub adapters: u32,
    /// How many looks at its prompt snapshot still find it unfinished.
    pub captures: AtomicUsize,
    /// Its shared state cannot grow.
    pub starved: AtomicBool,
}

impl FakeLane {
    pub fn new(model: &Model, name: char) -> Self {
        model.live.fetch_add(1, SeqCst);
        Self {
            live: Arc::clone(&model.live),
            model: &raw const *model,
            reason: AtomicU32::new(NO_REASON),
            cancelled: AtomicBool::new(false),
            token: GufoSchedulerToken {
                piece: GufoSchedulerBytes::new(b"x"),
                logprobs: std::ptr::null(),
                token: 7,
            },
            name,
            adapters: 0,
            captures: AtomicUsize::new(0),
            starved: AtomicBool::new(false),
        }
    }
}

/// The lane behind a pointer of the table.
#[allow(unsafe_code)]
pub fn lane<'a>(lane: *mut c_void) -> &'a FakeLane {
    // SAFETY: the scheduler passes lanes from `Run::submit` until `release`.
    unsafe { &*lane.cast::<FakeLane>() }
}

#[allow(unsafe_code)]
fn model<'a>(context: *const c_void) -> &'a Model {
    // SAFETY: the context is the `Model` of `Run`, which outlives the lanes.
    unsafe { &*context.cast::<Model>() }
}

/// Its own function: a caller without optimization reserves the stack even if
/// it takes another branch.
#[inline(never)]
fn use_stack() {
    // Not a constant, which would live in static memory.
    let state = [std::hint::black_box(1_u8); 6 << 20];
    std::hint::black_box(&state);
}

/// Runs four rounds, of which the second panics. The other decoder could still
/// step in the last two.
#[allow(unsafe_code)]
fn faulty_rounds(model: &Model, round: GufoSchedulerRound) {
    let Some(run) = round.run else { return };
    model.overflow.store(true, SeqCst);
    // SAFETY: the round is callable during the host call that lends it.
    let twice = || [(); 2].map(|()| unsafe { run(round.context) });
    assert_eq!(twice(), [true, false]);
    model.overflow.store(false, SeqCst);
    model.after_panic.lock().unwrap().extend(twice());
}

#[allow(unsafe_code)]
mod table {
    use super::*;

    pub unsafe extern "C" fn release(raw: *mut c_void) {
        // SAFETY: `Run::submit` boxed the lane; this is its end.
        let lane = unsafe { Box::from_raw(raw.cast::<FakeLane>()) };
        lane.live.fetch_sub(1, SeqCst);
    }
    pub unsafe extern "C" fn cancelled(raw: *mut c_void, _: bool) -> i32 {
        i32::from(lane(raw).cancelled.load(SeqCst))
    }
    pub unsafe extern "C" fn fail(raw: *mut c_void, reason: u32) {
        lane(raw).reason.store(reason, SeqCst);
    }
    pub unsafe extern "C" fn device_usable(
        _: *mut c_void,
        _: *mut c_void,
        _: *mut GufoSchedulerBytes,
    ) -> bool {
        true
    }
    pub unsafe extern "C" fn align_prompt(
        _: *mut c_void,
        _: *mut c_void,
        _: *mut usize,
        _: *mut usize,
    ) -> i32 {
        NO
    }
    pub unsafe extern "C" fn shared_tokens(
        raw: *mut c_void,
        _: *mut c_void,
        tokens: *mut usize,
    ) -> i32 {
        if model(lane(raw).model.cast()).fault == Fault::SharedPrefix {
            // SAFETY: writable for the call.
            unsafe { *tokens = 6 };
        }
        YES
    }
    pub unsafe extern "C" fn cached_tokens(_: *mut c_void, _: *mut c_void, _: *mut usize) -> i32 {
        YES
    }
    pub unsafe extern "C" fn share_checkpoint(
        _: *mut c_void,
        tokens: usize,
        position: *mut usize,
    ) -> i32 {
        // SAFETY: writable for the call.
        unsafe { *position = tokens };
        YES
    }
    pub unsafe extern "C" fn pending_publication(
        _: *mut c_void,
        _: *mut c_void,
        _: u64,
        _: *mut GufoSchedulerPublication,
    ) -> i32 {
        NO
    }
    pub unsafe extern "C" fn warm_disk(_: *mut c_void, _: *mut c_void, _: i64) -> i32 {
        NO
    }
    pub unsafe extern "C" fn disk_warm(_: *mut c_void) -> bool {
        true
    }
    pub unsafe extern "C" fn reserve_state(_: *mut c_void, _: *mut c_void, _: usize) -> i32 {
        YES
    }
    pub unsafe extern "C" fn extend_state(
        _: *mut c_void,
        raw: *mut c_void,
        _: usize,
        _: usize,
    ) -> i32 {
        if lane(raw).starved.load(SeqCst) { NO } else { YES }
    }
    pub unsafe extern "C" fn state_bytes(_: *mut c_void) -> u64 {
        0
    }
    pub unsafe extern "C" fn admit(
        context: *mut c_void,
        _: *mut c_void,
        admit: *const GufoSchedulerAdmit,
        admission: *mut GufoSchedulerAdmission,
    ) -> i32 {
        // SAFETY: both are valid for the call, which takes over the watch.
        unsafe {
            crate::ffi::gufo_scheduler_watch_free((*admit).watch);
            let model = model(context);
            let earlier = model.admissions.fetch_add(1, SeqCst);
            let third = earlier == 2;
            if third && model.fault == Fault::RoundInAdmission {
                faulty_rounds(model, (*admit).round);
            }
            (*admission).prompt_tokens = 8;
            if model.fault == Fault::SharedPrefix {
                (*admission).position = 2;
                (*admission).cached_prompt_tokens = 2;
            }
            if model.fault == Fault::SlowShortPass {
                (*admission).position = CACHED[earlier];
                (*admission).prompt_tokens = CACHED[earlier] + 1;
            }
        }
        YES
    }
    pub unsafe extern "C" fn prepare_batch(_: *mut c_void) -> i32 {
        YES
    }
    pub unsafe extern "C" fn prefill(
        raw: *mut c_void,
        _: usize,
        layer_groups: usize,
        round: GufoSchedulerRound,
        prefill: *mut GufoSchedulerPrefill,
    ) -> i32 {
        let model = model(lane(raw).model.cast());
        if model.fault == Fault::DeepStack {
            use_stack();
        }
        model.layer_groups.lock().unwrap().push(layer_groups);
        // The third request's pass overflows the total, or runs the rounds.
        let earlier = model.prefills.fetch_add(1, SeqCst);
        let third = earlier == 2;
        let partial = earlier == 0 && model.fault == Fault::SharedPrefix;
        while partial && !model.released.load(SeqCst) {
            std::thread::yield_now();
        }
        if third && model.fault == Fault::RoundInPrefill {
            faulty_rounds(model, round);
        }
        let mut consumed_tokens = if third && model.fault == Fault::Prefill {
            usize::MAX
        } else {
            model.pass_tokens.load(SeqCst)
        };
        std::thread::sleep(Duration::from_millis(model.pass_ms.load(SeqCst)));
        if model.fault == Fault::RoundInEachPass
            && let Some(run) = round.run
        {
            // SAFETY: the round is callable during the call that lends it.
            assert!(unsafe { run(round.context) });
        }
        let mut position = 8;
        if model.fault == Fault::SlowShortPass {
            std::thread::sleep(Duration::from_millis(300));
            consumed_tokens = 1;
            position = CACHED[earlier] + 1;
        }
        // SAFETY: writable for the call.
        unsafe {
            *prefill = GufoSchedulerPrefill {
                consumed_tokens,
                position: if partial { 4 } else { position },
                decode_ready: !partial,
                prefill_complete: !partial,
            };
        }
        YES
    }
    pub unsafe extern "C" fn decode(
        context: *mut c_void,
        step: u32,
        rows: *mut GufoSchedulerRow,
        count: usize,
        _: usize,
    ) -> i32 {
        let model = model(context);
        if step == STEP_PREVIEW {
            return YES;
        }
        model.decoded.fetch_add(1, SeqCst);
        // Real steps take time; the other requests arrive meanwhile.
        std::thread::sleep(Duration::from_millis(model.step_ms.load(SeqCst)));
        // SAFETY: `count` rows, writable for the call.
        let rows = unsafe { std::slice::from_raw_parts_mut(rows, count) };
        let names = rows.iter().map(|row| lane(row.lane).name).collect();
        model.batches.lock().unwrap().push(names);
        for row in rows {
            let lane = lane(row.lane);
            match model.fault {
                Fault::FailedStepOfCancelled => {
                    lane.cancelled.store(true, SeqCst);
                    return FAILED;
                }
                Fault::FailedStepPastDeadline => {
                    std::thread::sleep(Duration::from_millis(300));
                    return FAILED;
                }
                _ => {}
            }
            row.tokens = &raw const lane.token;
            row.token_count = 1;
            row.batched = count > 1;
            if model.overflow.load(SeqCst) {
                row.draft_rounds = usize::MAX;
            }
        }
        YES
    }
    pub unsafe extern "C" fn keep_logprobs(
        _: *mut c_void,
        _: *mut c_void,
        _: *const c_void,
        _: *mut *const c_void,
        _: *mut usize,
    ) -> i32 {
        YES
    }
    pub unsafe extern "C" fn snapshot(raw: *mut c_void, _: bool) -> i32 {
        let looks = &lane(raw).captures;
        let left = looks.load(SeqCst);
        looks.store(left.saturating_sub(1), SeqCst);
        if left > 0 { NO } else { YES }
    }
    pub unsafe extern "C" fn held_text(_: *mut c_void, _: *mut GufoSchedulerBytes) -> i32 {
        YES
    }
    pub unsafe extern "C" fn decode_text(
        _: *mut c_void,
        _: *mut c_void,
        _: *const u32,
        _: usize,
        _: *mut GufoSchedulerBytes,
    ) -> i32 {
        YES
    }
    pub unsafe extern "C" fn finish(_: *mut c_void, _: u32, _: *mut GufoSchedulerNumbers) -> i32 {
        YES
    }
    pub unsafe extern "C" fn record(
        _: *mut c_void,
        _: *mut c_void,
        _: *const GufoSchedulerNumbers,
        _: f64,
    ) {
    }
    pub unsafe extern "C" fn same(a: *mut c_void, b: *mut c_void) -> bool {
        lane(a).adapters == lane(b).adapters
    }
    pub unsafe extern "C" fn idle(_: *mut c_void) {}
    pub unsafe extern "C" fn poll_device_lost(_: *mut c_void) -> bool {
        false
    }
    pub unsafe extern "C" fn prompt_bytes_available(_: *mut c_void, _: *mut usize) -> bool {
        false
    }
    pub unsafe extern "C" fn log_enabled(level: u32) -> bool {
        level == Level::Error as u32
    }
    pub unsafe extern "C" fn log(_: u32, _: GufoSchedulerBytes, _: GufoSchedulerBytes) {}
}

pub fn host(model: &Model) -> GufoSchedulerHost {
    GufoSchedulerHost {
        context: (&raw const *model).cast_mut().cast(),
        release: table::release,
        cancelled: table::cancelled,
        fail: table::fail,
        device_usable: table::device_usable,
        align_prompt: table::align_prompt,
        shared_tokens: table::shared_tokens,
        cached_tokens: table::cached_tokens,
        share_checkpoint: table::share_checkpoint,
        pending_publication: table::pending_publication,
        warm_disk: table::warm_disk,
        disk_warm: table::disk_warm,
        reserve_state: table::reserve_state,
        extend_state: table::extend_state,
        state_bytes: table::state_bytes,
        admit: table::admit,
        prepare_batch: table::prepare_batch,
        prefill: table::prefill,
        decode: table::decode,
        keep_logprobs: table::keep_logprobs,
        snapshot: table::snapshot,
        held_text: table::held_text,
        decode_text: table::decode_text,
        finish: table::finish,
        record: table::record,
        same_adapters: table::same,
        same_decode_group: table::same,
        idle: table::idle,
        poll_device_lost: table::poll_device_lost,
        prompt_bytes_available: table::prompt_bytes_available,
        log_enabled: table::log_enabled,
        log: table::log,
    }
}

/// Series that nothing renders, one of each name.
fn series(registry: &Registry, kind: Kind, name: &str) -> &'static Value {
    let bounds: &[f64] = if kind == Kind::Histogram { &[1.0] } else { &[] };
    let family = registry.add_family(kind, name, name, bounds).ok().unwrap();
    let series: &'static _ = Box::leak(Box::new(family.add_series(&[]).ok().unwrap()));
    &series.value
}

pub fn metrics() -> (Metrics, SlotMetrics) {
    let registry = Registry::new();
    let count = |name| series(&registry, Kind::CounterU64, name);
    let seconds = |name| series(&registry, Kind::Histogram, name);
    let metrics = Metrics {
        device_lost: count("a"),
        prompt_tokens: count("b"),
        generated_tokens: count("c"),
        draft_rounds: count("d"),
        draft_tokens: count("e"),
        draft_accepted_tokens: count("f"),
        lookup_tokens: count("g"),
        lookup_accepted_tokens: count("h"),
        requests_processing: series(&registry, Kind::GaugeI64, "i"),
        requests_deferred: series(&registry, Kind::GaugeI64, "j"),
        queue_seconds: seconds("k"),
        first_token_seconds: seconds("l"),
        inter_token_seconds: seconds("m"),
        logical_prompt_tokens: count("n"),
        prefix_cache_queries: count("o"),
        prefix_cache_hits: count("p"),
        request_preemptions: count("q"),
    };
    let slot = SlotMetrics {
        prompt_tokens: count("r"),
        prefill_seconds: series(&registry, Kind::CounterF64, "s"),
        generated_tokens: count("t"),
        decode_seconds: series(&registry, Kind::CounterF64, "u"),
        draft_tokens: count("v"),
        draft_accepted_tokens: count("w"),
    };
    (metrics, slot)
}

pub fn gauge(value: &Value) -> i64 {
    let Value::I64(value) = value else { panic!("not a signed gauge") };
    value.load(SeqCst)
}

/// How a request ended, for its client.
#[derive(Debug, PartialEq, Eq)]
struct Ending {
    failed: bool,
    cancelled: bool,
    reason: u32,
    tokens: usize,
}

impl Model {
    pub fn new(fault: Fault) -> Box<Self> {
        Box::new(Self {
            fault,
            overflow: AtomicBool::new(false),
            released: AtomicBool::new(false),
            after_panic: Mutex::default(),
            decoded: AtomicUsize::new(0),
            batches: Mutex::default(),
            admissions: AtomicUsize::new(0),
            prefills: AtomicUsize::new(0),
            pass_tokens: AtomicUsize::new(8),
            pass_ms: AtomicU64::new(0),
            step_ms: AtomicU64::new(1),
            layer_groups: Mutex::default(),
            live: Arc::default(),
        })
    }
}

/// Three sessions, and no timer that could hide a lost wake-up.
pub fn options() -> GufoSchedulerOptions {
    let hour = 3_600_000;
    GufoSchedulerOptions {
        host: std::ptr::null(),
        metrics: std::ptr::null(),
        slots: std::ptr::null(),
        plans: std::ptr::null(),
        // A prompt of 8 tokens beside decoders runs in two groups.
        profile: GufoSchedulerProfile {
            unit_tokens: 1,
            pass_tokens: 8,
            max_layer_groups: 2,
            max_yield_decode_width: 3,
            shared_pass_tokens: 0,
        },
        capacity: 3,
        max_pending_requests: 8,
        max_pending_requests_per_client: 8,
        max_output_bytes_per_request: 1 << 20,
        max_buffered_output_bytes_per_request: 1 << 20,
        max_buffered_output_bytes_total: 1 << 20,
        device_probe_interval_ms: hour,
        idle_interval_ms: hour,
        stall_timeout_ms: 4 * hour,
        restore_beside_decoders_after_us: 0,
        restore_beside_rounds: 0.0,
        batched_multi_token_decode_max_width: 0,
        shared_prefix_min_tokens: usize::MAX,
        log_progress: false,
        shared_state: false,
        restores_beside_decode: true,
        incremental_prefill: true,
        skip_final_advance: false,
        incremental_text_is_exact: true,
        multi_token_decode: true,
        constrained_multi_token_decode: false,
        batched_multi_token_decode: true,
    }
}

struct Run {
    scheduler: Option<Scheduler>,
    metrics: Metrics,
    model: Box<Model>,
    live: Arc<AtomicUsize>,
}

impl Run {
    fn new(fault: Fault) -> Self {
        let model = Model::new(fault);
        let (metrics, slot) = metrics();
        // Rounds step one request at a time, other steps all of them.
        let batched = fault == Fault::Decode;
        let plans = (1..=3)
            .map(|rows| GufoSchedulerPlan { width: if batched { rows } else { 1 }, batched })
            .collect();
        let host = Host::new(host(&model));
        let scheduler =
            Scheduler::start(host, Settings::new(options()), metrics, vec![slot; 3], plans);
        let live = Arc::clone(&model.live);
        Self { scheduler, metrics, model, live }
    }

    fn submit(
        &self,
        token_limit: usize,
        deadline: Option<Duration>,
    ) -> Result<Client, GufoSchedulerRefusal> {
        let shared = &self.scheduler.as_ref().unwrap().shared;
        let raw = Box::into_raw(Box::new(FakeLane::new(&self.model, 'r')));
        let now = Instant::now();
        let prompt_tokens = match self.model.fault {
            Fault::SlowShortPass => CACHED[self.model.admissions.load(SeqCst)] + 1,
            _ => 8,
        };
        let request = shared.submit(Submission {
            lane: shared.common.host.lane(raw.cast()),
            id: shared.next_id(),
            options: RequestOptions {
                client_id: String::new(),
                start: now,
                stream_start: None,
                deadline: deadline.map(|deadline| now + deadline),
                cache_prompt: self.model.fault == Fault::SharedPrefix,
                cache_capture: self.model.fault == Fault::SharedPrefix,
                align_prompt: false,
                adapted: false,
                external_cancellation: true,
                publish_pieces: false,
                publish_progress: false,
            },
            stops: StopFilter::new(Vec::new()),
            prompt_tokens,
            token_limit,
            memory: PromptMemory { state_bytes: 0, budget_bytes: 0, host_shortfall: None },
        })?;
        Ok(Client { consumer: Consumer::new(request), lane: raw })
    }

    /// Until every request so far has decoded.
    fn until_decoding(&self) {
        let passed = self.model.decoded.load(SeqCst) + 4;
        while self.model.decoded.load(SeqCst) < passed {
            std::thread::yield_now();
        }
    }

    /// Stops the scheduler, and checks that nothing is left of any request.
    fn end(mut self) {
        drop(self.scheduler.take());
        assert_eq!(self.live.load(SeqCst), 0, "every lane is released");
        assert_eq!(gauge(self.metrics.requests_processing), 0);
        assert_eq!(gauge(self.metrics.requests_deferred), 0);
    }
}

struct Client {
    consumer: Consumer,
    lane: *const FakeLane,
}

impl Client {
    #[allow(unsafe_code)]
    fn cancel(&self) {
        // SAFETY: the consumer keeps the lane.
        unsafe { &*self.lane }.cancelled.store(true, SeqCst);
    }

    #[allow(unsafe_code)]
    fn wait(mut self) -> Ending {
        let event = self.consumer.next(false);
        assert_eq!(event.kind, EVENT_END);
        // SAFETY: the consumer keeps the lane.
        let reason = unsafe { &*self.lane }.reason.load(SeqCst);
        Ending {
            failed: event.failed,
            cancelled: event.numbers.cancelled,
            reason,
            tokens: event.token_count,
        }
    }
}

/// Runs `test` on its own thread, so that a wait without an end fails it.
fn within_seconds(seconds: u64, test: impl FnOnce() + Send + 'static) {
    let (done, finished) = mpsc::channel();
    let thread = std::thread::spawn(move || {
        test();
        let _ = done.send(());
    });
    let waited = finished.recv_timeout(Duration::from_secs(seconds));
    assert_ne!(waited, Err(mpsc::RecvTimeoutError::Timeout), "a wait did not end");
    thread.join().unwrap();
}

/// Whoever is running, being worked on or queued when the worker panics gets
/// an error, and so does whoever comes later.
fn every_client_hears_of_a_panic(fault: Fault) {
    within_seconds(20, move || {
        let run = Run::new(fault);
        let mut clients: Vec<_> = (0..2).map(|_| run.submit(usize::MAX, None).unwrap()).collect();
        while run.model.prefills.load(SeqCst) < 2 {
            std::thread::yield_now();
        }
        run.until_decoding();
        if fault == Fault::Decode {
            run.model.overflow.store(true, SeqCst);
        }
        // One gets the last session, one is queued, unless the panic comes first.
        clients.extend((0..2).filter_map(|_| run.submit(usize::MAX, None).ok()));
        for client in clients {
            let ending = client.wait();
            assert!(ending.failed && !ending.cancelled, "{ending:?}");
            assert!([REASON_INTERNAL, REASON_DEVICE_LOST].contains(&ending.reason), "{ending:?}");
        }
        let shared = Arc::clone(&run.scheduler.as_ref().unwrap().shared);
        while !shared.device_lost() {
            std::thread::yield_now();
        }
        // The worker lets go of a request shortly after its client hears.
        let leased = run.model.admissions.load(SeqCst);
        while run.live.load(SeqCst) > leased {
            std::thread::yield_now();
        }
        assert!(leased >= 2);
        assert_eq!(run.live.load(SeqCst), leased, "a lane with a lease stays until the end");
        let refusal = run.submit(1, None).err().unwrap();
        assert_eq!(refusal.kind, REFUSED_DEVICE_LOST);
        drop(shared);
        if matches!(fault, Fault::RoundInPrefill | Fault::RoundInAdmission) {
            let after = run.model.after_panic.lock().unwrap().clone();
            assert_eq!(after, [false, false], "no round runs after a panic");
        }
        run.end();
    });
}

#[test]
fn a_panic_in_a_decode_step_ends_every_request() {
    every_client_hears_of_a_panic(Fault::Decode);
}

#[test]
fn a_panic_in_a_prompt_pass_ends_every_request() {
    every_client_hears_of_a_panic(Fault::Prefill);
}

#[test]
fn a_panic_in_a_round_between_layer_groups_ends_every_request() {
    every_client_hears_of_a_panic(Fault::RoundInPrefill);
}

#[test]
fn a_panic_in_a_round_beside_a_restore_ends_every_request() {
    every_client_hears_of_a_panic(Fault::RoundInAdmission);
}

#[test]
fn a_stopped_request_does_not_end_with_the_error_of_its_last_step() {
    within_seconds(20, || {
        let run = Run::new(Fault::FailedStepOfCancelled);
        let ending = run.submit(4, None).unwrap().wait();
        assert!(ending.cancelled && !ending.failed, "{ending:?}");
        run.end();

        let run = Run::new(Fault::FailedStepPastDeadline);
        let ending = run.submit(4, Some(Duration::from_millis(200))).unwrap().wait();
        assert!(ending.failed, "{ending:?}");
        assert_eq!(ending.reason, REASON_DEADLINE);
        run.end();
    });
}

/// The first request continues a state that the second cannot restore. The
/// second then waits for the first one's next checkpoint however little that
/// saves: computing sampled tokens as a prompt can change a recurrent state.
#[test]
fn a_request_shares_the_checkpoint_of_a_deeper_leader() {
    within_seconds(20, || {
        let run = Run::new(Fault::SharedPrefix);
        let leader = run.submit(2, None).unwrap();
        let mut follower = run.submit(2, None).unwrap();
        run.model.released.store(true, SeqCst);
        assert!(!leader.wait().failed);
        let event = follower.consumer.next(false);
        assert!(event.kind == EVENT_END && !event.failed);
        assert!(event.numbers.shared_prefix_wait_ms > 0.0, "the second request waited");
        drop(follower);
        run.end();
    });
}

#[test]
fn a_model_has_the_stack_of_a_cpp_thread() {
    within_seconds(20, || {
        let run = Run::new(Fault::DeepStack);
        let ending = run.submit(2, None).unwrap().wait();
        assert!(!ending.failed && ending.tokens == 2, "{ending:?}");
        run.end();
    });
}

#[test]
fn a_short_pass_is_measured_at_the_depth_it_started_from() {
    within_seconds(20, || {
        let run = Run::new(Fault::SlowShortPass);
        let running = run.submit(usize::MAX, None).unwrap();
        run.until_decoding();
        // Beside the decoder: near the start of its context, where the slow
        // pass says little, and as deep as that pass.
        for _ in 0..2 {
            let ending = run.submit(1, None).unwrap().wait();
            assert!(!ending.failed, "{ending:?}");
        }
        running.cancel();
        assert!(running.wait().cancelled);
        assert_eq!(*run.model.layer_groups.lock().unwrap(), [1, 1, 2]);
        run.end();
    });
}

#[test]
fn a_queued_request_ends_at_its_deadline_while_every_session_is_taken() {
    within_seconds(20, || {
        let run = Run::new(Fault::None);
        let running: Vec<_> = (0..3).map(|_| run.submit(usize::MAX, None).unwrap()).collect();
        while run.model.prefills.load(SeqCst) < 3 {
            std::thread::yield_now();
        }
        let ending = run.submit(1, Some(Duration::from_millis(50))).unwrap().wait();
        assert!(ending.failed && !ending.cancelled, "{ending:?}");
        assert_eq!(ending.reason, REASON_DEADLINE);
        assert_eq!(run.model.admissions.load(SeqCst), 3, "it never had a session");
        for client in &running {
            client.cancel();
        }
        for client in running {
            assert!(client.wait().cancelled);
        }
        run.end();
    });
}

#[test]
fn no_wake_up_depends_on_a_timer() {
    // Idle ticks, probes and the stall monitor come an hour or a minute apart.
    within_seconds(20, || {
        for _ in 0..50 {
            let run = Run::new(Fault::None);
            for _ in 0..3 {
                let ending = run.submit(2, None).unwrap().wait();
                let reason = NO_REASON;
                assert_eq!(ending, Ending { failed: false, cancelled: false, reason, tokens: 2 });
            }
            run.end();
        }
    });
}
