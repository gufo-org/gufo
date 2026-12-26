//! Only for tests, with the cargo feature `test-interface`: the Rust side of
//! `gufo/text_backend_testing.h` in `tests/support/text`. C++ tests run the
//! product's requests with it, on the scheduler or on a C++ fake.

use crate::calls::{Caller, Chat, Completion, Model, OwnSampling, Prepared, Sampling};
use crate::error::Stop;
use crate::model::*;
use crate::request::{Backend, Budget, Listener, Run, Source, Start};
use crate::result::{ComponentCache, Generated, Logprob};
use crate::scheduled::{OnScheduler, Requests, Scheduled, Submit};
use gufo_ffi::{Text, export_free, guard, guard_or, input, try_box};
use gufo_text_scheduler::{
    GufoSchedulerNumbers, GufoSchedulerSession, GufoSchedulerStats, Progress,
};
use std::ffi::c_void;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// `GUFO_TEXT_MODEL_UNKNOWN`, which the product only reads.
const GUFO_TEXT_MODEL_UNKNOWN: u32 = 7;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoTestTextEvents {
    pub context: *mut c_void,
    pub start: unsafe extern "C" fn(context: *mut c_void) -> bool,
    pub piece: unsafe extern "C" fn(
        context: *mut c_void,
        text: Text,
        logprobs: *const GufoTextModelLogprobs,
    ) -> bool,
    pub progress: unsafe extern "C" fn(
        context: *mut c_void,
        total: usize,
        cached: usize,
        processed: usize,
        time_ms: i64,
    ) -> bool,
}

#[repr(C)]
pub struct GufoTestTextGenerated {
    pub text: Text,
    pub stop_sequence: Text,
    pub client_id: Text,
    pub execution_plan: Text,
    pub cache_miss_reason: Text,
    pub numbers: GufoSchedulerNumbers,
    pub reasoning_tokens: usize,
    pub capacity: usize,
    pub tokens: *const u32,
    pub token_count: usize,
    pub piece_ends: *const usize,
    pub piece_end_count: usize,
    pub logprobs: *const GufoTextModelLogprobs,
    pub logprobs_count: usize,
    pub incremental_prefill: bool,
    pub recorded: bool,
    pub has_component_cache: bool,
    pub component_reuse: Text,
    pub component_captures: u64,
    pub component_captured_bytes: u64,
    pub component_ledger_bytes: u64,
    pub component_cache_json: Text,
}

type GufoTestTextGeneratedFn =
    unsafe extern "C" fn(out: *mut c_void, generated: *const GufoTestTextGenerated);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoTestTextStart {
    pub max_tokens: usize,
    pub observe: bool,
    pub return_progress: bool,
    pub cancel: GufoTextModelCancel,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct GufoTestTextBudget {
    pub budget_bytes: usize,
    pub used_bytes: usize,
    pub available_bytes: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoTestTextScript {
    pub context: *mut c_void,
    pub start: unsafe extern "C" fn(
        run: *mut c_void,
        start: *const GufoTestTextStart,
        whole: bool,
        out: *const GufoTextModelOut,
    ) -> bool,
    pub run: unsafe extern "C" fn(
        run: *mut c_void,
        events: *const GufoTestTextEvents,
        generated: GufoTestTextGeneratedFn,
        generated_out: *mut c_void,
        out: *const GufoTextModelOut,
    ) -> bool,
    pub cancel: unsafe extern "C" fn(run: *mut c_void),
    pub release: unsafe extern "C" fn(run: *mut c_void),
    pub sessions: unsafe extern "C" fn(
        context: *mut c_void,
        session: unsafe extern "C" fn(*mut c_void, *const GufoSchedulerSession),
        out: *mut c_void,
    ),
    pub speculative: unsafe extern "C" fn(context: *mut c_void) -> bool,
    pub stats: unsafe extern "C" fn(context: *mut c_void, stats: *mut GufoSchedulerStats),
    pub prompt_budget:
        unsafe extern "C" fn(context: *mut c_void, budget: *mut GufoTestTextBudget) -> bool,
    pub device_lost: unsafe extern "C" fn(context: *mut c_void) -> bool,
}

#[repr(C)]
pub struct GufoTestTextSubmit {
    pub caller: GufoTextModelCaller,
    pub lane: GufoTextModelLane,
    pub max_tokens: usize,
    pub stops: *const Text,
    pub stop_count: usize,
    pub observe: bool,
    pub return_progress: bool,
    pub age_ns: i64,
    pub deadline_ns: i64,
}

impl GufoTestTextStart {
    fn read(self) -> Start {
        Start {
            max_tokens: self.max_tokens,
            observe: self.observe,
            return_progress: self.return_progress,
            cancel: self.cancel,
        }
    }
}

/// # Safety
/// `view` is valid for `'a`.
#[allow(unsafe_code)]
unsafe fn bytes<'a>(view: Text) -> &'a [u8] {
    // SAFETY: the caller's contract.
    unsafe { view.get() }.unwrap_or_default()
}

/// # Safety
/// `view` is valid during the call.
#[allow(unsafe_code)]
unsafe fn string(view: Text) -> String {
    // SAFETY: the caller's contract.
    String::from_utf8_lossy(unsafe { bytes(view) }).into_owned()
}

/// Reports why a call failed.
///
/// # Safety
/// `out` is null or live with its callbacks.
#[allow(unsafe_code)]
unsafe fn fail(out: *const GufoTextModelOut, stop: &Stop) {
    let mut failure = GufoTextModelFailure {
        kind: GUFO_TEXT_MODEL_UNKNOWN,
        message: Text::EMPTY,
        status: 0,
        code: Text::EMPTY,
        error: 0,
        has_required_bytes: false,
        has_remaining_bytes: false,
        required_bytes: 0,
        remaining_bytes: 0,
        has_sizes: false,
        prompt_tokens: 0,
        max_prompt_tokens: 0,
    };
    let (kind, message): (u32, &[u8]) = match stop {
        Stop::Missing => (GUFO_TEXT_MODEL_MISSING, &[]),
        Stop::Rejected { status, code, text } => {
            failure.status = i32::from(*status);
            failure.code = Text::within(code.as_bytes());
            (GUFO_TEXT_MODEL_REJECTED, text)
        }
        Stop::TooLong { message, sizes } => {
            if let Some((prompt, most)) = *sizes {
                failure.has_sizes = true;
                failure.prompt_tokens = prompt;
                failure.max_prompt_tokens = most;
            }
            (GUFO_TEXT_MODEL_TOO_LONG, message)
        }
        Stop::Invalid(message) => (GUFO_TEXT_MODEL_INVALID, message),
        Stop::Generation(refusal) => {
            // The enum's order is the interface's.
            failure.error = refusal.code as u32;
            failure.has_required_bytes = refusal.required_bytes.is_some();
            failure.required_bytes = refusal.required_bytes.unwrap_or(0);
            failure.has_remaining_bytes = refusal.remaining_bytes.is_some();
            failure.remaining_bytes = refusal.remaining_bytes.unwrap_or(0);
            (GUFO_TEXT_MODEL_GENERATION, &refusal.message)
        }
        Stop::Threw(message) => (GUFO_TEXT_MODEL_THREW, message),
        Stop::Unknown => (GUFO_TEXT_MODEL_UNKNOWN, &[]),
    };
    failure.kind = kind;
    failure.message = Text::within(message);
    // SAFETY: the caller's contract.
    unsafe {
        if let Some(out) = out.as_ref() {
            (out.failed)(out.out, &raw const failure);
        }
    }
}

/// `value`, or null after `out` heard why not.
///
/// # Safety
/// As for `fail`.
#[allow(unsafe_code)]
unsafe fn handle<T>(value: Result<T, Stop>, out: *const GufoTextModelOut) -> *mut T {
    match value {
        Ok(value) => try_box(value),
        Err(stop) => {
            // SAFETY: the caller's contract.
            unsafe { fail(out, &stop) };
            std::ptr::null_mut()
        }
    }
}

/// Token probabilities with their views.
struct Rows {
    entries: Vec<Vec<GufoTextModelLogprob>>,
}

impl Rows {
    fn new<'a>(tokens: impl Iterator<Item = &'a [Logprob]>) -> Self {
        let entry = |entry: &Logprob| GufoTextModelLogprob {
            token: Text::within(&entry.token),
            logprob: entry.logprob,
            id: entry.id,
        };
        Self { entries: tokens.map(|token| token.iter().map(entry).collect()).collect() }
    }

    fn views(&self) -> Vec<GufoTextModelLogprobs> {
        self.entries
            .iter()
            .map(|row| GufoTextModelLogprobs { entries: row.as_ptr(), count: row.len() })
            .collect()
    }
}

/// # Safety
/// `token` and what it points to are valid during the call.
#[allow(unsafe_code)]
unsafe fn logprobs(token: &GufoTextModelLogprobs) -> Vec<Logprob> {
    // SAFETY: the caller's contract.
    unsafe {
        input(token.entries, token.count)
            .unwrap_or_default()
            .iter()
            .map(|entry| Logprob {
                token: bytes(entry.token).to_vec(),
                logprob: entry.logprob,
                id: entry.id,
            })
            .collect()
    }
}

/// # Safety
/// `give` may be called with `out`.
#[allow(unsafe_code)]
unsafe fn give_generated(result: &Generated, give: GufoTestTextGeneratedFn, out: *mut c_void) {
    let rows = Rows::new(result.logprobs.iter().map(Vec::as_slice));
    let views = rows.views();
    let none = ComponentCache::default();
    let cache = result.component_cache.as_ref().unwrap_or(&none);
    let generated = GufoTestTextGenerated {
        text: Text::within(&result.text),
        stop_sequence: Text::within(&result.stop_sequence),
        client_id: Text::within(result.client_id.as_bytes()),
        execution_plan: Text::within(result.execution_plan.as_bytes()),
        cache_miss_reason: Text::within(result.cache_miss_reason.as_bytes()),
        numbers: result.numbers,
        reasoning_tokens: result.reasoning_tokens,
        capacity: result.capacity,
        tokens: result.tokens.as_ptr(),
        token_count: result.tokens.len(),
        piece_ends: result.piece_ends.as_ptr(),
        piece_end_count: result.piece_ends.len(),
        logprobs: views.as_ptr(),
        logprobs_count: views.len(),
        incremental_prefill: result.incremental_prefill,
        recorded: result.recorded,
        has_component_cache: result.component_cache.is_some(),
        component_reuse: Text::within(cache.reuse.as_bytes()),
        component_captures: cache.captures,
        component_captured_bytes: cache.captured_bytes,
        component_ledger_bytes: cache.ledger_bytes,
        component_cache_json: Text::within(cache.json.as_bytes()),
    };
    // SAFETY: the caller's contract; the views live until it returns.
    unsafe { give(out, &raw const generated) };
}

/// # Safety
/// `generated` and what it points to are valid during the call.
#[allow(unsafe_code)]
unsafe fn take_generated(generated: &GufoTestTextGenerated) -> Generated {
    // SAFETY: the caller's contract.
    unsafe {
        Generated {
            text: bytes(generated.text).to_vec(),
            logprobs: input(generated.logprobs, generated.logprobs_count)
                .unwrap_or_default()
                .iter()
                .map(|token| logprobs(token))
                .collect(),
            tokens: input(generated.tokens, generated.token_count).unwrap_or_default().to_vec(),
            piece_ends: input(generated.piece_ends, generated.piece_end_count)
                .unwrap_or_default()
                .to_vec(),
            stop_sequence: bytes(generated.stop_sequence).to_vec(),
            numbers: generated.numbers,
            reasoning_tokens: generated.reasoning_tokens,
            capacity: generated.capacity,
            execution_plan: string(generated.execution_plan),
            client_id: string(generated.client_id),
            cache_miss_reason: string(generated.cache_miss_reason),
            incremental_prefill: generated.incremental_prefill,
            component_cache: generated.has_component_cache.then(|| ComponentCache {
                reuse: string(generated.component_reuse),
                captures: generated.component_captures,
                captured_bytes: generated.component_captured_bytes,
                ledger_bytes: generated.component_ledger_bytes,
                json: string(generated.component_cache_json),
            }),
            recorded: generated.recorded,
        }
    }
}

/// A C++ caller's callbacks as a listener.
struct Events(GufoTestTextEvents);

#[allow(unsafe_code)]
impl Listener for Events {
    fn start(&mut self) -> bool {
        // SAFETY: the caller of `gufo_test_text_run` keeps them callable.
        unsafe { (self.0.start)(self.0.context) }
    }

    fn piece(&mut self, text: &[u8], logprobs: Option<&[Logprob]>) -> bool {
        let rows = Rows::new(logprobs.into_iter());
        let views = rows.views();
        let logprobs = views.first().map_or(std::ptr::null(), std::ptr::from_ref);
        // SAFETY: as in `start`; the views live until it returns.
        unsafe { (self.0.piece)(self.0.context, Text::within(text), logprobs) }
    }

    fn progress(&mut self, progress: Progress) -> bool {
        let Progress { total, cached, processed, time_ms } = progress;
        // SAFETY: as in `start`.
        unsafe { (self.0.progress)(self.0.context, total, cached, processed, time_ms) }
    }
}

/// The listener behind the callbacks of a script's run, and whether it hears
/// progress.
struct Heard<'l>(&'l mut dyn Listener, bool);

/// # Safety
/// `context` is a live `Heard` that nothing else uses.
#[allow(unsafe_code)]
unsafe fn heard<'a>(context: *mut c_void) -> &'a mut Heard<'a> {
    // SAFETY: the caller's contract.
    unsafe { &mut *context.cast::<Heard<'a>>() }
}

#[allow(unsafe_code)]
unsafe extern "C" fn on_start(context: *mut c_void) -> bool {
    // SAFETY: `ScriptedRun::run` pairs the callbacks with its `Heard`.
    guard(false, || unsafe { heard(context) }.0.start())
}

#[allow(unsafe_code)]
unsafe extern "C" fn on_piece(
    context: *mut c_void,
    text: Text,
    token: *const GufoTextModelLogprobs,
) -> bool {
    guard(false, || {
        // SAFETY: as in `on_start`; the views are valid during the callback.
        unsafe {
            let token = token.as_ref().map(|token| logprobs(token));
            heard(context).0.piece(bytes(text), token.as_deref())
        }
    })
}

#[allow(unsafe_code)]
unsafe extern "C" fn on_progress(
    context: *mut c_void,
    total: usize,
    cached: usize,
    processed: usize,
    time_ms: i64,
) -> bool {
    let progress = Progress { total, cached, processed, time_ms };
    guard(false, || {
        // SAFETY: as in `on_start`.
        let heard = unsafe { heard(context) };
        !heard.1 || heard.0.progress(progress)
    })
}

#[allow(unsafe_code)]
unsafe extern "C" fn on_generated(out: *mut c_void, generated: *const GufoTestTextGenerated) {
    guard((), || {
        // SAFETY: `ScriptedRun::run` passes a live, unshared slot.
        unsafe {
            if let (Some(slot), Some(generated)) =
                (out.cast::<Option<Generated>>().as_mut(), generated.as_ref())
            {
                *slot = Some(take_generated(generated));
            }
        }
    });
}

#[allow(unsafe_code)]
unsafe extern "C" fn on_session(out: *mut c_void, session: *const GufoSchedulerSession) {
    guard((), || {
        // SAFETY: `Scripted::sessions` passes a live, unshared list.
        unsafe {
            if let (Some(list), Some(session)) =
                (out.cast::<Vec<GufoSchedulerSession>>().as_mut(), session.as_ref())
            {
                list.push(*session);
            }
        }
    });
}

#[allow(unsafe_code)]
unsafe extern "C" fn on_failed(out: *mut c_void, failure: *const GufoTextModelFailure) {
    guard((), || {
        // SAFETY: `call` passes a live, unshared slot.
        unsafe {
            if let Some(slot) = out.cast::<Option<Stop>>().as_mut() {
                *slot = Some(failure.as_ref().map_or(Stop::Unknown, Stop::of));
            }
        }
    });
}

#[allow(unsafe_code)]
unsafe extern "C" fn no_text(_: *mut c_void, _: Text) {}

#[allow(unsafe_code)]
unsafe extern "C" fn no_tokens(_: *mut c_void, _: *const u32, _: usize) {}

fn call(run: impl FnOnce(*const GufoTextModelOut) -> bool) -> Result<(), Stop> {
    let mut stop: Option<Stop> = None;
    let out = GufoTextModelOut {
        out: (&raw mut stop).cast(),
        failed: on_failed,
        text: no_text,
        tokens: no_tokens,
    };
    let done = run(&raw const out);
    match stop {
        Some(stop) => Err(stop),
        None if done => Ok(()),
        None => Err(Stop::threw("the script did not answer")),
    }
}

/// A C++ fake as the source of a backend's requests.
struct Scripted {
    model: Model,
    script: GufoTestTextScript,
}

// SAFETY: the script's functions may be called from any thread by contract.
#[allow(unsafe_code)]
unsafe impl Send for Scripted {}
// SAFETY: as above.
#[allow(unsafe_code)]
unsafe impl Sync for Scripted {}

struct ScriptedRun {
    script: GufoTestTextScript,
    run: *mut c_void,
    /// Its progress was asked for, which the scheduler checks itself.
    progress: bool,
}

// SAFETY: as for `Scripted`.
#[allow(unsafe_code)]
unsafe impl Send for ScriptedRun {}
// SAFETY: as above.
#[allow(unsafe_code)]
unsafe impl Sync for ScriptedRun {}

impl Drop for ScriptedRun {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        // SAFETY: the script gave the run away, and this is its only release.
        unsafe { (self.script.release)(self.run) };
    }
}

#[allow(unsafe_code)]
impl Run for ScriptedRun {
    fn run(&self, listener: Option<&mut dyn Listener>) -> Result<Generated, Stop> {
        let mut heard = listener.map(|listener| Heard(listener, self.progress));
        let events = heard.as_mut().map(|heard| GufoTestTextEvents {
            context: std::ptr::from_mut(heard).cast(),
            start: on_start,
            piece: on_piece,
            progress: on_progress,
        });
        let events = events.as_ref().map_or(std::ptr::null(), std::ptr::from_ref);
        let mut generated: Option<Generated> = None;
        // SAFETY: the run is live, and what it gets outlives the call.
        call(|out| unsafe {
            (self.script.run)(self.run, events, on_generated, (&raw mut generated).cast(), out)
        })?;
        generated.ok_or_else(|| Stop::threw("the script gave no result"))
    }

    fn cancel(&self) {
        // SAFETY: the run is live.
        unsafe { (self.script.cancel)(self.run) };
    }
}

impl Scripted {
    #[allow(unsafe_code)]
    fn begin(&self, prepared: &Prepared, start: Start, whole: bool) -> Result<ScriptedRun, Stop> {
        let run = prepared.lane.ok_or_else(|| Stop::threw("the script prepared no run"))?;
        let run = ScriptedRun { script: self.script, run, progress: start.return_progress };
        let start = GufoTestTextStart {
            max_tokens: start.max_tokens,
            observe: start.observe,
            return_progress: start.return_progress,
            cancel: start.cancel,
        };
        // SAFETY: the script's contract; the run is live.
        call(|out| unsafe { (self.script.start)(run.run, &raw const start, whole, out) })?;
        Ok(run)
    }
}

#[allow(unsafe_code)]
impl Source for Scripted {
    fn start_chat(
        &self,
        caller: Caller<'_>,
        chat: &Arc<Chat>,
        start: Start,
    ) -> Result<Box<dyn Run>, Stop> {
        let prepared = chat.prepare(caller, start.observe, start.cancel)?;
        Ok(Box::new(self.begin(&prepared, start, false)?))
    }

    fn start_completion(
        &self,
        caller: Caller<'_>,
        completion: &Completion<'_>,
        start: Start,
    ) -> Result<Box<dyn Run>, Stop> {
        let prepared = self.model.prepare_completion(caller, completion, start.cancel)?;
        Ok(Box::new(self.begin(&prepared, start, false)?))
    }

    fn complete(
        &self,
        caller: Caller<'_>,
        completion: &Completion<'_>,
        start: Start,
    ) -> Result<Generated, Stop> {
        let prepared = self.model.prepare_completion(caller, completion, start.cancel)?;
        self.begin(&prepared, start, true)?.run(None)
    }

    fn sessions(&self) -> Vec<GufoSchedulerSession> {
        let mut list: Vec<GufoSchedulerSession> = Vec::new();
        // SAFETY: the script's contract; `on_session` fills the list.
        unsafe { (self.script.sessions)(self.script.context, on_session, (&raw mut list).cast()) };
        list
    }

    fn speculative(&self) -> bool {
        // SAFETY: the script's contract.
        unsafe { (self.script.speculative)(self.script.context) }
    }

    fn stats(&self) -> GufoSchedulerStats {
        let mut stats = GufoSchedulerStats::default();
        // SAFETY: the script's contract.
        unsafe { (self.script.stats)(self.script.context, &raw mut stats) };
        stats
    }

    fn prompt_budget(&self) -> Option<Budget> {
        let mut budget = GufoTestTextBudget::default();
        // SAFETY: the script's contract.
        unsafe { (self.script.prompt_budget)(self.script.context, &raw mut budget) }
            .then_some(Budget { budget_bytes: budget.budget_bytes, used_bytes: budget.used_bytes })
    }

    fn device_lost(&self) -> bool {
        // SAFETY: the script's contract.
        unsafe { (self.script.device_lost)(self.script.context) }
    }
}

/// # Safety
/// The tables are valid for the call, and their functions and contexts until
/// the backend and every request of it are gone.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_test_text_scripted(
    model: *const GufoTextModel,
    script: *const GufoTestTextScript,
) -> *mut Backend {
    guard_or(std::ptr::null_mut(), || {
        // SAFETY: the caller's contract.
        let (model, script) = unsafe { (Model::new(*model.as_ref()?), *script.as_ref()?) };
        Some(try_box(Backend::new(model, Scripted { model, script })))
    })
}

/// # Safety
/// `generated` and its views are valid for the call, and `out` is live with its
/// callbacks.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_test_text_timings(
    generated: *const GufoTestTextGenerated,
    out: *const GufoTextModelOut,
) {
    guard((), || {
        // SAFETY: the caller's contract.
        unsafe {
            if let (Some(generated), Some(out)) = (generated.as_ref(), out.as_ref()) {
                let timings = take_generated(generated).timings_json();
                (out.text)(out.out, Text::within(timings.as_bytes()));
            }
        }
    });
}

/// `GufoTestTextScheduler`: a backend whose scheduler tests reach.
pub struct TestScheduler {
    backend: Backend,
    requests: Arc<Requests>,
}

export_free! {
    /// Frees a scheduler from `gufo_test_text_scheduler_new`.
    gufo_test_text_scheduler_free(TestScheduler)
}

/// # Safety
/// As for `gufo_text_backend_new`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_test_text_scheduler_new(
    options: *const GufoTextBackendOptions,
) -> *mut TestScheduler {
    guard_or(std::ptr::null_mut(), || {
        // SAFETY: the caller's contract.
        let requests = unsafe { crate::ffi::requests(options) }?;
        let backend = Backend::new(requests.model, OnScheduler(Arc::clone(&requests)));
        Some(try_box(TestScheduler { backend, requests }))
    })
}

/// # Safety
/// `scheduler` is live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_test_text_scheduler_backend(
    scheduler: *const TestScheduler,
) -> *const Backend {
    // SAFETY: the caller's contract.
    unsafe { scheduler.as_ref() }.map_or(std::ptr::null(), |scheduler| &raw const scheduler.backend)
}

/// `GufoTestTextRequest`.
pub enum TestRequest {
    Scheduled(Box<Scheduled>),
    /// Any other, with the conversation it has, for its caller.
    Other(Box<dyn Run>, #[allow(dead_code)] Option<Arc<Chat>>),
}

impl TestRequest {
    fn get(&self) -> &dyn Run {
        match self {
            Self::Scheduled(run) => &**run,
            Self::Other(run, _) => &**run,
        }
    }
}

/// The time `nanoseconds` from `now`; `None` out of reach.
fn from_now(now: Instant, nanoseconds: i64) -> Option<Instant> {
    let distance = Duration::from_nanos(nanoseconds.unsigned_abs());
    if nanoseconds < 0 { now.checked_sub(distance) } else { now.checked_add(distance) }
}

fn internal() -> Stop {
    Stop::threw("the test's call failed internally")
}

/// # Safety
/// `caller` is null or live, and its views are valid for `'a`.
#[allow(unsafe_code)]
unsafe fn read_caller<'a>(caller: *const GufoTextModelCaller) -> Caller<'a> {
    // SAFETY: the caller's contract.
    unsafe {
        let text = |view| std::str::from_utf8(bytes(view)).unwrap_or_default();
        match caller.as_ref() {
            Some(caller) => Caller { id: text(caller.request_id), client: text(caller.client) },
            None => Caller { id: "", client: "" },
        }
    }
}

/// # Safety
/// The scheduler is live, `submit` and its views are valid for the call, and
/// its lane is given away.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_test_text_submit(
    scheduler: *const TestScheduler,
    submit: *const GufoTestTextSubmit,
    out: *const GufoTextModelOut,
) -> *mut TestRequest {
    let started = guard(Err(internal()), || {
        // SAFETY: the caller's contract.
        let (scheduler, submit, caller, stops) = unsafe {
            let (Some(scheduler), Some(submit)) = (scheduler.as_ref(), submit.as_ref()) else {
                return Err(internal());
            };
            let stops = input(submit.stops, submit.stop_count).unwrap_or_default();
            let stops = stops.iter().map(|&stop| bytes(stop).to_vec()).collect();
            (scheduler, submit, read_caller(&raw const submit.caller), stops)
        };
        let now = Instant::now();
        let lane = submit.lane.lane;
        let prepared = Prepared { lane: (!lane.is_null()).then_some(lane), facts: submit.lane };
        let how = Submit {
            start: from_now(now, submit.age_ns.saturating_neg()).unwrap_or(now),
            max_tokens: submit.max_tokens,
            observe: submit.observe,
            return_progress: submit.return_progress,
            stops,
            deadline: (submit.deadline_ns != i64::MAX)
                .then(|| from_now(now, submit.deadline_ns))
                .flatten(),
        };
        scheduler
            .requests
            .submit(caller, prepared, how)
            .map(|run| TestRequest::Scheduled(Box::new(run)))
    });
    // SAFETY: the caller's contract.
    unsafe { handle(started, out) }
}

/// # Safety
/// The backend is live, the views are valid for the call, and `chat` is given
/// away.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_test_text_start_chat(
    backend: *const Backend,
    caller: *const GufoTextModelCaller,
    chat: *mut GufoTextModelChat,
    facts: *const GufoTextModelChatFacts,
    start: *const GufoTestTextStart,
    out: *const GufoTextModelOut,
) -> *mut TestRequest {
    let started = guard(Err(internal()), || {
        // SAFETY: the caller's contract.
        unsafe {
            let (Some(backend), Some(facts), Some(start)) =
                (backend.as_ref(), facts.as_ref(), start.as_ref())
            else {
                return Err(internal());
            };
            let chat = Arc::new(backend.model.chat(chat, *facts));
            let run = backend.source().start_chat(read_caller(caller), &chat, start.read())?;
            Ok(TestRequest::Other(run, Some(chat)))
        }
    });
    // SAFETY: the caller's contract.
    unsafe { handle(started, out) }
}

/// Reads a C++ caller's raw prompt.
///
/// # Safety
/// The views of `completion` are valid during the call.
#[allow(unsafe_code)]
unsafe fn with_completion<T>(
    completion: &GufoTextModelCompletion,
    call: impl FnOnce(&Completion<'_>) -> T,
) -> T {
    // SAFETY: the caller's contract.
    unsafe {
        let own = OwnSampling::new(completion.own_sampling);
        let sampling = match completion.sampling.as_ref() {
            Some(options) => Sampling::Request(options),
            None => Sampling::Own(&own),
        };
        let stops: Vec<&[u8]> = input(completion.stops, completion.stop_count)
            .unwrap_or_default()
            .iter()
            .map(|&stop| bytes(stop))
            .collect();
        let lora: Vec<(u32, f32)> = input(completion.lora, completion.lora_count)
            .unwrap_or_default()
            .iter()
            .map(|entry| (entry.id, entry.scale))
            .collect();
        call(&Completion {
            prompt: bytes(completion.prompt),
            sampling,
            stops: &stops,
            lora: &lora,
            cache_prompt: completion.cache_prompt,
            cache_persist: completion.cache_persist,
            cache_capture: completion.cache_capture,
            ignore_eos: completion.ignore_eos,
            logprobs: completion.has_logprobs.then_some(completion.top_logprobs),
        })
    }
}

/// # Safety
/// The backend is live and the views are valid for the call.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_test_text_start_completion(
    backend: *const Backend,
    caller: *const GufoTextModelCaller,
    completion: *const GufoTextModelCompletion,
    start: *const GufoTestTextStart,
    out: *const GufoTextModelOut,
) -> *mut TestRequest {
    let started = guard(Err(internal()), || {
        // SAFETY: the caller's contract.
        unsafe {
            let (Some(backend), Some(completion), Some(start)) =
                (backend.as_ref(), completion.as_ref(), start.as_ref())
            else {
                return Err(internal());
            };
            with_completion(completion, |completion| {
                backend.source().start_completion(read_caller(caller), completion, start.read())
            })
        }
        .map(|run| TestRequest::Other(run, None))
    });
    // SAFETY: the caller's contract.
    unsafe { handle(started, out) }
}

/// Reports how a request ended.
///
/// # Safety
/// The callbacks may be called with their contexts.
#[allow(unsafe_code)]
unsafe fn ended(
    result: Result<Generated, Stop>,
    generated: GufoTestTextGeneratedFn,
    generated_out: *mut c_void,
    out: *const GufoTextModelOut,
) -> bool {
    // SAFETY: the caller's contract.
    unsafe {
        match result {
            Ok(result) => {
                give_generated(&result, generated, generated_out);
                true
            }
            Err(stop) => {
                fail(out, &stop);
                false
            }
        }
    }
}

/// # Safety
/// The backend is live, the views are valid for the call, and the callbacks
/// may be called with their contexts.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_test_text_complete(
    backend: *const Backend,
    caller: *const GufoTextModelCaller,
    completion: *const GufoTextModelCompletion,
    start: *const GufoTestTextStart,
    generated: GufoTestTextGeneratedFn,
    generated_out: *mut c_void,
    out: *const GufoTextModelOut,
) -> bool {
    let result = guard(Err(internal()), || {
        // SAFETY: the caller's contract.
        unsafe {
            let (Some(backend), Some(completion), Some(start)) =
                (backend.as_ref(), completion.as_ref(), start.as_ref())
            else {
                return Err(internal());
            };
            with_completion(completion, |completion| {
                backend.source().complete(read_caller(caller), completion, start.read())
            })
        }
    });
    // SAFETY: the caller's contract.
    unsafe { ended(result, generated, generated_out, out) }
}

/// # Safety
/// The request is live, and the callbacks may be called with their contexts.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_test_text_run(
    request: *const TestRequest,
    events: *const GufoTestTextEvents,
    generated: GufoTestTextGeneratedFn,
    generated_out: *mut c_void,
    out: *const GufoTextModelOut,
) -> bool {
    let result = guard(Err(internal()), || {
        // SAFETY: the caller's contract.
        let (request, events) = unsafe { (request.as_ref(), events.as_ref()) };
        let mut events = events.copied().map(Events);
        let listener = events.as_mut().map(|events| events as &mut dyn Listener);
        request.ok_or_else(internal)?.get().run(listener)
    });
    // SAFETY: the caller's contract.
    unsafe { ended(result, generated, generated_out, out) }
}

/// # Safety
/// The request is live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_test_text_cancel(request: *const TestRequest) {
    guard((), || {
        // SAFETY: the caller's contract.
        if let Some(request) = unsafe { request.as_ref() } {
            request.get().cancel();
        }
    });
}

export_free! {
    /// Frees a request from the calls that start one.
    gufo_test_text_free(TestRequest)
}

/// # Safety
/// The request is live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_test_text_id(request: *const TestRequest) -> u64 {
    // SAFETY: the caller's contract.
    match unsafe { request.as_ref() } {
        Some(TestRequest::Scheduled(run)) => run.request().id,
        _ => 0,
    }
}

/// # Safety
/// The request is live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_test_text_phase(request: *const TestRequest) -> u32 {
    // SAFETY: the caller's contract.
    match unsafe { request.as_ref() } {
        Some(TestRequest::Scheduled(run)) => run.request().phase(),
        _ => u32::MAX,
    }
}

/// # Safety
/// The backend is live, and `session` may be called with `out`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_test_text_sessions(
    backend: *const Backend,
    session: unsafe extern "C" fn(*mut c_void, *const GufoSchedulerSession),
    out: *mut c_void,
) {
    guard((), || {
        // SAFETY: the caller's contract.
        unsafe {
            let Some(backend) = backend.as_ref() else { return };
            for value in backend.source().sessions() {
                session(out, &raw const value);
            }
        }
    });
}

/// # Safety
/// The backend is live and `stats` writable.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_test_text_stats(
    backend: *const Backend,
    stats: *mut GufoSchedulerStats,
) {
    guard((), || {
        // SAFETY: the caller's contract.
        unsafe {
            if let (Some(backend), Some(stats)) = (backend.as_ref(), stats.as_mut()) {
                *stats = backend.source().stats();
            }
        }
    });
}

/// # Safety
/// The backend is live.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_test_text_speculative(backend: *const Backend) -> bool {
    guard(false, || {
        // SAFETY: the caller's contract.
        unsafe { backend.as_ref() }.is_some_and(|backend| backend.source().speculative())
    })
}

/// # Safety
/// The backend is live and `budget` writable.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_test_text_prompt_budget(
    backend: *const Backend,
    budget: *mut GufoTestTextBudget,
) -> bool {
    guard(false, || {
        // SAFETY: the caller's contract.
        unsafe {
            let (Some(backend), Some(budget)) = (backend.as_ref(), budget.as_mut()) else {
                return false;
            };
            let Some(value) = backend.source().prompt_budget() else { return false };
            *budget = GufoTestTextBudget {
                budget_bytes: value.budget_bytes,
                used_bytes: value.used_bytes,
                available_bytes: value.available_bytes(),
            };
            true
        }
    })
}
