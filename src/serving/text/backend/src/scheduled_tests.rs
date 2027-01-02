//! Requests on a real scheduler over a scripted model.

use crate::calls::{Caller, ChatApi, Completion, Sampling};
use crate::error::Stop;
use crate::ffi::{gufo_text_backend_free, gufo_text_backend_new};
use crate::model::*;
use crate::request::{Backend, Listener, Start};
use crate::result::Logprob;
use gufo_chat_request::GufoChatSampling;
use gufo_ffi::Text;
use gufo_text_scheduler::{
    GufoSchedulerHost, GufoSchedulerOptions, GufoSchedulerPlan, GufoSchedulerProfile,
    GufoSchedulerToken, Progress,
};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::sync::{Mutex, mpsc};
use std::time::Duration;

const PROMPT: usize = 8;

/// The model and its only request's lane. Leaked, so that a late call is seen
/// and not undefined.
struct Fake {
    /// What the preparation of a completion throws.
    refusal: Option<&'static str>,
    /// What the model throws when the request has ended.
    end_failure: Mutex<Option<&'static str>>,
    /// Conversations have no tokens yet.
    empty: AtomicBool,
    prompt_tokens: usize,
    lanes: AtomicUsize,
    /// Calls the scheduler made to the model.
    calls: AtomicUsize,
    decoded: AtomicUsize,
    /// The model's part of the request is over.
    ended: AtomicBool,
    pairs_begun: AtomicUsize,
    /// `ended` at each end of the pair's request.
    pairs_finished: Mutex<Vec<bool>>,
    /// The scheduler gave its owner back.
    released: AtomicUsize,
    /// The scheduler still ran when it did.
    released_early: AtomicBool,
    /// What every step decodes.
    step: Vec<GufoSchedulerToken>,
}

// SAFETY: the tokens' pointers are null or static.
#[allow(unsafe_code)]
unsafe impl Sync for Fake {}

impl Fake {
    fn new(refusal: Option<&'static str>, prompt_tokens: usize) -> &'static Self {
        let token =
            GufoSchedulerToken { piece: Text::within(b"x"), logprobs: std::ptr::null(), token: 7 };
        Self::decoding(vec![token], refusal, prompt_tokens)
    }

    fn decoding(
        step: Vec<GufoSchedulerToken>,
        refusal: Option<&'static str>,
        prompt_tokens: usize,
    ) -> &'static Self {
        Box::leak(Box::new(Self {
            refusal,
            end_failure: Mutex::default(),
            empty: AtomicBool::new(false),
            prompt_tokens,
            lanes: AtomicUsize::new(0),
            calls: AtomicUsize::new(0),
            released: AtomicUsize::new(0),
            released_early: AtomicBool::new(false),
            decoded: AtomicUsize::new(0),
            ended: AtomicBool::new(false),
            pairs_begun: AtomicUsize::new(0),
            pairs_finished: Mutex::default(),
            step,
        }))
    }
}

#[allow(unsafe_code)]
mod table {
    use super::*;
    use gufo_chat_request::GufoChatApi;
    use gufo_generation_parse::GufoGenerationConfig;
    use gufo_model_record::GufoModelRecord;
    use gufo_text_scheduler::{
        GufoSchedulerAdmission, GufoSchedulerAdmit, GufoSchedulerEvent, GufoSchedulerNumbers,
        GufoSchedulerPrefill, GufoSchedulerPublication, GufoSchedulerRound, GufoSchedulerRow, NO,
        STEP_PREVIEW, YES,
    };
    use std::ffi::c_void;

    unsafe extern "C" {
        /// The scheduler's own, `gufo/text_scheduler.h`.
        fn gufo_scheduler_watch_free(watch: *mut c_void);
    }

    /// The fake behind a context, a lane or a pair's request.
    fn fake<'a>(raw: *mut c_void) -> &'a Fake {
        // SAFETY: every one of them is the leaked `Fake`.
        unsafe { &*raw.cast::<Fake>() }
    }

    fn called(raw: *mut c_void) -> &'static Fake {
        let fake = fake(raw);
        fake.calls.fetch_add(1, SeqCst);
        fake
    }

    unsafe extern "C" fn release(lane: *mut c_void) {
        fake(lane).lanes.fetch_sub(1, SeqCst);
    }
    unsafe extern "C" fn cancelled(_: *mut c_void, _: bool) -> i32 {
        NO
    }
    unsafe extern "C" fn fail(_: *mut c_void, _: u32) {}
    unsafe extern "C" fn device_usable(_: *mut c_void, _: *mut c_void, _: *mut Text) -> bool {
        true
    }
    unsafe extern "C" fn align_prompt(
        _: *mut c_void,
        _: *mut c_void,
        _: *mut usize,
        _: *mut usize,
    ) -> i32 {
        NO
    }
    unsafe extern "C" fn tokens(_: *mut c_void, _: *mut c_void, _: *mut usize) -> i32 {
        YES
    }
    unsafe extern "C" fn share_checkpoint(_: *mut c_void, _: usize, _: *mut usize) -> i32 {
        NO
    }
    unsafe extern "C" fn pending_publication(
        _: *mut c_void,
        _: *mut c_void,
        _: u64,
        _: *mut GufoSchedulerPublication,
    ) -> i32 {
        NO
    }
    unsafe extern "C" fn warm_disk(_: *mut c_void, _: *mut c_void, _: i64) -> i32 {
        NO
    }
    unsafe extern "C" fn disk_warm(_: *mut c_void) -> bool {
        true
    }
    unsafe extern "C" fn reserve_state(_: *mut c_void, _: *mut c_void, _: usize) -> i32 {
        YES
    }
    unsafe extern "C" fn extend_state(_: *mut c_void, _: *mut c_void, _: usize, _: usize) -> i32 {
        YES
    }
    unsafe extern "C" fn state_bytes(_: *mut c_void) -> u64 {
        0
    }
    unsafe extern "C" fn admit(
        context: *mut c_void,
        _: *mut c_void,
        admit: *const GufoSchedulerAdmit,
        admission: *mut GufoSchedulerAdmission,
    ) -> i32 {
        // SAFETY: both are valid for the call, which takes over the watch.
        unsafe {
            gufo_scheduler_watch_free((*admit).watch.cast());
            (*admission).prompt_tokens = called(context).prompt_tokens;
        }
        YES
    }
    unsafe extern "C" fn prepare_batch(_: *mut c_void) -> i32 {
        YES
    }
    unsafe extern "C" fn prefill(
        lane: *mut c_void,
        _: usize,
        _: usize,
        _: GufoSchedulerRound,
        prefill: *mut GufoSchedulerPrefill,
    ) -> i32 {
        let tokens = called(lane).prompt_tokens;
        // SAFETY: writable for the call.
        unsafe {
            *prefill = GufoSchedulerPrefill {
                consumed_tokens: tokens,
                position: tokens,
                decode_ready: true,
                prefill_complete: true,
            };
        }
        YES
    }
    unsafe extern "C" fn decode(
        context: *mut c_void,
        step: u32,
        rows: *mut GufoSchedulerRow,
        count: usize,
        _: usize,
    ) -> i32 {
        let fake = called(context);
        if step == STEP_PREVIEW {
            return YES;
        }
        // The first piece leaves while the next step still runs.
        if fake.decoded.fetch_add(1, SeqCst) > 0 {
            std::thread::sleep(Duration::from_millis(200));
        }
        // SAFETY: `count` rows, writable for the call.
        for row in unsafe { std::slice::from_raw_parts_mut(rows, count) } {
            row.tokens = fake.step.as_ptr();
            row.token_count = fake.step.len();
        }
        YES
    }
    unsafe extern "C" fn keep_logprobs(
        _: *mut c_void,
        _: *mut c_void,
        logprobs: *const c_void,
        kept: *mut *const c_void,
        _: *mut usize,
    ) -> i32 {
        // SAFETY: writable for the call; the logprobs are static.
        unsafe { *kept = logprobs };
        YES
    }
    unsafe extern "C" fn snapshot(_: *mut c_void, _: bool) -> i32 {
        YES
    }
    unsafe extern "C" fn held_text(_: *mut c_void, _: *mut Text) -> i32 {
        YES
    }
    unsafe extern "C" fn decode_text(
        _: *mut c_void,
        _: *mut c_void,
        _: *const u32,
        _: usize,
        _: *mut Text,
    ) -> i32 {
        YES
    }
    unsafe extern "C" fn finish(lane: *mut c_void, _: u32, _: *mut GufoSchedulerNumbers) -> i32 {
        called(lane).ended.store(true, SeqCst);
        YES
    }
    unsafe extern "C" fn same(_: *mut c_void, _: *mut c_void) -> bool {
        true
    }
    unsafe extern "C" fn idle(context: *mut c_void) {
        called(context);
    }
    unsafe extern "C" fn poll_device_lost(_: *mut c_void) -> bool {
        false
    }
    unsafe extern "C" fn prompt_bytes_available(_: *mut c_void, _: *mut usize) -> bool {
        false
    }
    unsafe extern "C" fn log_enabled(_: u32) -> bool {
        false
    }
    unsafe extern "C" fn log(_: u32, _: Text, _: Text) {}

    pub fn host(fake: &'static Fake) -> GufoSchedulerHost {
        GufoSchedulerHost {
            context: std::ptr::from_ref(fake).cast_mut().cast(),
            release,
            cancelled,
            fail,
            device_usable,
            align_prompt,
            shared_tokens: tokens,
            cached_tokens: tokens,
            share_checkpoint,
            pending_publication,
            warm_disk,
            disk_warm,
            reserve_state,
            extend_state,
            state_bytes,
            admit,
            prepare_batch,
            prefill,
            decode,
            keep_logprobs,
            snapshot,
            held_text,
            decode_text,
            finish,
            same_adapters: same,
            same_decode_group: same,
            idle,
            poll_device_lost,
            prompt_bytes_available,
            log_enabled,
            log,
        }
    }

    /// Hands the fake out as the lane of a request.
    fn prepare(context: *mut c_void, lane: *mut GufoTextModelLane) {
        let fake = fake(context);
        fake.lanes.fetch_add(1, SeqCst);
        // SAFETY: writable for the call.
        unsafe {
            (*lane).lane = context;
            (*lane).prompt_tokens = fake.prompt_tokens;
        }
    }

    unsafe extern "C" fn served(
        _: *mut c_void,
        _: *mut *const GufoModelRecord,
        _: *const GufoTextModelOut,
    ) -> bool {
        false
    }
    unsafe extern "C" fn ready(_: *mut c_void) -> bool {
        true
    }
    unsafe extern "C" fn shared_state(_: *mut c_void, _: *mut GufoTextModelSharedState) -> bool {
        false
    }
    unsafe extern "C" fn host_shortfall(_: *mut c_void, _: *mut usize) -> bool {
        false
    }
    unsafe extern "C" fn list_lora(
        _: *mut c_void,
        _: unsafe extern "C" fn(*mut c_void, *const GufoTextModelAdapter),
        _: *const GufoTextModelOut,
    ) -> bool {
        true
    }
    unsafe extern "C" fn replace_lora(
        _: *mut c_void,
        _: *const GufoTextModelLora,
        _: usize,
        _: *const GufoTextModelOut,
    ) -> bool {
        true
    }
    unsafe extern "C" fn check_sampling(
        _: *mut c_void,
        _: *const GufoChatSampling,
        _: *const GufoTextModelOut,
    ) -> bool {
        true
    }
    unsafe extern "C" fn tokenize(
        _: *mut c_void,
        _: *const GufoTextModelCaller,
        _: Text,
        _: *const GufoTextModelOut,
    ) -> bool {
        true
    }
    unsafe extern "C" fn decode_chat(
        context: *mut c_void,
        _: *const GufoTextModelCaller,
        _: GufoChatApi,
        _: Text,
        _: usize,
        chat: *mut *mut GufoTextModelChat,
        _: *mut GufoTextModelChatFacts,
        _: *const GufoTextModelOut,
    ) -> bool {
        // SAFETY: writable for the call.
        unsafe { *chat = context.cast() };
        true
    }
    unsafe extern "C" fn release_chat(_: *mut GufoTextModelChat) {}
    unsafe extern "C" fn count_chat(
        _: *mut c_void,
        _: *const GufoTextModelCaller,
        _: *const GufoTextModelChat,
        _: *mut usize,
        _: *const GufoTextModelOut,
    ) -> bool {
        true
    }
    unsafe extern "C" fn render_chat(
        _: *mut c_void,
        _: *const GufoTextModelCaller,
        _: *const GufoTextModelChat,
        _: *const GufoTextModelOut,
    ) -> bool {
        true
    }
    unsafe extern "C" fn chat_parse(_: *const GufoTextModelChat) -> *const GufoGenerationConfig {
        std::ptr::null()
    }
    unsafe extern "C" fn chat_reasoning(_: *const GufoTextModelChat, _: *mut Text, _: *mut Text) {}
    unsafe extern "C" fn parse_failure(
        _: *const GufoTextModelChat,
        _: *const GufoTextModelOut,
    ) -> bool {
        true
    }
    unsafe extern "C" fn prepare_chat(
        context: *mut c_void,
        _: *const GufoTextModelCaller,
        _: *mut GufoTextModelChat,
        _: bool,
        _: GufoTextModelCancel,
        lane: *mut GufoTextModelLane,
        _: *const GufoTextModelOut,
    ) -> bool {
        if !fake(context).empty.load(SeqCst) {
            prepare(context, lane);
        }
        true
    }
    /// Reports what a `std::invalid_argument` becomes.
    fn invalid(message: &str, out: *const GufoTextModelOut) -> bool {
        let failure = GufoTextModelFailure {
            kind: GUFO_TEXT_MODEL_INVALID,
            message: Text::within(message.as_bytes()),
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
        // SAFETY: the backend's own sink, valid for the call.
        unsafe { ((*out).failed)((*out).out, &raw const failure) };
        false
    }
    unsafe extern "C" fn prepare_completion(
        context: *mut c_void,
        _: *const GufoTextModelCaller,
        _: *const GufoTextModelCompletion,
        _: GufoTextModelCancel,
        lane: *mut GufoTextModelLane,
        out: *const GufoTextModelOut,
    ) -> bool {
        let Some(message) = fake(context).refusal else {
            prepare(context, lane);
            return true;
        };
        invalid(message, out)
    }
    unsafe extern "C" fn trace_start(
        _: *mut c_void,
        _: *const GufoTextModelCaller,
        _: *mut c_void,
        _: u64,
        _: usize,
        _: usize,
    ) {
    }
    unsafe extern "C" fn trace_end(
        _: *mut c_void,
        _: *const GufoSchedulerEvent,
        _: bool,
        _: *const usize,
        _: usize,
    ) {
    }
    unsafe extern "C" fn lane_end(
        _: *mut c_void,
        lane: *mut c_void,
        _: *const GufoSchedulerEvent,
        _: *mut GufoTextModelLaneEnd,
        out: *const GufoTextModelOut,
    ) -> bool {
        let failure = *fake(lane).end_failure.lock().unwrap();
        failure.is_none_or(|message| invalid(message, out))
    }
    unsafe extern "C" fn lane_failure(_: *mut c_void, _: *const GufoTextModelOut) {}
    unsafe extern "C" fn tp_begin(
        context: *mut c_void,
        _: *mut c_void,
        _: usize,
        request: *mut *mut c_void,
        _: *const GufoTextModelOut,
    ) -> bool {
        fake(context).pairs_begun.fetch_add(1, SeqCst);
        // SAFETY: writable for the call.
        unsafe { *request = context };
        true
    }
    unsafe extern "C" fn tp_finish(request: *mut c_void, _: *const GufoTextModelOut) -> bool {
        let fake = fake(request);
        fake.pairs_finished.lock().unwrap().push(fake.ended.load(SeqCst));
        true
    }

    pub fn model(fake: &'static Fake, paired: bool) -> GufoTextModel {
        GufoTextModel {
            context: std::ptr::from_ref(fake).cast_mut().cast(),
            served,
            ready,
            shared_state,
            host_shortfall,
            list_lora,
            replace_lora,
            check_sampling,
            tokenize,
            decode_chat,
            release_chat,
            count_chat,
            render_chat,
            chat_parse,
            chat_reasoning,
            parse_failure,
            prepare_chat,
            prepare_completion,
            trace_start,
            trace_end,
            lane_end,
            lane_failure,
            tp_begin: if paired { Some(tp_begin) } else { None },
            tp_finish: if paired { Some(tp_finish) } else { None },
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Setup {
    paired: bool,
    inexact: bool,
}

#[allow(unsafe_code)]
unsafe extern "C" fn release(owner: *mut std::ffi::c_void) {
    // SAFETY: `Serving::new` gives the leaked fake.
    let fake = unsafe { &*owner.cast::<Fake>() };
    // An idle scheduler calls its host every millisecond.
    let calls = fake.calls.load(SeqCst);
    std::thread::sleep(Duration::from_millis(50));
    fake.released_early.store(fake.calls.load(SeqCst) != calls, SeqCst);
    fake.released.fetch_add(1, SeqCst);
}

/// A backend from the product's own constructor.
struct Serving(*mut Backend);

#[allow(unsafe_code)]
impl Serving {
    fn new(fake: &'static Fake, Setup { paired, inexact }: Setup) -> Self {
        let hour = 3_600_000;
        let host = table::host(fake);
        let plan = GufoSchedulerPlan { width: 1, batched: false };
        let model = table::model(fake, paired);
        let scheduler = GufoSchedulerOptions {
            host: &raw const host,
            plans: &raw const plan,
            profile: GufoSchedulerProfile {
                unit_tokens: 1,
                pass_tokens: PROMPT,
                max_layer_groups: 1,
                max_yield_decode_width: 1,
                shared_pass_tokens: 0,
            },
            capacity: 1,
            max_pending_requests: 8,
            max_pending_requests_per_client: 8,
            max_output_bytes_per_request: 1 << 20,
            max_buffered_output_bytes_per_request: 1 << 20,
            max_buffered_output_bytes_total: 1 << 20,
            device_probe_interval_ms: hour,
            idle_interval_ms: 1,
            stall_timeout_ms: hour,
            restore_beside_decoders_after_us: 0,
            restore_beside_rounds: 0.0,
            batched_multi_token_decode_max_width: 0,
            shared_prefix_min_tokens: usize::MAX,
            log_progress: false,
            shared_state: false,
            restores_beside_decode: true,
            incremental_prefill: true,
            skip_final_advance: false,
            incremental_text_is_exact: !inexact,
            multi_token_decode: true,
            constrained_multi_token_decode: false,
            batched_multi_token_decode: false,
        };
        let options = GufoTextBackendOptions {
            model: &raw const model,
            scheduler: &raw const scheduler,
            max_context: 100,
            state_bytes_per_token: 0,
            state_budget_bytes: 0,
            request_timeout_ms: 0,
            stream_start_delay_ms: 0,
            release: Some(release),
            owner: std::ptr::from_ref(fake).cast_mut().cast(),
        };
        // SAFETY: the options live for the call, and the fake is leaked.
        let backend = unsafe { gufo_text_backend_new(&raw const options) };
        assert!(!backend.is_null());
        Self(backend)
    }

    fn backend(&self) -> &Backend {
        // SAFETY: live until the drop.
        unsafe { &*self.0 }
    }
}

#[allow(unsafe_code)]
impl Drop for Serving {
    fn drop(&mut self) {
        // SAFETY: `new` made it, and this is its end.
        unsafe { gufo_text_backend_free(self.0) };
    }
}

const CALLER: Caller<'_> = Caller { id: "request", client: "" };
const START: Start = Start {
    max_tokens: 50,
    observe: true,
    return_progress: false,
    cancel: GufoTextModelCancel::NONE,
};

/// For a request that runs to its end: a step takes 200 ms.
const SHORT: Start = Start { max_tokens: 3, ..START };

fn completion<T>(stops: &[&[u8]], call: impl FnOnce(&Completion<'_>) -> T) -> T {
    let sampling = GufoChatSampling::default();
    call(&Completion {
        prompt: b"prompt",
        sampling: Sampling::Request(&sampling),
        stops,
        lora: &[],
        cache_prompt: false,
        cache_persist: false,
        cache_capture: false,
        ignore_eos: false,
        logprobs: None,
    })
}

/// How a request with `stops` is refused, streamed and whole.
fn refusals(serving: &Serving, stops: &[&[u8]]) -> [Stop; 2] {
    let source = serving.backend().source();
    completion(stops, |completion| {
        [
            source.start_completion(CALLER, completion, START).err().unwrap(),
            source.complete(CALLER, completion, START).err().unwrap(),
        ]
    })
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

/// The C++ side checks the options (`inference_backend_errors_test`); its
/// refusal ends the request before the scheduler or a peer hears of it.
#[test]
fn a_refusal_of_the_models_preparation_reaches_the_caller() {
    let message = "sampling top-p must be in [0, 1]";
    let fake = Fake::new(Some(message), PROMPT);
    let serving = Serving::new(fake, Setup { paired: true, ..Setup::default() });
    for stop in refusals(&serving, &[]) {
        assert_eq!(stop, Stop::Invalid(message.into()));
    }
    drop(serving);
    assert_eq!(fake.pairs_begun.load(SeqCst), 0);
    assert_eq!(fake.decoded.load(SeqCst), 0);
}

/// The client's options were checked before, so the same exception is then the
/// server's own error.
#[test]
fn a_model_that_throws_after_the_admission_is_the_servers_error() {
    let fake = Fake::new(None, PROMPT);
    *fake.end_failure.lock().unwrap() = Some("no facts");
    let serving = Serving::new(fake, Setup::default());
    let stop = completion(&[], |completion| {
        serving.backend().source().complete(CALLER, completion, SHORT).err()
    });
    assert_eq!(stop, Some(Stop::threw("no facts")));
}

#[test]
fn stop_sequences_need_exact_text() {
    let fake = Fake::new(None, PROMPT);
    let serving = Serving::new(fake, Setup { paired: true, inexact: true });
    for stop in refusals(&serving, &[b"end"]) {
        let message = b"stop sequences require exact incremental token decoding";
        assert_eq!(stop, Stop::Invalid(message.to_vec()));
    }
    drop(serving);
    assert_eq!(fake.lanes.load(SeqCst), 0, "a refused request's lane is released");
    assert_eq!(fake.pairs_begun.load(SeqCst), 0);
}

#[test]
fn a_prompt_past_the_context_is_refused_before_its_stop_sequences() {
    let fake = Fake::new(None, 100);
    let serving = Serving::new(fake, Setup { paired: true, inexact: true });
    for stop in refusals(&serving, &[b"end"]) {
        assert!(matches!(stop, Stop::TooLong { sizes: Some((100, 99)), .. }), "{stop:?}");
    }
    drop(serving);
    assert_eq!(fake.lanes.load(SeqCst), 0, "a refused request's lane is released");
    assert_eq!(fake.pairs_begun.load(SeqCst), 0);
}

struct Panics;

impl Listener for Panics {
    fn start(&mut self) -> bool {
        true
    }
    fn piece(&mut self, _: &[u8], _: Option<&[Logprob]>) -> bool {
        panic!("the listener panics");
    }
    fn progress(&mut self, _: Progress) -> bool {
        true
    }
}

/// Rank 1 may forget a request only after rank 0's last model call for it.
#[test]
fn a_panic_in_a_listener_ends_the_pairs_request_after_its_last_model_call() {
    within_seconds(20, || {
        let fake = Fake::new(None, PROMPT);
        let serving = Serving::new(fake, Setup { paired: true, ..Setup::default() });
        // The run alone keeps the scheduler, so that the end of `serving` joins
        // its worker, which may hold the lane a little longer than the client.
        let run = completion(&[], |completion| {
            serving.backend().source().start_completion(CALLER, completion, START)
        });
        let run = run.unwrap();
        // Whether the panic comes out of the run is not this test's concern.
        drop(catch_unwind(AssertUnwindSafe(|| run.run(Some(&mut Panics)).is_ok())));
        drop(run);
        assert_eq!(*fake.pairs_finished.lock().unwrap(), [true], "ended once, and last");
        drop(serving);
        assert_eq!(fake.lanes.load(SeqCst), 0);
    });
}

/// A conversation whose prompt was empty starts when it is waited for. The
/// scheduler and what it runs on stay until then, and go with it.
#[test]
fn a_deferred_conversation_keeps_the_scheduler_of_a_freed_backend() {
    within_seconds(20, || {
        let fake = Fake::new(None, PROMPT);
        fake.empty.store(true, SeqCst);
        let serving = Serving::new(fake, Setup::default());
        let backend = serving.backend();
        let chat = backend.model.decode_chat(CALLER, ChatApi::Chat, b"{}", 0).unwrap();
        let run = backend.source().start_chat(CALLER, &std::sync::Arc::new(chat), SHORT).unwrap();
        drop(serving);
        assert_eq!(fake.released.load(SeqCst), 0, "the conversation still needs its scheduler");
        fake.empty.store(false, SeqCst);
        assert!(run.run(None).is_ok());
        assert_eq!(fake.released.load(SeqCst), 0);
        drop(run);
        assert_eq!(fake.released.load(SeqCst), 1, "it goes with its last request");
        assert!(!fake.released_early.load(SeqCst), "its owner goes last");
        let calls = fake.calls.load(SeqCst);
        // An idle scheduler calls its host every millisecond.
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(fake.calls.load(SeqCst), calls, "no thread is left");
        assert_eq!(fake.lanes.load(SeqCst), 0);
    });
}

/// A running request finishes on the scheduler it started on.
#[test]
fn a_backend_that_stops_refuses_new_requests_and_finishes_old_ones() {
    within_seconds(20, || {
        let fake = Fake::new(None, PROMPT);
        let serving = Serving::new(fake, Setup::default());
        let start = || {
            completion(&[], |completion| {
                serving.backend().source().start_completion(CALLER, completion, SHORT)
            })
        };
        let run = start().unwrap();
        serving.backend().stop();
        assert!(matches!(start(), Err(Stop::Generation(_))));
        assert!(serving.backend().source().sessions().is_empty());
        assert!(run.run(None).is_ok_and(|generated| !generated.numbers.cancelled));
        assert_eq!(fake.released.load(SeqCst), 0);
        drop(run);
        assert_eq!(fake.released.load(SeqCst), 1);
        assert!(!fake.released_early.load(SeqCst), "its owner goes last");
    });
}

/// The text and the held characters of each piece with logprobs.
#[derive(Default)]
struct Held(Vec<(Vec<u8>, Option<usize>)>);

impl Listener for Held {
    fn start(&mut self) -> bool {
        true
    }
    fn piece(&mut self, _: &[u8], _: Option<&[Logprob]>) -> bool {
        panic!("a piece came without its held characters");
    }
    fn piece_with_held(
        &mut self,
        text: &[u8],
        logprobs: Option<&[Logprob]>,
        held: Option<usize>,
    ) -> bool {
        assert!(logprobs.is_some());
        self.0.push((text.to_vec(), held));
        true
    }
    fn progress(&mut self, _: Progress) -> bool {
        true
    }
}

/// The offsets of Completions count the text that a possible stop sequence
/// holds back, also between the tokens of one step.
#[test]
fn a_listener_hears_how_many_characters_a_stop_sequence_holds() {
    within_seconds(20, || {
        // Leaked like the fake, whose lane keeps them.
        let logprobs: &'static _ =
            Box::leak(Box::new(GufoTextModelLogprobs { entries: std::ptr::null(), count: 0 }));
        let step = [&b"New"[..], b" York", b" City"].map(|piece| GufoSchedulerToken {
            piece: Text::within(piece),
            logprobs: std::ptr::from_ref(logprobs).cast(),
            token: 7,
        });
        let serving = Serving::new(Fake::decoding(step.to_vec(), None, PROMPT), Setup::default());
        let run = completion(&[b"Yorkshire"], |completion| {
            serving.backend().source().start_completion(CALLER, completion, SHORT)
        });
        let mut held = Held::default();
        run.unwrap().run(Some(&mut held)).unwrap();
        let expected: [(&[u8], _); 3] = [(b"New", None), (b" ", Some(4)), (b"York City", None)];
        assert_eq!(held.0, expected.map(|(text, held)| (text.to_vec(), held)));
    });
}
