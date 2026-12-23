//! `/v1/audio/speech/stream`: the protocol session of one WebSocket, with the
//! speech service behind the caller's callbacks. The session runs on the
//! thread that serves the socket. An utterance whose text arrives while it is
//! spoken has a thread of its own, which sends the audio.

use crate::callback::{Failure, GufoAudioCall, GufoAudioSink, model_thread, run};
use crate::ffi::GufoAudioService;
use crate::pcm;
use crate::synthesis::Synthesis;
use crate::text_queue::{Input, TextQueue, has_words};
use gufo_ffi::{guard, guard_or, input};
use gufo_http_server::GufoWsSession;
use gufo_serve_host::{GufoServeBytes, GufoServeWriteFn};
use gufo_speech_stream::{Call, FAILED, Host, KEEP_READING, Service, Session, error_event};
use std::cell::{Cell, RefCell};
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::{Scope, ScopedJoinHandle};
use std::time::Duration;

const INVALID_AUDIO: &str = "invalid_audio";
const GENERATION_FAILED: &str = "generation_failed";
const UNREAD_TEXT: &str = "speech ended before its text input";

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GufoAudioInput {
    Text = 0,
    Waiting = 1,
    End = 2,
    Cancelled = 3,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoAudioLiveSpeech {
    pub call: *mut c_void,
    pub next_text: unsafe extern "C" fn(
        call: *mut c_void,
        wait_ms: u64,
        write: GufoServeWriteFn,
        write_ctx: *mut c_void,
    ) -> GufoAudioInput,
    pub on_audio:
        unsafe extern "C" fn(call: *mut c_void, samples: *const f32, sample_count: usize) -> bool,
    pub cancelled: unsafe extern "C" fn(call: *mut c_void) -> bool,
}

type LogFn = unsafe extern "C" fn(context: *mut c_void, line: GufoServeBytes);
type ValidateFn = unsafe extern "C" fn(
    context: *mut c_void,
    body: GufoServeBytes,
    sink: *const GufoAudioSink,
) -> GufoAudioCall;
type SynthesizeFn = unsafe extern "C" fn(
    context: *mut c_void,
    body: GufoServeBytes,
    chunked: *mut bool,
    sink: *const GufoAudioSink,
) -> GufoAudioCall;
type LiveOpenFn = unsafe extern "C" fn(
    context: *mut c_void,
    body: GufoServeBytes,
    live: *mut *mut c_void,
    sink: *const GufoAudioSink,
) -> GufoAudioCall;
type LiveRunFn = unsafe extern "C" fn(
    live: *mut c_void,
    speech: *const GufoAudioLiveSpeech,
    sink: *const GufoAudioSink,
) -> GufoAudioCall;
type LiveFreeFn = unsafe extern "C" fn(live: *mut c_void);

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoAudioSpeaker {
    pub context: *mut c_void,
    pub task_base: bool,
    pub task_voice_design: bool,
    pub task_custom_voice: bool,
    pub log_info: Option<LogFn>,
    pub validate: Option<ValidateFn>,
    pub synthesize: Option<SynthesizeFn>,
    pub live_open: Option<LiveOpenFn>,
    pub live_run: Option<LiveRunFn>,
    pub live_free: Option<LiveFreeFn>,
}

/// A request of the caller whose text is still to come.
struct LiveRequest {
    handle: NonNull<c_void>,
    run: LiveRunFn,
    free: LiveFreeFn,
}

// SAFETY: the C contract lets another thread run and free the handle, and one
// thread at a time has it.
#[allow(unsafe_code)]
unsafe impl Send for LiveRequest {}

#[allow(unsafe_code)]
impl Drop for LiveRequest {
    fn drop(&mut self) {
        // SAFETY: `live_open` gave the handle to this value alone.
        unsafe { (self.free)(self.handle.as_ptr()) }
    }
}

/// What the session and the thread that speaks an utterance share.
#[derive(Default)]
struct Utterance {
    text: TextQueue,
    /// The session ends the utterance itself and does not report how.
    stopping: AtomicBool,
    /// Set once the speech ended, with the reason of a failure.
    ended: OnceLock<Result<(), String>>,
}

impl Utterance {
    /// Speaks `request` to its end, on the utterance's own thread.
    fn speak(&self, socket: &GufoWsSession, request: LiveRequest) {
        let failed = Err(GENERATION_FAILED.to_owned());
        let result = guard(failed, move || Speaking::new(socket, &self.text).run(&request));
        if let Err(reason) = &result {
            self.report(socket, reason);
        }
        let _ = self.ended.set(result);
    }

    /// Reports a failure at once and closes the socket, which ends the
    /// session's wait for a message. The session's own report of the failure
    /// then finds the socket closed.
    fn report(&self, socket: &GufoWsSession, reason: &str) {
        if !self.stopping.load(Ordering::Acquire) {
            socket.send_text_and_close(error_event(reason).as_bytes(), FAILED);
        }
    }
}

/// One running `live_run` call. Its callbacks may come from any thread.
struct Speaking<'a> {
    socket: &'a GufoWsSession,
    text: &'a TextQueue,
    disconnected: AtomicBool,
    invalid: AtomicBool,
}

impl<'a> Speaking<'a> {
    fn new(socket: &'a GufoWsSession, text: &'a TextQueue) -> Self {
        Self { socket, text, disconnected: AtomicBool::new(false), invalid: AtomicBool::new(false) }
    }

    fn run(&self, request: &LiveRequest) -> Result<(), String> {
        let speech = GufoAudioLiveSpeech {
            call: (&raw const *self).cast_mut().cast(),
            next_text,
            on_audio,
            cancelled,
        };
        let result = run(&mut |_| false, |sink| {
            // SAFETY: the callbacks of a live request, which with `speech` and
            // the sink outlives the call.
            #[allow(unsafe_code)]
            unsafe {
                (request.run)(request.handle.as_ptr(), &raw const speech, sink)
            }
        });
        let reason = match result {
            Ok(_) => return Ok(()),
            Err(Failure::Raised) => return Err(GENERATION_FAILED.into()),
            Err(Failure::Failed(reason) | Failure::Threw(reason)) => reason,
        };
        Err(if self.invalid.load(Ordering::Acquire) || reason == INVALID_AUDIO {
            INVALID_AUDIO.into()
        } else if self.cancelled() {
            "cancelled".into()
        } else if reason.is_empty() {
            GENERATION_FAILED.into()
        } else {
            reason
        })
    }

    fn next_text(&self, wait: Duration) -> Input {
        if self.socket.is_closed() { Input::Cancelled } else { self.text.pull(wait) }
    }

    fn send(&self, samples: &[f32]) -> bool {
        if self.socket.is_closed() {
            return false;
        }
        let Some(audio) = pcm::encode(samples) else {
            self.invalid.store(true, Ordering::Release);
            return false;
        };
        let sent = self.socket.send_binary(&audio);
        if !sent {
            self.disconnected.store(true, Ordering::Release);
        }
        sent
    }

    fn cancelled(&self) -> bool {
        self.disconnected.load(Ordering::Acquire)
            || self.invalid.load(Ordering::Acquire)
            || self.socket.is_closed()
    }
}

#[allow(unsafe_code)]
unsafe extern "C" fn next_text(
    call: *mut c_void,
    wait_ms: u64,
    write: GufoServeWriteFn,
    write_ctx: *mut c_void,
) -> GufoAudioInput {
    guard_or(GufoAudioInput::Cancelled, || {
        // SAFETY: `call` is the `Speaking` of the running call.
        let speaking = unsafe { call.cast::<Speaking>().as_ref()? };
        Some(match speaking.next_text(Duration::from_millis(wait_ms)) {
            Input::Text(text) => {
                // SAFETY: the caller's callback, valid with its context during
                // the call; the range outlives it.
                unsafe { write(write_ctx, text.as_ptr(), text.len()) };
                GufoAudioInput::Text
            }
            Input::Waiting => GufoAudioInput::Waiting,
            Input::End => GufoAudioInput::End,
            Input::Cancelled => GufoAudioInput::Cancelled,
        })
    })
}

#[allow(unsafe_code)]
unsafe extern "C" fn on_audio(call: *mut c_void, samples: *const f32, sample_count: usize) -> bool {
    guard_or(false, || {
        // SAFETY: as in `next_text`, and the caller lends the samples.
        let (speaking, samples) =
            unsafe { (call.cast::<Speaking>().as_ref()?, input(samples, sample_count)?) };
        Some(speaking.send(samples))
    })
}

#[allow(unsafe_code)]
unsafe extern "C" fn cancelled(call: *mut c_void) -> bool {
    // SAFETY: as in `next_text`.
    guard_or(true, || Some(unsafe { call.cast::<Speaking>().as_ref()? }.cancelled()))
}

/// The utterance being spoken while its text arrives.
struct Active<'scope> {
    utterance: Arc<Utterance>,
    thread: ScopedJoinHandle<'scope, ()>,
}

/// One socket and the callbacks of a [`GufoAudioSpeaker`], all present.
struct SocketHost<'scope, 'env> {
    socket: &'env GufoWsSession,
    threads: &'scope Scope<'scope, 'env>,
    active: RefCell<Option<Active<'scope>>>,
    context: *mut c_void,
    log_info: LogFn,
    validate: ValidateFn,
    synthesize: SynthesizeFn,
    live_open: LiveOpenFn,
    live_run: LiveRunFn,
    live_free: LiveFreeFn,
}

impl<'scope, 'env> SocketHost<'scope, 'env> {
    fn new(
        socket: &'env GufoWsSession,
        threads: &'scope Scope<'scope, 'env>,
        speaker: &GufoAudioSpeaker,
    ) -> Option<Self> {
        Some(Self {
            socket,
            threads,
            active: RefCell::default(),
            context: speaker.context,
            log_info: speaker.log_info?,
            validate: speaker.validate?,
            synthesize: speaker.synthesize?,
            live_open: speaker.live_open?,
            live_run: speaker.live_run?,
            live_free: speaker.live_free?,
        })
    }

    /// Ends the utterance without a report and waits for its thread.
    fn stop(&self) {
        if let Some(active) = self.active.take() {
            active.utterance.stopping.store(true, Ordering::Release);
            active.utterance.text.cancel();
            let _ = active.thread.join();
        }
    }
}

/// The session never leaves a thread behind, also when it panics.
impl Drop for SocketHost<'_, '_> {
    fn drop(&mut self) {
        self.stop();
    }
}

fn answer(result: Result<String, Failure>) -> Call {
    match result {
        Ok(_) => Call::Ok,
        Err(Failure::Failed(reason)) => Call::Failed(reason),
        Err(Failure::Threw(reason)) => Call::Threw(reason),
        Err(Failure::Raised) => Call::Raised,
    }
}

// The callbacks and their context are valid during the session, which
// `gufo_audio_serve_speech`'s caller guarantees; every range and pointer passed
// below outlives the call it is passed to.
#[allow(unsafe_code)]
impl Host for SocketHost<'_, '_> {
    fn send_text(&self, text: &str) -> bool {
        self.socket.send_text(text.as_bytes())
    }

    fn send_binary(&self, data: &[u8]) -> bool {
        self.socket.send_binary(data)
    }

    fn cancelled(&self) -> bool {
        self.socket.is_closed()
    }

    fn log_info(&self, line: &str) {
        // SAFETY: valid callback and context, as above.
        unsafe { (self.log_info)(self.context, GufoServeBytes::new(line.as_bytes())) }
    }

    fn validate(&self, body: &str) -> Call {
        let body = GufoServeBytes::new(body.as_bytes());
        // SAFETY: valid callback and context, as above.
        answer(run(&mut |_| false, |sink| unsafe { (self.validate)(self.context, body, sink) }))
    }

    fn synthesize(
        &self,
        body: &str,
        chunked: &Cell<bool>,
        on_audio: &mut dyn FnMut(&[u8]) -> bool,
    ) -> Call {
        let body = GufoServeBytes::new(body.as_bytes());
        answer(run(on_audio, |sink| {
            // SAFETY: valid callback and context, as above.
            unsafe { (self.synthesize)(self.context, body, chunked.as_ptr(), sink) }
        }))
    }

    fn dual_track_start(&self, body: &str) -> Call {
        self.stop();
        let body = GufoServeBytes::new(body.as_bytes());
        let mut handle = std::ptr::null_mut();
        let opened = run(&mut |_| false, |sink| {
            // SAFETY: valid callback and context, as above.
            unsafe { (self.live_open)(self.context, body, &raw mut handle, sink) }
        });
        // Taken first, so that a request never leaks.
        let request = NonNull::new(handle).map(|handle| LiveRequest {
            handle,
            run: self.live_run,
            free: self.live_free,
        });
        let request = match (opened, request) {
            (Ok(_), Some(request)) => request,
            (Ok(reason), None) => return Call::Failed(reason),
            (Err(failure), _) => return answer(Err(failure)),
        };
        let (socket, utterance) = (self.socket, Arc::new(Utterance::default()));
        let shared = Arc::clone(&utterance);
        let speak = move || shared.speak(socket, request);
        match model_thread().spawn_scoped(self.threads, speak) {
            Ok(thread) => {
                self.active.replace(Some(Active { utterance, thread }));
                Call::Ok
            }
            Err(error) => Call::Threw(error.to_string()),
        }
    }

    fn dual_track_push(&self, text: &str) -> Call {
        let refused = match &*self.active.borrow() {
            None => return Call::Failed("dual-track session inactive".into()),
            Some(Active { utterance, .. }) => match utterance.ended.get() {
                Some(Err(reason)) => reason.clone(),
                // Text after the speech ended would be dropped.
                Some(Ok(())) if has_words(text) => UNREAD_TEXT.into(),
                _ => {
                    utterance.text.push(text);
                    return Call::Ok;
                }
            },
        };
        self.stop();
        Call::Failed(refused)
    }

    fn dual_track_finish(&self) -> Call {
        let Some(Active { utterance, thread }) = self.active.take() else {
            return Call::Ok;
        };
        utterance.text.finish();
        let _ = thread.join();
        match utterance.ended.get() {
            // Text pushed after the speech ended was never read.
            Some(Ok(())) if utterance.text.holds_words() => Call::Failed(UNREAD_TEXT.into()),
            Some(Ok(())) => Call::Ok,
            Some(Err(reason)) => Call::Failed(reason.clone()),
            None => Call::Failed(GENERATION_FAILED.into()),
        }
    }
}

/// Serves one speech session until its client ends it or its socket closes;
/// false when it failed.
///
/// # Safety
/// `service` and `socket` are null or live. `speaker` is null or valid, with
/// its callbacks and context, until the call returns.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_audio_serve_speech(
    service: *const GufoAudioService,
    socket: *const GufoWsSession,
    speaker: *const GufoAudioSpeaker,
) -> bool {
    guard_or(false, || {
        // SAFETY: as the caller guarantees.
        let (service, socket, speaker) =
            unsafe { (service.as_ref()?, socket.as_ref()?, speaker.as_ref()?) };
        let service = facts(service.synthesis()?, speaker);
        std::thread::scope(|threads| {
            let host = SocketHost::new(socket, threads, speaker)?;
            let mut session = Session::new(service);
            let mut close = KEEP_READING;
            while close == KEEP_READING
                && let Some(message) = socket.receive()
            {
                close = session.handle(&host, &message);
            }
            Some(close != FAILED)
        })
    })
}

fn facts(service: &Synthesis, speaker: &GufoAudioSpeaker) -> Service {
    Service {
        model_id: String::from_utf8_lossy(&service.core.names.primary).into_owned(),
        sample_rate: service.sample_rate(),
        task_base: speaker.task_base,
        task_voice_design: speaker.task_voice_design,
        task_custom_voice: speaker.task_custom_voice,
        supports_text_streaming: service.text_streaming(),
    }
}
