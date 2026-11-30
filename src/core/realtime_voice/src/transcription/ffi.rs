//! C ABI of the transcription session (`include/gufo/realtime_voice.h`).

use std::ffi::c_void;
use std::ptr::NonNull;

use gufo_ffi::{guard, input};

use super::{Call, Failure, Handle, Host, OnText, Session};
use crate::{GufoRealtimeVoiceBytes, GufoRealtimeVoiceStatus, as_c_bytes};

/// Opaque transcription session handle. Single-threaded: one receive loop
/// drives it.
pub struct GufoRealtimeTranscription {
    inner: Session<CHost>,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GufoRealtimeCall {
    Ok = 0,
    Failed = 1,
    Threw = 2,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GufoRealtimeVadEvent {
    pub start: bool,
    /// A stopped turn with too little voiced audio.
    pub noise: bool,
    pub sample: u64,
    pub offset: usize,
}

type Ctx = *mut c_void;

/// One runner call: text to `on_text`, then the transcript (OK) or the
/// failure (FAILED, THREW) to `on_result`.
#[repr(C)]
pub struct GufoRealtimeRun {
    pub call: Ctx,
    pub on_text: unsafe extern "C" fn(Ctx, *const u8, usize) -> bool,
    pub on_result: unsafe extern "C" fn(Ctx, *const u8, usize),
}

type Bytes = GufoRealtimeVoiceBytes;
type Code = GufoRealtimeCall;
type Run = *const GufoRealtimeRun;
type Transcribe =
    unsafe extern "C" fn(Ctx, *const u8, usize, Bytes, Bytes, *mut usize, *mut usize, Run) -> Code;
type VadEventFn = unsafe extern "C" fn(Ctx, *const GufoRealtimeVadEvent);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GufoRealtimeTranscriptionHost {
    pub context: Ctx,
    pub send_text: Option<unsafe extern "C" fn(Ctx, *const u8, usize) -> bool>,
    pub cancelled: Option<unsafe extern "C" fn(Ctx) -> bool>,
    pub serves_model: Option<unsafe extern "C" fn(Ctx, *const u8, usize) -> bool>,
    pub log_info: Option<unsafe extern "C" fn(Ctx, *const u8, usize)>,
    pub transcribe: Option<Transcribe>,
    pub live_open: Option<unsafe extern "C" fn(Ctx, Run) -> Ctx>,
    pub live_push: Option<unsafe extern "C" fn(Ctx, Ctx, *const f32, usize, Run) -> Code>,
    pub live_finish: Option<unsafe extern "C" fn(Ctx, Ctx, Run) -> Code>,
    pub live_free: Option<unsafe extern "C" fn(Ctx, Ctx)>,
    pub vad_open: Option<unsafe extern "C" fn(Ctx, f64, i32, Run) -> Ctx>,
    pub vad_push:
        Option<unsafe extern "C" fn(Ctx, Ctx, *const f32, usize, VadEventFn, Ctx) -> bool>,
    pub vad_free: Option<unsafe extern "C" fn(Ctx, Ctx)>,
}

/// A `GufoRealtimeTranscriptionHost` whose callbacks are all present.
struct CHost(GufoRealtimeTranscriptionHost);

/// What a running call's callbacks write to.
struct Pending<'a> {
    on_text: OnText<'a>,
    result: String,
}

#[allow(unsafe_code)]
unsafe extern "C" fn on_text(call: Ctx, data: *const u8, len: usize) -> bool {
    guard(false, || {
        // SAFETY: `call` is the `Pending` of the running host call, and the
        // host provides `len` readable bytes (or len == 0).
        match unsafe { ((call as *mut Pending).as_mut(), input(data, len)) } {
            (Some(pending), Some(text)) => (pending.on_text)(text),
            _ => false,
        }
    })
}

#[allow(unsafe_code)]
unsafe extern "C" fn on_result(call: Ctx, data: *const u8, len: usize) {
    guard((), || {
        // SAFETY: as in `on_text`.
        let (pending, text) = unsafe { ((call as *mut Pending).as_mut(), input(data, len)) };
        if let (Some(pending), Some(text)) = (pending, text) {
            pending.result = String::from_utf8_lossy(text).into_owned();
        }
    });
}

#[allow(unsafe_code)]
unsafe extern "C" fn on_vad_event(events: Ctx, event: *const GufoRealtimeVadEvent) {
    guard((), || {
        // SAFETY: `events` is the list that the running `vad_push` borrows,
        // and `event` is null or valid for the call.
        let (events, event) = unsafe { ((events as *mut Vec<_>).as_mut(), event.as_ref()) };
        if let (Some(events), Some(event)) = (events, event) {
            events.push(*event);
        }
    });
}

/// Runs a host call with the callbacks of a `GufoRealtimeRun`.
fn run(on_text_fn: OnText, call: impl FnOnce(Run) -> Code) -> (Code, String) {
    let mut pending = Pending {
        on_text: on_text_fn,
        result: String::new(),
    };
    let run = GufoRealtimeRun {
        call: (&mut pending as *mut Pending).cast(),
        on_text,
        on_result,
    };
    let code = call(&run);
    (code, pending.result)
}

/// A handle the host opens, or the failure it reports.
fn open(call: impl FnOnce(Run) -> Ctx) -> Result<Handle, String> {
    let mut handle = std::ptr::null_mut();
    let (_, failure) = run(&mut |_: &[u8]| false, |run| {
        handle = call(run);
        Code::Ok
    });
    NonNull::new(handle).ok_or(failure)
}

fn outcome((code, result): (Code, String)) -> Call {
    match code {
        Code::Ok => Ok(result),
        Code::Failed => Err(Failure::Failed(result)),
        Code::Threw => Err(Failure::Threw(result)),
    }
}

// `gufo_realtime_transcription_new`'s caller keeps the callbacks and context
// valid; every pointer passed below outlives the call it is passed to, and
// the session frees each handle once.
#[allow(unsafe_code)]
impl Host for CHost {
    fn send_text(&self, text: &str) -> bool {
        // SAFETY: valid callbacks and context; the bytes are borrowed for the call.
        unsafe { self.0.send_text.expect("validated")(self.0.context, text.as_ptr(), text.len()) }
    }

    fn cancelled(&self) -> bool {
        // SAFETY: as above.
        unsafe { self.0.cancelled.expect("validated")(self.0.context) }
    }

    fn serves_model(&self, name: &str) -> bool {
        let serves = self.0.serves_model.expect("validated");
        // SAFETY: as above.
        unsafe { serves(self.0.context, name.as_ptr(), name.len()) }
    }

    fn log_info(&self, line: &str) {
        // SAFETY: as above.
        unsafe { self.0.log_info.expect("validated")(self.0.context, line.as_ptr(), line.len()) }
    }

    fn transcribe(
        &self,
        pcm16: &[u8],
        language: &str,
        prompt: &str,
        on_text: OnText,
    ) -> (Call, usize, usize) {
        let (transcribe, context) = (self.0.transcribe.expect("validated"), self.0.context);
        let (language, prompt) = (
            as_c_bytes(language.as_bytes()),
            as_c_bytes(prompt.as_bytes()),
        );
        let (mut chunks, mut samples) = (0, 0);
        let (data, len) = (pcm16.as_ptr(), pcm16.len());
        // SAFETY: as above.
        let result = run(on_text, |run| unsafe {
            transcribe(
                context,
                data,
                len,
                language,
                prompt,
                &mut chunks,
                &mut samples,
                run,
            )
        });
        (outcome(result), chunks, samples)
    }

    fn live_open(&self) -> Result<Handle, String> {
        let (live_open, context) = (self.0.live_open.expect("validated"), self.0.context);
        // SAFETY: as above.
        open(|run| unsafe { live_open(context, run) })
    }

    fn live_push(&self, live: Handle, samples: &[f32], on_text: OnText) -> Call {
        let (push, context) = (self.0.live_push.expect("validated"), self.0.context);
        let (data, n) = (samples.as_ptr(), samples.len());
        // SAFETY: as above.
        outcome(run(on_text, |run| unsafe {
            push(context, live.as_ptr(), data, n, run)
        }))
    }

    fn live_finish(&self, live: Handle, on_text: OnText) -> Call {
        let (finish, context) = (self.0.live_finish.expect("validated"), self.0.context);
        // SAFETY: as above.
        outcome(run(on_text, |run| unsafe {
            finish(context, live.as_ptr(), run)
        }))
    }

    fn live_free(&self, live: Handle) {
        // SAFETY: as above.
        unsafe { self.0.live_free.expect("validated")(self.0.context, live.as_ptr()) }
    }

    fn vad_open(&self, threshold: f64, silence_duration_ms: i32) -> Result<Handle, String> {
        let (vad_open, context) = (self.0.vad_open.expect("validated"), self.0.context);
        // SAFETY: as above.
        open(|run| unsafe { vad_open(context, threshold, silence_duration_ms, run) })
    }

    fn vad_push(
        &self,
        vad: Handle,
        samples: &[f32],
        events: &mut Vec<GufoRealtimeVadEvent>,
    ) -> bool {
        let push = self.0.vad_push.expect("validated");
        let (data, n, events) = (
            samples.as_ptr(),
            samples.len(),
            (events as *mut Vec<_>).cast(),
        );
        // SAFETY: as above.
        unsafe { push(self.0.context, vad.as_ptr(), data, n, on_vad_event, events) }
    }

    fn vad_free(&self, vad: Handle) {
        // SAFETY: as above.
        unsafe { self.0.vad_free.expect("validated")(self.0.context, vad.as_ptr()) }
    }
}

/// Creates a session, or returns null on invalid input.
///
/// # Safety
/// `id` and `model` point to `id_len` and `model_len` readable bytes (or are
/// null at length 0); `host` is null or valid for this call. The host's
/// callbacks and context stay valid until the handle is freed and never
/// re-enter it.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_realtime_transcription_new(
    id: *const u8,
    id_len: usize,
    model: *const u8,
    model_len: usize,
    supports_live: bool,
    host: *const GufoRealtimeTranscriptionHost,
) -> *mut GufoRealtimeTranscription {
    guard(std::ptr::null_mut(), || {
        // SAFETY: the caller passes readable bytes and a null or valid host.
        let (id, model, host) =
            unsafe { (input(id, id_len), input(model, model_len), host.as_ref()) };
        let (Some(id), Some(model), Some(host)) = (id, model, host) else {
            return std::ptr::null_mut();
        };
        let complete = host.send_text.is_some()
            && host.cancelled.is_some()
            && host.serves_model.is_some()
            && host.log_info.is_some()
            && host.transcribe.is_some()
            && host.live_open.is_some()
            && host.live_push.is_some()
            && host.live_finish.is_some()
            && host.live_free.is_some()
            && host.vad_open.is_some()
            && host.vad_push.is_some()
            && host.vad_free.is_some();
        if !complete {
            return std::ptr::null_mut();
        }
        let (id, model) = (String::from_utf8_lossy(id), String::from_utf8_lossy(model));
        let inner = Session::new(
            id.into_owned(),
            model.into_owned(),
            supports_live,
            CHost(*host),
        );
        Box::into_raw(Box::new(GufoRealtimeTranscription { inner }))
    })
}

/// Frees a session with the live stream and detector it holds. Null is a
/// no-op.
///
/// # Safety
/// `session` is null or a live handle from `gufo_realtime_transcription_new`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_realtime_transcription_free(session: *mut GufoRealtimeTranscription) {
    guard((), || {
        if !session.is_null() {
            // SAFETY: the caller transfers ownership of a live handle.
            drop(unsafe { Box::from_raw(session) });
        }
    });
}

/// OK while the socket is open, CLOSED once it closed, INTERNAL on invalid
/// input (or, through `guard`, a panic).
fn status(open: Option<bool>) -> GufoRealtimeVoiceStatus {
    match open {
        Some(true) => GufoRealtimeVoiceStatus::Ok,
        Some(false) => GufoRealtimeVoiceStatus::Closed,
        None => GufoRealtimeVoiceStatus::Internal,
    }
}

/// Sends `session.created`.
///
/// # Safety
/// `session` is null or a live, unaliased handle.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_realtime_transcription_start(
    session: *mut GufoRealtimeTranscription,
) -> GufoRealtimeVoiceStatus {
    guard(GufoRealtimeVoiceStatus::Internal, || {
        // SAFETY: the caller passes a null or live, unaliased handle.
        status(unsafe { session.as_mut() }.map(|session| session.inner.start()))
    })
}

/// Handles one client text message.
///
/// # Safety
/// `session` is null or a live, unaliased handle, and `raw` points to `len`
/// readable bytes (or is null at length 0).
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_realtime_transcription_handle(
    session: *mut GufoRealtimeTranscription,
    raw: *const u8,
    len: usize,
) -> GufoRealtimeVoiceStatus {
    guard(GufoRealtimeVoiceStatus::Internal, || {
        // SAFETY: the caller passes a null or live, unaliased handle and `len`
        // readable bytes.
        let (session, raw) = unsafe { (session.as_mut(), input(raw, len)) };
        status(
            session
                .zip(raw)
                .map(|(session, raw)| session.inner.handle(raw)),
        )
    })
}
