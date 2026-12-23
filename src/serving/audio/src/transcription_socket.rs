//! `/v1/realtime?intent=transcription`: the protocol session of one WebSocket,
//! with the runner's transcriptions and live streams behind the caller's
//! callbacks. Everything runs on the thread that serves the socket.

use crate::ffi::GufoAudioService;
use crate::transcription::Transcription;
use crate::voice_activity::{EventKind, MINIMUM_SPEECH_MS, VoiceActivity};
use crate::{pcm, resample};
use gufo_ffi::guard_or;
use gufo_http_server::GufoWsSession;
use gufo_realtime_voice::transcription::{Call, Failure, Host, OnText, Session, Turn};
use gufo_serve_host::GufoServeBytes;
use std::ffi::c_void;
use std::ptr::NonNull;

/// The audio of the protocol.
const RATE: u32 = 24_000;

/// How a callback ended, as a raw integer: the caller's value may lie outside
/// the C enum.
pub type GufoAudioCall = u32;

const CALL_OK: u32 = 0;
const CALL_FAILED: u32 = 1;
const CALL_THREW: u32 = 2;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoAudioSink {
    pub call: *mut c_void,
    pub on_text: unsafe extern "C" fn(call: *mut c_void, text: GufoServeBytes) -> bool,
    pub on_result: unsafe extern "C" fn(call: *mut c_void, text: GufoServeBytes),
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoAudioClip {
    pub samples: *const f32,
    pub sample_count: usize,
    pub language: GufoServeBytes,
    pub prompt: GufoServeBytes,
}

type LiveFn = unsafe extern "C" fn(
    context: *mut c_void,
    live: *mut c_void,
    samples: *const f32,
    sample_count: usize,
    sink: *const GufoAudioSink,
) -> GufoAudioCall;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoAudioTranscriber {
    pub context: *mut c_void,
    pub supports_live: bool,
    pub input_sample_rate: u32,
    pub log_info: Option<unsafe extern "C" fn(context: *mut c_void, line: GufoServeBytes)>,
    pub transcribe: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            clip: *const GufoAudioClip,
            chunks: *mut usize,
            sink: *const GufoAudioSink,
        ) -> GufoAudioCall,
    >,
    pub live_open: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            rate: u32,
            language: GufoServeBytes,
            live: *mut *mut c_void,
            sink: *const GufoAudioSink,
        ) -> GufoAudioCall,
    >,
    pub live_push: Option<LiveFn>,
    pub live_finish: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            live: *mut c_void,
            sink: *const GufoAudioSink,
        ) -> GufoAudioCall,
    >,
    pub live_free: Option<unsafe extern "C" fn(live: *mut c_void)>,
}

/// What a running call's callbacks write to.
struct Pending<'a> {
    on_text: OnText<'a>,
    result: String,
}

#[allow(unsafe_code)]
unsafe extern "C" fn on_text(call: *mut c_void, text: GufoServeBytes) -> bool {
    guard_or(false, || {
        // SAFETY: `call` is the `Pending` of the running call, which has no
        // other user meanwhile, and the caller lends `text` for the call.
        let (pending, text) = unsafe { (call.cast::<Pending>().as_mut()?, text.get()?) };
        Some((pending.on_text)(text))
    })
}

#[allow(unsafe_code)]
unsafe extern "C" fn on_result(call: *mut c_void, text: GufoServeBytes) {
    guard_or((), || {
        // SAFETY: as in `on_text`.
        let (pending, text) = unsafe { (call.cast::<Pending>().as_mut()?, text.str_lossy()?) };
        pending.result = text.into_owned();
        Some(())
    });
}

/// Runs one callback with a sink for its text and its result.
fn run(on_text_fn: OnText, call: impl FnOnce(*const GufoAudioSink) -> GufoAudioCall) -> Call {
    let mut pending = Pending { on_text: on_text_fn, result: String::new() };
    let sink = GufoAudioSink { call: (&raw mut pending).cast(), on_text, on_result };
    match call(&raw const sink) {
        CALL_OK => Ok(pending.result),
        CALL_FAILED => Err(Failure::Failed(pending.result)),
        CALL_THREW => Err(Failure::Threw(pending.result)),
        _ => Err(Failure::Raised),
    }
}

/// A live stream of the caller.
struct Live {
    handle: NonNull<c_void>,
    free: unsafe extern "C" fn(*mut c_void),
}

#[allow(unsafe_code)]
impl Drop for Live {
    fn drop(&mut self) {
        // SAFETY: `live_open` gave the handle to this value alone.
        unsafe { (self.free)(self.handle.as_ptr()) }
    }
}

/// One socket and the callbacks of a [`GufoAudioTranscriber`], all present.
struct SocketHost<'a> {
    socket: &'a GufoWsSession,
    service: &'a Transcription,
    context: *mut c_void,
    input_sample_rate: u32,
    log_info: unsafe extern "C" fn(*mut c_void, GufoServeBytes),
    transcribe: unsafe extern "C" fn(
        *mut c_void,
        *const GufoAudioClip,
        *mut usize,
        *const GufoAudioSink,
    ) -> GufoAudioCall,
    live_open: unsafe extern "C" fn(
        *mut c_void,
        u32,
        GufoServeBytes,
        *mut *mut c_void,
        *const GufoAudioSink,
    ) -> GufoAudioCall,
    live_push: LiveFn,
    live_finish:
        unsafe extern "C" fn(*mut c_void, *mut c_void, *const GufoAudioSink) -> GufoAudioCall,
    live_free: unsafe extern "C" fn(*mut c_void),
}

impl<'a> SocketHost<'a> {
    fn new(
        socket: &'a GufoWsSession,
        service: &'a Transcription,
        transcriber: &GufoAudioTranscriber,
    ) -> Option<Self> {
        Some(Self {
            socket,
            service,
            context: transcriber.context,
            input_sample_rate: transcriber.input_sample_rate,
            log_info: transcriber.log_info?,
            transcribe: transcriber.transcribe?,
            live_open: transcriber.live_open?,
            live_push: transcriber.live_push?,
            live_finish: transcriber.live_finish?,
            live_free: transcriber.live_free?,
        })
    }
}

// The callbacks and their context are valid during the session, which
// `gufo_audio_serve_transcription`'s caller guarantees; every range and pointer
// passed below outlives the call it is passed to.
#[allow(unsafe_code)]
impl Host for SocketHost<'_> {
    type Live = Live;
    type Detector = VoiceActivity;

    fn send_text(&self, text: &str) -> bool {
        self.socket.send_text(text.as_bytes())
    }

    fn cancelled(&self) -> bool {
        self.socket.is_closed()
    }

    fn serves_model(&self, name: &str) -> bool {
        self.service.core.serves(name.as_bytes())
    }

    fn log_info(&self, line: &str) {
        // SAFETY: valid callback and context, as above.
        unsafe { (self.log_info)(self.context, GufoServeBytes::new(line.as_bytes())) }
    }

    fn transcribe(
        &self,
        pcm16: &[u8],
        language: &str,
        prompt: &str,
        on_text: OnText,
    ) -> (Call, usize, usize) {
        let samples = resample::resample(pcm::decode(pcm16), RATE, self.input_sample_rate);
        let clip = GufoAudioClip {
            samples: samples.as_ptr(),
            sample_count: samples.len(),
            language: GufoServeBytes::new(language.as_bytes()),
            prompt: GufoServeBytes::new(prompt.as_bytes()),
        };
        let mut chunks = 0;
        let result = run(on_text, |sink| {
            // SAFETY: valid callback and context, as above.
            unsafe { (self.transcribe)(self.context, &raw const clip, &raw mut chunks, sink) }
        });
        (result, chunks, samples.len())
    }

    fn live_open(&self, language: &str) -> Result<Live, Failure> {
        let language = GufoServeBytes::new(language.as_bytes());
        let mut handle = std::ptr::null_mut();
        let opened = run(&mut |_: &[u8]| false, |sink| {
            // SAFETY: valid callback and context, as above.
            unsafe { (self.live_open)(self.context, RATE, language, &raw mut handle, sink) }
        });
        // Taken first, so that a stream never leaks.
        let live = NonNull::new(handle).map(|handle| Live { handle, free: self.live_free });
        let reason = opened?;
        live.ok_or(Failure::Failed(reason))
    }

    fn live_push(&self, live: &mut Live, samples: &[f32], on_text: OnText) -> Call {
        let (data, len) = (samples.as_ptr(), samples.len());
        run(on_text, |sink| {
            // SAFETY: valid callback and context, as above, and a live stream.
            unsafe { (self.live_push)(self.context, live.handle.as_ptr(), data, len, sink) }
        })
    }

    fn live_finish(&self, live: Live, on_text: OnText) -> Call {
        run(on_text, |sink| {
            // SAFETY: as for `live_push`.
            unsafe { (self.live_finish)(self.context, live.handle.as_ptr(), sink) }
        })
    }

    fn detector(&self, threshold: f64, silence_duration_ms: i32) -> VoiceActivity {
        VoiceActivity::new(threshold, silence_duration_ms.max(0).cast_unsigned(), RATE)
    }

    fn detect(&self, detector: &mut VoiceActivity, samples: &[f32]) -> (Vec<Turn>, bool) {
        let events = detector.push(samples).into_iter();
        let turns = events.map(|event| Turn {
            start: event.kind == EventKind::Started,
            noise: matches!(event.kind,
                EventKind::Stopped { voiced_ms } if voiced_ms < MINIMUM_SPEECH_MS),
            sample: event.sample,
            offset: event.offset,
        });
        (turns.collect(), detector.speaking())
    }
}

/// Serves one transcription session until its socket closes; false after an
/// internal failure.
///
/// # Safety
/// `service` and `socket` are null or live. `transcriber` is null or valid,
/// with its callbacks and context, until the call returns, and `id` holds its
/// range.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_audio_serve_transcription(
    service: *const GufoAudioService,
    socket: *const GufoWsSession,
    id: GufoServeBytes,
    transcriber: *const GufoAudioTranscriber,
) -> bool {
    guard_or(false, || {
        // SAFETY: as the caller guarantees.
        let (service, socket, id, transcriber) = unsafe {
            (service.as_ref()?, socket.as_ref()?, id.str_lossy()?, transcriber.as_ref()?)
        };
        let service = service.transcription()?;
        let host = SocketHost::new(socket, service, transcriber)?;
        let model = String::from_utf8_lossy(&service.core.names.primary).into_owned();
        let mut session = Session::new(id.into_owned(), model, transcriber.supports_live, host);
        let mut open = session.start();
        while open && let Some(message) = socket.receive() {
            open = session.handle(&message);
        }
        Some(true)
    })
}
