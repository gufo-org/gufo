//! `/v1/realtime?intent=transcription`: the protocol session of one WebSocket,
//! with the model's transcriptions and live streams. Everything runs on the
//! thread that serves the socket.

use crate::audio_file::{self, ModelAudio, Unread};
use crate::clip::{Listener, Transcriber, Verdict, Wanted, transcribe};
use crate::metrics::{self, SessionKind};
use crate::transcription::Transcription;
use crate::voice_activity::{EventKind, MINIMUM_SPEECH_MS, VoiceActivity};
use crate::{pcm, resample};
use gufo_audio_model as callback;
use gufo_audio_model::{GufoAsrModel, GufoAudioCancel, set};
use gufo_ffi::{guard_or, try_lossy};
use gufo_http_server::GufoWsSession;
use gufo_realtime_voice::transcription::{Call, Failure, Host, OnText, Session, Turn};
use gufo_serve_host::GufoServeBytes;
use std::cell::Cell;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Mutex, PoisonError};

/// The audio of the protocol.
const RATE: u32 = 24_000;

/// A failure of the model as the protocol tells it.
fn told(failure: callback::Failure) -> Failure {
    match failure {
        callback::Failure::Failed(reason) => Failure::Failed(reason),
        callback::Failure::Threw(reason) => Failure::Threw(reason),
        callback::Failure::Raised => Failure::Raised,
    }
}

/// Audio of a socket, at the model's rate, as the model takes it.
pub(crate) fn socket_audio(samples: Vec<f32>, rate: u32) -> Result<ModelAudio, callback::Failure> {
    if rate == 16_000 {
        return Ok(ModelAudio::Pcm16k(samples));
    }
    match audio_file::encode_mono_float_wav(&samples, rate) {
        Ok(file) => Ok(ModelAudio::Wav { file, samples: samples.len() }),
        Err(Unread::Invalid(reason)) => Err(callback::Failure::Threw(reason)),
        Err(Unread::NoMemory) => Err(callback::Failure::no_memory()),
    }
}

/// The session waiting for the transcript of one turn.
struct Waiting<'a> {
    socket: &'a GufoWsSession,
    on_text: Mutex<OnText<'a>>,
}

// SAFETY: the thread that lent the closure waits until the model's call ended,
// and the lock lets one thread at a time run it.
#[allow(unsafe_code)]
unsafe impl Sync for Waiting<'_> {}

impl Listener for Waiting<'_> {
    fn cancelled(&self) -> bool {
        self.socket.is_closed()
    }
    fn streams(&self) -> bool {
        true
    }
    fn on_text(&self, text: &[u8]) -> Verdict {
        let mut on_text = self.on_text.lock().unwrap_or_else(PoisonError::into_inner);
        if on_text(text) { Verdict::GoOn } else { Verdict::Stop }
    }
}

/// A live stream of the model, counted until it is gone.
struct Live<'a> {
    model: &'a GufoAsrModel,
    handle: NonNull<c_void>,
    session: metrics::Session,
}

#[allow(unsafe_code)]
impl Drop for Live<'_> {
    fn drop(&mut self) {
        if let Some(free) = self.model.live_free {
            // SAFETY: `live_open` gave the handle to this value alone.
            unsafe { free(self.handle.as_ptr()) }
        }
    }
}

/// Whether the socket behind `call` closed.
#[allow(unsafe_code)]
unsafe extern "C" fn closed(call: *mut c_void) -> bool {
    // SAFETY: `live_open` passes the session's socket, which outlives its
    // streams.
    guard_or(true, || Some(unsafe { call.cast::<GufoWsSession>().as_ref()? }.is_closed()))
}

/// One socket with the service it is served from.
struct SocketHost<'a> {
    socket: &'a GufoWsSession,
    service: &'a Transcription,
    log: &'a dyn Fn(&str),
    /// The model raised something without a message, which ends the session.
    raised: &'a Cell<bool>,
}

impl SocketHost<'_> {
    fn seen<T>(&self, result: Result<T, callback::Failure>) -> Result<T, Failure> {
        result.map_err(|failure| {
            if failure == callback::Failure::Raised {
                self.raised.set(true);
            }
            told(failure)
        })
    }
}

// SAFETY (every call of the table): the owner of the model promised that its
// functions are valid from any thread; every range and pointer passed outlives
// the call, and a stream goes back to the model that opened it.
#[allow(unsafe_code)]
impl<'a> Host for SocketHost<'a> {
    type Live = Live<'a>;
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
        (self.log)(line);
    }

    fn transcribe(
        &self,
        pcm16: &[u8],
        language: &str,
        prompt: &str,
        on_text: OnText,
    ) -> (Call, usize, usize) {
        let limits = self.service.limits();
        let samples = resample::resample(pcm::decode(pcm16), RATE, limits.input_sample_rate);
        let count = samples.len();
        let audio = match socket_audio(samples, limits.input_sample_rate) {
            Ok(audio) => audio,
            Err(failure) => return (Err(told(failure)), 0, count),
        };
        let wanted = Wanted {
            prompt: prompt.as_bytes(),
            language: language.as_bytes(),
            maximum_new_tokens: limits.default_new_tokens,
        };
        let waiting = Waiting { socket: self.socket, on_text: Mutex::new(on_text) };
        let (ended, heard) = transcribe(self.service, &audio, wanted, &waiting);
        let transcript = heard.as_ref().map(|heard| heard.transcript());
        let chunks = transcript.map_or(0, |transcript| transcript.facts.chunks);
        let text = ended.and_then(|()| {
            let text = transcript.map_or(&[][..], |transcript| transcript.text);
            try_lossy(text).map_err(|_| callback::Failure::no_memory())
        });
        (self.seen(text), chunks, count)
    }

    fn live_open(&self, language: &str) -> Result<Live<'a>, Failure> {
        let model = self.service.model().filter(|_| self.service.supports_live());
        let Some(model) = model else {
            return Err(Failure::Failed(
                "live transcription is not supported by this model".into(),
            ));
        };
        let language = GufoServeBytes::new(language.as_bytes());
        let socket: *const GufoWsSession = self.socket;
        let cancel = GufoAudioCancel { call: socket.cast_mut().cast(), cancelled: closed };
        let mut handle = std::ptr::null_mut();
        let opened = set(model.live_open).and_then(|open| {
            // SAFETY: see above.
            callback::run(&mut |_| false, |out| unsafe {
                open(model.context, RATE, language, &raw const cancel, &raw mut handle, out)
            })
        });
        // Taken first, so that a stream never leaks.
        let live = NonNull::new(handle).map(|handle| Live {
            model,
            handle,
            session: self.service.open_session(SessionKind::Live),
        });
        let reason = self.seen(opened)?;
        live.ok_or(Failure::Failed(reason))
    }

    fn live_push(&self, live: &mut Live<'a>, samples: &[f32], on_text: OnText) -> Call {
        let pushed = set(live.model.live_push).and_then(|push| {
            // SAFETY: see above.
            callback::run(on_text, |out| unsafe {
                push(live.handle.as_ptr(), samples.as_ptr(), samples.len(), out)
            })
        });
        if pushed.is_ok() {
            live.session.heard(samples.len(), RATE);
        }
        self.seen(pushed)
    }

    fn live_finish(&self, live: Live<'a>, on_text: OnText) -> Call {
        self.seen(set(live.model.live_finish).and_then(|finish| {
            // SAFETY: see above.
            callback::run(on_text, |out| unsafe { finish(live.handle.as_ptr(), out) })
        }))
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

/// Serves one transcription session on the calling thread until its socket
/// closes; false after an internal failure. Fails with what the model raised
/// without a message.
pub fn serve_transcription(
    transcriber: Transcriber<'_>,
    socket: &GufoWsSession,
    id: &str,
    log: &dyn Fn(&str),
) -> Result<bool, callback::Failure> {
    let service = transcriber.service;
    let raised = Cell::new(false);
    let served = guard_or(false, || {
        let host = SocketHost { socket, service, log, raised: &raised };
        let model = String::from_utf8_lossy(&service.core.names.primary).into_owned();
        let mut session = Session::new(id.to_owned(), model, service.supports_live(), host);
        let mut open = session.start();
        while open && let Some(message) = socket.receive() {
            open = session.handle(&message);
        }
        Some(true)
    });
    if raised.get() { Err(callback::Failure::Raised) } else { Ok(served) }
}
