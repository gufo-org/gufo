//! `/v1/audio/speech/stream`: the protocol session of one WebSocket, with the
//! speech service behind it. The session runs on the thread that serves the
//! socket. An utterance whose text arrives while it is
//! spoken has a thread of its own, which sends the audio.

use crate::callback::{CALL_FAILED, CALL_OK, CALL_RAISED, GufoAudioCall, model_thread};
use crate::ffi::GufoAudioService;
use crate::pcm;
use crate::speech::{Fault, Format, GufoSpeechRunner, Listener, Reply, Speaker, Speech, Streamed};
use crate::text_queue::{Input, TextQueue, has_words};
use gufo_ffi::{guard, guard_or};
use gufo_http_server::GufoWsSession;
use gufo_serve_host::GufoServeBytes;
use gufo_speech_stream::{
    Audio, Call, FAILED, Host, KEEP_READING, Session, error_event, json_string,
};
use std::cell::{Cell, RefCell};
use std::ffi::c_void;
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

type LogFn = unsafe extern "C" fn(context: *mut c_void, line: GufoServeBytes);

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
    fn speak(&self, socket: &GufoWsSession, request: &Speech<'_>) {
        let failed = Err(GENERATION_FAILED.to_owned());
        let result = guard(failed, move || Speaking::new(socket, &self.text).run(request));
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

/// The speech of one utterance.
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

    fn run(&self, request: &Speech<'_>) -> Result<(), String> {
        let (code, reason) = match request.run_live(self) {
            Ok(()) => return Ok(()),
            Err(Fault::Failed { code, message }) => (code, message),
            Err(Fault::Threw(message)) => ("", message),
            Err(_) => return Err(GENERATION_FAILED.into()),
        };
        Err(if self.invalid.load(Ordering::Acquire) || code == INVALID_AUDIO {
            INVALID_AUDIO.into()
        } else if self.cancelled() {
            "cancelled".into()
        } else if reason.is_empty() {
            GENERATION_FAILED.into()
        } else {
            reason
        })
    }
}

impl Listener for Speaking<'_> {
    fn next_text(&self, wait: Duration) -> Input {
        if self.socket.is_closed() { Input::Cancelled } else { self.text.pull(wait) }
    }

    fn on_audio(&self, samples: &[f32]) -> bool {
        if self.socket.is_closed() {
            return false;
        }
        let Ok(audio) = pcm::encode(samples) else {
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

/// The utterance being spoken while its text arrives.
struct Active<'scope> {
    utterance: Arc<Utterance>,
    thread: ScopedJoinHandle<'scope, ()>,
}

/// One socket and the speech service behind it.
struct SocketHost<'scope, 'env> {
    socket: &'env GufoWsSession,
    threads: &'scope Scope<'scope, 'env>,
    active: RefCell<Option<Active<'scope>>>,
    speaker: Speaker<'env>,
    log: (*mut c_void, LogFn),
    /// The runner raised an exception without a message.
    raised: Cell<bool>,
}

impl SocketHost<'_, '_> {
    fn answer(&self, result: Result<(), Fault>) -> Call {
        let Err(fault) = result else { return Call::Ok };
        if fault == Fault::Raised {
            self.raised.set(true);
            return Call::Raised;
        }
        match fault.reply() {
            Ok(reply) => Call::Failed(error_body(&reply)),
            Err(message) => Call::Threw(message.into()),
        }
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

/// The body of an error reply to a speech request.
fn error_body(Reply { code, message, .. }: &Reply<'_>) -> String {
    format!(
        r#"{{"error":{{"message":{},"type":"invalid_request_error","code":"{code}"}}}}"#,
        json_string(&String::from_utf8_lossy(message))
    )
}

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

    #[allow(unsafe_code)]
    fn log_info(&self, line: &str) {
        let (context, log) = self.log;
        // SAFETY: valid during the session, as `gufo_audio_serve_speech`'s
        // caller guarantees; the line outlives the call.
        unsafe { log(context, GufoServeBytes::new(line.as_bytes())) }
    }

    fn validate(&self, body: &str) -> Call {
        self.answer(self.speaker.check(body.as_bytes()))
    }

    fn synthesize(&self, body: &str, audio: &mut Audio) -> Call {
        let (socket, body) = (self.socket, body.as_bytes());
        let cancelled = || socket.is_closed();
        let speech = match self.speaker.read(body) {
            Ok(speech) => speech,
            Err(fault) => return self.answer(Err(fault)),
        };
        if speech.format() != Format::Wav {
            audio.chunked = true;
            let mut take =
                |piece: &[u8]| audio.take(piece, |bytes| socket.send_binary(bytes), cancelled);
            return match speech.stream(&cancelled, &mut take) {
                Ok(Streamed { error: Some(code), .. }) => Call::Failed(code.into()),
                ended => self.answer(ended.map(drop)),
            };
        }
        self.answer(speech.whole(&cancelled).map(|spoken| {
            audio.take(&spoken.wav, |bytes| socket.send_binary(bytes), cancelled);
        }))
    }

    fn dual_track_start(&self, body: &str) -> Call {
        self.stop();
        let request = match self.speaker.read_live(body.as_bytes()) {
            Ok(request) => request,
            Err(fault) => return self.answer(Err(fault)),
        };
        let (socket, utterance) = (self.socket, Arc::new(Utterance::default()));
        let shared = Arc::clone(&utterance);
        let speak = move || shared.speak(socket, &request);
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

/// Serves one speech session until its client ends it or its socket closes.
/// `GUFO_AUDIO_CALL_RAISED` when the runner raised an exception without a
/// message, and `GUFO_AUDIO_CALL_FAILED` after any other failure.
///
/// # Safety
/// `service` and `socket` are null or live. `runner` is null or valid, and so
/// are its callbacks and context and those of the log, until the call returns.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_audio_serve_speech(
    service: *const GufoAudioService,
    socket: *const GufoWsSession,
    runner: *const GufoSpeechRunner,
    context: *mut c_void,
    log_info: Option<LogFn>,
) -> GufoAudioCall {
    guard_or(CALL_FAILED, || {
        // SAFETY: as the caller guarantees.
        let (service, socket, runner) =
            unsafe { (service.as_ref()?, socket.as_ref()?, runner.as_ref()?) };
        // SAFETY: as above.
        let speaker = unsafe { Speaker::new(service, runner) }?;
        let log = (context, log_info?);
        std::thread::scope(|threads| {
            let host = SocketHost {
                socket,
                threads,
                active: RefCell::default(),
                speaker,
                log,
                raised: Cell::new(false),
            };
            let mut session = Session::new(speaker.facts());
            let mut close = KEEP_READING;
            while close == KEEP_READING
                && let Some(message) = socket.receive()
            {
                close = session.handle(&host, &message);
            }
            Some(match close {
                _ if host.raised.get() => CALL_RAISED,
                FAILED => CALL_FAILED,
                _ => CALL_OK,
            })
        })
    })
}
