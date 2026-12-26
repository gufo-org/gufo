//! `/v1/audio/speech/stream`: the protocol session of one WebSocket, with the
//! speech service behind it. The session runs on the thread that serves the
//! socket. An utterance whose text arrives while it is
//! spoken has a thread of its own, which sends the audio.

use crate::model_thread;
use crate::pcm;
use crate::speech::{Fault, Flight, Format, Listener, Reply, Speaker, Speech, Streamed};
use crate::text_queue::{Input, TextQueue, has_words};
use gufo_ffi::guard;
use gufo_http_server::GufoWsSession;
use gufo_speech_stream::{
    Audio, Call, FAILED, Host, KEEP_READING, Session, error_event, json_string,
};
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::{Scope, ScopedJoinHandle};
use std::time::Duration;

const INVALID_AUDIO: &str = "invalid_audio";
const GENERATION_FAILED: &str = "generation_failed";
const UNREAD_TEXT: &str = "speech ended before its text input";

/// What the session and the thread that speaks an utterance share.
struct Utterance {
    flight: Flight,
    text: TextQueue,
    /// The session ends the utterance itself and does not report how.
    stopping: AtomicBool,
    /// Set once the speech ended, with the reason of a failure.
    ended: OnceLock<Result<(), String>>,
}

impl Utterance {
    fn new(flight: Flight) -> Self {
        Self {
            flight,
            text: TextQueue::default(),
            stopping: AtomicBool::new(false),
            ended: OnceLock::new(),
        }
    }

    /// Speaks `request` to its end, on the utterance's own thread.
    fn speak(&self, socket: &GufoWsSession, request: &Speech<'_>) {
        let failed = Err(GENERATION_FAILED.to_owned());
        let result =
            guard(failed, move || Speaking::new(socket, &self.text).run(&self.flight, request));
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

    fn run(&self, flight: &Flight, request: &Speech<'_>) -> Result<(), String> {
        let (code, reason) = match request.run_live(flight, self) {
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
            || self.text.is_cancelled()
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
    log: &'env dyn Fn(&str),
    /// The runner raised an exception without a message.
    raised: Cell<bool>,
    spoken: RefCell<Option<Flight>>,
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

    fn log_info(&self, line: &str) {
        (self.log)(line);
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
        let flight = speech.admit();
        let told = flight.clone();
        audio.on_delivered(move |whole| told.delivered(whole));
        if speech.format() != Format::Wav {
            audio.chunked = true;
            let mut take =
                |piece: &[u8]| audio.take(piece, |bytes| socket.send_binary(bytes), cancelled);
            return match speech.stream(&flight, &cancelled, &mut take) {
                Ok(Streamed { error: Some(code), .. }) => Call::Failed(code.into()),
                ended => self.answer(ended.map(drop)),
            };
        }
        self.answer(speech.whole(&flight, &cancelled).map(|spoken| {
            audio.take(&spoken.wav, |bytes| socket.send_binary(bytes), cancelled);
        }))
    }

    fn dual_track_start(&self, body: &str) -> Call {
        self.stop();
        let request = match self.speaker.read_live(body.as_bytes()) {
            Ok(request) => request,
            Err(fault) => return self.answer(Err(fault)),
        };
        let utterance = Arc::new(Utterance::new(request.admit()));
        let socket = self.socket;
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
            Some(Ok(())) => {
                self.spoken.replace(Some(utterance.flight.clone()));
                Call::Ok
            }
            Some(Err(reason)) => Call::Failed(reason.clone()),
            None => Call::Failed(GENERATION_FAILED.into()),
        }
    }

    fn dual_track_sent(&self, whole: bool) {
        if let Some(flight) = self.spoken.take() {
            flight.delivered(whole);
        }
    }
}

/// How the session of a socket ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SocketEnd {
    /// Its client ended it, or the socket closed.
    Closed,
    /// It failed: the caller closes the socket.
    Failed,
    /// The runner raised an exception without a message.
    Raised,
}

/// Serves one speech session on the calling thread until its client ends it or
/// its socket closes, and ends every thread it started. `log` takes one line,
/// without the request's name.
pub fn serve_speech(speaker: Speaker<'_>, socket: &GufoWsSession, log: &dyn Fn(&str)) -> SocketEnd {
    guard(SocketEnd::Failed, || {
        std::thread::scope(|threads| {
            let host = SocketHost {
                socket,
                threads,
                active: RefCell::default(),
                speaker,
                log,
                raised: Cell::new(false),
                spoken: RefCell::default(),
            };
            let mut session = Session::new(speaker.facts());
            let mut close = KEEP_READING;
            while close == KEEP_READING
                && let Some(message) = socket.receive()
            {
                close = session.handle(&host, &message);
            }
            match close {
                _ if host.raised.get() => SocketEnd::Raised,
                FAILED => SocketEnd::Failed,
                _ => SocketEnd::Closed,
            }
        })
    })
}
