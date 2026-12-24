//! `/v1/realtime` with a model that hears and speaks: one spoken conversation
//! over a WebSocket. The thread that serves the socket reads its messages and
//! finds the turns, so that an interruption stops a reply at once. A second
//! thread works on everything else in order: it owns the model's
//! conversation and sends the replies.

use crate::callback::{self, Failure, GufoAudioCall, GufoAudioSink};
use crate::ffi::GufoAudioService;
use crate::transcription::Transcription;
use crate::transcription_socket::GufoAudioClip;
use crate::voice_activity::{EventKind, MINIMUM_SPEECH_MS, VoiceActivity};
use crate::{pcm, resample};
use gufo_ffi::{guard, guard_or, input};
use gufo_http_server::GufoWsSession;
use gufo_realtime_voice::session::{
    self, ClientDecision, FunctionCall, Host, ResponseOutcome, Session, Settings, VadSettings,
};
use gufo_serve_host::GufoServeBytes;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering::SeqCst};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

/// The audio of the protocol.
const RATE: u32 = 24_000;
/// Client events waiting for a reply to end: one minute of audio in base64,
/// with framing.
const QUEUE_BYTES: usize = 8 << 20;
/// What a waiting end of a turn counts.
const TURN_END_BYTES: usize = 64;
/// Transcript tokens of a user turn, at most two minutes of speech. A model
/// that transcribes in windows may apply it to each window.
const TRANSCRIPT_TOKENS: usize = 1024;
/// A client may still play a reply this long after its estimated end.
const PLAYBACK_MARGIN_US: i64 = 300_000;
/// Audio before the start of speech is known: what confirms the start.
const CONFIRMING_MS: i32 = 60;
const QUEUE_FULL: &str = "too many events queued during a response";
const UNAVAILABLE: u16 = 1013;
const INTERNAL_ERROR: u16 = 1011;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoAudioConversationSettings {
    pub instructions: GufoServeBytes,
    pub tools: *const GufoServeBytes,
    pub tool_count: usize,
    pub audio_output: bool,
    pub reasoning: bool,
    pub max_output_tokens: usize,
    pub voice: GufoServeBytes,
    pub response_instructions: GufoServeBytes,
    pub call_tools: bool,
    pub out_of_band: bool,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GufoAudioReply {
    pub cancelled: bool,
    pub incomplete: bool,
    pub input_tokens: usize,
    pub output_tokens: usize,
    pub audio_samples: usize,
    pub first_text_ms: f64,
    pub first_audio_ms: f64,
    pub total_ms: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoAudioReplyEvents {
    pub call: *mut c_void,
    pub on_reasoning: unsafe extern "C" fn(call: *mut c_void, text: GufoServeBytes) -> bool,
    pub on_text: unsafe extern "C" fn(call: *mut c_void, text: GufoServeBytes) -> bool,
    pub on_audio:
        unsafe extern "C" fn(call: *mut c_void, samples: *const f32, sample_count: usize) -> bool,
    pub cancelled: unsafe extern "C" fn(call: *mut c_void) -> bool,
    pub on_tool_call:
        unsafe extern "C" fn(call: *mut c_void, name: GufoServeBytes, arguments: GufoServeBytes),
}

type SimpleFn = unsafe extern "C" fn(*mut c_void, *const GufoAudioSink) -> GufoAudioCall;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GufoAudioConversation {
    pub context: *mut c_void,
    pub input_sample_rate: u32,
    pub log_info: Option<unsafe extern "C" fn(context: *mut c_void, line: GufoServeBytes)>,
    pub open: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            rate: u32,
            sink: *const GufoAudioSink,
        ) -> GufoAudioCall,
    >,
    pub audio_open: Option<unsafe extern "C" fn(context: *mut c_void) -> bool>,
    pub supports_response_options: Option<unsafe extern "C" fn(context: *mut c_void) -> bool>,
    pub voices: Option<SimpleFn>,
    pub configure: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            settings: *const GufoAudioConversationSettings,
            sink: *const GufoAudioSink,
        ) -> GufoAudioCall,
    >,
    pub append_audio: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            samples: *const f32,
            sample_count: usize,
            sink: *const GufoAudioSink,
        ) -> GufoAudioCall,
    >,
    pub commit_audio: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            committed: *mut bool,
            sink: *const GufoAudioSink,
        ) -> GufoAudioCall,
    >,
    pub clear_audio: Option<SimpleFn>,
    pub truncate_reply: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            samples: usize,
            sink: *const GufoAudioSink,
        ) -> GufoAudioCall,
    >,
    pub add_user_text: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            text: GufoServeBytes,
            sink: *const GufoAudioSink,
        ) -> GufoAudioCall,
    >,
    pub add_tool_outputs: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            outputs: *const GufoServeBytes,
            output_count: usize,
            sink: *const GufoAudioSink,
        ) -> GufoAudioCall,
    >,
    pub delete_user_turn: Option<SimpleFn>,
    pub transcribe: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            clip: *const GufoAudioClip,
            max_new_tokens: usize,
            cancelled: unsafe extern "C" fn(call: *mut c_void) -> bool,
            call: *mut c_void,
            sink: *const GufoAudioSink,
        ) -> GufoAudioCall,
    >,
    pub respond: Option<
        unsafe extern "C" fn(
            context: *mut c_void,
            settings: *const GufoAudioConversationSettings,
            events: *const GufoAudioReplyEvents,
            reply: *mut GufoAudioReply,
            sink: *const GufoAudioSink,
        ) -> GufoAudioCall,
    >,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Work for the second thread.
enum Event {
    Client(Vec<u8>),
    /// Audio of a turn the reader found.
    Audio(Vec<u8>),
    /// The turn was noise.
    Clear,
    Commit {
        item: String,
        respond: bool,
    },
}

#[derive(Default)]
struct Queue {
    /// With the bytes each counts.
    events: VecDeque<(Event, usize)>,
    bytes: usize,
    closing: bool,
}

/// Turn detection as the client set it, and how often it did.
#[derive(Default)]
struct Detection {
    settings: Option<VadSettings>,
    generation: usize,
}

/// What both threads use.
struct Shared<'a> {
    socket: &'a GufoWsSession,
    session: Session,
    queue: Mutex<Queue>,
    ready: Condvar,
    detection: Mutex<Detection>,
    /// The client cancelled the running reply.
    cancel: AtomicBool,
    responding: AtomicBool,
    stopping: AtomicBool,
    /// The user speaks, which ends a reply.
    interrupting: AtomicBool,
    started: Instant,
    /// When the client has played what it was sent, as `now` tells time.
    playing_until: AtomicI64,
}

impl<'a> Shared<'a> {
    fn new(socket: &'a GufoWsSession, session: Session) -> Self {
        Self {
            socket,
            session,
            queue: Mutex::default(),
            ready: Condvar::new(),
            detection: Mutex::default(),
            cancel: AtomicBool::new(false),
            responding: AtomicBool::new(false),
            stopping: AtomicBool::new(false),
            interrupting: AtomicBool::new(false),
            started: Instant::now(),
            playing_until: AtomicI64::new(-PLAYBACK_MARGIN_US),
        }
    }

    /// Microseconds of this session.
    fn now(&self) -> i64 {
        i64::try_from(self.started.elapsed().as_micros()).unwrap_or(i64::MAX)
    }

    fn playing(&self) -> bool {
        self.now() < self.playing_until.load(SeqCst) + PLAYBACK_MARGIN_US
    }

    /// The client plays audio after what it still has, or when it arrives.
    fn plays(&self, samples: usize) {
        let length = i64::try_from(samples).unwrap_or(0) * 1_000_000 / i64::from(RATE);
        let from = self.playing_until.load(SeqCst).max(self.now());
        self.playing_until.store(from + length, SeqCst);
    }

    fn send(&self, json: &str) -> bool {
        self.socket.send_text(json.as_bytes())
    }

    fn refuse(&self, message: &str) -> bool {
        self.send(&self.session.error_event(message, "", "invalid_request"))
    }

    /// False when too much waits already.
    fn push(&self, event: Event, bytes: usize) -> bool {
        let mut queue = lock(&self.queue);
        if queue.bytes + bytes > QUEUE_BYTES {
            return false;
        }
        queue.bytes += bytes;
        queue.events.push_back((event, bytes));
        drop(queue);
        self.ready.notify_one();
        true
    }

    fn push_audio(&self, pcm: &[u8]) -> bool {
        pcm.is_empty() || self.push(Event::Audio(pcm.to_vec()), pcm.len() * 4 / 3)
    }

    /// The next event, or `None` once the session ends.
    fn next(&self) -> Option<Event> {
        let mut queue = lock(&self.queue);
        loop {
            if queue.closing {
                return None;
            }
            if let Some((event, bytes)) = queue.events.pop_front() {
                queue.bytes -= bytes;
                return Some(event);
            }
            queue = self.ready.wait(queue).unwrap_or_else(PoisonError::into_inner);
        }
    }
}

/// Ends the second thread when the reader is done, also when it panics.
struct Stop<'a>(&'a Shared<'a>);

impl Drop for Stop<'_> {
    fn drop(&mut self) {
        lock(&self.0.queue).closing = true;
        self.0.stopping.store(true, SeqCst);
        self.0.cancel.store(true, SeqCst);
        self.0.ready.notify_all();
    }
}

/// The thread that serves the socket. Its functions return false when the
/// socket closed.
struct Reader<'a> {
    shared: &'a Shared<'a>,
    generation: usize,
    detector: Option<VoiceActivity>,
    /// The latest audio outside a turn.
    recent: Vec<u8>,
    /// The item of the turn being heard.
    item: String,
}

impl Reader<'_> {
    fn run(&mut self) {
        while let Some(message) = self.shared.socket.receive() {
            if !self.message(message) {
                return;
            }
        }
    }

    /// Everything but the end of a reply goes to the second thread, in order.
    fn message(&mut self, raw: Vec<u8>) -> bool {
        let shared = self.shared;
        let settings = self.settings();
        let responding = shared.responding.load(SeqCst);
        match shared.session.classify_client_event(&raw, settings.is_some(), responding) {
            ClientDecision::Error(event) => shared.send(&event),
            ClientDecision::Cancel => {
                shared.cancel.store(true, SeqCst);
                true
            }
            ClientDecision::VadAudio(pcm) => {
                settings.is_none_or(|settings| self.detect(&settings, &pcm))
            }
            ClientDecision::Queue => {
                let bytes = raw.len();
                shared.push(Event::Client(raw), bytes) || shared.refuse(QUEUE_FULL)
            }
        }
    }

    /// Turn detection as it is set now; a change starts it anew.
    fn settings(&mut self) -> Option<VadSettings> {
        let (settings, generation) = {
            let detection = lock(&self.shared.detection);
            (detection.settings, detection.generation)
        };
        if settings.is_none() || generation != self.generation {
            self.generation = generation;
            self.detector = None;
            self.shared.interrupting.store(false, SeqCst);
        }
        settings
    }

    fn detect(&mut self, settings: &VadSettings, pcm: &[u8]) -> bool {
        let shared = self.shared;
        let detector = self.detector.get_or_insert_with(|| {
            self.recent.clear();
            let silence = settings.silence_duration_ms.max(0).cast_unsigned();
            VoiceActivity::new(settings.threshold, silence, RATE)
        });
        // What the client still plays must not start a turn through its
        // microphone.
        detector.guard(shared.playing());
        let events = detector.push(&pcm::decode(pcm));
        let speaking = detector.speaking();
        let mut done = 0;
        for event in events {
            let at = (event.offset * 2).clamp(done, pcm.len());
            let piece = &pcm[done..at];
            done = at;
            let ms = i64::try_from(event.sample * 1000 / u64::from(RATE)).unwrap_or(i64::MAX);
            let queued = match event.kind {
                EventKind::Started => {
                    // The client hears of the speech before the reply it
                    // interrupts ends.
                    let (item, started) = shared.session.vad_speech_started(ms);
                    self.item = item;
                    if !shared.send(&started) {
                        return false;
                    }
                    shared.interrupting.store(settings.interrupt_response, SeqCst);
                    self.recent.extend_from_slice(piece);
                    shared.push_audio(&std::mem::take(&mut self.recent))
                }
                EventKind::Stopped { voiced_ms } => {
                    shared.interrupting.store(false, SeqCst);
                    if !shared.push_audio(piece) {
                        return shared.refuse(QUEUE_FULL);
                    }
                    if !shared.send(&shared.session.vad_speech_stopped(&self.item, ms)) {
                        return false;
                    }
                    // Too little speech, such as a click or a breath, is noise.
                    let end = if voiced_ms < MINIMUM_SPEECH_MS {
                        Event::Clear
                    } else {
                        Event::Commit { item: self.item.clone(), respond: settings.create_response }
                    };
                    shared.push(end, TURN_END_BYTES)
                }
            };
            if !queued {
                return shared.refuse(QUEUE_FULL);
            }
        }
        let rest = &pcm[done..];
        if speaking {
            return shared.push_audio(rest) || shared.refuse(QUEUE_FULL);
        }
        self.recent.extend_from_slice(rest);
        let keep_ms = settings.prefix_padding_ms.saturating_add(CONFIRMING_MS).max(0);
        let keep = keep_ms.cast_unsigned() as usize * RATE as usize / 1000 * 2;
        let extra = self.recent.len().saturating_sub(keep);
        self.recent.drain(..extra);
        true
    }
}

fn reason(failure: Failure) -> String {
    match failure {
        Failure::Failed(reason) | Failure::Threw(reason) => reason,
        Failure::Raised => "internal error".into(),
    }
}

/// The model's conversation behind the caller's callbacks.
///
/// They and their context are valid during the session, which
/// `serve_conversation`'s caller guarantees; every range and
/// pointer passed to one outlives the call.
#[derive(Clone, Copy)]
struct Model<'a>(&'a GufoAudioConversation);

// SAFETY: the C contract has one thread at a time call the callbacks, which
// need not be the thread that serves the socket.
#[allow(unsafe_code)]
unsafe impl Send for Model<'_> {}

#[allow(unsafe_code)]
impl Model<'_> {
    /// Runs a callback whose sink takes nothing but the result.
    fn run<F>(
        self,
        callback: Option<F>,
        call: impl FnOnce(F, *mut c_void, *const GufoAudioSink) -> GufoAudioCall,
    ) -> Result<(), Failure> {
        let callback = callback.ok_or(Failure::Raised)?;
        callback::run(&mut |_| false, |sink| call(callback, self.0.context, sink)).map(drop)
    }

    fn log_info(self, line: &str) {
        if let Some(log_info) = self.0.log_info {
            // SAFETY: as the type says.
            unsafe { log_info(self.0.context, GufoServeBytes::new(line.as_bytes())) }
        }
    }

    fn open(self) -> Result<(), Failure> {
        // SAFETY: as the type says.
        self.run(self.0.open, |open, context, sink| unsafe { open(context, RATE, sink) })
    }

    fn audio_open(self) -> bool {
        // SAFETY: as the type says.
        self.0.audio_open.is_some_and(|audio_open| unsafe { audio_open(self.0.context) })
    }

    fn voices(self) -> Result<Vec<String>, Failure> {
        let list = self.0.voices.ok_or(Failure::Raised)?;
        let mut voices = Vec::new();
        let mut add = |voice: &[u8]| {
            voices.push(String::from_utf8_lossy(voice).into_owned());
            true
        };
        // SAFETY: as the type says.
        callback::run(&mut add, |sink| unsafe { list(self.0.context, sink) })?;
        Ok(voices)
    }
}

/// Runs `call` with the settings as C sees them.
fn with_settings<T>(
    settings: &Settings,
    call: impl FnOnce(*const GufoAudioConversationSettings) -> T,
) -> T {
    let bytes = |text: &str| GufoServeBytes::new(text.as_bytes());
    let tools: Vec<_> = settings.tools.iter().map(|tool| bytes(tool)).collect();
    let settings = GufoAudioConversationSettings {
        instructions: bytes(&settings.instructions),
        tools: tools.as_ptr(),
        tool_count: tools.len(),
        audio_output: settings.audio_output,
        reasoning: settings.reasoning,
        max_output_tokens: settings.max_output_tokens,
        voice: bytes(&settings.voice),
        response_instructions: bytes(&settings.response_instructions),
        call_tools: settings.call_tools,
        out_of_band: settings.out_of_band,
    };
    call(&raw const settings)
}

/// The thread that owns the conversation.
struct Worker<'a> {
    shared: &'a Shared<'a>,
    model: Model<'a>,
    service: &'a Transcription,
    /// PCM16 of the open user turn and of the one committed last, for its
    /// transcript. The first must match what the conversation holds.
    turn: Vec<u8>,
    committed: Vec<u8>,
}

impl Worker<'_> {
    fn run(mut self) {
        let Shared { session, .. } = self.shared;
        while let Some(event) = self.shared.next() {
            let handled = match event {
                Event::Client(raw) => {
                    session.handle_client_event(&raw, self.model.audio_open(), &mut self)
                }
                Event::Audio(pcm) => session
                    .handle_vad_audio(&pcm, self.model.audio_open(), &mut self)
                    .map(|()| false),
                Event::Clear => session.handle_vad_clear(&mut self).map(|()| false),
                Event::Commit { item, respond } => {
                    let interrupted = self.shared.interrupting.load(SeqCst);
                    session.handle_vad_commit(&item, respond, interrupted, &mut self)
                }
            };
            match handled {
                Ok(true) if !self.respond() => return,
                Ok(_) => {}
                Err(session::Closed) => return,
            }
        }
    }

    /// Lets the model answer; false when the session ended.
    fn respond(&mut self) -> bool {
        let (shared, model) = (self.shared, self.model);
        if shared.stopping.load(SeqCst) {
            return false;
        }
        // Set before the reply is announced: the client may cancel it then.
        shared.cancel.store(false, SeqCst);
        shared.responding.store(true, SeqCst);
        let started = shared.session.response_start(&mut |json| shared.send(json));
        let Ok((settings, response)) = started else {
            shared.responding.store(false, SeqCst);
            return false;
        };
        let replying = Replying {
            shared,
            sent: AtomicBool::new(true),
            refused: AtomicBool::new(false),
            calls: Mutex::default(),
        };
        let events = GufoAudioReplyEvents {
            call: (&raw const replying).cast_mut().cast(),
            on_reasoning,
            on_text,
            on_audio,
            cancelled,
            on_tool_call,
        };
        let mut reply = GufoAudioReply {
            first_text_ms: -1.0,
            first_audio_ms: -1.0,
            ..GufoAudioReply::default()
        };
        let result = with_settings(&settings, |settings| {
            // SAFETY: as `Model` says; the events and the reply outlive the call.
            #[allow(unsafe_code)]
            model.run(model.0.respond, |respond, context, sink| unsafe {
                respond(context, settings, &raw const events, &raw mut reply, sink)
            })
        });
        shared.responding.store(false, SeqCst);
        shared.cancel.store(false, SeqCst);
        if !replying.sent.load(SeqCst) || shared.socket.is_closed() {
            return false;
        }
        // The model saw a client that takes no more audio.
        let result = if replying.refused.load(SeqCst) {
            reply.cancelled = false;
            Err(Failure::Threw("std::bad_alloc".into()))
        } else {
            result
        };
        let calls = std::mem::take(&mut *lock(&replying.calls));
        let status = if result.is_err() {
            "failed"
        } else if reply.cancelled {
            "cancelled"
        } else if reply.incomplete {
            "incomplete"
        } else {
            "completed"
        };
        model.log_info(&format!(
            "event=response_done response={response} status={status} audio_samples={} calls={} \
             first_text_ms={:.6} first_audio_ms={:.6} total_ms={:.6}",
            reply.audio_samples,
            calls.len(),
            reply.first_text_ms,
            reply.first_audio_ms,
            reply.total_ms,
        ));
        let outcome = ResponseOutcome {
            ok: result.is_ok(),
            cancelled: reply.cancelled,
            incomplete: reply.incomplete,
            input_tokens: i64::try_from(reply.input_tokens).unwrap_or(i64::MAX),
            output_tokens: i64::try_from(reply.output_tokens).unwrap_or(i64::MAX),
            calls,
            failure: result.err().map(reason).unwrap_or_default(),
        };
        shared.session.response_finish(&outcome, &mut |json| shared.send(json)).is_ok()
    }
}

#[allow(unsafe_code)]
impl Host for Worker<'_> {
    fn send_event(&mut self, json: &str) -> bool {
        self.shared.send(json)
    }

    fn configure(&mut self, settings: &Settings) -> Result<(), String> {
        let model = self.model;
        if !settings.voice.is_empty() {
            let voices = model.voices().map_err(reason)?;
            if !voices.contains(&settings.voice) {
                let known = if voices.is_empty() {
                    "not available: this model speaks its own voice".into()
                } else {
                    format!("not one of {}", voices.join(" "))
                };
                return Err(format!("audio.output.voice {} is {known}", settings.voice));
            }
        }
        with_settings(settings, |settings| {
            // SAFETY: as `Model` says.
            model.run(model.0.configure, |configure, context, sink| unsafe {
                configure(context, settings, sink)
            })
        })
        .map_err(reason)
    }

    fn on_vad_settings(&mut self, vad: Option<VadSettings>) {
        let mut detection = lock(&self.shared.detection);
        detection.settings = vad;
        detection.generation += 1;
    }

    fn append_audio(&mut self, pcm: &[u8], record: bool) -> Result<(), String> {
        let samples = pcm::decode(pcm);
        self.model
            // SAFETY: as `Model` says.
            .run(self.model.0.append_audio, |append, context, sink| unsafe {
                append(context, samples.as_ptr(), samples.len(), sink)
            })
            .map_err(reason)?;
        if record {
            self.turn.extend_from_slice(pcm);
        }
        Ok(())
    }

    fn commit_audio(&mut self) -> Result<bool, String> {
        let mut committed = false;
        // After a failure the turn stays open, with its audio.
        self.model
            // SAFETY: as `Model` says.
            .run(self.model.0.commit_audio, |commit, context, sink| unsafe {
                commit(context, &raw mut committed, sink)
            })
            .map_err(reason)?;
        let turn = std::mem::take(&mut self.turn);
        if committed {
            self.committed = turn;
        }
        Ok(committed)
    }

    fn clear_audio(&mut self) -> Result<(), String> {
        self.model
            // SAFETY: as `Model` says.
            .run(self.model.0.clear_audio, |clear, context, sink| unsafe { clear(context, sink) })
            .map_err(reason)?;
        self.turn.clear();
        Ok(())
    }

    fn truncate_reply(&mut self, samples: usize) -> Result<(), String> {
        self.model
            // SAFETY: as `Model` says.
            .run(self.model.0.truncate_reply, |truncate, context, sink| unsafe {
                truncate(context, samples, sink)
            })
            .map_err(reason)?;
        // The client stopped playing.
        self.shared.playing_until.store(self.shared.now(), SeqCst);
        Ok(())
    }

    fn add_user_text(&mut self, text: &str) -> Result<(), String> {
        let text = GufoServeBytes::new(text.as_bytes());
        self.model
            // SAFETY: as `Model` says.
            .run(self.model.0.add_user_text, |add, context, sink| unsafe {
                add(context, text, sink)
            })
            .map_err(reason)
    }

    fn add_tool_outputs(&mut self, outputs: &[String]) -> Result<(), String> {
        let outputs: Vec<_> =
            outputs.iter().map(|output| GufoServeBytes::new(output.as_bytes())).collect();
        self.model
            // SAFETY: as `Model` says.
            .run(self.model.0.add_tool_outputs, |add, context, sink| unsafe {
                add(context, outputs.as_ptr(), outputs.len(), sink)
            })
            .map_err(reason)
    }

    fn serves_model(&mut self, name: &str) -> bool {
        self.service.core.serves(name.as_bytes())
    }

    fn transcribe_turn(
        &mut self,
        transcription: &session::Transcription,
    ) -> Result<String, String> {
        let model = self.model;
        let pcm = std::mem::take(&mut self.committed);
        let samples = resample::resample(pcm::decode(&pcm), RATE, model.0.input_sample_rate);
        let clip = GufoAudioClip {
            samples: samples.as_ptr(),
            sample_count: samples.len(),
            language: GufoServeBytes::new(transcription.language.as_bytes()),
            prompt: GufoServeBytes::new(transcription.prompt.as_bytes()),
        };
        let transcribe = model.0.transcribe.ok_or("internal error")?;
        let call = (&raw const *self.shared).cast_mut().cast();
        // SAFETY: as `Model` says.
        let result = callback::run(&mut |_| false, |sink| unsafe {
            transcribe(
                model.0.context,
                &raw const clip,
                TRANSCRIPT_TOKENS,
                session_ended,
                call,
                sink,
            )
        });
        if let Err(Failure::Threw(reason)) = result {
            return Err(reason);
        }
        let outcome = if result.is_ok() { "completed" } else { "failed" };
        model.log_info(&format!(
            "event=turn_transcribed audio_samples={} outcome={outcome}",
            samples.len()
        ));
        result.map_err(|failure| match reason(failure) {
            reason if reason.is_empty() => "transcription failed".into(),
            reason => reason,
        })
    }

    fn delete_user_turn(&mut self) -> Result<(), String> {
        self.model
            // SAFETY: as `Model` says.
            .run(self.model.0.delete_user_turn, |delete, context, sink| unsafe {
                delete(context, sink)
            })
            .map_err(reason)
    }

    fn supports_response_options(&mut self) -> bool {
        let model = self.model.0;
        // SAFETY: as `Model` says.
        model.supports_response_options.is_some_and(|supports| unsafe { supports(model.context) })
    }
}

/// One running reply.
struct Replying<'a> {
    shared: &'a Shared<'a>,
    /// Everything reached the socket so far.
    sent: AtomicBool,
    /// Memory for its audio was refused, which fails the reply.
    refused: AtomicBool,
    calls: Mutex<Vec<FunctionCall>>,
}

/// The audio of `samples` as the client gets it: silence of no length when one
/// is not finite. `None` after it noted refused memory.
fn encoded(samples: &[f32], refused: &AtomicBool) -> Option<Vec<u8>> {
    match pcm::encode(samples) {
        Ok(pcm) => Some(pcm),
        Err(pcm::Refused::Invalid) => Some(Vec::new()),
        Err(pcm::Refused::NoMemory) => {
            refused.store(true, SeqCst);
            None
        }
    }
}

impl Replying<'_> {
    fn sent(&self, result: Result<(), session::Closed>) -> bool {
        self.sent.store(result.is_ok(), SeqCst);
        result.is_ok()
    }

    fn cancelled(&self) -> bool {
        let shared = self.shared;
        shared.stopping.load(SeqCst)
            || shared.cancel.load(SeqCst)
            || !self.sent.load(SeqCst)
            || shared.interrupting.load(SeqCst)
    }
}

#[allow(unsafe_code)]
unsafe extern "C" fn on_reasoning(call: *mut c_void, text: GufoServeBytes) -> bool {
    guard_or(false, || {
        // SAFETY: `call` is the `Replying` of the running reply, and the caller
        // lends the text.
        let (replying, text) = unsafe { (call.cast::<Replying>().as_ref()?, text.str_lossy()?) };
        let shared = replying.shared;
        Some(replying.sent(shared.session.response_reasoning(&text, &mut |json| shared.send(json))))
    })
}

#[allow(unsafe_code)]
unsafe extern "C" fn on_text(call: *mut c_void, text: GufoServeBytes) -> bool {
    guard_or(false, || {
        // SAFETY: as in `on_reasoning`.
        let (replying, text) = unsafe { (call.cast::<Replying>().as_ref()?, text.str_lossy()?) };
        let shared = replying.shared;
        Some(replying.sent(shared.session.response_text(&text, &mut |json| shared.send(json))))
    })
}

#[allow(unsafe_code)]
unsafe extern "C" fn on_audio(call: *mut c_void, samples: *const f32, sample_count: usize) -> bool {
    guard_or(false, || {
        // SAFETY: as in `on_reasoning`, for the samples.
        let (replying, samples) =
            unsafe { (call.cast::<Replying>().as_ref()?, input(samples, sample_count)?) };
        let shared = replying.shared;
        shared.plays(samples.len());
        let pcm = encoded(samples, &replying.refused)?;
        Some(replying.sent(shared.session.response_audio(&pcm, &mut |json| shared.send(json))))
    })
}

#[allow(unsafe_code)]
unsafe extern "C" fn cancelled(call: *mut c_void) -> bool {
    // SAFETY: as in `on_reasoning`.
    guard_or(true, || Some(unsafe { call.cast::<Replying>().as_ref()? }.cancelled()))
}

#[allow(unsafe_code)]
unsafe extern "C" fn on_tool_call(
    call: *mut c_void,
    name: GufoServeBytes,
    arguments: GufoServeBytes,
) {
    guard_or((), || {
        // SAFETY: as in `on_reasoning`, for both ranges.
        let (replying, name, arguments) = unsafe {
            (call.cast::<Replying>().as_ref()?, name.str_lossy()?, arguments.str_lossy()?)
        };
        lock(&replying.calls)
            .push(FunctionCall { name: name.into_owned(), arguments: arguments.into_owned() });
        Some(())
    });
}

/// Whether a transcript is still wanted.
#[allow(unsafe_code)]
unsafe extern "C" fn session_ended(call: *mut c_void) -> bool {
    guard_or(true, || {
        // SAFETY: `call` is the session's `Shared`, which outlives the call.
        let shared = unsafe { call.cast::<Shared>().as_ref()? };
        Some(shared.stopping.load(SeqCst) || shared.socket.is_closed())
    })
}

/// Serves one spoken conversation until its socket closes, and ends the thread
/// it started; false after an internal failure.
///
/// # Safety
/// The callbacks of `conversation` and its context are valid during the call.
#[allow(unsafe_code)]
pub unsafe fn serve_conversation(
    service: &GufoAudioService,
    socket: &GufoWsSession,
    id: &str,
    conversation: &GufoAudioConversation,
) -> bool {
    guard_or(false, || {
        let service = service.transcription()?;
        let model = Model(conversation);
        match model.open() {
            Ok(()) => {}
            Err(Failure::Failed(reason) | Failure::Threw(reason)) => {
                let refusal = Session::session_unavailable(&reason);
                socket.send_text_and_close(refusal.as_bytes(), UNAVAILABLE);
                return Some(true);
            }
            Err(Failure::Raised) => return None,
        }
        let name = String::from_utf8_lossy(&service.core.names.primary).into_owned();
        let shared = Shared::new(socket, Session::new(id.to_owned(), name));
        let shared = &shared;
        std::thread::scope(|threads| {
            let _stop = Stop(shared);
            let worker = Worker { shared, model, service, turn: Vec::new(), committed: Vec::new() };
            let work = move || {
                let finished = guard(false, move || {
                    worker.run();
                    true
                });
                if !finished {
                    socket.close(INTERNAL_ERROR);
                }
            };
            callback::model_thread().spawn_scoped(threads, work).ok()?;
            if shared.send(&shared.session.session_created()) {
                let mut reader = Reader {
                    shared,
                    generation: 0,
                    detector: None,
                    recent: Vec::new(),
                    item: String::new(),
                };
                reader.run();
            }
            Some(true)
        })
    })
}

/// A browser client of the conversation socket, served at `/voice`.
pub const VOICE_PAGE: &[u8] = include_bytes!("voice.html");

#[cfg(test)]
mod tests {
    use super::*;
    use gufo_ffi::testing::refuse_nth;

    #[test]
    fn refused_memory_for_audio_is_no_silence() {
        let samples = [0.5; 1024];
        let refused = AtomicBool::new(false);
        assert_eq!(encoded(&samples, &refused).map(|pcm| pcm.len()), Some(2048));
        assert_eq!(encoded(&[f32::NAN], &refused), Some(Vec::new()));
        assert!(!refused.load(SeqCst));
        assert_eq!(refuse_nth(1, || encoded(&samples, &refused)), (None, true));
        assert!(refused.load(SeqCst));
    }
}
