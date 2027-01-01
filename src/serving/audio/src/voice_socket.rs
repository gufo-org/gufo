//! `/v1/realtime` with a model that hears and speaks: one spoken conversation
//! over a WebSocket. The thread that serves the socket reads its messages and
//! finds the turns, so that an interruption stops a reply at once. A second
//! thread works on everything else in order: it owns the model's
//! conversation and sends the replies.

use crate::clip::{Listener, Transcriber, Wanted, transcribe};
use crate::metrics::{self, SessionKind};
use crate::transcription::Transcription;
use crate::transcription_socket::socket_audio;
use crate::voice_activity::{EventKind, MINIMUM_SPEECH_MS, VoiceActivity};
use crate::{pcm, resample};
use gufo_audio_model::{self as callback, Failure, GufoAudioModelOut};
use gufo_audio_model::{
    GufoAsrModel, GufoAudioConversationSettings, GufoAudioItem, GufoAudioItemFeatures,
    GufoAudioItemPart, GufoAudioReply, GufoAudioReplyEvents, SimpleFn, set,
};
use gufo_ffi::{guard, guard_or, input, try_lossy};
use gufo_http_server::GufoWsSession;
use gufo_realtime_voice::session::{
    self, ClientDecision, FunctionCall, Host, ImageDetail, Item, ItemFeatures, Part,
    ResponseOutcome, Role, Session, Settings, VadSettings,
};
use gufo_serve_host::GufoServeBytes;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::ptr::NonNull;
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
    /// Duplex cancels race input inference. Service them on the same
    /// worker before the next append, keeping their own arrival order.
    interrupts: VecDeque<Vec<u8>>,
    bytes: usize,
    closing: bool,
}

impl Queue {
    fn push_interrupt(&mut self, raw: Vec<u8>) -> bool {
        if self.bytes + raw.len() > QUEUE_BYTES {
            return false;
        }
        self.bytes += raw.len();
        self.interrupts.push_back(raw);
        true
    }

    fn pop_interrupt(&mut self) -> Option<Vec<u8>> {
        let raw = self.interrupts.pop_front()?;
        self.bytes -= raw.len();
        Some(raw)
    }

    fn pop(&mut self) -> Option<Event> {
        if let Some(raw) = self.pop_interrupt() {
            return Some(Event::Client(raw));
        }
        let (event, bytes) = self.events.pop_front()?;
        self.bytes -= bytes;
        Some(event)
    }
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
    /// The reply a cancel can name while Respond runs.
    reply: Mutex<String>,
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
            reply: Mutex::default(),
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

    fn push_interrupt(&self, raw: Vec<u8>, response_id: Option<&str>) -> bool {
        let mut queue = lock(&self.queue);
        if !queue.push_interrupt(raw) {
            return false;
        }
        // Keep the immediate poll signal for providers already in Respond.
        // A cancel for another reply only waits for the worker's answer.
        if response_id.is_none_or(|id| *lock(&self.reply) == id) {
            self.cancel.store(true, SeqCst);
        }
        drop(queue);
        self.ready.notify_one();
        true
    }

    fn pending_interrupt(&self) -> Option<Vec<u8>> {
        let mut queue = lock(&self.queue);
        // The worker is handling these cancels itself. A rejected request
        // must not leave the poll signal set for the subsequent Respond.
        self.cancel.store(false, SeqCst);
        queue.pop_interrupt()
    }

    /// The next event, or `None` once the session ends.
    fn next(&self) -> Option<Event> {
        let mut queue = lock(&self.queue);
        loop {
            if queue.closing {
                return None;
            }
            if let Some(event) = queue.pop() {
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

    /// Only cancellation takes priority over earlier audio.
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
            ClientDecision::Interrupt { response_id } => {
                shared.push_interrupt(raw, response_id.as_deref()) || shared.refuse(QUEUE_FULL)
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

/// The conversation of one session, counted until it is gone.
struct Conversation<'a> {
    model: &'a GufoAsrModel,
    handle: NonNull<c_void>,
    log: &'a (dyn Fn(&str) + Sync),
    _session: metrics::Session,
}

impl<'a> Conversation<'a> {
    /// Fails with the model's reason, or with what it raised.
    #[allow(unsafe_code)]
    fn open(service: &'a Transcription, log: &'a (dyn Fn(&str) + Sync)) -> Result<Self, Failure> {
        let Some(model) = service.model().filter(|_| service.supports_voice()) else {
            let reason = "spoken conversations are not supported by this model";
            return Err(Failure::Failed(reason.into()));
        };
        let open = set(model.conversation_open)?;
        let mut handle = std::ptr::null_mut();
        // SAFETY: as `Model` says; `handle` outlives the call.
        let opened = callback::run(&mut |_| false, |out| unsafe {
            open(model.context, RATE, &raw mut handle, out)
        });
        // Taken first, so that a conversation never leaks.
        let handle = NonNull::new(handle).map(|handle| Self {
            model,
            handle,
            log,
            _session: service.open_session(SessionKind::Voice),
        });
        let reason = opened?;
        let conversation = handle.ok_or(Failure::Failed(reason))?;
        log("event=conversation_open");
        Ok(conversation)
    }

    /// Ends it, and says so.
    fn close(self) {
        let log = self.log;
        drop(self);
        log("event=conversation_closed");
    }
}

#[allow(unsafe_code)]
impl Drop for Conversation<'_> {
    fn drop(&mut self) {
        if let Some(free) = self.model.conversation_free {
            // SAFETY: `open` gave the handle to this value alone.
            unsafe { free(self.handle.as_ptr()) }
        }
    }
}

/// The conversation as the second thread uses it.
///
/// The owner of the model promised that its functions are valid from any
/// thread; every range and pointer passed to one outlives the call.
#[derive(Clone, Copy)]
struct Model<'a>(&'a Conversation<'a>);

// SAFETY: one thread at a time uses a conversation, which need not be the
// thread that opened it.
#[allow(unsafe_code)]
unsafe impl Send for Model<'_> {}

#[allow(unsafe_code)]
impl<'a> Model<'a> {
    fn table(self) -> &'a GufoAsrModel {
        self.0.model
    }

    fn handle(self) -> *mut c_void {
        self.0.handle.as_ptr()
    }

    /// Runs a function that gives nothing but its end.
    fn run<F>(
        self,
        function: Option<F>,
        call: impl FnOnce(F, *mut c_void, *const GufoAudioModelOut) -> bool,
    ) -> Result<(), Failure> {
        let function = set(function)?;
        callback::run(&mut |_| false, |out| call(function, self.handle(), out)).map(drop)
    }

    fn log_info(self, line: &str) {
        (self.0.log)(line);
    }

    fn audio_open(self) -> bool {
        // SAFETY: as the type says.
        self.table().audio_open.is_some_and(|audio_open| unsafe { audio_open(self.handle()) })
    }

    /// What a function that lists names sends.
    fn strings(self, list: Option<SimpleFn>) -> Result<Vec<String>, Failure> {
        let list = set(list)?;
        let mut strings = Vec::new();
        let mut add = |string: &[u8]| {
            strings.push(String::from_utf8_lossy(string).into_owned());
            true
        };
        // SAFETY: as the type says.
        callback::run(&mut add, |out| unsafe { list(self.handle(), out) })?;
        Ok(strings)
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
            let handled = handled.and_then(|start| {
                session.report_consumed(&mut self)?;
                Ok(start)
            });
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
        // A duplex append may have spent most of this unit in inference.
        // Let the provider discard that output before Respond sends it.
        if shared.session.is_duplex() {
            lock(&shared.reply).clone_from(&response);
            while let Some(raw) = shared.pending_interrupt() {
                if shared.session.handle_client_event(&raw, false, self).is_err() {
                    shared.responding.store(false, SeqCst);
                    return false;
                }
                if !shared.session.has_response() {
                    shared.responding.store(false, SeqCst);
                    return true;
                }
            }
        }
        let replying = Replying {
            shared,
            sent: AtomicBool::new(true),
            refused: AtomicBool::new(false),
            invalid_id: AtomicBool::new(false),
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
            model.run(model.table().respond, |respond, conversation, out| unsafe {
                respond(conversation, settings, &raw const events, &raw mut reply, out)
            })
        });
        shared.responding.store(false, SeqCst);
        shared.cancel.store(false, SeqCst);
        if !replying.sent.load(SeqCst) || shared.socket.is_closed() {
            return false;
        }
        if shared.session.report_consumed(self).is_err() {
            return false;
        }
        // The model saw a client that takes no more audio.
        let result = if replying.refused.load(SeqCst) {
            reply.cancelled = false;
            Err(Failure::Threw("std::bad_alloc".into()))
        } else if replying.invalid_id.load(SeqCst) {
            Err(Failure::Failed("invalid tool call identifier".into()))
        } else {
            result
        };
        let calls = std::mem::take(&mut *lock(&replying.calls));
        let turn = match (shared.session.is_duplex(), reply.turn) {
            (true, callback::GUFO_AUDIO_TURN_CONTINUES) => session::Turn::Continues,
            (true, callback::GUFO_AUDIO_TURN_YIELDED) => {
                shared.playing_until.store(shared.now(), SeqCst);
                session::Turn::Yielded
            }
            _ => session::Turn::Ended,
        };
        let mut outcome = ResponseOutcome {
            turn,
            ok: result.is_ok(),
            cancelled: reply.cancelled,
            incomplete: reply.incomplete,
            input_tokens: i64::try_from(reply.input_tokens).unwrap_or(i64::MAX),
            output_tokens: i64::try_from(reply.output_tokens).unwrap_or(i64::MAX),
            calls,
            failure: result.err().map(reason).unwrap_or_default(),
        };
        // Apply cancels that reached this unit before its status goes out, also
        // when Respond already polled one: it is still queued and would
        // otherwise count against the next reply.
        if shared.session.is_duplex()
            && outcome.ok
            && !outcome.incomplete
            && turn != session::Turn::Yielded
        {
            while let Some(raw) = shared.pending_interrupt() {
                if shared.session.cancel_before_finish(&raw, self, &mut outcome).is_err() {
                    return false;
                }
            }
        }
        let status = if !outcome.ok {
            "failed"
        } else if outcome.cancelled
            || matches!(outcome.turn, session::Turn::Yielded | session::Turn::Interrupted)
        {
            "cancelled"
        } else if reply.incomplete {
            "incomplete"
        } else if turn == session::Turn::Continues {
            "in_progress"
        } else {
            "completed"
        };
        let event = if status == "in_progress" { "response_progress" } else { "response_done" };
        model.log_info(&format!(
            "event={event} response={response} status={status} audio_samples={} calls={} \
             first_text_ms={:.6} first_audio_ms={:.6} total_ms={:.6}",
            reply.audio_samples,
            outcome.calls.len(),
            reply.first_text_ms,
            reply.first_audio_ms,
            reply.total_ms,
        ));
        shared.session.response_finish(&outcome, &mut |json| shared.send(json)).is_ok()
    }
}

#[allow(unsafe_code)]
impl Host for Worker<'_> {
    fn send_event(&mut self, json: &str) -> bool {
        self.shared.send(json)
    }

    fn duplex_state(&self) -> session::DuplexState {
        let Some(check) = self.model.table().duplex_state else {
            return session::DuplexState::TurnBased;
        };
        // SAFETY: as `Model` says.
        match unsafe { check(self.model.handle()) } {
            callback::GUFO_AUDIO_LISTENING => session::DuplexState::Listening,
            callback::GUFO_AUDIO_REPLY_READY => session::DuplexState::ReplyReady,
            _ => session::DuplexState::TurnBased,
        }
    }

    fn duplex_unit_samples(&self) -> usize {
        let Some(size) = self.model.table().duplex_unit_samples else { return 0 };
        // SAFETY: as `Model` says.
        unsafe { size(self.model.handle()) }
    }

    fn interrupt(&mut self) -> Result<(), String> {
        self.model
            // SAFETY: as `Model` says.
            .run(self.model.table().interrupt, |interrupt, conversation, out| unsafe {
                interrupt(conversation, out)
            })
            .map_err(reason)?;
        self.shared.playing_until.store(self.shared.now(), SeqCst);
        Ok(())
    }

    fn item_features(&self) -> ItemFeatures {
        let Some(read) = self.model.table().item_features else {
            return ItemFeatures::default();
        };
        let mut features = GufoAudioItemFeatures::default();
        // SAFETY: as `Model` says; `features` outlives the call.
        unsafe { read(self.model.handle(), &raw mut features) };
        ItemFeatures {
            images: features.images,
            system_messages: features.system_messages,
            consumed: features.consumed,
        }
    }

    fn add_item(&mut self, item: &Item) -> Result<(), String> {
        let part = |part: &Part| match part {
            Part::Text(text) => GufoAudioItemPart {
                text: GufoServeBytes::new(text.as_bytes()),
                image: GufoServeBytes::EMPTY,
                detail: callback::GUFO_AUDIO_IMAGE_AUTO,
            },
            Part::Image { file, detail } => GufoAudioItemPart {
                text: GufoServeBytes::EMPTY,
                image: GufoServeBytes::new(file),
                detail: match detail {
                    ImageDetail::Auto => callback::GUFO_AUDIO_IMAGE_AUTO,
                    ImageDetail::Low => callback::GUFO_AUDIO_IMAGE_LOW,
                    ImageDetail::High => callback::GUFO_AUDIO_IMAGE_HIGH,
                },
            },
        };
        let parts: Vec<_> = item.parts.iter().map(part).collect();
        let item = GufoAudioItem {
            id: GufoServeBytes::new(item.id.as_bytes()),
            role: match item.role {
                Role::User => callback::GUFO_AUDIO_ITEM_USER,
                Role::System => callback::GUFO_AUDIO_ITEM_SYSTEM,
                Role::Tool => callback::GUFO_AUDIO_ITEM_TOOL,
            },
            call_id: GufoServeBytes::new(item.call_id.as_bytes()),
            parts: parts.as_ptr(),
            part_count: parts.len(),
        };
        self.model
            // SAFETY: as `Model` says; the item and its parts outlive the call.
            .run(self.model.table().add_item, |add, conversation, out| unsafe {
                add(conversation, &raw const item, out)
            })
            .map_err(reason)
    }

    fn take_consumed_items(&mut self) -> Result<Vec<String>, String> {
        self.model.strings(self.model.table().take_consumed_items).map_err(reason)
    }

    fn configure(&mut self, settings: &Settings) -> Result<(), String> {
        let model = self.model;
        if !settings.voice.is_empty() {
            let voices = model.strings(model.table().voices).map_err(reason)?;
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
            model.run(model.table().configure, |configure, conversation, out| unsafe {
                configure(conversation, settings, out)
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
            .run(self.model.table().append_audio, |append, conversation, out| unsafe {
                append(conversation, samples.as_ptr(), samples.len(), out)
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
            .run(self.model.table().commit_audio, |commit, conversation, out| unsafe {
                commit(conversation, &raw mut committed, out)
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
            .run(self.model.table().clear_audio, |clear, conversation, out| unsafe {
                clear(conversation, out)
            })
            .map_err(reason)?;
        self.turn.clear();
        Ok(())
    }

    fn truncate_reply(&mut self, samples: usize) -> Result<(), String> {
        self.model
            // SAFETY: as `Model` says.
            .run(self.model.table().truncate_reply, |truncate, conversation, out| unsafe {
                truncate(conversation, samples, out)
            })
            .map_err(reason)?;
        // The client stopped playing.
        self.shared.playing_until.store(self.shared.now(), SeqCst);
        Ok(())
    }

    fn add_tool_outputs(&mut self, outputs: &[String]) -> Result<(), String> {
        let outputs: Vec<_> =
            outputs.iter().map(|output| GufoServeBytes::new(output.as_bytes())).collect();
        self.model
            // SAFETY: as `Model` says.
            .run(self.model.table().add_tool_outputs, |add, conversation, out| unsafe {
                add(conversation, outputs.as_ptr(), outputs.len(), out)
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
        let rate = self.service.limits().input_sample_rate;
        let samples = resample::resample(pcm::decode(&pcm), RATE, rate);
        let count = samples.len();
        let result = socket_audio(samples, rate).and_then(|audio| {
            let wanted = Wanted {
                prompt: transcription.prompt.as_bytes(),
                language: transcription.language.as_bytes(),
                maximum_new_tokens: TRANSCRIPT_TOKENS,
            };
            let (ended, heard) = transcribe(self.service, &audio, wanted, self.shared);
            ended?;
            let text = heard.as_ref().map_or(&[][..], |heard| heard.transcript().text);
            try_lossy(text).map_err(|_| Failure::no_memory())
        });
        if let Err(failure @ (Failure::Threw(_) | Failure::Raised)) = result {
            return Err(reason(failure));
        }
        let outcome = if result.is_ok() { "completed" } else { "failed" };
        model
            .log_info(&format!("event=turn_transcribed audio_samples={} outcome={outcome}", count));
        result.map_err(|failure| match reason(failure) {
            reason if reason.is_empty() => "transcription failed".into(),
            reason => reason,
        })
    }

    fn delete_user_turn(&mut self) -> Result<(), String> {
        self.model
            // SAFETY: as `Model` says.
            .run(self.model.table().delete_user_turn, |delete, conversation, out| unsafe {
                delete(conversation, out)
            })
            .map_err(reason)
    }

    fn supports_response_options(&mut self) -> bool {
        let model = self.model;
        // SAFETY: as `Model` says.
        model
            .table()
            .supports_response_options
            .is_some_and(|supports| unsafe { supports(model.handle()) })
    }
}

/// One running reply.
struct Replying<'a> {
    shared: &'a Shared<'a>,
    /// Everything reached the socket so far.
    sent: AtomicBool,
    /// Memory for its audio was refused, which fails the reply.
    refused: AtomicBool,
    invalid_id: AtomicBool,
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
    call_id: GufoServeBytes,
) {
    guard_or((), || {
        // SAFETY: as in `on_reasoning`, for all three ranges.
        let (replying, name, arguments, call_id) = unsafe {
            (
                call.cast::<Replying>().as_ref()?,
                name.str_lossy()?,
                arguments.str_lossy()?,
                call_id.get()?,
            )
        };
        // A lossy conversion could make unrelated identifiers collide.
        let Ok(call_id) = std::str::from_utf8(call_id) else {
            replying.invalid_id.store(true, SeqCst);
            return Some(());
        };
        lock(&replying.calls).push(FunctionCall {
            name: name.into_owned(),
            arguments: arguments.into_owned(),
            call_id: call_id.into(),
        });
        Some(())
    });
}

/// The session waits for the transcript of a turn.
impl Listener for Shared<'_> {
    fn cancelled(&self) -> bool {
        self.stopping.load(SeqCst) || self.socket.is_closed()
    }
}

/// Serves one spoken conversation until its socket closes, and ends the thread
/// it started; false after an internal failure. Fails with what the model
/// raised while it opened the conversation.
pub fn serve_conversation(
    transcriber: Transcriber<'_>,
    socket: &GufoWsSession,
    id: &str,
    log: &(dyn Fn(&str) + Sync),
) -> Result<bool, Failure> {
    let service = transcriber.service;
    let conversation = match Conversation::open(service, log) {
        Ok(conversation) => conversation,
        Err(Failure::Failed(reason)) => {
            let refusal = Session::session_unavailable(&reason);
            socket.send_text_and_close(refusal.as_bytes(), UNAVAILABLE);
            return Ok(true);
        }
        Err(raised) => return Err(raised),
    };
    let model = Model(&conversation);
    let served = guard_or(false, || {
        let name = String::from_utf8_lossy(&service.core.names.primary).into_owned();
        let shared = Shared::new(socket, Session::new(id.to_owned(), name));
        let shared = &shared;
        std::thread::scope(|threads| {
            let _stop = Stop(shared);
            let worker = Worker { shared, model, service, turn: Vec::new(), committed: Vec::new() };
            shared.session.configure_duplex(&worker);
            shared.session.configure_items(&worker);
            let work = move || {
                let finished = guard(false, move || {
                    worker.run();
                    true
                });
                if !finished {
                    socket.close(INTERNAL_ERROR);
                }
            };
            crate::model_thread().spawn_scoped(threads, work).ok()?;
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
    });
    conversation.close();
    Ok(served)
}

/// A browser client of the conversation socket, served at `/voice`.
pub const VOICE_PAGE: &[u8] = include_bytes!("voice.html");

#[cfg(test)]
mod tests {
    use super::*;
    use gufo_ffi::testing::refuse_nth;

    #[test]
    fn duplex_cancels_precede_queued_audio_and_share_its_byte_limit() {
        let mut queue = Queue::default();
        queue.events.push_back((Event::Audio(vec![3]), QUEUE_BYTES - 2));
        queue.bytes = QUEUE_BYTES - 2;
        assert!(queue.push_interrupt(vec![1]));
        assert!(queue.push_interrupt(vec![2]));
        assert!(!queue.push_interrupt(vec![4]));
        assert_eq!(queue.pop_interrupt(), Some(vec![1]));
        assert!(matches!(queue.pop(), Some(Event::Client(raw)) if raw == [2]));
        assert!(matches!(queue.pop(), Some(Event::Audio(pcm)) if pcm == [3]));
        assert_eq!(queue.bytes, 0);
    }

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
