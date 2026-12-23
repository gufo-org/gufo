//! The `/v1/realtime?intent=transcription` protocol: committed turns are
//! transcribed after the commit (buffered) or while their audio arrives
//! (live), and server turn detection can commit them. The session owns all
//! protocol state and holds the host's live streams and detectors; the host
//! owns the socket and the ASR service.

mod config;
#[cfg(test)]
mod tests;
mod turns;

use gufo_json::{Limits, Object, Value, parse_value};

use crate::session::{
    Shared, VadSettings, check_members, format_json_error, member_str, num_i64,
    previous_item_value, push_member,
};

/// Text from the runner; returns false to stop it.
pub type OnText<'a> = &'a mut dyn FnMut(&[u8]) -> bool;
/// A runner call: the transcript, or the protocol's failure path.
pub type Call = Result<String, Failure>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Failure {
    Failed(String),
    /// The runner threw this message.
    Threw(String),
    /// The host ends the session and says why itself.
    Raised,
}

/// Where a detector found speech to start or to stop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Turn {
    pub start: bool,
    /// A stopped turn with too little voiced audio.
    pub noise: bool,
    /// The sample of the stream.
    pub sample: u64,
    /// `sample` in the pushed audio.
    pub offset: usize,
}

/// The socket, the ASR service and its live streams and detectors, which end
/// when dropped.
pub trait Host {
    type Live;
    type Detector;
    fn send_text(&self, text: &str) -> bool;
    fn cancelled(&self) -> bool;
    fn serves_model(&self, name: &str) -> bool;
    /// One info line, without the request id.
    fn log_info(&self, line: &str);
    /// Transcribes PCM16 at 24 kHz; cumulative text goes to `on_text`.
    /// Also returns the chunks and the samples transcribed at the model's
    /// input rate (16 kHz unless its provider declares another).
    fn transcribe(
        &self,
        pcm16: &[u8],
        language: &str,
        prompt: &str,
        on_text: OnText,
    ) -> (Call, usize, usize);
    /// Opens a live stream; `language` is the session's, possibly empty.
    fn live_open(&self, language: &str) -> Result<Self::Live, Failure>;
    fn live_push(&self, live: &mut Self::Live, samples: &[f32], on_text: OnText) -> Call;
    fn live_finish(&self, live: Self::Live, on_text: OnText) -> Call;
    fn detector(&self, threshold: f64, silence_duration_ms: i32) -> Self::Detector;
    /// The turns in `samples`, and whether speech continues after them.
    fn detect(&self, detector: &mut Self::Detector, samples: &[f32]) -> (Vec<Turn>, bool);
}

impl From<Failure> for Stop {
    /// A failure the protocol reports as its message.
    fn from(failure: Failure) -> Self {
        match failure {
            Failure::Failed(message) | Failure::Threw(message) => Self::Error(message),
            Failure::Raised => Self::Closed,
        }
    }
}

/// How handling a client event ends early.
pub(crate) enum Stop {
    /// Report an `error` event and keep reading.
    Error(String),
    /// A send failed or the socket was cancelled.
    Closed,
}

impl<T: Into<String>> From<T> for Stop {
    fn from(message: T) -> Self {
        Stop::Error(message.into())
    }
}

pub(crate) type Step = Result<(), Stop>;

const INITIAL_CONFIG: &str = r#"{"type":"transcription","audio":{"input":{"format":{"type":"audio/pcm","rate":24000},"transcription":{},"turn_detection":null,"noise_reduction":null}}}"#;
const USER_ITEM: &str = r#"{"type":"message","role":"user","status":"completed","content":[{"type":"input_audio","transcript":null}]}"#;
/// 100 ms of PCM16 at 24 kHz.
const MIN_COMMIT_BYTES: usize = 2400 * 2;

struct Vad<D> {
    detector: D,
    settings: VadSettings,
}

pub struct Session<H: Host> {
    host: H,
    shared: Shared,
    supports_live: bool,
    config: Value,
    /// Empty: the model detects the language.
    language: String,
    prompt: String,
    previous_item: String,
    /// Buffered PCM16 until the commit.
    audio: Vec<u8>,
    /// Live transcription of the next item and the bytes it consumed.
    live: Option<H::Live>,
    live_bytes: usize,
    /// Server turn detection; audio before speech waits in `ring` for the
    /// prefix padding.
    vad: Option<Vad<H::Detector>>,
    ring: Vec<u8>,
}

impl<H: Host> Session<H> {
    pub fn new(id: String, model: String, supports_live: bool, host: H) -> Self {
        let mut config = static_json(INITIAL_CONFIG);
        config::set_at(&mut config, &["audio", "input", "transcription"], "model", text(model));
        config::set_at(&mut config, &[], "id", text(format!("sess_{id}")));
        Self {
            host,
            shared: Shared::new(id),
            supports_live,
            config,
            language: String::new(),
            prompt: String::new(),
            previous_item: String::new(),
            audio: Vec::new(),
            live: None,
            live_bytes: 0,
            vad: None,
            ring: Vec::new(),
        }
    }

    /// Sends `session.created`; false when the socket closed.
    pub fn start(&mut self) -> bool {
        self.send_session("session.created").is_ok()
    }

    /// Handles one client message; false when the socket closed.
    pub fn handle(&mut self, raw: &[u8]) -> bool {
        let mut client_event = String::new();
        match self.dispatch(raw, &mut client_event) {
            Ok(()) => true,
            Err(Stop::Closed) => false,
            Err(Stop::Error(message)) => {
                let code = "invalid_audio_event";
                let event = self.shared.error_event(&message, &client_event, code);
                self.host.send_text(&event)
            }
        }
    }

    fn dispatch(&mut self, raw: &[u8], client_event: &mut String) -> Step {
        let message = parse_value(raw, Limits::NONE).map_err(format_json_error)?;
        let obj = message.as_object().ok_or("event must be an object")?;
        *client_event = member_str(obj, "event_id").to_string();
        let members = |allowed: &[&str]| check_members(obj, allowed, "transcription");
        match member_str(obj, "type") {
            "session.update" => {
                members(&["type", "event_id", "session"])?;
                self.update(obj.get("session"))
            }
            "input_audio_buffer.append" => {
                members(&["type", "event_id", "audio"])?;
                self.append(obj.get("audio"))
            }
            "input_audio_buffer.clear" => {
                members(&["type", "event_id"])?;
                self.clear_input();
                self.reset_vad(self.vad.as_ref().map(|vad| vad.settings));
                self.send(event("input_audio_buffer.cleared", []))
            }
            "input_audio_buffer.commit" => {
                members(&["type", "event_id"])?;
                if self.audio.len() + self.live_bytes < MIN_COMMIT_BYTES {
                    return Err("commit requires at least 100 ms of audio".into());
                }
                self.commit()
            }
            _ => Err("unsupported realtime transcription event".into()),
        }
    }

    /// Drops the buffered and live audio of the next item.
    fn clear_input(&mut self) {
        self.audio.clear();
        self.live_bytes = 0;
        self.live = None;
    }

    /// Replaces the detector (and its waiting audio) with one of `settings`.
    fn reset_vad(&mut self, settings: Option<VadSettings>) {
        self.ring.clear();
        self.vad = settings.map(|settings| Vad {
            detector: self.host.detector(settings.threshold, settings.silence_duration_ms),
            settings,
        });
    }

    /// Closes the next item and transcribes it.
    fn commit(&mut self) -> Step {
        let item = self.shared.next_item_id();
        let previous = previous_item_value(&self.previous_item);
        let committed = [("item_id", text(&item)), ("previous_item_id", previous.clone())];
        self.send(event("input_audio_buffer.committed", committed))?;
        let mut user = static_json(USER_ITEM);
        config::set_at(&mut user, &[], "id", text(&item));
        let created = [("previous_item_id", previous), ("item", user)];
        self.send(event("conversation.item.created", created))?;
        self.previous_item.clone_from(&item);
        let (host, shared) = (&self.host, &self.shared);
        let (result, detail) = if let Some(live) = self.live.take() {
            let samples = std::mem::take(&mut self.live_bytes) / 2;
            let mut sent = true;
            let result = host.live_finish(live, &mut |text| {
                sent = host.send_text(&delta(shared, &item, text));
                sent
            });
            match result {
                Err(Failure::Threw(what)) => return Err(what.into()),
                Err(Failure::Raised) => return Err(Stop::Closed),
                _ if !sent => return Err(Stop::Closed),
                Err(Failure::Failed(message)) => {
                    (Err(message), format!("live=true audio_samples={samples}"))
                }
                Ok(text) => (Ok(text), format!("live=true audio_samples={samples}")),
            }
        } else {
            let audio = std::mem::take(&mut self.audio);
            let mut published = Vec::new();
            let mut on_text = |text: &[u8]| {
                if !text.starts_with(&published) {
                    return false;
                }
                if text.len() == published.len() {
                    return !host.cancelled();
                }
                let piece = delta(shared, &item, &text[published.len()..]);
                published = text.to_vec();
                host.send_text(&piece)
            };
            let (language, prompt) = (&self.language, &self.prompt);
            match host.transcribe(&audio, language, prompt, &mut on_text) {
                (Err(Failure::Threw(what)), ..) => return Err(what.into()),
                (Err(Failure::Raised), ..) => return Err(Stop::Closed),
                (Err(Failure::Failed(message)), chunks, samples) => {
                    (Err(message), format!("chunks={chunks} audio_samples={samples}"))
                }
                (Ok(text), chunks, samples) => {
                    (Ok(text), format!("chunks={chunks} audio_samples={samples}"))
                }
            }
        };
        if host.cancelled() {
            return Err(Stop::Closed);
        }
        let place = [("item_id", text(&item)), ("content_index", num_i64(0))];
        let (done, outcome) = match result {
            Ok(transcript) => {
                let kind = "conversation.item.input_audio_transcription.completed";
                let mut done = event(kind, place);
                push_member(&mut done, "transcript", text(transcript));
                (done, "completed")
            }
            Err(message) => {
                let code = [("code", text("transcription_failed")), ("message", text(message))];
                let error = Value::Object(event("server_error", code));
                let mut done = event("conversation.item.input_audio_transcription.failed", place);
                push_member(&mut done, "error", error);
                (done, "failed")
            }
        };
        self.send(done)?;
        let line = format!("event=transcription_complete item={item} {detail} outcome={outcome}");
        self.host.log_info(&line);
        Ok(())
    }

    fn send(&self, event: Object) -> Step {
        let text = self.shared.format_event(event);
        if self.host.send_text(&text) { Ok(()) } else { Err(Stop::Closed) }
    }

    fn send_session(&self, kind: &str) -> Step {
        self.send(event(kind, [("session", self.config.clone())]))
    }
}

/// An object of `type: kind` and `members`, in order.
fn event<const N: usize>(kind: &str, members: [(&str, Value); N]) -> Object {
    let mut event = Object::new();
    push_member(&mut event, "type", text(kind));
    for (key, value) in members {
        push_member(&mut event, key, value);
    }
    event
}

fn text(text: impl Into<String>) -> Value {
    Value::String(text.into())
}

fn static_json(json: &str) -> Value {
    parse_value(json.as_bytes(), Limits::NONE).expect("static JSON is valid")
}

fn delta(shared: &Shared, item: &str, piece: &[u8]) -> String {
    let piece = text(String::from_utf8_lossy(piece));
    let members = [("item_id", text(item)), ("content_index", num_i64(0)), ("delta", piece)];
    shared.format_event(event("conversation.item.input_audio_transcription.delta", members))
}
