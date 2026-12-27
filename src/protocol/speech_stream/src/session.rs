//! The `/v1/audio/speech/stream` protocol: configure once, stream text, and
//! receive each speech segment's audio as soon as it is synthesized.

use gufo_json::{Limits, Numbers, Object, Value, ValueError, dump, parse_value};

use crate::config::{self, Config, Service, member_str, set_member};
use crate::segments::Segmenter;

/// A host call into the speech service.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Call {
    Ok,
    /// The protocol's failure path, with the error to report.
    Failed(String),
    /// The service threw this message.
    Threw(String),
    /// The host ends the session and says why itself.
    Raised,
}

/// The audio of one request on its way to the client.
pub struct Audio {
    pub chunked: bool,
    streaming: bool,
    /// Chunks for a client that wants them as one message.
    buffered: Vec<u8>,
    sent: bool,
    delivered: Option<Box<dyn FnOnce(bool) + Send>>,
}

impl Audio {
    /// Tells `report` whether the client got all of the audio and the event that
    /// ends it, or false when this is dropped first.
    pub fn on_delivered(&mut self, report: impl FnOnce(bool) + Send + 'static) {
        self.delivered = Some(Box::new(report));
    }

    fn delivered(&mut self, whole: bool) {
        if let Some(report) = self.delivered.take() {
            report(whole);
        }
    }

    /// Takes the next piece; false stops the speech.
    pub fn take(
        &mut self,
        piece: &[u8],
        send: impl FnOnce(&[u8]) -> bool,
        cancelled: impl FnOnce() -> bool,
    ) -> bool {
        if !self.chunked {
            self.sent = send(piece);
            self.sent
        } else if self.streaming {
            send(piece)
        } else if cancelled() {
            false
        } else {
            self.buffered.extend_from_slice(piece);
            true
        }
    }
}

impl Drop for Audio {
    fn drop(&mut self) {
        self.delivered(false);
    }
}

/// The socket and the speech service. Methods take `&self` because audio
/// is sent while `synthesize` runs.
pub trait Host {
    fn send_text(&self, text: &str) -> bool;
    fn send_binary(&self, data: &[u8]) -> bool;
    fn cancelled(&self) -> bool;
    fn log_info(&self, line: &str);
    fn validate(&self, body: &str) -> Call;
    /// Speaks one request into `audio`, whose `chunked` the host sets before
    /// the first piece: chunks of a streamed response follow, or else the
    /// whole body once.
    fn synthesize(&self, body: &str, audio: &mut Audio) -> Call;
    fn dual_track_start(&self, body: &str) -> Call;
    fn dual_track_push(&self, text: &str) -> Call;
    fn dual_track_finish(&self) -> Call;
    /// The utterance that `dual_track_finish` ended was sent, or the client
    /// left before it was.
    fn dual_track_sent(&self, whole: bool);
}

/// Close codes `handle` returns: keep reading, end the session (on
/// `session.close` or a failed send), or close it as failed.
pub const KEEP_READING: u16 = 0;
pub const END: u16 = 1000;
pub const FAILED: u16 = 1011;

enum Stop {
    /// Report the error and keep reading.
    Error(String),
    Close(u16),
}

impl From<&str> for Stop {
    fn from(message: &str) -> Self {
        Stop::Error(message.into())
    }
}

#[derive(Default)]
pub struct Session {
    service: Service,
    config: Option<Config>,
    in_utterance: bool,
    dual_track_active: bool,
    dual_track_pending: String,
    segments: Segmenter,
    input_bytes: usize,
    utterance: usize,
    sentence: usize,
}

impl Session {
    pub fn new(service: Service) -> Self {
        Self { service, ..Self::default() }
    }

    /// Handles one client text message and returns the close code.
    pub fn handle(&mut self, host: &dyn Host, raw: &[u8]) -> u16 {
        match self.dispatch(host, raw) {
            Ok(()) => KEEP_READING,
            Err(Stop::Close(code)) => code,
            Err(Stop::Error(message)) if send_error(host, &message) => KEEP_READING,
            Err(Stop::Error(_)) => END,
        }
    }

    fn dispatch(&mut self, host: &dyn Host, raw: &[u8]) -> Result<(), Stop> {
        let message = match parse_value(raw, Limits::NONE) {
            Ok(Value::Object(message)) => message,
            Ok(_) => return Err("message must be an object".into()),
            Err(ValueError::Rejected(reason)) => {
                return Err(Stop::Error(format!("JSON parse error: {reason}")));
            }
            // As `gufo::json::parse` throws; `Limits::NONE` never gives
            // `TooLarge`, and `Internal` is a parser bug.
            Err(_) => return Err("std::bad_alloc".into()),
        };
        let kind = member_str(&message, "type");
        if let Some((name, _)) = message.members().iter().find(|(name, _)| {
            kind != "session.config" && name != "type" && !(kind == "input.text" && name == "text")
        }) {
            return Err(Stop::Error(format!("unsupported speech stream field: {name}")));
        }
        if kind == "session.close" {
            return Err(Stop::Close(END));
        }
        if kind == "session.config" {
            return self.configure(host, &message);
        }
        if kind != "input.text" && kind != "input.done" {
            return Err("unsupported speech stream event".into());
        }
        let (granularity, dual_track) = {
            let cfg = self.config.as_ref().ok_or("send session.config first")?;
            (cfg.granularity, cfg.dual_track)
        };
        if kind == "input.text" {
            let text =
                message.get("text").and_then(Value::as_str).ok_or("input.text requires text")?;
            if text.len() > (16 << 10) - self.input_bytes {
                return Err("utterance exceeds 16384 UTF-8 bytes".into());
            }
            self.input_bytes += text.len();
            self.in_utterance = true;
            if dual_track {
                self.push_dual_track(host, text)?;
                return Ok(());
            }
            self.segments.push(text.as_bytes());
        }
        let done = kind == "input.done";
        if dual_track {
            self.finish_dual_track(host)?;
        } else {
            for segment in self.segments.take(granularity, done) {
                self.synthesize(host, String::from_utf8_lossy(&segment).into_owned())?;
            }
        }
        if !done {
            return Ok(());
        }
        let event = format!(
            r#"{{"type":"session.done","utterance_index":{},"total_sentences":{}}}"#,
            self.utterance, self.sentence
        );
        self.utterance += 1;
        if !host.send_text(&event) {
            return Err(Stop::Close(END));
        }
        host.log_info(&format!(
            "event=utterance_complete segments={} input_bytes={}",
            self.sentence, self.input_bytes
        ));
        self.sentence = 0;
        self.input_bytes = 0;
        self.in_utterance = false;
        self.dual_track_active = false;
        self.dual_track_pending.clear();
        Ok(())
    }

    fn configure(&mut self, host: &dyn Host, message: &Object) -> Result<(), Stop> {
        if self.in_utterance {
            return Err("finish the utterance before reconfiguring".into());
        }
        let next = config::parse(message, &self.service)?;
        match host.validate(&dump_json(&Value::Object(next.body.clone()))) {
            Call::Ok => self.config = Some(next),
            Call::Failed(message) | Call::Threw(message) => return Err(Stop::Error(message)),
            Call::Raised => return Err(Stop::Close(END)),
        }
        Ok(())
    }

    /// Synthesizes one segment. A thrown call reports its error and drops the
    /// remaining segments; any other failure closes the session.
    fn synthesize(&mut self, host: &dyn Host, text: String) -> Result<(), Stop> {
        if text.bytes().all(|b| matches!(b, b' ' | b'\r' | b'\n' | b'\t')) {
            return Ok(());
        }
        if self.sentence >= 64 {
            return Err(fail(host, "utterance exceeds 64 speech segments"));
        }
        let config = self.config.as_ref().expect("configured before speaking");
        let mut body = config.body.clone();
        let format = json_string(member_str(&body, "response_format"));
        let sentence_text = json_string(&text);
        set_member(&mut body, "input", Value::String(text));
        let body = dump_json(&Value::Object(body));
        checked(host, host.validate(&body))?;
        let (utterance, sentence) = (self.utterance, self.sentence);
        let start = format!(
            r#"{{"type":"audio.start","utterance_index":{utterance},"sentence_index":{sentence},"sentence_text":{sentence_text},"format":{format},"sample_rate":{}}}"#,
            self.service.sample_rate
        );
        if !host.send_text(&start) {
            return Err(Stop::Close(FAILED));
        }
        let mut audio = Audio {
            chunked: false,
            streaming: config.streaming,
            buffered: Vec::new(),
            sent: true,
            delivered: None,
        };
        checked(host, host.synthesize(&body, &mut audio))?;
        self.sentence += 1;
        let done = format!(
            r#"{{"type":"audio.done","utterance_index":{utterance},"sentence_index":{sentence}}}"#
        );
        let whole = audio.sent
            && !(audio.chunked && !audio.streaming && !host.send_binary(&audio.buffered))
            && host.send_text(&done);
        audio.delivered(whole);
        if whole { Ok(()) } else { Err(Stop::Close(FAILED)) }
    }

    fn push_dual_track(&mut self, host: &dyn Host, text: &str) -> Result<(), Stop> {
        if !self.dual_track_active {
            self.dual_track_pending.push_str(text);
            if self.dual_track_pending.bytes().all(|b| matches!(b, b' ' | b'\r' | b'\n' | b'\t')) {
                return Ok(());
            }
            let config = self.config.as_ref().expect("configured before speaking");
            let format = json_string(member_str(&config.body, "response_format"));
            let body = dump_json(&Value::Object(config.body.clone()));
            let utterance = self.utterance;
            let start = format!(
                r#"{{"type":"audio.start","utterance_index":{utterance},"sentence_index":0,"sentence_text":"","format":{format},"sample_rate":{}}}"#,
                self.service.sample_rate
            );
            // Started first, so a refused start sends only the error; no
            // audio comes before the first text is pushed.
            checked(host, host.dual_track_start(&body))?;
            self.dual_track_active = true;
            if !host.send_text(&start) {
                return Err(Stop::Close(FAILED));
            }
            self.sentence = 1;
            let initial = std::mem::take(&mut self.dual_track_pending);
            return checked(host, host.dual_track_push(&initial));
        }
        if text.is_empty() {
            return Ok(());
        }
        checked(host, host.dual_track_push(text))
    }

    fn finish_dual_track(&mut self, host: &dyn Host) -> Result<(), Stop> {
        self.dual_track_pending.clear();
        if !self.dual_track_active {
            return Ok(());
        }
        self.dual_track_active = false;
        checked(host, host.dual_track_finish())?;
        let utterance = self.utterance;
        let done =
            format!(r#"{{"type":"audio.done","utterance_index":{utterance},"sentence_index":0}}"#);
        let sent = host.send_text(&done);
        host.dual_track_sent(sent);
        if sent { Ok(()) } else { Err(Stop::Close(FAILED)) }
    }
}

/// Reports `message` and closes the session as failed.
fn fail(host: &dyn Host, message: &str) -> Stop {
    let _ = send_error(host, message);
    Stop::Close(FAILED)
}

/// A thrown call reports its error and keeps the session; any other failure
/// ends it.
fn checked(host: &dyn Host, call: Call) -> Result<(), Stop> {
    match call {
        Call::Ok => Ok(()),
        Call::Failed(message) => Err(fail(host, &message)),
        Call::Threw(message) => Err(Stop::Error(message)),
        Call::Raised => Err(Stop::Close(END)),
    }
}

/// The event that reports `message` to the client.
pub fn error_event(message: &str) -> String {
    format!(r#"{{"type":"error","message":{}}}"#, json_string(message))
}

fn send_error(host: &dyn Host, message: &str) -> bool {
    host.send_text(&error_event(message))
}

/// `text` as a JSON string.
pub fn json_string(text: &str) -> String {
    dump_json(&Value::String(text.into()))
}

fn dump_json(value: &Value) -> String {
    dump(value, Numbers::Canonical).expect("JSON serialization out of memory")
}
