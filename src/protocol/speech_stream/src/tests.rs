use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use crate::config::Service;
use crate::session::{Audio, Call, END, FAILED, Host, KEEP_READING, Session};

/// What the fake speech service does with the next body.
enum Outcome {
    Chunks(Vec<&'static [u8]>),
    Whole(&'static [u8]),
    Fail(&'static str),
    Throw(&'static str),
}

#[derive(Default)]
struct Fake {
    out: RefCell<Vec<String>>,
    bodies: RefCell<Vec<String>>,
    dual_chunks: RefCell<Vec<String>>,
    dual_finished: Cell<usize>,
    /// What the next live start and finish return (default `Ok`).
    dual_start: RefCell<VecDeque<Call>>,
    dual_finish: RefCell<VecDeque<Call>>,
    logs: RefCell<Vec<String>>,
    validation: RefCell<VecDeque<Call>>,
    outcomes: RefCell<VecDeque<Outcome>>,
    /// Sends succeed while this is nonzero.
    sends_left: Cell<usize>,
    cancelled: Cell<bool>,
    delivered: Arc<Mutex<Vec<bool>>>,
    dual_sent: RefCell<Vec<bool>>,
}

impl Fake {
    fn new() -> Self {
        let fake = Self::default();
        fake.sends_left.set(usize::MAX);
        fake
    }

    fn send(&self, record: String) -> bool {
        if self.sends_left.get() == 0 {
            return false;
        }
        self.sends_left.set(self.sends_left.get() - 1);
        self.out.borrow_mut().push(record);
        true
    }

    fn take(&self) -> Vec<String> {
        std::mem::take(&mut self.out.borrow_mut())
    }
}

impl Host for Fake {
    fn send_text(&self, text: &str) -> bool {
        self.send(text.to_string())
    }
    fn send_binary(&self, data: &[u8]) -> bool {
        self.send(format!("<{}>", String::from_utf8_lossy(data)))
    }
    fn cancelled(&self) -> bool {
        self.cancelled.get()
    }
    fn log_info(&self, line: &str) {
        self.logs.borrow_mut().push(line.to_string());
    }
    fn validate(&self, body: &str) -> Call {
        self.bodies.borrow_mut().push(body.to_string());
        self.validation.borrow_mut().pop_front().unwrap_or(Call::Ok)
    }
    fn synthesize(&self, _: &str, audio: &mut Audio) -> Call {
        let delivered = Arc::clone(&self.delivered);
        audio.on_delivered(move |whole| delivered.lock().unwrap().push(whole));
        match self.outcomes.borrow_mut().pop_front().unwrap_or(Outcome::Chunks(vec![b"a", b"b"])) {
            Outcome::Chunks(chunks) => {
                audio.chunked = true;
                for chunk in chunks {
                    if !audio.take(chunk, |bytes| self.send_binary(bytes), || self.cancelled()) {
                        break;
                    }
                }
                Call::Ok
            }
            Outcome::Whole(body) => {
                audio.take(body, |bytes| self.send_binary(bytes), || self.cancelled());
                Call::Ok
            }
            Outcome::Fail(message) => Call::Failed(message.into()),
            Outcome::Throw(message) => Call::Threw(message.into()),
        }
    }
    fn dual_track_start(&self, body: &str) -> Call {
        self.bodies.borrow_mut().push(body.to_string());
        self.dual_start.borrow_mut().pop_front().unwrap_or(Call::Ok)
    }
    fn dual_track_push(&self, text: &str) -> Call {
        self.dual_chunks.borrow_mut().push(text.to_string());
        let _ = self.send_binary(b"pcm");
        Call::Ok
    }
    fn dual_track_finish(&self) -> Call {
        self.dual_finished.set(self.dual_finished.get() + 1);
        self.dual_finish.borrow_mut().pop_front().unwrap_or(Call::Ok)
    }
    fn dual_track_sent(&self, whole: bool) {
        self.dual_sent.borrow_mut().push(whole);
    }
}

fn session() -> Session {
    Session::new(Service {
        model_id: "tts".into(),
        sample_rate: 24000,
        task_base: true,
        task_voice_design: false,
        task_custom_voice: true,
        supports_text_streaming: true,
    })
}

fn error(message: &str) -> String {
    format!(r#"{{"type":"error","message":"{message}"}}"#)
}

const STREAM: &str = r#"{"type":"session.config","response_format":"pcm","stream_audio":true,"split_granularity":"sentence"}"#;

fn start(sentence: usize, text: &str, format: &str) -> String {
    format!(
        r#"{{"type":"audio.start","utterance_index":0,"sentence_index":{sentence},"sentence_text":"{text}","format":"{format}","sample_rate":24000}}"#
    )
}

fn done(sentence: usize) -> String {
    format!(r#"{{"type":"audio.done","utterance_index":0,"sentence_index":{sentence}}}"#)
}

#[test]
fn out_of_order_and_malformed_messages_report_errors() {
    let host = Fake::new();
    let mut s = session();
    for (message, expected) in [
        (r#"{"type":"input.text","text":"Hi."}"#, "send session.config first"),
        (r#"{"type":"input.done"}"#, "send session.config first"),
        ("[]", "message must be an object"),
        ("{", ""),
        (r#"{"type":"a","type":"b"}"#, "JSON parse error: duplicate object key"),
        (r#"{"type":5}"#, "unsupported speech stream event"),
        (r#"{"type":"input.done","text":"x"}"#, "unsupported speech stream field: text"),
        (r#"{"type":"session.close","reason":"x"}"#, "unsupported speech stream field: reason"),
        (r#"{"type":"input.text","text":"x","extra":1}"#, "unsupported speech stream field: extra"),
        (
            r#"{"type":"session.config","split_granularity":"word"}"#,
            "split_granularity must be none, sentence or clause",
        ),
        (r#"{"type":"session.config","word_timestamps":"no"}"#, "timestamps are not supported"),
        (r#"{"type":"session.config","stream_format":"sse"}"#, "use input.text and stream_audio"),
        (
            r#"{"type":"session.config","task_type":"VoiceDesign"}"#,
            "task_type does not match the loaded checkpoint",
        ),
        (
            r#"{"type":"session.config","stream_audio":true}"#,
            "stream_audio requires response_format pcm",
        ),
    ] {
        assert_eq!(s.handle(&host, message.as_bytes()), KEEP_READING, "{message}");
        let out = host.take();
        if expected.is_empty() {
            assert!(out[0].starts_with(r#"{"type":"error","message":"JSON parse error: "#));
        } else {
            assert_eq!(out, [error(expected)], "{message}");
        }
    }
    assert!(host.bodies.borrow().is_empty());
    assert_eq!(s.handle(&host, STREAM.as_bytes()), KEEP_READING);
    assert_eq!(s.handle(&host, br#"{"type":"input.text","text":"Open"}"#), KEEP_READING);
    assert_eq!(s.handle(&host, STREAM.as_bytes()), KEEP_READING, "config during an utterance");
    assert_eq!(host.take(), [error("finish the utterance before reconfiguring")]);
    assert_eq!(s.handle(&host, br#"{"type":"session.close"}"#), END);
}

#[test]
fn config_maps_fields_and_writes_canonical_numbers() {
    let host = Fake::new();
    let mut s = session();
    let config = r#"{"type":"session.config","task_type":"Base","ref_audio":"UklG","ref_text":"Ref.","x_vector_only_mode":true,"seed":7.0,"speed":1e0,"word_timestamps":false}"#;
    assert_eq!(s.handle(&host, config.as_bytes()), KEEP_READING);
    assert!(host.take().is_empty());
    assert_eq!(
        host.bodies.borrow()[0],
        r#"{"reference_audio":"UklG","reference_text":"Ref.","voice_clone_mode":"speaker_embedding_only","seed":7,"speed":1,"model":"tts","response_format":"wav","input":"validate"}"#
    );
    host.validation.borrow_mut().push_back(Call::Failed("bad voice".into()));
    host.validation.borrow_mut().push_back(Call::Threw("threw".into()));
    for expected in ["bad voice", "threw"] {
        assert_eq!(s.handle(&host, br#"{"type":"session.config","voice":"x"}"#), KEEP_READING);
        assert_eq!(host.take(), [error(expected)]);
    }
    // The earlier configuration stays: one WAV body sent whole.
    host.outcomes.borrow_mut().push_back(Outcome::Whole(b"wav"));
    assert_eq!(s.handle(&host, br#"{"type":"input.text","text":"Hi. There"}"#), KEEP_READING);
    assert_eq!(s.handle(&host, br#"{"type":"input.done"}"#), KEEP_READING);
    assert_eq!(
        host.take(),
        [
            start(0, "Hi. There", "wav"),
            "<wav>".into(),
            done(0),
            r#"{"type":"session.done","utterance_index":0,"total_sentences":1}"#.into(),
        ]
    );
    assert!(host.bodies.borrow()[3].ends_with(r#""input":"Hi. There"}"#));
    assert_eq!(*host.logs.borrow(), ["event=utterance_complete segments=1 input_bytes=9"]);
}

#[test]
fn streamed_and_buffered_audio() {
    let host = Fake::new();
    let mut s = session();
    s.handle(&host, STREAM.as_bytes());
    assert_eq!(s.handle(&host, br#"{"type":"input.text","text":"One. Two"}"#), KEEP_READING);
    assert_eq!(host.take(), [start(0, "One.", "pcm"), "<a>".into(), "<b>".into(), done(0)]);
    s.handle(&host, br#"{"type":"input.done"}"#);
    host.take();
    let buffered =
        r#"{"type":"session.config","response_format":"pcm","split_granularity":"sentence"}"#;
    s.handle(&host, buffered.as_bytes());
    host.outcomes.borrow_mut().push_back(Outcome::Chunks(vec![]));
    s.handle(&host, br#"{"type":"input.text","text":"Hi.  \n . Next. "}"#);
    let out = host.take();
    assert_eq!(out.len(), 9, "whitespace-only segments are skipped: {out:?}");
    assert_eq!(out[1], "<>", "an empty buffered stream still sends a frame");
    assert_eq!(out[4], "<ab>");
    // A cancelled socket stops buffering.
    host.cancelled.set(true);
    s.handle(&host, br#"{"type":"input.text","text":"Last. "}"#);
    assert_eq!(host.take()[1], "<>");
}

#[test]
fn failures_close_and_throws_continue() {
    for (outcome, expected) in [
        (
            Outcome::Fail("scripted failure"),
            vec![start(0, "Hi.", "pcm"), error("scripted failure")],
        ),
        (Outcome::Throw("scripted throw"), vec![start(0, "Hi.", "pcm"), error("scripted throw")]),
    ] {
        let host = Fake::new();
        let mut s = session();
        s.handle(&host, STREAM.as_bytes());
        let threw = matches!(outcome, Outcome::Throw(_));
        host.outcomes.borrow_mut().push_back(outcome);
        let close = s.handle(&host, br#"{"type":"input.text","text":"Hi. Dropped. "}"#);
        assert_eq!(close, if threw { KEEP_READING } else { FAILED });
        assert_eq!(host.take(), expected);
    }
    let host = Fake::new();
    let mut s = session();
    s.handle(&host, STREAM.as_bytes());
    host.validation.borrow_mut().push_back(Call::Failed("invalid".into()));
    assert_eq!(s.handle(&host, br#"{"type":"input.text","text":"Hi. "}"#), FAILED);
    assert_eq!(host.take(), [error("invalid")]);

    // 64 segments, then the limit.
    let host = Fake::new();
    let mut s = session();
    s.handle(&host, STREAM.as_bytes());
    let many = "A. ".repeat(65);
    let message = format!(r#"{{"type":"input.text","text":"{many}"}}"#);
    assert_eq!(s.handle(&host, message.as_bytes()), FAILED);
    let out = host.take();
    assert_eq!(out.len(), 64 * 4 + 1);
    assert_eq!(out[256], error("utterance exceeds 64 speech segments"));
}

#[test]
fn closed_sender_stops() {
    let host = Fake::new();
    let mut s = session();
    s.handle(&host, STREAM.as_bytes());
    host.sends_left.set(2);
    // audio.start and one chunk go out; the rest fails.
    assert_eq!(s.handle(&host, br#"{"type":"input.text","text":"Hi. "}"#), FAILED);
    assert_eq!(host.take().len(), 2);
    assert_eq!(s.handle(&host, br#"{"type":"bogus"}"#), END);
    let host = Fake::new();
    host.sends_left.set(0);
    assert_eq!(session().handle(&host, br#"{"type":"input.text","text":"x"}"#), END);
}

#[test]
fn utterance_byte_cap() {
    let host = Fake::new();
    let mut s = session();
    s.handle(&host, br#"{"type":"session.config","response_format":"pcm"}"#);
    let text = |n: usize, c: char| {
        format!(r#"{{"type":"input.text","text":"{}"}}"#, c.to_string().repeat(n))
    };
    s.handle(&host, text(16000, 'a').as_bytes());
    s.handle(&host, text(385, 'b').as_bytes());
    assert_eq!(host.take(), [error("utterance exceeds 16384 UTF-8 bytes")]);
    s.handle(&host, text(384, 'c').as_bytes());
    assert!(host.take().is_empty());
    s.handle(&host, br#"{"type":"input.done"}"#);
    assert_eq!(host.take().len(), 4);
    assert_eq!(*host.logs.borrow(), ["event=utterance_complete segments=1 input_bytes=16384"]);
}

#[test]
fn unsplit_streamed_audio_starts_at_the_first_word() {
    const UNSPLIT: &[u8] =
        br#"{"type":"session.config","response_format":"pcm","stream_audio":true}"#;
    let host = Fake::new();
    let mut s = session();
    assert_eq!(s.handle(&host, UNSPLIT), KEEP_READING);
    assert!(host.take().is_empty());
    // Whitespace alone does not start an utterance.
    assert_eq!(s.handle(&host, br#"{"type":"input.text","text":"   "}"#), KEEP_READING);
    assert!(host.take().is_empty());
    assert_eq!(s.handle(&host, br#"{"type":"input.text","text":"Hello "}"#), KEEP_READING);
    assert_eq!(host.take(), [start(0, "", "pcm"), "<pcm>".into()]);
    assert_eq!(s.handle(&host, br#"{"type":"input.text","text":"world!"}"#), KEEP_READING);
    assert_eq!(host.take(), ["<pcm>".to_string()]);
    assert_eq!(s.handle(&host, br#"{"type":"input.done"}"#), KEEP_READING);
    assert_eq!(
        host.take(),
        [done(0), r#"{"type":"session.done","utterance_index":0,"total_sentences":1}"#.into()]
    );
    assert_eq!(*host.dual_chunks.borrow(), ["   Hello ", "world!"]);
    assert_eq!(host.dual_finished.get(), 1);
    assert!(host.bodies.borrow()[0].contains(r#""response_format":"pcm""#));

    // Split, buffered or unsupported, the utterance is synthesized whole.
    for (supports, config) in [
        (true, STREAM.as_bytes()),
        (true, br#"{"type":"session.config","response_format":"pcm"}"#.as_slice()),
        (false, UNSPLIT),
    ] {
        let host = Fake::new();
        let mut s = Session::new(Service {
            model_id: "tts".into(),
            sample_rate: 24000,
            task_base: true,
            task_voice_design: false,
            task_custom_voice: true,
            supports_text_streaming: supports,
        });
        assert_eq!(s.handle(&host, config), KEEP_READING);
        assert_eq!(s.handle(&host, br#"{"type":"input.text","text":"Hello world"}"#), KEEP_READING);
        assert_eq!(s.handle(&host, br#"{"type":"input.done"}"#), KEEP_READING);
        assert!(host.dual_chunks.borrow().is_empty());
        assert_eq!(host.dual_finished.get(), 0);
    }
}

#[test]
fn failed_live_utterance_reports_only_the_error() {
    const UNSPLIT: &[u8] =
        br#"{"type":"session.config","response_format":"pcm","stream_audio":true}"#;
    // A refused start sends the error without audio.start.
    let host = Fake::new();
    host.dual_start.borrow_mut().push_back(Call::Failed("busy".into()));
    let mut s = session();
    assert_eq!(s.handle(&host, UNSPLIT), KEEP_READING);
    assert_eq!(s.handle(&host, br#"{"type":"input.text","text":"Hello "}"#), FAILED);
    assert_eq!(host.take(), [error("busy")]);
    assert!(host.dual_chunks.borrow().is_empty());

    // A failed finish sends the error instead of audio.done.
    let host = Fake::new();
    host.dual_finish.borrow_mut().push_back(Call::Failed("stalled".into()));
    let mut s = session();
    assert_eq!(s.handle(&host, UNSPLIT), KEEP_READING);
    assert_eq!(s.handle(&host, br#"{"type":"input.text","text":"Hello "}"#), KEEP_READING);
    assert_eq!(host.take(), [start(0, "", "pcm"), "<pcm>".into()]);
    assert_eq!(s.handle(&host, br#"{"type":"input.done"}"#), FAILED);
    assert_eq!(host.take(), [error("stalled")]);

    // Whitespace alone never starts a live utterance, so input.done ends it
    // with no audio events and no finish.
    let host = Fake::new();
    let mut s = session();
    assert_eq!(s.handle(&host, UNSPLIT), KEEP_READING);
    assert_eq!(s.handle(&host, br#"{"type":"input.text","text":" \n "}"#), KEEP_READING);
    assert_eq!(s.handle(&host, br#"{"type":"input.done"}"#), KEEP_READING);
    assert_eq!(
        host.take(),
        [r#"{"type":"session.done","utterance_index":0,"total_sentences":0}"#.to_string()]
    );
    assert_eq!(host.dual_finished.get(), 0);
}

#[test]
fn a_raised_call_ends_the_session_without_an_event() {
    let host = Fake::new();
    host.validation.borrow_mut().push_back(Call::Raised);
    assert_eq!(session().handle(&host, STREAM.as_bytes()), END);
    let mut s = session();
    assert_eq!(s.handle(&host, STREAM.as_bytes()), KEEP_READING);
    host.validation.borrow_mut().push_back(Call::Raised);
    assert_eq!(s.handle(&host, br#"{"type":"input.text","text":"One. Two."}"#), END);
    assert!(host.take().is_empty());
}

/// Sends before the end event: the start, two chunks.
const BEFORE_DONE: usize = 3;

#[test]
fn a_segment_is_delivered_once_its_end_event_is_sent() {
    for (sends_left, outcome) in [(usize::MAX, true), (BEFORE_DONE, false)] {
        let host = Fake::new();
        let mut s = session();
        s.handle(&host, STREAM.as_bytes());
        host.sends_left.set(sends_left);
        s.handle(&host, br#"{"type":"input.text","text":"Hi. "}"#);
        assert_eq!(*host.delivered.lock().unwrap(), [outcome], "{sends_left}");
    }
}

#[test]
fn a_segment_the_service_failed_is_not_delivered() {
    let host = Fake::new();
    let mut s = session();
    s.handle(&host, STREAM.as_bytes());
    host.outcomes.borrow_mut().push_back(Outcome::Fail("no"));
    s.handle(&host, br#"{"type":"input.text","text":"Hi. "}"#);
    assert_eq!(*host.delivered.lock().unwrap(), [false]);
}

#[test]
fn a_live_utterance_is_sent_once_its_end_event_is() {
    const LIVE: &[u8] = br#"{"type":"session.config","response_format":"pcm","stream_audio":true}"#;
    for (sends_left, outcome) in [(usize::MAX, true), (2, false)] {
        let host = Fake::new();
        let mut s = session();
        s.handle(&host, LIVE);
        host.sends_left.set(sends_left);
        s.handle(&host, br#"{"type":"input.text","text":"Hello "}"#);
        assert!(host.dual_sent.borrow().is_empty(), "sent before it ended");
        s.handle(&host, br#"{"type":"input.done"}"#);
        assert_eq!(*host.dual_sent.borrow(), [outcome], "{sends_left}");
    }
}
