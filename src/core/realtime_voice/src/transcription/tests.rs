use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::ptr::NonNull;
use std::rc::Rc;

use super::{Call, Failure, Handle, Host, OnText, Session, VadEvent};

/// What the fake host did and what it does next.
#[derive(Default)]
struct Log {
    out: RefCell<Vec<String>>,
    logs: RefCell<Vec<String>>,
    /// (handle, what): "live", "vad 0.5 500", "free live", "free vad".
    calls: RefCell<Vec<(usize, String)>>,
    handles: Cell<usize>,
    /// Sends succeed while this is nonzero.
    sends_left: Cell<usize>,
    cancelled: Cell<usize>,
    /// The cumulative texts each transcribe call reports.
    texts: RefCell<Vec<&'static str>>,
    transcribed: RefCell<Vec<(usize, String, String)>>,
    outcomes: RefCell<VecDeque<Call>>,
    opens: RefCell<VecDeque<Result<(), String>>>,
    vad_opens: RefCell<VecDeque<Result<(), String>>>,
    pushes: RefCell<VecDeque<Call>>,
    pushed: RefCell<Vec<usize>>,
    finishes: RefCell<VecDeque<Call>>,
    turns: RefCell<VecDeque<(Vec<VadEvent>, bool)>>,
}

struct Fake(Rc<Log>);

impl Fake {
    fn handle(&self, what: String) -> Handle {
        let n = self.0.handles.get() + 1;
        self.0.handles.set(n);
        self.0.calls.borrow_mut().push((n, what));
        NonNull::new(std::ptr::without_provenance_mut(n)).expect("nonzero")
    }

    fn free(&self, handle: Handle, what: &str) {
        let n = handle.as_ptr() as usize;
        self.0.calls.borrow_mut().push((n, what.to_string()));
    }
}

impl Host for Fake {
    fn send_text(&self, text: &str) -> bool {
        let left = self.0.sends_left.get();
        if left == 0 {
            return false;
        }
        self.0.sends_left.set(left - 1);
        self.0.out.borrow_mut().push(text.to_string());
        true
    }
    fn cancelled(&self) -> bool {
        // Counts down to the call that reports the cancellation.
        let left = self.0.cancelled.get();
        self.0.cancelled.set(left.saturating_sub(1));
        left == 1
    }
    fn serves_model(&self, name: &str) -> bool {
        name == "asr"
    }
    fn log_info(&self, line: &str) {
        self.0.logs.borrow_mut().push(line.to_string());
    }
    fn transcribe(
        &self,
        pcm16: &[u8],
        language: &str,
        prompt: &str,
        on_text: OnText,
    ) -> (Call, usize, usize) {
        let entry = (pcm16.len(), language.to_string(), prompt.to_string());
        self.0.transcribed.borrow_mut().push(entry);
        let texts = self.0.texts.borrow().clone();
        for text in texts {
            if !on_text(text.as_bytes()) {
                break;
            }
        }
        let outcome = self.0.outcomes.borrow_mut().pop_front();
        (
            outcome.unwrap_or(Ok("Hello world.".into())),
            1,
            pcm16.len() / 3,
        )
    }
    fn live_open(&self) -> Result<Handle, String> {
        let open = self.0.opens.borrow_mut().pop_front().unwrap_or(Ok(()));
        open.map(|()| self.handle("live".into()))
    }
    fn live_push(&self, _: Handle, samples: &[f32], on_text: OnText) -> Call {
        self.0.pushed.borrow_mut().push(samples.len());
        on_text(b"Hi");
        self.0
            .pushes
            .borrow_mut()
            .pop_front()
            .unwrap_or(Ok(String::new()))
    }
    fn live_finish(&self, _: Handle, on_text: OnText) -> Call {
        on_text(b"!");
        self.0
            .finishes
            .borrow_mut()
            .pop_front()
            .unwrap_or(Ok("Hi!".into()))
    }
    fn live_free(&self, live: Handle) {
        self.free(live, "free live");
    }
    fn vad_open(&self, threshold: f64, silence_duration_ms: i32) -> Result<Handle, String> {
        let open = self.0.vad_opens.borrow_mut().pop_front().unwrap_or(Ok(()));
        open.map(|()| self.handle(format!("vad {threshold} {silence_duration_ms}")))
    }
    fn vad_push(&self, _: Handle, _: &[f32], events: &mut Vec<VadEvent>) -> bool {
        let (turn, speaking) = self.0.turns.borrow_mut().pop_front().unwrap_or_default();
        events.extend(turn);
        speaking
    }
    fn vad_free(&self, vad: Handle) {
        self.free(vad, "free vad");
    }
}

fn session(live: bool) -> (Session<Fake>, Rc<Log>) {
    let log = Rc::new(Log::default());
    log.sends_left.set(usize::MAX);
    *log.texts.borrow_mut() = vec!["Hello", "Hello", "Hello world."];
    let mut session = Session::new("r".into(), "asr".into(), live, Fake(log.clone()));
    assert!(session.start());
    (session, log)
}

fn take(log: &Log) -> Vec<String> {
    std::mem::take(&mut log.out.borrow_mut())
}

fn append(bytes: usize) -> String {
    let pcm = vec![0u8; bytes];
    let mut text = vec![0u8; gufo_base64::encoded_len(bytes).expect("small")];
    gufo_base64::encode(&pcm, &mut text);
    let text = String::from_utf8(text).expect("base64");
    format!(r#"{{"type":"input_audio_buffer.append","audio":"{text}"}}"#)
}

const COMMIT: &str = r#"{"type":"input_audio_buffer.commit"}"#;
const CLEAR: &str = r#"{"type":"input_audio_buffer.clear"}"#;

fn error(message: &str, n: usize) -> String {
    format!(
        r#"{{"type":"error","error":{{"type":"invalid_request_error","code":"invalid_audio_event","message":"{message}"}},"event_id":"event_r_{n}"}}"#
    )
}

#[test]
fn buffered_commits_chain_items_and_send_deltas() {
    let (mut s, log) = session(false);
    assert_eq!(
        take(&log),
        [
            r#"{"type":"session.created","session":{"type":"transcription","audio":{"input":{"format":{"type":"audio/pcm","rate":24000},"transcription":{"model":"asr"},"turn_detection":null,"noise_reduction":null}},"id":"sess_r"},"event_id":"event_r_1"}"#
        ]
    );
    assert!(s.handle(append(4800).as_bytes()) && s.handle(COMMIT.as_bytes()));
    let delta = |text: &str, n| {
        format!(
            r#"{{"type":"conversation.item.input_audio_transcription.delta","item_id":"item_r_1","content_index":0,"delta":"{text}","event_id":"event_r_{n}"}}"#
        )
    };
    assert_eq!(
        take(&log),
        [
            r#"{"type":"input_audio_buffer.committed","item_id":"item_r_1","previous_item_id":null,"event_id":"event_r_2"}"#.to_string(),
            r#"{"type":"conversation.item.created","previous_item_id":null,"item":{"type":"message","role":"user","status":"completed","content":[{"type":"input_audio","transcript":null}],"id":"item_r_1"},"event_id":"event_r_3"}"#.into(),
            delta("Hello", 4),
            delta(" world.", 5),
            r#"{"type":"conversation.item.input_audio_transcription.completed","item_id":"item_r_1","content_index":0,"transcript":"Hello world.","event_id":"event_r_6"}"#.into(),
        ]
    );
    assert_eq!(
        *log.logs.borrow(),
        [
            "event=transcription_complete item=item_r_1 chunks=1 audio_samples=1600 outcome=completed"
        ]
    );
    log.outcomes
        .borrow_mut()
        .push_back(Err(Failure::Failed("no".into())));
    log.texts.borrow_mut().clear();
    assert!(s.handle(append(4800).as_bytes()) && s.handle(COMMIT.as_bytes()));
    let out = take(&log);
    assert!(out[0].contains(r#""item_id":"item_r_2","previous_item_id":"item_r_1""#));
    assert_eq!(
        out[2],
        r#"{"type":"conversation.item.input_audio_transcription.failed","item_id":"item_r_2","content_index":0,"error":{"type":"server_error","code":"transcription_failed","message":"no"},"event_id":"event_r_9"}"#
    );
    assert!(
        log.logs.borrow()[1].ends_with("item=item_r_2 chunks=1 audio_samples=1600 outcome=failed")
    );
}

#[test]
fn rejected_events_report_errors() {
    let (mut s, log) = session(false);
    take(&log);
    let cases: [(&str, &str); 12] = [
        (COMMIT, "commit requires at least 100 ms of audio"),
        (r#"{"type":"x""#, "JSON parse error: unterminated object"),
        (
            r#"{"type":"x","type":"y"}"#,
            "JSON parse error: duplicate object key",
        ),
        ("[]", "event must be an object"),
        (r#"{"type":1}"#, "unsupported realtime transcription event"),
        (
            r#"{"type":"input_audio_buffer.clear","x":1}"#,
            "unsupported transcription field: x",
        ),
        (
            r#"{"type":"input_audio_buffer.append","audio":"AAAA"}"#,
            "invalid PCM16 audio or 120-second input buffer exceeded",
        ),
        (
            r#"{"type":"input_audio_buffer.append","audio":"A==="}"#,
            "invalid PCM16 audio or 120-second input buffer exceeded",
        ),
        (
            r#"{"type":"session.update"}"#,
            "session.update requires session",
        ),
        (
            r#"{"type":"session.update","session":[]}"#,
            "configuration must be an object",
        ),
        (
            r#"{"type":"session.update","session":{"include":["x"]}}"#,
            "transcription logprobs are not supported",
        ),
        (
            r#"{"type":"session.update","session":{"audio":{"input":{"turn_detection":{"type":"semantic_vad"}}}}}"#,
            "turn_detection.type must be server_vad (semantic_vad is not supported)",
        ),
    ];
    for (n, (raw, message)) in cases.iter().enumerate() {
        assert!(s.handle(raw.as_bytes()));
        assert_eq!(take(&log), [error(message, n + 2)], "{raw}");
    }
    // The client's event id is echoed only when it is a string.
    assert!(s.handle(br#"{"type":"x","event_id":"e1"}"#));
    assert!(
        take(&log)[0]
            .contains(r#""message":"unsupported realtime transcription event","event_id":"e1"}"#)
    );
    assert!(s.handle(br#"{"type":"x","event_id":5}"#));
    assert!(take(&log)[0].contains(r#"event"},"event_id""#));
    // 120 seconds fill the budget; one more byte pair is over it.
    for _ in 0..1200 {
        assert!(s.handle(append(4800).as_bytes()));
    }
    assert!(s.handle(append(2).as_bytes()));
    assert!(take(&log)[0].contains("120-second input buffer exceeded"));
}

#[test]
fn session_update_echoes_and_validates() {
    let (mut s, log) = session(false);
    take(&log);
    let update = r#"{"type":"session.update","session":{"type":"transcription","audio":{"input":{"format":{"type":"audio/pcm","rate":24000},"transcription":{"language":"de","prompt":"p","model":"asr"},"turn_detection":{"type":"server_vad","idle_timeout_ms":null}}}}}"#;
    assert!(s.handle(update.as_bytes()));
    assert_eq!(
        take(&log),
        [
            r#"{"type":"session.updated","session":{"type":"transcription","audio":{"input":{"format":{"type":"audio/pcm","rate":24000},"transcription":{"model":"asr","language":"de","prompt":"p"},"turn_detection":{"type":"server_vad","threshold":0.5,"prefix_padding_ms":300,"silence_duration_ms":500,"create_response":true,"interrupt_response":true},"noise_reduction":null}},"id":"sess_r"},"event_id":"event_r_2"}"#
        ]
    );
    // A second turn_detection replaces the detector and its waiting audio.
    assert!(s.handle(append(4800).as_bytes()));
    assert!(!s.ring.is_empty());
    let off = r#"{"type":"session.update","session":{"audio":{"input":{"turn_detection":null}}}}"#;
    assert!(s.handle(off.as_bytes()));
    assert!(s.ring.is_empty() && s.vad.is_none());
    assert_eq!(
        *log.calls.borrow(),
        [(1, "vad 0.5 500".to_string()), (1, "free vad".into())]
    );
    take(&log);
    let rejects = [
        (
            r#"{"audio":{"input":{"format":{"type":"audio/pcm","rate":16000}}}}"#,
            "realtime input requires mono PCM16 at 24000 Hz",
        ),
        (
            r#"{"audio":{"input":{"noise_reduction":{}}}}"#,
            "noise_reduction must be null",
        ),
        (
            r#"{"audio":{"input":{"transcription":{"model":"other"}}}}"#,
            "unsupported transcription model",
        ),
        (
            r#"{"audio":{"input":{"transcription":{"language":1}}}}"#,
            "language must be a string",
        ),
        (
            r#"{"audio":{"output":{}}}"#,
            "unsupported transcription field: output",
        ),
        (
            r#"{"type":"realtime"}"#,
            "only transcription sessions are supported",
        ),
    ];
    for (session, message) in rejects {
        let raw = format!(r#"{{"type":"session.update","session":{session}}}"#);
        assert!(s.handle(raw.as_bytes()));
        assert!(
            take(&log)[0].contains(&format!(r#""message":"{message}""#)),
            "{session}"
        );
    }
    let long = format!(
        r#"{{"type":"session.update","session":{{"audio":{{"input":{{"transcription":{{"language":"{}"}}}}}}}}}}"#,
        "x".repeat(65)
    );
    assert!(s.handle(long.as_bytes()));
    assert!(take(&log)[0].contains("exceeds its text limit"));
    // Pending audio blocks an update; the language and prompt reach the runner.
    s.vad = None;
    assert!(s.handle(append(4800).as_bytes()) && s.handle(off.as_bytes()));
    assert!(take(&log)[0].contains("commit or clear audio before session.update"));
    assert!(s.handle(COMMIT.as_bytes()));
    assert_eq!(
        *log.transcribed.borrow(),
        [(4800, "de".to_string(), "p".to_string())]
    );
}

#[test]
fn live_streams_open_push_finish_and_free_once() {
    let (mut s, log) = session(true);
    take(&log);
    assert!(s.handle(append(4800).as_bytes()) && s.handle(append(2).as_bytes()));
    assert_eq!(*log.pushed.borrow(), [2400, 1]);
    let out = take(&log);
    assert!(out[0].contains(r#""item_id":"item_r_1","content_index":0,"delta":"Hi""#));
    assert!(s.handle(COMMIT.as_bytes()));
    let out = take(&log);
    assert!(out[3].contains(r#""transcript":"Hi!""#) && out[2].contains(r#""delta":"!""#));
    assert_eq!(
        log.logs.borrow()[0],
        "event=transcription_complete item=item_r_1 live=true audio_samples=2401 outcome=completed"
    );
    // A failed push frees the stream; a thrown one keeps it.
    log.pushes
        .borrow_mut()
        .push_back(Err(Failure::Failed("bad".into())));
    assert!(s.handle(append(4800).as_bytes()));
    assert_eq!(take(&log)[1], error("live transcription failed: bad", 9));
    log.pushes
        .borrow_mut()
        .push_back(Err(Failure::Threw("boom".into())));
    assert!(s.handle(append(4800).as_bytes()));
    assert_eq!(take(&log)[1], error("boom", 11));
    assert_eq!(s.live_bytes, 4800);
    // A thrown finish frees the stream and reports its message.
    log.finishes
        .borrow_mut()
        .push_back(Err(Failure::Threw("late".into())));
    assert!(s.handle(COMMIT.as_bytes()));
    assert_eq!(take(&log)[3], error("late", 15));
    log.opens.borrow_mut().push_back(Err("closed".into()));
    assert!(s.handle(append(4800).as_bytes()));
    assert_eq!(take(&log), [error("closed", 16)]);
    let frees = |log: &Log| {
        log.calls
            .borrow()
            .iter()
            .filter(|(_, w)| w == "free live")
            .count()
    };
    assert_eq!(frees(&log), 3);
    // Clearing frees the open stream, and a prompt keeps audio buffered.
    assert!(s.handle(append(4800).as_bytes()) && s.handle(CLEAR.as_bytes()));
    assert_eq!(frees(&log), 4);
    let prompt = r#"{"type":"session.update","session":{"audio":{"input":{"transcription":{"prompt":"p"}}}}}"#;
    assert!(s.handle(prompt.as_bytes()) && s.handle(append(4800).as_bytes()));
    assert!(s.live.is_none() && s.audio.len() == 4800);
    // Dropping the session frees what it holds.
    assert!(s.handle(CLEAR.as_bytes()));
    let update = r#"{"type":"session.update","session":{"audio":{"input":{"transcription":{"prompt":""},"turn_detection":{"type":"server_vad"}}}}}"#;
    assert!(s.handle(update.as_bytes()) && s.handle(append(4800).as_bytes()));
    drop(s);
    let calls = log.calls.borrow();
    let opened = calls.iter().filter(|(_, w)| !w.starts_with("free")).count();
    assert_eq!(opened, calls.len() - opened);
    for (n, _) in calls.iter() {
        assert_eq!(calls.iter().filter(|(m, _)| m == n).count(), 2);
    }
}

#[test]
fn turn_detection_commits_and_drops_noise() {
    let (mut s, log) = session(true);
    let update = r#"{"type":"session.update","session":{"audio":{"input":{"turn_detection":{"type":"server_vad","prefix_padding_ms":40,"silence_duration_ms":300}}}}}"#;
    assert!(s.handle(update.as_bytes()));
    // Before speech, the ring keeps the prefix padding plus 60 ms.
    assert!(s.handle(append(9600).as_bytes()));
    assert_eq!(s.ring.len(), 4800);
    let start = VadEvent {
        start: true,
        noise: false,
        sample: 7200,
        offset: 1200,
    };
    let stop = VadEvent {
        start: false,
        noise: false,
        sample: 14400,
        offset: 2400,
    };
    log.turns.borrow_mut().push_back((vec![start, stop], false));
    take(&log);
    assert!(s.handle(append(4800).as_bytes()));
    let out = take(&log);
    let kinds: Vec<_> = out
        .iter()
        .map(|e| e.split('"').nth(7).unwrap_or_default().to_string())
        .collect();
    assert!(out[0].starts_with(
        r#"{"item_id":"item_r_1","type":"input_audio_buffer.speech_started","audio_start_ms":300"#
    ));
    assert!(out[3].starts_with(
        r#"{"item_id":"item_r_1","type":"input_audio_buffer.speech_stopped","audio_end_ms":600"#
    ));
    assert_eq!(kinds.len(), 8, "{out:?}");
    // The ring and the arrival up to the start, then the speech, went live.
    assert_eq!(*log.pushed.borrow(), [3600, 1200]);
    assert!(log.logs.borrow()[0].contains("live=true audio_samples=4800"));
    // A noise burst is cleared with its live stream, and no commit follows.
    let noise = VadEvent {
        noise: true,
        ..stop
    };
    log.turns.borrow_mut().push_back((vec![start], true));
    log.turns.borrow_mut().push_back((vec![noise], false));
    assert!(s.handle(append(4800).as_bytes()) && s.handle(append(4800).as_bytes()));
    let out = take(&log);
    assert!(
        out.last()
            .is_some_and(|e| e.starts_with(r#"{"type":"input_audio_buffer.cleared""#))
    );
    assert!(out.iter().all(|e| !e.contains("committed")) && s.live.is_none());
    // Clearing while speaking replaces the detector with the same settings.
    log.turns.borrow_mut().push_back((vec![start], true));
    assert!(s.handle(append(4800).as_bytes()) && s.handle(CLEAR.as_bytes()));
    let opened = |log: &Log| {
        let calls = log.calls.borrow();
        calls.iter().filter(|(_, w)| w == "vad 0.5 300").count()
    };
    assert_eq!(opened(&log), 2);
    // A detector that fails to open is reported; the session continues
    // without turn detection, as the C++ catch-all left it.
    log.vad_opens
        .borrow_mut()
        .push_back(Err("std::bad_alloc".into()));
    take(&log);
    assert!(s.handle(CLEAR.as_bytes()));
    assert_eq!(take(&log), [error("std::bad_alloc", 21)]);
    assert!(s.vad.is_none() && s.handle(append(4800).as_bytes()));
    assert_eq!(opened(&log), 2);
    assert_eq!(s.audio.len() + s.live_bytes, 4800);
}

#[test]
fn closed_or_cancelled_sockets_stop_commits() {
    let (mut s, log) = session(false);
    assert!(s.handle(append(4800).as_bytes()));
    log.sends_left.set(1);
    assert!(!s.handle(COMMIT.as_bytes()));
    assert!(log.transcribed.borrow().is_empty());
    // Unchanged text checks the socket; a cancellation after the runner
    // ends the session before `completed`.
    log.sends_left.set(usize::MAX);
    log.cancelled.set(2);
    assert!(s.handle(append(4800).as_bytes()));
    take(&log);
    assert!(!s.handle(COMMIT.as_bytes()));
    assert_eq!(take(&log).len(), 4);
    assert!(log.logs.borrow().is_empty());
    // A thrown runner reports its message; the item and the buffer are spent.
    log.outcomes
        .borrow_mut()
        .push_back(Err(Failure::Threw("boom".into())));
    log.texts.borrow_mut().clear();
    assert!(s.handle(append(4800).as_bytes()) && s.handle(COMMIT.as_bytes()));
    let out = take(&log);
    assert!(out[2].contains(r#""message":"boom""#) && s.audio.is_empty());
    assert_eq!(s.previous_item, "item_r_3");
}
