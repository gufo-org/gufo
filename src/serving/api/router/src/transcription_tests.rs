//! The transcription route with a runner that hears no model. The C++ tests
//! cover the replies.

use crate::ffi::GufoApiTranscriptionRunner;
use crate::host::Host;
use crate::tests::{refuse_each, table};
use gufo_audio::clip::{
    GufoTranscript, GufoTranscriptionEvents, GufoTranscriptionOptions, GufoTranscriptionRunner,
};
use gufo_audio::{
    GufoAudioCall, GufoAudioReport, GufoAudioService, GufoAudioSink, Started, Transcription,
    TranscriptionRunner,
};
use gufo_ffi::testing::pause_refusal;
use gufo_serve_host::{GufoServeBytes, ServedNames};
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Longer than the smallest block that is refused, and not all UTF-8.
static TEXT: [u8; 3_000] = {
    let mut text = [b'a'; 3_000];
    text[1_500] = 0xff;
    text
};
/// Requests that the route has not freed.
static OPEN: AtomicUsize = AtomicUsize::new(0);

extern "C" fn request_new() -> *mut c_void {
    static REQUEST: u8 = 0;
    OPEN.fetch_add(1, Ordering::SeqCst);
    (&raw const REQUEST).cast_mut().cast()
}

extern "C" fn request_free(_: *mut c_void) {
    OPEN.fetch_sub(1, Ordering::SeqCst);
}

#[allow(unsafe_code)]
fn end(sink: *const GufoAudioSink, text: &[u8], ended: GufoAudioCall) -> GufoAudioCall {
    // SAFETY: the route lends the sink for the call.
    unsafe { ((*sink).on_result)((*sink).call, GufoServeBytes::new(text)) };
    ended
}

/// A file of one byte is no audio.
#[allow(unsafe_code)]
unsafe extern "C" fn audio(
    _: *mut c_void,
    _: *mut c_void,
    file: GufoServeBytes,
    _: *const GufoTranscriptionEvents,
    sink: *const GufoAudioSink,
) -> GufoAudioCall {
    if file.len == 1 { end(sink, &TEXT, 1) } else { 0 }
}

#[allow(unsafe_code)]
unsafe extern "C" fn run(
    _: *mut c_void,
    _: *mut c_void,
    _: *const GufoTranscriptionOptions,
    _: *const GufoTranscriptionEvents,
    report: *mut GufoAudioReport,
    _: *const GufoAudioSink,
) -> GufoAudioCall {
    // SAFETY: the route lends the report for the call.
    let report = unsafe { &mut *report };
    (report.ok, report.has_result, report.sample_rate) = (true, true, 16_000);
    0
}

#[allow(unsafe_code)]
unsafe extern "C" fn transcript(_: *mut c_void, out: *mut GufoTranscript) {
    // SAFETY: the route passes a transcript to fill in.
    let out = unsafe { &mut *out };
    (out.text, out.language) = (GufoServeBytes::new(&TEXT), GufoServeBytes::new(&TEXT));
}

/// Many speakers, each with a segment.
extern "C" fn timestamps(
    _: *mut c_void,
    _: bool,
    _: bool,
    sink: *const GufoAudioSink,
) -> GufoAudioCall {
    // The runner's own memory is not the route's.
    pause_refusal(true);
    let rows: Vec<String> = (0..300)
        .map(|at| format!(r#"{{"start":{at},"end":{at},"text":"a","speaker":"{at}"}}"#))
        .collect();
    let facts = format!(r#"{{"duration":300.0,"segments":[{}]}}"#, rows.join(","));
    pause_refusal(false);
    let ended = end(sink, facts.as_bytes(), 0);
    pause_refusal(true);
    drop((rows, facts));
    pause_refusal(false);
    ended
}

fn form(fields: &[(&str, &str)]) -> String {
    let mut body = String::new();
    for (name, value) in fields {
        body +=
            &format!("--x\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n");
    }
    body + "--x--\r\n"
}

/// One test, because it counts the open requests.
#[test]
fn a_refused_allocation_raises_and_frees_the_request() {
    let names = ServedNames::new(std::iter::empty());
    let service = Transcription::new(names, TranscriptionRunner::default(), Ok(()));
    let service = GufoAudioService::new(Started::Transcription(service));
    let runner = GufoTranscriptionRunner {
        default_new_tokens: 1,
        maximum_new_tokens: 1,
        request_new: Some(request_new),
        request_free: Some(request_free),
        audio: Some(audio),
        run: Some(run),
        transcript: Some(transcript),
        timestamps: Some(timestamps),
        ..GufoTranscriptionRunner::NONE
    };
    let mut table = table(std::ptr::null_mut());
    table.transcription = GufoApiTranscriptionRunner { service: &raw const service, runner };
    // SAFETY: the table's callbacks are functions, and the service outlives
    // the host.
    #[allow(unsafe_code)]
    let host = unsafe { Host::new(&table) }.unwrap();
    let long = "y".repeat(3_000);
    let refused = |fields: &[(&str, &str)], status| {
        refuse_each(&host, "/v1/audio/transcriptions", &form(fields), status)
    };
    // The text; its JSON besides; then the times too.
    assert!(refused(&[("file", "ab"), ("response_format", "text")], 200) >= 1);
    assert!(refused(&[("file", "ab")], 200) >= 2);
    assert!(refused(&[("file", "ab"), ("response_format", "verbose_json")], 200) >= 4);
    assert!(refused(&[("file", "ab"), ("response_format", "diarized_json")], 200) >= 8);
    // The reason, and a name that is repeated.
    assert!(refused(&[("file", "a")], 400) >= 1);
    assert!(refused(&[(&long, ""), (&long, "")], 400) >= 2);
    assert_eq!(OPEN.load(Ordering::SeqCst), 0, "a request leaked");
}
