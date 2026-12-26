//! The transcription route with a runner that hears no model. The C++ tests
//! cover the replies.

use crate::host::Host;
use crate::tests::{refuse_each, table};
use gufo_audio::{GufoAudioService, Started, Transcription, TranscriptionRunner};
use gufo_audio_model::{
    AsrModel, GufoAsrInput, GufoAsrModel, GufoAudioModelFailure, GufoAudioModelOut, GufoTranscript,
    GufoTranscriptionEvents, REFUSED,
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
/// Results that the route has not freed.
static OPEN: AtomicUsize = AtomicUsize::new(0);

/// A result, which refuses its audio for a request with a prompt.
#[allow(unsafe_code)]
unsafe extern "C" fn transcribe(
    _: *mut c_void,
    input: *const GufoAsrInput,
    _: *const GufoTranscriptionEvents,
    result: *mut *mut c_void,
    out: *const GufoAudioModelOut,
) -> bool {
    static HEARD: bool = true;
    static REFUSES: bool = false;
    OPEN.fetch_add(1, Ordering::SeqCst);
    // SAFETY: the route lends all of them for the call.
    unsafe {
        let hears = (*input).prompt.len == 0;
        let which = if hears { &raw const HEARD } else { &raw const REFUSES };
        *result = which.cast_mut().cast();
        if !hears {
            let message = GufoServeBytes::new(&TEXT);
            ((*out).failed)((*out).out, &GufoAudioModelFailure { kind: REFUSED, message });
        }
        hears
    }
}

extern "C" fn result_free(_: *mut c_void) {
    OPEN.fetch_sub(1, Ordering::SeqCst);
}

#[allow(unsafe_code)]
unsafe extern "C" fn result_read(result: *mut c_void, out: *mut GufoTranscript) {
    // SAFETY: the route passes a result of `transcribe` and a transcript to
    // fill in.
    let (heard, out) = unsafe { (*result.cast::<bool>(), &mut *out) };
    out.invalid_audio = !heard;
    out.sample_rate = 16_000;
    (out.text, out.language) = (GufoServeBytes::new(&TEXT), GufoServeBytes::new(&TEXT));
}

/// Many speakers, each with a segment.
#[allow(unsafe_code)]
unsafe extern "C" fn timestamps(
    _: *mut c_void,
    _: bool,
    _: bool,
    out: *const GufoAudioModelOut,
) -> bool {
    // The model's own memory is not the route's.
    pause_refusal(true);
    let rows: Vec<String> = (0..300)
        .map(|at| format!(r#"{{"start":{at},"end":{at},"text":"a","speaker":"{at}"}}"#))
        .collect();
    let facts = format!(r#"{{"duration":300.0,"segments":[{}]}}"#, rows.join(","));
    pause_refusal(false);
    // SAFETY: the route lends `out` for the call.
    unsafe { ((*out).text)((*out).out, GufoServeBytes::new(facts.as_bytes())) };
    pause_refusal(true);
    drop((rows, facts));
    pause_refusal(false);
    true
}

/// A few samples of PCM16, whose bytes are all ASCII. The decoder's own blocks
/// stay below the smallest that is refused.
fn recording() -> String {
    let mut file = b"RIFF".to_vec();
    file.extend_from_slice(&100_u32.to_le_bytes());
    file.extend_from_slice(b"WAVEfmt ");
    for word in [16, 0, 1, 1, 8_192, 0, 16_384, 0, 2, 16_u16] {
        file.extend_from_slice(&word.to_le_bytes());
    }
    file.extend_from_slice(b"data");
    file.extend_from_slice(&64_u32.to_le_bytes());
    file.resize(44 + 64, 1);
    String::from_utf8(file).unwrap()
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
    let model = GufoAsrModel {
        native: true,
        maximum_audio_seconds: 60,
        default_new_tokens: 1,
        maximum_new_tokens: 1,
        input_sample_rate: 16_000,
        transcribe: Some(transcribe),
        result_read: Some(result_read),
        result_timestamps: Some(timestamps),
        result_free: Some(result_free),
        ..GufoAsrModel::EMPTY
    };
    // SAFETY: the functions take the null context.
    #[allow(unsafe_code)]
    let runner = TranscriptionRunner::new(unsafe { AsrModel::new(model) }).unwrap();
    let service = Transcription::new(names, runner, Ok(()));
    let service = GufoAudioService::new(Started::Transcription(service));
    let mut table = table(std::ptr::null_mut());
    table.transcription = &raw const service;
    // SAFETY: the table's callbacks are functions, and the service outlives
    // the host.
    #[allow(unsafe_code)]
    let host = unsafe { Host::new(&table) }.unwrap();
    let long = "y".repeat(3_000);
    let refused = |fields: &[(&str, &str)], status| {
        refuse_each(&host, "/v1/audio/transcriptions", &form(fields), status)
    };
    let file = recording();
    // The text; its JSON besides; then the times too.
    assert!(refused(&[("file", &file), ("response_format", "text")], 200) >= 1);
    assert!(refused(&[("file", &file)], 200) >= 2);
    assert!(refused(&[("file", &file), ("response_format", "verbose_json")], 200) >= 4);
    assert!(refused(&[("file", &file), ("response_format", "diarized_json")], 200) >= 8);
    // The reason, and a name that is repeated.
    assert!(refused(&[("file", &file), ("prompt", "x")], 400) >= 1);
    assert!(refused(&[(&long, ""), (&long, "")], 400) >= 2);
    assert_eq!(OPEN.load(Ordering::SeqCst), 0, "a request leaked");
}
