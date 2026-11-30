//! What the C++ differential test (tests/cli/embedding_request_test.cpp)
//! reaches poorly: audio sniffing, marker splitting, number edges and the C
//! ABI's caller and callback failures.
#![allow(unsafe_code)]

use super::*;
use std::ffi::{c_int, c_void};

/// A host that serves "m" and the prompt "q", logging what it is told.
#[derive(Default)]
struct Log {
    events: Vec<String>,
}

impl Host for Log {
    fn serves_model(&mut self, name: &str) -> Outcome<bool> {
        Ok(name == "m")
    }
    fn prompt(&mut self, name: &[u8]) -> Outcome<Option<Vec<u8>>> {
        Ok((name == b"q").then(|| b"Q: ".to_vec()))
    }
    fn input(&mut self) -> Outcome<()> {
        self.events.push("input".into());
        Ok(())
    }
    fn part(&mut self, kind: GufoEmbeddingPart, value: &[u8]) -> Outcome<()> {
        self.events
            .push(format!("{kind:?}:{}", String::from_utf8_lossy(value)));
        Ok(())
    }
}

fn run(body: &str, default_prompt: &str) -> (Outcome<GufoEmbeddingOptions>, Vec<String>) {
    let mut log = Log::default();
    let result = decode(
        body.as_bytes(),
        default_prompt.as_bytes(),
        GufoEmbeddingOptions::default(),
        &mut log,
    );
    (result, log.events)
}

fn rejection(body: &str) -> (&'static str, String) {
    match run(body, "").0 {
        Err(Failure::Rejected(rejection)) => (rejection.code, rejection.message),
        other => panic!("{body}: {other:?}"),
    }
}

/// The base64 of `bytes`, as far as whole groups go.
fn base64(bytes: &[u8]) -> String {
    const DIGITS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for group in bytes.chunks_exact(3) {
        let bits = u32::from(group[0]) << 16 | u32::from(group[1]) << 8 | u32::from(group[2]);
        for shift in [18, 12, 6, 0] {
            out.push(char::from(DIGITS[(bits >> shift) as usize & 63]));
        }
    }
    out
}

/// The C++ caller checks the header's limits against `ext::`; these are the
/// limits the decoder enforces.
#[test]
fn header_limits_match_the_decoder() {
    let header = include_str!("../include/gufo/embedding_request.h");
    for (name, limit) in [
        ("IMAGES", MAX_IMAGES),
        ("AUDIO", MAX_AUDIO),
        ("VIDEOS", MAX_VIDEOS),
        ("IMAGE_SOFT_TOKENS", MAX_IMAGE_SOFT_TOKENS),
    ] {
        let define = format!("#define GUFO_EMBEDDING_MAX_{name} {limit}\n");
        assert!(header.contains(&define), "{define}");
    }
}

#[test]
fn audio_is_sniffed_by_magic_number() {
    let file = |head: &[u8]| {
        let mut bytes = head.to_vec();
        bytes.resize(12, 0);
        base64(&bytes)
    };
    let mut wave = b"RIFF\0\0\0\0WAVE".to_vec();
    assert!(looks_like_audio(&file(&wave)));
    wave[8] = b'X';
    assert!(!looks_like_audio(&file(&wave)));
    for head in [&b"ID3"[..], b"fLaC", b"OggS", &[0xFF, 0xE0], &[0xFF, 0xFB]] {
        assert!(looks_like_audio(&file(head)), "{head:?}");
    }
    for head in [&b"\x89PNG"[..], &[0xFF, 0xD8], &[0xFF, 0xC0], b"RIFF"] {
        assert!(!looks_like_audio(&file(head)), "{head:?}");
    }
    // Short or undecodable heads go to the image reader.
    let ogg = file(b"OggS");
    assert!(!looks_like_audio(&ogg[..15]));
    assert!(looks_like_audio(&format!("{ogg}=")));
    assert!(!looks_like_audio(&format!("{}=AAA", &ogg[..12])));
    assert!(!looks_like_audio(&format!("{}\0AAA", &ogg[..12])));
}

#[test]
fn markers_split_the_prompt_string() {
    let body = |prompt: &str, files: usize| {
        let data = vec!["\"iVBO\""; files].join(",");
        format!(r#"{{"content":{{"prompt_string":"{prompt}","multimodal_data":[{data}]}}}}"#)
    };
    let parts = |prompt: &str, files: usize| {
        let (result, events) = run(&body(prompt, files), "");
        assert!(result.is_ok(), "{prompt}: {result:?}");
        events[1..].join("|")
    };
    let m = input::MEDIA_MARKER;
    assert_eq!(
        parts(&format!("{m}{m}"), 2),
        "JpegBase64:iVBO|JpegBase64:iVBO"
    );
    assert_eq!(
        parts(&format!("a{m}b{m}c"), 2),
        "Text:a|JpegBase64:iVBO|Text:b|JpegBase64:iVBO|Text:c"
    );
    assert_eq!(parts(&format!("{m}x"), 1), "JpegBase64:iVBO|Text:x");
    assert_eq!(parts("plain", 0), "Text:plain");
    // A marker spelled across two markers' worth of text still counts once.
    assert_eq!(
        parts("<__media<__media__>__>", 1),
        "Text:<__media|JpegBase64:iVBO|Text:__>"
    );
    assert_eq!(
        rejection(&body("", 0)),
        ("empty_input", "'prompt_string' must not be empty".into())
    );
    assert_eq!(
        rejection(&body(m, 0)).1,
        "'prompt_string' has 1 media markers (<__media__>) but 'multimodal_data' has 0 items"
    );
}

#[test]
fn numbers_follow_as_size() {
    let dimensions = |value: &str| {
        let body = format!(r#"{{"input":"x","dimensions":{value}}}"#);
        run(&body, "").0.map(|options| options.dimensions)
    };
    assert_eq!(dimensions("128"), Ok(128));
    assert_eq!(dimensions("768.0"), Ok(768));
    assert_eq!(dimensions("1.28e2"), Ok(128));
    assert!(dimensions("768.5").is_err());
    assert!(dimensions("-0").is_err());
    let value = |text: &str| fields::as_size(&parse_value(text.as_bytes(), Limits::NONE).unwrap());
    assert_eq!(value("-0"), 0);
    assert_eq!(value("9007199254740992"), 1 << 53);
    assert_eq!(value("9007199254740993"), 1 << 53);
    assert_eq!(value("18446744073709551615"), 0);
    assert_eq!(value("18446744073709551616"), 0);
    assert_eq!(value("18446744073709549568"), 18446744073709549568);
    assert_eq!(value("-1"), 0);
    assert_eq!(value("\"128\""), 0);
    // Duplicate keys are a parse error before any `find`.
    assert_eq!(rejection(r#"{"input":"x","input":"y"}"#).0, "parse_error");
}

#[test]
fn prompts_prefix_inputs() {
    let events = |body: &str, default_prompt: &str| {
        let (result, events) = run(body, default_prompt);
        assert!(result.is_ok(), "{body}: {result:?}");
        events.join("|")
    };
    let media = r#"{"input":["x",{"content":[{"type":"image_url","image_url":{"url":"u"}}]}]}"#;
    // The server default skips inputs without text; a requested prompt does not.
    assert_eq!(events(media, "q"), "input|Text:Q: |Text:x|input|Image:u");
    let requested = media.replacen('{', r#"{"prompt_name":"q","#, 1);
    assert_eq!(
        events(&requested, ""),
        "input|Text:Q: |Text:x|input|Text:Q: |Image:u"
    );
    // An empty requested name turns the default off.
    let none = media.replacen('{', r#"{"prompt_name":"","#, 1);
    assert_eq!(events(&none, "q"), "input|Text:x|input|Image:u");
    assert_eq!(
        rejection(r#"{"input":"x","prompt_name":"z"}"#),
        ("invalid_prompt_name", "unknown prompt_name 'z'".into())
    );
}

// The C ABI, with callbacks that count calls and fail on request.

#[derive(Default)]
struct Calls {
    fail: &'static str,
    calls: Vec<&'static str>,
    rejected: Option<(i32, String, String)>,
}

fn calls(context: *mut c_void) -> &'static mut Calls {
    // SAFETY: every test passes a live `Calls` as the context.
    unsafe { &mut *context.cast::<Calls>() }
}

fn called(context: *mut c_void, name: &'static str) -> c_int {
    let calls = calls(context);
    calls.calls.push(name);
    if calls.fail == name { -1 } else { 1 }
}

unsafe extern "C" fn serves(context: *mut c_void, _: *const u8, _: usize) -> c_int {
    called(context, "serves_model")
}

unsafe extern "C" fn prompt(
    context: *mut c_void,
    _: *const u8,
    _: usize,
    prefix: *mut *const u8,
    len: *mut usize,
) -> c_int {
    // SAFETY: the decoder passes writable outputs.
    unsafe {
        *prefix = b"P".as_ptr();
        *len = 1;
    }
    called(context, "prompt")
}

unsafe extern "C" fn input(context: *mut c_void) -> c_int {
    called(context, "input") - 1
}

unsafe extern "C" fn part(
    context: *mut c_void,
    _: GufoEmbeddingPart,
    _: *const u8,
    _: usize,
) -> c_int {
    called(context, "part") - 1
}

unsafe extern "C" fn reject(
    context: *mut c_void,
    status: i32,
    code: *const u8,
    code_len: usize,
    message: *const u8,
    message_len: usize,
) {
    // SAFETY: the decoder passes readable byte ranges.
    let text = |data, len| unsafe {
        String::from_utf8(gufo_ffi::input(data, len).unwrap().to_vec()).unwrap()
    };
    calls(context).rejected = Some((status, text(code, code_len), text(message, message_len)));
}

const HOST: GufoEmbeddingHost = GufoEmbeddingHost {
    serves_model: Some(serves),
    prompt: Some(prompt),
    input: Some(input),
    part: Some(part),
    reject: Some(reject),
};

fn abi(
    body: &str,
    host: &GufoEmbeddingHost,
    fail: &'static str,
) -> (GufoEmbeddingDecode, Calls, GufoEmbeddingOptions) {
    let mut calls = Calls {
        fail,
        ..Calls::default()
    };
    let mut options = GufoEmbeddingOptions {
        image_soft_tokens: 280,
        ..GufoEmbeddingOptions::default()
    };
    // SAFETY: every pointer is valid for the call.
    let status = unsafe {
        gufo_embedding_decode(
            body.as_ptr(),
            body.len(),
            b"d".as_ptr(),
            1,
            &mut options,
            host,
            (&raw mut calls).cast(),
        )
    };
    (status, calls, options)
}

const BODY: &str = r#"{"model":"m","input":["a","b"],"dimensions":128}"#;

#[test]
fn abi_accepts_and_writes_options() {
    let (status, calls, options) = abi(BODY, &HOST, "");
    assert_eq!(status, GufoEmbeddingDecode::Accepted);
    assert_eq!(
        calls.calls,
        [
            "serves_model",
            "prompt",
            "input",
            "part",
            "part",
            "input",
            "part",
            "part"
        ]
    );
    assert_eq!((options.dimensions, options.image_soft_tokens), (128, 280));
}

#[test]
fn abi_rejections_emit_nothing_and_keep_options() {
    let body = r#"{"model":"m","input":["a"],"dimensions":127}"#;
    let (status, calls, options) = abi(body, &HOST, "");
    assert_eq!(status, GufoEmbeddingDecode::Rejected);
    assert_eq!(calls.calls, ["serves_model"]);
    assert_eq!(
        calls.rejected,
        Some((
            400,
            "invalid_dimensions".into(),
            "'dimensions' must be one of 128, 256, 512, or 768".into()
        ))
    );
    assert_eq!(options.dimensions, 0);
}

#[test]
fn abi_callback_failures_stop_at_once() {
    for (fail, made) in [
        ("serves_model", 1),
        ("prompt", 2),
        ("input", 3),
        ("part", 4),
    ] {
        let (status, calls, options) = abi(BODY, &HOST, fail);
        assert_eq!(status, GufoEmbeddingDecode::Stopped, "{fail}");
        assert_eq!(calls.calls.len(), made, "{fail}");
        assert!(calls.rejected.is_none());
        assert_eq!(options.dimensions, 0);
    }
}

#[test]
fn abi_caller_errors_are_internal() {
    let mut options = GufoEmbeddingOptions::default();
    let mut missing = HOST;
    missing.part = None;
    // SAFETY: each call passes null only where the decoder must refuse it.
    unsafe {
        let call = |body: *const u8, len, name: *const u8, name_len, options, host| {
            gufo_embedding_decode(
                body,
                len,
                name,
                name_len,
                options,
                host,
                std::ptr::null_mut(),
            )
        };
        let body = BODY.as_bytes();
        assert_eq!(
            call(
                std::ptr::null(),
                1,
                std::ptr::null(),
                0,
                &mut options,
                &HOST
            ),
            GufoEmbeddingDecode::Internal
        );
        assert_eq!(
            call(
                body.as_ptr(),
                body.len(),
                std::ptr::null(),
                1,
                &mut options,
                &HOST
            ),
            GufoEmbeddingDecode::Internal
        );
        assert_eq!(
            call(
                body.as_ptr(),
                body.len(),
                std::ptr::null(),
                0,
                std::ptr::null_mut(),
                &HOST
            ),
            GufoEmbeddingDecode::Internal
        );
        assert_eq!(
            call(
                body.as_ptr(),
                body.len(),
                std::ptr::null(),
                0,
                &mut options,
                std::ptr::null()
            ),
            GufoEmbeddingDecode::Internal
        );
        assert_eq!(
            call(
                body.as_ptr(),
                body.len(),
                std::ptr::null(),
                0,
                &mut options,
                &missing
            ),
            GufoEmbeddingDecode::Internal
        );
    }
}
