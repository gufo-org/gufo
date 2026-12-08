//! What the C++ differential test (tests/serving/api/speech_request_test.cpp) reaches
//! poorly: number and size edges, the voice fallback, callback order and the C
//! ABI's caller and callback failures.
#![allow(unsafe_code)]

use super::*;

fn texts(names: &[&'static str]) -> &'static [GufoSpeechText] {
    let texts: Vec<_> = names.iter().map(|name| GufoSpeechText::new(name.as_bytes())).collect();
    texts.leak()
}

fn voices(names: &[&'static str]) -> Voices<'static> {
    // SAFETY: every entry borrows a static string.
    unsafe { Voices::new(texts(names)) }.unwrap()
}

/// CustomVoice: a required voice out of two, no reference audio.
fn custom() -> Conditioning<'static> {
    Conditioning {
        voices: voices(&["ryan", "vivian"]),
        default_voice: b"vivian",
        unconditioned: true,
        require_voice: true,
        reference_presets: false,
        reference_audio: UNSUPPORTED,
        instructions: 1,
    }
}

/// Base: cloning or the presets "it" (Italian) and "emb".
fn base() -> Conditioning<'static> {
    Conditioning {
        voices: voices(&["emb", "it", "voice-clone"]),
        default_voice: b"voice-clone",
        unconditioned: false,
        require_voice: false,
        reference_presets: true,
        reference_audio: REQUIRED,
        instructions: 1,
    }
}

fn defaults() -> GufoSpeechOptions {
    GufoSpeechOptions {
        seed: 42,
        max_new_tokens: 3000,
        top_k: 50,
        predictor_top_k: 50,
        temperature: 0.9,
        top_p: 1.0,
        predictor_temperature: 0.9,
        predictor_top_p: 1.0,
        repetition_penalty: 1.05,
        ..GufoSpeechOptions::default()
    }
}

/// A host that serves "m" and the presets "it" and "emb", logging calls.
#[derive(Default)]
struct Log {
    events: Vec<String>,
}

impl Host<'static> for Log {
    fn serves_model(&mut self, name: &str) -> Outcome<'static, bool> {
        self.events.push("model".into());
        Ok(name == "m")
    }
    fn preset(&mut self, voice: &[u8]) -> Outcome<'static, bool> {
        self.events.push("preset".into());
        Ok(matches!(voice, b"it" | b"emb" | b"it:0.7+emb:0.3" | b"it+emb"))
    }
    fn reference_audio(&mut self, base64: &str) -> Outcome<'static, Result<(), &'static [u8]>> {
        self.events.push("audio".into());
        Ok(if base64 == "bad" { Err(b"not a WAV") } else { Ok(()) })
    }
    fn accept(&mut self, strings: &GufoSpeechStrings) -> Outcome<'static, ()> {
        // SAFETY: the decoder lends valid ranges during the call.
        let text =
            |t| String::from_utf8_lossy(unsafe { GufoSpeechText::get(t) }.unwrap()).into_owned();
        let event = [
            strings.text,
            strings.speaker,
            strings.language,
            strings.instruct,
            strings.reference_text,
        ]
        .map(text)
        .join("|");
        self.events.push(event);
        Ok(())
    }
}

fn run(
    body: &str,
    conditioning: &Conditioning<'_>,
) -> (Outcome<'static, GufoSpeechOptions>, Vec<String>) {
    let mut log = Log::default();
    let result = decode(body.as_bytes(), conditioning, defaults(), &mut log);
    (result, log.events)
}

/// The accepted strings, or the rejection code.
fn outcome(body: &str, conditioning: &Conditioning<'_>) -> String {
    match run(body, conditioning) {
        (Ok(_), events) => events.last().unwrap().clone(),
        (Err(Failure::Rejected(rejection)), _) => rejection.code.into(),
        (other, _) => panic!("{body}: {other:?}"),
    }
}

fn member(member: &str) -> String {
    format!(r#"{{"model":"m","input":"hi","voice":"ryan",{member}}}"#)
}

fn options(member_text: &str) -> Result<GufoSpeechOptions, &'static str> {
    run(&member(member_text), &custom()).0.map_err(|failure| match failure {
        Failure::Rejected(rejection) => rejection.code,
        _ => "failed",
    })
}

#[test]
fn floats_narrow_then_must_be_finite() {
    let field = |name: &str, value: &str| options(&format!(r#""{name}":{value}"#));
    assert_eq!(field("temperature", "3.4028235e38").unwrap().temperature, f32::MAX);
    assert_eq!(field("temperature", "3.5e38"), Err("invalid_sampling"));
    assert_eq!(field("temperature", "1e39"), Err("invalid_sampling"));
    // 1e-46 rounds to 0, which no temperature accepts; nor -0.
    assert_eq!(field("temperature", "1e-46"), Err("invalid_sampling"));
    assert_eq!(field("temperature", "-0"), Err("invalid_sampling"));
    assert_eq!(field("top_p", "1.00000001").unwrap().top_p, 1.0);
    assert_eq!(field("top_p", "1.0000001"), Err("invalid_sampling"));
    assert_eq!(field("subtalker_top_p", "0.5").unwrap().predictor_top_p, 0.5);
    assert_eq!(field("repetition_penalty", "\"1\""), Err("invalid_sampling"));
}

#[test]
fn unsigned_numbers_are_bounded_integers() {
    let field = |name: &str, value: &str| options(&format!(r#""{name}":{value}"#));
    assert_eq!(field("seed", "-0").unwrap().seed, 0);
    assert_eq!(field("seed", "4294967295").unwrap().seed, u32::MAX);
    assert_eq!(field("seed", "4294967296"), Err("invalid_seed"));
    assert_eq!(field("seed", "1.5"), Err("invalid_seed"));
    assert_eq!(field("seed", "null"), Err("invalid_seed"));
    assert_eq!(field("seed", "\"1\""), Err("invalid_seed"));
    assert_eq!(field("max_new_tokens", "8192").unwrap().max_new_tokens, 8192);
    assert_eq!(field("max_new_tokens", "8193"), Err("invalid_max_new_tokens"));
    assert_eq!(field("max_new_tokens", "-0"), Err("invalid_max_new_tokens"));
    assert_eq!(field("top_k", "4294967295").unwrap().top_k, u32::MAX as usize);
    assert_eq!(field("subtalker_top_k", "4294967296"), Err("invalid_sampling"));
    let greedy = field("greedy", "true").unwrap();
    assert_eq!((greedy.sample, greedy.predictor_sample), (0, 0));
    let greedy = options(r#""greedy":true,"subtalker_dosample":true"#).unwrap();
    assert_eq!((greedy.sample, greedy.predictor_sample), (0, 1));
}

#[test]
fn the_fallback_voice_is_a_listed_default_or_the_first() {
    let open = |default_voice: &'static [u8], names: &[&'static str]| Conditioning {
        voices: voices(names),
        default_voice,
        require_voice: false,
        ..custom()
    };
    let body = r#"{"model":"m","input":"hi"}"#;
    assert_eq!(outcome(body, &open(b"vivian", &["ryan", "vivian"])), "hi|vivian|||");
    assert_eq!(outcome(body, &open(b"other", &["ryan", "vivian"])), "hi|ryan|||");
    assert_eq!(outcome(body, &open(b"", &["ryan", "vivian"])), "hi|ryan|||");
    assert_eq!(outcome(body, &open(b"vivian", &[])), "invalid_voice");
    assert_eq!(outcome(body, &open(b"", &[])), "invalid_voice");
}

#[test]
fn input_size_counts_unescaped_bytes() {
    let body = |text: &str| format!(r#"{{"model":"m","input":"{text}","voice":"ryan"}}"#);
    let limit = "a".repeat(MAX_INPUT_BYTES);
    assert!(run(&body(&limit), &custom()).0.is_ok());
    assert_eq!(outcome(&body(&format!("{limit}a")), &custom()), "input_too_large");
    // 16383 bytes and a two-byte character, escaped or not.
    let short = &limit[1..];
    assert_eq!(outcome(&body(&format!("{short}é")), &custom()), "input_too_large");
    assert_eq!(outcome(&body(&format!("{short}\\u00e9")), &custom()), "input_too_large");
    assert!(run(&body(&format!("{}\\u00e9", &limit[2..])), &custom()).0.is_ok());
}

#[test]
fn callbacks_follow_the_check_order() {
    let events = |body: &str, conditioning: &Conditioning<'_>| run(body, conditioning).1;
    // No model lookup after a type failure.
    assert!(events(r#"{"model":"m","input":1}"#, &custom()).is_empty());
    // The preset lookup follows the voice, language and instructions checks.
    assert_eq!(events(r#"{"model":"m","input":"hi","voice":"x"}"#, &base()), ["model"]);
    assert_eq!(events(r#"{"model":"m","input":"hi","language":1}"#, &base()), ["model"]);
    let preset = r#"{"model":"m","input":"hi","voice":"it","stream_format":1}"#;
    assert_eq!(events(preset, &base()), ["model", "preset"]);
    // The reference audio follows the text type check and precedes the
    // output checks.
    let clone = |extra: &str| {
        format!(
            r#"{{"model":"m","input":"hi","reference_audio":"QQ==","reference_text":"t"{extra}}}"#
        )
    };
    assert_eq!(events(&clone(r#","stream_format":1"#), &base()), ["model", "preset", "audio"]);
    let typed = r#"{"model":"m","input":"hi","reference_audio":"QQ==","reference_text":1,
        "voice_clone_mode":"speaker_embedding_only"}"#;
    assert_eq!(run(typed, &base()).1, ["model", "preset"]);
    assert_eq!(outcome(typed, &base()), "invalid_parameter_type");
    let untyped = r#"{"model":"m","input":"hi","reference_audio":"QQ==","reference_text":1}"#;
    assert_eq!(outcome(untyped, &base()), "missing_reference_text");
    assert_eq!(outcome(&clone("").replace("QQ==", "bad"), &base()), "invalid_reference_audio");
    assert_eq!(outcome(&clone(""), &base()), "hi|voice-clone|||t");
    // The caller applies the preset and default languages.
    let voice = |voice: &str, extra: &str| {
        format!(r#"{{"model":"m","input":"hi","voice":"{voice}"{extra}}}"#)
    };
    assert_eq!(outcome(&voice("it", ""), &base()), "hi|it|||");
    assert_eq!(outcome(&voice("it", r#","language":"german""#), &base()), "hi|it|german||");
    assert_eq!(outcome(&voice("it", r#","reference_text":null"#), &base()), "unsupported_field");
    // A rejection after the voice accepts nothing.
    let (result, events) = run(&voice("it", r#","speed":2"#), &base());
    assert!(matches!(result, Err(Failure::Rejected(_))));
    assert_eq!(events, ["model", "preset"]);
}

// The C ABI, with callbacks that count calls and fail on request.

#[derive(Default)]
struct Calls {
    fail: &'static str,
    /// Lend a null range with a nonzero length.
    null_out: bool,
    calls: Vec<&'static str>,
    rejected: Option<(i32, String, String)>,
}

fn calls(context: *mut c_void) -> &'static mut Calls {
    // SAFETY: every test passes a live `Calls` as the context.
    unsafe { &mut *context.cast::<Calls>() }
}

fn called(context: *mut c_void, name: &'static str, result: c_int) -> c_int {
    let calls = calls(context);
    calls.calls.push(name);
    if calls.fail == name { -1 } else { result }
}

unsafe extern "C" fn serves(context: *mut c_void, _: *const u8, _: usize) -> c_int {
    called(context, "serves_model", 1)
}

unsafe extern "C" fn preset(context: *mut c_void, _: Bytes, _: usize) -> c_int {
    called(context, "preset", 0)
}

unsafe extern "C" fn audio(
    context: *mut c_void,
    _: Bytes,
    _: usize,
    error: *mut Bytes,
    len: *mut usize,
) -> c_int {
    let null_out = calls(context).null_out;
    // SAFETY: the decoder passes writable outputs.
    unsafe {
        *error = if null_out { std::ptr::null() } else { b"x".as_ptr() };
        *len = 1;
    }
    called(context, "reference_audio", c_int::from(null_out))
}

unsafe extern "C" fn accept(context: *mut c_void, _: *const GufoSpeechStrings) -> c_int {
    called(context, "accept", 0)
}

unsafe extern "C" fn reject_call(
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

const HOST: GufoSpeechHost = GufoSpeechHost {
    serves_model: Some(serves),
    preset: Some(preset),
    reference_audio: Some(audio),
    accept: Some(accept),
    reject: Some(reject_call),
};

const BODY: &str =
    r#"{"model":"m","input":"hi","reference_audio":"QQ==","reference_text":"t","seed":7}"#;

fn raw(voices: &[GufoSpeechText]) -> GufoSpeechConditioning {
    GufoSpeechConditioning {
        voices: voices.as_ptr(),
        voice_count: voices.len(),
        default_voice: GufoSpeechText::new(b"voice-clone"),
        unconditioned: 0,
        require_voice: 0,
        reference_presets: 1,
        reference_audio: REQUIRED,
        instructions: 1,
    }
}

fn abi(
    body: &str,
    conditioning: &GufoSpeechConditioning,
    host: &GufoSpeechHost,
    calls: &mut Calls,
) -> (GufoSpeechDecode, GufoSpeechOptions) {
    let mut options = defaults();
    // SAFETY: every pointer is valid for the call.
    let status = unsafe {
        gufo_speech_decode(
            body.as_ptr(),
            body.len(),
            conditioning,
            &mut options,
            host,
            (calls as *mut Calls).cast(),
        )
    };
    (status, options)
}

#[test]
fn abi_accepts_and_writes_options() {
    let mut calls = Calls::default();
    let (status, options) = abi(BODY, &raw(texts(&["voice-clone"])), &HOST, &mut calls);
    assert_eq!(status, GufoSpeechDecode::Accepted);
    assert_eq!(calls.calls, ["serves_model", "preset", "reference_audio", "accept"]);
    assert_eq!((options.seed, options.sample), (7, 1));
    let mut calls = Calls::default();
    let (status, options) =
        abi(&BODY.replace("hi", ""), &raw(texts(&["voice-clone"])), &HOST, &mut calls);
    assert_eq!(status, GufoSpeechDecode::Rejected);
    assert_eq!(
        calls.rejected,
        Some((400, "missing_input".into(), "'input' must not be empty".into()))
    );
    assert_eq!(options, defaults());
}

#[test]
fn abi_callback_failures_stop_at_once() {
    let voices = texts(&["voice-clone"]);
    for (fail, made) in [("serves_model", 1), ("preset", 2), ("reference_audio", 3), ("accept", 4)]
    {
        let mut calls = Calls { fail, ..Calls::default() };
        let (status, options) = abi(BODY, &raw(voices), &HOST, &mut calls);
        assert_eq!(status, GufoSpeechDecode::Stopped, "{fail}");
        assert_eq!(calls.calls.len(), made, "{fail}");
        assert!(calls.rejected.is_none());
        assert_eq!(options, defaults());
    }
}

#[test]
fn abi_caller_errors_are_internal() {
    let voices = texts(&["voice-clone"]);
    let internal = |body: *const u8,
                    len,
                    conditioning: *const GufoSpeechConditioning,
                    options: *mut GufoSpeechOptions,
                    host: *const GufoSpeechHost| {
        let mut calls = Calls::default();
        // SAFETY: each call passes null only where the decoder must refuse it.
        let status = unsafe {
            gufo_speech_decode(body, len, conditioning, options, host, (&raw mut calls).cast())
        };
        assert_eq!(status, GufoSpeechDecode::Internal);
    };
    let body = BODY.as_bytes();
    let mut options = defaults();
    let good = raw(voices);
    internal(std::ptr::null(), 1, &good, &mut options, &HOST);
    internal(body.as_ptr(), body.len(), std::ptr::null(), &mut options, &HOST);
    internal(body.as_ptr(), body.len(), &good, std::ptr::null_mut(), &HOST);
    internal(body.as_ptr(), body.len(), &good, &mut options, std::ptr::null());
    let mut missing = HOST;
    missing.accept = None;
    internal(body.as_ptr(), body.len(), &good, &mut options, &missing);
    let no_voices = GufoSpeechConditioning { voices: std::ptr::null(), ..raw(voices) };
    internal(body.as_ptr(), body.len(), &no_voices, &mut options, &HOST);
    let null_entry = [GufoSpeechText { data: std::ptr::null(), len: 1 }];
    internal(body.as_ptr(), body.len(), &raw(&null_entry), &mut options, &HOST);
    let null_default = GufoSpeechConditioning {
        default_voice: GufoSpeechText { data: std::ptr::null(), len: 1 },
        ..raw(voices)
    };
    internal(body.as_ptr(), body.len(), &null_default, &mut options, &HOST);
    for (reference_audio, instructions) in [(3, 1), (2, 3)] {
        let mode = GufoSpeechConditioning { reference_audio, instructions, ..raw(voices) };
        internal(body.as_ptr(), body.len(), &mode, &mut options, &HOST);
    }
    assert_eq!(options, defaults());
    // A null error message with a nonzero length.
    let mut calls = Calls { null_out: true, ..Calls::default() };
    let (status, _) = abi(BODY, &raw(voices), &HOST, &mut calls);
    assert_eq!(
        (status, calls.calls.as_slice()),
        (GufoSpeechDecode::Internal, &["serves_model", "preset", "reference_audio"][..])
    );
}

#[test]
fn voice_blending_validates_components_and_presets() {
    assert_eq!(
        outcome(r#"{"model":"m","input":"hi","voice":"ryan:0.7+vivian:0.3"}"#, &custom()),
        "hi|ryan:0.7+vivian:0.3|||"
    );
    assert_eq!(
        outcome(r#"{"model":"m","input":"hi","voice":"ryan+vivian"}"#, &custom()),
        "hi|ryan+vivian|||"
    );
    assert_eq!(
        outcome(r#"{"model":"m","input":"hi","voice":"it:0.7+emb:0.3"}"#, &base()),
        "hi|it:0.7+emb:0.3|||"
    );
    for bad in [
        r#"{"model":"m","input":"hi","voice":"ryan:0+vivian:1"}"#,
        r#"{"model":"m","input":"hi","voice":"ryan:-0.5+vivian:1"}"#,
        r#"{"model":"m","input":"hi","voice":"ryan:nan+vivian:1"}"#,
        r#"{"model":"m","input":"hi","voice":"ryan:+vivian"}"#,
        r#"{"model":"m","input":"hi","voice":"ryan+unknown"}"#,
        r#"{"model":"m","input":"hi","voice":"ryan+"}"#,
    ] {
        assert_eq!(outcome(bad, &custom()), "invalid_voice", "{bad}");
    }
    // Mixing a preset and non-preset in Base is rejected, as is blending the
    // unconditioned placeholder "voice-clone".
    assert_eq!(
        outcome(r#"{"model":"m","input":"hi","voice":"it+voice-clone"}"#, &base()),
        "invalid_voice"
    );
    assert_eq!(
        outcome(r#"{"model":"m","input":"hi","voice":"voice-clone+voice-clone"}"#, &base()),
        "invalid_voice"
    );
    // Preset blend rejects per-request reference_audio just like a single preset.
    assert_eq!(
        outcome(r#"{"model":"m","input":"hi","voice":"it+emb","reference_audio":"ok"}"#, &base()),
        "unsupported_field"
    );
}
