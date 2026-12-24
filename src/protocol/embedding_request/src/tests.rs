//! What the C++ differential test (tests/serving/api/embedding_request_test.cpp)
//! reaches poorly: audio sniffing, marker splitting, number edges and failures
//! of the server's side.

use super::*;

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
        self.events.push(format!("{kind:?}:{}", String::from_utf8_lossy(value)));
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
    for group in bytes.as_chunks::<3>().0 {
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
        // Whole lines, whatever line endings the checkout has.
        let define = format!("#define GUFO_EMBEDDING_MAX_{name} {limit}");
        assert!(header.lines().any(|line| line.trim_end() == define), "{define}");
    }
}

#[test]
fn an_empty_model_selects_the_loaded_model() {
    assert!(run(r#"{"model":"","input":"a"}"#, "").0.is_ok());
    assert_eq!(rejection(r#"{"model":"x","input":"a"}"#).0, "model_not_found");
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
    assert_eq!(parts(&format!("{m}{m}"), 2), "JpegBase64:iVBO|JpegBase64:iVBO");
    assert_eq!(
        parts(&format!("a{m}b{m}c"), 2),
        "Text:a|JpegBase64:iVBO|Text:b|JpegBase64:iVBO|Text:c"
    );
    assert_eq!(parts(&format!("{m}x"), 1), "JpegBase64:iVBO|Text:x");
    assert_eq!(parts("plain", 0), "Text:plain");
    // A marker spelled across two markers' worth of text still counts once.
    assert_eq!(parts("<__media<__media__>__>", 1), "Text:<__media|JpegBase64:iVBO|Text:__>");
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
    // The `as_size` value edges are in gufo_json::access.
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
    assert_eq!(events(&requested, ""), "input|Text:Q: |Text:x|input|Text:Q: |Image:u");
    // An empty requested name turns the default off.
    let none = media.replacen('{', r#"{"prompt_name":"","#, 1);
    assert_eq!(events(&none, "q"), "input|Text:x|input|Image:u");
    assert_eq!(
        rejection(r#"{"input":"x","prompt_name":"z"}"#),
        ("invalid_prompt_name", "unknown prompt_name 'z'".into())
    );
}

/// Fails one of its calls and counts them all.
struct Failing {
    fail: &'static str,
    calls: Vec<&'static str>,
}

impl Failing {
    fn call<T>(&mut self, name: &'static str, value: T) -> Outcome<T> {
        self.calls.push(name);
        if self.fail == name { Err(Failure::Stopped) } else { Ok(value) }
    }
}

impl Host for Failing {
    fn serves_model(&mut self, _: &str) -> Outcome<bool> {
        self.call("serves", true)
    }
    fn prompt(&mut self, _: &[u8]) -> Outcome<Option<Vec<u8>>> {
        self.call("prompt", Some(b"P: ".to_vec()))
    }
    fn input(&mut self) -> Outcome<()> {
        self.call("input", ())
    }
    fn part(&mut self, _: GufoEmbeddingPart, _: &[u8]) -> Outcome<()> {
        self.call("part", ())
    }
}

#[test]
fn a_failed_call_stops_at_once() {
    let body = br#"{"model":"m","prompt_name":"p","input":["a","b"]}"#;
    let order = ["serves", "prompt", "input", "part"];
    for (index, fail) in order.into_iter().enumerate() {
        let mut host = Failing { fail, calls: Vec::new() };
        let result = decode(body, b"", GufoEmbeddingOptions::default(), &mut host);
        assert!(matches!(result, Err(Failure::Stopped)), "{fail}: {result:?}");
        assert_eq!(host.calls, order[..=index]);
    }
}

#[test]
fn rejections_emit_nothing() {
    let body = br#"{"model":"m","input":["a"],"dimensions":127}"#;
    let mut host = Failing { fail: "", calls: Vec::new() };
    let result = decode(body, b"", GufoEmbeddingOptions::default(), &mut host);
    let Err(Failure::Rejected(rejection)) = result else { panic!("{result:?}") };
    assert_eq!((rejection.status, rejection.code), (400, "invalid_dimensions"));
    assert_eq!(rejection.message, "'dimensions' must be one of 128, 256, 512, or 768");
    assert_eq!(host.calls, ["serves"]);
}
