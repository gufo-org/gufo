//! Decoder tests through a fake host, and the C ABI.
#![allow(unsafe_code)]

use super::*;
use crate::options::{json_frame, json_unsigned};
use gufo_json::{Limits, parse_value};

/// Maps "alias" to the root model; seconds "1" and "5" have frames.
#[derive(Default)]
struct Fake {
    calls: Vec<String>,
    accepted: Option<String>,
    fail: Option<&'static str>,
}

impl Fake {
    fn call(&mut self, name: &str, bytes: &[u8]) -> Outcome<()> {
        self.calls
            .push(format!("{name} {}", String::from_utf8_lossy(bytes)));
        match self.fail == Some(name) {
            true => Err(Failure::Stopped),
            false => Ok(()),
        }
    }
}

impl Host for Fake {
    fn normalize_model(&mut self, name: &[u8]) -> Outcome<bool> {
        self.call("normalize", name)?;
        Ok(name == b"alias")
    }

    fn duration_frames(&mut self, seconds: &[u8]) -> Outcome<Result<i32, Vec<u8>>> {
        self.call("duration", seconds)?;
        Ok(match seconds {
            b"1" => Ok(22),
            b"5" => Ok(121),
            _ => Err(b"bad seconds \xff".to_vec()),
        })
    }

    fn accept(&mut self, a: &GufoVideoAccepted) -> Outcome<()> {
        self.call("accept", b"")?;
        // SAFETY: the decoder lends valid ranges during the call.
        let text =
            |t: GufoVideoText| String::from_utf8_lossy(unsafe { t.get() }.unwrap()).into_owned();
        let keyframe = |source: u8, t: GufoVideoText| match source {
            0 => "None".to_string(),
            // SAFETY: as above.
            1 => format!("Upload({:?})", unsafe { t.get() }.unwrap()),
            // SAFETY: as above.
            2 => format!("DataUrl({:?})", unsafe { t.get() }.unwrap()),
            _ => "Invalid".to_string(),
        };
        let optional = |n: i32| {
            if n < 0 {
                "None".to_string()
            } else {
                format!("Some({n})")
            }
        };
        self.accepted = Some(format!(
            "{} {} {} {} {} {} seed={} d={} f={} s={} {} {}",
            text(a.model),
            text(a.prompt),
            text(a.size),
            text(a.seconds),
            text(a.preset),
            text(a.output_format),
            a.seed,
            a.duration_frames,
            optional(a.frames),
            optional(a.selected_frame),
            keyframe(a.first_frame_source, a.first_frame),
            keyframe(a.last_frame_source, a.last_frame)
        ));
        Ok(())
    }
}

/// The rejection as "status code message", or what was accepted.
fn run(content_type: &[u8], body: &[u8], fake: &mut Fake) -> String {
    match decode(content_type, body, fake) {
        Ok(()) => fake.accepted.clone().unwrap_or_default(),
        Err(Failure::Rejected(status, code, message)) => {
            format!("{status} {code} {}", String::from_utf8_lossy(&message))
        }
        Err(failure) => format!("{failure:?}"),
    }
}

fn json(body: &str) -> String {
    run(b"application/json", body.as_bytes(), &mut Fake::default())
}

/// A body with model, prompt and seconds before `members`.
fn with(members: &str) -> String {
    json(&format!(
        r#"{{"model":"minimax-h3","prompt":"p","seconds":"1"{members}}}"#
    ))
}

const TYPE: &[u8] = b"multipart/form-data; boundary=b";

fn form(parts: &[(&str, &[u8], bool)]) -> Vec<u8> {
    let mut out = Vec::new();
    for (name, content, file) in parts {
        out.extend_from_slice(b"--b\r\nContent-Disposition: form-data; name=\"");
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(if *file {
            b"\"; filename=\"f\"\r\n\r\n"
        } else {
            b"\"\r\n\r\n"
        });
        out.extend_from_slice(content);
        out.extend_from_slice(b"\r\n");
    }
    out.extend_from_slice(b"--b--\r\n");
    out
}

fn multipart(parts: &[(&str, &[u8], bool)]) -> String {
    let mut base = vec![
        ("model", &b"minimax-h3"[..], false),
        ("prompt", b"p", false),
    ];
    base.push(("seconds", b"1", false));
    base.extend_from_slice(parts);
    run(TYPE, &form(&base), &mut Fake::default())
}

#[test]
fn media_types() {
    let body = r#"{"model":"minimax-h3","prompt":"p","seconds":"1"}"#.as_bytes();
    let ok =
        |content_type: &[u8]| !run(content_type, body, &mut Fake::default()).starts_with("415");
    // Each C isspace byte trims; 0xA0 does not; case folds in ASCII only.
    for space in [b' ', b'\t', b'\n', 0x0b, 0x0c, b'\r'] {
        assert!(ok(&[&[space][..], b"application/json", &[space]].concat()));
    }
    assert!(ok(b""));
    assert!(ok(b" Application/JSON ; charset=utf-8"));
    assert!(!ok(b"\xa0application/json"));
    assert!(!ok("applicati\u{f6}n/json".as_bytes()));
    assert!(!ok(b"application/jsonx"));
    assert!(!ok(b" "));
    assert_eq!(
        run(b"text/plain", body, &mut Fake::default()),
        "415 unsupported_media_type video requests must use application/json or multipart/form-data"
    );
    assert_eq!(json("{"), "400 parse_error request body must be valid JSON");
    assert_eq!(
        json("[]"),
        "400 invalid_body request body must be a JSON object"
    );
}

#[test]
fn numbers() {
    let value = |text: &str| parse_value(text.as_bytes(), Limits::NONE).unwrap();
    assert_eq!(json_unsigned(&value("-0")), Some(0));
    assert_eq!(
        json_unsigned(&value("9007199254740991")),
        Some(9007199254740991)
    );
    assert_eq!(json_unsigned(&value("9007199254740992")), None);
    assert_eq!(json_unsigned(&value("1.5")), None);
    assert_eq!(json_unsigned(&value("-1")), None);
    assert_eq!(json_unsigned(&value("\"1\"")), None);
    assert_eq!(json_frame(&value("2147483647")), Some(i32::MAX));
    assert_eq!(json_frame(&value("2147483648")), None);
    // Numeric seconds are written canonically.
    let seconds = |text: &str| {
        let mut fake = Fake::default();
        let body = format!(r#"{{"model":"minimax-h3","prompt":"p","seconds":{text}}}"#);
        run(b"", body.as_bytes(), &mut fake);
        fake.calls[1].clone()
    };
    assert_eq!(seconds("1.0"), "duration 1");
    assert_eq!(seconds("1e0"), "duration 1");
    assert_eq!(seconds("5.50"), "duration 5.5");
    assert_eq!(seconds("-0"), "duration -0");
    assert_eq!(seconds("1e21"), "duration 1e+21");
    // Other types read as "".
    assert_eq!(
        json(r#"{"model":"minimax-h3","prompt":"p","seconds":true}"#),
        "400 missing_required_parameter 'model', 'prompt', and 'seconds' are required"
    );
}

#[test]
fn members_and_defaults() {
    assert_eq!(
        with(""),
        "minimax-h3 p 512x512 1 exact mp4 seed=42 d=22 f=None s=None None None"
    );
    assert_eq!(
        json(r#"{"model":"alias","prompt":"p","seconds":"5","size":"1344x768"}"#),
        "minimax-h3 p 1344x768 5 exact-1344x768 mp4 seed=42 d=121 f=None s=None None None"
    );
    assert_eq!(
        json(
            r#"{"model":"minimax-h3-dev","prompt":"p","seconds":"1","gufo":{"preset":"dev","frames":22,"selected_frame":3,"seed":-0,"output_format":"ppm"}}"#
        ),
        "minimax-h3-dev p 512x512 1 dev ppm seed=0 d=22 f=Some(22) s=Some(3) None None"
    );
    assert_eq!(
        json(r#"{"model":"minimax-h3-turbo","prompt":"p","seconds":"1"}"#),
        "400 invalid_model unsupported video model"
    );
    let mismatch =
        r#"{"model":"minimax-h3-fast","prompt":"p","seconds":"1","gufo":{"preset":"exact"}}"#;
    assert_eq!(
        json(mismatch),
        "400 preset_model_mismatch model alias and 'gufo.preset' must select the same preset"
    );
    assert_eq!(
        with(r#","gufo":{"steps":1}"#),
        "400 invalid_strix_options 'gufo' must contain only supported video options"
    );
    assert_eq!(
        with(r#","gufo":{"seed":1.5}"#).split(' ').nth(1),
        Some("invalid_seed")
    );
    assert_eq!(
        with(r#","gufo":{"frames":-1}"#).split(' ').nth(1),
        Some("invalid_frames")
    );
    assert_eq!(
        with(r#","gufo":{"output_format":1}"#).split(' ').nth(1),
        Some("invalid_output_format")
    );
    assert_eq!(
        with(r#","gufo":{"preset":null}"#).split(' ').nth(1),
        Some("invalid_preset")
    );
    assert_eq!(
        with(r#","gufo":{"selected_frame":2147483648}"#)
            .split(' ')
            .nth(1),
        Some("invalid_selected_frame")
    );
    // Keyframes are classified, not loaded.
    assert!(
        with(r#","first_frame":"data:x","last_frame":null"#)
            .ends_with("DataUrl([100, 97, 116, 97, 58, 120]) Invalid")
    );
    assert!(with(r#","last_frame":"http://x""#).ends_with("None Invalid"));
}

#[test]
fn check_order() {
    // Conditioning before the type checks.
    assert_eq!(
        json(r#"{"model":1,"references":null}"#),
        "400 unsupported_input_reference ordered-reference conditioning is not supported"
    );
    assert_eq!(
        json(r#"{"model":"m","prompt":"p","size":5}"#),
        "400 invalid_parameter_type 'model', 'prompt', and optional 'size' must be strings"
    );
    // normalize_model before the required check, duration_frames before the
    // model check, `gufo` before the mismatch check.
    let mut fake = Fake::default();
    let missing = run(b"", br#"{"model":"","prompt":"p"}"#, &mut fake);
    assert_eq!(
        missing,
        "400 missing_required_parameter 'model', 'prompt', and 'seconds' are required"
    );
    assert_eq!(fake.calls, ["normalize "]);
    let mut fake = Fake::default();
    let seconds = run(
        b"",
        br#"{"model":"nope","prompt":"p","seconds":"2"}"#,
        &mut fake,
    );
    assert_eq!(seconds, "400 invalid_seconds bad seconds \u{fffd}");
    let mut fake = Fake::default();
    let model = run(
        b"",
        br#"{"model":"nope","prompt":"p","seconds":"1","gufo":[]}"#,
        &mut fake,
    );
    assert_eq!(model, "400 invalid_model unsupported video model");
    assert_eq!(fake.calls, ["normalize nope", "duration 1"]);
    let gufo = r#"{"model":"minimax-h3-fast","prompt":"p","seconds":"1","gufo":{"preset":"exact","seed":-1}}"#;
    assert_eq!(json(gufo).split(' ').nth(1), Some("invalid_seed"));
}

#[test]
fn callbacks() {
    for (step, calls) in [("normalize", 1), ("duration", 2), ("accept", 3)] {
        let mut fake = Fake {
            fail: Some(step),
            ..Fake::default()
        };
        let body = br#"{"model":"alias","prompt":"p","seconds":"1"}"#;
        assert_eq!(run(b"", body, &mut fake), "Stopped");
        assert_eq!(fake.calls.len(), calls);
        assert!(fake.accepted.is_none());
    }
    // A rejection never reaches accept.
    let mut fake = Fake::default();
    run(
        b"",
        br#"{"model":"alias","prompt":"p","seconds":"1","gufo":1}"#,
        &mut fake,
    );
    assert_eq!(fake.calls, ["normalize alias", "duration 1"]);
}

#[test]
fn forms() {
    let invalid = "400 invalid_multipart_form multipart ";
    assert_eq!(
        multipart(&[("gufo", b"[1]", false)]),
        format!("{invalid}'gufo' field must contain a JSON object")
    );
    for bad in [&b"{"[..], b"\xff", b""] {
        assert_eq!(
            multipart(&[("gufo", bad, false)]),
            format!("{invalid}'gufo' field must contain valid JSON")
        );
    }
    // A file part reads as "", so not an object.
    assert_eq!(
        multipart(&[("gufo", b"{}", true)]),
        "400 invalid_strix_options 'gufo' must contain only supported video options"
    );
    assert!(multipart(&[("gufo", br#"{"seed":3}"#, false)]).contains("seed=3"));
    // Keyframe uploads keep their bytes; other file parts read as "".
    assert!(
        multipart(&[
            ("first_frame", b"\x89PNG", true),
            ("last_frame", b"data:", false)
        ])
        .ends_with("Upload([137, 80, 78, 71]) DataUrl([100, 97, 116, 97, 58])")
    );
    assert!(
        multipart(&[("first_frame", b"data:", true)])
            .ends_with("Upload([100, 97, 116, 97, 58]) None")
    );
    let prompt_file = form(&[("model", b"minimax-h3", false), ("prompt", b"p", true)]);
    assert!(run(TYPE, &prompt_file, &mut Fake::default()).contains("missing_required_parameter"));
    // Form text is bytes.
    let mut fake = Fake::default();
    let latin = form(&[
        ("model", b"minimax-h3", false),
        ("prompt", b"caf\xe9", false),
        ("seconds", b"1", false),
    ]);
    decode(TYPE, &latin, &mut fake).unwrap();
    assert!(
        fake.accepted
            .unwrap()
            .starts_with("minimax-h3 caf\u{fffd} ")
    );
    // Each multipart failure.
    let parts: Vec<_> = (0..17).map(|i| format!("f{i}")).collect();
    let many: Vec<_> = parts
        .iter()
        .map(|name| (name.as_str(), &b"x"[..], false))
        .collect();
    assert_eq!(
        run(TYPE, &form(&many[..16]), &mut Fake::default())
            .split(' ')
            .nth(1),
        Some("invalid_parameter_type")
    );
    assert_eq!(
        run(TYPE, &form(&many), &mut Fake::default()),
        format!("{invalid}video request contains too many fields")
    );
    let repeated = form(&[("a", b"1", false), ("a", b"2", false)]);
    assert_eq!(
        run(TYPE, &repeated, &mut Fake::default()),
        format!("{invalid}video request repeats a field")
    );
    let body = form(&[("a", b"1", false)]);
    let boundary = run(b"multipart/form-data", &body, &mut Fake::default());
    assert_eq!(
        boundary,
        format!("{invalid}video request has an invalid boundary")
    );
    let open = run(TYPE, &body[..body.len() - 9], &mut Fake::default());
    assert_eq!(
        open,
        "400 invalid_multipart_form multipart body has no closing boundary"
    );
}

#[test]
fn borrowed_without_copies() {
    let upload = b"\x89PNG upload bytes";
    let body = form(&[
        ("model", b"minimax-h3", false),
        ("first_frame", upload, true),
    ]);
    let fields = form::read(TYPE, &body).unwrap().unwrap();
    let Some(form::Item::Upload(bytes)) = form::Fields::Form(&fields).find("first_frame") else {
        panic!("upload");
    };
    assert!(body.as_ptr_range().contains(&bytes.as_ptr()));
    let Some(form::Item::Text(model)) = form::Fields::Form(&fields).find("model") else {
        panic!("text");
    };
    assert!(body.as_ptr_range().contains(&model.as_ptr()));
}

// The C ABI: null pointers and callbacks, and what crosses it.
unsafe extern "C" fn normalize(_: *mut c_void, _: *const u8, _: usize) -> c_int {
    1
}
unsafe extern "C" fn duration(
    _: *mut c_void,
    seconds: *const u8,
    len: usize,
    frames: *mut i32,
    error: *mut GufoVideoText,
) -> c_int {
    // SAFETY: the decoder passes readable seconds and writable outputs.
    unsafe {
        if std::slice::from_raw_parts(seconds, len) == b"1" {
            *frames = 22;
            return 0;
        }
        *error = GufoVideoText::new(b"no such duration");
    }
    1
}
unsafe extern "C" fn accept(context: *mut c_void, accepted: *const GufoVideoAccepted) -> c_int {
    // SAFETY: the context is the test's `String`; `accepted` is valid.
    unsafe {
        let accepted = &*accepted;
        let model = accepted.model.get().unwrap();
        *context.cast::<String>() = format!(
            "{} {} {} {} {}",
            String::from_utf8_lossy(model),
            accepted.frames,
            accepted.selected_frame,
            accepted.first_frame_source,
            accepted.first_frame.len
        );
    }
    0
}
unsafe extern "C" fn reject(
    context: *mut c_void,
    status: i32,
    code: *const u8,
    code_len: usize,
    message: *const u8,
    len: usize,
) {
    // SAFETY: the context is the test's `String`; the ranges are readable.
    unsafe {
        let code = std::slice::from_raw_parts(code, code_len);
        let message = std::slice::from_raw_parts(message, len);
        *context.cast::<String>() = format!(
            "{status} {} {}",
            String::from_utf8_lossy(code),
            String::from_utf8_lossy(message)
        );
    }
}

const HOST: GufoVideoHost = GufoVideoHost {
    normalize_model: Some(normalize),
    duration_frames: Some(duration),
    accept: Some(accept),
    reject: Some(reject),
};

fn abi(request: &GufoVideoRequest, host: &GufoVideoHost) -> (GufoVideoDecode, String) {
    let mut out = String::new();
    // SAFETY: every pointer is valid for the call.
    let status = unsafe { gufo_video_decode(request, host, (&raw mut out).cast()) };
    (status, out)
}

#[test]
fn c_abi() {
    let request = |body: &'static [u8]| GufoVideoRequest {
        content_type: GufoVideoText::new(b""),
        body: GufoVideoText::new(body),
    };
    let body = br#"{"model":"x","prompt":"p","seconds":"1","first_frame":"data:a"}"#;
    assert_eq!(
        abi(&request(body), &HOST),
        (GufoVideoDecode::Accepted, "minimax-h3 -1 -1 2 6".into())
    );
    let rejected = abi(
        &request(br#"{"model":"x","prompt":"p","seconds":"2"}"#),
        &HOST,
    );
    assert_eq!(
        rejected,
        (
            GufoVideoDecode::Rejected,
            "400 invalid_seconds no such duration".into()
        )
    );
    // SAFETY: null is the case under test.
    let null = |request, host| unsafe { gufo_video_decode(request, host, std::ptr::null_mut()) };
    assert_eq!(null(std::ptr::null(), &HOST), GufoVideoDecode::Internal);
    assert_eq!(
        null(&request(body), std::ptr::null()),
        GufoVideoDecode::Internal
    );
    // A missing callback fails before any call, even for a body it rejects.
    let missing = GufoVideoHost {
        accept: None,
        ..HOST
    };
    let rejected = br#"{"model":"x","prompt":"p","seconds":"2"}"#;
    assert_eq!(
        abi(&request(rejected), &missing),
        (GufoVideoDecode::Internal, String::new())
    );
    let dangling = GufoVideoRequest {
        content_type: GufoVideoText {
            data: std::ptr::null(),
            len: 1,
        },
        body: GufoVideoText::new(body),
    };
    assert_eq!(abi(&dangling, &HOST).0, GufoVideoDecode::Internal);
}
