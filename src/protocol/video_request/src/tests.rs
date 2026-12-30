//! Decoder tests through a fake host.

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
        self.calls.push(format!("{name} {}", String::from_utf8_lossy(bytes)));
        match self.fail == Some(name) {
            true => Err(Failure::Stopped),
            false => Ok(()),
        }
    }
}

impl Host for Fake {
    fn is_alias(&mut self, name: &[u8]) -> Outcome<bool> {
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

    fn accept(&mut self, a: &Accepted<'_>) -> Outcome<()> {
        self.call("accept", b"")?;
        let text = |t: &[u8]| String::from_utf8_lossy(t).into_owned();
        self.accepted = Some(format!(
            "{} {} {} {} {} {} seed={} d={} f={:?} s={:?} {:?} {:?}{}{}{}",
            text(a.model),
            text(a.prompt),
            text(a.size),
            text(a.seconds),
            text(a.preset),
            text(a.output_format),
            a.seed,
            a.duration_frames.map_or("none".to_owned(), |frames| frames.to_string()),
            a.frames,
            a.selected_frame,
            a.first_frame,
            a.last_frame,
            a.steps.map(|steps| format!(" steps={steps}")).unwrap_or_default(),
            match a.aspect_ratio {
                b"" => String::new(),
                ratio => format!(" ratio={}", text(ratio)),
            },
            match &a.references[..] {
                [] => String::new(),
                references => format!(" references={references:?}"),
            }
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
    json(&format!(r#"{{"model":"minimax-h3","prompt":"p","seconds":"1"{members}}}"#))
}

const TYPE: &[u8] = b"multipart/form-data; boundary=b";

fn form(parts: &[(&str, &[u8], bool)]) -> Vec<u8> {
    let mut out = Vec::new();
    for (name, content, file) in parts {
        out.extend_from_slice(b"--b\r\nContent-Disposition: form-data; name=\"");
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(if *file { b"\"; filename=\"f\"\r\n\r\n" } else { b"\"\r\n\r\n" });
        out.extend_from_slice(content);
        out.extend_from_slice(b"\r\n");
    }
    out.extend_from_slice(b"--b--\r\n");
    out
}

fn multipart(parts: &[(&str, &[u8], bool)]) -> String {
    let mut base = vec![("model", &b"minimax-h3"[..], false), ("prompt", b"p", false)];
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
    assert_eq!(json("[]"), "400 invalid_body request body must be a JSON object");
}

#[test]
fn numbers() {
    let value = |text: &str| parse_value(text.as_bytes(), Limits::NONE).unwrap();
    assert_eq!(json_unsigned(&value("-0")), Some(0));
    assert_eq!(json_unsigned(&value("9007199254740991")), Some(9007199254740991));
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
    assert_eq!(with(""), "minimax-h3 p 512x512 1 exact mp4 seed=42 d=22 f=None s=None None None");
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
        json(r#"{"model":"minimax-h3-quick","prompt":"p","seconds":"1"}"#),
        "400 invalid_model unsupported video model"
    );
    for (model, size, preset) in [
        ("minimax-h3-turbo", "512x512", "turbo"),
        ("minimax-h3-turbo-544", "960x544", "turbo-960x544"),
        ("minimax-h3-turbo-fullres", "1344x768", "turbo-1344x768"),
    ] {
        let body = format!(
            r#"{{"model":"{model}","prompt":"p","seconds":"5","size":"{size}","gufo":{{"steps":4}}}}"#
        );
        assert_eq!(
            json(&body),
            format!(
                "{model} p {size} 5 {preset} mp4 seed=42 d=121 f=None s=None None None steps=4"
            )
        );
    }
    // The size alone selects the Turbo preset, as no other one makes it.
    assert_eq!(
        json(r#"{"model":"minimax-h3","prompt":"p","seconds":"5","size":"960x544"}"#),
        "minimax-h3 p 960x544 5 turbo-960x544 mp4 seed=42 d=121 f=None s=None None None"
    );
    let mismatch =
        r#"{"model":"minimax-h3-fast","prompt":"p","seconds":"1","gufo":{"preset":"exact"}}"#;
    assert_eq!(
        json(mismatch),
        "400 preset_model_mismatch model alias and 'gufo.preset' must select the same preset"
    );
    assert_eq!(
        with(r#","gufo":{"evaluations":4}"#),
        "400 invalid_strix_options 'gufo' must contain only supported video options"
    );
    for steps in ["1", "101", "-2", "2.5", "\"4\"", "null"] {
        assert_eq!(
            with(&format!(r#","gufo":{{"steps":{steps}}}"#)),
            "400 invalid_steps 'gufo.steps' must be an integer between 2 and 100"
        );
    }
    assert_eq!(with(r#","gufo":{"seed":1.5}"#).split(' ').nth(1), Some("invalid_seed"));
    assert_eq!(with(r#","gufo":{"frames":-1}"#).split(' ').nth(1), Some("invalid_frames"));
    assert_eq!(
        with(r#","gufo":{"output_format":1}"#).split(' ').nth(1),
        Some("invalid_output_format")
    );
    assert_eq!(with(r#","gufo":{"preset":null}"#).split(' ').nth(1), Some("invalid_preset"));
    assert_eq!(
        with(r#","gufo":{"selected_frame":2147483648}"#).split(' ').nth(1),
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
fn aspect_ratios() {
    for ratio in ["21:9", "16:9", "4:3", "1:1", "3:4", "9:16", "4:1", "1:4", "007:4"] {
        let accepted = with(&format!(r#","gufo":{{"aspect_ratio":"{ratio}"}}"#));
        assert!(accepted.ends_with(&format!(" ratio={ratio}")), "{accepted}");
    }
    let message = "400 invalid_aspect_ratio 'gufo.aspect_ratio' must be a ratio like '16:9', \
                   from 1:4 to 4:1";
    for ratio in [
        "\"\"",
        "\"16\"",
        "\"16:\"",
        "\":9\"",
        "\"16:9:1\"",
        "\"+16:9\"",
        "\"0:1\"",
        "\"5:1\"",
        "\"1:5\"",
        "\"16x9\"",
        "\"99999:1\"",
        "\" 16:9\"",
        "1.78",
        "null",
    ] {
        assert_eq!(with(&format!(r#","gufo":{{"aspect_ratio":{ratio}}}"#)), message, "{ratio}");
    }
    assert_eq!(
        with(r#","first_frame":"data:x","gufo":{"aspect_ratio":"16:9"}"#),
        "400 invalid_aspect_ratio the keyframes set the aspect ratio; leave 'gufo.aspect_ratio' out"
    );
}

#[test]
fn references() {
    // In order, classified and not loaded.
    assert!(with(r#","references":["data:x","http://x",1]"#).ends_with(
        "None None references=[DataUrl([100, 97, 116, 97, 58, 120]), Invalid, Invalid]"
    ));
    assert!(with(r#","references":[]"#).ends_with("None None"));
    for value in ["null", "\"data:x\"", "{}"] {
        assert_eq!(
            with(&format!(r#","references":{value}"#)),
            "400 invalid_references 'references' must be an array of base64 data URLs"
        );
    }
    let many = |count: usize| {
        let urls = vec!["\"data:x\""; count].join(",");
        with(&format!(r#","references":[{urls}]"#))
    };
    assert_eq!(many(12).matches("DataUrl").count(), 12);
    let message = "400 invalid_references 'references' can have at most 12 files";
    assert_eq!(many(13), message);
    // The parts of a form, which may repeat this name alone.
    let part = ("references", &b"A"[..], true);
    assert!(
        multipart(&[part, ("references", b"B", true), ("references", b"data:x", false)])
            .ends_with("[Upload([65]), Upload([66]), DataUrl([100, 97, 116, 97, 58, 120])]")
    );
    assert_eq!(multipart(&[part; 12]).matches("Upload").count(), 12);
    assert_eq!(multipart(&[part; 13]), message);
    let keyframe = "400 invalid_references 'references' can't be combined with 'first_frame' or \
                    'last_frame'";
    assert_eq!(with(r#","last_frame":"data:x","references":["data:x"]"#), keyframe);
    assert_eq!(multipart(&[part, ("first_frame", b"A", true)]), keyframe);
}

#[test]
fn references_can_give_the_length() {
    let ask = |members: &str| json(&format!(r#"{{"model":"minimax-h3","prompt":"p"{members}}}"#));
    for members in [r#","references":["data:x"]"#, r#","seconds":null,"references":["data:x"]"#] {
        let accepted = ask(members);
        assert!(
            accepted.starts_with("minimax-h3 p 512x512  exact mp4 seed=42 d=none"),
            "{accepted}"
        );
    }
    let missing = "400 missing_required_parameter 'model', 'prompt', and 'seconds' are required";
    for members in [
        "",
        r#","references":[]"#,
        r#","seconds":"","references":["data:x"]"#,
        r#","seconds":true,"references":["data:x"]"#,
        r#","first_frame":"data:x""#,
    ] {
        assert_eq!(ask(members), missing, "{members}");
    }
}

#[test]
fn check_order() {
    // Conditioning before the type checks.
    assert_eq!(
        json(r#"{"model":1,"input_reference":null}"#),
        "400 unsupported_input_reference use 'first_frame', 'last_frame' or 'references' instead \
         of 'input_reference'"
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
    let seconds = run(b"", br#"{"model":"nope","prompt":"p","seconds":"2"}"#, &mut fake);
    assert_eq!(seconds, "400 invalid_seconds bad seconds \u{fffd}");
    let mut fake = Fake::default();
    let model = run(b"", br#"{"model":"nope","prompt":"p","seconds":"1","gufo":[]}"#, &mut fake);
    assert_eq!(model, "400 invalid_model unsupported video model");
    assert_eq!(fake.calls, ["normalize nope", "duration 1"]);
    let gufo = r#"{"model":"minimax-h3-fast","prompt":"p","seconds":"1","gufo":{"preset":"exact","seed":-1}}"#;
    assert_eq!(json(gufo).split(' ').nth(1), Some("invalid_seed"));
}

#[test]
fn callbacks() {
    for (step, calls) in [("normalize", 1), ("duration", 2), ("accept", 3)] {
        let mut fake = Fake { fail: Some(step), ..Fake::default() };
        let body = br#"{"model":"alias","prompt":"p","seconds":"1"}"#;
        assert_eq!(run(b"", body, &mut fake), "Stopped");
        assert_eq!(fake.calls.len(), calls);
        assert!(fake.accepted.is_none());
    }
    // A rejection never reaches accept.
    let mut fake = Fake::default();
    run(b"", br#"{"model":"alias","prompt":"p","seconds":"1","gufo":1}"#, &mut fake);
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
        multipart(&[("first_frame", b"\x89PNG", true), ("last_frame", b"data:", false)])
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
    assert!(fake.accepted.unwrap().starts_with("minimax-h3 caf\u{fffd} "));
    // Each multipart failure.
    let parts: Vec<_> = (0..17).map(|i| format!("f{i}")).collect();
    let many: Vec<_> = parts.iter().map(|name| (name.as_str(), &b"x"[..], false)).collect();
    assert_eq!(
        run(TYPE, &form(&many[..16]), &mut Fake::default()).split(' ').nth(1),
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
    assert_eq!(boundary, format!("{invalid}video request has an invalid boundary"));
    let open = run(TYPE, &body[..body.len() - 9], &mut Fake::default());
    assert_eq!(open, "400 invalid_multipart_form multipart body has no closing boundary");
}

#[test]
fn borrowed_without_copies() {
    let upload = b"\x89PNG upload bytes";
    let body = form(&[("model", b"minimax-h3", false), ("first_frame", upload, true)]);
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
