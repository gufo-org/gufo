use super::*;
use gufo_json::{Numbers, dump};

fn ok(body: &str) -> HttpResult {
    HttpResult {
        transport_ok: true,
        status_code: 200,
        body: body.as_bytes().to_vec(),
        ..HttpResult::default()
    }
}

fn telemetry(json: &str) -> String {
    let value = parse_value(json.as_bytes(), Limits::NONE).unwrap();
    dump(&copy_numeric_telemetry(Some(&value)), Numbers::Canonical).unwrap()
}

#[test]
fn model_discovery() {
    let model = parse_single_model(&ok(
        r#"{"data":[{"id":"m","owned_by":"o","model_revision":"mr","gufo":{"artifact_id":"a","repository_revision":"rr"}}]}"#,
    ))
    .unwrap();
    assert_eq!(
        model,
        ModelInfo {
            id: "m".into(),
            owned_by: "o".into(),
            artifact_id: "a".into(),
            revision: "mr".into()
        }
    );
    let model =
        parse_single_model(&ok(r#"{"data":[{"id":"m","gufo":{"repository_revision":"rr"}}]}"#));
    assert_eq!(model.unwrap().revision, "rr");

    let failures = [
        (
            HttpResult { transport_code: "connection_refused".into(), ..HttpResult::default() },
            "model discovery transport failed (connection_refused)",
        ),
        (HttpResult { status_code: 503, ..ok("") }, "model discovery returned HTTP 503"),
        (ok(r#"{"x":1}"#), "malformed model discovery response: response has no data array"),
        (
            ok(r#"{"data":[{"id":"a"},{"id":"b"}]}"#),
            "expected exactly one model from GET /v1/models, found 2; start a single-model server",
        ),
        (
            ok(r#"{"data":[{"id":""}]}"#),
            "malformed model discovery response: sole model has no string id",
        ),
        (
            ok(r#"{"data":["m"]}"#),
            "malformed model discovery response: sole model has no string id",
        ),
    ];
    for (response, expected) in failures {
        assert_eq!(parse_single_model(&response).unwrap_err(), expected);
    }
    let error = parse_single_model(&ok("{")).unwrap_err();
    assert!(error.starts_with("malformed model discovery response: JSON parse error: "), "{error}");
}

#[test]
fn telemetry_keeps_numbers_and_booleans_breadth_first() {
    assert_eq!(
        telemetry(r#"{"a":{"x":1,"s":"t"},"b":2,"c":true,"d":"no","e":{"only":"strings"},"f":{}}"#),
        r#"{"b":2,"c":true,"a":{"x":1},"e":null}"#
    );
    // Objects nested deeper than 8 levels are dropped; visiting the 8th level
    // still adds its key, as null while it holds no leaf.
    let deep = r#"{"1":{"2":{"3":{"4":{"5":{"6":{"7":{"8":{"9":{"v":1}},"w":2}}}}}}}}"#;
    assert_eq!(telemetry(deep), r#"{"1":{"2":{"3":{"4":{"5":{"6":{"7":{"w":2,"8":null}}}}}}}}"#);
    assert_eq!(telemetry("[1]"), "{}");
    assert_eq!(dump(&copy_numeric_telemetry(None), Numbers::Canonical).unwrap(), "{}");
    // Numbers are written from their value, not their spelling.
    assert_eq!(telemetry(r#"{"a":1.50,"b":1e2,"c":-0.0}"#), r#"{"a":1.5,"b":100,"c":-0}"#);
}

#[test]
fn completions() {
    let parsed = parse_completion(&ok(
        r#"{"choices":[{"message":{"content":"c","reasoning_content":"r"},"finish_reason":"stop"}],"usage":{"completion_tokens":3}}"#,
    ))
    .unwrap();
    assert_eq!((parsed.content.as_str(), parsed.reasoning_content.as_str()), ("c", "r"));
    assert_eq!(parsed.finish_reason, "stop");
    assert_eq!(access::member_size(&parsed.usage, "completion_tokens"), 3);

    for (body, expected) in [
        (r#"{"choices":[]}"#, "response must contain exactly one choice"),
        (r#"{"choices":[{"message":{"content":"c"}}]}"#, "choice has no message or finish_reason"),
        (
            r#"{"choices":[{"message":"m","finish_reason":"stop"}]}"#,
            "choice has no message or finish_reason",
        ),
        (
            r#"{"choices":[{"message":{"content":1},"finish_reason":"stop"}]}"#,
            "assistant message content is not a string",
        ),
        (
            r#"{"choices":[{"message":{"content":"c","reasoning_content":null},"finish_reason":"stop"}]}"#,
            "reasoning_content is not a string",
        ),
    ] {
        assert_eq!(parse_completion(&ok(body)).unwrap_err(), expected, "{body}");
    }
}

#[test]
fn api_errors() {
    let response = |body: &str| HttpResult { status_code: 400, ..ok(body) };
    assert_eq!(
        api_error_code(&response(r#"{"error":{"code":"context_length_exceeded"}}"#)),
        "context_length_exceeded"
    );
    assert_eq!(api_error_code(&response(r#"{"error":{"code":5}}"#)), "");
    assert_eq!(api_error_code(&response("not json")), "");
    assert!(is_context_rejection(&response(""), "context_length_exceeded"));
    assert!(is_context_rejection(&response("CONTEXT window full"), ""));
    assert!(is_context_rejection(&response("context: too many tokens"), ""));
    assert!(!is_context_rejection(&response("context missing"), ""));
    assert!(!is_context_rejection(&response("length"), "token"));
}
