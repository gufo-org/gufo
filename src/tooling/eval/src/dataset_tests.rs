use super::*;
use std::path::PathBuf;

/// The pinned suite in the source tree.
pub(crate) fn pinned_suite_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../tests/fixtures/eval/antirez-ds4.json")
}

fn pinned() -> EvalSuite {
    load_eval_suite(&pinned_suite_path()).expect("pinned suite loads")
}

/// A one-case suite built from `case`, as JSON text.
fn suite_text(case: &str) -> String {
    format!(
        r#"{{"schema":"gufo.eval-cases.v2","benchmark":"b","source_repository":"r",
        "source_revision":"v","source_path":"p","source_blob":"o","system_prompt":"s",
        "cases":[{case}]}}"#
    )
}

const CASE: &str = r#"{"ds4_index":4,"source":"s","id":"i","domain":"d","title":"t",
    "kind":"mcq","question":"q","answer":"A","dataset":"x","dataset_url":"u",
    "license":"l","audit_note":"n","source_record_sha256":"h","choices":["one","two"]}"#;

fn load(text: &str) -> Result<EvalSuite, String> {
    parse_suite(text.as_bytes()).map_err(|error| format!("invalid evaluation data: {error}"))
}

#[test]
fn pinned_dataset() {
    let suite = pinned();
    assert_eq!(suite.source_revision, "84cc882352757baf628a1776badf7cc54d584e28");
    assert_eq!(suite.source_blob, "7aed5d5c5b5cdc74d1b3aa0310161e2b437c1d08");
    assert_eq!(suite.cases.len(), 75);
    for (index, case) in suite.cases.iter().enumerate() {
        assert_eq!(case.ds4_index, index);
        assert!(!case.source_record_sha256.is_empty());
        assert!(!case.license.is_empty());
    }
    let ids: Vec<(&str, &str)> =
        suite.cases[..4].iter().map(|case| (case.id.as_str(), case.answer.as_str())).collect();
    assert_eq!(
        ids,
        [
            ("recNu3MXkvWUzHZr9", "B"),
            ("001b51d76b4d422988f2c11f104a2c6c", "C"),
            ("aime2025-01", "70"),
            ("recoiTJPGUmzAkief", "C"),
        ]
    );
    let prompt = build_user_prompt(&suite.cases[2]);
    assert!(prompt.starts_with(
        "Find the sum of all integer bases $b>9$ for which $17_b$ is a divisor of $97_b.$\n"
    ));
    assert!(prompt.ends_with("Answer: <integer>"));
}

#[test]
fn prompts_end_with_the_answer_format() {
    let suite = load(&suite_text(CASE)).unwrap();
    assert_eq!(
        build_user_prompt(&suite.cases[0]),
        "q\n\nChoices:\nA. one\nB. two\n\nSolve the question. At the end, write exactly one \
         final line in this format and do not write anything after it:\nAnswer: <letter>"
    );
    let line_spec =
        EvalCase { kind: AnswerKind::LineSpec, question: "q".into(), ..EvalCase::default() };
    assert_eq!(
        build_user_prompt(&line_spec),
        "q\n\nAt the end, write exactly one final line in this format and do not write anything \
         after it:\nAnswer: <line number or comma-separated line numbers>"
    );
}

#[test]
fn reports_the_first_problem() {
    let cases = [
        ("{", "invalid evaluation data: JSON parse error: "),
        ("[]", "invalid evaluation data: unsupported evaluation schema"),
        (r#"{"schema":1}"#, "invalid evaluation data: missing or invalid 'schema'"),
        (
            r#"{"schema":"gufo.eval-cases.v1"}"#,
            "invalid evaluation data: unsupported evaluation schema",
        ),
    ];
    for (text, expected) in cases {
        let error = load(text).unwrap_err();
        assert!(error.starts_with(expected), "{text}: {error}");
    }
    let mutations = [
        (r#""ds4_index":4"#, r#""ds4_index":"4""#, "missing or invalid 'ds4_index'"),
        (r#""kind":"mcq""#, r#""kind":"essay""#, "unknown answer kind 'essay'"),
        // The kind is checked before the members after it.
        (r#""kind":"mcq","question":"q""#, r#""kind":"essay""#, "unknown answer kind 'essay'"),
        (r#""choices":["one","two"]"#, r#""choices":[]"#, "multiple-choice case has no choices"),
        (r#""choices":["one","two"]"#, r#""choices":["one",2]"#, "case choice is not a string"),
        (r#""answer":"A""#, r#""answer":null"#, "missing or invalid 'answer'"),
    ];
    for (from, to, expected) in mutations {
        let error = load(&suite_text(&CASE.replace(from, to))).unwrap_err();
        assert_eq!(error, format!("invalid evaluation data: {expected}"));
    }
    let integer = CASE.replace(r#""kind":"mcq""#, r#""kind":"integer""#);
    assert_eq!(
        load(&suite_text(&integer)).unwrap_err(),
        "invalid evaluation data: non-MCQ case unexpectedly has choices"
    );
    assert_eq!(
        load(&suite_text("1")).unwrap_err(),
        "invalid evaluation data: case is not an object"
    );
    assert_eq!(
        load(&suite_text("")).unwrap_err(),
        "invalid evaluation data: evaluation suite is empty"
    );
    assert_eq!(
        load_eval_suite(Path::new("/nonexistent/suite.json")).unwrap_err(),
        "cannot open evaluation data"
    );
}

#[test]
fn ds4_index_reads_as_a_size() {
    for (spelling, expected) in [("4", 4), ("-1", 0), ("1.5", 0), ("1e300", 0), ("2.0", 2)] {
        let case = CASE.replace(r#""ds4_index":4"#, &format!(r#""ds4_index":{spelling}"#));
        assert_eq!(load(&suite_text(&case)).unwrap().cases[0].ds4_index, expected, "{spelling}");
    }
}
