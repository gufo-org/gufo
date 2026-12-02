use super::*;
use gufo_json::{Limits, Value, parse_value};
use std::path::PathBuf;

fn multiple_choice(answer: &str, choices: usize) -> EvalCase {
    EvalCase {
        kind: AnswerKind::MultipleChoice,
        answer: answer.to_owned(),
        choices: (0..choices).map(|index| char::from(b'A' + index as u8).to_string()).collect(),
        ..EvalCase::default()
    }
}

fn case(kind: AnswerKind, answer: &str) -> EvalCase {
    EvalCase { kind, answer: answer.to_owned(), ..EvalCase::default() }
}

fn extracted(case: &EvalCase, text: &str) -> (ExtractionStatus, String) {
    let result = extract_answer(case, text.as_bytes());
    (result.status, result.answer)
}

fn passes(case: &EvalCase, text: &str) -> bool {
    grade_answer(case, text.as_bytes()).passed
}

#[test]
fn multiple_choice_extraction() {
    let mut case = multiple_choice("F", 10);
    assert!(passes(&case, "</think>Answer: F\nThis answer is final; option H is tempting."));
    assert!(passes(&case, "</think>Answer: I think it is F"));
    assert!(passes(&case, "</think>Answer: I'll go with F."));

    case.answer = "D".to_owned();
    assert!(passes(&case, "</think>Answer: It is not B, the answer is D"));
    assert!(passes(&case, "</think>Answer: rules out C, leaving D"));
    assert!(passes(&case, "</think>Answer: D, not B"));
    assert_eq!(extracted(&case, "</think>Answer: B or D").0, ExtractionStatus::Ambiguous);
    assert_eq!(extracted(&case, "</think>Answer: B/D").0, ExtractionStatus::Ambiguous);
    assert_eq!(extracted(&case, "No final choice was produced.").0, ExtractionStatus::NoAnswer);
}

#[test]
fn multiple_choice_edges() {
    let case = multiple_choice("B", 4);
    // Without a marker the last candidate wins; letters past the choices and
    // inside words are not candidates.
    assert_eq!(extracted(&case, "maybe A, then B"), (ExtractionStatus::Found, "B".into()));
    assert_eq!(extracted(&case, "Option E or Bx"), (ExtractionStatus::NoAnswer, String::new()));
    // Thinking before the last </think> is ignored.
    assert_eq!(extracted(&case, "Answer: A</think>c"), (ExtractionStatus::Found, "C".into()));
    // "Answer:" beats a later bare "answer"; the window ends at the newline.
    assert_eq!(
        extracted(&case, "Answer: b\nthe answer could be C"),
        (ExtractionStatus::Found, "B".into())
    );
    // Negation cues.
    for text in ["Answer: excluding A, B", "Answer: don't A; B", "Answer: ruled out A B"] {
        assert_eq!(extracted(&case, text), (ExtractionStatus::Found, "B".into()), "{text}");
    }
    // Bytes from 0x80 are never letters or word characters.
    assert_eq!(extracted(&case, "Answer: éBé"), (ExtractionStatus::Found, "B".into()));
    // No choices: nothing is a candidate.
    assert_eq!(extracted(&multiple_choice("A", 0), "Answer: A").0, ExtractionStatus::NoAnswer);
}

#[test]
fn integer_extraction() {
    let mut case = case(AnswerKind::Integer, "293");
    assert!(passes(&case, "</think>Answer: m+n = 256+37 = 293"));
    case.answer = "82".to_owned();
    assert!(passes(&case, "</think>Answer: 082\nThe value 2025 is just the year."));
    assert_eq!(extracted(&case, "</think>Answer: 81 or 82").0, ExtractionStatus::Ambiguous);
    assert_eq!(extracted(&case, "No number given.").0, ExtractionStatus::NoAnswer);

    let integers = [
        ("total 1,234 then 5", "5"),
        ("Answer: -0", "0"),
        ("Answer: +007", "7"),
        ("Answer: $1,000 or so", "1000"),
        ("x = -12", "-12"),
        ("3 - 4", "4"),
    ];
    for (text, expected) in integers {
        assert_eq!(extracted(&case, text), (ExtractionStatus::Found, expected.into()), "{text}");
    }
    assert!(answer_matches(&case, b"$0,082"));
    assert!(!answer_matches(&case, b"-82"));
}

#[test]
fn line_spec_extraction() {
    let mut case = case(AnswerKind::LineSpec, "9-10");
    assert!(passes(&case, "Answer: line 10"));
    assert!(passes(&case, "Answer: lines 9-10"));
    assert!(!passes(&case, "Answer: lines 9-11"));
    assert_eq!(extracted(&case, "No localization.").0, ExtractionStatus::NoAnswer);

    let sets = [
        ("Answer: 7 - 5, 3", "3,5,6,7"),
        // A minus after the dash makes the range end negative, as from_chars reads it.
        ("Answer: 4--2", "-2,-1,0,1,2,3,4"),
        // A number that overflows int is read again from its next digit.
        ("Answer: 3000000000-2", "0,1,2"),
        ("Answer: 99998-100003", "99998,99999"),
        ("Answer: 12-", "12"),
    ];
    for (text, expected) in sets {
        assert_eq!(extracted(&case, text), (ExtractionStatus::Found, expected.into()), "{text}");
    }
    case.answer = "12,15".to_owned();
    assert!(passes(&case, "Answer: 15"));
}

#[test]
fn status_names() {
    let names: Vec<_> =
        [ExtractionStatus::Found, ExtractionStatus::NoAnswer, ExtractionStatus::Ambiguous]
            .iter()
            .map(|status| status.name())
            .collect();
    assert_eq!(names, ["found", "no_answer", "ambiguous"]);
}

/// tests/tooling/eval/extractor-fixtures.json: one reply per answer kind.
#[test]
fn extractor_fixtures() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../tests/tooling/eval/extractor-fixtures.json");
    let fixtures = parse_value(&std::fs::read(path).unwrap(), Limits::NONE).unwrap();
    let cases = fixtures.get("cases").and_then(Value::as_array).unwrap();
    assert!(!cases.is_empty());
    for fixture in cases {
        let text = fixture.get("text").and_then(Value::as_str).unwrap();
        let (kind, expected) = match fixture.get("type").and_then(Value::as_str).unwrap() {
            "mcq" => (
                AnswerKind::MultipleChoice,
                fixture.get("expected").unwrap().as_str().unwrap().into(),
            ),
            "integer" => {
                let number = fixture.get("expected").unwrap().as_number().unwrap().value();
                (AnswerKind::Integer, (number as i64).to_string())
            }
            _ => {
                let lines = fixture.get("expected").unwrap().as_array().unwrap();
                let lines: Vec<String> = lines
                    .iter()
                    .map(|line| (line.as_number().unwrap().value() as i64).to_string())
                    .collect();
                (AnswerKind::LineSpec, lines.join(","))
            }
        };
        let mut case = case(kind, &expected);
        if kind == AnswerKind::MultipleChoice {
            case = multiple_choice(&expected, 4);
        }
        assert_eq!(extracted(&case, text), (ExtractionStatus::Found, expected), "{text}");
    }
}
