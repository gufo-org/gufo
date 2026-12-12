//! The pinned evaluation suite: loading `gufo.eval-cases.v2` JSON and the
//! user prompt each case sends.

use gufo_json::{Limits, Value, ValueError, access, parse_value};
use std::path::Path;

/// How a case's answer is written and graded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnswerKind {
    MultipleChoice,
    Integer,
    LineSpec,
}

impl AnswerKind {
    /// The name the dataset and the report use.
    pub fn name(self) -> &'static str {
        match self {
            Self::MultipleChoice => "mcq",
            Self::Integer => "integer",
            Self::LineSpec => "linespec",
        }
    }
}

/// One question of the suite.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvalCase {
    pub ds4_index: usize,
    pub source: String,
    pub id: String,
    pub domain: String,
    pub title: String,
    pub kind: AnswerKind,
    pub question: String,
    pub choices: Vec<String>,
    pub answer: String,
    pub dataset: String,
    pub dataset_url: String,
    pub license: String,
    pub audit_note: String,
    pub source_record_sha256: String,
}

impl Default for EvalCase {
    fn default() -> Self {
        Self {
            ds4_index: 0,
            source: String::new(),
            id: String::new(),
            domain: String::new(),
            title: String::new(),
            kind: AnswerKind::MultipleChoice,
            question: String::new(),
            choices: Vec::new(),
            answer: String::new(),
            dataset: String::new(),
            dataset_url: String::new(),
            license: String::new(),
            audit_note: String::new(),
            source_record_sha256: String::new(),
        }
    }
}

/// The suite and where its questions come from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvalSuite {
    pub benchmark: String,
    pub source_repository: String,
    pub source_revision: String,
    pub source_path: String,
    pub source_blob: String,
    pub system_prompt: String,
    pub cases: Vec<EvalCase>,
}

/// The JSON type a member must have.
#[derive(Clone, Copy)]
enum Type {
    Number,
    String,
    Array,
}

fn require<'a>(object: &'a Value, key: &str, kind: Type) -> Result<&'a Value, String> {
    let value = object.get(key);
    let matches = matches!(
        (kind, value),
        (Type::Number, Some(Value::Number(_)))
            | (Type::String, Some(Value::String(_)))
            | (Type::Array, Some(Value::Array(_)))
    );
    match value {
        Some(value) if matches => Ok(value),
        _ => Err(format!("missing or invalid '{key}'")),
    }
}

fn require_string(object: &Value, key: &str) -> Result<String, String> {
    Ok(require(object, key, Type::String)?.as_str().unwrap_or_default().to_owned())
}

fn parse_kind(value: &str) -> Result<AnswerKind, String> {
    match value {
        "mcq" => Ok(AnswerKind::MultipleChoice),
        "integer" => Ok(AnswerKind::Integer),
        "linespec" => Ok(AnswerKind::LineSpec),
        _ => Err(format!("unknown answer kind '{value}'")),
    }
}

fn parse_case(value: &Value) -> Result<EvalCase, String> {
    if !matches!(value, Value::Object(_)) {
        return Err("case is not an object".to_owned());
    }
    // Members are checked in this order, so the first problem is reported.
    let mut case = EvalCase {
        ds4_index: access::as_size(require(value, "ds4_index", Type::Number)?),
        ..EvalCase::default()
    };
    case.source = require_string(value, "source")?;
    case.id = require_string(value, "id")?;
    case.domain = require_string(value, "domain")?;
    case.title = require_string(value, "title")?;
    case.kind = parse_kind(&require_string(value, "kind")?)?;
    case.question = require_string(value, "question")?;
    case.answer = require_string(value, "answer")?;
    case.dataset = require_string(value, "dataset")?;
    case.dataset_url = require_string(value, "dataset_url")?;
    case.license = require_string(value, "license")?;
    case.audit_note = require_string(value, "audit_note")?;
    case.source_record_sha256 = require_string(value, "source_record_sha256")?;

    let choices = require(value, "choices", Type::Array)?.as_array().unwrap_or_default();
    for choice in choices {
        let Some(choice) = choice.as_str() else {
            return Err("case choice is not a string".to_owned());
        };
        case.choices.push(choice.to_owned());
    }
    if case.kind == AnswerKind::MultipleChoice && case.choices.is_empty() {
        return Err("multiple-choice case has no choices".to_owned());
    }
    if case.kind != AnswerKind::MultipleChoice && !case.choices.is_empty() {
        return Err("non-MCQ case unexpectedly has choices".to_owned());
    }
    Ok(case)
}

/// The message of a JSON parse failure, as the C++ parser threw it.
pub(crate) fn parse_error(error: ValueError) -> String {
    match error {
        ValueError::Rejected(reason) => format!("JSON parse error: {reason}"),
        ValueError::NoMemory => "std::bad_alloc".to_owned(),
        ValueError::TooLarge | ValueError::Internal => "JSON parser failed".to_owned(),
    }
}

fn parse_suite(text: &[u8]) -> Result<EvalSuite, String> {
    let root = parse_value(text, Limits::NONE).map_err(parse_error)?;
    if !matches!(root, Value::Object(_)) || require_string(&root, "schema")? != "gufo.eval-cases.v2"
    {
        return Err("unsupported evaluation schema".to_owned());
    }
    let mut suite = EvalSuite {
        benchmark: require_string(&root, "benchmark")?,
        source_repository: require_string(&root, "source_repository")?,
        source_revision: require_string(&root, "source_revision")?,
        source_path: require_string(&root, "source_path")?,
        source_blob: require_string(&root, "source_blob")?,
        system_prompt: require_string(&root, "system_prompt")?,
        cases: Vec::new(),
    };
    for value in require(&root, "cases", Type::Array)?.as_array().unwrap_or_default() {
        suite.cases.push(parse_case(value)?);
    }
    if suite.cases.is_empty() {
        return Err("evaluation suite is empty".to_owned());
    }
    Ok(suite)
}

/// Reads the suite at `path`.
pub fn load_eval_suite(path: &Path) -> Result<EvalSuite, String> {
    let text = std::fs::read(path).map_err(|_| "cannot open evaluation data".to_owned())?;
    parse_suite(&text).map_err(|error| format!("invalid evaluation data: {error}"))
}

/// The user turn for `case`: the question, its lettered choices and the
/// required final answer line.
pub fn build_user_prompt(case: &EvalCase) -> String {
    let mut prompt = format!("{}\n", case.question);
    match case.kind {
        AnswerKind::MultipleChoice => {
            prompt.push_str("\nChoices:\n");
            for (index, choice) in case.choices.iter().enumerate() {
                // As C++ `static_cast<char>('A' + index)`; the dataset has at
                // most 26 choices.
                let letter = char::from(b'A'.wrapping_add(index as u8));
                prompt.push_str(&format!("{letter}. {choice}\n"));
            }
            prompt.push_str(
                "\nSolve the question. At the end, write exactly one final line in this format \
                 and do not write anything after it:\nAnswer: <letter>",
            );
        }
        AnswerKind::LineSpec => prompt.push_str(
            "\nAt the end, write exactly one final line in this format and do not write \
             anything after it:\nAnswer: <line number or comma-separated line numbers>",
        ),
        AnswerKind::Integer => prompt.push_str(
            "\nSolve the problem. At the end, write exactly one final line in this format and \
             do not write anything after it:\nAnswer: <integer>",
        ),
    }
    prompt
}

#[cfg(test)]
#[path = "dataset_tests.rs"]
pub(crate) mod tests;
