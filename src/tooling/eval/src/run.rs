//! One evaluation run: asks each question in turn, grades the reply and
//! rewrites the report after every case.

use crate::client::{HttpClient, REQUEST_TIMEOUT, validate_base_url};
use crate::dataset::{EvalCase, build_user_prompt, load_eval_suite};
use crate::extract::{ExtractionStatus, grade_answer};
use crate::json::{number, object, object_of, set, string};
use crate::options::{DEFAULT_BASE_URL, EvalOptions, MAXIMUM_QUESTIONS};
use crate::response::{
    ModelInfo, ParsedCompletion, api_error_code, is_context_rejection, parse_completion,
    parse_single_model,
};
use crate::sanitize::Redactor;
use gufo_json::{Numbers, Value, access, dump};
use std::ffi::OsString;
use std::io::Write as _;
use std::path::{Path, PathBuf};

const MAXIMUM_COMPLETION_TOKENS: usize = 16_000;

/// What a run reads from its build and environment.
pub struct RunContext {
    pub data: PathBuf,
    pub revision: String,
    pub env: Box<dyn Fn(&str) -> String>,
}

fn messages(system: &str, user: &str) -> Value {
    Value::Array(vec![
        object_of([("role", string("system")), ("content", string(system))]),
        object_of([("role", string("user")), ("content", string(user))]),
    ])
}

fn request_json(model: &ModelInfo, messages: Value, greedy: bool) -> Value {
    let mut request = object_of([
        ("model", string(model.id.clone())),
        ("messages", messages),
        ("max_completion_tokens", number(MAXIMUM_COMPLETION_TOKENS as f64)),
        ("stream", Value::Bool(false)),
    ]);
    if greedy {
        set(&mut request, "temperature", Some(number(0.0)));
    }
    request
}

/// The command as run, without the endpoint or output path.
fn sanitized_command(options: &EvalOptions) -> String {
    let mut command = String::from("gufo eval");
    if options.base_url != DEFAULT_BASE_URL {
        command.push_str(" --base-url <endpoint>");
    }
    if options.questions != MAXIMUM_QUESTIONS {
        command.push_str(&format!(" --questions {}", options.questions));
    }
    if options.greedy {
        command.push_str(" --greedy");
    }
    command.push_str(" --output <output>");
    command
}

fn evaluator_state(revision: &str) -> &'static str {
    if revision == "unknown" {
        "unknown"
    } else if revision.contains("dirty") {
        "dirty"
    } else {
        "clean"
    }
}

/// Writes `report` to a temporary file beside `output`, then renames it over
/// `output`, so readers never see a partial report.
fn write_report(output: &Path, report: &Value) -> Result<(), &'static str> {
    if output.as_os_str().is_empty() {
        return Err("--output is required");
    }
    let mut temporary = OsString::from(output.as_os_str());
    temporary.push(format!(".tmp-{}", std::process::id()));
    let temporary = PathBuf::from(temporary);
    let text = dump(report, Numbers::Canonical).map_err(|_| "failed while writing output file")?;
    let mut file = std::fs::File::create(&temporary).map_err(|_| "cannot create output file")?;
    if file.write_all(text.as_bytes()).and_then(|()| file.write_all(b"\n")).is_err() {
        drop(file);
        let _ = std::fs::remove_file(&temporary);
        return Err("failed while writing output file");
    }
    drop(file);
    if std::fs::rename(&temporary, output).is_err() {
        let _ = std::fs::remove_file(&temporary);
        return Err("cannot finalize output file");
    }
    Ok(())
}

/// `path` as C++ `operator<<` writes a `std::filesystem::path`: quoted, with
/// `"` and `\` escaped.
fn quoted(path: &Path) -> Vec<u8> {
    let mut text = vec![b'"'];
    for &byte in path.as_os_str().as_encoded_bytes() {
        if byte == b'"' || byte == b'\\' {
            text.push(b'\\');
        }
        text.push(byte);
    }
    text.push(b'"');
    text
}

/// The running totals of the summary.
#[derive(Default)]
struct Totals {
    passed: usize,
    failed: usize,
    execution_errors: usize,
    completion_tokens: usize,
    length_finishes: usize,
}

/// What every case of a run shares.
struct Session<'a> {
    client: &'a HttpClient,
    redactor: &'a Redactor,
    model: &'a ModelInfo,
    system_prompt: &'a str,
    greedy: bool,
}

/// One case's report entry, its status and its verdict when it was graded.
fn evaluate(
    session: &Session<'_>,
    index: usize,
    case: &EvalCase,
    totals: &mut Totals,
) -> (Value, String, Option<String>) {
    let Session { client, redactor, model, system_prompt, greedy } = *session;
    let user_prompt = build_user_prompt(case);
    let request = request_json(model, messages(system_prompt, &user_prompt), greedy);
    let body = dump(&request, Numbers::Canonical).expect("allocation failed");
    let response = client.post_json("/chat/completions", body.as_bytes());

    let mut item = object_of([
        ("index", number(index as f64)),
        ("ds4_index", number(case.ds4_index as f64)),
        ("source", string(case.source.clone())),
        ("case_id", string(case.id.clone())),
        ("kind", string(case.kind.name())),
        ("messages", messages(system_prompt, &user_prompt)),
        ("expected_answer", string(case.answer.clone())),
    ]);

    let mut completion: Option<ParsedCompletion> = None;
    let (status, endpoint_error) = if !response.transport_ok {
        totals.execution_errors += 1;
        ("transport_error".to_owned(), string(response.transport_code.clone()))
    } else if !(200..300).contains(&response.status_code) {
        totals.execution_errors += 1;
        let error_code = api_error_code(&response);
        let status = if is_context_rejection(&response, &error_code) {
            "context_rejected"
        } else {
            "http_error"
        };
        let error = if error_code.is_empty() {
            string(format!("http_{}", response.status_code))
        } else {
            string(redactor.safe_identity(&error_code))
        };
        (status.to_owned(), error)
    } else {
        match parse_completion(&response) {
            Ok(parsed) => {
                if parsed.finish_reason == "length" {
                    totals.length_finishes += 1;
                }
                let status = parsed.finish_reason.clone();
                completion = Some(parsed);
                (status, Value::Null)
            }
            Err(_) => {
                totals.execution_errors += 1;
                ("malformed_response".to_owned(), string("invalid_chat_completion"))
            }
        }
    };
    let http_status =
        if response.transport_ok { number(f64::from(response.status_code)) } else { Value::Null };
    let execution = object_of([
        ("http_status", http_status),
        ("transport_ms", number(response.elapsed_ms)),
        ("status", string(status.clone())),
        ("error_code", endpoint_error),
    ]);
    set(&mut item, "execution", Some(execution));

    let verdict;
    let (response_json, grade) = if let Some(completion) = completion {
        let content = redactor.sanitize(&completion.content);
        let reasoning = redactor.sanitize(&completion.reasoning_content);
        let reasoning_json = if completion.reasoning_content.is_empty() {
            Value::Null
        } else {
            string(reasoning.text)
        };
        let response_json = object_of([
            ("content", string(content.text)),
            ("reasoning_content", reasoning_json),
            ("finish_reason", string(completion.finish_reason.clone())),
            ("redactions", number((content.redactions + reasoning.redactions) as f64)),
        ]);
        totals.completion_tokens += access::member_size(&completion.usage, "completion_tokens");
        set(&mut item, "usage", Some(completion.usage));
        set(&mut item, "timings", Some(completion.timings));
        set(&mut item, "metrics", Some(completion.metrics));

        let result = grade_answer(case, completion.content.as_bytes());
        let extracted = if result.extraction.status == ExtractionStatus::Found {
            string(result.extraction.answer.clone())
        } else {
            Value::Null
        };
        let name = if result.passed { "passed" } else { "failed" };
        if result.passed {
            totals.passed += 1;
        } else {
            totals.failed += 1;
        }
        verdict = Some(name.to_owned());
        let grade = object_of([
            ("extraction_status", string(result.extraction.status.name())),
            ("extracted_answer", extracted),
            ("verdict", string(name)),
        ]);
        (response_json, grade)
    } else {
        verdict = None;
        let response_json = object_of([
            ("content", Value::Null),
            ("reasoning_content", Value::Null),
            ("finish_reason", Value::Null),
            ("redactions", number(0.0)),
        ]);
        set(&mut item, "usage", Some(object()));
        set(&mut item, "timings", Some(object()));
        set(&mut item, "metrics", Some(object()));
        let grade = object_of([
            ("extraction_status", string("not_run")),
            ("extracted_answer", Value::Null),
            ("verdict", string("not_graded")),
        ]);
        (response_json, grade)
    };
    set(&mut item, "response", Some(response_json));
    set(&mut item, "grade", Some(grade));
    (item, status, verdict)
}

fn fail(error: &str, code: i32) -> i32 {
    eprintln!("eval: {error}");
    code
}

/// Runs the evaluation; returns the exit status.
pub fn execute(options: &EvalOptions, context: &RunContext) -> i32 {
    if let Err(error) = validate_base_url(&options.base_url) {
        return fail(error, 2);
    }
    let suite = match load_eval_suite(&context.data) {
        Ok(suite) => suite,
        Err(error) => return fail(&error, 1),
    };
    if options.questions == 0 || options.questions > suite.cases.len() {
        return fail(&format!("--questions must be between 1 and {}", suite.cases.len()), 2);
    }
    if options.output.as_os_str().is_empty() {
        return fail("--output is required", 2);
    }

    let env = &context.env;
    let mut bearer_token = env("OPENAI_API_KEY");
    if bearer_token.is_empty() {
        bearer_token = env("GUFO_EVAL_API_KEY");
    }
    let client = HttpClient::new(&options.base_url, &bearer_token, REQUEST_TIMEOUT);
    let mut model = match parse_single_model(&client.get("/models")) {
        Ok(model) => model,
        Err(error) => return fail(&error, 1),
    };
    let model_revision = env("GUFO_EVAL_MODEL_REVISION");
    let artifact_id = env("GUFO_EVAL_ARTIFACT_ID");
    if !model_revision.is_empty() {
        model.revision = model_revision;
    }
    if !artifact_id.is_empty() {
        model.artifact_id = artifact_id;
    }
    let redactor = Redactor { base_url: options.base_url.clone(), bearer_token, home: env("HOME") };
    let identity = |value: String| {
        if value.is_empty() { Value::Null } else { string(redactor.safe_identity(&value)) }
    };

    let temperature = if options.greedy { number(0.0) } else { Value::Null };
    let run = object_of([
        ("evaluator_commit", string(context.revision.clone())),
        ("evaluator_worktree", string(evaluator_state(&context.revision))),
        ("command", string(sanitized_command(options))),
        ("questions", number(options.questions as f64)),
        ("request_order", string("sequential")),
        ("independent_requests", Value::Bool(true)),
        ("max_completion_tokens", number(MAXIMUM_COMPLETION_TOKENS as f64)),
        ("request_timeout_ms", number(REQUEST_TIMEOUT.as_millis() as f64)),
        ("temperature", temperature),
        ("temperature_policy", string(if options.greedy { "greedy" } else { "server_default" })),
        ("thinking_policy", string("server_default")),
        (
            "server",
            object_of([
                ("label", identity(env("GUFO_EVAL_SERVER_LABEL"))),
                ("commit", identity(env("GUFO_EVAL_SERVER_COMMIT"))),
                ("configuration", identity(env("GUFO_EVAL_SERVER_CONFIG"))),
            ]),
        ),
        (
            "model",
            object_of([
                ("id", string(redactor.safe_identity(&model.id))),
                ("owned_by", identity(model.owned_by.clone())),
                ("artifact_id", identity(model.artifact_id.clone())),
                ("revision", identity(model.revision.clone())),
            ]),
        ),
    ]);
    let mut report = object_of([
        ("schema", string("gufo.eval-result.v1")),
        ("benchmark", string(suite.benchmark.clone())),
        (
            "benchmark_source",
            object_of([
                ("repository", string(suite.source_repository.clone())),
                ("revision", string(suite.source_revision.clone())),
                ("path", string(suite.source_path.clone())),
                ("blob", string(suite.source_blob.clone())),
            ]),
        ),
        ("run", run),
        ("cases", Value::Array(Vec::new())),
        ("summary", object()),
    ]);

    let mut totals = Totals::default();
    let checkpoint = |report: &mut Value, totals: &Totals| {
        let completed = report.get("cases").and_then(Value::as_array).map_or(0, <[Value]>::len);
        let summary = object_of([
            ("total_cases", number(options.questions as f64)),
            ("completed_cases", number(completed as f64)),
            ("passed", number(totals.passed as f64)),
            ("failed", number(totals.failed as f64)),
            ("not_graded", number(totals.execution_errors as f64)),
            ("execution_errors", number(totals.execution_errors as f64)),
            ("length_finishes", number(totals.length_finishes as f64)),
            ("completion_tokens", number(totals.completion_tokens as f64)),
        ]);
        set(report, "summary", Some(summary));
        write_report(&options.output, report)
    };
    if let Err(error) = checkpoint(&mut report, &totals) {
        return fail(error, 1);
    }

    let session = Session {
        client: &client,
        redactor: &redactor,
        model: &model,
        system_prompt: &suite.system_prompt,
        greedy: options.greedy,
    };
    let stdout = std::io::stdout();
    for (index, case) in suite.cases.iter().take(options.questions).enumerate() {
        let (item, status, verdict) = evaluate(&session, index, case, &mut totals);
        if let Some(Value::Array(cases)) = report.get_mut("cases") {
            cases.push(item);
        }
        if let Err(error) = checkpoint(&mut report, &totals) {
            return fail(error, 1);
        }
        let line = match verdict {
            None => status,
            Some(verdict) => format!("{verdict} ({status})"),
        };
        let mut out = stdout.lock();
        let _ = writeln!(
            out,
            "[{}/{}] {}/{}: {line}",
            index + 1,
            options.questions,
            case.source,
            case.id
        );
        let _ = out.flush();
    }
    let mut out = stdout.lock();
    let _ = write!(out, "eval: wrote {} cases to ", options.questions);
    let _ = out.write_all(&quoted(&options.output));
    let _ = writeln!(
        out,
        " (passed={}, failed={}, execution_errors={})",
        totals.passed, totals.failed, totals.execution_errors
    );
    let _ = out.flush();
    i32::from(totals.execution_errors != 0)
}

#[cfg(test)]
#[path = "run_tests.rs"]
mod tests;
