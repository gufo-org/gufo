//! `gufo eval`: asks an OpenAI-compatible server the pinned Antirez DS4
//! capability questions, grades the answers and writes a sanitized JSON
//! report. It replaces the C++ command (src/cli/eval/eval.cpp and
//! src/tooling/eval/{dataset,extract,http_client}.cpp at 37a2d122d) with the
//! same output, report and exit codes.
#![forbid(unsafe_code)]

mod client;
mod dataset;
mod extract;
mod json;
mod options;
mod response;
mod run;
mod sanitize;

pub use client::{HttpClient, HttpResult, REQUEST_TIMEOUT, normalize_base_url, validate_base_url};
pub use dataset::{AnswerKind, EvalCase, EvalSuite, build_user_prompt, load_eval_suite};
pub use extract::{
    ExtractionResult, ExtractionStatus, GradeResult, answer_matches, extract_answer, grade_answer,
};

use std::ffi::OsString;
use std::io::Write as _;
use std::path::{Path, PathBuf};

/// The suite in the source tree, which a build reads while it exists.
const DEFAULT_SOURCE_DATA: &str = "tests/fixtures/eval/antirez-ds4.json";

/// Where the pinned suite is: the source tree copy, used while it exists, and
/// the installed one. `None` is the C++ build's default: the relative source
/// path, which the installed path also defaults to.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EvalPaths {
    pub source: Option<PathBuf>,
    pub installed: Option<PathBuf>,
}

impl EvalPaths {
    /// The suite to load: `source` when it is a regular file, else
    /// `installed`.
    pub fn data(&self) -> PathBuf {
        let source = self.source.clone().unwrap_or_else(|| PathBuf::from(DEFAULT_SOURCE_DATA));
        if Path::new(&source).is_file() {
            return source;
        }
        self.installed.clone().unwrap_or(source)
    }
}

/// Prints the help of `gufo eval`.
pub fn print_help() {
    let mut out = std::io::stdout().lock();
    let _ = out.write_all(options::help().as_bytes());
    let _ = out.flush();
}

/// Runs `gufo eval` with the arguments after `eval`, reporting the evaluator
/// as revision "unknown"; returns the exit status.
pub fn run(args: &[OsString], data: &EvalPaths) -> i32 {
    run_with_revision(args, data, "unknown")
}

/// `run`, recording `revision` (the build's `GUFO_REVISION`; "unknown" when
/// not known) as the evaluator commit.
pub fn run_with_revision(args: &[OsString], data: &EvalPaths, revision: &str) -> i32 {
    match options::parse(args) {
        Err(error) => {
            let mut err = std::io::stderr().lock();
            let _ = err.write_all(b"eval: ");
            let _ = err.write_all(&error);
            let _ = err.write_all(b"\n");
            2
        }
        Ok(options::Parsed::Help) => {
            print_help();
            0
        }
        Ok(options::Parsed::Run(options)) => {
            let context = run::RunContext {
                data: data.data(),
                revision: revision.to_owned(),
                env: Box::new(|name| {
                    std::env::var_os(name)
                        .map(|value| value.to_string_lossy().into_owned())
                        .unwrap_or_default()
                }),
            };
            run::execute(&options, &context)
        }
    }
}
