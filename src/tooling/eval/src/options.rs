//! The command line of `gufo eval`, parsed with clap; help and errors are
//! clap's.

use clap::error::ErrorKind;
use clap::{Arg, ArgAction, ArgMatches, Command};
use std::ffi::OsString;
use std::path::PathBuf;

pub const MAXIMUM_QUESTIONS: usize = 75;
pub const DEFAULT_BASE_URL: &str = "http://127.0.0.1:8080/v1";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvalOptions {
    pub base_url: String,
    pub questions: usize,
    pub greedy: bool,
    pub output: PathBuf,
}

impl Default for EvalOptions {
    fn default() -> Self {
        Self {
            base_url: DEFAULT_BASE_URL.to_owned(),
            questions: MAXIMUM_QUESTIONS,
            greedy: false,
            output: PathBuf::new(),
        }
    }
}

/// What the command line asks for.
#[derive(Debug, PartialEq, Eq)]
pub enum Parsed {
    Run(EvalOptions),
    Help,
}

/// `--questions`: digits only, as `std::from_chars` reads a `size_t`.
fn parse_questions(value: &str) -> Result<usize, String> {
    if value.is_empty() {
        return Err("empty value".to_owned());
    }
    if !value.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err("not a non-negative integer".to_owned());
    }
    value.parse().map_err(|_| "out of range".to_owned())
}

/// The command line of `gufo eval`.
pub fn command() -> Command {
    let value = |name: &'static str, hint: &'static str, heading: &'static str| {
        Arg::new(name)
            .long(name)
            .value_name(hint)
            .action(ArgAction::Set)
            .num_args(1)
            .allow_hyphen_values(true)
            .help_heading(heading)
    };
    Command::new("eval")
        .bin_name("gufo eval")
        .about(
            "Run the pinned Antirez DS4 capability questions against an OpenAI-compatible server.",
        )
        .no_binary_name(true)
        .disable_help_flag(true)
        .disable_version_flag(true)
        .disable_help_subcommand(true)
        .infer_long_args(false)
        .args_override_self(true)
        .arg(
            value("base-url", "URL", "Endpoint")
                .help("OpenAI-compatible API root (default: http://127.0.0.1:8080/v1)")
                .value_parser(clap::value_parser!(String)),
        )
        .arg(
            value("questions", "N", "Evaluation")
                .help("Run the first N pinned cases (default: 75)")
                .value_parser(parse_questions),
        )
        .arg(
            Arg::new("greedy")
                .long("greedy")
                .action(ArgAction::SetTrue)
                .help("Send temperature: 0 (otherwise omit temperature)")
                .help_heading("Evaluation"),
        )
        .arg(
            value("output", "PATH", "Output")
                .help("Write the sanitized machine-readable JSON result")
                .value_parser(clap::value_parser!(OsString)),
        )
        .arg(Arg::new("help").short('h').long("help").action(ArgAction::Help).help("Print help"))
}

/// The help text.
pub fn help() -> String {
    command().render_help().to_string()
}

fn options(matches: &ArgMatches) -> EvalOptions {
    let mut options = EvalOptions::default();
    if let Some(base_url) = matches.get_one::<String>("base-url") {
        options.base_url.clone_from(base_url);
    }
    if let Some(&questions) = matches.get_one::<usize>("questions") {
        options.questions = questions;
    }
    options.greedy = matches.get_flag("greedy");
    if let Some(output) = matches.get_one::<OsString>("output") {
        options.output = PathBuf::from(output);
    }
    options
}

/// Parses the arguments after `eval`; the error is clap's message, ready to
/// print.
pub fn parse(args: &[OsString]) -> Result<Parsed, String> {
    // A bare `--` is no end-of-options marker: no argument is positional.
    let mut value = false;
    for arg in args {
        if !value && arg == "--" {
            let message = "unexpected argument '--' found";
            return Err(command().error(ErrorKind::UnknownArgument, message).render().to_string());
        }
        value = !value && ["--base-url", "--questions", "--output"].iter().any(|name| arg == name);
    }
    match command().try_get_matches_from(args) {
        Ok(matches) => Ok(Parsed::Run(options(&matches))),
        Err(error) if error.kind() == ErrorKind::DisplayHelp => Ok(Parsed::Help),
        Err(error) => Err(error.render().to_string()),
    }
}

#[cfg(test)]
#[path = "options_tests.rs"]
mod tests;
