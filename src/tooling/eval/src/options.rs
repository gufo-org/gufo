//! The command line of `gufo eval`, parsed with clap. Errors keep the
//! messages of the C++ `ArgParser` the command used before.

use clap::error::{ContextKind, ContextValue, ErrorKind};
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

/// (option, value hint, description, group), in help order.
const OPTIONS: [(&str, &str, &str, &str); 4] = [
    (
        "--base-url",
        "URL",
        "OpenAI-compatible API root (default: http://127.0.0.1:8080/v1)",
        "Endpoint",
    ),
    ("--questions", "N", "Run the first N pinned cases (default: 75)", "Evaluation"),
    ("--greedy", "", "Send temperature: 0 (otherwise omit temperature)", "Evaluation"),
    ("--output", "PATH", "Write the sanitized machine-readable JSON result", "Output"),
];

/// The help text, laid out as the C++ `ArgParser` wrote it.
pub fn help() -> String {
    let mut text = String::from(
        "Usage: gufo eval [OPTIONS]\n\nRun the pinned Antirez DS4 capability questions against an \
         OpenAI-compatible server.\n\n",
    );
    let mut group = "";
    for (name, hint, description, option_group) in OPTIONS {
        if option_group != group {
            if !group.is_empty() {
                text.push('\n');
            }
            text.push_str(option_group);
            text.push_str(":\n");
            group = option_group;
        }
        let mut flag = format!("      {name}");
        if !hint.is_empty() {
            flag.push_str(&format!(" <{hint}>"));
        }
        text.push_str(&format!("{flag:<28} {description}\n"));
    }
    text.push_str(&format!("\nGeneral:\n{:<28} Print help\n", "  -h, --help"));
    text
}

/// `--questions`: digits only, as `std::from_chars` reads a `size_t`.
fn parse_questions(value: &str) -> Result<usize, String> {
    if value.is_empty() {
        return Err("Empty value for --questions".to_owned());
    }
    if !value.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(format!("Invalid integer for --questions: {value}"));
    }
    value.parse().map_err(|_| format!("Invalid integer for --questions: {value}"))
}

fn command() -> Command {
    let value = |name: &'static str| {
        Arg::new(name).long(name).action(ArgAction::Set).num_args(1).allow_hyphen_values(true)
    };
    Command::new("gufo eval")
        .no_binary_name(true)
        .disable_help_flag(true)
        .disable_version_flag(true)
        .disable_help_subcommand(true)
        .args_override_self(true)
        .arg(Arg::new("help").short('h').long("help").action(ArgAction::Help))
        .arg(value("base-url").value_parser(clap::value_parser!(String)))
        .arg(value("questions").value_parser(parse_questions))
        .arg(Arg::new("greedy").long("greedy").action(ArgAction::SetTrue))
        .arg(value("output").value_parser(clap::value_parser!(OsString)))
}

fn context(error: &clap::Error, kind: ContextKind) -> String {
    match error.get(kind) {
        Some(ContextValue::String(text)) => text.clone(),
        Some(ContextValue::Strings(texts)) => texts.first().cloned().unwrap_or_default(),
        _ => String::new(),
    }
}

/// The option name in clap's `--name <HINT>` spelling of an argument.
fn option_name(argument: &str) -> &str {
    argument.split([' ', '=']).next().unwrap_or(argument)
}

/// `prefix` and then the argument's own bytes, which ArgParser echoed as
/// they were, also when they are not UTF-8.
fn echo(prefix: &str, arg: &[u8]) -> Vec<u8> {
    let mut text = prefix.as_bytes().to_vec();
    text.extend_from_slice(arg);
    text
}

/// The C++ message for a clap error. `args` are the parsed arguments and
/// `text` their lossy spelling, which clap reports; the message echoes the
/// argument itself, as a whole `--name=value`.
fn message(error: &clap::Error, args: &[OsString], text: &[String]) -> Vec<u8> {
    let argument = context(error, ContextKind::InvalidArg);
    let value = context(error, ContextKind::InvalidValue);
    let spelled = |prefix: &str, matches: &dyn Fn(&str) -> bool| {
        let index =
            scan(text).into_iter().find(|token| token.option && matches(&text[token.index]));
        match index {
            Some(token) => echo(prefix, args[token.index].as_encoded_bytes()),
            None => echo(prefix, argument.as_bytes()),
        }
    };
    match error.kind() {
        ErrorKind::UnknownArgument if argument.len() > 1 && argument.starts_with('-') => {
            // clap names `--name` of `--name=value`.
            let inline = format!("{argument}=");
            spelled("Unknown option: ", &|arg| arg == argument || arg.starts_with(&inline))
        }
        ErrorKind::UnknownArgument => spelled("Unexpected argument: ", &|arg| arg == argument),
        ErrorKind::TooManyValues => {
            let name = option_name(&argument);
            if name == "--help" {
                let inline = format!("{name}={value}");
                spelled("Unknown option: ", &|arg| arg == inline)
            } else {
                format!("Option {name} does not take a value").into_bytes()
            }
        }
        ErrorKind::InvalidValue if value.is_empty() => {
            format!("Missing argument for {}", option_name(&argument)).into_bytes()
        }
        ErrorKind::ValueValidation => {
            use std::error::Error as _;
            error
                .source()
                .map_or_else(|| error.to_string(), |source| source.to_string())
                .into_bytes()
        }
        ErrorKind::InvalidUtf8 => b"Invalid UTF-8 in argument".to_vec(),
        _ => error.to_string().trim_end().as_bytes().to_vec(),
    }
}

/// Options that take the next argument as their value.
const VALUE_OPTIONS: [&str; 3] = ["--base-url", "--questions", "--output"];

/// One argument, and whether ArgParser read it as an option rather than as
/// an option's value.
struct Token {
    index: usize,
    option: bool,
}

/// The arguments as ArgParser walked them: a value option takes the next
/// argument whatever it is.
fn scan(args: &[String]) -> Vec<Token> {
    let mut tokens = Vec::new();
    let mut index = 0;
    while index < args.len() {
        tokens.push(Token { index, option: true });
        if VALUE_OPTIONS.contains(&args[index].as_str()) && index + 1 < args.len() {
            tokens.push(Token { index: index + 1, option: false });
            index += 1;
        }
        index += 1;
    }
    tokens
}

/// Where ArgParser stops on an argument that clap reads differently, and
/// its message: `--`, which clap takes as the end of options; a short
/// option cluster or `-x=value`, which ArgParser never matches; and the
/// first invalid `--questions`, which clap checks only after every argument.
/// Help before that point wins, as in ArgParser.
fn stop(args: &[OsString], text: &[String]) -> Option<(usize, Vec<u8>)> {
    for token in scan(text) {
        let arg = &text[token.index];
        let raw = args[token.index].as_encoded_bytes();
        if !token.option {
            continue;
        }
        if arg == "-h" || arg == "--help" {
            return None;
        }
        if arg == "--" || (arg.len() > 2 && arg.starts_with('-') && !arg.starts_with("--")) {
            return Some((token.index, echo("Unknown option: ", raw)));
        }
        let value = if raw.starts_with(b"--questions=") {
            Some(&raw[b"--questions=".len()..])
        } else if arg == "--questions" {
            args.get(token.index + 1).map(|value| value.as_encoded_bytes())
        } else {
            None
        };
        let Some(value) = value else { continue };
        if value.is_empty() {
            return Some((token.index, b"Empty value for --questions".to_vec()));
        }
        if std::str::from_utf8(value).map_or(true, |value| parse_questions(value).is_err()) {
            return Some((token.index, echo("Invalid integer for --questions: ", value)));
        }
    }
    None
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

fn matches(args: &[OsString]) -> Result<Parsed, clap::Error> {
    match command().try_get_matches_from(args) {
        Ok(matches) => Ok(Parsed::Run(options(&matches))),
        Err(error) if error.kind() == ErrorKind::DisplayHelp => Ok(Parsed::Help),
        Err(error) => Err(error),
    }
}

/// Parses the arguments after `eval`; the error is the message to print,
/// as bytes because it echoes arguments that may not be UTF-8.
pub fn parse(args: &[OsString]) -> Result<Parsed, Vec<u8>> {
    let text: Vec<String> = args.iter().map(|arg| arg.to_string_lossy().into_owned()).collect();
    if let Some((end, error)) = stop(args, &text) {
        // ArgParser reports an earlier problem, or help, first.
        return match matches(&args[..end]) {
            Ok(Parsed::Help) => Ok(Parsed::Help),
            Ok(Parsed::Run(_)) => Err(error),
            Err(earlier) => Err(message(&earlier, args, &text)),
        };
    }
    matches(args).map_err(|error| message(&error, args, &text))
}

#[cfg(test)]
#[path = "options_tests.rs"]
mod tests;
