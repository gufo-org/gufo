//! The command lines of the Rust commands, parsed with clap: each command
//! registers its options (and the options a provider declares at run time),
//! and clap reads the arguments, writes the help and reports usage errors.
//! Values are then typed in argument order, and the first value that does
//! not convert is reported as a clap error too.
//!
//! What the command line accepts is what it accepted before clap: every
//! option may repeat and the last value wins, value options take the next
//! argument even when it starts with `-`, `-h`/`--help` wins over what
//! follows it, and long names are never abbreviated. Short option clusters,
//! values attached to a short option (`-mPATH`) and a bare `--` are
//! rejected.
//!
//! Arguments and values are bytes.
//!
//! The options an installed model implies (`with_implied`) apply to every
//! parser that registers them as path options and was not given them.

use clap::error::ErrorKind;
use clap::{Arg, ArgAction, Command};
use gufo_extension_manager::DRAFT_OPTIONS;
use std::cell::RefCell;
use std::ffi::OsString;
use std::io::Write;

/// An option the `--model` an installed model resolved to implies: one of
/// its other components (`--dflash-model`, `--mmproj`, ...) and its path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Implied {
    pub option: Vec<u8>,
    pub path: Vec<u8>,
    /// Whether the file exists; a missing one is warned about and skipped.
    pub present: bool,
}

impl Implied {
    /// The line that tells the option is passed and how to leave it out, or
    /// that its file is missing.
    fn report(&self) -> Vec<u8> {
        let (option, path) = (self.option.as_slice(), self.path.as_slice());
        if !self.present {
            let parts: [&[u8]; 5] = [
                b"Warning: the installed ",
                option,
                b" file ",
                path,
                b" is missing; continuing without it\n",
            ];
            return parts.concat();
        }
        let omit: &[u8] = match option {
            b"--mmproj" => b" (--mmproj= leaves it out)",
            _ if DRAFT_OPTIONS.iter().any(|name| name.as_bytes() == option) => {
                b" (--speculative off leaves it out)"
            }
            _ => b"",
        };
        [b"Passing the installed ", option, b" ", path, omit, b"\n"].concat()
    }
}

thread_local! {
    /// The implied options of the command line being run, with whether each
    /// was already reported.
    static IMPLIED: RefCell<Vec<(Implied, bool)>> = const { RefCell::new(Vec::new()) };
}

/// Runs `run` with `implied` applying to the parsers it uses; `report` says
/// so on stderr.
pub(crate) fn with_implied<R>(implied: Vec<Implied>, report: bool, run: impl FnOnce() -> R) -> R {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            IMPLIED.with(|cell| cell.borrow_mut().clear());
        }
    }
    IMPLIED.with(|cell| *cell.borrow_mut() = implied.into_iter().map(|i| (i, !report)).collect());
    let _reset = Reset;
    run()
}

/// How an option reads its value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    /// No value; `--name=value` is an error.
    Flag,
    /// `--name`, with an empty value, or `--name=value`.
    ValueFlag,
    /// A string, path or custom option that accepts any value.
    Bytes,
    /// `std::size_t` or `std::uint64_t`: digits only.
    Unsigned,
    /// `int`: an optional `-`, then digits.
    Int,
    /// `std::uint32_t`: digits only.
    Unsigned32,
    /// `std::int64_t`: an optional `-`, then digits.
    Int64,
    /// Any value, checked by the `custom` callback of `Parser::parse_with`,
    /// whose message is the error.
    Custom,
    /// `float`, read with `std::stof` (through the host).
    Float,
    /// A custom `int` option; empty values are invalid too.
    CustomInt,
}

/// The check of `Kind::Custom` options: the option's index, its spelling and
/// the value; the error is the message.
pub(crate) type Custom<'a> = dyn FnMut(usize, &[u8], &[u8]) -> Result<(), Vec<u8>> + 'a;

/// A value the parser read, in argument order.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Value {
    Flag,
    Bytes(Vec<u8>),
    Unsigned(u64),
    Int(i32),
    Int64(i64),
    Float(f32),
}

struct Spec {
    short: Vec<u8>,
    long: Vec<u8>,
    hint: Vec<u8>,
    description: Vec<u8>,
    group: Vec<u8>,
    kind: Kind,
}

impl Spec {
    /// How clap names the option in messages: `--name <HINT>`.
    fn display(&self) -> String {
        let name = if self.long.is_empty() { &self.short } else { &self.long };
        let mut text = String::from_utf8_lossy(name).into_owned();
        if !self.hint.is_empty() && !matches!(self.kind, Kind::Flag) {
            text.push_str(" <");
            text.push_str(&String::from_utf8_lossy(&self.hint));
            text.push('>');
        }
        text
    }
}

/// What a successful parse found.
#[derive(Debug, Default)]
pub(crate) struct Parsed {
    /// `-h` or `--help` came before any error; later arguments were not read.
    pub help: bool,
    /// The option values in argument order: the option's index and value.
    pub values: Vec<(usize, Value)>,
    /// The positional arguments.
    pub positionals: Vec<Vec<u8>>,
    /// For each positional, how many option values came before it.
    pub positional_marks: Vec<usize>,
}

impl Parsed {
    /// The last value of option `index`.
    pub fn last(&self, index: usize) -> Option<&Value> {
        self.values.iter().rev().find(|(option, _)| *option == index).map(|(_, value)| value)
    }

    pub fn bytes(&self, index: usize) -> Option<Vec<u8>> {
        match self.last(index) {
            Some(Value::Bytes(bytes)) => Some(bytes.clone()),
            _ => None,
        }
    }

    pub fn unsigned(&self, index: usize) -> Option<u64> {
        match self.last(index) {
            Some(&Value::Unsigned(value)) => Some(value),
            _ => None,
        }
    }

    pub fn int(&self, index: usize) -> Option<i32> {
        match self.last(index) {
            Some(&Value::Int(value)) => Some(value),
            _ => None,
        }
    }

    pub fn int64(&self, index: usize) -> Option<i64> {
        match self.last(index) {
            Some(&Value::Int64(value)) => Some(value),
            _ => None,
        }
    }

    pub fn float(&self, index: usize) -> Option<f32> {
        match self.last(index) {
            Some(&Value::Float(value)) => Some(value),
            _ => None,
        }
    }

    pub fn flag(&self, index: usize) -> bool {
        self.values.iter().any(|(option, _)| *option == index)
    }

    /// The positionals joined with spaces, where an empty result so far
    /// takes the next one without a space.
    pub fn joined_positionals(&self) -> Vec<u8> {
        let mut joined = Vec::new();
        for positional in &self.positionals {
            join(&mut joined, positional);
        }
        joined
    }

    /// The positionals joined into the target of option `index`, a string
    /// option: in argument order, the option sets the text and each
    /// positional is joined to it.
    pub fn joined_into(&self, index: usize) -> Vec<u8> {
        let mut text = Vec::new();
        let mut positionals = self.positionals.iter().zip(&self.positional_marks).peekable();
        for (position, (option, value)) in self.values.iter().enumerate() {
            while let Some((positional, _)) = positionals.next_if(|(_, mark)| **mark <= position) {
                join(&mut text, positional);
            }
            if *option == index
                && let Value::Bytes(value) = value
            {
                text.clone_from(value);
            }
        }
        for (positional, _) in positionals {
            join(&mut text, positional);
        }
        text
    }
}

fn join(text: &mut Vec<u8>, positional: &[u8]) {
    if !text.is_empty() {
        text.push(b' ');
    }
    text.extend_from_slice(positional);
}

/// `std::from_chars` into an unsigned 64-bit integer: digits only.
pub(crate) fn unsigned(text: &[u8]) -> Option<u64> {
    if text.is_empty() || !text.iter().all(u8::is_ascii_digit) {
        return None;
    }
    text.iter()
        .try_fold(0u64, |value, &digit| value.checked_mul(10)?.checked_add(u64::from(digit - b'0')))
}

/// `std::from_chars` into an `int`: an optional `-`, then digits.
fn int(text: &[u8]) -> Option<i32> {
    i32::try_from(int64(text)?).ok()
}

/// `std::from_chars` into an `std::int64_t`: an optional `-`, then digits.
pub(crate) fn int64(text: &[u8]) -> Option<i64> {
    let (negative, digits) = match text.split_first() {
        Some((b'-', digits)) => (true, digits),
        _ => (false, text),
    };
    let magnitude = i128::from(unsigned(digits)?);
    i64::try_from(if negative { -magnitude } else { magnitude }).ok()
}

#[cfg(unix)]
fn os_string(bytes: &[u8]) -> OsString {
    use std::os::unix::ffi::OsStringExt;
    OsString::from_vec(bytes.to_vec())
}

#[cfg(not(unix))]
fn os_string(bytes: &[u8]) -> OsString {
    OsString::from(String::from_utf8_lossy(bytes).into_owned())
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// One argument as the command line reads it.
enum Token {
    /// Option `index`, spelled `name`, with its value (none for a flag).
    Option {
        index: usize,
        name: Vec<u8>,
        value: Option<Vec<u8>>,
    },
    Positional(Vec<u8>),
}

/// Where reading stops before the end of the arguments.
enum Stop {
    /// `-h` or `--help` at this argument.
    Help(usize),
    /// An argument clap would read but this command line rejects.
    Reject(usize),
}

/// A command's subcommands, for its help: name and description.
pub(crate) type Subcommands<'a> = &'a [(&'a str, &'a str)];

/// One command's options and help.
pub(crate) struct Parser {
    program: Vec<u8>,
    description: Vec<u8>,
    options: Vec<Spec>,
    /// The positionals' value name and description, when they are accepted.
    positionals: Option<(Vec<u8>, Vec<u8>)>,
}

impl Parser {
    pub fn new(program: &[u8], description: &[u8]) -> Self {
        Self {
            program: program.to_vec(),
            description: description.to_vec(),
            options: Vec::new(),
            positionals: None,
        }
    }

    /// Registers an option and returns its index in `Parsed::values`.
    pub fn add(
        &mut self,
        short: &[u8],
        long: &[u8],
        hint: &[u8],
        description: &[u8],
        group: &[u8],
        kind: Kind,
    ) -> usize {
        self.options.push(Spec {
            short: short.to_vec(),
            long: long.to_vec(),
            hint: hint.to_vec(),
            description: description.to_vec(),
            group: group.to_vec(),
            kind,
        });
        self.options.len() - 1
    }

    /// Accepts positional arguments, named `name` in the help; without it
    /// they are errors.
    pub fn positionals(&mut self, name: &[u8], description: &[u8]) {
        self.positionals = Some((name.to_vec(), description.to_vec()));
    }

    /// Whether option `index` takes no value.
    pub fn is_flag(&self, index: usize) -> bool {
        matches!(self.options[index].kind, Kind::Flag | Kind::ValueFlag)
    }

    /// The first option whose short or long name is `name`.
    pub fn find(&self, name: &[u8]) -> Option<usize> {
        self.options.iter().position(|option| {
            (!option.short.is_empty() && name == option.short)
                || (!option.long.is_empty() && name == option.long)
        })
    }

    /// The clap command: every option, `-h, --help` and the positionals.
    /// An option whose name an earlier one took is left out, as `find`
    /// never reaches it.
    fn command(&self, subcommands: Subcommands<'_>) -> Command {
        let program = text(&self.program);
        let name = program.rsplit(' ').next().unwrap_or(&program).to_owned();
        let mut command = Command::new(name)
            .bin_name(program)
            .no_binary_name(true)
            .disable_help_flag(true)
            .disable_version_flag(true)
            .disable_help_subcommand(true)
            .infer_long_args(false)
            .args_override_self(true)
            .dont_collapse_args_in_usage(true);
        if !self.description.is_empty() {
            command = command.about(text(&self.description));
        }
        let general = self.options.iter().any(|option| option.group == b"General");
        // `General` comes last, before `-h, --help`.
        let order =
            (0..self.options.len()).filter(|&index| self.options[index].group != b"General").chain(
                (0..self.options.len()).filter(|&index| self.options[index].group == b"General"),
            );
        for index in order {
            let spec = &self.options[index];
            if self.find(&spec.short).is_some_and(|first| first < index && !spec.short.is_empty())
                || self.find(&spec.long).is_some_and(|first| first < index && !spec.long.is_empty())
            {
                continue;
            }
            let mut arg = Arg::new(format!("option{index}")).help(text(&spec.description));
            if let Some(&short) = spec.short.get(1) {
                arg = arg.short(char::from(short));
            }
            if let Some(long) = spec.long.strip_prefix(b"--") {
                arg = arg.long(text(long));
            }
            if !spec.group.is_empty() {
                arg = arg.help_heading(text(&spec.group));
            }
            arg = match spec.kind {
                Kind::Flag => arg.action(ArgAction::SetTrue),
                Kind::ValueFlag => arg
                    .action(ArgAction::Set)
                    .num_args(0..=1)
                    .require_equals(true)
                    .default_missing_value("")
                    .value_parser(clap::value_parser!(OsString)),
                _ => arg
                    .action(ArgAction::Set)
                    .num_args(1)
                    .allow_hyphen_values(true)
                    .value_parser(clap::value_parser!(OsString)),
            };
            if !spec.hint.is_empty() && spec.kind != Kind::Flag {
                arg = arg.value_name(text(&spec.hint));
            }
            command = command.arg(arg);
        }
        if let Some((name, description)) = &self.positionals {
            command = command.arg(
                Arg::new("args")
                    .value_name(text(name))
                    .help(text(description))
                    .action(ArgAction::Append)
                    .num_args(1..)
                    .value_parser(clap::value_parser!(OsString)),
            );
        }
        let mut help =
            Arg::new("help").short('h').long("help").action(ArgAction::Help).help("Print help");
        if general {
            help = help.help_heading("General");
        }
        command = command.arg(help);
        for &(name, about) in subcommands {
            command = command.subcommand(Command::new(name.to_owned()).about(about.to_owned()));
        }
        command
    }

    /// The arguments in order as options and positionals, up to where
    /// reading stops. An option without its value ends the walk; clap
    /// reports it.
    fn walk(&self, args: &[&[u8]]) -> (Vec<Token>, Option<Stop>) {
        let mut tokens = Vec::new();
        let mut i = 0;
        while i < args.len() {
            let arg = args[i];
            if arg == b"-h" || arg == b"--help" {
                return (tokens, Some(Stop::Help(i)));
            }
            if let Some(equals) = arg.iter().position(|&byte| byte == b'=')
                && equals > 0
                && arg[0] == b'-'
                && let Some(index) = self.find(&arg[..equals])
            {
                tokens.push(Token::Option {
                    index,
                    name: arg[..equals].to_vec(),
                    value: Some(arg[equals + 1..].to_vec()),
                });
                i += 1;
                continue;
            }
            if let Some(index) = self.find(arg) {
                let value = match self.options[index].kind {
                    Kind::Flag => None,
                    Kind::ValueFlag => Some(Vec::new()),
                    _ => {
                        let Some(&value) = args.get(i + 1) else { break };
                        i += 1;
                        Some(value.to_vec())
                    }
                };
                tokens.push(Token::Option { index, name: arg.to_vec(), value });
            } else if arg == b"--" || (arg.len() > 2 && arg[0] == b'-' && arg[1] != b'-') {
                return (tokens, Some(Stop::Reject(i)));
            } else if arg.len() > 1 && arg[0] == b'-' {
                // An unknown option: clap reports it.
                break;
            } else if self.positionals.is_some() {
                tokens.push(Token::Positional(arg.to_vec()));
            } else {
                // An unexpected argument: clap reports it.
                break;
            }
            i += 1;
        }
        (tokens, None)
    }

    /// Reads `value` for option `index`, spelled `name` on the command
    /// line; the error is the reason.
    fn value(
        &self,
        index: usize,
        name: &[u8],
        value: &[u8],
        float: &dyn Fn(&[u8]) -> Option<f32>,
        custom: &mut Custom<'_>,
    ) -> Result<Value, Reason> {
        let invalid = |what: &str| Reason::Invalid(what.to_owned());
        match self.options[index].kind {
            Kind::Flag => Ok(Value::Flag),
            Kind::ValueFlag | Kind::Bytes => Ok(Value::Bytes(value.to_vec())),
            Kind::Custom => {
                custom(index, name, value).map_err(Reason::Message)?;
                Ok(Value::Bytes(value.to_vec()))
            }
            Kind::Unsigned | Kind::Unsigned32 | Kind::Int | Kind::Int64 | Kind::CustomInt
                if value.is_empty() =>
            {
                Err(invalid("empty value"))
            }
            Kind::Unsigned => unsigned(value)
                .map(Value::Unsigned)
                .ok_or_else(|| invalid("not an unsigned integer")),
            Kind::Unsigned32 => unsigned(value)
                .filter(|&number| u32::try_from(number).is_ok())
                .map(Value::Unsigned)
                .ok_or_else(|| invalid("not an unsigned 32-bit integer")),
            Kind::Int | Kind::CustomInt => {
                int(value).map(Value::Int).ok_or_else(|| invalid("not a 32-bit integer"))
            }
            Kind::Int64 => int64(value).map(Value::Int64).ok_or_else(|| invalid("not an integer")),
            Kind::Float => float(value).map(Value::Float).ok_or_else(|| invalid("not a number")),
        }
    }

    /// Parses `args`; `float` reads a `float` as `std::stof` does. The error
    /// is clap's message, ready to print.
    pub fn parse(
        &self,
        args: &[&[u8]],
        float: &dyn Fn(&[u8]) -> Option<f32>,
    ) -> Result<Parsed, Vec<u8>> {
        self.parse_with(args, float, &mut |_, _, _| Ok(()))
    }

    /// `parse` with the callbacks of `Kind::Custom` options: `custom` gets
    /// the option's index, its spelling and the value, in argument order.
    pub fn parse_with(
        &self,
        args: &[&[u8]],
        float: &dyn Fn(&[u8]) -> Option<f32>,
        custom: &mut Custom<'_>,
    ) -> Result<Parsed, Vec<u8>> {
        let (tokens, stop) = self.walk(args);
        let end = match stop {
            Some(Stop::Help(at) | Stop::Reject(at)) => at,
            None => args.len(),
        };
        let mut command = self.command(&[]);
        // The walk ends at the first argument clap rejects, so the values
        // are typed before clap reads the prefix: the first error in
        // argument order is the one reported.
        let mut parsed = Parsed::default();
        for token in tokens {
            match token {
                Token::Option { index, name, value } => {
                    let value = match value {
                        None => Value::Flag,
                        Some(value) => match self.value(index, &name, &value, float, custom) {
                            Ok(value) => value,
                            Err(reason) => {
                                return Err(reason.render(
                                    &mut command,
                                    &self.options[index],
                                    &value,
                                ));
                            }
                        },
                    };
                    parsed.values.push((index, value));
                }
                Token::Positional(arg) => {
                    parsed.positional_marks.push(parsed.values.len());
                    parsed.positionals.push(arg);
                }
            }
        }
        let prefix: Vec<OsString> = args[..end].iter().map(|arg| os_string(arg)).collect();
        if let Err(error) = command.try_get_matches_from_mut(prefix) {
            return Err(error.render().to_string().into_bytes());
        }
        if stop.is_none() {
            self.imply(&mut parsed);
        }
        match stop {
            Some(Stop::Help(_)) => parsed.help = true,
            Some(Stop::Reject(at)) => {
                let message = format!("unexpected argument '{}' found", text(args[at]));
                return Err(command
                    .error(ErrorKind::UnknownArgument, message)
                    .render()
                    .to_string()
                    .into_bytes());
            }
            None => {}
        }
        Ok(parsed)
    }

    /// Adds each implied option this parser registers as a path and the
    /// command line did not give, and says so once: the explicit option wins.
    fn imply(&self, parsed: &mut Parsed) {
        IMPLIED.with(|cell| {
            for (implied, reported) in cell.borrow_mut().iter_mut() {
                let Some(index) = self.find(&implied.option) else { continue };
                if self.options[index].kind != Kind::Bytes
                    || parsed.values.iter().any(|(given, _)| *given == index)
                {
                    continue;
                }
                if implied.present {
                    parsed.values.push((index, Value::Bytes(implied.path.clone())));
                }
                if !std::mem::replace(reported, true) {
                    let mut err = std::io::stderr().lock();
                    let _ = err.write_all(&implied.report());
                    let _ = err.flush();
                }
            }
        });
    }

    /// The help.
    pub fn help(&self) -> Vec<u8> {
        self.help_with(&[])
    }

    /// The help, listing `subcommands` after the usage.
    pub fn help_with(&self, subcommands: Subcommands<'_>) -> Vec<u8> {
        let mut command = self.command(subcommands);
        if !subcommands.is_empty() {
            command = command.subcommand_value_name("COMMAND").subcommand_help_heading("Commands");
        }
        command.render_help().to_string().into_bytes()
    }
}

/// Why a value was rejected.
enum Reason {
    /// What the value is not, for clap's `invalid value` message.
    Invalid(String),
    /// The command's own message.
    Message(Vec<u8>),
}

impl Reason {
    fn render(self, command: &mut Command, spec: &Spec, value: &[u8]) -> Vec<u8> {
        let message = match self {
            Reason::Invalid(what) => {
                format!("invalid value '{}' for '{}': {what}", text(value), spec.display())
            }
            Reason::Message(message) => text(&message),
        };
        command.error(ErrorKind::ValueValidation, message).render().to_string().into_bytes()
    }
}

#[cfg(test)]
#[path = "parser_tests.rs"]
mod tests;
