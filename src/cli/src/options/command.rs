//! What the command lines of the commands share. Each command is a clap derive
//! struct; `command` adds the options extensions declare at run time and puts
//! the help in our order, `parse` reads the arguments and adds the options an
//! installed model implies.
//!
//! Text and paths keep their bytes: a name that is not UTF-8 reaches the
//! model as it was given.

use clap::builder::{OsStringValueParser, PathBufValueParser, Resettable, TypedValueParser};
use clap::error::ErrorKind;
use clap::parser::ValueSource;
use clap::{Arg, ArgAction, ArgMatches, Command, CommandFactory, FromArgMatches};
use gufo_extension_manager::DRAFT_OPTIONS;
use std::cell::RefCell;
use std::ffi::OsString;

use crate::args::{into_bytes, os_string};
use crate::dispatch::{error, print};
use crate::options::provider::{Declared, provider_args};

/// The bytes of a text or path. The name also tells derive that the value is
/// not a list.
pub(crate) type Bytes = Vec<u8>;

/// Reads any text, also an empty one.
pub(crate) fn text() -> impl TypedValueParser<Value = Bytes> {
    OsStringValueParser::new().map(into_bytes)
}

/// Reads a path; clap refuses an empty one.
pub(crate) fn path() -> impl TypedValueParser<Value = Bytes> {
    PathBufValueParser::new().map(|path| into_bytes(path.into_os_string()))
}

/// Reads a decimal number that is neither infinite nor NaN. clap reads one too
/// large as infinity; this is for options no range check follows.
pub(crate) fn finite(text: &str) -> Result<f32, String> {
    let number: f32 = text.parse().map_err(|error| format!("{error}"))?;
    if number.is_finite() { Ok(number) } else { Err("must be a finite number".to_owned()) }
}

/// The clap command of `T` with the options providers declare for it. The
/// help lists `General` last, then `-h, --help`.
pub(crate) fn command<T: CommandFactory>(declared: &[Declared]) -> Command {
    command_without::<T>(declared, &[])
}

/// `command` without the arguments whose IDs are in `without`, for a command
/// that takes only a part of what `T` holds.
pub(crate) fn command_without<T: CommandFactory>(
    declared: &[Declared],
    without: &[&str],
) -> Command {
    let derived = T::command();
    let kept = |arg: &&Arg| !without.contains(&arg.get_id().as_str());
    let mut args: Vec<Arg> = derived.get_arguments().filter(kept).cloned().collect();
    args.extend(provider_args(&args, declared));
    let general = |arg: &Arg| arg.get_help_heading() == Some("General");
    let help = Arg::new("help").short('h').long("help").action(ArgAction::Help).help("Print help");
    args.push(if args.iter().any(general) { help.help_heading("General") } else { help });
    // Stable: the other options keep their order.
    args.sort_by_key(general);
    let name = derived.get_name().to_owned();
    let mut command = Command::new(name.clone())
        .bin_name(name)
        .no_binary_name(true)
        .disable_help_flag(true)
        .dont_collapse_args_in_usage(true)
        .args(args.into_iter().map(|arg| {
            // The help texts name the defaults themselves.
            let hidden = matches!(arg.get_action(), ArgAction::Set | ArgAction::Append);
            arg.display_order(Resettable::Reset).hide_default_value(hidden)
        }));
    if let Some(about) = derived.get_about() {
        command = command.about(about.clone());
    }
    command
}

/// Reads `args`, which follow the command's name. `command` decides what is
/// accepted; it takes the arguments of `T` or a part of them, and `T` gets the
/// others as not given. The help is an error too, as clap has it.
pub(crate) fn parse<T: CommandFactory + FromArgMatches>(
    command: Command,
    args: &[&[u8]],
) -> Result<(T, ArgMatches), clap::Error> {
    let mut args: Vec<OsString> = args.iter().map(|arg| os_string(arg)).collect();
    let matches = command.clone().try_get_matches_from(&args)?;
    // Before the arguments: a `--` among them ends the options.
    args.splice(0..0, implied(&command, &matches));
    // `T` reads its values only from a command with all its arguments. Those
    // `command` leaves out keep their ID, but not their names, which a provider
    // may have declared; the first reading refused the names they get here.
    let taken = |arg: &Arg| command.get_arguments().any(|own| own.get_id() == arg.get_id());
    let left_out: Vec<Arg> = T::command()
        .get_arguments()
        .filter(|arg| !taken(arg))
        .map(|arg| {
            arg.clone().short(Resettable::Reset).long(format!("{} is left out", arg.get_id()))
        })
        .collect();
    let matches = command.args(left_out).try_get_matches_from(args)?;
    Ok((T::from_arg_matches(&matches)?, matches))
}

/// The usage error of values that do not go together.
pub(crate) fn conflict(mut command: Command, message: impl std::fmt::Display) -> clap::Error {
    command.error(ErrorKind::ValueValidation, message)
}

/// Joins `word` to `text` with a space, unless `text` is still empty.
pub(crate) fn join(text: &mut Bytes, word: &[u8]) {
    if !text.is_empty() {
        text.push(b' ');
    }
    text.extend_from_slice(word);
}

/// Prints the help or the usage error; the exit code.
pub(crate) fn refuse(refused: &clap::Error) -> i32 {
    let text = refused.render().to_string();
    if refused.use_stderr() {
        error(&[text.as_bytes()]);
    } else {
        print(text.as_bytes());
    }
    refused.exit_code()
}

/// The help of `command`.
pub(crate) fn help(mut command: Command) -> Vec<u8> {
    command.render_help().to_string().into_bytes()
}

/// Whether the command line gave the argument `id`.
pub(crate) fn given(matches: &ArgMatches, id: &str) -> bool {
    matches.value_source(id) == Some(ValueSource::CommandLine)
}

/// Why a command line does not run.
#[derive(Debug)]
pub(crate) enum Refused {
    /// The help or a usage error.
    Usage(clap::Error),
    /// Options that do not go together; the help follows.
    Reason(Bytes),
}

impl From<clap::Error> for Refused {
    fn from(error: clap::Error) -> Self {
        Self::Usage(error)
    }
}

impl Refused {
    /// Prints it; the exit code.
    pub(crate) fn print(&self, command: Command) -> i32 {
        match self {
            Self::Usage(refused) => refuse(refused),
            Self::Reason(message) => {
                error(&[b"Error: ", message, b"\n"]);
                print(&help(command));
                2
            }
        }
    }
}

/// An option the `--model` an installed model resolved to implies: one of
/// its other components (`--dflash-model`, `--mmproj`, ...) and its path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Implied {
    pub option: Bytes,
    pub path: Bytes,
    /// Whether the file exists; a missing one is warned about and skipped.
    pub present: bool,
}

impl Implied {
    /// The line that tells the option is passed and how to leave it out, or
    /// that its file is missing.
    fn report(&self) -> Bytes {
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
        let omit: &[u8] = if DRAFT_OPTIONS.iter().any(|name| name.as_bytes() == option) {
            b" (--speculative off leaves it out)"
        } else {
            b""
        };
        [b"Passing the installed ", option, b" ", path, omit, b"\n"].concat()
    }
}

thread_local! {
    /// The implied options of the command line being run, with whether each
    /// was already reported.
    static IMPLIED: RefCell<Vec<(Implied, bool)>> = const { RefCell::new(Vec::new()) };
}

/// Runs `run` with `implied` applying to the command lines it reads; `report`
/// says so on stderr.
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

/// Each implied option that `command` takes once with a value and the command
/// line did not give, as arguments; says so once. The explicit option wins.
fn implied(command: &Command, matches: &ArgMatches) -> Vec<OsString> {
    let mut args = Vec::new();
    IMPLIED.with(|cell| {
        for (implied, reported) in cell.borrow_mut().iter_mut() {
            let name = String::from_utf8_lossy(&implied.option);
            let option = command.get_arguments().find(|arg| {
                arg.get_long().is_some_and(|long| name.strip_prefix("--") == Some(long))
                    && matches!(arg.get_action(), ArgAction::Set)
                    && !arg.is_require_equals_set()
            });
            if option.is_none_or(|arg| given(matches, arg.get_id().as_str())) {
                continue;
            }
            if implied.present {
                args.push(os_string(&[&implied.option[..], b"=", &implied.path].concat()));
            }
            if !*reported {
                *reported = true;
                error(&[&implied.report()]);
            }
        }
    });
    args
}

#[cfg(test)]
#[path = "command_tests.rs"]
mod tests;
