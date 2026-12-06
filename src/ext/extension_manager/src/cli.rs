//! The clap command lines of `gufo extension` and `gufo model`: help on
//! standard output, usage errors on standard error with exit status 2.

use crate::error::Result;
use crate::host::{Host, Stream};
use clap::error::ErrorKind;
use clap::{ArgMatches, Command};
use std::ffi::OsString;

/// A command with subcommands, as `gufo <name>` reads it.
pub(crate) fn command(name: &'static str, about: &'static str, after: &'static str) -> Command {
    Command::new(name)
        .bin_name(format!("gufo {name}"))
        .about(about)
        .after_help(after)
        .no_binary_name(true)
        .disable_version_flag(true)
        .disable_help_subcommand(true)
        .infer_long_args(false)
        .infer_subcommands(false)
        .subcommand_required(true)
        .subcommand_value_name("COMMAND")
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

/// The matches of `args`, or the exit status after the help (0) or a usage
/// error (2) was printed.
pub(crate) fn matches(
    host: &mut impl Host,
    command: Command,
    args: &[&[u8]],
) -> Result<std::result::Result<ArgMatches, i32>> {
    let args: Vec<OsString> = args.iter().map(|arg| os_string(arg)).collect();
    // An option may repeat, the last one winning, as everywhere in gufo.
    let command =
        command.args_override_self(true).mut_subcommands(|sub| sub.args_override_self(true));
    match command.try_get_matches_from(args) {
        Ok(matches) => Ok(Ok(matches)),
        Err(error) if error.kind() == ErrorKind::DisplayHelp => {
            host.write(Stream::Out, error.render().to_string().as_bytes())?;
            Ok(Err(0))
        }
        Err(error) => {
            host.write(Stream::Err, error.render().to_string().as_bytes())?;
            Ok(Err(2))
        }
    }
}

/// The value of argument `id`, as bytes.
pub(crate) fn bytes(matches: &ArgMatches, id: &str) -> Vec<u8> {
    matches
        .get_one::<OsString>(id)
        .map(|value| value.as_encoded_bytes().to_vec())
        .unwrap_or_default()
}

/// Every value of argument `id`, as bytes.
pub(crate) fn all_bytes(matches: &ArgMatches, id: &str) -> Vec<Vec<u8>> {
    matches
        .get_many::<OsString>(id)
        .map(|values| values.map(|value| value.as_encoded_bytes().to_vec()).collect())
        .unwrap_or_default()
}
