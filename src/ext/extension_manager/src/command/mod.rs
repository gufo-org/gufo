//! `gufo extension <COMMAND>`: the command line, parsed with clap, and the
//! `Error: …` reporting of the steps.

mod install;
mod list;
mod remove;
mod update;

use crate::config::Config;
use crate::error::{Error, Result};
use crate::host::{Host, Stream, print};
use crate::source;
use clap::{Arg, ArgAction, ArgMatches, Command};
use std::ffi::OsString;

const ABOUT: &str = concat!(
    "Build extensions as modules for this gufo and manage them. Installed\n",
    "extensions load in every later gufo command; gufo itself is not ",
    "rebuilt.",
);

const AFTER: &str = concat!(
    "Installed extensions live in $GUFO_EXTENSIONS_DIR, else\n",
    "$XDG_DATA_HOME/gufo/extensions. The registry index is\n",
    "$GUFO_EXTENSION_REGISTRY, else ",
    "https://github.com/gufo-org/gufo-extension.",
);

/// The command line of `gufo extension`, parsed with clap.
pub fn command() -> Command {
    let flag = |name: &'static str, help: &'static str| {
        Arg::new(name).long(name).action(ArgAction::SetTrue).help(help)
    };
    let names = |name: &'static str, value: &'static str| {
        Arg::new(name).value_name(value).value_parser(clap::value_parser!(OsString))
    };
    crate::cli::command("extension", ABOUT, AFTER)
        .subcommand(
            Command::new("install")
                .about(
                    "Build and install an extension. SOURCE is a reviewed registry release, \
                     <name>[@<version>], a local directory or <git-url>@<revision>",
                )
                .arg(names("source", "SOURCE").required(true))
                .arg(flag("replace-builtin", "Replace the built-in extension of the same name"))
                .arg(flag("yes", "Do not ask before building unvalidated code")),
        )
        .subcommand(
            Command::new("list")
                .about("List built-in, installed and registry extensions")
                .arg(flag("json", "Print JSON")),
        )
        .subcommand(
            Command::new("update")
                .about(
                    "Move registry installs to their newest reviewed release and build what \
                     this gufo lacks",
                )
                .arg(names("names", "NAME").num_args(0..).action(ArgAction::Append)),
        )
        .subcommand(
            Command::new("remove")
                .about("Remove an installed extension")
                .arg(names("name", "NAME").required(true)),
        )
}

fn dispatch(host: &mut impl Host, config: &Config, matches: &ArgMatches) -> Result<i32> {
    match matches.subcommand() {
        Some(("install", matches)) => {
            let source = crate::cli::bytes(matches, "source");
            let mut request = source::parse(host, &source)?;
            request.replace_builtin = matches.get_flag("replace-builtin");
            request.yes = matches.get_flag("yes");
            install::install(host, config, request)
        }
        Some(("list", matches)) => list::list(host, config, matches.get_flag("json")),
        Some(("update", matches)) => {
            let names = crate::cli::all_bytes(matches, "names");
            let names: Vec<&[u8]> = names.iter().map(Vec::as_slice).collect();
            update::update(host, config, &names)
        }
        Some(("remove", matches)) => {
            remove::remove(host, config, &crate::cli::bytes(matches, "name"))
        }
        _ => Err(Error::Internal),
    }
}

/// Runs the command; its exit code. A usage error prints clap's message and
/// exits 2; a failed step prints `Error: <message>` and exits 1; the other
/// errors end the call.
pub fn run(host: &mut impl Host, config: &Config, args: &[&[u8]]) -> Result<i32> {
    let matches = match crate::cli::matches(host, command(), args)? {
        Ok(matches) => matches,
        Err(code) => return Ok(code),
    };
    match dispatch(host, config, &matches) {
        Err(Error::Message(message)) => {
            print(host, Stream::Err, &[b"Error: ", &message, b"\n"])?;
            Ok(1)
        }
        result => result,
    }
}

#[cfg(test)]
pub mod tests;
