//! `gufo extension <COMMAND>`: the usage text, argument checks and
//! `Error: …` reporting of extension.cpp `RunExtension`.

mod install;
mod list;
mod remove;
mod update;

use crate::config::Config;
use crate::error::{Error, Result};
use crate::host::{Host, Stream, print};
use crate::source::{self, Request};

const USAGE: &str = concat!(
    "Usage: gufo extension <COMMAND> [OPTIONS]\n\n",
    "Build extensions as modules for this gufo and manage them. Installed\n",
    "extensions load in every later gufo command; gufo itself is not ",
    "rebuilt.\n\n",
    "Commands:\n",
    "  install <SOURCE>     Build and install an extension. SOURCE is a\n",
    "                       reviewed registry release, <name>[@<version>], a\n",
    "                       local directory or <git-url>@<revision>\n",
    "      --replace-builtin  Replace the built-in extension of the same name\n",
    "      --yes            Do not ask before building unvalidated code\n",
    "  list [--json]        List built-in, installed and registry extensions\n",
    "  update [NAME...]     Move registry installs to their newest reviewed\n",
    "                       release and build what this gufo lacks\n",
    "  remove <NAME>        Remove an installed extension\n\n",
    "Installed extensions live in $GUFO_EXTENSIONS_DIR, else\n",
    "$XDG_DATA_HOME/gufo/extensions. The registry index is\n",
    "$GUFO_EXTENSION_REGISTRY, else ",
    "https://github.com/gufo-org/gufo-extension.\n",
);

fn usage_error<T>(text: &str) -> Result<T> {
    Err(Error::Message(text.as_bytes().to_vec()))
}

fn dispatch(host: &mut impl Host, config: &Config, command: &[u8], rest: &[&[u8]]) -> Result<i32> {
    match command {
        b"install" => {
            let mut options = Request::default();
            let mut source: &[u8] = b"";
            for &argument in rest {
                if argument == b"--replace-builtin" {
                    options.replace_builtin = true;
                } else if argument == b"--yes" {
                    options.yes = true;
                } else if argument.starts_with(b"-") || !source.is_empty() {
                    return Err(Error::Message([b"unexpected argument ", argument].concat()));
                } else {
                    source = argument;
                }
            }
            if source.is_empty() {
                return usage_error("install needs a SOURCE");
            }
            let mut request = source::parse(host, source)?;
            request.replace_builtin = options.replace_builtin;
            request.yes = options.yes;
            install::install(host, config, request)
        }
        b"list" => {
            if rest.len() > 1 || (rest.len() == 1 && rest[0] != b"--json") {
                return usage_error("usage: gufo extension list [--json]");
            }
            list::list(host, config, rest.len() == 1)
        }
        b"update" => update::update(host, config, rest),
        b"remove" => {
            let [name] = rest else {
                return usage_error("usage: gufo extension remove <NAME>");
            };
            remove::remove(host, config, name)
        }
        _ => Err(Error::Message(
            [b"unknown extension command ", command].concat(),
        )),
    }
}

/// Runs the command; its exit code. A failed step prints `Error: <message>`
/// and exits 1; the other errors end the call.
pub fn run(host: &mut impl Host, config: &Config, args: &[&[u8]]) -> Result<i32> {
    let Some((&command, rest)) = args.split_first() else {
        host.write(Stream::Out, USAGE.as_bytes())?;
        return Ok(2);
    };
    if command == b"--help" || command == b"-h" {
        host.write(Stream::Out, USAGE.as_bytes())?;
        return Ok(0);
    }
    match dispatch(host, config, command, rest) {
        Err(Error::Message(message)) => {
            print(host, Stream::Err, &[b"Error: ", &message, b"\n"])?;
            Ok(1)
        }
        result => result,
    }
}

#[cfg(test)]
mod tests;
