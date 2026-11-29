//! `gufo model <COMMAND>` (src/cli/model/model.cpp at gufo-org/gufo#1516):
//! the usage text, option parsing and `Error: …` reporting, and the helpers
//! the commands share. The Hugging Face transfer stays C++ behind the host.

/// `Error::Message` with the formatted text.
macro_rules! message {
    ($($text:tt)*) => {
        crate::error::Error::Message(format!($($text)*).into_bytes())
    };
}

/// Writes the formatted text to `std::cout` (`Out`) or `std::cerr` (`Err`).
macro_rules! say {
    ($host:expr, $stream:ident, $($text:tt)*) => {
        $host.write(crate::host::Stream::$stream, format!($($text)*).as_bytes())
    };
}

mod arguments;
mod catalog;
mod install;
mod list;
mod pattern;
mod registry;
mod remove;
mod source;
mod store;
mod update;
mod verify;

pub use arguments::resolve_arguments;

use crate::config::Config;
use crate::error::{Error, Result, fail};
use crate::host::{Host, Stream, print};
use catalog::{Catalog, Component, Model};
use std::path::PathBuf;
use store::Installed;

const USAGE: &str = concat!(
    "Usage: gufo model <COMMAND> [OPTIONS]\n\n",
    "Download and manage the model weights that extensions offer. Each\n",
    "extension pins its files by revision, size and SHA-256.\n\n",
    "Commands:\n",
    "  list [--json]        List every model, the extension that offers it\n",
    "                       and what is installed\n",
    "      --registry         Also list the models of reviewed registry\n",
    "                         extensions that are not installed\n",
    "  install <ID>         Download a model\n",
    "  install <OWNER>/<NAME>\n",
    "                       Download a model by its Hugging Face repository,\n",
    "                         e.g. loom-fun/<NAME> for any Loom package\n",
    "      --component ROLE   Install this optional component as well;\n",
    "                         repeat for several. Without it, the default\n",
    "                         components are installed\n",
    "  update [ID...]       Move installed models to the files their\n",
    "                       extension pins now\n",
    "  remove <ID>          Remove a model and the files no other model uses\n",
    "  verify [ID...]       Check installed files against their SHA-256\n\n",
    "Options for install and update:\n",
    "      --connections N  Parallel connections (default 16)\n\n",
    "A model installed by repository goes by that repository everywhere.\n",
    "Pass an installed model's ID or repository to --model to use it.\n",
    "Models live in\n",
    "$GUFO_MODELS_DIR, else $XDG_DATA_HOME/gufo/models. HF_TOKEN, or the\n",
    "token `hf auth login` saved, is sent to Hugging Face for gated models\n",
    "and higher rate limits; HF_ENDPOINT selects a mirror. Files already in\n",
    "the Hugging Face cache are reused.\n",
);

/// `%.1f GB` from 1e9 bytes, else `%.0f MB`.
fn bytes(bytes: u64) -> String {
    let value = bytes as f64;
    match value >= 1e9 {
        true => format!("{:.1} GB", value / 1e9),
        false => format!("{:.0} MB", value / 1e6),
    }
}

fn size<'a>(components: impl IntoIterator<Item = &'a Component>) -> u64 {
    let files = components.into_iter().flat_map(|c| &c.files);
    files.fold(0, |total: u64, file| total.wrapping_add(file.size))
}

/// What users type for an installed model: its repository, else its ID.
fn name(model: &Installed) -> &str {
    if model.source.is_empty() {
        &model.id
    } else {
        &model.source
    }
}

/// The installed model `name` (an ID, or its repository, whose case
/// Hugging Face ignores) names.
fn find_installed<'a>(installed: &'a [Installed], name: &[u8]) -> Option<&'a Installed> {
    let source = |model: &Installed| model.source.as_bytes().eq_ignore_ascii_case(name);
    installed
        .iter()
        .find(|m| m.id.as_bytes() == name || (!m.source.is_empty() && source(m)))
}

/// The store IDs of `names`; fails for one that is not installed.
fn installed_ids(installed: &[Installed], names: &[&[u8]]) -> Result<Vec<String>> {
    let id = |&name| match find_installed(installed, name) {
        Some(model) => Ok(model.id.clone()),
        None => Err(fail(&[b"model ", name, b" is not installed"])),
    };
    names.iter().map(id).collect()
}

/// True when the installed files are exactly the ones the extension pins.
fn current(installed: &Installed, model: &Model) -> Result<bool> {
    fn key(file: &catalog::File) -> (&str, &str) {
        (&file.path, &file.sha256)
    }
    let pinned = |c: &Component| {
        catalog::find(&model.components, c.role.as_bytes()).is_some_and(|p| {
            (&p.entry, &p.option) == (&c.entry, &c.option)
                && p.files.iter().map(key).eq(c.files.iter().map(key))
        })
    };
    if !installed.components.iter().all(pinned) {
        return Ok(false);
    }
    let primary = model.components.iter().find(|c| c.option == "--model");
    let primary = primary.ok_or(Error::Internal)?;
    Ok(installed.components.iter().any(|c| c.role == primary.role))
}

fn require<'a>(models: &'a Catalog, id: &[u8]) -> Result<&'a Model> {
    if let Some(model) = models.find(id) {
        return Ok(model);
    }
    let mut text = [
        &b"no extension offers a model '"[..],
        id,
        b"'; see gufo model list",
    ]
    .concat();
    for problem in &models.problems {
        text.extend([&b"\n  "[..], problem].concat());
    }
    Err(Error::Message(text))
}

/// The store, locked for the rest of the command, and what it records.
struct Locked {
    directory: PathBuf,
    installed: Vec<Installed>,
}

/// Creates and locks the store directory, then reads installed.json.
fn lock(host: &mut impl Host, config: &Config) -> Result<Locked> {
    let directory = store::directory(config)?;
    host.lock_store(&directory)?;
    let installed = store::read(&directory)?;
    Ok(Locked {
        directory,
        installed,
    })
}

fn parse_connections(text: &[u8]) -> Result<u32> {
    let bad = || message!("--connections takes a number from 1 to 64");
    let mut value: u32 = 0;
    for &c in text {
        if !c.is_ascii_digit() || value > 1000 {
            return Err(bad());
        }
        value = value * 10 + u32::from(c - b'0');
    }
    (1..=64).contains(&value).then_some(value).ok_or_else(bad)
}

fn dispatch(host: &mut impl Host, config: &Config, command: &[u8], rest: &[&[u8]]) -> Result<i32> {
    let mut connections = 16;
    let mut positional: Vec<&[u8]> = Vec::new();
    let mut roles: Vec<&[u8]> = Vec::new();
    let (mut json, mut registry) = (false, false);
    let mut i = 0;
    while i < rest.len() {
        let argument = rest[i];
        let value = rest.get(i + 1).copied();
        if argument == b"--json" && command == b"list" {
            json = true;
        } else if argument == b"--registry" && command == b"list" {
            registry = true;
        } else if let (b"--component", b"install", Some(role)) = (argument, command, value) {
            roles.push(role);
            i += 1;
        } else if let (b"--connections", b"install" | b"update", Some(text)) =
            (argument, command, value)
        {
            connections = parse_connections(text)?;
            i += 1;
        } else if argument.starts_with(b"-") {
            let help = b"; see gufo model --help";
            return Err(fail(&[b"unexpected argument ", argument, help]));
        } else {
            positional.push(argument);
        }
        i += 1;
    }
    match command {
        b"list" if !positional.is_empty() => {
            Err(message!("usage: gufo model list [--json] [--registry]"))
        }
        b"list" => list::list(host, config, json, registry),
        b"install" => match positional[..] {
            [id] => install::install(host, config, id, &roles, connections),
            _ => Err(message!("usage: gufo model install <ID>")),
        },
        b"update" => update::update(host, config, &positional, connections),
        b"remove" => match positional[..] {
            [name] => remove::remove(host, config, name),
            _ => Err(message!("usage: gufo model remove <ID>")),
        },
        b"verify" => verify::verify(host, config, &positional),
        _ => Err(fail(&[b"unknown model command ", command])),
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
