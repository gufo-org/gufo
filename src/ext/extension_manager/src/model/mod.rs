//! `gufo model <COMMAND>`: the command line, parsed with clap, the
//! `Error: …` reporting of the steps, and the helpers the commands share. The Hugging Face transfer stays C++ behind the host.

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
mod clean;
mod install;
mod link;
mod list;
mod pattern;
mod registry;
mod remove;
mod source;
mod store;
mod update;
mod verify;

pub use arguments::{ComponentPath, Found, MissingModel, resolve_arguments};
pub use install::ensure;

use crate::config::Config;
use crate::error::{Error, Result, fail};
use crate::host::{Host, Stream, print};
use catalog::{Catalog, Component, Model};
use clap::{Arg, ArgAction, ArgMatches, Command};
use std::ffi::OsString;
use std::path::PathBuf;
use store::Installed;

const ABOUT: &str = concat!(
    "Download and manage the model weights that extensions offer. Each\n",
    "extension pins its files by revision, size and SHA-256.",
);

const AFTER: &str = concat!(
    "A model installed by repository goes by that repository everywhere.\n",
    "Pass an installed model's ID or repository to --model to use it, and an\n",
    "installed LoRA adapter's ID to --lora.\n",
    "Models live in\n",
    "$GUFO_MODELS_DIR, else $XDG_DATA_HOME/gufo/models. HF_TOKEN, or the\n",
    "token `hf auth login` saved, is sent to Hugging Face for gated models\n",
    "and higher rate limits; HF_ENDPOINT selects a mirror. Files already in\n",
    "the Hugging Face cache are reused.",
);

/// The options that take a draft model. A model marks at most one such
/// component to install without being asked: the one that runs by default.
pub const DRAFT_OPTIONS: [&str; 3] = ["--mtp-model", "--dflash-model", "--dspark-model"];

/// The option of a model's weights.
const MODEL: &str = "--model";

fn is_draft(component: &Component) -> bool {
    DRAFT_OPTIONS.contains(&component.option.as_str())
}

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

/// What users type for an installed model: its repository, else its ID. An
/// adapter installed by its link goes by its ID.
fn name(model: &Installed) -> &str {
    let by_id = model.source.is_empty() || is_adapter(model);
    if by_id { &model.id } else { &model.source }
}

/// The store's own top-level entries; a model ID equal to one never names
/// a model directory clean may delete.
const RESERVED: [&[u8]; 3] = [b"installed.json", b"blobs", b"downloads"];

fn is_reserved(id: &[u8]) -> bool {
    RESERVED.contains(&id)
}

/// True for a model installed from `reference`, a link or a repository, whose
/// case Hugging Face ignores.
fn is_from(model: &Installed, reference: &[u8]) -> bool {
    let source = model.source.as_bytes();
    match (link::Link::parse(source), link::Link::parse(reference)) {
        (Some(source), Some(reference)) => source.same(&reference),
        (None, None) => !source.is_empty() && source.eq_ignore_ascii_case(reference),
        _ => false,
    }
}

/// True for a LoRA adapter installed by its link, which no extension offers.
fn is_adapter(model: &Installed) -> bool {
    link::is_link(model.source.as_bytes())
}

/// The installed model `name` (an ID, its link or its repository) names.
fn find_installed<'a>(installed: &'a [Installed], name: &[u8]) -> Option<&'a Installed> {
    installed.iter().find(|m| m.id.as_bytes() == name || is_from(m, name))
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
    let primary = model.components.iter().find(|c| [MODEL, link::OPTION].contains(&&c.option[..]));
    let primary = primary.ok_or(Error::Internal)?;
    Ok(installed.components.iter().any(|c| c.role == primary.role))
}

fn require<'a>(models: &'a Catalog, id: &[u8]) -> Result<&'a Model> {
    if let Some(model) = models.find(id) {
        return Ok(model);
    }
    let mut text = [&b"no extension offers a model '"[..], id, b"'; see gufo model list"].concat();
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
    Ok(Locked { directory, installed })
}

/// Parallel connections without `--connections`.
const DEFAULT_CONNECTIONS: u32 = 16;

/// `--connections`: a number from 1 to 64.
fn parse_connections(text: &str) -> std::result::Result<u32, String> {
    let bad = || "takes a number from 1 to 64".to_owned();
    let mut value: u32 = 0;
    for c in text.bytes() {
        if !c.is_ascii_digit() || value > 1000 {
            return Err(bad());
        }
        value = value * 10 + u32::from(c - b'0');
    }
    (1..=64).contains(&value).then_some(value).ok_or_else(bad)
}

/// The command line of `gufo model`, parsed with clap.
pub fn command() -> Command {
    let ids = |name: &'static str, value: &'static str| {
        Arg::new(name).value_name(value).value_parser(clap::value_parser!(OsString))
    };
    let connections = || {
        Arg::new("connections")
            .long("connections")
            .value_name("N")
            .help("Parallel connections (default 16)")
            .allow_hyphen_values(true)
            .value_parser(parse_connections)
    };
    let flag = |name: &'static str, help: &'static str| {
        Arg::new(name).long(name).action(ArgAction::SetTrue).help(help)
    };
    crate::cli::command("model", ABOUT, AFTER)
        .subcommand(
            Command::new("list")
                .about("List every model, the extension that offers it and what is installed")
                .arg(flag("json", "Print JSON"))
                .arg(flag(
                    "registry",
                    "Also list the models of reviewed registry extensions that are not installed",
                )),
        )
        .subcommand(
            Command::new("install")
                .about(
                    "Download a model by its ID, or by its Hugging Face repository \
                     <OWNER>/<NAME>, e.g. loom-fun/<NAME> for any Loom package. The link \
                     of a LoRA adapter's file or folder on huggingface.co installs that \
                     adapter",
                )
                .arg(ids("id", "ID").required(true))
                .arg(
                    Arg::new("component")
                        .long("component")
                        .value_name("ROLE")
                        .action(ArgAction::Append)
                        .value_parser(clap::value_parser!(OsString))
                        .help(
                            "Install this optional component as well; repeat for several. \
                             Without it, the default components are installed",
                        ),
                )
                .arg(connections()),
        )
        .subcommand(
            Command::new("update")
                .about(
                    "Move installed models to the files their extension pins now, and adapters to \
                     what their link names",
                )
                .arg(ids("ids", "ID").num_args(0..).action(ArgAction::Append))
                .arg(connections()),
        )
        .subcommand(
            Command::new("remove")
                .about("Remove a model and the files no other model uses")
                .arg(ids("id", "ID").required(true)),
        )
        .subcommand(
            Command::new("verify")
                .about("Check installed files against their SHA-256")
                .arg(ids("ids", "ID").num_args(0..).action(ArgAction::Append)),
        )
        .subcommand(
            Command::new("clean")
                .about(
                    "List what in the model directory no kept model needs; \
                     --delete deletes what gufo model wrote there",
                )
                .arg(flag("delete", "Delete what is listed, except entries left to you"))
                .arg(
                    Arg::new("keep")
                        .long("keep")
                        .value_name("ID")
                        .action(ArgAction::Append)
                        .value_parser(clap::value_parser!(OsString))
                        .help(
                            "Keep this model, installed or offered; repeat for several. \
                             With it, every other installed model is listed too",
                        ),
                ),
        )
}

fn dispatch(host: &mut impl Host, config: &Config, matches: &ArgMatches) -> Result<i32> {
    let connections = |matches: &ArgMatches| matches.get_one::<u32>("connections").copied();
    match matches.subcommand() {
        Some(("list", matches)) => {
            list::list(host, config, matches.get_flag("json"), matches.get_flag("registry"))
        }
        Some(("install", matches)) => {
            let roles = crate::cli::all_bytes(matches, "component");
            let roles: Vec<&[u8]> = roles.iter().map(Vec::as_slice).collect();
            let id = crate::cli::bytes(matches, "id");
            install::install(
                host,
                config,
                &id,
                &roles,
                connections(matches).unwrap_or(DEFAULT_CONNECTIONS),
            )
        }
        Some(("update", matches)) => {
            let ids = crate::cli::all_bytes(matches, "ids");
            let ids: Vec<&[u8]> = ids.iter().map(Vec::as_slice).collect();
            update::update(host, config, &ids, connections(matches).unwrap_or(DEFAULT_CONNECTIONS))
        }
        Some(("remove", matches)) => {
            remove::remove(host, config, &crate::cli::bytes(matches, "id"))
        }
        Some(("verify", matches)) => {
            let ids = crate::cli::all_bytes(matches, "ids");
            let ids: Vec<&[u8]> = ids.iter().map(Vec::as_slice).collect();
            verify::verify(host, config, &ids)
        }
        Some(("clean", matches)) => {
            let keep = crate::cli::all_bytes(matches, "keep");
            let keep: Vec<&[u8]> = keep.iter().map(Vec::as_slice).collect();
            clean::clean(host, config, &keep, matches.get_flag("delete"))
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
mod tests;
