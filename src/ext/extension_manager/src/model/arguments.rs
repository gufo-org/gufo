//! `--model <id>` for every other command (model.cpp
//! `ResolveModelArguments`): an installed model's ID or repository becomes
//! the path of its `--model` component, and the model's other installed
//! components are reported with their options (`--dflash-model`, `--mmproj`,
//! ...) for the command to apply where it accepts them.

use super::catalog::{self, Component};
use super::{MODEL, find_installed, is_draft, link, pattern, source, store};
use crate::config::Config;
use crate::error::{Error, Result};
use crate::fields::{array, member_str};
use crate::fs;
use crate::host::Host;
use crate::store as extensions;
use gufo_json::Value;

/// One other installed component of a model: its option, its path and
/// whether its file exists.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComponentPath<'a> {
    pub option: &'a [u8],
    pub path: &'a [u8],
    pub present: bool,
}

/// A known model that is not installed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MissingModel<'a> {
    /// Its ID or repository, as given.
    pub id: &'a [u8],
    /// The provider that runs it; empty for a repository, whose model is
    /// known only once its source resolved it.
    pub provider: &'a [u8],
    /// The extension that offers it or resolves its repository.
    pub extension: &'a [u8],
}

/// What `resolve_arguments` finds on a command line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Found<'a> {
    /// The value that replaces the argument at the index.
    Replace(usize, &'a [u8]),
    /// One other component of the model just reported.
    Component(ComponentPath<'a>),
    /// The model to install; its components follow with the paths they will
    /// have, optional draft models included.
    Missing(MissingModel<'a>),
}

/// Reports each argument to replace, then each other installed component of
/// the last `--model`, the one the command runs, when an extension declares
/// it; its default draft model comes before any other. A known model that is
/// not installed is reported with `missing`, else an error, as is one whose
/// extension turns `automatic_download` off. `args` is the whole command line;
/// no network is used.
pub fn resolve_arguments(
    host: &mut impl Host,
    config: &Config,
    args: &[&[u8]],
    missing: bool,
    report: &mut dyn FnMut(Found<'_>),
) -> Result<()> {
    if args.len() < 3 || [&b"model"[..], b"extension", b"help"].contains(&args[1]) {
        return Ok(());
    }
    let mut given: Vec<(usize, &[u8])> = Vec::new();
    let mut i = 2;
    while i < args.len() {
        match args[i] {
            b"--model" | b"-m" if i + 1 < args.len() => {
                i += 1;
                given.push((i, b""));
            }
            argument if argument.starts_with(b"--model=") => given.push((i, b"--model=")),
            argument if argument.starts_with(b"-m=") => given.push((i, b"-m=")),
            argument if argument.starts_with(b"-m") && argument.len() > 2 => given.push((i, b"-m")),
            _ => {}
        }
        i += 1;
    }
    adapters(config, args, report)?;
    let runs = given.last().map(|&(index, _)| index);
    let mut installed = None;
    for (index, prefix) in given {
        let id = &args[index][prefix.len()..];
        if std::fs::metadata(fs::path(id)).is_ok() {
            continue;
        }
        let reference = id.contains(&b'/') && source::has_source(host, id)?;
        if !reference && !pattern::id(id) {
            continue;
        }
        let (directory, models) = match &installed {
            Some(state) => state,
            None => {
                let directory = store::directory(config);
                let models = directory.clone().and_then(|d| store::read(&d));
                let models = match models {
                    Err(Error::Message(_)) => Vec::new(),
                    models => models?,
                };
                installed.insert((directory.unwrap_or_default(), models))
            }
        };
        if let Some(found) = find_installed(models, id) {
            if !found.components.iter().any(|c| c.option == MODEL) {
                let how = b" is a LoRA adapter, not a model; pass it with --lora";
                return Err(Error::Message([id, how].concat()));
            }
            for component in found.components.iter().filter(|c| c.option == "--model") {
                let path = store::entry_path(directory, &found.id, component);
                report(Found::Replace(index, &[prefix, fs::bytes(&path)].concat()));
            }
            // A resolved model's runner finds its other files in the model
            // directory, as `gufo model install` tells.
            if !found.source.is_empty() || runs != Some(index) {
                continue;
            }
            let mut others = passed(&found.components);
            let manifest = manifest(config, &found.extension);
            others.retain(|c| !withheld(&manifest, &c.option, args[1]));
            if others.iter().filter(|c| is_draft(c)).count() > 1 {
                // The installed record does not say which one is the default.
                let models = catalog::load(host, config, false)?;
                let declared = models.find(found.id.as_bytes());
                let declared = declared.map_or(&[][..], |model| &model.components);
                default_first(&mut others, declared);
            }
            for c in others {
                let path = store::entry_path(directory, &found.id, c);
                let present = std::fs::metadata(&path).is_ok();
                let (option, path) = (c.option.as_bytes(), fs::bytes(&path));
                report(Found::Component(ComponentPath { option, path, present }));
            }
            continue;
        }
        let models = catalog::load(host, config, false)?;
        let declared = models.find(id);
        if !reference && declared.is_none() {
            continue;
        }
        if !missing || declared.is_some_and(|model| model.manual_download) {
            let text = [&b"model "[..], id, b" is not installed; run gufo model install ", id];
            return Err(Error::Message(text.concat()));
        }
        let Some(model) = declared else {
            let extension = source::extension(host, id)?;
            let (provider, extension) = (&b""[..], extension.as_bytes());
            report(Found::Missing(MissingModel { id, provider, extension }));
            continue;
        };
        let (provider, extension) = (model.provider.as_bytes(), model.extension.as_bytes());
        report(Found::Missing(MissingModel { id, provider, extension }));
        let mut others = passed(&model.components);
        others.retain(|c| c.install != "optional" || is_draft(c));
        default_first(&mut others, &model.components);
        for c in others {
            let path = store::entry_path(directory, &model.id, c);
            let (option, path) = (c.option.as_bytes(), fs::bytes(&path));
            report(Found::Component(ComponentPath { option, path, present: true }));
        }
    }
    Ok(())
}

/// Replaces the IDs and links of installed LoRA adapters in `--lora` and
/// `--lora-scaled` with their paths. A value is a CSV row of paths, or
/// `NAME=PATH` for images, and `--lora-scaled` adds `:SCALE` to a path.
/// Anything that names no installed adapter stays, as a path.
fn adapters(config: &Config, args: &[&[u8]], report: &mut dyn FnMut(Found<'_>)) -> Result<()> {
    let mut installed = None;
    let mut i = 2;
    while i < args.len() && args[i] != b"--" {
        let spelled = |option: &'static [u8]| match args[i].strip_prefix(option)? {
            b"" => args.get(i + 1).map(|value| (i + 1, 0, *value)),
            rest => rest.strip_prefix(b"=").map(|value| (i, option.len() + 1, value)),
        };
        let scaled = spelled(b"--lora-scaled");
        let given = scaled.or_else(|| spelled(b"--lora"));
        i += 1;
        let Some((index, prefix, value)) = given else { continue };
        i = index + 1;
        // A quoted field holds a path no ID looks like.
        if value.contains(&b'"') {
            continue;
        }
        if installed.is_none() {
            let state = store::directory(config).and_then(|d| Ok((store::read(&d)?, d)));
            installed = Some(match state {
                Err(Error::Message(_)) => Default::default(),
                state => state?,
            });
        }
        let Some((models, directory)) = &installed else { continue };
        let mut replaced = false;
        let mut fields = Vec::new();
        for field in value.split(|&c| c == b',') {
            let path = adapter(models, directory, field, scaled.is_some())?;
            replaced |= path.is_some();
            fields.push(path.unwrap_or_else(|| field.to_vec()));
        }
        if replaced {
            let value = [&args[index][..prefix], &fields.join(&b","[..])].concat();
            report(Found::Replace(index, &value));
        }
    }
    Ok(())
}

/// The field with the installed adapter it names replaced by its path.
fn adapter(
    models: &[store::Installed],
    directory: &std::path::Path,
    field: &[u8],
    scaled: bool,
) -> Result<Option<Vec<u8>>> {
    let (body, scale) = match field.iter().rposition(|&c| c == b':').filter(|_| scaled) {
        Some(colon) => field.split_at(colon),
        None => (field, &b""[..]),
    };
    let start = match body.iter().position(|&c| c == b'=') {
        Some(equals) if !link::is_link(body) => equals + 1,
        _ => 0,
    };
    let (name, id) = body.split_at(start);
    if std::fs::metadata(fs::path(id)).is_ok() || !(pattern::id(id) || link::is_link(id)) {
        return Ok(None);
    }
    let found = find_installed(models, id);
    let found =
        found.and_then(|m| Some((m, m.components.iter().find(|c| c.option == link::OPTION)?)));
    let Some((model, component)) = found else {
        if link::is_link(id) {
            let text = [&b"adapter "[..], id, b" is not installed; run gufo model install ", id];
            return Err(Error::Message(text.concat()));
        }
        return Ok(None);
    };
    let path = store::entry_path(directory, &model.id, component);
    let mut text = [name, fs::bytes(&path), scale].concat();
    if name.is_empty() && text.iter().any(|c| b",\"".contains(c)) {
        // One CSV field, as the options read it.
        let quoted: Vec<u8> =
            text.iter().flat_map(|&c| vec![c; 1 + usize::from(c == b'"')]).collect();
        text = [&b"\""[..], &quoted, b"\""].concat();
    }
    Ok(Some(text))
}

/// The components whose option a command may take beside `--model`.
fn passed(components: &[Component]) -> Vec<&Component> {
    components.iter().filter(|c| !c.option.is_empty() && c.option != "--model").collect()
}

/// The manifest of the extension `name` when it is installed, else empty.
fn manifest(config: &Config, name: &str) -> Value {
    let source = extensions::directory(config).map(|d| extensions::source_directory(&d, name));
    let manifest = source.and_then(|source| extensions::manifest(&source));
    manifest.map_or_else(|_| catalog::empty(), |(manifest, _)| manifest)
}

/// True when `manifest` declares `option`, but only for commands other than
/// `command`, which would refuse it: a drafter for `serve` alone, say. `chat`
/// takes what `prompt` does.
fn withheld(manifest: &Value, option: &str, command: &[u8]) -> bool {
    let command = if command == b"chat" { b"prompt" } else { command };
    let applies = |declared: &Value| {
        let commands = catalog::strings(declared, "commands").unwrap_or_default();
        commands.iter().any(|c| c.split(' ').next().map(str::as_bytes) == Some(command))
    };
    let options = array(manifest, "options").unwrap_or_default();
    let mut declared = options.iter().filter(|o| member_str(*o, "name") == option).peekable();
    declared.peek().is_some() && !declared.any(applies)
}

/// Moves the draft models that `declared` does not install by default after
/// everything else.
fn default_first(others: &mut [&Component], declared: &[Component]) {
    let default = |c: &Component| {
        catalog::find(declared, c.role.as_bytes()).is_some_and(|c| c.install != "optional")
    };
    others.sort_by_key(|c| is_draft(c) && !default(c));
}
