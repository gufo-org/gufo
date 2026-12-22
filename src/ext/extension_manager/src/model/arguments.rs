//! `--model <id>` for every other command (model.cpp
//! `ResolveModelArguments`): an installed model's ID or repository becomes
//! the path of its `--model` component, and the model's other installed
//! components are reported with their options (`--dflash-model`, `--mmproj`,
//! ...) for the command to apply where it accepts them.

use super::catalog::{self, Component};
use super::{find_installed, is_draft, pattern, source, store};
use crate::config::Config;
use crate::error::{Error, Result};
use crate::fs;
use crate::host::Host;

/// One other installed component of a model: its option, its path and
/// whether its file exists.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComponentPath<'a> {
    pub option: &'a [u8],
    pub path: &'a [u8],
    pub present: bool,
}

/// Calls `replace(index, value)` for each argument to replace and
/// `component` for each other installed component of a model an extension
/// declares, its default draft model before any other; fails for a known model
/// that is not installed. `args` is the whole command line.
pub fn resolve_arguments(
    host: &mut impl Host,
    config: &Config,
    args: &[&[u8]],
    replace: &mut dyn FnMut(usize, &[u8]) -> Result<()>,
    component: &mut dyn FnMut(ComponentPath<'_>) -> Result<()>,
) -> Result<()> {
    if args.len() < 3 || [&b"model"[..], b"extension", b"help"].contains(&args[1]) {
        return Ok(());
    }
    let mut installed = None;
    let mut i = 2;
    while i < args.len() {
        let (index, prefix): (usize, &[u8]) = match args[i] {
            b"--model" | b"-m" if i + 1 < args.len() => {
                i += 1;
                (i, b"")
            }
            argument if argument.starts_with(b"--model=") => (i, b"--model="),
            _ => {
                i += 1;
                continue;
            }
        };
        i += 1;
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
            for component in found.components.iter().filter(|c| c.option == "--model") {
                let path = store::entry_path(directory, &found.id, component);
                replace(index, &[prefix, fs::bytes(&path)].concat())?;
            }
            // A resolved model's runner finds its other files in the model
            // directory, as `gufo model install` tells.
            if !found.source.is_empty() {
                continue;
            }
            let others = found.components.iter();
            let mut others: Vec<&Component> =
                others.filter(|c| !c.option.is_empty() && c.option != "--model").collect();
            if others.iter().filter(|c| is_draft(c)).count() > 1 {
                // The installed record does not say which one is the default.
                let models = catalog::load(host, config, false)?;
                let declared = models.find(found.id.as_bytes());
                let default = |c: &Component| {
                    declared
                        .and_then(|model| catalog::find(&model.components, c.role.as_bytes()))
                        .is_some_and(|c| c.install != "optional")
                };
                others.sort_by_key(|c| is_draft(c) && !default(c));
            }
            for c in others {
                let path = store::entry_path(directory, &found.id, c);
                let present = std::fs::metadata(&path).is_ok();
                let (option, path) = (c.option.as_bytes(), fs::bytes(&path));
                component(ComponentPath { option, path, present })?;
            }
            continue;
        }
        if reference || catalog::load(host, config, false)?.find(id).is_some() {
            let text = [&b"model "[..], id, b" is not installed; run gufo model install ", id];
            return Err(Error::Message(text.concat()));
        }
    }
    Ok(())
}
