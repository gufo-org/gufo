//! `--model <id>` for every other command (model.cpp
//! `ResolveModelArguments`): an installed model's ID or repository becomes
//! the path of its `--model` component.

use super::{catalog, find_installed, pattern, source, store};
use crate::config::Config;
use crate::error::{Error, Result};
use crate::fs;
use crate::host::Host;

/// Calls `replace(index, value)` for each argument to replace; fails for a
/// known model that is not installed. `args` is the whole command line.
pub fn resolve_arguments(
    host: &mut impl Host,
    config: &Config,
    args: &[&[u8]],
    replace: &mut dyn FnMut(usize, &[u8]) -> Result<()>,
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
            continue;
        }
        if reference || catalog::load(host, config, false)?.find(id).is_some() {
            let text = [
                &b"model "[..],
                id,
                b" is not installed; run gufo model install ",
                id,
            ];
            return Err(Error::Message(text.concat()));
        }
    }
    Ok(())
}
