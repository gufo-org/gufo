//! `gufo model install` (model.cpp `Install`, `InstallResolved`, `Apply`,
//! `PrintUsage`).

use super::catalog::{self, Component, Model};
use super::store::{self, Installed};
use super::{Locked, bytes, find_installed, lock, require, size, source};
use crate::config::Config;
use crate::error::{Error, Result, fail};
use crate::fs;
use crate::host::{Host, Item, Stream, print};

/// Downloads `components` of `model` and records them; the store is locked.
pub fn apply(
    host: &mut impl Host,
    store: &mut Locked,
    model: &Model,
    components: &[&Component],
    connections: u32,
    source: &str,
) -> Result<()> {
    let mut items: Vec<Item> = Vec::new();
    for c in components {
        for file in &c.files {
            if !items.iter().any(|item| item.sha256 == file.sha256) {
                items.push(Item {
                    repo: c.repo.clone(),
                    revision: c.revision.clone(),
                    path: c.repository_path(file).to_owned(),
                    size: file.size,
                    sha256: file.sha256.clone(),
                });
            }
        }
    }
    let (directory, installed) = (&store.directory, &mut store.installed);
    host.fetch_models(&items, directory, connections)?;
    let record = Installed {
        id: model.id.clone(),
        extension: model.extension.clone(),
        extension_version: model.extension_version.clone(),
        source: source.to_owned(),
        // An installed record keeps paths in the model directory only.
        components: components
            .iter()
            .map(|&c| Component { directory: String::new(), ..c.clone() })
            .collect(),
    };
    store::materialize(host, directory, record, installed)?;
    store::collect_garbage(directory, installed);
    Ok(())
}

/// `Installed <name> in <directory>`, then how to use the model `id`.
fn finish(host: &mut impl Host, store: &Locked, shown: &[u8], id: &str) -> Result<i32> {
    let model = find_installed(&store.installed, id.as_bytes()).ok_or(Error::Internal)?;
    let path = store.directory.join(id);
    print(host, Stream::Out, &[b"Installed ", shown, b" in ", fs::bytes(&path), b"\n"])?;
    let others: Vec<&Component> = match model.source.is_empty() {
        true => {
            let named = |c: &&Component| !c.option.is_empty() && c.option != "--model";
            model.components.iter().filter(named).collect()
        }
        // A resolved model's runner finds its other files in the model directory.
        false => Vec::new(),
    };
    let name = super::name(model);
    match others.is_empty() {
        true => say!(host, Out, "Use it with --model {name}\n")?,
        // `--model <id>` passes them where the command takes their option.
        false => say!(host, Out, "Use it with --model {name}, which also passes\n")?,
    }
    for c in others {
        let option = format!("  {} ", c.option);
        let path = store::entry_path(&store.directory, id, c);
        print(host, Stream::Out, &[option.as_bytes(), fs::bytes(&path), b"\n"])?;
    }
    Ok(0)
}

/// The `Installing` line's tail: the license and the selection.
fn summary(model: &Model, close: &str, selected: &[&Component], names: &[String]) -> String {
    let license = match model.license.is_empty() {
        true => String::new(),
        false => format!(", license {}", model.license),
    };
    let size = bytes(size(selected.iter().copied()));
    let (extension, version) = (&model.extension, &model.extension_version);
    format!("{extension} {version}{license}{close}: {} ({size})\n", names.join(", "))
}

/// Installs the model a source resolves `reference` to; returns its ID.
fn install_resolved(
    host: &mut impl Host,
    store: &mut Locked,
    reference: &[u8],
    connections: u32,
) -> Result<String> {
    print(host, Stream::Out, &[b"Resolving ", reference, b"\n"])?;
    let model = source::resolve(host, reference, &store.directory)?;
    let existing = find_installed(&store.installed, model.id.as_bytes());
    if existing.is_some_and(|m| !m.source.as_bytes().eq_ignore_ascii_case(reference)) {
        let id = &model.id;
        return Err(message!(
            "model {id} is already installed from another source; remove it first"
        ));
    }
    let selected: Vec<&Component> = model.components.iter().collect();
    let names: Vec<String> =
        selected.iter().map(|c| format!("{} {}@{}", c.role, c.repo, &c.revision[..8])).collect();
    let text = format!(" ({}", summary(&model, ")", &selected, &names));
    print(host, Stream::Out, &[b"Installing ", reference, text.as_bytes()])?;
    let source = String::from_utf8_lossy(reference);
    apply(host, store, &model, &selected, connections, &source)?;
    Ok(model.id)
}

/// Installs `selected` components of a declared `model`.
fn install_declared(
    host: &mut impl Host,
    store: &mut Locked,
    model: &Model,
    selected: &[&Component],
    connections: u32,
) -> Result<()> {
    let names: Vec<String> = selected.iter().map(|c| c.role.clone()).collect();
    let summary = summary(model, "", selected, &names);
    say!(host, Out, "Installing {} from {summary}", model.id)?;
    apply(host, store, model, selected, connections, "")
}

pub fn install(
    host: &mut impl Host,
    config: &Config,
    id: &[u8],
    roles: &[&[u8]],
    connections: u32,
) -> Result<i32> {
    let models = catalog::load(host, config, false)?;
    if models.find(id).is_none() && source::has_source(host, id)? {
        if !roles.is_empty() {
            let text =
                "--component applies to declared models; a resolved model installs every component";
            return Err(message!("{text}"));
        }
        let mut store = lock(host, config)?;
        let resolved = install_resolved(host, &mut store, id, connections)?;
        return finish(host, &store, id, &resolved);
    }
    let model = require(&models, id)?;
    let mut store = lock(host, config)?;
    let existing = find_installed(&store.installed, id).map(|m| m.components.as_slice());
    let selected: Vec<&Component> = model
        .components
        .iter()
        .filter(|c| {
            let kept =
                existing.is_some_and(|kept| catalog::find(kept, c.role.as_bytes()).is_some());
            let asked = roles.contains(&c.role.as_bytes());
            c.install == "required" || asked || kept || (roles.is_empty() && c.install == "default")
        })
        .collect();
    let known = |role: &&&[u8]| catalog::find(&model.components, role).is_some();
    if let Some(role) = roles.iter().find(|role| !known(role)) {
        let all: Vec<String> =
            model.components.iter().map(|c| format!("{} ({})", c.role, c.install)).collect();
        let all = format!("; it has {}", all.join(", "));
        return Err(fail(&[id, b" has no component ", role, all.as_bytes()]));
    }
    install_declared(host, &mut store, model, &selected, connections)?;
    finish(host, &store, model.id.as_bytes(), &model.id)
}

/// Installs the model `gufo serve` was given as `id` unless it is installed
/// by now: another process may have installed it while this one waited for
/// the store's lock, and may be loading it, so its files stay as they are.
/// `draft` is the option of a draft model to install even when optional, or
/// empty. The store is unlocked again, since the server keeps running.
pub fn ensure(host: &mut impl Host, config: &Config, id: &[u8], draft: &[u8]) -> Result<()> {
    let models = catalog::load(host, config, false)?;
    let mut store = lock(host, config)?;
    if find_installed(&store.installed, id).is_none() {
        let directory = fs::bytes(&store.directory).to_vec();
        let text = b" is not installed; downloading it to ";
        let how = b" (--no-download turns this off)\n";
        print(host, Stream::Out, &[b"Model ", id, text, &directory, how])?;
        let connections = super::DEFAULT_CONNECTIONS;
        match models.find(id) {
            None => {
                install_resolved(host, &mut store, id, connections)?;
            }
            Some(model) => {
                let wanted = |c: &&Component| {
                    c.install != "optional" || (!draft.is_empty() && c.option.as_bytes() == draft)
                };
                let selected: Vec<&Component> = model.components.iter().filter(wanted).collect();
                install_declared(host, &mut store, model, &selected, connections)?;
            }
        }
        print(host, Stream::Out, &[b"Installed ", id, b"\n"])?;
    }
    host.unlock_stores()
}
