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
                    path: file.path.clone(),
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
        components: components.iter().map(|&c| c.clone()).collect(),
    };
    store::materialize(host, directory, &record)?;
    installed.retain(|m| m.id != model.id);
    installed.push(record);
    installed.sort_by(|a, b| a.id.cmp(&b.id));
    store::write(directory, installed)?;
    store::collect_garbage(directory, installed);
    Ok(())
}

/// `Installed <name> in <directory>`, then how to use the model `id`.
fn finish(host: &mut impl Host, store: &Locked, shown: &[u8], id: &str) -> Result<i32> {
    let model = find_installed(&store.installed, id.as_bytes()).ok_or(Error::Internal)?;
    let path = store.directory.join(id);
    print(
        host,
        Stream::Out,
        &[b"Installed ", shown, b" in ", fs::bytes(&path), b"\n"],
    )?;
    say!(host, Out, "Use it with --model {}\n", super::name(model))?;
    // A resolved model's runner finds its other files in the model directory.
    if !model.source.is_empty() {
        return Ok(0);
    }
    for c in model.components.iter().filter(|c| c.option != "--model") {
        let option = format!("  {} ", c.option);
        let path = store::entry_path(&store.directory, id, c);
        print(
            host,
            Stream::Out,
            &[option.as_bytes(), fs::bytes(&path), b"\n"],
        )?;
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
    format!(
        "{extension} {version}{license}{close}: {} ({size})\n",
        names.join(", ")
    )
}

/// Installs the model a source resolves `reference` to.
fn install_resolved(
    host: &mut impl Host,
    config: &Config,
    reference: &[u8],
    connections: u32,
) -> Result<i32> {
    let mut store = lock(host, config)?;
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
    let names: Vec<String> = selected
        .iter()
        .map(|c| format!("{} {}@{}", c.role, c.repo, &c.revision[..8]))
        .collect();
    let text = format!(" ({}", summary(&model, ")", &selected, &names));
    print(
        host,
        Stream::Out,
        &[b"Installing ", reference, text.as_bytes()],
    )?;
    let source = String::from_utf8_lossy(reference);
    apply(host, &mut store, &model, &selected, connections, &source)?;
    finish(host, &store, reference, &model.id)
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
        return install_resolved(host, config, id, connections);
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
        let all: Vec<String> = model
            .components
            .iter()
            .map(|c| format!("{} ({})", c.role, c.install))
            .collect();
        let all = format!("; it has {}", all.join(", "));
        return Err(fail(&[id, b" has no component ", role, all.as_bytes()]));
    }
    let names: Vec<String> = selected.iter().map(|c| c.role.clone()).collect();
    let summary = summary(model, "", &selected, &names);
    say!(host, Out, "Installing {} from {summary}", model.id)?;
    apply(host, &mut store, model, &selected, connections, "")?;
    finish(host, &store, model.id.as_bytes(), &model.id)
}
