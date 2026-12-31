//! `gufo model update` (model.cpp `Update`).

use super::catalog::{self, Component, Model};
use super::install::apply;
use super::{current, find_installed, installed_ids, link, lock, name, source, store};
use crate::config::Config;
use crate::error::{Error, Result};
use crate::fs;
use crate::host::{Host, Stream};

const KEEP: &str = "; keeping the installed files\n";

pub fn update(
    host: &mut impl Host,
    config: &Config,
    names: &[&[u8]],
    connections: u32,
) -> Result<i32> {
    let models = catalog::load(host, config, false)?;
    let mut store = lock(host, config)?;
    let ids = installed_ids(&store.installed, names)?;
    let mut status = 0;
    for old in store.installed.clone() {
        let (id, source) = (old.id.as_str(), old.source.as_str());
        if !ids.is_empty() && !ids.iter().any(|other| other == id) {
            continue;
        }
        if !source.is_empty() {
            // Like a declared model no extension offers any more, a
            // repository that cannot be resolved keeps its files.
            let shown = name(&old);
            let link = link::Link::parse(source.as_bytes());
            if link.as_ref().is_some_and(link::Link::is_pinned) {
                say!(host, Out, "{shown} is up to date\n")?;
                continue;
            }
            let resolved = match link {
                // An adapter keeps its ID, whatever its file is called now.
                Some(link) => link::resolve(host, &link, &store.directory, &|_| false)
                    .map(|model| Model { id: id.to_owned(), ..model }),
                None => source::resolve(host, source.as_bytes(), &store.directory),
            };
            let resolved = match resolved {
                Err(Error::Message(error)) => {
                    let line = [shown.as_bytes(), b": ", &error, KEEP.as_bytes()].concat();
                    host.write(Stream::Err, &line)?;
                    status = 1;
                    continue;
                }
                resolved => resolved?,
            };
            if current(&old, &resolved)? {
                say!(host, Out, "{shown} is up to date\n")?;
                continue;
            }
            // The repository's card may now name another ID; it must not take
            // over a model installed from elsewhere.
            let new = &resolved.id;
            if new != id && find_installed(&store.installed, new.as_bytes()).is_some() {
                say!(
                    host,
                    Err,
                    "{source} now resolves to {new}, which is already installed{KEEP}"
                )?;
                status = 1;
                continue;
            }
            let selected: Vec<&Component> = resolved.components.iter().collect();
            say!(host, Out, "Updating {shown}\n")?;
            apply(host, &mut store, &resolved, &selected, connections, source)?;
            if new != id {
                // Apply recorded the new ID; the old record would shadow it.
                let (directory, installed) = (&store.directory, &mut store.installed);
                installed.retain(|m| m.id != id);
                store::write(directory, installed)?;
                fs::remove_all(&directory.join(id))?;
                store::collect_garbage(directory, installed);
            }
            say!(host, Out, "Updated {shown}\n")?;
            continue;
        }
        let Some(model) = models.find(id.as_bytes()) else {
            let (extension, version) = (&old.extension, &old.extension_version);
            say!(
                host,
                Err,
                "{id}: no loaded extension offers it any more ({extension} {version}){KEEP}"
            )?;
            status = 1;
            continue;
        };
        if current(&old, model)? {
            say!(host, Out, "{id} is up to date\n")?;
            continue;
        }
        let kept = |c: &&Component| catalog::find(&old.components, c.role.as_bytes()).is_some();
        let selected: Vec<&Component> =
            model.components.iter().filter(|c| c.install == "required" || kept(c)).collect();
        say!(host, Out, "Updating {id} to {} {}\n", model.extension, model.extension_version)?;
        apply(host, &mut store, model, &selected, connections, "")?;
        say!(host, Out, "Updated {id}\n")?;
    }
    Ok(status)
}
